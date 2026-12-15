"""Bounded read-only evidence services shared by conversation planning.

Providers own canonical storage and source authority. The registry owns the
model-visible operation/result budgets and verifies every packed passage again.
Neither source paths nor authority can be supplied by a model action.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Protocol

from motoko_core.history_search import RecallBudget, RecallStopped
from motoko_core.context_limits import MAX_EVIDENCE_RECORDS

MAX_RECORDS = MAX_EVIDENCE_RECORDS
MAX_TEXT_CHARS = 16384


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    text: str
    label: str
    source: dict


@dataclass(frozen=True)
class EvidenceBatch:
    records: list[EvidenceRecord] = field(default_factory=list)
    coverage: dict = field(default_factory=dict)


class EvidenceProvider(Protocol):
    def describe_scope(self, budget: RecallBudget) -> dict: ...
    def scope_token(self, budget: RecallBudget) -> object: ...
    def search(self, query: str, budget: RecallBudget) -> EvidenceBatch: ...
    def read(self, evidence_id: str, start: int, end: int | None, budget: RecallBudget) -> EvidenceRecord: ...
    def verify(self, source: dict, budget: RecallBudget) -> None: ...


class CompositeEvidence:
    """Keep one model-facing service while retaining each adapter's authority."""
    def __init__(self, providers, *, default="raw"):
        self.providers, self.default = dict(providers), default

    def describe_scope(self, budget):
        return {name: provider.describe_scope(budget) for name, provider in self.providers.items()}

    def scope_token(self, budget):
        return {name: provider.scope_token(budget) for name, provider in self.providers.items()}

    @property
    def diagnostics(self):
        return [row for provider in self.providers.values() for row in getattr(provider, "diagnostics", [])]

    def _wrap(self, name, row):
        eid = name + ":" + row.evidence_id
        return EvidenceRecord(eid, row.text, row.label, dict(row.source, evidence_id=eid, service_part=name))

    def _split(self, source):
        name = source.get("service_part", self.default)
        if not isinstance(name, str) or name not in self.providers:
            raise RecallStopped("evidence-adapter-unavailable")
        result = dict(source)
        result.pop("service_part", None)
        eid = result.get("evidence_id")
        if eid and "service_part" in source:
            prefix = name + ":"
            if not isinstance(eid, str) or not eid.startswith(prefix):
                raise RecallStopped("evidence-adapter-receipt-invalid")
            result["evidence_id"] = eid[len(prefix):]
        return self.providers[name], result

    def _collect(self, operation, budget, query=None):
        rows, coverage = [], {"incomplete": False}
        for name, provider in self.providers.items():
            method = getattr(provider, operation, None)
            if method is None:
                continue
            result = method(budget) if query is None else method(query, budget)
            if not isinstance(result, EvidenceBatch) or len(result.records) > MAX_RECORDS:
                raise RecallStopped("evidence-result-limit")
            coverage["incomplete"] |= bool(result.coverage.get("incomplete"))
            for key, value in result.coverage.items():
                if key != "incomplete" and type(value) in (bool, int, float):
                    coverage[name + "_" + key] = value
                    if name == self.default:
                        coverage[key] = value
            rows.extend(self._wrap(name, row) for row in result.records)
        # Reserve the project results before interleaving other adapters.
        positions, ranked = {}, []
        for row in rows:
            name = row.source["service_part"]
            rank = positions.get(name, 0)
            positions[name] = rank + 1
            ranked.append((-1 if name == "project" else rank, len(ranked), row))
        rows = [row for _rank, _order, row in sorted(ranked)]
        coverage["incomplete"] |= len(rows) > MAX_RECORDS
        return EvidenceBatch(rows[:MAX_RECORDS], coverage)

    def search(self, query, budget):
        return self._collect("search", budget, query)

    def bootstrap(self, budget):
        return self._collect("bootstrap", budget)

    def read(self, evidence_id, start, end, budget):
        name, separator, eid = evidence_id.partition(":")
        if not separator or name not in self.providers:
            raise RecallStopped("evidence-adapter-unavailable")
        return self._wrap(name, self.providers[name].read(eid, start, end, budget))

    def verify(self, source, budget):
        provider, inner = self._split(source)
        provider.verify(inner, budget)

    def verify_dependency(self, source, budget):
        provider, inner = self._split(source)
        provider.verify_dependency(inner, budget)


class EvidenceServices:
    def __init__(self, providers: dict[str, EvidenceProvider]):
        if set(providers) - {"documents", "memory"}:
            raise ValueError("unsupported evidence provider")
        self.providers = dict(providers)
        self.coverage = {}

    def describe_scope(self, budget):
        return {name: provider.describe_scope(budget) for name, provider in self.providers.items()}

    def scope_token(self, budget):
        return {name: copy.deepcopy(provider.scope_token(budget)) for name, provider in self.providers.items()}

    def verify_scope(self, token, budget):
        if token != self.scope_token(budget):
            raise RecallStopped("evidence-scope-changed")

    def _provider(self, name):
        if name not in self.providers:
            raise RecallStopped("evidence-provider-unavailable")
        return self.providers[name]

    def bootstrap(self, budget):
        rows = []
        for name, provider in self.providers.items():
            bootstrap = getattr(provider, "bootstrap", None)
            if bootstrap is None:
                continue
            budget.reserve("queries")
            batch = bootstrap(budget)
            if not isinstance(batch, EvidenceBatch) or len(batch.records) > MAX_RECORDS:
                raise RecallStopped("evidence-bootstrap-limit")
            for value in batch.records:
                row = self._checked(name, value, budget)
                budget.consume_results((len(row.text.encode()) + 2) // 3)
                rows.append(row)
            self.coverage[name + "_bootstrap"] = {key: value for key, value in batch.coverage.items()
                if isinstance(key, str) and len(key) <= 80 and type(value) in (bool, int, float)}
        return rows

    def _checked(self, name, row, budget):
        budget.check()
        if (not isinstance(row, EvidenceRecord) or not isinstance(row.evidence_id, str)
                or not 1 <= len(row.evidence_id) <= 256
                or not isinstance(row.text, str) or not 1 <= len(row.text) <= MAX_TEXT_CHARS
                or not isinstance(row.label, str) or len(row.label) > 1024
                or not isinstance(row.source, dict)):
            raise RecallStopped("invalid-evidence-record")
        source = copy.deepcopy(row.source)
        source.update(provider=name, evidence_id=row.evidence_id)
        source.setdefault("kind", "evidence-span")
        return EvidenceRecord(row.evidence_id, row.text, row.label, source)

    def search(self, name, query, budget):
        budget.reserve("queries")
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= 360:
            raise RecallStopped("invalid-evidence-query")
        result = self._provider(name).search(query, budget)
        if not isinstance(result, EvidenceBatch) or len(result.records) > MAX_RECORDS:
            raise RecallStopped("evidence-result-limit")
        rows = [self._checked(name, row, budget) for row in result.records]
        for row in rows:
            budget.consume_results((len(row.text.encode()) + 2) // 3)
        # Provider implementations report only content-free counters/reasons.
        self.coverage[name] = {key: value for key, value in result.coverage.items()
                               if isinstance(key, str) and type(value) in (bool, int, float)
                               and len(key) <= 80}
        return rows

    def read(self, name, evidence_id, start, end, budget):
        budget.reserve("queries")
        if (not isinstance(evidence_id, str) or not 1 <= len(evidence_id) <= 256
                or type(start) is not int or start < 0
                or end is not None and (type(end) is not int or not start < end <= start + MAX_TEXT_CHARS)):
            raise RecallStopped("invalid-evidence-read")
        row = self._checked(name, self._provider(name).read(evidence_id, start, end, budget), budget)
        budget.consume_results((len(row.text.encode()) + 2) // 3)
        return row

    def verify_sources(self, sources, budget):
        for source in sources:
            budget.check()
            self._provider(source.get("provider")).verify(source, budget)

    def verify_dependencies(self, sources, budget):
        if not isinstance(sources, list) or len(sources) > 32:
            raise RecallStopped("evidence-dependency-limit")
        for source in sources:
            budget.check()
            if not isinstance(source, dict):
                raise RecallStopped("evidence-dependency-invalid")
            if source.get("provider") == "continuity" and getattr(self, "verify_continuity", None):
                self.verify_continuity(source, budget)
                continue
            provider = self._provider(source.get("provider"))
            verify = getattr(provider, "verify_dependency", None)
            if verify is None:
                raise RecallStopped("evidence-dependency-unavailable")
            verify(source, budget)

    def pack(self, rows, budget, max_tokens):
        text, sources, seen = [], [], set()
        remaining = max(0, max_tokens) * 3
        for row in rows:
            budget.check()
            key = (row.source["provider"], row.evidence_id, row.source.get("start", 0), row.source.get("end"))
            if key in seen:
                continue
            seen.add(key)
            self.verify_sources([row.source], budget)
            label = f"[{row.source['provider']} {row.evidence_id}; {row.label}]\n"
            allowance = remaining - len(label.encode()) - 2
            if allowance < 36:
                continue
            excerpt = row.text.encode()[:allowance].decode("utf-8", errors="ignore")
            block = label + excerpt
            remaining -= len(block.encode()) + 2
            source = dict(row.source, packed_chars=len(excerpt),
                          packed_sha256=hashlib.sha256(excerpt.encode()).hexdigest())
            text.append(block)
            sources.append(source)
        return {"text": "\n\n".join(text), "sources": sources}


def evidence_dependencies(sources):
    """Persist only code-owned provenance needed to invalidate working drafts."""
    from .continuity import dependencies
    result = copy.deepcopy(dependencies(sources))
    fields = ("provider", "service_part", "owner", "record_key", "generation", "path", "source_signature")
    pending = list(sources)
    for source in sources:
        if source.get("kind") in {"working-draft", "history-span", "retained-context"}:
            inherited = source.get("evidence_dependencies", [])
            if not isinstance(inherited, list) or len(inherited) > 32:
                raise RecallStopped("evidence-dependency-limit")
            pending.extend(inherited)
    for source in pending:
        if source.get("provider") not in {"documents", "memory"}:
            continue
        receipt = {key: copy.deepcopy(source[key]) for key in fields if key in source}
        if receipt not in result:
            result.append(receipt)
    if len(result) > 32:
        raise RecallStopped("evidence-dependency-limit")
    return result


def retained_dependencies(sources):
    """Keep replay bounded even when the union of inherited sources is too large.

    Never truncate the set and reuse the answer on the surviving subset. The
    transcript and last-sources audit survive, automatic reuse fails closed.
    """
    import json
    try:
        refs = evidence_dependencies(sources)
        if len(json.dumps(refs).encode()) <= 8192:
            return refs
    except RecallStopped as exc:
        if exc.reason != "evidence-dependency-limit":
            raise
    return [{"provider": "continuity", "receipt": {"withheld": "lineage-limit"}}]
