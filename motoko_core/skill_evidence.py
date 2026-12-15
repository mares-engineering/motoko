"""Approved procedural guidance through the conversation memory service.

Reading a skill never activates its scripts, tools or requested effects. Existing
code-owned action/retrieval validators remain the sole execution authority.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib

from motoko_core.artifact_read_model import fingerprint, source_signature
from motoko_core.evidence import EvidenceBatch, MAX_RECORDS
from motoko_core.history_search import RecallStopped
from motoko_core.preparation_reads import read_owned_metadata
from motoko_core.saved_document_evidence import SavedDocumentEvidence
from motoko_core.skills import (
    BUILTIN_SKILLS, rank_skill_rows, apply_skill_lifecycle, SKILL_LIFECYCLE_SCHEMA,
    skill_disabled_reason,
)
from motoko_core.source_access import open_source


class SkillEvidence(SavedDocumentEvidence):
    def __init__(self, model, lifecycle_path, *, authority_token, query=""):
        super().__init__()
        self.model, self.lifecycle_path = model, pathlib.Path(lifecycle_path)
        self.authority_token, self.query = authority_token, query[:2048]
        self.bootstrap_query_truncated = len(query) > 2048
        self.builtins = {row["path"]: row for row in BUILTIN_SKILLS if not skill_disabled_reason(row)}
        self.lifecycle_cache = None

    def scope_token(self, budget):
        return [self.authority_token(budget), source_signature(self.lifecycle_path)]

    def describe_scope(self, budget):
        budget.check()
        return {"service": "approved procedural skills and declared support files",
                "authority": "guidance only, not factual memory or permission to execute tools",
                "discovery": "bounded light maintenance; archived or changed skills are withheld"}

    def _lifecycle(self, budget):
        budget.check()
        signature = source_signature(self.lifecycle_path)
        if signature is None and (self.lifecycle_path.exists() or self.lifecycle_path.is_symlink()):
            raise RecallStopped("skill-lifecycle-unavailable")
        if self.lifecycle_cache is None or self.lifecycle_cache[0] != signature:
            if not self.lifecycle_path.exists():
                state = {}
            else:
                state = read_owned_metadata(self.lifecycle_path, budget, limit=262144)
                if state is None or state.get("schema", SKILL_LIFECYCLE_SCHEMA) != SKILL_LIFECYCLE_SCHEMA:
                    raise RecallStopped("skill-lifecycle-unavailable")
            self.lifecycle_cache = (signature, state)
        return self.lifecycle_cache[1]

    def _skill(self, path, budget):
        if not isinstance(path, str) or not 1 <= len(path) <= 4096:
            raise RecallStopped("skill-source-invalid")
        if path in self.builtins:
            row = dict(self.builtins[path])
            replacements = self.model.candidates("", budget, slugs=[row["slug"]])["paths"]
            if replacements:
                raise RecallStopped("skill-builtin-overridden")
            row["source_digest"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
            row["source_signature"] = None
        else:
            row = self.model.read(path, budget)
            matches = self.model.candidates("", budget, slugs=[row["slug"]])["paths"]
            if matches != [str(path)]:
                raise RecallStopped("skill-name-ambiguous")
        row = apply_skill_lifecycle([row], self._lifecycle(budget))[0]
        if skill_disabled_reason(row):
            raise RecallStopped("skill-disabled")
        if row.get("lifecycle_state") == "archived":
            raise RecallStopped("skill-archived")
        return row

    def _support_path(self, row, relative):
        if row.get("builtin") or relative not in row.get("support_files", [])[:16]:
            raise RecallStopped("skill-support-undeclared")
        rel = pathlib.PurePosixPath(relative)
        if (rel.is_absolute() or not rel.parts or rel.parts[0] not in {"references", "templates", "scripts"}
                or ".." in rel.parts):
            raise RecallStopped("skill-support-unavailable")
        path = pathlib.Path(row["path"]).parent / rel
        if not self.model._contained(path):
            raise RecallStopped("skill-support-unavailable")
        return path

    def _support(self, row, relative, budget):
        path = self._support_path(row, relative)
        before = source_signature(path)
        if before is None:
            raise RecallStopped("skill-support-unavailable")
        allowance = min(before[2], 32768)
        budget._consume("source_bytes", allowance)
        with open_source(path, roots=[self.model.root]) as stream:
            if fingerprint(os.fstat(stream.fileno())) != before:
                raise RecallStopped("skill-support-changed")
            raw = stream.read(allowance)
            if fingerprint(os.fstat(stream.fileno())) != before or source_signature(path) != before:
                raise RecallStopped("skill-support-changed")
        return path, before, raw.decode("utf-8", errors="replace")[:8000]

    def _collect(self, query, budget, *, bootstrap=False):
        if not query.strip():
            return EvidenceBatch()
        selection = self.model.candidates(query, budget, slugs=[row["slug"] for row in self.builtins.values()])
        candidates, withheld = [], 0
        for path in [*selection["paths"], *self.builtins]:
            try:
                candidates.append(self._skill(path, budget))
            except RecallStopped as exc:
                if not exc.reason.startswith("skill-"):
                    raise
                withheld += int(exc.reason not in {"skill-builtin-overridden", "skill-disabled"})
        ranked = rank_skill_rows(candidates, query, limit=2, lifecycle_state=self._lifecycle(budget))
        records = []
        for row in ranked:
            budget.check()
            base = {"kind": "skill", "owner": "skill:" + row["slug"], "record_key": row["path"],
                    "generation": row["source_digest"], "path": row["path"], "source_signature": row["source_signature"],
                    "procedural": True, "name": row["name"], "handler": row.get("handler"),
                    "allowed_effects": row.get("allowed_effects", [])}
            body = row["body"][:1800 if bootstrap else 5000]
            records.append(self._register(body, base, "approved procedural guidance; " + row["name"] +
                "; not historical evidence or tool authority"))
            if bootstrap:
                continue
            supports = row.get("support_files", [])
            withheld += int(len(supports) > 2)
            # Names prioritize the bounded support page; body matching cannot
            # trigger a scan of every declared support file.
            words = set(query.casefold().split())
            chosen = sorted(supports[:16], key=lambda value: -sum(word in value.casefold() for word in words))[:2]
            for relative in chosen:
                try:
                    path, signature, text = self._support(row, relative, budget)
                except (OSError, ValueError):
                    withheld += 1
                    continue
                except RecallStopped as exc:
                    if not exc.reason.startswith("skill-"):
                        raise
                    withheld += 1
                    continue
                if text:
                    records.append(self._register(text, dict(base, kind="skill-support", path=str(path),
                        source_signature=signature), "procedural support text; " + row["name"] + "; " + relative))
        return EvidenceBatch(records[:MAX_RECORDS], {"incomplete": selection["incomplete"] or bool(withheld),
            "withheld_artifacts": withheld, "candidate_count": len(candidates)})

    def search(self, query, budget):
        return self._collect(query, budget)

    def bootstrap(self, budget):
        result = self._collect(self.query, budget, bootstrap=True)
        return EvidenceBatch(result.records, dict(result.coverage,
            incomplete=result.coverage.get("incomplete", False) or self.bootstrap_query_truncated))

    def verify_dependency(self, source, budget):
        row = self._skill(source.get("record_key"), budget)
        if source.get("owner") != "skill:" + row["slug"] or source.get("generation") != row["source_digest"]:
            raise RecallStopped("skill-source-changed")
        path = source.get("path")
        if path == row["path"]:
            signature = row["source_signature"]
        else:
            try:
                relative = pathlib.Path(path).relative_to(pathlib.Path(row["path"]).parent).as_posix()
            except (ValueError, TypeError):
                raise RecallStopped("skill-support-unavailable") from None
            signature = source_signature(self._support_path(row, relative))
            if signature is None:
                raise RecallStopped("skill-support-unavailable")
        if signature != source.get("source_signature"):
            raise RecallStopped("skill-source-changed")
