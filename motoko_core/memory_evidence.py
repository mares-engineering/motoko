"""Reviewed memories through a bounded, rebuildable JSONL projection."""

from __future__ import annotations

import hashlib

from motoko_core.artifact_read_model import source_signature
from motoko_core.evidence import EvidenceBatch, EvidenceRecord, MAX_RECORDS
from motoko_core.history_search import RecallStopped
from motoko_core.memory import normalize_memory_row, rank_memory_rows


class MemoryEvidence:
    def __init__(self, catalog, path, *, unreviewed, verify_references, authority_token, permitted=None, owner="memory:reviewed"):
        self.catalog, self.path = catalog, path
        self.unreviewed = unreviewed
        self.verify_references = verify_references
        self.authority_token = authority_token
        self.permitted = permitted or (lambda memory, budget: True)
        self.owner = owner
        self.receipts = {}

    def scope_token(self, budget):
        budget.check()
        return [source_signature(self.path), self.authority_token(budget)]

    def describe_scope(self, budget):
        state = self.catalog.status(self.owner, budget=budget)
        return {"service": "operator-saved or reviewed durable memories",
                "publication_scope": self.owner, "ready": state["ready"], "coverage": state["reason"],
                "authority": "saved context; automatic unreviewed proposals are withheld"}

    def search(self, query, budget):
        state = self.catalog.status(self.owner, budget=budget)
        if not state["ready"]:
            return EvidenceBatch([], {"incomplete": self.path.exists(), "pending_artifacts": int(self.path.exists())})
        matches = self.catalog.candidates(self.owner, query, budget=budget, limit=32)
        pinned = self.catalog.select(self.owner, field="pinned", values=["true"], budget=budget, limit=16)
        keys = list(dict.fromkeys(pinned["keys"] + matches["keys"]))[:48]
        rows, withheld, count = self._records(keys, query, state, budget)
        return EvidenceBatch(rows, {"incomplete": bool(matches["coverage"]["incomplete"] or pinned["coverage"]["incomplete"]),
                                   "withheld_memories": withheld, "candidate_count": count})

    def bootstrap(self, budget):
        state = self.catalog.status(self.owner, budget=budget)
        if not state["ready"]:
            return EvidenceBatch([], {"incomplete": self.path.exists()})
        pinned = self.catalog.select(self.owner, field="pinned", values=["true"], budget=budget, limit=8)
        important = self.catalog.select(self.owner, field="importance", values=["4", "5"], newest=True,
                                        budget=budget, limit=8)
        keys = list(dict.fromkeys(pinned["keys"] + important["keys"]))
        rows, withheld, count = self._records(keys, "", state, budget, limit=2, max_chars=360)
        return EvidenceBatch(rows, {"incomplete": bool(pinned["coverage"]["incomplete"] or important["coverage"]["incomplete"] or count > 2),
                                   "withheld_memories": withheld, "candidate_count": count})

    def _records(self, keys, query, state, budget, *, limit=MAX_RECORDS, max_chars=8192):
        candidates, withheld = [], 0
        for key in keys:
            row = self.catalog.read(self.owner, key, budget=budget)
            memory = normalize_memory_row(dict(row["metadata"], text=row["text"]), 0)
            if self.unreviewed(memory) or not self.permitted(memory, budget):
                withheld += 1
                continue
            try:
                self.verify_references(memory.get("source_refs", []), budget)
            except RecallStopped as exc:
                if exc.reason in {"cancelled", "deadline-exhausted", "query-work-exhausted", "source-bytes-exhausted"}:
                    raise
                withheld += 1
                continue
            candidates.append(dict(memory, _record_key=key))
        rows = []
        for memory in rank_memory_rows(candidates, query=query, limit=limit, matches_first=self.owner != "memory:reviewed"):
            text = str(memory.get("text", ""))[:max_chars]
            if not text:
                continue
            eid = "memory-" + hashlib.sha256((self.owner + state["generation"] + memory["_record_key"] + text).encode()).hexdigest()[:32]
            scope_label = "realm" if self.owner == "memory:reviewed" else "project " + self.owner.removeprefix("memory:")
            row = EvidenceRecord(eid, text, scope_label + " reviewed memory " + str(memory.get("id", "")), {
                "kind": "memory", "id": memory.get("id"), "evidence_id": eid, "owner": self.owner,
                "record_key": memory["_record_key"], "generation": state["generation"],
                "matched": bool(memory.get("_matched_terms")),
                "source_refs": memory.get("source_refs", []), "reviewed": True,
                "excerpt_sha256": hashlib.sha256(text.encode()).hexdigest()})
            self.receipts[eid] = row
            rows.append(row)
        return rows, withheld, len(candidates)

    def read(self, evidence_id, start, end, budget):
        row = self.receipts.get(evidence_id)
        if row is None:
            raise RecallStopped("memory-evidence-id-unavailable")
        self.verify(row.source, budget)
        end = min(len(row.text), end if end is not None else len(row.text))
        if not 0 <= start < end <= len(row.text):
            raise RecallStopped("memory-span-unavailable")
        text = row.text[start:end]
        eid = "memory-" + hashlib.sha256((evidence_id + f":{start}:{end}").encode()).hexdigest()[:32]
        result = EvidenceRecord(eid, text, row.label, dict(row.source, evidence_id=eid,
            excerpt_sha256=hashlib.sha256(text.encode()).hexdigest()))
        self.receipts[eid] = result
        return result

    def verify(self, source, budget):
        row = self.receipts.get(source.get("evidence_id"))
        if row is None or any(source.get(key) != value for key, value in row.source.items()):
            raise RecallStopped("memory-receipt-changed")
        state = self.catalog.status(self.owner, budget=budget)
        if not state["ready"] or state["generation"] != source["generation"]:
            raise RecallStopped("memory-source-changed")
        canonical = self.catalog.read(self.owner, source["record_key"], budget=budget)
        if not self.permitted(canonical["metadata"], budget):
            raise RecallStopped("memory-scope-changed")
        self.verify_references(source.get("source_refs", []), budget)
        if "packed_chars" in source and hashlib.sha256(row.text[:source["packed_chars"]].encode()).hexdigest() != source.get("packed_sha256"):
            raise RecallStopped("memory-packed-span-changed")

    def verify_dependency(self, source, budget):
        if source.get("owner", "memory:reviewed") != self.owner:
            raise RecallStopped("memory-dependency-deselected")
        state = self.catalog.status(self.owner, budget=budget)
        if not state["ready"] or state["generation"] != source.get("generation"):
            raise RecallStopped("memory-dependency-changed")
        key = source.get("record_key")
        if not isinstance(key, str) or len(key) > 256:
            raise RecallStopped("memory-dependency-invalid")
        row = self.catalog.read(self.owner, key, budget=budget)
        if row["kind"] != "memory" or self.unreviewed(row["metadata"]):
            raise RecallStopped("memory-dependency-unreviewed")
        if not self.permitted(row["metadata"], budget):
            raise RecallStopped("memory-dependency-deselected")
        self.verify_references(row["metadata"].get("source_refs", []), budget)
