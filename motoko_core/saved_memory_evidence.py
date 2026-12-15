"""Selected dossiers and the stable profile, with exact dependency validation.

These are fallible derived summaries, not reviewed facts or raw historical
evidence. Their original revision manifests remain authoritative. No artifact
directory or whole memory/history corpus is loaded on the answer path.
"""
from __future__ import annotations

import hashlib

from motoko_core.artifact_read_model import source_signature
from motoko_core.evidence import EvidenceBatch, EvidenceRecord, MAX_RECORDS
from motoko_core.history_search import RecallStopped
from motoko_core.memory_sources import revision, valid_source_id
from motoko_core.retrieval import score_text, token_counts

MAX_DEPENDENCIES = 256


class SavedMemoryEvidence:
    def __init__(self, catalog, artifacts, *, memory, conversation, authority_token, permitted, raw_conversation=None):
        self.catalog, self.artifacts = catalog, dict(artifacts)
        self.memory, self.conversation = memory, conversation
        self.authority_token, self.permitted = authority_token, permitted
        self.receipts = {}
        self.raw_conversation = raw_conversation

    def scope_token(self, budget):
        budget.check()
        return [self.authority_token(budget), {owner: source_signature(path) for owner, path in self.artifacts.items()}]

    def describe_scope(self, budget):
        return {"service": "fallible model-derived profile and explicitly selected memory dossiers",
                "artifacts": [{"owner": owner, **self.catalog.status(owner, budget=budget)} for owner in self.artifacts],
                "authority": "navigation/context only; validate raw sources for historical claims"}

    def _header(self, owner, budget):
        if owner not in self.artifacts:
            raise RecallStopped("saved-context-deselected")
        state = self.catalog.status(owner, budget=budget)
        if not state["ready"]:
            raise RecallStopped("saved-context-" + state["reason"])
        row = self.catalog.read(owner, "[]", budget=budget)
        return state, dict(row["metadata"], text=row["text"]) if row["text"] else row["metadata"]

    def _validate(self, owner, artifact, budget, *, inherited=False):
        dependencies = artifact.get("source_dependencies")
        if not isinstance(dependencies, dict) or dependencies.get("schema") not in {"memory-sources-v1", "memory-sources-v2"}:
            raise RecallStopped("saved-context-legacy-manifest")
        maps = [dependencies.get(kind) for kind in ("memories", "conversations")]
        if any(not isinstance(value, dict) for value in maps) or sum(len(value) for value in maps) > MAX_DEPENDENCIES:
            raise RecallStopped("saved-context-manifest-limit")
        required = []
        for name in ("memory_ids", "conversation_ids"):
            values = artifact.get(name, [])
            if not isinstance(values, list) or len(values) > MAX_DEPENDENCIES or any(not valid_source_id(value) for value in values):
                raise RecallStopped("saved-context-manifest-invalid")
            required.append(set(values))
        required_memories, required_conversations = required
        for name, target in (("source_memories", required_memories), ("source_conversations", required_conversations)):
            rows = artifact.get(name, [])
            if not isinstance(rows, list) or len(rows) > MAX_DEPENDENCIES:
                raise RecallStopped("saved-context-manifest-invalid")
            for row in rows:
                if not isinstance(row, dict) or not valid_source_id(row.get("id")):
                    raise RecallStopped("saved-context-manifest-invalid")
                target.add(row["id"])
        if not required_memories.issubset(maps[0]) or not required_conversations.issubset(maps[1]):
            raise RecallStopped("saved-context-incomplete-manifest")
        for kind, rows, loader in (("memory", maps[0], self.memory), ("conversation", maps[1], self.conversation)):
            for identifier, expected in rows.items():
                budget.check()
                if kind == "conversation" and isinstance(expected, dict) and dependencies["schema"] == "memory-sources-v2":
                    if not valid_source_id(identifier) or self.raw_conversation is None:
                        raise RecallStopped("saved-context-manifest-invalid")
                    if not self.permitted(kind, {"id": identifier}, budget):
                        raise RecallStopped("saved-context-outside-scope")
                    self.raw_conversation(identifier, expected, budget)
                    continue
                if not valid_source_id(identifier) or not isinstance(expected, str) or len(expected) != 64:
                    raise RecallStopped("saved-context-manifest-invalid")
                actual, metadata = loader(identifier, budget)
                if actual != expected:
                    raise RecallStopped("saved-context-source-changed")
                if not self.permitted(kind, metadata, budget):
                    raise RecallStopped("saved-context-outside-scope")
        raw = dependencies.get("raw_conversations", {})
        if not isinstance(raw, dict) or len(raw) > MAX_DEPENDENCIES:
            raise RecallStopped("saved-context-manifest-limit")
        if dependencies["schema"] == "memory-sources-v2" and not required_conversations.issubset(raw):
            raise RecallStopped("saved-context-incomplete-manifest")
        for identifier, expected in raw.items():
            if not valid_source_id(identifier) or self.raw_conversation is None:
                raise RecallStopped("saved-context-manifest-invalid")
            if not self.permitted("conversation", {"id": identifier}, budget):
                raise RecallStopped("saved-context-outside-scope")
            if maps[1].get(identifier) != expected:
                self.raw_conversation(identifier, expected, budget)
        if artifact.get("profile_used") and "profile" not in dependencies:
            raise RecallStopped("saved-context-incomplete-manifest")
        if "profile" in dependencies:
            if inherited or owner == "profile:default":
                raise RecallStopped("saved-context-profile-cycle")
            _state, profile = self._header("profile:default", budget)
            if revision(profile, "profile") != dependencies["profile"]:
                raise RecallStopped("saved-context-profile-changed")
            self._validate("profile:default", profile, budget, inherited=True)
            for kind in ("memories", "conversations"):
                if any(dependencies[kind].get(key) != value for key, value in profile["source_dependencies"][kind].items()):
                    raise RecallStopped("saved-context-incomplete-inheritance")

    def _register(self, owner, state, text):
        text = text[:8192]
        eid = "saved-" + hashlib.sha256((owner + state["generation"] + text).encode()).hexdigest()[:32]
        kind = "profile" if owner.startswith("profile:") else "dossier"
        row = EvidenceRecord(eid, text, "fallible derived " + kind + "; " + owner, {
            "kind": kind, "owner": owner, "record_key": "[]", "generation": state["generation"],
            "evidence_id": eid, "derived": True, "reviewed": False,
            "excerpt_sha256": hashlib.sha256(text.encode()).hexdigest()})
        self.receipts[eid] = row
        return row

    def _collect(self, query, budget, *, bootstrap=False):
        found, withheld, pending = [], 0, 0
        for owner, path in self.artifacts.items():
            if bootstrap and owner != "profile:default":
                continue
            if source_signature(path) is None:
                continue
            try:
                state, artifact = self._header(owner, budget)
                self._validate(owner, artifact, budget)
            except RecallStopped as exc:
                if exc.reason in {"cancelled", "deadline-exhausted", "query-work-exhausted", "source-bytes-exhausted"}:
                    raise
                withheld += 1
                pending += int(any(word in exc.reason for word in ("pending", "indexing", "unavailable")))
                continue
            text = str(artifact.get("text") or artifact.get("summary") or "").strip()
            if not text:
                continue
            score = score_text(token_counts(query), text + " " + str(artifact.get("query", "")))
            found.append((score, self._register(owner, state, text[:600] if bootstrap else text)))
        found.sort(key=lambda pair: pair[0], reverse=True)
        return EvidenceBatch([row for _score, row in found[:MAX_RECORDS]],
            {"incomplete": bool(withheld or len(found) > MAX_RECORDS), "withheld_artifacts": withheld,
             "pending_artifacts": pending, "candidate_count": len(found)})

    def bootstrap(self, budget):
        return self._collect("", budget, bootstrap=True)

    def search(self, query, budget):
        return self._collect(query, budget)

    def read(self, evidence_id, start, end, budget):
        row = self.receipts.get(evidence_id)
        if row is None:
            raise RecallStopped("saved-context-id-unavailable")
        self.verify(row.source, budget)
        end = min(len(row.text), end if end is not None else len(row.text))
        if not 0 <= start < end <= len(row.text):
            raise RecallStopped("saved-context-span-unavailable")
        return self._register(row.source["owner"], {"generation": row.source["generation"]}, row.text[start:end])

    def verify_dependency(self, source, budget):
        state, artifact = self._header(source.get("owner"), budget)
        if state["generation"] != source.get("generation") or source.get("record_key") != "[]":
            raise RecallStopped("saved-context-source-changed")
        self._validate(source["owner"], artifact, budget)

    def verify(self, source, budget):
        row = self.receipts.get(source.get("evidence_id"))
        if row is None or any(source.get(key) != value for key, value in row.source.items()):
            raise RecallStopped("saved-context-receipt-changed")
        self.verify_dependency(source, budget)
        if "packed_chars" in source and hashlib.sha256(row.text[:source["packed_chars"]].encode()).hexdigest() != source.get("packed_sha256"):
            raise RecallStopped("saved-context-packed-span-changed")
