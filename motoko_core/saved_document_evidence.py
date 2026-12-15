"""Selected topic dossiers and captured repository reports as bounded evidence.

Topic summaries are fallible derivations of indexed snapshots. The complete
source manifest must still validate; raw topic excerpts retain exact source
locators. Repository reports are explicitly captured snapshots, never live Git
observations. Neither adapter executes a command or discovers other corpora.
"""
from __future__ import annotations

import copy
import hashlib
import json

from motoko_core.artifact_read_model import source_signature
from motoko_core.document_evidence import record_key
from motoko_core.evidence import EvidenceBatch, EvidenceRecord, MAX_RECORDS, MAX_TEXT_CHARS
from motoko_core.history_search import RecallStopped
from motoko_core.memory_sources import valid_source_id
from motoko_core.retrieval import score_text, token_counts
from motoko_core.source_access import index_source_boundary_reason


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class SavedDocumentEvidence:
    """Common receipt handling; persistent dependencies retain the exact owner."""
    def __init__(self):
        self.receipts = {}

    def _register(self, text, source, label):
        text = text[:MAX_TEXT_CHARS]
        eid = "saved-doc-" + digest(json.dumps(source, sort_keys=True) + text)[:32]
        row = EvidenceRecord(eid, text, label[:1024], dict(source, evidence_id=eid, excerpt_sha256=digest(text)))
        self.receipts[eid] = row
        return row

    def read(self, evidence_id, start, end, budget):
        row = self.receipts.get(evidence_id)
        if row is None:
            raise RecallStopped("saved-document-id-unavailable")
        self.verify(row.source, budget)
        end = min(len(row.text), end if end is not None else len(row.text))
        if not 0 <= start < end <= len(row.text):
            raise RecallStopped("saved-document-span-unavailable")
        return self._register(row.text[start:end], row.source, row.label)

    def verify(self, source, budget):
        row = self.receipts.get(source.get("evidence_id"))
        if row is None or any(source.get(key) != value for key, value in row.source.items()):
            raise RecallStopped("saved-document-receipt-changed")
        self.verify_dependency(source, budget)
        if "packed_chars" in source and digest(row.text[:source["packed_chars"]]) != source.get("packed_sha256"):
            raise RecallStopped("saved-document-packed-span-changed")


class RepositoryEvidence(SavedDocumentEvidence):
    def __init__(self, selection, *, permitted, authority_token, select_text):
        super().__init__()
        self.selection, self.permitted = selection, permitted
        self.authority_token, self.select_text = authority_token, select_text
        self.loaded = {}

    def scope_token(self, budget):
        budget.check()
        return self.authority_token(budget)

    def describe_scope(self, budget):
        budget.check()
        return {"service": "explicitly attached repository report snapshots",
                "authority": "captured report only; no live Git commands"}

    def _report(self, owner, budget):
        rows = self.selection()
        if owner not in rows:
            raise RecallStopped("repository-report-deselected")
        item = rows[owner]
        if (not isinstance(item.get("content"), str) or len(item["content"]) > 131072
                or not isinstance(item.get("root"), str) or not self.permitted(item["root"])):
            raise RecallStopped("repository-report-unavailable")
        # Reports are already in the active conversation, but all bytes visited
        # by retrieval still count. Reuse only the unchanged request-local copy.
        if owner not in self.loaded or item != self.loaded[owner][0]:
            raw = json.dumps(item, sort_keys=True)
            budget._consume("source_bytes", len(raw.encode()))
            self.loaded[owner] = (copy.deepcopy(item), digest(raw))
        return self.loaded[owner]

    def search(self, query, budget):
        rows, withheld = [], 0
        for owner in self.selection():
            budget.check()
            if len(rows) >= MAX_RECORDS:
                withheld += 1
                continue
            try:
                item, revision = self._report(owner, budget)
            except RecallStopped as exc:
                if exc.reason != "repository-report-unavailable":
                    raise
                withheld += 1
                continue
            selected = self.select_text(query, item["content"], 6000, budget)
            if selected.get("excerpt"):
                rows.append(self._register(selected["excerpt"], {"kind": "repo", "owner": owner,
                    "generation": revision, "path": item["root"], "snapshot": True},
                    "repository report snapshot; captured " + str(item.get("created", "unknown")) +
                    "; " + str(item.get("command", "report")) + "; " + item["root"]))
        return EvidenceBatch(rows, {"incomplete": bool(withheld), "withheld_artifacts": withheld})

    def verify_dependency(self, source, budget):
        budget.check()
        item, revision = self._report(source.get("owner"), budget)
        if revision != source.get("generation") or item["root"] != source.get("path"):
            raise RecallStopped("repository-report-changed")


class TopicEvidence(SavedDocumentEvidence):
    def __init__(self, catalog, artifacts, *, permitted, authority_token, select_text, backfill=False):
        super().__init__()
        self.catalog, self.artifacts = catalog, dict(artifacts)
        self.permitted, self.authority_token, self.select_text = permitted, authority_token, select_text
        self.validated = {}
        self.backfill = backfill

    def _legacy_proof(self, owner, generation, key, budget, *, save=None):
        """Optional derived v1 receipts live in the topic-owned projection DB.

        Ordinary reads never create tables. Source replacement/deletion removes
        this owned DB, including proofs. A light tick adds at most one proof.
        """
        with self.catalog.model(owner).connection(write=save is not None) as db:
            if db is None:
                raise RecallStopped("topic-projection-pending")
            with db, budget.sql(db):
                if save is not None:
                    db.execute("CREATE TABLE IF NOT EXISTS topic_excerpt_proofs_v1("
                               "generation TEXT NOT NULL,key TEXT NOT NULL,index_generation TEXT NOT NULL,"
                               "content_digest TEXT NOT NULL,PRIMARY KEY(generation,key))")
                    db.execute("INSERT OR REPLACE INTO topic_excerpt_proofs_v1 VALUES (?,?,?,?)",
                               (generation, key, *save))
                    return save
                if not db.execute("SELECT 1 FROM sqlite_master WHERE name='topic_excerpt_proofs_v1'").fetchone():
                    return None
                row = db.execute("SELECT index_generation,content_digest FROM topic_excerpt_proofs_v1 WHERE generation=? AND key=?",
                                 (generation, key)).fetchone()
                if row:
                    budget._consume("source_bytes", sum(len(value.encode()) for value in row))
                    return tuple(row)
                return None

    def scope_token(self, budget):
        return [self.authority_token(budget), {key: source_signature(path) for key, path in self.artifacts.items()}]

    def describe_scope(self, budget):
        return {"service": "explicitly attached topic summaries and their source excerpts",
                "artifacts": [{"owner": owner, **self.catalog.status(owner, budget=budget)} for owner in self.artifacts],
                "authority": "summaries are fallible; excerpts are indexed snapshots"}

    def _dependencies_current(self, dependencies, budget):
        for owner, generation, paths in dependencies:
            state = self.catalog.status(owner, budget=budget)
            if not state["ready"] or state["generation"] != generation:
                raise RecallStopped("topic-source-changed")
            for path, signature, requires_approval in paths:
                if (requires_approval and not self.permitted(path)) or source_signature(path) != signature:
                    raise RecallStopped("topic-source-changed")

    def _topic(self, owner, budget):
        if owner not in self.artifacts:
            raise RecallStopped("topic-deselected")
        state = self.catalog.status(owner, budget=budget)
        if not state["ready"]:
            raise RecallStopped("topic-projection-pending")
        cache = self.validated.get((owner, state["generation"]))
        if cache is not None:
            self._dependencies_current(cache[2], budget)
            return state, *cache[:2]
        header = self.catalog.read(owner, "[]", budget=budget)["metadata"]
        if (header.get("source_manifest") not in (None, "topic-sources-v1")
                or not isinstance(header.get("summary", ""), str)
                or not isinstance(header.get("summary_artifact"), dict)):
            raise RecallStopped("topic-invalid-manifest")
        references = header.get("source_indexes")
        if (not isinstance(references, list) or not 1 <= len(references) <= 32
                or any(not isinstance(row, dict) or not valid_source_id(row.get("id")) for row in references)):
            raise RecallStopped("topic-invalid-manifest")
        declared = {row["id"] for row in references}
        selected = self.catalog.select(owner, kind="evidence", limit=80, budget=budget)
        if (selected["coverage"]["incomplete"] or not selected["keys"]
                or header.get("selected_chunk_count") != len(selected["keys"])):
            raise RecallStopped("topic-incomplete-manifest")
        rows, dependencies, index_headers, files = [], {}, {}, {}
        # Restore canonical array order (lexical record keys put 10 before 2).
        keys = sorted(selected["keys"], key=lambda key: json.loads(key)[1])
        for key in keys:
            budget.check()
            row = self.catalog.read(owner, key, budget=budget)["metadata"]
            identifier, path = row.get("index"), row.get("path")
            excerpt = row.get("excerpt")
            if not isinstance(identifier, str) or identifier not in declared or not isinstance(path, str) or not self.permitted(path):
                raise RecallStopped("topic-source-revoked")
            if not isinstance(excerpt, str) or not excerpt or digest(excerpt) != row.get("excerpt_sha256"):
                raise RecallStopped("topic-excerpt-changed")
            index_owner = "index:" + identifier
            if index_owner not in index_headers:
                index_state = self.catalog.status(index_owner, budget=budget)
                if not index_state["ready"]:
                    raise RecallStopped("topic-source-pending")
                index = self.catalog.read(index_owner, "[]", budget=budget)["metadata"]
                if not self.permitted(index.get("root", "")) or index_source_boundary_reason(index):
                    raise RecallStopped("topic-source-revoked")
                index_headers[index_owner] = index
                dependencies[index_owner] = [index_state["generation"], [(index["root"], source_signature(index["root"]), True)]]
            index = index_headers[index_owner]
            found = self.catalog.select(index_owner, field="locator", values=[record_key([path, str(row.get("chunk"))])],
                                        limit=2, budget=budget)
            if len(found["keys"]) != 1:
                raise RecallStopped("topic-source-unavailable")
            chunk_key = found["keys"][0]
            parent = record_key(json.loads(chunk_key)[:2])
            file_key = (index_owner, parent)
            if file_key not in files:
                files[file_key] = self.catalog.read(index_owner, parent, budget=budget)["metadata"]
            file = files[file_key]
            if file.get("path") != path or index_source_boundary_reason(dict(index, files=[file])):
                raise RecallStopped("topic-source-revoked")
            modern = header.get("source_manifest") == "topic-sources-v1"
            proof = self._legacy_proof(owner, state["generation"], key, budget) if not modern else None
            chunk = self.catalog.read(index_owner, chunk_key, budget=budget, metadata_only=True)
            metadata = chunk["metadata"]
            if row.get("chunk_summary", "") != metadata.get("summary", "") or row.get("file_summary", "") != file.get("summary", ""):
                raise RecallStopped("topic-summary-source-changed")
            if modern:
                if (not row.get("content_sha256") or row["content_sha256"] != chunk["digest"]
                        or row["content_sha256"] != metadata.get("content_sha256")):
                    raise RecallStopped("topic-source-changed")
            elif proof != (dependencies[index_owner][0], chunk["digest"]):
                # Legacy manifests lack the complete chunk hash. Reproduce the
                # original deterministic excerpt; a prefix/substring guess is
                # insufficient because excerpts can concatenate distant spans.
                chunk = self.catalog.read(index_owner, chunk_key, budget=budget)
                selected_text = self.select_text(header.get("retrieval_query") or header.get("query", ""),
                                                 chunk["text"], 6000, budget)
                if selected_text.get("excerpt") != excerpt:
                    raise RecallStopped("topic-legacy-source-changed")
                if self.backfill:
                    current = self.catalog.status(index_owner, budget=budget)
                    if not current["ready"] or current["generation"] != dependencies[index_owner][0]:
                        raise RecallStopped("topic-source-changed")
                    self._legacy_proof(owner, state["generation"], key, budget,
                        save=(current["generation"], chunk["digest"]))
                    raise RecallStopped("topic-proof-progress")
            paths = dependencies[index_owner][1]
            paths.append((path, source_signature(path), True))
            if metadata.get("_content_source"):
                signature = metadata.get("_content_signature")
                if source_signature(metadata["_content_source"]) != signature:
                    raise RecallStopped("topic-cache-changed")
                paths.append((metadata["_content_source"], signature, False))
            rows.append((key, row))
        evidence_source = "\n\n".join(f"{row.get('index', '')}:{row.get('path', '')}:{row.get('chunk', '')}:{row.get('excerpt_sha256', '')}" for _key, row in rows)
        if header.get("summary_artifact", {}).get("source_sha256") != digest(evidence_source):
            raise RecallStopped("topic-summary-manifest-changed")
        dependencies = [(key, value[0], value[1]) for key, value in dependencies.items()]
        self._dependencies_current(dependencies, budget)
        self.validated[(owner, state["generation"])] = (header, rows, dependencies)
        return state, header, rows

    def maintain(self, owner, budget):
        if not self.backfill:
            raise ValueError("topic proof maintenance requires a light-lane adapter")
        try:
            self._topic(owner, budget)
        except RecallStopped as exc:
            if not exc.reason.startswith(("topic-", "artifact-")):
                raise
            return {"ready": False, "reason": exc.reason}
        return {"ready": True, "reason": "ready"}

    def search(self, query, budget):
        found, withheld = [], 0
        for owner in self.artifacts:
            try:
                state, header, rows = self._topic(owner, budget)
            except RecallStopped as exc:
                if not exc.reason.startswith(("topic-", "artifact-")):
                    raise
                withheld += 1
                continue
            base = {"kind": "topic", "owner": owner, "generation": state["generation"], "snapshot": True}
            summary = header.get("summary", "")
            if summary:
                found.append((score_text(token_counts(query), summary), self._register(summary,
                    dict(base, record_key="[]", derived=True), "fallible topic summary; " + owner)))
            for key, row in rows:
                found.append((score_text(token_counts(query), row["excerpt"]), self._register(row["excerpt"],
                    dict(base, record_key=key, path=row["path"], derived=False),
                    f"topic source excerpt; indexed snapshot; {row['path']}; chunk {row.get('chunk')}")))
        found.sort(key=lambda pair: pair[0], reverse=True)
        return EvidenceBatch([row for _score, row in found[:MAX_RECORDS]],
            {"incomplete": bool(withheld or len(found) > MAX_RECORDS), "withheld_artifacts": withheld})

    def verify_dependency(self, source, budget):
        state, _header, rows = self._topic(source.get("owner"), budget)
        keys = {"[]", *(key for key, _row in rows)}
        if source.get("generation") != state["generation"] or source.get("record_key") not in keys:
            raise RecallStopped("topic-receipt-changed")
