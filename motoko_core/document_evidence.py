"""Bounded candidate selection feeding the existing hybrid HRAG service.

The derived catalog is a read accelerator, never a new source of authority.
The facade supplies exact selected artifact paths, current approval checks and
an environment whose I/O/model callbacks charge the same request budget.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

from motoko_core.artifact_read_model import source_signature
from motoko_core.evidence import EvidenceBatch, EvidenceRecord, MAX_RECORDS, MAX_TEXT_CHARS
from motoko_core.history_search import RecallStopped
from motoko_core.retrieval_planner import build_retrieval_plan
from motoko_core.retrieval_service import retrieve_index_hybrid
from motoko_core.source_access import index_source_boundary_reason


def record_key(path):
    return json.dumps(path, separators=(",", ":"))


class DocumentEvidence:
    def __init__(self, catalog, *, indexes, files=(), permitted, environment,
                 read_file, select_text, authority_token, semantic_candidates=None):
        if len(indexes) + len(files) > 32:
            raise ValueError("document attachment limit exceeded")
        self.catalog = catalog
        self.indexes = dict(indexes)
        self.files = tuple(str(pathlib.Path(path).absolute()) for path in files)
        self.permitted = permitted
        self.environment = environment
        self.read_file = read_file
        self.select_text = select_text
        self.authority_token = authority_token
        self.semantic_candidates = semantic_candidates
        self.receipts = {}
        self.diagnostics = []

    def scope_token(self, budget):
        budget.check()
        return {"authority": self.authority_token(budget),
                "indexes": {owner: [str(path), source_signature(path)] for owner, path in self.indexes.items()},
                "files": {path: [source_signature(path) if self.permitted(path) else None,
                                  bool(self.permitted(path))] for path in self.files}}

    def describe_scope(self, budget):
        states = {owner: self.catalog.status(owner, budget=budget) for owner in self.indexes}
        return {"service": "document HRAG: lexical, path, Org structure, dates, evidence, approved model ranking",
                "indexes": [{"id": owner, "ready": state["ready"], "coverage": state["reason"]}
                            for owner, state in states.items()],
                "files": list(self.files), "scope": "explicit attachments and approved current-directory selection"}

    def _candidate_keys(self, owner, query, budget):
        plan = build_retrieval_plan(query)
        features = plan.get("query_features", {})
        structural = plan.get("structural", {})
        temporal = plan.get("temporal", {})
        selected, truncated = [], False

        def add(result):
            nonlocal truncated
            truncated |= bool(result["coverage"].get("incomplete"))
            for key in result["keys"]:
                if key not in selected:
                    selected.append(key)

        # Protected dates/structure enter before lexical candidates. HRAG still
        # performs its full source-linked filtering and mandatory-date packing.
        exact_dates = temporal.get("exact_dates") or features.get("exact_dates") or []
        recent = temporal.get("recent_section_count") or features.get("recent_section_count") or 0
        paths = [str(path).casefold() for path in features.get("path_mentions", [])[:16]]
        constraints = [("path", paths)] if paths else []
        if exact_dates or recent:
            add(self.catalog.select(owner, field="date", values=exact_dates[:16], newest=not exact_dates,
                                    budget=budget, limit=32, constraints=constraints))
        structural_constraints = list(constraints)
        for field, name in (("tag", "tags"), ("todo", "todo_states"), ("priority", "priorities")):
            values = [str(value).casefold() for value in structural.get(name, [])[:16]]
            if values:
                if field == "tag":
                    structural_constraints.extend((field, [value]) for value in values)
                else:
                    structural_constraints.append((field, values))
        structural_constraints.extend(("flag", [flag]) for flag, wanted in structural.get("flags", {}).items() if wanted)
        if structural_constraints:
            field, values = structural_constraints[0]
            add(self.catalog.select(owner, field=field, values=values, budget=budget, limit=32,
                                    constraints=structural_constraints[1:8]))
            truncated |= len(structural_constraints) > 8
        vector_report = None
        if self.semantic_candidates is not None:
            vector_report = self.semantic_candidates(owner, query, budget)
            truncated |= bool((vector_report or {}).get("incomplete"))
            verified_vectors = []
            for row in (vector_report or {}).get("rows", [])[:32]:
                if not self.permitted(row.get("path", "")):
                    truncated = True
                    continue
                locator = record_key([row.get("path", ""), str(row.get("chunk", ""))])
                found = self.catalog.select(owner, field="locator", values=[locator], budget=budget, limit=2)
                valid = [key for key in found["keys"] if row.get("content_sha256") and
                         self.catalog.read(owner, key, budget=budget)["metadata"].get("content_sha256") == row["content_sha256"]]
                if valid:
                    add(dict(found, keys=valid))
                    verified_vectors.append(row)
                else:
                    truncated = True
            if vector_report is not None:
                vector_report = dict(vector_report, rows=verified_vectors)
        add(self.catalog.candidates(owner, query, budget=budget, limit=32))
        if not selected:
            add(self.catalog.select(owner, kind="chunk", budget=budget, limit=2))
        # File-summary matches are navigation to a bounded child page.
        chunks = []
        for key in selected[:64]:
            path = json.loads(key)
            if len(path) == 2 and path[0] == "files":
                children = self.catalog.select(owner, field="parent", values=[key], budget=budget, limit=8)
                truncated |= children["coverage"].get("incomplete", False)
                chunks.extend(k for k in children["keys"] if k not in chunks)
            elif len(path) == 4 and path[0] == "files" and path[2] == "chunks" and key not in chunks:
                chunks.append(key)
        return chunks[:32], truncated or len(selected) > 64 or len(chunks) > 32, vector_report

    def _index(self, owner, query, budget):
        state = self.catalog.status(owner, budget=budget)
        if not state["ready"]:
            return [], {"incomplete": True, "pending_artifacts": 1}
        header = self.catalog.read(owner, "[]", budget=budget)["metadata"]
        root = str(header.get("root", ""))
        if not root or not self.permitted(root) or index_source_boundary_reason(header):
            return [], {"incomplete": True, "withheld_artifacts": 1}
        keys, truncated, vector_report = self._candidate_keys(owner, query, budget)
        files, record_keys, signatures = {}, {}, {}
        for key in keys:
            budget.check()
            parent = record_key(json.loads(key)[:2])
            if parent not in files:
                metadata = self.catalog.read(owner, parent, budget=budget)["metadata"]
                path = str(metadata.get("path", ""))
                if not self.permitted(path) or index_source_boundary_reason(dict(header, files=[metadata])):
                    truncated = True
                    continue
                files[parent] = dict(metadata, chunks=[])
                signatures[path] = source_signature(path)
            row = self.catalog.read(owner, key, budget=budget)
            truncated |= bool(row["metadata"].get("_attributes_incomplete"))
            if not row["text"]:
                truncated = True
                continue
            chunk = dict(row["metadata"], content=row["text"])
            file = files[parent]
            chunk["path"] = file["path"]
            file["chunks"].append(chunk)
            record_keys[(file["path"], str(chunk.get("chunk", "")))] = key
        index = dict(header, files=list(files.values()))
        if not record_keys:
            return [], {"incomplete": truncated, "candidate_count": 0}
        result = retrieve_index_hybrid(index, query, self.environment(index, budget, vector_report))
        result.diagnostics["semantic_approximate"] = bool((vector_report or {}).get("approximate"))
        result.diagnostics["semantic_incomplete"] = bool((vector_report or {}).get("incomplete"))
        self.diagnostics.append(result.diagnostics)
        rows = []
        for passage in result.passages[:MAX_RECORDS]:
            source = passage["source"]
            key = record_keys[(source["path"], str(source["chunk"]))]
            receipt = dict(source, owner=owner, record_key=key, generation=state["generation"],
                           source_signature=signatures[source["path"]], root=root,
                           snapshot=True, coverage_incomplete=truncated)
            chunk_row = self.catalog.read(owner, key, budget=budget)
            for name in ("_content_source", "_content_signature"):
                if name in chunk_row["metadata"]:
                    receipt[name] = chunk_row["metadata"][name]
            if receipt.get("_content_source") and source_signature(receipt["_content_source"]) != receipt.get("_content_signature"):
                raise RecallStopped("document-cache-changed")
            rows.append(self._register(passage["text"], receipt,
                f"indexed snapshot; {source['path']}; chunk {source['chunk']}"))
        return rows, {"incomplete": truncated, "candidate_count": len(record_keys),
                      "hybrid": True, "semantic": bool(vector_report)}

    def _register(self, text, source, label):
        text = text[:MAX_TEXT_CHARS]
        identity = json.dumps(source, sort_keys=True) + "\n" + text
        eid = "doc-" + hashlib.sha256(identity.encode()).hexdigest()[:32]
        row = EvidenceRecord(eid, text, label[:1024], dict(source, evidence_id=eid,
                             excerpt_sha256=hashlib.sha256(text.encode()).hexdigest()))
        self.receipts[eid] = row
        return row

    def search(self, query, budget):
        rows, coverage = [], {"incomplete": False, "candidate_count": 0, "pending_artifacts": 0}
        for path in self.files:
            budget.check()
            if len(rows) >= MAX_RECORDS:
                coverage["incomplete"] = True
                break
            if not self.permitted(path):
                coverage["incomplete"] = True
                continue
            before = source_signature(path)
            if before is None:
                coverage["incomplete"] = True
                continue
            content, complete = self.read_file(path, budget)
            selection = self.select_text(query, content, min(MAX_TEXT_CHARS, 6000), budget)
            if source_signature(path) != before:
                raise RecallStopped("document-source-changed")
            if selection.get("excerpt"):
                rows.append(self._register(selection["excerpt"], {"kind": "file", "path": path,
                    "source_signature": before, "snapshot": False,
                    "excerpt_spans": selection.get("spans", []), "coverage_incomplete": not complete}, "current file; " + path))
            coverage["incomplete"] |= not complete
        for owner in self.indexes:
            budget.check()
            if len(rows) >= MAX_RECORDS:
                coverage["incomplete"] = True
                break
            found, report = self._index(owner, query, budget)
            coverage["incomplete"] |= report.get("incomplete", False) or len(rows) + len(found) > MAX_RECORDS
            for field in ("candidate_count", "pending_artifacts", "withheld_artifacts"):
                coverage[field] = coverage.get(field, 0) + report.get(field, 0)
            rows.extend(found[:MAX_RECORDS - len(rows)])
        return EvidenceBatch(rows, coverage)

    def read(self, evidence_id, start, end, budget):
        if evidence_id not in self.receipts:
            raise RecallStopped("document-evidence-id-unavailable")
        row = self.receipts[evidence_id]
        self.verify(row.source, budget)
        end = min(len(row.text), end if end is not None else start + MAX_TEXT_CHARS)
        if not 0 <= start < end <= len(row.text):
            raise RecallStopped("document-span-unavailable")
        # Reads refer to the returned passage, not guessed offsets in a live
        # file or in a concatenation of separately selected HRAG spans.
        return self._register(row.text[start:end], dict(row.source, passage_start=start,
                              passage_end=end), row.label)

    def verify(self, source, budget):
        budget.check()
        row = self.receipts.get(source.get("evidence_id"))
        if row is None or any(source.get(key) != value for key, value in row.source.items()):
            raise RecallStopped("document-receipt-changed")
        path = source["path"]
        if not self.permitted(path) or source_signature(path) != source["source_signature"]:
            raise RecallStopped("document-source-changed")
        if source.get("owner"):
            state = self.catalog.status(source["owner"], budget=budget)
            if (not state["ready"] or state["generation"] != source["generation"]
                    or not self.permitted(source["root"])):
                raise RecallStopped("document-artifact-changed")
        if source.get("_content_source") and source_signature(source["_content_source"]) != source.get("_content_signature"):
            raise RecallStopped("document-cache-changed")
        if "packed_chars" in source:
            packed = row.text[:source["packed_chars"]]
            if hashlib.sha256(packed.encode()).hexdigest() != source.get("packed_sha256"):
                raise RecallStopped("document-packed-span-changed")

    def verify_dependency(self, source, budget):
        """Validate a content-free receipt retained by a working draft.

        Unlike model reads this does not require an in-process evidence ID; it
        re-establishes exact artifact identity, selection and source provenance.
        """
        budget.check()
        path = source.get("path")
        owner = source.get("owner")
        if not isinstance(path, str) or not self.permitted(path):
            raise RecallStopped("document-dependency-revoked")
        if source_signature(path) != source.get("source_signature"):
            raise RecallStopped("document-dependency-changed")
        if owner:
            if owner not in self.indexes:
                raise RecallStopped("document-dependency-deselected")
            state = self.catalog.status(owner, budget=budget)
            if not state["ready"] or state["generation"] != source.get("generation"):
                raise RecallStopped("document-dependency-changed")
            key = source.get("record_key")
            if not isinstance(key, str) or len(key) > 256:
                raise RecallStopped("document-dependency-invalid")
            positions = json.loads(key)
            if len(positions) != 4 or positions[0] != "files" or positions[2] != "chunks":
                raise RecallStopped("document-dependency-invalid")
            header = self.catalog.read(owner, "[]", budget=budget)["metadata"]
            file = self.catalog.read(owner, record_key(positions[:2]), budget=budget)["metadata"]
            if file.get("path") != path or index_source_boundary_reason(dict(header, files=[file])):
                raise RecallStopped("document-dependency-invalid")
            chunk = self.catalog.read(owner, key, budget=budget)["metadata"]
            if chunk.get("_content_source") and source_signature(chunk["_content_source"]) != chunk.get("_content_signature"):
                raise RecallStopped("document-dependency-changed")
        elif path not in self.files:
            raise RecallStopped("document-dependency-deselected")
