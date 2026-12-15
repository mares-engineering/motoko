"""Rebuildable SQLite projections for bounded document and memory retrieval.

Canonical JSON artifacts remain authoritative. Conversion reads fixed byte pages
and checkpoints the JSON parser, UTF-8 decoder, record cursor and source identity
in one transaction. An edited source starts a new generation; old rows are never
queried as current and are garbage-collected in bounded pages. Unknown schemas
fail visibly rather than being relabelled. No model calls happen here.
"""

from __future__ import annotations

import codecs
import collections
import contextlib
import hashlib
import json
import os
import pathlib
import re
import sqlite3
import stat
import uuid

from motoko_core.history_search import RecallBudget, RecallStopped
from motoko_core.json_projection import JSONProjection, ProjectionError
from motoko_core.state import ensure_private_dir

SCHEMA = 3
PAGE_BYTES = 32768
MAX_RECORD_BYTES = 524288
PATTERNS = [("files", "*", "chunks", "*"), ("files", "*"), ("rows", "*"),
            ("chunks", "*"), ("evidence", "*"), ("memories", "*"), ("sources", "*")]


def fingerprint(value):
    return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns]


def source_signature(path):
    try:
        value = pathlib.Path(path).stat(follow_symlinks=False)
    except OSError:
        return None
    return fingerprint(value) if stat.S_ISREG(value.st_mode) else None


def _terms(text):
    return collections.Counter(re.findall(r"[^\W_]+", text.casefold())[:2048])


def _record_kind(path):
    if not path:
        return "header"
    return {"files": "file", "chunks": "chunk", "rows": "row", "evidence": "evidence",
            "memories": "memory", "sources": "source"}.get(path[-2], "row")


class ArtifactReadModel:
    def __init__(self, path):
        self.path = pathlib.Path(path).absolute()

    @contextlib.contextmanager
    def connection(self, *, write=False):
        if not write and not self.path.exists():
            yield None
            return
        if write:
            ensure_private_dir(self.path.parent)
        db = sqlite3.connect(str(self.path) if write else self.path.as_uri() + "?mode=ro",
                             uri=not write, timeout=0.1)
        db.row_factory = sqlite3.Row
        try:
            if write:
                self.path.chmod(0o600)
                db.execute("PRAGMA synchronous=FULL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and write:
                if db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise ValueError("unrecognized artifact read model; rebuild the derived catalog")
                db.executescript("""
                    BEGIN IMMEDIATE;
                    CREATE TABLE artifacts(owner TEXT PRIMARY KEY, path TEXT NOT NULL, signature TEXT NOT NULL,
                        generation TEXT NOT NULL, offset INTEGER NOT NULL, decoder_pending TEXT NOT NULL,
                        parser TEXT NOT NULL, complete INTEGER NOT NULL, error TEXT NOT NULL);
                    CREATE TABLE records(owner TEXT NOT NULL, generation TEXT NOT NULL, key TEXT NOT NULL,
                        kind TEXT NOT NULL, metadata TEXT NOT NULL, text TEXT NOT NULL, digest TEXT NOT NULL,
                        PRIMARY KEY(owner,generation,key));
                    CREATE INDEX records_kind ON records(owner,generation,kind,key);
                    CREATE INDEX records_digest ON records(digest);
                    CREATE TABLE postings(owner TEXT NOT NULL, generation TEXT NOT NULL, term TEXT NOT NULL,
                        key TEXT NOT NULL, frequency INTEGER NOT NULL,
                        PRIMARY KEY(owner,generation,term,key));
                    CREATE INDEX postings_record ON postings(owner,generation,key);
                    CREATE TABLE attributes(owner TEXT NOT NULL, generation TEXT NOT NULL,
                        field TEXT NOT NULL, value TEXT NOT NULL, key TEXT NOT NULL,
                        PRIMARY KEY(owner,generation,field,value,key));
                    CREATE INDEX attributes_record ON attributes(owner,generation,key);
                    PRAGMA user_version=3;
                    COMMIT;
                """)
            elif version in {1, 2}:
                if not write:
                    # Conversion is light-lane work; reads never upgrade a
                    # database or pretend old lexical-only rows have attributes.
                    yield None
                    return
                db.executescript("""
                    BEGIN IMMEDIATE;
                    CREATE TABLE IF NOT EXISTS attributes(owner TEXT NOT NULL, generation TEXT NOT NULL,
                        field TEXT NOT NULL, value TEXT NOT NULL, key TEXT NOT NULL,
                        PRIMARY KEY(owner,generation,field,value,key));
                    CREATE INDEX IF NOT EXISTS attributes_record ON attributes(owner,generation,key);
                    UPDATE artifacts SET signature='null';
                    PRAGMA user_version=3;
                    COMMIT;
                """)
                # maintain() starts a new generation from canonical artifacts,
                # retaining bounded parsing and old-generation cleanup pages.
            elif version != SCHEMA:
                raise ValueError("unsupported artifact read model schema; rebuild the derived catalog")
            yield db
        finally:
            db.close()

    def status(self, owner, *, budget=None):
        budget = budget or RecallBudget(max_seconds=2)
        with self.connection() as db:
            if db is None:
                return {"ready": False, "indexed": 0, "reason": "pending"}
            with budget.sql(db):
                row = db.execute("SELECT path,signature,generation,offset,complete,error FROM artifacts WHERE owner=?", (owner,)).fetchone()
                if row is None:
                    return {"ready": False, "indexed": 0, "reason": "pending"}
                current = source_signature(row["path"]) == json.loads(row["signature"])
                return {"ready": bool(current and row["complete"] and not row["error"]),
                        "generation": row["generation"], "offset": row["offset"],
                        "reason": "source-changed" if not current else row["error"] or ("ready" if row["complete"] else "indexing")}

    def maintain(self, owner, source, *, budget=None, max_bytes=262144, max_records=128, enrich=None):
        """Advance one canonical artifact. The code-owned enrich callback is bounded.

        enrich(path, metadata, budget) may read an owned chunk by exact reference;
        it must never enumerate other artifacts or make model calls.
        """
        if not isinstance(owner, str) or not 1 <= len(owner) <= 256 or max_bytes < 1 or not 1 <= max_records <= 1024:
            raise ValueError("invalid artifact projection limits")
        source = pathlib.Path(source).absolute()
        budget = budget or RecallBudget(max_seconds=1, max_vm_steps=500000)
        budget.check()
        signature = source_signature(source)
        if signature is None:
            return {"ready": False, "reason": "source-unavailable", "records": 0}
        signature_json = json.dumps(signature)
        with self.connection(write=True) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM artifacts WHERE owner=?", (owner,)).fetchone()
            if row is None or row["path"] != str(source) or row["signature"] != signature_json:
                parser = JSONProjection(PATTERNS)
                row = {"owner": owner, "path": str(source), "signature": signature_json,
                       "generation": uuid.uuid4().hex, "offset": 0, "decoder_pending": "",
                       "parser": json.dumps(parser.checkpoint()), "complete": 0, "error": ""}
                db.execute("INSERT OR REPLACE INTO artifacts VALUES (?,?,?,?,?,?,?,?,?)", tuple(row.values()))
            else:
                row = dict(row)
                parser = JSONProjection(PATTERNS, json.loads(row["parser"]))
            self._gc(db, owner, row["generation"], 1, budget)
            if row["complete"] or row["error"]:
                return {"ready": bool(row["complete"] and not row["error"]), "records": 0,
                        "reason": row["error"] or "ready"}
            decoder = codecs.getincrementaldecoder("utf-8")()
            decoder.setstate((bytes.fromhex(row["decoder_pending"]), 0))
            descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            written, consumed, error = 0, 0, ""
            try:
                with os.fdopen(descriptor, "rb") as stream:
                    if fingerprint(os.fstat(stream.fileno())) != signature:
                        raise RecallStopped("artifact-source-changed")
                    stream.seek(row["offset"])
                    while written < max_records:
                        budget.check()
                        final = row["offset"] >= signature[2]
                        # Drain checkpointed input before reading another page.
                        previous_parser = parser.checkpoint()
                        db.execute("SAVEPOINT projection_record")
                        try:
                            events = parser.feed(final=final, max_records=1, check=budget.check)
                            for event in events:
                                value = event["value"]
                                if enrich is not None:
                                    value = enrich(event["path"], value, budget)
                                self._insert(db, owner, row["generation"], event["path"], value, budget)
                        except RecallStopped:
                            db.execute("ROLLBACK TO projection_record")
                            parser = JSONProjection(PATTERNS, previous_parser)
                            raise
                        finally:
                            db.execute("RELEASE projection_record")
                        written += len(events)
                        if parser.state["done"] and final:
                            row["complete"] = 1
                            break
                        if written >= max_records or consumed >= max_bytes:
                            break
                        if events:
                            continue
                        remaining = budget.max_source_bytes - budget.source_bytes
                        if remaining <= 0:
                            raise RecallStopped("source-bytes-exhausted")
                        raw = stream.read(min(PAGE_BYTES, max_bytes - consumed, remaining))
                        budget._consume("source_bytes", len(raw))
                        consumed += len(raw)
                        row["offset"] += len(raw)
                        text = decoder.decode(raw, final=row["offset"] >= signature[2])
                        if not raw and not final:
                            raise RecallStopped("artifact-source-changed")
                        # Appending is bounded; actual parsing/record insertion is
                        # done at the start of the next iteration.
                        parser.state["buffer"] += text
                    if fingerprint(os.fstat(stream.fileno())) != signature or source_signature(source) != signature:
                        raise RecallStopped("artifact-source-changed")
            except RecallStopped as exc:
                if exc.reason == "artifact-source-changed":
                    raise
                # Completed records survive cancellation or work exhaustion.
                # The interrupted record and parser advance rolled back together.
                error = ""
            except (ProjectionError, UnicodeError):
                error = "unsupported-or-invalid-source-json"
                # A malformed/oversized parser state is not itself a valid
                # checkpoint. Keep the visible error until the source changes.
                parser = JSONProjection(PATTERNS)
            row["decoder_pending"] = decoder.getstate()[0].hex()
            db.execute("UPDATE artifacts SET offset=?,decoder_pending=?,parser=?,complete=?,error=? WHERE owner=?",
                (row["offset"], row["decoder_pending"], json.dumps(parser.checkpoint()), row["complete"], error, owner))
            return {"ready": bool(row["complete"] and not error), "records": written, "bytes": consumed,
                    "offset": row["offset"], "total_bytes": signature[2], "reason": error or ("ready" if row["complete"] else "indexing")}

    def _insert(self, db, owner, generation, path, value, budget):
        metadata = dict(value) if isinstance(value, dict) else {"value": value}
        if len(path) == 2 and path[0] == "memories":
            from motoko_core.memory import normalize_memory_row
            metadata = normalize_memory_row(metadata, int(path[1]) + 1)
        attributes = metadata.pop("_retrieval_attributes", [])
        text = str(metadata.pop("content", metadata.get("text", "")))
        encoded = json.dumps(metadata, ensure_ascii=False)
        if len(encoded.encode()) + len(text.encode()) > MAX_RECORD_BYTES:
            raise ProjectionError("projected record exceeds byte budget")
        key, kind = json.dumps(path, separators=(",", ":")), _record_kind(path)
        digest = hashlib.sha256(text.encode()).hexdigest()
        with budget.sql(db):
            db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?,?,?,?,?)",
                       (owner, generation, key, kind, encoded, text, digest))
            db.execute("DELETE FROM postings WHERE owner=? AND generation=? AND key=?", (owner, generation, key))
            terms = _terms(text + " " + encoded)
            db.executemany("INSERT INTO postings VALUES (?,?,?,?,?)",
                           [(owner, generation, term[:120], key, frequency) for term, frequency in terms.items() if len(term) <= 120])
            attrs = [("parent", json.dumps(path[:-2], separators=(",", ":")))] if path else []
            if metadata.get("path"):
                source = str(metadata["path"])
                attrs.extend([("path", source.casefold()), ("path", pathlib.Path(source).name.casefold())])
                if "chunk" in metadata:
                    attrs.append(("locator", json.dumps([source, str(metadata["chunk"])], separators=(",", ":"))))
            if metadata.get("id"):
                attrs.append(("id", str(metadata["id"])))
            if metadata.get("pinned"):
                attrs.append(("pinned", "true"))
            if kind == "memory":
                attrs.append(("importance", str(metadata.get("importance", 3))))
            for name in ("date", "todo", "priority"):
                if metadata.get(name):
                    attrs.append((name, str(metadata[name]).casefold()))
            tags = metadata.get("tags")
            attrs.extend(("tag", str(tag).casefold()) for tag in (tags[:64] if isinstance(tags, list) else []))
            attrs.extend((str(name), str(value)) for name, value in attributes[:256])
            db.execute("DELETE FROM attributes WHERE owner=? AND generation=? AND key=?", (owner, generation, key))
            db.executemany("INSERT OR IGNORE INTO attributes VALUES (?,?,?,?,?)",
                           [(owner, generation, name, value, key) for name, value in attrs
                            if len(name) <= 32 and len(value) <= 4096])

    def maintain_jsonl(self, owner, source, *, budget=None, max_bytes=262144, max_records=128):
        """Checkpoint complete memory rows and partial lines in the light lane."""
        if not 1 <= max_records <= 1024 or max_bytes < 1:
            raise ValueError("invalid memory projection limits")
        budget = budget or RecallBudget(max_seconds=1, max_vm_steps=500000)
        source = pathlib.Path(source).absolute()
        signature = source_signature(source)
        if signature is None:
            return {"ready": False, "reason": "source-unavailable", "records": 0}
        signature_json = json.dumps(signature)
        with self.connection(write=True) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM artifacts WHERE owner=?", (owner,)).fetchone()
            if row is None or row["path"] != str(source) or row["signature"] != signature_json:
                row = dict(owner=owner, path=str(source), signature=signature_json,
                           generation=uuid.uuid4().hex, offset=0, decoder_pending="",
                           parser=json.dumps({"format": "jsonl", "row": 0}), complete=0, error="")
                db.execute("INSERT OR REPLACE INTO artifacts VALUES (?,?,?,?,?,?,?,?,?)", tuple(row.values()))
            else:
                row = dict(row)
            state = json.loads(row["parser"])
            if state.get("format") != "jsonl":
                raise ValueError("artifact projection format changed; rebuild the derived catalog")
            self._gc(db, owner, row["generation"], 1, budget)
            if row["complete"] or row["error"]:
                return {"ready": bool(row["complete"] and not row["error"]), "records": 0,
                        "reason": row["error"] or "ready"}
            count, consumed, error = 0, 0, ""
            pending = bytes.fromhex(row["decoder_pending"])
            descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                with os.fdopen(descriptor, "rb") as stream:
                    if fingerprint(os.fstat(stream.fileno())) != signature:
                        raise RecallStopped("artifact-source-changed")
                    stream.seek(row["offset"])
                    while count < max_records:
                        budget.check()
                        final = row["offset"] == signature[2]
                        if pending.endswith(b"\n") or final:
                            if pending.strip():
                                value = json.loads(pending.decode("utf-8"))
                                if not isinstance(value, dict):
                                    raise ValueError("memory row must be an object")
                                db.execute("SAVEPOINT memory_row")
                                try:
                                    self._insert(db, owner, row["generation"], ["memories", state["row"]], value, budget)
                                except RecallStopped:
                                    db.execute("ROLLBACK TO memory_row")
                                    raise
                                finally:
                                    db.execute("RELEASE memory_row")
                                count += 1
                                state["row"] += 1
                            pending = b""
                            if final:
                                row["complete"] = 1
                                break
                        remaining = min(max_bytes - consumed, budget.max_source_bytes - budget.source_bytes)
                        if remaining <= 0:
                            break
                        raw = stream.readline(min(PAGE_BYTES, remaining, MAX_RECORD_BYTES + 1 - len(pending)))
                        budget._consume("source_bytes", len(raw))
                        row["offset"] += len(raw)
                        consumed += len(raw)
                        pending += raw
                        if len(pending) > MAX_RECORD_BYTES:
                            raise ValueError("memory row too large")
                        if not raw and row["offset"] != signature[2]:
                            raise RecallStopped("artifact-source-changed")
                    if fingerprint(os.fstat(stream.fileno())) != signature or source_signature(source) != signature:
                        raise RecallStopped("artifact-source-changed")
            except RecallStopped as exc:
                if exc.reason == "artifact-source-changed":
                    raise
            except (ValueError, UnicodeError):
                error = "unsupported-or-invalid-source-jsonl"
                pending = b""
            db.execute("UPDATE artifacts SET offset=?,decoder_pending=?,parser=?,complete=?,error=? WHERE owner=?",
                       (row["offset"], pending.hex(), json.dumps(state), row["complete"], error, owner))
            return {"ready": bool(row["complete"] and not error), "records": count, "bytes": consumed,
                    "offset": row["offset"], "total_bytes": signature[2],
                    "reason": error or ("ready" if row["complete"] else "indexing")}

    @staticmethod
    def _gc(db, owner, generation, limit, budget):
        with budget.sql(db):
            older = db.execute("SELECT generation FROM records WHERE owner=? AND generation<? ORDER BY generation LIMIT 1",
                               (owner, generation)).fetchone()
            if older is None:
                older = db.execute("SELECT generation FROM records WHERE owner=? AND generation>? ORDER BY generation LIMIT 1",
                                   (owner, generation)).fetchone()
            rows = db.execute("SELECT generation,key FROM records WHERE owner=? AND generation=? LIMIT ?",
                              (owner, older[0], limit)).fetchall() if older else []
            for old in rows:
                terms = db.execute("SELECT term FROM postings WHERE owner=? AND generation=? AND key=? LIMIT 128",
                                   (owner, *old)).fetchall()
                db.executemany("DELETE FROM postings WHERE owner=? AND generation=? AND key=? AND term=?",
                               [(owner, *old, term[0]) for term in terms])
                if not db.execute("SELECT 1 FROM postings WHERE owner=? AND generation=? AND key=? LIMIT 1", (owner, *old)).fetchone():
                    db.execute("DELETE FROM attributes WHERE owner=? AND generation=? AND key=?", (owner, *old))
                    db.execute("DELETE FROM records WHERE owner=? AND generation=? AND key=?", (owner, *old))

    def read(self, owner, key, *, budget, metadata_only=False):
        state = self.status(owner, budget=budget)
        if not state["ready"]:
            raise RecallStopped("artifact-" + state["reason"])
        with self.connection() as db, budget.sql(db):
            fields = "owner,generation,key,kind,metadata,'' AS text,digest" if metadata_only else "*"
            row = db.execute(f"SELECT {fields} FROM records WHERE owner=? AND generation=? AND key=?",
                             (owner, state["generation"], key)).fetchone()
            if row is None:
                raise RecallStopped("artifact-record-unavailable")
            budget._consume("source_bytes", len(row["metadata"].encode()) + len(row["text"].encode()))
            return {**dict(row), "metadata": json.loads(row["metadata"])}

    def candidates(self, owner, query, *, budget, limit=32):
        if not 1 <= limit <= 64:
            raise ValueError("invalid artifact candidate limit")
        state = self.status(owner, budget=budget)
        if not state["ready"]:
            return {"keys": [], "coverage": {"incomplete": True, "unavailable": state["reason"] != "indexing"}}
        scores, truncated = collections.Counter(), False
        with self.connection() as db, budget.sql(db):
            for term in list(_terms(query))[:12]:
                rows = db.execute("SELECT key,frequency FROM postings WHERE owner=? AND generation=? AND term=? LIMIT 129",
                                  (owner, state["generation"], term)).fetchall()
                truncated |= len(rows) > 128
                for row in rows[:128]:
                    scores[row["key"]] += min(row["frequency"], 8)
            return {"keys": [key for key, score in scores.most_common(limit)],
                    "coverage": {"incomplete": truncated, "candidate_count": len(scores)}}

    def select(self, owner, *, budget, field=None, values=(), kind=None, after="", limit=32, newest=False, constraints=()):
        """Indexed exact attributes or keyset pages, never an artifact JSON scan.

        A trailing sentinel makes truncation visible. Newest queries walk the
        date index backwards; callers must preserve that coverage qualification
        when the bounded page cannot represent every matching section.
        """
        if (not 1 <= limit <= 128 or len(values) > 16 or len(constraints) > 8
                or any(not vals or len(vals) > 16 for _field, vals in constraints)):
            raise ValueError("invalid artifact selection limit")
        state = self.status(owner, budget=budget)
        if not state["ready"]:
            return {"keys": [], "coverage": {"incomplete": True}}
        with self.connection() as db, budget.sql(db):
            if field:
                params = [owner, state["generation"], field]
                where = "a.owner=? AND a.generation=? AND a.field=?"
                if values:
                    where += " AND a.value IN (" + ",".join("?" for _ in values) + ")"
                    params.extend(values)
                for required, allowed in constraints:
                    where += " AND EXISTS (SELECT 1 FROM attributes b WHERE b.owner=a.owner AND b.generation=a.generation AND b.field=? AND b.value IN (" + ",".join("?" for _ in allowed) + ") AND b.key=a.key)"
                    params.extend([required, *allowed])
                order = "a.value DESC,a.key" if newest else "a.value,a.key"
                rows = db.execute(f"SELECT a.key FROM attributes a WHERE {where} ORDER BY {order} LIMIT ?",
                                  (*params, limit + 1)).fetchall()
            else:
                if not kind:
                    raise ValueError("a record kind or attribute is required")
                rows = db.execute("SELECT key FROM records WHERE owner=? AND generation=? AND kind=? AND key>? ORDER BY key LIMIT ?",
                                  (owner, state["generation"], kind, after, limit + 1)).fetchall()
        return {"keys": list(dict.fromkeys(row[0] for row in rows[:limit])),
                "coverage": {"incomplete": len(rows) > limit}}


class ArtifactCatalog:
    """One private database per canonical owner for bounded deletion fanout.

    Removing one source never requires a large SQL DELETE or discards unrelated
    corpus projections. The owner key, not a model-supplied path, selects a file.
    """
    def __init__(self, directory):
        self.directory = pathlib.Path(directory).absolute()

    def model(self, owner):
        if not isinstance(owner, str) or not 1 <= len(owner) <= 256:
            raise ValueError("invalid projection owner")
        key = hashlib.sha256(owner.encode()).hexdigest()
        return ArtifactReadModel(self.directory / (key + ".sqlite"))

    def status(self, owner, **kwargs):
        return self.model(owner).status(owner, **kwargs)

    def maintain(self, owner, source, **kwargs):
        if self.status(owner, budget=kwargs.get("budget")).get("reason") == "source-changed":
            self.delete(owner)
        return self.model(owner).maintain(owner, source, **kwargs)

    def maintain_jsonl(self, owner, source, **kwargs):
        if self.status(owner, budget=kwargs.get("budget")).get("reason") == "source-changed":
            self.delete(owner)
        return self.model(owner).maintain_jsonl(owner, source, **kwargs)

    def read(self, owner, key, **kwargs):
        return self.model(owner).read(owner, key, **kwargs)

    def candidates(self, owner, query, **kwargs):
        return self.model(owner).candidates(owner, query, **kwargs)

    def select(self, owner, **kwargs):
        return self.model(owner).select(owner, **kwargs)

    def delete(self, owner):
        """Caller serializes with source mutation and light-lane publication."""
        path = self.model(owner).path
        removed = False
        for suffix in ("", "-journal", "-wal", "-shm"):
            try:
                pathlib.Path(str(path) + suffix).unlink()
                removed = True
            except FileNotFoundError:
                pass
        if removed:
            descriptor = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        return removed
