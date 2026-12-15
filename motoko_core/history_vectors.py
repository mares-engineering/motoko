"""Opt-in, resumable history embeddings owned by each canonical archive.

The light lane installs the additive schema and sweeps obsolete vectors in small
pages. The heavy lane embeds at most one bounded batch, without holding an
archive lock during model I/O. It commits only after source, selection, route and
checkpoint revalidation. Queries are read-only and return candidate locations;
HistorySearch still supplies and verifies every authoritative source span.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import struct

from motoko_core.history_search import RecallBudget, RecallStopped, _canonical, _connection, _time_key
from motoko_core.vector_evidence import BUCKET_SCHEMA, MAX_DIMS, buckets

SCHEMA = 1
INPUT_SCHEMA = "history-raw-spans-v1"
MAX_CANDIDATES = 96


def binding(route, *, input_bytes, input_schema):
    """No endpoint credentials or private text in the persisted compatibility key."""
    if not 4 <= input_bytes <= 8192:
        raise ValueError("invalid history embedding input bound")
    config = {"route": str(route.get("catalog_route") or route.get("route") or ""),
              "model": str(route.get("model") or ""),
              "model_sha256": str(route.get("sha256") or route.get("download_hash") or ""),
              "dimensions": int(route.get("embedding_dimensions") or 0),
              "input_bytes": input_bytes, "embedding_input_schema": input_schema,
              "history_input_schema": INPUT_SCHEMA, "bucket_schema": BUCKET_SCHEMA}
    if not config["route"] or not config["model"] or not 0 <= config["dimensions"] <= MAX_DIMS:
        raise ValueError("invalid history embedding route")
    text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return {"key": hashlib.sha256(text.encode()).hexdigest(), "config": config}


def _state(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='history_vector_state'").fetchone():
        return None
    row = db.execute("SELECT * FROM history_vector_state WHERE singleton=1").fetchone()
    if not row or row[1] != SCHEMA:
        raise RecallStopped("history-vector-schema-unsupported")
    return row


def _initialize(db):
    if _state(db) is not None:
        return
    for statement in (
        "CREATE TABLE history_vector_state(singleton INTEGER PRIMARY KEY,schema INTEGER NOT NULL,binding TEXT NOT NULL,"
        "config TEXT NOT NULL,next_ordinal INTEGER NOT NULL,active TEXT NOT NULL,digest TEXT NOT NULL,start INTEGER NOT NULL,"
        "sequence INTEGER NOT NULL,epoch INTEGER NOT NULL,dims INTEGER NOT NULL,gc_after INTEGER NOT NULL)",
        "INSERT INTO history_vector_state VALUES (1,1,'','{}',0,'','',0,0,0,0,0)",
        "CREATE TABLE history_vectors(id INTEGER PRIMARY KEY,binding TEXT NOT NULL,message_id TEXT NOT NULL,"
        "content_sha256 TEXT NOT NULL,start INTEGER NOT NULL,end INTEGER NOT NULL,span_sha256 TEXT NOT NULL,"
        "ordinal INTEGER NOT NULL,window_id TEXT NOT NULL,timestamp TEXT NOT NULL,vector BLOB NOT NULL,"
        "UNIQUE(binding,message_id,content_sha256,start))",
        "CREATE INDEX history_vectors_binding ON history_vectors(binding,id)",
        "CREATE TABLE history_vector_buckets(binding TEXT NOT NULL,band INTEGER NOT NULL,bucket INTEGER NOT NULL,"
        "vector_id INTEGER NOT NULL,PRIMARY KEY(binding,band,bucket,vector_id)) WITHOUT ROWID",
        "CREATE INDEX history_vector_bucket_owner ON history_vector_buckets(vector_id)",
        "CREATE TABLE history_vector_queue(sequence INTEGER PRIMARY KEY AUTOINCREMENT,message_id TEXT UNIQUE NOT NULL)",
    ):
        db.execute(statement)
    for name, event, target, when in (("insert", "INSERT", "NEW", ""),
            ("update", "UPDATE", "NEW", " WHEN OLD.content_sha256!=NEW.content_sha256"),
            ("delete", "DELETE", "OLD", "")):
        db.execute(f"CREATE TRIGGER history_vector_{name} AFTER {event} ON current_versions{when} BEGIN "
                   f"INSERT OR REPLACE INTO history_vector_queue(message_id) VALUES ({target}.message_id); END")


def status(db, selected=None):
    row = _state(db)
    if row is None:
        return {"schema": SCHEMA, "complete": False, "reason": "needs-light-maintenance"}
    if selected is not None and row[2] != selected["key"]:
        return {"schema": SCHEMA, "complete": False, "reason": "embedding-binding-changed"}
    queued = bool(db.execute("SELECT 1 FROM history_vector_queue LIMIT 1").fetchone())
    total = db.execute("SELECT next_ordinal FROM state WHERE singleton=1").fetchone()[0]
    complete = bool(row[2]) and row[4] >= total and not row[5] and not queued
    return {"schema": SCHEMA, "binding": row[2], "complete": complete,
            "reason": "ready" if complete else "needs-heavy-maintenance", "next_ordinal": row[4],
            "total": total, "active": bool(row[5]), "next_character": row[7], "queued": queued,
            "dimensions": row[10]}


def maintain_light(path, selected, budget=None, *, max_records=32):
    """Install/reset only derived metadata, then reclaim a bounded vector page."""
    if not 1 <= max_records <= 128:
        raise ValueError("invalid history vector maintenance bound")
    budget = budget or RecallBudget(max_seconds=1, max_vm_steps=200000)
    with _connection(path, budget, write=True) as db:
        if db is None:
            return {"complete": False, "reason": "history-migration-pending"}
        with db, budget.sql(db):
            db.execute("BEGIN IMMEDIATE")
            _initialize(db)
            row = _state(db)
            if row[2] != selected["key"]:
                db.execute("UPDATE history_vector_state SET binding=?,config=?,next_ordinal=0,active='',digest='',"
                           "start=0,sequence=0,epoch=epoch+1,dims=0,gc_after=0",
                           (selected["key"], json.dumps(selected["config"], sort_keys=True)))
                row = _state(db)
            page = db.execute("SELECT id,binding,message_id,content_sha256 FROM history_vectors WHERE id>? ORDER BY id LIMIT ?",
                              (row[11], max_records)).fetchall()
            removed = 0
            for identifier, key, mid, digest in page:
                current = db.execute("SELECT content_sha256 FROM current_versions WHERE message_id=?", (mid,)).fetchone()
                if key != selected["key"] or current is None or current[0] != digest:
                    db.execute("DELETE FROM history_vector_buckets WHERE vector_id=?", (identifier,))
                    db.execute("DELETE FROM history_vectors WHERE id=?", (identifier,))
                    removed += 1
            db.execute("UPDATE history_vector_state SET gc_after=?", (page[-1][0] if page else 0,))
            return dict(status(db, selected), reclaimed=removed)


def _normalized(vector, dimensions=0):
    # buckets validates finite numeric elements and a strict dimension bound.
    buckets(vector)
    if dimensions and len(vector) != dimensions:
        raise ValueError("history embedding dimensions changed")
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("invalid history embedding norm")
    return [value / norm for value in vector]


def maintain_heavy(search, cid, selected, *, embed, compatible, budget=None, batch_size=8):
    """One resumable model batch. Callbacks use the approved route and budget."""
    if not 1 <= batch_size <= 16:
        raise ValueError("invalid history embedding batch size")
    budget = budget or RecallBudget(max_seconds=90, max_calls=1)
    token = search.scope_token(budget)
    search._check_id(cid, budget)
    path = search.archives[cid]
    with _connection(path, budget) as db:
        if db is None:
            raise RecallStopped("source-or-scope-changed")
        with budget.sql(db):
            state = _state(db)
            if state is None or state[2] != selected["key"]:
                return {"complete": False, "reason": "needs-light-maintenance"}
            cursor, mid, digest, start, sequence = state[4:9]
            if not mid:
                queued = db.execute("SELECT sequence,message_id FROM history_vector_queue ORDER BY sequence LIMIT 1").fetchone()
                following = None if queued else db.execute("SELECT message_id FROM messages WHERE ordinal>=? ORDER BY ordinal LIMIT 1",
                                                          (cursor,)).fetchone()
                sequence, mid = queued if queued else (0, following[0] if following else "")
            canonical = _canonical(db, mid) if mid else None
            if canonical is not None and canonical[3] != digest:
                start, digest = 0, canonical[3]
            total = db.execute("SELECT next_ordinal FROM state WHERE singleton=1").fetchone()[0]
    sources, texts, done = [], [], not canonical or canonical[4] is None
    if not done:
        try:
            for _ in range(batch_size):
                row = search._read(cid, mid, budget, start=start)
                text = row["content"].encode()[:selected["config"]["input_bytes"]].decode("utf-8", errors="ignore")
                if not text:
                    done = True
                    break
                row = dict(row, content=text, end=start + len(text),
                           span_sha256=hashlib.sha256(text.encode()).hexdigest())
                sources.append(row)
                texts.append(text)
                start = row["end"]
                if start == row["content_length"]:
                    done = True
                    break
        except RecallStopped as exc:
            if exc.reason in {"source-record-exceeds-budget", "chunked-source-not-indexed", "history-passages-pending"}:
                return {"complete": False, "reason": "history-passages-pending"}
            raise
    vectors, reused, missing = [None] * len(texts), set(), []
    # A queued correction can overlap the initial ordinal backfill, and a
    # reverted source may already have compatible spans. Reuse those exact
    # source-bound rows instead of asking the model for the same input again.
    dims = state[10] or selected["config"]["dimensions"]
    with _connection(path, budget) as db:
        if db is None:
            raise RecallStopped("source-or-scope-changed")
        with budget.sql(db):
            for index, row in enumerate(sources):
                saved = db.execute("SELECT vector FROM history_vectors WHERE binding=? AND message_id=? AND content_sha256=? "
                    "AND start=? AND end=? AND span_sha256=? AND length(vector) BETWEEN 4 AND ?",
                    (selected["key"], mid, digest, row["start"], row["end"], row["span_sha256"], MAX_DIMS * 4)).fetchone()
                if saved and isinstance(saved[0], bytes) and len(saved[0]) % 4 == 0:
                    budget._consume("source_bytes", len(saved[0]))
                    try:
                        vector = _normalized(list(struct.unpack(f'<{len(saved[0]) // 4}f', saved[0])), dims)
                    except ValueError:
                        pass
                    else:
                        vectors[index], dims = vector, len(vector)
                        reused.add(index)
                        continue
                missing.append(index)
    if texts:
        if not compatible(selected, budget):
            raise RecallStopped("embedding-route-changed")
    if missing:
        budget.reserve("calls")
        budget.consume_tokens(input_tokens=sum((len(texts[index].encode()) + 2) // 3 for index in missing))
        output = embed([texts[index] for index in missing], budget)
        budget.check()
        if not isinstance(output, list) or len(output) != len(missing):
            raise ValueError("history embedding response count differs")
        for index, vector in zip(missing, output):
            vector = _normalized(vector, dims)
            dims = len(vector)
            vectors[index] = vector
        if not compatible(selected, budget):
            raise RecallStopped("embedding-route-changed")
    search.verify(token, budget)
    with _connection(path, budget, write=True) as db:
        if db is None:
            raise RecallStopped("source-or-scope-changed")
        with db, budget.sql(db):
            db.execute("BEGIN IMMEDIATE")
            current = _state(db)
            if current[2] != state[2] or current[9] != state[9]:
                raise RecallStopped("history-embedding-checkpoint-changed")
            if canonical != (_canonical(db, mid) if mid else None):
                raise RecallStopped("history-embedding-source-changed")
            for index, (row, vector) in enumerate(zip(sources, vectors)):
                if index in reused:
                    continue
                existing = db.execute("SELECT id FROM history_vectors WHERE binding=? AND message_id=? AND content_sha256=? AND start=?",
                                      (selected["key"], mid, digest, row["start"])).fetchone()
                if existing:
                    db.execute("DELETE FROM history_vector_buckets WHERE vector_id=?", (existing[0],))
                    db.execute("DELETE FROM history_vectors WHERE id=?", (existing[0],))
                identifier = db.execute("INSERT INTO history_vectors(binding,message_id,content_sha256,start,end,span_sha256,"
                    "ordinal,window_id,timestamp,vector) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (selected["key"], mid, digest, row["start"], row["end"], row["span_sha256"], row["ordinal"],
                     row["window_id"], _time_key(row["timestamp"]), struct.pack(f'<{len(vector)}f', *vector))).lastrowid
                db.executemany("INSERT INTO history_vector_buckets VALUES (?,?,?,?)",
                               ((selected["key"], band, value, identifier) for band, value in enumerate(buckets(vector))))
            if done:
                if sequence:
                    db.execute("DELETE FROM history_vector_queue WHERE sequence=? AND message_id=?", (sequence, mid))
                else:
                    cursor = canonical[0] + 1 if canonical else total
                mid, digest, start, sequence = "", "", 0, 0
            db.execute("UPDATE history_vector_state SET next_ordinal=?,active=?,digest=?,start=?,sequence=?,"
                       "epoch=epoch+1,dims=?", (cursor, mid, digest or "", start, sequence,
                                              len(vectors[0]) if vectors else state[10]))
            result = dict(status(db, selected), embedded=len(missing), reused=len(reused))
    return result


class HistoryVectorCandidates:
    """Bounded exact/approximate vector candidates; no query-time migrations."""
    def __init__(self, selected, *, embed, compatible):
        self.selected, self.embed, self.compatible = selected, embed, compatible
        self.query_vectors = {}

    def __call__(self, path, query, budget, *, filters=(), parameters=()):
        report = {"rows": [], "incomplete": False, "approximate": False, "candidate_count": 0}
        selected = self.selected
        with _connection(path, budget) as db:
            if db is None:
                return dict(report, incomplete=True, reason="source-unavailable")
            with budget.sql(db):
                state = _state(db)
                if state is None or state[2] != selected["key"] or not state[10]:
                    return dict(report, incomplete=True, reason="embedding-backfill-pending")
                report["incomplete"] = not status(db, selected)["complete"]
        if not self.compatible(selected, budget):
            return dict(report, incomplete=True, reason="embedding-route-changed")
        text = query.encode()[:selected["config"]["input_bytes"]].decode("utf-8", errors="ignore")
        report["query_truncated"] = text != query
        if text not in self.query_vectors:
            if budget.calls + 1 >= budget.max_calls:
                return dict(report, incomplete=True, reason="embedding-call-reserved-for-planner")
            budget.reserve("calls")
            budget.consume_tokens(input_tokens=(len(text.encode()) + 2) // 3)
            try:
                response = self.embed([text], budget)
                if len(response) != 1:
                    raise ValueError("history query embedding response count differs")
                self.query_vectors[text] = _normalized(response[0], state[10])
            except (SystemExit, OSError, ValueError):
                budget.check()
                return dict(report, incomplete=True, reason="embedding-query-failed")
        vector = self.query_vectors[text]
        if not self.compatible(selected, budget):
            raise RecallStopped("embedding-route-changed")
        suffix = " AND " + " AND ".join("v." + field for field in filters) if filters else ""
        with _connection(path, budget) as db:
            if db is None:
                raise RecallStopped("source-or-scope-changed")
            return self._rank(db, vector, state, report, budget, suffix, parameters)

    def _rank(self, db, vector, state, report, budget, suffix, parameters):
        selected = self.selected
        with budget.sql(db):
            current = _state(db)
            if current is None or current[2] != state[2] or current[10] != len(vector):
                raise RecallStopped("embedding-binding-changed")
            # Inspect only IDs first; large stores probe indexed buckets. No
            # dense scan or unbounded sort is needed to discover candidates.
            page = db.execute("SELECT id FROM history_vectors WHERE binding=? ORDER BY id LIMIT ?",
                              (selected["key"], MAX_CANDIDATES + 1)).fetchall()
            if len(page) <= MAX_CANDIDATES:
                identifiers = [row[0] for row in page]
            else:
                report.update(approximate=True, incomplete=True)
                hits = collections.Counter()
                for band, value in enumerate(buckets(vector)):
                    for target, weight in [(value, 2), *((value ^ (1 << bit), 1) for bit in range(8))]:
                        page = db.execute("SELECT vector_id FROM history_vector_buckets WHERE binding=? AND band=? AND bucket=? "
                                          "ORDER BY vector_id DESC LIMIT 16", (selected["key"], band, target)).fetchall()
                        hits.update({row[0]: weight for row in page})
                identifiers = [key for key, count in hits.most_common(MAX_CANDIDATES)]
            for identifier in identifiers:
                budget.check()
                size = len(vector) * 4
                if budget.max_source_bytes - budget.source_bytes < size + 65536:
                    report["incomplete"] = True
                    break
                row = db.execute("SELECT v.message_id,v.content_sha256,v.start,v.end,v.span_sha256,v.ordinal,v.vector "
                    "FROM history_vectors v JOIN current_versions c ON c.message_id=v.message_id AND c.content_sha256=v.content_sha256 "
                    "WHERE v.id=? AND v.binding=? AND length(v.vector)=?" + suffix,
                    [identifier, selected["key"], size, *parameters]).fetchone()
                if row is None:
                    continue
                budget._consume("source_bytes", len(row[6]))
                values = struct.unpack(f'<{len(vector)}f', row[6])
                if any(not math.isfinite(value) for value in values):
                    report["incomplete"] = True
                    continue
                score = sum(a * b for a, b in zip(values, vector))
                report["candidate_count"] += 1
                report["rows"].append({"message_id": row[0], "content_sha256": row[1], "start": row[2],
                    "end": row[3], "span_sha256": row[4], "ordinal": row[5], "score": score})
        report["rows"] = sorted(report["rows"], key=lambda item: (-item["score"], -item["ordinal"]))[:32]
        return report
