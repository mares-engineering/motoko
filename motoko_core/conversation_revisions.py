"""Bounded source-revision proofs for profiles and memory dossiers.

The digest exactly matches memory_sources.revision(..., 'conversation'). Large
archives are projected in the light lane, then hashed in byte/row-bounded pages.
Completed projection pages and final digests are durable. Restart may repeat
the cheap hash pass, as in legacy large-message migration; no source parsing or
model work is repeated. These derived tables are deleted with the archive.
"""
from __future__ import annotations

import codecs
import hashlib
import json
from contextlib import contextmanager

from motoko_core.episodic_history import history_read_connection, history_derived_connection
from motoko_core.history_search import RecallStopped
from motoko_core.json_projection import JSONProjection, ProjectionError
from motoko_core.memory_sources import revision

SCHEMA = 1
PAGE = 32768
SMALL_SNAPSHOT = 262144
_HASHERS = {}


@contextmanager
def _rollback_hashes(path):
    try:
        yield
    except BaseException:
        for key in tuple(_HASHERS):
            if key[0] == str(path):
                _HASHERS.pop(key, None)
        raise


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _proof(db, current, budget):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_revision_state'").fetchone():
        return None
    row = db.execute("SELECT schema,revision,digest,header FROM memory_revision_state WHERE singleton=1").fetchone()
    if row is None:
        return None
    if row[0] != SCHEMA:
        raise RecallStopped("conversation-revision-schema-unsupported")
    if row[1] != current or not row[2]:
        return None
    budget._consume("source_bytes", len(row[3].encode()))
    return row[2], json.loads(row[3])


def read_revision(path, budget, *, cache=None):
    """No migration/write side effects; bounded inline snapshots work immediately."""
    with history_read_connection(path, blocking=False) as db:
        if db is None:
            raise RecallStopped("conversation-revision-pending")
        with budget.sql(db):
            current = db.execute("SELECT revision FROM state WHERE singleton=1").fetchone()[0]
            key = (str(path), current)
            if cache is not None and key in cache:
                return cache[key]
            if proof := _proof(db, current, budget):
                if cache is not None:
                    cache[key] = proof
                return proof
            raw = db.execute("SELECT substr(CAST(snapshot AS BLOB),1,?) FROM state WHERE singleton=1",
                             (SMALL_SNAPSHOT + 1,)).fetchone()[0]
            budget._consume("source_bytes", len(raw))
            if len(raw) > SMALL_SNAPSHOT:
                raise RecallStopped("conversation-revision-pending")
            value = json.loads(raw)
            if value.get("history_external_messages"):
                raise RecallStopped("conversation-revision-pending")
            digest = revision(value, "conversation")
            value.pop("messages", None)
            if cache is not None:
                cache[key] = (digest, value)
            return digest, value


def _initialize(db):
    db.execute("CREATE TABLE IF NOT EXISTS memory_revision_state(singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
               "schema INTEGER NOT NULL, revision INTEGER NOT NULL, progress TEXT NOT NULL, "
               "header TEXT NOT NULL, digest TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS memory_revision_parts(revision INTEGER NOT NULL, position INTEGER NOT NULL, "
               "payload BLOB NOT NULL, PRIMARY KEY(revision,position))")


def update_snapshot_proof(db, snapshot, canonical_revision):
    """Keep an established read model current during a canonical save.

    The writer already owns/materializes this snapshot. Computing its ordinary
    v1 digest here also prevents queued-prompt/progress saves from perpetually
    restarting a large revision backfill. Unknown derived schemas are untouched.
    """
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_revision_state'").fetchone():
        return False
    row = db.execute("SELECT schema FROM memory_revision_state WHERE singleton=1").fetchone()
    if row is not None and row[0] != SCHEMA:
        return False
    header = {key: value for key, value in snapshot.items() if key != "messages"}
    state = {"phase": "ready", "messages": len(snapshot.get("messages", []))}
    db.execute("INSERT OR REPLACE INTO memory_revision_state VALUES (1,?,?,?,?,?)",
               (SCHEMA, canonical_revision, json.dumps(state), json.dumps(header), revision(snapshot, "conversation")))
    return True


def remember_loaded_revision(path, snapshot):
    """Reuse a source already materialized by visible profile/dossier work.

    This also supplies a proof for oversized inline strings that predate the
    bounded history importer. The canonical revision must still match; a stale
    background reader cannot publish a digest for a newer snapshot.
    """
    if type(snapshot.get("history_revision")) is not int or snapshot.get("id") != path.stem:
        return False
    with history_derived_connection(path, blocking=False) as db:
        if db is None:
            return False
        with db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT revision FROM state WHERE singleton=1").fetchone()[0]
            if current != snapshot["history_revision"]:
                return False
            _initialize(db)
            return update_snapshot_proof(db, snapshot, current)


def _part(db, current, state, payload):
    db.execute("INSERT INTO memory_revision_parts VALUES (?,?,?)", (current, state["part"], payload))
    state["part"] += 1


def _message(db, current, state, value):
    if not isinstance(value, dict) or not isinstance(value.get("role"), str):
        raise ProjectionError("invalid conversation source message")
    if state.pop("inline_content", False):
        if value.get("content") != {"_projected_string": True}:
            raise ProjectionError("invalid streamed source message")
        _part(db, current, state, b'","role":' + _json(value["role"]) + b"}")
    else:
        if not isinstance(value.get("content"), str):
            raise ProjectionError("invalid conversation source message")
        prefix = b"," if state["messages"] else b""
        _part(db, current, state, prefix + _json({key: value[key] for key in ("content", "role")}))
    state["messages"] += 1


def maintain_revision(path, budget, *, max_bytes=262144, max_rows=64):
    """One light-lane page, under the archive's canonical writer lock."""
    with history_derived_connection(path, blocking=False) as db:
        if db is None:
            return {"ready": False, "reason": "history-migration-pending"}
        with _rollback_hashes(path), budget.sql(db), db:
            db.execute("BEGIN IMMEDIATE")
            _initialize(db)
            current = db.execute("SELECT revision FROM state WHERE singleton=1").fetchone()[0]
            saved = db.execute("SELECT schema,revision,progress,header,digest FROM memory_revision_state WHERE singleton=1").fetchone()
            if saved and saved[0] != SCHEMA:
                raise RecallStopped("conversation-revision-schema-unsupported")
            if saved and saved[1] == current:
                budget._consume("source_bytes", len(saved[2].encode()) + len(saved[3].encode()))
                state, header, digest = json.loads(saved[2]), json.loads(saved[3]), saved[4]
            else:
                state = {"phase": "parse", "offset": 0, "decoder": "", "parser": JSONProjection([("messages", "*")]).checkpoint(),
                         "part": 0, "messages": 0, "external_position": 0, "large": None}
                header, digest = {}, ""
                # Hash caches never survive a changed canonical revision.
                for key in list(_HASHERS):
                    if key[0] == str(path):
                        del _HASHERS[key]
            obsolete = db.execute("SELECT revision,position FROM memory_revision_parts WHERE revision<? LIMIT 32", (current,)).fetchall()
            db.executemany("DELETE FROM memory_revision_parts WHERE revision=? AND position=?", obsolete)
            if digest:
                completed = db.execute("SELECT position FROM memory_revision_parts WHERE revision=? LIMIT 32", (current,)).fetchall()
                db.executemany("DELETE FROM memory_revision_parts WHERE revision=? AND position=?", [(current, row[0]) for row in completed])
                return {"ready": True, "reason": "ready", "cleaned": len(completed) + len(obsolete)}
            consumed, rows = 0, 0
            try:
                if state["phase"] == "parse":
                    def string_sink(path, text, start, closed):
                        budget.check()
                        if start:
                            if state.get("inline_content"):
                                raise ProjectionError("overlapping streamed source messages")
                            state["inline_content"] = True
                            _part(db, current, state, (b"," if state["messages"] else b"") + b'{"content":"')
                        if text:
                            _part(db, current, state, _json(text)[1:-1])

                    parser = JSONProjection([("messages", "*")], state["parser"],
                        string_paths=[("messages", "*", "content")], string_sink=string_sink)
                    decoder = codecs.getincrementaldecoder("utf-8")()
                    decoder.setstate((bytes.fromhex(state["decoder"]), 0))
                    while consumed < max_bytes and rows < max_rows:
                        budget.check()
                        events = parser.feed(final=state.get("eof", False), max_records=1, check=budget.check)
                        for event in events:
                            if event["path"]:
                                _message(db, current, state, event["value"])
                            else:
                                header = event["value"]
                            rows += 1
                        if parser.state["done"] and state.get("eof"):
                            state["phase"] = "external" if header.get("history_external_messages") else "hash"
                            break
                        if events:
                            continue
                        allowance = min(PAGE, max_bytes - consumed, budget.max_source_bytes - budget.source_bytes)
                        if allowance <= 0:
                            raise RecallStopped("source-bytes-exhausted")
                        raw = db.execute("SELECT substr(CAST(snapshot AS BLOB),?,?) FROM state WHERE singleton=1",
                                         (state["offset"] + 1, allowance)).fetchone()[0]
                        budget._consume("source_bytes", len(raw))
                        state["offset"] += len(raw)
                        consumed += len(raw)
                        state["eof"] = len(raw) < allowance
                        parser.state["buffer"] += decoder.decode(raw, final=state["eof"])
                    state["parser"], state["decoder"] = parser.checkpoint(), decoder.getstate()[0].hex()
                if state["phase"] == "external":
                    while consumed < max_bytes and rows < max_rows:
                        budget.check()
                        if state["large"] is None:
                            record = db.execute("SELECT substr(CAST(record AS BLOB),1,?) FROM active_messages WHERE position=?",
                                                (SMALL_SNAPSHOT + 1, state["external_position"])).fetchone()
                            if record is None:
                                state["phase"] = "hash"
                                break
                            budget._consume("source_bytes", len(record[0]))
                            consumed += len(record[0])
                            if len(record[0]) > SMALL_SNAPSHOT:
                                raise ProjectionError("oversized inline source message")
                            message = json.loads(record[0])
                            if not message.get("_history_content_chunks"):
                                _message(db, current, state, message)
                                state["external_position"] += 1
                                rows += 1
                                continue
                            state["large"] = {"owner": message.get("_history_chunk_owner", message["message_id"]),
                                              "role": message["role"], "chunk": 0, "offset": 0, "decoder": ""}
                            _part(db, current, state, (b"," if state["messages"] else b"") + b'{"content":"')
                        large = state["large"]
                        allowance = min(PAGE, max_bytes - consumed, budget.max_source_bytes - budget.source_bytes)
                        if allowance <= 0:
                            break
                        chunk = db.execute("SELECT substr(payload,?,?) FROM content_chunks WHERE message_id=? AND chunk=?",
                                           (large["offset"] + 1, allowance, large["owner"], large["chunk"])).fetchone()
                        decoder = codecs.getincrementaldecoder("utf-8")()
                        decoder.setstate((bytes.fromhex(large["decoder"]), 0))
                        if chunk is None:
                            tail = decoder.decode(b"", final=True)
                            _part(db, current, state, _json(tail)[1:-1] + b'","role":' + _json(large["role"]) + b"}")
                            state["large"] = None
                            state["messages"] += 1
                            state["external_position"] += 1
                            rows += 1
                            continue
                        raw = chunk[0]
                        budget._consume("source_bytes", len(raw))
                        consumed += len(raw)
                        text = decoder.decode(raw)
                        large["decoder"] = decoder.getstate()[0].hex()
                        _part(db, current, state, _json(text)[1:-1])
                        large["offset"] += len(raw)
                        if len(raw) < allowance:
                            large["chunk"] += 1
                            large["offset"] = 0
                if state["phase"] == "hash" and consumed < max_bytes:
                    key = (str(path), current)
                    if key not in _HASHERS:
                        hasher = hashlib.sha256(b'{"id":' + _json(header.get("id")) + b',"messages":[')
                        _HASHERS[key] = (hasher, 0, 0)
                        while len(_HASHERS) > 32:
                            del _HASHERS[next(iter(_HASHERS))]
                    hasher, position, offset = _HASHERS[key]
                    while consumed < max_bytes and rows < max_rows:
                        budget.check()
                        allowance = min(PAGE, max_bytes - consumed, budget.max_source_bytes - budget.source_bytes)
                        if allowance <= 0:
                            break
                        chunk = db.execute("SELECT substr(payload,?,?) FROM memory_revision_parts WHERE revision=? AND position=?",
                                           (offset + 1, allowance, current, position)).fetchone()
                        if chunk is None:
                            hasher.update(b'],"summary":' + _json(header.get("summary")) + b',"title":' + _json(header.get("title")) + b"}")
                            digest = hasher.hexdigest()
                            del _HASHERS[key]
                            break
                        raw = chunk[0]
                        budget._consume("source_bytes", len(raw))
                        consumed += len(raw)
                        hasher.update(raw)
                        offset += len(raw)
                        if len(raw) < allowance:
                            position += 1
                            offset = 0
                            rows += 1
                        _HASHERS[key] = (hasher, position, offset)
            except (ProjectionError, UnicodeError, ValueError) as exc:
                state["phase"] = "unsupported-source-record"
            # The outer transaction keeps projected parts and parser cursor
            # together. Cancellation rolls back this page; earlier pages remain.
            db.execute("INSERT OR REPLACE INTO memory_revision_state VALUES (1,?,?,?,?,?)",
                       (SCHEMA, current, json.dumps(state), json.dumps(header), digest))
            return {"ready": bool(digest), "reason": "ready" if digest else state["phase"],
                    "bytes": consumed, "rows": rows, "source_messages": state["messages"]}
