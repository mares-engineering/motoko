"""Resumable source passages for oversized canonical history messages.

These derived v1 tables live inside the canonical archive and disappear with it.
They preserve Unicode character offsets and verify the complete content digest
before exposing any passage. Parsing and hashing use bounded pages; a restart
may repeat hashing, but never reparses completed source pages. No model calls.
"""
from __future__ import annotations

import codecs
import contextlib
import hashlib
import json

from motoko_core.history_search import RecallStopped, _canonical, _words, _time_key, _timestamp
from motoko_core.json_projection import JSONProjection, ProjectionError

PART_CHARS = 2048
INPUT_PAGE = 8192
SCHEMA = 1
HASH_CACHE_LIMIT = 32
_HASHERS = {}


def initialize(db):
    db.execute("CREATE TABLE IF NOT EXISTS history_passage_sources(message_id TEXT PRIMARY KEY,"
               "schema INTEGER NOT NULL,content_sha256 TEXT NOT NULL,progress TEXT NOT NULL,"
               "metadata TEXT NOT NULL,characters INTEGER NOT NULL,ready INTEGER NOT NULL,counted INTEGER NOT NULL DEFAULT 0)")
    db.execute("CREATE TABLE IF NOT EXISTS history_passage_parts(message_id TEXT NOT NULL,"
               "content_sha256 TEXT NOT NULL,part INTEGER NOT NULL,start INTEGER NOT NULL,"
               "end INTEGER NOT NULL,text TEXT NOT NULL,text_sha256 TEXT NOT NULL,PRIMARY KEY(message_id,content_sha256,part))")
    db.execute("CREATE INDEX IF NOT EXISTS history_passage_spans ON history_passage_parts(message_id,content_sha256,start)")
    db.execute("CREATE TABLE IF NOT EXISTS history_passage_terms(term TEXT NOT NULL,message_id TEXT NOT NULL,"
               "content_sha256 TEXT NOT NULL,part INTEGER NOT NULL,start INTEGER NOT NULL,ordinal INTEGER NOT NULL,"
               "window_id TEXT NOT NULL,timestamp TEXT NOT NULL,frequency INTEGER NOT NULL,"
               "PRIMARY KEY(term,message_id,content_sha256,part))")
    db.execute("CREATE INDEX IF NOT EXISTS history_passage_term_order ON history_passage_terms(term,ordinal DESC,part)")
    db.execute("CREATE INDEX IF NOT EXISTS history_passage_term_time ON history_passage_terms(term,timestamp,ordinal)")
    db.execute("CREATE INDEX IF NOT EXISTS history_passage_term_window ON history_passage_terms(term,window_id,ordinal)")
    db.execute("CREATE INDEX IF NOT EXISTS history_passage_term_owner ON history_passage_terms(message_id,content_sha256,part)")


def _source(db, message_id, budget):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='history_passage_sources'").fetchone():
        return None
    row = db.execute("SELECT * FROM history_passage_sources WHERE message_id=?", (message_id,)).fetchone()
    if row:
        if row[1] != SCHEMA:
            raise RecallStopped("history-passage-schema-unsupported")
        budget._consume("source_bytes", len(row[3].encode()) + len(row[4].encode()))
    return row


@contextlib.contextmanager
def _rollback_hash(key):
    try:
        yield
    except BaseException:
        _HASHERS.pop(key, None)
        raise


def _append(db, message_id, digest, state, text, *, final=False):
    state["pending"] += text
    while len(state["pending"]) >= PART_CHARS or final and state["pending"]:
        part, state["pending"] = state["pending"][:PART_CHARS], state["pending"][PART_CHARS:]
        start, end = state["characters"], state["characters"] + len(part)
        db.execute("INSERT OR REPLACE INTO history_passage_parts VALUES (?,?,?,?,?,?,?)",
                   (message_id, digest, state["part"], start, end, part, hashlib.sha256(part.encode()).hexdigest()))
        state["characters"], state["part"] = end, state["part"] + 1


def maintain_message(db, archive_key, message_id, budget, *, max_bytes=65536):
    """One transaction-owned source page; caller holds the archive writer lock.

    The caller must commit the returned checkpoint in its transaction. On a
    failed outer commit call discard_hashes(archive_key), because SHA state is
    process-local while source parts and parser progress are durable.
    """
    if not INPUT_PAGE <= max_bytes <= 1048576:
        raise ValueError("invalid history passage page size")
    if not db.in_transaction:
        raise ValueError("history passage maintenance requires a writer transaction")
    budget.check()
    initialize(db)
    canonical = _canonical(db, message_id)
    if canonical is None or canonical[4] is None:
        return {"ready": False, "reason": "source-unavailable", "bytes": 0}
    digest, rowid = canonical[3], canonical[4]
    cache_key = (str(archive_key), message_id, digest)
    saved = _source(db, message_id, budget)
    if saved and saved[2] == digest:
        state, metadata = json.loads(saved[3]), json.loads(saved[4])
        if saved[6]:
            return {"ready": True, "reason": "ready", "bytes": 0, "characters": saved[5]}
    else:
        state = {"phase": "parse", "offset": 0, "decoder": "", "pending": "", "characters": 0,
                 "part": 0, "parser": JSONProjection([]).checkpoint(), "external_chunk": 0,
                 "external_offset": 0, "content_seen": False}
        metadata = {}
        _HASHERS.pop(cache_key, None)
    consumed, ready = 0, False
    with _rollback_hash(cache_key):
        try:
            if state["phase"] == "parse":
                def sink(path, text, start, closed):
                    budget.check()
                    if start:
                        if state["content_seen"]:
                            raise ProjectionError("duplicate history content")
                        state["content_seen"] = True
                    _append(db, message_id, digest, state, text, final=closed)

                parser = JSONProjection([], state["parser"], string_paths=[("content",)], string_sink=sink)
                decoder = codecs.getincrementaldecoder("utf-8")()
                decoder.setstate((bytes.fromhex(state["decoder"]), 0))
                with db.blobopen("versions", "record", rowid, readonly=True) as source:
                    while consumed < max_bytes:
                        budget.check()
                        events = parser.feed(final=state["offset"] == len(source), max_records=1, check=budget.check)
                        if events:
                            metadata = events[0]["value"]
                        if parser.state["done"] and state["offset"] == len(source):
                            parser.feed(final=True, max_records=1, check=budget.check)
                            if (metadata.get("content_sha256") != digest or metadata.get("message_id") != message_id
                                    or metadata.get("ordinal") != canonical[0] or metadata.get("window_id") != canonical[1]
                                    or metadata.get("role") != canonical[2]):
                                raise ProjectionError("history identity differs from canonical source")
                            if metadata.get("_history_content_chunks"):
                                if state["content_seen"]:
                                    raise ProjectionError("ambiguous history content storage")
                                state["phase"] = "external"
                            elif state["content_seen"] and metadata.get("content") == {"_projected_string": True}:
                                state["phase"] = "hash"
                            else:
                                raise ProjectionError("missing history content")
                            metadata.pop("content", None)
                            break
                        allowance = min(INPUT_PAGE, max_bytes - consumed, budget.max_source_bytes - budget.source_bytes)
                        if allowance <= 0:
                            break
                        source.seek(state["offset"])
                        raw = source.read(allowance)
                        budget._consume("source_bytes", len(raw))
                        consumed += len(raw)
                        state["offset"] += len(raw)
                        parser.state["buffer"] += decoder.decode(raw, final=state["offset"] == len(source))
                state["parser"], state["decoder"] = parser.checkpoint(), decoder.getstate()[0].hex()
            if state["phase"] == "external":
                decoder = codecs.getincrementaldecoder("utf-8")()
                decoder.setstate((bytes.fromhex(state["decoder"]), 0))
                owner = metadata.get("_history_chunk_owner", message_id)
                while consumed < max_bytes:
                    budget.check()
                    allowance = min(INPUT_PAGE, max_bytes - consumed, budget.max_source_bytes - budget.source_bytes)
                    if allowance <= 0:
                        break
                    row = db.execute("SELECT substr(payload,?,?) FROM content_chunks WHERE message_id=? AND chunk=?",
                                     (state["external_offset"] + 1, allowance, owner, state["external_chunk"])).fetchone()
                    if row is None:
                        _append(db, message_id, digest, state, decoder.decode(b"", final=True), final=True)
                        state["phase"] = "hash"
                        break
                    raw = row[0]
                    budget._consume("source_bytes", len(raw))
                    consumed += len(raw)
                    _append(db, message_id, digest, state, decoder.decode(raw))
                    state["external_offset"] += len(raw)
                    if len(raw) < allowance:
                        state["external_chunk"] += 1
                        state["external_offset"] = 0
                state["decoder"] = decoder.getstate()[0].hex()
            if state["phase"] == "hash":
                if cache_key not in _HASHERS:
                    _HASHERS[cache_key] = (hashlib.sha256(), 0, 0)
                    while len(_HASHERS) > HASH_CACHE_LIMIT:
                        _HASHERS.pop(next(iter(_HASHERS)))
                # Preserve the most recently advanced checksums under parallel
                # sibling maintenance. An actively progressing large source can
                # otherwise be evicted just because its digest was created first.
                _HASHERS[cache_key] = _HASHERS.pop(cache_key)
                hasher, position, offset = _HASHERS[cache_key]
                while consumed < max_bytes:
                    budget.check()
                    allowance = min(INPUT_PAGE, max_bytes - consumed, budget.max_source_bytes - budget.source_bytes)
                    if allowance <= 0:
                        break
                    row = db.execute("SELECT substr(CAST(text AS BLOB),?,?) FROM history_passage_parts "
                                     "WHERE message_id=? AND content_sha256=? AND part=?",
                                     (offset + 1, allowance, message_id, digest, position)).fetchone()
                    if row is None:
                        if hasher.hexdigest() != digest:
                            raise ProjectionError("history passage digest mismatch")
                        state["phase"], state["indexed_part"], state["tail"] = "index", 0, ""
                        _HASHERS.pop(cache_key, None)
                        break
                    raw = row[0]
                    budget._consume("source_bytes", len(raw))
                    consumed += len(raw)
                    hasher.update(raw)
                    offset += len(raw)
                    if len(raw) < allowance:
                        position, offset = position + 1, 0
                    _HASHERS[cache_key] = (hasher, position, offset)
            if state["phase"] == "index":
                while consumed < max_bytes:
                    budget.check()
                    row = db.execute("SELECT start,text FROM history_passage_parts WHERE message_id=? AND content_sha256=? AND part=?",
                                     (message_id, digest, state["indexed_part"])).fetchone()
                    if row is None:
                        ready, state["phase"] = True, "ready"
                        break
                    text_bytes = len(row[1].encode())
                    if text_bytes > min(max_bytes - consumed, budget.max_source_bytes - budget.source_bytes):
                        break
                    words = _words(state["tail"] + row[1], 4096)
                    # Admit a whole part before writing postings; leave ample
                    # room for SQL checkpoint publication under the hard meter.
                    if len(words) > max(0, (budget.max_vm_steps - budget.vm_steps - 20000) // 192):
                        break
                    budget._consume("source_bytes", text_bytes)
                    consumed += text_bytes
                    start = max(0, row[0] - len(state["tail"]))
                    db.executemany("INSERT OR REPLACE INTO history_passage_terms VALUES (?,?,?,?,?,?,?,?,?)",
                        [(word, message_id, digest, state["indexed_part"], start, canonical[0], canonical[1],
                          _time_key(_timestamp(metadata)), count) for word, count in words.items()])
                    state["indexed_part"] += 1
                    state["tail"] = row[1][-128:]
            if state["phase"] == "ready":
                ready = True
        except (ProjectionError, UnicodeError, ValueError):
            state["phase"] = "invalid-source"
            _HASHERS.pop(cache_key, None)
        db.execute("INSERT OR REPLACE INTO history_passage_sources(message_id,schema,content_sha256,progress,metadata,characters,ready) VALUES (?,?,?,?,?,?,?)",
                   (message_id, SCHEMA, digest, json.dumps(state), json.dumps(metadata), state["characters"], int(ready)))
    return {"ready": ready, "reason": state["phase"], "bytes": consumed, "characters": state["characters"],
            "parts": state["part"]}


def discard_hashes(archive_key):
    for key in tuple(_HASHERS):
        if key[0] == str(archive_key):
            _HASHERS.pop(key, None)


def read(db, message_id, digest, budget, *, start=0, end=None, span_limit=8192):
    """Read only verified passages with exact Unicode offsets, never raw blobs."""
    source = _source(db, message_id, budget)
    if source is None or source[2] != digest or not source[6]:
        raise RecallStopped("history-passages-pending")
    canonical = _canonical(db, message_id)
    if canonical is None or canonical[3] != digest:
        raise RecallStopped("source-or-scope-changed")
    if type(start) is not int:
        raise RecallStopped("source-span-unavailable")
    from motoko_core.context_limits import MAX_SOURCE_SPAN_CHARS
    span_limit = min(MAX_SOURCE_SPAN_CHARS, max(0, span_limit))
    end = min(source[5], start + span_limit) if end is None else end
    if (type(start) is not int or type(end) is not int or not 0 <= start <= end <= source[5]
            or end - start > span_limit):
        raise RecallStopped("source-span-unavailable")
    first_part = start // PART_CHARS
    rows = db.execute("SELECT start,end,text,text_sha256 FROM history_passage_parts WHERE message_id=? AND content_sha256=? "
                      "AND part>=? ORDER BY part LIMIT ?", (message_id, digest, first_part,
                        (end - start + PART_CHARS - 1) // PART_CHARS + 1)).fetchall()
    pieces, cursor = [], start
    for part_start, part_end, text, expected_digest in rows:
        budget.check()
        if cursor >= end:
            break
        budget._consume("source_bytes", len(text.encode()))
        if (not part_start <= cursor < part_end or part_end - part_start != len(text)
                or hashlib.sha256(text.encode()).hexdigest() != expected_digest):
            raise RecallStopped("history-passage-unavailable")
        until = min(end, part_end)
        pieces.append(text[cursor - part_start:until - part_start])
        cursor = until
    if cursor != end:
        raise RecallStopped("history-passage-unavailable")
    return dict(json.loads(source[4]), content="".join(pieces), start=start, end=end, content_length=source[5])


def candidates(db, words, budget, *, filters=(), parameters=(), limit=128):
    """Code-owned filters from HistorySearch, with indexed bounded postings."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='history_passage_terms'").fetchone():
        return [], False
    suffix = " AND " + " AND ".join(filters) if filters else ""
    scores, truncated = {}, False
    for word in words[:12]:
        budget.check()
        rows = db.execute("SELECT ordinal,message_id,content_sha256,start,frequency FROM history_passage_terms "
                          "WHERE term=?" + suffix + " ORDER BY ordinal DESC,part LIMIT ?",
                          (word, *parameters, limit + 1)).fetchall()
        truncated |= len(rows) > limit
        for ordinal, message_id, digest, start, frequency in rows[:limit]:
            valid = db.execute("SELECT 1 FROM history_passage_sources s JOIN current_versions c USING(message_id) "
                               "WHERE s.message_id=? AND s.content_sha256=? AND c.content_sha256=s.content_sha256 "
                               "AND s.schema=1 AND s.ready=1", (message_id, digest)).fetchone()
            if valid:
                key = (ordinal, message_id, start)
                scores[key] = scores.get(key, 0) + min(frequency, 4) / 4
    best = {}
    for (ordinal, message_id, start), score in scores.items():
        if message_id not in best or score > best[message_id]["score"]:
            best[message_id] = {"message_id": message_id, "ordinal": ordinal, "start": start, "score": score}
    ordered = sorted(best.values(), key=lambda row: (-row["score"], -row["ordinal"]))
    return ordered[:32], truncated or len(ordered) > 32
