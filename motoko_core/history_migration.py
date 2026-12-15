"""Incremental legacy history import, entirely within the light CPU lane.

Discovery visits a bounded number of directory entries per tick. SQLite keeps
per-source checkpoints instead of repeatedly rewriting a lifetime name list.
After process restart directory enumeration restarts, while every imported row
and input offset remains durable. No source text is removed on import failure.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import pathlib
import sqlite3

from motoko_core.state import ensure_private_dir, exclusive_file_lock

MAX_RECORD_BYTES = 1024 * 1024
MAX_ROWS = 256
_DISCOVERY = {}


def _strict_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON member")
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError("nonfinite JSON number")


_DECODER = json.JSONDecoder(object_pairs_hook=_strict_object, parse_constant=_reject_constant)


def _signature(path):
    try:
        st = path.stat()
        return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]
    except FileNotFoundError:
        return None


def _legacy_paths(path):
    root = path.parent.parent / "conversation-history"
    return [root / (path.stem + ".jsonl"), root / (path.stem + ".windows.jsonl"), path]


def _staging_path(path):
    return path.parent / ".history-imports" / path.name


def _insert_message(db, row, *, conversation_id, ordinal, window, origin):
    from motoko_core.episodic_history import HistoryError, _json
    if not isinstance(row, dict) or not isinstance(row.get("role"), str) or not isinstance(row.get("content"), str):
        raise HistoryError("invalid legacy message role/content")
    row = dict(row)
    if any(key.startswith("_history_") for key in row):
        raise HistoryError("reserved archive marker in legacy message")
    if origin == "experimental-jsonl":
        digest = hashlib.sha256(row["content"].encode("utf-8")).hexdigest()
        expected_id = "msg-" + hashlib.sha256(
            f"{conversation_id}\0{ordinal}\0{row['role']}\0{digest}".encode("utf-8")).hexdigest()[:24]
        if (row.get("schema") != "conversation-history-v1" or row.get("conversation_id") != conversation_id
                or type(row.get("ordinal")) is not int or row["ordinal"] != ordinal
                or row.get("content_sha256") != digest or row.get("message_id") != expected_id
                or not isinstance(row.get("window_id"), str) or not row["window_id"]):
            raise HistoryError("experimental message identity/hash/ordinal mismatch")
    else:
        if any(key in row for key in ("message_id", "ordinal", "window_id")):
            raise HistoryError("legacy projection carries unknown archive identities")
        digest = hashlib.sha256(row["content"].encode("utf-8")).hexdigest()
        row.update(schema="conversation-history-v1", conversation_id=conversation_id,
                   message_id="legacy-" + hashlib.sha256(f"{conversation_id}\0{ordinal}".encode()).hexdigest(),
                   ordinal=ordinal, window_id=window, content_sha256=digest, migration_origin=origin)
    db.execute("INSERT INTO messages VALUES (?,?,?,?)", (row["message_id"], ordinal, row["window_id"], row["role"]))
    db.execute("INSERT INTO versions VALUES (?,?,?)", (row["message_id"], digest, _json(row)))
    db.execute("INSERT OR REPLACE INTO current_versions VALUES (?,?)", (row["message_id"], digest))
    db.execute("INSERT INTO window_totals VALUES (?,1,?,?) ON CONFLICT(window_id) DO UPDATE "
               "SET count=count+1,last_ordinal=excluded.last_ordinal", (row["window_id"], ordinal, ordinal))
    return row


def _parse_projection(db, state, *, eof, max_rows=MAX_ROWS):
    """Consume complete top-level members and individual message objects."""
    from motoko_core.episodic_history import HistoryError, _json
    text = state["buffer"]
    count = 0
    while count < max_rows:
        if state.get("large", {}).get("phase") != "content":
            text = text.lstrip()
        mode = state.get("mode", "start")
        if not text:
            break
        if mode in ("start", "colon", "array"):
            expected = {"start": "{", "colon": ":", "array": "["}[mode]
            if not text.startswith(expected):
                raise HistoryError("malformed legacy conversation JSON")
            text = text[1:]
            state["mode"] = {"start": "key", "colon": "array" if state.get("key") == "messages" else "value", "array": "message"}[mode]
            continue
        if mode in ("key", "next-key") and text.startswith("}"):
            if mode == "next-key":
                raise HistoryError("trailing conversation member comma")
            state["mode"] = "done"
            text = text[1:]
            continue
        if mode in ("message", "next-message") and text.startswith("]"):
            if mode == "next-message":
                raise HistoryError("trailing conversation message comma")
            state["mode"] = "member-end"
            text = text[1:]
            continue
        if mode in ("message-end", "member-end"):
            closing = "]" if mode == "message-end" else "}"
            if text.startswith(","):
                state["mode"] = "next-message" if mode == "message-end" else "next-key"
            elif text.startswith(closing):
                state["mode"] = "member-end" if mode == "message-end" else "done"
            else:
                raise HistoryError("invalid legacy JSON separator")
            text = text[1:]
            continue
        if mode == "done":
            raise HistoryError("trailing bytes after conversation JSON")
        if mode in ("message", "next-message") and "large" in state:
            from motoko_core.history_large_records import parse_large_message
            text = parse_large_message(db, state, text, eof=eof, decoder=_DECODER)
            if state["large"]["phase"] == "hash":
                break
            if not text:
                break
        try:
            value, end = _DECODER.raw_decode(text)
        except json.JSONDecodeError as exc:
            if mode in ("message", "next-message") and ("large" in state or len(text.encode()) >= 65536):
                from motoko_core.history_large_records import parse_large_message
                text = parse_large_message(db, state, text, eof=eof, decoder=_DECODER)
                break
            if eof:
                raise HistoryError("truncated or malformed legacy conversation JSON") from exc
            break
        if (not eof and not isinstance(value, (dict, list, str))
                and not any(char in " \t\r\n,]}" for char in text[end:])):
            break  # a number may continue in the next input chunk
        text = text[end:]
        if mode in ("key", "next-key"):
            if not isinstance(value, str) or value in state["keys"]:
                raise HistoryError("duplicate/invalid conversation member")
            state["keys"].append(value)
            state["key"] = value
            state["mode"] = "colon"
        elif mode in ("message", "next-message"):
            row = _insert_message(db, value, conversation_id=state["conversation_id"],
                                  ordinal=state["ordinal"], window=state["window"],
                                  origin="legacy-active-projection")
            db.execute("INSERT INTO active_messages VALUES (?,?)", (state["active_count"], _json(row)))
            state["ordinal"] += 1
            state["active_count"] += 1
            state["mode"] = "message-end"
            count += 1
        elif mode == "value":
            state["metadata"][state["key"]] = value
            state["mode"] = "member-end"
        else:
            raise HistoryError("invalid legacy parser checkpoint")
    state["buffer"] = text
    if len(text.encode("utf-8")) > MAX_RECORD_BYTES or len(_json(state["metadata"]).encode()) > MAX_RECORD_BYTES:
        raise HistoryError("legacy record exceeds bounded import limit; split/reprocess source explicitly")
    return count


def _import_tick(path, budget, cancel_event):
    from motoko_core.episodic_history import (_database, _json, _marker, _sync_directory,
                                             history_path, HistoryError)
    sources = _legacy_paths(path)
    signatures = [_signature(source) for source in sources]
    stage = _staging_path(path)
    ensure_private_dir(stage.parent)
    _sync_directory(path.parent)
    if _marker(path).exists():
        return "completed", 0, "deleted"
    if history_path(path).exists():
        return _upgrade_versions(path, budget)
    if signatures[-1] is None:
        return "completed", 0, "source no longer exists"
    from motoko_core.history_large_records import rollback_hashes
    with rollback_hashes(stage), _database(stage, create=True) as db:
        db.execute("CREATE TABLE IF NOT EXISTS import_progress (singleton INTEGER PRIMARY KEY, record TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS active_messages (position INTEGER PRIMARY KEY, record TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS content_chunks (message_id TEXT NOT NULL, chunk INTEGER NOT NULL, payload BLOB NOT NULL, PRIMARY KEY(message_id,chunk))")
        db.execute("CREATE TABLE IF NOT EXISTS window_totals (window_id TEXT PRIMARY KEY, count INTEGER NOT NULL, first_ordinal INTEGER, last_ordinal INTEGER)")
        row = db.execute("SELECT record FROM import_progress WHERE singleton=1").fetchone()
        if row:
            state = json.loads(row[0])
            if state["signatures"] != signatures:
                # Explicitly discard only the uncommitted staging import. Its
                # source has changed, so old offsets cannot confer provenance.
                db.execute("BEGIN IMMEDIATE")
                for table in ("messages", "versions", "windows", "active_messages", "import_progress", "state", "current_versions", "last_request", "content_chunks", "window_totals"):
                    db.execute("DELETE FROM " + table)
                db.execute("COMMIT")
                row = None
        if not row:
            state = {"signatures": signatures, "phase": 0, "offset": 0, "buffer": "", "ordinal": 0,
                     "active_count": 0, "metadata": {}, "keys": [], "mode": "start", "utf8_tail": "",
                     "conversation_id": path.stem, "window": "legacy-window-" + path.stem,
                     "last_window": "", "window_number": -1}
        used = 0
        parsed = 0
        db.execute("BEGIN IMMEDIATE")
        while used < budget and parsed < MAX_ROWS and state["phase"] < 3:
            if cancel_event is not None and cancel_event.is_set():
                break
            if state.get("large", {}).get("phase") == "hash":
                from motoko_core.history_large_records import hash_large_message
                count, finished = hash_large_message(db, state, budget=budget-used,
                    source_key=str(stage) + _json(signatures))
                used += count
                if finished:
                    parsed += 1
                else:
                    break
            source = sources[state["phase"]]
            if signatures[state["phase"]] is None:
                state["phase"] += 1
                continue
            if state["phase"] == 2 and state["buffer"]:
                parsed += _parse_projection(db, state,
                    eof=state["offset"] == signatures[state["phase"]][2], max_rows=MAX_ROWS-parsed)
                if parsed >= MAX_ROWS:
                    break
                if state.get("large", {}).get("phase") == "hash":
                    continue
            if state["phase"] < 2 and "\n" in state["buffer"]:
                chunk = b""  # Drain checkpointed complete rows before reading more.
            else:
                with source.open("rb") as handle:
                    handle.seek(state["offset"])
                    chunk = handle.read(min(65536, budget - used))
            used += len(chunk)
            state["offset"] += len(chunk)
            eof = state["offset"] == signatures[state["phase"]][2]
            data = base64.b64decode(state.pop("utf8_tail", "")) + chunk
            try:
                decoded = data.decode("utf-8")
                tail = b""
            except UnicodeDecodeError as exc:
                if exc.reason != "unexpected end of data" or eof:
                    raise HistoryError("invalid UTF-8 in legacy source") from exc
                decoded, tail = data[:exc.start].decode("utf-8"), data[exc.start:]
            state["utf8_tail"] = base64.b64encode(tail).decode("ascii")
            state["buffer"] += decoded
            if state["phase"] < 2:
                if state.pop("jsonl_terminator", False):
                    state["buffer"] = state["buffer"].lstrip(" \t\r")
                    if state["buffer"].startswith("\n"):
                        state["buffer"] = state["buffer"][1:]
                    elif not state["buffer"] and not eof:
                        state["jsonl_terminator"] = True
                        continue
                    else:
                        raise HistoryError("unterminated experimental JSONL tail; repair source before retry")
                if state["phase"] == 0 and (state.get("large") or len(state["buffer"].encode()) >= 65536):
                    from motoko_core.history_large_records import parse_large_message
                    state["buffer"] = parse_large_message(db, state, state["buffer"], eof=eof, decoder=_DECODER)
                    if state["large"]["phase"] == "hash":
                        continue
                    if state["large"]:
                        continue
                while "\n" in state["buffer"] and parsed < MAX_ROWS:
                    line, state["buffer"] = state["buffer"].split("\n", 1)
                    if not line.strip():
                        raise HistoryError("blank record in experimental JSONL")
                    line = line.lstrip()
                    value, end = _DECODER.raw_decode(line)
                    if line[end:].strip():
                        raise HistoryError("trailing bytes in experimental JSONL record")
                    if state["phase"] == 0:
                        _insert_message(db, value, conversation_id=path.stem, ordinal=state["ordinal"],
                                        window="", origin="experimental-jsonl")
                        state["ordinal"] += 1
                    else:
                        if (not isinstance(value, dict) or value.get("schema") != "conversation-window-v1"
                                or value.get("conversation_id") != path.stem
                                or type(value.get("window_number")) is not int
                                or value["window_number"] != state["window_number"] + 1
                                or not isinstance(value.get("window_id"), str) or not value["window_id"]
                                or value.get("previous_window_id", "") != state["last_window"]):
                            raise HistoryError("experimental window lineage mismatch")
                        count, first, last = db.execute("SELECT count,first_ordinal,last_ordinal FROM window_totals WHERE window_id=?", (value["window_id"],)).fetchone() or (0, None, None)
                        if value.get("first_window_id") != state.get("first_window", value["window_id"]):
                            raise HistoryError("experimental first-window lineage mismatch")
                        state.setdefault("first_window", value["window_id"])
                        if (value.get("archived_message_count") != count or value.get("first_ordinal") != first
                                or value.get("last_ordinal") != last):
                            raise HistoryError("experimental window ordinal coverage mismatch")
                        db.execute("INSERT INTO windows VALUES (?,?)", (value["window_id"], _json(value)))
                        state["last_window"] = value["window_id"]
                        state["window_number"] = value["window_number"]
                    parsed += 1
                if len(state["buffer"].encode()) > MAX_RECORD_BYTES:
                    raise HistoryError("experimental JSONL record exceeds bounded import limit")
                if eof and "\n" not in state["buffer"] and state["buffer"]:
                    raise HistoryError("unterminated experimental JSONL tail; repair source before retry")
            else:
                parsed += _parse_projection(db, state, eof=eof, max_rows=MAX_ROWS-parsed)
            if eof and not state["buffer"].strip() and not state.get("large"):
                if state["phase"] == 2 and state["mode"] != "done":
                    raise HistoryError("truncated legacy conversation source")
                state["phase"] += 1
                state["offset"] = 0
                state["buffer"] = ""
            elif not chunk and parsed >= MAX_ROWS:
                break
            elif not chunk and state["phase"] == 2 and state["mode"] == "done":
                break
        if signatures != [_signature(source) for source in sources]:
            raise HistoryError("legacy source changed during import; retry from verified source")
        db.execute("INSERT OR REPLACE INTO import_progress VALUES (1,?)", (_json(state),))
        if state["phase"] == 3:
            metadata = state["metadata"]
            if metadata.get("id") != path.stem or metadata.get("history_revision") or "messages" not in state["keys"]:
                raise HistoryError("legacy projection identity/schema mismatch")
            metadata.update(history_schema=2, history_revision=0, history_external_messages=True,
                            history_migration={"schema": 1, "experimental_rows": state["ordinal"] - state["active_count"],
                                               "active_overlap": "not inferred; surviving projection preserved separately"})
            metadata.setdefault("context_window", {"schema": "conversation-window-v1", "window_number": 0,
                "first_window_id": state["window"], "previous_window_id": "", "current_window_id": state["window"]})
            db.execute("UPDATE version_upgrade SET next_ordinal=? WHERE singleton=1", (state["ordinal"],))
            db.execute("INSERT OR REPLACE INTO state VALUES (1,0,?,?,?)", (state["ordinal"], "legacy-import", _json(metadata)))
        db.execute("COMMIT")
    if state["phase"] == 3:
        history_path(stage).replace(history_path(path))
        # Anchor the promoted archive before persisting removal of its staged
        # entry, so a crash cannot discard the completed import checkpoint.
        _sync_directory(path.parent)
        _sync_directory(stage.parent)
        return "completed", used, ""
    if state.get("large", {}).get("phase") == "hash":
        return "pending", used, "hashing oversized message"
    return "pending", used, "importing " + ("experimental messages", "window lineage", "surviving projection")[state["phase"]]


def _upgrade_versions(path, budget):
    from motoko_core.episodic_history import _database
    with _database(path, create=True) as db:
        db.execute("BEGIN IMMEDIATE")
        cursor = db.execute("SELECT next_ordinal FROM version_upgrade WHERE singleton=1").fetchone()[0]
        rows = db.execute("SELECT message_id,ordinal FROM messages WHERE ordinal>=? ORDER BY ordinal LIMIT ?",
                          (cursor, max(1, min(MAX_ROWS, budget // 512)))).fetchall()
        for message_id, ordinal in rows:
            versions = db.execute("SELECT content_sha256 FROM versions WHERE message_id=? LIMIT 2", (message_id,)).fetchall()
            if len(versions) == 1:
                db.execute("INSERT OR IGNORE INTO current_versions VALUES (?,?)", (message_id, versions[0][0]))
            # Multiple historical versions have no ordering in schema 1. A
            # normal current snapshot save supplies the pointer; unknown older
            # versions remain inspectable but withheld from answer evidence.
            cursor = ordinal + 1
        db.execute("UPDATE version_upgrade SET next_ordinal=? WHERE singleton=1", (cursor,))
        db.execute("COMMIT")
        return ("pending" if len(rows) == max(1, min(MAX_ROWS, budget // 512)) else "completed",
                min(budget, len(rows) * 512), "upgrading current-version mappings")


def migration_step(directory, *, max_files=2, max_bytes=8 * 1024 * 1024,
                   max_entries=64, cancel_event=None, active_conversation_id=""):
    from motoko_core.episodic_history import HistoryError, _json, _lock, _marker, _sync_directory
    directory = pathlib.Path(directory)
    ensure_private_dir(directory)
    registry = directory / ".history-migration.sqlite"
    if max_files < 1 or max_bytes < 1 or max_entries < 1:
        raise ValueError("migration budgets must be positive")
    with exclusive_file_lock(directory / ".history-migration.lock"):
        with sqlite3.connect(registry) as db:
            os.chmod(registry, 0o600)
            db.execute("PRAGMA synchronous=FULL")
            db.execute("CREATE TABLE IF NOT EXISTS sources (name TEXT PRIMARY KEY, signature TEXT, status TEXT, reason TEXT, attempted INTEGER DEFAULT 0)")
            db.execute("CREATE INDEX IF NOT EXISTS sources_pending ON sources(status,attempted,name)")
            db.execute("CREATE INDEX IF NOT EXISTS sources_attempts ON sources(attempted)")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS totals (status TEXT PRIMARY KEY, count INTEGER NOT NULL);
                INSERT OR IGNORE INTO totals VALUES ('completed',0),('pending',0);
                CREATE TRIGGER IF NOT EXISTS source_added AFTER INSERT ON sources BEGIN
                    UPDATE totals SET count=count+1 WHERE status=new.status;
                END;
                CREATE TRIGGER IF NOT EXISTS source_status AFTER UPDATE OF status ON sources WHEN old.status!=new.status BEGIN
                    UPDATE totals SET count=count-1 WHERE status=old.status;
                    UPDATE totals SET count=count+1 WHERE status=new.status;
                END;
            """)
            iterator = _DISCOVERY.get(str(directory))
            if iterator is None:
                iterator = _DISCOVERY[str(directory)] = os.scandir(directory)
            scanned = 0
            for _ in range(max_entries):
                try:
                    entry = next(iterator)
                except StopIteration:
                    iterator.close()
                    _DISCOVERY.pop(str(directory), None)
                    break
                scanned += 1
                if entry.name.startswith(".") or not entry.name.endswith(".json") or not entry.is_file(follow_symlinks=False):
                    continue
                path = directory / entry.name
                if _marker(path).exists():
                    continue
                signature = _json([_signature(source) for source in _legacy_paths(path)])
                db.execute("INSERT INTO sources(name,signature,status,reason) VALUES (?,?,'pending','discovered') "
                           "ON CONFLICT(name) DO UPDATE SET signature=excluded.signature,status='pending',reason='source changed' WHERE signature!=excluded.signature",
                           (entry.name, signature))
            db.commit()
            _sync_directory(directory)
            rows = db.execute("SELECT name FROM sources WHERE status='pending' AND name!=? ORDER BY attempted,name LIMIT ?",
                              (active_conversation_id + ".json", max_files)).fetchall()
            used = 0
            processed = 0
            pending_reasons = []
            for (name,) in rows:
                if used >= max_bytes or (cancel_event is not None and cancel_event.is_set()):
                    break
                path = directory / name
                processed += 1
                try:
                    with exclusive_file_lock(_lock(path)):
                        status, count, reason = _import_tick(path, max_bytes - used, cancel_event)
                    used += count
                except (HistoryError, OSError, ValueError, sqlite3.DatabaseError) as exc:
                    status, reason = "pending", type(exc).__name__ + ": " + str(exc)
                    # An invalid record rolls back this tick. Account the full
                    # allowance so repeated malformed files cannot evade bounds.
                    used = max_bytes
                if status == "pending":
                    pending_reasons.append({"conversation_id": path.stem, "reason": reason})
                db.execute("UPDATE sources SET status=?,reason=?,attempted=(SELECT coalesce(max(attempted),0)+1 FROM sources) WHERE name=?",
                           (status, reason, name))
                db.commit()
            counts = dict(db.execute("SELECT status,count FROM totals"))
            return {"completed": counts.get("completed", 0), "pending": counts.get("pending", 0),
                    "files_examined": processed, "entries_examined": scanned, "source_bytes": used,
                    "pending_reasons": pending_reasons}
