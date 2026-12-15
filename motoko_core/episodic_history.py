"""Durable, realm-local raw history; no model or adaptive planner is enabled.

SQLite is Python's standard-library embedded file format, not a database server.
The transaction contains immutable message versions and the active snapshot.
The adjacent JSON is an inspectable projection, repaired from SQLite on load.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib
import sqlite3
import uuid
from contextlib import contextmanager

from motoko_core.state import durable_atomic_write, ensure_private_dir, exclusive_file_lock, sync_directory_ancestors

SCHEMA = 2
MAX_MIGRATION_BYTES = 8 * 1024 * 1024


class HistoryError(RuntimeError):
    """History is unavailable; do not replace the surviving source transcript."""


class StaleConversation(HistoryError):
    """Another save committed after this snapshot was loaded."""


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash(value) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def history_path(path: pathlib.Path) -> pathlib.Path:
    return path.with_suffix(".history.sqlite")


def _marker(path: pathlib.Path) -> pathlib.Path:
    return path.parent / ".history-deleted" / path.stem


def _lock(path: pathlib.Path) -> pathlib.Path:
    # Never unlink a lock inode: waiting writers must share the deletion lock.
    return path.parent / ".history-locks" / path.stem


def _sync_directory(path: pathlib.Path) -> None:
    sync_directory_ancestors(path)


@contextmanager
def _database(path: pathlib.Path, *, create: bool = False):
    dbpath = history_path(path)
    if dbpath.exists() and dbpath.stat().st_size == 0 and not create:
        raise HistoryError("empty history database; preserved source must be reviewed")
    if not dbpath.exists() and not create:
        raise HistoryError("history database missing")
    connection = None
    try:
        connection = sqlite3.connect(dbpath.absolute().as_uri(), uri=True, timeout=5, isolation_level=None)
        os.chmod(dbpath, 0o600)
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA journal_mode=DELETE")
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1, SCHEMA) or (version == 0 and not create):
            raise HistoryError("unsupported history schema; source reprocessing required")
        if version == 0:
            connection.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE state (singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    revision INTEGER NOT NULL, next_ordinal INTEGER NOT NULL,
                    request_hash TEXT NOT NULL, snapshot TEXT NOT NULL);
                CREATE TABLE messages (message_id TEXT PRIMARY KEY, ordinal INTEGER UNIQUE NOT NULL,
                    window_id TEXT NOT NULL, role TEXT NOT NULL);
                CREATE INDEX messages_window ON messages(window_id,ordinal);
                CREATE TABLE versions (message_id TEXT NOT NULL, content_sha256 TEXT NOT NULL,
                    record TEXT NOT NULL, PRIMARY KEY(message_id, content_sha256));
                CREATE TABLE windows (window_id TEXT PRIMARY KEY, record TEXT NOT NULL);
                PRAGMA user_version=1;
                COMMIT;
            """)
            _sync_directory(path.parent)
            version = 1
        if version == 1 and create:
            # Constant-size structural upgrade. Existing message mappings are
            # populated only by a bounded, inspectable light-lane pass.
            connection.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE current_versions (message_id TEXT PRIMARY KEY, content_sha256 TEXT NOT NULL);
                CREATE TABLE last_request (singleton INTEGER PRIMARY KEY, identities TEXT NOT NULL);
                CREATE TABLE version_upgrade (singleton INTEGER PRIMARY KEY, next_ordinal INTEGER NOT NULL);
                INSERT INTO version_upgrade VALUES (1,0);
                PRAGMA user_version=2;
                COMMIT;
            """)
            _sync_directory(path.parent)
        yield connection
    except sqlite3.DatabaseError as exc:
        raise HistoryError(f"history database operation failed ({type(exc).__name__}); raw source retained") from exc
    finally:
        if connection is not None:
            connection.close()


def _request_hash(conv: dict) -> str:
    row = copy.deepcopy(conv)
    row.pop("updated", None)
    return _hash(row)


def _project(path: pathlib.Path, snapshot: dict) -> None:
    durable_atomic_write(path, json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n")


def _accept_snapshot(conv: dict, source: dict, snapshot: dict, references: tuple) -> None:
    """Attach committed identities without replacing mutable foreground state.

    No I/O occurs here. Ordinary saves never replace message/queue containers or
    their content. A foreground append or streamed delta during fsync therefore
    survives; the next save archives it with the same identity. Compaction only
    removes the captured prefix, leaving any concurrent appends in place.
    """
    archived = snapshot.get("messages", [])
    before = source.get("messages", [])
    current = conv.get("messages", [])
    # The source capture receives identities as the raw transaction is built.
    used = set()
    for index, (old, saved) in enumerate(zip(references, before)):
        if id(old) in used:
            # Malformed callers can repeat the same dictionary in a transcript.
            # Each position still represents a distinct turn.
            if index < len(current) and current[index] is old:
                current[index] = dict(old)
                old = current[index]
        used.add(id(old))
        for key in ("message_id", "ordinal", "window_id"):
            if key in saved:
                old[key] = saved[key]
    trim = len(before) - len(archived)
    if trim > 0 and len(current) >= trim:
        if all(current[i].get("message_id") == before[i].get("message_id")
               and current[i].get("content") == before[i].get("content")
               for i in range(trim)):
            del current[:trim]
    for key, value in snapshot.items():
        if key == "messages":
            continue
        if key in ("history_revision", "history_schema", "updated", "context_window"):
            conv[key] = copy.deepcopy(value)
        elif (key not in conv and key not in source) or (key in conv and conv.get(key) == source.get(key)):
            conv[key] = copy.deepcopy(value)


def read_history_record(db, payload: str | bytes) -> dict:
    """Decode an inspected raw record, materializing chunked legacy content."""
    row = json.loads(payload)
    if row.pop("_history_content_chunks", False):
        row["content"] = b"".join(item[0] for item in db.execute(
            "SELECT payload FROM content_chunks WHERE message_id=? ORDER BY chunk", (row.pop("_history_chunk_owner", row["message_id"]),))).decode("utf-8")
        if hashlib.sha256(row["content"].encode("utf-8")).hexdigest() != row["content_sha256"]:
            raise HistoryError("chunked raw history hash mismatch")
        row.pop("content_chars", None)
    return row


def _read_snapshot(db, payload: str) -> dict:
    snapshot = json.loads(payload)
    if snapshot.pop("history_external_messages", False):
        snapshot["messages"] = [read_history_record(db, row[0]) for row in db.execute(
            "SELECT record FROM active_messages ORDER BY position")]
    return snapshot


def _conflicts(path: pathlib.Path) -> pathlib.Path:
    return path.parent / ".history-conflicts" / path.stem


def _retain_conflict(path: pathlib.Path, source: dict) -> pathlib.Path:
    directory = _conflicts(path)
    ensure_private_dir(directory)
    draft = directory / (_request_hash(source) + ".json")
    durable_atomic_write(draft, _json(source) + "\n")
    _sync_directory(directory.parent)
    _sync_directory(path.parent)
    return draft


def conflict_drafts(path: pathlib.Path) -> list[dict]:
    """Explicit content-free inspection of preserved competing snapshots."""
    path = pathlib.Path(path)
    with exclusive_file_lock(_lock(path)):
        if _marker(path).exists():
            return []
        return [{"draft": item.stem, "bytes": item.stat().st_size}
                for item in sorted(_conflicts(path).glob("*.json"))]


def fork_conflict_draft(path: pathlib.Path, draft_id: str, *, updated: str) -> dict:
    """Recover a reviewed competing snapshot as a new, independently owned chat."""
    if len(draft_id) != 64 or any(ch not in "0123456789abcdef" for ch in draft_id):
        raise ValueError("invalid draft identity")
    path = pathlib.Path(path)
    with exclusive_file_lock(_lock(path)):
        if _marker(path).exists():
            raise HistoryError("conversation was deleted; its drafts cannot be recovered")
        draft_path = _conflicts(path) / (draft_id + ".json")
        with draft_path.open(encoding="utf-8") as handle:
            source = json.load(handle)
        if not isinstance(source, dict) or source.get("id") != path.stem or _request_hash(source) != draft_id:
            raise HistoryError("draft identity/content mismatch")
        recovered = copy.deepcopy(source)
        recovered["id"] = path.stem + "-recovered-" + uuid.uuid4().hex[:12]
        recovered["title"] = "Recovered draft: " + str(source.get("title", "Untitled"))
        for key in list(recovered):
            if key.startswith("history_") or key == "context_window":
                recovered.pop(key)
        for message in recovered.get("messages", []):
            for key in ("message_id", "ordinal", "window_id", "schema", "conversation_id", "content_sha256", "migration_origin"):
                message.pop(key, None)
        recovered["recovered_from_conversation_id"] = path.stem
        from motoko_core.message_parts import copy_fork_assets
        copy_fork_assets(path, path.with_name(recovered["id"] + ".json"), recovered)
        save_history_snapshot(recovered, path.with_name(recovered["id"] + ".json"), updated=updated)
        return recovered


def save_history_snapshot(conv: dict, path: pathlib.Path, *, updated: str,
                          rollover: dict | None = None, _project_directory: pathlib.Path | None = None) -> None:
    """Commit raw evidence and active state together, then update the JSON view.

    Only the bounded active window is examined. Message and ordinal lookups use
    primary indexes. Stale snapshots fail visibly instead of overwriting history.
    Exact retry after a commit/projection failure reuses the committed transaction.
    """
    from motoko_core.message_parts import normalize_message
    for message in conv.get("messages", []):
        if isinstance(message, dict):
            normalize_message(message)
    path = pathlib.Path(path)
    ensure_private_dir(path.parent)
    with exclusive_file_lock(_lock(path)):
        if _marker(path).exists():
            raise HistoryError("conversation was deleted; create a new conversation")
        if not history_path(path).exists() and (
            path.parent.parent / "conversation-history" / (path.stem + ".jsonl")
        ).exists():
            raise HistoryError("experimental history needs strict migration before further saves")
        if not history_path(path).exists() and (conv.get("history_revision") or conv.get("history_schema")):
            raise HistoryError("archived conversation has lost its history database")
        references = tuple(conv.get("messages", []))
        source = copy.deepcopy(conv)
        source["messages"] = [copy.deepcopy(row) for row in references]
        if rollover is not None and rollover.get("source_sha256"):
            if _hash({"summary": source.get("summary", ""), "messages": source["messages"]}) != rollover["source_sha256"]:
                raise StaleConversation("conversation changed while summarizing; retry compaction")
        request_hash = _hash({"conversation": _request_hash(source), "rollover": rollover})
        with _database(path, create=True) as db:
            from . import chat_directory
            chat_directory.begin(db, path.parent)
            from .chat_projects import require_owner
            require_owner(db, _project_directory or path.parent, source)
            stored = db.execute("SELECT revision,next_ordinal,request_hash,snapshot FROM state WHERE singleton=1").fetchone()
            revision, ordinal = (stored[0], stored[1]) if stored else (0, 0)
            expected = int(source.get("history_revision", 0))
            if expected != revision:
                if stored and stored[2] == request_hash:
                    db.execute("ROLLBACK")
                    snapshot = _read_snapshot(db, stored[3])
                    # Retry starts with the original unannotated source. Stable
                    # positional correspondence is valid only for an exact hash.
                    identities = db.execute("SELECT identities FROM last_request WHERE singleton=1").fetchone()
                    if not identities:
                        raise HistoryError("committed retry identities missing; reload saved conversation")
                    for message, identity in zip(source["messages"], json.loads(identities[0])):
                        message.update(identity)
                    _project(path, snapshot)
                    _accept_snapshot(conv, source, snapshot, references)
                    return
                draft = _retain_conflict(path, source)
                raise StaleConversation(f"conversation changed on disk; reload committed state; recover preserved draft with fork-draft: {draft}")
            snapshot = copy.deepcopy(source)
            if stored and stored[2] == "legacy-import" and not source.get("history_schema"):
                migrated = _read_snapshot(db, stored[3])
                old_rows = migrated.get("messages", [])
                def plain(row):
                    return {key: value for key, value in row.items() if key not in {
                        "schema", "conversation_id", "message_id", "ordinal", "window_id",
                        "content_sha256", "migration_origin"}}
                if [plain(row) for row in old_rows] != source.get("messages", []):
                    draft = _retain_conflict(path, source)
                    raise StaleConversation(f"legacy source migrated; reload committed state; preserved draft: {draft}")
                snapshot["messages"] = copy.deepcopy(old_rows)
                snapshot["context_window"] = migrated["context_window"]
                snapshot["history_migration"] = migrated["history_migration"]
            window = snapshot.setdefault("context_window", {
                "schema": "conversation-window-v1", "window_number": 0,
                "current_window_id": "window-" + uuid.uuid4().hex,
                "previous_window_id": "",
            })
            window.setdefault("first_window_id", window["current_window_id"])
            starting_ordinal = ordinal
            seen_ids = set()
            for message in snapshot.get("messages", []):
                if (not isinstance(message, dict) or not isinstance(message.get("role"), str)
                        or not isinstance(message.get("content"), str)):
                    raise HistoryError("invalid message record; raw source retained")
                message_id = str(message.get("message_id", ""))
                if message_id and message_id in seen_ids:
                    raise HistoryError("duplicate message identity in active transcript")
                found = db.execute("SELECT ordinal,window_id,role FROM messages WHERE message_id=?", (message_id,)).fetchone() if message_id else None
                if found:
                    if (message.get("ordinal") != found[0] or message.get("window_id") != found[1]
                            or str(message.get("role", "")) != found[2]):
                        raise HistoryError("message identity conflicts with archived evidence")
                else:
                    if message_id:
                        raise HistoryError("message identity is missing from history; refusing reconstruction")
                    message_id = "msg-" + uuid.uuid4().hex
                    message.update(message_id=message_id, ordinal=ordinal, window_id=window["current_window_id"])
                    db.execute("INSERT INTO messages VALUES (?,?,?,?)", (message_id, ordinal, window["current_window_id"], str(message.get("role", ""))))
                    ordinal += 1
                seen_ids.add(message_id)
                digest = hashlib.sha256(message["content"].encode("utf-8")).hexdigest()
                raw = dict(message, schema="conversation-history-v1", conversation_id=str(snapshot.get("id", "")), content_sha256=digest)
                if not found:
                    # Archival time is distinct from an actual event/turn
                    # timestamp. Never retrodate undated legacy evidence.
                    raw["recorded_at"] = updated
                db.execute("INSERT OR IGNORE INTO versions VALUES (?,?,?)", (message_id, digest, _json(raw)))
                if message.get("role") == "assistant" and message.get("evidence_dependencies"):
                    db.execute("CREATE TABLE IF NOT EXISTS guarded_turns(message_id TEXT,digest TEXT,dependencies TEXT,"
                               "PRIMARY KEY(message_id,digest)) WITHOUT ROWID")
                    db.execute("INSERT OR IGNORE INTO guarded_turns VALUES(?,?,?)",
                               (message_id, digest, _json(message["evidence_dependencies"])))
                # Metadata-only saves leave current evidence unchanged. An
                # actual pointer change remains visible to derived generation
                # and incremental-index triggers, including a content revert.
                # Use two indexed statements inside this transaction: SQLite's
                # UPSERT DO UPDATE forces ABORT inside existing schema-1 queue
                # triggers, overriding their INSERT OR IGNORE conflict policy.
                db.execute("UPDATE current_versions SET content_sha256=? "
                           "WHERE message_id=? AND content_sha256!=?", (digest, message_id, digest))
                db.execute("INSERT OR IGNORE INTO current_versions VALUES (?,?)", (message_id, digest))
            db.execute("UPDATE version_upgrade SET next_ordinal=? WHERE singleton=1 AND next_ordinal=?",
                       (ordinal, starting_ordinal))
            source["messages"] = copy.deepcopy(snapshot.get("messages", []))
            if rollover is not None:
                retained = max(0, int(rollover["retained_message_count"]))
                closed = dict(window, reason=rollover.get("reason", "compaction"), closed_at=updated,
                              summary_sha256=hashlib.sha256(str(rollover["summary"]).encode("utf-8")).hexdigest(),
                              retained_message_count=retained, last_ordinal=ordinal - 1)
                db.execute("INSERT INTO windows VALUES (?,?)", (window["current_window_id"], _json(closed)))
                snapshot["messages"] = snapshot.get("messages", [])[-retained:] if retained else []
                snapshot["summary"] = rollover["summary"]
                snapshot["summary_artifact"] = rollover.get("summary_artifact", {})
                snapshot["last_auto_compact_message_count"] = retained
                snapshot["context_window"] = dict(window, window_number=window["window_number"] + 1,
                    previous_window_id=window["current_window_id"], current_window_id="window-" + uuid.uuid4().hex)
            snapshot["history_revision"] = revision + 1
            snapshot["history_schema"] = SCHEMA
            snapshot["updated"] = updated
            from motoko_core.conversation_revisions import update_snapshot_proof
            update_snapshot_proof(db, snapshot, revision + 1)
            db.execute("INSERT OR REPLACE INTO state VALUES (1,?,?,?,?)", (revision + 1, ordinal, request_hash, _json(snapshot)))
            if snapshot.get("chatgpt_import"):
                db.execute("CREATE TABLE IF NOT EXISTS import_status(singleton INTEGER PRIMARY KEY CHECK(singleton=1), complete INTEGER NOT NULL)")
                db.execute("INSERT OR REPLACE INTO import_status VALUES (1,?)",
                           (int(snapshot["chatgpt_import"].get("complete") is True),))
            identities = [{key: message[key] for key in ("message_id", "ordinal", "window_id")}
                          for message in source.get("messages", [])]
            db.execute("INSERT OR REPLACE INTO last_request VALUES (1,?)", (_json(identities),))
            chat_directory.save_policy(db, snapshot)
            chat_directory.publish(db, snapshot, ordinal, proof=request_hash)
            db.execute("COMMIT")  # FULL sync: raw evidence and active state precede JSON replacement.
        _sync_directory(path.parent)
        _project(path, snapshot)
        _accept_snapshot(conv, source, snapshot, references)


def fork_history_snapshot(path: pathlib.Path, target: pathlib.Path, *, title: str | None,
                          updated: str, expected_revision: int, cancel_event=None, progress=None,
                          through: dict | None = None) -> dict:
    """Publish an independent canonical copy; incomplete copies stay invisible.

    Copy raw versions/windows, never derived indexes or live job state. Stable
    message identities are scoped to the new conversation, so copied evidence
    can be recalled even after deleting the parent. Existing archives need no
    schema change; their normal light-lane index maintenance builds new indexes.
    """
    import tempfile
    import shutil
    from motoko_core.message_parts import assets_dir, image_parts, read_image, store_image, copy_fork_assets

    path, target = pathlib.Path(path), pathlib.Path(target)
    if path.parent != target.parent or path == target or target.suffix != ".json":
        raise ValueError("fork must have a distinct identity in the same conversation directory")

    def check():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("fork cancelled; original conversation unchanged")

    keep = {
        "chat_project_id", "project_history_restricted", "branch", "project", "endpoint", "model", "chat_model", "reasoning_preset",
        "context_items", "context_profile", "conversation_engine_version", "recall_mode",
        "recall_history_sources", "recall_source_group", "recall_semantic_history", "recall_outside",
        "messages", "summary", "summary_artifact", "context_window", "working_notes",
        "working_drafts", "chatgpt_import", "import_origin", "history_schema", "history_revision",
    }

    def remap(value):
        if isinstance(value, dict):
            return {key: target.stem if key == "conversation_id" and item == path.stem else remap(item)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [remap(item) for item in value]
        return value

    with history_read_connection(path) as source, exclusive_file_lock(_lock(target)):
        check()
        if source is None:
            raise HistoryError("source history unavailable; finish import or migration before forking")
        if target.exists() or history_path(target).exists() or assets_dir(target).exists() or _marker(target).exists():
            raise HistoryError("fork destination already exists")
        revision, ordinal, payload = source.execute("SELECT revision,next_ordinal,snapshot FROM state WHERE singleton=1").fetchone()
        if revision != expected_revision:
            raise StaleConversation("conversation changed; reload before forking")
        if source.execute("SELECT COUNT(*) FROM current_versions").fetchone()[0] != source.execute("SELECT COUNT(*) FROM messages").fetchone()[0]:
            raise HistoryError("finish history migration before forking")
        original = _read_snapshot(source, payload)
        cutoff = None
        if through is not None:
            from .message_actions import endpoint
            cutoff = endpoint(source, through, path.stem)[0]
            ordinal = cutoff + 1
        child = remap({key: copy.deepcopy(value) for key, value in original.items() if key in keep})
        child.update(id=target.stem, title=title or "Fork: " + str(original.get("title") or "Untitled"),
                     title_kind="manual", created=updated, updated=updated,
                     fork_origin={"schema": "conversation-fork-v1", "conversation_id": path.stem,
                                  "revision": revision, "last_ordinal": ordinal - 1, "created": updated})
        child["recall_history_sources"] = [cid for cid in child.get("recall_history_sources", []) if cid != path.stem]
        if cutoff is not None:
            # No historical provenance exists for these thread-derived fields.
            # Never inherit later summaries, notes, drafts or attachments. This
            # does not rewind approved account-wide memory/document retrieval.
            for key in ("summary", "summary_artifact", "working_notes", "working_drafts",
                        "recall_source_group", "chatgpt_import", "import_origin"):
                child.pop(key, None)
            child["context_items"] = []
            child["recall_history_sources"] = []
            child["title"] = title or f"Fork through message {cutoff + 1}"
            child["fork_origin"]["selected_endpoint"] = {
                key: through[key] for key in ("message_id", "digest", "ordinal", "role")}
            # Start a fresh normal window with the same eight-message tail used
            # by native rollover. All admitted raw history remains recallable.
            tail = source.execute("SELECT v.record FROM messages m JOIN current_versions c USING(message_id) "
                "JOIN versions v ON v.message_id=c.message_id AND v.content_sha256=c.content_sha256 "
                "WHERE m.ordinal<=? ORDER BY m.ordinal DESC LIMIT 8", (cutoff,)).fetchall()
            child["messages"] = [remap(read_history_record(source, record)) for (record,) in reversed(tail)]
            windows = source.execute("SELECT window_id,min(ordinal),max(ordinal) FROM messages "
                "WHERE ordinal<=? GROUP BY window_id ORDER BY min(ordinal)", (cutoff,)).fetchall()
            child["context_window"] = {"schema": "conversation-window-v1", "window_number": len(windows),
                "current_window_id": "window-" + uuid.uuid4().hex,
                "previous_window_id": windows[-1][0], "first_window_id": windows[0][0]}
        with tempfile.TemporaryDirectory(prefix=".fork-", dir=path.parent) as temporary:
            staged = pathlib.Path(temporary) / target.name
            copied_images = set()
            with _database(staged, create=True) as dest:
                dest.execute("BEGIN IMMEDIATE")
                for table, columns in (("messages", 4), ("windows", 2), ("current_versions", 2)):
                    if cutoff is None:
                        rows = source.execute(f"SELECT * FROM {table}")
                    elif table == "messages":
                        rows = source.execute("SELECT * FROM messages WHERE ordinal<=?", (cutoff,))
                    elif table == "current_versions":
                        rows = source.execute("SELECT c.* FROM current_versions c JOIN messages m USING(message_id) "
                                              "WHERE m.ordinal<=?", (cutoff,))
                    else:
                        # Rebuild prefix-only lineage; original closed-window
                        # summaries/last ordinals may refer to later turns.
                        rows = [(wid, _json({"schema": "conversation-window-v1", "window_number": n,
                            "current_window_id": wid, "previous_window_id": windows[n-1][0] if n else "",
                            "first_window_id": windows[0][0], "last_ordinal": last,
                            "reason": "selected-message-fork"})) for n, (wid, first, last) in enumerate(windows)]
                    for row in rows:
                        check()
                        dest.execute(f"INSERT INTO {table} VALUES ({','.join('?' for _ in range(columns))})", row)
                versions = (source.execute("SELECT message_id,content_sha256,record FROM versions") if cutoff is None
                    else source.execute("SELECT v.message_id,v.content_sha256,v.record FROM versions v "
                        "JOIN messages m USING(message_id) WHERE m.ordinal<=?", (cutoff,)))
                for count, (mid, digest, record) in enumerate(versions, 1):
                    check()
                    message = read_history_record(source, record)
                    message["conversation_id"] = target.stem
                    for part in image_parts(message):
                        if part["sha256"] not in copied_images:
                            store_image(staged, read_image(path, part), name=part.get("name", "image"))
                            copied_images.add(part["sha256"])
                    dest.execute("INSERT INTO versions VALUES (?,?,?)", (mid, digest, _json(message)))
                    if message.get("role") == "assistant" and message.get("evidence_dependencies"):
                        dest.execute("CREATE TABLE IF NOT EXISTS guarded_turns(message_id TEXT,digest TEXT,dependencies TEXT,"
                                     "PRIMARY KEY(message_id,digest)) WITHOUT ROWID")
                        dest.execute("INSERT INTO guarded_turns VALUES(?,?,?)",
                                     (mid, digest, _json(message["evidence_dependencies"])))
                    if progress and count % 32 == 0:
                        progress(f"forking: {count} message versions, {len(copied_images)} images")
                dest.execute("UPDATE version_upgrade SET next_ordinal=? WHERE singleton=1", (ordinal,))
                dest.execute("INSERT INTO state VALUES (1,?,?,?,?)", (revision, ordinal, "fork-seed", _json(child)))
                dest.execute("COMMIT")
            copy_fork_assets(path, staged, child)
            check()
            save_history_snapshot(child, staged, updated=updated, _project_directory=target.parent)
            check()
            # Assets precede the atomic canonical publication. JSON is a
            # repairable projection; readers can discover the SQLite file alone.
            from . import chat_directory
            from .chat_projects import require_owner
            with chat_directory.write(target.parent) as db:
                require_owner(db, target.parent, child)
                chat_directory.publish(db, child, ordinal)
                published_assets = False
                try:
                    if assets_dir(staged).exists():
                        os.rename(assets_dir(staged), assets_dir(target))
                        published_assets = True
                        _sync_directory(target.parent)
                    os.rename(history_path(staged), history_path(target))
                    _sync_directory(target.parent)
                except BaseException:
                    if published_assets and not history_path(target).exists():
                        shutil.rmtree(assets_dir(target))
                    raise
                try:
                    _project(target, child)
                except OSError:
                    pass  # A later load repairs the projection from committed SQLite.
            return child


def load_history_snapshot(path: pathlib.Path) -> dict | None:
    path = pathlib.Path(path)
    with exclusive_file_lock(_lock(path)):
        if _marker(path).exists():
            return None
        if not history_path(path).exists():
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return None
            except (OSError, ValueError) as exc:
                raise HistoryError("conversation source is unreadable; recovery required") from exc
            if not isinstance(value, dict):
                raise HistoryError("invalid conversation source")
            if value.get("history_revision") or value.get("history_schema"):
                raise HistoryError("archived conversation has lost its history database")
            return value
        try:
            projection = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            projection = None
        # A process can die after SQLite creates the empty inode but before
        # schema commit. Only an explicitly unarchived surviving source permits
        # initialization; a lost established archive must still fail visibly.
        initialize = (isinstance(projection, dict) and not projection.get("history_schema")
                      and not projection.get("history_revision"))
        with _database(path, create=initialize) as db:
            row = db.execute("SELECT snapshot FROM state WHERE singleton=1").fetchone()
            if not row:
                # A crash creating an empty schema precedes the first raw transaction.
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    return None
            snapshot = _read_snapshot(db, row[0])
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            current = None
        if current != snapshot:
            _project(path, snapshot)
        return snapshot


def history_rows(path: pathlib.Path, *, after_ordinal: int = -1,
                 after_content_sha256: str | None = None, limit: int = 100) -> list[dict]:
    """Inspect a bounded page, preserving all recorded content versions."""
    if not 1 <= limit <= 1000:
        raise ValueError("history page limit must be between 1 and 1000")
    with exclusive_file_lock(_lock(path)):
        if _marker(path).exists() or not history_path(path).exists():
            return []
        with _database(path) as db:
            result = []
            if after_content_sha256 is not None:
                message = db.execute("SELECT message_id FROM messages WHERE ordinal=?", (after_ordinal,)).fetchone()
                if message:
                    result.extend(read_history_record(db, row[0]) for row in db.execute(
                        "SELECT record FROM versions WHERE message_id=? AND content_sha256>? "
                        "ORDER BY content_sha256 LIMIT ?", (message[0], after_content_sha256, limit)))
            if len(result) == limit:
                return result
            # Separate indexed seeks avoid SQLite choosing a lifetime versions
            # scan plus global sort for a compound OR/join pagination predicate.
            messages = db.execute("SELECT message_id FROM messages WHERE ordinal>? ORDER BY ordinal LIMIT ?",
                                  (after_ordinal, limit - len(result))).fetchall()
            for (message_id,) in messages:
                result.extend(read_history_record(db, row[0]) for row in db.execute(
                    "SELECT record FROM versions WHERE message_id=? ORDER BY content_sha256 LIMIT ?",
                    (message_id, limit - len(result))))
                if len(result) == limit:
                    break
            return result



def _import_pending(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='import_status'").fetchone():
        return False
    return db.execute("SELECT complete FROM import_status WHERE singleton=1").fetchone() != (1,)


@contextmanager
def history_read_connection(path: pathlib.Path, *, blocking: bool = True, include_importing: bool = False):
    """Locked, query-only archive access for bounded indexed evidence services.

    A tombstoned/missing/uninitialized store yields None. Callers must use
    current_versions for answer evidence; versions includes superseded drafts.
    The returned connection is valid only inside this context manager.
    """
    path = pathlib.Path(path)
    with exclusive_file_lock(_lock(path), blocking=blocking):
        if _marker(path).exists() or not history_path(path).exists():
            yield None
            return
        with _database(path) as db:
            db.execute("PRAGMA query_only=ON")
            if not include_importing and _import_pending(db):
                yield None
                return
            if db.execute("PRAGMA user_version").fetchone()[0] < 2:
                yield None  # Light migration has not established current versions.
                return
            if not db.execute("SELECT 1 FROM state WHERE singleton=1").fetchone():
                yield None
                return
            yield db


@contextmanager
def history_derived_connection(path: pathlib.Path, *, blocking: bool = True):
    """Hold the archive writer guard for bounded, rebuildable side indexes.

    This never initializes or upgrades canonical history. A missing/tombstoned
    archive yields None. Callers own transactions and may modify only their
    derived tables; ordinary evidence queries use history_read_connection.
    """
    path = pathlib.Path(path)
    with exclusive_file_lock(_lock(path), blocking=blocking):
        if _marker(path).exists() or not history_path(path).exists():
            yield None
            return
        with _database(path) as db:
            if _import_pending(db):
                yield None
                return
            if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA:
                raise HistoryError("history schema migration required before derived maintenance")
            if not db.execute("SELECT 1 FROM state WHERE singleton=1").fetchone():
                yield None
                return
            yield db


def current_history_rows(path: pathlib.Path, *, after_ordinal: int = -1,
                         through_ordinal: int | None = None, limit: int = 100) -> list[dict]:
    """Bounded current-version/neighbor page using the ordinal index."""
    if not 1 <= limit <= 1000:
        raise ValueError("history page limit must be between 1 and 1000")
    through = through_ordinal if through_ordinal is not None else 9223372036854775807
    with history_read_connection(path) as db:
        if db is None:
            return []
        return [read_history_record(db, row[0]) for row in db.execute(
            "SELECT v.record FROM messages m JOIN current_versions c USING(message_id) "
            "JOIN versions v ON v.message_id=c.message_id AND v.content_sha256=c.content_sha256 "
            "WHERE m.ordinal>? AND m.ordinal<=? ORDER BY m.ordinal LIMIT ?",
            (after_ordinal, through, limit))]


def read_current_message(path, message_id, content_sha256=None, *, include_importing=False, blocking=True):
    """Fetch one current canonical record, never a superseded source version."""
    with history_read_connection(path, include_importing=include_importing, blocking=blocking) as db:
        if db is None:
            raise HistoryError("conversation source unavailable")
        found = db.execute("SELECT substr(CAST(v.record AS BLOB),1,1048577) FROM current_versions c JOIN versions v "
            "ON v.message_id=c.message_id AND v.content_sha256=c.content_sha256 WHERE c.message_id=?",
            (message_id,)).fetchone()
        if found is None:
            raise HistoryError("message source unavailable")
        if len(found[0]) > 1048576:
            raise HistoryError("message exceeds bounded image source read; use text passage recall")
        row = read_history_record(db, found[0])
        if content_sha256 is not None and row.get("content_sha256") != content_sha256:
            raise HistoryError("message source changed")
        if hashlib.sha256(row["content"].encode()).hexdigest() != row.get("content_sha256"):
            raise HistoryError("message source hash mismatch")
        return row


def delete_history(path: pathlib.Path) -> int:
    path = pathlib.Path(path)
    with exclusive_file_lock(path.parent / ".import-locks" / path.stem):
        return _delete_history(path)


def _delete_history(path: pathlib.Path) -> int:
    """Tombstone first, then delete owned bytes under the same writer lock."""
    path = pathlib.Path(path)
    removed = 0
    with exclusive_file_lock(_lock(path)):
        marker = _marker(path)
        ensure_private_dir(marker.parent)
        durable_atomic_write(marker, "deleted\n")
        _sync_directory(path.parent)
        from . import chat_directory
        if (path.parent / chat_directory.NAME).exists():
            with chat_directory.write(path.parent) as db:
                chat_directory.remove(db, path.stem)
        legacy = path.parent.parent / "conversation-history"
        staging = path.parent / ".history-imports" / path.name
        directories = {path.parent, marker.parent}
        owned_paths = [path, history_path(path), path.with_suffix(".history.jsonl"),
                       path.with_suffix(".windows.jsonl"), legacy / (path.stem + ".jsonl"),
                       legacy / (path.stem + ".windows.jsonl"), history_path(staging)]
        for database in (history_path(path), history_path(staging)):
            owned_paths.extend(pathlib.Path(str(database) + suffix) for suffix in ("-journal", "-wal", "-shm"))
        # Crash-left atomic projection temporaries may contain the full source.
        owned_paths.extend(path.parent.glob("." + path.name + ".*.tmp"))
        draft_directory = _conflicts(path)
        if draft_directory.exists():
            owned_paths.extend(draft_directory.glob("*.json"))
            owned_paths.extend(draft_directory.glob(".*.tmp"))
        for owned in owned_paths:
            try:
                owned.unlink()
                removed += 1
                directories.add(owned.parent)
            except FileNotFoundError:
                pass
        from motoko_core.message_parts import assets_dir
        import shutil
        assets = assets_dir(path)
        if assets.is_symlink():
            assets.unlink()
        elif assets.exists():
            shutil.rmtree(assets)
        directories.add(path.parent)
        # The old experimental writer used these lock inodes. Retain empty
        # locks intentionally: unlinking lets a waiting writer use a new inode.
        # Old-version processes must be stopped before migrating/deleting.
        for directory in directories:
            _sync_directory(directory)
    return removed


def migration_step(directory: pathlib.Path, **kwargs) -> dict:
    from motoko_core.history_migration import migration_step as migrate
    return migrate(directory, **kwargs)


def history_status(path: pathlib.Path) -> dict:
    """Return content-free schema, health and progress information."""
    with exclusive_file_lock(_lock(path)):
        if _marker(path).exists():
            return {"status": "deleted"}
        if not history_path(path).exists():
            status = {"status": "legacy", "schema": 0}
            registry = path.parent / ".history-migration.sqlite"
            if registry.exists():
                try:
                    with sqlite3.connect(registry.resolve().as_uri() + "?mode=ro", uri=True) as registry_db:
                        pending = registry_db.execute("SELECT status,reason FROM sources WHERE name=?", (path.name,)).fetchone()
                    if pending:
                        status.update(migration_status=pending[0], migration_reason=pending[1])
                except sqlite3.DatabaseError as exc:
                    raise HistoryError("history migration checkpoint is unreadable") from exc
            return status
        with _database(path) as db:
            row = db.execute("SELECT revision,next_ordinal FROM state WHERE singleton=1").fetchone()
            return {"status": "importing" if _import_pending(db) else "ready" if row else "initializing", "schema": db.execute("PRAGMA user_version").fetchone()[0],
                    "revision": row[0] if row else 0, "messages": row[1] if row else 0}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("status", "inspect", "migrate", "recover", "drafts", "fork-draft"))
    parser.add_argument("path", type=pathlib.Path, help="conversation JSON path, or conversations directory for migrate")
    parser.add_argument("--after-ordinal", type=int, default=-1)
    parser.add_argument("--after-content-sha256", default=None,
                        help="last row hash, paired with its ordinal to page through versions")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--draft", help="reviewed draft hash for fork-draft recovery")
    args = parser.parse_args()
    if args.operation == "status":
        value = history_status(args.path)
    elif args.operation == "inspect":
        value = history_rows(args.path, after_ordinal=args.after_ordinal,
                             after_content_sha256=args.after_content_sha256, limit=args.limit)
    elif args.operation == "migrate":
        value = migration_step(args.path)
    elif args.operation == "drafts":
        value = conflict_drafts(args.path)
    elif args.operation == "fork-draft":
        import datetime
        recovered = fork_conflict_draft(args.path, args.draft or "",
            updated=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
        value = {"recovered_conversation_id": recovered["id"]}
    else:
        value = {"recovered": load_history_snapshot(args.path) is not None}
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
