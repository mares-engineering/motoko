"""Light-lane scheduling and progress for canonical large-message passages."""
from __future__ import annotations

import json
import pathlib

from motoko_core import history_passages as passages
from motoko_core.history_search import RecallBudget, RecallStopped, _connection, _canonical, _schema, _time_key, _timestamp

REASONS = {"source-record-exceeds-budget", "chunked-source-not-indexed", "source-terms-exceed-budget"}


def _initialize(db):
    passages.initialize(db)
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='history_passage_backfill'").fetchone():
        schema = db.execute("SELECT schema FROM history_passage_backfill WHERE singleton=1").fetchone()
        if schema is None or schema[0] != 1:
            raise RecallStopped("history-passage-backfill-schema-unsupported")
        return
    db.execute("CREATE TABLE history_passage_backfill(singleton INTEGER PRIMARY KEY,schema INTEGER NOT NULL,"
               "next_ordinal INTEGER NOT NULL,active TEXT NOT NULL,ready_count INTEGER NOT NULL)")
    db.execute("INSERT INTO history_passage_backfill VALUES (1,1,0,'',0)")
    db.execute("CREATE TABLE history_passage_queue(sequence INTEGER PRIMARY KEY AUTOINCREMENT,message_id TEXT UNIQUE NOT NULL)")
    for name, event, target, when in (("insert", "INSERT", "NEW", ""),
            ("update", "UPDATE", "NEW", " WHEN OLD.content_sha256!=NEW.content_sha256"),
            ("delete", "DELETE", "OLD", "")):
        db.execute(f"CREATE TRIGGER history_passage_{name} AFTER {event} ON current_versions{when} BEGIN "
            f"UPDATE history_passage_backfill SET ready_count=max(0,ready_count-coalesce((SELECT counted FROM history_passage_sources WHERE message_id={target}.message_id),0)); "
            f"UPDATE history_passage_sources SET ready=0,counted=0 WHERE message_id={target}.message_id; "
            f"INSERT OR IGNORE INTO history_passage_queue(message_id) VALUES ({target}.message_id); END")


def status(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='history_passage_backfill'").fetchone():
        return {"schema": 1, "complete": False, "ready": 0, "reason": "needs-light-backfill"}
    row = db.execute("SELECT schema,next_ordinal,active,ready_count FROM history_passage_backfill WHERE singleton=1").fetchone()
    if row is None or row[0] != 1:
        raise RecallStopped("history-passage-backfill-schema-unsupported")
    total = db.execute("SELECT next_ordinal FROM state WHERE singleton=1").fetchone()[0]
    queued = bool(db.execute("SELECT 1 FROM history_passage_queue LIMIT 1").fetchone())
    complete = row[1] >= total and not row[2] and not queued
    return {"schema": 1, "complete": complete, "ready": row[3], "next_ordinal": row[1],
            "total": total, "active": bool(row[2]), "queued": queued,
            "reason": "ready" if complete else "needs-light-backfill"}


def maintain(path, budget=None, *, max_bytes=16384, max_records=64):
    if not 1 <= max_records <= 128:
        raise ValueError("invalid history passage record limit")
    budget = budget or RecallBudget(max_seconds=1, max_vm_steps=500000)
    path = pathlib.Path(path)
    try:
        with _connection(path, budget, write=True) as db:
            if db is None:
                return {"complete": False, "reason": "history-migration-pending"}
            with db, budget.sql(db):
                db.execute("BEGIN IMMEDIATE")
                if _schema(db) is None:
                    return {"complete": False, "reason": "history-search-pending"}
                _initialize(db)
                cursor, active = db.execute("SELECT next_ordinal,active FROM history_passage_backfill").fetchone()
                queued = db.execute("SELECT message_id FROM history_passage_queue ORDER BY sequence LIMIT ?",
                                    (max_records,)).fetchall()
                chosen = [active] if active else [row[0] for row in queued]
                if not chosen:
                    rows = db.execute("SELECT message_id,ordinal FROM messages WHERE ordinal>=? ORDER BY ordinal LIMIT ?",
                                      (cursor, max_records)).fetchall()
                    chosen = [row[0] for row in rows]
                else:
                    rows = []
                scanned, progress = 0, {}
                for message_id in chosen:
                    budget.check()
                    canonical = _canonical(db, message_id)
                    if canonical and canonical[4] is None:
                        canonical = None
                    indexed = db.execute("SELECT content_sha256,status FROM history_search_rows WHERE message_id=?",
                                         (message_id,)).fetchone()
                    if canonical and (indexed is None or indexed[0] != canonical[3]):
                        progress = {"ready": False, "reason": "history-search-pending"}
                        break
                    scanned += 1
                    if rows:
                        cursor = next(ordinal + 1 for identifier, ordinal in rows if identifier == message_id)
                    if canonical and indexed[1] in REASONS:
                        before = db.execute("SELECT counted FROM history_passage_sources WHERE message_id=?", (message_id,)).fetchone()
                        progress = passages.maintain_message(db, path, message_id, budget, max_bytes=max_bytes)
                        if progress["ready"]:
                            if not before or not before[0]:
                                db.execute("UPDATE history_passage_backfill SET ready_count=ready_count+1")
                                db.execute("UPDATE history_passage_sources SET counted=1 WHERE message_id=?", (message_id,))
                            metadata = json.loads(db.execute("SELECT metadata FROM history_passage_sources WHERE message_id=?",
                                                            (message_id,)).fetchone()[0])
                            db.execute("UPDATE history_search_rows SET timestamp=? WHERE message_id=?",
                                       (_time_key(_timestamp(metadata)), message_id))
                        elif progress["reason"] != "invalid-source":
                            active = message_id
                            break
                    active = ""
                    db.execute("DELETE FROM history_passage_queue WHERE message_id=?", (message_id,))
                    if progress:
                        break  # At most one content page in this light tick.
                db.execute("UPDATE history_passage_backfill SET next_ordinal=?,active=?", (cursor, active))
                return dict(status(db), scanned=scanned, passage=progress, source_bytes=budget.source_bytes,
                            vm_steps=budget.vm_steps)
    except BaseException:
        passages.discard_hashes(path)
        raise
