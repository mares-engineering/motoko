"""Bounded relevance postings derived from the existing lexical history index.

Companion schema 1 adds empty tables in the light lane, then copies only bounded
pages of term frequencies and word counts. No canonical content is reparsed.
The independent queue survives older Motoko versions consuming the base queue.
Queries use the old postings until this companion is ready; raw sources and
current-version checks remain authoritative in history_search.
"""
from __future__ import annotations

SCHEMA = 1


def impact(frequency, word_count):
    return frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * word_count / 100))


def status(db, total):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='history_rank_state'").fetchone():
        return {"schema": SCHEMA, "complete": False, "next_ordinal": 0, "pending": False,
                "reason": "needs-light-ranking-backfill"}
    row = db.execute("SELECT schema,next_ordinal FROM history_rank_state WHERE singleton=1").fetchone()
    if row is None or row[0] != SCHEMA:
        from motoko_core.history_search import RecallStopped
        raise RecallStopped("history-ranking-schema-unsupported")
    pending = bool(db.execute("SELECT 1 FROM history_rank_queue LIMIT 1").fetchone())
    complete = row[1] >= total and not pending
    return {"schema": SCHEMA, "complete": complete, "next_ordinal": row[1], "pending": pending,
            "reason": "ready" if complete else "needs-light-ranking-backfill"}


def initialize(db):
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='history_rank_state'").fetchone():
        status(db, 0)  # Reject unknown versions, never replace them silently.
        return
    # New empty indexes: no unbounded CREATE INDEX scan over an existing corpus.
    for statement in (
        "CREATE TABLE history_rank_state(singleton INTEGER PRIMARY KEY,schema INTEGER NOT NULL,next_ordinal INTEGER NOT NULL)",
        "INSERT INTO history_rank_state VALUES(1,1,0)",
        "CREATE TABLE history_rank_rows(message_id TEXT PRIMARY KEY,content_sha256 TEXT NOT NULL)",
        "CREATE TABLE history_rank_terms(term TEXT NOT NULL,impact REAL NOT NULL,ordinal INTEGER NOT NULL,"
        "message_id TEXT NOT NULL,PRIMARY KEY(term,impact DESC,ordinal DESC)) WITHOUT ROWID",
        "CREATE INDEX history_rank_owner ON history_rank_terms(message_id,term)",
        "CREATE TABLE history_rank_queue(sequence INTEGER PRIMARY KEY AUTOINCREMENT,message_id TEXT UNIQUE NOT NULL)",
    ):
        db.execute(statement)
    for name, event, target, when in (
        ("insert", "INSERT", "NEW", ""),
        ("update", "UPDATE", "NEW", " WHEN OLD.content_sha256!=NEW.content_sha256"),
        ("delete", "DELETE", "OLD", ""),
    ):
        db.execute(f"CREATE TRIGGER history_rank_{name} AFTER {event} ON current_versions{when} BEGIN "
                   f"DELETE FROM history_rank_rows WHERE message_id={target}.message_id; "
                   f"INSERT OR IGNORE INTO history_rank_queue(message_id) VALUES ({target}.message_id); END")


def current(db, message_id, digest):
    row = db.execute("SELECT content_sha256 FROM history_rank_rows WHERE message_id=?", (message_id,)).fetchone()
    return row is not None and row[0] == (digest or "")


def remove(db, message_id):
    db.execute("DELETE FROM history_rank_terms WHERE message_id=?", (message_id,))
    db.execute("DELETE FROM history_rank_rows WHERE message_id=?", (message_id,))


def store(db, message_id, digest, ordinal, word_count, words):
    remove(db, message_id)
    db.executemany("INSERT INTO history_rank_terms VALUES(?,?,?,?)",
                   ((word, impact(frequency, word_count), ordinal, message_id)
                    for word, frequency in words.items()))
    db.execute("INSERT INTO history_rank_rows VALUES(?,?)", (message_id, digest or ""))


def candidates(db, term, limit):
    """At most limit candidates, using bounded index seeks with no source scan.

    Reserve a quarter for recent mentions when a term is common. Fill overlap
    with remaining relevance hits; equal relevance keeps the newest first.
    The +1 probe records incomplete coverage, never a claim of exhaustive recall.
    """
    relevant = db.execute("SELECT ordinal,message_id FROM history_rank_terms WHERE term=? "
                          "ORDER BY impact DESC,ordinal DESC LIMIT ?", (term, limit + 1)).fetchall()
    if len(relevant) <= limit:
        return relevant, False, len(relevant)
    recent_count = max(1, limit // 4)
    recent = db.execute("SELECT ordinal,message_id FROM history_search_terms WHERE term=? "
                        "ORDER BY ordinal DESC LIMIT ?", (term, recent_count)).fetchall()
    relevant_count = limit - recent_count
    combined = dict.fromkeys(relevant[:relevant_count] + recent + relevant[relevant_count:limit])
    return list(combined)[:limit], True, len(relevant) + len(recent)
