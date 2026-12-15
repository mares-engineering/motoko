"""Bounded derived search over Motoko-owned canonical conversation archives.

Search schema 2 lives inside each archive and is deleted with it. Initialization
and backfill are explicit light-lane work, never a query side effect. Triggers on
current-version pointers enqueue only changed messages; stale postings are always
checked against the canonical pointer before becoming evidence. Unknown derived
schemas fail visibly. Schema 1 upgrades in the light lane by adding a scalar
source generation and three triggers; postings/backfill checkpoints survive.
Source generations change on current-version insert/update/delete, so queued
input and other metadata-only saves do not invalidate retrieved evidence.

Receipt offsets count Unicode codepoints in the original message. The content
hash identifies the complete canonical version, while span_sha256 identifies the
returned exact substring. Diagnostic state contains counts and reason codes only.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import inspect
import json
import math
import pathlib
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from motoko_core.episodic_history import history_derived_connection, history_read_connection
from motoko_core.state import FileLockBusy
from motoko_core.context_limits import MAX_SOURCE_SPAN_CHARS, MAX_HISTORY_RECEIPTS
from motoko_core import history_ranking

SEARCH_SCHEMA = 2
MAX_CONVERSATIONS = 16
MAX_SOURCE_BYTES = 65536
MAX_TERMS_PER_ROW = 1024
MAX_SPAN_CHARS = 8192
MAX_POSTINGS = 128
MAX_MAINTENANCE_TERMS = 16384
_STOPWORDS = frozenset("a an and are as at be been but by can did do does for from had has have how i in is it me my of on or our she should that the their them there they this to was we were what when where which who why will with would you your".split())


class RecallStopped(RuntimeError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class _MaintenancePause(Exception):
    pass


class _DeadlineEvent:
    def __init__(self, owner, external):
        self.owner, self.external = owner, external

    def is_set(self):
        return bool((self.external is not None and self.external.is_set())
                    or time.monotonic() >= self.owner.deadline)

    def wait(self, timeout=None):
        until = self.owner.deadline if timeout is None else min(self.owner.deadline, time.monotonic() + timeout)
        while not self.is_set() and time.monotonic() < until:
            time.sleep(min(0.01, max(0.0, until - time.monotonic())))
        return self.is_set()


@dataclass
class RecallBudget:
    max_calls: int = 4
    max_queries: int = 6
    max_vm_steps: int = 1000000
    max_seconds: float = 30.0
    cancel_event: object = None
    max_input_tokens: int = 48000
    max_output_tokens: int = 6000
    max_results: int = 64
    max_result_tokens: int = 16000
    max_source_bytes: int = 4 * 1024 * 1024
    max_span_chars: int = MAX_SPAN_CHARS
    calls: int = 0
    queries: int = 0
    vm_steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    results: int = 0
    result_tokens: int = 0
    source_bytes: int = 0
    archive_opens: int = 0
    started: float = field(default_factory=time.monotonic)

    def __post_init__(self):
        self._external_cancel = self.cancel_event
        self.cancel_event = _DeadlineEvent(self, self._external_cancel)

    @property
    def deadline(self):
        return self.started + self.max_seconds

    def remaining_seconds(self):
        self.check()
        return max(0.0, self.deadline - time.monotonic())

    @property
    def model_max_tokens(self):
        return max(0, min(2048, self.max_output_tokens - self.output_tokens))

    def check(self):
        if self._external_cancel is not None and self._external_cancel.is_set():
            raise RecallStopped("cancelled")
        if time.monotonic() >= self.deadline:
            raise RecallStopped("deadline-exhausted")
        if self.vm_steps > self.max_vm_steps:
            raise RecallStopped("query-work-exhausted")

    def _consume(self, field_name, amount):
        self.check()
        if not isinstance(amount, int) or isinstance(amount, bool) or amount < 0:
            raise ValueError("invalid budget reservation")
        if getattr(self, field_name) + amount > getattr(self, "max_" + field_name):
            raise RecallStopped(field_name.replace("_", "-") + "-exhausted")
        setattr(self, field_name, getattr(self, field_name) + amount)

    def reserve(self, kind, amount=1):
        if kind not in {"calls", "queries"}:
            raise ValueError("invalid budget kind")
        self._consume(kind, amount)

    def consume_tokens(self, *, input_tokens=0, output_tokens=0):
        self._consume("input_tokens", input_tokens)
        self._consume("output_tokens", output_tokens)

    def consume_results(self, tokens, count=1):
        self._consume("results", count)
        self._consume("result_tokens", tokens)

    @contextlib.contextmanager
    def sql(self, db):
        self.check()
        stopped = []
        def charge():
            self.check()
            if self.vm_steps + 100 > self.max_vm_steps:
                raise RecallStopped("query-work-exhausted")
            self.vm_steps += 100
        charge()  # Charge partial statements; many cheap calls are not free.
        def progress():
            try:
                charge()
            except RecallStopped as exc:
                stopped.append(exc)
                return 1
            return 0
        db.set_progress_handler(progress, 100)
        try:
            yield
        except sqlite3.OperationalError:
            if stopped:
                raise stopped[0]
            raise
        finally:
            db.set_progress_handler(None, 0)
        self.check()


def _words(text, limit=MAX_TERMS_PER_ROW + 1):
    result = collections.Counter()
    for match in re.finditer(r"\w+", text.casefold()):
        word = match.group()
        if len(word) > 128:
            continue
        result[word] += 1
        if len(result) >= limit:
            break
    return result


def _timestamp(row):
    return str(row.get("created") or row.get("timestamp") or row.get("archived_at") or "")


def _time_key(value):
    if not value:
        return ""
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            # Old timezone-free timestamps carry no invented timezone. ISO
            # lexical ordering is still useful within that explicit source.
            return parsed.isoformat(timespec="microseconds")
        return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds")
    except (ValueError, TypeError):
        return ""


@contextlib.contextmanager
def _connection(path, budget, *, write=False):
    manager = history_derived_connection if write else history_read_connection
    while True:
        budget.check()
        try:
            with manager(path, blocking=False) as db:
                yield db
            return
        except FileLockBusy:
            time.sleep(0.001)


def _schema(db):
    exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='history_search_state'").fetchone()
    if not exists:
        return None
    row = db.execute("SELECT schema_version,next_ordinal,indexed_count,withheld_count FROM history_search_state WHERE singleton=1").fetchone()
    if not row or row[0] not in (1, SEARCH_SCHEMA):
        raise RecallStopped("unsupported-history-search-schema")
    return row


def _initialize(db):
    # One short transaction publishes schema, checkpoint and enqueue triggers.
    # No existing source is scanned or copied here.
    for statement in (
        "CREATE TABLE history_search_state (singleton INTEGER PRIMARY KEY, schema_version INTEGER NOT NULL, next_ordinal INTEGER NOT NULL, indexed_count INTEGER NOT NULL, withheld_count INTEGER NOT NULL, generation INTEGER NOT NULL)",
        "INSERT INTO history_search_state SELECT 1,2,0,0,0,revision FROM state WHERE singleton=1",
        "CREATE TABLE history_search_rows (message_id TEXT PRIMARY KEY, content_sha256 TEXT NOT NULL, ordinal INTEGER UNIQUE NOT NULL, window_id TEXT NOT NULL, timestamp TEXT NOT NULL, word_count INTEGER NOT NULL, status TEXT NOT NULL)",
        "CREATE INDEX history_search_time ON history_search_rows(timestamp,ordinal)",
        "CREATE INDEX history_search_window ON history_search_rows(window_id,ordinal)",
        "CREATE TABLE history_search_terms (term TEXT NOT NULL, ordinal INTEGER NOT NULL, message_id TEXT NOT NULL, frequency INTEGER NOT NULL, window_id TEXT NOT NULL, timestamp TEXT NOT NULL, PRIMARY KEY(term,ordinal)) WITHOUT ROWID",
        "CREATE INDEX history_search_term_owner ON history_search_terms(message_id,term)",
        "CREATE INDEX history_search_term_time ON history_search_terms(term,timestamp,ordinal)",
        "CREATE INDEX history_search_term_window ON history_search_terms(term,window_id,ordinal)",
        "CREATE TABLE history_search_lexicon (term TEXT PRIMARY KEY, documents INTEGER NOT NULL)",
        "CREATE TABLE history_search_queue (sequence INTEGER PRIMARY KEY AUTOINCREMENT, message_id TEXT UNIQUE NOT NULL)",
        "CREATE TRIGGER history_search_insert AFTER INSERT ON current_versions WHEN NOT EXISTS (SELECT 1 FROM history_search_rows WHERE message_id=NEW.message_id AND content_sha256=NEW.content_sha256) BEGIN INSERT OR IGNORE INTO history_search_queue(message_id) VALUES (NEW.message_id); END",
        "CREATE TRIGGER history_search_update AFTER UPDATE ON current_versions WHEN OLD.content_sha256!=NEW.content_sha256 BEGIN INSERT OR IGNORE INTO history_search_queue(message_id) VALUES (NEW.message_id); END",
        "CREATE TRIGGER history_search_delete AFTER DELETE ON current_versions BEGIN INSERT OR IGNORE INTO history_search_queue(message_id) VALUES (OLD.message_id); END",
    ):
        db.execute(statement)
    _generation_triggers(db)


def _generation_triggers(db):
    for name, operation, condition in (
        ("insert", "INSERT", ""),
        ("update", "UPDATE", " WHEN OLD.content_sha256!=NEW.content_sha256"),
        ("delete", "DELETE", ""),
    ):
        db.execute(f"CREATE TRIGGER history_search_generation_{name} AFTER {operation} ON current_versions"
                   + condition + " BEGIN UPDATE history_search_state SET generation=generation+1 WHERE singleton=1; END")


def _upgrade_schema(db):
    # Single-row metadata plus constant-size DDL. Canonical sources, postings,
    # pending corrections and the backfill cursor are not scanned or rewritten.
    db.execute("ALTER TABLE history_search_state ADD COLUMN generation INTEGER NOT NULL DEFAULT 0")
    db.execute("UPDATE history_search_state SET schema_version=2,generation=(SELECT revision FROM state WHERE singleton=1) WHERE singleton=1")
    _generation_triggers(db)


def _payload(db, rowid, budget, *, maintenance=False):
    with db.blobopen("versions", "record", rowid, readonly=True) as payload:
        length = len(payload)
        if length > MAX_SOURCE_BYTES:
            return None, "source-record-exceeds-budget"
        if maintenance and length > budget.max_source_bytes - budget.source_bytes:
            raise _MaintenancePause("source-byte-page-full")
        budget._consume("source_bytes", length)
        row = json.loads(payload.read(length))
    if row.get("_history_content_chunks"):
        return row, "chunked-source-not-indexed"
    if not isinstance(row.get("content"), str):
        raise RecallStopped("invalid-history-source")
    if hashlib.sha256(row["content"].encode("utf-8")).hexdigest() != row.get("content_sha256"):
        raise RecallStopped("history-source-hash-mismatch")
    return row, ""


def _canonical(db, message_id):
    return db.execute(
        "SELECT m.ordinal,m.window_id,m.role,c.content_sha256,v.rowid FROM messages m "
        "LEFT JOIN current_versions c USING(message_id) LEFT JOIN versions v "
        "ON v.message_id=c.message_id AND v.content_sha256=c.content_sha256 WHERE m.message_id=?",
        (message_id,)).fetchone()


def _index_message(db, message_id, budget, remaining_terms=MAX_MAINTENANCE_TERMS):
    canonical = _canonical(db, message_id)
    previous = db.execute("SELECT content_sha256,status FROM history_search_rows WHERE message_id=?", (message_id,)).fetchone()
    if canonical and previous and canonical[3] == previous[0]:
        if history_ranking.current(db, message_id, canonical[3]):
            return False, 0  # Revert-before-maintenance or duplicate backfill.
        # Ranking migration copies existing bounded metadata, not raw content.
        pairs = db.execute("SELECT term,frequency FROM history_search_terms WHERE message_id=?", (message_id,)).fetchall()
        old_terms = db.execute("SELECT count(*) FROM history_rank_terms WHERE message_id=?", (message_id,)).fetchone()[0]
        if len(pairs) + old_terms > remaining_terms:
            return None, 0
        word_count = db.execute("SELECT word_count FROM history_search_rows WHERE message_id=?", (message_id,)).fetchone()[0]
        history_ranking.store(db, message_id, canonical[3], canonical[0], word_count, dict(pairs))
        return False, len(pairs) + old_terms  # Source unchanged; its projection changed.
    row, reason, words = None, "source-version-unavailable", {}
    if canonical and canonical[4] is not None:
        row, reason = _payload(db, canonical[4], budget, maintenance=True)
        words = _words(row["content"]) if row and not reason else {}
        if len(words) > MAX_TERMS_PER_ROW:
            words, reason = {}, "source-terms-exceed-budget"
    old_words = db.execute("SELECT term FROM history_search_terms WHERE message_id=?", (message_id,)).fetchall() if previous else []
    term_work = len(old_words) + len(words)
    if term_work > remaining_terms:
        # Admit a whole message before changing any derived row. This bounds
        # SQL work for high-vocabulary pages while committing earlier progress.
        return None, 0
    if previous:
        for (word,) in old_words:
            db.execute("UPDATE history_search_lexicon SET documents=documents-1 WHERE term=?", (word,))
            db.execute("DELETE FROM history_search_lexicon WHERE term=? AND documents=0", (word,))
        db.execute("DELETE FROM history_search_terms WHERE message_id=?", (message_id,))
        db.execute("DELETE FROM history_search_rows WHERE message_id=?", (message_id,))
        column = "indexed_count" if previous[1] == "indexed" else "withheld_count"
        db.execute(f"UPDATE history_search_state SET {column}={column}-1 WHERE singleton=1")
    if not canonical:
        history_ranking.remove(db, message_id)
        return bool(previous), term_work
    ordinal, window_id, role, digest, rowid = canonical
    timestamp = _time_key(_timestamp(row)) if row else ""
    status_value = reason or "indexed"
    db.execute("INSERT INTO history_search_rows VALUES (?,?,?,?,?,?,?)",
               (message_id, digest or "", ordinal, window_id, timestamp, sum(words.values()), status_value))
    for word, frequency in words.items():
        db.execute("INSERT INTO history_search_terms VALUES (?,?,?,?,?,?)",
                   (word, ordinal, message_id, frequency, window_id, timestamp))
        db.execute("INSERT INTO history_search_lexicon VALUES (?,1) ON CONFLICT(term) DO UPDATE SET documents=documents+1", (word,))
    history_ranking.store(db, message_id, digest, ordinal, sum(words.values()), words)
    column = "indexed_count" if not reason else "withheld_count"
    db.execute(f"UPDATE history_search_state SET {column}={column}+1 WHERE singleton=1")
    return True, term_work


def _status(db):
    schema = _schema(db)
    total = db.execute("SELECT next_ordinal FROM state WHERE singleton=1").fetchone()[0]
    if schema is None:
        return {"schema": SEARCH_SCHEMA, "status": "needs-light-backfill", "complete": False,
                "next_ordinal": 0, "total": total, "indexed": 0, "withheld": 0, "pending": True}
    queued = bool(db.execute("SELECT 1 FROM history_search_queue LIMIT 1").fetchone())
    ranking = history_ranking.status(db, total)
    complete = schema[0] == SEARCH_SCHEMA and schema[1] >= total and not queued and ranking["complete"]
    state_status = "needs-light-schema-upgrade" if schema[0] != SEARCH_SCHEMA else ("ready" if complete else "needs-light-backfill")
    from motoko_core.history_passage_maintenance import status as passage_status
    from motoko_core.history_vectors import status as vector_status
    passages = passage_status(db)
    try:
        embeddings = vector_status(db)
    except RecallStopped as exc:
        if exc.reason != "history-vector-schema-unsupported":
            raise
        embeddings = {"complete": False, "reason": exc.reason}
    return {"schema": schema[0], "status": state_status,
            "complete": complete, "next_ordinal": schema[1], "total": total,
            "indexed": schema[2] + passages["ready"], "withheld": max(0, schema[3] - passages["ready"]),
            "pending": queued or ranking["pending"], "passages": passages, "embeddings": embeddings,
            "ranking": ranking}


def status(path, *, budget=None):
    """Read bounded content-free progress, without creating a derived index."""
    budget = budget or RecallBudget()
    with _connection(pathlib.Path(path), budget) as db:
        if db is None:
            return {"schema": SEARCH_SCHEMA, "status": "source-unavailable", "complete": False,
                    "indexed": 0, "withheld": 0, "pending": False}
        with budget.sql(db):
            return _status(db)


def maintain_history_search(path, *, page_size=128, budget=None):
    """Commit at most page_size queued/backfill records in the light CPU lane.

    Oversized records advance the checkpoint as visibly withheld. A failed or
    interrupted transaction preserves the previous checkpoint and queued edits.
    Queued edits and initial backfill share each page. Term admission bounds
    insertions plus removals to 16,384 terms and a conservative share of the
    caller's remaining SQL budget. Byte/time admission commits a smaller page
    before exhaustion. Explicit cancellation still rolls back the active page.
    """
    if not isinstance(page_size, int) or not 1 <= page_size <= 256:
        raise ValueError("invalid history maintenance page size")
    budget = budget or RecallBudget(max_vm_steps=5000000, max_source_bytes=page_size * MAX_SOURCE_BYTES,
                                    max_seconds=5.0)
    with _connection(pathlib.Path(path), budget, write=True) as db:
        if db is None:
            return {"schema": SEARCH_SCHEMA, "status": "source-unavailable", "complete": False,
                    "rows": 0, "changed": 0, "indexed": 0, "withheld": 0}
        try:
            with budget.sql(db):
                db.execute("BEGIN IMMEDIATE")
                if _schema(db) is None:
                    _initialize(db)
                elif _schema(db)[0] == 1:
                    _upgrade_schema(db)
                history_ranking.initialize(db)
                queued = db.execute("SELECT message_id FROM history_search_queue ORDER BY sequence LIMIT ?",
                                    (max(1, page_size // 2),)).fetchall()
                rank_queued = db.execute("SELECT message_id FROM history_rank_queue ORDER BY sequence LIMIT ?",
                                         (max(1, page_size // 2),)).fetchall()
                selected = list(dict.fromkeys(row[0] for row in queued + rank_queued))[:page_size]
                cursor = _schema(db)[1]
                backfill = db.execute("SELECT message_id,ordinal FROM messages WHERE ordinal>=? ORDER BY ordinal LIMIT ?",
                                      (cursor, page_size - len(selected))).fetchall()
                selected.extend(row[0] for row in backfill)
                rank_cursor = db.execute("SELECT next_ordinal FROM history_rank_state WHERE singleton=1").fetchone()[0]
                rank_backfill = db.execute("SELECT message_id,ordinal FROM messages WHERE ordinal>=? ORDER BY ordinal LIMIT ?",
                                           (rank_cursor, page_size)).fetchall()
                selected = list(dict.fromkeys(selected + [row[0] for row in rank_backfill]))[:page_size]
                changed, term_work = 0, 0
                processed = set()
                paused_reason = ""
                # Measured worst-case indexed term work is below 128 SQLite
                # instructions per insertion/removal. Reserve 50% extra plus
                # fixed checkpoint overhead, retaining actual progress-handler
                # enforcement as an independent hard bound.
                term_limit = min(MAX_MAINTENANCE_TERMS,
                                 max(0, (budget.max_vm_steps - budget.vm_steps - 20000) // 192))
                for message_id in dict.fromkeys(selected):
                    budget.check()
                    if processed and budget.deadline - time.monotonic() < 0.1:
                        paused_reason = "time-page-full"
                        break
                    try:
                        did_change, message_terms = _index_message(db, message_id, budget, term_limit - term_work)
                    except _MaintenancePause as exc:
                        paused_reason = str(exc)
                        break
                    if did_change is None:
                        paused_reason = "term-page-full"
                        break
                    changed += bool(did_change)
                    term_work += message_terms
                    processed.add(message_id)
                    db.execute("DELETE FROM history_search_queue WHERE message_id=?", (message_id,))
                    db.execute("DELETE FROM history_rank_queue WHERE message_id=?", (message_id,))
                for message_id, ordinal in backfill:
                    if message_id not in processed:
                        break
                    cursor = ordinal + 1
                db.execute("UPDATE history_search_state SET next_ordinal=? WHERE singleton=1", (cursor,))
                for message_id, ordinal in rank_backfill:
                    if message_id not in processed:
                        break
                    rank_cursor = ordinal + 1
                db.execute("UPDATE history_rank_state SET next_ordinal=? WHERE singleton=1", (rank_cursor,))
                report = _status(db)
                db.execute("COMMIT")
            return {**report, "rows": len(processed), "changed": changed, "terms": term_work,
                    "paused_reason": paused_reason,
                    "vm_steps": budget.vm_steps, "source_bytes": budget.source_bytes}
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise


class HistorySearch:
    """Evidence service over an explicit, bounded set of same-realm archives.

    authorized may return permitted IDs, or be a predicate accepting one ID.
    Either signature may additionally accept keyword-only budget; it receives
    the actual operation budget, including its deadline and cancellation. The
    callback is re-evaluated before and after operations. Signature inspection
    never executes it or treats an exception from its body as a fallback.
    Neither source paths nor authority can come from model-generated requests.
    """
    def __init__(self, archives, *, authorized, semantic_candidates=None, archive_permitted=None,
                 project_discovery=None):
        if len(archives) > MAX_CONVERSATIONS:
            raise ValueError("history conversation limit exceeded")
        self.archives = {str(cid): pathlib.Path(path) for cid, path in archives.items()}
        self.authorized = authorized
        self.archive_permitted = archive_permitted
        self.semantic_candidates = semantic_candidates
        self._semantic_archives = frozenset(self.archives)
        self._project_discovery = project_discovery
        signature = inspect.signature(authorized)
        for predicate, accepts_budget in ((False, True), (True, True), (False, False), (True, False)):
            try:
                signature.bind(*((None,) if predicate else ()), **({"budget": None} if accepts_budget else {}))
            except TypeError:
                continue
            self._authority_predicate = predicate
            self._authority_budget = accepts_budget
            break
        else:
            raise ValueError("authorization callback must return IDs or accept one ID, with optional keyword budget")
        self.work = collections.Counter()
        self.diagnostics = {}

    @contextlib.contextmanager
    def _open(self, cid, budget):
        budget.archive_opens += 1
        with _connection(self.archives[cid], budget) as db:
            if self.archive_permitted and db is not None:
                with budget.sql(db):
                    if not self.archive_permitted(cid, db):
                        raise RecallStopped("source-or-scope-changed")
            yield db

    def _allowed(self, budget):
        budget.check()
        kwargs = {"budget": budget} if self._authority_budget else {}
        if self._authority_predicate:
            selected = []
            for cid in self.archives:
                budget.check()
                if self.authorized(cid, **kwargs):
                    selected.append(cid)
            allowed = frozenset(selected)
        else:
            allowed = frozenset(self.authorized(**kwargs))
        budget.check()
        if not allowed.issubset(self.archives):
            raise RecallStopped("invalid-authority")
        return allowed

    def scope_token(self, budget=None):
        budget = budget or RecallBudget()
        allowed = self._allowed(budget)
        token = []
        for cid in sorted(allowed):
            with self._open(cid, budget) as db:
                revision = None
                if db is not None:
                    with budget.sql(db):
                        schema = _schema(db)
                        if schema and schema[0] == SEARCH_SCHEMA:
                            generation = db.execute("SELECT generation FROM history_search_state WHERE singleton=1").fetchone()[0]
                            revision = f"search-v2:{generation}"
                        else:
                            generation = db.execute("SELECT revision FROM state WHERE singleton=1").fetchone()[0]
                            revision = f"archive-v2:{generation}"
                token.append((cid, revision))
        return tuple(token)

    def verify(self, token, budget=None):
        if self.scope_token(budget) != token:
            raise RecallStopped("source-or-scope-changed")

    def refine_project(self, query, token, *, retained, budget):
        """Change the read batch without refreshing generations of previously used sources."""
        if self._project_discovery is None:
            return token
        archives = self._project_discovery(query, self.archives, retained, budget)
        if archives == self.archives:
            return token
        if len(archives) > MAX_CONVERSATIONS or not retained <= archives.keys():
            raise RecallStopped("invalid-authority")
        previous = self.archives
        self.archives = archives
        try:
            updated = self.scope_token(budget)
            revisions = dict(updated)
            if (revisions.keys() != archives.keys() or
                    any(revisions[cid] != revision for cid, revision in token if cid in archives)):
                raise RecallStopped("source-or-scope-changed")
        except BaseException:
            self.archives = previous
            raise
        return updated

    def _check_id(self, cid, budget):
        if cid not in self._allowed(budget):
            raise RecallStopped("scope-denied")

    def _read(self, cid, message_id, budget, *, start=0, end=None, query=None, verifying=False):
        self._check_id(cid, budget)
        span_limit = MAX_SOURCE_SPAN_CHARS if verifying else min(MAX_SOURCE_SPAN_CHARS, max(0, budget.max_span_chars))
        if not isinstance(start, int) or isinstance(start, bool) or start < 0:
            raise ValueError("invalid source span")
        if end is not None and (not isinstance(end, int) or isinstance(end, bool) or end < start or end - start > span_limit):
            raise ValueError("invalid source span")
        passage = None
        with self._open(cid, budget) as db:
            if db is None:
                raise RecallStopped("source-or-scope-changed")
            with budget.sql(db):
                canonical = _canonical(db, message_id)
                if canonical is None or canonical[4] is None:
                    raise RecallStopped("source-version-unavailable")
                row, reason = _payload(db, canonical[4], budget)
                inherited = row.get("evidence_dependencies", []) if row else []
                if row is None and canonical[2] == "assistant" and getattr(self, "turn_permitted", None):
                    # The passage index deliberately omits metadata. Read only
                    # fixed lineage, never expand a large record into the prompt.
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='guarded_turns'").fetchone():
                        meta = db.execute("SELECT dependencies FROM guarded_turns WHERE message_id=? AND digest=?",
                                          (message_id, canonical[3])).fetchone()
                        if meta:
                            budget._consume("source_bytes", len(meta[0].encode()))
                            inherited = json.loads(meta[0])
                if reason:
                    from motoko_core.history_passages import read as read_passage
                    try:
                        passage = read_passage(db, message_id, canonical[3], budget, start=start, end=end, span_limit=span_limit)
                    except RecallStopped as exc:
                        if exc.reason == "history-passages-pending":
                            raise RecallStopped(reason) from None
                        raise
                    row = passage
        if (row.get("conversation_id") != cid or row.get("message_id") != message_id
                or row.get("content_sha256") != canonical[3]
                or row.get("ordinal") != canonical[0] or row.get("window_id") != canonical[1]
                or row.get("role") != canonical[2]):
            raise RecallStopped("history-source-identity-mismatch")
        if inherited and getattr(self, "turn_permitted", None) and not self.turn_permitted(
                cid, {"role": row["role"], "evidence_dependencies": inherited}, budget):
            raise RecallStopped("retained-evidence-withheld")
        text = row["content"]
        if passage is None and query and start == 0 and end is None and len(text) > MAX_SPAN_CHARS:
            # Locate the actual match before selecting a bounded source span.
            # Regex positions index the original Unicode string; casefolded
            # offsets could move after characters such as sharp-s.
            match = re.search(re.escape(query.strip().strip('"')), text, re.IGNORECASE)
            if match is None:
                needles = [word for word in _words(query, 32) if word not in _STOPWORDS]
                for needle in sorted(needles, key=len, reverse=True):
                    match = re.search(r"\b" + re.escape(needle) + r"\b", text, re.IGNORECASE)
                    if match is not None:
                        break
            if match is not None:
                start = max(0, match.start() - 512)
        length = passage["content_length"] if passage else len(text)
        end = passage["end"] if passage else min(len(text), start + span_limit) if end is None else end
        if start > length or end > length:
            raise RecallStopped("source-span-unavailable")
        content = text if passage is not None else text[start:end]
        self.work["source_rows"] += 1
        return {"cid": cid, "conversation_id": cid, "message_id": message_id,
                **({"evidence_dependencies": inherited} if inherited else {}),
                "content_sha256": canonical[3], "ordinal": canonical[0], "window_id": canonical[1],
                "role": canonical[2], "timestamp": _timestamp(row), "recorded_at": row.get("recorded_at", ""),
                "start": start, "end": end, "content_length": length, "content": content,
                "span_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                "has_images": bool(row.get("parts_schema") == "message-parts-v1" and any(
                    p.get("type") == "image" for p in row.get("parts", []) if isinstance(p, dict))),
                "truncated": start > 0 or end < length}

    def read(self, cid, message_id, *, budget=None, start=0, end=None):
        budget = budget or RecallBudget()
        budget.reserve("queries")
        token = self.scope_token(budget)
        row = self._read(cid, message_id, budget, start=start, end=end)
        self.verify(token, budget)
        budget.consume_results((len(row["content"].encode()) + 2) // 3)
        return row

    def verify_sources(self, rows, budget=None):
        """Re-read fixed receipt spans without spending a model retrieval action.

        The receipt bound covers retrieval plus reviewed notes and drafts.
        Repeated spans are read once per verification, but every receipt's
        claims are checked. This cannot discover new messages, widen spans, or
        bypass time/SQL/source-byte limits; scope generations bracket the cache.
        """
        budget = budget or RecallBudget()
        budget.check()
        if not isinstance(rows, (list, tuple)):
            raise RecallStopped("invalid-source-receipt-list")
        if len(rows) > MAX_HISTORY_RECEIPTS:
            raise RecallStopped("source-receipts-exhausted")
        token = self.scope_token(budget)
        result, verified = [], {}
        for receipt in rows:
            budget.check()
            if not isinstance(receipt, dict) or not all(key in receipt for key in ("message_id", "content_sha256", "start", "end")):
                raise RecallStopped("invalid-source-receipt")
            if type(receipt["start"]) is not int or type(receipt["end"]) is not int:
                raise RecallStopped("invalid-source-receipt")
            cid = receipt.get("conversation_id", receipt.get("cid"))
            if not isinstance(cid, str) or not isinstance(receipt["message_id"], str):
                raise RecallStopped("invalid-source-receipt")
            key = (cid, receipt["message_id"], receipt["start"], receipt["end"])
            if key not in verified:
                verified[key] = self._read(cid, receipt["message_id"], budget,
                    start=receipt["start"], end=receipt["end"], verifying=True)
            row = verified[key]
            for key in ("content_sha256", "ordinal", "window_id", "role", "span_sha256"):
                if key in receipt and receipt[key] != row[key]:
                    raise RecallStopped("source-or-scope-changed")
            if "content" in receipt and receipt["content"] != row["content"]:
                raise RecallStopped("source-or-scope-changed")
            result.append(dict(row))
        self.verify(token, budget)
        return result

    def _neighbors(self, cid, ordinal, radius, budget):
        with self._open(cid, budget) as db:
            if db is None:
                raise RecallStopped("source-or-scope-changed")
            with budget.sql(db):
                ids = db.execute("SELECT message_id FROM messages WHERE ordinal>=? AND ordinal<=? ORDER BY ordinal LIMIT ?",
                                 (max(0, ordinal - radius), ordinal + radius, 2 * radius + 1)).fetchall()
        result = []
        for (message_id,) in ids:
            try:
                result.append(self._read(cid, message_id, budget))
            except RecallStopped as exc:
                if exc.reason not in {"source-record-exceeds-budget", "chunked-source-not-indexed", "source-version-unavailable",
                                      "retained-evidence-withheld"}:
                    raise
                self.diagnostics.setdefault("withheld_reasons", []).append(exc.reason)
        return result

    def expand(self, cid, message_id, *, budget=None, radius=1):
        if not isinstance(radius, int) or not 0 <= radius <= 2:
            raise ValueError("invalid history neighbor radius")
        budget = budget or RecallBudget()
        budget.reserve("queries")
        token = self.scope_token(budget)
        row = self._read(cid, message_id, budget)
        rows = self._neighbors(cid, row["ordinal"], radius, budget)
        self.verify(token, budget)
        budget.consume_results(sum((len(item["content"].encode()) + 2) // 3 for item in rows), len(rows))
        return {"conversation_id": cid, "rows": rows, "score": 1.0}

    def search(self, query, *, current_id, scope="current_conversation", budget=None,
               limit=5, radius=1, posting_limit=MAX_POSTINGS, after_ordinal=None,
               before_ordinal=None, after_time=None, before_time=None, window_id=None):
        """Return authoritative spans around bounded lexical or timeline matches.

        after/before ordinal and timestamp bounds are inclusive. Unknown source
        timestamps never satisfy a time filter. Empty queries select a bounded
        latest timeline; window/ordinal filters apply without requiring keywords.
        """
        if (scope not in {"current_conversation", "all_conversations"} or not 1 <= limit <= 8
                or not 0 <= radius <= 2 or not 1 <= posting_limit <= MAX_POSTINGS
                or not isinstance(query, str) or len(query) > 512):
            raise ValueError("invalid history search request")
        for value in (after_ordinal, before_ordinal):
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
                raise ValueError("invalid ordinal filter")
        for value in (after_time, before_time):
            if value is not None and not _time_key(value):
                raise ValueError("invalid history time filter")
        budget = budget or RecallBudget()
        budget.reserve("queries")
        token = self.scope_token(budget)
        selected = [cid for cid, revision in token if revision is not None and (scope == "all_conversations" or cid == current_id)]
        if not selected:
            raise RecallStopped("scope-denied")
        self.diagnostics = {"indexes": {}, "posting_truncated": False, "withheld_reasons": []}
        words = [word for word in _words(query, 32) if word not in _STOPWORDS][:12]
        if query.strip() and not words:
            words = list(_words(query, 12))
        scored = collections.Counter()
        passage_starts = {}
        filters, parameters = [], []
        for name, value, op in (("ordinal", after_ordinal, ">="), ("ordinal", before_ordinal, "<="),
                                ("timestamp", _time_key(after_time) if after_time is not None else None, ">="),
                                ("timestamp", _time_key(before_time) if before_time is not None else None, "<="),
                                ("window_id", window_id, "=")):
            if value is not None:
                filters.append(f"{name}{op}?")
                parameters.append(value)
        if after_time is not None or before_time is not None:
            filters.append("timestamp!=''")
        suffix = (" AND " + " AND ".join(filters)) if filters else ""
        for cid in selected:
            with self._open(cid, budget) as db:
                if db is None:
                    raise RecallStopped("source-or-scope-changed")
                with budget.sql(db):
                    progress = _status(db)
                    self.diagnostics["indexes"][cid] = progress
                    if _schema(db) is None:
                        continue
                    if words:
                        weights, candidates = {}, set()
                        relevance_ready = progress["complete"] and not filters
                        self.diagnostics.setdefault("candidate_selection", {})[cid] = (
                            "relevance-and-recency" if relevance_ready else "filtered-or-backfill-recency")
                        for word in words:
                            count = db.execute("SELECT documents FROM history_search_lexicon WHERE term=?", (word,)).fetchone()
                            if not count:
                                continue
                            if relevance_ready:
                                postings, truncated, inspected = history_ranking.candidates(db, word, posting_limit)
                            else:
                                postings = db.execute("SELECT ordinal,message_id FROM history_search_terms WHERE term=?" + suffix + " ORDER BY ordinal DESC LIMIT ?",
                                                      [word, *parameters, posting_limit + 1]).fetchall()
                                truncated, inspected = len(postings) > posting_limit, len(postings)
                                postings = postings[:posting_limit]
                            self.diagnostics["posting_truncated"] |= truncated
                            self.work["posting_rows"] += len(postings)
                            self.work["posting_metadata_rows"] += inspected
                            weights[word] = math.log(1 + (max(progress["indexed"], count[0]) - count[0] + 0.5) / (count[0] + 0.5))
                            candidates.update(postings)
                        # Candidate admission is bounded; score every query term on
                        # each admitted row, including common terms that did not
                        # select it. The owner index bounds each seek to <=12 rows.
                        placeholders = ",".join("?" for _ in weights)
                        for ordinal, message_id in sorted(candidates):
                            current = db.execute("SELECT r.word_count FROM history_search_rows r JOIN current_versions c "
                                "ON c.message_id=r.message_id AND c.content_sha256=r.content_sha256 "
                                "WHERE r.message_id=? AND r.status='indexed'", (message_id,)).fetchone()
                            if current:
                                terms = db.execute("SELECT term,frequency FROM history_search_terms WHERE message_id=? "
                                                   f"AND term IN ({placeholders})", [message_id, *weights]).fetchall()
                                self.work["scoring_term_rows"] += len(terms)
                                score = sum(weights[word] * history_ranking.impact(frequency, current[0])
                                            for word, frequency in terms)
                                if score:
                                    scored[(cid, ordinal, message_id)] = score
                    else:
                        latest = db.execute("SELECT ordinal,message_id,status FROM history_search_rows WHERE 1=1" + suffix + " ORDER BY ordinal DESC LIMIT ?",
                                            [*parameters, posting_limit + 1]).fetchall()
                        self.diagnostics["posting_truncated"] |= len(latest) > posting_limit
                        for ordinal, message_id, row_status in latest[:posting_limit]:
                            current = db.execute("SELECT 1 FROM history_search_rows r JOIN current_versions c "
                                "ON c.message_id=r.message_id AND c.content_sha256=r.content_sha256 WHERE r.message_id=?", (message_id,)).fetchone()
                            readable = row_status == "indexed"
                            if not readable and db.execute("SELECT 1 FROM sqlite_master WHERE name='history_passage_sources'").fetchone():
                                readable = bool(db.execute("SELECT 1 FROM history_passage_sources p JOIN current_versions c USING(message_id) "
                                    "WHERE p.message_id=? AND p.content_sha256=c.content_sha256 AND p.ready=1 AND p.schema=1",
                                    (message_id,)).fetchone())
                            if current and readable:
                                scored[(cid, ordinal, message_id)] = 1.0
                    if words:
                        from motoko_core.history_passages import candidates as passage_candidates
                        extra, truncated = passage_candidates(db, words, budget, filters=filters,
                                                              parameters=parameters, limit=posting_limit)
                        self.diagnostics["posting_truncated"] |= truncated
                        for item in extra:
                            key = (cid, item["ordinal"], item["message_id"])
                            if item["score"] > scored.get(key, 0):
                                scored[key] = item["score"]
                                passage_starts[key] = item["start"]
        # Late project discovery is lexical and cannot activate an embedding call.
        semantic_selected = [cid for cid in selected if cid in self._semantic_archives]
        if query.strip() and self.semantic_candidates is not None and semantic_selected:
            self.diagnostics["semantic"] = {}
            lexical = sorted(scored, key=lambda key: (-scored[key], -key[1], key[0]))
            # Equal-weight reciprocal-rank fusion keeps both candidate sources.
            # Exact phrases still receive the protected source-wording bonus.
            fused = {key: 60 / (60 + rank) for rank, key in enumerate(lexical, 1)}
            for cid in semantic_selected:
                try:
                    report = self.semantic_candidates(self.archives[cid], query, budget,
                                                      filters=filters, parameters=parameters)
                except RecallStopped as exc:
                    if exc.reason not in {"history-vector-schema-unsupported", "embedding-route-changed", "embedding-binding-changed"}:
                        raise
                    report = {"rows": [], "incomplete": True, "reason": exc.reason}
                self.diagnostics["semantic"][cid] = {key: value for key, value in report.items() if key != "rows"}
                for rank, item in enumerate(report["rows"][:16], 1):
                    if item["score"] <= 0:
                        continue
                    try:
                        row = self._read(cid, item["message_id"], budget, start=item["start"], end=item["end"])
                    except RecallStopped as exc:
                        if exc.reason != "retained-evidence-withheld":
                            raise
                        self.diagnostics["withheld_reasons"].append(exc.reason)
                        continue
                    if (row["content_sha256"] != item["content_sha256"]
                            or row["span_sha256"] != item["span_sha256"]):
                        self.diagnostics["withheld_reasons"].append("history-vector-source-mismatch")
                        continue
                    key = (cid, item["ordinal"], item["message_id"])
                    if key not in scored:
                        passage_starts[key] = max(0, item["start"] - 256)
                    fused[key] = fused.get(key, 0) + 60 / (60 + rank)
            scored = fused
        # The bounded shortlist can be reranked using actual source wording.
        # Query terms do not make summary text or repetition authoritative.
        shortlist = sorted(scored.items(), key=lambda item: (-item[1], -item[0][1], item[0][0]))[:32]
        ranked = []
        phrase = query.strip().strip('"').casefold()
        for (cid, ordinal, message_id), score in shortlist:
            try:
                row = self._read(cid, message_id, budget, query=query,
                                 start=passage_starts.get((cid, ordinal, message_id), 0))
            except RecallStopped as exc:
                if exc.reason != "retained-evidence-withheld":
                    raise
                self.diagnostics.setdefault("withheld_reasons", []).append(exc.reason)
                continue
            if phrase and phrase in row["content"].casefold():
                score += 4.0
            ranked.append((score, cid, ordinal, row))
        hits, covered = [], set()
        for score, cid, ordinal, row in sorted(ranked, key=lambda item: (-item[0], -item[2], item[1])):
            if (cid, ordinal) in covered:
                continue
            rows = [row] if radius == 0 else self._neighbors(cid, ordinal, radius, budget)
            rows = [row if item["message_id"] == row["message_id"] else item for item in rows]
            covered.update((cid, item["ordinal"]) for item in rows)
            if rows:
                hits.append({"conversation_id": cid, "rows": rows, "score": round(score, 6), "center_ordinal": ordinal})
            if len(hits) >= limit:
                break
        self.verify(token, budget)
        budget.consume_results(sum((len(row["content"].encode()) + 2) // 3 for hit in hits for row in hit["rows"]),
                               sum(len(hit["rows"]) for hit in hits))
        return hits
