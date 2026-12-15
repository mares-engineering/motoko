"""Evaluation-only repair of the preserved adaptive episodic recall candidate.

Nothing imports this module from chat. Its index and cache are ephemeral, built
from explicitly supplied durable archives in bounded steps, and discarded after
evaluation. The original candidate's structured two-round planner interface is
retained; its full-history scans, permissive plan repair and unchecked cache are
not. Passing deterministic controls does not authorize a production rollout.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import hashlib
import json
import pathlib
import re
import sqlite3
import time
from dataclasses import dataclass, field

from motoko_core.episodic_history import history_read_connection
from motoko_core.state import FileLockBusy


PLAN_SCHEMA = "adaptive-recall-plan-v1"
MAX_SOURCE_BYTES = 32768
MAX_TERMS_PER_ROW = 1024
MAX_CONVERSATIONS = 16


class RecallStopped(RuntimeError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


@dataclass
class Budget:
    max_calls: int = 2
    max_queries: int = 6
    max_vm_steps: int = 200000
    max_seconds: float = 5.0
    cancel_event: object = None
    calls: int = 0
    queries: int = 0
    vm_steps: int = 0
    started: float = field(default_factory=time.monotonic)

    def check(self):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise RecallStopped("cancelled")
        if time.monotonic() - self.started >= self.max_seconds:
            raise RecallStopped("deadline-exhausted")
        if self.vm_steps > self.max_vm_steps:
            raise RecallStopped("query-work-exhausted")

    def reserve(self, kind):
        self.check()
        maximum = self.max_calls if kind == "calls" else self.max_queries
        if getattr(self, kind) >= maximum:
            raise RecallStopped(kind + "-exhausted")
        setattr(self, kind, getattr(self, kind) + 1)

    @contextlib.contextmanager
    def sql(self, db):
        self.check()
        stopped = []
        def reserve_quantum():
            self.check()
            if self.vm_steps + 100 > self.max_vm_steps:
                raise RecallStopped("query-work-exhausted")
            self.vm_steps += 100
        # Charge the initial partial quantum as well. Resetting a progress
        # handler per query must not make many short statements count as zero.
        reserve_quantum()
        def progress():
            try:
                reserve_quantum()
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


def terms(text, *, limit=12):
    return list(dict.fromkeys(re.findall(r"\w+", str(text).casefold())))[:limit]


def normalize_plan(value):
    if isinstance(value, str):
        if len(value) > 8192:
            raise RecallStopped("invalid-plan")
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            raise RecallStopped("invalid-plan") from None
    if not isinstance(value, dict) or set(value) != {"status", "queries"}:
        raise RecallStopped("invalid-plan")
    if not isinstance(value["status"], str) or value["status"] not in {"sufficient", "need_more_context"}:
        raise RecallStopped("invalid-plan")
    queries = value["queries"]
    if not isinstance(queries, list) or len(queries) > 3:
        raise RecallStopped("invalid-plan")
    if (value["status"] == "sufficient") != (not queries):
        raise RecallStopped("invalid-plan")
    seen = set()
    for item in queries:
        if not isinstance(item, dict) or set(item) != {"query", "scope", "purpose"}:
            raise RecallStopped("invalid-plan")
        if not isinstance(item["scope"], str) or item["scope"] not in {"current_conversation", "all_conversations"}:
            raise RecallStopped("invalid-plan")
        if not isinstance(item["query"], str) or not 1 <= len(item["query"].strip()) <= 360:
            raise RecallStopped("invalid-plan")
        if not isinstance(item["purpose"], str) or len(item["purpose"]) > 240:
            raise RecallStopped("invalid-plan")
        key = (item["scope"], item["query"].strip().casefold())
        if key in seen:
            raise RecallStopped("invalid-plan")
        seen.add(key)
    return copy.deepcopy(value)


def plan_schema():
    return {"type": "object", "additionalProperties": False,
            "properties": {"status": {"type": "string", "enum": ["sufficient", "need_more_context"]},
                           "queries": {"type": "array", "maxItems": 3,
                                       "items": {"type": "object", "additionalProperties": False,
                                                 "properties": {"query": {"type": "string", "maxLength": 360},
                                                                "scope": {"type": "string", "enum": ["current_conversation", "all_conversations"]},
                                                                "purpose": {"type": "string", "maxLength": 240}},
                                                 "required": ["query", "scope", "purpose"]}}},
            "required": ["status", "queries"]}


def planner_messages(user_query, seed_context, prior_evidence, prior_queries, round_number):
    return [
        {"role": "system", "content": "You are Motoko's bounded episodic-recall planner, not the final answerer. Return only status sufficient or need_more_context and up to three standalone query/scope/purpose records. Raw turns are evidence; summaries are fallible continuity hints. Do not provide hidden reasoning."},
        {"role": "user", "content": json.dumps({"question": user_query, "continuity_hint": seed_context,
                                                 "raw_evidence": prior_evidence, "prior_queries": prior_queries,
                                                 "round": round_number}, ensure_ascii=False)},
    ]


class ArchiveIndex:
    """An evaluation-scoped inverted index, never a replacement source archive.

    Each build step visits at most page_size ordinal-index entries. Each search
    reads at most term_limit * posting_limit * authorized conversations postings
    before scoring, then fetches bounded adjacent turns from authoritative rows.
    SQLite work budgets also bound cases where a query plan changes unexpectedly.
    """

    def __init__(self, archives: dict[str, pathlib.Path], *, authorized, directory: pathlib.Path):
        if len(archives) > MAX_CONVERSATIONS:
            raise ValueError("evaluation archive set exceeds conversation budget")
        self.archives = {key: pathlib.Path(path) for key, path in archives.items()}
        self.authorized = authorized
        self.db = sqlite3.connect(str(directory / "recall-evaluation.sqlite"))
        self.db.executescript("""
            CREATE TABLE progress (conversation TEXT PRIMARY KEY, revision INTEGER, after_ordinal INTEGER, complete INTEGER);
            CREATE TABLE postings (conversation TEXT, revision INTEGER, term TEXT, ordinal INTEGER,
                                   PRIMARY KEY(conversation,revision,term,ordinal)) WITHOUT ROWID;
        """)
        self.cache = {}
        self.last_scope_token = None
        self.work = collections.Counter()

    def close(self):
        self.cache.clear()
        self.db.close()

    @contextlib.contextmanager
    def _source(self, cid, budget):
        while True:
            budget.check()
            try:
                with history_read_connection(self.archives[cid], blocking=False) as source:
                    yield source
                return
            except FileLockBusy:
                # The archive writer may be busy. Never wait on an unbounded
                # flock ahead of the cancellation/deadline checks.
                time.sleep(0.001)

    def scope_token(self, budget=None):
        budget = budget or Budget()
        allowed = frozenset(self.authorized())
        if not allowed.issubset(self.archives):
            raise RecallStopped("invalid-authority")
        current = []
        for cid in sorted(allowed):
            with self._source(cid, budget) as source:
                if source is not None:
                    with budget.sql(source):
                        row = source.execute("SELECT revision FROM state WHERE singleton=1").fetchone()
                    if row:
                        current.append((cid, row[0]))
        token = tuple(current)
        if self.last_scope_token != token:
            self.cache.clear()
            self.last_scope_token = token
        return token

    def verify(self, token, budget=None):
        if self.scope_token(budget) != token:
            raise RecallStopped("source-or-scope-changed")

    def _page(self, cid, *, after, through=None, limit, budget):
        with self._source(cid, budget) as source:
            if source is None:
                raise RecallStopped("source-or-scope-changed")
            with budget.sql(source):
                # LIMIT is inside the messages ordinal query, before joins.
                # Missing current mappings cannot hide unbounded scan work.
                rows = source.execute(
                    "SELECT m.ordinal,v.rowid FROM "
                    "(SELECT message_id,ordinal FROM messages WHERE ordinal>? AND ordinal<=? ORDER BY ordinal LIMIT ?) m "
                    "LEFT JOIN current_versions c ON c.message_id=m.message_id "
                    "LEFT JOIN versions v ON v.message_id=c.message_id AND v.content_sha256=c.content_sha256 ORDER BY m.ordinal",
                    (after, through if through is not None else 9223372036854775807, limit),
                ).fetchall()
                self.work["archive_rows"] += len(rows)
                parsed = []
                for ordinal, rowid in rows:
                    budget.check()
                    if rowid is None:
                        raise RecallStopped("source-version-unavailable")
                    # Inspect SQLite's stored payload length before fetching
                    # any JSON. substr(record) would still materialize an
                    # arbitrarily large SQL value inside SQLite.
                    with source.blobopen("versions", "record", rowid, readonly=True) as payload:
                        if len(payload) > MAX_SOURCE_BYTES:
                            raise RecallStopped("source-record-exceeds-budget")
                        encoded = payload.read(MAX_SOURCE_BYTES + 1)
                    row = json.loads(encoded)
                    if row.get("_history_content_chunks"):
                        raise RecallStopped("source-record-exceeds-budget")
                    parsed.append(row)
        return parsed

    def build_step(self, cid, *, page_size=128, budget=None):
        if not 1 <= page_size <= 256:
            raise ValueError("invalid index page size")
        budget = budget or Budget(max_vm_steps=500000)
        token = self.scope_token(budget)
        versions = dict(token)
        if cid not in versions:
            raise RecallStopped("scope-denied")
        revision = versions[cid]
        state = self.db.execute("SELECT revision,after_ordinal,complete FROM progress WHERE conversation=?", (cid,)).fetchone()
        after = state[1] if state and state[0] == revision else -1
        if state and state[0] == revision and state[2]:
            return {"rows": 0, "complete": True, "vm_steps": budget.vm_steps}
        rows = self._page(cid, after=after, limit=page_size, budget=budget)
        with budget.sql(self.db):
            for row in rows:
                budget.check()
                words = terms(row["content"], limit=MAX_TERMS_PER_ROW + 1)
                if len(words) > MAX_TERMS_PER_ROW:
                    raise RecallStopped("source-terms-exceed-budget")
                self.db.executemany("INSERT OR IGNORE INTO postings VALUES (?,?,?,?)",
                                    ((cid, revision, word, row["ordinal"]) for word in words))
            self.verify(token, budget)
            complete = len(rows) < page_size
            self.db.execute("INSERT OR REPLACE INTO progress VALUES (?,?,?,?)",
                            (cid, revision, rows[-1]["ordinal"] if rows else after, int(complete)))
            self.db.commit()
        return {"rows": len(rows), "complete": complete, "vm_steps": budget.vm_steps}

    def search(self, query, *, current_id, scope, budget, limit=3, radius=1, posting_limit=32):
        if not 1 <= limit <= 5 or not 0 <= radius <= 2 or not 1 <= posting_limit <= 128:
            raise ValueError("invalid candidate search limits")
        budget.reserve("queries")
        token = self.scope_token(budget)
        selected = tuple(item for item in token if scope == "all_conversations" or item[0] == current_id)
        if not selected:
            raise RecallStopped("scope-denied")
        key = (selected, query, limit, radius, posting_limit)
        if key in self.cache:
            self.verify(token, budget)
            self.work["cache_hits"] += 1
            return copy.deepcopy(self.cache[key])
        scored = collections.Counter()
        for cid, revision in selected:
            state = self.db.execute("SELECT revision,complete FROM progress WHERE conversation=?", (cid,)).fetchone()
            if state != (revision, 1):
                raise RecallStopped("index-needs-bounded-rebuild")
            for word in terms(query):
                with budget.sql(self.db):
                    postings = self.db.execute(
                        "SELECT ordinal FROM postings WHERE conversation=? AND revision=? AND term=? ORDER BY ordinal DESC LIMIT ?",
                        (cid, revision, word, posting_limit),
                    ).fetchall()
                self.work["posting_rows"] += len(postings)
                for (ordinal,) in postings:
                    scored[(cid, ordinal)] += 1
        hits, covered = [], set()
        for (cid, ordinal), score in sorted(scored.items(), key=lambda item: (-item[1], item[0])):
            if (cid, ordinal) in covered:
                continue
            rows = self._page(cid, after=max(-1, ordinal - radius - 1), through=ordinal + radius,
                              limit=radius * 2 + 1, budget=budget)
            covered.update((cid, row["ordinal"]) for row in rows)
            hits.append({"conversation_id": cid, "rows": rows, "score": score})
            if len(hits) >= limit:
                break
        self.verify(token, budget)
        self.cache[key] = copy.deepcopy(hits)
        return hits


def pack_hits(hits, *, max_chars=12000):
    parts, sources, seen = [], [], set()
    used = 0
    for hit in hits:
        for row in hit["rows"]:
            key = (hit["conversation_id"], row["message_id"], row["content_sha256"])
            if key in seen:
                continue
            seen.add(key)
            text = f"[raw conversation={key[0]} ordinal={row['ordinal']} role={row['role']}]\n{row['content']}"
            size = len(text) + (2 if parts else 0)
            if used + size > max_chars:
                continue  # No source receipt for evidence omitted from packing.
            parts.append(text)
            used += size
            sources.append({"kind": "conversation-history", "conversation_id": key[0],
                            "message_id": key[1], "content_sha256": key[2], "ordinal": row["ordinal"],
                            "window_id": row["window_id"], "role": row["role"]})
    return "\n\n".join(parts), sources


def run_candidate(index, *, current_id, user_query, seed_context="", planner=None,
                  preview=False, budget=None, max_rounds=2, max_chars=12000):
    if not 0 <= max_rounds <= 2 or not 0 <= max_chars <= 24000:
        raise ValueError("invalid candidate bounds")
    budget = budget or Budget()
    started = time.monotonic()
    plans, hits, queries = [], [], []
    status = "preview" if preview else "retrieved"
    text, sources = "", []
    initial_work = index.work.copy()
    token = ()
    try:
        budget.check()
        token = index.scope_token(budget)
        if current_id not in dict(token):
            raise RecallStopped("scope-denied")
        if planner is None or preview:
            hits = index.search(user_query, current_id=current_id, scope="current_conversation", budget=budget)
        else:
            for round_number in range(1, max_rounds + 1):
                budget.reserve("calls")
                evidence, _ = pack_hits(hits, max_chars=max_chars)
                raw = planner(planner_messages(user_query[:2000], seed_context[:4000], evidence, queries, round_number),
                              plan_schema(), round_number, budget)
                budget.check()
                index.verify(token, budget)
                plan = normalize_plan(raw)
                plans.append(plan)
                if plan["status"] == "sufficient":
                    status = "planner-sufficient"
                    break
                for item in plan["queries"]:
                    hits.extend(index.search(item["query"], current_id=current_id, scope=item["scope"], budget=budget))
                    queries.append(item["query"])
        budget.check()
        index.verify(token, budget)
        text, sources = pack_hits(hits, max_chars=max_chars)
        index.verify(token, budget)
        if not text and status == "retrieved":
            status = "no-evidence"
    except RecallStopped as exc:
        status = exc.reason
        text, sources = "", []
    return {"text": text, "sources": sources, "plans": plans, "source_token": token,
            "diagnostics": {"status": status, "planner_mode": "disabled" if planner is None or preview else "candidate",
                            "preview": preview, "calls": budget.calls, "queries": budget.queries,
                            "rounds": len(plans), "round_limit_reached": bool(planner and len(plans) == max_rounds),
                            "vm_steps": budget.vm_steps, "elapsed_ms": round((time.monotonic() - started) * 1000, 3),
                            "sql_work_method": "charged-100-instruction-quanta",
                            "work": dict(index.work - initial_work),
                            "query_hashes": [hashlib.sha256(query.encode()).hexdigest() for query in queries]}}
