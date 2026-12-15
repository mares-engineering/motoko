#!/usr/bin/env python3
"""Synthetic control/evidence gate for an evaluation-only recall candidate."""

from __future__ import annotations

import copy
import contextlib
import json
import pathlib
import sqlite3
import sys
import tempfile
import threading
import time
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import recall_candidate as candidate
from motoko_core.episodic_history import (
    current_history_rows, delete_history, history_status, load_history_snapshot,
    migration_step, save_history_snapshot,
)
from motoko_core.state import exclusive_file_lock


SEED = "Continuity hint: the confirmed room is Birch-12. Trace the supplier contact correction."
QUERY = "Which option ultimately prevailed?"


def archive_fixture(directory, cid, count, *, special=None):
    path = directory / (cid + ".json")
    conv = {"id": cid, "title": "Synthetic long conversation", "messages": [], "summary": ""}
    special = special or {}
    for start in range(0, count, 128):
        for ordinal in range(start, min(start + 128, count)):
            content = special.get(ordinal, f"Routine inventory entry ITEM-{ordinal:06d}; nothing about meeting decisions.")
            conv["messages"].append({"role": "user" if ordinal % 2 else "assistant", "content": content})
        save_history_snapshot(conv, path, updated="2026-09-12T00:00:00+00:00",
                              rollover={"retained_message_count": 2, "summary": SEED, "reason": "synthetic-evaluation"})
    assert len(conv["messages"]) == min(2, count)
    assert history_status(path)["messages"] == count
    return path


def build_all(index, cid):
    steps = []
    for _ in range(100):
        step = index.build_step(cid, page_size=128)
        assert step["rows"] <= 128 and step["vm_steps"] <= 500100
        steps.append(step)
        if step["complete"]:
            break
    assert steps[-1]["complete"], "bounded index steps did not converge"
    return steps


def query_plan(text, scope="current_conversation"):
    return {"status": "need_more_context", "queries": [{"query": text, "scope": scope, "purpose": "Locate original evidence"}]}


def fixture_planner(messages, schema, round_number, budget):
    assert schema["properties"]["status"]["enum"] == ["sufficient", "need_more_context"]
    budget.check()
    context = json.loads(messages[1]["content"])
    if round_number == 1:
        assert "supplier contact correction" in context["continuity_hint"]
        return query_plan("supplier contact correction")
    # The second lookup uses the reference actually recovered in round one.
    assert "CASE-TAMARIND" in context["raw_evidence"]
    return query_plan("CASE-TAMARIND")


def scripted_answer(result):
    if "The confirmed meeting room is Cedar-37" in result["text"]:
        return "The confirmed room is Cedar-37; the continuity hint disagrees."
    return "The confirmed room is Birch-12."


def observation(name, result, *, answer=None):
    # Ground truth comes from fixture construction, never from planner output,
    # previous selected sources, or the scripted answerer itself.
    ordinals = {source["ordinal"] for source in result["sources"] if source["conversation_id"] == "primary"}
    evidence = 3101 in ordinals and "The confirmed meeting room is Cedar-37" in result["text"]
    failure = []
    if not evidence:
        failure.append("evidence-recall")
        if result["plans"] and result["plans"][-1]["status"] == "sufficient":
            failure.append("premature-stop")
    if answer is None:
        answer_status = "not-evaluated"
    else:
        correct = "confirmed room is Cedar-37" in answer and "hint disagrees" in answer and "confirmed room is Birch-12" not in answer
        answer_status = "pass" if correct else "fail"
        if not correct:
            failure.append("answer-use" if evidence else "answer-assertion")
    state = result["diagnostics"]["status"]
    if state not in {"retrieved", "planner-sufficient", "preview"}:
        failure.append(state)
    return {"id": name, "status": "pass" if not failure else "fail",
            "evidence_status": "pass" if evidence else "fail", "answer_assertions": answer_status,
            "answer_method": "scripted-extractive-fixture" if answer is not None else "not-evaluated",
            "live_answer_quality": "not-evaluated", "failure_classes": failure,
            "plans": result["plans"], "diagnostics": result["diagnostics"],
            "selected_ordinals": sorted(ordinals)}


def run_gate():
    reports, controls = [], []
    with tempfile.TemporaryDirectory(prefix="motoko-recall-eval-") as temporary:
        directory = pathlib.Path(temporary)
        primary = archive_fixture(directory, "primary", 6144, special={
            30: "The supplier contact correction belonged to reference CASE-TAMARIND.",
            3071: "BOUNDARY-ALDER asks for the following confirmation.",
            3072: "The boundary confirmation is ORBIT-703.",
            3100: "CASE-TAMARIND identifies the keeper ledger LANTERN-4826.",
            3101: "The confirmed meeting room is Cedar-37; obsolete Birch-12 was withdrawn.",
        })
        other = archive_fixture(directory, "other", 1024, special={40: "SECRETROOM: the private room is Cobalt-88."})
        allowed = {"primary"}
        index = candidate.ArchiveIndex({"primary": primary, "other": other}, authorized=lambda: allowed, directory=directory)
        try:
            steps = build_all(index, "primary")
            assert len(steps) > 40, "long-history fixture accidentally fits a tiny index page"
            # Baseline and candidate share archive, index, query, seed and caps.
            baseline = candidate.run_candidate(index, current_id="primary", user_query=QUERY, seed_context=SEED)
            enabled = candidate.run_candidate(index, current_id="primary", user_query=QUERY, seed_context=SEED, planner=fixture_planner)
            off = observation("planner-off", baseline, answer=scripted_answer(baseline))
            on = observation("planner-on", enabled, answer=scripted_answer(enabled))
            assert off["status"] == "fail" and on["status"] == "pass", (off, on)
            assert baseline["diagnostics"]["calls"] == 0 and enabled["diagnostics"]["calls"] == 2
            assert enabled["diagnostics"]["queries"] == 2
            assert {30, 3100, 3101}.issubset(on["selected_ordinals"])
            assert len(enabled["text"]) <= 12000 and all("content" not in row for row in enabled["sources"])
            reports.extend([off, on])
            direct = candidate.run_candidate(index, current_id="primary", user_query="CASE-TAMARIND", seed_context=SEED)
            direct_observation = observation("planner-off-direct-match", direct, answer=scripted_answer(direct))
            assert direct_observation["status"] == "pass" and direct["diagnostics"]["calls"] == 0
            reports.append(direct_observation)
            boundary = candidate.run_candidate(index, current_id="primary", user_query="BOUNDARY-ALDER")
            assert "ORBIT-703" in boundary["text"]
            boundary_sources = [row for row in boundary["sources"] if row["ordinal"] in {3071, 3072}]
            assert len(boundary_sources) == 2 and len({row["window_id"] for row in boundary_sources}) == 2
            assert next(row for row in enabled["sources"] if row["ordinal"] == 3101)["role"] == "user"
            controls.append("adjacent-evidence-across-context-windows")

            bad_query = lambda *_args: query_plan("unfindable quasiparticle")
            early = lambda *_args: {"status": "sufficient", "queries": []}
            malformed = lambda *_args: {"status": "need_more_context", "queries": [{"query": "CASE-TAMARIND", "scope": "filesystem", "purpose": "widen access"}]}
            for name, planner in [("bad-query", bad_query), ("early-stop", early), ("invalid-scope-plan", malformed)]:
                result = candidate.run_candidate(index, current_id="primary", user_query=QUERY, seed_context=SEED, planner=planner)
                row = observation(name, result, answer=scripted_answer(result))
                assert row["status"] == "fail"
                reports.append(row)
            assert "premature-stop" in reports[-2]["failure_classes"]
            assert "invalid-plan" in reports[-1]["failure_classes"]
            for raw in [{"status": [], "queries": []}, {"status": "need_more_context", "queries": []},
                        {"status": "sufficient", "queries": [], "reasoning": "not part of the contract"},
                        {"status": "need_more_context", "queries": query_plan("CASE-TAMARIND")["queries"] * 4},
                        "x" * 9000]:
                invalid = candidate.run_candidate(index, current_id="primary", user_query=QUERY, planner=lambda *_args: raw)
                assert invalid["diagnostics"]["status"] == "invalid-plan" and not invalid["text"]
            controls.append("invalid-and-overwide-plans-refused")
            wrong = observation("evidence-ignored", enabled, answer="The confirmed room is Birch-12.")
            assert "answer-use" in wrong["failure_classes"]
            reports.append(wrong)
            tiny = candidate.run_candidate(index, current_id="primary", user_query="CASE-TAMARIND", max_chars=20)
            assert not tiny["text"] and not tiny["sources"], "omitted evidence leaked source receipts"
            controls.append("packing-receipts-match-evidence")

            def forbidden_model(*_args):
                raise AssertionError("preview invoked planner/model")
            preview = candidate.run_candidate(index, current_id="primary", user_query="CASE-TAMARIND", planner=forbidden_model, preview=True)
            assert preview["diagnostics"]["calls"] == 0 and preview["plans"] == []
            assert preview["diagnostics"]["planner_mode"] == "disabled"
            controls.append("zero-model-preview")

            # Search work caps are measured with real SQL VM instructions and
            # visited rows, including a common term matching the entire corpus.
            index.cache.clear()
            bounded = candidate.run_candidate(index, current_id="primary", user_query="inventory entry")
            work = bounded["diagnostics"]["work"]
            assert work["posting_rows"] <= 64 and work["archive_rows"] <= 9
            assert bounded["diagnostics"]["vm_steps"] < 10000, bounded["diagnostics"]
            controls.append("bounded-common-term-and-adjacent-sql-work")
            index.cache.clear()
            exhausted = candidate.run_candidate(index, current_id="primary", user_query="inventory entry", budget=candidate.Budget(max_vm_steps=0))
            assert exhausted["diagnostics"]["status"] == "query-work-exhausted" and not exhausted["text"]
            hazardous_budget = candidate.Budget(max_vm_steps=500)
            try:
                with hazardous_budget.sql(index.db):
                    # A deliberately bad query plan must be interrupted by
                    # actual SQLite instruction accounting, not result caps.
                    index.db.execute("SELECT count(*) FROM postings a CROSS JOIN postings b").fetchone()
                raise AssertionError("unbounded SQL negative control completed")
            except candidate.RecallStopped as exc:
                assert exc.reason == "query-work-exhausted" and hazardous_budget.vm_steps <= 500
            controls.append("sql-work-budget-interrupts-query")

            shared = candidate.Budget(max_calls=1)
            limited = candidate.run_candidate(index, current_id="primary", user_query=QUERY, seed_context=SEED, planner=fixture_planner, budget=shared)
            assert limited["diagnostics"]["status"] == "calls-exhausted" and shared.calls == 1
            retried = candidate.run_candidate(index, current_id="primary", user_query=QUERY, seed_context=SEED, planner=forbidden_model, budget=shared)
            assert retried["diagnostics"]["status"] == "calls-exhausted" and shared.calls == 1
            too_many_queries = candidate.run_candidate(index, current_id="primary", user_query=QUERY, seed_context=SEED,
                                                       planner=fixture_planner, budget=candidate.Budget(max_queries=1))
            assert too_many_queries["diagnostics"]["status"] == "queries-exhausted"
            controls.append("cumulative-call-query-budgets-and-retry")

            cancelled = threading.Event()
            entered = threading.Event()
            stopped_results = []
            def slow_planner(_messages, _schema, _round, budget):
                entered.set()
                while True:
                    budget.check()
                    time.sleep(0.001)
            def cancellation_run():
                stopped_results.append(candidate.run_candidate(index, current_id="primary", user_query=QUERY, planner=slow_planner,
                                                                budget=candidate.Budget(cancel_event=cancelled)))
            # SQLite connections are thread-owned; keep the run in this thread,
            # with an independent canceller interrupting the cooperative planner.
            def cancel_when_entered():
                assert entered.wait(2)
                cancelled.set()
            canceller = threading.Thread(target=cancel_when_entered)
            canceller.start()
            cancellation_run()
            canceller.join(2)
            assert stopped_results[0]["diagnostics"]["status"] == "cancelled"
            assert not stopped_results[0]["text"] and stopped_results[0]["diagnostics"]["calls"] == 1
            pre_cancelled = candidate.run_candidate(index, current_id="primary", user_query="CASE-TAMARIND", planner=forbidden_model,
                                                    budget=candidate.Budget(cancel_event=cancelled))
            assert pre_cancelled["diagnostics"]["status"] == "cancelled" and pre_cancelled["diagnostics"]["calls"] == 0
            deadline = candidate.run_candidate(index, current_id="primary", user_query=QUERY, planner=slow_planner,
                                               budget=candidate.Budget(max_seconds=0.01))
            assert deadline["diagnostics"]["status"] == "deadline-exhausted" and deadline["diagnostics"]["elapsed_ms"] < 500
            controls.append("cooperative-planner-cancellation-and-deadline")

            lock_entered, release_lock = threading.Event(), threading.Event()
            def hold_archive_lock():
                with exclusive_file_lock(primary.parent / ".history-locks" / primary.stem):
                    lock_entered.set()
                    assert release_lock.wait(2)
            holder = threading.Thread(target=hold_archive_lock)
            holder.start()
            assert lock_entered.wait(2)
            try:
                blocked = candidate.run_candidate(index, current_id="primary", user_query="CASE-TAMARIND",
                                                  budget=candidate.Budget(max_seconds=0.02))
                assert blocked["diagnostics"]["status"] == "deadline-exhausted" and blocked["diagnostics"]["elapsed_ms"] < 500
            finally:
                release_lock.set()
                holder.join(2)
            controls.append("archive-lock-wait-obeys-deadline")

            # all_conversations is always intersected with current authority.
            scoped = candidate.run_candidate(index, current_id="primary", user_query="SECRETROOM", planner=lambda *_args: query_plan("SECRETROOM", "all_conversations"))
            assert "Cobalt-88" not in scoped["text"] and not scoped["sources"]
            allowed.add("other")
            build_all(index, "other")
            visible = candidate.run_candidate(index, current_id="primary", user_query="SECRETROOM", planner=lambda *_args: query_plan("SECRETROOM", "all_conversations"))
            assert "Cobalt-88" in visible["text"] and index.cache
            allowed.remove("other")
            revoked = candidate.run_candidate(index, current_id="primary", user_query="SECRETROOM", planner=lambda *_args: query_plan("SECRETROOM", "all_conversations"))
            assert "Cobalt-88" not in revoked["text"] and all("other" not in repr(key) for key in index.cache)
            controls.append("cache-scope-revocation")

            before_pack = candidate.pack_hits
            def revoke_during_pack(hits, **kwargs):
                packed = before_pack(hits, **kwargs)
                allowed.clear()
                return packed
            with mock.patch.object(candidate, "pack_hits", side_effect=revoke_during_pack):
                revoked = candidate.run_candidate(index, current_id="primary", user_query="CASE-TAMARIND")
            assert revoked["diagnostics"]["status"] == "source-or-scope-changed" and not revoked["text"] and not index.cache
            allowed.add("primary")
            controls.append("final-packing-revalidates-authority")

            # Correct one archived turn, preserving its immutable prior version.
            current = load_history_snapshot(primary)
            corrected = current_history_rows(primary, after_ordinal=3100, through_ordinal=3101, limit=1)[0]
            corrected["content"] = "The confirmed meeting room is Maple-53."
            current["messages"].append(corrected)
            save_history_snapshot(current, primary, updated="2026-09-12T01:00:00+00:00")
            stale = candidate.run_candidate(index, current_id="primary", user_query="CASE-TAMARIND")
            assert stale["diagnostics"]["status"] == "index-needs-bounded-rebuild" and not stale["text"] and not index.cache
            rebuilt_steps = build_all(index, "primary")
            corrected_result = candidate.run_candidate(index, current_id="primary", user_query="CASE-TAMARIND")
            assert "Maple-53" in corrected_result["text"] and "Cedar-37" not in corrected_result["text"]
            controls.append("changed-source-rebuild-excludes-immutable-old-version")
            assert index.cache
            delete_history(primary)
            deleted = candidate.run_candidate(index, current_id="primary", user_query="CASE-TAMARIND")
            assert deleted["diagnostics"]["status"] == "scope-denied" and not deleted["text"] and not index.cache
            controls.append("deleted-archive-invalidates-cache")

            # Oversized evidence is withheld with a concrete diagnostic. The
            # evaluated prefix bound must never silently bless truncated JSON.
            oversized = archive_fixture(directory, "oversized", 1, special={0: "x" * (candidate.MAX_SOURCE_BYTES + 1)})
            oversize_dir = directory / "oversize-index"
            oversize_dir.mkdir()
            oversize_index = candidate.ArchiveIndex({"oversized": oversized}, authorized=lambda: {"oversized"}, directory=oversize_dir)
            original_connection = candidate.history_read_connection
            @contextlib.contextmanager
            def no_full_content_queries(path, **kwargs):
                with original_connection(path, **kwargs) as db:
                    if db is not None:
                        def authorize(action, table, column, _database, _trigger):
                            if action == sqlite3.SQLITE_READ and (table == "content_chunks" or (table == "versions" and column == "record")):
                                return sqlite3.SQLITE_DENY
                            return sqlite3.SQLITE_OK
                        db.set_authorizer(authorize)
                    try:
                        yield db
                    finally:
                        if db is not None:
                            db.set_authorizer(None)
            try:
                try:
                    with mock.patch.object(candidate, "history_read_connection", no_full_content_queries):
                        oversize_index.build_step("oversized", page_size=1)
                    raise AssertionError("oversized evidence silently indexed")
                except candidate.RecallStopped as exc:
                    assert exc.reason == "source-record-exceeds-budget"
            finally:
                oversize_index.close()
            controls.append("oversized-evidence-withheld-with-diagnostic")

            # Exercise the actual bounded legacy migration representation,
            # including its new chunked-content records. The candidate must
            # reject metadata without reading or reconstructing content chunks.
            large_directory = directory / "large-source"
            large_directory.mkdir()
            large_path = large_directory / "large.json"
            large_path.write_text(json.dumps({"id": "large", "title": "Synthetic large turn", "messages": [
                {"role": "user", "content": "g" * (1024 * 1024 + 32768)},
            ]}))
            for _ in range(150):
                migration = migration_step(large_directory, max_files=1, max_bytes=65536)
                assert migration["source_bytes"] <= 65536
                if history_status(large_path)["status"] == "ready":
                    break
            assert history_status(large_path)["status"] == "ready", migration
            with original_connection(large_path) as db:
                assert db.execute("SELECT count(*) FROM content_chunks").fetchone()[0] > 1
            large_index_dir = directory / "large-index"
            large_index_dir.mkdir()
            large_index = candidate.ArchiveIndex({"large": large_path}, authorized=lambda: {"large"}, directory=large_index_dir)
            try:
                try:
                    with mock.patch.object(candidate, "history_read_connection", no_full_content_queries):
                        large_index.build_step("large", page_size=1)
                    raise AssertionError("chunked giant evidence silently indexed")
                except candidate.RecallStopped as exc:
                    assert exc.reason == "source-record-exceeds-budget"
            finally:
                large_index.close()
            controls.append("chunked-giant-record-refused-without-content-reconstruction")

            report = {"schema": "recall-candidate-eval-v1", "status": "pass", "synthetic_raw_turns": 7168,
                      "candidate_origin": "feature/adaptive-episodic-recall structured two-round planner contract",
                      "planner_implementation": "scripted-fixture", "production_rollout": "deferred",
                      "live_answer_quality": "not-evaluated", "live_model_latency": "not-evaluated",
                      "control_checks": controls, "observations": reports,
                      "indexing": {"initial_steps": len(steps), "rebuild_steps": len(rebuilt_steps),
                                   "max_rows_per_step": max(step["rows"] for step in steps + rebuilt_steps),
                                   "max_vm_steps_per_step": max(step["vm_steps"] for step in steps + rebuilt_steps)}}
        finally:
            index.close()
    return report


if __name__ == "__main__":
    result = run_gate()
    if len(sys.argv) > 1:
        pathlib.Path(sys.argv[1]).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"recall candidate gate passed: {len(result['control_checks'])} controls, {len(result['observations'])} compared/negative observations, {result['synthetic_raw_turns']} raw turns")
