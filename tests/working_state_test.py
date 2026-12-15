#!/usr/bin/env python3
"""Draft publication and explicit durable-memory review with synthetic stores."""
import contextlib
import copy
import datetime
import errno
import json
import pathlib
import socket
import sys
import tempfile
import threading
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core import working_state as state
from motoko_core.conversation_runtime import make_search
from motoko_core.episodic_history import save_history_snapshot, load_history_snapshot, delete_history
from motoko_core.history_search import RecallBudget, RecallStopped
from motoko_core.model_scheduling import RouteResidencyBusy
from motoko_core.model_io import ModelHTTPError, ModelRouteUnavailable
from motoko_core import model_io
from motoko_core.context_limits import recall_limits, working_state_limits, synthesis_limits


class WorkingStateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = pathlib.Path(self.temp.name)
        self.path = self.directory / "fixture.json"
        self.conv = {"id": "fixture", "context_profile": "general-v1", "messages": [
            {"role": "user", "content": "Please use black coffee for the meeting."},
            {"role": "assistant", "content": "The time is still an open question."}]}
        self.save(self.conv)
        state.enqueue(self.conv)
        self.save(self.conv)
        self.user_id = self.conv["messages"][0]["message_id"]
        self.assistant_id = self.conv["messages"][1]["message_id"]

    def save(self, conv):
        save_history_snapshot(conv, self.path, updated="synthetic")

    def load(self, cid):
        return load_history_snapshot(self.path)

    def response(self):
        return {"drafts": [{"kind": "open_question", "text": "The meeting time is unresolved.", "message_ids": [self.assistant_id]}],
                "proposals": [{"kind": "preference", "text": "Use black coffee for this meeting.", "message_ids": [self.user_id]}]}

    def run_job(self, model=None, *, cancel_event=None, **limits):
        return state.maintain(self.conv, load=self.load, save=self.save, source_lock=contextlib.nullcontext,
            search_factory=lambda conv: make_search(conv, self.directory), model_call=model or (lambda **kw: self.response()),
            cancel_event=cancel_event, **limits)

    def test_modality_upgrade_enqueues_once_without_approving_or_relabeling(self):
        self.conv["working_drafts"] = {"schema": state.DRAFT_SCHEMA, "items": []}
        self.conv.pop("working_state_job", None)
        self.assertTrue(state.upgrade_drafts(self.conv))
        self.assertEqual(self.conv["working_state_job"]["status"], "pending")
        first_id = self.conv["working_state_job"]["id"]
        self.assertFalse(state.upgrade_drafts(self.conv))
        self.assertEqual(self.conv["working_state_job"]["id"], first_id)
        self.assertNotIn("synthesis_version", self.conv["working_drafts"])

    def test_upgrade_reprocessing_receives_raw_support_after_compaction(self):
        from motoko_core.conversation_runtime import fresh_window
        self.assertEqual(self.run_job()["status"], "completed")
        self.conv["working_drafts"].pop("synthesis_version")
        self.save(self.conv)
        fresh_window(self.conv, path=self.path, updated="synthetic", keep_messages=0)
        self.assertTrue(state.upgrade_drafts(self.conv))
        self.save(self.conv)
        def model(**kwargs):
            payload = json.loads(kwargs["messages"][1]["content"])
            self.assertTrue(any("black coffee" in row["content"] for row in payload["recent_sources"]))
            return self.response()
        self.assertEqual(self.run_job(model)["status"], "completed")

    def test_activity_covers_synthesis_and_verification_without_persisting_reasoning(self):
        from motoko_core import activity
        feed = activity.ActivityFeed()
        def model(**kwargs):
            activity.model_reasoning("synthetic")("synthetic-reasoning-only")
            return self.response()
        with activity.observe(feed.sink("Memory")):
            self.assertEqual(self.run_job(model)["status"], "completed")
        rendered = json.dumps(feed.snapshot()[1])
        self.assertIn("synthesizing", rendered)
        self.assertIn("verifying sources before saving", rendered)
        self.assertIn("synthetic-reasoning-only", rendered)
        for path in self.directory.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"synthetic-reasoning-only", path.read_bytes())

    def prepare_upgrade_with_new_turns(self, count):
        from motoko_core.conversation_runtime import fresh_window
        self.assertEqual(self.run_job()["status"], "completed")
        self.conv["working_drafts"].pop("synthesis_version")
        self.save(self.conv)
        fresh_window(self.conv, path=self.path, updated="synthetic", keep_messages=0)
        self.conv["messages"] = [{"role": "user", "content": f"Fictional project update {i}."} for i in range(count)]
        self.save(self.conv)
        self.assertTrue(state.upgrade_drafts(self.conv))
        self.save(self.conv)

    def test_upgrade_reprocessing_budgets_old_sources_after_full_recent_window(self):
        self.prepare_upgrade_with_new_turns(8)
        calls = []
        def model(**kw):
            payload = json.loads(kw["messages"][1]["content"])
            sources = payload["recent_sources"]
            calls.append(kw["budget"])
            self.assertEqual((kw["budget"].queries, kw["budget"].max_queries), (8, 8))
            self.assertEqual((kw["budget"].calls, kw["budget"].max_calls), (1, 1))
            self.assertEqual(len(sources), 10)
            self.assertIn("black coffee", sources[0]["content"])
            self.assertEqual(sum("Fictional project" in row["content"] for row in sources), 8)
            return self.response()
        report = self.run_job(model)
        self.assertEqual(report["status"], "completed", report)
        self.assertEqual(len(calls), 1)

    def test_upgrade_drops_over_capacity_prior_drafts_before_restoring_them(self):
        self.prepare_upgrade_with_new_turns(16)
        calls = []
        def model(**kw):
            payload = json.loads(kw["messages"][1]["content"])
            calls.append(1)
            self.assertEqual(payload["previous_drafts"], "")
            self.assertEqual(len(payload["recent_sources"]), 16)
            self.assertTrue(all("Fictional project" in row["content"] for row in payload["recent_sources"]))
            return {"drafts": [], "proposals": []}
        report = self.run_job(model, **working_state_limits(262144))
        self.assertEqual(report["status"], "completed", report)
        self.assertEqual(len(calls), 1)
        self.assertLessEqual(len(self.conv["working_drafts"]["dependencies"]), state.MAX_WORKING_DEPENDENCIES)

    def test_upgrade_omits_prior_hints_when_raw_result_allowance_is_spent(self):
        self.prepare_upgrade_with_new_turns(8)
        for row in self.conv["messages"]:
            row["content"] = "🦉" * 2400
        self.save(self.conv)
        calls = []
        def model(**kw):
            payload = json.loads(kw["messages"][1]["content"])
            self.assertEqual(payload["previous_drafts"], "")
            self.assertTrue(payload["recent_sources"])
            self.assertLessEqual(kw["budget"].result_tokens, kw["budget"].max_result_tokens)
            calls.append(1)
            return {"drafts": [], "proposals": []}
        report = self.run_job(model)
        self.assertEqual(report["status"], "completed", report)
        self.assertEqual(len(calls), 1)

    def test_failed_prior_draft_job_is_requeued_once_by_light_upgrade(self):
        self.prepare_upgrade_with_new_turns(8)
        old_drafts = copy.deepcopy(self.conv["working_drafts"])
        old_proposals = copy.deepcopy(self.conv.get("memory_review_proposals", []))
        self.conv["working_state_job"].update(status="failed", attempts=3, last_failure={
            "reason": "RecallStopped", "error_type": "RecallStopped", "stage": "prior-drafts"})
        self.save(self.conv)
        self.conv = self.load("fixture")
        self.assertTrue(state.upgrade_drafts(self.conv))
        self.assertEqual(self.conv["working_state_job"]["status"], "pending")
        self.assertEqual(self.conv["working_state_job"]["attempts"], 0)
        self.assertEqual(self.conv["working_drafts"], dict(old_drafts, prior_draft_recovery=state.PRIOR_DRAFT_RECOVERY))
        self.assertEqual(self.conv.get("memory_review_proposals", []), old_proposals)
        self.assertFalse(state.upgrade_drafts(self.conv))
        self.save(self.conv)
        self.assertEqual(self.run_job()["status"], "completed")
        self.conv["working_state_job"].update(status="failed", attempts=3, last_failure={
            "reason": "RecallStopped", "stage": "prior-drafts"})
        # Publication replaces the old draft object. Check the repair marker
        # separately on the original failed artifact, as on a repeated stop.
        self.conv["working_drafts"] = dict(old_drafts, prior_draft_recovery=state.PRIOR_DRAFT_RECOVERY)
        self.assertFalse(state.upgrade_drafts(self.conv))

    def test_recall_failures_keep_safe_reason_through_retry_exhaustion(self):
        for reason in ("queries-exhausted", "source-bytes-exhausted", "query-work-exhausted"):
            with self.subTest(reason=reason):
                state.enqueue(self.conv)
                self.save(self.conv)
                with patch.object(state, "render_drafts", side_effect=RecallStopped(reason)):
                    for _ in range(3):
                        report = self.run_job(lambda **kw: self.fail("preparation failure called model"))
                        self.assertEqual((report["reason"], report["stage"]), (reason, "prior-drafts"))
                        self.conv = self.load("fixture")
                exhausted = self.run_job(lambda **kw: self.fail("exhausted job called model"))
                self.assertEqual(exhausted["last_failure"]["reason"], reason)
                self.assertEqual(exhausted["reason"], "retry-limit")
        private = "private synthetic source path and conversation text"
        report = state._failure_metadata(RecallStopped(private), stage="prior-drafts")
        self.assertEqual(report["reason"], "recall-stopped")
        self.assertNotIn(private, json.dumps(report))
        wrapped = RuntimeError("private wrapper")
        wrapped.__cause__ = RecallStopped("queries-exhausted")
        self.assertEqual(state._failure_metadata(wrapped)["reason"], "queries-exhausted")

    def test_catalog_context_expands_bounded_budgets(self):
        large = recall_limits(262144)
        self.assertEqual((large["evidence_tokens"], large["seed_tokens"], large["max_seconds"]),
                         (49152, 24576, 3600))
        self.assertEqual((large["max_calls"], large["max_queries"]), (13, 36))
        self.assertEqual(recall_limits(0)["max_seconds"], 900)
        self.assertEqual(large["model_output_tokens"], 2048)
        self.assertGreater(large["max_input_tokens"], 48000)
        self.assertEqual(working_state_limits(262144)["max_input_tokens"], 65536)
        self.assertEqual(working_state_limits(262144)["max_output_tokens"], 8192)
        for size in (4096, 8192, 32768, 262144, 1048576):
            notes = working_state_limits(size)
            self.assertLessEqual(notes["max_input_tokens"] + notes["max_output_tokens"] + 512, size * 3 // 4)
            synthesis = synthesis_limits(size)
            self.assertGreaterEqual(synthesis["output_tokens"], 1024)
            self.assertLessEqual(synthesis["input_tokens"] + synthesis["output_tokens"] + 512, size * 3 // 4)
        self.assertEqual(working_state_limits(0), working_state_limits(4096))
        future = recall_limits(1048576)
        for key in ("evidence_tokens", "seed_tokens", "notes_tokens", "model_output_tokens"):
            self.assertGreater(future[key], large[key])
        self.assertEqual(future["max_calls"], large["max_calls"])
        self.assertEqual(future["max_queries"], large["max_queries"])
        self.assertEqual(future["max_seconds"], 3600)
        self.assertEqual(recall_limits(2000000), future)

    def test_large_context_retains_sixteen_long_recent_sources(self):
        self.conv["messages"] = [{"role": "user", "content": f"Turn {i}: " + "evidence " * 500}
                                 for i in range(16)]
        self.save(self.conv)
        def model(**kw):
            payload = json.loads(kw["messages"][1]["content"])
            self.assertEqual(len(payload["recent_sources"]), 16)
            self.assertTrue(all(len(row["content"]) > 2400 for row in payload["recent_sources"]))
            self.assertLessEqual(kw["budget"].input_tokens, 65536)
            self.assertEqual(kw["budget"].model_max_tokens, 8192)
            return {"drafts": [], "proposals": []}
        self.assertEqual(self.run_job(model, **working_state_limits(262144))["status"], "completed")

    def test_richer_drafts_keep_review_and_source_rules(self):
        def model(**kw):
            schema = kw["json_schema"]["properties"]
            self.assertEqual(schema["drafts"]["maxItems"], 8)
            self.assertEqual(schema["proposals"]["maxItems"], 2)
            return {"drafts": [{"kind": "plan", "text": f"Step {i}: " + "grounded detail " * 80,
                "message_ids": [self.user_id]} for i in range(8)], "proposals": []}
        report = self.run_job(model, **working_state_limits(262144))
        self.assertEqual(report["status"], "completed", report)
        self.assertEqual(self.conv["working_drafts"]["schema"], state.DRAFT_SCHEMA)
        rendered = state.render_drafts(self.conv, make_search(self.conv, self.directory), budget=RecallBudget(), max_tokens=6144)
        self.assertEqual(len(rendered["sources"]), 8)
        self.assertIn("Step 7:", rendered["text"])
        self.assertTrue(all(item["reviewed"] is False for item in self.conv["working_drafts"]["items"]))
        self.assertEqual(self.conv["memory_review_proposals"], [])

    def test_legacy_drafts_upgrade_without_rewriting_or_model_calls(self):
        self.assertEqual(self.run_job()["status"], "completed")
        self.conv["working_drafts"]["schema"] = state.SCHEMA
        before = json.dumps(self.conv["working_drafts"]["items"], sort_keys=True)
        legacy = state.render_drafts(self.conv, make_search(self.conv, self.directory), budget=RecallBudget(), max_tokens=600)
        self.assertTrue(state.upgrade_drafts(self.conv))
        self.assertFalse(state.upgrade_drafts(self.conv))
        self.assertEqual(json.dumps(self.conv["working_drafts"]["items"], sort_keys=True), before)
        current = state.render_drafts(self.conv, make_search(self.conv, self.directory), budget=RecallBudget(), max_tokens=600)
        self.assertEqual(current, legacy)

    def test_small_context_fits_unicode_sources_with_exact_receipts(self):
        content = "🙂é" * 4000
        self.conv["messages"] = [{"role": "user", "content": content}]
        self.save(self.conv)
        observed = []
        def model(**kw):
            rows = json.loads(kw["messages"][1]["content"])["recent_sources"]
            self.assertEqual(len(rows), 1)
            self.assertLessEqual(kw["budget"].input_tokens, 2048)
            self.assertEqual(kw["budget"].model_max_tokens, 512)
            self.assertEqual(rows[0]["content"], content[rows[0]["start"]:rows[0]["end"]])
            self.assertLess(len(rows[0]["content"]), 2048)
            observed.extend(rows)
            return {"drafts": [{"kind": "open_question", "text": "A synthetic question remains.",
                                "message_ids": [rows[0]["message_id"]]}], "proposals": []}
        report = self.run_job(model, **working_state_limits(4096))
        self.assertEqual(report["status"], "completed", report)
        self.assertEqual(self.conv["working_drafts"]["dependencies"][0]["end"], observed[0]["end"])
        rendered = state.render_drafts(self.conv, make_search(self.conv, self.directory), budget=RecallBudget(), max_tokens=600)
        self.assertIn("synthetic question", rendered["text"])

    def test_context_overflow_is_http_failure_without_identical_retries(self):
        calls = []
        def model(**kw):
            calls.append(1)
            try:
                raise ModelHTTPError(400, 'input exceeds the model context; PRIVATE_CONTENT')
            except OSError as exc:
                raise SystemExit("model request failed [error log: errors/20261007-112312104949-74831c1f.json]") from exc
        report = self.run_job(model)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["reason"], "context-overflow")
        self.assertEqual(report["http_status"], 400)
        self.assertNotIn("PRIVATE_CONTENT", json.dumps(self.conv))
        self.assertEqual(self.run_job(model), {"status": "idle"})
        self.assertEqual(calls, [1])
        state.enqueue(self.conv)
        self.save(self.conv)
        self.assertEqual(self.run_job()["status"], "completed")

    def test_http_transport_preserves_status_after_connection_retry(self):
        response = MagicMock(status=400)
        response.read.return_value = b'{"error":{"type":"exceed_context_size_error","n_ctx":4096,"message":"quoted connection reset by peer"}}'
        first, second = MagicMock(), MagicMock()
        first.getresponse.side_effect = ConnectionResetError("synthetic reset")
        second.getresponse.return_value = response
        with patch.object(model_io, "CancelableUnixSocketHTTPConnection", side_effect=[first, second]):
            with self.assertRaises(ModelHTTPError) as caught:
                with model_io.open_model_response({"endpoint": "unix:///tmp/synthetic-no-gpu.sock"}, {},
                        timeout=1, unix_request_path="/v1/chat/completions",
                        socket_activation_min_timeout=0, model_loading_retry_seconds=0):
                    self.fail("HTTP rejection yielded a response")
        self.assertTrue(caught.exception.context_overflow)
        self.assertEqual(state._failure_metadata(caught.exception)["http_status"], 400)
        self.assertEqual(state._failure_metadata(caught.exception)["reason"], "context-overflow")
        self.assertIn("transient retry", str(caught.exception))

    def test_drafts_are_automatic_but_memories_wait_for_review(self):
        result = self.run_job()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(self.conv["memory_review_proposals"]), 1)
        search = make_search(self.conv, self.directory)
        rendered = state.render_drafts(self.conv, search, budget=RecallBudget(), max_tokens=600)
        self.assertIn("temporary unreviewed draft", rendered["text"])
        saved = []
        proposal = self.conv["memory_review_proposals"][0]
        state.review_proposal(self.conv, proposal["id"], approve=True, search=search,
                              remember=lambda text, **kw: saved.append((text, kw)))
        self.assertEqual(len(saved), 1)
        self.assertEqual(self.conv["memory_review_proposals"], [])

    def test_generation_contract_uses_only_fitted_sources_and_user_proposals(self):
        self.conv["messages"] = [{"role": "user" if i % 2 == 0 else "assistant",
            "content": f"Synthetic turn {i}: " + "evidence " * 600} for i in range(8)]
        self.save(self.conv)
        original_ids = {row["message_id"] for row in self.conv["messages"]}
        def model(**kw):
            sources = json.loads(kw["messages"][1]["content"])["recent_sources"]
            ids = [row["message_id"] for row in sources]
            users = [row["message_id"] for row in sources if row["role"] == "user"]
            schema = kw["json_schema"]["properties"]
            drafts = schema["drafts"]["items"]["properties"]["message_ids"]
            proposals = schema["proposals"]["items"]["properties"]["message_ids"]
            self.assertEqual(drafts["items"]["enum"], ids)
            if users:
                self.assertEqual(proposals["items"]["enum"], users)
                self.assertEqual(proposals["minItems"], 1)
            else:
                self.assertEqual(schema["proposals"]["maxItems"], 0)
            self.assertLess(len(ids), len(original_ids))
            size = len(json.dumps({"messages": kw["messages"], "json_schema": kw["json_schema"]},
                                  ensure_ascii=False).encode())
            self.assertLessEqual((size + 2) // 3, kw["budget"].input_tokens)
            return {"drafts": [], "proposals": []}
        limits = dict(working_state_limits(4096), max_recent_messages=8)
        self.assertEqual(self.run_job(model, **limits)["status"], "completed")

    def test_no_user_sources_disables_durable_proposals(self):
        self.conv["messages"] = [self.conv["messages"][1]]
        self.save(self.conv)
        def model(**kw):
            proposals = kw["json_schema"]["properties"]["proposals"]
            self.assertEqual(proposals["maxItems"], 0)
            sources = proposals["items"]["properties"]["message_ids"]
            self.assertEqual(sources["maxItems"], 0)
            self.assertNotIn("enum", sources["items"])
            return {"drafts": [], "proposals": []}
        self.assertEqual(self.run_job(model)["status"], "completed")

    def test_output_failures_keep_specific_safe_reasons_and_preserve_existing_notes(self):
        self.assertEqual(self.run_job()["status"], "completed")
        before = copy.deepcopy({key: self.conv[key] for key in ("working_drafts", "memory_review_proposals")})
        private = "PRIVATE_SYNTHETIC_NOTE_OR_SOURCE"
        def altered(section, key, value):
            result = self.response()
            result[section][0][key] = value
            return result
        cases = [
            ("invalid-json", '{"drafts": ["' + private),
            ("invalid-response-shape", {private: "unexpected field"}),
            ("invalid-note-count", {"drafts": [self.response()["drafts"][0]] * 3, "proposals": []}),
            ("invalid-note-shape", {"drafts": [{private: "unexpected field"}], "proposals": []}),
            ("invalid-note-kind", altered("drafts", "kind", private)),
            ("invalid-note-text", altered("drafts", "text", " " * 5)),
            ("invalid-note-text", altered("drafts", "text", private * 100)),
            ("invalid-source-list", altered("drafts", "message_ids", private)),
            ("invalid-source-list", altered("drafts", "message_ids", [self.user_id] * 5)),
            ("unobserved-source", altered("drafts", "message_ids", [private])),
            ("unobserved-source", altered("drafts", "message_ids", [42])),
            ("missing-proposal-source", altered("proposals", "message_ids", [])),
            ("non-user-proposal-source", altered("proposals", "message_ids", [self.assistant_id])),
            ("output-budget-exceeded", private * 2000),
        ]
        for reason, invalid in cases:
            with self.subTest(reason=reason):
                state.enqueue(self.conv)
                self.save(self.conv)
                for _ in range(3):
                    report = self.run_job(lambda **kw: invalid)
                    self.assertEqual((report["status"], report["reason"], report["stage"]),
                                     ("deferred", reason, "output-validation"))
                    self.conv = self.load("fixture")  # The cause survives restart.
                    self.assertNotIn(private, json.dumps(self.conv["working_state_job"]))
                    self.assertEqual({key: self.conv[key] for key in before}, before)
                report = self.run_job(lambda **kw: self.fail("exhausted job called model"))
                self.assertEqual((report["status"], report["reason"], report["last_failure"]["reason"]),
                                 ("failed", "retry-limit", reason))

    def test_validation_retry_gets_safe_correction_without_replaying_rejected_output(self):
        invalid = self.response()
        invalid["proposals"][0]["message_ids"] = [self.assistant_id]
        invalid["proposals"][0]["text"] = "PRIVATE_REJECTED_OUTPUT"
        self.assertEqual(self.run_job(lambda **kw: invalid)["reason"], "non-user-proposal-source")
        self.conv = self.load("fixture")
        def corrected(**kw):
            self.assertIn(state.OUTPUT_FAILURE_HINTS["non-user-proposal-source"], kw["messages"][0]["content"])
            self.assertNotIn("PRIVATE_REJECTED_OUTPUT", json.dumps(kw["messages"]))
            return self.response()
        self.assertEqual(self.run_job(corrected)["status"], "completed")
        self.assertEqual(self.conv["working_state_job"]["attempts"], 2)
        self.assertNotIn("last_failure", self.conv["working_state_job"])

    def test_unknown_legacy_failure_text_never_becomes_retry_guidance(self):
        self.conv["working_state_job"]["last_failure"] = {"reason": "PRIVATE_UNTRUSTED_REASON"}
        self.save(self.conv)
        def model(**kw):
            self.assertNotIn("PRIVATE_UNTRUSTED_REASON", json.dumps(kw["messages"]))
            self.assertNotIn("Previous attempt rejected", kw["messages"][0]["content"])
            return self.response()
        self.assertEqual(self.run_job(model)["status"], "completed")

    def test_prior_draft_corruption_reports_stage_without_launching_model(self):
        self.conv["working_drafts"] = {"schema": "PRIVATE_BAD_SCHEMA", "items": []}
        self.save(self.conv)
        report = self.run_job(lambda **kw: self.fail("corrupted drafts launched model"))
        self.assertEqual((report["reason"], report["stage"]), ("ValueError", "prior-drafts"))
        self.assertNotIn("PRIVATE_BAD_SCHEMA", json.dumps(report))

    def test_model_cannot_promote_its_own_hypothesis(self):
        def invalid(**kw):
            result = self.response()
            result["proposals"][0]["message_ids"] = [self.assistant_id]
            return result
        self.assertEqual(self.run_job(invalid)["status"], "deferred")
        self.assertNotIn("memory_review_proposals", self.conv)
        self.assertNotIn("working_drafts", self.conv)

    def test_source_correction_invalidates_drafts_and_review(self):
        self.run_job()
        proposal_id = self.conv["memory_review_proposals"][0]["id"]
        self.conv["messages"][0]["content"] = "Correction: please use tea."
        self.save(self.conv)
        search = make_search(self.conv, self.directory)
        rendered = state.render_drafts(self.conv, search, budget=RecallBudget(), max_tokens=600)
        self.assertEqual(rendered["text"], "")
        with self.assertRaises(RuntimeError):
            state.review_proposal(self.conv, proposal_id, approve=True, search=search,
                                  remember=lambda *a, **kw: self.fail("stale proposal approved"))

    def test_new_answer_supersedes_pending_work_without_overwrite(self):
        original_id = self.conv["working_state_job"]["id"]
        def newer(**kw):
            latest = self.load("fixture")
            state.enqueue(latest)
            self.save(latest)
            return self.response()
        result = self.run_job(newer)
        latest = self.load("fixture")
        self.assertNotEqual(latest["working_state_job"]["id"], original_id)
        self.assertEqual(latest["working_state_job"]["status"], "pending")
        self.assertNotIn("working_drafts", latest)
        self.assertIn(result["status"], {"superseded", "deferred"})

    def test_deletion_during_model_call_does_not_resurrect_chat(self):
        def deleted(**kw):
            delete_history(self.path)
            return self.response()
        self.run_job(deleted)
        self.assertIsNone(self.load("fixture"))

    def test_rejected_proposal_does_not_write_memory(self):
        self.run_job()
        proposal = self.conv["memory_review_proposals"][0]
        state.review_proposal(self.conv, proposal["id"], approve=False,
            search=make_search(self.conv, self.directory), remember=lambda *a, **kw: self.fail("rejection wrote memory"))
        self.assertFalse(self.conv["memory_review_proposals"])

    def test_repeated_failures_stop_until_retry_or_new_turn(self):
        for _ in range(3):
            result = self.run_job(lambda **kw: {"invalid": "schema"})
            self.assertEqual(result["status"], "deferred")
        self.assertEqual(self.run_job()["status"], "failed")
        state.enqueue(self.conv)
        self.save(self.conv)
        self.assertEqual(self.run_job()["status"], "completed")

    def test_residency_wait_survives_restart_and_runs_after_cooldown(self):
        clock = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        def busy(**kw):
            try:
                raise RouteResidencyBusy("synthetic resident chat", retry_after_seconds=301)
            except RouteResidencyBusy as cause:
                raise SystemExit("model request deferred: synthetic wait") from cause
        with patch.object(state, "_utcnow", return_value=clock):
            report = self.run_job(busy)
            self.assertEqual(report, {"status": "deferred", "reason": "route-residency", "retry_after_seconds": 301})
            self.assertEqual(self.conv["working_state_job"]["attempts"], 0)
            self.assertEqual(self.conv["working_state_job"]["deferrals"], 1)
            self.conv = self.load("fixture")  # Resume a durable checkpoint.
        for elapsed in (60, 120, 180, 300):
            with patch.object(state, "_utcnow", return_value=clock + datetime.timedelta(seconds=elapsed)):
                report = self.run_job(lambda **kw: self.fail("cooldown launched a model"))
            self.assertEqual(report["status"], "deferred")
            self.assertEqual(report["retry_after_seconds"], 301 - elapsed)
            self.assertEqual(self.conv["working_state_job"]["attempts"], 0)
        with patch.object(state, "_utcnow", return_value=clock + datetime.timedelta(seconds=301)):
            self.assertEqual(self.run_job()["status"], "completed")
        self.assertEqual(self.conv["working_state_job"]["attempts"], 1)
        for field in ("reason", "retry_at", "last_failure"):
            self.assertNotIn(field, self.conv["working_state_job"])

    def test_transport_retry_cooldown_survives_resume_and_recovery(self):
        clock = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        reference = "errors/20260101-000000000000-abcdef12.json"
        def failed(**kw):
            try:
                raise FileNotFoundError(errno.ENOENT, "PRIVATE_SOCKET_PATH")
            except OSError as cause:
                raise SystemExit(f"model request failed [error log: {reference}]") from cause
        with patch.object(state, "_utcnow", return_value=clock):
            report = self.run_job(failed)
        self.assertEqual(report["errno"], "ENOENT")
        self.assertEqual(report["retry_after_seconds"], 60)
        self.assertEqual(self.conv["working_state_job"]["attempts"], 1)
        self.assertNotIn("PRIVATE_SOCKET_PATH", json.dumps(self.conv["working_state_job"]))
        note = state.report_note(report)
        self.assertIn("model connection failed (ENOENT)", note)
        self.assertIn(f"[error log: {reference}]", note)
        self.conv = self.load("fixture")
        with patch.object(state, "_utcnow", return_value=clock + datetime.timedelta(seconds=59)):
            waiting = self.run_job(lambda **kw: self.fail("cooldown called the model"))
        self.assertEqual(waiting["retry_after_seconds"], 1)
        from motoko_core.observability import background_note_is_error
        self.assertFalse(background_note_is_error(state.report_note(waiting)))
        with patch.object(state, "_utcnow", return_value=clock + datetime.timedelta(seconds=60)):
            report = self.run_job(failed)
        self.assertEqual(report["retry_after_seconds"], 120)
        self.conv = self.load("fixture")
        with patch.object(state, "_utcnow", return_value=clock + datetime.timedelta(seconds=180)):
            self.assertEqual(self.run_job()["status"], "completed")
        self.assertNotIn("retry_at", self.conv["working_state_job"])

    def test_failed_managed_socket_requires_explicit_retry_and_retains_notes(self):
        self.assertEqual(self.run_job()["status"], "completed")
        drafts = copy.deepcopy(self.conv["working_drafts"])
        proposals = copy.deepcopy(self.conv["memory_review_proposals"])
        state.enqueue(self.conv)
        self.save(self.conv)
        def unavailable(**kw):
            raise ModelRouteUnavailable()
        report = self.run_job(unavailable)
        self.assertEqual((report["status"], report["reason"]), ("failed", "route-unavailable"))
        self.assertIn("/notes retry", state.report_note(report))
        self.conv = self.load("fixture")
        self.assertEqual(self.run_job(lambda **kw: self.fail("failed job called the model")), {"status": "idle"})
        self.assertEqual(self.conv["working_drafts"], drafts)
        self.assertEqual(self.conv["memory_review_proposals"], proposals)
        state.enqueue(self.conv)
        self.save(self.conv)
        self.assertEqual(self.run_job()["status"], "completed")

    def test_transport_failures_stop_at_three_attempts_without_another_banner(self):
        clock = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        def failed(**kw):
            raise ConnectionRefusedError(errno.ECONNREFUSED, "PRIVATE_TRANSPORT_DETAIL")
        for elapsed in (0, 60):
            with patch.object(state, "_utcnow", return_value=clock + datetime.timedelta(seconds=elapsed)):
                self.assertEqual(self.run_job(failed)["status"], "deferred")
        with patch.object(state, "_utcnow", return_value=clock + datetime.timedelta(seconds=180)):
            report = self.run_job(failed)
        self.assertEqual((report["status"], report["reason"]), ("failed", "retry-limit"))
        self.assertEqual(report["last_failure"]["errno"], "ECONNREFUSED")
        self.assertNotIn("retry_after_seconds", report)
        self.assertIn("/notes retry", state.report_note(report))
        self.conv = self.load("fixture")
        self.assertEqual(self.run_job(lambda **kw: self.fail("exhausted transport called model")), {"status": "idle"})

    def test_repeated_busy_routes_preserve_existing_failure_count(self):
        self.run_job(lambda **kw: {"invalid": "schema"})
        clock = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        def busy(**kw):
            raise RouteResidencyBusy("active synthetic request")
        for elapsed in (0, 16, 32, 48):
            with patch.object(state, "_utcnow", return_value=clock + datetime.timedelta(seconds=elapsed)):
                self.assertEqual(self.run_job(busy)["reason"], "route-residency")
            self.assertEqual(self.conv["working_state_job"]["attempts"], 1)
        with patch.object(state, "_utcnow", return_value=clock + datetime.timedelta(seconds=64)):
            self.assertEqual(self.run_job()["status"], "completed")
        self.assertEqual(self.conv["working_state_job"]["attempts"], 2)

    def test_socket_failure_during_activation_stops_transport_retries(self):
        conn, cancellation = MagicMock(), MagicMock()
        conn.request.side_effect = ConnectionResetError(errno.ECONNRESET, "synthetic activation failure")
        check = MagicMock(side_effect=ModelRouteUnavailable())
        with patch.object(model_io, "cancelable_route_connection", return_value=(conn, cancellation)), \
             patch.object(model_io, "sleep_with_cancel", side_effect=AssertionError("retried failed socket")):
            with self.assertRaises(ModelRouteUnavailable):
                with model_io.open_model_response({"endpoint": "unix:///synthetic/chat.sock"}, {}, timeout=1,
                        unix_request_path="/v1/chat/completions", socket_activation_min_timeout=1,
                        model_loading_retry_seconds=0.01, check_route_available=check):
                    self.fail("failed activation returned a response")
        self.assertEqual(conn.request.call_count, 1)
        self.assertEqual(check.call_count, 1)
        conn.close.assert_called_once()

    def test_transport_errno_survives_retry_wrapper_without_private_text(self):
        original = ConnectionResetError(errno.ECONNRESET, "PRIVATE_TRANSPORT_DETAIL")
        retry = OSError("PRIVATE_TRANSPORT_DETAIL after 4 transient retries")
        retry.__cause__ = original
        wrapped = SystemExit("PRIVATE_WRAPPER_DETAIL")
        wrapped.__cause__ = retry
        failure = state._failure_metadata(wrapped, stage="model-call")
        self.assertEqual(failure["errno"], "ECONNRESET")
        self.assertNotIn("PRIVATE", json.dumps(failure))
        note = state.report_note({"status": "failed", "last_failure": {
            "reason": "PRIVATE_LEGACY_REASON", "errno": "PRIVATE_SOCKET_PATH", "error_log": "PRIVATE_LOG_PATH"}})
        self.assertNotIn("PRIVATE", note)

    def test_legacy_wrapped_residency_signal_keeps_retry_budget(self):
        def busy(**kw):
            raise SystemExit("model request deferred: worker waiting 90s for recent chat route")
        self.assertEqual(self.run_job(busy)["retry_after_seconds"], 91)
        self.assertEqual(self.conv["working_state_job"]["attempts"], 0)

    def test_cancellation_preserves_retry_budget(self):
        stopped = threading.Event()
        def cancel(**kw):
            stopped.set()
            raise RuntimeError("__motoko_stopped__")
        with self.assertRaisesRegex(RuntimeError, "__motoko_stopped__"):
            self.run_job(cancel, cancel_event=stopped)
        job = self.load("fixture")["working_state_job"]
        self.assertEqual((job["status"], job["reason"], job["attempts"]), ("deferred", "cancelled", 0))
        self.assertNotIn("retry_at", job)
        self.conv = self.load("fixture")  # Resume from disk with a fresh request.
        self.assertEqual(self.run_job()["status"], "completed")
        self.assertEqual(self.conv["working_state_job"]["attempts"], 1)

    def test_large_route_working_notes_can_complete_after_cold_start(self):
        def complete(**kw):
            budget = kw["budget"]
            self.assertEqual(budget.model_max_tokens, 8192)
            # Simulate a request crossing the old five-minute wall clock.
            budget._budget.started -= 310
            model_io.raise_if_cancelled(budget.cancel_event)
            return self.response()

        report = self.run_job(complete, **working_state_limits(262144))
        self.assertEqual(report["status"], "completed", report)
        self.assertEqual((report["drafts"], report["pending_review"]), (1, 1))
        self.assertEqual(working_state_limits(0)["max_seconds"], 98)
        self.assertEqual(working_state_limits(65536)["max_seconds"], 218)
        self.assertEqual(working_state_limits(262144)["max_seconds"], 720)
        self.assertEqual(working_state_limits(1048576)["max_seconds"], 720)

    def test_model_socket_deadline_keeps_reason_and_existing_notes(self):
        self.assertEqual(self.run_job()["status"], "completed")
        drafts = copy.deepcopy(self.conv["working_drafts"])
        proposals = copy.deepcopy(self.conv["memory_review_proposals"])
        state.enqueue(self.conv)
        self.save(self.conv)
        calls = []
        def stalled(**kw):
            calls.append(1)
            budget = kw["budget"]
            budget._budget.started -= budget.remaining_seconds() - .2
            reader, peer = socket.socketpair()
            with reader, peer, model_io.RequestCancellation(budget.cancel_event) as cancellation:
                reader.settimeout(2)
                cancellation.attach(reader)
                self.assertEqual(reader.recv(1), b"")
                cancellation.check()
        report = self.run_job(stalled, **working_state_limits(262144))
        self.assertEqual(calls, [1])
        self.assertEqual((report["status"], report["reason"], report["stage"]),
                         ("deferred", "deadline-exhausted", "model-call"))
        self.assertIn("maintenance time budget expired", state.report_note(report))
        self.conv = self.load("fixture")
        job = self.conv["working_state_job"]
        self.assertEqual((job["attempts"], job["last_failure"]["reason"]), (1, "deadline-exhausted"))
        self.assertEqual(self.conv["working_drafts"], drafts)
        self.assertEqual(self.conv["memory_review_proposals"], proposals)
        self.assertEqual(self.run_job()["status"], "completed")

    def test_expired_budget_does_not_relabel_unrelated_model_error(self):
        def failed(**kw):
            kw["budget"]._budget.started -= kw["budget"].max_seconds + 1
            raise RuntimeError("private synthetic error")
        report = self.run_job(failed)
        self.assertEqual((report["reason"], report["stage"]), ("RuntimeError", "model-call"))
        self.assertNotIn("private synthetic", json.dumps(self.load("fixture")))

    def test_failed_requests_keep_safe_cause_and_log_reference(self):
        reference = "errors/20260101-000000000000-abcdef12.json"
        private = "private fixture conversation, filename, and HTTP body"
        def failed(**kw):
            try:
                raise urllib.error.HTTPError("http://synthetic/" + private, 503, private, {}, None)
            except urllib.error.HTTPError as cause:
                raise SystemExit(f"model request failed: {private} [error log: {reference}]") from cause
        for _ in range(3):
            report = self.run_job(failed)
            self.assertEqual(report["reason"], "http-error")
            self.assertNotIn(private, json.dumps(report))
        report = self.run_job()
        self.assertEqual(report, {"status": "failed", "reason": "retry-limit", "last_failure": {
            "reason": "http-error", "error_type": "HTTPError", "http_status": 503, "error_log": reference,
            "stage": "model-call"}})
        self.assertNotIn(private, json.dumps(self.load("fixture")["working_state_job"]))

    def test_ordinary_error_text_cannot_claim_scheduling_deferral(self):
        def failed(**kw):
            raise ValueError("model request deferred: untrusted error text")
        self.assertEqual(self.run_job(failed)["reason"], "ValueError")
        self.assertEqual(self.conv["working_state_job"]["attempts"], 1)
        self.assertNotIn("retry_at", self.conv["working_state_job"])

    def test_residency_deferral_does_not_overwrite_new_generation(self):
        original = self.conv["working_state_job"]["id"]
        def newer(**kw):
            latest = self.load("fixture")
            state.enqueue(latest)
            self.save(latest)
            raise RouteResidencyBusy("synthetic wait")
        self.run_job(newer)
        job = self.load("fixture")["working_state_job"]
        self.assertNotEqual(job["id"], original)
        self.assertEqual((job["status"], job["attempts"]), ("pending", 0))
        self.assertNotIn("retry_at", job)


if __name__ == "__main__":
    unittest.main()
