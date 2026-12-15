#!/usr/bin/env python3
"""Synthetic working-note and bounded retrieval controls, not model-quality claims."""
import copy
import hashlib
import json
import pathlib
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core import episodic_history as archive
from motoko_core.history_search import HistorySearch, RecallBudget, RecallStopped, maintain_history_search
from motoko_core.conversation_context import (
    WorkingNoteError, add_working_note, update_working_note, remove_working_note,
    render_working_notes, prepare_conversation_context, normalize_plan, estimate_tokens, plan_schema,
)


class PersonalContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = pathlib.Path(self.temp.name) / "test.json"
        self.conv = {"id": "test", "messages": [
            {"role": "user", "content": 'In January Mira wrote: "Please give me a week."', "created": "2026-01-03T10:00:00Z"},
            {"role": "assistant", "content": "My hypothesis is that Mira may be annoyed.", "created": "2026-01-03T11:00:00Z"},
            {"role": "user", "content": "In March Mira clarified she was travelling, not annoyed.", "created": "2026-03-09T10:00:00Z"},
            {"role": "user", "content": "The July plan was confirmed for the riverside library.", "created": "2026-07-07T10:00:00Z"},
        ]}
        self.allowed = {"test"}
        self.save()
        self.search = HistorySearch({"test": self.path}, authorized=lambda: self.allowed)
        self.index()

    def save(self):
        archive.save_history_snapshot(self.conv, self.path, updated="synthetic")

    def index(self):
        for _ in range(20):
            progress = maintain_history_search(self.path, page_size=4)
            if progress.get("status") == "ready":
                break

    def source(self, index=0, **kwargs):
        return self.search.read("test", self.conv["messages"][index]["message_id"], **kwargs)

    def note(self, **kwargs):
        return add_working_note(self.conv, kind="quoted_correspondence", text="Mira asked for a week.",
                                sources=[self.source()], search=self.search, reviewed=True, **kwargs)

    def run_plans(self, plans, **kwargs):
        iterator = iter(plans)
        self.requests = []
        def model(**args):
            self.requests.append(args)
            return next(iterator)
        return prepare_conversation_context(self.conv, "What happened with Mira?", self.search,
                                        model_call=model, **kwargs)

    @staticmethod
    def plan(query=None):
        return {"decision": "need_more_context" if query is not None else "sufficient",
                "queries": [] if query is None else [{"query": query, "scope": "current_conversation"}]}

    def test_review_source_roles_and_unsourced_categories(self):
        with self.assertRaises(WorkingNoteError):
            add_working_note(self.conv, kind="preference", text="Always infer intent.", search=self.search)
        with self.assertRaises(WorkingNoteError):
            add_working_note(self.conv, kind="preference", text="A user fact.", search=self.search,
                             reviewed=True, sources=[self.source(1)])
        with self.assertRaises(WorkingNoteError):
            add_working_note(self.conv, kind="settled_conclusion", text="Unsupported certainty.",
                             search=self.search, reviewed=True)
        add_working_note(self.conv, kind="open_question", text="What changed?", search=self.search, reviewed=True)
        rendered = render_working_notes(self.conv, self.search)
        self.assertIn("unsourced", rendered["text"])
        self.assertIn("reviewed derived note", rendered["text"])
        self.assertEqual(rendered["sources"][0]["source_refs"], [])

    def test_large_context_packs_more_verified_history_without_more_lookups(self):
        from motoko_core.context_limits import recall_limits
        self.conv["messages"] = [{"role": "user", "content": "Library detail. " * 900,
                                  "created": f"2026-07-0{i+1}T10:00:00Z"} for i in range(3)]
        self.save()
        ids = [row["message_id"] for row in self.conv["messages"]]
        plans = [{"decision": "need_more_context", "actions": [
            {"tool": "history.read", "conversation_id": "test", "message_id": mid} for mid in ids]},
            {"decision": "sufficient", "actions": []}]
        limits = recall_limits(262144)
        kwargs = {key: limits[key] for key in ("seed_tokens", "question_tokens", "notes_tokens", "model_output_tokens", "max_model_input_tokens")}
        def run(context):
            return self.run_plans(plans, mode="tools", max_context_tokens=context, **kwargs,
                budget=RecallBudget(max_calls=3, max_queries=6, max_seconds=300,
                                   max_result_tokens=48000, max_output_tokens=6144, max_input_tokens=132000))
        small = run(2200)
        large = run(limits["evidence_tokens"])
        self.assertEqual(large["status"], "sufficient")
        self.assertGreater(estimate_tokens(large["text"]), 2200)
        self.assertGreater(len(large["sources"]), len(small["sources"]))
        self.assertEqual(large["diagnostics"]["queries"], small["diagnostics"]["queries"])
        self.assertEqual(large["diagnostics"]["model_calls"], 2)
        self.assertEqual(self.requests[-1]["budget"].model_max_tokens, 2048)
        payload = json.loads(self.requests[0]["messages"][1]["content"])
        self.assertGreater(sum(estimate_tokens(row["content"]) for row in payload["recent_active_conversation"]), 1600)
        verified = self.search.verify_sources(large["sources"])
        self.assertEqual([row["message_id"] for row in verified], ids)

    def test_small_model_headroom_stops_before_dispatch(self):
        result = prepare_conversation_context(self.conv, "What happened?", self.search,
            model_call=lambda **kw: self.fail("oversized planner dispatched"), max_model_input_tokens=80)
        self.assertEqual(result["status"], "context-budget-exhausted")
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["diagnostics"]["model_calls"], 0)

    def test_exact_note_span_and_content_changes_suppressed(self):
        row = self.source(start=15, end=44)
        note = add_working_note(self.conv, kind="quoted_correspondence", text="Exact wording matters.",
                                sources=[row], search=self.search, reviewed=True)
        self.assertEqual(note["sources"][0]["span_sha256"], hashlib.sha256(row["content"].encode()).hexdigest())
        self.assertNotIn("content", note["sources"][0])
        self.conv["messages"][0]["content"] = self.conv["messages"][0]["content"].replace("week", "year")
        self.save()
        rendered = render_working_notes(self.conv, self.search)
        self.assertEqual(rendered["text"], "")
        self.assertEqual(rendered["diagnostics"]["stale_notes"], 1)

    def test_note_supersession_update_remove_and_rollover(self):
        previous = self.note()
        latest = add_working_note(self.conv, kind="user_statement", text="Mira was travelling.",
                                  sources=[self.source(2)], search=self.search, reviewed=True,
                                  supersedes=previous["id"])
        self.assertEqual(self.conv["working_notes"]["items"][0]["status"], "superseded")
        with self.assertRaises(WorkingNoteError):
            update_working_note(self.conv, previous["id"], search=self.search, reviewed=True, status="current")
        update_working_note(self.conv, latest["id"], search=self.search, reviewed=True, text="She clarified the trip.")
        self.save()
        archive.save_history_snapshot(self.conv, self.path, updated="synthetic", rollover={"retained_message_count": 1, "summary": ""})
        recovered = archive.load_history_snapshot(self.path)
        self.assertEqual(recovered["working_notes"], self.conv["working_notes"])
        self.assertIn("She clarified", render_working_notes(recovered, self.search)["text"])
        self.assertTrue(remove_working_note(recovered, latest["id"]))
        self.assertEqual(render_working_notes(recovered, self.search)["text"], "")
        self.assertFalse(remove_working_note(recovered, latest["id"]))

    def test_note_revocation_validity_and_unknown_schema(self):
        self.note(valid_from="2026-02-01", valid_until="2026-04-01")
        self.assertEqual(render_working_notes(self.conv, self.search, now="2026-01-01")["text"], "")
        self.assertTrue(render_working_notes(self.conv, self.search, now="2026-03-01")["text"])
        self.allowed.clear()
        self.assertEqual(render_working_notes(self.conv, self.search, now="2026-03-01")["text"], "")
        self.conv["working_notes"]["schema"] = "future"
        with self.assertRaises(WorkingNoteError):
            render_working_notes(self.conv, self.search)

    def test_malformed_plans_never_become_sufficient(self):
        malformed = [{}, [], "[]", "not json", {"decision": "sufficient", "queries": [{}]},
                     {"decision": [], "queries": []}, {"decision": "need_more_context", "queries": ["x"]},
                     {"decision": "need_more_context", "queries": [{"query": "x", "scope": "all_files"}]},
                     {"decision": "need_more_context", "queries": [{"query": "x", "scope": "current_conversation", "reasoning": "secret"}]},
                     {"decision": "sufficient", "queries": [], "reasoning": "secret"}]
        for value in malformed:
            with self.subTest(value=value), self.assertRaises(RecallStopped):
                normalize_plan(value)
        result = self.run_plans(["not json"])
        self.assertEqual(result["status"], "invalid-plan")
        self.assertEqual(result["plan"], [])
        self.assertNotIn("not json", json.dumps(result["diagnostics"]))

    def test_already_sufficient_calls_no_retrieval_and_sees_recent_context(self):
        result = self.run_plans([self.plan()])
        self.assertEqual(result["status"], "sufficient")
        self.assertEqual(result["diagnostics"]["queries"], 0)
        self.assertIn("riverside library", self.requests[0]["messages"][1]["content"])
        self.assertEqual(result["sources"], [])
        self.assertEqual(self.requests[0]["budget"].model_max_tokens, 768)
        seed = json.loads(self.requests[0]["messages"][1]["content"])
        self.assertIn("Current date and time from the host clock", seed["time_context"])
        self.assertIn("Previous user message: 2026-03-09T10:00:00+00:00", seed["time_context"])
        self.assertEqual(seed["recent_active_conversation"][0]["timestamp"], "2026-01-03T10:00:00+00:00")

    def test_window_filters_require_observed_identifiers_without_widening(self):
        for mode, key in (("planner", "queries"), ("tools", "actions")):
            for window in (">=6000", ">=0", "unobserved-window"):
                op = {"query": "Mira", "scope": "current_conversation", "window_id": window}
                if mode == "tools":
                    op["tool"] = "history.search"
                with self.subTest(mode=mode, window=window):
                    result = self.run_plans([{"decision": "need_more_context", key: [op]}], mode=mode)
                    self.assertEqual(result["status"], "invalid-plan")
                    self.assertEqual(result["diagnostics"]["queries"], 0)
                    self.assertEqual(result["sources"], [])

    def test_window_schema_and_seed_explain_exact_ids_and_inclusive_ordinals(self):
        window = self.conv["messages"][0]["window_id"]
        op = {"query": "Mira", "scope": "current_conversation", "window_id": window,
              "after_ordinal": 0, "before_ordinal": 2}
        result = self.run_plans([self.plan("Mira"), {"decision": "need_more_context", "queries": [op]}, self.plan()])
        self.assertEqual(result["status"], "sufficient")
        self.assertTrue(result["sources"])
        first_fields = self.requests[0]["json_schema"]["properties"]["queries"]["items"]["properties"]
        self.assertNotIn("window_id", first_fields)
        request = self.requests[1]
        seed = json.loads(request["messages"][1]["content"])
        self.assertIn(window, seed["known_window_ids"])
        self.assertEqual(seed["recent_active_conversation"][0]["window_id"], window)
        fields = request["json_schema"]["properties"]["queries"]["items"]["properties"]
        self.assertEqual(fields["window_id"]["enum"], [window])
        self.assertIn("Inclusive", fields["after_ordinal"]["description"])
        self.assertIn("omit window_id", request["messages"][0]["content"])

    def test_old_window_id_becomes_available_only_after_its_evidence_is_packed(self):
        previous_window = self.conv["messages"][0]["window_id"]
        archive.save_history_snapshot(self.conv, self.path, updated="synthetic", rollover={
            "retained_message_count": 0, "summary": ""})
        current_window = self.conv["context_window"]["current_window_id"]
        op = {"query": "Mira", "scope": "current_conversation", "window_id": previous_window}
        result = self.run_plans([self.plan("Mira"), {"decision": "need_more_context", "queries": [op]}, self.plan()])
        self.assertEqual(result["status"], "sufficient")
        first = json.loads(self.requests[0]["messages"][1]["content"])
        second = json.loads(self.requests[1]["messages"][1]["content"])
        self.assertNotEqual(previous_window, current_window)
        self.assertEqual(first["known_window_ids"], [])
        self.assertIn(previous_window, second["known_window_ids"])

    def test_second_search_and_final_sufficiency(self):
        result = self.run_plans([self.plan("January Mira"), self.plan("July library"), self.plan()])
        self.assertEqual(result["status"], "sufficient")
        self.assertEqual(result["diagnostics"]["rounds"], 2)
        self.assertEqual(result["diagnostics"]["model_calls"], 3)
        self.assertIn("January", self.requests[1]["messages"][1]["content"])
        self.assertIn("library", self.requests[2]["messages"][1]["content"])
        self.assertIn("library", result["text"])
        self.assertEqual(result["diagnostics"]["output_tokens"], 3 * 768)
        self.assertNotIn("Mira", json.dumps(result["diagnostics"]))

    def test_final_insufficiency_is_budget_exhaustion_not_sufficient(self):
        from motoko_core.context_limits import RECALL_ROUNDS

        plans = [self.plan("January"), self.plan("July"), self.plan("March")]
        plans.extend(self.plan(f"missing month {i}") for i in range(RECALL_ROUNDS - len(plans)))
        plans.append(self.plan("unavailable September"))
        result = self.run_plans(plans)
        self.assertEqual(result["status"], "rounds-exhausted")
        self.assertTrue(result["text"])
        self.assertEqual(result["diagnostics"]["queries"], RECALL_ROUNDS)
        self.assertEqual(result["diagnostics"]["model_calls"], RECALL_ROUNDS + 1)

    def test_third_round_recovers_later_correction_and_stops_early(self):
        result = self.run_plans([self.plan("January"), self.plan("July"), self.plan("March clarified"), self.plan()])
        self.assertEqual(result["status"], "sufficient")
        self.assertEqual(result["diagnostics"]["rounds"], 3)
        self.assertEqual(result["diagnostics"]["model_calls"], 4)
        self.assertIn("travelling", result["text"])
        self.assertEqual(json.loads(self.requests[-1]["messages"][1]["content"])["retrieval_rounds_remaining"], 9)
        self.search.verify_sources(result["sources"])

    def test_twelfth_round_can_complete_before_final_sufficiency_call(self):
        from motoko_core.context_limits import recall_limits

        limits = recall_limits(262144)
        plans = [self.plan(f"missing month {i}") for i in range(11)]
        plans.extend((self.plan("March clarified"), self.plan()))
        budget = RecallBudget(**{key: value for key, value in limits.items()
                                 if key in RecallBudget.__dataclass_fields__})
        result = self.run_plans(plans, mode="planner", budget=budget)
        self.assertEqual(result["status"], "sufficient")
        self.assertEqual(result["diagnostics"]["rounds"], 12)
        self.assertEqual(result["diagnostics"]["model_calls"], 13)
        self.assertIn("travelling", result["text"])

    def test_large_route_recall_deadline_and_manual_cancellation(self):
        from motoko_core.context_limits import recall_limits

        cancel = threading.Event()
        budget = RecallBudget(max_seconds=recall_limits(262144)["max_seconds"],
                              started=100, cancel_event=cancel)
        with patch("motoko_core.history_search.time.monotonic", return_value=100 + 3599):
            self.assertEqual(budget.remaining_seconds(), 1)
            self.assertFalse(budget.cancel_event.is_set())
            cancel.set()
            with self.assertRaisesRegex(RecallStopped, "cancelled"):
                budget.check()
            cancel.clear()
        with patch("motoko_core.history_search.time.monotonic", return_value=100 + 3600):
            with self.assertRaisesRegex(RecallStopped, "deadline-exhausted"):
                budget.check()
            self.assertTrue(budget.cancel_event.is_set())

    def test_result_budget_covers_all_rounds_of_full_history_searches(self):
        from motoko_core.context_limits import recall_limits, RECALL_ROUNDS, RECALL_QUERIES, MAX_RECALL_RESULTS
        self.conv["messages"] = []
        for query in range(RECALL_QUERIES):
            for hit in range(5):
                self.conv["messages"].extend([
                    {"role": "user", "content": f"Synthetic preceding turn {query}-{hit}."},
                    {"role": "user", "content": f"receiptgroup{query} observation {hit}."},
                    {"role": "assistant", "content": f"Synthetic following turn {query}-{hit}."},
                ])
        self.save()
        for _ in range(4):
            if maintain_history_search(self.path, page_size=256)["complete"]:
                break
        else:
            self.fail("synthetic history backfill did not complete")
        plans = [{"decision": "need_more_context", "actions": [
            {"tool": "history.search", "query": f"receiptgroup{query}", "scope": "current_conversation"}
            for query in range(start, start + 3)]} for start in range(0, RECALL_QUERIES, 3)]
        limits = recall_limits(262144)
        def run(max_results):
            budget = RecallBudget(**{key: value for key, value in limits.items()
                                      if key in RecallBudget.__dataclass_fields__})
            budget.max_results = max_results
            result = self.run_plans(plans, mode="tools", budget=budget,
                max_context_tokens=limits["evidence_tokens"],
                **{key: limits[key] for key in ("seed_tokens", "question_tokens", "notes_tokens",
                                               "model_output_tokens", "max_model_input_tokens")})
            return result, budget
        old, _ = run(128)
        self.assertEqual(old["status"], "results-exhausted")
        self.assertEqual(old["sources"], [])
        from motoko_core import activity
        progress = []
        with activity.observe(lambda kind, key, text: progress.append(text)):
            result, budget = run(MAX_RECALL_RESULTS)
        for round_number in range(1, RECALL_ROUNDS + 1):
            self.assertTrue(any(f"Retrieval round {round_number}/{RECALL_ROUNDS}: history.search" in text
                                for text in progress))
        self.assertIn("Retrieval: verifying original sources and working notes", progress)
        self.assertTrue(any("queries-exhausted" in text for text in progress))
        self.assertEqual(result["diagnostics"]["rounds"], RECALL_ROUNDS)
        self.assertEqual(result["status"], "queries-exhausted")
        self.assertEqual(budget.results, MAX_RECALL_RESULTS)
        self.assertEqual(budget.queries, RECALL_QUERIES)
        # Packing is still limited by the route's per-prompt evidence window.
        self.assertGreater(len(result["sources"]), 180)
        self.assertIn(f"receiptgroup{RECALL_QUERIES - 1} observation", result["text"])
        self.search.verify_sources(result["sources"])

    def test_expanded_span_is_exact_and_verifiable_after_model_switch(self):
        from motoko_core.context_limits import recall_limits
        text = "Synthetic original evidence. " * 900
        self.conv["messages"] = [{"role": "user", "content": text}]
        self.save()
        budget = RecallBudget(max_span_chars=recall_limits(262144)["max_span_chars"], max_result_tokens=50000)
        source = self.source(budget=budget)
        self.assertGreater(source["end"], 8192)
        self.assertEqual(source["content"], text)
        self.assertEqual(self.search.verify_sources([source])[0]["content"], text)
        with self.assertRaisesRegex(RecallStopped, "invalid-source-receipt"):
            self.search.verify_sources([dict(source, end=None)])

    def test_preview_off_and_zero_context_never_call_model(self):
        def forbidden(**kwargs):
            self.fail("preview called model")
        for options in ({"preview": True}, {"mode": "off"}, {"max_context_tokens": 0}):
            result = prepare_conversation_context(self.conv, "Mira", self.search, model_call=forbidden, **options)
            self.assertEqual(result["diagnostics"]["model_calls"], 0)
        self.assertEqual(result["status"], "context-budget-exhausted")
        self.assertEqual(result["text"], "")

    def test_calls_queries_input_output_results_are_cumulative(self):
        cases = [({"max_calls": 1}, "calls-exhausted"), ({"max_queries": 0}, "queries-exhausted"),
                 ({"max_input_tokens": 0}, "input-tokens-exhausted"),
                 ({"max_output_tokens": 10}, "output-tokens-exhausted"),
                 ({"max_results": 0}, "results-exhausted")]
        for kwargs, status in cases:
            with self.subTest(status=status):
                result = self.run_plans([self.plan("Mira"), self.plan()], budget=RecallBudget(**kwargs))
                self.assertEqual(result["status"], status)
                if status == "calls-exhausted":
                    self.assertTrue(result["sources"])
                    self.assertLessEqual(result["diagnostics"]["model_calls"], kwargs["max_calls"])
                else:
                    self.assertEqual(result["sources"], [])

    def test_deadline_and_external_cancel_are_visible_during_blocking_call(self):
        for external in (False, True):
            event = threading.Event()
            budget = RecallBudget(max_seconds=1 if external else .08, cancel_event=event)
            if external:
                timer = threading.Timer(.03, event.set)
                timer.start()
                self.addCleanup(timer.cancel)
            def blocked(**kwargs):
                self.assertGreater(kwargs["budget"].remaining_seconds(), 0)
                self.assertTrue(kwargs["budget"].cancel_event.wait(.3))
                raise RuntimeError("__motoko_stopped__")
            started = time.monotonic()
            result = prepare_conversation_context(self.conv, "Mira", self.search, model_call=blocked, budget=budget)
            self.assertLess(time.monotonic() - started, .5)
            self.assertEqual(result["status"], "cancelled" if external else "deadline-exhausted")

    def test_source_changes_during_model_call_clear_notes_and_evidence(self):
        self.note()
        calls = 0
        def mutate(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return self.plan("Mira")
            self.conv["messages"][0]["content"] = self.conv["messages"][0]["content"].replace("week", "year")
            self.save()
            return self.plan()
        result = prepare_conversation_context(self.conv, "Mira", self.search, model_call=mutate)
        self.assertEqual(result["status"], "source-or-scope-changed")
        self.assertEqual(result["text"], "")
        self.assertEqual(result["sources"], [])

    def test_clipped_evidence_receipts_match_only_actual_packed_spans(self):
        self.conv["messages"][0]["content"] = "Mira " + "a precise long quote with café details. " * 180
        self.save()
        self.index()
        result = self.run_plans([self.plan("Mira precise café"), self.plan()], max_context_tokens=240)
        self.assertEqual(result["status"], "sufficient")
        self.assertLessEqual(estimate_tokens(result["text"]), 240)
        self.assertEqual(len(result["sources"]), 1)
        receipt = result["sources"][0]
        raw = self.source(start=receipt["start"], end=receipt["end"])
        self.assertIn(raw["content"], result["text"])
        self.assertEqual(receipt["span_sha256"], raw["span_sha256"])
        self.assertLess(receipt["end"], len(self.conv["messages"][0]["content"]))

    def test_tools_read_expand_and_unsupported_effects(self):
        mid = self.conv["messages"][2]["message_id"]
        plans = [{"decision": "need_more_context", "actions": [{"tool": "history.read", "conversation_id": "test", "message_id": mid}]},
                 {"decision": "need_more_context", "actions": [{"tool": "history.expand_neighbors", "conversation_id": "test", "message_id": mid}]},
                 {"decision": "sufficient", "actions": []}]
        result = self.run_plans(plans, mode="tools")
        self.assertEqual(result["status"], "sufficient")
        ids = [row["message_id"] for row in result["sources"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("not independently verified fact", result["text"])
        for tool in ("shell", "notes.write", [], None):
            with self.subTest(tool=tool), self.assertRaises(RecallStopped):
                normalize_plan({"decision": "need_more_context", "actions": [{"tool": tool}]}, "tools")

    def test_tool_schema_rejects_observed_superset_action_before_execution(self):
        for value in (1, "true", [], None):
            with self.subTest(include_images=value), self.assertRaises(RecallStopped):
                normalize_plan({"decision": "need_more_context", "actions": [{"tool": "history.read",
                    "conversation_id": "test", "message_id": "observed", "include_images": value}]}, "tools")
        invalid_action = {"tool": "history.search", "message_id": ">=6000", "start": 1, "end": 100, "radius": 1}
        variants = plan_schema("tools", known_window_ids=set())["properties"]["actions"]["items"]["oneOf"]
        selected = next(row for row in variants if row.get("properties", {}).get("tool", {}).get("const") == invalid_action["tool"])
        self.assertEqual(set(selected["required"]) - invalid_action.keys(), {"query", "scope"})
        self.assertFalse(selected["additionalProperties"])
        self.assertEqual(invalid_action.keys() - selected["properties"].keys(), {"message_id", "start", "end", "radius"})
        self.assertNotIn("window_id", selected["properties"])
        for tool, required in (("history.read", {"tool", "conversation_id", "message_id"}),
                               ("history.expand_neighbors", {"tool", "conversation_id", "message_id"}),
                               ("notes.read", {"tool"})):
            branch = next(row for row in variants if row.get("properties", {}).get("tool", {}).get("const") == tool)
            self.assertEqual(set(branch["required"]), required)
            self.assertNotIn("scope", branch["properties"])
        result = self.run_plans([{"decision": "need_more_context", "actions": [invalid_action]}], mode="tools")
        self.assertEqual(result["status"], "invalid-plan")
        self.assertEqual(result["diagnostics"]["queries"], 0)

    def test_timeline_union_keeps_scope_and_tool_constraints_in_every_alternative(self):
        variants = plan_schema("tools", known_window_ids=set())["properties"]["actions"]["items"]["oneOf"]
        timeline = next(row for row in variants if "anyOf" in row)
        self.assertEqual(set(timeline), {"anyOf"})
        for alternative in timeline["anyOf"]:
            self.assertFalse(alternative["additionalProperties"])
            self.assertTrue({"tool", "query", "scope"} <= set(alternative["required"]))
            properties = alternative["properties"]
            self.assertEqual(properties["tool"], {"const": "timeline.search"})
            self.assertEqual(properties["scope"]["enum"], ["current_conversation", "allowed_conversations"])
            self.assertNotIn("message_id", properties)
            if properties["query"].get("const") == "":
                self.assertTrue(set(alternative["required"]) & {"after_time", "before_time", "after_ordinal", "before_ordinal"})
            else:
                self.assertEqual(properties["query"]["minLength"], 1)

    def test_duplicate_search_cannot_spin(self):
        normal = self.run_plans([self.plan("Mira"), self.plan("Mira")])
        self.assertEqual(normal["diagnostics"]["plan_repairs"], 0)
        self.assertEqual(len(self.requests), 2)
        result = self.run_plans([self.plan("Mira"), self.plan("Mira"), self.plan("Mira")], repair_repeated_plans=True)
        self.assertEqual(result["status"], "repeated-plan")
        self.assertEqual(result["diagnostics"]["queries"], 1)
        self.assertEqual(result["diagnostics"]["plan_repairs"], 1)
        self.assertEqual(len(self.requests), 3)

    def test_repeated_plan_has_one_observable_repair_within_existing_caps(self):
        result = self.run_plans([self.plan("nonexistent"), self.plan("nonexistent"),
                                 self.plan("travelling"), self.plan()], budget=RecallBudget(max_calls=4), repair_repeated_plans=True)
        self.assertEqual(result["status"], "sufficient")
        self.assertIn("travelling", result["text"])
        self.assertNotIn("planning_feedback", json.loads(self.requests[0]["messages"][1]["content"]))
        self.assertEqual(json.loads(self.requests[2]["messages"][1]["content"])["planning_feedback"]["reason"],
                         "all-actions-already-executed")
        self.assertEqual(result["diagnostics"]["queries"], 2)
        self.assertLessEqual(result["diagnostics"]["model_calls"], 4)
        self.assertLessEqual(result["diagnostics"]["rounds"], 4)
        limited = self.run_plans([self.plan("nonexistent"), self.plan("nonexistent")], budget=RecallBudget(max_calls=2), repair_repeated_plans=True)
        self.assertEqual(limited["status"], "repeated-plan")
        self.assertEqual(limited["diagnostics"]["plan_repairs"], 0)

    def test_partial_repetition_feedback_preserves_new_evidence(self):
        partial = self.plan("nonexistent")
        partial["queries"].extend(self.plan("travelling")["queries"])
        result = self.run_plans([self.plan("nonexistent"), partial, self.plan()], repair_repeated_plans=True)
        payload = json.loads(self.requests[2]["messages"][1]["content"])
        self.assertEqual(payload["planning_feedback"]["reason"], "repeated-actions-skipped")
        self.assertEqual(payload["planning_feedback"]["new_operations"], 1)
        self.assertIn("travelling", payload["raw_evidence"])
        self.assertEqual(result["diagnostics"]["queries"], 2)

    def test_incomplete_index_cannot_turn_empty_search_into_confident_absence(self):
        path = pathlib.Path(self.temp.name) / "unindexed.json"
        conv = {"id": "unindexed", "messages": [{"role": "user", "content": "A rare decisive event."}]}
        archive.save_history_snapshot(conv, path, updated="synthetic")
        search = HistorySearch({"unindexed": path}, authorized=lambda: {"unindexed"})
        requests = []
        plans = iter([self.plan("rare decisive"), self.plan()])
        def model(**kwargs):
            requests.append(kwargs)
            return next(plans)
        result = prepare_conversation_context(conv, "What happened?", search, model_call=model)
        self.assertEqual(result["status"], "history-incomplete")
        self.assertEqual(result["diagnostics"]["search_coverage"]["incomplete_indexes"], 1)
        self.assertIn('"incomplete_indexes": 1', requests[1]["messages"][1]["content"])
        self.assertNotIn("rare decisive", json.dumps(result["diagnostics"]))

    def test_partial_source_overlap_is_deduplicated_with_exact_receipt(self):
        mid = self.conv["messages"][0]["message_id"]
        first = {"tool": "history.read", "conversation_id": "test", "message_id": mid, "start": 0, "end": 30}
        second = dict(first, start=20, end=44)
        plans = [{"decision": "need_more_context", "actions": [first, second]},
                 {"decision": "sufficient", "actions": []}]
        result = self.run_plans(plans, mode="tools")
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["start"], 0)
        self.assertEqual(result["sources"][0]["end"], 44)

    def test_note_metadata_and_receipt_forgery_fail_without_mutation(self):
        original = copy.deepcopy(self.conv)
        for changed in (dict(self.source(), end=9000), dict(self.source(), start=-1),
                        dict(self.source(), content_sha256="f" * 64), dict(self.source(), role="assistant")):
            with self.subTest(changed=changed), self.assertRaises((WorkingNoteError, RecallStopped)):
                add_working_note(self.conv, kind="user_statement", text="Unsupported change.",
                                 sources=[changed], search=self.search, reviewed=True)
            self.assertEqual(self.conv, original)
        self.note()
        self.conv["working_notes"]["items"][0]["confirmed_at"] = "x" * 5000
        with self.assertRaises(WorkingNoteError):
            render_working_notes(self.conv, self.search)

    def test_explicit_cross_conversation_note_stays_derived_and_revocable(self):
        other_path = pathlib.Path(self.temp.name) / "other.json"
        other = {"id": "other", "messages": [{"role": "assistant", "content": "It might be an accident."}]}
        archive.save_history_snapshot(other, other_path, updated="synthetic")
        self.allowed.add("other")
        search = HistorySearch({"test": self.path, "other": other_path}, authorized=lambda: self.allowed)
        source = search.read("other", other["messages"][0]["message_id"])
        add_working_note(self.conv, kind="assistant_hypothesis", text="An accident remains only a possibility.",
                         author="assistant", sources=[source], search=search, reviewed=True)
        result = render_working_notes(self.conv, search)
        self.assertIn("assistant_hypothesis", result["text"])
        self.assertEqual(result["sources"][0]["kind"], "working-note")
        self.allowed.remove("other")
        self.assertEqual(render_working_notes(self.conv, search)["text"], "")

    def test_timeout_does_not_return_previously_validated_notes(self):
        self.note()
        def timeout(**kwargs):
            raise TimeoutError("private model endpoint details")
        result = prepare_conversation_context(self.conv, "Mira", self.search, model_call=timeout)
        self.assertEqual(result["status"], "model-timeout")
        self.assertEqual(result["text"], "")
        self.assertNotIn("private model", json.dumps(result))

    def test_notes_dont_consume_raw_receipts_when_note_does_not_fit(self):
        self.note()
        result = render_working_notes(self.conv, self.search, max_tokens=1)
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["text"], "")

    def test_timeline_tool_accepts_date_filter_and_no_keywords(self):
        plans = [{"decision": "need_more_context", "actions": [{"tool": "timeline.search", "query": "",
                  "scope": "current_conversation", "after_time": "2026-03-01", "before_time": "2026-03-30"}]},
                 {"decision": "sufficient", "actions": []}]
        result = self.run_plans(plans, mode="tools")
        self.assertEqual(result["status"], "sufficient")
        self.assertIn("clarified", result["text"])

    def test_allowed_conversation_scope_maps_to_authorized_search(self):
        other_path = pathlib.Path(self.temp.name) / "other.json"
        other = {"id": "other", "messages": [{"role": "user", "content": "The rare snowdrop arrangement was cancelled."}]}
        archive.save_history_snapshot(other, other_path, updated="synthetic")
        maintain_history_search(other_path)
        self.allowed.add("other")
        search = HistorySearch({"test": self.path, "other": other_path}, authorized=lambda: self.allowed)
        plans = iter([{"decision": "need_more_context", "queries": [{"query": "snowdrop", "scope": "allowed_conversations"}]}, self.plan()])
        result = prepare_conversation_context(self.conv, "What about snowdrop?", search, model_call=lambda **kw: next(plans))
        self.assertEqual(result["status"], "sufficient")
        self.assertTrue(result["sources"])
        self.assertEqual({row["conversation_id"] for row in result["sources"]}, {"other"})
        self.allowed.remove("other")
        plans = iter([{"decision": "need_more_context", "queries": [{"query": "snowdrop", "scope": "allowed_conversations"}]}, self.plan()])
        result = prepare_conversation_context(self.conv, "What about snowdrop?", search, model_call=lambda **kw: next(plans))
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
