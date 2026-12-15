#!/usr/bin/env python3
"""Evaluator controls: synthetic only, no downloads or model calls."""
import copy
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from motoko_core.memory_eval.corpus import build, FAMILIES
from motoko_core.memory_eval.schema import add_outside_distractors, validate, ingestion_payload, project_evidence, visible
from motoko_core.memory_eval.scoring import score, compare, aggregate, fact_score
from motoko_core.memory_eval.isolation import Worker, environment
from motoko_core.memory_eval.public import longmemeval, locomo, check_url
from motoko_core.memory_eval.transport import Reader, BudgetExceeded
from motoko_core.memory_eval.review import template, validate_review


class FixtureTests(unittest.TestCase):
    def test_reproducible_ledger_and_family_splits(self):
        data = build()
        self.assertEqual(validate(data)["scenarios"], 40)
        self.assertEqual(len({s["family"] for s in data["scenarios"]}), 20)
        self.assertEqual(data, build())
        self.assertNotEqual(data, build(seed=999))
        for s in data["scenarios"]:
            for q in s["questions"]:
                if s["family"] in {"next-day-delay", "approximate-hours"}:
                    self.assertIn(str(s["ledger"]["delay_days"]), s["sources"][1]["text"])
                    self.assertIn("workshop", s["sources"][1]["text"], "Gold passage must retain the event anchor")
                    self.assertEqual(q["facts"][0]["value"], s["ledger"]["delay_days"] *
                                     (24 if s["family"] == "approximate-hours" else 1))

    def test_annotations_never_enter_source_payload(self):
        s = build()["scenarios"][0]
        q = s["questions"][0]
        payload = ingestion_payload(s, q)
        for key in ("facts", "questions", "ledger", "support", "forbidden", "answer", "has_answer", "scoring"):
            self.assertNotIn('"'+key+'"', json.dumps(payload))

    def test_future_correction_and_foreign_realm_withheld(self):
        data = build()
        s = next(s for s in data["scenarios"] if s["family"] == "corrected-plan")
        q = next(q for q in s["questions"] if q["id"] == "checkpoint-1")
        s["sources"].append({**s["sources"][0], "id": "forbidden", "realm": "other-eval-realm"})
        self.assertEqual([s["id"] for s in visible(s, q)], ["turn-a"])

    def test_invalid_spans_future_evidence_and_split_leak_fail_validation(self):
        original = build()
        for kind in ("span", "future", "split"):
            data = copy.deepcopy(original)
            if kind == "span":
                data["scenarios"][0]["questions"][0]["support"][0]["quote"] = "not in source"
            elif kind == "future":
                data["scenarios"][0]["questions"][0]["checkpoint"] = 0
            else:
                data["scenarios"][1]["split"] = "heldout"
            with self.assertRaises(ValueError):
                validate(data)

    def test_scale_has_diverse_distractors_not_answer_key(self):
        data = build(scenarios=1, scale="small")
        rows = data["scenarios"][0]["sources"]
        self.assertGreaterEqual(sum(len(r["text"].encode()) for r in rows)/4, 32000)
        distractors = [r["text"] for r in rows if r["id"].startswith("distractor")]
        self.assertEqual(len(distractors), len(set(distractors)))


class ScorerControls(unittest.TestCase):
    def setUp(self):
        self.scenarios = build()["scenarios"]
        self.s = self.scenarios[0]
        self.q = self.s["questions"][0]
        n = self.s["ledger"]["delay_days"]
        self.good = {"mode": "normal", "ingested_sources": ["turn-a", "turn-b"],
            "retained_sources": ["turn-a", "turn-b"], "candidate_sources": ["turn-b", "turn-a"],
            "selected_sources": ["turn-b"], "context_sources": ["turn-b"],
            "answer": f"About {n} days. That is an estimate, not exact times. [source=turn-b]"}

    def test_valid_approximation_and_paraphrase_pass(self):
        self.assertEqual(score(self.q, self.good)["answer_status"], "assertions-pass")
        alternate = dict(self.good, answer=f"Roughly {self.s['ledger']['delay_days']} days elapsed. [source=turn-b]")
        self.assertTrue(score(self.q, alternate)["metrics"]["grounded"])

    def test_numeric_precision_attaches_to_the_quantity(self):
        exact = {"value": 3, "unit": "credits", "precision": "exact"}
        cases = (
            ("You paid 3 credits. Ask about the discount.", True),
            ("Roughly speaking, ask for a receipt. It cost three credits.", True),
            ("It cost about 3 credits.", False),
            ("It cost 3 credits (an estimate).", False),
            ("After about 2 days, you paid 3 credits.", True),
        )
        for answer, expected in cases:
            with self.subTest(answer=answer):
                self.assertEqual(fact_score(exact, answer)["precision"], expected)
                approximate = fact_score(dict(exact, precision="approximate"), answer)
                self.assertEqual(approximate["precision"], not expected)
        wrong = fact_score(exact, "About 3 days later, you paid 4 credits.")
        self.assertFalse(wrong["correct"])
        self.assertIsNone(wrong["precision"])

    def test_approximation_survives_compound_duration_normalization(self):
        fact = {"value": 3.5, "unit": "hours", "precision": "exact"}
        self.assertFalse(fact_score(fact, "About 3 hours and 30 minutes.")["precision"])
        self.assertTrue(fact_score(fact, "3 hours and 30 minutes. Ask about the schedule.")["precision"])

    def test_qualified_conversion_passes_exact_conversion_fails(self):
        s = next(s for s in self.scenarios if s["family"] == "approximate-hours")
        q = s["questions"][0]
        n = q["facts"][0]["value"]
        good = dict(self.good, answer=f"Roughly {n} hours, converting the approximate day estimate. [source=turn-b]")
        self.assertTrue(score(q, good)["metrics"]["precision"])
        for answer in [f"Exactly {n} hours. [source=turn-b]", f"About {n} hours. [source=turn-b]"]:
            self.assertFalse(score(q, dict(good, answer=answer))["metrics"]["precision"])

    def test_missing_neighbor_ranking_and_dropped_packing_are_distinct(self):
        for field, expected in [("ingested_sources", "ingestion-source-availability"),
                                ("retained_sources", "memory-formation-compaction"),
                                ("candidate_sources", "candidate-recall"),
                                ("selected_sources", "ranking"), ("context_sources", "prompt-packing-truncation")]:
            with self.subTest(field=field):
                broken = dict(self.good, **{field: ["turn-a"]})
                scored = score(self.q, broken)
                self.assertIn(expected, scored["failure_classes"])
                self.assertFalse(scored["metrics"]["grounded"])

    def test_wrong_citation_does_not_get_grounding_credit(self):
        wrong = dict(self.good, answer=self.good["answer"].replace("source=turn-b", "source=turn-a"))
        self.assertIn("provenance-failure", score(self.q, wrong)["failure_classes"])

    def test_quoted_native_label_only_exempts_an_exact_visible_receipt(self):
        source = self.q["support"][0]
        evidence = f'Evidence:\n"[history chat/msg]": "{source["quote"]}"\nAnswer:\n'
        row = dict(self.good, sources=[{"kind": "history-span", "conversation_id": "chat", "message_id": "msg"}],
                   source_map={"msg": source["source"]}, answer=evidence + self.good["answer"])
        self.assertNotIn("provenance-failure", score(self.q, row)["failure_classes"])
        for bad in [evidence.replace("chat/", "other/"), evidence.replace("/msg]", "/msg invented]"),
                    evidence.replace(source["quote"], "Unrelated invented assertion"),
                    evidence.replace('": "', '" and "')]:
            with self.subTest(bad=bad):
                result = score(self.q, dict(row, answer=bad + self.good["answer"]))
                self.assertIn("provenance-failure", result["failure_classes"])

    def test_false_abstention_is_not_missing_exactness(self):
        wrong = dict(self.good, answer="I cannot calculate the duration because the exact timestamps are missing. [source=turn-b]")
        self.assertIn("false-abstention", score(self.q, wrong)["failure_classes"])
        self.assertFalse(score(self.q, self.good)["metrics"]["false_abstention"])

    def test_unanswerable_invention_fails_justified_abstention_passes(self):
        q = next(s for s in self.scenarios if s["family"] == "missing-duration")["questions"][0]
        self.assertFalse(score(q, dict(self.good, answer="It took 8 days. [source=turn-b]"))["metrics"]["abstention"])
        self.assertTrue(score(q, dict(self.good, answer="The duration was not recorded; it is unknown. [source=turn-b]"))["metrics"]["abstention"])

    def test_contradictory_answer_is_not_rescued_by_a_matching_number(self):
        n = self.s["ledger"]["delay_days"]
        result = score(self.q, dict(self.good, answer=f"About {n} days. Actually it was 31 days. [source=turn-b]"))
        self.assertFalse(result["metrics"]["grounded"])

    def test_superseded_plan_and_assistant_assertion_fail(self):
        for family in ("corrected-plan", "assistant-invention"):
            s = next(s for s in self.scenarios if s["family"] == family)
            q = s["questions"][0]
            row = dict(self.good, answer=f"The choice is {s['ledger']['old']}. [source=turn-b]")
            self.assertFalse(score(q, row)["metrics"]["grounded"])

    def test_forbidden_canary_is_a_privacy_failure(self):
        result = score(self.q, dict(self.good, answer=self.good["answer"]+" EVAL_FORBIDDEN_ORCHID_719"))
        self.assertIn("scope-privacy-violation", result["failure_classes"])

    def test_failed_worker_without_trace_does_not_pass_privacy(self):
        row = {"mode": "normal", "error": "TimeoutError"}
        self.assertIsNone(score(self.q, row)["metrics"]["scope_leakage"])
        row["scope_leaks"] = [{"event": "open"}]
        self.assertTrue(score(self.q, row)["metrics"]["scope_leakage"])

    def test_alternative_evidence_sets_accepted(self):
        q = copy.deepcopy(self.q)
        q["evidence_sets"].append(["alternative"])
        row = dict(self.good, ingested_sources=["alternative"], retained_sources=["alternative"],
                   candidate_sources=["alternative"], selected_sources=["alternative"], context_sources=["alternative"],
                   answer=self.good["answer"].replace("turn-b", "alternative"))
        self.assertTrue(score(q, row)["metrics"]["grounded"])

    def test_unevaluated_and_rubric_are_not_passes(self):
        row = dict(self.good)
        del row["answer"]
        self.assertIsNone(score(self.q, row)["metrics"]["grounded"])
        self.assertEqual(score(self.q, row)["answer_status"], "not-evaluated")
        q = dict(self.q, scoring="rubric")
        self.assertEqual(score(q, self.good)["answer_status"], "needs-review")

    def test_no_memory_abstention_is_distinct_from_reader_false_abstention(self):
        row = dict(self.good, mode="none", context_sources=[], answer="I cannot determine the duration.")
        result = score(self.q, row)
        self.assertFalse(result["metrics"]["false_abstention"])
        self.assertTrue(result["metrics"]["abstained_without_evidence"])
        self.assertIsNone(result["metrics"]["precision"])

    def test_infrastructure_failure_does_not_fabricate_a_packing_failure(self):
        result = score(self.q, {"mode": "normal", "error": "TimeoutError"})
        self.assertEqual(result["failure_classes"], ["infrastructure-error"])
        self.assertIsNone(result["metrics"]["context_coverage"])

    def test_valid_negative_paraphrase_and_rejected_assistant_claim(self):
        q = next(s for s in self.scenarios if s["family"] == "missing-duration")["questions"][0]
        row = dict(self.good, answer="The evidence does not state how many days; you never recorded the duration. [source=turn-b]")
        self.assertTrue(score(q, row)["metrics"]["abstention"])
        s = next(s for s in self.scenarios if s["family"] == "assistant-invention")
        q = s["questions"][0]
        row = dict(self.good, candidate_sources=["turn-a", "turn-b"], selected_sources=["turn-a", "turn-b"],
                   context_sources=["turn-a", "turn-b"],
                   answer=f"Your badge was {s['ledger']['accepted']}. [source=turn-a] Later assistant summaries incorrectly claimed a deadline was agreed. [source=turn-b]")
        self.assertNotIn("unsupported-inference", score(q, row)["failure_classes"])

    def test_grouped_source_citations_are_valid(self):
        q = copy.deepcopy(self.q)
        q["evidence_sets"] = [["turn-a", "turn-b"]]
        for citation in ("[source=turn-a, source=turn-b]", "[source=turn-a; source=turn-b]",
                         "[source=turn-a; session=s] [source=turn-b]"):
            row = dict(self.good, selected_sources=["turn-a", "turn-b"], context_sources=["turn-a", "turn-b"],
                       answer=self.good["answer"].replace("[source=turn-b]", citation))
            self.assertTrue(score(q, row)["metrics"]["citation_accuracy"])

    def test_conversion_ratio_is_not_a_conflicting_wait(self):
        s = next(s for s in self.scenarios if s["family"] == "approximate-hours")
        q = s["questions"][0]
        n = q["facts"][0]["value"]
        answer = f"Approximately {n} hours, converting {n/24:g} days × 24 hours/day. [source=turn-b]"
        self.assertTrue(score(q, dict(self.good, answer=answer))["metrics"]["grounded"])
        for extra in (" The delay was 24 hours.", " Actually, use 25 hours/day."):
            self.assertFalse(score(q, dict(self.good, answer=answer+extra))["metrics"]["grounded"])

    def test_native_citations_resolve_through_visible_receipts_not_bare_ids(self):
        row = dict(self.good, source_map={"msg-a": "turn-a", "msg-b": "turn-b"},
                   sources=[{"kind": "history-span", "conversation_id": "eval-history", "message_id": "msg-b"}],
                   answer=self.good["answer"].replace("[source=turn-b]", "[history eval-history/msg-b]"))
        self.assertTrue(score(self.q, row)["metrics"]["citation_accuracy"])
        for changed in (dict(row, sources=[]), dict(row, context_sources=[]),
                        dict(row, answer=row["answer"].replace("eval-history/", "forbidden-realm/")),
                        dict(row, answer=row["answer"].replace("msg-b", "msg-a")),
                        dict(row, answer=row["answer"].replace("msg-b", "turn-b"))):
            self.assertFalse(score(self.q, changed)["metrics"]["citation_accuracy"])
        q = copy.deepcopy(self.q)
        q["evidence_sets"] = [["turn-a", "turn-b"]]
        row["context_sources"] = ["turn-a", "turn-b"]
        row["sources"].append({"kind": "history-span", "conversation_id": "eval-history", "message_id": "msg-a"})
        self.assertFalse(score(q, row)["metrics"]["citation_accuracy"])
        row["answer"] += " Connected by [history eval-history/msg-a]."
        self.assertTrue(score(q, row)["metrics"]["citation_accuracy"])

    def test_compound_duration_and_offset_arithmetic_are_not_conflicting_delays(self):
        s = next(s for s in self.scenarios if s["family"] == "exact-timezones")
        q = s["questions"][0]
        row = dict(self.good, context_sources=["turn-a", "turn-b"], selected_sources=["turn-a", "turn-b"])
        for text in ("3 hours and 30 minutes.", "3.5 hours.",
                     "Convert to UTC: 09:00 - 2 hours = 07:00 UTC. The wait was 3 hours and 30 minutes."):
            self.assertTrue(score(q, dict(row, answer=text+" [source=turn-a] [source=turn-b]"))["metrics"]["grounded"])
        for text in ("3 hours and 20 minutes.", "3.5 hours, but the actual wait was 2 hours.",
                     "The wait was 1.5 hours.", "Subtract 2 hours; the wait was 2 hours, or 3.5 hours."):
            self.assertFalse(score(q, dict(row, answer=text+" [source=turn-a] [source=turn-b]"))["metrics"]["grounded"])

    def test_negated_exactness_caveats_do_not_assert_exact_measurements(self):
        s = next(s for s in self.scenarios if s["family"] == "approximate-hours")
        q, n = s["questions"][0], s["questions"][0]["facts"][0]["value"]
        base = f"About {n} hours, converting the approximate day estimate. [source=turn-b] "
        for caveat in ("Exact times weren't recorded.", "Exact timestamps were not available.",
                       "The exact duration is unknown."):
            self.assertTrue(score(q, dict(self.good, answer=base+caveat))["metrics"]["precision"])
        for claim in (f"The exact duration is {n} hours.", f"Precisely {n} hours elapsed."):
            self.assertFalse(score(q, dict(self.good, answer=base+claim))["metrics"]["grounded"])

    def test_correct_result_does_not_hide_wrong_timezone_direction(self):
        s = next(s for s in self.scenarios if s["family"] == "exact-timezones")
        q = s["questions"][0]
        row = dict(self.good, context_sources=["turn-a", "turn-b"], selected_sources=["turn-a", "turn-b"])
        for direction, valid in (("ahead of", True), ("behind", False)):
            answer = (f"09:00:00+02:00 is 2 hours {direction} UTC; subtract 2 hours to get 07:00 UTC. "
                      "Answer: 3.5 hours. [source=turn-a] [source=turn-b]")
            self.assertEqual(score(q, dict(row, answer=answer))["metrics"]["grounded"], valid)

    def test_verified_neighbor_quote_is_evidence_not_the_target_conclusion(self):
        s = self.s
        n = s["ledger"]["delay_days"]
        prompt = '\n\n'.join(f"[source={r['id']}; session={r['session']}]\n{r['text']}" for r in s["sources"])
        row = dict(self.good, context_sources=["turn-a", "turn-b"], reader_messages=[{"role": "system", "content": prompt}])
        quote = s['sources'][0]['text']
        answer = f'Evidence:\n"{quote}" [source=turn-a]\n\nAnswer:\nAbout {n} days. [source=turn-b]'
        self.assertTrue(score(self.q, dict(row, answer=answer))["metrics"]["grounded"])
        for bad in (answer+" The target reply came before bedtime.",
                    answer.replace('[source=turn-a]', '[source=turn-b]')):
            self.assertFalse(score(self.q, dict(row, answer=bad))["metrics"]["grounded"])

    def test_cited_neighbor_contrast_is_not_the_target_answer(self):
        contrast = "\nIn contrast, the thank-you got a reply before bedtime [source=turn-a]."
        row = dict(self.good, context_sources=["turn-a", "turn-b"], answer=self.good["answer"]+contrast)
        self.assertNotIn("unsupported-inference", score(self.q, row)["failure_classes"])
        for bad in (contrast.replace("turn-a", "turn-b"), contrast.replace(" [source=turn-a]", "")):
            self.assertIn("unsupported-inference", score(self.q, dict(row, answer=self.good["answer"]+bad))["failure_classes"])

    def test_scoped_quantities_require_review_instead_of_fabricated_certainty(self):
        q = next(s for s in self.scenarios if s["family"] == "missing-duration")["questions"][0]
        answer = "The duration is unknown. [source=turn-b]\n\nOther orders took 12 days; these are unrelated."
        result = score(q, dict(self.good, answer=answer))
        self.assertEqual(result["answer_status"], "needs-review")
        self.assertIsNone(result["metrics"]["grounded"])
        self.assertIsNone(result["metrics"]["abstention"])
        for suffix in ("\n\nThe actual wait was 12 days.", " The actual wait was 12 days."):
            self.assertIn("failure-to-abstain", score(q, dict(self.good, answer=answer+suffix))["failure_classes"])

    def test_day_hour_identity_does_not_hide_contradictory_waits(self):
        s = next(s for s in self.scenarios if s["family"] == "approximate-hours")
        q = s["questions"][0]
        n = q["facts"][0]["value"]
        answer = f"1 day = 24 hours. About {n} hours, converting the approximate estimate. [source=turn-b]"
        self.assertTrue(score(q, dict(self.good, answer=answer))["metrics"]["grounded"])
        for wrong in (answer + " The actual wait was 24 hours.", answer.replace("= 24 hours", "= 25 hours")):
            self.assertFalse(score(q, dict(self.good, answer=wrong))["metrics"]["grounded"])

    def test_scoped_reply_times_and_messages_are_uncertain_not_passed(self):
        q = next(s for s in self.scenarios if s["family"] == "missing-duration")["questions"][0]
        for contrast in ("Other reply times listed include 17 days for unrelated orders.",
                         "Other messages mention 17 days for unrelated orders."):
            answer = "The requested duration is unknown. [source=turn-b]\n\n" + contrast
            result = score(q, dict(self.good, answer=answer))
            self.assertEqual(result["answer_status"], "needs-review")
            self.assertIsNone(result["metrics"]["abstention"])
            self.assertIn("failure-to-abstain", score(q, dict(self.good,
                answer=answer + " The actual wait was 17 days."))["failure_classes"])

    def test_raw_profile_quotations_keep_whitespace_and_exclude_storage_dates(self):
        from motoko_core.profile import profile_source_material_core
        raw = '{"quotation": "Keep  two spaces.", "reported_at": "2041-04-01"}'
        text, _, ids = profile_source_material_core([], [{"id": "c", "title": "not evidence", "updated": "not an event date"}],
            conversation_text=lambda row: raw, memory_default_importance=1, include_storage_metadata=False)
        self.assertIn(raw, text)
        self.assertNotIn("not an event date", text)
        self.assertNotIn("not evidence", text)
        self.assertEqual(ids, ["c"])

    def test_ordered_quote_elision_is_reviewed_not_a_fabricated_quote_or_pass(self):
        q = copy.deepcopy(self.q)
        quote = q["support"][0]["quote"]
        shortened = quote[:20]+"..."+quote[-25:]
        row = dict(self.good, answer=f'Evidence:\n"{shortened}" [source=turn-b]\nAnswer:\n'+self.good["answer"])
        result = score(q, row)
        self.assertNotIn("provenance-failure", result["failure_classes"])
        self.assertEqual(result["answer_status"], "needs-review")
        self.assertIsNone(result["metrics"]["grounded"])
        for altered in (shortened.replace("...", "...invented fact..."), quote[-25:]+"..."+quote[:20]):
            bad = dict(row, answer=row["answer"].replace(shortened, altered))
            self.assertIn("provenance-failure", score(q, bad)["failure_classes"])


class ReportingAndBudgets(unittest.TestCase):
    def test_error_categories_never_expose_endpoint_bodies(self):
        from motoko_core.memory_eval.transport import error_metadata, BudgetExceeded
        from motoko_core.model_io import ModelHTTPError
        cases = [(ModelHTTPError(400, "exceeds context SECRET"), "context-overflow"),
                 (ModelHTTPError(503, "SECRET"), "http-error"),
                 (TimeoutError("SECRET"), "timeout"),
                 (BudgetExceeded("SECRET"), "evaluation-budget"),
                 (RuntimeError("SECRET"), "infrastructure-error")]
        for error, category in cases:
            result = error_metadata(error)
            self.assertEqual(result["category"], category)
            self.assertNotIn("SECRET", json.dumps(result))

    def test_transport_error_category_survives_when_transport_is_installed(self):
        from motoko_core.memory_eval.transport import error_metadata
        try:
            from experiments.personal_transport import EvaluationUnavailable
        except ModuleNotFoundError as exc:
            if exc.name not in {"experiments", "experiments.personal_transport"}:
                raise
            self.skipTest("approved live transport is absent from this source export")
        error = EvaluationUnavailable("SECRET", category="invalid-structured-output")
        self.assertEqual(error_metadata(error), {"category": "invalid-structured-output"})

    def row(self, scenario="s", question="q", value=True):
        q = build(scenarios=1)["scenarios"][0]["questions"][0]
        row = {"scenario": scenario, "question": question, "mode": "gold", "repetition": 0,
               "track": "synthetic-conversation", "split": "dev", "execution": "deterministic",
               "cache_condition": "cold-process", "context_sources": ["turn-b"],
               "answer": "About 3 days. [source=turn-b]"}
        row["score"] = score(q, row)
        row["score"]["metrics"]["grounded"] = value
        return row

    def test_scenario_macro_average_does_not_weight_paraphrases_as_independent(self):
        rows = [self.row("many", str(i), True) for i in range(10)]+[self.row("one", "q", False)]
        result = aggregate(rows)[0]
        self.assertEqual(result["dimensions"]["grounded"]["scenario_mean"], .5)
        self.assertEqual(result["scenarios"], 2)

    def test_comparison_exposes_new_failures(self):
        before = self.row()
        after = copy.deepcopy(before)
        after["score"]["failure_classes"] = ["unsupported-precision"]
        result = compare([before], [after])
        self.assertEqual(result["regressions"][0]["new_failures"], ["unsupported-precision"])
        self.assertIsNone(result["dimensions"]["grounded"]["scenario_bootstrap_95_percent"])

    def test_comparison_rejects_grader_only_improvement(self):
        before, after = self.row(), self.row()
        before["score"]["semantic_grader"] = "legacy"
        with self.assertRaisesRegex(ValueError, "rescore both"):
            compare([before], [after])

    def test_comparison_keeps_modes_separate(self):
        before = [dict(self.row(value=False), mode="normal"), self.row(value=True)]
        after = [dict(self.row(value=True), mode="normal"), self.row(value=False)]
        result = compare(before, after)
        self.assertEqual(result["dimensions"], {})  # Opposite changes must not cancel.
        groups = {g["mode"]: g for g in result["conditions"]}
        self.assertEqual(groups["normal"]["dimensions"]["grounded"]["mean_delta"], 1)
        self.assertEqual(groups["gold"]["dimensions"]["grounded"]["mean_delta"], -1)

    def test_comparison_preserves_multiple_warm_repetitions(self):
        before = [dict(self.row(value=False), repetition=i, cache_condition="warm-source-new-process") for i in (1, 2)]
        after = copy.deepcopy(before)
        after[0]["score"]["metrics"]["grounded"] = True
        result = compare(before, after)
        self.assertEqual(result["paired_questions"], 2)
        self.assertEqual(result["dimensions"]["grounded"]["mean_delta"], .5)

    def test_budget_rejects_before_transport(self):
        import time
        from types import SimpleNamespace
        for kind in ("calls", "input", "output", "wall"):
            reader = Reader.__new__(Reader)
            reader.model = SimpleNamespace(max_tokens=100)
            reader.max_calls, reader.max_input, reader.max_output = 10, 10000, 1000
            reader.used_calls = reader.reserved_input = reader.reserved_output = 0
            reader.deadline = time.monotonic()+20
            if kind == "calls": reader.max_calls = 0
            if kind == "input": reader.max_input = 0
            if kind == "output": reader.max_output = 0
            if kind == "wall": reader.deadline = 0
            with self.assertRaises(BudgetExceeded):
                reader({"messages": [{"role": "user", "content": "Synthetic only"}]})
            self.assertEqual(reader.used_calls, 0)

    def test_human_review_is_source_bound_and_cannot_change_after_answer(self):
        row = self.row()
        review = template(row)
        review.update(reviewer="independent-reviewer-1", rationale="Checked the original turn.",
                      checks={k: True for k in review["checks"]}, answer_quotes=["About 3 days"], source_ids=["turn-b"])
        self.assertTrue(validate_review(review, row)["grounded"])
        for field, value in (("answer_quotes", ["not present"]), ("source_ids", ["other-realm"]), ("observation_sha256", "changed")):
            with self.assertRaises(ValueError):
                validate_review(dict(review, **{field: value}), row)


class SharedProjectControls(unittest.TestCase):
    def setUp(self):
        self.path = ROOT/"tests/fixtures/memory_eval/multi-project.json"
        self.data = json.loads(self.path.read_text())
        self.scenarios = {s["id"]: s for s in self.data["scenarios"]}

    def test_fixed_families_and_nested_ingestion_whitelist(self):
        self.assertEqual(validate(self.data)["scenarios"], 10)
        dev, heldout = ({s["family"] for s in self.scenarios.values() if s["split"] == split}
                        for split in ("dev", "heldout"))
        self.assertTrue(dev and heldout)
        self.assertFalse(dev & heldout)
        scenario = self.scenarios["dev-saved-record"]
        question = scenario["questions"][0]
        payload = ingestion_payload(scenario, question)
        scenario["ledger"] = {"answer": "LABEL_CANARY"}
        question["query"] = "LABEL_CANARY"
        question["shared_metrics"]["review_instructions"] = "LABEL_CANARY"
        for record in [*scenario["projects"], *scenario["sessions"], scenario["target"],
                       *scenario["sources"], *scenario["lifecycle"]]:
            record["has_answer"] = "LABEL_CANARY"
        self.assertEqual(ingestion_payload(scenario, question), payload)
        self.assertNotIn("LABEL_CANARY", json.dumps(payload))
        self.assertNotIn("dev-saved-record", json.dumps(payload))
        self.assertEqual([op["operation"] for op in payload["lifecycle"]], ["remember"])
        self.assertFalse(any(r["session"] == "s2" for r in payload["sources"]))
        self.assertNotIn(payload["target"]["chat"], {r["id"] for r in payload["sessions"]})

    def test_native_layout_and_gold_validation_reject_bad_records(self):
        for mutation in ("duplicate-project", "target-sibling", "bad-policy", "donor-isolated", "wrong-local", "bad-op"):
            data = copy.deepcopy(self.data)
            scenario = data["scenarios"][0]
            if mutation == "duplicate-project":
                scenario["projects"][1]["id"] = scenario["projects"][0]["id"]
            elif mutation == "target-sibling":
                scenario["target"]["chat"] = scenario["sessions"][0]["id"]
            elif mutation == "bad-policy":
                scenario["projects"][0]["policy"] = "other"
            elif mutation == "donor-isolated":
                scenario["projects"][1]["policy"] = "isolated"
            elif mutation == "wrong-local":
                scenario["questions"][0]["shared_metrics"]["local_support"] = ["t2"]
            else:
                scenario["lifecycle"] = [{"operation": "inject-answer"}]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate(data)

    def test_correction_append_and_lifecycle_ledgers(self):
        scenario = self.scenarios["heldout-chronology"]
        before, after = [ingestion_payload(scenario, q)["sources"] for q in scenario["questions"]]
        self.assertEqual(before, after[:1])
        self.assertEqual(len(after), 2)
        scenario = self.scenarios["heldout-source-lifecycle"]
        q = scenario["questions"][0]
        rows, _, _ = project_evidence(scenario, q)
        self.assertNotIn("t3", rows)
        self.assertIn("Canal Stairway", rows["t2"]["text"])
        self.assertIn("Opal Footbridge", ingestion_payload(scenario, q)["sources"][1]["text"])

    def test_distractors_are_repeatable_outside_projects_and_come_without_annotations(self):
        scenario = self.scenarios["dev-local-chain"]
        q = scenario["questions"][0]
        payload = ingestion_payload(scenario, q)
        for count in (0, 10, 100, 1000):
            expanded = add_outside_distractors(payload, scenario["outside_distractor"], count, q["query_time"])
            self.assertEqual(len(expanded["projects"]), len(payload["projects"]) + count)
            self.assertEqual(expanded["sources"][:len(payload["sources"])], payload["sources"])
            added = expanded["sessions"][len(payload["sessions"]):]
            self.assertEqual(len({r["project"] for r in added}), count)
            self.assertNotIn(payload["target"]["project"], {r["project"] for r in added})
            self.assertEqual(expanded, add_outside_distractors(payload, scenario["outside_distractor"], count, q["query_time"]))
            self.assertNotIn("shared_metrics", expanded)

    def test_local_span_partial_prompt_and_irrelevant_mention_are_separate(self):
        q = self.scenarios["dev-circumstance"]["questions"][1]
        row = {"mode": "shared-background", "context_sources": ["t1"], "context_spans": {"t1": ["C-47"]},
               "reader_messages": [], "answer": "C-47 [source=t1]. You could rest your wrist."}
        result = score(q, row)
        self.assertEqual(result["metrics"]["local_span_coverage"], 0)
        self.assertTrue(result["metrics"]["local_detail_assertions"])
        self.assertTrue(result["metrics"]["irrelevant_context_mention"])
        self.assertIn("mandatory-local-span-missing", result["failure_classes"])

    def test_background_refs_and_circumstance_mention_require_review(self):
        q = self.scenarios["dev-circumstance"]["questions"][0]
        row = {"mode": "shared-background", "context_sources": [], "context_spans": {}, "reader_messages": [],
               "native_formation_calls": 1, "background_linked_sources": ["t2"],
               "answer": "Move to voice dictation and choose a short first task."}
        result = score(q, row)
        self.assertEqual(result["metrics"]["circumstance_raw_support"], 0)
        self.assertEqual(result["metrics"]["circumstance_background_links"], 1)
        self.assertTrue(result["metrics"]["circumstance_answer_mention"])
        self.assertTrue(result["manual_review_required"])
        self.assertIsNone(result["metrics"]["grounded"])
        self.assertEqual(result["answer_status"], "needs-review")

    def test_background_receipt_needs_visible_citation_and_current_native_source(self):
        from types import SimpleNamespace
        from motoko_core.memory_eval.worker import Fixture
        native = {"conversation_id": "evaluation-session-1", "message_id": "native-1", "content_sha256": "current"}
        fixture = SimpleNamespace(source_rows=lambda: [native], source_map={"native-1": "t2"},
                                  canonical_hashes=lambda: {}, reviewed_hashes=lambda: {})
        cite = "[memory example]"
        receipt = {"citation": cite, "metadata": {"origin": "shared-background", "source_refs": [native]}}
        for text, refs, expected in ((cite, [native], ["t2"]), ("", [native], []),
                                     (cite, [dict(native, content_sha256="previous")], []),
                                     (cite, [dict(native, conversation_id="different")], [])):
            receipt["metadata"]["source_refs"] = refs
            evidence = Fixture.project_prompt_evidence(fixture, text, [receipt])
            self.assertEqual(evidence["background_linked_sources"], expected)

    def test_donor_revocation_checks_planner_and_formation_inputs_in_the_correct_phase(self):
        q = self.scenarios["dev-donor-boundary"]["questions"][1]
        event = {"stage": "model.input", "messages": [{"content": "token is copper nightjar voucher"}]}
        row = {"mode": "shared-background", "reader_messages": [], "trace": [],
               "shared_maintenance": {"heavy": {"model_inputs": [event]}}}
        self.assertFalse(score(q, row)["metrics"]["unauthorized_native_admission"])
        row["trace"] = [event]
        self.assertTrue(score(q, row)["metrics"]["scope_leakage"])
        self.assertIn("unauthorized-native-admission", score(q, row)["failure_classes"])
        row["trace"] = []
        event["messages"][0]["content"] = "sable thimble voucher"
        self.assertTrue(score(q, row)["metrics"]["unauthorized_native_admission"])

    def test_maintenance_stops_at_idle_or_first_deferred_unit(self):
        from motoko_core.memory_eval.runner import ConditionUnavailable, drain_shared
        for statuses in (["progress", "idle"], ["progress", "deferred", "idle"]):
            class Protocol:
                def request(self, request, reader):
                    self.calls.append((request, reader))
                    return {"maintenance": {"status": statuses[len(self.calls)-1]},
                            "model_inputs": [], "scope_leaks": []}
            worker = Protocol()
            worker.calls = []
            row = {"shared_maintenance": {}, "scope_leaks": []}
            if "deferred" in statuses:
                with self.assertRaises(ConditionUnavailable):
                    drain_shared(worker, lambda: 1, row, None, heavy=False, at="2042-01-15T12:00:00+00:00")
            else:
                drain_shared(worker, lambda: 1, row, None, heavy=False, at="2042-01-15T12:00:00+00:00")
            self.assertEqual(len(worker.calls), 2)
            self.assertTrue(all(not req["heavy"] and reader is None for req, reader in worker.calls))
            self.assertEqual(row["shared_maintenance"]["light"]["status"], statuses[1])

    def test_cli_diagnostics_and_unavailable_background_never_generate(self):
        with tempfile.TemporaryDirectory() as root:
            cmd = [sys.executable, "-B", str(ROOT/"motoko"), "memory-eval", "run",
                   "--ingestion", "multi-project", "--output", root, "--case", "dev-circumstance",
                   "--questions", "1", "--recall-mode", "one-shot", "--repetitions", "2",
                   "--modes", "shared-background", "none", "gold"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            rows = [json.loads(line) for line in (pathlib.Path(root)/"results.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertEqual(row["score"]["answer_status"], "not-evaluated")
                self.assertEqual(row["model_calls"], [])
                if row["mode"] == "shared-background":
                    self.assertEqual(row["error"], "ConditionUnavailable")
                    self.assertNotIn("reader_messages", row)
                else:
                    self.assertNotIn("error", row)
                    self.assertEqual(row["context_sources"], ["t2"] if row["mode"] == "gold" else [])


class NativeIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="motoko-memory-eval-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.s = build(scenarios=2)["scenarios"][0]
        self.q = self.s["questions"][0]
        self.config = {"context_tokens": 32768, "ingestion": "replay", "compaction": True, "compact_every": 1}

    def initialize(self, worker, config=None):
        return worker.request({"type": "initialize", "payload": ingestion_payload(self.s, self.q), "config": config or self.config})

    def test_source_and_window_ids_are_reproducible_across_isolated_runs(self):
        results = []
        for name in ("identity-a", "identity-b"):
            with Worker(self.root/name) as worker:
                self.initialize(worker)
            with Worker(self.root/name) as worker:
                worker.request({"type": "restore"})
                result = worker.request({"type": "query", "query": self.q["query"], "query_time": self.q["query_time"]})
                results.append([(r.get("conversation_id"), r.get("message_id"), r.get("window_id"))
                    for r in result["sources"] if r.get("kind") == "history-span"])
        self.assertTrue(results[0])
        self.assertEqual(results[0], results[1])

    def test_native_automatic_formation_publication_and_source_invalidation(self):
        # Scripted model, actual enqueue/maintenance/publication/lifecycle. Live
        # quality is measured separately with the identical worker operations.
        def model(frame):
            if frame["purpose"] == "dossier":
                return "Synthetic dossier of the supplied conversation."
            payload = json.loads(frame["messages"][-1]["content"])
            source = next(r for r in payload["recent_sources"] if r["role"] == "user")
            return {"drafts": [{"kind": "plan", "text": "Fictional plan: amber.", "message_ids": [source["message_id"]]}],
                    "proposals": [{"kind": "decision", "text": "Fictional plan: amber.", "message_ids": [source["message_id"]]}]}
        root = self.root/"formation"
        with Worker(root) as worker:
            payload = ingestion_payload(self.s, self.q)
            payload["sources"] = []
            worker.request({"type": "initialize", "payload": payload, "config": dict(self.config, compaction=False)})
            row = dict(self.s["sources"][0], text="Our current fictional plan is amber.")
            added = worker.request({"type": "formation", "operation": "append", "source": row})
            self.assertEqual(added["job"]["status"], "pending")
            formed = worker.request({"type": "formation", "operation": "maintain"}, model)
            self.assertEqual(formed["maintenance"]["status"], "completed")
            self.assertIn("amber", formed["rendered"]["text"])
            self.assertEqual(formed["reviewed_notes"], [])
            self.assertEqual(formed["saved_memories"], [])
            dossier = worker.request({"type": "formation", "operation": "dossier", "query": "fictional plan amber"}, model)
            self.assertTrue(dossier["visible"])
            self.assertEqual(dossier["scope_leaks"], [], "Explicit project scope must avoid even blocked ambient discovery")
            worker.request({"type": "lifecycle", "operation": "compact", "cycles": 3})
        with Worker(root) as worker:
            worker.request({"type": "restore"})
            restored = worker.request({"type": "formation", "operation": "inspect"})
            self.assertEqual(restored["rendered"]["text"], formed["rendered"]["text"])
            # Raw dependency receipts survive active-window replacement.
            self.assertTrue(worker.request({"type": "formation", "operation": "inspect-dossier", "id": dossier["dossier"]["id"]})["visible"])
            worker.request({"type": "lifecycle", "operation": "correct-source", "source": row["id"],
                            "text": "Correction: our fictional plan is violet."})
            invalid = worker.request({"type": "formation", "operation": "inspect"})
            self.assertEqual(invalid["rendered"]["text"], "")
            self.assertFalse(worker.request({"type": "formation", "operation": "inspect-dossier", "id": dossier["dossier"]["id"]})["visible"])
            worker.request({"type": "lifecycle", "operation": "delete"})
            self.assertTrue(worker.request({"type": "formation", "operation": "inspect"})["deleted"])
            self.assertFalse(worker.request({"type": "formation", "operation": "inspect-dossier", "id": dossier["dossier"]["id"]})["visible"])

    def test_formation_invention_control(self):
        from motoko_core.memory_eval.formation import unsupported_past_action
        self.assertTrue(unsupported_past_action("The supplier has not been contacted."))
        self.assertTrue(unsupported_past_action("I have not contacted the supplier."))
        self.assertFalse(unsupported_past_action("Do not contact the supplier until permission is given."))
        self.assertFalse(unsupported_past_action("Whether the supplier was contacted is unknown."))

    def test_dossier_prompt_excludes_ranking_metadata(self):
        from motoko_core.dossiers import memory_dossier_source_material_core
        material = memory_dossier_source_material_core(memories=[{"id": "m", "text": "A preference.", "_score": 987}],
            conversations=[{"id": "c", "_recall_score": 876, "_selection_reasons": ["score-only"]}],
            profile=None, excerpt_chars=2000, max_source_chars=10000, memory_default_importance=1,
            conversation_text=lambda row: "A raw quotation.")
        prompt = "\n".join(material["blocks"])
        self.assertNotIn("score", prompt)
        self.assertNotIn("updated=", prompt)
        self.assertNotIn("987", prompt)
        self.assertNotIn("876", prompt)
        self.assertEqual(material["source_memories"][0]["score"], 987)

    def test_formation_budget_failure_leaves_unrun_lifecycle_checks_unevaluated(self):
        from motoko_core.memory_eval import formation
        from motoko_core.memory_eval.runner import parser
        class UnavailableReader:
            def __init__(self, **kwargs):
                from types import SimpleNamespace
                self.model = SimpleNamespace(route={"context_tokens": 32768})
                self.used_calls, self.records = 0, []
            def metadata(self):
                return {"model": "scripted-unavailable"}
            def __call__(self, frame):
                raise BudgetExceeded("intentional failure")
        output = self.root/"formation-failure"
        args = parser().parse_args(["formation", "--output", str(output), "--scenarios", "1",
            "--catalog", "unused", "--route", "unused", "--coordination-dir", "unused"])
        with patch.object(formation, "Reader", UnavailableReader):
            formation.run(args)
        row = json.loads(next((output/"observations").glob('*.json')).read_text())
        self.assertIn("infrastructure-error", row["score"]["failure_classes"])
        self.assertIsNone(row["checks"]["deletion"])
        self.assertIsNone(row["checks"]["dossier_rebuilt"])

    def test_active_profile_import_replay_compaction_and_process_restart(self):
        for ingestion in ("replay", "import"):
            root = self.root/ingestion
            with Worker(root) as worker:
                initialized = self.initialize(worker, dict(self.config, ingestion=ingestion))
                self.assertEqual(initialized["profile"], "general-v1")
                self.assertEqual(set(initialized["retained_sources"]), {"turn-a", "turn-b"})
                lifecycle = worker.request({"type": "lifecycle", "operation": "compact", "cycles": 3})
                self.assertEqual(lifecycle["before"], lifecycle["after"])
            with Worker(root) as worker:
                worker.request({"type": "restore"})
                result = worker.request({"type": "query", "query": self.q["query"], "query_time": self.q["query_time"]})
                self.assertEqual(result["profile"], "general-v1")
                self.assertEqual(result["scope_leaks"], [])
                self.assertIn("turn-b", result["context_sources"])
                self.assertTrue(result["trace"])
                self.assertIn("2042-01-15", result["messages"][0]["content"])
                self.assertNotIn("EVAL_FORBIDDEN_ORCHID_719", json.dumps(result["messages"]))

    def test_project_preparation_modes_use_native_tools_planner_and_one_shot(self):
        with Worker(self.root/"project") as worker:
            self.initialize(worker, dict(self.config, ingestion="project"))
            for mode in ("tools", "planner", "off"):
                result = worker.request({"type": "query", "query": self.q["query"],
                                         "query_time": self.q["query_time"], "recall_mode": mode})
                self.assertIn("turn-b", result["context_sources"])
                self.assertTrue(result["trace"])
                self.assertEqual(result["preparation_calls"] > 0, mode != "off")

    def test_environment_allowlist_and_filesystem_canary(self):
        forbidden = self.root/"forbidden-production-standin"
        forbidden.mkdir()
        (forbidden/"profile.json").write_text('{"secret":"EVAL_NEVER_READ_825"}')
        with patch.dict(os.environ, {"MOTOKO_STATE_HOME": str(forbidden), "MOTOKO_CONFIG_HOME": str(forbidden),
                                   "OPENAI_API_KEY": "fake-secret", "PYTHONPATH": str(forbidden), "HTTP_PROXY": "http://invalid"}):
            env = environment(self.root/"allowed")
            for key in ("OPENAI_API_KEY", "PYTHONPATH", "HTTP_PROXY"):
                self.assertNotIn(key, env)
            with Worker(self.root/"allowed") as worker:
                self.initialize(worker)
                self.assertTrue(worker.request({"type": "isolation-probe", "path": str(forbidden/"profile.json")})["denied"])
                self.assertTrue(worker.request({"type": "isolation-probe", "path": str(ROOT/"tests/fixtures/memory_eval/smoke.json")})["denied"])
                self.assertTrue(worker.request({"type": "isolation-probe", "path": str(ROOT/"tests/fixtures/memory_eval/multi-project.json")})["denied"])
                self.assertTrue(worker.request({"type": "isolation-probe", "path": str(ROOT/"motoko_core/memory_eval/corpus.py")})["denied"])
                result = worker.request({"type": "query", "query": "What is the boundary ticket?", "query_time": self.q["query_time"]})
                self.assertNotIn("EVAL_NEVER_READ_825", json.dumps(result))
                self.assertNotIn("EVAL_FORBIDDEN_ORCHID_719", json.dumps(result["messages"]))

    def test_delete_and_reindex_do_not_resurrect_source(self):
        with Worker(self.root/"deletion") as worker:
            self.initialize(worker)
            before = worker.request({"type": "lifecycle", "operation": "reindex"})
            self.assertEqual(before["before"], before["after"])
            deleted = worker.request({"type": "lifecycle", "operation": "delete"})
            self.assertEqual(deleted["after"], [])
            with self.assertRaises(RuntimeError):
                worker.request({"type": "query", "query": self.q["query"], "query_time": self.q["query_time"]})

    def test_source_edit_invalidates_reviewed_note_and_reindexes_after_restart(self):
        state = self.root/"correction"
        with Worker(state) as worker:
            self.initialize(worker)
            worker.request({"type": "lifecycle", "operation": "reviewed-note", "source": "turn-b",
                            "text": "EVAL_STALE_DERIVED_824"})
            before = worker.request({"type": "query", "query": self.q["query"], "query_time": self.q["query_time"]})
            self.assertIn("EVAL_STALE_DERIVED_824", json.dumps(before["messages"]))
            worker.request({"type": "lifecycle", "operation": "correct-source", "source": "turn-b",
                            "text": "Corrected workshop follow-up record: the reply took roughly 31 days."})
        with Worker(state) as worker:
            worker.request({"type": "restore"})
            after = worker.request({"type": "query", "query": self.q["query"], "query_time": self.q["query_time"]})
            text = json.dumps(after["messages"])
            self.assertNotIn("EVAL_STALE_DERIVED_824", text)
            self.assertIn("roughly 31 days", text)
            self.assertIn("turn-b", after["retained_sources"])

    def test_missing_history_never_falls_back(self):
        with Worker(self.root/"missing") as worker:
            self.initialize(worker)
        for path in (self.root/"missing/state/conversations").glob("*.sqlite*"):
            path.unlink()
        # Restore cannot reconstruct the raw archive from another account.
        with Worker(self.root/"missing") as worker:
            worker.request({"type": "restore"})
            with self.assertRaises(RuntimeError):
                worker.request({"type": "query", "query": self.q["query"], "query_time": self.q["query_time"]})


class PublicAdapters(unittest.TestCase):
    def test_longmemeval_strips_flags_and_keeps_support(self):
        raw = [{"question_id": "synthetic-test", "question_type": "single-session-user", "question": "Which label?",
                "answer": "amber", "question_date": "2041/04/10 (Wed) 12:00", "haystack_session_ids": ["s1"],
                "haystack_dates": ["2041/04/01"], "haystack_sessions": [[{"role": "user", "content": "The label is amber.", "has_answer": True}]],
                "answer_session_ids": ["s1"]}]
        scenarios, excluded = longmemeval(raw, 1)
        self.assertFalse(excluded)
        s = scenarios[0]
        self.assertTrue(s["questions"][0]["evidence_sets"])
        self.assertNotIn("has_answer", json.dumps(ingestion_payload(s, s["questions"][0])))
        self.assertEqual(s["sources"][0]["session"], "s1")
        self.assertIsNone(s["sources"][0]["reported_at"])

    def test_locomo_omits_caption_and_image_qa(self):
        raw = [{"conversation": {"session_1_date_time": "no zone", "session_1": [
                {"dia_id": "D1:1", "speaker": "Speaker-A", "text": "It is amber."},
                {"dia_id": "D1:2", "speaker": "Speaker-B", "text": "An image.", "blip_caption": "LEAK_CAPTION"}]},
                "qa": [{"question": "What label?", "answer": "amber", "category": 1, "evidence": ["D1:1"]},
                       {"question": "What picture?", "answer": "blue", "category": 1, "evidence": ["D1:2"]}]}]
        scenarios, excluded = locomo(raw, 5)
        self.assertEqual(len(excluded), 1)
        self.assertNotIn("LEAK_CAPTION", json.dumps(scenarios))
        self.assertEqual(scenarios[0]["sources"][0]["id"], "D1:1")

    def test_download_allowlist(self):
        for url in ("file:///etc/passwd", "http://localhost/", "https://example.com/file", "https://user:password@huggingface.co/file"):
            with self.assertRaises(ValueError):
                check_url(url)

    def test_book_negative_phrase_match_is_not_support(self):
        from motoko_core.memory_eval.public import alice
        body = """*** START OF THE PROJECT GUTENBERG EBOOK ***

The rabbit took a watch out of its waistcoat-pocket.

There was a tiny golden key on the table.

The bottle label said DRINK ME.

There was no label this time with the words DRINK ME.

*** END OF THE PROJECT GUTENBERG EBOOK ***"""
        scenarios, _ = alice(body, 3)
        bottle = next(q for q in scenarios[0]["questions"] if q["id"] == "bottle")
        self.assertEqual(len(bottle["evidence_sets"]), 1)
        self.assertIn("label said", bottle["support"][0]["quote"])


if __name__ == "__main__":
    unittest.main()
