#!/usr/bin/env python3
"""Shared evidence budgets, mixed-source planning and revocation controls."""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core.evidence import EvidenceBatch, EvidenceRecord, EvidenceServices
from motoko_core.episodic_history import save_history_snapshot
from motoko_core.history_search import HistorySearch, RecallBudget, RecallStopped, maintain_history_search
from motoko_core.conversation_context import prepare_conversation_context, normalize_plan, plan_schema


class SyntheticDocuments:
    def __init__(self):
        self.generation = 1

    def describe_scope(self, budget):
        budget.check()
        return {"selected_sources": 1, "status": "ready"}

    def scope_token(self, budget):
        budget.check()
        return self.generation

    def record(self):
        return EvidenceRecord("doc-1", "* Meeting\nThe current Org file says Friday.", "current approved Org file",
                              {"kind": "document-span", "generation": self.generation})

    def search(self, query, budget):
        budget.check()
        return EvidenceBatch([self.record()], {"incomplete": False, "indexed": 1})

    def read(self, evidence_id, start, end, budget):
        budget.check()
        if evidence_id != "doc-1":
            raise RecallStopped("source-unavailable")
        row = self.record()
        return EvidenceRecord(row.evidence_id, row.text[start:end], row.label, row.source)

    def verify(self, source, budget):
        budget.check()
        if source.get("generation") != self.generation:
            raise RecallStopped("source-changed")


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        path = pathlib.Path(self.temp.name) / "synthetic.json"
        self.conv = {"id": "synthetic", "messages": [{"role": "user", "content": "We agreed the meeting was Thursday."}]}
        save_history_snapshot(self.conv, path, updated="synthetic")
        maintain_history_search(path)
        self.history = HistorySearch({"synthetic": path}, authorized=lambda: {"synthetic"})
        self.documents = SyntheticDocuments()
        self.services = EvidenceServices({"documents": self.documents})

    def run_plan(self, plans, **kwargs):
        plans = iter(plans)
        return prepare_conversation_context(self.conv, "How does the current file compare with what we agreed?",
            self.history, evidence_services=self.services, model_call=lambda **kw: next(plans), **kwargs)

    def test_tools_combine_old_discussion_and_current_document(self):
        result = self.run_plan([
            {"decision": "need_more_context", "actions": [
                {"tool": "history.search", "query": "meeting agreed", "scope": "current_conversation"},
                {"tool": "documents.search", "query": "meeting"}]},
            {"decision": "sufficient", "actions": []}], mode="tools")
        self.assertEqual(result["status"], "sufficient")
        self.assertIn("Thursday", result["text"])
        self.assertIn("Friday", result["text"])
        self.assertEqual(result["diagnostics"]["queries"], 2)
        self.assertEqual({s["kind"] for s in result["sources"]}, {"history-span", "document-span"})

    def test_advertised_services_include_only_authorized_history_scopes(self):
        # A known but unselected archive must not enter the advertised scope.
        self.history.archives["unselected"] = pathlib.Path(self.temp.name) / "unselected.json"
        for services in (self.services, None):
            captured = []
            def model(**kwargs):
                captured.append(json.loads(kwargs["messages"][1]["content"]))
                return {"decision": "sufficient", "actions": []}
            result = prepare_conversation_context(self.conv, "What did we agree earlier?", self.history,
                evidence_services=services, model_call=model, mode="auto")
            self.assertEqual(result["status"], "sufficient")
            advertised = captured[0]["available_evidence_services"]
            self.assertEqual(set(advertised), {"history", "documents"} if services else {"history"})
            self.assertEqual(advertised["history"]["scopes"], {
                "current_conversation": ["synthetic"], "allowed_conversations": ["synthetic"]})
            self.assertIn("history.search", advertised["history"]["tools"])
            self.assertNotIn(self.temp.name, json.dumps(advertised["history"]))

    def test_planner_and_one_shot_use_the_same_services(self):
        result = self.run_plan([
            {"decision": "need_more_context", "queries": [{"scope": "documents", "query": "meeting"}]},
            {"decision": "sufficient", "queries": []}], mode="planner")
        self.assertIn("Friday", result["text"])
        preview = self.run_plan([], preview=True)
        self.assertIn("Friday", preview["text"])
        self.assertIn("Thursday", preview["text"])
        self.assertEqual(preview["diagnostics"]["model_calls"], 0)

    def test_all_providers_share_query_budget(self):
        result = self.run_plan([], preview=True, budget=RecallBudget(max_queries=1))
        self.assertEqual(result["status"], "queries-exhausted")
        self.assertEqual(result["diagnostics"]["queries"], 1)
        self.assertIn("Thursday", result["text"])
        self.assertNotIn("Friday", result["text"])

    def test_bootstrap_and_operations_stop_at_limit_with_verified_evidence(self):
        memory = SyntheticDocuments()
        memory.bootstrap = lambda budget: EvidenceBatch([memory.record()], {"incomplete": False})
        self.services = EvidenceServices({"memory": memory, "documents": self.documents})
        result = self.run_plan([{"decision": "need_more_context", "actions": [
            {"tool": "history.search", "query": "meeting agreed", "scope": "current_conversation"},
            {"tool": "documents.search", "query": "meeting"},
            {"tool": "memory.search", "query": "meeting"}]}], mode="tools",
            budget=RecallBudget(max_queries=2))
        self.assertEqual(result["status"], "queries-exhausted")
        self.assertEqual(result["diagnostics"]["queries"], 2)
        self.assertEqual(result["diagnostics"]["model_calls"], 1)
        self.assertIn("Thursday", result["text"])
        self.assertIn("Friday", result["text"])
        self.assertEqual({s.get("provider") for s in result["sources"]}, {None, "memory"})

    def test_query_limit_still_rechecks_sources_before_returning(self):
        verify = self.documents.verify
        calls = []
        def revoke_on_final_pack(source, budget):
            calls.append(source)
            if len(calls) == 2:
                self.documents.generation += 1
            return verify(source, budget)
        self.documents.verify = revoke_on_final_pack
        result = self.run_plan([{"decision": "need_more_context", "queries": [
            {"scope": "documents", "query": "meeting"},
            {"scope": "current_conversation", "query": "meeting"}]}],
            budget=RecallBudget(max_queries=1))
        self.assertEqual(result["status"], "source-changed")
        self.assertEqual(result["diagnostics"]["queries"], 1)
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["text"], "")

    def test_document_revocation_during_planning_discards_all_evidence(self):
        calls = []
        def model(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return {"decision": "need_more_context", "queries": [{"scope": "documents", "query": "meeting"}]}
            self.documents.generation += 1
            return {"decision": "sufficient", "queries": []}
        result = prepare_conversation_context(self.conv, "meeting", self.history, evidence_services=self.services,
                                              model_call=model)
        self.assertEqual(result["status"], "evidence-scope-changed")
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["text"], "")

    def test_unadvertised_tools_and_history_filters_on_documents_are_rejected(self):
        for op in ({"tool": "documents.search", "query": "meeting"},
                   {"tool": "shell.run", "command": "anything"}):
            with self.assertRaises(RecallStopped):
                normalize_plan({"decision": "need_more_context", "actions": [op]}, "tools")
        with self.assertRaises(RecallStopped):
            normalize_plan({"decision": "need_more_context", "queries": [
                {"query": "meeting", "scope": "documents", "window_id": "invented"}]}, providers=("documents",))
        schema = plan_schema("tools", providers=("documents",))
        self.assertIn("documents.search", json.dumps(schema))
        self.assertNotIn("memory.search", json.dumps(schema))

    def test_auto_fallback_stays_within_call_budget(self):
        result = self.run_plan([
            {"malformed_tool_reply": True},
            {"decision": "need_more_context", "queries": [{"scope": "documents", "query": "meeting"}]},
            {"decision": "sufficient", "queries": []}], mode="auto", budget=RecallBudget(max_calls=3))
        self.assertEqual(result["diagnostics"]["requested_mode"], "auto")
        self.assertEqual(result["diagnostics"]["mode"], "planner")
        self.assertEqual(result["diagnostics"]["model_calls"], 3)
        self.assertIn("Friday", result["text"])

    def test_record_limit_and_source_check_during_packing(self):
        budget = RecallBudget()
        rows = self.services.search("documents", "meeting", budget)
        self.documents.generation += 1
        with self.assertRaises(RecallStopped):
            self.services.pack(rows, budget, 1000)
        with self.assertRaises(RecallStopped):
            self.services.read("documents", "unselected", 0, None, budget)

    def test_model_call_limit_retains_only_reverified_available_evidence(self):
        def model(**kwargs):
            return {"decision": "need_more_context", "queries": [{"scope": "documents", "query": "meeting"}]}
        result = prepare_conversation_context(self.conv, "meeting", self.history,
            evidence_services=self.services, model_call=model, budget=RecallBudget(max_calls=1))
        self.assertEqual(result["status"], "calls-exhausted")
        self.assertIn("Friday", result["text"])
        self.assertEqual(result["diagnostics"]["model_calls"], 1)
        verify = self.documents.verify
        def revoke(source, budget):
            self.documents.generation += 1
            return verify(source, budget)
        self.documents.verify = revoke
        result = prepare_conversation_context(self.conv, "meeting", self.history,
            evidence_services=self.services, model_call=model, budget=RecallBudget(max_calls=1))
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["text"], "")


if __name__ == "__main__":
    unittest.main()
