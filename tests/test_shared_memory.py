"""Private-free shared-memory lifecycle and non-dilution controls."""
import contextlib
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
import motoko_regression as fixtures
from motoko_core import chat_directory, chat_projects, continuity, sharing
from motoko_core.conversation_context import prepare_conversation_context, estimate_tokens
from motoko_core.conversation_runtime import answer_guard, ConversationSourceChanged, make_search
from motoko_core.evidence import evidence_dependencies
from motoko_core.episodic_history import fork_history_snapshot
from motoko_core.history_search import RecallBudget, RecallStopped, maintain_history_search
from motoko_core.source_groups import save_group


STAMP = "2026-03-20T14:05:06Z"
EVENT = "I moved across the ocean to join the island choir."
QUESTION = "How should I plan the weekend?"


class SharedMemoryTests(unittest.TestCase):
    def setUp(self):
        self.home = self.enterContext(fixtures.isolated_state())
        self.enterContext(patch.object(fixtures, "SOURCE", ROOT / "motoko"))
        self.app = fixtures.load_motoko()
        self.enterContext(patch.object(self.app, "project_scope_for_request", return_value=None))
        self.directory = self.app.conversations_dir()
        self.a = chat_projects.create(self.directory, "Home")
        self.b = chat_projects.create(self.directory, "Workshop")
        self.donor = self.chat(self.a, EVENT)
        self.target = self.chat(self.b)
        self.calls = []

    def chat(self, project=None, text=None, stamp=STAMP):
        conv = self.app.new_conversation("Synthetic")
        conv.update(context_profile="general-v1", recall_mode="off")
        if project:
            chat_projects.assign(conv, project)
        if text:
            conv["messages"].append({"role": "user", "content": text, "created": stamp})
        self.app.save_conversation(conv)
        maintain_history_search(self.app.conversation_path(conv["id"]))
        return conv

    def change(self, conv, mode):
        return self.app.chat_project_command(conv, "memory", mode)

    def enable(self):
        return json.loads(self.app.memory_sharing_command_text(self.target, "enable"))

    def light(self):
        for _ in range(80):
            report = self.app.shared_memory_maintenance()
            if report["status"] == "idle":
                return
            self.assertEqual(report["status"], "progress", report)
        self.fail("inventory did not converge")

    def heavy(self, model=None, cancel=None):
        return continuity.heavy(self.directory, model_call=model or self.model, lock=contextlib.nullcontext,
                                route="fixture", cancel_event=cancel)

    def model(self, **kw):
        self.assertIn("json_schema", kw)
        rows = json.loads(kw["messages"][1]["content"])
        self.calls.extend(r["text"] for r in rows)
        return {"items": [{"index": r["index"], "priority": 3, "kind": "circumstance",
                           "scope": "event", "subject": ""} for r in rows]}

    def form(self):
        self.light()
        for _ in range(80):
            report = self.heavy()
            if report["status"] == "idle":
                return
            self.assertEqual(report["status"], "progress", report)
        self.fail("formation did not converge")

    def inspect(self):
        return continuity.inspect(self.directory, self.target)["items"]

    def recall(self, query=QUESTION, *, target=None, budget=None, model=None, tokens=2200, services=None):
        conv = target or self.target
        ledger = budget or RecallBudget(max_queries=36)
        return prepare_conversation_context(conv, query, make_search(conv, self.directory, query=query, budget=ledger),
                mode="tools" if model else "off", model_call=model, budget=ledger,
                max_context_tokens=tokens, evidence_services=services)

    def test_compatibility_cold_migration_no_cue_restraint_and_disable(self):
        path = self.app.conversation_path(self.donor["id"])
        raw = path.read_bytes()
        self.assertEqual(sharing.resolve(self.directory, self.donor).mode, "compatibility")
        self.assertNotIn(EVENT, self.recall("island choir")["text"])
        first = self.enable()
        self.assertEqual(first["inventory"]["ordinary_projects"], 2)
        self.assertEqual(first["inventory"]["listed_ordinary_chats"], 2)
        self.assertEqual(first["policy_revision"], self.enable()["policy_revision"])
        self.assertTrue(first["coverage"]["incomplete"])
        self.light()
        self.assertIn(EVENT, self.recall("island choir")["text"])
        self.assertNotIn(EVENT, self.recall()["text"])
        self.form()
        self.assertEqual(self.calls, [EVENT])
        self.assertIn(EVENT, self.recall()["text"])
        self.assertNotIn(EVENT, self.recall("What is 17 times 32?")["text"])
        def plan(**kw):
            self.assertIn(EVENT, kw["messages"][1]["content"])
            return {"decision": "sufficient", "actions": []}
        self.assertIn(EVENT, self.recall(model=plan)["text"])
        self.assertEqual(raw, path.read_bytes())
        self.assertFalse(self.app.memories_path().exists() and self.app.memories_path().read_bytes())
        self.assertEqual(self.donor.get("memory_review_proposals", []), [])
        self.app.memory_sharing_command_text(self.target, "disable")
        self.assertNotIn(EVENT, self.recall("island choir")["text"])
        self.assertEqual(self.heavy()["status"], "idle")
        self.enable()
        self.form()
        self.assertEqual(self.calls, [EVENT])

    def test_first_chat_and_new_ordinary_project_inherit_adoption(self):
        blank = self.app.new_conversation("New")
        status = json.loads(self.app.memory_sharing_command_text(blank, "status"))
        self.assertEqual(status["mode"], "compatibility")
        self.enable()
        self.form()
        self.assertTrue(json.loads(self.app.memory_sharing_command_text({}, "status"))["receives"])
        later = self.chat(chat_projects.create(self.directory, "Later"))
        self.assertIn(EVENT, self.recall(target=later)["text"])
        self.app.chat_project_command(later, "create", "--isolated Notebook")
        project = next(r for r in chat_projects.page(self.directory, 0) if r["name"] == "Notebook")
        self.assertNotIn(EVENT, self.recall(target=self.chat(project))["text"])

    def test_late_result_after_deleting_canonical_source(self):
        from motoko_core.episodic_history import delete_history
        self.enable()
        self.light()
        def deleted(**kw):
            delete_history(self.app.conversation_path(self.donor["id"]))
            return self.model(**kw)
        self.assertEqual(self.heavy(deleted)["status"], "deferred")
        self.form()
        self.assertFalse(self.inspect())
        self.assertNotIn(EVENT, self.recall("island choir")["text"])

    def test_edited_proposal_cannot_be_rebuilt_from_its_original_support(self):
        self.enable()
        self.form()
        ref = self.inspect()[0]["receipt"]["source"]
        self.app.add_memory_locked("Joining a choir.", source="manual-chat", proposal_id="proposal",
                                   conversation_id=self.donor["id"], source_refs=[ref])
        path = chat_projects.memory_file(self.directory, self.a["id"])
        self.form()
        self.assertIn("Joining a choir.", [r["text"] for r in self.inspect()])
        memory = self.app.read_memory_rows_file(path)[0]
        self.app.edit_memory_text(memory["id"], "Leaving the choir.", conv=self.donor)
        self.form()
        self.assertNotIn(EVENT, self.recall("island choir")["text"])
        self.assertEqual([r["text"] for r in self.inspect()], ["Leaving the choir."])
        self.assertIn(EVENT, self.recall("island choir", target=self.donor)["text"])

    def test_huge_source_resume_through_input_interruption(self):
        self.enable()
        self.chat(self.a, "sequence " * 7800 + "tangerine fountain")
        cancel = threading.Event()
        cancel.set()
        self.assertEqual(self.app.shared_memory_maintenance(cancel_event=cancel)["status"], "deferred")
        for _ in range(150):
            report = self.app.shared_memory_maintenance()
            if report["status"] == "idle":
                break
        else:
            self.fail(report)
        self.assertIn("tangerine fountain", self.recall("tangerine fountain")["text"])
        tiny = self.recall("tangerine fountain", tokens=80)
        self.assertLessEqual(estimate_tokens(tiny["text"]), 80)

    def test_dismissal_survives_rebuild_and_fork_copy(self):
        self.enable()
        fork_history_snapshot(self.app.conversation_path(self.donor["id"]), self.directory / "child.json",
                              title="Copy", updated=STAMP, expected_revision=self.donor["history_revision"])
        self.form()
        self.assertEqual(len(self.inspect()), 1)
        self.assertEqual(self.recall()["text"].count(EVENT), 1)
        item = self.inspect()[0]
        self.assertFalse(item["reviewed"])
        self.app.memory_background_command_text(self.target, "dismiss " + item["id"])
        with chat_directory.write(self.directory) as db:
            db.execute("DELETE FROM nav.shared_sources")
            db.execute("DELETE FROM nav.backfill WHERE key='shared-sweep'")
        self.form()
        self.assertEqual(self.inspect(), [])
        self.assertNotIn(EVENT, self.recall()["text"])
        self.assertIn(EVENT, self.recall("island choir")["text"])

    def test_isolation_precedes_formation_and_explicit_selection(self):
        self.enable()
        self.change(self.donor, "isolated")
        status = json.loads(self.app.memory_sharing_command_text(self.target))
        self.assertEqual(status["inventory"]["listed_restricted_chats"], 1)
        self.assertEqual(status["inventory"]["isolated_projects"], 1)
        self.assertNotIn("inventory", json.loads(self.app.memory_sharing_command_text(self.donor)))
        self.form()
        self.assertFalse(self.calls)
        cid = self.donor["id"]
        self.target["recall_history_sources"] = [cid]
        self.app.save_conversation(self.target)
        self.assertNotIn(cid, make_search(self.target, self.directory).archives)
        self.assertNotIn(EVENT, self.recall("island choir")["text"])
        self.change(self.donor, "shared")
        self.form()
        self.assertIn(cid, make_search(self.target, self.directory).archives)
        self.change(self.target, "isolated")
        self.assertNotIn(cid, make_search(self.target, self.directory).archives)
        with self.assertRaises(ValueError):
            self.inspect()
        self.assertEqual(list(self.app.make_conversation_evidence_services(
            self.target, RecallBudget(), allow_models=False).providers["memory"].providers), ["project"])
        self.assertIn(EVENT, self.recall("island choir", target=self.donor)["text"])

    def test_stream_and_retained_reply_revocation_with_direct_and_automatic_evidence(self):
        self.enable()
        self.form()
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                target = self.chat(self.b)
                if explicit:
                    target["recall_history_sources"] = [self.donor["id"]]
                    self.app.save_conversation(target)
                r = self.recall("island choir", target=target)
                self.assertIn(EVENT, r["text"])
                links = evidence_dependencies(r["sources"])
                self.assertTrue(links)
                self.assertEqual(bool(links[0]["receipt"].get("direct")), explicit)
                target["messages"].append({"role": "assistant", "content": "Seaglass reminder.",
                                            "evidence_dependencies": links})
                self.app.save_conversation(target)
                maintain_history_search(self.app.conversation_path(target["id"]))
                self.assertTrue(self.app.current_conversation_messages_for_model(target, token_budget=5000))
                guard = answer_guard(target, r["sources"], self.directory)
                self.chat(self.a, "Unrelated report.")
                guard(force=True)
                self.change(self.donor, "isolated")
                with self.assertRaises(ConversationSourceChanged):
                    guard(force=True)
                self.assertFalse(self.app.current_conversation_messages_for_model(target, token_budget=5000))
                self.assertNotIn("Seaglass", self.recall("Seaglass", target=target)["text"])
                self.assertIn("Seaglass", self.app.load_conversation_exact(target["id"])["messages"][0]["content"])
                self.change(self.donor, "shared")
                self.form()

    def test_reviewed_without_raw_support_and_independent_publication(self):
        self.enable()
        text = "My studio uses cedar shelving."
        self.app.add_memory(text, source="manual-chat", conversation_id=self.donor["id"])
        path = chat_projects.memory_file(self.directory, self.a["id"])
        reviewed = self.app.read_memory_rows_file(path)
        self.form()
        item = next(i for i in self.inspect() if i["text"] == text)
        self.assertFalse(item["receipt"]["source"]["source_refs"])
        self.assertEqual(self.app.read_memory_rows_file(path), reviewed)
        self.assertIn(text, self.recall("cedar shelving")["text"])
        self.app.publish_project_memory(self.donor, reviewed[0]["id"])
        notice = self.change(self.donor, "isolated")
        self.assertIn("1", notice)
        self.assertNotIn(text, self.recall("cedar shelving")["text"])
        self.assertIn(text, self.app.memories_path().read_text())
        self.change(self.donor, "shared")
        self.form()
        old = next(i for i in self.inspect() if i["text"] == text)
        self.app.write_memory_rows_file(path, [{**reviewed[0], "text": "My shelving changed."}])
        self.assertNotIn(text, self.recall("cedar shelving")["text"])
        with self.assertRaises(RecallStopped):
            continuity.verify(self.directory, sharing.resolve(self.directory, self.target), old["receipt"], RecallBudget())

    def test_append_edit_move_and_inflight_isolation(self):
        self.enable()
        self.form()
        self.donor["messages"].append({"role": "user", "content": "I changed my plans."})
        self.app.save_conversation(self.donor)
        self.form()
        self.assertEqual(self.calls.count(EVENT), 1)
        self.donor["messages"][0]["content"] = "I stayed in the city."
        self.app.save_conversation(self.donor)
        self.assertNotIn(EVENT, self.recall()["text"])
        self.light()
        def stale(**kw):
            self.change(self.donor, "isolated")
            return self.model(**kw)
        self.assertEqual(self.heavy(stale)["status"], "deferred")
        self.assertEqual(self.inspect(), [])
        self.app.chat_project_command(self.donor, "remove", "")
        self.assertFalse(sharing.resolve(self.directory, self.donor).contributes)
        self.form()
        self.assertEqual(self.inspect(), [])

    def test_revocation_removes_only_dependent_turn_without_rolling_the_window(self):
        self.enable()
        self.form()
        refs = evidence_dependencies(self.recall()["sources"])
        self.assertTrue(refs)
        messages = self.target["messages"]
        messages.append({"role": "user", "content": "Early local exception is brass."})
        messages.append({"role": "assistant", "content": "Overseas concert.", "evidence_dependencies": refs})
        messages.extend({"role": "user", "content": "Local step " + str(i)} for i in range(32))
        self.app.save_conversation(self.target)
        window = self.target["context_window"]["current_window_id"]
        self.change(self.donor, "isolated")
        route = {"route": "fixture", "ctx_size": 32768, "context_tokens": 32768}
        governor = {"prompt_tokens_estimate": 1200, "prompt_budget_tokens": 24000}
        settings = {**self.app.conversation_recall_config(), "current_messages": "auto", "current_max_chars": 0}
        with patch.object(self.app, "conversation_recall_config", return_value=settings), \
                patch.object(self.app, "select_chat_route", return_value=(route, governor)), \
                patch.object(self.app, "call_model", side_effect=AssertionError("unexpected model call")):
            prompt, sources, prep = self.app.prepare_chat_messages(self.target, "Continue", chat_model="fixture")
        self.assertFalse(prep["compacted"])
        self.assertEqual(self.target["context_window"]["current_window_id"], window)
        self.assertIn("Early local exception is brass.", prompt[1]["content"])
        self.assertNotIn("Overseas concert", json.dumps(prompt))
        self.assertEqual(next(s["withheld"] for s in sources if s["kind"] == "retained-context"), 1)

    def test_revocation_hides_old_plan_and_isolated_learner_reports(self):
        from motoko_core.conversation_runtime import remember_inspection
        self.enable()
        self.form()
        result = self.recall()
        result["plan"] = [{"query": "Echo of " + EVENT}]
        remember_inspection(self.target, result, directory=self.directory)
        self.assertIn(EVENT, self.app.recall_command_text(self.target, "plan"))
        self.change(self.donor, "isolated")
        self.assertNotIn(EVENT, self.app.recall_command_text(self.target, "plan"))
        self.change(self.target, "isolated")
        for action in ["/profile", "/skills", "/skill list"]:
            report = self.app.memory_profile_report_command_request(action, self.target)
            self.assertIn("unavailable", report[1]())
        with patch.object(self.app, "load_memories", side_effect=AssertionError("realm read")):
            self.app.memory_profile_report_command_request("/memory   search   choir", self.target)[1]()

    def test_outside_off_does_not_stop_contribution_or_consume_local_reserve(self):
        self.enable()
        self.app.recall_command_text(self.donor, "outside off")
        self.form()
        self.assertIn(EVENT, self.recall()["text"])
        self.app.recall_command_text(self.target, "outside off")
        self.assertNotIn(EVENT, self.recall("island choir")["text"])
        self.app.recall_command_text(self.target, "outside auto")
        ledger = RecallBudget(max_queries=1)
        r = self.recall("island choir", budget=ledger)
        self.assertEqual(ledger.queries, 1)
        self.assertNotIn(EVENT, r["text"])
        self.assertIn(EVENT, self.recall("island choir", budget=RecallBudget(max_queries=2))["text"])
        self.assertLessEqual(estimate_tokens(self.recall(tokens=160)["text"]), 160)

    def test_preemption_recovery_and_malformed_classification(self):
        self.enable()
        self.light()
        cancel = threading.Event()
        def pause(**kw):
            cancel.set()
            return self.model(**kw)
        self.assertEqual(self.heavy(pause, cancel)["reason"], "cancelled")
        self.assertFalse(self.inspect())
        self.assertEqual(self.heavy(lambda **kw: {"items": [{"invented": "invalid"}]})["status"], "deferred")
        with chat_directory.write(self.directory) as db:
            db.execute("UPDATE nav.shared_units SET retry=0")
        self.form()
        self.assertEqual(len(self.inspect()), 1)


    def test_temporal_update_and_ambiguous_names_keep_original_support(self):
        older = self.donor["messages"][0]
        older["content"] = "At West Harbor my lease ends in June."
        self.app.save_conversation(self.donor)
        self.enable()
        self.light()
        def classify(**kw):
            row = json.loads(kw["messages"][1]["content"])[0]
            text = row["text"]
            return {"items": [{"index": 0, "priority": 3, "kind": "correction" if "Update" in text else "event",
                               "scope": "event", "subject": "West Harbor" if "Harbor" in text else "Sam"}]}
        self.assertEqual(self.heavy(classify)["status"], "progress")
        original = self.app.conversation_path(self.donor["id"]).read_bytes()
        another = chat_projects.create(self.directory, "Third")
        self.chat(another, "Update for West Harbor. My lease now ends in August.", "2026-04-01T04:05:06Z")
        self.chat(another, "My teacher Sam moved.")
        self.chat(self.a, "Update for my colleague Sam. Sam stayed.", "2026-04-01T04:05:06Z")
        self.light()
        for _ in range(3):
            self.assertEqual(self.heavy(classify)["status"], "progress")
        records = self.inspect()
        self.assertEqual(len(records), 4)
        old = next(r for r in records if "June" in r["text"])
        self.assertEqual(old["update"], next(r["id"] for r in records if "August" in r["text"]))
        self.assertFalse(any("update" in r for r in records if "Sam" in r["text"]))
        self.assertEqual(original, self.app.conversation_path(self.donor["id"]).read_bytes())
        result = self.recall("Compare my West Harbor accounts")
        self.assertIn("August", result["text"])
        self.assertIn("June", result["text"])

    def test_restricted_groups_and_inflight_planner_are_fenced(self):
        self.enable()
        self.form()
        save_group(self.directory, "archive", [self.donor["id"]])
        def revoke(**kw):
            self.assertIn(EVENT, kw["messages"][1]["content"])
            self.change(self.donor, "isolated")
            return {"decision": "sufficient", "actions": []}
        r = self.recall(model=revoke)
        self.assertEqual(r["text"], "")
        self.assertFalse(r["sources"])
        self.assertEqual(r["status"], "retained-evidence-withheld")
        with self.assertRaises(ValueError):
            self.app.recall_command_text(self.target, "groups use archive")
        self.target["recall_source_group"] = "archive"
        self.app.save_conversation(self.target)
        self.assertNotIn(self.donor["id"], make_search(self.target, self.directory).archives)
        self.assertNotIn(EVENT, self.app.recall_command_text(self.target, "preview island choir"))

    def test_storage_epoch_fences_deletion_and_stale_policy_restore(self):
        self.enable()
        self.light()
        def retire(**kw):
            chat_projects.assign(self.donor, None)
            self.app.save_conversation(self.donor)
            chat_projects.retire(self.directory, self.a["id"])
            return self.model(**kw)
        self.assertEqual(self.heavy(retire)["status"], "deferred")
        self.assertEqual(self.inspect(), [])
        marker = self.directory / sharing.MARKER
        marker.write_text("0" * 32)
        with self.assertRaises(ValueError):
            sharing.resolve(self.directory, self.target)
        with self.assertRaises(ValueError):
            self.enable()

    def test_saved_memory_only_native_heavy_and_no_automatic_review(self):
        self.enable()
        self.app.add_memory("A hidden auto proposal.", source="auto-model-proposed",
                            conversation_id=self.donor["id"])
        self.light()
        route = {"model": "fixture", "context_tokens": 32768, "route": "fixture"}
        def classify(messages, **kw):
            self.assertFalse(kw["stream"])
            return json.dumps(self.model(messages=messages, **kw))
        with patch.object(self.app, "select_chat_route", return_value=(route, {})), \
                patch.object(self.app, "call_model", side_effect=classify):
            self.assertEqual(self.app.shared_memory_maintenance(heavy=True)["status"], "progress")
            self.assertEqual(self.app.shared_memory_maintenance(heavy=True)["status"], "idle")
        self.assertEqual(self.calls, [EVENT])
        self.assertNotIn("hidden auto", self.recall("auto proposal")["text"])

    def test_no_half_split_with_extra_provider_or_high_priority_noise(self):
        from motoko_core.evidence import EvidenceRecord, EvidenceServices, EvidenceBatch
        source = self.chat(self.b, "Quillstone " + "local rationale " * 125 + "exception on Fridays")
        for _ in range(4):
            chat_directory.maintain_siblings(self.directory, RecallBudget())
        base = self.recall("Quillstone", tokens=1600)
        self.assertIn("exception on Fridays", base["text"])
        self.enable()
        self.form()
        class Irrelevant:
            def scope_token(self, budget):
                return "fixed"
            def describe_scope(self, budget):
                return {}
            def search(self, query, budget):
                return EvidenceBatch([EvidenceRecord("pin", "Noise " * 500, "unrelated pinned fallback",
                                                      {"kind": "memory", "evidence_id": "pin"})], {})
            def verify(self, source, budget):
                pass
        result = self.recall("Quillstone", tokens=1600, services=EvidenceServices({"memory": Irrelevant()}))
        self.assertIn("exception on Fridays", result["text"])
        self.assertLessEqual(estimate_tokens(result["text"]), 1600)
        self.assertEqual(next(r["end"] for r in result["sources"] if r.get("conversation_id") == source["id"]),
                         next(r["end"] for r in base["sources"] if r.get("conversation_id") == source["id"]))

    def test_changed_donor_draft_and_reused_reply_are_withheld(self):
        self.enable()
        self.form()
        refs = evidence_dependencies(self.recall()["sources"])
        self.assertTrue(refs)
        services = self.app.make_conversation_evidence_services(self.target, RecallBudget(), allow_models=False)
        services.verify_dependencies(refs, RecallBudget())
        self.donor["messages"][0]["content"] = "A revised disclosure."
        self.app.save_conversation(self.donor)
        with self.assertRaises(RecallStopped):
            services.verify_dependencies(refs, RecallBudget())
        self.assertNotIn(EVENT, self.recall()["text"])

    def test_requested_outside_tool_uses_its_own_scope(self):
        self.enable()
        self.light()
        self.chat(self.a, "Other room")
        search = make_search(self.target, self.directory)
        initial = set(search.archives)
        plans = iter([{"decision": "need_more_context", "actions": [
                         {"tool": "outside.search", "query": "island choir"}]},
                      {"decision": "sufficient", "actions": []}])
        def tool(**kw):
            self.assertIn("outside.search", json.dumps(kw["json_schema"]))
            return next(plans)
        result = prepare_conversation_context(self.target, "What happened elsewhere?", search,
                    mode="tools", model_call=tool, budget=RecallBudget(max_queries=12))
        self.assertIn(EVENT, result["text"])
        self.assertEqual(initial, set(search.archives))
        self.assertEqual(result["diagnostics"]["model_calls"], 2)


if __name__ == "__main__":
    unittest.main()
