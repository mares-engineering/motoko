import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motoko_core import chat_directory, chat_projects
from motoko_core.conversation_context import prepare_conversation_context
from motoko_core.conversation_runtime import (
    ConversationSourceChanged, answer_guard, make_search, verify_answer_sources,
)
from motoko_core.episodic_history import save_history_snapshot
from motoko_core.history_search import MAX_CONVERSATIONS, RecallBudget, RecallStopped, maintain_history_search
from motoko_core.source_groups import delete_group, save_group
from motoko_core.working_state import DRAFT_SCHEMA


OLD = "2019-02-23T08:00:00+02:00"
RECENT = "2025-06-01T12:00:00+00:00"
QUESTION = "switchkey"
CLUE = "quartzrelay"


def history_query(query, scope="allowed_conversations", **filters):
    return {"query": query, "scope": scope, **filters}


def need_more(*actions, tools=False):
    return {"decision": "need_more_context", "actions" if tools else "queries": list(actions)}


def sufficient(tools=False):
    return {"decision": "sufficient", "actions" if tools else "queries": []}


class ProjectHistoryDiscoveryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.project = chat_projects.create(self.directory, "Relay Project")
        self.other = chat_projects.create(self.directory, "Another Project")

    def chat(self, cid, text, *, project=None, date=RECENT):
        chat = {"id": cid, "title": "Untitled", "context_profile": "general-v1",
                "messages": [{"role": "user", "content": text, "created": date}]}
        if project:
            chat_projects.assign(chat, project)
        self.save(chat, date=date)
        if not project:
            self.assertTrue(maintain_history_search(self.directory / (cid + ".json"))["complete"])
        return chat

    def save(self, chat, *, date=RECENT, rollover=None):
        save_history_snapshot(chat, self.directory / (chat["id"] + ".json"), updated=date, rollover=rollover)

    def index_catalog(self, count):
        for _ in range(count):
            self.assertTrue(chat_directory.maintain_siblings(self.directory, RecallBudget())["routing_complete"])
        with chat_directory.write(self.directory) as db:
            db.execute("INSERT INTO nav.backfill VALUES('swept','1')")

    def chain(self, *, distractors=0, outside=False):
        current = self.chat("current", "Current project notes.", project=self.project)
        first = self.chat("first", "Switchkey points to quartzrelay.", project=self.project)
        second = self.chat("second", "Quartzrelay uses a 47 ohm resistor.", project=self.project, date=OLD)
        old_message = second["messages"][0].copy()
        self.save(second, date=OLD, rollover={"reason": "test", "summary": "", "summary_artifact": {},
                                              "retained_message_count": 0})
        second["messages"].append({"role": "user", "content": "Later active window entry.", "created": RECENT})
        self.save(second, date=OLD)
        for index in range(distractors):
            self.chat(f"distractor-{index:02}", "Switchkey entry in the newer miscellaneous troubleshooting notes.",
                      project=self.project, date="2024-01-01T12:00:00Z")
        if outside:
            self.chat("outside", "Quartzrelay uses a 999 ohm resistor.", project=self.other, date=OLD)
        self.index_catalog(3 + distractors + outside)
        return current, first, second, old_message

    def recall(self, conv, search, script, budget, *, mode="planner", recent_messages=()):
        steps = iter(script)

        def model_call(*, messages, **kwargs):
            step = next(steps)
            return step(json.loads(messages[-1]["content"])) if callable(step) else step

        result = prepare_conversation_context(conv, QUESTION, search, mode=mode, budget=budget,
                                              model_call=model_call, recent_messages=recent_messages)
        self.assertEqual(list(steps), [])
        return result

    def test_two_hop_preserves_both_chats_and_verifies_publication_receipts(self):
        current, _, second, old_message = self.chain(outside=True)
        budget = RecallBudget()

        def semantic_candidates(path, *_args, **_kwargs):
            self.assertIn(path.stem, {"current", "first"})
            return {"rows": []}

        search = make_search(current, self.directory, query=QUESTION, budget=budget, semantic_candidates=semantic_candidates)
        self.assertEqual(set(search.archives), {"current", "first"})

        def follow_clue(prompt):
            self.assertIn("Switchkey points to quartzrelay", prompt["raw_evidence"])
            self.assertNotIn("second", prompt["available_evidence_services"]["history"]["scopes"]["allowed_conversations"])
            return need_more(history_query(CLUE, before_time="2019-02-23T06:00:00Z"))

        result = self.recall(current, search, [need_more(history_query(QUESTION)), follow_clue, sufficient()], budget)
        self.assertEqual(result["status"], "sufficient")
        self.assertEqual((budget.calls, budget.queries), (3, 2))
        self.assertIn("47 ohm", result["text"])
        self.assertNotIn("999 ohm", result["text"])
        self.assertNotIn("outside", search.archives)
        self.assertEqual({source["conversation_id"] for source in result["sources"]}, {"first", "second"})
        receipt = next(source for source in result["sources"] if source["message_id"] == old_message["message_id"])
        self.assertEqual((receipt["timestamp"], receipt["window_id"]), (OLD, old_message["window_id"]))
        self.assertLess(result["text"].index("47 ohm"), result["text"].index("Switchkey points"))
        self.assertEqual(result["diagnostics"]["search_coverage"]["project_catalog"]["probes"], 2)
        with patch.object(chat_directory, "discover", side_effect=AssertionError("publication tried discovery")):
            verify_answer_sources(current, result["sources"], self.directory)
            guard = answer_guard(current, result["sources"], self.directory)
            guard(force=True)
            chat_projects.assign(second, self.other)
            self.save(second)
            with self.assertRaisesRegex(ConversationSourceChanged, "chat-project-changed"):
                guard(force=True)
            with self.assertRaisesRegex(RecallStopped, "scope-denied"):
                verify_answer_sources(current, result["sources"], self.directory)

    def test_saturated_late_clue_survives_retained_outside_evidence(self):
        from motoko_core import continuity, sharing
        current, _, _, original = self.chain(distractors=MAX_CONVERSATIONS - 2, outside=True)
        sharing.configure(self.directory, enabled=True)
        for _ in range(60):
            if continuity.light(self.directory)["status"] == "idle":
                break
        budget = RecallBudget(max_queries=12)
        search = make_search(current, self.directory, query=QUESTION, budget=budget)
        self.assertEqual(len(search.archives), MAX_CONVERSATIONS)
        self.assertNotIn("second", search.archives)
        def late(prompt):
            self.assertIn("999 ohm", prompt["raw_evidence"])
            self.assertIn("Switchkey points to quartzrelay", prompt["raw_evidence"])
            self.assertNotIn("outside", search.archives)
            return need_more(history_query(CLUE))
        result = self.recall(current, search, [need_more({"scope": "outside", "query": "Quartzrelay"},
                              history_query(QUESTION)), late, sufficient()], budget)
        self.assertIn("47 ohm", result["text"])
        self.assertIn("Switchkey points to quartzrelay", result["text"])
        self.assertIn(original["message_id"], {s.get("message_id") for s in result["sources"]})
        self.assertLessEqual(len(search.archives), MAX_CONVERSATIONS)
        self.assertNotIn("outside", search.archives)
        answer_guard(current, result["sources"], self.directory)(force=True)

    def test_saturated_batch_replaces_unused_candidates_in_large_project(self):
        distractors = MAX_CONVERSATIONS - 3
        current, _, _, _ = self.chain(distractors=distractors)
        explicit = self.chat("explicit", "Explicit realm selection.")
        current["recall_history_sources"] = [explicit["id"]]
        self.save(current)
        # The rest of the inventory is pending. A query must not open those archives.
        with chat_directory.write(self.directory) as db:
            for index in range(501):
                chat_directory.publish(db, {"id": f"pending-{index:03}", "chat_project_id": self.project["id"],
                                             "updated": RECENT}, 1)
        budget = RecallBudget()
        search = make_search(current, self.directory, query=QUESTION, budget=budget)
        initial = set(search.archives)
        self.assertEqual(len(initial), MAX_CONVERSATIONS)
        self.assertNotIn("second", initial)

        def check_batch(prompt):
            self.assertEqual(len(search.archives), MAX_CONVERSATIONS)
            self.assertIn("explicit", search.archives)
            self.assertIn("first", search.archives)
            self.assertIn("second", search.archives)
            self.assertEqual(set(search.archives) - initial, {"second"})
            self.assertIn("47 ohm", prompt["raw_evidence"])
            return sufficient()

        result = self.recall(current, search, [need_more(history_query(QUESTION)),
                             need_more(history_query(CLUE)), check_batch], budget)
        self.assertEqual(result["status"], "sufficient")
        self.assertIn("Switchkey points to quartzrelay", result["text"])
        catalog = result["diagnostics"]["search_coverage"]["project_catalog"]
        self.assertTrue(catalog["incomplete"])
        self.assertTrue(catalog["capped"])
        self.assertEqual(catalog["probes"], 2)
        self.assertLessEqual(catalog["checked_members"], MAX_CONVERSATIONS + 1)
        self.assertLess(budget.vm_steps, budget.max_vm_steps)
        verify_answer_sources(current, result["sources"], self.directory)

    def test_early_stop_current_only_and_duplicate_do_not_probe_again(self):
        current, sibling, _, _ = self.chain()
        for script, status, queries in (
            ([sufficient()], "sufficient", 0),
            ([need_more(history_query(QUESTION)), sufficient()], "sufficient", 1),
            ([need_more(history_query(CLUE, "current_conversation")), sufficient()], "history-incomplete", 1),
            ([need_more(history_query(QUESTION)), need_more(history_query(QUESTION.upper()))], "repeated-plan", 1),
        ):
            with self.subTest(status=status):
                budget = RecallBudget()
                search = make_search(current, self.directory, query=QUESTION, budget=budget)
                with patch.object(chat_directory, "discover", side_effect=AssertionError("unexpected catalog query")):
                    result = self.recall(current, search, script, budget)
                self.assertEqual(result["status"], status)
                self.assertEqual((budget.calls, budget.queries), (len(script), queries))
                self.assertEqual(set(search.archives), {current["id"], sibling["id"]})

    def test_two_chat_project_and_observed_read_and_neighbors(self):
        current = self.chat("current", "Switchkey points to quartzrelay.", project=self.project)
        sibling = self.chat("sibling", "Quartzrelay uses a 47 ohm resistor.", project=self.project, date=OLD)
        mid = sibling["messages"][0]["message_id"]
        self.index_catalog(2)
        original = current["messages"][0]
        reference = make_search(current, self.directory).read("current", original["message_id"])
        receipt = {key: reference[key] for key in ("conversation_id", "message_id", "content_sha256", "start", "end")}
        current["working_drafts"] = {"schema": DRAFT_SCHEMA, "scope": ["current"], "dependencies": [receipt],
                                     **chat_projects.scope_fields(current), "items": [
                                         {"id": "draft", "kind": "open_question", "reviewed": False,
                                          "text": "Where is the matching log?", "sources": [receipt]}]}
        self.save(current)
        budget = RecallBudget()
        search = make_search(current, self.directory, query=QUESTION, budget=budget)
        self.assertEqual(set(search.archives), {"current"})
        ref = {"conversation_id": "sibling", "message_id": mid}
        result = self.recall(current, search, [
            need_more(dict(tool="history.search", **history_query(QUESTION)), tools=True),
            need_more(dict(tool="timeline.search", **history_query(CLUE, after_time="2018-01-01")), tools=True),
            need_more(dict(tool="history.read", **ref), dict(tool="history.expand_neighbors", **ref), tools=True),
            sufficient(tools=True),
        ], budget, mode="tools")
        self.assertEqual(result["status"], "sufficient")
        self.assertEqual((budget.calls, budget.queries), (4, 4))
        self.assertIn("47 ohm", result["text"])
        self.assertIn("Where is the matching log?", result["text"])
        history_spans = [source for source in result["sources"] if source["kind"] == "history-span"]
        self.assertEqual({source["message_id"] for source in history_spans}, {mid, original["message_id"]})
        verify_answer_sources(current, result["sources"], self.directory)

    def test_planner_cannot_read_unobserved_ids_in_an_authorized_archive(self):
        current, first, _, _ = self.chain()
        for tool in ("history.read", "history.expand_neighbors"):
            with self.subTest(tool=tool):
                budget = RecallBudget()
                search = make_search(current, self.directory, query=QUESTION, budget=budget)
                self.assertIn("first", search.archives)
                result = self.recall(current, search, [need_more({"tool": tool, "conversation_id": "first",
                                      "message_id": first["messages"][0]["message_id"]}, tools=True)], budget, mode="tools")
                self.assertEqual(result["status"], "history-message-not-observed")
                self.assertEqual((budget.queries, result["sources"]), (0, []))

    def test_unassigned_chat_uses_explicit_group_and_fails_closed_on_revocation(self):
        current = self.chat("loose", "Current conversation.")
        explicit = self.chat("explicit", "Quartzrelay is authorized through the saved group.")
        self.chat("unselected", "Quartzrelay is in another loose chat.")
        save_group(self.directory, "selected", [explicit["id"]])
        current["recall_source_group"] = "selected"
        self.save(current)

        def revoke(prompt):
            self.assertIn("authorized through the saved group", prompt["raw_evidence"])
            self.assertNotIn("another loose chat", prompt["raw_evidence"])
            delete_group(self.directory, "selected")
            return sufficient()

        with patch.object(chat_directory, "discover", side_effect=AssertionError("unassigned chat tried discovery")):
            budget = RecallBudget()
            search = make_search(current, self.directory, query=QUESTION, budget=budget)
            result = self.recall(current, search, [need_more(history_query(CLUE)), revoke], budget)
        self.assertEqual(result["status"], "source-group-unavailable")
        self.assertEqual(result["sources"], [])

    def test_correction_during_discovery_invalidates_earlier_evidence(self):
        current, first, _, _ = self.chain()
        script = [need_more(history_query(QUESTION)), need_more(history_query(CLUE))]
        earlier_budget = RecallBudget()
        earlier_search = make_search(current, self.directory, query=QUESTION, budget=earlier_budget)
        earlier = self.recall(current, earlier_search, [*script, sufficient()], earlier_budget)
        self.assertEqual(earlier["status"], "sufficient")
        budget = RecallBudget()
        search = make_search(current, self.directory, query=QUESTION, budget=budget)
        discover = chat_directory.discover

        def correct(*args, **kwargs):
            first["messages"][0]["content"] = first["messages"][0]["content"].replace("quartzrelay", "quartzclock")
            self.save(first)
            return discover(*args, **kwargs)

        with patch.object(chat_directory, "discover", side_effect=correct):
            result = self.recall(current, search, script, budget)
        self.assertEqual(result["status"], "source-or-scope-changed")
        self.assertEqual((result["text"], result["sources"]), ("", []))
        with self.assertRaisesRegex(RecallStopped, "source-or-scope-changed"):
            verify_answer_sources(current, earlier["sources"], self.directory)


if __name__ == "__main__":
    unittest.main()
