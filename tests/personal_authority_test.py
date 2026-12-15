#!/usr/bin/env python3
"""Synthetic controls for personal context's explicitly reviewed memory boundary."""
from __future__ import annotations

import copy
import importlib.machinery
import importlib.util
import os
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class PersonalAuthorityTests(unittest.TestCase):
    def test_engineering_skill_actions_stay_disabled_even_with_prior_validation(self):
        from motoko_core.agentic import validate_action_record, execute_skill_tool_action, AgenticValidationError
        skill = {"slug": "retained-engineering", "kind": "engineering", "handler": "builtin:motoko_codebase_query"}
        for kind in ("skill_tool_run", "skill_handler_run"):
            action = {"schema": "motoko-action-v1", "kind": kind, "skill": skill["slug"], "tool": "demo"}
            with self.assertRaisesRegex(AgenticValidationError, "engineering skills are disabled"):
                validate_action_record(action, skill_resolver=lambda name: skill,
                                       approval_path=pathlib.Path(self.temp.name) / "approvals.json", preview=True)
        action["kind"] = "skill_tool_run"
        with self.assertRaisesRegex(AgenticValidationError, "engineering skills are disabled"):
            execute_skill_tool_action(action, {"status": "valid", "kind": "skill_tool_run"},
                                      skill_resolver=lambda name: skill,
                                      state_root=pathlib.Path(self.temp.name),
                                      approval_path=pathlib.Path(self.temp.name) / "approvals.json")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        env = patch.dict(os.environ, {"MOTOKO_STATE_HOME": self.temp.name + "/state",
                                     "MOTOKO_CONFIG_HOME": self.temp.name + "/config",
                                     "MOTOKO_TUI": "0"})
        env.start()
        self.addCleanup(env.stop)
        loader = importlib.machinery.SourceFileLoader("motoko_authority_fixture", str(ROOT / "motoko"))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        self.m = importlib.util.module_from_spec(spec)
        loader.exec_module(self.m)
        self.conv = self.m.new_conversation("Synthetic authority fixture")
        # These paired controls explicitly compare legacy publication with the
        # general engine's reviewed-memory boundary.
        self.conv["context_profile"] = "legacy"
        self.conv.update(title_kind="manual", messages=[
            {"role": "user", "content": "The synthetic lantern plan remains tentative."},
            {"role": "assistant", "content": "One hypothesis is that Orion prefers an earlier time."},
            {"role": "user", "content": "That remains only a hypothesis."},
            {"role": "assistant", "content": "Understood; no settled conclusion."},
        ])
        self.m.save_conversation(self.conv)

    def personal(self):
        self.conv["context_profile"] = "general-v1"
        self.m.save_conversation(self.conv)

    def automatic(self, text="The synthetic lantern plan is permanently confirmed."):
        self.m.add_memory(text, source="auto-model-proposed", derived_from="auto-memory",
                          conversation_id=self.conv["id"])
        return self.m.read_memory_rows()[0]

    def test_personal_filter_excludes_unreviewed_proposals_even_pinned_or_repeated(self):
        automatic = self.automatic()
        self.m.set_memory_pinned_text(automatic["id"], True)
        self.m.add_memory(automatic["text"], source="auto-model-proposed", derived_from="auto-memory")
        self.m.add_memory("The user explicitly prefers black coffee.", source="manual-chat")
        self.m.add_memory("The reviewed notebook is blue.", source="model-proposed", derived_from="memorize")
        self.m.add_memory("The imported address is on Cedar Street.", source="imported")
        regular, _ = self.m.render_memories_with_sources(self.conv, "lantern")
        self.assertIn("permanently confirmed", regular)
        self.personal()
        personal, sources = self.m.render_memories_with_sources(self.conv, "lantern")
        self.assertNotIn("permanently confirmed", personal)
        self.assertNotIn(automatic["id"], {row.get("id") for row in sources})
        self.assertIn("black coffee", personal)
        self.assertIn("reviewed notebook", personal)
        self.assertIn("Cedar Street", personal)
        self.assertTrue(self.m.unreviewed_automatic_memory(self.m.read_memory_rows()[0]))

    def test_project_move_fences_memory_edits_and_replayed_explicit_prompts(self):
        from motoko_core import chat_projects
        self.personal()
        directory = self.m.conversations_dir()
        original = chat_projects.create(directory, "Original")
        next_project = chat_projects.create(directory, "Next")
        self.m.chat_project_command(self.conv, "move", original["id"])
        self.m.add_memory("Earlier lamp observation", conversation_id=self.conv["id"])
        path = chat_projects.memory_file(directory, original["id"])
        row, = self.m.read_memory_rows_file(path)
        captured = copy.deepcopy(self.conv)
        self.m.chat_project_command(self.conv, "move", next_project["id"])
        with self.assertRaisesRegex(ValueError, "chat project changed"):
            self.m.edit_memory_text(row["id"], "Stale edit", conv=captured)
        with self.assertRaisesRegex(ValueError, "chat project changed"):
            self.m.save_explicit_user_memories("Remember that the draft was private.", captured["id"], conversation=captured)
        self.assertEqual(self.m.read_memory_rows_file(path), [row])
        self.assertFalse(self.m.read_memory_rows())
        self.assertFalse(chat_projects.memory_file(directory, next_project["id"]).exists())

    def test_stale_skill_formation_and_pending_approval_after_project_move(self):
        from motoko_core import chat_projects
        self.personal()
        candidate = {"name":"Fixture procedure", "description":"Inspect a sample", "body":"Inspect the sample first."}
        added, = self.m.add_skill_suggestions([candidate], conversation_id=self.conv["id"])
        self.m.chat_project_command(self.conv, "move", chat_projects.create(self.m.conversations_dir(), "Private")["id"])
        self.assertFalse(self.m.add_skill_suggestions([dict(candidate, name="Stale inference")], conversation_id=self.conv["id"]))
        with self.assertRaisesRegex(ValueError, "source is unavailable"):
            self.m.accept_skill_suggestion_text(added["id"])
        self.m.chat_project_command(self.conv, "remove", "")
        self.assertFalse(self.m.add_skill_suggestions([candidate], conversation_id=self.conv["id"]))
        text = "/skill learn fixture --description Demo --body 'Hidden observation'"
        _, command = self.m.skill_mutation_command_request(text, self.conv)
        with self.assertRaisesRegex(ValueError, "realm skill"):
            command()

    def test_explicit_realm_publication_keeps_review_and_checks_exact_source(self):
        from motoko_core import chat_projects
        from motoko_core.history_search import HistorySearch, RecallStopped
        self.personal()
        directory = self.m.conversations_dir()
        project = chat_projects.create(directory, "Private")
        self.m.chat_project_command(self.conv, "move", project["id"])
        cid = self.conv["id"]
        search = HistorySearch({cid: self.m.conversation_path(cid)}, authorized=lambda **kwargs: [cid])
        message = self.conv["messages"][0]
        span = search.read(cid, message["message_id"], end=8)
        refs = [{key: span[key] for key in ("conversation_id", "message_id", "content_sha256", "start", "end", "span_sha256")}]
        self.m.add_memory_locked("The reviewed observation.", source="manual-chat", proposal_id="test-review",
                                 source_refs=refs, conversation_id=cid)
        source_path = chat_projects.memory_file(directory, project["id"])
        source, = self.m.read_memory_rows_file(source_path)
        _, publish = self.m.memory_mutation_command_request("/remember --realm --from " + source["id"], self.conv)
        self.assertIn("Published", publish())
        self.assertIn("already exists", publish())
        publication, = self.m.read_memory_rows()
        self.assertEqual(publication["source_refs"], refs)
        self.assertEqual(publication["operator_reviewed_at"], source["operator_reviewed_at"])
        self.assertNotEqual(publication["id"], source["id"])
        self.assertNotIn("chat_project_id", publication)
        self.assertEqual(publication["published_from"]["project_id"], project["id"])
        self.assertEqual(self.m.read_memory_rows_file(source_path), [source])
        message["content"] = "Source corrected."
        self.m.save_conversation(self.conv)
        with self.assertRaises(RecallStopped):
            publish()
        self.assertEqual(self.m.read_memory_rows(), [publication])

    def test_former_project_chat_cannot_resume_legacy_global_fact_job(self):
        from motoko_core import chat_projects
        self.m.enqueue_memory_proposal(self.conv, message_count=4)
        legacy = copy.deepcopy(self.conv)
        self.personal()
        project = chat_projects.create(self.m.conversations_dir(), "Private")
        self.m.chat_project_command(self.conv, "move", project["id"])
        self.m.chat_project_command(self.conv, "remove", "")
        self.conv["context_profile"] = "legacy"
        self.m.save_conversation(self.conv)
        with patch.object(self.m, "prepare_route_residency_for_request", side_effect=AssertionError("unexpected inference")):
            self.m.run_queued_memory_proposals(current_conv=legacy)
        self.assertEqual(self.m.read_memory_proposal_queue()[0]["status"], "skipped")
        self.assertIsNone(self.m.save_memory_proposals_from_conversation(legacy, ["Former project fact"]))
        self.assertFalse(self.m.read_memory_rows())

    def test_curator_feedback_cannot_publish_across_origin_move(self):
        from motoko_core import chat_projects
        self.personal()
        candidate = {"name": "Feedback procedure", "description": "Review feedback", "body": "Inspect the sample.",
                     "feedback_conversation_id": self.conv["id"]}
        pending, = self.m.add_skill_suggestions([candidate], conversation_id="skill-curator")
        project = chat_projects.create(self.m.conversations_dir(), "Private")
        self.m.chat_project_command(self.conv, "move", project["id"])
        self.assertFalse(self.m.add_skill_suggestions([dict(candidate, name="More feedback")], conversation_id="skill-curator"))
        with self.assertRaisesRegex(ValueError, "source is unavailable"):
            self.m.accept_skill_suggestion_text(pending["id"])

    def test_project_queue_keeps_changed_draft_for_review_without_automatic_inference(self):
        from collections import deque
        from types import SimpleNamespace
        from motoko_core import chat_projects
        self.personal()
        directory = self.m.conversations_dir()
        project = chat_projects.create(directory, "Origin")
        self.m.chat_project_command(self.conv, "move", project["id"])
        board = SimpleNamespace(conv=self.conv, pending_prompts=deque(), input_buffer="Existing draft",
                                append=lambda *args: None)
        self.m.LocalConversationBackend.queue_prompt(board, "Queued under earlier policy", "queued")
        chat_projects.edit(directory, project["id"], "instructions", "Updated guidance")
        self.assertIsNone(self.m.LocalConversationBackend.pop_next_queued_prompt(board))
        saved = self.m.load_conversation_exact(self.conv["id"])
        self.assertEqual(self.m.queued_prompt_texts(saved), [])
        self.assertEqual(self.m.queued_prompt_texts(saved, include_held=True), ["Queued under earlier policy"])
        self.assertEqual(board.input_buffer, "Existing draft")
        self.assertEqual(self.m.clear_queued_prompt_records(saved), 1)

    def test_project_working_job_revalidates_its_captured_policy_before_inference(self):
        from motoko_core import chat_projects, working_state
        self.personal()
        directory = self.m.conversations_dir()
        project = chat_projects.create(directory, "Policy")
        self.m.chat_project_command(self.conv, "move", project["id"])
        capture = lambda chat: chat_projects.automatic_policy(directory, chat)
        working_state.enqueue(self.conv, project_policy=capture(self.conv))
        self.m.save_conversation(self.conv)
        chat_projects.edit(directory, project["id"], "instructions", "Reviewed update")
        result = working_state.maintain(self.conv, load=self.m.load_conversation_exact, save=self.m.save_conversation,
            source_lock=self.m.memory_source_mutation_lock, search_factory=lambda *args: self.fail("unexpected search"),
            model_call=lambda **kwargs: self.fail("unexpected inference"), policy_for=capture)
        self.assertEqual(result["status"], "superseded")
        self.assertEqual(self.m.load_conversation_exact(self.conv["id"])["working_state_job"]["status"], "superseded")

    def test_explicit_remember_approves_actual_wording_and_preserves_origin(self):
        original = self.automatic("Orion likes the quiet library meeting on Fridays.")
        self.personal()
        corrected = "Orion dislikes the quiet library meeting on Fridays."
        self.assertEqual(self.m.save_explicit_user_memories("Remember that " + corrected, self.conv["id"]), 1)
        rows = self.m.read_memory_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], original["id"])
        self.assertEqual(rows[0]["text"], corrected)
        self.assertEqual(rows[0]["source"], "auto-model-proposed")
        self.assertEqual(rows[0]["operator_review_source"], "explicit-chat")
        self.assertFalse(self.m.unreviewed_automatic_memory(rows[0]))
        self.assertIn("operator review:", self.m.format_memories(verbose=True))
        self.assertIn(corrected, self.m.render_memories_with_sources(self.conv, "Orion")[0])

    def test_explicit_edit_reviews_but_malformed_review_metadata_does_not(self):
        original = self.automatic()
        self.m.edit_memory_text(original["id"], "The lantern plan was explicitly corrected.")
        row = self.m.read_memory_rows()[0]
        self.assertFalse(self.m.unreviewed_automatic_memory(row))
        for stamp in (True, "not a date", "", None):
            self.assertTrue(self.m.unreviewed_automatic_memory(dict(row, operator_reviewed_at=stamp)))
        for source in ([], {}, True, None):
            self.assertTrue(self.m.unreviewed_automatic_memory(dict(row, operator_review_source=source)))

    def test_personal_maintenance_does_not_enqueue_fact_extraction(self):
        self.personal()
        with patch.object(self.m, "should_generate_conversation_title", return_value=False), \
                patch.object(self.m, "upgrade_skills", return_value={}), \
                patch.object(self.m, "skill_review_triggers", return_value=[]), \
                patch.object(self.m, "propose_memories_bounded", side_effect=AssertionError("unexpected fact extraction")):
            self.m.auto_maintain_conversation(self.conv)
        self.assertEqual(self.m.read_memory_proposal_queue(), [])
        self.assertEqual(self.m.read_memory_rows(), [])

    def test_old_personal_queue_is_skipped_when_drained_from_another_conversation(self):
        self.m.enqueue_memory_proposal(self.conv, message_count=4)
        self.personal()
        with patch.object(self.m, "prepare_route_residency_for_request", side_effect=AssertionError("unexpected residency")), \
                patch.object(self.m, "propose_memories_bounded", side_effect=AssertionError("unexpected model")):
            self.m.run_queued_memory_proposals()
        self.assertEqual(self.m.read_memory_proposal_queue()[0]["status"], "skipped")
        self.assertEqual(self.m.read_memory_rows(), [])

    def test_live_profile_is_checked_before_model_even_when_current_snapshot_is_stale(self):
        self.m.enqueue_memory_proposal(self.conv, message_count=4)
        stale = copy.deepcopy(self.conv)
        self.personal()
        with patch.object(self.m, "propose_memories_bounded", side_effect=AssertionError("stale profile reached model")):
            self.m.run_queued_memory_proposals(current_conv=stale)
        self.assertEqual(self.m.read_memory_proposal_queue()[0]["status"], "skipped")

    def test_profile_enabled_during_model_call_prevents_publication_and_stale_save(self):
        self.m.enqueue_memory_proposal(self.conv, message_count=4)
        def proposal(*args, **kwargs):
            other_process = self.m.load_conversation_exact(self.conv["id"])
            other_process["context_profile"] = "general-v1"
            self.m.save_conversation(other_process)
            return ["The synthetic hypothesis became an unreviewed fact."]
        with patch.object(self.m, "prepare_route_residency_for_request", return_value=[]), \
                patch.object(self.m, "propose_memories_bounded", side_effect=proposal):
            self.m.run_queued_memory_proposals(current_conv=self.conv)
        self.assertEqual(self.m.read_memory_rows(), [])
        self.assertEqual(self.m.read_memory_proposal_queue()[0]["status"], "skipped")
        latest = self.m.load_conversation_exact(self.conv["id"])
        self.assertEqual(latest["context_profile"], "general-v1")
        self.assertNotIn("last_auto_memory_message_count", latest)

    def test_direct_automatic_publication_respects_personal_profile_and_default_control(self):
        self.assertEqual(self.m.save_memory_proposals_from_conversation(self.conv, ["An ordinary default memory."]), 1)
        self.personal()
        self.assertIsNone(self.m.save_memory_proposals_from_conversation(self.conv, ["A forbidden personal fact."]))
        self.assertEqual(len(self.m.read_memory_rows()), 1)

    def test_profile_is_labeled_as_fallible_only_for_conversation_context(self):
        profile = {"text": "An older model interpretation.", "memory_ids": [], "conversation_ids": []}
        with patch.object(self.m, "load_profile_dossier", return_value=profile):
            ordinary, _ = self.m.render_profile_with_sources()
            personal, _ = self.m.render_profile_with_sources(project_scope={"mode": "personal-conversation", "roots": []})
        self.assertEqual(ordinary, profile["text"])
        self.assertIn("Fallible model-generated profile", personal)
        self.assertIn("not reviewed fact", personal)
        self.assertIn(profile["text"], personal)


if __name__ == "__main__":
    unittest.main()
