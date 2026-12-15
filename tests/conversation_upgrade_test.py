#!/usr/bin/env python3
"""Application-owned upgrades and explicit source groups, using synthetic state."""
from __future__ import annotations

import copy
import importlib.machinery
import importlib.util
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
from motoko_core.conversation_upgrade import upgrade_conversation
from motoko_core.conversation_runtime import make_search, selected_conversation_ids
from motoko_core.episodic_history import load_history_snapshot, current_history_rows
from motoko_core.history_search import RecallStopped
from motoko_core.source_groups import read_group, save_group, delete_group


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = patch.dict(os.environ, {
            "MOTOKO_STATE_HOME": self.temp.name + "/state",
            "MOTOKO_CONFIG_HOME": self.temp.name + "/config",
            "MOTOKO_TUI": "0",
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        loader = importlib.machinery.SourceFileLoader("motoko_upgrade_fixture", str(ROOT / "motoko"))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        self.m = importlib.util.module_from_spec(spec)
        loader.exec_module(self.m)
        self.conv = self.chat("Current synthetic conversation")

    def chat(self, title):
        conv = self.m.new_conversation(title)
        conv["messages"] = [{"role": "user", "content": "The synthetic meeting is on Thursday."}]
        self.m.save_conversation(conv)
        return conv

    def old(self):
        self.conv.pop("conversation_engine_version", None)
        self.conv.pop("context_profile", None)
        self.conv.pop("recall_mode", None)
        self.m.save_conversation(self.conv)
        return self.conv

    def test_new_default_and_removed_personal_interface(self):
        self.assertEqual(self.conv["context_profile"], "general-v1")
        self.assertEqual(self.conv["recall_mode"], "auto")
        self.assertIsNone(self.m.recall_command_request("/personal on", self.conv))
        for args in (["chat", "--profile", "personal"], ["personal", "example", "status"]):
            proc = subprocess.run([sys.executable, str(ROOT / "motoko"), *args],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2, proc.stderr)

    def test_resume_preserves_data_and_acknowledges_notice_once(self):
        conv = self.old()
        conv["context_items"] = [{"kind": "index", "id": "synthetic-index"}]
        conv["working_notes"] = {"schema": "working-notes-v1", "revision": 0, "items": []}
        self.m.save_conversation(conv)
        before = copy.deepcopy(conv)
        path = self.m.conversation_path(conv["id"])
        rows = current_history_rows(path)
        result = self.m.prepare_conversation_resume(conv)
        for field in ("id", "messages", "context_items", "working_notes", "context_window"):
            self.assertEqual(result[field], before[field])
        self.assertEqual(current_history_rows(path), rows)
        self.assertIn("general conversation engine", self.m.conversation_upgrade_notice(result))
        again = self.m.prepare_conversation_resume(result)
        self.assertEqual(self.m.conversation_upgrade_notice(again), "")
        self.assertEqual(again["history_revision"], result["history_revision"])

    def test_experimental_fields_migrate_but_are_not_public_aliases(self):
        conv = self.old()
        conv.update(context_profile="personal-v1", personal_recall_mode="tools",
                    personal_history_sources=["synthetic-other"])
        self.assertTrue(upgrade_conversation(conv))
        self.assertEqual(conv["recall_mode"], "tools")
        self.assertEqual(conv["recall_history_sources"], ["synthetic-other"])
        self.assertNotIn("personal_history_sources", conv)
        self.assertFalse(upgrade_conversation(conv))

    def test_unknown_or_conflicting_metadata_does_not_mutate(self):
        for changes in ({"conversation_engine_version": 99}, {"context_profile": "unknown-v7"},
                        {"personal_recall_mode": "tools", "recall_mode": "off"}):
            conv = dict(self.old(), **changes)
            before = copy.deepcopy(conv)
            with self.assertRaises(ValueError):
                upgrade_conversation(conv)
            self.assertEqual(conv, before)

    def test_failed_save_and_retry_do_not_change_raw_history(self):
        conv = self.old()
        path = self.m.conversation_path(conv["id"])
        before = load_history_snapshot(path)
        with patch.object(self.m, "save_conversation_record", side_effect=OSError("interrupted before commit")):
            with self.assertRaises(OSError):
                self.m.prepare_conversation_resume(conv)
        self.assertEqual(load_history_snapshot(path), before)
        self.assertEqual(self.m.prepare_conversation_resume(conv)["messages"], before["messages"])

    def test_explicit_legacy_survives_resume_and_new(self):
        self.m.recall_command_text(self.conv, "off")
        resumed = self.m.prepare_conversation_resume(self.conv)
        self.assertEqual(resumed["context_profile"], "legacy")
        self.assertEqual(self.m.start_new_conversation_from_current(resumed)["context_profile"], "legacy")

    def test_group_use_inheritance_and_revocation(self):
        other = self.chat("Other synthetic conversation")
        self.m.recall_command_text(self.conv, "groups save work " + other["id"])
        self.m.recall_command_text(self.conv, "groups use work")
        directory = self.m.conversations_dir()
        self.assertEqual(selected_conversation_ids(self.conv, directory), [self.conv["id"], other["id"]])
        search = make_search(self.conv, directory)
        token = search.scope_token()
        self.m.recall_command_text(self.conv, "groups save work " + self.conv["id"])
        with self.assertRaises(RecallStopped):
            search.verify(token)
        new = self.m.start_new_conversation_from_current(self.conv)
        self.assertEqual(new["recall_source_group"], "work")
        self.assertNotIn("recall_source_group", self.chat("Unrelated"))

    def test_group_recreation_changes_generation_and_clear_recovers(self):
        directory = self.m.conversations_dir()
        first = save_group(directory, "work", [self.conv["id"]])
        delete_group(directory, "work")
        second = save_group(directory, "work", [self.conv["id"]])
        self.assertNotEqual(first["generation"], second["generation"])
        self.m.recall_command_text(self.conv, "groups use work")
        self.m.recall_command_text(self.conv, "groups delete work")
        with self.assertRaises(ValueError):
            make_search(self.conv, directory)
        self.m.recall_command_text(self.conv, "groups clear")
        self.assertEqual(selected_conversation_ids(self.conv, directory), [self.conv["id"]])

    def test_group_validation_is_bounded_and_exact(self):
        for command in ("groups save work ../../outside", "groups save work missing-id",
                        "groups save ../outside " + self.conv["id"],
                        "groups save work " + " ".join([self.conv["id"]] * 9)):
            with self.assertRaises(ValueError):
                self.m.recall_command_text(self.conv, command)
        with self.assertRaises(ValueError):
            read_group(self.m.conversations_dir(), "work")

    def test_notes_commands_keep_drafts_separate_from_durable_memory(self):
        from motoko_core.working_state import enqueue
        enqueue(self.conv)
        self.m.save_conversation(self.conv)
        message_id = self.conv["messages"][0]["message_id"]
        result = {"drafts": [{"kind": "open_question", "text": "Confirm the meeting location.",
                               "message_ids": [message_id]}],
                  "proposals": [{"kind": "decision", "text": "The meeting is on Thursday.",
                                  "message_ids": [message_id]}]}
        with patch.object(self.m, "call_model", return_value=json.dumps(result)):
            report = self.m.maintain_conversation_working_state(self.conv)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(self.m.read_memory_rows(), [])
        listing = json.loads(self.m.notes_command_text(self.conv, "list"))
        self.assertEqual(len(listing["temporary_drafts"]), 1)
        proposal_id = listing["pending_memory_review"][0]["id"]
        self.m.notes_command_text(self.conv, "approve " + proposal_id)
        memory = self.m.read_memory_rows()
        self.assertEqual(len(memory), 1)
        self.assertEqual(memory[0]["review_proposal_id"], proposal_id)
        self.assertTrue(memory[0]["source_refs"])
        self.assertEqual(self.conv["memory_review_proposals"], [])
        # Retrying a memory write after interruption cannot add another record.
        with self.m.memory_source_mutation_lock():
            self.m.add_memory_locked(memory[0]["text"], source="manual-chat", proposal_id=proposal_id)
        self.assertEqual(len(self.m.read_memory_rows()), 1)

    def test_notes_plain_text_editing_and_failed_review_leave_chat_usable(self):
        self.m.notes_command_text(self.conv, "add Check the meeting location.")
        note = self.conv["working_notes"]["items"][0]
        self.m.notes_command_text(self.conv, "edit " + note["id"] + " Confirm the updated location.")
        self.assertEqual(self.conv["working_notes"]["items"][0]["text"], "Confirm the updated location.")
        with self.assertRaises(ValueError):
            self.m.notes_command_text(self.conv, "approve missing")
        self.m.notes_command_text(self.conv, "remove " + note["id"])
        self.assertEqual(self.conv["working_notes"]["items"], [])
        self.assertIsNotNone(self.m.shared_command_request("/notes list", self.conv))


if __name__ == "__main__":
    unittest.main()
