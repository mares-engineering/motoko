#!/usr/bin/env python3
"""Production evidence adapters using synthetic files, archives and memories."""
from __future__ import annotations

import contextlib
import copy
import datetime
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from motoko_core.history_search import RecallBudget, RecallStopped
from motoko_core.source_access import SOURCE_BOUNDARY_VERSION
from motoko_core.conversation_runtime import answer_guard, remember_answer_services, ConversationSourceChanged


class ConversationEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {
            "MOTOKO_STATE_HOME": str(self.root / "state"), "MOTOKO_CONFIG_HOME": str(self.root / "config"),
            "MOTOKO_TUI": "0", "MOTOKO_VECTOR_RERANK": "0", "MOTOKO_VECTOR_RETRIEVAL": "0"}))
        loader = importlib.machinery.SourceFileLoader("motoko_evidence_fixture", str(ROOT / "motoko"))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        self.m = importlib.util.module_from_spec(spec)
        loader.exec_module(self.m)
        self.documents = self.root / "documents"
        self.documents.mkdir()
        self.stack.enter_context(patch.object(self.m, "allowed_dirs", return_value=[self.documents]))
        self.stack.enter_context(patch.object(self.m, "require_permission", return_value=None))
        self.conv = self.m.new_conversation("Synthetic evidence")
        self.conv["messages"] = [{"role": "user", "content": "We used to meet on Thursday."}]
        self.m.save_conversation(self.conv)
        self.catalog = self.m.conversation_artifact_catalog()

    def index(self, contents, *, name="journal.org", contained=True, owned=False):
        path = self.documents / name
        path.write_text("\n".join(contents))
        chunks = []
        for i, text in enumerate(contents):
            chunk = {"id": f"1.{i}", "path": str(path), "chunk": i,
                     "summary": "Synthetic source summary", "content_sha256": hashlib.sha256(text.encode()).hexdigest()}
            if owned:
                cache = self.m.indexes_dir() / f"chunk-{i}.txt"
                cache.write_text(text)
                chunk["content_path"] = cache.name
            else:
                chunk["content"] = text
            chunks.append(chunk)
        file = {"path": str(path), "chunks": chunks, "summary": "Synthetic journal",
                "source_boundary": SOURCE_BOUNDARY_VERSION, "source_root": str(self.documents),
                "fingerprint": {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}}
        index = {"id": "synthetic", "name": "Synthetic journal", "root": str(self.documents),
                 "files": [file], "selection_policy": {"source_boundary": SOURCE_BOUNDARY_VERSION} if contained else {}}
        source = self.m.indexes_dir() / "synthetic.json"
        source.write_text(json.dumps(index))
        self.conv["context_items"] = [{"kind": "index", "id": "synthetic"}]
        self.m.save_conversation(self.conv)
        for _ in range(100):
            result = self.catalog.maintain("index:synthetic", source, enrich=self.m.enrich_conversation_projection,
                                          max_bytes=32768 if source.stat().st_size > 10000 else 127, max_records=2)
            if result["ready"]:
                return path, source
        self.fail(str(result))

    def services(self):
        return self.m.make_conversation_evidence_services(self.conv, RecallBudget())

    def large_chat(self):
        return ({"route": "chat", "catalog_route": "synthetic-large", "model": "synthetic-large",
                 "ctx_size": 262144, "endpoint": "http://127.0.0.1:9/v1/chat/completions"},
                {"prompt_tokens_estimate": 100, "prompt_budget_tokens": 196608})

    def test_project_pages_follow_member_activity_and_operator_edits(self):
        from motoko_core import chat_directory, chat_projects
        from motoko_core.episodic_history import save_history_snapshot
        directory = self.m.conversations_dir()
        older = chat_projects.create(directory, "A", exported_id="g-p-" + "0"*32)
        newer = chat_projects.create(directory, "Z", exported_id="g-p-" + "1"*32)
        for project, updated in ((newer, "2024-01-03T00:00:00Z"), (older, "2024-01-02T00:00:00Z")):
            chat = self.m.new_conversation("Member")
            chat_projects.assign(chat, project)
            chat["messages"] = [{"role": "user", "content": "Saved"}]
            self.m.save_conversation(chat)
            save_history_snapshot(chat, directory / (chat["id"]+".json"), updated=updated)
        def first_two():
            first = chat_directory.browse(directory, size=1)
            second = chat_directory.browse(directory, first["next"], size=1)
            ids = [row["id"] for row in first["items"] + second["items"]]
            self.assertEqual(ids, [row["id"] for row in chat_projects.page(directory)])
            return ids
        self.assertEqual(first_two(), [newer["id"], older["id"]])
        chat_projects.edit(directory, older["id"], "rename", "Renamed")
        self.assertEqual(first_two(), [older["id"], newer["id"]])

    def test_project_membership_shared_sources_and_current_publications(self):
        from motoko_core import chat_projects, chat_directory
        from motoko_core.episodic_history import read_current_message
        directory = self.m.conversations_dir()
        project = chat_projects.create(directory, "Lab")
        other = chat_projects.create(directory, "Lab")
        original = read_current_message(self.m.conversation_path(self.conv["id"]), self.conv["messages"][0]["message_id"])
        self.m.chat_project_command(self.conv, "move", project["id"])
        self.m.chat_project_command(self.conv, "rename", "Expedition")
        self.assertEqual(chat_projects.for_chat(directory, self.conv)["name"], "Expedition")
        self.assertEqual(chat_projects.read(directory, other["id"])["name"], "Lab")
        self.assertEqual(read_current_message(self.m.conversation_path(self.conv["id"]),
            original["message_id"])["content_sha256"], original["content_sha256"])
        self.assertEqual(chat_directory.browse(directory, "@"+project["id"])["items"][0]["id"], self.conv["id"])
        self.m.chat_project_command(self.conv, "instructions", "Report in metric units.")
        path = self.documents / "schedule.txt"
        path.write_text("Synthetic departure at dawn.")
        self.m.chat_project_command(self.conv, "add-source", "file " + str(path))
        self.assertFalse(self.conv["context_items"])
        self.m.add_memory("Blue compass", conversation_id=self.conv["id"])
        self.m.add_memory("Blue compass", conversation_id=self.conv["id"], realm_wide=True)
        self.assertEqual(len(self.m.read_memory_rows()), 1)
        local = chat_projects.memory_file(directory, project["id"])
        local_id = self.m.read_memory_rows_file(local)[0]["id"]
        self.m.edit_memory_text(local_id, "Bronze compass", conv=self.conv)
        self.assertEqual(self.m.read_memory_rows_file(local)[0]["text"], "Bronze compass")
        child = self.m.start_new_conversation_from_current(self.conv, "Sibling")
        self.assertEqual(child["chat_project_id"], project["id"])
        budget = RecallBudget()
        services = self.m.make_conversation_evidence_services(child, budget)
        self.assertIn("documents", services.providers)
        self.assertIn("project", services.providers["memory"].providers)
        self.m.chat_project_command(child, "move", self.conv["id"]+" "+other["id"])
        self.assertEqual(self.m.read_memory_rows_file(local)[0]["chat_project_id"], project["id"])
        self.m.chat_project_command(child, "remove", self.conv["id"])
        self.assertFalse(chat_directory.formation_allowed(directory, self.conv["id"]))

    def test_project_formation_admission_precedes_profile_limit_and_survives_directory_loss(self):
        from motoko_core import chat_projects, chat_directory
        directory = self.m.conversations_dir()
        local = chat_projects.create(directory, "Project notes")
        for i in range(self.m.PROFILE_SOURCE_CONVERSATIONS + 2):
            chat = self.m.new_conversation("Synthetic restricted note")
            chat_projects.assign(chat, local)
            chat["messages"] = [{"role":"user", "content":"Synthetic restricted fact."}]
            self.m.save_conversation(chat)
        with patch.object(self.m, "list_conversations", side_effect=AssertionError("unbounded transcript scan")):
            material, _, ids, _ = self.m.profile_source_snapshot()
        self.assertIn(self.conv["id"], ids)
        self.assertNotIn("Synthetic restricted fact", material)
        (directory / chat_directory.NAME).unlink()
        self.assertFalse(chat_directory.formation_allowed(directory, chat["id"]))
        self.assertTrue(chat_directory.formation_allowed(directory, self.conv["id"]))
        for _ in range(32):
            chat_directory.backfill(directory)
            if not chat_directory.missing_inventory(directory):
                break
        self.assertFalse(chat_directory.missing_inventory(directory))
        root = chat_directory.browse(directory)["items"]
        self.assertEqual([r["id"] for r in root], [local["id"], self.conv["id"]])

    def test_project_resume_matches_unicode_titles_without_collapsing_duplicate_names(self):
        from motoko_core import chat_directory, chat_projects
        directory = self.m.conversations_dir()
        project = chat_projects.create(directory, "Notes")
        identifiers = set()
        for _ in range(2):
            chat = self.m.new_conversation("Café des étoiles")
            chat_projects.assign(chat, project)
            chat["messages"] = [{"role": "user", "content": "Synthetic note"}]
            self.m.save_conversation(chat)
            identifiers.add(chat["id"])
        self.assertEqual(len(identifiers), 2)
        choices = chat_directory.find_chats(directory, "CAFÉ DES ÉTOILES")
        self.assertEqual({row["value"] for row in choices}, identifiers)
        self.assertTrue(all(row["label"] == "Café des étoiles" for row in choices))

    def test_project_sibling_directory_recovers_old_chat_and_revokes_move(self):
        from motoko_core import chat_directory, chat_projects
        from motoko_core.conversation_runtime import fresh_window, make_search
        directory = self.m.conversations_dir()
        project = chat_projects.create(directory, "Lab")
        target = self.conv
        self.m.chat_project_command(target, "move", project["id"])
        for i in range(201):
            chat = self.m.new_conversation("Untitled fixture")
            chat["id"] = f"synthetic-{200-i:03d}"
            chat_projects.assign(chat, project)
            chat["messages"] = [{"role": "user", "content": "Survey marker pending"}]
            if i == 0:
                chat["messages"] = [{"role": "user", "content": "Survey marker pending"} for _ in range(36)]
                chat["messages"][17]["content"] = "Survey marker celadon"
            self.m.save_conversation(chat)
            if i == 0:
                planted_id = chat["messages"][17]["message_id"]
                fresh_window(chat, path=self.m.conversation_path(chat["id"]), updated="2041-01-01", keep_messages=0)
        for _ in range(240):
            result = chat_directory.maintain_siblings(directory, RecallBudget())
            if result.get("status") == "sweep-complete" and not result["pending"]:
                break
        budget = RecallBudget()
        search = make_search(target, directory, query="survey marker celadon", budget=budget)
        hits = search.search("celadon", current_id=target["id"], scope="all_conversations", budget=budget)
        self.assertEqual(hits[0]["conversation_id"], "synthetic-200")
        self.assertIn(planted_id, [row["message_id"] for row in hits[0]["rows"]])
        self.assertLessEqual(len(search.archives), 16)
        self.assertTrue(search.project_coverage["capped"])
        token = search.scope_token(budget)
        self.m.chat_project_command(target, "remove", "synthetic-200")
        with self.assertRaises(RecallStopped):
            search.verify(token, budget)

    def test_project_vocabulary_reconciles_corrections_and_checks_source_owner_on_read(self):
        from motoko_core import chat_directory, chat_projects
        from motoko_core.conversation_runtime import make_search
        from motoko_core.episodic_history import history_path
        directory = self.m.conversations_dir()
        first = chat_projects.create(directory, "First")
        second = chat_projects.create(directory, "Second")
        self.m.chat_project_command(self.conv, "move", first["id"])
        sibling = self.m.start_new_conversation_from_current(self.conv, "Sibling")
        sibling["messages"] = [{"role":"user","content":"Vermilion flag"}]
        self.m.save_conversation(sibling)
        for _ in range(4):
            chat_directory.maintain_siblings(directory, RecallBudget())
        self.assertIn(sibling["id"], chat_directory.discover(directory, first["id"], "vermilion", RecallBudget(), 8))
        sibling["messages"][0]["content"] = "Tangerine flag"
        self.m.save_conversation(sibling)
        for _ in range(4):
            chat_directory.maintain_siblings(directory, RecallBudget())
        self.assertNotIn(sibling["id"], chat_directory.discover(directory, first["id"], "vermilion", RecallBudget(), 8))
        self.assertIn(sibling["id"], chat_directory.discover(directory, first["id"], "tangerine", RecallBudget(), 8))
        path = history_path(self.m.conversation_path(sibling["id"]))
        self.m.chat_project_command(sibling, "move", second["id"])
        import shutil
        backup = self.root / "restored.sqlite"
        shutil.copyfile(path, backup)
        self.m.chat_project_command(sibling, "move", first["id"])
        for _ in range(4):
            chat_directory.maintain_siblings(directory, RecallBudget())
        search = make_search(self.conv, directory, query="tangerine")
        self.assertIn(sibling["id"], search.archives)
        # An archive restore can precede its navigation projection. The original
        # text and message identity still match; the canonical owner no longer does.
        os.replace(backup, path)
        with self.assertRaises(RecallStopped):
            search.read(sibling["id"], sibling["messages"][0]["message_id"], budget=RecallBudget())
        for _ in range(6):
            chat_directory.backfill(directory)
        self.assertNotIn(sibling["id"], [r["id"] for r in chat_directory.listing(directory, project=first["id"])])
        self.assertIn(sibling["id"], [r["id"] for r in chat_directory.listing(directory, project=second["id"])])

    def test_prefix_fork_recalls_later_sibling_passage_and_stops_stream_after_correction(self):
        from motoko_core import chat_directory, chat_projects
        from motoko_core.conversation_runtime import make_search
        from motoko_core.episodic_history import fork_history_snapshot, read_current_message
        directory = self.m.conversations_dir()
        project = chat_projects.create(directory, "Survey")
        self.m.chat_project_command(self.conv, "move", project["id"])
        self.conv["messages"].append({"role": "user", "content": "Survey notes. " * 5800 + "staurolite"})
        self.m.save_conversation(self.conv)
        path = self.m.conversation_path(self.conv["id"])
        first = read_current_message(path, self.conv["messages"][0]["message_id"])
        endpoint = {"conversation": self.conv["id"], "message_id": first["message_id"],
                    "digest": first["content_sha256"], "ordinal": 0, "role": "user"}
        child = fork_history_snapshot(path, directory / "child.json", title=None, updated="2041-01-02",
                                      expected_revision=self.conv["history_revision"], through=endpoint)
        self.assertEqual(len(child["messages"]), 1)
        self.assertEqual(child["messages"][0]["message_id"], first["message_id"])
        for _ in range(90):
            step = chat_directory.maintain_siblings(directory, RecallBudget(max_vm_steps=500000))
            if step.get("status") == "sweep-complete" and not step["pending"]:
                break
        else:
            self.fail("large-message sibling routing did not finish")
        search = make_search(child, directory, query="staurolite")
        self.assertIn(self.conv["id"], search.archives)
        hits = search.search("staurolite", current_id=child["id"], scope="all_conversations", budget=RecallBudget())
        last = self.conv["messages"][-1]
        span = next(r for h in hits for r in h["rows"] if "staurolite" in r["content"])
        self.assertEqual((span["message_id"], span["conversation_id"]), (last["message_id"], self.conv["id"]))
        guard = answer_guard(child, [dict(span, kind="history-span")], directory)
        last["content"] = "Corrected observation."
        self.m.save_conversation(self.conv)
        with self.assertRaises(ConversationSourceChanged):
            guard(force=True)
        for _ in range(6):
            chat_directory.maintain_siblings(directory, RecallBudget())
        self.assertFalse(chat_directory.discover(directory, project["id"], "staurolite", RecallBudget(), 8))
        report = json.loads(self.m.recall_command_text(child, "status"))
        self.assertEqual(report["chat_project"]["sibling_history"]["indexed_siblings"], 1)

    def test_oversized_siblings_converge_when_the_project_exceeds_the_digest_cache(self):
        from motoko_core import chat_directory, chat_projects, history_passages
        directory = self.m.conversations_dir()
        project = chat_projects.create(directory, "Survey")
        for n in range(4):
            chat = self.m.new_conversation("Survey record")
            chat_projects.assign(chat, project)
            chat["messages"] = [{"role": "user", "content": "Survey notes. " * 5800 + f"mineral{n}"}]
            self.m.save_conversation(chat)
        with patch.object(history_passages, "HASH_CACHE_LIMIT", 2):
            for _ in range(120):
                step = chat_directory.maintain_siblings(directory, RecallBudget(max_vm_steps=500000))
                if step.get("status") == "sweep-complete" and not step["pending"]:
                    break
            else:
                self.fail("concurrent oversized sibling checksums did not converge")
        self.assertEqual(chat_directory.routing_status(directory, project["id"], "", RecallBudget())["indexed_siblings"], 4)

    def test_v1_navigation_upgrade_recovers_sqlite_only_chat_and_native_recency(self):
        import sqlite3
        from motoko_core import chat_directory, chat_projects
        from motoko_core.episodic_history import history_path, save_history_snapshot
        directory = self.m.conversations_dir()
        project = chat_projects.create(directory, "Navigation")
        for cid, date in (("chat-a", "2041-01-03T08:30:00+09:00"), ("chat-b", "2041-01-03T01:00:00Z")):
            row = self.m.new_conversation(cid)
            row.update(id=cid, messages=[{"role": "user", "content": "Synthetic archive"}])
            chat_projects.assign(row, project)
            save_history_snapshot(row, self.m.conversation_path(cid), updated=date)
        path = self.m.conversation_path("chat-b")
        path.unlink()
        before = hashlib.sha256(history_path(path).read_bytes()).digest()
        with contextlib.closing(sqlite3.connect(directory / chat_directory.NAME)) as db, db:
            for idx in ("by_project_time", "by_realm_time", "missing_order"):
                db.execute("DROP INDEX " + idx)
            db.execute("ALTER TABLE chats DROP COLUMN recency")
            db.execute("DROP TABLE archive_proofs")
            db.execute("DROP TABLE sibling_index")
            db.execute("DELETE FROM backfill")
            db.execute("PRAGMA user_version=1")
        ids = lambda: [r["id"] for r in chat_directory.listing(directory, project=project["id"])]
        self.assertEqual(ids(), ["chat-b", "chat-a"])
        for _ in range(8):
            chat_directory.backfill(directory, limit=1)
        self.assertFalse(chat_directory.missing_inventory(directory))
        self.assertFalse(path.exists())
        self.assertEqual(hashlib.sha256(history_path(path).read_bytes()).digest(), before)
        self.assertEqual(ids(), ["chat-b", "chat-a"])
        self.assertFalse(chat_directory.formation_allowed(directory, "chat-b"))

    def test_project_owner_survives_retirement_concurrency_and_guards_forks(self):
        from concurrent.futures import ThreadPoolExecutor
        from motoko_core import chat_directory, chat_projects
        from motoko_core.episodic_history import save_history_snapshot, fork_history_snapshot, delete_history
        from motoko_core.source_watch import SourceWatchChanged
        directory = self.m.conversations_dir()
        project = chat_projects.create(directory, "First")
        def member(i):
            conv = self.m.new_conversation("Test member")
            conv["id"] = f"member-{i:02d}"
            conv["messages"] = [{"role":"user","content":"Synthetic member"}]
            chat_projects.assign(conv, project)
            save_history_snapshot(conv, self.m.conversation_path(conv["id"]), updated="2041-01-01")
            return conv
        with ThreadPoolExecutor(4) as pool:
            members = list(pool.map(member, range(16)))
        self.assertEqual(len(chat_directory.listing(directory, project=project["id"])), 16)
        member = members[0]
        child_path = directory / "child.json"
        child = fork_history_snapshot(self.m.conversation_path(member["id"]), child_path, title=None,
                                     updated="2041-01-02", expected_revision=member["history_revision"])
        self.assertEqual(child["chat_project_id"], project["id"])
        checked = []
        class Base:
            def verify(self):
                checked.append(True)
        watch = chat_projects.ProjectWatch(Base(), directory, project)
        renamed = chat_projects.edit(directory, project["id"], "rename", "Renamed")
        self.assertEqual(renamed["revision"], project["revision"])
        watch.verify()
        with self.assertRaisesRegex(ValueError, "every member"):
            chat_projects.retire(directory, project["id"])
        chat_projects.edit(directory, project["id"], "instructions", "Current guidance")
        with self.assertRaises(SourceWatchChanged):
            watch.verify()
        for conv in [child, *members]:
            delete_history(self.m.conversation_path(conv["id"]))
        chat_projects.retire(directory, project["id"])
        late = self.m.new_conversation("Late write")
        chat_projects.assign(late, project)
        with self.assertRaisesRegex(ValueError, "project unavailable"):
            save_history_snapshot(late, self.m.conversation_path(late["id"]), updated="2041-01-03")
        self.assertFalse(chat_projects.page(directory))
        self.assertFalse(chat_directory.listing(directory, project=project["id"]))

    def test_auto_history_uses_tokens_and_preserves_explicit_limits(self):
        self.conv["messages"] = [{"role": "user", "content": f"Turn {i}: " + "context " * 100} for i in range(80)]
        config = self.m.default_config()
        with patch.object(self.m, "load_config", return_value=config):
            large = self.m.current_conversation_messages_for_model(self.conv, token_budget=40000)
            small = self.m.current_conversation_messages_for_model(self.conv, token_budget=1500)
            self.assertGreater(len(large), 24)
            self.assertLess(len(small), len(large))
            self.assertEqual(small[-1]["content"], self.conv["messages"][-1]["content"])
            self.assertLessEqual(self.m.estimate_messages_tokens_for_context_fit(small), 1500)
            from motoko_core.conversation_time import message_time_entry
            timeline = "\n".join(message_time_entry(row, index) for index, row in enumerate(small, 1))
            self.assertLessEqual(self.m.estimate_messages_tokens_for_context_fit(small)
                + self.m.estimate_text_tokens_for_context_fit(timeline), 1500)
            config["conversation_recall"]["current_messages"] = 24
            self.assertEqual(len(self.m.current_conversation_messages_for_model(self.conv, token_budget=40000)), 24)
        self.assertEqual(len(self.conv["messages"]), 80)

    def test_summary_fits_each_route_and_preserves_large_source_tail(self):
        source = "Synthetic evidence detail. " * 1600 + "TAIL_MARKER"
        route = {**self.large_chat()[0], "route": "memory"}
        with patch.object(self.m, "model_route", return_value=route), \
                patch.object(self.m, "quiet_model", return_value="Synthetic summary") as model, \
                patch.dict(os.environ, {"MOTOKO_MODEL_CACHE": "0"}):
            metadata = {}
            self.m.summarize_text("synthetic", source, "Summarize", route="memory", metadata=metadata)
            self.assertIn("TAIL_MARKER", model.call_args.args[0][-1]["content"])
            self.assertFalse(metadata["input_truncated"])
            self.assertEqual(model.call_args.kwargs["max_tokens"], 8192)
            route["ctx_size"] = 4096
            self.m.summarize_text("synthetic", source, "Summarize", route="memory", metadata=metadata)
            self.assertTrue(metadata["input_truncated"])
            self.assertLessEqual(metadata["prompt_tokens_estimate"] + model.call_args.kwargs["max_tokens"], 4096)

    def test_small_worker_reduces_every_unicode_piece_without_truncation(self):
        source = "字🌨" * 10000 + "TAIL_MARKER"
        route = {**self.large_chat()[0], "route": "memory", "ctx_size": 4096}
        observed = []
        def model(messages, **kwargs):
            text = messages[-1]["content"].split("Text:\n", 1)[1]
            observed.append(text)
            self.assertLessEqual(self.m.estimate_messages_tokens_for_context_fit(messages) + kwargs["max_tokens"], 4096)
            return "Short synthetic summary."
        with patch.object(self.m, "model_route", return_value=route), \
                patch.object(self.m, "summary_reduction_worker_slots", return_value=["memory"]), \
                patch.object(self.m, "quiet_model", side_effect=model), \
                patch.dict(os.environ, {"MOTOKO_MODEL_CACHE": "0"}):
            self.m.summarize_blocks("synthetic", [source], "Summarize", route="memory")
        self.assertEqual("".join(observed[:-1]), source)
        self.assertGreater(len(observed), 2)

    def test_legacy_draft_metadata_upgrades_in_light_lane(self):
        from motoko_core.working_state import DRAFT_SCHEMA
        self.conv["working_drafts"] = {"schema": "working-state-v1", "items": [], "dependencies": [], "scope": []}
        self.m.save_conversation(self.conv)
        with patch.object(self.m, "call_model", side_effect=AssertionError("light migration called model")):
            self.m.maintain_conversation_evidence(self.conv)
        latest = self.m.load_conversation_exact(self.conv["id"])
        self.assertEqual(latest["working_drafts"]["schema"], DRAFT_SCHEMA)
        self.assertEqual(latest["working_drafts"]["items"], [])

    def test_working_notes_use_managed_default_chat_with_large_context(self):
        from motoko_core.working_state import enqueue
        self.conv["chat_model"] = "synthetic-conversation-override"
        enqueue(self.conv)
        self.m.save_conversation(self.conv)
        with patch.object(self.m, "select_chat_route", return_value=self.large_chat()) as selected, \
                patch.object(self.m, "call_model", return_value='{"drafts": [], "proposals": []}') as model:
            report = self.m.maintain_conversation_working_state(self.conv)
        self.assertEqual(report["status"], "completed", report)
        selected.assert_called_once_with([], model_selector="auto")
        request = model.call_args.kwargs
        self.assertEqual(request["route"], self.m.MODEL_ROUTE_CHAT)
        self.assertEqual(request["chat_model"], "auto")
        self.assertEqual(request["max_tokens"], 8192)
        self.assertGreater(request["timeout"], 290)

    def test_recall_deadline_does_not_abort_final_configuration_reads(self):
        from motoko_core.preparation_reads import read_configuration_text
        config = self.root / "config" / "synthetic-route.json"
        config.parent.mkdir(exist_ok=True)
        config.write_text('{}')
        calls = []
        def selected(*a, **kw):
            read_configuration_text(config)
            return self.large_chat()
        def model(**kw):
            calls.append(1)
            kw["budget"]._budget.started -= kw["budget"]._budget.max_seconds + 1
            raise RuntimeError("__motoko_stopped__")
        with patch.object(self.m, "select_chat_route", side_effect=selected), \
                patch.object(self.m, "recall_model_call", side_effect=model):
            messages, sources, report = self.m.prepare_chat_messages(self.conv, "What was the meeting day?")
        self.assertEqual(report["personal_recall"]["status"], "deadline-exhausted")
        self.assertEqual(report["personal_recall"]["limits"]["evidence_tokens"], 49152)
        self.assertEqual(calls, [1])
        self.assertFalse(any(row["kind"] == "history-span" for row in sources))
        self.assertIn("Historical recall status: deadline-exhausted", messages[0]["content"])
        # The completed base prompt still has its source-change guard.
        guard = answer_guard(self.conv, sources, self.m.conversations_dir())
        guard(force=True)

    def test_deadline_before_services_clears_previous_answer_services(self):
        remember_answer_services(self.conv, self.services(), RecallBudget())
        budget = RecallBudget(max_seconds=1)
        budget.started -= 2
        with patch.object(self.m, "make_conversation_evidence_services", side_effect=AssertionError("expired retrieval")):
            messages, sources, report = self.m.prepare_conversation_chat_context(self.conv, "Earlier?",
                [{"role": "system", "content": "Synthetic base"}], [], governor=self.large_chat()[1],
                chat_model="auto", budget=budget)
        self.assertEqual(report["status"], "deadline-exhausted")
        self.assertFalse(any(row["kind"] == "history-span" for row in sources))
        answer_guard(self.conv, sources, self.m.conversations_dir())(force=True)

    def test_external_stop_is_preserved_after_recall_deadline(self):
        stopped = threading.Event()
        def model(**kw):
            stopped.set()
            raise RuntimeError("__motoko_stopped__")
        with patch.object(self.m, "select_chat_route", return_value=self.large_chat()), \
                patch.object(self.m, "recall_model_call", side_effect=model), \
                self.assertRaisesRegex(RuntimeError, "__motoko_stopped__"):
            self.m.prepare_chat_messages(self.conv, "Earlier?", cancel_event=stopped)

    def test_working_state_waits_for_active_default_chat_without_interrupting_it(self):
        from motoko_core import working_state as state
        state.enqueue(self.conv)
        self.m.save_conversation(self.conv)
        chat = {"route": "chat", "catalog_route": "synthetic-chat", "model": "synthetic",
                "ctx_size": 262144,
                "endpoint": "unix:///tmp/synthetic-chat.sock", "route_profile": "custom-profile",
                "scheduling": {"exclusiveLane": "large-chat"}}
        clock = datetime.datetime.now(datetime.timezone.utc)
        phases = []
        with patch.multiple(self.m,
                select_chat_route=lambda *a, **kw: (chat, {}),
                model_route_for_request=lambda *a, **kw: (chat, {}),
                prepare_route_residency_for_request=lambda *a, **kw: []), \
                patch.object(self.m, "open_model_response", side_effect=AssertionError("unexpected model dispatch")) as dispatch, \
                patch.object(self.m, "run_local_model_helper", side_effect=AssertionError("unexpected service action")):
            with self.m.model_route_residency_lease(chat), \
                    patch.object(state, "_utcnow", return_value=clock):
                report = self.m.maintain_conversation_working_state(self.conv, heavy_phase=lambda: phases.append("model"))
            self.assertEqual(report["reason"], "route-residency")
            self.assertGreaterEqual(report["retry_after_seconds"], 1)
            self.assertEqual(self.conv["working_state_job"]["attempts"], 0)
            for elapsed in (1, 5, 10):
                self.conv = self.m.load_conversation_exact(self.conv["id"])
                with patch.object(state, "_utcnow", return_value=clock + datetime.timedelta(seconds=elapsed)):
                    report = self.m.maintain_conversation_working_state(self.conv, heavy_phase=lambda: phases.append("model"))
                self.assertEqual(report["status"], "deferred")
                self.assertEqual(self.conv["working_state_job"]["attempts"], 0)
            dispatch.assert_not_called()
            self.assertEqual(phases, ["model"])
        with patch.multiple(self.m,
                select_chat_route=lambda *a, **kw: (chat, {}),
                model_route_for_request=lambda *a, **kw: (chat, {}),
                prepare_route_residency_for_request=lambda *a, **kw: []), \
                patch.object(state, "_utcnow", return_value=clock + datetime.timedelta(seconds=16)), \
                patch.object(self.m, "run_local_model_helper", side_effect=AssertionError("unexpected service action")) as helper, \
                patch.object(self.m, "open_model_response", return_value=contextlib.nullcontext(object())) as dispatch, \
                patch.object(self.m, "read_json_response", return_value='{"drafts": [], "proposals": []}'):
            report = self.m.maintain_conversation_working_state(self.conv)
        self.assertEqual(report["status"], "completed", report)
        helper.assert_not_called()
        dispatch.assert_called_once()
        self.assertEqual(self.conv["working_state_job"]["attempts"], 1)

    def procedure(self):
        row = self.m.learn_skill("aurora-ritual", description="Approved Aurora planning procedure",
            body="For Aurora planning, check the dated journal and ask which commitment matters today.",
            support_files=["references/aurora.org"])
        path = pathlib.Path(row["path"])
        support = path.parent / "references" / "aurora.org"
        support.parent.mkdir()
        support.write_text("* Aurora checklist\nKeep the agreed rest day free.\n")
        self.m.conversation_skill_read_model().refresh(path, RecallBudget())
        return path, support

    def test_procedural_guidance_and_supports_use_shared_memory_service_without_execution(self):
        from motoko_core.evidence import evidence_dependencies
        path, support = self.procedure()
        with patch.object(self.m, "list_skills", side_effect=AssertionError("whole skill scan")), \
                patch.object(self.m, "render_skills_with_sources", side_effect=AssertionError("legacy loader")):
            services = self.services()
            rows = services.search("memory", "Aurora planning", RecallBudget())
            procedures = [row for row in rows if row.source.get("procedural")]
            self.assertTrue(any(row.source["kind"] == "skill" and "dated journal" in row.text for row in procedures))
            self.assertTrue(any(row.source["kind"] == "skill-support" and "rest day" in row.text for row in procedures))
            packed = services.pack(procedures, RecallBudget(), 2000)
            services.verify_sources(packed["sources"], RecallBudget())
            dependencies = evidence_dependencies(packed["sources"])
            self.services().verify_dependencies(dependencies, RecallBudget())
            support.write_text("Changed support guidance.")
            with self.assertRaises(RecallStopped):
                self.services().verify_dependencies(dependencies, RecallBudget())

    def test_engineering_skills_are_withheld_from_bootstrap_search_and_old_receipts(self):
        from motoko_core.skills import ENGINEERING_SKILLS, BUILTIN_SKILLS, rank_skill_rows
        self.procedure()
        # Pre-existing file skills can declare engineering by kind or handler.
        rows = [self.m.learn_skill("aurora-code-review", description="Aurora planning",
                    body="Aurora engineering procedure", kind="self-improvement"),
                self.m.learn_skill("aurora-code-handler", description="Aurora planning",
                    body="Aurora engineering procedure", handler="builtin:motoko_codebase_query")]
        for row in rows:
            self.m.conversation_skill_read_model().refresh(pathlib.Path(row["path"]), RecallBudget())
            self.m.update_skill_lifecycle_state(row["slug"], {"state": "active", "pinned": True})
        forbidden = ENGINEERING_SKILLS | {row["slug"] for row in rows}
        services = self.services()
        records = services.search("memory", "Aurora planning Motoko refactor", RecallBudget())
        self.assertTrue(any(row.source.get("name") == "aurora-ritual" for row in records))
        self.assertFalse(any(row.source.get("name") in forbidden for row in records))
        self.conv["recall_mode"] = "planner"
        self.m.save_conversation(self.conv)
        with patch.object(self.m, "recall_model_call", return_value={"decision": "sufficient", "queries": []}):
            _messages, sources, _diagnostics = self.m.prepare_conversation_chat_context(
                self.conv, "Aurora planning Motoko refactor",
                [{"role": "system", "content": "Synthetic instructions"}], [],
                governor={"prompt_budget_tokens": 10000, "prompt_tokens_estimate": 100}, chat_model="fixture")
        self.assertTrue(any(row.get("name") == "aurora-ritual" for row in sources))
        self.assertFalse(any(row.get("name") in forbidden for row in sources))
        # Common words used to select unrelated builtins even for personal queries.
        ranked = rank_skill_rows(BUILTIN_SKILLS, "What helped me then, and what did I write in the notebook?")
        self.assertFalse(any(row["slug"] in forbidden for row in ranked))
        from motoko_core.skill_evidence import SkillEvidence
        adapter = SkillEvidence(self.m.conversation_skill_read_model(), self.m.skill_lifecycle_path(),
                                authority_token=lambda budget: "fixture")
        # Revalidation of old builtin/file receipts must fail, not serve stale guidance.
        for path in ["builtin:motoko-refactor-craft", *(row["path"] for row in rows)]:
            with self.assertRaises(RecallStopped):
                adapter._skill(path, RecallBudget())

    def test_procedural_bootstrap_survives_planner_sufficiency_and_archiving_revokes_it(self):
        self.procedure()
        self.conv["recall_mode"] = "planner"
        self.m.save_conversation(self.conv)
        prompts = []
        def model(**kwargs):
            prompts.append(json.dumps(kwargs["messages"]))
            return {"decision": "sufficient", "queries": []}
        with patch.object(self.m, "recall_model_call", side_effect=model):
            messages, sources, _diagnostics = self.m.prepare_conversation_chat_context(self.conv, "Aurora planning",
                [{"role": "system", "content": "Synthetic instructions"}], [],
                governor={"prompt_budget_tokens": 10000, "prompt_tokens_estimate": 100}, chat_model="fixture")
        self.assertIn("which commitment matters", prompts[0])
        self.assertIn("which commitment matters", messages[0]["content"])
        self.assertTrue(any(row.get("kind") == "skill" for row in sources))
        services = self.services()
        rows = services.search("memory", "Aurora planning", RecallBudget())
        procedural = [row for row in rows if row.source.get("name") == "aurora-ritual"]
        self.m.update_skill_lifecycle_state("aurora-ritual", {"state": "archived"})
        with self.assertRaises(RecallStopped):
            services.verify_sources([procedural[0].source], RecallBudget())
        self.assertFalse(any(row.source.get("name") == "aurora-ritual"
                             for row in self.services().search("memory", "Aurora planning", RecallBudget())))

    def test_procedural_deletion_removes_derived_text_and_source_escape_is_withheld(self):
        path, support = self.procedure()
        outside = self.root / "outside-guidance.txt"
        outside.write_text("OUTSIDE_GUIDANCE_SYNTHETIC")
        support.unlink()
        support.symlink_to(outside)
        rows = self.services().search("memory", "Aurora planning", RecallBudget())
        self.assertNotIn("OUTSIDE_GUIDANCE_SYNTHETIC", "\n".join(row.text for row in rows))
        self.m.delete_skill_text("aurora-ritual")
        self.assertNotIn(b"which commitment matters", self.m.conversation_skill_read_model().path.read_bytes())
        self.assertFalse(any(row.source.get("name") == "aurora-ritual"
                             for row in self.services().search("memory", "Aurora planning", RecallBudget())))

    def test_procedural_lifecycle_cache_rejects_new_unsafe_state_path(self):
        self.procedure()
        lifecycle = self.m.skill_lifecycle_path()
        lifecycle.unlink(missing_ok=True)
        services = self.services()
        rows = services.search("memory", "Aurora planning", RecallBudget())
        source = next(row.source for row in rows if row.source.get("name") == "aurora-ritual")
        outside = self.root / "external-lifecycle.json"
        outside.write_text('{}')
        lifecycle.symlink_to(outside)
        with self.assertRaisesRegex(RecallStopped, "skill-lifecycle-unavailable"):
            services.verify_sources([source], RecallBudget())

    def topic(self, index_path, *, modern=False):
        index = json.loads(index_path.read_text())
        evidence = []
        for file in index["files"]:
            for chunk in file["chunks"]:
                content = chunk.get("content")
                if content is None:
                    content = (self.m.indexes_dir() / chunk["content_path"]).read_text()
                excerpt = self.m.query_aware_content_excerpt("synthetic meeting", content, 6000)
                evidence.append({"index": index["id"], "path": file["path"], "chunk": chunk["chunk"],
                    "excerpt": excerpt, "excerpt_sha256": hashlib.sha256(excerpt.encode()).hexdigest(),
                    "content_sha256": chunk["content_sha256"], "chunk_summary": chunk["summary"],
                    "file_summary": file["summary"]})
        manifest = "\n\n".join(f"{row['index']}:{row['path']}:{row['chunk']}:{row['excerpt_sha256']}" for row in evidence)
        topic = {"id": "synthetic-topic", "query": "synthetic meeting", "retrieval_query": "synthetic meeting",
            "source_indexes": [{"id": index["id"], "root": index["root"]}], "selected_chunk_count": len(evidence),
            "summary": "The synthetic meeting was rescheduled. This is a fallible synthesis.",
            "summary_artifact": {"source_sha256": hashlib.sha256(manifest.encode()).hexdigest()}, "evidence": evidence}
        if modern:
            topic["source_manifest"] = "topic-sources-v1"
        path = self.m.topic_path(topic["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(topic))
        self.conv["context_items"] = [{"kind": "topic", "id": topic["id"]}]
        self.m.save_conversation(self.conv)
        for _ in range(1000):
            result = self.catalog.maintain("topic:" + topic["id"], path, max_bytes=32768, max_records=8)
            if result["ready"]:
                return path
        self.fail(str(result))

    def test_legacy_and_modern_topics_keep_raw_excerpts_and_fallible_summary(self):
        from motoko_core.evidence import evidence_dependencies
        _path, index_path = self.index(["The synthetic meeting is now Saturday."])
        for modern in (False, True):
            self.topic(index_path, modern=modern)
            with patch.object(self.m, "load_index", side_effect=AssertionError("whole index")), \
                    patch.object(self.m, "list_topics", side_effect=AssertionError("all topics")):
                services = self.services()
                rows = services.search("documents", "synthetic meeting", RecallBudget())
                self.assertEqual(len(rows), 2)
                self.assertTrue(any(row.source["derived"] and "fallible" in row.label for row in rows))
                self.assertTrue(any(not row.source["derived"] and "Saturday" in row.text for row in rows))
                packed = services.pack(rows, RecallBudget(), 2000)
                services.verify_sources(packed["sources"], RecallBudget())
                dependencies = evidence_dependencies(packed["sources"])
                self.services().verify_dependencies(dependencies, RecallBudget())
                self.assertFalse(services.unsupported_attachments)

    def test_topic_revokes_on_source_change_approval_change_or_deselection(self):
        from motoko_core.evidence import evidence_dependencies
        _path, index_path = self.index(["The synthetic meeting is Saturday."], owned=True)
        topic_path = self.topic(index_path)
        services = self.services()
        rows = services.search("documents", "meeting", RecallBudget())
        dependencies = evidence_dependencies([row.source for row in rows])
        with patch.object(self.m, "allowed_dirs", return_value=[]):
            with self.assertRaises(RecallStopped):
                services.verify_sources([rows[0].source], RecallBudget())
        self.conv["context_items"] = []
        with self.assertRaises(RecallStopped):
            self.services().verify_dependencies(dependencies, RecallBudget())
        self.conv["context_items"] = [{"kind": "topic", "id": "synthetic-topic"}]
        cache = self.m.indexes_dir() / "chunk-0.txt"
        cache.write_text("Changed owned source bytes.")
        with self.assertRaises(RecallStopped):
            services.verify_sources([rows[0].source], RecallBudget())
        self.assertFalse(self.services().search("documents", "meeting", RecallBudget()))
        self.m.delete_index_snapshot(json.loads(index_path.read_text()))
        self.assertFalse(topic_path.exists())
        self.assertFalse(self.catalog.model("topic:synthetic-topic").path.exists())

    def test_topic_legacy_excerpt_mismatch_and_missing_boundary_are_withheld(self):
        _path, index_path = self.index(["The synthetic meeting is Saturday."])
        self.topic(index_path)
        index = json.loads(index_path.read_text())
        index["files"][0]["chunks"][0]["content"] = "The synthetic meeting is Sunday."
        index_path.write_text(json.dumps(index))
        self.catalog.maintain("index:synthetic", index_path)
        services = self.services()
        self.assertFalse(services.search("documents", "meeting", RecallBudget()))
        self.assertTrue(services.coverage["documents"]["incomplete"])
        index["selection_policy"] = {}
        index_path.write_text(json.dumps(index))
        self.catalog.maintain("index:synthetic", index_path)
        self.assertFalse(self.services().search("documents", "meeting", RecallBudget()))

    def test_modern_topic_checks_large_sources_without_materializing_all_chunks(self):
        _path, index_path = self.index([f"Synthetic meeting {n}. " + "filler " * 10000 for n in range(12)])
        self.topic(index_path, modern=True)
        budget = RecallBudget(max_source_bytes=300000, max_result_tokens=40000)
        rows = self.services().search("documents", "meeting", budget)
        self.assertTrue(rows)
        self.assertLess(budget.source_bytes, 300000)

    def test_light_lane_projects_topic_and_its_exact_linked_index(self):
        _path, index_path = self.index(["The synthetic meeting is Saturday."])
        self.topic(index_path)
        self.catalog.delete("topic:synthetic-topic")
        self.catalog.delete("index:synthetic")
        with patch.object(self.m, "list_indexes", side_effect=AssertionError("all indexes")):
            for _ in range(12):
                self.m.maintain_conversation_evidence(self.conv)
                if self.catalog.status("index:synthetic")["ready"]:
                    break
        self.assertTrue(self.catalog.status("topic:synthetic-topic")["ready"])
        self.assertTrue(self.catalog.status("index:synthetic")["ready"])
        self.assertTrue(self.services().search("documents", "meeting", RecallBudget()))

    def test_legacy_topic_source_proofs_converge_automatically_and_survive_restart(self):
        _path, index_path = self.index([f"Synthetic meeting {n}. " + "filler " * 10000 for n in range(4)])
        topic_path = self.topic(index_path)
        original = topic_path.read_bytes()
        with self.assertRaisesRegex(RecallStopped, "source-bytes-exhausted"):
            self.services().search("documents", "meeting", RecallBudget(max_source_bytes=100000))
        for _ in range(24):
            # A fresh adapter/catalog each tick exercises durable proof reuse.
            self.m.maintain_conversation_evidence(self.conv)
        self.assertEqual(topic_path.read_bytes(), original)
        rows = self.services().search("documents", "meeting", RecallBudget(max_source_bytes=100000))
        self.assertTrue(rows)
        index = json.loads(index_path.read_text())
        index["files"][0]["chunks"][0]["content"] = "Changed synthetic source."
        index_path.write_text(json.dumps(index))
        while not self.catalog.maintain("index:synthetic", index_path)["ready"]:
            pass
        self.assertFalse(self.services().search("documents", "meeting", RecallBudget()))

    def test_topic_future_manifests_and_stale_declared_chunk_hashes_are_rejected(self):
        _path, index_path = self.index(["The synthetic meeting is Saturday."])
        topic_path = self.topic(index_path, modern=True)
        index = json.loads(index_path.read_text())
        index["files"][0]["chunks"][0]["content"] = "Changed while the declared digest stayed stale."
        index_path.write_text(json.dumps(index))
        self.catalog.maintain("index:synthetic", index_path)
        self.assertFalse(self.services().search("documents", "meeting", RecallBudget()))
        topic = json.loads(topic_path.read_text())
        topic["source_manifest"] = "topic-sources-v99"
        topic_path.write_text(json.dumps(topic))
        self.catalog.maintain("topic:synthetic-topic", topic_path)
        self.assertFalse(self.services().search("documents", "meeting", RecallBudget()))

    def test_repository_reports_keep_capture_identity_and_require_current_permission(self):
        from motoko_core.evidence import evidence_dependencies
        item = self.m.context_item_from_repo_report("status", self.documents, "Synthetic working tree was clean.")
        self.conv["context_items"] = [item]
        with patch.object(self.m, "run_git_readonly", side_effect=AssertionError("no command during recall")):
            services = self.services()
            rows = services.search("documents", "working tree", RecallBudget())
            self.assertEqual(len(rows), 1)
            self.assertIn(item["created"], rows[0].label)
            self.assertIn("snapshot", rows[0].label)
            dependencies = evidence_dependencies([rows[0].source])
            self.services().verify_dependencies(dependencies, RecallBudget())
            with patch.object(self.m, "require_permission", side_effect=SystemExit("revoked")):
                self.assertFalse(self.services().search("documents", "working tree", RecallBudget()))
                with self.assertRaises(RecallStopped):
                    services.verify_sources([rows[0].source], RecallBudget())
            item["content"] = "Changed report."
            with self.assertRaises(RecallStopped):
                services.verify_sources([rows[0].source], RecallBudget())
            with self.assertRaises(RecallStopped):
                self.services().verify_dependencies(dependencies, RecallBudget())

    def vectors(self, index_path, vectors):
        from motoko_core.vector_evidence import VectorBindings, enrich_vector_projection
        route = {"catalog_route": "synthetic-embedding", "model": "synthetic", "embedding_dimensions": 2}
        index = json.loads(index_path.read_text())
        store = {"id": "synthetic-vectors", "schema": self.m.VECTOR_STORE_SCHEMA_VERSION,
                 "method": self.m.EMBEDDING_VECTOR_METHOD, "vector_format": "dense-json-normalized",
                 "dims": 2, "embedding_route": route,
                 "embedding_input_schema": self.m.EMBEDDING_INPUT_SCHEMA_VERSION,
                 "embedding_input_chars": self.m.embedding_input_chars_limit(),
                 "embedding_input_bytes": self.m.embedding_input_bytes_limit(route),
                 "embedding_max_parts_per_chunk": self.m.embedding_max_parts_per_chunk(),
                 "source_index": {"id": index["id"], "root": index["root"]}, "rows": []}
        for file in index["files"]:
            for chunk, vector in zip(file["chunks"], vectors):
                store["rows"].append({"path": file["path"], "chunk": chunk["chunk"],
                    "content_sha256": chunk["content_sha256"], "vector": vector})
        self.m.vector_stores_dir().mkdir(parents=True, exist_ok=True)
        path = self.m.vector_stores_dir() / (store["id"] + ".json")
        path.write_text(json.dumps(store))
        self.catalog.maintain("vector:" + store["id"], path, enrich=enrich_vector_projection)
        VectorBindings(self.catalog.directory).register(path, store, budget=RecallBudget())
        return route, path

    def test_production_hrag_preserves_latest_dates_and_structural_org_selection(self):
        path, source = self.index([
            "* 2026-07-01\nOld synthetic meeting on Thursday.",
            "* 2026-08-15\nRescheduled synthetic meeting to Friday.",
            "* 2026-09-17\nConfirmed Saturday at noon.",
            "* Work :aurora:\n** TODO [#A] Send invitation\nDEADLINE: <2026-09-20 Sun>\nCall Mira."])
        forbidden = ["list_indexes", "load_index", "latest_vector_store_for_index", "latest_evidence_store_for_index", "find_existing_chunk_content"]
        with contextlib.ExitStack() as stack:
            for name in forbidden:
                if hasattr(self.m, name):
                    stack.enter_context(patch.object(self.m, name, side_effect=AssertionError(name)))
            services = self.services()
            rows = services.search("documents", "Show the latest 2 entries in journal.org", RecallBudget())
            text = "\n".join(row.text for row in rows)
            self.assertIn("Saturday at noon", text)
            self.assertIn("Friday", text)
            self.assertNotIn("Thursday", text)
            self.assertTrue(any("temporal" in row.source.get("retrieval_methods", []) for row in rows))
            structured = services.search("documents", "Find TODO tasks tagged aurora with priority A in journal.org", RecallBudget())
            self.assertIn("Send invitation", "\n".join(row.text for row in structured))
            self.assertTrue(any("structural" in row.source.get("retrieval_methods", []) for row in structured))
            packed = services.pack(structured, RecallBudget(), 1000)
            services.verify_sources(packed["sources"], RecallBudget())

    def test_current_file_and_historical_snapshot_remain_distinct(self):
        path, source = self.index(["The synthetic meeting was on Thursday."])
        path.write_text("The current schedule says Sunday.")
        self.conv["context_items"].append({"kind": "file", "path": str(path)})
        self.m.save_conversation(self.conv)
        services = self.services()
        rows = services.search("documents", "Compare the meeting schedule", RecallBudget())
        self.assertTrue(any("Sunday" in row.text and not row.source["snapshot"] for row in rows))
        self.assertTrue(any("Thursday" in row.text and row.source["snapshot"] for row in rows))
        token = services.scope_token(RecallBudget())
        path.write_text("Corrected again: Monday.")
        with self.assertRaises(RecallStopped):
            services.verify_scope(token, RecallBudget())
        with self.assertRaises(RecallStopped):
            services.verify_sources([rows[0].source], RecallBudget())

    def test_cache_change_and_approval_revocation_invalidate_receipts(self):
        self.index(["The original synthetic agreement was Tuesday."], owned=True)
        services = self.services()
        rows = services.search("documents", "agreement", RecallBudget())
        self.assertTrue(rows)
        with patch.object(self.m, "allowed_dirs", return_value=[]):
            with self.assertRaises(RecallStopped):
                services.verify_sources([rows[0].source], RecallBudget())
        (self.m.indexes_dir() / "chunk-0.txt").write_text("Tampered synthetic chunk.")
        with self.assertRaises(RecallStopped):
            services.verify_sources([rows[0].source], RecallBudget())

    def test_legacy_provenance_is_withheld_even_when_path_is_currently_allowed(self):
        self.index(["A legacy summary cannot establish source containment."], contained=False)
        services = self.services()
        self.assertEqual(services.search("documents", "legacy", RecallBudget()), [])
        self.assertEqual(services.coverage["documents"]["withheld_artifacts"], 1)

    def test_memory_projection_is_resumable_and_excludes_unreviewed_auto_facts(self):
        rows = [{"id": "manual", "text": "The user prefers snowdrop tea 雪.", "source": "manual", "pinned": True},
                {"id": "auto", "text": "The user always prefers snowdrop coffee.", "source": "auto-model-proposed", "pinned": True}]
        self.m.memories_path().write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows))
        for _ in range(100):
            result = self.catalog.maintain_jsonl("memory:reviewed", self.m.memories_path(), max_bytes=7, max_records=1)
            if result["ready"]:
                break
        self.assertTrue(result["ready"], result)
        with patch.object(self.m, "load_memories", side_effect=AssertionError("whole memory scan")):
            services = self.services()
            found = services.search("memory", "snowdrop", RecallBudget())
        self.assertEqual(len(found), 1)
        self.assertIn("tea 雪", found[0].text)
        self.assertEqual(services.coverage["memory"]["withheld_memories"], 1)
        self.m.memories_path().write_text(json.dumps(dict(rows[0], text="Actually prefers water.")))
        with self.assertRaises(RecallStopped):
            services.verify_sources([found[0].source], RecallBudget())

    def test_answer_guard_rechecks_document_receipts_before_publication(self):
        path, source = self.index(["The synthetic appointment is at noon."])
        services = self.services()
        rows = services.search("documents", "appointment", RecallBudget())
        remember_answer_services(self.conv, services, RecallBudget())
        guard = answer_guard(self.conv, [row.source for row in rows], self.m.conversations_dir())
        guard(force=True)
        source.write_text('{}')
        with self.assertRaises(ConversationSourceChanged):
            guard(force=True)

    def test_model_directed_preparation_uses_actual_document_and_memory_services(self):
        self.index(["The synthetic current agreement is to meet on Friday."])
        self.m.memories_path().write_text(json.dumps({"id": "reviewed", "text": "The user prefers the north gate.", "source": "manual"}))
        self.catalog.maintain_jsonl("memory:reviewed", self.m.memories_path())
        self.conv["recall_mode"] = "planner"
        self.m.save_conversation(self.conv)
        plans = [{"decision": "need_more_context", "queries": [
            {"query": "agreement", "scope": "documents"}, {"query": "gate", "scope": "memory"}]},
            {"decision": "sufficient", "queries": []}]
        with patch.object(self.m, "recall_model_call", side_effect=plans):
            messages, sources, diagnostics = self.m.prepare_conversation_chat_context(self.conv,
                "When and where should we meet?", [{"role": "system", "content": "Synthetic instructions"}], [],
                governor={"prompt_budget_tokens": 10000, "prompt_tokens_estimate": 100}, chat_model="fixture")
        self.assertIn("Friday", messages[0]["content"])
        self.assertIn("north gate", messages[0]["content"])
        self.assertEqual({row.get("provider") for row in sources if row.get("provider")}, {"documents", "memory"})
        self.assertNotIn("Friday", json.dumps(diagnostics))

    def test_bounded_hrag_passes_existing_adversarial_document_fixtures(self):
        from motoko_core.recall_eval import score_retrieval_observation
        from motoko_eval import write_current_index_fixture
        for original in self.m.retrieval_eval_fixtures():
            with self.subTest(fixture=original["id"]):
                fixture = copy.deepcopy(original)
                for file in fixture["files"]:
                    file["path"] = str(self.documents / pathlib.Path(file["path"]).name)
                    pathlib.Path(file["path"]).write_text(file["content"])
                index = self.m.synthetic_retrieval_eval_index(fixture)
                index.update(id="adversarial", root=str(self.documents))
                write_current_index_fixture(self.m, index)
                self.conv["context_items"] = [{"kind": "index", "id": index["id"]}]
                self.m.save_conversation(self.conv)
                for _ in range(1000):
                    result = self.catalog.maintain("index:adversarial", self.m.index_path(index["id"]),
                                                  enrich=self.m.enrich_conversation_projection)
                    if result["ready"]:
                        break
                self.assertTrue(result["ready"], result)
                services = self.services()
                rows = services.search("documents", fixture["query"], RecallBudget())
                text = "\n".join(row.text for row in rows)
                packed = services.pack(rows, RecallBudget(), 2000)
                observed = score_retrieval_observation(fixture, text, [row.source for row in rows], packed_text=packed["text"])
                self.assertEqual(observed["status"], "pass", observed)

    def test_corrected_document_withholds_working_draft_and_its_inherited_answer(self):
        from motoko_core.conversation_context import render_working_notes
        from motoko_core.conversation_runtime import make_search
        from motoko_core.evidence import evidence_dependencies
        path, source = self.index(["The synthetic agreement remains Friday."])
        services = self.services()
        rows = services.search("documents", "agreement", RecallBudget())
        sources = [row.source for row in rows]
        self.m.persist_conversation_answer(self.conv, "When?", "The agreement is Friday.", sources, lambda **kwargs: None)
        assistant_id = self.conv["messages"][-1]["message_id"]
        reply = {"drafts": [{"kind": "plan", "text": "Discuss the Friday agreement.", "message_ids": [assistant_id]}], "proposals": []}
        with patch.object(self.m, "call_model", return_value=reply):
            result = self.m.maintain_conversation_working_state(self.conv)
        self.assertEqual(result["status"], "completed", result)
        state = self.conv["working_drafts"]
        self.assertTrue(state["evidence_dependencies"])
        search = make_search(self.conv, self.m.conversations_dir())
        rendered = render_working_notes(self.conv, search, evidence_services=self.services())
        self.assertIn("Friday agreement", rendered["text"])
        self.assertEqual(evidence_dependencies(rendered["sources"]), state["evidence_dependencies"])
        path.write_text("Correction: the agreement is Monday.")
        rendered = render_working_notes(self.conv, search, evidence_services=self.services())
        self.assertNotIn("Friday agreement", rendered["text"])
        self.assertEqual(rendered["diagnostics"]["stale_drafts"], 1)
        # A later maintenance pass must not restate the stale assistant answer.
        from motoko_core.working_state import enqueue
        enqueue(self.conv)
        self.m.save_conversation(self.conv)
        prompts = []
        def model(messages, **kwargs):
            prompts.append(json.dumps(messages))
            return {"drafts": [], "proposals": []}
        with patch.object(self.m, "call_model", side_effect=model):
            result = self.m.maintain_conversation_working_state(self.conv)
        self.assertEqual(result["status"], "completed", result)
        self.assertNotIn("The agreement is Friday", "\n".join(prompts))

    def test_recall_preview_exercises_document_services_without_models(self):
        self.index(["The synthetic invitation says Wednesday."])
        with patch.dict(os.environ, {"MOTOKO_VECTOR_RERANK": "1"}), \
                patch.object(self.m, "local_model_routes_for_capability", return_value=[{"catalog_route": "fixture-rerank"}]), \
                patch.object(self.m, "rerank_documents", side_effect=AssertionError("preview called reranker")), \
                patch.object(self.m, "call_model", side_effect=AssertionError("preview called model")):
            preview = json.loads(self.m.recall_command_text(self.conv, "preview invitation"))
        self.assertIn("Wednesday", preview["text"])
        self.assertTrue(any(row.get("provider") == "documents" for row in preview["sources"]))

    def test_source_deletion_removes_its_projection_and_preserves_unrelated_corpus(self):
        _path, source = self.index(["The synthetic corpus is unrelated to the saved memory."])
        self.m.add_memory("Synthetic deletion fixture: use the east entrance.", source="manual")
        self.catalog.maintain_jsonl("memory:reviewed", self.m.memories_path())
        memory_db = self.catalog.model("memory:reviewed").path
        corpus_db = self.catalog.model("index:synthetic").path
        self.assertTrue(memory_db.exists())
        before = self.catalog.status("index:synthetic")["generation"]
        memory_id = self.m.load_memories()[0]["id"]
        self.m.forget_memory_text(memory_id)
        self.assertFalse(memory_db.exists())
        self.assertTrue(corpus_db.exists())
        self.assertEqual(self.catalog.status("index:synthetic")["generation"], before)
        self.m.delete_index_snapshot(json.loads(source.read_text()))
        self.assertFalse(corpus_db.exists())

    def test_persisted_embeddings_enter_actual_hrag_and_approval_precedes_model(self):
        _path, source = self.index(["A distant bell rang.", "The sky looked blue.", "Spare house key entrusted to Mira."])
        route, _vectors = self.vectors(source, [[0., 1.], [0., 1.], [1., 0.]])
        with patch.dict(os.environ, {"MOTOKO_VECTOR_RETRIEVAL": "1"}), \
                patch.object(self.m, "embedding_route_info", return_value=route), \
                patch.object(self.m, "embed_texts", return_value=([[1., 0.]], route)) as embed:
            services = self.services()
            rows = services.search("documents", "Who holds the duplicate?", RecallBudget(max_calls=3))
            self.assertIn("Mira", "\n".join(row.text for row in rows))
            self.assertTrue(any("vector" in row.source.get("retrieval_methods", []) for row in rows))
            self.assertEqual(embed.call_count, 1)
            services.verify_sources([row.source for row in rows], RecallBudget())
            with patch.object(self.m, "source_reads_permitted", return_value=False):
                self.assertFalse(self.services().search("documents", "Who holds the duplicate?", RecallBudget()))
            self.assertEqual(embed.call_count, 1)

    def test_obsolete_vector_chunk_digest_cannot_supply_document_candidate(self):
        _path, source = self.index(["A distant bell rang.", "The sky looked blue.", "Spare house key entrusted to Mira."])
        route, vector_path = self.vectors(source, [[0., 1.], [0., 1.], [1., 0.]])
        store = json.loads(vector_path.read_text())
        store["rows"][-1]["content_sha256"] = "obsolete"
        vector_path.write_text(json.dumps(store))
        from motoko_core.vector_evidence import VectorBindings, enrich_vector_projection
        self.catalog.maintain("vector:synthetic-vectors", vector_path, enrich=enrich_vector_projection)
        VectorBindings(self.catalog.directory).register(vector_path, store, budget=RecallBudget())
        with patch.dict(os.environ, {"MOTOKO_VECTOR_RETRIEVAL": "1"}), \
                patch.object(self.m, "embedding_route_info", return_value=route), \
                patch.object(self.m, "embed_texts", return_value=([[1., 0.]], route)):
            services = self.services()
            rows = services.search("documents", "Who holds the duplicate?", RecallBudget())
        self.assertNotIn("Mira", "\n".join(row.text for row in rows))
        self.assertTrue(services.coverage["documents"]["incomplete"])

    def test_vector_projection_and_binding_removed_with_source_index(self):
        _path, source = self.index(["A synthetic deletion fixture."])
        self.vectors(source, [[1., 0.]])
        from motoko_core.vector_evidence import VectorBindings
        db = self.catalog.model("vector:synthetic-vectors").path
        self.assertTrue(db.exists())
        self.m.delete_index_snapshot(json.loads(source.read_text()))
        self.assertFalse(db.exists())
        self.assertFalse(VectorBindings(self.catalog.directory).selected("synthetic", budget=RecallBudget()))

    def test_short_remaining_budget_does_not_poison_owned_chunk_projection(self):
        _path, source = self.index(["Synthetic source. " * 100], owned=True)
        value = json.loads(source.read_text())["files"][0]["chunks"][0]
        with self.assertRaisesRegex(RecallStopped, "source-bytes-exhausted"):
            self.m.enrich_conversation_projection(["files", 0, "chunks", 0], value,
                RecallBudget(max_source_bytes=128))
        complete = self.m.enrich_conversation_projection(["files", 0, "chunks", 0], value, RecallBudget())
        self.assertEqual(complete["content"], "Synthetic source. " * 100)

    def legacy_duplicate(self, *, owned=False):
        text = "* TODO Aurora rendezvous\nDEADLINE: <2026-10-03 Sat>\nMira holds the brass compass."
        path, source = self.index([text], owned=owned)
        original = json.loads(source.read_text())
        donor = copy.deepcopy(original)
        donor["id"] = "legacy-donor"
        donor["files"][0]["chunks"].append({"id": "1.9", "chunk": 9, "path": str(path),
            "content": "Unselected donor-only phrase silver heron.",
            "content_sha256": hashlib.sha256(b"Unselected donor-only phrase silver heron.").hexdigest()})
        donor_path = self.m.indexes_dir() / "legacy-donor.json"
        donor_path.write_text(json.dumps(donor))
        chunk = original["files"][0]["chunks"][0]
        chunk.pop("content", None)
        chunk.pop("content_path", None)
        chunk["duplicate_of_existing_index"] = True
        source.write_text(json.dumps(original))
        self.catalog.delete("index:synthetic")
        # Reproduce a previously completed schema-3 projection with no body.
        self.catalog.maintain("index:synthetic", source, enrich=self.m.enrich_conversation_projection)
        return source, donor_path, text

    def recover_legacy(self):
        with patch.object(self.m, "find_existing_chunk_content", side_effect=AssertionError("unbounded lookup")), \
                patch.object(self.m, "list_indexes", side_effect=AssertionError("unbounded index scan")), \
                patch.object(self.m, "call_model", side_effect=AssertionError("CPU recovery called model")):
            for _ in range(200):
                self.m.maintain_conversation_evidence(self.conv)
                row = self.catalog.read("index:synthetic", '["files",0,"chunks",0]', budget=RecallBudget())
                if row["text"]:
                    return row
        self.fail("automatic legacy chunk recovery did not converge")

    def test_legacy_inline_deduplication_recovers_in_light_lane_without_broadening_sources(self):
        source, donor, text = self.legacy_duplicate()
        canonical = source.read_bytes()
        recovered = self.recover_legacy()
        self.assertEqual(recovered["text"], text)
        self.assertEqual(source.read_bytes(), canonical)
        self.assertTrue(recovered["metadata"]["materialized_from_legacy_duplicate"])
        rows = self.services().search("documents", "Mira brass compass", RecallBudget())
        self.assertIn("Mira", "\n".join(row.text for row in rows))
        self.assertNotIn("silver heron", "\n".join(row.text for row in rows))
        for row in rows:
            self.assertEqual(row.source["owner"], "index:synthetic")
        other_rows = self.services().search("documents", "silver heron", RecallBudget())
        self.assertNotIn("silver heron", "\n".join(row.text for row in other_rows))

    def test_recovered_owned_chunk_survives_donor_deletion_and_projection_rebuild(self):
        source, donor, text = self.legacy_duplicate(owned=True)
        recovered = self.recover_legacy()
        cache = pathlib.Path(recovered["metadata"]["_content_source"])
        self.assertTrue(cache.is_relative_to(self.m.indexes_dir() / "synthetic.chunks"))
        donor_projection = self.catalog.model("chunk-locator:legacy-donor").path
        self.m.delete_index_snapshot(json.loads(donor.read_text()))
        self.assertFalse(donor_projection.exists())
        self.assertTrue(cache.exists())
        original = json.loads(source.read_text())
        self.assertEqual(self.m.read_chunk_content(original, original["files"][0]["chunks"][0]), text)
        self.assertEqual(self.m.index_artifact_warnings(original), [])
        self.catalog.delete("index:synthetic")
        enrich = lambda path, value, budget: self.m.enrich_conversation_projection(path, value, budget, index_id="synthetic")
        self.catalog.maintain("index:synthetic", source, enrich=enrich)
        self.assertEqual(self.catalog.read("index:synthetic", '["files",0,"chunks",0]', budget=RecallBudget())["text"], text)
        services = self.services()
        rows = services.search("documents", "brass compass", RecallBudget())
        self.assertTrue(rows)
        services.verify_sources([row.source for row in rows], RecallBudget())
        self.m.delete_index_snapshot(json.loads(source.read_text()))
        self.assertFalse(cache.exists())
        self.assertFalse(self.catalog.model("index:synthetic").path.exists())

    def test_changed_or_unsafe_legacy_donor_cannot_supply_requested_hash(self):
        source, donor, text = self.legacy_duplicate(owned=True)
        bindings = self.m.conversation_chunk_bindings()
        for _ in range(50):
            bindings.discover(RecallBudget())
        chunk = json.loads(donor.read_text())["files"][0]["chunks"][0]
        stored = self.m.indexes_dir() / chunk["content_path"]
        stored.write_text("Changed donor body.")
        digest = hashlib.sha256(text.encode()).hexdigest()
        self.assertIsNone(bindings.materialize("synthetic", digest, RecallBudget()))
        stored.unlink()
        outside = self.root / "outside.txt"
        outside.write_text(text)
        stored.symlink_to(outside)
        self.assertIsNone(bindings.materialize("synthetic", digest, RecallBudget()))
        self.assertEqual(self.catalog.read("index:synthetic", '["files",0,"chunks",0]', budget=RecallBudget())["text"], "")

    def test_recovered_cache_revocation_and_target_approval_remain_enforced(self):
        _source, _donor, text = self.legacy_duplicate()
        recovered = self.recover_legacy()
        services = self.services()
        rows = services.search("documents", "brass compass", RecallBudget())
        pathlib.Path(recovered["metadata"]["_content_source"]).write_text("Damaged recovered cache.")
        with self.assertRaisesRegex(RecallStopped, "document-cache-changed"):
            services.verify_sources([row.source for row in rows], RecallBudget())
        with patch.object(self.m, "source_reads_permitted", return_value=False):
            self.assertFalse(self.services().search("documents", "brass compass", RecallBudget()))

    def test_bootstrap_preserves_high_value_memory_before_planner_says_sufficient(self):
        rows = [{"id": "reviewed", "text": "The user prefers concise answers. " * 30,
                 "source": "manual", "importance": 5},
                {"id": "unreviewed", "text": "Always use the invented nickname.", "pinned": True,
                 "source": "auto-model-proposed"}]
        self.m.memories_path().write_text("\n".join(json.dumps(row) for row in rows))
        self.conv["recall_mode"] = "planner"
        self.m.save_conversation(self.conv)
        prompts = []
        def model(**kwargs):
            prompts.append(json.dumps(kwargs["messages"]))
            return {"decision": "sufficient", "queries": []}
        with patch.object(self.m, "recall_model_call", side_effect=model):
            messages, sources, diagnostics = self.m.prepare_conversation_chat_context(self.conv, "Hello",
                [{"role": "system", "content": "Synthetic instructions"}], [],
                governor={"prompt_budget_tokens": 10000, "prompt_tokens_estimate": 100}, chat_model="fixture")
        self.assertIn("prefers concise", prompts[0])
        self.assertIn("prefers concise", messages[0]["content"])
        self.assertNotIn("invented nickname", prompts[0])
        self.assertTrue(any(row.get("provider") == "memory" for row in sources))
        self.assertEqual(diagnostics["model_calls"], 1)
        # A subsequent full search must not invalidate the shorter bootstrap receipt.
        services = self.services()
        initial = services.bootstrap(RecallBudget())
        services.search("memory", "concise", RecallBudget())
        services.verify_sources([row.source for row in initial], RecallBudget())

    def test_explicit_project_scope_filters_documents_and_saved_conversation_memories(self):
        project_a, project_b = self.documents / "a", self.documents / "b"
        project_a.mkdir()
        project_b.mkdir()
        file_a, file_b = project_a / "note.org", project_b / "note.org"
        file_a.write_text("The scoped meeting is Friday.")
        file_b.write_text("The unrelated meeting is Sunday.")
        self.conv["context_items"] = [{"kind": "file", "path": str(file_a)}]
        self.m.save_conversation(self.conv)
        other = self.m.new_conversation("Other project")
        other["context_items"] = [{"kind": "file", "path": str(file_b)}]
        self.m.save_conversation(other)
        rows = [{"id": "a", "text": "Use the north entrance.", "source": "manual", "conversation_id": self.conv["id"]},
                {"id": "b", "text": "Use the south entrance.", "source": "manual", "conversation_id": other["id"]}]
        self.m.memories_path().write_text("\n".join(json.dumps(row) for row in rows))
        self.catalog.maintain_jsonl("memory:reviewed", self.m.memories_path())
        selected = dict(self.conv, context_items=[*self.conv["context_items"], {"kind": "file", "path": str(file_b)}])
        scope = {"mode": "current-project", "roots": [str(project_a)]}
        services = self.m.make_conversation_evidence_services(selected, RecallBudget(), project_scope=scope)
        docs = services.search("documents", "meeting", RecallBudget())
        memories = services.search("memory", "entrance", RecallBudget())
        self.assertIn("Friday", "\n".join(row.text for row in docs))
        self.assertNotIn("Sunday", "\n".join(row.text for row in docs))
        self.assertEqual([row.source["id"] for row in memories], ["a"])
        self.conv["context_items"] = other["context_items"]
        self.m.save_conversation(self.conv)
        with self.assertRaisesRegex(RecallStopped, "memory-scope-changed"):
            services.verify_sources([row.source for row in memories], RecallBudget())

    def test_large_project_memory_membership_converges_in_light_lane_and_reads_only_proven_header(self):
        from motoko_core.conversation_revisions import read_revision
        from motoko_core import conversation_revisions
        from motoko_core.episodic_history import history_read_connection
        import sqlite3
        note = self.documents / "scope.org"
        note.write_text("* Scoped project")
        other = self.m.new_conversation("Large scoped source")
        other["context_items"] = [{"kind": "file", "path": str(note)}]
        other["messages"] = [{"role": "user", "content": "Synthetic long history 雪. " * 14000}]
        self.m.save_conversation(other)
        source = self.m.conversation_path(other["id"])
        self.assertGreater(source.stat().st_size, 262144)
        self.m.memories_path().write_text(json.dumps({"id": "large", "source": "manual", "text": "Aurora uses the north entrance.",
                                                     "conversation_id": other["id"]}))
        self.catalog.maintain_jsonl("memory:reviewed", self.m.memories_path())
        scope = {"mode": "current-project", "roots": [str(self.documents)]}
        before = self.m.make_conversation_evidence_services(self.conv, RecallBudget(), project_scope=scope)
        self.assertFalse(before.search("memory", "Aurora entrance", RecallBudget()))
        with patch.object(self.m, "call_model", side_effect=AssertionError("metadata migration called model")):
            for _ in range(200):
                self.m.maintain_conversation_evidence(self.conv)
                try:
                    read_revision(source, RecallBudget())
                except RecallStopped as exc:
                    self.assertEqual(exc.reason, "conversation-revision-pending")
                else:
                    break
            else:
                self.fail("reviewed-memory source metadata did not converge")
        @contextlib.contextmanager
        def header_only(path, **kwargs):
            with history_read_connection(path, **kwargs) as db:
                db.set_authorizer(lambda action, table, column, *_:
                    sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == "state" and column == "snapshot"
                    else sqlite3.SQLITE_OK)
                yield db
        with patch.object(conversation_revisions, "history_read_connection", header_only):
            budget = RecallBudget(max_source_bytes=100000)
            services = self.m.make_conversation_evidence_services(self.conv, budget, project_scope=scope)
            rows = services.search("memory", "Aurora entrance", budget)
        self.assertEqual([row.source["id"] for row in rows], ["large"])
        self.assertLess(budget.source_bytes, 100000)
        other["context_items"] = []
        self.m.save_conversation(other)
        with self.assertRaisesRegex(RecallStopped, "memory-scope-changed"):
            services.verify_sources([row.source for row in rows], RecallBudget())

    def test_noncanonical_chat_json_cannot_grant_project_membership(self):
        other = self.m.new_conversation("Unscoped source")
        other["context_items"] = []
        self.m.save_conversation(other)
        misleading = dict(other, context_items=[{"kind": "file", "path": str(self.documents / "note.org")}])
        self.m.conversation_path(other["id"]).write_text(json.dumps(misleading))
        self.m.memories_path().write_text(json.dumps({"id": "unscoped", "source": "manual", "text": "Aurora meeting.",
                                                     "conversation_id": other["id"]}))
        self.catalog.maintain_jsonl("memory:reviewed", self.m.memories_path())
        services = self.m.make_conversation_evidence_services(self.conv, RecallBudget(),
            project_scope={"mode": "current-project", "roots": [str(self.documents)]})
        self.assertFalse(services.search("memory", "Aurora meeting", RecallBudget()))

    def test_unreviewed_memory_does_not_start_source_revision_backfill(self):
        self.m.memories_path().write_text(json.dumps({"id": "unreviewed", "source": "auto-model-proposed", "text": "Unreviewed guess.",
                                                     "conversation_id": self.conv["id"]}))
        self.catalog.maintain_jsonl("memory:reviewed", self.m.memories_path())
        with patch("motoko_core.conversation_revisions.maintain_revision", side_effect=AssertionError("unreviewed source backfill")):
            report = self.m.maintain_reviewed_memory_revisions(self.conv, self.catalog, RecallBudget())
        self.assertEqual(report["reason"], "no-referenced-conversation")

    def saved_context(self):
        from motoko_core.memory import normalize_memory_row
        memory = normalize_memory_row({"id": "saved", "source": "manual", "text": "Use a short written agenda."}, 1)
        self.m.memories_path().write_text(json.dumps(memory))
        self.catalog.maintain_jsonl("memory:reviewed", self.m.memories_path())
        dependencies = self.m.memory_source_dependencies([memory], [self.conv])
        profile = {"text": "Stable preference: prepare a concise agenda.", "source_dependencies": dependencies,
                   "memory_ids": [memory["id"]], "conversation_ids": [self.conv["id"]]}
        self.m.profile_path().write_text(json.dumps(profile))
        dossier = {"id": "selected", "summary": "Derived meeting context: the old agreement was Thursday.",
                   "source_dependencies": self.m.memory_source_dependencies([memory], [self.conv], profile),
                   "source_memories": [{"id": memory["id"]}], "source_conversations": [{"id": self.conv["id"]}],
                   "profile_used": True}
        self.m.dossiers_dir().mkdir(parents=True, exist_ok=True)
        self.m.dossier_path("selected").write_text(json.dumps(dossier))
        self.conv["context_items"] = [{"kind": "dossier", "id": "selected"}]
        self.m.save_conversation(self.conv)
        for owner, path in self.m.conversation_saved_memory_selection(self.conv).items():
            for _ in range(100):
                report = self.catalog.maintain(owner, path, max_bytes=127, max_records=2)
                if report["ready"]:
                    break
            self.assertTrue(report["ready"], report)
        return memory, profile, dossier

    def test_raw_dossier_receipts_survive_compaction_and_block_appended_correction(self):
        from motoko_core.dossier_sources import snapshot, verify
        from motoko_core.history_search import maintain_history_search
        from motoko_core.conversation_runtime import fresh_window
        _memory, _profile, dossier = self.saved_context()
        path = self.m.conversation_path(self.conv["id"])
        maintain_history_search(path)
        text, dependency = snapshot(path, "Thursday", max_chars=4000, budget=RecallBudget())
        self.assertIn("Thursday", text)
        dossier["profile_used"] = False
        dossier["source_dependencies"] = {"schema": "memory-sources-v2", "memories": {},
            "conversations": {self.conv["id"]: dependency}, "raw_conversations": {self.conv["id"]: dependency}}
        dossier["source_memories"] = []
        self.m.dossier_path("selected").write_text(json.dumps(dossier))
        self.catalog.maintain("dossier:selected", self.m.dossier_path("selected"))
        fresh_window(self.conv, path=path, updated="synthetic", keep_messages=0)
        verify(path, dependency)
        self.assertEqual(self.m.memory_artifact_stale_reason(dossier), "")
        self.assertTrue(any(row.source.get("kind") == "dossier" for row in self.services().search("memory", "meeting", RecallBudget())))
        self.conv["messages"].append({"role": "user", "content": "Correction: meet Friday instead."})
        self.m.save_conversation(self.conv)
        with self.assertRaises(RecallStopped):
            verify(path, dependency)
        self.assertTrue(self.m.memory_artifact_stale_reason(dossier))
        self.assertFalse(any(row.source.get("kind") == "dossier" for row in self.services().search("memory", "meeting", RecallBudget())))

    def test_profile_backed_dossier_survives_compaction_and_still_tracks_raw_sources(self):
        from motoko_core.conversation_runtime import fresh_window
        with patch.object(self.m, "quiet_model", return_value="The user reported Thursday meetings."), \
             patch.object(self.m, "summarize_blocks", return_value="The user reported Thursday meetings."):
            profile = self.m.refresh_profile_dossier()
            dossier = self.m.build_memory_dossier("Thursday", project_scope={"mode": "all-projects", "roots": []})
        self.assertTrue(dossier["profile_used"])
        self.assertEqual(profile["source_dependencies"]["schema"], "memory-sources-v2")
        fresh_window(self.conv, path=self.m.conversation_path(self.conv["id"]), updated="synthetic", keep_messages=0)
        self.assertEqual(self.m.memory_artifact_stale_reason(profile), "")
        self.assertEqual(self.m.memory_artifact_stale_reason(dossier), "")
        self.conv["messages"].append({"role": "user", "content": "We now meet Friday."})
        self.m.save_conversation(self.conv)
        self.assertTrue(self.m.memory_artifact_stale_reason(profile))
        self.assertTrue(self.m.memory_artifact_stale_reason(dossier))

    def test_raw_dossier_receipts_reject_forgery_and_incomplete_manifests(self):
        from motoko_core.dossier_sources import snapshot, verify
        path = self.m.conversation_path(self.conv["id"])
        _text, original = snapshot(path, "Thursday", max_chars=4000, budget=RecallBudget())
        for mutation in ("hash", "scope", "empty", "oversize", "version"):
            with self.subTest(mutation=mutation):
                receipt = copy.deepcopy(original)
                if mutation == "hash":
                    receipt["spans"][0]["content_sha256"] = "0" * 64
                elif mutation == "scope":
                    receipt["spans"][0]["conversation_id"] = "forbidden-synthetic-realm"
                elif mutation == "empty":
                    receipt["spans"] = []
                elif mutation == "oversize":
                    receipt["spans"] *= 13
                else:
                    receipt["schema"] = "unknown-future-schema"
                with self.assertRaises(RecallStopped):
                    verify(path, receipt)

    def test_null_legacy_dependencies_queue_reprocessing_without_crashing(self):
        _memory, _profile, dossier = self.saved_context()
        dossier["source_dependencies"] = None
        self.m.dossier_path("selected").write_text(json.dumps(dossier))
        self.m.migrate_memory_source_artifacts(limit=8)
        job = self.m.read_memory_source_job(self.m.memory_source_jobs_dir() / "dossier-selected.json")
        self.assertEqual(job["status"], "pending")
        dossier["source_dependencies"] = {"schema": "memory-sources-v2", "memories": {},
            "conversations": {}, "raw_conversations": None}
        self.assertTrue(self.m.memory_artifact_stale_reason(dossier))

    def test_legacy_dossier_upgrade_queues_reprocessing_without_relabelling(self):
        _memory, _profile, dossier = self.saved_context()
        original = self.m.dossier_path("selected").read_bytes()
        self.m.migrate_memory_source_artifacts(limit=8)
        job = self.m.read_memory_source_job(self.m.memory_source_jobs_dir() / "dossier-selected.json")
        self.assertEqual(job["status"], "pending")
        self.assertEqual(self.m.dossier_path("selected").read_bytes(), original)

    def test_profile_and_selected_dossier_use_exact_dependencies_and_distinct_authority(self):
        self.saved_context()
        forbidden = ["load_profile_dossier", "load_dossier_if_exists", "load_memories", "list_conversations", "memory_artifact_stale_reason"]
        with contextlib.ExitStack() as stack:
            for name in forbidden:
                stack.enter_context(patch.object(self.m, name, side_effect=AssertionError("unbounded " + name)))
            services = self.services()
            rows = services.search("memory", "meeting agenda", RecallBudget())
            bootstrap = services.bootstrap(RecallBudget())
            services.verify_sources([row.source for row in rows + bootstrap], RecallBudget())
        self.assertEqual({row.source.get("kind") for row in rows}, {"memory", "profile", "dossier"})
        self.assertTrue(any("concise agenda" in row.text for row in bootstrap))
        self.assertTrue(all(not row.source["reviewed"] for row in rows if row.source["kind"] in {"profile", "dossier"}))
        self.assertEqual(services.unsupported_attachments, [])
        from motoko_core.evidence import evidence_dependencies
        dependencies = evidence_dependencies([row.source for row in rows])
        services.verify_dependencies(dependencies, RecallBudget())

    def test_memory_correction_invalidates_profile_dossier_and_retained_draft_receipts(self):
        memory, _profile, _dossier = self.saved_context()
        services = self.services()
        rows = services.search("memory", "meeting agenda", RecallBudget())
        from motoko_core.evidence import evidence_dependencies
        dependencies = evidence_dependencies([row.source for row in rows if row.source.get("derived")])
        self.m.memories_path().write_text(json.dumps(dict(memory, text="Use an oral briefing instead.")))
        with self.assertRaises(RecallStopped):
            services.verify_dependencies(dependencies, RecallBudget())
        self.catalog.maintain_jsonl("memory:reviewed", self.m.memories_path())
        current = self.services().search("memory", "briefing agenda", RecallBudget())
        self.assertFalse(any(row.source.get("derived") for row in current))

    def test_canonical_conversation_correction_rejects_cached_dossier_revision(self):
        self.saved_context()
        services = self.services()
        rows = services.search("memory", "meeting", RecallBudget())
        dossier = next(row for row in rows if row.source.get("kind") == "dossier")
        self.conv["messages"][0]["content"] = "Correction: we met on Saturday."
        self.m.save_conversation(self.conv)
        with self.assertRaisesRegex(RecallStopped, "saved-context-source-changed"):
            services.verify_sources([dossier.source], RecallBudget())

    def test_legacy_or_incomplete_derived_manifests_are_withheld(self):
        _memory, _profile, dossier = self.saved_context()
        for dependencies in (None, {"schema": "memory-sources-v1", "memories": {}, "conversations": {}}):
            dossier["source_dependencies"] = dependencies
            self.m.dossier_path("selected").write_text(json.dumps(dossier))
            self.catalog.maintain("dossier:selected", self.m.dossier_path("selected"))
            rows = self.services().search("memory", "meeting", RecallBudget())
            self.assertFalse(any(row.source.get("kind") == "dossier" for row in rows))

    def test_conversation_deletion_removes_profile_and_dossier_projection_bytes(self):
        self.saved_context()
        paths = [self.catalog.model(owner).path for owner in ("profile:default", "dossier:selected")]
        self.assertTrue(all(path.exists() for path in paths))
        self.m.delete_conversation_and_artifacts(self.conv)
        self.assertFalse(any(path.exists() for path in paths))


if __name__ == "__main__":
    unittest.main()
