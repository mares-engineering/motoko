#!/usr/bin/env python3
"""Synthetic archive lifecycle regressions; no private state or model calls."""
import copy
import contextlib
import json
import os
import pathlib
import sqlite3
import sys
import tempfile
import hashlib
import signal
import subprocess
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core import episodic_history as history
from motoko_core.conversations import save_conversation_record, list_conversation_records


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = pathlib.Path(self.temp.name) / "fixture.json"
        self.conv = {"id": "fixture", "messages": [{"role": "user", "content": "same"}], "title": "Fixture"}

    def save(self, conv=None, **kwargs):
        history.save_history_snapshot(self.conv if conv is None else conv, self.path, updated="synthetic", **kwargs)

    def test_conversation_list_orders_by_last_save_across_native_and_imported_ids(self):
        records = [
            ("20260101-000000-old", "2026-01-01T00:00:00+00:00", "2026-10-07T10:00:00+00:00"),
            ("20261006-000000-new", "2026-10-06T00:00:00+00:00", "2026-10-06T12:00:00+00:00"),
            ("chatgpt-synthetic", "2025-01-01T00:00:00+00:00", "2026-10-05T12:00:00+00:00"),
        ]
        for identifier, created, updated in records:
            record = {"id": identifier, "title": "Synthetic ordering fixture", "created": created,
                      "messages": [{"role": "user", "content": "Synthetic chat"}]}
            history.save_history_snapshot(record, self.path.with_name(identifier + ".json"), updated=updated)
        self.assertEqual([r["id"] for r in list_conversation_records(self.path.parent)],
                         [r[0] for r in records])

        imported_path = self.path.with_name("chatgpt-synthetic.json")
        imported = history.load_history_snapshot(imported_path)
        imported["messages"].append({"role": "user", "content": "Synthetic new interaction"})
        history.save_history_snapshot(imported, imported_path, updated="2026-10-07T11:00:00+00:00")
        latest = list_conversation_records(self.path.parent)
        self.assertEqual(latest[0]["id"], "chatgpt-synthetic")
        self.assertEqual(latest[0]["created"], "2025-01-01T00:00:00+00:00")
        self.assertEqual(latest[0]["updated"], "2026-10-07T11:00:00+00:00")

    def test_conversation_list_compares_actual_times_across_offsets(self):
        for identifier, updated in (("a-later", "2026-10-07T10:00:00Z"),
                                    ("z-earlier", "2026-10-07T11:30:00+02:00")):
            record = {"id": identifier, "messages": [{"role": "user", "content": "Synthetic chat"}]}
            history.save_history_snapshot(record, self.path.with_name(identifier + ".json"), updated=updated)
        self.assertEqual([r["id"] for r in list_conversation_records(self.path.parent)],
                         ["a-later", "z-earlier"])

    def test_conversation_list_falls_back_to_created_and_keeps_unknown_dates_last(self):
        records = [
            {"id": "a-missing", "created": "2026-10-07T10:00:00+00:00"},
            {"id": "b-invalid", "created": "2026-10-06T10:00:00+00:00", "updated": "invalid"},
            {"id": "c-nonstring", "created": "2026-10-05T10:00:00+00:00", "updated": 42},
            {"id": "z-unknown"},
            {"id": "y-unknown"},
        ]
        for record in records:
            record["messages"] = [{"role": "user", "content": "Synthetic legacy chat"}]
            self.path.with_name(record["id"] + ".json").write_text(json.dumps(record))
        expected = [r["id"] for r in records]
        self.assertEqual([r["id"] for r in list_conversation_records(self.path.parent)], expected)
        self.assertEqual([r["id"] for r in list_conversation_records(self.path.parent)], expected)

    def test_repeated_identical_turns_restart_and_stale_snapshot(self):
        first_message = self.conv["messages"][0]
        self.save()
        self.assertIs(first_message, self.conv["messages"][0])
        stale = copy.deepcopy(self.conv)
        self.save()
        self.conv = history.load_history_snapshot(self.path)
        self.conv["messages"].append({"role": "user", "content": "same"})
        self.save()
        rows = history.history_rows(self.path)
        self.assertEqual([r["ordinal"] for r in rows], [0, 1])
        self.assertNotEqual(rows[0]["message_id"], rows[1]["message_id"])
        with self.assertRaises(history.StaleConversation):
            self.save(stale)
        self.assertEqual(len(history.history_rows(self.path)), 2)

    def test_compaction_preserves_raw_and_lineage(self):
        self.conv["messages"] *= 5
        self.save(rollover={"retained_message_count": 2, "summary": "synthetic summary"})
        self.assertEqual(len(self.conv["messages"]), 2)
        self.assertEqual(len(history.history_rows(self.path)), 5)
        self.assertEqual(self.conv["context_window"]["window_number"], 1)
        self.assertEqual(len({row["message_id"] for row in self.conv["messages"]}), 2)
        self.conv["messages"].append({"role": "assistant", "content": "new window"})
        self.save()
        rows = history.history_rows(self.path)
        self.assertNotEqual(rows[0]["window_id"], rows[-1]["window_id"])
        self.assertEqual(self.conv["messages"][-1]["ordinal"], 5)

    def test_fork_preserves_archived_versions_windows_and_independent_continuation(self):
        self.save()
        self.conv["messages"][0]["content"] = "corrected first turn"
        self.conv["messages"].append({"role": "assistant", "content": "second turn"})
        self.save(rollover={"retained_message_count": 1, "summary": "synthetic summary"})
        self.conv.update(working_notes={"source_refs": [{"conversation_id": "fixture", "message_id": self.conv["messages"][0]["message_id"]}]},
                         working_state_job={"status": "pending"}, queued_prompts=["stay in parent"], pending_images=[],
                         context_items=[{"kind": "index", "id": "synthetic-index"}], chat_model="synthetic-model")
        self.save()
        before = self.path.read_bytes()
        target = self.path.with_name("fork.json")
        child = history.fork_history_snapshot(self.path, target, title="Alternative", updated="fork-time",
                                              expected_revision=self.conv["history_revision"])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(len(history.history_rows(target)), 3)
        self.assertEqual([r["content"] for r in history.current_history_rows(target)], ["corrected first turn", "second turn"])
        self.assertEqual(len(child["messages"]), 1)
        self.assertEqual(child["context_window"], self.conv["context_window"])
        self.assertEqual(child["working_notes"]["source_refs"][0]["conversation_id"], "fork")
        self.assertEqual(child["fork_origin"]["conversation_id"], "fixture")
        self.assertEqual(child["chat_model"], "synthetic-model")
        self.assertEqual(child["context_items"], self.conv["context_items"])
        self.assertNotIn("working_state_job", child)
        self.assertNotIn("queued_prompts", child)
        self.assertNotIn("pending_images", child)
        child["messages"].append({"role": "user", "content": "child only"})
        history.save_history_snapshot(child, target, updated="later")
        self.conv["messages"].append({"role": "user", "content": "parent only"})
        self.save()
        self.assertEqual(history.current_history_rows(target)[-1]["content"], "child only")
        self.assertTrue(all(r["conversation_id"] == "fork" for r in history.history_rows(target)))
        history.delete_history(self.path)
        self.assertEqual(len(history.current_history_rows(target)), 3)

    def test_fork_rejects_stale_deleted_collision_and_cancelled_sources(self):
        self.save()
        target = self.path.with_name("fork.json")
        with self.assertRaises(history.StaleConversation):
            history.fork_history_snapshot(self.path, target, title=None, updated="later", expected_revision=0)
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            history.fork_history_snapshot(self.path, target, title=None, updated="later", expected_revision=1, cancel_event=cancel)
        self.assertFalse(history.history_path(target).exists())
        history.fork_history_snapshot(self.path, target, title=None, updated="later", expected_revision=1)
        with self.assertRaises(history.HistoryError):
            history.fork_history_snapshot(self.path, target, title=None, updated="later", expected_revision=1)
        history.delete_history(self.path)
        with self.assertRaises(history.HistoryError):
            history.fork_history_snapshot(self.path, self.path.with_name("another.json"), title=None, updated="later", expected_revision=1)

    def test_fork_failed_copy_is_not_published_and_projection_can_recover(self):
        self.save()
        target = self.path.with_name("fork.json")
        with patch("motoko_core.message_parts.copy_fork_assets", side_effect=OSError("copy interrupted")):
            with self.assertRaises(OSError):
                history.fork_history_snapshot(self.path, target, title=None, updated="later", expected_revision=1)
        self.assertEqual([r["id"] for r in list_conversation_records(self.path.parent)], ["fixture"])
        project = history._project
        def fail_final(path, snapshot):
            if path == target:
                raise OSError("projection interrupted")
            return project(path, snapshot)
        with patch.object(history, "_project", side_effect=fail_final):
            child = history.fork_history_snapshot(self.path, target, title=None, updated="later", expected_revision=1)
        self.assertFalse(target.exists())
        self.assertEqual(history.load_history_snapshot(target), child)
        self.assertTrue(target.exists())

    def test_fork_cancellation_during_copy_keeps_source_and_hides_partial_copy(self):
        self.conv["messages"] = [{"role": "user", "content": f"Synthetic turn {i}"} for i in range(65)]
        self.save()
        before = self.path.read_bytes()
        cancel = threading.Event()
        target = self.path.with_name("fork.json")
        with self.assertRaises(InterruptedError):
            history.fork_history_snapshot(self.path, target, title=None, updated="later", expected_revision=1,
                                          cancel_event=cancel, progress=lambda _: cancel.set())
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(history.history_path(target).exists())
        self.assertEqual([row["id"] for row in list_conversation_records(self.path.parent)], ["fixture"])

    def test_projection_failure_restarts_and_exact_retry_without_duplicates(self):
        original = copy.deepcopy(self.conv)
        with patch.object(history, "_project", side_effect=OSError("simulated power interruption")):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(self.conv, original)
        self.assertFalse(self.path.exists())
        self.save()
        self.assertEqual(len(history.history_rows(self.path)), 1)
        self.path.write_bytes(b'{"truncated":')
        recovered = history.load_history_snapshot(self.path)
        self.assertEqual(recovered, self.conv)
        self.assertEqual(json.loads(self.path.read_text()), self.conv)

    def test_missing_or_truncated_archive_fails_before_source_replacement(self):
        self.save()
        original = self.path.read_bytes()
        history.history_path(self.path).write_bytes(b"truncated database")
        with self.assertRaises(history.HistoryError):
            self.save()
        self.assertEqual(self.path.read_bytes(), original)
        with self.assertRaises(history.HistoryError):
            history.load_history_snapshot(self.path)
        history.history_path(self.path).unlink()
        with self.assertRaises(history.HistoryError):
            history.load_history_snapshot(self.path)

    def test_delete_blocks_stale_writers_and_preserves_other_conversation(self):
        self.save()
        other = self.path.with_name("other.json")
        other_conv = {"id": "other", "messages": [{"role": "user", "content": "other fixture"}]}
        history.save_history_snapshot(other_conv, other, updated="synthetic")
        history.delete_history(self.path)
        self.assertIsNone(history.load_history_snapshot(self.path))
        self.assertEqual(history.history_rows(self.path), [])
        with self.assertRaises(history.HistoryError):
            self.save()
        self.assertEqual(len(history.history_rows(other)), 1)
        self.assertFalse(history.history_path(self.path).exists())

    def test_message_edits_preserve_original_versions(self):
        self.save()
        self.conv["messages"][0]["content"] = "corrected draft"
        self.save()
        rows = history.history_rows(self.path)
        self.assertEqual({r["content"] for r in rows}, {"same", "corrected draft"})
        self.assertEqual(len({r["message_id"] for r in rows}), 1)

    def test_save_uses_indexes_without_lifetime_scan(self):
        self.save()
        self.conv["messages"] = []
        for index in range(250):
            self.conv["messages"] = [{"role": "user", "content": str(index)}]
            self.save()
        with sqlite3.connect(history.history_path(self.path)) as db:
            plans = db.execute("EXPLAIN QUERY PLAN SELECT ordinal,window_id,role FROM messages WHERE message_id=?", ("x",)).fetchall()
            self.assertTrue(any("SEARCH" in str(row) for row in plans), plans)
        self.assertEqual(len(history.history_rows(self.path, limit=1000)), 251)

    def test_version_pagination_and_bounded_resumable_migration(self):
        self.save()
        self.conv["messages"][0]["content"] = "edited"
        self.save()
        first = history.history_rows(self.path, limit=1)[0]
        second = history.history_rows(self.path, after_ordinal=first["ordinal"],
            after_content_sha256=first["content_sha256"], limit=1)[0]
        self.assertNotEqual(first["content_sha256"], second["content_sha256"])
        for index in range(3):
            (self.path.parent / f"legacy-{index}.json").write_text(json.dumps({
                "id": f"legacy-{index}", "messages": [{"role": "user", "content": str(index)}]}))
        first_pass = history.migration_step(self.path.parent, max_files=2)
        self.assertLessEqual(first_pass["files_examined"], 2)
        for _ in range(3):
            history.migration_step(self.path.parent, max_files=2)
        self.assertEqual(len(list(self.path.parent.glob("*.history.sqlite"))), 4)
        before = self.conv["history_revision"]
        self.assertEqual(history.load_history_snapshot(self.path)["history_revision"], before)

    def test_list_recovers_committed_snapshot_without_json(self):
        self.save()
        self.path.unlink()
        self.assertEqual(list_conversation_records(self.path.parent)[0]["id"], "fixture")
        self.assertTrue(self.path.exists())

    def test_shared_live_edits_and_queue_survive_projection_io(self):
        self.save()
        message = self.conv["messages"][0]
        messages = self.conv["messages"]
        queue = self.conv.setdefault("queued_prompts", [])
        original_project = history._project
        def while_syncing(path, snapshot):
            message["content"] = "streamed delta"
            queue.append({"content": "typed during fsync"})
            messages.append({"role": "assistant", "content": "new answer"})
            self.conv["title"] = "foreground rename"
            original_project(path, snapshot)
        with patch.object(history, "_project", side_effect=while_syncing):
            self.save()
        self.assertIs(self.conv["messages"], messages)
        self.assertIs(self.conv["queued_prompts"], queue)
        self.assertIs(self.conv["messages"][0], message)
        self.assertEqual(message["content"], "streamed delta")
        self.assertEqual(self.conv["title"], "foreground rename")
        self.assertEqual(queue[0]["content"], "typed during fsync")
        self.save()
        restored = history.load_history_snapshot(self.path)
        self.assertEqual(restored["messages"][-1]["content"], "new answer")
        self.assertEqual({r["content"] for r in history.history_rows(self.path)}, {"same", "streamed delta", "new answer"})

    def test_compaction_retry_and_append_during_projection(self):
        self.conv["messages"] = [{"role": "user", "content": str(i)} for i in range(8)]
        rollover = {"retained_message_count": 2, "summary": "summary"}
        with patch.object(history, "_project", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                self.save(rollover=rollover)
        self.save(rollover=rollover)
        self.assertEqual([row["content"] for row in self.conv["messages"]], ["6", "7"])
        self.assertEqual(len(history.history_rows(self.path)), 8)
        self.conv["messages"].extend({"role": "user", "content": str(i)} for i in range(8, 12))
        project = history._project
        def append_during_io(path, snapshot):
            self.conv["messages"].append({"role": "user", "content": "concurrent append"})
            project(path, snapshot)
        with patch.object(history, "_project", side_effect=append_during_io):
            self.save(rollover=rollover)
        self.assertEqual([r["content"] for r in self.conv["messages"]], ["10", "11", "concurrent append"])
        self.save()
        self.assertEqual(len(history.history_rows(self.path)), 13)

    def test_compaction_refuses_changed_model_input(self):
        digest = history._hash({"summary": "", "messages": self.conv["messages"]})
        self.conv["messages"].append({"role": "user", "content": "new turn"})
        with self.assertRaises(history.StaleConversation):
            self.save(rollover={"retained_message_count": 1, "summary": "old", "source_sha256": digest})
        self.assertEqual(len(self.conv["messages"]), 2)
        self.assertFalse(history.history_path(self.path).exists())

    def test_versions_paginate_across_ordinal_boundaries_and_current_only(self):
        self.save()
        for content in ("v2", "v3", "v4"):
            self.conv["messages"][0]["content"] = content
            self.save()
        self.conv["messages"].append({"role": "assistant", "content": "next"})
        self.save()
        rows, ordinal, digest = [], -1, None
        while True:
            page = history.history_rows(self.path, after_ordinal=ordinal, after_content_sha256=digest, limit=1)
            if not page:
                break
            rows.extend(page)
            ordinal, digest = page[-1]["ordinal"], page[-1]["content_sha256"]
        self.assertEqual(len(rows), 5)
        self.assertEqual(len({(r["ordinal"], r["content_sha256"]) for r in rows}), 5)
        current = history.current_history_rows(self.path)
        self.assertEqual([r["content"] for r in current], ["v4", "next"])
        self.assertEqual(history.current_history_rows(self.path, after_ordinal=0, through_ordinal=1), current[1:])
        with history.history_read_connection(self.path) as db:
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("DELETE FROM messages")

    def migrate_until_done(self, directory=None, **kwargs):
        directory = directory or self.path.parent
        for _ in range(200):
            report = history.migration_step(directory, **kwargs)
            if history.history_path(self.path).exists():
                return report
        self.fail("migration did not finish: " + str(report))

    def test_oversized_migration_resumes_without_rewriting_lifetime_checkpoint(self):
        from motoko_core import history_migration as migration
        self.conv["messages"] = [{"role": "user", "content": "unicode café 😀 " + str(i)} for i in range(1200)]
        self.path.write_text(json.dumps(self.conv, ensure_ascii=False))
        for tick in range(5):
            report = history.migration_step(self.path.parent, max_files=1, max_bytes=1024, max_entries=2)
            self.assertLessEqual(report["source_bytes"], 1024)
            self.assertLessEqual(report["entries_examined"], 2)
        # Simulate process restart of the directory iterator. Source offsets and
        # already committed rows remain in the on-disk staging database.
        for iterator in migration._DISCOVERY.values():
            iterator.close()
        migration._DISCOVERY.clear()
        self.migrate_until_done(max_files=1, max_bytes=1024, max_entries=4)
        restored = history.load_history_snapshot(self.path)
        self.assertEqual([r["content"] for r in restored["messages"]], [r["content"] for r in self.conv["messages"]])
        self.assertEqual(history.history_status(self.path)["messages"], 1200)
        self.assertFalse((self.path.parent / ".history-migration.json").exists())
        # A pre-migration live snapshot can save unchanged evidence without a
        # revision conflict or duplicate raw turns.
        self.save()
        self.assertEqual(history.history_status(self.path)["messages"], 1200)

    def experimental_fixture(self):
        directory = self.path.parent / "conversations"
        directory.mkdir()
        self.path = directory / "fixture.json"
        self.path.write_text(json.dumps(self.conv))
        legacy = directory.parent / "conversation-history"
        legacy.mkdir()
        digest = hashlib.sha256(b"old fact").hexdigest()
        message_id = "msg-" + hashlib.sha256(f"fixture\0{0}\0user\0{digest}".encode()).hexdigest()[:24]
        row = {"schema": "conversation-history-v1", "conversation_id": "fixture", "message_id": message_id,
               "ordinal": 0, "window_id": "old-window", "role": "user", "content": "old fact", "content_sha256": digest}
        source = legacy / "fixture.jsonl"
        source.write_text(json.dumps(row) + "\n")
        return source, row

    def test_experimental_import_validates_and_never_guesses_overlap(self):
        source, row = self.experimental_fixture()
        self.conv["messages"][0]["content"] = "old fact"
        self.path.write_text(json.dumps(self.conv))
        with self.assertRaises(history.HistoryError):
            self.save()
        self.migrate_until_done(max_bytes=128, max_files=1)
        rows = history.history_rows(self.path)
        self.assertEqual([r["content"] for r in rows], ["old fact", "old fact"])
        self.assertEqual(rows[0]["message_id"], row["message_id"])
        self.assertNotEqual(rows[0]["message_id"], rows[1]["message_id"])
        self.assertEqual(rows[1]["migration_origin"], "legacy-active-projection")
        restored = history.load_history_snapshot(self.path)
        self.assertIn("not inferred", restored["history_migration"]["active_overlap"])
        self.save(restored)
        self.assertEqual(len(history.history_rows(self.path)), 2)
        self.assertTrue(source.exists())

    def test_malformed_experimental_tail_and_hash_fail_visibly_then_retry(self):
        source, row = self.experimental_fixture()
        good = source.read_text()
        source.write_text(good + '{"truncated":')
        report = history.migration_step(self.path.parent)
        self.assertEqual(report["pending"], 1)
        self.assertFalse(history.history_path(self.path).exists())
        self.assertIn("truncated", source.read_text())
        row["content_sha256"] = "0" * 64
        source.write_text(json.dumps(row) + "\n")
        report = history.migration_step(self.path.parent)
        self.assertEqual(report["pending"], 1)
        self.assertFalse(history.history_path(self.path).exists())
        source.write_text(good)
        self.migrate_until_done()
        self.assertEqual(len(history.history_rows(self.path)), 2)

    def test_deletion_cleans_import_sidecars_and_crash_temporaries(self):
        source, _ = self.experimental_fixture()
        self.migrate_until_done()
        legacy_lock = source.with_suffix(".lock")
        legacy_lock.touch()
        inode = legacy_lock.stat().st_ino
        paths = [self.path.parent / ".fixture.json.crash.tmp",
                 self.path.parent / ".history-imports" / "fixture.history.sqlite",
                 pathlib.Path(str(history.history_path(self.path)) + "-journal")]
        for path in paths:
            path.parent.mkdir(exist_ok=True)
            path.write_text("private synthetic bytes")
        history.delete_history(self.path)
        self.assertFalse(source.exists())
        self.assertTrue(all(not path.exists() for path in paths))
        self.assertEqual(legacy_lock.stat().st_ino, inode)
        self.assertTrue(history._marker(self.path).exists())
        self.assertEqual(history.delete_history(self.path), 0)

    def test_schema_initialization_process_crash_preserves_legacy_source(self):
        code = r"""
import json, pathlib, signal, sqlite3, sys
from motoko_core import episodic_history as h
path = pathlib.Path(sys.argv[1]); point = sys.argv[2]
conv = json.loads(path.read_text())
real_connect = sqlite3.connect
class Connection:
    def __init__(self, db): self.db = db
    def __getattr__(self, key): return getattr(self.db, key)
    def executescript(self, sql):
        if 'CREATE TABLE state' in sql:
            if point == 'schema-transaction':
                for statement in sql.split(';'):
                    if statement.strip(): self.db.execute(statement)
                    if 'CREATE TABLE versions' in statement: break
            elif point == 'schema-committed':
                self.db.executescript(sql)
            print('ready', flush=True); signal.pause()
        return self.db.executescript(sql)
h.sqlite3.connect = lambda *a, **k: Connection(real_connect(*a, **k))
h.save_history_snapshot(conv, path, updated='child')
"""
        for point in ("schema-empty", "schema-transaction", "schema-committed"):
            with self.subTest(point=point):
                self.path = pathlib.Path(self.temp.name) / (point + ".json")
                self.conv = {"id": point, "messages": [{"role": "user", "content": "legacy survives"}]}
                self.path.write_text(json.dumps(self.conv))
                child = self._child(code, point)
                self.addCleanup(lambda p=child: p.kill() if p.poll() is None else None)
                self.assertEqual(child.stdout.readline().strip(), "ready")
                child.kill(); child.communicate(timeout=10)
                self.assertEqual(history.load_history_snapshot(self.path), self.conv)
                self.save()
                self.assertEqual(len(history.history_rows(self.path)), 1)

    def test_old_sqlite_version_migration_withholds_ambiguous_versions(self):
        self.save()
        self.conv["messages"][0]["content"] = "edited"
        self.save()
        self.conv["messages"].append({"role": "user", "content": "single version"})
        self.save()
        with sqlite3.connect(history.history_path(self.path)) as db:
            for table in ("current_versions", "last_request", "version_upgrade"):
                db.execute("DROP TABLE " + table)
            db.execute("PRAGMA user_version=1")
        self.assertEqual(history.current_history_rows(self.path), [])
        history.migration_step(self.path.parent, max_files=1, max_bytes=512)
        history.migration_step(self.path.parent, max_files=1, max_bytes=512)
        current = history.current_history_rows(self.path)
        self.assertEqual([r["content"] for r in current], ["single version"])
        self.assertEqual(len(history.history_rows(self.path)), 3)
        self.save()
        self.assertEqual([r["content"] for r in history.current_history_rows(self.path)], ["edited", "single version"])

    def test_migration_discovery_fairness_cancellation_and_changed_source(self):
        from motoko_core import history_migration as migration
        self.path.write_text(json.dumps(self.conv))
        for index in range(8):
            path = self.path.parent / f"other-{index}.json"
            path.write_text(json.dumps({"id": path.stem, "messages": [{"role": "user", "content": "other"}]}))
        cancelled = threading.Event(); cancelled.set()
        result = history.migration_step(self.path.parent, cancel_event=cancelled, max_entries=2)
        self.assertEqual(result["source_bytes"], 0)
        self.assertLessEqual(result["entries_examined"], 2)
        for _ in range(80):
            result = history.migration_step(self.path.parent, max_files=1, max_bytes=32, max_entries=2,
                                            active_conversation_id="fixture")
            self.assertLessEqual(result["entries_examined"], 2)
        self.assertFalse(history.history_path(self.path).exists())
        self.assertEqual(len(list(self.path.parent.glob("*.history.sqlite"))), 8)
        history.migration_step(self.path.parent, max_files=1, max_bytes=16)
        self.conv["messages"][0]["content"] = "changed while paused"
        self.path.write_text(json.dumps(self.conv))
        self.migrate_until_done(max_files=1, max_bytes=32)
        self.assertEqual(history.current_history_rows(self.path)[0]["content"], "changed while paused")


    def test_conflicting_draft_is_durable_recoverable_and_deleted(self):
        self.save()
        old = copy.deepcopy(self.conv)
        self.conv["messages"].append({"role": "user", "content": "committed first"})
        self.save()
        old["messages"].append({"role": "assistant", "content": "competing draft"})
        for _ in range(2):
            with self.assertRaisesRegex(history.StaleConversation, "preserved draft"):
                self.save(old)
        drafts = history.conflict_drafts(self.path)
        self.assertEqual(len(drafts), 1)
        draft_path = history._conflicts(self.path) / (drafts[0]["draft"] + ".json")
        self.assertEqual(draft_path.stat().st_mode & 0o777, 0o600)
        child = self._child(r"""
import pathlib, sys
from motoko_core import episodic_history as h
path=pathlib.Path(sys.argv[1]); draft=h.conflict_drafts(path)[0]['draft']
recovered=h.fork_conflict_draft(path,draft,updated='recovered')
print(recovered['id'],flush=True)
""")
        output, error = child.communicate(timeout=10)
        self.assertEqual(child.returncode, 0, error)
        recovered = history.load_history_snapshot(self.path.with_name(output.strip() + ".json"))
        self.assertEqual(recovered["messages"][-1]["content"], "competing draft")
        self.assertNotEqual(recovered["messages"][0]["message_id"], self.conv["messages"][0]["message_id"])
        self.assertEqual(history.load_history_snapshot(self.path)["messages"][-1]["content"], "committed first")
        with self.assertRaises(ValueError):
            history.fork_conflict_draft(self.path, "../escape", updated="bad")
        history.delete_history(self.path)
        self.assertFalse(draft_path.exists())
        self.assertEqual(history.conflict_drafts(self.path), [])
        with self.assertRaises(history.HistoryError):
            history.fork_conflict_draft(self.path, drafts[0]["draft"], updated="bad")


    def test_foreground_and_background_threads_share_snapshot_without_lost_turns(self):
        self.save()
        entered, release = threading.Event(), threading.Event()
        failures = []
        project = history._project
        calls = []
        def blocked_projection(path, snapshot):
            calls.append(True)
            if len(calls) == 1:
                entered.set()
                if not release.wait(10):
                    raise AssertionError("foreground did not release synthetic fsync")
            project(path, snapshot)
        def save():
            try:
                self.save()
            except BaseException as exc:
                failures.append(exc)
        with patch.object(history, "_project", side_effect=blocked_projection):
            background = threading.Thread(target=save)
            background.start()
            self.assertTrue(entered.wait(5))
            self.conv["messages"][0]["content"] = "live stream completed"
            self.conv["messages"].append({"role": "user", "content": "foreground input"})
            self.conv.setdefault("queued_prompts", []).append({"content": "queued foreground"})
            foreground = threading.Thread(target=save)
            foreground.start()
            release.set()
            background.join(10); foreground.join(10)
        self.assertFalse(background.is_alive() or foreground.is_alive())
        self.assertEqual(failures, [])
        restored = history.load_history_snapshot(self.path)
        self.assertEqual([r["content"] for r in restored["messages"]], ["live stream completed", "foreground input"])
        self.assertEqual(restored["queued_prompts"][0]["content"], "queued foreground")

    def test_experimental_window_lineage_is_validated_and_preserved(self):
        source, _ = self.experimental_fixture()
        windows = source.with_name("fixture.windows.jsonl")
        window = {"schema": "conversation-window-v1", "conversation_id": "fixture", "window_id": "old-window",
                  "window_number": 0, "previous_window_id": "", "first_window_id": "old-window",
                  "archived_message_count": 1, "first_ordinal": 0, "last_ordinal": 0,
                  "retained_message_count": 0, "summary_sha256": "", "reason": "compaction"}
        windows.write_text(json.dumps(dict(window, last_ordinal=8)) + "\n")
        history.migration_step(self.path.parent)
        self.assertFalse(history.history_path(self.path).exists())
        windows.write_text(json.dumps(window) + "\n")
        self.migrate_until_done(max_bytes=128)
        with history.history_read_connection(self.path) as db:
            record = db.execute("SELECT record FROM windows WHERE window_id='old-window'").fetchone()
        self.assertEqual(json.loads(record[0]), window)

    def test_invalid_and_duplicate_message_identities_fail_before_projection(self):
        self.save()
        original = self.path.read_bytes()
        self.conv["messages"].append(dict(self.conv["messages"][0]))
        with self.assertRaisesRegex(history.HistoryError, "duplicate message identity"):
            self.save()
        self.assertEqual(self.path.read_bytes(), original)
        self.conv["messages"].pop()
        self.conv["messages"][0]["content"] = {"invalid": "object"}
        with self.assertRaises(history.HistoryError):
            self.save()
        self.assertEqual(self.path.read_bytes(), original)


    def test_version_page_work_is_bounded_with_large_history_and_many_edits(self):
        self.save()
        with sqlite3.connect(history.history_path(self.path)) as db:
            db.executemany("INSERT INTO messages VALUES (?,?,?,?)", (
                (f"indexed-{i}", i, "fixture-window", "user") for i in range(1, 4001)))
            db.executemany("INSERT INTO versions VALUES (?,?,?)", (
                (f"indexed-{i}", f"{version:064x}", json.dumps({"ordinal": i, "content_sha256": f"{version:064x}"}))
                for i in range(1, 4001) for version in range(4)))
            db.executemany("INSERT INTO versions VALUES (?,?,?)", (
                ("indexed-2000", f"{version:064x}", json.dumps({"ordinal": 2000, "content_sha256": f"{version:064x}"}))
                for version in range(4, 8000)))
        operations = []
        original = history._database
        @contextlib.contextmanager
        def observed(path, **kwargs):
            with original(path, **kwargs) as db:
                db.set_progress_handler(lambda: operations.append(True) or 0, 100)
                yield db
        with patch.object(history, "_database", observed):
            page = history.history_rows(self.path, after_ordinal=2000,
                                        after_content_sha256=f"{7900:064x}", limit=100)
        self.assertEqual(len(page), 100)
        self.assertEqual(page[-1]["ordinal"], 2001)
        self.assertLess(len(operations), 100, "pagination scanned/sorted lifetime versions")


    def test_valid_multimegabyte_message_migrates_in_bounded_resumable_chunks(self):
        from motoko_core import history_migration as migration
        from motoko_core import history_large_records as large
        content = ("café 😀 backslash \\ quote \" newline\n\t" * 40000)
        self.assertGreater(len(content.encode("utf-8")), 1024 * 1024)
        self.conv["messages"] = [{"role": "user", "content": content}, {"role": "assistant", "content": "after giant turn"}]
        self.path.write_text(json.dumps(self.conv, ensure_ascii=True))
        source_bytes = self.path.read_bytes()
        restarted = False
        for tick in range(500):
            report = history.migration_step(self.path.parent, max_files=1, max_bytes=32768)
            self.assertLessEqual(report["source_bytes"], 32768)
            if any(row["reason"] == "hashing oversized message" for row in report.get("pending_reasons", [])) and not restarted:
                # Drop the process-local digest. Durable decoded chunks remain;
                # hashing resumes from them in bounded ticks after restart.
                large._HASHERS.clear()
                for iterator in migration._DISCOVERY.values(): iterator.close()
                migration._DISCOVERY.clear()
                restarted = True
            if history.history_path(self.path).exists():
                break
        self.assertTrue(history.history_path(self.path).exists(), report)
        self.assertTrue(restarted)
        self.assertEqual(self.path.read_bytes(), source_bytes)
        with history.history_read_connection(self.path) as db:
            row = json.loads(db.execute("SELECT record FROM versions ORDER BY message_id LIMIT 1").fetchone()[0])
            chunk_count = db.execute("SELECT count(*) FROM content_chunks").fetchone()[0]
        self.assertGreater(chunk_count, 10)
        restored = history.load_history_snapshot(self.path)
        self.assertEqual(restored["messages"][0]["content"], content)
        self.assertEqual(restored["messages"][1]["content"], "after giant turn")
        rows = history.history_rows(self.path)
        self.assertEqual(rows[0]["content_sha256"], hashlib.sha256(content.encode()).hexdigest())
        self.assertEqual(rows[0]["content"], content)
        self.assertEqual(history.current_history_rows(self.path)[0]["content"], content)
        self.save(restored)
        self.assertEqual(history.history_status(self.path)["messages"], 2)


    def test_large_experimental_jsonl_validates_hash_and_preserves_raw_content(self):
        source, row = self.experimental_fixture()
        content = " large raw café 😀 \n" * 65000
        row["content"] = content
        row["content_sha256"] = hashlib.sha256(content.encode()).hexdigest()
        row["message_id"] = "msg-" + hashlib.sha256(
            f"fixture\0{0}\0user\0{row['content_sha256']}".encode()).hexdigest()[:24]
        source.write_text(json.dumps(row, ensure_ascii=True) + "\n")
        for _ in range(500):
            result = history.migration_step(self.path.parent, max_bytes=32768, max_files=1)
            self.assertLessEqual(result["source_bytes"], 32768)
            if history.history_path(self.path).exists():
                break
        self.assertTrue(history.history_path(self.path).exists(), result)
        rows = history.history_rows(self.path)
        self.assertEqual(rows[0]["content"], content)
        self.assertEqual(rows[0]["content_sha256"], row["content_sha256"])
        self.assertEqual(rows[0]["message_id"], row["message_id"])
        self.assertEqual(rows[1]["content"], "same")


    def _child(self, code, *args):
        env = dict(os.environ, PYTHONPATH=str(pathlib.Path(__file__).resolve().parents[1]))
        return subprocess.Popen([sys.executable, "-c", code, str(self.path), *args],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    def test_failed_large_import_commit_discards_only_its_hash_cursor(self):
        from motoko_core import history_large_records as large
        content = "0123456789abcdef" * 80000
        self.conv["messages"] = [{"role": "user", "content": content}]
        self.path.write_text(json.dumps(self.conv))
        connect = sqlite3.connect
        failed = []
        unrelated = (str(self.path.parent / "other.json") + "[]", "other")
        large._HASHERS[unrelated] = (hashlib.sha256(), 0, 0)
        self.addCleanup(lambda: large._HASHERS.pop(unrelated, None))
        class Connection:
            def __init__(self, db): self.db = db
            def __getattr__(self, key): return getattr(self.db, key)
            def __enter__(self): self.db.__enter__(); return self
            def __exit__(self, *args): return self.db.__exit__(*args)
            def execute(self, sql, *args):
                if sql == "COMMIT" and len(large._HASHERS) > 1 and not failed:
                    failed.append(True)
                    raise sqlite3.OperationalError("synthetic commit failure")
                return self.db.execute(sql, *args)
        with patch.object(sqlite3, "connect", side_effect=lambda *a, **k: Connection(connect(*a, **k))):
            report = history.migration_step(self.path.parent, max_bytes=1800000, max_files=1)
        self.assertTrue(failed)
        self.assertEqual(report["pending"], 1)
        self.assertIn(unrelated, large._HASHERS)
        self.assertFalse(any(key[0].startswith(str(self.path.parent / ".history-imports" / self.path.name))
                             for key in large._HASHERS))
        # Different tick budgets produce different chunk boundaries. A cursor
        # over the rolled-back chunk layout must never be reused.
        self.migrate_until_done(max_bytes=32768, max_files=1)
        restored = history.load_history_snapshot(self.path)
        self.assertEqual(restored["messages"][0]["content"], content)
        self.assertEqual(history.history_rows(self.path)[0]["content_sha256"], hashlib.sha256(content.encode()).hexdigest())

    def test_numeric_scalar_tokens_can_cross_migration_read_boundaries(self):
        self.path.write_text('{"id":"fixture","scale":1e+20,"small":-1.5e-12,"messages":[]}')
        self.migrate_until_done(max_bytes=1, max_files=1)
        restored = history.load_history_snapshot(self.path)
        self.assertEqual(restored["scale"], 1e20)
        self.assertEqual(restored["small"], -1.5e-12)
        # Put the exponent prefix at the end of a read while the large-message
        # parser is decoding an additional scalar member after its content.
        self.path = self.path.parent / "large-numeric.json"
        prefix = '{"id":"large-numeric","messages":[{"role":"user","content":"'
        middle = '","confidence":'
        content = "x" * (3 * 32768 - 2 - len(prefix) - len(middle))
        self.path.write_text(prefix + content + middle + '1e+20}]}')
        self.migrate_until_done(max_bytes=32768, max_files=1)
        restored = history.load_history_snapshot(self.path)
        self.assertEqual(restored["messages"][0]["confidence"], 1e20)
        self.assertEqual(restored["messages"][0]["content"], content)

    def test_truncated_large_json_and_jsonl_tails_fail_within_bounded_time(self):
        for kind in ("json", "jsonl"):
            with self.subTest(kind=kind):
                directory = self.path.parent / kind / "conversations"
                directory.mkdir(parents=True)
                self.path = directory / "fixture.json"
                if kind == "json":
                    source = self.path
                    source.write_text('{"id":"fixture","messages":[{"role":"user","content":"' + "x" * 70000)
                else:
                    self.path.write_text('{"id":"fixture","messages":[]}')
                    legacy = directory.parent / "conversation-history"
                    legacy.mkdir()
                    source = legacy / "fixture.jsonl"
                    source.write_text('{"schema":"conversation-history-v1","conversation_id":"fixture",'
                                      '"role":"user","content":"' + "x" * 70000)
                original = source.read_bytes()
                child = self._child(r'''
import json,pathlib,sys
from motoko_core import episodic_history as h
print(json.dumps(h.migration_step(pathlib.Path(sys.argv[1]).parent)), flush=True)
''')
                self.addCleanup(lambda p=child: p.kill() if p.poll() is None else None)
                output, error = child.communicate(timeout=5)
                self.assertEqual(child.returncode, 0, error)
                report = json.loads(output)
                self.assertEqual(report["pending"], 1)
                self.assertTrue(any("truncated" in row["reason"] for row in report["pending_reasons"]))
                self.assertEqual(source.read_bytes(), original)
                self.assertFalse(history.history_path(self.path).exists())

    def test_real_process_kills_at_transaction_projection_rollover_and_delete(self):
        code = r"""
import json, os, pathlib, signal, sqlite3, sys
from motoko_core import episodic_history as h
path = pathlib.Path(sys.argv[1]); point = sys.argv[2]
def pause():
    print('ready', flush=True)
    signal.pause()
conv = h.load_history_snapshot(path)
real_connect = sqlite3.connect
class Connection:
    def __init__(self, db): self.db = db
    def __getattr__(self, key): return getattr(self.db, key)
    def execute(self, sql, *args):
        result = self.db.execute(sql, *args)
        if ((point == 'transaction' and sql.startswith('INSERT OR IGNORE INTO versions'))
            or (point == 'commit' and sql == 'COMMIT')
            or (point == 'rollover' and sql.startswith('INSERT INTO windows'))): pause()
        return result
h.sqlite3.connect = lambda *a, **k: Connection(real_connect(*a, **k))
if point == 'delete':
    h._sync_directory = lambda p: pause()
    h.delete_history(path)
else:
    conv['messages'].append({'role':'assistant','content':'child evidence'})
    if point == 'projection': h._project = lambda p, s: pause()
    if point in ('projection-temp', 'projection-renamed'):
        replace = pathlib.Path.replace
        def interrupted_replace(self, target):
            if point == 'projection-temp': pause()
            result = replace(self,target)
            if point == 'projection-renamed': pause()
            return result
        pathlib.Path.replace = interrupted_replace
    rollover = {'retained_message_count': 1, 'summary':'child summary'} if point == 'rollover' else None
    h.save_history_snapshot(conv, path, updated='child', rollover=rollover)
"""
        for point in ("transaction", "commit", "projection", "projection-temp", "projection-renamed", "rollover", "delete"):
            with self.subTest(point=point):
                self.path = pathlib.Path(self.temp.name) / (point + ".json")
                self.conv = {"id": point, "messages": [{"role": "user", "content": "original"}]}
                self.save()
                child = self._child(code, point)
                self.addCleanup(lambda p=child: p.kill() if p.poll() is None else None)
                self.assertEqual(child.stdout.readline().strip(), "ready", child.stderr.read() if child.poll() is not None else "")
                child.kill()
                child.communicate(timeout=10)
                restored = history.load_history_snapshot(self.path)
                if point == "delete":
                    self.assertIsNone(restored)
                    history.delete_history(self.path)
                    self.assertFalse(history.history_path(self.path).exists())
                else:
                    expected = 2 if point in {"commit", "projection", "projection-temp", "projection-renamed"} else 1
                    self.assertEqual(len(restored["messages"]), expected)
                    self.assertEqual(len(history.history_rows(self.path)), expected)

    def test_independent_process_writers_never_lose_a_committed_snapshot(self):
        self.save()
        code = r"""
import pathlib, sys
from motoko_core import episodic_history as h
path = pathlib.Path(sys.argv[1]); conv = h.load_history_snapshot(path)
print('ready', flush=True)
sys.stdin.readline()
conv['messages'].append({'role':'user','content':sys.argv[2]})
try:
    h.save_history_snapshot(conv, path, updated='child')
    print('saved', flush=True)
except h.StaleConversation:
    print('stale', flush=True)
"""
        env = dict(os.environ, PYTHONPATH=str(pathlib.Path(__file__).resolve().parents[1]))
        children = [subprocess.Popen([sys.executable, "-c", code, str(self.path), str(i)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, env=env) for i in range(2)]
        for child in children:
            self.addCleanup(lambda p=child: p.kill() if p.poll() is None else None)
            self.assertEqual(child.stdout.readline().strip(), "ready")
        for child in children:
            child.stdin.write("go\n"); child.stdin.flush()
        outputs = [child.communicate(timeout=10)[0].strip() for child in children]
        self.assertEqual(sorted(outputs), ["saved", "stale"])
        self.assertEqual(len(history.history_rows(self.path)), 2)


if __name__ == "__main__":
    unittest.main()
