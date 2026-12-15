"""First-write durability across newly created state directory ancestors."""

import copy
import json
import os
import pathlib
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core import episodic_history as history
from motoko_core import state


class DirectoryDurabilityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name).resolve() / "fresh" / "nested" / "state"

    def sync_trace(self, directory, events, fail_at=None):
        directories = [directory.resolve(), *directory.resolve().parents]
        identities = {(path.stat().st_dev, path.stat().st_ino): path for path in directories}
        original_sync = os.fsync

        def record(fd):
            info = os.fstat(fd)
            if stat.S_ISDIR(info.st_mode):
                path = identities[(info.st_dev, info.st_ino)]
                events.append(("directory", path))
                if path == fail_at:
                    raise OSError("synthetic ancestor sync failure")
            else:
                events.append(("file", None))
            original_sync(fd)

        return record, directories

    def test_first_goal_and_memory_job_write_sync_new_ancestors_after_file(self):
        for child in ("goal-runs", "memory-source-jobs"):
            with self.subTest(child=child):
                directory = self.root / child
                # The path accessor created these directories earlier; the
                # durable writer cannot rely on observing its own mkdir.
                state.ensure_private_dir(directory)
                target = directory / "first.json"
                events = []
                recorder, directories = self.sync_trace(directory, events)
                with patch.object(state.os, "fsync", side_effect=recorder):
                    state.durable_atomic_write(target, '{"reserved": 1}\n')
                self.assertEqual(events, [("file", None)] + [("directory", path) for path in directories])
                self.assertEqual(json.loads(target.read_text()), {"reserved": 1})

    def test_ancestor_sync_failure_is_not_reported_as_a_successful_reservation(self):
        directory = state.ensure_private_dir(self.root / "goal-runs")
        target = directory / "first.json"
        events = []
        recorder, directories = self.sync_trace(directory, events, fail_at=self.root.parent)
        with patch.object(state.os, "fsync", side_effect=recorder):
            with self.assertRaisesRegex(OSError, "ancestor sync failure"):
                state.durable_atomic_write(target, '{"reserved": 1}\n')
        # Rename may already be visible, but callers must not start work from
        # that visibility after an ancestor sync has failed.
        failed_index = directories.index(self.root.parent)
        self.assertEqual(events, [("file", None)] + [("directory", path) for path in directories[:failed_index + 1]])
        self.assertFalse(list(directory.glob("*.tmp")))
        state.durable_atomic_write(target, '{"reserved": 1}\n')
        self.assertEqual(json.loads(target.read_text()), {"reserved": 1})

    def test_first_archive_transaction_anchors_ancestors_before_projection(self):
        directory = state.ensure_private_dir(self.root / "conversations")
        path = directory / "first.json"
        conversation = {"id": "first", "messages": [{"role": "user", "content": "raw evidence"}]}
        untouched = copy.deepcopy(conversation)
        events = []
        recorder, directories = self.sync_trace(directory, events)
        original_connect = history.sqlite3.connect

        def connect(*args, **kwargs):
            db = original_connect(*args, **kwargs)
            db.set_trace_callback(lambda sql: events.append(("commit", None)) if sql.strip().rstrip(";").upper() == "COMMIT" else None)
            return db

        def interrupted_projection(*args):
            events.append(("projection", None))
            raise OSError("synthetic crash after raw transaction")

        with patch.object(state.os, "fsync", side_effect=recorder), patch.object(history.sqlite3, "connect", side_effect=connect), patch.object(history, "_project", side_effect=interrupted_projection):
            with self.assertRaisesRegex(OSError, "after raw transaction"):
                history.save_history_snapshot(conversation, path, updated="synthetic")
        last_commit = max(index for index, row in enumerate(events) if row[0] == "commit")
        self.assertEqual(events[last_commit + 1:], [("directory", directory) for directory in directories] + [("projection", None)])
        self.assertFalse(path.exists())
        self.assertEqual(conversation, untouched)
        recovered = history.load_history_snapshot(path)
        self.assertEqual(recovered["messages"][0]["content"], "raw evidence")
        self.assertEqual(len(history.history_rows(path)), 1)

    def test_first_archive_parent_sync_failure_precedes_snapshot_publication(self):
        directory = state.ensure_private_dir(self.root / "conversations")
        path = directory / "first.json"
        conversation = {"id": "first", "messages": [{"role": "user", "content": "raw evidence"}]}
        untouched = copy.deepcopy(conversation)
        recorder, _ = self.sync_trace(directory, [], fail_at=self.root.parent)
        with patch.object(state.os, "fsync", side_effect=recorder), patch.object(history, "_project") as project:
            with self.assertRaisesRegex(OSError, "ancestor sync failure"):
                history.save_history_snapshot(conversation, path, updated="synthetic")
            project.assert_not_called()
        self.assertEqual(conversation, untouched)
        self.assertFalse(path.exists())
        history.save_history_snapshot(conversation, path, updated="retry")
        self.assertEqual(len(history.history_rows(path)), 1)

    def test_migration_anchors_destination_before_removing_staged_checkpoint(self):
        directory = state.ensure_private_dir(self.root / "conversations")
        path = directory / "legacy.json"
        path.write_text(json.dumps({"id": "legacy", "messages": [
            {"role": "user", "content": "Completed legacy evidence."},
        ]}))
        destination = history.history_path(path)
        stage_directory = directory / ".history-imports"
        events = []
        original_replace = pathlib.Path.replace
        original_sync = history._sync_directory

        def replace(source, target):
            result = original_replace(source, target)
            if pathlib.Path(target) == destination:
                events.append(("promoted", destination))
            return result

        def sync(sync_directory):
            if events:
                events.append(("sync", pathlib.Path(sync_directory)))
                if pathlib.Path(sync_directory) == stage_directory:
                    raise OSError("synthetic interruption after destination sync")
            return original_sync(sync_directory)

        with patch.object(pathlib.Path, "replace", replace), patch.object(history, "_sync_directory", sync):
            report = history.migration_step(directory, max_files=1, max_bytes=4096)
        self.assertEqual(events, [("promoted", destination), ("sync", directory), ("sync", stage_directory)])
        self.assertTrue(destination.exists())
        self.assertIn("synthetic interruption", report["pending_reasons"][0]["reason"])
        # A retry discovers the already promoted archive, preserving its
        # completed checkpoint instead of reimporting or duplicating raw turns.
        history.migration_step(directory, max_files=1, max_bytes=4096)
        self.assertEqual(history.load_history_snapshot(path)["messages"][0]["content"], "Completed legacy evidence.")
        self.assertEqual(len(history.history_rows(path)), 1)


if __name__ == "__main__":
    unittest.main()
