#!/usr/bin/env python3
"""Exact old-manifest hashes from bounded canonical history reads/backfills."""
import copy
import json
import pathlib
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core import conversation_revisions as revisions
from motoko_core.episodic_history import save_history_snapshot, history_read_connection, delete_history, migration_step
from motoko_core.history_search import RecallBudget, RecallStopped
from motoko_core.memory_sources import revision


class ConversationRevisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.path = self.root / "synthetic.json"
        self.conv = {"id": "synthetic", "title": "Synthetic", "summary": "A fallible hint.",
                     "messages": [{"role": "user", "content": 'Quotes " and newline\n and 雪.'}]}

    def finish(self, **kwargs):
        for _ in range(1000):
            result = revisions.maintain_revision(self.path, RecallBudget(max_seconds=10), **kwargs)
            self.assertNotEqual(result["reason"], "unsupported-source-record", result)
            if result["ready"]:
                return result
        self.fail(str(result))

    def test_small_snapshot_matches_existing_revision_without_mutation(self):
        save_history_snapshot(self.conv, self.path, updated="fixture")
        digest, metadata = revisions.read_revision(self.path, RecallBudget())
        self.assertEqual(digest, revision(self.conv, "conversation"))
        self.assertNotIn("messages", metadata)
        with history_read_connection(self.path) as db:
            self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_revision_state'").fetchone())

    def test_large_inline_archive_backfills_and_resumes_exact_digest(self):
        self.conv["messages"] = [{"role": "user", "content": f"Synthetic line {i}: " + "雪 abc\n" * 60} for i in range(500)]
        save_history_snapshot(self.conv, self.path, updated="fixture")
        with self.assertRaisesRegex(RecallStopped, "conversation-revision-pending"):
            revisions.read_revision(self.path, RecallBudget())
        first = revisions.maintain_revision(self.path, RecallBudget(), max_bytes=4096, max_rows=7)
        self.assertFalse(first["ready"])
        self.assertLessEqual(first["bytes"], 4096)
        revisions._HASHERS.clear()
        self.finish(max_bytes=16384, max_rows=13)
        self.assertEqual(revisions.read_revision(self.path, RecallBudget())[0], revision(self.conv, "conversation"))

    def test_correction_revokes_cache_and_cancelled_page_does_not_publish(self):
        save_history_snapshot(self.conv, self.path, updated="fixture")
        self.finish(max_bytes=31, max_rows=1)
        original = revisions.read_revision(self.path, RecallBudget())[0]
        self.conv["messages"][0]["content"] = "Corrected source."
        save_history_snapshot(self.conv, self.path, updated="corrected")
        event = threading.Event()
        event.set()
        with self.assertRaises(RecallStopped):
            revisions.maintain_revision(self.path, RecallBudget(cancel_event=event))
        self.assertNotEqual(revisions.read_revision(self.path, RecallBudget())[0], original)
        self.finish(max_bytes=31, max_rows=1)
        self.assertEqual(revisions.read_revision(self.path, RecallBudget())[0], revision(self.conv, "conversation"))

    def test_legacy_external_messages_and_oversized_chunked_content_match_old_hash(self):
        self.conv["messages"] = [{"role": "user", "content": ('Escaped " snow 雪\n' * 80000)},
                                 {"role": "assistant", "content": "Fallible response."}]
        self.path.write_text(json.dumps(self.conv, ensure_ascii=False))
        for _ in range(1000):
            migration_step(self.root, max_bytes=32768)
            with history_read_connection(self.path) as db:
                if db is not None:
                    break
        else:
            self.fail("legacy migration did not finish")
        self.finish(max_bytes=32768, max_rows=8)
        self.assertEqual(revisions.read_revision(self.path, RecallBudget())[0], revision(self.conv, "conversation"))
        delete_history(self.path)
        with self.assertRaisesRegex(RecallStopped, "conversation-revision-pending"):
            revisions.read_revision(self.path, RecallBudget())

    def test_metadata_save_finishes_established_proof_without_backfill_starvation(self):
        self.conv["messages"] = [{"role": "user", "content": "synthetic " * 800} for _ in range(40)]
        save_history_snapshot(self.conv, self.path, updated="fixture")
        result = revisions.maintain_revision(self.path, RecallBudget(), max_bytes=1024)
        self.assertFalse(result["ready"])
        expected = revision(self.conv, "conversation")
        self.conv["queued_prompts"] = ["another synthetic question"]
        save_history_snapshot(self.conv, self.path, updated="metadata")
        self.assertEqual(revisions.read_revision(self.path, RecallBudget())[0], expected)
        self.conv["messages"][-1]["content"] = "Correction."
        save_history_snapshot(self.conv, self.path, updated="correction")
        self.assertNotEqual(revisions.read_revision(self.path, RecallBudget())[0], expected)

    def test_visible_rebuild_can_publish_already_loaded_oversized_source_proof(self):
        self.conv["messages"][0]["content"] = "x" * 400000
        save_history_snapshot(self.conv, self.path, updated="fixture")
        self.assertTrue(revisions.remember_loaded_revision(self.path, self.conv))
        self.assertEqual(revisions.read_revision(self.path, RecallBudget())[0], revision(self.conv, "conversation"))
        stale = copy.deepcopy(self.conv)
        self.conv["messages"][0]["content"] = "corrected"
        save_history_snapshot(self.conv, self.path, updated="correction")
        self.assertFalse(revisions.remember_loaded_revision(self.path, stale))
        self.assertEqual(revisions.read_revision(self.path, RecallBudget())[0], revision(self.conv, "conversation"))

    def test_giant_modern_inline_message_streams_without_manual_rebuild(self):
        self.conv["messages"] = [{"role": "user", "content": ('Snow 雪 emoji 🌨 quotes " tab\t\n' * 40000)}]
        save_history_snapshot(self.conv, self.path, updated="fixture")
        first = revisions.maintain_revision(self.path, RecallBudget(), max_bytes=4096, max_rows=2)
        self.assertFalse(first["ready"])
        revisions._HASHERS.clear()
        self.finish(max_bytes=32768, max_rows=32)
        self.assertEqual(revisions.read_revision(self.path, RecallBudget())[0], revision(self.conv, "conversation"))


if __name__ == "__main__":
    unittest.main()
