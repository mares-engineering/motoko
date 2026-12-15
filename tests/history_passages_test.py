#!/usr/bin/env python3
"""Lossless bounded passages from large modern and migrated legacy messages."""
import hashlib
import json
import pathlib
import sqlite3
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core import episodic_history as history, history_passages as passages
from motoko_core.history_search import RecallBudget, RecallStopped
from motoko_core import history_search, history_passage_maintenance


class PassageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = pathlib.Path(self.temp.name) / "fixture.json"
        self.conv = {"id": "fixture", "title": "Synthetic", "messages": []}
        self.addCleanup(passages.discard_hashes, self.path)

    def save(self, text):
        self.conv["messages"] = [{"role": "user", "content": text, "created": "2026-09-18T12:00:00+00:00"}]
        history.save_history_snapshot(self.conv, self.path, updated="synthetic")
        self.message_id = self.conv["messages"][0]["message_id"]
        self.digest = hashlib.sha256(text.encode()).hexdigest()

    def step(self, *, max_bytes=8192, budget=None):
        budget = budget or RecallBudget(max_seconds=5)
        try:
            with history.history_derived_connection(self.path) as db, db, budget.sql(db):
                db.execute("BEGIN IMMEDIATE")
                result = passages.maintain_message(db, self.path, self.message_id, budget, max_bytes=max_bytes)
                self.assertLessEqual(result["bytes"], max_bytes)
                return result
        except BaseException:
            passages.discard_hashes(self.path)
            raise

    def finish(self, *, max_bytes=32768):
        for _ in range(1200):
            result = self.step(max_bytes=max_bytes)
            if result["ready"]:
                return result
            self.assertNotEqual(result["reason"], "invalid-source")
        self.fail(str(result))

    def read(self, *, start=0, end=None, budget=None):
        budget = budget or RecallBudget()
        with history.history_read_connection(self.path) as db, budget.sql(db):
            return passages.read(db, self.message_id, self.digest, budget, start=start, end=end)

    def test_oversized_unicode_inline_source_resumes_with_exact_offsets(self):
        text = ('Snow 雪 and 🌨 quotes " backslash \\ tabs\t\n' * 9000)
        self.save(text)
        self.assertFalse(self.step(max_bytes=8192)["ready"])
        with self.assertRaisesRegex(RecallStopped, "history-passages-pending"):
            self.read()
        passages.discard_hashes(self.path)
        result = self.finish(max_bytes=8192)
        self.assertEqual(result["characters"], len(text))
        for start in (0, 2037, 4097, len(text) - 3):
            row = self.read(start=start)
            self.assertEqual(row["content"], text[start:start + 8192])
            self.assertEqual(row["start"], start)
            self.assertEqual(row["content_length"], len(text))

    def test_completed_reads_never_materialize_raw_version_blob(self):
        text = "Synthetic record " * 20000
        self.save(text)
        self.finish()
        budget = RecallBudget(max_source_bytes=20000)
        with history.history_read_connection(self.path) as db, budget.sql(db):
            db.set_authorizer(lambda action, table, column, *_args:
                sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == "versions" and column == "record"
                else sqlite3.SQLITE_OK)
            row = passages.read(db, self.message_id, self.digest, budget, start=199997, end=203000)
        self.assertEqual(row["content"], text[199997:203000])
        self.assertLess(budget.source_bytes, 20000)

    def test_larger_receipt_joins_existing_parts_without_reindexing(self):
        text = "Synthetic 雪 evidence. " * 10000
        self.save(text)
        self.finish()
        search = history_search.HistorySearch({"fixture": self.path}, authorized=lambda: {"fixture"})
        budget = RecallBudget(max_span_chars=65536, max_result_tokens=50000)
        source = search.read("fixture", self.message_id, start=2037, end=65000, budget=budget)
        self.assertEqual(source["content"], text[2037:65000])
        self.assertEqual(search.verify_sources([source])[0]["content"], source["content"])
        with self.assertRaises(ValueError):
            search.read("fixture", self.message_id, start=0, end=65537, budget=budget)

    def test_migrated_chunked_source_uses_the_same_passage_contract(self):
        text = ('Legacy 雪 🌨 with "escaped" text.\n' * 40000)
        self.conv["messages"] = [{"role": "user", "content": text}]
        self.path.write_text(json.dumps(self.conv))
        for _ in range(300):
            history.migration_step(self.path.parent, max_files=1, max_bytes=65536)
            if history.history_path(self.path).exists():
                break
        self.assertTrue(history.history_path(self.path).exists())
        with history.history_read_connection(self.path) as db:
            self.message_id, self.digest = db.execute("SELECT message_id,content_sha256 FROM current_versions").fetchone()
        self.finish()
        self.assertEqual(self.read(start=9083, end=15001)["content"], text[9083:15001])

    def test_correction_and_damaged_derived_part_revoke_reads(self):
        self.save("Original synthetic source. " * 4000)
        self.finish()
        with history.history_derived_connection(self.path) as db, db:
            db.execute("UPDATE history_passage_parts SET text=replace(text,'Original','Modified') WHERE part=0")
        with self.assertRaisesRegex(RecallStopped, "history-passage-unavailable"):
            self.read()
        self.conv["messages"][0]["content"] = "Corrected source."
        history.save_history_snapshot(self.conv, self.path, updated="correction")
        with self.assertRaisesRegex(RecallStopped, "source-or-scope-changed"):
            self.read()

    def test_cancelled_transaction_preserves_earlier_checkpoint(self):
        self.save("Cancellation fixture. " * 5000)
        self.step()
        with history.history_read_connection(self.path) as db:
            previous = db.execute("SELECT progress FROM history_passage_sources").fetchone()[0]
        event = threading.Event()
        event.set()
        with self.assertRaisesRegex(RecallStopped, "cancelled"):
            self.step(budget=RecallBudget(cancel_event=event))
        with history.history_read_connection(self.path) as db:
            self.assertEqual(db.execute("SELECT progress FROM history_passage_sources").fetchone()[0], previous)
        self.finish()
        self.assertTrue(self.read()["content"].startswith("Cancellation"))

    def test_invalid_canonical_digest_and_trailing_json_are_withheld(self):
        for trailing in (False, True):
            with self.subTest(trailing=trailing):
                self.save("A complete synthetic source.")
                with history.history_derived_connection(self.path) as db, db:
                    record = db.execute("SELECT record FROM versions WHERE message_id=?", (self.message_id,)).fetchone()[0]
                    record = record.encode() if isinstance(record, str) else record
                    if trailing:
                        damaged = record + b" corrupt trailing data"
                    else:
                        value = json.loads(record)
                        value["content"] = "Unmatched synthetic content."
                        damaged = json.dumps(value).encode()
                    db.execute("UPDATE versions SET record=? WHERE message_id=?", (damaged, self.message_id))
                result = self.step(max_bytes=32768)
                self.assertEqual(result["reason"], "invalid-source")
                with self.assertRaisesRegex(RecallStopped, "history-passages-pending"):
                    self.read()

    def maintain_search(self):
        for _ in range(1000):
            history_search.maintain_history_search(self.path)
            report = history_passage_maintenance.maintain(self.path,
                RecallBudget(max_seconds=2, max_vm_steps=500000), max_bytes=8192, max_records=8)
            if report["complete"]:
                return report
        self.fail(str(report))

    def test_production_search_recovers_late_passages_and_time_filters(self):
        text = "Earlier synthetic context. " * 6000 + "\nThe lantern agreement names Cassia as keyholder.\n" + "Afterword. " * 800
        self.save(text)
        report = self.maintain_search()
        self.assertEqual(report["ready"], 1)
        status = history_search.status(self.path)
        self.assertEqual((status["indexed"], status["withheld"]), (1, 0))
        service = history_search.HistorySearch({"fixture": self.path}, authorized=lambda: {"fixture"})
        hits = service.search("lantern agreement", current_id="fixture", radius=0,
                              after_time="2026-09-18", before_time="2026-09-19")
        self.assertTrue(hits)
        row = hits[0]["rows"][0]
        self.assertIn("Cassia as keyholder", row["content"])
        self.assertGreater(row["start"], 100000)
        self.assertEqual(row["content"], text[row["start"]:row["end"]])
        service.verify_sources([row])
        self.assertFalse(service.search("lantern agreement", current_id="fixture", radius=0, before_time="2026-09-17"))
        self.assertTrue(service.search("", current_id="fixture", radius=0))

    def test_correction_revert_and_deleted_pointer_update_passage_progress(self):
        text = "Large synthetic context. " * 4000 + "\nAmber protocol names Cassia."
        self.save(text)
        self.maintain_search()
        service = history_search.HistorySearch({"fixture": self.path}, authorized=lambda: {"fixture"})
        old = service.search("amber protocol", current_id="fixture", radius=0)[0]["rows"][0]
        self.conv["messages"][0]["content"] = "Correction: cobalt protocol names Talia."
        history.save_history_snapshot(self.conv, self.path, updated="correction")
        self.assertEqual(history_search.status(self.path)["passages"]["ready"], 0)
        self.assertFalse(service.search("amber protocol", current_id="fixture", radius=0))
        with self.assertRaises(RecallStopped):
            service.verify_sources([old])
        self.maintain_search()
        self.assertEqual(history_search.status(self.path)["indexed"], 1)
        self.conv["messages"][0]["content"] = text
        history.save_history_snapshot(self.conv, self.path, updated="revert")
        self.assertEqual(self.maintain_search()["ready"], 1)
        self.assertTrue(service.search("amber protocol", current_id="fixture", radius=0))
        with history.history_derived_connection(self.path) as db, db:
            db.execute("DELETE FROM current_versions WHERE message_id=?", (self.message_id,))
        self.assertEqual(self.maintain_search()["ready"], 0)
        self.assertFalse(service.search("amber protocol", current_id="fixture", radius=0))

    def test_cross_part_word_and_dense_vocabulary_are_not_dropped(self):
        text = " " * 2045 + "boundaryword " + " ".join(f"token{n}" for n in range(1800))
        self.save(text)
        self.maintain_search()
        service = history_search.HistorySearch({"fixture": self.path}, authorized=lambda: {"fixture"})
        for query in ("boundaryword", "token1700"):
            rows = service.search(query, current_id="fixture", radius=0)
            self.assertTrue(rows)
            self.assertIn(query, rows[0]["rows"][0]["content"])

    def test_dense_unicode_uses_shared_byte_based_result_accounting(self):
        self.save("🌨" * 18000)
        self.maintain_search()
        service = history_search.HistorySearch({"fixture": self.path}, authorized=lambda: {"fixture"})
        with self.assertRaisesRegex(RecallStopped, "result-tokens-exhausted"):
            service.read("fixture", self.message_id, budget=RecallBudget(max_result_tokens=3000))


if __name__ == "__main__":
    unittest.main()
