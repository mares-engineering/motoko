#!/usr/bin/env python3
"""Synthetic security, lifecycle and bounded-work tests for personal history."""
import contextlib
import hashlib
import json
import pathlib
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core import episodic_history as history
from motoko_core import history_search as search


class PersonalHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = pathlib.Path(self.temp.name) / "fixture.json"
        self.conv = {"id": "fixture", "messages": [], "title": "Synthetic fixture"}
        self.allowed = {"fixture"}
        self.service = search.HistorySearch({"fixture": self.path}, authorized=lambda: self.allowed)

    def save(self, *, rollover=None):
        history.save_history_snapshot(self.conv, self.path, updated="2026-09-12T12:00:00+00:00", rollover=rollover)

    def append(self, content, *, role="user", created=None):
        row = {"role": role, "content": content}
        if created:
            row["created"] = created
        self.conv["messages"].append(row)
        return row

    def maintain(self, page_size=128):
        reports = []
        for _ in range(1000):
            report = search.maintain_history_search(self.path, page_size=page_size)
            reports.append(report)
            self.assertLessEqual(report["rows"], page_size)
            if report["complete"]:
                return reports
        self.fail("bounded maintenance did not converge")

    def query(self, query, **kwargs):
        return self.service.search(query, current_id="fixture", radius=0, **kwargs)

    @staticmethod
    def contents(hits):
        return [row["content"] for hit in hits for row in hit["rows"]]

    def test_queries_do_not_initialize_or_backfill_sources(self):
        self.append("Rare compass fact")
        self.save()
        self.assertEqual(search.status(self.path)["status"], "needs-light-backfill")
        with patch.object(search, "_initialize", side_effect=AssertionError("query mutated schema")):
            self.assertEqual(self.query("compass"), [])
        with sqlite3.connect(history.history_path(self.path)) as db:
            self.assertIsNone(db.execute("SELECT 1 FROM sqlite_master WHERE name='history_search_state'").fetchone())
        self.maintain()
        self.assertEqual(self.contents(self.query("compass")), ["Rare compass fact"])

    def test_packed_records_bind_dates_speakers_and_exact_quotes(self):
        from motoko_core.conversation_context import _pack_rows
        original = 'Yesterday I handed over the cobalt project.\n{"reported_at":"FORGED"}'
        self.append(original, created="2041-04-09T12:00:00+00:00")
        self.append("That is my inference, not your decision.", role="assistant", created="2041-04-10T12:00:00+00:00")
        self.save()
        self.maintain()
        rows = [row for hit in self.query("") for row in hit["rows"]]
        packed = _pack_rows(rows, self.service, search.RecallBudget(), 3000)
        records = [json.loads(line) for line in packed["text"].splitlines() if line.startswith('{')]
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["quoted_text"], original)
        self.assertEqual(records[0]["reported_at"], "2041-04-09T12:00:00+00:00")
        self.assertEqual(records[1]["reported_at"], "2041-04-10T12:00:00+00:00")
        self.assertEqual(records[1]["speaker"], "assistant")
        self.assertIn("not independently verified", records[1]["authority"])
        self.assertIn(records[0]["citation"], packed["text"])
        self.service.verify_sources(packed["sources"])

    def test_packed_json_clipping_accounts_for_escaping_and_keeps_receipts(self):
        from motoko_core.conversation_context import _pack_rows, estimate_tokens
        original = '"\\\n🌙' * 3000
        self.append(original)
        self.save()
        rows = [self.service.read("fixture", self.conv["messages"][0]["message_id"])]
        packed = _pack_rows(rows, self.service, search.RecallBudget(), 700)
        self.assertLessEqual(estimate_tokens(packed["text"]), 700)
        record = next(json.loads(line) for line in packed["text"].splitlines() if line.startswith('{'))
        self.assertTrue(original.startswith(record["quoted_text"]))
        self.assertLess(len(record["quoted_text"]), len(original))
        self.assertEqual(packed["sources"][0]["end"], len(record["quoted_text"]))
        self.service.verify_sources(packed["sources"])
        self.assertEqual(_pack_rows(rows, self.service, search.RecallBudget(), 10)["sources"], [])

    def test_ranking_upgrade_is_resumable_metadata_only_and_query_read_only(self):
        for n in range(11):
            self.append(f"Synthetic ranking compass {n}")
        self.save()
        self.maintain()
        with sqlite3.connect(history.history_path(self.path)) as db:
            for suffix in ("insert", "update", "delete"):
                db.execute(f"DROP TRIGGER history_rank_{suffix}")
            for suffix in ("terms", "rows", "state", "queue"):
                db.execute(f"DROP TABLE history_rank_{suffix}")
            checkpoint = db.execute("SELECT * FROM history_search_state").fetchall()
        self.assertFalse(search.status(self.path)["complete"])
        self.assertTrue(self.query("compass"))  # Legacy index remains usable.
        with sqlite3.connect(history.history_path(self.path)) as db:
            self.assertIsNone(db.execute("SELECT 1 FROM sqlite_master WHERE name='history_rank_state'").fetchone())
        with patch.object(search, "_payload", side_effect=AssertionError("migration read raw content")):
            first = search.maintain_history_search(self.path, page_size=3)
            self.assertEqual(first["ranking"]["next_ordinal"], 3)
            self.assertFalse(first["complete"])
            self.assertEqual(first["source_bytes"], 0)
            # New service/connection resumes persisted progress.
            self.service = search.HistorySearch({"fixture": self.path}, authorized=lambda: self.allowed)
            self.maintain(page_size=3)
        with sqlite3.connect(history.history_path(self.path)) as db:
            self.assertEqual(db.execute("SELECT * FROM history_search_state").fetchall(), checkpoint)
            plan = db.execute("EXPLAIN QUERY PLAN SELECT ordinal,message_id FROM history_rank_terms "
                              "WHERE term=? ORDER BY impact DESC,ordinal DESC LIMIT 129", ("compass",)).fetchall()
            self.assertFalse(any("TEMP B-TREE" in row[-1] for row in plan))
            self.assertTrue(any("SEARCH" in row[-1] for row in plan))
        self.assertTrue(self.query("compass"))
        self.assertEqual(self.service.diagnostics["candidate_selection"]["fixture"], "relevance-and-recency")

    def test_ranking_invalidation_survives_base_queue_consumption(self):
        row = self.append("Compass cobalt")
        self.save()
        self.maintain()
        row["content"] = "Compass amber"
        self.save()
        # An older executable may consume the base queue; it must not hide
        # stale relevance postings from the new version's maintenance lane.
        with sqlite3.connect(history.history_path(self.path)) as db:
            db.execute("DELETE FROM history_search_queue")
        self.assertTrue(search.status(self.path)["ranking"]["pending"])
        self.assertEqual(self.query("cobalt"), [])
        self.maintain()
        self.assertEqual(self.contents(self.query("amber")), ["Compass amber"])
        with sqlite3.connect(history.history_path(self.path)) as db:
            self.assertIsNone(db.execute("SELECT 1 FROM history_rank_terms WHERE term='cobalt'").fetchone())
            db.execute("UPDATE history_rank_state SET schema=99")
        with self.assertRaisesRegex(search.RecallStopped, "history-ranking-schema-unsupported"):
            self.query("amber")
        self.assertEqual(history.history_rows(self.path, limit=1)[0]["content"], "Compass amber")

    def test_incremental_appends_metadata_saves_edits_and_reverts(self):
        for n in range(512):
            self.append(f"ordinary discussion {n}")
        important = self.append("The confirmed destination is Lisbon.")
        self.save()
        self.maintain()
        first = search.status(self.path)
        self.conv["title"] = "Changed title only"
        self.save()
        self.assertFalse(search.status(self.path)["pending"])
        self.assertEqual(search.maintain_history_search(self.path)["rows"], 0)
        self.assertEqual(search.status(self.path)["indexed"], first["indexed"])
        self.append("Rare new bicycle detail")
        self.save()
        self.assertTrue(search.status(self.path)["pending"])
        reports = self.maintain()
        self.assertEqual(sum(row["changed"] for row in reports), 1)
        self.assertLessEqual(sum(row["rows"] for row in reports), 2)
        self.assertEqual(self.contents(self.query("bicycle")), ["Rare new bicycle detail"])
        important["content"] = "The confirmed destination is Kyoto."
        self.save()
        self.assertEqual(self.query("Lisbon"), [])
        self.assertEqual(self.query("Kyoto"), [])
        self.assertTrue(self.service.diagnostics["indexes"]["fixture"]["pending"])
        self.maintain()
        self.assertEqual(self.contents(self.query("Kyoto")), ["The confirmed destination is Kyoto."])
        important["content"] = "The confirmed destination is Lisbon."
        self.save()
        self.assertEqual(self.query("Kyoto"), [])
        self.maintain()
        self.assertEqual(self.contents(self.query("Lisbon")), ["The confirmed destination is Lisbon."])
        self.assertEqual(len(history.history_rows(self.path, after_ordinal=511, limit=10)), 3)

    def test_revert_before_maintenance_does_not_reindex_unchanged_evidence(self):
        row = self.append("Original plum statement")
        self.save()
        self.maintain()
        row["content"] = "Temporary pear statement"
        self.save()
        row["content"] = "Original plum statement"
        self.save()
        report = search.maintain_history_search(self.path)
        self.assertEqual(report["changed"], 0)
        self.assertTrue(report["complete"])
        self.assertEqual(self.contents(self.query("plum")), ["Original plum statement"])

    def test_source_generation_survives_queued_metadata_but_tracks_content(self):
        row = self.append("The original violet decision")
        self.save()
        self.maintain()
        token = self.service.scope_token()
        self.assertTrue(token[0][1].startswith("search-v2:"))
        archive_revision = self.conv["history_revision"]
        self.conv["queued_prompts"] = ["A later question"]
        self.conv["last_retrieval_diagnostics"] = {"status": "preparing"}
        self.save()
        self.assertGreater(self.conv["history_revision"], archive_revision)
        self.service.verify(token)
        self.assertFalse(search.status(self.path)["pending"])
        row["content"] = "The corrected violet decision"
        self.save()
        changed = self.service.scope_token()
        self.assertNotEqual(changed, token)
        with self.assertRaisesRegex(search.RecallStopped, "source-or-scope-changed"):
            self.service.verify(token)
        row["content"] = "The original violet decision"
        self.save()
        reverted = self.service.scope_token()
        self.assertNotEqual(reverted, token)
        self.assertNotEqual(reverted, changed)
        self.append("A newly appended fact")
        self.save()
        appended = self.service.scope_token()
        self.assertNotEqual(appended, reverted)
        self.conv["queued_prompts"] = []
        self.save()
        self.service.verify(appended)  # Also stable while indexing is pending.
        history.delete_history(self.path)
        with self.assertRaisesRegex(search.RecallStopped, "source-or-scope-changed"):
            self.service.verify(appended)

    def test_generation_upgrade_is_bounded_and_preserves_index_checkpoint(self):
        for number in range(12):
            self.append(f"Existing copper evidence {number}")
        self.save()
        search.maintain_history_search(self.path, page_size=5)
        with sqlite3.connect(history.history_path(self.path)) as db:
            for operation in ("insert", "update", "delete"):
                db.execute("DROP TRIGGER history_search_generation_" + operation)
            db.execute("ALTER TABLE history_search_state DROP COLUMN generation")
            db.execute("UPDATE history_search_state SET schema_version=1")
            before = db.execute("SELECT term,ordinal FROM history_search_terms ORDER BY term,ordinal").fetchall()
        self.assertEqual(search.status(self.path)["status"], "needs-light-schema-upgrade")
        original = self.conv["messages"][0]["content"]
        self.conv["messages"][0]["content"] = "A temporary pre-upgrade correction"
        self.save()
        self.conv["messages"][0]["content"] = original
        self.save()  # Existing schema-1 queue triggers must tolerate a retry.
        old_token = self.service.scope_token()
        self.assertTrue(old_token[0][1].startswith("archive-v2:"))
        report = search.maintain_history_search(self.path, page_size=2)
        self.assertEqual(report["schema"], 2)
        self.assertEqual(report["next_ordinal"], 6)
        with sqlite3.connect(history.history_path(self.path)) as db:
            after = db.execute("SELECT term,ordinal FROM history_search_terms WHERE ordinal<5 ORDER BY term,ordinal").fetchall()
        self.assertEqual(before, after)
        new_token = self.service.scope_token()
        self.assertTrue(new_token[0][1].startswith("search-v2:"))
        self.assertNotEqual(new_token, old_token)
        self.conv["queued_prompts"] = ["Queued after upgrade"]
        self.save()
        self.service.verify(new_token)
        self.maintain()
        self.assertTrue(self.query("copper"))

    def test_generation_changes_for_mapping_import_and_pointer_deletion(self):
        self.append("An unmapped historical fact")
        self.save()
        self.maintain()
        row = self.conv["messages"][0]
        with sqlite3.connect(history.history_path(self.path)) as db:
            digest = db.execute("SELECT content_sha256 FROM current_versions WHERE message_id=?", (row["message_id"],)).fetchone()[0]
        before = self.service.scope_token()
        with sqlite3.connect(history.history_path(self.path)) as db:
            db.execute("DELETE FROM current_versions WHERE message_id=?", (row["message_id"],))
        removed = self.service.scope_token()
        self.assertNotEqual(removed, before)
        self.assertEqual(self.query("unmapped"), [])
        # This is the exact deterministic schema-1 mapping-import statement.
        with sqlite3.connect(history.history_path(self.path)) as db:
            db.execute("INSERT OR IGNORE INTO current_versions VALUES (?,?)", (row["message_id"], digest))
        restored = self.service.scope_token()
        self.assertNotEqual(restored, removed)
        self.assertNotEqual(restored, before)
        with sqlite3.connect(history.history_path(self.path)) as db:
            db.execute("INSERT OR IGNORE INTO current_versions VALUES (?,?)", (row["message_id"], digest))
        self.service.verify(restored)

    def test_generation_commits_with_raw_evidence_before_projection_retry(self):
        row = self.append("Original saffron plan")
        self.save()
        self.maintain()
        before = self.service.scope_token()
        row["content"] = "Changed saffron plan"
        with patch.object(history, "_project", side_effect=OSError("synthetic interrupted projection")):
            with self.assertRaises(OSError):
                self.save()
        committed = self.service.scope_token()
        self.assertNotEqual(committed, before)
        self.save()
        self.service.verify(committed)

    def test_backfill_checkpoint_survives_process_death_and_retry(self):
        for n in range(40):
            self.append(f"Message number {n}")
        self.save()
        first = search.maintain_history_search(self.path, page_size=7)
        self.assertEqual(first["next_ordinal"], 7)
        script = """import os,pathlib,signal,sys
from motoko_core import history_search as s
original=s._index_message
def die(*args):
    original(*args)
    os.kill(os.getpid(), signal.SIGKILL)
s._index_message=die
s.maintain_history_search(pathlib.Path(sys.argv[1]), page_size=7)
"""
        result = subprocess.run([sys.executable, "-c", script, str(self.path)], cwd=pathlib.Path(__file__).resolve().parents[1], capture_output=True)
        self.assertEqual(result.returncode, -signal.SIGKILL)
        self.assertEqual(search.status(self.path)["next_ordinal"], 7)
        self.assertEqual(search.status(self.path)["indexed"], 7)
        self.assertEqual(search.status(self.path)["ranking"]["next_ordinal"], 7)
        self.maintain(page_size=7)
        self.assertEqual(search.status(self.path)["indexed"], 40)

    def test_queue_updates_and_backfill_each_make_bounded_progress(self):
        for n in range(40):
            self.append(f"Entry {n}")
        self.save()
        search.maintain_history_search(self.path, page_size=4)
        for iteration in range(10):
            self.conv["messages"][0]["content"] = f"Repeated correction {iteration}"
            self.save()
            report = search.maintain_history_search(self.path, page_size=4)
            self.assertLessEqual(report["rows"], 4)
        self.assertGreater(search.status(self.path)["next_ordinal"], 4)
        self.maintain(page_size=4)
        self.assertTrue(search.status(self.path)["complete"])

    def test_exact_receipts_unicode_scope_revocation_correction_and_delete(self):
        row = self.append('Quoted wording: “café 🌙 tomorrow”.', created="2026-01-03T18:00:00+01:00")
        self.save()
        self.maintain()
        text = row["content"]
        start, end = text.index("café"), text.index("tomorrow") + len("tomorrow")
        budget = search.RecallBudget(max_queries=1)
        receipt = self.service.read("fixture", row["message_id"], budget=budget, start=start, end=end)
        self.assertEqual(receipt["content"], "café 🌙 tomorrow")
        self.assertEqual(receipt["content_sha256"], hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(receipt["span_sha256"], hashlib.sha256(receipt["content"].encode()).hexdigest())
        self.assertEqual(receipt["timestamp"], "2026-01-03T18:00:00+01:00")
        self.assertEqual(receipt["recorded_at"], "2026-09-12T12:00:00+00:00")
        self.assertEqual(self.service.verify_sources([receipt], budget), [receipt])
        self.assertEqual(budget.queries, 1)
        token = self.service.scope_token()
        self.allowed.clear()
        with self.assertRaisesRegex(search.RecallStopped, "scope-denied"):
            self.service.verify_sources([receipt])
        with self.assertRaisesRegex(search.RecallStopped, "source-or-scope-changed"):
            self.service.verify(token)
        self.allowed.add("fixture")
        row["content"] = 'Quoted wording: “café 🌙 yesterday”.'
        self.save()
        with self.assertRaises(search.RecallStopped):
            self.service.verify_sources([receipt])
        history.delete_history(self.path)
        self.assertEqual(search.status(self.path)["status"], "source-unavailable")
        self.assertFalse(history.history_path(self.path).exists())
        with self.assertRaises(search.RecallStopped):
            self.service.read("fixture", row["message_id"])

    def test_predicate_authority_and_conflicting_record_identity(self):
        row = self.append("One explicit source")
        self.save()
        service = search.HistorySearch({"fixture": self.path}, authorized=lambda cid: cid == "fixture")
        self.assertEqual(service.read("fixture", row["message_id"])["content"], row["content"])
        other = search.HistorySearch({"other": self.path}, authorized=lambda: {"other"})
        with self.assertRaisesRegex(search.RecallStopped, "history-source-identity-mismatch"):
            other.read("other", row["message_id"])

    def test_receipt_cache_validates_every_claim_and_is_local_to_one_check(self):
        row = self.append("Synthetic shared dependency.")
        self.save()
        receipt = self.service.read("fixture", row["message_id"])
        budget = search.RecallBudget(max_queries=0)
        with patch.object(self.service, "_read", wraps=self.service._read) as read:
            self.assertEqual(self.service.verify_sources([receipt] * 80, budget), [receipt] * 80)
            self.assertEqual(read.call_count, 1)
        self.assertEqual(budget.queries, 0)
        for key, value in (("content_sha256", "forged"), ("span_sha256", "forged"),
                           ("ordinal", -1), ("window_id", "forged"), ("role", "assistant"),
                           ("content", "forged")):
            with self.subTest(key=key), self.assertRaisesRegex(search.RecallStopped, "source-or-scope-changed"):
                self.service.verify_sources([receipt] * 80 + [dict(receipt, **{key: value})])
        row["content"] = "Corrected synthetic dependency."
        self.save()
        with self.assertRaisesRegex(search.RecallStopped, "source-or-scope-changed"):
            self.service.verify_sources([receipt] * 80)

    def test_many_receipts_still_obey_scope_cancellation_and_resource_limits(self):
        from motoko_core.context_limits import MAX_HISTORY_RECEIPTS
        row = self.append("Synthetic bounded dependency.")
        self.save()
        receipt = self.service.read("fixture", row["message_id"])
        with patch.object(self.service, "_read", side_effect=AssertionError("unbounded receipt read")):
            with self.assertRaisesRegex(search.RecallStopped, "source-receipts-exhausted"):
                self.service.verify_sources([receipt] * (MAX_HISTORY_RECEIPTS + 1))
            with self.assertRaisesRegex(search.RecallStopped, "invalid-source-receipt-list"):
                self.service.verify_sources(iter([receipt]))
            with self.assertRaisesRegex(search.RecallStopped, "deadline-exhausted"):
                self.service.verify_sources([receipt] * 80, search.RecallBudget(max_seconds=0))
        with self.assertRaisesRegex(search.RecallStopped, "source-bytes-exhausted"):
            self.service.verify_sources([receipt] * 80, search.RecallBudget(max_source_bytes=1))
        original_read = self.service._read
        cancelled = threading.Event()
        def cancel_after_read(*args, **kwargs):
            result = original_read(*args, **kwargs)
            cancelled.set()
            return result
        with patch.object(self.service, "_read", side_effect=cancel_after_read):
            with self.assertRaisesRegex(search.RecallStopped, "cancelled"):
                self.service.verify_sources([receipt] * 80, search.RecallBudget(cancel_event=cancelled))
        def revoke_after_read(*args, **kwargs):
            result = original_read(*args, **kwargs)
            self.allowed.clear()
            return result
        with patch.object(self.service, "_read", side_effect=revoke_after_read):
            with self.assertRaisesRegex(search.RecallStopped, "source-or-scope-changed"):
                self.service.verify_sources([receipt] * 80)

    def test_authorization_callbacks_share_the_actual_operation_budget(self):
        row = self.append("A bounded cobalt source")
        self.save()
        self.maintain()
        seen = []
        def authorized(*, budget):
            seen.append(budget)
            return {"fixture"}
        service = search.HistorySearch({"fixture": self.path}, authorized=authorized)
        budget = search.RecallBudget()
        token = service.scope_token(budget)
        receipt = service.read("fixture", row["message_id"], budget=budget)
        service.expand("fixture", row["message_id"], budget=budget)
        service.search("cobalt", current_id="fixture", budget=budget)
        service.verify(token, budget)
        service.verify_sources([receipt], budget)
        self.assertGreater(len(seen), 6)
        self.assertTrue(all(value is budget for value in seen))
        seen.clear()
        def predicate(cid, *, budget):
            seen.append(budget)
            return cid == "fixture"
        service = search.HistorySearch({"fixture": self.path}, authorized=predicate)
        service.read("fixture", row["message_id"], budget=budget)
        self.assertTrue(seen)
        self.assertTrue(all(value is budget for value in seen))

    def test_budgeted_authorization_retries_transient_lock_without_new_deadline(self):
        row = self.append("Concurrent metadata may briefly hold the archive lock")
        self.save()
        ready, release = threading.Event(), threading.Event()
        def hold():
            with history.exclusive_file_lock(history._lock(self.path)):
                ready.set()
                release.wait(2)
        thread = threading.Thread(target=hold)
        thread.start()
        self.assertTrue(ready.wait(1))
        attempts = []
        def authorized(*, budget):
            while True:
                budget.check()
                try:
                    with history.history_read_connection(self.path, blocking=False) as db:
                        return {"fixture"} if db is not None else set()
                except search.FileLockBusy:
                    attempts.append(budget)
                    time.sleep(0.001)
        service = search.HistorySearch({"fixture": self.path}, authorized=authorized)
        budget = search.RecallBudget(max_seconds=1)
        timer = threading.Timer(0.03, release.set)
        timer.start()
        try:
            receipt = service.read("fixture", row["message_id"], budget=budget)
        finally:
            release.set()
            thread.join(1)
            timer.join(1)
        self.assertEqual(receipt["content"], row["content"])
        self.assertTrue(attempts)
        self.assertTrue(all(value is budget for value in attempts))

    def test_authorization_wait_shares_cancellation_and_preconsumed_deadline(self):
        self.append("Synthetic authority fixture")
        self.save()
        def authorized(*, budget):
            while True:
                budget.check()
                time.sleep(0.001)
        service = search.HistorySearch({"fixture": self.path}, authorized=authorized)
        budget = search.RecallBudget(max_seconds=1, started=time.monotonic() - 0.97)
        start = time.monotonic()
        with self.assertRaisesRegex(search.RecallStopped, "deadline-exhausted"):
            service.scope_token(budget)
        self.assertLess(time.monotonic() - start, 0.3)
        cancel = threading.Event()
        timer = threading.Timer(0.03, cancel.set)
        timer.start()
        try:
            with self.assertRaisesRegex(search.RecallStopped, "cancelled"):
                service.scope_token(search.RecallBudget(max_seconds=30, cancel_event=cancel))
        finally:
            timer.join(1)

    def test_authorization_body_errors_never_trigger_signature_fallback(self):
        self.append("Synthetic source")
        self.save()
        calls = []
        def broken(*, budget):
            calls.append(budget)
            raise TypeError("specific callback implementation failure")
        service = search.HistorySearch({"fixture": self.path}, authorized=broken)
        with self.assertRaisesRegex(TypeError, "specific callback implementation failure"):
            service.scope_token()
        self.assertEqual(len(calls), 1)

    def test_rare_old_fact_survives_distractors_and_filters_recover_chronology(self):
        old = self.append("The decisive old talisman was jade.", created="2026-01-01T10:00:00Z")
        self.append("The supporting witness confirmed that account.", created="2026-01-01T10:01:00Z")
        self.save(rollover={"retained_message_count": 0, "summary": "Fallible summary says gold"})
        for n in range(1024):
            self.append(f"Repetitive conversation about planning ordinary tasks {n}", created="2026-07-02T10:00:00Z")
        self.append("The latest talisman discussion is postponed.", created="2026-08-01T10:00:00Z")
        self.save()
        self.maintain()
        hits = self.query("decisive talisman jade")
        self.assertEqual(hits[0]["rows"][0]["ordinal"], 0)
        january = self.query("talisman", after_time="2026-01-01T00:00:00Z", before_time="2026-01-31T23:59:59Z")
        self.assertEqual([hit["rows"][0]["ordinal"] for hit in january], [0])
        window = self.query("", window_id=old["window_id"], limit=8)
        self.assertEqual(sorted(hit["rows"][0]["ordinal"] for hit in window), [0, 1])
        expanded = self.service.expand("fixture", old["message_id"], radius=1)
        self.assertEqual([row["ordinal"] for row in expanded["rows"]], [0, 1])
        self.assertLessEqual(self.service.work["posting_rows"], 128 * 12 * 3)
        current = self.query("", after_ordinal=1025)
        self.assertEqual([hit["rows"][0]["ordinal"] for hit in current], [1026, 1025])

    def test_common_term_relevance_survives_recency_cap_at_varied_positions(self):
        # No rare query token can rescue the target. Its relevance must be
        # considered before the per-term cap, wherever it falls in the archive.
        for position in (0, 311, 777):
            with self.subTest(position=position):
                self.path = pathlib.Path(self.temp.name) / f"position-{position}.json"
                self.conv = {"id": "fixture", "messages": [], "title": "Synthetic fixture"}
                self.service = search.HistorySearch({"fixture": self.path}, authorized=lambda: self.allowed)
                for number in range(1100):
                    self.append("Inventory ticket: cobalt." if number == position else
                        f"Discussion {number}: inventory ticket was mentioned alongside unrelated packaging, staffing, "
                        "maintenance, training, travel, delivery estimates and routine scheduling details.")
                self.append("Inventory ticket: latest amber correction.")
                self.save()
                self.maintain()
                hits = self.query("inventory ticket")
                self.assertIn(position, [h["center_ordinal"] for h in hits])
                self.assertIn(1100, [h["center_ordinal"] for h in hits])
                self.assertLessEqual(self.service.work["posting_rows"], 2 * search.MAX_POSTINGS)

    def test_rare_candidate_gets_all_query_terms_scored_outside_recent_postings(self):
        self.append("Ultramarine inventory ticket.")
        for number in range(250):
            self.append(f"Inventory ticket was mentioned in a lengthy unrelated discussion {number}.")
        self.save()
        self.maintain()
        hits = self.query("ultramarine inventory ticket")
        self.assertEqual(hits[0]["center_ordinal"], 0)
        # Scoring an already selected old row must not depend on whether its
        # common terms happened to survive their individual candidate caps.
        filtered = self.query("ultramarine inventory ticket", before_ordinal=0)
        self.assertAlmostEqual(hits[0]["score"], filtered[0]["score"], places=5)

    def test_unknown_timestamps_stay_unknown_and_are_not_backdated(self):
        row = self.append("Undated historical event")
        self.save()
        self.maintain()
        receipt = self.service.read("fixture", row["message_id"])
        self.assertEqual(receipt["timestamp"], "")
        self.assertTrue(receipt["recorded_at"])
        self.assertEqual(self.query("historical", after_time="2026-01-01"), [])

    def test_search_recovers_matching_span_beyond_initial_excerpt(self):
        message = self.append("Straße ﬃ filler. " * 750 + "The exact sapphire signal arrived yesterday.")
        self.save()
        self.maintain()
        hits = self.service.search("sapphire signal", current_id="fixture", radius=1)
        row = hits[0]["rows"][0]
        self.assertGreater(row["start"], 0)
        self.assertIn("sapphire signal", row["content"])
        self.assertEqual(row["content"], message["content"][row["start"]:row["end"]])
        self.assertEqual(self.service.verify_sources([row]), [row])

    def test_high_vocabulary_pages_commit_smaller_checkpoints_and_converge(self):
        for _ in range(40):
            self.append(" ".join(f"term{number}" for number in range(1024)))
        self.save()
        first = search.maintain_history_search(self.path)
        self.assertGreater(first["rows"], 0)
        self.assertLess(first["rows"], 40)
        self.assertLessEqual(first["terms"], search.MAX_MAINTENANCE_TERMS)
        self.assertLess(first["vm_steps"], 5000000)
        self.maintain()
        for row in self.conv["messages"]:
            row["content"] = " ".join(f"replacement{number}" for number in range(1024))
        self.save()
        reports = self.maintain()
        self.assertTrue(all(report["terms"] <= search.MAX_MAINTENANCE_TERMS for report in reports))
        self.assertEqual(sum(report["changed"] for report in reports), 40)
        self.assertEqual(self.query("term123"), [])
        self.assertTrue(self.query("replacement123"))

    def test_tight_runtime_ticks_admit_work_before_vm_or_byte_exhaustion(self):
        for _ in range(24):
            self.append(" ".join(f"term{number}" for number in range(1024)))
        self.save()
        for _ in range(40):
            report = search.maintain_history_search(self.path, page_size=128,
                budget=search.RecallBudget(max_vm_steps=500000, max_seconds=1))
            self.assertGreater(report["rows"], 0)
            self.assertLess(report["vm_steps"], 500000)
            if report["complete"]:
                break
        self.assertTrue(report["complete"])
        self.conv["messages"][0]["content"] = " ".join(f"corrected{number}" for number in range(1024))
        self.save()
        corrected = search.maintain_history_search(self.path,
            budget=search.RecallBudget(max_vm_steps=500000, max_seconds=1))
        self.assertEqual(corrected["changed"], 1)
        self.assertTrue(corrected["complete"])
        self.append("spacious " * 4000)
        self.append("roomy " * 4000)
        self.save()
        first = search.maintain_history_search(self.path,
            budget=search.RecallBudget(max_vm_steps=500000, max_seconds=1, max_source_bytes=40000))
        self.assertEqual(first["changed"], 1)
        self.assertEqual(first["paused_reason"], "source-byte-page-full")
        self.assertFalse(first["complete"])
        self.maintain()
        self.assertEqual(search.status(self.path)["indexed"], 26)

    def test_oversized_record_is_visible_and_does_not_block_other_sources(self):
        giant = self.append("x" * (search.MAX_SOURCE_BYTES * 2))
        self.append("A rare lantern statement remains searchable")
        self.save()
        report = self.maintain(page_size=1)[-1]
        self.assertTrue(report["complete"])
        self.assertEqual(report["withheld"], 1)
        self.assertEqual(report["indexed"], 1)
        self.assertEqual(self.contents(self.query("lantern")), ["A rare lantern statement remains searchable"])
        with self.assertRaisesRegex(search.RecallStopped, "source-record-exceeds-budget"):
            self.service.read("fixture", giant["message_id"])
        with sqlite3.connect(history.history_path(self.path)) as db:
            self.assertEqual(db.execute("SELECT status FROM history_search_rows WHERE message_id=?", (giant["message_id"],)).fetchone()[0], "source-record-exceeds-budget")

    def test_sql_source_result_call_and_query_budgets_are_enforced(self):
        row = self.append("Lighthouse " * 50)
        self.save()
        self.maintain()
        with self.assertRaisesRegex(search.RecallStopped, "source-bytes-exhausted"):
            self.service.read("fixture", row["message_id"], budget=search.RecallBudget(max_source_bytes=1))
        with self.assertRaisesRegex(search.RecallStopped, "result-tokens-exhausted"):
            self.query("Lighthouse", budget=search.RecallBudget(max_result_tokens=1))
        with self.assertRaisesRegex(search.RecallStopped, "queries-exhausted"):
            self.query("Lighthouse", budget=search.RecallBudget(max_queries=0))
        budget = search.RecallBudget(max_calls=1)
        budget.reserve("calls")
        with self.assertRaisesRegex(search.RecallStopped, "calls-exhausted"):
            budget.reserve("calls")
        with history.history_read_connection(self.path) as db:
            budget = search.RecallBudget(max_vm_steps=500)
            with self.assertRaisesRegex(search.RecallStopped, "query-work-exhausted"):
                with budget.sql(db):
                    db.execute("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<100000) SELECT sum(x) FROM n").fetchone()
        with self.assertRaisesRegex(search.RecallStopped, "input-tokens-exhausted"):
            search.RecallBudget(max_input_tokens=1).consume_tokens(input_tokens=2)

    def test_migrated_chunked_record_is_withheld_without_reading_chunks(self):
        self.conv["messages"] = [{"role": "user", "content": "g" * (1024 * 1024 + 32768)},
                                 {"role": "user", "content": "A small saffron fact"}]
        self.path.write_text(json.dumps(self.conv))
        for _ in range(150):
            history.migration_step(self.path.parent, max_files=1, max_bytes=65536)
            if history.history_path(self.path).exists():
                break
        self.assertTrue(history.history_path(self.path).exists())
        original = search.history_derived_connection
        @contextlib.contextmanager
        def guarded(*args, **kwargs):
            with original(*args, **kwargs) as db:
                def authorize(action, table, column, database, trigger):
                    if action == sqlite3.SQLITE_READ and table == "content_chunks":
                        return sqlite3.SQLITE_DENY
                    return sqlite3.SQLITE_OK
                db.set_authorizer(authorize)
                try:
                    yield db
                finally:
                    db.set_authorizer(None)
        with patch.object(search, "history_derived_connection", guarded):
            report = self.maintain(page_size=1)[-1]
        self.assertEqual(report["withheld"], 1)
        self.assertEqual(report["indexed"], 1)
        self.assertEqual(self.contents(self.query("saffron")), ["A small saffron fact"])

    def test_cancellation_deadline_and_locked_archive_wait_are_bounded(self):
        self.append("One row")
        self.save()
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaisesRegex(search.RecallStopped, "cancelled"):
            self.service.scope_token(search.RecallBudget(cancel_event=cancelled))
        budget = search.RecallBudget(max_seconds=0.01)
        time.sleep(0.02)
        self.assertTrue(budget.cancel_event.is_set())
        with self.assertRaisesRegex(search.RecallStopped, "deadline-exhausted"):
            budget.check()
        with history.exclusive_file_lock(history._lock(self.path)):
            before = time.monotonic()
            with self.assertRaisesRegex(search.RecallStopped, "deadline-exhausted"):
                self.service.scope_token(search.RecallBudget(max_seconds=0.05))
            self.assertLess(time.monotonic() - before, 0.5)

    def test_unknown_derived_schema_is_visible_and_preserves_raw_history(self):
        self.append("Original source")
        self.save()
        self.maintain()
        with sqlite3.connect(history.history_path(self.path)) as db:
            db.execute("UPDATE history_search_state SET schema_version=99")
        for operation in (lambda: search.status(self.path), lambda: self.query("source"), lambda: search.maintain_history_search(self.path)):
            with self.assertRaisesRegex(search.RecallStopped, "unsupported-history-search-schema"):
                operation()
        self.assertEqual(history.current_history_rows(self.path)[0]["content"], "Original source")


if __name__ == "__main__":
    unittest.main()
