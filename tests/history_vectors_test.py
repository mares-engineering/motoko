#!/usr/bin/env python3
"""Synthetic-only history embedding lifecycle, authority and bounded retrieval."""
import hashlib
import pathlib
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core import episodic_history as history, history_vectors as vectors
from motoko_core.history_search import HistorySearch, RecallBudget, RecallStopped, maintain_history_search


class HistoryVectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = pathlib.Path(self.temp.name) / "fixture.json"
        self.conv = {"id": "fixture", "title": "Synthetic", "messages": []}
        self.allowed = {"fixture"}
        self.route = {"route": "approved-embedding", "model": "synthetic", "embedding_dimensions": 2}
        self.selected = vectors.binding(self.route, input_bytes=128, input_schema="embedding-input-v4")
        self.calls = []

    def save(self, texts):
        self.conv["messages"] = [{"role": "user", "content": text, "created": f"2026-09-{index % 28 + 1:02d}T12:00:00Z"}
                                 for index, text in enumerate(texts)]
        history.save_history_snapshot(self.conv, self.path, updated="synthetic")
        while not maintain_history_search(self.path, page_size=128)["complete"]:
            pass
        vectors.maintain_light(self.path, self.selected)

    def search(self, *, semantic=True):
        candidates = vectors.HistoryVectorCandidates(self.selected, embed=self.embed, compatible=lambda *_: True)
        return HistorySearch({"fixture": self.path}, authorized=lambda: self.allowed,
                             semantic_candidates=candidates if semantic else None)

    def embed(self, texts, budget):
        self.calls.append(list(texts))
        return [[0., 1.] if any(word in text for word in ("bicycle", "cycling", "pedal")) else [1., 0.]
                for text in texts]

    def step(self, **kwargs):
        return vectors.maintain_heavy(self.search(semantic=False), "fixture", self.selected,
                                     embed=kwargs.pop("embed", self.embed), compatible=lambda *_: True, **kwargs)

    def finish(self):
        for _ in range(500):
            result = self.step()
            if result["complete"]:
                return result
        self.fail(str(result))

    def count(self):
        with history.history_read_connection(self.path) as db:
            return db.execute("SELECT count(*) FROM history_vectors").fetchone()[0]

    def test_resumable_unicode_batches_cover_exact_source_without_repeating_completed_work(self):
        text = "bicycle 雪🚲 " * 300
        self.save([text])
        first = self.step(batch_size=2)
        self.assertFalse(first["complete"])
        self.assertEqual(first["embedded"], 2)
        self.finish()  # Each call creates a new service, simulating restart.
        self.assertEqual("".join(part for batch in self.calls for part in batch), text)
        self.assertTrue(all(len(part.encode()) <= 128 for batch in self.calls for part in batch))
        calls = len(self.calls)
        self.assertTrue(self.step()["complete"])
        self.assertEqual(len(self.calls), calls)
        with history.history_read_connection(self.path) as db:
            spans = db.execute("SELECT start,end,span_sha256 FROM history_vectors ORDER BY start").fetchall()
        self.assertEqual(spans[-1][1], len(text))
        for start, end, digest in spans:
            self.assertEqual(digest, hashlib.sha256(text[start:end].encode()).hexdigest())

    def test_opt_in_semantic_hit_and_lexical_fallback_keep_source_receipts(self):
        self.save(["I bought a bicycle for commuting.", "I baked some bread."])
        self.finish()
        self.assertFalse(self.search(semantic=False).search("cycling", current_id="fixture", radius=0))
        service = self.search()
        hits = service.search("cycling", current_id="fixture", radius=0)
        self.assertIn("bicycle", hits[0]["rows"][0]["content"])
        service.verify_sources([dict(hits[0]["rows"][0], kind="history-span")])
        self.assertFalse(service.diagnostics["semantic"]["fixture"]["approximate"])
        failed = vectors.HistoryVectorCandidates(self.selected, embed=lambda *_: (_ for _ in ()).throw(OSError()),
                                                 compatible=lambda *_: True)
        service.semantic_candidates = failed
        self.assertTrue(service.search("bicycle", current_id="fixture", radius=0))
        self.assertEqual(service.diagnostics["semantic"]["fixture"]["reason"], "embedding-query-failed")

    def test_time_ordinal_and_window_filters_apply_to_nonlexical_candidates(self):
        self.save(["bicycle yesterday", "bicycle today"])
        self.finish()
        service = self.search()
        hits = service.search("cycling", current_id="fixture", radius=0,
                              after_time="2026-09-02T00:00:00Z", before_ordinal=1)
        self.assertEqual([hit["center_ordinal"] for hit in hits], [1])
        self.assertFalse(service.search("cycling", current_id="fixture", radius=0, window_id="absent"))

    def test_cancellation_does_not_commit_or_skip_unfinished_batch(self):
        self.save(["bicycle " * 100])
        self.step(batch_size=1)
        before = self.count()
        event = threading.Event()
        def cancel(texts, budget):
            event.set()
            return self.embed(texts, budget)
        with self.assertRaisesRegex(RecallStopped, "cancelled"):
            self.step(embed=cancel, budget=RecallBudget(cancel_event=event))
        self.assertEqual(self.count(), before)
        self.finish()
        self.assertGreater(self.count(), before)

    def test_correction_during_embedding_revokes_batch_and_old_candidates(self):
        self.save(["bicycle purchase"])
        def change(texts, budget):
            self.conv["messages"][0]["content"] = "I baked some bread."
            history.save_history_snapshot(self.conv, self.path, updated="correction")
            return self.embed(texts, budget)
        with self.assertRaisesRegex(RecallStopped, "source-or-scope-changed"):
            self.step(embed=change)
        self.assertEqual(self.count(), 0)
        self.finish()
        self.assertFalse(self.search().search("cycling", current_id="fixture", radius=0))

    def test_source_revocation_during_model_call_prevents_commit(self):
        self.save(["bicycle"])
        def revoke(texts, budget):
            self.allowed.clear()
            return self.embed(texts, budget)
        with self.assertRaisesRegex(RecallStopped, "source-or-scope-changed"):
            self.step(embed=revoke)
        self.assertEqual(self.count(), 0)

    def test_overlapping_correction_queue_and_initial_backfill_reuse_completed_embeddings(self):
        self.save(["bicycle before correction"])
        self.conv["messages"][0]["content"] = "bicycle corrected"
        history.save_history_snapshot(self.conv, self.path, updated="correction")
        self.finish()
        self.assertEqual(self.calls, [["bicycle corrected"]])
        self.assertEqual(self.count(), 1)

    def test_route_and_schema_changes_require_visible_rebuild_without_query_writes(self):
        self.save(["bicycle"])
        self.finish()
        original = self.count()
        self.selected = vectors.binding(dict(self.route, model="replacement"), input_bytes=128, input_schema="embedding-input-v5")
        self.calls.clear()
        self.assertFalse(self.search().search("cycling", current_id="fixture", radius=0))
        self.assertFalse(self.calls)
        self.assertEqual(self.count(), original)
        progress = vectors.maintain_light(self.path, self.selected, max_records=1)
        self.assertFalse(progress["complete"])
        self.assertEqual(progress["reclaimed"], 1)
        self.finish()
        self.assertTrue(self.search().search("cycling", current_id="fixture", radius=0))
        with history.history_derived_connection(self.path) as db, db:
            db.execute("UPDATE history_vector_state SET schema=999")
        with self.assertRaisesRegex(RecallStopped, "schema-unsupported"):
            vectors.maintain_light(self.path, self.selected)
        # Unsupported optional projections do not break ordinary lexical recall.
        self.assertTrue(self.search().search("bicycle", current_id="fixture", radius=0))

    def test_source_correction_and_deletion_revoke_immediately_then_reclaim_bounded_rows(self):
        self.save(["bicycle " * 40])
        self.finish()
        before = self.count()
        self.conv["messages"][0]["content"] = "bread"
        history.save_history_snapshot(self.conv, self.path, updated="correction")
        self.assertFalse(self.search().search("cycling", current_id="fixture", radius=0))
        self.assertEqual(vectors.maintain_light(self.path, self.selected, max_records=1)["reclaimed"], 1)
        self.assertEqual(self.count(), before - 1)
        self.finish()
        with history.history_derived_connection(self.path) as db, db:
            db.execute("DELETE FROM current_versions")
        self.assertFalse(self.search().search("cycling", current_id="fixture", radius=0))
        self.assertTrue(self.step()["complete"])

    def test_large_store_uses_bounded_candidates_and_query_embedding_reuse(self):
        self.save([f"bread recipe {index}" for index in range(110)] + ["bicycle commuting"])
        self.finish()
        self.calls.clear()
        service = self.search()
        budget = RecallBudget(max_calls=4)
        for _ in range(2):
            hits = service.search("cycling", current_id="fixture", radius=0, budget=budget)
            self.assertIn("bicycle", hits[0]["rows"][0]["content"])
            report = service.diagnostics["semantic"]["fixture"]
            self.assertTrue(report["approximate"])
            self.assertLessEqual(report["candidate_count"], 96)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(budget.calls, 1)

    def test_invalid_model_response_and_span_corruption_never_publish_wrong_evidence(self):
        self.save(["bicycle"])
        with self.assertRaisesRegex(ValueError, "norm"):
            self.step(embed=lambda *_: [[0., 0.]])
        self.assertEqual(self.count(), 0)
        self.finish()
        with history.history_derived_connection(self.path) as db, db:
            db.execute("UPDATE history_vectors SET span_sha256='damaged'")
        service = self.search()
        self.assertFalse(service.search("cycling", current_id="fixture", radius=0))
        self.assertIn("history-vector-source-mismatch", service.diagnostics["withheld_reasons"])

    def test_model_budget_reserves_a_planner_call_and_queries_do_not_modify_archive(self):
        self.save(["bicycle"])
        self.finish()
        self.calls.clear()
        from motoko_core.episodic_history import history_path
        before = hashlib.sha256(history_path(self.path).read_bytes()).hexdigest()
        service = self.search()
        hits = service.search("bicycle", current_id="fixture", radius=0, budget=RecallBudget(max_calls=1))
        self.assertTrue(hits)
        self.assertFalse(self.calls)
        self.assertEqual(hashlib.sha256(history_path(self.path).read_bytes()).hexdigest(), before)
        self.assertEqual(service.diagnostics["semantic"]["fixture"]["reason"], "embedding-call-reserved-for-planner")

    def test_oversized_source_waits_for_app_migration_then_indexes_late_passages(self):
        from motoko_core.history_passage_maintenance import maintain
        self.selected = vectors.binding(self.route, input_bytes=1024, input_schema="embedding-input-v4")
        text = "bread 雪 " * 7000 + "bicycle commuting"
        self.save([text])
        self.assertEqual(self.step()["reason"], "history-passages-pending")
        self.assertFalse(self.calls)
        for _ in range(500):
            if maintain(self.path, max_bytes=32768, budget=RecallBudget(max_seconds=5))["complete"]:
                break
        else:
            self.fail("large-message light migration failed to converge")
        self.finish()
        self.assertEqual("".join(part for batch in self.calls for part in batch), text)
        hits = self.search().search("cycling", current_id="fixture", radius=0)
        self.assertIn("bicycle", hits[0]["rows"][0]["content"])
        self.assertGreater(hits[0]["rows"][0]["start"], 50000)

    def test_deleting_conversation_removes_owned_embeddings_and_query_cannot_recreate_them(self):
        from motoko_core.episodic_history import history_path
        self.save(["bicycle"])
        self.finish()
        history.delete_history(self.path)
        self.assertFalse(history_path(self.path).exists())
        with self.assertRaisesRegex(RecallStopped, "scope-denied"):
            self.search().search("cycling", current_id="fixture", radius=0)
        self.assertFalse(history_path(self.path).exists())


if __name__ == "__main__":
    unittest.main()
