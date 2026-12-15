#!/usr/bin/env python3
"""Bounded persisted-vector migration and candidate retrieval; no model server."""
import json
import pathlib
import random
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core.artifact_read_model import ArtifactCatalog
from motoko_core.history_search import RecallBudget
from motoko_core.vector_evidence import VectorBindings, VectorCandidates, enrich_vector_projection, MAX_CANDIDATES


class VectorEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.catalog = ArtifactCatalog(self.root / "read-models")
        self.bindings = VectorBindings(self.catalog.directory)
        self.vectors = self.root / "vectors"
        self.vectors.mkdir()
        index = self.root / "index.json"
        index.write_text(json.dumps({"id": "index", "files": []}))
        self.catalog.maintain("index:index", index)
        self.route = {"catalog_route": "synthetic", "model": "synthetic-model"}

    def store(self, vectors, *, project=True, sidecar=True):
        source = self.vectors / "store.json"
        value = {"id": "store", "source_index": {"id": "index"}, "dims": len(vectors[0]),
                 "rows": [{"vector": v, "path": f"/synthetic/{i}.org", "chunk": i,
                           "content_sha256": f"digest-{i}", "summary": "fixture"} for i, v in enumerate(vectors)]}
        source.write_text(json.dumps(value))
        if sidecar:
            source.with_suffix(".catalog").write_text(json.dumps({k: v for k, v in value.items() if k != "rows"}))
        if project:
            for _ in range(400):
                report = self.catalog.maintain("vector:store", source, max_records=17, max_bytes=4096,
                                              enrich=enrich_vector_projection)
                if report["ready"]:
                    break
            self.assertTrue(report["ready"], report)
        self.bindings.register(source, value, budget=RecallBudget())
        return source

    def query(self, vector, *, compatible=None, embed=None):
        return VectorCandidates(self.catalog, self.bindings,
            compatible=compatible or (lambda *_: self.route), embed=embed or (lambda *_: vector))

    def test_small_store_exact_ranking_and_query_embedding_reuse(self):
        self.store([[1., 0.], [0., 1.], [-1., 0.]])
        embed = Mock(return_value=[0., 1.])
        query = self.query([0., 1.], embed=embed)
        budget = RecallBudget(max_calls=3)
        report = query("index:index", "paraphrased question", budget)
        self.assertEqual(report["rows"][0]["chunk"], 1)
        self.assertFalse(report["approximate"])
        self.assertFalse(report["incomplete"])
        query("index:index", "paraphrased question", budget)
        self.assertEqual(embed.call_count, 1)
        self.assertEqual(budget.calls, 1)

    def test_large_store_bucket_retrieval_finds_nonlexical_tail_with_bounded_rows(self):
        rng = random.Random(19)
        vectors = [[rng.uniform(-1, 1) for _ in range(64)] for _ in range(600)]
        vectors = [[v / sum(x*x for x in row)**.5 for v in row] for row in vectors]
        self.store(vectors)
        report = self.query(vectors[-1])("index:index", "unmatched paraphrase", RecallBudget())
        self.assertEqual(report["rows"][0]["chunk"], 599)
        self.assertTrue(report["approximate"])
        self.assertTrue(report["incomplete"])
        self.assertLessEqual(report["candidate_count"], MAX_CANDIDATES)

    def test_changed_source_and_incompatible_route_do_not_embed(self):
        source = self.store([[1., 0.]])
        embed = Mock(side_effect=AssertionError("unexpected embedding"))
        report = self.query([], compatible=lambda *_: None, embed=embed)("index:index", "question", RecallBudget())
        self.assertFalse(report["rows"])
        source.write_text(source.read_text() + " ")
        report = self.query([], embed=embed)("index:index", "question", RecallBudget())
        self.assertFalse(report["rows"])
        embed.assert_not_called()

    def test_model_budget_reserves_next_planner_call_and_route_failure_is_visible(self):
        self.store([[1., 0.]])
        embed = Mock(side_effect=SystemExit("synthetic route unavailable"))
        query = self.query([], embed=embed)
        exhausted = query("index:index", "question", RecallBudget(max_calls=3, calls=2))
        self.assertTrue(exhausted["incomplete"])
        embed.assert_not_called()
        failed = query("index:index", "question", RecallBudget())
        self.assertTrue(failed["failed"])
        self.assertFalse(failed["rows"])

    def test_legacy_discovery_resumes_bounded_projection_without_sidecar(self):
        self.store([[1., 0.]] * 100, project=False, sidecar=False)
        self.bindings.remove("store", budget=RecallBudget())
        first = self.bindings.discover(self.vectors, self.catalog, budget=RecallBudget())
        self.assertFalse(first["ready"])
        self.assertLessEqual(first["records"], 16)
        bindings = VectorBindings(self.catalog.directory)
        for _ in range(20):
            report = bindings.discover(self.vectors, self.catalog, budget=RecallBudget())
            if report.get("ready"):
                break
        self.assertTrue(report.get("ready"), report)
        self.assertEqual(bindings.selected("index", budget=RecallBudget())[0]["id"], "store")

    def test_dense_rows_leave_source_budget_for_document_packing(self):
        vector = [1. / 32] * 1024
        self.store([vector] * 20)
        budget = RecallBudget(max_source_bytes=65536)
        report = self.query(vector)("index:index", "question", budget)
        self.assertTrue(report["incomplete"])
        self.assertTrue(report["rows"])
        self.assertLess(budget.source_bytes, budget.max_source_bytes * .75)


if __name__ == "__main__":
    unittest.main()
