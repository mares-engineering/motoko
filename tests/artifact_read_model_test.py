#!/usr/bin/env python3
"""Projection convergence, mutation invalidation and bounded retrieval tests."""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core.artifact_read_model import ArtifactReadModel
from motoko_core.history_search import RecallBudget, RecallStopped


class ReadModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.source = self.root / "index.json"
        self.model = ArtifactReadModel(self.root / "read-model.sqlite")
        self.payload = {"id": "synthetic", "source_access_schema": "contained-fixture", "files": [
            {"path": f"notes-{i}.org", "summary": "synthetic", "chunks": [
                {"chunk": j, "content": f"Synthetic snowdrop {i} {j} 雪", "summary": "fixture"} for j in range(4)]}
            for i in range(25)]}
        self.write()

    def write(self):
        self.source.write_text(json.dumps(self.payload, ensure_ascii=False))

    def finish(self, **kwargs):
        for _ in range(1000):
            result = self.model.maintain("index:synthetic", self.source, **kwargs)
            self.model = ArtifactReadModel(self.model.path)
            if result["ready"]:
                return result
        self.fail("projection did not converge: " + repr(result))

    def test_restart_small_pages_and_unicode_converge(self):
        self.finish(max_bytes=127, max_records=2)
        result = self.model.candidates("index:synthetic", "snowdrop", budget=RecallBudget())
        self.assertTrue(result["keys"])
        row = self.model.read("index:synthetic", result["keys"][0], budget=RecallBudget())
        self.assertIn("雪", row["text"])
        header = self.model.read("index:synthetic", "[]", budget=RecallBudget())
        self.assertEqual(header["metadata"]["files"], [])
        with self.model.connection() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM records").fetchone()[0], 126)

    def test_source_change_immediately_revokes_ready_projection(self):
        self.finish()
        before = self.model.status("index:synthetic")
        self.payload["files"][0]["chunks"][0]["content"] = "Corrected: the meeting is Friday."
        self.write()
        self.assertFalse(self.model.status("index:synthetic")["ready"])
        with self.assertRaises(RecallStopped):
            self.model.read("index:synthetic", "[]", budget=RecallBudget())
        self.finish()
        self.assertNotEqual(self.model.status("index:synthetic")["generation"], before["generation"])
        keys = self.model.candidates("index:synthetic", "Friday", budget=RecallBudget())["keys"]
        self.assertTrue(keys)
        self.assertIn("Corrected", self.model.read("index:synthetic", keys[0], budget=RecallBudget())["text"])

    def test_budget_exhaustion_checkpoints_completed_records(self):
        self.payload["files"] = [{"path": "large.org", "chunks": [
            {"chunk": i, "content": " ".join("token" + str(j) for j in range(700))} for i in range(6)]}]
        self.write()
        generations = set()
        for _ in range(100):
            result = self.model.maintain("index:synthetic", self.source,
                budget=RecallBudget(max_seconds=2, max_vm_steps=80000), max_records=128)
            generations.add(self.model.status("index:synthetic")["generation"])
            if result["ready"]:
                break
        self.assertTrue(result["ready"], result)
        self.assertEqual(len(generations), 1)

    def test_mutation_inside_enrichment_rolls_back_mixed_generation(self):
        def enrich(path, value, budget):
            self.source.write_text('{"id":"replaced"}')
            return value
        with self.assertRaises(RecallStopped):
            self.model.maintain("index:synthetic", self.source, enrich=enrich)
        self.assertFalse(self.model.status("index:synthetic")["ready"])
        self.finish()
        self.assertEqual(self.model.read("index:synthetic", "[]", budget=RecallBudget())["metadata"]["id"], "replaced")

    def test_deleted_or_symlink_source_is_not_current(self):
        self.finish()
        self.source.unlink()
        self.assertFalse(self.model.status("index:synthetic")["ready"])
        other = self.root / "other.json"
        other.write_text('{}')
        self.source.symlink_to(other)
        self.assertEqual(self.model.maintain("index:synthetic", self.source)["reason"], "source-unavailable")

    def test_bad_json_is_visible_and_not_ready(self):
        self.source.write_text('{"files":[{"path":"a"}],"id":1,"id":2}')
        result = self.model.maintain("index:synthetic", self.source)
        self.assertFalse(result["ready"])
        self.assertEqual(result["reason"], "unsupported-or-invalid-source-json")

    def test_lexical_only_schema_upgrades_in_light_lane_and_rebuilds_attributes(self):
        self.finish()
        before = self.source.read_bytes()
        with self.model.connection(write=True) as db:
            db.execute("DROP TABLE attributes")
            db.execute("PRAGMA user_version=1")
        self.assertFalse(self.model.status("index:synthetic")["ready"])
        self.finish(max_records=2)
        self.assertEqual(self.source.read_bytes(), before)
        result = self.model.select("index:synthetic", field="path", values=["notes-12.org"], budget=RecallBudget())
        self.assertTrue(result["keys"])

    def test_legacy_memory_ids_match_the_canonical_jsonl_reader(self):
        self.source.write_text('\n{"text":"First synthetic memory"}\n{"text":"Second synthetic memory"}\n')
        self.model.maintain_jsonl("memory:reviewed", self.source)
        row = self.model.read("memory:reviewed", '["memories",1]', budget=RecallBudget())
        self.assertEqual(row["metadata"]["id"], "legacy-0002")
        result = self.model.select("memory:reviewed", field="id", values=["legacy-0002"], budget=RecallBudget())
        self.assertEqual(result["keys"], ['["memories",1]'])


if __name__ == "__main__":
    unittest.main()
