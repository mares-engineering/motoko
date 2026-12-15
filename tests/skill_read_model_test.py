#!/usr/bin/env python3
"""Skill discovery/query bounds, durable cursors and source invalidation."""
import pathlib
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core.history_search import RecallBudget, RecallStopped
from motoko_core.skill_read_model import SkillReadModel, close_scans


class SkillReadModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(close_scans)
        self.root = pathlib.Path(self.temp.name)
        self.skills = self.root / "skills"
        self.skills.mkdir()
        self.model = SkillReadModel(self.root / "derived" / "skills.sqlite", self.skills)

    def skill(self, name="org-review", body="Review Org deadlines before suggesting a plan.", schema="motoko-skill-v3"):
        path = self.skills / name / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"---\nschema: {schema}\nname: {name}\ndescription: Approved synthetic procedure\n---\n{body}\n")
        return path

    def finish(self, expected, *, ticks=100):
        reports = []
        for _ in range(ticks):
            report = self.model.maintain(RecallBudget(), max_entries=8)
            reports.append(report)
            self.assertLessEqual(report["visited"], 8)
            self.assertLessEqual(report["parsed"], 1)
            if set(self.model.candidates("synthetic", RecallBudget())["paths"]) == set(map(str, expected)):
                return reports
        self.fail(str(reports[-3:]))

    def test_legacy_skills_are_projected_without_query_side_effects(self):
        path = self.skill(schema="motoko-skill-v1")
        self.assertTrue(self.model.candidates("Org", RecallBudget())["incomplete"])
        self.assertFalse(self.model.path.exists())
        self.finish([path])
        original = self.model.path.read_bytes()
        with patch("os.scandir", side_effect=AssertionError("query scan")), \
                patch("pathlib.Path.read_text", side_effect=AssertionError("whole source loader")):
            self.assertIn(str(path), self.model.candidates("Org deadlines", RecallBudget())["paths"])
            row = self.model.read(path, RecallBudget())
        self.assertIn("deadlines", row["body"])
        self.assertEqual(self.model.path.read_bytes(), original)

    def test_restart_cursor_seek_and_nested_discovery_remain_bounded(self):
        for n in range(40):
            (self.skills / f"distractor-{n}.txt").write_text("ignored")
        path = self.skill("group/nested")
        self.model.maintain(RecallBudget(), max_entries=8)
        close_scans()
        self.model = SkillReadModel(self.model.path, self.skills)
        reports = self.finish([path], ticks=150)
        self.assertTrue(any(row["visited"] == 8 for row in reports))

    def test_source_edit_delete_and_symlink_swap_withhold_immediately(self):
        path = self.skill()
        self.finish([path])
        path.write_text("---\nname: org-review\n---\nChanged procedure.")
        with self.assertRaisesRegex(RecallStopped, "skill-source-changed"):
            self.model.read(path, RecallBudget())
        self.model.refresh(path, RecallBudget())
        self.assertIn("Changed", self.model.read(path, RecallBudget())["body"])
        outside = self.root / "outside.md"
        outside.write_text("Outside content must never become a skill.")
        path.unlink()
        path.symlink_to(outside)
        with self.assertRaises(RecallStopped):
            self.model.read(path, RecallBudget())
        for _ in range(5):
            self.model.maintain(RecallBudget())
        self.assertFalse(self.model.candidates("Changed", RecallBudget())["paths"])
        self.assertNotIn(b"Outside content", self.model.path.read_bytes())

    def test_manual_deletion_removes_owned_body_and_postings(self):
        path = self.skill(body="DELETION_SENTINEL_SYNTHETIC_4827")
        self.finish([path])
        self.assertIn(b"DELETION_SENTINEL_SYNTHETIC_4827", self.model.path.read_bytes())
        path.unlink()
        self.model.remove(path, RecallBudget())
        self.assertFalse(self.model.candidates("DELETION_SENTINEL_SYNTHETIC_4827", RecallBudget())["paths"])
        self.assertNotIn(b"DELETION_SENTINEL_SYNTHETIC_4827", self.model.path.read_bytes())

    def test_cancelled_page_does_not_skip_advanced_iterator_entry(self):
        path = self.skill()
        self.model.maintain(RecallBudget(), max_entries=1)
        with patch.object(self.model, "_store", side_effect=RecallStopped("cancelled")):
            with self.assertRaisesRegex(RecallStopped, "cancelled"):
                self.model.maintain(RecallBudget())
        self.finish([path])

    def test_future_oversized_and_hidden_sources_do_not_enter_lookup(self):
        self.skill("future", schema="motoko-skill-v99")
        self.skill("huge", body="x" * 70000)
        self.skill(".hidden")
        valid = self.skill("valid")
        for _ in range(25):
            self.model.maintain(RecallBudget())
        self.assertEqual(self.model.candidates("synthetic", RecallBudget())["paths"], [str(valid)])
        with sqlite3.connect(self.model.path) as db:
            db.execute("PRAGMA user_version=99")
        with self.assertRaisesRegex(RecallStopped, "skill-projection-schema-unsupported"):
            self.model.candidates("synthetic", RecallBudget())

    def test_exact_refresh_and_queries_obey_cumulative_budget(self):
        path = self.skill(body="synthetic " * 400)
        with self.assertRaisesRegex(RecallStopped, "source-bytes-exhausted"):
            self.model.refresh(path, RecallBudget(max_source_bytes=100))
        self.model.refresh(path, RecallBudget())
        with self.assertRaisesRegex(RecallStopped, "source-bytes-exhausted"):
            self.model.read(path, RecallBudget(max_source_bytes=100))


if __name__ == "__main__":
    unittest.main()
