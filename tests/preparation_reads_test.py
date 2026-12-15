#!/usr/bin/env python3
"""Configuration reads share preparation budgets and observe concurrent edits."""
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core.history_search import RecallBudget, RecallStopped
from motoko_core.preparation_reads import preparation_reads, read_configuration_text


class PreparationReadsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = pathlib.Path(self.temp.name) / "config.json"
        self.path.write_text('{"value":"synthetic"}')

    def test_cache_charges_read_once_and_observes_same_size_replacement(self):
        budget = RecallBudget()
        original = self.path.read_text()
        with preparation_reads(budget), patch.object(pathlib.Path, "read_text", side_effect=AssertionError("unbounded read")):
            self.assertEqual(read_configuration_text(self.path), original)
            self.assertEqual(read_configuration_text(self.path), original)
            self.assertEqual(budget.source_bytes, len(original))
            self.path.write_text(original.replace("synthetic", "corrected"))
            self.assertIn("corrected", read_configuration_text(self.path))
            self.assertEqual(budget.source_bytes, len(original) * 2)
        self.assertIn("corrected", read_configuration_text(self.path))

    def test_shared_byte_limit_and_oversized_configuration_stop_before_read(self):
        with preparation_reads(RecallBudget(max_source_bytes=8)):
            with self.assertRaisesRegex(RecallStopped, "source-bytes-exhausted"):
                read_configuration_text(self.path)
        with preparation_reads(RecallBudget()):
            with self.assertRaisesRegex(RecallStopped, "configuration-source-too-large"):
                read_configuration_text(self.path, limit=8)

    def test_personality_prefix_is_byte_bounded_and_valid_utf8(self):
        self.path.write_text("雪" * 10000)
        budget = RecallBudget(max_source_bytes=100)
        with preparation_reads(budget):
            text = read_configuration_text(self.path, limit=100, truncate=True)
        self.assertEqual(text, "雪" * 33)
        self.assertEqual(budget.source_bytes, 100)

    def test_operator_managed_symlink_is_supported_and_replacement_observed(self):
        target = self.path.with_name("managed.json")
        target.write_text('"first"')
        self.path.unlink()
        self.path.symlink_to(target)
        with preparation_reads(RecallBudget()):
            self.assertEqual(read_configuration_text(self.path), '"first"')
            target.write_text('"other"')
            self.assertEqual(read_configuration_text(self.path), '"other"')


if __name__ == "__main__":
    unittest.main()
