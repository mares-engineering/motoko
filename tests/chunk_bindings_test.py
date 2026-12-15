#!/usr/bin/env python3
"""Bounded legacy locator discovery and independently owned chunk recovery."""
import hashlib
import json
import pathlib
import sqlite3
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core.artifact_read_model import ArtifactCatalog
from motoko_core.chunk_bindings import ChunkBindings, recovered_path
from motoko_core.history_search import RecallBudget, RecallStopped
from motoko_core import memory_sources


class ChunkBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.indexes = self.root / "indexes"
        self.indexes.mkdir()
        self.catalog = ArtifactCatalog(self.root / "derived")
        self.bindings = ChunkBindings(self.catalog, self.indexes)
        self.addCleanup(self.restart_scans)

    def restart_scans(self):
        for key, value in list(memory_sources._directory_scans.items()):
            if key[0] == str(self.indexes):
                value["iterator"].close()
                del memory_sources._directory_scans[key]

    def source(self, identifier="donor", count=1, text="The compass points north."):
        chunks = [{"chunk": i, "content": text + str(i),
                   "content_sha256": hashlib.sha256((text + str(i)).encode()).hexdigest()} for i in range(count)]
        source = self.indexes / (identifier + ".json")
        source.write_text(json.dumps({"id": identifier, "root": "/not-authorized-for-file-reads",
                                     "files": [{"path": "/not-authorized-for-file-reads/fixture", "chunks": chunks}]}))
        return source, chunks

    def finish(self, identifier="donor"):
        for _ in range(1000):
            result = self.bindings.discover(RecallBudget(max_seconds=3))
            self.assertLessEqual(result.get("bytes", 0), 32768)
            self.assertLessEqual(result.get("records", 0), 8)
            with self.bindings.connection() as db:
                row = db.execute("SELECT complete FROM owners WHERE identifier=?", (identifier,)).fetchone()
                if row and row[0]:
                    return
        self.fail(str(result))

    def test_large_registry_discovery_resumes_and_exact_hash_recovers_without_original_document_reads(self):
        source, chunks = self.source(count=180, text="Synthetic archival paragraph. " * 40)
        first = self.bindings.discover(RecallBudget())
        self.assertFalse(first["ready"])
        progress = self.catalog.status("chunk-locator:donor")
        self.assertGreater(progress["offset"], 0)
        self.restart_scans()
        self.bindings = ChunkBindings(self.catalog, self.indexes)
        self.finish()
        last = chunks[-1]
        path = self.bindings.materialize("target", last["content_sha256"], RecallBudget())
        self.assertEqual((self.indexes / path).read_text(), last["content"])
        # Canonical artifacts are unchanged and no broader document access occurred.
        self.assertEqual(json.loads(source.read_text())["files"][0]["chunks"], chunks)

    def test_cancellation_and_small_source_budget_preserve_registry_checkpoint(self):
        _source, chunks = self.source(count=30, text="Dense fixture. " * 100)
        self.bindings.discover(RecallBudget())
        before = self.catalog.status("chunk-locator:donor")
        event = threading.Event()
        event.set()
        with self.assertRaisesRegex(RecallStopped, "cancelled"):
            self.bindings.discover(RecallBudget(cancel_event=event))
        self.assertEqual(self.catalog.status("chunk-locator:donor"), before)
        self.finish()
        with self.assertRaisesRegex(RecallStopped, "source-bytes-exhausted"):
            self.bindings.materialize("target", chunks[0]["content_sha256"], RecallBudget(max_source_bytes=16))
        self.assertFalse((self.indexes / "target.chunks").exists())

    def test_symlinked_target_directory_cannot_redirect_materialization(self):
        _source, chunks = self.source()
        self.finish()
        outside = self.root / "outside"
        outside.mkdir()
        (self.indexes / "target.chunks").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(OSError):
            self.bindings.materialize("target", chunks[0]["content_sha256"], RecallBudget())
        self.assertEqual(list(outside.iterdir()), [])

    def test_removed_donor_locators_are_reclaimed_and_do_not_hide_a_later_valid_donor(self):
        sources = [self.source(f"donor-{index}") for index in range(6)]
        for index in range(6):
            self.finish(f"donor-{index}")
        digest = sources[0][1][0]["content_sha256"]
        for source, _chunks in sources[:5]:
            source.unlink()
        self.assertIsNone(self.bindings.materialize("target", digest, RecallBudget()))
        for _ in range(12):
            self.bindings.discover(RecallBudget())
        self.assertIsNotNone(self.bindings.materialize("target", digest, RecallBudget()))
        for index in range(5):
            self.assertFalse(self.catalog.model("chunk-locator:donor-" + str(index)).path.exists())

    def test_future_schema_and_invalid_identities_are_never_silently_rewritten(self):
        self.source()
        self.finish()
        for identifier, digest in (("../outside", "a" * 64), ("target", "../bad")):
            with self.assertRaises(ValueError):
                recovered_path(identifier, digest)
        with sqlite3.connect(self.bindings.path) as db:
            db.execute("PRAGMA user_version=99")
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.bindings.discover(RecallBudget())
        with sqlite3.connect(self.bindings.path) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 99)

    def test_recovered_copy_can_supply_another_reference_after_original_donor_is_removed(self):
        source, chunks = self.source()
        target = self.indexes / "target.json"
        target.write_text(json.dumps({"id": "target", "files": [{"chunks": [{
            "content_sha256": chunks[0]["content_sha256"], "duplicate_of_existing_index": True}]}]}))
        self.finish()
        self.finish("target")
        digest = chunks[0]["content_sha256"]
        self.bindings.materialize("target", digest, RecallBudget())
        source.unlink()
        self.bindings.remove("donor", RecallBudget())
        self.finish("target")
        result = self.bindings.materialize("third", digest, RecallBudget())
        self.assertEqual((self.indexes / result).read_text(), chunks[0]["content"])


if __name__ == "__main__":
    unittest.main()
