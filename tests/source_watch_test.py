#!/usr/bin/env python3
"""Synthetic bounded metadata guard tests; no private corpus access."""

import os
import io
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core import source_watch as watch


class SourceWatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.path = self.root / "source.txt"
        self.path.write_text("first content", encoding="utf-8")

    def capture(self, paths=None, **kwargs):
        return watch.capture_source_watch([self.path] if paths is None else paths, **kwargs)

    def test_unchanged_reads_and_sibling_saves_do_not_invalidate(self):
        receipt = self.capture()
        self.path.read_text(encoding="utf-8")
        sibling = self.root / "unrelated.json"
        sibling.write_text("new unrelated state", encoding="utf-8")
        sibling.unlink()
        receipt.verify()

    def test_same_size_edit_with_restored_mtime_invalidates(self):
        receipt = self.capture()
        before = self.path.stat()
        self.path.write_text("other content", encoding="utf-8")
        os.utime(self.path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()

    def test_atomic_replacement_with_matching_size_mtime_invalidates(self):
        receipt = self.capture()
        before = self.path.stat()
        replacement = self.root / "replacement"
        replacement.write_text("first content", encoding="utf-8")
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        replacement.replace(self.path)
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()

    def test_deletion_invalidates_and_missing_capture_fails(self):
        receipt = self.capture()
        self.path.unlink()
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()
        with self.assertRaises(watch.SourceWatchChanged):
            self.capture()

    def test_optional_missing_file_and_parents_watch_appearance(self):
        optional = self.root / "not-created" / "profile.json"
        receipt = self.capture([self.path, optional], allow_missing=True)
        receipt.verify()
        optional.parent.mkdir()
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()
        receipt = self.capture([optional], allow_missing=True)
        optional.write_text("new profile", encoding="utf-8")
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()

    def test_file_and_parent_permission_changes_invalidate(self):
        parent = self.root / "owned"
        parent.mkdir(mode=0o700)
        source = parent / "memory.json"
        source.write_text("memory", encoding="utf-8")
        source.chmod(0o600)
        receipt = self.capture([source])
        source.chmod(0o640)
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()
        receipt = self.capture([source])
        parent.chmod(0o750)
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()

    def test_leaf_link_and_target_replacements_invalidate(self):
        link = self.root / "alias.txt"
        link.symlink_to(self.path)
        receipt = self.capture([link])
        other = self.root / "other.txt"
        other.write_text("first content", encoding="utf-8")
        link.unlink()
        link.symlink_to(other)
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()
        receipt = self.capture([link])
        other.write_text("other content", encoding="utf-8")
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()

    def test_parent_link_swap_preserving_leaf_inode_invalidates(self):
        original = self.root / "original"
        replacement = self.root / "replacement"
        original.mkdir()
        replacement.mkdir()
        source = original / "source.txt"
        source.write_text("same inode", encoding="utf-8")
        os.link(source, replacement / source.name)
        alias = self.root / "alias"
        alias.symlink_to(original, target_is_directory=True)
        receipt = self.capture([alias / source.name])
        alias.unlink()
        alias.symlink_to(replacement, target_is_directory=True)
        self.assertEqual(source.stat().st_ino, (alias / source.name).stat().st_ino)
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()

    def test_parent_directory_replacement_invalidates(self):
        parent = self.root / "parent"
        parent.mkdir()
        source = parent / "source.txt"
        source.write_text("source", encoding="utf-8")
        receipt = self.capture([source])
        moved = self.root / "moved"
        parent.rename(moved)
        parent.mkdir()
        os.link(moved / source.name, source)
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()

    def test_indirect_link_target_swap_with_identical_leaf_inode_invalidates(self):
        first = self.root / "first"
        second = self.root / "second"
        first.mkdir()
        second.mkdir()
        os.link(self.path, first / "source.txt")
        os.link(self.path, second / "source.txt")
        route = self.root / "route"
        route.symlink_to(first, target_is_directory=True)
        source = self.root / "indirect.txt"
        source.symlink_to("route/source.txt")
        receipt = self.capture([source])
        original = source.stat()
        route.unlink()
        route.symlink_to(second, target_is_directory=True)
        self.assertEqual(watch._signature(original), watch._signature(source.stat()))
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()

    def test_relative_symlink_parent_traversal_is_watched_without_normalizing(self):
        folder = self.root / "folder"
        folder.mkdir()
        link = folder / "source.txt"
        link.symlink_to("../source.txt")
        receipt = self.capture([link])
        receipt.verify()
        self.path.write_text("other content", encoding="utf-8")
        with self.assertRaises(watch.SourceWatchChanged):
            receipt.verify()

    def test_existing_dangling_links_and_nonregular_files_fail_closed(self):
        link = self.root / "broken"
        link.symlink_to(self.root / "missing")
        fifo = self.root / "pipe"
        os.mkfifo(fifo)
        loop = self.root / "loop"
        loop.symlink_to(loop)
        for path in (link, loop, self.root, fifo):
            with self.subTest(path=path.name), self.assertRaises(watch.SourceWatchChanged):
                self.capture([path], allow_missing=True)

    def test_inaccessible_metadata_and_read_access_fail_closed(self):
        receipt = self.capture()
        with patch.object(watch.os, "lstat", side_effect=PermissionError("synthetic denial")):
            with self.assertRaises(watch.SourceWatchChanged):
                receipt.verify()
            with self.assertRaises(watch.SourceWatchChanged):
                self.capture(allow_missing=True)
        with patch.object(watch.os, "access", return_value=False):
            with self.assertRaises(watch.SourceWatchChanged):
                self.capture(allow_missing=True)

    def test_replacement_during_capture_fails_closed(self):
        original_stat = os.stat

        def replace_during_stat(path, **kwargs):
            if path == self.path:
                replacement = self.root / "replacement"
                replacement.write_text("other content", encoding="utf-8")
                replacement.replace(self.path)
            return original_stat(path, **kwargs)

        with patch.object(watch.os, "stat", side_effect=replace_during_stat):
            with self.assertRaises(watch.SourceWatchChanged):
                self.capture()

    def test_metadata_only_bounded_deduplicated_calls(self):
        paths = [self.path]
        for i in range(10):
            path = self.root / f"source-{i}.txt"
            path.write_text("source", encoding="utf-8")
            paths.append(path)
        with patch("builtins.open", side_effect=AssertionError("content read")), \
             patch.object(io, "open", side_effect=AssertionError("content read")), \
             patch.object(watch.os, "open", side_effect=AssertionError("descriptor read")), \
             patch.object(watch.os, "scandir", side_effect=AssertionError("directory scan")), \
             patch.object(watch.os, "listdir", side_effect=AssertionError("directory list")), \
             patch.object(watch.os, "lstat", wraps=os.lstat) as lstat_call, \
             patch.object(watch.os, "stat", wraps=os.stat) as stat_call:
            receipt = self.capture(paths + [self.path])
            receipt.verify()
        self.assertEqual(receipt.path_count, len(paths))
        self.assertEqual(receipt.metadata_count, len(paths) + len(self.path.parents))
        self.assertEqual(lstat_call.call_count, 4 * receipt.metadata_count)
        self.assertEqual(stat_call.call_count, 2 * receipt.metadata_count)
        self.assertNotIn(str(self.path), repr(receipt))

    def test_limits_reject_before_any_metadata_reads(self):
        excessive = (self.path for _ in range(watch.MAX_PATHS + 1))
        deep = self.root.joinpath(*("part" for _ in range(watch.MAX_PATH_DEPTH)))
        many_nodes = [self.root / str(i) / "one" / "two" / "file" for i in range(3)]
        with patch.object(watch.os, "lstat", side_effect=AssertionError("unbounded metadata")):
            for paths in (excessive, [deep], [pathlib.Path("relative")], [self.root / ".." / "source"]):
                with self.assertRaises(ValueError):
                    self.capture(paths)
            with patch.object(watch, "MAX_METADATA_NODES", 8), self.assertRaises(ValueError):
                self.capture(many_nodes)


if __name__ == "__main__":
    unittest.main()
