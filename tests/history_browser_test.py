#!/usr/bin/env python3
"""Synthetic full-history browsing; no model, index, or operator state."""
import copy
import json
import pathlib
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core import episodic_history as history
from motoko_core.history_browser import CHARS, MAX_SEGMENTS, HistoryBrowser, segment


class HistoryBrowserTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = pathlib.Path(self.tmp.name) / "synthetic.json"
        self.conv = {"id": "synthetic", "messages": []}

    def save(self, **kwargs):
        history.save_history_snapshot(self.conv, self.path, updated="2026-01-01T00:00:00Z", **kwargs)

    @staticmethod
    def render(entry, width):
        text = entry["content"]
        return [line[i:i + width] for line in text.split("\n") for i in range(0, max(1, len(line)), width)]

    def test_old_windows_and_restart_are_fully_browsable_with_bounded_cache(self):
        self.conv["messages"] = [{"role": "user", "content": f"original-{i:04d}"} for i in range(240)]
        self.save(rollover={"retained_message_count": 2, "summary": "synthetic summary", "reason": "test"})
        self.conv = history.load_history_snapshot(self.path)
        self.assertEqual(len(self.conv["messages"]), 2)
        before = copy.deepcopy(self.conv)
        browser = HistoryBrowser(self.path)
        seen = set()
        for _ in range(300):
            rows = browser.view(80, 20, self.render, delta=-10)
            seen.update(row for row in rows if row.startswith("original-"))
            self.assertLessEqual(len(browser.entries), MAX_SEGMENTS)
            self.assertLessEqual(sum(len(e["content"]) for e in browser.entries), MAX_SEGMENTS * CHARS)
            if browser.at_start and browser.position == 0:
                break
        self.assertEqual(seen, {f"original-{i:04d}" for i in range(240)})
        for _ in range(300):
            rows = browser.view(80, 20, self.render, delta=10)
            if browser.at_end and "original-0239" in rows:
                break
        self.assertIn("original-0239", rows)
        self.assertEqual(history.load_history_snapshot(self.path), before)

    def test_segments_are_lossless_in_both_directions_and_use_current_versions(self):
        text = "a界é🦉\n\0" * 4000
        self.conv["messages"] = [{"role": "user", "content": "superseded"}, {"role": "assistant", "content": ""}]
        self.save()
        self.conv["messages"][0]["content"] = text
        self.save()
        for chunked in (False, True):
            if chunked:
                # Match the legacy oversized-message storage, deliberately
                # splitting codepoints at byte boundaries.
                with sqlite3.connect(history.history_path(self.path)) as db:
                    db.execute("CREATE TABLE content_chunks(message_id TEXT,chunk INTEGER,payload BLOB,PRIMARY KEY(message_id,chunk))")
                    mid = self.conv["messages"][0]["message_id"]
                    record, digest = db.execute("SELECT v.record,c.content_sha256 FROM current_versions c "
                        "JOIN versions v USING(message_id,content_sha256) WHERE c.message_id=?", (mid,)).fetchone()
                    record = json.loads(record)
                    record.update(content="", _history_content_chunks=True)
                    db.execute("UPDATE versions SET record=? WHERE message_id=? AND content_sha256=?", (json.dumps(record), mid, digest))
                    raw = text.encode()
                    for offset in range(0, len(raw), 65536):
                        db.execute("INSERT INTO content_chunks VALUES (?,?,?)", (mid, offset // 65536, raw[offset:offset + 65536]))
            with history.history_read_connection(self.path) as db:
                backward, cursor = [], None
                while row := segment(db, cursor, -1):
                    backward.append(row)
                    cursor = row["cursor"]
                self.assertEqual("".join(r["content"] for r in reversed(backward)), text)
                forward = [backward[-1]]
                while row := segment(db, forward[-1]["cursor"], 1):
                    forward.append(row)
                self.assertEqual([r["cursor"] for r in forward], [r["cursor"] for r in reversed(backward)])
                self.assertEqual("".join(r["content"] for r in forward), text)

    def test_correction_and_deletion_withhold_cached_text(self):
        self.conv["messages"] = [{"role": "user", "content": "old detail"}]
        self.save()
        browser = HistoryBrowser(self.path)
        self.assertIn("old detail", browser.view(80, 20, self.render))
        self.conv["messages"][0]["content"] = "corrected detail"
        self.save()
        with self.assertRaises(history.HistoryError):
            browser.view(80, 20, self.render)
        browser = HistoryBrowser(self.path)
        self.assertIn("corrected detail", browser.view(80, 20, self.render))
        history.delete_history(self.path)
        with self.assertRaises(history.HistoryError):
            browser.view(80, 20, self.render)

    def test_empty_and_missing_archives_and_terminal_controls(self):
        with self.assertRaises(history.HistoryError):
            HistoryBrowser(self.path).view(80, 20, self.render)
        self.save()
        self.assertEqual(HistoryBrowser(self.path).view(80, 20, self.render), ["No saved messages yet."])
        self.conv["messages"] = [{"role": "user", "content": "safe\x1b[2J\r\b text"}]
        self.save()
        rows = HistoryBrowser(self.path).view(80, 20, self.render)
        self.assertFalse(any(c in "".join(rows) for c in "\x1b\r\b"))

    def test_incomplete_migration_does_not_silently_skip_old_messages(self):
        self.conv["messages"] = [{"role": "user", "content": "still migrating"}]
        self.save()
        with sqlite3.connect(history.history_path(self.path)) as db:
            db.execute("UPDATE version_upgrade SET next_ordinal=0")
        with self.assertRaisesRegex(history.HistoryError, "migration"):
            HistoryBrowser(self.path).view(80, 20, self.render)


if __name__ == "__main__":
    unittest.main()
