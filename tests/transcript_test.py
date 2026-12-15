#!/usr/bin/env python3
"""Synthetic transcript checks against a private tmux screen and scrollback."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import time
import unittest
import uuid

from motoko_regression import isolated_state, load_motoko
from motoko_tty import fake_tui
from motoko_core import activity


def wait_until(predicate):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("synthetic terminal replay timed out")


def replay_child(root):
    for step in range(100):
        path = root / f"step-{step}.json"
        wait_until(path.exists)
        os.write(1, json.loads(path.read_text()).encode())
        (root / f"done-{step}").touch()


class TranscriptTests(unittest.TestCase):
    def setUp(self):
        self.root = self.enterContext(isolated_state())
        self.m = load_motoko()
        self.ui = fake_tui(self.m, 1)
        self.size = [120, 24]
        self.ui.terminal_size = lambda: os.terminal_size(self.size)
        self.output = []
        self.ui.write = self.output.append
        self.ui.input_buffer, self.ui.cursor = "", 0
        self.ui.messages = []
        self.ui.rendered_message_ids = set()
        self.ui.transcript_dirty = True
        self.ui.answer_stream_width = 0
        self.ui.answer_stream_emitted_lines = 0
        self.ui.activity_visible = True
        self.ui.maybe_start_queued_prompt = lambda: False
        self.ui.start_maintenance = lambda: None
        self.prefix = ["tmux", "-L", "motoko-transcript-" + uuid.uuid4().hex, "-f", "/dev/null"]
        self.addCleanup(lambda: self.tmux("kill-server", check=False))
        self.tmux("new-session", "-d", "-s", "probe", "-x", "120", "-y", "24",
                  sys.executable, str(pathlib.Path(__file__).resolve()), "--replay", str(self.root))
        self.step = 0
        self.reply = "\n\n".join(
            f"## Section{i:02d}\n\n" + " ".join(f"word{n:04d}" for n in range(i * 40, (i + 1) * 40))
            for i in range(15)
        )

    def tmux(self, *args, check=True):
        return subprocess.run(self.prefix + list(args), check=check, capture_output=True,
                              text=True, timeout=5).stdout

    def screen(self):
        # Publish each batch atomically so the child never sees incomplete JSON.
        path = self.root / "pending.json"
        path.write_text(json.dumps("".join(self.output)))
        path.rename(self.root / f"step-{self.step}.json")
        self.output.clear()
        wait_until(lambda: (self.root / f"done-{self.step}").exists())
        self.step += 1
        return self.tmux("capture-pane", "-p", "-J", "-S", "-", "-t", "probe:0.0")

    def assert_transcript(self, text):
        expected = re.findall(r"Section\d+|word\d+", self.reply)
        actual = re.findall(r"Section\d+|word\d+", text)
        self.assertEqual(actual, expected)

    def test_typing_does_not_erase_or_repaint_the_sidebar(self):
        self.ui.activity_feed = activity.ActivityFeed()
        sink = self.ui.activity_feed.sink("Synthetic reasoning")
        sink("model", "call", "Reasoning")
        sink("reasoning", "call", "\n".join(f"step-{i:02}" for i in range(40)))
        self.ui.input_buffer, self.ui.cursor = "draft", 5
        self.ui.render()
        before = self.screen()
        self.assertIn("│ step-39", before)

        self.ui.handle_terminal_key("s")
        self.ui.render_input_echo()
        echo = "".join(self.output)
        self.assertIn("drafts", echo)
        self.assertNotIn("\033[J", echo)
        self.assertNotIn("\033[K", echo)
        self.assertNotIn("│", echo)
        after = self.screen()
        self.assertIn("drafts", after)
        self.assertEqual([row.partition("│")[2] for row in before.splitlines()],
                         [row.partition("│")[2] for row in after.splitlines()])

        self.ui.handle_terminal_key("\x7f")
        self.ui.render_input_echo()
        shortened = self.screen()
        self.assertIn("> draft ", shortened)
        self.assertNotIn("drafts", shortened)

        sink("reasoning", "call", "\nfresh reasoning")
        self.ui.render()
        self.assertIn("│ fresh reasoning", self.screen())

    def test_completed_reply_survives_sidebar_and_footer_changes_once(self):
        self.ui.append("assistant", self.reply)
        self.ui.render()
        self.assert_transcript(self.screen())
        for visible in (False, True, False):
            self.ui.toggle_activity(visible)
            self.ui.render()
            self.assert_transcript(self.screen())
        for draft in ("/", "", "first\nsecond\nthird\nfourth", ""):
            self.ui.input_buffer, self.ui.cursor = draft, len(draft)
            self.ui.render_input_echo()
            self.assert_transcript(self.screen())

    def test_closing_sidebar_reflows_prose_and_code_with_hard_breaks(self):
        prose = " ".join(f"word{n:04d}" for n in range(12))
        code = "    " + "αβ" * 36 + "    " + "γδ" * 12
        self.ui.append("assistant", f"{prose}\nHard line\n\n```\n{code}\n```")
        self.ui.render()
        self.assertNotIn(prose, self.screen())

        self.ui.toggle_activity(False)
        self.ui.render()
        screen = self.screen()
        self.assertIn(prose + "\n", screen)
        self.assertIn("\n  Hard line\n", screen)
        self.assertIn(code + "\n", screen)

        self.ui.toggle_activity(True)
        self.ui.render()
        self.assertNotIn(prose, self.screen())

    def test_stream_continuation_uses_width_freed_by_sidebar(self):
        words = [f"word{n:04d}" for n in range(40)]
        self.ui.answer_entry = self.ui.append("assistant", " ".join(words[:16]))
        self.ui.generating = True
        self.ui.answer_phase = "answering"
        self.ui.render()
        self.assertIn(words[0], self.screen())

        self.ui.toggle_activity(False)
        self.ui.answer_entry["content"] = " ".join(words)
        self.ui.render()
        self.assertIn(" ".join(words[:13]) + "\n", self.screen())
        self.ui.put_event(("done", " ".join(words), []))
        self.ui.drain_events()
        self.ui.render()
        self.assertEqual(re.findall(r"word\d+", self.screen()), words)

    def test_stream_keeps_position_across_layout_changes_and_completion(self):
        self.ui.answer_entry = self.ui.append("assistant", "")
        self.ui.generating = True
        self.ui.answer_phase = "answering"
        for offset in range(0, len(self.reply), 73):
            self.ui.answer_entry["content"] += self.reply[offset:offset + 73]
            if offset % (73 * 9) == 0:
                self.ui.toggle_activity()
            self.ui.render()
        self.ui.put_event(("done", self.reply, []))
        self.ui.drain_events()
        self.ui.render()
        self.assert_transcript(self.screen())
        self.assertEqual(self.ui.conv["messages"][-1]["content"], self.reply)

    def test_stream_failure_does_not_reappend_partial_answer(self):
        self.ui.answer_entry = self.ui.append("assistant", self.reply)
        self.ui.generating = True
        self.ui.answer_phase = "answering"
        self.ui.render()
        self.ui.put_event(("error", "synthetic stream failure"))
        self.ui.drain_events()
        self.ui.render()
        self.assert_transcript(self.screen())

    def test_terminal_resize_preserves_screen_and_scrollback(self):
        self.ui.activity_visible = False
        self.check_terminal_resize()

    def test_terminal_resize_with_sidebar_preserves_screen_and_scrollback(self):
        self.check_terminal_resize()

    def check_terminal_resize(self):
        self.ui.append("assistant", self.reply)
        self.ui.render()
        self.assert_transcript(self.screen())
        for width, height in ((121, 24), (80, 24), (120, 24), (120, 18), (120, 30), (72, 20)):
            self.tmux("resize-window", "-t", "probe:0", "-x", str(width), "-y", str(height))
            self.size[:] = [width, height]
            self.ui.render()
            with self.subTest(width=width, height=height):
                self.assert_transcript(self.screen())

    def test_stream_footer_changes_preserve_committed_rows(self):
        self.ui.answer_entry = self.ui.append("assistant", "")
        self.ui.generating = True
        self.ui.answer_phase = "answering"
        for offset in range(0, len(self.reply), 73):
            self.ui.answer_entry["content"] += self.reply[offset:offset + 73]
            draft = "/" if offset % (73 * 7) == 0 else ""
            self.ui.input_buffer, self.ui.cursor = draft, len(draft)
            self.ui.render_input_echo()
            self.ui.render()
        self.ui.put_event(("done", self.reply, []))
        self.ui.drain_events()
        self.ui.render()
        self.assert_transcript(self.screen())

    def test_completion_while_history_overlay_open_reaches_main_screen_once(self):
        self.ui.answer_entry = self.ui.append("assistant", self.reply[:3000])
        self.ui.generating = True
        self.ui.answer_phase = "answering"
        self.ui.render()
        self.screen()
        self.ui.open_overlay("Synthetic history", "Saved reply text")
        self.ui.render()
        self.ui.answer_entry["content"] = self.reply
        self.ui.put_event(("done", self.reply, []))
        self.ui.drain_events()
        self.ui.render()
        self.ui.close_overlay()
        self.ui.render()
        self.assert_transcript(self.screen())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--replay":
        replay_child(pathlib.Path(sys.argv[2]))
    else:
        unittest.main()
