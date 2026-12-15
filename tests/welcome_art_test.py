"""Bind production Braille frames and cache behavior to the approved v4 handoff."""

import hashlib
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motoko_core import welcome_art as art


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ready(cache, width, height, closed, mode):
    while (portrait := cache.get(width, height, closed, mode)) is None:
        pass
    return portrait


class PortraitTests(unittest.TestCase):
    def test_exact_rgba_fields(self):
        self.assertEqual(digest(art.source_pose(False)),
                         "16adc431562dab60d6e98244296af6c86f2a4b6730baae813ff3ffdd8636ece0")
        self.assertEqual(digest(art.source_pose(True)),
                         "911ad49d6d153174e7a74d9e01ac53572b8f8fef2ad3a828dfcf93ec1250271b")

    def test_approved_glyphs_and_foreground_colors(self):
        # Digests of newline-joined ansi_lines(frame(...), mode) from the
        # SHA256-identified original, including its contrast and blank cutouts.
        golden = [
            (72, 42, False, "truecolor", "c8c99cdcfd8382c8c743b0ee5b60fc6ca40c3f2185a3350aa37e1a9071fe7acd"),
            (72, 42, False, "256", "e1fc5ff01614817c402f621dee17592c185dd0d0627ddcbc80ef731681c4712f"),
            (72, 42, False, "ansi16", "5757d6514cd0b4006024c08800c8c1579d62182d651763ab4e3e43eda34e280e"),
            (72, 42, False, "none", "8bb997fe829855d2fcc70e33537378b244d0863ec9bda0e382a78577820f98d4"),
            (76, 52, True, "truecolor", "abeaed61510dfb929e6ac14c6efcf3846d04d536b4e11e8bf96be5db0ae06fa4"),
            (98, 65, False, "truecolor", "baaee2134d276c1ca5e505b1fc04c56a1b86cd914ed771a07590480af364f17b"),
        ]
        cache = art.PortraitCache()
        for w, h, closed, mode, expected in golden:
            with self.subTest(w=w, h=h, closed=closed, mode=mode):
                portrait = ready(cache, w, h, closed, mode)
                self.assertEqual(digest("\n".join(portrait.lines).encode()), expected)
                if (w, h) == (72, 42):
                    self.assertEqual(digest("\n".join(portrait.ink).encode()), golden[3][-1])
                self.assertIs(portrait, cache.get(w, h, closed, mode))

    def test_yield_and_cancel_unfinished_repaints(self):
        cache = art.PortraitCache()
        with patch.object(art.time, "monotonic", side_effect=[0, 1, 2, 3]):
            self.assertIsNone(cache.get(72, 42, False, "none"))
            discarded = cache.pending
            self.assertIsNone(cache.get(62, 42, False, "none"))
            self.assertIsNot(cache.pending, discarded)
        cache.cancel()
        self.assertIsNone(cache.pending)
        self.assertFalse(cache.frames)

    def test_pane_geometry_with_actual_header_and_composer(self):
        for columns in (64, 80, 150, 290):
            for aspect in (0.75, 1.6, 2.0, 2.125, 2.5, 4):
                for top, bottom in ((2, 58), (5, 57), (4, 600)):
                    stage = art.layout(columns, top, bottom, aspect)
                    if not stage:
                        continue
                    self.assertGreaterEqual(stage.x, 2)
                    self.assertGreater(stage.y, top)
                    self.assertLess(stage.y + stage.height, bottom)
                    self.assertLessEqual(abs(2 * stage.x + stage.width - columns), 1)
                    self.assertLessEqual(abs(2 * (stage.y - top) + stage.height - (bottom - top)), 1)
                    self.assertLessEqual(abs(stage.height - stage.width / (art.SOURCE_ASPECT * aspect)), 1)
        self.assertIsNone(art.layout(40, 2, 68, 2))
        self.assertIsNone(art.layout(150, 4, 19, 2))
        self.assertIsNone(art.layout(150, 2, 68, float("nan")))
        self.assertGreater(art.layout(150, 2, 68, 2).width, art.layout(80, 2, 68, 2).width)

    def test_terminal_capabilities(self):
        examples = [
            ({"TERM": "linux"}, "ansi16", False),
            ({"TERM": "foot"}, "truecolor", True),
            ({"TERM": "tmux-256color"}, "256", True),
            ({"TERM": "xterm", "COLORTERM": "24bit"}, "truecolor", True),
            ({"TERM": "xterm"}, "ansi16", True),
            ({"TERM": "foot", "NO_COLOR": ""}, "none", True),
        ]
        with patch.object(sys, "stdout") as terminal:
            terminal.isatty.return_value = True
            terminal.encoding = "utf8"
            for env, mode, braille in examples:
                for background in ("0;15", "15;0"):
                    with patch.dict(os.environ, {**env, "COLORFGBG": background}, clear=True):
                        self.assertEqual(art.color_mode(), mode)
                        self.assertEqual(art.braille_supported(), braille)
            terminal.isatty.return_value = False
            self.assertEqual(art.color_mode(), "none")
            terminal.encoding = "ascii"
            self.assertFalse(art.braille_supported())
        self.assertEqual(art.text_mark("none"), "Motoko")
        with patch.dict(os.environ, {"MOTOKO_REDUCED_MOTION": "1"}):
            self.assertTrue(art.reduced_motion())


if __name__ == "__main__":
    unittest.main()
