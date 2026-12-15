"""Terminal-only presentation of the approved v4 startup portrait."""

from __future__ import annotations

import base64
import math
import os
import sys
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache

from .terminal import color_enabled

ART_WIDTH, ART_HEIGHT = 468, 642
SOURCE_ASPECT = 934 / 1282
DOTS = ((0, 0, 1), (0, 1, 8), (1, 0, 2), (1, 1, 16),
        (2, 0, 4), (2, 1, 32), (3, 0, 64), (3, 1, 128))
RESET_FOREGROUND = "\033[39m"
COLOR_CUBE = (0, 95, 135, 175, 215, 255)
CUBE_INDEX = tuple(min(range(6), key=lambda j: abs(COLOR_CUBE[j] - value))
                   for value in range(256))


@dataclass(frozen=True)
class Stage:
    x: int
    y: int
    width: int
    height: int


def layout(columns: int, top: int, bottom: int, cell_aspect: float) -> Stage | None:
    """Fit in the supplied free rows [top, bottom), leaving a quiet gutter."""
    if top < 0 or not 0.75 <= cell_aspect <= 4:
        return None
    ratio = SOURCE_ASPECT * cell_aspect
    available_rows = bottom - top - 2
    width = min(128, columns - 4, math.floor(available_rows * ratio))
    if width < 58:
        return None
    height = round(width / ratio)
    if height > 160:
        height = 160
        width = math.floor(height * ratio)
    return Stage((columns - width) // 2, top + (bottom - top - height) // 2, width, height)


def color_mode() -> str:
    if not color_enabled():
        return "none"
    term = os.environ.get("TERM", "").lower()
    if term == "linux":
        return "ansi16"
    if os.environ.get("COLORTERM", "").lower() in {"truecolor", "24bit"} or term in {"foot", "foot-direct"}:
        return "truecolor"
    if "256color" in term:
        return "256"
    return "ansi16" if term else "none"


def braille_supported() -> bool:
    if os.environ.get("TERM") in {"linux", "dumb"}:
        return False
    try:
        "⣿".encode(getattr(sys.stdout, "encoding", None) or "ascii")
    except (UnicodeError, LookupError):
        return False
    return True


def reduced_motion() -> bool:
    return os.environ.get("MOTOKO_REDUCED_MOTION", "").lower() in {"1", "yes", "true", "on"}


def cell_aspect_override() -> float | None:
    """Documented operator override for cell height / cell width."""
    raw = os.environ.get("MOTOKO_TUI_CELL_ASPECT", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if 0.75 <= value <= 4 else None


def text_mark(mode: str) -> str:
    return "Motoko" if mode == "none" else "\033[34mMotoko" + RESET_FOREGROUND


@lru_cache(maxsize=2)
def source_pose(closed: bool) -> bytes:
    from .welcome_art_data import ART_CLOSED, ART_OPEN

    pixels = zlib.decompress(base64.b64decode(ART_CLOSED if closed else ART_OPEN))
    if len(pixels) != ART_WIDTH * ART_HEIGHT * 4:
        raise ValueError("invalid portrait source")
    return pixels


def _axis_weights(source: int, target: int):
    """Fraction of each target sample contributed by intersecting source pixels."""
    scale = source / target
    for index in range(target):
        low, high = index * scale, (index + 1) * scale
        yield [(pixel, (min(high, pixel + 1) - max(low, pixel)) / scale)
               for pixel in range(math.floor(low), min(source, math.ceil(high)))
               if min(high, pixel + 1) > max(low, pixel)]


def _horizontal_row(pixels, weights_by_x, sy):
    row = []
    start = sy * ART_WIDTH * 4
    for weights in weights_by_x:
        red = green = blue = alpha = 0.0
        for sx, weight in weights:
            i = start + sx * 4
            coverage = pixels[i + 3] / 255
            red += pixels[i] * coverage * weight
            green += pixels[i + 1] * coverage * weight
            blue += pixels[i + 2] * coverage * weight
            alpha += pixels[i + 3] * weight
        row.append((red, green, blue, alpha))
    return row


@lru_cache(maxsize=8192)
def _foreground(red, green, blue, mode):
    if mode == "truecolor":
        return f"\033[38;2;{red};{green};{blue}m"
    if mode == "256":
        index = 16 + 36 * CUBE_INDEX[red] + 6 * CUBE_INDEX[green] + CUBE_INDEX[blue]
        return f"\033[38;5;{index}m"
    return "\033[34m" if mode == "ansi16" else ""


def _encode_line(samples, width, mode):
    ink = []
    styled = []
    previous = None
    for x in range(width):
        red = green = blue = 0.0
        bits = occupied = 0
        for dy, dx, bit in DOTS:
            r, g, b, alpha = samples[dy][x * 2 + dx]
            if alpha >= 128:
                inv = 255.0 / alpha
                red += r * inv
                green += g * inv
                blue += b * inv
                bits |= bit
                occupied += 1
        glyph = chr(0x2800 + bits) if bits else " "
        if occupied and mode != "none":
            rgb = (max(0, min(255, round(value / occupied))) for value in (red, green, blue))
            code = _foreground(*rgb, mode)
            if code != previous:
                styled.append(code)
                previous = code
        ink.append(glyph)
        styled.append(glyph)
    if mode != "none":
        styled.append(RESET_FOREGROUND)
    return "".join(ink), "".join(styled)


@dataclass(frozen=True)
class Portrait:
    lines: tuple[str, ...]
    ink: tuple[str, ...]


def _prepare(width, height, closed, mode):
    """Incrementally area-filter one source scanline at a time.

    Adjacent output rows share at most one horizontal boundary row. Keep that
    row and four dot rows for Braille encoding, rather than two full grids.
    """
    if not 1 <= width <= 160 or not 1 <= height <= 160:
        raise ValueError("portrait dimensions out of bounds")
    pixels = source_pose(closed)
    yield
    dot_width = width * 2
    weights_by_x = list(_axis_weights(ART_WIDTH, dot_width))
    ink = []
    styled = []
    samples = []
    last_sy = -1
    for weights in _axis_weights(ART_HEIGHT, height * 4):
        dot_row = [[0.0, 0.0, 0.0, 0.0] for _ in range(dot_width)]
        for sy, weight in weights:
            if sy != last_sy:
                horizontal = _horizontal_row(pixels, weights_by_x, sy)
                last_sy = sy
            for target, (r, g, b, a) in zip(dot_row, horizontal):
                target[0] += r * weight
                target[1] += g * weight
                target[2] += b * weight
                target[3] += a * weight
            yield
        samples.append(dot_row)
        if len(samples) == 4:
            plain, line = _encode_line(samples, width, mode)
            ink.append(plain)
            styled.append(line)
            samples.clear()
    return Portrait(tuple(styled), tuple(ink))


class PortraitCache:
    """One interruptible preparation and at most eight completed frames per UI."""

    def __init__(self):
        self.frames = OrderedDict()
        self.pending = None
        self.key = None

    def cancel(self):
        self.pending = self.key = None

    def get(self, width: int, height: int, closed: bool, mode: str) -> Portrait | None:
        """Return a frame, or yield to input after a small preparation slice."""
        key = width, height, closed, mode
        if key in self.frames:
            self.frames.move_to_end(key)
            return self.frames[key]
        if key != self.key:
            self.key = key
            self.pending = _prepare(*key)
        until = time.monotonic() + 0.005
        try:
            while True:
                next(self.pending)
                if time.monotonic() >= until:
                    return None
        except StopIteration as done:
            self.cancel()
            self.frames[key] = done.value
            if len(self.frames) > 8:
                self.frames.popitem(last=False)
            return done.value
