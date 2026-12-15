"""Pure TUI display helpers for Motoko."""

from __future__ import annotations

from collections import deque
import re
from dataclasses import dataclass
from itertools import groupby

from motoko_core.terminal import (
    ansi_tokens,
    display_width,
    highlight_report_line,
    render_ansi_token_segment,
    split_cells,
    strip_ansi,
    style,
    tui_marker,
    assistant_marker,
    worked_line,
    working_text,
    wrap_ansi_tokens,
    wrap_display_line,
)
from motoko_core.text import human_duration


def microphone_status_line(levels: list[int], width: int, *, block_glyphs: bool = False) -> str:
    if not levels:
        return 'Mic: waiting for samples'[:width]
    ramp = '·▂▃▄▅▆▇█' if block_glyphs else '.:-=+*#@'
    prefix = 'Mic: '
    available = width - len(prefix)
    return prefix + ''.join(ramp[level] for level in levels[-available:]) if available > 0 else prefix[:width]


def activity_display_lines(entries: list[dict], width: int, height: int, *, scroll=0, speech_status="") -> list[str]:
    """Render untrusted model text as plain text; never execute terminal controls."""
    def plain(text):
        return "".join(c for c in strip_ansi(str(text)).replace("\t", "  ")
                       if c.isprintable() or c == "\n")

    def wrap(text, *styles):
        # The content has no ANSI. Wrap once in linear time, then style rows;
        # the generic ANSI wrapper rescans style state for every output line.
        return [style(part, *styles) for line in plain(text).splitlines() or [""]
                for part, _start, _end in split_cells(line, width, word_wrap=True)]

    heading = wrap("Activity" + (" · ↑ reading earlier" if scroll else ""), "turquoise", "bold")
    if speech_status:
        heading += wrap('Speech: ' + speech_status, "pink")[:3]
    if not entries:
        return (heading + [style("Waiting for work", "dim")])[:height]
    latest = entries[-1]
    heading += wrap(latest["title"], "turquoise")[:2]
    available = max(0, height - len(heading))
    rows = []
    for entry in reversed(entries):
        if len(rows) >= available + scroll:
            break
        entry_rows = wrap(entry["title"], "turquoise")
        if entry["text"]:
            entry_rows.append(style("Model reasoning", "dim"))
            entry_rows.extend(wrap(entry["text"]))
        rows = entry_rows + rows
    end = max(available, len(rows) - scroll)
    return (heading + (rows[max(0, end - available):end] if available else []))[:height]


class ActivityView:
    """A bounded, ephemeral reading snapshot independent of ongoing inference.

    Freeze the feed on paging up so stream growth and feed eviction cannot
    move the text under the reader. Returning to the bottom releases it.
    """

    def __init__(self):
        self.entries = None
        self.scroll = 0
        self.width = 32
        self.height = 6

    def follow(self):
        self.entries = None
        self.scroll = 0

    def page(self, entries, direction):
        if direction > 0:
            self.scroll = max(0, self.scroll - max(1, self.height - 3))
            if not self.scroll:
                self.follow()
            return
        if self.entries is None:
            self.entries = [dict(entry) for entry in entries]
        # Count wrapped body rows with the same sanitization as the renderer.
        full = activity_display_lines(self.entries, self.width, 100000)
        maximum = max(0, len(full) - self.height)
        self.scroll = min(maximum, self.scroll + max(1, self.height - 3))
        if not self.scroll:
            self.follow()

    def render(self, entries, width, height, *, speech_status=""):
        self.width, self.height = width, height
        return activity_display_lines(self.entries if self.entries is not None else entries,
                                      width, height, scroll=self.scroll, speech_status=speech_status)


def activity_sidebar_sequence(rows: list[str], *, column: int, height: int, clear=False) -> str:
    """Paint without scrolling or moving the composer's cursor.

    Clear the sidebar before *any* transcript scroll so reasoning cannot be
    appended to terminal scrollback along with completed answer lines.
    """
    parts = ["\0337"]
    for row in range(height):
        parts.append(f"\033[{row + 1};{column}H")
        if not clear:
            parts.append(style("│", "dim") + " " + (rows[row] if row < len(rows) else ""))
        parts.append("\033[K")
    parts.append("\0338")
    return "".join(parts)


def study_status_label_core(study_status: str, index_progress: dict | None, *, progress_formatter) -> str:
    if index_progress:
        return progress_formatter(index_progress)
    phase = study_status
    if phase.startswith("bg-heavy:"):
        return phase
    if "profile" in phase:
        return "bg-heavy: profile(model)"
    if "index" in phase:
        return "bg-heavy: indexing(model)"
    if "catalog-deep" in phase:
        return "bg-light: catalog-deep(cpu)"
    if "catalog-meta" in phase:
        return "bg-light: catalog-meta(cpu)"
    if "catalog" in phase:
        return "bg-light: catalog(cpu)"
    if "planning" in phase:
        return "bg-light: planning(cpu)"
    if "scanning" in phase:
        return "bg-light: scanning(cpu)"
    return f"bg: {phase}"


def status_display_lines(
    *,
    title: str,
    model_badge: str,
    width: int,
    idle_status: str,
    generating: bool,
    maintaining: bool,
    report_running: int,
    report_status: str,
    maintenance_elapsed: int,
    maintenance_phase: str,
    pending_count: int,
    study_running: bool,
    study_elapsed: int,
    study_status: str,
    study_status_label: str,
    study_last_note: str,
    proposal_count: int = 0,
    attention_notice: str = "",
    speech_status: str = "",
    activity_status: str = "",
) -> list[str]:
    text = f"{style(title, 'turquoise', 'bold')}  {style(model_badge, 'dim')}"
    if proposal_count:
        label = f"{proposal_count} memory proposal" + ("s" if proposal_count != 1 else "")
        badge = label if width >= 68 else f"!{proposal_count}"
        text = style(badge + " · F5", "turquoise") + "  " + text
    status_parts = []
    if speech_status:
        status_parts.append(style("Speech: " + speech_status, "turquoise"))
    if activity_status:
        status_parts.append(style("Activity: " + activity_status, "turquoise"))
    if not generating and not maintaining:
        idle_status = str(idle_status or "").strip()
        if idle_status and idle_status != "ready":
            status_parts.append(style(idle_status, "turquoise"))
    if report_running:
        label = report_status or "report"
        count = f" x{report_running}" if report_running > 1 else ""
        status_parts.append(style(f"{label}{count}", "turquoise"))
    if maintaining:
        phase = str(maintenance_phase or "")
        label = "mem: " + phase.removeprefix("memory: ")
        status_parts.append(style(f"{label} {human_duration(maintenance_elapsed)}".rstrip(), "turquoise"))
    if pending_count:
        status_parts.append(style(f"queued:{pending_count}", "yellow"))
    if attention_notice:
        status_parts.append(style(attention_notice, "yellow"))
    if study_running:
        if "last progress" in study_status_label:
            status_parts.append(style(study_status_label, "turquoise"))
        elif study_status_label.startswith("bg-heavy: vectorizing") and " elapsed " in f" {study_status_label} ":
            status_parts.append(style(study_status_label, "turquoise"))
        else:
            status_parts.append(style(f"{study_status_label} {human_duration(study_elapsed)}".rstrip(), "turquoise"))
    elif study_status == "study: off":
        status_parts.append(style("bg: off", "dim"))
    elif study_last_note:
        note = " ".join(str(study_last_note).split())
        note = note[:77] + "..." if len(note) > 80 else note
        status_parts.append(style(f"bg: idle ({note})", "dim"))
    else:
        status_parts.append(style("bg: idle", "dim"))
    if status_parts:
        text += "  " + "  ".join(status_parts)
    return [style(line, "dim") for line in wrap_display_line(text, width)]


def bottom_area_frame(
    *,
    live_lines: list[str],
    dropdown_lines: list[str],
    input_lines: list[str],
    status_lines: list[str],
    input_cursor_row_offset: int,
    input_cursor_col: int,
    width: int,
    height: int,
    truncation_marker: str,
) -> tuple[list[str], int, int]:
    max_live = max(0, height - len(dropdown_lines) - len(input_lines) - len(status_lines) - 2)
    if max_live and len(live_lines) > max_live:
        clipped_live_lines = live_lines
        tail_count = max(0, max_live - 1)
        live_lines = [style(truncation_marker, "dim")]
        if tail_count:
            live_lines.extend(clipped_live_lines[-tail_count:])
    elif not max_live:
        live_lines = []
    lines = []
    lines.extend(live_lines)
    lines.extend(dropdown_lines)
    input_start = len(lines)
    lines.extend(input_lines)
    lines.extend(status_lines)
    lines = lines or [""]
    cursor_row = input_start + input_cursor_row_offset
    cursor_col = min(width, input_cursor_col)
    return lines, cursor_row, cursor_col


class ProposalReview:
    """Transient choices. The snapshot stays immutable until the overlay closes."""

    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.cards = snapshot["cards"]
        self.remaining = list(range(len(self.cards)))
        self.choices = {}
        self.scroll = 0
        self.page = 1

    def navigate(self, key):
        if key in {"up", "down", "pageup", "pagedown"}:
            step = self.page if key.startswith("page") else 1
            self.scroll = max(0, self.scroll + (-step if key in {"up", "pageup"} else step))
            return
        if key in {"u", "U"} and self.choices:
            index, _ = self.choices.popitem()
            self.remaining.insert(0, index)
        elif self.remaining and key in {"left", "right"}:
            if key == "left" and not self.cards[self.remaining[0]]["sources"]:
                return
            self.choices[self.remaining.pop(0)] = key == "left"
        elif self.remaining and key == "\t":
            self.remaining.append(self.remaining.pop(0))
        else:
            return
        self.scroll = 0

    def decisions(self):
        return {self.cards[i]["token"]: approve for i, approve in self.choices.items()}

    def accepts(self, decisions):
        available = {card["token"]: bool(card["sources"]) for card in self.cards}
        return (isinstance(decisions, dict) and 0 < len(decisions) <= len(available)
                and all(type(value) is bool and key in available and (not value or available[key])
                        for key, value in decisions.items()))

    def render(self, width, height):
        def lines(value, *, quote=False):
            # Proposal and source text are data, including any escape sequences.
            safe = "".join(c if c.isprintable() or c == "\n" else ascii(c)[1:-1] for c in value)
            prefix = "│ " if quote else ""
            return [prefix + part for line in safe.split("\n")
                    for part, _, _ in split_cells(line, max(1, width - len(prefix)), word_wrap=True)]

        approved = sum(self.choices.values())
        rejected = len(self.choices) - approved
        header = "Memory proposals" if width >= 32 else "Memory"
        if self.cards:
            header += f" · {len(self.remaining)} pending"
        body = []
        controls = []
        compact = width < 60 or height < 10
        if self.remaining:
            card = self.cards[self.remaining[0]]
            kind = card["kind"].replace("_", " ").capitalize()
            body += [style(s, "turquoise") for s in lines(kind + " · " + self.snapshot["destination"])]
            body += [""] + lines(card["text"], quote=True) + [""]
            if card["sources"]:
                for source in card["sources"]:
                    label = "You wrote (excerpt)" if source["excerpt"] else "You wrote"
                    body += [style(label, "dim")] + lines(source["text"], quote=True) + [""]
                controls.append("← Yes" if compact else "← Approve")
            else:
                body += lines("Source or destination unavailable. Approval disabled.")
            controls.append("→ No" if compact else "→ Reject")
            if len(self.remaining) > 1:
                controls.append("Tab Next")
        elif self.cards:
            body += lines("Ready to apply your choices.") + ["", f"Approve  {approved}", f"Reject   {rejected}"]
        else:
            body += lines("No pending memory proposals in this conversation.")
        footer = []
        if self.choices:
            last = "approval" if next(reversed(self.choices.values())) else "rejection"
            if height >= 10 and width >= 39:
                footer.append(f"U Undo {last}" + (f"  ·  {approved} yes  ·  {rejected} no" if self.remaining else ""))
            else:
                controls.append("U Undo")
            controls.extend(["Enter Apply", "Esc Discard"])
        else:
            controls.append("Esc Close")
        # Wrap between shortcuts so a key and its action always stay together.
        bar = ""
        for control in controls:
            if bar and len(bar) + 3 + len(control) > width:
                footer.append(bar)
                bar = ""
            bar = bar + "   " + control if bar else control
        footer.append(bar)
        footer = footer[:max(0, height - 2)]
        self.page = max(1, height - 1 - len(footer))
        visible, self.scroll = overlay_page_frame(body, self.page, self.scroll)
        if len(body) > self.page:
            header += " · ↑↓ Scroll" if len(header) + 12 <= width else " ↑↓"
        return ([style(header[:width], "turquoise", "bold")] + visible
                + [style(s, "turquoise") for s in footer])[:height]


def overlay_display_lines(title: str, body_lines: list[str], width: int) -> list[str]:
    rows = []
    rows.extend(wrap_display_line(style(title or "help", "purple", "bold") + style("  Enter/Esc closes", "dim"), width))
    rows.append("")
    for raw in body_lines or []:
        if raw.startswith("error "):
            text = style(raw, "red")
        elif raw.endswith(":") and not raw.startswith(" "):
            text = style(raw, "turquoise", "bold")
        elif raw.startswith("  /") or raw.startswith("  motoko"):
            command, sep, rest = raw.strip().partition("  ")
            text = "  " + style(command, "turquoise", "bold") + (sep + style(rest, "dim") if sep else "")
        else:
            text = highlight_report_line(raw)
        rows.extend(wrap_display_line(text, width))
    return rows or [""]


def overlay_page_frame(body_lines: list[str], height: int, scroll: int) -> tuple[list[str], int]:
    height = max(1, height)
    max_scroll = max(0, len(body_lines) - height)
    scroll = min(max(0, scroll), max_scroll)
    visible = body_lines[scroll : scroll + height]
    rows = visible + [""] * max(0, height - len(visible))
    return rows[:height], scroll


def overlay_page_sequence(rows: list[str], height: int) -> str:
    height = max(1, height)
    visible_rows = rows[:height] + [""] * max(0, height - len(rows))
    return "\033[H" + "\n".join(f"{row}\033[K" for row in visible_rows[:height]) + "\033[J\033[?25h"


def dropdown_display_lines(
    options: list[dict],
    selected_index: int,
    width: int,
    *,
    max_rows: int = 8,
) -> list[str]:
    if not options:
        return []
    max_rows = min(max_rows, len(options))
    start = min(
        max(0, selected_index - max_rows + 1),
        max(0, len(options) - max_rows),
    )
    visible_options = options[start : start + max_rows]
    rows = []
    for offset, option in enumerate(visible_options):
        idx = start + offset
        marker = ">" if idx == selected_index else " "
        label = strip_ansi(str(option.get("label", "")))
        description = strip_ansi(str(option.get("description", "")))
        text = f" {marker} {label}"
        if description:
            remaining = max(0, width - len(strip_ansi(text)) - 3)
            text += "  " + description[:remaining]
        if idx == selected_index:
            rows.append(style(text[:width], "bold", "purple"))
        else:
            rows.append(text[:width])
    return rows


@dataclass
class TranscriptLine:
    key: tuple[int, int]
    tokens: list[tuple[str, str, int]]
    indent: str
    word_wrap: bool

    def wrap(self, width: int, prefix: str, start: int = 0, stop: int | None = None) -> list[str]:
        spans = wrap_ansi_tokens(self.tokens, width - len(self.indent), word_wrap=self.word_wrap,
                                 start=start, stop=stop)
        return [TranscriptRow(self, prefix if i == 0 else self.indent, left, right)
                for i, (left, right) in enumerate(spans)]


class TranscriptRow(str):
    """A rendered row with its span in the styled, explicitly delimited source line."""

    def __new__(cls, source: TranscriptLine, prefix: str, start: int, stop: int):
        row = super().__new__(cls, prefix + render_ansi_token_segment(source.tokens, start, stop))
        row.source = source
        row.prefix = prefix
        row.start = start
        row.stop = stop
        return row


def reflow_transcript_rows(rows: list[str], width: int) -> list[str]:
    result = []
    for key, group in groupby(rows, key=lambda row: row.source.key if isinstance(row, TranscriptRow) else None):
        if key is None:
            result.extend(part for row in group for part in wrap_display_line(row, width))
        else:
            parts = list(group)
            first, last = parts[0], parts[-1]
            result.extend(last.source.wrap(width, first.prefix, first.start, last.stop))
    return result


def message_display_lines(
    entry: dict,
    width: int,
    *,
    assistant_color: str,
    selected: bool = False,
    active_answer: bool = False,
    answer_phase: str = "",
    answer_phase_elapsed: float = 0.0,
    answer_reasoning: str = "",
    reflow: bool = False,
) -> list[str]:
    lines = []
    code = False
    role = entry.get("role", "?")
    content = strip_ansi(str(entry.get("content", "")))
    content = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", content.replace("\r\n", "\n")).expandtabs(4)
    if active_answer:
        lines.append(
            assistant_marker(assistant_color, active=True, selected=selected)
            + working_text(answer_phase, answer_phase_elapsed, answer_reasoning)
        )
        lines.append("")
    if role == "worked":
        return [worked_line(str(content), width), ""]
    if role == "banner":
        return wrap_display_line(style(str(content), "turquoise", "bold"), width) + [""]
    if active_answer and not content:
        return lines
    if role == "user":
        prefix = style("> ", "white" if selected else "turquoise", "bold")
    elif role == "assistant":
        prefix = assistant_marker(assistant_color, selected=selected)
    elif role == "queued":
        prefix = style("queued ", "yellow", "bold")
    elif role == "error":
        prefix = style("error ", "red", "bold")
    elif role == "summary":
        prefix = style("summary ", "magenta", "bold")
    else:
        prefix = tui_marker("yellow")
    body_width = width - len(strip_ansi(prefix))
    indent = " " * len(strip_ansi(prefix))
    for index, raw_line in enumerate(content.splitlines() or [""]):
        word_wrap = True
        if role == "error":
            raw_line = style(raw_line, "red")
        elif raw_line.startswith("```"):
            code = not code
            raw_line = style(raw_line, "magenta")
            word_wrap = False
        elif code:
            raw_line = style(raw_line, "green")
            word_wrap = False
        elif role == "system":
            raw_line = highlight_report_line(raw_line)
        elif raw_line.startswith(("/", "motoko ")):
            raw_line = style(raw_line, "turquoise")
        elif raw_line.startswith(("- ", "* ", "  /", "  motoko")):
            raw_line = style(raw_line, "dim")
        margin = prefix if index == 0 else indent
        if reflow and body_width > 4:
            source = TranscriptLine((id(entry), index), ansi_tokens(raw_line), indent, word_wrap)
            lines.extend(source.wrap(width, margin))
        else:
            parts = wrap_display_line(raw_line, body_width, word_wrap=word_wrap)
            lines.extend((margin if i == 0 else indent) + line for i, line in enumerate(parts))
    lines.append("")
    return lines or [""]


def live_answer_display_lines(
    entry: dict | None,
    width: int,
    *,
    assistant_color: str,
    answer_phase: str,
    answer_phase_elapsed: float,
    answer_reasoning: str = "",
) -> list[str]:
    if entry is None:
        return []
    return message_display_lines(
        entry,
        width,
        assistant_color=assistant_color,
        active_answer=True,
        answer_phase=answer_phase,
        answer_phase_elapsed=answer_phase_elapsed,
        answer_reasoning=answer_reasoning,
    )


def bottom_clear_sequence(rendered_rows: int, cursor_row_offset: int) -> str:
    if rendered_rows <= 0:
        return ""
    offset = min(rendered_rows - 1, max(0, cursor_row_offset))
    sequence = ""
    if offset > 0:
        sequence += f"\033[{offset}A"
    sequence += "\r\033[J"
    return sequence


def lines_at_cursor_sequence(lines: list[str]) -> str:
    if not lines:
        return ""
    parts = []
    for idx, line in enumerate(lines):
        parts.append(f"\r{line}\033[K")
        if idx + 1 < len(lines):
            parts.append("\n")
    return "".join(parts)


def transcript_append_sequence(lines: list[str], *, height: int, reserved_rows: int) -> str:
    """Append committed chat rows through the normal top scroll region.

    The prompt/status frame is anchored at the bottom of the terminal.  New
    transcript rows should still behave like ordinary terminal output, so they
    are written at the bottom of the scrollable region above that frame instead
    of at the prompt cursor position.
    """

    if not lines:
        return ""
    height = max(1, int(height or 1))
    reserved_rows = max(1, min(height - 1, int(reserved_rows or 1))) if height > 1 else 0
    scroll_bottom = max(1, height - reserved_rows)
    parts = [f"\033[1;{scroll_bottom}r", f"\033[{scroll_bottom};1H"]
    for line in lines:
        parts.append(f"\r{line}\033[K\n")
    parts.append("\033[r")
    return "".join(parts)


class FullscreenTranscript:
    """Project current UI messages into a pane, including ephemeral notices.

    Page Up has a separate, canonical source. Here a scroll offset counts rows
    back from live output. Cache wrapped text only for messages in this window.
    """

    def __init__(self):
        self.offset = 0
        self.blocks = {}
        self.banner = None
        self.preview = None
        self.preview_seen = set()

    def window(self, messages, width, capacity, layout_key, format_lines, prompt=None):
        if capacity <= 0:
            return [], set()
        skip = self.offset
        remaining = capacity
        visible = deque()
        cache = {}
        rendered = set()
        for entry in reversed(messages):
            if entry.get("role") == "banner":
                self.banner = entry
                continue
            if remaining <= 0:
                break
            ident = id(entry)
            key = (width, layout_key, entry.get("role"), entry.get("content"))
            old = self.blocks.get(ident)
            lines = old[1] if old and old[0] == key else format_lines(entry, width)
            end = max(0, len(lines) - skip)
            skip = max(0, skip - len(lines))
            if not end:
                continue
            start = max(0, end - remaining)
            visible.appendleft(lines[start:end])
            cache[ident] = (key, lines)
            remaining -= end - start
            if entry is prompt:
                # A confirmation may span several screens. Accept the reply
                # only once every row of its preview has been presented.
                preview = (ident, key)
                if preview != self.preview:
                    self.preview, self.preview_seen = preview, set()
                self.preview_seen.update(range(start, end))
                if len(self.preview_seen) == len(lines):
                    rendered.add(ident)
            else:
                rendered.add(ident)
        if remaining and self.offset:
            self.offset = max(0, self.offset - skip - remaining)
            return self.window(messages, width, capacity, layout_key, format_lines, prompt)
        self.blocks = cache
        return [line for block in visible for line in block], rendered


class TranscriptViewport:
    """Track emitted terminal rows independently of the conversation text.

    Rebuilding a viewport from the whole conversation after widening pulls old
    text back out of scrollback. Reflow only the source spans of visible rows
    and keep explicit line breaks. A bounded terminal tail mirrors
    native resizing, which can move rows across the scrollback boundary. The
    last row is the append cursor's empty row, distinct from a message's
    trailing paragraph separator. This state is display-only and never saved.
    """

    def __init__(self):
        self.layout = None
        self.rows: list[str] = []
        self.terminal_width = 0
        self.footer: list[str] = []
        self.footer_cursor_row = 0
        self.sidebar = None
        self.history: deque[tuple[str, bool]] = deque(maxlen=2048)

    def configure(self, width: int, height: int, reserved_rows: int, *, terminal_width: int) -> str:
        layout = (width, height, reserved_rows)
        if self.layout == layout and self.terminal_width == terminal_width:
            return ""
        capacity = max(1, height - reserved_rows)
        if self.layout is None:
            self.layout = layout
            self.terminal_width = terminal_width
            self.rows = [""] * capacity
            return ""
        old_width, old_height, _reserved = self.layout
        rows = self.rows
        physical_resize = (terminal_width, height) != (self.terminal_width, old_height)
        if physical_resize:
            # A physical resize already reflows native terminal rows, moving
            # the viewport boundary. Mirror that move before any app reflow.
            # The bounded tail is used only here, never for sidebar widening.
            logical = []
            continued = False
            screen_rows = list(self.rows)
            if self.sidebar is not None:
                column, sidebar_rows = self.sidebar
                for index, row in enumerate(screen_rows):
                    sidebar_text = sidebar_rows[index] if index < len(sidebar_rows) else ""
                    occupied = column - 1 + 2 + display_width(sidebar_text)
                    # Native wrapping includes sidebar cells. Retain their
                    # width, never their transient reasoning, in this cache.
                    screen_rows[index] += " " * max(0, occupied - display_width(row))
            records = [(row, wraps, None) for row, wraps in self.history]
            records.extend((row, False, original) for row, original in zip(screen_rows, self.rows))
            for row, wraps, original in records:
                if continued:
                    logical[-1] = (logical[-1][0] + row, None)
                else:
                    logical.append((row, original))
                continued = wraps
            projected = []
            for row, original in logical:
                parts = wrap_display_line(row, terminal_width, word_wrap=False)
                for index, part in enumerate(parts):
                    wraps = index < len(parts) - 1
                    if wraps:
                        part += " " * max(0, terminal_width - display_width(part))
                    projected.append((part, wraps, original if index == 0 else None))
            discarded = min(max(0, old_height - height), max(0, len(self.footer) - self.footer_cursor_row - 1))
            footer = self.footer[:len(self.footer) - discarded]
            footer_rows = sum(len(wrap_display_line(row, terminal_width, word_wrap=False)) for row in footer)
            native_capacity = max(1, height - footer_rows)
            self.history.clear()
            self.history.extend((row, wraps) for row, wraps, _ in projected[:-native_capacity])
            rows = []
            continued = False
            for row, wraps, original in projected[-native_capacity:]:
                if continued:
                    if not isinstance(rows[-1], TranscriptRow):
                        rows[-1] += row
                else:
                    rows.append(original if isinstance(original, TranscriptRow) else row)
                continued = wraps
            rows = [row if isinstance(row, TranscriptRow) else row.rstrip() for row in rows]
        self.terminal_width = terminal_width
        if width != old_width or physical_resize:
            rows = reflow_transcript_rows(rows, width)
        rows = [""] * max(0, capacity - len(rows)) + rows
        self.layout = layout
        self.history.extend((str(row), False) for row in rows[:-capacity])
        self.rows = rows[-capacity:]
        # Paint the first screenful, then scroll any overflow exactly once.
        # This also preserves rows displaced by a growing composer/sidebar.
        first = rows[:capacity - 1] + [""]
        # Erase each row before painting to reset native wrapping flags. A
        # whole-screen erase at home makes tmux save the old screen to history.
        sequence = "".join(f"\033[{i + 1};1H\033[2K{row}" for i, row in enumerate(first))
        sequence += transcript_append_sequence(rows[capacity - 1:-1], height=height, reserved_rows=reserved_rows)
        return sequence

    def append(self, rows: list[str]) -> str:
        width, height, reserved_rows = self.layout
        capacity = max(1, height - reserved_rows)
        visible = self.rows[:-1]
        repaint = ""
        last = visible[-1] if visible else None
        first = rows[0] if rows else None
        # A streamed batch can continue the last visible logical line. Fill
        # that row before scrolling new rows, especially after widening.
        if (isinstance(last, TranscriptRow) and isinstance(first, TranscriptRow)
                and last.source.key == first.source.key and last.stop == first.start):
            updated, *rows = reflow_transcript_rows([last, *rows], width)
            if updated != last:
                repaint = f"\033[{capacity - 1};1H\033[2K{updated}"
            visible[-1] = updated
        else:
            rows = reflow_transcript_rows(rows, width)
        combined = visible + rows + [""]
        self.history.extend((str(row), False) for row in combined[:-capacity])
        self.rows = combined[-capacity:]
        return repaint + transcript_append_sequence(rows, height=height, reserved_rows=reserved_rows)


def bottom_area_absolute_sequence(
    lines: list[str],
    *,
    width: int,
    cursor_row: int,
    cursor_col: int,
    height: int,
    previous_lines: tuple[str, ...] = (),
) -> str:
    """Paint changed footer rows within the space to the left of Activity."""
    if not lines:
        return ""
    height = max(1, height)
    visible_rows = lines[:height]
    frame_start = max(1, height - len(visible_rows) + 1)
    target_row = min(height, frame_start + max(0, min(cursor_row, len(visible_rows) - 1)))
    target_col = max(1, int(cursor_col or 1))
    parts = []
    for idx, line in enumerate(visible_rows):
        if idx < len(previous_lines) and line == previous_lines[idx]:
            continue
        parts.append(f"\033[{frame_start + idx};1H{line}")
        remaining = width - display_width(line)
        if remaining > 0:
            parts.append(f"\033[{remaining}X")
    parts.append(f"\033[{target_row};{target_col}H\033[?25h")
    return "".join(parts)
