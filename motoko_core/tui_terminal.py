"""Motoko's shared terminal interface, independent of local or remote state.

The local engine and authenticated remote backend supply capabilities and data;
this class owns the same composer, transcript layout, markers and key handling.
It never imports configuration, native storage, model routes or filesystem tools.
"""
from __future__ import annotations
import collections
import os
import shutil
import time
from .input_edit import (move_word_left as edit_move_word_left, move_word_right as edit_move_word_right,
                         delete_word_left as edit_delete_word_left, previous_history_entry, next_history_entry)
from .paste import (Paste, PasteBurst, LARGE_PASTE_CHAR_THRESHOLD, MousePress, CellSize,
                    normalize_paste, folded_paste_display)
from .terminal import fixed_prompt_input_display
from .version import APP_VERSION, startup_banner
from .tui_render import (
    FullscreenTranscript, TranscriptViewport, bottom_area_absolute_sequence as render_bottom_area_absolute_sequence,
    bottom_area_frame as render_bottom_area_frame, bottom_clear_sequence as render_bottom_clear_sequence,
    lines_at_cursor_sequence as render_lines_at_cursor_sequence, message_display_lines as render_message_display_lines,
    dropdown_display_lines, overlay_display_lines,
)

ACTIVITY_NAVIGATION_KEYS = {"alt-pageup", "alt-pagedown", "alt-end"}


class MotokoTerminal:
    @property
    def input_buffer(self) -> str:
        return self._input_buffer


    @input_buffer.setter
    def input_buffer(self, text: str) -> None:
        self.draft_revision = getattr(self, "draft_revision", 0) + 1
        self._input_buffer = text
        # Whole-draft replacements (history, completion, reset) drop metadata.
        self.voice_draft_offer = None
        self.pasted_spans: list[tuple[int, int]] = []


    def replace_input(self, start: int, end: int, text: str, *, fold: bool = False) -> str:
        spans = getattr(self, "pasted_spans", [])
        for left, right in spans:
            if start < right and end > left:
                start, end = min(start, left), max(end, right)
        previous = self.input_buffer
        killed = previous[start:end]
        shift = len(text) - (end - start)
        kept = [
            (left, right) if right <= start else (left + shift, right + shift)
            for left, right in spans if right <= start or left >= end
        ]
        if fold and len(text) > LARGE_PASTE_CHAR_THRESHOLD:
            kept.append((start, start + len(text)))
        offer = getattr(self, "voice_draft_offer", None)
        self.input_buffer = previous[:start] + text + previous[end:]
        if self.input_buffer and (start > 0 or end < len(previous)):
            self.voice_draft_offer = offer
        self.pasted_spans = sorted(kept)
        self.cursor = start + len(text)
        self.dropdown_index = 0
        self.dirty = True
        return killed


    def move_input_cursor(self, target: int) -> None:
        target = max(0, min(target, len(self.input_buffer)))
        for start, end in getattr(self, "pasted_spans", []):
            if start < target < end:
                target = start if target < self.cursor else end
                break
        self.cursor = target
        self.dirty = True


    def handle_paste(self, paste: Paste) -> None:
        # An overlay owns navigation keys, but a paste still belongs in the draft.
        if self.overlay_lines is not None:
            self.close_overlay()
        self.replace_input(
            max(0, self.cursor - paste.replace_previous), self.cursor,
            normalize_paste(paste.text), fold=True,
        )


    def dispatch_terminal_input(self, key: str | Paste) -> None:
        echoed = getattr(self, "terminal_echoed", collections.deque(maxlen=2))
        self.terminal_echoed = echoed
        if isinstance(key, Paste):
            if key.replace_previous:
                # Overlay shortcuts may have consumed the burst's first keys.
                # Replace only characters that actually reached the draft.
                key = Paste(key.text, sum(list(echoed)[-key.replace_previous:]))
            echoed.clear()
            self.handle_paste(key)
        elif key == "paste-start":
            echoed.clear()
            self.dirty = True
        else:
            old_cursor = self.cursor
            old_length = len(self.input_buffer)
            self.handle_key(key)
            if len(key) == 1 and key >= " " and not "\x7f" <= key <= "\x9f":
                echoed.append(self.cursor == old_cursor + 1 and len(self.input_buffer) == old_length + 1)
            else:
                echoed.clear()


    def handle_terminal_key(self, key: str | Paste | MousePress | CellSize) -> None:
        if not hasattr(self, "paste_burst"):
            self.paste_burst = PasteBurst()
        # Incomplete escape/paste bytes are not keyboard input.
        if key == "input-pending":
            return
        if key == "\x1a" and getattr(self, "terminal_modes_active", False):
            self.terminal_suspend_requested = True
            return
        # Reports are terminal controls, never composer text. Route them before
        # the paste burst so a click or size reply cannot become a draft.
        if isinstance(key, MousePress):
            self.welcome_click(key.x, key.y)
            return
        if isinstance(key, CellSize):
            self.apply_cell_size(key)
            return
        if key == "focus-out":
            self.welcome_focused = False
            self.hide_welcome()
            self.dirty = True
            return
        if key == "focus-in":
            self.welcome_focused = True
            self.dirty = True
            return
        # A display-only toggle must not preempt background inference or reset
        # its idle timer, including when the F6 escape sequence is fragmented.
        display_only = key in ACTIVITY_NAVIGATION_KEYS or key in {
            "ctrl-pageup", "ctrl-pagedown", "f6", "shift-up", "shift-down",
        }
        display_only = display_only or getattr(self, "message_menu", None) is not None or (
            key == "/" and getattr(self, "selected_message", None) is not None)
        if not display_only:
            self.last_input_at = time.monotonic()
            self.preempt_automatic_study_for_input()
        for event in self.paste_burst.feed(key, time.monotonic()):
            self.dispatch_terminal_input(event)


    def flush_pending_paste(self) -> bool:
        burst = getattr(self, "paste_burst", None)
        events = burst.flush(time.monotonic()) if burst is not None else []
        for event in events:
            self.dispatch_terminal_input(event)
        return bool(events)


    def handle_key(self, key: str) -> None:
        if key == "f7":
            self.handle_voice_command("playback")
            return
        if key == "f11" and getattr(self, "voice_pending", None):
            self.handle_voice_command("insert")
            return
        if key == "f12" and getattr(self, "voice_undo", None):
            self.handle_voice_command("undo")
            return
        if key == "f6":
            self.toggle_activity()
            return
        if key in ACTIVITY_NAVIGATION_KEYS:
            if getattr(self, "activity_visible", False) and self.overlay_lines is None:
                view = self.get_activity_view()
                if key == "alt-end":
                    view.follow()
                else:
                    entries = self.activity_snapshot()[1]
                    view.page(entries, -1 if key == "alt-pageup" else 1)
                self.activity_render_key = None
                self.bottom_frame_key = None
                self.dirty = True
            return
        if key == "\x03":
            if self.generating or self.pending_prompts or self.command_work_running():
                self.stop_active_answer()
                return
            self.stop_startup_discovery()
            self.close_for_exit()
            self.running = False
            return
        if key == "\x04":  # Ctrl+D
            if self.input_buffer and self.cursor < len(self.input_buffer):
                self.replace_input(self.cursor, self.cursor + 1, "")
            elif not self.input_buffer:
                self.stop_startup_discovery()
                self.close_for_exit()
                self.running = False
            return
        review = getattr(self, "proposal_review", None)
        if review is not None:
            if key in {"escape", "q", "Q", "f5"}:
                self.close_overlay()
            elif key in {"\r", "\n"}:
                decisions = review.decisions()
                if decisions:
                    self.request_memory_proposals(decisions)
                else:
                    self.close_overlay()
            else:
                review.navigate(key)
            self.dirty = True
            return
        if key == "f5" and self.overlay_lines is None and self.backend.command_rows is None:
            self.handle_command("/memory proposals")
            return
        if hasattr(self, "handle_selected_key") and self.handle_selected_key(key):
            return
        if self.overlay_lines is not None:
            if key in {"escape", "q", "Q", "\r", "\n"}:
                self.close_overlay()
                return
            if getattr(self, "history_browser", None) is not None:
                if key == "end":
                    self.close_overlay()
                elif key in {"up", "down", "pageup", "pagedown"}:
                    step = max(1, self.terminal_size().lines - 5) if key in {"pageup", "pagedown"} else 1
                    self.history_browser_delta += -step if key in {"up", "pageup"} else step
                    self.dirty = True
                return
            if key == "up":
                self.overlay_scroll = max(0, self.overlay_scroll - 1)
                self.dirty = True
                return
            if key == "down":
                self.overlay_scroll += 1
                self.dirty = True
                return
            if key == "pageup":
                self.overlay_scroll = max(0, self.overlay_scroll - 8)
                self.dirty = True
                return
            if key == "pagedown":
                self.overlay_scroll += 8
                self.dirty = True
                return
            return
        if key in {"\r", "\n"}:
            self.handle_enter()
            return
        if key == "newline":  # Alt+Enter
            self.replace_input(self.cursor, self.cursor, "\n")
            return
        if key == "\x0f":  # Ctrl+O: inspect/edit a folded paste at the cursor
            for span in reversed(getattr(self, "pasted_spans", [])):
                if span[0] <= self.cursor <= span[1]:
                    self.pasted_spans.remove(span)
                    break
            self.dirty = True
            return
        if key in {"\x7f", "\b"}:
            if self.cursor > 0:
                self.replace_input(self.cursor - 1, self.cursor, "")
            return
        if key == "\x15":  # Ctrl+U
            self.kill_ring = self.replace_input(0, self.cursor, "")
            return
        if key == "\x17":  # Ctrl+W
            self.delete_word_left()
            return
        if key == "\x0b":  # Ctrl+K
            self.kill_ring = self.replace_input(self.cursor, len(self.input_buffer), "")
            return
        if key == "\x19":  # Ctrl+Y
            if self.kill_ring:
                self.replace_input(self.cursor, self.cursor, self.kill_ring, fold=True)
            return
        if key == "\x01":  # Ctrl+A
            self.cursor = 0
            self.dirty = True
            return
        if key == "\x05":  # Ctrl+E
            self.cursor = len(self.input_buffer)
            self.dirty = True
            return
        if key == "\x02":  # Ctrl+B
            self.move_input_cursor(self.cursor - 1)
            return
        if key == "\x06":  # Ctrl+F
            self.move_input_cursor(self.cursor + 1)
            return
        if key in {"\x10", "\x12"}:  # Ctrl+P / Ctrl+R
            if self.dropdown_options():
                self.dropdown_index = max(0, self.dropdown_index - 1)
            else:
                self.history_up()
            self.dirty = True
            return
        if key == "\x0e":  # Ctrl+N
            if self.dropdown_options():
                self.dropdown_index = min(len(self.dropdown_options()) - 1, self.dropdown_index + 1)
            else:
                self.history_down()
            self.dirty = True
            return
        if key == "\x0c":
            self.bottom_frame_key = None
            self.activity_render_key = None
            self.dirty = True
            return
        if key == "left":
            self.move_input_cursor(self.cursor - 1)
            return
        if key == "right":
            self.move_input_cursor(self.cursor + 1)
            return
        if key == "word-left":
            self.move_word_left()
            self.dirty = True
            return
        if key == "word-right":
            self.move_word_right()
            self.dirty = True
            return
        if key == "word-backspace":
            self.delete_word_left()
            return
        if key == "home":
            self.cursor = 0
            self.dirty = True
            return
        if key == "end":
            self.cursor = len(self.input_buffer)
            self.dirty = True
            return
        if key == "delete":
            if self.cursor < len(self.input_buffer):
                self.replace_input(self.cursor, self.cursor + 1, "")
            return
        if key == "up":
            if self.dropdown_options():
                self.dropdown_index = max(0, self.dropdown_index - 1)
            else:
                self.history_up()
            self.dirty = True
            return
        if key == "down":
            if self.dropdown_options():
                self.dropdown_index = min(len(self.dropdown_options()) - 1, self.dropdown_index + 1)
            else:
                self.history_down()
            self.dirty = True
            return
        if key in {"ctrl-pageup", "ctrl-pagedown"}:
            if viewport := getattr(self, "fullscreen_transcript", None):
                step = max(1, self.fullscreen_page_rows - 1)
                delta = step if key == "ctrl-pageup" else -step
                viewport.offset = max(0, viewport.offset + delta)
                self.dirty = True
            return
        if key == "pageup":
            self.open_history_browser()
            return
        if key == "pagedown":
            self.scroll = max(0, self.scroll - 8)
            self.dirty = True
            return
        if key == "escape":
            self.dropdown_index = 0
            self.dirty = True
            return
        if key == "\t":
            if self.backend.remote_application and self.backend.defer_input_action(self, "tab"):
                return
            options = self.dropdown_options()
            if options:
                self.apply_dropdown(options[self.dropdown_index])
            return
        if len(key) == 1 and key >= " ":
            self.replace_input(self.cursor, self.cursor, key)
            self.dropdown_index = min(self.dropdown_index, max(0, len(self.dropdown_options()) - 1))
            self.dirty = True


    def move_word_left(self) -> None:
        self.move_input_cursor(edit_move_word_left(self.input_buffer, self.cursor))


    def move_word_right(self) -> None:
        self.move_input_cursor(edit_move_word_right(self.input_buffer, self.cursor))


    def delete_word_left(self) -> None:
        new_text, new_cursor, _killed = edit_delete_word_left(self.input_buffer, self.cursor)
        if new_text == self.input_buffer and new_cursor == self.cursor:
            return
        self.kill_ring = self.replace_input(new_cursor, self.cursor, "")


    def history_up(self) -> None:
        history_index, value = previous_history_entry(self.history, self.history_index)
        if value is None:
            return
        self.history_index = history_index
        self.input_buffer = value
        self.cursor = len(self.input_buffer)


    def history_down(self) -> None:
        history_index, value = next_history_entry(self.history, self.history_index)
        if value is None:
            return
        self.history_index = history_index
        self.input_buffer = value
        self.cursor = len(self.input_buffer)


    def handle_enter(self) -> None:
        if self.backend.remote_application and self.backend.defer_input_action(self, "enter"):
            return
        options = self.dropdown_options()
        if options:
            self.apply_dropdown(options[self.dropdown_index])
            return
        multiline = "\n" in self.input_buffer
        text = self.input_buffer.strip()
        self.input_buffer = ""
        self.cursor = 0
        self.history_index = None
        self.dropdown_index = 0
        if not text:
            self.dirty = True
            return
        self.remember_input_history(text)
        if multiline:
            self.submit_text(text, literal=True)
        else:
            self.submit_text(text)


    def prepare_transcript_viewport(self, width: int, height: int, reserved_rows: int) -> None:
        viewport = getattr(self, "transcript_viewport", None)
        if viewport is None:
            viewport = self.transcript_viewport = TranscriptViewport()
        terminal_width = max(40, self.terminal_size().columns) if hasattr(self, "stdout_fd") else width + 1
        if viewport.layout != (width, height, reserved_rows) or viewport.terminal_width != terminal_width:
            self.clear_bottom_area()
            sequence = viewport.configure(width, height, reserved_rows, terminal_width=terminal_width)
            if sequence:
                self.write(sequence)


    def append_transcript_rows(self, rows: list[str], width: int, height: int, reserved_rows: int) -> None:
        if getattr(self, "overlay_screen_active", False):
            # Completion can arrive while Page Up owns the alternate screen.
            # Keep the final rows for the main screen, not the history overlay.
            self.pending_transcript_rows = getattr(self, "pending_transcript_rows", []) + rows
            return
        self.prepare_transcript_viewport(width, height, reserved_rows)
        self.clear_bottom_area()
        rows = getattr(self, "pending_transcript_rows", []) + rows
        self.pending_transcript_rows = []
        self.write(self.transcript_viewport.append(rows))


    def invalidate_fullscreen(self) -> None:
        """Physical screen was replaced by an overlay, handoff or resize."""
        self.fullscreen_rows = None
        self.fullscreen_cursor = None
        self.hide_welcome()

    def reset_fullscreen_view(self) -> None:
        """Conversation replacement discards page position and cached rows."""
        banner = getattr(getattr(self, "fullscreen_transcript", None), "banner", None)
        self.fullscreen_transcript = FullscreenTranscript()
        self.fullscreen_transcript.banner = banner
        self.fullscreen_rows = None
        self.fullscreen_cursor = None
        self.fullscreen_page_rows = 0
        self.hide_welcome()

    def apply_cell_size(self, size: CellSize) -> None:
        """Consume a bounded CSI 16t reply only when a query is outstanding."""
        if time.monotonic() > getattr(self, "welcome_cell_query_until", 0.0):
            return
        if size.width <= 0 or size.height <= 0:
            return
        aspect = size.height / size.width
        if not 0.75 <= aspect <= 4:
            return
        self.welcome_cell_query_until = 0.0
        if aspect != getattr(self, "welcome_cell_aspect", 2.0):
            self.welcome_cell_aspect = aspect
            self.invalidate_fullscreen()
            self.dirty = True

    def welcome_render_delay(self, now: float) -> float | None:
        """Schedule only the return from closed eyes to the static portrait."""
        if due := getattr(self, "welcome_blink_until", 0.0):
            return max(0.0, due - now)
        return None

    def set_welcome_mouse(self, enabled: bool) -> None:
        if enabled != getattr(self, "welcome_mouse", False):
            self.write("\033[?1006h\033[?1000h" if enabled else "\033[?1000l\033[?1006l")
            self.welcome_mouse = enabled

    def hide_welcome(self) -> None:
        self.set_welcome_mouse(False)
        self.welcome_target = None
        self.welcome_blink_pending = False
        self.welcome_blink_until = 0.0
        if cache := getattr(self, "welcome_cache", None):
            cache.cancel()

    def welcome_eligible(self) -> bool:
        return (getattr(self, "fullscreen", False)
                and not getattr(self, "welcome_dismissed", True)
                and getattr(self, "welcome_focused", True)
                and not getattr(self, "terminal_suspend_requested", False)
                and not self.input_buffer and not self.generating
                and self.overlay_lines is None and not getattr(self, "activity_visible", False)
                and not getattr(getattr(self, "terminal_input", None), "in_paste", False)
                and not getattr(self.backend, "prompt", None))

    def welcome_click(self, x: int, y: int) -> None:
        target = getattr(self, "welcome_target", None)
        from . import welcome_art
        if (not target or not self.welcome_eligible() or not self.welcome_mouse
                or welcome_art.reduced_motion()
                or self.welcome_blink_pending or self.welcome_blink_until):
            return
        # The OS can deliver a click before the SIGWINCH flag. Also recheck
        # the layout if a notice or change of owner dirtied this frame.
        size, stage, portrait = target
        if size != self.terminal_size() or getattr(self, "terminal_resize_requested", False):
            self.hide_welcome()
            self.dirty = True
            return
        if self.dirty:
            self.render()
            if target is not getattr(self, "welcome_target", None):
                return
        dx, dy = x - stage.x, y - stage.y
        if 0 <= dx < stage.width and 0 <= dy < stage.height and portrait.ink[dy][dx] != " ":
            self.welcome_blink_pending = True
            self.dirty = True

    def draw_welcome(self, rows, size, top, bottom) -> bool:
        """Decorate only unoccupied display rows; return True while preparing."""
        if not self.welcome_eligible():
            self.hide_welcome()
            return False
        from . import welcome_art
        mode = welcome_art.color_mode()
        if not welcome_art.braille_supported():
            self.hide_welcome()
            if bottom - top >= 3 and size.columns >= 10:
                row = (top + bottom - 1) // 2
                rows[row] = " " * ((size.columns - 6) // 2) + welcome_art.text_mark(mode)
            return False
        stage = welcome_art.layout(size.columns, top, bottom, getattr(self, "welcome_cell_aspect", 2.0))
        if stage is None:
            self.hide_welcome()
            return False
        target = getattr(self, "welcome_target", None)
        if target and (size, stage) != target[:2]:
            self.hide_welcome()
            target = None
        if not hasattr(self, "welcome_cache"):
            self.welcome_cache = welcome_art.PortraitCache()
        now = time.monotonic()
        if getattr(self, "welcome_blink_until", 0.0) <= now:
            self.welcome_blink_until = 0.0
        pending = getattr(self, "welcome_blink_pending", False)
        closed = pending or bool(self.welcome_blink_until)
        portrait = self.welcome_cache.get(stage.width, stage.height, closed, mode)
        preparing = portrait is None
        if preparing:
            if target is None:
                return True
            portrait = target[2]
        elif pending:
            self.welcome_blink_pending = False
            self.welcome_blink_until = now + 0.170
        if not closed and not preparing:
            if not target or portrait is not target[2]:
                self.welcome_target = (size, stage, portrait)
            self.welcome_blink_pending = False
            self.set_welcome_mouse(not welcome_art.reduced_motion())
        margin = " " * stage.x
        for row, line in enumerate(portrait.lines, stage.y):
            rows[row] = margin + line
        return preparing

    def render_fullscreen(self, *, force=False) -> None:
        """Own every screen row. Only changed rows are written, without scrolling."""
        size = self.terminal_size()
        width, height = max(1, size.columns - 1), max(1, size.lines)
        if self.overlay_lines is not None:
            self.invalidate_fullscreen()
            self.clear_activity_sidebar()
            self.render_overlay_page(width, height)
            self.last_render = time.monotonic()
            self.dirty = False
            return
        chat_width = self.activity_chat_width(width)
        if not hasattr(self, "fullscreen_transcript"):
            self.fullscreen_transcript = FullscreenTranscript()
        viewport = self.fullscreen_transcript
        footer, cursor_row, cursor_col = self.bottom_area_frame(chat_width, height)
        # Even a one-row terminal must show the insertion point. Drop excess
        # status or suggestion rows when the entire footer cannot fit.
        first = max(0, min(cursor_row, len(footer) - height))
        footer = footer[first:first + height]
        cursor_row -= first
        footer_start = height - len(footer)
        if self.transcript_dirty or viewport.banner is None:
            banner = next((row for row in reversed(self.messages) if row.get("role") == "banner"), None)
            viewport.banner = banner or viewport.banner or {
                "role": "banner", "content": startup_banner(APP_VERSION, os.environ.get("MOTOKO_REVISION", ""))}
        header = self.message_display_lines(viewport.banner, chat_width)[:max(0, footer_start - 1)]
        capacity = footer_start - len(header)
        self.fullscreen_page_rows = capacity
        prompt = getattr(self.backend, "prompt_entry", None)
        def format_entry(entry, width):
            if entry is self.answer_entry and not entry.get("content"):
                return []
            return self.message_display_lines(entry, width)

        body, rendered = viewport.window(self.messages, chat_width, capacity,
                                         self.display_assistant_color(), format_entry, prompt)
        self.transcript_dirty = False
        rows = header + body
        top = len(rows)
        rows.extend([""] * (footer_start - top))
        rows.extend(footer)
        preparing = self.draw_welcome(rows, size, top, footer_start)
        old = getattr(self, "fullscreen_rows", None)
        repaint = force or old is None or old[0] != (size, chat_width)
        erase = "\033[2K" if repaint or chat_width == width else f"\033[{chat_width + 1}X"
        changes = [f"\033[{i + 1};1H{erase}{line}" for i, line in enumerate(rows)
                   if repaint or line != old[1][i]]
        cursor = (footer_start + cursor_row + 1, min(size.columns or 1, max(1, cursor_col)))
        if changes or cursor != getattr(self, "fullscreen_cursor", None):
            changes.append(f"\033[{cursor[0]};{cursor[1]}H\033[?25h")
            self.write("".join(changes))
        self.fullscreen_rows = ((size, chat_width), rows)
        self.fullscreen_cursor = cursor
        self.rendered_message_ids.update(rendered)
        if prompt is not None and viewport.preview and viewport.preview[0] == id(prompt):
            # Completion of the preview is recorded across paging operations.
            if len(viewport.preview_seen) < len(viewport.blocks.get(id(prompt), (None, []))[1]):
                self.rendered_message_ids.discard(id(prompt))
        if chat_width == width:
            self.activity_painted = None
        self.draw_activity_sidebar(width, height, force=repaint)
        self.dirty = preparing
        self.last_render = time.monotonic()

    def render(self, *, force: bool = False) -> None:
        if getattr(self, "fullscreen", False):
            self.render_fullscreen(force=force)
            return
        size = self.terminal_size()
        width, height = size.columns, size.lines
        width = max(40, width)
        height = max(12, height)
        content_width = max(20, width - 1)
        if self.overlay_lines is not None:
            self.clear_activity_sidebar()
            self.render_overlay_page(content_width, height)
        else:
            chat_width = self.activity_chat_width(content_width)
            layout = (content_width, height, chat_width, getattr(self, "activity_visible", False))
            changed_layout = getattr(self, "activity_layout", None) not in (None, layout)
            if changed_layout:
                self.clear_activity_sidebar()
            self.activity_layout = layout
            bottom_frame = self.bottom_area_frame(chat_width, height)
            self.prepare_transcript_viewport(chat_width, height, len(bottom_frame[0]))
            if getattr(self, "pending_transcript_rows", []):
                self.append_transcript_rows([], chat_width, height, len(bottom_frame[0]))
            self.sync_transcript(chat_width, height, reserved_rows=len(bottom_frame[0]))
            if self.generating:
                self.sync_active_answer_transcript(chat_width, height, reserved_rows=len(bottom_frame[0]))
            self.draw_bottom_area(chat_width, height, force=force or changed_layout, frame=bottom_frame)
            self.draw_activity_sidebar(content_width, height, force=force)
        self.last_render = time.monotonic()
        self.dirty = False


    def render_input_echo(self) -> None:
        """Paint prompt/status changes before background transcript work."""
        if getattr(self, "fullscreen", False):
            self.render_fullscreen()
            return
        if self.overlay_lines is not None:
            self.render()
            return
        size = self.terminal_size()
        width, height = max(40, size.columns), max(12, size.lines)
        content_width = max(20, width - 1)
        chat_width = self.activity_chat_width(content_width)
        if getattr(self, "activity_layout", None) not in (None, (content_width, height, chat_width, getattr(self, "activity_visible", False))):
            self.render()
            return
        self.draw_bottom_area(chat_width, height, frame=self.bottom_area_frame(chat_width, height))
        self.draw_activity_sidebar(content_width, height)
        self.last_render = time.monotonic()
        if not getattr(self, "transcript_dirty", True):
            self.dirty = False


    def bottom_clear_sequence(self) -> str:
        return render_bottom_clear_sequence(
            int(getattr(self, "bottom_rows_rendered", 0) or 0),
            int(getattr(self, "bottom_cursor_row_offset", 0) or 0),
        )


    def clear_bottom_area(self) -> None:
        self.clear_activity_sidebar()
        sequence = self.bottom_clear_sequence()
        if sequence:
            self.write(sequence)
        self.bottom_rows_rendered = 0
        self.bottom_cursor_row_offset = 0
        self.bottom_frame_key = None


    def lines_at_cursor_sequence(self, lines: list[str]) -> str:
        return render_lines_at_cursor_sequence(lines)


    def write_lines_at_cursor(self, lines: list[str]) -> None:
        sequence = self.lines_at_cursor_sequence(lines)
        if sequence:
            self.write(sequence)


    def bottom_area_frame(self, width: int, height: int) -> tuple[list[str], int, int]:
        options = self.dropdown_options()
        if options:
            self.dropdown_index = min(self.dropdown_index, len(options) - 1)
        else:
            self.dropdown_index = 0
        input_lines, cursor_row_offset, cursor_col = self.input_display(width)
        status_room = max(1, height - len(input_lines) - 2)
        status_lines = self.status_display(width, max_rows=status_room)
        live_lines = self.live_answer_display(width)
        room = max(0, height - len(input_lines) - len(status_lines) - 2)
        dropdown_lines = self.dropdown_display(width, options, max_rows=min(8, room))
        if getattr(self, "activity_visible", False) and self.terminal_size().columns - 1 < 100:
            _revision, entries = self.activity_snapshot()
            available = min(6, height - len(live_lines) - len(input_lines) - len(dropdown_lines) - len(status_lines) - 2)
            speech_status = self.current_voice_status()
            if available >= (4 if speech_status else 3):
                live_lines += self.get_activity_view().render(entries, width, available,
                    speech_status=speech_status)
            else:
                status_lines = self.status_display(width, speech_fallback=True, max_rows=status_room)
                room = max(0, height - len(input_lines) - len(status_lines) - 2)
                dropdown_lines = self.dropdown_display(width, options, max_rows=min(8, room))
        return render_bottom_area_frame(
            live_lines=live_lines,
            dropdown_lines=dropdown_lines,
            input_lines=input_lines,
            status_lines=status_lines,
            input_cursor_row_offset=cursor_row_offset,
            input_cursor_col=cursor_col,
            width=width,
            height=height,
            truncation_marker="…",
        )


    def draw_bottom_area(
        self,
        width: int,
        height: int,
        *,
        force: bool = False,
        frame: tuple[list[str], int, int] | None = None,
    ) -> None:
        lines, cursor_row, cursor_col = frame if frame is not None else self.bottom_area_frame(width, height)
        self.prepare_transcript_viewport(width, height, len(lines))
        frame_key = (width, height, tuple(lines), cursor_row, cursor_col)
        previous_frame = None if force else getattr(self, "bottom_frame_key", None)
        if frame_key == previous_frame:
            return
        self.write(
            render_bottom_area_absolute_sequence(
                lines,
                width=width + 1,  # Include the gutter before the sidebar separator.
                cursor_row=cursor_row,
                cursor_col=cursor_col,
                height=height,
                previous_lines=previous_frame[2] if previous_frame else (),
            )
        )
        self.bottom_rows_rendered = len(lines)
        self.bottom_cursor_row_offset = cursor_row
        self.bottom_frame_key = frame_key
        self.transcript_viewport.footer = list(lines)
        self.transcript_viewport.footer_cursor_row = cursor_row


    def sync_transcript(self, width: int, height: int, *, reserved_rows: int = 1) -> None:
        if not getattr(self, "transcript_dirty", True):
            return
        if not hasattr(self, "rendered_message_ids"):
            self.rendered_message_ids = set()
        rows = []
        for entry in getattr(self, "messages", []):
            if entry is self.answer_entry and self.generating:
                continue
            ident = id(entry)
            if ident in self.rendered_message_ids:
                continue
            rows.extend(self.message_display_lines(entry, width, reflow=True))
            self.rendered_message_ids.add(ident)
        self.transcript_dirty = False
        if not rows:
            return
        self.append_transcript_rows(rows, width, height, reserved_rows)


    def message_display_lines(
        self, entry: dict, width: int, *, active_answer: bool = False, reflow: bool = False,
    ) -> list[str]:
        phase_elapsed = 0.0
        if active_answer:
            phase_started = self.answer_phase_started_monotonic or self.answer_started_monotonic or time.monotonic()
            phase_elapsed = time.monotonic() - phase_started
        return render_message_display_lines(
            entry,
            width,
            assistant_color=self.display_assistant_color(),
            selected=(bool(getattr(self, "selected_message", None)) and
                      entry.get("message_id") == self.selected_message["message_id"] and
                      entry.get("digest", entry.get("content_sha256")) == self.selected_message["digest"]),
            active_answer=active_answer,
            answer_phase=getattr(self, "answer_phase", ""),
            answer_phase_elapsed=phase_elapsed,
            answer_reasoning=self.active_answer_reasoning() if active_answer else "",
            reflow=reflow,
        )


    def body_display(self, width: int) -> list[str]:
        lines = []
        for entry in self.messages:
            lines.extend(
                self.message_display_lines(
                    entry,
                    width,
                    active_answer=bool(entry is self.answer_entry and self.generating),
                )
            )
        return lines or [""]


    def overlay_display(self, width: int) -> list[str]:
        return overlay_display_lines(self.overlay_title or "help", self.overlay_lines or [], width)


    def dropdown_display(self, width: int, options: list[dict], *, max_rows: int = 8) -> list[str]:
        return dropdown_display_lines(options, self.dropdown_index, width, max_rows=max_rows)


    def input_display(self, width: int) -> tuple[list[str], int, int]:
        text, cursor = folded_paste_display(self.input_buffer, self.cursor, getattr(self, "pasted_spans", []))
        return fixed_prompt_input_display(text, cursor, width)


    def terminal_size(self) -> os.terminal_size:
        fd = getattr(self, "stdout_fd", None)
        try:
            if fd is not None:
                size = os.get_terminal_size(fd)
                if size.columns > 0 and size.lines > 0:
                    return size
        except OSError:
            pass
        try:
            return shutil.get_terminal_size((80, 24))
        except OSError:
            return os.terminal_size((80, 24))
