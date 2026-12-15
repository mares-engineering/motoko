"""Shared native application controller, independent of a physical terminal.

Owns the original application state and turn/event lifecycle. Explicit service
hooks own canonical state, jobs and persistence; presentation hooks own terminal
rendering. Headless sessions have no terminal descriptors or audio server.
No ambient configuration or conversation store is initialized on import.
"""
from __future__ import annotations

import collections
import hashlib
import os
import select
import signal
import sys
import termios
import threading
import time
import tty
import uuid

from .history_view import HistoryViewBusy, HistoryViewUnavailable
from .text import human_duration_words

from . import activity
from .input_edit import remember_input_history_entry
from .paste import (BRACKETED_PASTE_DISABLE, BRACKETED_PASTE_ENABLE,
                    PASTE_CHAR_INTERVAL, Paste, TerminalInput)
from .terminal import DEFAULT_ASSISTANT_COLOR, wrap_display_line
from .tui_render import (ActivityView, ProposalReview, TranscriptViewport, activity_sidebar_sequence,
    status_display_lines as render_status_display_lines,
    live_answer_display_lines as render_live_answer_display_lines,
    overlay_page_frame as render_overlay_page_frame,
    overlay_page_sequence as render_overlay_page_sequence)
from .voice import VOICE_HELP

KV_OFFLOAD_NOTICE_TEXT = "KV not in GPU"
KV_OFFLOAD_NOTICE_SECONDS = 3.0
TUI_INPUT_BATCH_LIMIT = 64
TUI_EVENT_BATCH_LIMIT = 96
TUI_EVENT_DRAIN_BUDGET_SECONDS = 0.010
TUI_DISPLAY_CACHE_SECONDS = 0.0
TUI_DROPDOWN_CACHE_SECONDS = 0.25
REASONING_LIVE_MAX_CHARS = 1600

def env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


class MotokoApplication:
    def __getattr__(self, name):
        backend = object.__getattribute__(self, "backend")
        return backend.bind_ui_hook(self, name)


    def __init__(self, conv: dict, *, backend, voice_directory=None, terminal=False) -> None:
        self.backend = backend
        self.conv = conv
        self.welcome_dismissed = bool(
            not conv.get("id") or conv.get("messages") or conv.get("summary")
            or conv.get("queued_prompts") or conv.get("pending_images")
            or (conv.get("context_window") or {}).get("previous_window_id")
        )
        self.stdin_fd = sys.stdin.fileno() if terminal else None
        self.stdout_fd = sys.stdout.fileno() if terminal else None
        self.old_termios = None
        self.running = True
        self.dirty = True
        self.status = "ready"
        self.maintenance_status = ""
        self.maintenance_phase_started = time.monotonic()
        self.maintenance_retry_at = 0.0
        self.input_buffer = ""
        self.cursor = 0
        self.kill_ring = ""
        self.history: list[str] = self.seed_input_history(conv)
        self.history_index: int | None = None
        self.scroll = 0
        self.dropdown_index = 0
        self.dropdown_cache_key: tuple | None = None
        self.dropdown_cache_options: list[dict] = []
        self.dropdown_cache_expires = 0.0
        self.dropdown_cache_seconds = env_float(
            "MOTOKO_TUI_DROPDOWN_CACHE_SECONDS",
            TUI_DROPDOWN_CACHE_SECONDS,
            minimum=0.0,
        )
        self.events: collections.deque[tuple] = collections.deque()
        self.events_lock = threading.Lock()
        self.voice_server = None
        self.voice_answer = None
        self.voice_pending = None
        self.voice_undo = None
        voice_directory = (voice_directory or os.environ.get("MOTOKO_VOICE_DIRECTORY")) if terminal else None
        if voice_directory:
            from motoko_core.voice import VoiceServer
            self.voice_server = VoiceServer(voice_directory,
                lambda request, result: self.put_event(("voice_request", request, result)))
        self.activity_feed = activity.ActivityFeed()
        self.activity_visible = False
        self.activity_view = ActivityView()
        self.activity_layout = None
        self.activity_painted = None
        self.activity_render_key = None
        self.jobs = self.ui_job_supervisor()
        self.generating = False
        self.answer_phase = ""
        self.report_running = 0
        self.report_status = ""
        self.report_token = 0
        self.active_report_token = 0
        self.foreground_running = 0
        self.foreground_status = ""
        self.foreground_token = 0
        self.active_foreground_token = 0
        self.maintaining = False
        self.study_running = False
        self.study_status = "study: starting"
        self.study_last_note = ""
        self.study_step_cancel_event: threading.Event | None = None
        self.study_phase_started = time.monotonic()
        self.study_phase_updated = self.study_phase_started
        self.last_input_at = time.monotonic()
        self.cancel_event = threading.Event()
        self.pending_prompts: collections.deque[str] = collections.deque(self.seed_pending_prompts(conv))
        self.answer_entry: dict | None = None
        self.answer_started_monotonic = 0.0
        self.answer_phase_started_monotonic = 0.0
        self.answer_reasoning = ""
        self.answer_stream_width = 0
        self.answer_stream_emitted_lines = 0
        self.kv_notice_started_monotonic = 0.0
        self.kv_notice_until_monotonic = 0.0
        self.active_model_lock = threading.Lock()
        self.active_model_connection = None
        self.active_model_response = None
        self.last_render = 0.0
        self.rendered_message_ids: set[int] = set()
        self.transcript_viewport = TranscriptViewport()
        self.pending_transcript_rows: list[str] = []
        self.transcript_dirty = True
        self.bottom_rows_rendered = 0
        self.bottom_cursor_row_offset = 0
        self.bottom_frame_key: tuple | None = None
        self.input_batch_limit = env_int("MOTOKO_TUI_INPUT_BATCH_LIMIT", TUI_INPUT_BATCH_LIMIT, minimum=1)
        self.event_batch_limit = env_int("MOTOKO_TUI_EVENT_BATCH_LIMIT", TUI_EVENT_BATCH_LIMIT, minimum=1)
        self.event_drain_budget_seconds = env_float(
            "MOTOKO_TUI_EVENT_DRAIN_BUDGET_SECONDS",
            TUI_EVENT_DRAIN_BUDGET_SECONDS,
            minimum=0.001,
        )
        self.display_cache_expires = 0.0
        self.display_cache_seconds = env_float(
            "MOTOKO_TUI_DISPLAY_CACHE_SECONDS",
            TUI_DISPLAY_CACHE_SECONDS,
            minimum=0.0,
        )
        self.cached_model_badge = ""
        self.cached_assistant_color = DEFAULT_ASSISTANT_COLOR
        self.refresh_display_cache(force=True)
        self.overlay_screen_active = False
        self.overlay_title: str | None = None
        self.overlay_lines: list[str] | None = None
        self.proposal_review = None
        self.overlay_scroll = 0
        self.history_browser = None
        self.history_browser_delta = 0
        self.cwd_index_offer: dict | None = None
        self.cwd_indexing = False
        self.index_progress: dict | None = None
        self.startup_discovery_started = False
        self.messages = self.seed_messages(conv)
        self.initialize_session()


    def remember_input_history(self, text: str) -> None:
        self.history = remember_input_history_entry(self.history, text, limit=200)
        if self.backend.remote_application:
            self.backend.remember_input_history(self, text)

    def return_input_draft(self, text):
        self.input_buffer = text
        self.cursor = len(text)


    def command_work_running(self) -> bool:
        return bool(
            int(getattr(self, "report_running", 0) or 0)
            or int(getattr(self, "foreground_running", 0) or 0)
            or self.backend.command_busy
        )


    def maybe_start_queued_prompt(self) -> bool:
        if not getattr(self, "pending_prompts", None):
            return False
        if (
            getattr(self, "generating", False)
            or getattr(self, "maintaining", False)
            or getattr(self, "study_running", False)
            or getattr(self, "cwd_indexing", False)
            or self.command_work_running()
            or getattr(self, "overlay_lines", None) is not None
        ):
            return False
        next_prompt = self.pop_next_queued_prompt()
        if not next_prompt:
            return False
        self.start_generation(next_prompt)
        return True


    def show_kv_notice(self) -> None:
        now_value = time.monotonic()
        self.kv_notice_started_monotonic = now_value
        self.kv_notice_until_monotonic = now_value + KV_OFFLOAD_NOTICE_SECONDS
        self.dirty = True


    def kv_notice_active(self, now_value: float | None = None) -> bool:
        now_value = time.monotonic() if now_value is None else now_value
        return now_value < float(getattr(self, "kv_notice_until_monotonic", 0.0) or 0.0)


    def kv_notice_visible(self, now_value: float | None = None) -> bool:
        now_value = time.monotonic() if now_value is None else now_value
        if not self.kv_notice_active(now_value):
            return False
        started = float(getattr(self, "kv_notice_started_monotonic", 0.0) or now_value)
        return int((now_value - started) / 0.5) % 2 == 0


    def append(self, role: str, content: str) -> dict:
        if role != "banner":
            self.welcome_dismissed = True
        if role == "error":
            content = self.error_diagnostic(content)
        row = {"role": role, "content": content}
        self.messages.append(row)
        limit = self.backend.message_limit
        if limit and len(self.messages) > limit:
            self.messages = self.messages[-limit:]
            self.rendered_message_ids.intersection_update(id(entry) for entry in self.messages)
        self.scroll = 0
        self.dirty = True
        self.transcript_dirty = True
        return row


    def preempt_automatic_study_for_input(self) -> None:
        if self.backend.remote_application:
            self.backend.preempt_input(self)
            return
        cancel_event = getattr(self, "study_step_cancel_event", None)
        if cancel_event is not None and not cancel_event.is_set():
            cancel_event.set()


    def open_overlay(self, title: str, text: str) -> None:
        self.history_browser = None
        self.proposal_review = None
        self.overlay_title = title
        self.overlay_lines = text.splitlines() or [""]
        self.overlay_scroll = 0
        self.dirty = True


    def open_proposal_review(self, snapshot):
        self.open_overlay("Memory proposals", "")
        self.proposal_review = ProposalReview(snapshot)


    def invalidate_dropdown_cache(self) -> None:
        self.dropdown_cache_key = None
        self.dropdown_cache_options = []
        self.dropdown_cache_expires = 0.0


    def submit_text(self, text: str, *, literal: bool = False) -> None:
        # Multiline source/error text, including leading paths or slash commands,
        # is one model prompt. Only single-line input can dispatch a command.
        self.welcome_dismissed = True
        literal = literal or "\n" in text
        if (self.backend.remote_application and not literal and not text.startswith('/')
                and self.backend.confirmation_input(self,text)):
            return
        if not literal and text.startswith("/"):
            self.handle_command(text)
            return
        if not literal and self.is_feedback_input(text):
            self.handle_command(text)
            return
        if not literal and getattr(self, "cwd_index_offer", None) is not None and text.strip().lower() in {"y", "yes", "n", "no"}:
            self.handle_cwd_index_answer(text)
            return
        if self.command_work_running():
            self.queue_prompt(text, "prompt queued behind active command")
            return
        if self.cwd_indexing or (self.study_running and self.study_status.startswith("bg-heavy:")):
            self.queue_prompt(text, "prompt queued behind bg-heavy work")
            return
        if self.generating:
            self.queue_prompt(text, "prompt queued behind current answer")
            return
        self.start_generation(text)


    def start_generation(self, user_text: str) -> None:
        if not self.begin_user_turn(user_text):
            return
        self.begin_answer_display()
        self.launch_answer(user_text)


    def begin_answer_display(self) -> None:
        self.voice_answer = None
        self.answer_entry = self.append("assistant", "")
        now = time.monotonic()
        self.answer_started_monotonic = now
        self.answer_phase_started_monotonic = now
        self.answer_phase = "preparing"
        self.answer_reasoning = ""
        self.answer_stream_width = 0
        self.answer_stream_emitted_lines = 0
        self.generating = True
        self.cancel_event = threading.Event()


    def abandon_answer_display(self, status):
        self.flush_active_answer_transcript()
        if self.answer_entry in self.messages and not self.answer_entry.get('content'):
            self.messages.remove(self.answer_entry)
        self.generating = False
        self.answer_entry = None
        self.answer_phase = self.answer_reasoning = ''
        self.answer_started_monotonic = self.answer_phase_started_monotonic = 0.0
        self.voice_answer = None
        self.status = status
        self.dirty = True


    def put_event(self, event: tuple) -> None:
        kind = event[0] if event else ""
        self.observe_event(event)
        with self.events_lock:
            if kind == "reasoning" and self.events and self.events[-1][0] == "reasoning":
                self.events[-1] = ("reasoning", (self.events[-1][1] + event[1])[-REASONING_LIVE_MAX_CHARS:])
                return
            if event and event[0] in {"study_phase", "cwd_index_progress", "maintenance_phase", "foreground_phase"}:
                for idx in range(len(self.events) - 1, -1, -1):
                    queued = self.events[idx]
                    if queued and queued[0] == event[0]:
                        self.events[idx] = event
                        return
            limit = self.backend.event_limit
            if limit and len(self.events) >= limit:
                raise RuntimeError("frontend event queue full")
            self.events.append(event)


    def apply_display_event(self, event):
        kind, changed = event[0], False
        if kind == 'terminal_resize':
            self.bottom_frame_key = None
            changed = True
        elif kind == 'voice_request':
            handler = getattr(self, 'respond_voice_request', None)
            if handler is not None and handler(event[1], event[2]):
                return True
            try:
                result = self.voice_operation(event[1])
            except (ValueError, KeyError, TypeError):
                result = {"error": "voice_request_refused"}
            event[2].put_nowait(result)
            changed = True
        elif kind == 'terminal_interrupt':
            self.handle_key("\x03")
            changed = True
        elif kind == 'token':
            if self.answer_entry is not None:
                if self.answer_phase == "thinking":
                    self.answer_phase = "answering"
                    self.answer_phase_started_monotonic = time.monotonic()
                self.answer_entry["content"] += event[1]
                changed = True
        elif kind == 'reasoning':
            if self.answer_phase != "thinking":
                self.answer_phase = "thinking"
                self.answer_phase_started_monotonic = time.monotonic()
            self.answer_reasoning = (self.answer_reasoning + event[1])[-REASONING_LIVE_MAX_CHARS:]
            changed = True
        elif kind == 'answer_phase':
            new_phase = event[1]
            if new_phase != self.answer_phase:
                self.answer_phase_started_monotonic = time.monotonic()
            self.answer_phase = new_phase
            changed = True
        elif kind == 'kv_notice':
            self.show_kv_notice()
            changed = True
        elif kind == 'done':
            reply, sources = event[1], event[2]
            self.persist_completed_answer(event)
            self.flush_active_answer_transcript(reply)
            if getattr(self, "voice_server", None) is not None and reply.strip():
                self.history_speech = None
                saved = next((row for row in reversed(self.conv.get("messages", []))
                              if row.get("role") == "assistant" and row.get("content") == reply), {})
                self.voice_answer = {"session": self.voice_server.directory.name,
                    "conversation": self.conv["id"], "turn": saved.get("message_id") or uuid.uuid4().hex, "text": reply}
            self.generating = False
            self.answer_phase = ""
            self.answer_reasoning = ""
            self.answer_entry = None
            self.status = "ready"
            if self.answer_started_monotonic:
                self.append("worked", human_duration_words(int(time.monotonic() - self.answer_started_monotonic)))
            self.answer_started_monotonic = 0.0
            self.answer_phase_started_monotonic = 0.0
            changed = True
            if not self.maybe_start_queued_prompt() and self.backend.background_services:
                self.start_maintenance()
        elif kind == 'report_done':
            token, label, text = event[1], event[2], event[3]
            if token == getattr(self, "active_report_token", 0):
                self.proposal_review = None
                self.overlay_title = label
                self.overlay_lines = text.splitlines() or ["(no output)"]
                self.overlay_scroll = 0
            self.report_running = max(0, self.report_running - 1)
            if not self.report_running:
                self.report_status = ""
                if not self.generating and not self.maintaining:
                    self.status = "ready"
            self.refresh_display_cache(force=True)
            changed = True
        elif kind == 'report_error':
            token, label, text = event[1], event[2], event[3]
            if token == getattr(self, "active_report_token", 0):
                self.append("error", text)
            self.report_running = max(0, self.report_running - 1)
            if not self.report_running:
                self.report_status = ""
                if not self.generating and not self.maintaining:
                    self.status = "ready"
            changed = True
        elif kind == 'system_note':
            self.append("system", event[1])
            changed = True
        else:
            return self.apply_backend_event(event)
        return changed


    def drain_events(self) -> None:
        changed = False
        processed = 0
        limit = max(1, int(getattr(self, "event_batch_limit", TUI_EVENT_BATCH_LIMIT) or 1))
        deadline = time.monotonic() + max(
            0.001,
            float(getattr(self, "event_drain_budget_seconds", TUI_EVENT_DRAIN_BUDGET_SECONDS) or 0.001),
        )
        while True:
            with self.events_lock:
                if not self.events:
                    break
                event = self.events.popleft()
            processed += 1
            kind = event[0]
            changed = self.apply_display_event(event) or changed
            if processed >= limit or time.monotonic() >= deadline:
                with self.events_lock:
                    more_events = bool(self.events)
                if more_events:
                    changed = True
                break
        if changed:
            self.dirty = True


    def resume_conversation_view(self, selector):
        if getattr(self, "generating", False):
            self.append("system", "Wait for the current answer or use /stop before switching conversations.")
            return
        try:
            conversation = self.resolve_conversation(selector)
            if conversation is None:
                return
            self.conv = conversation
            self.voice_answer = None
            self.reset_conversation_view()
            self.status = "conversation resumed" if self.conv.get("messages") else "conversation resumed (0 messages)"
            self.conversation_resumed()
        except SystemExit as error:
            self.append("error", str(error))
        except Exception as error:
            self.append("error", f"{type(error).__name__}: {error}")


    def reset_conversation_view(self) -> None:
        # Resume, fork and refresh are ineligible until the creator of a
        # genuinely new conversation explicitly identifies the empty view.
        self.welcome_dismissed = True
        self.voice_answer = None
        self.voice_draft_offer = None
        self.voice_playback_offer = None
        self.invalidate_dropdown_cache()
        if getattr(self, "overlay_screen_active", False):
            if not getattr(self, "fullscreen", False):
                self.write("\033[?1049l")
            self.overlay_screen_active = False
        self.history_browser = None
        self.history_browser_delta = 0
        if feed := getattr(self, "activity_feed", None):
            feed.clear()
        self.activity_render_key = None
        self.maintenance_retry_at = 0.0
        self.activity_view = ActivityView()
        self.messages = self.seed_messages(self.conv)
        if notice := self.conversation_notice(self.conv):
            self.append("system", notice)
        self.history = self.seed_input_history(self.conv)
        self.history_index = None
        self.rendered_message_ids = set()
        self.transcript_viewport = TranscriptViewport()
        self.pending_transcript_rows = []
        self.transcript_dirty = True
        self.answer_entry = None
        self.scroll = 0
        self.bottom_rows_rendered = 0
        self.bottom_cursor_row_offset = 0
        self.bottom_frame_key = None
        self.overlay_title = None
        self.overlay_lines = None
        self.proposal_review = None
        self.overlay_scroll = 0
