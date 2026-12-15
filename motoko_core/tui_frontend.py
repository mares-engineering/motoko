"""The original Motoko terminal frontend, separated from local engine services.

Owns the native initializer, terminal/input loop, composer, overlays, scrollback,
activity presentation and manual voice controls. Explicit local facade services
or the restricted remote backend supply conversation data and capabilities.
No ambient configuration or conversation store is initialized on import.
"""
from __future__ import annotations

import collections
import errno
import fcntl
import hashlib
import os
import select
import signal
import struct
import sys
import termios
import threading
import time
import tty
import uuid

from .history_view import HistoryViewBusy, HistoryViewUnavailable
from .voice_job import validate_notice, job_status
from .text import human_duration_words

from . import activity, welcome_art
from .input_edit import remember_input_history_entry
from .paste import (BRACKETED_PASTE_DISABLE, BRACKETED_PASTE_ENABLE,
                    PASTE_CHAR_INTERVAL, CellSize, MousePress, Paste, TerminalInput)
from .terminal import DEFAULT_ASSISTANT_COLOR, strip_ansi, wrap_display_line
from .tui_terminal import MotokoTerminal
from .tui_render import (ActivityView, TranscriptViewport, activity_sidebar_sequence, microphone_status_line,
    status_display_lines as render_status_display_lines,
    live_answer_display_lines as render_live_answer_display_lines,
    overlay_page_frame as render_overlay_page_frame,
    overlay_page_sequence as render_overlay_page_sequence)
from .voice import VOICE_HELP
from .message_controls import MessageControls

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


from .application_controller import MotokoApplication


class MotokoFrontend(MessageControls, MotokoApplication, MotokoTerminal):
    def __init__(self, conv: dict, *, backend, voice_directory=None) -> None:
        super().__init__(conv, backend=backend, voice_directory=voice_directory, terminal=True)


















    def drain_pending_input(self) -> None:
        limit = max(1, int(getattr(self, "input_batch_limit", TUI_INPUT_BATCH_LIMIT) or 1))
        for _idx in range(limit - 1):
            key = self.read_key()
            if not key:
                break
            self.handle_terminal_key(key)




    def handle_ready_input(self, timeout: float = 0.0) -> bool:
        key = self.read_key()
        if not key:
            flushed = self.flush_pending_paste()
            wait = max(0.0, float(timeout or 0.0))
            if self.terminal_input.buffer or getattr(getattr(self, "paste_burst", None), "pending", False):
                wait = min(wait, PASTE_CHAR_INTERVAL)
            select.select([self.stdin_fd], [], [], wait)
            key = self.read_key()
            if not key:
                return self.flush_pending_paste() or flushed
        self.handle_terminal_key(key)
        self.drain_pending_input()
        return True


    def run(self) -> None:
        if not (os.isatty(self.stdin_fd) and os.isatty(self.stdout_fd)):
            raise ValueError("Motoko's terminal UI requires interactive input and output.")
        term = os.environ.get("TERM", "")
        mode = os.environ.get("MOTOKO_TUI", "").strip().lower()
        self.fullscreen = mode != "inline" and term not in {"", "dumb", "linux"}
        self.terminal_modes_active = False
        self.terminal_resize_requested = False
        self.terminal_suspend_requested = False
        self.ui_owner_thread_error = None
        ui_thread = None

        def notify(signum, _frame):
            if signum == signal.SIGWINCH:
                self.request_terminal_resize()
            elif signum == signal.SIGTSTP:
                self.terminal_suspend_requested = True
            else:
                self.running = False

        handlers = {}
        try:
            for signum in (signal.SIGWINCH, signal.SIGTSTP, signal.SIGHUP, signal.SIGTERM):
                handlers[signum] = signal.signal(signum, notify)
            self.old_termios = termios.tcgetattr(self.stdin_fd)
            self.enter_terminal()
            ui_thread = threading.Thread(
                target=self.run_terminal_owner_loop,
                name="motoko-tui-render-input",
            )
            self.ui_owner_thread = ui_thread
            ui_thread.start()
            while ui_thread.is_alive():
                try:
                    ui_thread.join(0.2)
                except KeyboardInterrupt:
                    self.request_terminal_interrupt()
            if self.ui_owner_thread_error is not None:
                raise self.ui_owner_thread_error
        finally:
            self.running = False
            try:
                if ui_thread is not None:
                    ui_thread.join()
                self.leave_terminal()
                if messages := getattr(self, "terminal_disconnect_messages", None):
                    from .remote_messages import plain
                    for message in messages:
                        self.write(plain(message) + "\n")
            finally:
                try:
                    self.stop_startup_discovery()
                    self.close_backend()
                finally:
                    if getattr(self, "voice_server", None) is not None:
                        self.voice_server.close()
                        self.voice_server = None
                    for signum, handler in handlers.items():
                        signal.signal(signum, handler)


    def enter_terminal(self) -> None:
        self.terminal_modes_active = True
        self.enter_terminal_input_mode()
        self.write(("\033[?1049h\033[?1004h" if self.fullscreen else "")
                   + BRACKETED_PASTE_ENABLE + "\033[?25l\033[?7l")
        if self.fullscreen:
            self.welcome_focused = True
            self.invalidate_fullscreen()
            self.refresh_cell_aspect()
        self.bottom_frame_key = None
        self.activity_render_key = None
        self.dirty = True


    def leave_terminal(self) -> None:
        if not getattr(self, "terminal_modes_active", False):
            return
        self.terminal_modes_active = False
        try:
            if not self.fullscreen:
                self.clear_activity_sidebar()
                if not getattr(self, "overlay_screen_active", False):
                    self.clear_bottom_area()
        except OSError:
            pass
        try:
            actions = BRACKETED_PASTE_DISABLE + "\033[r\033[?7h\033[?25h\033[0m"
            if self.fullscreen:
                actions = "\033[?1000l\033[?1006l\033[?1004l" + actions
            if self.fullscreen or getattr(self, "overlay_screen_active", False):
                actions += "\033[?1049l"
            self.write(actions + ("" if self.fullscreen else "\n"))
        except OSError:
            # The peer can close its PTY before it receives the mode resets.
            pass
        finally:
            self.welcome_mouse = False
            self.hide_welcome()
            self.overlay_screen_active = False
            self.activity_painted = None
            if self.old_termios is not None:
                try:
                    termios.tcsetattr(self.stdin_fd, termios.TCSANOW, self.old_termios)
                except termios.error:
                    pass


    def refresh_cell_aspect(self) -> None:
        self.welcome_cell_query_until = 0.0
        override = welcome_art.cell_aspect_override()
        if override is not None:
            self.welcome_cell_aspect = override
            return
        try:
            rows, columns, x_pixels, y_pixels = struct.unpack(
                "HHHH", fcntl.ioctl(self.stdout_fd, termios.TIOCGWINSZ, bytes(8)))
        except OSError:
            rows = columns = x_pixels = y_pixels = 0
        if rows and columns and x_pixels and y_pixels:
            aspect = y_pixels * columns / (x_pixels * rows)
            if 0.75 <= aspect <= 4:
                self.welcome_cell_aspect = aspect
                return
        if self.welcome_eligible():
            self.welcome_cell_query_until = time.monotonic() + 0.5
            self.write("\033[16t")


    def request_terminal_resize(self) -> None:
        self.terminal_resize_requested = True


    def request_terminal_interrupt(self) -> None:
        self.put_event(("terminal_interrupt",))


    def run_terminal_owner_loop(self) -> None:
        self.ui_owner_thread_id = threading.get_ident()
        try:
            self.render(force=True)
            self.start_session_services()
            while self.running:
                if getattr(self, "terminal_suspend_requested", False):
                    self.terminal_suspend_requested = False
                    self.leave_terminal()
                    os.kill(os.getpid(), signal.SIGSTOP)
                    if not self.running:
                        break
                    if not getattr(self, "terminal_input_suspended", False):
                        self.old_termios = termios.tcgetattr(self.stdin_fd)
                        self.enter_terminal()
                if self.backend.terminal_handoff:
                    self.drain_events()
                    if not self.transport_input_ready():
                        time.sleep(0.03)
                        continue
                self.drain_terminal_flags()
                handled_input = self.handle_ready_input(timeout=0.0)
                if not self.running:
                    break
                if handled_input:
                    self.render_input_echo()
                self.drain_events()
                if not self.running:
                    break
                now_ts = time.monotonic()
                # Refresh elapsed/delayed status even when the companion link
                # is unavailable and no model or command events arrive.
                if self.current_voice_job_status() and int(now_ts) != getattr(self, 'voice_status_tick', None):
                    self.voice_status_tick = int(now_ts)
                    self.dirty = True
                if self.backend.background_services:
                    self.maybe_retry_deferred_maintenance(now_ts)
                active_work = (
                    self.generating
                    or self.maintaining
                    or self.study_running
                    or self.report_running
                    or self.foreground_running
                    or self.kv_notice_active(now_ts)
                )
                timeout = 0.0 if handled_input or self.dirty else (0.04 if active_work else 0.12)
                blink_delay = self.welcome_render_delay(now_ts)
                if blink_delay is not None:
                    timeout = min(timeout, blink_delay)
                    self.dirty |= blink_delay == 0
                handled_wait_input = self.handle_ready_input(timeout=timeout)
                if not self.running:
                    break
                if handled_wait_input:
                    self.render_input_echo()
                if self.dirty or (active_work and now_ts - self.last_render > 0.08):
                    self.render()
        except BaseException as exc:
            if not isinstance(exc, OSError) or exc.errno not in {errno.EIO, errno.ENXIO}:
                self.ui_owner_thread_error = exc
            self.running = False


    def drain_terminal_flags(self) -> None:
        if getattr(self, "terminal_resize_requested", False):
            self.terminal_resize_requested = False
            self.bottom_frame_key = None
            self.activity_render_key = None
            if getattr(self, "fullscreen", False):
                self.invalidate_fullscreen()
                self.refresh_cell_aspect()
            self.dirty = True


    def write(self, text: str) -> None:
        pending = memoryview(text.encode("utf-8", errors="replace"))
        while pending:
            pending = pending[os.write(self.stdout_fd, pending):]


    def read_key(self) -> str | Paste | MousePress | CellSize:
        if not hasattr(self, "terminal_input"):
            self.terminal_input = TerminalInput()
        key = self.terminal_input.pop(time.monotonic())
        if key is not None:
            return key
        readable, _writeable, _errors = select.select([self.stdin_fd], [], [], 0)
        if not readable:
            return ""
        data = os.read(self.stdin_fd, 4096)
        if not data:
            self.running = False
            return ""
        self.terminal_input.feed(data, time.monotonic())
        return self.terminal_input.pop(time.monotonic()) or "input-pending"


    def voice_operation(self, request: dict):
        server = getattr(self, "voice_server", None)
        if server is None:
            raise ValueError("voice is unavailable")
        identity = {"session": server.directory.name, "conversation": self.conv["id"]}
        operation = request["operation"]
        if operation == "ping":
            return {**identity, "features":["speech-job-status-v1", "speech-meter-v1", "dictation-playback-v1"]}
        if operation == "draft.playback":
            offer = self.dictation_playback_offer()
            requested = offer is not None and getattr(self, "voice_playback_offer", None) == offer
            self.voice_playback_offer = None
            return {**identity, "offer_id": offer, "requested": requested}
        if operation == "draft.get":
            if request.get("value") == {"settle_input": True}:
                # The companion holds subsequent PTY bytes until its F8
                # draft request has replied. Settle earlier bytes here.
                if getattr(self, "ui_owner_thread_id", None) != threading.get_ident():
                    raise ValueError("editor input is unavailable")
                deadline = time.monotonic() + 0.5
                for _ in range(4096):
                    if (time.monotonic() >= deadline or not self.running
                            or getattr(self, "terminal_input_suspended", False)
                            or self.backend.terminal_handoff and self.transport_authenticating()):
                        raise ValueError("editor input is unavailable")
                    key = self.read_key()
                    if not key:
                        break
                    self.handle_terminal_key(key)
                else:
                    raise ValueError("editor input is busy")
                if self.terminal_input.buffer or self.terminal_input.in_paste:
                    raise ValueError("editor input is incomplete")
                burst = getattr(self, "paste_burst", None)
                if burst is not None:
                    for event in burst.feed("f8", time.monotonic()):
                        if event != "f8":
                            self.dispatch_terminal_input(event)
                if not self.running or self.conv["id"] != identity["conversation"]:
                    raise ValueError("draft view changed")
                identity["input_settled"] = True
            return {**identity, "text": self.input_buffer, "cursor": self.cursor,
                    "digest": hashlib.sha256(self.input_buffer.encode()).hexdigest()}
        if operation == "answer.get":
            backend = getattr(self, "backend", None)
            if (getattr(backend, "remote_application", False)
                    and (backend.closed.is_set() or not self.running)):
                return None
            answer = getattr(self, "voice_answer", None)
            return answer if answer and answer["conversation"] == self.conv["id"] else None
        if operation == "draft.offer":
            value = request["value"]
            text = value["text"]
            if not isinstance(text, str) or len(text.encode()) > 4 * 1024 * 1024:
                raise ValueError("invalid dictation")
            if any(ord(c) < 32 and c not in "\n\t" or 127 <= ord(c) <= 159 for c in text):
                raise ValueError("terminal controls refused")
            if value["snapshot"]["session"] != identity["session"]:
                raise ValueError("wrong dictation session")
            snapshot = value["snapshot"]
            prior = snapshot.get("text")
            if (not isinstance(prior, str) or len(prior.encode()) > 4 * 1024 * 1024
                    or snapshot.get("digest") != hashlib.sha256(prior.encode()).hexdigest()
                    or not isinstance(snapshot.get("conversation"), str)
                    or type(snapshot.get("cursor")) is not int
                    or not 0 <= snapshot["cursor"] <= len(prior)):
                raise ValueError("invalid dictation snapshot")
            if not text.strip():
                self.show_voice_notice("no speech detected; nothing inserted or submitted")
                return {"pending": False}
            offer_id = value.get('offer_id')
            if offer_id is not None:
                if not isinstance(offer_id, str) or not __import__('re').fullmatch('[a-f0-9]{32}', offer_id):
                    raise ValueError('invalid dictation offer')
                offers = getattr(self, 'voice_offers', collections.deque(maxlen=128))
                self.voice_offers = offers
                if offer_id in offers:
                    return {"pending": self.voice_pending is not None}
                offers.append(offer_id)
            self.voice_pending = value
            self.show_voice_notice("dictation ready; F11 inserts; F7 plays the recording"
                                   if value.get("audio_replay") is True else
                                   "dictation ready; F11 inserts at your cursor; Enter still submits")
            return {"pending": True}
        if operation == "notice":
            value = request["value"]
            if isinstance(value, dict):
                validate_notice(value, identity['session'])
                job = value['job']
                previous = getattr(self, 'voice_job', None)
                if job is not None:
                    if previous and (job['sequence'] < previous['sequence'] or
                            (job['sequence'] == previous['sequence'] and job['token'] != previous['token'])):
                        return {'shown':False}
                    self.voice_job = job.copy()
                    self.voice_job_received = time.monotonic()
                    self.dirty = True
                if (job is not None and value['progress_only'] and not job['pending']
                        and job['phase'] not in ('playing','paused')
                        and (previous is None or previous['phase'] != job['phase'])):
                    label = 'TTS' if job['kind'] == 'tts' else 'Dictation'
                    self.show_voice_notice(label + ' ' + job['phase'], conversation=job['conversation'])
                if not value['progress_only'] and value['text']:
                    self.show_voice_notice(value['text'], conversation=job['conversation'] if job else None)
            else:
                if not isinstance(value, str) or len(value) > 240:
                    raise ValueError("invalid voice notice")
                self.show_voice_notice(value)
            return {"shown": True}
        raise ValueError("unsupported voice operation")

    def respond_voice_request(self, request, outgoing):
        """Revalidate canonical speech without blocking the remote input owner."""
        if request.get("operation") != "answer.get":
            return False
        backend = getattr(self, "backend", None)
        server = getattr(self, "voice_server", None)
        if (server is None or not self.running or self.generating or
                (getattr(backend, "remote_application", False) and backend.closed.is_set())):
            outgoing.put_nowait(None)
            return True
        target = getattr(self, "history_speech", None)
        answer = getattr(self, "voice_answer", None)
        conversation = self.conv["id"]
        if target is None and (not answer or answer["conversation"] != conversation):
            outgoing.put_nowait(None)
            return True
        # Playback requires fresh canonical authority, including cache replay.
        resolver = getattr(self, "resolve_voice_answer", None)
        if (resolver is None or (getattr(backend, "remote_application", False)
                and 'selected-history-v1' not in backend.hello.get('features', []))):
            self.show_voice_notice('canonical speech validation is unavailable; upgrade the native service')
            outgoing.put_nowait(None)
            return True
        def resolved(value):
            import json
            from .voice import MAX_FRAME
            current = (self.running and not self.generating and self.conv["id"] == conversation
                and not (getattr(backend, "remote_application", False) and backend.closed.is_set())
                and (target is getattr(self, "history_speech", None) if target is not None
                     else answer == getattr(self, "voice_answer", None)))
            if current and isinstance(value, dict) and value.get('busy') is True:
                try:
                    outgoing.put_nowait({'busy':True})
                except __import__('queue').Full:
                    pass
                return  # Temporary contention preserves the exact selection.
            result = None
            if current and isinstance(value, dict) and "text" in value and value.get("complete") is True:
                result = {"session": server.directory.name, "conversation": conversation,
                    "turn": value["message_id"], "revision": value["digest"], "text": value["text"]}
                if target is not None:
                    result["play_request"] = target["play_request"]
                if len(json.dumps(result, ensure_ascii=True).encode()) > MAX_FRAME - 1024:
                    result = None  # Explicitly refuse; never truncate visible speech.
            if result is None and target is not None and current:
                self.history_speech = None
                self.show_voice_notice("selected speech is unavailable or changed; select the message again")
            try:
                outgoing.put_nowait(result)
            except __import__('queue').Full:
                pass
        try:
            if target is not None:
                accepted = target["source"].resolve(target["selection"]["token"], "speak", resolved)
            else:
                accepted = resolver(answer["turn"], hashlib.sha256(answer["text"].encode()).hexdigest(), resolved)
            if accepted is False:
                resolved({'busy':True})  # Temporary enqueue/callback capacity.
        except HistoryViewBusy:
            resolved({'busy':True})
        except (RuntimeError, ValueError, OSError):
            resolved(None)
        return True

    def show_voice_notice(self, text, *, conversation=None):
        text = "".join(c for c in text if c.isprintable())[:240]
        if conversation is not None and conversation != self.conv.get('id'):
            self.dirty = True
            return  # A late job cannot label a different conversation's feed.
        self.activity_snapshot()  # Fence the local feed to this conversation.
        feed = getattr(self, "activity_feed", None)
        self.voice_activity_anchor = feed.snapshot()[1] if feed is not None else []
        self.voice_status = text
        self.voice_activity_feed.sink("Speech")("phase", "", text)
        self.dirty = True

    def current_voice_job_status(self) -> str:
        job = getattr(self, 'voice_job', None)
        if job is None:
            return ''
        return job_status(job, self.conv.get('id'),
                          received=getattr(self, 'voice_job_received', time.monotonic()))

    def current_voice_status(self) -> str:
        active = self.current_voice_job_status()
        conversation = self.conv.get("id")
        notice = (getattr(self, "voice_status", "") if conversation and
                  getattr(self, "voice_activity_conversation", None) == conversation else "")
        if not active or not notice or notice.split(';', 1)[0] in active:
            return active or notice
        return f"{active} · {notice}"

    def microphone_status(self, width: int) -> str:
        job = getattr(self, 'voice_job', None)
        if (not job or job['phase'] != 'recording' or job['conversation'] != self.conv.get('id')
                or 'mic_levels' not in job):
            return ''
        levels = job['mic_levels'] if time.monotonic() - self.voice_job_received < 1.5 else []
        return microphone_status_line(levels, width, block_glyphs=os.environ.get('TERM', '').startswith('foot'))

    def current_activity_status(self) -> str:
        if not any(getattr(self, flag, False) for flag in (
            'generating', 'maintaining', 'study_running', 'report_running', 'foreground_running', 'cwd_indexing',
        )):
            return ''
        feed = getattr(self, "activity_feed", None)
        entries = feed.snapshot()[1] if feed is not None else []
        if not entries:
            return ''
        title = strip_ansi(entries[-1]['title'])
        return ''.join(char for char in title if char.isprintable())[:96]

    def activity_snapshot(self):
        """Local speech survives remote feed replacement; no new wire fields."""
        feed = getattr(self, "activity_feed", None)
        revision, entries = feed.snapshot() if feed is not None else (0, [])
        conversation = self.conv["id"]
        if getattr(self, "voice_activity_conversation", None) != conversation:
            self.voice_activity_conversation = conversation
            self.voice_activity_feed = activity.ActivityFeed()
            self.voice_status = ""
        speech_revision, speech = self.voice_activity_feed.snapshot()
        # Keep a short speech tail alongside the bounded reasoning feed.
        # A later reasoning/phase update must remain the live tail rather than
        # getting hidden below an older speech job's notices.
        entries = (entries + speech[-12:] if entries == getattr(self, "voice_activity_anchor", [])
                   else speech[-12:] + entries)
        while (len(entries) > activity.MAX_ENTRIES or
               sum(len(row["text"]) + len(row["title"]) for row in entries) > activity.MAX_TOTAL_CHARS):
            entries.pop(0)
        return (revision, speech_revision, conversation), entries


    def dictation_playback_offer(self) -> str | None:
        for offer in (getattr(self, "voice_pending", None), getattr(self, "voice_draft_offer", None)):
            if (offer and offer.get("audio_replay") is True and offer.get("offer_id")
                    and offer["snapshot"]["conversation"] == self.conv["id"]):
                return offer["offer_id"]
        return None


    def handle_voice_command(self, action: str) -> None:
        if action == "playback":
            if offer := self.dictation_playback_offer():
                self.voice_playback_offer = offer
                self.show_voice_notice("checking recording for playback")
            else:
                self.show_voice_notice("no recording available for this draft")
        elif action == "insert" and getattr(self, "voice_pending", None):
            value = self.voice_pending
            if value["snapshot"]["conversation"] != self.conv["id"]:
                self.append("system", "Dictation belongs to another conversation; switch back or /voice discard.")
                return
            before, cursor = self.input_buffer, self.cursor
            spans = list(getattr(self, "pasted_spans", []))
            self.replace_input(cursor, cursor, value["text"], fold=True)
            self.voice_draft_offer = value
            self.voice_undo = {"conversation": self.conv["id"], "before": before,
                               "cursor": cursor, "after": self.input_buffer, "spans": spans,
                               "offer": value}
            self.voice_pending = None
            self.voice_playback_offer = None
            self.show_voice_notice("dictation inserted; F7 plays the recording; F12 undoes insertion"
                                   if value.get("audio_replay") is True else
                                   "dictation inserted; review before Enter; F12 undoes this insertion")
        elif action == "undo" and getattr(self, "voice_undo", None):
            undo = self.voice_undo
            if undo["conversation"] != self.conv["id"] or undo["after"] != self.input_buffer:
                self.append("system", "Draft changed after dictation; undo refused to preserve your edits.")
                return
            self.input_buffer, self.cursor = undo["before"], undo["cursor"]
            self.pasted_spans = undo["spans"]
            self.voice_undo = None
            if self.voice_pending is None:
                self.voice_pending = undo["offer"]
                self.show_voice_notice("dictation insertion undone; F11 reinserts or /voice discard clears it")
            else:
                self.show_voice_notice("dictation insertion undone; newer dictation is still pending")
        elif action == "discard":
            self.voice_pending = None
            self.voice_draft_offer = None
            if undo := getattr(self, "voice_undo", None):
                undo["offer"] = {**undo["offer"], "audio_replay": False}
            self.voice_playback_offer = None
            self.show_voice_notice("dictation discarded")
        else:
            self.append("system", VOICE_HELP)
        self.dirty = True




    def reset_conversation_view(self) -> None:
        super().reset_conversation_view()
        if getattr(self, "fullscreen", False):
            self.reset_fullscreen_view()


    def close_overlay(self, *, notify_backend=True) -> None:
        self.proposal_review = None
        self.selected_message = self.message_menu = self.message_confirmation = None
        self.selection_pending = False
        self.history_browser = None
        self.history_browser_delta = 0
        self.overlay_title = None
        self.overlay_lines = None
        self.overlay_scroll = 0
        self.active_report_token = 0
        if getattr(self, "fullscreen", False):
            self.invalidate_fullscreen()
        if getattr(self, "overlay_screen_active", False):
            try:
                self.write("\033[?1049l")
            except Exception:
                pass
            self.overlay_screen_active = False
            self.bottom_rows_rendered = 0
            self.bottom_cursor_row_offset = 0
            self.bottom_frame_key = None
        self.maybe_start_queued_prompt()
        if notify_backend and self.backend.remote_application:
            self.backend.overlay_closed(self)
        self.dirty = True




    def dropdown_options(self) -> list[dict]:
        key = (
            getattr(self, "input_buffer", ""),
            int(getattr(self, "cursor", 0) or 0),
        )
        now_value = time.monotonic()
        cache_seconds = float(getattr(self, "dropdown_cache_seconds", TUI_DROPDOWN_CACHE_SECONDS) or 0.0)
        if (
            cache_seconds > 0
            and getattr(self, "dropdown_cache_key", None) == key
            and now_value < float(getattr(self, "dropdown_cache_expires", 0.0) or 0.0)
        ):
            return list(getattr(self, "dropdown_cache_options", []))
        options = self.compute_dropdown_options()
        self.dropdown_cache_key = key
        self.dropdown_cache_options = list(options)
        self.dropdown_cache_expires = now_value + cache_seconds
        return list(options)


    def apply_dropdown(self, option: dict) -> None:
        kind = option["kind"]
        value = option["value"]
        if kind == "command":
            if value in self.simple_slash_commands():
                self.input_buffer = ""
                self.cursor = 0
                self.submit_text(value)
                return
            self.input_buffer = value + " "
            self.cursor = len(self.input_buffer)
            self.dropdown_index = 0
            self.dirty = True
            return
        first = self.input_buffer.lstrip().split()[0] if self.input_buffer.lstrip().split() else ""
        if kind == "project-page":
            self.input_buffer = f"/resume {value}"
            self.cursor = len(self.input_buffer)
            self.dropdown_index = 0
            self.dirty = True
            return
        if kind == "conversation":
            self.input_buffer = f"/resume {value}"
            self.cursor = len(self.input_buffer)
            self.submit_text(self.input_buffer)
            self.input_buffer = ""
            self.cursor = 0
            return
        if kind == "index":
            if first in {"/topic", "/deepen"}:
                self.input_buffer = f"/topic {value} "
                if first == "/deepen":
                    self.input_buffer = f"/deepen {value} "
                self.cursor = len(self.input_buffer)
            else:
                self.input_buffer = f"{first} {value}"
                self.cursor = len(self.input_buffer)
                self.submit_text(self.input_buffer)
                self.input_buffer = ""
                self.cursor = 0
            self.dropdown_index = 0
            self.dirty = True
            return
        if kind == "partial-index":
            self.input_buffer = f"{first} {value}"
            self.cursor = len(self.input_buffer)
            self.submit_text(self.input_buffer)
            self.input_buffer = ""
            self.cursor = 0
            return
        if kind == "topic":
            if first == "/topic-show":
                self.input_buffer = f"/topic-show {value}"
            else:
                self.input_buffer = f"/attach-topic {value}"
            self.cursor = len(self.input_buffer)
            self.submit_text(self.input_buffer)
            self.input_buffer = ""
            self.cursor = 0
        if kind == "dossier":
            if first == "/dossier-show":
                self.input_buffer = f"/dossier-show {value}"
            else:
                self.input_buffer = f"/attach-dossier {value}"
            self.cursor = len(self.input_buffer)
            self.submit_text(self.input_buffer)
            self.input_buffer = ""
            self.cursor = 0
        if kind == "skill":
            parts = self.input_buffer.lstrip().split()
            subcommand = parts[1] if len(parts) > 1 else "show"
            self.input_buffer = f"/skill {subcommand} {value}"
            self.cursor = len(self.input_buffer)
            if subcommand == "show":
                self.submit_text(self.input_buffer)
                self.input_buffer = ""
                self.cursor = 0
            else:
                self.dropdown_index = 0
                self.dirty = True
        if kind == "model-route":
            self.input_buffer = f"{first} {value}"
            self.cursor = len(self.input_buffer)
            self.dropdown_index = 0
            self.dirty = True
        if kind == "reasoning-preset":
            self.input_buffer = f"/reasoning {value}"
            self.cursor = len(self.input_buffer)
            self.submit_text(self.input_buffer)
            self.input_buffer = ""
            self.cursor = 0
        if kind == "chat-model":
            self.input_buffer = f"/model {value}"
            self.cursor = len(self.input_buffer)
            self.submit_text(self.input_buffer)
            self.input_buffer = ""
            self.cursor = 0


    def toggle_activity(self, visible=None) -> None:
        self.activity_visible = not getattr(self, "activity_visible", False) if visible is None else visible
        if not self.activity_visible:
            self.get_activity_view().follow()
        self.activity_render_key = None
        self.bottom_frame_key = None
        self.dirty = True


    def get_activity_view(self):
        if not hasattr(self, "activity_view"):
            self.activity_view = ActivityView()
        return self.activity_view


    def activity_chat_width(self, width: int) -> int:
        if getattr(self, "activity_visible", False) and width >= 100:
            return width - min(52, max(32, width // 3)) - 3
        return width


    def clear_activity_sidebar(self) -> None:
        if painted := getattr(self, "activity_painted", None):
            column, height = painted
            self.write(activity_sidebar_sequence([], column=column, height=height, clear=True))
            self.activity_painted = None


    def draw_activity_sidebar(self, width: int, height: int, *, force: bool = False) -> None:
        chat_width = self.activity_chat_width(width)
        if chat_width == width:
            if viewport := getattr(self, "transcript_viewport", None):
                viewport.sidebar = None
            return
        revision, entries = self.activity_snapshot()
        speech = self.current_voice_status()
        key = (revision, width, height, speech)
        placement = (chat_width + 2, height)
        if key != getattr(self, "activity_render_key", None):
            self.activity_render_rows = self.get_activity_view().render(entries, width - chat_width - 3, height,
                                                                       speech_status=speech)
            self.activity_render_key = key
        elif not force and getattr(self, "activity_painted", None) == placement:
            return
        self.write(activity_sidebar_sequence(self.activity_render_rows, column=placement[0], height=height))
        self.activity_painted = placement
        if viewport := getattr(self, "transcript_viewport", None):
            viewport.sidebar = (placement[0], self.activity_render_rows)


    def status_display(self, width: int, *, speech_fallback=False, max_rows=None) -> list[str]:
        now_value = time.monotonic()
        notice = KV_OFFLOAD_NOTICE_TEXT if self.kv_notice_visible(now_value) else ""
        report_running = int(getattr(self, "report_running", 0) or 0)
        foreground_running = int(getattr(self, "foreground_running", 0) or 0)
        report_status = str(getattr(self, "report_status", "") or "")
        foreground_status = str(getattr(self, "foreground_status", "") or "")
        idle_status = str(getattr(self, "status", "") or "")
        show_status = not getattr(self, "activity_visible", False) or speech_fallback
        project_name = self.conv.get("chat_project_name") or getattr(self, "cached_project_name", "")
        chat_title = str(self.conv.get("title", "Untitled"))
        lines = render_status_display_lines(
            title=f"{project_name} / {chat_title}" if project_name else chat_title,
            model_badge=self.display_model_badge(),
            width=width,
            idle_status=idle_status,
            generating=bool(getattr(self, "generating", False)),
            maintaining=bool(getattr(self, "maintaining", False)),
            report_running=report_running + foreground_running,
            report_status=report_status or foreground_status,
            maintenance_elapsed=int(now_value - getattr(self, "maintenance_phase_started", now_value)),
            maintenance_phase=str(getattr(self, "maintenance_status", "") or idle_status),
            pending_count=len(getattr(self, "pending_prompts", [])),
            proposal_count=self.conv.get("memory_proposal_count", len(self.conv.get("memory_review_proposals", []))),
            study_running=bool(getattr(self, "study_running", False)),
            study_elapsed=int(now_value - getattr(self, "study_phase_started", now_value)),
            study_status=str(getattr(self, "study_status", "study: idle")),
            study_status_label=self.study_status_label(),
            study_last_note=str(getattr(self, "study_last_note", "") or ""),
            attention_notice=notice,
            speech_status=self.current_voice_status() if show_status else "",
            activity_status=self.current_activity_status() if show_status else "",
        )
        mic = self.microphone_status(width)
        if max_rows is not None:
            lines = lines[:max(0, max_rows - bool(mic))]
        if mic:
            lines.append(mic)
        return lines


    def active_answer_reasoning(self) -> str:
        if hasattr(self, "activity_feed"):
            return ""  # The toggle controls reasoning visibility, including narrow terminals.
        if getattr(self, "answer_phase", "") != "thinking":
            return ""
        return getattr(self, "answer_reasoning", "")


    def sync_active_answer_transcript(
        self,
        width: int,
        height: int,
        *,
        reserved_rows: int = 1,
        final: bool = False,
    ) -> None:
        if self.answer_entry is None or not str(self.answer_entry.get("content", "")):
            return
        if not self.answer_stream_width:
            self.answer_stream_width = width
        # Keep the emission index stable. The viewport lays out these source
        # spans at the current width.
        lines = self.message_display_lines(self.answer_entry, self.answer_stream_width, reflow=True)
        target_count = len(lines) if final else max(0, len(lines) - 2)
        start = max(0, min(self.answer_stream_emitted_lines, target_count))
        rows = lines[start:target_count]
        if rows:
            self.append_transcript_rows(rows, width, height, reserved_rows)
            self.answer_stream_emitted_lines = target_count
        if final:
            self.rendered_message_ids.add(id(self.answer_entry))


    def flush_active_answer_transcript(self, content: str | None = None) -> None:
        if self.answer_entry is None:
            return
        if not hasattr(self, "stdout_fd"):
            return
        if content is not None:
            self.answer_entry["content"] = content
        if getattr(self, "fullscreen", False):
            self.dirty = self.transcript_dirty = True
            return
        size = self.terminal_size()
        width = max(40, size.columns)
        height = max(12, size.lines)
        content_width = max(20, width - 1)
        content_width = self.activity_chat_width(content_width)
        bottom_frame = self.bottom_area_frame(content_width, height)
        self.sync_active_answer_transcript(
            content_width,
            height,
            reserved_rows=len(bottom_frame[0]),
            final=True,
        )


    def live_answer_display(self, width: int) -> list[str]:
        if self.answer_entry is None or not self.generating:
            return []
        phase_started = self.answer_phase_started_monotonic or self.answer_started_monotonic or time.monotonic()
        status_entry = dict(self.answer_entry)
        status_entry["content"] = ""
        return render_live_answer_display_lines(
            status_entry,
            width,
            assistant_color=self.display_assistant_color(),
            answer_phase=getattr(self, "answer_phase", ""),
            answer_phase_elapsed=time.monotonic() - phase_started,
            answer_reasoning=self.active_answer_reasoning(),
        )


    def render_overlay_page(self, width: int, height: int) -> None:
        if not getattr(self, "fullscreen", False):
            self.clear_bottom_area()
        if not getattr(self, "fullscreen", False) and not getattr(self, "overlay_screen_active", False):
            self.write("\033[?1049h")
            self.overlay_screen_active = True
        # Overlays temporarily hide Activity as well as the ordinary footer.
        # Reserve a bounded speech footer so opening /help or a report cannot
        # make a running dictation appear to have stopped.
        speech = self.current_voice_status()
        mic = self.microphone_status(width)
        footer = wrap_display_line("Speech: " + speech, width) if speech else []
        footer = footer[:max(0, height // 3 - bool(mic))]
        if mic:
            footer.append(mic)
        content_height = max(1, height - len(footer))
        browser = getattr(self, "history_browser", None)
        menu = getattr(self, "message_menu", None)
        confirmation = getattr(self, "message_confirmation", None)
        if getattr(self, "proposal_review", None) is not None:
            rows = self.proposal_review.render(width, content_height)
        elif confirmation is not None:
            rows = wrap_display_line(confirmation[1]["preview"], width)
        elif menu is not None:
            selected = self.selected_message
            rows = wrap_display_line(f"Message {selected['ordinal'] + 1} · /{menu['query']} · Enter selects · Esc returns", width)
            choices = self.message_choices()
            labels = {"/fork": "fork through this message", "/speak": "speak this completed reply",
                      "/copy": "copy visible text", "/quote": "insert an editable quotation"}
            rows += [""] + [("› " if index == menu["index"] % len(choices) else "  ") + command + "  " + labels[command]
                            for index, command in enumerate(choices)]
            if not choices:
                rows.append("No matching message action.")
        elif browser is not None:
            header = wrap_display_line("History · Shift+↑/↓ selects · / actions · ↑/↓ PgUp/PgDn · End/Esc returns", width)
            try:
                body = browser.view(width, max(1, content_height - len(header) - 1),
                    self.message_display_lines, delta=self.history_browser_delta)
                self.history_browser_delta = 0
            except HistoryViewBusy:
                body = ["History is busy; try scrolling again."]
            except (HistoryViewUnavailable, OSError):
                browser.entries.clear()
                body = ["History unavailable or changed. Close and reopen to retry."]
            rows = header + [""] + body
        else:
            body_lines = self.overlay_display(width)
            rows, self.overlay_scroll = render_overlay_page_frame(body_lines, content_height, self.overlay_scroll)
        if footer:
            rows = rows[:content_height] + [""] * max(0, content_height - len(rows)) + footer
        self.write(render_overlay_page_sequence(rows, height))













    def handle_command(self, text: str) -> None:
        # Presentation and common controls have exactly one owner. Backend
        # dispatch supplies data and only its explicitly supported operations.
        for alias, command in self.backend.command_aliases.items():
            if text == alias or text.startswith(alias + " "):
                text = command + text[len(alias):]
                break
        if text in {"/help", "/tips"} and self.backend.command_rows is not None:
            self.open_overlay("Motoko tips" if text == "/tips" else "Motoko help",
                              self.mode_help_text())
        elif text == "/voice" or text.startswith("/voice "):
            self.handle_voice_command(text[len("/voice"):].strip())
        elif text == "/activity" or text.startswith("/activity "):
            value = text[len("/activity"):].strip().lower()
            if value not in {"", "on", "off"}:
                self.append("error", "usage: /activity [on|off]")
            else:
                self.toggle_activity(None if not value else value == "on")
        elif text in {"/exit", "/quit"}:
            self.stop_startup_discovery()
            self.close_for_exit()
            self.running = False
        elif text in {"/stop", "/cancel"}:
            if not self.stop_active_answer():
                self.append("system", "Motoko is not currently answering.")
        elif text in {"/", "/commands"}:
            if self.backend.command_rows is not None:
                self.open_overlay("Motoko commands", self.mode_help_text())
            else:
                self.append("system", self.compact_command_menu())
        elif text == "/resume" or text.startswith("/resume "):
            selector = text[len("/resume"):].strip() or None
            if selector == "next" and self.backend.paged_conversations:
                self.request_conversation_choices(next_page=True)
            elif selector is None or (selector.startswith("@") and not self.backend.paged_conversations):
                self.input_buffer = "/resume " + (selector or "")
                self.cursor, self.dropdown_index = len(self.input_buffer), 0
                self.status = "choose a conversation"
                self.request_conversation_choices()
                self.invalidate_dropdown_cache()
            else:
                self.resume_conversation_view(selector)
        elif text == "/memory proposals" and self.backend.command_rows is None:
            self.request_memory_proposals()
        elif text == "/history":
            self.open_history_browser()
        elif text == "/history older" and self.backend.paged_history:
            self.request_older_history()
        else:
            self.dispatch_service_command(text)
        self.dirty = True


    def open_history_browser(self) -> None:
        self.history_speech = None  # Navigation ends an earlier explicit speech target in both backends.
        source = self.history_view()
        if source is not None:
            self.open_overlay("Conversation history", "")
            self.history_browser = source
            self.history_browser_delta = -8

    def mode_help_text(self):
        lines = ["Motoko", "", *self.backend.mode_notices, "", "Commands:"]
        lines.extend("  " + command + ": " + description
                     for command, description in self.backend.command_rows)
        lines.extend(["", "Terminal controls:",
            "  Enter sends; Alt+Enter adds a newline. Pasted commands remain draft text.",
            "  Ctrl+A/E/B/F, Alt+B/F, Alt+Backspace, Ctrl+K/Y edit the draft.",
            "  Up/Down or Ctrl+P/N recall input or choose suggestions; Tab completes.",
            "  Page Up browses saved history; End or Esc returns to chat.",
            "  Ctrl+Page Up/Down scrolls the current full-screen transcript.",
            "  Shift+Up/Down selects messages; / opens Speak, Fork, Copy or Quote; Esc keeps your draft.",
            "  F6 toggles activity; Alt+Page Up/Down scrolls; Alt+End follows live activity.",
            "  Ctrl+C stops active work; Ctrl+C when idle or Ctrl+D exits.", "", VOICE_HELP])
        return "\n".join(lines)

    def enter_terminal_input_mode(self) -> None:
        tty.setcbreak(self.stdin_fd)
        mode = termios.tcgetattr(self.stdin_fd)
        mode[0] &= ~(termios.IXON | termios.ICRNL)
        mode[3] &= ~termios.ISIG
        termios.tcsetattr(self.stdin_fd, termios.TCSANOW, mode)

    def transport_input_ready(self) -> bool:
        # SSH/FIDO alone owns cooked /dev/tty during authentication. Rendering,
        # microphone notices and composer reads resume in this same frontend.
        authenticating = self.transport_authenticating()
        suspended = getattr(self, "terminal_input_suspended", False)
        if authenticating and not suspended:
            self.leave_terminal()
            self.terminal_input_suspended = True
        elif suspended and not authenticating:
            self.enter_terminal()
            self.terminal_input_suspended = False
        self.start_transport_worker()
        return not authenticating
