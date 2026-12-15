"""Presentation-only selected-message controls for the original terminal UI."""
from __future__ import annotations

import base64
import os
import shutil
import subprocess
import uuid

from .history_view import HistoryViewBusy, HistoryViewUnavailable


def copy_text(text, write):
    """Explicit clipboard gesture, without a shell or new runtime dependency."""
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
        subprocess.run(["wl-copy", "--type", "text/plain;charset=utf-8"], input=text.encode(),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2, check=True)
    elif os.environ.get("TMUX") and shutil.which("tmux"):
        # Do not send private text to every attached client. Resolve the exact
        # pane's session and require one attached destination before copying.
        pane = os.environ.get("TMUX_PANE", "")
        if not pane.startswith("%") or not pane[1:].isdigit():
            raise ValueError("clipboard destination is unavailable")
        session = subprocess.check_output(["tmux", "display-message", "-p", "-t", pane, "#{session_id}"],
                                          stderr=subprocess.DEVNULL, timeout=2).decode().strip()
        clients = subprocess.check_output(["tmux", "list-clients", "-F", "#{session_id} #{client_tty}"],
                                          stderr=subprocess.DEVNULL, timeout=2).decode().splitlines()
        targets = [row.split(" ", 1)[1] for row in clients if row.startswith(session + " ")]
        if len(targets) != 1:
            raise ValueError("copy needs one attached terminal client; use terminal selection instead")
        subprocess.run(["tmux", "load-buffer", "-w", "-t", targets[0], "-"], input=text.encode(),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2, check=True)
    elif os.environ.get("TERM", "").startswith("foot"):
        write("\033]52;c;" + base64.b64encode(text.encode()).decode("ascii") + "\a")
    else:
        raise ValueError("clipboard is unavailable here; use terminal selection instead")


class MessageControls:
    def reset_conversation_view(self):
        self.selected_message = self.message_menu = self.message_confirmation = None
        self.selection_pending = False
        self.history_speech = None
        super().reset_conversation_view()

    def select_message(self, direction):
        if getattr(getattr(self, "backend", None), "prompt", None) is not None:
            self.status = "answer or cancel the native confirmation before selecting history"
            self.dirty = True
            return
        if getattr(self, "selection_pending", False):
            return
        if self.overlay_lines is not None and getattr(self, "history_browser", None) is None:
            self.status = "close this report before selecting a message"
            self.dirty = True
            return
        if getattr(self, "history_browser", None) is None:
            self.open_history_browser()
        source = getattr(self, "history_browser", None)
        if source is None or not hasattr(source, "select"):
            self.status = "selected-message actions are unavailable in this mode"
            return
        self.selection_pending = True
        conversation = self.conv["id"]
        def result(selected):
            self.selection_pending = False
            if selected is False:
                return  # Refused/unsupported/enqueue failure leaves selection intact.
            if self.conv["id"] != conversation or self.history_browser is not source:
                return
            self.selected_message = selected
            self.history_speech = None
            self.message_menu = self.message_confirmation = None
            self.history_browser_delta = 0
            if selected is None:
                self.close_overlay()
            self.dirty = True
        try:
            source.select(direction, result)
        except (HistoryViewBusy, HistoryViewUnavailable, RuntimeError, OSError, ValueError) as error:
            self.selection_pending = False
            self.append("system", str(error) or "message selection unavailable")

    def message_choices(self):
        selected = getattr(self, "selected_message", None) or {}
        choices = ["/fork", "/copy", "/quote"]
        if selected.get("role") == "assistant":
            choices.insert(0, "/speak")
        query = (getattr(self, "message_menu", None) or {}).get("query", "").lstrip("/")
        return [value for value in choices if value[1:].startswith(query)]

    def handle_selected_key(self, key):
        if key in {"shift-up", "shift-down"}:
            self.select_message(-1 if key == "shift-up" else 1)
            return True
        menu = getattr(self, "message_menu", None)
        confirmation = getattr(self, "message_confirmation", None)
        if confirmation is not None:
            if key == "escape":
                self.message_confirmation = None
            elif key in {"\r", "\n"}:
                source, value = confirmation
                self.message_confirmation = None
                try:
                    source.confirm_fork(value["confirmation"], self)
                    self.close_overlay()
                except (RuntimeError, ValueError, OSError) as error:
                    self.append("system", str(error))
            self.dirty = True
            return True
        if menu is not None:
            if key == "escape":
                self.message_menu = None
            elif key in {"up", "down"}:
                menu["index"] += -1 if key == "up" else 1
            elif key in {"\r", "\n", "\t"}:
                choices = self.message_choices()
                if choices:
                    choice = choices[menu["index"] % len(choices)]
                    if key == "\t":
                        menu["query"], menu["index"] = choice[1:], 0
                    else:
                        self.perform_message_action(choice)
            elif key in {"\x7f", "\b"}:
                menu["query"] = menu["query"][:-1]
                menu["index"] = 0
            elif len(key) == 1 and key.isprintable():
                menu["query"] += key
                menu["index"] = 0
            self.dirty = True
            return True
        if getattr(self, "selected_message", None) is not None:
            if key == "/":
                self.message_menu = {"query": "", "index": 0}
                self.dirty = True
                return True
            if len(key) == 1 and key.isprintable():
                self.close_overlay()
                # The very same key now edits the untouched composer draft.
                return False
        return False

    def perform_message_action(self, action):
        selected, source = dict(self.selected_message), self.history_browser
        self.message_menu = None
        conversation = self.conv["id"]
        draft = (self.input_buffer, self.cursor, getattr(self, "draft_revision", 0))
        def current():
            return (self.conv["id"] == conversation and self.history_browser is source
                    and self.selected_message == selected)
        def result(value):
            if current() and isinstance(value, dict) and value.get('busy') is True:
                if action == '/speak':
                    self.show_voice_notice('History is busy; speech was not submitted; retry Speak.')
                else:
                    self.append('system', 'History is busy; retry this message action.')
                self.dirty = True
                return
            if not current() or not isinstance(value, dict) or "text" not in value:
                return
            if action == "/quote":
                if draft != (self.input_buffer, self.cursor, getattr(self, "draft_revision", 0)):
                    self.append("system", "Draft changed while loading the quotation; select Quote again.")
                    return
                quote = "\n".join("> " + line for line in value["text"].split("\n")) + "\n"
                self.close_overlay()
                self.replace_input(self.cursor, self.cursor, quote, fold=True)
                self.status = "quotation inserted; review before Enter"
            elif action == "/copy":
                try:
                    copy_text(value["text"], self.write)
                    self.status = "message copied"
                except (ValueError, OSError, subprocess.SubprocessError) as error:
                    self.status = str(error) if isinstance(error, ValueError) else "clipboard unavailable; use terminal selection"
            elif action == "/speak":
                server = getattr(self, "voice_server", None)
                if server is None:
                    self.append("system", "Start Motoko with --voice to speak messages.")
                    return
                self.history_speech = {"source": source, "selection": selected,
                                       "play_request": uuid.uuid4().hex}
                self.close_overlay()
                self.show_voice_notice("speech requested for the selected message")
            self.dirty = True
        try:
            if action == "/fork":
                if self.generating or self.maintaining or self.command_work_running() or self.pending_prompts:
                    self.append("system", "finish or stop active work and clear queued prompts before forking")
                    return
                def preview(value):
                    if current() and isinstance(value, dict) and "confirmation" in value:
                        self.message_confirmation = (source, value)
                        self.dirty = True
                source.prepare_fork(preview)
            else:
                source.resolve(selected["token"], action[1:], result)
        except (HistoryViewBusy, RuntimeError, ValueError, OSError) as error:
            if action == '/speak' and isinstance(error, HistoryViewBusy):
                self.show_voice_notice('History is busy; speech was not submitted; retry Speak.')
            else:
                self.append("system", str(error) or "message action unavailable")
