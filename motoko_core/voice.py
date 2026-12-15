"""Optional data-only companion bridge. Audio/ML stay outside Motoko.

The deployment owns directory/group authorization and the external audio origin.
Requests are posted to the existing input owner, never handled as chat commands.
No method here submits a prompt, invokes a tool or starts a microphone.
"""
import json
import os
from pathlib import Path
import queue
import socket
import stat
import threading

MAX_FRAME = 64 * 1024 * 1024
VOICE_CONTROLS = [
    ("F9 or Ctrl+Alt+R", "start/stop microphone recording in the local audio companion"),
    ("F7 or /voice playback", "play or stop the original recording before sending the dictation"),
    ("F11 or /voice insert", "insert pending dictation; edit before Enter submits"),
    ("F12 or /voice undo", "undo the insertion and make the dictation available to F11 again if the draft has not changed"),
    ("F10", "play/pause/resume; replay the completed audio while the companion retains it"),
    ("F6", "speech progress joins reasoning in Activity; hidden Activity keeps speech in the status line"),
    ("/voice discard", "discard pending dictation"),
    ("Playback", "manual by default; autoplay requires explicit session opt-in"),
    ("Ctrl+R", "retains native input history"),
]
VOICE_HELP = "Voice (requires the local audio companion):\n" + "\n".join(
    "  " + key + ": " + description for key, description in VOICE_CONTROLS)


class VoiceServer:
    def __init__(self, directory, post):
        self.directory, self.post = Path(directory), post
        mode = self.directory.lstat()
        if (not self.directory.is_absolute() or self.directory.is_symlink()
                or not stat.S_ISDIR(mode.st_mode) or mode.st_uid != os.getuid()
                or mode.st_mode & 0o007):
            raise ValueError('voice directory must be an approved account-private directory')
        self.path = self.directory / 'bridge.sock'
        if self.path.exists() or self.path.is_symlink():
            raise ValueError('voice session already exists')
        self.socket = socket.socket(socket.AF_UNIX)
        self.socket.bind(str(self.path))
        os.chmod(self.path, 0o660)
        self.socket.listen(4)
        self.socket.settimeout(.2)
        self.closed, self.owner = threading.Event(), None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while not self.closed.is_set():
            try:
                sock, _ = self.socket.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with sock:
                self.owner = sock
                sock.settimeout(15)
                with sock.makefile('rwb', buffering=0) as stream:
                    try:
                        while not self.closed.is_set():
                            line = stream.readline(MAX_FRAME + 1)
                            if not line:
                                break
                            if len(line) > MAX_FRAME or not line.endswith(b'\n'):
                                raise ValueError('voice frame limit')
                            request = json.loads(line)
                            if (not isinstance(request, dict) or set(request) - {'id', 'operation', 'value'}
                                    or not isinstance(request.get('id'), str) or len(request['id']) != 32
                                    or request.get('operation') not in {
                                        'ping', 'draft.get', 'draft.offer', 'draft.playback', 'answer.get', 'notice'}):
                                raise ValueError('voice request refused')
                            result = queue.Queue(1)
                            self.post(request, result)
                            response = result.get(timeout=3)
                            raw = json.dumps({'id': request['id'], 'result': response}, ensure_ascii=True).encode() + b'\n'
                            if len(raw) > MAX_FRAME:
                                raise ValueError('voice response limit')
                            sock.sendall(raw)
                    except (OSError, ValueError, queue.Empty):
                        pass
                self.owner = None

    def close(self):
        self.closed.set()
        self.socket.close()
        if self.owner is not None:
            try:
                self.owner.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.thread.join(1)
        self.path.unlink(missing_ok=True)
