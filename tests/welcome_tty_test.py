"""Exercise the production terminal owner and native editor on a private tmux PTY."""
from __future__ import annotations

import fcntl
import os
import pty
from pathlib import Path
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BRAILLE = re.compile(r"[\u2801-\u28ff]")
ANSWER = "Synthetic answer complete"


def run_native_fixture(directory):
    # Preserve the actual terminal, editor, event dispatch and history. Only
    # background maintenance and the model producer are replaced.
    os.environ.update(MOTOKO_SOURCE=str(ROOT / "motoko"), HOME=str(directory),
                      MOTOKO_STATE_HOME=str(directory / "state"),
                      MOTOKO_CONFIG_HOME=str(directory / "config"))
    os.environ.pop("MOTOKO_VOICE_DIRECTORY", None)
    os.chdir(directory)
    from motoko_regression import load_motoko

    m = load_motoko()
    conv = m.new_conversation("Welcome test")
    m.save_conversation(conv)
    (directory / "initial-id").write_text(conv["id"])
    ui = m.MotokoTui(conv)
    ui.start_session_services = lambda: None
    ui.start_maintenance = lambda **kwargs: None

    def respond(_text):
        partial = "".join(f"Synthetic stream row {n:03}\n" for n in range(100))
        ui.put_event(("token", partial))

        def finish():
            deadline = time.monotonic() + 12
            while not (directory / "finish-stream").exists() and time.monotonic() < deadline:
                time.sleep(.025)
            ui.put_event(("token", ANSWER))
            ui.put_event(("done", partial + ANSWER, []))

        threading.Thread(target=finish, daemon=True).start()

    ui.launch_answer = respond
    original = termios.tcgetattr(0)
    leave = ui.leave_terminal

    def record_release():
        leave()
        with (directory / "released").open("a") as record:
            record.write(f"{original == termios.tcgetattr(0)}\n")

    ui.leave_terminal = record_release
    (directory / "pid").write_text(str(os.getpid()))
    try:
        ui.run()
    finally:
        (directory / "restoration").write_text(str(original == termios.tcgetattr(0)))


def run_remote_fixture(directory):
    sys.path.insert(0, str(ROOT))
    from motoko_core.application_commands import CAPABILITIES
    from motoko_core.remote_application import RemoteApplication

    class FixtureChannel:
        def send(self, _value):
            pass

        def receive(self, timeout):
            time.sleep(timeout)
            if (directory / "disconnect").exists():
                raise EOFError("synthetic peer disconnected")
            return None

    hello = {"kind": "hello", "session": "fixture", "capabilities": CAPABILITIES,
             "commands": [], "simple_commands": []}
    fields = {"conversation": {"id": "fresh", "title": "Remote test"}, "welcome_dismissed": False}
    state = {"kind": "state", "sequence": 1, "reset": True, "fields": fields,
             "message_count": 0, "messages": []}
    ui = RemoteApplication(FixtureChannel(), hello, state, close=lambda: None)
    original = termios.tcgetattr(0)
    ui.run()
    (directory / "restoration").write_text(str(original == termios.tcgetattr(0)))


def ink(text):
    return {(x, y): line[x] for y, line in enumerate(text.splitlines())
            for x in range(len(line)) if BRAILLE.fullmatch(line[x])}


class WelcomeTerminalTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="motoko-welcome-")))
        self.prefix = ["tmux", "-u", "-S", str(self.directory / "sock"), "-f", "/dev/null"]
        self.addCleanup(lambda: self.tmux("kill-server", check=False))
        self.tmux("new-session", "-d", "-s", "probe", "-x", "150", "-y", "68",
                  sys.executable, str(Path(__file__).resolve()), "--native", str(self.directory))
        self.first = self.wait_screen(lambda screen: len(ink(screen)) > 100)

    def tmux(self, *args, check=True):
        return subprocess.run([*self.prefix, *args], check=check, capture_output=True,
                              text=True, timeout=6).stdout

    def wait_screen(self, predicate):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            screen = self.tmux("capture-pane", "-p", "-t", "probe")
            if predicate(screen):
                return screen
            time.sleep(.015)
        self.fail("Timed out waiting for the welcome screen. Final rows: " + repr(screen[-1000:]))

    def keys(self, *keys):
        self.tmux("send-keys", "-t", "probe", *keys)

    def raw(self, data):
        self.tmux("send-keys", "-t", "probe", "-H", *(f"{b:02x}" for b in data))

    def command(self, text):
        self.tmux("send-keys", "-t", "probe", "-l", text)
        self.wait_screen(lambda screen: text in screen and not ink(screen))
        # Keep the test Enter outside the user's unmarked-paste burst window.
        time.sleep(.25)
        self.keys("Enter")

    def assert_restored(self):
        result = self.directory / "restoration"
        deadline = time.monotonic() + 5
        while not result.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertTrue(result.exists(), "terminal owner failed to exit")
        self.assertEqual(result.read_text(), "True")

    def test_blink_draft_resize_and_focus(self):
        opening = ink(self.first)
        target_x, target_y = next(iter(opening))
        for code in (2, 4, 32, 64):
            self.raw(f"\033[<{code};{target_x + 1};{target_y + 1}M".encode())
        self.raw(b"\033[<0;1;1M")
        self.assertEqual(opening, ink(self.tmux("capture-pane", "-p", "-t", "probe")))
        self.raw(f"\033[<0;{target_x + 1};{target_y + 1}M".encode())
        self.wait_screen(lambda text: bool(ink(text)) and ink(text) != opening)
        self.wait_screen(lambda text: ink(text) == opening)
        self.raw(b"\033[O")
        self.wait_screen(lambda screen: not ink(screen))
        self.raw(b"\033[I")
        self.wait_screen(lambda screen: ink(screen) == opening)

        self.raw(b"\033[200~" + "Ébauche".encode() + b"\033[201~")
        self.wait_screen(lambda screen: "Ébauche" in screen and not ink(screen))
        self.keys("C-u")
        self.wait_screen(lambda screen: ink(screen) == opening)
        self.tmux("resize-window", "-t", "probe", "-x", "80", "-y", "68")
        narrow = ink(self.wait_screen(lambda screen: bool(ink(screen)) and ink(screen) != opening
                                      and max(map(len, screen.splitlines())) <= 80))
        self.assertLess(max(x for x, _ in narrow), max(x for x, _ in opening))
        self.tmux("resize-window", "-t", "probe", "-x", "30", "-y", "14")
        self.wait_screen(lambda screen: not ink(screen))
        self.keys("C-c")
        self.assert_restored()

    def test_submit_history_new_resume_and_exit(self):
        self.command("Welcome test prompt")
        self.wait_screen(lambda screen: "Synthetic stream row 099" in screen and not ink(screen))
        self.tmux("resize-window", "-t", "probe", "-x", "80", "-y", "45")
        self.wait_screen(lambda screen: len(screen.splitlines()) == 45 and "Synthetic stream row 099" in screen)
        (self.directory / "finish-stream").touch()
        self.wait_screen(lambda screen: ANSWER in screen and not ink(screen))
        self.keys("PageUp")
        self.wait_screen(lambda screen: "history" in screen.lower() and not ink(screen))
        self.keys("Escape")
        self.wait_screen(lambda screen: ANSWER in screen and not ink(screen))
        self.tmux("resize-window", "-t", "probe", "-x", "150", "-y", "68")
        self.command("/new Second")
        self.wait_screen(lambda screen: bool(ink(screen)))
        self.command("/stop")
        self.wait_screen(lambda screen: "currently answering" in screen and not ink(screen))
        initial_id = (self.directory / "initial-id").read_text()
        self.command("/resume " + initial_id)
        self.wait_screen(lambda screen: ANSWER in screen and not ink(screen))
        self.assertEqual(self.tmux("display-message", "-p", "-t", "probe", "#{alternate_on}").strip(), "1")
        self.keys("C-d")
        self.assert_restored()
        for path in (self.directory / "state").rglob("*.json"):
            self.assertIsNone(BRAILLE.search(path.read_text()), path.name)

class WelcomeJobControlTests(unittest.TestCase):
    def test_suspend_resume_and_hangup(self):
        # tmux resumes a stopped pane child. Use a PTY with our own parent
        # to verify that the owner actually stops with cooked termios.
        with tempfile.TemporaryDirectory(prefix="motoko-welcome-job-") as name:
            directory = Path(name)
            master, slave = pty.openpty()
            original = termios.tcgetattr(slave)
            try:
                fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 68, 150, 1200, 1156))
                env = {**os.environ, "TERM": "xterm-256color"}
                child = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--native", name],
                    stdin=slave, stdout=slave, stderr=slave, env=env,
                    start_new_session=True,
                )
                try:
                    output = bytearray()

                    def wait_bytes(marker, count=1):
                        deadline = time.monotonic() + 5
                        while output.count(marker) < count and time.monotonic() < deadline:
                            if select.select([master], [], [], .05)[0]:
                                output.extend(os.read(master, 65536))
                        self.assertGreaterEqual(output.count(marker), count)

                    wait_bytes("\u28ff".encode())
                    os.kill(child.pid, signal.SIGTSTP)
                    wait_bytes(b"\033[?1049l")
                    deadline = time.monotonic() + 5
                    stopped = False
                    while not stopped and time.monotonic() < deadline:
                        _, state = os.waitpid(child.pid, os.WNOHANG | os.WUNTRACED)
                        stopped = os.WIFSTOPPED(state)
                        if not stopped:
                            time.sleep(.02)
                    self.assertTrue(stopped)
                    self.assertEqual(os.WSTOPSIG(state), signal.SIGSTOP)
                    self.assertEqual((directory / "released").read_text().splitlines()[0], "True")
                    os.kill(child.pid, signal.SIGCONT)
                    wait_bytes(b"\033[?1049h", 2)
                    os.kill(child.pid, signal.SIGHUP)
                    wait_bytes(b"\033[?1049l", 2)
                    self.assertEqual(child.wait(timeout=5), 0)
                    self.assertEqual((directory / "restoration").read_text(), "True")
                    self.assertEqual(termios.tcgetattr(slave), original)
                finally:
                    if child.poll() is None:
                        child.kill()
                        child.wait()
            finally:
                os.close(master)
                os.close(slave)


    def test_remote_disconnect_releases_modes_and_keeps_unsent_draft(self):
        with tempfile.TemporaryDirectory(prefix="motoko-welcome-remote-") as name:
            directory = Path(name)
            master, slave = pty.openpty()
            original = termios.tcgetattr(slave)
            try:
                fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 68, 150, 1200, 1156))
                env = {**os.environ, "TERM": "xterm-256color"}
                env.pop("MOTOKO_VOICE_DIRECTORY", None)
                child = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--remote", name],
                    stdin=slave, stdout=slave, stderr=slave, env=env,
                )
                try:
                    def read_through(marker):
                        captured = bytearray()
                        deadline = time.monotonic() + 5
                        while marker not in captured and time.monotonic() < deadline:
                            if select.select([master], [], [], .05)[0]:
                                captured.extend(os.read(master, 65536))
                        self.assertTrue(marker in captured, repr(captured[-512:]))
                        return bytes(captured)

                    read_through("\u28ff".encode())
                    draft = b"Remote unsent draft"
                    os.write(master, b"\033[200~" + draft + b"\033[201~")
                    read_through(draft)
                    (directory / "disconnect").touch()
                    output = read_through(b"Unsubmitted draft:\r\n" + draft)
                    self.assertIn(b"\033[?1049l", output)
                    for mode in (b"1000l", b"1006l", b"1004l", b"2004l", b"25h", b"7h"):
                        self.assertIn(b"\033[?" + mode, output)
                    self.assertEqual(child.wait(timeout=5), 0)
                    self.assertEqual((directory / "restoration").read_text(), "True")
                    self.assertEqual(termios.tcgetattr(slave), original)
                finally:
                    if child.poll() is None:
                        child.kill()
                        child.wait()
            finally:
                os.close(master)
                os.close(slave)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--native":
        run_native_fixture(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == "--remote":
        run_remote_fixture(Path(sys.argv[2]))
    else:
        unittest.main()
