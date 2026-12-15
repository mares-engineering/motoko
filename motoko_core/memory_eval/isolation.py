"""Fail-closed evaluation state and subprocess boundary, before facade import."""
from __future__ import annotations

import json
import os
import pathlib
import selectors
import subprocess
import sys
import time
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[2]


def environment(directory):
    directory = pathlib.Path(directory).resolve()
    # No environment-copy-then-blacklist: no proxies, credentials, user Python,
    # model overrides, profile path, document roots or background-study controls.
    env = {"PATH": os.defpath, "LANG": "C.UTF-8", "TZ": "UTC", "PYTHONDONTWRITEBYTECODE": "1"}
    for name, child in {"HOME": "home", "XDG_CONFIG_HOME": "xdg-config", "XDG_STATE_HOME": "xdg-state",
                        "XDG_CACHE_HOME": "cache", "XDG_DATA_HOME": "data", "XDG_RUNTIME_DIR": "runtime",
                        "TMPDIR": "tmp", "MOTOKO_STATE_HOME": "state", "MOTOKO_CONFIG_HOME": "config"}.items():
        path = directory / child
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.is_symlink():
            raise ValueError("evaluation directories cannot be links")
        env[name] = str(path)
    env.update(MOTOKO_BACKGROUND_PROFILE="0", MOTOKO_TUI="0", MOTOKO_VECTOR_RETRIEVAL="0",
               MOTOKO_VECTOR_RERANK="0", MOTOKO_EVALUATION_ROOT=str(directory))
    (directory / "evaluation-root.json").write_text('{"schema":"memory-eval-isolation-v1"}\n')
    return env


def install_guard(directory):
    directory = pathlib.Path(directory).resolve()
    if os.environ.get("MOTOKO_EVALUATION_ROOT") != str(directory):
        raise RuntimeError("missing explicit evaluation root")
    for name in ("HOME", "MOTOKO_STATE_HOME", "MOTOKO_CONFIG_HOME", "XDG_CACHE_HOME", "TMPDIR"):
        path = pathlib.Path(os.environ.get(name, "/missing-eval-state"))
        if not path.is_dir() or path.is_symlink() or not path.resolve().is_relative_to(directory):
            raise RuntimeError("evaluation path missing or escaped; no fallback allowed")
    if json.loads((directory / "evaluation-root.json").read_text()).get("schema") != "memory-eval-isolation-v1":
        raise RuntimeError("invalid evaluation root")
    read_roots = [directory, ROOT / "motoko_core", ROOT / "skills", pathlib.Path(sys.base_prefix).resolve()]
    # Nix splits Python and extension libraries into immutable store packages.
    if pathlib.Path(sys.base_prefix).is_relative_to("/nix/store"):
        read_roots.append(pathlib.Path("/nix/store"))
    denied = []

    def record_denial(event, path=None):
        # Report code locations, never an attempted private filename or contents.
        target = "outside-evaluation-allowlist"
        if isinstance(path, (str, bytes, os.PathLike)):
            resolved = pathlib.Path(os.fsdecode(path)).resolve()
            if resolved.is_relative_to(ROOT):
                target = "repository/" + str(resolved.relative_to(ROOT))
        frames, frame = [], sys._getframe(1)
        while frame is not None and len(frames) < 8:
            frames.append(pathlib.Path(frame.f_code.co_filename).name + ":" + frame.f_code.co_name)
            frame = frame.f_back
        denied.append({"event": event, "target_class": target, "callers": frames})

    def permitted(value, write=False):
        if isinstance(value, int):
            return True  # Already-open standard streams and tempfile descriptors.
        if not isinstance(value, (str, bytes, os.PathLike)):
            return False
        raw = os.fsdecode(value)
        if raw == ":memory:":
            return True
        if raw.startswith("file:"):
            raw = urllib.parse.unquote(urllib.parse.urlsplit(raw).path)
        path = pathlib.Path(raw).resolve()
        # Even repository-owned answer keys must not become evidence through an
        # accidental self-code lookup. The worker needs only its own bootstrap
        # modules; fixture generators, scorers and committed keys are denied.
        evaluation_code = ROOT / "motoko_core/memory_eval"
        if path.is_relative_to(ROOT / "tests") or path.is_relative_to(ROOT / "docs"):
            return False
        if path.is_relative_to(evaluation_code) and path.name not in {"__init__.py", "worker.py", "isolation.py"}:
            return False
        return path.is_relative_to(directory) if write else path == ROOT / "motoko" or any(path.is_relative_to(root) for root in read_roots)

    def audit(event, args):
        path, write = None, False
        if event == "open":
            path = args[0]
            mode = args[1]
            flags = args[2] or 0
            # Durable saves fsync ancestor directory descriptors; this neither
            # lists them nor reads files. Directory enumeration remains denied.
            if flags & getattr(os, "O_DIRECTORY", 0) and directory.is_relative_to(pathlib.Path(path).resolve()):
                return
            write = bool((isinstance(mode, str) and any(c in mode for c in "wax+")) or
                         flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        elif event in {"os.listdir", "os.scandir"}:
            path = args[0] if args else os.getcwd()
        elif event == "sqlite3.connect":
            path, write = args[0], True
        elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.chmod"}:
            path, write = args[0], True
        elif event in {"os.rename", "os.link", "os.symlink"}:
            if not all(permitted(v, True) for v in args[:2]):
                record_denial(event)
                raise PermissionError("evaluation filesystem boundary")
        elif event.startswith("socket.") or event in {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn"}:
            record_denial(event)
            raise PermissionError("evaluation worker cannot use network or spawn processes")
        if path is not None and not permitted(path, write):
            record_denial(event, path)
            raise PermissionError("evaluation filesystem boundary: " + event + " (" + ("write" if write else "read") + ")")
    sys.addaudithook(audit)
    return denied


class Worker:
    """Serial JSON-lines protocol. Model I/O belongs solely to the parent."""
    def __init__(self, directory, *, timeout=120):
        self.directory = pathlib.Path(directory).resolve()
        self.timeout = timeout
        env = environment(self.directory)
        self.process = subprocess.Popen([sys.executable, "-I", "-S", "-B",
            str(ROOT / "motoko_core/memory_eval/worker.py"), str(self.directory)],
            cwd=self.directory, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, start_new_session=True)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        try:
            if self.read(time.monotonic()+timeout).get("type") != "ready":
                raise RuntimeError("worker did not become ready")
        except BaseException:
            self.close()
            raise

    def read(self, deadline):
        if not self.selector.select(max(.001, deadline-time.monotonic())):
            raise TimeoutError("evaluation worker deadline")
        line = self.process.stdout.readline(16 * 1024 * 1024)
        if not line or not line.endswith("\n"):
            raise RuntimeError("evaluation worker protocol closed or exceeded byte limit")
        return json.loads(line)

    def request(self, value, model=None):
        deadline = time.monotonic()+self.timeout
        self.send(value)
        model_error = None
        model_diagnostics = []
        while True:
            frame = self.read(deadline)
            if frame["type"] == "model":
                try:
                    if model is None:
                        raise RuntimeError("inference is disabled")
                    result = model(frame)
                    self.send({"value": result})
                except Exception as exc:
                    from .transport import error_metadata
                    model_error = type(exc).__name__
                    model_diagnostics.append({**error_metadata(exc), "purpose": frame.get("purpose", "reader")})
                    self.send({"error": "inference-unavailable"})
            elif frame["type"] == "result":
                if model_error:
                    frame["error"] = model_error
                    frame["model_errors"] = model_diagnostics
                return frame
            else:
                raise RuntimeError("evaluation worker: " + frame.get("error_type", "invalid frame") +
                                   ": " + frame.get("detail", ""))

    def send(self, value):
        self.process.stdin.write(json.dumps(value, ensure_ascii=False)+"\n")
        self.process.stdin.flush()

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=3)
        self.selector.close()
        for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
            pipe.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
