"""Ephemeral, bounded live activity. Never part of prompts or persisted state.

Observers are scoped to a TUI worker, not global model I/O or diagnostics.
Only the model's separate reasoning channel is displayed as reasoning.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import functools
import json
import os
import socket
import threading
import uuid


_observer = contextvars.ContextVar("motoko_activity_observer", default=None)
_phase = contextvars.ContextVar("motoko_activity_phase", default="")
MAX_ENTRIES = 48
MAX_ENTRY_CHARS = 8192
MAX_TOTAL_CHARS = 32768


@contextlib.contextmanager
def observe(callback):
    token = _observer.set(callback)
    phase_token = _phase.set("")
    try:
        yield
    finally:
        _phase.reset(phase_token)
        _observer.reset(token)


def watching():
    return _observer.get() is not None


def phase(text):
    text = str(text)
    _phase.set(text)
    if callback := _observer.get():
        callback("phase", "", text)


def model_reasoning(route):
    """Start a labeled call, returning a sink independent of later phase changes."""
    callback = _observer.get()
    if callback is None:
        return None
    key = uuid.uuid4().hex
    callback("model", key, f"{_phase.get() or 'Model call'} · {route}")
    return lambda text: callback("reasoning", key, text)


def bind(func):
    """Copy the observer into one thread/pool submission, never share a Context."""
    context = contextvars.copy_context()
    @functools.wraps(func)
    def run(*args, **kwargs):
        return context.run(func, *args, **kwargs)
    return run


class ActivityFeed:
    """A small thread-safe tail; streaming never enqueues unbounded UI events."""

    def __init__(self):
        self.lock = threading.Lock()
        self.entries = collections.deque()
        self.revision = 0
        self.epoch = 0

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.epoch += 1
            self.revision += 1

    def sink(self, label):
        epoch = self.epoch
        def append(kind, key, text):
            with self.lock:
                if epoch != self.epoch:
                    return
                text = str(text)[-MAX_ENTRY_CHARS:]
                if kind == "reasoning":
                    entry = next((row for row in reversed(self.entries) if row["key"] == key), None)
                    if entry is None:
                        # A call outlived the retained tail or a view reset.
                        return
                    entry["text"] = (entry["text"] + text)[-MAX_ENTRY_CHARS:]
                else:
                    title = f"{label} · {text}"[:512]
                    if self.entries and kind == "phase" and self.entries[-1]["title"] == title:
                        return
                    self.entries.append({"key": key, "kind": kind, "title": title, "text": ""})
                while (len(self.entries) > MAX_ENTRIES or
                       sum(len(row["text"]) + len(row["title"]) for row in self.entries) > MAX_TOTAL_CHARS):
                    self.entries.popleft()
                self.revision += 1
        return append

    def snapshot(self):
        with self.lock:
            return self.revision, [dict(row) for row in self.entries]


class Relay:
    """Best-effort private IPC for an isolated worker; never stdout or disk.

    Nonblocking datagrams bound buffering and keep observation from stalling a
    worker. Dropped live deltas have no effect on its result or cancellation.
    """

    def __enter__(self):
        self.callback = _observer.get()
        self.reader = self.writer = None
        if self.callback is not None:
            self.reader, self.writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            self.reader.setblocking(False)
            self.writer.setblocking(False)
        return self

    def configure(self, env):
        env.pop("MOTOKO_ACTIVITY_FD", None)
        if self.writer is None:
            return {}
        env["MOTOKO_ACTIVITY_FD"] = str(self.writer.fileno())
        return {"pass_fds": (self.writer.fileno(),)}

    def poll(self):
        if self.reader is None:
            return
        for _ in range(64):
            try:
                data = self.reader.recv(32768)
            except BlockingIOError:
                break
            try:
                kind, key, text = json.loads(data)
                if kind in {"phase", "model", "reasoning"} and isinstance(key, str) and isinstance(text, str):
                    self.callback(kind, key[:128], text[:MAX_ENTRY_CHARS])
            except (ValueError, TypeError):
                continue

    def __exit__(self, *exc):
        try:
            self.poll()
        finally:
            for sock in (self.reader, self.writer):
                if sock is not None:
                    sock.close()


@contextlib.contextmanager
def observe_child():
    descriptor = os.environ.pop("MOTOKO_ACTIVITY_FD", "")
    if not descriptor:
        yield
        return
    with socket.socket(fileno=int(descriptor)) as channel:
        def send(kind, key, text):
            # Keep UTF-8 payloads below the datagram receive limit.
            for start in range(0, max(1, len(text)), 2048):
                data = json.dumps([kind, key, text[start:start + 2048]], ensure_ascii=False).encode("utf-8")
                try:
                    channel.send(data)
                except OSError:
                    return
        with observe(send):
            phase("Memory proposals")
            yield
