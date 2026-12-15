"""Synthetic stalled peers and bounded subprocess I/O; no model services."""

import contextlib
import json
import os
import pathlib
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from motoko_core.agentic import _collect_tool_io
from motoko_core.model_io import open_model_response, route_json_request
from motoko_core import slot_cache
from motoko_core.model_services import run_local_model_helper_process


@contextlib.contextmanager
def stalled_model(transport="tcp", phase="stream"):
    ready = threading.Event()
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        calls = 0
        slot_stalled = False

        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            type(self).calls += 1
            if phase.startswith("slot-"):
                _, action, waiting = phase.split("-")
                if f"action={action}" in self.path and not type(self).slot_stalled:
                    type(self).slot_stalled = True
                    if waiting == "body":
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(b'{"n_saved":')
                        self.wfile.flush()
                    ready.set()
                    release.wait(8)
                    return
                self.send_response(200)
                self.end_headers()
                if self.path.startswith("/slots"):
                    self.wfile.write(b'{"n_saved":1,"n_restored":1,"n_written":1}')
                elif payload.get("stream"):
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n')
                else:
                    self.wfile.write(b'{"choices":[{"message":{"content":"hello"}}]}')
                return
            first = type(self).calls == 1
            if first and phase == "headers":
                ready.set()
                release.wait(8)
                return
            self.send_response(200)
            # HTTP/1.0 detaches conn.sock, which must remain interruptible.
            self.send_header("Content-Type", "text/event-stream" if payload.get("stream") else "application/json")
            self.end_headers()
            if payload.get("stream"):
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n')
                self.wfile.write(b'data: {' if first else b'data: [DONE]\n\n')
            else:
                self.wfile.write(b'{"choices":[' if first else b'{"choices":[{"message":{"content":"hello"}}]}')
            self.wfile.flush()
            if first:
                ready.set()
                release.wait(8)

    class UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    with tempfile.TemporaryDirectory(prefix="mio-") as tmp:
        if transport == "unix":
            path = str(pathlib.Path(tmp) / "model.sock")
            server = UnixServer(path, Handler)
            endpoint = "unix://" + path
        else:
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.025}, daemon=True)
        thread.start()
        try:
            route = {"endpoint": endpoint, "route": "chat", "model": "synthetic", "request_policy": {}}
            if phase.startswith("slot-"):
                route["cache"] = {"prompt": True, "persistentSlotCache": True, "slotsEndpoint": True,
                                  "slotSavePath": str(pathlib.Path(tmp) / "slots"), "slotCacheMaxBytes": 1048576}
            yield route, ready
        finally:
            release.set()
            server.shutdown()
            server.server_close()
            thread.join(1)


def seed_slot_cache(route, conversation_id, namespace):
    slot_cache.upsert_slot_cache_record({
        "schema": slot_cache.SLOT_CACHE_SCHEMA_VERSION, "status": "saved",
        "conversation_id": conversation_id, "client_namespace": namespace,
        "route_fingerprint": slot_cache.route_slot_cache_fingerprint(route, client_namespace=namespace),
        "filename": slot_cache.slot_cache_filename(route, conversation_id, client_namespace=namespace),
        "file_size_bytes": 1,
    })


def test_slot_cache_cancellation(m):
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {
        "MOTOKO_STATE_HOME": tmp + "/state", "MOTOKO_CONFIG_HOME": tmp + "/config",
        "MOTOKO_SLOT_CACHE_MAX_BYTES": "1048576",
    }), mock.patch.object(m, "prepare_route_residency_for_request", return_value=[]):
        for transport in ("tcp", "unix"):
            for phase in ("headers", "json"):
                with stalled_model(transport, phase) as (route, ready):
                    event, errors = threading.Event(), []
                    def request():
                        try:
                            route_json_request(route, "/slots/0?action=restore", payload={"filename": "synthetic"},
                                               timeout=5, socket_activation_min_timeout=0, cancel_event=event)
                        except BaseException as exc:
                            errors.append(exc)
                    worker = threading.Thread(target=request, daemon=True)
                    worker.start()
                    assert ready.wait(2), errors
                    event.set()
                    worker.join(0.8)
                    assert not worker.is_alive(), (transport, phase)
                    assert len(errors) == 1 and str(errors[0]) == "__motoko_stopped__", errors
        for streaming in (False, True):
            for action in ("restore", "save"):
                for waiting in ("headers", "body"):
                    phase = f"slot-{action}-{waiting}"
                    with stalled_model("unix", phase) as (route, ready), mock.patch.multiple(
                        m, model_route=lambda *a, **k: route,
                        model_route_for_request=lambda *a, **k: (route, {}),
                    ):
                        event, errors = threading.Event(), []
                        conversation_id = phase + str(streaming)
                        namespace = m.CHAT_SLOT_CACHE_NAMESPACE_VERSION
                        if action == "restore":
                            seed_slot_cache(route, conversation_id, namespace)
                        kwargs = {"cancel_event": event, "slot_cache_context": {"conversation_id": conversation_id, "client_namespace": namespace}}
                        def request():
                            try:
                                if streaming:
                                    m.call_model_with_callback([{"role": "user", "content": "synthetic"}], on_token=lambda text: None, **kwargs)
                                else:
                                    m.call_model([{"role": "user", "content": "synthetic"}], stream=False, echo=False, **kwargs)
                            except BaseException as exc:
                                errors.append(exc)
                        worker = threading.Thread(target=request, daemon=True)
                        worker.start()
                        assert ready.wait(2), (phase, streaming, errors, m.read_last_model_call())
                        event.set()
                        worker.join(0.8)
                        assert not worker.is_alive(), (phase, streaming, "slot I/O retained residency")
                        assert len(errors) == 1 and str(errors[0]) == "__motoko_stopped__", errors
                        if action == "save":
                            assert m.read_last_model_call()["status"] == "failed", "cache cancellation left telemetry running"
                        # A real next request must reacquire the same route lease.
                        assert m.call_model([{"role": "user", "content": "next"}], stream=False, echo=False,
                                            slot_cache_context=kwargs["slot_cache_context"]) == "hello"


def test_slot_cache_helper_cancellation(m):
    with tempfile.TemporaryDirectory() as tmp:
        helper = pathlib.Path(tmp) / "helper"
        helper.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(20)\n")
        helper.chmod(0o700)
        for command in ("slot-cache-gc", "slot-cache-status"):
            event = threading.Event()
            timer = threading.Timer(0.1, event.set)
            timer.start()
            started = time.monotonic()
            try:
                run_local_model_helper_process(command, {"route": "synthetic"}, timeout=10, helper_path=str(helper), cancel_event=event)
                raise AssertionError("stalled cache helper unexpectedly completed")
            except RuntimeError as exc:
                assert str(exc) == "__motoko_stopped__", exc
            finally:
                timer.join()
            assert time.monotonic() - started < 1
        event = threading.Event()
        def cancelled(*args, **kwargs):
            event.set()
            raise RuntimeError("__motoko_stopped__")
        with mock.patch.object(m, "slot_cache_service_helper", cancelled):
            try:
                m.maybe_run_slot_cache_service_gc({"endpoint": "unix:///synthetic", "route": "chat"},
                                                {"budget_service_gc_required": True}, cancel_event=event)
                raise AssertionError("cache GC swallowed cancellation")
            except RuntimeError as exc:
                assert str(exc) == "__motoko_stopped__"


def test_stalled_model_cancellation(m):
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {
        "MOTOKO_STATE_HOME": tmp + "/state", "MOTOKO_CONFIG_HOME": tmp + "/config"
    }), mock.patch.object(m, "prepare_route_residency_for_request", return_value=[]):
        for transport in ("tcp", "unix"):
            for phase in ("headers", "stream", "json"):
                with stalled_model(transport, phase) as (route, ready):
                    event = threading.Event()
                    errors = []
                    callbacks = {"connection": None, "response": None}
                    def request():
                        try:
                            with m.open_model_response(
                                route, {"stream": phase != "json"}, timeout=5,
                                socket_activation_min_timeout=0, cancel_event=event,
                                on_connection=lambda value: callbacks.update(connection=value),
                                on_response=lambda value: callbacks.update(response=value),
                            ) as response:
                                if phase == "json":
                                    m.read_json_response(response)
                                else:
                                    list(m.iter_cancelable_response_lines(response, event))
                        except BaseException as exc:
                            errors.append(exc)
                    worker = threading.Thread(target=request, daemon=True)
                    worker.start()
                    assert ready.wait(2), (transport, phase, errors)
                    time.sleep(0.03)
                    started = time.monotonic()
                    event.set()
                    worker.join(0.8)
                    assert not worker.is_alive(), (transport, phase, "worker stuck")
                    assert time.monotonic() - started < 0.8
                    assert len(errors) == 1 and str(errors[0]) == "__motoko_stopped__", errors
                    assert callbacks == {"connection": None, "response": None}
                    # A second real request also proves the Unix residency lock
                    # was released before cancellation reached the caller.
                    with m.open_model_response(route, {"stream": False}, timeout=1, socket_activation_min_timeout=0) as response:
                        assert m.read_json_response(response) == "hello"


def test_bounded_tool_pipe_io(_m):
    for code, payload, mode in (
        ("import time; time.sleep(20)", b"x" * 2000000, "timeout"),
        ("import time; time.sleep(20)", b"x" * 2000000, "interrupted"),
        ("import os\nwhile True: os.write(1, b'x' * 65536)", b"{}", "output-limit"),
        ("import os\nwhile True: os.write(2, b'x' * 65536)", b"{}", "output-limit"),
        ("import sys; sys.stdin.close(); print('{}')", b"x" * 2000000, "completed"),
        ("import os,time\nif os.fork() == 0: time.sleep(20)\nelse: os._exit(0)", b"{}", "timeout"),
    ):
        event = threading.Event()
        proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True, bufsize=0)
        timer = threading.Timer(0.1, event.set) if mode == "interrupted" else None
        if timer:
            timer.start()
        start = time.monotonic()
        try:
            stdout, stderr, truncated, status = _collect_tool_io(
                proc, payload, deadline=start + 0.4, stdout_limit=2048,
                stderr_limit=1024, cancel_event=event,
            )
            assert status == mode, (mode, status, stdout, stderr)
            assert len(stdout) <= 2048 and len(stderr) <= 1024
            assert (status == "output-limit") == any(truncated.values())
            assert proc.poll() is not None
            assert time.monotonic() - start < 1.5
        finally:
            if timer:
                timer.cancel()
                timer.join()

    # Prove that cleanup stops a descendant even after its leader exits,
    # rather than merely closing our end of its output pipe.
    with tempfile.TemporaryDirectory() as tmp:
        trace = pathlib.Path(tmp) / "ticks"
        code = (
            "import os,time\n"
            "if os.fork() != 0: os._exit(0)\n"
            f"with open({str(trace)!r}, 'ab', buffering=0) as out:\n"
            " while True:\n  out.write(b'x'); time.sleep(0.01)\n"
        )
        proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True, bufsize=0)
        result = _collect_tool_io(proc, b"{}", deadline=time.monotonic() + 0.4,
                                  stdout_limit=1, stderr_limit=1, cancel_event=None)
        assert result[-1] == "timeout"
        size = trace.stat().st_size
        assert size > 0
        time.sleep(0.08)
        assert trace.stat().st_size == size, "descendant survived process-group cleanup"


def test_stalled_tls_handshake_cancellation(_m):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        ready, release, cancel = threading.Event(), threading.Event(), threading.Event()
        errors = []
        def peer():
            conn, _ = listener.accept()
            with conn:
                conn.recv(4096)
                ready.set()
                release.wait(3)
        def request():
            try:
                with open_model_response(
                    {"endpoint": f"https://127.0.0.1:{listener.getsockname()[1]}/", "route": "test"}, {},
                    timeout=5, unix_request_path="/", socket_activation_min_timeout=0,
                    model_loading_retry_seconds=0.01, cancel_event=cancel,
                ):
                    raise AssertionError("stalled TLS handshake unexpectedly completed")
            except BaseException as exc:
                errors.append(exc)
        server = threading.Thread(target=peer, daemon=True)
        worker = threading.Thread(target=request, daemon=True)
        server.start()
        worker.start()
        try:
            assert ready.wait(2), errors
            cancel.set()
            worker.join(0.8)
            assert not worker.is_alive()
            assert len(errors) == 1 and str(errors[0]) == "__motoko_stopped__", errors
        finally:
            release.set()
            server.join(1)
            worker.join(1)


def test_transport_errors_and_no_replay(_m):
    """Keep endpoint diagnostics and never replay a yielded response."""
    class Handler(BaseHTTPRequestHandler):
        calls = 0

        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            type(self).calls += 1
            if self.path == "/reset" or (self.path == "/retry" and type(self).calls == 1):
                return
            status, body = {
                "/error": (400, b"synthetic request exceeds context"),
                "/redirect": (307, b"redirect refused"),
            }.get(self.path, (200, b"{}"))
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            if status == 307:
                self.send_header("Location", "/trap")
            self.end_headers()
            self.wfile.write(body)

    class UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    def request(endpoint, path):
        return open_model_response(
            {"endpoint": endpoint, "request_path": path}, {}, timeout=0.2,
            unix_request_path=path, socket_activation_min_timeout=0,
            model_loading_retry_seconds=0.01,
        )

    with tempfile.TemporaryDirectory(prefix="mio-") as tmp:
        for transport in ("tcp", "unix"):
            Handler.calls = 0
            if transport == "unix":
                path = str(pathlib.Path(tmp) / "peer.sock")
                server = UnixServer(path, Handler)
                endpoint = "unix://" + path
            else:
                server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                endpoint = f"http://127.0.0.1:{server.server_port}"
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            worker.start()
            try:
                def url(path):
                    return endpoint if transport == "unix" else endpoint + path

                for path, expected in (("/error", "HTTP 400: synthetic request exceeds context"),
                                       ("/redirect", "HTTP 307: redirect refused")):
                    before = Handler.calls
                    with mock.patch.dict(os.environ, {"http_proxy": "http://127.0.0.1:1", "no_proxy": ""}):
                        try:
                            with request(url(path), path):
                                raise AssertionError("HTTP error was yielded as success")
                        except OSError as exc:
                            assert expected in str(exc), exc
                    assert Handler.calls == before + 1, "redirect/proxy changed the configured destination"
                    with mock.patch.dict(os.environ, {"http_proxy": "http://127.0.0.1:1", "no_proxy": ""}):
                        try:
                            route_json_request({"endpoint": url(path)}, path, payload={}, timeout=0.2,
                                               socket_activation_min_timeout=0)
                            raise AssertionError("auxiliary route followed a redirect or accepted an HTTP error")
                        except OSError as exc:
                            assert expected in str(exc), exc
                    assert Handler.calls == before + 2, "cache redirect/proxy changed the configured destination"

                before = Handler.calls
                try:
                    with request(url("/ok"), "/ok") as response:
                        assert response.read() == b"{}"
                        raise ConnectionResetError("synthetic consumer reset")
                except ConnectionResetError as exc:
                    assert str(exc) == "synthetic consumer reset"
                assert Handler.calls == before + 1, "consumer failure replayed a yielded response"

                if transport == "unix":
                    Handler.calls = 0
                    with request(endpoint, "/retry") as response:
                        assert response.read() == b"{}"
                    assert Handler.calls == 2
                    try:
                        with request(endpoint, "/reset"):
                            raise AssertionError("disconnected peer unexpectedly responded")
                    except OSError as exc:
                        assert "transient" in str(exc) and "retr" in str(exc), exc
            finally:
                server.shutdown()
                server.server_close()
                worker.join(1)
