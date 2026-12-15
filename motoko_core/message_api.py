"""Bounded structured access to the native conversation engine; stdlib only.

Deployment owns peer identity, approval credentials, sockets and confinement.
No request field selects a path, model, executable, environment or command.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import pwd
import re
import select
import signal
import socket
import socketserver
import sqlite3
import stat
import struct
import subprocess
import sys
import threading
import time
import uuid

FRAME = 65536
RESPONSE = 262144
CATALOG = 2 * 1024 * 1024
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}")
ROUTE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}")


class Refusal(Exception):
    def __init__(self, status="unavailable", code="unavailable"):
        self.status, self.code = status, code


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Refusal("denied", "invalid_request")
        result[key] = value
    return result


def decode(raw, *, limit=FRAME):
    if len(raw) > limit:
        raise Refusal("denied", "request_too_large")
    try:
        return json.loads(raw, object_pairs_hook=unique_object,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (ValueError, UnicodeError, RecursionError):
        raise Refusal("denied", "invalid_request") from None


def request(raw):
    data = decode(raw)
    if not isinstance(data, dict) or data.get("version") != 1 or type(data.get("version")) is not int:
        raise Refusal("denied", "invalid_request")
    try:
        if str(uuid.UUID(data["request_id"])) != data["request_id"]:
            raise ValueError()
    except (KeyError, ValueError, TypeError, AttributeError):
        raise Refusal("denied", "invalid_request") from None
    op = data.get("op")
    fields = {"version", "request_id", "op"}
    if op == "chat":
        fields |= {"conversation_id", "text"}
        text = data.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 8192:
            raise Refusal("denied", "invalid_request")
    elif op == "application":
        pass  # Admission is separate from existing-conversation messaging.
    elif op in ("history", "list"):
        fields |= {"before", "limit"}
        limit = data.get("limit", 20)
        if type(limit) is not int or not 1 <= limit <= 20:
            raise Refusal("denied", "invalid_request")
        if op == "history":
            fields.add("conversation_id")
        if "before" in data:
            before = data["before"]
            if op == "list":
                if not isinstance(before, str) or not ID.fullmatch(before):
                    raise Refusal("denied", "invalid_request")
            elif (not isinstance(before, dict) or set(before) != {"revision", "position"}
                  or type(before["revision"]) is not int or before["revision"] < 0
                  or not isinstance(before["position"], list) or len(before["position"]) != 3
                  or any(type(x) is not int or x < -1 or x > 2**63-1 for x in before["position"])):
                raise Refusal("denied", "invalid_request")
    else:
        raise Refusal("denied", "invalid_request")
    if set(data) - fields or (op not in ("list", "application") and (not isinstance(data.get("conversation_id"), str)
                                               or not ID.fullmatch(data["conversation_id"]))):
        raise Refusal("denied", "invalid_request")
    return data


def response(data, status="ok", *, result=None, code=None):
    value = {"version": 1, "request_id": data.get("request_id"), "status": status,
             "retryable": status == "busy"}
    if "conversation_id" in data:
        value["conversation_id"] = data["conversation_id"]
    if result is not None:
        value["result"] = result
    if code:
        value["code"] = code
    return value


def encode(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    if len(raw) > RESPONSE:
        raw = json.dumps(response(value, "unavailable", code="response_too_large")).encode() + b"\n"
    return raw


def private(path, *, directory=False):
    info = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise Refusal(code="private_state_unavailable")


def policy(path):
    source = Path(path).resolve(strict=True)
    info = source.stat()
    if not source.is_relative_to("/nix/store") or info.st_uid != 0 or info.st_mode & 0o022:
        raise Refusal(code="policy_unavailable")
    data = decode(source.read_bytes())
    expected = {"version", "principal", "peer_user", "socket", "approval_file",
                "inference_directory", "request_seconds", "max_receipts"}
    optional = {"application_session", "application_seconds", "admitted_catalog", "settings_helper"}
    if (set(data) - optional != expected or data["version"] != 1
            or not ID.fullmatch(data["principal"]) or not ID.fullmatch(data["peer_user"])
            or type(data["request_seconds"]) is not int or not 1 <= data["request_seconds"] <= 1800
            or type(data["max_receipts"]) is not int or not 1 <= data["max_receipts"] <= 100000):
        raise Refusal(code="policy_unavailable")
    if (type(data.get('application_session', False)) is not bool
            or type(data.get('application_seconds', 28800)) is not int
            or not 300 <= data.get('application_seconds', 28800) <= 43200):
        raise Refusal(code="policy_unavailable")
    for field in ("socket", "approval_file", "inference_directory"):
        if not isinstance(data[field], str) or not Path(data[field]).is_absolute():
            raise Refusal(code="policy_unavailable")
    return data


def systemd_credential(path, info):
    # systemd uses a private read-only credential mount with root ownership and
    # a service-user ACL, rather than a normal user-owned 0600 file.
    if os.environ.get("CREDENTIALS_DIRECTORY") != str(path.parent):
        return False
    parent = path.parent.lstat()
    return (info.st_uid == 0 and info.st_gid == 0 and stat.S_IMODE(info.st_mode) == 0o440
            and stat.S_ISDIR(parent.st_mode) and parent.st_uid == 0 and parent.st_gid == 0
            and stat.S_IMODE(parent.st_mode) == 0o550
            and bool(os.statvfs(path).f_flag & os.ST_RDONLY))


def approved(config):
    path = Path(config["approval_file"])
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid not in (0, os.getuid())
                or (info.st_mode & 0o077 and not systemd_credential(path, info))):
            raise Refusal(code="approval_unavailable")
        data = decode(file.read(FRAME+1))
    if (isinstance(data, dict) and set(data) == {"version", "principal", "scope"}
            and type(data["version"]) is int and data["version"] == 2
            and data["principal"] == config["principal"] and data["scope"] == "all"):
        return None  # Explicit owner approval; never inferred from an empty list.
    if (not isinstance(data, dict) or set(data) != {"version", "principal", "conversations"}
            or data["version"] != 1 or data["principal"] != config["principal"]
            or not isinstance(data["conversations"], list) or len(data["conversations"]) > 100
            or any(not isinstance(cid, str) or not ID.fullmatch(cid) for cid in data["conversations"])
            or len(set(data["conversations"])) != len(data["conversations"])):
        raise Refusal(code="approval_unavailable")
    return sorted(data["conversations"])


def load_native():
    source = Path(__file__).resolve().parents[1] / "motoko"
    loader = importlib.machinery.SourceFileLoader("motoko_message_api_runtime", str(source))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    native = importlib.util.module_from_spec(spec)
    loader.exec_module(native)
    return native


def constrain_models(native, config):
    path = native.local_models_path().resolve(strict=True)
    info = path.stat()
    if not path.is_relative_to("/nix/store") or info.st_uid != 0 or info.st_mode & 0o022:
        raise Refusal(code="local_catalog_unavailable")
    with path.open("rb") as file:
        data = decode(file.read(CATALOG+1), limit=CATALOG)
    allowed = set()
    root = config["inference_directory"].rstrip("/")
    for name, row in data.get("routes", {}).items():
        endpoint = f"unix://{root}/{name}.sock"
        if (not ROUTE.fullmatch(name) or row.get("endpoint") != endpoint
                or row.get("socket") != f"{root}/{name}.sock" or not row.get("modelId")):
            raise Refusal(code="local_catalog_unavailable")
        allowed.add((endpoint, row["modelId"]))
    if not allowed:
        raise Refusal(code="local_catalog_unavailable")
    def check(row):
        if (row.get("endpoint"), row.get("model")) not in allowed:
            raise Refusal(code="local_route_unavailable")
    original_route = native.model_route_for_request
    def route(*args, **kwargs):
        row, governor = original_route(*args, **kwargs)
        check(row)
        return row, governor
    original_open = native.open_model_response
    def open_response(row, *args, **kwargs):
        check(row)
        return original_open(row, *args, **kwargs)
    native.model_route_for_request = route
    native.open_model_response = open_response


class Receipts:
    """No automatic expiry: removing a receipt could replay an old request."""
    def __init__(self, root):
        private(root, directory=True)
        self.root = root / "message-api"
        self.root.mkdir(mode=0o700, exist_ok=True)
        private(self.root, directory=True)
        path = self.root / "requests-v1.sqlite3"
        if path.exists() or path.is_symlink():
            private(path)
        self.db = sqlite3.connect(path, timeout=1)
        os.chmod(path, 0o600)
        if self.db.execute("PRAGMA user_version").fetchone()[0] not in (0, 1):
            self.db.close()
            raise Refusal(code="receipt_schema_unavailable")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS receipts (id TEXT PRIMARY KEY,principal TEXT NOT NULL,"
                        "sha TEXT NOT NULL,conversation TEXT NOT NULL,status TEXT NOT NULL,"
                        "answer_id TEXT,answer_sha TEXT)")
        self.db.execute("PRAGMA user_version=1")
        self.db.commit()

    def reserve(self, data, config, *, admit=None):
        digest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        row = self.db.execute("SELECT principal,sha,status,answer_id,answer_sha FROM receipts WHERE id=?",
                              (data["request_id"],)).fetchone()
        if row:
            if row[0] != config["principal"] or row[1] != digest:
                raise Refusal("conflict", "request_id_conflict")
            if row[2] != "completed":
                raise Refusal("interrupted", "outcome_uncertain")
            return row[3:]
        if admit is not None:
            admit()
        if self.db.execute("SELECT count(*) FROM receipts").fetchone()[0] >= config["max_receipts"]:
            raise Refusal(code="receipt_quota_exhausted")
        self.db.execute("INSERT INTO receipts VALUES (?,?,?,?,?,?,?)", (data["request_id"],
                        config["principal"], digest, data["conversation_id"], "pending", None, None))
        self.db.commit()
        return None

    def complete(self, data, answer):
        self.db.execute("UPDATE receipts SET status='completed',answer_id=?,answer_sha=? WHERE id=?",
                        (answer["message_id"], answer["content_sha256"], data["request_id"]))
        self.db.commit()


def provenance(row):
    # Native code owns these receipts, which contain no context bodies.
    value = row.get("evidence_dependencies", [])
    if not isinstance(value, list) or len(value) > 32:
        raise Refusal(code="provenance_unavailable")
    if len(json.dumps(value).encode()) > 8192:
        raise Refusal(code="provenance_unavailable")
    return value


def chat_result(row):
    return {"text": row["content"], "assistant_message_id": row["message_id"],
            "evidence_dependencies": provenance(row)}


def execute(data, config, *, native=None, cancel_event=None):
    if data['op'] == 'application':
        raise Refusal('denied', 'application_stream_required')
    choices = approved(config)
    if choices is None:
        native = native or load_native()
        directory = native.conversations_dir()
        identifiers = set()
        for pattern, suffix in (("*.json", ".json"), ("*.history.sqlite", ".history.sqlite")):
            for path in directory.glob(pattern):
                cid = path.name.removesuffix(suffix)
                if ID.fullmatch(cid):
                    identifiers.add(cid)
                if len(identifiers) > 10000:
                    raise Refusal(code="conversation_inventory_limit")
        choices = sorted(identifiers)
    if data["op"] != "list" and data["conversation_id"] not in choices:
        raise Refusal("denied", "conversation_denied")
    if not choices:
        raise Refusal("denied", "no_approved_conversations")
    native = native or load_native()
    from motoko_core.episodic_history import read_current_message, history_read_connection
    from motoko_core.history_browser import segment
    from motoko_core.state import FileLockBusy, exclusive_file_lock
    if data["op"] == "list":
        rows = []
        for cid in choices:
            if cid <= data.get("before", ""):
                continue
            conv = native.load_conversation_exact(cid)
            if conv is not None:
                rows.append({key: conv.get(key, "") for key in ("id", "title", "updated")})
            if len(rows) == data.get("limit", 20):
                break
        return {"conversations": rows, "next_cursor": rows[-1]["id"] if rows else None}
    path = native.conversation_path(data["conversation_id"])
    conv = native.load_conversation_exact(data["conversation_id"])
    if conv is None:
        raise Refusal(code="conversation_unavailable")
    if data["op"] == "history":
        before = data.get("before")
        position = before["position"] if before else None
        rows = []
        with history_read_connection(path, blocking=False) as db:
            if db is None:
                raise Refusal(code="history_unavailable")
            db.execute("BEGIN")
            revision = db.execute("SELECT revision FROM state WHERE singleton=1").fetchone()[0]
            if before and before["revision"] != revision:
                raise Refusal("conflict", "history_changed")
            for _ in range(data.get("limit", 20)):
                row = segment(db, position)
                if row is None:
                    break
                position = row.pop("cursor")
                found = db.execute("SELECT substr(json_extract(v.record,'$.evidence_dependencies'),1,8193) "
                    "FROM current_versions c JOIN versions v ON v.message_id=c.message_id "
                    "AND v.content_sha256=c.content_sha256 WHERE c.message_id=?",
                    (row["message_id"],)).fetchone()
                raw = found[0] if found else None
                if raw and len(raw.encode()) > 8192:
                    raise Refusal(code="provenance_unavailable")
                row["evidence_dependencies"] = provenance({"evidence_dependencies": json.loads(raw) if raw else []})
                rows.append(row)
        return {"messages": rows, "next_cursor": {"revision": revision,
                "position": position} if rows else None}
    receipts = Receipts(native.state_root())
    try:
        with exclusive_file_lock(receipts.root / "writer.lock", blocking=False):
            with native.memory_source_mutation_lock():
                conv = native.load_conversation_exact(data["conversation_id"])
                def admit():
                    if conv is None:
                        raise Refusal(code="conversation_unavailable")
                    if "chat_project_id" in conv and approved(config) is not None:
                        raise Refusal("denied", "project_context_approval_required")
                    if approved(config) is not None:
                        from .sharing import resolve
                        if (resolve(native.conversations_dir(), conv).contributes
                                or conv.get("recall_history_sources") or conv.get("recall_source_group")):
                            raise Refusal("denied", "shared_context_approval_required")
                prior = receipts.reserve(data, config, admit=admit)
                if prior:
                    row = read_current_message(path, prior[0], prior[1])
                    return chat_result(row)
                constrain_models(native, config)
                conv = native.prepare_conversation_resume(conv)
                if conv.get("context_profile") != "general-v1":
                    raise Refusal(code="general_conversation_required")
                native.record_user_turn_for_answer(conv, data["text"])
            chat_model = native.conversation_chat_model(conv)
            messages, sources, preparation = native.prepare_chat_messages(conv, data["text"],
                project_scope=native.project_scope_for_request(conv, data["text"]),
                chat_model=chat_model, cancel_event=cancel_event)
            from motoko_core.conversation_runtime import answer_guard
            guard = answer_guard(conv, sources, native.conversations_dir(), cancel_event=cancel_event)
            if guard is None:
                raise Refusal(code="source_guard_unavailable")
            reply = native.call_model(messages, echo=False, source_count=len(sources),
                chat_model=chat_model, reasoning_preset=native.conversation_reasoning_preset(conv),
                workload_profile=conv.get("context_profile", "default"),
                context_preparation=preparation, source_guard=guard, cancel_event=cancel_event,
                slot_cache_context={"conversation_id": conv["id"],
                                    "client_namespace": native.CHAT_SLOT_CACHE_NAMESPACE_VERSION})
            if cancel_event is not None and cancel_event.is_set():
                raise Refusal("interrupted", "request_interrupted")
            native.persist_conversation_answer(conv, data["text"], reply, sources, guard)
            answer = conv["messages"][-1]
            row = read_current_message(path, answer["message_id"])
            receipts.complete(data, row)
            return chat_result(row)
    except FileLockBusy:
        raise Refusal("busy", "busy") from None
    finally:
        receipts.db.close()


def worker(config):
    data = {}
    cancelled = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: cancelled.set())
    # Preserve only the private framing descriptor. Native diagnostics and any
    # inherited subprocess FDs must also be sinks, not merely Python streams.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    try:
        data = request(sys.stdin.buffer.readline(FRAME+1))
        # Native reports/errors are private implementation detail, never frames
        # or service-journal output. Canonical user state remains native-owned.
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            result = execute(data, config, cancel_event=cancelled)
        value = response(data, result=result)
    except Refusal as error:
        value = response(data, error.status, code=error.code)
    except BaseException:
        value = response(data, "interrupted", code="request_failed")
    output.write(encode(value)); output.flush()


def run_worker(data, config, policy_path, connection):
    account = pwd.getpwuid(os.getuid())
    # Enabling native sessions adds helper tools to the parent service. Keep
    # compatibility message-only workers in their former empty-PATH lane;
    # only the separately admitted application worker inherits native helpers.
    path = "" if config.get('application_session') else os.environ.get("PATH", "")
    environment = {"HOME": account.pw_dir, "PATH": path,
                   "LANG": "C.UTF-8", "MOTOKO_TUI": "0"}
    # This is the systemd-created private credential directory, never client input.
    if "CREDENTIALS_DIRECTORY" in os.environ:
        environment["CREDENTIALS_DIRECTORY"] = os.environ["CREDENTIALS_DIRECTORY"]
    command = [sys.executable, "-I", str(Path(__file__).resolve().parents[1] / "motoko"),
               "message-api", "worker", "--policy", str(policy_path)]
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, env=environment, start_new_session=True)
    try:
        child.stdin.write(json.dumps(data).encode()+b"\n"); child.stdin.close()
        deadline = time.monotonic()+config["request_seconds"]
        raw = bytearray()
        while True:
            if time.monotonic() >= deadline:
                raise Refusal("interrupted", "request_deadline")
            ready, _, _ = select.select([connection, child.stdout], [], [], min(0.2, max(0, deadline-time.monotonic())))
            if connection in ready:
                # A caller keeps its write half open until the final frame.
                raise Refusal("interrupted", "client_disconnected")
            if child.stdout in ready:
                part = os.read(child.stdout.fileno(), 8192)
                raw.extend(part)
                if len(raw) > RESPONSE:
                    raise Refusal(code="response_too_large")
                if b"\n" in raw:
                    value = json.loads(raw)
                    if value.get("request_id") != data["request_id"]:
                        raise Refusal(code="worker_unavailable")
                    return value
                if not part:
                    raise Refusal(code="worker_unavailable")
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def application_worker(config):
    if not config.get('application_session') or approved(config) is not None:
        raise Refusal('denied', 'application_scope_unavailable')
    for key in ('admitted_catalog','settings_helper'):
        source = Path(config.get(key,'')).resolve(strict=True)
        info = source.stat()
        if not source.is_relative_to('/nix/store') or info.st_uid != 0 or info.st_mode & 0o022:
            raise Refusal('denied','immutable_application_binding_required')
    os.environ['MOTOKO_ADMITTED_MODEL_CATALOG'] = str(Path(config['admitted_catalog']).resolve(strict=True))
    cancelled = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: cancelled.set())
    output = os.dup(sys.stdout.fileno())
    reader = os.dup(sys.stdin.fileno())
    try:
        with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            # Native reads never consume protocol frames. ApplicationSession
            # routes admitted interactive jobs through its typed prompt bridge.
            with open(os.devnull, 'rb') as empty:
                os.dup2(empty.fileno(), 0)
            native = load_native()
            constrain_models(native, config)
            def set_permission_mode(mode):
                if mode not in native.PERMISSION_MODE_DESCRIPTIONS:
                    raise ValueError('invalid native permissions mode')
                result = subprocess.run([config['settings_helper'], mode], stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=35, check=False,
                    env={'HOME':pwd.getpwuid(os.getuid()).pw_dir,'PATH':'','LANG':'C.UTF-8'})
                if result.returncode:
                    raise ValueError('native permissions update unavailable')
            native.set_permission_mode = set_permission_mode
            from .application_session import ApplicationSession
            from .application_wire import Channel
            ApplicationSession(native).run(Channel(reader, output), cancelled=cancelled,
                max_seconds=config.get('application_seconds', 28800))
    finally:
        os.close(reader)
        os.close(output)


def run_application_worker(config, policy_path, connection):
    if not config.get('application_session') or approved(config) is not None:
        raise Refusal('denied', 'application_scope_unavailable')
    account = pwd.getpwuid(os.getuid())
    environment = {'HOME':account.pw_dir, 'PATH':os.environ.get('PATH',''),
                   'LANG':'C.UTF-8', 'MOTOKO_TUI':'0'}
    for key in ('CREDENTIALS_DIRECTORY', 'MOTOKO_REVISION'):
        if key in os.environ:
            environment[key] = os.environ[key]
    command = [sys.executable, '-I', str(Path(__file__).resolve().parents[1]/'motoko'),
               'message-api', 'application-worker', '--policy', str(policy_path)]
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, env=environment, start_new_session=True)
    from .application_process import bridge
    try:
        bridge(connection.fileno(), connection.fileno(), child.stdout.fileno(), child.stdin.fileno(),
               seconds=config.get('application_seconds',28800)+5)
    finally:
        with contextlib.suppress(ProcessLookupError): os.killpg(child.pid, signal.SIGTERM)
        try: child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError): os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        child.stdin.close()
        child.stdout.close()


def serve(config, policy_path):
    peer_uid = pwd.getpwnam(config["peer_user"]).pw_uid
    slots, writer = threading.BoundedSemaphore(8), threading.BoundedSemaphore(1)
    class Handler(socketserver.StreamRequestHandler):
        rbufsize = 0  # Do not prefetch application bytes past the bootstrap.
        def handle(self):
            data = {}
            acquired = False
            try:
                _, uid, _ = struct.unpack("3i", self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                if uid != peer_uid:
                    raise Refusal("denied", "peer_denied")
                acquired = slots.acquire(blocking=False)
                if not acquired:
                    raise Refusal("busy", "busy")
                self.connection.settimeout(5)
                data = request(self.rfile.readline(FRAME+1))
                if data['op'] == 'application':
                    run_application_worker(config, policy_path, self.connection)
                    return
                if not writer.acquire(blocking=False):
                    raise Refusal("busy", "busy")
                try:
                    result = run_worker(data, config, policy_path, self.connection)
                finally:
                    writer.release()
            except Refusal as error:
                result = response(data, error.status, code=error.code)
            except BaseException:
                result = response(data, "unavailable", code="unavailable")
            finally:
                if acquired:
                    slots.release()
            with contextlib.suppress(OSError):
                self.wfile.write(encode(result))
    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True
        request_queue_size = 8
        def handle_error(self, *_): pass
    if os.environ.get("LISTEN_PID") != str(os.getpid()) or os.environ.get("LISTEN_FDS") != "1":
        raise Refusal(code="socket_activation_required")
    activated = socket.socket(fileno=3)
    if (activated.family != socket.AF_UNIX or activated.getsockname() != config["socket"]
            or not activated.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)):
        activated.close()
        raise Refusal(code="socket_activation_required")
    with Server(config["socket"], Handler, bind_and_activate=False) as server:
        server.socket.close()
        server.socket = activated
        server.server_address = config["socket"]
        server.serve_forever(poll_interval=0.2)


def main(arguments):
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="motoko message-api")
    parser.add_argument("mode", choices=("serve", "worker", "application-worker"))
    parser.add_argument("--policy", required=True)
    args = parser.parse_args(arguments)
    try:
        config = policy(args.policy)
        if args.mode == 'application-worker':
            application_worker(config)
        elif args.mode == "worker":
            worker(config)
        else:
            serve(config, args.policy)
        return 0
    except BaseException:
        # No exception strings: paths and model diagnostics may contain content.
        print("motoko message-api: unavailable", file=sys.stderr)
        return 1
