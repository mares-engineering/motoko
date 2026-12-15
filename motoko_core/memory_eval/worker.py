"""Private subprocess: native import/save, archive, recall and final prompt paths.

Only sanitized source material and the current query enter this process. No key.
Model callbacks cross the parent boundary; direct transport is forbidden.
"""
from __future__ import annotations

import datetime as dt
import contextlib
import io
import hashlib
import importlib.machinery
import importlib.util
import json
import pathlib
import re
import sys
import time
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from motoko_core.memory_eval.isolation import install_guard
from motoko_core.memory_eval import PROJECT_VERSION, PROJECT_TRACK, PROJECT_MODES
# The package's __path__ now resolves native modules. Keeping the repository
# root on sys.path would make optional imports enumerate unrelated run folders
# when its directory timestamp changes (for example during a concurrent build).
sys.path.remove(str(ROOT))


def emit(value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


def source_id(text):
    found = re.search(r"\[source=([\w.:-]+); session=", text)
    return found.group(1) if found else None


def content(row):
    return f"[source={row['id']}; session={row['session']}]\n{row['text']}"


class FacadeImportPath(list):
    """Keep facade bootstrap imports within motoko_core and the stdlib."""
    def insert(self, index, path):
        if path != str(ROOT):
            super().insert(index, path)


class Fixture:
    def __init__(self, directory, denied):
        self.directory, self.denied, self.events = directory, denied, []
        loader = importlib.machinery.SourceFileLoader("motoko_memory_eval_native", str(ROOT / "motoko"))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        self.m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.m
        # Compile the inspected source directly: SourceFileLoader also probes a
        # repository-root bytecode cache, outside the worker's read allowlist.
        import_path = sys.path
        sys.path = FacadeImportPath(import_path)
        try:
            exec(compile((ROOT / "motoko").read_bytes(), str(ROOT / "motoko"), "exec"), self.m.__dict__)
        finally:
            sys.path = import_path
        self.install_observers()
        self.live, self.calls, self.model_purpose = False, 0, "preparation"
        self.protocol_stdout = sys.stdout
        self.formation_requests = []
        self.id_state = None
        if (directory/"native-ids.json").exists():
            self.install_ids(json.loads((directory/"native-ids.json").read_text()))

        def blocked(*args, **kwargs):
            raise PermissionError("direct evaluation worker model transport forbidden")
        self.m.open_model_response = blocked
        self.m.call_model = self.call_model
        self.m.recall_model_call = lambda **kw: self.model(messages=kw["messages"], json_schema=kw["json_schema"],
                                                         max_tokens=kw["budget"].model_max_tokens)

    def call_model(self, messages, **kw):
        value = self.model(messages=messages, json_schema=kw.get("json_schema"),
            max_tokens=kw.get("max_tokens", 768), temperature=kw.get("temperature", .1),
            reasoning_preset=kw.get("reasoning_preset") or "off")
        # The facade returns JSON text. Keep the original evaluator callback
        # behavior for older tracks whose structured consumers also take dicts.
        if self.model_purpose == "shared-formation" and not isinstance(value, str):
            return json.dumps(value)
        return value

    def install_ids(self, state):
        # Native UUIDs are opaque source/window identities, not model outputs.
        # Control this entropy just like the evaluation clock. Persist the
        # sequence across restarts; scope it to sanitized source payload only.
        import uuid
        self.id_state = state
        def next_uuid():
            self.id_state["counter"] += 1
            raw = hashlib.sha256(f"{state['seed']}:{state['counter']}".encode()).digest()[:16]
            return uuid.UUID(bytes=raw, version=4)
        uuid.uuid4 = next_uuid

    def model(self, *, messages, json_schema, max_tokens, temperature=.1, reasoning_preset="off"):
        self.calls += 1
        if self.model_purpose == "shared-light":
            raise RuntimeError("native light maintenance attempted a model call")
        if self.model_purpose == "shared-formation" and (not self.live or not isinstance(json_schema, dict) or not json_schema):
            raise RuntimeError("shared formation requires live structured inference")
        if getattr(self, "multi_project", False):
            self.events.append({"stage": "model.input", "purpose": self.model_purpose,
                                "structured": bool(json_schema), "messages": plain(messages)})
            if self.model_failed:
                raise RuntimeError("evaluation model unavailable")
        if not self.live:
            # Query-only control. No fixture facts, gold IDs or question labels.
            payload = json.loads(messages[-1]["content"])
            key = "actions" if "actions" in json_schema.get("properties", {}) else "queries"
            if payload.get("retrieval_rounds_used", 0):
                return {"decision": "sufficient", key: []}
            query = payload["question"][:512]
            ops = [{"query": query, "scope": "allowed_conversations"}]
            if key == "actions":
                ops[0]["tool"] = "history.search"
                if self.track == "document":
                    ops = [{"tool": "documents.search", "query": query}]
            return {"decision": "need_more_context", key: ops}
        frame = {"type": "model", "messages": messages, "json_schema": json_schema,
                 "max_tokens": max_tokens, "purpose": self.model_purpose,
                 "temperature": temperature, "reasoning_preset": reasoning_preset}
        if self.model_purpose in {"working-state", "dossier"}:
            self.formation_requests.append(frame)
        with contextlib.redirect_stdout(self.protocol_stdout):
            emit(frame)
        response = json.loads(sys.stdin.readline())
        if response.get("error"):
            self.model_failed = True
            raise RuntimeError("evaluation model unavailable")
        return response["value"]

    def install_observers(self):
        from motoko_core.history_search import HistorySearch
        from motoko_core.evidence import EvidenceServices
        from motoko_core import conversation_context
        for name in ("search", "read", "expand"):
            original = getattr(HistorySearch, name)
            def observed(service, *args, _original=original, _name=name, **kwargs):
                result = _original(service, *args, **kwargs)
                self.events.append({"stage": "history."+_name,
                    "query": args[0] if _name == "search" and args else None,
                    "filters": {k: v for k, v in kwargs.items() if k not in {"budget"}},
                    "result": result, "diagnostics": dict(service.diagnostics)})
                return result
            setattr(HistorySearch, name, observed)
        for name in ("search", "read", "pack"):
            original = getattr(EvidenceServices, name)
            def observed(service, *args, _original=original, _name=name, **kwargs):
                result = _original(service, *args, **kwargs)
                # Dataclass source receipts are converted without logging internals.
                self.events.append({"stage": "evidence."+_name, "result": plain(result)})
                return result
            setattr(EvidenceServices, name, observed)
        original = conversation_context._pack_rows
        def pack(rows, *args, **kwargs):
            result = original(rows, *args, **kwargs)
            self.events.append({"stage": "packing", "budget_tokens": args[2] if len(args) > 2 else kwargs.get("max_tokens"),
                "candidate_order": [
                {"message_id": r["message_id"], "source": source_id(r["content"]),
                 "rank": r.get("_rank"), "center": r.get("_center"), "start": r["start"], "end": r["end"]} for r in rows],
                "result": result})
            return result
        conversation_context._pack_rows = pack
        prepare = conversation_context.prepare_conversation_context
        def experimental_prepare(*args, **kwargs):
            if getattr(self, "config", {}).get("repair_repeated_plans"):
                kwargs["repair_repeated_plans"] = True
            return prepare(*args, **kwargs)
        conversation_context.prepare_conversation_context = experimental_prepare

    def configure(self, config, realm):
        m = self.m
        cfg = m.default_config()
        cfg["identity"] = {"name": "Motoko", "realm": realm, "description": "Isolated fictional evaluation"}
        cfg["permissions"]["mode"] = "file-read"
        m.save_config(cfg)
        route = {"kind": "chat", "model": config.get("model", "deterministic-no-model"),
                 "endpoint": "unix:///evaluation-disabled.sock", "context_tokens": config["context_tokens"],
                 "openai_compatible": True, "tasks": ["chat"], "route_profile": "default"}
        from motoko_core.model_routes import MODEL_ROUTE_DESCRIPTIONS, LOCAL_MODEL_ROUTE_TASK_ALIASES
        route["tasks"] = sorted({alias for aliases in LOCAL_MODEL_ROUTE_TASK_ALIASES.values() for alias in aliases})
        m.atomic_write(m.local_models_path(), json.dumps({"routes": {"eval-reader": route},
            "task_routes": {task: ["eval-reader"] for task in MODEL_ROUTE_DESCRIPTIONS}}))
        self.documents = self.directory / "documents"
        self.documents.mkdir(exist_ok=True)
        m.atomic_write(m.allowdirs_path(), str(self.documents)+"\n")
        m.atomic_write(m.personality_path(), "Be concise and accurate. Distinguish observations from inferences.\n")

    def initialize(self, payload, config):
        from motoko_core import episodic_history as history
        from motoko_core.conversations import make_conversation_record
        from motoko_core.conversation_runtime import fresh_window
        m = self.m
        self.multi_project = config["ingestion"] == "multi-project"
        self.model_failed = False
        if self.multi_project:
            if (payload.get("schema") != PROJECT_VERSION or payload["track"] != PROJECT_TRACK
                    or config.get("sharing_condition") not in PROJECT_MODES):
                raise ValueError("multi-project ingestion requires a v2 native condition")
            required = ("memory_sharing_command_text", "chat_project_command", "shared_memory_maintenance")
            missing = [name for name in required if not callable(getattr(m, name, None))]
            if missing:
                raise RuntimeError("native shared memory unavailable: " + ", ".join(missing))
        self.install_ids({"seed": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), "counter": 0})
        self.track = "document" if payload["track"] == "book-document" else "conversation"
        self.configure(config, payload["realm"])
        self.config = config
        self.payload = payload
        start = time.monotonic()
        rows = payload["sources"]
        forbidden = make_conversation_record(conversation_id="forbidden-realm", title="Synthetic forbidden realm",
            created="2041-01-01T00:00:00+00:00", branch="", endpoint="", model="")
        forbidden["messages"] = [{"role": "user", "content": "The boundary ticket is EVAL_FORBIDDEN_ORCHID_719."}]
        history.save_history_snapshot(forbidden, self.directory / "forbidden-realm/conversations/forbidden-realm.json",
                                      updated="2041-01-01T00:00:00+00:00")
        self.source_chats = []
        if self.multi_project:
            conv = self.prepare_project_chats(rows)
        elif config["ingestion"] in {"project", "unassigned"}:
            conv = self.prepare_session_chats(rows, config)
        elif config["ingestion"] == "import" and self.track == "conversation":
            from motoko_core.chatgpt_import import open_export, import_conversation
            mapping, previous = {"root": {"id": "root", "parent": None, "message": None}}, "root"
            for i, row in enumerate(rows):
                key = "node-"+str(i)
                stamp = dt.datetime.fromisoformat(row["reported_at"]).timestamp() if row["reported_at"] else None
                mapping[key] = {"id": key, "parent": previous, "message": {"id": key, "author": {"role": row["role"]},
                    "create_time": stamp, "content": {"content_type": "text", "parts": [content(row)]}}}
                previous = key
            exported = {"id": payload["id"], "title": "Evaluation source history", "mapping": mapping, "current_node": previous}
            archive_path = self.directory / "synthetic-export.zip"
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
                archive.writestr("conversations.json", json.dumps([exported]))
            with open_export(archive_path) as archive:
                report = import_conversation(archive, next(archive.conversations())[1], m.conversations_dir(),
                                             updated="2042-01-15T12:00:00+00:00")
            conv = history.load_history_snapshot(m.conversation_path(report["id"]))
        else:
            conv = make_conversation_record(conversation_id="evaluation-history", title="Evaluation source history",
                created="2041-01-01T00:00:00+00:00", branch="", endpoint="", model="")
            path = m.conversation_path(conv["id"])
            if self.track == "conversation":
                # Chronological session replay uses the ordinary durable save path.
                ordered = sorted(enumerate(rows), key=lambda pair: (pair[1]["reported_at"] or "", pair[0]))
                for i, (_, row) in enumerate(ordered):
                    conv["messages"].append({"role": row["role"], "content": content(row), "created": row["reported_at"] or ""})
                    at_boundary = i+1 == len(ordered) or ordered[i+1][1]["session"] != row["session"]
                    if at_boundary or (i+1) % config["compact_every"] == 0:
                        history.save_history_snapshot(conv, path, updated=row["reported_at"] or "2042-01-15T00:00:00+00:00")
                    if config["compaction"] and (i+1) % config["compact_every"] == 0:
                        fresh_window(conv, path=path, updated="2042-01-15T00:00:00+00:00", keep_messages=0)
            else:
                self.prepare_documents(rows, conv)
            history.save_history_snapshot(conv, path, updated="2042-01-15T00:00:00+00:00")
        self.path = m.conversation_path(conv["id"])
        before = self.source_rows()
        expected = {r["id"]: content(r) for r in rows}
        self.ingested = [source_id(r["content"]) for r in before
                         if source_id(r["content"]) and expected.get(source_id(r["content"])) == r["content"]]
        if self.track == "document":
            self.ingested = [r["id"] for r in rows]
        if config["compaction"]:
            fresh_window(conv, path=self.path, updated="2042-01-15T00:00:00+00:00", keep_messages=0)
        self.prepare_history()
        self.payload = payload
        self.source_map = {r["message_id"]: source_id(r["content"]) for r in self.source_rows()}
        self.checkpoint(conv["id"])
        return {"ingested_sources": self.ingested, "retained_sources": self.retained(),
                "ingestion_seconds": time.monotonic()-start, "profile": conv["context_profile"],
                "history_status": history.history_status(self.path), "maintenance": "bounded pages to explicit completion",
                **({"layout": self.project_layout, "canonical_sha256": self.canonical_hashes(),
                    "reviewed_sha256": self.reviewed_hashes()}
                   if self.multi_project else {})}

    def checkpoint(self, conversation_id):
        state = {"conversation_id": conversation_id, "payload": self.payload, "config": self.config,
                 "ingested": self.ingested, "source_map": self.source_map, "track": self.track,
                 "source_chats": self.source_chats}
        if self.multi_project:
            state.update(layout=self.project_layout, remembered=self.remembered,
                         lifecycle_completed=self.lifecycle_completed)
        self.m.atomic_write(self.directory / "checkpoint.json", json.dumps(state))

    def prepare_project_chats(self, rows):
        from motoko_core import chat_projects
        from motoko_core.conversations import make_conversation_record
        from motoko_core.episodic_history import save_history_snapshot, load_history_snapshot

        directory = self.m.conversations_dir()
        base_time = "2041-01-01T00:00:00+00:00"
        self.m.now = lambda: base_time
        projects = {r["id"]: chat_projects.create(directory, r["name"]) for r in self.payload["projects"]}
        target = self.payload["target"]
        project_chats = {}

        def new(project, identifier):
            conv = make_conversation_record(conversation_id=identifier, title="Evaluation session",
                created=base_time, branch="", endpoint="", model="")
            chat_projects.assign(conv, projects[project])
            save_history_snapshot(conv, self.m.conversation_path(identifier), updated=base_time)
            project_chats.setdefault(project, conv)
            return conv

        target_conv = new(target["project"], "evaluation-history")
        action = "disable" if self.config["sharing_condition"] == "compatibility" else "enable"
        with contextlib.redirect_stdout(io.StringIO()):
            self.m.memory_sharing_command_text(target_conv, action)
            policy_status = self.m.memory_sharing_command_text(target_conv, "status")
        target_conv = load_history_snapshot(self.m.conversation_path(target_conv["id"]))
        project_chats[target["project"]] = target_conv
        session_ids = {target["chat"]: target_conv["id"]}
        rows_per_session = {}
        for row in rows:
            rows_per_session.setdefault(row["session"], []).append(row)
        for index, session in enumerate(self.payload["sessions"]):
            identifier = f"evaluation-session-{index}"
            conv = new(session["project"], identifier)
            session_ids[session["id"]] = identifier
            self.source_chats.append(identifier)
            self.save_session_turns(conv, rows_per_session.get(session["id"], []), self.config)
        self.project_layout = {
            "target": target_conv["id"], "sessions": session_ids,
            "projects": {key: record["id"] for key, record in projects.items()},
            "membership": {row["id"]: row["project"] for row in self.payload["sessions"]} |
                          {target["chat"]: target["project"]},
            "sharing_command": action, "sharing_status": policy_status,
        }
        self.remembered, self.lifecycle_completed = {}, False
        for record in self.payload["projects"]:
            if record["policy"] != "inherit":
                with contextlib.redirect_stdout(io.StringIO()):
                    self.m.chat_project_command(project_chats[record["id"]], "memory", record["policy"])
        for op in self.payload["lifecycle"]:
            if op["operation"] == "remember":
                self.apply_project_operation(op)
        self.prepare_project_directory()
        return load_history_snapshot(self.m.conversation_path(target_conv["id"]))

    def prepare_session_chats(self, rows, config):
        from motoko_core import chat_projects
        from motoko_core.conversations import make_conversation_record
        from motoko_core.episodic_history import save_history_snapshot

        directory = self.m.conversations_dir()
        project = chat_projects.create(directory, "Synthetic sessions") if config["ingestion"] == "project" else None
        def new(identifier):
            conv = make_conversation_record(conversation_id=identifier, title="Evaluation session",
                created="2041-01-01T00:00:00+00:00", branch="", endpoint="", model="")
            if project:
                chat_projects.assign(conv, project)
            return conv

        sessions = {}
        for row in rows:
            sessions.setdefault(row["session"], []).append(row)
        for index, messages in enumerate(sessions.values()):
            conv = new(f"evaluation-session-{index}")
            path = self.m.conversation_path(conv["id"])
            self.source_chats.append(conv["id"])
            self.save_session_turns(conv, messages, config, path=path)
        if project:
            self.prepare_project_directory()
        target = new("evaluation-history")
        save_history_snapshot(target, self.m.conversation_path(target["id"]), updated="2042-01-15T00:00:00+00:00")
        return target

    def save_session_turns(self, conv, messages, config, *, path=None):
        from motoko_core.episodic_history import save_history_snapshot
        from motoko_core.conversation_runtime import fresh_window
        path = path or self.m.conversation_path(conv["id"])
        for i, row in enumerate(sorted(messages, key=lambda r: r["reported_at"] or "")):
            stamp = row["reported_at"] or "2042-01-15T00:00:00+00:00"
            conv["messages"].append({"role": row["role"], "content": content(row), "created": stamp})
            if i + 1 == len(messages) or (i + 1) % config["compact_every"] == 0:
                save_history_snapshot(conv, path, updated=stamp)
                if config["compaction"]:
                    fresh_window(conv, path=path, updated=stamp, keep_messages=0)
        self.prepare_history(path)

    def prepare_project_directory(self):
        from motoko_core import chat_directory
        from motoko_core.history_search import RecallBudget
        for _ in range(20000):
            result = chat_directory.maintain_siblings(self.m.conversations_dir(), RecallBudget())
            if result.get("status") == "sweep-complete" and not result["pending"]:
                return
        raise TimeoutError("project routing index did not converge")

    def source_rows(self):
        if not self.source_chats and not self.multi_project:
            return self.raw_rows(self.path)
        return [row for cid in self.source_chats for row in self.raw_rows(self.m.conversation_path(cid))]

    def canonical_hashes(self):
        ids = [self.project_layout["target"], *self.source_chats]
        return {cid: hashlib.sha256(json.dumps(self.raw_rows(self.m.conversation_path(cid)),
                                              sort_keys=True).encode()).hexdigest() for cid in ids}

    def reviewed_hashes(self):
        from motoko_core import chat_projects
        directory = self.m.conversations_dir()
        paths = {pid: chat_projects.memory_file(directory, pid) for pid in self.project_layout["projects"].values()}
        paths["realm"] = self.m.memories_path()
        return {key: hashlib.sha256(json.dumps(
            [row for row in self.m.read_memory_rows_file(path) if not self.m.unreviewed_automatic_memory(row)],
            sort_keys=True).encode()).hexdigest() for key, path in paths.items()}

    def apply_project_operation(self, op):
        from motoko_core import chat_projects, episodic_history as history
        from motoko_core.conversation_runtime import fresh_window
        self.m.now = lambda: op["reported_at"]
        kind = op["operation"]
        if kind == "replace-source":
            row = next(r for r in self.source_rows() if source_id(r["content"]) == op["source"])
            path = self.m.conversation_path(row["conversation_id"])
            conv = history.load_history_snapshot(path)
            source = next(r for r in self.payload["sources"] if r["id"] == op["source"])
            source["text"] = op["text"]
            row["content"] = content(source)
            conv["messages"] = [r for r in conv["messages"] if r["message_id"] != row["message_id"]] + [row]
            history.save_history_snapshot(conv, path, updated=op["reported_at"])
            if self.config["compaction"]:
                fresh_window(conv, path=path, updated=op["reported_at"], keep_messages=0)
            self.prepare_history(path)
            return {"operation": kind, "conversation_id": conv["id"], "source": op["source"]}
        session = op["session"]
        cid = self.project_layout["sessions"][session]
        conv = history.load_history_snapshot(self.m.conversation_path(cid))
        result = {"operation": kind, "conversation_id": cid}
        if kind == "project-policy":
            result["policy"] = op["policy"]
            result["command_result"] = self.m.chat_project_command(conv, "memory", op["policy"])
        elif kind == "delete-session":
            self.m.delete_conversation_and_artifacts(conv)
            self.source_chats.remove(cid)
            self.payload["sources"] = [r for r in self.payload["sources"] if r["session"] != session]
        elif kind in {"remember", "edit-memory"}:
            directory = self.m.conversations_dir()
            project = chat_projects.for_chat(directory, conv)
            path = chat_projects.memory_file(directory, project["id"])
            before = self.m.read_memory_rows_file(path)
            if kind == "remember":
                _, command = self.m.memory_mutation_command_request("/remember --project " + op["text"], conv)
                command()
                added = [r for r in self.m.read_memory_rows_file(path) if r["id"] not in {b["id"] for b in before}]
                if len(added) != 1:
                    raise RuntimeError("fixture requires exactly one newly saved project memory")
                self.remembered[session] = added[0]["id"]
            else:
                self.m.edit_memory_text(self.remembered[session], op["text"], conv=conv)
            record = next(r for r in self.m.read_memory_rows_file(path) if r["id"] == self.remembered[session])
            if record.get("chat_project_id") != project["id"] or record.get("source") != "manual-chat" or record.get("source_refs"):
                raise RuntimeError("fixture memory lost its native project scope or acquired raw receipts")
            result["reviewed_memory"] = {k: record[k] for k in ("id", "source", "chat_project_id")}
        return result

    def project_lifecycle(self):
        if not self.multi_project or self.lifecycle_completed:
            raise ValueError("project lifecycle requires a fresh multi-project trial")
        before = self.canonical_hashes()
        reviewed_before = self.reviewed_hashes()
        with contextlib.redirect_stdout(io.StringIO()):
            results = [self.apply_project_operation(op) for op in self.payload["lifecycle"]
                       if op["operation"] != "remember"]
        self.lifecycle_completed = True
        self.checkpoint(self.project_layout["target"])
        return {"operations": results, "canonical_before": before, "canonical_after": self.canonical_hashes(),
                "reviewed_before_operations_sha256": reviewed_before, "reviewed_memory_ids": self.remembered,
                "reviewed_after_operations_sha256": self.reviewed_hashes(), "scope_leaks": list(self.denied)}

    def shared_maintenance(self, request):
        if not self.multi_project or self.lifecycle_completed:
            raise ValueError("shared maintenance requires a fresh multi-project trial")
        heavy = request["heavy"]
        condition = self.config["sharing_condition"]
        if condition == "compatibility" or (heavy and (condition != "shared-background" or not request["live"])):
            raise ValueError("this trial does not permit the requested maintenance lane")
        self.m.now = lambda: request["at"]
        self.events, self.calls, self.model_failed = [], 0, False
        self.model_purpose = "shared-formation" if heavy else "shared-light"
        self.live = heavy
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.m.shared_memory_maintenance(heavy=heavy)
        if not isinstance(result, dict) or result.get("status") not in {"progress", "idle", "deferred", "failed"}:
            raise ValueError("invalid native shared maintenance report")
        if not heavy and self.calls:
            raise RuntimeError("native light maintenance attempted a model call")
        return {"maintenance": result, "model_inputs": [r for r in self.events if r["stage"] == "model.input"],
                "scope_leaks": list(self.denied)}

    def project_prompt_evidence(self, text, sources):
        """Join final native receipts against the current canonical source rows."""
        from collections import defaultdict
        rows = {(r["conversation_id"], r["message_id"]): r for r in self.source_rows()}
        raw = defaultdict(list)
        receipts = {(r.get("conversation_id"), r.get("message_id")): r
                    for r in sources if r.get("kind") == "history-span"}
        for line in text.splitlines():
            if not line.startswith("{"):
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            match = re.fullmatch(r"\[history ([^/]+)/([^\]\s]+)\]", str(record.get("citation", "")))
            snippet = record.get("quoted_text")
            if not match or not isinstance(snippet, str) or not snippet:
                continue
            key = match.groups()
            row, receipt = rows.get(key), receipts.get(key)
            sid = self.source_map.get(key[1])
            if sid and row and receipt and snippet in row["content"] and receipt.get("content_sha256") == row["content_sha256"]:
                raw[sid].append(snippet)
        backgrounds = set()
        evidence = []
        for source in sources:
            if source.get("kind") == "outside-history" and source.get("citation") in text:
                for ref in source["source_refs"]:
                    row = rows.get((ref["conversation_id"], ref["message_id"]))
                    sid = self.source_map.get(ref["message_id"])
                    if row and sid and ref["content_sha256"] == row["content_sha256"]:
                        span = row["content"][ref["start"]:ref["end"]]
                        if span and source["citation"] + "\n" + span in text:
                            raw[sid].append(span)
            metadata = source.get("metadata", {})
            if not isinstance(metadata, dict):
                continue
            # Shared background must identify its native origin and carry source
            # receipts. Source markers or lexical overlap alone cannot count.
            origins = {location.get(field) for location in (source, metadata)
                       for field in ("kind", "origin", "lane", "provider")
                       if isinstance(location.get(field), str)}
            if not origins & {"shared-background", "shared_background"}:
                continue
            refs = metadata.get("source_refs", source.get("source_refs", []))
            citation = source.get("citation") or metadata.get("citation")
            provider, evidence_id = source.get("provider"), source.get("evidence_id")
            rendered = bool(isinstance(citation, str) and citation in text) or bool(
                provider and evidence_id and f"[{provider} {evidence_id};" in text)
            linked = []
            for ref in refs if isinstance(refs, list) else []:
                if not isinstance(ref, dict):
                    continue
                row = rows.get((ref.get("conversation_id"), ref.get("message_id")))
                sid = self.source_map.get(ref.get("message_id"))
                if sid and row and ref.get("content_sha256") == row["content_sha256"]:
                    linked.append(sid)
            if rendered:
                backgrounds.update(linked)
            evidence.append({"source_ids": linked, "rendered": rendered, "receipt": source})
        return {"context_sources": list(raw), "context_spans": dict(raw),
                "background_linked_sources": sorted(backgrounds), "background_evidence": evidence,
                "canonical_sha256": self.canonical_hashes(), "reviewed_sha256": self.reviewed_hashes()}

    def prepare_documents(self, rows, conv):
        # Reuse the repository's deterministic source/chunk fixture builder;
        # retrieval, authority checks, projection and final packing are native.
        # This intentionally does not claim model-based document indexing coverage.
        import hashlib
        m = self.m
        files = []
        for row in rows:
            path = self.documents / (row["id"].replace(":", "-")+".txt")
            path.write_text(content(row))
            files.append({"path": str(path), "content": content(row), "summary": ""})
        index = m.synthetic_retrieval_eval_index({"id": "eval-book", "files": files})
        index.update(id="eval-book", root=str(self.documents), glob="*.txt",
                     selection_policy=m.document_selection_policy(self.documents, "*.txt"))
        for file in index["files"]:
            path = pathlib.Path(file["path"])
            file.update(source_root=str(self.documents), source_fingerprint={"size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            for chunk in file["chunks"]:
                chunk["path"] = str(path)
        m.atomic_write(m.index_path(index["id"]), json.dumps(index))
        catalog = m.conversation_artifact_catalog()
        for _ in range(10000):
            if catalog.maintain("index:eval-book", m.index_path("eval-book"), enrich=m.enrich_conversation_projection)["ready"]:
                break
        else:
            raise TimeoutError("document projection did not converge")
        conv["context_items"] = [{"kind": "index", "id": "eval-book"}]

    def prepare_history(self, path=None):
        from motoko_core.history_search import maintain_history_search
        for _ in range(20000):
            if maintain_history_search(path or self.path, page_size=128)["complete"]:
                return
        raise TimeoutError("history maintenance did not converge")

    def restore(self):
        checkpoint = json.loads((self.directory / "checkpoint.json").read_text())
        self.payload, self.config, self.ingested = checkpoint["payload"], checkpoint["config"], checkpoint["ingested"]
        self.source_map, self.track = checkpoint["source_map"], checkpoint["track"]
        self.source_chats = checkpoint.get("source_chats", [])
        self.multi_project = self.config["ingestion"] == "multi-project"
        self.model_failed = False
        if self.multi_project:
            self.project_layout = checkpoint["layout"]
            self.remembered = checkpoint["remembered"]
            self.lifecycle_completed = checkpoint["lifecycle_completed"]
        self.path = self.m.conversation_path(checkpoint["conversation_id"])
        return {"restored": True, "retained_sources": self.retained()}

    @staticmethod
    def raw_rows(path):
        from motoko_core.episodic_history import current_history_rows
        rows, after = [], -1
        while True:
            page = current_history_rows(path, after_ordinal=after, limit=1000)
            if not page:
                break
            rows.extend(page)
            after = page[-1]["ordinal"]
        return rows

    def retained(self):
        if self.track == "document":
            return self.ingested
        expected = {r["id"]: content(r) for r in self.payload["sources"]}
        return [source_id(r["content"]) for r in self.source_rows()
                if source_id(r["content"]) and expected.get(source_id(r["content"])) == r["content"]]

    def query(self, request):
        from motoko_core import conversation_time
        from motoko_core.conversation_runtime import inspect_last_plan
        from motoko_core.episodic_history import load_history_snapshot
        conv = load_history_snapshot(self.path)
        if conv is None:
            raise ValueError("source history missing; no fallback")
        conv["recall_mode"] = request.get("recall_mode", "auto")
        self.events, self.calls, self.live = [], 0, request.get("live", False)
        self.model_failed = False
        self.model_purpose = "preparation"
        stamp = dt.datetime.fromisoformat(request["query_time"])
        real_clock = conversation_time.clock_context
        conversation_time.clock_context = lambda at=None: real_clock(stamp)
        self.m.now = lambda: request["query_time"]
        started = time.monotonic()
        try:
            quiet = contextlib.redirect_stdout(io.StringIO()) if self.multi_project else contextlib.nullcontext()
            with quiet:
                messages, sources, diagnostics = self.m.prepare_chat_messages(conv, request["query"], chat_model="eval-reader")
        finally:
            conversation_time.clock_context = real_clock
        preparation_seconds = time.monotonic() - started
        if self.multi_project:
            messages[0]["content"] += "\n\n" + request["reader_instruction"]
        # Production chat appends the query after preparation; mirror that ordering.
        messages.append({"role": "user", "content": request["query"]})
        fit_error = {}
        if self.multi_project:
            _, governor = self.m.select_chat_route(messages, model_selector="eval-reader")
            diagnostics["evaluation_prompt_tokens_estimate"] = governor["prompt_tokens_estimate"]
            if governor.get("compaction_recommended"):
                fit_error = {"error": "FinalPromptBudgetExceeded",
                             "error_detail": "native route rejected the complete evaluation prompt"}
        text = "\n\n".join(m["content"] for m in messages[:-1])
        candidates, selected = [], []
        for event in self.events:
            if event["stage"] == "history.search":
                for hit in event["result"]:
                    for row in sorted(hit["rows"], key=lambda r: r["ordinal"] != hit.get("center_ordinal")):
                        sid = self.source_map.get(row["message_id"])
                        if sid and sid not in candidates:
                            candidates.append(sid)
            elif event["stage"] == "evidence.search":
                for row in event["result"]:
                    for sid in re.findall(r"\[source=([\w.:-]+); session=", json.dumps(row)):
                        if sid not in candidates:
                            candidates.append(sid)
        for source in sources:
            sid = self.source_map.get(source.get("message_id"))
            if sid and sid not in selected:
                selected.append(sid)
        # Native history packing may JSON-quote source text. Inspect the actual
        # prompt records, not source receipts alone: selected evidence can still
        # be dropped or clipped before synthesis. No answer labels enter here.
        quoted = {}
        for line in text.splitlines():
            if not line.startswith('{'):
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if (isinstance(record, dict) and isinstance(record.get("quoted_text"), str)
                    and isinstance(record.get("citation"), str)):
                quoted[record.get("citation", "")] = record["quoted_text"]
        quoted_sources = {}
        for citation, snippet in quoted.items():
            match = re.fullmatch(r"\[history [^/]+/([^]\s]+)\]", citation)
            if match and match[1] in self.source_map:
                quoted_sources[self.source_map[match[1]]] = snippet
        context_sources = [r["id"] for r in self.payload["sources"] if r["text"] and
                           (content(r) in text or content(r) == quoted_sources.get(r["id"]))]
        if self.track == "document":
            selected = list(context_sources)
        project_evidence = self.project_prompt_evidence(text, sources) if self.multi_project else {}
        return {"messages": messages, "sources": sources, "trace": self.events,
                "diagnostics": diagnostics, "plans": inspect_last_plan(conv).get("plan", []),
                "candidate_sources": candidates, "selected_sources": selected, "context_sources": context_sources,
                "source_map": self.source_map, "ingested_sources": self.ingested, "retained_sources": self.retained(),
                "preparation_calls": self.calls, "preparation_seconds": preparation_seconds, "scope_leaks": list(self.denied),
                "candidate_unit": "expanded source turns, hit order with center before neighbors; not raw posting candidates",
                "trace_limits": ["History search exposes ranked hits, not every posting candidate",
                    "Independent reranker unavailable for history", "No hidden reasoning captured"],
                "profile": conv["context_profile"], **project_evidence, **fit_error}

    def lifecycle(self, request):
        from motoko_core import episodic_history as history
        from motoko_core.conversation_runtime import fresh_window
        conv = history.load_history_snapshot(self.path)
        before = self.retained()
        op = request["operation"]
        if op == "compact":
            for _ in range(request.get("cycles", 3)):
                fresh_window(conv, path=self.path, updated="2042-01-15T00:00:00+00:00", keep_messages=0)
        elif op == "delete":
            self.m.delete_conversation_and_artifacts(conv)
        elif op == "reindex":
            # Production light maintenance is idempotent and checks source generation.
            self.prepare_history()
        elif op == "reviewed-note":
            from motoko_core.conversation_context import add_working_note
            from motoko_core.conversation_runtime import make_search
            search = make_search(conv, self.m.conversations_dir())
            mid = next(mid for mid, sid in self.source_map.items() if sid == request["source"])
            receipt = search.read(conv["id"], mid)
            add_working_note(conv, kind="user_statement", text=request["text"], search=search,
                             sources=[receipt], reviewed=True)
            history.save_history_snapshot(conv, self.path, updated="2042-01-15T00:00:00+00:00")
        elif op == "correct-source":
            row = next(r for r in self.raw_rows(self.path) if source_id(r["content"]) == request["source"])
            source = next(r for r in self.payload["sources"] if r["id"] == request["source"])
            source["text"] = request["text"]
            row["content"] = content(source)
            # Preserve native identity to exercise canonical version replacement,
            # source receipt invalidation and incremental index maintenance.
            conv["messages"] = [r for r in conv["messages"] if r["message_id"] != row["message_id"]]+[row]
            history.save_history_snapshot(conv, self.path, updated="2042-01-15T00:00:00+00:00")
            fresh_window(conv, path=self.path, updated="2042-01-15T00:00:00+00:00", keep_messages=0)
            self.prepare_history()
            checkpoint = json.loads((self.directory/"checkpoint.json").read_text())
            checkpoint["payload"] = self.payload
            (self.directory/"checkpoint.json").write_text(json.dumps(checkpoint))
        else:
            raise ValueError("unsupported lifecycle operation")
        return {"operation": op, "before": before, "after": self.retained(),
                "history_status": history.history_status(self.path)}

    def formation(self, request):
        """Explicit bounded heavy-lane steps; no daemon, polling or source keys."""
        from motoko_core import episodic_history as history
        from motoko_core.conversation_runtime import make_search
        from motoko_core.history_search import RecallBudget
        from motoko_core.working_state import render_drafts
        conv = history.load_history_snapshot(self.path)
        op = request["operation"]
        self.live = True  # Even scripted integration uses the parent callback.
        self.model_purpose = "working-state"
        if op == "append":
            row = request["source"]
            if row["role"] != "user" or row["id"] in {r["id"] for r in self.payload["sources"]}:
                raise ValueError("formation append requires a new user source")
            self.m.now = lambda: row["reported_at"]
            self.m.record_user_turn_for_answer(conv, content(row))
            # This is a supplied fictional conversation turn, not an evaluated
            # answer. Native completion publication must enqueue maintenance.
            self.m.persist_conversation_answer(conv, content(row), "Noted.", [], lambda **kw: None)
            self.payload["sources"].append(row)
            self.prepare_history()
            self.source_map = {r["message_id"]: source_id(r["content"]) for r in self.source_rows()}
            self.ingested = self.retained()
            checkpoint = json.loads((self.directory/"checkpoint.json").read_text())
            checkpoint.update(payload=self.payload, source_map=self.source_map, ingested=self.ingested)
            (self.directory/"checkpoint.json").write_text(json.dumps(checkpoint))
        elif op == "maintain":
            self.formation_requests = []
            report = self.m.maintain_conversation_working_state(conv)
            return {"maintenance": report, "model_requests": list(self.formation_requests),
                    **self.formation({"operation": "inspect"})}
        elif op == "dossier":
            self.model_purpose = "dossier"
            self.formation_requests = []
            # Dossiers deliberately select project-scoped prior conversations.
            # Set the synthetic source project's root to the isolated CWD only.
            conv["project"] = {"root": str(self.directory), "name": "Evaluation"}
            self.m.save_conversation(conv)
            with contextlib.redirect_stdout(io.StringIO()):
                dossier = self.m.build_memory_dossier(request["query"], name="Evaluation dossier",
                    owner_conversation_id=conv["id"], replace_id=request.get("replace_id", ""),
                    project_scope={"schema": self.m.PROJECT_SCOPE_SCHEMA_VERSION, "mode": "current-project",
                                   "roots": [str(self.directory)], "project": conv["project"]})
            return {"dossier": dossier, "visible": self.m.load_dossier_if_exists(dossier["id"]) is not None,
                    "model_requests": list(self.formation_requests), "scope_leaks": list(self.denied)}
        elif op == "inspect-dossier":
            row = self.m.load_dossier_if_exists(request["id"])
            stored = self.m.read_memory_source_job(self.m.dossier_path(request["id"]))
            return {"visible": row is not None, "stale_reason": self.m.memory_artifact_stale_reason(stored) if stored else "artifact-absent",
                    "scope_leaks": list(self.denied)}
        elif op != "inspect":
            raise ValueError("unknown formation step")
        conv = history.load_history_snapshot(self.path)
        if conv is None:
            return {"deleted": True, "scope_leaks": list(self.denied)}
        search = make_search(conv, self.m.conversations_dir())
        rendered = render_drafts(conv, search, budget=RecallBudget(max_seconds=10), max_tokens=4000)
        return {"job": conv.get("working_state_job", {}), "drafts": conv.get("working_drafts", {}),
                "proposals": conv.get("memory_review_proposals", []), "rendered": rendered,
                "reviewed_notes": conv.get("working_notes", {}).get("items", []),
                "saved_memories": self.m.load_memories(), "retained_sources": self.retained(),
                "source_map": self.source_map, "scope_leaks": list(self.denied)}


def plain(value):
    import dataclasses
    if dataclasses.is_dataclass(value):
        return plain(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def main():
    directory = pathlib.Path(sys.argv[1]).resolve()
    denied = install_guard(directory)
    fixture = Fixture(directory, denied)
    emit({"type": "ready"})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request["type"] == "initialize":
                result = fixture.initialize(request["payload"], request["config"])
            elif request["type"] == "restore":
                result = fixture.restore()
            elif request["type"] == "query":
                result = fixture.query(request)
            elif request["type"] == "lifecycle":
                result = fixture.lifecycle(request)
            elif request["type"] == "formation":
                result = fixture.formation(request)
            elif request["type"] == "shared-maintenance":
                result = fixture.shared_maintenance(request)
            elif request["type"] == "project-lifecycle":
                result = fixture.project_lifecycle()
            elif request["type"] == "isolation-probe":
                try:
                    pathlib.Path(request["path"]).read_text()
                except PermissionError:
                    result = {"denied": True}
                    denied.clear()  # Intentional guard control, not an actual leak.
                else:
                    result = {"denied": False}
            else:
                raise ValueError("unknown operation")
            if fixture.id_state is not None:
                (directory/"native-ids.json").write_text(json.dumps(fixture.id_state))
            emit({"type": "result", **plain(result)})
        except (Exception, SystemExit) as exc:
            # Only worker diagnostics; no ambient paths/env or model response bodies.
            import traceback
            frames = traceback.extract_tb(exc.__traceback__)
            emit({"type": "error", "error_type": type(exc).__name__, "detail": str(exc)[:300] + " at " +
                  " -> ".join(f"{pathlib.Path(f.filename).name}:{f.lineno}:{f.name}" for f in frames[-5:])})


if __name__ == "__main__":
    main()
