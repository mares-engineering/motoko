"""Versioned, local ChatGPT export adapter. Never executes exported material.

ZIP members are read directly, never extracted. Imports checkpoint ordinary
canonical history in small pages. The unchanged selected source is retained as
an inert owned sidecar, including branches and unsupported records; only the
selected branch's visible messages enter chat and recall.
"""
from __future__ import annotations

import collections
import copy
import datetime
import hashlib
import json
import pathlib
import re
import stat
import zipfile
from contextlib import contextmanager, ExitStack

from motoko_core.conversations import make_conversation_record
from motoko_core.episodic_history import load_history_snapshot, save_history_snapshot, read_current_message, history_status, HistoryError
from motoko_core.message_parts import SCHEMA as PARTS_SCHEMA, ImageError, MAX_IMAGE_BYTES, assets_dir, store_image, text_projection
from motoko_core.source_access import open_source
from motoko_core.state import durable_atomic_write, ensure_private_dir, exclusive_file_lock

SCHEMA = "chatgpt-import-v1"
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_NODES = 100_000
MAX_MEMBERS = 100_000
PAGE_SIZE = 32


class ImportError(ValueError):
    """Content-free adapter error. Original archive always remains untouched."""


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _check(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("import paused; rerun the same selection to resume")


def _timestamp(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.datetime.fromtimestamp(value, datetime.timezone.utc).isoformat()
        except (ValueError, OverflowError, OSError):
            pass
    return ""


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ImportError("duplicate JSON object key")
        result[key] = value
    return result


class ExportArchive:
    def __init__(self, archive, *, cancel_event=None):
        self.archive = archive
        self.cancel_event = cancel_event
        infos = archive.infolist()
        if len(infos) > MAX_MEMBERS or sum(i.file_size for i in infos) > 16 * 1024**3:
            raise ImportError("archive inventory exceeds import limits")
        self.members = {}
        self.basenames = collections.defaultdict(list)
        for item in infos:
            name = item.filename
            if name in self.members:
                raise ImportError("duplicate archive member")
            if (name.startswith(("/", "\\")) or "\\" in name or ".." in pathlib.PurePosixPath(name).parts
                    or "\x00" in name or stat.S_ISLNK(item.external_attr >> 16)):
                raise ImportError("unsafe archive member path or link")
            self.members[name] = item
            self.basenames[pathlib.PurePosixPath(name).name].append(name)
        self.shards = sorted(name for name in self.members if re.fullmatch(
            r"conversations(?:-\d+)?\.json", pathlib.PurePosixPath(name).name))
        if not self.shards or len({str(pathlib.PurePosixPath(n).parent) for n in self.shards}) != 1:
            raise ImportError("missing or ambiguous conversation JSON files")
        if any(pathlib.PurePosixPath(n).name == "conversations.json" for n in self.shards) and len(self.shards) > 1:
            raise ImportError("ambiguous combined and sharded conversation files")
        self.aliases = {}
        alias_names = self.basenames.get("conversation_asset_file_names.json", [])
        if len(alias_names) == 1:
            aliases = self.read_json(alias_names[0])
            if not isinstance(aliases, dict):
                raise ImportError("invalid image name map")
            self.aliases = {k: v for k, v in aliases.items() if isinstance(k, str) and isinstance(v, str)}

    def read(self, name, limit):
        item = self.members[name]
        if item.flag_bits & 1 or item.file_size > limit or item.file_size > max(1, item.compress_size) * 1000:
            raise ImportError("encrypted or oversized archive member")
        chunks, size = [], 0
        try:
            with self.archive.open(item) as stream:
                while True:
                    _check(self.cancel_event)
                    chunk = stream.read(min(65536, limit + 1 - size))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    size += len(chunk)
                    if size > limit:
                        raise ImportError("archive member exceeds its read limit")
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError):
            raise ImportError("unreadable archive member") from None
        return b"".join(chunks)

    def read_json(self, name):
        try:
            return json.loads(self.read(name, MAX_JSON_BYTES), object_pairs_hook=_pairs,
                              parse_constant=lambda _: (_ for _ in ()).throw(ImportError("non-finite JSON value")))
        except (UnicodeError, ValueError, RecursionError):
            raise ImportError("invalid or excessively nested export JSON") from None

    def conversations(self):
        seen = set()
        for name in self.shards:
            rows = self.read_json(name)
            if not isinstance(rows, list):
                raise ImportError("conversation JSON must contain an array")
            for row in rows:
                _check(self.cancel_event)
                if not isinstance(row, dict):
                    raise ImportError("invalid exported conversation")
                cid = row.get("conversation_id") or row.get("id")
                if not isinstance(cid, str) or not cid or len(cid) > 256 or cid in seen:
                    raise ImportError("missing or duplicate exported conversation identity")
                seen.add(cid)
                yield cid, row

    def image_member(self, pointer):
        if not isinstance(pointer, str):
            return None
        for prefix in ("sediment://", "file-service://"):
            if pointer.startswith(prefix):
                pointer = pointer[len(prefix):]
                break
        if not re.fullmatch(r"file[-_][A-Za-z0-9_.-]{1,240}", pointer):
            return None
        candidates = set()
        for name in (pointer, pointer + ".dat"):
            candidates.update(self.basenames.get(name, []))
        if not candidates:
            # Older exports suffix original filenames to file IDs. Require a
            # separator and an unambiguous match; never fetch external URLs.
            for name in self.members:
                base = pathlib.PurePosixPath(name).name
                if base.startswith(pointer + "-") or base.startswith(pointer + "."):
                    candidates.add(name)
        return next(iter(candidates)) if len(candidates) == 1 else None


@contextmanager
def open_export(path, *, cancel_event=None):
    path = pathlib.Path(path).expanduser().absolute()
    with ExitStack() as stack:
        try:
            stream = stack.enter_context(open_source(path, roots=[path.parent]))
            archive = stack.enter_context(zipfile.ZipFile(stream))
            value = ExportArchive(archive, cancel_event=cancel_event)
        except (OSError, zipfile.BadZipFile):
            raise ImportError("export archive is unavailable or invalid") from None
        yield value


def branch_nodes(row, branch=None):
    mapping = row.get("mapping")
    if not isinstance(mapping, dict) or not 0 < len(mapping) <= MAX_NODES:
        raise ImportError("invalid or oversized conversation graph")
    tip = branch or row.get("current_node")
    if not isinstance(tip, str) or tip not in mapping:
        raise ImportError("selected branch tip is missing; select an explicit branch node")
    chain, seen = [], set()
    while tip is not None:
        if not isinstance(tip, str) or tip in seen or tip not in mapping:
            raise ImportError("conversation branch contains a cycle or missing parent")
        node = mapping[tip]
        if not isinstance(node, dict):
            raise ImportError("invalid conversation node")
        message = node.get("message")
        if message is not None:
            if not isinstance(message, dict) or any(not isinstance(message.get(k) or {}, dict)
                    for k in ("author", "content", "metadata")):
                raise ImportError("invalid message structure")
        seen.add(tip)
        chain.append((tip, node))
        tip = node.get("parent")
    chain.reverse()
    return chain


def _visible(raw):
    return (isinstance(raw, dict) and (raw.get("author") or {}).get("role") in {"user", "assistant"}
            and (raw.get("content") or {}).get("content_type") in {"text", "multimodal_text"}
            and raw.get("channel") not in {"analysis", "commentary"}
            and raw.get("recipient") in (None, "all")
            and (raw.get("metadata") or {}).get("is_visually_hidden_from_conversation") is not True)


def inventory(row, *, branch=None, archive=None):
    chain = branch_nodes(row, branch)
    mapping = row["mapping"]
    parents = {n.get("parent") for n in mapping.values() if isinstance(n, dict)}
    pointers = [p.get("asset_pointer") for _, node in chain if _visible(node.get("message"))
                for p in node["message"]["content"].get("parts", [])
                if isinstance(p, dict) and p.get("content_type") == "image_asset_pointer"]
    return {"source_id": row.get("conversation_id") or row.get("id"), "title": row.get("title") or "Untitled",
            "created": _timestamp(row.get("create_time")), "nodes": len(mapping),
            "selected_nodes": len(chain), "branch_tips": [key for key in mapping if key not in parents],
            "current_node": row.get("current_node"), "selected_tip": branch or row.get("current_node"),
            "image_references": len(pointers),
            **({"unresolved_images": sum(archive.image_member(p) is None for p in pointers)} if archive else {})}


def _message(node_id, node, archive, path, source_id, *, write):
    raw = node.get("message")
    if not isinstance(raw, dict):
        return None, "empty"
    author = raw.get("author") or {}
    content = raw.get("content") or {}
    metadata = raw.get("metadata") or {}
    if not all(isinstance(value, dict) for value in (author, content, metadata)):
        raise ImportError("invalid message author, content or metadata")
    role, kind = author.get("role"), content.get("content_type")
    # System prompts, tools, reasoning and unsupported modalities remain inert
    # in the retained source. Exported metadata cannot set Motoko authority.
    if not _visible(raw):
        return None, "unsupported-or-reasoning"
    values = content.get("parts")
    if not isinstance(values, list) or len(values) > 128:
        raise ImportError("invalid message content parts")
    parts, images = [], 0
    for value in values:
        if isinstance(value, str):
            parts.append({"type": "text", "text": value})
        elif (isinstance(value, dict) and value.get("content_type") == "audio_transcription"
              and isinstance(value.get("text"), str)):
            # This is text already supplied by the export, not local speech recognition.
            parts.append({"type": "text", "text": value["text"]})
        elif isinstance(value, dict) and value.get("content_type") == "image_asset_pointer":
            member = archive.image_member(value.get("asset_pointer"))
            if member is None:
                parts.append({"type": "unavailable", "reason": "export image file missing or ambiguous"})
            elif write:
                try:
                    part = store_image(path, archive.read(member, MAX_IMAGE_BYTES), name=archive.aliases.get(member, "image"))
                except ImageError:
                    parts.append({"type": "unavailable", "reason": "unsupported image format or dimensions"})
                else:
                    parts.append(part)
                    images += 1
            else:
                parts.append({"type": "unavailable", "reason": "image available for import"})
                images += 1
        else:
            parts.append({"type": "unavailable", "reason": "unsupported exported content part"})
    if not parts:
        return None, "empty"
    result = {"role": role, "content": text_projection(parts), "created": _timestamp(raw.get("create_time")),
              "import_source": {"schema": SCHEMA, "provider": "chatgpt", "conversation_id": source_id,
                                "node_id": node_id, "message_id": raw.get("id"),
                                "author_name": author.get("name") if isinstance(author.get("name"), str) else "",
                                "model": metadata.get("model_slug", "")}}
    if any(p["type"] != "text" for p in parts):
        result.update(parts_schema=PARTS_SCHEMA, parts=parts)
    return result, images


def import_conversation(archive, row, directory, *, branch=None, updated, cancel_event=None, progress=None, repair=False,
                        preserve_existing=False, project=None):
    source_id = row.get("conversation_id") or row.get("id")
    if not isinstance(source_id, str) or not source_id:
        raise ImportError("missing source identity")
    if row.get("title") is not None and not isinstance(row["title"], str):
        raise ImportError("invalid conversation title")
    chain = branch_nodes(row, branch)
    identifier = "chatgpt-" + _digest([source_id, branch or "current"])[:32]
    directory = ensure_private_dir(pathlib.Path(directory))
    path = directory / (identifier + ".json")
    source_digest = _digest(row)
    # Serialize every version of the same original selection. A completed
    # prior import can have local continuations; preserve it byte for byte.
    with ExitStack() as locks:
        locks.enter_context(exclusive_file_lock(directory / ".import-locks" / identifier))
        def load():
            if history_status(path).get("status") == "deleted":
                raise HistoryError("conversation was deleted; import will not restore it")
            return load_history_snapshot(path)

        conv = load()
        if preserve_existing and conv is not None:
            prior = conv.get("chatgpt_import", {})
            if prior.get("source_sha256") != source_digest:
                identifier = "chatgpt-" + _digest([source_id, branch or "current", source_digest])[:32]
                path = directory / (identifier + ".json")
                locks.enter_context(exclusive_file_lock(directory / ".import-locks" / identifier))
                conv = load()
                if conv is not None and conv.get("chatgpt_import", {}).get("source_sha256") != source_digest:
                    raise ImportError("import destination identity conflict")
        if conv is None:
            conv = make_conversation_record(conversation_id=identifier, title=row.get("title") or "Imported conversation",
                created=_timestamp(row.get("create_time")) or updated, branch="", endpoint="", model="")
            if project:
                from .chat_projects import assign
                assign(conv, project)
        prior = conv.get("chatgpt_import", {})
        if prior and prior.get("schema") != SCHEMA:
            raise ImportError("import mapping needs a supported upgrade")
        if prior.get("source_sha256") == source_digest and prior.get("complete") and not repair:
            if project and not (conv.get("chat_project_id") or conv.get("project_history_restricted")):
                # An exact import made before projects can acquire its exported membership once.
                # All earlier message versions, local continuations and their timestamps survive.
                from .chat_projects import assign
                assign(conv, project)
                save_history_snapshot(conv, path, updated=conv.get("updated") or updated)
                return {"id": identifier, "status": "grouped", **prior["counts"]}
            return {"id": identifier, "status": "unchanged", **prior["counts"]}
        selected = [key for key, node in chain if _visible(node.get("message"))]
        old_selected = prior.get("selected_nodes", [])
        if old_selected and selected[:len(old_selected)] != old_selected:
            raise ImportError("selected branch diverged; import an explicit --branch NODE as a separate conversation")
        if assets_dir(path).is_symlink():
            raise ImportError("import source storage must be an owned directory")
        sidecar = ensure_private_dir(assets_dir(path)) / ("source-" + source_digest + ".json")
        durable_atomic_write(sidecar, _json(row) + "\n")
        state = {"schema": SCHEMA, "source_id": source_id, "source_sha256": source_digest,
                 "source_snapshot": sidecar.name, "branch": branch or "current", "selected_nodes": selected,
                 "node_messages": copy.deepcopy(prior.get("node_messages", {})), "complete": False,
                 "counts": {"messages": 0, "images": 0, "unavailable_parts": 0, "retained_other_nodes": 0}}
        # A private durable copy of the previous active window lets retries
        # preserve local continuation even after an interrupted import page.
        continuation = copy.deepcopy(prior.get("continuation", conv.get("messages", [])))
        positions = {m.get("message_id"): i for i, m in enumerate(continuation) if m.get("message_id")}
        for message in conv.get("messages", []):
            if message.get("import_source"):
                continue
            if message.get("message_id") in positions:
                continuation[positions[message["message_id"]]] = copy.deepcopy(message)
            elif message not in continuation:
                continuation.append(copy.deepcopy(message))
        state["continuation"] = continuation
        conv["chatgpt_import"] = state
        page, tail = [], []

        def commit():
            nonlocal state
            if not page:
                return
            conv["chatgpt_import"] = state
            conv["messages"] = page[:]
            save_history_snapshot(conv, path, updated=updated)
            state = conv["chatgpt_import"]
            for saved in conv["messages"]:
                state["node_messages"][saved["import_source"]["node_id"]] = saved["message_id"]
            # Persist identities in the same next checkpoint; restart also
            # recovers the last committed page below if projection failed.
            page.clear()
            if progress:
                progress({"id": identifier, **state["counts"]})

        # Last page identities are canonical even if interruption preceded the
        # mapping update. Recover without reappending duplicate messages.
        for saved in conv.get("messages", []):
            origin = saved.get("import_source", {})
            if origin.get("conversation_id") == source_id and saved.get("message_id"):
                state["node_messages"][origin["node_id"]] = saved["message_id"]
        for node_id, node in chain:
            _check(cancel_event)
            message, info = _message(node_id, node, archive, path, source_id, write=True)
            if message is None:
                state["counts"]["retained_other_nodes"] += 1
                continue
            previous_id = state["node_messages"].get(node_id)
            if previous_id:
                previous = read_current_message(path, previous_id, include_importing=True)
                message.update({key: previous[key] for key in ("message_id", "ordinal", "window_id")})
            page.append(message)
            tail.append(message)
            tail = tail[-12:]
            state["counts"]["messages"] += 1
            state["counts"]["images"] += info
            state["counts"]["unavailable_parts"] += sum(p["type"] == "unavailable" for p in message.get("parts", []))
            if len(page) >= PAGE_SIZE:
                commit()
        commit()
        state["counts"]["retained_other_nodes"] += len(row["mapping"]) - len(chain)
        state["complete"] = True
        state.pop("continuation", None)
        conv["chatgpt_import"] = state
        # Refresh tail identities assigned during the page transactions.
        recent = [read_current_message(path, state["node_messages"][m["import_source"]["node_id"]], include_importing=True) for m in tail]
        local = [m for m in continuation if not m.get("import_source")]
        conv["messages"] = [*recent, *local]
        save_history_snapshot(conv, path, updated=updated)
        return {"id": identifier, "status": "imported", **state["counts"]}


def import_all(archive, directory, *, updated, cancel_event=None, names=None, progress=None):
    """Import one shard at a time. Never refresh a previously completed transcript.

    If the archive changed, preserve both independently identifiable source snapshots.
    New conversations receive membership on their first canonical save. The original
    graph stays in the source sidecar even when its active branch has no visible text.
    """
    from . import chat_projects
    directory = ensure_private_dir(pathlib.Path(directory))
    totals = collections.Counter()
    projects = {}
    for cid, row in archive.conversations():
        _check(cancel_event)
        template = row.get("conversation_template_id")
        project = None
        if isinstance(template, str) and template.startswith("g-p-"):
            chat_projects.validate_id(template)
            if template not in projects:
                projects[template] = chat_projects.create(directory, (names or {}).get(template, template),
                                                          exported_id=template)
            project = projects[template]
        stamp = _timestamp(row.get("update_time")) or updated
        result = import_conversation(archive, row, directory, updated=stamp, cancel_event=cancel_event,
                                     preserve_existing=True, project=project)
        totals[result["status"]] += 1
        totals["source_conversations"] += 1
        if project:
            totals["project_chats"] += 1
        if progress:
            progress(dict(totals))
    return dict(totals, projects=len(projects))
