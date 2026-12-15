"""Content revisions for curated-memory derived artifacts.

Revisions describe the source rows actually supplied to synthesis. Legacy
artifacts cannot acquire trustworthy revisions without source reprocessing.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import threading


SCHEMA = "memory-sources-v1"


def valid_source_id(value) -> bool:
    return isinstance(value, str) and bool(value) and value not in {".", ".."} and not any(char in value for char in ("/", "\\", "\x00"))


def revision(row: dict, kind: str) -> str:
    fields = {
        "memory": ("id", "text", "source", "conversation_id", "importance", "pinned", "tags"),
        "conversation": ("id", "title", "summary", "messages"),
        "profile": ("text", "source_dependencies"),
    }[kind]
    value = {key: row.get(key) for key in fields}
    if kind == "conversation":
        # Synthesis consumes roles and text. Archiving may add stable IDs,
        # ordinals and window lineage without changing this source evidence.
        value["messages"] = [
            {"role": message.get("role"), "content": message.get("content")}
            for message in row.get("messages", [])
        ]
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def source_dependencies(memories: list[dict], conversations: list[dict], profile: dict | None = None) -> dict:
    result = {
        "schema": SCHEMA,
        "memories": {row["id"]: revision(row, "memory") for row in memories},
        "conversations": {row["id"]: revision(row, "conversation") for row in conversations},
    }
    if profile is not None:
        inherited = profile["source_dependencies"]
        for kind in ("memories", "conversations"):
            # The profile must have been validated before use. Conflicting
            # revisions indicate a concurrent source edit and invalidate output.
            for key, value in inherited[kind].items():
                if key in result[kind] and result[kind][key] != value:
                    result[kind][key] = "conflicting-source-revisions"
                else:
                    result[kind][key] = value
        result["profile"] = revision(profile, "profile")
    return result


def dependency_status(dependencies: dict | None, *, memories: dict, conversation_loader, profile_loader, raw_verifier=None) -> str:
    if not isinstance(dependencies, dict) or dependencies.get("schema") not in {SCHEMA, "memory-sources-v2"}:
        return "legacy source revisions require rebuilding"
    for kind, singular in (("memories", "memory"), ("conversations", "conversation")):
        rows = dependencies.get(kind)
        if not isinstance(rows, dict):
            return "invalid source revision manifest"
        for key, expected in rows.items():
            if kind == "conversations" and isinstance(expected, dict) and dependencies["schema"] == "memory-sources-v2":
                if not valid_source_id(key) or raw_verifier is None or not raw_verifier(key, expected):
                    return "raw conversation source changed or removed"
                continue
            if not valid_source_id(key) or not isinstance(expected, str):
                return "invalid source revision manifest"
            row = memories.get(key) if kind == "memories" else conversation_loader(key)
            if row is None or revision(row, singular) != expected:
                return f"{singular} source changed or removed"
    raw = dependencies.get("raw_conversations", {})
    if not isinstance(raw, dict) or len(raw) > 256:
        return "invalid raw source manifest"
    for key, expected in raw.items():
        if dependencies["conversations"].get(key) == expected:
            continue
        if not valid_source_id(key) or raw_verifier is None or not raw_verifier(key, expected):
            return "raw conversation source changed or removed"
    if "profile" in dependencies:
        profile = profile_loader()
        if profile is None or revision(profile, "profile") != dependencies["profile"]:
            return "profile source changed or removed"
        inherited = profile.get("source_dependencies")
        # Validate the profile itself as well as the inherited manifest. A
        # dossier with a truncated dependency map must not hide stale inputs.
        if dependency_status(inherited, memories=memories, conversation_loader=conversation_loader, profile_loader=lambda: None, raw_verifier=raw_verifier):
            return "profile source changed or removed"
        for kind in ("memories", "conversations"):
            if any(dependencies[kind].get(key) != value for key, value in inherited[kind].items()):
                return "incomplete inherited source revision manifest"
    return ""


_directory_scans = {}
_directory_scan_lock = threading.Lock()
_source_mutation_lock = threading.RLock()
_source_mutation_state = threading.local()


@contextlib.contextmanager
def source_mutation_lock(path: pathlib.Path, *, file_lock):
    """Serialize source publication and deletion across threads and processes.

    Source cleanup invokes memory writes recursively; keep the OS lock once
    per thread instead of deadlocking on separately opened flock descriptors.
    """
    with _source_mutation_lock:
        depths = getattr(_source_mutation_state, "depths", {})
        _source_mutation_state.depths = depths
        key = str(path)
        depth = depths.get(key, 0)
        depths[key] = depth + 1
        try:
            with contextlib.nullcontext() if depth else file_lock(path):
                yield
        finally:
            if depth:
                depths[key] = depth
            else:
                depths.pop(key, None)


def bounded_directory_paths(directory: pathlib.Path, cursor_path: pathlib.Path, *, limit: int, load_cursor, save_cursor, result_limit: int | None = None, accept=None, suffixes=(".json",)) -> list[pathlib.Path]:
    """Inspect at most limit directory entries, including restart cursor seeking.

    A live scandir iterator avoids a growing prefix scan each maintenance tick.
    After restart the last durable name is sought incrementally under the same
    entry budget; missing names cause a fresh sweep after reaching the end.
    New files behind the cursor are discovered on the next sweep.
    """
    if limit <= 0:
        return []
    key = (str(directory), str(cursor_path))
    result = []
    with _directory_scan_lock:
        state = _directory_scans.get(key)
        if state is None:
            state = {"iterator": os.scandir(directory), "seek": str(load_cursor(cursor_path).get("after", ""))}
            _directory_scans[key] = state
        after = None
        for _ in range(limit):
            try:
                entry = next(state["iterator"])
            except StopIteration:
                state["iterator"].close()
                _directory_scans.pop(key, None)
                after = ""
                break
            if state["seek"]:
                if entry.name == state["seek"]:
                    state["seek"] = ""
                continue
            after = entry.name
            if entry.name.endswith(suffixes) and entry.is_file(follow_symlinks=False):
                path = directory / entry.name
                if accept is None or accept(path):
                    result.append(path)
                    if result_limit is not None and len(result) >= result_limit:
                        break
        if after is not None:
            save_cursor(cursor_path, {"after": after})
    return result
