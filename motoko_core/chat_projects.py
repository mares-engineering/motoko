"""Named projects within one conversation realm. Membership lives in canonical history."""
from __future__ import annotations

import contextlib
import json
import pathlib
import re
import sqlite3
import time
import uuid

from .state import ensure_private_dir

SCHEMA = 2
PAGE = 40
PROJECT_ID = re.compile(r"(?:project-[0-9a-f]{32}|g-p-[0-9a-f]{32})")
FIELDS = "id,name,instructions,sources,revision"


def validate_id(value):
    if not isinstance(value, str) or not PROJECT_ID.fullmatch(value):
        raise ValueError("invalid chat project ID")
    return value


def label(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 160 or not value.isprintable():
        raise ValueError("project name must contain 1 to 160 printable characters")
    return value.strip()


@contextlib.contextmanager
def registry(directory, *, write=False):
    path = pathlib.Path(directory).absolute() / ".chat-projects.sqlite"
    if not write and not path.exists():
        yield None
        return
    if write:
        ensure_private_dir(path.parent)
    db = sqlite3.connect(path if write else path.as_uri() + "?mode=ro", uri=not write)
    try:
        db.row_factory = sqlite3.Row
        if write:
            path.chmod(0o600)
            db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0 and write and not db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
            db.execute("CREATE TABLE projects(id TEXT PRIMARY KEY, name TEXT NOT NULL, "
                       "instructions TEXT NOT NULL, sources TEXT NOT NULL, revision INTEGER NOT NULL)")
            db.execute("CREATE INDEX project_names ON projects(name COLLATE NOCASE,id)")
            db.execute("PRAGMA user_version=1")
        elif version not in (1, SCHEMA):
            raise ValueError("unsupported chat project schema")
        yield db
        db.commit()
    finally:
        db.close()


def record(row):
    if row is None:
        raise ValueError("chat project unavailable")
    result = dict(row)
    validate_id(result["id"])
    label(result["name"])
    if type(result["revision"]) is not int or result["revision"] < 1:
        raise ValueError("invalid project revision")
    if not isinstance(result["sources"], str) or len(result["sources"]) > 131072:
        raise ValueError("invalid project source manifest")
    result["sources"] = json.loads(result["sources"])
    if not isinstance(result["sources"], list) or len(result["sources"]) > 16:
        raise ValueError("invalid project source manifest")
    if not isinstance(result["instructions"], str) or len(result["instructions"].encode()) > 8192:
        raise ValueError("invalid project instructions")
    for item in result["sources"]:
        if not isinstance(item, dict):
            raise ValueError("invalid project source")
        kind = item.get("kind")
        if kind == "file" and set(item) == {"kind", "path"} and isinstance(item["path"], str) and pathlib.Path(item["path"]).is_absolute():
            continue
        if kind in {"index","topic","dossier"} and set(item) == {"kind","id"} and isinstance(item["id"], str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", item["id"]):
            continue
        raise ValueError("invalid project source")
    return result


def read(directory, identifier):
    validate_id(identifier)
    with registry(directory) as db:
        return record(db.execute("SELECT " + FIELDS + " FROM projects WHERE id=?", (identifier,)).fetchone()
                      if db is not None else None)


def for_chat(directory, conv):
    if "chat_project_id" not in conv:
        return None
    if conv.get("context_profile") != "general-v1":
        raise ValueError("named chat projects require the general conversation engine")
    return read(directory, conv["chat_project_id"])


def mark_edited(db, identifier):
    # Additive metadata. Older registries have no historical project-edit clock.
    db.execute("CREATE TABLE IF NOT EXISTS project_edits("
               "id TEXT PRIMARY KEY, edited REAL NOT NULL)")
    db.execute("INSERT OR REPLACE INTO project_edits VALUES(?,?)", (identifier, time.time()))


def create(directory, name, *, exported_id=None, isolated=False):
    name = label(name)
    identifier = validate_id(exported_id) if exported_id else "project-" + uuid.uuid4().hex
    with registry(directory, write=True) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='retired'").fetchone() and db.execute(
                "SELECT 1 FROM retired WHERE id=?", (identifier,)).fetchone():
            raise ValueError("chat project was deleted")
        if isolated:
            from .sharing import migrate
            migrate(db, directory)
        inserted = db.execute("INSERT INTO projects(" + FIELDS + ") VALUES (?,?,'','[]',1) ON CONFLICT(id) DO NOTHING",
                   (identifier, label(name)))
        if inserted.rowcount and isolated:
            db.execute("UPDATE projects SET memory_mode='isolated',memory_generation=1 WHERE id=?", (identifier,))
        if inserted.rowcount and not exported_id:
            mark_edited(db, identifier)
    return read(directory, identifier)


def page_rows(db, directory, offset, limit):
    from .chat_directory import NAME
    edited = "CAST(0 AS REAL)"
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='project_edits'").fetchone():
        edited = "COALESCE((SELECT edited FROM project_edits WHERE id=p.id),0)"
    inventory = (pathlib.Path(directory) / NAME).absolute()
    if inventory.exists():
        if "nav" not in {row[1] for row in db.execute("PRAGMA database_list")}:
            db.execute("ATTACH DATABASE ? AS nav", (inventory.as_uri() + "?mode=ro",))
        version = db.execute("PRAGMA nav.user_version").fetchone()[0]
        if version not in (1, 2):
            raise ValueError("unsupported chat directory schema")
        stamp = "recency"
        if version == 1 or db.execute("SELECT 1 FROM nav.chats INDEXED BY missing_order WHERE recency IS NULL LIMIT 1").fetchone():
            from .text import conversation_recency_key
            db.create_function("project_timestamp", 1,
                               lambda value: conversation_recency_key({"updated": value})[0], deterministic=True)
            stamp = "project_timestamp(updated)" if version == 1 else "COALESCE(recency,project_timestamp(updated))"
        latest = f"(SELECT MAX({stamp}) FROM nav.chats WHERE project=p.id AND visible=1)"
        edited = f"MAX({edited},COALESCE({latest},0))"
    return [dict(row) for row in db.execute(
        f"SELECT p.id,p.name FROM projects p ORDER BY {edited} DESC,p.name COLLATE NOCASE,p.id LIMIT ? OFFSET ?",
        (limit, offset))]


def page(directory, offset=0):
    if type(offset) is not int or offset < 0:
        raise ValueError("invalid project page offset")
    with registry(directory) as db:
        return page_rows(db, directory, offset, PAGE) if db is not None else []


def edit(directory, identifier, action, value):
    """Apply operator edits under one writer transaction; immutable IDs survive renames."""
    validate_id(identifier)
    with registry(directory, write=True) as db:
        project = record(db.execute("SELECT " + FIELDS + " FROM projects WHERE id=?", (identifier,)).fetchone())
        if action == "rename":
            project["name"] = label(value)
        elif action == "instructions":
            if not isinstance(value, str) or len(value.encode()) > 8192:
                raise ValueError("project instructions exceed the 8192-byte limit")
            project["instructions"] = value
        elif action in {"add-source", "remove-source"}:
            sources = project["sources"]
            if action == "add-source" and value not in sources:
                if len(sources) >= 16:
                    raise ValueError("project source limit reached")
                sources.append(value)
            elif action == "remove-source":
                sources.remove(value)
        else:
            raise ValueError("unknown project edit")
        encoded = json.dumps(project["sources"])
        project["revision"] += int(action != "rename")
        record({**project, "sources": encoded})  # Reject an invalid edit before committing it.
        db.execute("UPDATE projects SET name=?,instructions=?,sources=?,revision=? WHERE id=?",
                   (project["name"], project["instructions"], encoded, project["revision"], identifier))
        mark_edited(db, identifier)
    return project


def assign(conv, project):
    if project and conv.get("context_profile") != "general-v1":
        raise ValueError("enable the general conversation engine before assigning a project")
    if conv.get("queued_prompts"):
        raise ValueError("clear queued prompts before moving this conversation")
    destination = validate_id(project["id"]) if project else None
    if destination != conv.get("chat_project_id"):
        conv["chat_project_generation"] = conv.get("chat_project_generation", 0) + 1
    if destination or conv.get("chat_project_id"):
        conv["project_history_restricted"] = True
    if destination:
        conv["chat_project_id"] = destination
    else:
        conv.pop("chat_project_id", None)


def scope(conv):
    """Old unassigned chats and their queued records share the initial generation."""
    return conv.get("chat_project_id"), conv.get("chat_project_generation", 0)


def scope_fields(conv):
    identifier, generation = scope(conv)
    return {"chat_project_id": identifier, "chat_project_generation": generation}


def automatic_policy(directory, conv):
    """Capture only durable scope identifiers; old unassigned work keeps its original grant."""
    from .chat_directory import project_epoch
    from .sharing import resolve
    policy = resolve(directory, conv)
    sharing = {"sharing": policy.stamp} if policy.revision else {}
    project = for_chat(directory, conv)
    if project:
        return {**scope_fields(conv), "revision": project["revision"], "members": project_epoch(directory, project["id"]), **sharing}
    if conv.get("chat_project_generation"):
        return {**scope_fields(conv), **sharing}
    return sharing or None


def memory_file(directory, identifier):
    return ensure_private_dir(pathlib.Path(directory).parent / "chat-project-memory") / (validate_id(identifier) + ".jsonl")


def effective_items(conv, project):
    items = list(conv.get("context_items", []))
    if project:
        items.extend(item for item in project["sources"] if item not in items)
    return dict(conv, context_items=items)


def same_authority(left, right):
    if left is None or right is None:
        return left is right
    return all(left[key] == right[key] for key in ("id", "revision", "instructions", "sources"))


def require_owner(db, directory, conv):
    """Hold an owner read lock through canonical publication, fencing concurrent retirement."""
    if "chat_project_id" not in conv:
        return
    identifier = validate_id(conv["chat_project_id"])
    if conv.get("context_profile") != "general-v1":
        raise ValueError("named chat projects require the general conversation engine")
    path = pathlib.Path(directory).absolute() / ".chat-projects.sqlite"
    if not path.is_file():
        raise ValueError("chat project unavailable")
    db.execute("ATTACH DATABASE ? AS project_owners", (path.as_uri() + "?mode=ro",))
    if db.execute("PRAGMA project_owners.user_version").fetchone()[0] not in (1, SCHEMA):
        raise ValueError("unsupported chat project schema")
    owner = db.execute("SELECT " + FIELDS + " FROM project_owners.projects WHERE id=?", (identifier,)).fetchone()
    record(dict(zip(FIELDS.split(","), owner)) if owner else None)


class ProjectWatch:
    """Hold one instruction/source revision through final answer publication."""
    def __init__(self, base, directory, project):
        from .chat_directory import project_epoch
        self.base, self.directory, self.project = base, directory, project
        self.epoch = project_epoch(directory, project["id"])

    def verify(self):
        from .source_watch import SourceWatchChanged
        self.base.verify()
        try:
            current = read(self.directory, self.project["id"])
            from .chat_directory import project_epoch
            epoch = project_epoch(self.directory, self.project["id"])
        except (ValueError, OSError, sqlite3.Error):
            raise SourceWatchChanged("chat project unavailable") from None
        if not same_authority(current, self.project) or self.epoch != epoch:
            raise SourceWatchChanged("chat project changed")


def retire(directory, identifier):
    """Keep the original owner for independently reviewed memories, jobs and inspection."""
    from .chat_directory import missing_inventory, write
    validate_id(identifier)
    directory = pathlib.Path(directory)
    if missing_inventory(directory):
        raise ValueError("project deletion awaits conversation directory migration")
    with write(directory) as db:
        # Membership creation, forks and retirement take the same directory
        # writer before inspecting the owner. Every successful commit sees the other.
        path = (directory / ".chat-projects.sqlite").absolute()
        if not path.exists():
            raise ValueError("chat project unavailable")
        db.execute("ATTACH DATABASE ? AS owners", (path.as_uri() + "?mode=rw",))
        if db.execute("PRAGMA owners.user_version").fetchone()[0] not in (1, SCHEMA):
            raise ValueError("unsupported chat project schema")
        row = db.execute("SELECT " + FIELDS + " FROM owners.projects WHERE id=?", (identifier,)).fetchone()
        owner = record(dict(zip(FIELDS.split(","), row)) if row else None)
        if db.execute("SELECT 1 FROM nav.chats WHERE project=? LIMIT 1", (identifier,)).fetchone():
            raise ValueError("remove or move every member chat before deleting this project")
        db.execute("CREATE TABLE IF NOT EXISTS owners.retired(id TEXT PRIMARY KEY,record TEXT NOT NULL)")
        db.execute("INSERT INTO owners.retired VALUES(?,?)", (identifier, json.dumps(owner)))
        db.execute("DELETE FROM owners.projects WHERE id=?", (identifier,))
        from .continuity import enqueue
        enqueue(db, "m:" + identifier)
