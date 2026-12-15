"""Explicit realm-local history selections; metadata only and bounded in size.

Groups grant no filesystem authority. Their members are exact conversation IDs;
the history service still validates each archive and deletion tombstone. The
rollback journal keeps each update in one transaction and avoids an unwatched WAL.
"""

from __future__ import annotations

import contextlib
import pathlib
import re
import sqlite3
import uuid

from motoko_core.state import ensure_private_dir

SCHEMA = 1
MAX_GROUPS = 32
MAX_MEMBERS = 8
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}")


def validate_name(value: str) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ValueError("source group names and conversation IDs use letters, digits, hyphens and underscores")
    return value


def group_path(directory: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(directory).absolute() / ".source-groups.sqlite"


@contextlib.contextmanager
def _connection(directory, *, write=False):
    path = group_path(directory)
    if not write and not path.exists():
        yield None
        return
    if write:
        ensure_private_dir(path.parent)
    db = sqlite3.connect(str(path) if write else path.as_uri() + "?mode=ro",
                         uri=not write, timeout=0.1)
    try:
        if write:
            path.chmod(0o600)
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("PRAGMA synchronous=FULL")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0 and write:
            # Only an empty file is an uninitialized store.
            if db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                raise ValueError("unrecognized source group store")
            db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE groups(name TEXT PRIMARY KEY, generation TEXT NOT NULL);
                CREATE TABLE members(group_name TEXT NOT NULL, conversation_id TEXT NOT NULL,
                    PRIMARY KEY(group_name, conversation_id));
                PRAGMA user_version=1;
                COMMIT;
            """)
        elif version != SCHEMA:
            raise ValueError("unsupported source group schema")
        yield db
    finally:
        db.close()


def read_group(directory, name):
    validate_name(name)
    with _connection(directory) as db:
        if db is None:
            raise ValueError("source group is unavailable: " + name)
        with db:
            # A read transaction gives members and generation one consistent view.
            db.execute("BEGIN")
            row = db.execute("SELECT generation FROM groups WHERE name=?", (name,)).fetchone()
            if row is None:
                raise ValueError("source group is unavailable: " + name)
            members = [r[0] for r in db.execute(
                "SELECT conversation_id FROM members WHERE group_name=? ORDER BY conversation_id LIMIT ?",
                (name, MAX_MEMBERS + 1))]
            if len(members) > MAX_MEMBERS:
                raise ValueError("source group exceeds member budget")
            for member in members:
                validate_name(member)
            return {"name": name, "generation": row[0], "members": members}


def list_groups(directory):
    with _connection(directory) as db:
        if db is None:
            return []
        rows = db.execute("SELECT name FROM groups ORDER BY name LIMIT ?", (MAX_GROUPS + 1,)).fetchall()
        if len(rows) > MAX_GROUPS:
            raise ValueError("source group store exceeds group budget")
        return [r[0] for r in rows]


def save_group(directory, name, members):
    validate_name(name)
    if not isinstance(members, list) or not 1 <= len(members) <= MAX_MEMBERS:
        raise ValueError("a source group requires one to eight exact conversation IDs")
    members = sorted({validate_name(member) for member in members})
    with _connection(directory, write=True) as db, db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute("SELECT 1 FROM groups WHERE name=?", (name,)).fetchone()
        if not existing and db.execute("SELECT count(*) FROM groups").fetchone()[0] >= MAX_GROUPS:
            raise ValueError("source group limit reached")
        db.execute("INSERT OR REPLACE INTO groups VALUES (?,?)", (name, uuid.uuid4().hex))
        db.execute("DELETE FROM members WHERE group_name=?", (name,))
        db.executemany("INSERT INTO members VALUES (?,?)", [(name, member) for member in members])
    return read_group(directory, name)


def delete_group(directory, name):
    validate_name(name)
    with _connection(directory, write=True) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM members WHERE group_name=?", (name,))
        return bool(db.execute("DELETE FROM groups WHERE name=?", (name,)).rowcount)
