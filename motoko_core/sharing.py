"""Realm and project sharing authority. The navigation index never grants access."""
from __future__ import annotations

import pathlib
import re
import sqlite3
import uuid
from dataclasses import dataclass

from . import chat_projects
from .state import durable_atomic_write

MARKER = ".memory-policy-v2"
CID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}")


def migrate(db, directory):
    """Metadata-only upgrade. Existing archives and reviewed memories stay untouched."""
    if db.execute("PRAGMA user_version").fetchone()[0] == 2:
        _realm(db, directory)
        return
    _realm(db, directory)
    db.execute("ALTER TABLE projects ADD COLUMN memory_mode TEXT NOT NULL DEFAULT 'shared'")
    db.execute("ALTER TABLE projects ADD COLUMN memory_generation INTEGER NOT NULL DEFAULT 0")
    db.execute("CREATE TABLE sharing(singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
               "realm TEXT NOT NULL, enabled INTEGER NOT NULL, revision INTEGER NOT NULL)")
    db.execute("CREATE TABLE dismissed(lineage TEXT PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP)")
    identity = uuid.uuid4().hex
    db.execute("INSERT INTO sharing VALUES(1,?,0,1)", (identity,))
    db.execute("PRAGMA user_version=2")
    # A missing registry after adoption must not look like a pre-upgrade realm.
    # This file contains only the identity, never an independent policy decision.
    durable_atomic_write(pathlib.Path(directory) / MARKER, identity)


def _realm(db, directory):
    marker = pathlib.Path(directory) / MARKER
    if db is None or db.execute("PRAGMA user_version").fetchone()[0] == 1:
        if marker.exists():
            raise ValueError("sharing registry unavailable; restore the matching registry")
        return "", 0, 0
    row = db.execute("SELECT realm,enabled,revision FROM sharing WHERE singleton=1").fetchone()
    if (not row or row[1] not in (0, 1) or type(row[2]) is not int or row[2] < 1
            or not re.fullmatch("[0-9a-f]{32}", row[0]) or not marker.is_file()
            or marker.stat().st_size != 32 or marker.read_text() != row[0]):
        raise ValueError("invalid sharing policy")
    return tuple(row)


def configure(directory, *, enabled=None, project=None, mode=None):
    """Caller holds the source mutation lock. Idempotent edits keep existing receipts valid."""
    if project is None:
        if type(enabled) is not bool:
            raise ValueError("use enable or disable")
    elif mode not in ("isolated", "shared"):
        raise ValueError("usage: /project memory shared|isolated")
    with chat_projects.registry(directory, write=True) as db:
        if project is not None:
            chat_projects.validate_id(project)
            if not db.execute("SELECT 1 FROM projects WHERE id=?", (project,)).fetchone():
                raise ValueError("chat project unavailable")
        migrate(db, directory)
        if project is None:
            db.execute("UPDATE sharing SET enabled=?, revision=revision+1 WHERE enabled!=?", (enabled, enabled))
        else:
            change = db.execute("UPDATE projects SET memory_mode=?,memory_generation=memory_generation+1 "
                                "WHERE id=? AND memory_mode!=?", (mode, project, mode))
            if change.rowcount:
                chat_projects.mark_edited(db, project)
    if project is not None and change.rowcount:
        from . import chat_directory
        with chat_directory.write(directory) as nav:
            nav.execute("DELETE FROM nav.backfill WHERE key='shared-sweep'")


@dataclass(frozen=True)
class Policy:
    realm: str
    enabled: bool
    revision: int
    project: str | None
    generation: int
    membership: int
    isolated: bool
    detached: bool
    outside: bool

    @property
    def stamp(self):
        return [self.realm, self.revision, self.project, self.generation, self.membership,
                self.isolated, self.detached, self.outside]

    @property
    def contributes(self):
        return self.enabled and not self.isolated and not self.detached

    @property
    def receives(self):
        return self.contributes and self.outside

    @property
    def mode(self):
        if self.isolated:
            return "isolated"
        if self.detached:
            return "former-project"
        return "shared" if self.enabled else "disabled" if self.revision else "compatibility"

    def permits(self, donor, *, explicit=False):
        if (self.realm, self.revision) != (donor.realm, donor.revision):
            return False
        if self.project and self.project == donor.project:
            return True
        if self.isolated or donor.isolated:
            return False
        # Explicit cross-chat choices predate adoption. Isolation always wins.
        if explicit and not self.enabled:
            return self.outside
        return self.receives and donor.contributes


def describe(directory, conv):
    p = resolve(directory, conv)
    return {"mode": p.mode, "realm_enabled": p.enabled, "policy_revision": p.revision,
            "project": p.project, "project_generation": p.generation,
            "outside": "auto" if p.outside else "off", "contributes": p.contributes,
            "receives": p.receives}


def inventory_counts(directory):
    """Bound operator previews even before the derived inventory is ready."""
    from . import chat_directory
    limit = 1000
    counts = {"limit_per_inventory": limit, "ordinary_projects": 0, "isolated_projects": 0,
              "listed_ordinary_chats": 0, "listed_restricted_chats": 0, "chat_inventory_incomplete": True}
    path = pathlib.Path(directory).absolute() / chat_directory.NAME
    with chat_projects.registry(directory) as db:
        _, _, revision = _realm(db, directory)
        if db is None:
            return counts
        field = "memory_mode" if revision else "'shared'"
        rows = db.execute("SELECT " + field + " FROM projects ORDER BY id LIMIT ?", (limit + 1,)).fetchall()
        counts["project_counts_capped"] = len(rows) > limit
        for mode, in rows[:limit]:
            if mode not in ("isolated", "shared"):
                raise ValueError("invalid project sharing policy")
            counts["isolated_projects" if mode == "isolated" else "ordinary_projects"] += 1
        if path.is_file():
            try:
                db.execute("PRAGMA busy_timeout=100")
                db.execute("ATTACH DATABASE ? AS nav", (path.as_uri() + "?mode=ro",))
                rows = db.execute("SELECT c.project,c.restricted," + field + " FROM nav.chats c "
                                  "LEFT JOIN projects p ON c.project=p.id ORDER BY c.id LIMIT ?", (limit + 1,)).fetchall()
                swept = db.execute("SELECT 1 FROM nav.backfill WHERE key='swept'").fetchone()
                counts["chat_inventory_incomplete"] = not swept or len(rows) > limit
                for owner, restricted, mode in rows[:limit]:
                    ordinary = mode == "shared" if owner else not restricted
                    counts["listed_ordinary_chats" if ordinary else "listed_restricted_chats"] += 1
            except sqlite3.Error:
                counts["chat_inventory_incomplete"] = True
    return counts


def resolve(directory, conv):
    project, membership = chat_projects.scope(conv)
    if type(membership) is not int or membership < 0:
        raise ValueError("invalid membership generation")
    generation, mode = 0, "shared"
    with chat_projects.registry(directory) as db:
        realm, enabled, revision = _realm(db, directory)
        if project is not None:
            chat_projects.validate_id(project)
            fields = "memory_mode,memory_generation" if revision else "'shared',0"
            row = db.execute("SELECT " + fields + " FROM projects WHERE id=?", (project,)).fetchone() if db else None
            if not row or row[0] not in ("shared", "isolated") or type(row[1]) is not int or row[1] < 0:
                raise ValueError("invalid project sharing policy")
            mode, generation = row
    return Policy(realm, bool(enabled), revision, project, generation, membership, mode == "isolated",
                  bool(not project and conv.get("project_history_restricted")), conv.get("recall_outside", "auto") == "auto")


def archive(directory, db):
    from .chat_directory import archive_policy
    project, restricted = archive_policy(db)
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='sharing_scope'").fetchone():
        row = db.execute("SELECT generation FROM sharing_scope WHERE singleton=1").fetchone()
    else:
        row = db.execute("SELECT COALESCE(json_extract(snapshot,'$.chat_project_generation'),0) "
                         "FROM state WHERE singleton=1").fetchone()
    if not row:
        raise ValueError("missing conversation policy")
    return resolve(directory, {"chat_project_id": project, "chat_project_generation": row[0],
                               "project_history_restricted": restricted})


def explicit(directory, target, cid):
    from .episodic_history import history_read_connection
    if not isinstance(cid, str) or not CID.fullmatch(cid):
        return False
    with history_read_connection(pathlib.Path(directory) / (cid + ".json"), blocking=False) as db:
        return db is not None and target.permits(archive(directory, db), explicit=True)


class Watch:
    def __init__(self, base, directory, conv):
        self.base, self.directory, self.conv = base, directory, conv
        self.initial = resolve(directory, conv)

    def verify(self):
        from .source_watch import SourceWatchChanged
        self.base.verify()
        try:
            if resolve(self.directory, self.conv) == self.initial:
                return
        except (OSError, sqlite3.Error, ValueError):
            pass
        raise SourceWatchChanged("memory sharing policy changed")
