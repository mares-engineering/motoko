"""Bounded, rebuildable lookup over approved realm-local SKILL.md files.

The v1 SQLite projection records source signatures and lexical postings. It
never grants execution authority. Discovery visits a bounded page of directory
entries, including restart seeking; one parsed skill and its cursor commit
together. Ordinary queries never discover files or mutate this database.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import os
import pathlib
import sqlite3
import threading

from motoko_core.artifact_read_model import fingerprint, source_signature
from motoko_core.history_search import RecallStopped
from motoko_core.skills import parse_skill_markdown, skill_tokens, SKILL_SCHEMA, LEGACY_SKILL_SCHEMA, PREVIOUS_SKILL_SCHEMA
from motoko_core.source_access import open_source
from motoko_core.state import ensure_private_dir

MAX_SKILL_BYTES = 65536
_SCANS = {}
_SCAN_LOCK = threading.RLock()


def close_scans():
    """Close process-local iterators; durable cursors remain usable on restart."""
    with _SCAN_LOCK:
        for iterator, _seek in _SCANS.values():
            iterator.close()
        _SCANS.clear()


class SkillReadModel:
    def __init__(self, path, root):
        self.path, self.root = pathlib.Path(path).absolute(), pathlib.Path(root).absolute()

    @contextlib.contextmanager
    def connection(self, *, write=False):
        if not write and not self.path.exists():
            yield None
            return
        if write:
            ensure_private_dir(self.path.parent)
        db = sqlite3.connect(str(self.path) if write else self.path.as_uri() + "?mode=ro",
                             uri=not write, timeout=.1)
        db.row_factory = sqlite3.Row
        try:
            if write:
                self.path.chmod(0o600)
                db.execute("PRAGMA synchronous=FULL")
                db.execute("PRAGMA secure_delete=ON")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and write and not db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                db.executescript("""
                    BEGIN IMMEDIATE;
                    CREATE TABLE skills(path TEXT PRIMARY KEY,signature TEXT NOT NULL,slug TEXT NOT NULL,
                        metadata TEXT NOT NULL,body TEXT NOT NULL,digest TEXT NOT NULL,bounded INTEGER NOT NULL);
                    CREATE INDEX skills_slug ON skills(slug,path);
                    CREATE INDEX skills_bounded ON skills(bounded);
                    CREATE TABLE terms(term TEXT NOT NULL,path TEXT NOT NULL,PRIMARY KEY(term,path));
                    CREATE INDEX terms_path ON terms(path);
                    CREATE TABLE directories(path TEXT PRIMARY KEY,after TEXT NOT NULL,visit INTEGER NOT NULL);
                    CREATE INDEX directories_visit ON directories(visit,path);
                    CREATE INDEX directories_after ON directories(after);
                    CREATE TABLE state(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                    INSERT INTO directories VALUES ('','',0);
                    PRAGMA user_version=1;
                """)
                db.execute("INSERT INTO state VALUES ('root',?)", (str(self.root),))
                db.commit()
            elif version != 1:
                raise RecallStopped("skill-projection-schema-unsupported")
            root = db.execute("SELECT value FROM state WHERE key='root'").fetchone()
            if root is None or root[0] != str(self.root):
                raise RecallStopped("skill-projection-root-changed")
            yield db
        finally:
            db.close()

    def _contained(self, path):
        path = pathlib.Path(path)
        try:
            relative = path.relative_to(self.root)
        except ValueError:
            return False
        if len(relative.parts) > 32 or any(part in ("", ".", "..") or part.startswith(".") for part in relative.parts):
            return False
        current = self.root
        if current.is_symlink():
            return False
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                return False
        return True

    def _read(self, path, budget):
        budget.check()
        signature = source_signature(path)
        if not self._contained(path) or path.name != "SKILL.md" or signature is None:
            raise RecallStopped("skill-source-unavailable")
        if signature[2] > MAX_SKILL_BYTES:
            raise RecallStopped("skill-source-too-large")
        budget._consume("source_bytes", signature[2])
        with open_source(path, roots=[self.root]) as stream:
            if fingerprint(os.fstat(stream.fileno())) != signature:
                raise RecallStopped("skill-source-changed")
            raw = stream.read(signature[2])
            if fingerprint(os.fstat(stream.fileno())) != signature or source_signature(path) != signature:
                raise RecallStopped("skill-source-changed")
        try:
            row = parse_skill_markdown(raw.decode(), path=path)
        except (ValueError, UnicodeError) as exc:
            raise RecallStopped("skill-source-invalid") from exc
        if row.get("source_schema") not in {SKILL_SCHEMA, PREVIOUS_SKILL_SCHEMA, LEGACY_SKILL_SCHEMA}:
            raise RecallStopped("skill-source-schema-unsupported")
        if not row.get("slug") or not row.get("body"):
            raise RecallStopped("skill-source-invalid")
        return row, signature, hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _remove(db, path):
        db.execute("DELETE FROM terms WHERE path=?", (str(path),))
        db.execute("DELETE FROM skills WHERE path=?", (str(path),))

    def remove(self, path, budget):
        if not self.path.exists():
            return
        with self.connection(write=True) as db, db, budget.sql(db):
            self._remove(db, path)

    def _store(self, db, path, budget):
        row, signature, digest = self._read(path, budget)
        self._remove(db, path)
        body = row.pop("body")
        terms = skill_tokens("\n".join([row["name"], row["description"], "\n".join(row["triggers"]), body[:3000]]))
        db.execute("INSERT INTO skills VALUES (?,?,?,?,?,?,?)", (str(path), json.dumps(signature), row["slug"],
                   json.dumps(row), body, digest, int(len(terms) > 512)))
        db.executemany("INSERT INTO terms VALUES (?,?)", [(term, str(path)) for term in sorted(terms)[:512]])

    def refresh(self, path, budget):
        """Exact operator-owned mutation hook; no directory discovery."""
        path = pathlib.Path(path).absolute()
        with self.connection(write=True) as db, db, budget.sql(db):
            self._store(db, path, budget)

    def maintain(self, budget, *, max_entries=32):
        if not 1 <= max_entries <= 128:
            raise ValueError("invalid skill discovery limit")
        if not self.root.is_dir() or self.root.is_symlink():
            return {"parsed": 0, "visited": 0, "reason": "skill-root-unavailable"}
        key = None
        try:
            with _SCAN_LOCK, self.connection(write=True) as db, db, budget.sql(db):
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT * FROM directories ORDER BY visit,path LIMIT 1").fetchone()
                if row is None:
                    db.execute("INSERT INTO directories VALUES ('','',0)")
                    return {"parsed": 0, "visited": 0, "reason": "new-sweep"}
                directory = self.root / row["path"]
                key = (str(self.path), row["path"])
                if not self._contained(directory) or not directory.is_dir():
                    db.execute("DELETE FROM directories WHERE path=?", (row["path"],))
                    if key in _SCANS:
                        _SCANS.pop(key)[0].close()
                    return {"parsed": 0, "visited": 0, "reason": "directory-unavailable"}
                if key not in _SCANS:
                    _SCANS[key] = [os.scandir(directory), row["after"]]
                    while len(_SCANS) > 32:
                        oldest = next(iter(_SCANS))
                        _SCANS.pop(oldest)[0].close()
                iterator, seek = _SCANS[key]
                after, parsed, visited, reason = row["after"], 0, 0, "indexing"
                for _ in range(max_entries):
                    budget.check()
                    try:
                        entry = next(iterator)
                    except StopIteration:
                        _SCANS.pop(key)[0].close()
                        after, reason = "", "directory-complete"
                        break
                    visited += 1
                    if seek:
                        if entry.name == seek:
                            seek = ""
                            _SCANS[key][1] = ""
                        continue
                    after = entry.name
                    if entry.name.startswith(".") or entry.is_symlink():
                        continue
                    path = directory / entry.name
                    if entry.is_dir(follow_symlinks=False) and len(path.relative_to(self.root).parts) < 32:
                        db.execute("INSERT OR IGNORE INTO directories VALUES (?,'',0)", (str(path.relative_to(self.root)),))
                    elif entry.name == "SKILL.md" and entry.is_file(follow_symlinks=False):
                        current = db.execute("SELECT signature FROM skills WHERE path=?", (str(path),)).fetchone()
                        if current is None or json.loads(current[0]) != source_signature(path):
                            try:
                                self._store(db, path, budget)
                            except RecallStopped as exc:
                                if not exc.reason.startswith("skill-source-"):
                                    raise
                                self._remove(db, path)
                                reason = exc.reason
                            parsed = 1
                            break
                visit = db.execute("SELECT coalesce(max(visit),0)+1 FROM directories").fetchone()[0]
                db.execute("UPDATE directories SET after=?,visit=? WHERE path=?", (after, visit, row["path"]))
                cursor = db.execute("SELECT value FROM state WHERE key='gc-after'").fetchone()
                old = db.execute("SELECT path,signature FROM skills WHERE path>? ORDER BY path LIMIT 4",
                                 (cursor[0] if cursor else "",)).fetchall()
                removed = 0
                for stored in old:
                    budget.check()
                    if not self._contained(stored["path"]) or source_signature(stored["path"]) != json.loads(stored["signature"]):
                        self._remove(db, stored["path"])
                        removed += 1
                db.execute("INSERT OR REPLACE INTO state VALUES ('gc-after',?)", (old[-1]["path"] if old else "",))
                return {"parsed": parsed, "visited": visited, "removed": removed, "reason": reason}
        except BaseException:
            # A rolled-back SQL cursor must not share an advanced live iterator.
            with _SCAN_LOCK:
                if key in _SCANS:
                    _SCANS.pop(key)[0].close()
            raise

    def read(self, path, budget):
        with self.connection() as db:
            if db is None:
                raise RecallStopped("skill-projection-pending")
            with budget.sql(db):
                row = db.execute("SELECT * FROM skills WHERE path=?", (str(path),)).fetchone()
                if row is None:
                    raise RecallStopped("skill-projection-pending")
                if not self._contained(row["path"]) or source_signature(row["path"]) != json.loads(row["signature"]):
                    raise RecallStopped("skill-source-changed")
                budget._consume("source_bytes", len(row["metadata"].encode()) + len(row["body"].encode()))
                return dict(json.loads(row["metadata"]), body=row["body"], source_signature=json.loads(row["signature"]),
                            source_digest=row["digest"])

    def candidates(self, query, budget, *, slugs=()):
        with self.connection() as db:
            if db is None:
                return {"paths": [], "incomplete": True}
            with budget.sql(db):
                pending = (db.execute("SELECT 1 FROM directories WHERE visit=0 LIMIT 1").fetchone()
                           or db.execute("SELECT 1 FROM directories WHERE after>'' LIMIT 1").fetchone())
                bounded = db.execute("SELECT 1 FROM skills WHERE bounded=1 LIMIT 1").fetchone()
                scores, incomplete = collections.Counter(), bool(pending or bounded)
                for term in sorted(skill_tokens(query))[:12]:
                    rows = db.execute("SELECT path FROM terms WHERE term=? LIMIT 129", (term,)).fetchall()
                    incomplete |= len(rows) > 128
                    scores.update(row[0] for row in rows[:128])
                protected = []
                for slug in list(slugs)[:16]:
                    rows = db.execute("SELECT path FROM skills WHERE slug=? LIMIT 3", (slug,)).fetchall()
                    incomplete |= len(rows) > 2
                    protected.extend(row[0] for row in rows)
                paths = list(dict.fromkeys([*protected, *(path for path, _score in scores.most_common(32))]))
                return {"paths": paths[:48], "incomplete": incomplete or len(paths) > 48 or len(scores) > 32}
