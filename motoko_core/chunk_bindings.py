"""Bounded discovery and recovery of legacy content-addressed chunk references.

Some old indexes name a complete chunk hash but omit a stored-content path.
Discovery inspects owned index artifacts in the light lane, never original
documents. The registry contains locators only. Recovery requires an exact hash
match and writes an independently owned chunk for the selected index; it grants
no authority to retrieve the donor's other records or source paths.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import re
import sqlite3
import uuid

from motoko_core.artifact_read_model import source_signature
from motoko_core.history_search import RecallStopped
from motoko_core.memory_sources import bounded_directory_paths
from motoko_core.preparation_reads import read_owned_metadata
from motoko_core.source_access import open_source
from motoko_core.state import atomic_write, ensure_private_dir

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
MAX_BYTES = 131072


def recovered_path(identifier, digest):
    if not ID.fullmatch(identifier) or not DIGEST.fullmatch(digest):
        raise ValueError("invalid recovered chunk identity")
    return f"{identifier}.chunks/recovered-v1-{digest}.txt"


def _write_recovered(directory, identifier, digest, raw, budget):
    """Descriptor-owned atomic write; a replaced/symlink parent cannot redirect it."""
    relative = pathlib.Path(recovered_path(identifier, digest))
    root = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    folder, stream = None, None
    temporary = ".recover-" + uuid.uuid4().hex + ".tmp"
    try:
        try:
            os.mkdir(relative.parent.name, 0o700, dir_fd=root)
        except FileExistsError:
            pass
        folder = os.open(relative.parent.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
        stream = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=folder)
        pending = memoryview(raw)
        while pending:
            budget.check()
            pending = pending[os.write(stream, pending[:32768]):]
        os.fsync(stream)
        os.close(stream)
        stream = None
        budget.check()
        os.replace(temporary, relative.name, src_dir_fd=folder, dst_dir_fd=folder)
        os.fsync(folder)
        os.fsync(root)
    finally:
        if stream is not None:
            os.close(stream)
        if folder is not None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=folder)
            os.close(folder)
        os.close(root)
    return relative.as_posix()


class ChunkBindings:
    def __init__(self, catalog, indexes):
        self.catalog = catalog
        self.indexes = pathlib.Path(indexes).absolute()
        self.path = catalog.directory / "chunk-bindings.sqlite"

    @contextlib.contextmanager
    def connection(self, *, write=False):
        if not write and not self.path.exists():
            yield None
            return
        if write:
            ensure_private_dir(self.path.parent)
        db = sqlite3.connect(str(self.path) if write else self.path.as_uri() + "?mode=ro", uri=not write, timeout=.1)
        db.row_factory = sqlite3.Row
        try:
            if write:
                self.path.chmod(0o600)
                db.execute("PRAGMA synchronous=FULL")
            schema = db.execute("PRAGMA user_version").fetchone()[0]
            if schema == 0 and write and not db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                db.executescript("""
                    BEGIN IMMEDIATE;
                    CREATE TABLE chunks(digest TEXT NOT NULL,identifier TEXT NOT NULL,key TEXT NOT NULL,
                        generation TEXT NOT NULL,PRIMARY KEY(digest,identifier,key));
                    CREATE INDEX chunks_owner ON chunks(identifier,key);
                    CREATE TABLE owners(identifier TEXT PRIMARY KEY,generation TEXT NOT NULL,
                        after_key TEXT NOT NULL,complete INTEGER NOT NULL);
                    CREATE TABLE state(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                    PRAGMA user_version=1;
                    COMMIT;
                """)
            elif schema != 1:
                raise ValueError("unsupported legacy chunk locator schema; rebuild derived locators")
            yield db
        finally:
            db.close()

    def discover(self, budget):
        """Eight directory entries, one 32 KiB artifact page, eight locators."""
        if not self.indexes.is_dir():
            return {"records": 0, "reason": "no-indexes"}
        self._gc(budget)
        with self.connection(write=True) as db, budget.sql(db):
            pending = db.execute("SELECT value FROM state WHERE key='pending'").fetchone()
        if pending is None:
            paths = bounded_directory_paths(self.indexes, self.path.with_suffix(".cursor.json"), limit=8, result_limit=1,
                load_cursor=lambda path: (read_owned_metadata(path, budget) or {}) if path.exists() else {},
                save_cursor=lambda path, value: atomic_write(path, json.dumps(value)),
                accept=lambda path: bool(ID.fullmatch(path.stem)))
            if not paths:
                return {"records": 0, "reason": "discovery-pending"}
            identifier = paths[0].stem
            with self.connection(write=True) as db, db, budget.sql(db):
                db.execute("INSERT OR REPLACE INTO state VALUES ('pending',?)", (identifier,))
        else:
            identifier = pending[0]
        if not ID.fullmatch(identifier):
            raise ValueError("invalid legacy chunk discovery checkpoint")
        owner = "chunk-locator:" + identifier
        result = self.catalog.maintain(owner, self.indexes / (identifier + ".json"), budget=budget,
                                       max_bytes=32768, max_records=8)
        if result["ready"]:
            header = self.catalog.read(owner, "[]", budget=budget)["metadata"]
            if header.get("id") != identifier:
                result = dict(result, ready=False, reason="index-identity-mismatch")
            else:
                result = self._register(identifier, owner, budget)
        if result.get("complete") or not result["ready"] and result["reason"] != "indexing":
            with self.connection(write=True) as db, db, budget.sql(db):
                db.execute("DELETE FROM state WHERE key='pending'")
            if not result["ready"]:
                self.catalog.delete(owner)
        return result

    def _gc(self, budget):
        with self.connection(write=True) as db, db, budget.sql(db):
            cursor = db.execute("SELECT value FROM state WHERE key='gc-after'").fetchone()
            page = db.execute("SELECT rowid,identifier,generation FROM chunks WHERE rowid>? ORDER BY rowid LIMIT 8",
                              (int(cursor[0]) if cursor else 0,)).fetchall()
            for row in page:
                owner = "chunk-locator:" + row["identifier"]
                state = self.catalog.status(owner, budget=budget)
                if not state["ready"] or state["generation"] != row["generation"]:
                    db.execute("DELETE FROM chunks WHERE rowid=?", (row["rowid"],))
                if source_signature(self.indexes / (row["identifier"] + ".json")) is None:
                    self.catalog.delete(owner)
            db.execute("INSERT OR REPLACE INTO state VALUES ('gc-after',?)", (str(page[-1]["rowid"] if page else 0),))

    def _register(self, identifier, owner, budget):
        generation = self.catalog.status(owner, budget=budget)["generation"]
        with self.connection(write=True) as db, db, budget.sql(db):
            cursor = db.execute("SELECT generation,after_key,complete FROM owners WHERE identifier=?", (identifier,)).fetchone()
            after = cursor[1] if cursor and cursor[0] == generation else ""
            if cursor and cursor[0] == generation and cursor[2]:
                return {"ready": True, "complete": True, "records": 0}
            page = self.catalog.select(owner, kind="chunk", after=after, limit=8, budget=budget)
            for key in page["keys"]:
                row = self.catalog.read(owner, key, budget=budget)
                value = row["metadata"]
                digest = str(value.get("content_sha256") or "")
                if DIGEST.fullmatch(digest) and (value.get("content_path") or row["text"] and row["digest"] == digest
                        or source_signature(self.indexes / recovered_path(identifier, digest)) is not None):
                    db.execute("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?)", (digest, identifier, key, generation))
                after = key
            if self.catalog.status(owner, budget=budget).get("generation") != generation:
                raise RecallStopped("legacy-chunk-source-changed")
            complete = not page["coverage"]["incomplete"]
            db.execute("INSERT OR REPLACE INTO owners VALUES (?,?,?,?)", (identifier, generation, after, complete))
            return {"ready": True, "complete": complete, "records": len(page["keys"])}

    def materialize(self, identifier, digest, budget):
        """Resolve at most four exact donors, verify bytes and give target ownership."""
        recovered_path(identifier, digest)  # Validate before deriving any path.
        with self.connection() as db:
            if db is None:
                return None
            with budget.sql(db):
                choices = db.execute("SELECT * FROM chunks WHERE digest=? ORDER BY identifier,key LIMIT 4", (digest,)).fetchall()
        for choice in choices:
            owner = "chunk-locator:" + choice["identifier"]
            state = self.catalog.status(owner, budget=budget)
            if not state["ready"] or state["generation"] != choice["generation"]:
                continue
            row = self.catalog.read(owner, choice["key"], budget=budget)
            value, raw = row["metadata"], row["text"].encode()
            signature, source = None, None
            if not raw:
                source = self.indexes / str(value.get("content_path") or recovered_path(choice["identifier"], digest))
                signature = source_signature(source)
                try:
                    with open_source(source, roots=[self.indexes]) as stream:
                        size = os.fstat(stream.fileno()).st_size
                        if size > MAX_BYTES:
                            continue
                        if size > budget.max_source_bytes - budget.source_bytes:
                            raise RecallStopped("source-bytes-exhausted")
                        raw = stream.read(MAX_BYTES + 1)
                        budget._consume("source_bytes", len(raw))
                except (OSError, ValueError):
                    continue
                if source_signature(source) != signature:
                    continue
            if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != digest:
                continue
            try:
                raw.decode("utf-8")
            except UnicodeError:
                continue
            current = self.catalog.status(owner, budget=budget)
            if not current["ready"] or current["generation"] != choice["generation"]:
                continue
            relative = _write_recovered(self.indexes, identifier, digest, raw, budget)
            # This independently owned copy can serve later exact-hash
            # references even after the first donor is gone. Rediscovery of
            # an unchanged canonical index must notice new recovered files.
            with self.connection(write=True) as db, db, budget.sql(db):
                db.execute("UPDATE owners SET after_key='',complete=0 WHERE identifier=?", (identifier,))
            return relative
        return None

    def remove(self, identifier, budget):
        """Canonical-owner deletion also removes any inline donor projection."""
        self.catalog.delete("chunk-locator:" + identifier)
        with self.connection() as db:
            if db is None:
                return
        with self.connection(write=True) as db, db, budget.sql(db):
            db.execute("DELETE FROM chunks WHERE identifier=?", (identifier,))
            db.execute("DELETE FROM owners WHERE identifier=?", (identifier,))
            db.execute("DELETE FROM state WHERE key='pending' AND value=?", (identifier,))


def restore_selected(catalog, owner, budget, *, enrich):
    """Retry one legacy record in a selected projection per light tick.

    The cursor belongs to that projection. Old schema-3 projections need no
    whole-store rewrite; a bounded keyset sweep visits existing empty records.
    """
    state = catalog.status(owner, budget=budget)
    if not state["ready"]:
        return {"examined": 0, "restored": 0, "reason": "projection-pending"}
    model = catalog.model(owner)
    with model.connection(write=True) as db, db, budget.sql(db):
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS legacy_chunk_recovery_v1(owner TEXT PRIMARY KEY,generation TEXT NOT NULL,after_key TEXT NOT NULL)")
        cursor = db.execute("SELECT generation,after_key FROM legacy_chunk_recovery_v1 WHERE owner=?", (owner,)).fetchone()
        after = cursor[1] if cursor and cursor[0] == state["generation"] else ""
        row = db.execute("SELECT key,metadata,text FROM records WHERE owner=? AND generation=? AND kind='chunk' AND key>? ORDER BY key LIMIT 1",
                         (owner, state["generation"], after)).fetchone()
        restored = 0
        if row:
            budget._consume("source_bytes", len(row["metadata"].encode()) + len(row["text"].encode()))
            value = json.loads(row["metadata"])
            if value.get("duplicate_of_existing_index") and not row["text"]:
                value = enrich(json.loads(row["key"]), value, budget)
                if value.get("content"):
                    model._insert(db, owner, state["generation"], json.loads(row["key"]), value, budget)
                    restored = 1
        current = catalog.status(owner, budget=budget)
        if not current["ready"] or current["generation"] != state["generation"]:
            raise RecallStopped("artifact-source-changed")
        db.execute("INSERT OR REPLACE INTO legacy_chunk_recovery_v1 VALUES (?,?,?)",
                   (owner, state["generation"], row["key"] if row else ""))
        return {"examined": int(row is not None), "restored": restored,
                "reason": "restored" if restored else "scan-pending"}
