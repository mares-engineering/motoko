"""Bounded discovery and candidate lookup over existing document embeddings.

Canonical vector JSON remains authoritative. A tiny binding table locates stores
by exact source index; light maintenance projects their rows with deterministic
sparse random hyperplane buckets. Querying probes indexed buckets and reranks a
bounded union with the original dense-vector scorer. Approximate/truncated
coverage is explicit, and vectors never authorize a document read.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import json
import math
import pathlib
import random
import re
import sqlite3

from motoko_core.artifact_read_model import source_signature
from motoko_core.history_search import RecallStopped
from motoko_core.memory_sources import bounded_directory_paths
from motoko_core.preparation_reads import read_owned_metadata
from motoko_core.state import atomic_write, ensure_private_dir
from motoko_core.vector_store import vector_query_rank_rows, vector_query_row_haystack

BUCKET_SCHEMA = "sparse-hyperplanes-v1"
MAX_DIMS = 8192
MAX_CANDIDATES = 96
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}\Z")


@functools.lru_cache(maxsize=8)
def _planes(dims):
    rng = random.Random(0x4D4F544F4B4F + dims)
    return tuple(tuple((rng.randrange(dims), rng.choice((-1, 1))) for _ in range(32))
                 for _ in range(64))


def buckets(vector):
    if (not isinstance(vector, list) or not 1 <= len(vector) <= MAX_DIMS
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in vector)):
        raise ValueError("invalid dense vector")
    signs = [sum(vector[d] * weight for d, weight in plane) >= 0 for plane in _planes(len(vector))]
    return [sum(int(signs[band * 8 + bit]) << bit for bit in range(8)) for band in range(8)]


def enrich_vector_projection(path, value, budget):
    budget.check()
    if len(path) != 2 or path[0] != "rows" or not isinstance(value, dict):
        return value
    value = dict(value)
    try:
        values = buckets(value.get("vector"))
    except ValueError:
        value["_vector_unavailable"] = True
        return value
    value["_retrieval_attributes"] = [("vector-bucket", f"{i}:{v}") for i, v in enumerate(values)]
    value["_bucket_schema"] = BUCKET_SCHEMA
    value["text"] = vector_query_row_haystack(value)
    return value


class VectorBindings:
    def __init__(self, directory):
        self.directory = pathlib.Path(directory).absolute()
        self.path = self.directory / "vector-bindings.sqlite"

    @contextlib.contextmanager
    def connection(self, *, write=False):
        if not write and not self.path.exists():
            yield None
            return
        if write:
            ensure_private_dir(self.directory)
        db = sqlite3.connect(str(self.path) if write else self.path.as_uri() + "?mode=ro",
                             uri=not write, timeout=.1)
        db.row_factory = sqlite3.Row
        try:
            if write:
                self.path.chmod(0o600)
                db.execute("PRAGMA synchronous=FULL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and write and not db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                db.executescript("""
                    BEGIN IMMEDIATE;
                    CREATE TABLE stores(id TEXT PRIMARY KEY, index_id TEXT NOT NULL,
                        path TEXT NOT NULL, signature TEXT NOT NULL, created TEXT NOT NULL);
                    CREATE INDEX stores_index ON stores(index_id,created DESC,id);
                    CREATE TABLE state(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    PRAGMA user_version=1;
                    COMMIT;
                """)
            elif version != 1:
                raise ValueError("unsupported vector binding schema; rebuild derived bindings")
            yield db
        finally:
            db.close()

    def register(self, source, header, *, budget):
        identifier = header.get("id", "")
        index = header.get("source_index", {})
        index_id = index.get("id", "") if isinstance(index, dict) else ""
        source = pathlib.Path(source).absolute()
        if (not isinstance(identifier, str) or not _ID.fullmatch(identifier)
                or not isinstance(index_id, str) or not _ID.fullmatch(index_id)
                or source.name != identifier + ".json"):
            return False
        signature = source_signature(source)
        if signature is None:
            return False
        with self.connection(write=True) as db, db, budget.sql(db):
            db.execute("INSERT OR REPLACE INTO stores VALUES (?,?,?,?,?)",
                       (identifier, index_id, str(source), json.dumps(signature), str(header.get("created", ""))[:80]))
        return True

    def selected(self, index_id, *, budget, limit=3):
        if not 1 <= limit <= 8:
            raise ValueError("invalid vector binding limit")
        with self.connection() as db:
            if db is None:
                return []
            with budget.sql(db):
                rows = db.execute("SELECT * FROM stores WHERE index_id=? ORDER BY created DESC,id LIMIT ?",
                                  (index_id, limit)).fetchall()
                return [dict(row) for row in rows if source_signature(row["path"]) == json.loads(row["signature"])]

    def remove(self, identifier, *, budget):
        with self.connection(write=True) as db, db, budget.sql(db):
            db.execute("DELETE FROM stores WHERE id=?", (identifier,))
            db.execute("DELETE FROM state WHERE key='pending' AND value=?", (identifier + ".json",))

    def discover(self, directory, catalog, *, budget):
        """One legacy store at a time; progress survives interruptions/restarts."""
        directory = pathlib.Path(directory).absolute()
        if not directory.exists():
            return {"discovered": 0}
        with self.connection(write=True) as db, db, budget.sql(db):
            pending = db.execute("SELECT value FROM state WHERE key='pending'").fetchone()
        if pending is None:
            cursor = self.directory / "vector-discovery.json"
            paths = bounded_directory_paths(directory, cursor, limit=8, result_limit=1,
                load_cursor=lambda path: (read_owned_metadata(path, budget) or {}) if path.exists() else {},
                save_cursor=lambda path, value: atomic_write(path, json.dumps(value)),
                accept=lambda path: bool(_ID.fullmatch(path.stem)))
            if not paths:
                return {"discovered": 0}
            source = paths[0]
            try:
                sidecar = read_owned_metadata(source.with_suffix(".catalog"), budget)
            except (OSError, ValueError):
                sidecar = None
            if sidecar is not None and self.register(source, sidecar, budget=budget):
                return {"discovered": 1}
            with self.connection(write=True) as db, db, budget.sql(db):
                db.execute("INSERT OR REPLACE INTO state VALUES ('pending',?)", (source.name,))
        else:
            name = pending[0]
            if pathlib.Path(name).name != name or not _ID.fullmatch(pathlib.Path(name).stem):
                raise ValueError("invalid vector discovery checkpoint")
            source = directory / name
        owner = "vector:" + source.stem
        report = catalog.maintain(owner, source, budget=budget, max_bytes=65536,
                                  max_records=16, enrich=enrich_vector_projection)
        if report["ready"]:
            self.register(source, catalog.read(owner, "[]", budget=budget)["metadata"], budget=budget)
        if report["ready"] or report["reason"] != "indexing":
            with self.connection(write=True) as db, db, budget.sql(db):
                db.execute("DELETE FROM state WHERE key='pending'")
        return dict(report, discovered=int(report["ready"]))


class VectorCandidates:
    def __init__(self, catalog, bindings, *, compatible, embed):
        self.catalog, self.bindings = catalog, bindings
        self.compatible, self.embed = compatible, embed
        self.query_vectors = {}

    def __call__(self, owner, query, budget):
        index = self.catalog.read(owner, "[]", budget=budget)["metadata"]
        report = {"rows": [], "incomplete": False, "approximate": False, "candidate_count": 0}
        for binding in self.bindings.selected(index.get("id", ""), budget=budget):
            vector_owner = "vector:" + binding["id"]
            state = self.catalog.status(vector_owner, budget=budget)
            if not state["ready"]:
                report["incomplete"] = True
                continue
            store = self.catalog.read(vector_owner, "[]", budget=budget)["metadata"]
            if store.get("source_index", {}).get("id") != index.get("id"):
                continue
            route = self.compatible(store, index, budget)
            if route is None:
                report["incomplete"] = True
                continue
            # Leave a planner call available after optional retrieval models.
            cache_key = (str(route.get("catalog_route") or route.get("route")), str(route.get("model")), query)
            if cache_key not in self.query_vectors:
                if budget.calls + 1 >= budget.max_calls:
                    report["incomplete"] = True
                    continue
                budget.reserve("calls")
                budget.consume_tokens(input_tokens=(len(query.encode()) + 2) // 3)
                try:
                    self.query_vectors[cache_key] = self.embed(query, route, budget)
                except (SystemExit, OSError, ValueError):
                    budget.check()
                    return dict(report, incomplete=True, failed=True)
            vector = self.query_vectors[cache_key]
            try:
                bucket_values = buckets(vector)
            except ValueError:
                report["incomplete"] = True
                continue
            if len(vector) != store.get("dims"):
                report["incomplete"] = True
                continue
            # Small stores are ranked exactly. Large stores use matching and
            # single-bit-neighbor buckets, then a bounded lexical union.
            page = self.catalog.select(vector_owner, kind="row", limit=MAX_CANDIDATES, budget=budget)
            incomplete = page["coverage"]["incomplete"]
            if not incomplete:
                keys = page["keys"]
            else:
                hits = collections.Counter()
                for band, value in enumerate(bucket_values):
                    exact = self.catalog.select(vector_owner, field="vector-bucket", values=[f"{band}:{value}"],
                                                limit=16, budget=budget)
                    hits.update({key: 2 for key in exact["keys"]})
                    neighbors = [f"{band}:{value ^ (1 << bit)}" for bit in range(8)]
                    found = self.catalog.select(vector_owner, field="vector-bucket", values=neighbors,
                                                limit=16, budget=budget)
                    hits.update(found["keys"])
                keys = [key for key, _count in hits.most_common(MAX_CANDIDATES - 16)]
                lexical = self.catalog.candidates(vector_owner, query, limit=16, budget=budget)
                keys = list(dict.fromkeys([*keys, *lexical["keys"]]))[:MAX_CANDIDATES]
            rows = []
            for key in keys:
                budget.check()
                # Dense JSON can be much larger than the packed document span.
                # Reserve space for HRAG/authority reads instead of exhausting
                # the shared byte budget before usable passages are assembled.
                reserve = min(524288, budget.max_source_bytes // 4)
                estimated = len(vector) * 28 + 16384
                if budget.max_source_bytes - budget.source_bytes < estimated + reserve:
                    incomplete = True
                    break
                row = self.catalog.read(vector_owner, key, budget=budget)["metadata"]
                if row.get("_vector_unavailable") or row.get("_bucket_schema") != BUCKET_SCHEMA:
                    incomplete = True
                    continue
                if not isinstance(row.get("vector"), list) or len(row["vector"]) != len(vector):
                    incomplete = True
                    continue
                rows.append(row)
            ranked = vector_query_rank_rows(rows, query, vector, checkpoint=budget.check)
            current = self.catalog.status(vector_owner, budget=budget)
            if not current["ready"] or current.get("generation") != state["generation"]:
                raise RecallStopped("vector-source-changed")
            return {"rows": ranked[:32], "store_id": store["id"], "method": store.get("method", ""),
                    "freshness": "selected-snapshot", "incomplete": incomplete,
                    "approximate": page["coverage"]["incomplete"], "candidate_count": len(rows)}
        return report
