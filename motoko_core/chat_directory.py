"""Small navigation projection. Canonical archives retain membership and history."""
from __future__ import annotations

import collections
import contextlib
import json
import pathlib
import sqlite3

from .chat_projects import PAGE
from .conversations import conversation_has_chat_content
from .state import ensure_private_dir
from .text import conversation_recency_key

NAME = ".chat-directory.sqlite"
SCHEMA = 2
TERM_PAGE = 256
ROUTING_POSTINGS = 32


def begin(db, directory):
    """Acquire the canonical and navigation writers before taking any shared schema lock."""
    path = pathlib.Path(directory) / NAME
    db.execute("ATTACH DATABASE ? AS nav", (str(path),))
    path.chmod(0o600)
    db.execute("BEGIN IMMEDIATE")
    version = db.execute("PRAGMA nav.user_version").fetchone()[0]
    if version == 0:
        if db.execute("SELECT 1 FROM nav.sqlite_master LIMIT 1").fetchone():
            raise ValueError("unrecognized chat directory")
        db.execute("CREATE TABLE nav.chats(id TEXT PRIMARY KEY, title TEXT NOT NULL, updated TEXT NOT NULL, "
                   "project TEXT, visible INTEGER NOT NULL, restricted INTEGER NOT NULL)")
        db.execute("CREATE INDEX nav.by_project ON chats(project,visible,updated DESC,id)")
        db.execute("CREATE INDEX nav.by_realm ON chats(restricted,visible,updated DESC,id)")
        db.execute("CREATE TABLE nav.backfill(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        db.execute("CREATE TABLE nav.project_epochs(project TEXT PRIMARY KEY, generation INTEGER NOT NULL)")
        db.execute("CREATE TABLE nav.hints(project TEXT,term TEXT,id TEXT,PRIMARY KEY(project,term,id)) WITHOUT ROWID")
        db.execute("CREATE INDEX nav.hint_chats ON hints(id)")
        db.execute("PRAGMA nav.user_version=1")
    if version in (0, 1):
        # The old inventory and routing postings remain usable. A light pass fills
        # only the timestamp key from each canonical chat, and reconciles each lexicon.
        db.execute("ALTER TABLE nav.chats ADD COLUMN recency REAL")
        db.execute("CREATE INDEX nav.by_project_time ON chats(project,visible,recency DESC,id DESC)")
        db.execute("CREATE INDEX nav.by_realm_time ON chats(restricted,visible,recency DESC,id DESC)")
        db.execute("CREATE INDEX nav.missing_order ON chats(id) WHERE recency IS NULL")
        db.execute("CREATE TABLE nav.sibling_index(id TEXT PRIMARY KEY, generation INTEGER NOT NULL,"
                   " source_ready INTEGER NOT NULL, ready INTEGER NOT NULL, withheld INTEGER NOT NULL)")
        db.execute("CREATE INDEX nav.sibling_queue ON sibling_index(ready,id)")
        db.execute("INSERT OR REPLACE INTO nav.backfill VALUES('incarnation',lower(hex(randomblob(16))))")
        db.execute("PRAGMA nav.user_version=2")
    elif version != SCHEMA:
        raise ValueError("unsupported chat directory schema")
    db.execute("CREATE TABLE IF NOT EXISTS nav.archive_proofs(id TEXT PRIMARY KEY,proof TEXT NOT NULL)")


def save_policy(db, row):
    db.execute("CREATE TABLE IF NOT EXISTS sharing_scope(singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
               "generation INTEGER NOT NULL)")
    db.execute("INSERT OR REPLACE INTO sharing_scope VALUES(1,?)", (row.get("chat_project_generation", 0),))
    db.execute("CREATE TABLE IF NOT EXISTS chat_policy(singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
               "project TEXT, restricted INTEGER NOT NULL)")
    db.execute("INSERT OR REPLACE INTO chat_policy VALUES(1,?,?)", (row.get("chat_project_id"),
               int(bool(row.get("chat_project_id") or row.get("project_history_restricted")))))


def archive_policy(db):
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='chat_policy'").fetchone():
        return db.execute("SELECT project,restricted FROM chat_policy WHERE singleton=1").fetchone()
    # Restored archives from earlier versions acquire the small policy record on their next save.
    return db.execute("SELECT json_extract(snapshot,'$.chat_project_id'), "
                      "COALESCE(json_extract(snapshot,'$.project_history_restricted'),0) "
                      "FROM state WHERE singleton=1").fetchone()


def publish(db, row, count, *, proof=None):
    from .continuity import enqueue
    enqueue(db, "h:" + row["id"])
    importing = row.get("chatgpt_import", {})
    visible = ((importing.get("complete") is True or conversation_has_chat_content(row) or count > 0)
               and (not importing or importing.get("complete") is True))
    previous = db.execute("SELECT project FROM nav.chats WHERE id=?", (row["id"],)).fetchone()
    old = previous[0] if previous else None
    new = row.get("chat_project_id")
    if old != new:
        for project in (old, new):
            if project:
                db.execute("INSERT INTO nav.project_epochs VALUES(?,1) ON CONFLICT(project) DO UPDATE "
                           "SET generation=generation+1", (project,))
        db.execute("DELETE FROM nav.sibling_index WHERE id=?", (row["id"],))
        db.execute("DELETE FROM nav.hints WHERE id=?", (row["id"],))
        db.execute("DELETE FROM nav.backfill WHERE key=?", ("terms:"+row["id"],))
    if new and visible:
        db.execute("INSERT OR IGNORE INTO nav.sibling_index VALUES(?,-1,0,0,0)", (row["id"],))
    if new and db.execute("SELECT 1 FROM main.sqlite_master WHERE name='history_search_state'").fetchone():
        if db.execute("SELECT schema_version FROM main.history_search_state WHERE singleton=1").fetchone() == (2,):
            db.execute("UPDATE nav.sibling_index SET ready=0 WHERE id=? AND generation!="
                       "(SELECT generation FROM main.history_search_state WHERE singleton=1)", (row["id"],))
    entry = (row["id"], row.get("title") or "Untitled", row.get("updated") or row.get("created") or "",
             new, int(visible), int(bool(row.get("project_history_restricted") or new)), conversation_recency_key(row)[0])
    changed = db.execute("INSERT INTO nav.chats VALUES(?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                         "title=excluded.title,updated=excluded.updated,project=excluded.project,"
                         "visible=excluded.visible,restricted=excluded.restricted,recency=excluded.recency WHERE "
                         "(chats.title,chats.updated,chats.project,chats.visible,chats.restricted,chats.recency) IS NOT "
                         "(excluded.title,excluded.updated,excluded.project,excluded.visible,excluded.restricted,excluded.recency)", entry)
    if changed.rowcount:
        invalidate_listing(db)
    if proof is not None:
        db.execute("INSERT OR REPLACE INTO nav.archive_proofs VALUES(?,?)", (row["id"], proof))


def remove(db, cid):
    from .continuity import enqueue
    enqueue(db, "h:" + cid)
    db.execute("UPDATE nav.project_epochs SET generation=generation+1 WHERE project="
               "(SELECT project FROM nav.chats WHERE id=?)", (cid,))
    db.execute("DELETE FROM nav.sibling_index WHERE id=?", (cid,))
    db.execute("DELETE FROM nav.hints WHERE id=?", (cid,))
    db.execute("DELETE FROM nav.backfill WHERE key=?", ("terms:" + cid,))
    db.execute("DELETE FROM nav.archive_proofs WHERE id=?", (cid,))
    if db.execute("DELETE FROM nav.chats WHERE id=?", (cid,)).rowcount:
        invalidate_listing(db)


def invalidate_listing(db):
    db.execute("INSERT OR REPLACE INTO nav.backfill VALUES('listing',lower(hex(randomblob(16))))")


def listing_revision(directory):
    path = pathlib.Path(directory).absolute() / NAME
    if not path.exists():
        return None
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT value FROM backfill WHERE key='listing'").fetchone()
        return row[0] if row else None


@contextlib.contextmanager
def write(directory):
    ensure_private_dir(directory)
    with contextlib.closing(sqlite3.connect(":memory:", uri=True)) as db, db:
        begin(db, directory)
        yield db


def listing_order(db):
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == 1:
        return "julianday(updated) DESC,id DESC"
    if version != SCHEMA:
        raise ValueError("unsupported chat directory schema")
    if db.execute("SELECT 1 FROM chats WHERE recency IS NULL LIMIT 1").fetchone():
        return "COALESCE(recency,(julianday(updated)-2440587.5)*86400) DESC,id DESC"
    return "recency DESC,id DESC"


def listing(directory, *, project=None, offset=0, limit=PAGE, realm_only=False):
    if type(offset) is not int or offset < 0 or not 1 <= limit <= 256:
        raise ValueError("invalid conversation page")
    path = pathlib.Path(directory).absolute() / NAME
    if not path.exists():
        return []
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        predicate = "restricted=0" if realm_only else "project IS ?"
        args = [] if realm_only else [project]
        rows = db.execute("SELECT id,title,updated,project AS chat_project_id FROM chats "
                          "WHERE visible=1 AND " + predicate + " ORDER BY " + listing_order(db) + " LIMIT ? OFFSET ?",
                          (*args, limit, offset))
        return [dict(row) for row in rows]


def flat_page(directory, *, offset=0, limit=PAGE, approved=None):
    """Project-blind navigation for existing conversation-only clients."""
    if type(offset) is not int or offset < 0 or not 1 <= limit <= 256:
        raise ValueError("invalid conversation page")
    path = pathlib.Path(directory).absolute() / NAME
    if not path.exists() or approved == []:
        return []
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        where, values = "visible=1", []
        if approved is not None:
            if len(approved) > 100:
                raise ValueError("invalid approval list")
            where += " AND id IN (" + ",".join("?" for _ in approved) + ")"
            values = list(approved)
        rows = db.execute("SELECT id,title,updated FROM chats WHERE " + where
                          + " ORDER BY " + listing_order(db) + " LIMIT ? OFFSET ?", (*values, limit, offset))
        return [dict(row) for row in rows]


def find_chats(directory, text="", *, limit=PAGE):
    """Match only navigation metadata, including archived titles outside the current page."""
    path = pathlib.Path(directory).absolute() / NAME
    if not path.exists():
        return []
    needle = text[:512].casefold()
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        # SQLite's built-in lower() only handles ASCII.
        db.create_function("casefold", 1, str.casefold, deterministic=True)
        return [{"kind": "conversation", "value": cid, "label": title, "description": cid}
                for cid, title in db.execute(
                    "SELECT id,title FROM chats WHERE visible AND (instr(casefold(title),?) OR instr(lower(id),?)) "
                    "ORDER BY " + listing_order(db) + " LIMIT ?", (needle, needle, limit))]


def _restore_entry(directory, cid, expected):
    from .episodic_history import history_path, SCHEMA as HISTORY_SCHEMA, HistoryError
    from .state import exclusive_file_lock

    path = directory / (cid + ".json")
    archive = history_path(path)
    with exclusive_file_lock(directory / ".history-locks" / cid):
        if (directory / ".history-deleted" / cid).exists() or not (archive.exists() or path.exists()):
            with write(directory) as db:
                remove(db, cid)
            return
        if archive.exists():
            with contextlib.closing(sqlite3.connect(archive.absolute().as_uri() + "?mode=ro", uri=True)) as raw:
                if raw.execute("PRAGMA user_version").fetchone()[0] not in (1, HISTORY_SCHEMA):
                    raise HistoryError("unsupported history schema during directory recovery")
                header = raw.execute("SELECT request_hash,next_ordinal FROM state WHERE singleton=1").fetchone()
                if not header:
                    # A failed first commit can leave an initialized but empty archive.
                    # Mark it invisible so it does not block unrelated formation forever.
                    if expected != "uninitialized":
                        with write(directory) as db:
                            publish(db, {"id": cid}, 0, proof="uninitialized")
                    return
                proof, count = header
                if expected == proof:
                    return
                # Recover only navigation fields from the authoritative SQLite
                # snapshot. Do not materialize turns, long summaries, or import maps.
                row = dict(zip(("id", "title", "updated", "created", "chat_project_id", "project_history_restricted"),
                               raw.execute("SELECT json_extract(snapshot,'$.id'),json_extract(snapshot,'$.title'),"
                               "json_extract(snapshot,'$.updated'),json_extract(snapshot,'$.created'),"
                               "json_extract(snapshot,'$.chat_project_id'),json_extract(snapshot,'$.project_history_restricted') "
                               "FROM state WHERE singleton=1").fetchone()))
                if raw.execute("SELECT 1 FROM sqlite_master WHERE name='import_status'").fetchone():
                    done = raw.execute("SELECT complete FROM import_status WHERE singleton=1").fetchone()
                    row["chatgpt_import"] = {"complete": done == (1,)}
                if not count:
                    has_content = raw.execute("SELECT (length(trim(json_extract(snapshot,'$.summary')))>0 OR "
                        "COALESCE(json_array_length(snapshot,'$.pending_images'),0)>0 OR EXISTS (SELECT 1 "
                        "FROM json_each(snapshot,'$.queued_prompts') WHERE CASE type WHEN 'object' THEN "
                        "length(trim(json_extract(value,'$.content')))>0 WHEN 'text' THEN length(trim(value))>0 END)) "
                        "FROM state WHERE singleton=1").fetchone()[0]
                    if has_content:
                        row["summary"] = "present"
        else:
            info = path.stat()
            proof = f"json:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"
            if expected == proof:
                return
            row = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(row, dict) or row.get("history_schema") or row.get("history_revision"):
                raise HistoryError("missing canonical history during directory recovery")
            count = 0
        if row.get("id") != cid:
            raise HistoryError("source identity mismatch during directory recovery")
        with write(directory) as db:
            if row.get("chat_project_id"):
                # Restoring a different archive at the same path can change
                # sources even when its old local generation number is reused.
                db.execute("DELETE FROM nav.sibling_index WHERE id=?", (cid,))
                db.execute("UPDATE nav.project_epochs SET generation=generation+1 WHERE project=?",
                           (row["chat_project_id"],))
            publish(db, row, count, proof=proof)


def backfill(directory, *, limit=8, cancel_event=None):
    """Repair a bounded page of canonical entries, including SQLite-only and restored histories."""
    from .memory_sources import bounded_directory_paths

    directory = pathlib.Path(directory)
    with write(directory) as db:
        def load_cursor(_):
            row = db.execute("SELECT value FROM nav.backfill WHERE key='after'").fetchone()
            return {"after": row[0]} if row else {}

        def save_cursor(_, value):
            db.execute("INSERT OR REPLACE INTO nav.backfill VALUES('after',?)", (value["after"],))

        paths = bounded_directory_paths(directory, directory / NAME, limit=max(1, limit * 4),
            result_limit=limit, load_cursor=load_cursor, save_cursor=save_cursor,
            accept=lambda path: not path.name.startswith("."), suffixes=(".json", ".history.sqlite"))
        ids = {p.name.removesuffix(".history.sqlite").removesuffix(".json") for p in paths}
        # Tombstones can outlive every source filename after an interrupted
        # delete. Inspect a bounded page of existing entries in the other direction.
        last = db.execute("SELECT value FROM nav.backfill WHERE key='verify-after'").fetchone()
        known = [r[0] for r in db.execute("SELECT id FROM nav.chats WHERE id>? ORDER BY id LIMIT ?",
                                         (last[0] if last else "", limit))]
        db.execute("INSERT OR REPLACE INTO nav.backfill VALUES('verify-after',?)", (known[-1] if known else "",))
        ids.update(known)
        proofs = {cid: row[0] if (row := db.execute("SELECT proof FROM nav.archive_proofs WHERE id=?",
                                                   (cid,)).fetchone()) else None for cid in ids}
        swept = db.execute("SELECT value FROM nav.backfill WHERE key='after'").fetchone() == ("",)
    for cid, expected in proofs.items():
        if cancel_event is not None and cancel_event.is_set():
            return 0
        _restore_entry(directory, cid, expected)
    if swept:
        with write(directory) as db:
            db.execute("INSERT OR REPLACE INTO nav.backfill VALUES('swept','1')")
    return len(ids)


def missing_inventory(directory):
    """Check coverage for formation and destructive controls using filenames, never transcripts."""
    directory = pathlib.Path(directory)
    path = (directory / NAME).absolute()
    known = set()
    if path.exists():
        with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (1, SCHEMA):
                raise ValueError("unsupported chat directory schema")
            if version == SCHEMA and db.execute("SELECT 1 FROM chats WHERE recency IS NULL LIMIT 1").fetchone():
                return True
            known = {row[0] for row in db.execute("SELECT id FROM chats")}
    return any(p.name.removesuffix(suffix) not in known
               for suffix in (".json", ".history.sqlite") for p in directory.glob("*" + suffix)
               if not p.name.startswith(".") and not (directory / ".history-deleted" / p.name.removesuffix(suffix)).exists())


def browse(directory, cursor="", *, size=PAGE):
    """Page the combined root (projects before loose chats), or a project's children."""
    from .chat_projects import page_rows, read, registry, validate_id
    key, _, position = cursor.removeprefix("@").partition("/")
    offset = int(position or "0")
    if offset < 0 or not 1 <= size <= 100:
        raise ValueError("invalid project browser page")
    root = key in {"", "root"}
    if not root:
        read(directory, validate_id(key))
    rows = []
    project_count = 0
    if root:
        with registry(directory) as db:
            if db is not None:
                project_count = db.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
                rows.extend(dict(r, kind="project") for r in page_rows(db, directory, offset, size+1))
    if len(rows) <= size:
        rows.extend(dict(r, kind="conversation") for r in listing(directory, project=None if root else key,
                    offset=max(0, offset-project_count), limit=size+1-len(rows)))
    prefix = "@" + ("root" if root else key) + "/"
    return {"items": rows[:size], "next": prefix+str(offset+size) if len(rows)>size else None,
            "previous": prefix+str(max(0, offset-size)) if offset else None}


def project_epoch(directory, identifier):
    path = pathlib.Path(directory).absolute() / NAME
    if not path.exists():
        return None
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT (SELECT value FROM backfill WHERE key='incarnation'), "
                         "COALESCE((SELECT generation FROM project_epochs WHERE project=?),0)", (identifier,)).fetchone()
        return f"{row[0] or 'legacy'}:{row[1]}"


def routing_status(directory, project, current, budget):
    """Content-free progress for explicit inspection, with bounded work for large projects."""
    path = pathlib.Path(directory).absolute() / NAME
    result = {"status": "directory-unavailable", "inventory_complete": False}
    if not path.exists():
        return result
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db, budget.sql(db):
        if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA:
            return dict(result, status="needs-light-schema-upgrade")
        # Ordering by native recency makes the inspected page reproducible. Report
        # the bound precisely when more members exist than this request inspected.
        rows = db.execute("SELECT s.ready,s.withheld FROM chats c LEFT JOIN sibling_index s ON s.id=c.id "
            "WHERE c.project=? AND c.visible=1 AND c.id!=? ORDER BY c.recency DESC,c.id DESC LIMIT 1025",
            (project, current)).fetchall()
        complete = bool(db.execute("SELECT 1 FROM backfill WHERE key='swept'").fetchone())
        ready = sum(bool(checked) for checked, _ in rows[:1024])
        withheld = sum(count or 0 for _, count in rows[:1024])
        eligible = min(len(rows), 1024)
        return {"status": "indexed" if complete and len(rows) <= 1024 and ready == eligible and not withheld
                else "partial-index", "inventory_complete": complete, "siblings_inspected": eligible,
                "more_siblings": len(rows) > 1024, "indexed_siblings": ready,
                "pending_siblings": eligible - ready, "withheld_messages": withheld}


def routing_terms(query):
    from .history_search import _words, _STOPWORDS
    return tuple(term for term in _words(query[:2048], 32) if term not in _STOPWORDS)[:12]


def discover(directory, project, query, budget, limit, *, exclude=(), coverage=None):
    """Use bounded project-local postings. A distinctive term outranks common vocabulary."""
    terms = routing_terms(query)
    path = pathlib.Path(directory).absolute() / NAME
    if not path.exists():
        if coverage is not None:
            coverage.update(status="directory-unavailable", incomplete=True)
        return []
    excluded = set(exclude)
    timeout = min(0.1, budget.remaining_seconds())
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=timeout)) as db, budget.sql(db):
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (1, SCHEMA):
            raise ValueError("unsupported chat directory schema")
        scores = collections.Counter()
        recency = {}
        cutoff = False
        for term in terms:
            rows = db.execute(
                "SELECT h.id,c.updated FROM hints h JOIN chats c ON c.id=h.id "
                "WHERE h.project=? AND h.term=? AND c.visible=1 AND c.project=h.project LIMIT ?",
                (project, term, ROUTING_POSTINGS + 1)).fetchall()
            cutoff |= len(rows) > ROUTING_POSTINGS
            weight = 1 / max(1, len(rows))
            for cid, updated in rows[:ROUTING_POSTINGS]:
                if cid not in excluded:
                    scores[cid] += weight
                    recency[cid] = conversation_recency_key({"updated": updated, "id": cid})
        selected = sorted(scores, key=lambda cid: (scores[cid], recency[cid]), reverse=True)[:max(0, limit)]
        if coverage is not None:
            ready = version == SCHEMA
            sample = []
            if ready:
                ready = bool(db.execute("SELECT 1 FROM backfill WHERE key='swept'").fetchone())
            if ready:
                # The limit bounds work even for a project with thousands of members.
                sample = db.execute("SELECT c.id,s.ready,s.withheld FROM chats c LEFT JOIN sibling_index s "
                     "ON s.id=c.id WHERE c.project=? AND c.visible=1 LIMIT ?", (project, limit + len(excluded) + 1)).fetchall()
                ready = all(cid in excluded or (indexed and not withheld) for cid, indexed, withheld in sample)
                cutoff |= any(cid not in excluded and cid not in selected for cid, _, _ in sample)
            coverage.update(status="indexed" if ready else "partial-index", checked_members=len(sample),
                            candidates=len(scores), selected=len(selected),
                            capped=cutoff or len(scores) > len(selected), incomplete=not ready or cutoff or len(scores) > len(selected))
        return selected


def _passage_vocabulary(db, after, size):
    """Seek between terms even when one term has thousands of stale or repeated postings."""
    # Native passage search admits bounded recent postings, then checks each
    # source's current digest. Keep the scanned keys as a separate cursor so a
    # whole page of superseded content advances.
    rows = db.execute(
        "WITH RECURSIVE page(term) AS (SELECT min(term) FROM history_passage_terms WHERE term>? "
        "UNION ALL SELECT (SELECT min(t.term) FROM history_passage_terms t WHERE t.term>page.term) "
        "FROM page WHERE page.term IS NOT NULL LIMIT ?) "
        "SELECT term,EXISTS(SELECT 1 FROM (SELECT message_id,content_sha256 FROM history_passage_terms "
        "WHERE term=page.term ORDER BY ordinal DESC,part LIMIT ?) t JOIN history_passage_sources s "
        "USING(message_id,content_sha256) JOIN current_versions c USING(message_id,content_sha256) "
        "WHERE s.schema=1 AND s.ready=1) FROM page WHERE term IS NOT NULL",
        (after, size, ROUTING_POSTINGS)).fetchall()
    return {term for term, _ in rows}, {term for term, eligible in rows if eligible}


def maintain_siblings(directory, budget):
    """Reconcile a bounded sorted page with the existing lexical index. Retry across sweeps."""
    from .episodic_history import history_read_connection
    from .history_search import maintain_history_search
    from . import history_passage_maintenance as passages
    with write(directory) as db:
        last = db.execute("SELECT value FROM nav.backfill WHERE key='sibling'").fetchone()
        pending = ("SELECT s.id,c.project FROM nav.sibling_index s JOIN nav.chats c ON c.id=s.id "
                   "WHERE s.ready=0 AND c.visible AND c.project IS NOT NULL ")
        # Parsing and postings have durable checkpoints. Canonical SHA-256
        # verification uses a bounded process-local digest cache. Give one
        # active checksum every other tick until it finishes. Otherwise a wide
        # sweep can evict every partial digest before any finishes.
        hot = db.execute("SELECT key,value FROM nav.backfill WHERE key IN "
                         "('sibling-hash','sibling-hash-yield') LIMIT 1").fetchone()
        row = None
        if hot and hot[0] == "sibling-hash":
            db.execute("DELETE FROM nav.backfill WHERE key='sibling-hash'")
            row = db.execute(pending + "AND s.id=?", (hot[1],)).fetchone()
        elif hot:
            db.execute("UPDATE nav.backfill SET key='sibling-hash' WHERE key='sibling-hash-yield'")
        boosted = row is not None
        if not boosted:
            row = db.execute(pending + "AND s.id>? ORDER BY s.id LIMIT 1", (last[0] if last else "",)).fetchone()
        if not row:
            db.execute("DELETE FROM nav.backfill WHERE key='sibling'")
            return {"status": "sweep-complete", "pending": bool(db.execute(pending + "LIMIT 1").fetchone())}
        cid, project = row
        # Advance before opening the archive. A busy/unsupported archive must
        # not monopolize every tick. Its own vocabulary checkpoint stays intact.
        if not boosted:
            db.execute("INSERT OR REPLACE INTO nav.backfill VALUES('sibling',?)", (cid,))
        prior = db.execute("SELECT generation,source_ready,ready FROM nav.sibling_index WHERE id=?", (cid,)).fetchone()
    path = pathlib.Path(directory) / (cid + ".json")
    progress = maintain_history_search(path, page_size=16, budget=budget)
    passage_status = progress.get("passages", {})
    passage_work = {}
    if (progress.get("withheld") or passage_status.get("ready")) and not passage_status.get("complete"):
        passage_work = passages.maintain(path, budget, max_bytes=16384, max_records=16).get("passage", {})
    with history_read_connection(path, blocking=False) as archive:
        if archive is None:
            return {"status": "source-unavailable"}
        with budget.sql(archive):
            if archive_policy(archive)[0] != project:
                return {"status": "membership-changed"}
            generation, withheld = archive.execute(
                "SELECT generation,withheld_count FROM history_search_state WHERE singleton=1").fetchone()
            passage = passages.status(archive) if withheld else {"complete": True, "ready": 0}
            # Another writer may have changed the archive since the completed maintenance page.
            queued = archive.execute("SELECT 1 FROM history_search_queue LIMIT 1").fetchone()
            source_ready = bool(progress["complete"] and not queued and passage["complete"])
            with write(directory) as db, budget.sql(db):
                if db.execute("SELECT project FROM nav.chats WHERE id=?", (cid,)).fetchone() != (project,):
                    return {"status": "membership-changed"}
                if passage_work.get("reason") == "hash" and passage_work["bytes"]:
                    db.execute("INSERT INTO nav.backfill SELECT ?,? WHERE NOT EXISTS "
                               "(SELECT 1 FROM nav.backfill WHERE key IN ('sibling-hash','sibling-hash-yield'))",
                               ("sibling-hash-yield" if boosted else "sibling-hash", cid))
                cursor = db.execute("SELECT value FROM nav.backfill WHERE key=?", ("terms:" + cid,)).fetchone()
                same_source = prior and prior[:2] == (generation, source_ready)
                after = cursor[0] if cursor and same_source else ""
                source = {r[0] for r in archive.execute("SELECT term FROM history_search_lexicon WHERE term>? "
                                                        "ORDER BY term LIMIT ?", (after, TERM_PAGE + 1))}
                routed = {r[0] for r in db.execute("SELECT term FROM nav.hints WHERE id=? AND project=? AND term>? "
                                                   "ORDER BY term LIMIT ?", (cid, project, after, TERM_PAGE + 1))}
                passage_keys = set()
                if passage["ready"]:
                    passage_keys, eligible = _passage_vocabulary(archive, after, TERM_PAGE + 1)
                    source.update(eligible)
                union = sorted(source | routed | passage_keys)
                page = set(union[:TERM_PAGE])
                db.executemany("DELETE FROM nav.hints WHERE project=? AND term=? AND id=?",
                               [(project, term, cid) for term in page & (routed - source)])
                db.executemany("INSERT OR IGNORE INTO nav.hints VALUES(?,?,?)",
                               [(project, term, cid) for term in page & (source - routed)])
                next_term = union[TERM_PAGE - 1] if len(union) > TERM_PAGE else ""
                ready = source_ready and not next_term
                db.execute("INSERT OR REPLACE INTO nav.sibling_index VALUES(?,?,?,?,?)",
                           (cid, generation, int(source_ready), int(ready), max(0, withheld - passage["ready"])))
                db.execute("INSERT OR REPLACE INTO nav.backfill VALUES(?,?)", ("terms:" + cid, next_term))
    return {"terms": len(page), "archive_complete": source_ready, "routing_complete": ready}


def formation_allowed(directory, cid):
    """Project history stays excluded after detachment. Old unassigned archives retain their policy."""
    from .episodic_history import history_path, history_read_connection, load_history_snapshot
    path = pathlib.Path(directory) / (cid + ".json")
    if not history_path(path).exists():
        row = load_history_snapshot(path)
        return bool(row and not row.get("chat_project_id") and not row.get("project_history_restricted"))
    with history_read_connection(path, blocking=False) as archive:
        return (archive is not None and archive_policy(archive) == (None, 0)
                and not archive.execute("SELECT 1 FROM sqlite_master WHERE name='guarded_turns'").fetchone())
