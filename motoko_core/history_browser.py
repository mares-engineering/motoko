"""Text-only, bounded browsing of current canonical turns, including old windows.

This is a display reader, not model context or a search index. Cursors are
ordinal/chunk/offset positions; no whole-conversation offsets or scans.
"""
from __future__ import annotations

import uuid

from motoko_core.episodic_history import HistoryError, history_read_connection
from motoko_core.terminal import strip_ansi

CHARS = 4096
MAX_SEGMENTS = 32
MAX_ORDINAL = 9223372036854775807


class NativeHistoryView:
    """Adapt native storage errors to the frontend's storage-free interface."""
    def __init__(self, browser):
        self.browser = browser

    @property
    def entries(self):
        return self.browser.entries

    @property
    def selected(self):
        return self.browser.selected

    @property
    def position(self):
        return self.browser.position

    def select(self, direction, callback):
        callback(self.browser.select(direction))

    def resolve(self, selection, purpose, callback):
        from motoko_core.state import FileLockBusy
        from motoko_core.history_view import HistoryViewBusy
        try:
            result = self.browser.resolve(selection, purpose)
        except FileLockBusy:
            raise HistoryViewBusy('History is busy; retry this message action.') from None
        callback(result)

    def prepare_fork(self, callback):
        callback(self.browser.prepare_fork())

    def confirm_fork(self, confirmation, app):
        reference, revision = self.browser.confirm_fork(confirmation)
        app.fork_current_conversation(None, through=reference, expected_revision=revision)

    def view(self, *args, **kwargs):
        import sqlite3
        from motoko_core.state import FileLockBusy
        from motoko_core.history_view import HistoryViewBusy, HistoryViewUnavailable
        try:
            return self.browser.view(*args, **kwargs)
        except FileLockBusy:
            raise HistoryViewBusy() from None
        except (HistoryError, sqlite3.Error, OSError):
            raise HistoryViewUnavailable() from None


def _plain(text):
    return "".join(c for c in strip_ansi(str(text)).replace("\t", "    ")
                   if c.isprintable() or c == "\n")


def segment(db, cursor=None, direction=-1):
    """One adjacent UTF-8 segment; offsets are bytes, even inside JSON strings."""
    ordinal, chunk, offset = cursor if cursor is not None else (MAX_ORDINAL, -1, 0)
    same = cursor is not None
    while True:
        if same:
            where, order, bound = "m.ordinal=?", "ASC", ordinal
        else:
            where = "m.ordinal<?" if direction < 0 else "m.ordinal>?"
            order, bound = ("DESC" if direction < 0 else "ASC"), ordinal
        row = db.execute(
            "SELECT m.ordinal,m.message_id,c.content_sha256,m.role,"
            "substr(coalesce(json_extract(v.record,'$.timestamp'),json_extract(v.record,'$.created'),''),1,80),"
            "coalesce(json_extract(v.record,'$._history_content_chunks'),0),"
            "coalesce(json_extract(v.record,'$._history_chunk_owner'),m.message_id) "
            "FROM messages m JOIN current_versions c USING(message_id) JOIN versions v "
            "ON v.message_id=c.message_id AND v.content_sha256=c.content_sha256 "
            f"WHERE {where} ORDER BY m.ordinal {order} LIMIT 1", (bound,)).fetchone()
        if row is None:
            return None
        ordinal, mid, digest, role, timestamp, external, owner = row
        if external:
            if not same:
                chunk_row = db.execute("SELECT chunk FROM content_chunks WHERE message_id=? "
                    f"ORDER BY chunk {order} LIMIT 1", (owner,)).fetchone()
                if chunk_row is None:
                    raise HistoryError("history text chunks unavailable")
                chunk = chunk_row[0]
            expression = "payload"
            table, condition, parameters = "content_chunks", "message_id=? AND chunk=?", (owner, chunk)
        else:
            chunk = -1
            expression = "CAST(json_extract(record,'$.content') AS BLOB)"
            table, condition, parameters = "versions", "message_id=? AND content_sha256=?", (mid, digest)
        length_row = db.execute(f"SELECT length({expression}) FROM {table} WHERE {condition}", parameters).fetchone()
        if length_row is None:
            raise HistoryError("history text unavailable")
        length = length_row[0] or 0
        start = offset + direction * CHARS if same else ((max(0, length - 1) // CHARS) * CHARS if direction < 0 else 0)
        if same and (start < 0 or start >= max(1, length)):
            if external:
                next_chunk = db.execute("SELECT chunk FROM content_chunks WHERE message_id=? AND chunk"
                    + ("<? ORDER BY chunk DESC" if direction < 0 else ">? ORDER BY chunk ASC")
                    + " LIMIT 1", (owner, chunk)).fetchone()
                if next_chunk is not None:
                    chunk = next_chunk[0]
                    # Re-enter this same turn and select the edge of its chunk.
                    offset = -CHARS
                    if direction < 0:
                        n = db.execute("SELECT length(payload) FROM content_chunks "
                                       "WHERE message_id=? AND chunk=?", (owner, chunk)).fetchone()[0]
                        offset = (max(0, n - 1) // CHARS + 1) * CHARS
                    continue
            same = False
            continue
        text = db.execute(f"SELECT substr({expression},?,?) FROM {table} WHERE {condition}",
                          (start + 1, CHARS + 3, *parameters)).fetchone()[0] or b""
        # Migration can split UTF-8 inside a codepoint. A segment owns
        # characters whose leading byte lies in its interval; read at most
        # three continuation bytes beyond it, including across chunks.
        end = min(CHARS, length - start)
        if external and len(text) < end + 3:
            following = db.execute("SELECT substr(payload,1,3) FROM content_chunks "
                "WHERE message_id=? AND chunk>? ORDER BY chunk LIMIT 1", (owner, chunk)).fetchone()
            if following:
                text += following[0]
        stop = end
        while stop < len(text) and 128 <= text[stop] < 192:
            stop += 1
        begin = 0
        while begin < stop and 128 <= text[begin] < 192:
            begin += 1
        try:
            text = text[begin:stop].decode("utf-8")
        except UnicodeError:
            raise HistoryError("invalid history text encoding") from None
        text = text or ""
        return {"cursor": (ordinal, chunk, start), "message_id": mid, "digest": digest,
                "role": role, "timestamp": timestamp, "content": text,
                "continued": start > 0 or chunk > 0}


class HistoryBrowser:
    """Keep at most 32 small segments; evicted pages are reread when revisited."""
    def __init__(self, path):
        self.path = path
        self.entries = []
        self.position = None
        self.width = None
        self.at_start = self.at_end = False
        self.selected = None

    def select(self, direction):
        """Select an adjacent canonical visible message, with server-owned identity."""
        from .message_actions import endpoint, first_segment
        if type(direction) is not int or direction not in {-1, 1}:
            raise HistoryError("invalid selection direction")
        with history_read_connection(self.path, blocking=False) as db:
            if db is None:
                raise HistoryError("saved history unavailable or still migrating")
            progress = db.execute("SELECT u.next_ordinal,s.next_ordinal FROM version_upgrade u "
                                 "JOIN state s ON s.singleton=u.singleton WHERE u.singleton=1").fetchone()
            if progress is None or progress[0] < progress[1]:
                raise HistoryError("history migration is still in progress")
            if self.selected is None:
                if direction > 0:
                    return None
                ordinal = MAX_ORDINAL
            else:
                endpoint(db, self.selected, self.path.stem)
                ordinal = self.selected["ordinal"]
            row = db.execute("SELECT m.ordinal,m.message_id,c.content_sha256,m.role FROM messages m "
                "JOIN current_versions c USING(message_id) WHERE m.role IN ('user','assistant') AND m.ordinal"
                + ("<? ORDER BY m.ordinal DESC" if direction < 0 else ">? ORDER BY m.ordinal ASC")
                + " LIMIT 1", (ordinal,)).fetchone()
            if row is None:
                if direction > 0:
                    self.selected = None
                return self.selected
            ordinal, mid, digest, role = row
            self.selected = {"conversation": self.path.stem, "message_id": mid, "digest": digest,
                             "ordinal": ordinal, "role": role, "token": uuid.uuid4().hex}
            self.entries = [first_segment(db, ordinal)]
            self.position = 0
            self.width = None
            self.at_start = self.at_end = False
            return dict(self.selected)

    def resolve(self, selection, purpose):
        from .message_actions import visible_message
        if not self.selected or selection != self.selected["token"]:
            raise HistoryError("selection expired; select the message again")
        with history_read_connection(self.path, blocking=False) as db:
            if db is None:
                raise HistoryError("message source unavailable")
            return visible_message(db, self.selected, self.path.stem, purpose=purpose)

    def prepare_fork(self):
        from .message_actions import endpoint
        if not self.selected:
            raise HistoryError("select a message before forking")
        with history_read_connection(self.path, blocking=False) as db:
            if db is None:
                raise HistoryError("conversation source unavailable")
            endpoint(db, self.selected, self.path.stem)
            revision = db.execute("SELECT revision FROM state WHERE singleton=1").fetchone()[0]
        token = uuid.uuid4().hex
        self.fork_confirmation = (token, revision, dict(self.selected))
        return {"confirmation": token, "preview":
            f"Fork through message {self.selected['ordinal'] + 1}? Later turns are excluded. "
            "Thread summaries, notes, drafts and attachments reset; approved account memory and documents remain current. Project forks can recall eligible later parent turns. "
            "The original conversation stays unchanged. Enter confirms; Esc cancels."}

    def confirm_fork(self, confirmation):
        value, self.fork_confirmation = getattr(self, "fork_confirmation", None), None
        if value is None or confirmation != value[0] or self.selected != value[2]:
            raise HistoryError("fork confirmation expired; select the message again")
        from .message_actions import endpoint
        with history_read_connection(self.path, blocking=False) as db:
            if db is None:
                raise HistoryError("conversation source unavailable")
            endpoint(db, value[2], self.path.stem)
            if db.execute("SELECT revision FROM state WHERE singleton=1").fetchone()[0] != value[1]:
                raise HistoryError("conversation changed after the fork preview; select it again")
        return value[2], value[1]

    def _lines(self, render, width):
        rows = []
        for entry in self.entries:
            rows.extend(self._lines_for(entry, render, width))
        return rows

    def view(self, width, height, render, *, delta=0):
        height = max(1, height)
        with history_read_connection(self.path, blocking=False) as db:
            if db is None:
                raise HistoryError("saved history unavailable or still migrating")
            progress = db.execute("SELECT u.next_ordinal,s.next_ordinal FROM version_upgrade u "
                                  "JOIN state s ON s.singleton=u.singleton WHERE u.singleton=1").fetchone()
            if progress is None or progress[0] < progress[1]:
                raise HistoryError("history migration is still in progress")
            # Avoid displaying cached text after a source correction/deletion.
            for entry in self.entries:
                current = db.execute("SELECT content_sha256 FROM current_versions WHERE message_id=?",
                                     (entry["message_id"],)).fetchone()
                if current != (entry["digest"],):
                    raise HistoryError("history changed; close and reopen the browser")
            if not self.entries:
                latest = segment(db)
                if latest is None:
                    return ["No saved messages yet."]
                self.entries.append(latest)
                self.at_end = True
            rows = self._lines(render, width)
            if self.position is None:
                self.position = max(0, len(rows) - height)
            elif self.width != width:
                self.position = min(self.position, max(0, len(rows) - height))
            self.width = width
            self.position += delta
            # Bound each UI operation even on unusually tall terminals.
            for _ in range(MAX_SEGMENTS):
                older = self.position < 0 or (len(rows) < height and not self.at_start)
                newer = self.position + height > len(rows) and not self.at_end
                if older and not self.at_start:
                    entry = segment(db, self.entries[0]["cursor"], -1)
                    if entry is None:
                        self.at_start = True
                        continue
                    self.entries.insert(0, entry)
                    added = len(self._lines_for(entry, render, width))
                    self.position += added
                    if len(self.entries) > MAX_SEGMENTS:
                        self.entries.pop()
                        self.at_end = False
                    rows = self._lines(render, width)
                elif newer:
                    entry = segment(db, self.entries[-1]["cursor"], 1)
                    if entry is None:
                        self.at_end = True
                        continue
                    self.entries.append(entry)
                    if len(self.entries) > MAX_SEGMENTS:
                        removed = self.entries.pop(0)
                        self.position -= len(self._lines_for(removed, render, width))
                        self.at_start = False
                    rows = self._lines(render, width)
                else:
                    break
            self.position = min(max(0, self.position), max(0, len(rows) - height))
            return rows[self.position:self.position + height]

    def _lines_for(self, entry, render, width):
        from .history_view import segment_lines
        return segment_lines(entry, render, width, selected=self.selected)
