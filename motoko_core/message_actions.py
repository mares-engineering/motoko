"""Bounded canonical visible-text actions; never model context or tool records."""
from __future__ import annotations

import hashlib
import re

from .episodic_history import HistoryError

MAX_MESSAGE_BYTES = 65536


def resolve_answer(path, message_id, digest):
    from .episodic_history import history_read_connection
    with history_read_connection(path, blocking=False) as db:
        if db is None:
            raise HistoryError("answer source unavailable")
        row = db.execute("SELECT ordinal,role FROM messages WHERE message_id=?", (message_id,)).fetchone()
        if row is None:
            raise HistoryError("answer source unavailable")
        return visible_message(db, {"conversation": path.stem, "message_id": message_id,
            "digest": digest, "ordinal": row[0], "role": row[1]}, path.stem, purpose="speak")


def endpoint(db, reference, conversation):
    """Validate identity inside the caller's canonical read transaction."""
    if (not isinstance(reference, dict) or reference.get("conversation") != conversation
            or not isinstance(reference.get("message_id"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", str(reference.get("digest", "")))
            or type(reference.get("ordinal")) is not int):
        raise HistoryError("invalid selected message")
    row = db.execute("SELECT m.ordinal,c.content_sha256,m.role FROM messages m "
        "JOIN current_versions c USING(message_id) WHERE m.message_id=?",
        (reference["message_id"],)).fetchone()
    if row != (reference["ordinal"], reference["digest"], reference.get("role")):
        raise HistoryError("selected message changed or is no longer available; select it again")
    if row[2] not in {"user", "assistant"}:
        raise HistoryError("only visible conversation messages can be selected")
    return row


def first_segment(db, ordinal):
    from .history_browser import CHARS, segment
    row = db.execute("SELECT coalesce(json_extract(v.record,'$._history_content_chunks'),0),"
        "coalesce(json_extract(v.record,'$._history_chunk_owner'),m.message_id) "
        "FROM messages m JOIN current_versions c USING(message_id) JOIN versions v "
        "ON v.message_id=c.message_id AND v.content_sha256=c.content_sha256 WHERE m.ordinal=?",
        (ordinal,)).fetchone()
    if row is None:
        raise HistoryError("message unavailable")
    chunk = -1
    if row[0]:
        found = db.execute("SELECT min(chunk) FROM content_chunks WHERE message_id=?", (row[1],)).fetchone()
        if found is None or found[0] is None:
            raise HistoryError("message text unavailable")
        chunk = found[0]
    return segment(db, (ordinal, chunk, -CHARS), 1)


def visible_message(db, reference, conversation, *, purpose):
    """Return a whole visible message, or refuse; never return a truncated body."""
    from .history_browser import _plain, segment
    endpoint(db, reference, conversation)
    if purpose not in {"copy", "quote", "speak"}:
        raise HistoryError("message action unavailable")
    parts, size = [], 0
    row = first_segment(db, reference["ordinal"])
    while row is not None and row["message_id"] == reference["message_id"]:
        size += len(row["content"].encode("utf-8"))
        if size > MAX_MESSAGE_BYTES:
            raise HistoryError("message exceeds the 64 KiB action limit; browse its full text instead")
        parts.append(row["content"])
        row = segment(db, row["cursor"], 1)
    text = "".join(parts)
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != reference["digest"]:
        raise HistoryError("message text failed canonical validation")
    status = db.execute("SELECT json_extract(record,'$.completion_status') FROM versions "
        "WHERE message_id=? AND content_sha256=?", (reference["message_id"], reference["digest"])).fetchone()[0]
    complete = (reference["role"] == "assistant" and (status is None or status == "completed")
                and not text.rstrip().endswith("[stopped]"))
    if purpose == "speak" and not complete:
        raise HistoryError("only a completed assistant message can be spoken")
    return {key: reference[key] for key in ("conversation", "message_id", "digest", "ordinal", "role")} | {
        "text": _plain(text), "complete": complete}
