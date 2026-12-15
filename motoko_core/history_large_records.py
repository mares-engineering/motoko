"""Resumable decoding of legacy messages with very large content strings.

Decoded UTF-8 chunks are durable SQLite rows. Hashing visits bounded chunks;
process restart repeats only the current message's hash pass, never its source
parsing or completed messages. No giant JSON object is materialized in migration.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager

_HASHERS = {}
_CHUNK = 65536
_ESCAPES = {'"': '"', '\\': '\\', '/': '/', 'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t'}


@contextmanager
def rollback_hashes(source_prefix):
    """Invalidate cursors over chunk layouts rolled back by a failed tick."""
    try:
        yield
    except BaseException:
        for key in tuple(_HASHERS):
            if key[0].startswith(str(source_prefix) + "["):
                _HASHERS.pop(key, None)
        raise


def _decode_string(text, *, eof):
    """Decode a bounded string fragment after its opening quote."""
    from motoko_core.episodic_history import HistoryError
    output = []
    position = 0
    while position < len(text) and position < _CHUNK:
        char = text[position]
        if char == '"':
            return ''.join(output), position + 1, True
        if ord(char) < 0x20:
            raise HistoryError("control character in legacy JSON string")
        if char != '\\':
            output.append(char)
            position += 1
            continue
        if position + 1 >= len(text):
            break
        escape = text[position + 1]
        if escape in _ESCAPES:
            output.append(_ESCAPES[escape])
            position += 2
            continue
        if escape != 'u':
            raise HistoryError("invalid legacy JSON escape")
        if position + 6 > len(text):
            break
        try:
            digits = text[position + 2:position + 6]
            if any(char not in "0123456789abcdefABCDEF" for char in digits):
                raise ValueError("invalid hex digit")
            code = int(digits, 16)
        except ValueError as exc:
            raise HistoryError("invalid legacy Unicode escape") from exc
        width = 6
        if 0xD800 <= code <= 0xDBFF:
            if position + 12 > len(text):
                break
            if text[position + 6:position + 8] != '\\u':
                raise HistoryError("unpaired legacy Unicode surrogate")
            try:
                digits = text[position + 8:position + 12]
                if any(char not in "0123456789abcdefABCDEF" for char in digits):
                    raise ValueError("invalid hex digit")
                low = int(digits, 16)
            except ValueError as exc:
                raise HistoryError("invalid legacy Unicode surrogate") from exc
            if not 0xDC00 <= low <= 0xDFFF:
                raise HistoryError("unpaired legacy Unicode surrogate")
            code = 0x10000 + ((code - 0xD800) << 10) + low - 0xDC00
            width = 12
        elif 0xDC00 <= code <= 0xDFFF:
            raise HistoryError("unpaired legacy Unicode surrogate")
        output.append(chr(code))
        position += width
    if eof and position < len(text) and len(text) < _CHUNK:
        raise HistoryError("truncated legacy JSON escape")
    return ''.join(output), position, False


def parse_large_message(db, state, text, *, eof, decoder):
    from motoko_core.episodic_history import HistoryError
    large = state.setdefault("large", {"phase": "start", "keys": [], "row": {}, "chunk": 0,
        "message_id": "legacy-" + hashlib.sha256(f"{state['conversation_id']}\0{state['ordinal']}".encode()).hexdigest(),
        "content_chars": 0})
    while text and large["phase"] != "hash":
        phase = large["phase"]
        if phase != "content":
            text = text.lstrip()
            if not text:
                break
        if phase in ("start", "colon"):
            wanted = '{' if phase == "start" else ':'
            if text[0] != wanted:
                raise HistoryError("invalid large legacy message")
            text = text[1:]
            large["phase"] = "key" if phase == "start" else "value"
        elif phase in ("key", "next-key"):
            if text[0] == '}' and phase == "key":
                raise HistoryError("legacy message lacks role/content")
            try:
                key, end = decoder.raw_decode(text)
            except json.JSONDecodeError:
                if eof:
                    raise HistoryError("truncated large legacy message key")
                break
            if not isinstance(key, str) or key in large["keys"]:
                raise HistoryError("duplicate/invalid large legacy message member")
            if key.startswith("_history_"):
                raise HistoryError("reserved archive marker in legacy message")
            if state["phase"] != 0 and key in {"message_id", "ordinal", "window_id"}:
                raise HistoryError("legacy projection carries unknown archive identities")
            large["keys"].append(key)
            large["key"] = key
            large["phase"] = "colon"
            text = text[end:]
        elif phase == "value":
            if large["key"] == "content":
                if text[0] != '"':
                    raise HistoryError("legacy message content must be a string")
                large["phase"] = "content"
                text = text[1:]
            else:
                try:
                    value, end = decoder.raw_decode(text)
                except json.JSONDecodeError:
                    if eof:
                        raise HistoryError("truncated large legacy message metadata")
                    break
                if (not eof and not isinstance(value, (dict, list, str))
                        and not any(char in " \t\r\n,]}" for char in text[end:])):
                    break
                large["row"][large["key"]] = value
                large["phase"] = "member-end"
                text = text[end:]
        elif phase == "content":
            decoded, consumed, closed = _decode_string(text, eof=eof)
            if decoded:
                payload = decoded.encode("utf-8")
                # UTF-8 can expand one decoded fragment to four times its
                # character count. Store fixed byte chunks for bounded hashing.
                for offset in range(0, len(payload), _CHUNK):
                    db.execute("INSERT INTO content_chunks VALUES (?,?,?)",
                               (large["message_id"], large["chunk"], payload[offset:offset + _CHUNK]))
                    large["chunk"] += 1
                large["content_chars"] += len(decoded)
            text = text[consumed:]
            if closed:
                large["phase"] = "member-end"
            elif consumed == 0:
                if eof:
                    raise HistoryError("unterminated large legacy message content")
                break
        elif phase == "member-end":
            if text[0] == ',':
                large["phase"] = "next-key"
            elif text[0] == '}':
                if "content" not in large["keys"] or not isinstance(large["row"].get("role"), str):
                    raise HistoryError("legacy message lacks valid role/content")
                large["phase"] = "hash"
            else:
                raise HistoryError("invalid large legacy message separator")
            text = text[1:]
        else:
            raise HistoryError("invalid large message migration checkpoint")
    if eof and large["phase"] != "hash":
        raise HistoryError("truncated large legacy message")
    if len(json.dumps(large["row"], ensure_ascii=False).encode()) > 1024 * 1024:
        raise HistoryError("legacy message metadata exceeds parser bound")
    return text


def hash_large_message(db, state, *, budget, source_key):
    """Finish an imported large record with bounded standard-library SHA-256."""
    from motoko_core.episodic_history import _json
    large = state["large"]
    key = (source_key, large["message_id"])
    hasher, chunk, offset = _HASHERS.get(key, (hashlib.sha256(), 0, 0))
    used = 0
    while used < budget and chunk < large["chunk"]:
        payload = db.execute("SELECT payload FROM content_chunks WHERE message_id=? AND chunk=?",
                             (large["message_id"], chunk)).fetchone()[0]
        count = min(len(payload) - offset, budget - used)
        hasher.update(payload[offset:offset + count])
        used += count
        offset += count
        if offset == len(payload):
            chunk += 1
            offset = 0
    if chunk < large["chunk"]:
        _HASHERS[key] = (hasher, chunk, offset)
        return used, False
    digest = hasher.hexdigest()
    _HASHERS.pop(key, None)
    if state["phase"] == 0:
        from motoko_core.episodic_history import HistoryError
        row = dict(large["row"])
        expected_id = "msg-" + hashlib.sha256(
            f"{state['conversation_id']}\0{state['ordinal']}\0{row['role']}\0{digest}".encode()).hexdigest()[:24]
        if (row.get("schema") != "conversation-history-v1" or row.get("conversation_id") != state["conversation_id"]
                or type(row.get("ordinal")) is not int or row["ordinal"] != state["ordinal"]
                or row.get("content_sha256") != digest or row.get("message_id") != expected_id
                or not isinstance(row.get("window_id"), str) or not row["window_id"]):
            raise HistoryError("experimental message identity/hash/ordinal mismatch")
        row.update(_history_content_chunks=True, _history_chunk_owner=large["message_id"],
                   content_chars=large["content_chars"])
    else:
        row = dict(large["row"], schema="conversation-history-v1", conversation_id=state["conversation_id"],
                   message_id=large["message_id"], ordinal=state["ordinal"], window_id=state["window"],
                   content_sha256=digest, migration_origin="legacy-active-projection", _history_content_chunks=True,
                   content_chars=large["content_chars"])
    db.execute("INSERT INTO messages VALUES (?,?,?,?)", (row["message_id"], row["ordinal"], row["window_id"], row["role"]))
    db.execute("INSERT INTO versions VALUES (?,?,?)", (row["message_id"], digest, _json(row)))
    db.execute("INSERT INTO current_versions VALUES (?,?)", (row["message_id"], digest))
    db.execute("INSERT INTO window_totals VALUES (?,1,?,?) ON CONFLICT(window_id) DO UPDATE "
               "SET count=count+1,last_ordinal=excluded.last_ordinal", (row["window_id"], row["ordinal"], row["ordinal"]))
    if state["phase"] == 2:
        db.execute("INSERT INTO active_messages VALUES (?,?)", (state["active_count"], _json(row)))
        state["active_count"] += 1
        state["mode"] = "message-end"
    else:
        state["jsonl_terminator"] = True
    state["ordinal"] += 1
    state.pop("large")
    return used, True
