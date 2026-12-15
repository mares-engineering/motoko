"""Checkpointable, bounded JSON projection for derived-artifact upgrades.

Selected array elements are emitted and removed from their parent immediately.
For example files/*/chunks/* followed by files/* yields chunk rows, small file
metadata rows, and finally a small root header, without decoding a lifetime index
into one Python object. It accepts JSON only, preserves Unicode, and validates
the complete syntax, including duplicate keys and trailing commas.
"""

from __future__ import annotations

import json
import math

MAX_TOKEN_CHARS = 262144
MAX_STATE_BYTES = 1048576
MAX_DEPTH = 48
MAX_OBJECT_KEYS = 4096


class ProjectionError(ValueError):
    pass


def _constant(value):
    raise ProjectionError("non-finite JSON constant")


_DECODER = json.JSONDecoder(parse_constant=_constant)


class JSONProjection:
    def __init__(self, patterns, checkpoint=None, *, string_paths=(), string_sink=None):
        self.patterns = [tuple(pattern) for pattern in patterns]
        self.string_paths = [tuple(pattern) for pattern in string_paths]
        self.string_sink = string_sink
        self.state = checkpoint or {"schema": 1, "stack": [], "buffer": "", "done": False}
        if self.state.get("schema") != 1:
            raise ProjectionError("unsupported JSON projection checkpoint")
        self._check_size()

    def _check_size(self):
        if len(json.dumps(self.state, ensure_ascii=False).encode()) > MAX_STATE_BYTES:
            raise ProjectionError("JSON projection state exceeds the bounded record size")

    def checkpoint(self):
        self._check_size()
        return json.loads(json.dumps(self.state, ensure_ascii=False))

    def _matches(self, path):
        return self._matches_patterns(path, self.patterns)

    @staticmethod
    def _matches_patterns(path, patterns):
        return any(len(path) == len(pattern) and all(
            wanted == value or wanted == "*" and type(value) is int
            for wanted, value in zip(pattern, path)) for pattern in patterns)

    def _path(self):
        if not self.state["stack"]:
            return []
        parent = self.state["stack"][-1]
        return [*parent["path"], parent["key"] if parent["kind"] == "object" else parent["index"]]

    def _complete(self, path, value, output):
        emit = not path or self._matches(path)
        if emit:
            output.append({"path": path, "value": value})
        if not self.state["stack"]:
            self.state["done"] = True
            return
        parent = self.state["stack"][-1]
        if parent["kind"] == "object":
            if not emit:
                parent["value"][parent["key"]] = value
            parent["key"] = None
        else:
            if not emit:
                parent["value"].append(value)
            parent["index"] += 1
        parent["expect"] = "comma_or_end"

    def _token(self, text, offset, final):
        first = text[offset]
        if first in "{}[]:,":
            return first, None, offset + 1
        # Numbers and literal names may end at a chunk boundary. Never accept a
        # partial number (e.g. the first half of 123 or 1e10) before a delimiter.
        if first != '"':
            end = offset
            while end < len(text) and text[end] not in " \t\r\n,]}:{[":
                end += 1
            if end - offset > MAX_TOKEN_CHARS:
                raise ProjectionError("JSON token exceeds the bounded token size")
            if end == len(text) and not final:
                return None
            candidate = text[offset:end]
            try:
                value, used = _DECODER.raw_decode(candidate)
            except (ValueError, OverflowError):
                raise ProjectionError("invalid JSON primitive") from None
            if used != len(candidate) or isinstance(value, float) and not math.isfinite(value):
                raise ProjectionError("invalid JSON primitive")
            return "value", value, end
        try:
            value, end = _DECODER.raw_decode(text, offset)
        except ValueError:
            if final:
                raise ProjectionError("invalid or incomplete JSON string") from None
            if len(text) - offset > MAX_TOKEN_CHARS:
                raise ProjectionError("JSON token exceeds the bounded token size")
            return None
        if end - offset > MAX_TOKEN_CHARS:
            raise ProjectionError("JSON token exceeds the bounded token size")
        # Reject lone surrogates rather than emitting text Python cannot safely
        # round-trip as UTF-8 into the new artifact.
        try:
            value.encode("utf-8")
        except UnicodeError:
            raise ProjectionError("invalid Unicode in JSON string") from None
        return "string", value, end

    def feed(self, text="", *, final=False, max_records=128, check=None):
        if not isinstance(text, str) or not 1 <= max_records <= 1024:
            raise ValueError("invalid projection input or record budget")
        self.state["buffer"] += text
        if len(self.state["buffer"]) > MAX_STATE_BYTES:
            raise ProjectionError("JSON input page exceeds the buffer budget")
        source, position, output, tokens = self.state["buffer"], 0, [], 0
        while position < len(source) and len(output) < max_records:
            if check is not None and tokens % 128 == 0:
                check()
            streaming = self.state.get("streaming_string")
            if streaming is not None:
                if self.string_sink is None or not self._matches_patterns(streaming, self.string_paths):
                    raise ProjectionError("streamed string checkpoint needs its original sink")
                from motoko_core.history_large_records import _decode_string
                from motoko_core.episodic_history import HistoryError
                try:
                    decoded, used, closed = _decode_string(source[position:], eof=final)
                    decoded.encode("utf-8")
                except (HistoryError, UnicodeError) as exc:
                    raise ProjectionError("invalid streamed JSON string") from exc
                if used == 0:
                    break
                self.string_sink(streaming, decoded, False, closed)
                position += used
                tokens += 1
                if closed:
                    self.state.pop("streaming_string")
                    # The sink owns the complete value; the enclosing record
                    # retains a typed placeholder, never a truncated string.
                    self._complete(streaming, {"_projected_string": True}, output)
                continue
            char = source[position]
            if char in " \t\r\n":
                position += 1
                continue
            if self.state["done"]:
                raise ProjectionError("data after the root JSON value")
            frame = self.state["stack"][-1] if self.state["stack"] else None
            path = self._path()
            if (char == '"' and frame is not None and frame["expect"] in {"value", "value_or_end"}
                    and self._matches_patterns(path, self.string_paths)):
                if self.string_sink is None:
                    raise ProjectionError("streamed JSON string requires a sink")
                self.state["streaming_string"] = path
                self.string_sink(path, "", True, False)
                position += 1
                tokens += 1
                continue
            token = self._token(source, position, final)
            if token is None:
                break
            kind, value, position = token
            tokens += 1
            stack = self.state["stack"]
            frame = stack[-1] if stack else None
            expected = frame["expect"] if frame else "value"
            if frame and frame["kind"] == "object" and expected in {"key", "key_or_end"}:
                if kind == "}" and expected == "key_or_end":
                    stack.pop()
                    self._complete(frame["path"], frame["value"], output)
                    continue
                if kind != "string" or value in frame["keys"]:
                    raise ProjectionError("invalid or duplicate JSON object key")
                if len(frame["keys"]) >= MAX_OBJECT_KEYS:
                    raise ProjectionError("JSON object exceeds key budget")
                frame["keys"].append(value)
                frame["key"], frame["expect"] = value, "colon"
                continue
            if expected == "colon":
                if kind != ":":
                    raise ProjectionError("missing JSON object colon")
                frame["expect"] = "value"
                continue
            if expected == "comma_or_end":
                end = "}" if frame["kind"] == "object" else "]"
                if kind == end:
                    stack.pop()
                    self._complete(frame["path"], frame["value"], output)
                    continue
                if kind != ",":
                    raise ProjectionError("missing JSON comma")
                frame["expect"] = "key" if frame["kind"] == "object" else "value"
                continue
            if frame and frame["kind"] == "array" and kind == "]" and expected == "value_or_end":
                stack.pop()
                self._complete(frame["path"], frame["value"], output)
                continue
            path = self._path()
            if kind in {"{", "["}:
                if len(stack) >= MAX_DEPTH:
                    raise ProjectionError("JSON nesting exceeds depth budget")
                object_value = kind == "{"
                stack.append({"kind": "object" if object_value else "array", "path": path,
                    "value": {} if object_value else [], "expect": "key_or_end" if object_value else "value_or_end",
                    "key": None, "keys": [], "index": 0})
            elif kind in {"string", "value"}:
                self._complete(path, value, output)
            else:
                raise ProjectionError("expected a JSON value")
        self.state["buffer"] = source[position:]
        self._check_size()
        if final and len(output) < max_records and (not self.state["done"] or self.state["buffer"].strip()):
            raise ProjectionError("incomplete JSON artifact")
        return output
