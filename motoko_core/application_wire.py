"""Bounded, lossless application frames. No state, engine or terminal imports."""
from __future__ import annotations

import json
import os
import select
import time

VERSION = 1
FRAME = 32 * 1024 * 1024


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate application field')
        result[key] = value
    return result


class Channel:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.buffer = bytearray()

    def receive(self, timeout=.1):
        deadline = time.monotonic()+timeout
        while True:
            newline = self.buffer.find(b'\n')
            if newline >= 0:
                raw = bytes(self.buffer[:newline])
                del self.buffer[:newline+1]
                value = json.loads(raw.decode('utf-8'), object_pairs_hook=_object,
                    parse_constant=lambda _: (_ for _ in ()).throw(ValueError('invalid number')))
                if not isinstance(value, dict) or type(value.get('version')) is not int or value['version'] != VERSION:
                    raise ValueError('unsupported application frame')
                return value
            if len(self.buffer) > FRAME:
                raise ValueError('application frame too large')
            ready, _, _ = select.select([self.reader], [], [], max(0, deadline-time.monotonic()))
            if not ready:
                return None
            part = os.read(self.reader, min(65536, FRAME+1-len(self.buffer)))
            if not part:
                raise EOFError('application session closed')
            self.buffer.extend(part)

    def send(self, value, *, timeout=5):
        raw = json.dumps({'version':VERSION, **value}, ensure_ascii=True,
                         allow_nan=False, separators=(',', ':')).encode('utf-8')+b'\n'
        if len(raw) > FRAME:
            raise ValueError('application frame too large')
        offset, deadline = 0, time.monotonic()+timeout
        was_blocking = os.get_blocking(self.writer)
        os.set_blocking(self.writer, False)
        try:
            while offset < len(raw):
                remaining = deadline-time.monotonic()
                if remaining <= 0 or not select.select([], [self.writer], [], max(0, remaining))[1]:
                    raise TimeoutError('application consumer unavailable')
                try:
                    offset += os.write(self.writer, raw[offset:offset+65536])
                except BlockingIOError:
                    continue
        finally:
            os.set_blocking(self.writer, was_blocking)


class DisplayPublisher:
    """Transmit changes without republishing old transcript rows on each token."""
    def __init__(self):
        self.previous = {}
        self.rows = []
        self.row_objects = []
        self.sequence = 0

    def update(self, state):
        rows = state['messages']
        changed = {}
        for key, value in state.items():
            if key != 'messages' and self.previous.get(key) != value:
                changed[key] = value
        reset = (self.previous.get('conversation') or {}).get('id') != state['conversation']['id']
        # Resetting a native view replaces its list even within a conversation.
        reset = reset or bool(self.rows and rows and self.row_objects[0] != id(rows[0]))
        updates = []
        for index, row in enumerate(rows):
            old = self.rows[index] if not reset and index < len(self.rows) else None
            if old == row:
                continue
            if (old and self.row_objects[index] == id(row)
                    and {k:v for k,v in old.items() if k!='content'} == {k:v for k,v in row.items() if k!='content'}
                    and row.get('content','').startswith(old.get('content',''))):
                updates.append({'index':index, 'append':row['content'][len(old.get('content','')):]})
            else:
                updates.append({'index':index, 'row':dict(row)})
        if not changed and not updates and len(rows) == len(self.rows) and not reset:
            return None
        self.sequence += 1
        self.previous = json.loads(json.dumps({k:v for k,v in state.items() if k!='messages'}))
        self.rows = [dict(row) for row in rows]
        self.row_objects = [id(row) for row in rows]
        return {'kind':'state', 'sequence':self.sequence, 'reset':reset,
                'fields':changed, 'message_count':len(rows), 'messages':updates}
