"""Request-local, byte-bounded reads of operator-owned configuration.

This is not a document access API. Callers supply only known configuration
paths, whose managed symlinks are allowed. Source watches retain publication
authority. Caching is confined to one preparation and invalidates on any source
metadata change; it cannot hide a permission/configuration edit from rechecks.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import os
import pathlib
import stat

from motoko_core.history_search import RecallStopped

_ACTIVE = contextvars.ContextVar("motoko_preparation_reads", default=None)
MAX_CONFIG_BYTES = 262144


@contextlib.contextmanager
def preparation_reads(budget):
    token = _ACTIVE.set((budget, {}))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def current_budget():
    active = _ACTIVE.get()
    return active[0] if active else None


def _signature(value):
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns)


def read_configuration_text(path, *, limit=MAX_CONFIG_BYTES, truncate=False):
    path = pathlib.Path(path)
    active = _ACTIVE.get()
    if active is None:
        return path.read_text(encoding="utf-8")
    budget, cache = active
    budget.check()
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise RecallStopped("configuration-source-not-regular")
    if before.st_size > limit and not truncate:
        raise RecallStopped("configuration-source-too-large")
    signature = _signature(before)
    key = (str(path.absolute()), limit, truncate)
    if key in cache and cache[key][0] == signature:
        return cache[key][1]
    allowance = min(before.st_size, limit)
    budget._consume("source_bytes", allowance)
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        if _signature(os.fstat(stream.fileno())) != signature:
            raise RecallStopped("configuration-source-changed")
        raw = stream.read(allowance)
        if (_signature(os.fstat(stream.fileno())) != signature
                or _signature(path.stat()) != signature or len(raw) != allowance):
            raise RecallStopped("configuration-source-changed")
    text = raw.decode("utf-8", errors="ignore" if truncate and before.st_size > allowance else "strict")
    # Source count is independently bounded even if every file is empty.
    if key not in cache and len(cache) >= 16:
        raise RecallStopped("configuration-source-count-exhausted")
    cache[key] = (signature, text)
    return text


def read_owned_metadata(path, budget, *, limit=32768):
    """Read one exact owned artifact; symlinks and oversized files are withheld."""
    from motoko_core.artifact_read_model import fingerprint, source_signature
    budget.check()
    path = pathlib.Path(path)
    signature = source_signature(path)
    if signature is None or signature[2] > limit:
        return None
    budget._consume("source_bytes", signature[2])
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        if fingerprint(os.fstat(stream.fileno())) != signature:
            raise RecallStopped("owned-metadata-changed")
        value = json.loads(stream.read(limit + 1))
        if fingerprint(os.fstat(stream.fileno())) != signature or source_signature(path) != signature:
            raise RecallStopped("owned-metadata-changed")
    return value if isinstance(value, dict) else None
