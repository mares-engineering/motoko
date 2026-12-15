"""Bounded metadata watches for explicit files already used in a prompt.

Capture before source assembly and verify afterward under the caller's source
mutation lock, then retain the same watch through publication. This complements
canonical content receipts and normal source validation; it never establishes
authority or snapshots an entire document corpus. No content or directory
listing is read. Filesystem calls are bounded in number, not in kernel latency.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import stat


MAX_PATHS = 128
MAX_PATH_BYTES = 4096
MAX_PATH_DEPTH = 64
MAX_METADATA_NODES = 1024


class SourceWatchChanged(RuntimeError):
    """Content-free failure; the caller must withhold the prepared answer."""

    def __init__(self, reason="source-watch-changed"):
        self.reason = reason
        super().__init__(reason)


def _signature(value):
    identity = (value.st_dev, value.st_ino, value.st_mode,
                value.st_uid, value.st_gid)
    if stat.S_ISDIR(value.st_mode):
        # Sibling saves alter directory timestamps and size. They do not change
        # the identity or access permissions of this particular source path.
        return identity
    return identity + (value.st_size, value.st_mtime_ns, value.st_ctime_ns,
                       value.st_nlink)


def _metadata(path, *, target, allow_missing):
    try:
        try:
            before = os.lstat(path)
        except FileNotFoundError:
            if allow_missing:
                return None
            raise
        followed = os.stat(path)
        link = os.readlink(path) if stat.S_ISLNK(before.st_mode) else None
        after = os.lstat(path)
        if _signature(before) != _signature(after):
            raise SourceWatchChanged()
        if not stat.S_ISLNK(before.st_mode) and _signature(before) != _signature(followed):
            raise SourceWatchChanged()
        if target:
            if not stat.S_ISREG(followed.st_mode):
                raise SourceWatchChanged("source-watch-not-regular")
            access = os.R_OK
        else:
            if not stat.S_ISDIR(followed.st_mode):
                raise SourceWatchChanged("source-watch-parent-not-directory")
            access = os.X_OK
        if not os.access(path, access, effective_ids=os.access in os.supports_effective_ids):
            raise SourceWatchChanged("source-watch-inaccessible")
        return (_signature(before), _signature(followed), link)
    except OSError:
        # This also rejects dangling links and loops, even with allow_missing.
        raise SourceWatchChanged("source-watch-unavailable") from None


@dataclasses.dataclass(frozen=True)
class SourceWatch:
    """Fixed metadata receipts; verify performs no new source discovery."""

    _entries: tuple = dataclasses.field(repr=False)
    path_count: int

    @property
    def metadata_count(self):
        return len(self._entries)

    def verify(self):
        for path, target, expected in self._entries:
            actual = _metadata(path, target=target, allow_missing=expected is None)
            if actual != expected:
                raise SourceWatchChanged()


def capture_source_watch(paths, *, allow_missing=False):
    """Watch <=128 explicit absolute regular-file paths and their parent chains.

    Optional missing paths can be recorded with allow_missing=True; appearance
    invalidates the watch. Existing inaccessible files and broken links fail
    closed. Lexical paths are preserved so parent symlink swaps are observable.
    Parents are deduplicated, with hard depth and metadata-node limits. No path
    globbing or directory scan is performed. Symlink targets are read as path
    metadata and their chains are watched too, within the same fixed node cap.
    """
    selected = set()
    nodes = {}
    pending = []

    def add_chain(path, *, target):
        if len(os.fsencode(path)) > MAX_PATH_BYTES or len(path.parts) > MAX_PATH_DEPTH:
            raise ValueError("source watch path size limit exceeded")
        chain = [(parent, False) for parent in reversed(path.parents)] + [(path, target)]
        for node, is_target in chain:
            if node in nodes:
                if nodes[node] != is_target:
                    raise SourceWatchChanged("source-watch-not-regular")
            else:
                nodes[node] = is_target
                pending.append(node)
            if len(nodes) > MAX_METADATA_NODES:
                raise ValueError("source watch metadata limit exceeded")

    for count, raw in enumerate(paths, 1):
        if count > MAX_PATHS:
            raise ValueError("source watch path limit exceeded")
        path = pathlib.Path(raw)
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError("source watch requires absolute paths without parent traversal")
        selected.add(path)
        add_chain(path, target=True)
    entries = []
    for path in pending:
        target = nodes[path]
        value = _metadata(path, target=target, allow_missing=allow_missing)
        entries.append((path, target, value))
        if value is not None and value[2] is not None:
            linked = pathlib.Path(value[2])
            add_chain(linked if linked.is_absolute() else path.parent / linked, target=target)
    return SourceWatch(tuple(entries), len(selected))
