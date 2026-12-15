"""Bounded full-duplex descriptor relay for an authenticated application stream."""
import os
import select
import time


def bridge(left_read, left_write, right_read, right_write, *, seconds):
    buffers = {left_write:bytearray(), right_write:bytearray()}
    destinations = {left_read:right_write, right_read:left_write}
    descriptors = set(destinations) | set(buffers)
    modes = {fd:os.get_blocking(fd) for fd in descriptors}
    deadline = time.monotonic()+seconds
    try:
        for fd in descriptors:
            os.set_blocking(fd, False)
        while time.monotonic() < deadline:
            reads = [fd for fd, target in destinations.items() if len(buffers[target]) < 131072]
            writes = [fd for fd, data in buffers.items() if data]
            readable, writable, _ = select.select(reads, writes, [], min(.1, max(0, deadline-time.monotonic())))
            for fd in writable:
                try:
                    written = os.write(fd, buffers[fd])
                    del buffers[fd][:written]
                except BlockingIOError:
                    pass
            for fd in readable:
                try:
                    part = os.read(fd, 32768)
                except BlockingIOError:
                    continue
                if not part:
                    return
                buffers[destinations[fd]].extend(part)
        raise TimeoutError('application session deadline')
    finally:
        for fd, mode in modes.items():
            try: os.set_blocking(fd, mode)
            except OSError: pass
