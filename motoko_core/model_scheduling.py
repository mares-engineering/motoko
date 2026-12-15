"""Shared residency deferral signals, without service-control authority."""

from __future__ import annotations

import re

MODEL_RESIDENCY_RETRY_SECONDS = 15
MODEL_REQUEST_DEFERRED_PREFIXES = (
    "model request deferred:",
    "embedding request deferred:",
    "rerank request deferred:",
)


class RouteResidencyBusy(RuntimeError):
    """Useful GPU residency or an active request prevents this route starting."""

    def __init__(self, message, *, retry_after_seconds=None):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


def model_request_deferred_by_residency(exc: BaseException) -> bool:
    if isinstance(exc, RouteResidencyBusy) or isinstance(exc.__cause__, RouteResidencyBusy):
        return True
    # Older callers wrap the scheduling signal in a CLI SystemExit.
    return isinstance(exc, SystemExit) and any(
        str(exc).strip().startswith(prefix) for prefix in MODEL_REQUEST_DEFERRED_PREFIXES
    )


def model_residency_retry_seconds(exc: BaseException) -> int:
    signal = exc if isinstance(exc, RouteResidencyBusy) else exc.__cause__
    if isinstance(signal, RouteResidencyBusy) and type(signal.retry_after_seconds) is int:
        return min(900, max(1, signal.retry_after_seconds))
    match = re.search(r"\bwaiting\s+(\d+)s\b", str(exc))
    if match is not None:
        return min(900, max(1, int(match.group(1)) + 1))
    return MODEL_RESIDENCY_RETRY_SECONDS
