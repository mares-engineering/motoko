"""Small, application-owned conversation metadata upgrades.

The caller holds the source mutation lock and persists through the canonical
history transaction. This module neither reads private stores nor rebuilds
derived indexes. Those jobs retain their bounded maintenance checkpoints.
"""

from __future__ import annotations

import copy

ENGINE_VERSION = 1
GENERAL_PROFILE = "general-v1"
UPGRADE_NOTICE = (
    "This conversation now uses the general conversation engine. Raw history, "
    "notes and selected sources were retained. Search backfills run in background; "
    "/recall status shows coverage. Use /recall off for legacy context behavior."
)


def upgrade_conversation(conv: dict) -> bool:
    """Upgrade a loaded snapshot atomically in memory; return whether it changed.

    Failure leaves the input untouched. Unknown future versions are never
    relabelled as understood. An explicit legacy choice survives every resume.
    """
    version = conv.get("conversation_engine_version", 0)
    if type(version) is not int or version < 0 or version > ENGINE_VERSION:
        raise ValueError("unsupported conversation engine version; use a compatible Motoko version")
    if version == ENGINE_VERSION:
        if conv.get("context_profile") not in {GENERAL_PROFILE, "legacy"}:
            raise ValueError("unsupported conversation profile")
        return False
    updated = copy.deepcopy(conv)
    profile = updated.get("context_profile", "default")
    if profile not in {"default", "personal-v1", GENERAL_PROFILE, "legacy"}:
        raise ValueError("unsupported conversation profile; migration left the source unchanged")
    for old, new in (
        ("personal_history_sources", "recall_history_sources"),
        ("personal_history_cursor", "recall_history_cursor"),
        ("personal_recall_mode", "recall_mode"),
        ("personal_recall_diagnostics", "recall_diagnostics"),
    ):
        if old in updated:
            if new in updated and updated[new] != updated[old]:
                raise ValueError("conflicting conversation settings; migration left the source unchanged")
            updated[new] = updated.pop(old)
    updated["context_profile"] = "legacy" if profile == "legacy" else GENERAL_PROFILE
    updated.setdefault("recall_mode", "auto")
    updated["conversation_engine_version"] = ENGINE_VERSION
    updated["conversation_upgrade_notice"] = UPGRADE_NOTICE
    conv.clear()
    conv.update(updated)
    return True


def take_upgrade_notice(conv: dict) -> str:
    """Acknowledge the notice in a snapshot; caller durably saves acknowledgement."""
    return str(conv.pop("conversation_upgrade_notice", ""))
