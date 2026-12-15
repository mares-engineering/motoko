"""Request-local clock and event times; never manufacture dates for old turns."""

from __future__ import annotations

import datetime as dt


def message_timestamp(message):
    value = message.get("created") or message.get("timestamp")
    if not isinstance(value, str) or len(value) > 64:
        return "unknown"
    try:
        stamp = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return "unknown"
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        return "unknown (timestamp has no timezone)"
    return stamp.isoformat()


def clock_context(at=None):
    stamp = at if at is not None else dt.datetime.now(dt.timezone.utc).astimezone()
    return (
        "Current date and time from the host clock, sampled for this request:\n"
        f"Host local: {stamp.isoformat(timespec='seconds')} ({stamp.tzname()}); "
        f"UTC: {stamp.astimezone(dt.timezone.utc).isoformat(timespec='seconds')}.\n"
        "Use this snapshot for the present; anchor historical time references to their source "
        "timestamps. Host time does not establish the user's local time."
    )


def message_time_context(messages):
    latest = {"user": [], "assistant": []}
    for message in reversed(messages):
        role = message.get("role")
        if role in latest and len(latest[role]) < (2 if role == "user" else 1):
            latest[role].append(message_timestamp(message))
        if len(latest["user"]) == 2 and latest["assistant"]:
            break
    lines = [
        "Recorded message times in the active conversation (event times, not import or save times):",
        "The latest user message includes the current question when it has already been appended.",
    ]
    for label, role, index in (("Latest user message", "user", 0),
                               ("Previous user message", "user", 1),
                               ("Latest assistant message", "assistant", 0)):
        values = latest[role]
        lines.append(label + ": " + (values[index] if len(values) > index else "not present in the active window"))
    lines.append("Unknown times must stay unknown. Older windows may contain earlier messages; "
                 "use raw history for their dates. Resolve relative dates in an older message against "
                 "that message's time, not the current clock. A message's time records when it was "
                 "sent, not necessarily when the events it describes happened. "
                 "Imported assistant messages were written by ChatGPT.")
    return "\n".join(lines)


ACTIVE_TIMELINE_HEADER = (
    "Times of the following active chat messages, in order (1-based, excluding this system message):"
)


def message_time_entry(message, position):
    # No free-form source labels or transcript text enters this metadata block.
    role = message.get("role")
    role = role if role in {"user", "assistant", "tool", "system", "developer"} else "unknown role"
    return f"Turn {position} ({role}): {message_timestamp(message)}"


def active_message_timeline(messages):
    if not messages:
        return ""
    return ACTIVE_TIMELINE_HEADER + "\n" + "\n".join(
        message_time_entry(message, index) for index, message in enumerate(messages, 1))
