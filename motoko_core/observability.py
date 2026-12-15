"""Content-free status and observability helpers for Motoko."""

from __future__ import annotations

import re
import json


def strata_context_budget_summary(body: str) -> str:
    """Extract bounded numerical Strata diagnostics, never echoed prompt text."""
    if len(body) > 1200:
        return ""
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        return ""
    error = value.get("error") if isinstance(value, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    if not isinstance(message, str):
        return ""
    match = re.match(
        r"request exceeds the context window: prompt \(([1-9][0-9]{0,8}) tokens\)"
        r"(?: \+ max tokens \(([1-9][0-9]{0,8})\) exceeds the context| leaves no room to answer in the context)"
        r" \(([1-9][0-9]{0,8})\);", message)
    if not match:
        return ""
    prompt, output, context = int(match[1]), int(match[2] or 0), int(match[3])
    if prompt + output + 8 <= context and (output or prompt + 8 < context):
        return ""
    return f"model context budget exceeded (prompt {prompt}; max output {output}; context {context}; reserve 8)."


def concise_error(text: str) -> str:
    """Keep endpoint bodies and service diagnostics out of ordinary chat."""
    text = str(text)
    first = text.splitlines()[0] if text.splitlines() else "Operation failed."
    status = re.search(r"HTTP\s+(\d{3})", first)
    if status:
        prefix = first[:status.start()].removesuffix("model endpoint returned ").strip()
        prefix = prefix + " " if prefix else ""
        body_start = text.find("{", status.end())
        budget = strata_context_budget_summary(text[body_start:].splitlines()[0]) if status[1] == "400" and body_start >= 0 else ""
        if budget:
            first = prefix + budget
        elif "exceed_context_size" in text or "exceeds the available context size" in text:
            prompt = re.search(r'(?:"n_prompt_tokens"\s*:\s*|request \()(\d+)', text)
            context = re.search(r'(?:"n_ctx"\s*:\s*|context size \()(\d+)', text)
            counts = f" ({prompt[1]} tokens; limit {context[1]})" if prompt and context else ""
            first = f"{prefix}input exceeds the model context{counts}."
        elif "image input is not supported" in text.lower():
            first = (f"{prefix}selected model endpoint does not support image input. "
                     "Select an image-capable /model or configure its vision projector.")
        elif "unsupported message fields" in text.lower():
            first = f"{prefix}model endpoint rejected unsupported message fields; check Motoko's request format."
        elif "unsupported request fields" in text.lower():
            first = f"{prefix}model endpoint rejected unsupported request options; check the route request policy."
        else:
            first = f"{prefix}model endpoint returned HTTP {status[1]}."
    elif "declared model file" in first:
        first = "Model file is missing or unavailable; check /models."
    first = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", first)
    first = " ".join("".join(char for char in first if char.isprintable()).split())
    summary = first[:237] + "..." if len(first) > 240 else first
    reference = re.search(r"\[error log: errors/[\w-]+\.json\]", text)
    if reference and reference[0] not in summary:
        summary = summary.split(" [error log:")[0] + " " + reference[0]
    return summary


def error_log_detail(text: str) -> str:
    # HTTP error bodies can echo private prompts. Retain status/token counts
    # and helper diagnostics, but never persist the arbitrary response body.
    lines = str(text).splitlines()
    if lines and re.search(r"HTTP\s+\d{3}", lines[0]):
        hint = str(text).partition("\nmotoko-model status:")[2]
        status = re.search(r"HTTP\s+(\d{3})", lines[0])[1]
        return (concise_error(text) + f"\nHTTP status: {status}"
                + ("\nmotoko-model status:" + hint[:16000] if hint else ""))
    return str(text)[:16000]


def background_note_is_error(note: str) -> bool:
    return bool(re.search(r"\b(?:failed|error|errors)\b|\(.*; fail\)", str(note).lower()))


OBSERVABILITY_SCHEMA = "observability-v1"

PRIVATE_FIELD_HINTS = (
    "prompt",
    "response",
    "content",
    "summary",
    "excerpt",
    "memory",
    "filename",
    "path",
    "source",
)


def scrub_observability_row(row: dict) -> dict:
    safe = {"schema": OBSERVABILITY_SCHEMA}
    for key, value in row.items():
        lowered = str(key).lower()
        if any(hint in lowered for hint in PRIVATE_FIELD_HINTS):
            safe[key] = "<redacted>"
        else:
            safe[key] = value
    return safe


def format_observability_report(rows: list[dict]) -> str:
    lines = [f"observability: {OBSERVABILITY_SCHEMA}"]
    if not rows:
        lines.append("events: none")
        return "\n".join(lines)
    for row in rows:
        safe = scrub_observability_row(row)
        fields = [
            f"{key}={value}"
            for key, value in safe.items()
            if key != "schema"
        ]
        lines.append("- " + " ".join(fields))
    return "\n".join(lines)
