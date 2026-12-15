"""Bounded raw-turn dossier snapshots, independent of active-window compaction.

No derived summary is relabelled as raw evidence. Old dossiers must be rebuilt
by the existing resumable source-maintenance lane. Raw generation also guards
against appended corrections outside the selected excerpts.
"""
from __future__ import annotations

import json

from motoko_core.history_search import HistorySearch, RecallBudget, RecallStopped, maintain_history_search

SCHEMA = "raw-dossier-sources-v1"


def search_for(path):
    return HistorySearch({path.stem: path}, authorized=lambda: {path.stem})


def snapshot(path, query, *, max_chars, budget):
    # Explicit build work may advance one bounded page; prompt-time verify never writes.
    maintain_history_search(path, page_size=64, budget=budget)
    search = search_for(path)
    token = dict(search.scope_token(budget)).get(path.stem)
    if not token or not token.startswith("search-v2:"):
        raise RecallStopped("dossier-source-index-pending")
    hits = search.search(query[:512], current_id=path.stem, budget=budget, limit=4, radius=1)
    records, refs, seen, used = [], [], set(), 0
    for hit in hits:
        for row in hit["rows"]:
            if row["message_id"] in seen:
                continue
            seen.add(row["message_id"])
            # Reserve JSON escaping and metadata within the caller's allowance.
            remaining = max_chars - used
            if remaining < 400:
                break
            text = row["content"][:max(0, (remaining - 400) // 6)]
            if not text:
                continue
            record = json.dumps({"message_id": row["message_id"], "speaker": row["role"],
                "reported_at": row["timestamp"], "quotation": text}, ensure_ascii=False)
            records.append(record)
            used += len(record) + 1
            refs.append({k: row[k] for k in ("conversation_id", "message_id", "content_sha256", "start")}
                        | {"end": row["start"] + len(text)})
    search.verify_sources(refs, budget)
    if dict(search.scope_token(budget)).get(path.stem) != token:
        raise RecallStopped("dossier-source-changed")
    if not refs and not query:
        return "", None
    if not refs:
        raise RecallStopped("dossier-source-evidence-unavailable")
    return "\n".join(records), {"schema": SCHEMA, "generation": token, "spans": refs}


def verify(path, expected, budget=None):
    budget = budget or RecallBudget()
    if (not isinstance(expected, dict) or expected.get("schema") != SCHEMA
            or not isinstance(expected.get("spans"), list) or not expected["spans"]
            or len(expected["spans"]) > 12
            or any(not isinstance(r, dict) or r.get("conversation_id") != path.stem for r in expected["spans"])):
        raise RecallStopped("dossier-source-manifest-invalid")
    search = search_for(path)
    token = dict(search.scope_token(budget)).get(path.stem)
    if not token or not token.startswith("search-v2:") or token != expected.get("generation"):
        raise RecallStopped("dossier-source-changed")
    search.verify_sources(expected["spans"], budget)
    if dict(search.scope_token(budget)).get(path.stem) != token:
        raise RecallStopped("dossier-source-changed")
