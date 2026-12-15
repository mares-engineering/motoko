"""Task budgets from the assigned route, with independent resource ceilings.

Tokens are allowances, not padding targets. Unknown routes retain conservative
defaults. Policy growth stops at 1M context until larger CPU/latency budgets have
been evaluated; the underlying chat route may still advertise a larger window.
"""
from __future__ import annotations

POLICY_VERSION = "context-budgets-v2"
MAX_POLICY_CONTEXT = 1048576
RECALL_ROUNDS = 12
RECALL_CALLS = RECALL_ROUNDS + 1
RECALL_OPERATIONS_PER_ROUND = 3
RECALL_QUERIES = RECALL_ROUNDS * RECALL_OPERATIONS_PER_ROUND
HISTORY_SEARCH_LIMIT = 5
HISTORY_NEIGHBOR_RADIUS = 1
MAX_EVIDENCE_RECORDS = 8
# Each query can return five history matches with a turn on either side.
# Bootstrap consumes a query too; its provider batch is smaller than this.
MAX_RECALL_RESULTS = RECALL_QUERIES * max(
    HISTORY_SEARCH_LIMIT * (2 * HISTORY_NEIGHBOR_RADIUS + 1), MAX_EVIDENCE_RECORDS)
MAX_WORKING_NOTES = 32
MAX_WORKING_NOTE_SOURCES = 4
MAX_WORKING_DRAFTS = 8
MAX_WORKING_DEPENDENCIES = 16
# Final checks include retrieved spans, every reviewed note's references and
# the shared dependency list attached to each rendered draft. These capacities
# are independent of token capacity and must agree with the producers below.
MAX_HISTORY_RECEIPTS = (MAX_RECALL_RESULTS + MAX_WORKING_NOTES * MAX_WORKING_NOTE_SOURCES
                        + MAX_WORKING_DRAFTS * MAX_WORKING_DEPENDENCIES)
MAX_SOURCE_SPAN_CHARS = 65536


def effective_context(context_tokens: int) -> int:
    return min(MAX_POLICY_CONTEXT, max(0, int(context_tokens)))


def recall_limits(context_tokens: int) -> dict:
    context = effective_context(context_tokens)
    prompt = context * 3 // 4
    evidence = max(2200, prompt // 4)
    seed = max(1600, prompt // 8)
    if prompt:
        evidence = min(evidence, prompt // 3)
        seed = min(seed, prompt // 6)
    output = max(768, context // 128)
    return {
        "evidence_tokens": evidence,
        "seed_tokens": seed,
        "question_tokens": max(600, context // 64),
        "notes_tokens": max(600, evidence // 8),
        # Give slow local planners more wall time as their usable evidence grows.
        "max_seconds": 60 * min(60, 15 + max(0, evidence - 2200) // 1000),
        "max_calls": RECALL_CALLS,
        "max_queries": RECALL_QUERIES,
        "max_vm_steps": 12_000_000,
        "max_results": MAX_RECALL_RESULTS,
        "max_input_tokens": RECALL_CALLS * max(16000, evidence + seed + 12000),
        "max_output_tokens": RECALL_CALLS * output,
        "model_output_tokens": output,
        "max_result_tokens": max(48000, 12 * evidence),
        "max_source_bytes": (96 if evidence > 8000 else 24) * 1024 * 1024,
        "max_span_chars": min(MAX_SOURCE_SPAN_CHARS, max(8192, evidence)),
        "max_model_input_tokens": max(0, prompt - output - 512) if prompt else None,
    }


def working_state_limits(context_tokens: int) -> dict:
    context = effective_context(context_tokens) or 4096
    output = max(512, context // 32)
    inputs = max(256, min(context // 4, context * 3 // 4 - output - 512))
    return {
        "max_input_tokens": inputs,
        "max_output_tokens": output,
        "max_recent_messages": min(MAX_WORKING_DEPENDENCIES, max(1, inputs // 1536)),
        "max_source_chars": min(MAX_SOURCE_SPAN_CHARS, max(512, inputs)),
        "max_drafts": min(MAX_WORKING_DRAFTS, max(2, context // 32768)),
        "max_draft_chars": min(2400, max(800, context // 128)),
        # The wall clock includes cold model activation and generation. Give
        # the largest requests time to use their allowance on a local worker.
        "max_seconds": min(720, 90 + inputs // 128 + max(0, output - 2048) // 32),
    }


def source_verification_limits() -> dict:
    """CPU-only revalidation of an already selected, bounded evidence set.

    No model calls or new retrieval actions. Allow the same SQL/byte capacity
    as large-context recall, with a short independent publication deadline.
    """
    limits = recall_limits(MAX_POLICY_CONTEXT)
    return {"max_calls": 0, "max_queries": 0, "max_seconds": 10,
            "max_vm_steps": limits["max_vm_steps"], "max_source_bytes": limits["max_source_bytes"]}


def synthesis_limits(context_tokens: int) -> dict:
    """Per-route limits for summaries, dossiers and their reduction workers."""
    context = effective_context(context_tokens)
    if not context:
        return {"input_tokens": 0, "output_tokens": 1024, "source_chars": 14000,
                "excerpt_chars": 2400, "max_seconds": 90}
    # Small synthesis workers still need room for a useful summary and any
    # reasoning. Do not shrink their generation to a few hundred tokens merely
    # because the large-model fraction is small.
    output = max(1024, context // 32)
    inputs = max(256, context * 3 // 4 - output - 512)
    return {"input_tokens": inputs, "output_tokens": output,
            "source_chars": inputs * 3, "excerpt_chars": min(65536, max(2400, inputs // 4)),
            "max_seconds": min(480, 90 + context // 1024)}


def history_token_budget(context_tokens: int, *, system_tokens: int, personal: bool) -> int:
    context = effective_context(context_tokens) or 4096
    evidence = recall_limits(context)["evidence_tokens"] if personal else 0
    return max(0, context * 3 // 4 - evidence - system_tokens - 1024)
