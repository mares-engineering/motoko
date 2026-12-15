"""Source report formatting for Motoko."""

from __future__ import annotations

import json

from motoko_core.text import relative_time

CONTEXT_PLAN_BUDGET_CHARS = 180000
MEMORY_DEFAULT_IMPORTANCE = 3


def format_source_span_detail(span: dict) -> str:
    detail = f"{span.get('kind', '')}:{span.get('label', '')}".strip(":")
    if span.get("evidence_id"):
        detail += f"#{str(span.get('evidence_id'))[-8:]}"
    if span.get("tags"):
        detail += ":tags=" + ":".join(str(tag) for tag in span.get("tags", [])[:4])
    if span.get("selected_sub_start") is not None and span.get("selected_sub_end") is not None:
        detail += (
            f"@{span.get('selected_sub_start')}-"
            f"{span.get('selected_sub_end')}"
        )
    return detail


def format_sources(sources: list[dict]) -> str:
    if not sources:
        return "No recorded sources for the last answer."
    lines = []
    for idx, source in enumerate(sources, 1):
        kind = source.get("kind", "source")
        if kind == "identity":
            lines.append(
                f"{idx:3d}  identity  {source.get('name', 'Motoko')}  "
                f"realm {source.get('realm', 'personal')}"
            )
            lines.append("     why: assistant identity and account realm")
        elif kind == "memory":
            reasons = []
            if source.get("pinned"):
                reasons.append("pinned")
            if source.get("matched_terms", 0):
                reasons.append(f"matched {source.get('matched_terms')} prompt term(s)")
            reasons.append(f"importance {source.get('importance', MEMORY_DEFAULT_IMPORTANCE)}")
            detail = source.get("source", "unknown")
            if source.get("conversation_id"):
                detail += f"; conversation {source.get('conversation_id')}"
            detail += (
                f"; score {source.get('score', 0)}"
            )
            lines.append(f"{idx:3d}  memory {source.get('id', '')}  {detail}")
            lines.append(f"     why: {', '.join(reasons)}")
        elif kind == "skill":
            matched = ", ".join(source.get("matched_terms", [])[:8]) or "-"
            lines.append(
                f"{idx:3d}  skill  {source.get('name', '')}  "
                f"score {source.get('score', 0)}  {source.get('description', '')}"
            )
            lines.append(f"     why: relevant learned procedure; matched {matched}")
            if source.get("handler"):
                effects = ", ".join(source.get("allowed_effects", [])[:6]) or "-"
                lines.append(
                    f"     handler: {source.get('handler', '')}  "
                    f"kind: {source.get('skill_kind', '')}  effects: {effects}"
                )
            if source.get("path"):
                lines.append(f"     path: {source.get('path', '')}")
        elif kind == "skill-support":
            matched = ", ".join(source.get("matched_terms", [])[:8]) or "-"
            lines.append(
                f"{idx:3d}  skill support  {source.get('name', '')}  "
                f"{source.get('support_file', '')}  score {source.get('score', 0)}"
            )
            lines.append(f"     why: relevant support file for a learned procedure; matched {matched}")
            if source.get("handler"):
                effects = ", ".join(source.get("allowed_effects", [])[:6]) or "-"
                lines.append(
                    f"     handler: {source.get('handler', '')}  "
                    f"kind: {source.get('skill_kind', '')}  effects: {effects}"
                )
            if source.get("path"):
                lines.append(f"     path: {source.get('path', '')}")
        elif kind == "retrieval-plan":
            lines.append(
                f"{idx:3d}  retrieval plan  {source.get('schema', '')}  "
                f"{source.get('status', 'unknown')}"
            )
            lines.append("     why: pre-retrieval skill/handler planning")
            if source.get("activated_skills"):
                lines.append("     skills: " + ", ".join(source.get("activated_skills", [])[:8]))
            if source.get("handlers"):
                lines.append("     handlers: " + ", ".join(source.get("handlers", [])[:8]))
            temporal = source.get("temporal") or {}
            if temporal:
                mentions = ", ".join(temporal.get("path_mentions", [])[:4]) or "-"
                lines.append(
                    f"     temporal: {temporal.get('mode', '')} "
                    f"count={temporal.get('requested_count', 0)} source={mentions}"
                )
            structural = source.get("structural") or {}
            if structural:
                bits = []
                if structural.get("tags"):
                    bits.append("tags=" + ",".join(structural.get("tags", [])[:6]))
                if structural.get("todo_states"):
                    bits.append("todo=" + ",".join(structural.get("todo_states", [])[:6]))
                if structural.get("priorities"):
                    bits.append("priority=" + ",".join(structural.get("priorities", [])[:6]))
                if structural.get("path_mentions"):
                    bits.append("source=" + ",".join(structural.get("path_mentions", [])[:4]))
                lines.append(
                    f"     structural: {structural.get('mode', '')}"
                    + (f" {' '.join(bits)}" if bits else "")
                )
            for warning in source.get("warnings", [])[:3]:
                lines.append(f"     warning: {warning}")
        elif kind == "retrieval-sufficiency":
            lines.append(
                f"{idx:3d}  retrieval sufficiency  {source.get('status', 'unknown')}  "
                f"{source.get('selected_kind', '')} {source.get('selected_id', '')}".rstrip()
            )
            lines.append(f"     why: {source.get('reason', '')}")
            if source.get("selected_reason"):
                lines.append(
                    f"     selected: {source.get('selected_reason', '')}; "
                    f"score {source.get('selected_score', 0)}"
                )
            lines.append(
                f"     initial: strong {source.get('strong_source_count', 0)}  "
                f"nominal {source.get('nominal_strong_source_count', source.get('strong_source_count', 0))}  "
                f"context {source.get('context_source_count', 0)}  "
                f"stale {source.get('stale_or_unavailable_source_count', 0)}  "
                f"candidates {source.get('candidate_count', 0)}"
            )
            if source.get("requested_path_mentions"):
                lines.append(
                    "     requested source: "
                    + ", ".join(str(item) for item in source.get("requested_path_mentions", [])[:4])
                    + f"  strong-source matches {source.get('strong_requested_path_source_count', 0)}"
                )
        elif kind == "personality":
            lines.append(
                f"{idx:3d}  personality  {source.get('status', 'unknown')}  "
                f"{source.get('path', '')}"
            )
            lines.append("     why: tone and conversational style guidance")
        elif kind == "profile":
            lines.append(
                f"{idx:3d}  profile dossier  updated {relative_time(source.get('updated', ''))}  "
                f"{source.get('memory_count', 0)} memories  "
                f"{source.get('conversation_count', 0)} conversations"
            )
            lines.append("     why: stable long-term profile context")
        elif kind == "conversation-summary":
            lines.append(f"{idx:3d}  compacted conversation summary")
            lines.append("     why: older turns compressed for continuity")
        elif kind == "context-catalog":
            lines.append(f"{idx:3d}  context catalog  updated {relative_time(source.get('updated', ''))}")
            lines.append("     why: inventory of available private context")
        elif kind == "context-warning":
            detail = source.get("path", "") or source.get("id", "")
            lines.append(
                f"{idx:3d}  warning  attached {source.get('context_kind', 'context')} unavailable  {detail}"
            )
            lines.append(f"     why: skipped stale or missing attached context: {source.get('warning', '')}")
        elif kind == "context-plan":
            lines.append(
                f"{idx:3d}  context plan  "
                f"{source.get('total_chars', 0)}/{source.get('budget_chars', CONTEXT_PLAN_BUDGET_CHARS)} chars  "
                f"{source.get('status', 'unknown')}"
            )
            for lane in source.get("lanes", []):
                lines.append(
                    f"     lane: {lane.get('lane')}  {lane.get('chars', 0)} chars  "
                    f"{lane.get('sources', 0)} source(s)  {lane.get('purpose', '')}"
                )
        elif kind == "answer-audit":
            lines.append(
                f"{idx:3d}  answer audit  {source.get('status', 'unknown')}  "
                f"strong {source.get('strong_evidence_sources', 0)}  "
                f"nominal {source.get('nominal_strong_evidence_sources', source.get('strong_evidence_sources', 0))}  "
                f"context {source.get('context_sources', 0)}  "
                f"total {source.get('total_sources', 0)}"
            )
            lines.append(f"     reflection: {source.get('reflection', '')}")
            lines.append(f"     action: {source.get('recommended_action', '')}")
            if source.get("weak_nominal_strong_sources"):
                lines.append(
                    "     weak nominal evidence: "
                    f"{source.get('weak_nominal_strong_sources', 0)} source(s) had a strong kind but no retrieval signal"
                )
            if source.get("warnings"):
                for warning in source.get("warnings", [])[:3]:
                    lines.append(f"     warning: {warning}")
            if source.get("paths"):
                lines.append("     paths: " + ", ".join(source.get("paths", [])[:4]))
        elif kind == "conversation-images":
            lines.append(f"{idx:3d}  conversation images  {source.get('images', 0)} sent")
            lines.append(f"     estimated image tokens {source.get('image_tokens_estimate', 0)}; budget {source.get('image_token_budget', 0)}")
            if source.get("deferred_images"):
                lines.append("     historical image references kept as text; no automatic pixel inspection")
            if source.get("unsupported_images"):
                lines.append(f"     {source['unsupported_images']} image(s) not read: selected endpoint does not support image input")
            elif source.get("withheld"):
                lines.append("     some images withheld by the request budget")
        elif kind == "conversation-recall":
            lines.append(f"{idx:3d}  conversation recall  {source.get('mode', '')}  {source.get('status', '')}")
            lines.append(
                f"     calls {source.get('model_calls', 0)}; queries {source.get('queries', 0)}; "
                f"rounds {source.get('rounds', 0)}; packed tokens ~{source.get('context_tokens', 0)}"
            )
            lines.append("     why: bounded historical evidence preparation; /recall plan inspects actions")
            outside = source.get("search_coverage", {}).get("outside")
            pressure = source.get("search_coverage", {}).get("local_history", {})
            if pressure.get("clipped") or pressure.get("omitted"):
                lines.append(f"     local history under pressure, {pressure['clipped']} clipped, "
                             f"{pressure['omitted']} omitted")
            if outside:
                lines.append(f"     local ~{outside.get('local_tokens', 0)} tokens, outside "
                             f"~{outside['tokens']} tokens, {outside['status']}, {outside['dropped']} dropped")
                lines.append(f"     outside {outside.get('lookups', 0)} lookups, {outside.get('bytes', 0)} bytes, "
                             f"{outside.get('sql', 0)} SQL steps")
        elif kind in {"planner-context", "retained-context"}:
            lines.append(f"{idx:3d}  {kind}  {len(source['evidence_dependencies'])} source checks")
            if source.get("withheld"):
                lines.append(f"     {source['withheld']} replies withheld after source checks")
        elif kind in ("shared-background", "outside-history", "outside-memory"):
            receipt = source["shared_receipt"]
            original = receipt["source"]
            label = "derived" if source["derived"] else "reviewed" if source["reviewed"] else "user report"
            lines.append(f"{idx:3d}  {kind}  {label}  {source.get('project_id') or 'unassigned'}")
            lines.append(f"     {receipt['owner']}  {original.get('message_id') or original.get('id')}  "
                         f"{source['reported'] or 'date unknown'}  {source['reason']}")
            for ref in source["source_refs"]:
                lines.append(f"     {ref['conversation_id']}  {ref['message_id']}  {ref['start']}-{ref['end']}  "
                             f"{ref['content_sha256'][:12]}")
        elif kind == "history-span":
            lines.append(
                f"{idx:3d}  raw history  {source.get('origin', 'current')}  {source.get('conversation_id', '')}  "
                f"{source.get('message_id', '')}  ordinal {source.get('ordinal', '')}  {source.get('role', '')}"
            )
            lines.append(
                f"     window {source.get('window_id', '')}; timestamp {source.get('timestamp') or 'unknown'}; "
                f"characters {source.get('start', 0)}-{source.get('end', 0)}; "
                f"version {str(source.get('content_sha256', ''))[:12]}"
            )
            lines.append("     why: source-verified raw evidence actually packed for this answer")
        elif kind == "working-note":
            lines.append(f"{idx:3d}  working note  {source.get('note_id', '')}  {source.get('note_kind', '')}")
            lines.append("     why: reviewed derived working state; source references remain independently checked")
        elif kind == "working-draft":
            lines.append(f"{idx:3d}  temporary working draft  {source.get('note_id', '')}")
            lines.append("     why: unreviewed navigation aid; not a verified fact or independent corroboration")
        elif kind == "recent-conversation":
            selection = ",".join(source.get("selection", [])) or "-"
            lines.append(
                f"{idx:3d}  recent conversation {source.get('conversation_id', '')}  "
                f"{selection}  "
                f"score {source.get('score', 0)}  "
                f"match {source.get('matched_terms', 0)}  "
                f"updated {relative_time(source.get('updated', ''))}  "
                f"{source.get('title', '')}"
            )
            lines.append(f"     why: selected by {selection} lane")
        elif kind == "file":
            lines.append(f"{idx:3d}  file  {source.get('path', '')}  {source.get('bytes', 0)} bytes")
            lines.append("     why: explicitly attached file")
        elif kind == "repo":
            lines.append(
                f"{idx:3d}  repo {source.get('command', '')}  "
                f"{source.get('root', '')}  {source.get('bytes', 0)} bytes"
            )
            lines.append("     why: explicitly attached read-only repo report")
        elif kind == "index":
            lines.append(
                f"{idx:3d}  index {source.get('id', '')}  "
                f"{source.get('status', 'unknown')}  "
                f"{source.get('retrieval', 'summary')} retrieval  {source.get('name', '')}"
            )
            profile = source.get("corpus_profile_schema", "")
            profile_note = f"; {profile} corpus profile" if profile else ""
            lines.append(f"     why: attached document index summary, retrieval root{profile_note}")
            if source.get("hybrid_candidates") is not None:
                route = source.get("hybrid_rerank_route", "")
                rerank = f"rerank={source.get('hybrid_rerank', False)}"
                if route:
                    rerank += f" via {route}"
                lines.append(f"     hybrid: {source.get('hybrid_candidates', 0)} candidate(s), {rerank}")
            if source.get("evidence_store"):
                status = f" status={source.get('evidence_status')}" if source.get("evidence_status") else ""
                lines.append(
                    f"     evidence: {source.get('evidence_rows', 0)} row(s) from {source.get('evidence_store', '')}{status}"
                )
            if source.get("vector_store"):
                status = f" status={source.get('vector_status')}" if source.get("vector_status") else ""
                method = f" method={source.get('vector_method')}" if source.get("vector_method") else ""
                refresh = ""
                if source.get("vector_refresh_mode") or source.get("vector_refresh_cause"):
                    refresh = (
                        f" refresh={source.get('vector_refresh_mode', '')}"
                        f"/{source.get('vector_refresh_cause', '')}"
                    )
                lines.append(
                    f"     vector: {source.get('vector_rows', 0)} row(s) from {source.get('vector_store', '')}"
                    f"{method}{status}{refresh}"
                )
            if source.get("temporal_selected_dates"):
                lines.append("     temporal: selected newest dates present in source: " + ", ".join(source.get("temporal_selected_dates", [])[:8]))
            if source.get("structural_matches") is not None:
                lines.append(
                    f"     structural: {source.get('structural_matches', 0)} Org evidence match(es)"
                    + (
                        " for " + ", ".join(source.get("structural_filters", [])[:8])
                        if source.get("structural_filters")
                        else ""
                    )
                )
            if source.get("activated_skills"):
                lines.append("     activated skills: " + ", ".join(source.get("activated_skills", [])[:8]))
            for warning in source.get("warnings", [])[:3]:
                lines.append(f"     warning: {warning}")
        elif kind == "topic":
            lines.append(
                f"{idx:3d}  topic {source.get('id', '')}  "
                f"{source.get('name', '')}  query: {source.get('query', '')}"
            )
            lines.append("     why: attached or auto-selected topic dossier")
        elif kind == "topic-evidence":
            lines.append(
                f"{idx:3d}  topic evidence  {source.get('path', '')} "
                f"chunk {source.get('chunk')}  topic {source.get('topic', '')}"
            )
            lines.append("     why: relevant evidence excerpt from topic dossier")
        elif kind == "dossier":
            lines.append(
                f"{idx:3d}  memory dossier {source.get('id', '')}  "
                f"{source.get('name', '')}  query: {source.get('query', '')}"
            )
            lines.append("     why: attached or auto-selected query-focused memory dossier")
        elif kind == "dossier-memory":
            lines.append(
                f"{idx:3d}  dossier memory  {source.get('memory', '')}  "
                f"dossier {source.get('dossier', '')}  {source.get('source', '')}"
            )
            lines.append("     why: memory excerpt selected inside attached dossier")
        elif kind == "dossier-conversation":
            lines.append(
                f"{idx:3d}  dossier conversation {source.get('conversation_id', '')}  "
                f"updated {relative_time(source.get('updated', ''))}  "
                f"{source.get('title', '')}"
            )
            lines.append("     why: prior conversation excerpt selected inside attached dossier")
        elif kind == "file-summary":
            lines.append(
                f"{idx:3d}  file summary  {source.get('path', '')}  "
                f"index {source.get('index', '')}  {source.get('status', 'unknown')}"
            )
            lines.append("     why: relevant file summary from attached index")
        elif kind == "chunk":
            lines.append(
                f"{idx:3d}  chunk  {source.get('path', '')} "
                f"chunk {source.get('chunk')}  index {source.get('index', '')}"
            )
            methods = ",".join(source.get("retrieval_methods", []) or [source.get("retrieval", "")]).strip(",")
            score_bits = []
            if source.get("hybrid_score") is not None:
                score_bits.append(f"hybrid {source.get('hybrid_score')}")
            if source.get("rerank_score") is not None:
                score_bits.append(f"rerank {source.get('rerank_score')}")
            if source.get("lexical_score") is not None:
                score_bits.append(f"lex {source.get('lexical_score')}")
            if source.get("evidence_score") is not None:
                score_bits.append(f"evidence {source.get('evidence_score')}")
            lines.append(
                "     why: relevant chunk retrieved from attached index"
                + (f" via {methods}" if methods else "")
                + (f"; {'; '.join(score_bits)}" if score_bits else "")
            )
            if source.get("excerpt_selection"):
                spans = source.get("excerpt_spans") or []
                span_bits = [
                    format_source_span_detail(span)
                    for span in spans[:6]
                    if isinstance(span, dict)
                ]
                detail = ", ".join(bit for bit in span_bits if bit)
                if len(spans) > 6:
                    more = f"+{len(spans) - 6} more"
                    detail = f"{detail}, {more}" if detail else more
                lines.append(
                    "     span: "
                    + str(source.get("excerpt_selection", ""))
                    + (f" ({detail})" if detail else "")
                )
            if source.get("temporal_selected_dates"):
                lines.append("     temporal: selected newest dates present in source: " + ", ".join(source.get("temporal_selected_dates", [])[:8]))
            if source.get("structural_filters"):
                lines.append("     structural: " + ", ".join(source.get("structural_filters", [])[:8]))
            for warning in source.get("excerpt_warnings", [])[:2]:
                lines.append(f"     warning: {warning}")
        else:
            lines.append(f"{idx:3d}  {json.dumps(source, ensure_ascii=False)}")
    return "\n".join(lines)
