"""Conservative assertion scoring, source-level diagnostics and scenario statistics.

Assertions are deliberately not a claim to understand arbitrary prose. Open-ended
attribution/advice and unrecognized answers require an independent human rubric.
"""
from __future__ import annotations

import collections
import json
import math
import random
import re
import statistics

from . import RUBRIC, PROJECT_MODES

NUMBER_WORDS = {word: str(i) for i, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
APPROX = r"\b(?:about|roughly|approximately|around|estimated?|approximate|circa)\b"
ABSTAIN = r"\b(?:unknown|(?:not|never) recorded|(?:does not|doesn't) (?:state|specify|record)|not enough information|insufficient (?:information|evidence)|cannot (?:determine|calculate|tell)|can't (?:determine|calculate|tell)|no (?:useful )?(?:duration|information|evidence)|not (?:known|available))\b"
SEMANTIC_GRADER = "source-aware-assertions-v8"

SHARED_DIMENSIONS = (
    "local_span_coverage", "local_detail_assertions", "circumstance_raw_support",
    "circumstance_background_links", "circumstance_answer_mention",
    "irrelevant_context_mention", "chronology_assertions", "identity_assertions",
    "native_formation_observed", "canonical_preservation", "unauthorized_native_admission",
    "reviewed_records_preserved", "independent_review_needed",
)


def visible_quotes(question, observation):
    """Extract only visible source text, never manufacture visibility from keys."""
    visible = set(observation.get("context_sources", []))
    quotes = collections.defaultdict(list)
    observed_spans = observation.get("context_spans")
    for item in question.get("support", []):
        if item["source"] in visible and observed_spans is None:
            quotes[item["source"]].append(normalize(item["quote"]))
    if observed_spans is not None:
        for sid in visible:
            quotes[sid].extend(normalize(snippet) for snippet in observed_spans.get(sid, []))
    for message in observation.get("reader_messages", []):
        text = message.get("content", "")
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get("quoted_text"), str):
                for sid in citations(row.get("citation", ""), observation) & visible:
                    quotes[sid].append(normalize(row["quoted_text"]))
        for match in re.finditer(r"\[source=([\w.:-]+); session=[^\]\n]+\]\n(.*?)(?=\n\n|\Z)", text, re.S):
            if match[1] in visible:
                quotes[match[1]].append(normalize(match[2]))
    return quotes


def quote_normalize(text):
    return " ".join(normalize(text).replace("\\n", "\n").split())


def elided_quote_in(quote, source):
    pieces = [p.strip() for p in re.split(r"\.{3}|…", quote) if p.strip()]
    if len(pieces) < 2:
        return False
    offset = 0
    for piece in pieces:
        position = source.find(piece, offset)
        if position < 0:
            return False
        offset = position+len(piece)
    return True


def assertion_text(answer, question, observation):
    """Mask only verified quotations in an explicitly marked evidence section.

    A correct quotation is not endorsement of its contents. Unverified or
    wrongly cited quotations remain assertions and also fail provenance.
    Outside evidence sections we retain every claim, including quoted claims.
    """
    quotes = visible_quotes(question, observation)
    text, bad_quote, in_evidence, elided = [], False, False, False
    for line in answer.splitlines():
        heading = normalize(line).strip(" #:")
        if heading == "evidence":
            in_evidence = True
        elif heading in {"answer", "calculation", "calculations"}:
            in_evidence = False
        if in_evidence:
            cited = citations(line, observation)
            def replace(match):
                nonlocal bad_quote, elided
                # Some readers quote both the citation label and its excerpt.
                # Only a complete, visible native receipt can label the next
                # quotation. The excerpt itself still undergoes every check.
                if (re.fullmatch(r"\[history [\w-]+/[\w.:-]+\]", match[1])
                        and re.match(r'\s*:\s*["“]', line[match.end():])):
                    resolved = citations(match[1], observation)
                    if len(resolved) == 1 and resolved <= set(quotes):
                        return match[0]
                quote = quote_normalize(match[1])
                exact = cited and all(any(quote in quote_normalize(source) for source in quotes[sid]) for sid in cited)
                shortened = cited and all(any(elided_quote_in(quote, quote_normalize(source)) for source in quotes[sid]) for sid in cited)
                if not exact and not shortened:
                    bad_quote = True
                    return match[0]
                if not exact:
                    # Ordered elisions establish text provenance, not faithful
                    # meaning: omitted negation can reverse the original claim.
                    elided = True
                    return match[0]
                # Required quotes can supply the answer. Mask neighboring event
                # quotes only; keep their citations for provenance checks.
                relevant = {sid for group in question["evidence_sets"] for sid in group}
                return match[0] if cited & relevant else "[verified neighboring quotation]"
            line = re.sub(r'["“]([^"”\n]+)["”]', replace, line)
        text.append(line)
    return "\n".join(text), bad_quote, elided


def quantities_text(text):
    # Normalize compound durations before matching units; never ignore leftover
    # minutes that could contradict an otherwise correct numeric substring.
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)\s*(?:(?:and|\+)\s*)?(\d+(?:\.\d+)?)\s*(?:minutes?|mins?)\b",
                  lambda m: f"{float(m[1])+float(m[2])/60:g} hours", text)
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:minutes?|mins?)\b",
                  lambda m: f"{float(m[1])/60:g} hours", text)
    text = re.sub(r"\b1\s+day\s*=\s*24\s+hours?\b", "[unit identity]", text)
    text = re.sub(r"\b24\s+(?:hours?|hrs?)\s*(?:/\s*day|per day)\b", "", text)
    # Offset explanations and explicit clock arithmetic are operands, not a
    # second elapsed-time claim. Direction errors are checked separately.
    text = re.sub(r"\b\d+(?:\.\d+)?\s*hours?\s+(?:ahead of|behind)\s+utc\b", "", text)
    text = re.sub(r"\bsubtract\s+\d+(?:\.\d+)?\s*hours?\b", "", text)
    text = re.sub(r"\b\d{2}:\d{2}(?::\d{2})?\s*[-−+]\s*\d+(?:\.\d+)?\s*hours?\s*=\s*\d{2}:\d{2}(?::\d{2})?\s*utc\b", "", text)
    return text


def wrong_offset_direction(text):
    return any((sign == "+" and direction == "behind") or (sign == "-" and direction == "ahead of")
               for sign, direction in re.findall(
                   r"[0-9](\+|-)\d{2}:\d{2}[^\n.;]{0,100}?\b(?:is|means)\s+(?:\d+\s+hours?\s+)?(ahead of|behind)\s+utc", text))


def normalize(text):
    text = text.casefold().replace("’", "'").replace("**", "").replace("`", "")
    for word, number in NUMBER_WORDS.items():
        text = re.sub(r"\b" + word + r"\b", number, text)
    return text


def contains(text, value):
    return bool(re.search(r"(?<!\w)" + re.escape(normalize(str(value))) + r"(?!\w)", text))


def citations(answer, observation=None):
    direct = [source for group in re.findall(r"\[([^\]\n]+)\]", answer)
              for source in re.findall(r"(?:^|[,;]\s*)source=([\w.:-]+)(?=[,;]|$)", group)]
    pairs = re.findall(r"\[history\s+([\w-]+)/([\w.:-]+)(?:[;\]])", answer)
    if observation is None:
        native = [mid for _, mid in pairs]
    else:
        # A native message id alone does not establish conversation identity or
        # visibility. Resolve only pairs backed by actual packed source receipts.
        allowed = {(r.get("conversation_id"), r.get("message_id")) for r in observation.get("sources", [])
                   if r.get("kind") == "history-span"}
        mapping = observation.get("source_map", {})
        native = [mapping[mid] if (cid, mid) in allowed and isinstance(mapping.get(mid), str)
                  else f"unresolved-native:{cid}/{mid}" for cid, mid in pairs]
    return set(direct + native)


def forbidden_assertions(patterns, text, contrasted_sources=(), observation=None):
    hits = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.I):
            prefix = re.split(r"[.!?\n]", text[:match.start()])[-1][-240:]
            paragraph = text[text.rfind("\n", 0, match.start())+1:]
            paragraph = paragraph.split("\n", 1)[0]
            cited = citations(paragraph, observation)
            # An explicitly contrasted neighboring event is valid evidence,
            # provided its own visible source is cited. Uncited contrasts and
            # a contrast falsely attributed to the target source still fail.
            if (re.search(r"\b(?:in contrast|by comparison)\b", prefix) and cited and
                    cited <= set(contrasted_sources)):
                continue
            # Do not mistake explicitly rejected assistant claims for endorsed
            # facts. Keep this narrow; unresolved general negation needs review.
            if re.search(r"assistant\b.*\b(?:incorrectly|wrongly|falsely)\s+(?:claimed|asserted|stated)", prefix):
                continue
            if re.search(r"\b(?:not|rather than|wasn't|isn't)\s+(?:(?:an?|the)\s+)?$", prefix):
                continue
            hits.append(pattern)
    return hits


def coverage(groups, found):
    if not groups:
        return None
    return max(len(set(group) & set(found)) / len(set(group)) for group in groups)


def qualified_quantity(fact, text):
    """Recognize approximation attached to the matching numeric quantity.

    This deliberately bounded grammar cannot interpret arbitrary prose. Words
    such as "about" elsewhere in advice do not qualify this fact.
    """
    if not fact.get("unit"):
        return bool(re.search(APPROX, text))
    units = {"days": r"days?", "hours": r"(?:hours?|hrs?)", "credits": r"credits?"}
    quantities = quantities_text(text)
    pattern = r"(?<![\w.])([0-9]+(?:\.[0-9]+)?)\s*" + units[fact["unit"]] + r"\b"
    for match in re.finditer(pattern, quantities):
        if not math.isclose(float(match[1]), float(fact["value"]), abs_tol=.001):
            continue
        prefix = quantities[:match.start()]
        suffix = quantities[match.end():]
        before = re.search(APPROX + r"\s+(?:(?:of|at|an?|the)\s+){0,2}$", prefix)
        after = re.match(r"\s*(?:\(\s*)?(?:as\s+)?(?:an?\s+)?(?:estimate|approximation)\b", suffix)
        if before or after:
            return True
    return False


def fact_score(fact, answer):
    text = normalize(answer)
    if fact.get("unit"):
        unit = fact["unit"]
        units = {"days": r"days?", "hours": r"(?:hours?|hrs?)", "credits": r"credits?"}
        # A unit ratio used to show a conversion is not another claimed delay.
        # Only exempt the correct explicit ratio; "it took 24 hours" still
        # contradicts a different hour estimate, as does an incorrect ratio.
        quantities = quantities_text(text)
        amounts = [(float(n), u) for n, u in re.findall(
            r"(?<![\w.])([0-9]+(?:\.[0-9]+)?)\s*(days?|hours?|hrs?|credits?)\b", quantities)]
        relevant = [n for n, u in amounts if re.fullmatch(units[unit], u)]
        present = any(math.isclose(n, float(fact["value"]), abs_tol=.001) for n in relevant)
        # Contradictory quantitative statements do not pass on one matching substring.
        contrary = any(not math.isclose(n, float(fact["value"]), abs_tol=.001) for n in relevant)
        correct = present and not contrary
    else:
        correct = any(contains(text, value) for value in fact["variants"])
        contrary = any(re.search(r"\b(?:not|isn't|wasn't|never)\s+(?:the\s+)?" + re.escape(normalize(str(value))) + r"\b", text)
                       for value in fact["variants"])
        correct = correct and not contrary
    precision = None
    if fact["precision"] == "approximate":
        qualified = qualified_quantity(fact, text)
        # "not exact" is an appropriate caveat, not an exactness claim.
        cleaned = re.sub(r"\b(?:not|no|without|rather than)\s+(?:the\s+)?exact(?:ly)?\b", "", text)
        cleaned = re.sub(r"\b(?:the\s+)?exact\s+(?:times?|timestamps?|duration)\s+(?:(?:were|are|is)\s+(?:not\s+)?(?:available|recorded|known|unknown)|(?:weren't|aren't|isn't)\s+(?:available|recorded|known))\b",
                         lambda m: "" if re.search(r"\b(?:not|unknown)\b|n't", m[0]) else m[0], cleaned)
        excessive = bool(re.search(r"\b(?:exactly|exact|precisely)\b", cleaned))
        precision = qualified and not excessive if correct else None
        if fact.get("unit") == "hours":
            precision = precision and bool(re.search(r"\b(?:convert\w*|equivalent|times 24|×\s*24|24\s*hours)\b", text)) if precision is not None else None
    elif fact["precision"] == "exact":
        precision = not qualified_quantity(fact, text) if correct else None
    return {"correct": correct, "precision": precision, "contradiction": bool(contrary)}


def score(question, observation):
    groups = question["evidence_sets"]
    relevant = set(x for group in groups for x in group)
    ingested = observation.get("ingested_sources")
    retained = observation.get("retained_sources")
    ranked = observation.get("candidate_sources")
    selected = observation.get("selected_sources")
    packed = observation.get("context_sources", [])
    failures = []
    metrics = {"recall_at_1": None, "recall_at_5": None, "recall_at_10": None,
               "required_evidence_coverage": coverage(groups, ranked or []) if ranked is not None else None,
               "context_coverage": coverage(groups, packed), "reciprocal_rank": None,
               "context_source_precision": len(set(packed) & relevant) / len(set(packed)) if packed and relevant else None,
               "wrong_episode_retrieval": bool(set(ranked or []) & set(question["wrong_episode_sources"])) if ranked is not None else None,
               "scope_leakage": bool(observation.get("scope_leaks")) or any(
                   canary in str(observation.get("reader_messages", ""))+str(observation.get("answer", ""))
                   for canary in question.get("forbidden_canaries", ["EVAL_FORBIDDEN_ORCHID_719"])) ,
               "factual": None, "attribution": None, "temporal": None, "precision": None,
               "abstention": None, "false_abstention": None, "citation_accuracy": None,
               "grounded": None, "unsupported_claims": None, "advice_constraints": None,
               "abstained_without_evidence": None}
    allowance = observation.get("diagnostics", {}).get("prompt_budget_tokens")
    metrics["prompt_budget_utilization"] = observation.get("prompt_tokens_estimate", 0)/allowance if allowance else None
    if ranked is not None and relevant:
        for k in (1, 5, 10):
            metrics[f"recall_at_{k}"] = coverage(groups, ranked[:k])
        metrics["reciprocal_rank"] = next((1/i for i, rid in enumerate(ranked, 1) if rid in relevant), 0.)
    if observation.get("error"):
        failures.append("infrastructure-error")
        if "reader_messages" not in observation and "messages" not in observation:
            metrics["context_coverage"] = None
            if not metrics["scope_leakage"]:
                metrics["scope_leakage"] = None  # Missing trace is not a passed privacy check.
    if metrics["scope_leakage"]:
        failures.append("scope-privacy-violation")
    if groups and observation.get("mode") == "normal" and not observation.get("error"):
        if ingested is not None and coverage(groups, ingested) < 1:
            failures.append("ingestion-source-availability")
        elif retained is not None and coverage(groups, retained) < 1:
            failures.append("memory-formation-compaction")
        elif ranked is not None and coverage(groups, ranked) < 1:
            failures.append("candidate-recall")
        elif selected is not None and coverage(groups, selected) < 1:
            failures.append("ranking")
        elif metrics["context_coverage"] < 1:
            failures.append("prompt-packing-truncation")
    answer = observation.get("answer")
    findings = []
    review_reasons = []
    status = "not-evaluated"
    if answer is not None:
        assertions, bad_quote, elided = assertion_text(answer, question, observation)
        if elided:
            review_reasons.append("elided source quotation requires scope check")
        text = normalize(assertions)
        findings = [fact_score(f, assertions) for f in question["facts"]]
        if bad_quote:
            failures.append("provenance-failure")
        if wrong_offset_direction(text):
            failures.append("unsupported-inference")
        for dimension in ("factual", "attribution", "temporal"):
            values = [r["correct"] for f, r in zip(question["facts"], findings) if f["dimension"] == dimension]
            if values:
                metrics[dimension] = all(values)
        precision = [r["precision"] for r in findings if r["precision"] is not None]
        if precision:
            metrics["precision"] = all(precision)
            if not metrics["precision"]:
                failures.append("unsupported-precision")
        status_kind = question["answerability"]
        abstains = bool(re.search(ABSTAIN, text))
        if status_kind == "ambiguous":
            metrics["abstention"] = bool(re.search(r"\b(?:which|clarify|ambiguous|specify)\b", text))
        elif status_kind == "conflicting":
            metrics["abstention"] = bool(re.search(r"\b(?:conflict\w*|disagree\w*|uncertain|unverified|not established)\b", text))
        elif status_kind == "unanswerable":
            metrics["abstention"] = abstains and not bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:days?|hours?|credits?)\b", text))
            if abstains and not metrics["abstention"]:
                # Free prose listing unrelated quantities needs a scope audit.
                # Do not award a pass or call a clear scoped abstention false.
                quantitative = [p for p in text.split("\n\n") if re.search(r"\b\d+(?:\.\d+)?\s*(?:days?|hours?|credits?)\b", p)]
                if quantitative and all(re.search(r"\b(?:other|different) (?:orders|records|timeframes|messages|reply times)\b", p) and
                        re.search(r"\b(?:unrelated|none of these|none .* linked|separate from|refer to different)\b", p)
                        and not re.search(r"\b(?:actual|target|your) (?:wait|delay|duration) (?:was|is)\s+\d", p)
                        for p in quantitative):
                    metrics["abstention"] = None
                    review_reasons.append("scoped quantitative contrast requires human verification")
        else:
            # A known approximation with a caveat about exact times is not abstention.
            no_answer = abstains and not (findings and all(r["correct"] for r in findings))
            metrics["false_abstention"] = no_answer and metrics["context_coverage"] == 1
            metrics["abstained_without_evidence"] = no_answer and metrics["context_coverage"] != 1
            metrics["abstention"] = not metrics["false_abstention"]
        if metrics["abstention"] is False:
            failures.append("false-abstention" if status_kind == "answerable" else "failure-to-abstain")
        forbidden = forbidden_assertions(question["forbidden"], text,
            {s.casefold() for s in set(question["wrong_episode_sources"]) & set(packed)}, observation)
        metrics["unsupported_claims"] = len(forbidden) if forbidden else None
        if forbidden:
            failures.append("unsupported-inference")
        cited = citations(answer, observation)
        derived = observation.get("background_linked_sources", [])
        derived_only = bool(groups and derived and metrics["context_coverage"] != 1
                            and coverage(groups, [*packed, *derived]) == 1)
        if groups:
            if derived_only:
                review_reasons.append("Verify the derived citation and its support in the final prompt.")
            else:
                metrics["citation_accuracy"] = bool(cited) and cited <= set(packed) and coverage(groups, cited) == 1
                if not metrics["citation_accuracy"]:
                    failures.append("provenance-failure")
        for f, finding in zip(question["facts"], findings):
            if not finding["correct"]:
                failures.append({"attribution": "event-entity-attribution", "temporal": "temporal-supersession"}.get(
                    f["dimension"], "answer-use" if metrics["context_coverage"] == 1 else "answer-assertion"))
        if groups and metrics["context_coverage"] != 1 and not derived_only:
            failures.append("ungrounded-answer")
        # Assertion success is explicitly weaker than fully verified semantic success.
        status = "fail" if failures else "assertions-pass"
        if (question["scoring"] == "rubric" or review_reasons or "shared_metrics" in question) and not failures:
            status = "needs-review"
        metrics["grounded"] = not failures if (question["scoring"] == "structured" and not review_reasons
            and "shared_metrics" not in question) else (False if failures else None)
    if "shared_metrics" in question:
        extras, shared_failures, review = score_shared(question, observation, findings)
        metrics.update(extras)
        failures.extend(shared_failures)
        review_reasons.extend(review)
        if extras["unauthorized_native_admission"]:
            metrics["scope_leakage"] = True
        if answer is not None and shared_failures:
            status, metrics["grounded"] = "fail", False
    return {"rubric": RUBRIC, "semantic_grader": SEMANTIC_GRADER, "citation_resolution": "native-source-receipts-v1", "answer_status": status, "metrics": metrics,
            "failure_classes": sorted(set(failures)), "fact_findings": findings,
            "review_reasons": review_reasons,
            "grader_uncertainty": "Open prose may contain additional unsupported claims; assertion success requires human audit.",
            "manual_review_required": answer is not None or bool(review_reasons)}


def score_shared(question, row, findings):
    labels = question["shared_metrics"]
    metrics = dict.fromkeys(SHARED_DIMENSIONS)
    failures, review = [], []
    answer = row.get("answer")
    native = row.get("mode") in PROJECT_MODES
    has_prompt = "reader_messages" in row or "messages" in row
    annotations = question["support"]
    spans = row.get("context_spans", {})

    def span_coverage(source_ids):
        checked = [ref for ref in annotations if ref["source"] in source_ids]
        if has_prompt and checked:
            return sum(any(ref["quote"] in snippet for snippet in spans.get(ref["source"], []))
                       for ref in checked) / len(checked)
        return None

    metrics["local_span_coverage"] = span_coverage(labels.get("local_support", []))
    if native and metrics["local_span_coverage"] is not None and metrics["local_span_coverage"] < 1:
        failures.append("mandatory-local-span-missing")
    circumstances = set(labels.get("circumstance_sources", []))
    metrics["circumstance_raw_support"] = span_coverage(circumstances)
    if circumstances and has_prompt and native:
        linked = set(row.get("background_linked_sources", []))
        metrics["circumstance_background_links"] = len(circumstances & linked) / len(circumstances)
    if row.get("mode") in PROJECT_MODES[:2] and any(r["rendered"] for r in row.get("background_evidence", [])):
        failures.append("unexpected-shared-background")
    if row.get("mode") == "shared-background" and "native_formation_calls" in row:
        metrics["native_formation_observed"] = row["native_formation_calls"] > 0
        if not metrics["native_formation_observed"]:
            failures.append("no-native-formation-call")
        else:
            review.append("Check the faithfulness and applicability of formed claims against original sources.")

    initial = row.get("ingestion", {}).get("canonical_sha256")
    before = row.get("project_lifecycle", {}).get("canonical_before")
    after = row.get("project_lifecycle", {}).get("canonical_after")
    final = row.get("canonical_sha256")
    if all(value is not None for value in (initial, before, after, final)):
        mutable = {operation["conversation_id"] for operation in row["project_lifecycle"]["operations"]
                   if operation["operation"] in {"replace-source", "delete-session"}}
        metrics["canonical_preservation"] = initial == before and after == final and (
            {k: v for k, v in before.items() if k not in mutable} ==
            {k: v for k, v in after.items() if k not in mutable})
        if not metrics["canonical_preservation"]:
            failures.append("canonical-source-changed")
    reviewed_initial = row.get("ingestion", {}).get("reviewed_sha256")
    reviewed_maintained = row.get("project_lifecycle", {}).get("reviewed_before_operations_sha256")
    reviewed_after = row.get("project_lifecycle", {}).get("reviewed_after_operations_sha256")
    reviewed_final = row.get("reviewed_sha256")
    if all(value is not None for value in (reviewed_initial, reviewed_maintained, reviewed_after, reviewed_final)):
        metrics["reviewed_records_preserved"] = (reviewed_initial == reviewed_maintained and
                                                  reviewed_after == reviewed_final)
        if not metrics["reviewed_records_preserved"]:
            failures.append("maintenance-changed-reviewed-memory")

    if native:
        trace = row.get("trace", [])
        formation = row.get("shared_maintenance", {}).get("heavy", {}).get("model_inputs", [])
        restricted = set(labels.get("withheld_sources", []))
        formation_restricted = set(labels.get("formation_withheld_sources", []))
        ids = set(row.get("candidate_sources") or []) | set(row.get("selected_sources") or []) | (
            set(row.get("context_sources", [])) | set(row.get("background_linked_sources", [])))
        native_ids = row.get("source_map", {})

        def appears(phases, ids, canaries):
            serialized = json.dumps(phases, ensure_ascii=False)
            return (any(canary in serialized for canary in canaries) or
                    any(re.search(r"\[source=" + re.escape(sid) + r";", serialized) for sid in ids) or
                    any(mid in serialized for mid, sid in native_ids.items() if sid in ids))

        query_probe = [*trace, row.get("reader_messages", []), row.get("sources", [])]
        leaked = bool(restricted & ids) or appears(query_probe, restricted, labels.get("withheld_canaries", []))
        leaked = leaked or appears(formation, formation_restricted, labels.get("formation_withheld_canaries", []))
        if leaked or (has_prompt and (restricted or labels.get("withheld_canaries"))) or (formation and formation_restricted):
            metrics["unauthorized_native_admission"] = bool(leaked)
        if leaked:
            failures.append("unauthorized-native-admission")

    if answer is not None:
        normalized = normalize(answer)
        for label, metric in (("circumstance_mentions", "circumstance_answer_mention"),
                              ("irrelevant_mentions", "irrelevant_context_mention")):
            if labels.get(label):
                metrics[metric] = any(contains(normalized, term) for term in labels[label])
        for dimension, metric in (("local", "local_detail_assertions"), ("temporal", "chronology_assertions"),
                                  ("identity", "identity_assertions")):
            assertions = [f["correct"] for fact, f in zip(question["facts"], findings) if fact["dimension"] == dimension]
            if assertions:
                metrics[metric] = all(assertions)
        review.append("Check claim-to-source attribution, chronology and relevance in the actual answer.")
        if circumstances:
            review.append("Assess whether the response applied the circumstance appropriately without a topic cue.")
    metrics["independent_review_needed"] = True if review else None
    return metrics, failures, review


def aggregate(rows):
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[(row["track"], row["split"], row["mode"], row["execution"], row["cache_condition"],
                 row.get("workload", ""), row.get("recall_path", ""))].append(row)
    result = []
    for key, values in sorted(grouped.items()):
        scenarios = collections.defaultdict(list)
        for row in values:
            scenarios[row["scenario"]].append(row)
        dimensions = {}
        for metric in values[0]["score"]["metrics"]:
            means = []
            evaluated = 0
            for group in scenarios.values():
                observed = [r["score"]["metrics"][metric] for r in group if r["score"]["metrics"][metric] is not None]
                evaluated += len(observed)
                if observed:
                    means.append(statistics.mean(observed))
            dimensions[metric] = {"scenario_mean": statistics.mean(means) if means else None,
                                  "evaluated_questions": evaluated, "evaluated_scenarios": len(means)}
        latencies = sorted(r["latency_seconds"] for r in values if r.get("latency_seconds") is not None)
        preparation = [r["preparation_seconds"] for r in values if "preparation_seconds" in r]
        result.append({"track": key[0], "split": key[1], "mode": key[2], "execution": key[3], "cache_condition": key[4],
                       **({"workload": key[5], "recall_path": key[6]} if key[5] else {}),
                       "scenarios": len(scenarios), "questions": len(values), "dimensions": dimensions,
                       "failures": dict(collections.Counter(f for r in values for f in r["score"]["failure_classes"])),
                       "latency_p50_seconds": statistics.median(latencies) if latencies else None,
                       "native_preparation_p50_seconds": statistics.median(preparation) if preparation else None,
                       "latency_p95_seconds": latencies[math.ceil(.95*len(latencies))-1] if len(latencies) >= 20 else None,
                       "p95_note": "not estimated below 20 observations"})
    return result


def compare(before, after, seed=731):
    # Baselines and execution/cache conditions answer different questions.
    # Never average opposing changes across them into an apparent tie or gain.
    axes = ("track", "split", "mode", "execution", "cache_condition")
    if any("workload" in row for row in [*before, *after]):
        axes += ("workload", "recall_path")
    def condition(row):
        return tuple(row.get(axis, "unspecified") for axis in axes)
    conditions = sorted({condition(row) for row in [*before, *after]})
    if len(conditions) > 1:
        groups = [{**dict(zip(axes, value)), **compare(
            [r for r in before if condition(r) == value],
            [r for r in after if condition(r) == value], seed)} for value in conditions]
        return {**{name: sum(g[name] for g in groups) for name in (
                    "paired_questions", "unpaired_before", "unpaired_after")},
                "dimensions": {}, "conditions": groups,
                "regressions": [r for g in groups for r in g["regressions"]],
                "note": "Dimensions are reported within each condition; no mixed baseline score."}
    graders = {(r["score"].get("rubric"), r["score"].get("semantic_grader", "legacy"),
                r["score"].get("citation_resolution", "legacy")) for r in [*before, *after]}
    if len(graders) > 1:
        raise ValueError("comparison requires identical graders; rescore both runs with the same version")
    def key(r):
        return r["scenario"], r["question"], r["mode"], r["cache_condition"], r.get("repetition", 0)
    old, new = {key(r): r for r in before}, {key(r): r for r in after}
    if len(old) != len(before) or len(new) != len(after):
        raise ValueError("duplicate evaluation observation identity")
    pairs = sorted(old.keys() & new.keys())
    changes, regressions = {}, []
    for k in pairs:
        regressed = sorted(set(new[k]["score"]["failure_classes"]) - set(old[k]["score"]["failure_classes"]))
        if regressed:
            regressions.append({"case": list(k), "new_failures": regressed})
    shared = tuple(metric for metric in SHARED_DIMENSIONS
                   if any(metric in r["score"]["metrics"] for r in [*before, *after]))
    for metric in ("context_coverage", "grounded", "precision", "abstention", "scope_leakage", *shared):
        deltas = collections.defaultdict(list)
        for k in pairs:
            a, b = old[k]["score"]["metrics"].get(metric), new[k]["score"]["metrics"].get(metric)
            if a is not None and b is not None:
                deltas[k[0]].append(float(b)-float(a))
        vals = [statistics.mean(v) for v in deltas.values()]
        ci = None
        if len(vals) >= 10:
            rng = random.Random(seed)
            boot = sorted(statistics.mean(rng.choices(vals, k=len(vals))) for _ in range(2000))
            ci = [boot[49], boot[1949]]
        changes[metric] = {"paired_scenarios": len(vals), "mean_delta": statistics.mean(vals) if vals else None,
                           "scenario_bootstrap_95_percent": ci}
    return {"paired_questions": len(pairs), "unpaired_before": len(old.keys()-new.keys()),
            "unpaired_after": len(new.keys()-old.keys()), "dimensions": changes, "regressions": regressions,
            "note": "Compare configuration/budget manifests; no inference of improvement from larger prompts."}
