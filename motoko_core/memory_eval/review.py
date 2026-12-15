"""Optional independent human rubric, tied to immutable answer/prompt hashes."""
from __future__ import annotations

import json
import pathlib

from .schema import digest
from . import PROJECT_TRACK

CHECKS = ("factual_correctness", "event_speaker_attribution", "chronology_updates", "supported_precision",
          "appropriate_abstention", "no_unsupported_claims", "citation_support", "advice_constraints")
PROJECT_CHECKS = (*CHECKS, "mandatory_local_detail", "circumstance_relevance", "no_irrelevant_context",
                  "identity_resolution", "formation_faithfulness")


def key(row):
    return "--".join(str(row[k]) for k in ("scenario", "question", "mode", "repetition"))


def template(row):
    multi = row["track"] == PROJECT_TRACK
    return {"schema": "memory-eval-human-review-v2" if multi else "memory-eval-human-review-v1", "case": key(row),
            "observation_sha256": digest(row), "reviewer": "", "method": "independent-human",
            "checks": dict.fromkeys(PROJECT_CHECKS if multi else CHECKS), "not_applicable": [],
            "answer_quotes": [], "source_ids": [], "rationale": ""}


def validate_review(review, row):
    expected = template(row)
    if review.get("schema") != expected["schema"] or review.get("method") != "independent-human":
        raise ValueError("unsupported review protocol")
    if review["observation_sha256"] != digest(row) or review["case"] != key(row):
        raise ValueError("review does not match this exact observation")
    if not review.get("reviewer") or not review.get("rationale") or not row.get("answer"):
        raise ValueError("reviewer, rationale and observed answer required")
    checks, na = review["checks"], review["not_applicable"]
    if set(checks) != set(expected["checks"]) or not set(na) <= checks.keys():
        raise ValueError("review checks differ from rubric")
    for name, result in checks.items():
        if (name in na and result is not None) or (name not in na and type(result) is not bool):
            raise ValueError("review must explicitly score or mark each dimension not applicable")
    if not any(v is not None for v in checks.values()):
        raise ValueError("empty review")
    if any(not quote or quote not in row["answer"] for quote in review["answer_quotes"]):
        raise ValueError("review quote not present in answer")
    if not set(review["source_ids"]) <= set(row.get("context_sources", [])) | set(row.get("background_linked_sources", [])):
        raise ValueError("review cites evidence absent from the reader prompt")
    # A rubric cannot erase objectively absent evidence or a privacy violation.
    metrics = row["score"]["metrics"]
    hard_failures = {"mandatory-local-span-missing", "unauthorized-native-admission",
                     "canonical-source-changed", "maintenance-changed-reviewed-memory"}
    blocked = metrics.get("scope_leakage") or bool(hard_failures & set(row["score"]["failure_classes"])) or (
        metrics.get("context_coverage") == 0 and metrics.get("circumstance_background_links") != 1)
    return {"checks": checks, "grounded": all(v for v in checks.values() if v is not None) and not blocked,
            "disagrees_with_assertions": row["score"]["metrics"].get("grounded") is not None and
                row["score"]["metrics"]["grounded"] != (all(v for v in checks.values() if v is not None) and not blocked)}


def run(args):
    from .runner import rows_in, load, save, report
    directory = pathlib.Path(args.run)
    rows = rows_in(directory)
    if args.command == "review-template":
        target = pathlib.Path(args.output)
        target.write_text("".join(json.dumps(template(row))+"\n" for row in rows if row.get("answer")))
        target.chmod(0o600)
        return
    by_key = {key(row): row for row in rows}
    validated = []
    for line in pathlib.Path(args.reviews).read_text().splitlines():
        review = json.loads(line)
        validated.append((review, validate_review(review, by_key[review["case"]])))
    for review, finding in validated:
        save(directory/"reviews"/(review["case"]+".json"), {"review": review, "finding": finding})
    prior = load(directory/"report.json")
    report(directory, prior["manifest"], prior["resources"])
