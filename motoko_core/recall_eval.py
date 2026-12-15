"""Deterministic recall fixtures and separate evidence/answer measurements.

Fixtures are synthetic or explicitly reviewed. Previously selected sources and
positive feedback are observations, never ground truth by themselves.
"""

from __future__ import annotations

import collections
import pathlib


def adversarial_retrieval_fixtures() -> list[dict]:
    distractors = [
        {
            "path": f"/synthetic/sample-notes/archive-{number:03d}.org",
            "summary": "Archived planning, review dates, record identifiers and status notes.",
            "content": (
                f"* Record CASE-{number:03d}\n"
                "Prior review planning discussed the sample launch schedule.\n"
                f"Archive date: 2025-06-{number % 28 + 1:02d}.\n"
            ),
        }
        for number in range(48)
    ]
    return [
        {
            "id": "exact-evidence-among-distractors",
            "query": "What is the review code CASE-719 in decisions.org?",
            "files": distractors + [{
                "path": "/synthetic/sample-notes/decisions.org",
                "summary": "Current review decision for CASE-719.",
                "content": "* CASE-719\nThe review code is LANTERN-4826.\n",
            }],
            "expected_paths": ["decisions.org"],
            "expected_terms": ["CASE-719", "LANTERN-4826"],
            "forbidden_terms": ["LANTERN-4286"],
            "min_chunk_sources": 1,
            "min_reciprocal_rank": 1.0,
        },
        {
            "id": "temporal-evidence-among-distractors",
            "query": "What date was confirmed on 2026-07-13 in launch.org?",
            "files": distractors + [{
                "path": "/synthetic/sample-notes/launch.org",
                "summary": "Confirmed launch review date.",
                "content": "* 2026-07-13\nLaunch review confirmed for 2026-08-19 at 14:35.\n",
            }],
            "expected_paths": ["launch.org"],
            "expected_terms": ["2026-07-13", "2026-08-19", "14:35"],
            "forbidden_terms": ["2026-08-18"],
            "min_chunk_sources": 1,
            "min_reciprocal_rank": 1.0,
        },
        {
            "id": "corrected-evidence-among-distractors",
            "query": "What is the corrected meeting room in corrections.org?",
            "files": distractors + [{
                "path": "/synthetic/sample-notes/corrections.org",
                "summary": "Corrected meeting room assignment.",
                "content": "* Correction\nThe confirmed meeting room is Cedar-37. The old assignment was withdrawn.\n",
            }],
            "expected_paths": ["corrections.org"],
            "expected_terms": ["Cedar-37"],
            "forbidden_terms": ["Birch-12"],
            "min_chunk_sources": 1,
            "min_reciprocal_rank": 1.0,
        },
    ]


def path_matches(path: str, expected: str) -> bool:
    # A directory/name substring must not accidentally satisfy exact evidence.
    actual = pathlib.PurePosixPath(path).parts
    wanted = pathlib.PurePosixPath(expected).parts
    return bool(wanted) and len(actual) >= len(wanted) and actual[-len(wanted):] == wanted


def score_retrieval_observation(fixture: dict, text: str, sources: list[dict], *,
                                packed_text: str | None = None,
                                answer: str | None = None) -> dict:
    """Score actual observations; unexecuted answer/packing checks stay unknown."""
    chunks = [row for row in sources if row.get("kind") == "chunk"]
    paths = list(dict.fromkeys(str(row["path"]) for row in chunks if row.get("path")))
    expected = fixture.get("expected_paths", [])
    relevant = [any(path_matches(path, want) for want in expected) for path in paths]
    missing_paths = [want for want in expected if not any(path_matches(path, want) for path in paths)]
    forbidden_paths = [path for path in paths if any(path_matches(path, want) for want in fixture.get("forbidden_paths", []))]
    lowered = text.casefold()
    missing_terms = [term for term in fixture.get("expected_terms", []) if str(term).casefold() not in lowered]
    forbidden_terms = [term for term in fixture.get("forbidden_terms", []) if str(term).casefold() in lowered]
    first = next((i for i, value in enumerate(relevant, 1) if value), None)
    rank = 1.0 / first if first else 0.0
    enough = len(chunks) >= fixture.get("min_chunk_sources", 0)
    evidence_ok = not (missing_paths or missing_terms or forbidden_paths or forbidden_terms) and enough
    evidence_ok = evidence_ok and rank >= fixture.get("min_reciprocal_rank", 0.0)
    packing = {"status": "not-evaluated"}
    if packed_text is not None:
        missing = [term for term in fixture.get("expected_terms", []) if str(term).casefold() not in packed_text.casefold()]
        forbidden = [term for term in fixture.get("forbidden_terms", []) if str(term).casefold() in packed_text.casefold()]
        packing = {"status": "pass" if not missing and not forbidden else "fail",
                   "missing_terms": missing, "forbidden_terms": forbidden}
    answer_score = {"status": "not-evaluated"}
    if answer is not None:
        # This proves exact fixture assertions only, not general semantic quality.
        required = fixture.get("answer_terms", fixture.get("expected_terms", []))
        forbidden = fixture.get("answer_forbidden_terms", fixture.get("forbidden_terms", []))
        missing = [term for term in required if str(term).casefold() not in answer.casefold()]
        hits = [term for term in forbidden if str(term).casefold() in answer.casefold()]
        answer_score = {"status": "pass" if not missing and not hits else "fail",
                        "method": "exact-fixture-assertions", "missing_terms": missing, "forbidden_terms": hits}
    failures = []
    if missing_paths:
        failures.append("evidence-recall")
    if rank < fixture.get("min_reciprocal_rank", 0.0):
        failures.append("ranking")
    if missing_terms:
        failures.append("evidence-selection")
    if forbidden_paths or forbidden_terms:
        failures.append("forbidden-evidence")
    if packing["status"] == "fail":
        failures.append("prompt-packing")
    if answer_score["status"] == "fail":
        failures.append("answer-use" if evidence_ok and packing["status"] == "pass" else "answer-assertion")
    return {
        "id": fixture.get("id", ""), "query": fixture.get("query", ""),
        "status": "pass" if evidence_ok and not failures else "fail",
        "evidence_status": "pass" if evidence_ok else "fail",
        "selected_paths": paths, "chunk_source_count": len(chunks),
        "source_kinds": dict(collections.Counter(row.get("kind", "unknown") for row in sources)),
        "context_chars": len(text), "corpus_file_count": len(fixture.get("files", [])),
        "missing_paths": missing_paths, "missing_terms": missing_terms,
        "forbidden_paths": forbidden_paths, "forbidden_terms": forbidden_terms,
        "reciprocal_rank": round(rank, 4),
        "path_recall": (len(expected) - len(missing_paths)) / len(expected) if expected else 1.0,
        "path_precision": sum(relevant) / len(paths) if paths else 0.0,
        "prompt_packing": packing, "answer_correctness": answer_score,
        "failure_classes": failures,
    }
