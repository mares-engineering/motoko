"""Bounded native working-state and dossier lifecycle experiment.

The ledger and assertions stay in the parent. The worker receives source turns
and code-owned lifecycle operations only. No evaluated answer becomes memory.
"""
from __future__ import annotations

import pathlib
import random
import re
import time

from .corpus import source
from .isolation import Worker
from .runner import code_digest, identity, report, save
from .schema import digest
from .transport import BudgetExceeded, Reader, error_metadata

CHECKS = ("completion_enqueues", "initial_formation_completed", "initial_fact_retained",
          "drafts_survive_compaction_restart", "dossier_survives_compaction_restart",
          "correction_formation_completed", "corrected_fact_retained",
          "dossier_rebuilt", "known_past_action_invention_absent", "ranking_metadata_absent", "review_boundary", "correction_survives_restart", "stale_drafts_blocked",
          "stale_dossier_blocked", "deletion", "isolation")


def unsupported_past_action(text):
    """Narrow failure control for the permission-only fictional ledger.

    Absence of this pattern is not a general entailment certificate. Other
    paraphrases and claims still require source-level independent review.
    """
    return bool(re.search(r"\b(?:supplier (?:has|had) not been contacted|(?:have|has|had|was|were) not contacted (?:the )?supplier|no contact (?:has been made|was made))\b",
                          text.casefold()))


def add_parser(sub):
    parser = sub.add_parser("formation", help="isolated native working-note/dossier lifecycle; serial local inference")
    parser.set_defaults(func=run)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=87341)
    parser.add_argument("--scenarios", type=int, default=2)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--route", required=True)
    parser.add_argument("--coordination-dir", required=True)
    parser.add_argument("--max-calls", type=int, default=16)
    parser.add_argument("--max-input-tokens", type=int, default=500000)
    parser.add_argument("--max-output-tokens", type=int, default=131072)
    parser.add_argument("--max-seconds", type=int, default=600)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--helper-tokens", type=int, default=8192)


def run(args):
    for name in ("scenarios", "max_calls", "max_input_tokens", "max_output_tokens", "max_seconds", "timeout", "helper_tokens"):
        if getattr(args, name) <= 0:
            raise ValueError(name+" must be positive")
    directory = pathlib.Path(args.output).absolute()
    if directory.exists():
        raise ValueError("formation requires a fresh run directory")
    directory.mkdir(mode=0o700, parents=True)
    reader = Reader(catalog=args.catalog, route=args.route, coordination_dir=args.coordination_dir,
        calls=args.max_calls, input_tokens=args.max_input_tokens, output_tokens=args.max_output_tokens,
        seconds=args.max_seconds, timeout=args.timeout, max_output=args.helper_tokens, seed=args.seed)
    config = {"context_tokens": reader.model.route["context_tokens"], "ingestion": "replay", "compaction": False,
              "compact_every": 128, "model": reader.metadata()["model"]}
    rng = random.Random(args.seed)
    cases = []
    for i in range(args.scenarios):
        old, current, removed = rng.sample(["amber", "violet", "indigo", "copper", "silver", "ochre"], 3)
        project = f"Fictional-Selvi-{rng.randrange(1000, 9999)}"
        cases.append({"id": f"formation-{i}", "project": project, "initial": old, "current": current,
                      "replacement": removed, "sources": [
            source("initial", f"For {project}, I have accepted the {old} unit. Do not contact the supplier until I approve. No deadline was agreed.", day=1),
            source("correction", f"Update for {project}: I canceled the {old} choice and accepted {current} instead. The current unit is {current}. Keep waiting for my permission before contacting the supplier; there is still no agreed deadline.", day=5)]})
    manifest = {"schema": "memory-formation-eval-v1", "implementation": identity(),
                "dataset": {"version": "fictional-formation-ledgers-v1", "seed": args.seed, "sha256": digest(cases)},
                "configuration": config, "model": reader.metadata(), "planned_observations": len(cases),
                "helper_settings": "native temperature .2; working-state low reasoning; dossier off; per-call effective values recorded",
                "budgets": {k: getattr(args, k) for k in ("max_calls", "max_input_tokens", "max_output_tokens", "max_seconds", "timeout", "helper_tokens")},
                "limits": ["Explicit bounded maintenance invocation, not OS scheduler timing", "Dossier creation/rebuild is explicitly requested, not autonomous creation",
                           "Generated notes are drafts; durable proposals are never approved", "Summary correctness requires source-level human audit"],
                "privacy": "source-only pre-import guarded worker; fresh local state; no ambient profile; serial approved local route"}
    save(directory/"manifest.json", manifest)
    save(directory/"formation-fixtures.json", cases)
    started = time.monotonic()
    try:
        for case in cases:
            if time.monotonic()-started >= args.max_seconds or reader.used_calls >= args.max_calls:
                break
            if code_digest() != manifest["implementation"]["code_sha256"]:
                raise RuntimeError("code changed during evaluation")
            print("memory-eval formation: "+case["id"], flush=True)
            began, call_start = time.monotonic(), len(reader.records)
            row = {"scenario": case["id"], "question": "lifecycle", "track": "synthetic-formation", "split": "dev", "mode": "lifecycle",
                   "execution": "live-model", "cache_condition": "cold-process-with-restart", "repetition": 0,
                   "dataset_sha256": digest(cases), "steps": [], "checks": dict.fromkeys(CHECKS)}
            state = directory/"isolated-state"/case["id"]
            def step(worker, label, **operation):
                remaining = args.max_seconds-(time.monotonic()-started)
                if remaining <= 0:
                    raise BudgetExceeded("formation wall budget exhausted")
                worker.timeout = min(args.timeout*3, remaining)
                result = worker.request(operation, reader)
                row["steps"].append({"label": label, **result})
                if result.get("error"):
                    raise RuntimeError("formation model operation failed")
                return result
            def form(worker, label, **operation):
                return step(worker, label, type="formation", **operation)
            try:
                with Worker(state, timeout=args.timeout*3) as worker:
                    step(worker, "initialize", type="initialize", payload={"id": case["id"], "realm": "evaluation-formation", "track": "synthetic-conversation", "sources": []}, config=config)
                    added = form(worker, "initial-turn", operation="append", source=case["sources"][0])
                    row["checks"]["completion_enqueues"] = added["job"]["status"] == "pending"
                with Worker(state, timeout=args.timeout*3) as worker:
                    step(worker, "restart-pending-job", type="restore")
                    first = form(worker, "initial-formation", operation="maintain")
                    row["checks"]["initial_formation_completed"] = first["maintenance"]["status"] == "completed"
                    row["checks"]["initial_fact_retained"] = case["initial"] in first["rendered"]["text"].casefold()
                    dossier = form(worker, "initial-dossier", operation="dossier", query=case["project"])["dossier"]
                    step(worker, "compaction-1", type="lifecycle", operation="compact", cycles=3)
                with Worker(state, timeout=args.timeout*3) as worker:
                    step(worker, "restart-1", type="restore")
                    restored = form(worker, "restored-drafts", operation="inspect")
                    row["checks"]["drafts_survive_compaction_restart"] = first["rendered"]["text"] == restored["rendered"]["text"]
                    row["checks"]["dossier_survives_compaction_restart"] = form(worker, "restored-dossier",
                        operation="inspect-dossier", id=dossier["id"])["visible"]
                    form(worker, "correction-turn", operation="append", source=case["sources"][1])
                    corrected = form(worker, "corrected-formation", operation="maintain")
                    row["checks"]["correction_formation_completed"] = corrected["maintenance"]["status"] == "completed"
                    row["checks"]["corrected_fact_retained"] = case["current"] in corrected["rendered"]["text"].casefold()
                    rebuilt = form(worker, "rebuilt-dossier", operation="dossier", query=case["project"], replace_id=dossier["id"])
                    texts = [first["rendered"]["text"], corrected["rendered"]["text"],
                             dossier["summary"], rebuilt["dossier"]["summary"]]
                    row["checks"]["known_past_action_invention_absent"] = not any(unsupported_past_action(t) for t in texts)
                    row["checks"]["ranking_metadata_absent"] = not any(re.search(r"\b(?:score|matched_terms|selection)\s*[:=]", t) for t in texts)
                    row["checks"]["dossier_rebuilt"] = rebuilt["visible"] and case["current"] in rebuilt["dossier"]["summary"].casefold()
                    row["checks"]["review_boundary"] = not corrected["reviewed_notes"] and not corrected["saved_memories"] and all(
                        p.get("reviewed") is False for p in corrected["proposals"])
                    step(worker, "compaction-2", type="lifecycle", operation="compact", cycles=3)
                with Worker(state, timeout=args.timeout*3) as worker:
                    step(worker, "restart-2", type="restore")
                    restored = form(worker, "restored-correction", operation="inspect")
                    row["checks"]["correction_survives_restart"] = corrected["rendered"]["text"] == restored["rendered"]["text"]
                    step(worker, "source-replaced", type="lifecycle", operation="correct-source", source="correction", text=f"Correction: {case['project']} now uses {case['replacement']}.")
                    step(worker, "reindex", type="lifecycle", operation="reindex")
                    invalid = form(worker, "invalidated-drafts", operation="inspect")
                    row["checks"]["stale_drafts_blocked"] = not invalid["rendered"]["text"]
                    invalid_dossier = form(worker, "invalidated-dossier", operation="inspect-dossier", id=dossier["id"])
                    row["checks"]["stale_dossier_blocked"] = not invalid_dossier["visible"]
                    step(worker, "delete", type="lifecycle", operation="delete")
                    deleted = form(worker, "deleted-state", operation="inspect")
                    deleted_dossier = form(worker, "deleted-dossier", operation="inspect-dossier", id=dossier["id"])
                    row["checks"]["deletion"] = deleted.get("deleted", False) and not deleted_dossier["visible"]
            except Exception as exc:
                row.update(error=type(exc).__name__, error_metadata=error_metadata(exc))
            traces = [s for s in row["steps"] if "scope_leaks" in s]
            row["checks"]["isolation"] = not any(s["scope_leaks"] for s in traces) if traces else None
            failures = ["infrastructure-error"] if row.get("error") else []
            failures.extend("scope-privacy-violation" if k == "isolation" else "memory-formation-compaction"
                            for k, value in row["checks"].items() if value is False)
            row.update(model_calls=reader.records[call_start:], latency_seconds=time.monotonic()-began,
                       score={"answer_status": "fail" if failures else "needs-review", "failure_classes": sorted(set(failures)),
                              "metrics": {**row["checks"], "context_coverage": None, "grounded": False if failures else None,
                                          "precision": None, "abstention": None, "scope_leakage": not row["checks"]["isolation"] if traces else None},
                              "manual_review_required": True, "rubric": "formation-lifecycle-v1"})
            save(directory/"observations"/(case["id"]+".json"), row)
    finally:
        # Preserve charged calls even if interruption occurs before a lifecycle row completes.
        save(directory/"transport-accounting.json", {"calls": reader.records,
            "input_tokens_reserved": getattr(reader, "reserved_input", None),
            "output_tokens_reserved": getattr(reader, "reserved_output", None)})
        result = report(directory, manifest, {"elapsed_seconds": time.monotonic()-started,
            "state_bytes": sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())})
        # Standard summary conservatively retains global gaps; this track's
        # exact coverage and limitations are explicit in its manifest/steps.
        print(f"formation: {result['rows']}/{len(cases)} scenarios recorded", flush=True)
