"""Versioned data contracts and the one-way annotation/ingestion boundary."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re

from . import VERSION, RUBRIC, PROJECT_VERSION, PROJECT_TRACK

POLICIES = {"inherit", "shared", "isolated"}
OPERATIONS = {
    "remember": ("session", "text"),
    "edit-memory": ("session", "text"),
    "project-policy": ("session", "policy"),
    "replace-source": ("source", "text"),
    "delete-session": ("session",),
}
SOURCE_FIELDS = ("id", "session", "role", "text", "reported_at", "available_at")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def timestamp(value):
    result = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("timestamps require an explicit timezone")
    return result


def sources(scenario):
    return {row["id"]: row for row in scenario["sources"]}


def visible(scenario, question):
    return [r for r in scenario["sources"]
            if r["available_at"] <= question["checkpoint"] and r.get("realm", scenario["realm"]) == scenario["realm"]
            and (r["reported_at"] is None or timestamp(r["reported_at"]) <= timestamp(question["query_time"]))]


def lifecycle(scenario, question):
    return [op for op in scenario["lifecycle"] if op["available_at"] <= question["checkpoint"]
            and timestamp(op["reported_at"]) <= timestamp(question["query_time"])]


def project_evidence(scenario, question):
    """Parent-side evidence ledger at the query checkpoint."""
    rows = {r["id"]: r for r in visible(scenario, question)}
    policies = {r["id"]: r["policy"] for r in scenario["projects"]}
    sessions = {r["id"]: r["project"] for r in scenario["sessions"]}
    for op in lifecycle(scenario, question):
        kind = op["operation"]
        if kind == "project-policy":
            policies[sessions[op["session"]]] = op["policy"]
        elif kind == "replace-source" and op["source"] in rows:
            rows[op["source"]] = dict(rows[op["source"]], text=op["text"])
        elif kind == "delete-session":
            rows = {sid: row for sid, row in rows.items() if row["session"] != op["session"]}
    return rows, policies, sessions


def check_projects(scenario):
    def records(values):
        result = {r["id"]: r for r in values}
        if (len(values) != len(result) or not result or
                any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", key) for key in result)):
            raise ValueError("invalid or duplicate project layout ID")
        return result

    projects, sessions = records(scenario["projects"]), records(scenario["sessions"])
    target = scenario["target"]
    if (target["project"] not in projects or target["chat"] in sessions or
            not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", target["chat"])):
        raise ValueError("target chat must be distinct from every source session")
    if (len(projects) < 2 or any(r["policy"] not in POLICIES or not isinstance(r["name"], str)
                                or not r["name"].strip() for r in projects.values()) or
            {r["project"] for r in sessions.values()} | {target["project"]} != set(projects)):
        raise ValueError("invalid multi-project policy or membership")
    if any(r["session"] not in sessions or r["role"] == "document" for r in scenario["sources"]):
        raise ValueError("multi-project sources must be native chat turns with assigned sessions")
    src = sources(scenario)
    distractor = scenario.get("outside_distractor")
    if distractor is not None and (not isinstance(distractor, str) or distractor.count("{n}") != 1):
        raise ValueError("outside distractor template requires one {n} slot")
    saved, deleted = set(), set()
    for op in scenario["lifecycle"]:
        kind = op["operation"]
        if kind not in OPERATIONS or any(key not in op for key in OPERATIONS[kind]):
            raise ValueError("unsupported native lifecycle operation")
        if type(op["available_at"]) is not int or op["available_at"] < 0:
            raise ValueError("invalid lifecycle checkpoint")
        timestamp(op["reported_at"])
        session = op.get("session")
        if kind == "replace-source":
            row = src.get(op["source"])
            if (not row or row["available_at"] > op["available_at"] or row["session"] in deleted or
                    (row["reported_at"] and timestamp(row["reported_at"]) > timestamp(op["reported_at"]))):
                raise ValueError("replacement must target an available source")
        elif session != target["chat"] and (session not in sessions or session in deleted):
            raise ValueError("lifecycle session is unavailable")
        if "text" in OPERATIONS[kind] and (not isinstance(op["text"], str) or not op["text"].strip()):
            raise ValueError("lifecycle text is required")
        if kind == "project-policy" and op["policy"] not in POLICIES - {"inherit"}:
            raise ValueError("unsupported project policy command")
        if kind == "remember":
            if session in saved or session == target["chat"]:
                raise ValueError("one project memory per source session")
            saved.add(session)
        if kind == "edit-memory" and session not in saved:
            raise ValueError("memory edit requires an earlier save in the session")
        if kind == "delete-session":
            if session == target["chat"]:
                raise ValueError("a fixture cannot delete its target chat")
            deleted.add(session)
    times = [(op["available_at"], timestamp(op["reported_at"])) for op in scenario["lifecycle"]]
    if times != sorted(times) or [t[1] for t in times] != sorted(t[1] for t in times):
        raise ValueError("lifecycle checkpoints and report times must be chronological")


def check_project_question(s, q, rows, policies, sessions):
    grading = q["shared_metrics"]
    if grading["workload"] not in {"local", "mixed"}:
        raise ValueError("invalid shared-memory workload")
    target = s["target"]["project"]
    refs = {ref["source"] for ref in q["support"]}
    for sid in refs:
        owner = sessions[rows[sid]["session"]]
        if owner != target and "isolated" in (policies[owner], policies[target]):
            raise ValueError("gold evidence crosses an isolated project boundary")
    local = set(grading.get("local_support", []))
    if not local <= refs or any(sessions[rows[sid]["session"]] != target for sid in local):
        raise ValueError("local support must be annotated target-project evidence")
    background = set(grading.get("circumstance_sources", []))
    if not background <= refs or any(sessions[rows[sid]["session"]] == target for sid in background):
        raise ValueError("circumstance support must be annotated outside evidence")
    for key in ("withheld_sources", "formation_withheld_sources"):
        if not set(grading.get(key, [])) <= sources(s).keys() - refs:
            raise ValueError("invalid withheld-source annotation")
    for key in ("circumstance_mentions", "irrelevant_mentions", "withheld_canaries", "formation_withheld_canaries"):
        values = grading.get(key, [])
        if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError("metric phrases must be nonempty strings")
    if grading.get("reviewed_record") and not any(op["operation"] == "remember" for op in lifecycle(s, q)):
        raise ValueError("reviewed-record question requires a native save operation")


def validate(data):
    if data.get("schema") not in {VERSION, PROJECT_VERSION} or data.get("rubric") != RUBRIC:
        raise ValueError("unsupported fixture/rubric version; regenerate or explicitly adapt the source")
    multi = data["schema"] == PROJECT_VERSION
    ids, families = set(), {}
    if not data.get("scenarios"):
        raise ValueError("empty dataset")
    for s in data["scenarios"]:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", s["id"]) or s["id"] in ids:
            raise ValueError("invalid or duplicate scenario ID")
        ids.add(s["id"])
        if s["split"] not in {"dev", "heldout", "public"}:
            raise ValueError("invalid split")
        if multi != (s["track"] == PROJECT_TRACK) or (multi and s["split"] == "public"):
            raise ValueError("multi-project fixtures require the fictional v2 track")
        previous = families.setdefault(s["family"], s["split"])
        if previous != s["split"]:
            raise ValueError("template family crosses splits")
        src = sources(s)
        if len(src) != len(s["sources"]):
            raise ValueError("duplicate source IDs")
        for row in src.values():
            if not re.fullmatch(r"[a-zA-Z0-9_.:-]+", row["id"]):
                raise ValueError("invalid source ID")
            if row["role"] not in {"user", "assistant", "document"} or not isinstance(row["text"], str):
                raise ValueError("invalid text source")
            if row["reported_at"] is not None:
                timestamp(row["reported_at"])
            if row.get("event_at"):
                timestamp(row["event_at"])
            if type(row["available_at"]) is not int or row["available_at"] < 0:
                raise ValueError("invalid checkpoint")
            if not row.get("session") or not row.get("authority"):
                raise ValueError("session and source authority required")
        if multi:
            check_projects(s)
        qids = set()
        for q in s["questions"]:
            if q["id"] in qids or (multi and not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", q["id"])):
                raise ValueError("invalid or duplicate question ID")
            qids.add(q["id"])
            timestamp(q["query_time"])
            if q["answerability"] not in {"answerable", "unanswerable", "ambiguous", "conflicting"}:
                raise ValueError("invalid answerability")
            if multi:
                ledger, policies, sessions = project_evidence(s, q)
            else:
                ledger = {r["id"]: r for r in visible(s, q)}
            if (q["answerability"] == "answerable" and not q["evidence_sets"] and
                    not (multi and q["scoring"] == "rubric" and q["shared_metrics"].get("reviewed_record"))):
                raise ValueError("answerable question needs evidence")
            for group in q["evidence_sets"]:
                if not group or not set(group) <= ledger.keys():
                    raise ValueError("missing, unauthorized, or future gold evidence")
            for ref in q["support"]:
                row = ledger.get(ref["source"]) if multi else src.get(ref["source"])
                if not row or row["text"][ref["start"]:ref["end"]] != ref["quote"] or not ref["quote"]:
                    raise ValueError("supporting span is not an exact source substring")
            supported = {r["source"] for r in q["support"]}
            if any(not set(group) <= supported for group in q["evidence_sets"]):
                raise ValueError("evidence set lacks checked spans")
            for fact in q["facts"]:
                if not fact.get("variants") and fact.get("value") is None:
                    raise ValueError("fact requires semantic variants or a structured value")
                if fact.get("precision") not in {"exact", "approximate", "unspecified"}:
                    raise ValueError("invalid precision")
            if q["scoring"] not in {"structured", "rubric"}:
                raise ValueError("invalid scorer")
            if multi:
                check_project_question(s, q, ledger, policies, sessions)
    return {"scenarios": len(ids), "questions": sum(len(s["questions"]) for s in data["scenarios"]),
            "source_turns": sum(len(s["sources"]) for s in data["scenarios"]), "sha256": digest(data)}


def ingestion_payload(scenario, question):
    """Explicit whitelist: no answer labels, questions, flags, ledger, or rubrics."""
    payload = {"id": scenario["id"], "realm": scenario["realm"], "track": scenario["track"],
               "sources": [{key: r[key] for key in SOURCE_FIELDS} for r in visible(scenario, question)]}
    if scenario["track"] == PROJECT_TRACK:
        payload.update(
            schema=PROJECT_VERSION,
            # Scenario IDs can describe the test; use an opaque worker identity.
            id=digest({"realm": scenario["realm"], "target": scenario["target"]["chat"]}),
            projects=[{k: r[k] for k in ("id", "name", "policy")} for r in scenario["projects"]],
            sessions=[{k: r[k] for k in ("id", "project")} for r in scenario["sessions"]],
            target={k: scenario["target"][k] for k in ("chat", "project")},
            lifecycle=[{k: op[k] for k in ("operation", "reported_at", *OPERATIONS[op["operation"]])}
                       for op in lifecycle(scenario, question)],
        )
    return payload


def add_outside_distractors(payload, template, count, query_time):
    """Expand only native source/layout inputs. Project and turn labels are opaque."""
    if not template or not count:
        return payload
    payload = {**payload, **{key: list(payload[key]) for key in ("projects", "sessions", "sources")}}
    occupied = {r["id"] for key in ("projects", "sessions", "sources") for r in payload[key]}
    stamp = min(timestamp(query_time), timestamp("2042-01-14T20:00:00+00:00")).isoformat()
    for n in range(count):
        key = f"load-{n:04d}"
        project, session = "project-" + key, "session-" + key
        if occupied & {key, project, session}:
            raise ValueError("fixture uses a reserved distractor ID")
        payload["projects"].append({"id": project, "name": f"Project {n + 1:04d}", "policy": "inherit"})
        payload["sessions"].append({"id": session, "project": project})
        payload["sources"].append({"id": key, "session": session, "role": "user",
            "reported_at": stamp, "available_at": 0,
            "text": template.replace("{n}", str(n + 1))})
    return payload
