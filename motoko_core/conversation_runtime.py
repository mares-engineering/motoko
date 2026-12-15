"""Conversation recall controls and bounded local source selection."""

from __future__ import annotations

import copy
import json
import pathlib
import re
import sqlite3
import time

from motoko_core.context_limits import MAX_HISTORY_RECEIPTS, source_verification_limits

PROFILE = "general-v1"
MAX_SELECTED_CONVERSATIONS = 8
_INSPECTIONS: dict[str, dict] = {}
_ANSWER_WATCHES: dict[str, object] = {}
_ANSWER_SERVICES: dict[str, tuple] = {}
_IMAGE_WATCHES: dict[str, object] = {}


def enabled(conv: dict) -> bool:
    return conv.get("context_profile") == PROFILE


def selected_conversation_ids(conv: dict, directory=None) -> list[str]:
    current = conv.get("id")
    extra = conv.get("recall_history_sources", [])
    if conv.get("recall_source_group"):
        from motoko_core.source_groups import read_group
        if directory is None:
            raise ValueError("source group resolution requires the current realm directory")
        extra = read_group(directory, conv["recall_source_group"])["members"]
    if not isinstance(extra, list) or len(extra) > MAX_SELECTED_CONVERSATIONS:
        raise ValueError("invalid history source selection")
    result = []
    for cid in [current, *extra]:
        if not isinstance(cid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", cid):
            raise ValueError("history requires exact conversation IDs")
        if cid not in result:
            result.append(cid)
    return result


def make_search(conv: dict, directory: pathlib.Path, *, semantic_candidates=None, query="", budget=None, referenced=None):
    from motoko_core.history_search import HistorySearch, RecallStopped
    from motoko_core.episodic_history import HistoryError, history_read_connection
    from motoko_core.state import FileLockBusy

    requested_ids = selected_conversation_ids(conv, directory)
    from . import chat_projects, chat_directory, sharing
    target = sharing.resolve(directory, conv)
    initial_ids = [cid for cid in requested_ids if cid == conv["id"] or sharing.explicit(directory, target, cid)]
    from .history_search import RecallBudget, MAX_CONVERSATIONS
    project = chat_projects.for_chat(directory, conv)
    coverage = {}
    archives = {cid: directory / (cid + ".json") for cid in initial_ids}

    def admit(candidates, exclude, limit, budget):
        accepted = {}
        for cid in candidates:
            if len(accepted) >= limit:
                break
            if not isinstance(cid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", cid):
                raise RecallStopped("invalid-sibling-id")
            if cid in exclude or cid in accepted:
                continue
            budget.check()
            path = directory / (cid + ".json")
            try:
                with history_read_connection(path, blocking=False) as db:
                    if db is not None:
                        with budget.sql(db):
                            policy = chat_directory.archive_policy(db)
                        if policy and policy[0] == pid:
                            accepted[cid] = path
                            continue
            except (FileLockBusy, HistoryError):
                pass
            coverage.update(incomplete=True, unavailable=True)
        return accepted

    def discover(query, exclude, limit, budget):
        probe = {"checked_members": 0, "candidates": 0}
        try:
            candidates = chat_directory.discover(directory, pid, query, budget, limit, exclude=exclude, coverage=probe)
        except (ValueError, OSError, sqlite3.Error):
            candidates = []
            probe.update(status="directory-unavailable", incomplete=True, unavailable=True)
        coverage["probes"] = coverage.get("probes", 0) + 1
        for flag in ("incomplete", "capped", "unavailable"):
            probe[flag] = bool(probe.get(flag) or coverage.get(flag))
        coverage.update(probe)
        return admit(candidates, exclude, limit, budget)

    def refine(query, active, retained, budget):
        nonlocal last_terms
        terms = frozenset(chat_directory.routing_terms(query))
        if not terms or terms == last_terms:
            return active
        last_terms = terms
        # Reserve slots for explicit sources and evidence already used this turn.
        fixed = {cid: path for cid, path in active.items() if cid in initial_ids or cid in retained}
        limit = MAX_CONVERSATIONS - len(fixed)
        if not limit:
            coverage.update(capped=True, incomplete=True)
            return active
        candidates = discover(query, fixed, limit, budget)
        next_batch = {**fixed, **candidates, **active}
        if len(next_batch) > MAX_CONVERSATIONS:
            coverage.update(capped=True, incomplete=True)
        next_batch = dict(list(next_batch.items())[:MAX_CONVERSATIONS])
        coverage["selected"] = len(next_batch) - len(initial_ids)
        return next_batch

    if project:
        pid = project["id"]
        epoch = chat_directory.project_epoch(directory, pid)
        selection_budget = budget or RecallBudget()
        limit = MAX_CONVERSATIONS - len(archives)
        last_terms = frozenset(chat_directory.routing_terms(query))
        if referenced is not None:
            archives.update(admit(referenced, archives, limit, selection_budget))
        elif query:
            archives.update(discover(query, archives, limit, selection_budget))
        else:
            coverage.update(status="not-searched", incomplete=True)
        coverage["selected"] = len(archives) - len(initial_ids)
    from motoko_core.source_groups import read_group
    initial_group = read_group(directory, conv["recall_source_group"]) if conv.get("recall_source_group") else None
    # Re-evaluate the selection during the request. The model never supplies a
    # path or authorizes another conversation by putting it into a query.
    def authorized(*, budget=None):
        if not enabled(conv):
            return set()
        # A second process may have revoked this profile/source selection.
        # Inspect the constant-size revision, not the snapshot's private text.
        while True:
            if budget is not None:
                budget.check()
            try:
                with history_read_connection(directory / (conv["id"] + ".json"), blocking=False) as db:
                    if db is None:
                        return set()
                    revision = db.execute("SELECT revision FROM state WHERE singleton=1").fetchone()[0]
                    if project:
                        policy = chat_directory.archive_policy(db)
                        if not policy or policy[0] != pid:
                            raise RecallStopped("chat-project-changed")
                break
            except FileLockBusy:
                if budget is None:
                    raise RecallStopped("source-busy") from None
                time.sleep(0.001)
        if revision != conv.get("history_revision"):
            raise RecallStopped("conversation-changed-reload-required")
        try:
            current_group = read_group(directory, conv["recall_source_group"]) if conv.get("recall_source_group") else None
            ids = selected_conversation_ids(conv, directory)
        except (ValueError, OSError):
            raise RecallStopped("source-group-unavailable") from None
        if current_group != initial_group or ids != requested_ids:
            raise RecallStopped("source-group-changed")
        try:
            if sharing.resolve(directory, conv) != target:
                raise RecallStopped("memory-policy-changed")
        except (ValueError, sqlite3.Error, OSError):
            raise RecallStopped("memory-policy-unavailable") from None
        if project:
            try:
                if (chat_directory.project_epoch(directory, pid) != epoch or
                        not chat_projects.same_authority(chat_projects.read(directory, pid), project)):
                    raise RecallStopped("chat-project-changed")
            except (ValueError, OSError, sqlite3.Error):
                raise RecallStopped("chat-project-unavailable") from None
        return set(search.archives)
    def archive_permitted(cid, db):
        if cid == conv["id"]:
            return True
        if cid in initial_ids:
            try:
                return target.permits(sharing.archive(directory, db), explicit=True)
            except (ValueError, sqlite3.Error, OSError):
                return False
        policy = chat_directory.archive_policy(db)
        return bool(project and policy and policy[0] == pid)
    search = HistorySearch(archives, authorized=authorized, semantic_candidates=semantic_candidates,
                           archive_permitted=archive_permitted,
                           project_discovery=refine if project and referenced is None else None)
    search.project_coverage = coverage
    search.initial_ids = tuple(initial_ids)
    search.policy = target
    search.directory = directory
    search.current_id = conv["id"]
    from . import continuity
    search.turn_permitted = lambda cid, row, budget: continuity.permitted_turn(
        directory, conv, row, budget, services=getattr(search, "services", None))
    return search


def _answer_references(sources):
    from motoko_core.history_search import RecallStopped
    references = []
    for source in sources:
        if source.get("kind") == "history-span":
            references.append(source)
        elif source.get("kind") in {"working-note", "working-draft"}:
            refs = source.get("source_refs", [])
            if not isinstance(refs, (list, tuple)):
                raise RecallStopped("invalid-source-receipt-list")
            if len(refs) > MAX_HISTORY_RECEIPTS - len(references):
                raise RecallStopped("source-receipts-exhausted")
            references.extend(refs)
        if len(references) > MAX_HISTORY_RECEIPTS:
            raise RecallStopped("source-receipts-exhausted")
    return references


def verify_answer_sources(conv: dict, sources: list[dict], directory: pathlib.Path, *, cancel_event=None, search=None):
    if not enabled(conv):
        return
    from motoko_core.history_search import RecallBudget, RecallStopped
    budget = RecallBudget(cancel_event=cancel_event, **source_verification_limits())
    references = _answer_references(sources)
    if search is None:
        search = make_search(conv, directory, budget=budget, referenced=[ref.get("conversation_id") for ref in references])
    if not search.scope_token(budget):
        raise RecallStopped("source-or-scope-changed")
    search.verify_sources(references, budget=budget)


class ConversationSourceChanged(RuntimeError):
    pass


def make_base_watch(conv, *, config_directory, source_permitted, model_catalog=None):
    """Watch only configuration and explicitly selected live file inputs.

    Canonical conversation evidence uses its own hashes and source generations.
    Evidence providers retain their own canonical source receipts.
    """
    from motoko_core.source_watch import capture_source_watch, SourceWatchChanged
    config_directory = pathlib.Path(config_directory).absolute()
    paths = [config_directory / "config.json", config_directory / "allowdirs",
             config_directory / "personality.md", pathlib.Path(model_catalog) if model_catalog is not None
             else config_directory / "local-models.json"]
    items = conv.get("context_items", [])
    if not isinstance(items, list) or len(items) > 32:
        raise ConversationSourceChanged("conversation context attachment budget exceeded")
    try:
        initial = capture_source_watch(paths, allow_missing=True)
        for item in items:
            if isinstance(item, dict) and item.get("kind") == "file":
                path = pathlib.Path(str(item.get("path", ""))).expanduser().absolute()
                if source_permitted(path):
                    paths.append(path)
        watch = capture_source_watch(paths, allow_missing=True)
        initial.verify()
        return watch
    except (SourceWatchChanged, ValueError):
        raise ConversationSourceChanged("conversation base context changed or became unavailable") from None


def remember_answer_watch(conv, watch):
    cid = str(conv.get("id", ""))
    _ANSWER_WATCHES.pop(cid, None)
    _ANSWER_WATCHES[cid] = watch
    while len(_ANSWER_WATCHES) > 8:
        _ANSWER_WATCHES.pop(next(iter(_ANSWER_WATCHES)))


def remember_image_watch(conv, watch):
    cid = str(conv.get("id", ""))
    _IMAGE_WATCHES.pop(cid, None)
    _IMAGE_WATCHES[cid] = watch
    while len(_IMAGE_WATCHES) > 8:
        _IMAGE_WATCHES.pop(next(iter(_IMAGE_WATCHES)))


def remember_answer_services(conv, services, budget, *, token=None):
    cid = str(conv.get("id", ""))
    _ANSWER_SERVICES.pop(cid, None)
    if services is None:
        return
    _ANSWER_SERVICES[cid] = (services, services.scope_token(budget) if token is None else token)
    while len(_ANSWER_SERVICES) > 8:
        _ANSWER_SERVICES.pop(next(iter(_ANSWER_SERVICES)))


def check_answer_watch(watch):
    if watch is None:
        return
    from motoko_core.source_watch import SourceWatchChanged
    try:
        watch.verify()
    except SourceWatchChanged:
        raise ConversationSourceChanged("conversation base context changed during this answer; reload before retrying") from None


def answer_guard(conv: dict, sources: list[dict], directory: pathlib.Path, *, cancel_event=None):
    """Recheck source generations during streaming and receipts before publication."""
    image_watch = _IMAGE_WATCHES.get(str(conv.get("id", "")))
    check_answer_watch(image_watch)
    if not enabled(conv):
        return (lambda **kwargs: check_answer_watch(image_watch)) if image_watch else None
    from motoko_core.history_search import RecallBudget, RecallStopped
    watch = _ANSWER_WATCHES.get(str(conv.get("id", "")))
    evidence = _ANSWER_SERVICES.get(str(conv.get("id", "")))

    def verify_evidence(current_cancel, *, receipts=False):
        from . import continuity
        budget = (RecallBudget(cancel_event=current_cancel, **source_verification_limits()) if receipts
                  else RecallBudget(max_seconds=2, max_vm_steps=500000, cancel_event=current_cancel))
        for item in continuity.dependencies(sources):
            continuity.verify_dependency(directory, conv, item, budget)
        if evidence is None:
            if (any(source.get("provider") for source in sources)
                    or any(dep.get("provider") in ("memory", "documents")
                           for source in sources for dep in source.get("evidence_dependencies", []))):
                raise RecallStopped("evidence-services-unavailable")
            return
        services, scope = evidence
        services.verify_scope(scope, budget)
        if receipts:
            services.verify_sources([source for source in sources if source.get("provider")], budget)
            for source in sources:
                if source.get("kind") in {"working-draft", "history-span", "retained-context"}:
                    for item in source.get("evidence_dependencies", []):
                        if item.get("provider") != "continuity":
                            services.verify_dependencies([item], budget)
    check_answer_watch(watch)
    try:
        selection_budget = RecallBudget(cancel_event=cancel_event, **source_verification_limits())
        references = _answer_references(sources)
        search = make_search(conv, directory, budget=selection_budget,
                             referenced=[source.get("conversation_id") for source in references])
        verify_answer_sources(conv, sources, directory, cancel_event=cancel_event, search=search)
        verify_evidence(cancel_event, receipts=True)
        token = search.scope_token(RecallBudget(max_seconds=2, cancel_event=cancel_event))
    except RecallStopped as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("__motoko_stopped__") from None
        raise ConversationSourceChanged("historical sources unavailable; retry after reviewing /recall status: " + exc.reason) from None
    checked = time.monotonic()
    def check(*, force=False, allow_cancelled=False):
        nonlocal checked
        if not force and time.monotonic() - checked < 0.25:
            return
        current_cancel = None if allow_cancelled else cancel_event
        check_answer_watch(image_watch)
        check_answer_watch(watch)
        try:
            search.verify(token, RecallBudget(max_seconds=2, cancel_event=current_cancel))
            verify_evidence(current_cancel, receipts=force)
            if force:
                verify_answer_sources(conv, sources, directory, cancel_event=current_cancel, search=search)
        except RecallStopped as exc:
            if not allow_cancelled and cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("__motoko_stopped__") from None
            raise ConversationSourceChanged("historical sources changed during this answer; retry after reloading: " + exc.reason) from None
        checked = time.monotonic()
    return check


def remember_inspection(conv: dict, result: dict, *, directory, retained=()) -> None:
    from . import sharing, continuity
    cid = str(conv.get("id", ""))
    _INSPECTIONS.pop(cid, None)
    # A planner query may echo evidence that is no longer in the final prompt.
    # Keep guards private and never persist or export them as plan diagnostics.
    refs = continuity.dependencies([*retained, *result.get("sources", [])])
    policy = sharing.resolve(directory, conv)
    plan = result.get("plan", [])
    if result.get("status") in {"retained-evidence-withheld", "memory-policy-changed"} or len(refs) > 32:
        plan, refs = [], []
    _INSPECTIONS[cid] = (directory, policy, copy.deepcopy(refs), {"plan": copy.deepcopy(plan),
                         "diagnostics": copy.deepcopy(result.get("diagnostics", {}))})
    while len(_INSPECTIONS) > 8:
        _INSPECTIONS.pop(next(iter(_INSPECTIONS)))


def forget_inspection(conversation_id: str) -> None:
    # Plans are never reused as model context or persisted as global telemetry.
    # Drop plans for all sources when a conversation is deleted: a cross-source
    # query can mention the removed source even without a receipt in its plan.
    _INSPECTIONS.clear()
    _ANSWER_WATCHES.clear()
    _ANSWER_SERVICES.clear()
    _IMAGE_WATCHES.clear()


def inspect_last_plan(conv: dict, directory=None) -> dict:
    from . import sharing, continuity
    entry = _INSPECTIONS.get(str(conv.get("id", "")))
    if not entry:
        return {"plan": [], "diagnostics": {"status": "no-plan-in-this-process"}}
    origin, policy, refs, report = entry
    directory = origin if directory is None else directory
    try:
        if origin == directory and sharing.resolve(directory, conv) == policy:
            budget = continuity.RecallBudget(max_seconds=2)
            for ref in refs:
                continuity.verify_dependency(directory, conv, ref, budget)
            return copy.deepcopy(report)
    except continuity.UNAVAILABLE:
        pass
    return {"plan": [], "diagnostics": {"status": "plan-sources-unavailable"}}


def fresh_window(conv: dict, *, path: pathlib.Path, updated: str, keep_messages: int = 8) -> None:
    from motoko_core.episodic_history import save_history_snapshot

    if not enabled(conv):
        raise ValueError("enable general conversation recall before starting a fresh window")
    if not 0 <= keep_messages <= 12:
        raise ValueError("fresh window retains between zero and twelve recent messages")
    # The archive transaction retains raw turns and typed notes. A fresh context
    # deliberately needs no summarizer or model-specific backend operation.
    save_history_snapshot(conv, path, updated=updated, rollover={
        "reason": "fresh-context", "summary": "", "summary_artifact": {},
        "retained_message_count": keep_messages,
    })


def maintain_selected_history(conv: dict, directory: pathlib.Path, *, cancel_event=None) -> list[str]:
    if not enabled(conv):
        return []
    from motoko_core.history_search import RecallBudget, RecallStopped, maintain_history_search
    from motoko_core.history_passage_maintenance import maintain as maintain_passages
    from motoko_core.conversation_revisions import maintain_revision

    ids = selected_conversation_ids(conv, directory)
    # Round-robin is bounded by the explicit selection, not the realm's lifetime
    # conversation count. The cursor is part of existing durable active state.
    cursor = int(conv.get("recall_history_cursor", 0)) % len(ids)
    cid = ids[cursor]
    budget = RecallBudget(max_seconds=1.0, max_vm_steps=500000, cancel_event=cancel_event)
    path = directory / (cid + ".json")
    progress = maintain_history_search(path, page_size=128, budget=budget)
    try:
        progress["passages"] = maintain_passages(path, budget, max_bytes=8192, max_records=32)
    except RecallStopped as exc:
        if exc.reason == "cancelled":
            raise
        progress["passages"] = {"complete": False, "reason": exc.reason}
    try:
        progress["source_revision"] = maintain_revision(path, budget, max_bytes=16384, max_rows=8)
    except RecallStopped as exc:
        if exc.reason == "cancelled":
            raise
        progress["source_revision"] = {"ready": False, "reason": exc.reason}
    conv["recall_history_cursor"] = (cursor + 1) % len(ids)
    return ["history search: " + json.dumps(progress, sort_keys=True)]


def command_text(conv: dict, body: str, *, directory: pathlib.Path, save, now,
                 source_lock, model_call=None, cancel_event=None, evidence_factory=None) -> str:
    """Run an explicit operator command on the foreground worker lane."""
    from motoko_core.history_search import RecallBudget, status as history_search_status
    from motoko_core.conversation_context import (
        add_working_note, prepare_conversation_context, remove_working_note,
        render_working_notes, update_working_note,
    )

    parts = body.strip().split(maxsplit=1)
    action = parts[0] if parts else "status"
    value = parts[1] if len(parts) == 2 else ""
    from . import sharing

    def require_selection(ids):
        target = sharing.resolve(directory, conv)
        if any(cid != conv["id"] and not sharing.explicit(directory, target, cid) for cid in ids):
            raise ValueError("history selection excluded by memory policy")
    if action in {"on", "off"}:
        if value:
            raise ValueError("usage: /recall on|off")
        if action == "off" and "chat_project_id" in conv:
            raise ValueError("remove the conversation from its named project before enabling legacy")
        conv["context_profile"] = PROFILE if action == "on" else "legacy"
        conv["conversation_engine_version"] = 1
        if action == "on":
            conv.setdefault("recall_mode", "auto")
        else:
            forget_inspection(str(conv.get("id", "")))
        save(conv)
        return "conversation engine: " + ("general" if action == "on" else "legacy")
    if action == "status":
        try:
            selected = selected_conversation_ids(conv, directory)
            scope_status = "selected"
        except ValueError:
            selected, scope_status = [], "source-group-unavailable; clear or select an existing group"
        budget = RecallBudget(max_seconds=2, cancel_event=cancel_event)
        services = evidence_factory(budget) if evidence_factory else None
        project_status = {}
        if conv.get("chat_project_id"):
            from . import chat_projects, chat_directory
            project = chat_projects.for_chat(directory, conv)
            project_status["chat_project"] = {"id": project["id"], "name": project["name"],
                "revision": project["revision"], "sibling_history": chat_directory.routing_status(
                    directory, project["id"], conv["id"], budget)}
        status = sharing.describe(directory, conv)
        if status["receives"]:
            from .continuity import coverage
            status["coverage"] = coverage(directory, budget)
        return json.dumps({"profile": conv.get("context_profile", "default"),
            "sharing": status,
            "recall_mode": conv.get("recall_mode", "auto"),
            "semantic_history": bool(conv.get("recall_semantic_history", False)),
            "source_group": conv.get("recall_source_group"),
            "sources": selected, "source_selection_status": scope_status, **project_status,
            "evidence_services": services.describe_scope(budget) if services else {},
            "history": history_search_status(directory / (str(conv["id"]) + ".json")),
            "maintenance": conv.get("recall_maintenance", {}),
            "last_recall": conv.get("recall_diagnostics", {})}, indent=2)
    if not enabled(conv):
        raise ValueError("enable this conversation with /recall on first")
    if action == "outside":
        if value not in {"auto", "off"}:
            raise ValueError("usage: /recall outside auto|off")
        with source_lock():
            conv["recall_outside"] = value
            save(conv)
        forget_inspection(conv["id"])
        return "Outside recall " + value + ". This affects consumption only."
    if action == "mode":
        if value not in {"auto", "planner", "tools", "off"}:
            raise ValueError("usage: /recall mode auto|planner|tools|off")
        conv["recall_mode"] = value
        save(conv)
        return "recall mode: " + value
    if action == "semantic":
        if value not in {"on", "off"}:
            raise ValueError("usage: /recall semantic on|off")
        conv["recall_semantic_history"] = value == "on"
        forget_inspection(str(conv["id"]))
        save(conv)
        return ("semantic history: on; selected chats will be embedded in visible background work"
                if value == "on" else "semantic history: off; lexical history search remains available")
    if action == "groups":
        from motoko_core.source_groups import read_group, save_group, delete_group, list_groups
        from motoko_core.episodic_history import history_status
        args = value.split()
        verb = args[0] if args else "list"
        if verb == "list" and len(args) <= 1:
            return json.dumps({"groups": list_groups(directory), "selected": conv.get("recall_source_group")}, indent=2)
        if verb == "show" and len(args) == 2:
            return json.dumps(read_group(directory, args[1]), indent=2)
        if verb == "save" and 3 <= len(args) <= 10:
            with source_lock():
                for cid in args[2:]:
                    from motoko_core.source_groups import validate_name
                    validate_name(cid)
                    if history_status(directory / (cid + ".json")).get("status") != "ready":
                        raise ValueError("selected conversation is unavailable: " + cid)
                group = save_group(directory, args[1], args[2:])
            forget_inspection(str(conv["id"]))
            return json.dumps(group, indent=2)
        if verb == "use" and len(args) == 2:
            group = read_group(directory, args[1])
            require_selection(group["members"])
            conv["recall_source_group"] = group["name"]
            conv["recall_history_sources"] = []
            forget_inspection(str(conv["id"]))
            save(conv)
            return "history source group: " + group["name"]
        if verb == "clear" and len(args) == 1:
            conv.pop("recall_source_group", None)
            conv["recall_history_sources"] = []
            forget_inspection(str(conv["id"]))
            save(conv)
            return ("explicit history selection cleared; project sibling recall remains available"
                    if conv.get("chat_project_id") else "history sources: current conversation only")
        if verb == "delete" and len(args) == 2:
            with source_lock():
                removed = delete_group(directory, args[1])
            forget_inspection(str(conv["id"]))
            return "source group deleted" if removed else "source group not found"
        raise ValueError("usage: /recall groups list|show NAME|save NAME ID...|use NAME|clear|delete NAME")
    if action == "sources":
        proposed = dict(conv, recall_history_sources=value.split(), recall_source_group=None)
        ids = selected_conversation_ids(proposed, directory)
        # Query metadata through the archive API; do not glob/load every saved
        # conversation to resolve a fuzzy selector.
        from motoko_core.episodic_history import history_status
        for cid in ids:
            if history_status(directory / (cid + ".json")).get("status") != "ready":
                raise ValueError("selected conversation is unavailable: " + cid)
        require_selection(ids)
        conv["recall_history_sources"] = [cid for cid in ids if cid != conv["id"]]
        conv.pop("recall_source_group", None)
        forget_inspection(str(conv["id"]))
        save(conv)
        return "history sources: " + ", ".join(ids)
    if action == "fresh":
        if value:
            raise ValueError("usage: /recall fresh")
        with source_lock():
            fresh_window(conv, path=directory / (conv["id"] + ".json"), updated=now())
        return "started a fresh context window; raw history and working notes retained"
    if action == "plan":
        if value:
            raise ValueError("usage: /recall plan (inspect the last recall plan)")
        return json.dumps(inspect_last_plan(conv, directory), ensure_ascii=False, indent=2)
    if action == "index":
        if value:
            raise ValueError("usage: /recall index (one bounded maintenance step)")
        report = "\n".join(maintain_selected_history(conv, directory, cancel_event=cancel_event))
        save(conv)
        return report
    budget = RecallBudget(max_seconds=30, max_vm_steps=2000000, cancel_event=cancel_event)
    search = make_search(conv, directory, query=value if action in {"preview", "search"} else "", budget=budget)
    if action in {"read", "neighbors"}:
        args = value.split()
        if not args or len(args) > (3 if action == "read" else 2):
            raise ValueError("usage: /recall read MESSAGE_ID [START END] or /recall neighbors MESSAGE_ID [RADIUS]")
        if action == "read":
            if len(args) == 2:
                raise ValueError("supply both START and END for an exact span")
            result = search.read(conv["id"], args[0], budget=budget,
                start=int(args[1]) if len(args) == 3 else 0,
                end=int(args[2]) if len(args) == 3 else None)
        else:
            result = search.expand(conv["id"], args[0], budget=budget,
                                   radius=int(args[1]) if len(args) == 2 else 1)
        return json.dumps(result, ensure_ascii=False, indent=2)
    if action in {"preview", "search"}:
        if not value:
            raise ValueError("usage: /recall preview QUESTION")
        result = prepare_conversation_context(conv, value, search, model_call=None,
            mode="off", budget=budget, preview=True,
            recent_messages=conv.get("messages", [])[-8:], summary_hint=conv.get("summary", ""),
            evidence_services=evidence_factory(budget) if evidence_factory else None)
        return json.dumps(result, ensure_ascii=False, indent=2)
    if action == "notes":
        if value:
            raise ValueError("usage: /recall notes")
        rendered = render_working_notes(conv, search, budget=budget,
                                       evidence_services=evidence_factory(budget) if evidence_factory else None)
        return json.dumps({"notes": conv.get("working_notes", {}), "current": rendered},
                          ensure_ascii=False, indent=2)
    if action in {"note", "update-note"}:
        if len(value.encode("utf-8")) > 16000:
            raise ValueError("working note command exceeds the input budget")
        data = json.loads(value)
        if not isinstance(data, dict):
            raise ValueError("working note requires a JSON object")
        # An operator types this command; a planner cannot dispatch it.
        forbidden = {"reviewed", "search", "budget", "conv"}.intersection(data)
        if forbidden:
            raise ValueError("working note contains reserved fields")
        if action == "note":
            note = add_working_note(conv, search=search, budget=budget, reviewed=True, **data)
        else:
            note_id = data.pop("note_id")
            note = update_working_note(conv, note_id, search=search, budget=budget, reviewed=True, **data)
        save(conv)
        return json.dumps(note, ensure_ascii=False, indent=2)
    if action == "remove-note":
        if not value or " " in value:
            raise ValueError("usage: /recall remove-note NOTE_ID")
        removed = remove_working_note(conv, value)
        save(conv)
        return "working note removed" if removed else "working note not found"
    raise ValueError("usage: /recall on|off|status|mode|outside|semantic|sources|groups|fresh|plan|index|preview|read|neighbors|notes|note|update-note|remove-note")
