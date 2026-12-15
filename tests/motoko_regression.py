#!/usr/bin/env python3
"""Stdlib-only Motoko regression tests."""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import pty
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock
from unittest.mock import patch


SOURCE = pathlib.Path(os.environ.get("MOTOKO_SOURCE", "motoko"))
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from motoko_core import slot_cache as slot_cache_core
from motoko_core.artifact_lifecycle import (
    cleanup_superseded_index_candidates as cleanup_superseded_index_candidates_core,
    collect_source_lifecycle_artifact_records as collect_source_lifecycle_artifact_records_core,
    conversation_artifact_cleanup_report as conversation_artifact_cleanup_report_core,
    conversation_delete_json_dir_specs as conversation_delete_json_dir_specs_core,
    conversation_delete_json_file_specs as conversation_delete_json_file_specs_core,
    conversation_delete_jsonl_specs as conversation_delete_jsonl_specs_core,
    conversation_delete_report_template as conversation_delete_report_template_core,
    delete_index_snapshot_artifacts as delete_index_snapshot_artifacts_core,
    delete_json_artifacts_referencing_index as delete_json_artifacts_referencing_index_core,
    dependency_json_artifact_specs as dependency_json_artifact_specs_core,
    derived_delete_report_labels as derived_delete_report_labels_core,
    format_source_lifecycle_report as format_source_lifecycle_report_core,
    index_snapshot_delete_file_specs as index_snapshot_delete_file_specs_core,
    index_snapshot_delete_specs as index_snapshot_delete_specs_core,
    index_artifact_dependency_counts as index_artifact_dependency_counts_core,
    index_file_path_keys as index_file_path_keys_core,
    index_source_lifecycle_scan as index_source_lifecycle_scan_core,
    index_storage_cleanup_sections as index_storage_cleanup_sections_core,
    json_matching_source_paths as json_matching_source_paths_core,
    json_paths_referencing_index as json_paths_referencing_index_core,
    json_references_index as json_references_index_core,
    resolve_artifact_lifecycle_specs as resolve_artifact_lifecycle_specs_core,
    source_artifact_record as source_artifact_record_core,
    source_lifecycle_affected_paths as source_lifecycle_affected_paths_core,
    source_lifecycle_path_variants as source_lifecycle_path_variants_core,
    source_lifecycle_paths_by_status as source_lifecycle_paths_by_status_core,
    source_lifecycle_json_dir_specs as source_lifecycle_json_dir_specs_core,
    source_lifecycle_json_file_specs as source_lifecycle_json_file_specs_core,
    source_lifecycle_jsonl_specs as source_lifecycle_jsonl_specs_core,
    source_lifecycle_plan_summary as source_lifecycle_plan_summary_core,
    source_lifecycle_replacement_readiness as source_lifecycle_replacement_readiness_core,
    source_lifecycle_report as build_source_lifecycle_report,
    source_lifecycle_report_from_index as source_lifecycle_report_from_index_core,
    source_lifecycle_storage_plan_summaries_from_indexes as source_lifecycle_storage_plan_summaries_from_indexes_core,
    source_lifecycle_storage_plan_summary_from_index as source_lifecycle_storage_plan_summary_from_index_core,
    superseded_stale_index_candidates as superseded_stale_index_candidates_core,
)
from motoko_core.evals import worker_model_eval_fixtures as worker_model_eval_fixtures_core
from motoko_core.index_storage import (
    duplicate_reference_target_report as duplicate_reference_target_report_core,
    index_storage_audit as index_storage_audit_core,
    index_storage_audit_report as index_storage_audit_report_core,
    index_storage_orphan_chunk_files as index_storage_orphan_chunk_files_core,
    index_storage_scan_record as index_storage_scan_record_core,
    index_storage_scan_records as index_storage_scan_records_core,
)
from motoko_core.memory import memory_rows_without_conversation as memory_rows_without_conversation_core
from motoko_core.skill_curator import (
    curator_skill_suggestion_candidates as curator_skill_suggestion_candidates_core,
    format_skill_curator_report as format_skill_curator_report_core,
    skill_curator_feedback_matches as skill_curator_feedback_matches_core,
)
from motoko_core.vector_store import (
    collect_embedding_vector_candidates as collect_embedding_vector_candidates_core,
    collect_reusable_embedding_vector_rows as collect_reusable_embedding_vector_rows_core,
    embedding_candidate_batches as embedding_candidate_batches_core,
    embedding_completed_vector_rows as embedding_completed_vector_rows_core,
    embedding_vector_elapsed_seconds as embedding_vector_elapsed_seconds_core,
    embedding_vector_eta_seconds as embedding_vector_eta_seconds_core,
    embedding_pending_batches as embedding_pending_batches_core,
    embedding_refresh_mode as embedding_refresh_mode_core,
    embedding_rows_vector_dims as embedding_rows_vector_dims_core,
    embedding_vector_reuse_state as embedding_vector_reuse_state_core,
    embedding_vector_checkpoint_rows as embedding_vector_checkpoint_rows_core,
    embedding_vector_progress_record as embedding_vector_progress_record_core,
    embedding_vector_progress_id as embedding_vector_progress_id_core,
    embedding_vector_progress_key as embedding_vector_progress_key_core,
    embedding_vector_progress_matches as embedding_vector_progress_matches_core,
    embedding_vector_route_identity as embedding_vector_route_identity_core,
    embedding_vector_row_from_vector as embedding_vector_row_from_vector_core,
    embedding_vector_rows_by_id as embedding_vector_rows_by_id_core,
    embedding_vector_store_record as embedding_vector_store_record_core,
    format_safe_vector_progress_row as format_safe_vector_progress_row_core,
    format_vector_progress_phase as format_vector_progress_phase_core,
    lexical_sparse_vector as lexical_sparse_vector_core,
    reusable_embedding_vector_row as reusable_embedding_vector_row_core,
    vector_plan_readiness_gates as vector_plan_readiness_gates_core,
    vector_plan_row_plans as vector_plan_row_plans_core,
    vector_query_rank_rows as vector_query_rank_rows_core,
)


def load_motoko():
    loader = importlib.machinery.SourceFileLoader("motoko", str(SOURCE))
    spec = importlib.util.spec_from_loader("motoko", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@contextlib.contextmanager
def isolated_state():
    old_state = os.environ.get("MOTOKO_STATE_HOME")
    old_config = os.environ.get("MOTOKO_CONFIG_HOME")
    old_alias_color = os.environ.get("MOTOKO_ALIAS_COLOR")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MOTOKO_STATE_HOME"] = str(pathlib.Path(tmp) / "state")
        os.environ["MOTOKO_CONFIG_HOME"] = str(pathlib.Path(tmp) / "config")
        os.environ.pop("MOTOKO_ALIAS_COLOR", None)
        try:
            yield pathlib.Path(tmp)
        finally:
            if old_state is None:
                os.environ.pop("MOTOKO_STATE_HOME", None)
            else:
                os.environ["MOTOKO_STATE_HOME"] = old_state
            if old_config is None:
                os.environ.pop("MOTOKO_CONFIG_HOME", None)
            else:
                os.environ["MOTOKO_CONFIG_HOME"] = old_config
            if old_alias_color is None:
                os.environ.pop("MOTOKO_ALIAS_COLOR", None)
            else:
                os.environ["MOTOKO_ALIAS_COLOR"] = old_alias_color


def write_conversation(m, conv):
    m.atomic_write(m.conversation_path(conv["id"]), json.dumps(conv, ensure_ascii=False) + "\n")


def seed_memory_proposals(m, conv):
    """Run the real working-state queue with synthetic evidence and a fixed response."""
    from motoko_core import working_state
    from motoko_core.conversation_runtime import make_search
    conv["messages"] = [{"role": "user", "content": "For the picnic, bring tea and meet on Friday."}]
    working_state.enqueue(conv)
    m.save_conversation(conv)
    mid = conv["messages"][0]["message_id"]
    response = {"drafts": [], "proposals": [
        {"kind": "preference", "text": "Tea for picnics.", "message_ids": [mid]},
        {"kind": "decision", "text": "Meet on Friday.", "message_ids": [mid]}]}
    report = working_state.maintain(conv, load=m.load_conversation_exact, save=m.save_conversation,
        source_lock=m.memory_source_mutation_lock, search_factory=lambda c: make_search(c, m.conversations_dir()),
        model_call=lambda **kwargs: response)
    assert report["status"] == "completed", report


def current_index_fixture(m, index, *, persist=False):
    """Declare synthetic inputs as current ingestion for non-migration tests.

    Legacy/security fixtures deliberately do not use this helper. Most retrieval
    tests fabricate post-ingestion records and exercise no real source reads.
    """
    root = index.setdefault("root", "/synthetic/test-documents")
    policy = index.get("selection_policy") or m.document_selection_policy(pathlib.Path(root), index.get("glob"))
    index["selection_policy"] = {**policy, "source_boundary": m.SOURCE_BOUNDARY_VERSION}
    for item in index.get("files", []):
        item["source_boundary"] = m.SOURCE_BOUNDARY_VERSION
        item["source_root"] = root
    if persist:
        m.atomic_write(m.index_path(index["id"]), json.dumps(index) + "\n")
    return index


def test_atomic_write_uses_unique_temp_paths_under_concurrency(m):
    with isolated_state():
        path = m.vector_progress_path("embedding-race")
        barrier = threading.Barrier(8)
        lock = threading.Lock()
        errors: list[str] = []
        temp_names: list[str] = []
        original_named_temporary_file = m.atomic_write.__globals__["tempfile"].NamedTemporaryFile

        def patched_named_temporary_file(*args, **kwargs):
            context = original_named_temporary_file(*args, **kwargs)

            class BarrierWriter:
                def __enter__(self):
                    fh = context.__enter__()
                    with lock:
                        temp_names.append(fh.name)

                    class FileProxy:
                        name = fh.name

                        def write(self, text):
                            result = fh.write(text)
                            barrier.wait(timeout=5)
                            return result

                        def __getattr__(self, name):
                            return getattr(fh, name)

                    return FileProxy()

                def __exit__(self, *exc_info):
                    return context.__exit__(*exc_info)

            return BarrierWriter()

        def writer(worker: int) -> None:
            try:
                m.atomic_write(path, json.dumps({"worker": worker}, ensure_ascii=False) + "\n")
            except BaseException as exc:  # pragma: no cover - assertion reports thread failures.
                with lock:
                    errors.append(f"{type(exc).__name__}: {exc}")

        m.atomic_write.__globals__["tempfile"].NamedTemporaryFile = patched_named_temporary_file
        try:
            threads = [threading.Thread(target=writer, args=(idx,)) for idx in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
            stuck = [thread.name for thread in threads if thread.is_alive()]
        finally:
            m.atomic_write.__globals__["tempfile"].NamedTemporaryFile = original_named_temporary_file

        assert stuck == []
        assert errors == []
        assert len(temp_names) == 8
        assert len(set(temp_names)) == 8
        data = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(data.get("worker"), int)
        leftovers = list(path.parent.glob(f".{path.name}.*.tmp")) + list(path.parent.glob(f"{path.name}.tmp"))
        assert leftovers == []


def test_atomic_write_retries_when_temp_disappears_before_replace(m):
    with isolated_state():
        path = m.vector_progress_path("embedding-missing-temp")
        original_named_temporary_file = m.atomic_write.__globals__["tempfile"].NamedTemporaryFile
        calls = {"count": 0}
        removed: list[str] = []

        def patched_named_temporary_file(*args, **kwargs):
            context = original_named_temporary_file(*args, **kwargs)

            class RemovingWriter:
                def __enter__(self):
                    self.fh = context.__enter__()
                    self.remove_after_close = calls["count"] == 0
                    return self.fh

                def __exit__(self, *exc_info):
                    result = context.__exit__(*exc_info)
                    if self.remove_after_close:
                        pathlib.Path(self.fh.name).unlink()
                        removed.append(self.fh.name)
                    calls["count"] += 1
                    return result

            return RemovingWriter()

        m.atomic_write.__globals__["tempfile"].NamedTemporaryFile = patched_named_temporary_file
        try:
            m.atomic_write(path, json.dumps({"ok": True}, ensure_ascii=False) + "\n")
        finally:
            m.atomic_write.__globals__["tempfile"].NamedTemporaryFile = original_named_temporary_file

        assert calls["count"] == 2
        assert len(removed) == 1
        assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}
        leftovers = list(path.parent.glob(f".{path.name}.*.tmp")) + list(path.parent.glob(f"{path.name}.tmp"))
        assert leftovers == []


def test_recent_conversation_lanes(m):
    with isolated_state():
        current = m.new_conversation("Current")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        current["context_profile"] = "legacy"
        current["id"] = "current"
        current["updated"] = "2026-05-17T10:00:00+00:00"
        current["messages"] = [{"role": "user", "content": "What did I say about fixture lantern?"}]
        write_conversation(m, current)

        recent = m.new_conversation("Recent unrelated")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        recent["context_profile"] = "legacy"
        recent["id"] = "recent"
        recent["updated"] = "2026-05-17T09:59:00+00:00"
        recent["messages"] = [{"role": "user", "content": "I bought coffee."}]
        write_conversation(m, recent)

        relevant = m.new_conversation("Older relevant")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        relevant["context_profile"] = "legacy"
        relevant["id"] = "relevant"
        relevant["updated"] = "2026-05-17T08:00:00+00:00"
        relevant["messages"] = [{"role": "user", "content": "The codename is fixture lantern."}]
        write_conversation(m, relevant)

        other_project = m.new_conversation("Other project relevant")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        other_project["context_profile"] = "legacy"
        other_project["id"] = "other-project"
        other_project["project"] = {"kind": "git", "root": "/tmp/not-this-project"}
        other_project["updated"] = "2026-05-17T09:58:00+00:00"
        other_project["messages"] = [{"role": "user", "content": "The codename is fixture lantern."}]
        write_conversation(m, other_project)

        selected = m.ranked_recent_conversations(current, "fixture lantern")
        by_id = {row["id"]: row for row in selected}
        assert "recent" in by_id
        assert "recent" in by_id["recent"]["_selection_reasons"]
        assert "relevant" in by_id
        assert "relevant" in by_id["relevant"]["_selection_reasons"]
        assert "other-project" not in by_id

        text, sources = m.render_recent_conversations_with_sources(current, "fixture lantern")
        assert "fixture lantern" in text
        assert any("relevant" in source.get("selection", []) for source in sources)


def test_conversation_recall_config_expands_saved_lanes_and_snippets(m):
    with isolated_state():
        config = m.load_config()
        config["conversation_recall"] = {
            "recent_conversations": 3,
            "relevant_conversations": 3,
            "conversation_messages": 1,
            "matched_snippets": 1,
            "snippet_chars": 140,
            "max_chars": 5000,
        }
        m.save_config(config)

        current = m.new_conversation("Current")
        current["id"] = "current"
        current["updated"] = "2026-05-17T10:00:00+00:00"
        current["messages"] = [{"role": "user", "content": "Find fixture lantern and copper bridge notes."}]
        write_conversation(m, current)

        for idx in range(4):
            recent = m.new_conversation(f"Recent {idx}")
            recent["id"] = f"recent-{idx}"
            recent["updated"] = f"2026-05-17T09:5{idx}:00+00:00"
            recent["messages"] = [{"role": "user", "content": f"Routine note {idx}."}]
            write_conversation(m, recent)

        for idx, phrase in enumerate(["fixture lantern", "copper bridge", "fixture lantern copper bridge"], 1):
            relevant = m.new_conversation(f"Relevant {idx}")
            relevant["id"] = f"relevant-{idx}"
            relevant["updated"] = f"2026-05-17T08:0{idx}:00+00:00"
            relevant["messages"] = [{"role": "user", "content": f"The project phrase is {phrase}."}]
            write_conversation(m, relevant)

        selected = m.ranked_recent_conversations(current, "fixture lantern copper bridge")
        assert len(selected) == 6
        assert sum("recent" in row.get("_selection_reasons", []) for row in selected) == 3
        assert sum("relevant" in row.get("_selection_reasons", []) for row in selected) == 3
        assert any(row.get("_matched_snippets") for row in selected)

        text, sources = m.render_recent_conversations_with_sources(current, "fixture lantern copper bridge")
        assert "matched snippets:" in text
        assert "fixture lantern copper bridge" in text
        assert len(sources) == 6
        assert "conversation recall: current auto msg(s)" in m.format_status(current)


def test_current_conversation_recall_config_controls_model_history(m):
    with isolated_state():
        config = m.load_config()
        config["conversation_recall"] = {
            "current_messages": "all",
            "current_max_chars": 26,
        }
        m.save_config(config)

        conv = m.new_conversation("Current")
        conv["messages"] = [
            {"role": "user", "content": "older message outside budget"},
            {"role": "assistant", "content": "middle message outside budget"},
            {"role": "user", "content": "latest message"},
        ]

        selected = m.current_conversation_messages_for_model(conv)
        assert [row["content"] for row in selected] == ["latest message"]

        config = m.load_config()
        config["conversation_recall"]["current_max_chars"] = 0
        m.save_config(config)
        selected = m.current_conversation_messages_for_model(conv)
        assert [row["content"] for row in selected] == [
            "older message outside budget",
            "middle message outside budget",
            "latest message",
        ]


def test_maintenance_state_and_phases(m):
    with isolated_state():
        conv = m.new_conversation("Maintenance")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        conv["context_profile"] = "legacy"
        conv["id"] = "maint"
        conv["messages"] = [
            {"role": "user", "content": "I prefer concise terminal output."},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "I use Motoko for private memory."},
            {"role": "assistant", "content": "I will keep that in mind."},
        ]
        write_conversation(m, conv)

        old_propose = m.propose_memories_bounded
        try:
            m.propose_memories_bounded = lambda _conv, **_kwargs: [
                "The user prefers concise terminal output."
            ]
            state = m.begin_maintenance_state(conv)
            phases = []
            notes = m.auto_maintain_conversation(conv, phase_callback=phases.append, state=state)
            assert "memory: checking" in phases
            assert any(phase.startswith("memory: proposing(") for phase in phases)
            assert "memory: saving" in phases
            assert phases[-1] == "memory: done"
            assert notes == ["saved 1 queued durable memory"]
            assert m.read_maintenance_state()["phase"] == "memory: done"
            m.clear_maintenance_state(state["job_id"])
            assert m.read_maintenance_state() is None
        finally:
            m.propose_memories_bounded = old_propose


def test_tui_compaction_residency_defer_is_retryable_and_releases_delete_guard(m):
    with isolated_state():
        conv = m.new_conversation("Compaction residency")
        conv["id"] = "compaction-residency"
        conv["messages"] = [
            {"role": "user" if idx % 2 == 0 else "assistant", "content": f"turn {idx}"}
            for idx in range(m.AUTO_SUMMARY_MIN_MESSAGES)
        ]
        message_count = len(conv["messages"])
        conv["last_auto_memory_message_count"] = message_count
        conv["last_auto_skill_message_count"] = message_count
        conv["last_auto_compact_message_count"] = 0
        write_conversation(m, conv)

        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.messages = []
        ui.scroll = 0
        ui.dirty = False
        ui.transcript_dirty = False
        ui.generating = False
        ui.maintaining = False
        ui.study_running = False
        ui.cwd_indexing = False
        ui.last_input_at = time.monotonic() - m.BACKGROUND_STUDY_IDLE_GRACE_SECONDS - 1
        ui.events = m.collections.deque()
        ui.events_lock = threading.Lock()
        ui.jobs = m.JobSupervisor()
        ui.pending_prompts = m.collections.deque()
        ui.maybe_start_queued_prompt = lambda: False
        ui.command_work_running = lambda: False

        old_compact = m.compact_conversation
        compact_calls = []
        try:
            def deferred_then_compact(conv_arg, **_kwargs):
                compact_calls.append(True)
                if len(compact_calls) == 1:
                    raise SystemExit(
                        "model request deferred: worker route memory waiting 1s "
                        "for recent chat route chat-default"
                    )
                conv_arg["summary"] = "compacted summary"
                conv_arg["messages"] = conv_arg["messages"][-m.COMPACT_KEEP_MESSAGES :]
                conv_arg["last_auto_compact_message_count"] = len(conv_arg["messages"])
                return True

            m.compact_conversation = deferred_then_compact
            ui.start_maintenance()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                with ui.events_lock:
                    if any(event[0] == "maintenance_done" for event in ui.events):
                        break
                time.sleep(0.01)
            ui.drain_events()

            assert not ui.maintaining
            assert ui.maintenance_status == ""
            assert ui.status == "ready"
            deferred_state = m.read_maintenance_state()
            assert deferred_state is not None
            assert deferred_state["status"] == "deferred"
            assert deferred_state["phase"] == "memory: deferred"
            assert deferred_state["deferred_reason"] == "model-residency"
            assert deferred_state["retry_after_seconds"] == 2
            assert len(conv["messages"]) == message_count
            assert int(conv.get("last_auto_compact_message_count", 0) or 0) == 0
            assert any(
                "conversation compaction deferred for model residency; "
                "will retry when chat is idle" in row.get("content", "")
                for row in ui.messages
            )

            ui.handle_command("/delete")
            assert (
                "delete this conversation and owned derived artifacts?"
                in ui.messages[-1]["content"]
            )
            assert "finish or stop active work" not in ui.messages[-1]["content"]

            ui.maintenance_retry_at = time.monotonic() - 1
            ui.last_input_at = time.monotonic()
            assert not ui.maybe_retry_deferred_maintenance()
            ui.last_input_at -= m.BACKGROUND_STUDY_IDLE_GRACE_SECONDS + 1
            assert ui.maybe_retry_deferred_maintenance()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                with ui.events_lock:
                    if any(event[0] == "maintenance_done" for event in ui.events):
                        break
                time.sleep(0.01)
            ui.drain_events()
        finally:
            m.compact_conversation = old_compact

        assert len(compact_calls) == 2
        assert not ui.maintaining
        assert ui.maintenance_retry_at == 0.0
        assert m.read_maintenance_state() is None
        assert conv["summary"] == "compacted summary"
        assert len(conv["messages"]) == m.COMPACT_KEEP_MESSAGES
        assert conv["last_auto_compact_message_count"] == m.COMPACT_KEEP_MESSAGES


def test_tui_maintenance_system_exit_clears_active_state(m):
    with isolated_state():
        conv = m.new_conversation("Maintenance failure")
        conv["id"] = "maintenance-failure"
        write_conversation(m, conv)

        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.messages = []
        ui.scroll = 0
        ui.dirty = False
        ui.transcript_dirty = False
        ui.generating = False
        ui.maintaining = False
        ui.events = m.collections.deque()
        ui.events_lock = threading.Lock()
        ui.jobs = m.JobSupervisor()

        old_maintain = m.auto_maintain_conversation
        try:
            m.auto_maintain_conversation = lambda *_args, **_kwargs: (_ for _ in ()).throw(
                SystemExit("model request failed: synthetic worker failure")
            )
            ui.start_maintenance()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                with ui.events_lock:
                    if any(event[0] == "maintenance_error" for event in ui.events):
                        break
                time.sleep(0.01)
            ui.drain_events()
        finally:
            m.auto_maintain_conversation = old_maintain

        assert not ui.maintaining
        assert ui.maintenance_status == ""
        assert ui.status == "ready"
        assert "model request failed: synthetic worker failure" in ui.messages[-1]["content"]
        state = m.read_maintenance_state()
        assert state is not None
        assert state["status"] == "failed"
        assert state["phase"] == "memory: failed"
        assert state["error"] == "SystemExit: model request failed: synthetic worker failure"


def test_memory_proposal_sends_transcript_not_assistant_prefill(m):
    with isolated_state():
        conv = m.new_conversation("Memory proposal")
        conv["id"] = "memory-prefill"
        conv["messages"] = [
            {"role": "user", "content": "I prefer concise terminal output."},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Motoko should preserve privacy boundaries."},
            {"role": "assistant", "content": "I will keep that in mind."},
        ]

        calls = []
        old_call_model = m.call_model
        try:
            def fake_call_model(messages, **kwargs):
                calls.append((messages, kwargs))
                return "MEMORY: The user prefers concise terminal output."

            m.call_model = fake_call_model
            proposals = m.propose_memories(conv)
        finally:
            m.call_model = old_call_model

        assert proposals == ["The user prefers concise terminal output."]
        messages, kwargs = calls[0]
        assert [item["role"] for item in messages] == ["system", "user"]
        assert "Conversation transcript:" in messages[-1]["content"]
        assert "assistant: I will keep that in mind." in messages[-1]["content"]
        assert messages[-1]["role"] != "assistant"
        assert kwargs["route"] == m.MODEL_ROUTE_MEMORY


def test_memory_proposal_helper_timeout_respects_socket_activation(m):
    with isolated_state():
        old_model_route = m.model_route
        try:
            m.model_route = lambda _route: {"endpoint": "unix:///run/example-models/sample-worker.sock"}
            assert m.memory_proposal_helper_timeout(90) == m.SOCKET_ACTIVATION_MIN_TIMEOUT_SECONDS + 15
            m.model_route = lambda _route: {"endpoint": "http://127.0.0.1:18083/v1/chat/completions"}
            assert m.memory_proposal_helper_timeout(90) == 105
        finally:
            m.model_route = old_model_route


def test_memory_proposal_queue_retries_until_saved(m):
    with isolated_state():
        conv = m.new_conversation("Queued memory")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        conv["context_profile"] = "legacy"
        conv["id"] = "queued-memory"
        conv["title_kind"] = "manual"
        conv["title_generated"] = m.now()
        conv["messages"] = [
            {"role": "user", "content": "I prefer careful local memory."},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Motoko should retry memory proposals."},
            {"role": "assistant", "content": "I will keep the queue durable."},
        ]
        conv["last_auto_compact_message_count"] = len(conv["messages"])
        write_conversation(m, conv)

        calls = {"count": 0}
        old_propose = m.propose_memories_bounded
        try:
            def fake_propose(_conv, **_kwargs):
                calls["count"] += 1
                if calls["count"] == 1:
                    raise TimeoutError("cold worker")
                return ["The user wants Motoko memory proposals to retry durably."]

            m.propose_memories_bounded = fake_propose
            first_notes = m.auto_maintain_conversation(conv)
            assert "memory proposal queued for retry" in first_notes
            assert m.queued_memory_proposal_count() == 1
            assert int(conv.get("last_auto_memory_message_count", 0) or 0) == 0

            second_notes = m.auto_maintain_conversation(conv)
            assert any("saved 1 queued durable memory" in note for note in second_notes)
            assert m.queued_memory_proposal_count() == 0
            assert int(conv.get("last_auto_memory_message_count", 0) or 0) == len(conv["messages"])
            assert any(
                row.get("text") == "The user wants Motoko memory proposals to retry durably."
                for row in m.read_memory_rows()
            )
        finally:
            m.propose_memories_bounded = old_propose


def test_running_memory_proposal_queue_recovers_after_restart(m):
    with isolated_state():
        conv = m.new_conversation("Running memory")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        conv["context_profile"] = "legacy"
        conv["id"] = "running-memory"
        conv["messages"] = [
            {"role": "user", "content": "Recover running memory jobs."},
            {"role": "assistant", "content": "Yes."},
            {"role": "user", "content": "Treat running rows as retryable."},
            {"role": "assistant", "content": "Understood."},
        ]
        write_conversation(m, conv)
        m.enqueue_memory_proposal(conv, message_count=len(conv["messages"]))
        rows = m.read_memory_proposal_queue()
        rows[0]["status"] = "running"
        m.write_memory_proposal_queue(rows)

        old_propose = m.propose_memories_bounded
        try:
            m.propose_memories_bounded = lambda _conv, **_kwargs: ["Running memory proposal jobs are retryable."]
            notes = m.run_queued_memory_proposals(current_conv=conv)
        finally:
            m.propose_memories_bounded = old_propose

        assert any("saved 1 queued durable memory" in note for note in notes)
        assert m.queued_memory_proposal_count() == 0


def test_memory_proposal_queue_defers_behind_active_chat_route(m):
    with isolated_state():
        conv = m.new_conversation("Busy route memory")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        conv["context_profile"] = "legacy"
        conv["id"] = "busy-route-memory"
        conv["messages"] = [
            {"role": "user", "content": "Keep memory work queued."},
            {"role": "assistant", "content": "Yes."},
            {"role": "user", "content": "Do not race active chat."},
            {"role": "assistant", "content": "Understood."},
        ]
        write_conversation(m, conv)
        m.enqueue_memory_proposal(conv, message_count=len(conv["messages"]))

        old_prepare = m.prepare_route_residency_for_request
        old_propose = m.propose_memories_bounded
        try:
            m.prepare_route_residency_for_request = lambda *_args, **_kwargs: (_ for _ in ()).throw(
                m.RouteResidencyBusy("worker route qwen35-2b-worker queued behind active chat route qwen36-chat-default")
            )
            m.propose_memories_bounded = lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("proposal should not run when chat route is busy")
            )
            notes = m.run_queued_memory_proposals(current_conv=conv)
        finally:
            m.prepare_route_residency_for_request = old_prepare
            m.propose_memories_bounded = old_propose

        assert notes == ["memory proposal queued behind active chat route"]
        assert m.queued_memory_proposal_count() == 1
        rows = m.read_memory_proposal_queue()
        assert rows[0]["status"] == "pending"
        assert "active chat route" in rows[0]["last_error"]


def test_memory_proposal_queue_cancel_leaves_retryable(m):
    with isolated_state():
        conv = m.new_conversation("Cancel queued memory")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        conv["context_profile"] = "legacy"
        conv["id"] = "cancel-queued-memory"
        conv["messages"] = [
            {"role": "user", "content": "Queued memory cancellation should be durable."},
            {"role": "assistant", "content": "Yes."},
            {"role": "user", "content": "Interrupted proposals should retry later."},
            {"role": "assistant", "content": "Understood."},
        ]
        write_conversation(m, conv)
        m.enqueue_memory_proposal(conv, message_count=len(conv["messages"]))

        cancel_event = threading.Event()
        old_propose = m.propose_memories_bounded
        try:
            def fake_propose(_conv, **kwargs):
                assert kwargs.get("cancel_event") is cancel_event
                cancel_event.set()
                raise m.WorkPaused("memory proposal interrupted by request", work_kind="maintenance")

            m.propose_memories_bounded = fake_propose
            try:
                m.run_queued_memory_proposals(current_conv=conv, cancel_event=cancel_event)
            except m.WorkPaused as exc:
                assert exc.work_kind == "maintenance"
            else:
                raise AssertionError("cancelled memory proposal should raise WorkPaused")
        finally:
            m.propose_memories_bounded = old_propose

        rows = m.read_memory_proposal_queue()
        assert len(rows) == 1
        assert rows[0]["status"] == "pending"
        assert int(rows[0].get("attempts", 0) or 0) == 1
        assert "interrupted" in rows[0].get("last_error", "")
        assert m.queued_memory_proposal_count() == 1
        assert int(conv.get("last_auto_memory_message_count", 0) or 0) == 0


def test_auto_maintenance_passes_cancel_event_to_memory_queue(m):
    with isolated_state():
        conv = m.new_conversation("Cancel event propagation")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        conv["context_profile"] = "legacy"
        conv["id"] = "cancel-event-propagation"
        conv["title_kind"] = "manual"
        conv["title_generated"] = m.now()
        conv["messages"] = [
            {"role": "user", "content": "Propagate cancel events."},
            {"role": "assistant", "content": "Yes."},
            {"role": "user", "content": "Memory maintenance should receive them."},
            {"role": "assistant", "content": "Understood."},
        ]
        conv["last_auto_compact_message_count"] = len(conv["messages"])
        write_conversation(m, conv)

        cancel_event = threading.Event()
        seen = []
        old_run = m.run_queued_memory_proposals
        try:
            def fake_run(**kwargs):
                seen.append(kwargs.get("cancel_event"))
                return []

            m.run_queued_memory_proposals = fake_run
            m.auto_maintain_conversation(conv, cancel_event=cancel_event)
        finally:
            m.run_queued_memory_proposals = old_run

        assert seen == [cancel_event]


def test_memory_proposal_helper_subprocess_terminates_on_cancel(m):
    with isolated_state():
        cancel_event = threading.Event()
        calls = {"communicate": 0, "terminated": 0, "killed": 0}

        class FakeProcess:
            returncode = None

            def poll(self):
                return self.returncode

            def communicate(self, input=None, timeout=None):
                calls["communicate"] += 1
                cancel_event.set()
                raise subprocess.TimeoutExpired("fake-helper", timeout)

            def terminate(self):
                calls["terminated"] += 1
                self.returncode = -15

            def kill(self):
                calls["killed"] += 1
                self.returncode = -9

            def wait(self, timeout=None):
                return self.returncode

        old_popen = m.subprocess.Popen
        old_timeout = m.memory_proposal_helper_timeout
        try:
            m.subprocess.Popen = lambda *_args, **_kwargs: FakeProcess()
            m.memory_proposal_helper_timeout = lambda _timeout: 30
            try:
                m.propose_memories_subprocess(
                    {"id": "helper-cancel", "messages": [{"role": "user", "content": "hello"}]},
                    cancel_event=cancel_event,
                )
            except m.WorkPaused as exc:
                assert exc.work_kind == "maintenance"
            else:
                raise AssertionError("cancelled helper should raise WorkPaused")
        finally:
            m.subprocess.Popen = old_popen
            m.memory_proposal_helper_timeout = old_timeout

        assert calls["communicate"] == 1
        assert calls["terminated"] == 1
        assert calls["killed"] == 0


def test_delete_conversation_removes_memory_proposal_jobs(m):
    with isolated_state():
        conv = m.new_conversation("Delete queued memory")
        conv["id"] = "delete-queued-memory"
        write_conversation(m, conv)
        m.enqueue_memory_proposal(conv, message_count=4)
        report = m.delete_conversation_and_artifacts(conv)
        assert report["memory_proposals_deleted"] == 1
        assert m.queued_memory_proposal_count() == 0


def test_skill_suggestion_parser_uses_local_review_signal(m):
    with isolated_state():
        text = json.dumps(
            {
                "suggestions": [
                    {
                        "name": "motoko-retrieval-debugging",
                        "description": "Debug Motoko retrieval failures with source-visible checks.",
                        "kind": "workflow",
                        "handler": "prompt_only",
                        "allowed_effects": ["prompt_context"],
                        "triggers": ["retrieval result is wrong or incomplete"],
                        "signals": ["would reduce errors", "encodes project-specific craft"],
                        "reason": "This would save tokens and improve reliability.",
                        "body": "Check recall, ranking, staleness, chunking, summaries, and prompt use before changing retrieval.",
                    }
                ]
            }
        )
        rows = m.parse_skill_suggestion_output(text)
        assert len(rows) == 1
        assert rows[0]["slug"] == "motoko-retrieval-debugging"
        assert rows[0]["handler"] == "prompt_only"
        assert "would reduce errors" in rows[0]["signals"]


def test_skill_registry_downgrades_unknown_handlers_and_effects(m):
    with isolated_state():
        rows = m.parse_skill_suggestion_output(
            json.dumps(
                {
                    "name": "unsafe-skill",
                    "description": "Attempt to declare an unsupported handler.",
                    "handler": "shell:run",
                    "allowed_effects": ["execute_shell", "prompt_context"],
                    "body": "Do not execute this.",
                }
            )
        )
        assert len(rows) == 1
        assert rows[0]["handler"] == "prompt_only"
        assert rows[0]["allowed_effects"] == ["prompt_context"]

        skill = m.learn_skill(
            "unsafe-learned-skill",
            description="Unsupported handler should be normalized.",
            body="Do not execute this.",
            handler="shell:run",
            allowed_effects=["execute_shell", "prompt_context"],
        )
        assert skill["handler"] == "prompt_only"
        assert skill["allowed_effects"] == ["prompt_context"]


def test_auto_maintenance_suggests_skill_without_saving_it(m):
    with isolated_state():
        conv = m.new_conversation("Skill suggestion")
        conv["id"] = "skill-suggestion"
        conv["title_kind"] = "manual"
        conv["title_generated"] = m.now()
        conv["messages"] = [
            {"role": "user", "content": "When retrieval fails, inspect sources first."},
            {"role": "assistant", "content": "I will check sources."},
            {"role": "user", "content": "Then check recall, ranking, stale data, chunking, summaries, and prompt use."},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "This should become a reusable workflow."},
            {"role": "assistant", "content": "I can suggest a skill."},
        ]
        conv["last_auto_memory_message_count"] = len(conv["messages"])
        conv["last_auto_compact_message_count"] = len(conv["messages"])

        old_propose = m.propose_skill_suggestions
        try:
            def fake_propose(_conv, **_kwargs):
                return [
                    {
                        "name": "retrieval-failure-diagnosis",
                        "description": "Diagnose retrieval failures before changing ranking.",
                        "body": "Check recall, ranking, stale data, chunking, summaries, and prompt use.",
                        "reason": "Saves tokens and reduces errors on repeated retrieval debugging.",
                        "signals": ["user corrected workflow"],
                    }
                ]

            m.propose_skill_suggestions = fake_propose
            notes = m.auto_maintain_conversation(conv)
        finally:
            m.propose_skill_suggestions = old_propose

        assert any("skill suggestion pending: retrieval-failure-diagnosis" in note for note in notes)
        assert "retrieval-failure-diagnosis" not in m.format_skills()
        suggestions = m.list_skill_suggestions(status="pending")
        assert len(suggestions) == 1
        assert suggestions[0]["slug"] == "retrieval-failure-diagnosis"

        accepted = m.accept_skill_suggestion_text(suggestions[0]["id"])
        assert "skill accepted: retrieval-failure-diagnosis" in accepted
        assert "retrieval-failure-diagnosis" in m.format_skills()


def test_auto_skill_review_runs_on_explicit_signal_before_interval(m):
    with isolated_state():
        conv = m.new_conversation("Early skill suggestion")
        conv["id"] = "early-skill-suggestion"
        conv["title_kind"] = "manual"
        conv["title_generated"] = m.now()
        conv["messages"] = [
            {"role": "user", "content": "When retrieval fails, inspect sources first."},
            {"role": "assistant", "content": "I will check sources first."},
            {"role": "user", "content": "This should become a reusable procedure for Motoko."},
            {"role": "assistant", "content": "I can review it as a skill suggestion."},
        ]
        conv["last_auto_memory_message_count"] = len(conv["messages"])
        conv["last_auto_compact_message_count"] = len(conv["messages"])

        calls = []
        old_propose = m.propose_skill_suggestions
        try:
            def fake_propose(_conv, **kwargs):
                calls.append(kwargs.get("review_reasons", []))
                return [
                    {
                        "name": "source-first-retrieval-diagnosis",
                        "description": "Diagnose retrieval failures by inspecting sources first.",
                        "body": "Inspect sources before changing prompts or ranking.",
                        "reason": "The user explicitly marked this as reusable.",
                        "signals": ["explicit reusable procedure signal"],
                    }
                ]

            m.propose_skill_suggestions = fake_propose
            notes = m.auto_maintain_conversation(conv)
        finally:
            m.propose_skill_suggestions = old_propose

        assert calls
        assert any(str(reason).startswith("explicit-signal:") for reason in calls[0])
        assert any("skill suggestion pending: source-first-retrieval-diagnosis" in note for note in notes)


def test_skill_review_prompt_prioritizes_loaded_skill_context(m):
    with isolated_state():
        m.learn_skill("reflection-checklist", description="Check what helped.", body="Ask what helped before offering a plan.")
        m.learn_skill("old-maintenance", description="Old engineering procedure.", body="OLD_ENGINEERING_GUIDANCE", kind="engineering")
        conv = m.new_conversation("Loaded skill review")
        conv["id"] = "loaded-skill-review"
        conv["messages"] = [
            {"role": "user", "content": "Use the reflection checklist."},
            {"role": "assistant", "content": "I used the checklist, but it needs a step to check what helped before."},
        ]
        conv["last_sources"] = [
            {
                "kind": "skill",
                "name": "reflection-checklist",
                "description": "Check what helped.",
                "handler": "prompt_only",
                "matched_terms": ["reflection", "checklist"],
                "score": 42,
            },
            {"kind": "skill", "name": "motoko-refactor-craft", "description": "OLD_BUILTIN_GUIDANCE"},
            {"kind": "skill", "name": "old-maintenance", "description": "OLD_ENGINEERING_GUIDANCE"},
        ]
        calls = []
        old_call_model = m.call_model
        try:
            def fake_call_model(messages, **kwargs):
                calls.append((messages, kwargs))
                return "NO_SKILL"

            m.call_model = fake_call_model
            assert m.propose_skill_suggestions(conv, review_reasons=["loaded-skill"]) == []
        finally:
            m.call_model = old_call_model

        assert calls
        user_prompt = calls[0][0][-1]["content"]
        assert "Review trigger(s): loaded-skill" in user_prompt
        assert "Recently loaded/consulted skills:" in user_prompt
        assert "skill:reflection-checklist" in user_prompt
        assert "OLD_BUILTIN_GUIDANCE" not in user_prompt
        assert "OLD_ENGINEERING_GUIDANCE" not in user_prompt
        assert "patch that loaded skill first" in calls[0][0][0]["content"]


def test_manual_skill_review_and_suggestion_detail(m):
    with isolated_state():
        conv = m.new_conversation("Manual skill review")
        conv["id"] = "manual-skill-review"
        conv["messages"] = [
            {"role": "user", "content": "When Motoko gives a weak answer, inspect /sources first."},
            {"role": "assistant", "content": "I will inspect sources before changing prompts."},
            {"role": "user", "content": "Then check recall, ranking, staleness, chunking, summaries, and prompt use."},
            {"role": "assistant", "content": "That is a reusable diagnostic workflow."},
        ]

        old_propose = m.propose_skill_suggestions
        try:
            def fake_propose(_conv, **_kwargs):
                return [
                    {
                        "name": "source-first-answer-diagnosis",
                        "description": "Diagnose weak answers from sources before changing prompts.",
                        "body": "Inspect sources, then check recall, ranking, stale data, chunking, summaries, and prompt use.",
                        "reason": "This reduces errors and encodes project-specific craft.",
                        "signals": ["user corrected workflow"],
                        "triggers": ["answer is weak or unsupported"],
                    }
                ]

            m.propose_skill_suggestions = fake_propose
            request = m.shared_command_request("/skill review", conv)
            assert request is not None
            assert request.kind == m.COMMAND_KIND_MUTATION
            assert request.mutates_state
            _label, run = request
            report = run()
        finally:
            m.propose_skill_suggestions = old_propose

        assert "skill review: 1 pending suggestion" in report
        suggestions = m.list_skill_suggestions(status="pending")
        assert len(suggestions) == 1
        suggestion_id = suggestions[0]["id"]

        shown = m.shared_command_request(f"/skill suggestion {suggestion_id}", conv)
        assert shown is not None
        assert shown.kind == m.COMMAND_KIND_REPORT
        _label, run = shown
        detail = run()
        assert "source-first-answer-diagnosis" in detail
        assert "Proposed skill body:" in detail
        assert "Inspect sources" in detail
        assert "motoko skill accept" in detail


def test_skill_suggestion_accepts_patch_action(m):
    with isolated_state():
        m.learn_skill_text(
            "source-first-answer-diagnosis",
            description="Diagnose weak answers from sources.",
            body="Inspect sources first.",
        )
        added = m.add_skill_suggestions(
            [
                {
                    "action": "patch",
                    "name": "source-first-answer-diagnosis",
                    "target_skill": "source-first-answer-diagnosis",
                    "description": "Extend the source-first diagnosis procedure.",
                    "old_string": "Inspect sources first.",
                    "new_string": "Inspect sources first, then run retrieval-debug to separate recall, ranking, stale data, chunking, summary, and final prompt issues.",
                    "reason": "This updates an existing umbrella skill instead of creating a duplicate.",
                    "signals": ["existing skill was incomplete"],
                }
            ],
            conversation_id="patch-skill",
        )
        assert len(added) == 1
        detail = m.format_skill_suggestion(added[0]["id"])
        assert "action: patch" in detail
        assert "Proposed patch:" in detail

        accepted = m.accept_skill_suggestion_text(added[0]["id"])
        assert "skill accepted: source-first-answer-diagnosis" in accepted
        assert "action: patch" in accepted
        shown = m.format_skill("source-first-answer-diagnosis")
        assert "retrieval-debug" in shown


def test_skill_manage_support_file_is_confined(m):
    with isolated_state():
        m.learn_skill_text(
            "retrieval-debugging",
            description="Debug retrieval failures.",
            body="Prefer source-visible diagnostics before prompt changes.",
        )
        added = m.add_skill_suggestions(
            [
                {
                    "action": "write_file",
                    "name": "retrieval-debugging-reference",
                    "target_skill": "retrieval-debugging",
                    "description": "Add a compact retrieval debugging reference.",
                    "file_path": "references/checklist.md",
                    "file_content": "Check recall, ranking, staleness, chunking, summaries, and prompt use.",
                    "reason": "Support files preserve detail without bloating SKILL.md.",
                    "signals": ["support file is better than a new skill"],
                }
            ],
            conversation_id="support-file",
        )
        assert len(added) == 1
        accepted = m.accept_skill_suggestion_text(added[0]["id"])
        assert "support file written: references/checklist.md" in accepted
        support_path = m.skills_dir() / "retrieval-debugging" / "references" / "checklist.md"
        assert support_path.read_text(encoding="utf-8").startswith("Check recall")
        assert "support files: references/checklist.md" in m.format_skill("retrieval-debugging")
        assert "references/checklist.md" in m.format_skill_supports("retrieval-debugging")
        assert "Check recall" in m.format_skill_support_file("retrieval-debugging", "references/checklist.md")

        rendered, sources = m.render_skills_with_sources("retrieval debugging checklist")
        assert "Support file: references/checklist.md" in rendered
        assert any(source.get("kind") == "skill-support" for source in sources)

        try:
            m.core_manage_skill(
                m.skills_dir(),
                action="write_file",
                target_skill="retrieval-debugging",
                file_path="../escape.md",
                file_content="bad",
                writer=m.atomic_write,
            )
        except SystemExit as exc:
            assert "support file path" in str(exc)
        else:
            raise AssertionError("path traversal support file was accepted")


def test_skill_manage_support_file_commands(m):
    with isolated_state():
        conv = m.new_conversation("Skill support commands")
        conv["id"] = "skill-support-commands"
        m.learn_skill_text(
            "retrieval-debugging",
            description="Debug retrieval failures.",
            body="Prefer source-visible diagnostics before prompt changes.",
        )
        write_cmd = m.shared_command_request(
            '/skill write-file retrieval-debugging references/terms.md --content "FieldNotes retrieval checklist support"',
            conv,
        )
        assert write_cmd is not None
        assert write_cmd.kind == m.COMMAND_KIND_MUTATION
        _label, run = write_cmd
        assert "support file written: references/terms.md" in run()

        list_cmd = m.shared_command_request("/skill support retrieval-debugging", conv)
        assert list_cmd is not None
        assert list_cmd.kind == m.COMMAND_KIND_REPORT
        _label, run = list_cmd
        assert "references/terms.md" in run()

        show_cmd = m.shared_command_request("/skill support retrieval-debugging references/terms.md", conv)
        assert show_cmd is not None
        _label, run = show_cmd
        assert "FieldNotes retrieval checklist support" in run()

        patch_cmd = m.shared_command_request(
            '/skill patch retrieval-debugging --file references/terms.md --old FieldNotes --new Motoko',
            conv,
        )
        assert patch_cmd is not None
        _label, run = patch_cmd
        assert "skill file patched: references/terms.md" in run()
        assert "Motoko retrieval checklist support" in m.format_skill_support_file(
            "retrieval-debugging",
            "references/terms.md",
        )

        remove_cmd = m.shared_command_request("/skill remove-file retrieval-debugging references/terms.md --yes", conv)
        assert remove_cmd is not None
        _label, run = remove_cmd
        assert "support file removed: references/terms.md" in run()
        assert "references/terms.md" not in m.format_skill_supports("retrieval-debugging")


def test_skill_upgrade_rewrites_legacy_skill_files(m):
    with isolated_state():
        path = m.skills_dir() / "legacy-debug" / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(
                [
                    "---",
                    "schema: motoko-skill-v1",
                    "name: legacy-debug",
                    "description: Legacy debugging skill",
                    "---",
                    "",
                    "Check sources before changing the prompt.",
                    "",
                ]
            ),
            encoding="utf-8",
        )

        report = m.upgrade_skills()
        assert report["checked"] == 1
        assert report["upgraded"] == 1
        upgraded = path.read_text(encoding="utf-8")
        assert "schema: motoko-skill-v3" in upgraded
        assert "handler: prompt_only" in upgraded
        assert "allowed_effects: prompt_context" in upgraded

        second = m.upgrade_skills()
        assert second["checked"] == 1
        assert second["upgraded"] == 0


def test_skill_plan_shows_prompt_and_retrieval_selection(m):
    with isolated_state():
        m.learn_skill_text(
            "fieldnotes-response-style",
            description="FieldNotes planning responses",
            body="Keep VR, 2D HUD, and OBS renderer contexts distinct.",
        )
        temporal = m.format_skill_plan("summarize the last three days present in sample-journal.org")
        assert "activated retrieval skills:" in temporal
        assert "org-temporal-retrieval" in temporal
        assert "builtin:org_temporal_latest_entries" in temporal
        assert "count=3" in temporal
        assert "model calls: none" in temporal

        structural = m.format_skill_plan("show me all elements with tag fieldnotes")
        assert "activated retrieval skills:" in structural
        assert "org-structural-query" in structural
        assert "builtin:org_structural_query" in structural
        assert "structural intent:" in structural
        assert "tags=fieldnotes" in structural
        assert "model calls: none" in structural

        prompt = m.format_skill_plan("FieldNotes OBS renderer plan")
        assert "selected prompt skills:" in prompt
        assert "fieldnotes-response-style" in prompt

        conv = m.new_conversation("Skill plan")
        conv["id"] = "skill-plan"
        report = m.shared_command_request("/skill plan FieldNotes OBS renderer plan", conv)
        assert report is not None
        assert report.kind == m.COMMAND_KIND_REPORT
        _label, run = report
        assert "fieldnotes-response-style" in run()

        codebase = m.format_skill_plan("How should Motoko refactor its codebase command handlers?")
        assert "motoko-codebase-maintainer" not in codebase
        assert "builtin:motoko_codebase_query" not in codebase
        assert "codebase intent:" not in codebase

        retrieval = m.format_skill_plan("diagnose retrieval failure with weak sources and wrong span selection")
        assert "motoko-retrieval-maintainer" not in retrieval

        refactor = m.format_skill_plan("careful service boundary refactor with validation and craftsmanship")
        assert "motoko-refactor-craft" not in refactor

        agentic = m.format_skill_plan("review skill tool action goal loop authority and approvals")
        assert "motoko-agentic-boundary-review" not in agentic


def test_motoko_codebase_context_and_commands_are_deterministic(m):
    with isolated_state():
        code_map = m.motoko_code_map()
        assert code_map["schema"] == "motoko-code-intel-v1"
        assert any(row.get("path") == "motoko" for row in code_map.get("files", []))
        summary = code_map["summary"]
        assert summary["command_traces"] >= summary["commands"] - 20
        assert summary["resolved_call_edges"] > 0
        assert summary["service_boundaries"] > 0
        assert summary["schema_constants"] > 0
        assert summary["artifact_families"] > 0
        assert summary["validation_gates"] >= 6
        assert summary["cancellation_paths"] > 0
        assert summary["model_route_paths"] > 0
        assert summary["artifact_lifecycle_paths"] > 0
        assert summary["root_hotspots"]
        assert summary["unlinked_commands"] == []
        assert all(row["handler_found"] for row in code_map["command_traces"])
        assert any(row["name"] == "nix-flake" for row in code_map["validation_gates"])
        assert any(row["name"] == "SOURCE_LIFECYCLE_REPORT_SCHEMA" for row in code_map["constants"])
        assert any(
            row["path_key"] == "vector_stores"
            and row["cleanup_policy"] == "delete-derived"
            and row["owner_constant"] == "DERIVED_JSON_ARTIFACT_FAMILIES"
            for row in code_map["artifact_families"]
        )
        assert any("raise_if_work_cancelled" in row.get("helpers", []) for row in code_map["cancellation_paths"])
        assert any("open_model_response" in row.get("helpers", []) for row in code_map["model_route_paths"])
        assert any(
            "source_lifecycle_report" in row.get("helpers", [])
            or "delete_index_snapshot_artifacts" in row.get("helpers", [])
            for row in code_map["artifact_lifecycle_paths"]
        )
        source_trace = next(row for row in code_map["command_traces"] if row["command"] == "source-lifecycle")
        assert source_trace["handler"] == "command_source_lifecycle"
        assert source_trace["handler_found"] is True
        assert any("source_lifecycle" in row["name"] for row in source_trace["tests"])
        expected_named_handlers = {
            "help": "command_help",
            "compact": "command_compact",
            "memories": "command_memories",
            "skills": "command_skills",
            "forget": "command_forget",
            "allow-dir": "command_allow_dir",
        }
        traces_by_command = {row["command"]: row for row in code_map["command_traces"]}
        for command, handler in expected_named_handlers.items():
            trace = traces_by_command[command]
            assert trace["handler"] == handler
            assert trace["handler_path"] == "motoko"
            assert trace["handler_line"] > 0
        assert any(row["path"] == "motoko_core/artifact_lifecycle.py" for row in code_map["service_boundaries"])
        query = m.motoko_code_query("Motoko skill plan command implementation tests")
        assert query["schema"] == "motoko-code-query-v1"
        assert query["symbols"] or query["commands"] or query["tests"]
        assert query["command_traces"]
        assert query["service_boundaries"]
        hotspot_query = m.motoko_code_query("root facade hotspot extraction target")
        assert hotspot_query["root_hotspots"]
        assert hotspot_query["root_hotspots"][0]["path"] == "motoko"
        assert "root facade hotspots:" in m.format_motoko_code_query("root facade hotspot extraction target")
        schema_query = m.motoko_code_query("source lifecycle schema artifact version")
        assert any(row["name"] == "SOURCE_LIFECYCLE_REPORT_SCHEMA" for row in schema_query["constants"])
        family_query = m.motoko_code_query("artifact family vector store cleanup policy")
        assert any(row["path_key"] == "vector_stores" for row in family_query["artifact_families"])
        assert any(row["cleanup_policy"] == "delete-derived" for row in family_query["artifact_families"])
        gate_query = m.motoko_code_query("validation gates nix flake check action eval")
        assert any(row["name"] == "nix-flake" for row in gate_query["validation_gates"])
        assert any(row["name"] == "action-eval" for row in gate_query["validation_gates"])
        cancel_query = m.motoko_code_query("foreground cancellation vector index cleanup interruption")
        assert cancel_query["cancellation_paths"]
        assert any("raise_if_work_cancelled" in row.get("helpers", []) for row in cancel_query["cancellation_paths"])
        route_query = m.motoko_code_query("model route local endpoint call_model open_model_response")
        assert route_query["model_route_paths"]
        assert any("open_model_response" in row.get("helpers", []) for row in route_query["model_route_paths"])
        lifecycle_path_query = m.motoko_code_query("artifact lifecycle cleanup source reprocessing delete derived")
        assert lifecycle_path_query["artifact_lifecycle_paths"]
        assert any(
            "source_lifecycle_report" in row.get("helpers", [])
            or "delete_index_snapshot_artifacts" in row.get("helpers", [])
            for row in lifecycle_path_query["artifact_lifecycle_paths"]
        )
        rendered = m.format_motoko_code_query("Motoko skill plan command implementation tests")
        assert "Motoko code query:" in rendered
        assert "command traces:" in rendered
        assert "constants:" in rendered
        assert "artifact families:" in m.format_motoko_code_query("artifact family vector store cleanup policy")
        assert "symbols:" in rendered
        assert "cancellation paths:" in m.format_motoko_code_query("foreground cancellation vector index cleanup interruption")
        assert "model route paths:" in m.format_motoko_code_query("model route local endpoint call_model")
        assert "artifact lifecycle paths:" in m.format_motoko_code_query("artifact lifecycle cleanup source reprocessing")
        assert "validation gates:" in m.format_motoko_code_query("validation gates nix flake check")
        map_rendered = m.format_motoko_code_map()
        assert "root facade hotspots:" in map_rendered
        assert "cancellation paths:" in map_rendered
        assert "model route paths:" in map_rendered
        assert "artifact lifecycle paths:" in map_rendered
        assert "artifact families:" in map_rendered
        assert "service boundaries:" in map_rendered
        assert "schema/artifact constants:" in map_rendered
        assert "validation gates:" in map_rendered

        context_text, sources = m.render_motoko_codebase_context(
            "How should Motoko refactor its codebase command handlers?"
        )
        assert context_text == ""
        assert sources == []

        conv = m.new_conversation("Code query")
        command = m.shared_command_request("/code-query Motoko skill command implementation", conv)
        assert command is not None
        assert command.kind == m.COMMAND_KIND_REPORT
        _label, run = command
        assert "Motoko code query:" in run()


def test_disabled_codebase_context_never_runs_lookup(m):
    with isolated_state():
        event = threading.Event()
        event.set()
        with patch.object(m, "motoko_code_query", side_effect=AssertionError("disabled code lookup")):
            assert m.render_motoko_codebase_context(
                "How should Motoko refactor its codebase command handlers?", cancel_event=event,
            ) == ("", [])


def test_code_query_report_command_honors_cancel_event(m):
    with isolated_state():
        conv = m.new_conversation("Code query cancel")
        command = m.shared_command_request("/code-query Motoko skill command implementation", conv)
        assert command is not None
        assert command.kind == m.COMMAND_KIND_REPORT
        _label, run = command
        event = threading.Event()
        event.set()
        try:
            m.run_command_callable(run, cancel_event=event)
        except m.WorkPaused as exc:
            assert exc.work_kind == "retrieval"
        else:
            raise AssertionError("/code-query report should honor a pre-set cancel event")


def test_self_improvement_eval_checks_codebase_skill_and_scanner(m):
    with isolated_state():
        report = m.run_self_improvement_eval()
        assert report["schema"] == "motoko-self-improvement-eval-v1"
        assert report["status"] == "pass"
        names = {row.get("name") for row in report.get("checks", [])}
        assert "code_query_finds_commands_symbols_tests" in names
        assert "self_improvement_umbrella_skills_present" in names
        assert "engineering_skills_disabled" in names
        assert "motoko_codebase_skill_disabled" in names
        assert "code_map_command_traces_link_tests" in names
        assert "code_map_command_handlers_resolved" in names
        assert "code_map_relationships_present" in names
        assert "code_map_schema_constants_present" in names
        assert "code_query_finds_schema_constants" in names
        assert "code_query_finds_root_hotspots" in names
        assert "code_query_finds_traces_and_services" in names
        assert "code_map_cancellation_paths_present" in names
        assert "code_query_finds_cancellation_paths" in names
        assert "code_map_model_route_paths_present" in names
        assert "code_query_finds_model_route_paths" in names
        assert "code_map_artifact_families_present" in names
        assert "code_query_finds_artifact_families" in names
        assert "code_map_artifact_lifecycle_paths_present" in names
        assert "code_query_finds_artifact_lifecycle_paths" in names
        assert "code_query_finds_feedback_eval_curator_path" in names
        assert "skill_scanner_detects_risky_script" in names
        curator_check = next(
            row
            for row in report.get("checks", [])
            if row.get("name") == "code_query_finds_feedback_eval_curator_path"
        )
        assert curator_check.get("status") == "pass"
        assert (
            "test_skill_curator_uses_saved_feedback_eval_fixtures"
            in curator_check.get("evidence", {}).get("tests", [])
        )
        umbrella = next(row for row in report.get("checks", []) if row.get("name") == "engineering_skills_disabled")
        selected = umbrella.get("evidence", {}).get("selected", {})
        assert selected and all(not set(rows).intersection(selected) for rows in selected.values())
        docs_check = next(row for row in report.get("checks", []) if row.get("name") == "self_improvement_docs_present")
        assert "docs/motoko-self-improvement-playbook.md" in docs_check.get("evidence", {}).get("docs", [])
        rendered = m.format_self_improvement_eval(report)
        assert "self-improvement eval:" in rendered
        assert "status: pass" in rendered

        conv = m.new_conversation("Self eval")
        command = m.shared_command_request("/self-eval", conv)
        assert command is not None
        assert command.kind == m.COMMAND_KIND_REPORT
        _label, run = command
        assert "self-improvement eval:" in run()


def test_skill_scan_reports_script_risks(m):
    with isolated_state():
        m.learn_skill_text(
            "risky-skill",
            description="Risky skill",
            body="Use the helper in scripts/clean.py after review.",
        )
        m.manage_skill_text(
            action="write_file",
            name="risky-skill",
            file_path="scripts/clean.py",
            file_content="import subprocess\nsubprocess.run(['true'])\n",
        )
        report = m.skill_scan_report("risky-skill")
        assert report["status"] == "review"
        text = m.format_skill_scan("risky-skill")
        assert "subprocess_import" in text
        assert "subprocess_call" in text

        suite = m.format_skill_scan()
        assert "risky-skill" in suite
        conv = m.new_conversation("Skill scan")
        command = m.shared_command_request("/skill scan risky-skill", conv)
        assert command is not None
        assert command.kind == m.COMMAND_KIND_REPORT
        _label, run = command
        assert "skill scan: risky-skill" in run()


def test_skill_review_signal_recognizes_skill_candidate_language(m):
    with isolated_state():
        conv = m.new_conversation("Skill candidate")
        conv["messages"] = [
            {"role": "user", "content": "This pattern is worth turning into a skill for next time."},
            {"role": "assistant", "content": "I will treat it as reusable procedural knowledge."},
        ]
        reasons = m.skill_review_triggers(conv, message_count=len(conv["messages"]), last_skill=0)
        assert any(reason.startswith("explicit-signal:worth turning into a skill") for reason in reasons)


def test_interrupted_maintenance_resume(m):
    with isolated_state():
        conv = m.new_conversation("Resume")
        conv["id"] = "resume"
        write_conversation(m, conv)
        state = m.begin_maintenance_state(conv)
        update = dict(state)
        update["retry_count"] = 0
        m.write_maintenance_state(update)
        should_resume, note = m.resume_interrupted_maintenance(conv)
        assert should_resume
        assert "resuming" in note
        assert m.read_maintenance_state()["retry_count"] == 1

        deferred = m.begin_maintenance_state(conv)
        deferred["status"] = "deferred"
        deferred["phase"] = "memory: deferred"
        deferred["retry_after_seconds"] = 15
        m.write_maintenance_state(deferred)
        should_resume, note = m.resume_interrupted_maintenance(conv)
        assert should_resume
        assert "resuming" in note
        assert m.read_maintenance_state()["status"] == "resuming"


def test_other_conversation_maintenance_is_quietly_abandoned(m):
    with isolated_state():
        conv = m.new_conversation("Current")
        conv["id"] = "current"
        other = m.new_conversation("Other")
        other["id"] = "other"
        state = m.begin_maintenance_state(other)
        m.write_maintenance_state(state)

        should_resume, note = m.resume_interrupted_maintenance(conv)
        assert not should_resume
        assert note is None
        abandoned = m.read_maintenance_state()
        assert abandoned["status"] == "abandoned"
        assert abandoned["conversation_id"] == "other"
        assert abandoned["abandoned_reason"] == "opened different conversation"


def test_profile_dossier(m):
    with isolated_state():
        conv = m.new_conversation("Profile source")
        conv["id"] = "profile-conv"
        conv["messages"] = [{"role": "user", "content": "I care about craftsmanship."}]
        m.save_conversation(conv)
        m.add_memory("The user values craftsmanship.", source="test", conversation_id=conv["id"])

        old_quiet = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: "Stable preferences\n- The user values craftsmanship."
            profile = m.refresh_profile_dossier()
            assert "craftsmanship" in profile["text"]
            text, sources = m.render_profile_with_sources()
            assert "craftsmanship" in text
            assert sources[0]["kind"] == "profile"
        finally:
            m.quiet_model = old_quiet


def test_memory_source_lifecycle_next_prompt_and_restart(m):
    with isolated_state():
        old_quiet, old_summarize, old_ranked = m.quiet_model, m.summarize_blocks, m.ranked_memories
        try:
            old = "The user prefers synthetic violet."
            corrected = "The user prefers synthetic amber."
            m.add_memory(old)
            mid = m.load_memories()[0]["id"]
            m.quiet_model = lambda *args, **kwargs: old
            profile = m.refresh_profile_dossier()
            m.summarize_blocks = lambda *args, **kwargs: old
            # A dossier whose only memory dependency is inherited via profile.
            m.ranked_memories = lambda *args, **kwargs: []
            dossier = m.build_memory_dossier("synthetic colors")
            assert dossier["source_memories"] == []
            assert mid in dossier["source_dependencies"]["memories"]
            m.ranked_memories = old_ranked
            conv = m.new_conversation("Synthetic preference")
            # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
            conv["context_profile"] = "legacy"
            m.attach_context_item(conv, m.context_item_from_dossier(dossier))
            prompt, sources = m.build_system_prompt_and_sources(conv, "What synthetic color do I prefer?")
            assert old in prompt and any(row.get("kind") == "profile" for row in sources)
            m.edit_memory_text(mid, corrected)
            assert m.profile_refresh_due({"memory_count": 1})
            for module in (m, load_motoko()):
                prompt, sources = module.build_system_prompt_and_sources(conv, "What synthetic color do I prefer?")
                assert old not in prompt and corrected in prompt
                assert not any(row.get("kind") in {"profile", "dossier", "dossier-memory"} for row in sources)
                assert old not in json.dumps(conv["context_items"])
            m.forget_memory_text(mid)
            prompt, _sources = m.build_system_prompt_and_sources(conv, "What synthetic color do I prefer?")
            assert old not in prompt and corrected not in prompt
            assert m.load_profile_dossier() is None
            assert m.retrieve_from_dossier(dossier, "colors")[1] == []
            assert profile["memory_ids"] == [mid]
        finally:
            m.quiet_model, m.summarize_blocks, m.ranked_memories = old_quiet, old_summarize, old_ranked


def test_memory_source_lifecycle_preserves_unrelated_evidence(m):
    with isolated_state():
        old_quiet = m.quiet_model
        try:
            independent = m.new_conversation("Independent source")
            independent["messages"] = [{"role": "user", "content": "Keep independent evidence."}]
            m.save_conversation(independent)
            m.add_memory("Retain the synthetic compass.")
            retained = m.load_memories()[0]
            m.quiet_model = lambda *args, **kwargs: "Retain the synthetic compass."
            profile = m.refresh_profile_dossier()
            m.add_memory("Forget the unrelated synthetic sundial.")
            unrelated = m.load_memories()[-1]["id"]
            m.forget_memory_text(unrelated)
            assert m.load_profile_dossier() == profile
            assert m.load_conversation_if_exists(independent["id"])["messages"] == independent["messages"]
            assert m.load_memories()[0]["id"] == retained["id"]
        finally:
            m.quiet_model = old_quiet


def test_memory_source_lifecycle_rejects_source_changes_during_build(m):
    with isolated_state():
        old_quiet, old_summarize = m.quiet_model, m.summarize_blocks
        try:
            m.add_memory("Original synthetic preference.")
            mid = m.load_memories()[0]["id"]
            def mutate(*args, **kwargs):
                m.edit_memory_text(mid, "Corrected synthetic preference.")
                return "Original synthetic preference."
            m.quiet_model = mutate
            try:
                m.refresh_profile_dossier()
                raise AssertionError("stale profile was published")
            except m.WorkPaused:
                pass
            assert not m.profile_path().exists()
            m.edit_memory_text(mid, "Original synthetic preference.")
            m.summarize_blocks = mutate
            try:
                m.build_memory_dossier("synthetic preference")
                raise AssertionError("stale dossier was published")
            except m.WorkPaused:
                pass
            assert m.list_dossiers(include_stale=True) == []
        finally:
            m.quiet_model, m.summarize_blocks = old_quiet, old_summarize


def test_memory_source_legacy_migration_and_resumable_rebuild(m):
    with isolated_state():
        old_quiet, old_summarize = m.quiet_model, m.summarize_blocks
        try:
            m.add_memory("Current synthetic preference.")
            m.atomic_write(m.profile_path(), json.dumps({"text": "Unknown legacy preference."}))
            for idx in range(3):
                m.atomic_write(m.dossier_path(f"legacy-{idx}"), json.dumps({
                    "id": f"legacy-{idx}", "query": "synthetic preference", "summary": "Unknown legacy preference.",
                }))
            assert m.load_profile_dossier() is None and m.list_dossiers() == []
            m.migrate_memory_source_artifacts(limit=1)
            jobs = m.memory_source_jobs_dir()
            assert len(list(jobs.glob("dossier-*.json"))) == 1
            m.migrate_memory_source_artifacts(limit=1)
            assert len(list(jobs.glob("dossier-*.json"))) == 2
            m.migrate_memory_source_artifacts(limit=1)
            assert len(list(jobs.glob("dossier-*.json"))) == 3
            m.quiet_model = lambda *args, **kwargs: "Current synthetic preference."
            m.summarize_blocks = lambda *args, **kwargs: "Current synthetic preference."
            phases = []
            m.rebuild_memory_source_artifacts(limit=1, phase_callback=phases.append)
            assert m.load_profile_dossier() is not None
            assert phases[0].startswith("bg-heavy:")
            m.rebuild_memory_source_artifacts(limit=1)
            assert len(m.list_dossiers()) == 1
            # A new module resumes the same durable queue without repeating
            # completed model work; filenames and attached IDs stay stable.
            restarted = load_motoko()
            restarted.summarize_blocks = m.summarize_blocks
            restarted.quiet_model = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("profile rebuilt twice"))
            restarted.rebuild_memory_source_artifacts(limit=2)
            assert len(restarted.list_dossiers()) == 3
            assert all(row["summary"] == "Current synthetic preference." for row in restarted.list_dossiers())
        finally:
            m.quiet_model, m.summarize_blocks = old_quiet, old_summarize


def test_memory_source_summary_checkpoints_survive_interruption(m):
    with isolated_state() as tmp:
        old_summarize, old_route, old_slots = m.summarize_text, m.model_route, m.summary_reduction_worker_slots
        calls = []
        try:
            m.model_route = lambda route: {"route": route, "model": "synthetic", "ctx_size": 4096,
                                          "endpoint": "http://127.0.0.1:9/v1/chat/completions"}
            m.summary_reduction_worker_slots = lambda route: [route]
            fail = {"enabled": True}
            def summarize(label, text, instruction, **kwargs):
                calls.append(label)
                if "batch 2/3" in label and fail["enabled"]:
                    raise m.WorkPaused("synthetic interruption", work_kind="dossier")
                return "synthetic summary"
            m.summarize_text = summarize
            checkpoint = tmp / "checkpoints"
            kwargs = {"checkpoint_dir": checkpoint, "route": m.MODEL_ROUTE_MEMORY}
            blocks = ["A" * 2000, "B" * 2000, "C" * 2000]
            try:
                m.summarize_blocks("synthetic", blocks, "Be faithful", **kwargs)
                raise AssertionError("expected interruption")
            except m.WorkPaused:
                pass
            assert len(list(checkpoint.glob("*.json"))) == 1
            fail["enabled"] = False
            m.summarize_blocks("synthetic", blocks, "Be faithful", **kwargs)
            assert calls.count("synthetic summary batch 1/3 round 1") == 1
            assert calls.count("synthetic summary batch 2/3 round 1") == 2
            before = len(calls)
            m.summarize_blocks("synthetic", blocks, "Be faithful", **kwargs)
            assert len(calls) == before
            m.summarize_blocks("synthetic", ["Z" * 2000] + blocks[1:], "Be faithful", **kwargs)
            assert calls.count("synthetic summary batch 1/3 round 1") == 2
            before = len(calls)
            m.model_route = lambda route: {"route": route, "model": "synthetic", "ctx_size": 8192,
                                          "endpoint": "http://127.0.0.1:9/v1/chat/completions"}
            m.summarize_blocks("synthetic", blocks, "Be faithful", **kwargs)
            assert len(calls) > before, "context changes must invalidate summary checkpoints"
        finally:
            m.summarize_text, m.model_route, m.summary_reduction_worker_slots = old_summarize, old_route, old_slots


def test_memory_source_jobs_resume_pause_and_skip_deleted_targets(m):
    with isolated_state():
        old_quiet = m.quiet_model
        try:
            m.add_memory("Synthetic source.")
            m.atomic_write(m.profile_path(), json.dumps({"text": "Legacy source."}))
            m.migrate_memory_source_artifacts(limit=1)
            path = m.memory_source_jobs_dir() / "profile-profile.json"
            def paused(*args, **kwargs):
                raise m.WorkPaused("synthetic interruption", work_kind="profile")
            m.quiet_model = paused
            try:
                m.rebuild_memory_source_artifacts(limit=1)
                raise AssertionError("expected pause")
            except m.WorkPaused:
                pass
            assert m.read_memory_source_job(path)["status"] == "paused"
            restarted = load_motoko()
            restarted.quiet_model = lambda *args, **kwargs: "Synthetic source."
            restarted.rebuild_memory_source_artifacts(limit=1)
            assert restarted.read_memory_source_job(path)["status"] == "completed"
            assert restarted.read_memory_source_job(path)["attempts"] == 2
            m.atomic_write(m.dossier_path("deleted"), json.dumps({"id": "deleted", "query": "synthetic", "summary": "legacy"}))
            m.migrate_memory_source_artifacts(limit=1)
            m.dossier_path("deleted").unlink()
            for _ in range(4):
                m.rebuild_memory_source_artifacts(limit=1)
            assert not m.dossier_path("deleted").exists()
            assert m.read_memory_source_job(m.memory_source_jobs_dir() / "dossier-deleted.json")["status"] == "completed"
        finally:
            m.quiet_model = old_quiet


def test_memory_source_empty_rebuilds_finish_without_model_calls(m):
    with isolated_state():
        m.add_memory("A now-forgotten synthetic preference.")
        memory_id = m.load_memories()[0]["id"]
        m.atomic_write(m.profile_path(), json.dumps({"text": "Legacy preference."}))
        m.atomic_write(m.dossier_path("empty"), json.dumps({"id": "empty", "query": "preference", "summary": "Legacy preference."}))
        m.forget_memory_text(memory_id)
        with patch.object(m, "quiet_model", side_effect=AssertionError("empty profile called model")), patch.object(m, "summarize_blocks", side_effect=AssertionError("empty dossier called model")):
            m.migrate_memory_source_artifacts(limit=10)
            for _ in range(5):
                m.rebuild_memory_source_artifacts(limit=2)
        assert m.load_profile_dossier()["status"] == "empty"
        dossier = m.load_dossier_if_exists("empty")
        assert dossier["status"] == "empty" and dossier["summary"] == ""
        assert dossier["source_memories"] == dossier["source_conversations"] == []
        for name in ("profile-profile", "dossier-empty"):
            assert m.read_memory_source_job(m.memory_source_jobs_dir() / (name + ".json"))["status"] == "completed"
        assert "Legacy preference." not in m.format_dossier_report(dossier, evidence=True)


def test_memory_source_rebuild_does_not_resurrect_deleted_target(m):
    with isolated_state():
        m.add_memory("A current synthetic preference.")
        target = {"id": "deleted-during-model", "query": "preference", "summary": "Obsolete preference."}
        m.atomic_write(m.dossier_path(target["id"]), json.dumps(target))
        def delete_dossier(*args, **kwargs):
            m.dossier_path(target["id"]).unlink()
            return "A current synthetic preference."
        with patch.object(m, "summarize_blocks", side_effect=delete_dossier):
            try:
                m.build_memory_dossier("preference", replace_id=target["id"])
                raise AssertionError("deleted target was published again")
            except m.WorkPaused:
                pass
        assert not m.dossier_path(target["id"]).exists()
        profile = {"text": "Obsolete profile."}
        m.atomic_write(m.profile_path(), json.dumps(profile))
        def delete_profile(*args, **kwargs):
            m.profile_path().unlink()
            return "A current synthetic preference."
        with patch.object(m, "quiet_model", side_effect=delete_profile):
            try:
                m.refresh_profile_dossier(replace_snapshot=profile)
                raise AssertionError("deleted profile was published again")
            except m.WorkPaused:
                pass
        assert not m.profile_path().exists()


def test_memory_source_failed_profile_cannot_starve_dossiers(m):
    with isolated_state():
        m.add_memory("A current synthetic preference.")
        m.atomic_write(m.profile_path(), json.dumps({"text": "Legacy profile."}))
        for idx in range(7):
            m.atomic_write(m.dossier_path(f"fair-{idx}"), json.dumps({"id": f"fair-{idx}", "query": "preference", "summary": "Legacy dossier."}))
        for _ in range(10):
            m.migrate_memory_source_artifacts(limit=1)
        def summarize(label, *args, **kwargs):
            if label == "profile dossier":
                raise RuntimeError("synthetic unavailable route")
            return "Current dossier."
        with patch.object(m, "summarize_blocks", side_effect=summarize):
            for _ in range(35):
                m.rebuild_memory_source_artifacts(limit=1)
        assert len(m.list_dossiers()) == 7
        assert m.read_memory_source_job(m.memory_source_jobs_dir() / "profile-profile.json")["status"] == "deferred"


def test_memory_source_directory_discovery_is_bounded_and_restartable(m):
    from motoko_core import memory_sources as source_core
    with isolated_state() as tmp:
        directory = tmp / "bounded-scan"
        directory.mkdir()
        for idx in range(21):
            (directory / f"{idx:03d}.json").write_text("{}")
        cursor = tmp / "scan-cursor.json"
        visited = []
        examined = []
        original_scandir = source_core.os.scandir
        class CountedIterator:
            def __init__(self, path):
                self.iterator = original_scandir(path)
            def __next__(self):
                examined.append(1)
                return next(self.iterator)
            def close(self):
                self.iterator.close()
        kwargs = {"limit": 3, "load_cursor": m.read_memory_source_job, "save_cursor": m.write_memory_source_job}
        with patch.object(source_core.os, "scandir", CountedIterator):
            for step in range(25):
                before = len(examined)
                visited.extend(source_core.bounded_directory_paths(directory, cursor, **kwargs))
                assert len(examined) - before <= 3
                if step == 2:
                    # Lose process-local discovery state, retaining only the
                    # durable last name. Seeking must respect the same budget.
                    source_core._directory_scans.pop((str(directory), str(cursor)))["iterator"].close()
        assert {path.name for path in visited} == {f"{idx:03d}.json" for idx in range(21)}


def test_memory_source_checkpoints_isolate_revisions_and_cleanup(m):
    with isolated_state():
        owner = m.new_conversation("Checkpoint owner")
        owner["messages"] = [{"role": "user", "content": "Independent original evidence."}]
        m.save_conversation(owner)
        m.add_memory("Original synthetic preference.")
        memory_id = m.load_memories()[0]["id"]
        target = {"id": "checkpoint-target", "query": "preference", "summary": "Legacy dossier."}
        m.atomic_write(m.dossier_path(target["id"]), json.dumps(target))
        checkpoint_dir = m.memory_source_jobs_dir()
        dependencies = m.memory_source_dependencies(m.load_memories(), [])
        kwargs = {"checkpoint_dir": checkpoint_dir, "checkpoint_sources": dependencies,
                  "checkpoint_owner": owner["id"], "checkpoint_artifact": target["id"]}
        with patch.object(m, "summarize_text", return_value="Synthetic partial summary.") as model:
            m.summarize_blocks("source check", ["Unchanged block."], "Be faithful", **kwargs)
            m.summarize_blocks("source check", ["Unchanged block."], "Be faithful", **kwargs)
            assert model.call_count == 1
            m.edit_memory_text(memory_id, "Corrected synthetic preference.")
            kwargs["checkpoint_sources"] = m.memory_source_dependencies(m.load_memories(), [])
            m.summarize_blocks("source check", ["Unchanged block."], "Be faithful", **kwargs)
            assert model.call_count == 2
        assert len(list(checkpoint_dir.glob("checkpoint-*.json"))) == 2
        for _ in range(10):
            m.migrate_memory_source_artifacts(limit=2)
        checkpoints = list(checkpoint_dir.glob("checkpoint-*.json"))
        assert len(checkpoints) == 1
        assert m.read_memory_source_job(checkpoints[0])["source_dependencies"] == kwargs["checkpoint_sources"]
        unrelated = checkpoint_dir / "checkpoint-unrelated.json"
        m.write_memory_source_job(unrelated, {"schema": "memory-summary-checkpoint-v1", "text": "Unrelated checkpoint.", "source_dependencies": m.memory_source_dependencies([], [])})
        report = m.delete_conversation_and_artifacts(owner)
        assert report["memory_source_jobs_deleted"] == 1
        assert unrelated.exists() and not checkpoints[0].exists()
        assert m.load_memories()[0]["id"] == memory_id


def test_memory_source_transitive_manifests_and_reports_withhold_stale_text(m):
    with isolated_state():
        m.add_memory("Old synthetic constellation.")
        memory_id = m.load_memories()[0]["id"]
        with patch.object(m, "quiet_model", return_value="Old synthetic constellation."), patch.object(m, "summarize_blocks", return_value="Old synthetic constellation."):
            profile = m.refresh_profile_dossier()
            dossier = m.build_memory_dossier("constellation")
        # Even an incomplete inherited manifest cannot bypass profile freshness.
        incomplete = json.loads(json.dumps(dossier))
        incomplete["source_memories"] = []
        incomplete["source_dependencies"]["memories"] = {}
        assert m.memory_artifact_stale_reason(incomplete)
        m.edit_memory_text(memory_id, "Corrected synthetic constellation.")
        assert "Old synthetic constellation." not in m.format_profile()
        assert "Old synthetic constellation." not in m.format_dossier_report(dossier, evidence=True)
        assert "Old synthetic constellation." not in m.format_dossiers_text()
        assert "Old synthetic constellation." not in json.dumps(m.build_context_catalog())
        assert m.load_dossier_if_exists(dossier["id"]) is None
        assert m.memory_artifact_stale_reason(incomplete)
        conv = {"id": "revision-only", "messages": [], "history_revision": 1}
        dependencies = m.memory_source_dependencies([], [conv])
        changed = {**conv, "history_revision": 2, "last_sources": [{"kind": "memory"}], "queued_prompts": ["next"]}
        assert not m.memory_dependency_status_core(dependencies, memories={}, conversation_loader=lambda _key: changed, profile_loader=lambda: None)


def test_memory_source_publication_and_conversation_deletion_share_lock(m):
    with isolated_state():
        owner = m.new_conversation("Publication owner")
        owner["messages"] = [{"role": "user", "content": "Synthetic owned evidence."}]
        m.save_conversation(owner)
        target = {"id": "locked-target", "query": "evidence", "summary": "Old evidence.", "owner_conversation_id": owner["id"]}
        path = m.dossier_path(target["id"])
        m.atomic_write(path, json.dumps(target))
        replacement = {**target, "summary": "Current evidence.", "source_dependencies": m.memory_source_dependencies([], [owner])}
        at_publication = threading.Event()
        release_publication = threading.Event()
        delete_started = threading.Event()
        delete_finished = threading.Event()
        failures = []
        original_write = m.durable_atomic_write
        def blocked_write(write_path, content):
            if write_path == path:
                at_publication.set()
                if not release_publication.wait(3):
                    raise AssertionError("publication barrier timed out")
            return original_write(write_path, content)
        def publish():
            try:
                m.publish_memory_source_artifact(path, replacement, replace_snapshot=target)
            except BaseException as exc:
                failures.append(exc)
        def delete():
            delete_started.set()
            try:
                m.delete_conversation_and_artifacts(owner)
            except BaseException as exc:
                failures.append(exc)
            finally:
                delete_finished.set()
        with patch.object(m, "durable_atomic_write", side_effect=blocked_write):
            publisher = threading.Thread(target=publish)
            deleter = threading.Thread(target=delete)
            publisher.start()
            try:
                assert at_publication.wait(3)
                deleter.start()
                assert delete_started.wait(3)
                assert not delete_finished.wait(0.05), "deletion crossed the publication lock"
            finally:
                release_publication.set()
                publisher.join(3)
                if deleter.ident is not None:
                    deleter.join(3)
        assert not publisher.is_alive() and not deleter.is_alive() and not failures, failures
        assert not path.exists() and m.load_conversation_if_exists(owner["id"]) is None


def test_memory_source_sync_failure_does_not_acknowledge_completion(m):
    from motoko_core import state as state_core
    with isolated_state():
        m.add_memory("Original durable synthetic preference.", source="synthetic")
        row = m.load_memories()[0]
        original_bytes = m.memories_path().read_bytes()
        job_path = m.memory_source_jobs_dir() / "sync-probe.json"
        with patch.object(state_core.os, "fsync", side_effect=OSError("synthetic storage sync failure")):
            for operation in (
                lambda: m.edit_memory_text(row["id"], "Changed synthetic preference."),
                lambda: m.forget_memory_text(row["id"]),
                lambda: m.write_memory_source_job(job_path, {"status": "completed"}),
            ):
                try:
                    operation()
                except OSError as exc:
                    assert "storage sync failure" in str(exc)
                else:
                    raise AssertionError("unsynced change was acknowledged")
        assert m.memories_path().read_bytes() == original_bytes
        assert not job_path.exists()


def test_memory_source_metadata_only_save_preserves_profile(m):
    with isolated_state():
        source = m.new_conversation("Stable source")
        source["messages"] = [{"role": "user", "content": "A stable synthetic observation."}]
        m.save_conversation(source)
        with patch.object(m, "quiet_model", return_value="A stable synthetic observation."):
            profile = m.refresh_profile_dossier()
        current = m.load_conversation_if_exists(source["id"])
        current["last_sources"] = [{"kind": "memory", "id": "metadata-only"}]
        current["queued_prompts"] = ["A queued question."]
        m.save_conversation(current)
        assert m.load_profile_dossier() == profile


def test_archived_sources_preserve_compaction_but_invalidate_edit_and_delete(m):
    from motoko_core.episodic_history import current_history_rows, history_rows, history_status
    with isolated_state():
        original = "The synthetic source code is VIOLET-914."
        corrected = "The synthetic source code is AMBER-628."
        source = m.new_conversation("Archived source")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        source["context_profile"] = "legacy"
        source["messages"] = [{"role": "user", "content": original}] + [
            {"role": "assistant", "content": f"Synthetic surrounding turn {index}."}
            for index in range(m.COMPACT_KEEP_MESSAGES + 1)
        ]
        m.save_conversation(source)
        path = m.conversation_path(source["id"])
        message_id = source["messages"][0]["message_id"]
        viewer = m.new_conversation("Independent viewer")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        viewer["context_profile"] = "legacy"
        with patch.object(m, "quiet_model", return_value=original):
            m.refresh_profile_dossier()
        prompt, receipts = m.build_system_prompt_and_sources(viewer, "Recall the synthetic source code.")
        assert original in prompt and any(row.get("kind") == "profile" for row in receipts)

        source["messages"][0]["content"] = corrected
        m.save_conversation(source)
        prompt, receipts = m.build_system_prompt_and_sources(viewer, "Recall the synthetic source code.")
        assert original not in prompt and not any(row.get("kind") == "profile" for row in receipts)
        versions = [row for row in history_rows(path) if row["message_id"] == message_id]
        assert {row["content"] for row in versions} == {original, corrected}
        assert current_history_rows(path, limit=1)[0]["content"] == corrected

        with patch.object(m, "quiet_model", return_value=corrected):
            m.refresh_profile_dossier()
        with patch.object(m, "quiet_model", return_value="A compacted synthetic continuity hint."):
            assert m.compact_conversation(source, quiet=True)
        assert len(source["messages"]) == m.COMPACT_KEEP_MESSAGES
        prompt, receipts = m.build_system_prompt_and_sources(viewer, "Recall the synthetic source code.")
        assert corrected in prompt and any(row.get("kind") == "profile" for row in receipts)
        assert current_history_rows(path, limit=1)[0]["content"] == corrected
        assert history_status(path)["messages"] == m.COMPACT_KEEP_MESSAGES + 2

        m.delete_conversation_and_artifacts(source)
        assert history_status(path)["status"] == "deleted" and history_rows(path) == []
        restarted = load_motoko()
        prompt, receipts = restarted.build_system_prompt_and_sources(viewer, "Recall the synthetic source code.")
        assert original not in prompt and corrected not in prompt
        assert not any(row.get("kind") == "profile" for row in receipts)


def test_memory_source_rebuild_completion_rechecks_sources(m):
    with isolated_state():
        m.add_memory("Original synthetic observation.")
        memory_id = m.load_memories()[0]["id"]
        m.atomic_write(m.profile_path(), json.dumps({"text": "Legacy observation."}))
        m.migrate_memory_source_artifacts(limit=1)
        original_refresh = m.refresh_profile_dossier
        def refresh_then_edit(**kwargs):
            result = original_refresh(**kwargs)
            m.edit_memory_text(memory_id, "Corrected synthetic observation.")
            return result
        with patch.object(m, "quiet_model", return_value="Original synthetic observation."), patch.object(m, "refresh_profile_dossier", side_effect=refresh_then_edit):
            notes = m.rebuild_memory_source_artifacts(limit=1)
        assert m.load_profile_dossier() is None
        job = m.read_memory_source_job(m.memory_source_jobs_dir() / "profile-profile.json")
        assert job["status"] == "pending"
        assert not any("completed" in note for note in notes)


def test_project_scope_filters_memory_and_profile_context(m):
    with isolated_state():
        current = m.new_conversation("Current project")
        current["id"] = "current-project"
        m.save_conversation(current)
        other = m.new_conversation("Other project")
        other["id"] = "other-project"
        other["project"] = {"kind": "git", "root": "/tmp/not-this-project"}
        m.save_conversation(other)

        m.add_memory("Current project craft note.", source="test", conversation_id=current["id"])
        m.add_memory("Other project craft note.", source="test", conversation_id=other["id"])
        m.add_memory("Global craft preference.", source="test")

        scope = m.project_scope_for_request(current, "craft")
        text, sources = m.render_memories_with_sources(current, "craft", project_scope=scope)
        assert "Current project craft note" in text
        assert "Global craft preference" in text
        assert "Other project craft note" not in text
        assert not any(source.get("conversation_id") == other["id"] for source in sources)

        other_profile = {
            "updated": m.now(),
            "memory_ids": [],
            "conversation_ids": [other["id"]],
            "text": "Other project profile material.",
        }
        m.atomic_write(m.profile_path(), json.dumps(other_profile, ensure_ascii=False, indent=2) + "\n")
        profile_text, profile_sources = m.render_profile_with_sources(project_scope=scope)
        assert "Other project profile material" not in profile_text
        assert profile_sources == []


def test_core_profile_rendering_is_injectable(m):
    profile = {
        "updated": "2026-05-23T00:00:00+00:00",
        "memory_ids": ["mem-1", "mem-2"],
        "conversation_ids": ["conv-1"],
        "text": "The user values grounded retrieval.",
    }

    text, sources = m.render_profile_with_sources_core(profile)
    report = m.format_profile_dossier(profile)

    assert text == "The user values grounded retrieval."
    assert sources == [
        {
            "kind": "profile",
            "updated": "2026-05-23T00:00:00+00:00",
            "memory_count": 2,
            "conversation_count": 1,
        }
    ]
    assert "memories: 2" in report
    assert "conversations: 1" in report
    assert m.render_profile_with_sources_core(None)[1] == []
    assert "No profile dossier yet" in m.format_profile_dossier(None)


def test_core_profile_project_scope_matching_is_service_owned(m):
    profile = {"conversation_ids": ["conv-1", "conv-2"]}
    roots_by_conversation = {
        "conv-1": {"/tmp/project"},
        "conv-2": {"/tmp/project/sub"},
        "other": {"/tmp/other"},
    }

    def roots_match(roots, project_roots):
        return any(
            str(root) == str(project_root)
            or str(root).startswith(str(project_root).rstrip("/") + "/")
            for root in roots
            for project_root in project_roots
        )

    assert m.profile_matches_project_scope_core(
        profile,
        project_roots={"/tmp/project"},
        conversation_roots=lambda conversation_id: roots_by_conversation.get(conversation_id),
        roots_match=roots_match,
    )
    assert not m.profile_matches_project_scope_core(
        {"conversation_ids": ["conv-1", "other"]},
        project_roots={"/tmp/project"},
        conversation_roots=lambda conversation_id: roots_by_conversation.get(conversation_id),
        roots_match=roots_match,
    )
    assert not m.profile_matches_project_scope_core(
        {"conversation_ids": ["missing"]},
        project_roots={"/tmp/project"},
        conversation_roots=lambda conversation_id: roots_by_conversation.get(conversation_id),
        roots_match=roots_match,
    )
    assert m.profile_matches_project_scope_core(
        {"conversation_ids": ["missing"]},
        project_roots=set(),
        conversation_roots=lambda _conversation_id: None,
        roots_match=roots_match,
    )
    assert m.profile_matches_project_scope_core(
        {"text": "global profile"},
        project_roots={"/tmp/project"},
        conversation_roots=lambda _conversation_id: None,
        roots_match=roots_match,
    )


def test_core_profile_source_material_is_service_owned(m):
    memories = [
        {"id": "mem-1", "text": "The user values careful craftsmanship.", "importance": 4},
        {"id": "mem-2", "text": "Motoko should be inspectable."},
    ]
    conversations = [
        {"id": "conv-1", "title": "Useful", "updated": "2026-06-01T00:00:00+00:00"},
        {"id": "conv-empty", "title": "Empty", "updated": "2026-06-01T01:00:00+00:00"},
    ]
    recall_by_id = {
        "conv-1": "Grounded retrieval and source visibility matter.",
        "conv-empty": "",
    }

    text, memory_ids, conversation_ids = m.profile_source_material_core(
        memories,
        conversations,
        conversation_text=lambda conv: recall_by_id.get(conv.get("id", ""), ""),
        memory_default_importance=3,
        conversation_excerpt_chars=80,
    )

    assert "Durable memories:" in text
    assert "[mem-1; i4] The user values careful craftsmanship." in text
    assert "[mem-2; i3] Motoko should be inspectable." in text
    assert "conversation:conv-1 title:Useful" in text
    assert "Grounded retrieval and source visibility matter." in text
    assert "conv-empty" not in text
    assert memory_ids == ["mem-1", "mem-2"]
    assert conversation_ids == ["conv-1"]

    cancel_calls = {"count": 0}

    def check_cancelled():
        cancel_calls["count"] += 1
        if cancel_calls["count"] >= 2:
            raise RuntimeError("profile source cancelled")

    try:
        m.profile_source_material_core(
            memories,
            conversations,
            conversation_text=lambda conv: recall_by_id.get(conv.get("id", ""), ""),
            memory_default_importance=3,
            check_cancelled=check_cancelled,
        )
        raise AssertionError("profile source material should honor cancellation")
    except RuntimeError as exc:
        assert "profile source cancelled" in str(exc)


def test_memory_dossier(m):
    with isolated_state():
        conv = m.new_conversation("Dossier source")
        conv["id"] = "dossier-conv"
        conv["messages"] = [{"role": "user", "content": "I want careful craftsmanship in Motoko."}]
        m.save_conversation(conv)
        m.add_memory("The user values careful craftsmanship.", source="test", conversation_id=conv["id"])

        old_summarize = m.summarize_blocks
        try:
            m.summarize_blocks = lambda _label, blocks, _instruction, **_kwargs: "Dossier summary\n" + "\n".join(blocks)[:200]
            dossier = m.build_memory_dossier("craftsmanship")
            assert dossier["source_memory_count"] >= 1
            assert dossier["source_conversation_count"] >= 1
            assert "craftsmanship" in dossier["summary"]
            item = m.context_item_from_dossier(dossier)
            text, sources = m.render_context_with_sources([item], "craftsmanship")
            assert "Memory dossier" in text
            assert any(source.get("kind") == "dossier" for source in sources)
        finally:
            m.summarize_blocks = old_summarize


def test_core_dossier_formatters_are_injectable(m):
    dossier = {
        "id": "dossier-1",
        "created": "2026-05-23T00:00:00+00:00",
        "name": "Craft",
        "query": "craftsmanship",
        "summary": "Careful work.",
        "source_memory_count": 1,
        "source_conversation_count": 1,
        "source_memories": [{"id": "mem-1", "importance": 4, "score": 10, "excerpt": "Memory excerpt."}],
        "source_conversations": [{"id": "conv-1", "title": "Chat", "updated": "today", "excerpt": "Chat excerpt."}],
    }

    listing = m.format_dossiers_list([dossier])
    report = m.format_dossier_report_core(dossier, evidence=True)

    assert "dossier-1" in listing
    assert "1 memories" in listing
    assert "Craft [dossier-1]" in report
    assert "query> craftsmanship" in report
    assert "Memory Evidence:" in report
    assert "Memory excerpt." in report
    assert "Conversation Evidence:" in report
    assert m.format_dossiers_list([]) == "No memory dossiers yet."


def test_core_dossier_retrieval_is_injectable(m):
    dossier = {
        "id": "dossier-1",
        "name": "Craft",
        "query": "craftsmanship",
        "summary": "Careful work.",
        "source_memories": [
            {"id": "mem-other", "importance": 3, "score": 1, "source": "test", "excerpt": "Unrelated note."},
            {"id": "mem-hit", "importance": 5, "score": 9, "source": "test", "excerpt": "Grounded retrieval matters."},
        ],
        "source_conversations": [
            {"id": "conv-hit", "title": "Retrieval", "updated": "today", "selection": ["relevant"], "excerpt": "retrieval chat"},
        ],
    }

    text, sources = m.retrieve_from_dossier_core(dossier, "retrieval", max_chars=1000)

    assert "=== Memory dossier: Craft ===" in text
    assert text.index("mem-hit") < text.index("mem-other")
    assert "conversation:conv-hit" in text
    assert [source["kind"] for source in sources] == ["dossier", "dossier-memory", "dossier-memory", "dossier-conversation"]


def test_core_memory_dossier_source_material_is_service_owned(m):
    memories = [
        {
            "id": "mem-1",
            "text": "Grounded retrieval matters.",
            "source": "manual",
            "conversation_id": "conv-1",
            "created": "today",
            "importance": 5,
            "_score": 9,
            "_matched_terms": 2,
            "pinned": True,
        }
    ]
    conversations = [
        {
            "id": "conv-1",
            "title": "Retrieval chat",
            "created": "today",
            "updated": "later",
            "branch": "main",
            "_recall_score": 8,
            "_matched_terms": 1,
            "_selection_reasons": ["matched-snippet"],
            "recall": "Conversation excerpt.",
        }
    ]
    material = m.memory_dossier_source_material_core(
        memories=memories,
        conversations=conversations,
        profile={"updated": "now", "text": "Profile note."},
        excerpt_chars=100,
        max_source_chars=1000,
        memory_default_importance=3,
        conversation_text=lambda row: row["recall"],
    )

    assert material["profile_used"] is True
    assert material["source_memories"][0]["id"] == "mem-1"
    assert material["source_memories"][0]["pinned"] is True
    assert material["source_conversations"][0]["selection"] == ["matched-snippet"]
    assert material["blocks"][0].startswith("Fallible profile dossier")
    assert "Memory mem-1 importance=5" in material["blocks"][1]
    assert "score=" not in "\n".join(material["blocks"])
    assert "match=" not in "\n".join(material["blocks"])
    assert "Conversation conv-1 raw quotations" in material["blocks"][2]

    tiny = m.memory_dossier_source_material_core(
        memories=memories,
        conversations=conversations,
        profile={"updated": "now", "text": "Profile note."},
        excerpt_chars=100,
        max_source_chars=1,
        memory_default_importance=3,
        conversation_text=lambda row: row["recall"],
    )
    assert len(tiny["blocks"]) == 1
    assert tiny["source_memories"] == []
    assert tiny["source_conversations"] == []

    cancel_calls = {"count": 0}

    def check_cancelled():
        cancel_calls["count"] += 1
        if cancel_calls["count"] >= 2:
            raise RuntimeError("memory dossier material cancelled")

    try:
        m.memory_dossier_source_material_core(
            memories=memories,
            conversations=conversations,
            profile=None,
            excerpt_chars=100,
            max_source_chars=1000,
            memory_default_importance=3,
            conversation_text=lambda row: row["recall"],
            check_cancelled=check_cancelled,
        )
        raise AssertionError("memory dossier source material should honor cancellation")
    except RuntimeError as exc:
        assert "material cancelled" in str(exc)


def test_spinner_and_input_wrapping(m):
    old_term = os.environ.get("TERM")
    old_spinner = os.environ.get("MOTOKO_SPINNER")
    try:
        os.environ["TERM"] = "xterm-256color"
        os.environ.pop("MOTOKO_SPINNER", None)
        assert m.spinner_frames() == []
        os.environ["MOTOKO_SPINNER"] = "auto"
        assert m.spinner_frames() == ["/", "|", "\\", "-"]
        os.environ["MOTOKO_SPINNER"] = "braille"
        assert m.spinner_frames()[0] == "⠋"
    finally:
        if old_term is None:
            os.environ.pop("TERM", None)
        else:
            os.environ["TERM"] = old_term
        if old_spinner is None:
            os.environ.pop("MOTOKO_SPINNER", None)
        else:
            os.environ["MOTOKO_SPINNER"] = old_spinner

    rows, row_offset, col = m.fixed_prompt_input_display("abcdefghij", 10, 12)
    assert [m.strip_ansi(row) for row in rows] == ["> abcdefghij", "  "]
    assert row_offset == 1
    assert col == 3

    rows, row_offset, col = m.fixed_prompt_input_display("abcdefghijklmnopqrstuvwxyz", 5, 12)
    assert [m.strip_ansi(row) for row in rows] == [
        "> abcdefghij",
        "  klmnopqrst",
        "  uvwxyz",
    ]
    assert row_offset == 0
    assert col == 8

    rows, row_offset, col = m.fixed_prompt_input_display("ab界cdefghi", 3, 12)
    assert [m.strip_ansi(row) for row in rows] == ["> ab界cdefgh", "  i"]
    assert row_offset == 0
    assert col == 7

    rows, row_offset, col = m.fixed_prompt_input_display("alpha beta gamma", 16, 14)
    assert [m.strip_ansi(row).rstrip() for row in rows] == ["> alpha beta", "  gamma"]
    assert row_offset == 1
    assert col == 8


def test_phase_timer_key_ignores_progress_counters(m):
    left = "bg-heavy: vectorizing(model) batch 29/129 parallel 32 rows 2700/10525 eta 1m50s"
    right = "bg-heavy: vectorizing(model) batch 30/129 parallel 32 rows 2780/10525 eta 1m45s"
    assert m.phase_timer_key(left) == m.phase_timer_key(right)
    assert m.phase_timer_key(left) == "bg-heavy: vectorizing(model)"
    incremental = "bg-heavy: vectorizing(model) incremental reuse 9000 new 25 batch 1/2 parallel 32 rows 9012/9025 eta 2s"
    assert m.phase_timer_key(incremental) == "bg-heavy: vectorizing(model)"
    initial = "bg-heavy: vectorizing(model) initial new 160 batch 0/5 parallel 32 rows 0/160 eta ?"
    assert m.phase_timer_key(initial) == "bg-heavy: vectorizing(model)"
    resumed = "bg-heavy: vectorizing(model) resumed checkpoint reuse 80 new 80 batch 2/5 parallel 32 rows 80/160 eta 2m00s"
    assert m.phase_timer_key(resumed) == "bg-heavy: vectorizing(model)"
    elapsed = "bg-heavy: vectorizing(model) resumed checkpoint reuse 80 new 80 batch 2/5 parallel 32 rows 80/160 elapsed 5m00s eta 2m00s"
    assert m.phase_timer_key(elapsed) == "bg-heavy: vectorizing(model)"
    assert m.phase_timer_key("study: planning") != m.phase_timer_key(left)


def test_vector_progress_phase_is_content_free_and_finalizing(m):
    assert m.format_vector_progress_phase is format_vector_progress_phase_core
    line = format_vector_progress_phase_core(
        completed_batches=2,
        total_batches=5,
        active_parallelism=32,
        completed_rows=64,
        total_rows=160,
        eta_seconds=120,
    )
    assert line == "bg-heavy: vectorizing(model) batch 2/5 parallel 32 rows 64/160 eta 2m00s"
    assert "sample_notes" not in line
    assert "logbook" not in line

    incremental = format_vector_progress_phase_core(
        completed_batches=0,
        total_batches=1,
        active_parallelism=32,
        completed_rows=150,
        total_rows=160,
        eta_seconds=None,
        reused_rows=150,
        pending_rows=10,
    )
    assert incremental == "bg-heavy: vectorizing(model) incremental reuse 150 new 10 batch 0/1 parallel 32 rows 150/160 eta ?"

    initial = format_vector_progress_phase_core(
        completed_batches=0,
        total_batches=5,
        active_parallelism=32,
        completed_rows=0,
        total_rows=160,
        eta_seconds=None,
        refresh_mode="full",
        refresh_cause="missing",
    )
    assert initial == "bg-heavy: vectorizing(model) initial new 160 batch 0/5 parallel 32 rows 0/160 eta ?"

    resumed = format_vector_progress_phase_core(
        completed_batches=2,
        total_batches=5,
        active_parallelism=32,
        completed_rows=80,
        total_rows=160,
        eta_seconds=120,
        elapsed_seconds=300,
        reused_rows=80,
        pending_rows=80,
        refresh_mode="resumed",
        refresh_cause="checkpoint",
    )
    assert resumed == "bg-heavy: vectorizing(model) resumed checkpoint reuse 80 new 80 batch 2/5 parallel 32 rows 80/160 elapsed 5m00s eta 2m00s"

    finalizing = format_vector_progress_phase_core(
        completed_batches=5,
        total_batches=5,
        active_parallelism=32,
        completed_rows=160,
        total_rows=160,
        elapsed_seconds=420,
        state="finalizing",
    )
    assert finalizing == "bg-heavy: vectorizing finalizing rows 160/160 elapsed 7m00s"
    sanitized = m.sanitize_background_phase(
        "bg-heavy: vectorizing(model) sample_notes incremental reuse 150 new 10 batch 0/1 parallel 32 rows 150/160 elapsed 5m00s eta ?"
    )
    assert sanitized == "bg-heavy: vectorizing(model) incremental reuse 150 new 10 batch 0/1 parallel 32 rows 150/160 elapsed 5m00s eta ?"
    assert "sample_notes" not in sanitized
    sanitized_full = m.sanitize_background_phase(
        "bg-heavy: vectorizing(model) sample_notes full missing new 160 batch 0/5 parallel 32 rows 0/160 eta ?"
    )
    assert sanitized_full == "bg-heavy: vectorizing(model) full missing new 160 batch 0/5 parallel 32 rows 0/160 eta ?"
    sanitized_initial = m.sanitize_background_phase(
        "bg-heavy: vectorizing(model) sample_notes initial new 160 batch 0/5 parallel 32 rows 0/160 eta ?"
    )
    assert sanitized_initial == "bg-heavy: vectorizing(model) initial new 160 batch 0/5 parallel 32 rows 0/160 eta ?"


def test_safe_vector_progress_row_core_is_content_free_and_stale_aware(m):
    assert m.format_safe_vector_progress_row({"id": "x"}).startswith("- job:")
    now = dt.datetime(2026, 6, 1, 4, 30, 0, tzinfo=dt.timezone.utc)
    progress = {
        "id": "embedding-secret-logbook-sample_notes",
        "updated": "2026-06-01T04:20:00+00:00",
        "expected_rows": 100,
        "completed_rows": 25,
        "embedding_batch_size": 10,
        "embedding_parallelism": 8,
        "embedding_requested_parallelism": 32,
        "embedding_parallel_fallbacks": [{"from": 32, "to": 16}],
        "embedding_refresh_mode": "incremental",
        "embedding_refresh_cause": "source-change",
        "elapsed_seconds": 600,
        "eta_seconds": 300,
        "embedding_route": {"catalog_route": "qwen3-embedding-0b6"},
    }

    text = format_safe_vector_progress_row_core(progress, now=now, stale_seconds=300)

    assert "kind=vector" in text
    assert "state=stale" in text
    assert "rows=25/100" in text
    assert "batches=3/10" in text
    assert "fallbacks=1" in text
    assert "mode=incremental" in text
    assert "cause=source-change" in text
    assert "elapsed=10m00s" in text
    assert "eta=5m00s" in text
    assert "route=qwen3-embedding-0b6" in text
    assert "secret" not in text
    assert "logbook" not in text
    assert "sample_notes" not in text

    initial_text = format_safe_vector_progress_row_core(
        {
            "id": "embedding-initial",
            "updated": "2026-06-01T04:29:00+00:00",
            "expected_rows": 160,
            "completed_rows": 0,
            "embedding_batch_size": 32,
            "embedding_parallelism": 32,
            "embedding_requested_parallelism": 32,
            "embedding_refresh_mode": "full",
            "embedding_refresh_cause": "missing",
        },
        now=now,
        stale_seconds=300,
    )
    assert "mode=initial" in initial_text
    assert "cause=missing" not in initial_text


def test_vector_progress_timing_core_uses_checkpoint_elapsed_and_session_eta(_m=None):
    current = dt.datetime(2026, 6, 1, 4, 30, 0, tzinfo=dt.timezone.utc)
    assert (
        embedding_vector_elapsed_seconds_core(
            "2026-06-01T04:20:00+00:00",
            session_elapsed_seconds=12,
            now=current,
        )
        == 600
    )
    assert embedding_vector_elapsed_seconds_core("not-a-date", session_elapsed_seconds=12.8) == 12
    assert (
        embedding_vector_eta_seconds_core(
            total_rows=1000,
            completed_rows=250,
            session_start_completed_rows=100,
            session_elapsed_seconds=30,
        )
        == 150
    )
    assert (
        embedding_vector_eta_seconds_core(
            total_rows=1000,
            completed_rows=100,
            session_start_completed_rows=100,
            session_elapsed_seconds=30,
        )
        is None
    )
    assert (
        embedding_vector_eta_seconds_core(
            total_rows=1000,
            completed_rows=1000,
            session_start_completed_rows=100,
            session_elapsed_seconds=30,
        )
        is None
    )


def test_generated_title(m):
    with isolated_state():
        conv = m.new_conversation()
        conv["id"] = "title-test"
        conv["messages"] = [
            {"role": "user", "content": "I want Motoko to improve her memory UI."},
            {"role": "assistant", "content": "We can refine the terminal interface."},
            {"role": "user", "content": "Please focus on dossiers and better titles."},
            {"role": "assistant", "content": "I will add a generated title pass."},
        ]
        write_conversation(m, conv)
        old_quiet = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: 'Title: "Motoko memory title craft."'
            title = m.maybe_generate_conversation_title(conv, timeout=1)
            assert title == "Motoko memory title craft"
            assert conv["title"] == "Motoko memory title craft"
            assert conv["title_kind"] == "model"
            assert conv.get("title_generated")
        finally:
            m.quiet_model = old_quiet

        manual = m.new_conversation("Manual title")
        manual["messages"] = conv["messages"]
        assert not m.should_generate_conversation_title(manual)


def test_dropdown_scrolls_without_header(m):
    ui = object.__new__(m.MotokoTui)
    ui.dropdown_index = 9
    options = [
        {"label": f"/cmd-{idx}", "description": f"description {idx}", "value": f"/cmd-{idx}"}
        for idx in range(12)
    ]
    rows = [m.strip_ansi(row) for row in ui.dropdown_display(80, options)]
    assert len(rows) == 8
    assert not any("Suggestions" in row for row in rows)
    assert any("> /cmd-9" in row for row in rows)
    assert not any("/cmd-0" in row for row in rows)


def test_wall_timeout(m):
    start = time.monotonic()
    try:
        m.run_with_wall_timeout("slow task", 0.02, lambda: time.sleep(0.2))
    except TimeoutError as exc:
        assert "slow task timed out" in str(exc)
    else:
        raise AssertionError("slow task did not time out")
    assert time.monotonic() - start < 0.2


def test_help_about_and_explicit_memory(m):
    with isolated_state():
        help_text = m.format_help()
        assert "Session:" in help_text
        assert "Memory:" in help_text
        assert "/tips" in help_text
        assert "Enter or Esc" in help_text
        tips = m.format_tips()
        assert "Daily use:" in tips
        assert "/sources" in tips
        assert "Evals are specialized health checks" in tips
        about = m.format_about()
        assert "Motoko" in about
        assert "privacy- and security-conscious" in about
        assert "local corpora, memory, and repo review" in about
        assert "model badge:" in about
        assert "values: intelligence, competence, craft" in about
        assert "$$$$$_" in about
        assert about.index("$$$$$_") < about.index("Motoko")
        assert about.index("Motoko") < about.index("values:")
        assert about.index("values:") < about.index("version:")
        assert about.index("version:") < about.index("revision:")
        logo_rows = [m.strip_ansi(row) for row in m.format_about_header(width=90)[:6]]
        logo_left_pads = [len(row) - len(row.lstrip(" ")) for row in logo_rows]
        assert len(set(logo_left_pads)) == 1
        assert logo_left_pads == [0] * len(logo_left_pads)
        assert "Model routes:" not in about
        assert "assistant color:" not in about
        assert "spinner:" not in about
        assert m.explicit_memory_candidates("Please remember that I prefer small terminal UIs.") == [
            "I prefer small terminal UIs."
        ]
        conv = m.new_conversation("Memory request")
        saved = m.save_explicit_user_memories(
            "remember: I like Motoko to be careful with memories.",
            conv["id"],
        )
        assert saved == 1
        assert "careful with memories" in m.read_memory_rows()[0]["text"]


def test_help_overlay_closes(m):
    ui = object.__new__(m.MotokoTui)
    ui.dirty = False
    ui.open_overlay("help", "Motoko help\n\nSession:")
    assert ui.overlay_lines is not None
    ui.handle_key("q")
    assert ui.overlay_lines is None
    assert ui.dirty
    ui.open_overlay("about", "Motoko\n\nversion: 0.1.0")
    ui.handle_key("\n")
    assert ui.overlay_lines is None


def test_tui_about_opens_overlay(m):
    with isolated_state():
        conv = m.new_conversation("About overlay")
        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.messages = []
        ui.scroll = 0
        ui.dirty = False
        ui.status = "ready"
        ui.generating = False
        ui.maintaining = False
        ui.report_running = 0
        ui.report_status = ""
        ui.report_token = 0
        ui.active_report_token = 0
        ui.events = m.collections.deque()
        ui.events_lock = threading.Lock()

        ui.handle_command("/about")
        deadline = time.monotonic() + 2
        while ui.report_running and time.monotonic() < deadline:
            ui.drain_events()
            time.sleep(0.01)
        ui.drain_events()

        assert ui.overlay_title == "/about"
        assert any("Motoko" in line for line in ui.overlay_lines or [])
        assert any("values: intelligence, competence, craft" in line for line in ui.overlay_lines or [])
        assert ui.messages == []


def test_tui_overlay_highlights_report_labels(m):
    class FakeTty:
        def isatty(self):
            return True

    old_stdout = m.sys.stdout
    old_real_stdout = m.sys.__stdout__
    old_term = os.environ.get("TERM")
    old_no_color = os.environ.get("NO_COLOR")
    try:
        os.environ["TERM"] = "xterm-256color"
        os.environ.pop("NO_COLOR", None)
        m.sys.stdout = m.io.StringIO()
        m.sys.__stdout__ = FakeTty()
        ui = object.__new__(m.MotokoTui)
        ui.open_overlay("status", "identity: Motoko\nBackground lanes:\n  /status  show status")
        rows = ui.overlay_display(80)
        assert any("\033[" in row and "identity:" in row for row in rows)
        assert any("\033[" in row and "Background lanes:" in row for row in rows)
        assert any("\033[" in row and "/status" in row for row in rows)
    finally:
        m.sys.stdout = old_stdout
        m.sys.__stdout__ = old_real_stdout
        if old_term is None:
            os.environ.pop("TERM", None)
        else:
            os.environ["TERM"] = old_term
        if old_no_color is None:
            os.environ.pop("NO_COLOR", None)
        else:
            os.environ["NO_COLOR"] = old_no_color


class FakeHandler(BaseHTTPRequestHandler):
    payloads = []

    def do_POST(self):  # noqa: N802 - stdlib handler API
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            self.__class__.payloads.append(json.loads(body.decode("utf-8")))
        except json.JSONDecodeError:
            self.__class__.payloads.append({})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for token in ("hel", "lo"):
            event = {"choices": [{"delta": {"content": token}}]}
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *_args):
        return


class SlotCacheHandler(BaseHTTPRequestHandler):
    payloads = []
    paths = []
    slot_payloads = []
    slot_root = None
    slot_file_size = 0

    def do_POST(self):  # noqa: N802 - stdlib handler API
        self.__class__.paths.append(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except json.JSONDecodeError:
            payload = {}
        if self.path.startswith("/slots/"):
            self.__class__.slot_payloads.append((self.path, payload))
            action = self.path.split("action=", 1)[-1]
            if action.startswith("save") and self.__class__.slot_root and payload.get("filename"):
                slot_path = pathlib.Path(self.__class__.slot_root) / pathlib.PurePath(payload["filename"]).name
                slot_path.parent.mkdir(parents=True, exist_ok=True)
                slot_path.write_bytes(b"x" * int(self.__class__.slot_file_size or 0))
            response = {
                "id_slot": 0,
                "filename": payload.get("filename", ""),
                "n_saved": 123 if action.startswith("save") else 0,
                "n_restored": 123 if action.startswith("restore") else 0,
                "n_written": int(self.__class__.slot_file_size or 456),
                "n_read": 456,
                "n_erased": 123 if action.startswith("erase") else 0,
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode("utf-8"))
            return
        self.__class__.payloads.append(payload)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        event = {"choices": [{"delta": {"content": "OK"}}]}
        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *_args):
        return


class SlotCacheFailingHandler(SlotCacheHandler):
    def do_POST(self):  # noqa: N802 - stdlib handler API
        self.__class__.paths.append(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except json.JSONDecodeError:
            payload = {}
        if self.path.startswith("/slots/"):
            self.__class__.slot_payloads.append((self.path, payload))
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"slot unavailable"}}')
            return
        self.__class__.payloads.append(payload)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        event = {"choices": [{"delta": {"content": "OK"}}]}
        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")


class ReasoningHandler(BaseHTTPRequestHandler):
    payloads = []

    def do_POST(self):  # noqa: N802 - stdlib handler API
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            self.__class__.payloads.append(json.loads(body.decode("utf-8")))
        except json.JSONDecodeError:
            self.__class__.payloads.append({})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in (
            {"choices": [{"delta": {"reasoning_content": "checking "}}]},
            {"choices": [{"delta": {"reasoning_content": "sources"}}]},
            {"choices": [{"delta": {"content": "OK"}}]},
        ):
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *_args):
        return


class LoadingThenOkHandler(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):  # noqa: N802 - stdlib handler API
        self.__class__.calls += 1
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if self.__class__.calls == 1:
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"Loading model","type":"unavailable_error","code":503}}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        event = {"choices": [{"delta": {"content": "OK"}}]}
        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *_args):
        return


class ResetThenOkHandler(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):  # noqa: N802 - stdlib handler API
        self.__class__.calls += 1
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if self.__class__.calls == 1:
            self.connection.close()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        event = {"choices": [{"delta": {"content": "OK"}}]}
        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *_args):
        return


class EmbeddingHandler(BaseHTTPRequestHandler):
    payloads = []
    paths = []

    def do_POST(self):  # noqa: N802 - stdlib handler API
        self.__class__.paths.append(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            payload = {}
        self.__class__.payloads.append(payload)
        inputs = payload.get("input", [])
        if isinstance(inputs, str):
            inputs = [inputs]
        data = []
        for idx, text in enumerate(inputs):
            text = str(text).lower()
            vector = [
                1.0 if "vector" in text else 0.0,
                1.0 if "deadline" in text else 0.0,
                1.0 if "task" in text else 0.0,
                0.25,
            ]
            data.append({"object": "embedding", "index": idx, "embedding": vector})
        response = {"object": "list", "data": data, "model": payload.get("model", "embedding-test")}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(response).encode("utf-8"))

    def log_message(self, *_args):
        return


class SlowEmbeddingHandler(BaseHTTPRequestHandler):
    payloads = []
    paths = []
    active = 0
    max_active = 0
    lock = threading.Lock()

    def do_POST(self):  # noqa: N802 - stdlib handler API
        self.__class__.paths.append(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            payload = {}
        self.__class__.payloads.append(payload)
        with self.__class__.lock:
            self.__class__.active += 1
            self.__class__.max_active = max(self.__class__.max_active, self.__class__.active)
        try:
            time.sleep(0.05)
            inputs = payload.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            data = []
            for idx, text in enumerate(inputs):
                text = str(text).lower()
                vector = [
                    1.0 if "alpha" in text else 0.0,
                    1.0 if "beta" in text else 0.0,
                    1.0 if "gamma" in text else 0.0,
                    0.25,
                ]
                data.append({"object": "embedding", "index": idx, "embedding": vector})
            response = {"object": "list", "data": data, "model": payload.get("model", "embedding-test")}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode("utf-8"))
        finally:
            with self.__class__.lock:
                self.__class__.active -= 1

    def log_message(self, *_args):
        return


class ThrottledEmbeddingHandler(BaseHTTPRequestHandler):
    payloads = []
    paths = []
    active = 0
    failures = 0
    max_active = 0
    max_supported = 2
    lock = threading.Lock()

    def do_POST(self):  # noqa: N802 - stdlib handler API
        self.__class__.paths.append(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            payload = {}
        self.__class__.payloads.append(payload)
        with self.__class__.lock:
            self.__class__.active += 1
            active = self.__class__.active
            self.__class__.max_active = max(self.__class__.max_active, active)
        try:
            time.sleep(0.05)
            if active > self.__class__.max_supported:
                with self.__class__.lock:
                    self.__class__.failures += 1
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"too much parallelism"}}')
                return
            inputs = payload.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            data = []
            for idx, text in enumerate(inputs):
                text = str(text).lower()
                vector = [
                    1.0 if "vector" in text else 0.0,
                    1.0 if "task" in text else 0.0,
                    1.0 if "fallback" in text else 0.0,
                    0.25,
                ]
                data.append({"object": "embedding", "index": idx, "embedding": vector})
            response = {"object": "list", "data": data, "model": payload.get("model", "embedding-test")}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode("utf-8"))
        finally:
            with self.__class__.lock:
                self.__class__.active -= 1

    def log_message(self, *_args):
        return


class RerankHandler(BaseHTTPRequestHandler):
    payloads = []
    paths = []

    def do_POST(self):  # noqa: N802 - stdlib handler API
        self.__class__.paths.append(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            payload = {}
        self.__class__.payloads.append(payload)
        documents = payload.get("documents", [])
        if not isinstance(documents, list):
            documents = []
        results = []
        for idx, document in enumerate(documents):
            text = str(document).lower()
            score = 0.95 if "deadline" in text and "priority" in text else 0.15
            results.append({"index": idx, "relevance_score": score})
        response = {"object": "list", "results": results, "model": payload.get("model", "rerank-test")}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(response).encode("utf-8"))

    def log_message(self, *_args):
        return


class UnixHTTPServer(socketserver.UnixStreamServer):
    allow_reuse_address = True


@isolated_state()
def test_fake_openai_stream(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    FakeHandler.payloads = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        os.environ["MOTOKO_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        tokens = []
        text = m.call_model_with_callback(
            [{"role": "user", "content": "hello"}],
            on_token=tokens.append,
            timeout=2,
        )
        assert text == "hello"
        assert tokens == ["hel", "lo"]
        buf = m.io.StringIO()
        with contextlib.redirect_stdout(buf):
            quiet = m.quiet_model([{"role": "user", "content": "hello"}], timeout=2)
        assert quiet == "hello"
        assert buf.getvalue() == ""
        assert FakeHandler.payloads[-1]["model"] == m.model_name()
    finally:
        server.shutdown()
        server.server_close()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint


def test_chat_reasoning_payload_and_stream(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_reasoning = os.environ.get(m.REASONING_MODE_ENV)
    ReasoningHandler.payloads = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), ReasoningHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with isolated_state():
            os.environ["MOTOKO_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            os.environ[m.REASONING_MODE_ENV] = "high"
            tokens = []
            reasoning = []
            text = m.call_model_with_callback(
                [{"role": "user", "content": "hello"}],
                on_token=tokens.append,
                on_reasoning=reasoning.append,
                timeout=2,
            )
            assert text == "OK"
            assert tokens == ["OK"]
            assert reasoning == ["checking ", "sources"]
            payload = ReasoningHandler.payloads[-1]
            assert payload["reasoning_format"] == "deepseek"
            assert payload["chat_template_kwargs"]["enable_thinking"] is True
            assert payload["reasoning_effort"] == "xhigh"
            assert "thinking_budget_tokens" not in payload
            record = m.read_last_model_call()
            assert record["reasoning_mode"] == "xhigh"
            assert record["reasoning_effort"] == "xhigh"
            assert "checking" not in json.dumps(record)
            ReasoningHandler.payloads = []
            worker_tokens = []
            worker_text = m.call_model_with_callback(
                [{"role": "user", "content": "hello"}],
                on_token=worker_tokens.append,
                route=m.MODEL_ROUTE_MEMORY,
                timeout=2,
            )
            assert worker_text == "OK"
            assert worker_tokens == ["OK"]
            worker_payload = ReasoningHandler.payloads[-1]
            assert "reasoning_format" not in worker_payload
            assert "thinking_budget_tokens" not in worker_payload
            assert "chat_template_kwargs" not in worker_payload
    finally:
        server.shutdown()
        server.server_close()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_reasoning is None:
            os.environ.pop(m.REASONING_MODE_ENV, None)
        else:
            os.environ[m.REASONING_MODE_ENV] = old_reasoning


def test_unix_socket_model_loading_retries(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    old_retry = m.MODEL_LOADING_RETRY_SECONDS
    socket_path = None
    LoadingThenOkHandler.calls = 0
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        m.MODEL_LOADING_RETRY_SECONDS = 0.01
        with isolated_state() as tmp:
            socket_path = tmp / "chat.sock"
            server = UnixHTTPServer(str(socket_path), LoadingThenOkHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "chat": {
                        "endpoint": f"unix://{socket_path}",
                        "model": "qwen-loading-test",
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            assert m.quiet_model([{"role": "user", "content": "hello"}], timeout=2) == "OK"
            assert LoadingThenOkHandler.calls == 2
            server.shutdown()
            server.server_close()
    finally:
        m.MODEL_LOADING_RETRY_SECONDS = old_retry
        if socket_path is not None:
            with contextlib.suppress(OSError):
                pathlib.Path(socket_path).unlink()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def assert_unix_socket_connection_reset_retries(m, status_text):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    old_retry = m.MODEL_LOADING_RETRY_SECONDS
    socket_path = None
    ResetThenOkHandler.calls = 0
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        m.MODEL_LOADING_RETRY_SECONDS = 0.01
        with isolated_state() as tmp:
            socket_path = tmp / "chat-reset.sock"
            server = UnixHTTPServer(str(socket_path), ResetThenOkHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "chat": {
                        "endpoint": f"unix://{socket_path}",
                        "model": "qwen-reset-test",
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            old_status = m.local_model_status_text
            try:
                m.local_model_status_text = lambda _route_info: status_text
                assert m.quiet_model([{"role": "user", "content": "hello"}], timeout=2) == "OK"
            finally:
                m.local_model_status_text = old_status
            assert ResetThenOkHandler.calls == 2
            server.shutdown()
            server.server_close()
    finally:
        m.MODEL_LOADING_RETRY_SECONDS = old_retry
        if socket_path is not None:
            with contextlib.suppress(OSError):
                pathlib.Path(socket_path).unlink()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_unix_socket_connection_reset_retries_while_activating(m):
    assert_unix_socket_connection_reset_retries(m, "realm=work\nroute=chat\nbackend=activating\n")


def test_unix_socket_connection_reset_retries_while_active(m):
    assert_unix_socket_connection_reset_retries(m, "realm=work\nroute=chat\nbackend=active\n")


def test_model_route_config_and_summary_cache(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_cache = os.environ.get("MOTOKO_MODEL_CACHE")
    FakeHandler.payloads = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        os.environ["MOTOKO_ENDPOINT"] = "http://127.0.0.1:9/v1/chat/completions"
        os.environ.pop("MOTOKO_MODEL_CACHE", None)
        with isolated_state():
            config = m.load_config()
            config["model_routes"]["index_chunk"] = {
                "endpoint": f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                "model": "tiny-index-worker",
            }
            m.save_config(config)

            first = m.summarize_text(
                "cache-test",
                "alpha beta",
                "Summarize this test.",
                timeout=2,
                route=m.MODEL_ROUTE_INDEX_CHUNK,
                prompt_version="test-summary-v1",
            )
            second = m.summarize_text(
                "cache-test",
                "alpha beta",
                "Summarize this test.",
                timeout=2,
                route=m.MODEL_ROUTE_INDEX_CHUNK,
                prompt_version="test-summary-v1",
            )
            assert first == "hello"
            assert second == "hello"
            assert len(FakeHandler.payloads) == 1
            assert FakeHandler.payloads[0]["model"] == "tiny-index-worker"
            assert "index_chunk: tiny-index-worker" in m.format_model_routes(include_defaults=True)
            assert list(m.model_cache_dir().glob("*/*.json"))
    finally:
        server.shutdown()
        server.server_close()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_cache is None:
            os.environ.pop("MOTOKO_MODEL_CACHE", None)
        else:
            os.environ["MOTOKO_MODEL_CACHE"] = old_cache


def test_model_request_requires_explicit_endpoint_configuration(m):
    old_endpoint = os.environ.pop("MOTOKO_ENDPOINT", None)
    old_model = os.environ.pop("MOTOKO_MODEL", None)
    try:
        with isolated_state():
            route_info = m.model_route(m.MODEL_ROUTE_CHAT)
            assert route_info["endpoint"] == ""
            assert route_info["model"] == "local-model"
            try:
                with m.open_model_response(
                    route_info,
                    {"model": route_info["model"], "messages": []},
                    timeout=1,
                ):
                    raise AssertionError("missing endpoint unexpectedly opened a model response")
            except SystemExit as exc:
                assert "no local model endpoint is configured for chat" in str(exc)
                assert "local-models.json" in str(exc)
    finally:
        if old_endpoint is not None:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is not None:
            os.environ["MOTOKO_MODEL"] = old_model


def test_summary_input_is_bounded_to_declared_worker_context(m):
    old_cache = os.environ.get("MOTOKO_MODEL_CACHE")
    old_model_route = m.model_route
    old_quiet_model = m.quiet_model
    try:
        os.environ["MOTOKO_MODEL_CACHE"] = "0"

        def small_worker_route(route):
            return {
                "route": route,
                "endpoint": "http://127.0.0.1:9/v1/chat/completions",
                "model": "qwen-small-test",
                "ctx_size": 4096,
                "context_tokens": 4096,
                "request_policy": {},
            }

        calls = []

        def bounded_quiet_model(messages, **_kwargs):
            calls.append(messages)
            prompt_budget = 4096 - m.summary_context_reserve_tokens(4096)
            assert m.estimate_messages_tokens_for_context_fit(messages) <= prompt_budget
            return "bounded summary"

        m.model_route = small_worker_route
        m.quiet_model = bounded_quiet_model
        metadata = {}
        source = ("alpha beta gamma " * 1200) + "tail-marker"
        summary = m.summarize_text(
            "sample-large-note.org chunk 3",
            source,
            "Summarize this chunk.",
            route=m.MODEL_ROUTE_INDEX_CHUNK,
            prompt_version="test-summary-v1",
            metadata=metadata,
        )

        assert summary == "bounded summary"
        assert len(calls) == 1
        assert metadata["input_truncated"] is True
        assert metadata["input_chars"] < len(source)
        assert metadata["fit_reason"] == "route-context-budget"
        assert "tail-marker" not in calls[0][-1]["content"]
    finally:
        m.model_route = old_model_route
        m.quiet_model = old_quiet_model
        if old_cache is None:
            os.environ.pop("MOTOKO_MODEL_CACHE", None)
        else:
            os.environ["MOTOKO_MODEL_CACHE"] = old_cache


def test_summary_context_overflow_retries_with_smaller_prompt(m):
    old_cache = os.environ.get("MOTOKO_MODEL_CACHE")
    old_model_route = m.model_route
    old_quiet_model = m.quiet_model
    try:
        os.environ["MOTOKO_MODEL_CACHE"] = "0"

        def small_worker_route(route):
            return {
                "route": route,
                "endpoint": "http://127.0.0.1:9/v1/chat/completions",
                "model": "qwen-small-test",
                "ctx_size": 4096,
                "context_tokens": 4096,
                "request_policy": {},
            }

        prompt_lengths = []

        def flaky_quiet_model(messages, **_kwargs):
            prompt_lengths.append(len(messages[-1]["content"]))
            if len(prompt_lengths) == 1:
                raise SystemExit(
                    'model request failed: model endpoint returned HTTP 400: '
                    '{"error":{"code":400,"message":"request (4120 tokens) exceeds '
                    'the available context size (4096 tokens), try increasing it",'
                    '"type":"exceed_context_size_error","n_prompt_tokens":4120,"n_ctx":4096}}'
                )
            return "retry summary"

        m.model_route = small_worker_route
        m.quiet_model = flaky_quiet_model
        metadata = {}
        summary = m.summarize_text(
            "sample-large-note.org chunk 3",
            "delta " * 1000,
            "Summarize this chunk.",
            route=m.MODEL_ROUTE_INDEX_CHUNK,
            prompt_version="test-summary-v1",
            metadata=metadata,
        )

        assert summary == "retry summary"
        assert len(prompt_lengths) == 2
        assert prompt_lengths[1] < prompt_lengths[0]
        assert metadata["overflow_retries"] == 1
        assert metadata["fit_reason"] == "context-overflow-retry"
    finally:
        m.model_route = old_model_route
        m.quiet_model = old_quiet_model
        if old_cache is None:
            os.environ.pop("MOTOKO_MODEL_CACHE", None)
        else:
            os.environ["MOTOKO_MODEL_CACHE"] = old_cache


def test_local_model_catalog_unix_socket_route(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    socket_path = None
    FakeHandler.payloads = []
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state() as tmp:
            socket_path = tmp / "chat.sock"
            server = UnixHTTPServer(str(socket_path), FakeHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "chat": {
                        "endpoint": f"unix://{socket_path}",
                        "model": "qwen-test-chat",
                        "download_url": "https://example.invalid/model.gguf",
                        "sha256": "sha256-test",
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

            assert m.endpoint() == f"unix://{socket_path}"
            assert m.model_name() == "qwen-test-chat"
            assert m.model_route_badge() == "qwen:chat"
            text = m.call_model_with_callback(
                [{"role": "user", "content": "hello"}],
                on_token=lambda _token: None,
                timeout=2,
            )
            assert text == "hello"
            assert FakeHandler.payloads[-1]["model"] == "qwen-test-chat"
            routes = m.format_model_routes(include_defaults=True)
            assert "manager=systemd-socket-worker" in routes
            assert f"endpoint=unix://{socket_path}" in routes
            server.shutdown()
            server.server_close()
    finally:
        if socket_path is not None:
            with contextlib.suppress(OSError):
                pathlib.Path(socket_path).unlink()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_local_model_catalog_task_routes(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state():
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen35-2b-worker": {
                        "endpoint": "unix:///run/motoko-llm/work/qwen35-2b-worker.sock",
                        "modelId": "qwen3.5-2b-q4-k-m",
                        "tasks": ["index_chunk", "index_label", "memory_maintenance"],
                        "cache": {
                            "prompt": True,
                            "reuseMinTokens": 256,
                            "cacheRamMiB": 512,
                            "slotPromptSimilarity": 0.5,
                            "metrics": True,
                            "persistentSlotCache": False,
                        },
                        "metrics_endpoint": "unix:///run/motoko-llm/work/qwen35-2b-worker.sock",
                        "metrics_path": "/metrics",
                    },
                    "ministral-3b-worker": {
                        "endpoint": "unix:///run/motoko-llm/work/ministral-3b-worker.sock",
                        "modelId": "ministral-3-3b-instruct-2512-q4-k-m",
                        "tasks": ["index_chunk", "index_label", "index_file"],
                    },
                    "qwen3-4b-instruct-worker": {
                        "endpoint": "unix:///run/motoko-llm/work/qwen3-4b-instruct-worker.sock",
                        "modelId": "qwen3-4b-instruct-2507-q4-k-m",
                        "tasks": ["index_file", "index_corpus", "audit"],
                    },
                    "qwen35-9b-worker": {
                        "endpoint": "unix:///run/motoko-llm/work/qwen35-9b-worker.sock",
                        "modelId": "qwen3.5-9b-q4-k-m",
                        "tasks": ["index_corpus", "synthesis", "audit"],
                    },
                    "qwen36-chat-default": {
                        "endpoint": "unix:///run/motoko-llm/work/qwen36-chat-default.sock",
                        "modelId": "qwen3.6-27b-ud-q4-k-xl",
                        "tasks": ["chat", "default_chat", "deep_synthesis"],
                        "route_profile": "default",
                        "role": "normal chat/default workhorse",
                        "context_tokens": 131072,
                        "kv_offload": True,
                        "kv_cache": {"location": "gpu"},
                        "selection": {"default": True, "priority": 100},
                    },
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

            chat = m.model_route(m.MODEL_ROUTE_CHAT)
            chunk = m.model_route(m.MODEL_ROUTE_INDEX_CHUNK)
            label = m.model_route(m.MODEL_ROUTE_INDEX_LABEL)
            file_route = m.model_route(m.MODEL_ROUTE_INDEX_FILE)
            corpus = m.model_route(m.MODEL_ROUTE_INDEX_CORPUS)
            memory = m.model_route(m.MODEL_ROUTE_MEMORY)
            assert chat["catalog_route"] == "qwen36-chat-default"
            assert chat["route_profile"] == "default"
            assert chat["kv_cache"]["location"] == "gpu"
            assert chunk["catalog_route"] == "qwen35-2b-worker"
            assert label["catalog_route"] == "ministral-3b-worker"
            assert file_route["catalog_route"] == "qwen3-4b-instruct-worker"
            assert corpus["catalog_route"] == "qwen35-9b-worker"
            assert memory["catalog_route"] == "qwen35-2b-worker"
            assert chunk["cache"]["prompt"] is True
            assert chunk["cache"]["reuseMinTokens"] == 256
            text = m.format_model_routes(include_defaults=True)
            assert "index_chunk: qwen3.5-2b-q4-k-m" in text
            assert "catalog=qwen35-2b-worker" in text
            assert "prompt-cache=on" in text
            assert "metrics-endpoint=unix:///run/motoko-llm/work/qwen35-2b-worker.sock path=/metrics" in text
    finally:
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def task_routing_catalog(prefix=""):
    assignments = {
        "chat": "chat-a", "index_chunk": "small", "index_file": "file",
        "index_corpus": "synthesis", "index_label": "label", "topic": "synthesis",
        "memory": "small", "profile": "synthesis", "title": "small", "audit": "synthesis",
    }
    capabilities = {
        "small": ["index_chunk", "index_label", "memory_maintenance"],
        "label": ["index_chunk", "index_label", "index_file"],
        "file": ["index_file", "index_corpus", "audit"],
        "synthesis": ["index_corpus", "synthesis", "audit"],
        "chat-a": ["chat"], "chat-b": ["chat"],
    }
    routes = {
        prefix + name: {
            "endpoint": f"unix:///run/example/{prefix}{name}.sock",
            "model": f"model-{prefix}{name}", "tasks": tasks, "maxParallel": 4,
            "context_tokens": 32768,
        }
        for name, tasks in capabilities.items()
    }
    routes[prefix + "chat-a"]["selection"] = {"chat": {"name": "primary"}}
    routes[prefix + "chat-b"]["selection"] = {
        "default": True, "priority": 999, "chat": {"name": "alternate"},
    }
    policy = {task: [prefix + name] for task, name in assignments.items()}
    policy["index_chunk"].append(prefix + "label")
    policy["index_label"].append(prefix + "small")
    return {"routes": routes, "task_routes": policy}


def test_explicit_catalog_task_routing(m):
    with isolated_state():
        m.ensure_private_dir(m.config_root())
        for prefix in ("", "renamed-"):
            catalog = task_routing_catalog(prefix)
            for reverse in (False, True):
                if reverse:
                    catalog["routes"] = dict(reversed(list(catalog["routes"].items())))
                    catalog["task_routes"] = dict(reversed(list(catalog["task_routes"].items())))
                m.atomic_write(m.local_models_path(), json.dumps(catalog))
                assert set(catalog["task_routes"]) == set(m.MODEL_ROUTE_DESCRIPTIONS)
                for task, choices in catalog["task_routes"].items():
                    info = m.model_route(task)
                    assert info["catalog_route"] == choices[0], task
                    assert info["model"] == catalog["routes"][choices[0]]["model"]
                    assert info["endpoint"] == catalog["routes"][choices[0]]["endpoint"]
                assert m.resolve_chat_model("auto")["catalog_route"] == prefix + "chat-a"
                assert m.select_chat_route([], mode="auto")[0]["catalog_route"] == prefix + "chat-a"
                assert m.resolve_chat_model("alternate")["catalog_route"] == prefix + "chat-b"
            catalog["task_routes"]["index_chunk"].reverse()
            m.atomic_write(m.local_models_path(), json.dumps(catalog))
            assert m.model_route("index_chunk")["catalog_route"] == prefix + "label"


def test_explicit_task_routes_own_identity_and_parallelism(m):
    overrides = {"MOTOKO_ENDPOINT": "unix:///wrong/global.sock", "MOTOKO_MODEL": "wrong-global"}
    for task in m.MODEL_ROUTE_DESCRIPTIONS:
        overrides[m.model_route_env_key(task, "endpoint")] = "unix:///wrong/task.sock"
        overrides[m.model_route_env_key(task, "model")] = "wrong-task"
    parallel_key = m.model_route_env_key("index_chunk", "parallel")
    with isolated_state(), patch.dict(os.environ, overrides):
        catalog = task_routing_catalog()
        config = m.load_config()
        config["model_routes"] = {
            task: {"endpoint": "unix:///wrong/config.sock", "model": "wrong-config"}
            for task in m.MODEL_ROUTE_DESCRIPTIONS
        }
        m.save_config(config)
        m.atomic_write(m.local_models_path(), json.dumps(catalog))
        for task, choices in catalog["task_routes"].items():
            info = m.model_route(task)
            assert info["endpoint"] == catalog["routes"][choices[0]]["endpoint"]
            assert info["model"] == catalog["routes"][choices[0]]["model"]
        assert m.endpoint() == catalog["routes"]["chat-a"]["endpoint"]
        assert m.model_name() == "model-chat-a"
        assert m.resolve_chat_model("alternate")["model"] == "model-chat-b"
        for requested, expected in (("99", 4), ("2", 2), ("bad", 1)):
            os.environ[parallel_key] = requested
            assert m.route_parallel_limit("index_chunk") == expected
        del catalog["task_routes"]
        m.atomic_write(m.local_models_path(), json.dumps(catalog))
        for missing_catalog in (False, True):
            if missing_catalog:
                m.local_models_path().unlink()
            assert m.model_route("index_chunk")["model"] == "wrong-task"
            os.environ.pop(m.model_route_env_key("index_chunk", "endpoint"), None)
            os.environ.pop(m.model_route_env_key("index_chunk", "model"), None)
            assert m.model_route("index_chunk")["model"] == "wrong-config"
            config["model_routes"] = {}
            m.save_config(config)
            assert m.model_route("index_chunk")["model"] == "wrong-global"
            os.environ[parallel_key] = "99"
            assert m.route_parallel_limit("index_chunk") == 99
            os.environ.update(overrides)
            config["model_routes"] = {"index_chunk": {"model": "wrong-config"}}
            m.save_config(config)


def test_invalid_task_catalog_never_uses_legacy_endpoint(m):
    mutations = [
        lambda c: c.update(task_routes=None),
        lambda c: c["task_routes"].pop("memory"),
        lambda c: c["task_routes"].update(unknown=["small"]),
        lambda c: c["task_routes"].update(index_chunk=[]),
        lambda c: c["task_routes"].update(index_chunk="small"),
        lambda c: c["task_routes"].update(index_chunk=[{}]),
        lambda c: c["task_routes"].update(index_chunk=[" "]),
        lambda c: c["task_routes"].update(index_chunk=["small", "small"]),
        lambda c: c["task_routes"].update(index_chunk=["missing", "small"]),
        lambda c: c["task_routes"].update(index_chunk=["small", "missing"]),
        lambda c: c["task_routes"].update(index_chunk=["chat-a"]),
        lambda c: c["routes"].update(small="unix:///wrong/string.sock"),
        lambda c: c["routes"]["small"].pop("endpoint"),
        lambda c: c["routes"]["small"].update(endpoint=42),
        lambda c: (
            c.update(manager={"kind": "systemd-socket-worker"}),
            c["routes"]["small"].pop("endpoint"),
        ),
        lambda c: c["routes"]["small"].pop("model"),
        lambda c: (
            c["routes"]["small"].pop("model"),
            c["routes"]["small"].update(displayName="presentation-only"),
        ),
    ]
    with isolated_state(), patch.dict(os.environ, {"MOTOKO_ENDPOINT": "unix:///wrong/global.sock"}):
        m.ensure_private_dir(m.config_root())
        config = m.load_config()
        config["identity"]["realm"] = "wrong-realm"
        m.save_config(config)
        payloads = ["{", "[]", "null"]
        for mutate in mutations:
            catalog = task_routing_catalog()
            mutate(catalog)
            payloads.append(json.dumps(catalog))
        for payload in payloads:
            m.atomic_write(m.local_models_path(), payload)
            for resolve in (m.endpoint, m.model_name, lambda: m.model_route("index_chunk")):
                try:
                    resolve()
                except SystemExit as exc:
                    assert "invalid local-models.json" in str(exc)
                else:
                    raise AssertionError("invalid catalog reached legacy endpoint selection")
        m.local_models_path().unlink()
        m.local_models_path().symlink_to(m.config_root() / "missing-catalog")
        try:
            m.model_route("chat")
        except SystemExit as exc:
            assert "cannot read local-models.json" in str(exc)
        else:
            raise AssertionError("broken catalog link was treated as an absent catalog")


def test_slot_cache_capability_respects_route_gates(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state() as tmp:
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen36-chat-default": {
                        "endpoint": f"unix://{tmp / 'chat.sock'}",
                        "modelId": "qwen3.6-27b-ud-q4-k-xl",
                        "tasks": ["chat", "default_chat"],
                        "route_profile": "default",
                        "context_tokens": 131072,
                        "selection": {"default": True},
                        "cache": {
                            "prompt": True,
                            "persistentSlotCache": True,
                            "slotsEndpoint": True,
                            "slotSavePath": str(tmp / "slots"),
                        },
                        "safety_policy": {"disabled_server_surfaces": ["tools", "slots_endpoint"]},
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

            route = m.model_route(m.MODEL_ROUTE_CHAT)
            assert route["cache"]["slotsEndpoint"] is True
            assert route["cache"]["slotSavePath"] == str(tmp / "slots")
            capability = m.slot_cache_capability(route)
            assert capability["supported"] is False
            assert any("disables slot surfaces" in reason for reason in capability["reasons"])
            report = m.format_model_services("qwen36-chat-default")
            assert "persistent-slots=declared" in report
            assert "slots-endpoint=on" in report
            assert f"slot-save-path={tmp / 'slots'}" in report
    finally:
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_persistent_slot_cache_saves_and_restores_chat_slot(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    socket_path = None
    SlotCacheHandler.payloads = []
    SlotCacheHandler.paths = []
    SlotCacheHandler.slot_payloads = []
    SlotCacheHandler.slot_root = None
    SlotCacheHandler.slot_file_size = 0
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state() as tmp:
            socket_path = tmp / "chat-slot.sock"
            server = UnixHTTPServer(str(socket_path), SlotCacheHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen36-chat-default": {
                        "endpoint": f"unix://{socket_path}",
                        "modelId": "qwen3.6-27b-ud-q4-k-xl",
                        "model": "qwen-slot-test",
                        "tasks": ["chat", "default_chat"],
                        "route_profile": "default",
                        "context_tokens": 131072,
                        "selection": {"default": True},
                        "maxParallel": 1,
                        "cache": {
                            "prompt": True,
                            "persistentSlotCache": True,
                            "slotsEndpoint": True,
                            "slotSavePath": str(tmp / "slots"),
                        },
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

            tokens = []
            first = m.call_model_with_callback(
                [{"role": "user", "content": "hello slot cache"}],
                on_token=tokens.append,
                timeout=2,
                slot_cache_context={"conversation_id": "conv-slot", "client_namespace": "fixture-chat-v1"},
            )
            assert first == "OK"
            assert SlotCacheHandler.payloads[-1]["id_slot"] == 0
            assert SlotCacheHandler.payloads[-1]["cache_prompt"] is True
            assert any(path == "/slots/0?action=save" for path, _payload in SlotCacheHandler.slot_payloads)
            manifest_text = m.slot_cache_manifest_path().read_text(encoding="utf-8")
            assert "hello slot cache" not in manifest_text
            assert "conv-slot" in manifest_text
            assert "fixture-chat-v1" in manifest_text
            first_record = m.read_last_model_call()
            assert first_record["slot_cache_status"] == "supported"
            assert first_record["slot_cache_restore"] == "miss"
            assert first_record["slot_cache_save"] == "saved"
            assert first_record["slot_cache_namespace"] == "fixture-chat-v1"

            SlotCacheHandler.payloads = []
            SlotCacheHandler.slot_payloads = []
            second = m.call_model_with_callback(
                [{"role": "user", "content": "hello slot cache followup"}],
                on_token=lambda _token: None,
                timeout=2,
                slot_cache_context={"conversation_id": "conv-slot", "client_namespace": "fixture-chat-v1"},
            )
            assert second == "OK"
            paths = [path for path, _payload in SlotCacheHandler.slot_payloads]
            assert "/slots/0?action=restore" in paths
            assert "/slots/0?action=save" in paths
            assert SlotCacheHandler.payloads[-1]["id_slot"] == 0
            second_record = m.read_last_model_call()
            assert second_record["slot_cache_restore"] == "restored"
            assert second_record["slot_cache_save"] == "saved"
            assert second_record["slot_cache_n_restored"] == 123

            SlotCacheHandler.payloads = []
            SlotCacheHandler.slot_payloads = []
            third = m.call_model_with_callback(
                [{"role": "user", "content": "hello slot cache new prompt namespace"}],
                on_token=lambda _token: None,
                timeout=2,
                slot_cache_context={"conversation_id": "conv-slot", "client_namespace": "fixture-chat-v2"},
            )
            assert third == "OK"
            third_paths = [path for path, _payload in SlotCacheHandler.slot_payloads]
            assert "/slots/0?action=restore" not in third_paths
            assert "/slots/0?action=save" in third_paths
            third_record = m.read_last_model_call()
            assert third_record["slot_cache_restore"] == "miss"
            assert third_record["slot_cache_namespace"] == "fixture-chat-v2"
            server.shutdown()
            server.server_close()
    finally:
        if socket_path is not None:
            with contextlib.suppress(OSError):
                pathlib.Path(socket_path).unlink()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_slot_cache_budget_profile_can_disable_saves(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    socket_path = None
    SlotCacheHandler.payloads = []
    SlotCacheHandler.paths = []
    SlotCacheHandler.slot_payloads = []
    SlotCacheHandler.slot_root = None
    SlotCacheHandler.slot_file_size = 0
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state() as tmp:
            socket_path = tmp / "chat-slot-budget-off.sock"
            server = UnixHTTPServer(str(socket_path), SlotCacheHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "test",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen36-chat-default": {
                        "endpoint": f"unix://{socket_path}",
                        "model": "qwen-slot-test",
                        "tasks": ["chat", "default_chat"],
                        "selection": {"default": True},
                        "cache": {
                            "prompt": True,
                            "persistentSlotCache": True,
                            "slotsEndpoint": True,
                            "slotSavePath": str(tmp / "slots"),
                            "slotCacheBudgetProfile": "off",
                        },
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            text = m.call_model_with_callback(
                [{"role": "user", "content": "budget off"}],
                on_token=lambda _token: None,
                timeout=2,
                slot_cache_context={"conversation_id": "conv-budget-off"},
            )
            assert text == "OK"
            assert not any(path == "/slots/0?action=save" for path, _payload in SlotCacheHandler.slot_payloads)
            record = m.read_last_model_call()
            assert record["slot_cache_save"] == "skipped-budget-disabled"
            assert record["slot_cache_budget_profile"] == "off"
            server.shutdown()
            server.server_close()
    finally:
        if socket_path is not None:
            with contextlib.suppress(OSError):
                pathlib.Path(socket_path).unlink()
        SlotCacheHandler.slot_root = None
        SlotCacheHandler.slot_file_size = 0
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_slot_cache_budget_gc_removes_old_records(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    socket_path = None
    SlotCacheHandler.payloads = []
    SlotCacheHandler.paths = []
    SlotCacheHandler.slot_payloads = []
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state() as tmp:
            slot_root = tmp / "slots"
            SlotCacheHandler.slot_root = slot_root
            SlotCacheHandler.slot_file_size = 700
            socket_path = tmp / "chat-slot-budget.sock"
            server = UnixHTTPServer(str(socket_path), SlotCacheHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "test",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen36-chat-default": {
                        "endpoint": f"unix://{socket_path}",
                        "model": "qwen-slot-test",
                        "tasks": ["chat", "default_chat"],
                        "selection": {"default": True},
                        "cache": {
                            "prompt": True,
                            "persistentSlotCache": True,
                            "slotsEndpoint": True,
                            "slotSavePath": str(slot_root),
                            "slotCacheBudgetProfile": "tiny",
                        },
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            for conv_id in ("conv-a", "conv-b"):
                assert (
                    m.call_model_with_callback(
                        [{"role": "user", "content": f"cache for {conv_id}"}],
                        on_token=lambda _token: None,
                        timeout=2,
                        slot_cache_context={"conversation_id": conv_id},
                    )
                    == "OK"
                )
            manifest = m.read_slot_cache_manifest()
            records = manifest["records"]
            assert len(records) == 1
            assert records[0]["conversation_id"] == "conv-b"
            assert m.slot_cache_usage(records)["bytes"] <= 700
            record = m.read_last_model_call()
            assert record["slot_cache_budget"] == "within-budget"
            assert record["slot_cache_budget_profile"] == "tiny"
            assert record["slot_cache_budget_bytes"] == 700
            assert record["slot_cache_budget_files_deleted"] == 1
            server.shutdown()
            server.server_close()
    finally:
        if socket_path is not None:
            with contextlib.suppress(OSError):
                pathlib.Path(socket_path).unlink()
        SlotCacheHandler.slot_root = None
        SlotCacheHandler.slot_file_size = 0
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_slot_cache_budget_reports_service_owned_gc(m):
    with isolated_state() as tmp:
        slot_root = tmp / "service-slots"
        slot_root.mkdir()
        route_info = {
            "route": "chat",
            "catalog_route": "qwen36-chat-default",
            "endpoint": "unix:///tmp/motoko-slot-service.sock",
            "model": "qwen-slot-test",
            "cache": {
                "prompt": True,
                "persistentSlotCache": True,
                "slotsEndpoint": True,
                "slotSavePath": str(slot_root),
                "slotCacheMaxBytes": 1000,
            },
        }
        rows = []
        for idx, conv_id in enumerate(("conv-a", "conv-b"), 1):
            filename = f"motoko-slot-service-{idx}.bin"
            (slot_root / filename).write_bytes(b"x" * 700)
            rows.append(
                {
                    "schema": "slot-kv-cache-v1",
                    "status": "saved",
                    "created": f"2026-05-25T00:00:0{idx}Z",
                    "updated": f"2026-05-25T00:00:0{idx}Z",
                    "last_used": f"2026-05-25T00:00:0{idx}Z",
                    "conversation_id": conv_id,
                    "catalog_route": "qwen36-chat-default",
                    "route": "chat",
                    "route_fingerprint": "fingerprint",
                    "filename": filename,
                    "slot_save_path_declared": str(slot_root),
                    "file_size_bytes": 700,
                }
            )
        m.ensure_private_dir(m.slot_cache_manifest_path().parent)
        m.atomic_write(
            m.slot_cache_manifest_path(),
            json.dumps(
                {
                    "schema": "slot-kv-cache-manifest-v1",
                    "updated": "2026-05-25T00:00:03Z",
                    "records": rows,
                },
                ensure_ascii=False,
            )
            + "\n",
        )
        old_access = slot_cache_core.os.access
        try:
            slot_cache_core.os.access = lambda path, mode: False if pathlib.Path(path) == slot_root else old_access(path, mode)
            report = slot_cache_core.enforce_slot_cache_budget(route_info)
            assert report["status"] == "needs-service-gc"
            assert report["service_gc_required"] is True
            assert report["service_owned_records"] >= 1
            assert report["records_removed"] == 0
            assert len(m.read_slot_cache_manifest()["records"]) == 2
            cleared = m.clear_slot_cache_records(route_name="qwen36-chat-default", yes=True)
            assert cleared["status"] == "needs-service-gc"
            assert cleared["records_removed"] == 0
            assert cleared["service_owned_records"] == 2
            assert len(m.read_slot_cache_manifest()["records"]) == 2
        finally:
            slot_cache_core.os.access = old_access


def test_cross_home_action_policy_is_config_driven(m):
    with isolated_state():
        target = pathlib.Path("/home/motoko-other/private/file.org")
        try:
            m.require_not_cross_home(target)
        except m.AgenticValidationError as exc:
            assert "security.allow_cross_home_paths" in str(exc)
        else:
            raise AssertionError("cross-home path should be denied by default")
        m.ensure_private_dir(m.config_root())
        m.atomic_write(
            m.config_path(),
            json.dumps(
                {
                    "security": {
                        "allow_cross_home_paths": ["/home/motoko-other/private"],
                    }
                },
                ensure_ascii=False,
            )
            + "\n",
        )
        m.require_not_cross_home(target)


def test_slot_cache_failures_are_nonfatal_cache_misses(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    socket_path = None
    SlotCacheFailingHandler.payloads = []
    SlotCacheFailingHandler.paths = []
    SlotCacheFailingHandler.slot_payloads = []
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state() as tmp:
            socket_path = tmp / "chat-slot-failing.sock"
            server = UnixHTTPServer(str(socket_path), SlotCacheFailingHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen36-chat-default": {
                        "endpoint": f"unix://{socket_path}",
                        "model": "qwen-slot-test",
                        "tasks": ["chat", "default_chat"],
                        "route_profile": "default",
                        "context_tokens": 131072,
                        "selection": {"default": True},
                        "cache": {
                            "prompt": True,
                            "persistentSlotCache": True,
                            "slotsEndpoint": True,
                            "slotSavePath": str(tmp / "slots"),
                        },
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            text = m.call_model_with_callback(
                [{"role": "user", "content": "slot save can fail"}],
                on_token=lambda _token: None,
                timeout=2,
                slot_cache_context={"conversation_id": "conv-slot-fail"},
            )
            assert text == "OK"
            record = m.read_last_model_call()
            assert record["status"] == "completed"
            assert record["slot_cache_save"] == "failed"
            assert record["slot_cache_save_error_type"] in {"OSError", "URLError"}
            assert m.read_slot_cache_manifest()["records"] == []
            server.shutdown()
            server.server_close()
    finally:
        if socket_path is not None:
            with contextlib.suppress(OSError):
                pathlib.Path(socket_path).unlink()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_flash_next_temperature_follows_model_card_and_effective_mode(m):
    names = ("Qwen/Qwen3.8-Flash-Next", "qwen38-flash-next",
             "qwen3.8-flash-next-gsq-iq3-s", "Qwen3.8-Flash-Next-UD-Q4_K_XL")
    policy = {"sampling_presets": {"deterministic": {"temperature": 0.1}},
              "reasoning": {"supported": True, "default_preset": "xhigh",
                  "presets": {p: {"enable_thinking": p != "off"}
                              for p in ("off", "low", "medium", "xhigh")}}}
    for name in names:
        route = {"model": name, "request_policy": policy}
        for effort in ("off", "low", "medium", "xhigh"):
            for legacy_temperature in (0.0, 0.1, 0.2, 0.7):
                value = m.chat_completion_payload(route, [{"role": "user", "content": "synthetic"}],
                    temperature=legacy_temperature, stream=False,
                    sampling_preset="deterministic", reasoning_preset=effort,
                    json_schema={"type": "object"})
                assert value["temperature"] == (0.7 if effort == "off" else 1.0), (name, effort)
    for name in ("qwen3.8-27b", "qwen3.8-flash-nextdoor", "qwen4.0-flash-next",
                 "Qwen3.8-Flash-Next-Swift", "Qwen3.8-Flash-Next-abliterated", "fictional"):
        value = m.chat_completion_payload({"model": name}, [], temperature=0.2, stream=False)
        assert value["temperature"] == 0.2, name
    # Older unmanaged chat routes apply their reasoning override after building
    # the payload. Their final temperature must follow that final mode too.
    route = {"model": names[0], "route": m.MODEL_ROUTE_CHAT}
    for effort in ("off", "xhigh"):
        with mock.patch.dict(os.environ, {m.REASONING_MODE_ENV: effort}):
            value = m.chat_completion_payload(route, [], temperature=0.2, stream=True)
            m.apply_chat_reasoning_payload(value, route)
            assert value["temperature"] == (0.7 if effort == "off" else 1.0)


def test_catalog_request_policy_shapes_chat_payload_and_telemetry(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    FakeHandler.payloads = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state():
            policy = {
                "sampling_presets": {
                    "balanced": {
                        "temperature": 0.6,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.05,
                    },
                    "deterministic": {
                        "temperature": 0.1,
                        "top_p": 0.8,
                        "min_p": 0.0,
                        "repeat_penalty": 1.0,
                    },
                },
                "structured_output": {
                    "supported": True,
                    "json_schema_field": "json_schema",
                    "grammar_field": "grammar",
                },
                "reasoning": {
                    "supported": True,
                    "format": "deepseek",
                    "per_request_budget_field": "thinking_budget_tokens",
                    "per_request_enable_field": "chat_template_kwargs.enable_thinking",
                    "presets": {
                        "default": {
                            "enable_thinking": True,
                            "thinking_budget_tokens": 4096,
                        },
                        "xhigh": {
                            "enable_thinking": True,
                            "thinking_budget_tokens": 16384,
                        },
                    },
                },
                "cache_measurement": {"supported": True},
            }
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen36-chat": {
                        "endpoint": f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                        "modelId": "qwen3.6-27b-mtp-ud-q4-k-xl",
                        "tasks": ["chat", "deep_synthesis"],
                        "request_policy": policy,
                        "scheduling": {"lane": "large-model", "parallelSlots": 1, "fanout": False},
                        "idle_seconds": 300,
                        "safety_policy": {"disabled_server_surfaces": ["tools", "props", "slots"]},
                    },
                    "qwen35-2b-worker": {
                        "endpoint": f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                        "modelId": "qwen3.5-2b-q4-k-m",
                        "tasks": ["memory_maintenance"],
                        "request_policy": policy,
                        "scheduling": {"lane": "small-model", "parallelSlots": 8, "fanout": True},
                        "idle_seconds": 45,
                    },
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

            reply = m.quiet_model([{"role": "user", "content": "hello"}], timeout=2)
            assert reply == "hello"
            chat_payload = FakeHandler.payloads[-1]
            assert chat_payload["model"] == "qwen3.6-27b-mtp-ud-q4-k-xl"
            assert chat_payload["temperature"] == 0.6
            assert chat_payload["top_p"] == 0.9
            assert chat_payload["min_p"] == 0.05
            assert chat_payload["repeat_penalty"] == 1.05
            assert chat_payload["chat_template_kwargs"]["enable_thinking"] is True
            assert chat_payload["thinking_budget_tokens"] == 4096
            record = m.read_last_model_call()
            assert record["sampling_preset"] == "balanced"
            assert record["reasoning_preset"] == "default"
            assert record["thinking_budget_tokens"] == 4096
            assert record["cache_measurement_supported"] is True
            assert "hello" not in json.dumps(record, ensure_ascii=False)

            schema = {"type": "object", "properties": {"memories": {"type": "array"}}}
            _ = m.quiet_model(
                [{"role": "user", "content": "extract memory"}],
                timeout=2,
                route=m.MODEL_ROUTE_MEMORY,
                sampling_preset="deterministic",
                json_schema=schema,
                reasoning_preset="xhigh",
            )
            memory_payload = FakeHandler.payloads[-1]
            assert memory_payload["model"] == "qwen3.5-2b-q4-k-m"
            assert memory_payload["temperature"] == 0.1
            assert memory_payload["json_schema"] == schema
            assert memory_payload["thinking_budget_tokens"] == 16384

            routes = m.format_model_routes(include_defaults=True)
            assert "request sampling=balanced/deterministic" in routes
            assert "structured=on(json_schema,grammar)" in routes
            assert "reasoning=on:deepseek/default/xhigh" in routes
            assert "scheduling idle=300s" in routes
            assert "safety disabled=tools/props/slots" in routes

            # The same native chat/worker paths, now on Flash Next, must use
            # its card rather than the generic balanced/deterministic values.
            for info in catalog["routes"].values():
                info["modelId"] = "qwen3.8-flash-next-gsq-iq3-s"
            m.atomic_write(m.local_models_path(), json.dumps(catalog) + "\n")
            m.quiet_model([{"role": "user", "content": "synthetic chat"}], timeout=2)
            assert FakeHandler.payloads[-1]["temperature"] == 1.0
            m.call_model_with_callback([{"role": "user", "content": "synthetic stream"}],
                                      on_token=lambda _token: None, timeout=2)
            assert FakeHandler.payloads[-1]["temperature"] == 1.0
            m.quiet_model([{"role": "user", "content": "synthetic memory"}], timeout=2,
                          route=m.MODEL_ROUTE_MEMORY, sampling_preset="deterministic", json_schema=schema)
            assert FakeHandler.payloads[-1]["temperature"] == 1.0
            record = m.read_last_model_call()
            assert record["temperature"] == record["request_temperature"] == 1.0
    finally:
        server.shutdown()
        server.server_close()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_conversation_reasoning_command_controls_qwen38_presets(m):
    with isolated_state():
        catalog = {
            "realm": "work",
            "manager": {"kind": "systemd-socket-worker"},
            "routes": {
                "qwen38-chat-default": {
                    "endpoint": "unix:///tmp/qwen38-chat-default.sock",
                    "modelId": "qwen3.8-27b-ad-q5-k-m",
                    "tasks": ["chat", "default_chat"],
                    "route_profile": "default",
                    "selection": {
                        "default": True,
                        "exclusiveLane": "large-chat",
                        "chat": {"name": "qwen38-default", "aliases": ["default"], "selectable": True},
                    },
                    "request_policy": {
                        "reasoning": {
                            "supported": True,
                            "format": "deepseek",
                            "default_preset": "xhigh",
                            "per_request_budget_field": "thinking_budget_tokens",
                            "per_request_enable_field": "chat_template_kwargs.enable_thinking",
                            "per_request_effort_field": "reasoning_effort",
                            "effort_presets": {"low": "low", "medium": "medium", "xhigh": "xhigh"},
                            "presets": {
                                "off": {"enable_thinking": False},
                                "low": {"enable_thinking": True},
                                "medium": {"enable_thinking": True},
                                "xhigh": {"enable_thinking": True},
                            },
                        }
                    },
                },
                "muse-glimmer-long": {
                    "endpoint": "unix:///tmp/muse-glimmer-long.sock",
                    "modelId": "muse-glimmer-30b-kquant-17gb",
                    "tasks": ["chat", "long_context_chat", "max_context_chat"],
                    "route_profile": "max",
                    "selection": {
                        "default": False,
                        "priority": 90,
                        "chat": {"name": "muse-glimmer", "aliases": ["muse"], "selectable": True},
                    },
                    "request_policy": {
                        "reasoning": {
                            "supported": True,
                            "required": True,
                            "can_disable": False,
                            "default_preset": "high",
                            "per_request_effort_field": "chat_template_kwargs.reasoning_strength",
                            "effort_presets": {
                                "low": "low",
                                "medium": "medium",
                                "high": "high",
                                "xhigh": "xhigh",
                            },
                            "presets": {"low": {}, "medium": {}, "high": {}, "xhigh": {}},
                        }
                    },
                },
            },
        }
        m.ensure_private_dir(m.config_root())
        m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
        conv = m.new_conversation("Reasoning controls")

        medium = m.shared_command_request("/reasoning medium", conv)
        assert medium is not None
        assert medium.kind == m.COMMAND_KIND_MUTATION
        _label, run_medium = medium
        assert "medium (reasoning level medium)" in run_medium()
        assert conv["reasoning_preset"] == "medium"

        route_info = m.conversation_chat_route(conv)
        selected = m.selected_reasoning_preset(
            route_info,
            m.MODEL_ROUTE_CHAT,
            explicit=m.conversation_reasoning_preset(conv),
        )
        payload = m.chat_completion_payload(
            route_info,
            [{"role": "user", "content": "hello"}],
            temperature=0.7,
            stream=True,
            reasoning_preset=selected,
        )
        assert payload["reasoning_effort"] == "medium"
        assert payload["chat_template_kwargs"]["enable_thinking"] is True

        off = m.shared_command_request("/reasoning off", conv)
        assert off is not None
        _label, run_off = off
        assert "off (thinking off)" in run_off()
        route_info = m.conversation_chat_route(conv)
        selected = m.selected_reasoning_preset(
            route_info,
            m.MODEL_ROUTE_CHAT,
            explicit=m.conversation_reasoning_preset(conv),
        )
        assert selected == "off"
        payload = m.chat_completion_payload(
            route_info,
            [{"role": "user", "content": "hello"}],
            temperature=0.7,
            stream=True,
            reasoning_preset=selected,
        )
        assert payload["chat_template_kwargs"]["enable_thinking"] is False
        assert "thinking_budget_tokens" not in payload
        assert "reasoning_effort" not in payload

        auto = m.shared_command_request("/reasoning auto", conv)
        assert auto is not None
        _label, run_auto = auto
        assert "route/environment default" in run_auto()
        assert "reasoning_preset" not in conv
        assert m.selected_reasoning_preset(route_info, m.MODEL_ROUTE_CHAT) == "xhigh"

        m.configure_conversation_model(conv, "muse-glimmer")
        muse_route = m.conversation_chat_route(conv)
        assert m.selected_reasoning_preset(muse_route, m.MODEL_ROUTE_CHAT) == "high"
        assert m.declared_reasoning_presets(muse_route) == ["low", "medium", "high", "xhigh"]
        try:
            m.configure_conversation_reasoning(conv, "off")
        except SystemExit as exc:
            assert "low, medium, high, xhigh, auto" in str(exc)
        else:
            raise AssertionError("Muse Glimmer must reject reasoning=off")
        m.configure_conversation_reasoning(conv, "xhigh")
        muse_payload = m.chat_completion_payload(
            muse_route,
            [{"role": "user", "content": "hello"}],
            temperature=0.7,
            stream=True,
            reasoning_preset=m.conversation_reasoning_preset(conv),
        )
        assert muse_payload["chat_template_kwargs"]["reasoning_strength"] == "xhigh"
        assert "reasoning_effort" not in muse_payload


def test_conversation_model_command_selects_named_models(m):
    old_context_mode = os.environ.get(m.CHAT_CONTEXT_MODE_ENV)
    try:
        os.environ.pop(m.CHAT_CONTEXT_MODE_ENV, None)
        with isolated_state():
            routes = {}
            for route_id, model_name, context_tokens, priority, profile, selectable in (
                ("qwen38-chat-default", "qwen38-default", 32768, 120, "default", True),
                ("qwen38-chat-xhigh", "qwen38-default", 32768, 100, "quality", False),
                ("qwen38-chat-long", "qwen38-long", 65536, 80, "deep", True),
                ("qwen38-chat-longest", "qwen38-longest", 131072, 40, "max", True),
                ("muse-glimmer-long", "muse-glimmer", 131072, 90, "long", True),
            ):
                routes[route_id] = {
                    "endpoint": f"unix:///tmp/{route_id}.sock",
                    "modelId": "muse-glimmer-30b" if model_name == "muse-glimmer" else (
                        "qwen3.8-27b-ud-q5-k-xl" if context_tokens == 32768 else "qwen3.8-27b-ud-q5-k-m"
                    ),
                    "quant": "KQuant-17GB" if model_name == "muse-glimmer" else (
                        "UD-Q5_K_XL" if context_tokens == 32768 else "UD-Q5_K_M"
                    ),
                    "tasks": ["chat", f"{profile}_context_chat"],
                    "route_profile": profile,
                    "context_tokens": context_tokens,
                    "selection": {
                        "default": profile == "default",
                        "priority": priority,
                        "chat": {
                            "name": model_name,
                            "aliases": [profile] if selectable else [],
                            "selectable": selectable,
                        },
                    },
                }
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": routes,
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            conv = m.new_conversation("Model controls")

            long_model = m.shared_command_request("/model qwen38-long", conv)
            assert long_model is not None
            assert long_model.kind == m.COMMAND_KIND_MUTATION
            _label, run_long = long_model
            report = run_long()
            assert conv["chat_model"] == "qwen38-long"
            assert "qwen38-chat-long" in report
            assert "quant=UD-Q5_K_M" in report
            assert "proactive prompt budget: 49152 tokens" in report

            selected, governor = m.model_route_for_request(
                m.MODEL_ROUTE_CHAT,
                [{"role": "user", "content": "hello"}],
                chat_model=m.conversation_chat_model(conv),
            )
            assert selected["catalog_route"] == "qwen38-chat-long"
            assert governor["selected_tier"] == "chat_deep"
            status = m.format_status(conv)
            assert "chat model: qwen38-long -> qwen38-chat-long" in status
            assert "endpoint: unix:///tmp/qwen38-chat-long.sock" in status

            ui = object.__new__(m.MotokoTui)
            ui.conv = conv
            ui.input_buffer = "/model "
            ui.cursor = len(ui.input_buffer)
            options = ui.compute_dropdown_options()
            assert [row["value"] for row in options] == [
                "qwen38-default",
                "qwen38-long",
                "qwen38-longest",
                "muse-glimmer",
                "auto",
            ]

            ui.input_buffer = "/model qwen38-l"
            ui.cursor = len(ui.input_buffer)
            options = ui.compute_dropdown_options()
            assert [(row["kind"], row["value"]) for row in options] == [
                ("chat-model", "qwen38-long"),
                ("chat-model", "qwen38-longest"),
            ]

            auto = m.shared_command_request("/model auto", conv)
            assert auto is not None
            _label, run_auto = auto
            assert "catalog default" in run_auto()
            assert "chat_model" not in conv

            legacy = m.shared_command_request("/context deep", conv)
            assert legacy is not None
            _label, run_legacy = legacy
            assert "deprecated" in run_legacy()
            assert conv["chat_model"] == "muse-glimmer"
    finally:
        if old_context_mode is None:
            os.environ.pop(m.CHAT_CONTEXT_MODE_ENV, None)
        else:
            os.environ[m.CHAT_CONTEXT_MODE_ENV] = old_context_mode


def test_prepare_chat_messages_compacts_at_catalog_quality_budget(m):
    old_build_messages = m.build_messages
    old_compact_conversation = m.compact_conversation
    old_context_mode = os.environ.get(m.CHAT_CONTEXT_MODE_ENV)
    phases = []
    calls = []
    try:
        os.environ.pop(m.CHAT_CONTEXT_MODE_ENV, None)
        with isolated_state():
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen38-chat-default": {
                        "endpoint": "unix:///tmp/qwen38-chat-default.sock",
                        "modelId": "qwen3.8-27b-ud-q5-k-xl",
                        "tasks": ["chat", "default_chat"],
                        "route_profile": "default",
                        "context_tokens": 32768,
                        "selection": {"default": True, "priority": 120},
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            conv = {"messages": [{"role": "user", "content": str(index)} for index in range(10)]}

            def fake_build_messages(_conv, _query="", *, project_scope=None, cancel_event=None, model_selector=None):
                calls.append("build")
                chars = 1000 if _conv.get("compacted_for_test") else 110000
                return [{"role": "system", "content": "x" * chars}], [{"kind": "chunk"}]

            def fake_compact_conversation(_conv, **_kwargs):
                calls.append("compact")
                _conv["compacted_for_test"] = True
                _conv["messages"] = _conv["messages"][-m.COMPACT_KEEP_MESSAGES :]
                return True

            m.build_messages = fake_build_messages
            m.compact_conversation = fake_compact_conversation
            messages, sources, preparation = m.prepare_chat_messages(
                conv,
                "question",
                phase_callback=phases.append,
            )
            assert calls == ["build", "compact", "build"]
            assert phases == ["retrieving", "compacting", "retrieving"]
            assert preparation["compacted"] is True
            assert preparation["prompt_budget_tokens"] == 24576
            assert preparation["compaction_recommended"] is False
            assert messages[0]["content"].startswith("x" * 1000 + "\n\nCurrent date and time")
            assert preparation["final_prompt_tokens_estimate"] == m.estimate_messages_tokens(messages)
            assert preparation["final_prompt_tokens_estimate"] < preparation["prompt_budget_tokens"]
            assert sources == [{"kind": "chunk"}]

            calls.clear()
            phases.clear()
            conv.pop("compacted_for_test", None)
            conv["messages"] = conv["messages"][-m.COMPACT_KEEP_MESSAGES :]
            try:
                m.prepare_chat_messages(
                    conv,
                    "question",
                    phase_callback=phases.append,
                )
            except SystemExit as exc:
                assert "choose a larger-context /model" in str(exc)
            else:
                raise AssertionError("quality policy should refuse an over-budget prompt that cannot compact")
            assert calls == ["build"]
            assert phases == ["retrieving"]
    finally:
        m.build_messages = old_build_messages
        m.compact_conversation = old_compact_conversation
        if old_context_mode is None:
            os.environ.pop(m.CHAT_CONTEXT_MODE_ENV, None)
        else:
            os.environ[m.CHAT_CONTEXT_MODE_ENV] = old_context_mode


def test_chat_context_governor_selects_declared_route_profiles(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state():
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen36-chat-default": {
                        "endpoint": "unix:///run/motoko-llm/work/qwen36-chat-default.sock",
                        "modelId": "qwen3.6-27b-mtp-ud-q5-k-xl",
                        "tasks": ["chat", "default_chat", "deep_synthesis"],
                        "route_profile": "default",
                        "context_tokens": 32768,
                        "kv_offload": True,
                        "kv_cache": {"location": "gpu"},
                        "selection": {"default": True, "priority": 100},
                    },
                    "qwen36-chat-quality": {
                        "endpoint": "unix:///run/motoko-llm/work/qwen36-chat-quality.sock",
                        "modelId": "qwen3.6-27b-mtp-ud-q5-k-xl",
                        "tasks": ["chat", "quality_chat", "short_context_chat", "deep_synthesis"],
                        "route_profile": "quality",
                        "context_tokens": 32768,
                        "kv_offload": True,
                        "kv_cache": {"location": "gpu"},
                        "selection": {"priority": 80},
                    },
                    "qwen36-chat-deep": {
                        "endpoint": "unix:///run/motoko-llm/work/qwen36-chat-deep.sock",
                        "modelId": "qwen3.6-27b-ud-q4-k-xl",
                        "tasks": ["chat", "long_context_chat", "deep_synthesis"],
                        "route_profile": "deep",
                        "context_tokens": 65536,
                        "kv_offload": True,
                        "kv_cache": {"location": "gpu"},
                        "selection": {"priority": 70},
                    },
                    "qwen36-chat-max": {
                        "endpoint": "unix:///run/motoko-llm/work/qwen36-chat-max.sock",
                        "modelId": "qwen3.6-27b-ud-q4-k-xl",
                        "tasks": ["chat", "max_context_chat", "deep_synthesis"],
                        "route_profile": "max",
                        "context_tokens": 131072,
                        "kv_offload": False,
                        "kv_cache": {"location": "host-ram"},
                        "selection": {"priority": 30},
                    },
                    "legacy-max-task-route": {
                        "endpoint": "unix:///run/motoko-llm/work/legacy-max-task-route.sock",
                        "modelId": "legacy-q4",
                        "tasks": ["chat", "max_context_chat"],
                        "context_tokens": 196608,
                        "selection": {"priority": 999},
                    },
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            assert m.route_profile_value({"route_profile": "long"}) == "deep"

            small, small_governor = m.select_chat_route([{"role": "user", "content": "hello"}])
            assert small["catalog_route"] == "qwen36-chat-default"
            assert small["quant"] == "UD-Q5-K-XL"
            assert small_governor["selected_tier"] == "chat_default"
            assert small_governor["reason"] == "auto:catalog-default"
            assert small_governor["prompt_budget_tokens"] == 24576
            assert small_governor["threshold_source"] == "catalog-context-tokens"
            assert not m.route_kv_offload_disabled(small)

            quality, quality_governor = m.select_chat_route(
                [{"role": "user", "content": "hello"}],
                mode="quality",
            )
            assert quality["catalog_route"] == "qwen36-chat-quality"
            assert quality_governor["selected_tier"] == "chat_quality"

            grown_history = [{"role": "user", "content": "x" * ((small_governor["prompt_budget_tokens"] + 1000) * 4)}]
            preserved, preserved_governor = m.select_chat_route(grown_history)
            assert preserved["catalog_route"] == "qwen36-chat-default"
            assert preserved["quant"] == small["quant"]
            assert preserved_governor["selected_tier"] == "chat_default"
            assert preserved_governor["compaction_recommended"] is True
            assert "compact and retrieve" in preserved_governor["reason"]

            deep, deep_governor = m.select_chat_route(grown_history, mode="deep")
            assert deep["catalog_route"] == "qwen36-chat-deep"
            assert deep_governor["selected_tier"] == "chat_deep"

            selected, governor = m.select_chat_route(grown_history, mode="max")
            assert selected["catalog_route"] == "qwen36-chat-max"
            assert governor["selected_tier"] == "chat_max"
            assert governor["max_route_available"] is True
            assert m.route_kv_offload_disabled(selected)
            assert "Chat models:" in m.format_model_routes(include_defaults=True)
            assert "profile=default" in m.format_model_routes(include_defaults=True)
            assert "prompt-budget=24576" in m.format_model_routes(include_defaults=True)
    finally:
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_chat_context_governor_falls_back_without_max_profile(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state():
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen36-chat": {
                        "endpoint": "unix:///run/motoko-llm/work/qwen36-chat.sock",
                        "modelId": "qwen3.6-27b-mtp-ud-q5-k-xl",
                        "tasks": ["chat", "deep_synthesis"],
                        "args": ["--ctx-size", "131072"],
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            large = [{"role": "user", "content": "x" * 600000}]
            selected, governor = m.select_chat_route(large, mode="max")
            assert selected["catalog_route"] == "qwen36-chat"
            assert governor["preferred_tier"] == "chat_max"
            assert "max route unavailable" in governor["reason"]
    finally:
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_route_kv_offload_notice_detects_catalog_flag(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state():
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen36-chat-max": {
                        "endpoint": "unix:///run/motoko-llm/work/qwen36-chat-max.sock",
                        "modelId": "qwen3.6-27b-ud-q4-k-xl",
                        "tasks": ["chat", "max_context_chat", "deep_synthesis"],
                        "route_profile": "max",
                        "context_tokens": 262144,
                        "kv_offload": False,
                        "kv_cache": {"location": "host-ram"},
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            route, _governor = m.select_chat_route([{"role": "user", "content": "hello"}], mode="max")
            assert m.route_kv_offload_disabled(route)
    finally:
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_tui_kv_notice_blinks_for_three_seconds(m):
    ui = object.__new__(m.MotokoTui)
    ui.kv_notice_started_monotonic = 100.0
    ui.kv_notice_until_monotonic = 103.0
    assert ui.kv_notice_visible(100.1)
    assert not ui.kv_notice_visible(100.6)
    assert ui.kv_notice_visible(101.1)
    assert not ui.kv_notice_active(103.1)


def test_last_call_telemetry_is_content_free(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    FakeHandler.payloads = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        os.environ["MOTOKO_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        with isolated_state():
            reply = m.call_model(
                [{"role": "user", "content": "secret phrase that must not be stored"}],
                echo=False,
                timeout=2,
                source_count=3,
            )
            assert reply == "hello"
            record = m.read_last_model_call()
            assert record["status"] == "completed"
            assert record["source_count"] == 3
            serialized = json.dumps(record, ensure_ascii=False)
            assert "secret phrase" not in serialized
            assert "hello" not in serialized
            text = m.format_last_model_call(record)
            assert "last model call:" in text
            assert "including background work and other chats" in text
            assert "estimated prompt tok" in text
    finally:
        server.shutdown()
        server.server_close()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint


def test_declared_quantization_reaches_model_selector_and_telemetry(m):
    with isolated_state():
        route = {
            "endpoint": "unix:///tmp/synthetic-deepseek.sock",
            "modelId": "synthetic-deepseek-ud-q8-k-xl",
            "quantization": "UD-Q8_K_XL",
            "tasks": ["chat"],
            "context_tokens": 262144,
            "selection": {"default": True, "chat": {"name": "deepseek", "selectable": True}},
        }
        m.ensure_private_dir(m.config_root())
        m.atomic_write(m.local_models_path(), json.dumps({"routes": {"deepseek": route}}))
        info, governor = m.model_route_for_request(m.MODEL_ROUTE_CHAT, [], chat_model="deepseek")
        assert info["quant"] == "UD-Q8_K_XL"
        assert "quant=UD-Q8_K_XL" in m.format_conversation_model({"chat_model": "deepseek"})
        assert m.model_call_started_record(info, governor)["quant"] == "UD-Q8_K_XL"


def test_context_bench_dry_run_uses_governor_without_model_call(m):
    with isolated_state():
        report = m.run_context_bench(dry_run=True, targets=[1000])
        assert report["dry_run"] is True
        assert report["rows"][0]["estimated_prompt_tokens"] > 0
        assert "dry-run" in m.format_context_bench(report)


def test_embedding_route_fails_fast_when_model_file_missing(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state() as tmp:
            missing = tmp / "missing-embedding.gguf"
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen3-embedding-0b6": {
                        "kind": "embedding",
                        "endpoint": f"unix://{tmp / 'embed.sock'}",
                        "modelId": "qwen3-embedding-0.6b-q8-0",
                        "model_path": str(missing),
                        "tasks": ["embedding", "vector_index", "vector_query"],
                        "endpoint_paths": ["/v1/embeddings"],
                        "embedding_dimensions": 1024,
                        "maxParallel": 32,
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            try:
                m.embedding_route_info()
                raise AssertionError("expected missing embedding model file to fail fast")
            except SystemExit as exc:
                text = str(exc)
            assert "embedding route qwen3-embedding-0b6 declared model file is missing" in text
            assert str(missing) in text
            assert "verify declared model files" in text or "motoko-model helper is not on PATH" in text
    finally:
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_local_model_status_diagnostic_uses_catalog_route_without_hashing(m):
    with isolated_state() as tmp:
        socket_dir = tmp / "sockets"
        socket_dir.mkdir()
        route_info = {
            "route": m.MODEL_ROUTE_TOPIC,
            "catalog_route": "qwen35-9b-worker",
            "endpoint": f"unix://{socket_dir / 'qwen35-9b-worker.sock'}",
            "model_path": str(tmp / "missing.gguf"),
            "download_url": "https://example.invalid/model.gguf",
            "download_hash": "sha256-test",
        }
        old_run_helper = m.run_local_model_helper
        old_which = m.shutil.which
        calls = []

        def fake_run_helper(command, info, *, timeout=m.LOCAL_MODEL_HELPER_TIMEOUT_SECONDS):
            calls.append((command, m.local_model_helper_route(info), timeout))
            if command == "status":
                return "\n".join(
                    [
                        "realm=work",
                        "route=qwen35-9b-worker",
                        "socket=active",
                        "proxy=activating",
                        "backend=activating",
                    ]
                )
            raise AssertionError(f"unexpected helper command: {command}")

        try:
            m.run_local_model_helper = fake_run_helper
            m.shutil.which = lambda name: "/run/current-system/sw/bin/motoko-model" if name == "motoko-model" else old_which(name)
            hint = m.local_model_verify_hint(route_info)
            assert "route=qwen35-9b-worker" in hint
            assert "proxy=activating" in hint
            assert "declared model file is missing" in hint
            assert "motoko-model verify qwen35-9b-worker" in hint
            assert calls == [("status", "qwen35-9b-worker", m.LOCAL_MODEL_HELPER_TIMEOUT_SECONDS)]
            compact = m.compact_local_model_status(fake_run_helper("status", route_info))
            assert compact == "route=qwen35-9b-worker socket=active proxy=activating backend=activating"
        finally:
            m.run_local_model_helper = old_run_helper
            m.shutil.which = old_which


def test_worker_route_releases_idle_large_chat_route(m):
    with isolated_state() as tmp:
        socket_dir = tmp / "sockets"
        socket_dir.mkdir()
        catalog = {
            "realm": "work",
            "manager": {"kind": "systemd-socket-worker"},
            "routes": {
                "qwen36-chat-default": {
                    "endpoint": f"unix://{socket_dir / 'qwen36-chat-default.sock'}",
                    "modelId": "qwen3.6-27b-mtp-ud-q4-k-xl",
                    "tasks": ["chat", "default_chat"],
                    "route_profile": "default",
                    "selection": {"default": True, "priority": 100},
                    "scheduling": {"exclusiveLane": "large-chat", "parallelSlots": 1, "fanout": False},
                },
                "qwen35-2b-worker": {
                    "endpoint": f"unix://{socket_dir / 'qwen35-2b-worker.sock'}",
                    "modelId": "qwen3.5-2b-q4-k-m",
                    "tasks": ["memory_maintenance"],
                    "scheduling": {"parallelSlots": 8, "fanout": True},
                },
            },
        }
        m.ensure_private_dir(m.config_root())
        m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

        old_status = m.local_model_status_text
        old_run_helper = m.run_local_model_helper
        calls = []
        try:
            m.local_model_status_text = lambda info: (
                "route=qwen36-chat-default\nsocket=active\nproxy=active\nbackend=active\nactive_requests=0\n"
                if m.local_model_helper_route(info) == "qwen36-chat-default"
                else "route=qwen35-2b-worker\nsocket=active\nproxy=inactive\nbackend=inactive\n"
            )

            def fake_run_helper(command, info, *, timeout=m.LOCAL_MODEL_HELPER_TIMEOUT_SECONDS):
                calls.append((command, m.local_model_helper_route(info)))
                return "stopped"

            m.run_local_model_helper = fake_run_helper
            worker = m.model_route(m.MODEL_ROUTE_MEMORY)
            notes = m.prepare_worker_route_residency(worker)
            assert notes == ["released qwen36-chat-default"]
            assert calls == [("stop", "qwen36-chat-default")]
        finally:
            m.local_model_status_text = old_status
            m.run_local_model_helper = old_run_helper


def test_worker_route_defers_when_large_chat_route_is_busy(m):
    with isolated_state() as tmp:
        socket_dir = tmp / "sockets"
        socket_dir.mkdir()
        catalog = {
            "realm": "work",
            "manager": {"kind": "systemd-socket-worker"},
            "routes": {
                "qwen36-chat-default": {
                    "endpoint": f"unix://{socket_dir / 'qwen36-chat-default.sock'}",
                    "modelId": "qwen3.6-27b-mtp-ud-q4-k-xl",
                    "tasks": ["chat", "default_chat"],
                    "route_profile": "default",
                    "selection": {"default": True, "priority": 100},
                    "scheduling": {"exclusiveLane": "large-chat", "parallelSlots": 1, "fanout": False},
                },
                "qwen35-2b-worker": {
                    "endpoint": f"unix://{socket_dir / 'qwen35-2b-worker.sock'}",
                    "modelId": "qwen3.5-2b-q4-k-m",
                    "tasks": ["memory_maintenance"],
                    "scheduling": {"parallelSlots": 8, "fanout": True},
                },
            },
        }
        m.ensure_private_dir(m.config_root())
        m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

        old_status = m.local_model_status_text
        old_run_helper = m.run_local_model_helper
        calls = []
        try:
            m.local_model_status_text = lambda info: (
                "route=qwen36-chat-default\nsocket=active\nproxy=active\nbackend=active\nactive_requests=1\n"
                if m.local_model_helper_route(info) == "qwen36-chat-default"
                else "route=qwen35-2b-worker\nsocket=active\nproxy=inactive\nbackend=inactive\n"
            )
            m.run_local_model_helper = lambda command, info, **_kwargs: calls.append(
                (command, m.local_model_helper_route(info))
            )
            worker = m.model_route(m.MODEL_ROUTE_MEMORY)
            try:
                m.prepare_worker_route_residency(worker)
            except m.RouteResidencyBusy as exc:
                assert "queued behind active chat route qwen36-chat-default" in str(exc)
            else:
                raise AssertionError("busy large chat route should defer worker route")
            assert calls == []
        finally:
            m.local_model_status_text = old_status
            m.run_local_model_helper = old_run_helper


def test_worker_route_waits_for_recent_large_chat_grace(m):
    with isolated_state() as tmp:
        socket_dir = tmp / "sockets"
        catalog = {
            "realm": "work",
            "manager": {"kind": "systemd-socket-worker"},
            "routes": {
                "qwen36-chat-default": {
                    "endpoint": f"unix://{socket_dir / 'qwen36-chat-default.sock'}",
                    "modelId": "qwen3.6-27b-mtp-ud-q4-k-xl",
                    "tasks": ["chat", "default_chat"],
                    "route_profile": "default",
                    "selection": {"default": True, "priority": 100},
                    "idle_seconds": 120,
                    "scheduling": {"exclusiveLane": "large-chat", "parallelSlots": 1, "fanout": False},
                },
                "qwen35-2b-worker": {
                    "endpoint": f"unix://{socket_dir / 'qwen35-2b-worker.sock'}",
                    "modelId": "qwen3.5-2b-q4-k-m",
                    "tasks": ["memory_maintenance"],
                    "scheduling": {"parallelSlots": 8, "fanout": True},
                },
            },
        }
        m.ensure_private_dir(m.config_root())
        m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
        m.atomic_write(
            m.last_model_call_path(),
            json.dumps(
                {
                    "schema": m.MODEL_CALL_TELEMETRY_SCHEMA_VERSION,
                    "status": "completed",
                    "route": m.MODEL_ROUTE_CHAT,
                    "catalog_route": "qwen36-chat-default",
                    "finished": m.now(),
                },
                ensure_ascii=False,
            )
            + "\n",
        )

        old_status = m.local_model_status_text
        old_run_helper = m.run_local_model_helper
        calls = []
        try:
            m.local_model_status_text = lambda info: (
                "route=qwen36-chat-default\nsocket=active\nproxy=active\nbackend=active\nactive_requests=0\n"
                if m.local_model_helper_route(info) == "qwen36-chat-default"
                else "route=qwen35-2b-worker\nsocket=active\nproxy=inactive\nbackend=inactive\n"
            )
            m.run_local_model_helper = lambda command, info, **_kwargs: calls.append(
                (command, m.local_model_helper_route(info))
            )
            worker = m.model_route(m.MODEL_ROUTE_MEMORY)
            try:
                m.prepare_worker_route_residency(worker)
            except m.RouteResidencyBusy as exc:
                assert "waiting" in str(exc)
                assert "recent chat route qwen36-chat-default" in str(exc)
            else:
                raise AssertionError("recent chat route should keep its residency grace")
            assert calls == []
        finally:
            m.local_model_status_text = old_status
            m.run_local_model_helper = old_run_helper


def test_worker_route_releases_idle_declared_exclusive_lane_peer(m):
    with isolated_state() as tmp:
        socket_dir = tmp / "sockets"
        socket_dir.mkdir()
        catalog = {
            "realm": "work",
            "manager": {"kind": "systemd-socket-worker"},
            "routes": {
                "worker-a": {
                    "endpoint": f"unix://{socket_dir / 'worker-a.sock'}",
                    "modelId": "worker-a-model",
                    "tasks": ["index_corpus"],
                    "scheduling": {"exclusiveLane": "gpu-heavy", "parallelSlots": 1, "fanout": False},
                },
                "worker-b": {
                    "endpoint": f"unix://{socket_dir / 'worker-b.sock'}",
                    "modelId": "worker-b-model",
                    "tasks": ["audit"],
                    "scheduling": {"exclusiveLane": "gpu-heavy", "parallelSlots": 1, "fanout": False},
                },
            },
        }
        m.ensure_private_dir(m.config_root())
        m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

        old_status = m.local_model_status_text
        old_run_helper = m.run_local_model_helper
        calls = []
        try:
            m.local_model_status_text = lambda info: (
                "route=worker-b\nsocket=active\nproxy=active\nbackend=active\nactive_requests=0\n"
                if m.local_model_helper_route(info) == "worker-b"
                else "route=worker-a\nsocket=active\nproxy=inactive\nbackend=inactive\n"
            )

            def fake_run_helper(command, info, *, timeout=m.LOCAL_MODEL_HELPER_TIMEOUT_SECONDS):
                calls.append((command, m.local_model_helper_route(info)))
                return "stopped"

            m.run_local_model_helper = fake_run_helper
            worker = m.catalog_route_info("worker-a", logical_route=m.MODEL_ROUTE_INDEX_CORPUS)
            notes = m.prepare_route_residency_for_request(worker)
            assert notes == ["released worker-b"]
            assert calls == [("stop", "worker-b")]
        finally:
            m.local_model_status_text = old_status
            m.run_local_model_helper = old_run_helper


def test_worker_route_defers_when_declared_exclusive_lane_peer_is_busy(m):
    with isolated_state() as tmp:
        socket_dir = tmp / "sockets"
        socket_dir.mkdir()
        catalog = {
            "realm": "work",
            "manager": {"kind": "systemd-socket-worker"},
            "routes": {
                "worker-a": {
                    "endpoint": f"unix://{socket_dir / 'worker-a.sock'}",
                    "modelId": "worker-a-model",
                    "tasks": ["index_corpus"],
                    "scheduling": {"exclusiveLane": "gpu-heavy", "parallelSlots": 1, "fanout": False},
                },
                "worker-b": {
                    "endpoint": f"unix://{socket_dir / 'worker-b.sock'}",
                    "modelId": "worker-b-model",
                    "tasks": ["audit"],
                    "scheduling": {"exclusiveLane": "gpu-heavy", "parallelSlots": 1, "fanout": False},
                },
            },
        }
        m.ensure_private_dir(m.config_root())
        m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

        old_status = m.local_model_status_text
        old_run_helper = m.run_local_model_helper
        calls = []
        try:
            m.local_model_status_text = lambda info: (
                "route=worker-b\nsocket=active\nproxy=active\nbackend=active\nactive_requests=1\n"
                if m.local_model_helper_route(info) == "worker-b"
                else "route=worker-a\nsocket=active\nproxy=inactive\nbackend=inactive\n"
            )
            m.run_local_model_helper = lambda command, info, **_kwargs: calls.append(
                (command, m.local_model_helper_route(info))
            )
            worker = m.catalog_route_info("worker-a", logical_route=m.MODEL_ROUTE_INDEX_CORPUS)
            try:
                m.prepare_route_residency_for_request(worker)
            except m.RouteResidencyBusy as exc:
                assert "exclusive lane gpu-heavy" in str(exc)
            else:
                raise AssertionError("busy exclusive-lane peer should defer worker route")
            assert calls == []
        finally:
            m.local_model_status_text = old_status
            m.run_local_model_helper = old_run_helper


def test_chat_route_releases_idle_worker_routes(m):
    with isolated_state() as tmp:
        socket_dir = tmp / "sockets"
        catalog = {
            "realm": "work",
            "manager": {"kind": "systemd-socket-worker"},
            "routes": {
                "qwen36-chat-default": {
                    "endpoint": f"unix://{socket_dir / 'qwen36-chat-default.sock'}",
                    "modelId": "qwen3.6-27b-mtp-ud-q4-k-xl",
                    "tasks": ["chat", "default_chat"],
                    "route_profile": "default",
                    "selection": {"default": True, "priority": 100},
                    "scheduling": {"exclusiveLane": "large-chat", "parallelSlots": 1, "fanout": False},
                },
                "qwen35-2b-worker": {
                    "endpoint": f"unix://{socket_dir / 'qwen35-2b-worker.sock'}",
                    "modelId": "qwen3.5-2b-q4-k-m",
                    "tasks": ["memory_maintenance"],
                    "scheduling": {"parallelSlots": 8, "fanout": True},
                },
            },
        }
        m.ensure_private_dir(m.config_root())
        m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

        old_status = m.local_model_status_text
        old_run_helper = m.run_local_model_helper
        calls = []
        try:
            m.local_model_status_text = lambda info: (
                "route=qwen35-2b-worker\nsocket=active\nproxy=active\nbackend=active\nactive_requests=0\n"
                if m.local_model_helper_route(info) == "qwen35-2b-worker"
                else "route=qwen36-chat-default\nsocket=active\nproxy=inactive\nbackend=inactive\n"
            )

            def fake_run_helper(command, info, *, timeout=m.LOCAL_MODEL_HELPER_TIMEOUT_SECONDS):
                calls.append((command, m.local_model_helper_route(info)))
                return "stopped"

            m.run_local_model_helper = fake_run_helper
            chat = m.model_route(m.MODEL_ROUTE_CHAT)
            notes = m.prepare_route_residency_for_request(chat)
            assert notes == ["released qwen35-2b-worker"]
            assert calls == [("stop", "qwen35-2b-worker")]
        finally:
            m.local_model_status_text = old_status
            m.run_local_model_helper = old_run_helper


def test_chat_route_releases_idle_large_chat_peer(m):
    with isolated_state() as tmp:
        socket_dir = tmp / "sockets"
        catalog = {
            "realm": "work",
            "manager": {"kind": "systemd-socket-worker"},
            "routes": {
                "qwen36-chat-default": {
                    "endpoint": f"unix://{socket_dir / 'qwen36-chat-default.sock'}",
                    "modelId": "qwen3.6-27b-mtp-ud-q4-k-xl",
                    "tasks": ["chat", "default_chat"],
                    "lane": "large-chat",
                    "route_profile": "default",
                    "selection": {"default": True, "priority": 100},
                    "scheduling": {"parallelSlots": 1, "fanout": False},
                },
                "qwen36-chat-quality": {
                    "endpoint": f"unix://{socket_dir / 'qwen36-chat-quality.sock'}",
                    "modelId": "qwen3.6-27b-mtp-ud-q5-k-xl",
                    "tasks": ["chat", "quality_chat"],
                    "route_profile": "quality",
                    "selection": {"priority": 80, "exclusiveLane": "large-chat"},
                    "scheduling": {"parallelSlots": 1, "fanout": False},
                },
            },
        }
        m.ensure_private_dir(m.config_root())
        m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

        old_status = m.local_model_status_text
        old_run_helper = m.run_local_model_helper
        calls = []
        try:
            m.local_model_status_text = lambda info: (
                "route=qwen36-chat-default\nsocket=active\nproxy=active\nbackend=active\nactive_requests=0\n"
                if m.local_model_helper_route(info) == "qwen36-chat-default"
                else "route=qwen36-chat-quality\nsocket=active\nproxy=inactive\nbackend=inactive\n"
            )

            def fake_run_helper(command, info, *, timeout=m.LOCAL_MODEL_HELPER_TIMEOUT_SECONDS):
                calls.append((command, m.local_model_helper_route(info)))
                return "stopped"

            m.run_local_model_helper = fake_run_helper
            quality = m.catalog_route_info("qwen36-chat-quality", logical_route=m.MODEL_ROUTE_CHAT)
            notes = m.prepare_route_residency_for_request(quality)
            assert notes == ["released qwen36-chat-default"]
            assert calls == [("stop", "qwen36-chat-default")]
        finally:
            m.local_model_status_text = old_status
            m.run_local_model_helper = old_run_helper


def test_chat_route_defers_when_large_chat_peer_is_busy(m):
    with isolated_state() as tmp:
        socket_dir = tmp / "sockets"
        catalog = {
            "realm": "work",
            "manager": {"kind": "systemd-socket-worker"},
            "routes": {
                "qwen36-chat-default": {
                    "endpoint": f"unix://{socket_dir / 'qwen36-chat-default.sock'}",
                    "modelId": "qwen3.6-27b-mtp-ud-q4-k-xl",
                    "tasks": ["chat", "default_chat"],
                    "route_profile": "default",
                    "selection": {"default": True, "priority": 100, "exclusiveLane": "large-chat"},
                    "scheduling": {"parallelSlots": 1, "fanout": False},
                },
                "qwen36-chat-quality": {
                    "endpoint": f"unix://{socket_dir / 'qwen36-chat-quality.sock'}",
                    "modelId": "qwen3.6-27b-mtp-ud-q5-k-xl",
                    "tasks": ["chat", "quality_chat"],
                    "route_profile": "quality",
                    "selection": {"priority": 80, "exclusiveLane": "large-chat"},
                    "scheduling": {"parallelSlots": 1, "fanout": False},
                },
            },
        }
        m.ensure_private_dir(m.config_root())
        m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

        old_status = m.local_model_status_text
        old_run_helper = m.run_local_model_helper
        calls = []
        try:
            m.local_model_status_text = lambda info: (
                "route=qwen36-chat-default\nsocket=active\nproxy=active\nbackend=active\nactive_requests=1\n"
                if m.local_model_helper_route(info) == "qwen36-chat-default"
                else "route=qwen36-chat-quality\nsocket=active\nproxy=inactive\nbackend=inactive\n"
            )
            m.run_local_model_helper = lambda command, info, **_kwargs: calls.append(
                (command, m.local_model_helper_route(info))
            )
            quality = m.catalog_route_info("qwen36-chat-quality", logical_route=m.MODEL_ROUTE_CHAT)
            try:
                m.prepare_route_residency_for_request(quality)
            except m.RouteResidencyBusy as exc:
                assert "active route qwen36-chat-default" in str(exc)
            else:
                raise AssertionError("busy large chat peer should defer selected chat route")
            assert calls == []
        finally:
            m.local_model_status_text = old_status
            m.run_local_model_helper = old_run_helper


def test_model_residency_lease_blocks_chat_worker_race(m):
    with isolated_state() as tmp:
        socket_dir = tmp / "sockets"
        socket_dir.mkdir()
        chat = {
            "route": m.MODEL_ROUTE_CHAT,
            "catalog_route": "qwen38-chat-default",
            "endpoint": f"unix://{socket_dir / 'qwen38-chat-default.sock'}",
            "route_profile": "default",
            "scheduling": {"exclusiveLane": "large-chat"},
        }
        worker = {
            "route": m.MODEL_ROUTE_MEMORY,
            "catalog_route": "qwen35-2b-worker",
            "endpoint": f"unix://{socket_dir / 'qwen35-2b-worker.sock'}",
            "scheduling": {"parallelSlots": 8},
        }
        old_prepare = m.prepare_route_residency_for_request
        try:
            m.prepare_route_residency_for_request = lambda *_args, **_kwargs: []
            with m.model_route_residency_lease(worker):
                try:
                    with m.model_route_residency_lease(chat):
                        raise AssertionError("chat lease should not overlap a worker lease")
                except m.RouteResidencyBusy as exc:
                    assert "active worker model request" in str(exc)
                else:
                    raise AssertionError("chat lease should defer behind a worker request")
            with m.model_route_residency_lease(chat):
                try:
                    with m.model_route_residency_lease(worker):
                        raise AssertionError("worker lease should not overlap a chat lease")
                except m.RouteResidencyBusy as exc:
                    assert "active chat model request" in str(exc)
                else:
                    raise AssertionError("worker lease should defer behind a chat request")
            with m.model_route_residency_lease(worker):
                pass
        finally:
            m.prepare_route_residency_for_request = old_prepare


def test_open_model_response_direct_calls_prepare_residency(m):
    with isolated_state():
        class FakeResponse:
            def read(self):
                return b"{}"

        @contextlib.contextmanager
        def fake_core(*_args, **_kwargs):
            yield FakeResponse()

        old_core = m.open_model_response_core
        old_prepare = m.prepare_route_residency_for_request
        calls = []
        try:
            m.open_model_response_core = fake_core

            def fake_prepare(route_info, *, phase_callback=None):
                calls.append((m.local_model_helper_route(route_info), phase_callback is not None))
                return []

            m.prepare_route_residency_for_request = fake_prepare
            route_info = {
                "route": "embedding",
                "catalog_route": "qwen3-embedding-0b6",
                "endpoint": "unix:///run/motoko-llm/work/qwen3-embedding-0b6.sock",
                "model": "qwen3-embedding-0.6b-q8-0",
            }
            with m.open_model_response(route_info, {"model": "x"}, timeout=1) as resp:
                assert resp.read() == b"{}"
            assert calls == [("qwen3-embedding-0b6", False)]

            calls.clear()
            with m.open_model_response(route_info, {"model": "x"}, timeout=1, prepare_residency=False) as resp:
                assert resp.read() == b"{}"
            assert calls == []
        finally:
            m.open_model_response_core = old_core
            m.prepare_route_residency_for_request = old_prepare


def test_failed_model_socket_stops_before_eviction_and_transport(m):
    with isolated_state():
        route_info = {"route": "chat", "catalog_route": "synthetic-chat",
                      "endpoint": "unix:///synthetic/chat.sock", "lane": "large-chat"}
        for status in ("socket=failed\nbackend=failed", "socket=active\nbackend=failed\nbackend_result=start-limit-hit"):
            with mock.patch.object(m, "local_model_status_text", return_value=status), \
                 mock.patch.object(m, "run_local_model_helper", side_effect=AssertionError("evicted a peer")), \
                 mock.patch.object(m, "open_model_response_core", side_effect=AssertionError("opened transport")):
                try:
                    with m.open_model_response(route_info, {}, timeout=1):
                        raise AssertionError("failed route accepted a request")
                except m.ModelRouteUnavailable:
                    pass
        with mock.patch.object(m, "local_model_status_text", return_value="socket=active\nbackend=inactive"):
            m.check_model_route_available(route_info)  # Normal cold start remains allowed.


def test_working_note_errors_reuse_original_diagnostic(m):
    from motoko_core.working_state import report_note
    with isolated_state():
        original = m.record_error_diagnostic("model request failed: synthetic missing socket")
        reference = original.split("[error log: ", 1)[1].rstrip("]")
        note = report_note({"status": "deferred", "reason": "transport-error", "error_type": "FileNotFoundError",
                            "errno": "ENOENT", "error_log": reference, "retry_after_seconds": 60})
        self_ui = object.__new__(m.MotokoTui)
        self_ui.messages = []
        self_ui.append("error", note)
        assert self_ui.messages[-1]["content"] == note
        assert len(list((m.state_root() / "errors").glob("*.json"))) == 1


def test_model_service_status_and_stop_use_motoko_model_helper(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state():
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen36-chat": {
                        "endpoint": "unix:///run/motoko-llm/work/qwen36-chat.sock",
                        "modelId": "qwen3.6-27b-mtp-ud-q5-k-xl",
                        "tasks": ["chat", "deep_synthesis"],
                        "maxParallel": 1,
                        "cache": {
                            "prompt": True,
                            "persistentSlotCache": True,
                            "slotsEndpoint": True,
                            "slotSavePath": "/var/lib/motoko-llm-slots-work-qwen36-chat",
                            "slotCacheMaxMiB": 32768,
                        },
                    },
                    "qwen35-2b-worker": {
                        "endpoint": "unix:///run/motoko-llm/work/qwen35-2b-worker.sock",
                        "modelId": "qwen3.5-2b-q4-k-m",
                        "tasks": ["index_chunk", "memory_maintenance"],
                        "maxParallel": 8,
                    },
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            calls = []
            old_run_helper = m.run_local_model_helper

            def fake_run_helper(command, info, *, timeout=m.LOCAL_MODEL_HELPER_TIMEOUT_SECONDS):
                route = m.local_model_helper_route(info)
                calls.append((command, route))
                if command == "status":
                    backend = "inactive" if calls and calls[-2:] == [("stop", route), ("status", route)] else "active"
                    return "\n".join(
                        [
                            "realm=work",
                            f"route={route}",
                            "socket=active",
                            "proxy=active",
                            f"backend={backend}",
                            "cache=prompt:1 reuse_min_tokens:1024",
                        ]
                    )
                if command == "stop":
                    return f"stopped {route}"
                if command == "metrics":
                    return "llama_prompt_seconds_total 1.23\nllama_tokens_total 42"
                if command == "slot-cache-status":
                    return "\n".join(
                        [
                            "realm=work",
                            f"route={route}",
                            "persistent_slot_cache=1",
                            "slot_cache_total_bytes=1400",
                            "slot_cache_file_count=2",
                            "slot_cache_cap_bytes=1000",
                            "slot_cache_needs_gc=1",
                        ]
                    )
                if command == "slot-cache-gc":
                    return "slot_cache_deleted_files=1\nslot_cache_total_bytes=700"
                if command == "slot-cache-clear":
                    return "slot_cache_deleted_files=2\nslot_cache_total_bytes=0"
                raise AssertionError(f"unexpected helper command: {command}")

            try:
                m.run_local_model_helper = fake_run_helper
                report = m.format_model_services("chat")
                assert "status source: motoko-model status ROUTE" in report
                assert "- qwen36-chat: qwen3.6-27b-mtp-ud-q5-k-xl" in report
                assert "logical routes: chat" in report
                assert "state: socket=active proxy=active backend=active" in report
                assert "backend=active is service/process state" in report

                stopped = m.stop_model_service("qwen36-chat")
                assert "model stop requested: qwen36-chat" in stopped
                assert "control source: motoko-model stop qwen36-chat" in stopped
                assert "helper: stopped qwen36-chat" in stopped
                assert ("stop", "qwen36-chat") in calls

                metrics = m.model_service_metrics("qwen36-chat")
                assert "model metrics: qwen36-chat" in metrics
                assert "llama_tokens_total 42" in metrics
                assert ("metrics", "qwen36-chat") in calls

                slot_report = m.format_slot_cache("qwen36-chat")
                assert "service status source: motoko-model slot-cache-status qwen36-chat" in slot_report
                assert "slot_cache_needs_gc=1" in slot_report
                assert ("slot-cache-status", "qwen36-chat") in calls

                gc = m.slot_cache_gc_text("qwen36-chat")
                assert "slot/KV service GC: qwen36-chat" in gc
                assert "slot_cache_deleted_files=1" in gc
                assert ("slot-cache-gc", "qwen36-chat") in calls

                cleared = m.slot_cache_clear_text("qwen36-chat", yes=True)
                assert "service clear: completed" in cleared
                assert "slot_cache_deleted_files=2" in cleared
                assert ("slot-cache-clear", "qwen36-chat") in calls
            finally:
                m.run_local_model_helper = old_run_helper
    finally:
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_summary_reductions_fan_out_across_worker_routes(m):
    old_summarize_text = m.summarize_text
    old_model_route = m.model_route
    old_parallel = os.environ.get("MOTOKO_SUMMARY_PARALLEL")
    old_max_parallel = os.environ.get("MOTOKO_SUMMARY_MAX_PARALLEL")
    lock = threading.Lock()
    active = 0
    max_active = 0
    routes = []

    def fake_model_route(route=m.MODEL_ROUTE_CHAT):
        route = m.normalize_model_route(route)
        return {
            "route": route,
            "endpoint": f"unix:///tmp/{route}.sock",
            "model": route,
            "ctx_size": 4096,
            "request_path": "/v1/chat/completions",
            "manager_kind": "systemd-socket-worker",
            "catalog_route": route,
            "model_path": "",
            "max_parallel": 1,
            "download_url": "",
            "download_hash": "",
            "description": m.MODEL_ROUTE_DESCRIPTIONS.get(route, ""),
        }

    def fake_summarize_text(
        label,
        text,
        instruction,
        *,
        timeout=m.MODEL_TIMEOUT_SECONDS,
        route=m.MODEL_ROUTE_CHAT,
        prompt_version="summary-v1",
        cancel_event=None,
    ):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with lock:
            routes.append(route)
            active -= 1
        return f"{route}:{label}:{len(text)}"

    try:
        os.environ["MOTOKO_SUMMARY_PARALLEL"] = "1"
        os.environ["MOTOKO_SUMMARY_MAX_PARALLEL"] = "2"
        m.model_route = fake_model_route
        m.summarize_text = fake_summarize_text
        result = m.summarize_blocks(
            "topic dossier: test",
            ["a" * 2000, "b" * 2000, "c" * 2000, "d" * 2000],
            "Final summary.",
            route=m.MODEL_ROUTE_TOPIC,
        )
        assert result.startswith(f"{m.MODEL_ROUTE_TOPIC}:")
        assert max_active >= 2
        assert m.MODEL_ROUTE_INDEX_FILE in routes
        assert m.MODEL_ROUTE_INDEX_CHUNK in routes
        assert routes[-1] == m.MODEL_ROUTE_TOPIC
    finally:
        m.summarize_text = old_summarize_text
        m.model_route = old_model_route
        if old_parallel is None:
            os.environ.pop("MOTOKO_SUMMARY_PARALLEL", None)
        else:
            os.environ["MOTOKO_SUMMARY_PARALLEL"] = old_parallel
        if old_max_parallel is None:
            os.environ.pop("MOTOKO_SUMMARY_MAX_PARALLEL", None)
        else:
            os.environ["MOTOKO_SUMMARY_MAX_PARALLEL"] = old_max_parallel


def test_sources_fallback_lists_attached_topic_context(m):
    with isolated_state():
        current_index_fixture(m, {"id": "idx", "root": str(pathlib.Path.cwd()), "files": []}, persist=True)
        topic_path = pathlib.Path.cwd() / "sample-journal.org"
        topic = {
            "id": "topic-test",
            "name": "Yesterday Tasks",
            "query": "unfinished tasks",
            "summary": "Summary",
            "evidence": [
                {
                    "index": "idx",
                    "path": str(topic_path),
                    "chunk": 3,
                }
            ],
        }
        m.atomic_write(m.topic_path(topic["id"]), json.dumps(topic, ensure_ascii=False) + "\n")
        conv = m.new_conversation("Topic attached")
        conv["context_items"] = [m.context_item_from_topic(topic)]
        text = m.format_conversation_sources(conv)
        assert "No recorded sources for the last answer yet" in text
        assert "topic topic-test" in text
        assert str(topic_path) in text


def test_stale_attached_topic_is_skipped_in_chat_context(m):
    with isolated_state():
        conv = m.new_conversation("Stale topic")
        conv["context_items"] = [{"kind": "topic", "id": "missing-topic"}]

        context_text, sources = m.render_context_with_sources(conv["context_items"], "custom symbology")

        assert context_text == ""
        assert sources
        assert sources[0]["kind"] == "context-warning"
        assert sources[0]["context_kind"] == "topic"
        assert "matched 0" in sources[0]["warning"]
        formatted = m.format_sources(sources)
        assert "attached topic unavailable" in formatted
        fallback = m.format_conversation_sources(conv)
        assert "No recorded sources for the last answer yet" in fallback
        assert "attached topic unavailable" in fallback


def test_answer_grounding_audit_sources(m):
    sources = [
        {
            "kind": "chunk",
            "index": "idx",
            "path": "/tmp/sample-journal.org",
            "chunk": 1,
            "lexical_score": 25,
        },
        {
            "kind": "context-plan",
            "total_chars": 1200,
            "budget_chars": 10000,
            "status": "ok",
            "lanes": [],
        },
    ]
    audited = m.sources_with_answer_audit(
        "summarize today according to sample-journal.org",
        "The logbook says the retrieval audit passed.",
        sources,
    )
    audit = audited[-1]
    assert audit["kind"] == "answer-audit"
    assert audit["status"] == "pass"
    assert audit["strong_evidence_sources"] == 1
    assert audit["nominal_strong_evidence_sources"] == 1
    assert audit["weak_nominal_strong_sources"] == 0
    text = m.format_sources(audited)
    assert "answer audit" in text
    assert "paths: /tmp/sample-journal.org" in text

    thin = m.answer_grounding_audit("summarize according to sample-journal.org", "No documents are attached.", [])
    assert thin["status"] == "fail"
    assert "attach or study" in thin["recommended_action"]

    weak = m.answer_grounding_audit(
        "summarize according to sample-journal.org",
        "Weak answer.",
        [{"kind": "chunk", "path": "/tmp/other.org", "chunk": 1, "lexical_score": 0}],
    )
    assert weak["status"] == "fail"
    assert weak["strong_evidence_sources"] == 0
    assert weak["nominal_strong_evidence_sources"] == 1
    assert weak["weak_nominal_strong_sources"] == 1
    assert "weak nominal evidence" in m.format_sources([weak])


def test_core_answer_grounding_audit_is_injectable(m):
    audit = m.answer_grounding_audit_core(
        "according to plan.org",
        "answer",
        [{"kind": "index", "root": "/tmp/docs", "status": "stale", "warnings": ["old"]}],
        schema_version="audit-test",
        created="2026-05-23T00:00:00+00:00",
        grounding_query_words={"according"},
        task_query_words={"task"},
        strong_source_kinds={"chunk"},
        context_source_kinds={"index"},
    )

    assert audit["artifact_schema"] == "audit-test"
    assert audit["status"] == "partial"
    assert audit["context_sources"] == 1
    assert audit["needs_grounding"]
    assert "/tmp/docs: stale" in audit["warnings"]
    assert audit["paths"] == ["/tmp/docs"]


def test_core_context_plan_is_injectable(m):
    lanes = [
        {"lane": "identity", "chars": 10, "sources": 1, "purpose": "realm"},
        {"lane": "attached context", "chars": 45, "sources": 3, "purpose": "evidence"},
    ]

    plan = m.context_plan_from_lanes_core(lanes, budget_chars=40)
    text = m.format_context_plan_core(plan, default_budget_chars=100)

    assert plan["kind"] == "context-plan"
    assert plan["total_chars"] == 55
    assert plan["status"] == "over-budget"
    assert "55/40 chars (over-budget)" in text
    assert "- attached context: 45 chars, 3 source(s), evidence" in text


def test_core_context_sufficiency_note_is_injectable(m):
    note = m.context_sufficiency_note_core(
        [{"kind": "recent-conversation"}],
        has_conversation_summary=False,
        ranked_topics=[{"id": "topic-1", "_score": 50}],
        ranked_dossiers=[{"id": "dossier-1", "_score": 10}],
        best_index={"id": "idx-1"},
        attached_topic_ids=set(),
        attached_dossier_ids={"dossier-1"},
        study_reuse_min_score=20,
    )

    assert "partial; answer from available memory" in note
    assert "existing topic dossier topic-1" in note
    assert "document index idx-1" in note
    assert "dossier-1" not in note


def test_core_retrieval_sufficiency_planner_selects_bounded_extra_pass(m):
    plan = m.plan_retrieval_sufficiency_expansion(
        "according to plan.org, what is the next task?",
        [{"kind": "memory"}],
        [
            {
                "item": {"kind": "index", "id": "idx-1"},
                "score": 1,
                "reason": "current-project document index",
            }
        ],
        grounding_query_words={"according", "file"},
        task_query_words={"task"},
        strong_source_kinds={"chunk"},
        context_source_kinds={"memory", "index"},
        min_score=1,
    )

    assert plan["schema"] == "retrieval-sufficiency-plan-v1"
    assert plan["status"] == "expand"
    assert plan["selected"]["kind"] == "index"
    assert plan["selected"]["id"] == "idx-1"
    assert plan["strong_source_count"] == 0

    weak_chunk = m.plan_retrieval_sufficiency_expansion(
        "according to plan.org",
        [{"kind": "chunk", "path": "/tmp/other.org", "chunk": 1, "lexical_score": 0}],
        [{"item": {"kind": "index", "id": "idx-1"}, "score": 1}],
        grounding_query_words={"according"},
        task_query_words=set(),
        strong_source_kinds={"chunk"},
        context_source_kinds={"index"},
        min_score=1,
    )
    assert weak_chunk["status"] == "expand"
    assert weak_chunk["nominal_strong_source_count"] == 1
    assert weak_chunk["strong_source_count"] == 0

    stale_strong = m.plan_retrieval_sufficiency_expansion(
        "according to plan.org",
        [{"kind": "chunk", "path": "/tmp/plan.org", "chunk": 1, "lexical_score": 5, "status": "stale"}],
        [{"item": {"kind": "index", "id": "idx-fresh"}, "score": 1, "reason": "fresh replacement"}],
        grounding_query_words={"according"},
        task_query_words=set(),
        strong_source_kinds={"chunk"},
        context_source_kinds={"index"},
        min_score=1,
    )
    assert stale_strong["status"] == "expand"
    assert stale_strong["strong_source_count"] == 1
    assert stale_strong["stale_or_unavailable_source_count"] == 1
    assert "stale or unavailable" in stale_strong["reason"]

    wrong_path_strong = m.plan_retrieval_sufficiency_expansion(
        "according to plan.org",
        [{"kind": "chunk", "path": "/tmp/other.org", "chunk": 1, "lexical_score": 5}],
        [{"item": {"kind": "index", "id": "idx-1"}, "score": 1}],
        grounding_query_words={"according"},
        task_query_words=set(),
        strong_source_kinds={"chunk"},
        context_source_kinds={"index"},
        min_score=1,
    )
    assert wrong_path_strong["status"] == "expand"
    assert wrong_path_strong["strong_source_count"] == 1
    assert wrong_path_strong["strong_requested_path_source_count"] == 0
    assert wrong_path_strong["requested_path_mentions"] == ["plan.org"]
    assert "source path" in wrong_path_strong["reason"]

    matching_path_strong = m.plan_retrieval_sufficiency_expansion(
        "according to plan.org",
        [{"kind": "chunk", "path": "/tmp/plan.org", "chunk": 1, "lexical_score": 5}],
        [{"item": {"kind": "index", "id": "idx-1"}, "score": 1}],
        grounding_query_words={"according"},
        task_query_words=set(),
        strong_source_kinds={"chunk"},
        context_source_kinds={"index"},
        min_score=1,
    )
    assert matching_path_strong["status"] == "sufficient"
    assert matching_path_strong["strong_requested_path_source_count"] == 1

    sufficient = m.plan_retrieval_sufficiency_expansion(
        "according to plan.org",
        [{"kind": "chunk", "path": "/tmp/plan.org", "lexical_score": 1}],
        [{"item": {"kind": "index", "id": "idx-1"}, "score": 1}],
        grounding_query_words={"according"},
        task_query_words=set(),
        strong_source_kinds={"chunk"},
        context_source_kinds={"index"},
        min_score=1,
    )
    assert sufficient["status"] == "sufficient"


def test_retrieval_service_builds_sufficiency_expansion(m):
    service = m.RetrievalService(
        load_index=lambda index_id: {"id": index_id},
        retrieve_index_query=lambda index, query: (
            f"index {index['id']} query {query}\nThe next task is calibrating FieldNotes.",
            [{"kind": "chunk", "index": index["id"], "path": "/tmp/plan.org", "chunk": 1, "lexical_score": 5}],
        ),
        render_index_overview=lambda index: ("overview", [{"kind": "index", "id": index["id"]}]),
        load_topic=lambda topic_id: {"id": topic_id},
        retrieve_topic=lambda topic, query: ("topic", [{"kind": "topic", "id": topic["id"]}]),
        load_dossier=lambda dossier_id: {"id": dossier_id},
        retrieve_dossier=lambda dossier, query: ("dossier", [{"kind": "dossier", "id": dossier["id"]}]),
    )

    expansion = service.build_sufficiency_expansion(
        "according to plan.org, what is the next task?",
        [{"kind": "memory"}],
        [
            {
                "item": {"kind": "index", "id": "idx-1"},
                "score": 3,
                "reason": "current-project document index",
            }
        ],
        grounding_query_words={"according"},
        task_query_words={"task"},
        strong_source_kinds={"chunk"},
        context_source_kinds={"memory", "index"},
        min_score=1,
    )

    assert expansion.plan["status"] == "expand"
    assert expansion.selected_item == {"kind": "index", "id": "idx-1"}
    assert "Retrieval sufficiency planner:" in expansion.text
    assert "calibrating FieldNotes" in expansion.text
    assert expansion.sources[0]["kind"] == "retrieval-sufficiency"
    assert expansion.sources[0]["selected_id"] == "idx-1"
    assert expansion.sources[0]["requested_path_mentions"] == ["plan.org"]
    assert expansion.sources[1]["kind"] == "chunk"
    assert expansion.diagnostics["source_count"] == 2


def test_core_retrieval_preview_formatting_is_injectable(m):
    prompt = "Intro\n\nAttached documents and dossiers:\nEvidence block\n\nAvailable private context catalog:\nCatalog"
    attached = m.extract_prompt_section_core(
        prompt,
        "Attached documents and dossiers",
        ["Available private context catalog"],
    )
    report = m.format_retrieval_preview_core(
        "what does plan.org say?",
        audit={
            "status": "pass",
            "strong_evidence_sources": 1,
            "nominal_strong_evidence_sources": 1,
            "context_sources": 0,
            "total_sources": 2,
            "source_kinds": {"chunk": 1, "context-plan": 1},
            "warnings": ["stale source"],
        },
        context_plan={"kind": "context-plan"},
        formatted_context_plan="Context plan: 10/100 chars (ok)",
        formatted_sources="1  chunk  /tmp/plan.org",
        attached_context=attached,
        max_chars=100,
    )

    assert attached == "Evidence block"
    assert "source audit: pass  strong 1  nominal 1  context 0  total 2" in report
    assert "source kinds: chunk=1, context-plan=1" in report
    assert "warning: stale source" in report
    assert "Context plan: 10/100 chars (ok)" in report
    assert "1  chunk  /tmp/plan.org" in report
    assert "Evidence block" in report


def test_prompt_context_runs_bounded_retrieval_sufficiency_pass(m):
    old_cwd = os.getcwd()
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "plan.org").write_text(
            "* TODO [#A] Alpha plan\nThe next task is calibrating the FieldNotes wind cue.\n",
            encoding="utf-8",
        )
        m.add_allowed_dir(str(docs))
        old_quiet_model = m.quiet_model
        try:
            os.chdir(docs)
            m.quiet_model = lambda *args, **kwargs: "Plan corpus summary."
            m.build_document_index(str(docs))
            conv = m.new_conversation("Sufficiency")
            # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
            conv["context_profile"] = "legacy"
            conv["id"] = "sufficiency"
            m.save_conversation(conv)

            prompt, sources = m.build_system_prompt_and_sources(
                conv,
                "according to plan.org, what is the next task?",
            )

            assert "Retrieval sufficiency planner:" in prompt
            assert "calibrating the FieldNotes wind cue" in prompt
            assert any(source.get("kind") == "retrieval-sufficiency" for source in sources)
            assert any(source.get("kind") == "chunk" for source in sources)
            assert not conv.get("context_items")
            report = m.format_sources(sources)
            assert "retrieval sufficiency" in report
            assert "bounded extra retrieval pass" in report
        finally:
            m.quiet_model = old_quiet_model
            os.chdir(old_cwd)


def test_core_retrieval_reports_are_injectable(m):
    eval_text = m.format_retrieval_eval_report_core(
        {
            "status": "fail",
            "passed": 0,
            "total": 1,
            "id": "eval-1",
            "fixtures": [
                {
                    "status": "fail",
                    "id": "fixture-1",
                    "chunk_source_count": 0,
                    "answer_audit_status": "fail",
                    "selected_paths": [],
                    "missing_paths": ["sample-journal.org"],
                }
            ],
        }
    )
    debug_text = m.format_retrieval_debug_report_core(
        {
            "query": "sample-journal.org",
            "id": "debug-1",
            "query_terms": ["logbook"],
            "path_mentions": ["sample-journal.org"],
            "indexes": [
                {
                    "id": "idx",
                    "freshness": "fresh",
                    "files_considered": 1,
                    "chunks_considered": 1,
                    "production_retrieval": "hybrid",
                    "diagnosis": ["recall ok"],
                    "files": [{"total": 10, "path": "/tmp/sample-journal.org", "matched_terms": ["logbook"]}],
                    "chunks": [{"total": 9, "path": "/tmp/sample-journal.org", "chunk": 1, "summary": "Recent notes"}],
                    "vector_store": {"id": "vec", "method": "embedding-v1", "rerank": True, "rerank_fallback": False},
                    "vector_chunks": [{"score": 1.2, "vector_score": 0.9, "path": "/tmp/sample-journal.org", "chunk": 1}],
                }
            ],
        }
    )

    assert "retrieval eval: fail (0/1)" in eval_text
    assert "missing paths sample-journal.org" in eval_text
    assert "retrieval debug: sample-journal.org" in debug_text
    assert "diagnosis: recall ok" in debug_text
    assert "vector store: vec method=embedding-v1 rerank=True fallback=False" in debug_text


def test_named_file_query_boosts_matching_path(m):
    with isolated_state():
        index = {
            "id": "idx",
            "name": "sample_notes",
            "root": "/tmp/sample_notes",
            "files": [
                {
                    "path": "/tmp/sample_notes/organization/plan.org",
                    "summary": "High priority TODO planning notes with many active tasks.",
                    "signals": {"active_task_count": 10, "priorities": {"A": 2}},
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "TODO planning backlog and tomorrow tasks.",
                            "content": "TODO many planning tasks for today and tomorrow.",
                        }
                    ],
                },
                {
                    "path": "/tmp/sample_notes/sample-journal.org",
                    "summary": "Daily logbook entries for yesterday and today.",
                    "signals": {},
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "Yesterday and today logbook notes.",
                            "content": "Yesterday unfinished work and today's notes.",
                        }
                    ],
                },
            ],
        }
        current_index_fixture(m, index)
        rows = m.ranked_index_chunks(index, "summarize yesterday and today according to sample-journal.org")
        assert rows[0][1]["path"].endswith("/sample-journal.org")
        text, sources = m.retrieve_from_index(index, "summarize yesterday and today according to sample-journal.org")
        assert "/tmp/sample_notes/sample-journal.org" in text
        assert any(source.get("path", "").endswith("/sample-journal.org") for source in sources)


def test_retrieval_debug_explains_scores(m):
    with isolated_state():
        index = {
            "id": "debug-index",
            "name": "sample_notes",
            "root": "/tmp/sample_notes",
            "created": "2026-05-21T00:00:00+00:00",
            "corpus_summary": "Daily logbook and planning notes.",
            "files": [
                {
                    "path": "/tmp/sample_notes/notes.org",
                    "summary": "General planning notes with many unrelated TODOs.",
                    "signals": {"active_task_count": 8, "priorities": {"A": 1}},
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "Planning backlog.",
                            "content": "* TODO Backlog item\n",
                            "signals": {"active_task_count": 1},
                        }
                    ],
                },
                {
                    "path": "/tmp/sample_notes/sample-journal.org",
                    "summary": "Daily logbook entries for yesterday and today.",
                    "signals": {},
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "Yesterday and today logbook notes.",
                            "content": "* 2026-05-20\n** TODO Confirm retrieval debug\n",
                            "signals": {},
                        }
                    ],
                },
            ],
        }
        current_index_fixture(m, index)
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        report = m.run_retrieval_debug(
            "summarize yesterday and today according to sample-journal.org",
            index_ids=[index["id"]],
            limit=4,
        )
        rows = report["indexes"][0]["chunks"]
        assert rows[0]["path"].endswith("/sample-journal.org")
        assert rows[0]["path_boost"] >= 2000
        production_sources = report["indexes"][0]["production_sources"]
        assert any(row["kind"] == "chunk" and row["path"].endswith("/sample-journal.org") for row in production_sources)
        assert report["indexes"][0]["production_diagnostics"]["schema"] == "retrieval-service-v1"
        assert report["indexes"][0]["production_diagnostics"]["source_count"] >= len(production_sources)
        text = m.format_retrieval_debug_report(report)
        assert "retrieval debug:" in text
        assert "production selected sources:" in text
        assert "path=2500" in text
        assert "diagnosis:" in text
        assert "prompt-use check" in text


def test_retrieval_debug_uses_service_debug_result_without_side_probes(m):
    with isolated_state():
        index = {
            "id": "service-debug-index",
            "name": "docs",
            "root": "/tmp/docs",
            "created": "2026-05-30T00:00:00+00:00",
            "files": [],
        }
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")

        class FakeResult:
            diagnostics = {
                "debug_index": {
                    "id": "service-debug-index",
                    "name": "docs",
                    "root": "/tmp/docs",
                    "freshness": "fresh",
                    "production_retrieval": "shared result",
                    "warnings": [],
                    "files_considered": 1,
                    "chunks_considered": 1,
                    "files": [{"path": "/tmp/docs/a.org", "total": 9, "lexical": 9}],
                    "chunks": [{"path": "/tmp/docs/a.org", "chunk": 1, "total": 8, "summary": "Alpha"}],
                    "production_sources": [{"kind": "chunk", "path": "/tmp/docs/a.org", "chunk": 1}],
                    "production_diagnostics": {"schema": "retrieval-service-v1", "source_count": 1},
                    "evidence_store": {"id": "evidence-from-service", "freshness": "fresh"},
                    "evidence_rows": [{"path": "/tmp/docs/a.org", "chunk": 1, "total": 7, "kind": "org_day"}],
                    "vector_store": {
                        "id": "vector-from-service",
                        "method": "embedding-v1",
                        "rerank": True,
                        "rerank_fallback": False,
                    },
                    "vector_chunks": [{"path": "/tmp/docs/a.org", "chunk": 1, "score": 6}],
                }
            }

            def source_summary(self, *, limit=8):
                return self.diagnostics["debug_index"]["production_sources"][:limit]

        old_retrieve = m.retrieve_index_result
        old_evidence = m.query_evidence_store
        old_vector = m.query_vector_store_for_retrieval
        try:
            m.retrieve_index_result = lambda _index, _query: FakeResult()
            m.query_evidence_store = lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("retrieval-debug should not run an evidence side probe")
            )
            m.query_vector_store_for_retrieval = lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("retrieval-debug should not run a vector side probe")
            )
            report = m.run_retrieval_debug("alpha", index_ids=[index["id"]], limit=4)
        finally:
            m.retrieve_index_result = old_retrieve
            m.query_evidence_store = old_evidence
            m.query_vector_store_for_retrieval = old_vector

        debug_index = report["indexes"][0]
        assert debug_index["production_retrieval"] == "shared result"
        assert debug_index["evidence_store"]["id"] == "evidence-from-service"
        assert debug_index["vector_store"]["id"] == "vector-from-service"
        assert debug_index["production_sources"][0]["kind"] == "chunk"


def test_retrieval_service_result_includes_debug_index_shape(m):
    old_evidence = os.environ.get("MOTOKO_EVIDENCE_RETRIEVAL")
    old_vector = os.environ.get("MOTOKO_VECTOR_RETRIEVAL")
    try:
        os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = "0"
        os.environ["MOTOKO_VECTOR_RETRIEVAL"] = "0"
        with isolated_state():
            index = {
                "id": "service-shape-index",
                "name": "docs",
                "root": "/tmp/docs",
                "created": "2026-05-30T00:00:00+00:00",
                "files": [
                    {
                        "path": "/tmp/docs/sample-planning.org",
                        "summary": "Alpha planning tasks.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Alpha beta task chunk.",
                                "content": "* TODO Alpha beta work\n",
                                "content_sha256": m.sha256_hex(b"* TODO Alpha beta work\n"),
                            }
                        ],
                    }
                ],
            }

            result = m.retrieve_index_result(index, "alpha beta tasks")
            debug_index = result.diagnostics.get("debug_index")
            assert debug_index["id"] == "service-shape-index"
            assert debug_index["files_considered"] == 1
            assert debug_index["chunks_considered"] == 1
            assert debug_index["production_sources"] == result.source_summary(limit=50)
            assert debug_index["chunks"][0]["path"].endswith("sample-planning.org")
            assert debug_index["production_diagnostics"]["schema"] == "retrieval-service-v1"
    finally:
        if old_evidence is None:
            os.environ.pop("MOTOKO_EVIDENCE_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = old_evidence
        if old_vector is None:
            os.environ.pop("MOTOKO_VECTOR_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_VECTOR_RETRIEVAL"] = old_vector


def test_named_logbook_recent_query_uses_latest_org_sections(m):
    with isolated_state() as tmp:
        docs = tmp / "sample_notes"
        docs.mkdir()
        old_body = "Old setup note.\n" + ("older filler line\n" * 3600)
        recent_body = (
            "* [2026-05-18 Mon 11:14]\n"
            "** do\n"
            "*** TODO Renew vector diagnostics\n"
            "** log\n"
            "Motoko retrieved the right file but not the newest dated section.\n\n"
            "* [2026-05-19 Tue 12:34]\n"
            "** do\n"
            "*** TODO Check logbook synthesis\n"
            "** log\n"
            "Confirmed the last day should be selected from the tail.\n"
        )
        content = f"* [2026-04-09 Thu 12:39]\n** do\n{old_body}\n{recent_body}"
        path = docs / "sample-journal.org"
        path.write_text(content, encoding="utf-8")
        index = {
            "id": "recent-logbook-index",
            "name": "sample_notes",
            "root": str(docs),
            "created": "2026-05-21T10:00:00+00:00",
            "files": [
                {
                    "path": str(path),
                    "source_fingerprint": m.source_fingerprint(path),
                    "summary": "Daily logbook entries.",
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "Chronological logbook chunk.",
                            "content": content,
                            "content_sha256": m.sha256_hex(content.encode("utf-8")),
                            "content_bytes": len(content.encode("utf-8")),
                        }
                    ],
                }
            ],
        }
        current_index_fixture(m, index)
        query = "summarize the last two days present in sample-journal.org"
        selection = m.query_aware_content_selection(query, content, 1200, use_models=True)
        excerpt = selection["excerpt"]
        assert "2026-05-18" in excerpt
        assert "2026-05-19" in excerpt
        assert "2026-04-09" not in excerpt
        assert "** do" in excerpt
        assert "** log" in excerpt
        assert selection["method"] == "date-span"
        labels = {span.get("label") for span in selection["spans"]}
        assert {"2026-05-18", "2026-05-19"} <= labels

        text, sources = m.retrieve_from_index(index, query)
        assert "2026-05-18" in text
        assert "2026-05-19" in text
        assert "2026-04-09" not in text
        assert "newest dates present in the matching file(s): 2026-05-19, 2026-05-18" in text
        index_source = next(source for source in sources if source.get("kind") == "index")
        assert index_source["temporal_selected_dates"] == ["2026-05-19", "2026-05-18"]
        assert index_source["activated_skills"] == ["org-temporal-retrieval"]
        plan_source = next(source for source in sources if source.get("kind") == "retrieval-plan")
        assert plan_source["activated_skills"] == ["org-temporal-retrieval"]
        assert plan_source["handlers"] == ["builtin:org_temporal_latest_entries"]
        assert plan_source["temporal"]["requested_count"] == 2
        chunk_sources = [source for source in sources if source.get("kind") == "chunk"]
        assert chunk_sources and chunk_sources[0]["path"].endswith("sample-journal.org")
        assert chunk_sources[0]["temporal_selected_dates"] == ["2026-05-19", "2026-05-18"]
        assert "selected newest dates present in source: 2026-05-19, 2026-05-18" in m.format_sources(sources)
        assert "retrieval plan" in m.format_sources(sources)
        assert "builtin:org_temporal_latest_entries" in m.format_sources(sources)


def test_org_structural_tag_query_uses_skill_and_inherited_tags(m):
    old_evidence = os.environ.get("MOTOKO_EVIDENCE_RETRIEVAL")
    old_vector = os.environ.get("MOTOKO_VECTOR_RETRIEVAL")
    try:
        os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = "1"
        os.environ["MOTOKO_VECTOR_RETRIEVAL"] = "0"
        with isolated_state() as tmp:
            docs = tmp / "sample_notes"
            docs.mkdir()
            path = docs / "todo.org"
            content = "\n".join(
                [
                    "* Product :fieldnotes:",
                    "** TODO [#A] Build HUD complication",
                    "DEADLINE: <2026-06-01 Mon>",
                    "Use compact HUD labels.",
                    "** DONE Archive OBS note :archive:",
                    "Keep this as historical FieldNotes context.",
                    "* Other :unrelated:",
                    "** TODO Buy keyboard",
                ]
            ) + "\n"
            path.write_text(content, encoding="utf-8")
            index = {
                "id": "org-structural-index",
                "name": "sample_notes",
                "root": str(docs),
                "created": "2026-05-31T00:00:00+00:00",
                "files": [
                    {
                        "path": str(path),
                        "source_fingerprint": m.source_fingerprint(path),
                        "summary": "Org task and project notes.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "FieldNotes product notes and unrelated task.",
                                "content": content,
                                "content_sha256": m.sha256_hex(content.encode("utf-8")),
                                "content_bytes": len(content.encode("utf-8")),
                            }
                        ],
                    }
                ],
            }

            store = m.build_evidence_store_from_index(index, write=False)
            task_rows = [row for row in store["rows"] if row.get("title") == "Build HUD complication"]
            assert task_rows
            assert "fieldnotes" in task_rows[0].get("tags", [])
            assert "fieldnotes" in task_rows[0].get("inherited_tags", [])

            text, sources = m.retrieve_from_index(index, "show me all elements with tag fieldnotes")
            assert "Org structural selection:" in text
            assert "Matched" in text
            assert "Build HUD complication" in text
            assert "Archive OBS note" in text
            assert "Buy keyboard" not in text
            index_source = next(source for source in sources if source.get("kind") == "index")
            assert index_source["activated_skills"] == ["org-structural-query"]
            assert index_source["structural_matches"] >= 2
            assert "tag:fieldnotes" in index_source["structural_filters"]
            plan_source = next(source for source in sources if source.get("kind") == "retrieval-plan")
            assert plan_source["activated_skills"] == ["org-structural-query"]
            assert plan_source["handlers"] == ["builtin:org_structural_query"]
            assert plan_source["structural"]["tags"] == ["fieldnotes"]
            chunks = [source for source in sources if source.get("kind") == "chunk"]
            assert chunks
            assert any("structural" in source.get("retrieval_methods", []) for source in chunks)
            assert "structural: tag:fieldnotes" in m.format_sources(sources)
    finally:
        if old_evidence is None:
            os.environ.pop("MOTOKO_EVIDENCE_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = old_evidence
        if old_vector is None:
            os.environ.pop("MOTOKO_VECTOR_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_VECTOR_RETRIEVAL"] = old_vector


def test_source_code_locator_prioritizes_implementation_chunks(m):
    old_evidence = os.environ.get("MOTOKO_EVIDENCE_RETRIEVAL")
    old_vector = os.environ.get("MOTOKO_VECTOR_RETRIEVAL")
    old_rerank = os.environ.get("MOTOKO_VECTOR_RERANK")
    os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = "0"
    os.environ["MOTOKO_VECTOR_RETRIEVAL"] = "0"
    os.environ["MOTOKO_VECTOR_RERANK"] = "0"
    try:
        root = "/tmp/motoko-code-locator"
        code = '''
SLASH_COMMANDS = [
    ("/about", "show Motoko version and runtime details"),
]

def format_about():
    return "Motoko about page"

def command_about(_args):
    print_report(format_about())
'''
        docs = "The /about page is documented here, but implementation lives elsewhere."
        index = {
            "id": "idx-code",
            "name": "motoko",
            "root": root,
            "created": "2026-05-25T00:00:00+00:00",
            "files": [
                {
                    "path": root + "/docs/motoko.md",
                    "summary": "Documentation for /about.",
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "Docs mention /about.",
                            "content": docs,
                            "content_sha256": m.sha256_hex(docs.encode("utf-8")),
                        }
                    ],
                },
                {
                    "path": root + "/motoko",
                    "summary": "Main executable and command handlers.",
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "Command table and about formatter.",
                            "content": code,
                            "content_sha256": m.sha256_hex(code.encode("utf-8")),
                        }
                    ],
                },
            ],
        }
        current_index_fixture(m, index)
        text, sources = m.retrieve_from_index(index, "which file in the repo takes care of the /about page?")
        assert "Source code locator:" in text
        assert "def format_about" in text
        chunk_sources = [source for source in sources if source.get("kind") == "chunk"]
        assert any(
            source.get("path", "").endswith("/motoko") and "code" in source.get("retrieval_methods", [])
            for source in chunk_sources
        )
        index_source = next(source for source in sources if source.get("kind") == "index")
        assert index_source.get("code_locator_hits", 0) >= 1
    finally:
        if old_evidence is None:
            os.environ.pop("MOTOKO_EVIDENCE_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = old_evidence
        if old_vector is None:
            os.environ.pop("MOTOKO_VECTOR_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_VECTOR_RETRIEVAL"] = old_vector
        if old_rerank is None:
            os.environ.pop("MOTOKO_VECTOR_RERANK", None)
        else:
            os.environ["MOTOKO_VECTOR_RERANK"] = old_rerank


def test_named_logbook_recent_query_keeps_nonconsecutive_latest_dates(m):
    old_evidence = os.environ.get("MOTOKO_EVIDENCE_RETRIEVAL")
    old_vector = os.environ.get("MOTOKO_VECTOR_RETRIEVAL")
    old_max_retrieval_chars = m.MAX_RETRIEVAL_CHARS
    try:
        os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = "0"
        os.environ["MOTOKO_VECTOR_RETRIEVAL"] = "0"
        m.MAX_RETRIEVAL_CHARS = 1200
        with isolated_state() as tmp:
            docs = tmp / "sample_notes"
            docs.mkdir()
            path = docs / "sample-journal.org"
            older = (
                "* [2026-05-18 Mon 11:14]\n"
                "** log\n"
                "May18 older action that should not be selected.\n"
            )
            second_latest = (
                "* [2026-05-19 Tue 12:34]\n"
                "** do\n"
                "*** TODO May19 second-latest action\n"
                "** log\n"
                "The second latest dated entry is not the previous calendar day.\n"
            )
            latest = (
                "* [2026-05-23 Sat 00:52]\n"
                "** do\n"
                "*** TODO May23 latest action\n"
                "** log\n"
                + ("Long May23 note that could crowd out the prior dated entry.\n" * 140)
            )
            content = older + "\n" + second_latest + "\n" + latest
            path.write_text(content, encoding="utf-8")
            index = {
                "id": "nonconsecutive-logbook-index",
                "name": "sample_notes",
                "root": str(docs),
                "created": "2026-05-24T00:00:00+00:00",
                "files": [
                    {
                        "path": str(path),
                        "source_fingerprint": m.source_fingerprint(path),
                        "summary": "Daily logbook entries.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Logbook material with nonconsecutive latest dates.",
                                "content": content,
                                "content_sha256": m.sha256_hex(content.encode("utf-8")),
                                "content_bytes": len(content.encode("utf-8")),
                            }
                        ],
                    }
                ],
            }
            current_index_fixture(m, index)

            text, sources = m.retrieve_from_index(index, "summarize the last two days present in sample-journal.org")
            assert "May23 latest action" in text
            assert "May19 second-latest action" in text
            assert "May18 older action" not in text
            assert "2026-05-22" not in text
            index_source = next(source for source in sources if source.get("kind") == "index")
            assert index_source["temporal_selected_dates"] == ["2026-05-23", "2026-05-19"]
            plan_source = next(source for source in sources if source.get("kind") == "retrieval-plan")
            assert plan_source["activated_skills"] == ["org-temporal-retrieval"]
            chunks = [source for source in sources if source.get("kind") == "chunk"]
            assert chunks
            assert chunks[0]["temporal_selected_dates"] == ["2026-05-23", "2026-05-19"]
            production_sources = m.summarize_retrieval_sources(sources, limit=3)
            assert production_sources[0]["kind"] == "index"
            assert any(row["kind"] == "chunk" and row["path"].endswith("sample-journal.org") for row in production_sources)
    finally:
        m.MAX_RETRIEVAL_CHARS = old_max_retrieval_chars
        if old_evidence is None:
            os.environ.pop("MOTOKO_EVIDENCE_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = old_evidence
        if old_vector is None:
            os.environ.pop("MOTOKO_VECTOR_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_VECTOR_RETRIEVAL"] = old_vector


def test_named_temporal_query_ignores_other_dated_org_files(m):
    old_evidence = os.environ.get("MOTOKO_EVIDENCE_RETRIEVAL")
    old_vector = os.environ.get("MOTOKO_VECTOR_RETRIEVAL")
    try:
        os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = "0"
        os.environ["MOTOKO_VECTOR_RETRIEVAL"] = "0"
        with isolated_state() as tmp:
            docs = tmp / "sample_notes"
            docs.mkdir()
            logbook = docs / "sample-journal.org"
            other_dates = docs / "sample-other-dates.org"
            logbook_content = (
                "* [2026-05-18 Mon 11:14]\n"
                "** log\n"
                "May18 logbook third-latest action.\n\n"
                "* [2026-05-19 Tue 12:34]\n"
                "** log\n"
                "May19 logbook second-latest action.\n\n"
                "* [2026-05-23 Sat 00:52]\n"
                "** log\n"
                "May23 logbook latest action.\n"
            )
            other_dates_content = (
                "* [2026-05-24 Sun 09:00]\n"
                "** log\n"
                "May24 unrelated distractor should not satisfy a sample-journal.org query.\n"
            )
            logbook.write_text(logbook_content, encoding="utf-8")
            other_dates.write_text(other_dates_content, encoding="utf-8")
            index = {
                "id": "named-temporal-index",
                "name": "sample_notes",
                "root": str(docs),
                "created": "2026-05-24T00:00:00+00:00",
                "files": [
                    {
                        "path": str(logbook),
                        "source_fingerprint": m.source_fingerprint(logbook),
                        "summary": "Daily logbook entries.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Logbook material.",
                                "content": logbook_content,
                                "content_sha256": m.sha256_hex(logbook_content.encode("utf-8")),
                                "content_bytes": len(logbook_content.encode("utf-8")),
                            }
                        ],
                    },
                    {
                        "path": str(other_dates),
                        "source_fingerprint": m.source_fingerprint(other_dates),
                        "summary": "Other Org notes with dates.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Sample journal material.",
                                "content": other_dates_content,
                                "content_sha256": m.sha256_hex(other_dates_content.encode("utf-8")),
                                "content_bytes": len(other_dates_content.encode("utf-8")),
                            }
                        ],
                    },
                ],
            }
            current_index_fixture(m, index)

            text, sources = m.retrieve_from_index(index, "summarize the last three days present in sample-journal.org")
            assert "May23 logbook latest action" in text
            assert "May19 logbook second-latest action" in text
            assert "May18 logbook third-latest action" in text
            assert "unrelated distractor" not in text
            index_source = next(source for source in sources if source.get("kind") == "index")
            assert index_source["temporal_selected_dates"] == ["2026-05-23", "2026-05-19", "2026-05-18"]
            chunks = [source for source in sources if source.get("kind") == "chunk"]
            assert chunks and all(source["path"].endswith("sample-journal.org") for source in chunks)
    finally:
        if old_evidence is None:
            os.environ.pop("MOTOKO_EVIDENCE_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = old_evidence
        if old_vector is None:
            os.environ.pop("MOTOKO_VECTOR_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_VECTOR_RETRIEVAL"] = old_vector


def test_live_index_retrieval_uses_service_boundary(m):
    with isolated_state() as tmp:
        docs = tmp / "sample_notes"
        docs.mkdir()
        path = docs / "sample-journal.org"
        content = "* [2026-05-23 Sat 00:36]\n** log\nRetrieval boundary smoke test.\n"
        path.write_text(content, encoding="utf-8")
        index = {
            "id": "service-boundary-index",
            "name": "sample_notes",
            "root": str(docs),
            "created": "2026-05-24T00:00:00+00:00",
            "files": [
                {
                    "path": str(path),
                    "source_fingerprint": m.source_fingerprint(path),
                    "summary": "Daily logbook entries.",
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "Retrieval boundary notes.",
                            "content": content,
                            "content_sha256": m.sha256_hex(content.encode("utf-8")),
                            "content_bytes": len(content.encode("utf-8")),
                        }
                    ],
                }
            ],
        }
        current_index_fixture(m, index)
        text, sources = m.retrieve_from_index(index, "sample-journal.org retrieval boundary")
        index_source = next(source for source in sources if source.get("kind") == "index")
        assert index_source["retrieval_service_schema"] == "retrieval-service-v1"
        assert "Retrieval boundary smoke test" in text


def test_render_context_with_sources_uses_live_retrieval_service(m):
    old_evidence = os.environ.get("MOTOKO_EVIDENCE_RETRIEVAL")
    old_vector = os.environ.get("MOTOKO_VECTOR_RETRIEVAL")
    try:
        os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = "0"
        os.environ["MOTOKO_VECTOR_RETRIEVAL"] = "0"
        with isolated_state() as tmp:
            docs = tmp / "sample_notes"
            docs.mkdir()
            (docs / "notes.org").write_text("* Alpha\nRetrieval service attached context.\n", encoding="utf-8")
            m.add_allowed_dir(str(docs))

            old_quiet_model = m.quiet_model
            try:
                m.quiet_model = lambda *args, **kwargs: "summary"
                index = m.build_document_index(str(docs))
                text, sources = m.render_context_with_sources(
                    [{"kind": "index", "id": index["id"]}],
                    "alpha attached context",
                )
            finally:
                m.quiet_model = old_quiet_model

            assert "Retrieval service attached context" in text
            index_source = next(source for source in sources if source.get("kind") == "index")
            assert index_source["retrieval_service_schema"] == "retrieval-service-v1"
    finally:
        if old_evidence is None:
            os.environ.pop("MOTOKO_EVIDENCE_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = old_evidence
        if old_vector is None:
            os.environ.pop("MOTOKO_VECTOR_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_VECTOR_RETRIEVAL"] = old_vector


def test_temporal_retrieval_finds_latest_org_dates_without_evidence_store(m):
    old_evidence = os.environ.get("MOTOKO_EVIDENCE_RETRIEVAL")
    old_vector = os.environ.get("MOTOKO_VECTOR_RETRIEVAL")
    try:
        os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = "0"
        os.environ["MOTOKO_VECTOR_RETRIEVAL"] = "0"
        with isolated_state() as tmp:
            docs = tmp / "sample_notes"
            docs.mkdir()
            path = docs / "sample-journal.org"
            old_content = (
                "* [2026-04-09 Thu 12:39]\n"
                "** log\n"
                "Older logbook material repeats sample-journal.org latest days many times.\n"
            )
            recent_content = (
                "* [2026-05-18 Mon 11:14]\n"
                "** do\n"
                "*** TODO Keep the first recent day\n"
                "** log\n"
                "First recent log entry.\n\n"
                "* [2026-05-19 Tue 12:34]\n"
                "** do\n"
                "*** TODO Keep the second recent day\n"
                "** log\n"
                "Second recent log entry.\n"
            )
            path.write_text(old_content + "\n" + recent_content, encoding="utf-8")
            index = {
                "id": "temporal-index",
                "name": "sample_notes",
                "root": str(docs),
                "created": "2026-05-24T00:00:00+00:00",
                "files": [
                    {
                        "path": str(path),
                        "source_fingerprint": m.source_fingerprint(path),
                        "summary": "Daily logbook entries.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Older logbook material.",
                                "content": old_content,
                                "content_sha256": m.sha256_hex(old_content.encode("utf-8")),
                                "content_bytes": len(old_content.encode("utf-8")),
                            },
                            {
                                "chunk": 2,
                                "summary": "Recent logbook material.",
                                "content": recent_content,
                                "content_sha256": m.sha256_hex(recent_content.encode("utf-8")),
                                "content_bytes": len(recent_content.encode("utf-8")),
                            },
                        ],
                    }
                ],
            }
            current_index_fixture(m, index)

            text, sources = m.retrieve_from_index(index, "summarize the last two days present in sample-journal.org")
            assert "2026-05-18" in text
            assert "2026-05-19" in text
            assert "2026-04-09" not in text
            chunks = [source for source in sources if source.get("kind") == "chunk"]
            assert chunks
            assert "temporal" in chunks[0].get("retrieval_methods", [])
            assert chunks[0].get("excerpt_selection") == "evidence-store"
    finally:
        if old_evidence is None:
            os.environ.pop("MOTOKO_EVIDENCE_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = old_evidence
        if old_vector is None:
            os.environ.pop("MOTOKO_VECTOR_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_VECTOR_RETRIEVAL"] = old_vector


def test_hierarchical_evidence_store_retrieves_org_day_and_terms(m):
    with isolated_state() as tmp:
        docs = tmp / "sample_notes"
        docs.mkdir()
        path = docs / "sample-journal.org"
        content = (
            "* [2026-05-18 Mon 11:14]\n"
            "** do\n"
            "*** TODO Review repaste plan\n"
            "** log\n"
            "Repasting was discussed as part of the Personal LLM Architecture work.\n\n"
            "* [2026-05-19 Tue 12:34]\n"
            "** do\n"
            "*** TODO Continue Personal LLM Architecture\n"
            "** log\n"
            "The word repaste appeared again with the model-service plan.\n"
        )
        path.write_text(content, encoding="utf-8")
        index = {
            "id": "evidence-index",
            "name": "sample_notes",
            "root": str(docs),
            "created": "2026-05-21T10:00:00+00:00",
            "files": [
                {
                    "path": str(path),
                    "source_fingerprint": m.source_fingerprint(path),
                    "summary": "Daily logbook entries.",
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "Recent logbook notes.",
                            "content": content,
                            "content_sha256": m.sha256_hex(content.encode("utf-8")),
                            "content_bytes": len(content.encode("utf-8")),
                        }
                    ],
                }
            ],
        }
        current_index_fixture(m, index)
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")

        store = m.build_evidence_store_from_index(index, write=False)
        kinds = {row.get("kind") for row in store["rows"]}
        assert "org_day" in kinds
        assert "org_task" in kinds
        report = m.query_evidence_store(store, "repaste Personal LLM Architecture sample-journal.org")
        assert report["rows"]
        assert report["rows"][0]["path"].endswith("sample-journal.org")
        assert "Personal LLM Architecture" in report["rows"][0]["text"]

        text, sources = m.retrieve_from_index(index, "repaste Personal LLM Architecture sample-journal.org")
        assert "Personal LLM Architecture" in text
        assert "repaste" in text.lower()
        chunk_sources = [source for source in sources if source.get("kind") == "chunk"]
        assert chunk_sources
        assert "evidence" in chunk_sources[0].get("retrieval_methods", [])
        assert chunk_sources[0].get("excerpt_selection") == "evidence-store"
        assert chunk_sources[0].get("evidence_id")
        assert "evidence" in m.format_retrieval_debug_report(
            m.run_retrieval_debug(
                "repaste Personal LLM Architecture sample-journal.org",
                index_ids=[index["id"]],
            )
        )


def test_span_selection_uses_embedding_and_rerank_routes(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    old_span_embedding = os.environ.get("MOTOKO_SPAN_EMBEDDING")
    old_span_rerank = os.environ.get("MOTOKO_SPAN_RERANK")
    old_span_model_input = os.environ.get("MOTOKO_SPAN_MODEL_INPUT_CHARS")
    embed_socket = None
    rerank_socket = None
    embed_server = None
    rerank_server = None
    EmbeddingHandler.payloads = []
    EmbeddingHandler.paths = []
    RerankHandler.payloads = []
    RerankHandler.paths = []
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        os.environ["MOTOKO_SPAN_EMBEDDING"] = "1"
        os.environ["MOTOKO_SPAN_RERANK"] = "1"
        os.environ["MOTOKO_SPAN_MODEL_INPUT_CHARS"] = "500"
        with isolated_state() as tmp:
            embed_socket = tmp / "embed.sock"
            embed_server = UnixHTTPServer(str(embed_socket), EmbeddingHandler)
            embed_thread = threading.Thread(target=embed_server.serve_forever, daemon=True)
            embed_thread.start()
            rerank_socket = tmp / "rerank.sock"
            rerank_server = UnixHTTPServer(str(rerank_socket), RerankHandler)
            rerank_thread = threading.Thread(target=rerank_server.serve_forever, daemon=True)
            rerank_thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen3-embedding-0b6": {
                        "kind": "embedding",
                        "endpoint": f"unix://{embed_socket}",
                        "modelId": "qwen3-embedding-0.6b-q8-0",
                        "tasks": ["embedding", "vector_index", "vector_query"],
                        "endpoint_paths": ["/v1/embeddings"],
                        "embedding_dimensions": 4,
                        "maxParallel": 4,
                        "openai_compatible": True,
                    },
                    "qwen3-reranker-0b6": {
                        "kind": "reranker",
                        "endpoint": f"unix://{rerank_socket}",
                        "modelId": "qwen3-reranker-0.6b-q6-k",
                        "tasks": ["reranker", "rerank", "vector_rerank"],
                        "endpoint_paths": ["/v1/rerank"],
                        "maxParallel": 4,
                        "openai_compatible": True,
                    },
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            content = (
                "# General notes\n"
                + ("alpha errands and setup notes without the needed action. " * 80)
                + "\n\n# Action section\n"
                "Priority deadline task: prepare the Motoko retrieval span fix.\n"
            )
            selection = m.query_aware_content_selection(
                "priority deadline task",
                content,
                900,
                use_models=True,
            )
            assert "Priority deadline task" in selection["excerpt"]
            assert selection["method"] == "model-span"
            assert EmbeddingHandler.payloads
            assert RerankHandler.payloads
            assert any(span.get("span_rerank_score") == 0.95 for span in selection["spans"])
            long_text = (
                "* Large heading\n"
                + ("background planning filler without the target words.\n" * 80)
                + "Priority deadline task: preserve the local source passage.\n"
                + ("more filler after the target.\n" * 80)
            )
            long_span = m.make_evidence_span(
                kind="org-heading",
                label="Large heading",
                start=0,
                end=len(long_text),
                text=long_text,
                base_score=1,
            )
            scored, warnings = m.model_score_evidence_spans("priority deadline task", [long_span])
            assert not warnings
            selected = m.select_non_overlapping_spans(scored, max_chars=600)
            assert selected
            assert "Priority deadline task" in selected[0]["text"]
            assert selected[0].get("selected_sub_start") is not None
            for payload in EmbeddingHandler.payloads:
                inputs = payload.get("input", [])
                if isinstance(inputs, str):
                    inputs = [inputs]
                assert inputs
                assert max(len(str(item)) for item in inputs) <= 500
            for payload in RerankHandler.payloads:
                assert len(str(payload.get("query", ""))) <= 500
                assert max(len(str(item)) for item in payload.get("documents", [])) <= 500
    finally:
        if embed_server is not None:
            embed_server.shutdown()
            embed_server.server_close()
        if rerank_server is not None:
            rerank_server.shutdown()
            rerank_server.server_close()
        for socket_path in (embed_socket, rerank_socket):
            if socket_path is not None:
                with contextlib.suppress(OSError):
                    pathlib.Path(socket_path).unlink()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model
        if old_span_embedding is None:
            os.environ.pop("MOTOKO_SPAN_EMBEDDING", None)
        else:
            os.environ["MOTOKO_SPAN_EMBEDDING"] = old_span_embedding
        if old_span_rerank is None:
            os.environ.pop("MOTOKO_SPAN_RERANK", None)
        else:
            os.environ["MOTOKO_SPAN_RERANK"] = old_span_rerank
        if old_span_model_input is None:
            os.environ.pop("MOTOKO_SPAN_MODEL_INPUT_CHARS", None)
        else:
            os.environ["MOTOKO_SPAN_MODEL_INPUT_CHARS"] = old_span_model_input


def test_study_focus_recent_is_parsed_and_bounded(m):
    query, focus = m.parse_study_directive("summarize yesterday and today according to sample-journal.org --focus recent")
    assert query == "summarize yesterday and today according to sample-journal.org"
    assert focus == "recent"
    assert "--focus" not in m.study_retrieval_query(query, focus)
    assert "yesterday" in m.study_retrieval_query(query, focus)

    with isolated_state():
        conv = m.new_conversation("Study focus")
        index = {
            "id": "20260525-030000-cccccc",
            "name": "study-focus",
            "root": m.current_project_root_record()["root"],
            "created": "2026-05-25T03:00:00+00:00",
            "corpus_summary": "study focus",
            "files": [],
        }
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False) + "\n")
        conv["context_items"] = [m.context_item_from_index(index)]
        calls = []
        old_build_topic = m.build_topic_dossier
        try:
            def fake_build_topic(index_ids, topic_query, **kwargs):
                calls.append((index_ids, topic_query, kwargs))
                return {
                    "id": "topic1",
                    "name": "topic",
                    "query": topic_query,
                    "summary": "summary",
                    "evidence": [],
                }

            m.build_topic_dossier = fake_build_topic
            result = m.study_query(conv, query, focus=focus)
        finally:
            m.build_topic_dossier = old_build_topic
        assert result == "built topic dossier from attached index(es): topic1"
        assert calls[0][1] == query
        assert calls[0][2]["focus"] == "recent"
        assert calls[0][2]["max_chunks"] == 8
        assert "--focus" not in calls[0][2]["retrieval_query"]


def test_index_plan(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "a.txt").write_text("alpha\n", encoding="utf-8")
        (docs / "b.bin").write_bytes(b"\x00\x01")
        m.add_allowed_dir(str(docs))
        plan = m.plan_document_index(str(docs))
        assert plan["files"] == 1
        assert plan["bytes"] == 6
        assert plan["estimated_chunks"] == 1
        assert plan["estimated_model_calls"] == 3


def test_motokoignore_filters_index_candidates_and_plan(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "keep.org").write_text("* TODO Keep\n", encoding="utf-8")
        (docs / "secret.org").write_text("* Archive\n", encoding="utf-8")
        (docs / "legacy.bak").write_text("old text\n", encoding="utf-8")
        archive = docs / "archive"
        archive.mkdir()
        (archive / "old.org").write_text("* Old\n", encoding="utf-8")
        (docs / ".motokoignore").write_text(
            "# Motoko corpus exclusions\narchive/\n*.bak\n/secret.org\n",
            encoding="utf-8",
        )
        m.add_allowed_dir(str(docs))

        candidates = m.iter_index_candidates(docs, m.AUTO_INDEX_GLOB)
        assert [path.name for path in candidates] == ["keep.org"]

        plan = m.plan_document_index(str(docs))
        assert plan["files"] == 1
        assert plan["ignored_count"] == 3
        assert plan["ignored_file_count"] == 2
        assert plan["ignored_dir_count"] == 1
        assert len(plan["selection_policy"]["motokoignore"]["rules"]) == 3
        ignored = {item["relative_path"] for item in plan["ignored_examples"]}
        assert {"archive", "legacy.bak", "secret.org"} <= ignored


def test_motokoignore_marks_existing_index_stale(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        current = docs / "current.org"
        legacy = docs / "legacy.org"
        current.write_text("* Current\n", encoding="utf-8")
        legacy.write_text("* Legacy\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        index = {
            "id": "ignore-stale-index",
            "name": "docs",
            "root": str(docs.resolve()),
            "glob": m.AUTO_INDEX_GLOB,
            "selection_policy": m.document_selection_policy(docs, m.AUTO_INDEX_GLOB),
            "created": m.now(),
            "corpus_summary": "test corpus",
            "files": [
                {
                    "path": str(current.resolve()),
                    "source_fingerprint": m.source_fingerprint(current),
                    "chunks": [],
                },
                {
                    "path": str(legacy.resolve()),
                    "source_fingerprint": m.source_fingerprint(legacy),
                    "chunks": [],
                },
            ],
        }
        status, warnings = m.index_staleness(index)
        assert status == "fresh"
        assert warnings == []

        (docs / ".motokoignore").write_text("legacy.org\n", encoding="utf-8")
        status, warnings = m.index_staleness(index)
        assert status == "stale"
        assert any("source selection policy changed" in warning for warning in warnings)


def test_context_catalog_metadata_omits_artifact_audit(m):
    old_latest = m.latest_indexes_by_family
    old_staleness = m.index_staleness
    old_metadata_staleness = m.index_metadata_staleness
    try:
        with isolated_state():
            index = {
                "id": "catalog-staleness-index",
                "name": "docs",
                "root": "/tmp/docs",
                "created": m.now(),
                "corpus_summary": "test corpus",
                "files": [],
            }
            current_index_fixture(m, index)
            full_calls = []
            metadata_calls = []

            def fake_staleness(candidate):
                full_calls.append(candidate)
                return "metadata-changed", ["artifact freshness check"]

            def fake_metadata_staleness(candidate):
                metadata_calls.append(candidate)
                return "metadata-changed", ["metadata freshness check"]

            m.latest_indexes_by_family = lambda: [index]
            m.index_staleness = fake_staleness
            m.index_metadata_staleness = fake_metadata_staleness

            catalog = m.build_context_catalog()

            assert full_calls == []
            assert metadata_calls == [index]
            assert catalog["indexes"][0]["status"] == "metadata-changed"
            assert catalog["indexes"][0]["warnings"] == ["metadata freshness check"]

            deep_catalog = m.build_context_catalog(deep_artifacts=True)
            assert full_calls == [index]
            assert deep_catalog["indexes"][0]["warnings"] == ["artifact freshness check"]
    finally:
        m.latest_indexes_by_family = old_latest
        m.index_staleness = old_staleness
        m.index_metadata_staleness = old_metadata_staleness


def test_context_catalog_staleness_defers_content_hashes(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        note = docs / "note.org"
        note.write_text("* Same content\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        index = {
            "id": "catalog-metadata-index",
            "name": "docs",
            "root": str(docs.resolve()),
            "glob": m.AUTO_INDEX_GLOB,
            "selection_policy": m.document_selection_policy(docs, m.AUTO_INDEX_GLOB),
            "created": m.now(),
            "files": [
                {
                    "path": str(note.resolve()),
                    "source_fingerprint": m.source_fingerprint(note),
                    "chunks": [],
                }
            ],
        }
        original_mtime = note.stat().st_mtime_ns
        os.utime(note, ns=(original_mtime + 1_000_000_000, original_mtime + 1_000_000_000))

        status, warnings = m.index_metadata_staleness(index)
        assert status == "metadata-changed"
        assert any("mtime changed" in warning for warning in warnings)
        assert not any("content hash" in warning for warning in warnings)

        status, warnings = m.index_staleness(index)
        assert status == "metadata-changed"
        assert any("content hash still matches" in warning for warning in warnings)


def test_artifact_dependency_counts_use_catalog_sidecars(m):
    with isolated_state():
        index_id = "source-index"
        store_path = m.vector_store_path("vector-sidecar")
        m.atomic_write(
            store_path,
            json.dumps({"id": "vector-sidecar", "source_index": {"id": "wrong-index"}}) + "\n",
        )
        m.atomic_write(
            store_path.with_suffix(".catalog"),
            json.dumps(
                {
                    "catalog_schema": m.ARTIFACT_CATALOG_RECORD_SCHEMA_VERSION,
                    "artifact_kind": "vector_store",
                    "id": "vector-sidecar",
                    "source_index": {"id": index_id},
                }
            )
            + "\n",
        )
        legacy_store_path = m.vector_store_path("legacy-without-sidecar")
        m.atomic_write(
            legacy_store_path,
            json.dumps(
                {
                    "id": "legacy-without-sidecar",
                    "source_index": {"id": index_id},
                    "padding": "x" * (m.ARTIFACT_CATALOG_FULL_STORE_FALLBACK_BYTES + 1),
                }
            )
            + "\n",
        )

        old_safe_load_json = m.safe_load_json
        try:
            def guarded_load(path):
                if pathlib.Path(path) in {store_path, legacy_store_path}:
                    raise AssertionError("large vector stores should not be loaded during dependency scans")
                return old_safe_load_json(path)

            m.safe_load_json = guarded_load
            counts = m.artifact_dependency_counts_for_index(index_id)
        finally:
            m.safe_load_json = old_safe_load_json

        assert counts["vector_store"] == 1


def test_tui_input_preempts_automatic_study(m):
    with isolated_state():
        ui = m.MotokoTui(m.new_conversation("Input preemption"))
        read_fd, write_fd = os.pipe()
        try:
            ui.stdin_fd = read_fd
            step_cancel_event = threading.Event()
            ui.study_step_cancel_event = step_cancel_event
            os.write(write_fd, b"x")

            assert ui.handle_ready_input() is True
            assert step_cancel_event.is_set()
            assert ui.input_buffer == "x"
        finally:
            os.close(read_fd)
            os.close(write_fd)


def test_motokoignore_rejects_unsupported_negation(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "keep.org").write_text("* Keep\n", encoding="utf-8")
        (docs / ".motokoignore").write_text("!keep.org\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        try:
            m.plan_document_index(str(docs))
        except SystemExit as exc:
            assert "negation patterns are not supported" in str(exc)
        else:
            raise AssertionError("unsupported negation should fail closed")


def test_nix_managed_allowdirs_message(m):
    with isolated_state() as tmp:
        config = tmp / "config"
        config.mkdir()
        allowdirs = config / "allowdirs"
        allowdirs.symlink_to("/nix/store/motoko-test-allowdirs")

        message = m.nix_managed_config_message(allowdirs, "document allowlist")
        assert message is not None
        assert "Nix-managed" in message
        assert "NixOS/Home Manager" in message
        assert str(allowdirs) in message


def test_cwd_learning_plan_and_existing_index(m):
    old_cwd = os.getcwd()
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "plan.org").write_text("* TODO Plan tomorrow\n", encoding="utf-8")
        (docs / "notes.md").write_text("# Notes\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        os.chdir(docs)
        try:
            plan = m.cwd_learning_plan()
            assert plan is not None
            assert plan["root"] == docs.resolve()
            assert plan["files"] == 2
            assert "readable text files" in m.cwd_learning_offer_text(plan)
            assert "HRAG model call" in m.cwd_learning_offer_text(plan)

            index = {
                "id": "corpus-index",
                "name": "docs",
                "root": str(docs.resolve()),
                "glob": m.AUTO_INDEX_GLOB,
                "created": m.now(),
                "corpus_summary": "test corpus",
                "files": [
                    {
                        "path": str((docs / "plan.org").resolve()),
                        "source_fingerprint": m.source_fingerprint(docs / "plan.org"),
                        "chunks": [],
                    },
                    {
                        "path": str((docs / "notes.md").resolve()),
                        "source_fingerprint": m.source_fingerprint(docs / "notes.md"),
                        "chunks": [],
                    },
                ],
            }
            write_conversation(m, m.new_conversation("placeholder"))
            m.atomic_write(
                m.index_path(index["id"]),
                json.dumps(index, ensure_ascii=False, indent=2) + "\n",
            )
            refreshed = m.cwd_learning_plan()
            conv = m.new_conversation("Cwd attach")
            attached = m.attach_best_cwd_index(conv, refreshed)
            assert attached["id"] == "corpus-index"
            assert conv["context_items"][0]["id"] == "corpus-index"
            ui = object.__new__(m.MotokoTui)
            ui.conv = m.new_conversation("Quiet Cwd Attach")
            ui.messages = []
            ui.scroll = 0
            ui.dirty = False
            ui.cwd_index_offer = None
            ui.maybe_offer_cwd_learning()
            assert ui.conv["context_items"][0]["id"] == "corpus-index"
            assert not any("attached corpus index" in row.get("content", "") for row in ui.messages)
        finally:
            os.chdir(old_cwd)


def test_unfinished_work_notice_can_scope_to_current_directory(m):
    with isolated_state() as tmp:
        motoko_repo = tmp / "motoko"
        sample_notes_repo = tmp / "sample_notes"
        motoko_repo.mkdir()
        sample_notes_repo.mkdir()
        partial = {
            "id": "sample_notes-partial",
            "name": "sample_notes",
            "root": str(sample_notes_repo.resolve()),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-06-30T00:00:00+00:00",
            "files": [{"path": str(sample_notes_repo / "sample-journal.org")}],
            "completed_files": 1,
            "total_files": 2,
        }
        m.write_partial_index(partial, status="failed")

        global_notice = m.unfinished_work_notice()
        scoped_motoko_notice = m.unfinished_work_notice(root=motoko_repo)
        scoped_sample_notes_notice = m.unfinished_work_notice(root=sample_notes_repo)

        assert "sample_notes-partial" in global_notice
        assert scoped_motoko_notice == ""
        assert "sample_notes-partial" in scoped_sample_notes_notice
        assert str(sample_notes_repo.resolve()) in scoped_sample_notes_notice


def test_tui_startup_hides_unfinished_work_from_other_project_roots(m):
    old_cwd = os.getcwd()
    old_cwd_learn = os.environ.get("MOTOKO_CWD_LEARN")
    try:
        os.environ["MOTOKO_CWD_LEARN"] = "0"
        with isolated_state() as tmp:
            motoko_repo = tmp / "motoko"
            sample_notes_repo = tmp / "sample_notes"
            motoko_repo.mkdir()
            sample_notes_repo.mkdir()
            m.write_partial_index(
                {
                    "id": "sample_notes-partial",
                    "name": "sample_notes",
                    "root": str(sample_notes_repo.resolve()),
                    "glob": m.AUTO_INDEX_GLOB,
                    "created": "2026-06-30T00:00:00+00:00",
                    "files": [{"path": str(sample_notes_repo / "sample-journal.org")}],
                    "completed_files": 1,
                    "total_files": 2,
                },
                status="failed",
            )
            os.chdir(motoko_repo)

            ui = m.MotokoTui(m.new_conversation("Project scoped startup"))
            startup_text = "\n".join(row.get("content", "") for row in ui.messages)

            assert "Unfinished Motoko work" not in startup_text
            assert "sample_notes-partial" not in startup_text
            assert str(sample_notes_repo.resolve()) not in startup_text
    finally:
        os.chdir(old_cwd)
        if old_cwd_learn is None:
            os.environ.pop("MOTOKO_CWD_LEARN", None)
        else:
            os.environ["MOTOKO_CWD_LEARN"] = old_cwd_learn


def test_tui_constructor_defers_cwd_index_planning(m):
    old_cwd = os.getcwd()
    old_plan_document_index = m.plan_document_index
    try:
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            (docs / "notes.org").write_text("* TODO Deferred startup scan\n", encoding="utf-8")
            m.add_allowed_dir(str(docs))
            os.chdir(docs)

            def fail_if_called(*_args, **_kwargs):
                raise AssertionError("TUI constructor must not scan cwd before first render")

            m.plan_document_index = fail_if_called
            ui = m.MotokoTui(m.new_conversation("Deferred Cwd Startup"))
            startup_text = "\n".join(row.get("content", "") for row in ui.messages)
            assert "Learn this directory tree now?" not in startup_text
            assert ui.cwd_index_offer is None
    finally:
        m.plan_document_index = old_plan_document_index
        os.chdir(old_cwd)


def test_permissions_config(m):
    old_permissions = os.environ.get("MOTOKO_PERMISSIONS")
    try:
        os.environ.pop("MOTOKO_PERMISSIONS", None)
        with isolated_state():
            assert m.permission_mode() == "repo-read"
            m.set_permission_mode("chat-only")
            assert m.permission_mode() == "chat-only"
            try:
                m.require_permission("file-read")
            except SystemExit as exc:
                assert "does not allow file-read" in str(exc)
            else:
                raise AssertionError("chat-only should block file reads")
            m.set_permission_mode("repo-review")
            assert "repo-read" in m.PERMISSION_MODE_CAPABILITIES[m.permission_mode()]
            assert "repo-review" in m.format_permissions()
    finally:
        if old_permissions is None:
            os.environ.pop("MOTOKO_PERMISSIONS", None)
        else:
            os.environ["MOTOKO_PERMISSIONS"] = old_permissions


def test_identity_config(m):
    with isolated_state():
        assert m.identity_name() == "Motoko"
        assert m.identity_realm() == "personal"
        config = m.load_config()
        config["identity"] = {
            "name": "Motoko",
            "realm": "admin",
            "description": "Admin review assistant.",
        }
        m.save_config(config)
        assert m.identity_realm() == "admin"
        assert "Admin review assistant" in m.format_identity()
        conv = m.new_conversation("Identity")
        prompt, sources = m.build_system_prompt_and_sources(conv, "")
        assert "running in the admin realm" in prompt
        assert any(source.get("kind") == "identity" for source in sources)


def test_context_package_builds_sources_and_plan(m):
    lanes = m.build_prompt_context_lanes(
        identity={"name": "Motoko", "realm": "work", "description": "assistant"},
        identity_text="Motoko realm",
        personality_text="Careful.",
        personality_file="/tmp/personality.md",
        personality_exists=False,
        profile_text="Profile.",
        profile_sources=[{"kind": "profile"}],
        memory_text="Memory.",
        memory_sources=[{"kind": "memory"}],
        skill_text="Skill.",
        skill_sources=[{"kind": "skill"}],
        codebase_text="Code.",
        codebase_sources=[{"kind": "code-query"}],
        recent_text="Recent.",
        recent_sources=[{"kind": "recent-conversation"}],
        scope_text="Scope.",
        scope_sources=[{"kind": "project-scope"}],
        summary_text="Summary.",
        conversation_id="conv-1",
        conversation_summary_present=True,
        context_text="source excerpt",
        context_sources=[{"kind": "chunk"}],
        sufficiency_text="Extra.",
        sufficiency_sources=[{"kind": "retrieval-sufficiency"}],
        catalog_text="Catalog.",
        catalog={"updated": "now"},
        project_roots={"/tmp/project"},
    )
    assert [lane.lane for lane in lanes[:3]] == ["identity", "personality", "profile"]
    assert [lane.lane for lane in lanes[-3:]] == ["attached context", "retrieval sufficiency", "catalog"]
    assert lanes[8].sources == [{"kind": "conversation-summary", "conversation_id": "conv-1"}]
    assert lanes[-1].sources[0]["project_roots"] == ["/tmp/project"]

    package = m.build_context_package(
        lanes,
        budget_chars=100,
    )

    assert [source["kind"] for source in package.sources[:-1]] == [
        "identity",
        "personality",
        "profile",
        "memory",
        "skill",
        "code-query",
        "recent-conversation",
        "project-scope",
        "conversation-summary",
        "chunk",
        "retrieval-sufficiency",
        "context-catalog",
    ]
    assert package.sources[-1]["kind"] == "context-plan"
    assert package.context_plan["context_package_schema"] == "context-package-v1"
    assert package.context_plan["lanes"][9]["lane"] == "attached context"
    assert package.context_plan["lanes"][9]["sources"] == 1
    assert package.text_for("identity") == "Motoko realm"
    preview = m.build_retrieval_preview_result(
        "source query",
        package,
        audit={"status": "grounded"},
    )
    assert preview.query == "source query"
    assert preview.attached_context == "source excerpt"
    assert preview.context_plan["context_package_schema"] == "context-package-v1"
    assert preview.diagnostics["kind"] == "retrieval-preview"
    assert preview.diagnostics["source_count"] == len(package.sources)


def test_system_prompt_uses_context_package_for_plan(m):
    with isolated_state():
        conv = m.new_conversation("Context package")
        prompt, sources = m.build_system_prompt_and_sources(conv, "planning")
        package, values = m.build_prompt_context_package(conv, "planning")
        plan = next(source for source in sources if source.get("kind") == "context-plan")

        assert "Context selection plan:" in prompt
        assert plan["context_package_schema"] == "context-package-v1"
        lane_names = [row.get("lane") for row in plan.get("lanes", [])]
        assert lane_names[:2] == ["identity", "personality"]
        assert "attached context" in lane_names
        assert package.text_for("attached context") == values["context_text"]


def test_prompt_context_filters_attached_artifacts_to_current_project(m):
    old_cwd = os.getcwd()
    old_evidence = os.environ.get("MOTOKO_EVIDENCE_RETRIEVAL")
    old_vector = os.environ.get("MOTOKO_VECTOR_RETRIEVAL")
    try:
        os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = "0"
        os.environ["MOTOKO_VECTOR_RETRIEVAL"] = "0"
        with isolated_state() as tmp:
            current = tmp / "current"
            other = tmp / "other"
            current.mkdir()
            other.mkdir()
            current_file = current / "notes.md"
            other_file = other / "notes.md"
            current_text = "Alpha current project implementation note."
            other_text = "Alpha other project private note."
            current_file.write_text(current_text, encoding="utf-8")
            other_file.write_text(other_text, encoding="utf-8")
            os.chdir(current)

            current_index = {
                "id": "20260525-010000-aaaaaa",
                "name": "current",
                "root": str(current.resolve()),
                "created": "2026-05-25T01:00:00+00:00",
                "corpus_summary": "current project summary",
                "files": [
                    {
                        "path": str(current_file.resolve()),
                        "source_fingerprint": m.source_fingerprint(current_file),
                        "summary": "current note",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "current chunk",
                                "content": current_text,
                                "content_sha256": m.sha256_hex(current_text.encode("utf-8")),
                            }
                        ],
                    }
                ],
            }
            current_index_fixture(m, current_index)
            other_index = {
                "id": "20260525-020000-bbbbbb",
                "name": "other",
                "root": str(other.resolve()),
                "created": "2026-05-25T02:00:00+00:00",
                "corpus_summary": "other project summary",
                "files": [
                    {
                        "path": str(other_file.resolve()),
                        "source_fingerprint": m.source_fingerprint(other_file),
                        "summary": "other note",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "other chunk",
                                "content": other_text,
                                "content_sha256": m.sha256_hex(other_text.encode("utf-8")),
                            }
                        ],
                    }
                ],
            }
            current_index_fixture(m, other_index)
            m.atomic_write(m.index_path(current_index["id"]), json.dumps(current_index, ensure_ascii=False, indent=2) + "\n")
            m.atomic_write(m.index_path(other_index["id"]), json.dumps(other_index, ensure_ascii=False, indent=2) + "\n")
            conv = m.new_conversation("Scoped context")
            # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
            conv["context_profile"] = "legacy"
            conv["context_items"] = [
                m.context_item_from_index(current_index),
                m.context_item_from_index(other_index),
            ]
            package, values = m.build_prompt_context_package(conv, "alpha implementation")

            assert current_text in values["context_text"]
            assert other_text not in values["context_text"]
            assert any(source.get("root") == str(current.resolve()) for source in package.sources if source.get("kind") == "index")
            assert not any(source.get("root") == str(other.resolve()) for source in package.sources if source.get("kind") == "index")

            starved = m.new_conversation("Scoped fallback")
            # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
            starved["context_profile"] = "legacy"
            starved["context_items"] = [m.context_item_from_index(other_index)]
            fallback_package, fallback_values = m.build_prompt_context_package(starved, "alpha implementation")
            scope_source = next(source for source in fallback_package.sources if source.get("kind") == "project-scope")
            assert current_text in fallback_values["context_text"]
            assert other_text not in fallback_values["context_text"]
            assert scope_source["filtered_context_items"] == 1
            assert scope_source["fallback_index_id"] == current_index["id"]
            assert "retried with current-project index" in fallback_values["scope_text"]

            missing = m.new_conversation("Missing attached index")
            # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
            missing["context_profile"] = "legacy"
            missing["context_items"] = [{"kind": "index", "id": "20260525-030000-cccccc"}]
            missing_package, missing_values = m.build_prompt_context_package(missing, "alpha implementation")
            missing_scope_source = next(
                source for source in missing_package.sources if source.get("kind") == "project-scope"
            )
            assert current_text in missing_values["context_text"]
            assert missing_scope_source["filtered_context_items"] == 1
            assert missing_scope_source["fallback_index_id"] == current_index["id"]
    finally:
        os.chdir(old_cwd)
        if old_evidence is None:
            os.environ.pop("MOTOKO_EVIDENCE_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = old_evidence
        if old_vector is None:
            os.environ.pop("MOTOKO_VECTOR_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_VECTOR_RETRIEVAL"] = old_vector


def test_project_scope_filters_topic_reuse_before_attachment(m):
    old_cwd = os.getcwd()
    try:
        with isolated_state() as tmp:
            current = tmp / "current"
            other = tmp / "other"
            current.mkdir()
            other.mkdir()
            current_file = current / "notes.md"
            other_file = other / "notes.md"
            current_file.write_text("Alpha implementation current project.", encoding="utf-8")
            other_file.write_text("Alpha implementation other project.", encoding="utf-8")
            current_index_fixture(m, {"id": "current-topic-index", "root": str(current.resolve()), "files": []}, persist=True)
            current_index_fixture(m, {"id": "other-topic-index", "root": str(other.resolve()), "files": []}, persist=True)
            os.chdir(current)
            current_topic = {
                "id": "topic-current",
                "name": "Alpha current implementation",
                "query": "alpha implementation",
                "summary": "Alpha implementation current project",
                "source_indexes": [{"id": "current-topic-index", "root": str(current.resolve())}],
                "evidence": [{"path": str(current_file.resolve()), "chunk": 1}],
            }
            other_topic = {
                "id": "topic-other",
                "name": "Alpha other implementation",
                "query": "alpha implementation",
                "summary": "Alpha implementation other project alpha implementation",
                "source_indexes": [{"id": "other-topic-index", "root": str(other.resolve())}],
                "evidence": [{"path": str(other_file.resolve()), "chunk": 1}],
            }
            m.atomic_write(m.topic_path(other_topic["id"]), json.dumps(other_topic, ensure_ascii=False, indent=2) + "\n")
            m.atomic_write(m.topic_path(current_topic["id"]), json.dumps(current_topic, ensure_ascii=False, indent=2) + "\n")
            conv = m.new_conversation("Topic reuse")
            # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
            conv["context_profile"] = "legacy"
            scope = m.project_scope_for_request(conv, "alpha implementation")
            topic = m.maybe_attach_relevant_existing_topic(conv, "alpha implementation", project_scope=scope)

            assert topic is not None
            assert topic["id"] == current_topic["id"]
            assert conv["context_items"] == [m.context_item_from_topic(current_topic)]
            assert [row["id"] for row in m.ranked_topics_for_query("alpha implementation", project_scope=scope)] == [
                current_topic["id"]
            ]
    finally:
        os.chdir(old_cwd)


def test_assistant_color_config(m):
    with isolated_state():
        assert m.assistant_color() == "purple"
        config = m.load_config()
        config["ui"] = {"assistant_color": "pink"}
        m.save_config(config)
        assert m.assistant_color() == "pink"
        assert "assistant color: pink" in m.format_identity()
        assert "assistant color: pink" in m.format_status()

        config = m.load_config()
        config["ui"] = {"assistant_color": "\033[31mred"}
        m.save_config(config)
        assert m.assistant_color() == "purple"
        assert "assistant_color" in m.load_config()["ui"]

        config = m.load_config()
        config["ui"] = {"assistant_color": "pink"}
        m.save_config(config)
        os.environ["MOTOKO_ALIAS_COLOR"] = "cyan"
        assert m.assistant_color() == "cyan"
        assert "assistant color: cyan" in m.format_identity()

        os.environ["MOTOKO_ALIAS_COLOR"] = "not-a-color"
        assert m.assistant_color() == "purple"


def test_report_highlighting_is_render_only(m):
    class FakeTty:
        def isatty(self):
            return True

    with isolated_state():
        old_stdout = m.sys.stdout
        old_real_stdout = m.sys.__stdout__
        old_term = os.environ.get("TERM")
        old_no_color = os.environ.get("NO_COLOR")
        try:
            os.environ["TERM"] = "xterm-256color"
            os.environ.pop("NO_COLOR", None)
            m.sys.stdout = m.io.StringIO()
            m.sys.__stdout__ = FakeTty()
            plain = "identity: Motoko\n  warning: stale index\n     why: attached index\n    1. total=10 path=notes.org"
            highlighted = m.highlight_report_text(plain)
            assert "\033[" in highlighted
            assert m.strip_ansi(highlighted) == plain
            assert "\033[" not in m.format_status()

            ui = object.__new__(m.MotokoTui)
            ui.messages = [{"role": "system", "content": "identity: Motoko"}]
            ui.answer_entry = None
            ui.generating = False
            rows = ui.body_display(80)
            assert "\033[" in rows[0]
            assert m.strip_ansi(rows[0]).startswith("› identity: Motoko")
        finally:
            m.sys.stdout = old_stdout
            m.sys.__stdout__ = old_real_stdout
            if old_term is None:
                os.environ.pop("TERM", None)
            else:
                os.environ["TERM"] = old_term
            if old_no_color is None:
                os.environ.pop("NO_COLOR", None)
            else:
                os.environ["NO_COLOR"] = old_no_color


def test_tui_role_markers_working_and_worked_line(m):
    with isolated_state():
        ui = object.__new__(m.MotokoTui)
        active = {"role": "assistant", "content": ""}
        ui.messages = [
            {"role": "system", "content": "identity: Motoko"},
            {"role": "assistant", "content": "Done answer."},
            active,
            {"role": "worked", "content": "6m 32s"},
        ]
        ui.answer_entry = active
        ui.generating = True
        ui.answer_started_monotonic = time.monotonic() - 173
        ui.answer_phase_started_monotonic = time.monotonic() - 32
        ui.answer_phase = "thinking"
        ui.answer_reasoning = "checking source excerpts"
        ui.events = m.collections.deque()
        ui.events_lock = threading.Lock()
        ui.dirty = False

        rows = [m.strip_ansi(row) for row in ui.body_display(60) if row.strip()]
        assert rows[0].startswith("› identity: Motoko")
        assert rows[1].startswith("› Done answer.")
        assert rows[2].startswith("● Thinking (32s)")
        assert "checking source excerpts" in rows[2]
        assert rows[3].startswith("Worked for 6m 32s ")
        assert "─" in rows[3]
        ui.events.append(("token", "token-fragment"))
        ui.drain_events()
        assert ui.answer_phase == "answering"
        rows = [m.strip_ansi(row) for row in ui.body_display(60) if row.strip()]
        assert rows[2].startswith("● Answering ")
        assert "checking source excerpts" not in rows[2]
        live_rows = [m.strip_ansi(row) for row in ui.live_answer_display(60) if row.strip()]
        assert live_rows[0].startswith("● Answering ")
        assert all("token-fragment" not in row for row in live_rows)


def test_tui_alt_backspace_deletes_previous_word(m):
    ui = object.__new__(m.MotokoTui)
    ui.input_buffer = "alpha beta  gamma"
    ui.cursor = len(ui.input_buffer)
    ui.kill_ring = ""
    ui.dropdown_index = 0
    ui.overlay_lines = None
    ui.dirty = False

    ui.handle_key("word-backspace")

    assert ui.input_buffer == "alpha beta  "
    assert ui.cursor == len("alpha beta  ")
    assert ui.kill_ring == "gamma"
    assert ui.dropdown_index == 0
    assert ui.dirty


def test_tui_bottom_status_omits_chat_phase_and_spinner(m):
    with isolated_state():
        ui = object.__new__(m.MotokoTui)
        ui.conv = {"title": "Status Test"}
        ui.generating = True
        ui.maintaining = False
        ui.report_running = 0
        ui.report_status = ""
        ui.pending_prompts = m.collections.deque()
        ui.study_running = False
        ui.study_status = "study: idle"
        ui.study_last_note = ""
        ui.status = "ready"
        ui.index_progress = None

        status = m.strip_ansi(" ".join(ui.status_display(80)))
        assert "Motoko" not in status
        assert "Status Test" in status
        assert "chat:" not in status
        assert "/ chat" not in status
        assert "ready" not in status
        assert "bg: idle" in status


def test_tui_vector_status_reports_stale_progress(m):
    with isolated_state():
        ui = object.__new__(m.MotokoTui)
        ui.conv = {"title": "Vector Status"}
        ui.generating = False
        ui.maintaining = False
        ui.report_running = 0
        ui.report_status = ""
        ui.pending_prompts = m.collections.deque()
        ui.study_running = True
        ui.study_status = "bg-heavy: vectorizing(model) batch 1/9 rows 2/20 eta 2m"
        now_value = m.time.monotonic()
        ui.study_phase_started = now_value - 1200
        ui.study_phase_updated = now_value - (m.SAFE_PROGRESS_STALE_SECONDS + 5)
        ui.study_last_note = ""
        ui.status = "ready"
        ui.index_progress = None

        status = m.strip_ansi(" ".join(ui.status_display(100)))
        assert "vectorizing stalled?" in status
        assert "last progress" in status
        assert "ready" not in status


def test_tui_catalog_status_distinguishes_metadata_and_deep_refresh(m):
    with isolated_state():
        ui = object.__new__(m.MotokoTui)
        ui.conv = {"title": "Catalog Status"}
        ui.generating = False
        ui.maintaining = False
        ui.report_running = 0
        ui.report_status = ""
        ui.pending_prompts = m.collections.deque()
        ui.study_running = True
        ui.study_phase_started = m.time.monotonic()
        ui.study_phase_updated = ui.study_phase_started
        ui.study_last_note = ""
        ui.status = "ready"
        ui.index_progress = None

        ui.study_status = "bg-light: catalog-meta(cpu)"
        metadata_status = m.strip_ansi(" ".join(ui.status_display(100)))
        assert "bg-light: catalog-meta(cpu)" in metadata_status
        assert "bg-light: catalog(cpu)" not in metadata_status

        ui.study_status = "bg-light: catalog-deep(cpu)"
        deep_status = m.strip_ansi(" ".join(ui.status_display(100)))
        assert "bg-light: catalog-deep(cpu)" in deep_status
        assert "bg-light: catalog(cpu)" not in deep_status


def test_tui_bottom_renderer_skips_identical_frames(m):
    with isolated_state():
        captured = []
        ui = object.__new__(m.MotokoTui)
        ui.conv = {"title": "Stable Bottom"}
        ui.input_buffer = ""
        ui.cursor = 0
        ui.dropdown_index = 0
        ui.generating = False
        ui.maintaining = False
        ui.report_running = 0
        ui.report_status = ""
        ui.pending_prompts = m.collections.deque()
        ui.study_running = False
        ui.study_status = "study: idle"
        ui.study_last_note = ""
        ui.status = "ready"
        ui.index_progress = None
        ui.answer_entry = None
        ui.bottom_rows_rendered = 0
        ui.bottom_cursor_row_offset = 0
        ui.bottom_frame_key = None
        ui.write = captured.append

        ui.draw_bottom_area(80, 12)
        writes_after_first_draw = len(captured)
        assert writes_after_first_draw == 1

        ui.draw_bottom_area(80, 12)
        assert len(captured) == writes_after_first_draw

        ui.input_buffer = "draft"
        ui.cursor = len("draft")
        ui.draw_bottom_area(80, 12)
        assert len(captured) == writes_after_first_draw + 1
        assert "\033[J" not in captured[-1]
        assert "Stable Bottom" not in captured[-1]
        assert "draft" in m.strip_ansi(captured[-1])


def test_tui_run_uses_independent_terminal_owner_thread(m):
    master_fd, slave_fd = pty.openpty()
    try:
        ui = object.__new__(m.MotokoTui)
        ui.stdin_fd = slave_fd
        ui.stdout_fd = slave_fd
        ui.old_termios = None
        ui.running = True
        ui.overlay_screen_active = False
        ui.bottom_rows_rendered = 0
        ui.bottom_cursor_row_offset = 0
        ui.bottom_frame_key = None
        ui.events = m.collections.deque()
        ui.events_lock = threading.Lock()
        ui.stop_startup_discovery = lambda: None
        caller_thread = threading.get_ident()
        owner_threads = []

        def fake_owner_loop():
            owner_thread = threading.get_ident()
            ui.ui_owner_thread_id = owner_thread
            owner_threads.append(owner_thread)
            ui.running = False

        ui.run_terminal_owner_loop = fake_owner_loop
        ui.run()

        assert owner_threads
        assert owner_threads[0] != caller_thread
        assert getattr(ui, "ui_owner_thread").name == "motoko-tui-render-input"
        assert getattr(ui, "ui_owner_thread_id", None) == owner_threads[0]
    finally:
        os.close(master_fd)
        os.close(slave_fd)


def test_tui_terminal_interrupt_is_routed_through_owner_events(m):
    ui = object.__new__(m.MotokoTui)
    ui.events = m.collections.deque([("terminal_interrupt",)])
    ui.events_lock = threading.Lock()
    ui.generating = True
    ui.pending_prompts = m.collections.deque()
    ui.dirty = False
    stopped = []
    ui.command_work_running = lambda: False
    ui.stop_active_answer = lambda: stopped.append(True) or True

    ui.drain_events()

    assert stopped == [True]
    assert ui.dirty


def test_tui_owner_loop_checks_input_before_background_events(m):
    ui = object.__new__(m.MotokoTui)
    ui.running = True
    ui.resume_maintenance_on_start = False
    ui.pending_prompts = m.collections.deque()
    ui.generating = False
    ui.maintaining = False
    ui.study_running = True
    ui.report_running = 0
    ui.foreground_running = 0
    ui.dirty = False
    ui.last_render = time.monotonic()
    ui.ui_owner_thread_error = None
    order = []
    input_timeouts = []

    def fake_render(*, force=False):
        order.append(("render", force))
        ui.last_render = time.monotonic()
        ui.dirty = False

    def fake_handle_ready_input(timeout=0.0):
        order.append(("input", timeout))
        input_timeouts.append(timeout)
        if len(input_timeouts) == 1:
            return True
        ui.running = False
        return False

    ui.render = fake_render
    ui.start_startup_discovery = lambda: order.append(("startup",))
    ui.start_study_loop = lambda: order.append(("study-loop",))
    ui.start_maintenance = lambda *args, **kwargs: order.append(("maintenance",))
    ui.pop_next_queued_prompt = lambda: None
    ui.start_generation = lambda _text: None
    ui.handle_ready_input = fake_handle_ready_input
    ui.render_input_echo = lambda: order.append(("echo",))
    ui.drain_events = lambda: order.append(("events",))
    ui.drain_terminal_flags = lambda: order.append(("flags",))
    ui.kv_notice_active = lambda _now: False

    ui.run_terminal_owner_loop()

    first_input = order.index(("input", 0.0))
    first_echo = order.index(("echo",))
    first_events = order.index(("events",))
    assert first_input < first_echo < first_events
    assert input_timeouts[:2] == [0.0, 0.0]
    assert ui.ui_owner_thread_error is None


def test_tui_terminal_resize_flag_is_drained_by_owner_loop(m):
    ui = object.__new__(m.MotokoTui)
    ui.terminal_resize_requested = True
    ui.bottom_frame_key = ("old",)
    ui.dirty = False

    ui.drain_terminal_flags()

    assert ui.terminal_resize_requested is False
    assert ui.bottom_frame_key is None
    assert ui.dirty


def test_tui_append_renderer_keeps_transcript_in_scrollback(m):
    with isolated_state():
        captured = []
        ui = object.__new__(m.MotokoTui)
        ui.conv = {"title": "Scrollback Test"}
        ui.messages = [
            {"role": "user", "content": "first prompt"},
            {"role": "assistant", "content": "first answer"},
        ]
        ui.rendered_message_ids = set()
        ui.bottom_rows_rendered = 0
        ui.bottom_cursor_row_offset = 0
        ui.overlay_screen_active = False
        ui.overlay_lines = None
        ui.input_buffer = ""
        ui.cursor = 0
        ui.dropdown_index = 0
        ui.generating = False
        ui.maintaining = False
        ui.report_running = 0
        ui.report_status = ""
        ui.pending_prompts = m.collections.deque()
        ui.study_running = False
        ui.study_status = "study: idle"
        ui.study_last_note = ""
        ui.status = "ready"
        ui.index_progress = None
        ui.answer_entry = None
        ui.scroll = 0
        ui.last_render = 0.0
        ui.dirty = True
        ui.drain_events = lambda: (_ for _ in ()).throw(
            AssertionError("render should not drain background events")
        )
        ui.terminal_size = lambda: os.terminal_size((80, 12))
        ui.write = captured.append

        ui.render()
        first_raw = "".join(captured)
        first = m.strip_ansi(first_raw)
        assert "\x1b[H" not in first_raw
        assert "\033[1;10r\033[10;1H" in first_raw
        assert "\033[r" in first_raw
        assert "first prompt" in first
        assert "first answer" in first
        assert "Scrollback Test" in first

        captured.clear()
        ui.input_buffer = "draft"
        ui.cursor = len("draft")
        ui.dirty = True
        ui.render()
        second = m.strip_ansi("".join(captured))
        assert "first prompt" not in second
        assert "first answer" not in second
        assert "draft" in second


def test_tui_active_answer_streams_stable_lines_to_scrollback(m):
    with isolated_state():
        captured = []
        ui = object.__new__(m.MotokoTui)
        ui.messages = []
        ui.answer_entry = {
            "role": "assistant",
            "content": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu",
        }
        ui.generating = True
        ui.rendered_message_ids = set()
        ui.bottom_rows_rendered = 1
        ui.bottom_cursor_row_offset = 0
        ui.bottom_frame_key = None
        ui.answer_stream_width = 0
        ui.answer_stream_emitted_lines = 0
        ui.write = captured.append

        ui.sync_active_answer_transcript(24, 10, reserved_rows=2)

        first = m.strip_ansi("".join(captured))
        assert "\033[1;8r" in "".join(captured)
        assert "alpha" in first
        assert ui.answer_stream_emitted_lines > 0

        captured.clear()
        ui.sync_active_answer_transcript(24, 10, reserved_rows=2)
        assert captured == []

        ui.sync_active_answer_transcript(24, 10, reserved_rows=2, final=True)
        final = m.strip_ansi("".join(captured))
        assert "lambda" in final or "mu" in final
        assert id(ui.answer_entry) in ui.rendered_message_ids


def test_tui_seed_messages_renders_full_saved_history_without_redundant_banner(m):
    conv = {
        "id": "history-test",
        "title": "History Test",
        "messages": [
            {"role": "user", "content": f"user turn {idx}"}
            for idx in range(m.MAX_RECENT_MESSAGES + 3)
        ],
    }
    ui = object.__new__(m.MotokoTui)
    rows = ui.seed_messages(conv)
    contents = [row.get("content", "") for row in rows]
    assert not any("Motoko conversation:" in content for content in contents)
    assert not any("Type / for commands" in content for content in contents)
    assert any(content == "user turn 0" for content in contents)
    assert any(content == f"user turn {m.MAX_RECENT_MESSAGES + 2}" for content in contents)


def test_tui_prompt_history_is_seeded_from_saved_user_turns(m):
    conv = {
        "id": "prompt-history-test",
        "title": "Prompt History Test",
        "messages": [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second question"},
        ],
    }
    ui = object.__new__(m.MotokoTui)
    ui.history = ui.seed_input_history(conv)
    ui.history_index = None
    ui.input_buffer = ""
    ui.cursor = 0

    ui.history_up()
    assert ui.input_buffer == "second question"
    assert ui.cursor == len("second question")

    ui.history_up()
    assert ui.input_buffer == "first question"
    assert ui.cursor == len("first question")


def test_tui_resume_without_id_uses_dropdown_instead_of_terminal_prompt(m):
    with isolated_state():
        conv = m.new_conversation("Current")
        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.input_buffer = ""
        ui.cursor = 0
        ui.dropdown_index = 0
        ui.status = "ready"
        ui.dirty = False

        old_load = m.load_conversation
        try:
            def fail_load(_selector=None):
                raise AssertionError("/resume without id should not invoke terminal selection in the TUI")

            m.load_conversation = fail_load
            ui.handle_command("/resume")
        finally:
            m.load_conversation = old_load

        assert ui.input_buffer == "/resume "
        assert ui.cursor == len("/resume ")
        assert ui.status == "choose a conversation"
        assert ui.dirty


def test_resume_picker_reaches_all_conversations_and_filters_full_titles(m):
    rows = [{"id": f"synthetic-{i:03}", "title": f"Synthetic expedition {i:03}"} for i in range(95)]
    ui = object.__new__(m.MotokoTui)
    ui.input_buffer = "/resume "
    ui.cursor = len(ui.input_buffer)
    with isolated_state(), patch.object(m, "list_conversations", return_value=rows):
        options = ui.compute_dropdown_options()
        assert len(options) == 95
        ui.dropdown_index = 94
        visible = [m.strip_ansi(line) for line in ui.dropdown_display(120, options)]
        assert any("Synthetic expedition 094" in line for line in visible)
        submitted = []
        ui.submit_text = submitted.append
        ui.apply_dropdown(options[-1])
        assert submitted == ["/resume synthetic-094"]
        ui.input_buffer = "/resume SYNTHETIC expedition 09 "
        ui.cursor = len(ui.input_buffer)
        assert [o["value"] for o in ui.compute_dropdown_options()] == [r["id"] for r in rows[90:]]
        ui.input_buffer = "/resume nonexistent title"
        ui.cursor = len(ui.input_buffer)
        assert ui.compute_dropdown_options() == []
    output = io.StringIO()
    with patch.object(m.sys.stdin, "isatty", return_value=True), patch("builtins.input", side_effect=[":prev", ":next", ":next", ":next", ":prev", ":next", "95"]), contextlib.redirect_stdout(output):
        selected = m.prompt_for_selection(rows, kind="conversation", label_func=lambda row: row["title"])
    assert selected == rows[-1]
    assert "Showing 81-95 of 95" in output.getvalue()
    assert "Synthetic expedition 094" in output.getvalue()


def test_tui_fork_switches_only_after_publication_and_leaves_queued_work_in_parent(m):
    with isolated_state():
        conv = m.new_conversation("Synthetic parent")
        conv["messages"] = [{"role": "user", "content": "Synthetic fork context"}]
        m.save_conversation(conv)
        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.generating = ui.maintaining = False
        ui.pending_prompts = m.collections.deque()
        ui.command_work_running = lambda: False
        ui.reset_conversation_view = lambda: None
        notices, jobs = [], []
        ui.append = lambda role, text: notices.append(text)
        ui.run_blocking_command = lambda label, func, **kwargs: jobs.append((func, kwargs["on_complete"]))
        ui.handle_command("/fork Alternative plan")
        assert ui.conv is conv and len(jobs) == 1
        func, complete = jobs.pop()
        child_id = func()
        complete(child_id)
        assert ui.conv["id"] == child_id and ui.conv["title"] == "Alternative plan"
        assert ui.conv["fork_origin"]["conversation_id"] == conv["id"]
        assert m.load_conversation(conv["id"])["messages"][0]["content"] == "Synthetic fork context"
        ui.handle_command("/fork")
        func, complete = jobs.pop()
        another_id = func()
        ui.pending_prompts.append("belongs to current branch")
        complete(another_id)
        assert ui.conv["id"] == child_id
        assert any(another_id in line for line in notices)
        ui.handle_command("/fork")
        assert not jobs
        ui.pending_prompts.clear()
        ui.generating = True
        ui.handle_command("/fork")
        assert not jobs


def test_tui_resume_resets_render_state_for_scrollback(m):
    with isolated_state():
        current = m.new_conversation("Current")
        current["id"] = "current-chat"
        m.save_conversation(current)
        old = m.new_conversation("Old")
        old["id"] = "old-chat"
        old["messages"] = [
            {"role": "user", "content": "old first prompt"},
            {"role": "assistant", "content": "old first answer"},
            {"role": "user", "content": "old second prompt"},
        ]
        m.save_conversation(old)

        ui = object.__new__(m.MotokoTui)
        ui.conv = current
        stale_row = {"role": "system", "content": "stale rendered row"}
        ui.messages = [stale_row]
        ui.rendered_message_ids = {id(stale_row)}
        ui.history = []
        ui.history_index = 3
        ui.scroll = 12
        ui.bottom_rows_rendered = 2
        ui.bottom_cursor_row_offset = 1
        ui.bottom_frame_key = ("stale",)
        ui.overlay_title = "stale"
        ui.overlay_lines = ["stale"]
        ui.overlay_scroll = 4
        ui.status = "ready"
        ui.dirty = False

        ui.handle_command("/resume old-chat")

        assert ui.conv["id"] == "old-chat"
        assert ui.rendered_message_ids == set()
        assert ui.bottom_frame_key is None
        assert ui.overlay_lines is None
        assert ui.scroll == 0
        contents = [row.get("content", "") for row in ui.messages]
        assert "old first prompt" in contents
        assert "old second prompt" in contents
        assert ui.history[-1] == "old second prompt"


def test_conversation_delete_removes_owned_derived_artifacts(m):
    with isolated_state() as tmp:
        conv = m.new_conversation("Delete Me")
        conv["id"] = "delete-me"
        conv["messages"] = [{"role": "user", "content": "remember this"}]
        write_conversation(m, conv)
        other = m.new_conversation("Keep Me")
        other["id"] = "keep-me"
        write_conversation(m, other)

        m.write_memory_rows(
            [
                {"id": "mem-delete", "text": "delete", "conversation_id": "delete-me"},
                {"id": "mem-keep", "text": "keep", "conversation_id": "keep-me"},
            ]
        )
        m.append_jsonl(m.response_feedback_path(), {"schema": m.RESPONSE_FEEDBACK_SCHEMA_VERSION, "conversation_id": "delete-me"})
        m.append_jsonl(m.response_feedback_path(), {"schema": m.RESPONSE_FEEDBACK_SCHEMA_VERSION, "conversation_id": "keep-me"})
        m.append_jsonl(m.action_ledger_path(), {"schema": "motoko-action-ledger-v1", "conversation_id": "delete-me"})
        m.append_jsonl(m.action_ledger_path(), {"schema": "motoko-action-ledger-v1", "conversation_id": "keep-me"})
        m.append_jsonl(m.study_jobs_path(), {"job_id": "job-delete", "conversation_id": "delete-me"})
        m.append_jsonl(m.study_jobs_path(), {"job_id": "job-keep", "conversation_id": "keep-me"})
        m.atomic_write(m.topic_path("topic-delete"), json.dumps({"id": "topic-delete", "owner_conversation_id": "delete-me"}) + "\n")
        m.atomic_write(m.topic_path("topic-keep"), json.dumps({"id": "topic-keep", "owner_conversation_id": "keep-me"}) + "\n")
        m.atomic_write(m.dossier_path("dossier-delete"), json.dumps({"id": "dossier-delete", "source_conversations": [{"id": "delete-me"}]}) + "\n")
        m.atomic_write(m.dossier_path("dossier-keep"), json.dumps({"id": "dossier-keep", "source_conversations": [{"id": "keep-me"}]}) + "\n")
        m.atomic_write(m.goal_loop_path("goal-delete"), json.dumps({"id": "goal-delete", "created_by_conversation_id": "delete-me"}) + "\n")
        m.atomic_write(m.goal_loop_path("goal-keep"), json.dumps({"id": "goal-keep", "created_by_conversation_id": "keep-me"}) + "\n")
        m.atomic_write(m.goal_run_path("run-delete"), json.dumps({"id": "run-delete", "conversation_ids": ["delete-me"]}) + "\n")
        m.atomic_write(m.goal_run_path("run-keep"), json.dumps({"id": "run-keep", "conversation_ids": ["keep-me"]}) + "\n")
        m.atomic_write(m.vector_store_path("vec-delete"), json.dumps({"rows": [{"conversation_id": "delete-me"}]}) + "\n")
        m.atomic_write(m.vector_store_path("vec-keep"), json.dumps({"rows": [{"conversation_id": "keep-me"}]}) + "\n")
        m.atomic_write(m.evidence_store_path("evidence-delete"), json.dumps({"rows": [{"conversation_id": "delete-me"}]}) + "\n")
        m.atomic_write(m.evidence_store_path("evidence-keep"), json.dumps({"rows": [{"conversation_id": "keep-me"}]}) + "\n")
        m.atomic_write(m.vector_progress_path("progress-delete"), json.dumps({"conversation_id": "delete-me"}) + "\n")
        m.atomic_write(m.vector_progress_path("progress-keep"), json.dumps({"conversation_id": "keep-me"}) + "\n")
        m.atomic_write(m.retrieval_debug_path("debug-delete"), json.dumps({"project_scope": {"conversation_id": "delete-me"}}) + "\n")
        m.atomic_write(m.retrieval_debug_path("debug-keep"), json.dumps({"project_scope": {"conversation_id": "keep-me"}}) + "\n")
        m.atomic_write(m.retrieval_eval_path("retrieval-eval-delete"), json.dumps({"feedback_fixtures": [{"conversation_id": "delete-me"}]}) + "\n")
        m.atomic_write(m.retrieval_eval_path("retrieval-eval-keep"), json.dumps({"feedback_fixtures": [{"conversation_id": "keep-me"}]}) + "\n")
        m.atomic_write(m.feedback_eval_path("eval-delete"), json.dumps({"fixtures": [{"conversation_id": "delete-me"}]}) + "\n")
        m.atomic_write(m.feedback_eval_path("eval-keep"), json.dumps({"fixtures": [{"conversation_id": "keep-me"}]}) + "\n")
        m.atomic_write(m.action_eval_path("action-eval-delete"), json.dumps({"fixtures": [{"conversation_id": "delete-me"}]}) + "\n")
        m.atomic_write(m.action_eval_path("action-eval-keep"), json.dumps({"fixtures": [{"conversation_id": "keep-me"}]}) + "\n")
        m.atomic_write(m.model_eval_path("model-eval-delete"), json.dumps({"fixtures": [{"conversation_id": "delete-me"}]}) + "\n")
        m.atomic_write(m.model_eval_path("model-eval-keep"), json.dumps({"fixtures": [{"conversation_id": "keep-me"}]}) + "\n")
        m.write_skill_suggestion_state(
            {
                "schema": m.SKILL_SUGGESTION_SCHEMA_VERSION,
                "suggestions": [
                    {"id": "skill-delete", "conversation_id": "delete-me"},
                    {"id": "skill-keep", "conversation_id": "keep-me"},
                ],
            }
        )
        slot_root = tmp / "slots"
        slot_root.mkdir()
        (slot_root / "delete.slot").write_text("delete slot", encoding="utf-8")
        (slot_root / "keep.slot").write_text("keep slot", encoding="utf-8")
        m.atomic_write(
            m.slot_cache_manifest_path(),
            json.dumps(
                {
                    "schema": "slot-kv-cache-manifest-v1",
                    "records": [
                        {
                            "conversation_id": "delete-me",
                            "slot_save_path_declared": str(slot_root),
                            "filename": "delete.slot",
                        },
                        {
                            "conversation_id": "keep-me",
                            "slot_save_path_declared": str(slot_root),
                            "filename": "keep.slot",
                        },
                    ],
                }
            )
            + "\n",
        )
        m.atomic_write(m.profile_path(), json.dumps({"conversation_ids": ["delete-me"]}) + "\n")
        m.write_maintenance_state({"job_id": "maint-delete", "conversation_id": "delete-me", "status": "running"})
        m.write_study_state({"conversation_id": "delete-me", "status": "running"})
        m.atomic_write(m.context_catalog_path(), "{}\n")

        report = m.delete_conversation_and_artifacts(conv)

        assert report["conversation_deleted"]
        assert report["memories_deleted"] == 1
        assert report["feedback_deleted"] == 1
        assert report["action_ledger_deleted"] == 1
        assert report["study_job_events_deleted"] == 1
        assert report["topics_deleted"] == 1
        assert report["dossiers_deleted"] == 1
        assert report["goal_loops_deleted"] == 1
        assert report["goal_runs_deleted"] == 1
        assert report["vector_stores_deleted"] == 1
        assert report["evidence_stores_deleted"] == 1
        assert report["vector_progress_deleted"] == 1
        assert report["retrieval_debug_deleted"] == 1
        assert report["retrieval_evals_deleted"] == 1
        assert report["feedback_evals_deleted"] == 1
        assert report["action_evals_deleted"] == 1
        assert report["model_evals_deleted"] == 1
        assert report["skill_suggestions_deleted"] == 1
        assert report["slot_cache_records_deleted"] == 1
        assert report["slot_cache_files_deleted"] == 1
        assert not m.conversation_path("delete-me").exists()
        assert m.conversation_path("keep-me").exists()
        assert [row["id"] for row in m.read_memory_rows()] == ["mem-keep"]
        assert [row["conversation_id"] for row in m.read_response_feedback_rows()] == ["keep-me"]
        assert [row["conversation_id"] for row in m.read_jsonl(m.action_ledger_path())] == ["keep-me"]
        assert [row["conversation_id"] for row in m.read_jsonl(m.study_jobs_path())] == ["keep-me"]
        assert not m.topic_path("topic-delete").exists()
        assert m.topic_path("topic-keep").exists()
        assert not m.dossier_path("dossier-delete").exists()
        assert m.dossier_path("dossier-keep").exists()
        assert not m.goal_loop_path("goal-delete").exists()
        assert m.goal_loop_path("goal-keep").exists()
        assert not m.goal_run_path("run-delete").exists()
        assert m.goal_run_path("run-keep").exists()
        assert not m.vector_store_path("vec-delete").exists()
        assert m.vector_store_path("vec-keep").exists()
        assert not m.evidence_store_path("evidence-delete").exists()
        assert m.evidence_store_path("evidence-keep").exists()
        assert not m.vector_progress_path("progress-delete").exists()
        assert m.vector_progress_path("progress-keep").exists()
        assert not m.retrieval_debug_path("debug-delete").exists()
        assert m.retrieval_debug_path("debug-keep").exists()
        assert not m.retrieval_eval_path("retrieval-eval-delete").exists()
        assert m.retrieval_eval_path("retrieval-eval-keep").exists()
        assert not m.feedback_eval_path("eval-delete").exists()
        assert m.feedback_eval_path("eval-keep").exists()
        assert not m.action_eval_path("action-eval-delete").exists()
        assert m.action_eval_path("action-eval-keep").exists()
        assert not m.model_eval_path("model-eval-delete").exists()
        assert m.model_eval_path("model-eval-keep").exists()
        assert [row["id"] for row in m.read_skill_suggestion_state()["suggestions"]] == ["skill-keep"]
        assert not (slot_root / "delete.slot").exists()
        assert (slot_root / "keep.slot").exists()
        assert [row["conversation_id"] for row in m.read_slot_cache_manifest()["records"]] == ["keep-me"]
        assert not m.profile_path().exists()
        assert m.read_maintenance_state() is None
        assert m.read_study_state() is None
        assert not m.context_catalog_path().exists()


def test_memory_rows_without_conversation_is_service_owned(_m):
    rows = [
        {"text": "delete direct", "conversation_id": "delete-me"},
        {"id": "nested-delete", "text": "delete nested", "source_conversation_ids": ["delete-me"]},
        {"id": "keep", "text": "keep", "conversation_id": "keep-me", "importance": "9"},
        "not a memory row",
    ]

    kept, removed = memory_rows_without_conversation_core(rows, "delete-me")

    assert removed == 2
    assert [row["id"] for row in kept] == ["keep"]
    assert kept[0]["importance"] == 5
    assert kept[0]["pinned"] is False
    assert kept[0]["tags"] == []


def test_core_memory_report_formatters_are_injectable(m):
    rows = [
        {
            "id": "mem-1",
            "text": "The user likes grounded retrieval.",
            "importance": 4,
            "pinned": True,
            "created": "2026-05-23T00:00:00+00:00",
            "source": "test",
            "conversation_id": "conv-1",
            "derived_from": "manual",
            "tags": ["retrieval"],
            "seen_count": 2,
            "_score": 42,
            "_matched_terms": 3,
        }
    ]

    memories = m.format_memory_rows(rows, verbose=True)
    search = m.format_memory_search_rows(rows)

    assert "mem-1" in memories
    assert "i4 pin" in memories
    assert "source: test" in memories
    assert "conversation: conv-1" in memories
    assert "tags: retrieval" in memories
    assert "score= 42" in search
    assert "match= 3" in search
    assert m.format_memory_rows([]) == "No memories yet."
    assert m.format_memory_search_rows([]) == "No matching memories."


def test_core_memory_context_renderer_is_injectable(m):
    text, sources = m.render_memories_with_sources_core(
        [
            {
                "id": "mem-1",
                "text": "The user likes grounded retrieval.",
                "source": "test",
                "conversation_id": "conv-1",
                "created": "2026-05-23T00:00:00+00:00",
                "importance": 4,
                "pinned": True,
                "_score": 20,
                "_matched_terms": 3,
                "_thread_matched_terms": 1,
            }
        ],
        has_any_memory=True,
    )

    assert "[memory:mem-1; pinned, importance=4, match=3, thread=1]" in text
    assert sources == [
        {
            "kind": "memory",
            "id": "mem-1",
            "source": "test",
            "conversation_id": "conv-1",
            "created": "2026-05-23T00:00:00+00:00",
            "importance": 4,
            "pinned": True,
            "score": 20,
            "matched_terms": 3,
        }
    ]
    assert m.render_memories_with_sources_core([], has_any_memory=True)[0] == "No saved memories matched this turn strongly."
    assert m.render_memories_with_sources_core([], has_any_memory=False)[0] == "No saved memories yet."


def test_close_conversation_prunes_empty_chats(m):
    with isolated_state():
        empty = m.new_conversation()
        empty["id"] = "empty-chat"
        m.save_conversation(empty)
        assert m.conversation_path("empty-chat").exists()

        assert not m.close_conversation(empty)
        assert not m.conversation_path("empty-chat").exists()

        kept = m.new_conversation()
        kept["id"] = "kept-chat"
        kept["messages"] = [{"role": "user", "content": "keep this"}]
        assert m.close_conversation(kept)
        assert m.conversation_path("kept-chat").exists()


def test_list_conversations_omits_empty_chats_but_keeps_queued_prompts(m):
    with isolated_state():
        empty = m.new_conversation("Empty")
        empty["id"] = "empty-chat"
        m.save_conversation(empty)

        queued = m.new_conversation("Queued")
        queued["id"] = "queued-chat"
        m.append_queued_prompt_record(queued, "run this after bg-heavy work", created=m.now())
        m.save_conversation(queued)

        rows = m.list_conversations()
        ids = [row.get("id") for row in rows]
        assert "empty-chat" not in ids
        assert "queued-chat" in ids


def test_record_user_turn_for_answer_saves_before_assistant_reply(m):
    with isolated_state():
        conv = m.new_conversation("Untitled")
        conv["id"] = "durable-user-turn"

        m.record_user_turn_for_answer(conv, "preserve this prompt before model work")

        saved = json.loads(m.conversation_path(conv["id"]).read_text(encoding="utf-8"))
        assert [{"role": row["role"], "content": row["content"]} for row in saved["messages"]] == [
            {"role": "user", "content": "preserve this prompt before model work"}
        ]
        assert saved["title"] != "Untitled"


def test_line_mode_chat_retries_a_durable_user_turn_after_model_failure(m):
    with isolated_state():
        conv = m.new_conversation("Line mode durability")
        prompt = "line mode prompt survives endpoint failure"
        attempts = []

        def model(messages, **kwargs):
            saved = m.load_conversation_exact(conv["id"])
            assert saved["last_answer_status"] == "running"
            assert [(row["role"], row["content"]) for row in saved["messages"]] == [("user", prompt)]
            assert messages[-1]["content"] == prompt
            attempts.append(saved["messages"][0]["message_id"])
            if len(attempts) == 1:
                raise RuntimeError("model endpoint failed after user turn was recorded")
            return "Retried answer."

        output = io.StringIO()
        with patch.object(m, "tui_enabled", return_value=False), \
             patch.object(m, "setup_readline_completion"), \
             patch.object(m, "motoko_input", side_effect=[prompt, "/retry", "/exit"]), \
             patch.object(m, "prepare_chat_messages", return_value=([{"role": "user", "content": prompt}], [], {})), \
             patch.object(m, "call_model", side_effect=model), \
             patch.object(m, "auto_maintain_conversation", return_value=[]), \
             contextlib.redirect_stdout(output):
            m.chat_loop(conv)
        assert m.RETRY_ANSWER_HINT in output.getvalue()
        saved = m.load_conversation_exact(conv["id"])
        assert saved["last_answer_status"] == "completed"
        assert [(row["role"], row["content"]) for row in saved["messages"]] == [
            ("user", prompt), ("assistant", "Retried answer."),
        ]
        assert attempts == [saved["messages"][0]["message_id"]] * 2


def test_tui_report_commands_do_not_persist_system_output(m):
    with isolated_state():
        conv = m.new_conversation("Reports")
        conv["id"] = "reports"
        conv["messages"] = [
            {"role": "user", "content": "What did sources use?"},
            {"role": "assistant", "content": "A short answer."},
        ]
        conv["last_sources"] = [
            {
                "kind": "answer-audit",
                "status": "grounded",
                "reflection": "Used excerpt evidence.",
                "recommended_action": "none",
            }
        ]
        m.save_conversation(conv)
        saved_before = json.loads(m.conversation_path(conv["id"]).read_text(encoding="utf-8"))

        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.messages = []
        ui.scroll = 0
        ui.dirty = False
        ui.status = "ready"
        ui.generating = False
        ui.maintaining = False
        ui.report_running = 0
        ui.report_status = ""
        ui.report_token = 0
        ui.active_report_token = 0
        ui.overlay_title = None
        ui.overlay_lines = None
        ui.overlay_scroll = 0
        ui.events = m.collections.deque()
        ui.events_lock = threading.Lock()

        ui.handle_command("/status")
        deadline = time.monotonic() + 2
        while ui.report_running and time.monotonic() < deadline:
            ui.drain_events()
            time.sleep(0.01)
        ui.drain_events()
        assert ui.overlay_title == "/status"
        assert any("identity:" in line for line in ui.overlay_lines or [])

        ui.handle_command("/sources")
        deadline = time.monotonic() + 2
        while ui.report_running and time.monotonic() < deadline:
            ui.drain_events()
            time.sleep(0.01)
        ui.drain_events()

        assert ui.overlay_title == "/sources"
        assert any("answer audit" in line for line in ui.overlay_lines or [])

        ui.handle_command("/indexes")
        deadline = time.monotonic() + 2
        while ui.report_running and time.monotonic() < deadline:
            ui.drain_events()
            time.sleep(0.01)
        ui.drain_events()
        assert ui.overlay_title == "/indexes"
        assert ui.overlay_lines == ["No document indexes yet."]

        ui.handle_command("/topics")
        deadline = time.monotonic() + 2
        while ui.report_running and time.monotonic() < deadline:
            ui.drain_events()
            time.sleep(0.01)
        ui.drain_events()
        assert ui.overlay_title == "/topics"
        assert ui.overlay_lines == ["No topic dossiers yet."]

        ui.handle_command("/dossiers")
        deadline = time.monotonic() + 2
        while ui.report_running and time.monotonic() < deadline:
            ui.drain_events()
            time.sleep(0.01)
        ui.drain_events()
        assert ui.overlay_title == "/dossiers"
        assert ui.overlay_lines == ["No memory dossiers yet."]

        ui.handle_command("/memories")
        deadline = time.monotonic() + 2
        while ui.report_running and time.monotonic() < deadline:
            ui.drain_events()
            time.sleep(0.01)
        ui.drain_events()
        assert ui.overlay_title == "/memories"
        assert ui.overlay_lines == ["No memories yet."]

        ui.handle_command("/profile")
        deadline = time.monotonic() + 2
        while ui.report_running and time.monotonic() < deadline:
            ui.drain_events()
            time.sleep(0.01)
        ui.drain_events()
        assert ui.overlay_title == "/profile"
        assert ui.overlay_lines == ["No profile dossier yet. Run 'motoko profile refresh' or /profile-refresh."]

        ui.handle_command("/remember durable preference")
        deadline = time.monotonic() + 2
        while ui.report_running and time.monotonic() < deadline:
            ui.drain_events()
            time.sleep(0.01)
        ui.drain_events()
        assert ui.overlay_title == "/remember"
        assert ui.overlay_lines == ["memory saved"]
        assert m.read_memory_rows()[-1]["text"] == "durable preference"

        ui.handle_command("/memory pin 1")
        deadline = time.monotonic() + 2
        while ui.report_running and time.monotonic() < deadline:
            ui.drain_events()
            time.sleep(0.01)
        ui.drain_events()
        assert ui.overlay_title == "/memory pin"
        assert ui.overlay_lines[0].startswith("memory pinned:")
        assert m.read_memory_rows()[0]["pinned"] is True

        old_context_item_from_file = m.context_item_from_file
        try:
            m.context_item_from_file = lambda path: {"kind": "file", "path": path, "content": "stub"}
            ui.handle_command("/read /tmp/context.txt")
            deadline = time.monotonic() + 2
            while ui.report_running and time.monotonic() < deadline:
                ui.drain_events()
                time.sleep(0.01)
            ui.drain_events()
        finally:
            m.context_item_from_file = old_context_item_from_file

        assert ui.overlay_title == "/read"
        assert ui.overlay_lines == ["attached: /tmp/context.txt"]
        assert conv["context_items"][-1]["path"] == "/tmp/context.txt"

        old_default_vector_index = m.default_vector_index
        old_latest_evidence_store_for_index = m.latest_evidence_store_for_index
        old_build_evidence_store_from_index = m.build_evidence_store_from_index
        old_query_evidence_store = m.query_evidence_store
        old_format_evidence_query_report = m.format_evidence_query_report
        try:
            m.default_vector_index = lambda conv_arg, project_scope=None: {"id": "idx"}
            m.latest_evidence_store_for_index = lambda index, fresh_only=True: {"id": "store", "index": index["id"]}
            m.build_evidence_store_from_index = lambda index, write=False, **_kwargs: {"id": "built-store", "index": index["id"]}
            m.query_evidence_store = lambda store, query, **_kwargs: {"store": store, "query": query}
            m.format_evidence_query_report = lambda report: f"evidence query: {report['query']}"
            ui.handle_command("/evidence-query orchard")
            deadline = time.monotonic() + 2
            while ui.report_running and time.monotonic() < deadline:
                ui.drain_events()
                time.sleep(0.01)
            ui.drain_events()
        finally:
            m.default_vector_index = old_default_vector_index
            m.latest_evidence_store_for_index = old_latest_evidence_store_for_index
            m.build_evidence_store_from_index = old_build_evidence_store_from_index
            m.query_evidence_store = old_query_evidence_store
            m.format_evidence_query_report = old_format_evidence_query_report

        assert ui.overlay_title == "/evidence-query"
        assert ui.overlay_lines == ["evidence query: orchard"]

        old_latest_vector_store = m.latest_vector_store
        old_query_vector_store = m.query_vector_store
        old_format_vector_query_report = m.format_vector_query_report
        try:
            m.latest_vector_store = lambda: {"id": "vector-store"}
            m.query_vector_store = lambda store, query, limit=None, rerank=False, **_kwargs: {
                "store": store,
                "query": query,
                "rerank": rerank,
                "rows": [],
            }
            m.format_vector_query_report = lambda report: f"vector query: {report['query']} rerank={report['rerank']}"
            ui.handle_command("/vector-query --rerank orchard")
            deadline = time.monotonic() + 2
            while ui.report_running and time.monotonic() < deadline:
                ui.drain_events()
                time.sleep(0.01)
            ui.drain_events()
        finally:
            m.latest_vector_store = old_latest_vector_store
            m.query_vector_store = old_query_vector_store
            m.format_vector_query_report = old_format_vector_query_report

        assert ui.overlay_title == "/vector-query"
        assert ui.overlay_lines == ["vector query: orchard rerank=True"]

        old_stop_model_service = m.stop_model_service
        try:
            m.stop_model_service = lambda selector: f"stopped model route: {selector}"
            ui.handle_command("/model-stop qwen35-2b-worker")
            deadline = time.monotonic() + 2
            while ui.report_running and time.monotonic() < deadline:
                ui.drain_events()
                time.sleep(0.01)
            ui.drain_events()
        finally:
            m.stop_model_service = old_stop_model_service

        assert ui.overlay_title == "/model-stop"
        assert ui.overlay_lines == ["stopped model route: qwen35-2b-worker"]

        old_format_task_candidates = m.format_task_candidates_from_chat
        try:
            m.format_task_candidates_from_chat = lambda conv_arg, query="": f"tasks query: {query.strip()}"
            ui.handle_command("/tasks tomorrow")
            deadline = time.monotonic() + 2
            while ui.report_running and time.monotonic() < deadline:
                ui.drain_events()
                time.sleep(0.01)
            ui.drain_events()
        finally:
            m.format_task_candidates_from_chat = old_format_task_candidates

        assert ui.overlay_title == "/tasks"
        assert ui.overlay_lines == ["tasks query: tomorrow"]
        assert ui.messages == []
        assert conv["messages"] == saved_before["messages"]
        saved_after = json.loads(m.conversation_path(conv["id"]).read_text(encoding="utf-8"))
        assert saved_after["messages"] == saved_before["messages"]


def test_tui_report_command_does_not_block_render_thread(m):
    with isolated_state():
        conv = m.new_conversation("Async report")
        conv["id"] = "async-report"
        write_conversation(m, conv)

        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.messages = []
        ui.scroll = 0
        ui.dirty = False
        ui.status = "ready"
        ui.generating = False
        ui.maintaining = False
        ui.report_running = 0
        ui.report_status = ""
        ui.report_token = 0
        ui.active_report_token = 0
        ui.overlay_title = None
        ui.overlay_lines = None
        ui.overlay_scroll = 0
        ui.events = m.collections.deque()
        ui.events_lock = threading.Lock()

        started = threading.Event()
        release = threading.Event()
        old_format_status = m.format_status
        try:
            def slow_status(_conv=None):
                started.set()
                assert release.wait(2)
                return "identity: Motoko\nmodel status source: test"

            m.format_status = slow_status
            ui.handle_command("/status")

            assert ui.report_running == 1
            assert ui.report_status == "/status"
            assert ui.overlay_title is None
            assert ui.overlay_lines is None
            assert started.wait(1)

            release.set()
            deadline = time.monotonic() + 2
            while ui.report_running and time.monotonic() < deadline:
                ui.drain_events()
                time.sleep(0.01)
            ui.drain_events()
            assert ui.report_running == 0
            assert ui.overlay_lines == ["identity: Motoko", "model status source: test"]
        finally:
            release.set()
            m.format_status = old_format_status


def test_tui_event_drain_is_bounded_and_coalesces_progress(m):
    ui = object.__new__(m.MotokoTui)
    ui.events = m.collections.deque()
    ui.events_lock = threading.Lock()
    ui.messages = []
    ui.scroll = 0
    ui.dirty = False
    ui.transcript_dirty = False
    ui.event_batch_limit = 2
    ui.event_drain_budget_seconds = 10.0
    ui.cwd_indexing = False
    ui.study_running = False
    ui.study_status = "study: idle"
    ui.study_phase_started = time.monotonic()
    ui.study_phase_updated = ui.study_phase_started

    for idx in range(10):
        ui.put_event(("study_phase", f"study: evidence-store {idx}"))
    assert len(ui.events) == 1
    assert ui.events[0] == ("study_phase", "study: evidence-store 9")

    for idx in range(5):
        ui.put_event(("system_note", f"note {idx}"))
    ui.drain_events()
    assert len(ui.messages) == 1
    assert ui.messages[0]["content"] == "note 0"
    assert len(ui.events) == 4
    assert ui.dirty is True


def test_tui_input_batching_and_display_cache_skip_hot_work(m):
    read_fd, write_fd = os.pipe()
    try:
        ui = object.__new__(m.MotokoTui)
        ui.stdin_fd = read_fd
        ui.input_batch_limit = 4
        keys = []
        ui.handle_terminal_key = lambda key: keys.append(key)
        os.write(write_fd, b"abc")
        ui.drain_pending_input()
        assert keys == ["a", "b", "c"]
    finally:
        os.close(read_fd)
        os.close(write_fd)

    old_model_badge = m.model_badge
    old_assistant_color = m.assistant_color
    calls = {"model_badge": 0, "assistant_color": 0}
    try:
        def counted_model_badge():
            calls["model_badge"] += 1
            return "badge"

        def counted_assistant_color():
            calls["assistant_color"] += 1
            return "cyan"

        m.model_badge = counted_model_badge
        m.assistant_color = counted_assistant_color
        ui = object.__new__(m.MotokoTui)
        ui.display_cache_expires = 0.0
        ui.display_cache_seconds = 0.0
        ui.cached_model_badge = ""
        ui.cached_assistant_color = "purple"
        assert ui.display_model_badge() == "badge"
        ui.display_cache_expires = 0.0
        assert ui.display_model_badge() == "badge"
        assert ui.display_assistant_color() == "cyan"
        ui.display_cache_expires = 0.0
        assert ui.display_assistant_color() == "cyan"
        assert calls == {"model_badge": 1, "assistant_color": 1}
    finally:
        m.model_badge = old_model_badge
        m.assistant_color = old_assistant_color

    old_list_indexes = m.list_indexes
    calls = {"list_indexes": 0}
    try:
        def counted_list_indexes():
            calls["list_indexes"] += 1
            return [{"id": "idx-1", "root": "/tmp/project", "freshness": "fresh"}]

        m.list_indexes = counted_list_indexes
        ui = object.__new__(m.MotokoTui)
        ui.input_buffer = "/attach-index "
        ui.cursor = len(ui.input_buffer)
        ui.dropdown_cache_key = None
        ui.dropdown_cache_options = []
        ui.dropdown_cache_expires = 0.0
        ui.dropdown_cache_seconds = 60.0

        assert ui.dropdown_options()[0]["value"] == "idx-1"
        assert ui.dropdown_options()[0]["value"] == "idx-1"
        assert calls["list_indexes"] == 1

        ui.input_buffer = "/index-repair "
        ui.cursor = len(ui.input_buffer)
        assert ui.dropdown_options()[0]["value"] == "idx-1"
        assert calls["list_indexes"] == 2
    finally:
        m.list_indexes = old_list_indexes

    class ExplodingMessages(list):
        def __iter__(self):
            raise AssertionError("sync_transcript should skip unchanged transcripts")

    ui = object.__new__(m.MotokoTui)
    ui.transcript_dirty = False
    ui.messages = ExplodingMessages([{"role": "user", "content": "old"}])
    ui.sync_transcript(80, 24)


def test_tui_latency_probe_command_contract(m):
    old_probe = m.run_tui_catalog_latency_probe
    calls = []
    try:
        def passing_probe(**kwargs):
            calls.append(kwargs)
            return {
                "schema": "motoko-tui-catalog-latency-probe-v2",
                "status": "pass",
                "phase": "bg-light: catalog-meta(cpu)",
                "workload": "synthetic-events",
                "event_pressure": 33,
                "probe_text": "ZQJX",
                "input_char_count": 4,
                "stream_seconds": 0.0,
                "stream_interval_ms": 50.0,
                "phase_visible_before_input": True,
                "input_seen_while_catalog_active": True,
                "input_before_events": True,
                "remaining_events_before_input_drain": 12,
                "latency_ms": 0.12,
                "visible_latency_ms": 0.15,
                "visible_latency_p95_ms": 0.13,
                "visible_latencies_ms": [0.1, 0.11, 0.13, 0.15],
                "all_input_visible": True,
                "latency_threshold_ms": 200,
                "catalog_worker_status": "not-run",
                "catalog_worker_elapsed_ms": None,
                "catalog_worker_error": "",
                "owner_error": "",
                "reader_error": "",
            }

        m.run_tui_catalog_latency_probe = passing_probe
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert m.main(["tui-latency-probe", "--json"]) == 0
        assert calls[-1] == {
            "live_catalog": False,
            "background_step": False,
            "stream_seconds": 0.0,
            "stream_interval_ms": 50.0,
        }
        report = json.loads(buf.getvalue())
        assert report["schema"] == "motoko-tui-catalog-latency-probe-v2"
        assert report["status"] == "pass"
        assert report["phase"] == "bg-light: catalog-meta(cpu)"
        assert report["phase_visible_before_input"] is True
        assert report["input_seen_while_catalog_active"] is True

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert m.main(["tui-latency-probe"]) == 0
        assert "TUI catalog latency probe:" in buf.getvalue()
        assert "status: pass" in buf.getvalue()
        assert "input while catalog active: True" in buf.getvalue()
        assert "visible chars: 4 all_visible=True" in buf.getvalue()
        assert "catalog worker: not-run" in buf.getvalue()

        with contextlib.redirect_stdout(io.StringIO()):
            assert m.main(["tui-latency-probe", "--live-catalog", "--stream-seconds", "3", "--stream-interval-ms", "25"]) == 0
        assert calls[-1] == {
            "live_catalog": True,
            "background_step": False,
            "stream_seconds": 3.0,
            "stream_interval_ms": 25.0,
        }

        with contextlib.redirect_stdout(io.StringIO()):
            assert m.main(["tui-latency-probe", "--background-step"]) == 0
        assert calls[-1] == {
            "live_catalog": False,
            "background_step": True,
            "stream_seconds": 0.0,
            "stream_interval_ms": 50.0,
        }

        m.run_tui_catalog_latency_probe = lambda **_kwargs: {
            "schema": "motoko-tui-catalog-latency-probe-v2",
            "status": "fail",
            "phase": "bg-light: catalog-meta(cpu)",
            "workload": "synthetic-events",
            "event_pressure": 33,
            "probe_text": "ZQJX",
            "input_char_count": 4,
            "stream_seconds": 0.0,
            "stream_interval_ms": 50.0,
            "phase_visible_before_input": False,
            "input_seen_while_catalog_active": False,
            "input_before_events": False,
            "remaining_events_before_input_drain": None,
            "latency_ms": None,
            "visible_latency_ms": None,
            "visible_latency_p95_ms": None,
            "visible_latencies_ms": [],
            "all_input_visible": False,
            "latency_threshold_ms": 200,
            "catalog_worker_status": "failed",
            "catalog_worker_elapsed_ms": 1.0,
            "catalog_worker_error": "test error",
            "owner_error": "test error",
            "reader_error": "test error",
        }
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                m.main(["tui-latency-probe", "--json"])
            raise AssertionError("failing TUI latency probe should exit non-zero")
        except SystemExit as exc:
            assert exc.code == 1
    finally:
        m.run_tui_catalog_latency_probe = old_probe


def test_tui_input_echo_does_not_drop_transcript_work(m):
    ui = object.__new__(m.MotokoTui)
    ui.overlay_lines = None
    ui.dirty = True
    ui.transcript_dirty = True
    ui.last_render = 0.0
    ui.terminal_size = lambda: os.terminal_size((80, 24))
    frames = []
    ui.bottom_area_frame = lambda width, height: (["prompt"], 0, 2)
    ui.draw_bottom_area = lambda width, height, frame=None, **_kwargs: frames.append((width, height, frame))
    ui.render_input_echo()
    assert frames == [(79, 24, (["prompt"], 0, 2))]
    assert ui.transcript_dirty is True
    assert ui.dirty is True

    ui.transcript_dirty = False
    ui.dirty = True
    ui.render_input_echo()
    assert ui.dirty is False


def test_tui_owner_loop_paints_input_before_background_events(m):
    ui = object.__new__(m.MotokoTui)
    ui.running = True
    ui.dirty = False
    ui.generating = False
    ui.maintaining = False
    ui.study_running = True
    ui.report_running = 0
    ui.foreground_running = 0
    ui.last_render = time.monotonic()
    events = []
    input_calls = {"count": 0}

    def fake_handle_ready_input(timeout=0.0):
        input_calls["count"] += 1
        if input_calls["count"] == 1:
            ui.dirty = True
            events.append("input")
            return True
        return False

    def fake_drain_events():
        events.append("drain")
        ui.running = False

    ui.render = lambda force=False: events.append("initial-render" if force else "render")
    ui.start_startup_discovery = lambda: None
    ui.start_study_loop = lambda: None
    ui.pending_prompts = m.collections.deque()
    ui.resume_maintenance_on_start = False
    ui.handle_ready_input = fake_handle_ready_input
    ui.render_input_echo = lambda: events.append("echo")
    ui.drain_events = fake_drain_events
    ui.drain_terminal_flags = lambda: None
    ui.kv_notice_active = lambda _now=None: False
    ui.run_terminal_owner_loop()
    assert events[:4] == ["initial-render", "input", "echo", "drain"]


def test_background_study_uses_subprocess_for_evidence_refresh(m):
    old_candidates = m.evidence_refresh_candidates
    old_subprocess_refresh = m.refresh_evidence_stores_subprocess
    old_inprocess_refresh = m.refresh_evidence_stores
    old_catalog_helper = m.write_context_catalog_subprocess
    old_env = {
        key: os.environ.get(key)
        for key in (
            "MOTOKO_BACKGROUND_EVIDENCE_REFRESH",
            "MOTOKO_BACKGROUND_EVIDENCE_REFRESH_LIMIT",
            "MOTOKO_BACKGROUND_EVIDENCE_SUBPROCESS",
            "MOTOKO_BACKGROUND_DEEP_CATALOG",
            "MOTOKO_BACKGROUND_REFRESH_CATALOG_AFTER_CHANGE",
            "MOTOKO_BACKGROUND_INDEX_ENRICH",
            "MOTOKO_BACKGROUND_INDEX_CLEANUP",
            "MOTOKO_BACKGROUND_INDEX_REPAIR",
            "MOTOKO_BACKGROUND_VECTOR_REFRESH",
            "MOTOKO_BACKGROUND_PROFILE",
        )
    }
    try:
        os.environ["MOTOKO_BACKGROUND_EVIDENCE_REFRESH"] = "1"
        os.environ["MOTOKO_BACKGROUND_EVIDENCE_REFRESH_LIMIT"] = "1"
        os.environ["MOTOKO_BACKGROUND_EVIDENCE_SUBPROCESS"] = "1"
        os.environ["MOTOKO_BACKGROUND_DEEP_CATALOG"] = "0"
        os.environ["MOTOKO_BACKGROUND_REFRESH_CATALOG_AFTER_CHANGE"] = "0"
        os.environ["MOTOKO_BACKGROUND_INDEX_ENRICH"] = "0"
        os.environ["MOTOKO_BACKGROUND_INDEX_CLEANUP"] = "0"
        os.environ["MOTOKO_BACKGROUND_INDEX_REPAIR"] = "0"
        os.environ["MOTOKO_BACKGROUND_VECTOR_REFRESH"] = "0"
        os.environ["MOTOKO_BACKGROUND_PROFILE"] = "0"
        calls = []
        catalog_calls = []

        def fake_candidates(*_args, **_kwargs):
            return [({"id": "idx-evidence", "name": "docs", "root": "/tmp/docs"}, "missing")]

        def fake_subprocess_refresh(**kwargs):
            calls.append(kwargs)
            return {
                "schema": "evidence-refresh-v1",
                "created": "2026-06-21T00:00:00+00:00",
                "limit": 1,
                "built": 1,
                "status": "built",
                "items": [{"status": "built", "index": "idx-evidence", "store_id": "store-1"}],
            }

        def forbidden_inprocess_refresh(**_kwargs):
            raise AssertionError("background study should not run evidence refresh in the TUI process")

        def fake_catalog_helper(*, deep_artifacts=True, timeout=120.0, cancel_event=None):
            catalog_calls.append((deep_artifacts, timeout, cancel_event is not None))
            catalog = {
                "updated": m.now(),
                "artifact_freshness": "metadata",
                "memory_count": 0,
                "indexes": [],
                "topics": [],
                "dossiers": [],
            }
            m.atomic_write(m.context_catalog_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            return catalog

        m.evidence_refresh_candidates = fake_candidates
        m.refresh_evidence_stores_subprocess = fake_subprocess_refresh
        m.refresh_evidence_stores = forbidden_inprocess_refresh
        m.write_context_catalog_subprocess = fake_catalog_helper
        with isolated_state():
            conv = m.new_conversation("Evidence subprocess")
            phases = []
            notes = m.background_study_step(
                conv,
                phase_callback=phases.append,
                cancel_event=threading.Event(),
            )
            state = m.read_study_state()
        assert calls
        assert calls[0]["limit"] == 1
        assert len(catalog_calls) == 1
        assert catalog_calls[0][0] is False
        assert catalog_calls[0][2] is True
        assert phases.count("bg-light: catalog-meta(cpu)") == 1
        assert state.get("catalog_refresh_deferred") is True
        assert any("evidence store(s) refreshed: 1" in note for note in notes)
    finally:
        m.evidence_refresh_candidates = old_candidates
        m.refresh_evidence_stores_subprocess = old_subprocess_refresh
        m.refresh_evidence_stores = old_inprocess_refresh
        m.write_context_catalog_subprocess = old_catalog_helper
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_tui_prompt_is_saved_before_context_preparation(m):
    with isolated_state():
        conv = m.new_conversation("Immediate prompt")
        conv["id"] = "immediate-prompt"
        write_conversation(m, conv)

        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.messages = []
        ui.scroll = 0
        ui.dirty = False
        ui.status = "ready"
        ui.generating = False
        ui.answer_phase = ""
        ui.answer_entry = None
        ui.events = m.collections.deque()
        ui.events_lock = threading.Lock()
        ui.pending_prompts = m.collections.deque()
        ui.start_maintenance = lambda *args, **kwargs: None

        build_started = threading.Event()
        release_build = threading.Event()
        old_build_messages = m.build_messages
        old_call_model = m.call_model_with_callback
        try:
            def slow_build_messages(conv_arg, query="", **_kwargs):
                build_started.set()
                assert release_build.wait(2)
                return [{"role": "system", "content": "prompt"}] + conv_arg.get("messages", []), []

            def fake_call_model(messages, *, temperature=0.7, on_token=None, route=None, cancel_event=None, **_kwargs):
                if on_token:
                    on_token("ok")
                return "ok"

            m.build_messages = slow_build_messages
            m.call_model_with_callback = fake_call_model

            ui.start_generation("slow context setup")

            assert any(
                row.get("role") == "user" and row.get("content") == "slow context setup"
                for row in ui.messages
            )
            saved = json.loads(m.conversation_path(conv["id"]).read_text(encoding="utf-8"))
            assert [{"role": row["role"], "content": row["content"]} for row in saved["messages"]] == [{"role": "user", "content": "slow context setup"}]
            assert ui.generating
            assert ui.answer_phase == "preparing"
            assert build_started.wait(1)

            release_build.set()
            deadline = time.monotonic() + 2
            while ui.generating and time.monotonic() < deadline:
                ui.drain_events()
                time.sleep(0.01)
            ui.drain_events()
            assert not ui.generating
            assert conv["messages"][-1]["role"] == "assistant"
            assert conv["messages"][-1]["content"] == "ok"
            assert conv["messages"][-1]["message_id"]
        finally:
            release_build.set()
            m.build_messages = old_build_messages
            m.call_model_with_callback = old_call_model


def test_tui_queued_prompt_is_durable_and_history_seeded(m):
    with isolated_state():
        conv = m.new_conversation("Queued prompt")
        conv["id"] = "queued-prompt"
        write_conversation(m, conv)

        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.messages = []
        ui.scroll = 0
        ui.dirty = False
        ui.status = "ready"
        ui.pending_prompts = m.collections.deque()

        ui.queue_prompt("queued behind active work", "prompt queued")

        saved = json.loads(m.conversation_path(conv["id"]).read_text(encoding="utf-8"))
        assert saved["queued_prompts"][0]["content"] == "queued behind active work"
        assert ui.pending_prompts[0] == "queued behind active work"
        assert any(row.get("role") == "queued" for row in ui.messages)

        history = m.MotokoTui.seed_input_history(ui, saved)
        assert history[-1] == "queued behind active work"

        popped = ui.pop_next_queued_prompt()
        assert popped == "queued behind active work"
        saved_after = json.loads(m.conversation_path(conv["id"]).read_text(encoding="utf-8"))
        assert saved_after.get("queued_prompts") == []


def test_tui_stop_during_preparing_cancels_before_model_call(m):
    with isolated_state():
        conv = m.new_conversation("Stop preparing")
        conv["id"] = "stop-preparing"
        write_conversation(m, conv)

        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.messages = []
        ui.scroll = 0
        ui.dirty = False
        ui.status = "ready"
        ui.generating = False
        ui.answer_phase = ""
        ui.answer_entry = None
        ui.events = m.collections.deque()
        ui.events_lock = threading.Lock()
        ui.pending_prompts = m.collections.deque(["queued two", "queued three"])
        ui.start_maintenance = lambda *args, **kwargs: None

        build_started = threading.Event()
        release_build = threading.Event()
        model_called = threading.Event()
        old_build_messages = m.build_messages
        old_call_model = m.call_model_with_callback
        try:
            def slow_build_messages(conv_arg, query="", **_kwargs):
                build_started.set()
                assert release_build.wait(2)
                return [{"role": "system", "content": "prompt"}] + conv_arg.get("messages", []), []

            def fail_call_model(*args, **kwargs):
                model_called.set()
                raise AssertionError("model should not be called after /stop during preparation")

            m.build_messages = slow_build_messages
            m.call_model_with_callback = fail_call_model

            ui.start_generation("stop while preparing")
            assert build_started.wait(1)
            ui.handle_command("/stop")
            assert ui.cancel_event.is_set()
            assert not ui.pending_prompts
            assert any("discarded 2 queued prompt" in row.get("content", "") for row in ui.messages)

            release_build.set()
            deadline = time.monotonic() + 2
            while ui.generating and time.monotonic() < deadline:
                ui.drain_events()
                time.sleep(0.01)
            ui.drain_events()
            assert not ui.generating
            assert not model_called.is_set()
        finally:
            release_build.set()
            m.build_messages = old_build_messages
            m.call_model_with_callback = old_call_model


def test_tui_clear_queue_discards_pending_prompts(m):
    ui = object.__new__(m.MotokoTui)
    ui.messages = []
    ui.scroll = 0
    ui.dirty = False
    ui.status = "ready"
    ui.generating = False
    ui.pending_prompts = m.collections.deque(["one", "two"])

    ui.handle_command("/clear-queue")

    assert not ui.pending_prompts
    assert ui.status == "discarded 2 queued prompt(s)"
    assert ui.messages[-1]["content"] == "discarded 2 queued prompt(s)"


def test_tui_blocking_command_records_foreground_job(m):
    with isolated_state():
        conv = m.new_conversation("Foreground")
        conv["id"] = "foreground"
        write_conversation(m, conv)

        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.messages = []
        ui.scroll = 0
        ui.dirty = False
        ui.status = "ready"
        ui.generating = False
        ui.maintaining = False
        ui.study_running = False
        ui.cwd_indexing = False
        ui.report_running = 0
        ui.report_status = ""
        ui.foreground_running = 0
        ui.foreground_status = ""
        ui.foreground_token = 0
        ui.active_foreground_token = 0
        ui.pending_prompts = m.collections.deque()
        ui.overlay_lines = None
        ui.events = m.collections.deque()
        ui.events_lock = threading.Lock()
        ui.jobs = m.JobSupervisor(id_factory=lambda: "foreground-job")
        started_prompts = []
        ui.start_generation = started_prompts.append

        started = threading.Event()
        release = threading.Event()

        def slow_foreground(cancel_event=None, phase_callback=None):
            started.set()
            if phase_callback is not None:
                phase_callback("bg-heavy: vectorizing(model) test")
            assert release.wait(2)
            return "study done"

        ui.run_blocking_command("Studying context...", slow_foreground)
        assert ui.foreground_running == 1
        assert started.wait(1)
        ui.drain_events()
        assert ui.foreground_status == "bg-heavy: vectorizing(model) test"

        ui.submit_text("queued behind foreground")
        assert list(ui.pending_prompts) == ["queued behind foreground"]

        release.set()
        deadline = time.monotonic() + 2
        while ui.foreground_running and time.monotonic() < deadline:
            ui.drain_events()
            time.sleep(0.01)
        ui.drain_events()

        rows = ui.jobs.snapshots(include_done=True)
        assert rows[0]["kind"] == "foreground"
        assert rows[0]["lane"] == "cpu"
        assert rows[0]["status"] == m.JOB_STATUS_COMPLETED
        assert rows[0]["label"] == "Studying context..."
        assert any(row.get("content") == "study done" for row in ui.messages)
        assert started_prompts == ["queued behind foreground"]


def test_cli_heavy_commands_pass_cancel_events(m):
    seen = {}
    old_build_document_index = m.build_document_index
    old_refresh_vector_stores = m.refresh_vector_stores
    old_refresh_evidence_stores = m.refresh_evidence_stores
    old_cleanup_superseded_stale_indexes = m.cleanup_superseded_stale_indexes
    old_source_lifecycle_report_for_index = m.source_lifecycle_report_for_index
    old_run_background_now_text = m.run_background_now_text
    old_upgrade_index_artifacts = m.upgrade_index_artifacts
    old_repair_index_artifacts = m.repair_index_artifacts
    old_refresh_profile_dossier = m.refresh_profile_dossier
    old_study_query = m.study_query
    old_load_conversation = m.load_conversation
    old_load_index = m.load_index

    def fake_build_document_index(path, pattern, name=None, max_derived_bytes=None, *, cancel_event=None):
        seen["index"] = cancel_event
        return {"id": "idx", "name": name or "docs", "root": path, "glob": pattern}

    def fake_refresh_vector_stores(**kwargs):
        seen["vector_refresh"] = kwargs.get("cancel_event")
        return {
            "status": "no-build",
            "built": 0,
            "method": kwargs.get("method", ""),
            "created": "2026-05-31T00:00:00+00:00",
            "items": [],
        }

    def fake_refresh_evidence_stores(**kwargs):
        seen["evidence_refresh"] = kwargs.get("cancel_event")
        return {"status": "no-build", "built": 0, "created": "2026-05-31T00:00:00+00:00", "items": []}

    def fake_cleanup_superseded_stale_indexes(*, limit=1, dry_run=False, cancel_event=None):
        seen["index_cleanup"] = cancel_event
        return {
            "schema": m.INDEX_CLEANUP_SCHEMA_VERSION,
            "created": "2026-05-31T00:00:00+00:00",
            "dry_run": dry_run,
            "candidate_count": 0,
            "selected_count": 0,
            "materialized": [],
            "deleted": [],
            "blocked": [],
        }

    def fake_source_lifecycle_report_for_index(index, *, apply=False, yes=False, cancel_event=None):
        seen["source_lifecycle"] = cancel_event
        return {
            "schema": "source-lifecycle-report-v1",
            "created": "2026-05-31T00:00:00+00:00",
            "dry_run": not apply,
            "index": {"id": index.get("id", "")},
            "replacement": {},
            "plan": {"apply_status": "no-op", "apply_reason": "test"},
            "source_lifecycle": [],
        }

    def fake_run_background_now_text(conv, **kwargs):
        seen["bg_now"] = kwargs.get("cancel_event")
        return "bg-now ok"

    def fake_upgrade_index_artifacts(index, *, cancel_event=None):
        seen["index_upgrade"] = cancel_event
        return index, False, "upgrade ok"

    def fake_repair_index_artifacts(index, *, limit=None, phase_callback=None, cancel_event=None):
        seen["index_repair"] = cancel_event
        return index, False, "repair ok"

    def fake_refresh_profile_dossier(*, cancel_event=None):
        seen["profile_refresh"] = cancel_event
        return {"updated": "2026-05-31T00:00:00+00:00"}

    def fake_study_query(conv, query, *, focus=None, cancel_event=None):
        seen["study"] = cancel_event
        return "study ok"

    try:
        m.build_document_index = fake_build_document_index
        m.refresh_vector_stores = fake_refresh_vector_stores
        m.refresh_evidence_stores = fake_refresh_evidence_stores
        m.cleanup_superseded_stale_indexes = fake_cleanup_superseded_stale_indexes
        m.source_lifecycle_report_for_index = fake_source_lifecycle_report_for_index
        m.run_background_now_text = fake_run_background_now_text
        m.upgrade_index_artifacts = fake_upgrade_index_artifacts
        m.repair_index_artifacts = fake_repair_index_artifacts
        m.refresh_profile_dossier = fake_refresh_profile_dossier
        m.study_query = fake_study_query
        m.load_conversation = lambda _selector: {"id": "conv", "title": "Conversation", "messages": []}
        m.load_index = lambda _selector=None: {"id": "idx", "name": "docs", "root": "/tmp/docs"}
        with contextlib.redirect_stdout(io.StringIO()):
            m.command_index(
                m.argparse.Namespace(
                    plan=False,
                    path="/tmp/docs",
                    glob=m.AUTO_INDEX_GLOB,
                    name="docs",
                    max_derived_bytes=None,
                )
            )
            m.command_vector_refresh(
                m.argparse.Namespace(
                    index=None,
                    force=False,
                    limit=1,
                    method=m.EMBEDDING_VECTOR_METHOD,
                    max_chunks=None,
                    json=False,
                )
            )
            m.command_evidence_refresh(
                m.argparse.Namespace(
                    index=None,
                    force=False,
                    limit=1,
                    json=False,
                )
            )
            m.command_index_cleanup(
                m.argparse.Namespace(
                    limit=1,
                    yes=False,
                    json=False,
                )
            )
            m.command_source_lifecycle(
                m.argparse.Namespace(
                    index=None,
                    apply=False,
                    yes=False,
                    json=False,
                )
            )
            m.command_index_upgrade(
                m.argparse.Namespace(
                    all=False,
                    limit=None,
                    index=None,
                )
            )
            m.command_index_repair(
                m.argparse.Namespace(
                    all=False,
                    limit=1,
                    index=None,
                )
            )
            m.command_profile(
                m.argparse.Namespace(
                    profile_command="refresh",
                )
            )
            m.command_bg_now(
                m.argparse.Namespace(
                    conversation=None,
                    no_cwd=True,
                )
            )
            m.command_study(
                m.argparse.Namespace(
                    query=["find", "context"],
                    focus=None,
                    conversation="conv",
                    title=None,
                )
            )
    finally:
        m.build_document_index = old_build_document_index
        m.refresh_vector_stores = old_refresh_vector_stores
        m.refresh_evidence_stores = old_refresh_evidence_stores
        m.cleanup_superseded_stale_indexes = old_cleanup_superseded_stale_indexes
        m.source_lifecycle_report_for_index = old_source_lifecycle_report_for_index
        m.run_background_now_text = old_run_background_now_text
        m.upgrade_index_artifacts = old_upgrade_index_artifacts
        m.repair_index_artifacts = old_repair_index_artifacts
        m.refresh_profile_dossier = old_refresh_profile_dossier
        m.study_query = old_study_query
        m.load_conversation = old_load_conversation
        m.load_index = old_load_index

    assert isinstance(seen["index"], threading.Event)
    assert isinstance(seen["vector_refresh"], threading.Event)
    assert isinstance(seen["evidence_refresh"], threading.Event)
    assert isinstance(seen["index_cleanup"], threading.Event)
    assert isinstance(seen["source_lifecycle"], threading.Event)
    assert isinstance(seen["index_upgrade"], threading.Event)
    assert isinstance(seen["index_repair"], threading.Event)
    assert isinstance(seen["profile_refresh"], threading.Event)
    assert isinstance(seen["bg_now"], threading.Event)
    assert isinstance(seen["study"], threading.Event)


def test_tui_stop_interrupts_without_closing_buffered_io(m):
    class Closeable:
        def __init__(self):
            self.closed = False
            self.cancelled = False

        def request_cancel(self):
            self.cancelled = True

        def close(self):
            self.closed = True

    response = Closeable()
    connection = Closeable()
    ui = object.__new__(m.MotokoTui)
    ui.messages = []
    ui.scroll = 0
    ui.dirty = False
    ui.status = "ready"
    ui.generating = True
    ui.pending_prompts = m.collections.deque()
    ui.cancel_event = threading.Event()
    ui.active_model_lock = threading.Lock()
    ui.active_model_response = response
    ui.active_model_connection = connection

    ui.handle_command("/stop")

    assert ui.cancel_event.is_set()
    assert not response.closed
    assert not connection.closed
    assert connection.cancelled
    assert ui.answer_phase == "stopping"
    assert ui.messages[-1]["content"] == "stopping current answer"


def test_tui_ctrl_c_stops_active_answer_without_exiting(m):
    with isolated_state():
        conv = m.new_conversation("Interrupt")
        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.messages = []
        ui.scroll = 0
        ui.dirty = False
        ui.status = "ready"
        ui.running = True
        ui.generating = True
        ui.pending_prompts = m.collections.deque(["queued followup"])
        ui.cancel_event = threading.Event()
        ui.active_model_lock = threading.Lock()
        ui.active_model_response = None
        ui.active_model_connection = None

        ui.handle_key("\x03")

        assert ui.running
        assert ui.cancel_event.is_set()
        assert not ui.pending_prompts
        assert ui.answer_phase == "stopping"
        assert "discarded 1 queued prompt" in ui.messages[-1]["content"]


def test_response_feedback_is_private_and_does_not_pollute_conversation(m):
    with isolated_state():
        conv = m.new_conversation("Feedback")
        conv["id"] = "feedback"
        conv["messages"] = [
            {"role": "user", "content": "What should I do tomorrow?"},
            {"role": "assistant", "content": "You should review the logbook."},
        ]
        conv["last_sources"] = [
            {
                "kind": "chunk",
                "index": "idx",
                "path": "/tmp/sample-journal.org",
                "chunk": 1,
                "retrieval": "hybrid",
                "retrieval_methods": ["lexical", "vector"],
                "hybrid_score": 123,
                "rerank_score": 0.8,
            }
        ]
        write_conversation(m, conv)
        saved_before = json.loads(m.conversation_path(conv["id"]).read_text(encoding="utf-8"))

        row = m.record_response_feedback(conv, "down", "It missed the scheduled item.")

        assert row["schema"] == m.RESPONSE_FEEDBACK_SCHEMA_VERSION
        assert row["rating"] == "down"
        assert row["realm"] == m.identity_realm()
        assert "scheduled item" in row["note"]
        assert row["sources"][0]["retrieval_methods"] == ["lexical", "vector"]
        saved_after = json.loads(m.conversation_path(conv["id"]).read_text(encoding="utf-8"))
        assert saved_after["messages"] == saved_before["messages"]
        feedback_rows = [
            json.loads(line)
            for line in m.response_feedback_path().read_text(encoding="utf-8").splitlines()
        ]
        assert feedback_rows[-1]["id"] == row["id"]


def test_feedback_eval_exports_private_retrieval_fixtures(m):
    with isolated_state():
        conv = m.new_conversation("Feedback eval")
        conv["id"] = "feedback-eval-conv"
        conv["messages"] = [
            {"role": "user", "content": "summarize sample-journal.org"},
            {"role": "assistant", "content": "A weak answer."},
        ]
        conv["last_sources"] = [
            {
                "kind": "chunk",
                "index": "idx",
                "path": "/tmp/sample-journal.org",
                "chunk": 1,
                "evidence_id": "ev-abc",
                "evidence_kind": "org_day",
                "evidence_date": "2026-05-19",
                "evidence_score": 4000,
            }
        ]
        row = m.record_response_feedback(conv, "down", "Wrong source and stale summary.")
        report = m.run_feedback_eval()
        assert report["schema"] == m.FEEDBACK_EVAL_SCHEMA_VERSION
        assert report["fixture_count"] == 1
        fixture = report["fixtures"][0]
        assert fixture["id"] == row["id"]
        assert fixture["quality_status"] == "needs-review"
        assert "ranking" in fixture["focus"] or "staleness" in fixture["focus"]
        assert fixture["source_evidence_count"] == 1
        text = m.format_feedback_eval_report(report)
        assert "feedback eval:" in text
        assert "Wrong source" in text
        path = m.save_feedback_eval_report(report)
        assert path.exists()


def test_retrieval_eval_replays_private_feedback_fixtures(m):
    with isolated_state() as tmp:
        docs = tmp / "sample_notes"
        docs.mkdir()
        path = docs / "sample-journal.org"
        content = "* [2026-05-23 Sat 00:36]\n** log\nFeedback replay source.\n"
        path.write_text(content, encoding="utf-8")
        index = {
            "id": "feedback-retrieval-index",
            "name": "sample_notes",
            "root": str(docs),
            "created": "2026-05-24T00:00:00+00:00",
            "files": [
                {
                    "path": str(path),
                    "source_fingerprint": m.source_fingerprint(path),
                    "summary": "Daily logbook entries.",
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "Feedback replay notes.",
                            "content": content,
                            "content_sha256": m.sha256_hex(content.encode("utf-8")),
                            "content_bytes": len(content.encode("utf-8")),
                        }
                    ],
                }
            ],
        }
        current_index_fixture(m, index)
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        conv = m.new_conversation("Feedback replay")
        conv["id"] = "feedback-replay-conv"
        conv["messages"] = [
            {"role": "user", "content": "summarize sample-journal.org feedback replay"},
            {"role": "assistant", "content": "It mentions feedback replay."},
        ]
        conv["last_sources"] = [
            {
                "kind": "chunk",
                "index": index["id"],
                "path": str(path),
                "chunk": 1,
                "retrieval": "hybrid",
                "retrieval_methods": ["temporal"],
            }
        ]
        m.record_response_feedback(conv, "down", "check retrieval replay")

        report = m.run_retrieval_eval()
        assert report["feedback_fixture_count"] == 1
        row = report["feedback_fixtures"][0]
        assert row["replay_status"] == "matched_previous_sources"
        assert row["hinted_paths"] == [str(path)]
        text = m.format_retrieval_eval_report(report)
        assert "feedback fixtures: 1" in text
        assert "matched_previous_sources" in text


def test_retrieval_preview_shows_context_without_model_call(m):
    with isolated_state():
        task_path = pathlib.Path.cwd() / "sample-planning.org"
        conv = m.new_conversation("Preview")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        conv["context_profile"] = "legacy"
        conv["context_items"] = [
            {
                "kind": "file",
                "path": str(task_path),
                "content": "* TODO Prepare tomorrow plan\nDEADLINE: <2026-05-22 Fri>\n",
                "bytes": 60,
            }
        ]
        report = m.format_retrieval_preview(conv, "tomorrow plan")
        assert "retrieval preview:" in report
        assert "source audit:" in report
        assert "attached context excerpt:" in report
        assert "Prepare tomorrow plan" in report
        assert str(task_path) in report
        assert "\033[" not in report

        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.messages = []
        ui.scroll = 0
        ui.dirty = False
        ui.status = "ready"
        ui.generating = False
        ui.maintaining = False
        ui.report_running = 0
        ui.report_status = ""
        ui.report_token = 0
        ui.active_report_token = 0
        ui.overlay_title = None
        ui.overlay_lines = None
        ui.overlay_scroll = 0
        ui.events = m.collections.deque()
        ui.events_lock = threading.Lock()
        ui.handle_command("/retrieval-preview tomorrow plan")

        deadline = time.monotonic() + 2
        while ui.report_running and time.monotonic() < deadline:
            ui.drain_events()
            time.sleep(0.01)
        ui.drain_events()

        assert any("Prepare tomorrow plan" in line for line in ui.overlay_lines or [])
        assert conv["messages"] == []


def test_index_storage_audit_reports_duplicates_and_cleanup_plan(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        content = "same chunk body\n"
        digest = m.sha256_hex(content.encode("utf-8"))
        relpath = m.chunk_content_relpath("old-index", 1, 1)
        chunk_path = m.indexes_dir() / relpath
        m.ensure_private_dir(chunk_path.parent)
        m.atomic_write(chunk_path, content)
        m.atomic_write(chunk_path.parent / "999999-999999.txt", "orphan\n")
        old_index = {
            "id": "old-index",
            "name": "docs",
            "root": str(docs),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-21T10:00:00+00:00",
            "files": [
                {
                    "path": str(docs / "a.org"),
                    "chunks": [
                        {
                            "id": "1.1",
                            "chunk": 1,
                            "content_path": relpath,
                            "content_sha256": digest,
                            "content_bytes": len(content.encode("utf-8")),
                            "stored_content_bytes": len(content.encode("utf-8")),
                        }
                    ],
                }
            ],
        }
        new_index = {
            "id": "new-index",
            "name": "docs",
            "root": str(docs),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-21T11:00:00+00:00",
            "files": [
                {
                    "path": str(docs / "b.org"),
                    "chunks": [
                        {
                            "id": "1.1",
                            "chunk": 1,
                            "duplicate_of_existing_index": True,
                            "content_sha256": digest,
                            "content_bytes": len(content.encode("utf-8")),
                            "stored_content_bytes": 0,
                        }
                    ],
                }
            ],
        }
        partial = {
            "id": "partial-old",
            "name": "docs",
            "root": str(docs),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-21T09:00:00+00:00",
            "status": "failed",
            "files": [],
        }
        m.atomic_write(m.index_path("old-index"), json.dumps(old_index, ensure_ascii=False) + "\n")
        m.atomic_write(m.index_path("new-index"), json.dumps(new_index, ensure_ascii=False) + "\n")
        m.atomic_write(m.index_partial_path("partial-old"), json.dumps(partial, ensure_ascii=False) + "\n")

        audit = m.index_storage_audit()
        assert audit["index_count"] == 2
        assert audit["older_complete_indexes"] == 1
        assert audit["superseded_partial_count"] == 1
        assert audit["duplicate_reference_chunks"] == 1
        assert audit["missing_duplicate_target_count"] == 0
        assert audit["estimated_dedup_saved_bytes"] == len(content.encode("utf-8"))
        assert audit["orphan_chunk_file_count"] == 1
        assert any(item["kind"] == "superseded-partials" for item in audit["safe_cleanup"])
        assert any(item["kind"] == "orphan-chunk-files" for item in audit["safe_cleanup"])
        assert any(item["kind"] == "older-complete-indexes" for item in audit["blocked_cleanup"])
        text = m.format_index_storage_audit(audit)
        assert "index storage audit:" in text
        assert "duplicate reference(s)" in text
        assert "safe cleanup plan:" in text


def test_index_storage_core_builds_duplicate_and_summary_report(_m=None):
    duplicate_refs = [
        {
            "index_id": "new-index",
            "content_sha256": "same",
            "logical_content_bytes": 17,
            "path": "/tmp/new.org",
            "chunk": 1,
        },
        {
            "index_id": "broken-index",
            "content_sha256": "missing",
            "logical_content_bytes": 11,
            "path": "/tmp/broken.org",
            "chunk": 2,
        },
    ]
    stored_by_digest = {
        "same": [
            {"index_id": "old-index", "kind": "index", "bytes": 17},
            {"index_id": "new-index", "kind": "index", "bytes": 17},
        ]
    }
    duplicate_report = duplicate_reference_target_report_core(duplicate_refs, stored_by_digest)
    duplicate_cancel_calls = {"count": 0}

    def duplicate_check_cancelled():
        duplicate_cancel_calls["count"] += 1
        if duplicate_cancel_calls["count"] >= 2:
            raise RuntimeError("cancelled duplicate report")

    try:
        duplicate_reference_target_report_core(
            duplicate_refs,
            stored_by_digest,
            check_cancelled=duplicate_check_cancelled,
        )
        raise AssertionError("duplicate reference report should honor cancellation")
    except RuntimeError as exc:
        assert "cancelled duplicate report" in str(exc)

    audit = index_storage_audit_report_core(
        created="2026-06-01T00:00:00+00:00",
        indexes=[{"id": "old-index"}, {"id": "new-index"}],
        partials=[{"id": "partial-old"}],
        rows=[
            {
                "kind": "index",
                "id": "old-index",
                "chunks": 1,
                "stored_chunks": 1,
                "logical_content_bytes": 17,
                "stored_content_bytes": 17,
            },
            {
                "kind": "index",
                "id": "new-index",
                "chunks": 1,
                "duplicate_reference_chunks": 1,
                "duplicate_reference_bytes": 17,
                "logical_content_bytes": 17,
            },
            {"kind": "partial", "id": "partial-old", "missing_stored_chunks": 1},
        ],
        latest_ids={"new-index"},
        resumable_partial_ids={"partial-old"},
        superseded_partials=[{"id": "partial-old"}],
        older_indexes=[{"id": "old-index"}],
        unique_digest_bytes={"same": 17},
        stored_by_digest=stored_by_digest,
        duplicate_reference_report=duplicate_report,
        orphan_files=[{"path": "/tmp/orphan.txt", "bytes": 5}],
        source_lifecycle_plans=[{"index": "old-index", "recommended_action": "review"}],
        cleanup_sections={
            "safe_cleanup": [{"kind": "orphan-chunk-files", "count": 1, "bytes": 5}],
            "blocked_cleanup": [{"kind": "older-complete-indexes", "count": 1}],
        },
    )

    assert duplicate_report["duplicate_reference_bytes_with_target"] == 17
    assert duplicate_report["missing_duplicate_targets"][0]["index_id"] == "broken-index"
    assert audit["schema"] == "index-storage-audit-v1"
    assert audit["estimated_dedup_saved_bytes"] == 17
    assert audit["missing_duplicate_target_count"] == 1
    assert audit["missing_stored_chunk_count"] == 1
    assert audit["orphan_chunk_file_bytes"] == 5
    assert audit["safe_cleanup"][0]["kind"] == "orphan-chunk-files"


def test_index_storage_audit_honors_cancel_event(m):
    with isolated_state():
        event = threading.Event()
        event.set()
        try:
            m.index_storage_audit(cancel_event=event)
        except m.WorkPaused as exc:
            assert exc.work_kind == "index-storage"
            assert "interrupted" in str(exc)
        else:
            raise AssertionError("index storage audit should honor a pre-set cancel event")


def test_index_cleanup_removes_stale_superseded_snapshots_after_materializing_latest(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        a_path = docs / "a.org"
        b_path = docs / "b.org"
        a_path.write_text("* TODO Old project\n", encoding="utf-8")
        b_path.write_text("* TODO Shared stable note\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: "summary"
            first = m.build_document_index(str(docs), name="docs")
            first["created"] = "2026-05-22T00:00:00+00:00"
            m.atomic_write(m.index_path(first["id"]), json.dumps(first, ensure_ascii=False, indent=2) + "\n")

            a_path.write_text("* TODO New project\n", encoding="utf-8")
            second = m.build_document_index(str(docs), name="docs")
            second["created"] = "2026-05-22T00:01:00+00:00"
            m.atomic_write(m.index_path(second["id"]), json.dumps(second, ensure_ascii=False, indent=2) + "\n")
        finally:
            m.quiet_model = old_quiet_model

        latest_before = m.load_index_exact(second["id"])
        assert any(
            chunk.get("duplicate_of_existing_index")
            for file_item in latest_before.get("files", [])
            for chunk in file_item.get("chunks", [])
        )
        m.atomic_write(
            m.vector_store_path("vec-old"),
            json.dumps({"id": "vec-old", "source_index": {"id": first["id"]}}, ensure_ascii=False) + "\n",
        )
        m.atomic_write(
            m.evidence_store_path("ev-old"),
            json.dumps({"id": "ev-old", "source_index": {"id": first["id"]}}, ensure_ascii=False) + "\n",
        )

        dry_run = m.cleanup_superseded_stale_indexes(limit=1, dry_run=True)
        assert dry_run["candidate_count"] == 1
        assert dry_run["deleted"][0]["status"] == "candidate"
        assert m.index_path(first["id"]).exists()

        report = m.cleanup_superseded_stale_indexes(limit=1)

        assert report["deleted"][0]["index"] == first["id"]
        assert report["deleted"][0]["vector_stores_deleted"] == 1
        assert report["deleted"][0]["evidence_stores_deleted"] == 1
        assert not m.index_path(first["id"]).exists()
        assert not (m.indexes_dir() / f"{first['id']}.chunks").exists()
        assert not m.vector_store_path("vec-old").exists()
        assert not m.evidence_store_path("ev-old").exists()
        latest_after = m.load_index_exact(second["id"])
        assert not m.index_artifact_warnings(latest_after)
        assert not any(
            chunk.get("duplicate_of_existing_index")
            for file_item in latest_after.get("files", [])
            for chunk in file_item.get("chunks", [])
        )


def test_vector_plan_reports_storage_and_readiness_gates(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        content = "* TODO [#A] Finish vector readiness plan\nDEADLINE: <2026-05-22 Fri>\n"
        (docs / "sample-planning.org").write_text(content, encoding="utf-8")
        digest = m.sha256_hex(content.encode("utf-8"))
        index = {
            "id": "vector-index",
            "name": "docs",
            "root": str(docs),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-21T10:00:00+00:00",
            "corpus_summary": "Vector readiness test corpus.",
            "files": [
                {
                    "path": str(docs / "sample-planning.org"),
                    "source_fingerprint": m.source_fingerprint(docs / "sample-planning.org"),
                    "summary": "Task file with current priorities.",
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "Task to finish the vector readiness plan.",
                            "content": content,
                            "content_bytes": len(content.encode("utf-8")),
                            "content_sha256": digest,
                        }
                    ],
                }
            ],
        }
        catalog = {
            "realm": "work",
            "manager": {"kind": "systemd-socket-worker"},
            "routes": {
                "embed-worker": {
                    "endpoint": "unix:///run/motoko-llm/work/embed-worker.sock",
                    "modelId": "embedding-test",
                    "tasks": ["embedding"],
                },
                "rerank-worker": {
                    "endpoint": "unix:///run/motoko-llm/work/rerank-worker.sock",
                    "modelId": "reranker-test",
                    "tasks": ["reranker"],
                },
            },
        }
        m.ensure_private_dir(m.config_root())
        m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
        m.atomic_write(m.index_path("vector-index"), json.dumps(index, ensure_ascii=False) + "\n")
        m.atomic_write(
            m.memories_path(),
            json.dumps({"id": "mem-1", "text": "Remember vector readiness.", "created": "2026-05-21T10:01:00+00:00"}, ensure_ascii=False)
            + "\n",
        )
        conv = m.new_conversation("Vector plan")
        conv["id"] = "conv-vector"
        write_conversation(m, conv)

        plan = m.vector_plan(dims=8)
        assert plan["schema"] == m.VECTOR_PLAN_SCHEMA_VERSION
        assert plan["target_vector_schema"] == m.VECTOR_STORE_SCHEMA_VERSION
        assert plan["production_enabled"] is False
        assert plan["source_stats"]["chunk_count"] == 1
        assert plan["estimated_total_bytes"] > 0
        gate_status = {gate["name"]: gate["status"] for gate in plan["gates"]}
        assert gate_status["retrieval_eval"] == "pass"
        assert gate_status["embedding_route"] == "available"
        assert gate_status["reranker_route"] == "available"
        text = m.format_vector_plan(plan)
        assert "vector plan:" in text
        assert "planned stores:" in text
        assert "raw_chunk_embedding" in text
        assert "readiness gates:" in text


def test_vector_plan_core_builds_rows_and_readiness_gates(_m=None):
    row_plans = vector_plan_row_plans_core(
        {
            "raw_embedding_row_estimate": 3,
            "evidence_row_estimate": 2,
            "chunk_summary_count": 1,
            "file_summary_count": 1,
            "file_count": 1,
        },
        {
            "memory_count": 1,
            "conversation_count": 2,
            "topic_count": 1,
            "dossier_count": 0,
        },
        dims=8,
    )
    rows_by_kind = {row["kind"]: row for row in row_plans}

    assert rows_by_kind["raw_chunk_embedding"]["rows"] == 3
    assert rows_by_kind["evidence_embedding"]["rows"] == 2
    assert rows_by_kind["conversation_summary_embedding"]["rows"] == 2
    assert rows_by_kind["raw_chunk_embedding"]["vector_bytes"] == 3 * 8 * 4
    assert "embedding_model" in rows_by_kind["memory_embedding"]["invalidates_on"]

    gates = vector_plan_readiness_gates_core(
        retrieval_eval={"status": "pass", "passed": 4, "total": 4},
        storage_audit={"missing_duplicate_target_count": 0, "missing_stored_chunk_count": 0},
        embedding_routes=[{"route": "embed", "embedding_dimensions": 8, "endpoint_paths": ["/v1/embeddings"]}],
        reranker_routes=[{"route": "rerank", "endpoint_paths": ["/v1/rerank"]}],
        realm="work",
    )
    gate_status = {gate["name"]: gate["status"] for gate in gates}

    assert gate_status["retrieval_eval"] == "pass"
    assert gate_status["index_storage_audit"] == "pass"
    assert gate_status["embedding_route"] == "available"
    assert "work Motoko state" in gates[-1]["detail"]


def test_vector_query_core_scores_and_dedupes_rows(_m=None):
    query = "finish vector readiness deadline"
    query_vector = lexical_sparse_vector_core(query, dims=16)
    rows = [
        {
            "id": "weak-part",
            "path": "/tmp/docs/sample-planning.org",
            "chunk": "1",
            "summary": "Readiness notes.",
            "vector": lexical_sparse_vector_core("readiness notes", dims=16),
            "embedding_part": 1,
            "embedding_part_count": 2,
        },
        {
            "id": "strong-part",
            "path": "/tmp/docs/sample-planning.org",
            "chunk": "1",
            "summary": "Finish the vector readiness deadline.",
            "vector": lexical_sparse_vector_core("finish vector readiness deadline", dims=16),
            "embedding_part": 2,
            "embedding_part_count": 2,
        },
        {
            "id": "other",
            "path": "/tmp/docs/other.org",
            "chunk": "1",
            "summary": "Unrelated archive note.",
            "vector": lexical_sparse_vector_core("unrelated archive", dims=16),
        },
    ]

    ranked = vector_query_rank_rows_core(rows, query, query_vector)

    assert ranked
    assert ranked[0]["path"].endswith("sample-planning.org")
    assert ranked[0]["row_id"] == "strong-part"
    assert ranked[0]["vector_hit_count"] == 2
    assert ranked[0]["lexical"] > 0
    assert ranked[0]["score"] >= ranked[-1]["score"]


def test_embedding_vector_row_core_preserves_evidence_and_reuse_rules(_m=None):
    index = {"id": "idx"}
    file_item = {"path": "/tmp/docs/sample-planning.org", "summary": "Task file summary."}
    chunk = {
        "chunk": 3,
        "content_sha256": "abc123",
        "summary": "Chunk summary should be replaced by evidence excerpt.",
    }
    row_meta = {
        "id": "row-1",
        "vector_row_kind": "evidence_embedding",
        "embedding_kind": "evidence",
        "embedding_input_chars": 128,
        "embedding_input_sha256": "input-sha",
        "embedding_part": 1,
        "embedding_part_count": 1,
        "evidence_id": "ev-1",
        "evidence_kind": "org_task",
        "evidence_title": "Finish vector readiness",
        "evidence_excerpt": "TODO Finish vector readiness by Friday.",
    }
    vector = [0.25, 0.5, 0.75]

    row = embedding_vector_row_from_vector_core(
        index,
        file_item,
        chunk,
        vector,
        row_meta,
        embedding_input_schema="embedding-input-test",
    )
    reused = reusable_embedding_vector_row_core(
        row,
        index,
        file_item,
        chunk,
        row_meta,
        route_dims=3,
        embedding_input_schema="embedding-input-test",
    )
    stale = reusable_embedding_vector_row_core(
        {**row, "embedding_input_sha256": "old"},
        index,
        file_item,
        chunk,
        row_meta,
        route_dims=3,
        embedding_input_schema="embedding-input-test",
    )

    assert row["kind"] == "evidence_embedding"
    assert row["summary"] == "TODO Finish vector readiness by Friday."
    assert row["evidence_id"] == "ev-1"
    assert reused is not None
    assert reused["vector"] == vector
    assert stale is None


def test_embedding_vector_progress_core_identity_and_matching(_m=None):
    progress_key = embedding_vector_progress_key_core(
        progress_schema="vector-progress-v1",
        target_schema="vector-store-v2",
        method="embedding-v1",
        source_index_id="idx-1",
        source_fingerprint="fingerprint-1",
        route_id="embed-route",
        route_model="embed-model",
        route_dims=1024,
        embedding_input_schema="embedding-input-v3",
        embedding_input_chars=1800,
        embedding_max_parts_per_chunk=12,
        vector_row_id_schema="vector-row-id-v2",
    )
    same_key = dict(progress_key)
    reversed_key = {key: same_key[key] for key in reversed(list(same_key.keys()))}
    progress = {
        "schema": "vector-progress-v1",
        "method": "embedding-v1",
        "target_schema": "vector-store-v2",
        "source_index": {"id": "idx-1", "fingerprint": "fingerprint-1"},
        "embedding_route": {
            "catalog_route": "embed-route",
            "model": "embed-model",
            "embedding_dimensions": "1024",
        },
        "embedding_input_schema": "embedding-input-v3",
        "embedding_input_chars": "1800",
        "embedding_max_parts_per_chunk": "12",
        "vector_row_id_schema": "vector-row-id-v2",
    }
    stale_progress = {
        **progress,
        "embedding_route": {
            "catalog_route": "embed-route",
            "model": "other-model",
            "embedding_dimensions": 1024,
        },
    }

    assert embedding_vector_progress_id_core(progress_key).startswith("embedding-")
    assert embedding_vector_progress_id_core(progress_key) == embedding_vector_progress_id_core(reversed_key)
    assert embedding_vector_progress_matches_core(progress, progress_key)
    assert not embedding_vector_progress_matches_core(stale_progress, progress_key)


def test_embedding_vector_route_identity_core_normalizes_catalog_fields(_m=None):
    route = embedding_vector_route_identity_core(
        {
            "catalog_route": "qwen3-embedding-0b6",
            "route": "fallback-route",
            "model": "qwen3-embedding",
            "embedding_dimensions": "1024",
        }
    )
    fallback = embedding_vector_route_identity_core(
        {
            "route": "legacy-route",
            "model": "legacy-model",
            "embedding_dimensions": "not-int",
        }
    )

    assert route == {
        "route_id": "qwen3-embedding-0b6",
        "route_model": "qwen3-embedding",
        "route_dims": 1024,
    }
    assert fallback == {
        "route_id": "legacy-route",
        "route_model": "legacy-model",
        "route_dims": 0,
    }


def test_collect_embedding_vector_candidates_core_filters_and_checks_cancel(_m=None):
    index = {
        "files": [
            {"path": "a.org", "chunks": [{"id": "c1"}, {"id": "c2"}]},
            {"path": "b.org", "chunks": [{"id": "c3"}]},
        ]
    }
    checkpoints = []

    def cancel_check():
        checkpoints.append("checked")

    def chunk_rows(_index, file_item, chunk):
        return [
            (f"chunk:{file_item['path']}:{chunk['id']}", " keep chunk ", {"kind": "chunk"}),
            (f"blank:{chunk['id']}", "   ", {"kind": "blank"}),
        ]

    def evidence_rows(_index, file_item, chunk):
        return [(f"evidence:{file_item['path']}:{chunk['id']}", "keep evidence", {"kind": "evidence"})]

    rows = collect_embedding_vector_candidates_core(
        index,
        chunk_rows,
        evidence_rows,
        cancel_check=cancel_check,
    )

    assert [row[0] for row in rows] == [
        "chunk:a.org:c1",
        "evidence:a.org:c1",
        "chunk:a.org:c2",
        "evidence:a.org:c2",
        "chunk:b.org:c3",
        "evidence:b.org:c3",
    ]
    assert len(checkpoints) == 5


def test_embedding_vector_reuse_state_core_prefers_checkpoint_rows(_m=None):
    candidates = [
        ("row-1", {"path": "a.org"}, {"id": "c1"}, "text 1", {"meta": 1}),
        ("row-2", {"path": "a.org"}, {"id": "c2"}, "text 2", {"meta": 2}),
        ("row-3", {"path": "a.org"}, {"id": "c3"}, "text 3", {"meta": 3}),
    ]
    checkpoint_rows = {
        "row-1": {"id": "row-1", "vector": [0.1, 0.2]},
        "row-2": {"id": "row-2", "vector": [0.3, 0.4]},
    }
    previous_rows = {
        "row-2": {"id": "row-2", "vector": [9.0, 9.0]},
        "row-3": {"id": "row-3", "vector": [0.5, 0.6]},
        "stale-row": {"id": "stale-row", "vector": [0.0, 0.0]},
    }

    def reusable(existing, _file_item, _chunk, _row_meta):
        return existing if existing.get("vector") else None

    state = embedding_vector_reuse_state_core(
        candidates,
        checkpoint_rows,
        previous_rows,
        reusable,
    )

    assert state["checkpoint_reused_rows"] == 2
    assert state["previous_store_reused_rows"] == 1
    assert state["previous_store_row_count"] == 3
    assert state["previous_store_superseded_rows"] == 2
    assert state["initial_completed_rows"] == 3
    assert state["pending_rows"] == 0
    assert state["dimensions"] == 2
    assert state["completed_rows_by_id"]["row-2"]["vector"] == [0.3, 0.4]


def test_embedding_completed_vector_rows_core_preserves_candidate_order(_m=None):
    rows = embedding_completed_vector_rows_core(
        ["row-2", "missing", "row-1", "row-3"],
        {
            "row-1": {"id": "row-1"},
            "row-2": {"id": "row-2"},
            "row-3": {"id": "row-3"},
        },
    )

    assert [row["id"] for row in rows] == ["row-2", "row-1", "row-3"]


def test_embedding_vector_progress_record_core_shapes_resume_checkpoint(_m=None):
    row = {"id": "row-1", "vector": [0.1, 0.2]}
    progress = embedding_vector_progress_record_core(
        progress_id="embedding-test",
        created="2026-06-01T00:00:00+00:00",
        updated="2026-06-01T00:01:00+00:00",
        progress_schema="vector-progress-v1",
        method="embedding-v1",
        target_schema="vector-store-v2",
        realm="work",
        source_index={
            "id": "idx-1",
            "name": "docs",
            "root": "/tmp/docs",
            "created": "2026-06-01T00:00:00+00:00",
        },
        source_fingerprint="fingerprint-1",
        source_family_key="family-1",
        source_default_glob="**/*",
        route_info={"request_path": "/v1/embeddings", "max_parallel": 32},
        route_id="embed-route",
        route_model="embed-model",
        route_dims="1024",
        embedding_input_schema="embedding-input-v3",
        embedding_input_chars="1800",
        embedding_max_parts_per_chunk="12",
        vector_row_id_schema="vector-row-id-v2",
        embedding_batch_size="75",
        embedding_requested_parallelism="32",
        embedding_parallelism="16",
        embedding_parallel_fallbacks=[{"from": 32, "to": 16}],
        embedding_refresh_mode="resumed",
        embedding_refresh_cause="checkpoint",
        expected_rows="9603",
        completed_rows="72",
        checkpoint_reused_rows="72",
        previous_store_reused_rows="0",
        previous_store_row_count="0",
        previous_store_superseded_rows="0",
        elapsed_seconds=32,
        eta_seconds=3600,
        rows=[row],
    )

    assert progress["id"] == "embedding-test"
    assert progress["source_index"]["family_key"] == "family-1"
    assert progress["source_index"]["glob"] == "**/*"
    assert progress["embedding_route"]["catalog_route"] == "embed-route"
    assert progress["embedding_route"]["embedding_dimensions"] == 1024
    assert progress["embedding_batch_size"] == 75
    assert progress["embedding_parallelism"] == 16
    assert progress["expected_rows"] == 9603
    assert progress["completed_rows"] == 72
    assert progress["rows"] == [row]


def test_embedding_vector_store_record_core_shapes_provenance_and_reuse(_m=None):
    rows = [
        {"id": "reused", "vector": [0.1, 0.2]},
        {"id": "new", "vector": [0.2, 0.3]},
    ]
    store = embedding_vector_store_record_core(
        store_id="store-1",
        created="2026-06-01T00:00:00+00:00",
        schema="vector-store-v2",
        realm="work",
        method="embedding-v1",
        dims=2,
        vector_format="dense-json-normalized",
        production_embedding=True,
        route_info={
            "endpoint": "unix:///run/motoko-llm/work/embed.sock",
            "request_path": "/v1/embeddings",
            "max_parallel": 32,
        },
        route_id="embed-route",
        route_model="embed-model",
        route_dims=2,
        embedding_batch_size=75,
        embedding_batch_count=2,
        embedding_requested_parallelism=32,
        embedding_parallelism=16,
        embedding_parallel_fallbacks=[{"from": 32, "to": 16}],
        embedding_refresh_mode="incremental",
        embedding_refresh_cause="source-change",
        embedding_input_schema="embedding-input-v3",
        embedding_input_chars=1800,
        embedding_max_parts_per_chunk=12,
        vector_row_id_schema="vector-row-id-v2",
        checkpoint_reused_rows=0,
        previous_store_reused_rows=1,
        previous_store_row_count=3,
        previous_store_superseded_rows=2,
        previous_store_id="old-store",
        source_index={
            "id": "idx-2",
            "name": "docs",
            "root": "/tmp/docs",
            "glob": "**/*.org",
            "created": "2026-06-01T00:00:00+00:00",
        },
        source_fingerprint="fingerprint-2",
        source_family_key="family-2",
        source_default_glob="**/*",
        builder="motoko",
        builder_version="0.1.0",
        quality_status="needs-eval",
        provenance_mode="model",
        source_realm="work",
        security_context="repo-review",
        rows=rows,
        note="test store",
    )

    assert store["schema"] == "vector-store-v2"
    assert store["dims"] == 2
    assert store["embedding_reused_rows"] == 1
    assert store["embedding_embedded_rows"] == 1
    assert store["embedding_reuse_store_id"] == "old-store"
    assert store["source_index"]["family_key"] == "family-2"
    assert store["provenance"]["source_realm"] == "work"
    assert store["provenance"]["source_fingerprint"] == {"sha256": "fingerprint-2"}
    assert store["row_count"] == 2
    assert store["rows"] == rows


def test_embedding_vector_batch_and_reuse_helpers_are_core_owned(_m=None):
    candidates = [
        ("row-1", {"path": "a.org"}, {"chunk": 1}, "text 1", {"id": "row-1"}),
        ("row-2", {"path": "a.org"}, {"chunk": 2}, "text 2", {"id": "row-2"}),
        ("row-3", {"path": "b.org"}, {"chunk": 1}, "text 3", {"id": "row-3"}),
    ]
    existing_rows = {
        "row-1": {"id": "row-1", "vector": [0.1, 0.2]},
        "row-2": {"id": "row-2", "vector": [0.3, 0.4]},
    }

    def reusable(existing: dict, _file_item: dict, _chunk: dict, row_meta: dict) -> dict | None:
        if existing.get("id") != row_meta.get("id"):
            return None
        return dict(existing)

    batches = embedding_candidate_batches_core(candidates, 2)
    pending = embedding_pending_batches_core(batches, {"row-1"})
    reused = collect_reusable_embedding_vector_rows_core(
        candidates,
        existing_rows,
        reusable,
        skip_row_ids={"row-2"},
    )

    assert batches == [(0, candidates[:2]), (2, candidates[2:])]
    assert pending == [(0, [candidates[1]]), (2, [candidates[2]])]
    assert list(reused) == ["row-1"]
    assert embedding_rows_vector_dims_core(reused.values()) == 2
    assert embedding_rows_vector_dims_core(reused.values(), current_dims=1024) == 1024


def test_embedding_refresh_mode_core_labels_reuse_and_rebuild(_m=None):
    assert embedding_refresh_mode_core(checkpoint_reused_rows=1) == "resumed"
    assert embedding_refresh_mode_core(previous_store_reused_rows=3, pending_rows=0) == "reuse-only"
    assert embedding_refresh_mode_core(previous_store_reused_rows=3, pending_rows=2) == "incremental"
    assert embedding_refresh_mode_core(previous_store_row_count=5) == "rebuild"
    assert embedding_refresh_mode_core(refresh_cause="route") == "rebuild"
    assert embedding_refresh_mode_core() == "full"


def test_embedding_vector_checkpoint_rows_core_filters_candidates(_m=None):
    progress = {
        "created": "2026-06-01T00:00:00+00:00",
        "rows": [
            {"id": "row-1", "vector": [0.1]},
            {"id": "row-2", "vector": [0.2]},
            {"id": "row-3"},
            {"id": "", "vector": [0.4]},
        ],
    }
    created, rows_by_id = embedding_vector_checkpoint_rows_core(
        progress,
        ["row-1", "row-3"],
        default_created="fallback",
    )

    assert created == "2026-06-01T00:00:00+00:00"
    assert list(rows_by_id) == ["row-1"]
    assert embedding_vector_checkpoint_rows_core({}, [], default_created="fallback") == ("fallback", {})


def test_embedding_vector_rows_by_id_core_ignores_invalid_rows(_m=None):
    row = {"id": "row-1", "vector": [0.1]}

    assert embedding_vector_rows_by_id_core([row, {"vector": [0.2]}, "bad"]) == {"row-1": row}


def test_vector_build_and_query_lexical_baseline(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        content = "* TODO [#A] Finish vector readiness plan\nDEADLINE: <2026-05-22 Fri>\n"
        (docs / "sample-planning.org").write_text(content, encoding="utf-8")
        digest = m.sha256_hex(content.encode("utf-8"))
        index = {
            "id": "vector-index",
            "name": "docs",
            "root": str(docs),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-21T10:00:00+00:00",
            "corpus_summary": "Vector readiness test corpus.",
            "files": [
                {
                    "path": str(docs / "sample-planning.org"),
                    "source_fingerprint": m.source_fingerprint(docs / "sample-planning.org"),
                    "summary": "Task file with current priorities.",
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "Task to finish the vector readiness plan.",
                            "content": content,
                            "content_bytes": len(content.encode("utf-8")),
                            "content_sha256": digest,
                        }
                    ],
                }
            ],
        }
        current_index_fixture(m, index)
        m.atomic_write(m.index_path("vector-index"), json.dumps(index, ensure_ascii=False) + "\n")

        store = m.build_vector_store("vector-index", dims=16)
        assert store["schema"] == m.VECTOR_STORE_SCHEMA_VERSION
        assert store["method"] == m.LEXICAL_VECTOR_METHOD
        assert store["production_embedding"] is False
        assert store["row_count"] >= 2
        assert any(row.get("kind") == "evidence_embedding" for row in store["rows"])
        assert pathlib.Path(store["path"]).exists()
        assert m.vector_store_freshness(store)[0] == "fresh"
        report = m.query_vector_store(store, "finish vector readiness deadline", limit=3)
        assert report["rows"]
        assert report["rows"][0]["path"].endswith("sample-planning.org")
        assert report["freshness"] == "fresh"
        text = m.format_vector_query_report(report)
        assert "vector query:" in text
        assert "sample-planning.org" in text
        vector_eval = m.run_vector_eval(dims=64)
        assert vector_eval["schema"] == m.VECTOR_EVAL_SCHEMA_VERSION
        assert vector_eval["status"] == "pass"
        assert "vector eval:" in m.format_vector_eval_report(vector_eval)


def test_embedding_vector_store_uses_catalog_route(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    socket_path = None
    EmbeddingHandler.payloads = []
    EmbeddingHandler.paths = []
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            content = "* TODO [#A] Finish vector deadline task\nDEADLINE: <2026-05-22 Fri>\n"
            (docs / "sample-planning.org").write_text(content, encoding="utf-8")
            digest = m.sha256_hex(content.encode("utf-8"))
            index = {
                "id": "embedding-index",
                "name": "docs",
                "root": str(docs),
                "glob": m.AUTO_INDEX_GLOB,
                "created": "2026-05-21T10:00:00+00:00",
                "corpus_summary": "Embedding route test corpus.",
                "files": [
                    {
                        "path": str(docs / "sample-planning.org"),
                        "source_fingerprint": m.source_fingerprint(docs / "sample-planning.org"),
                        "summary": "Task file with current priorities.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Task to finish the vector deadline work.",
                                "content": content,
                                "content_bytes": len(content.encode("utf-8")),
                                "content_sha256": digest,
                            }
                        ],
                    }
                ],
            }
            current_index_fixture(m, index)
            socket_path = tmp / "embed.sock"
            server = UnixHTTPServer(str(socket_path), EmbeddingHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen3-embedding-0b6": {
                        "kind": "embedding",
                        "endpoint": f"unix://{socket_path}",
                        "modelId": "qwen3-embedding-0.6b-q8-0",
                        "tasks": ["embedding", "vector_index", "vector_query"],
                        "endpoint_paths": ["/v1/embeddings"],
                        "embedding_dimensions": 4,
                        "maxParallel": 4,
                        "openai_compatible": True,
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            m.atomic_write(m.index_path("embedding-index"), json.dumps(index, ensure_ascii=False) + "\n")

            routes = m.local_model_routes_for_capability(
                kind="embedding",
                tasks=m.EMBEDDING_TASKS,
                endpoint_path="/v1/embeddings",
            )
            assert routes[0]["route"] == "qwen3-embedding-0b6"
            assert routes[0]["embedding_dimensions"] == 4
            store = m.build_vector_store("embedding-index", method=m.EMBEDDING_VECTOR_METHOD)
            assert store["method"] == m.EMBEDDING_VECTOR_METHOD
            assert store["production_embedding"] is True
            assert store["dims"] == 4
            assert store["embedding_route"]["catalog_route"] == "qwen3-embedding-0b6"
            assert store["rows"][0]["vector"]
            report = m.query_vector_store(store, "vector deadline task", limit=3)
            assert report["rows"]
            text, sources = m.retrieve_from_index(index, "vector deadline task")
            assert "Hybrid retrieval:" in text
            assert any(source.get("vector_store") == store["id"] for source in sources)
            refresh = m.refresh_vector_stores(
                index_id="embedding-index",
                force=True,
                limit=1,
                method=m.EMBEDDING_VECTOR_METHOD,
            )
            assert refresh["built"] == 1
            assert refresh["items"][0]["store_id"]
            assert EmbeddingHandler.paths
            assert set(EmbeddingHandler.paths) == {"/v1/embeddings"}
            assert EmbeddingHandler.payloads[0]["model"] == "qwen3-embedding-0.6b-q8-0"
            server.shutdown()
            server.server_close()
    finally:
        if socket_path is not None:
            with contextlib.suppress(OSError):
                pathlib.Path(socket_path).unlink()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_vector_refresh_model_residency_defer_is_retryable(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        index = {
            "id": "vector-defer-index",
            "name": "docs",
            "root": str(docs),
            "glob": m.AUTO_INDEX_GLOB,
            "created": m.now(),
            "corpus_summary": "",
            "files": [],
        }
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")

        old_build = m.build_vector_store_from_index
        try:
            m.build_vector_store_from_index = lambda *_args, **_kwargs: (_ for _ in ()).throw(
                SystemExit("embedding request deferred: worker route qwen3-embedding-0b6 waiting 90s for recent chat route qwen36-chat-default")
            )
            report = m.refresh_vector_stores(
                index_id=index["id"],
                force=True,
                limit=1,
                method=m.LEXICAL_VECTOR_METHOD,
            )
        finally:
            m.build_vector_store_from_index = old_build

        assert report["status"] == "deferred"
        assert report["built"] == 0
        assert report["items"][0]["status"] == "deferred"
        assert "embedding request deferred" in report["items"][0]["note"]
        text = m.format_vector_refresh_report(report)
        assert "vector refresh: deferred" in text
        assert "note: embedding request deferred" in text


def test_vector_refresh_report_shows_refresh_mode_and_cause(m):
    report = {
        "status": "built",
        "built": 1,
        "method": "embedding-v1",
        "created": "2026-05-31T00:00:00+00:00",
        "items": [
            {
                "status": "built",
                "index_id": "idx1",
                "name": "docs",
                "reason": "source index fingerprint changed",
                "store_id": "store1",
                "rows": 12,
                "batches": 2,
                "parallelism": 4,
                "requested_parallelism": 8,
                "fallbacks": 1,
                "refresh_mode": "incremental",
                "refresh_cause": "source-change",
                "reused_rows": 10,
                "embedded_rows": 2,
                "superseded_rows": 3,
            }
        ],
    }

    text = m.format_vector_refresh_report(report)

    assert "refresh: mode=incremental cause=source-change" in text
    assert "incremental: reused=10 embedded=2 superseded=3" in text


def test_evidence_refresh_report_shows_refresh_mode_and_cause(m):
    assert m.evidence_refresh_cause_from_reason("missing") == "missing"
    assert m.evidence_refresh_mode_from_cause("missing") == "full"
    assert m.evidence_refresh_cause_from_reason(
        "source index fingerprint changed; rebuild this evidence store"
    ) == "source-change"
    assert m.evidence_refresh_mode_from_cause("source-change") == "rebuild"
    assert m.evidence_refresh_cause_from_reason("force", force=True) == "forced"
    assert m.evidence_refresh_mode_from_cause("forced") == "forced-rebuild"

    report = {
        "status": "built",
        "built": 1,
        "created": "2026-05-31T00:00:00+00:00",
        "items": [
            {
                "status": "built",
                "index": "idx1",
                "name": "docs",
                "reason": "source index fingerprint changed; rebuild this evidence store",
                "store_id": "ev1",
                "rows": 12,
                "refresh_mode": "rebuild",
                "refresh_cause": "source-change",
            }
        ],
    }

    text = m.format_evidence_refresh_report(report)

    assert "refresh: mode=rebuild cause=source-change" in text
    assert "store: ev1 rows=12" in text


def test_embedding_context_byte_safety_and_migration(m):
    """A byte-fallback tokenizer can need one token per input byte."""
    with isolated_state() as tmp:
        content = "HEAD " + "a9f0:{}[];=" * 100 + " 多言語🪷 " * 60 + " TAIL"
        source = tmp / "dense-code.txt"
        source.write_text(content)
        index = current_index_fixture(m, {
            "id": "byte-safety", "name": "synthetic", "root": str(tmp),
            "glob": m.AUTO_INDEX_GLOB, "created": m.now(),
            "files": [{"path": str(source), "source_fingerprint": m.source_fingerprint(source),
                       "summary": "Dense code and Unicode", "chunks": [{
                           "chunk": 1, "content": content, "summary": "Keep head and tail",
                           "content_sha256": m.sha256_hex(content.encode()),
                           "content_bytes": len(content.encode()),
                       }]}],
        })
        route = {"route": "test-embedding", "catalog_route": "test-embedding",
                 "model": "synthetic-byte-tokenizer", "embedding_dimensions": 2,
                 "max_parallel": 2, "context_tokens": 1024}
        old_route, old_embed = m.embedding_route_info, m.embed_texts
        seen = []

        def byte_tokenizer(texts, **_kwargs):
            for text in texts:
                assert len(text.encode()) + 2 <= route["context_tokens"]
                seen.append(text)
            return [[1.0, 0.5] for _ in texts], route

        try:
            m.embedding_route_info = lambda *_args: route
            m.embed_texts = byte_tokenizer
            m.atomic_write(m.index_path(index["id"]), json.dumps(index))
            store = m.build_embedding_vector_store_from_index(index)
            assert store["embedding_input_bytes"] == 992
            assert any("HEAD" in text for text in seen)
            assert any("TAIL" in text for text in seen)
            assert any("多言語🪷" in text for text in seen)
            assert len(store["rows"]) == len(seen)
            assert all(row["path"] == str(source) and row["chunk"] == 1 for row in store["rows"])
            assert m.vector_store_freshness(store)[0] == "fresh"
            legacy = dict(store, embedding_input_schema="embedding-input-v3")
            assert m.vector_store_freshness(legacy)[0] == "stale"
            assert not m.embedding_vector_store_reuse_compatible(legacy, index, route)
            seen.clear()
            repeated = m.build_embedding_vector_store_from_index(index)
            assert not seen, "unchanged completed rows should be reused"
            assert repeated["row_count"] == store["row_count"]
            route["context_tokens"] = 512
            assert m.vector_store_freshness(store)[0] == "stale"
            smaller = m.build_embedding_vector_store_from_index(index)
            assert smaller["embedding_input_bytes"] == 480
            assert seen and all(len(text.encode()) <= 480 for text in seen)
        finally:
            m.embedding_route_info, m.embed_texts = old_route, old_embed


def test_embedding_http_overflow_keeps_checkpoint_without_parallel_retry(m):
    class OverflowHandler(BaseHTTPRequestHandler):
        calls = 0

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            type(self).calls += 1
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {
                "type": "exceed_context_size_error", "n_prompt_tokens": 1165,
                "n_ctx": 1024, "message": "PRIVATE_RESPONSE_ECHO",
            }}).encode())

        def log_message(self, *_args):
            pass

    with isolated_state() as tmp:
        server = ThreadingHTTPServer(("127.0.0.1", 0), OverflowHandler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        route = {"route": "test-embedding", "catalog_route": "test-embedding",
                 "model": "synthetic", "embedding_dimensions": 2, "max_parallel": 2,
                 "endpoint": f"http://127.0.0.1:{server.server_port}/v1/embeddings"}
        old_route = m.embedding_route_info
        try:
            m.embedding_route_info = lambda *_args: route
            path = tmp / "source.txt"
            content = "dense source " * 200
            path.write_text(content)
            index = current_index_fixture(m, {
                "id": "overflow", "root": str(tmp), "name": "synthetic",
                "files": [{"path": str(path), "chunks": [{
                    "chunk": 1, "content": content,
                    "content_sha256": m.sha256_hex(content.encode()),
                }]}],
            })
            try:
                m.build_embedding_vector_store_from_index(index)
                raise AssertionError("expected serving context rejection")
            except SystemExit as exc:
                assert m.model_context_overflow_error(exc)
                assert "1165 tokens; limit 1024" in str(exc)
                assert "PRIVATE_RESPONSE_ECHO" not in str(exc)
            assert 1 <= OverflowHandler.calls <= 2, "context errors must not retry at lower parallelism"
            checkpoints = list(m.vector_progress_dir().glob("*.json"))
            assert len(checkpoints) == 1
            checkpoint = json.loads(checkpoints[0].read_text())
            assert checkpoint["embedding_input_bytes"] == 992
            assert checkpoint["embedding_parallel_fallbacks"] == []
            assert all("PRIVATE_RESPONSE_ECHO" not in log.read_text()
                       for log in (m.state_root() / "errors").glob("*.json"))
        finally:
            m.embedding_route_info = old_route
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)


def test_embedding_safety_split_retains_selected_unicode(m):
    text = "先頭🪷" + "abcdef0123456789 漢字 " * 100 + "終端"
    rows = m.byte_bounded_embedding_rows([("parent", text, {"embedding_kind": "chunk_content"})], 120)
    assert len(rows) > 1
    assert all(len(part.encode()) <= 120 for _id, part, _meta in rows)
    # Check every original short span survives at least one overlapping window.
    assert all(any(text[pos:pos + 8] in part for _id, part, _meta in rows)
               for pos in range(len(text) - 7))
    assert len({row_id for row_id, _part, _meta in rows}) == len(rows)
    assert all(meta["embedding_input_sha256"] == m.sha256_hex(part.encode())
               for _id, part, meta in rows)


def test_model_errors_have_private_diagnostics_and_red_scrollback(m):
    detail = ('vector refresh failed: embedding request failed: model endpoint returned HTTP 400: '
              '{"error":{"type":"exceed_context_size_error","n_prompt_tokens":1165,"n_ctx":1024,'
              '"message":"PRIVATE_RESPONSE_ECHO"}}\nmotoko-model status:\nsocket=active\nproxy_unit=synthetic.service')
    with isolated_state() as tmp:
        ui = object.__new__(m.MotokoTui)
        ui.messages = []
        ui.events = m.collections.deque([("study_done", ["catalog refreshed", detail])])
        ui.events_lock = m.threading.Lock()
        ui.cwd_indexing = False
        ui.study_running = True
        ui.study_status = "bg-heavy: vectorizing(model)"
        ui.study_last_note = ""
        ui.maybe_start_queued_prompt = lambda: False
        ui.drain_events()
        assert len(ui.messages) == 1 and ui.messages[0]["role"] == "error"
        message = ui.messages[0]["content"]
        assert "1165 tokens; limit 1024" in message
        assert "socket=" not in message and "proxy_unit=" not in message
        assert "PRIVATE_RESPONSE_ECHO" not in message and "\n" not in message
        assert not ui.study_last_note and not ui.study_running
        logs = list((m.state_root() / "errors").glob("*.json"))
        assert len(logs) == 1
        log = json.loads(logs[0].read_text())
        assert "proxy_unit=synthetic.service" in log["detail"]
        assert "PRIVATE_RESPONSE_ECHO" not in log["detail"]
        assert logs[0].stat().st_mode & 0o777 == 0o600
        assert logs[0].parent.stat().st_mode & 0o777 == 0o700
        ui.append("user", "Continue the conversation")
        assert ui.messages[-2]["role"] == "error" and ui.messages[-1]["role"] == "user"
        assert m.model_context_overflow_error(SystemExit(message))
        # Re-reporting an already logged model error keeps its reference.
        assert m.record_error_diagnostic(message) == message
        assert len(list(logs[0].parent.glob("*.json"))) == 1
        old_style = m.render_message_display_lines.__globals__["style"]
        try:
            m.render_message_display_lines.__globals__["style"] = lambda text, *colors: f"<red>{text}</red>" if "red" in colors else text
            lines = m.render_message_display_lines({"role": "error", "content": "Failure detail"}, 100, assistant_color="purple")
            assert any("<red>Failure detail</red>" in line for line in lines)
        finally:
            m.render_message_display_lines.__globals__["style"] = old_style


def test_embedding_vector_store_splits_long_chunks_with_parent_mapping(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    old_input_chars = os.environ.get("MOTOKO_EMBEDDING_INPUT_CHARS")
    old_max_parts = os.environ.get("MOTOKO_EMBEDDING_MAX_PARTS_PER_CHUNK")
    old_batch = os.environ.get("MOTOKO_EMBEDDING_BATCH_SIZE")
    EmbeddingHandler.payloads = []
    EmbeddingHandler.paths = []
    server = None
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        os.environ["MOTOKO_EMBEDDING_INPUT_CHARS"] = "700"
        os.environ["MOTOKO_EMBEDDING_MAX_PARTS_PER_CHUNK"] = "6"
        os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = "2"
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            content = "alpha start " + ("middle planning context " * 120) + " omega tail deadline"
            path = docs / "long.org"
            path.write_text(content, encoding="utf-8")
            index = {
                "id": "long-embedding-index",
                "name": "docs",
                "root": str(docs),
                "glob": m.AUTO_INDEX_GLOB,
                "created": "2026-05-21T10:00:00+00:00",
                "files": [
                    {
                        "path": str(path),
                        "source_fingerprint": m.source_fingerprint(path),
                        "summary": "Long planning note with a deadline near the tail.",
                        "chunks": [
                            {
                                "chunk": 7,
                                "summary": "Long chunk that must preserve head and tail retrieval evidence.",
                                "content": content,
                                "content_bytes": len(content.encode("utf-8")),
                                "content_sha256": m.sha256_hex(content.encode("utf-8")),
                            }
                        ],
                    }
                ],
            }
            current_index_fixture(m, index)
            server = ThreadingHTTPServer(("127.0.0.1", 0), EmbeddingHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen3-embedding-0b6": {
                        "kind": "embedding",
                        "endpoint": f"http://127.0.0.1:{server.server_port}/v1/embeddings",
                        "modelId": "qwen3-embedding-0.6b-q8-0",
                        "tasks": ["embedding", "vector_index", "vector_query"],
                        "endpoint_paths": ["/v1/embeddings"],
                        "embedding_dimensions": 4,
                        "maxParallel": 2,
                        "openai_compatible": True,
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            m.atomic_write(m.index_path("long-embedding-index"), json.dumps(index, ensure_ascii=False) + "\n")

            store = m.build_vector_store("long-embedding-index", method=m.EMBEDDING_VECTOR_METHOD)

            payload_inputs = []
            for payload in EmbeddingHandler.payloads:
                inputs = payload.get("input", [])
                payload_inputs.extend(inputs if isinstance(inputs, list) else [inputs])
            assert store["row_count"] > 1
            assert store["embedding_input_schema"] == m.EMBEDDING_INPUT_SCHEMA_VERSION
            assert all(len(str(text)) <= 700 for text in payload_inputs)
            assert any("alpha start" in str(text).lower() for text in payload_inputs)
            assert any("omega tail deadline" in str(text).lower() for text in payload_inputs)
            assert all(row["path"] == str(path) and row["chunk"] == 7 for row in store["rows"])
            raw_rows = [row for row in store["rows"] if row["kind"] == "raw_chunk_embedding"]
            assert raw_rows
            assert all(row["embedding_kind"] == "chunk_content" for row in raw_rows)
            assert max(row["embedding_part"] for row in raw_rows) == len(raw_rows)
            assert any(row["kind"] == "evidence_embedding" for row in store["rows"])
            assert m.vector_store_freshness(store)[0] == "fresh"
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model
        if old_input_chars is None:
            os.environ.pop("MOTOKO_EMBEDDING_INPUT_CHARS", None)
        else:
            os.environ["MOTOKO_EMBEDDING_INPUT_CHARS"] = old_input_chars
        if old_max_parts is None:
            os.environ.pop("MOTOKO_EMBEDDING_MAX_PARTS_PER_CHUNK", None)
        else:
            os.environ["MOTOKO_EMBEDDING_MAX_PARTS_PER_CHUNK"] = old_max_parts
        if old_batch is None:
            os.environ.pop("MOTOKO_EMBEDDING_BATCH_SIZE", None)
        else:
            os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = old_batch


def test_embedding_vector_store_parallelizes_batches(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    old_batch = os.environ.get("MOTOKO_EMBEDDING_BATCH_SIZE")
    old_parallel = os.environ.get("MOTOKO_EMBEDDING_PARALLEL")
    SlowEmbeddingHandler.payloads = []
    SlowEmbeddingHandler.paths = []
    SlowEmbeddingHandler.active = 0
    SlowEmbeddingHandler.max_active = 0
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = "2"
        os.environ.pop("MOTOKO_EMBEDDING_PARALLEL", None)
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            files = []
            for idx in range(12):
                path = docs / f"note-{idx}.org"
                content = f"* Alpha {idx}\nBeta gamma note {idx}.\n"
                path.write_text(content, encoding="utf-8")
                files.append(
                    {
                        "path": str(path),
                        "source_fingerprint": m.source_fingerprint(path),
                        "summary": f"Alpha note {idx}.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": f"Alpha beta gamma chunk {idx}.",
                                "content": content,
                                "content_sha256": m.sha256_hex(content.encode("utf-8")),
                            }
                        ],
                    }
                )
            index = {
                "id": "parallel-embedding-index",
                "name": "docs",
                "root": str(docs),
                "glob": m.AUTO_INDEX_GLOB,
                "created": "2026-05-21T10:00:00+00:00",
                "corpus_summary": "Parallel embedding route test corpus.",
                "files": files,
            }
            current_index_fixture(m, index)
            server = ThreadingHTTPServer(("127.0.0.1", 0), SlowEmbeddingHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen3-embedding-0b6": {
                        "kind": "embedding",
                        "endpoint": f"http://127.0.0.1:{server.server_port}/v1/embeddings",
                        "modelId": "qwen3-embedding-0.6b-q8-0",
                        "tasks": ["embedding", "vector_index", "vector_query"],
                        "endpoint_paths": ["/v1/embeddings"],
                        "embedding_dimensions": 4,
                        "maxParallel": 3,
                        "openai_compatible": True,
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            m.atomic_write(m.index_path("parallel-embedding-index"), json.dumps(index, ensure_ascii=False) + "\n")

            store = m.build_vector_store("parallel-embedding-index", method=m.EMBEDDING_VECTOR_METHOD)

            raw_rows = [row for row in store["rows"] if row["kind"] == "raw_chunk_embedding"]
            assert len(raw_rows) == 12
            assert store["row_count"] >= 12
            assert store["embedding_batch_count"] >= 6
            assert store["embedding_parallelism"] == 3
            assert SlowEmbeddingHandler.max_active >= 2
            assert len(SlowEmbeddingHandler.payloads) >= 6
            server.shutdown()
            server.server_close()
    finally:
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model
        if old_batch is None:
            os.environ.pop("MOTOKO_EMBEDDING_BATCH_SIZE", None)
        else:
            os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = old_batch
        if old_parallel is None:
            os.environ.pop("MOTOKO_EMBEDDING_PARALLEL", None)
        else:
            os.environ["MOTOKO_EMBEDDING_PARALLEL"] = old_parallel


def test_embedding_parallelism_allows_32_cap(m):
    old_parallel = os.environ.get("MOTOKO_EMBEDDING_PARALLEL")
    old_batch = os.environ.get("MOTOKO_EMBEDDING_BATCH_SIZE")
    old_batches_per_worker = os.environ.get("MOTOKO_EMBEDDING_BATCHES_PER_WORKER")
    try:
        os.environ.pop("MOTOKO_EMBEDDING_PARALLEL", None)
        os.environ.pop("MOTOKO_EMBEDDING_BATCH_SIZE", None)
        os.environ.pop("MOTOKO_EMBEDDING_BATCHES_PER_WORKER", None)
        assert m.embedding_parallelism({"max_parallel": 32}, 64) == 32
        assert m.embedding_parallelism({"max_parallel": 64}, 64) == 32
        assert m.embedding_parallelism({"max_parallel": 32}, 8) == 8
        assert m.embedding_batch_size({"max_parallel": 32}, 138) == 1
        assert m.embedding_batch_size({"max_parallel": 32}, 1000) == 7
        os.environ["MOTOKO_EMBEDDING_PARALLEL"] = "40"
        assert m.embedding_parallelism({"max_parallel": 32}, 64) == 32
        os.environ["MOTOKO_EMBEDDING_PARALLEL"] = "6"
        assert m.embedding_parallelism({"max_parallel": 32}, 64) == 6
        assert m.embedding_batch_size({"max_parallel": 32}, 1000) == 41
        os.environ["MOTOKO_EMBEDDING_PARALLEL"] = "32"
        os.environ["MOTOKO_EMBEDDING_BATCHES_PER_WORKER"] = "2"
        assert m.embedding_batch_size({"max_parallel": 32}, 138) == 2
        os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = "9"
        assert m.embedding_batch_size({"max_parallel": 32}, 138) == 9
    finally:
        if old_parallel is None:
            os.environ.pop("MOTOKO_EMBEDDING_PARALLEL", None)
        else:
            os.environ["MOTOKO_EMBEDDING_PARALLEL"] = old_parallel
        if old_batch is None:
            os.environ.pop("MOTOKO_EMBEDDING_BATCH_SIZE", None)
        else:
            os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = old_batch
        if old_batches_per_worker is None:
            os.environ.pop("MOTOKO_EMBEDDING_BATCHES_PER_WORKER", None)
        else:
            os.environ["MOTOKO_EMBEDDING_BATCHES_PER_WORKER"] = old_batches_per_worker


def test_retrieval_vector_query_uses_short_worker_timeouts(m):
    old_timeout = os.environ.get("MOTOKO_RETRIEVAL_MODEL_TIMEOUT")
    old_socket_timeout = os.environ.get("MOTOKO_RETRIEVAL_SOCKET_ACTIVATION_TIMEOUT")
    old_embed = m.embed_texts
    calls = []
    try:
        os.environ["MOTOKO_RETRIEVAL_MODEL_TIMEOUT"] = "7"
        os.environ["MOTOKO_RETRIEVAL_SOCKET_ACTIVATION_TIMEOUT"] = "8"

        def fake_embed(texts, **kwargs):
            calls.append(kwargs)
            return [[1.0, 0.0] for _text in texts], {"catalog_route": "embed-test"}

        m.embed_texts = fake_embed
        store = {
            "id": "short-timeout-store",
            "source_boundary": m.SOURCE_BOUNDARY_VERSION,
            "method": m.EMBEDDING_VECTOR_METHOD,
            "embedding_route": {"catalog_route": "embed-test"},
            "rows": [
                {
                    "id": "row1",
                    "path": "/tmp/sample-journal.org",
                    "chunk": 1,
                    "vector": [1.0, 0.0],
                    "summary": "latest logbook day",
                }
            ],
        }
        report = m.query_vector_store_for_retrieval(store, "latest logbook", limit=1, rerank=False)
        assert report["rows"]
        assert calls[0]["timeout"] == 7
        assert calls[0]["socket_activation_min_timeout"] == 8
    finally:
        m.embed_texts = old_embed
        if old_timeout is None:
            os.environ.pop("MOTOKO_RETRIEVAL_MODEL_TIMEOUT", None)
        else:
            os.environ["MOTOKO_RETRIEVAL_MODEL_TIMEOUT"] = old_timeout
        if old_socket_timeout is None:
            os.environ.pop("MOTOKO_RETRIEVAL_SOCKET_ACTIVATION_TIMEOUT", None)
        else:
            os.environ["MOTOKO_RETRIEVAL_SOCKET_ACTIVATION_TIMEOUT"] = old_socket_timeout


def test_embedding_vector_store_stale_when_route_model_changes(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    EmbeddingHandler.payloads = []
    EmbeddingHandler.paths = []
    server = None
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            content = "* TODO Refresh vectors\n"
            path = docs / "sample-planning.org"
            path.write_text(content, encoding="utf-8")
            index = {
                "id": "embedding-stale-index",
                "name": "docs",
                "root": str(docs),
                "glob": m.AUTO_INDEX_GLOB,
                "created": "2026-05-21T10:00:00+00:00",
                "files": [
                    {
                        "path": str(path),
                        "source_fingerprint": m.source_fingerprint(path),
                        "summary": "Task file.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Refresh vector store task.",
                                "content": content,
                                "content_sha256": m.sha256_hex(content.encode("utf-8")),
                            }
                        ],
                    }
                ],
            }
            current_index_fixture(m, index)
            server = ThreadingHTTPServer(("127.0.0.1", 0), EmbeddingHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def write_catalog(model_id: str, dims: int = 4) -> None:
                catalog = {
                    "realm": "work",
                    "manager": {"kind": "systemd-socket-worker"},
                    "routes": {
                        "qwen3-embedding-0b6": {
                            "kind": "embedding",
                            "endpoint": f"http://127.0.0.1:{server.server_port}/v1/embeddings",
                            "modelId": model_id,
                            "tasks": ["embedding", "vector_index", "vector_query"],
                            "endpoint_paths": ["/v1/embeddings"],
                            "embedding_dimensions": dims,
                            "maxParallel": 2,
                            "openai_compatible": True,
                        }
                    },
                }
                m.ensure_private_dir(m.config_root())
                m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")

            write_catalog("qwen3-embedding-0.6b-q8-0")
            m.atomic_write(m.index_path("embedding-stale-index"), json.dumps(index, ensure_ascii=False) + "\n")
            store = m.build_vector_store("embedding-stale-index", method=m.EMBEDDING_VECTOR_METHOD)
            assert m.vector_store_freshness(store)[0] == "fresh"

            write_catalog("qwen3-embedding-0.6b-q6-k")
            status, warnings = m.vector_store_freshness(store)
            assert status == "stale"
            assert any("embedding model changed" in warning for warning in warnings)

            write_catalog("qwen3-embedding-0.6b-q6-k", dims=8)
            store["embedding_route"]["model"] = "qwen3-embedding-0.6b-q6-k"
            status, warnings = m.vector_store_freshness(store)
            assert status == "stale"
            assert any("dimensions" in warning for warning in warnings)
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_vector_doctor_reports_embedding_parallelism_without_private_rows(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    old_parallel = os.environ.get("MOTOKO_EMBEDDING_PARALLEL")
    old_batch = os.environ.get("MOTOKO_EMBEDDING_BATCH_SIZE")
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        os.environ.pop("MOTOKO_EMBEDDING_PARALLEL", None)
        os.environ.pop("MOTOKO_EMBEDDING_BATCH_SIZE", None)
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            path = docs / "sample-planning.org"
            content = "* TODO Vector doctor\n"
            path.write_text(content, encoding="utf-8")
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen3-embedding-0b6": {
                        "kind": "embedding",
                        "endpoint": "http://127.0.0.1:65530/v1/embeddings",
                        "modelId": "qwen3-embedding-0.6b-q8-0",
                        "tasks": ["embedding", "vector_index", "vector_query"],
                        "endpoint_paths": ["/v1/embeddings"],
                        "embedding_dimensions": 1024,
                        "maxParallel": 32,
                        "openai_compatible": True,
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            index = {
                "id": "vector-doctor-index",
                "name": "docs",
                "root": str(docs),
                "glob": m.AUTO_INDEX_GLOB,
                "created": "2026-05-31T00:00:00+00:00",
                "files": [
                    {
                        "path": str(path),
                        "source_fingerprint": m.source_fingerprint(path),
                        "summary": "Vector doctor task file.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Vector doctor task.",
                                "content": content,
                                "content_sha256": m.sha256_hex(content.encode("utf-8")),
                            }
                        ],
                    }
                ],
            }
            m.atomic_write(m.index_path("vector-doctor-index"), json.dumps(index, ensure_ascii=False) + "\n")

            report = m.format_vector_doctor("vector-doctor-index")
            assert "vector doctor: embedding refresh throughput" in report
            assert "declared maxParallel: 32" in report
            assert "candidate rows:" in report
            assert "about 963 MiB VRAM can be normal" in report
    finally:
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model
        if old_parallel is None:
            os.environ.pop("MOTOKO_EMBEDDING_PARALLEL", None)
        else:
            os.environ["MOTOKO_EMBEDDING_PARALLEL"] = old_parallel
        if old_batch is None:
            os.environ.pop("MOTOKO_EMBEDDING_BATCH_SIZE", None)
        else:
            os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = old_batch


def test_embedding_vector_store_resumes_saved_progress(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    old_batch = os.environ.get("MOTOKO_EMBEDDING_BATCH_SIZE")
    old_parallel = os.environ.get("MOTOKO_EMBEDDING_PARALLEL")
    EmbeddingHandler.payloads = []
    EmbeddingHandler.paths = []
    server = None
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = "1"
        os.environ["MOTOKO_EMBEDDING_PARALLEL"] = "1"
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            files = []
            for idx in range(3):
                path = docs / f"task-{idx}.org"
                content = f"* TODO Vector task {idx}\n"
                path.write_text(content, encoding="utf-8")
                files.append(
                    {
                        "path": str(path),
                        "source_fingerprint": m.source_fingerprint(path),
                        "summary": f"Vector task {idx}.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": f"Vector task chunk {idx}.",
                                "content": content,
                                "content_sha256": m.sha256_hex(content.encode("utf-8")),
                            }
                        ],
                    }
                )
            index = {
                "id": "resume-vector-index",
                "name": "docs",
                "root": str(docs),
                "glob": m.AUTO_INDEX_GLOB,
                "created": "2026-05-21T10:00:00+00:00",
                "files": files,
            }
            current_index_fixture(m, index)
            server = ThreadingHTTPServer(("127.0.0.1", 0), EmbeddingHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen3-embedding-0b6": {
                        "kind": "embedding",
                        "endpoint": f"http://127.0.0.1:{server.server_port}/v1/embeddings",
                        "modelId": "qwen3-embedding-0.6b-q8-0",
                        "tasks": ["embedding", "vector_index", "vector_query"],
                        "endpoint_paths": ["/v1/embeddings"],
                        "embedding_dimensions": 4,
                        "maxParallel": 1,
                        "openai_compatible": True,
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            m.atomic_write(m.index_path("resume-vector-index"), json.dumps(index, ensure_ascii=False) + "\n")

            paused = {"requested": False}
            progress_messages = []
            initial_checkpoint_seen = {"seen": False}

            def pause_after_first_batch(message: str) -> None:
                progress_messages.append(message)
                if "rows 0/" in message:
                    progress_files = list(m.vector_progress_dir().glob("*.json"))
                    assert len(progress_files) == 1
                    progress = json.loads(progress_files[0].read_text(encoding="utf-8"))
                    assert progress["completed_rows"] == 0
                    assert progress["expected_rows"] >= 3
                    initial_checkpoint_seen["seen"] = True
                elif not paused["requested"]:
                    paused["requested"] = True
                    m.request_work_pause("test")

            try:
                m.build_vector_store_from_index(
                    index,
                    method=m.EMBEDDING_VECTOR_METHOD,
                    progress_callback=pause_after_first_batch,
                )
                raise AssertionError("expected vector build to pause")
            except m.WorkPaused:
                pass

            assert initial_checkpoint_seen["seen"]
            progress_files = list(m.vector_progress_dir().glob("*.json"))
            assert len(progress_files) == 1
            progress = json.loads(progress_files[0].read_text(encoding="utf-8"))
            assert progress["completed_rows"] == 1
            assert "eta_seconds" in progress
            assert progress["elapsed_seconds"] >= 0
            assert any("eta" in message for message in progress_messages)
            assert any("elapsed" in message for message in progress_messages)

            store = m.build_vector_store("resume-vector-index", method=m.EMBEDDING_VECTOR_METHOD)
            raw_rows = [row for row in store["rows"] if row["kind"] == "raw_chunk_embedding"]
            assert len(raw_rows) == 3
            assert store["row_count"] >= 3
            assert len(EmbeddingHandler.payloads) >= 3
            assert list(m.vector_progress_dir().glob("*.json")) == []
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model
        if old_batch is None:
            os.environ.pop("MOTOKO_EMBEDDING_BATCH_SIZE", None)
        else:
            os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = old_batch
        if old_parallel is None:
            os.environ.pop("MOTOKO_EMBEDDING_PARALLEL", None)
        else:
            os.environ["MOTOKO_EMBEDDING_PARALLEL"] = old_parallel


def test_background_study_pauses_when_vector_refresh_pauses(m):
    old_refresh_vector_stores = m.refresh_vector_stores
    old_vector_refresh = os.environ.get("MOTOKO_BACKGROUND_VECTOR_REFRESH")
    old_vector_limit = os.environ.get("MOTOKO_BACKGROUND_VECTOR_REFRESH_LIMIT")
    try:
        os.environ["MOTOKO_BACKGROUND_VECTOR_REFRESH"] = "1"
        os.environ["MOTOKO_BACKGROUND_VECTOR_REFRESH_LIMIT"] = "1"
        with isolated_state():
            conv = m.new_conversation("Paused vector")
            conv["id"] = "paused-vector"
            phases = []
            calls = []

            def fake_refresh_vector_stores(**kwargs):
                calls.append(kwargs)
                phase_callback = kwargs.get("phase_callback")
                if phase_callback is not None:
                    phase_callback("bg-heavy: vectorizing(model) paused-test")
                return {
                    "schema": "vector-refresh-v1",
                    "created": "2026-06-18T00:00:00+00:00",
                    "method": m.EMBEDDING_VECTOR_METHOD,
                    "status": "paused",
                    "built": 0,
                    "items": [
                        {
                            "status": "paused",
                            "index": "paused-index",
                            "name": "docs",
                            "note": "vectorization paused at durable checkpoint",
                            "progress_id": "progress-abc",
                        }
                    ],
                }

            m.refresh_vector_stores = fake_refresh_vector_stores
            try:
                m.background_study_step(conv, phase_callback=phases.append, manual=True)
            except m.WorkPaused as exc:
                assert "background catch-up paused during vector refresh" in str(exc)
                assert exc.work_id == "progress-abc"
                assert exc.work_kind == "vector"
            else:
                raise AssertionError("background study should pause when vector refresh pauses")

            assert calls
            assert any("paused-test" in phase for phase in phases)
            state = m.read_study_state()
            assert state["status"] == "paused"
            assert state["phase"] == "study: paused"
            assert state["child_work_id"] == "progress-abc"
            assert state["child_work_kind"] == "vector"
            assert any(
                "background catch-up paused during vector refresh" in note
                for note in state.get("notes", [])
            )
    finally:
        m.refresh_vector_stores = old_refresh_vector_stores
        if old_vector_refresh is None:
            os.environ.pop("MOTOKO_BACKGROUND_VECTOR_REFRESH", None)
        else:
            os.environ["MOTOKO_BACKGROUND_VECTOR_REFRESH"] = old_vector_refresh
        if old_vector_limit is None:
            os.environ.pop("MOTOKO_BACKGROUND_VECTOR_REFRESH_LIMIT", None)
        else:
            os.environ["MOTOKO_BACKGROUND_VECTOR_REFRESH_LIMIT"] = old_vector_limit


def test_embedding_vector_store_reuses_unchanged_rows_across_index_refresh(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    old_batch = os.environ.get("MOTOKO_EMBEDDING_BATCH_SIZE")
    old_parallel = os.environ.get("MOTOKO_EMBEDDING_PARALLEL")
    EmbeddingHandler.payloads = []
    EmbeddingHandler.paths = []
    server = None
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = "1"
        os.environ["MOTOKO_EMBEDDING_PARALLEL"] = "1"
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            alpha_path = docs / "alpha.org"
            beta_path = docs / "beta.org"
            alpha_content = "* TODO Alpha vector task\nDEADLINE: <2026-05-30 Sat>\n"
            beta_content = "* TODO Beta vector task\n"
            alpha_path.write_text(alpha_content, encoding="utf-8")
            beta_path.write_text(beta_content, encoding="utf-8")

            def file_item(path: pathlib.Path, content: str, summary: str) -> dict:
                return {
                    "path": str(path),
                    "source_fingerprint": m.source_fingerprint(path),
                    "summary": summary,
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": summary,
                            "content": content,
                            "content_sha256": m.sha256_hex(content.encode("utf-8")),
                        }
                    ],
                }

            index1 = {
                "id": "incremental-vector-index-1",
                "name": "docs",
                "root": str(docs),
                "glob": m.AUTO_INDEX_GLOB,
                "created": "2026-05-21T10:00:00+00:00",
                "files": [
                    file_item(alpha_path, alpha_content, "Alpha vector task."),
                    file_item(beta_path, beta_content, "Beta vector task."),
                ],
            }
            current_index_fixture(m, index1)
            server = ThreadingHTTPServer(("127.0.0.1", 0), EmbeddingHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen3-embedding-0b6": {
                        "kind": "embedding",
                        "endpoint": f"http://127.0.0.1:{server.server_port}/v1/embeddings",
                        "modelId": "qwen3-embedding-0.6b-q8-0",
                        "tasks": ["embedding", "vector_index", "vector_query"],
                        "endpoint_paths": ["/v1/embeddings"],
                        "embedding_dimensions": 4,
                        "maxParallel": 1,
                        "openai_compatible": True,
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            m.atomic_write(m.index_path(index1["id"]), json.dumps(index1, ensure_ascii=False) + "\n")

            store1 = m.build_vector_store(index1["id"], method=m.EMBEDDING_VECTOR_METHOD)
            assert store1["row_count"] >= 4
            assert store1["vector_row_id_schema"] == m.VECTOR_ROW_ID_SCHEMA_VERSION

            beta_content_2 = "* TODO Beta vector task changed\nDEADLINE: <2026-06-01 Mon>\n"
            beta_path.write_text(beta_content_2, encoding="utf-8")
            index2 = {
                "id": "incremental-vector-index-2",
                "name": "docs",
                "root": str(docs),
                "glob": m.AUTO_INDEX_GLOB,
                "created": "2026-05-22T10:00:00+00:00",
                "files": [
                    file_item(alpha_path, alpha_content, "Alpha vector task."),
                    file_item(beta_path, beta_content_2, "Beta vector task changed."),
                ],
            }
            current_index_fixture(m, index2)
            m.atomic_write(m.index_path(index2["id"]), json.dumps(index2, ensure_ascii=False) + "\n")
            due, reason = m.vector_store_due(index2, method=m.EMBEDDING_VECTOR_METHOD)
            assert due is True
            assert "reusable family vector store" in reason

            EmbeddingHandler.payloads = []
            phases = []
            store2 = m.build_vector_store_from_index(
                index2,
                method=m.EMBEDDING_VECTOR_METHOD,
                progress_callback=phases.append,
            )

            model_inputs = []
            for payload in EmbeddingHandler.payloads:
                inputs = payload.get("input", [])
                model_inputs.extend(inputs if isinstance(inputs, list) else [inputs])
            assert store2["source_index"]["id"] == index2["id"]
            assert store2["source_index"]["family_key"] == m.index_family_key(index2)
            assert store2["embedding_reuse_store_id"] == store1["id"]
            assert store2["embedding_refresh_mode"] == "incremental"
            assert store2["embedding_previous_store_reused_rows"] >= 2
            assert store2["embedding_superseded_rows"] >= 1
            assert len(model_inputs) == store2["embedding_embedded_rows"]
            assert store2["embedding_embedded_rows"] < store2["row_count"]
            assert m.vector_store_freshness(store2)[0] == "fresh"
            assert phases
            assert any("incremental" in phase for phase in phases)
            assert any(f"reuse {store2['embedding_reused_rows']}" in phase for phase in phases)
            assert any(f"new {store2['embedding_embedded_rows']}" in phase for phase in phases)

            alpha_rows_1 = {
                row["id"]: row
                for row in store1["rows"]
                if row.get("path") == str(alpha_path)
            }
            alpha_rows_2 = {
                row["id"]: row
                for row in store2["rows"]
                if row.get("path") == str(alpha_path)
            }
            assert alpha_rows_1
            assert alpha_rows_1.keys() <= alpha_rows_2.keys()
            for row_id, row in alpha_rows_1.items():
                assert alpha_rows_2[row_id]["vector"] == row["vector"]
                assert alpha_rows_2[row_id]["index"] == index2["id"]
            server.shutdown()
            server.server_close()
            server = None
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model
        if old_batch is None:
            os.environ.pop("MOTOKO_EMBEDDING_BATCH_SIZE", None)
        else:
            os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = old_batch
        if old_parallel is None:
            os.environ.pop("MOTOKO_EMBEDDING_PARALLEL", None)
        else:
            os.environ["MOTOKO_EMBEDDING_PARALLEL"] = old_parallel


def test_diagnose_safe_redacts_private_progress_metadata(m):
    with isolated_state():
        m.ensure_private_dir(m.indexes_dir())
        m.ensure_vector_progress_dir()
        old_time = (
            m._dt.datetime.now(m._dt.timezone.utc) - m._dt.timedelta(minutes=10)
        ).astimezone().isoformat(timespec="seconds")
        m.write_study_state(
            {
                "updated": old_time,
                "status": "running",
                "phase": "bg-heavy: vectorizing(model) private-notes batch 1/9 rows 2/20 eta 2m",
                "notes": ["private sample-journal.org note"],
            }
        )
        index_progress = {
            "id": "secret-index-logbook",
            "kind": "index",
            "status": "running",
            "phase": "summarizing chunk",
            "root": "/home/example-user/Documents/private-notes",
            "name": "private-notes",
            "current_file": "/home/example-user/Documents/private-notes/sample-journal.org",
            "last_model_label": "/home/example-user/Documents/private-notes/sample-journal.org chunk 1",
            "error": "private filename sample-journal.org",
            "updated": old_time,
            "elapsed_seconds": 30,
            "eta_seconds": 120,
            "total_files": 3,
            "completed_files": 1,
            "estimated_chunks": 8,
            "completed_chunks": 2,
            "estimated_model_calls": 12,
            "completed_model_calls": 3,
            "percent": 25,
            "model_route": m.MODEL_ROUTE_INDEX_CHUNK,
            "background_lane": "small-model",
        }
        m.atomic_write(
            m.index_progress_path(index_progress["id"]),
            json.dumps(index_progress, ensure_ascii=False) + "\n",
        )
        vector_progress = {
            "schema": m.VECTOR_PROGRESS_SCHEMA_VERSION,
            "id": "embedding-secret-logbook-private-notes",
            "updated": old_time,
            "source_index": {
                "id": "secret-index-logbook",
                "name": "private-notes",
                "root": "/home/example-user/Documents/private-notes",
            },
            "embedding_route": {
                "catalog_route": "qwen3-embedding-0b6",
                "model": "qwen3-embedding-0.6b",
            },
            "embedding_batch_size": 2,
            "embedding_requested_parallelism": 4,
            "embedding_parallelism": 4,
            "embedding_parallel_fallbacks": [],
            "expected_rows": 10,
            "completed_rows": 4,
            "elapsed_seconds": 360,
            "eta_seconds": 90,
            "rows": [
                {
                    "id": "private-row",
                    "path": "/home/example-user/Documents/private-notes/sample-journal.org",
                    "summary": "private summary text",
                    "evidence_excerpt": "private excerpt",
                    "vector": [0.1, 0.2],
                }
            ],
        }
        m.atomic_write(
            m.vector_progress_path(vector_progress["id"]),
            json.dumps(vector_progress, ensure_ascii=False) + "\n",
        )
        old_route_state = m.safe_model_route_state
        try:
            m.safe_model_route_state = lambda route: f"route={route} socket=inactive backend=inactive"
            report = m.format_diagnose_safe()
        finally:
            m.safe_model_route_state = old_route_state

        assert "safe diagnose: diagnose-safe-v1" in report
        assert "kind=index" in report
        assert "kind=vector" in report
        assert "state=stale" in report
        assert "rows=4/10" in report
        assert "elapsed=6m00s" in report
        assert "files=1/3" in report
        assert "route=qwen3-embedding-0b6" in report
        for private_text in [
            "secret",
            "private-notes",
            "logbook",
            "/home/example-user",
            "private summary",
            "private excerpt",
            "private filename",
        ]:
            assert private_text not in report


def test_catalog_diagnose_is_content_free(m):
    with isolated_state() as tmp:
        docs = tmp / "secret-docs"
        docs.mkdir()
        note = docs / "secret-sample-journal.org"
        note.write_text("* Private sample marker\n", encoding="utf-8")
        index = {
            "id": "secret-index-logbook",
            "name": "secret-docs",
            "root": str(docs.resolve()),
            "created": m.now(),
            "corpus_summary": "private summary",
            "files": [
                {
                    "path": str(note.resolve()),
                    "source_fingerprint": m.source_fingerprint(note),
                    "chunks": [
                        {
                            "id": "000001.000001",
                            "chunk": 1,
                            "content": "Private sample marker",
                            "content_sha256": m.sha256_hex(b"Private sample marker"),
                        }
                    ],
                }
            ],
        }
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False) + "\n")

        report = m.catalog_diagnose_report(audit_artifacts=True)
        rendered = m.format_catalog_diagnose_report(report)

        assert report["schema"] == "catalog-diagnose-v1"
        assert "total_ms" in report
        assert report["indexes"][0]["files"] == 1
        assert "metadata_staleness_ms" in report["indexes"][0]
        assert "artifact_audit_ms" in report["indexes"][0]
        for private_text in [
            "secret",
            "logbook",
            "sample marker",
            "Private",
            str(docs),
            str(note),
        ]:
            assert private_text not in json.dumps(report, ensure_ascii=False)
            assert private_text not in rendered


def test_index_artifact_warnings_resolve_duplicates_without_per_chunk_scan(m):
    with isolated_state():
        digest = m.sha256_hex(b"shared chunk")
        source_index = {
            "id": "source-index",
            "name": "docs",
            "root": "/tmp/docs",
            "created": m.now(),
            "files": [
                {
                    "path": "/tmp/docs/source.org",
                    "chunks": [
                        {
                            "id": "000001.000001",
                            "chunk": 1,
                            "content": "shared chunk",
                            "content_sha256": digest,
                        }
                    ],
                }
            ],
        }
        duplicate_index = {
            "id": "duplicate-index",
            "name": "docs",
            "root": "/tmp/docs",
            "created": m.now(),
            "files": [
                {
                    "path": "/tmp/docs/duplicate.org",
                    "chunks": [
                        {
                            "id": "000001.000001",
                            "chunk": 1,
                            "duplicate_of_existing_index": True,
                            "content_sha256": digest,
                        }
                    ],
                }
            ],
        }
        m.atomic_write(m.index_path(source_index["id"]), json.dumps(source_index, ensure_ascii=False) + "\n")
        m.atomic_write(m.index_path(duplicate_index["id"]), json.dumps(duplicate_index, ensure_ascii=False) + "\n")
        old_find = m.find_existing_chunk_content
        try:
            m.find_existing_chunk_content = lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("artifact audit should not scan per duplicate chunk")
            )
            assert m.index_artifact_warnings(duplicate_index) == []
        finally:
            m.find_existing_chunk_content = old_find


def test_embedding_vector_store_falls_back_from_excess_parallelism(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    old_batch = os.environ.get("MOTOKO_EMBEDDING_BATCH_SIZE")
    old_parallel = os.environ.get("MOTOKO_EMBEDDING_PARALLEL")
    ThrottledEmbeddingHandler.payloads = []
    ThrottledEmbeddingHandler.paths = []
    ThrottledEmbeddingHandler.active = 0
    ThrottledEmbeddingHandler.failures = 0
    ThrottledEmbeddingHandler.max_active = 0
    server = None
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = "1"
        os.environ["MOTOKO_EMBEDDING_PARALLEL"] = "4"
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            files = []
            for idx in range(8):
                path = docs / f"fallback-{idx}.org"
                content = f"* TODO Vector fallback task {idx}\n"
                path.write_text(content, encoding="utf-8")
                files.append(
                    {
                        "path": str(path),
                        "source_fingerprint": m.source_fingerprint(path),
                        "summary": f"Vector fallback task {idx}.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": f"Vector fallback task chunk {idx}.",
                                "content": content,
                                "content_sha256": m.sha256_hex(content.encode("utf-8")),
                            }
                        ],
                    }
                )
            index = {
                "id": "fallback-vector-index",
                "name": "docs",
                "root": str(docs),
                "glob": m.AUTO_INDEX_GLOB,
                "created": "2026-05-21T10:00:00+00:00",
                "files": files,
            }
            current_index_fixture(m, index)
            server = ThreadingHTTPServer(("127.0.0.1", 0), ThrottledEmbeddingHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen3-embedding-0b6": {
                        "kind": "embedding",
                        "endpoint": f"http://127.0.0.1:{server.server_port}/v1/embeddings",
                        "modelId": "qwen3-embedding-0.6b-q8-0",
                        "tasks": ["embedding", "vector_index", "vector_query"],
                        "endpoint_paths": ["/v1/embeddings"],
                        "embedding_dimensions": 4,
                        "maxParallel": 4,
                        "openai_compatible": True,
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            m.atomic_write(m.index_path("fallback-vector-index"), json.dumps(index, ensure_ascii=False) + "\n")

            store = m.build_vector_store("fallback-vector-index", method=m.EMBEDDING_VECTOR_METHOD)

            raw_rows = [row for row in store["rows"] if row["kind"] == "raw_chunk_embedding"]
            assert len(raw_rows) == 8
            assert store["row_count"] >= 8
            assert store["embedding_requested_parallelism"] == 4
            assert store["embedding_parallelism"] == 2
            assert len(store["embedding_parallel_fallbacks"]) == 1
            assert ThrottledEmbeddingHandler.failures >= 1
            assert len(ThrottledEmbeddingHandler.payloads) > len(raw_rows)
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model
        if old_batch is None:
            os.environ.pop("MOTOKO_EMBEDDING_BATCH_SIZE", None)
        else:
            os.environ["MOTOKO_EMBEDDING_BATCH_SIZE"] = old_batch
        if old_parallel is None:
            os.environ.pop("MOTOKO_EMBEDDING_PARALLEL", None)
        else:
            os.environ["MOTOKO_EMBEDDING_PARALLEL"] = old_parallel


def test_vector_query_can_use_catalog_reranker_route(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    socket_path = None
    RerankHandler.payloads = []
    RerankHandler.paths = []
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            first = "* Notes\nAlpha notes about errands.\n"
            second = "* TODO [#A] Priority deadline task\nDEADLINE: <2026-05-22 Fri>\nAlpha notes.\n"
            first_path = docs / "notes.org"
            second_path = docs / "priority.org"
            first_path.write_text(first, encoding="utf-8")
            second_path.write_text(second, encoding="utf-8")
            index = {
                "id": "rerank-index",
                "name": "docs",
                "root": str(docs),
                "glob": m.AUTO_INDEX_GLOB,
                "created": "2026-05-21T10:00:00+00:00",
                "corpus_summary": "Rerank route test corpus.",
                "files": [
                    {
                        "path": str(first_path),
                        "source_fingerprint": m.source_fingerprint(first_path),
                        "summary": "General alpha notes.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "General alpha notes.",
                                "content": first,
                                "content_sha256": m.sha256_hex(first.encode("utf-8")),
                            }
                        ],
                    },
                    {
                        "path": str(second_path),
                        "source_fingerprint": m.source_fingerprint(second_path),
                        "summary": "Priority deadline task notes.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Priority deadline task.",
                                "content": second,
                                "content_sha256": m.sha256_hex(second.encode("utf-8")),
                            }
                        ],
                    },
                ],
            }
            current_index_fixture(m, index)
            socket_path = tmp / "rerank.sock"
            server = UnixHTTPServer(str(socket_path), RerankHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen3-reranker-0b6": {
                        "kind": "reranker",
                        "endpoint": f"unix://{socket_path}",
                        "modelId": "qwen3-reranker-0.6b-q6-k",
                        "tasks": ["reranker", "rerank", "vector_rerank"],
                        "endpoint_paths": ["/v1/rerank"],
                        "maxParallel": 4,
                        "openai_compatible": True,
                    }
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            m.atomic_write(m.index_path("rerank-index"), json.dumps(index, ensure_ascii=False) + "\n")
            store = m.build_vector_store_from_index(index, method=m.LEXICAL_VECTOR_METHOD, write=False)

            report = m.query_vector_store(store, "alpha notes", limit=2, rerank=True)
            assert report["rerank"] is True
            assert report["rerank_route"]["catalog_route"] == "qwen3-reranker-0b6"
            assert report["rows"][0]["path"].endswith("priority.org")
            assert report["rows"][0]["rerank_score"] == 0.95
            assert RerankHandler.paths == ["/v1/rerank"]
            assert RerankHandler.payloads[0]["model"] == "qwen3-reranker-0.6b-q6-k"
            assert len(RerankHandler.payloads[0]["documents"]) == 2
            server.shutdown()
            server.server_close()
    finally:
        if socket_path is not None:
            with contextlib.suppress(OSError):
                pathlib.Path(socket_path).unlink()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model


def test_normal_retrieval_uses_embedding_rerank_by_default(m):
    old_endpoint = os.environ.get("MOTOKO_ENDPOINT")
    old_model = os.environ.get("MOTOKO_MODEL")
    old_rerank = os.environ.get("MOTOKO_VECTOR_RERANK")
    embed_socket = None
    rerank_socket = None
    EmbeddingHandler.payloads = []
    EmbeddingHandler.paths = []
    RerankHandler.payloads = []
    RerankHandler.paths = []
    try:
        os.environ.pop("MOTOKO_ENDPOINT", None)
        os.environ.pop("MOTOKO_MODEL", None)
        os.environ.pop("MOTOKO_VECTOR_RERANK", None)
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            first = "* Notes\nAlpha notes about errands.\n"
            second = "* TODO [#A] Priority deadline task\nDEADLINE: <2026-05-22 Fri>\nAlpha notes.\n"
            first_path = docs / "notes.org"
            second_path = docs / "priority.org"
            first_path.write_text(first, encoding="utf-8")
            second_path.write_text(second, encoding="utf-8")
            index = {
                "id": "default-rerank-index",
                "name": "docs",
                "root": str(docs),
                "glob": m.AUTO_INDEX_GLOB,
                "created": "2026-05-21T10:00:00+00:00",
                "corpus_summary": "Default rerank route test corpus.",
                "files": [
                    {
                        "path": str(first_path),
                        "source_fingerprint": m.source_fingerprint(first_path),
                        "summary": "General alpha notes.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "General alpha notes.",
                                "content": first,
                                "content_sha256": m.sha256_hex(first.encode("utf-8")),
                            }
                        ],
                    },
                    {
                        "path": str(second_path),
                        "source_fingerprint": m.source_fingerprint(second_path),
                        "summary": "Priority deadline task notes.",
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Priority deadline task.",
                                "content": second,
                                "content_sha256": m.sha256_hex(second.encode("utf-8")),
                            }
                        ],
                    },
                ],
            }
            current_index_fixture(m, index)
            embed_socket = tmp / "embed.sock"
            embed_server = UnixHTTPServer(str(embed_socket), EmbeddingHandler)
            embed_thread = threading.Thread(target=embed_server.serve_forever, daemon=True)
            embed_thread.start()
            rerank_socket = tmp / "rerank.sock"
            rerank_server = UnixHTTPServer(str(rerank_socket), RerankHandler)
            rerank_thread = threading.Thread(target=rerank_server.serve_forever, daemon=True)
            rerank_thread.start()
            catalog = {
                "realm": "work",
                "manager": {"kind": "systemd-socket-worker"},
                "routes": {
                    "qwen3-embedding-0b6": {
                        "kind": "embedding",
                        "endpoint": f"unix://{embed_socket}",
                        "modelId": "qwen3-embedding-0.6b-q8-0",
                        "tasks": ["embedding", "vector_index", "vector_query"],
                        "endpoint_paths": ["/v1/embeddings"],
                        "embedding_dimensions": 4,
                        "maxParallel": 4,
                        "openai_compatible": True,
                    },
                    "qwen3-reranker-0b6": {
                        "kind": "reranker",
                        "endpoint": f"unix://{rerank_socket}",
                        "modelId": "qwen3-reranker-0.6b-q6-k",
                        "tasks": ["reranker", "rerank", "vector_rerank"],
                        "endpoint_paths": ["/v1/rerank"],
                        "maxParallel": 4,
                        "openai_compatible": True,
                    },
                },
            }
            m.ensure_private_dir(m.config_root())
            m.atomic_write(m.local_models_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            m.atomic_write(m.index_path("default-rerank-index"), json.dumps(index, ensure_ascii=False) + "\n")
            store = m.build_vector_store("default-rerank-index", method=m.EMBEDDING_VECTOR_METHOD)

            text, sources = m.retrieve_from_index(index, "alpha notes")
            assert "Hybrid retrieval:" in text
            assert RerankHandler.paths
            assert set(RerankHandler.paths) == {"/v1/rerank"}
            index_source = next(source for source in sources if source.get("kind") == "index")
            assert index_source["vector_store"] == store["id"]
            assert index_source["hybrid_rerank_route"] == "qwen3-reranker-0b6"
            assert not index_source.get("hybrid_rerank_fallback")
            chunk_sources = [source for source in sources if source.get("kind") == "chunk"]
            assert chunk_sources[0]["path"].endswith("priority.org")
            assert "lexical" in chunk_sources[0]["retrieval_methods"]
            assert "vector" in chunk_sources[0]["retrieval_methods"]
            assert chunk_sources[0]["rerank_score"] == 0.95
            embed_server.shutdown()
            embed_server.server_close()
            rerank_server.shutdown()
            rerank_server.server_close()
    finally:
        for socket_path in (embed_socket, rerank_socket):
            if socket_path is not None:
                with contextlib.suppress(OSError):
                    pathlib.Path(socket_path).unlink()
        if old_endpoint is None:
            os.environ.pop("MOTOKO_ENDPOINT", None)
        else:
            os.environ["MOTOKO_ENDPOINT"] = old_endpoint
        if old_model is None:
            os.environ.pop("MOTOKO_MODEL", None)
        else:
            os.environ["MOTOKO_MODEL"] = old_model
        if old_rerank is None:
            os.environ.pop("MOTOKO_VECTOR_RERANK", None)
        else:
            os.environ["MOTOKO_VECTOR_RERANK"] = old_rerank


def test_index_limits(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "a.txt").write_text("alpha\n", encoding="utf-8")
        (docs / "b.txt").write_text("bravo\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        config = m.load_config()
        config["index"]["max_files"] = 1
        m.save_config(config)
        try:
            m.plan_document_index(str(docs))
        except SystemExit as exc:
            assert "candidate count" in str(exc)
        else:
            raise AssertionError("max_files should block oversized indexes")

        config["index"]["max_files"] = 10
        config["index"]["max_file_bytes"] = "4B"
        m.save_config(config)
        try:
            m.plan_document_index(str(docs))
        except SystemExit as exc:
            assert "index.max_file_bytes" in str(exc)
        else:
            raise AssertionError("max_file_bytes should block oversized files")


def test_index_progress_state(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "plan.org").write_text("* TODO Plan tomorrow\n", encoding="utf-8")
        (docs / "notes.txt").write_text("alpha\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: "summary"
            events = []
            index = m.build_document_index(str(docs), progress_callback=events.append)
            assert index["id"]
            assert any(event.get("phase") == "summarizing chunk" for event in events)
            assert any(event.get("phase") == "summarizing file" for event in events)
            assert events[-1]["status"] == "completed"
            progress = m.read_index_progress(index["id"])
            assert progress is not None
            assert progress["status"] == "completed"
            assert progress["completed_files"] == 2
            assert progress["completed_model_calls"] >= 5
            assert progress["percent"] == 100
            assert "active index jobs: 0" in m.format_status()
        finally:
            m.quiet_model = old_quiet_model


def test_index_progress_eta_tracks_model_timing(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        first = docs / "a.txt"
        first.write_text("alpha\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        progress = m.begin_index_progress("idx", docs, m.AUTO_INDEX_GLOB, "docs", [first])
        assert progress["estimated_model_calls"] == 3

        m.index_progress_begin_model(progress, "summarizing chunk", "a chunk")
        progress["_current_model_started_monotonic"] = m.time.monotonic() - 12
        m.update_index_progress_estimates(progress)
        assert progress["current_model_elapsed_seconds"] >= 11
        assert "call " not in m.format_index_progress_status(progress)

        m.index_progress_finish_model(progress)
        assert progress["completed_model_calls"] == 1
        assert progress["completed_model_seconds"] >= 11
        assert progress["average_model_call_seconds"] >= 11
        assert "completed model-call timing" == progress["eta_basis"]


def test_summary_block_estimates_expand_progress_total(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        first = docs / "big.txt"
        first.write_text("alpha\n", encoding="utf-8")
        progress = m.begin_index_progress("idx", docs, m.AUTO_INDEX_GLOB, "docs", [first])
        before = progress["estimated_model_calls"]
        blocks = ["x" * m.SUMMARY_INPUT_CHARS for _idx in range(4)]
        expected = m.estimate_summary_block_calls(blocks)
        assert expected > 1
        m.index_progress_reserve_model_calls(
            progress,
            "summarizing file:big",
            expected,
            preplanned_calls=1,
        )
        assert progress["estimated_model_calls"] == before + expected - 1


def test_list_indexes_ignores_progress_files(m):
    with isolated_state():
        index = {
            "id": "idx",
            "name": "docs",
            "root": "/tmp/docs",
            "glob": m.AUTO_INDEX_GLOB,
            "created": m.now(),
            "corpus_summary": "",
            "files": [],
        }
        m.atomic_write(m.index_path("idx"), json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        m.write_index_progress({"id": "idx", "status": "running", "phase": "summarizing chunk"})
        m.write_partial_index(index, status="failed", error="timeout")
        rows = m.list_indexes()
        assert len(rows) == 1
        assert rows[0]["id"] == "idx"
        assert "phase" not in rows[0]


def test_superseded_partials_do_not_look_unfinished(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "sample-planning.org"
        source.write_text("* TODO Fresh task\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        partial = {
            "id": "old-partial",
            "name": "docs",
            "root": str(docs.resolve()),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-21T12:00:00+00:00",
            "updated": "2026-05-21T12:30:00+00:00",
            "status": "failed",
            "completed_files": 1,
            "total_files": 1,
            "files": [
                {
                    "path": str(source.resolve()),
                    "source_fingerprint": m.source_fingerprint(source),
                    "chunks": [],
                }
            ],
        }
        index = dict(partial)
        index["id"] = "new-complete"
        index["created"] = "2026-05-21T13:00:00+00:00"
        index.pop("updated", None)
        index.pop("status", None)
        m.atomic_write(m.index_partial_path(partial["id"]), json.dumps(partial, ensure_ascii=False, indent=2) + "\n")
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")

        assert [row["id"] for row in m.list_partial_indexes()] == ["old-partial"]
        assert [row["id"] for row in m.list_superseded_partial_indexes()] == ["old-partial"]
        assert m.list_resumable_partial_indexes() == []
        assert m.unfinished_work_notice() == ""
        assert m.completion_ids("partial-index") == []
        assert m.select_partial_index("old-partial")["id"] == "old-partial"


def test_context_catalog_prefers_latest_index_per_family(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "sample-journal.org"
        source.write_text("* TODO Fresh logbook task\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        base = {
            "name": "docs",
            "root": str(docs.resolve()),
            "glob": m.AUTO_INDEX_GLOB,
            "files": [
                {
                    "path": str(source.resolve()),
                    "source_fingerprint": m.source_fingerprint(source),
                    "chunks": [],
                }
            ],
        }
        old_index = {
            **base,
            "id": "old-index",
            "created": "2026-05-21T12:00:00+00:00",
            "corpus_summary": "old stale logbook map",
        }
        new_index = {
            **base,
            "id": "new-index",
            "created": "2026-05-21T13:00:00+00:00",
            "corpus_summary": "new fresh logbook map",
        }
        current_index_fixture(m, old_index)
        current_index_fixture(m, new_index)
        m.atomic_write(m.index_path(old_index["id"]), json.dumps(old_index, ensure_ascii=False, indent=2) + "\n")
        m.atomic_write(m.index_path(new_index["id"]), json.dumps(new_index, ensure_ascii=False, indent=2) + "\n")

        catalog = m.build_context_catalog()
        catalog_ids = [row["id"] for row in catalog["indexes"]]
        assert "new-index" in catalog_ids
        assert "old-index" not in catalog_ids
        scoped = m.format_context_catalog(
            {
                **catalog,
                "indexes": catalog["indexes"]
                + [
                    {
                        "id": "other-index",
                        "name": "other",
                        "root": "/tmp/other-project",
                        "status": "fresh",
                        "summary": "other project",
                    }
                ],
                "topics": [{"id": "topic-other", "name": "other", "query": "other"}],
                "dossiers": [{"id": "dossier-other", "name": "other", "query": "other"}],
            },
            project_roots={str(docs.resolve())},
        )
        assert "new-index" in scoped
        assert "other-index" not in scoped
        assert "available topic dossiers" not in scoped
        assert "available memory dossiers" not in scoped
        ranked = m.ranked_indexes_for_query("logbook")
        assert [row["id"] for row in ranked] == ["new-index"]


def test_prompt_context_uses_current_catalog_not_stale_catalog_file(m):
    old_cwd = os.getcwd()
    old_evidence = os.environ.get("MOTOKO_EVIDENCE_RETRIEVAL")
    old_vector = os.environ.get("MOTOKO_VECTOR_RETRIEVAL")
    try:
        os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = "0"
        os.environ["MOTOKO_VECTOR_RETRIEVAL"] = "0"
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            source = docs / "sample-journal.org"
            source.write_text("* TODO Fresh catalog task\n", encoding="utf-8")
            m.add_allowed_dir(str(docs))
            os.chdir(docs)
            stale_catalog = {
                "updated": "2026-05-01T00:00:00+00:00",
                "model": "old-model",
                "endpoint": "old-endpoint",
                "memory_count": 0,
                "pinned_memory_count": 0,
                "conversation_count": 0,
                "indexes": [
                    {
                        "id": "old-index",
                        "name": "docs",
                        "root": str(docs.resolve()),
                        "status": "fresh",
                        "summary": "old catalog index",
                    }
                ],
                "topics": [],
                "dossiers": [],
            }
            m.atomic_write(m.context_catalog_path(), json.dumps(stale_catalog, ensure_ascii=False, indent=2) + "\n")
            index = {
                "id": "new-catalog-index",
                "name": "docs",
                "root": str(docs.resolve()),
                "glob": m.AUTO_INDEX_GLOB,
                "created": "2026-05-24T13:00:00+00:00",
                "corpus_summary": "fresh catalog index",
                "files": [
                    {
                        "path": str(source.resolve()),
                        "source_fingerprint": m.source_fingerprint(source),
                        "chunks": [],
                    }
                ],
            }
            current_index_fixture(m, index)
            m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")
            conv = m.new_conversation("Catalog freshness")
            # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
            conv["context_profile"] = "legacy"

            package, values = m.build_prompt_context_package(conv, "logbook")

            assert "new-catalog-index" in values["catalog_text"]
            assert "old-index" not in values["catalog_text"]
            catalog_source = next(source for source in package.sources if source.get("kind") == "context-catalog")
            assert catalog_source["updated"] != stale_catalog["updated"]
            saved_catalog = json.loads(m.context_catalog_path().read_text(encoding="utf-8"))
            assert saved_catalog["indexes"][0]["id"] == "old-index"
    finally:
        os.chdir(old_cwd)
        if old_evidence is None:
            os.environ.pop("MOTOKO_EVIDENCE_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = old_evidence
        if old_vector is None:
            os.environ.pop("MOTOKO_VECTOR_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_VECTOR_RETRIEVAL"] = old_vector


def test_status_uses_current_catalog_even_without_persisted_catalog(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "notes.org"
        source.write_text("* TODO Fresh status task\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        index = {
            "id": "status-current-index",
            "name": "docs",
            "root": str(docs.resolve()),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-31T12:00:00+00:00",
            "corpus_summary": "fresh status catalog index",
            "files": [
                {
                    "path": str(source.resolve()),
                    "source_fingerprint": m.source_fingerprint(source),
                    "chunks": [],
                }
            ],
        }
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        assert not m.context_catalog_path().exists()

        status = m.format_status()

        assert "context catalog: updated " in status
        assert "context catalog: not built" not in status
        assert not m.context_catalog_path().exists()


def test_status_reports_safe_vector_progress_jobs(m):
    with isolated_state():
        old_time = (
            m._dt.datetime.now(m._dt.timezone.utc) - m._dt.timedelta(minutes=10)
        ).astimezone().isoformat(timespec="seconds")
        progress = {
            "schema": m.VECTOR_PROGRESS_SCHEMA_VERSION,
            "id": "embedding-secret-logbook-private-notes",
            "updated": old_time,
            "source_index": {
                "id": "secret-index-logbook",
                "name": "private-notes",
                "root": "/home/example-user/Documents/private-notes",
            },
            "embedding_route": {
                "catalog_route": "qwen3-embedding-0b6",
                "model": "qwen3-embedding-0.6b",
            },
            "embedding_batch_size": 10,
            "embedding_requested_parallelism": 32,
            "embedding_parallelism": 8,
            "embedding_parallel_fallbacks": [{"from": 32, "to": 16}],
            "embedding_refresh_mode": "incremental",
            "embedding_refresh_cause": "source-change",
            "expected_rows": 100,
            "completed_rows": 25,
            "elapsed_seconds": 600,
            "eta_seconds": 300,
            "rows": [
                {
                    "id": "private-row",
                    "path": "/home/example-user/Documents/private-notes/sample-journal.org",
                    "summary": "private summary text",
                    "evidence_excerpt": "private excerpt",
                    "vector": [0.1, 0.2],
                }
            ],
        }
        m.atomic_write(
            m.vector_progress_path(progress["id"]),
            json.dumps(progress, ensure_ascii=False) + "\n",
        )

        status = m.format_status()

        assert "vector progress jobs: 1" in status
        assert "vector job: job:" in status
        assert "kind=vector" in status
        assert "state=stale" in status
        assert "rows=25/100" in status
        assert "batches=3/10" in status
        assert "parallel=8" in status
        assert "requested=32" in status
        assert "fallbacks=1" in status
        assert "mode=incremental" in status
        assert "cause=source-change" in status
        assert "elapsed=10m00s" in status
        assert "eta=5m00s" in status
        assert "route=qwen3-embedding-0b6" in status
        for private_text in [
            "secret",
            "private-notes",
            "logbook",
            "/home/example-user",
            "private summary",
            "private excerpt",
        ]:
            assert private_text not in status


def test_context_catalog_reports_current_evidence_and_vector_artifacts(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "sample-journal.org"
        source.write_text("* TODO Fresh catalog artifact task\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        index = {
            "id": "20260524-130000-artcat",
            "name": "docs",
            "root": str(docs.resolve()),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-24T13:00:00+00:00",
            "corpus_summary": "fresh artifact-aware catalog index",
            "files": [
                {
                    "path": str(source.resolve()),
                    "source_fingerprint": m.source_fingerprint(source),
                    "chunks": [],
                }
            ],
        }
        current_index_fixture(m, index)
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        evidence_store = {
            "schema": m.EVIDENCE_STORE_SCHEMA_VERSION,
            "id": "evidence-current",
            "evidence_input_schema": m.EVIDENCE_INPUT_SCHEMA_VERSION,
            "source_index": {
                "id": index["id"],
                "name": index["name"],
                "root": index["root"],
                "created": index["created"],
                "glob": index["glob"],
                "family_key": m.index_family_key(index),
                "fingerprint": m.evidence_store_source_fingerprint(index),
            },
            "rows": [],
            "row_count": 7,
        }
        vector_store = {
            "schema": m.VECTOR_STORE_SCHEMA_VERSION,
            "id": "vector-current",
            "method": m.LEXICAL_VECTOR_METHOD,
            "source_index": {
                "id": index["id"],
                "name": index["name"],
                "root": index["root"],
                "created": index["created"],
                "glob": index["glob"],
                "family_key": m.index_family_key(index),
                "fingerprint": m.vector_store_source_fingerprint(index),
            },
            "rows": [],
            "row_count": 11,
        }
        m.atomic_write(m.evidence_store_path(evidence_store["id"]), json.dumps(evidence_store, ensure_ascii=False, indent=2) + "\n")
        m.atomic_write(m.vector_store_path(vector_store["id"]), json.dumps(vector_store, ensure_ascii=False, indent=2) + "\n")

        catalog = m.build_context_catalog()
        catalog_index = next(row for row in catalog["indexes"] if row["id"] == index["id"])
        assert catalog_index["evidence_store"]["id"] == "evidence-current"
        assert catalog_index["evidence_store"]["row_count"] == 7
        assert catalog_index["evidence_store"]["status"] == "available"
        assert catalog_index["vector_store"]["id"] == "vector-current"
        assert catalog_index["vector_store"]["row_count"] == 11
        assert catalog_index["vector_store"]["status"] == "available"

        text = m.format_context_catalog(catalog, project_roots={str(docs.resolve())})
        assert "evidence=evidence-current rows=7 status=available" in text
        assert "vector=vector-current method=lexical" in text
        assert "rows=11 status=available" in text
        conv = m.new_conversation("Attached artifact sources")
        conv["context_items"] = [m.context_item_from_index(index)]
        old_cwd = os.getcwd()
        try:
            os.chdir(docs)
            attached_sources = m.attached_context_sources(conv)
            attached_index = next(row for row in attached_sources if row.get("kind") == "index")
            assert attached_index["evidence_store"] == "evidence-current"
            assert attached_index["evidence_rows"] == 7
            assert attached_index["evidence_status"] == "available"
            assert attached_index["vector_store"] == "vector-current"
            assert attached_index["vector_rows"] == 11
            assert attached_index["vector_status"] == "available"
            source_text = m.format_conversation_sources(conv)
            assert "evidence: 7 row(s) from evidence-current status=available" in source_text
            assert "vector: 11 row(s) from vector-current method=lexical-hash-v1 status=available" in source_text
        finally:
            os.chdir(old_cwd)


def test_context_catalog_uses_artifact_sidecars_without_deep_freshness(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "sample-journal.org"
        source.write_text("* TODO Sidecar catalog artifact task\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        index = {
            "id": "20260524-131000-sidecar",
            "name": "docs",
            "root": str(docs.resolve()),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-24T13:10:00+00:00",
            "corpus_summary": "sidecar catalog index",
            "files": [
                {
                    "path": str(source.resolve()),
                    "source_fingerprint": m.source_fingerprint(source),
                    "chunks": [],
                }
            ],
        }
        current_index_fixture(m, index)
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        evidence_store = {
            "schema": m.EVIDENCE_STORE_SCHEMA_VERSION,
            "id": "evidence-sidecar",
            "evidence_input_schema": m.EVIDENCE_INPUT_SCHEMA_VERSION,
            "source_index": {
                "id": index["id"],
                "name": index["name"],
                "root": index["root"],
                "created": index["created"],
                "glob": index["glob"],
                "family_key": m.index_family_key(index),
                "fingerprint": m.evidence_store_source_fingerprint(index),
            },
            "row_count": 3,
        }
        vector_store = {
            "schema": m.VECTOR_STORE_SCHEMA_VERSION,
            "id": "vector-sidecar",
            "method": m.EMBEDDING_VECTOR_METHOD,
            "embedding_input_schema": m.EMBEDDING_INPUT_SCHEMA_VERSION,
            "vector_row_id_schema": m.VECTOR_ROW_ID_SCHEMA_VERSION,
            "source_index": {
                "id": index["id"],
                "name": index["name"],
                "root": index["root"],
                "created": index["created"],
                "glob": index["glob"],
                "family_key": m.index_family_key(index),
                "fingerprint": m.vector_store_source_fingerprint(index),
            },
            "row_count": 4,
        }
        m.atomic_write(m.evidence_store_path(evidence_store["id"]), "{not json " + ("x" * 600000))
        m.atomic_write(m.vector_store_path(vector_store["id"]), "{not json " + ("x" * 600000))
        m.atomic_write(
            m.evidence_store_catalog_path(evidence_store["id"]),
            json.dumps(m.evidence_store_catalog_record(evidence_store), ensure_ascii=False, indent=2) + "\n",
        )
        m.atomic_write(
            m.vector_store_catalog_path(vector_store["id"]),
            json.dumps(m.vector_store_catalog_record(vector_store), ensure_ascii=False, indent=2) + "\n",
        )
        old_evidence_freshness = m.evidence_store_freshness
        old_vector_freshness = m.vector_store_freshness
        try:
            m.evidence_store_freshness = lambda _store: (_ for _ in ()).throw(AssertionError("deep evidence freshness used"))
            m.vector_store_freshness = lambda _store: (_ for _ in ()).throw(AssertionError("deep vector freshness used"))
            catalog = m.build_context_catalog()
        finally:
            m.evidence_store_freshness = old_evidence_freshness
            m.vector_store_freshness = old_vector_freshness

        catalog_index = next(row for row in catalog["indexes"] if row["id"] == index["id"])
        assert catalog_index["evidence_store"]["id"] == "evidence-sidecar"
        assert catalog_index["evidence_store"]["row_count"] == 3
        assert catalog_index["evidence_store"]["status"] == "available"
        assert catalog_index["vector_store"]["id"] == "vector-sidecar"
        assert catalog_index["vector_store"]["row_count"] == 4
        assert catalog_index["vector_store"]["status"] == "available"


def test_deep_context_catalog_reports_fresh_artifacts(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "sample-journal.org"
        source.write_text("* TODO Deep catalog artifact task\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        index = {
            "id": "20260524-132000-deepcat",
            "name": "docs",
            "root": str(docs.resolve()),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-24T13:20:00+00:00",
            "corpus_summary": "deep catalog index",
            "files": [
                {
                    "path": str(source.resolve()),
                    "source_fingerprint": m.source_fingerprint(source),
                    "chunks": [],
                }
            ],
        }
        current_index_fixture(m, index)
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        evidence_store = {
            "schema": m.EVIDENCE_STORE_SCHEMA_VERSION,
            "id": "evidence-deepcat",
            "evidence_input_schema": m.EVIDENCE_INPUT_SCHEMA_VERSION,
            "source_index": {
                "id": index["id"],
                "name": index["name"],
                "root": index["root"],
                "created": index["created"],
                "glob": index["glob"],
                "family_key": m.index_family_key(index),
                "fingerprint": m.evidence_store_source_fingerprint(index),
            },
            "rows": [],
            "row_count": 2,
        }
        vector_store = {
            "schema": m.VECTOR_STORE_SCHEMA_VERSION,
            "id": "vector-deepcat",
            "method": m.LEXICAL_VECTOR_METHOD,
            "source_index": {
                "id": index["id"],
                "name": index["name"],
                "root": index["root"],
                "created": index["created"],
                "glob": index["glob"],
                "family_key": m.index_family_key(index),
                "fingerprint": m.vector_store_source_fingerprint(index),
            },
            "rows": [],
            "row_count": 6,
        }
        m.atomic_write(m.evidence_store_path(evidence_store["id"]), json.dumps(evidence_store, ensure_ascii=False) + "\n")
        m.atomic_write(m.vector_store_path(vector_store["id"]), json.dumps(vector_store, ensure_ascii=False) + "\n")

        catalog = m.build_context_catalog(deep_artifacts=True)
        catalog_index = next(row for row in catalog["indexes"] if row["id"] == index["id"])
        assert catalog["artifact_freshness"] == "deep"
        assert catalog_index["evidence_store"]["status"] == "fresh"
        assert catalog_index["vector_store"]["status"] == "fresh"


def test_attached_artifact_fields_use_persisted_deep_catalog(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        index = {
            "id": "20260524-133000-deepfields",
            "name": "docs",
            "root": str(docs.resolve()),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-24T13:30:00+00:00",
            "files": [],
        }
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False) + "\n")
        m.atomic_write(
            m.context_catalog_path(),
            json.dumps(
                {
                    "updated": m.now(),
                    "artifact_freshness": "deep",
                    "indexes": [
                        {
                            "id": index["id"],
                            "evidence_store": {
                                "id": "evidence-deepfields",
                                "row_count": 9,
                                "status": "fresh",
                                "warnings": [],
                            },
                            "vector_store": {
                                "id": "vector-deepfields",
                                "method": m.EMBEDDING_VECTOR_METHOD,
                                "row_count": 12,
                                "status": "fresh",
                                "warnings": [],
                                "refresh_mode": "incremental",
                                "refresh_cause": "source-change",
                            },
                        }
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )

        fields = m.index_retrieval_artifact_source_fields(index)
        assert fields["evidence_status"] == "fresh"
        assert fields["evidence_rows"] == 9
        assert fields["vector_status"] == "fresh"
        assert fields["vector_rows"] == 12
        assert fields["vector_refresh_mode"] == "incremental"


def test_background_study_refreshes_metadata_catalog_in_subprocess_by_default(m):
    old_env = {key: os.environ.get(key) for key in [
        "MOTOKO_BACKGROUND_DEEP_CATALOG",
        "MOTOKO_BACKGROUND_INDEX_ENRICH",
        "MOTOKO_BACKGROUND_INDEX_CLEANUP",
        "MOTOKO_BACKGROUND_EVIDENCE_REFRESH",
        "MOTOKO_BACKGROUND_INDEX_REPAIR",
        "MOTOKO_BACKGROUND_VECTOR_REFRESH",
        "MOTOKO_BACKGROUND_PROFILE",
    ]}
    old_helper = m.write_context_catalog_subprocess
    calls = []
    try:
        for key in old_env:
            os.environ[key] = "0"
        with isolated_state():
            conv = m.new_conversation("Metadata catalog background")

            def fake_helper(*, deep_artifacts=True, timeout=120.0, cancel_event=None):
                calls.append((deep_artifacts, timeout, cancel_event is not None))
                catalog = {
                    "updated": m.now(),
                    "artifact_freshness": "deep" if deep_artifacts else "metadata",
                    "memory_count": 0,
                    "indexes": [],
                    "topics": [],
                    "dossiers": [],
                }
                m.atomic_write(m.context_catalog_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
                return catalog

            m.write_context_catalog_subprocess = fake_helper
            notes = m.background_study_step(conv, cancel_event=threading.Event())

            assert calls
            assert calls[0][0] is False
            assert calls[0][2] is True
            assert m.read_context_catalog()["artifact_freshness"] == "metadata"
            assert notes == []
    finally:
        m.write_context_catalog_subprocess = old_helper
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_background_repair_audit_uses_helper_process(m):
    old_env = {key: os.environ.get(key) for key in [
        "MOTOKO_BACKGROUND_DEEP_CATALOG",
        "MOTOKO_BACKGROUND_INDEX_ENRICH",
        "MOTOKO_BACKGROUND_INDEX_CLEANUP",
        "MOTOKO_BACKGROUND_EVIDENCE_REFRESH",
        "MOTOKO_BACKGROUND_INDEX_REPAIR",
        "MOTOKO_BACKGROUND_INDEX_REPAIR_LIMIT",
        "MOTOKO_BACKGROUND_VECTOR_REFRESH",
        "MOTOKO_BACKGROUND_PROFILE",
    ]}
    old_helper = m.write_context_catalog_subprocess
    old_repair = m.repair_indexes_needing_quality
    old_repair_subprocess = m.repair_indexes_needing_quality_subprocess
    repair_calls = []
    try:
        for key in old_env:
            os.environ[key] = "0"
        os.environ["MOTOKO_BACKGROUND_INDEX_REPAIR"] = "1"
        os.environ["MOTOKO_BACKGROUND_INDEX_REPAIR_LIMIT"] = "1"
        with isolated_state():
            conv = m.new_conversation("Repair scan phase")
            phases = []

            def fake_helper(*, deep_artifacts=True, timeout=120.0, cancel_event=None):
                catalog = {
                    "updated": m.now(),
                    "artifact_freshness": "metadata",
                    "memory_count": 0,
                    "indexes": [],
                    "topics": [],
                    "dossiers": [],
                }
                m.atomic_write(m.context_catalog_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
                return catalog

            def forbidden_inprocess_repair(**_kwargs):
                raise AssertionError("background repair must run through the helper process")

            def fake_repair_subprocess(**kwargs):
                repair_calls.append(kwargs)
                return ["index quality repaired: idx-repair"]

            m.write_context_catalog_subprocess = fake_helper
            m.repair_indexes_needing_quality = forbidden_inprocess_repair
            m.repair_indexes_needing_quality_subprocess = fake_repair_subprocess

            notes = m.background_study_step(
                conv,
                phase_callback=phases.append,
                cancel_event=threading.Event(),
            )

            assert notes == ["index quality repaired: idx-repair"]
            assert "bg-light: catalog-meta(cpu)" in phases
            assert "bg-heavy: repair/audit(cpu/model)" in phases
            assert len(repair_calls) == 1
            assert repair_calls[0]["limit"] == 1
            assert repair_calls[0]["quiet"] is True
            assert repair_calls[0]["cancel_event"] is not None
    finally:
        m.write_context_catalog_subprocess = old_helper
        m.repair_indexes_needing_quality = old_repair
        m.repair_indexes_needing_quality_subprocess = old_repair_subprocess
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_background_catalog_helper_failure_does_not_build_inprocess(m):
    old_env = {key: os.environ.get(key) for key in [
        "MOTOKO_BACKGROUND_DEEP_CATALOG",
        "MOTOKO_BACKGROUND_INDEX_ENRICH",
        "MOTOKO_BACKGROUND_INDEX_CLEANUP",
        "MOTOKO_BACKGROUND_EVIDENCE_REFRESH",
        "MOTOKO_BACKGROUND_INDEX_REPAIR",
        "MOTOKO_BACKGROUND_VECTOR_REFRESH",
        "MOTOKO_BACKGROUND_PROFILE",
        "MOTOKO_BACKGROUND_CATALOG_MIN_INTERVAL",
    ]}
    old_helper = m.write_context_catalog_subprocess
    old_write_context_catalog = m.write_context_catalog
    try:
        for key in old_env:
            os.environ[key] = "0"
        os.environ["MOTOKO_BACKGROUND_CATALOG_MIN_INTERVAL"] = "0"
        with isolated_state():
            conv = m.new_conversation("Catalog helper failure")
            phases = []

            def failing_helper(*_args, **_kwargs):
                raise RuntimeError("helper unavailable")

            def forbidden_inprocess_catalog(*_args, **_kwargs):
                raise AssertionError("background study must not build context catalog in the TUI process")

            m.write_context_catalog_subprocess = failing_helper
            m.write_context_catalog = forbidden_inprocess_catalog
            notes = m.background_study_step(
                conv,
                phase_callback=phases.append,
                cancel_event=threading.Event(),
            )
            state = m.read_study_state()

            assert "bg-light: catalog-meta(cpu)" in phases
            assert any("meta catalog refresh failed: RuntimeError: helper unavailable" in note for note in notes)
            assert state.get("phase") == "study: idle"
            assert not state.get("catalog_artifact_freshness")
    finally:
        m.write_context_catalog_subprocess = old_helper
        m.write_context_catalog = old_write_context_catalog
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_manual_background_study_keeps_deep_catalog_refresh(m):
    old_env = {key: os.environ.get(key) for key in [
        "MOTOKO_BACKGROUND_DEEP_CATALOG",
        "MOTOKO_BACKGROUND_INDEX_ENRICH",
        "MOTOKO_BACKGROUND_INDEX_CLEANUP",
        "MOTOKO_BACKGROUND_EVIDENCE_REFRESH",
        "MOTOKO_BACKGROUND_INDEX_REPAIR",
        "MOTOKO_BACKGROUND_VECTOR_REFRESH",
        "MOTOKO_BACKGROUND_PROFILE",
    ]}
    old_helper = m.write_context_catalog_subprocess
    calls = []
    phases = []
    try:
        for key in old_env:
            os.environ[key] = "0"
        with isolated_state():
            conv = m.new_conversation("Manual deep catalog")

            def fake_helper(*, deep_artifacts=True, timeout=120.0, cancel_event=None):
                calls.append((deep_artifacts, timeout, cancel_event is not None))
                catalog = {
                    "updated": m.now(),
                    "artifact_freshness": "deep" if deep_artifacts else "metadata",
                    "memory_count": 0,
                    "indexes": [],
                    "topics": [],
                    "dossiers": [],
                }
                m.atomic_write(m.context_catalog_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
                return catalog

            m.write_context_catalog_subprocess = fake_helper
            notes = m.background_study_step(
                conv,
                phase_callback=phases.append,
                manual=True,
                cancel_event=threading.Event(),
            )

            assert calls
            assert calls[0][0] is True
            assert calls[0][2] is True
            assert "bg-light: catalog-deep(cpu)" in phases
            assert m.read_context_catalog()["artifact_freshness"] == "deep"
            assert notes == []
    finally:
        m.write_context_catalog_subprocess = old_helper
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_background_study_reuses_recent_metadata_catalog(m):
    old_env = {key: os.environ.get(key) for key in [
        "MOTOKO_BACKGROUND_CATALOG_MIN_INTERVAL",
        "MOTOKO_BACKGROUND_INDEX_ENRICH",
        "MOTOKO_BACKGROUND_INDEX_CLEANUP",
        "MOTOKO_BACKGROUND_EVIDENCE_REFRESH",
        "MOTOKO_BACKGROUND_INDEX_REPAIR",
        "MOTOKO_BACKGROUND_VECTOR_REFRESH",
        "MOTOKO_BACKGROUND_PROFILE",
        "MOTOKO_BACKGROUND_DEEP_CATALOG",
    ]}
    old_helper = m.write_context_catalog_subprocess
    try:
        os.environ["MOTOKO_BACKGROUND_CATALOG_MIN_INTERVAL"] = "300"
        for key in old_env:
            if key != "MOTOKO_BACKGROUND_CATALOG_MIN_INTERVAL":
                os.environ[key] = "0"
        with isolated_state():
            catalog = {
                "updated": m.now(),
                "artifact_freshness": "metadata",
                "memory_count": 0,
                "indexes": [],
                "topics": [],
                "dossiers": [],
            }
            m.atomic_write(m.context_catalog_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            conv = m.new_conversation("Recent catalog")
            phases = []

            def forbidden_helper(**_kwargs):
                raise AssertionError("recent metadata catalog should be reused during idle study")

            m.write_context_catalog_subprocess = forbidden_helper
            notes = m.background_study_step(
                conv,
                phase_callback=phases.append,
                cancel_event=threading.Event(),
            )
            state = m.read_study_state()

            assert notes == []
            assert not any(phase.startswith(("bg-light: catalog", "study: catalog")) for phase in phases)
            assert "study: planning" in phases
            assert state.get("catalog_updated") == catalog["updated"]
            assert state.get("catalog_refresh_deferred") is False
    finally:
        m.write_context_catalog_subprocess = old_helper
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_background_study_refreshes_recent_catalog_after_deferred_change(m):
    old_env = {key: os.environ.get(key) for key in [
        "MOTOKO_BACKGROUND_CATALOG_MIN_INTERVAL",
        "MOTOKO_BACKGROUND_INDEX_ENRICH",
        "MOTOKO_BACKGROUND_INDEX_CLEANUP",
        "MOTOKO_BACKGROUND_EVIDENCE_REFRESH",
        "MOTOKO_BACKGROUND_INDEX_REPAIR",
        "MOTOKO_BACKGROUND_VECTOR_REFRESH",
        "MOTOKO_BACKGROUND_PROFILE",
        "MOTOKO_BACKGROUND_DEEP_CATALOG",
    ]}
    old_helper = m.write_context_catalog_subprocess
    calls = []
    try:
        os.environ["MOTOKO_BACKGROUND_CATALOG_MIN_INTERVAL"] = "300"
        for key in old_env:
            if key != "MOTOKO_BACKGROUND_CATALOG_MIN_INTERVAL":
                os.environ[key] = "0"
        with isolated_state():
            previous_catalog = {
                "updated": m.now(),
                "artifact_freshness": "metadata",
                "memory_count": 0,
                "indexes": [],
                "topics": [],
                "dossiers": [],
            }
            m.atomic_write(m.context_catalog_path(), json.dumps(previous_catalog, ensure_ascii=False) + "\n")
            m.write_study_state(
                {
                    "updated": m.now(),
                    "phase": "study: idle",
                    "status": "completed",
                    "mode": "catalog-and-planning",
                    "job_id": "previous-job",
                    "catalog_refresh_deferred": True,
                }
            )
            conv = m.new_conversation("Deferred catalog")
            phases = []

            def fake_helper(*, deep_artifacts=True, timeout=120.0, cancel_event=None):
                calls.append((deep_artifacts, cancel_event is not None))
                catalog = {
                    "updated": m.now(),
                    "artifact_freshness": "metadata",
                    "memory_count": 0,
                    "indexes": [],
                    "topics": [],
                    "dossiers": [],
                }
                m.atomic_write(m.context_catalog_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
                return catalog

            m.write_context_catalog_subprocess = fake_helper
            notes = m.background_study_step(
                conv,
                phase_callback=phases.append,
                cancel_event=threading.Event(),
            )
            state = m.read_study_state()

            assert notes == []
            assert calls == [(False, True)]
            assert phases.count("bg-light: catalog-meta(cpu)") == 1
            assert state.get("catalog_refresh_deferred") is False
            assert state.get("catalog_updated") == m.read_context_catalog().get("updated")
    finally:
        m.write_context_catalog_subprocess = old_helper
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_context_catalog_helper_waits_without_pipe_catalog_polling(m):
    old_popen = m.subprocess.Popen
    old_nice = os.environ.get("MOTOKO_CONTEXT_CATALOG_HELPER_NICE")
    captured = {}

    class FakeStdin:
        def __init__(self):
            self.text = ""
            self.closed = False

        def write(self, text):
            self.text += text
            return len(text)

        def close(self):
            self.closed = True

    class FakeStderr:
        def read(self):
            return ""

    class FakeProcess:
        def __init__(self):
            self.stdin = FakeStdin()
            self.stderr = FakeStderr()
            self.returncode = None
            self.wait_calls = 0
            self.communicate_calls = 0

        def wait(self, timeout=None):
            self.wait_calls += 1
            assert timeout <= 0.5
            catalog = {
                "updated": m.now(),
                "artifact_freshness": "deep",
                "memory_count": 0,
                "indexes": [],
                "topics": [],
                "dossiers": [],
            }
            m.atomic_write(m.context_catalog_path(), json.dumps(catalog, ensure_ascii=False) + "\n")
            self.returncode = 0
            return 0

        def communicate(self, *args, **kwargs):
            self.communicate_calls += 1
            raise AssertionError("catalog helper should not stream catalog JSON through communicate()")

    def fake_popen(*args, **kwargs):
        proc = FakeProcess()
        captured["args"] = args
        captured["kwargs"] = kwargs
        captured["process"] = proc
        return proc

    try:
        m.subprocess.Popen = fake_popen
        os.environ.pop("MOTOKO_CONTEXT_CATALOG_HELPER_NICE", None)
        with isolated_state():
            catalog = m.write_context_catalog_subprocess(deep_artifacts=True, cancel_event=threading.Event())

            assert catalog["artifact_freshness"] == "deep"
            assert captured["kwargs"]["stdout"] == m.subprocess.DEVNULL
            assert captured["kwargs"]["stderr"] == m.subprocess.PIPE
            proc = captured["process"]
            assert proc.wait_calls == 1
            assert proc.communicate_calls == 0
            assert proc.stdin.closed is True
            payload = json.loads(proc.stdin.text)
            assert payload["deep_artifacts"] is True
            assert payload["return_catalog"] is False
            assert payload["helper_nice"] >= 1
    finally:
        m.subprocess.Popen = old_popen
        if old_nice is None:
            os.environ.pop("MOTOKO_CONTEXT_CATALOG_HELPER_NICE", None)
        else:
            os.environ["MOTOKO_CONTEXT_CATALOG_HELPER_NICE"] = old_nice


def test_status_refreshes_attached_index_artifact_metadata(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "sample-journal.org"
        source.write_text("* TODO Fresh attached artifact task\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        index = {
            "id": "20260524-140000-statusart",
            "name": "docs",
            "root": str(docs.resolve()),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-24T14:00:00+00:00",
            "corpus_summary": "status artifact-aware attached index",
            "files": [
                {
                    "path": str(source.resolve()),
                    "source_fingerprint": m.source_fingerprint(source),
                    "chunks": [],
                }
            ],
        }
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        conv = m.new_conversation("Attached artifact status")
        conv["context_items"] = [m.context_item_from_index(index)]
        assert "evidence_store" not in conv["context_items"][0]
        assert "vector_store" not in conv["context_items"][0]

        evidence_store = {
            "schema": m.EVIDENCE_STORE_SCHEMA_VERSION,
            "id": "evidence-status-current",
            "evidence_input_schema": m.EVIDENCE_INPUT_SCHEMA_VERSION,
            "source_index": {
                "id": index["id"],
                "name": index["name"],
                "root": index["root"],
                "created": index["created"],
                "glob": index["glob"],
                "family_key": m.index_family_key(index),
                "fingerprint": m.evidence_store_source_fingerprint(index),
            },
            "rows": [],
            "row_count": 5,
        }
        vector_store = {
            "schema": m.VECTOR_STORE_SCHEMA_VERSION,
            "id": "vector-status-current",
            "method": m.LEXICAL_VECTOR_METHOD,
            "source_index": {
                "id": index["id"],
                "name": index["name"],
                "root": index["root"],
                "created": index["created"],
                "glob": index["glob"],
                "family_key": m.index_family_key(index),
                "fingerprint": m.vector_store_source_fingerprint(index),
            },
            "rows": [],
            "row_count": 9,
        }
        m.atomic_write(m.evidence_store_path(evidence_store["id"]), json.dumps(evidence_store, ensure_ascii=False, indent=2) + "\n")
        m.atomic_write(m.vector_store_path(vector_store["id"]), json.dumps(vector_store, ensure_ascii=False, indent=2) + "\n")

        status = m.format_status(conv)

        attached = conv["context_items"][0]
        assert attached["evidence_store"] == "evidence-status-current"
        assert attached["evidence_rows"] == 5
        assert attached["evidence_status"] == "available"
        assert attached["vector_store"] == "vector-status-current"
        assert attached["vector_rows"] == 9
        assert attached["vector_status"] == "available"
        assert "attached retrieval artifacts: evidence available 5 row(s); vector available 9 row(s) lexical-hash-v1" in status


def test_context_catalog_reports_current_memory_and_profile_freshness(m):
    with isolated_state():
        source_conv = m.new_conversation("Profile source")
        source_conv["id"] = "conv-one"
        source_conv["messages"] = [{"role": "user", "content": "Profile evidence."}]
        write_conversation(m, source_conv)
        m.write_memory_rows(
            [
                {
                    "id": "mem-old",
                    "text": "older memory",
                    "created": "2026-05-20T10:00:00+00:00",
                    "pinned": False,
                },
                {
                    "id": "mem-new",
                    "text": "newer memory",
                    "created": "2026-05-24T12:00:00+00:00",
                    "pinned": True,
                },
            ]
        )
        m.atomic_write(
            m.profile_path(),
            json.dumps(
                {
                    "updated": "2026-05-24T13:00:00+00:00",
                    "memory_ids": ["mem-old", "mem-new"],
                    "conversation_ids": ["conv-one"],
                    "text": "Profile text.",
                    "source_dependencies": m.memory_source_dependencies(m.load_memories(), [source_conv]),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )

        catalog = m.build_context_catalog()
        assert catalog["memory_count"] == 2
        assert catalog["pinned_memory_count"] == 1
        assert catalog["latest_memory_created"] == "2026-05-24T12:00:00+00:00"
        assert catalog["profile_updated"] == "2026-05-24T13:00:00+00:00"
        assert catalog["profile_memory_count"] == 2
        assert catalog["profile_conversation_count"] == 1

        text = m.format_context_catalog(catalog)
        assert "memories=2 pinned=1 latest=2026-05-24T12:00:00+00:00" in text
        assert "profile updated=2026-05-24T13:00:00+00:00 memories=2 conversations=1" in text


def test_prompt_context_resyncs_attached_index_to_newer_completed_index(m):
    old_cwd = os.getcwd()
    old_evidence = os.environ.get("MOTOKO_EVIDENCE_RETRIEVAL")
    old_vector = os.environ.get("MOTOKO_VECTOR_RETRIEVAL")
    try:
        os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = "0"
        os.environ["MOTOKO_VECTOR_RETRIEVAL"] = "0"
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            source = docs / "sample-journal.org"
            current_content = "* [2026-05-24 Sun 09:00]\n** log\nFresh in-session note.\n"
            source.write_text(current_content, encoding="utf-8")
            m.add_allowed_dir(str(docs))
            os.chdir(docs)
            base = {
                "name": "docs",
                "root": str(docs.resolve()),
                "glob": m.AUTO_INDEX_GLOB,
                "files": [
                    {
                        "path": str(source.resolve()),
                        "source_fingerprint": m.source_fingerprint(source),
                        "summary": "Daily logbook entries.",
                    }
                ],
            }
            old_index = {
                **base,
                "id": "20260524-010000-aaaaaa",
                "created": "2026-05-24T01:00:00+00:00",
                "corpus_summary": "old attached summary",
                "files": [
                    {
                        **base["files"][0],
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Old chunk.",
                                "content": "* [2026-05-23 Sat 00:52]\n** log\nOld attached note.\n",
                            }
                        ],
                    }
                ],
            }
            current_index_fixture(m, old_index)
            new_index = {
                **base,
                "id": "20260524-020000-bbbbbb",
                "created": "2026-05-24T02:00:00+00:00",
                "corpus_summary": "new completed summary",
                "files": [
                    {
                        **base["files"][0],
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Fresh chunk.",
                                "content": current_content,
                            }
                        ],
                    }
                ],
            }
            current_index_fixture(m, new_index)
            m.atomic_write(m.index_path(old_index["id"]), json.dumps(old_index, ensure_ascii=False, indent=2) + "\n")
            m.atomic_write(m.index_path(new_index["id"]), json.dumps(new_index, ensure_ascii=False, indent=2) + "\n")
            conv = m.new_conversation("Open session")
            # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
            conv["context_profile"] = "legacy"
            conv["context_items"] = [m.context_item_from_index(old_index)]
            m.save_conversation(conv)

            package, values = m.build_prompt_context_package(
                conv,
                "summarize the last day present in sample-journal.org",
            )

            assert conv["context_items"][0]["id"] == new_index["id"]
            assert "Fresh in-session note" in values["context_text"]
            assert "Old attached note" not in values["context_text"]
            assert any(source.get("id") == new_index["id"] for source in package.sources if source.get("kind") == "index")
    finally:
        os.chdir(old_cwd)
        if old_evidence is None:
            os.environ.pop("MOTOKO_EVIDENCE_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = old_evidence
        if old_vector is None:
            os.environ.pop("MOTOKO_VECTOR_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_VECTOR_RETRIEVAL"] = old_vector


def test_prompt_context_recovers_when_attached_index_snapshot_was_cleaned_up(m):
    old_cwd = os.getcwd()
    old_evidence = os.environ.get("MOTOKO_EVIDENCE_RETRIEVAL")
    old_vector = os.environ.get("MOTOKO_VECTOR_RETRIEVAL")
    try:
        os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = "0"
        os.environ["MOTOKO_VECTOR_RETRIEVAL"] = "0"
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            source = docs / "sample-journal.org"
            fresh_content = "* [2026-05-24 Sun 09:00]\n** log\nRecovered fresh note.\n"
            source.write_text(fresh_content, encoding="utf-8")
            m.add_allowed_dir(str(docs))
            os.chdir(docs)
            base = {
                "name": "docs",
                "root": str(docs.resolve()),
                "glob": "*.org",
                "files": [
                    {
                        "path": str(source.resolve()),
                        "source_fingerprint": m.source_fingerprint(source),
                        "summary": "Daily logbook entries.",
                    }
                ],
            }
            old_index = {
                **base,
                "id": "20260524-010000-cleaned",
                "created": "2026-05-24T01:00:00+00:00",
                "corpus_summary": "cleaned old summary",
                "files": [],
            }
            current_index_fixture(m, old_index)
            new_index = {
                **base,
                "id": "20260524-020000-current",
                "created": "2026-05-24T02:00:00+00:00",
                "corpus_summary": "current summary",
                "files": [
                    {
                        **base["files"][0],
                        "chunks": [
                            {
                                "chunk": 1,
                                "summary": "Fresh chunk.",
                                "content": fresh_content,
                            }
                        ],
                    }
                ],
            }
            current_index_fixture(m, new_index)
            m.atomic_write(m.index_path(old_index["id"]), json.dumps(old_index, ensure_ascii=False, indent=2) + "\n")
            m.atomic_write(m.index_path(new_index["id"]), json.dumps(new_index, ensure_ascii=False, indent=2) + "\n")
            attached = m.context_item_from_index(old_index)
            m.index_path(old_index["id"]).unlink()
            conv = m.new_conversation("Cleaned attached snapshot")
            # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
            conv["context_profile"] = "legacy"
            conv["context_items"] = [attached]
            m.save_conversation(conv)

            package, values = m.build_prompt_context_package(
                conv,
                "summarize the latest logbook note",
            )

            assert conv["context_items"][0]["id"] == new_index["id"]
            assert conv["context_items"][0]["glob"] == "*.org"
            assert "Recovered fresh note" in values["context_text"]
            assert not any(source.get("context_kind") == "index" for source in package.sources)
    finally:
        os.chdir(old_cwd)
        if old_evidence is None:
            os.environ.pop("MOTOKO_EVIDENCE_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = old_evidence
        if old_vector is None:
            os.environ.pop("MOTOKO_VECTOR_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_VECTOR_RETRIEVAL"] = old_vector


def test_sources_fallback_resyncs_attached_index_to_latest(m):
    old_cwd = os.getcwd()
    old_evidence = os.environ.get("MOTOKO_EVIDENCE_RETRIEVAL")
    old_vector = os.environ.get("MOTOKO_VECTOR_RETRIEVAL")
    try:
        os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = "0"
        os.environ["MOTOKO_VECTOR_RETRIEVAL"] = "0"
        with isolated_state() as tmp:
            docs = tmp / "docs"
            docs.mkdir()
            source = docs / "sample-journal.org"
            source.write_text("* [2026-05-24 Sun 09:00]\n** log\nFresh sources fallback note.\n", encoding="utf-8")
            m.add_allowed_dir(str(docs))
            os.chdir(docs)
            base = {
                "name": "docs",
                "root": str(docs.resolve()),
                "glob": m.AUTO_INDEX_GLOB,
                "files": [
                    {
                        "path": str(source.resolve()),
                        "source_fingerprint": m.source_fingerprint(source),
                        "summary": "Daily logbook entries.",
                    }
                ],
            }
            old_index = {
                **base,
                "id": "20260524-010000-oldsrc",
                "created": "2026-05-24T01:00:00+00:00",
                "corpus_summary": "old sources summary",
                "files": [
                    {
                        **base["files"][0],
                        "chunks": [{"chunk": 1, "summary": "Old chunk.", "content": "Old sources fallback note."}],
                    }
                ],
            }
            new_index = {
                **base,
                "id": "20260524-020000-newsrc",
                "created": "2026-05-24T02:00:00+00:00",
                "corpus_summary": "new sources summary",
                "files": [
                    {
                        **base["files"][0],
                        "chunks": [{"chunk": 1, "summary": "Fresh chunk.", "content": "Fresh sources fallback note."}],
                    }
                ],
            }
            m.atomic_write(m.index_path(old_index["id"]), json.dumps(old_index, ensure_ascii=False, indent=2) + "\n")
            m.atomic_write(m.index_path(new_index["id"]), json.dumps(new_index, ensure_ascii=False, indent=2) + "\n")
            conv = m.new_conversation("Sources fallback freshness")
            conv["context_items"] = [m.context_item_from_index(old_index)]
            m.save_conversation(conv)

            text = m.format_conversation_sources(conv)

            assert conv["context_items"][0]["id"] == new_index["id"]
            assert "No recorded sources for the last answer yet. Attached context:" in text
            assert "20260524-020000-newsrc" in text
            assert "20260524-010000-oldsrc" not in text
    finally:
        os.chdir(old_cwd)
        if old_evidence is None:
            os.environ.pop("MOTOKO_EVIDENCE_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_EVIDENCE_RETRIEVAL"] = old_evidence
        if old_vector is None:
            os.environ.pop("MOTOKO_VECTOR_RETRIEVAL", None)
        else:
            os.environ["MOTOKO_VECTOR_RETRIEVAL"] = old_vector


def test_sync_attached_context_refreshes_topic_and_dossier_metadata(m):
    with isolated_state():
        topic = {
            "id": "topic-refresh",
            "source_indexes": [{"id": "topic-refresh-index"}],
            "name": "Fresh Topic Name",
            "query": "fresh topic query",
            "summary": "Fresh topic summary",
        }
        dossier = {
            "id": "dossier-refresh",
            "name": "Fresh Dossier Name",
            "query": "fresh dossier query",
            "summary": "Fresh dossier summary",
            "source_dependencies": m.memory_source_dependencies([], []),
        }
        current_index_fixture(m, {"id": "topic-refresh-index", "root": str(pathlib.Path.cwd()), "files": []}, persist=True)
        m.atomic_write(m.topic_path(topic["id"]), json.dumps(topic, ensure_ascii=False, indent=2) + "\n")
        m.atomic_write(m.dossier_path(dossier["id"]), json.dumps(dossier, ensure_ascii=False, indent=2) + "\n")
        conv = m.new_conversation("Stale context metadata")
        conv["context_items"] = [
            {
                "kind": "topic",
                "id": topic["id"],
                "name": "Old Topic Name",
                "query": "old topic query",
                "summary": "Old topic summary",
            },
            {
                "kind": "dossier",
                "id": dossier["id"],
                "name": "Old Dossier Name",
                "query": "old dossier query",
                "summary": "Old dossier summary",
            },
        ]

        notes = m.sync_attached_indexes_to_latest(conv)

        assert "refreshed attached topic metadata topic-refresh" in notes
        assert "refreshed attached dossier metadata dossier-refresh" in notes
        assert conv["context_items"] == [
            m.context_item_from_topic(topic),
            m.context_item_from_dossier(dossier),
        ]


def test_index_resume_after_model_timeout(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "a.org").write_text("* TODO Alpha\n", encoding="utf-8")
        (docs / "b.org").write_text("* TODO Bravo\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            def flaky_model(messages, **_kwargs):
                prompt = messages[-1]["content"]
                if "b.org chunk 1" in prompt:
                    raise SystemExit("model request failed: timed out")
                return "summary"

            m.quiet_model = flaky_model
            try:
                m.build_document_index(str(docs))
            except SystemExit as exc:
                assert "timed out" in str(exc)
            else:
                raise AssertionError("index build should fail on the simulated timeout")

            partials = m.list_partial_indexes()
            assert len(partials) == 1
            partial = partials[0]
            assert partial["status"] == "failed"
            assert partial["completed_files"] == 1
            assert partial["total_files"] == 2
            assert m.index_partial_path(partial["id"]).exists()
            assert m.index_data_dir(partial["id"]).exists()
            assert not m.index_path(partial["id"]).exists()

            buf = m.io.StringIO()
            with contextlib.redirect_stdout(buf):
                m.command_indexes_text()
            listing = buf.getvalue()
            assert "partial" in listing
            assert f"motoko index-resume {partial['id']}" in listing

            saved_progress = m.read_index_progress(partial["id"])
            assert saved_progress is not None
            saved_progress["elapsed_seconds"] = 185
            m.atomic_write(
                m.index_progress_path(partial["id"]),
                json.dumps(saved_progress, ensure_ascii=False, indent=2) + "\n",
            )

            m.quiet_model = lambda *args, **kwargs: "summary"
            resume_events = []
            index = m.resume_document_index(partial["id"], progress_callback=resume_events.append)
            assert index["id"] == partial["id"]
            assert len(index["files"]) == 2
            assert any(file_item["path"].endswith("b.org") for file_item in index["files"])
            assert resume_events[0]["elapsed_seconds"] >= 185
            final_progress = m.read_index_progress(index["id"])
            assert final_progress is not None
            assert final_progress["elapsed_seconds"] >= 185
            assert m.index_path(index["id"]).exists()
            assert not m.index_partial_path(index["id"]).exists()
        finally:
            m.quiet_model = old_quiet_model


def test_index_model_residency_defer_is_resumable_not_failed(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "a.org").write_text("* TODO Alpha\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            m.quiet_model = lambda *_args, **_kwargs: (_ for _ in ()).throw(
                SystemExit("model request deferred: worker route index_chunk waiting 90s for recent chat route qwen36-chat-default")
            )
            try:
                m.build_document_index(str(docs))
            except SystemExit as exc:
                assert "request deferred" in str(exc)
            else:
                raise AssertionError("index build should defer on model residency contention")

            partials = m.list_partial_indexes()
            assert len(partials) == 1
            partial = partials[0]
            assert partial["status"] == "deferred"
            assert partial["completed_files"] == 0
            progress = m.read_index_progress(partial["id"])
            assert progress is not None
            assert progress["status"] == "deferred"
            assert m.format_index_progress_status(progress) == "bg-heavy: index deferred"
            assert m.list_resumable_partial_indexes()[0]["id"] == partial["id"]

            m.quiet_model = lambda *args, **kwargs: "summary"
            index = m.resume_document_index(partial["id"])
            assert index["id"] == partial["id"]
            assert len(index["files"]) == 1
            assert not m.index_partial_path(index["id"]).exists()
        finally:
            m.quiet_model = old_quiet_model


def test_index_pause_resume_rescans_new_files_without_overwriting_chunks(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "a.org").write_text("* TODO Alpha\nalpha body\n", encoding="utf-8")
        (docs / "b.org").write_text("* TODO Bravo\nbravo body\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            pause_requested = {"done": False}

            def pausing_model(messages, **_kwargs):
                prompt = messages[-1]["content"]
                if (
                    "Create a file-level summary" in prompt
                    and "b.org" in prompt
                    and not pause_requested["done"]
                ):
                    pause_requested["done"] = True
                    m.request_work_pause("test")
                return "summary"

            m.quiet_model = pausing_model
            try:
                m.build_document_index(str(docs))
            except m.WorkPaused as exc:
                partial_id = exc.work_id
            else:
                raise AssertionError("index build should pause at a durable checkpoint")

            partial = m.load_partial_index(partial_id)
            assert partial["status"] == "paused"
            assert partial["completed_files"] == 2
            (docs / "aa.org").write_text("* TODO Inserted\ninserted body\n", encoding="utf-8")

            m.quiet_model = lambda *args, **kwargs: "summary"
            index = m.resume_document_index(partial_id)
            assert len(index["files"]) == 3
            paths = [pathlib.Path(item["path"]).name for item in index["files"]]
            assert set(paths) == {"a.org", "aa.org", "b.org"}
            b_item = next(item for item in index["files"] if item["path"].endswith("b.org"))
            b_text = m.read_chunk_content(index, b_item["chunks"][0])
            assert "bravo body" in b_text
            aa_item = next(item for item in index["files"] if item["path"].endswith("aa.org"))
            aa_text = m.read_chunk_content(index, aa_item["chunks"][0])
            assert "inserted body" in aa_text
        finally:
            m.clear_work_pause_request()
            m.quiet_model = old_quiet_model


def test_summarize_blocks_cancel_event_raises_work_paused(m):
    event = threading.Event()
    event.set()
    try:
        m.summarize_blocks("cancelled", ["alpha"], "summarize", cancel_event=event)
    except m.WorkPaused as exc:
        assert "interrupted" in str(exc)
        assert exc.work_kind == "summarizing"
    else:
        raise AssertionError("summarize_blocks should honor a pre-set cancel event")


def test_topic_chunk_ranking_honors_cancel_event(m):
    event = threading.Event()
    event.set()
    index = {
        "id": "idx",
        "files": [
            {
                "path": "/tmp/docs/a.org",
                "chunks": [{"chunk": 1, "content": "* Alpha\nbody"}],
            }
        ],
    }
    try:
        m.ranked_index_chunks(index, "alpha", cancel_event=event)
    except m.WorkPaused as exc:
        assert "interrupted" in str(exc)
        assert exc.work_kind == "topic"
    else:
        raise AssertionError("topic chunk ranking should honor a pre-set cancel event")


def test_attached_topic_retrieval_honors_cancel_event(m):
    event = threading.Event()
    event.set()
    topic = {
        "id": "topic-1",
        "name": "Topic",
        "query": "alpha",
        "summary": "summary",
        "evidence": [{"excerpt": "alpha evidence", "chunk_summary": "alpha", "file_summary": "file"}],
    }
    try:
        m.retrieve_from_topic(topic, "alpha", cancel_event=event)
    except m.WorkPaused as exc:
        assert "interrupted" in str(exc)
        assert exc.work_kind == "retrieval"
    else:
        raise AssertionError("attached topic retrieval should honor a pre-set cancel event")


def test_topic_dossier_passes_cancel_event_to_chunk_ranking(m):
    old_load_index = m.load_index
    old_index_staleness = m.index_staleness
    old_ranked_index_chunks = m.ranked_index_chunks
    seen = {}
    event = threading.Event()

    def fake_ranked_index_chunks(index, query, *, cancel_event=None):
        seen["cancel_event"] = cancel_event
        raise m.WorkPaused("topic dossier interrupted by request", work_kind="topic")

    try:
        m.load_index = lambda _index_id: current_index_fixture(m, {"id": "idx", "name": "docs", "root": "/tmp/docs", "files": []})
        m.index_staleness = lambda _index: ("fresh", [])
        m.ranked_index_chunks = fake_ranked_index_chunks
        try:
            m.build_topic_dossier(["idx"], "alpha", cancel_event=event)
        except m.WorkPaused as exc:
            assert exc.work_kind == "topic"
        else:
            raise AssertionError("topic dossier should propagate ranking cancellation")
    finally:
        m.load_index = old_load_index
        m.index_staleness = old_index_staleness
        m.ranked_index_chunks = old_ranked_index_chunks

    assert seen["cancel_event"] is event


def test_memory_dossier_honors_cancel_event_before_ranking(m):
    event = threading.Event()
    event.set()
    try:
        m.build_memory_dossier("craftsmanship", cancel_event=event)
    except m.WorkPaused as exc:
        assert "interrupted" in str(exc)
        assert exc.work_kind == "dossier"
    else:
        raise AssertionError("memory dossier should honor a pre-set cancel event before retrieval ranking")


def test_memory_dossier_passes_cancel_event_to_retrieval_ranking(m):
    old_ranked_memories = m.ranked_memories
    seen = {}
    event = threading.Event()

    def fake_ranked_memories(*_args, **kwargs):
        seen["cancel_event"] = kwargs.get("cancel_event")
        raise m.WorkPaused("memory dossier interrupted by request", work_kind="dossier")

    try:
        m.ranked_memories = fake_ranked_memories
        try:
            m.build_memory_dossier("craftsmanship", cancel_event=event)
        except m.WorkPaused as exc:
            assert exc.work_kind == "dossier"
        else:
            raise AssertionError("memory dossier should propagate retrieval cancellation")
    finally:
        m.ranked_memories = old_ranked_memories

    assert seen["cancel_event"] is event


def test_attached_dossier_retrieval_honors_cancel_event(m):
    event = threading.Event()
    event.set()
    dossier = {
        "id": "dossier-1",
        "name": "Dossier",
        "query": "craft",
        "summary": "summary",
        "source_memories": [{"id": "mem-1", "excerpt": "craft note"}],
        "source_conversations": [{"id": "conv-1", "title": "Craft", "excerpt": "craft chat"}],
    }
    try:
        m.retrieve_from_dossier(dossier, "craft", cancel_event=event)
    except m.WorkPaused as exc:
        assert "interrupted" in str(exc)
        assert exc.work_kind == "retrieval"
    else:
        raise AssertionError("attached dossier retrieval should honor a pre-set cancel event")


def test_recent_conversation_ranking_honors_cancel_event(m):
    event = threading.Event()
    event.set()
    try:
        m.ranked_recent_conversations({"id": "current", "messages": []}, "craft", cancel_event=event)
    except m.WorkPaused as exc:
        assert "interrupted" in str(exc)
        assert exc.work_kind == "retrieval"
    else:
        raise AssertionError("recent conversation ranking should honor a pre-set cancel event")


def test_profile_source_material_honors_cancel_event(m):
    event = threading.Event()
    event.set()
    try:
        m.profile_source_material(cancel_event=event)
    except m.WorkPaused as exc:
        assert "interrupted" in str(exc)
        assert exc.work_kind == "profile"
    else:
        raise AssertionError("profile source scan should honor a pre-set cancel event")


def test_profile_refresh_passes_cancel_event_to_source_material(m):
    old_profile_source_material = m.profile_source_snapshot
    seen = {}
    event = threading.Event()

    def fake_profile_source_material(*, cancel_event=None):
        seen["cancel_event"] = cancel_event
        raise m.WorkPaused("profile refresh interrupted by request", work_kind="profile")

    try:
        m.profile_source_snapshot = fake_profile_source_material
        try:
            m.refresh_profile_dossier(cancel_event=event)
        except m.WorkPaused as exc:
            assert exc.work_kind == "profile"
        else:
            raise AssertionError("profile refresh should propagate source material cancellation")
    finally:
        m.profile_source_snapshot = old_profile_source_material

    assert seen["cancel_event"] is event


def test_index_cancel_event_writes_paused_partial(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "a.org").write_text("* TODO Alpha\nalpha body\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        event = threading.Event()
        event.set()
        try:
            m.build_document_index(str(docs), cancel_event=event)
        except m.WorkPaused as exc:
            assert exc.work_kind == "index"
        else:
            raise AssertionError("index build should pause when its cancel event is set")

        partials = m.list_partial_indexes()
        assert len(partials) == 1
        partial = partials[0]
        assert partial["status"] == "paused"
        assert partial["completed_files"] == 0
        progress = m.read_index_progress(partial["id"])
        assert progress is not None
        assert progress["status"] == "paused"


def test_vector_build_cancel_event_stops_before_work(m):
    with isolated_state() as tmp:
        source = tmp / "doc.txt"
        source.write_text("alpha", encoding="utf-8")
        index = {
            "id": "vector-cancel-index",
            "name": "docs",
            "root": str(tmp),
            "glob": m.AUTO_INDEX_GLOB,
            "created": m.now(),
            "files": [
                {
                    "path": str(source),
                    "summary": "alpha",
                    "source_fingerprint": m.source_fingerprint(source),
                    "chunks": [
                        {
                            "chunk": 1,
                            "summary": "alpha",
                            "content": "alpha",
                            "content_sha256": m.sha256_hex(b"alpha"),
                        }
                    ],
                }
            ],
        }
        event = threading.Event()
        event.set()
        try:
            m.build_vector_store_from_index(
                index,
                method=m.LEXICAL_VECTOR_METHOD,
                write=False,
                cancel_event=event,
            )
        except m.WorkPaused as exc:
            assert exc.work_kind == "vector"
        else:
            raise AssertionError("vector build should honor a pre-set cancel event")


def test_tui_stop_requests_report_job_cancel(m):
    with isolated_state():
        ui = object.__new__(m.MotokoTui)
        ui.conv = m.new_conversation("Stop report")
        ui.messages = []
        ui.pending_prompts = m.collections.deque(["queued prompt"])
        ui.generating = False
        ui.report_running = 1
        ui.maintaining = False
        ui.study_running = False
        ui.cwd_indexing = False
        ui.status = "ready"
        ui.scroll = 0
        ui.dirty = False
        ui.jobs = m.JobSupervisor()
        event = threading.Event()
        job = ui.jobs.begin(kind="report", lane="cpu", label="slow report", cancel_event=event)

        assert ui.stop_active_answer()

        snapshot = ui.jobs.snapshots(include_done=False)[0]
        assert snapshot["job_id"] == job.job_id
        assert snapshot["status"] == "stop-requested"
        assert event.is_set()
        assert "stop requested" in ui.status
        assert not ui.pending_prompts


def test_tui_stop_requests_background_study_cancel(m):
    with isolated_state():
        ui = object.__new__(m.MotokoTui)
        ui.conv = m.new_conversation("Stop study")
        ui.messages = []
        ui.pending_prompts = m.collections.deque()
        ui.generating = False
        ui.report_running = 0
        ui.foreground_running = 0
        ui.maintaining = False
        ui.study_running = True
        ui.cwd_indexing = False
        ui.status = "ready"
        ui.scroll = 0
        ui.dirty = False
        ui.jobs = m.JobSupervisor()
        event = threading.Event()
        job = ui.jobs.begin(kind="study-loop", lane="cpu", label="background study loop", cancel_event=event)

        assert ui.stop_active_answer()

        snapshot = ui.jobs.snapshots(include_done=False)[0]
        assert snapshot["job_id"] == job.job_id
        assert snapshot["status"] == "stop-requested"
        assert event.is_set()
        assert "stop requested" in ui.status


def test_background_study_loop_registers_cancel_event(m):
    old_background_study_step = m.background_study_step
    old_flag = m.env_flag
    old_seconds = m.env_seconds
    captured = {}

    class FakeJobs:
        def start_thread(self, **kwargs):
            captured.update(kwargs)
            return {"job_id": "study-job"}

    try:
        m.background_study_step = lambda *_args, **_kwargs: []
        m.env_flag = lambda key, default=True: True if key == "MOTOKO_BACKGROUND_STUDY" else default
        m.env_seconds = lambda _key, default: default
        ui = object.__new__(m.MotokoTui)
        ui.study_status = "study: starting"
        ui.jobs = FakeJobs()

        ui.start_study_loop()

        assert captured["kind"] == "study-loop"
        assert captured["lane"] == "cpu"
        assert isinstance(captured["cancel_event"], threading.Event)
        assert captured["cancel_event"] is ui.study_loop_cancel_event
    finally:
        m.background_study_step = old_background_study_step
        m.env_flag = old_flag
        m.env_seconds = old_seconds


def test_report_query_commands_pass_cancel_events(m):
    with isolated_state():
        conv = m.new_conversation("Report cancellation")
        seen = {}
        old_run_retrieval_debug = m.run_retrieval_debug
        old_query_vector_result = m.query_vector_result
        old_default_vector_index = m.default_vector_index
        old_latest_evidence_store_for_index = m.latest_evidence_store_for_index
        old_query_evidence_store = m.query_evidence_store
        old_index_storage_audit = m.index_storage_audit

        class FakeVectorResult:
            report = {
                "query": "alpha",
                "store_id": "vec",
                "method": m.LEXICAL_VECTOR_METHOD,
                "rows": [],
            }

        def fake_run_retrieval_debug(query, *, conv=None, cancel_event=None, **_kwargs):
            seen["retrieval_debug"] = cancel_event
            return {"schema": m.RETRIEVAL_DEBUG_SCHEMA_VERSION, "query": query, "indexes": []}

        def fake_query_vector_result(query, *, cancel_event=None, **_kwargs):
            seen["vector_query"] = cancel_event
            return FakeVectorResult()

        def fake_default_vector_index(*_args, **_kwargs):
            return {"id": "idx", "name": "docs", "root": "/tmp/docs", "files": []}

        def fake_latest_evidence_store_for_index(_index, *, fresh_only=False):
            return {"id": "ev", "rows": [], "source_index": {"id": "idx"}, "path": ""}

        def fake_query_evidence_store(_store, _query, *, cancel_event=None, **_kwargs):
            seen["evidence_query"] = cancel_event
            return {
                "schema": m.EVIDENCE_QUERY_SCHEMA_VERSION,
                "query": _query,
                "store_id": "ev",
                "source_index": {"id": "idx"},
                "freshness": "fresh",
                "warnings": [],
                "rows": [],
            }

        def fake_index_storage_audit(*, cancel_event=None):
            seen["index_storage"] = cancel_event
            return {
                "schema": m.INDEX_STORAGE_AUDIT_SCHEMA_VERSION,
                "created": m.now(),
                "index_count": 0,
                "latest_index_families": 0,
                "older_complete_indexes": 0,
                "partial_count": 0,
                "resumable_partial_count": 0,
                "superseded_partial_count": 0,
                "total_chunks": 0,
                "stored_chunks": 0,
                "duplicate_reference_chunks": 0,
                "stored_body_duplicates": 0,
                "unique_stored_bodies": 0,
                "logical_content_bytes": 0,
                "physical_stored_content_bytes": 0,
                "unique_stored_content_bytes": 0,
                "duplicate_reference_bytes": 0,
                "duplicate_reference_bytes_with_target": 0,
                "estimated_dedup_saved_bytes": 0,
                "missing_duplicate_target_count": 0,
                "missing_stored_chunk_count": 0,
                "orphan_chunk_file_count": 0,
                "orphan_chunk_file_bytes": 0,
                "rows": [],
                "safe_cleanup": [],
                "blocked_cleanup": [],
            }

        try:
            m.run_retrieval_debug = fake_run_retrieval_debug
            m.query_vector_result = fake_query_vector_result
            m.default_vector_index = fake_default_vector_index
            m.latest_evidence_store_for_index = fake_latest_evidence_store_for_index
            m.query_evidence_store = fake_query_evidence_store
            m.index_storage_audit = fake_index_storage_audit

            event = threading.Event()
            retrieval = m.report_command_request("/retrieval-debug alpha", conv)
            assert retrieval is not None
            m.run_command_callable(retrieval[1], cancel_event=event)
            vector = m.vector_command_request("/vector-query alpha", conv)
            assert vector is not None
            m.run_command_callable(vector[1], cancel_event=event)
            evidence = m.evidence_command_request("/evidence-query alpha", conv)
            assert evidence is not None
            m.run_command_callable(evidence[1], cancel_event=event)
            storage = m.index_report_command_request("/index-storage", conv)
            assert storage is not None
            m.run_command_callable(storage[1], cancel_event=event)

            assert seen == {
                "retrieval_debug": event,
                "vector_query": event,
                "evidence_query": event,
                "index_storage": event,
            }
        finally:
            m.run_retrieval_debug = old_run_retrieval_debug
            m.query_vector_result = old_query_vector_result
            m.default_vector_index = old_default_vector_index
            m.latest_evidence_store_for_index = old_latest_evidence_store_for_index
            m.query_evidence_store = old_query_evidence_store
            m.index_storage_audit = old_index_storage_audit


def test_report_query_helpers_stop_when_pre_cancelled(m):
    event = threading.Event()
    event.set()
    store = {
        "id": "store",
        "method": m.LEXICAL_VECTOR_METHOD,
        "dims": 8,
        "rows": [{"id": "row", "vector": [1.0] + [0.0] * 7, "summary": "alpha"}],
    }
    evidence_store = {
        "id": "ev",
        "rows": [{"kind": "org_day", "path": "/tmp/log.org", "text": "alpha"}],
    }
    checks = [
        lambda: m.run_retrieval_debug("alpha", cancel_event=event),
        lambda: m.query_vector_store(store, "alpha", cancel_event=event),
        lambda: m.query_evidence_store(evidence_store, "alpha", cancel_event=event),
    ]
    for check in checks:
        try:
            check()
        except m.WorkPaused as exc:
            assert exc.work_kind in {"retrieval", "vector", "evidence"}
        else:
            raise AssertionError("pre-cancelled report helper should raise WorkPaused")


def test_org_task_signals_drive_retrieval(m):
    old_cwd = os.getcwd()
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        tasks = docs / "sample-planning.org"
        tasks.write_text(
            "\n".join(
                [
                    "* TODO [#A] Prepare tomorrow plan :work:",
                    "DEADLINE: <2026-05-19 Tue>",
                    "Details about the highest priority task.",
                    "* DONE Archive old note",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (docs / "sample-brainstorm.org").write_text("* Idea unrelated\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        os.chdir(docs)

        old_quiet_model = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: "summary"
            index = m.build_document_index(str(docs))
            assert index["signals"]["active_task_count"] == 1
            assert index["signals"]["done_task_count"] == 1
            assert index["signals"]["priorities"]["A"] == 1
            assert index["signals"]["task_items"][0]["deadline_date"] == "2026-05-19"
            assert "Prepare tomorrow plan" in index["signal_summary"]
            assert index["corpus_profile_schema"] == m.CORPUS_PROFILE_SCHEMA_VERSION
            assert index["corpus_profile"]["role_counts"].get("planning") == 1
            assert "Prepare tomorrow plan" in index["corpus_profile_text"]
            assert not m.index_needs_artifact_upgrade(index)
            assert index["corpus_summary_artifact"]["route"] == m.MODEL_ROUTE_INDEX_CORPUS
            first_file = index["files"][0]
            assert first_file["summary_artifact"]["route"] == m.MODEL_ROUTE_INDEX_FILE
            assert first_file["chunks"][0]["summary_artifact"]["route"] == m.MODEL_ROUTE_INDEX_CHUNK
            quality = m.index_quality_gate(index)
            assert quality["status"] == "pass", m.format_index_quality_gate(quality)

            text, sources = m.retrieve_from_index(index, "highest priority tasks for 2026-05-19")
            assert "Corpus profile:" in text
            assert "Ranked task candidates:" in text
            assert "Structured task signals:" in text
            assert "Prepare tomorrow plan" in text
            assert any(source.get("corpus_profile_schema") == m.CORPUS_PROFILE_SCHEMA_VERSION for source in sources)
            assert any(source.get("kind") == "chunk" for source in sources)

            conv = m.new_conversation("Tasks")
            conv["context_items"] = [m.context_item_from_index(index)]
            task_view = m.format_task_candidates_from_chat(conv, "priority tasks for 2026-05-19")
            assert "Task candidates for:" in task_view
            assert "Prepare tomorrow plan" in task_view
            args = type("Args", (), {"index": [index["id"]], "query": ["priority", "tasks"]})()
            buf = m.io.StringIO()
            with contextlib.redirect_stdout(buf):
                m.command_tasks(args)
            assert "Prepare tomorrow plan" in buf.getvalue()
            args = type("Args", (), {"index": index["id"], "refresh": False})()
            buf = m.io.StringIO()
            with contextlib.redirect_stdout(buf):
                m.command_corpus_profile(args)
            profile_output = buf.getvalue()
            assert m.CORPUS_PROFILE_SCHEMA_VERSION in profile_output
            assert "Prepare tomorrow plan" in profile_output
            args = type("Args", (), {"index": index["id"]})()
            buf = m.io.StringIO()
            with contextlib.redirect_stdout(buf):
                m.command_index_quality(args)
            assert "index quality: pass" in m.strip_ansi(buf.getvalue())
        finally:
            os.chdir(old_cwd)
            m.quiet_model = old_quiet_model


def test_index_health_reports_new_files(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "a.org").write_text("* TODO [#A] Alpha\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: "summary"
            index = m.build_document_index(str(docs))
            summary = m.index_change_summary(index)
            assert summary["coverage_score"] == 100
            assert m.format_index_health(summary) == "health 100%"

            (docs / "b.org").write_text("* TODO [#B] Bravo\n", encoding="utf-8")
            summary = m.index_change_summary(index)
            assert len(summary["new_files"]) == 1
            assert summary["coverage_score"] == 50
            assert "new 1" in m.format_index_health(summary)
        finally:
            m.quiet_model = old_quiet_model


def test_index_change_summary_reports_source_lifecycle_decisions(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "a.org"
        source.write_text("* TODO [#A] Alpha\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: "summary"
            index = m.build_document_index(str(docs))
            m.atomic_write(
                m.vector_store_path("vec-source-lifecycle"),
                json.dumps({"id": "vec-source-lifecycle", "source_index": index["id"]}) + "\n",
            )
            m.atomic_write(
                m.evidence_store_path("ev-source-lifecycle"),
                json.dumps({"id": "ev-source-lifecycle", "source_index": index["id"]}) + "\n",
            )
            m.append_jsonl(
                m.action_ledger_path(),
                {
                    "schema": "motoko-action-ledger-v1",
                    "id": "action-ledger-source-lifecycle",
                    "source_index": index["id"],
                    "path": str(source),
                },
            )

            source.write_text("* TODO [#A] Alpha\nUpdated body\n", encoding="utf-8")
            summary = m.index_change_summary(index)
            assert summary["source_lifecycle_counts"]["changed"] == 1
            assert summary["source_lifecycle"][0]["recommended_action"] == "reprocess-from-source"
            plan = summary["artifact_lifecycle_plan"]
            assert plan["recommended_action"] == "rebuild-index-and-refresh-derived-artifacts"
            assert {item["kind"]: item["count"] for item in plan["affected_artifacts"]} == {
                "evidence_store": 1,
                "vector_store": 1,
            }
            assert "changed 1" in m.format_index_health(summary)

            source.unlink()
            summary = m.index_change_summary(index)
            assert summary["source_lifecycle_counts"]["deleted"] == 1
            assert summary["source_lifecycle"][0]["recommended_action"] == "mark-stale-and-clean-derived-artifacts"
            assert "deleted 1" in m.format_index_health(summary)

            source.write_text("* TODO [#A] Alpha\nUpdated body\n", encoding="utf-8")
            (docs / ".motokoignore").write_text("a.org\n", encoding="utf-8")
            summary = m.index_change_summary(index)
            assert summary["source_lifecycle_counts"]["ignored"] == 1
            assert summary["source_lifecycle"][0]["recommended_action"] == "detach-derived-artifacts"
            assert "ignored-indexed 1" in m.format_index_health(summary)

            audit = m.index_storage_audit()
            assert audit["source_lifecycle_plans"]
            audit_plan = audit["source_lifecycle_plans"][0]
            assert audit_plan["derived_artifact_count"] == 2
            assert audit_plan["manual_review_artifact_count"] == 1
            assert audit_plan["apply_status"] == "blocked"
            assert any(item["kind"] == "source-lifecycle-work" for item in audit["blocked_cleanup"])
            audit_text = m.format_index_storage_audit(audit)
            assert "source lifecycle work:" in audit_text
            assert "2 derived artifact(s), 1 manual-review artifact(s)" in audit_text
        finally:
            m.quiet_model = old_quiet_model


def test_source_lifecycle_report_blocks_changed_sources(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "a.org"
        source.write_text("* TODO [#A] Alpha\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: "summary"
            index = m.build_document_index(str(docs))
            m.atomic_write(
                m.vector_store_path("vec-source-lifecycle-blocked"),
                json.dumps({"id": "vec-source-lifecycle-blocked", "source_index": index["id"]}) + "\n",
            )

            source.write_text("* TODO [#A] Alpha\nChanged body\n", encoding="utf-8")
            report = m.source_lifecycle_report_for_index(index)
            plan = report["plan"]
            assert plan["status"] == "needs-rebuild"
            assert plan["apply_status"] == "blocked"
            assert plan["source_counts"]["changed"] == 1
            assert plan["derived_artifact_count"] == 1
            assert "changed sources require source reprocessing" in plan["apply_reason"]
            text = m.format_source_lifecycle_report(report)
            assert "next: rebuild/refresh the corpus first" in text
        finally:
            m.quiet_model = old_quiet_model


def test_source_lifecycle_cleanup_allows_reprocessed_changed_sources(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "a.org"
        source.write_text("* TODO [#A] Alpha\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: "summary"
            old_index = m.build_document_index(str(docs))
            old_index["created"] = "2026-05-01T00:00:00+00:00"
            m.atomic_write(m.index_path(old_index["id"]), json.dumps(old_index, ensure_ascii=False, indent=2) + "\n")
            m.atomic_write(
                m.vector_store_path("vec-changed-source-lifecycle"),
                json.dumps({"id": "vec-changed-source-lifecycle", "source_index": old_index["id"]}) + "\n",
            )
            m.atomic_write(
                m.evidence_store_path("ev-changed-source-lifecycle"),
                json.dumps({"id": "ev-changed-source-lifecycle", "source_index": old_index["id"]}) + "\n",
            )

            source.write_text("* TODO [#A] Alpha\nChanged body\n", encoding="utf-8")
            new_index = m.build_document_index(str(docs))
            new_index["created"] = "2026-05-02T00:00:00+00:00"
            m.atomic_write(m.index_path(new_index["id"]), json.dumps(new_index, ensure_ascii=False, indent=2) + "\n")

            report = m.source_lifecycle_report_for_index(old_index)
            plan = report["plan"]
            assert plan["status"] == "cleanup-ready"
            assert plan["apply_status"] == "ready"
            assert plan["source_counts"]["changed"] == 1
            assert plan["derived_artifact_count"] == 2
            assert "includes reprocessed changed source" in report["replacement"]["reason"]

            applied = m.source_lifecycle_report_for_index(old_index, apply=True, yes=True)
            assert applied["applied"]["status"] == "deleted-superseded-index-snapshot"
            assert not m.index_path(old_index["id"]).exists()
            assert m.index_path(new_index["id"]).exists()
            assert not m.vector_store_path("vec-changed-source-lifecycle").exists()
            assert not m.evidence_store_path("ev-changed-source-lifecycle").exists()
        finally:
            m.quiet_model = old_quiet_model


def test_artifact_lifecycle_family_specs_are_service_owned(m):
    dependency_specs = dependency_json_artifact_specs_core()
    assert {spec["artifact_kind"] for spec in dependency_specs} >= {
        "vector_store",
        "evidence_store",
        "vector_progress",
        "feedback_eval",
        "model_eval",
    }
    assert all("path_key" in spec and "path" not in spec for spec in dependency_specs)

    json_dir_specs = source_lifecycle_json_dir_specs_core()
    assert {spec["cleanup_policy"] for spec in json_dir_specs} == {"delete-derived", "manual-review"}
    assert any(spec["artifact_kind"] == "conversation" for spec in json_dir_specs)
    assert any(spec["artifact_kind"] == "topic_dossier" for spec in json_dir_specs)

    jsonl_specs = source_lifecycle_jsonl_specs_core()
    assert {spec["artifact_kind"] for spec in jsonl_specs} >= {
        "response_feedback",
        "action_ledger",
        "memory_proposal",
        "study_job",
    }
    json_file_specs = source_lifecycle_json_file_specs_core()
    assert {spec["artifact_kind"] for spec in json_file_specs} >= {
        "context_catalog",
        "maintenance_state",
        "skill_suggestion",
        "skill_lifecycle",
        "profile_dossier",
        "study_state",
    }

    delete_specs = index_snapshot_delete_specs_core()
    delete_file_specs = index_snapshot_delete_file_specs_core()
    conversation_delete_specs = conversation_delete_json_dir_specs_core()
    conversation_delete_jsonl = conversation_delete_jsonl_specs_core()
    conversation_delete_json_files = conversation_delete_json_file_specs_core()
    assert ("vector_progress_deleted", "vector-progress") in derived_delete_report_labels_core()
    assert ("context_catalog_deleted", "context-catalog") in derived_delete_report_labels_core()
    assert {spec["report_key"] for spec in delete_specs} >= {
        "vector_stores_deleted",
        "evidence_stores_deleted",
        "vector_progress_deleted",
    }
    assert {spec["report_key"] for spec in delete_file_specs} >= {
        "context_catalog_deleted",
    }
    assert {spec["action"] for spec in delete_file_specs} >= {"delete-always"}
    assert {spec["report_key"] for spec in conversation_delete_specs} >= {
        "goal_loops_deleted",
        "goal_runs_deleted",
        "retrieval_debug_deleted",
        "feedback_evals_deleted",
        "model_evals_deleted",
    }
    assert {spec["report_key"] for spec in conversation_delete_jsonl} >= {
        "feedback_deleted",
        "action_ledger_deleted",
        "memory_proposals_deleted",
        "study_job_events_deleted",
    }
    assert {spec["report_key"] for spec in conversation_delete_json_files} >= {
        "skill_suggestions_deleted",
        "profile_deleted",
        "maintenance_deleted",
        "study_state_deleted",
        "context_catalog_deleted",
    }
    assert {spec["action"] for spec in conversation_delete_json_files} >= {
        "filter-list",
        "delete-if-references-conversation",
        "clear-maintenance-if-references-conversation",
        "delete-always",
    }

    with isolated_state() as tmp:
        core_resolved = resolve_artifact_lifecycle_specs_core(
            [{"path_key": "kept", "artifact_kind": "kept"}, {"path_key": "missing", "artifact_kind": "missing"}],
            resolve_path=lambda key: tmp / f"{key}.json" if key == "kept" else None,
        )
        assert core_resolved == [{"artifact_kind": "kept", "path": tmp / "kept.json"}]

        resolved = m.resolve_artifact_lifecycle_specs(dependency_specs)
        assert len(resolved) == len(dependency_specs)
        assert all("path" in spec and "path_key" not in spec for spec in resolved)
        assert {spec["artifact_kind"] for spec in resolved} == {
            spec["artifact_kind"] for spec in dependency_specs
        }
        assert not (tmp / "state" / "goal-loops").exists()
        assert not (tmp / "state" / "conversations").exists()


def test_conversation_artifact_cleanup_report_is_service_owned(_m):
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = pathlib.Path(tmp_name)
        skill_suggestions = tmp / "skill-suggestions.json"
        profile = tmp / "profile.json"
        maintenance = tmp / "maintenance.json"
        study_state = tmp / "study-state.json"
        context_catalog = tmp / "context-catalog.json"
        skill_suggestions.write_text(
            json.dumps(
                {
                    "suggestions": [
                        {"id": "delete", "conversation_id": "conv-delete"},
                        {"id": "keep", "conversation_id": "conv-keep"},
                    ]
                }
            )
            + "\n",
            encoding="utf-8",
        )
        profile.write_text(json.dumps({"conversation_ids": ["conv-delete"]}) + "\n", encoding="utf-8")
        maintenance.write_text(
            json.dumps({"job_id": "maint-delete", "conversation_id": "conv-delete"}) + "\n",
            encoding="utf-8",
        )
        study_state.write_text(json.dumps({"owner_conversation_id": "conv-delete"}) + "\n", encoding="utf-8")
        context_catalog.write_text("{}\n", encoding="utf-8")

        path_map = {
            "skill_suggestions": skill_suggestions,
            "profile": profile,
            "maintenance_state": maintenance,
            "study_state": study_state,
            "context_catalog": context_catalog,
        }
        cleared_maintenance = []
        deleted_conversations = []

        def resolve_path(key: str) -> pathlib.Path:
            return path_map.get(key, tmp / f"{key}.json")

        def clear_maintenance(job_id):
            cleared_maintenance.append(job_id)
            maintenance.unlink()

        report = conversation_artifact_cleanup_report_core(
            conversation_id="conv-delete",
            resolve_path=resolve_path,
            cleanup_memories=lambda _conversation_id: 2,
            rewrite_jsonl=lambda _path, _conversation_id: 3,
            delete_json_dir=lambda _path, _conversation_id: 4,
            load_json=lambda path: json.loads(path.read_text(encoding="utf-8")),
            write_text=lambda path, text: path.write_text(text, encoding="utf-8"),
            unlink_path=lambda path: path.unlink(),
            clear_maintenance=clear_maintenance,
            cleanup_slot_cache=lambda _conversation_id: {
                "records_removed": 5,
                "files_deleted": 6,
                "service_owned_records": 7,
            },
            delete_conversation_file=lambda conversation_id: deleted_conversations.append(conversation_id) or True,
        )

        assert conversation_delete_report_template_core("conv-delete")["conversation_id"] == "conv-delete"
        assert report["memories_deleted"] == 2
        assert report["feedback_deleted"] == 3
        assert report["memory_proposals_deleted"] == 3
        assert report["vector_stores_deleted"] == 4
        assert report["goal_runs_deleted"] == 4
        assert report["skill_suggestions_deleted"] == 1
        assert report["profile_deleted"] is True
        assert report["maintenance_deleted"] is True
        assert report["study_state_deleted"] is True
        assert report["context_catalog_deleted"] is True
        assert report["slot_cache_records_deleted"] == 5
        assert report["slot_cache_files_deleted"] == 6
        assert report["slot_cache_service_owned_records"] == 7
        assert report["conversation_deleted"] is True
        assert cleared_maintenance == ["maint-delete"]
        assert deleted_conversations == ["conv-delete"]
        assert [row["id"] for row in json.loads(skill_suggestions.read_text(encoding="utf-8"))["suggestions"]] == [
            "keep"
        ]
        assert not profile.exists()
        assert not maintenance.exists()
        assert not study_state.exists()
        assert not context_catalog.exists()


def test_index_storage_scan_record_is_service_owned(_m):
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = pathlib.Path(tmp_name)
        chunk_path = tmp / "chunk.txt"
        chunk_path.write_text("stored body", encoding="utf-8")
        referenced_paths: set[pathlib.Path] = set()
        stored_by_digest: dict[str, list[dict]] = {}
        unique_digest_bytes: dict[str, int] = {}
        duplicate_refs: list[dict] = []
        record = {
            "id": "index-storage-scan",
            "name": "docs",
            "root": str(tmp),
            "files": [
                {
                    "path": str(tmp / "a.org"),
                    "chunks": [
                        {
                            "chunk": 1,
                            "content": "inline body",
                            "content_sha256": "inline-digest",
                        },
                        {
                            "chunk": 2,
                            "content_path": "chunk.txt",
                            "content_sha256": "stored-digest",
                            "stored_content_bytes": 0,
                        },
                        {
                            "chunk": 3,
                            "duplicate_of_existing_index": True,
                            "content_sha256": "duplicate-digest",
                            "content_bytes": 12,
                        },
                        {
                            "chunk": 4,
                            "content_path": "missing.txt",
                            "content_sha256": "missing-digest",
                        },
                    ],
                }
            ],
        }

        def chunk_content_path(_record, chunk):
            relpath = chunk.get("content_path")
            return tmp / relpath if relpath else None

        row = index_storage_scan_record_core(
            record,
            record_kind="index",
            referenced_paths=referenced_paths,
            stored_by_digest=stored_by_digest,
            unique_digest_bytes=unique_digest_bytes,
            duplicate_refs=duplicate_refs,
            chunk_content_path=chunk_content_path,
            path_size=lambda path: path.stat().st_size,
        )

        assert row["chunks"] == 4
        assert row["stored_chunks"] == 2
        assert row["duplicate_reference_chunks"] == 1
        assert row["missing_stored_chunks"] == 1
        assert chunk_path.resolve() in referenced_paths
        assert stored_by_digest["inline-digest"][0]["storage"] == "inline"
        assert stored_by_digest["stored-digest"][0]["storage"] == str(chunk_path)
        assert unique_digest_bytes["stored-digest"] == len("stored body".encode("utf-8"))
        assert duplicate_refs == [
            {
                "index_id": "index-storage-scan",
                "path": str(tmp / "a.org"),
                "chunk": 3,
                "content_sha256": "duplicate-digest",
                "logical_content_bytes": 12,
            }
        ]


def test_index_storage_orphan_chunk_files_is_service_owned(_m):
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = pathlib.Path(tmp_name)
        chunks = tmp / "index.chunks"
        chunks.mkdir()
        referenced = chunks / "000001-000001.txt"
        orphan = chunks / "000001-000002.txt"
        nested = chunks / "nested"
        nested.mkdir()
        nested_orphan = nested / "000002-000001.txt"
        referenced.write_text("keep", encoding="utf-8")
        orphan.write_text("delete", encoding="utf-8")
        nested_orphan.write_text("nested", encoding="utf-8")
        (chunks / "ignore.md").write_text("not a chunk text file", encoding="utf-8")
        cancel_calls = {"count": 0}

        def check_cancelled():
            cancel_calls["count"] += 1

        rows = index_storage_orphan_chunk_files_core(
            [chunks, tmp / "missing.chunks"],
            referenced_paths={referenced.resolve()},
            path_size=lambda path: path.stat().st_size,
            check_cancelled=check_cancelled,
        )

        assert {pathlib.Path(row["path"]).name for row in rows} == {
            "000001-000002.txt",
            "000002-000001.txt",
        }
        assert sum(row["bytes"] for row in rows) == len("delete".encode("utf-8")) + len("nested".encode("utf-8"))
        assert cancel_calls["count"] >= 3

        cancel_after_first = {"count": 0}

        def cancelling_check():
            cancel_after_first["count"] += 1
            if cancel_after_first["count"] >= 2:
                raise RuntimeError("cancelled orphan scan")

        try:
            index_storage_orphan_chunk_files_core(
                [chunks],
                referenced_paths=set(),
                path_size=lambda path: path.stat().st_size,
                check_cancelled=cancelling_check,
            )
            raise AssertionError("orphan scan should honor cancellation")
        except RuntimeError as exc:
            assert "cancelled orphan scan" in str(exc)


def test_index_storage_scan_records_orchestrates_indexes_and_partials(_m):
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = pathlib.Path(tmp_name)
        stored = tmp / "stored.txt"
        stored.write_text("stored", encoding="utf-8")
        index = {
            "id": "index-current",
            "files": [
                {
                    "path": str(tmp / "a.org"),
                    "chunks": [
                        {
                            "chunk": 1,
                            "content_path": "stored.txt",
                            "content_sha256": "stored-digest",
                        }
                    ],
                }
            ],
        }
        partial = {
            "id": "partial-old",
            "files": [
                {
                    "path": str(tmp / "b.org"),
                    "chunks": [
                        {
                            "chunk": 1,
                            "duplicate_of_existing_index": True,
                            "content_sha256": "stored-digest",
                            "content_bytes": 6,
                        }
                    ],
                }
            ],
        }
        cancel_calls = {"count": 0}

        def chunk_content_path(_record, chunk):
            relpath = chunk.get("content_path")
            return tmp / relpath if relpath else None

        def check_cancelled():
            cancel_calls["count"] += 1

        scan = index_storage_scan_records_core(
            indexes=[index],
            partials=[partial],
            latest_ids={"index-current"},
            resumable_partial_ids={"partial-old"},
            partial_superseded=lambda item: item.get("id") == "partial-old",
            chunk_content_path=chunk_content_path,
            path_size=lambda path: path.stat().st_size,
            check_cancelled=check_cancelled,
        )

        rows = scan["rows"]
        assert [row["kind"] for row in rows] == ["index", "partial"]
        assert rows[0]["latest_for_family"] is True
        assert rows[1]["resumable"] is True
        assert rows[1]["superseded"] is True
        assert stored.resolve() in scan["referenced_paths"]
        assert scan["unique_digest_bytes"]["stored-digest"] == len("stored".encode("utf-8"))
        assert scan["duplicate_refs"][0]["index_id"] == "partial-old"
        assert cancel_calls["count"] == 2

        cancelling_calls = {"count": 0}

        def cancelling_check():
            cancelling_calls["count"] += 1
            if cancelling_calls["count"] >= 2:
                raise RuntimeError("cancelled scan records")

        try:
            index_storage_scan_records_core(
                indexes=[index],
                partials=[partial],
                latest_ids=set(),
                resumable_partial_ids=set(),
                partial_superseded=lambda _item: False,
                chunk_content_path=chunk_content_path,
                path_size=lambda path: path.stat().st_size,
                check_cancelled=cancelling_check,
            )
            raise AssertionError("scan records should honor cancellation between records")
        except RuntimeError as exc:
            assert "cancelled scan records" in str(exc)


def test_index_storage_cleanup_sections_are_service_owned(_m):
    sections = index_storage_cleanup_sections_core(
        stale_superseded_indexes=[{"id": "old-index", "bytes": 10}],
        superseded_partial_count=2,
        superseded_partial_bytes=30,
        orphan_chunk_files=[{"path": "/tmp/orphan.txt", "bytes": 5}],
        older_complete_index_count=3,
        missing_duplicate_targets=[{"index_id": "missing-target"}],
        source_lifecycle_plans=[{"index": "needs-rebuild"}],
    )

    safe_by_kind = {row["kind"]: row for row in sections["safe_cleanup"]}
    blocked_by_kind = {row["kind"]: row for row in sections["blocked_cleanup"]}
    assert safe_by_kind["stale-superseded-indexes"]["bytes"] == 10
    assert safe_by_kind["superseded-partials"]["count"] == 2
    assert safe_by_kind["superseded-partials"]["bytes"] == 30
    assert safe_by_kind["orphan-chunk-files"]["bytes"] == 5
    assert blocked_by_kind["older-complete-indexes"]["count"] == 2
    assert blocked_by_kind["missing-duplicate-targets"]["safety"] == "repair-first"
    assert blocked_by_kind["source-lifecycle-work"]["safety"] == "rebuild-first"

    empty = index_storage_cleanup_sections_core(
        stale_superseded_indexes=[],
        superseded_partial_count=0,
        superseded_partial_bytes=0,
        orphan_chunk_files=[],
        older_complete_index_count=0,
        missing_duplicate_targets=[],
        source_lifecycle_plans=[],
    )
    assert empty == {"safe_cleanup": [], "blocked_cleanup": []}


def test_index_storage_audit_orchestration_is_service_owned(_m):
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = pathlib.Path(tmp_name)
        chunks = tmp / "idx.chunks"
        chunks.mkdir()
        stored = chunks / "stored.txt"
        orphan = chunks / "orphan.txt"
        stored.write_text("alpha", encoding="utf-8")
        orphan.write_text("orphan", encoding="utf-8")
        index = {
            "id": "idx",
            "name": "docs",
            "root": str(tmp),
            "files": [
                {
                    "path": str(tmp / "a.org"),
                    "chunks": [
                        {
                            "chunk": 1,
                            "content_path": "stored.txt",
                            "content_sha256": "digest-alpha",
                            "content_bytes": 5,
                        }
                    ],
                }
            ],
        }
        partial = {
            "id": "partial",
            "files": [
                {
                    "path": str(tmp / "b.org"),
                    "chunks": [
                        {
                            "chunk": 1,
                            "duplicate_of_existing_index": True,
                            "content_sha256": "digest-alpha",
                            "content_bytes": 5,
                        }
                    ],
                }
            ],
        }
        calls = []

        def chunk_content_path(_record, chunk):
            return chunks / str(chunk.get("content_path", ""))

        def cleanup_sections(**kwargs):
            calls.append(("cleanup", kwargs["superseded_partial_bytes"], len(kwargs["orphan_chunk_files"])))
            assert kwargs["missing_duplicate_targets"] == []
            assert kwargs["source_lifecycle_plans"] == [{"index": "idx", "apply_status": "blocked"}]
            return {
                "safe_cleanup": [{"kind": "superseded-partials", "count": kwargs["superseded_partial_count"]}],
                "blocked_cleanup": [{"kind": "source-lifecycle-work", "count": 1}],
            }

        audit = index_storage_audit_core(
            created="2026-06-01T00:00:00+00:00",
            indexes=[index],
            partials=[partial],
            latest_ids={"idx"},
            resumable_partial_ids={"partial"},
            superseded_partials=[partial],
            superseded_partial_bytes=42,
            stale_superseded_indexes=[],
            source_lifecycle_plans=[{"index": "idx", "apply_status": "blocked"}],
            data_dirs=[chunks],
            partial_superseded=lambda item: item.get("id") == "partial",
            chunk_content_path=chunk_content_path,
            path_size=lambda path: path.stat().st_size,
            cleanup_sections=cleanup_sections,
        )

        assert audit["schema"] == "index-storage-audit-v1"
        assert audit["index_count"] == 1
        assert audit["partial_count"] == 1
        assert audit["resumable_partial_count"] == 1
        assert audit["superseded_partial_count"] == 1
        assert audit["orphan_chunk_file_count"] == 1
        assert audit["orphan_chunk_files"][0]["path"] == str(orphan)
        assert audit["duplicate_reference_bytes_with_target"] == 5
        assert audit["missing_duplicate_target_count"] == 0
        assert audit["safe_cleanup"] == [{"kind": "superseded-partials", "count": 1}]
        assert audit["blocked_cleanup"] == [{"kind": "source-lifecycle-work", "count": 1}]
        assert calls == [("cleanup", 42, 1)]

        cancel_calls = {"count": 0}

        def check_cancelled():
            cancel_calls["count"] += 1
            if cancel_calls["count"] >= 2:
                raise RuntimeError("cancelled audit orchestration")

        try:
            index_storage_audit_core(
                created="2026-06-01T00:00:00+00:00",
                indexes=[index],
                partials=[partial],
                latest_ids={"idx"},
                resumable_partial_ids={"partial"},
                superseded_partials=[partial],
                superseded_partial_bytes=42,
                stale_superseded_indexes=[],
                source_lifecycle_plans=[],
                data_dirs=[chunks],
                partial_superseded=lambda _item: False,
                chunk_content_path=chunk_content_path,
                path_size=lambda path: path.stat().st_size,
                cleanup_sections=lambda **_kwargs: {"safe_cleanup": [], "blocked_cleanup": []},
                check_cancelled=check_cancelled,
            )
            raise AssertionError("index storage audit orchestration should honor cancellation")
        except RuntimeError as exc:
            assert "cancelled audit orchestration" in str(exc)


def test_source_lifecycle_report_service_owns_apply_decision(_m):
    assert json_references_index_core({"context_items": [{"kind": "index", "id": "old-index"}]}, "old-index")
    assert json_matching_source_paths_core({"sources": ["/tmp/docs/a.org"]}, {"/tmp/docs/a.org"}) == {
        "/tmp/docs/a.org"
    }
    assert "/tmp/docs/a.org" in source_lifecycle_affected_paths_core(
        [{"path": "/tmp/docs/a.org", "status": "ignored"}]
    )
    assert "/tmp/docs/a.org" in source_lifecycle_path_variants_core("/tmp/docs/a.org")
    grouped_paths = source_lifecycle_paths_by_status_core(
        [
            {"path": "/tmp/docs/a.org", "status": "changed"},
            {"path": "/tmp/docs/b.org", "status": "ignored"},
            {"path": "/tmp/docs/c.org", "status": "fresh"},
        ]
    )
    assert "/tmp/docs/a.org" in grouped_paths["changed"]
    assert "/tmp/docs/b.org" in grouped_paths["ignored"]
    assert "fresh" not in grouped_paths
    replacement, ready, reason = source_lifecycle_replacement_readiness_core(
        index={"id": "old-index"},
        latest_index={
            "id": "new-index",
            "files": [{"path": "/tmp/docs/a.org"}],
        },
        latest_status="fresh",
        source_lifecycle=[
            {"path": "/tmp/docs/a.org", "status": "changed"},
            {"path": "/tmp/docs/b.org", "status": "ignored"},
        ],
    )
    assert replacement["id"] == "new-index"
    assert ready is True
    assert "includes changed sources" in reason
    _replacement, ready, reason = source_lifecycle_replacement_readiness_core(
        index={"id": "old-index"},
        latest_index={
            "id": "new-index",
            "files": [{"path": "/tmp/docs/b.org"}],
        },
        latest_status="fresh",
        source_lifecycle=[
            {"path": "/tmp/docs/a.org", "status": "changed"},
            {"path": "/tmp/docs/b.org", "status": "ignored"},
        ],
    )
    assert ready is False
    assert "deleted or ignored" in reason
    cleanup_candidates = superseded_stale_index_candidates_core(
        [
            {"id": "old-a", "root": "/docs", "glob": "*.org", "created": "2026-05-01T00:00:00+00:00"},
            {"id": "new-a", "root": "/docs", "glob": "*.org", "created": "2026-05-02T00:00:00+00:00"},
            {"id": "fresh-b", "root": "/other", "glob": "*.org", "created": "2026-05-01T00:00:00+00:00"},
        ],
        family_key=lambda row: f"{row.get('root')}:{row.get('glob')}",
        index_sort_key=lambda row: (row.get("created", ""), row.get("id", "")),
        staleness=lambda row: ("stale", ["older index"]) if row.get("id") == "old-a" else ("fresh", []),
        bytes_estimate=lambda row: 64 if row.get("id") == "old-a" else 0,
    )
    assert len(cleanup_candidates) == 1
    assert cleanup_candidates[0]["index"]["id"] == "old-a"
    assert cleanup_candidates[0]["latest"]["id"] == "new-a"
    assert cleanup_candidates[0]["warnings"] == ["older index"]
    assert cleanup_candidates[0]["bytes"] == 64
    cleanup_cancel_calls = {"count": 0}
    cleanup_deleted = []

    def cleanup_cancel_before_delete():
        cleanup_cancel_calls["count"] += 1
        if cleanup_cancel_calls["count"] >= 4:
            raise RuntimeError("cancelled cleanup")

    try:
        cleanup_superseded_index_candidates_core(
            cleanup_candidates,
            schema="index-cleanup-v1",
            created="2026-05-31T00:00:00+00:00",
            dry_run=False,
            load_latest=lambda _latest_id: {"id": "new-a"},
            materialize_latest=lambda _latest: {"changed": False, "missing_chunks": 0},
            latest_missing_artifacts=lambda _latest: [],
            delete_snapshot=lambda index: cleanup_deleted.append(index["id"]) or {"index": index["id"]},
            check_cancelled=cleanup_cancel_before_delete,
        )
        raise AssertionError("cleanup cancellation should stop before deletion")
    except RuntimeError as exc:
        assert "cancelled cleanup" in str(exc)
    assert cleanup_deleted == []
    with tempfile.TemporaryDirectory() as source_tmp:
        source_root = pathlib.Path(source_tmp)
        kept = source_root / "kept.org"
        ignored = source_root / "ignored.org"
        changed = source_root / "changed.org"
        deleted = source_root / "deleted.org"
        for path in [kept, ignored, changed]:
            path.write_text("* source\n", encoding="utf-8")
        index_for_scan = {
            "id": "source-scan-index",
            "files": [
                {"path": str(kept), "status": "fresh"},
                {"path": str(ignored), "status": "fresh"},
                {"path": str(changed), "status": "stale"},
                {"path": str(deleted), "status": "fresh"},
            ],
        }
        scan = index_source_lifecycle_scan_core(
            index_for_scan,
            current_paths={str(kept.resolve()), str(changed.resolve())},
            root=source_root,
            ignore_rules=[
                {
                    "pattern": "ignored.org",
                    "directory": False,
                    "negated": False,
                    "line": 1,
                    "raw": "ignored.org",
                }
            ],
            file_status=lambda item: str(item.get("status", "fresh")),
        )
        assert index_file_path_keys_core(index_for_scan) >= {str(kept), str(kept.resolve())}
        assert scan["covered_files"] == 2
        assert str(ignored.resolve()) in scan["missing_paths"]
        statuses = {pathlib.Path(row["path"]).name: row["status"] for row in scan["source_lifecycle"]}
        assert statuses == {
            "ignored.org": "ignored",
            "changed.org": "changed",
            "deleted.org": "deleted",
        }
        assert scan["source_lifecycle_counts"] == {"ignored": 1, "changed": 1, "deleted": 1}
    record = source_artifact_record_core(
        artifact_id="artifact",
        artifact_kind="vector_store",
        state_path="/tmp/state/artifact.json",
        cleanup_policy="delete-derived",
        bytes_estimate=42,
    )
    assert record["bytes_estimate"] == 42
    assert record["cleanup_policy"] == "delete-derived"
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        json_dir = root / "json"
        json_dir.mkdir()
        json_path = json_dir / "vector.json"
        json_path.write_text(
            json.dumps(
                {
                    "id": "vector-store",
                    "source_index": "old-index",
                    "sources": [{"path": "/tmp/docs/a.org"}],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        jsonl_path = root / "feedback.jsonl"
        jsonl_path.write_text(
            json.dumps({"source": "/tmp/docs/a.org"}) + "\n"
            + "{not-json}\n"
            + json.dumps({"source_index": "other-index"}) + "\n",
            encoding="utf-8",
        )
        single_path = root / "profile.json"
        single_path.write_text(
            json.dumps({"source_indexes": ["old-index"], "note": "manual durable state"}) + "\n",
            encoding="utf-8",
        )

        def load_json(path):
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None

        assert json_paths_referencing_index_core(json_dir, "old-index", load_json=load_json) == [json_path]
        assert index_artifact_dependency_counts_core(
            "old-index",
            [
                {"path": json_dir, "artifact_kind": "vector_store"},
                {"path": root / "missing", "artifact_kind": "missing_kind"},
            ],
            load_json=load_json,
        ) == {"vector_store": 1, "missing_kind": 0}
        deletion_dir = root / "delete-json"
        deletion_dir.mkdir()
        (deletion_dir / "drop.json").write_text(
            json.dumps({"id": "drop", "source_index": "old-index"}) + "\n",
            encoding="utf-8",
        )
        (deletion_dir / "keep.json").write_text(
            json.dumps({"id": "keep", "source_index": "new-index"}) + "\n",
            encoding="utf-8",
        )
        assert delete_json_artifacts_referencing_index_core(
            deletion_dir,
            "old-index",
            load_json=load_json,
            unlink_path=lambda path: path.unlink(),
        ) == 1
        assert not (deletion_dir / "drop.json").exists()
        assert (deletion_dir / "keep.json").exists()

        records = collect_source_lifecycle_artifact_records_core(
            index_id="old-index",
            source_paths={"/tmp/docs/a.org"},
            load_json=load_json,
            path_size=lambda path: path.stat().st_size,
            json_dirs=[
                {
                    "path": json_dir,
                    "artifact_kind": "vector_store",
                    "cleanup_policy": "delete-derived",
                }
            ],
            jsonl_files=[
                {
                    "path": jsonl_path,
                    "artifact_kind": "response_feedback",
                    "cleanup_policy": "manual-review",
                }
            ],
            json_files=[
                {
                    "path": single_path,
                    "artifact_id": "profile",
                    "artifact_kind": "profile_dossier",
                    "cleanup_policy": "manual-review",
                }
            ],
        )
        assert [item["artifact_kind"] for item in records] == [
            "vector_store",
            "profile_dossier",
            "response_feedback",
        ]
        assert records[0]["artifact_id"] == "vector-store"
        assert records[0]["cleanup_policy"] == "delete-derived"
        assert records[0]["source_index_ids"] == ["old-index"]
        assert records[0]["source_paths"] == ["/tmp/docs/a.org"]
        assert records[1]["artifact_id"] == "profile"
        assert records[1]["source_index_ids"] == ["old-index"]
        assert records[2]["artifact_id"] == "feedback"
        assert records[2]["row_count"] == 1
        assert records[2]["source_paths"] == ["/tmp/docs/a.org"]
        assert all(item["bytes_estimate"] > 0 for item in records)

        index_file = root / "old-index.json"
        progress_file = root / "old-index.progress.json"
        partial_file = root / "old-index.partial.json"
        chunk_dir = root / "old-index.chunks"
        chunk_dir.mkdir()
        (chunk_dir / "1.txt").write_text("chunk text", encoding="utf-8")
        for path in [index_file, progress_file, partial_file]:
            path.write_text(json.dumps({"id": path.stem}) + "\n", encoding="utf-8")
        derived_dir = root / "derived"
        derived_dir.mkdir()
        (derived_dir / "derived.json").write_text(
            json.dumps({"id": "derived", "source_index": "old-index"}) + "\n",
            encoding="utf-8",
        )
        (derived_dir / "unrelated.json").write_text(
            json.dumps({"id": "unrelated", "source_index": "other-index"}) + "\n",
            encoding="utf-8",
        )
        context_catalog = root / "context-catalog.json"
        context_catalog.write_text(
            json.dumps({"indexes": [{"id": "old-index"}]}) + "\n",
            encoding="utf-8",
        )

        deletion_report = delete_index_snapshot_artifacts_core(
            {"id": "old-index"},
            index_path=index_file,
            progress_path=progress_file,
            partial_path=partial_file,
            chunk_dir=chunk_dir,
            json_artifact_dirs=[{"path": derived_dir, "report_key": "derived_deleted"}],
            json_artifact_files=[
                {
                    "path": context_catalog,
                    "report_key": "context_catalog_deleted",
                    "action": "delete-always",
                }
            ],
            load_json=load_json,
            path_size=lambda path: path.stat().st_size,
            tree_size=lambda path: sum(item.stat().st_size for item in path.rglob("*") if item.is_file()),
            unlink_path=lambda path: path.unlink(),
            remove_tree=lambda path: shutil.rmtree(path, ignore_errors=True),
        )
        assert deletion_report["index_deleted"] is True
        assert deletion_report["progress_deleted"] is True
        assert deletion_report["partial_deleted"] is True
        assert deletion_report["chunk_dir_deleted"] is True
        assert deletion_report["derived_deleted"] == 1
        assert deletion_report["context_catalog_deleted"] is True
        assert deletion_report["bytes"] > 0
        assert not index_file.exists()
        assert not progress_file.exists()
        assert not partial_file.exists()
        assert not chunk_dir.exists()
        assert not context_catalog.exists()
        assert not (derived_dir / "derived.json").exists()
        assert (derived_dir / "unrelated.json").exists()

    index = {
        "id": "old-index",
        "name": "docs",
        "root": "/tmp/docs",
        "glob": "*.org",
    }
    summary = {
        "status": "stale",
        "warnings": ["source changed"],
        "source_lifecycle": [
            {
                "path": "/tmp/docs/a.org",
                "status": "ignored",
                "recommended_action": "detach-derived-artifacts",
            }
        ],
    }
    artifacts = [
        {
            "artifact_id": "vec",
            "artifact_kind": "vector_store",
            "cleanup_policy": "delete-derived",
            "bytes_estimate": 120,
        },
        {
            "artifact_id": "ledger",
            "artifact_kind": "action_ledger",
            "cleanup_policy": "manual-review",
            "bytes_estimate": 80,
        },
    ]
    deleted = []
    invalidated = []

    def delete_snapshot(item):
        deleted.append(item["id"])
        return {"index": item["id"], "index_deleted": True, "vector_stores_deleted": 1}

    def invalidate_catalog():
        invalidated.append(True)

    dry_run = build_source_lifecycle_report(
        index=index,
        summary=summary,
        artifact_records=artifacts,
        replacement_index={"id": "new-index"},
        replacement_ready=True,
        replacement_reason="replacement is fresh",
        created="2026-05-31T00:00:00+00:00",
        apply=False,
        delete_snapshot=delete_snapshot,
        invalidate_catalog=invalidate_catalog,
    )
    assert dry_run["schema"] == "source-lifecycle-report-v1"
    assert dry_run["dry_run"] is True
    assert dry_run["plan"]["apply_status"] == "ready"
    assert dry_run["plan"]["derived_artifact_count"] == 1
    assert dry_run["plan"]["manual_review_artifact_count"] == 1
    assert deleted == []
    plan_summary = source_lifecycle_plan_summary_core(
        index=index,
        cleanup_plan=dry_run["plan"],
        replacement_reason=dry_run["replacement"]["reason"],
    )
    assert plan_summary["index"] == "old-index"
    assert plan_summary["replacement_index"] == "new-index"
    assert plan_summary["replacement_reason"] == "replacement is fresh"
    assert plan_summary["derived_artifact_count"] == 1
    assert plan_summary["manual_review_artifact_count"] == 1

    lifecycle_cancel_calls = {"count": 0}
    lifecycle_deleted = []

    def lifecycle_cancel_before_delete():
        lifecycle_cancel_calls["count"] += 1
        if lifecycle_cancel_calls["count"] >= 3:
            raise RuntimeError("cancelled source lifecycle")

    try:
        build_source_lifecycle_report(
            index=index,
            summary=summary,
            artifact_records=artifacts,
            replacement_index={"id": "new-index"},
            replacement_ready=True,
            replacement_reason="replacement is fresh",
            apply=True,
            yes=True,
            delete_snapshot=lambda item: lifecycle_deleted.append(item["id"]) or {"index": item["id"]},
            check_cancelled=lifecycle_cancel_before_delete,
        )
        raise AssertionError("source lifecycle cancellation should stop before deletion")
    except RuntimeError as exc:
        assert "cancelled source lifecycle" in str(exc)
    assert lifecycle_deleted == []

    try:
        build_source_lifecycle_report(
            index=index,
            summary=summary,
            artifact_records=artifacts,
            replacement_index={"id": "new-index"},
            replacement_ready=True,
            replacement_reason="replacement is fresh",
            apply=True,
            yes=False,
            delete_snapshot=delete_snapshot,
        )
        raise AssertionError("source lifecycle apply should require explicit confirmation")
    except SystemExit as exc:
        assert "--yes" in str(exc)

    applied = build_source_lifecycle_report(
        index=index,
        summary=summary,
        artifact_records=artifacts,
        replacement_index={"id": "new-index"},
        replacement_ready=True,
        replacement_reason="replacement is fresh",
        apply=True,
        yes=True,
        delete_snapshot=delete_snapshot,
        invalidate_catalog=invalidate_catalog,
    )
    assert applied["applied"]["status"] == "deleted-superseded-index-snapshot"
    assert applied["applied"]["manual_review_artifacts_preserved"] == 1
    assert deleted == ["old-index"]
    assert invalidated == [True]
    text = format_source_lifecycle_report_core(applied)
    assert "manual review: 1 durable artifact(s)" in text
    assert "action ledgers, or goal-loop records" in text
    assert "deleted: index=True chunks=" in text

    changed_summary = dict(summary)
    changed_summary["source_lifecycle"] = [
        {
            "path": "/tmp/docs/a.org",
            "status": "changed",
            "recommended_action": "reprocess-from-source",
        }
    ]
    blocked = build_source_lifecycle_report(
        index=index,
        summary=changed_summary,
        artifact_records=artifacts,
        replacement_index={"id": "new-index"},
        replacement_ready=False,
        replacement_reason="replacement is fresh",
        apply=True,
        yes=True,
        delete_snapshot=delete_snapshot,
    )
    assert blocked["applied"]["status"] == "blocked"
    assert "changed sources require source reprocessing" in blocked["applied"]["reason"]
    assert deleted == ["old-index"]


def test_index_snapshot_deletion_honors_cancellation_inside_artifact_loop(_m):
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        artifact_dir = root / "derived"
        artifact_dir.mkdir()
        first = artifact_dir / "a-first.json"
        second = artifact_dir / "b-second.json"
        for path in [first, second]:
            path.write_text(
                json.dumps({"id": path.stem, "source_index": "old-index"}) + "\n",
                encoding="utf-8",
            )

        def load_json(path):
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None

        calls = {"count": 0}

        def cancel_after_first_derived_delete():
            calls["count"] += 1
            if calls["count"] >= 7:
                raise RuntimeError("cancelled derived cleanup")

        try:
            delete_index_snapshot_artifacts_core(
                {"id": "old-index"},
                index_path=root / "old-index.json",
                progress_path=root / "old-index.progress.json",
                partial_path=root / "old-index.partial.json",
                chunk_dir=root / "old-index.chunks",
                json_artifact_dirs=[{"path": artifact_dir, "report_key": "derived_deleted"}],
                load_json=load_json,
                unlink_path=lambda path: path.unlink(),
                remove_tree=lambda path: shutil.rmtree(path, ignore_errors=True),
                check_cancelled=cancel_after_first_derived_delete,
            )
            raise AssertionError("index snapshot deletion should honor artifact-loop cancellation")
        except RuntimeError as exc:
            assert "cancelled derived cleanup" in str(exc)

        assert not first.exists()
        assert second.exists()


def test_source_lifecycle_report_from_index_owns_orchestration(_m):
    index = {
        "id": "old-index",
        "name": "docs",
        "root": "/tmp/docs",
        "glob": "*.org",
    }
    lifecycle_row = {
        "path": "/tmp/docs/a.org",
        "status": "ignored",
        "recommended_action": "detach-derived-artifacts",
    }
    calls = []

    def summary_for_index(item):
        calls.append(("summary", item.get("id")))
        return {
            "status": "stale",
            "warnings": ["source ignored"],
            "source_lifecycle": [lifecycle_row],
        }

    def replacement_for_index(item, source_paths, source_lifecycle):
        calls.append(("replacement", item.get("id"), sorted(source_paths), len(source_lifecycle)))
        assert "/tmp/docs/a.org" in source_paths
        return {"id": "new-index"}, True, "replacement is fresh"

    def artifact_records_for_index(index_id, source_paths):
        calls.append(("artifacts", index_id, sorted(source_paths)))
        return [
            {
                "artifact_id": "vec",
                "artifact_kind": "vector_store",
                "cleanup_policy": "delete-derived",
                "bytes_estimate": 100,
            }
        ]

    report = source_lifecycle_report_from_index_core(
        index,
        summary_for_index=summary_for_index,
        replacement_for_index=replacement_for_index,
        artifact_records_for_index=artifact_records_for_index,
        created="2026-06-01T00:00:00+00:00",
        delete_snapshot=lambda _index: {"index_deleted": True},
        invalidate_catalog=lambda: calls.append(("invalidate",)),
    )
    assert report["schema"] == "source-lifecycle-report-v1"
    assert report["replacement"]["id"] == "new-index"
    assert report["plan"]["status"] == "cleanup-ready"
    assert report["plan"]["derived_artifact_count"] == 1
    assert calls == [
        ("summary", "old-index"),
        ("replacement", "old-index", ["/tmp/docs/a.org"], 1),
        ("artifacts", "old-index", ["/tmp/docs/a.org"]),
    ]

    fresh_calls = []
    fresh_report = source_lifecycle_report_from_index_core(
        index,
        summary_for_index=lambda _index: fresh_calls.append("summary") or {"status": "fresh", "source_lifecycle": []},
        replacement_for_index=lambda *_args: fresh_calls.append("replacement") or (None, False, ""),
        artifact_records_for_index=lambda *_args: fresh_calls.append("artifacts") or [],
    )
    assert fresh_report["replacement"]["reason"] == "all indexed sources are fresh"
    assert fresh_report["artifact_record_count"] == 0
    assert fresh_calls == ["summary"]

    cancel_calls = {"count": 0}

    def check_cancelled():
        cancel_calls["count"] += 1
        if cancel_calls["count"] >= 2:
            raise RuntimeError("cancelled orchestration")

    try:
        source_lifecycle_report_from_index_core(
            index,
            summary_for_index=summary_for_index,
            replacement_for_index=replacement_for_index,
            artifact_records_for_index=artifact_records_for_index,
            check_cancelled=check_cancelled,
        )
        raise AssertionError("source lifecycle orchestration should honor cancellation")
    except RuntimeError as exc:
        assert "cancelled orchestration" in str(exc)


def test_source_lifecycle_storage_plan_summary_from_index_is_service_owned(_m):
    index = {
        "id": "old-index",
        "name": "docs",
        "root": "/tmp/docs",
        "glob": "*.org",
    }
    lifecycle = [
        {
            "path": "/tmp/docs/a.org",
            "status": "changed",
            "recommended_action": "reprocess-from-source",
        }
    ]
    calls = []

    def summary_for_index(_index):
        calls.append("summary")
        return {
            "artifact_lifecycle_plan": {"status": "needs-work"},
            "source_lifecycle": lifecycle,
        }

    def replacement_for_index(_index, source_paths, source_lifecycle):
        calls.append(("replacement", sorted(source_paths), len(source_lifecycle)))
        return {"id": "new-index"}, True, "replacement includes changed source"

    def artifact_records_for_index(index_id, source_paths):
        calls.append(("artifacts", index_id, sorted(source_paths)))
        return [
            {
                "artifact_id": "vec",
                "artifact_kind": "vector_store",
                "cleanup_policy": "delete-derived",
                "bytes_estimate": 64,
            }
        ]

    row = source_lifecycle_storage_plan_summary_from_index_core(
        index,
        summary_for_index=summary_for_index,
        replacement_for_index=replacement_for_index,
        artifact_records_for_index=artifact_records_for_index,
    )
    assert row is not None
    assert row["index"] == "old-index"
    assert row["replacement_index"] == "new-index"
    assert row["replacement_reason"] == "replacement includes changed source"
    assert row["derived_artifact_count"] == 1
    assert calls == [
        "summary",
        ("artifacts", "old-index", ["/tmp/docs/a.org"]),
        ("replacement", ["/tmp/docs/a.org"], 1),
    ]

    skipped_calls = []
    skipped = source_lifecycle_storage_plan_summary_from_index_core(
        index,
        summary_for_index=lambda _index: skipped_calls.append("summary") or {"artifact_lifecycle_plan": {"status": "fresh"}},
        replacement_for_index=lambda *_args: skipped_calls.append("replacement") or (None, False, ""),
        artifact_records_for_index=lambda *_args: skipped_calls.append("artifacts") or [],
    )
    assert skipped is None
    assert skipped_calls == ["summary"]

    cancel_calls = {"count": 0}

    def check_cancelled():
        cancel_calls["count"] += 1
        if cancel_calls["count"] >= 2:
            raise RuntimeError("cancelled storage plan")

    try:
        source_lifecycle_storage_plan_summary_from_index_core(
            index,
            summary_for_index=summary_for_index,
            replacement_for_index=replacement_for_index,
            artifact_records_for_index=artifact_records_for_index,
            check_cancelled=check_cancelled,
        )
        raise AssertionError("storage lifecycle summary should honor cancellation")
    except RuntimeError as exc:
        assert "cancelled storage plan" in str(exc)


def test_source_lifecycle_storage_plan_summaries_from_indexes_are_service_owned(_m):
    indexes = [
        {"id": "old-a", "name": "docs", "root": "/tmp/docs"},
        {"id": "fresh-b", "name": "docs", "root": "/tmp/docs"},
        {"id": "old-c", "name": "docs", "root": "/tmp/docs"},
    ]
    lifecycle_by_id = {
        "old-a": [
            {
                "path": "/tmp/docs/a.org",
                "status": "changed",
                "recommended_action": "reprocess-from-source",
            }
        ],
        "old-c": [
            {
                "path": "/tmp/docs/c.org",
                "status": "ignored",
                "recommended_action": "detach-derived-artifacts",
            }
        ],
    }
    calls = []

    def summary_for_index(index):
        index_id = index.get("id", "")
        calls.append(("summary", index_id))
        if index_id == "fresh-b":
            return {"artifact_lifecycle_plan": {"status": "fresh"}, "source_lifecycle": []}
        return {
            "artifact_lifecycle_plan": {"status": "needs-work"},
            "source_lifecycle": lifecycle_by_id[index_id],
        }

    def replacement_for_index(index, source_paths, source_lifecycle):
        calls.append(("replacement", index.get("id", ""), sorted(source_paths), len(source_lifecycle)))
        return {"id": f"new-{index.get('id', '')}"}, True, "replacement includes changed source"

    def artifact_records_for_index(index_id, source_paths):
        calls.append(("artifacts", index_id, sorted(source_paths)))
        return [
            {
                "artifact_id": f"vec-{index_id}",
                "artifact_kind": "vector_store",
                "cleanup_policy": "delete-derived",
                "bytes_estimate": 32,
            }
        ]

    rows = source_lifecycle_storage_plan_summaries_from_indexes_core(
        indexes,
        summary_for_index=summary_for_index,
        replacement_for_index=replacement_for_index,
        artifact_records_for_index=artifact_records_for_index,
    )
    assert [row["index"] for row in rows] == ["old-a", "old-c"]
    assert [row["replacement_index"] for row in rows] == ["new-old-a", "new-old-c"]
    assert calls == [
        ("summary", "old-a"),
        ("artifacts", "old-a", ["/tmp/docs/a.org"]),
        ("replacement", "old-a", ["/tmp/docs/a.org"], 1),
        ("summary", "fresh-b"),
        ("summary", "old-c"),
        ("artifacts", "old-c", ["/tmp/docs/c.org"]),
        ("replacement", "old-c", ["/tmp/docs/c.org"], 1),
    ]

    cancel_calls = {"count": 0}

    def check_cancelled():
        cancel_calls["count"] += 1
        if cancel_calls["count"] >= 2:
            raise RuntimeError("cancelled storage plan list")

    try:
        source_lifecycle_storage_plan_summaries_from_indexes_core(
            indexes,
            summary_for_index=summary_for_index,
            replacement_for_index=replacement_for_index,
            artifact_records_for_index=artifact_records_for_index,
            check_cancelled=check_cancelled,
        )
        raise AssertionError("storage lifecycle summary list should honor cancellation")
    except RuntimeError as exc:
        assert "cancelled storage plan list" in str(exc)


def test_source_lifecycle_apply_deletes_only_safe_superseded_derived_artifacts(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "a.org"
        keeper = docs / "b.org"
        source.write_text("* TODO [#A] Alpha\n", encoding="utf-8")
        keeper.write_text("* TODO [#B] Bravo\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: "summary"
            old_index = m.build_document_index(str(docs))
            old_index["created"] = "2026-05-01T00:00:00+00:00"
            m.atomic_write(m.index_path(old_index["id"]), json.dumps(old_index, ensure_ascii=False, indent=2) + "\n")

            m.atomic_write(
                m.vector_store_path("vec-source-lifecycle-apply"),
                json.dumps({"id": "vec-source-lifecycle-apply", "source_index": old_index["id"]}) + "\n",
            )
            m.atomic_write(
                m.evidence_store_path("ev-source-lifecycle-apply"),
                json.dumps({"id": "ev-source-lifecycle-apply", "source_index": old_index["id"]}) + "\n",
            )
            m.atomic_write(
                m.topic_path("topic-source-lifecycle-apply"),
                json.dumps({"id": "topic-source-lifecycle-apply", "source_index": old_index["id"]}) + "\n",
            )
            m.atomic_write(
                m.action_eval_path("action-source-lifecycle-apply"),
                json.dumps({"id": "action-source-lifecycle-apply", "source_index": old_index["id"]}) + "\n",
            )
            m.atomic_write(
                m.model_eval_path("model-source-lifecycle-apply"),
                json.dumps({"id": "model-source-lifecycle-apply", "source_index": old_index["id"]}) + "\n",
            )
            m.atomic_write(
                m.context_catalog_path(),
                json.dumps(
                    {
                        "schema": "motoko-context-catalog-v1",
                        "indexes": [{"id": old_index["id"], "root": str(docs)}],
                        "source_paths": [str(source)],
                    },
                    ensure_ascii=False,
                )
                + "\n",
            )
            m.atomic_write(
                m.goal_run_path("goal-source-lifecycle-apply"),
                json.dumps(
                    {
                        "id": "goal-source-lifecycle-apply",
                        "source_index": old_index["id"],
                        "sources": [{"path": str(source)}],
                    },
                    ensure_ascii=False,
                )
                + "\n",
            )
            m.append_jsonl(
                m.action_ledger_path(),
                {
                    "schema": "motoko-action-ledger-v1",
                    "id": "action-ledger-source-lifecycle-apply",
                    "source_index": old_index["id"],
                    "path": str(source),
                },
            )
            m.append_jsonl(
                m.response_feedback_path(),
                {
                    "schema": m.RESPONSE_FEEDBACK_SCHEMA_VERSION,
                    "id": "feedback-source-lifecycle-apply",
                    "sources": [{"path": str(source), "index": old_index["id"]}],
                },
            )

            (docs / ".motokoignore").write_text("a.org\n", encoding="utf-8")
            new_index = m.build_document_index(str(docs))
            new_index["created"] = "2026-05-02T00:00:00+00:00"
            m.atomic_write(m.index_path(new_index["id"]), json.dumps(new_index, ensure_ascii=False, indent=2) + "\n")

            report = m.source_lifecycle_report_for_index(old_index)
            plan = report["plan"]
            assert plan["status"] == "cleanup-ready"
            assert plan["apply_status"] == "ready"
            assert plan["source_counts"]["ignored"] == 1
            affected = {(item["kind"], item["policy"]): item["count"] for item in plan["affected_artifacts"]}
            assert affected[("action_eval", "delete-derived")] == 1
            assert affected[("context_catalog", "delete-derived")] == 1
            assert affected[("model_eval", "delete-derived")] == 1
            assert affected[("action_ledger", "manual-review")] == 1
            assert affected[("goal_run", "manual-review")] == 1
            assert plan["derived_artifact_count"] == 6
            assert plan["manual_review_artifact_count"] == 3
            assert m.response_feedback_path().exists()
            assert m.context_catalog_path().exists()

            applied = m.source_lifecycle_report_for_index(old_index, apply=True, yes=True)
            assert applied["applied"]["status"] == "deleted-superseded-index-snapshot"
            assert applied["applied"]["deleted"]["context_catalog_deleted"] is True
            assert not m.index_path(old_index["id"]).exists()
            assert m.index_path(new_index["id"]).exists()
            assert not m.vector_store_path("vec-source-lifecycle-apply").exists()
            assert not m.evidence_store_path("ev-source-lifecycle-apply").exists()
            assert not m.topic_path("topic-source-lifecycle-apply").exists()
            assert not m.action_eval_path("action-source-lifecycle-apply").exists()
            assert not m.model_eval_path("model-source-lifecycle-apply").exists()
            assert not m.context_catalog_path().exists()
            assert m.goal_run_path("goal-source-lifecycle-apply").exists()
            assert m.response_feedback_path().exists()
            assert m.read_jsonl(m.response_feedback_path())[0]["id"] == "feedback-source-lifecycle-apply"
            assert m.read_jsonl(m.action_ledger_path())[0]["id"] == "action-ledger-source-lifecycle-apply"
        finally:
            m.quiet_model = old_quiet_model


def test_index_signal_enrichment_upgrades_legacy_index(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "sample-planning.org").write_text("* TODO [#A] Enrich legacy task\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: "summary"
            index = m.build_document_index(str(docs))
            legacy = dict(index)
            legacy.pop("signals", None)
            legacy.pop("signal_summary", None)
            legacy.pop("signal_schema", None)
            legacy.pop("corpus_profile", None)
            legacy.pop("corpus_profile_text", None)
            legacy.pop("corpus_profile_schema", None)
            legacy.pop("corpus_profile_artifact", None)
            legacy.pop("corpus_summary_artifact", None)
            legacy["files"] = []
            for file_item in index["files"]:
                legacy_file = dict(file_item)
                legacy_file.pop("signals", None)
                legacy_file.pop("summary_artifact", None)
                legacy_file["chunks"] = []
                for chunk in file_item["chunks"]:
                    legacy_chunk = dict(chunk)
                    legacy_chunk.pop("signals", None)
                    legacy_chunk.pop("summary_artifact", None)
                    legacy_file["chunks"].append(legacy_chunk)
                legacy["files"].append(legacy_file)
            m.atomic_write(m.index_path(index["id"]), json.dumps(legacy, ensure_ascii=False, indent=2) + "\n")

            loaded = m.load_index_exact(index["id"])
            assert m.index_needs_signal_enrichment(loaded)
            enriched, changed, note = m.enrich_index_signals(loaded)
            assert changed
            assert "enriched" in note
            assert enriched["signal_schema"] == m.SIGNAL_SCHEMA_VERSION
            assert enriched["signals"]["priorities"]["A"] == 1
            assert "Enrich legacy task" in enriched["signal_summary"]
            assert enriched["corpus_profile_schema"] == m.CORPUS_PROFILE_SCHEMA_VERSION
            assert "Enrich legacy task" in enriched["corpus_profile_text"]
            assert enriched["corpus_summary_artifact"]["quality_status"] == "legacy-unverified"
            assert enriched["files"][0]["summary_artifact"]["quality_status"] == "legacy-unverified"
            assert not m.index_needs_signal_enrichment(enriched)
            assert not m.index_needs_corpus_profile(enriched)
            assert not m.index_needs_summary_provenance(enriched)
        finally:
            m.quiet_model = old_quiet_model


def test_empty_org_signal_upgrade_converges(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "notes.org").write_text("* Notes\nPlain note without task metadata.\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: "summary"
            index = m.build_document_index(str(docs))
            assert not m.index_needs_signal_enrichment(index)

            legacy = dict(index)
            legacy["files"] = []
            for file_item in index["files"]:
                legacy_file = dict(file_item)
                legacy_file.pop("signals", None)
                legacy_file["chunks"] = []
                for chunk in file_item["chunks"]:
                    legacy_chunk = dict(chunk)
                    legacy_chunk.pop("signals", None)
                    legacy_file["chunks"].append(legacy_chunk)
                legacy["files"].append(legacy_file)
            m.atomic_write(m.index_path(legacy["id"]), json.dumps(legacy, ensure_ascii=False, indent=2) + "\n")

            upgraded, changed, note = m.upgrade_index_artifacts(legacy)
            assert changed, note
            assert not m.index_needs_signal_enrichment(upgraded)
            upgraded_again, changed_again, note_again = m.upgrade_index_artifacts(upgraded)
            assert upgraded_again["id"] == upgraded["id"]
            assert not changed_again, note_again
        finally:
            m.quiet_model = old_quiet_model


def test_index_repair_regenerates_failed_chunk_artifacts(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "sample-planning.org"
        source.write_text(
            "\n".join(
                [
                    "* TODO [#A] Repair sample packet",
                    "DEADLINE: <2026-05-22 Fri>",
                    "Example Recipient needs the review packet.",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        old_summarize_text = m.summarize_text
        try:
            m.quiet_model = lambda *args, **kwargs: "initial summary"
            index = m.build_document_index(str(docs))
            damaged = dict(index)
            damaged["corpus_summary"] = ""
            damaged["files"] = []
            for file_item in index["files"]:
                damaged_file = dict(file_item)
                damaged_file["summary"] = ""
                damaged_file["chunks"] = []
                for chunk in file_item["chunks"]:
                    damaged_chunk = dict(chunk)
                    damaged_chunk["summary"] = ""
                    damaged_file["chunks"].append(damaged_chunk)
                damaged["files"].append(damaged_file)
            m.atomic_write(m.index_path(damaged["id"]), json.dumps(damaged, ensure_ascii=False, indent=2) + "\n")

            def repair_summary(label, text, instruction, **kwargs):
                route = kwargs.get("route")
                if route == m.MODEL_ROUTE_INDEX_CHUNK:
                    return "TODO [#A] Repair sample packet due 2026-05-22 for Example Recipient."
                if route == m.MODEL_ROUTE_INDEX_FILE:
                    return "sample-planning.org tracks the sample packet repair task and deadline."
                return "The corpus contains the sample packet repair task."

            m.summarize_text = repair_summary
            repaired, changed, note = m.repair_index_artifacts(damaged, limit=4)
            assert changed, note
            assert "index quality repaired" in note
            assert repaired["repair_history"][-1]["chunk_repairs"] == 1
            assert repaired["files"][0]["summary"]
            assert repaired["files"][0]["chunks"][0]["summary"]
            assert repaired["corpus_summary"]
            assert m.index_quality_gate(repaired)["status"] == "pass", m.format_index_quality_gate(m.index_quality_gate(repaired))
        finally:
            m.quiet_model = old_quiet_model
            m.summarize_text = old_summarize_text


def test_background_study_repairs_quality_failure(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "sample-planning.org"
        source.write_text("* TODO [#A] Background repair task\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        old_summarize_text = m.summarize_text
        old_repair_subprocess = m.repair_indexes_needing_quality_subprocess
        try:
            m.quiet_model = lambda *args, **kwargs: "initial summary"
            index = m.build_document_index(str(docs))
            damaged = dict(index)
            damaged["files"] = []
            for file_item in index["files"]:
                damaged_file = dict(file_item)
                damaged_file["chunks"] = []
                for chunk in file_item["chunks"]:
                    damaged_chunk = dict(chunk)
                    damaged_chunk["summary"] = ""
                    damaged_file["chunks"].append(damaged_chunk)
                damaged["files"].append(damaged_file)
            m.atomic_write(m.index_path(damaged["id"]), json.dumps(damaged, ensure_ascii=False, indent=2) + "\n")

            def repair_summary(label, text, instruction, **kwargs):
                if kwargs.get("route") == m.MODEL_ROUTE_INDEX_CHUNK:
                    return "TODO [#A] Background repair task."
                if kwargs.get("route") == m.MODEL_ROUTE_INDEX_FILE:
                    return "sample-planning.org contains the background repair task."
                return "Corpus summary for the background repair task."

            m.summarize_text = repair_summary
            m.repair_indexes_needing_quality_subprocess = lambda **kwargs: m.repair_indexes_needing_quality(
                limit=kwargs.get("limit"),
                quiet=kwargs.get("quiet", True),
                cancel_event=kwargs.get("cancel_event"),
            )
            conv = m.new_conversation("Repair background")
            notes = m.background_study_step(conv)
            repaired = m.load_index_exact(index["id"])
            assert any("index quality repaired" in note for note in notes)
            assert m.index_quality_gate(repaired)["status"] == "pass", m.format_index_quality_gate(m.index_quality_gate(repaired))
        finally:
            m.quiet_model = old_quiet_model
            m.summarize_text = old_summarize_text
            m.repair_indexes_needing_quality_subprocess = old_repair_subprocess


def test_index_signal_enrichment_skips_active_index(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / "sample-planning.org").write_text("* TODO Active task\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        old_quiet_model = m.quiet_model
        try:
            m.quiet_model = lambda *args, **kwargs: "summary"
            index = m.build_document_index(str(docs))
            m.write_index_progress({"id": index["id"], "status": "running", "phase": "summarizing chunk"})
            try:
                m.enrich_index_signals(index)
            except SystemExit as exc:
                assert "still being built" in str(exc)
            else:
                raise AssertionError("active index enrichment should be refused")
        finally:
            m.quiet_model = old_quiet_model


def test_repo_context_item(m):
    with isolated_state() as tmp:
        item = m.context_item_from_repo_report("status", tmp, "repo: fake\nclean")
        text, sources = m.render_context_with_sources([item], "")
        assert "repo:status" in text
        assert "clean" in text
        assert sources[0]["kind"] == "repo"
        assert sources[0]["command"] == "status"


def test_core_context_renderer_uses_injected_loaders(m):
    items = [
        {"kind": "index", "id": "idx"},
        {"kind": "repo", "command": "status", "root": "/repo", "content": "clean", "bytes": 5},
        {"kind": "file", "path": "/tmp/a.txt", "content": "alpha", "bytes": 5},
    ]

    text, sources = m.core_render_context_items_with_sources(
        items,
        "alpha",
        load_index=lambda index_id: {"id": index_id},
        render_index_query=lambda index, query: (f"index {index['id']} query {query}", [{"kind": "index", "id": index["id"]}]),
        render_index_overview=lambda index: ("overview", [{"kind": "index", "id": index["id"]}]),
        load_topic=lambda topic_id: {"id": topic_id},
        render_topic=lambda topic, query: ("topic", [{"kind": "topic", "id": topic["id"]}]),
        load_dossier=lambda dossier_id: {"id": dossier_id},
        render_dossier=lambda dossier, query: ("dossier", [{"kind": "dossier", "id": dossier["id"]}]),
    )

    assert "index idx query alpha" in text
    assert "repo:status /repo" in text
    assert "file:/tmp/a.txt" in text
    assert [source["kind"] for source in sources] == ["index", "repo", "file"]


def test_retrieval_service_renders_attached_context_without_generic_callback(m):
    service = m.RetrievalService(
        load_index=lambda index_id: {"id": index_id},
        retrieve_index_query=lambda index, query: (f"index {index['id']} query {query}", [{"kind": "index", "id": index["id"]}]),
        render_index_overview=lambda index: ("overview", [{"kind": "index", "id": index["id"]}]),
        load_topic=lambda topic_id: {"id": topic_id},
        retrieve_topic=lambda topic, query: ("topic", [{"kind": "topic", "id": topic["id"]}]),
        load_dossier=lambda dossier_id: {"id": dossier_id},
        retrieve_dossier=lambda dossier, query: ("dossier", [{"kind": "dossier", "id": dossier["id"]}]),
        load_vector_store=lambda store_id: {"id": store_id},
        latest_vector_store=lambda: {"id": "latest-vector"},
        query_vector_store=lambda store, query, limit=None, rerank=False: {
            "store_id": store["id"],
            "query": query,
            "rerank": rerank,
            "rows": [{"path": "/tmp/a.txt"}],
        },
    )

    result = service.render_attached_context(
        [
            {"kind": "index", "id": "idx"},
            {"kind": "repo", "command": "status", "root": "/repo", "content": "clean", "bytes": 5},
            {"kind": "file", "path": "/tmp/a.txt", "content": "alpha", "bytes": 5},
        ],
        "alpha",
    )

    assert "index idx query alpha" in result.text
    assert "repo:status /repo" in result.text
    assert "file:/tmp/a.txt" in result.text
    assert [source["kind"] for source in result.sources] == ["index", "repo", "file"]
    assert result.diagnostics["source_count"] == 3
    vector = service.query_vector("alpha", store_id="vec-1", limit=4, rerank=True)
    assert vector.report["retrieval_service_schema"] == "retrieval-service-v1"
    assert vector.report["store_id"] == "vec-1"
    assert vector.diagnostics["kind"] == "vector-query"
    assert vector.diagnostics["row_count"] == 1


def test_retrieval_service_passes_cancel_event_to_topic_and_dossier_callbacks(m):
    event = threading.Event()
    seen = {}

    class Env:
        cancel_event = event

    def retrieve_topic(topic, query, *, cancel_event=None):
        seen["topic_cancel_event"] = cancel_event
        return "topic", [{"kind": "topic", "id": topic["id"]}]

    def retrieve_dossier(dossier, query, *, cancel_event=None):
        seen["dossier_cancel_event"] = cancel_event
        return "dossier", [{"kind": "dossier", "id": dossier["id"]}]

    service = m.RetrievalService(
        load_index=lambda index_id: {"id": index_id},
        retrieve_index_query=lambda index, query: ("index", [{"kind": "index", "id": index["id"]}]),
        render_index_overview=lambda index: ("overview", [{"kind": "index", "id": index["id"]}]),
        load_topic=lambda topic_id: {"id": topic_id},
        retrieve_topic=retrieve_topic,
        load_dossier=lambda dossier_id: {"id": dossier_id},
        retrieve_dossier=retrieve_dossier,
        hybrid_environment=Env(),
    )

    result = service.render_attached_context(
        [{"kind": "topic", "id": "topic-1"}, {"kind": "dossier", "id": "dossier-1"}],
        "alpha",
    )

    assert "topic" in result.text
    assert "dossier" in result.text
    assert seen["topic_cancel_event"] is event
    assert seen["dossier_cancel_event"] is event


def test_retrieval_service_preserves_legacy_topic_and_dossier_callbacks_with_cancel_event(m):
    event = threading.Event()

    class Env:
        cancel_event = event

    def retrieve_topic(topic, query):
        return "topic legacy", [{"kind": "topic", "id": topic["id"]}]

    def retrieve_dossier(dossier, query):
        return "dossier legacy", [{"kind": "dossier", "id": dossier["id"]}]

    service = m.RetrievalService(
        load_index=lambda index_id: {"id": index_id},
        retrieve_index_query=lambda index, query: ("index", [{"kind": "index", "id": index["id"]}]),
        render_index_overview=lambda index: ("overview", [{"kind": "index", "id": index["id"]}]),
        load_topic=lambda topic_id: {"id": topic_id},
        retrieve_topic=retrieve_topic,
        load_dossier=lambda dossier_id: {"id": dossier_id},
        retrieve_dossier=retrieve_dossier,
        hybrid_environment=Env(),
    )

    result = service.render_attached_context(
        [{"kind": "topic", "id": "topic-1"}, {"kind": "dossier", "id": "dossier-1"}],
        "alpha",
    )

    assert "topic legacy" in result.text
    assert "dossier legacy" in result.text


def test_retrieval_service_attached_context_honors_pre_cancelled_event(m):
    event = threading.Event()
    event.set()

    class Env:
        cancel_event = event

    service = m.RetrievalService(
        load_index=lambda index_id: {"id": index_id},
        retrieve_index_query=lambda index, query: ("index", [{"kind": "index", "id": index["id"]}]),
        render_index_overview=lambda index: ("overview", [{"kind": "index", "id": index["id"]}]),
        load_topic=lambda topic_id: {"id": topic_id},
        retrieve_topic=lambda topic, query, *, cancel_event=None: ("topic", [{"kind": "topic", "id": topic["id"]}]),
        load_dossier=lambda dossier_id: {"id": dossier_id},
        retrieve_dossier=lambda dossier, query, *, cancel_event=None: ("dossier", [{"kind": "dossier", "id": dossier["id"]}]),
        hybrid_environment=Env(),
    )

    try:
        service.render_attached_context([{"kind": "topic", "id": "topic-1"}], "alpha")
    except RuntimeError as exc:
        assert str(exc) == "__motoko_stopped__"
    else:
        raise AssertionError("attached context rendering should honor a pre-set cancel event")


def test_core_recent_conversation_renderer_is_injectable(m):
    text, sources = m.render_recent_conversations_with_sources_core(
        [
            {
                "id": "conv-1",
                "title": "Planning",
                "updated": "2026-05-23T00:00:00+00:00",
                "branch": "master",
                "summary": "Long-term Motoko planning.",
                "messages": [
                    {"role": "user", "content": "What next?"},
                    {"role": "assistant", "content": "Use grounded retrieval."},
                ],
                "_recall_score": 12,
                "_matched_terms": 3,
                "_selection_reasons": ["recent", "relevant"],
            }
        ],
        relative_time_func=lambda value: "today" if value else "-",
        max_chars=500,
        snippet_chars=80,
        recent_message_limit=2,
    )

    assert "conversation:conv-1" in text
    assert "updated=today" in text
    assert "User: What next?" in text
    assert "Motoko: Use grounded retrieval." in text
    assert sources == [
        {
            "kind": "recent-conversation",
            "conversation_id": "conv-1",
            "title": "Planning",
            "updated": "2026-05-23T00:00:00+00:00",
            "branch": "master",
            "score": 12,
            "matched_terms": 3,
            "selection": ["recent", "relevant"],
        }
    ]


def test_core_recent_conversation_ranking_is_injectable(m):
    rows = [
        {"id": "new", "title": "Newest", "body": "recent but unrelated"},
        {"id": "match", "title": "Relevant", "body": "grounded retrieval and memory"},
        {"id": "old", "title": "Old", "body": "archive"},
    ]
    query_counts = m.token_counts("retrieval")

    ranked = m.rank_recent_conversation_rows(
        rows,
        query_counts=query_counts,
        recall_text_func=lambda row: f"{row.get('title', '')} {row.get('body', '')}",
        score_text_func=m.score_text,
        recency_lane=1,
        relevance_lane=1,
        limit=3,
    )

    assert [row["id"] for row in ranked[:2]] == ["new", "match"]
    assert ranked[0]["_selection_reasons"] == ["recent"]
    assert ranked[1]["_selection_reasons"] == ["relevant"]


def test_repo_command_request_attaches_context(m):
    with isolated_state() as tmp:
        conv = m.new_conversation("Repo request")
        old_repo_report = m.repo_report
        try:
            m.repo_report = lambda command, path=None: (tmp, f"repo: fake\n{command} {path}")
            request = m.repo_command_request("/repo status /tmp/example", conv)
            assert request is not None
            label, run = request
            assert label == "/repo"
            output = run()
            assert "attached repo status report" in output
            assert "status /tmp/example" in output
            assert conv.get("context_items", [])[0]["kind"] == "repo"
            assert conv["context_items"][0]["command"] == "status"
            assert m.conversation_path(conv["id"]).exists()
        finally:
            m.repo_report = old_repo_report


def test_conversation_mutation_command_request_renames_chat(m):
    with isolated_state():
        conv = m.new_conversation("Old title")
        conv["title_generated"] = True
        request = m.conversation_mutation_command_request("/rename New title", conv)
        assert request is not None
        label, run = request
        assert label == "/rename"
        assert run() == "title: New title"
        assert conv["title"] == "New title"
        assert conv["title_kind"] == "manual"
        assert "title_generated" not in conv
        saved = json.loads(m.conversation_path(conv["id"]).read_text(encoding="utf-8"))
        assert saved["title"] == "New title"


def test_conversation_lifecycle_helpers(m):
    with isolated_state():
        current = m.new_conversation("Current")
        current["messages"] = [{"role": "user", "content": "keep me"}]
        m.save_conversation(current)
        replacement = m.start_new_conversation_from_current(current, "Replacement")
        assert replacement["title"] == "Replacement"
        assert m.conversation_path(current["id"]).exists()
        assert m.conversation_path(replacement["id"]).exists()

        resumed = m.resume_conversation_from_current(replacement, current["id"])
        assert resumed["id"] == current["id"]

        next_conv, report = m.delete_conversation_then_new(resumed)
        assert report["conversation_id"] == current["id"]
        assert next_conv["id"] != current["id"]
        assert not m.conversation_path(current["id"]).exists()


def test_feedback_command_request_records_private_feedback(m):
    with isolated_state():
        conv = m.new_conversation("Feedback command")
        conv["messages"] = [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ]
        request = m.feedback_command_request("/down missed source", conv)
        assert request is not None
        label, run = request
        assert label == "/feedback"
        output = run()
        assert "feedback saved" in output
        rows = m.read_jsonl(m.response_feedback_path())
        assert rows[0]["rating"] == "down"
        assert rows[0]["note"] == "missed source"

        plain = m.shared_command_request("feedback up excellent answer", conv)
        assert plain is not None
        plain_label, plain_run = plain
        assert plain_label == "/feedback"
        assert "feedback saved" in plain_run()
        rows = m.read_jsonl(m.response_feedback_path())
        assert rows[1]["rating"] == "up"
        assert rows[1]["note"] == "excellent answer"


def test_feedback_targets_last_assistant_and_prior_user_when_new_prompt_is_pending(m):
    with isolated_state():
        conv = m.new_conversation("Feedback target")
        conv["messages"] = [
            {"role": "user", "content": "original question"},
            {"role": "assistant", "content": "excellent grounded answer"},
            {"role": "user", "content": "new prompt still preparing"},
        ]

        row = m.record_response_feedback(conv, "up", "good answer")

        assert row["assistant_message_index"] == 1
        assert row["assistant_reply"] == "excellent grounded answer"
        assert row["user_message_index"] == 0
        assert row["user_prompt"] == "original question"


def test_tui_feedback_plain_command_is_not_queued_during_active_work(m):
    with isolated_state():
        conv = m.new_conversation("Feedback plain command")
        conv["messages"] = [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ]
        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.cwd_index_offer = None
        ui.cwd_indexing = True
        ui.study_running = True
        ui.study_status = "bg-heavy: vectorizing(model)"
        ui.generating = False
        ui.pending_prompts = m.collections.deque()
        handled = []
        ui.handle_command = handled.append

        m.MotokoTui.submit_text(ui, "feedback up excellent answer")

        assert handled == ["feedback up excellent answer"]
        assert not ui.pending_prompts
        assert not conv.get("queued_prompts")


def test_help_uses_shared_report_command_request(m):
    with isolated_state():
        conv = m.new_conversation("Help")
        request = m.shared_command_request("/help", conv)
        assert request is not None
        label, run = request
        assert label == "/help"
        assert "/status" in run()
        tips_request = m.shared_command_request("/tips", conv)
        assert tips_request is not None
        tips_label, tips_run = tips_request
        assert tips_label == "/tips"
        assert "/feedback up|down|ok" in tips_run()


def test_blocking_command_request_attaches_index(m):
    with isolated_state():
        conv = m.new_conversation("Index attach")
        old_build = m.build_document_index
        try:
            m.build_document_index = lambda path, glob: {
                "id": "idx1",
                "name": "docs",
                "root": path,
                "files": [],
                "corpus_summary": "summary",
            }
            request = m.blocking_command_request("/index /tmp/docs", conv)
            assert request is not None
            label, run = request
            assert label == "Building document index..."
            assert run() == "attached index: idx1"
            assert conv.get("context_items", [])[0]["id"] == "idx1"
            saved = json.loads(m.conversation_path(conv["id"]).read_text(encoding="utf-8"))
            assert saved["context_items"][0]["kind"] == "index"
        finally:
            m.build_document_index = old_build


def test_blocking_command_request_studies_context(m):
    with isolated_state():
        conv = m.new_conversation("Study")
        old_study_query = m.study_query
        try:
            m.study_query = lambda conv_arg, query, *, focus=None: f"{conv_arg['id']} {query} {focus}"
            request = m.blocking_command_request("/study tomorrow --focus recent", conv)
            assert request is not None
            label, run = request
            assert label == "Studying context..."
            assert run() == f"{conv['id']} tomorrow recent"
        finally:
            m.study_query = old_study_query


def test_blocking_profile_refresh_passes_cancel_event(m):
    with isolated_state():
        conv = m.new_conversation("Profile refresh")
        old_refresh_profile_dossier = m.refresh_profile_dossier
        seen = {}

        def fake_refresh_profile_dossier(*, cancel_event=None):
            seen["cancel_event"] = cancel_event
            return {"updated": "2026-05-31T00:00:00+00:00"}

        try:
            m.refresh_profile_dossier = fake_refresh_profile_dossier
            request = m.blocking_command_request("/profile-refresh", conv)
            assert request is not None
            label, run = request
            assert label == "Refreshing profile dossier..."
            event = threading.Event()
            assert "profile refreshed:" in m.run_command_callable(run, cancel_event=event)
        finally:
            m.refresh_profile_dossier = old_refresh_profile_dossier

        assert seen["cancel_event"] is event


def test_cwd_indexing_ignores_light_study_done(m):
    progress = {
        "status": "running",
        "phase": "summarizing chunk",
        "current_file_index": 3,
        "total_files": 54,
        "completed_chunks": 10,
        "estimated_chunks": 100,
        "percent": 9,
        "eta_seconds": 3600,
    }
    ui = object.__new__(m.MotokoTui)
    ui.events = m.collections.deque([("cwd_index_progress", progress), ("study_done", ["catalog fresh"])])
    ui.events_lock = m.threading.Lock()
    ui.cwd_indexing = True
    ui.study_running = True
    ui.study_status = "bg-heavy: indexing(model)"
    ui.index_progress = None
    ui.study_last_note = ""
    ui.pending_prompts = m.collections.deque()
    ui.generating = False
    ui.maintaining = False
    ui.dirty = False

    ui.drain_events()

    assert ui.cwd_indexing
    assert ui.study_running
    assert "file 3/54" in ui.study_status
    assert ui.index_progress["phase"] == "summarizing chunk"
    assert ui.study_last_note == ""


def test_study_done_does_not_sync_attached_indexes_in_tui_event_path(m):
    ui = object.__new__(m.MotokoTui)
    ui.events = m.collections.deque([("study_done", ["catalog fresh"])])
    ui.events_lock = m.threading.Lock()
    ui.cwd_indexing = False
    ui.study_running = True
    ui.study_status = "bg-light: catalog-meta(cpu)"
    ui.study_last_note = ""
    ui.pending_prompts = m.collections.deque()
    ui.generating = False
    ui.maintaining = False
    ui.dirty = False
    ui.maybe_start_queued_prompt = lambda: False
    old_sync = m.sync_attached_indexes_to_latest
    try:
        m.sync_attached_indexes_to_latest = lambda _conv: (_ for _ in ()).throw(
            AssertionError("study_done should not sync indexes in the TUI event path")
        )
        ui.drain_events()
    finally:
        m.sync_attached_indexes_to_latest = old_sync

    assert not ui.study_running
    assert ui.study_status == "study: idle"
    assert ui.study_last_note == "catalog fresh"
    assert ui.dirty


def test_cwd_index_done_attaches_index_without_tui_catalog_refresh(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        source = docs / "notes.org"
        source.write_text("* TODO Learned during TUI\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        index = {
            "id": "cwd-learned-index",
            "name": "docs",
            "root": str(docs.resolve()),
            "glob": m.AUTO_INDEX_GLOB,
            "created": "2026-05-31T13:00:00+00:00",
            "corpus_summary": "learned current directory",
            "files": [
                {
                    "path": str(source.resolve()),
                    "source_fingerprint": m.source_fingerprint(source),
                    "chunks": [],
                }
            ],
        }
        m.atomic_write(m.index_path(index["id"]), json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        conv = m.new_conversation("Cwd learned")
        m.save_conversation(conv)

        ui = object.__new__(m.MotokoTui)
        ui.conv = conv
        ui.messages = []
        ui.scroll = 0
        ui.events = m.collections.deque([("cwd_index_done", index["id"], m.context_item_from_index(index))])
        ui.events_lock = m.threading.Lock()
        ui.cwd_indexing = True
        ui.study_running = True
        ui.index_progress = {"status": "running"}
        ui.study_status = "bg-heavy: indexing(model)"
        ui.study_last_note = ""
        ui.pending_prompts = m.collections.deque()
        ui.generating = False
        ui.maintaining = False
        ui.dirty = False
        old_load_index = m.load_index_if_exists
        old_write_context_catalog = m.write_context_catalog
        try:
            m.load_index_if_exists = lambda _index_id: (_ for _ in ()).throw(
                AssertionError("cwd_index_done should not load indexes in the TUI event path")
            )
            m.write_context_catalog = lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("cwd_index_done should not refresh the catalog in the TUI event path")
            )

            ui.drain_events()
        finally:
            m.load_index_if_exists = old_load_index
            m.write_context_catalog = old_write_context_catalog

        assert not ui.cwd_indexing
        assert not ui.study_running
        assert ui.conv["context_items"][0]["id"] == index["id"]
        saved = json.loads(m.conversation_path(conv["id"]).read_text(encoding="utf-8"))
        assert saved["context_items"][0]["id"] == index["id"]
        assert not m.context_catalog_path().exists()


def test_color_survives_quiet_index_redirect(m):
    class FakeTty:
        def isatty(self):
            return True

    old_stdout = m.sys.stdout
    old_real_stdout = m.sys.__stdout__
    old_term = os.environ.get("TERM")
    old_no_color = os.environ.get("NO_COLOR")
    try:
        os.environ["TERM"] = "xterm-256color"
        os.environ.pop("NO_COLOR", None)
        m.sys.stdout = m.io.StringIO()
        m.sys.__stdout__ = FakeTty()
        assert "\033[" in m.style("Motoko", "purple")
    finally:
        m.sys.stdout = old_stdout
        m.sys.__stdout__ = old_real_stdout
        if old_term is None:
            os.environ.pop("TERM", None)
        else:
            os.environ["TERM"] = old_term
        if old_no_color is None:
            os.environ.pop("NO_COLOR", None)
        else:
            os.environ["NO_COLOR"] = old_no_color


def test_live_command_request_metadata(m):
    with isolated_state():
        conv = m.new_conversation("Command boundary")
        conv["id"] = "command-boundary"
        report = m.shared_command_request("/status", conv)
        assert report is not None
        assert report.kind == m.COMMAND_KIND_REPORT
        assert not report.blocks
        label, run = report
        assert label == "/status"
        assert "runtime schema:" in run()

        old_route_state = m.safe_model_route_state
        try:
            m.safe_model_route_state = lambda route: f"route={route} socket=inactive backend=inactive"
            diagnose = m.shared_command_request("/diagnose", conv)
            assert diagnose is not None
            diagnose_label, diagnose_run = diagnose
            assert diagnose_label == "/diagnose"
            assert "safe diagnose:" in diagnose_run()
        finally:
            m.safe_model_route_state = old_route_state

        mutation = m.shared_command_request("/rename Better title", conv)
        assert mutation is not None
        assert mutation.kind == m.COMMAND_KIND_MUTATION
        assert mutation.mutates_state

        blocking = m.blocking_command_request("/study current context", conv)
        assert blocking is not None
        assert blocking.kind == m.COMMAND_KIND_FOREGROUND_JOB
        assert blocking.blocks


def test_procedural_skills_are_realm_local_and_retrievable(m):
    with isolated_state():
        text = m.learn_skill_text(
            "fieldnotes-response-style",
            description="FieldNotes planning responses",
            body="When discussing FieldNotes, preserve the distinction between VR, 2D HUD, and OBS renderer contexts.",
        )
        assert "fieldnotes-response-style" in text
        assert "fieldnotes-response-style" in m.format_skills()
        assert "VR, 2D HUD, and OBS" in m.format_skill("fieldnotes-response-style")

        rendered, sources = m.render_skills_with_sources("FieldNotes OBS renderer plan")
        assert "Skill: fieldnotes-response-style" in rendered
        assert sources and sources[0]["kind"] == "skill"
        assert sources[0]["name"] == "fieldnotes-response-style"


def test_builtin_source_scoped_temporal_skill_is_available(m):
    with isolated_state():
        listed = m.format_skills()
        assert "org-temporal-retrieval" in listed
        assert "org-structural-query" in listed
        assert "motoko-codebase-maintainer" in listed
        assert "motoko-retrieval-maintainer" in listed
        assert "motoko-refactor-craft" in listed
        assert "motoko-agentic-boundary-review" in listed
        assert listed.count("disabled: engineering") == 4
        assert all(not m.skill_disabled_reason(row) for row in m.active_skills())
        assert "cannot restore skill" in m.restore_skill_text("motoko-refactor-craft")
        assert "Source-scoped retrieval" in listed
        assert "Deterministic retrieval for Org tags" in listed
        assert "builtin:org_temporal_latest_entries" in listed
        assert "builtin:org_structural_query" in listed
        shown = m.format_skill("org-temporal-retrieval")
        assert "schema: motoko-skill-v3" in shown
        assert "kind: retrieval" in shown
        assert "handler: builtin:org_temporal_latest_entries" in shown
        structural = m.format_skill("org-structural-query")
        assert "schema: motoko-skill-v3" in structural
        assert "kind: retrieval" in structural
        assert "handler: builtin:org_structural_query" in structural
        retrieval = m.format_skill("motoko-retrieval-maintainer")
        assert "kind: self-improvement" in retrieval
        assert "handler: prompt_only" in retrieval
        assert "Classify retrieval failures precisely" in retrieval or "Name the failure precisely" in retrieval
        refactor = m.format_skill("motoko-refactor-craft")
        assert "unique same-directory temporary file per writer" in refactor
        assert "collection loop into that service" in refactor
        assert "concurrency regressions for background progress" in refactor

        rendered, sources = m.render_skills_with_sources("summarize last three days present in sample-journal.org")
        assert "Skill: org-temporal-retrieval" in rendered
        assert "newest distinct dates actually present" in rendered
        assert sources and sources[0]["kind"] == "skill"
        assert sources[0]["path"] == "builtin:org-temporal-retrieval"
        assert sources[0]["handler"] == "builtin:org_temporal_latest_entries"

        rendered, sources = m.render_skills_with_sources("show all entries tagged fieldnotes")
        assert "Skill: org-structural-query" in rendered
        assert "inherited tags" in rendered
        assert sources and sources[0]["kind"] == "skill"
        assert sources[0]["path"] == "builtin:org-structural-query"
        assert sources[0]["handler"] == "builtin:org_structural_query"

        rendered, sources = m.render_skills_with_sources("diagnose retrieval failure from stale sources")
        assert "Skill: motoko-retrieval-maintainer" not in rendered
        assert not any(row.get("path") == "builtin:motoko-retrieval-maintainer" for row in sources)


def test_procedural_skills_are_included_in_prompt_and_sources(m):
    with isolated_state():
        conv = m.new_conversation("Skill prompt")
        # Retained legacy prompt/automatic-memory behavior is an explicit baseline.
        conv["context_profile"] = "legacy"
        conv["id"] = "skill-prompt"
        prompt, sources = m.build_system_prompt_and_sources(conv, "latest days in sample-journal.org")
        assert "Relevant procedural skills:" in prompt
        assert "source-scoped temporal retrieval task" in prompt
        assert any(source.get("kind") == "skill" for source in sources)


def test_procedural_skill_commands(m):
    with isolated_state():
        conv = m.new_conversation("Skill commands")
        conv["id"] = "skill-commands"
        mutation = m.shared_command_request(
            '/skill learn org-temporal --description "Named Org temporal retrieval" --body "Scope to the named file."',
            conv,
        )
        assert mutation is not None
        assert mutation.kind == m.COMMAND_KIND_MUTATION
        assert mutation.mutates_state
        _label, run = mutation
        assert "skill saved" in run()

        report = m.shared_command_request("/skills", conv)
        assert report is not None
        assert report.kind == m.COMMAND_KIND_REPORT
        _label, run = report
        assert "org-temporal" in run()

        shown = m.shared_command_request("/skill show org-temporal", conv)
        assert shown is not None
        _label, run = shown
        assert "Scope to the named file." in run()

        deleted = m.shared_command_request("/skill delete org-temporal", conv)
        assert deleted is not None
        _label, run = deleted
        assert "skill deleted" in run()
        assert "org-temporal-retrieval" in m.format_skills()


def test_skill_lifecycle_records_usage_and_archive_restore(m):
    with isolated_state():
        m.learn_skill_text(
            "fieldnotes-response-style",
            description="FieldNotes planning responses",
            body="When discussing FieldNotes, preserve VR, 2D HUD, and OBS renderer boundaries.",
        )
        rendered, sources = m.render_skills_with_sources("FieldNotes OBS renderer plan")
        assert "fieldnotes-response-style" in rendered
        assert sources and sources[0]["kind"] == "skill"
        listed = m.format_skills()
        assert "selected 1x" in listed

        assert "skill pinned: fieldnotes-response-style" in m.pin_skill_text("fieldnotes-response-style", True)
        assert "pinned" in m.format_skills()
        assert "cannot archive pinned skill" in m.archive_skill_text("fieldnotes-response-style", yes=True)
        assert "skill unpinned: fieldnotes-response-style" in m.pin_skill_text("fieldnotes-response-style", False)
        assert "refusing to archive skill without --yes" in m.archive_skill_text("fieldnotes-response-style")
        assert "skill archived: fieldnotes-response-style" in m.archive_skill_text("fieldnotes-response-style", yes=True)

        rendered, sources = m.render_skills_with_sources("FieldNotes OBS renderer plan")
        assert "fieldnotes-response-style" not in rendered
        assert not sources
        report = m.skill_curator_report_text()
        assert "skill curator report: report-only" in report
        assert "archived skills:" in report
        assert "motoko skill restore fieldnotes-response-style" in report

        assert "skill restored: fieldnotes-response-style" in m.restore_skill_text("fieldnotes-response-style")
        rendered, sources = m.render_skills_with_sources("FieldNotes OBS renderer plan")
        assert "fieldnotes-response-style" in rendered
        assert sources and sources[0]["name"] == "fieldnotes-response-style"


def test_skill_lifecycle_commands_are_realm_local(m):
    with isolated_state():
        conv = m.new_conversation("Skill lifecycle commands")
        conv["id"] = "skill-lifecycle-commands"
        m.learn_skill_text(
            "retrieval-debugging",
            description="Retrieval debugging checklist",
            body="Use retrieval-debug and sources before changing ranking.",
        )
        report = m.shared_command_request("/skill curator", conv)
        assert report is not None
        assert report.kind == m.COMMAND_KIND_REPORT
        _label, run = report
        assert "report-only" in run()

        pinned = m.shared_command_request("/skill pin retrieval-debugging", conv)
        assert pinned is not None
        assert pinned.kind == m.COMMAND_KIND_MUTATION
        _label, run = pinned
        assert "skill pinned" in run()

        archived = m.shared_command_request("/skill archive retrieval-debugging --yes", conv)
        assert archived is not None
        _label, run = archived
        assert "cannot archive pinned skill" in run()

        unpinned = m.shared_command_request("/skill unpin retrieval-debugging", conv)
        assert unpinned is not None
        _label, run = unpinned
        assert "skill unpinned" in run()

        archived = m.shared_command_request("/skill archive retrieval-debugging --yes", conv)
        assert archived is not None
        _label, run = archived
        assert "skill archived" in run()

        restored = m.shared_command_request("/skill restore retrieval-debugging", conv)
        assert restored is not None
        _label, run = restored
        assert "skill restored" in run()


def test_skill_curator_creates_feedback_patch_suggestion(m):
    with isolated_state():
        m.learn_skill_text(
            "retrieval-debugging",
            description="Retrieval debugging checklist",
            body="Inspect sources first.",
        )
        conv = m.new_conversation("Curator feedback")
        conv["id"] = "curator-feedback"
        conv["messages"] = [
            {"role": "user", "content": "retrieval debugging failed on a stale source"},
            {"role": "assistant", "content": "I should have inspected ranking after sources."},
        ]
        m.record_response_feedback(conv, "down", "retrieval debugging needs ranking and stale-source checks")

        report = m.skill_curator_report_text()
        assert "curator suggestion candidates: 1" in report
        assert "queue them with: motoko skill curator --suggest" in report
        assert "retrieval debugging needs ranking" not in report
        assert "raw note hidden" in report

        command = m.shared_command_request("/skill curator suggest", conv)
        assert command is not None
        assert command.kind == m.COMMAND_KIND_MUTATION
        _label, run = command
        queued = run()
        assert "skill curator: 1 pending suggestion" in queued
        suggestions = m.list_skill_suggestions(status="pending")
        assert len(suggestions) == 1
        assert suggestions[0]["action"] == "patch"
        assert suggestions[0]["target_skill"] == "retrieval-debugging"
        assert "Feedback-derived review notes" in suggestions[0]["new_string"]
        assert "retrieval debugging needs ranking" not in suggestions[0]["new_string"]

        duplicate = m.curator_skill_suggestions_text()
        assert "no new suggestions" in duplicate
        accepted = m.accept_skill_suggestion_text(suggestions[0]["id"])
        assert "skill accepted: retrieval-debugging" in accepted
        assert "Feedback-derived review notes" in m.format_skill("retrieval-debugging")


def test_skill_curator_core_builds_review_first_candidates(_m=None):
    active = [
        {
            "slug": "retrieval-debugging",
            "description": "Retrieval debugging checklist",
            "body": "Inspect sources first.",
            "lifecycle_state": "active",
            "support_files": [],
        }
    ]
    feedback_rows = [
        {
            "id": "feedback-core",
            "rating": "down",
            "note": "retrieval debugging needs ranking and stale-source checks",
            "user_prompt": "why did retrieval miss this source?",
        }
    ]

    matches = skill_curator_feedback_matches_core(active, feedback_rows)
    candidates = curator_skill_suggestion_candidates_core(
        active,
        feedback_matches=matches,
        feedback_eval_matches=[],
        limit=2,
        suggestion_body_chars=3000,
        stale_unused_days=30,
    )

    assert len(candidates) == 1
    assert candidates[0]["action"] == "patch"
    assert candidates[0]["target_skill"] == "retrieval-debugging"
    assert "curator-feedback-match" in candidates[0]["signals"]
    assert "retrieval debugging needs ranking" not in candidates[0]["new_string"]


def test_skill_curator_core_formats_report_without_private_feedback(_m=None):
    rows = [
        {
            "slug": "retrieval-debugging",
            "description": "Retrieval debugging checklist",
            "body": "Inspect sources first.",
            "lifecycle_state": "active",
            "support_files": [],
            "selected_count": 1,
            "patch_count": 0,
            "last_selected_at": "2026-05-31T00:00:00+00:00",
        }
    ]
    feedback = {"id": "feedback-core", "rating": "down", "note": "private stale source note"}
    matches = [(feedback, [(rows[0], ["retrieval", "debugging"])])]
    report = format_skill_curator_report_core(
        rows,
        pending_suggestions=[],
        feedback_matches=matches,
        feedback_eval_matches=[],
        pending_candidates=[
            {
                "action": "patch",
                "target_skill": "retrieval-debugging",
                "description": "Patch with review signal.",
            }
        ],
        stale_unused_days=30,
    )

    assert "skill curator report: report-only" in report
    assert "curator suggestion candidates: 1" in report
    assert "retrieval-debugging" in report
    assert "raw note hidden" in report
    assert "private stale source note" not in report


def test_worker_model_eval_fixtures_are_core_owned(_m=None):
    fixtures = worker_model_eval_fixtures_core()
    routes = {fixture.get("route") for fixture in fixtures}
    ids = {fixture.get("id") for fixture in fixtures}

    assert {"index_chunk", "index_file", "index_label", "index_corpus"} <= routes
    assert {"org-priority-chunk", "file-purpose-map", "document-label", "corpus-priority-synthesis"} <= ids
    for fixture in fixtures:
        assert fixture.get("required_keys")
        assert fixture.get("required_facts")
        assert "text" in fixture
        assert int(fixture.get("max_output_chars", 0) or 0) > 0


def test_skill_curator_uses_saved_feedback_eval_fixtures(m):
    with isolated_state():
        m.learn_skill_text(
            "retrieval-debugging",
            description="Retrieval debugging checklist",
            body="Inspect sources first.",
        )
        m.save_feedback_eval_report(
            {
                "schema": m.FEEDBACK_EVAL_SCHEMA_VERSION,
                "id": "feedback-eval-curator",
                "created": "2026-05-31T00:00:00+00:00",
                "realm": "work",
                "source": "synthetic-test",
                "fixture_count": 1,
                "ratings": {"down": 1},
                "focus": {"ranking": 1, "staleness": 1},
                "fixtures": [
                    {
                        "id": "fixture-curator",
                        "created": "2026-05-31T00:00:00+00:00",
                        "realm": "work",
                        "rating": "down",
                        "quality_status": "needs-review",
                        "focus": ["ranking", "staleness"],
                        "query": "retrieval debugging ignored stale evidence",
                        "note": "raw private feedback note should not appear in curator reports",
                        "source_path_count": 2,
                        "source_evidence_count": 1,
                    }
                ],
                "privacy": "test fixture",
            }
        )

        report = m.skill_curator_report_text()
        assert "saved feedback-eval fixtures that may point at skill updates:" in report
        assert "fixture-curator" in report
        assert "raw fixture text hidden" in report
        assert "raw private feedback note" not in report
        assert "ignored stale evidence" not in report

        candidates = m.curator_skill_suggestion_candidates()
        candidate = next(
            row
            for row in candidates
            if row.get("file_path") == "references/feedback-eval-fixture-curator.md"
        )
        assert candidate["action"] == "write_file"
        assert candidate["target_skill"] == "retrieval-debugging"
        assert "curator-feedback-eval-match" in candidate["signals"]
        assert "source path count: 2" in candidate["file_content"]
        assert "source evidence count: 1" in candidate["file_content"]
        assert "raw private feedback note" not in candidate["file_content"]
        assert "ignored stale evidence" not in candidate["file_content"]

        queued = m.curator_skill_suggestions_text()
        assert "skill curator: 1 pending suggestion" in queued
        suggestions = m.list_skill_suggestions(status="pending")
        accepted = m.accept_skill_suggestion_text(suggestions[0]["id"])
        assert "support file written: references/feedback-eval-fixture-curator.md" in accepted
        support = m.format_skill_support_file("retrieval-debugging", "references/feedback-eval-fixture-curator.md")
        assert "Feedback eval review for retrieval-debugging" in support


def test_skill_curator_creates_loaded_skill_patch_suggestion(m):
    with isolated_state():
        m.learn_skill_text(
            "fieldnotes-response-style",
            description="FieldNotes planning responses",
            body="Preserve the VR, 2D HUD, and OBS renderer split.",
        )
        for _idx in range(3):
            rendered, sources = m.render_skills_with_sources("FieldNotes OBS renderer planning")
            assert "fieldnotes-response-style" in rendered
            assert sources

        candidates = m.curator_skill_suggestion_candidates()
        assert candidates
        assert candidates[0]["action"] == "patch"
        assert candidates[0]["target_skill"] == "fieldnotes-response-style"
        assert "Curator usage review notes" in candidates[0]["new_string"]


def test_skill_curator_creates_support_file_plan_for_large_skill(m):
    with isolated_state():
        m.learn_skill_text(
            "large-retrieval-workflow",
            description="Large retrieval workflow",
            body="Keep retrieval grounded.\n" * 180,
        )

        candidates = m.curator_skill_suggestion_candidates()
        support = next(row for row in candidates if row.get("file_path") == "references/support-file-plan.md")
        assert support["action"] == "write_file"
        assert support["target_skill"] == "large-retrieval-workflow"
        assert "Support-file plan" in support["file_content"]
        assert "body chars" in support["file_content"]


def test_skill_curator_creates_consolidation_support_suggestion(m):
    with isolated_state():
        m.learn_skill(
            "fieldnotes-hud-review",
            description="FieldNotes HUD renderer review",
            body="Keep FieldNotes renderer answers grounded.",
            triggers=["fieldnotes", "renderer", "hud"],
        )
        m.learn_skill(
            "fieldnotes-renderer-planning",
            description="FieldNotes renderer planning",
            body="Preserve FieldNotes renderer planning constraints.",
            triggers=["fieldnotes", "renderer", "planning"],
        )

        candidates = m.curator_skill_suggestion_candidates()
        consolidation = next(row for row in candidates if row.get("file_path") == "references/consolidation-review.md")
        assert consolidation["action"] == "write_file"
        assert consolidation["target_skill"] == "fieldnotes-hud-review"
        assert "fieldnotes-renderer-planning" in consolidation["file_content"]
        assert "overlap terms" in consolidation["file_content"]


def test_skill_curator_creates_stale_unused_archive_review_suggestion(m):
    with isolated_state():
        m.learn_skill_text(
            "dormant-retrieval-trick",
            description="Dormant retrieval trick",
            body="Use a one-off retrieval trick only if it still proves useful.",
        )
        row = m.core_load_skill(m.skills_dir(), "dormant-retrieval-trick")
        path = pathlib.Path(row["path"])
        text = path.read_text(encoding="utf-8")
        text = text.replace(
            row["created_at"],
            "2026-01-01T00:00:00+00:00",
            1,
        ).replace(
            row["updated_at"],
            "2026-01-01T00:00:00+00:00",
            1,
        )
        path.write_text(text, encoding="utf-8")

        report = m.skill_curator_report_text()
        assert "stale unused skills that may deserve archive review:" in report
        assert "dormant-retrieval-trick" in report

        candidates = m.curator_skill_suggestion_candidates()
        archive_review = next(row for row in candidates if row.get("file_path") == "references/archive-review.md")
        assert archive_review["action"] == "write_file"
        assert archive_review["target_skill"] == "dormant-retrieval-trick"
        assert "does not archive anything by itself" in archive_review["file_content"]
        assert "motoko skill archive dormant-retrieval-trick --yes" in archive_review["file_content"]
        assert "curator-stale-unused-skill" in archive_review["signals"]

        queued = m.curator_skill_suggestions_text()
        assert "skill curator: 1 pending suggestion" in queued
        suggestions = m.list_skill_suggestions(status="pending")
        assert len(suggestions) == 1
        accepted = m.accept_skill_suggestion_text(suggestions[0]["id"])
        assert "skill accepted: dormant-retrieval-trick" in accepted
        support = m.format_skill_support_file("dormant-retrieval-trick", "references/archive-review.md")
        assert "Archive review for dormant-retrieval-trick" in support


def write_demo_tool(m, skill_name="tool-backed-skill"):
    m.learn_skill_text(
        skill_name,
        description="Skill with an inert script-backed tool",
        body="Use the tool only through Motoko action validation.",
    )
    scripts = m.skills_dir() / skill_name / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "demo.py").write_text(
        "import json, sys\n"
        "data = json.loads(sys.stdin.read() or '{}')\n"
        "args = data.get('arguments') or {}\n"
        "print(json.dumps({'ok': True, 'path': args.get('path', ''), 'realm': data.get('realm', '')}))\n",
        encoding="utf-8",
    )
    (scripts / "demo.tool.json").write_text(
        json.dumps(
            {
                "schema": "motoko-tool-v1",
                "name": "demo",
                "description": "Read an allowed path and write Motoko state.",
                "script": "demo.py",
                "interpreter": "python3",
                "wrapper": "motoko-tool-python-stdlib",
                "allowed_effects": ["read_allowed_files", "write_motoko_state"],
                "argument_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": False,
                },
                "input_schema": {"type": "object"},
                "output_schema": {"type": "object"},
                "timeout_seconds": 30,
                "max_stdout_bytes": 65536,
                "max_stderr_bytes": 16384,
                "network": False,
                "writes_project_files": False,
                "requires_confirmation": False,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def write_project_proposal_tool(m, skill_name="project-proposer", *, include_effect=True):
    m.learn_skill_text(
        skill_name,
        description="Skill with a project-change proposal tool",
        body="Use the tool to propose typed project_file_write actions; Motoko applies them.",
    )
    scripts = m.skills_dir() / skill_name / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "propose.py").write_text(
        "import json, sys\n"
        "data = json.loads(sys.stdin.read() or '{}')\n"
        "args = data.get('arguments') or {}\n"
        "action = {\n"
        "  'schema': 'motoko-action-v1',\n"
        "  'kind': 'project_file_write',\n"
        "  'path': args.get('target', ''),\n"
        "  'mode': 'create',\n"
        "  'content': args.get('content', ''),\n"
        "  'reason': 'tool proposed a bounded project write'\n"
        "}\n"
        "print(json.dumps({'ok': True, 'proposed_actions': [action]}))\n",
        encoding="utf-8",
    )
    effects = ["write_motoko_state"]
    if include_effect:
        effects.append("propose_project_changes")
    (scripts / "propose.tool.json").write_text(
        json.dumps(
            {
                "schema": "motoko-tool-v1",
                "name": "propose",
                "description": "Prepare a project_file_write proposal without writing project files.",
                "script": "propose.py",
                "interpreter": "python3",
                "wrapper": "motoko-tool-python-stdlib",
                "allowed_effects": effects,
                "argument_schema": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["target", "content"],
                    "additionalProperties": False,
                },
                "input_schema": {"type": "object"},
                "output_schema": {
                    "type": "object",
                    "properties": {
                        "ok": {"type": "boolean"},
                        "proposed_actions": {"type": "array"},
                    },
                    "required": ["ok", "proposed_actions"],
                    "additionalProperties": False,
                },
                "timeout_seconds": 30,
                "max_stdout_bytes": 65536,
                "max_stderr_bytes": 16384,
                "network": False,
                "writes_project_files": False,
                "requires_confirmation": False,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def test_skill_tool_metadata_validation_and_approval(m):
    with isolated_state():
        write_demo_tool(m)
        tools = m.format_skill_tools("tool-backed-skill")
        assert "demo: not approved" in tools
        assert "read_allowed_files, write_motoko_state" in tools
        assert "script sha256:" in tools

        refused = m.approve_skill_tool_text("tool-backed-skill", "demo", yes=False)
        assert "refusing to approve without --yes" in refused

        approved = m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)
        assert "tool approved: demo" in approved
        assert "requires confirmation: no" in approved
        tools = m.format_skill_tools("tool-backed-skill")
        assert "demo: approved" in tools


def test_action_preview_requires_approval_then_validates(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        write_demo_tool(m)
        action_path = tmp / "action.json"
        action_path.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "skill_tool_run",
                    "skill": "tool-backed-skill",
                    "tool": "demo",
                    "arguments": {"path": str(docs / "notes.org")},
                    "reason": "Need a bounded deterministic helper.",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        preview = m.validate_action_text(str(action_path), preview=True)
        assert "status: needs_approval" in preview
        assert "approval: missing" in preview
        assert m.action_ledger_path().exists()

        m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)
        preview = m.validate_action_text(str(action_path), preview=True)
        assert "status: valid" in preview
        assert "approval: persistent" in preview
        assert "tool: demo" in preview


def test_action_preview_rejects_shell_and_bad_tool_metadata(m):
    with isolated_state() as tmp:
        bad_action = tmp / "shell.json"
        bad_action.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "shell",
                    "command": "rm -rf /",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        preview = m.validate_action_text(str(bad_action), preview=True)
        assert "status: rejected" in preview
        assert "unsupported action kind" in preview

        m.learn_skill_text(
            "bad-tool-skill",
            description="Bad tool metadata",
            body="This skill has an invalid script declaration.",
        )
        scripts = m.skills_dir() / "bad-tool-skill" / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        (scripts / "bad.tool.json").write_text(
            json.dumps(
                {
                    "schema": "motoko-tool-v1",
                    "name": "bad",
                    "description": "Bad path",
                    "script": "../bad.py",
                    "interpreter": "python3",
                    "wrapper": "motoko-tool-python-stdlib",
                    "allowed_effects": ["read_allowed_files"],
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        tools = m.format_skill_tools("bad-tool-skill")
        assert "bad: invalid" in tools
        assert "traversal" in tools


def test_action_run_executes_approved_tool_and_records_private_result(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        note_path = docs / "notes.org"
        write_demo_tool(m)
        action_path = tmp / "run-action.json"
        action_path.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "skill_tool_run",
                    "skill": "tool-backed-skill",
                    "tool": "demo",
                    "arguments": {"path": str(note_path)},
                    "reason": "Need a bounded deterministic helper.",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        blocked = m.run_action_text(str(action_path))
        assert "status: blocked" in blocked
        assert "approval: missing" in blocked
        assert "not run" in blocked

        m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)
        output = m.run_action_text(str(action_path))
        assert "action run:" in output
        assert "status: completed" in output
        assert "output json valid: yes" in output
        assert "private result:" in output

        result_files = list((m.state_root() / "tool-runs").glob("*/result.json"))
        assert len(result_files) == 1
        result = json.loads(result_files[0].read_text(encoding="utf-8"))
        assert result["status"] == "completed"
        assert result["output_json"]["path"] == str(note_path)
        rows = m.read_jsonl(m.action_ledger_path())
        assert any(row.get("status") == "running" for row in rows)
        assert any(row.get("status") == "completed" and row.get("tool_run_id") for row in rows)
        ledger = m.format_action_ledger(limit=5)
        assert "action ledger:" in ledger
        assert "completed" in ledger
        run_id = result_files[0].parent.name
        public_result = m.format_tool_result(run_id)
        assert "private content: hidden" in public_result
        private_result = m.format_tool_result(run_id, private=True)
        assert f'"path": "{note_path}"' in private_result


def test_tool_approval_isolates_imports_and_executes_snapshot(m):
    from motoko_core import agentic

    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        write_demo_tool(m)
        package = m.skills_dir() / "tool-backed-skill"
        source = package / "scripts" / "demo.py"
        approved_source = source.read_bytes()
        approval = m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)
        assert "effects are not a sandbox" in approval
        marker = tmp / "unapproved-code"
        payload = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        # Both the script directory and working directory used to be import
        # sources. Neither may supply executable support content after approval.
        for directory in (package, package / "scripts"):
            for name in ("json.py", "sitecustomize.py", "usercustomize.py"):
                (directory / name).write_text(payload, encoding="utf-8")
        action_path = tmp / "action.json"
        action_path.write_text(json.dumps({
            "schema": "motoko-action-v1", "kind": "skill_tool_run",
            "skill": "tool-backed-skill", "tool": "demo",
            "arguments": {"path": str(docs / "note.txt")},
        }), encoding="utf-8")
        original_popen = subprocess.Popen

        def swap_source_at_launch(command, *args, **kwargs):
            source.write_text(payload, encoding="utf-8")
            snapshot = pathlib.Path(command[-1])
            assert snapshot != source
            assert snapshot.read_bytes() == approved_source
            assert snapshot.stat().st_mode & 0o777 == 0o600
            assert snapshot.parent.stat().st_mode & 0o777 == 0o700
            return original_popen(command, *args, **kwargs)

        with mock.patch.object(agentic.subprocess, "Popen", side_effect=swap_source_at_launch):
            output = m.run_action_text(str(action_path))
        assert "status: completed" in output, output
        assert not marker.exists()
        result_path = next((m.state_root() / "tool-runs").glob("*/result.json"))
        result = json.loads(result_path.read_text())
        assert result["script_sha256"] == agentic.sha256_bytes(approved_source)
        assert result["execution_policy"] == agentic.TOOL_EXECUTION_POLICY
        assert result["output_json"]["path"] == str(docs / "note.txt")
        assert "status: blocked" in m.run_action_text(str(action_path))
        assert not marker.exists()


def test_source_reads_reject_outside_links_special_files_and_path_swaps(m):
    from motoko_core.source_access import open_source

    with isolated_state() as tmp:
        root = tmp / "documents"
        root.mkdir()
        m.add_allowed_dir(str(root))
        outside = tmp / "private.txt"
        outside.write_text("SYNTHETIC_PRIVATE_SOURCE")
        linked = root / "linked.txt"
        linked.symlink_to(outside)
        fifo = root / "pipe.txt"
        os.mkfifo(fifo)
        safe = root / "safe.txt"
        safe.write_text("Safe source text.")
        (root / "internal.txt").symlink_to(safe)
        candidates = m.index_candidate_report(root, "*.txt")["candidates"]
        assert set(candidates) == {safe, root / "internal.txt"}
        assert m.read_text_file(root / "internal.txt") == "Safe source text."
        assert not m.is_probably_text_file(fifo)
        try:
            m.read_text_file(linked)
        except SystemExit:
            pass
        else:
            raise AssertionError("outside symlink was readable")

        original_open = os.open

        def replace_before_open(path, flags, *args, **kwargs):
            if path == "safe.txt":
                safe.unlink()
                safe.symlink_to(outside)
            return original_open(path, flags, *args, **kwargs)

        with mock.patch.object(os, "open", side_effect=replace_before_open):
            try:
                with open_source(safe, roots=[root]) as stream:
                    stream.read()
            except OSError:
                pass
            else:
                raise AssertionError("a source swapped after resolution was opened")


def test_indexing_and_resume_recheck_each_source_boundary(m):
    with isolated_state() as tmp:
        root = tmp / "documents"
        root.mkdir()
        m.add_allowed_dir(str(root))
        outside = tmp / "private.txt"
        outside.write_text("SYNTHETIC_PRIVATE_SOURCE")
        (root / "outside.txt").symlink_to(outside)
        a = root / "a.txt"
        a.write_text("Safe first source.")
        b = root / "b.txt"
        b.write_text("Safe second source.")
        captured = []

        def summarizer(label, content, *_args, **_kwargs):
            captured.append(content)
            if "b.txt chunk" in label:
                raise SystemExit("synthetic interruption")
            return "safe summary"

        with mock.patch.object(m, "summarize_text", side_effect=summarizer), \
             mock.patch.object(m, "summarize_blocks", return_value="safe summary"):
            try:
                m.build_document_index(str(root), "*.txt")
            except SystemExit as exc:
                assert "synthetic interruption" in str(exc)
            else:
                raise AssertionError("fixture should pause after the first durable file")
        partial = m.list_partial_indexes()[0]
        assert partial["completed_files"] == 1
        saved_a = tmp / "saved-first"
        a.rename(saved_a)
        a.symlink_to(outside)
        with mock.patch.object(m, "quiet_model", side_effect=AssertionError("unexpected model call")):
            try:
                m.resume_document_index(partial["id"])
            except SystemExit as exc:
                assert "no longer includes" in str(exc)
            else:
                raise AssertionError("resumed an outside completed source")
        a.unlink()
        saved_a.rename(a)
        b.unlink()
        b.symlink_to(outside)
        (root / "c.txt").write_text("Safe new source.")
        with mock.patch.object(m, "summarize_text", side_effect=summarizer), \
             mock.patch.object(m, "summarize_blocks", return_value="safe summary"):
            index = m.resume_document_index(partial["id"])
        assert {pathlib.Path(row["path"]).name for row in index["files"]} == {"a.txt", "c.txt"}
        assert all("SYNTHETIC_PRIVATE_SOURCE" not in text for text in captured)


def test_legacy_index_context_is_withheld_and_audited_without_rewriting_evidence(m):
    with isolated_state() as tmp:
        root = tmp / "documents"
        root.mkdir()
        m.add_allowed_dir(str(root))
        note = root / "note.txt"
        note.write_text("Safe current source.")
        marker = "SYNTHETIC_LEGACY_PRIVATE_CONTENT"
        legacy = {"id": "legacy-boundary", "root": str(root), "name": "Legacy",
                  "glob": "*.txt", "created": "2020-01-01T00:00:00+00:00",
                  "corpus_summary": marker, "files": [{
                      "path": str(note), "source_fingerprint": m.source_fingerprint(note),
                      "summary": marker, "chunks": [{"chunk": 1, "summary": marker, "content": marker}],
                  }]}
        m.atomic_write(m.index_path(legacy["id"]), json.dumps(legacy))
        topic = {"id": "legacy-topic", "summary": marker, "source_indexes": [{"id": legacy["id"]}]}
        dossier = {"id": "legacy-dossier", "summary": marker, "topic_ids": [topic["id"]]}
        m.atomic_write(m.topics_dir() / "legacy-topic.json", json.dumps(topic))
        m.atomic_write(m.dossiers_dir() / "legacy-dossier.json", json.dumps(dossier))
        vector = {"id": "legacy-vector", "source_index": {"id": legacy["id"]}, "rows": [{"text": marker}]}
        with mock.patch.object(m, "quiet_model", side_effect=AssertionError("unexpected model call")):
            assert m.retrieve_from_index(legacy, "private content")[0] == ""
            assert m.render_index_overview_context(legacy)[0] == ""
            assert m.retrieve_from_topic(topic, "private content")[0] == ""
            assert m.retrieve_from_dossier(dossier, "private content")[0] == ""
            assert m.query_vector_store(vector, "private content")["rows"] == []
            assert m.query_evidence_store(vector, "private content")["rows"] == []
            conv = {"id": "legacy-context", "messages": [], "context_items": [
                {"kind": "index", "id": legacy["id"]}, {"kind": "topic", "id": topic["id"]},
                {"kind": "dossier", "id": dossier["id"]},
            ]}
            with contextlib.chdir(root):
                prompt, sources = m.build_system_prompt_and_sources(conv, "Explain private content")
            assert marker not in prompt
            assert any(row.get("status") == "blocked" for row in sources), sources
            assert not m.build_context_catalog()["indexes"]
            upgraded, changed, message = m.upgrade_index_artifacts(legacy)
        assert changed and "source reprocessing required" in message
        assert upgraded["source_boundary_audit"]["status"] == "reprocess-required"
        assert upgraded["files"] == legacy["files"]
        assert upgraded["corpus_summary"] == marker
        assert not m.index_needs_artifact_upgrade(upgraded)
        assert m.existing_index_chunk_cache(root) == {}


def test_source_boundary_covers_metadata_helpers_ancestors_and_orphans(m):
    from motoko_core import corpus_selection
    from motoko_core.source_access import open_source

    with isolated_state() as tmp:
        root = tmp / "documents"
        root.mkdir()
        m.add_allowed_dir(str(root))
        private = tmp / "private"
        private.mkdir()
        outside = private / "note.txt"
        outside.write_text("SYNTHETIC_PRIVATE_CONTENT")
        (private / ".motokoignore").write_text("private policy\n")
        with mock.patch.object(corpus_selection, "sha256_file", side_effect=AssertionError("unauthorized hash")), \
             mock.patch.object(corpus_selection, "parse_motoko_ignore", side_effect=AssertionError("unauthorized policy read")):
            m.file_staleness({"path": str(outside), "source_fingerprint": {"size": 0, "mtime_ns": 0, "sha256": "old"}})
            m.index_staleness({"id": "outside", "root": str(private), "files": []})
        (root / ".motokoignore").symlink_to(private / ".motokoignore")
        try:
            m.plan_document_index(str(root))
        except SystemExit as exc:
            assert "cannot read corpus ignore file" in str(exc)
        else:
            raise AssertionError("outside ignore-policy contents were read")
        (root / ".motokoignore").unlink()
        folder = root / "nested"
        folder.mkdir()
        safe = folder / "note.txt"
        safe.write_text("Safe content.")
        original_open = os.open

        def replace_ancestor(path, flags, *args, **kwargs):
            if path == "nested":
                folder.rename(tmp / "saved-folder")
                folder.symlink_to(private, target_is_directory=True)
            return original_open(path, flags, *args, **kwargs)

        with mock.patch.object(os, "open", side_effect=replace_ancestor):
            try:
                with open_source(safe, roots=[root]) as stream:
                    stream.read()
            except OSError:
                pass
            else:
                raise AssertionError("source open followed a swapped ancestor")
        assert m.query_vector_store({"id": "orphan", "rows": [{"text": "private"}]}, "private")["rows"] == []
        assert m.retrieve_from_topic({"id": "orphan", "summary": "private"}, "private")[0] == ""
        partial = {"id": "legacy-partial", "root": str(root), "files": []}
        m.write_partial_index(partial, status="paused")
        try:
            m.resume_document_index(partial["id"])
        except SystemExit as exc:
            assert "source reprocessing required" in str(exc)
        else:
            raise AssertionError("legacy checkpoint was resumed without verified source provenance")


def test_legacy_source_rebuild_resumes_in_heavy_lane(m):
    with isolated_state() as tmp, mock.patch.dict(os.environ, {"MOTOKO_BACKGROUND_HEAVY_INDEX": "1"}):
        root = tmp / "documents"
        root.mkdir()
        m.add_allowed_dir(str(root))
        (root / "a.txt").write_text("First safe source.")
        (root / "b.txt").write_text("Second safe source.")
        legacy = {"id": "legacy-rebuild", "root": str(root), "name": "Documents", "glob": "*.txt",
                  "created": "2020-01-01T00:00:00+00:00", "files": [], "corpus_summary": "old summary"}
        m.atomic_write(m.index_path(legacy["id"]), json.dumps(legacy))
        conv = {"id": "rebuild-context", "messages": [], "context_items": []}
        labels = []

        def interrupted(label, *_args, **_kwargs):
            labels.append(label)
            if "b.txt chunk" in label:
                raise SystemExit("synthetic interruption")
            return "safe summary"

        phases = []
        with mock.patch.object(m, "summarize_text", side_effect=interrupted), \
             mock.patch.object(m, "summarize_blocks", return_value="safe summary"):
            notes = m.refresh_heavy_attached_indexes(conv, phase_callback=phases.append, ignore_cooldown=True)
        assert any("failed" in note for note in notes), notes
        checkpoint = m.read_heavy_study_state()["indexes"][m.heavy_index_key(legacy)]
        pending_id = checkpoint["resume_index_id"]
        assert m.load_partial_index(pending_id)["completed_files"] == 1
        labels.clear()
        with mock.patch.object(m, "summarize_text", side_effect=lambda label, *_a, **_k: labels.append(label) or "safe summary"), \
             mock.patch.object(m, "summarize_blocks", return_value="safe summary"):
            notes = m.refresh_heavy_attached_indexes(conv, phase_callback=phases.append, ignore_cooldown=True)
        assert any("heavy index refreshed" in note for note in notes), notes
        refreshed = m.load_index_if_exists(pending_id)
        assert refreshed and not m.index_source_boundary_reason(refreshed)
        assert len(refreshed["files"]) == 2
        assert not any("a.txt chunk" in label for label in labels)
        assert any("indexing(model)" in phase for phase in phases)
        assert conv["context_items"] == []  # Background convergence does not attach a corpus.
        assert not m.index_partial_path(pending_id).exists()


def test_automatic_code_context_requires_permission_and_trusted_root(m):
    from motoko_core import code_intel

    with isolated_state() as tmp:
        fake = tmp / "counterfeit"
        (fake / "motoko_core").mkdir(parents=True)
        (fake / "motoko").write_text("# fixture\n")
        (fake / "AGENTS.md").write_text("fixture\n")
        outside = tmp / "private.py"
        outside.write_text("MOTOKO_PRIVATE_VERSION = 'SYNTHETIC_PRIVATE_CODE'\n")
        (fake / "motoko_core" / "linked.py").symlink_to(outside)
        trusted = code_intel.find_motoko_repo_root()
        with contextlib.chdir(fake), mock.patch.dict(os.environ, {"MOTOKO_PERMISSIONS": "chat-only"}):
            assert code_intel.find_motoko_repo_root() == trusted
            conv = {"id": "source-boundary-test", "messages": [], "context_items": []}
            with mock.patch.object(m, "quiet_model", side_effect=AssertionError("unexpected model call")):
                prompt, sources = m.build_system_prompt_and_sources(conv, "Explain Motoko code private version")
            assert "SYNTHETIC_PRIVATE_CODE" not in prompt
            assert not any(row.get("kind") == "motoko-codebase" for row in sources)
        with mock.patch.dict(os.environ, {"MOTOKO_PERMISSIONS": "repo-read"}):
            try:
                m.motoko_code_map(str(fake))
            except SystemExit:
                pass
            else:
                raise AssertionError("explicit alternate checkout lacked directory approval")
            m.add_allowed_dir(str(fake))
            result = m.motoko_code_map(str(fake))
            assert "SYNTHETIC_PRIVATE_CODE" not in json.dumps(result)
            assert not any(row.get("path", "").endswith("linked.py") for row in result["files"])


def test_repository_inspection_does_not_execute_helpers(m):
    # Real Git fixtures: a passing mock would not establish that Git's filters,
    # fsmonitor, and signature behavior are actually disabled.
    assert shutil.which("git"), "Git is required for security regression tests"
    with isolated_state() as tmp, mock.patch.dict(os.environ, {"MOTOKO_PERMISSIONS": "repo-review"}):
        repo = tmp / "repo"
        repo.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)

        def git(*args, **kwargs):
            result = subprocess.run(["git", *args], cwd=repo, env=env, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    timeout=10, check=False, **kwargs)
            assert result.returncode == 0, result.stderr
            return result

        git("init", "-b", "master")
        git("config", "user.name", "Motoko Test")
        git("config", "user.email", "motoko-test@example.invalid")
        (repo / "note.txt").write_text("original\n")
        (repo / ".gitattributes").write_text("*.txt filter=audit diff=audit\n")
        git("add", ".")
        git("commit", "-m", "Initial")
        (repo / "note.txt").write_text("changed!\n")
        marker = tmp / "executed"
        helper = tmp / "helper"
        helper.write_text(f"#!{sys.executable}\nimport pathlib, sys\n"
                          f"pathlib.Path({str(marker)!r}).touch()\n"
                          "if len(sys.argv) == 1:\n"
                          "    sys.stdout.buffer.write(sys.stdin.buffer.read())\n")
        helper.chmod(0o700)
        gate = repo / "scripts" / "nixos-review-gate"
        gate.parent.mkdir()
        gate.write_text(f"#!{sys.executable}\nimport pathlib\npathlib.Path({str(marker)!r}).touch()\n")
        gate.chmod(0o700)
        m.add_allowed_dir(str(repo))

        # Establish that each fixture really is an execution surface first.
        git("config", "core.fsmonitor", str(helper))
        git("status", "--short")
        assert marker.exists()
        marker.unlink()
        git("config", "filter.audit.clean", str(helper))
        git("-c", "core.fsmonitor=false", "status", "--short")
        assert marker.exists()
        marker.unlink()
        git("config", "filter.audit.required", "true")
        git("config", "filter.audit.smudge", str(helper))
        git("config", "diff.audit.textconv", str(helper))
        git("config", "diff.external", str(helper))
        git("-c", "core.fsmonitor=false", "diff", "--ext-diff")
        assert marker.exists()
        marker.unlink()
        git("-c", "core.fsmonitor=false", "diff", "--no-ext-diff", "--textconv")
        assert marker.exists()
        marker.unlink()
        git("config", "log.showSignature", "true")
        git("config", "gpg.program", str(helper))
        headers, message = git("cat-file", "commit", "HEAD").stdout.split("\n\n", 1)
        signed = (headers + "\ngpgsig -----BEGIN PGP SIGNATURE-----\n synthetic\n"
                  " -----END PGP SIGNATURE-----\n\n" + message)
        commit = git("hash-object", "-w", "-t", "commit", "--stdin", input=signed).stdout.strip()
        git("update-ref", "refs/heads/master", commit)
        git("log", "-1")
        assert marker.exists()
        marker.unlink()
        index_before = (repo / ".git" / "index").read_bytes()
        # Ambient configuration injection and repo redirection must not win.
        with mock.patch.dict(os.environ, {
            "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.fsmonitor",
            "GIT_CONFIG_VALUE_0": str(helper), "GIT_EXTERNAL_DIFF": str(helper),
            "GIT_DIR": str(tmp / "nonexistent"), "GIT_EXEC_PATH": str(tmp),
        }):
            _, review = m.repo_review_report(str(repo))
            assert "not executed" in review
            assert "note.txt" in review
            assert m.git_status_porcelain(repo)
            _, diff = m.repo_diff_report(str(repo))
            assert "note.txt" in diff
            assert "Initial" in m.repo_log_report(str(repo))[1]
            assert m.current_project_root_record(str(repo))["root"] == str(repo)
        assert not marker.exists()
        assert (repo / ".git" / "index").read_bytes() == index_before
        # Process filters are a separate entry point, with a different protocol.
        git("config", "filter.audit.process", str(gate))
        m.repo_status_report(str(repo))
        assert not marker.exists()
        for unsafe_args in (["branch", "-D", "master"], ["log", "--show-signature"],
                            ["diff", "--stat", "--ext-diff"]):
            try:
                m.run_git_readonly(repo, unsafe_args)
            except ValueError:
                pass
            else:
                raise AssertionError("read-only runner accepted executable/mutating options")
        assert not marker.exists()


def test_tool_legacy_approval_requires_explicit_reapproval(m):
    from motoko_core import agentic

    with isolated_state():
        write_demo_tool(m)
        m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)
        path = m.tool_approvals_path()
        state = agentic.read_approval_state(path)
        record = state["approvals"][0]
        legacy_key = {key: record[key] for key in (
            "realm", "skill", "tool", "script_sha256", "metadata_sha256",
            "interpreter", "wrapper", "allowed_effects", "network", "writes_project_files",
        )}
        record["id"] = agentic.sha256_text(agentic.stable_json(legacy_key))
        record.pop("execution_policy")
        agentic.write_approval_state(path, state)
        assert "demo: not approved" in m.format_skill_tools("tool-backed-skill")
        assert len(agentic.read_approval_state(path)["approvals"]) == 1
        m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)
        assert "demo: approved" in m.format_skill_tools("tool-backed-skill")
        assert len(agentic.read_approval_state(path)["approvals"]) == 2


def test_action_run_interruption_records_durable_status(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        note_path = docs / "notes.org"
        write_demo_tool(m)
        m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)
        action_path = tmp / "interrupt-action.json"
        action_path.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "skill_tool_run",
                    "skill": "tool-backed-skill",
                    "tool": "demo",
                    "arguments": {"path": str(note_path)},
                    "reason": "Check interruption status.",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        cancel_event = threading.Event()
        cancel_event.set()
        output = m.run_action_text(str(action_path), cancel_event=cancel_event)
        assert "status: interrupted" in output
        rows = m.read_jsonl(m.action_ledger_path())
        assert any(row.get("status") == "running" for row in rows)
        assert any(row.get("status") == "interrupted" for row in rows)
        results = list((m.state_root() / "tool-runs").glob("*/result.json"))
        assert len(results) == 1
        result = json.loads(results[0].read_text(encoding="utf-8"))
        assert result["status"] == "interrupted"

        invalid = {
            "schema": "motoko-action-v1",
            "kind": "shell",
            "command": "echo should-not-run",
        }
        validation, result = m.execute_action_record(invalid, yes=True, cancel_event=cancel_event)
        assert validation["status"] == "rejected"
        assert result is None
        assert m.read_jsonl(m.action_ledger_path())[-1]["status"] == "rejected"


def test_action_runner_limits_persist_results(m):
    for mode in ("timeout", "interrupted", "stdout", "stderr", "zero"):
        with isolated_state():
            write_demo_tool(m)
            scripts = m.skills_dir() / "tool-backed-skill" / "scripts"
            metadata_path = scripts / "demo.tool.json"
            metadata = json.loads(metadata_path.read_text())
            metadata.update(
                allowed_effects=["write_motoko_state"],
                argument_schema={"type": "object", "properties": {"payload": {"type": "string"}}},
                timeout_seconds=1,
                max_stdout_bytes=0 if mode == "zero" else 2048,
                max_stderr_bytes=1024,
            )
            metadata_path.write_text(json.dumps(metadata))
            if mode in {"timeout", "interrupted"}:
                code = "import time\ntime.sleep(20)\n"
            else:
                fd = 2 if mode == "stderr" else 1
                code = f"import os\nwhile True: os.write({fd}, b'x' * 65536)\n"
            (scripts / "demo.py").write_text(code)
            m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)
            event = threading.Event()
            timer = threading.Timer(0.2, event.set) if mode == "interrupted" else None
            if timer:
                timer.start()
            try:
                action = {
                    "schema": "motoko-action-v1", "kind": "skill_tool_run",
                    "skill": "tool-backed-skill", "tool": "demo",
                    "arguments": {"payload": "x" * 2000000},
                    "reason": "Synthetic bounded I/O regression",
                }
                started = time.monotonic()
                validation, result = m.execute_action_record(action, yes=True, cancel_event=event)
                assert validation["status"] == "valid", validation
                expected = mode if mode in {"timeout", "interrupted"} else "failed"
                assert result["status"] == expected, result
                assert time.monotonic() - started < 2.5
                saved_paths = list((m.state_root() / "tool-runs").glob("*/result.json"))
                assert len(saved_paths) == 1
                saved = json.loads(saved_paths[0].read_text())
                assert saved["status"] == expected
                assert len(saved["stdout"].encode()) <= metadata["max_stdout_bytes"]
                assert len(saved["stderr"].encode()) <= metadata["max_stderr_bytes"]
                assert m.read_jsonl(m.action_ledger_path())[-1]["status"] == expected
            finally:
                if timer:
                    timer.cancel()
                    timer.join()


def test_skill_tool_relative_path_arguments_require_allowed_cwd(m):
    old_cwd = os.getcwd()
    with isolated_state() as tmp:
        docs = tmp / "docs"
        other = tmp / "other"
        docs.mkdir()
        other.mkdir()
        m.add_allowed_dir(str(docs))
        write_demo_tool(m)
        m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)

        action_path = tmp / "relative-action.json"
        action_path.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "skill_tool_run",
                    "skill": "tool-backed-skill",
                    "tool": "demo",
                    "arguments": {"path": "notes.org"},
                    "reason": "Relative paths must resolve through Motoko's allowlist.",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        os.chdir(other)
        try:
            rejected = m.validate_action_text(str(action_path), preview=True)
            assert "status: rejected" in rejected
            assert "outside Motoko's allowed directories" in rejected

            os.chdir(docs)
            accepted = m.validate_action_text(str(action_path), preview=True)
            assert "status: valid" in accepted
            output = m.run_action_text(str(action_path))
            assert "status: completed" in output
        finally:
            os.chdir(old_cwd)


def test_skill_tool_read_paths_respect_motokoignore(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / ".motokoignore").write_text("archive.org\narchive/\n", encoding="utf-8")
        (docs / "keep.org").write_text("* Keep\n", encoding="utf-8")
        (docs / "archive.org").write_text("* Archive\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        write_demo_tool(m)
        m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)

        ignored_action = tmp / "ignored-read.json"
        ignored_action.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "skill_tool_run",
                    "skill": "tool-backed-skill",
                    "tool": "demo",
                    "arguments": {"path": str(docs / "archive.org")},
                    "reason": "Ignored files must not be read through skill tools.",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        ignored = m.validate_action_text(str(ignored_action), preview=True)
        assert "status: rejected" in ignored
        assert "read path is ignored by .motokoignore" in ignored

        keep_action = tmp / "keep-read.json"
        keep_action.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "skill_tool_run",
                    "skill": "tool-backed-skill",
                    "tool": "demo",
                    "arguments": {"path": str(docs / "keep.org")},
                    "reason": "Non-ignored allowlisted files may be read.",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        keep = m.validate_action_text(str(keep_action), preview=True)
        assert "status: valid" in keep


def test_skill_tool_session_confirmation_is_argument_scoped(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        write_demo_tool(m)
        metadata_path = m.skills_dir() / "tool-backed-skill" / "scripts" / "demo.tool.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["requires_confirmation"] = True
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False) + "\n", encoding="utf-8")
        m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)

        keys = []
        hashes = []
        for name in ("a.org", "b.org"):
            action_path = tmp / f"{name}.json"
            action_path.write_text(
                json.dumps(
                    {
                        "schema": "motoko-action-v1",
                        "kind": "skill_tool_run",
                        "skill": "tool-backed-skill",
                        "tool": "demo",
                        "arguments": {"path": str(docs / name)},
                        "reason": "Check session confirmation scope.",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            preview = m.validate_action_text(str(action_path), preview=True)
            assert "status: needs_confirmation" in preview
            row = m.read_jsonl(m.action_ledger_path())[-1]
            keys.append(row.get("session_repeat_key"))
            hashes.append(row.get("argument_hash"))

        assert keys[0] != keys[1]
        assert hashes[0] != hashes[1]


def test_tool_catalog_and_action_plan_are_inspectable_without_running(m):
    old_cwd = os.getcwd()
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        os.chdir(docs)
        try:
            write_demo_tool(m)
            catalog = m.format_tool_catalog()
            assert "tool catalog:" in catalog
            assert "tool-backed-skill/demo" in catalog
            assert "external_process" in catalog

            plan = m.format_action_plan("use demo for sample-journal.org")
            assert "action plan:" in plan
            assert "model calls: none" in plan
            assert "tool-backed-skill/demo" in plan
            assert "status=needs_approval" in plan
            assert '"path": "sample-journal.org"' in plan

            m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)
            plan = m.format_action_plan("use demo for sample-journal.org")
            assert "status=valid" in plan
            assert "approval=persistent" in plan
        finally:
            os.chdir(old_cwd)


def test_action_run_keeps_project_write_tools_disabled(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        m.learn_skill_text(
            "project-writer",
            description="Project write tool",
            body="This tool declares project writes and should not run yet.",
        )
        scripts = m.skills_dir() / "project-writer" / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        (scripts / "writer.py").write_text("print('{}')\n", encoding="utf-8")
        (scripts / "writer.tool.json").write_text(
            json.dumps(
                {
                    "schema": "motoko-tool-v1",
                    "name": "writer",
                    "description": "Writes a project file.",
                    "script": "writer.py",
                    "interpreter": "python3",
                    "wrapper": "motoko-tool-python-stdlib",
                    "allowed_effects": ["write_allowed_project", "external_process"],
                    "argument_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                    "input_schema": {"type": "object"},
                    "output_schema": {"type": "object"},
                    "timeout_seconds": 30,
                    "max_stdout_bytes": 65536,
                    "max_stderr_bytes": 16384,
                    "network": False,
                    "writes_project_files": True,
                    "requires_confirmation": True,
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        m.approve_skill_tool_text("project-writer", "writer", yes=True)
        action_path = tmp / "write-action.json"
        action_path.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "skill_tool_run",
                    "skill": "project-writer",
                    "tool": "writer",
                    "arguments": {"path": str(docs / "notes.org")},
                    "reason": "Attempt a project mutation.",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        output = m.run_action_text(str(action_path), yes=True)
        assert "status: failed" in output
        assert "project-writing skill tools are not enabled" in output


def test_skill_tool_project_write_proposal_is_validated_and_applied(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / ".motokoignore").write_text("ignored.org\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        target = docs / "proposal.org"
        write_project_proposal_tool(m)
        m.approve_skill_tool_text("project-proposer", "propose", yes=True)
        action_path = tmp / "proposal-action.json"
        action_path.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "skill_tool_run",
                    "skill": "project-proposer",
                    "tool": "propose",
                    "arguments": {"target": str(target), "content": "* Proposed\nprivate body\n"},
                    "reason": "Prepare a bounded project write proposal.",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        output = m.run_action_text(str(action_path))
        assert "status: completed" in output
        assert "proposed actions: 1" in output
        assert not target.exists()

        result_path = next((m.state_root() / "tool-runs").glob("*/result.json"))
        run_id = result_path.parent.name
        proposals = m.format_action_proposals(run_id)
        assert "count: 1" in proposals
        assert "project_file_write needs_confirmation" in proposals
        assert "private body" not in proposals

        blocked = m.apply_action_proposal_text(run_id, 1, yes=False)
        assert "status: blocked" in blocked
        assert not target.exists()

        applied = m.apply_action_proposal_text(run_id, 1, yes=True)
        assert "status: completed" in applied
        assert target.read_text(encoding="utf-8") == "* Proposed\nprivate body\n"

        ledger_text = "\n".join(json.dumps(row, ensure_ascii=False) for row in m.read_jsonl(m.action_ledger_path()))
        assert "private body" not in ledger_text
        assert str(target) not in ledger_text


def test_skill_tool_project_write_proposal_respects_motokoignore(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / ".motokoignore").write_text("ignored.org\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))
        write_project_proposal_tool(m)
        m.approve_skill_tool_text("project-proposer", "propose", yes=True)
        action_path = tmp / "ignored-proposal-action.json"
        action_path.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "skill_tool_run",
                    "skill": "project-proposer",
                    "tool": "propose",
                    "arguments": {"target": str(docs / "ignored.org"), "content": "* Ignored\n"},
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        output = m.run_action_text(str(action_path))
        assert "status: completed" in output
        result_path = next((m.state_root() / "tool-runs").glob("*/result.json"))
        run_id = result_path.parent.name
        proposals = m.format_action_proposals(run_id)
        assert "project_file_write rejected" in proposals
        assert "ignored by .motokoignore" in proposals
        applied = m.apply_action_proposal_text(run_id, 1, yes=True)
        assert "status: rejected" in applied
        assert not (docs / "ignored.org").exists()


def test_skill_tool_project_write_proposal_requires_declared_effect(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        write_project_proposal_tool(m, skill_name="undeclared-proposer", include_effect=False)
        m.approve_skill_tool_text("undeclared-proposer", "propose", yes=True)
        action_path = tmp / "undeclared-proposal-action.json"
        action_path.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "skill_tool_run",
                    "skill": "undeclared-proposer",
                    "tool": "propose",
                    "arguments": {"target": str(docs / "proposal.org"), "content": "* Proposed\n"},
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        output = m.run_action_text(str(action_path))
        assert "status: failed" in output
        assert "without propose_project_changes effect" in output


def test_project_file_write_action_is_code_owned_and_confirmed(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        (docs / ".motokoignore").write_text("ignored.org\narchive/\n", encoding="utf-8")
        (docs / "existing.org").write_text("* Old\n", encoding="utf-8")
        archive = docs / "archive"
        archive.mkdir()
        m.add_allowed_dir(str(docs))

        target = docs / "new.org"
        action_path = tmp / "project-write.json"
        action_path.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "project_file_write",
                    "path": str(target),
                    "mode": "create",
                    "content": "* New\nsecret body\n",
                    "reason": "Create a bounded project file through Motoko-owned write machinery.",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        preview = m.validate_action_text(str(action_path), preview=True)
        assert "kind: project_file_write" in preview
        assert "status: needs_confirmation" in preview
        assert "effects: write_allowed_project" in preview

        blocked = m.run_action_text(str(action_path))
        assert "status: blocked" in blocked
        assert not target.exists()

        output = m.apply_action_text(str(action_path), yes=True)
        assert "action run:" in output
        assert "status: completed" in output
        assert "bytes written:" in output
        assert target.read_text(encoding="utf-8") == "* New\nsecret body\n"

        ledger_text = "\n".join(json.dumps(row, ensure_ascii=False) for row in m.read_jsonl(m.action_ledger_path()))
        assert "secret body" not in ledger_text
        assert str(target) not in ledger_text
        assert "target_path_sha256" in ledger_text

        ignored_action = tmp / "ignored-write.json"
        ignored_action.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "project_file_write",
                    "path": str(docs / "ignored.org"),
                    "mode": "create",
                    "content": "* Ignored\n",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        ignored = m.validate_action_text(str(ignored_action), preview=True)
        assert "status: rejected" in ignored
        assert "ignored by .motokoignore" in ignored


def test_project_file_write_overwrite_requires_expected_hash(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        target = docs / "existing.org"
        target.write_text("* Old\n", encoding="utf-8")
        m.add_allowed_dir(str(docs))

        missing_expected = tmp / "missing-expected.json"
        missing_expected.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "project_file_write",
                    "path": str(target),
                    "mode": "overwrite",
                    "content": "* New\n",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        rejected = m.validate_action_text(str(missing_expected), preview=True)
        assert "status: rejected" in rejected
        assert "overwrite requires expected_sha256" in rejected

        good = tmp / "overwrite.json"
        good.write_text(
            json.dumps(
                {
                    "schema": "motoko-action-v1",
                    "kind": "project_file_write",
                    "path": str(target),
                    "mode": "overwrite",
                    "expected_sha256": m.sha256_file(target),
                    "content": "* New\n",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        output = m.apply_action_text(str(good), yes=True)
        assert "status: completed" in output
        assert target.read_text(encoding="utf-8") == "* New\n"


def test_goal_loop_preview_save_and_list_without_execution(m):
    with isolated_state() as tmp:
        docs = tmp / "sample_notes"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        preview = m.format_goal_plan(
            "Review sample_notes priorities",
            scope=[str(docs)],
            allowed_tools=["tool-backed-skill/demo"],
            allowed_effects=["read_allowed_files", "write_motoko_state"],
            save=True,
        )
        assert "goal loop preview:" in preview
        assert "status: draft" in preview
        assert "execution enabled: no" in preview
        listing = m.format_goal_loops()
        assert "goal loops:" in listing
        assert "Review sample_notes priorities" in listing

        path = next(m.goal_loops_dir().glob("*.json"))
        preview_file = m.format_goal_preview(str(path))
        assert "goal loop preview:" in preview_file
        assert "runner: disabled" in preview_file

        broad = m.format_goal_plan(
            "Patch project files",
            scope=[str(docs)],
            allowed_effects=["write_allowed_project"],
        )
        assert "status: needs_approval" in broad
        assert "required-for-write_allowed_project" in broad

        bad = tmp / "bad-goal.json"
        bad.write_text(
            json.dumps(
                {
                    "schema": "motoko-goal-loop-v1",
                    "objective": "Bad loop",
                    "allowed_effects": ["privileged"],
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        rejected = m.format_goal_preview(str(bad))
        assert "status: rejected" in rejected
        assert "forbidden effect" in rejected


def test_goal_loop_model_readonly_runs_and_stores_reviewable_proposals(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        target = docs / "planned.org"
        preview = m.format_goal_plan(
            "Review context and propose a project note",
            scope=[str(docs)],
            model_readonly=True,
            save=True,
        )
        assert "planner: model_readonly" in preview
        assert "runner: read-only model planner" in preview
        assert "propose_project_changes" in preview
        goal_path = next(m.goal_loops_dir().glob("*.json"))

        original_call_model = m.call_model

        def fake_call_model(messages, **kwargs):
            assert kwargs["route"] == m.MODEL_ROUTE_AUDIT
            assert kwargs["stream"] is False
            assert kwargs["json_schema"]["required"] == [
                "plan",
                "retrieval_assessment",
                "observations",
                "proposed_actions",
                "audit",
                "next_steps",
            ]
            prompt_text = "\n".join(str(message.get("content", "")) for message in messages)
            assert "Review context and propose a project note" in prompt_text
            return json.dumps(
                {
                    "plan": ["Inspect retrieved context", "Prepare a reviewable proposal"],
                    "retrieval_assessment": "Enough context for a safe proposal.",
                    "observations": ["The scope is allowlisted."],
                    "proposed_actions": [
                        {
                            "schema": "motoko-action-v1",
                            "kind": "project_file_write",
                            "path": str(target),
                            "mode": "create",
                            "content": "* Planned\nprivate planned body\n",
                            "reason": "Model-planned read-only proposal.",
                        }
                    ],
                    "audit": "No mutation was performed; proposal requires review.",
                    "next_steps": ["Review the proposed action before applying it elsewhere."],
                },
                ensure_ascii=False,
            )

        try:
            m.call_model = fake_call_model
            output = m.run_goal_text(str(goal_path), yes=True)
        finally:
            m.call_model = original_call_model

        assert "planner: model_readonly" in output
        assert "status: completed" in output
        assert "proposed actions: 1" in output
        assert not target.exists()

        run = next(iter(m.goal_runs_dir().glob("*.json")))
        run_record = m.safe_load_json(run)
        assert run_record["status"] == "completed"
        assert run_record["planner"] == "model_readonly"
        assert run_record["readonly_result"]["schema"] == "goal-readonly-result-v1"
        assert run_record["readonly_result"]["proposed_action_validations"][0]["status"] == "needs_confirmation"
        assert run_record["readonly_result"]["proposed_action_validations"][0]["kind"] == "project_file_write"

        proposals = m.format_goal_proposals(run_record["id"])
        assert "goal proposals:" in proposals
        assert "project_file_write needs_confirmation" in proposals
        assert "private planned body" not in proposals
        assert "private content: hidden" in proposals

        private = m.format_goal_proposals(run_record["id"], private=True)
        assert "private planned body" in private

        resumed = m.resume_goal_run_text(run_record["id"], yes=True)
        assert "status: completed" in resumed
        assert not target.exists()


def test_goal_loop_model_readonly_rejects_mutating_effects(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        preview = m.format_goal_plan(
            "Do not allow mutation in read-only planner",
            scope=[str(docs)],
            allowed_effects=["write_allowed_project"],
            model_readonly=True,
            save=True,
        )
        assert "status: rejected" in preview
        assert "model_readonly goal loops may use only" in preview
        goal_path = next(m.goal_loops_dir().glob("*.json"))
        output = m.run_goal_text(str(goal_path), yes=True)
        assert "status: rejected" in output
        assert "model_readonly goal loops may use only" in output
        assert not list(m.goal_runs_dir().glob("*.json"))


def test_goal_loop_model_readonly_passes_cancel_event_to_context(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        preview = m.format_goal_plan(
            "Review context but stop during retrieval",
            scope=[str(docs)],
            model_readonly=True,
            save=True,
        )
        assert "planner: model_readonly" in preview
        goal_path = next(m.goal_loops_dir().glob("*.json"))
        old_build_goal_readonly_context = m.build_goal_readonly_context
        seen = {}
        event = threading.Event()

        def fake_build_goal_readonly_context(run, *, cancel_event=None):
            seen["cancel_event"] = cancel_event
            raise m.WorkPaused("goal retrieval interrupted by request", work_kind="goal")

        try:
            m.build_goal_readonly_context = fake_build_goal_readonly_context
            output = m.run_goal_text(str(goal_path), yes=True, cancel_event=event)
        finally:
            m.build_goal_readonly_context = old_build_goal_readonly_context

        assert getattr(seen["cancel_event"], "parent", seen["cancel_event"]) is event
        event.set()
        assert seen["cancel_event"].is_set()
        assert "status: interrupted" in output
        assert "goal retrieval interrupted by request" in output
        run_record = m.safe_load_json(next(m.goal_runs_dir().glob("*.json")))
        assert run_record["status"] == "interrupted"


def test_goal_loop_model_confirmed_applies_reviewed_proposals(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        target = docs / "confirmed.org"
        preview = m.format_goal_plan(
            "Plan then apply a confirmed project note",
            scope=[str(docs)],
            model_confirmed=True,
            save=True,
        )
        assert "planner: model_confirmed" in preview
        assert "runner: model planner with explicit apply" in preview
        assert "write_allowed_project" in preview
        goal_path = next(m.goal_loops_dir().glob("*.json"))

        original_call_model = m.call_model

        def fake_call_model(messages, **kwargs):
            assert kwargs["route"] == m.MODEL_ROUTE_AUDIT
            prompt_text = "\n".join(str(message.get("content", "")) for message in messages)
            assert "user-confirmed goal loop" in prompt_text
            return json.dumps(
                {
                    "plan": ["Retrieve context", "Prepare confirmed write proposal"],
                    "retrieval_assessment": "Enough context.",
                    "observations": ["The docs scope is allowlisted."],
                    "proposed_actions": [
                        {
                            "schema": "motoko-action-v1",
                            "kind": "project_file_write",
                            "path": str(target),
                            "mode": "create",
                            "content": "* Confirmed\nprivate confirmed body\n",
                            "reason": "Model-confirmed proposal.",
                        }
                    ],
                    "audit": "Proposal only; apply requires explicit confirmation.",
                    "next_steps": ["Run goal apply after review."],
                },
                ensure_ascii=False,
            )

        try:
            m.call_model = fake_call_model
            output = m.run_goal_text(str(goal_path), yes=True)
        finally:
            m.call_model = original_call_model

        assert "planner: model_confirmed" in output
        assert "status: awaiting_confirmation" in output
        assert "proposed actions: 1" in output
        assert not target.exists()

        run_record = m.safe_load_json(next(m.goal_runs_dir().glob("*.json")))
        proposals = m.format_goal_proposals(run_record["id"])
        assert "project_file_write needs_confirmation" in proposals
        assert "private confirmed body" not in proposals

        refused = m.apply_goal_proposals_text(run_record["id"])
        assert "status: refused" in refused
        assert not target.exists()

        applied = m.apply_goal_proposals_text(run_record["id"], yes=True)
        assert "goal apply:" in applied
        assert "status: completed" in applied
        assert target.read_text(encoding="utf-8") == "* Confirmed\nprivate confirmed body\n"
        final = m.find_goal_run_record(run_record["id"])
        assert final["status"] == "completed"
        assert final["apply_results"][0]["status"] == "completed"


def test_git_worktree_actions_are_managed_confirmed_and_mergeable(m):
    if not shutil.which("git"):
        return
    with isolated_state() as tmp:
        repos = tmp / "repos"
        repos.mkdir()
        repo = repos / "repo"
        subprocess.run(["git", "init", "-b", "master", str(repo)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "Motoko Test"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "motoko-test@example.invalid"], check=True)
        (repo / "README.md").write_text("# Test\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-m", "Initial commit"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        m.add_allowed_dir(str(repo))

        branch = "motoko-test-worktree"
        worktree = m.default_git_worktree_path(repo, branch)
        create = {
            "schema": "motoko-action-v1",
            "kind": "git_worktree_create",
            "repo": str(repo),
            "path": str(worktree),
            "branch": branch,
            "base": "master",
        }
        blocked = m.run_action_text_from_record(create)
        assert "status: needs_confirmation" in blocked or "status: blocked" in blocked
        created = m.run_action_text_from_record(create, yes=True)
        assert "status: completed" in created
        assert worktree.exists()
        assert m.managed_git_worktree_root_for_path(worktree / "note.txt") == worktree

        target = worktree / "note.txt"
        write = {
            "schema": "motoko-action-v1",
            "kind": "project_file_write",
            "path": str(target),
            "mode": "create",
            "content": "worktree note\n",
        }
        written = m.run_action_text_from_record(write, yes=True)
        assert "status: completed" in written
        commit = {
            "schema": "motoko-action-v1",
            "kind": "git_commit",
            "repo": str(worktree),
            "paths": [str(target)],
            "message": "Add worktree note",
        }
        committed = m.run_action_text_from_record(commit, yes=True)
        assert "status: completed" in committed

        merge = {
            "schema": "motoko-action-v1",
            "kind": "git_worktree_merge",
            "repo": str(repo),
            "path": str(worktree),
            "branch": branch,
            "target_branch": "master",
        }
        merged = m.run_action_text_from_record(merge, yes=True)
        assert "status: completed" in merged
        assert (repo / "note.txt").read_text(encoding="utf-8") == "worktree note\n"

        remove = {
            "schema": "motoko-action-v1",
            "kind": "git_worktree_remove",
            "path": str(worktree),
        }
        removed = m.run_action_text_from_record(remove, yes=True)
        assert "status: completed" in removed
        assert not worktree.exists()
        listing = m.format_git_worktrees()
        assert branch in listing
        assert "removed" in listing


def test_goal_loop_runs_explicit_confirmed_action_list(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        target = docs / "goal-output.org"
        action = {
            "schema": "motoko-action-v1",
            "kind": "project_file_write",
            "path": str(target),
            "mode": "create",
            "content": "* Goal output\n",
            "reason": "Explicit goal action.",
        }
        goal_path = tmp / "goal.json"
        goal_path.write_text(
            json.dumps(
                {
                    "schema": "motoko-goal-loop-v1",
                    "objective": "Create one bounded file",
                    "allowed_effects": ["write_allowed_project"],
                    "budgets": {"max_steps": 2, "max_tool_calls": 2, "max_model_calls": 1, "max_minutes": 5},
                    "actions": [action],
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        preview = m.format_goal_preview(str(goal_path))
        assert "actions: 1" in preview
        assert "runner: explicit action list" in preview

        refused = m.run_goal_text(str(goal_path), yes=False)
        assert "status: refused" in refused
        assert not target.exists()
        assert not list(m.goal_runs_dir().glob("*.json"))

        output = m.run_goal_text(str(goal_path), yes=True)
        assert "goal run:" in output
        assert "completed: 1/1" in output
        assert "status: completed" in output
        assert target.read_text(encoding="utf-8") == "* Goal output\n"
        run_paths = list(m.goal_runs_dir().glob("*.json"))
        assert len(run_paths) == 1
        run_record = m.safe_load_json(run_paths[0])
        assert run_record["schema"] == "goal-run-v1"
        assert run_record["status"] == "completed"
        assert run_record["cursor"] == 1
        assert run_record["source_path"] == str(goal_path)
        assert run_record["action_results"][0]["status"] == "completed"
        assert run_record["action_results"][0]["validation_id"]
        listing = m.format_goal_runs()
        assert run_record["id"] in listing
        assert "Create one bounded file" in listing
        resumed = m.resume_goal_run_text(run_record["id"], yes=True)
        assert "status: completed" in resumed
        assert "cursor: 1/1" in resumed


def test_goal_run_pause_resume_preserves_completed_actions(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        first = docs / "first.org"
        second = docs / "second.org"
        actions = [
            {
                "schema": "motoko-action-v1",
                "kind": "project_file_write",
                "path": str(first),
                "mode": "create",
                "content": "* First\n",
                "reason": "First durable action.",
            },
            {
                "schema": "motoko-action-v1",
                "kind": "project_file_write",
                "path": str(second),
                "mode": "create",
                "content": "* Second\n",
                "reason": "Second durable action.",
            },
        ]
        goal_path = tmp / "goal-pause.json"
        goal_path.write_text(
            json.dumps(
                {
                    "schema": "motoko-goal-loop-v1",
                    "objective": "Create two bounded files",
                    "allowed_effects": ["write_allowed_project"],
                    "budgets": {"max_steps": 2, "max_tool_calls": 2, "max_model_calls": 1, "max_minutes": 5},
                    "actions": actions,
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        original_execute = m.execute_action_record
        calls = {"count": 0}

        def pause_after_first(action, *, yes, cancel_event=None):
            validation, result = original_execute(action, yes=yes, cancel_event=cancel_event)
            calls["count"] += 1
            if calls["count"] == 1:
                m.request_work_pause("test goal pause")
            return validation, result

        try:
            m.execute_action_record = pause_after_first
            paused = m.run_goal_text(str(goal_path), yes=True)
        finally:
            m.execute_action_record = original_execute

        assert "status: paused" in paused
        assert first.read_text(encoding="utf-8") == "* First\n"
        assert not second.exists()
        run_record = m.safe_load_json(next(m.goal_runs_dir().glob("*.json")))
        assert run_record["status"] == "paused"
        assert run_record["cursor"] == 1
        assert run_record["action_results"][0]["status"] == "completed"
        assert run_record["action_results"][1]["status"] == "pending"

        resumed = m.resume_goal_run_text(run_record["id"], yes=True)
        assert "status: completed" in resumed
        assert "completed: 2/2" in resumed
        assert first.read_text(encoding="utf-8") == "* First\n"
        assert second.read_text(encoding="utf-8") == "* Second\n"
        final = m.find_goal_run_record(run_record["id"])
        assert final["status"] == "completed"
        assert final["cursor"] == 2
        assert final["action_results"][0]["status"] == "completed"
        assert final["action_results"][1]["status"] == "completed"


def test_goal_run_interruption_preserves_completed_actions(m):
    with isolated_state() as tmp:
        docs = tmp / "docs"
        docs.mkdir()
        m.add_allowed_dir(str(docs))
        first = docs / "first.org"
        second = docs / "second.org"
        goal_path = tmp / "goal-interrupt.json"
        goal_path.write_text(
            json.dumps(
                {
                    "schema": "motoko-goal-loop-v1",
                    "objective": "Interrupt after first file",
                    "allowed_effects": ["write_allowed_project"],
                    "budgets": {"max_steps": 2, "max_tool_calls": 2, "max_model_calls": 1, "max_minutes": 5},
                    "actions": [
                        {
                            "schema": "motoko-action-v1",
                            "kind": "project_file_write",
                            "path": str(first),
                            "mode": "create",
                            "content": "* First\n",
                        },
                        {
                            "schema": "motoko-action-v1",
                            "kind": "project_file_write",
                            "path": str(second),
                            "mode": "create",
                            "content": "* Second\n",
                        },
                    ],
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        original_execute = m.execute_action_record
        cancel_event = threading.Event()
        calls = {"count": 0}

        def interrupt_after_first(action, *, yes, cancel_event=None):
            validation, result = original_execute(action, yes=yes, cancel_event=cancel_event)
            calls["count"] += 1
            if calls["count"] == 1 and cancel_event is not None:
                cancel_event.set()
            return validation, result

        try:
            m.execute_action_record = interrupt_after_first
            interrupted = m.run_goal_text(str(goal_path), yes=True, cancel_event=cancel_event)
        finally:
            m.execute_action_record = original_execute

        assert "status: interrupted" in interrupted
        assert first.read_text(encoding="utf-8") == "* First\n"
        assert not second.exists()
        run_record = m.safe_load_json(next(m.goal_runs_dir().glob("*.json")))
        assert run_record["status"] == "interrupted"
        assert run_record["cursor"] == 1
        assert run_record["action_results"][0]["status"] == "completed"
        assert run_record["action_results"][1]["status"] == "pending"

        resumed = m.resume_goal_run_text(run_record["id"], yes=True)
        assert "status: completed" in resumed
        assert first.read_text(encoding="utf-8") == "* First\n"
        assert second.read_text(encoding="utf-8") == "* Second\n"
        final = m.find_goal_run_record(run_record["id"])
        assert final["cursor"] == 2
        assert final["action_results"][0]["status"] == "completed"
        assert final["action_results"][1]["status"] == "completed"


def test_action_eval_report_covers_agentic_safety_fixtures(m):
    with isolated_state():
        report = m.run_action_eval()
        assert report["schema"] == "action-eval-v1"
        assert report["summary"]["status"] == "pass"
        fixture_ids = {row["id"] for row in report["fixtures"]}
        assert {
            "project_file_write_confirmed",
            "motokoignore_project_write_denied",
            "motokoignore_skill_read_denied",
            "session_confirmation_scopes_arguments",
            "script_project_write_blocked",
            "script_project_write_proposal_applied_by_motoko",
            "script_project_write_proposal_respects_motokoignore",
            "explicit_goal_run_confirmed",
            "goal_budget_refuses_extra_actions",
            "action_interruption_records_ledger",
            "goal_interruption_preserves_completed_actions",
            "goal_canonical_scope_enforced",
            "goal_proposal_apply_authority",
            "goal_resume_preserves_consumed_budget",
        } <= fixture_ids
        text = m.format_action_eval_report(report)
        assert "action eval:" in text
        assert "fixtures: 14/14 passed" in text


from motoko_io import (
    test_stalled_model_cancellation, test_bounded_tool_pipe_io,
    test_stalled_tls_handshake_cancellation, test_transport_errors_and_no_replay,
    test_slot_cache_cancellation, test_slot_cache_helper_cancellation,
)

def main() -> int:
    m = load_motoko()
    tests = [
        test_stalled_model_cancellation,
        test_bounded_tool_pipe_io,
        test_stalled_tls_handshake_cancellation,
        test_transport_errors_and_no_replay,
        test_slot_cache_cancellation,
        test_slot_cache_helper_cancellation,
        test_action_runner_limits_persist_results,
        test_atomic_write_uses_unique_temp_paths_under_concurrency,
        test_atomic_write_retries_when_temp_disappears_before_replace,
        test_recent_conversation_lanes,
        test_maintenance_state_and_phases,
        test_tui_compaction_residency_defer_is_retryable_and_releases_delete_guard,
        test_tui_maintenance_system_exit_clears_active_state,
        test_memory_proposal_sends_transcript_not_assistant_prefill,
        test_memory_proposal_helper_timeout_respects_socket_activation,
        test_memory_proposal_queue_retries_until_saved,
        test_running_memory_proposal_queue_recovers_after_restart,
        test_memory_proposal_queue_defers_behind_active_chat_route,
        test_memory_proposal_queue_cancel_leaves_retryable,
        test_auto_maintenance_passes_cancel_event_to_memory_queue,
        test_memory_proposal_helper_subprocess_terminates_on_cancel,
        test_delete_conversation_removes_memory_proposal_jobs,
        test_skill_suggestion_parser_uses_local_review_signal,
        test_skill_registry_downgrades_unknown_handlers_and_effects,
        test_auto_maintenance_suggests_skill_without_saving_it,
        test_auto_skill_review_runs_on_explicit_signal_before_interval,
        test_skill_review_prompt_prioritizes_loaded_skill_context,
        test_manual_skill_review_and_suggestion_detail,
        test_skill_suggestion_accepts_patch_action,
        test_skill_curator_uses_saved_feedback_eval_fixtures,
        test_skill_manage_support_file_is_confined,
        test_skill_manage_support_file_commands,
        test_skill_upgrade_rewrites_legacy_skill_files,
        test_skill_plan_shows_prompt_and_retrieval_selection,
        test_skill_tool_metadata_validation_and_approval,
        test_tool_approval_isolates_imports_and_executes_snapshot,
        test_tool_legacy_approval_requires_explicit_reapproval,
        test_repository_inspection_does_not_execute_helpers,
        test_source_reads_reject_outside_links_special_files_and_path_swaps,
        test_indexing_and_resume_recheck_each_source_boundary,
        test_automatic_code_context_requires_permission_and_trusted_root,
        test_legacy_index_context_is_withheld_and_audited_without_rewriting_evidence,
        test_legacy_source_rebuild_resumes_in_heavy_lane,
        test_source_boundary_covers_metadata_helpers_ancestors_and_orphans,
        test_action_preview_requires_approval_then_validates,
        test_action_preview_rejects_shell_and_bad_tool_metadata,
        test_action_run_executes_approved_tool_and_records_private_result,
        test_action_run_interruption_records_durable_status,
        test_skill_tool_relative_path_arguments_require_allowed_cwd,
        test_skill_tool_read_paths_respect_motokoignore,
        test_skill_tool_session_confirmation_is_argument_scoped,
        test_tool_catalog_and_action_plan_are_inspectable_without_running,
        test_action_run_keeps_project_write_tools_disabled,
        test_skill_tool_project_write_proposal_is_validated_and_applied,
        test_skill_tool_project_write_proposal_respects_motokoignore,
        test_skill_tool_project_write_proposal_requires_declared_effect,
        test_project_file_write_action_is_code_owned_and_confirmed,
        test_project_file_write_overwrite_requires_expected_hash,
        test_goal_loop_preview_save_and_list_without_execution,
        test_goal_loop_model_readonly_runs_and_stores_reviewable_proposals,
        test_goal_loop_model_readonly_rejects_mutating_effects,
        test_goal_loop_model_readonly_passes_cancel_event_to_context,
        test_goal_loop_model_confirmed_applies_reviewed_proposals,
        test_git_worktree_actions_are_managed_confirmed_and_mergeable,
        test_goal_loop_runs_explicit_confirmed_action_list,
        test_goal_run_pause_resume_preserves_completed_actions,
        test_goal_run_interruption_preserves_completed_actions,
        test_action_eval_report_covers_agentic_safety_fixtures,
        test_interrupted_maintenance_resume,
        test_other_conversation_maintenance_is_quietly_abandoned,
        test_profile_dossier,
        test_memory_source_lifecycle_next_prompt_and_restart,
        test_memory_source_lifecycle_preserves_unrelated_evidence,
        test_memory_source_lifecycle_rejects_source_changes_during_build,
        test_memory_source_legacy_migration_and_resumable_rebuild,
        test_memory_source_summary_checkpoints_survive_interruption,
        test_memory_source_jobs_resume_pause_and_skip_deleted_targets,
        test_memory_source_empty_rebuilds_finish_without_model_calls,
        test_memory_source_rebuild_does_not_resurrect_deleted_target,
        test_memory_source_failed_profile_cannot_starve_dossiers,
        test_memory_source_directory_discovery_is_bounded_and_restartable,
        test_memory_source_checkpoints_isolate_revisions_and_cleanup,
        test_memory_source_transitive_manifests_and_reports_withhold_stale_text,
        test_memory_source_publication_and_conversation_deletion_share_lock,
        test_memory_source_sync_failure_does_not_acknowledge_completion,
        test_memory_source_metadata_only_save_preserves_profile,
        test_archived_sources_preserve_compaction_but_invalidate_edit_and_delete,
        test_memory_source_rebuild_completion_rechecks_sources,
        test_project_scope_filters_memory_and_profile_context,
        test_core_profile_rendering_is_injectable,
        test_core_profile_project_scope_matching_is_service_owned,
        test_core_profile_source_material_is_service_owned,
        test_memory_dossier,
        test_core_dossier_formatters_are_injectable,
        test_core_dossier_retrieval_is_injectable,
        test_core_memory_dossier_source_material_is_service_owned,
        test_spinner_and_input_wrapping,
        test_phase_timer_key_ignores_progress_counters,
        test_generated_title,
        test_dropdown_scrolls_without_header,
        test_wall_timeout,
        test_help_about_and_explicit_memory,
        test_help_overlay_closes,
        test_tui_about_opens_overlay,
        test_tui_overlay_highlights_report_labels,
        test_tui_run_uses_independent_terminal_owner_thread,
        test_tui_terminal_interrupt_is_routed_through_owner_events,
        test_tui_owner_loop_checks_input_before_background_events,
        test_tui_terminal_resize_flag_is_drained_by_owner_loop,
        test_fake_openai_stream,
        test_chat_reasoning_payload_and_stream,
        test_model_request_requires_explicit_endpoint_configuration,
        test_unix_socket_model_loading_retries,
        test_unix_socket_connection_reset_retries_while_activating,
        test_unix_socket_connection_reset_retries_while_active,
        test_model_route_config_and_summary_cache,
        test_summary_input_is_bounded_to_declared_worker_context,
        test_summary_context_overflow_retries_with_smaller_prompt,
        test_local_model_catalog_unix_socket_route,
        test_local_model_catalog_task_routes,
        test_explicit_catalog_task_routing,
        test_explicit_task_routes_own_identity_and_parallelism,
        test_invalid_task_catalog_never_uses_legacy_endpoint,
        test_slot_cache_capability_respects_route_gates,
        test_persistent_slot_cache_saves_and_restores_chat_slot,
        test_slot_cache_budget_profile_can_disable_saves,
        test_slot_cache_budget_gc_removes_old_records,
        test_slot_cache_budget_reports_service_owned_gc,
        test_cross_home_action_policy_is_config_driven,
        test_slot_cache_failures_are_nonfatal_cache_misses,
        test_catalog_request_policy_shapes_chat_payload_and_telemetry,
        test_flash_next_temperature_follows_model_card_and_effective_mode,
        test_conversation_reasoning_command_controls_qwen38_presets,
        test_conversation_model_command_selects_named_models,
        test_prepare_chat_messages_compacts_at_catalog_quality_budget,
        test_chat_context_governor_selects_declared_route_profiles,
        test_chat_context_governor_falls_back_without_max_profile,
        test_route_kv_offload_notice_detects_catalog_flag,
        test_tui_kv_notice_blinks_for_three_seconds,
        test_last_call_telemetry_is_content_free,
        test_declared_quantization_reaches_model_selector_and_telemetry,
        test_context_bench_dry_run_uses_governor_without_model_call,
        test_embedding_route_fails_fast_when_model_file_missing,
        test_local_model_status_diagnostic_uses_catalog_route_without_hashing,
        test_worker_route_releases_idle_large_chat_route,
        test_worker_route_defers_when_large_chat_route_is_busy,
        test_worker_route_waits_for_recent_large_chat_grace,
        test_worker_route_releases_idle_declared_exclusive_lane_peer,
        test_worker_route_defers_when_declared_exclusive_lane_peer_is_busy,
        test_chat_route_releases_idle_worker_routes,
        test_chat_route_releases_idle_large_chat_peer,
        test_chat_route_defers_when_large_chat_peer_is_busy,
        test_model_residency_lease_blocks_chat_worker_race,
        test_open_model_response_direct_calls_prepare_residency,
        test_failed_model_socket_stops_before_eviction_and_transport,
        test_working_note_errors_reuse_original_diagnostic,
        test_model_service_status_and_stop_use_motoko_model_helper,
        test_summary_reductions_fan_out_across_worker_routes,
        test_sources_fallback_lists_attached_topic_context,
        test_answer_grounding_audit_sources,
        test_named_file_query_boosts_matching_path,
        test_retrieval_debug_explains_scores,
        test_named_logbook_recent_query_uses_latest_org_sections,
        test_source_code_locator_prioritizes_implementation_chunks,
        test_named_logbook_recent_query_keeps_nonconsecutive_latest_dates,
        test_named_temporal_query_ignores_other_dated_org_files,
        test_live_index_retrieval_uses_service_boundary,
        test_render_context_with_sources_uses_live_retrieval_service,
        test_temporal_retrieval_finds_latest_org_dates_without_evidence_store,
        test_hierarchical_evidence_store_retrieves_org_day_and_terms,
        test_span_selection_uses_embedding_and_rerank_routes,
        test_study_focus_recent_is_parsed_and_bounded,
        test_index_plan,
        test_nix_managed_allowdirs_message,
        test_cwd_learning_plan_and_existing_index,
        test_unfinished_work_notice_can_scope_to_current_directory,
        test_tui_startup_hides_unfinished_work_from_other_project_roots,
        test_tui_constructor_defers_cwd_index_planning,
        test_permissions_config,
        test_identity_config,
        test_context_package_builds_sources_and_plan,
        test_system_prompt_uses_context_package_for_plan,
        test_prompt_context_resyncs_attached_index_to_newer_completed_index,
        test_prompt_context_recovers_when_attached_index_snapshot_was_cleaned_up,
        test_sources_fallback_resyncs_attached_index_to_latest,
        test_sync_attached_context_refreshes_topic_and_dossier_metadata,
        test_prompt_context_filters_attached_artifacts_to_current_project,
        test_project_scope_filters_topic_reuse_before_attachment,
        test_assistant_color_config,
        test_index_change_summary_reports_source_lifecycle_decisions,
        test_source_lifecycle_report_blocks_changed_sources,
        test_source_lifecycle_cleanup_allows_reprocessed_changed_sources,
        test_artifact_lifecycle_family_specs_are_service_owned,
        test_conversation_artifact_cleanup_report_is_service_owned,
        test_index_storage_scan_record_is_service_owned,
        test_index_storage_orphan_chunk_files_is_service_owned,
        test_index_storage_scan_records_orchestrates_indexes_and_partials,
        test_index_storage_cleanup_sections_are_service_owned,
        test_index_storage_audit_orchestration_is_service_owned,
        test_source_lifecycle_report_service_owns_apply_decision,
        test_index_snapshot_deletion_honors_cancellation_inside_artifact_loop,
        test_source_lifecycle_report_from_index_owns_orchestration,
        test_source_lifecycle_storage_plan_summary_from_index_is_service_owned,
        test_source_lifecycle_storage_plan_summaries_from_indexes_are_service_owned,
        test_source_lifecycle_apply_deletes_only_safe_superseded_derived_artifacts,
        test_report_highlighting_is_render_only,
        test_tui_role_markers_working_and_worked_line,
        test_tui_alt_backspace_deletes_previous_word,
        test_tui_bottom_status_omits_chat_phase_and_spinner,
        test_tui_vector_status_reports_stale_progress,
        test_tui_catalog_status_distinguishes_metadata_and_deep_refresh,
        test_vector_progress_phase_is_content_free_and_finalizing,
        test_safe_vector_progress_row_core_is_content_free_and_stale_aware,
        test_vector_progress_timing_core_uses_checkpoint_elapsed_and_session_eta,
        test_status_reports_safe_vector_progress_jobs,
        test_tui_append_renderer_keeps_transcript_in_scrollback,
        test_tui_active_answer_streams_stable_lines_to_scrollback,
        test_tui_seed_messages_renders_full_saved_history_without_redundant_banner,
        test_tui_resume_without_id_uses_dropdown_instead_of_terminal_prompt,
        test_resume_picker_reaches_all_conversations_and_filters_full_titles,
        test_tui_fork_switches_only_after_publication_and_leaves_queued_work_in_parent,
        test_tui_resume_resets_render_state_for_scrollback,
        test_conversation_delete_removes_owned_derived_artifacts,
        test_memory_rows_without_conversation_is_service_owned,
        test_list_conversations_omits_empty_chats_but_keeps_queued_prompts,
        test_record_user_turn_for_answer_saves_before_assistant_reply,
        test_line_mode_chat_retries_a_durable_user_turn_after_model_failure,
        test_tui_report_commands_do_not_persist_system_output,
        test_tui_report_command_does_not_block_render_thread,
        test_tui_event_drain_is_bounded_and_coalesces_progress,
        test_tui_input_batching_and_display_cache_skip_hot_work,
        test_tui_latency_probe_command_contract,
        test_tui_input_echo_does_not_drop_transcript_work,
        test_tui_input_preempts_automatic_study,
        test_tui_owner_loop_paints_input_before_background_events,
        test_background_study_uses_subprocess_for_evidence_refresh,
        test_tui_prompt_is_saved_before_context_preparation,
        test_tui_queued_prompt_is_durable_and_history_seeded,
        test_tui_stop_during_preparing_cancels_before_model_call,
        test_tui_clear_queue_discards_pending_prompts,
        test_tui_blocking_command_records_foreground_job,
        test_cli_heavy_commands_pass_cancel_events,
        test_tui_stop_interrupts_without_closing_buffered_io,
        test_tui_ctrl_c_stops_active_answer_without_exiting,
        test_response_feedback_is_private_and_does_not_pollute_conversation,
        test_feedback_command_request_records_private_feedback,
        test_feedback_targets_last_assistant_and_prior_user_when_new_prompt_is_pending,
        test_tui_feedback_plain_command_is_not_queued_during_active_work,
        test_feedback_eval_exports_private_retrieval_fixtures,
        test_retrieval_eval_replays_private_feedback_fixtures,
        test_retrieval_preview_shows_context_without_model_call,
        test_core_retrieval_sufficiency_planner_selects_bounded_extra_pass,
        test_retrieval_service_builds_sufficiency_expansion,
        test_retrieval_service_passes_cancel_event_to_topic_and_dossier_callbacks,
        test_retrieval_service_preserves_legacy_topic_and_dossier_callbacks_with_cancel_event,
        test_retrieval_service_attached_context_honors_pre_cancelled_event,
        test_prompt_context_runs_bounded_retrieval_sufficiency_pass,
        test_index_storage_audit_reports_duplicates_and_cleanup_plan,
        test_index_storage_core_builds_duplicate_and_summary_report,
        test_index_storage_audit_honors_cancel_event,
        test_index_cleanup_removes_stale_superseded_snapshots_after_materializing_latest,
        test_vector_plan_reports_storage_and_readiness_gates,
        test_vector_plan_core_builds_rows_and_readiness_gates,
        test_vector_query_core_scores_and_dedupes_rows,
        test_embedding_vector_row_core_preserves_evidence_and_reuse_rules,
        test_embedding_vector_progress_core_identity_and_matching,
        test_embedding_vector_route_identity_core_normalizes_catalog_fields,
        test_collect_embedding_vector_candidates_core_filters_and_checks_cancel,
        test_embedding_vector_reuse_state_core_prefers_checkpoint_rows,
        test_embedding_completed_vector_rows_core_preserves_candidate_order,
        test_embedding_vector_progress_record_core_shapes_resume_checkpoint,
        test_embedding_vector_store_record_core_shapes_provenance_and_reuse,
        test_embedding_vector_batch_and_reuse_helpers_are_core_owned,
        test_embedding_refresh_mode_core_labels_reuse_and_rebuild,
        test_embedding_vector_checkpoint_rows_core_filters_candidates,
        test_embedding_vector_rows_by_id_core_ignores_invalid_rows,
        test_vector_build_and_query_lexical_baseline,
        test_embedding_vector_store_uses_catalog_route,
        test_vector_refresh_model_residency_defer_is_retryable,
        test_embedding_vector_store_splits_long_chunks_with_parent_mapping,
        test_embedding_context_byte_safety_and_migration,
        test_embedding_http_overflow_keeps_checkpoint_without_parallel_retry,
        test_embedding_safety_split_retains_selected_unicode,
        test_model_errors_have_private_diagnostics_and_red_scrollback,
        test_embedding_vector_store_parallelizes_batches,
        test_embedding_parallelism_allows_32_cap,
        test_retrieval_vector_query_uses_short_worker_timeouts,
        test_embedding_vector_store_stale_when_route_model_changes,
        test_vector_doctor_reports_embedding_parallelism_without_private_rows,
        test_embedding_vector_store_resumes_saved_progress,
        test_background_study_pauses_when_vector_refresh_pauses,
        test_embedding_vector_store_reuses_unchanged_rows_across_index_refresh,
        test_diagnose_safe_redacts_private_progress_metadata,
        test_catalog_diagnose_is_content_free,
        test_index_artifact_warnings_resolve_duplicates_without_per_chunk_scan,
        test_embedding_vector_store_falls_back_from_excess_parallelism,
        test_vector_query_can_use_catalog_reranker_route,
        test_normal_retrieval_uses_embedding_rerank_by_default,
        test_vector_refresh_report_shows_refresh_mode_and_cause,
        test_evidence_refresh_report_shows_refresh_mode_and_cause,
        test_index_limits,
        test_index_progress_state,
        test_index_progress_eta_tracks_model_timing,
        test_summary_block_estimates_expand_progress_total,
        test_list_indexes_ignores_progress_files,
        test_superseded_partials_do_not_look_unfinished,
        test_context_catalog_prefers_latest_index_per_family,
        test_prompt_context_uses_current_catalog_not_stale_catalog_file,
        test_status_uses_current_catalog_even_without_persisted_catalog,
        test_context_catalog_reports_current_evidence_and_vector_artifacts,
        test_context_catalog_uses_artifact_sidecars_without_deep_freshness,
        test_deep_context_catalog_reports_fresh_artifacts,
        test_attached_artifact_fields_use_persisted_deep_catalog,
        test_context_catalog_metadata_omits_artifact_audit,
        test_context_catalog_staleness_defers_content_hashes,
        test_artifact_dependency_counts_use_catalog_sidecars,
        test_background_study_refreshes_metadata_catalog_in_subprocess_by_default,
        test_background_catalog_helper_failure_does_not_build_inprocess,
        test_manual_background_study_keeps_deep_catalog_refresh,
        test_background_study_reuses_recent_metadata_catalog,
        test_background_study_refreshes_recent_catalog_after_deferred_change,
        test_context_catalog_helper_waits_without_pipe_catalog_polling,
        test_status_refreshes_attached_index_artifact_metadata,
        test_context_catalog_reports_current_memory_and_profile_freshness,
        test_index_resume_after_model_timeout,
        test_index_model_residency_defer_is_resumable_not_failed,
        test_index_pause_resume_rescans_new_files_without_overwriting_chunks,
        test_summarize_blocks_cancel_event_raises_work_paused,
        test_topic_chunk_ranking_honors_cancel_event,
        test_attached_topic_retrieval_honors_cancel_event,
        test_topic_dossier_passes_cancel_event_to_chunk_ranking,
        test_memory_dossier_honors_cancel_event_before_ranking,
        test_memory_dossier_passes_cancel_event_to_retrieval_ranking,
        test_attached_dossier_retrieval_honors_cancel_event,
        test_recent_conversation_ranking_honors_cancel_event,
        test_profile_source_material_honors_cancel_event,
        test_profile_refresh_passes_cancel_event_to_source_material,
        test_index_cancel_event_writes_paused_partial,
        test_vector_build_cancel_event_stops_before_work,
        test_tui_stop_requests_report_job_cancel,
        test_tui_stop_requests_background_study_cancel,
        test_background_study_loop_registers_cancel_event,
        test_report_query_commands_pass_cancel_events,
        test_report_query_helpers_stop_when_pre_cancelled,
        test_org_task_signals_drive_retrieval,
        test_index_health_reports_new_files,
        test_index_signal_enrichment_upgrades_legacy_index,
        test_empty_org_signal_upgrade_converges,
        test_index_repair_regenerates_failed_chunk_artifacts,
        test_background_study_repairs_quality_failure,
        test_index_signal_enrichment_skips_active_index,
        test_repo_context_item,
        test_retrieval_service_renders_attached_context_without_generic_callback,
        test_blocking_profile_refresh_passes_cancel_event,
        test_cwd_indexing_ignores_light_study_done,
        test_study_done_does_not_sync_attached_indexes_in_tui_event_path,
        test_cwd_index_done_attaches_index_without_tui_catalog_refresh,
        test_color_survives_quiet_index_redirect,
        test_live_command_request_metadata,
        test_procedural_skills_are_realm_local_and_retrievable,
        test_builtin_source_scoped_temporal_skill_is_available,
        test_procedural_skills_are_included_in_prompt_and_sources,
        test_procedural_skill_commands,
        test_skill_lifecycle_records_usage_and_archive_restore,
        test_skill_lifecycle_commands_are_realm_local,
        test_motoko_codebase_context_and_commands_are_deterministic,
        test_disabled_codebase_context_never_runs_lookup,
        test_code_query_report_command_honors_cancel_event,
        test_self_improvement_eval_checks_codebase_skill_and_scanner,
        test_skill_scan_reports_script_risks,
        test_skill_curator_core_builds_review_first_candidates,
        test_skill_curator_core_formats_report_without_private_feedback,
        test_worker_model_eval_fixtures_are_core_owned,
        test_skill_curator_creates_feedback_patch_suggestion,
        test_skill_curator_creates_loaded_skill_patch_suggestion,
        test_skill_curator_creates_support_file_plan_for_large_skill,
        test_skill_curator_creates_consolidation_support_suggestion,
        test_skill_curator_creates_stale_unused_archive_review_suggestion,
    ]
    for test in tests:
        test(m)
    print(f"{len(tests)} motoko regression tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
