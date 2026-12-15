#!/usr/bin/env python3
"""Personal profile integration using isolated synthetic state and model stubs."""
from __future__ import annotations

import copy
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from motoko_core import conversation_runtime as runtime
from motoko_core.episodic_history import current_history_rows, delete_history, load_history_snapshot
from motoko_core.history_search import RecallBudget, maintain_history_search


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = patch.dict(os.environ, {
            "MOTOKO_STATE_HOME": self.temp.name + "/state",
            "MOTOKO_CONFIG_HOME": self.temp.name + "/config",
            "MOTOKO_BACKGROUND_PROFILE": "0", "MOTOKO_TUI": "0",
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        loader = importlib.machinery.SourceFileLoader("motoko_personal_fixture", str(ROOT / "motoko"))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        self.m = importlib.util.module_from_spec(spec)
        loader.exec_module(self.m)
        self.conv = self.m.new_conversation("Synthetic personal fixture")
        self.conv["messages"] = [{"role": "user", "content": "Orion said the lantern meeting was cancelled.",
                                  "created": "2026-02-01T10:00:00+00:00"}]
        self.m.save_conversation(self.conv)

    def on(self):
        self.m.recall_command_text(self.conv, "on")
        self.m.recall_command_text(self.conv, "mode planner")
        maintain_history_search(self.m.conversation_path(self.conv["id"]))

    def test_general_default_and_explicit_legacy(self):
        self.assertTrue(runtime.enabled(self.conv))
        self.on()
        self.assertTrue(runtime.enabled(load_history_snapshot(self.m.conversation_path(self.conv["id"]))))
        self.assertEqual(runtime.selected_conversation_ids(self.conv), [self.conv["id"]])
        self.m.recall_command_text(self.conv, "off")
        self.assertFalse(runtime.enabled(self.conv))

    def test_explicit_sources_require_exact_existing_archive(self):
        self.on()
        with self.assertRaises(ValueError):
            self.m.recall_command_text(self.conv, "sources ../../secret")
        other = self.m.new_conversation("Other synthetic archive")
        other["messages"] = [{"role": "user", "content": "Independent synthetic source."}]
        self.m.save_conversation(other)
        self.m.recall_command_text(self.conv, "sources " + other["id"])
        search = runtime.make_search(self.conv, self.m.conversations_dir())
        token = search.scope_token()
        self.m.recall_command_text(self.conv, "sources")
        with self.assertRaises(RuntimeError):
            search.verify(token)
        delete_history(self.m.conversation_path(other["id"]))
        with self.assertRaises(ValueError):
            self.m.recall_command_text(self.conv, "sources " + other["id"])

    def test_fresh_window_keeps_raw_evidence_and_reviewed_note(self):
        self.on()
        search = runtime.make_search(self.conv, self.m.conversations_dir())
        row = search.read(self.conv["id"], self.conv["messages"][0]["message_id"])
        payload = {"kind": "user_statement", "text": "The user reported cancellation.", "sources": [row]}
        self.m.recall_command_text(self.conv, "note " + json.dumps(payload))
        notes = copy.deepcopy(self.conv["working_notes"])
        self.conv["messages"].extend({"role": "assistant", "content": "Synthetic discussion " + str(i)} for i in range(15))
        self.m.save_conversation(self.conv)
        before = self.conv["context_window"]["current_window_id"]
        with patch.object(self.m, "call_model", side_effect=AssertionError("fresh rollover made a model call")):
            self.m.recall_command_text(self.conv, "fresh")
        self.assertEqual(len(self.conv["messages"]), 8)
        self.assertNotEqual(before, self.conv["context_window"]["current_window_id"])
        self.assertEqual(self.conv["working_notes"], notes)
        self.assertEqual(len(current_history_rows(self.m.conversation_path(self.conv["id"]))), 16)
        self.assertEqual(self.conv["summary"], "")

    def test_personal_base_context_avoids_implicit_sources_and_code_policy(self):
        self.on()
        forbidden = ["render_recent_conversations_with_sources", "render_skills_with_sources",
                     "render_motoko_codebase_context", "prompt_context_catalog", "retrieval_sufficiency_expansion",
                     "ranked_topics_for_query", "ranked_dossiers_for_query", "best_relevant_index",
                     "sync_attached_indexes_to_latest", "render_memories_with_sources", "render_profile_with_sources",
                     "load_index", "load_topic", "load_dossier"]
        self.conv["context_items"] = [{"kind": "dossier", "id": "unselected-derived-state"}]
        with __import__("contextlib").ExitStack() as stack:
            for name in forbidden:
                stack.enter_context(patch.object(self.m, name, side_effect=AssertionError(name)))
            package, values = self.m.build_prompt_context_package(self.conv, "What did Orion say?")
            messages, sources = self.m.build_messages(self.conv, "What did Orion say?")
        self.assertIn("explicitly selected sources", messages[0]["content"])
        self.assertIn("bounded evidence services", values["context_text"])
        self.assertEqual(values["recent_text"], "")
        self.assertEqual(values["codebase_text"], "")
        self.assertIn("Fallible navigation hint", values["summary_text"])
        self.assertEqual(self.m.project_scope_for_request(self.conv)["roots"], [])
        self.assertIsNone(self.m.maybe_attach_relevant_existing_dossier(self.conv, "Orion"))
        self.assertIsNone(self.m.maybe_attach_relevant_existing_topic(self.conv, "Orion"))

    def test_preparation_packs_actual_history_and_inspectable_plan(self):
        self.on()
        calls = []
        def model(**kwargs):
            calls.append(kwargs)
            return {"decision": "need_more_context", "queries": [{"query": "lantern cancelled", "scope": "current_conversation"}]} if len(calls) == 1 else {"decision": "sufficient", "queries": []}
        governor = {"prompt_tokens_estimate": 100, "prompt_budget_tokens": 10000}
        with patch.object(self.m, "recall_model_call", side_effect=model):
            messages, sources, diagnostics = self.m.prepare_conversation_chat_context(self.conv,
                "What happened to that meeting?", [{"role": "system", "content": "Fixture instructions"}], [],
                governor=governor, chat_model="fixture")
        self.assertEqual(len(calls), 2)
        self.assertIn("lantern meeting was cancelled", messages[0]["content"])
        self.assertTrue(any(row.get("message_id") for row in sources))
        report = self.m.format_sources(sources)
        self.assertIn("raw history", report)
        self.assertIn("characters", report)
        self.assertIn("conversation recall", report)
        self.assertNotIn("lantern", report)
        self.assertEqual(diagnostics["status"], "sufficient")
        plan = json.loads(self.m.recall_command_text(self.conv, "plan"))
        self.assertEqual(len(plan["plan"]), 2)
        persisted = json.dumps(self.conv.get("recall_diagnostics"))
        self.assertNotIn("lantern", persisted)

    def test_preview_never_calls_a_model(self):
        self.on()
        with patch.object(self.m, "call_model", side_effect=AssertionError("preview called model")):
            result = json.loads(self.m.recall_command_text(self.conv, "preview lantern cancelled"))
        self.assertEqual(result["diagnostics"]["model_calls"], 0)
        self.assertIn("lantern", result["text"])

    def test_chat_clock_refreshes_after_preparation_and_preserves_message_dates(self):
        self.conv["messages"].extend([
            {"role": "assistant", "content": "A synthetic answer.", "created": "2026-02-01T11:00:00Z"},
            {"role": "user", "content": "What time is it?", "created": "2026-09-26T10:06:00Z"},
        ])
        original = copy.deepcopy(self.conv["messages"])
        route = {"model": "fixture", "route": "fixture", "catalog_route": "fixture"}
        governor = {"prompt_budget_tokens": 100000, "prompt_tokens_estimate": 100}
        phases = []
        def prepare(_conv, _query, messages, sources, **kwargs):
            phases.append("preparation")
            return messages, sources, {}
        def clock():
            phases.append("clock")
            return "Current date and time: 2026-09-26T10:07:00+00:00"
        with patch.object(self.m, "select_chat_route", return_value=(route, governor)), \
                patch.object(self.m, "prepare_conversation_chat_context", side_effect=prepare), \
                patch("motoko_core.conversation_time.clock_context", side_effect=clock):
            first, _, _ = self.m.prepare_chat_messages(self.conv, "What time is it?", chat_model="fixture")
            second, _, _ = self.m.prepare_chat_messages(self.conv, "What time is it?", chat_model="fixture")
        self.assertEqual(phases, ["preparation", "clock", "preparation", "clock"])
        self.assertIn("2026-09-26T10:07:00+00:00", first[0]["content"])
        self.assertIn("Latest user message: 2026-09-26T10:06:00+00:00", first[0]["content"])
        self.assertIn("Previous user message: 2026-02-01T10:00:00+00:00", first[0]["content"])
        self.assertIn("Latest assistant message: 2026-02-01T11:00:00+00:00", first[0]["content"])
        self.assertEqual(self.conv["messages"], original)

    def test_clock_offsets_and_unknown_event_times(self):
        import datetime as dt
        from motoko_core.conversation_time import clock_context, message_time_context
        at = dt.datetime(2026, 9, 27, 1, 5, tzinfo=dt.timezone(dt.timedelta(hours=2)))
        context = clock_context(at)
        self.assertIn("2026-09-27T01:05:00+02:00", context)
        self.assertIn("2026-09-26T23:05:00+00:00", context)
        messages = [{"role": "assistant", "created": "not a timestamp", "archived_at": "2026-09-26T10:00:00Z"},
                    {"role": "user", "created": "2023-02-01T09:00:00"},
                    {"role": "user", "recorded_at": "2026-09-26T11:00:00Z"}]
        context = message_time_context(messages)
        self.assertIn("Latest user message: unknown", context)
        self.assertIn("Previous user message: unknown (timestamp has no timezone)", context)
        self.assertIn("Latest assistant message: unknown", context)
        self.assertNotIn("2026-09-26", context)

    def test_dated_chat_passes_strict_endpoint_in_both_response_modes(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        received = []
        class StrictEndpoint(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append(payload)
                # Mirrors strict OpenAI-compatible message validation. In
                # particular, dates and new local metadata are not API fields.
                allowed = {"role", "content", "name", "tool_call_id", "tool_calls", "reasoning_content"}
                if any(set(row) - allowed for row in payload["messages"]):
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"error":{"message":"unsupported message fields"}}')
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\ndata: [DONE]\n\n'
                    if payload["stream"] else b'{"choices":[{"message":{"content":"OK"}}]}')

        server = ThreadingHTTPServer(("127.0.0.1", 0), StrictEndpoint)
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        worker.start()
        try:
            route = {"model": "fixture", "route": "chat", "ctx_size": 32768,
                     "endpoint": f"http://127.0.0.1:{server.server_port}/v1/chat/completions"}
            governor = {"prompt_budget_tokens": 24576, "prompt_tokens_estimate": 500}
            self.conv["messages"].append({"role": "user", "content": "What did today mean in that message?",
                "created": "2026-10-07T14:05:00Z", "future_local_metadata": "not an API field"})
            original = copy.deepcopy(self.conv)
            with patch.object(self.m, "select_chat_route", return_value=(route, governor)), \
                    patch.object(self.m, "model_route_for_request", return_value=(route, governor)), \
                    patch.object(self.m, "prepare_conversation_chat_context",
                        side_effect=lambda c, q, messages, sources, **kw: (messages, sources, {})):
                messages, _, _ = self.m.prepare_chat_messages(self.conv, "What did today mean?", chat_model="fixture")
                for streaming in (False, True):
                    self.assertEqual(self.m.call_model(messages, stream=streaming, echo=False), "OK")
            self.assertEqual(self.conv, original)
            self.assertEqual(len(received), 2)
            for request in received:
                prompt = request["messages"][0]["content"]
                self.assertIn("Turn 1 (user): 2026-02-01T10:00:00+00:00", prompt)
                self.assertIn("Turn 2 (user): 2026-10-07T14:05:00+00:00", prompt)
                self.assertIn("Current date and time from the host clock", prompt)
                self.assertIn("against that message's time", prompt)
                self.assertEqual(request["messages"][1:], [
                    {"role": row["role"], "content": row["content"]} for row in original["messages"]])
        finally:
            server.shutdown()
            server.server_close()
            worker.join()

    def test_timeline_matches_selected_suffix_and_unknown_times_stay_unknown(self):
        self.conv["messages"].extend([
            {"role": "assistant", "content": "Earlier answer", "created": "2026-03-01T12:00:00+02:00"},
            {"role": "user", "content": "Undated question", "created": "2026-04-01T12:00:00",
             "archived_at": "2026-10-07T14:05:00Z"},
        ])
        config = dict(self.m.conversation_recall_config(), current_messages=2)
        with patch.object(self.m, "conversation_recall_config", return_value=config):
            messages, _ = self.m.build_messages(self.conv, "Undated question")
        prompt = messages[0]["content"]
        self.assertIn("Turn 1 (assistant): 2026-03-01T12:00:00+02:00", prompt)
        self.assertIn("Turn 2 (user): unknown (timestamp has no timezone)", prompt)
        self.assertNotIn("Turn 3", prompt)
        self.assertNotIn("2026-10-07", prompt)
        self.assertNotIn("Turn 1 (user)", prompt)

    def test_wire_projection_preserves_protocol_content_without_local_metadata(self):
        from motoko_core.model_io import chat_completion_payload
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Synthetic image question"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,synthetic"}}],
                "created": "2026-10-07T14:05:00Z", "_image_tokens": 123, "parts_schema": "local"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "fixture", "type": "function",
                "function": {"name": "example", "arguments": "{}"}}]},
            {"role": "tool", "content": "Synthetic result", "tool_call_id": "fixture", "name": "example"},
        ]
        original = copy.deepcopy(messages)
        payload = chat_completion_payload({"model": "fixture"}, messages, temperature=.1, stream=True)
        self.assertEqual(payload["messages"][0], {"role": "user", "content": messages[0]["content"]})
        self.assertEqual(payload["messages"][1:], messages[1:])
        self.assertEqual(messages, original)

    def test_message_field_rejection_is_actionable_without_private_body(self):
        from motoko_core.observability import concise_error, error_log_detail
        detail = ('model request failed: model endpoint returned HTTP 400: '
                  '{"error":{"message":"unsupported message fields; PRIVATE_TEXT"}}')
        for result in (concise_error(detail), error_log_detail(detail)):
            self.assertIn("rejected unsupported message fields", result)
            self.assertNotIn("PRIVATE_TEXT", result)
        self.assertIn("HTTP status: 400", error_log_detail(detail))
        self.assertEqual(concise_error(concise_error(detail)), concise_error(detail))

    def test_semantic_history_is_explicit_persistent_and_uses_visible_resumable_heavy_work(self):
        self.on()
        route = {"route": "synthetic-embedding", "model": "fixture", "embedding_dimensions": 2}
        with patch.object(self.m, "embedding_route_info", side_effect=AssertionError("default used embeddings")):
            self.assertIsNone(self.m.conversation_history_candidates(self.conv))
            self.assertEqual(self.m.maintain_conversation_history_embeddings(self.conv)["status"], "disabled")
        self.m.recall_command_text(self.conv, "semantic on")
        self.assertTrue(load_history_snapshot(self.m.conversation_path(self.conv["id"]))["recall_semantic_history"])
        phases = []
        with patch.object(self.m, "embedding_route_info", return_value=route), \
                patch.object(self.m, "embed_texts", return_value=([[1., 0.]], route)) as embed:
            result = self.m.maintain_conversation_history_embeddings(self.conv,
                heavy_phase=lambda: phases.append("bg-heavy"))
            self.assertTrue(result["complete"])
            self.assertEqual(phases, ["bg-heavy"])
            self.assertEqual(embed.call_count, 1)
            self.m.maintain_conversation_history_embeddings(self.conv)
            self.assertEqual(embed.call_count, 1)
            # Inspection stays model-free even when semantic recall is enabled.
            self.m.recall_command_text(self.conv, "preview lantern")
            self.assertEqual(embed.call_count, 1)
            plan = [{"decision": "need_more_context", "queries": [{"query": "appointment", "scope": "current_conversation"}]},
                    {"decision": "sufficient", "queries": []}]
            with patch.object(self.m, "recall_model_call", side_effect=plan):
                messages, sources, diagnostics = self.m.prepare_conversation_chat_context(self.conv,
                    "What about the appointment?", [{"role": "system", "content": "Fixture instructions"}], [],
                    governor={"prompt_tokens_estimate": 100, "prompt_budget_tokens": 10000}, chat_model="fixture")
            self.assertIn("lantern meeting was cancelled", messages[0]["content"])
            self.assertTrue(any(row.get("message_id") for row in sources))
            self.assertEqual(embed.call_count, 2)
        self.m.recall_command_text(self.conv, "semantic off")
        self.assertIsNone(self.m.conversation_history_candidates(self.conv))

    def test_semantic_heavy_pause_and_source_selection_are_preserved(self):
        self.on()
        other = self.m.new_conversation("Unselected synthetic archive")
        other["messages"] = [{"role": "user", "content": "Private unselected fixture."}]
        self.m.save_conversation(other)
        self.m.recall_command_text(self.conv, "semantic on")
        route = {"route": "synthetic-embedding", "model": "fixture", "embedding_dimensions": 2}
        with patch.object(self.m, "embedding_route_info", return_value=route), \
                patch.object(self.m, "embed_texts", return_value=([[1., 0.]], route)) as embed:
            def pause():
                raise self.m.WorkPaused("synthetic pause")
            with self.assertRaises(self.m.WorkPaused):
                self.m.maintain_conversation_history_embeddings(self.conv, heavy_phase=pause)
            embed.assert_not_called()
            self.assertTrue(self.m.maintain_conversation_history_embeddings(self.conv)["complete"])
        from motoko_core.episodic_history import history_read_connection
        with history_read_connection(self.m.conversation_path(other["id"])) as db:
            self.assertIsNone(db.execute("SELECT 1 FROM sqlite_master WHERE name='history_vectors'").fetchone())

    def test_live_explicit_file_is_reread_and_revoked_file_is_withheld(self):
        self.on()
        path = pathlib.Path(self.temp.name) / "explicit.txt"
        path.write_text("Current synthetic wording.")
        self.m.add_allowed_dir(self.temp.name)
        self.conv["context_items"] = [{"kind": "file", "path": str(path), "content": "Obsolete cached wording."}]
        from motoko_core.history_search import RecallBudget
        services = self.m.make_conversation_evidence_services(self.conv, RecallBudget())
        rows = services.search("documents", "What does the attached file say?", RecallBudget())
        text = "\n".join(row.text for row in rows)
        self.assertIn("Current synthetic wording", text)
        self.assertNotIn("Obsolete cached", text)
        with patch.object(self.m, "require_allowed", side_effect=SystemExit("synthetic revoked")):
            rows = services.search("documents", "What does the attached file say?", RecallBudget())
        self.assertFalse(rows)

    def test_base_watch_rejects_file_edit_and_allowlist_change_during_answer(self):
        self.on()
        path = pathlib.Path(self.temp.name) / "selected.txt"
        path.write_text("Initial synthetic wording.")
        self.m.add_allowed_dir(self.temp.name)
        self.conv["context_items"] = [{"kind": "file", "path": str(path)}]
        watch = runtime.make_base_watch(self.conv, config_directory=self.m.config_path().parent,
                                       source_permitted=self.m.source_reads_permitted)
        runtime.remember_answer_watch(self.conv, watch)
        guard = runtime.answer_guard(self.conv, [], self.m.conversations_dir())
        path.write_text("Changed synthetic wording.")
        with self.assertRaises(runtime.ConversationSourceChanged):
            guard(force=True)
        watch = runtime.make_base_watch(self.conv, config_directory=self.m.config_path().parent,
                                       source_permitted=self.m.source_reads_permitted)
        self.m.allowdirs_path().write_text("")
        with self.assertRaises(runtime.ConversationSourceChanged):
            runtime.check_answer_watch(watch)

    def test_base_watch_detects_permission_change_during_selection(self):
        self.on()
        path = pathlib.Path(self.temp.name) / "selection.txt"
        path.write_text("Synthetic file.")
        self.conv["context_items"] = [{"kind": "file", "path": str(path)}]
        def permission_changed(path):
            self.m.allowdirs_path().write_text(str(path.parent))
            return False
        with self.assertRaises(runtime.ConversationSourceChanged):
            runtime.make_base_watch(self.conv, config_directory=self.m.config_path().parent,
                                    source_permitted=permission_changed)

    def test_line_stream_callback_preserves_only_visible_content(self):
        content = []
        stream = object()
        lines = [b'data: {"choices":[{"delta":{"reasoning_content":"hidden"}}]}',
                 b'data: {"choices":[{"delta":{"content":"Visible synthetic text"}}]}',
                 b'data: [DONE]']
        with patch.object(self.m, "iter_cancelable_response_lines", return_value=iter(lines)):
            result = self.m.read_streaming_response(stream, echo=False, on_content=content.append)
        self.assertEqual(content, ["Visible synthetic text"])
        self.assertEqual(result, "Visible synthetic text")

    def test_profile_command_runs_as_foreground_work(self):
        request = self.m.shared_command_request("/recall preview lantern", self.conv)
        self.assertEqual(request.kind, self.m.COMMAND_KIND_FOREGROUND_JOB)
        self.assertTrue(request.blocks)

    def test_second_process_revocation_invalidates_stale_profile(self):
        self.on()
        search = runtime.make_search(self.conv, self.m.conversations_dir())
        other_process = load_history_snapshot(self.m.conversation_path(self.conv["id"]))
        other_process["context_profile"] = "default"
        self.m.save_conversation(other_process)
        with self.assertRaisesRegex(RuntimeError, "reload-required"):
            search.scope_token()

    def test_queued_draft_survives_second_process_revocation_without_ui_failure(self):
        self.on()
        ui = self.m.MotokoTui(self.conv)
        ui.generating = True
        other_process = load_history_snapshot(self.m.conversation_path(self.conv["id"]))
        other_process["context_profile"] = "default"
        self.m.save_conversation(other_process)
        ui.queue_prompt("Preserve this synthetic draft", "queued")
        self.assertEqual(ui.input_buffer, "Preserve this synthetic draft")
        self.assertTrue(ui.cancel_event.is_set())
        self.assertFalse(ui.pending_prompts)
        self.assertEqual(load_history_snapshot(self.m.conversation_path(self.conv["id"]))["context_profile"], "default")

    def test_answer_guard_allows_queue_save_but_rejects_source_correction(self):
        self.on()
        search = runtime.make_search(self.conv, self.m.conversations_dir())
        row = search.read(self.conv["id"], self.conv["messages"][0]["message_id"])
        guard = runtime.answer_guard(self.conv, [dict(row, kind="history-span")], self.m.conversations_dir())
        self.conv["queued_prompts"] = [{"content": "next synthetic question"}]
        self.m.save_conversation(self.conv)
        guard(force=True)
        self.conv["messages"][0]["content"] = "Corrected: the lantern meeting happened."
        self.m.save_conversation(self.conv)
        with self.assertRaises(runtime.ConversationSourceChanged):
            guard(force=True)

    def test_answer_guard_checks_full_retrieval_notes_and_shared_draft_dependencies(self):
        from motoko_core.context_limits import (MAX_RECALL_RESULTS, MAX_WORKING_NOTES,
            MAX_WORKING_NOTE_SOURCES, MAX_WORKING_DRAFTS, MAX_WORKING_DEPENDENCIES,
            MAX_HISTORY_RECEIPTS, source_verification_limits)
        from motoko_core.history_search import HistorySearch
        note_refs = MAX_WORKING_NOTES * MAX_WORKING_NOTE_SOURCES
        unique = MAX_RECALL_RESULTS + note_refs + MAX_WORKING_DEPENDENCIES
        self.conv["messages"] = [{"role": "user", "content": f"Synthetic receipt source {i}."}
                                 for i in range(unique)]
        self.m.save_conversation(self.conv)
        search = runtime.make_search(self.conv, self.m.conversations_dir())
        budget = RecallBudget(max_queries=unique, max_results=unique, max_seconds=30, max_vm_steps=4000000)
        refs = [search.read(self.conv["id"], row["message_id"], budget=budget) for row in self.conv["messages"]]
        sources = [dict(row, kind="history-span") for row in refs[:MAX_RECALL_RESULTS]]
        for i in range(MAX_RECALL_RESULTS, MAX_RECALL_RESULTS + note_refs, MAX_WORKING_NOTE_SOURCES):
            sources.append({"kind": "working-note", "source_refs": refs[i:i + MAX_WORKING_NOTE_SOURCES]})
        sources.extend({"kind": "working-draft", "source_refs": refs[-MAX_WORKING_DEPENDENCIES:]}
                       for _ in range(MAX_WORKING_DRAFTS))
        self.assertEqual(sum(1 if row["kind"] == "history-span" else len(row["source_refs"])
                             for row in sources), MAX_HISTORY_RECEIPTS)
        original_read = HistorySearch._read
        reads = []
        def counted(service, cid, mid, current_budget, **kwargs):
            reads.append(mid)
            self.assertEqual(current_budget.max_queries, 0)
            self.assertEqual(current_budget.max_source_bytes, source_verification_limits()["max_source_bytes"])
            return original_read(service, cid, mid, current_budget, **kwargs)
        with patch.object(HistorySearch, "_read", counted):
            guard = runtime.answer_guard(self.conv, sources, self.m.conversations_dir())
            self.assertEqual(len(reads), unique)
            guard(force=True)
            self.assertEqual(len(reads), 2 * unique)
            # A conflicting claim on a duplicate in the final draft must not
            # disappear through deduplication, even after the old 64-item cap.
            sources[-1]["source_refs"] = [dict(refs[-1], span_sha256="forged")]
            with self.assertRaises(runtime.ConversationSourceChanged):
                guard(force=True)

    def test_answer_guard_receipt_overflow_is_a_controlled_stop(self):
        from motoko_core.context_limits import MAX_HISTORY_RECEIPTS
        search = runtime.make_search(self.conv, self.m.conversations_dir())
        row = search.read(self.conv["id"], self.conv["messages"][0]["message_id"])
        sources = [{"kind": "working-draft", "source_refs": [row] * (MAX_HISTORY_RECEIPTS + 1)}]
        with self.assertRaisesRegex(runtime.ConversationSourceChanged, "source-receipts-exhausted"):
            runtime.answer_guard(self.conv, sources, self.m.conversations_dir())

    def test_line_cli_profile_and_fresh_context_without_model(self):
        proc = subprocess.run([sys.executable, str(ROOT / "motoko"), "chat", "--profile", "general", "--line"],
            input="/recall status\n/recall note invalid-json\n/recall fresh\n/exit\n", text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20, cwd=self.temp.name)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("general-v1", proc.stdout)
        self.assertIn("started a fresh context window", proc.stdout)
        self.assertIn("recall command:", proc.stdout)
        self.assertNotIn("Learn this corpus", proc.stdout)

    def test_automatic_fresh_context_keeps_all_raw_turns_without_summary_call(self):
        self.on()
        self.conv["messages"].extend({"role": "user", "content": "Synthetic turn " + str(i)} for i in range(34))
        self.m.save_conversation(self.conv)
        before = self.conv["context_window"]["current_window_id"]
        roomy = {"prompt_tokens_estimate": 200, "prompt_budget_tokens": 16000}
        nearly_full = {"prompt_tokens_estimate": 14000, "prompt_budget_tokens": 16000}
        def select(messages, **kwargs):
            governor = nearly_full if messages and self.conv["context_window"]["current_window_id"] == before else roomy
            return {"route": "fixture", "ctx_size": 32768}, governor
        with patch.object(self.m, "select_chat_route", side_effect=select), \
                patch.object(self.m, "call_model", side_effect=AssertionError("fresh rollover called a summarizer")), \
                patch.object(self.m, "prepare_conversation_chat_context", side_effect=lambda c, q, m, s, **k: (m, s, {})):
            messages, _, preparation = self.m.prepare_chat_messages(self.conv, "Continue", chat_model="fixture")
        self.assertTrue(preparation["compacted"])
        self.assertNotEqual(before, self.conv["context_window"]["current_window_id"])
        self.assertEqual(len(self.conv["messages"]), 8)
        self.assertEqual(len(current_history_rows(self.m.conversation_path(self.conv["id"]))), 35)
        self.assertEqual(messages[-1]["content"], "Synthetic turn 33")

    def exercise_answer_worker(self, outcome):
        self.on()
        search = runtime.make_search(self.conv, self.m.conversations_dir())
        row = dict(search.read(self.conv["id"], self.conv["messages"][0]["message_id"]), kind="history-span")
        ui = self.m.MotokoTui(self.conv)
        ui.start_maintenance = lambda: None
        ui.flush_active_answer_transcript = lambda *args: None
        class InlineJobs:
            def start_thread(self, **kwargs):
                kwargs["target"]()
        ui.jobs = InlineJobs()
        route = {"route": "fixture", "endpoint": "http://127.0.0.1:1/v1"}
        def answer(*args, **kwargs):
            kwargs["on_token"]("Synthetic answer")
            if outcome not in {"completed", "stopped-valid"}:
                latest = load_history_snapshot(self.m.conversation_path(self.conv["id"]))
                latest["context_profile"] = "default"
                self.m.save_conversation(latest)
            if outcome.startswith("stopped"):
                kwargs["cancel_event"].set()
                raise RuntimeError("__motoko_stopped__")
            return "Synthetic answer"
        with patch.multiple(self.m,
            model_route=lambda *a, **k: route,
            model_route_for_request=lambda *a, **k: (route, {}),
            prepare_chat_messages=lambda *a, **k: ([{"role": "system", "content": "synthetic"}], [row], {}),
            call_model_with_callback=answer):
            ui.start_generation("What did Orion say?")
        # Worker owns all personal completion/stop recovery persistence. The
        # terminal merely publishes the event, even after source revocation.
        with patch.object(self.m, "save_conversation", side_effect=AssertionError("terminal saved stale state")):
            ui.drain_events()
        self.assertFalse(ui.generating)
        saved = load_history_snapshot(self.m.conversation_path(self.conv["id"]))
        replies = [r for r in saved["messages"] if r["role"] == "assistant"]
        if outcome == "completed":
            self.assertEqual([r["content"] for r in replies], ["Synthetic answer"])
            self.assertEqual(saved["last_answer_status"], "completed")
        elif outcome == "stopped-valid":
            self.assertEqual([r["content"] for r in replies], ["Synthetic answer\n\n[stopped]"])
            self.assertEqual(saved["context_profile"], "general-v1")
            self.assertEqual(saved["last_answer_status"], "interrupted")
        else:
            self.assertEqual(replies, [])
            self.assertEqual(saved["context_profile"], "default")
            self.assertEqual(saved["last_answer_status"], "interrupted")

    def test_personal_worker_persists_exactly_one_answer_before_ui_event(self):
        self.exercise_answer_worker("completed")

    def test_profile_revocation_during_final_answer_reloads_without_stale_save(self):
        self.exercise_answer_worker("source-changed")

    def test_stop_after_profile_revocation_discards_unverified_partial(self):
        self.exercise_answer_worker("stopped")

    def test_normal_stop_preserves_valid_streamed_text_in_raw_history(self):
        self.exercise_answer_worker("stopped-valid")

    def test_deleted_answer_source_is_not_recreated_by_recovery(self):
        self.on()
        path = self.m.conversation_path(self.conv["id"])
        delete_history(path)
        recovered = self.m.recover_conversation_source_change(self.conv)
        self.assertNotEqual(recovered["id"], self.conv["id"])
        self.assertIsNone(load_history_snapshot(path))

    def test_stalled_personal_planner_stop_and_next_answer_on_pty(self):
        from motoko_tty import stalled_request_stop_on_pty
        stalled_request_stop_on_pty(self.m, personal=True)


if __name__ == "__main__":
    unittest.main()
