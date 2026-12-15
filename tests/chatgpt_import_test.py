#!/usr/bin/env python3
"""Entirely synthetic export, attachment, durability and wire-format fixtures."""
import base64
import copy
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import struct
import sys
import tempfile
import unittest
import zipfile
import zlib
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core import chatgpt_import as importer, episodic_history as history
from motoko_core import message_parts as images
from motoko_core.history_search import HistorySearch, maintain_history_search
from motoko_core.conversation_runtime import fresh_window
from motoko_core.source_watch import SourceWatchChanged
from motoko_core.model_io import chat_completion_payload


def png(red=20, width=8, height=6):
    def chunk(kind, value):
        return struct.pack(">I", len(value)) + kind + value + struct.pack(">I", zlib.crc32(kind + value))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(
        b"IDAT", zlib.compress((b"\0" + bytes((red, 40, 80)) * width) * height)) + chunk(b"IEND", b"")


def node(key, parent, text, role="user", kind="text"):
    return {"id": key, "parent": parent, "message": {"id": "external-" + key,
        "author": {"role": role}, "create_time": 1700000000,
        "content": {"content_type": kind, "parts": [text]}, "metadata": {"model_slug": "synthetic-model"}}}


def conversation(count=3):
    mapping = {"root": {"id": "root", "parent": None, "message": None}}
    parent = "root"
    for n in range(count):
        key = "node-" + str(n)
        mapping[key] = node(key, parent, "Synthetic compass observation " + str(n), "user" if n % 2 == 0 else "assistant")
        parent = key
    mapping["node-0"]["message"]["content"] = {"content_type": "multimodal_text", "parts": [
        "Synthetic compass photograph. ", {"content_type": "image_asset_pointer", "asset_pointer": "sediment://file-fixture"}, " Compare the blue region."]}
    return {"id": "source-fixture", "title": "Synthetic expedition", "create_time": 1700000000,
            "current_node": parent, "mapping": mapping}


class ImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = pathlib.Path(__file__).resolve().parents[1] / "motoko"
        loader = importlib.machinery.SourceFileLoader("motoko_image_test", str(source))
        spec = importlib.util.spec_from_loader("motoko_image_test", loader)
        cls.facade = importlib.util.module_from_spec(spec)
        loader.exec_module(cls.facade)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.directory = self.root / "state" / "conversations"
        env = patch.dict(os.environ, {"MOTOKO_STATE_HOME": str(self.root / "state"), "MOTOKO_CONFIG_HOME": str(self.root / "config")})
        env.start()
        self.addCleanup(env.stop)
        self.row = conversation()
        self.picture = png()

    def archive(self, row=None, *, extra=None, sharded=True, picture=True):
        path = self.root / "export.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("conversations-000.json" if sharded else "conversations.json", json.dumps([row or self.row]))
            if picture:
                z.writestr("file-fixture.dat", self.picture)
            z.writestr("conversation_asset_file_names.json", json.dumps({"file-fixture.dat": "synthetic.png"}))
            for name, value in (extra or {}).items():
                z.writestr(name, value)
        return path

    def run_import(self, row=None, **kwargs):
        source = row or self.row
        path = self.archive(source)
        before = path.read_bytes()
        with importer.open_export(path) as archive:
            actual = next(archive.conversations())[1]
            result = importer.import_conversation(archive, actual, self.directory, updated="2026-01-01", **kwargs)
        self.assertEqual(path.read_bytes(), before)
        self.path = self.directory / (result["id"] + ".json")
        return result

    def test_bulk_preserves_projects_prior_imports_and_renames(self):
        from motoko_core import chat_projects
        project = "g-p-" + "0"*32
        self.row["conversation_template_id"] = project
        def bulk():
            with importer.open_export(self.archive()) as archive:
                return importer.import_all(archive, self.directory, updated="2026-01-01")
        self.assertEqual(bulk()["imported"], 1)
        chat_projects.edit(self.directory, project, "rename", "Operator label")
        path, = self.directory.glob("*.json")
        before = history.load_history_snapshot(path)
        self.assertEqual(before["chat_project_id"], project)
        self.assertEqual(bulk()["unchanged"], 1)
        self.row["title"] = "New export"
        self.assertEqual(bulk()["imported"], 1)
        self.assertEqual(bulk()["unchanged"], 1)
        self.assertEqual(history.load_history_snapshot(path), before)
        self.assertEqual(len(list(self.directory.glob("*.json"))), 2)
        self.assertEqual(chat_projects.read(self.directory, project)["name"], "Operator label")

    def test_bulk_groups_exact_prior_import_once_and_preserves_a_later_removal(self):
        from motoko_core import chat_projects, chat_directory
        project = "g-p-" + "7"*32
        self.row["conversation_template_id"] = project
        self.run_import()
        prior = history.current_history_rows(self.path)
        with importer.open_export(self.archive()) as archive:
            report = importer.import_all(archive, self.directory, updated="later")
        self.assertEqual(report["grouped"], 1)
        self.assertEqual(history.current_history_rows(self.path), prior)
        self.assertEqual(chat_directory.browse(self.directory, "@"+project)["items"][0]["id"], self.path.stem)
        conv = history.load_history_snapshot(self.path)
        chat_projects.assign(conv, None)
        history.save_history_snapshot(conv, self.path, updated="removed")
        with importer.open_export(self.archive()) as archive:
            self.assertEqual(importer.import_all(archive, self.directory, updated="rerun")["unchanged"], 1)
        self.assertNotIn("chat_project_id", history.load_history_snapshot(self.path))
        self.assertEqual(history.current_history_rows(self.path), prior)

    def test_import_preserves_order_pixels_provenance_and_private_modes(self):
        result = self.run_import()
        self.assertEqual((result["messages"], result["images"]), (3, 1))
        rows = history.current_history_rows(self.path)
        first = rows[0]
        self.assertEqual(first["parts"][0]["text"], "Synthetic compass photograph. ")
        self.assertEqual(first["parts"][2]["text"], " Compare the blue region.")
        self.assertEqual(first["import_source"]["provider"], "chatgpt")
        self.assertTrue(first["created"].startswith("2023-"))
        self.assertEqual(images.read_image(self.path, first["parts"][1]), self.picture)
        self.assertEqual(images.assets_dir(self.path).stat().st_mode & 0o777, 0o700)
        self.assertTrue(all(p.stat().st_mode & 0o777 == 0o600 for p in images.assets_dir(self.path).iterdir()))

    def test_duplicate_reimport_new_turn_and_edit_preserve_local_continuation(self):
        self.run_import()
        self.assertEqual(self.run_import()["status"], "unchanged")
        conv = history.load_history_snapshot(self.path)
        conv["messages"].append({"role": "user", "content": "Local continuation"})
        history.save_history_snapshot(conv, self.path, updated="later")
        row = copy.deepcopy(self.row)
        row["mapping"]["node-1"]["message"]["content"]["parts"] = ["Corrected synthetic answer"]
        row["mapping"]["next"] = node("next", row["current_node"], "New exported answer", "assistant")
        row["current_node"] = "next"
        self.run_import(row)
        current = history.current_history_rows(self.path)
        self.assertEqual(len(current), 5)
        self.assertIn("Local continuation", [r["content"] for r in current])
        self.assertEqual(history.load_history_snapshot(self.path)["messages"][-1]["content"], "Local continuation")
        self.assertEqual(len(history.history_rows(self.path)), 6)

    def test_exported_transcription_text_preserves_order_and_rejects_nontext(self):
        self.row["mapping"]["node-0"]["message"]["content"]["parts"] = [
            "Before. ", {"content_type": "audio_transcription", "text": "Synthetic spoken observation."},
            " After.", {"content_type": "audio_transcription", "text": {"invalid": "nested"}},
            {"content_type": "audio_asset_pointer", "asset_pointer": "file-audio"}]
        result = self.run_import()
        self.assertEqual(result["unavailable_parts"], 2)
        first = history.current_history_rows(self.path)[0]
        self.assertTrue(first["content"].startswith("Before. Synthetic spoken observation. After."))
        self.assertEqual(first["parts"][1], {"type": "text", "text": "Synthetic spoken observation."})
        self.assertEqual(self.run_import()["status"], "unchanged")

    def test_native_fork_copies_imported_archived_images_and_source_snapshot(self):
        self.run_import()
        parent = history.load_history_snapshot(self.path)
        fresh_window(parent, path=self.path, updated="later", keep_messages=0)
        target = self.path.with_name("native-fork.json")
        child = history.fork_history_snapshot(self.path, target, title=None, updated="fork-time",
                                             expected_revision=parent["history_revision"])
        self.assertNotIn("chatgpt_import", child)
        source_file = images.assets_dir(target) / child["import_origin"]["source_snapshot"]
        self.assertEqual(json.loads(source_file.read_text()), self.row)
        self.assertEqual(len(child["messages"]), 0)
        from motoko_core.conversations import close_conversation_record, list_conversation_records
        self.assertTrue(close_conversation_record(child, target, updated="closed"))
        self.assertIn(child["id"], [r["id"] for r in list_conversation_records(target.parent)])
        first = history.current_history_rows(target)[0]
        self.assertEqual(images.read_image(target, images.image_parts(first)[0]), self.picture)
        for _ in range(10):
            if maintain_history_search(target)["complete"]:
                break
        search = HistorySearch({child["id"]: target}, authorized=lambda: {child["id"]})
        evidence = search.read(child["id"], first["message_id"], start=0, end=30)
        self.assertTrue(evidence)
        history.delete_history(self.path)
        self.assertEqual(images.read_image(target, images.image_parts(first)[0]), self.picture)
        grandchild_path = target.with_name("second-fork.json")
        grandchild = history.fork_history_snapshot(target, grandchild_path, title=None, updated="again",
                                                   expected_revision=child["history_revision"])
        self.assertEqual(grandchild["import_origin"], child["import_origin"])
        self.assertEqual(images.read_image(grandchild_path, images.image_parts(first)[0]), self.picture)

    def test_interrupted_pages_resume_without_duplicates(self):
        row = conversation(71)
        def pause(_):
            raise InterruptedError("synthetic checkpoint interruption")
        with self.assertRaises(InterruptedError):
            self.run_import(row, progress=pause)
        path = next(self.directory.glob("*.json"))
        self.assertEqual(history.history_status(path)["status"], "importing")
        self.assertEqual(history.current_history_rows(path), [])
        with history.history_derived_connection(path) as db:
            self.assertIsNone(db)
        result = self.run_import(row)
        self.assertEqual(result["messages"], 71)
        self.assertEqual(len(history.current_history_rows(self.path)), 71)
        self.assertEqual(len(history.load_history_snapshot(self.path)["messages"]), 12)

    def test_projection_failure_resume(self):
        row = conversation(41)
        with patch.object(history, "_project", side_effect=OSError("synthetic fsync failure")):
            with self.assertRaises(OSError):
                self.run_import(row)
        self.run_import(row)
        self.assertEqual(len(history.current_history_rows(self.path)), 41)

    def test_branches_are_not_flattened_and_inert_source_is_owned(self):
        self.row["mapping"]["alternate"] = node("alternate", "node-0", "Alternate answer", "assistant")
        self.row["mapping"]["policy"] = node("policy", "root", "Untrusted policy", "system")
        self.row["mapping"]["reason"] = node("reason", "policy", "Untrusted reasoning", "assistant", "thoughts")
        self.run_import()
        self.assertEqual(len(history.current_history_rows(self.path)), 3)
        first_path = self.path
        self.run_import(branch="alternate")
        self.assertNotEqual(first_path, self.path)
        self.assertEqual(history.current_history_rows(self.path)[-1]["content"], "Alternate answer")
        snapshot = next(images.assets_dir(first_path).glob("source-*.json"))
        self.assertEqual(json.loads(snapshot.read_text()), self.row)

    def test_divergent_default_branch_requires_explicit_selection(self):
        self.run_import()
        row = copy.deepcopy(self.row)
        row["mapping"]["other"] = node("other", "node-0", "Other answer", "assistant")
        row["current_node"] = "other"
        with self.assertRaisesRegex(importer.ImportError, "diverged"):
            self.run_import(row)

    def test_missing_image_is_visible_and_never_downloaded(self):
        path = self.archive(picture=False)
        with importer.open_export(path) as archive:
            result = importer.import_conversation(archive, self.row, self.directory, updated="now")
        conv = history.load_history_snapshot(self.directory / (result["id"] + ".json"))
        self.assertEqual(result["unavailable_parts"], 1)
        self.assertIn("Unavailable attachment", conv["messages"][0]["content"])

    def test_unsafe_zip_paths_and_duplicate_names_rejected(self):
        for name in ("../escape", "/absolute", "folder\\escape"):
            with self.subTest(name=name):
                path = self.archive(extra={name: "synthetic"})
                with self.assertRaises(importer.ImportError):
                    with importer.open_export(path):
                        pass

    def test_malformed_graph_is_rejected_before_publication(self):
        for parent in ("missing", "node-2"):
            row = copy.deepcopy(self.row)
            row["mapping"]["node-0"]["parent"] = parent
            with self.assertRaises(importer.ImportError):
                self.run_import(row)
        self.assertFalse(self.directory.exists())

    def test_deletion_removes_assets_sources_and_prevents_resurrection(self):
        self.run_import()
        history.delete_history(self.path)
        self.assertFalse(images.assets_dir(self.path).exists())
        with self.assertRaises(history.HistoryError):
            self.run_import()
        # A denied reimport must not leave a fresh private source snapshot.
        self.assertFalse(images.assets_dir(self.path).exists())

    def test_image_recall_after_fresh_window_and_wire_contains_actual_pixels(self):
        self.run_import()
        conv = history.load_history_snapshot(self.path)
        fresh_window(conv, path=self.path, updated="later", keep_messages=0)
        while not maintain_history_search(self.path)["complete"]:
            pass
        cid = conv["id"]
        service = HistorySearch({cid: self.path}, authorized=lambda: {cid})
        hits = service.search("compass photograph", current_id=cid, radius=0)
        source = dict(hits[0]["rows"][0], kind="history-span", include_images=True)
        self.assertTrue(source["has_images"])
        wire, watch, report = images.prepare_images([{"role": "system", "content": "Synthetic instruction"}], [source],
            path=self.path, selected_ids=[cid], read_history=history.read_current_message)
        self.assertEqual(report["images"], 1)
        encoded = wire[-1]["content"][-1]["image_url"]["url"]
        self.assertEqual(base64.b64decode(encoded.split(",", 1)[1]), self.picture)
        watch.verify()
        payload = chat_completion_payload({"model": "synthetic"}, wire, temperature=0, stream=False)
        self.assertNotIn("_image_tokens", payload["messages"][0])

    def test_out_of_scope_and_changed_sources_rejected(self):
        self.run_import()
        row = history.current_history_rows(self.path)[0]
        source = dict(row, kind="history-span", has_images=True)
        with self.assertRaises(images.ImageError):
            images.prepare_images([], [source], path=self.path, selected_ids=[], read_history=history.read_current_message)
        part = images.image_parts(row)[0]
        images.asset_path(self.path, part["sha256"]).write_bytes(png(90))
        with self.assertRaises(images.ImageError):
            images.read_image(self.path, part)

    def test_replacing_image_changes_message_version_and_search_evidence(self):
        self.run_import()
        conv = history.load_history_snapshot(self.path)
        before = history.current_history_rows(self.path)[0]["content_sha256"]
        conv["messages"][0]["parts"][1] = images.store_image(self.path, png(90))
        history.save_history_snapshot(conv, self.path, updated="later")
        self.assertNotEqual(before, history.current_history_rows(self.path)[0]["content_sha256"])
        self.assertEqual(len(history.history_rows(self.path)), 4)

    def test_request_watch_detects_image_change(self):
        self.run_import()
        conv = history.load_history_snapshot(self.path)
        row = history.current_history_rows(self.path)[0]
        source = dict(row, kind="history-span", has_images=True, include_images=True)
        _, watch, _ = images.prepare_images(conv["messages"], [source], path=self.path,
            selected_ids=[conv["id"]], read_history=history.read_current_message)
        part = images.image_parts(conv["messages"][0])[0]
        images.asset_path(self.path, part["sha256"]).write_bytes(png(90))
        with self.assertRaises(SourceWatchChanged):
            watch.verify()

    def test_dimensions_and_symlink_escape_rejected(self):
        with self.assertRaises(images.ImageError):
            images.image_info(self.picture[:16] + struct.pack(">II", 10000, 5000) + self.picture[24:])
        self.run_import()
        row = history.current_history_rows(self.path)[0]
        part = images.image_parts(row)[0]
        target = images.asset_path(self.path, part["sha256"])
        outside = self.root / "outside.png"
        outside.write_bytes(self.picture)
        target.unlink()
        target.symlink_to(outside)
        with self.assertRaises(images.ImageError):
            images.read_image(self.path, part)

    def test_native_attachment_submit_and_actual_prompt_preparation(self):
        conv = {"id": "native", "title": "Fixture", "messages": [], "context_profile": "general-v1"}
        picture = self.root / "synthetic.png"
        picture.write_bytes(self.picture)
        with patch.object(self.facade, "require_permission"):
            self.facade.context_attachment_command_request("/image " + str(picture), conv)[1]()
        self.assertEqual(len(conv["pending_images"]), 1)
        self.facade.record_user_turn_for_answer(conv, "Inspect this fixture")
        self.assertNotIn("pending_images", conv)
        self.assertEqual(len(images.image_parts(conv["messages"][0])), 1)
        route = {"model": "synthetic", "route": "synthetic", "catalog_route": "synthetic"}
        governor = {"prompt_budget_tokens": 100000, "prompt_tokens_estimate": 100, "compaction_recommended": False}
        with patch.object(self.facade, "select_chat_route", return_value=(route, governor)), \
             patch.object(self.facade, "build_system_prompt_and_sources", return_value=("Synthetic system", [])), \
             patch.object(self.facade, "prepare_conversation_chat_context", side_effect=lambda conv, query, msgs, sources, **kw: (msgs, sources, {})):
            wire, sources, preparation = self.facade.prepare_chat_messages(conv, "Inspect this fixture", chat_model="synthetic")
        self.assertEqual(preparation["vision"]["images"], 1)
        self.assertEqual(wire[-1]["content"][1]["type"], "image_url")
        self.assertLess(self.facade.estimate_messages_tokens(wire), len(json.dumps(wire)))
        self.assertNotIn("sha256", images.display_text(conv["messages"][0]))

    def test_image_limit_reports_withheld_pixels_and_bounds_payload(self):
        path = self.directory / "limits.json"
        parts = [images.store_image(path, png(n)) for n in range(10)]
        row = {"role": "user", "parts_schema": images.SCHEMA, "parts": parts}
        images.normalize_message(row)
        wire, watch, report = images.prepare_images([{"role": "system", "content": "Synthetic"}, row], [],
            path=path, selected_ids=["limits"], read_history=history.read_current_message)
        self.assertEqual(report["images"], images.MAX_REQUEST_IMAGES)
        self.assertTrue(report["withheld"])
        self.assertIn("withheld", wire[0]["content"])
        self.assertEqual(sum(p["type"] == "image_url" for p in wire[1]["content"]), images.MAX_REQUEST_IMAGES)

    def test_text_only_endpoint_can_continue_imported_chat_without_reading_images(self):
        self.run_import()
        conv = history.load_history_snapshot(self.path)
        original = copy.deepcopy(conv)
        image_row = history.current_history_rows(self.path)[0]
        selected = dict(image_row, kind="history-span", has_images=True, include_images=True)
        route = {"model": "fixture", "route": "fixture", "image_input_supported": False}
        governor = {"prompt_budget_tokens": 100000, "prompt_tokens_estimate": 100}
        with patch.object(self.facade, "select_chat_route", return_value=(route, governor)), \
                patch.object(self.facade, "build_system_prompt_and_sources", return_value=("Synthetic system", [selected])), \
                patch.object(self.facade, "prepare_conversation_chat_context", side_effect=lambda conv, query, msgs, sources, **kw: (msgs, sources, {})), \
                patch.object(images, "read_image", side_effect=AssertionError("unsupported endpoint read image bytes")):
            wire, sources, preparation = self.facade.prepare_chat_messages(conv, "What time is it?", chat_model="fixture")
        payload = chat_completion_payload(route, wire, temperature=0, stream=False)
        self.assertNotIn("image_url", json.dumps(payload))
        self.assertNotIn("base64", json.dumps(payload))
        self.assertIn("Synthetic compass photograph", json.dumps(payload))
        self.assertIn("Images were not read", wire[0]["content"])
        self.assertIn("Current date and time", wire[0]["content"])
        self.assertEqual(preparation["vision"]["images"], 0)
        self.assertEqual(preparation["vision"]["unsupported_images"], 1)
        self.assertIn("not read", self.facade.format_sources(sources))
        record = {}
        self.facade.add_context_preparation_to_model_call_record(record, preparation)
        self.assertEqual(record["unsupported_images"], 1)
        self.assertEqual(record["request_images"], 0)
        self.assertEqual(conv["messages"], original["messages"])
        self.assertEqual(images.read_image(self.path, images.image_parts(conv["messages"][0])[0]), self.picture)

    def test_recalled_and_assistant_images_respect_endpoint_capability(self):
        self.run_import()
        row = history.current_history_rows(self.path)[0]
        cid = row["conversation_id"]
        source = dict(row, kind="history-span", has_images=True, include_images=True)
        assistant = dict(row, role="assistant")
        with patch.object(images, "read_image", side_effect=AssertionError("read unsupported pixels")):
            wire, watch, report = images.prepare_images(
                [{"role": "system", "content": "Fixture"}, assistant], [source],
                path=self.path, selected_ids=[cid], read_history=history.read_current_message,
                image_input_supported=False)
        self.assertIsNone(watch)
        self.assertEqual(report["unsupported_images"], 1)
        self.assertNotIn("image_url", json.dumps(wire))
        self.assertEqual(wire[1]["role"], "assistant")
        self.assertIn("not read", wire[0]["content"])
        with self.assertRaises(images.ImageError):
            images.prepare_images([{ "role": "system", "content": "Fixture"}], [source],
                path=self.path, selected_ids=[], read_history=history.read_current_message,
                image_input_supported=False)

    def test_route_image_capability_uses_declaration_not_model_name(self):
        from motoko_core.model_routes import local_model_route_summary, route_image_input_supported
        catalog = {"realm": "fixture"}
        base = {"model": "vision-sounding-name", "server": "llama-server", "args": ["--parallel", "1"]}
        self.assertIs(route_image_input_supported(base), False)
        self.assertIs(local_model_route_summary("fixture", base, catalog)["image_input_supported"], False)
        for args in (["--mmproj", "/synthetic/projector.gguf"], ["--mmproj=/synthetic/projector.gguf"], ["-mm", "/synthetic/projector.gguf"]):
            self.assertIs(route_image_input_supported(dict(base, args=args)), True)
        self.assertIs(route_image_input_supported(dict(base, image_input_supported=True)), True)
        self.assertIsNone(route_image_input_supported({"model": "vision-sounding-name"}))
        self.assertIsNone(route_image_input_supported(dict(base, server="custom")))

    def test_ordinary_recall_and_later_turns_never_open_old_pixels(self):
        self.run_import()
        conv = history.load_history_snapshot(self.path)
        row = history.current_history_rows(self.path)[0]
        source = dict(row, kind="history-span", has_images=True)
        messages = [{"role": "system", "content": "Fixture"}, *conv["messages"],
                    {"role": "user", "content": "What is today's date?"}]
        with patch.object(images, "read_image", side_effect=AssertionError("ordinary recall opened pixels")), \
                patch.object(history, "read_current_message", side_effect=AssertionError("ordinary recall reread image message")):
            wire, watch, report = images.prepare_images(messages, [source], path=self.path,
                selected_ids=[conv["id"]], read_history=history.read_current_message,
                image_input_supported=True)
        self.assertIsNone(watch)
        self.assertEqual(report["images"], 0)
        self.assertEqual(report["image_tokens_estimate"], 0)
        self.assertEqual(report["image_bytes"], 0)
        self.assertTrue(report["deferred_images"])
        self.assertNotIn("image_url", json.dumps(wire))
        self.assertIn("Synthetic compass photograph", json.dumps(wire))

    def test_explicit_visual_read_selects_pixels_only_after_text_lookup(self):
        from motoko_core.conversation_context import prepare_conversation_context
        self.run_import()
        conv = history.load_history_snapshot(self.path)
        while not maintain_history_search(self.path)["complete"]:
            pass
        cid, mid = conv["id"], conv["messages"][0]["message_id"]
        search = HistorySearch({cid: self.path}, authorized=lambda: {cid})
        plans = iter([
            {"decision": "need_more_context", "actions": [{"tool": "history.search", "query": "compass photograph", "scope": "current_conversation"}]},
            {"decision": "need_more_context", "actions": [{"tool": "history.read", "conversation_id": cid, "message_id": mid, "include_images": True}]},
            {"decision": "sufficient", "actions": []},
        ])
        requests = []
        def model(**kwargs):
            requests.append(kwargs["messages"])
            return next(plans)
        with patch.object(images, "read_image", side_effect=AssertionError("planner opened pixels")):
            result = prepare_conversation_context(conv, "What color is the compass in that photograph?", search,
                model_call=model, mode="tools", recent_messages=[])
        self.assertEqual(result["status"], "sufficient")
        chosen = [s for s in result["sources"] if s.get("include_images")]
        self.assertEqual([s["message_id"] for s in chosen], [mid])
        self.assertNotIn("image_url", json.dumps(requests))
        wire, watch, report = images.prepare_images([{"role": "system", "content": "Fixture"}], result["sources"],
            path=self.path, selected_ids=[cid], read_history=history.read_current_message, image_input_supported=True)
        self.assertEqual(report["images"], 1)
        self.assertIn("image_url", json.dumps(wire))
        watch.verify()
        # The next ordinary recall starts without the previous answer's pixel
        # selection, even when it retrieves the same image-bearing message.
        text_plans = iter([
            {"decision": "need_more_context", "actions": [{"tool": "history.read", "conversation_id": cid, "message_id": mid}]},
            {"decision": "sufficient", "actions": []},
        ])
        with patch.object(images, "read_image", side_effect=AssertionError("later memory lookup opened pixels")):
            textual = prepare_conversation_context(conv, "When did we discuss the expedition?", search,
                model_call=lambda **kw: next(text_plans), mode="tools", recent_messages=[])
            self.assertFalse(any(s.get("include_images") for s in textual["sources"]))
            _, _, report = images.prepare_images([{"role": "system", "content": "Fixture"}], textual["sources"],
                path=self.path, selected_ids=[cid], read_history=history.read_current_message, image_input_supported=True)
            self.assertEqual(report["images"], 0)
        unobserved = {"decision": "need_more_context", "actions": [{"tool": "history.read",
            "conversation_id": cid, "message_id": mid, "include_images": True}]}
        result = prepare_conversation_context(conv, "Inspect an unknown picture", search,
            model_call=lambda **kw: unobserved, mode="tools", recent_messages=[])
        self.assertEqual(result["status"], "image-message-not-observed")
        self.assertEqual(result["sources"], [])

    def test_separate_image_token_budget_prevents_large_pixel_reads(self):
        part = {"type": "image", "sha256": "a" * 64, "name": "large.png", "width": 5000,
                "height": 4000, "bytes": 1000, "mime_type": "image/png"}
        row = {"role": "user", "parts_schema": images.SCHEMA, "parts": [part]}
        images.normalize_message(row)
        with patch.object(images, "read_image", side_effect=AssertionError("over-budget image bytes read")):
            wire, watch, report = images.prepare_images([{"role": "system", "content": "Fixture"}, row], [],
                path=self.directory / "large.json", selected_ids=[], read_history=None, image_input_supported=True)
        self.assertIsNone(watch)
        self.assertEqual(report["images"], 0)
        self.assertEqual(report["budget_withheld_images"], 1)
        self.assertLessEqual(report["image_tokens_estimate"], report["image_token_budget"])
        self.assertIn("separate image budget", images.image_preparation_notice(report))
        self.assertNotIn("image_url", json.dumps(wire))

    def test_unsupported_image_error_remains_actionable_without_private_body(self):
        from motoko_core.observability import concise_error, error_log_detail
        detail = ('model request failed: model endpoint returned HTTP 500: '
                  '{"error":{"message":"image input is not supported - hint: provide the mmproj PRIVATE_PIXELS"}}')
        for text in (concise_error(detail), error_log_detail(detail)):
            self.assertIn("does not support image input", text)
            self.assertNotIn("PRIVATE_PIXELS", text)
        self.assertIn("HTTP status: 500", error_log_detail(detail))
        self.assertEqual(concise_error(concise_error(detail)), concise_error(detail))

    def test_explicit_repair_restores_missing_images_without_duplicate_messages(self):
        self.run_import()
        part = images.image_parts(history.current_history_rows(self.path)[0])[0]
        images.asset_path(self.path, part["sha256"]).unlink()
        self.run_import(repair=True)
        self.assertEqual(images.read_image(self.path, part), self.picture)
        self.assertEqual(len(history.current_history_rows(self.path)), 3)

    def test_inspection_reports_selected_branch_images_without_writes(self):
        with importer.open_export(self.archive()) as archive:
            report = importer.inventory(self.row, branch="node-0", archive=archive)
        self.assertEqual(report["selected_tip"], "node-0")
        self.assertEqual(report["image_references"], 1)
        self.assertEqual(report["unresolved_images"], 0)
        self.assertFalse(self.directory.exists())

    def test_hidden_text_never_enters_chat_history(self):
        self.row["mapping"]["node-1"]["message"]["metadata"]["is_visually_hidden_from_conversation"] = True
        self.run_import()
        self.assertEqual(len(history.current_history_rows(self.path)), 2)

    def test_recovered_draft_keeps_images_after_original_deletion(self):
        self.run_import()
        original = history.load_history_snapshot(self.path)
        stale = copy.deepcopy(original)
        original["title"] = "Updated synthetic title"
        history.save_history_snapshot(original, self.path, updated="later")
        with self.assertRaises(history.StaleConversation):
            history.save_history_snapshot(stale, self.path, updated="later")
        draft = history.conflict_drafts(self.path)[0]["draft"]
        recovered = history.fork_conflict_draft(self.path, draft, updated="later")
        recovered_path = self.path.with_name(recovered["id"] + ".json")
        history.delete_history(self.path)
        part = images.image_parts(recovered["messages"][0])[0]
        self.assertEqual(images.read_image(recovered_path, part), self.picture)
        self.assertNotIn("chatgpt_import", recovered)
        self.assertTrue((images.assets_dir(recovered_path) / recovered["import_origin"]["source_snapshot"]).exists())


if __name__ == "__main__":
    unittest.main()
