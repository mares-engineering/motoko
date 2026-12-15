"""Synthetic canonical selection/prefix-fork tests; no model or private state."""
import copy
import hashlib
import json
import os
import pathlib
import sqlite3
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
from motoko_core import episodic_history as history
from motoko_core.history_browser import HistoryBrowser
from motoko_core.paste import Paste, TerminalInput


class MessageActionsTests(unittest.TestCase):
    def test_presentation_cache_reuses_rows_and_invalidates_selection_color_and_text(self):
        from motoko_core.history_view import segment_lines
        from motoko_core import terminal
        entry={'cursor':(1,-1,0),'message_id':'synthetic','digest':'a'*64,'role':'assistant',
               'timestamp':'synthetic','content':'Synthetic text','continued':False}
        class Renderer:
            color='purple'
            calls=0
            def display_assistant_color(self): return self.color
            def render(self,row,width):
                self.calls+=1
                return [row['content']]
        renderer=Renderer()
        with patch.object(terminal,'color_enabled',return_value=True):
            segment_lines(entry,renderer.render,80)
            segment_lines(entry,renderer.render,80)
            self.assertEqual(renderer.calls,2)
            selected={'message_id':'synthetic','digest':'a'*64}
            segment_lines(entry,renderer.render,80,selected=selected)
            self.assertEqual(renderer.calls,4)
            renderer.color='green'
            segment_lines(entry,renderer.render,80,selected=selected)
            self.assertEqual(renderer.calls,6)
            entry['content']='Corrected text'
            self.assertIn('Corrected text',segment_lines(entry,renderer.render,80,selected=selected))
            self.assertEqual(renderer.calls,8)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = pathlib.Path(self.tmp.name) / "synthetic.json"
        self.conv = {"id": "synthetic", "messages": [
            {"role": "user", "content": "Synthetic question"},
            {"role": "assistant", "content": "Synthetic completed answer"},
            {"role": "user", "content": "LATER-ONLY-SECRET"}]}
        self.save()
        self.browser = HistoryBrowser(self.path)

    def save(self, **kwargs):
        history.save_history_snapshot(self.conv, self.path, updated="synthetic-time", **kwargs)

    def selected(self):
        self.browser.select(-1)
        return self.browser.select(-1)

    def test_selection_uses_canonical_identity_and_does_not_change_source(self):
        before = self.path.read_bytes()
        selected = self.selected()
        self.assertEqual(selected["ordinal"], 1)
        value = self.browser.resolve(selected["token"], "speak")
        self.assertEqual(value["text"], "Synthetic completed answer")
        self.assertTrue(value["complete"])
        with self.assertRaises(history.HistoryError):
            self.browser.resolve("forged", "copy")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.browser.select(1)["ordinal"], 2)
        self.assertIsNone(self.browser.select(1))

    def test_correction_deletion_and_stale_confirmation_refuse(self):
        selected = self.selected()
        confirmation = self.browser.prepare_fork()
        self.conv["messages"][1]["content"] = "Corrected answer"
        self.save()
        for action in (lambda: self.browser.resolve(selected["token"], "speak"),
                       lambda: self.browser.select(-1),
                       lambda: self.browser.confirm_fork(confirmation["confirmation"])):
            with self.assertRaises(history.HistoryError):
                action()
        history.delete_history(self.path)
        with self.assertRaises(history.HistoryError):
            self.browser.resolve(selected["token"], "copy")

    def test_partial_and_hidden_messages_cannot_be_spoken(self):
        user = self.browser.select(-1)
        with self.assertRaises(history.HistoryError):
            self.browser.resolve(user["token"], "speak")
        self.conv["messages"][1]["content"] += "\n\n[stopped]"
        self.save()
        self.browser = HistoryBrowser(self.path)
        selected = self.selected()
        self.assertIn("[stopped]", self.browser.resolve(selected["token"], "copy")["text"])
        with self.assertRaises(history.HistoryError):
            self.browser.resolve(selected["token"], "speak")
        self.conv["messages"].append({"role": "tool", "content": "Hidden tool output"})
        self.save()
        self.browser = HistoryBrowser(self.path)
        self.assertEqual(self.browser.select(-1)["ordinal"], 2)
        self.conv['messages'][1].update(content='Unfinished answer',completion_status={'unexpected':'metadata'})
        self.save()
        self.browser = HistoryBrowser(self.path)
        selected = self.selected()
        with self.assertRaises(history.HistoryError):
            self.browser.resolve(selected['token'],'speak')

    def test_large_and_chunked_message_is_complete_or_explicitly_refused(self):
        text = "a界é🦉\n" * 1800
        self.conv["messages"][1]["content"] = text
        self.save()
        selected = self.selected()
        # Exercise the actual migrated chunk representation, including split
        # codepoints and a chunk owner different from the selected message.
        with sqlite3.connect(history.history_path(self.path)) as db:
            db.execute("CREATE TABLE content_chunks(message_id TEXT,chunk INTEGER,payload BLOB,PRIMARY KEY(message_id,chunk))")
            record = json.loads(db.execute("SELECT record FROM versions WHERE message_id=? AND content_sha256=?",
                (selected["message_id"], selected["digest"])).fetchone()[0])
            record.update(content="", _history_content_chunks=True, _history_chunk_owner="original-owner")
            db.execute("UPDATE versions SET record=? WHERE message_id=? AND content_sha256=?",
                (json.dumps(record), selected["message_id"], selected["digest"]))
            raw = text.encode()
            for offset in range(0, len(raw), 8191):
                db.execute("INSERT INTO content_chunks VALUES (?,?,?)", ("original-owner", offset//8191, raw[offset:offset+8191]))
        self.assertEqual(self.browser.resolve(selected["token"], "copy")["text"], text)
        self.conv["messages"][1]["content"] = "large " * 20000
        self.save()
        self.browser = HistoryBrowser(self.path)
        selected = self.selected()
        with self.assertRaisesRegex(history.HistoryError, "64 KiB"):
            self.browser.resolve(selected["token"], "quote")

    def test_archived_prefix_fork_excludes_later_raw_and_derived_state(self):
        selected = self.selected()
        self.conv.update(title="LATER-TITLE", working_notes={"text": "LATER-ONLY-NOTES"}, working_drafts={"text": "LATER-DRAFT"},
            context_items=[{"kind": "file", "content": "LATER-ATTACHMENT"}],
            recall_history_sources=["other"], context_profile="general-v1", recall_mode="auto")
        self.save(rollover={"retained_message_count": 1, "summary": "LATER-SUMMARY"})
        original = copy.deepcopy(self.conv)
        target = self.path.with_name("child.json")
        child = history.fork_history_snapshot(self.path, target, title=None, updated="fork-time",
            expected_revision=self.conv["history_revision"], through=selected)
        self.assertEqual(history.load_history_snapshot(self.path), original)
        self.assertEqual([r["content"] for r in history.current_history_rows(target)],
            ["Synthetic question", "Synthetic completed answer"])
        self.assertEqual([r["ordinal"] for r in child["messages"]], [0, 1])
        self.assertEqual(child["fork_origin"]["last_ordinal"], 1)
        self.assertEqual(child["fork_origin"]["selected_endpoint"]["digest"], selected["digest"])
        self.assertEqual(child["context_items"], [])
        self.assertEqual(child["recall_mode"], "auto")
        raw = history.history_path(target).read_bytes() + target.read_bytes()
        for forbidden in (b"LATER-ONLY-SECRET", b"LATER-ONLY-NOTES", b"LATER-DRAFT", b"LATER-SUMMARY", b"LATER-ATTACHMENT", b"LATER-TITLE"):
            self.assertNotIn(forbidden, raw)
        self.assertTrue(all(r["conversation_id"] == "child" for r in history.history_rows(target)))
        history.delete_history(self.path)
        child["messages"].append({"role": "user", "content": "Child continues independently"})
        history.save_history_snapshot(child, target, updated="later")
        self.assertEqual(history.current_history_rows(target)[-1]["ordinal"], 2)

    def test_prefix_uses_eight_message_tail_and_copies_only_admitted_assets(self):
        self.conv["messages"] = [{"role": "user", "content": f"synthetic-{i}"} for i in range(40)]
        self.save()
        self.browser = HistoryBrowser(self.path)
        selected = self.browser.select(-1)
        for _ in range(20):
            selected = self.browser.select(-1)
        target = self.path.with_name("child.json")
        child = history.fork_history_snapshot(self.path, target, title=None, updated="fork-time",
            expected_revision=self.conv["history_revision"], through=selected)
        cutoff = selected["ordinal"]
        self.assertEqual([r["ordinal"] for r in child["messages"]], list(range(cutoff-7, cutoff+1)))
        self.assertEqual(len(history.current_history_rows(target)), cutoff+1)

    def test_prefix_cancellation_and_forged_endpoint_do_not_publish(self):
        selected = self.selected()
        target = self.path.with_name("child.json")
        for forged in (dict(selected, ordinal=2), dict(selected, digest="0"*64), dict(selected, conversation="other")):
            with self.assertRaises(history.HistoryError):
                history.fork_history_snapshot(self.path, target, title=None, updated="fork-time",
                    expected_revision=self.conv["history_revision"], through=forged)
        cancel = threading.Event()
        def cancelled_copy(*args):
            cancel.set()
        with patch("motoko_core.message_parts.copy_fork_assets", cancelled_copy), self.assertRaises(InterruptedError):
            history.fork_history_snapshot(self.path, target, title=None, updated="fork-time",
                expected_revision=self.conv["history_revision"], through=selected, cancel_event=cancel)
        self.assertFalse(history.history_path(target).exists())
        self.assertFalse(target.exists())
        self.assertFalse(list(self.path.parent.glob(".fork-*")))

    def test_prefix_images_and_memory_revision_proof_are_independent_of_parent(self):
        from chatgpt_import_test import png
        from motoko_core import message_parts as images, conversation_revisions as revisions
        from motoko_core.history_search import RecallBudget
        from motoko_core.memory_sources import revision
        first, later = images.store_image(self.path,png(20)), images.store_image(self.path,png(90))
        for index, image in ((0,first),(2,later)):
            row = self.conv['messages'][index]
            row.update(parts_schema=images.SCHEMA,parts=[{'type':'text','text':row['content']},image])
        self.save()
        self.browser = HistoryBrowser(self.path)
        selected = self.selected()
        self.assertTrue(revisions.remember_loaded_revision(self.path,self.conv))
        target = self.path.with_name('child.json')
        child = history.fork_history_snapshot(self.path,target,title=None,updated='fork-time',
            expected_revision=self.conv['history_revision'],through=selected)
        self.assertEqual(images.read_image(target,first),png(20))
        self.assertEqual(list(images.assets_dir(target).glob('*')), [images.assets_dir(target)/first['sha256']])
        proof, _ = revisions.read_revision(target,RecallBudget())
        self.assertEqual(proof,revision(child,'conversation'))
        self.assertNotEqual(proof,revision(self.conv,'conversation'))
        history.delete_history(self.path)
        self.assertEqual(images.read_image(target,first),png(20))


class MessageControlsTests(unittest.TestCase):
    def setUp(self):
        import motoko_regression as fixtures
        from motoko_tty import fake_tui
        self.enterContext(fixtures.isolated_state())
        self.enterContext(patch.object(fixtures, "SOURCE", pathlib.Path(__file__).resolve().parents[1] / "motoko"))
        self.native = fixtures.load_motoko()
        self.ui = fake_tui(self.native, 1)
        self.ui.write = lambda value: None
        self.ui.conv["messages"] = [{"role": "user", "content": "Synthetic question"},
                                    {"role": "assistant", "content": "Synthetic answer"}]
        self.native.save_conversation(self.ui.conv)
        self.ui.input_buffer, self.ui.cursor = "Existing draft", 4
        self.ui.pasted_spans = [(5, 12)]
        self.ui.maybe_start_queued_prompt = lambda: False

    def select(self):
        self.ui.handle_key("shift-up")
        self.assertEqual(self.ui.selected_message["ordinal"], 1)

    def action(self, name):
        self.ui.handle_key("/")
        for char in name:
            self.ui.handle_key(char)
        self.ui.handle_key("\r")

    def test_fragmented_shift_keys_and_navigation_preserve_draft_without_preemption(self):
        before = (self.ui.input_buffer, self.ui.cursor, list(self.ui.pasted_spans))
        decoder = TerminalInput()
        for index, byte in enumerate(b"\x1b[1;2A"):
            decoder.feed(bytes([byte]), index*.001)
            key = decoder.pop(index*.001)
            if index < 5:
                self.assertIsNone(key)
        self.assertEqual(key, "shift-up")
        with patch.object(self.ui, "preempt_automatic_study_for_input") as preempt:
            self.ui.handle_terminal_key(key)
            preempt.assert_not_called()
        self.ui.handle_key("/")
        self.ui.handle_key("escape")
        self.ui.handle_key("escape")
        self.assertEqual((self.ui.input_buffer, self.ui.cursor, self.ui.pasted_spans), before)
        self.assertIsNone(self.ui.overlay_lines)

    def test_shift_selection_is_delivered_through_an_actual_private_pty(self):
        import pty
        import tty
        master, slave = pty.openpty()
        try:
            tty.setraw(slave)
            self.ui.stdin_fd = slave
            os.write(master,b'\x1b[1;2A')
            key = self.ui.read_key()
            self.assertEqual(key,'shift-up')
            self.ui.handle_terminal_key(key)
            self.assertEqual(self.ui.selected_message['ordinal'],1)
            self.assertEqual(self.ui.input_buffer,'Existing draft')
            os.write(master,b'\x1b[1;2B')
            self.ui.handle_terminal_key(self.ui.read_key())
            self.assertIsNone(self.ui.overlay_lines)
            self.assertEqual(self.ui.pasted_spans,[(5,12)])
        finally:
            os.close(master)
            os.close(slave)

    def test_quote_and_pasted_commands_are_literal_editable_draft_only(self):
        before = copy.deepcopy(self.ui.conv)
        self.select()
        self.action("quote")
        self.assertEqual(self.ui.input_buffer, "Exis> Synthetic answer\nting draft")
        self.assertEqual(self.ui.conv, before)
        self.assertFalse(self.ui.pending_prompts)
        self.select()
        self.ui.handle_key("/")
        self.ui.handle_paste(Paste("/fork\n/speak"))
        self.assertIn("/fork\n/speak", self.ui.input_buffer)
        self.assertEqual(self.ui.conv, before)

    def test_copy_is_explicit_and_current_text_only(self):
        from motoko_core import message_controls
        before = self.ui.input_buffer
        with patch.object(message_controls, "copy_text") as copied:
            self.select()
            copied.assert_not_called()
            self.action("copy")
            copied.assert_called_once_with("Synthetic answer", self.ui.write)
        self.assertEqual(self.ui.input_buffer, before)

    def test_fork_requires_preview_and_keeps_original_global_fork(self):
        self.select()
        with patch.object(self.ui, "run_blocking_command") as run:
            self.action("fork")
            run.assert_not_called()
            self.assertIn("Later turns are excluded", self.ui.message_confirmation[1]["preview"])
            self.ui.handle_key("escape")
            run.assert_not_called()
            self.action("fork")
            self.ui.handle_key("\r")
            worker = run.call_args.args[1]
            identifier = worker()
            child = self.native.load_conversation_exact(identifier)
            self.assertEqual(child["fork_origin"]["selected_endpoint"]["ordinal"], 1)
            run.reset_mock()
            self.ui.fork_current_conversation(None)
            identifier = run.call_args.args[1]()
            whole = self.native.load_conversation_exact(identifier)
            self.assertNotIn("selected_endpoint", whole["fork_origin"])

    def test_selected_speech_needs_fresh_canonical_validation(self):
        import queue
        self.ui.voice_server = SimpleNamespace(directory=pathlib.Path("b"*32))
        self.select()
        self.action("speak")
        output = queue.Queue()
        self.ui.respond_voice_request({"operation": "answer.get"}, output)
        answer = output.get_nowait()
        self.assertEqual(answer["text"], "Synthetic answer")
        self.assertTrue(answer["play_request"])
        self.ui.conv["messages"][1]["content"] = "Source correction"
        self.native.save_conversation(self.ui.conv)
        self.ui.respond_voice_request({"operation": "answer.get"}, output)
        self.assertIsNone(output.get_nowait())
        self.assertIsNone(self.ui.history_speech)

    def test_local_archive_busy_preserves_selection_until_revalidated(self):
        import queue
        from motoko_core.state import exclusive_file_lock
        self.ui.voice_server = SimpleNamespace(directory=pathlib.Path('a'*32))
        self.select();self.action('speak')
        selected = self.ui.history_speech
        outgoing = queue.Queue()
        with exclusive_file_lock(history._lock(self.native.conversation_path(self.ui.conv['id']))):
            self.ui.respond_voice_request({'operation':'answer.get'},outgoing)
            self.assertEqual(outgoing.get_nowait(),{'busy':True})
            self.assertIs(self.ui.history_speech,selected)
        self.ui.respond_voice_request({'operation':'answer.get'},outgoing)
        self.assertEqual(outgoing.get_nowait()['text'],'Synthetic answer')

    def test_busy_local_message_actions_refuse_without_crashing_or_changing_the_draft(self):
        from motoko_core.state import exclusive_file_lock
        self.ui.voice_server = SimpleNamespace(directory=pathlib.Path('a'*32))
        self.select()
        for action in ('copy','quote','speak'):
            selected = dict(self.ui.selected_message)
            before = self.ui.input_buffer
            with exclusive_file_lock(history._lock(self.native.conversation_path(self.ui.conv['id']))):
                self.action(action)
            self.assertEqual(self.ui.input_buffer,before)
            self.assertEqual(self.ui.selected_message,selected)
            self.assertIsNone(getattr(self.ui,'history_speech',None))

    def test_reopening_history_clears_the_previous_speech_target(self):
        self.ui.voice_server = SimpleNamespace(directory=pathlib.Path('f'*32))
        self.select()
        self.action('speak')
        self.assertIsNotNone(self.ui.history_speech)
        self.ui.open_history_browser()
        self.assertIsNone(self.ui.history_speech)

    def test_pink_and_selected_white_respect_terminal_color_capability(self):
        from motoko_core import terminal
        with patch.object(terminal, "color_enabled", return_value=True), patch.dict(os.environ, {"TERM":"foot"}):
            self.assertIn("38;5;205", terminal.assistant_marker("purple"))
            self.assertNotIn("205", terminal.assistant_marker("green"))
            self.assertIn("37;1", terminal.assistant_marker("purple", selected=True))
        with patch.object(terminal, "color_enabled", return_value=False):
            self.assertEqual(terminal.assistant_marker("purple", selected=True), "› ")
        for text in (self.native.format_help(), self.native.format_tips()):
            for control in ("Shift+Up/Down", "Speak", "Fork", "Quote"):
                self.assertIn(control,text)

    def test_restricted_backend_without_canonical_resolver_refuses_cached_replay(self):
        import queue
        from motoko_core.remote_messages import RemoteBackend
        self.ui.backend = RemoteBackend(lambda *args: None, authenticated=True)
        self.ui.voice_server = SimpleNamespace(directory=pathlib.Path("e"*32))
        self.ui.voice_answer = {"session":"e"*32,"conversation":self.ui.conv['id'],
                                "turn":"legacy-completed","text":"Legacy visible answer"}
        outgoing = queue.Queue()
        self.ui.respond_voice_request({"operation":"answer.get"},outgoing)
        self.assertIsNone(outgoing.get_nowait())
        self.assertNotIn('resolve_voice_answer', self.ui.backend.view_hooks)


if __name__ == "__main__":
    unittest.main()
