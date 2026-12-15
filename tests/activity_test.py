#!/usr/bin/env python3
"""Synthetic activity/transport/terminal checks; never open operator state."""
import concurrent.futures
import contextlib
import io
import itertools
import json
import os
import pathlib
import pty
import subprocess
import sys
import tempfile
import termios
import threading
import time
import tty
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from motoko_core import activity
from motoko_core.paste import TerminalInput
from motoko_core.terminal import display_width, strip_ansi
from motoko_core.tui_render import ActivityView, activity_display_lines
from motoko_tty import fake_tui, load_motoko, read_available, set_winsz


MARKER = "synthetic-reasoning-only"


class ActivityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {
            "MOTOKO_STATE_HOME": str(self.root / "state"),
            "MOTOKO_CONFIG_HOME": str(self.root / "config"),
            "MOTOKO_BACKGROUND_STUDY": "0", "NO_COLOR": "1",
        }))
        self.m = load_motoko()

    def test_recording_stop_shows_transcription_and_total_time_in_native_status(self):
        master, slave = pty.openpty()
        try:
            ui = fake_tui(self.m, slave)
            ui.voice_server = SimpleNamespace(directory=self.root)
            before = (ui.input_buffer, ui.cursor, list(ui.pending_prompts))
            job = dict(token='a'*32, sequence=1, kind='asr', session=self.root.name,
                       conversation=ui.conv['id'], phase='recording', pending=True, elapsed=60)
            for phase, elapsed, label, duration, hint in (
                    ('recording', 60, 'Recording', '1m 00s recorded', 'F9 stops recording'),
                    ('preparing', 61, 'Preparing transcription', '1m 01s total', 'F9 cancels transcription'),
                    ('queued', 62, 'Waiting to transcribe', '1m 02s total', 'F9 cancels transcription'),
                    ('running', 80, 'Transcribing', '1m 20s total', 'F9 cancels transcription'),
                    ('uncertain', 90, 'Checking transcription status', '1m 30s total', 'F9 checks status')):
                with self.subTest(phase=phase), patch('time.monotonic', return_value=100):
                    ui.voice_operation({'operation':'notice','value':{
                        'text':'', 'job':{**job, 'phase':phase, 'elapsed':elapsed},
                        'progress_only':True}})
                    status = ui.current_voice_status()
                    self.assertIn(label, status)
                    self.assertIn(duration, status)
                    self.assertIn(hint, status)
                    self.assertNotIn('Dictation running', status)
                    self.assertIn(label, strip_ansi('\n'.join(ui.status_display(160))))
                    if phase != 'recording':
                        self.assertNotIn('recorded', status)
                        self.assertNotIn('F9 stops recording', status)
            self.assertEqual((ui.input_buffer, ui.cursor, list(ui.pending_prompts)), before)
        finally:
            os.close(master); os.close(slave)

    def test_microphone_history_and_speech_status_follow_f6_and_short_terminal_layout(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        ui = fake_tui(self.m, slave)
        ui.voice_server = SimpleNamespace(directory=self.root)
        ui.generating = True
        ui.activity_feed = activity.ActivityFeed()
        sink = ui.activity_feed.sink('Chat')
        sink('model', 'call', 'Preparing reply')
        sink('reasoning', 'call', MARKER)
        job = dict(token='a'*32, sequence=1, kind='asr', session=self.root.name,
                   conversation=ui.conv['id'], phase='recording', pending=True, elapsed=4)

        def notice(job, text=''):
            return ui.voice_operation({'operation': 'notice', 'value': {
                'job': job, 'text': text, 'progress_only': not text}})

        ping = ui.voice_operation({'operation': 'ping'})
        self.assertIn('speech-meter-v1', ping['features'])
        notice({**job, 'mic_levels': [0, 2, 7]}, 'Recording: synthetic microphone')
        with patch.dict(os.environ, {'TERM': 'linux'}):
            hidden = strip_ansi('\n'.join(ui.status_display(120)))
            self.assertIn('Mic: .-@', hidden)
            self.assertIn('Activity: Chat · Preparing reply', hidden)
            self.assertIn('Recording: synthetic microphone', hidden)
            self.assertNotIn(MARKER, hidden)

            ui.handle_key('f6')
            output = []
            ui.write = output.append
            ui.draw_activity_sidebar(119, 24)
            sidebar = strip_ansi(''.join(output))
            self.assertIn('Speech: Recording', sidebar)
            self.assertIn(MARKER, sidebar)
            self.assertNotIn('Mic: ', sidebar)
            footer = strip_ansi('\n'.join(ui.status_display(76)))
            self.assertIn('Mic: .-@', footer)
            self.assertNotIn('Speech: ', footer)

            set_winsz(slave, 12, 40)
            ui.input_buffer = '\n'.join(['draft'] * 4)
            ui.cursor = len(ui.input_buffer)
            rows, _, _ = ui.bottom_area_frame(39, 12)
            tight = strip_ansi('\n'.join(rows))
            self.assertLessEqual(len(rows), 12)
            self.assertIn('Mic: .-@', tight)
            self.assertIn('Speech: Recording', tight)
            notice({**job, 'mic_levels': [0, 2, 7]}, 'Capture status ' * 16)
            ui.handle_key('f6')
            rows, _, _ = ui.bottom_area_frame(39, 12)
            self.assertLessEqual(len(rows), 12)
            self.assertIn('Mic: .-@', rows)

        with patch.dict(os.environ, {'TERM': 'foot'}):
            self.assertEqual(ui.microphone_status(20), 'Mic: ·▃█')
        with patch('time.monotonic', return_value=ui.voice_job_received + 2):
            self.assertEqual(ui.microphone_status(40), 'Mic: waiting for samples')
        for levels in ([True], [-1], [8], [0] * 25, 'not levels'):
            with self.subTest(levels=levels), self.assertRaises(ValueError):
                notice({**job, 'mic_levels': levels})
        notice({**job, 'phase': 'running'})
        self.assertEqual(ui.microphone_status(40), '')
        notice({**job, 'sequence': 2, 'mic_levels': [7]})
        ui.conv['id'] = 'different-conversation'
        self.assertEqual(ui.microphone_status(40), '')

    def test_pending_speech_snapshot_survives_commands_feed_churn_scroll_and_view_changes(self):
        master, slave = pty.openpty()
        try:
            ui = fake_tui(self.m, slave)
            ui.voice_server = SimpleNamespace(directory=self.root)
            job = dict(token='a'*32, sequence=1, kind='tts', session=self.root.name,
                       conversation=ui.conv['id'], phase='running', pending=True, elapsed=80)
            def notice(job, text='', progress_only=True):
                return ui.voice_operation({'operation':'notice','value':{
                    'text':text,'job':job,'progress_only':progress_only}})
            self.assertIn('speech-job-status-v1', ui.voice_operation({'operation':'ping'})['features'])
            notice(job,'TTS running',False)
            ui.status = 'Model changed'
            self.assertIn('TTS running',strip_ansi('\n'.join(ui.status_display(100))))
            ui.show_voice_notice('Another voice notice')
            self.assertIn('TTS running',ui.current_voice_status())
            ui.activity_feed = activity.ActivityFeed()
            for n in range(200):
                ui.activity_feed.sink('Reasoning')('delta','',f'Synthetic reasoning {n}\n')
            ui.activity_visible = True
            entries = ui.activity_snapshot()[1]
            view = ui.get_activity_view();view.render(entries,38,12);view.page(entries,-1)
            output=[];ui.write=output.append;ui.draw_activity_sidebar(120,12)
            self.assertIn('TTS running',strip_ansi(''.join(output)))
            self.assertTrue(view.scroll)
            ui.terminal_size = lambda: os.terminal_size((80,30))
            self.assertIn('TTS running',strip_ansi('\n'.join(ui.bottom_area_frame(79,30)[0])))
            ui.conv['id'] = 'different-conversation'
            self.assertIn('another conversation',ui.current_voice_status())
            notice(job,'Late old conversation speech notice',False)
            self.assertNotIn('Late old',json.dumps(ui.activity_snapshot()[1]))
            self.assertFalse(notice({**job,'sequence':1,'token':'b'*32})['shown'])
            with self.assertRaises(ValueError):notice({**job,'session':'wrong'})
            with self.assertRaises(ValueError):notice({**job,'phase':'arbitrary-command'})
            notice({**job,'phase':'completed','pending':False})
            self.assertNotIn('TTS running',ui.current_voice_status())
            ui.conv['id']=job['conversation']
            notice({**job,'phase':'cancelled','pending':False})
            self.assertIn('cancelled',ui.current_voice_status())
            self.assertNotIn('running',ui.current_voice_status())
            snapshot=ui.voice_operation({'operation':'draft.get'})
            offer={'snapshot':snapshot,'text':'Synthetic dictation','offer_id':'d'*32}
            self.assertTrue(ui.voice_operation({'operation':'draft.offer','value':offer})['pending'])
            ui.voice_pending=None  # User inserted or explicitly discarded it.
            self.assertFalse(ui.voice_operation({'operation':'draft.offer','value':offer})['pending'])
        finally:
            os.close(master);os.close(slave)

    def test_speech_uses_f6_and_survives_remote_feed_updates_without_changing_draft(self):
        from motoko_core.remote_application import ApplicationBackend
        master, slave = pty.openpty()
        try:
            ui = fake_tui(self.m, slave)
            ui.voice_server = SimpleNamespace(directory=self.root)
            ui.activity_feed = activity.ActivityFeed()
            ui.activity_visible = False
            before = (ui.input_buffer, ui.cursor)
            ui.voice_operation({'operation':'notice', 'value':'Speech paused; F10 resumes'})
            self.assertIn('Speech paused', strip_ansi('\n'.join(ui.status_display(100))))
            ui.toggle_activity(True)
            self.assertNotIn('Speech paused', strip_ansi('\n'.join(ui.status_display(100))))
            remote = object.__new__(ApplicationBackend)
            remote.display_sequence = 0
            remote.fields, remote.callbacks = {}, {}
            remote.server_messages = []
            remote.prompt = remote.prompt_draft_job = remote.completion = None
            row = {'key':'synthetic', 'kind':'phase', 'title':'Remote reasoning', 'text':''}
            remote.apply_state(ui, {'kind':'state', 'sequence':1, 'fields':{'activity':[row]},
                                    'reset':False, 'messages':[], 'message_count':0})
            entries = ui.activity_snapshot()[1]
            self.assertEqual(ui.activity_feed.snapshot()[1], [row])
            self.assertIn('Speech paused', json.dumps(entries))
            self.assertEqual(entries[-1]['title'], 'Remote reasoning')
            ui.voice_operation({'operation':'notice', 'value':'Speech resumed'})
            self.assertIn('Speech resumed', ui.activity_snapshot()[1][-1]['title'])
            ui.voice_operation({'operation':'notice', 'value':'Speech paused; F10 resumes'})
            output = []
            ui.write = output.append
            ui.draw_activity_sidebar(119, 12)
            self.assertIn('Speech paused', strip_ansi(''.join(output)))
            # Narrow terminals and activity paging consume the same merged feed.
            self.assertIn('Speech paused', strip_ansi('\n'.join(
                ui.get_activity_view().render(entries, 80, 6))))
            ui.toggle_activity(False)
            self.assertIn('Speech paused', strip_ansi('\n'.join(ui.status_display(100))))
            self.assertEqual((ui.input_buffer, ui.cursor), before)
            for number in range(200):
                ui.voice_operation({'operation':'notice', 'value':f'Queueing synthetic job {number}'})
            self.assertLessEqual(len(ui.activity_snapshot()[1]), activity.MAX_ENTRIES)
            ui.conv['id'] = 'another-synthetic-conversation'
            self.assertNotIn('Queueing', json.dumps(ui.activity_snapshot()[1]))
        finally:
            os.close(master)
            os.close(slave)

    def test_speech_status_survives_commands_busy_work_and_overlays(self):
        master, slave = pty.openpty()
        try:
            ui = fake_tui(self.m, slave)
            ui.voice_server = SimpleNamespace(directory=self.root)
            ui.voice_operation({'operation':'notice', 'value':'running'})
            self.assertEqual(ui.status, 'ready')
            for label, busy in (('/model', 'foreground_running'), ('/status', 'report_running'),
                                ('answering', 'generating'), ('memory', 'maintaining')):
                with self.subTest(label=label):
                    ui.status = label
                    setattr(ui, busy, 1)
                    for width in (40, 80, 120):
                        rows = ui.status_display(width)
                        self.assertIn('Speech: running', strip_ansi('\n'.join(rows)))
                        self.assertTrue(all(display_width(row) <= width for row in rows))
                    setattr(ui, busy, 0)
            ui.toggle_activity(True)
            self.assertNotIn('Speech: running', strip_ansi('\n'.join(ui.status_display(80))))
            self.assertIn('Speech · running', json.dumps(ui.activity_snapshot()[1], ensure_ascii=False))
            ui.open_overlay('Motoko help', '\n'.join('help row' for _ in range(50)))
            output = []
            ui.write = output.append
            ui.render_overlay_page(40, 12)
            self.assertIn('Speech: running', strip_ansi(''.join(output)))
            ui.close_overlay()
            ui.toggle_activity(False)
            self.assertIn('Speech: running', strip_ansi('\n'.join(ui.status_display(80))))
            snapshot = ui.voice_operation({'operation':'draft.get'})
            ui.voice_operation({'operation':'draft.offer', 'value':{
                'snapshot':snapshot, 'text':'Synthetic dictation.'}})
            self.assertNotIn('Speech: running', strip_ansi('\n'.join(ui.status_display(80))))
            self.assertIn('dictation ready', strip_ansi('\n'.join(ui.status_display(80))))
            ui.handle_key('f11')
            footer = strip_ansi('\n'.join(ui.status_display(80)))
            self.assertIn('dictation inserted', footer)
            self.assertNotIn('dictation ready', footer)
            ui.conv['id'] = 'different-synthetic-conversation'
            self.assertNotIn('Speech:', strip_ansi('\n'.join(ui.status_display(80))))
            ui.activity_snapshot()
            self.assertEqual(ui.current_voice_status(), '')
        finally:
            os.close(master)
            os.close(slave)

    def test_observed_structured_call_streams_reasoning_but_returns_only_content(self):
        route = {"route": "chat", "model": "synthetic", "context_tokens": 4096,
                 "endpoint": "http://127.0.0.1:1/v1/chat/completions"}
        requests = []
        @contextlib.contextmanager
        def response(route, payload, **kwargs):
            requests.append(payload)
            if payload["stream"]:
                events = [{"reasoning_content": MARKER}, {"content": '{"ok":'}, {"content": 'true}'}]
                raw = "".join("data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n" for delta in events)
                yield io.BytesIO((raw + "data: [DONE]\n\n").encode())
            else:
                yield io.BytesIO(json.dumps({"choices": [{"message": {"content": '{"ok":true}'}}]}).encode())
        self.stack.enter_context(patch.multiple(self.m,
            model_route_for_request=lambda *a, **k: (route, {}),
            model_route_residency_lease=lambda *a, **k: contextlib.nullcontext(),
            open_model_response=response))
        kwargs = dict(stream=False, echo=False, json_schema={"type": "object"}, max_tokens=128, timeout=3)
        messages = [{"role": "user", "content": "Synthetic JSON request"}]
        self.assertEqual(self.m.call_model(messages, **kwargs), '{"ok":true}')
        self.assertFalse(requests[-1]["stream"])
        feed = activity.ActivityFeed()
        with activity.observe(feed.sink("Working notes")):
            activity.phase("Synthesis")
            self.assertEqual(self.m.call_model(messages, **kwargs), '{"ok":true}')
        self.assertTrue(requests[-1]["stream"])
        self.assertEqual(requests[-1]["max_tokens"], 128)
        self.assertEqual(requests[-1]["json_schema"], requests[0]["json_schema"])
        self.assertIn(MARKER, json.dumps(feed.snapshot()[1]))
        for path in self.root.rglob("*"):
            if path.is_file():
                self.assertNotIn(MARKER.encode(), path.read_bytes(), path)
        self.assertFalse(activity.watching())

    def test_cancellation_and_source_guard_precede_reasoning_display(self):
        raw = ('data: ' + json.dumps({"choices": [{"delta": {"reasoning_content": MARKER}}]}) + '\n').encode()
        seen = []
        stop = threading.Event()
        stop.set()
        with self.assertRaisesRegex(RuntimeError, "__motoko_stopped__"):
            self.m.read_streaming_response(io.BytesIO(raw), echo=False, cancel_event=stop, on_reasoning=seen.append)
        def revoked():
            raise RuntimeError("source revoked")
        with self.assertRaisesRegex(RuntimeError, "source revoked"):
            self.m.read_streaming_response(io.BytesIO(raw), echo=False, source_guard=revoked, on_reasoning=seen.append)
        self.assertEqual(seen, [])

    def test_bounded_feed_concurrency_and_stale_worker_reset(self):
        feed = activity.ActivityFeed()
        old = feed.sink("old")
        with activity.observe(old), concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            def work(number):
                activity.phase(f"round {number}")
                sink = activity.model_reasoning(f"model-{number}")
                for _ in range(30):
                    sink(str(number) * 10000)
            futures = [pool.submit(activity.bind(work), i) for i in range(40)]
            for future in futures:
                future.result()
        _revision, rows = feed.snapshot()
        self.assertLessEqual(len(rows), activity.MAX_ENTRIES)
        self.assertLessEqual(sum(len(r["text"]) + len(r["title"]) for r in rows), activity.MAX_TOTAL_CHARS)
        self.assertTrue(any(r["text"] for r in rows))
        feed.clear()
        old("phase", "", "late event")
        self.assertEqual(feed.snapshot()[1], [])

    def test_isolated_worker_relay_is_bounded_nonblocking_and_not_stdout(self):
        feed = activity.ActivityFeed()
        with activity.observe(feed.sink("Memory")), activity.Relay() as relay:
            env = dict(os.environ)
            options = relay.configure(env)
            script = (
                "from motoko_core import activity\n"
                "with activity.observe_child():\n"
                " s = activity.model_reasoning('synthetic')\n"
                " for i in range(1000): s('synthetic-reasoning-only' * 200)\n"
                "print('[]')\n"
            )
            # Deliberately do not drain until the writer exits. A full buffer
            # must drop display deltas instead of deadlocking model completion.
            result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env,
                                    capture_output=True, text=True, timeout=5, **options)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "[]\n")
        self.assertIn(MARKER, json.dumps(feed.snapshot()[1]))

    def test_display_sanitizes_controls_and_wraps_unicode(self):
        rows = [{"title": "Chat · test", "text": MARKER + "\x1b[2J\x1b]52;c;bad\x07\r\b界" * 50, "kind": "model"}]
        rendered = activity_display_lines(rows, 24, 12)
        self.assertLessEqual(len(rendered), 12)
        self.assertTrue(all(display_width(row) <= 24 for row in rendered))
        self.assertFalse(any(c in "\n".join(rendered) for c in "\x1b\x07\r\b"))

    def test_f6_decode_fragmentation_and_paste_remain_separate(self):
        for boundary in range(1, 5):
            decoder = TerminalInput()
            decoder.feed(b"\x1b[17~"[:boundary], 1)
            self.assertIsNone(decoder.pop(1))
            decoder.feed(b"\x1b[17~"[boundary:], 1)
            self.assertEqual(decoder.pop(1), "f6")

    def test_activity_keys_decode_fragmentation_and_preserve_paste(self):
        keys = {b"\x1b[5;3~": "alt-pageup", b"\x1b[6;3~": "alt-pagedown",
                b"\x1b\x1b[5~": "alt-pageup", b"\x1b\x1b[6~": "alt-pagedown",
                b"\x1b[1;3F": "alt-end", b"\x1b[4;3~": "alt-end",
                b"\x1b\x1b[F": "alt-end", b"\x1b\x1b[4~": "alt-end", b"\x1b\x1bOF": "alt-end",
                b"\x1bf": "word-right", b"\x1bF": "word-right",
                b"\x1b[5~": "pageup", b"\x1b[6~": "pagedown"}
        for raw, key in keys.items():
            for boundary in range(1, len(raw)):
                decoder = TerminalInput()
                decoder.feed(raw[:boundary], 1)
                self.assertIsNone(decoder.pop(1), (raw, boundary))
                decoder.feed(raw[boundary:] + b"x", 1)
                self.assertEqual(decoder.pop(1), key)
                self.assertEqual(decoder.pop(1), "x")
        decoder = TerminalInput()
        raw = b"\x1b[5;3~\x1b[1;3F\x1bf"
        decoder.feed(b"\x1b[200~" + raw + b"\x1b[201~", 1)
        self.assertEqual(decoder.pop(1), "paste-start")
        self.assertEqual(decoder.pop(1).text, raw.decode())

    def test_reading_snapshot_survives_stream_growth_eviction_and_resize(self):
        entries = [{"title": "Synthetic call", "text": "\n".join(f"line-{i:03}" for i in range(80))}]
        view = ActivityView()
        live = view.render(entries, 32, 12)
        view.page(entries, -1)
        held = view.render(entries, 32, 12)
        self.assertNotEqual(live, held)
        self.assertIn("↑ reading earlier", "\n".join(held))
        entries[0]["text"] += "\nNEW live text"
        self.assertEqual(view.render(entries, 32, 12), held)
        self.assertEqual(view.render([], 32, 12), held)
        self.assertLessEqual(len(view.render(entries, 40, 6)), 6)
        for _ in range(100):
            view.page(entries, -1)
        top = view.render(entries, 32, 12)
        self.assertIn("line-000", "\n".join(top))
        view.page(entries, -1)
        self.assertEqual(view.render(entries, 32, 12), top)
        for _ in range(100):
            view.page(entries, 1)
        self.assertIsNone(view.entries)
        self.assertIn("NEW live text", "\n".join(view.render(entries, 32, 12)))
        self.assertNotIn("F6", "\n".join(live))
        self.assertNotIn("Alt+", "\n".join(held))

    def test_activity_navigation_preserves_draft_and_background_work(self):
        ui = fake_tui(self.m, -1)
        ui.activity_feed = activity.ActivityFeed()
        ui.activity_visible = True
        sink = ui.activity_feed.sink("Synthetic")
        sink("model", "call", "Reasoning")
        sink("reasoning", "call", "\n".join(f"row-{i}" for i in range(100)))
        ui.get_activity_view().render(ui.activity_feed.snapshot()[1], 32, 12)
        ui.input_buffer, ui.cursor = "unfinished draft", 4
        ui.last_input_at = 123
        ui.preempt_automatic_study_for_input = lambda: self.fail("display key preempted work")
        conv = json.dumps(ui.conv, sort_keys=True)
        ui.handle_terminal_key("alt-pageup")
        self.assertGreater(ui.get_activity_view().scroll, 0)
        for key in ("alt-pagedown", "alt-pageup", "alt-end"):
            ui.handle_terminal_key(key)
        self.assertIsNone(ui.get_activity_view().entries)
        self.assertEqual(ui.last_input_at, 123)
        self.assertEqual((ui.input_buffer, ui.cursor), ("unfinished draft", 4))
        self.assertEqual(json.dumps(ui.conv, sort_keys=True), conv)
        ui.handle_key("alt-pageup")
        ui.toggle_activity(False)
        self.assertIsNone(ui.get_activity_view().entries)

    def test_alt_word_navigation_with_activity_open_and_closed(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        tty.setraw(slave)
        ui = fake_tui(self.m, slave)
        ui.input_buffer, ui.cursor = "one two three", 4
        view = ui.get_activity_view()
        entries = [{"title": "Reasoning", "text": "\n".join(f"row-{i}" for i in range(100))}]
        view.render(entries, 32, 12)

        for pane_visible in (True, False):
            with self.subTest(pane_visible=pane_visible):
                os.write(master, b"\x1b[17~")
                ui.handle_ready_input(0.05)
                self.assertEqual(ui.activity_visible, pane_visible)
                if pane_visible:
                    view.page(entries, -1)
                    self.assertGreater(view.scroll, 0)
                scroll = view.scroll
                for raw, cursor in ((b"\x1bf", 7), (b"\x1bb", 4)):
                    os.write(master, raw)
                    ui.handle_ready_input(0.05)
                    self.assertEqual(ui.cursor, cursor)
                    self.assertEqual(ui.input_buffer, "one two three")
                    self.assertEqual(view.scroll, scroll)

    def test_background_loop_classifies_interruptions_and_resumes(self):
        # Execute the real loop synchronously with a controlled clock. No
        # sleeps, live endpoints, or operator state are needed to reach it.
        for cause in ("input", "stop", "paused", "failure", "timeout"):
            with self.subTest(cause=cause):
                ui = fake_tui(self.m, -1)
                ui.last_input_at = 0
                events, jobs, calls = [], [], []
                ui.put_event = events.append
                ui.jobs = SimpleNamespace(start_thread=lambda **kw: jobs.append(kw))

                def step(*args, cancel_event=None, **kwargs):
                    calls.append(cancel_event)
                    if len(calls) == 2:
                        ui.running = False
                        return ["synthetic work resumed"]
                    if cause == "input":
                        ui.preempt_automatic_study_for_input()
                        self.m.raise_if_cancelled(cancel_event)
                    if cause == "stop":
                        ui.study_loop_cancel_event.set()
                        self.m.raise_if_cancelled(cancel_event)
                    if cause == "paused":
                        raise self.m.WorkPaused("synthetic pause")
                    if cause == "timeout":
                        raise TimeoutError("synthetic timeout")
                    # A simultaneous input event must not disguise an
                    # unrelated exception as a normal cancellation.
                    ui.preempt_automatic_study_for_input()
                    raise RuntimeError("synthetic failure")

                ticks = itertools.count(0, 1000)
                with patch.dict(os.environ, {"MOTOKO_BACKGROUND_STUDY": "1"}), \
                     patch.object(self.m.time, "monotonic", side_effect=lambda: next(ticks)), \
                     patch.object(self.m.time, "sleep"), \
                     patch.object(self.m, "background_study_step", side_effect=step):
                    ui.start_study_loop()
                    jobs[0]["target"]()
                errors = [event for event in events if event[0] == "study_error"]
                if cause in {"input", "stop", "paused"}:
                    self.assertEqual(errors, [])
                    expected = ("background study yielded to input" if cause == "input" else
                                "background study paused by request" if cause == "stop" else "synthetic pause")
                    self.assertIn(("study_done", [expected]), events)
                else:
                    self.assertEqual(len(errors), 1)
                    self.assertIn("synthetic " + cause, errors[0][1])
                self.assertEqual(len(calls), 1 if cause == "stop" else 2)
                self.assertIsNone(ui.study_step_cancel_event)
                if cause != "stop":
                    self.assertIsNot(calls[0], calls[1])
                    self.assertFalse(calls[1].is_set())
                    self.assertIn(("study_done", ["synthetic work resumed"]), events)

    def test_sidebar_toggle_resize_typing_overlay_and_scrollback_order(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        set_winsz(slave, 24, 120)
        ui = fake_tui(self.m, slave)
        ui.activity_feed = activity.ActivityFeed()
        ui.activity_visible = True
        ui.input_buffer, ui.cursor = "draft", 5
        ui.activity_worker("Recall", lambda: activity.model_reasoning("synthetic")(MARKER))()
        old_tty = termios.tcgetattr(slave)
        self.addCleanup(termios.tcsetattr, slave, termios.TCSADRAIN, old_tty)
        tty.setcbreak(slave)
        ui.render()
        output = read_available(master)
        self.assertIn("Activity", output)
        self.assertIn(MARKER, output)
        self.assertTrue(ui.activity_painted)
        captured = []
        real_write = ui.write
        ui.write = captured.append
        ui.append("assistant", "Synthetic finished answer")
        ui.render()
        # Erase sidebar before a terminal scroll; reasoning only reappears
        # after the transcript and composer are painted.
        appended = next(i for i, part in enumerate(captured) if "Synthetic finished answer" in part)
        self.assertTrue(any("\0337" in part and "\033[K" in part for part in captured[:appended]))
        self.assertNotIn(MARKER, "".join(captured[:appended + 1]))
        ui.write = real_write
        ui.study_step_cancel_event = threading.Event()
        idle_since = ui.last_input_at
        for fragment in (b"\x1b[1", b"7~"):
            os.write(master, fragment)
            ui.handle_ready_input(0.05)
        self.assertFalse(ui.study_step_cancel_event.is_set())
        self.assertEqual(ui.last_input_at, idle_since)
        ui.render_input_echo()
        output = read_available(master)
        self.assertFalse(ui.activity_visible)
        self.assertNotIn(MARKER, output)
        self.assertEqual(ui.input_buffer, "draft")
        ui.handle_command("/activity on")
        ui.open_overlay("Test report", "Safe report")
        ui.render()
        self.assertNotIn(MARKER, read_available(master))
        ui.close_overlay()
        set_winsz(slave, 20, 70)
        ui.render()
        output = read_available(master)
        self.assertIn(MARKER, output)
        self.assertFalse(ui.activity_painted)
        self.assertEqual(ui.input_buffer, "draft")
        self.assertNotIn(MARKER, json.dumps(ui.conv))
        self.assertNotIn(MARKER, json.dumps(ui.messages))
        os.write(master, b"x")
        ui.handle_ready_input(0.05)
        self.assertTrue(ui.study_step_cancel_event.is_set())
        self.assertEqual(ui.input_buffer, "draftx")
        ui.reset_conversation_view()
        self.assertEqual(ui.activity_feed.snapshot()[1], [])

    def test_activity_starts_hidden_and_f6_enables_it(self):
        with patch.object(self.m.MotokoTui, "refresh_display_cache", create=True), \
             patch.object(self.m, "resume_interrupted_maintenance", return_value=(False, "")), \
             patch.object(self.m, "queued_memory_proposal_count", return_value=0):
            ui = self.m.MotokoTui(self.m.new_conversation("Synthetic default"))
        self.assertFalse(ui.activity_visible)
        ui.handle_key("f6")
        self.assertTrue(ui.activity_visible)

    def test_paged_archive_browsing_preserves_draft_and_live_transcript(self):
        from motoko_core.episodic_history import save_history_snapshot, load_history_snapshot
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        set_winsz(slave, 24, 100)
        ui = fake_tui(self.m, slave)
        path = self.m.conversation_path(ui.conv["id"])
        ui.conv["messages"] = [{"role": "user", "content": f"archived-{i:04d}"} for i in range(80)]
        save_history_snapshot(ui.conv, path, updated="synthetic", rollover={
            "summary": "synthetic", "retained_message_count": 2, "reason": "test"})
        ui.conv = load_history_snapshot(path)
        ui.messages = ui.seed_messages(ui.conv)
        ui.input_buffer, ui.cursor = "unfinished draft", 4
        snapshot = json.dumps(ui.conv, sort_keys=True)
        captured = []
        ui.write = captured.append
        with patch.object(self.m, "call_model", side_effect=AssertionError("browsing called a model")):
            ui.handle_key("pageup")
            for _ in range(100):
                ui.render()
                if "archived-0000" in captured[-1]:
                    break
                ui.handle_key("pageup")
            self.assertIn("archived-0000", captured[-1])
            self.assertTrue(any("\033[?1049h" in part for part in captured))
            # Resize and walk forward through pages that were evicted.
            set_winsz(slave, 18, 64)
            for _ in range(100):
                ui.handle_key("pagedown")
                ui.render()
                if "archived-0079" in captured[-1]:
                    break
            self.assertIn("archived-0079", captured[-1])
            ui.handle_key("escape")
        self.assertTrue(any("\033[?1049l" in part for part in captured))
        self.assertIsNone(ui.history_browser)
        self.assertIsNone(ui.overlay_lines)
        self.assertEqual((ui.input_buffer, ui.cursor), ("unfinished draft", 4))
        self.assertEqual(json.dumps(ui.conv, sort_keys=True), snapshot)
        self.assertNotIn("archived-0000", json.dumps(ui.messages))


if __name__ == "__main__":
    unittest.main()
