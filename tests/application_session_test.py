"""Real framed sockets and native canonical effects, using only synthetic state."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
import uuid
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
import motoko_regression as fixtures
from motoko_core.application_session import ApplicationSession
from motoko_core.application_wire import Channel, DisplayPublisher
from motoko_core.remote_application import RemoteApplication


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(fixtures.isolated_state())
        self.enterContext(patch.object(fixtures, 'SOURCE', ROOT/'motoko'))
        self.native = fixtures.load_motoko()
        self.server = ApplicationSession(self.native)
        # Background service scheduling is covered by controller/runtime tests.
        # This fixture owns a deterministic transport, not a GPU worker.
        self.server.controller.start_session_services = lambda: None
        self.cancelled = threading.Event()
        self.left, self.right = socket.socketpair()
        self.addCleanup(self.left.close)
        self.addCleanup(self.right.close)
        self.server_channel = Channel(self.left.fileno(), self.left.fileno())
        self.client_channel = Channel(self.right.fileno(), self.right.fileno())
        self.failures = []
        def run():
            try:
                self.server.run(self.server_channel, cancelled=self.cancelled, max_seconds=20)
            except (EOFError, BrokenPipeError):
                pass
            except BaseException as error:
                self.failures.append(error)
        self.thread = threading.Thread(target=run)
        self.thread.start()
        hello = self.client_channel.receive(2)
        initial = self.client_channel.receive(2)
        self.ui = RemoteApplication(self.client_channel, hello, initial, close=self.close_socket)
        self.ui.write = lambda text: None
        self.ui.terminal_size = lambda: os.terminal_size((100,24))
        self.ui.start_session_services()
        self.addCleanup(self.stop)

    def close_socket(self):
        with contextlib.suppress(OSError):
            self.right.shutdown(socket.SHUT_RDWR)

    def stop(self):
        self.cancelled.set()
        self.ui.close_backend()
        self.thread.join(4)
        self.assertFalse(self.thread.is_alive())
        self.assertEqual(self.failures, [])

    def until(self, condition):
        deadline = time.monotonic()+5
        while time.monotonic() < deadline:
            self.ui.drain_events()
            if condition():
                return
            time.sleep(.01)
        self.fail('application session did not reach expected state')

    def command(self, text):
        self.ui.handle_command(text)
        self.until(lambda: not self.ui.backend.callbacks and not self.server.controller.report_running
                   and not self.server.controller.command_work_running())

    def seed_message(self):
        app=self.server.controller
        app.conv['messages']=[{'role':'user','content':'Synthetic source statement for memory review.'}]
        self.native.save_conversation(app.conv)
        app.reset_conversation_view()

    def seed_selected_history(self):
        app = self.server.controller
        app.conv['messages'] = [{'role':'user','content':'Synthetic earlier question'},
            {'role':'assistant','content':'Synthetic earlier answer'},
            {'role':'user','content':'Synthetic later turn'}]
        self.native.save_conversation(app.conv)
        app.reset_conversation_view()
        self.until(lambda: any(row.get('content')=='Synthetic later turn' for row in self.ui.messages))
        self.ui.input_buffer, self.ui.cursor = 'Unsent draft', 3
        self.ui.handle_key('shift-up')
        self.until(lambda: getattr(self.ui,'selected_message',None) is not None)
        self.ui.handle_key('shift-up')
        self.until(lambda: self.ui.selected_message['ordinal']==1)

    def selected_action(self, name):
        self.ui.handle_key('/')
        for char in name:
            self.ui.handle_key(char)
        self.ui.handle_key('\r')

    def test_remote_proposals_send_only_count_until_open_and_clear_after_review(self):
        app = self.server.controller
        fixtures.seed_memory_proposals(self.native, app.conv)
        self.until(lambda: self.ui.conv.get('memory_proposal_count') == 2)
        self.assertNotIn('Tea for picnics.', str(self.ui.backend.fields))
        self.ui.handle_key('f5')
        self.until(lambda: self.ui.proposal_review is not None)
        self.assertIn('Tea for picnics.', str(self.ui.proposal_review.render(72, 18)))
        self.ui.handle_key('right')
        self.ui.handle_key('u')
        self.ui.handle_key('left')
        self.ui.handle_key('right')
        self.assertFalse(self.native.read_memory_rows())
        self.ui.handle_key('\r')
        self.until(lambda: not self.ui.backend.callbacks and self.ui.conv.get('memory_proposal_count') == 0)
        self.assertIsNone(self.ui.proposal_review)
        self.assertIsNone(app.proposal_review)
        self.assertNotIn('Tea for picnics.', str(self.ui.backend.fields))
        self.assertEqual([row['text'] for row in self.native.read_memory_rows()], ['Tea for picnics.'])

    def test_shared_memory_controls_use_only_the_server_store(self):
        from motoko_core import sharing, chat_projects
        self.seed_message()
        directory = self.native.conversations_dir()
        self.command("/memory sharing enable")
        self.assertTrue(sharing.resolve(directory, {}).enabled)
        self.command("/memory background")
        self.command("/project create --isolated Private")
        project, = chat_projects.page(directory)
        self.command("/project move " + project["id"])
        self.assertTrue(sharing.resolve(directory, self.server.controller.conv).isolated)
        self.command("/project memory shared")
        self.assertTrue(sharing.resolve(directory, self.server.controller.conv).receives)
        self.command("/recall outside off")
        self.assertFalse(sharing.resolve(directory, self.server.controller.conv).receives)

    def test_project_controls_use_the_server_store_and_survive_rename(self):
        from motoko_core import chat_projects, chat_directory
        self.seed_message()
        self.command("/project create Travel")
        directory = self.native.conversations_dir()
        project, = chat_projects.page(directory)
        self.command("/project move " + project["id"])
        self.command("/project rename Field work")
        self.assertEqual(chat_projects.read(directory, project["id"])["name"], "Field work")
        cid = self.server.controller.conv["id"]
        self.assertEqual(chat_directory.browse(directory, "@"+project["id"])["items"][0]["id"], cid)
        self.command("/project remove")
        self.assertNotIn("chat_project_id", self.native.load_conversation_exact(cid))
        self.assertIn(cid, [r["id"] for r in chat_directory.browse(directory)["items"]])

    def test_native_remote_selection_quote_and_forged_token_refusal(self):
        self.seed_selected_history()
        before = copy.deepcopy(self.server.controller.conv)
        self.selected_action('quote')
        self.until(lambda: '> Synthetic earlier answer' in self.ui.input_buffer)
        self.assertEqual(self.ui.input_buffer, 'Uns> Synthetic earlier answer\nent draft')
        self.assertEqual(self.server.controller.conv, before)
        result = []
        self.ui.backend.send_control(self.ui,'history.message',{'selection':'forged','purpose':'copy'},result.append)
        self.until(lambda: bool(result))
        self.assertEqual(result,[{'refused':True}])

    def test_native_remote_prefix_fork_requires_preview_and_original_stays_available(self):
        self.seed_selected_history()
        original = self.ui.conv['id']
        self.selected_action('fork')
        self.until(lambda: getattr(self.ui,'message_confirmation',None) is not None)
        self.assertEqual(self.ui.conv['id'],original)
        self.assertIn('Later turns are excluded',self.ui.message_confirmation[1]['preview'])
        self.ui.handle_key('\r')
        self.until(lambda: self.ui.conv['id'] != original)
        child = self.native.load_conversation_exact(self.ui.conv['id'])
        from motoko_core.episodic_history import current_history_rows
        self.assertEqual([row['content'] for row in current_history_rows(self.native.conversation_path(child['id']))],
            ['Synthetic earlier question','Synthetic earlier answer'])
        self.assertEqual(len(self.native.load_conversation_exact(original)['messages']),3)
        self.assertEqual(self.ui.input_buffer,'Unsent draft')

    def test_native_remote_selected_speech_rechecks_source_without_chat_or_ui_blocking(self):
        import queue
        from types import SimpleNamespace
        self.seed_selected_history()
        self.ui.voice_server = SimpleNamespace(directory=Path('c'*32))
        self.selected_action('speak')
        self.until(lambda: getattr(self.ui,'history_speech',None) is not None)
        outgoing = queue.Queue()
        with patch.object(self.native,'call_model',side_effect=AssertionError('message action called a model')):
            self.assertTrue(self.ui.respond_voice_request({'operation':'answer.get'},outgoing))
            self.assertTrue(outgoing.empty())  # Native reply is asynchronous.
            self.until(lambda: not outgoing.empty())
            value = outgoing.get_nowait()
            self.assertEqual(value['text'],'Synthetic earlier answer')
            self.assertEqual(value['revision'],self.ui.history_speech['selection']['digest'])
            self.assertTrue(value['play_request'])
            self.server.controller.conv['messages'][1]['content']='Corrected canonical answer'
            self.native.save_conversation(self.server.controller.conv)
            self.ui.respond_voice_request({'operation':'answer.get'},outgoing)
            self.until(lambda: not outgoing.empty())
            self.assertIsNone(outgoing.get_nowait())
        self.ui.voice_server = None

    def test_real_archive_lock_preserves_selected_and_latest_speech_over_native_transport(self):
        import queue
        from types import SimpleNamespace
        from motoko_core.episodic_history import _lock
        from motoko_core.state import exclusive_file_lock
        self.seed_selected_history()
        self.ui.voice_server = SimpleNamespace(directory=Path('a'*32))
        try:
            self.selected_action('speak')
            self.until(lambda: getattr(self.ui,'history_speech',None) is not None)
            selected = self.ui.history_speech
            outgoing = queue.Queue()
            with patch.object(self.ui.backend,'send_control',return_value=False):
                self.ui.respond_voice_request({'operation':'answer.get'},outgoing)
                self.assertEqual(outgoing.get_nowait(),{'busy':True})
                self.assertIs(self.ui.history_speech,selected)
            path = self.native.conversation_path(self.ui.conv['id'])
            with exclusive_file_lock(_lock(path)):
                self.ui.respond_voice_request({'operation':'answer.get'},outgoing)
                self.until(lambda: not outgoing.empty())
                self.assertEqual(outgoing.get_nowait(),{'busy':True})
                self.assertIs(self.ui.history_speech,selected)
            self.ui.respond_voice_request({'operation':'answer.get'},outgoing)
            self.until(lambda: not outgoing.empty())
            answer = outgoing.get_nowait()
            self.assertEqual(answer['text'],'Synthetic earlier answer')
            self.ui.history_speech = None
            self.ui.voice_answer = {k:answer[k] for k in ('session','conversation','turn','text')}
            self.server.controller.completed_answer = {'conversation':self.ui.conv['id'], 'message_id':answer['turn'], 'text':answer['text']}
            with exclusive_file_lock(_lock(path)):
                self.ui.respond_voice_request({'operation':'answer.get'},outgoing)
                self.until(lambda: not outgoing.empty())
                self.assertEqual(outgoing.get_nowait(),{'busy':True})
                self.assertEqual(self.ui.voice_answer['text'],answer['text'])
            self.ui.respond_voice_request({'operation':'answer.get'},outgoing)
            self.until(lambda: not outgoing.empty())
            self.assertEqual(outgoing.get_nowait()['text'],answer['text'])
        finally:
            self.ui.voice_server = None

    def test_initial_remote_speak_during_real_archive_lock_reports_busy_without_losing_selection(self):
        from types import SimpleNamespace
        from motoko_core.episodic_history import _lock
        from motoko_core.state import exclusive_file_lock
        self.seed_selected_history()
        self.ui.voice_server = SimpleNamespace(directory=Path('b'*32))
        try:
            selected = dict(self.ui.selected_message)
            with exclusive_file_lock(_lock(self.native.conversation_path(self.ui.conv['id']))):
                self.selected_action('speak')
                self.until(lambda: not self.ui.backend.callbacks)
                self.assertIsNone(getattr(self.ui,'history_speech',None))
                self.assertIn('busy',self.ui.current_voice_status())
                self.assertEqual(self.ui.selected_message,selected)
            self.selected_action('speak')
            self.until(lambda: getattr(self.ui,'history_speech',None) is not None)
        finally:self.ui.voice_server = None

    def test_source_change_after_fork_preview_refuses_without_creating_child(self):
        self.seed_selected_history()
        original = self.ui.conv['id']
        self.selected_action('fork')
        self.until(lambda: getattr(self.ui,'message_confirmation',None) is not None)
        before = len(self.native.list_conversations())
        self.server.controller.conv['messages'].append({'role':'user','content':'Concurrent source change'})
        self.native.save_conversation(self.server.controller.conv)
        self.ui.handle_key('\r')
        self.until(lambda: not self.ui.backend.callbacks)
        self.assertEqual(self.ui.conv['id'],original)
        self.assertEqual(len(self.native.list_conversations()),before)

    def test_selection_failure_paths_allow_a_successful_retry(self):
        from motoko_core.state import FileLockBusy
        self.seed_selected_history()
        selected = dict(self.ui.selected_message)
        with patch.object(self.server.history.browser,'select',side_effect=FileLockBusy()):
            self.ui.handle_key('shift-up')
            self.until(lambda: not self.ui.selection_pending)
        self.assertEqual(self.ui.selected_message,selected)
        with patch.object(self.ui.backend,'send_control',return_value=False):
            self.ui.handle_key('shift-up')
            self.assertFalse(self.ui.selection_pending)
        features = self.ui.backend.hello.pop('features')
        self.ui.handle_key('shift-up')
        self.assertFalse(self.ui.selection_pending)
        self.ui.backend.hello['features'] = features
        self.ui.handle_key('shift-up')
        self.until(lambda: self.ui.selected_message['ordinal']==0)

    def test_queued_speech_authorization_is_denied_after_connection_closes(self):
        import queue
        from types import SimpleNamespace
        self.seed_selected_history()
        self.ui.voice_server = SimpleNamespace(directory=Path('d'*32))
        self.selected_action('speak')
        self.until(lambda: getattr(self.ui,'history_speech',None) is not None)
        source = self.ui.history_speech['source']
        callbacks, outgoing = [], queue.Queue()
        with patch.object(source,'resolve',side_effect=lambda token,purpose,callback: callbacks.append(callback)):
            self.ui.respond_voice_request({'operation':'answer.get'},outgoing)
        self.assertTrue(outgoing.empty())
        self.ui.backend.closed.set()
        callbacks[0]({'message_id':'synthetic','digest':'a'*64,'text':'Queued old answer','complete':True})
        self.assertIsNone(outgoing.get_nowait())
        self.ui.voice_server = None

    def test_remote_memory_creation_correction_forgetting_and_native_sources(self):
        self.command('/remember The synthetic meeting is on Thursday.')
        memory = self.native.load_memories()[0]
        self.command(f"/memory edit {memory['id']} The synthetic meeting is on Friday.")
        self.assertIn('Friday', self.native.load_memories()[0]['text'])
        self.command('/memory review')
        self.until(lambda: self.ui.overlay_lines is not None and any('Friday' in x for x in self.ui.overlay_lines))
        self.ui.close_overlay()
        self.command(f"/forget {memory['id']}")
        self.assertEqual(self.native.load_memories(), [])

    def test_remote_complete_recent_inventory_and_external_refresh(self):
        for i in range(45):
            conv = self.native.new_conversation(f'Synthetic item {i}')
            conv['messages'] = [{'role':'user','content':f'Synthetic turn {i}'}]
            self.native.save_conversation(conv)
        self.ui.handle_command('/resume')
        self.until(lambda: len(self.ui.dropdown_options()) == 45)
        newest = self.ui.dropdown_options()[0]['value']
        self.ui.handle_command('/resume '+newest)
        self.until(lambda: self.ui.conv['id'] == newest)
        self.assertEqual(self.ui.history, [self.native.load_conversation_exact(newest)['messages'][0]['content']])
        added = self.native.new_conversation('External synthetic conversation')
        added['messages'] = [{'role':'user','content':'External source turn'}]
        with patch.object(self.native, 'now', return_value='2050-01-01T00:00:00+00:00'):
            self.native.save_conversation(added)
        self.ui.handle_command('/resume')
        self.until(lambda: len(self.ui.dropdown_options()) == 46)
        self.assertEqual(self.ui.dropdown_options()[0]['value'], added['id'])

    def test_single_long_turn_reaches_native_memory_and_canonical_publication(self):
        text = 'Please remember that the synthetic project is called Aurora.\n' + 'Long synthetic input. '*1500
        self.assertGreater(len(text), 8192)
        captured = []
        def prepare(conv, prompt, **kwargs):
            captured.append((prompt, kwargs.get('chat_model')))
            return [{'role':'user','content':prompt}], [], {}
        def model(messages, **kwargs):
            kwargs['on_token']('A synthetic completed answer.')
            return 'A synthetic completed answer.'
        with patch.object(self.native, 'project_scope_for_request', return_value=None), \
             patch.object(self.native, 'maybe_attach_relevant_existing_topic', return_value=None), \
             patch.object(self.native, 'maybe_attach_relevant_existing_dossier', return_value=None), \
             patch.object(self.native, 'prepare_chat_messages', prepare), \
             patch.object(self.native, 'call_model_with_callback', model), \
             patch.object(self.native, 'auto_maintain_conversation', return_value=[]):
            self.ui.submit_text(text, literal=True)
            self.until(lambda: any(row.get('content')=='A synthetic completed answer.' for row in self.ui.messages)
                       and not self.server.controller.generating and not self.server.controller.maintaining)
        self.assertEqual([row[0] for row in captured], [text])
        saved = self.native.load_conversation_exact(self.ui.conv['id'])
        self.assertEqual([row['role'] for row in saved['messages']], ['user','assistant'])
        self.assertEqual(saved['messages'][0]['content'], text)
        self.assertTrue(saved['working_state_job'])
        self.assertEqual(saved['last_answer_status'], 'completed')
        self.assertFalse([r for r in self.ui.messages if r['role']=='error'])

    def test_fenced_mutations_and_no_replay_after_disconnect(self):
        before = copy.deepcopy(self.server.controller.conv)
        data = {'version':1,'session':self.server.identifier,'sequence':1,
                'request_id':str(uuid.uuid4()),'conversation':'stale-conversation',
                'operation':'command','parameters':{'intent':{'operation':'delete','argument':'yes'}}}
        with self.assertRaises(ValueError):
            self.server.handle(data)
        self.assertEqual(self.server.controller.conv, before)
        data.update(sequence=1, conversation=before['id'])
        with self.assertRaises(ValueError):
            self.server.handle(data)  # Sequence already consumed; never replay.
        self.close_socket()
        self.until(lambda: self.ui.backend.closed.is_set())
        draft = 'A synthetic unsent draft after disconnect.'
        self.ui.submit_text(draft)
        self.assertEqual(self.ui.input_buffer, draft)
        self.assertEqual(self.native.load_conversation_exact(before['id'])['messages'], [])

    def test_source_correction_during_remote_answer_blocks_publication_and_speech(self):
        self.seed_message()
        from motoko_core.history_search import maintain_history_search
        path=self.native.conversation_path(self.server.controller.conv['id'])
        maintain_history_search(path)
        entered,release=threading.Event(),threading.Event()
        self.addCleanup(release.set)
        def model(messages,**kwargs):
            entered.set()
            if not release.wait(3): raise RuntimeError('synthetic model wait expired')
            kwargs['on_token']('Obsolete synthetic answer.')
            return 'Obsolete synthetic answer.'
        with patch.object(self.native,'project_scope_for_request',return_value=None), \
             patch.object(self.native,'maybe_attach_relevant_existing_topic',return_value=None), \
             patch.object(self.native,'maybe_attach_relevant_existing_dossier',return_value=None), \
             patch.object(self.native,'prepare_chat_messages',return_value=([],[],{})), \
             patch.object(self.native,'call_model_with_callback',model), \
             patch.object(self.native,'auto_maintain_conversation',return_value=[]):
            self.ui.submit_text('Please recall the synthetic source.',literal=True)
            self.until(entered.is_set)
            latest=self.native.load_conversation_exact(self.server.controller.conv['id'])
            latest['messages'][0]['content']='Corrected synthetic source statement.'
            self.native.save_conversation(latest)
            release.set()
            self.until(lambda:not self.server.controller.generating)
        saved=self.native.load_conversation_exact(self.server.controller.conv['id'])
        self.assertFalse(any(row.get('content')=='Obsolete synthetic answer.' for row in saved['messages']))
        self.assertIsNone(self.server.controller.completed_answer)
        self.assertIsNone(self.ui.voice_answer)

    def test_display_deltas_preserve_rows_without_duplicate_scrollback(self):
        row = {'role':'assistant','content':'one'}
        publisher = DisplayPublisher()
        first = publisher.update({'conversation':{'id':'fixture'},'messages':[row]})
        row['content'] += ' two'
        second = publisher.update({'conversation':{'id':'fixture'},'messages':[row]})
        self.assertTrue(first['reset'])
        self.assertEqual(second['messages'], [{'index':0,'append':' two'}])
        self.assertFalse(second['reset'])
        self.assertIsNone(publisher.update({'conversation':{'id':'fixture'},'messages':[row]}))

    def test_remote_footer_and_activity_follow_the_resumed_answer_route(self):
        socket_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        requests = []
        release = threading.Event()

        class ModelHandler(fixtures.ReasoningHandler):
            payloads = []

            def do_POST(self):
                requests.append(self.server.server_address)
                release.wait(5)
                super().do_POST()

        routes = {}
        for name in ('flash-next-q8', 'deepseek-q8'):
            path = socket_dir / f'{name}.sock'
            server = fixtures.UnixHTTPServer(str(path), ModelHandler)
            self.addCleanup(server.server_close)
            threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .02}, daemon=True).start()
            self.addCleanup(server.shutdown)
            routes[f'{name}-worker'] = {
                'endpoint': f'unix://{path}', 'modelId': f'{name}-test-model',
                'tasks': ['chat'], 'context_tokens': 32768,
                'selection': {'default': name == 'flash-next-q8', 'chat': {'name': name}},
            }
        self.addCleanup(release.set)
        self.native.ensure_private_dir(self.native.config_root())
        self.native.atomic_write(self.native.local_models_path(), json.dumps({
            'realm': 'personal', 'routes': routes,
        }))
        self.seed_message()
        default = self.ui.conv['id']
        other = self.native.new_conversation('Synthetic DeepSeek conversation')
        other.update(chat_model='deepseek-q8', messages=[{'role': 'user', 'content': 'Earlier prompt.'}])
        self.native.save_conversation(other)
        self.command('/model auto')
        self.until(lambda: self.ui.display_model_badge() == 'flash-next-q8')
        with patch.object(self.native, 'project_scope_for_request', return_value=None), \
             patch.object(self.native, 'maybe_attach_relevant_existing_topic', return_value=None), \
             patch.object(self.native, 'maybe_attach_relevant_existing_dossier', return_value=None), \
             patch.object(self.native, 'prepare_chat_messages', return_value=([], [], {})), \
             patch.object(self.native, 'auto_maintain_conversation', return_value=[]):
            for identifier, name in ((other['id'], 'deepseek-q8'), (default, 'flash-next-q8')):
                self.command(f'/resume {identifier}')
                self.until(lambda: self.ui.conv['id'] == identifier)
                self.assertEqual(self.ui.display_model_badge(), name)
                release.clear()
                self.ui.submit_text('Which fixture route is answering?', literal=True)
                self.until(lambda: self.ui.generating and any(
                    row['title'] == f'Chat · answering · {name} [{name}-test-model]'
                    for row in self.ui.activity_feed.snapshot()[1]))
                self.assertEqual(self.ui.display_model_badge(), name)
                self.assertIn(f'{name} queued/loading', self.ui.status)
                if name == 'flash-next-q8':
                    self.command('/model deepseek-q8')
                    self.assertEqual(self.ui.display_model_badge(), name)
                release.set()
                self.until(lambda: not self.ui.generating)
        self.assertEqual(self.ui.display_model_badge(), 'deepseek-q8')
        self.assertEqual(requests, [str(socket_dir / 'deepseek-q8.sock'), str(socket_dir / 'flash-next-q8.sock')])
        self.assertEqual([payload['model'] for payload in ModelHandler.payloads],
                         ['deepseek-q8-test-model', 'flash-next-q8-test-model'])

    def test_remote_model_commands_preserve_speech_footer_and_dictation_delivery(self):
        from types import SimpleNamespace
        from motoko_core.terminal import strip_ansi
        self.ui.voice_server = SimpleNamespace(directory=Path('a'*32))
        snapshot = self.ui.voice_operation({'operation':'draft.get'})
        self.ui.voice_operation({'operation':'notice', 'value':'running'})
        for command in ('/model auto', '/reasoning auto'):
            self.command(command)
            self.assertIn('Speech: running', strip_ansi('\n'.join(self.ui.status_display(80))))
        self.ui.voice_operation({'operation':'draft.offer', 'value':{
            'snapshot':snapshot, 'text':'Synthetic pending dictation.'}})
        self.command('/model auto')
        self.assertIn('dictation ready', strip_ansi('\n'.join(self.ui.status_display(80))))
        self.ui.handle_key('f11')
        self.assertEqual(self.ui.input_buffer, 'Synthetic pending dictation.')
        self.assertFalse(self.server.controller.conv['messages'])
        self.assertFalse(self.ui.pending_prompts)
        self.ui.voice_server = None

    def test_remote_retry_claims_the_saved_prompt_after_a_connection_reset(self):
        original_id = self.ui.conv['id']
        prompt = 'Please remember the synthetic fixture name.\nThen answer this question.'
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        prepared, model_calls = [], []

        def prepare(conv, query, **kwargs):
            prepared.append((query, conv['messages'][-1]['message_id']))
            return [{'role': 'user', 'content': query}], [], {}

        class ResettingStream(io.BytesIO):
            def readline(self):
                line = super().readline()
                if not line:
                    raise ConnectionResetError(104, 'Connection reset by peer')
                return line

        @contextlib.contextmanager
        def response(route, payload, **kwargs):
            model_calls.append(payload['messages'][-1]['content'])
            if len(model_calls) == 1:
                yield ResettingStream(b'data: {"choices":[{"delta":{"content":"Partial answer."}}]}\n\n')
                return
            entered.set()
            if not release.wait(5):
                raise TimeoutError('synthetic retry timed out')
            yield io.BytesIO(b'data: {"choices":[{"delta":{"content":"Retried answer."}}]}\n\ndata: [DONE]\n\n')

        with patch.object(self.native, 'project_scope_for_request', return_value=None), \
             patch.object(self.native, 'maybe_attach_relevant_existing_topic', return_value=None), \
             patch.object(self.native, 'maybe_attach_relevant_existing_dossier', return_value=None), \
             patch.object(self.native, 'save_explicit_user_memories', return_value=0) as save_memory, \
             patch.object(self.native, 'prepare_chat_messages', prepare), \
             patch.object(self.native, 'open_model_response', response), \
             patch.object(self.native, 'auto_maintain_conversation', return_value=[]):
            self.ui.submit_text(prompt, literal=True)
            self.until(lambda: not self.ui.generating and any(
                self.native.RETRY_ANSWER_HINT == row['content'] for row in self.ui.messages))
            self.assertTrue(any('Connection reset by peer' in row['content'] for row in self.ui.messages))
            self.assertTrue(any('Partial answer.\n\n[answer incomplete]' == row['content'] for row in self.ui.messages))
            failed = self.native.load_conversation_exact(original_id)
            self.assertEqual(failed['last_answer_status'], 'failed')
            self.assertEqual([row['content'] for row in failed['messages']], [prompt])
            original_message_id = failed['messages'][0]['message_id']

            self.command('/new Synthetic other conversation')
            self.until(lambda: self.ui.conv['id'] != original_id)
            self.command(f'/resume {original_id}')
            self.until(lambda: self.ui.conv['id'] == original_id)
            self.ui.input_buffer, self.ui.cursor = '/retry', len('/retry')
            self.ui.handle_enter()
            self.until(lambda: self.ui.generating and entered.is_set())
            self.command('/retry')
            self.command('/new Refuse while answering')
            self.assertEqual(self.ui.conv['id'], original_id)
            self.assertTrue(self.ui.generating)
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.native.claim_failed_answer(failed)
            self.assertEqual(prepared, [(prompt, original_message_id)] * 2)
            release.set()
            self.until(lambda: not self.ui.generating and any(
                row['content'] == 'Retried answer.' for row in self.ui.messages))
            self.command('/retry')
            self.assertEqual(model_calls, [prompt, prompt])
            save_memory.assert_called_once()
            self.assertEqual(save_memory.call_args.args, (prompt, original_id))
            self.assertEqual(save_memory.call_args.kwargs["conversation"]["id"], original_id)
        saved = self.native.load_conversation_exact(original_id)
        self.assertEqual(saved['last_answer_status'], 'completed')
        self.assertEqual([(row['role'], row['content']) for row in saved['messages']],
                         [('user', prompt), ('assistant', 'Retried answer.')])
        self.assertEqual(saved['messages'][0]['message_id'], original_message_id)

    def test_retry_is_refused_cleanly_by_a_client_of_an_older_server(self):
        self.ui.backend.hello['features'] = ['selected-history-v1']
        self.ui.handle_command('/retry')
        self.assertFalse(self.ui.backend.callbacks)
        self.assertIn('does not support /retry yet', self.ui.messages[-1]['content'])

    def test_presentation_commands_and_mixed_recall_survive_server_updates(self):
        for command in ('/','/commands','/activity on','/activity off'):
            self.ui.input_buffer, self.ui.cursor = command,len(command)
            self.ui.handle_enter()
        self.until(lambda: not self.ui.backend.callbacks)
        self.command('/remember Synthetic recall fixture.')
        self.ui.remember_input_history('/memory review')
        self.command('/memory review')
        self.until(lambda: '/memory review' in self.ui.history)
        self.assertIn('/commands', self.ui.history)
        self.assertFalse([r for r in self.ui.messages if r['role']=='error'])

    def test_graceful_exit_acknowledges_native_empty_conversation_cleanup(self):
        identifier = self.ui.conv['id']
        self.ui.handle_command('/quit')
        self.ui.close_backend()
        self.assertTrue(self.ui.backend.exit_acknowledged.is_set())
        self.assertIsNone(self.native.load_conversation_exact(identifier))

    def test_refused_draft_restoration_preserves_newer_edits(self):
        self.ui.conv['id'] = 'stale-conversation'
        self.ui.submit_text('Synthetic refused prompt.')
        self.until(lambda: self.ui.input_buffer == 'Synthetic refused prompt.')
        self.ui.input_buffer, self.ui.cursor = '',0
        self.ui.submit_text('Earlier refused prompt.')
        self.ui.input_buffer, self.ui.cursor = 'A newer edited draft.',21
        self.until(lambda: not self.ui.backend.callbacks)
        self.server.controller.append('system','Synthetic later server update.')
        self.until(lambda: any(r.get('content')=='Synthetic later server update.' for r in self.ui.messages))
        self.assertEqual(self.ui.input_buffer,'A newer edited draft.')
        self.assertTrue(any(r.get('content')=='Earlier refused prompt.' for r in self.ui.messages))

    def test_native_history_overlay_defers_queued_work_until_close(self):
        app = self.server.controller
        app.queue_prompt('Synthetic queued prompt.', 'queued')
        frame = {'version':1,'session':self.server.identifier,'sequence':1,
                 'request_id':str(uuid.uuid4()),'conversation':app.conv['id'],
                 'operation':'history.open','parameters':{}}
        self.server.handle(frame)
        with patch.object(app,'start_generation') as start:
            self.assertFalse(app.maybe_start_queued_prompt())
            self.assertFalse(start.called)
            app.close_overlay()
            start.assert_called_once_with('Synthetic queued prompt.')

    def test_idle_disconnect_never_writes_a_global_work_pause(self):
        before = self.native.read_work_pause_request()
        self.close_socket()
        self.until(lambda: self.ui.backend.closed.is_set())
        self.thread.join(3)
        self.assertEqual(self.native.read_work_pause_request(),before)

    def test_native_memory_proposal_requires_full_preview_and_explicit_confirmation(self):
        self.seed_message()
        with patch.object(self.native,'propose_memories',return_value=['Synthetic proposed memory: use Friday.']):
            self.ui.handle_command('/memorize')
            self.until(lambda:self.ui.backend.prompt is not None)
            prompt=copy.deepcopy(self.ui.backend.prompt)
            self.assertIn('Synthetic proposed memory: use Friday.',prompt['preview'])
            self.assertEqual(self.native.load_memories(),[])
            self.ui.submit_text('yes')
            self.assertEqual(self.native.load_memories(),[])  # Preview not rendered yet.
            self.ui.input_buffer,self.ui.cursor='',0
            self.ui.render(force=True)
            self.ui.submit_text('yes')
            self.until(lambda:len(self.native.load_memories())==1)
            self.assertEqual(self.native.load_memories()[0]['text'],'Synthetic proposed memory: use Friday.')
            with self.assertRaises(ValueError):
                self.server.controller.input_manager.reply(prompt['id'],prompt['job'],'yes')

    def test_native_negative_confirmation_and_cancel_never_save_proposals(self):
        self.seed_message()
        with patch.object(self.native,'propose_memories',return_value=['Unapproved synthetic memory.']):
            self.ui.handle_command('/memorize')
            self.until(lambda:self.ui.backend.prompt is not None)
            self.ui.render(force=True)
            self.ui.submit_text('no')
            self.until(lambda:self.ui.backend.prompt is None)
            self.assertEqual(self.native.load_memories(),[])
            self.ui.handle_command('/memorize')
            self.until(lambda:self.ui.backend.prompt is not None)
            self.ui.handle_command('/stop')
            self.until(lambda:self.ui.backend.prompt is None)
            self.assertEqual(self.native.load_memories(),[])

    def test_stop_revokes_a_confirmation_that_has_not_left_the_local_sender(self):
        self.seed_message()
        with patch.object(self.native,'propose_memories',return_value=['Unsent confirmation must not approve this memory.']):
            self.ui.handle_command('/memorize')
            self.until(lambda:self.ui.backend.prompt is not None and not self.ui.backend.callbacks)
            self.ui.render(force=True)
            backend=self.ui.backend
            backend.closed.set();backend.worker.join(1);backend.closed.clear()
            self.ui.submit_text('yes')
            self.assertTrue(any(value['operation']=='input.reply' for value,_ in backend.callbacks.values()))
            self.ui.handle_command('/stop')
            self.assertFalse(any(value['operation']=='input.reply' for value,_ in backend.callbacks.values()))
            self.ui.start_session_services()
            self.until(lambda:self.ui.backend.prompt is None and not backend.callbacks)
            self.assertEqual(self.native.load_memories(),[])

    def test_stop_does_not_claim_to_undo_an_already_applied_confirmation(self):
        self.seed_message()
        with patch.object(self.native,'propose_memories',return_value=['Synthetic already approved memory.']):
            self.ui.handle_command('/memorize')
            self.until(lambda:self.ui.backend.prompt is not None and not self.ui.backend.callbacks)
            self.ui.render(force=True)
            self.ui.submit_text('yes')
            deadline=time.monotonic()+3
            while not self.native.load_memories() and time.monotonic()<deadline: time.sleep(.01)
            self.assertEqual(len(self.native.load_memories()),1)
            self.ui.handle_command('/stop')
            self.assertTrue(any('Stop does not undo completed effects' in row['content'] for row in self.ui.messages))
            self.until(lambda:not self.ui.backend.callbacks)
            self.assertEqual(len(self.native.load_memories()),1)

    def test_same_conversation_reset_redraws_complete_prompt_without_losing_draft(self):
        self.seed_message()
        draft='A preserved synthetic draft.'
        self.ui.input_buffer,self.ui.cursor=draft,len(draft)
        with patch.object(self.native,'propose_memories',return_value=['Synthetic preview survives native redraw.']):
            self.ui.handle_command('/memorize')
            self.until(lambda:self.ui.backend.prompt is not None)
            original=self.ui.backend.prompt_entry
            self.ui.render(force=True)
            self.server.controller.reset_conversation_view()
            self.until(lambda:self.ui.backend.prompt_entry is not None and self.ui.backend.prompt_entry is not original)
            self.ui.handle_command('/answer yes')
            self.assertEqual(self.native.load_memories(),[])
            self.ui.render(force=True)
            self.ui.handle_command('/answer yes')
            self.until(lambda:len(self.native.load_memories())==1)
            self.assertEqual(self.ui.input_buffer,draft)

    def test_typing_explicit_confirmation_restores_the_protected_draft(self):
        self.seed_message()
        draft='A protected synthetic draft edited before the prompt.'
        self.ui.input_buffer,self.ui.cursor=draft,len(draft)
        with patch.object(self.native,'propose_memories',return_value=['Synthetic explicit confirmation.']):
            self.ui.handle_command('/memorize')
            self.until(lambda:self.ui.backend.prompt is not None)
            self.ui.render(force=True)
            self.ui.input_buffer,self.ui.cursor='/answer yes',11
            self.ui.handle_enter()
            self.until(lambda:len(self.native.load_memories())==1 and not self.ui.backend.callbacks)
            self.assertEqual(self.ui.input_buffer,draft)

    def concurrent_prompt_restore(self,*,newer_edit):
        from motoko_core.interactive_io import native_input
        results,effects={},[]
        def operation(label):
            def run():
                print('Complete synthetic preview '+label)
                answer=native_input('Approve '+label+'? ')
                results[label]=answer
                if answer=='yes': effects.append(label)
                return 'Synthetic job finished.'
            return run
        self.ui.input_buffer,self.ui.cursor='yes',3
        self.server.controller.start_report_command('A',operation('A'))
        self.until(lambda:self.ui.backend.prompt is not None)
        first=dict(self.ui.backend.prompt)
        self.server.controller.start_report_command('B',operation('B'))
        self.until(lambda:len(self.server.controller.input_manager.snapshot())==2)
        self.ui.render(force=True)
        armed,allow_ack=threading.Event(),threading.Event()
        self.addCleanup(allow_ack.set)
        original_send=self.server_channel.send
        def send(frame,**kwargs):
            if frame.get('kind')=='reply' and armed.is_set():
                armed.clear()
                until=time.monotonic()+2
                while any(row['id']==first['id'] for row in self.server.controller.input_manager.snapshot()):
                    if time.monotonic()>until: raise TimeoutError('synthetic job A did not finish')
                    time.sleep(.005)
                update=self.server.publisher.update(self.server.controller.display_state())
                if update is not None: original_send(update)
                if not allow_ack.wait(3): raise TimeoutError('synthetic ACK release expired')
            original_send(frame,**kwargs)
        with patch.object(self.server_channel,'send',send):
            self.ui.input_buffer,self.ui.cursor='',0
            armed.set()
            self.ui.handle_command('/answer no')
            self.until(lambda:self.ui.backend.prompt is not None and self.ui.backend.prompt['job']!=first['job'])
            second=dict(self.ui.backend.prompt)
            if newer_edit: self.ui.input_buffer,self.ui.cursor='Newer synthetic edit.',21
            allow_ack.set()
            self.until(lambda:not self.ui.backend.callbacks)
        self.assertEqual(results,{'A':'no'})
        if newer_edit:
            self.assertEqual(self.ui.input_buffer,'Newer synthetic edit.')
            self.assertTrue(any(row['role']=='queued' and row['content']=='yes' for row in self.ui.messages))
            self.ui.handle_command('/stop')
            self.until(lambda:self.ui.backend.prompt is None)
        else:
            self.assertEqual(self.ui.input_buffer,'yes')
            self.ui.render(force=True)
            self.ui.handle_enter()
            self.until(lambda:not self.ui.backend.callbacks)
            self.assertEqual(results,{'A':'no'})
            with self.server.controller.input_manager.lock:
                self.assertFalse(self.server.controller.input_manager.pending[second['id']]['event'].is_set())
            self.ui.handle_command('/answer no')
            self.until(lambda:'B' in results)
        self.assertEqual(effects,[])

    def test_restored_draft_cannot_implicitly_confirm_a_different_concurrent_job(self):
        self.concurrent_prompt_restore(newer_edit=False)

    def test_concurrent_prompt_ack_preserves_newer_edit_and_the_original_draft_copy(self):
        self.concurrent_prompt_restore(newer_edit=True)

    def test_graceful_exit_never_runs_a_deferred_enter_during_ack_wait(self):
        before=self.ui.conv['id']
        selected=self.native.new_conversation('Synthetic recent selection')
        selected['messages']=[{'role':'user','content':'Synthetic selection must not open during exit.'}]
        with patch.object(self.native,'now',return_value='2050-01-01T00:00:00+00:00'):
            self.native.save_conversation(selected)
        self.ui.handle_command('/resume')
        self.ui.handle_enter()
        self.assertIsNotNone(self.ui.backend.deferred_action)
        self.ui.handle_command('/exit')
        self.ui.close_backend()
        self.assertTrue(self.ui.backend.exit_acknowledged.is_set())
        self.assertEqual(self.server.controller.conv['id'],before)
        self.assertIsNotNone(self.native.load_conversation_exact(selected['id']))

    def test_native_selector_pagination_keeps_multi_step_input(self):
        rows=[{'id':f'fixture-{i}','title':f'Item {i}'} for i in range(45)]
        result=[]
        def choose(cancel_event=None):
            value=self.native.prompt_for_selection(rows,kind='fixture',label_func=lambda row:row['title'])
            result.append(value['id'])
            return 'selection complete'
        self.server.controller.run_blocking_command('Synthetic native selection',choose)
        self.until(lambda:self.ui.backend.prompt is not None)
        self.assertIn('Item 0',self.ui.backend.prompt['preview'])
        first=self.ui.backend.prompt['id']
        self.ui.render(force=True)
        self.ui.submit_text(':next')
        self.until(lambda:self.ui.backend.prompt is not None and self.ui.backend.prompt['id']!=first)
        self.assertIn('Item 44',self.ui.backend.prompt['preview'])
        self.ui.render(force=True)
        self.ui.submit_text('45')
        self.until(lambda:bool(result))
        self.assertEqual(result,['fixture-44'])

    def test_enter_before_remote_suggestions_arrive_keeps_the_native_selection(self):
        chosen=self.native.new_conversation('Synthetic newest conversation')
        chosen['messages']=[{'role':'user','content':'Synthetic recent message.'}]
        with patch.object(self.native,'now',return_value='2050-01-01T00:00:00+00:00'):
            self.native.save_conversation(chosen)
        self.ui.handle_command('/resume')
        self.ui.handle_enter()
        self.until(lambda:self.ui.conv['id']==chosen['id'])
        self.assertEqual(self.ui.history,['Synthetic recent message.'])

    def test_edited_draft_cancels_a_deferred_enter_even_if_restored(self):
        previous=self.ui.conv['id']
        self.ui.handle_command('/resume')
        self.ui.handle_enter()
        self.ui.input_buffer,self.ui.cursor='/help',5
        self.ui.input_buffer,self.ui.cursor='/resume ',8
        self.until(lambda:not self.ui.backend.callbacks)
        self.assertEqual(self.ui.conv['id'],previous)
        self.assertEqual(self.ui.input_buffer,'/resume ')

    def test_stop_cancels_unsent_prompts_and_preserves_their_copies(self):
        backend=self.ui.backend
        self.until(lambda:not backend.callbacks)
        backend.closed.set()
        backend.worker.join(1)
        self.assertFalse(backend.worker.is_alive())
        backend.closed.clear()
        self.ui.submit_text('First unsent synthetic prompt.')
        self.ui.submit_text('Second unsent synthetic prompt.')
        self.ui.handle_key('\x03')
        self.assertTrue(self.ui.running)
        with patch.object(self.server.controller,'start_generation') as start:
            self.ui.start_session_services()
            self.until(lambda:not backend.callbacks)
            self.assertFalse(start.called)
        self.assertEqual(self.server.controller.conv['messages'],[])
        self.assertTrue(any(row['content']=='First unsent synthetic prompt.' for row in self.ui.messages))
        self.assertTrue(any(row['content']=='Second unsent synthetic prompt.' for row in self.ui.messages))

    def test_stop_uses_reserved_capacity_and_reports_a_full_control_queue(self):
        backend=self.ui.backend
        self.until(lambda:not backend.callbacks)
        backend.closed.set();backend.worker.join(1);backend.closed.clear()
        for _ in range(15): backend.send(self.ui,'input.preempt',{})
        self.ui.handle_command('/stop')
        self.assertEqual(backend.requests.qsize(),16)
        self.ui.handle_command('/stop')
        self.assertTrue(any('Control was not sent' in row['content'] for row in self.ui.messages))
        self.ui.start_session_services()
        self.until(lambda:not backend.callbacks)


if __name__ == '__main__':
    unittest.main()
