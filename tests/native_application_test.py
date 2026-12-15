"""Native application preservation with synthetic canonical state only."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
import motoko_regression as fixtures
from motoko_core.application_commands import (CAPABILITIES, check_catalog,
    dispatch, parse_command, validate_intent)
from motoko_core.native_application import NativeApplication


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.fixture_root = self.enterContext(fixtures.isolated_state())
        self.enterContext(patch.object(fixtures, 'SOURCE', ROOT/'motoko'))
        self.native = fixtures.load_motoko()
        # No ambient cwd corpus or external model activity in fixtures.
        self.enterContext(patch.object(self.native, 'project_scope_for_request', return_value=None))

    def application(self, *, terminal=False):
        conv = self.native.new_conversation('Synthetic application fixture')
        self.native.save_conversation(conv)
        if terminal:
            app = self.native.MotokoTui(conv)
            # Rendering is separately exercised with an actual PTY. Here compare
            # canonical effects; suppress only physical output.
            app.flush_active_answer_transcript = lambda content=None: (
                app.answer_entry.update(content=content) if content is not None and app.answer_entry else None)
        else:
            app = NativeApplication(self.native, conv)
        return app

    def finish(self, app):
        deadline = time.monotonic()+5
        while time.monotonic() < deadline:
            app.drain_events()
            if not app.generating and not app.maintaining and not app.command_work_running() and not app.report_running:
                return
            time.sleep(.005)
        self.fail('synthetic application work did not finish')

    def test_native_and_headless_turns_keep_memory_entry_and_maintenance_order(self):
        effects = []
        for terminal in (True, False):
            app = self.application(terminal=terminal)
            trace = []
            def topic(*args, **kwargs):
                trace.append('topic')
            def dossier(*args, **kwargs):
                trace.append('dossier')
            def prepare(conv, text, **kwargs):
                trace.append('prepare')
                self.assertTrue(any('synthetic meeting is on Thursday' in r['text']
                                    for r in self.native.load_memories()))
                return [{'role':'user', 'content':text}], [], {}
            def model(messages, **kwargs):
                trace.append('model')
                kwargs['on_reasoning']('Synthetic reasoning channel.')
                kwargs['on_token']('Synthetic answer.')
                return 'Synthetic answer.'
            def maintain(conv, **kwargs):
                trace.append('maintenance')
                current = self.native.load_conversation(conv['id'])
                self.assertEqual(current['messages'][-1]['content'], 'Synthetic answer.')
                self.assertEqual(current['last_answer_status'], 'completed')
                # Real publication must have queued native working-state work.
                self.assertTrue(current.get('working_state_job'))
                return []
            with patch.object(self.native, 'maybe_attach_relevant_existing_topic', topic), \
                 patch.object(self.native, 'maybe_attach_relevant_existing_dossier', dossier), \
                 patch.object(self.native, 'prepare_chat_messages', prepare), \
                 patch.object(self.native, 'call_model_with_callback', model), \
                 patch.object(self.native, 'auto_maintain_conversation', maintain):
                app.submit_text('Please remember that the synthetic meeting is on Thursday.', literal=True)
                self.finish(app)
            self.assertEqual(trace, ['topic','dossier','prepare','model','maintenance'])
            self.assertFalse([r for r in app.messages if r['role']=='error'])
            current = self.native.load_conversation(app.conv['id'])
            effects.append([(r['role'],r['content']) for r in current['messages']])
            self.assertEqual(current['last_answer_status'], 'completed')
        self.assertEqual(effects[0], effects[1])

    def test_terminal_retry_uses_the_saved_text_and_attachment_parts(self):
        app = self.application(terminal=True)
        app.conv['pending_images'] = [{'type': 'unavailable', 'reason': 'Synthetic attachment'}]
        app.conv['last_answer_status'] = 'failed'
        prompt = 'Answer the saved prompt.'
        self.native.record_user_turn_for_answer(app.conv, prompt)
        original = copy.deepcopy(app.conv['messages'][-1])

        def prepare(conv, query, **kwargs):
            self.assertEqual(query, prompt)
            self.assertEqual(conv['messages'], [original])
            return [{'role': 'user', 'content': query}], [], {}

        with patch.object(self.native, 'maybe_attach_relevant_existing_topic', return_value=None), \
             patch.object(self.native, 'maybe_attach_relevant_existing_dossier', return_value=None), \
             patch.object(self.native, 'prepare_chat_messages', side_effect=prepare), \
             patch.object(self.native, 'call_model_with_callback', return_value='Retried answer.'), \
             patch.object(self.native, 'auto_maintain_conversation', return_value=[]):
            app.input_buffer, app.cursor = '/retry', len('/retry')
            app.handle_enter()
            self.finish(app)
        self.assertFalse([row for row in app.messages if row['role'] == 'error'])
        saved = self.native.load_conversation_exact(app.conv['id'])
        self.assertEqual(saved['last_answer_status'], 'completed')
        self.assertEqual(saved['messages'][0], original)
        self.assertEqual(saved['messages'][-1]['content'], 'Retried answer.')

    def test_failed_answer_cannot_mark_a_newer_prompt_for_retry(self):
        conv = self.native.new_conversation('Synthetic concurrent prompts')
        conv['last_answer_status'] = 'running'
        self.native.record_user_turn_for_answer(conv, 'Earlier prompt.')
        latest = self.native.load_conversation_exact(conv['id'])
        self.native.record_user_turn_for_answer(latest, 'Newer prompt.')
        recovered = self.native.recover_conversation_source_change(conv, status='failed')
        self.assertEqual(recovered['last_answer_status'], 'running')
        self.assertIsNone(self.native.claim_failed_answer(recovered))

    def test_quiet_proposals_stage_undo_and_apply_without_disturbing_draft(self):
        from motoko_core.paste import TerminalInput
        from motoko_core.terminal import strip_ansi
        app = self.application(terminal=True)
        app.write = lambda text: None
        app.input_buffer, app.cursor = 'draft', 2
        status = lambda width: strip_ansi(app.status_display(width, max_rows=1)[0])
        self.assertNotIn('F5', status(100))
        fixtures.seed_memory_proposals(self.native, app.conv)
        app.apply_backend_event(('study_done', ['working notes updated']))
        self.assertIsNone(app.overlay_lines)
        self.assertIn('2 memory proposals · F5', status(100))
        self.assertIn('!2 · F5', status(32))
        decoder = TerminalInput()
        decoder.feed(b'\x1b[15~', 1)
        app.handle_key(decoder.pop(1))
        self.finish(app)
        review = app.proposal_review
        view = lambda: strip_ansi('\n'.join(review.render(80, 20)))
        self.assertIn('Tea for picnics.', view())
        self.assertIn('For the picnic, bring tea', view())
        app.handle_key('right')
        self.assertIn('Meet on Friday.', view())
        self.assertIn('U Undo', view())
        app.handle_key('u')
        self.assertIn('Tea for picnics.', view())
        app.handle_key('left')
        app.handle_key('right')
        self.assertIn('Ready to apply', view())
        self.assertFalse(self.native.read_memory_rows())
        self.assertEqual(len(self.native.load_conversation_exact(app.conv['id'])['memory_review_proposals']), 2)
        app.handle_key('\r')
        self.finish(app)
        self.assertIsNone(app.proposal_review)
        self.assertEqual((app.input_buffer, app.cursor), ('draft', 2))
        self.assertNotIn('F5', status(100))
        self.assertNotIn('Tea for picnics.', str(app.messages))
        self.assertFalse(self.native.load_conversation_exact(app.conv['id'])['memory_review_proposals'])
        memory, = self.native.read_memory_rows()
        self.assertEqual(memory['text'], 'Tea for picnics.')
        self.assertTrue(memory['source_refs'])

    def test_proposal_review_escape_paste_partial_apply_and_empty_queue(self):
        from motoko_core.paste import Paste
        app = self.application(terminal=True)
        app.write = lambda text: None
        def open_queue():
            app.handle_command('/memory proposals')
            self.finish(app)
            return app.proposal_review
        self.assertIn('No pending', str(open_queue().render(72, 10)))
        app.handle_key('escape')
        fixtures.seed_memory_proposals(self.native, app.conv)
        open_queue()
        app.handle_key('left')
        app.handle_key('escape')
        review = open_queue()
        self.assertEqual(len(review.remaining), 2)
        app.handle_key('left')
        app.handle_paste(Paste('text\n'))
        self.assertIsNone(app.proposal_review)
        self.assertFalse(self.native.read_memory_rows())
        review = open_queue()
        app.handle_key('\t')
        app.handle_key('right')
        app.handle_key('\r')
        self.finish(app)
        self.assertIn('1 memory proposal · F5', str(app.status_display(100)))
        self.assertEqual([row['text'] for row in app.conv['memory_review_proposals']], ['Tea for picnics.'])
        self.assertFalse(self.native.read_memory_rows())

    def test_proposal_review_binds_displayed_text_and_rechecks_sources_before_any_write(self):
        from motoko_core.history_search import RecallStopped
        conv = self.application().conv
        fixtures.seed_memory_proposals(self.native, conv)
        review = self.native.memory_proposal_review
        first, second = review(conv)['cards']
        choices = {first['token']: False, second['token']: True}
        for invalid in ({}, {'made up': True}, {first['token']: 1}, [first['token']]):
            with self.assertRaises(ValueError):
                review(conv, invalid)
        conv['memory_review_proposals'][1]['text'] = 'Changed after display.'
        self.native.save_conversation(conv)
        with self.assertRaisesRegex(ValueError, 'proposals changed'):
            review(conv, choices)
        first, second = review(conv)['cards']
        conv['messages'][0]['content'] = 'Actually, the picnic is cancelled.'
        self.native.save_conversation(conv)
        with self.assertRaises(RecallStopped):
            review(conv, {first['token']: False, second['token']: True})
        self.assertEqual(len(self.native.load_conversation_exact(conv['id'])['memory_review_proposals']), 2)
        self.assertFalse(self.native.read_memory_rows())
        self.assertFalse(review(conv)['cards'][0]['sources'])
        review(conv, {first['token']: False, second['token']: False})
        self.assertFalse(review(conv)['cards'])

    def test_memory_proposal_review_keeps_project_destination_and_survives_interrupted_publication(self):
        from motoko_core import chat_projects
        conv = self.application().conv
        project = chat_projects.create(self.native.conversations_dir(), 'Synthetic picnic')
        self.native.chat_project_command(conv, 'move', project['id'])
        fixtures.seed_memory_proposals(self.native, conv)
        review = self.native.memory_proposal_review
        snapshot = review(conv)
        self.assertIn('Synthetic picnic', snapshot['destination'])
        first, second = snapshot['cards']
        with patch.object(self.native, 'save_conversation', side_effect=OSError('synthetic interruption')):
            with self.assertRaises(OSError):
                review(conv, {first['token']: True})
        self.assertEqual(len(review(conv)['cards']), 2)
        review(conv, {first['token']: True})
        path = chat_projects.memory_file(self.native.conversations_dir(), project['id'])
        self.assertEqual([row['text'] for row in self.native.read_memory_rows_file(path)], ['Tea for picnics.'])
        self.native.chat_project_command(conv, 'remove', '')
        with self.assertRaisesRegex(ValueError, 'proposals changed'):
            review(conv, {second['token']: True})
        remaining, = review(conv)['cards']
        self.assertFalse(remaining['sources'])
        review(conv, {remaining['token']: False})
        self.assertFalse(self.native.read_memory_rows())

    def test_review_scroll_and_untrusted_controls_cannot_hide_undo_or_change_classification(self):
        from motoko_core.tui_render import ProposalReview
        from motoko_core.terminal import strip_ansi, display_width
        cards = [{'token': 'a', 'text': 'First', 'kind': 'decision',
                  'sources': [{'text': 'Source', 'excerpt': False}]},
                 {'token': 'b', 'text': '\x1b[2J\x07' + 'Long card ' * 35, 'kind': 'preference',
                  'sources': [{'text': 'Last line', 'excerpt': True}]}]
        review = ProposalReview({'destination':'Realm memory', 'cards':cards})
        review.navigate('right')
        rows = review.render(39, 12)
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(display_width(row) <= 39 for row in rows))
        self.assertNotIn('\x1b[2J', ''.join(rows))
        self.assertNotIn('\x07', ''.join(rows))
        self.assertIn('U Undo', strip_ansi(''.join(rows)))
        for _ in range(10):
            review.navigate('pagedown')
        self.assertIn('Last line', ''.join(review.render(39, 12)))
        review.navigate('left')
        review.navigate('u')
        review.navigate('u')
        self.assertEqual(review.decisions(), {})
        self.assertIn('First', ''.join(review.render(39, 12)))

    def test_typed_memory_operations_use_native_correction_and_forgetting(self):
        app = self.application()
        def run(text):
            app.apply_intent(parse_command(text))
            self.finish(app)
        run('/remember The synthetic meeting is on Thursday.')
        rows = self.native.load_memories()
        self.assertEqual(len(rows), 1)
        identifier = rows[0]['id']
        run(f'/memory edit {identifier} The synthetic meeting is on Friday.')
        rows = self.native.load_memories()
        self.assertEqual(len(rows), 1)
        self.assertIn('Friday', rows[0]['text'])
        self.assertNotIn('Thursday', rows[0]['text'])
        run(f'/forget {identifier}')
        self.assertEqual(self.native.load_memories(), [])
        self.assertFalse([r for r in app.messages if r['role']=='error'])

    def test_legacy_completed_voice_identity_is_bound_after_canonical_publication(self):
        app=self.application()
        app.conv['messages']=[{'role':'user','content':'Earlier synthetic question.'},
                              {'role':'assistant','content':'Earlier synthetic completed answer.'}]
        self.native.save_conversation(app.conv)
        self.native.recall_command_text(app.conv,'off')
        previous=app.conv['messages'][-1]['message_id']
        def model(messages,**kwargs):
            kwargs['on_token']('New synthetic completed answer.')
            return 'New synthetic completed answer.'
        with patch.object(self.native,'maybe_attach_relevant_existing_topic',return_value=None), \
             patch.object(self.native,'maybe_attach_relevant_existing_dossier',return_value=None), \
             patch.object(self.native,'prepare_chat_messages',return_value=([],[],{})), \
             patch.object(self.native,'call_model_with_callback',model), \
             patch.object(self.native,'auto_maintain_conversation',return_value=[]):
            app.submit_text('A second synthetic question.',literal=True)
            self.finish(app)
        saved=self.native.load_conversation_exact(app.conv['id'])
        self.assertEqual(app.completed_answer['message_id'],saved['messages'][-1]['message_id'])
        self.assertNotEqual(app.completed_answer['message_id'],previous)

    def test_native_lifecycle_keeps_full_list_recency_fork_and_confirmed_delete(self):
        app = self.application()
        app.conv['messages'] = [{'role':'user','content':'Synthetic source turn'}]
        self.native.save_conversation(app.conv)
        app.reset_conversation_view()
        for i in range(45):
            conv = self.native.new_conversation(f'Synthetic item {i}')
            conv['messages'] = [{'role':'user','content':f'Synthetic turn {i}'}]
            self.native.save_conversation(conv)
        app.input_buffer = '/resume '
        app.cursor = len(app.input_buffer)
        options = app.compute_dropdown_options()
        self.assertEqual(len(options), 46)
        app.apply_intent(parse_command('/rename A renamed synthetic item'))
        self.finish(app)
        self.assertEqual(self.native.load_conversation(app.conv['id'])['title'], 'A renamed synthetic item')
        original = app.conv['id']
        app.apply_intent(parse_command('/fork A synthetic branch'))
        self.finish(app)
        branch = app.conv['id']
        self.assertNotEqual(branch, original)
        app.apply_intent(parse_command('/delete'))
        self.assertIsNotNone(self.native.load_conversation_exact(branch))
        app.apply_intent(parse_command('/delete yes'))
        self.assertIsNone(self.native.load_conversation_exact(branch))
        self.assertIsNotNone(self.native.load_conversation_exact(original))
        self.assertNotEqual(app.conv['id'], branch)

    def test_capability_policy_rejects_names_and_arguments_before_service_dispatch(self):
        app = self.application()
        before = copy.deepcopy(app.conv)
        for intent in ({'operation':'__dict__','argument':''},
                       {'operation':'repo','argument':'/tmp'},
                       {'operation':'memory.edit','argument':'id text\n/delete yes'},
                       {'operation':'help','argument':'/delete yes'},
                       {'operation':'new','argument':'x','argv':['sh']},
                       {'operation':'new','argument':'x\x1b[2J'}):
            with self.assertRaises(ValueError):
                app.apply_intent(intent)
        self.assertEqual(app.conv, before)
        check_catalog(self.native.SLASH_COMMANDS)
        with self.assertRaises(ValueError):
            check_catalog([('/unreviewed-new-authority', 'new')])
        self.assertIsNone(app.stdin_fd)
        self.assertIsNone(app.stdout_fd)
        self.assertIsNone(app.voice_server)

    def test_all_registered_builders_keep_native_dispatch_and_job_classification(self):
        app=self.application()
        covered=set()
        for operation,spec in CAPABILITIES.items():
            if spec.family=='lifecycle': continue
            arguments=['','fixture'] if spec.argument else ['']
            if operation=='action.apply-proposal': arguments.append('fixture 1')
            for argument in arguments:
                text=spec.prefix+(' '+argument if argument else '')
                expected=self.native.shared_command_request(text,app.conv)
                foreground=expected is not None and expected.kind=='foreground-job'
                if expected is None:
                    expected=self.native.blocking_command_request(text,app.conv)
                    foreground=expected is not None
                if expected is None: continue  # Native invalid-argument handling.
                label,function=expected
                observed=[]
                with patch.object(app,'start_report_command',lambda title,run:observed.append((False,title,run))), \
                     patch.object(app,'run_blocking_command',lambda title,run:observed.append((True,title,run))):
                    dispatch(self.native,app,{'operation':operation,'argument':argument})
                self.assertEqual(len(observed),1,(text,observed))
                self.assertEqual(observed[0][:2],(foreground,label),text)
                self.assertIs(observed[0][2].__code__,function.__code__,text)
                covered.add(operation)
        self.assertEqual(covered,{key for key,spec in CAPABILITIES.items() if spec.family!='lifecycle'})

    def test_real_native_preparation_and_working_state_pipeline(self):
        from motoko_core import working_state
        documents = self.fixture_root/'documents'
        documents.mkdir()
        self.enterContext(patch.object(self.native,'allowed_dirs',return_value=[documents]))
        catalog = fixtures.task_routing_catalog()
        for route in catalog['routes'].values(): route['context_tokens'] = 262144
        self.native.local_models_path().parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        self.native.local_models_path().write_text(json.dumps(catalog))
        app = self.application()
        self.native.add_memory('The synthetic rendezvous is on Friday.',source='manual-chat')
        self.native.conversation_artifact_catalog().maintain_jsonl('memory:reviewed',self.native.memories_path())
        calls, packed = [],[]
        planner_rounds = []
        def model(messages, **kwargs):
            schema = kwargs.get('json_schema') or {}
            schema = schema.get('schema',schema)
            calls.append(schema)
            if 'drafts' in schema.get('properties',{}):
                payload = json.loads(messages[1]['content'])
                source = next(row for row in reversed(payload['recent_sources']) if row['role']=='user')
                return json.dumps({'drafts':[{'kind':'current_working_state',
                    'text':'The synthetic rendezvous remains an open planning task.',
                    'message_ids':[source['message_id']]}], 'proposals':[]})
            if 'decision' in schema.get('properties',{}):
                planner_rounds.append(True)
                if len(planner_rounds) == 1:
                    return json.dumps({'decision':'need_more_context','actions':[
                        {'tool':'memory.search','query':'synthetic rendezvous'}]})
            return json.dumps({'decision':'sufficient','actions':[]})
        def answer(messages, **kwargs):
            packed.append(copy.deepcopy(messages))
            kwargs['on_token']('The synthetic rendezvous is on Friday.')
            return 'The synthetic rendezvous is on Friday.'
        with patch.object(self.native,'call_model',model), \
             patch.object(self.native,'call_model_with_callback',answer), \
             patch.object(self.native,'open_model_response',side_effect=AssertionError('real model IO forbidden')):
            app.submit_text('What do you recall about the synthetic rendezvous?',literal=True)
            self.finish(app)
            self.assertFalse([r for r in app.messages if r['role']=='error'])
            self.assertTrue(packed)
            self.assertIn('Friday',json.dumps(packed),[list(c.get('properties',{})) for c in calls])
            # Exercise the actual native source-checked working-state pipeline;
            # only final model inference is substituted.
            report = self.native.maintain_conversation_working_state(app.conv)
        self.assertEqual(report['status'],'completed')
        current = self.native.load_conversation_exact(app.conv['id'])
        self.assertEqual(current['working_state_job']['status'],'completed')
        self.assertTrue(current.get('working_drafts'))
        self.assertTrue(calls)

    def test_admitted_catalog_remains_bound_after_legacy_path_replacement(self):
        import subprocess
        catalog = fixtures.task_routing_catalog()
        legacy = self.fixture_root/'config'/'local-models.json'
        legacy.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        admitted = self.fixture_root/'admitted.json'
        admitted.write_text(json.dumps(catalog))
        with patch.dict(os.environ,{'MOTOKO_ADMITTED_MODEL_CATALOG':str(admitted)}):
            legacy.write_text(json.dumps({'version':1,'routes':{'foreign':{'endpoint':'http://example.invalid'}}}))
            self.assertEqual(self.native.local_models_path(),admitted)
            self.assertEqual(self.native.load_local_model_catalog(),catalog)
            # A native background child must inherit the same binding. No
            # monkeypatched catalog consumer or network model is involved.
            script = ('import sys,json;sys.path.insert(0,'+repr(str(ROOT))+');'
                      'from motoko_core.model_routes import load_local_model_catalog;'
                      'print(json.dumps(load_local_model_catalog()))')
            child = subprocess.run([sys.executable,'-I','-c',script],capture_output=True,text=True,check=True)
            self.assertEqual(json.loads(child.stdout),catalog)
        self.assertEqual(self.native.local_models_path(),legacy)

    def test_delayed_command_keeps_submission_owner_across_switch_away_and_back(self):
        from motoko_core.interactive_io import native_input
        app=self.application()
        original=app.conv
        original['messages']=[{'role':'user','content':'Synthetic original owner.'}]
        self.native.save_conversation(original)
        effects,errors=[],[]
        def operation():
            effects.append('callable started')
            native_input('Approve effects for original conversation? ')
        wrapped=app.interactive_command('Delayed synthetic operation',operation)
        release=threading.Event()
        def worker():
            release.wait(3)
            try: wrapped()
            except BaseException as error: errors.append(error)
        thread=threading.Thread(target=worker);thread.start()
        try:
            app.create_new_conversation('Synthetic destination')
            app.resume_conversation_view(original['id'])
        finally:
            release.set();thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(effects,[])
        self.assertTrue(errors and str(errors[0])=='__motoko_stopped__')
        self.assertEqual(app.input_manager.snapshot(),[])

    def test_captured_output_is_fenced_when_conversation_changes_before_display(self):
        app=self.application()
        events=[]
        with patch.object(app,'put_event',events.append):
            app.interactive_command('Synthetic output',lambda:print('Original-owner synthetic output.'))()
        app.create_new_conversation('Synthetic new owner')
        for event in events: app.apply_display_event(event)
        self.assertFalse(any('Original-owner synthetic output.' in row['content'] for row in app.messages))


if __name__ == '__main__':
    unittest.main()
