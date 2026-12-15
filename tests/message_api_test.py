"""Private synthetic native archives, strict protocol and durable replay controls."""
import contextlib
import errno
import copy
import json
import os
from pathlib import Path
import sqlite3
import sys
import subprocess
import stat
from types import SimpleNamespace
import tempfile
import unittest
import uuid
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from motoko_core import message_api as api
from motoko_core.episodic_history import current_history_rows


class MessageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {"MOTOKO_STATE_HOME": str(self.root/'state'),
            "MOTOKO_CONFIG_HOME": str(self.root/'config'), "MOTOKO_BACKGROUND_PROFILE": "0"})
        self.env.start(); self.addCleanup(self.env.stop)
        self.m = api.load_native()
        catalog = self.m.local_models_path()
        catalog.parent.mkdir(parents=True, mode=0o700)
        from motoko_core.model_routes import MODEL_ROUTE_DESCRIPTIONS, LOCAL_MODEL_ROUTE_TASK_ALIASES
        catalog.write_text(json.dumps({'version': 1, 'task_routes': {key: ['fixture-chat'] for key in MODEL_ROUTE_DESCRIPTIONS},
            'routes': {'fixture-chat': {'kind': 'chat', 'server': 'strata',
                'modelId': 'fixture-model', 'endpoint': 'unix:///run/approved-models/fixture-chat.sock',
                'socket': '/run/approved-models/fixture-chat.sock', 'context_tokens': 32768,
                'tasks': sorted({task for tasks in LOCAL_MODEL_ROUTE_TASK_ALIASES.values() for task in tasks}),
                'openai_compatible': True, 'selection': {'default': True,
                    'chat': {'name': 'fixture-model', 'selectable': True}}}}}))
        catalog.chmod(0o600)
        self.conv = self.m.new_conversation('Synthetic API conversation')
        self.conv['messages'] = [{'role': 'user', 'content': 'The fictional lantern is blue.'}]
        self.m.save_conversation(self.conv)
        self.approval = self.root/'approval.json'
        self.approval.write_text(json.dumps({'version': 1, 'principal': 'test-client',
                                            'conversations': [self.conv['id']]}))
        self.approval.chmod(0o600)
        self.config = {'principal': 'test-client', 'approval_file': str(self.approval),
                       'max_receipts': 3, 'inference_directory': '/run/approved-models'}

    def data(self, op='chat', **changes):
        data = {'version': 1, 'request_id': str(uuid.uuid4()), 'op': op}
        if op != 'list': data['conversation_id'] = self.conv['id']
        if op == 'chat': data['text'] = '/action is inert conversation text'
        return {**data, **changes}

    def execute(self, data):
        return api.execute(api.request(json.dumps(data).encode()), self.config, native=self.m)

    def test_private_directory_readonly_idempotency_without_permission_broadening(self):
        from motoko_core.state import ensure_private_dir
        directory = self.root/'readonly-private'
        directory.mkdir(mode=0o700)
        readonly = OSError(errno.EROFS, 'read-only fixture')
        with patch.object(Path, 'mkdir', side_effect=readonly), patch.object(Path, 'chmod', side_effect=readonly):
            self.assertEqual(ensure_private_dir(directory), directory)
            with patch.object(os, 'geteuid', return_value=os.geteuid()+1):
                with self.assertRaises(OSError): ensure_private_dir(directory)
            directory_mode = directory.stat().st_mode
        directory.chmod(0o755)
        with patch.object(Path, 'chmod', side_effect=readonly):
            with self.assertRaises(OSError): ensure_private_dir(directory)
        ensure_private_dir(directory)
        self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(directory_mode), 0o700)
        missing = self.root/'missing-private'
        ensure_private_dir(missing)
        self.assertEqual(stat.S_IMODE(missing.stat().st_mode), 0o700)

    def test_systemd_credential_exception_requires_exact_private_readonly_mount(self):
        info = SimpleNamespace(st_uid=0, st_gid=0, st_mode=stat.S_IFREG|0o440)
        parent = SimpleNamespace(st_uid=0, st_gid=0, st_mode=stat.S_IFDIR|0o550)
        with patch.dict(os.environ, {'CREDENTIALS_DIRECTORY': str(self.approval.parent)}), \
             patch.object(Path, 'lstat', return_value=parent), \
             patch.object(os, 'statvfs', return_value=SimpleNamespace(f_flag=os.ST_RDONLY)):
            self.assertTrue(api.systemd_credential(self.approval, info))
            info.st_gid = 100
            self.assertFalse(api.systemd_credential(self.approval, info))
            info.st_gid = 0
            with patch.object(os, 'statvfs', return_value=SimpleNamespace(f_flag=0)):
                self.assertFalse(api.systemd_credential(self.approval, info))
            with patch.dict(os.environ, {'CREDENTIALS_DIRECTORY': '/wrong'}):
                self.assertFalse(api.systemd_credential(self.approval, info))

    def test_worker_frames_exclude_native_and_inherited_fd_diagnostics(self):
        script = ("import sys,os; sys.path.insert(0,"+repr(str(ROOT))+"); "
            "from motoko_core import message_api as a; "
            "a.execute=lambda *args,**kw: (os.write(1,b'PRIVATE_STDOUT'),"
            "os.write(2,b'PRIVATE_STDERR'),print('PRIVATE_PRINT'),{'safe':True})[-1]; a.worker({})")
        result = subprocess.run([sys.executable, '-I', '-c', script],
            input=json.dumps(self.data()).encode()+b'\n', capture_output=True, check=True)
        self.assertEqual(len(result.stdout.splitlines()), 1)
        self.assertNotIn(b'PRIVATE', result.stdout+result.stderr)
        self.assertEqual(json.loads(result.stdout)['result'], {'safe': True})

    def test_future_route_names_independent_of_conversation_ids(self):
        self.assertIsNotNone(api.ROUTE.fullmatch('reviewed.chat-v2_q4'))
        for name in ('../other', 'nested/name', '/absolute', '.hidden'):
            self.assertIsNone(api.ROUTE.fullmatch(name))

    def test_strict_envelope_and_limits(self):
        data = self.data()
        self.assertEqual(api.request(json.dumps(data).encode()), data)
        for changes in ({'path': '/tmp/private'}, {'model': 'foreign'}, {'text': ''},
                        {'text': 'x'*8193}, {'version': True}, {'op': 'action'},
                        {'conversation_id': '../outside'}, {'request_id': 'not-a-uuid'}):
            with self.assertRaises(api.Refusal): api.request(json.dumps({**data, **changes}).encode())
        with self.assertRaises(api.Refusal): api.request(b'{"version":1,"version":1}')
        with self.assertRaises(api.Refusal): api.decode(b'x'*(api.FRAME+1))

    def test_private_approval_failures(self):
        with self.assertRaises(api.Refusal): self.execute(self.data(conversation_id='unapproved'))
        self.approval.chmod(0o644)
        with self.assertRaises(api.Refusal): self.execute(self.data('list'))
        self.approval.chmod(0o440)
        with patch.dict(os.environ, {'CREDENTIALS_DIRECTORY': str(self.approval.parent)}):
            with self.assertRaises(api.Refusal): self.execute(self.data('list'))

    def test_list_only_approved_existing(self):
        other = self.m.new_conversation('Never disclose this title')
        self.m.save_conversation(other)
        result = self.execute(self.data('list'))
        self.assertEqual([row['id'] for row in result['conversations']], [self.conv['id']])
        self.assertNotIn('Never disclose', json.dumps(result))

    def test_explicit_all_scope_includes_future_conversations_and_can_be_narrowed(self):
        self.approval.write_text(json.dumps({'version':2,'principal':'test-client','scope':'all'}))
        future = self.m.new_conversation('Synthetic later conversation')
        self.m.save_conversation(future)
        ids = {row['id'] for row in self.execute(self.data('list'))['conversations']}
        self.assertEqual(ids, {self.conv['id'], future['id']})
        self.approval.write_text(json.dumps({'version':1,'principal':'test-client','conversations':[]}))
        with self.assertRaises(api.Refusal):
            self.execute(self.data('history', conversation_id=future['id']))
        for invalid in ({'version':2,'principal':'other','scope':'all'},
                        {'version':2,'principal':'test-client','scope':'*'},
                        {'version':2,'principal':'test-client','scope':'all','conversations':[]}):
            self.approval.write_text(json.dumps(invalid))
            with self.assertRaises(api.Refusal): self.execute(self.data('list'))

    def test_paged_raw_history_survives_fresh_window(self):
        self.conv['messages'].extend({'role': 'assistant', 'content': f'Fictional turn {i}', 'evidence_dependencies': [{'provider': 'documents', 'record_key': 'synthetic-source'}]} for i in range(15))
        self.m.save_conversation(self.conv)
        from motoko_core.conversation_runtime import fresh_window
        fresh_window(self.conv, path=self.m.conversation_path(self.conv['id']), updated=self.m.now())
        self.assertEqual(len(self.conv['messages']), 8)
        before, contents, provenance = None, [], []
        while True:
            data = self.data('history', limit=2)
            if before: data['before'] = before
            result = self.execute(data)
            contents.extend(row['content'] for row in result['messages'])
            provenance.extend(row['evidence_dependencies'] for row in result['messages'])
            before = result['next_cursor']
            if not before: break
        self.assertTrue(any('fictional lantern' in text for text in contents))
        self.assertEqual(len(contents), 16)
        self.assertIn([{'provider': 'documents', 'record_key': 'synthetic-source'}], provenance)

    def test_changed_archive_invalidates_page(self):
        cursor = self.execute(self.data('history', limit=1))['next_cursor']
        self.m.record_user_turn_for_answer(self.conv, 'A local TUI correction.')
        with self.assertRaises(api.Refusal) as error: self.execute(self.data('history', before=cursor))
        self.assertEqual(error.exception.status, 'conflict')

    def test_native_chat_replay_and_inert_commands(self):
        data = self.data()
        self.m.recall_command_text(self.conv, 'mode planner')
        from motoko_core.history_search import maintain_history_search
        maintain_history_search(self.m.conversation_path(self.conv['id']))
        seen = []
        # The native preparation, source guard, archive and publication remain
        # real. Only model selection/admission and model answers are fixtures.
        def model(messages, **kwargs):
            seen.append(messages)
            return 'The fictional lantern is blue.'
        with patch.object(api, 'constrain_models'), \
             patch.object(self.m, 'recall_model_call', side_effect=[
                 {'decision': 'need_more_context', 'queries': [{'query': 'lantern', 'scope': 'current_conversation'}]},
                 {'decision': 'sufficient', 'queries': []}]), \
             patch.object(self.m, 'call_model', side_effect=model), \
             patch.object(self.m, 'shared_command_request', side_effect=AssertionError('command dispatch')):
            result = self.execute(data)
            self.assertEqual(self.execute(data), result)
        rows = current_history_rows(self.m.conversation_path(self.conv['id']))
        self.assertEqual([row['role'] for row in rows], ['user', 'user', 'assistant'])
        self.assertEqual(rows[1]['content'], data['text'])
        self.assertEqual(result['assistant_message_id'], rows[-1]['message_id'])
        self.assertEqual(len(seen), 1)
        self.assertTrue(any('fictional lantern' in json.dumps(messages) for messages in seen),
            repr(self.m.load_conversation_exact(self.conv['id']).get('recall_diagnostics')))
        receipts = api.Receipts(self.m.state_root())
        payload = receipts.db.execute('SELECT * FROM receipts').fetchone()
        self.assertNotIn(data['text'], str(payload))
        self.assertNotIn(result['text'], str(payload))
        receipts.db.close()
        with self.assertRaises(api.Refusal) as error: self.execute({**data, 'text': 'different'})
        self.assertEqual(error.exception.code, 'request_id_conflict')

    def test_pending_receipt_never_reexecutes_and_quota_refuses(self):
        receipts = api.Receipts(self.m.state_root())
        data = self.data()
        receipts.reserve(data, self.config)
        receipts.db.close()
        with patch.object(self.m, 'record_user_turn_for_answer', side_effect=AssertionError('replayed')):
            with self.assertRaises(api.Refusal) as error: self.execute(data)
        self.assertEqual(error.exception.code, 'outcome_uncertain')
        receipts = api.Receipts(self.m.state_root())
        for _ in range(2): receipts.reserve(self.data(), self.config)
        with self.assertRaises(api.Refusal) as error: receipts.reserve(self.data(), self.config)
        self.assertEqual(error.exception.code, 'receipt_quota_exhausted')
        receipts.db.close()

    def test_exact_target_approval_replays_completed_turn_but_denies_new_project_inference(self):
        from motoko_core import chat_projects
        completed = self.data()
        with patch.object(api, 'constrain_models'), patch.object(self.m, 'call_model', return_value='Completed result.'), \
                patch.object(self.m, 'recall_model_call', return_value={'decision':'sufficient', 'actions':[]}):
            answer = self.execute(completed)
        project = chat_projects.create(self.m.conversations_dir(), "Private")
        self.m.chat_project_command(self.conv, "move", project["id"])
        denied = self.data()
        with patch.object(self.m, 'call_model', side_effect=AssertionError('unexpected inference')):
            self.assertEqual(self.execute(completed), answer)
            with self.assertRaises(api.Refusal) as error:
                self.execute(denied)
            self.assertEqual(error.exception.code, 'project_context_approval_required')
        receipts = api.Receipts(self.m.state_root())
        try:
            self.assertIsNone(receipts.db.execute('SELECT id FROM receipts WHERE id=?', (denied['request_id'],)).fetchone())
        finally:
            receipts.db.close()

    def test_sharing_does_not_widen_a_narrow_grant_or_rollback_replay(self):
        completed = self.data()
        with patch.object(api, 'constrain_models'), patch.object(self.m, 'call_model', return_value='Original result.'), \
                patch.object(self.m, 'recall_model_call', return_value={'decision':'sufficient', 'actions':[]}):
            answer = self.execute(completed)
        self.m.memory_sharing_command_text({}, 'enable')
        denied = self.data()
        with patch.object(self.m, 'call_model', side_effect=AssertionError('unexpected inference')):
            self.assertEqual(self.execute(completed), answer)
            with self.assertRaises(api.Refusal) as error:
                self.execute(denied)
            self.assertEqual(error.exception.code, 'shared_context_approval_required')
            self.m.memory_sharing_command_text({}, 'disable')
            self.assertEqual(self.execute(completed), answer)
        receipts = api.Receipts(self.m.state_root())
        try:
            self.assertIsNone(receipts.db.execute('SELECT id FROM receipts WHERE id=?', (denied['request_id'],)).fetchone())
        finally:
            receipts.db.close()

    def test_concurrent_native_turn_preserved_without_stale_answer_or_replay(self):
        data = self.data()
        def changed(messages, **kwargs):
            current = self.m.load_conversation_exact(self.conv['id'])
            self.m.record_user_turn_for_answer(current, 'A concurrently committed local TUI turn.')
            return 'This stale assistant answer must not be committed.'
        with patch.object(api, 'constrain_models'), \
             patch.object(self.m, 'recall_model_call', return_value={'decision': 'sufficient', 'actions': []}), \
             patch.object(self.m, 'call_model', side_effect=changed):
            with self.assertRaises(RuntimeError): self.execute(data)
        rows = current_history_rows(self.m.conversation_path(self.conv['id']))
        self.assertEqual([row['role'] for row in rows], ['user', 'user', 'user'])
        self.assertEqual(rows[-1]['content'], 'A concurrently committed local TUI turn.')
        with patch.object(self.m, 'call_model', side_effect=AssertionError('uncertain replay')):
            with self.assertRaises(api.Refusal) as error: self.execute(data)
        self.assertEqual(error.exception.code, 'outcome_uncertain')

    def test_catalog_and_request_bounds_are_separate(self):
        raw = json.dumps({'metadata': 'x'*70000}).encode()
        with self.assertRaises(api.Refusal): api.decode(raw)
        self.assertEqual(len(api.decode(raw, limit=api.CATALOG)['metadata']), 70000)

    def test_future_receipt_schema_refuses(self):
        receipts = api.Receipts(self.m.state_root())
        receipts.db.execute('PRAGMA user_version=99'); receipts.db.close()
        with self.assertRaises(api.Refusal): api.Receipts(self.m.state_root())


if __name__ == '__main__': unittest.main()
