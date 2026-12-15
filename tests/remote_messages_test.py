"""Synthetic native/remote backend equivalence and controlling-terminal checks."""
import json
import os
from pathlib import Path
import pty
import select
import signal
import subprocess
import sys
import tempfile
import termios
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'tests')]
from motoko_core.remote_messages import RemoteMessages, RemoteBackend
from motoko_core.tui_frontend import MotokoFrontend
from motoko_core.paste import Paste
from motoko_core.remote_messages import conversation_inventory
from motoko_core.text import conversation_recency_key


class RemoteTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        directory=self.root/('a'*32)
        directory.mkdir(mode=0o700)
        self.calls=[]
        self.result=None
        def transport(data,cancel,phase):
            self.calls.append(data)
            phase('ready')
            result=self.result
            if result is None:
                if data['op']=='list':
                    result={'conversations':[{'id':'approved-conversation','title':'SYNTHETIC TITLE'}], 'next_cursor':None}
                elif data['op']=='history':
                    result={'messages':[{'role':'assistant','content':'Saved synthetic answer.'},
                                        {'role':'user','content':'Saved synthetic prompt.'}], 'next_cursor':None}
                else:
                    result={'text':'A final visible answer.','assistant_message_id':'synthetic-answer'}
            reply={'version':1,'request_id':data['request_id'],'status':'ok','result':result}
            if data['op']!='list': reply['conversation_id']=data['conversation_id']
            return reply
        self.ui=RemoteMessages(transport,voice_directory=directory,authenticated=True)
        self.addCleanup(self.ui.voice_server.close)
        self.addCleanup(self.ui.close_backend)
        self.ui.conv['id']='approved-conversation'
        self.ui.backend.selecting=False
        self.output=[]
        self.ui.write=self.output.append
        self.ui.terminal_size=lambda:os.terminal_size((100,24))

    def finish(self):
        self.ui.start_transport_worker()
        self.ui.backend.worker.join(2)
        self.assertFalse(self.ui.backend.worker.is_alive())
        self.ui.drain_events()

    def test_one_original_frontend_in_both_modes(self):
        import motoko_regression as fixtures
        with fixtures.isolated_state(), patch.object(fixtures,'SOURCE',ROOT/'motoko'):
            native=fixtures.load_motoko().MotokoTui
            self.assertIs(type(self.ui),MotokoFrontend)
            self.assertEqual(native.__bases__,(MotokoFrontend,))
            for name in ('run','run_terminal_owner_loop','render','handle_key',
                         'input_display','handle_enter','submit_text','handle_command',
                         'start_generation','drain_events','voice_operation','handle_voice_command',
                         'render_overlay_page','apply_dropdown','status_display','live_answer_display'):
                self.assertIs(getattr(native,name),getattr(MotokoFrontend,name),name)
        self.assertFalse(hasattr(RemoteBackend,'run'))
        self.assertFalse(hasattr(RemoteBackend,'render'))
        self.assertFalse(hasattr(RemoteBackend,'handle_key'))

    def test_dictation_is_pending_fenced_editable_and_never_submits(self):
        ui=self.ui
        ui.input_buffer,ui.cursor='Before existing.',7
        snapshot=ui.voice_operation({'operation':'draft.get'})
        ui.voice_operation({'operation':'draft.offer','value':{'snapshot':snapshot,'text':'/stop\nplain dictated text'}})
        self.assertEqual(ui.input_buffer,'Before existing.')
        ui.replace_input(ui.cursor,ui.cursor,'later edit ')
        before=(ui.input_buffer,ui.cursor,list(ui.pasted_spans))
        ui.handle_key('f11')
        self.assertIn('/stop\nplain dictated text',ui.input_buffer)
        self.assertFalse(self.calls)
        self.assertIsNone(ui.backend.active)
        ui.handle_key('f12')
        self.assertEqual((ui.input_buffer,ui.cursor,ui.pasted_spans),before)
        ui.voice_operation({'operation':'draft.offer','value':{'snapshot':snapshot,'text':'late'}})
        ui.conv['id']='another-conversation'
        ui.handle_key('f11')
        self.assertEqual(ui.input_buffer,before[0])

    def test_controls_and_bad_snapshot_are_refused(self):
        snapshot=self.ui.voice_operation({'operation':'draft.get'})
        for text in ('\x1b[2Jbad','bad\x07'):
            with self.assertRaises(ValueError):
                self.ui.voice_operation({'operation':'draft.offer','value':{'snapshot':snapshot,'text':text}})
        snapshot['digest']='forged'
        with self.assertRaises(ValueError):
            self.ui.voice_operation({'operation':'draft.offer','value':{'snapshot':snapshot,'text':'text'}})

    def test_completed_answer_uses_shared_display_and_one_native_request(self):
        ui=self.ui
        ui.submit_text('Reason normally with the full context.')
        self.assertFalse(self.calls)
        self.assertTrue(ui.generating)
        self.assertIsNone(ui.voice_answer)
        ui.drain_events()
        self.assertEqual(ui.answer_phase,'working')
        self.finish()
        self.assertEqual(len(self.calls),1)
        self.assertEqual(set(self.calls[0]),{'version','request_id','op','text','conversation_id'})
        self.assertEqual(ui.voice_answer['text'],'A final visible answer.')
        self.assertFalse(ui.generating)
        self.assertEqual(ui.messages[-2]['content'],'A final visible answer.')
        self.assertEqual(ui.messages[-1]['role'],'worked')

    def test_unknown_never_replays_or_changes_conversation(self):
        ui=self.ui
        ui.submit_text('One message.')
        active=ui.backend.active
        ui.submit_text('/resume another-conversation')
        self.assertEqual(ui.conv['id'],'approved-conversation')
        ui.apply_backend_event(('remote_unknown',(active['id'],active['conversation'])))
        ui.drain_events()
        self.assertFalse(self.calls)
        self.assertIn('no automatic retry',ui.status)
        self.assertIn(active['id'],' '.join(row['content'] for row in ui.messages))
        self.assertIsNone(ui.voice_answer)
        self.assertFalse(ui.generating)

    def test_late_results_and_phases_are_scoped(self):
        ui=self.ui
        ui.backend.authenticated=False
        ui.submit_text('One message.')
        original=ui.backend.active
        for event in [('remote_phase',('old-id',ui.conv['id']),'ready'),
                      ('remote_result',(original['id'],'different-conversation'),{})]:
            self.assertFalse(ui.apply_backend_event(event))
        self.assertIs(ui.backend.active,original)
        self.assertFalse(ui.backend.authenticated)
        self.assertIsNone(ui.voice_answer)

    def test_native_paste_folds_editor_and_history(self):
        ui=self.ui
        ui.dispatch_terminal_input(Paste('x'*1100))
        self.assertEqual(ui.pasted_spans,[(0,1100)])
        ui.handle_key('left'); self.assertEqual(ui.cursor,0)
        ui.handle_key('right'); self.assertEqual(ui.cursor,1100)
        ui.handle_key('\x15'); self.assertEqual(ui.input_buffer,'')
        ui.handle_key('\x19'); self.assertEqual(ui.input_buffer,'x'*1100)
        ui.input_buffer=''
        ui.history=['one','two']
        ui.handle_key('\x12'); self.assertEqual(ui.input_buffer,'two')
        ui.handle_key('\x12'); self.assertEqual(ui.input_buffer,'one')

    def test_picker_native_resume_titles_and_history_recall(self):
        ui=self.ui
        ui.conv['id']=''
        ui.start_session_services()
        self.finish()
        self.assertEqual(ui.dropdown_options()[0]['label'],'SYNTHETIC TITLE')
        ui.handle_key('\r')
        self.assertEqual(ui.conv['id'],'approved-conversation')
        self.assertEqual(ui.backend.active['op'],'history')
        self.finish()
        self.assertEqual(ui.history,['Saved synthetic prompt.'])
        self.assertEqual(ui.messages[0]['role'],'user')
        ui.handle_key('\x10')
        self.assertEqual(ui.input_buffer,'Saved synthetic prompt.')

    def test_resume_loads_all_pages_and_uses_native_recency(self):
        rows=[{'id':f'c-{n:03d}','title':f'Synthetic {n}',
               'updated':f'2026-01-{1+n%28:02d}T00:00:00+00:00'} for n in range(45)]
        calls=[]
        def pages(data,cancel,phase):
            calls.append(data)
            phase('ready')
            batch=[row for row in rows if row['id']>data.get('before','')][:20]
            return {'version':1,'request_id':data['request_id'],'status':'ok',
                    'result':{'conversations':batch,'next_cursor':batch[-1]['id'] if batch else None}}
        self.ui.backend.call=pages
        self.ui.start_session_services()
        self.finish()
        self.assertEqual(len(self.ui.backend.rows),45)
        self.assertEqual(self.ui.backend.rows,sorted(rows,key=conversation_recency_key,reverse=True))
        self.assertEqual(len(calls),4)
        self.assertEqual(len({row['request_id'] for row in calls}),4)
        self.assertFalse(self.ui.events)
        self.ui.input_buffer='/resume Synthetic 44';self.ui.cursor=len(self.ui.input_buffer)
        self.ui.invalidate_dropdown_cache()
        self.assertEqual(self.ui.dropdown_options()[0]['value'],'c-044')
        rows.append({'id':'c-099','title':'Newly updated','updated':'2026-02-01T00:00:00Z'})
        self.ui.submit_text('/resume')
        self.finish()
        self.assertEqual(self.ui.backend.rows[0]['id'],'c-099')
        self.assertEqual(len(self.ui.backend.rows),46)

    def test_inventory_refuses_cursor_loops_and_keeps_previous_cache(self):
        self.ui.backend.rows=[{'id':'previous','title':'Previous cache','updated':''}]
        def looping(data,cancel,phase):
            return {'version':1,'request_id':data['request_id'],'status':'ok','result':{
                'conversations':[{'id':'loop','title':'Incomplete page'}],'next_cursor':'loop'}}
        self.ui.backend.call=looping
        self.ui.start_session_services()
        self.finish()
        self.assertEqual(self.ui.backend.rows[0]['id'],'previous')
        self.assertIn('unknown',self.ui.status.lower())

    def test_duplicate_titles_require_explicit_row_and_empty_inventory_is_valid(self):
        backend=self.ui.backend
        backend.rows=[{'id':'one','title':'Same','updated':''},{'id':'two','title':'Same','updated':''}]
        self.ui.submit_text('/resume Same')
        self.assertIsNone(backend.active)
        self.assertIn('Several conversations',self.ui.status)
        self.result={'conversations':[],'next_cursor':None}
        self.ui.start_session_services();self.finish()
        self.assertEqual(backend.rows,[])

    def test_history_overlay_pages_bounded_server_segments(self):
        ui=self.ui
        cursor={'revision':1,'position':[20,-1,0]}
        self.result={'messages':[{'role':'assistant','content':f'synthetic-{n}'} for n in range(20)],'next_cursor':cursor}
        ui.open_history_browser()
        self.finish()
        view=ui.history_browser
        self.assertEqual(len(view.entries),20)
        view.view(80,100,lambda row,width:[row['content']],delta=-1)
        self.assertIsNotNone(ui.backend.active)
        self.assertEqual(ui.backend.active['request']['before'],cursor)
        self.finish()
        self.assertEqual(len(view.entries),32)
        self.assertTrue(view.evicted_newer)
        self.assertFalse(any(self.root.rglob('*.sqlite*')))
        self.assertFalse(any(self.root.rglob('*.json')))

    def test_pending_next_draft_is_preserved_without_automatic_submission(self):
        ui=self.ui
        ui.submit_text('First request')
        ui.submit_text('Second draft')
        self.assertEqual(ui.input_buffer,'Second draft')
        self.finish()
        self.assertEqual(len(self.calls),1)
        self.assertEqual(ui.input_buffer,'Second draft')

    def test_pasted_commands_are_inert_and_local_services_are_unavailable(self):
        ui=self.ui
        ui.dispatch_terminal_input(Paste('/resume another\n/exit'))
        self.assertTrue(ui.running)
        self.assertFalse(self.calls)
        self.assertEqual(ui.conv['id'],'approved-conversation')
        ui.handle_key('f5')
        self.assertIsNone(ui.overlay_lines)
        for command in ('/delete yes','/index /tmp','/new','/model private','/notes approve fake','/memory proposals'):
            ui.submit_text(command)
            self.assertIn('Unavailable',ui.status)
        for key in ('F9','Ctrl+Alt+R','F10','F11','F12','manual','microphone recording'):
            self.assertIn(key,ui.mode_help_text())
        with self.assertRaises(ValueError): ui.voice_operation({'operation':'microphone.start'})
        ui.submit_text('/help')
        self.assertEqual(ui.overlay_title,'Motoko help')
        self.assertFalse(self.calls)

    def test_remote_import_and_history_never_load_ambient_engine(self):
        script='''import importlib.abc,sys
+class Guard(importlib.abc.MetaPathFinder):
+ def find_spec(self,fullname,path=None,target=None):
+  if fullname in {'motoko_core.state','motoko_core.conversations','motoko_core.runtime','motoko_core.history_browser'}:
+   raise AssertionError('ambient native service imported: '+fullname)
+sys.meta_path.insert(0,Guard())
+sys.path.insert(0,sys.argv[1])
+from motoko_core.remote_messages import RemoteMessages
+ui=RemoteMessages(lambda *args:None,authenticated=True)
+ui.conv['id']='synthetic'
+ui.open_history_browser()
+ui.render_overlay_page(80,24)
+ui.close_backend()
+'''.replace('\n+','\n')
        env={'HOME':str(self.root),'XDG_CONFIG_HOME':str(self.root/'config'),'XDG_STATE_HOME':str(self.root/'state'),'PATH':''}
        result=subprocess.run([sys.executable,'-I','-B','-c',script,str(ROOT)],capture_output=True,env=env)
        self.assertEqual(result.returncode,0,result.stderr.decode())
        self.assertFalse((self.root/'config').exists())
        self.assertFalse((self.root/'state').exists())

    def test_native_remote_entry_selects_before_ambient_import(self):
        helper=self.root/'motoko-remote'
        helper.write_text('#!'+sys.executable+'\nprint("REMOTE_MODE_DISPATCH_OK")\n')
        helper.chmod(0o700)
        result=subprocess.run([sys.executable,'-I','-B',str(ROOT/'motoko'),'--remote'],capture_output=True,text=True,
                              env={'HOME':str(self.root),'PATH':str(self.root)})
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('REMOTE_MODE_DISPATCH_OK',result.stdout)
        self.assertFalse((self.root/'.config').exists())
        self.assertFalse((self.root/'.local').exists())

    def test_voice_entry_preserves_local_or_remote_context_before_ambient_import(self):
        helper=self.root/'motoko-voice'
        helper.write_text('#!'+sys.executable+'\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
        helper.chmod(0o700)
        for arguments,expected in (
            (['--voice'],[]),
            (['--remote','--voice'],['--remote']),
            (['--voice','--remote'],['--remote']),
            (['remote','--voice'],['--remote']),
            (['--voice','--voice-language','es','--voice-input','fixture-mic'],
             ['--language','es','--input','fixture-mic'])):
            result=subprocess.run([sys.executable,'-I','-B',str(ROOT/'motoko'),*arguments],
                capture_output=True,text=True,env={'HOME':str(self.root),'PATH':str(self.root)})
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout),expected)
            self.assertFalse((self.root/'.config').exists())
            self.assertFalse((self.root/'.local').exists())
        from motoko_core.voice_launch import voice_command
        self.assertIsNone(voice_command(['chat','literal','--voice']))
        with self.assertRaises(SystemExit): voice_command(['--remote','--voice','unexpected'])

    def test_tty_authentication_owns_cooked_input_without_echo_or_key_theft(self):
        script='''import sys,os,termios
+sys.path.insert(0,sys.argv[1])
+from motoko_core.remote_messages import RemoteMessages
+def call(data,cancel,phase):
+ descriptor=os.open('/dev/tty',os.O_RDWR)
+ try:
+  mode=termios.tcgetattr(descriptor)
+  assert mode[3]&termios.ICANON and mode[3]&termios.ISIG
+  quiet=mode.copy(); quiet[3]&=~termios.ECHO
+  termios.tcsetattr(descriptor,termios.TCSANOW,quiet)
+  os.write(descriptor,b'AUTHENTICATE_FIXTURE:')
+  try: assert os.read(descriptor,1024).strip()==b'fixture-only-presence'
+  finally: termios.tcsetattr(descriptor,termios.TCSANOW,mode)
+ finally: os.close(descriptor)
+ phase('ready')
+ return {'version':1,'request_id':data['request_id'],'status':'ok','result':{
+  'conversations':[{'id':'synthetic','title':'SYNTHETIC_READY'}],'next_cursor':None}}
+RemoteMessages(call).run()
+'''.replace('\n+','\n')
        path=self.root/'terminal.py'
        path.write_text(script)
        self.ui.voice_server.close()
        pid,descriptor=pty.fork()
        if pid==0: os.execv(sys.executable,[sys.executable,'-I','-B',str(path),str(ROOT)])
        received=bytearray()
        def wait_for(marker):
            end=time.monotonic()+8
            while marker not in received and time.monotonic()<end:
                if select.select([descriptor],[],[],.1)[0]:
                    try: raw=os.read(descriptor,65536)
                    except OSError: break
                    if not raw: break
                    received.extend(raw)
            self.assertIn(marker,received)
        try:
            wait_for(b'AUTHENTICATE_FIXTURE:')
            os.write(descriptor,b'fixture-only-presence\n')
            wait_for(b'SYNTHETIC_READY')
            self.assertNotIn(b'fixture-only-presence',received)
            os.write(descriptor,b'/exit')
            time.sleep(.2)
            os.write(descriptor,b'\r')
            end=time.monotonic()+5
            while time.monotonic()<end:
                done,status=os.waitpid(pid,os.WNOHANG)
                if done:
                    self.assertEqual(os.waitstatus_to_exitcode(status),0)
                    pid=None
                    break
                time.sleep(.05)
            self.assertIsNone(pid,'terminal did not exit')
            mode=termios.tcgetattr(descriptor)
            self.assertTrue(mode[3]&termios.ICANON and mode[3]&termios.ECHO)
        finally:
            if pid:
                os.kill(pid,signal.SIGKILL); os.waitpid(pid,0)
            os.close(descriptor)


if __name__=='__main__': unittest.main()
