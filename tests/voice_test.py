"""Native input-owner and real private-Unix voice boundaries, without audio/ML."""
import json
import os
from pathlib import Path
import pty
import socket
import sys
import tempfile
import threading
import time
import tty
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
from motoko_tty import load_motoko, fake_tui
from motoko_core.paste import TerminalInput
from motoko_core.voice import VoiceServer


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        os.environ['MOTOKO_STATE_HOME'] = str(root/'state')
        os.environ['MOTOKO_CONFIG_HOME'] = str(root/'config')
        module = load_motoko()
        for text in ('F7', 'F9', 'Ctrl+Alt+R', 'F10', 'F11', 'F12', 'manual'):
            assert text in module.format_help() and text in module.format_tips()
        master, slave = pty.openpty()
        try:
            ui = fake_tui(module, slave)
            tty.setraw(slave)
            ui.input_buffer, ui.cursor = "", 0
            ui.voice_server = SimpleNamespace(directory=Path('a'*32))
            settle = {'operation':'draft.get', 'value':{'settle_input':True}}
            try:
                ui.voice_operation(settle)
            except ValueError:
                pass
            else:
                raise AssertionError('non-owner accepted a settled draft request')
            ui.ui_owner_thread_id = threading.get_ident()
            os.write(master, b'Velorin')
            settled = ui.voice_operation(settle)
            assert settled['input_settled'] and settled['text'] == 'Velorin'
            assert settled['cursor'] == len('Velorin') and not ui.pending_prompts
            ui.input_buffer, ui.cursor = 'Before existing draft.', 7
            ui.pasted_spans = [(7, 15)]
            snapshot = ui.voice_operation({'operation':'draft.get'})
            ui.voice_operation({'operation':'draft.offer','value':{'snapshot':snapshot,'text':'/stop\nnot a command'}})
            assert ui.input_buffer == 'Before existing draft.' and not ui.pending_prompts
            assert ui.conv['messages'] == []
            ui.replace_input(len(ui.input_buffer), len(ui.input_buffer), ' An edit while ASR ran.')
            before, cursor, spans = ui.input_buffer, ui.cursor, list(ui.pasted_spans)
            ui.handle_key('f11')
            assert ui.input_buffer == before + '/stop\nnot a command'
            assert not ui.pending_prompts and not ui.generating and ui.conv['messages'] == []
            ui.handle_key('f12')
            assert (ui.input_buffer, ui.cursor, ui.pasted_spans) == (before, cursor, spans)
            ui.handle_key('f11')
            assert ui.input_buffer == before + '/stop\nnot a command'
            ui.voice_operation({'operation':'draft.offer','value':{'snapshot':snapshot,'text':'pending'}})
            ui.handle_key('f12')
            assert (ui.input_buffer, ui.cursor, ui.pasted_spans) == (before, cursor, spans)
            original_id = ui.conv['id']
            ui.conv['id'] = 'different-conversation'
            ui.handle_key('f11')
            assert ui.input_buffer == before and ui.voice_pending['text'] == 'pending'
            ui.conv['id'] = original_id
            try:
                ui.voice_operation({'operation':'draft.offer','value':{'snapshot':snapshot,'text':'\x1b[2Jbad'}})
            except ValueError:
                pass
            else:
                raise AssertionError('terminal controls accepted')
            directory = root/'bridge'
            directory.mkdir(mode=0o700)
            ui.voice_server = VoiceServer(directory, lambda req,out: ui.put_event(('voice_request',req,out)))
            replies = []
            def client(operation='draft.get'):
                with socket.socket(socket.AF_UNIX) as sock:
                    sock.connect(str(directory/'bridge.sock'))
                    req={'id':'b'*32,'operation':operation}
                    sock.sendall(json.dumps(req).encode()+b'\n')
                    replies.append(json.loads(sock.makefile('rb').readline()))
            worker=threading.Thread(target=client)
            worker.start()
            deadline=time.monotonic()+3
            while worker.is_alive() and time.monotonic()<deadline:
                ui.drain_events()
                time.sleep(.01)
            worker.join(1)
            assert replies[0]['result']['text'] == before
            snapshot = ui.voice_operation({'operation':'draft.get'})
            token = 'c'*32
            ui.voice_operation({'operation':'draft.offer','value':{
                'snapshot':snapshot,'text':'Recorded words','offer_id':token,'audio_replay':True}})
            ui.handle_command('/voice playback')
            worker = threading.Thread(target=client, args=('draft.playback',))
            worker.start()
            deadline = time.monotonic()+3
            while worker.is_alive() and time.monotonic()<deadline:
                ui.drain_events()
                time.sleep(.01)
            worker.join(1)
            assert replies[-1]['result']['offer_id'] == token and replies[-1]['result']['requested']
            assert not ui.voice_operation({'operation':'draft.playback'})['requested']
            assert ui.input_buffer == before and not ui.pending_prompts
            ui.handle_key('f11')
            draft = ui.input_buffer
            keys = TerminalInput()
            keys.feed(b'\x1b[18~', time.monotonic())
            ui.dispatch_terminal_input(keys.pop(time.monotonic()))
            assert ui.voice_operation({'operation':'draft.playback'}) == {
                'session':directory.name, 'conversation':original_id, 'offer_id':token, 'requested':True}
            assert ui.input_buffer == draft and not ui.pending_prompts
            ui.handle_key('f12')
            assert ui.voice_operation({'operation':'draft.playback'})['offer_id'] == token
            ui.handle_key('f11')
            ui.replace_input(len(ui.input_buffer) - 5, len(ui.input_buffer), 'sentence')
            ui.handle_key('f7')
            assert ui.voice_operation({'operation':'draft.playback'})['requested']
            assert ui.input_buffer == before + 'Recorded sentence'
            sent = []
            submit = ui.submit_text
            ui.submit_text = sent.append
            ui.handle_key('\r')
            ui.submit_text = submit
            assert sent == [before + 'Recorded sentence']
            assert ui.voice_operation({'operation':'draft.playback'})['offer_id'] is None
            ui.input_buffer, ui.cursor = before, len(before)
            # An hour's transcript must cross the actual native Unix bridge
            # beyond the old 64-KiB draft/192-KiB escaped-frame ceilings.
            large = 'Transcripción pública, sin envío automático. ' * 4000
            offered = []
            def large_client():
                with socket.socket(socket.AF_UNIX) as sock:
                    sock.settimeout(3)
                    sock.connect(str(directory/'bridge.sock'))
                    req = {'id':'e'*32, 'operation':'draft.offer', 'value':{
                        'snapshot':ui.voice_operation({'operation':'draft.get'}),
                        'text':large, 'offer_id':'f'*32}}
                    sock.sendall(json.dumps(req).encode()+b'\n')
                    offered.append(json.loads(sock.makefile('rb').readline()))
            worker = threading.Thread(target=large_client)
            worker.start()
            deadline = time.monotonic()+4
            while worker.is_alive() and time.monotonic()<deadline:
                ui.drain_events(); time.sleep(.01)
            worker.join(1)
            assert not worker.is_alive() and offered[0]['result']['pending']
            ui.handle_key('f11')
            assert ui.input_buffer == before + large and not ui.pending_prompts
            ui.handle_key('f12')
            assert ui.input_buffer == before
            ui.handle_key('f11')
            assert ui.input_buffer == before + large and not ui.pending_prompts
            ui.voice_server.close()
            ui.voice_server = None
            assert 'torch' not in sys.modules
        finally:
            os.close(master)
            os.close(slave)
    print('Motoko voice: native draft fencing, insertion/undo, playback gestures, Unix owner events and stdlib-only checks passed')


if __name__ == '__main__':
    main()
