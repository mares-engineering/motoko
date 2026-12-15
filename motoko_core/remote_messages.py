"""Restricted conversation services for Motoko's original terminal frontend.

The OS supplies authenticated list/history/chat. Canonical state, retrieval and
inference remain on the server. No second terminal or composer lives here.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid

from .conversation_backend import ServiceBackend
from .input_edit import seed_input_history_from_messages
from .message_api import ID, request as validate_request
from .terminal import DEFAULT_ASSISTANT_COLOR, UI_COLOR_ALIASES, UI_COLOR_NAMES
from .tui_frontend import MotokoFrontend
from .text import conversation_recency_key, relative_time
from .version import APP_VERSION, startup_banner


def plain(value):
    return ''.join(c for c in str(value) if c.isprintable() or c in '\n\t')


def conversation_inventory(call, data, cancel, phase):
    """Read all existing bounded pages; publish no misleading partial inventory.

    The server's list cursor is ID-ordered. Recency ordering happens only after
    collecting the complete inventory, with native Motoko's pure ordering key.
    This uses existing read-only requests and never retries a failed request.
    """
    rows, page, ready = [], data, False
    deadline = time.monotonic()+180
    def once_ready(value):
        nonlocal ready
        if value == 'ready' and not ready:
            ready = True
            phase(value)
    for _ in range(501):
        if cancel.is_set() or time.monotonic() >= deadline:
            raise ValueError('inventory cancelled or deadline')
        value = call(page,cancel,once_ready)
        if cancel.is_set() or time.monotonic() >= deadline:
            raise ValueError('inventory cancelled or deadline')
        if (not isinstance(value,dict) or type(value.get('version')) is not int
                or value['version'] != 1 or value.get('request_id') != page['request_id']):
            raise ValueError('uncorrelated inventory page')
        if value.get('status') != 'ok':
            return {**value,'request_id':data['request_id']}
        result=value.get('result')
        if not isinstance(result,dict): raise ValueError('invalid inventory page')
        batch=result.get('conversations')
        if not isinstance(batch,list) or len(batch)>20: raise ValueError('invalid inventory page')
        before=page.get('before','')
        for row in batch:
            identifier=row.get('id') if isinstance(row,dict) else None
            if not isinstance(identifier,str) or not ID.fullmatch(identifier) or identifier<=before:
                raise ValueError('nonprogressing inventory')
            before=identifier
        if len(rows)+len(batch)>10000: raise ValueError('inventory limit')
        for row in batch:
            updated=row.get('updated','')
            rows.append({'id':row['id'],
                         'title':' '.join(plain(row.get('title','Untitled')).split())[:512] or 'Untitled',
                         'updated':updated[:80] if isinstance(updated,str) else ''})
        cursor=result.get('next_cursor')
        if cursor is None:
            return {**value,'request_id':data['request_id'],
                    'result':{'conversations':rows,'next_cursor':None}}
        if not batch or cursor != before: raise ValueError('invalid inventory cursor')
        page={**data,'request_id':str(uuid.uuid4()),'before':cursor,'limit':20}
    raise ValueError('inventory page limit')


class RemoteHistoryView:
    """Backward-paged server text, at most 32 segments and no disk archive."""
    def __init__(self, request_older):
        self.request_older = request_older
        self.entries = []
        self.cursor = self.position = self.width = self.render = None
        self.loading = self.evicted_newer = False
        self.error = ''

    def add_page(self, entries, cursor, *, older=False):
        ordered = list(reversed(entries))
        if older and self.position is not None and self.render is not None:
            self.position += sum(len(self.render(row, self.width)) for row in ordered)
        self.entries = (ordered + self.entries) if older else ordered
        if len(self.entries) > 32:
            self.entries = self.entries[:32]
            self.evicted_newer = True
        self.cursor, self.loading, self.error = cursor, False, ''
        if not older:
            self.position = None

    def view(self, width, height, render, *, delta=0):
        self.width, self.render = width, render
        rows = [line for entry in self.entries for line in render(entry, width)]
        if self.position is None:
            self.position = max(0, len(rows)-height)
        self.position += delta
        if self.position < 0 and self.cursor and not self.loading:
            self.loading = self.request_older(self, self.cursor)
        if self.error:
            return [self.error]
        if not rows:
            return ['Loading history…' if self.loading else 'No saved messages yet.']
        position = min(max(0, self.position), max(0, len(rows)-height))
        if not self.loading:
            self.position = position
        visible = rows[position:position+height]
        if self.evicted_newer and position+height >= len(rows):
            visible = visible[:max(0,height-1)] + ['Newer text: End/Esc, then Page Up reloads latest.']
        return visible


class RemoteBackend(ServiceBackend):
    terminal_handoff = True
    paged_conversations = True
    paged_history = True
    command_aliases = {"/open":"/resume", "/list":"/resume"}
    message_limit = 64
    command_rows = (
        ('/resume [TITLE_OR_ID]', 'refresh and search all approved conversations, most recent first'),
        ('/history', 'browse saved history with Up/Down and Page Up/Down'),
        ('/help or /tips', 'show commands, keybindings and voice controls'),
        ('/stop', 'stop waiting; accepted work may remain uncertain'),
        ('/activity [on|off]', 'show the activity available through this connection'),
        ('/voice [insert|undo|discard|playback]', 'review recording or manage pending dictation'),
        ('/exit', 'close this authenticated session'),
    )
    mode_notices = (
        'Remote mode: canonical history, retrieval and reasoning remain on the server.',
        'This connection supplies completed answers, without streamed reasoning/model metadata.',
        'Local file, model, memory-management and background-job commands are unavailable.',
        'Cancellation never confirms rollback. Unknown work is never automatically replayed.',
    )
    view_hooks = frozenset('''ui_job_supervisor seed_input_history seed_pending_prompts
        seed_messages initialize_session start_session_services close_backend close_for_exit
        stop_startup_discovery conversation_notice error_diagnostic simple_slash_commands
        refresh_display_cache display_model_badge display_assistant_color study_status_label
        is_feedback_input observe_event compute_dropdown_options dispatch_service_command
        queue_prompt clear_queued_prompts pop_next_queued_prompt stop_active_answer
        begin_user_turn launch_answer persist_completed_answer history_view request_conversation_choices
        resolve_conversation conversation_resumed request_older_history
        apply_backend_event transport_authenticating start_transport_worker'''.split())

    def __init__(self, call, *, authenticated=False):
        self.call, self.authenticated = call, authenticated
        self.active = self.worker = None
        self.worker_started = False
        self.rows, self.next_list = [], None
        self.selecting, self.closed = True, False
        self.history = None

    @property
    def command_busy(self):
        return bool(self.active and self.active['op'] != 'chat')

    def ui_job_supervisor(self, ui): return None
    def seed_input_history(self, ui, conv): return seed_input_history_from_messages(conv.get('messages',[]), limit=200)
    def seed_pending_prompts(self, ui, conv): return []
    def seed_messages(self, ui, conv): return [dict(row) for row in conv.get('messages',[])]
    def conversation_notice(self, ui, conv): return None
    def error_diagnostic(self, ui, content): return plain(content)
    def is_feedback_input(self, ui, text): return False
    def observe_event(self, ui, event): pass
    def stop_startup_discovery(self, ui): pass
    def study_status_label(self, ui): return 'server'
    def simple_slash_commands(self, ui):
        return {'/resume','/history','/help','/tips','/stop','/exit','/activity'}

    def initialize_session(self, ui):
        ui.resume_maintenance_on_start = False
        ui.study_status, ui.status = 'study: remote', 'Connecting…'
        ui.append('banner', startup_banner(APP_VERSION, os.environ.get('MOTOKO_REVISION','')))

    def start_session_services(self, ui):
        self.start(ui, 'list', limit=20)

    def refresh_display_cache(self, ui, *, force=False):
        ui.cached_model_badge = 'remote'
        value = os.environ.get('MOTOKO_ALIAS_COLOR',DEFAULT_ASSISTANT_COLOR).lower()
        value = UI_COLOR_ALIASES.get(value,value)
        ui.cached_assistant_color = value if value in UI_COLOR_NAMES else DEFAULT_ASSISTANT_COLOR

    def display_model_badge(self, ui): return ui.cached_model_badge
    def display_assistant_color(self, ui): return ui.cached_assistant_color

    def close_for_exit(self, ui):
        if self.active:
            self.active['cancel'].set()

    def close_backend(self, ui):
        self.closed = True
        self.close_for_exit(ui)
        if self.worker is not None and self.worker.is_alive():
            self.worker.join(7)

    def transport_authenticating(self, ui):
        return bool(self.active and not self.authenticated)

    def start_transport_worker(self, ui):
        if self.worker is not None and not self.worker_started:
            self.worker_started = True
            self.worker.start()

    def start(self, ui, op, **fields):
        if self.closed or self.active:
            ui.status = 'A request is active; wait or /stop before starting another.'
            return False
        data = {'version':1,'request_id':str(uuid.uuid4()),'op':op,**fields}
        conversation = ui.conv['id']
        if op != 'list':
            if not conversation:
                ui.status = 'Choose a conversation with /resume first.'
                return False
            data['conversation_id'] = conversation
        validate_request(json.dumps(data).encode())
        cancel = ui.cancel_event if op == 'chat' else threading.Event()
        self.active = {'id':data['request_id'],'op':op,'conversation':conversation,
                       'request':data,'cancel':cancel}
        ui.status = 'Connecting…' if not self.authenticated else 'Working…'
        scope = (data['request_id'], conversation)
        def worker():
            try:
                phase = lambda value: ui.put_event(('remote_phase',scope,value))
                result = (conversation_inventory(self.call,data,cancel,phase) if op == 'list'
                          else self.call(data,cancel,phase))
                ui.put_event(('remote_result',scope,result))
            except Exception:
                ui.put_event(('remote_unknown',scope))
        self.worker_started = False
        self.worker = threading.Thread(target=worker, name='motoko-remote-request', daemon=True)
        # The shared frontend starts this only after suspending input for FIDO.
        ui.dirty = True
        return True

    def compute_dropdown_options(self, ui):
        if '\n' in ui.input_buffer or getattr(ui,'pasted_spans',[]):
            return []
        text = ui.input_buffer[:ui.cursor]
        if (not text and self.selecting) or text.startswith(('/resume ','/open ')):
            query = text.split(' ',1)[1].strip().casefold() if ' ' in text else ''
            if any(query == row['id'] for row in self.rows): return []
            return [{'kind':'conversation','value':row['id'],'label':row['title'],
                     'description':relative_time(row.get('updated',''))+' · '+row['id']}
                    for row in self.rows if not query or query in row['title'].casefold() or query in row['id']]
        if text.startswith('/') and ' ' not in text:
            commands = [('/resume','choose a conversation'),('/history','browse saved history'),
                        ('/help','commands and keybindings'),('/tips','usage and voice controls'),
                        ('/voice','pending dictation'),('/activity','activity display'),
                        ('/stop','stop waiting'),('/exit','close the session')]
            return [{'kind':'command','value':name,'label':name,'description':description}
                    for name,description in commands if name.startswith(text) and name != text]
        return []

    def dispatch_service_command(self, ui, text):
        ui.status = 'Unavailable in remote mode; /help lists this connection’s capabilities.'

    def request_conversation_choices(self, ui, *, next_page=False):
        self.selecting = True
        if next_page:
            if self.next_list:
                self.start(ui,'list',limit=20,before=self.next_list)
            else:
                ui.status = 'No further conversations on this page.'
        else:
            self.start(ui,'list',limit=20)

    def resolve_conversation(self, ui, selector):
        if self.active:
            ui.status = 'Finish or stop active work before changing conversations.'
            return None
        matches = [row for row in self.rows
                   if selector.casefold() in (row['id'].casefold(),row['title'].casefold())]
        exact = next((row for row in self.rows if row['id'] == selector), None)
        if exact is not None:
            matches = [exact]
        elif len(matches)>1:
            ui.status = 'Several conversations have that title; choose a dated row with its ID.'
            return None
        if selector.isdecimal() and 1 <= int(selector) <= len(self.rows):
            matches = [self.rows[int(selector)-1]]
        identifier = matches[0]['id'] if len(matches)==1 else selector
        if not ID.fullmatch(identifier):
            ui.status = 'Choose a conversation from /resume; ambiguous titles need a selection.'
            return None
        row = next((row for row in self.rows if row['id']==identifier),{})
        self.selecting = False
        return {'id':identifier,'title':row.get('title','Conversation'),'messages':[]}

    def conversation_resumed(self, ui):
        self.load_history(ui)

    def request_older_history(self, ui):
        if self.history is not None:
            self.request_older(ui,self.history,self.history.cursor)

    def queue_prompt(self, ui, text, status):
        # No unattended queued request after an uncertain remote outcome.
        ui.input_buffer,ui.cursor = text,len(text)
        ui.status = 'Request active; your next draft is preserved. Send it after this request finishes.'

    def clear_queued_prompts(self, ui):
        count=len(ui.pending_prompts)
        ui.pending_prompts.clear()
        return count

    def pop_next_queued_prompt(self, ui): return None

    def stop_active_answer(self, ui):
        if not self.active: return False
        self.active['cancel'].set()
        ui.status = 'Stopping this request; accepted work may remain uncertain.'
        return True

    def begin_user_turn(self, ui, text):
        if not ui.conv['id'] or self.active:
            self.queue_prompt(ui,text,'')
            if not ui.conv['id']: ui.status='Choose a conversation with /resume first; your draft is preserved.'
            return False
        if len(text)>8192:
            ui.input_buffer,ui.cursor=text,len(text)
            ui.status='Message exceeds 8,192 characters; edit or split it explicitly.'
            return False
        ui.append('user',text)
        return True

    def launch_answer(self, ui, text):
        # The wire has no retrieval/reasoning phases: label the wait generically.
        ui.put_event(('answer_phase','working'))
        if not self.start(ui,'chat',text=text):
            ui.abandon_answer_display('Request was not started; your draft is preserved.')
            ui.input_buffer,ui.cursor=text,len(text)

    def persist_completed_answer(self, ui, event):
        # Already canonical on the server; only a bounded display cache here.
        ui.conv['messages'] = (ui.conv.get('messages',[])+[
            {'role':'assistant','content':event[1]}])[-32:]

    def load_history(self, ui):
        self.history = RemoteHistoryView(lambda view,cursor:self.request_older(ui,view,cursor))
        return self.start(ui,'history',limit=20)

    def history_view(self, ui):
        if not ui.conv['id']:
            ui.status = 'Choose a conversation with /resume first.'
            return None
        if self.active:
            ui.status = 'Finish or stop the active request before browsing saved history.'
            return None
        self.load_history(ui)
        return self.history

    def request_older(self, ui, view, cursor):
        if view is not self.history or not cursor or self.active: return False
        return self.start(ui,'history',limit=20,before=cursor)

    def apply_backend_event(self, ui, event):
        if event[0] not in {'remote_phase','remote_result','remote_unknown'} or not self.active:
            return False
        scope=(self.active['id'],self.active['conversation'])
        if event[1] != scope or ui.conv['id'] != scope[1]: return False
        if event[0]=='remote_phase':
            if event[2]=='ready':
                self.authenticated=True
                ui.status='Loading all conversations…' if self.active['op']=='list' else 'Working…'
            return True
        request = self.active['request']
        self.active = None
        if event[0]=='remote_unknown': self.unknown(ui,request)
        else:
            try: self.complete(ui,request,event[2])
            except (ValueError,KeyError,TypeError,AttributeError): self.unknown(ui,request)
        return True

    def unknown(self, ui, data):
        ui.abandon_answer_display('Outcome unknown; no automatic retry.')
        ui.append('system','Request '+data['request_id']+': inspect /history before deciding whether to send a new message.')
        if self.history:
            self.history.loading=False
            self.history.error='History request did not complete. Close and reopen to retry.'

    def complete(self, ui, data, value):
        if (not isinstance(value,dict) or type(value.get('version')) is not int
                or value['version']!=1 or value.get('request_id')!=data['request_id']
                or (data['op']!='list' and value.get('conversation_id')!=data['conversation_id'])):
            raise ValueError('uncorrelated response')
        if value.get('status')!='ok':
            ui.abandon_answer_display('Request refused: '+plain(value.get('code','unavailable'))[:120])
            if self.history:
                self.history.loading=False
                self.history.entries.clear()
                self.history.error='History unavailable or changed. Close and reopen to retry.'
            if data['op']=='chat':
                ui.append('system','Request '+data['request_id']+' was not replayed. Inspect /history before resubmitting uncertain work.')
            return
        result=value['result']
        if data['op']=='list':
            rows=result['conversations']
            if not isinstance(rows,list) or len(rows)>10000: raise ValueError('invalid inventory')
            clean=[]
            for row in rows:
                if not isinstance(row['id'],str) or not ID.fullmatch(row['id']): raise ValueError('invalid id')
                title=' '.join(plain(row.get('title','Untitled')).split())[:512] or 'Untitled'
                updated=row.get('updated','')
                clean.append({'id':row['id'],'title':title,
                              'updated':updated[:80] if isinstance(updated,str) else ''})
            cursor=result.get('next_cursor')
            if cursor is not None and (not isinstance(cursor,str) or not ID.fullmatch(cursor)): raise ValueError('invalid cursor')
            clean.sort(key=conversation_recency_key,reverse=True)
            self.rows,self.next_list,self.selecting=clean,cursor,True
            ui.status='↑/↓ choose · Enter opens · /resume searches · /tips for help' if rows else 'No conversations on this page.'
            ui.invalidate_dropdown_cache()
        elif data['op']=='history':
            rows=result['messages']
            if not isinstance(rows,list) or len(rows)>20: raise ValueError('invalid page')
            clean=[]
            for row in rows:
                content=row['content']
                if not isinstance(content,str) or len(content.encode())>16384: raise ValueError('invalid segment')
                clean.append({'role':row['role'] if row.get('role') in {'user','assistant','system','summary'} else 'system',
                              'content':plain(content),'continued':bool(row.get('continued'))})
            cursor=result.get('next_cursor')
            if cursor is not None: validate_request(json.dumps({**data,'before':cursor}).encode())
            if self.history is None: raise ValueError('missing history source')
            older='before' in data
            self.history.add_page(clean,cursor,older=older)
            if not older:
                ui.conv['messages']=list(reversed(clean))
                ui.messages=self.seed_messages(ui,ui.conv)
                ui.transcript_dirty=ui.dirty=True
                # Continued segments remain in the browser; only complete
                # single-segment prompts enter native Up/Down recall.
                recalled=[row for index,row in enumerate(ui.conv['messages'])
                          if row['role']=='user' and not row['continued']
                          and (index+1==len(ui.conv['messages']) or not ui.conv['messages'][index+1]['continued'])]
                ui.history=seed_input_history_from_messages(recalled,limit=200)
            ui.status='conversation resumed' if not older else 'Older history loaded.'
        else:
            text=result['text']
            if not isinstance(text,str) or len(text.encode())>250000 or not isinstance(result.get('assistant_message_id'),str):
                raise ValueError('invalid answer')
            ui.apply_display_event(('done',plain(text),[],True))


def RemoteMessages(call, *, voice_directory=None, authenticated=False):
    """Compatibility factory; the returned object is the original frontend."""
    return MotokoFrontend({'id':'','title':'Motoko','messages':[]},
        backend=RemoteBackend(call,authenticated=authenticated),voice_directory=voice_directory)
