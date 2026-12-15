"""Original frontend connected to the native application controller.

Only presentation and transport live here. Native state, memory, commands,
turns, queues, jobs and persistence belong to the server controller.
"""
from __future__ import annotations

import collections
import json
import queue
import threading
import time
import uuid

from .application_commands import CAPABILITIES, RETRY_ANSWER_FEATURE, RETRY_ANSWER_OPERATION, parse_command
from .application_wire import FRAME
from .conversation_backend import ServiceBackend
from .commands import static_dropdown_options
from .history_view import HistoryViewUnavailable, segment_lines
from .terminal import DEFAULT_ASSISTANT_COLOR
from .tui_frontend import MotokoFrontend


class HistoryView:
    def __init__(self, backend, ui):
        self.backend, self.ui = backend, ui
        self.entries, self.lines = [], ['Loading history…']
        self.pending, self.key, self.waiting_delta = False, None, 0
        self.error = False
        self.selected = None
        self.position = 0

    def select(self, direction, callback):
        if 'selected-history-v1' not in self.backend.hello.get('features', []):
            self.ui.append('system','Selected-message actions require the updated native application service.')
            callback(False)
            return
        def result(value):
            if not isinstance(value, dict) or 'selected' not in value:
                callback(False)
                return
            self.selected = value['selected']
            self.entries = []
            self.key = None
            callback(self.selected)
        if not self.backend.send_control(self.ui,'history.select',{'direction':direction},result):
            callback(False)

    def resolve(self, selection, purpose, callback):
        return self.backend.send_control(self.ui,'history.message',
            {'selection':selection,'purpose':purpose},callback)

    def prepare_fork(self, callback):
        return self.backend.send_control(self.ui,'history.fork.prepare',{},callback)

    def confirm_fork(self, confirmation, app):
        return self.backend.send_control(self.ui,'history.fork.confirm',{'confirmation':confirmation})

    def view(self, width, height, render, *, delta=0):
        if self.error:
            raise HistoryViewUnavailable()
        self.waiting_delta += delta
        key = (width, height)
        if not self.pending and (self.waiting_delta or self.key != key):
            request_delta, self.waiting_delta = self.waiting_delta, 0
            self.pending = True
            def result(value):
                self.pending = False
                if not isinstance(value, dict) or 'lines' not in value:
                    self.error = True
                else:
                    self.lines = value['lines']
                    self.entries = value.get('segments', [])
                    self.position = value.get('position', 0) or 0
                    self.selected = value.get('selected')
                    self.key = key
                self.ui.dirty = True
            self.backend.send(self.ui, 'history.view',
                {'width':width,'height':height,'delta':request_delta}, result)
        if self.entries:
            rows = [line for entry in self.entries for line in segment_lines(entry, render, width,
                    selected=getattr(self.ui,'selected_message',None))]
            return rows[self.position:self.position+height]
        return self.lines


class ApplicationBackend(ServiceBackend):
    remote_application = True
    message_limit = 0
    command_rows = None
    view_hooks = frozenset('''ui_job_supervisor seed_input_history seed_pending_prompts seed_messages
        initialize_session start_session_services close_backend close_for_exit stop_startup_discovery
        conversation_notice error_diagnostic simple_slash_commands refresh_display_cache
        display_model_badge display_assistant_color study_status_label is_feedback_input observe_event
        compute_dropdown_options dispatch_service_command queue_prompt clear_queued_prompts
        pop_next_queued_prompt stop_active_answer begin_user_turn launch_answer persist_completed_answer
        history_view request_conversation_choices resolve_conversation conversation_resumed
        apply_backend_event preempt_input overlay_closed handle_cwd_index_answer'''.split())
    view_hooks |= frozenset({'compact_command_menu','remember_input_history'})
    view_hooks |= frozenset({'confirmation_input'})
    view_hooks |= frozenset({'resolve_voice_answer', 'request_memory_proposals'})

    @property
    def command_busy(self):
        # Preserve Ctrl+C's native stop behavior before the first server display
        # arrives. Query-only traffic must not turn an idle exit into a stop.
        return any(value['operation'] in {'chat','command','input.reply','memory.proposals', RETRY_ANSWER_OPERATION}
                   for value,_ in self.callbacks.values())

    def __init__(self, channel, hello, initial, close):
        if (hello.get('kind') != 'hello' or set(hello.get('capabilities', [])) != set(CAPABILITIES)
                or not isinstance(hello.get('session'), str)):
            raise ValueError('native application protocol unavailable')
        self.channel, self.hello, self.initial, self.close = channel, hello, initial, close
        self.requests = queue.Queue(maxsize=16)
        self.callbacks = {}
        self.closed = threading.Event()
        self.sequence, self.display_sequence = 0, 0
        self.worker = None
        self.fields, self.options = {}, {}
        self.choices_pending = set()
        self.commands = set(hello['simple_commands'])
        self.completion = None
        self.current_history = None
        self.server_messages = []
        self.last_preempt = 0.0
        self.exit_acknowledged = threading.Event()
        self.exiting = False
        self.prompt = self.prompt_entry = None
        self.prompt_draft = ''
        self.prompt_draft_cursor = 0
        self.prompt_draft_job = None
        self.deferred_action = None

    def ui_job_supervisor(self, ui): return None
    def seed_input_history(self, ui, conv): return list(self.fields.get('history', []))
    def seed_pending_prompts(self, ui, conv): return list(self.fields.get('pending_prompts', []))
    def seed_messages(self, ui, conv): return []
    def conversation_notice(self, ui, conv): return ''
    def error_diagnostic(self, ui, content): return str(content)
    def is_feedback_input(self, ui, text):
        # Same native aliases are typed commands, never a second model turn.
        from .feedback import is_feedback_command
        return is_feedback_command(text)
    def observe_event(self, ui, event): pass
    def stop_startup_discovery(self, ui): pass
    def study_status_label(self, ui): return self.fields.get('study_status', '')
    def simple_slash_commands(self, ui): return self.commands
    def compact_command_menu(self, ui):
        from .commands import command_menu_text
        return command_menu_text(self.hello['commands'])
    def remember_input_history(self, ui, text):
        try: self.send(ui, 'input.remember', {'text':text})
        except (ValueError, queue.Full):
            ui.append('system','Input recall could not be synchronized; the current local recall remains available.')
    def initialize_session(self, ui):
        ui.resume_maintenance_on_start = False
        self.apply_state(ui, self.initial)
    def refresh_display_cache(self, ui, *, force=False):
        ui.cached_model_badge = self.fields.get('model_badge', '')
        ui.cached_assistant_color = self.fields.get('assistant_color', DEFAULT_ASSISTANT_COLOR)
    def display_model_badge(self, ui): return self.fields.get('model_badge', '')
    def display_assistant_color(self, ui): return self.fields.get('assistant_color', DEFAULT_ASSISTANT_COLOR)

    def send(self, ui, operation, parameters, callback=None, *, control=False):
        if self.closed.is_set():
            raise ValueError('application session closed; authenticate a new session')
        if len(self.callbacks) >= 32:
            raise queue.Full('application acknowledgement queue is full')
        if not control and self.requests.qsize() >= self.requests.maxsize-1:
            raise queue.Full('application request queue is full')
        identifier = str(uuid.uuid4())
        value = {'operation':operation, 'parameters':parameters,
                 'request_id':identifier, 'conversation':ui.conv['id']}
        # Check lossless transport capacity before accepting a draft.
        if len(json.dumps(value, ensure_ascii=True).encode()) > FRAME-1024:
            raise ValueError('input exceeds application transport capacity; draft not sent')
        self.requests.put_nowait(value)
        self.callbacks[identifier] = (value, callback)
        return identifier

    def discard_unsent_inputs(self, ui, *, confirmations=False):
        # The worker may already own a request. That request stays pending and
        # the following stop covers its canonical effects. Never retract or
        # replay a request that might have reached the server.
        with self.requests.mutex:
            kinds={'chat','input.reply', RETRY_ANSWER_OPERATION} if confirmations else {'chat'}
            discarded = [value for value in self.requests.queue if value['operation'] in kinds]
            kept = [value for value in self.requests.queue if value['operation'] not in kinds]
            self.requests.queue.clear()
            self.requests.queue.extend(kept)
            self.requests.unfinished_tasks -= len(discarded)
            self.requests.not_full.notify_all()
        for value in discarded:
            pending=self.callbacks.pop(value['request_id'],None)
            if value['operation']=='chat': ui.append('queued',value['parameters']['text'])
            elif pending is not None and pending[1] is not None:
                pending[1]({'refused':True,'cancelled_before_send':True})
        chats=sum(value['operation']=='chat' for value in discarded)
        replies=sum(value['operation']=='input.reply' for value in discarded)
        if chats:
            ui.append('system',f'{chats} unsent prompt(s) cancelled; copies above were not sent.')
        if replies:
            ui.append('system',f'{replies} unsent native confirmation reply/replies cancelled.')
        if any(value['operation']==RETRY_ANSWER_OPERATION for value in discarded):
            ui.append('system','Unsent answer retry cancelled.')
        if confirmations and any(value['operation']=='input.reply' for value,_ in self.callbacks.values()):
            ui.append('system','A native reply may already have reached its job. Stop does not undo completed effects; inspect the result.')
        return len(discarded)

    def send_control(self, ui, operation, parameters, callback=None):
        try:
            self.send(ui,operation,parameters,callback,control=True)
            return True
        except (ValueError,queue.Full) as error:
            ui.append('error','Control was not sent: '+(str(error) or 'application queue is full'))
            return False

    def start_session_services(self, ui):
        def run():
            try:
                while not self.closed.is_set():
                    try:
                        value = self.requests.get_nowait()
                    except queue.Empty:
                        value = None
                    if value is not None:
                        self.sequence += 1
                        self.channel.send({**value, 'session':self.hello['session'], 'sequence':self.sequence})
                    value = self.channel.receive(.03)
                    if value is not None:
                        ui.put_event(('application_frame', value))
            except (EOFError, OSError, ValueError, TimeoutError, RuntimeError):
                if not self.closed.is_set():
                    self.close()
                    # A full display queue must fail closed, not strand a live
                    # session behind a dead reader. One bounded terminal event.
                    with ui.events_lock:
                        ui.events.clear()
                        ui.events.append(('application_closed',))
        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def close_for_exit(self, ui):
        if not self.closed.is_set():
            self.deferred_action = None
            self.discard_unsent_inputs(ui,confirmations=True)
            self.exiting = True
            parameters = {'intent':{'operation':'exit','argument':''}}
            def acknowledged(result):
                if not isinstance(result,dict) or not result.get('refused'):
                    self.exit_acknowledged.set()
            self.send_control(ui, 'command', parameters, acknowledged)

    def close_backend(self, ui):
        if self.exiting and self.worker is not None:
            deadline = time.monotonic()+3
            while not self.exit_acknowledged.is_set() and not self.closed.is_set() and time.monotonic() < deadline:
                ui.drain_events()
                time.sleep(.01)
            if not self.exit_acknowledged.is_set():
                ui.append('system','Session close was not acknowledged; inspect native state after reconnecting.')
        self.closed.set()
        self.close()
        if self.worker is not None:
            self.worker.join(3)

    def begin_user_turn(self, ui, text):
        self.send_draft(ui, text)
        return False  # Only the canonical controller starts/displays a turn.
    def launch_answer(self, ui, text): raise RuntimeError('server owns native turn lifecycle')
    def persist_completed_answer(self, ui, event): raise RuntimeError('server owns persistence')
    def send_draft(self, ui, text):
        snapshot = (ui.input_buffer, ui.cursor)
        def result(value):
            if isinstance(value,dict) and (value.get('refused') or value.get('draft_return') is not None):
                returned = value.get('draft_return',text)
                if (ui.input_buffer,ui.cursor) == snapshot:
                    ui.input_buffer,ui.cursor = returned,len(returned)
                else:
                    ui.append('queued',returned)
                    ui.append('system','Earlier draft returned; your newer edit is preserved.')
                ui.dirty = True
        try:
            self.send(ui, 'chat', {'text':text}, result)
        except (ValueError, queue.Full) as error:
            if not ui.input_buffer:
                ui.input_buffer, ui.cursor = text, len(text)
            ui.append('error', 'Draft was not sent: ' + (str(error) or 'application queue is full'))
    def queue_prompt(self, ui, text, status): self.send_draft(ui, text)
    def clear_queued_prompts(self, ui):
        self.discard_unsent_inputs(ui)
        self.send_control(ui, 'command', {'intent':{'operation':'clear-queue','argument':''}})
        return 0
    def pop_next_queued_prompt(self, ui): return None
    def stop_active_answer(self, ui):
        self.deferred_action = None
        self.discard_unsent_inputs(ui,confirmations=True)
        self.send_control(ui, 'command', {'intent':{'operation':'stop','argument':''}})
        return True
    def dispatch_service_command(self, ui, text):
        try:
            if text == '/memory sharing' or text.startswith(('/memory sharing ', '/project memory ',
                    '/project create --isolated', '/recall outside ', '/memory background')):
                if 'shared-memory-v1' not in self.hello.get('features', []):
                    raise ValueError('This server needs shared memory support.')
                if text == '/memory background' or text.startswith('/memory background '):
                    self.send(ui, 'memory.background', {'argument':text.removeprefix('/memory background').strip()})
                    return
                if text == '/memory sharing' or text.startswith('/memory sharing '):
                    self.send(ui, 'memory.sharing', {'argument':text.removeprefix('/memory sharing').strip()})
                    return
            project_option = (text == '/new --unassigned' or text.startswith(
                ('/new --project ', '/new --unassigned ', '/remember --realm ', '/remember --project ')))
            if project_option and 'chat-projects-v1' not in self.hello.get('features', []):
                raise ValueError('This server needs chat project support.')
            if text.partition(' ')[0] in {'/project', '/projects'}:
                if 'chat-projects-v1' not in self.hello.get('features', []):
                    raise ValueError('This server needs chat project support.')
                command, _, value = text.partition(' ')
                action, _, argument = value.partition(' ')
                if command == '/projects':
                    action, argument = 'list', value
                self.send(ui, 'project.' + (action or 'show'), {'argument':argument})
                return
            if text == '/retry':
                if RETRY_ANSWER_FEATURE not in self.hello.get('features', []):
                    raise ValueError('The connected Motoko server does not support /retry yet.')
                self.send_control(ui, RETRY_ANSWER_OPERATION, {})
                return
            if text == '/answer' or text.startswith('/answer '):
                if self.prompt is None:
                    raise ValueError('No native prompt is waiting.')
                self.reply_to_prompt(ui,text[len('/answer'):].strip())
                return
            intent = parse_command(text)
            self.send(ui, 'command', {'intent':intent})
        except (ValueError, queue.Full) as error:
            ui.append('error', str(error))
    def reply_to_prompt(self,ui,text):
        if self.prompt_entry is None or id(self.prompt_entry) not in ui.rendered_message_ids:
            raise ValueError('Read the complete native prompt preview before replying.')
        snapshot=(ui.input_buffer,ui.cursor)
        draft=(self.prompt_draft,self.prompt_draft_cursor)
        conversation=ui.conv['id']
        def result(value):
            if draft[0] and ui.input_buffer!=draft[0]:
                if ui.conv['id']==conversation and (ui.input_buffer,ui.cursor)==snapshot:
                    ui.input_buffer,ui.cursor=draft
                    # A different concurrent prompt can become current before
                    # this ACK. Restored text is still a draft, never that
                    # prompt's implicitly fresh confirmation.
                    if self.prompt is not None:
                        self.prompt_draft_job=self.prompt['job']
                        self.prompt_draft,self.prompt_draft_cursor=draft
                else:
                    ui.append('queued',draft[0])
                    ui.append('system','Draft preserved from the native interaction; your newer edit remains in place.')
                ui.dirty=True
        self.send(ui,'input.reply',{'prompt':self.prompt['id'],'job':self.prompt['job'],'text':text},result)
    def confirmation_input(self,ui,text):
        if self.prompt is None:
            return False
        try:
            if self.prompt_draft:
                raise ValueError('Your existing draft is preserved; use /answer TEXT to reply to the native prompt.')
            self.reply_to_prompt(ui,text)
        except (ValueError,queue.Full) as error:
            if not ui.input_buffer: ui.input_buffer,ui.cursor=text,len(text)
            ui.append('system',str(error))
        return True
    def resolve_conversation(self, ui, selector):
        self.send_control(ui, 'command', {'intent':{'operation':'resume','argument':selector}})
        return None
    def conversation_resumed(self, ui): pass
    def request_conversation_choices(self, ui, *, next_page=False):
        self.options.clear()
        self.request_choices(ui)
    def request_choices(self, ui):
        key = (ui.input_buffer, ui.cursor)
        if '\n' in key[0] or not key[0].lstrip().startswith('/') or key in self.choices_pending:
            return
        self.choices_pending.add(key)
        def result(value):
            self.choices_pending.discard(key)
            if isinstance(value, dict) and value.get('text') == key[0] and value.get('cursor') == key[1]:
                self.options = {key:(time.monotonic(), value['choices'])}
            ui.invalidate_dropdown_cache()
            ui.dirty = True
            pending = self.deferred_action
            if pending is not None and pending[0] == key:
                self.deferred_action = None
            if (key in self.options and pending is not None and pending[0] == key
                    and pending[1:4] == (ui.draft_revision,ui.conv['id'],ui.dropdown_index)
                    and key == (ui.input_buffer,ui.cursor) and not self.closed.is_set()
                    and not self.exiting and ui.running):
                if pending[4]=='enter': ui.handle_enter()
                else: ui.handle_key('\t')
        operation = 'project.choices' if key[0].lstrip().startswith('/resume') and 'chat-projects-v1' in self.hello.get('features', []) else 'choices'
        try: self.send(ui, operation, {'text':key[0], 'cursor':key[1]}, result)
        except (ValueError, queue.Full): self.choices_pending.discard(key)

    def defer_input_action(self, ui, action):
        key = (ui.input_buffer,ui.cursor)
        if (key[0].strip().split(maxsplit=1)[:1]==['/answer'] or self.completion_suppressed(ui)
                or static_dropdown_options(key[0][:key[1]],self.hello['commands']) is not None):
            return False
        age,_ = self.options.get(key,(0,[]))
        if time.monotonic()-age <= .5:
            return False
        self.request_choices(ui)
        if key in self.choices_pending:
            self.deferred_action = (key,ui.draft_revision,ui.conv['id'],ui.dropdown_index,action)
        else:
            ui.append('error','Suggestions unavailable; input remains in the draft.')
        return True

    def completion_suppressed(self, ui):
        return ('\n' in ui.input_buffer or getattr(ui,'pasted_spans',[])
                or getattr(getattr(ui,'terminal_input',None),'in_paste',False))
    def compute_dropdown_options(self, ui):
        if self.completion_suppressed(ui): return []
        static = static_dropdown_options(ui.input_buffer[:ui.cursor],self.hello['commands'])
        if static is not None: return static
        key = (ui.input_buffer, ui.cursor)
        age, options = self.options.get(key, (0, []))
        if time.monotonic()-age > .5:
            self.request_choices(ui)
        return options
    def history_view(self, ui):
        if not self.send_control(ui, 'history.open', {}): return None
        self.current_history = HistoryView(self, ui)
        return self.current_history
    def overlay_closed(self, ui): self.send_control(ui, 'overlay.close', {})

    def request_memory_proposals(self, ui, decisions=None):
        if 'memory-proposals-v1' not in self.hello.get('features', []):
            ui.append('system', 'This server supports memory review through /notes.')
            return
        args = {} if decisions is None else {'decisions':decisions}
        if self.send_control(ui, 'memory.proposals', args) and decisions is not None:
            ui.close_overlay(notify_backend=False)  # Apply consumes the server overlay too.
    def resolve_voice_answer(self, ui, message_id, digest, callback):
        return self.send_control(ui,'answer.resolve',{'message_id':message_id,'digest':digest},callback)
    def preempt_input(self, ui):
        if time.monotonic()-self.last_preempt > .15:
            self.last_preempt = time.monotonic()
            try: self.send(ui, 'input.preempt', {})
            except (ValueError, queue.Full): pass
    def handle_cwd_index_answer(self, ui, text):
        if not self.send_control(ui, 'cwd.answer', {'answer':text.strip().lower()}) and not ui.input_buffer:
            ui.input_buffer,ui.cursor=text,len(text)

    def apply_state(self, ui, value):
        if value.get('kind') != 'state' or value.get('sequence') != self.display_sequence+1:
            raise ValueError('invalid application display sequence')
        self.display_sequence = value['sequence']
        fields = value['fields']
        self.fields.update(fields)
        if value['reset']:
            conversation_changed = self.fields['conversation']['id'] != ui.conv.get('id')
            prior_dismissal = ui.welcome_dismissed
            self.deferred_action = None
            self.prompt = self.prompt_entry = None
            ui.conv = dict(self.fields['conversation'], messages=[])
            ui.reset_conversation_view()
            ui.welcome_dismissed = (self.fields.get('welcome_dismissed', True)
                                    if conversation_changed else prior_dismissal)
            self.current_history = None
            self.options.clear()
            ui.voice_answer = None
            self.server_messages = []
        if fields.get('welcome_dismissed'):
            ui.welcome_dismissed = True
        # Preserve row objects so already-rendered rows do not duplicate in
        # terminal scrollback. Only changed/new rows carry payloads.
        for update in value['messages']:
            index = update['index']
            if index == len(self.server_messages) and 'row' in update:
                self.server_messages.append(update['row'])
                ui.messages.append(self.server_messages[-1])
            elif 0 <= index < len(self.server_messages):
                if 'append' in update:
                    self.server_messages[index]['content'] += update['append']
                else:
                    self.server_messages[index].clear()
                    self.server_messages[index].update(update['row'])
            else:
                raise ValueError('invalid application transcript offset')
        removed = {id(row) for row in self.server_messages[value['message_count']:]}
        del self.server_messages[value['message_count']:]
        ui.messages[:] = [row for row in ui.messages if id(row) not in removed]
        if 'conversation' in fields:
            ui.conv.pop('chat_project_name', None)
            ui.conv.update(fields['conversation'])
        if 'history' in fields and not any(value['operation']=='input.remember' for value,_ in self.callbacks.values()):
            ui.history = list(fields['history'])
        ui.pending_prompts = collections.deque(self.fields.get('pending_prompts', []))
        for key in ('status','generating','maintaining','study_running','study_status',
                    'maintenance_status','report_running','report_status','foreground_running',
                    'foreground_status','answer_phase','answer_reasoning','running',
                    'cwd_index_offer','cwd_indexing','index_progress'):
            if key in fields:
                setattr(ui, key, fields[key])
        if fields.get('kv_notice'):
            ui.show_kv_notice()
        index = self.fields.get('answer_index')
        answer = self.server_messages[index] if index is not None else None
        if answer is not ui.answer_entry:
            ui.answer_started_monotonic = time.monotonic() if answer is not None else 0.0
            ui.answer_phase_started_monotonic = ui.answer_started_monotonic
        ui.answer_entry = answer
        if 'overlay_lines' in fields or 'overlay_title' in fields:
            ui.proposal_review = None
            ui.overlay_title = self.fields.get('overlay_title')
            ui.overlay_lines = self.fields.get('overlay_lines')
            ui.overlay_scroll = 0
            if ui.overlay_title in ('/help','/tips') and ui.overlay_lines is not None:
                ui.overlay_lines = list(ui.overlay_lines)+['','Native interactive prompts:',
                    'Read the complete preview, then type your reply and Enter.',
                    'If a draft was already present, /answer TEXT replies without treating it as chat.',
                    '/stop cancels the pending native job; replies are session and job scoped.']
        if fields.get('proposal_review') is not None:
            ui.open_proposal_review(fields['proposal_review'])
        requests = [row for row in self.fields.get('input_requests',[])
                    if row.get('conversation')==ui.conv['id']]
        prompt = requests[0] if requests else None
        if (prompt or {}).get('id') != (self.prompt or {}).get('id'):
            self.prompt = prompt
            if prompt and getattr(ui,'history_browser',None) is not None:
                ui.close_overlay()  # Native job confirmation has presentation priority.
            if prompt and prompt['job']!=self.prompt_draft_job:
                self.prompt_draft_job=prompt['job']
                self.prompt_draft,self.prompt_draft_cursor=ui.input_buffer,ui.cursor
            self.prompt_entry = (ui.append('system',prompt['preview']+
                '\nReply after reading this preview; /answer TEXT also works. /stop cancels.') if prompt else None)
            if self.prompt_entry is not None:
                ui.rendered_message_ids.discard(id(self.prompt_entry))
        if 'activity' in fields:
            with ui.activity_feed.lock:
                ui.activity_feed.entries = collections.deque(fields['activity'])
                ui.activity_feed.revision += 1
        completion = self.fields.get('completed_answer')
        if completion != self.completion:
            self.completion = completion
            ui.history_speech = None
            ui.voice_answer = ({'session':ui.voice_server.directory.name,
                'conversation':completion['conversation'], 'turn':completion.get('message_id') or uuid.uuid4().hex,
                'text':completion['text']} if ui.voice_server is not None and completion and not ui.generating else None)
        if ui.generating:
            ui.voice_answer = None
        ui.transcript_dirty = ui.dirty = True

    def apply_backend_event(self, ui, event):
        if event[0] == 'application_frame':
            value = event[1]
            if value.get('kind') == 'state':
                self.apply_state(ui, value)
            elif value.get('kind') == 'reply':
                pending = self.callbacks.pop(value['request_id'], None)
                if pending is None:
                    raise ValueError('unknown application response')
                if pending[1] is not None:
                    pending[1](value.get('result'))
            else:
                raise ValueError('invalid application event')
            return True
        if event[0] == 'application_closed':
            self.closed.set()
            ui.generating = ui.maintaining = False
            ui.voice_answer = None
            notice = 'Application session closed. Pending outcomes may be uncertain; nothing is replayed. Authenticate a new session to inspect native state.'
            ui.append('error', notice)
            disconnected = [notice]
            for value, _ in self.callbacks.values():
                if value['operation'] == 'chat':
                    text = value['parameters']['text']
                    tip = 'Unacknowledged prompt copy above; inspect native history before resubmitting.'
                    ui.append('queued', text)
                    ui.append('system', tip)
                    disconnected.extend((text, tip))
            if getattr(ui, 'terminal_modes_active', False):
                if ui.input_buffer:
                    disconnected.extend(('Unsubmitted draft:', ui.input_buffer))
                ui.terminal_disconnect_messages = () if self.exiting else tuple(disconnected)
                ui.running = False
            return True
        return False


def RemoteApplication(channel, hello, initial, *, close, voice_directory=None):
    backend = ApplicationBackend(channel, hello, initial, close)
    return MotokoFrontend({'id':'','title':'Motoko','messages':[]}, backend=backend,
                          voice_directory=voice_directory)
