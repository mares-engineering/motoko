"""Constrained native application session; deployment owns authenticated IO."""
from __future__ import annotations

import contextlib
import os
import time
import uuid

from .application_commands import (CAPABILITIES, DENIED, HISTORY_CONTROLS,
                                   RETRY_ANSWER_FEATURE, RETRY_ANSWER_OPERATION)
from .application_wire import DisplayPublisher
from .native_application import NativeApplication
from .episodic_history import HistoryError
from .history_view import HistoryViewBusy, HistoryViewUnavailable
from .state import FileLockBusy


def _text(value, *, limit=8*1024*1024, multiline=False):
    if (not isinstance(value, str) or len(value) > limit
            or any(ord(c) < 32 and c not in ('\t\n' if multiline else '\t') for c in value)
            or '\x7f' in value):
        raise ValueError('invalid application text')
    return value


class ApplicationSession:
    """One controller, one ordered connection, no durable replay/cache schema."""
    def __init__(self, native, conversation=None):
        self.native = native
        if conversation is None:
            conversation = native.new_conversation(None)
            native.save_conversation(conversation)
        conversation = native.prepare_conversation_resume(conversation)
        self.controller = NativeApplication(native, conversation)
        self.identifier = uuid.uuid4().hex
        self.sequence = 0
        self.history = None
        self.publisher = DisplayPublisher()

    def hello(self):
        return {'kind':'hello', 'session':self.identifier,
                'capabilities':sorted(CAPABILITIES), 'denied':sorted(DENIED),
                'commands':self.native.SLASH_COMMANDS,
                'simple_commands':sorted(self.native.SIMPLE_SLASH_COMMANDS),
                'features':['selected-history-v1', RETRY_ANSWER_FEATURE, 'chat-projects-v1',
                            'memory-proposals-v1', 'shared-memory-v1']}

    def handle(self, frame):
        if (set(frame) != {'version','session','sequence','request_id','conversation','operation','parameters'}
                or frame['version'] != 1 or type(frame['sequence']) is not int
                or frame['sequence'] != self.sequence+1 or frame['session'] != self.identifier
                or not isinstance(frame['request_id'], str)
                or str(uuid.UUID(frame['request_id'])) != frame['request_id']
                or not isinstance(frame['parameters'], dict)):
            raise ValueError('invalid application request')
        self.sequence = frame['sequence']
        app, operation, args = self.controller, frame['operation'], frame['parameters']
        if frame['conversation'] != app.conv['id']:
            raise ValueError('conversation changed; refresh before acting')
        if operation == 'chat' and set(args) == {'text'}:
            text = _text(args['text'], multiline=True)
            if not text.strip():
                raise ValueError('empty application prompt')
            app.last_input_at = time.monotonic()
            app.preempt_automatic_study_for_input()
            app.returned_draft = None
            app.submit_text(text, literal=True)
            return {'draft_return':app.returned_draft} if app.returned_draft is not None else None
        if operation == 'command' and set(args) == {'intent'}:
            app.apply_intent(args['intent'])
            return None
        if operation == 'memory.proposals' and (not args or set(args) == {'decisions'}):
            app.last_input_at = time.monotonic()
            app.preempt_automatic_study_for_input()
            app.request_memory_proposals(args.get('decisions'))
            return None
        if operation == 'memory.background' and set(args) == {'argument'}:
            argument = _text(args['argument'], limit=64)
            conversation = app.conv
            app.start_report_command('Personal background', lambda: self.native.memory_background_command_text(conversation, argument))
            return None
        if operation == 'memory.sharing' and set(args) == {'argument'}:
            argument = _text(args['argument'], limit=32)
            conversation = app.conv
            app.run_blocking_command('Memory sharing', lambda: self.native.memory_sharing_command_text(conversation, argument))
            return None
        if operation in {'project.' + action for action in ('list','show','delete','create','rename','move','remove','memory',
                                                            'instructions','add-source','remove-source','sources')}:
            if set(args) != {'argument'} or app.generating or app.maintaining or app.command_work_running():
                raise ValueError('project command unavailable while busy or invalid')
            argument = _text(args['argument'], limit=8192)
            action = operation.partition('.')[2]
            conversation = app.conv
            app.start_report_command('Chat projects', lambda: self.native.chat_project_command(conversation, action, argument))
            return None
        if operation == RETRY_ANSWER_OPERATION and not args:
            app.last_input_at = time.monotonic()
            app.preempt_automatic_study_for_input()
            app.retry_current_answer()
            return None
        if operation in {'choices', 'project.choices'} and set(args) == {'text','cursor'}:
            text = _text(args['text'], limit=8192)
            cursor = args['cursor']
            if type(cursor) is not int or not 0 <= cursor <= len(text):
                raise ValueError('invalid completion cursor')
            app.input_buffer, app.cursor = text, cursor
            # Older clients understand conversation choices but have no folder action.
            if operation == 'choices' and text.lstrip().split(maxsplit=1)[:1] == ['/resume']:
                from . import chat_projects, chat_directory
                directory = self.native.conversations_dir()
                if chat_projects.page(directory):
                    options = chat_directory.find_chats(directory, text.lstrip()[len('/resume'):].strip())
                    return {'text': text, 'cursor': cursor, 'choices': options}
            # Original native selection, recency, disambiguation and labels.
            return {'text':text, 'cursor':cursor, 'choices':app.compute_dropdown_options()}
        if operation == 'history.open' and not args:
            self.history = app.history_view()
            self.history_conversation = app.conv['id']
            app.open_overlay('Conversation history', '')
            app.history_browser = self.history
            return None
        if operation == 'history.view' and set(args) == {'width','height','delta'}:
            if (self.history is None or self.history_conversation != app.conv['id']
                    or any(type(args[k]) is not int for k in args)
                    or not 20 <= args['width'] <= 1000 or not 1 <= args['height'] <= 300
                    or not -1000 <= args['delta'] <= 1000):
                raise ValueError('invalid history view')
            from .tui_render import message_display_lines
            render = lambda row, width: message_display_lines(row, width,
                assistant_color=app.display_assistant_color())
            lines = self.history.view(args['width'], args['height'], render, delta=args['delta'])
            return {'lines':lines, 'segments':[{key: row[key] for key in
                ('cursor','message_id','digest','role','timestamp','content','continued')}
                for row in self.history.entries], 'position':self.history.position,
                'selected':self.history.selected}
        if operation in HISTORY_CONTROLS - {'answer.resolve'}:
            if self.history is None or self.history_conversation != app.conv['id']:
                raise ValueError('history selection unavailable; reopen history')
            if operation == 'history.select' and set(args) == {'direction'}:
                if type(args['direction']) is not int or args['direction'] not in {-1,1}:
                    raise ValueError('invalid selection direction')
                return {'selected':self.history.browser.select(args['direction'])}
            if operation == 'history.message' and set(args) == {'selection','purpose'}:
                return self.history.browser.resolve(args['selection'],args['purpose'])
            if operation in {'history.fork.prepare','history.fork.confirm'}:
                if (app.generating or app.maintaining or app.command_work_running() or app.pending_prompts):
                    raise ValueError('finish or stop active work and clear queued prompts before forking')
                if operation == 'history.fork.prepare' and not args:
                    return self.history.browser.prepare_fork()
                if operation == 'history.fork.confirm' and set(args) == {'confirmation'}:
                    reference, revision = self.history.browser.confirm_fork(args['confirmation'])
                    app.fork_current_conversation(None, through=reference, expected_revision=revision)
                    return None
            raise ValueError('invalid message action')
        if operation == 'answer.resolve' and set(args) == {'message_id','digest'}:
            # Current-answer replay remains bound to the native completed turn;
            # history speech instead uses its server-owned selection token.
            completed = app.completed_answer
            if (not completed or app.generating or completed['conversation'] != app.conv['id']
                    or completed['message_id'] != args['message_id']):
                return None
            from .message_actions import resolve_answer
            return resolve_answer(self.native.conversation_path(app.conv['id']), args['message_id'], args['digest'])
        if operation == 'overlay.close' and not args:
            app.close_overlay()
            return None
        if operation == 'input.preempt' and not args:
            app.last_input_at = time.monotonic()
            app.preempt_automatic_study_for_input()
            return None
        if operation == 'input.remember' and set(args) == {'text'}:
            app.remember_input_history(_text(args['text'], multiline=True))
            return None
        if operation == 'input.reply' and set(args) == {'prompt','job','text'}:
            app.input_manager.reply(args['prompt'],args['job'],args['text'])
            return None
        if operation == 'cwd.answer' and set(args) == {'answer'}:
            answer = args['answer']
            if answer not in ('y','yes','n','no') or app.cwd_index_offer is None:
                raise ValueError('no pending corpus decision')
            app.handle_cwd_index_answer(answer)
            return None
        raise ValueError('application operation unavailable')

    def run(self, channel, *, cancelled, max_seconds):
        deadline, next_display = time.monotonic()+max_seconds, 0.0
        app = self.controller
        try:
            channel.send(self.hello())
            update = self.publisher.update(app.display_state())
            channel.send(update)
            app.start_session_services()
            while app.running and not cancelled.is_set() and time.monotonic() < deadline:
                frame = channel.receive(.025)
                if frame is not None:
                    try:
                        result = self.handle(frame)
                    except (ValueError, SystemExit) as error:
                        # Native user-facing refusal only; no traceback or state
                        # dumps. The connection never retries a mutation.
                        app.append('error', str(error))
                        result = {'refused':True}
                    except (HistoryViewBusy, FileLockBusy):
                        if frame.get('operation') not in ('answer.resolve','history.message'):
                            app.append('system','History is busy; retry the message action.')
                        result = {'refused':True,'busy':True}
                    except HistoryViewUnavailable:
                        app.append('system','History changed or is unavailable; close and reopen it.')
                        result = {'refused':True}
                    except HistoryError:
                        latest = self.native.load_conversation_exact(app.conv['id'])
                        if latest is not None:
                            app.conv = self.native.prepare_conversation_resume(latest)
                            app.reset_conversation_view()
                        app.append('error','Conversation changed; draft was not accepted. Review native history before retrying.')
                        result = {'refused':True}
                    # Publish accepted state before its acknowledgement. The
                    # frontend must never observe an acknowledged answer/job
                    # as idle before its first busy display arrives.
                    update = self.publisher.update(app.display_state())
                    if update is not None:
                        channel.send(update)
                    channel.send({'kind':'reply','request_id':frame.get('request_id'), 'result':result})
                app.tick()
                if time.monotonic() >= next_display:
                    update = self.publisher.update(app.display_state())
                    if update is not None:
                        channel.send(update)
                    next_display = time.monotonic()+.08
            update = self.publisher.update(app.display_state())
            if update is not None:
                channel.send(update)
        finally:
            app.disconnect()
            # Give native cancellation/persistence a short grace period before
            # the deployment process-group deadline forcibly reaps workers.
            until = time.monotonic()+2
            while app.jobs.active() and time.monotonic() < until:
                app.drain_events()
                time.sleep(.02)
