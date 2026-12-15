"""Headless adapter of Motoko's original application controller and services.

No terminal loop, shell, remote storage implementation or second chat lifecycle.
Deployment supplies the native runtime after account/catalog admission. All
canonical effects run through the same hooks as the ordinary native frontend.
"""
from __future__ import annotations

import time
import functools

from .application_controller import MotokoApplication
from .application_commands import check_catalog, dispatch, parse_command
from .conversation_backend import FacadeBackend
from .interactive_io import InputManager, install_routing


class NativeApplication(MotokoApplication):
    def __init__(self, native, conv):
        self.native = native
        self.completed_answer = None
        self.returned_draft = None
        self.interaction_epoch = 0
        self.interaction_conversation = conv
        install_routing()
        self.input_manager = InputManager(self)
        check_catalog(native.SLASH_COMMANDS)
        super().__init__(conv, backend=FacadeBackend(native.LocalConversationBackend))

    def flush_active_answer_transcript(self, content=None):
        # Headless presentation updates data only. Persistence still belongs to
        # persist_completed_answer and the original evidence guard.
        if content is not None and self.answer_entry is not None:
            self.answer_entry['content'] = content

    def apply_display_event(self, event):
        if event[0]=='native_command_note':
            if not self.input_manager.owner_current(event[1]): return False
            event=('system_note',event[2])
        result = super().apply_display_event(event)
        if event[0] == 'done' and not self.generating:
            self.completed_answer = {'conversation':self.conv['id'], 'text':event[1],
                'message_id':next((row.get('message_id','') for row in reversed(self.conv.get('messages',[]))
                                  if row.get('role') == 'assistant'), '')}
        return result

    def begin_answer_display(self):
        self.completed_answer = None
        super().begin_answer_display()

    def reset_conversation_view(self):
        if self.conv is not self.interaction_conversation:
            self.interaction_epoch += 1
            self.interaction_conversation = self.conv
            self.input_manager.cancel_all()
        self.completed_answer = None
        super().reset_conversation_view()

    def return_input_draft(self, text):
        super().return_input_draft(text)
        self.returned_draft = text

    def handle_command(self, text):
        # Used only by native application code. Wire callers use typed operations.
        if text.strip() == '/retry':
            self.retry_current_answer()
            return
        dispatch(self.native, self, parse_command(text))

    def interactive_command(self, label, func):
        owner=self.input_manager.capture_owner()
        @functools.wraps(func)
        def run(*args,**kwargs):
            with self.input_manager.command(label,captured_owner=owner):
                return func(*args,**kwargs)
        return run

    def run_blocking_command(self, label, func, *, on_complete=None):
        self.native.LocalConversationBackend.run_blocking_command(self,label,
            self.interactive_command(label,func),on_complete=on_complete)

    def start_report_command(self,label,func):
        self.native.LocalConversationBackend.start_report_command(self,label,self.interactive_command(label,func))

    def stop_active_answer(self):
        self.input_manager.cancel_all()
        return self.native.LocalConversationBackend.stop_active_answer(self)

    def request_pause(self):
        self.input_manager.cancel_all()
        return self.native.LocalConversationBackend.request_pause(self)

    def apply_intent(self, intent):
        self.last_input_at = time.monotonic()
        self.preempt_automatic_study_for_input()
        self.welcome_dismissed = True
        dispatch(self.native, self, intent)

    def close_overlay(self):
        self.history_browser = None
        self.proposal_review = None
        self.overlay_title = self.overlay_lines = None
        self.overlay_scroll = 0
        self.active_report_token = 0
        self.maybe_start_queued_prompt()

    def tick(self):
        self.drain_events()
        self.maybe_retry_deferred_maintenance()

    def maybe_start_queued_prompt(self):
        return super().maybe_start_queued_prompt() if self.running else False

    def start_maintenance(self, *, resumed=False):
        if self.running:
            self.native.LocalConversationBackend.start_maintenance(self, resumed=resumed)

    def disconnect(self):
        # Do not clear durable queued prompts on disconnect: their recovery is
        # native-owned. Explicit /stop retains its ordinary queue-clear effect.
        self.running = False
        self.input_manager.cancel_all()
        self.cancel_event.set()
        self.close_active_model_request()
        for job in self.jobs.active():
            self.jobs.request_stop(job.job_id)

    def display_state(self):
        """Explicit presentation fields, never a dump of the native object."""
        _, activity = self.activity_feed.snapshot()
        conversation = {'id': self.conv['id'], 'title': self.conv.get('title', 'Untitled'),
                        'memory_proposal_count': len(self.conv.get('memory_review_proposals', []))}
        if self.conv.get('chat_project_id'):
            self.refresh_display_cache()
            conversation['chat_project_name'] = self.cached_project_name
        return {
            'conversation': conversation,
            'messages': self.messages,
            'welcome_dismissed': self.welcome_dismissed,
            'history': self.history,
            'pending_prompts': list(self.pending_prompts),
            'status': self.status,
            'generating': self.generating,
            'maintaining': self.maintaining,
            'study_running': self.study_running,
            'study_status': self.study_status,
            'cwd_index_offer': self.cwd_index_offer,
            'cwd_indexing': self.cwd_indexing,
            'index_progress': self.index_progress,
            'kv_notice': self.kv_notice_active(),
            'maintenance_status': self.maintenance_status,
            'report_running': self.report_running,
            'report_status': self.report_status,
            'foreground_running': self.foreground_running,
            'foreground_status': self.foreground_status,
            'answer_phase': self.answer_phase,
            'answer_reasoning': self.answer_reasoning,
            'answer_index': next((i for i, row in enumerate(self.messages) if row is self.answer_entry), None),
            'model_badge': self.display_model_badge(),
            'assistant_color': self.display_assistant_color(),
            'overlay_title': self.overlay_title,
            'overlay_lines': self.overlay_lines,
            'proposal_review': self.proposal_review.snapshot if self.proposal_review else None,
            'activity': activity,
            'completed_answer': self.completed_answer if not self.generating else None,
            'running': self.running,
            'input_requests': self.input_manager.snapshot(),
        }
