"""Job-scoped native prompts and print capture; normal terminal IO is unchanged."""
from __future__ import annotations

import builtins
import contextlib
import contextvars
import io
import sys
import threading
import uuid

from .terminal import strip_ansi

_owner = contextvars.ContextVar('motoko_interactive_owner',default=None)
_cancel = contextvars.ContextVar('motoko_interactive_cancel',default=None)
_stdout = contextvars.ContextVar('motoko_native_stdout',default=None)
_stderr = contextvars.ContextVar('motoko_native_stderr',default=None)
_install_lock = threading.Lock()
PREVIEW = 262144


class RoutedStream:
    def __init__(self, fallback, context):
        self.fallback,self.context = fallback,context
    def target(self):
        value = self.context.get()
        return value if value is not None else self.fallback
    def write(self,text): return self.target().write(text)
    def flush(self): return self.target().flush()
    def isatty(self): return self.target().isatty()
    def fileno(self): return self.fallback.fileno()
    @property
    def encoding(self): return self.fallback.encoding
    def __getattr__(self,name): return getattr(self.target(),name)


def install_routing():
    # Only headless application composition calls this. No global stdin or
    # builtins.input replacement; original CLI/TUI entry uses builtins directly.
    with _install_lock:
        if not isinstance(sys.stdout,RoutedStream): sys.stdout=RoutedStream(sys.stdout,_stdout)
        if not isinstance(sys.stderr,RoutedStream): sys.stderr=RoutedStream(sys.stderr,_stderr)


@contextlib.contextmanager
def _capture(target, context, stream, legacy):
    if not isinstance(stream,RoutedStream):
        with legacy(target): yield target
    else:
        token=context.set(target)
        try: yield target
        finally: context.reset(token)


def capture_stdout(target): return _capture(target,_stdout,sys.stdout,contextlib.redirect_stdout)
def capture_stderr(target): return _capture(target,_stderr,sys.stderr,contextlib.redirect_stderr)


@contextlib.contextmanager
def cancellation(event):
    token=_cancel.set(event)
    try: yield
    finally: _cancel.reset(token)


def input_available():
    return _owner.get() is not None or sys.stdin.isatty()


def native_input(prompt=''):
    owner=_owner.get()
    return owner.ask(prompt) if owner is not None else builtins.input(prompt)


class PreviewBuffer(io.StringIO):
    def __init__(self):
        super().__init__(); self.overflow=False
    def write(self,text):
        if self.tell()+len(text)>PREVIEW:
            self.overflow=True
            return len(text)
        return super().write(text)
    def take(self):
        if self.overflow: raise ValueError('Native prompt preview exceeds display capacity; no confirmation accepted.')
        value=self.getvalue();self.seek(0);self.truncate(0)
        return value


class InputManager:
    def __init__(self,controller):
        self.controller=controller
        self.lock=threading.Lock()
        self.pending={}

    def capture_owner(self):
        return (self.controller.conv,self.controller.conv['id'],
                getattr(self.controller,'interaction_epoch',0))

    def owner_current(self,owner):
        return (self.controller.conv is owner[0] and self.controller.conv['id']==owner[1]
                and getattr(self.controller,'interaction_epoch',0)==owner[2])

    def snapshot(self):
        with self.lock:
            return [dict(value['display']) for value in self.pending.values()]

    def cancel_all(self):
        with self.lock:
            for value in self.pending.values():
                value['cancelled']=True;value['event'].set()

    def reply(self,prompt_id,job,text):
        if (not isinstance(prompt_id,str) or not isinstance(job,str)
                or not isinstance(text,str) or len(text)>65536
                or any(ord(c)<32 or ord(c)==127 for c in text)):
            raise ValueError('invalid native prompt reply')
        with self.lock:
            value=self.pending.get(prompt_id)
            if (value is None or value['cancelled'] or value['event'].is_set()
                    or value['display']['job']!=job
                    or not self.owner_current(value['owner'])):
                raise ValueError('native prompt is no longer current')
            value['reply']=text;value['event'].set()

    @contextlib.contextmanager
    def command(self,label,*,captured_owner=None):
        manager=self
        captured_owner=self.capture_owner() if captured_owner is None else captured_owner
        cancel=_cancel.get()
        if (not self.controller.running or not self.owner_current(captured_owner)
                or cancel is not None and cancel.is_set()):
            raise RuntimeError('__motoko_stopped__')
        conversation=captured_owner[1]
        job=uuid.uuid4().hex
        preview=PreviewBuffer()
        class Owner:
            active=True
            def ask(self,prompt):
                cancel=_cancel.get()
                if (not self.active or not manager.controller.running or not manager.owner_current(captured_owner)
                        or cancel is not None and cancel.is_set()):
                    raise RuntimeError('__motoko_stopped__')
                text=strip_ansi(preview.take()+str(prompt))
                text=''.join(c if c.isprintable() or c in '\n\t' else repr(c)[1:-1] for c in text)
                if len(text)>PREVIEW: raise ValueError('Native prompt preview exceeds display capacity.')
                identifier=uuid.uuid4().hex
                value={'event':threading.Event(),'cancelled':False,'owner':captured_owner,
                       'display':{'id':identifier,'job':job,'conversation':conversation,'label':label,'preview':text}}
                with manager.lock:
                    if len(manager.pending)>=8: raise ValueError('Too many pending native prompts.')
                    manager.pending[identifier]=value
                try:
                    while not value['event'].wait(.05):
                        cancel=_cancel.get()
                        if (not self.active or not manager.controller.running or not manager.owner_current(captured_owner)
                                or cancel is not None and cancel.is_set()):
                            raise RuntimeError('__motoko_stopped__')
                    cancel=_cancel.get()
                    if (value['cancelled'] or not self.active or not manager.controller.running
                            or not manager.owner_current(captured_owner)
                            or cancel is not None and cancel.is_set()):
                        raise RuntimeError('__motoko_stopped__')
                    return value['reply']
                finally:
                    with manager.lock: manager.pending.pop(identifier,None)
        owner=Owner()
        token=_owner.set(owner)
        try:
            with capture_stdout(preview): yield
        finally:
            owner.active=False
            with self.lock:
                for value in self.pending.values():
                    if value['display']['job']==job:
                        value['cancelled']=True;value['event'].set()
            _owner.reset(token)
            if (preview.overflow or preview.getvalue().strip()) and self.owner_current(captured_owner):
                text = ('Native command output exceeded preview capacity; inspect its native result.'
                        if preview.overflow else preview.getvalue())
                self.controller.put_event(('native_command_note',captured_owner,text))
