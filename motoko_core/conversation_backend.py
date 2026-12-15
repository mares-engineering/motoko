"""Small service binding for the native frontend, with no ambient engine imports.

The local facade keeps its existing functions and test injection points. Bind
only its explicitly supplied service class to a view; remote mode supplies a
different backend and never loads the facade or these local capabilities.
"""
from functools import partial
from types import FunctionType


class FacadeBackend:
    remote_application = False
    terminal_handoff = False
    event_limit = 0
    background_services = True
    command_busy = False
    command_rows = None
    message_limit = 0
    paged_conversations = False
    paged_history = False
    command_aliases = {}

    def __init__(self, services):
        self.services = services

    def bind_ui_hook(self, view, name):
        function = vars(self.services).get(name)
        if name.startswith('_') or not isinstance(function, FunctionType):
            raise AttributeError(name)
        return partial(function, view)


class ServiceBackend:
    """Bind only declared view hooks; backend state stays outside the frontend."""
    terminal_handoff = False
    remote_application = False
    event_limit = 32
    background_services = False
    command_busy = False
    command_rows = None
    paged_conversations = False
    paged_history = False
    command_aliases = {}
    view_hooks = frozenset()

    def defer_input_action(self, view, action):
        return False

    def bind_ui_hook(self, view, name):
        if name not in self.view_hooks:
            raise AttributeError(name)
        return partial(getattr(self, name), view)
