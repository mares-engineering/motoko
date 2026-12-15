"""Code-owned native application capabilities, independent of transport.

An operation selects one existing native request builder. Arguments are data,
never a command name, callable, argv, expression or shell program. Builders keep
their original permission, allowlist, confirmation and job semantics.
"""
from __future__ import annotations

from dataclasses import dataclass

from .commands import (COMMAND_KIND_FOREGROUND_JOB, COMMAND_KIND_MUTATION, COMMAND_KIND_REPORT, command_primary,
                       normalize_command_request)


@dataclass(frozen=True)
class Capability:
    prefix: str
    family: str
    argument: bool = True


# Explicit registry: adding a native command never grants remote authority by
# accident. Families below select concrete code-owned functions, not attributes
# derived from requests.
CAPABILITIES = {}

# Optional, typed controls for the already-admitted full native application.
# These are not grants to the distinct restricted message API. Keep the exact
# legacy command capability set stable for old native clients.
HISTORY_CONTROLS = frozenset({"history.select", "history.message", "history.fork.prepare",
                              "history.fork.confirm", "answer.resolve"})
RETRY_ANSWER_FEATURE = 'answer-retry-v1'
RETRY_ANSWER_OPERATION = 'answer.retry'


def _declare(family, prefixes, *, argument=True):
    for prefix in prefixes.split(','):
        prefix = prefix.strip()
        operation = prefix.removeprefix('/').replace(' ', '.')
        if operation in CAPABILITIES:
            raise RuntimeError('duplicate application capability')
        CAPABILITIES[operation] = Capability(prefix, family, argument)


_declare('report', '/help,/tips,/about,/sources,/diagnose,/status,/last-call,/model-routes, '
         '/retrieval-eval,/feedback-eval,/action-eval,/identity,/permissions,/code-map,/self-eval', argument=False)
_declare('report', '/models,/model-status,/retrieval-debug,/retrieval-preview, '
         '/skill suggestions,/code-query')
_declare('evidence', '/evidence-build,/evidence-refresh,/evidence-query')
_declare('vector', '/vector-plan,/vector-build,/vector-refresh,/vector-doctor, '
         '/vector-query,/vector-eval')
_declare('model', '/model,/context,/reasoning,/model-stop,/model-metrics,/slot-cache')
_declare('settings', '/permissions set')
_declare('index', '/indexes,/index-plan,/index-quality,/index-repair, '
         '/index-storage,/index-cleanup,/source-lifecycle,/tasks,/corpus-profile')
_declare('topic', '/topics,/topic-show,/dossiers,/dossier-show')
_declare('memory_report', '/memories,/skills,/tools,/memory review,/memory search, '
         '/skill list,/skill show,/skill view,/skill support,/skill tools,/skill scan, '
         '/skill curator,/skill lifecycle,/skill suggestion,/skill suggestion-show, '
         '/skill plan,/action plan,/action preview,/action validate,/action run, '
         '/action apply,/action ledger,/action result,/action proposals,/action apply-proposal, '
         '/goal plan,/goal list,/goal ls,/goal preview,/goal run,/goal runs,/goal run-list, '
         '/goal resume,/goal proposals,/goal apply,/worktree,/worktree list,/worktree ls, '
         '/worktree create,/worktree merge,/worktree remove,/personality,/profile')
_declare('memory', '/remember,/forget,/memory edit,/memory importance,/memory pin,/memory unpin')
_declare('skill', '/skill learn,/skill delete,/skill curator suggest,/skill lifecycle suggest, '
         '/skill pin,/skill unpin,/skill archive,/skill restore,/skill patch, '
         '/skill write-file,/skill remove-file,/skill accept,/skill reject, '
         '/skill approve-tool,/skill review,/skill upgrade')
_declare('context', '/read,/image,/images clear,/attach-index,/attach-topic,/attach-dossier')
_declare('repo', '/repo status,/repo diff,/repo log,/repo review')
_declare('conversation', '/rename,/title')
_declare('feedback', '/feedback,/up,/down')
_declare('recall', '/recall,/notes')
_declare('blocking', '/profile-refresh,/study,/bg-now,/compact,/memorize,/index, '
         '/index-resume,/resume-work,/topic,/deepen,/dossier')
_declare('lifecycle', '/new,/fork,/delete,/resume,/stop,/clear-queue,/pause,/exit')

DENIED = set()  # Existing native role/permission gates decide outcomes.
LOCAL_PRESENTATION = {'/voice', '/activity', '/history', '/', '/commands', '/quit', '/cancel'}


def validate_intent(value):
    if (not isinstance(value, dict) or set(value) != {'operation', 'argument'}
            or value.get('operation') not in CAPABILITIES):
        raise ValueError('application capability unavailable')
    spec = CAPABILITIES[value['operation']]
    argument = value.get('argument')
    if (not isinstance(argument, str) or len(argument) > 8 * 1024 * 1024
            or any(ord(c) < 32 and c != '\t' for c in argument)
            or '\x7f' in argument or (not spec.argument and argument.strip())):
        raise ValueError('invalid application argument')
    return spec, argument


def parse_command(text):
    """Convert native single-line input to one explicit capability and data."""
    text = text.strip()
    if text == 'feedback' or text.startswith('feedback '):
        text = '/' + text
    for operation, spec in sorted(CAPABILITIES.items(), key=lambda pair: -len(pair[1].prefix)):
        if text == spec.prefix or text.startswith(spec.prefix + ' '):
            result = {'operation': operation, 'argument': text[len(spec.prefix):].strip()}
            validate_intent(result)
            return result
    raise ValueError('application capability unavailable')


def dispatch(native, controller, intent):
    spec, argument = validate_intent(intent)
    # This text is constructed from an admitted fixed prefix and one data field.
    # Only the selected builder sees it; no generic facade/TUI dispatch occurs.
    text = spec.prefix + (' ' + argument if argument else '')
    if spec.family == 'lifecycle':
        if spec.prefix == '/new':
            controller.create_new_conversation(argument or None)
        elif spec.prefix == '/fork':
            controller.fork_current_conversation(argument or None)
        elif spec.prefix == '/delete':
            controller.delete_current_conversation(argument.lower())
        elif spec.prefix == '/resume':
            if not argument:
                raise ValueError('a conversation selector is required')
            controller.resume_conversation_view(argument)
        elif spec.prefix == '/stop':
            if not controller.stop_active_answer():
                controller.append('system', 'Motoko is not currently answering.')
        elif spec.prefix == '/clear-queue':
            count = controller.clear_queued_prompts()
            controller.append('system', f'discarded {count} queued prompt(s)' if count else 'no queued prompts')
        elif spec.prefix == '/pause':
            controller.request_pause()
        elif spec.prefix == '/exit':
            controller.close_for_exit()
            controller.running = False
        return
    builders = {
        'report': lambda: native.report_command_request(text, controller.conv),
        'evidence': lambda: native.evidence_command_request(text, controller.conv),
        'vector': lambda: native.vector_command_request(text, controller.conv),
        'model': lambda: native.model_command_request(text, controller.conv),
        'settings': lambda: native.settings_command_request(text),
        'index': lambda: native.index_report_command_request(text, controller.conv),
        'topic': lambda: native.topic_dossier_report_command_request(text),
        'memory_report': lambda: native.memory_profile_report_command_request(text, controller.conv),
        'memory': lambda: native.memory_mutation_command_request(text, controller.conv),
        'skill': lambda: native.skill_mutation_command_request(text, controller.conv),
        'context': lambda: native.context_attachment_command_request(text, controller.conv),
        'repo': lambda: native.repo_command_request(text, controller.conv),
        'conversation': lambda: native.conversation_mutation_command_request(text, controller.conv),
        'feedback': lambda: native.feedback_command_request(text, controller.conv),
        'recall': lambda: native.recall_command_request(text, controller.conv),
        'blocking': lambda: native.blocking_command_request(text, controller.conv),
    }
    request = builders[spec.family]()
    if request is None:
        raise ValueError('invalid native application arguments')
    mutation = spec.family in {'model','settings','memory','skill','context','repo','conversation','feedback'}
    kind = (COMMAND_KIND_MUTATION if mutation else COMMAND_KIND_FOREGROUND_JOB
            if spec.family == 'recall' else COMMAND_KIND_REPORT)
    mutates = mutation or spec.family in {'recall','evidence','index','vector'}
    request = normalize_command_request(request, kind=kind, mutates_state=mutates)
    if request.kind == COMMAND_KIND_FOREGROUND_JOB or spec.family == 'blocking':
        controller.run_blocking_command(request.label, request.run)
    else:
        controller.start_report_command(request.label, request.run)


def check_catalog(rows):
    """Fail explicitly when native adds a workflow not classified by this scope."""
    primaries = {command_primary(spec.prefix) for spec in CAPABILITIES.values()}
    missing = {command_primary(name) for name, _ in rows} - primaries - DENIED - LOCAL_PRESENTATION - {'/retry', '/project', '/projects'}
    if missing:
        raise ValueError('unclassified native application capabilities: ' + ', '.join(sorted(missing)))
