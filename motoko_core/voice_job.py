"""Bounded process-local speech status; never model or conversation context."""
import re
import time

PENDING = {'preparing','recording','queued','running','retaining','validating','uncertain','cancelling'}
PHASES = PENDING | {'playing','paused','ready','completed','cancelled','failed'}
TRANSCRIPTION_LABELS = {
    'recording': 'Recording',
    'preparing': 'Preparing transcription',
    'queued': 'Waiting to transcribe',
    'running': 'Transcribing',
    'retaining': 'Receiving transcript',
    'validating': 'Checking transcript',
    'uncertain': 'Checking transcription status',
    'cancelling': 'Cancelling transcription',
}


def validate_notice(value, session):
    if (not isinstance(value, dict) or set(value) != {'text','job','progress_only'}
            or not isinstance(value['text'], str) or len(value['text']) > 240
            or type(value['progress_only']) is not bool):
        raise ValueError('invalid voice notice')
    job = value['job']
    if job is None:
        return value
    if (not isinstance(job, dict)
            or set(job) - {'mic_levels'} != {'token','sequence','kind','session','conversation','phase','pending','elapsed'}
            or job['session'] != session or not isinstance(job['token'], str)
            or not re.fullmatch('[a-f0-9]{32}', job['token'])
            or type(job['sequence']) is not int or not 1 <= job['sequence'] <= 2**53
            or not isinstance(job['kind'], str) or job['kind'] not in ('asr','tts')
            or not isinstance(job['phase'], str) or job['phase'] not in PHASES
            or type(job['pending']) is not bool or job['pending'] != (job['phase'] in PENDING)
            or type(job['elapsed']) is not int or not 0 <= job['elapsed'] <= 86400
            or not isinstance(job['conversation'], str) or not 1 <= len(job['conversation']) <= 128):
        raise ValueError('invalid voice job status')
    if 'mic_levels' in job:
        levels = job['mic_levels']
        if (job['kind'] != 'asr' or job['phase'] != 'recording'
                or not isinstance(levels, list) or len(levels) > 24
                or any(type(level) is not int or not 0 <= level <= 7 for level in levels)):
            raise ValueError('invalid microphone levels')
    return value


def job_status(job, conversation, *, received, now=None):
    if not job or not (job['pending'] or job['phase'] in ('playing','paused')):
        return ''
    age = max(0, int((time.monotonic() if now is None else now)-received))
    elapsed = min(86400, job['elapsed']+age)
    duration = f"{elapsed//60}m {elapsed%60:02d}s"
    hint = ''
    if job['kind'] == 'asr':
        phase = job['phase']
        label = TRANSCRIPTION_LABELS.get(phase, 'Dictation ' + phase)
        duration += ' recorded' if phase == 'recording' else ' total'
        if phase == 'recording':
            hint = ' · F9 stops recording'
        elif phase in ('preparing', 'queued', 'running', 'retaining'):
            hint = ' · F9 cancels transcription'
        elif phase == 'uncertain':
            hint = ' · F9 checks status'
    else:
        label = 'TTS ' + job['phase']
    where = ' (another conversation)' if job['conversation'] != conversation else ''
    stale = '; companion status delayed' if age >= 10 else ''
    return f"{label} · {duration}{hint}{where}{stale}"
