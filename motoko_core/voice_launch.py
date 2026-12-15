"""Early, state-free dispatch to an optional deployment-owned audio companion."""
import argparse


def voice_command(arguments):
    # Global launch flags only: never reinterpret a chat/subcommand argument.
    if '--voice' not in arguments[:2]:
        return None
    parser = argparse.ArgumentParser(prog='motoko', description=__doc__)
    parser.add_argument('--voice', action='store_true', required=True,
                        help='attach the installed local audio companion')
    parser.add_argument('--remote', action='store_true',
                        help='use the deployment-approved remote context')
    parser.add_argument('--voice-language', choices=('en', 'es', 'ru'))
    parser.add_argument('--voice-input', help='optional local microphone name')
    parser.add_argument('remote_alias', nargs='?', choices=('remote',))
    options = parser.parse_args(arguments)
    command = ['motoko-voice']
    if options.voice_language:
        command += ['--language', options.voice_language]
    if options.voice_input:
        command += ['--input', options.voice_input]
    if options.remote or options.remote_alias:
        command.append('--remote')
    return command
