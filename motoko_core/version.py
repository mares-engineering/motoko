"""Portable UI identity; no configuration or conversation storage access."""
import re

APP_VERSION = '0.1.0'


def startup_banner(version, revision=''):
    label = 'v'+version
    match = re.fullmatch(r'([0-9a-f]{7,40})(-dirty)?', revision)
    if match:
        label += '+'+match[1][:7]+(match[2] or '')
    return f'Motoko by Mares Engineering ({label})'
