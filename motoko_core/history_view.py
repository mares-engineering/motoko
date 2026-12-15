"""Portable history-view errors. Sources and storage belong to the backend."""


class HistoryViewBusy(Exception):
    pass


class HistoryViewUnavailable(Exception):
    pass


def segment_lines(entry, render, width, *, selected=None):
    """Portable rendering shared by native and remote history viewports."""
    import os
    from .terminal import color_enabled, strip_ansi
    owner = getattr(render, '__self__', None)
    color = owner.display_assistant_color() if owner is not None and hasattr(owner, 'display_assistant_color') else None
    selection = (selected.get('message_id'),selected.get('digest')) if selected else None
    key = (width, tuple(entry['cursor']), entry['message_id'], entry['digest'],
           entry['content'], entry['timestamp'], entry['role'], entry['continued'],
           selection, color, os.environ.get('TERM',''), color_enabled())
    if entry.get('_display_key') == key:
        return entry['_display_lines']
    def plain(text):
        return "".join(c for c in strip_ansi(str(text)).replace("\t", "    ")
                       if c.isprintable() or c == "\n")
    heading = f"Message {entry['cursor'][0] + 1} · {plain(entry['timestamp']) or 'undated'}"
    if entry["continued"]:
        heading += " · continued"
    lines = render({"role": "system", "content": heading}, width) + render(
        dict(entry, content=plain(entry["content"])), width)
    entry['_display_key'], entry['_display_lines'] = key, lines
    return lines
