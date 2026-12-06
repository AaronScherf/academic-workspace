# pipelines/transcribe_notes/framed_explainer/latex_repair.py
"""Repair LaTeX whose backslash was eaten by JSON.

An agent that writes a LaTeX command with a single backslash inside a JSON string
produces a JSON escape: "\\frac" parses as a form feed plus "rac", "\\to" as a tab plus "o",
"\\theta" as a tab plus "heta". A form feed is not legal in the SVG an Obsidian note is
rendered through, so the card shows as a grey box; the others silently corrupt the maths.
"""
from __future__ import annotations

import re

_MATH = re.compile(r"\$[^$]*\$")
_ESCAPES = {"\x0c": "\\f", "\x08": "\\b", "\x0b": "\\v", "\t": "\\t", "\n": "\\n", "\r": "\\r"}
_NEVER_TEXT = "\x0c\x08\x0b"        # form feed, backspace, vertical tab: never real card text
_ALL = _NEVER_TEXT + "\t\n\r"


def _fix(chars: str, piece: str) -> tuple[str, int]:
    count = 0

    def sub(m: re.Match) -> str:
        nonlocal count
        count += 1
        return _ESCAPES[m.group(0)]

    return re.sub("[" + chars + "]", sub, piece), count


def repair_text(text: str) -> tuple[str, int]:
    """Inside $...$ every eaten escape is put back; outside math only the characters that
    can never be real text (so a genuine newline or tab in prose is left alone)."""
    out, total, last = [], 0, 0
    for m in _MATH.finditer(text):
        for chars, piece in ((_NEVER_TEXT, text[last:m.start()]), (_ALL, m.group(0))):
            fixed, n = _fix(chars, piece)
            out.append(fixed)
            total += n
        last = m.end()
    fixed, n = _fix(_NEVER_TEXT, text[last:])
    out.append(fixed)
    return "".join(out), total + n


def repair_latex_escapes(result) -> int:
    """Repair every string inside `result` (dicts and lists) in place; returns the number of
    characters repaired."""
    total = 0
    items = result.items() if isinstance(result, dict) else enumerate(result)
    for key, value in list(items):
        if isinstance(value, str):
            fixed, n = repair_text(value)
            if n:
                result[key] = fixed
                total += n
        elif isinstance(value, (dict, list)):
            total += repair_latex_escapes(value)
    return total
