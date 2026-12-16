"""Bounded JSON pretty-printing for complete fullscreen result bodies."""

from __future__ import annotations

import json
import re

from rich.text import Text

from fast_agent.ui.live.styles import resolve_style

_MAX_CHARS = 256 * 1024
_MAX_LINES = 2_000
_MAX_DEPTH = 64
_MAX_UNSAFE = 1_024

# After validation, only strings can contain punctuation or whitespace. Consume
# trailing whitespace so the next character tells us if a string is a key.
_TOKEN = re.compile(r'("(?:[^"\\]|\\.)*+"|[\w.+-]+|\S)\s*')
_UNSAFE = re.compile(r"[\x7f-\x9f\u2028\u2029\ud800-\udfff]")


def _reject_constant(value: str) -> None:
    raise ValueError(value)


def format_json_result(value: str, *, no_color: bool) -> Text | None:
    """Format a sanitized object or array, or leave the caller's plain fallback intact."""
    if len(value) > _MAX_CHARS:
        return None
    value = value.strip(" \t\r\n")
    if not value.startswith(("{", "[")) or not value.endswith(("}", "]")):
        return None

    # Validate only. Rendering the original tokens retains duplicate keys, exact
    # numeric literals and escapes (notably escaped terminal control characters).
    try:
        json.loads(value, parse_int=str, parse_float=str, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None

    # Raw C1 controls, Unicode line separators and surrogates can only occur
    # inside strings. Bound the work and expansion of escaping pathological runs.
    value, escaped = _UNSAFE.subn(lambda m: f"\\u{ord(m[0]):04x}", value, count=_MAX_UNSAFE + 1)
    if escaped > _MAX_UNSAFE:
        return None

    key = resolve_style("syntax.type", no_color=no_color)
    string = resolve_style("syntax.string", no_color=no_color)
    number = resolve_style("syntax.number", no_color=no_color)
    keyword = resolve_style("syntax.keyword", no_color=no_color)
    result = Text(no_wrap=False)
    lines = 1
    depth = 0
    previous = ""
    for match in _TOKEN.finditer(value):
        token = match[1]
        if token in "}]":
            depth -= 1
            newline = previous not in ("{", "[")  # Keep empty containers inline.
        else:
            newline = previous in ("{", "[", ",")
        # At most two spans (key and value) per line, so the line budget
        # also bounds Rich's highlighting work.
        if newline:
            lines += 1
            if lines > _MAX_LINES:
                return None
            result.append("\n" + "  " * depth)

        style = None
        if token in "[{":
            depth += 1
            if depth > _MAX_DEPTH:
                return None
        elif token.startswith('"'):
            style = key if value.startswith(":", match.end()) else string
        elif token in ("true", "false", "null"):
            style = keyword
        elif token[0] in "-0123456789":
            style = number

        result.append(token, style=style)
        if token == ":":
            result.append(" ")
        if len(result) > _MAX_CHARS:
            return None
        previous = token

    return result
