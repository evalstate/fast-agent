"""Bounded Rich output previews shared by fullscreen and scrollback."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING

from rich.text import Text

from fast_agent.ui.live.json_display import format_json_result
from fast_agent.ui.live.styles import resolve_style

if TYPE_CHECKING:
    from rich.style import Style

    from fast_agent.ui.live.styles import GlyphSet

_DETAIL_PAYLOAD_CACHE_MAX = 256
_DETAIL_PAYLOAD_CACHE: OrderedDict[tuple[int, int, int, int, int], tuple[str, int]] = OrderedDict()


def _payload_lines(text: str) -> list[str]:
    # Omission counts index the original string. Unlike splitlines(), keep CR
    # and Unicode separators intact so joining with LF preserves those offsets.
    return text.removesuffix("\n").split("\n")


def cap_detail_payload(text: str, *, max_lines: int = 40, max_chars: int = 2400) -> tuple[str, int]:
    """Bound automatic detail-mode payloads so giant MCP/JSON dumps stay navigable."""
    key = (id(text), len(text), hash(text), max_lines, max_chars)
    cached = _DETAIL_PAYLOAD_CACHE.get(key)
    if cached is not None:
        _DETAIL_PAYLOAD_CACHE.move_to_end(key)
        return cached

    sample = text if len(text) <= max_chars + max_lines + 1 else text[: max_chars + max_lines + 1]
    lines = _payload_lines(sample)
    clipped = text
    if len(lines) > max_lines:
        clipped = "\n".join(lines[:max_lines])
    if len(clipped) > max_chars:
        clipped = clipped[:max_chars]
    omitted = max(0, len(text) - len(clipped))
    result = (clipped, omitted)
    _DETAIL_PAYLOAD_CACHE[key] = result
    if len(_DETAIL_PAYLOAD_CACHE) > _DETAIL_PAYLOAD_CACHE_MAX:
        _DETAIL_PAYLOAD_CACHE.popitem(last=False)
    return result


def render_output_preview(
    value: str,
    *,
    copy_hint: str,
    glyphs: GlyphSet,
    no_color: bool,
    expand_key: str = "",
) -> tuple[Text, Text, bool]:
    """Return the label, bounded body and clipping flag without changing the copy target."""
    # Don't parse unbounded data or treat a clipped prefix as a complete document.
    head, omitted = cap_detail_payload(value)
    pretty = None if omitted else format_json_result(value, no_color=no_color)
    if pretty is not None:
        # Indentation can turn a single short input line into a long preview.
        value = pretty.plain
        head, omitted = cap_detail_payload(value)
    if omitted and expand_key:
        copy_hint = f"{expand_key} expand · {copy_hint}"
    label, body = _render_sandbox_result(
        value,
        head,
        copy_hint=copy_hint,
        glyphs=glyphs,
        muted=resolve_style("muted", no_color=no_color),
    )
    if pretty is not None:
        if omitted:
            body.spans.extend(pretty[: len(head)].spans)
        else:
            body = pretty
    return label, body, bool(omitted)


def _render_sandbox_result(
    text: str,
    head: str,
    *,
    tail: str = "",
    copy_hint: str,
    glyphs: GlyphSet,
    muted: Style,
) -> tuple[Text, Text]:
    """Show the copy action above a clipped result and again at the cut."""
    label = Text(" result", style=muted)
    start, end = len(head), len(text) - len(tail)
    if start == end:
        return label, Text(text, no_wrap=False)

    # Line caps join complete lines, dropping the separator and any final newline.
    if tail and text.endswith("\n") and text.endswith(tail, 0, -1):
        end -= 1
    at_break = text.startswith("\n", start)
    if at_break:
        start += 1
    whole_lines = (at_break or head.endswith("\n")) and (not tail or text[end - 1] == "\n")
    if whole_lines and start < end:
        unit = "line"
        total = text.count("\n") + int(not text.endswith("\n"))
        omitted = text.count("\n", start, end) + int(text[end - 1] != "\n")
    else:
        unit = "char"
        total = len(text)
        omitted = total - len(head) - len(tail)

    label.append(f" · {total:,} {unit}s · {copy_hint}")
    body = Text(head, no_wrap=False)
    body.append(
        f"\n {glyphs.elision} {omitted:,} {unit}{'s' if omitted != 1 else ''} omitted · {copy_hint}",
        style=muted,
    )
    if tail:
        body.append("\n" + tail)
    return label, body
