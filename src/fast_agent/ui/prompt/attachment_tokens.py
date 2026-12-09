"""Helpers for inline attachment tokens."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote, unquote, urlparse

from fast_agent.io.path_uri import file_uri_to_path
from fast_agent.ptc.mentions import (
    TOOL_MENTION_PATTERN,
    TOOL_MENTION_SERVER,
    in_code_span,
    iter_tool_mentions,
    markdown_code_spans,
    mention_name,
    tool_mention_names,
    tool_mention_token,
)
from fast_agent.utils.text import starts_with_casefold, strip_casefold

if TYPE_CHECKING:
    from collections.abc import Sequence

FILE_MENTION_SERVER = "file"
URL_MENTION_SERVER = "url"
_ATTACHMENT_TOKEN_RE = re.compile(r"(?P<prefix>^|\s)(?P<token>\^(?:file|url):[^\s]+)")
_ATTACHMENT_BODY_RE = rf"(?:\^(?:file|url):[^\s]+|{TOOL_MENTION_PATTERN})"


def normalize_local_attachment_reference(
    reference: str,
    *,
    cwd: Path | None = None,
) -> Path:
    """Normalize a ``^file:...`` payload into an absolute local path."""
    raw_value = reference.strip()
    if not raw_value:
        raise ValueError("Attachment path is empty")

    decoded_value = unquote(raw_value)
    path_value = os.path.expandvars(decoded_value)

    if starts_with_casefold(path_value, "file://"):
        parsed = urlparse(path_value)
        if strip_casefold(parsed.scheme) != "file":
            raise ValueError(f"Unsupported attachment URI scheme: {parsed.scheme}")
        if not parsed.path:
            raise ValueError("Attachment URI path is empty")
        resolved_path = file_uri_to_path(parsed)
    else:
        resolved_path = Path(path_value).expanduser()

    if not resolved_path.is_absolute():
        resolved_path = (cwd or Path.cwd()) / resolved_path

    return resolved_path.resolve(strict=False)


def normalize_remote_attachment_reference(reference: str) -> str:
    """Normalize an HTTP(S) attachment reference into a remote URL."""
    raw_value = reference.strip()
    if not raw_value:
        raise ValueError("Attachment URL is empty")

    parsed = urlparse(raw_value)
    scheme = strip_casefold(parsed.scheme)
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported attachment URI scheme: {parsed.scheme or '<missing>'}")
    if not parsed.netloc:
        raise ValueError("Attachment URL is missing host")
    return raw_value


def is_remote_attachment_reference(reference: str) -> bool:
    """Return true when the reference is an HTTP(S) attachment URL."""
    scheme = strip_casefold(urlparse(reference.strip()).scheme)
    return scheme in ("http", "https")


def encode_local_attachment_reference(path_text: str) -> str:
    """Percent-encode a token path while keeping it compact and path-like."""
    normalized = path_text.replace("\\", "/")
    return quote(normalized, safe="/._~-:")


def build_local_attachment_token(path: str | Path) -> str:
    """Build a canonical ``^file:...`` token for a local path."""
    if not isinstance(path, Path):
        path = normalize_local_attachment_reference(path)
    normalized = path.resolve(strict=False)
    return f"^{FILE_MENTION_SERVER}:{encode_local_attachment_reference(normalized.as_posix())}"


def build_remote_attachment_token(url: str) -> str:
    """Build a canonical ``^url:...`` token for a remote URL."""
    normalized = normalize_remote_attachment_reference(url)
    return f"^{URL_MENTION_SERVER}:{quote(normalized, safe='/._~-:?&=#%')}"


def strip_local_attachment_tokens(text: str) -> str:
    """Remove inline attachment and ``^tool:`` tokens while preserving other text."""
    stripped = re.sub(
        rf"(^|\n)[ \t]*{_ATTACHMENT_BODY_RE}[ \t]*(?:\n|$)",
        lambda match: match.group(1),
        text,
        flags=re.MULTILINE,
    )
    stripped = re.sub(
        rf"(?P<lead>[ \t]){_ATTACHMENT_BODY_RE}(?P<trail>[ \t])",
        r"\g<lead>",
        stripped,
    )
    stripped = re.sub(
        rf"(?P<lead>[ \t]+){_ATTACHMENT_BODY_RE}(?=$|\n)",
        "",
        stripped,
    )
    stripped = re.sub(
        rf"(?:(?<=^)|(?<=\s)){_ATTACHMENT_BODY_RE}(?P<trail>[ \t]+)",
        "",
        stripped,
        flags=re.MULTILINE,
    )
    return re.sub(
        rf"(?:(?<=^)|(?<=\s)){_ATTACHMENT_BODY_RE}",
        "",
        stripped,
        flags=re.MULTILINE,
    )


def append_attachment_tokens(text: str, tokens: list[str]) -> str:
    """Append attachment tokens to existing draft text."""
    if not tokens:
        return text
    token_text = " ".join(tokens)
    if not text:
        return token_text
    separator = "" if text[-1].isspace() else " "
    return f"{text}{separator}{token_text}"


_TOOL_MENTION_PREFIX = f"^{TOOL_MENTION_SERVER}:"
_PARTIAL_TOOL_MENTION_RE = re.compile(rf"\^{re.escape(TOOL_MENTION_SERVER)}:([A-Za-z0-9_]*)")


def find_partial_tool_mention_at_caret(draft: str, caret: int) -> tuple[int, int, str] | None:
    """Return ``(start, end, partial)`` if ``caret`` sits on a ``^tool:<partial>`` token.

    Mention names strictly follow ``^tool:([A-Za-z0-9_]*)``. Returns ``None`` when ``caret``
    is inside a Markdown code span, outside the mention token bounds (e.g. after trailing
    punctuation), or not on a ``^tool:`` token.
    """
    clamped = max(0, min(caret, len(draft)))
    spans = markdown_code_spans(draft)
    if spans and (
        in_code_span(clamped, spans) or (clamped > 0 and in_code_span(clamped - 1, spans))
    ):
        return None

    start = clamped
    while start > 0 and not draft[start - 1].isspace():
        start -= 1

    if spans and in_code_span(start, spans):
        return None

    match = _PARTIAL_TOOL_MENTION_RE.match(draft, start)
    if match is None:
        return None

    end = match.end()
    if not (start <= clamped <= end):
        return None

    return (start, end, match.group(1))


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def restage_tool_mentions(
    draft: str,
    caret: int,
    *,
    added: Sequence[str],
    removed: Sequence[str],
    replace_partial: tuple[int, int] | None = None,
) -> tuple[str, int]:
    """Update ``^tool:`` mentions in ``draft`` in-place and return ``(new_draft, new_caret)``.

    Removes ``^tool:<name>`` tokens for ``removed`` outside Markdown code spans, collapses doubled
    horizontal spaces without eating newlines, removes ``replace_partial`` when provided, appends
    ``^tool:<name>`` for ``added`` (not already present) via ``append_attachment_tokens``, and
    shifts ``caret`` accurately for every edit before it.
    """
    cur_caret = max(0, min(caret, len(draft)))
    removed_set = set(removed)

    delete_spans: list[tuple[int, int]] = []
    if removed_set:
        for match in iter_tool_mentions(draft):
            if mention_name(match) in removed_set:
                delete_spans.append((match.start(), match.end()))

    if replace_partial is not None and any(name for name in added):
        p_start, p_end = replace_partial
        p_start = max(0, min(p_start, len(draft)))
        p_end = max(p_start, min(p_end, len(draft)))
        if p_start < p_end:
            delete_spans.append((p_start, p_end))

    text = draft
    for raw_s, raw_e in reversed(_merge_spans(delete_spans)):
        s, e = raw_s, raw_e
        left_is_hspace = s > 0 and text[s - 1] in (" ", "\t")
        right_is_hspace = e < len(text) and text[e] in (" ", "\t")
        left_boundary = s == 0 or text[s - 1] == "\n"
        right_boundary = e == len(text) or text[e] == "\n"

        if left_is_hspace and right_is_hspace:
            e += 1
        elif left_boundary and right_is_hspace:
            while e < len(text) and text[e] in (" ", "\t"):
                e += 1
        elif right_boundary and left_is_hspace:
            while s > 0 and text[s - 1] in (" ", "\t"):
                s -= 1

        text = text[:s] + text[e:]
        if cur_caret >= e:
            cur_caret -= e - s
        elif cur_caret > s:
            cur_caret = s

    existing = set(tool_mention_names(text))
    tokens_to_add = [
        tool_mention_token(name)
        for name in dict.fromkeys(added)
        if name and name not in existing
    ]
    if tokens_to_add:
        caret_at_end = cur_caret == len(text)
        text = append_attachment_tokens(text, tokens_to_add)
        if caret_at_end:
            cur_caret = len(text)

    return (text, cur_caret)
