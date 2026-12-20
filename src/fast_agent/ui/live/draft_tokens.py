"""Draft-token lexing, path-mention helpers, and attachment pill formatting."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from rich.text import Text

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class DraftToken:
    """Highlighted token span inside a composer draft line."""

    start: int
    end: int
    kind: Literal["file", "missing_file", "url", "tool", "mcp", "path_ref", "agent", "command"]
    value: str


_DRAFT_TOKEN_RE = re.compile(
    r"(?:(?<=^)|(?<=\s))(?:"
    r"(?P<caret>\^(?P<caret_kind>[a-zA-Z0-9_.-]+):(?P<caret_val>\S+))"
    r"|(?P<hash>#(?P<hash_val>[^\s#]\S*))"
    r"|(?P<agent>@(?P<agent_val>[a-zA-Z0-9_.-]+))"
    r")"
)


def _local_attachment_exists(raw_val: str, *, cwd: Path | None) -> bool:
    from fast_agent.ui.prompt.attachment_tokens import normalize_local_attachment_reference

    if not raw_val:
        return False
    try:
        resolved = normalize_local_attachment_reference(raw_val, cwd=cwd)
        return resolved.exists()
    except (OSError, RuntimeError, ValueError):
        return False


def resolve_missing_draft_file_refs(
    text: str,
    *,
    cwd: Path | None = None,
) -> frozenset[str]:
    """Check ``^file:`` references in ``text`` off the render path and return missing raw values."""
    if not text or "^file:" not in text.lower():
        return frozenset()
    checked: dict[str, bool] = {}
    missing: set[str] = set()
    for ln in text.split("\n"):
        for m in _DRAFT_TOKEN_RE.finditer(ln):
            if m.group("caret") is None:
                continue
            if (m.group("caret_kind") or "").lower() != "file":
                continue
            cval = m.group("caret_val") or ""
            if not cval:
                continue
            exists = checked.get(cval)
            if exists is None:
                exists = _local_attachment_exists(cval, cwd=cwd)
                checked[cval] = exists
            if not exists:
                missing.add(cval)
    return frozenset(missing)


def scan_draft_tokens(
    line: str,
    *,
    is_first_line: bool = False,
    cursor_offset: int | None = None,
    missing_refs: Collection[str] | None = None,
) -> list[DraftToken]:
    """Pure lexical scan of a draft line for mention/attachment/command highlight spans."""
    tokens: list[DraftToken] = []
    if is_first_line and line.startswith("/"):
        m_cmd = re.match(r"^/[a-zA-Z0-9_.:-]+", line)
        if m_cmd is not None:
            tokens.append(
                DraftToken(
                    start=m_cmd.start(),
                    end=m_cmd.end(),
                    kind="command",
                    value=m_cmd.group(0),
                )
            )
    for m in _DRAFT_TOKEN_RE.finditer(line):
        if m.group("caret") is not None:
            ckind = (m.group("caret_kind") or "").lower()
            cval = m.group("caret_val") or ""
            if ckind == "file":
                under_cursor = cursor_offset is not None and m.start() <= cursor_offset <= m.end()
                is_missing = not under_cursor and missing_refs is not None and cval in missing_refs
                tokens.append(
                    DraftToken(
                        start=m.start(),
                        end=m.end(),
                        kind="missing_file" if is_missing else "file",
                        value=cval,
                    )
                )
            elif ckind == "url":
                tokens.append(DraftToken(start=m.start(), end=m.end(), kind="url", value=cval))
            elif ckind == "tool":
                tokens.append(DraftToken(start=m.start(), end=m.end(), kind="tool", value=cval))
            else:
                tokens.append(DraftToken(start=m.start(), end=m.end(), kind="mcp", value=cval))
        elif m.group("hash") is not None:
            hval = m.group("hash_val") or ""
            tokens.append(DraftToken(start=m.start(), end=m.end(), kind="path_ref", value=hval))
        elif m.group("agent") is not None:
            aval = m.group("agent_val") or ""
            tokens.append(DraftToken(start=m.start(), end=m.end(), kind="agent", value=aval))
    return tokens


def draft_token_style_slot(
    kind: Literal["file", "missing_file", "url", "tool", "mcp", "path_ref", "agent", "command"],
) -> str:
    if kind == "missing_file":
        return "state.fail_dim"
    if kind == "tool":
        return "role.tool"
    if kind == "agent":
        return "role.assistant_strong"
    if kind == "command":
        return "role.user_strong"
    if kind == "path_ref":
        return "link"
    return "role.peer"


def format_draft_pill(
    text: str,
    *,
    no_color: bool = False,
    ascii_mode: bool = False,
    cursor_offset: int | None = None,
    missing_refs: Collection[str] | None = None,
) -> Text | None:
    """Return a compact attachment/tool summary pill for the composer rule, or None."""
    if not text or "^" not in text:
        return None
    from fast_agent.ui.live.styles import resolve_style

    files = 0
    missing = 0
    urls = 0
    tools = 0
    mcps = 0
    char_offset = 0
    for idx, ln in enumerate(text.split("\n")):
        line_end = char_offset + len(ln)
        line_cursor = (
            cursor_offset - char_offset
            if cursor_offset is not None and char_offset <= cursor_offset <= line_end
            else None
        )
        for tok in scan_draft_tokens(
            ln,
            is_first_line=(idx == 0),
            cursor_offset=line_cursor,
            missing_refs=missing_refs,
        ):
            if tok.kind == "file":
                files += 1
            elif tok.kind == "missing_file":
                missing += 1
            elif tok.kind == "url":
                urls += 1
            elif tok.kind == "tool":
                tools += 1
            elif tok.kind == "mcp":
                # An inline reference in progress isn't an attached MCP resource.
                if line_cursor == tok.end:
                    from fast_agent.ui.prompt.herdr_completion import herdr_reference
                    from fast_agent.ui.prompt.model_completion import model_reference

                    before = ln[:line_cursor]
                    if model_reference(before, requested=False) or herdr_reference(before):
                        continue
                mcps += 1
        char_offset = line_end + 1

    if not (files or missing or urls or tools or mcps):
        return None

    sep = " . " if ascii_mode else " · "
    out = Text()
    parts: list[tuple[str, str]] = []
    if missing:
        warn_glyph = "!" if ascii_mode else "◆"
        missing_label = (
            f"{warn_glyph} {missing} missing file"
            if missing == 1
            else f"{warn_glyph} {missing} missing files"
        )
        parts.append((missing_label, "state.attention"))
    attached_parts: list[str] = []
    if files:
        attached_parts.append(f"{files} file" if files == 1 else f"{files} files")
    if urls:
        attached_parts.append(f"{urls} url" if urls == 1 else f"{urls} urls")
    if tools:
        attached_parts.append(f"{tools} tool" if tools == 1 else f"{tools} tools")
    if mcps:
        attached_parts.append(f"{mcps} mcp")
    if attached_parts:
        lead = "+" if ascii_mode else "⊕"
        parts.append((f"{lead} {sep.join(attached_parts)}", "muted"))

    for i, (label, slot) in enumerate(parts):
        if i > 0:
            out.append(sep, style=resolve_style("muted", no_color=no_color))
        out.append(label, style=resolve_style(slot, no_color=no_color))
    return out


def extract_mentioned_paths(text: str) -> list[str]:
    """Extract referenced ``#path`` and ``^file:path`` values from submitted text."""
    if not text or ("#" not in text and "^file:" not in text.lower()):
        return []
    from urllib.parse import unquote

    out: list[str] = []
    for idx, ln in enumerate(text.split("\n")):
        for tok in scan_draft_tokens(ln, is_first_line=(idx == 0)):
            if tok.kind in ("file", "missing_file"):
                decoded = unquote(tok.value)
                if decoded:
                    out.append(decoded)
            elif tok.kind == "path_ref" and ("/" in tok.value or "." in tok.value):
                out.append(tok.value)
    return out


def is_leading_file_mention(
    raw_text: str,
    *,
    known_agents: Collection[str],
    cwd: Path | None = None,
) -> bool:
    """Return True when ``raw_text`` starts with a single ``#file`` mention rather than ``#agent``."""
    stripped = raw_text.lstrip()
    if not stripped.startswith("#") or stripped.startswith("##"):
        return False
    rest = stripped[1:]
    if not rest or rest[0].isspace():
        return False
    tok = rest.split(None, 1)[0]
    if tok in known_agents:
        return False
    if "/" in tok or "." in tok:
        return True
    if cwd is not None:
        try:
            if (cwd / tok).exists():
                return True
        except OSError:
            return False
    return False
