"""Draft-token lexing, path-mention helpers, and attachment pill formatting."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import unquote, urlparse

from rich.text import Text

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence


type DraftTokenKind = Literal[
    "file",
    "missing_file",
    "file_tile",
    "missing_file_tile",
    "url",
    "tool",
    "mcp",
    "path_ref",
    "agent",
    "command",
]


@dataclass(frozen=True, slots=True)
class DraftToken:
    """Highlighted token span inside a composer draft line."""

    start: int
    end: int
    kind: DraftTokenKind
    value: str


_DRAFT_TOKEN_RE = re.compile(
    r"(?:(?<=^)|(?<=\s))(?:"
    r"(?P<caret>\^(?P<caret_kind>[a-zA-Z0-9_.-]+):(?P<caret_val>\S+))"
    r"|(?P<hash>#(?P<hash_val>[^\s#]\S*))"
    r"|(?P<agent>@(?P<agent_val>[a-zA-Z0-9_.-]+))"
    r")"
)
_FILE_MENTION_TOKEN_RE = re.compile(r"(?<!\S)\^[fF][iI][lL][eE]:(?P<val>\S+)")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")
_CLIPBOARD_PNG_PREFIX = "fast-agent-clipboard-"
_DEFAULT_MAX_COMPACT_LABEL_LEN = 32


def _is_absolute_file_ref(raw_val: str) -> bool:
    decoded = unquote(raw_val).strip()
    if not decoded:
        return False
    if decoded.startswith(("/", "~/", "~\\", "\\\\", "file://")):
        return True
    return bool(_WINDOWS_DRIVE_RE.match(decoded))


def _sanitize_compact_name(name: str) -> str:
    from fast_agent.ui.live.styles import sanitize_display_text

    cleaned = sanitize_display_text(name, preserve_newlines=False)
    cleaned = "".join(
        ch for ch in cleaned if not (ord(ch) < 0x20 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F)
    )
    cleaned = re.sub(r"\s+", "_", cleaned.strip())
    for bad in ("[", "]", "`", "~"):
        cleaned = cleaned.replace(bad, "_")
    return cleaned or "file"


def _split_name_and_suffix(name: str) -> tuple[str, str]:
    suffix = Path(name).suffix
    if suffix and 1 <= len(suffix) <= 10 and len(name) > len(suffix):
        return name[: -len(suffix)], suffix
    return name, ""


def _truncate_compact_name(stem: str, suffix: str, *, max_len: int) -> str:
    full = f"{stem}{suffix}"
    if len(full) <= max_len:
        return full
    avail = max(3, max_len - len(suffix))
    if len(stem) <= avail:
        return f"{stem}{suffix}"
    head = max(1, (avail - 1) // 2 + (avail - 1) % 2)
    tail = max(1, avail - 1 - head)
    return f"{stem[:head]}…{stem[-tail:]}{suffix}"


def _base_compact_stem_and_suffix(raw_ref: str) -> tuple[str, str]:
    if raw_ref.lower().startswith("file://"):
        from fast_agent.io.path_uri import file_uri_to_path

        try:
            decoded = str(file_uri_to_path(urlparse(raw_ref)))
        except ValueError:
            decoded = unquote(raw_ref)
    else:
        decoded = unquote(raw_ref)
    name = Path(decoded.replace("\\", "/")).name or decoded
    if name.startswith(_CLIPBOARD_PNG_PREFIX) and name.lower().endswith(".png"):
        return ("clipboard", ".png")
    return _split_name_and_suffix(_sanitize_compact_name(name))


def _apply_span_replacements(
    text: str,
    replacements: Sequence[tuple[int, int, str]],
    *,
    cursor: int | None = None,
) -> tuple[str, int | None]:
    if not replacements:
        return text, cursor
    out_parts: list[str] = []
    prev = 0
    out_len = 0
    mapped_cursor: int | None = None
    clamped_cursor = max(0, min(cursor, len(text))) if cursor is not None else None
    for start, end, repl in replacements:
        chunk = text[prev:start]
        out_parts.append(chunk)
        if clamped_cursor is not None and mapped_cursor is None:
            if clamped_cursor <= start:
                mapped_cursor = out_len + (clamped_cursor - prev)
            elif clamped_cursor < end:
                mapped_cursor = out_len + len(chunk) + len(repl)
        out_len += len(chunk) + len(repl)
        out_parts.append(repl)
        prev = end
    out_parts.append(text[prev:])
    if clamped_cursor is not None and mapped_cursor is None:
        mapped_cursor = out_len + (clamped_cursor - prev)
    return "".join(out_parts), mapped_cursor


# Ordered (display offset, label, canonical token) occurrences.
type DraftAliasSnapshot = tuple[tuple[int, str, str], ...]


class DraftFileAliases:
    """Track file tiles in one draft. Save the bindings with the text for undo.

    Use load() for a new canonical draft and replace() for edits to the display.
    Bracketed text alone never creates a binding in these operations.
    """

    def __init__(self, *, max_label_len: int = _DEFAULT_MAX_COMPACT_LABEL_LEN) -> None:
        self._max_label_len = max(8, max_label_len)
        self._snapshot: DraftAliasSnapshot = ()
        self._version = 0

    def __bool__(self) -> bool:
        return bool(self._snapshot)

    @property
    def version(self) -> int:
        return self._version

    def clone(self) -> DraftAliasSnapshot:
        return self._snapshot

    def restore(self, snapshot: DraftAliasSnapshot) -> None:
        if snapshot != self._snapshot:
            self._snapshot = snapshot
            self._version += 1

    def clear(self) -> None:
        self.restore(())

    def load(self, text: str, *, cursor: int | None = None) -> tuple[str, int | None]:
        """Replace the entire draft from canonical text, mapping its cursor to the display."""
        display, mapped, tiles = self._compact_range(text, 0, len(text), {}, cursor=cursor)
        self.restore(tiles)
        return display, mapped

    def replace(
        self,
        text: str,
        start: int,
        end: int,
        replacement: str,
        *,
        compact: bool | Literal["paste"] = False,
    ) -> tuple[str, int]:
        """Edit [start, end) in display coordinates, retaining only untouched tiles.

        With compact="paste", separate pasted tiles from adjacent tiles and suffix text.
        """
        if start == end and not replacement:
            return text, start
        # A bound tile, unlike literal prose such as "see:", ends a token.
        if compact == "paste" and self:
            first = _FILE_MENTION_TOKEN_RE.match(replacement)
            if (
                first
                and _is_absolute_file_ref(first.group("val"))
                and any(right == start for _, right, _, _ in self.iter_matches(text))
            ):
                replacement = " " + replacement
        display = text[:start] + replacement + text[end:]
        before = []
        after = []
        for tile in self._snapshot:
            pos, alias, _ = tile
            if pos + len(alias) <= start:
                before.append(tile)
            elif pos >= end:
                after.append(tile)

        inserted: DraftAliasSnapshot = ()
        if compact:
            labels = {token: alias for _, alias, token in before + after}
            display, _, inserted = self._compact_range(
                display, start, start + len(replacement), labels, paste=compact == "paste"
            )
        delta = len(display) - len(text)
        shifted = ((pos + delta, alias, token) for pos, alias, token in after)
        self.restore((*before, *inserted, *shifted))
        return display, end + delta

    def _label(self, token: str, labels: dict[str, str], text: str) -> str:
        if token in labels:
            return labels[token]
        stem, suffix = _base_compact_stem_and_suffix(token.removeprefix("^file:"))
        index = 1
        while True:
            ending = suffix if index == 1 else f"-{index}{suffix}"
            label = _truncate_compact_name(stem, ending, max_len=self._max_label_len)
            alias = f"[{label}]"
            if alias not in labels.values() and alias not in text:
                labels[token] = alias
                return alias
            index += 1

    def iter_matches(
        self,
        text: str,
        *,
        skip_code_spans: bool = True,
        code_spans: Sequence[tuple[int, int]] | None = None,
        line_offset: int = 0,
    ) -> list[tuple[int, int, str, str]]:
        """Return ``(start, end, alias, canonical_token)`` matches in ``text``."""
        if not self or "[" not in text:
            return []
        if code_spans is None and skip_code_spans and ("`" in text or "~" in text):
            from fast_agent.ptc.mentions import markdown_code_spans

            code_spans = markdown_code_spans(text)
            span_offset = 0
        else:
            span_offset = line_offset
        if code_spans:
            from fast_agent.ptc.mentions import in_code_span

        out: list[tuple[int, int, str, str]] = []
        for pos, alias, token in self._snapshot:
            start = pos - line_offset
            if start >= len(text):
                break
            if start < 0 or not text.startswith(alias, start):
                continue
            end = start + len(alias)
            if start and not text[start - 1].isspace():
                continue
            # Allow sentence punctuation but not Markdown links like [label](url).
            if end < len(text) and not (text[end].isspace() or text[end] in ".,;:!?)"):
                continue
            if code_spans and in_code_span(span_offset + start, code_spans):
                continue
            out.append((start, end, alias, token))
        return out

    def expand_text(
        self,
        text: str,
        *,
        cursor: int | None = None,
    ) -> tuple[str, int | None]:
        return self.expand_range(text, 0, len(text), cursor=cursor)

    def expand_range(
        self, text: str, left: int, right: int, *, cursor: int | None = None
    ) -> tuple[str, int | None]:
        """Expand only whole tiles in a display range, mapping a range-relative cursor."""
        replacements: list[tuple[int, int, str]] = []
        for start, end, _alias, canonical in self.iter_matches(text):
            if start < left or end > right:
                continue
            # Ensure a whitespace separator before trailing punctuation so
            # parse_mentions() does not absorb punctuation into the path.
            if end < right and not text[end].isspace():
                canonical += " "
            replacements.append((start - left, end - left, canonical))
        return _apply_span_replacements(text[left:right], replacements, cursor=cursor)

    def expand(self, text: str) -> str:
        expanded, _ = self.expand_text(text)
        return expanded

    def _compact_range(
        self,
        text: str,
        start: int,
        end: int,
        labels: dict[str, str],
        *,
        cursor: int | None = None,
        paste: bool = False,
    ) -> tuple[str, int | None, DraftAliasSnapshot]:
        """Only compact complete mentions within the range, with full draft context."""
        if "^file:" not in text[start:end].lower():
            return text, cursor, ()
        code_spans = ()
        if "`" in text or "~" in text:
            from fast_agent.ptc.mentions import in_code_span, markdown_code_spans

            code_spans = markdown_code_spans(text)
        replacements: list[tuple[int, int, str]] = []
        tiles = []
        delta = 0
        # Only a clipboard boundary can terminate a path before adjacent text.
        # For ordinary edits the suffix may still be part of the path.
        for m in _FILE_MENTION_TOKEN_RE.finditer(text, start, end):
            touches_suffix = m.end() == end and end < len(text) and not text[end].isspace()
            if touches_suffix and not paste:
                break
            if code_spans and in_code_span(m.start(), code_spans):
                continue
            raw = m.group("val")
            if not _is_absolute_file_ref(raw):
                continue
            token = f"^file:{raw}"
            alias = self._label(token, labels, text)
            replacement = alias + " " if touches_suffix else alias
            replacements.append((m.start(), m.end(), replacement))
            tiles.append((m.start() + delta, alias, token))
            delta += len(replacement) - len(token)
        display, mapped = _apply_span_replacements(text, replacements, cursor=cursor)
        return display, mapped, tuple(tiles)

    def strip_tokens(self, text: str) -> str:
        from fast_agent.ui.prompt.attachment_tokens import strip_local_attachment_tokens

        expanded = self.expand(text)
        return strip_local_attachment_tokens(expanded)

    def atomic_edit_range(self, text: str, start: int, end: int) -> tuple[int, int] | None:
        """Widen a nonempty selection or deletion to cover every tile it touches."""
        if start >= end:
            return None
        hit = False
        for left, right, _, _ in self.iter_matches(text):
            if left < end and start < right:
                start, end = min(start, left), max(end, right)
                hit = True
        return (start, end) if hit else None


def compact_file_tokens_for_display(text: str) -> str:
    """Statelessly compact absolute ``^file:`` tokens into ``[filename.ext]`` for previews."""
    display, _ = DraftFileAliases().load(text)
    return display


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
    from fast_agent.ptc.mentions import in_code_span, markdown_code_spans

    spans = markdown_code_spans(text)
    refs = {
        match.group("val")
        for match in _FILE_MENTION_TOKEN_RE.finditer(text)
        if not in_code_span(match.start(), spans)
    }
    return frozenset(ref for ref in refs if not _local_attachment_exists(ref, cwd=cwd))


def scan_draft_tokens(
    line: str,
    *,
    is_first_line: bool = False,
    cursor_offset: int | None = None,
    missing_refs: Collection[str] | None = None,
    file_aliases: DraftFileAliases | None = None,
    code_spans: Sequence[tuple[int, int]] | None = None,
    line_offset: int = 0,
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
    if code_spans:
        from fast_agent.ptc.mentions import in_code_span

    for m in _DRAFT_TOKEN_RE.finditer(line):
        if code_spans and in_code_span(line_offset + m.start(), code_spans):
            continue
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
    if file_aliases:
        alias_matches = file_aliases.iter_matches(
            line,
            skip_code_spans=True,
            code_spans=code_spans,
            line_offset=line_offset,
        )
        if alias_matches:
            for start, end, _alias, canonical in alias_matches:
                cval = canonical[6:] if canonical.lower().startswith("^file:") else canonical
                is_missing = missing_refs is not None and cval in missing_refs
                tokens.append(
                    DraftToken(
                        start=start,
                        end=end,
                        kind="missing_file_tile" if is_missing else "file_tile",
                        value=cval,
                    )
                )
            tokens.sort(key=lambda tok: (tok.start, tok.end))
    return tokens


def draft_token_style_slot(kind: DraftTokenKind) -> str:
    if kind == "file_tile":
        return "attachment.tile"
    if kind == "missing_file_tile":
        return "attachment.tile_missing"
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
    file_aliases: DraftFileAliases | None = None,
) -> Text | None:
    """Return a compact attachment/tool summary pill for the composer rule, or None."""
    if not text or ("^" not in text and not file_aliases):
        return None
    from fast_agent.ui.live.styles import resolve_style

    files = 0
    missing = 0
    urls = 0
    tools = 0
    mcps = 0
    full_code_spans: Sequence[tuple[int, int]] | None = None
    if "`" in text or "~" in text:
        from fast_agent.ptc.mentions import markdown_code_spans

        full_code_spans = markdown_code_spans(text)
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
            file_aliases=file_aliases,
            code_spans=full_code_spans,
            line_offset=char_offset,
        ):
            if tok.kind in ("file", "file_tile"):
                files += 1
            elif tok.kind in ("missing_file", "missing_file_tile"):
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
