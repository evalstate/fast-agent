"""ANSI-16 markdown fence splitting, inline prose/link/image parsing, and GFM table rendering for `--live`."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import unquote, urlparse

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text

from fast_agent.ui.live.styles import (
    ASCII_GLYPHS,
    _trim_auto_url,
    make_link_style,
    resolve_glyph_set,
    resolve_style,
    truncate_text_cells,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
_FENCE_TITLE_RE = re.compile(r"""title\s*=\s*(?:\{([^}]+)\}|"([^"]+)"|'([^']+)'|(\S+))""")
_REF_DEF_RE = re.compile(
    r'^[ ]{0,3}\[([^\]\^]+)\]:\s*<?((?:https?|file|mailto):[^\s>]+)>?(?:\s+(?:"[^"]*"|\'[^\']*\'|\([^)]*\)))?\s*$'
)
PROSE_MAX_COLS = 100
_AUTOLINK_RE = re.compile(r"^<((?:https?|file|mailto):[^\s<>]+)>")
_KBD_RE = re.compile(r"^<kbd>([^\n<]+?)</kbd>", re.IGNORECASE)
_BARE_URL_RE = re.compile(r"""^(?:https?|file)://[^\s<>"'`]+""")
_ORDERED_LIST_RE = re.compile(r"^(\s*)(\d{1,4}[.)])\s+(.*)$")
_UNORDERED_LIST_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_TASK_BOX_RE = re.compile(r"^\[([ xX])\]\s+(.*)$")
_BLOCKQUOTE_RE = re.compile(r"^\s*((?:>\s*)+)(.*)$")
_CALLOUT_RE = re.compile(
    r"^\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\](?:\s+(.*))?$",
    re.IGNORECASE,
)
_CALLOUT_SPEC: dict[str, tuple[str, str, str, str]] = {
    "NOTE": ("cyan", "ℹ", "i", "Note"),
    "TIP": ("green", "✓", "+", "Tip"),
    "IMPORTANT": ("magenta", "◆", "*", "Important"),
    "WARNING": ("yellow", "!", "!", "Warning"),
    "CAUTION": ("red", "✕", "x", "Caution"),
}
_ESCAPABLE_MD_CHARS = frozenset("\\`*_{}[]()#+-.!|~<>")


@dataclass(frozen=True, slots=True)
class MarkdownSegment:
    """Prose or fenced-code segment produced by ``split_markdown_fences``."""

    kind: Literal["prose", "fence"]
    text: str
    language: str = ""
    title: str = ""
    complete: bool = True


def split_markdown_fences(src: str, *, streaming: bool = False) -> list[MarkdownSegment]:
    """Split markdown text into prose and fenced code blocks (```` ``` ```` and ``~~~``)."""
    if not src:
        return []
    if "```" not in src and "~~~" not in src:
        return [MarkdownSegment(kind="prose", text=src)]

    lines = src.splitlines(keepends=True)
    segments: list[MarkdownSegment] = []
    prose_buf: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        raw_line = lines[i]
        stripped_nl = raw_line.rstrip("\r\n")
        m = _FENCE_OPEN_RE.match(stripped_nl)
        if m is None:
            prose_buf.append(raw_line)
            i += 1
            continue

        delim = m.group(1)
        fence_ch = delim[0]
        fence_len = len(delim)
        info = m.group(2).strip()
        # Backtick info strings cannot contain backticks per CommonMark
        if fence_ch == "`" and "`" in info:
            prose_buf.append(raw_line)
            i += 1
            continue

        lang = ""
        title = ""
        if info:
            lang = info.split()[0].strip()
            tm = _FENCE_TITLE_RE.search(info)
            if tm is not None:
                title = (tm.group(1) or tm.group(2) or tm.group(3) or tm.group(4) or "").strip()

        # Scan for matching closing fence
        j = i + 1
        closed = False
        while j < n:
            cand = lines[j].rstrip("\r\n")
            cm = re.match(rf"^[ ]{{0,3}}({re.escape(fence_ch)}{{{fence_len},}})\s*$", cand)
            if cm is not None:
                closed = True
                break
            j += 1

        if not closed and not streaming:
            # Treat unclosed fence in finalized text as prose if no closing fence exists?
            # Actually models occasionally truncate at max_tokens inside a fence: rendering as
            # a code block is much cleaner than dumping raw backticks, provided info looks valid.
            pass

        if closed or streaming or lang:
            if prose_buf:
                before = "".join(prose_buf).strip("\n")
                if before.strip():
                    segments.append(MarkdownSegment(kind="prose", text=before))
                prose_buf.clear()

            code_body = "".join(lines[i + 1 : j]).rstrip("\r\n")
            segments.append(
                MarkdownSegment(
                    kind="fence",
                    text=code_body,
                    language=lang,
                    title=title,
                    complete=closed,
                )
            )
            i = (j + 1) if closed else n
            continue

        prose_buf.append(raw_line)
        i += 1

    if prose_buf:
        tail = "".join(prose_buf).strip("\n")
        if tail.strip() or not segments:
            segments.append(MarkdownSegment(kind="prose", text=tail))

    return segments


_TABLE_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")
_HR_LINE_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")


def _combine_styles(base: Style | None, overlay: Style) -> Style:
    return (base + overlay) if base is not None else overlay


def _normalize_link_target(raw_target: str) -> str:
    """Normalize a Markdown link/image destination into a clickable URI when possible."""
    target = raw_target.strip()
    if target.startswith("sandbox:"):
        target = target[len("sandbox:") :]
    if not target:
        return ""
    parsed = urlparse(target)
    if parsed.scheme in ("http", "https", "file", "mailto"):
        return target
    if not parsed.scheme and (target.startswith(("/", "~/")) or target.startswith("./")):
        try:
            resolved = Path(target).expanduser().resolve()
            return resolved.as_uri()
        except Exception:
            return target
    return target


def _parse_bracket_span(line: str, start: int) -> tuple[str, int] | None:
    """Parse ``[content]`` starting at ``start`` (handling escapes, code spans, nested brackets)."""
    if start >= len(line) or line[start] != "[":
        return None
    i = start + 1
    n = len(line)
    depth = 1
    while i < n:
        ch = line[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "`":
            ticks = 1
            while i + ticks < n and line[i + ticks] == "`":
                ticks += 1
            close_tick = line.find("`" * ticks, i + ticks)
            if close_tick != -1:
                i = close_tick + ticks
                continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return line[start + 1 : i], i + 1
        i += 1
    return None


def _parse_paren_destination(line: str, start: int) -> tuple[str, int] | None:
    """Parse ``(url "optional title")`` starting at ``start`` with balanced parentheses."""
    if start >= len(line) or line[start] != "(":
        return None
    i = start + 1
    n = len(line)
    while i < n and line[i] in " \t":
        i += 1
    if i >= n:
        return None

    # Angle-bracketed destination: (<https://...>)
    if line[i] == "<":
        gt = line.find(">", i + 1)
        if gt == -1:
            return None
        dest = line[i + 1 : gt].strip()
        j = gt + 1
        while j < n and line[j] != ")":
            if line[j] == "\\" and j + 1 < n:
                j += 2
            else:
                j += 1
        if j >= n or line[j] != ")":
            return None
        return dest, j + 1

    # Standard destination with balanced parentheses and optional trailing title
    dest_chars: list[str] = []
    depth = 0
    while i < n:
        ch = line[i]
        if ch == "\\" and i + 1 < n:
            dest_chars.append(line[i + 1])
            i += 2
            continue
        if ch == "(":
            depth += 1
            dest_chars.append(ch)
            i += 1
            continue
        if ch == ")":
            if depth > 0:
                depth -= 1
                dest_chars.append(ch)
                i += 1
                continue
            return "".join(dest_chars).strip(), i + 1
        if ch in " \t" and depth == 0:
            # Optional title until matching closing ')'
            j = i + 1
            while j < n and line[j] in " \t":
                j += 1
            if j < n and line[j] == ")":
                return "".join(dest_chars).strip(), j + 1
            if j < n and line[j] in ('"', "'"):
                quote = line[j]
                k = j + 1
                while k < n:
                    if line[k] == "\\" and k + 1 < n:
                        k += 2
                        continue
                    if line[k] == quote:
                        k += 1
                        while k < n and line[k] in " \t":
                            k += 1
                        if k < n and line[k] == ")":
                            return "".join(dest_chars).strip(), k + 1
                        break
                    k += 1
            return None
        dest_chars.append(ch)
        i += 1
    return None


def _find_closing_delim(line: str, delim: str, start: int, *, word_bounded: bool = False) -> int:
    """Find matching emphasis delimiter ``delim`` starting at ``start``."""
    dlen = len(delim)
    dch = delim[0]
    i = start
    n = len(line)
    while i <= n - dlen:
        ch = line[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "`":
            ticks = 1
            while i + ticks < n and line[i + ticks] == "`":
                ticks += 1
            close_tick = line.find("`" * ticks, i + ticks)
            if close_tick != -1:
                i = close_tick + ticks
                continue
        if (
            line.startswith(delim, i)
            and not line[i - 1].isspace()
            and (i + dlen >= n or line[i + dlen] != dch)
        ):
            if not word_bounded or (
                i + dlen >= n or not (line[i + dlen].isalnum() or line[i + dlen] == "_")
            ):
                return i
        i += 1
    return -1


def _append_inline_md(
    out: Text,
    line: str,
    *,
    no_color: bool,
    base_style: Style | None = None,
    link_refs: dict[str, str] | None = None,
    allow_links: bool = True,
    streaming_tail: bool = False,
) -> None:
    if not line:
        return
    strong_s = resolve_style("strong", no_color=no_color)
    emph_s = resolve_style("emph", no_color=no_color)
    struck_s = resolve_style("struck", no_color=no_color)
    code_s = resolve_style("role.peer", no_color=no_color)
    muted_s = resolve_style("muted", no_color=no_color)
    glyphs = resolve_glyph_set()
    ascii_mode = glyphs is ASCII_GLYPHS

    n = len(line)
    i = 0
    plain_start = 0

    def _flush_plain(upto: int) -> None:
        nonlocal plain_start
        if upto > plain_start:
            out.append(line[plain_start:upto], style=base_style)
        plain_start = upto

    while i < n:
        ch = line[i]

        # 1. Backslash escapes (\*, \[, \], \`, etc.)
        if ch == "\\" and i + 1 < n and line[i + 1] in _ESCAPABLE_MD_CHARS:
            _flush_plain(i)
            out.append(line[i + 1], style=base_style)
            i += 2
            plain_start = i
            continue

        # 2. Inline code spans (`code` or ``code``)
        if ch == "`":
            ticks = 1
            while i + ticks < n and line[i + ticks] == "`":
                ticks += 1
            delim = "`" * ticks
            search_from = i + ticks
            close_idx = -1
            while search_from < n:
                cand = line.find(delim, search_from)
                if cand == -1:
                    break
                after_cand = cand + ticks
                if after_cand < n and line[after_cand] == "`":
                    while after_cand < n and line[after_cand] == "`":
                        after_cand += 1
                    search_from = after_cand
                    continue
                close_idx = cand
                break
            if close_idx != -1:
                _flush_plain(i)
                code_inner = line[i + ticks : close_idx]
                if (
                    len(code_inner) >= 2
                    and code_inner.startswith(" ")
                    and code_inner.endswith(" ")
                    and code_inner.strip()
                ):
                    code_inner = code_inner[1:-1]
                out.append(code_inner, style=_combine_styles(base_style, code_s))
                i = close_idx + ticks
                plain_start = i
                continue
            i += ticks
            continue

        # 3. Inline Markdown image: ![alt](url)
        if allow_links and ch == "!" and i + 1 < n and line[i + 1] == "[":
            alt_parsed = _parse_bracket_span(line, i + 1)
            if alt_parsed is not None:
                alt_text, after_alt = alt_parsed
                dest_parsed = _parse_paren_destination(line, after_alt)
                if dest_parsed is not None:
                    raw_dest, after_dest = dest_parsed
                    uri = _normalize_link_target(raw_dest)
                    _flush_plain(i)
                    icon = "[img]" if ascii_mode else glyphs.ui_resource
                    out.append(f"{icon} ", style=code_s)
                    label_str = alt_text.strip()
                    if not label_str:
                        path_part = unquote(urlparse(uri or raw_dest).path)
                        label_str = (
                            Path(path_part).name if path_part else (uri or raw_dest or "image")
                        )
                    if uri:
                        out.append(
                            label_str,
                            style=make_link_style(uri, base_style=base_style, no_color=no_color),
                        )
                        out.append(f" {glyphs.ext_link}", style=muted_s)
                    else:
                        out.append(label_str, style=base_style)
                    i = after_dest
                    plain_start = i
                    continue

        # 4. Inline & reference Markdown links: [label](url), [label][ref], [label]
        if allow_links and ch == "[":
            lbl_parsed = _parse_bracket_span(line, i)
            if lbl_parsed is not None:
                lbl_text, after_lbl = lbl_parsed
                target_uri: str | None = None
                next_pos = after_lbl

                dest_parsed = _parse_paren_destination(line, after_lbl)
                if dest_parsed is not None:
                    raw_dest, next_pos = dest_parsed
                    target_uri = _normalize_link_target(raw_dest)
                elif link_refs:
                    if after_lbl < n and line[after_lbl] == "[":
                        ref_parsed = _parse_bracket_span(line, after_lbl)
                        if ref_parsed is not None:
                            ref_key = (ref_parsed[0] or lbl_text).strip().casefold()
                            if ref_key in link_refs:
                                target_uri = link_refs[ref_key]
                                next_pos = ref_parsed[1]
                    else:
                        ref_key = lbl_text.strip().casefold()
                        if ref_key in link_refs:
                            target_uri = link_refs[ref_key]
                            next_pos = after_lbl

                if target_uri:
                    _flush_plain(i)
                    link_style = make_link_style(
                        target_uri,
                        base_style=base_style,
                        no_color=no_color,
                    )
                    display_lbl = lbl_text if lbl_text.strip() else target_uri
                    _append_inline_md(
                        out,
                        display_lbl,
                        no_color=no_color,
                        base_style=link_style,
                        link_refs=link_refs,
                        allow_links=False,
                    )
                    i = next_pos
                    plain_start = i
                    continue

                if (
                    streaming_tail
                    and after_lbl < n
                    and line[after_lbl] == "("
                    and not any(c.isspace() for c in line[after_lbl + 1 :])
                ):
                    _flush_plain(i)
                    preview_style = (
                        base_style + Style(underline=True)
                        if base_style is not None
                        else resolve_style("link", no_color=no_color)
                    )
                    if lbl_text.strip():
                        _append_inline_md(
                            out,
                            lbl_text,
                            no_color=no_color,
                            base_style=preview_style,
                            link_refs=link_refs,
                            allow_links=False,
                        )
                    i = n
                    plain_start = n
                    break

        # 5. Autolinks: <https://...>
        if allow_links and ch == "<":
            am = _AUTOLINK_RE.match(line[i:])
            if am is not None:
                uri = am.group(1)
                _flush_plain(i)
                out.append(
                    uri,
                    style=make_link_style(uri, base_style=base_style, no_color=no_color),
                )
                i += am.end()
                plain_start = i
                continue

        # 5b. Inline keycaps: <kbd>Ctrl</kbd>
        if ch == "<":
            km = _KBD_RE.match(line[i:])
            if km is not None:
                key_text = km.group(1)
                if key_text.strip():
                    _flush_plain(i)
                    if no_color:
                        out.append(f"[{key_text}]", style=base_style)
                    else:
                        bracket_s = _combine_styles(base_style, muted_s)
                        key_s = _combine_styles(base_style, strong_s)
                        out.append("[", style=bracket_s)
                        out.append(key_text, style=key_s)
                        out.append("]", style=bracket_s)
                    i += km.end()
                    plain_start = i
                    continue

        # 6. Bare URLs: https://..., http://..., file://...
        if (
            allow_links
            and ch in ("h", "f")
            and line.startswith(("https://", "http://", "file://"), i)
            and (i == 0 or not (line[i - 1].isalnum() or line[i - 1] in "/:="))
        ):
            bm = _BARE_URL_RE.match(line[i:])
            if bm is not None:
                clean_url, _ = _trim_auto_url(bm.group(0))
                if clean_url:
                    _flush_plain(i)
                    out.append(
                        clean_url,
                        style=make_link_style(clean_url, base_style=base_style, no_color=no_color),
                    )
                    i += len(clean_url)
                    plain_start = i
                    continue

        # 7. Strikethrough: ~~text~~
        if ch == "~" and line.startswith("~~", i) and i + 2 < n and not line[i + 2].isspace():
            close_idx = _find_closing_delim(line, "~~", i + 2)
            if close_idx != -1:
                _flush_plain(i)
                _append_inline_md(
                    out,
                    line[i + 2 : close_idx],
                    no_color=no_color,
                    base_style=_combine_styles(base_style, struck_s),
                    link_refs=link_refs,
                    allow_links=allow_links,
                )
                i = close_idx + 2
                plain_start = i
                continue

        # 8. Asterisk emphasis: ***bold italic***, **bold**, *italic*
        if ch == "*":
            if line.startswith("***", i) and i + 3 < n and not line[i + 3].isspace():
                close_idx = _find_closing_delim(line, "***", i + 3)
                if close_idx != -1:
                    _flush_plain(i)
                    _append_inline_md(
                        out,
                        line[i + 3 : close_idx],
                        no_color=no_color,
                        base_style=_combine_styles(base_style, strong_s + emph_s),
                        link_refs=link_refs,
                        allow_links=allow_links,
                    )
                    i = close_idx + 3
                    plain_start = i
                    continue
            if line.startswith("**", i) and i + 2 < n and not line[i + 2].isspace():
                close_idx = _find_closing_delim(line, "**", i + 2)
                if close_idx != -1:
                    _flush_plain(i)
                    _append_inline_md(
                        out,
                        line[i + 2 : close_idx],
                        no_color=no_color,
                        base_style=_combine_styles(base_style, strong_s),
                        link_refs=link_refs,
                        allow_links=allow_links,
                    )
                    i = close_idx + 2
                    plain_start = i
                    continue
            if i + 1 < n and line[i + 1] != "*" and not line[i + 1].isspace():
                close_idx = _find_closing_delim(line, "*", i + 1)
                if close_idx != -1:
                    _flush_plain(i)
                    _append_inline_md(
                        out,
                        line[i + 1 : close_idx],
                        no_color=no_color,
                        base_style=_combine_styles(base_style, emph_s),
                        link_refs=link_refs,
                        allow_links=allow_links,
                    )
                    i = close_idx + 1
                    plain_start = i
                    continue

        # 9. Word-bounded underscore emphasis: __bold__, _italic_ (never mangles snake_case)
        if ch == "_" and (i == 0 or not (line[i - 1].isalnum() or line[i - 1] == "_")):
            if (
                line.startswith("__", i)
                and i + 2 < n
                and line[i + 2] != "_"
                and not line[i + 2].isspace()
            ):
                close_idx = _find_closing_delim(line, "__", i + 2, word_bounded=True)
                if close_idx != -1:
                    _flush_plain(i)
                    _append_inline_md(
                        out,
                        line[i + 2 : close_idx],
                        no_color=no_color,
                        base_style=_combine_styles(base_style, strong_s),
                        link_refs=link_refs,
                        allow_links=allow_links,
                    )
                    i = close_idx + 2
                    plain_start = i
                    continue
            if i + 1 < n and line[i + 1] != "_" and not line[i + 1].isspace():
                close_idx = _find_closing_delim(line, "_", i + 1, word_bounded=True)
                if close_idx != -1:
                    _flush_plain(i)
                    _append_inline_md(
                        out,
                        line[i + 1 : close_idx],
                        no_color=no_color,
                        base_style=_combine_styles(base_style, emph_s),
                        link_refs=link_refs,
                        allow_links=allow_links,
                    )
                    i = close_idx + 1
                    plain_start = i
                    continue

        i += 1

    _flush_plain(n)


def _parse_pipe_row(line: str) -> list[str] | None:
    s = line.strip()
    if "|" not in s:
        return None
    parts = re.split(r"(?<!\\)\|", s)
    if s.startswith("|"):
        parts = parts[1:]
    if s.endswith("|") and not s.endswith("\\|") and parts:
        parts = parts[:-1]
    if not parts:
        return None
    return [p.strip().replace("\\|", "|") for p in parts]


def _parse_table_alignments(
    sep_line: str,
    expected_cols: int,
) -> list[Literal["left", "center", "right"]] | None:
    cells = _parse_pipe_row(sep_line)
    if not cells or len(cells) != expected_cols:
        return None
    aligns: list[Literal["left", "center", "right"]] = []
    for c in cells:
        if not _TABLE_SEP_CELL_RE.match(c):
            return None
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


_WRAP_WORD_RE = re.compile(r"\s*\S+")


def _wrap_single_line_text(line: Text, width: int) -> list[Text]:
    if "\t" in line.plain:
        line = line.copy()
        line.expand_tabs(8)
    plain = line.plain
    if width <= 1 or cell_len(plain) <= width:
        return [line]

    offsets: list[int] = []
    cur_w = 0
    for m in _WRAP_WORD_RE.finditer(plain):
        full_start, full_end = m.start(), m.end()
        token = m.group(0)
        ws_len = len(token) - len(token.lstrip())
        word_start = full_start + ws_len
        ws_w = cell_len(plain[full_start:word_start])
        word_w = cell_len(plain[word_start:full_end])

        if cur_w == 0:
            lead_w = ws_w if full_start == 0 else 0
            if lead_w + word_w <= width:
                cur_w = lead_w + word_w
                continue
            seg_start = full_start if lead_w > 0 else word_start
            w = 0
            for pos in range(seg_start, full_end):
                ch_w = cell_len(plain[pos])
                if w > 0 and w + ch_w > width:
                    offsets.append(pos)
                    w = ch_w
                else:
                    w += ch_w
            cur_w = w
        elif cur_w + ws_w + word_w <= width:
            cur_w += ws_w + word_w
        else:
            offsets.append(word_start)
            if word_w <= width:
                cur_w = word_w
            else:
                w = 0
                for pos in range(word_start, full_end):
                    ch_w = cell_len(plain[pos])
                    if w > 0 and w + ch_w > width:
                        offsets.append(pos)
                        w = ch_w
                    else:
                        w += ch_w
                cur_w = w

    if not offsets:
        trimmed = line.copy()
        trimmed.rstrip()
        return [trimmed]

    parts = list(line.divide(offsets))
    for part in parts[:-1]:
        part.rstrip()
    if parts and cell_len(parts[-1].plain) > width:
        parts[-1].rstrip()
    return parts or [Text()]


def _wrap_cell_text(cell: Text, width: int) -> list[Text]:
    if "\n" not in cell.plain:
        return _wrap_single_line_text(cell, width)
    out: list[Text] = []
    for sub in cell.split(allow_blank=True):
        out.extend(_wrap_single_line_text(sub, width))
    return out or [Text()]


def _pad_aligned_cell(cell: Text, width: int, align: Literal["left", "center", "right"]) -> Text:
    cur = cell_len(cell.plain)
    if cur > width:
        return truncate_text_cells(cell, width)
    pad = width - cur
    if pad <= 0:
        return cell
    out = Text()
    if align == "right":
        out.append(" " * pad)
        out.append_text(cell)
    elif align == "center":
        left_p = pad // 2
        right_p = pad - left_p
        out.append(" " * left_p)
        out.append_text(cell)
        out.append(" " * right_p)
    else:
        out.append_text(cell)
        out.append(" " * pad)
    return out


def _allocate_table_col_widths(
    hdr_texts: Sequence[Text],
    rendered_rows: Sequence[Sequence[Text]],
    natural_widths: Sequence[int],
    avail: int,
) -> list[int]:
    """Allocate balanced GFM table column widths via weighted water-filling.

    Prevents a moderately wide sparse/title column from hogging width and crushing
    multi-sentence content columns down to a few characters.
    """
    num_cols = len(natural_widths)
    if num_cols == 0 or sum(natural_widths) <= avail:
        return list(natural_widths)

    demands: list[float] = []
    for c in range(num_cols):
        hdr_len = max(1, cell_len(hdr_texts[c].plain))
        body_lens = [cell_len(r[c].plain) for r in rendered_rows if cell_len(r[c].plain) > 0]
        mean_len = (sum(body_lens) / len(body_lens)) if body_lens else float(hdr_len)
        demands.append((float(natural_widths[c]) * max(1.0, mean_len)) ** 0.35)

    base_floor = max(6, min(14, avail // (num_cols + 1)))
    col_widths = [
        natural_widths[c] if natural_widths[c] <= 12 else min(natural_widths[c], base_floor)
        for c in range(num_cols)
    ]

    min_floor = max(3, min(6, avail // max(1, num_cols)))
    while sum(col_widths) > avail:
        max_f = max(col_widths)
        if max_f <= min_floor:
            break
        for c in range(num_cols):
            if sum(col_widths) <= avail:
                break
            if col_widths[c] == max_f:
                col_widths[c] -= 1

    remaining = max(0, avail - sum(col_widths))
    active = {c for c in range(num_cols) if col_widths[c] < natural_widths[c]}
    while remaining > 0 and active:
        w_sum = sum(demands[c] for c in active)
        if w_sum <= 0:
            break
        capped = [
            c
            for c in active
            if col_widths[c] + remaining * (demands[c] / w_sum) >= natural_widths[c]
        ]
        if capped:
            for c in capped:
                need = natural_widths[c] - col_widths[c]
                col_widths[c] = natural_widths[c]
                remaining -= need
                active.discard(c)
            remaining = max(0, remaining)
            continue

        raw_adds = {c: remaining * (demands[c] / w_sum) for c in active}
        int_adds = {c: int(raw_adds[c]) for c in active}
        leftover = remaining - sum(int_adds.values())
        ranked = sorted(
            active,
            key=lambda c: (-(raw_adds[c] - int_adds[c]), -demands[c], c),
        )
        for c in active:
            col_widths[c] += int_adds[c]
        for c in ranked[: max(0, leftover)]:
            col_widths[c] += 1
        break

    return col_widths


def _render_markdown_table(
    header_cells: list[str],
    alignments: list[Literal["left", "center", "right"]],
    body_rows: list[list[str]],
    *,
    cols: int,
    no_color: bool,
    ascii_mode: bool = False,
    link_refs: dict[str, str] | None = None,
    streaming_tail: bool = False,
) -> Text:
    num_cols = max(1, len(header_cells))
    strong_s = resolve_style("strong", no_color=no_color)
    border_s = resolve_style("structure", no_color=no_color)

    hdr_texts: list[Text] = []
    for raw_c in header_cells:
        t = Text()
        _append_inline_md(t, raw_c, no_color=no_color, base_style=strong_s, link_refs=link_refs)
        hdr_texts.append(t)

    rendered_rows: list[list[Text]] = []
    last_row_idx = len(body_rows) - 1
    for r_idx, r in enumerate(body_rows):
        padded_r = (r + [""] * num_cols)[:num_cols]
        last_cell_idx = len(r) - 1 if streaming_tail and r_idx == last_row_idx else -1
        row_texts: list[Text] = []
        for c_idx, raw_c in enumerate(padded_r):
            t = Text()
            _append_inline_md(
                t,
                raw_c,
                no_color=no_color,
                link_refs=link_refs,
                streaming_tail=(c_idx == last_cell_idx),
            )
            row_texts.append(t)
        rendered_rows.append(row_texts)

    natural_widths = [max(3, cell_len(hdr_texts[c].plain)) for c in range(num_cols)]
    for row_texts in rendered_rows:
        for c in range(num_cols):
            natural_widths[c] = max(natural_widths[c], cell_len(row_texts[c].plain))

    # Each column separator is " │ " (3 chars), flush at col 0 -> 3*(num_cols-1)
    overhead = 3 * (num_cols - 1)
    avail = max(num_cols * 3, max(24, cols) - overhead)
    col_widths = _allocate_table_col_widths(hdr_texts, rendered_rows, natural_widths, avail)

    v_sep = " | " if ascii_mode else " │ "
    h_ch = "-" if ascii_mode else "─"
    cross = "-+-" if ascii_mode else "─┼─"
    row_h_ch = "-" if ascii_mode else "┄"
    row_cross = "-+-" if ascii_mode else "┄┼┄"

    out = Text(no_wrap=False)

    def _emit_wrapped_row(wrapped_cols: list[list[Text]], *, is_header: bool = False) -> None:
        height = max(len(wc) for wc in wrapped_cols)
        for sub_idx in range(height):
            if out.plain:
                out.append("\n")
            for c in range(num_cols):
                if c > 0:
                    out.append(v_sep, style=border_s)
                sub_cell = wrapped_cols[c][sub_idx] if sub_idx < len(wrapped_cols[c]) else Text()
                align = "left" if (is_header and alignments[c] == "left") else alignments[c]
                if c == num_cols - 1 and align == "left":
                    out.append_text(
                        truncate_text_cells(sub_cell, col_widths[c])
                        if cell_len(sub_cell.plain) > col_widths[c]
                        else sub_cell
                    )
                else:
                    out.append_text(_pad_aligned_cell(sub_cell, col_widths[c], align))

    hdr_wrapped = [_wrap_cell_text(hdr_texts[c], col_widths[c]) for c in range(num_cols)]
    wrapped_body_rows = [
        [_wrap_cell_text(row_texts[c], col_widths[c]) for c in range(num_cols)]
        for row_texts in rendered_rows
    ]
    has_multiline_body = any(
        max(len(wc) for wc in wrapped_cols) > 1 for wrapped_cols in wrapped_body_rows
    )

    _emit_wrapped_row(hdr_wrapped, is_header=True)
    out.append("\n")
    for c in range(num_cols):
        if c > 0:
            out.append(cross, style=border_s)
        out.append(h_ch * col_widths[c], style=border_s)

    for r_idx, wrapped_cols in enumerate(wrapped_body_rows):
        if has_multiline_body and r_idx > 0:
            out.append("\n")
            for c in range(num_cols):
                if c > 0:
                    out.append(row_cross, style=border_s)
                out.append(row_h_ch * col_widths[c], style=border_s)
        _emit_wrapped_row(wrapped_cols, is_header=False)

    return out


def _heading_style(level: int, *, no_color: bool) -> Style:
    if no_color:
        return Style()
    if level == 1:
        return Style.parse("bold underline")
    if level == 2:
        return Style.parse("bold cyan")
    if level == 3:
        return Style.parse("bold")
    return Style.parse("bold dim")


def _ordered_list_marker_width(lines: Sequence[str], idx: int, indent: str) -> int:
    """Return max marker width across the contiguous ordered-list run at ``indent``."""
    target_indent_len = len(indent.expandtabs(2))
    m0 = _ORDERED_LIST_RE.match(lines[idx])
    max_w = len(m0.group(2)) if m0 is not None else 0

    for step in (-1, 1):
        j = idx + step
        while 0 <= j < len(lines):
            cand = lines[j]
            if not cand.strip():
                j += step
                continue
            cm = _ORDERED_LIST_RE.match(cand)
            if cm is not None and len(cm.group(1).expandtabs(2)) == target_indent_len:
                max_w = max(max_w, len(cm.group(2)))
                j += step
                continue
            expanded = cand.expandtabs(2)
            cand_lead = len(expanded) - len(expanded.lstrip(" "))
            if cand_lead > target_indent_len:
                j += step
                continue
            break
    return max_w


def _render_markdown_prose_text(
    text: str,
    *,
    cols: int = 80,
    no_color: bool = False,
    streaming: bool = False,
) -> Text:
    """Render ANSI-16 markdown prose, links, lists, and GFM pipe tables at column 0."""
    out = Text(no_wrap=False)
    prose_cols = min(cols, PROSE_MAX_COLS)
    muted_s = resolve_style("muted", no_color=no_color)
    border_s = resolve_style("structure", no_color=no_color)
    ok_s = resolve_style("state.ok_tick", no_color=no_color)
    glyphs = resolve_glyph_set()
    ascii_mode = glyphs is ASCII_GLYPHS

    raw_lines = text.splitlines()
    link_refs: dict[str, str] = {}
    lines: list[str] = []
    for rl in raw_lines:
        rm = _REF_DEF_RE.match(rl)
        if rm is not None:
            ref_key = rm.group(1).strip().casefold()
            ref_uri = _normalize_link_target(rm.group(2))
            if ref_key and ref_uri:
                link_refs[ref_key] = ref_uri
                continue
        lines.append(rl)

    # Collapse any trailing blank lines left behind by stripped reference definitions
    while lines and not lines[-1].strip() and link_refs:
        lines.pop()

    idx = 0
    first_out = True
    in_blockquote = False
    active_callout_bar_style: Style | None = None
    while idx < len(lines):
        line = lines[idx]
        # Detect GFM pipe table: header row + alignment separator row
        if idx + 1 < len(lines) and "|" in line and "|" in lines[idx + 1]:
            hdr_cells = _parse_pipe_row(line)
            if hdr_cells and len(hdr_cells) >= 2:
                aligns = _parse_table_alignments(lines[idx + 1], len(hdr_cells))
                if aligns is not None:
                    in_blockquote = False
                    active_callout_bar_style = None
                    body_rows: list[list[str]] = []
                    j = idx + 2
                    while j < len(lines):
                        cand = lines[j]
                        if not cand.strip() or "|" not in cand:
                            break
                        parsed_r = _parse_pipe_row(cand)
                        if parsed_r is None:
                            break
                        body_rows.append(parsed_r)
                        j += 1
                    if not first_out:
                        out.append("\n")
                    first_out = False
                    out.append_text(
                        _render_markdown_table(
                            hdr_cells,
                            aligns,
                            body_rows,
                            cols=cols,
                            no_color=no_color,
                            ascii_mode=ascii_mode,
                            link_refs=link_refs or None,
                            streaming_tail=(streaming and j == len(lines)),
                        )
                    )
                    idx = j
                    continue

        was_first_out = first_out
        if not first_out:
            out.append("\n")
        first_out = False

        stripped = line.lstrip()
        if _HR_LINE_RE.match(line):
            in_blockquote = False
            active_callout_bar_style = None
            ch = "-" if ascii_mode else "─"
            hr_width = max(1, min(prose_cols, max(16, prose_cols - 2)))
            out.append(ch * hr_width, style=border_s)
            idx += 1
            continue
        if stripped.startswith("#"):
            hashes = len(stripped) - len(stripped.lstrip("#"))
            if 1 <= hashes <= 6 and (len(stripped) == hashes or stripped[hashes] == " "):
                in_blockquote = False
                active_callout_bar_style = None
                if not was_first_out and idx > 0 and lines[idx - 1].strip() != "":
                    out.append("\n")
                heading_text = stripped[hashes:].strip()
                _append_inline_md(
                    out,
                    heading_text,
                    no_color=no_color,
                    base_style=_heading_style(hashes, no_color=no_color),
                    link_refs=link_refs or None,
                    streaming_tail=(streaming and idx == len(lines) - 1),
                )
                idx += 1
                continue
        bq_match = _BLOCKQUOTE_RE.match(line)
        if bq_match is not None:
            depth = bq_match.group(1).count(">")
            q_body = bq_match.group(2)
            bar = "|" if ascii_mode else "▎"
            bar_prefix = (bar * max(1, depth)) + " "
            wrap_w = max(12, prose_cols - cell_len(bar_prefix))
            callout_rest: str | None = None
            if not in_blockquote:
                in_blockquote = True
                cm = _CALLOUT_RE.match(q_body)
                if cm is not None:
                    kind_key = cm.group(1).upper()
                    color_name, u_glyph, a_glyph, label = _CALLOUT_SPEC[kind_key]
                    bar_s = Style() if no_color else Style.parse(color_name)
                    hdr_s = Style() if no_color else Style.parse(f"bold {color_name}")
                    active_callout_bar_style = bar_s
                    glyph = a_glyph if ascii_mode else u_glyph
                    out.append(bar_prefix, style=bar_s)
                    out.append(f"{glyph} {label}", style=hdr_s)
                    trailing = (cm.group(2) or "").strip()
                    if not trailing:
                        idx += 1
                        continue
                    out.append("\n")
                    callout_rest = trailing
            bar_style = (
                active_callout_bar_style if active_callout_bar_style is not None else border_s
            )
            body_src = callout_rest if callout_rest is not None else q_body
            body_text = Text()
            _append_inline_md(
                body_text,
                body_src,
                no_color=no_color,
                base_style=muted_s,
                link_refs=link_refs or None,
                streaming_tail=(streaming and idx == len(lines) - 1),
            )
            wrapped = _wrap_cell_text(body_text, wrap_w)
            for sub_i, sub_line in enumerate(wrapped):
                if sub_i > 0:
                    out.append("\n")
                out.append(bar_prefix, style=bar_style)
                out.append_text(sub_line)
            idx += 1
            continue

        in_blockquote = False
        active_callout_bar_style = None

        list_prefix: tuple[str, str, Style, str, Style | None] | None = None
        ul_match = _UNORDERED_LIST_RE.match(line)
        if ul_match is not None:
            indent, rest = ul_match.group(1), ul_match.group(2)
            tm = _TASK_BOX_RE.match(rest)
            if tm is not None:
                checked = tm.group(1).lower() == "x"
                box_str = (
                    ("[x] " if checked else "[ ] ")
                    if ascii_mode
                    else (f"{glyphs.done} " if checked else "☐ ")
                )
                list_prefix = (
                    indent,
                    box_str,
                    ok_s if checked else muted_s,
                    tm.group(2),
                    muted_s if checked else None,
                )
            else:
                depth = len(indent.expandtabs(2)) // 2
                bullets = ("*", "-", ".") if ascii_mode else ("•", "◦", "▪")
                list_prefix = (indent, f"{bullets[depth % 3]} ", muted_s, rest, None)
        else:
            ol_match = _ORDERED_LIST_RE.match(line)
            if ol_match is not None:
                indent, marker, rest = ol_match.group(1), ol_match.group(2), ol_match.group(3)
                max_marker_w = _ordered_list_marker_width(lines, idx, indent)
                list_prefix = (indent, f"{marker.rjust(max_marker_w)} ", muted_s, rest, None)

        if list_prefix is not None:
            indent, marker_str, marker_style, item_body, item_body_style = list_prefix
            body_text = Text()
            _append_inline_md(
                body_text,
                item_body,
                no_color=no_color,
                base_style=item_body_style,
                link_refs=link_refs or None,
                streaming_tail=(streaming and idx == len(lines) - 1),
            )
            prefix_width = cell_len(indent.expandtabs(2) + marker_str)
            wrap_w = max(12, prose_cols - prefix_width)
            wrapped = _wrap_cell_text(body_text, wrap_w)
            hang = " " * prefix_width
            for sub_i, sub_line in enumerate(wrapped):
                if sub_i == 0:
                    out.append(indent)
                    out.append(marker_str, style=marker_style)
                else:
                    out.append("\n")
                    out.append(hang)
                out.append_text(sub_line)
            idx += 1
            continue

        if cols > PROSE_MAX_COLS:
            para_text = Text()
            _append_inline_md(
                para_text,
                line,
                no_color=no_color,
                link_refs=link_refs or None,
                streaming_tail=(streaming and idx == len(lines) - 1),
            )
            if cell_len(para_text.plain) > prose_cols:
                wrapped = _wrap_cell_text(para_text, prose_cols)
                for sub_i, sub_line in enumerate(wrapped):
                    if sub_i > 0:
                        out.append("\n")
                    out.append_text(sub_line)
            else:
                out.append_text(para_text)
        else:
            _append_inline_md(
                out,
                line,
                no_color=no_color,
                link_refs=link_refs or None,
                streaming_tail=(streaming and idx == len(lines) - 1),
            )
        idx += 1
    return out


__all__ = [
    "PROSE_MAX_COLS",
    "MarkdownSegment",
    "_allocate_table_col_widths",
    "_append_inline_md",
    "_combine_styles",
    "_find_closing_delim",
    "_normalize_link_target",
    "_ordered_list_marker_width",
    "_pad_aligned_cell",
    "_parse_bracket_span",
    "_parse_paren_destination",
    "_parse_pipe_row",
    "_parse_table_alignments",
    "_render_markdown_prose_text",
    "_render_markdown_table",
    "_wrap_cell_text",
    "split_markdown_fences",
]
