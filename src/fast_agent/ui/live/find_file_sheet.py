"""Interactive ``Ctrl+P`` workspace file finder sheet with syntax-highlighted preview."""

from __future__ import annotations

import codecs
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from rich.text import Text

from fast_agent.ui.live.sheet_host import (
    InputEvent,
    KeyEvent,
    PasteEvent,
    SheetDetail,
    SheetFrame,
    SheetRow,
    SheetStep,
    TextEvent,
)
from fast_agent.ui.live.styles import (
    highlight_code_ansi16,
    highlight_python_ansi16,
    resolve_style,
)
from fast_agent.ui.prompt.attachment_tokens import encode_local_attachment_reference
from fast_agent.ui.prompt.path_index import (
    PathIndex,
    PathMatch,
    elide_path_segments,
    format_file_size,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

_PAGE_STEP = 8
_MAX_PREVIEW_BYTES = 32_768
_DEFAULT_PREVIEW_LINES = 36

_SUFFIX_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".pyw": "python",
    ".md": "markdown",
    ".markdown": "markdown",
    ".json": "json",
    ".jsonl": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".rs": "rust",
    ".go": "go",
    ".diff": "diff",
    ".patch": "diff",
    ".css": "css",
    ".html": "html",
    ".xml": "xml",
    ".sql": "sql",
    ".mmd": "mermaid",
    ".mermaid": "mermaid",
}


@dataclass(frozen=True, slots=True)
class FindFileResult:
    """Selection outcome returned by ``FindFileSheet``."""

    action: Literal["reference", "attach"]
    path: str
    token: str


def _detect_language(rel_path: str) -> str | None:
    suffix = Path(rel_path).suffix.lower()
    return _SUFFIX_LANGUAGE_MAP.get(suffix)


def _match_row_meta(
    match: PathMatch,
    *,
    size_bytes: int | None,
    compact: bool = False,
) -> tuple[str, str, str]:
    entry = match.entry
    if match.touched_by_agent:
        glyph = "●"
        slot = "role.tool"
    elif entry.git_status == "M":
        glyph = "M"
        slot = "role.system"
    elif entry.git_status == "A":
        glyph = "A"
        slot = "diff.add"
    elif entry.git_status == "?":
        glyph = "?"
        slot = "muted"
    else:
        glyph = ""
        slot = "muted"

    sz = format_file_size(size_bytes)
    if compact:
        return (glyph, slot, sz)

    parts: list[str] = []
    if match.touched_by_agent:
        parts.append("read by agent")
    if entry.git_status == "M":
        parts.append("modified")
    elif entry.git_status == "A":
        parts.append("added")
    elif entry.git_status == "?":
        parts.append("untracked")
    if sz:
        parts.append(sz)
    return (glyph, slot, " · ".join(parts))


def _build_file_preview(
    root: Path,
    rel_path: str,
    *,
    max_lines: int = _DEFAULT_PREVIEW_LINES,
    no_color: bool = False,
) -> tuple[tuple[Text, ...], str]:
    """Read and highlight the opening lines of ``root / rel_path`` safely (FIFO-safe)."""
    full_path = root / rel_path
    muted_s = resolve_style("muted", no_color=no_color)

    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(full_path, flags)
    except OSError as exc:
        return ((Text(f"Unable to inspect file ({exc.strerror or exc}).", style=muted_s),), "")

    try:
        st = os.fstat(fd)
        if stat.S_ISDIR(st.st_mode):
            return ((Text("Directory.", style=muted_s),), "dir")
        if not stat.S_ISREG(st.st_mode):
            return ((Text("(special file — preview skipped)", style=muted_s),), "")
        size_label = format_file_size(st.st_size)
        chunks: list[bytes] = []
        remaining = _MAX_PREVIEW_BYTES
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except OSError as exc:
        return (
            (Text(f"Unable to read file ({exc.strerror or exc}).", style=muted_s),),
            "",
        )
    finally:
        os.close(fd)

    if not raw:
        return ((Text("(empty file)", style=muted_s),), size_label or "0 B")

    # Binary check: NUL byte in sample or invalid UTF-8
    if b"\x00" in raw[:4096]:
        summary = f"Binary file ({size_label or 'unknown size'}) — press Ctrl+A to attach as ^file:"
        return ((Text(summary, style=muted_s),), size_label)

    truncated = st.st_size > len(raw)
    try:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        decoded = decoder.decode(raw, final=not truncated)
    except UnicodeDecodeError:
        summary = f"Binary or non-UTF-8 file ({size_label or 'unknown size'}) — press Ctrl+A to attach"
        return ((Text(summary, style=muted_s),), size_label)

    raw_lines = decoded.splitlines()
    clipped = raw_lines[:max_lines]
    snippet = "\n".join(clipped)
    lang = _detect_language(rel_path)

    if lang == "python":
        highlighted = highlight_python_ansi16(snippet, no_color=no_color)
    else:
        highlighted = highlight_code_ansi16(snippet, language=lang, no_color=no_color)

    hl_lines = highlighted.split("\n")
    out: list[Text] = []
    width_digits = max(2, len(str(len(clipped))))
    for idx, line_txt in enumerate(hl_lines[:max_lines], start=1):
        row = Text(f"{idx:>{width_digits}} ", style=muted_s)
        row.append_text(line_txt)
        out.append(row)

    if len(raw_lines) > max_lines or st.st_size > _MAX_PREVIEW_BYTES:
        out.append(Text(f"… ({size_label or 'more lines'})", style=muted_s))

    meta_parts = [p for p in (lang or "", size_label) if p]
    return (tuple(out), " · ".join(meta_parts))


class FindFileSheet:
    """Interactive ``Ctrl+P`` workspace fuzzy file finder implementing ``InteractiveSheet``."""

    def __init__(
        self,
        path_index: PathIndex,
        *,
        seed: str = "",
        limit: int = 200,
        preview_lines: int = _DEFAULT_PREVIEW_LINES,
        no_color: bool = False,
    ) -> None:
        self._index = path_index
        self._query = seed
        self._limit = max(1, limit)
        self._preview_lines = max(10, preview_lines)
        self._no_color = no_color
        self._cursor: int = 0
        self._show_detail: bool = True
        self._detail_scroll: int = 0
        self._matches: list[PathMatch] = []
        self._preview_cache: tuple[str, tuple[Text, ...], str] | None = None
        self._requery()

    @property
    def query(self) -> str:
        return self._query

    @property
    def show_detail(self) -> bool:
        return self._show_detail

    @property
    def detail_scroll(self) -> int:
        return self._detail_scroll

    @property
    def matches(self) -> Sequence[PathMatch]:
        return self._matches

    def _requery(self) -> None:
        self._matches = self._index.search(
            self._query,
            limit=self._limit,
            include_dirs=False,
        )
        self._cursor = 0
        self._detail_scroll = 0

    def refresh_results(self) -> None:
        """Re-run search after an async index refresh while preserving the selected path."""
        prev_rel = (
            self._matches[self._cursor].entry.rel_path
            if (self._matches and 0 <= self._cursor < len(self._matches))
            else None
        )
        self._requery()
        if prev_rel is not None:
            for idx, match in enumerate(self._matches):
                if match.entry.rel_path == prev_rel:
                    self._cursor = idx
                    break

    def _detail_for_selected(self) -> SheetDetail | None:
        if not self._show_detail or not self._matches:
            return None
        match = self._matches[self._cursor]
        rel = match.entry.rel_path
        if self._preview_cache is not None and self._preview_cache[0] == rel:
            lines, meta = self._preview_cache[1], self._preview_cache[2]
        else:
            lines, meta = _build_file_preview(
                self._index.cwd,
                rel,
                max_lines=self._preview_lines,
                no_color=self._no_color,
            )
            self._preview_cache = (rel, lines, meta)
        max_scroll = max(0, len(lines) - 1)
        scroll = max(0, min(self._detail_scroll, max_scroll))
        self._detail_scroll = scroll
        return SheetDetail(
            lines=lines,
            title=rel,
            meta=meta,
            scroll=scroll,
        )

    def frame(self, *, cols: int = 120) -> SheetFrame:
        compact_meta = self._show_detail and cols >= 72
        narrow = cols < 72
        narrow_budget = max(16, cols - 12)
        rows: list[SheetRow] = []
        for match in self._matches:
            rel = match.entry.rel_path
            glyph, slot, meta = _match_row_meta(
                match,
                size_bytes=match.entry.size_bytes,
                compact=compact_meta,
            )
            label = (
                elide_path_segments(rel, narrow_budget, matched_spans=match.spans)
                if narrow
                else rel
            )
            rows.append(
                SheetRow(
                    key=rel,
                    label=label,
                    meta=meta,
                    state_glyph=glyph,
                    state_slot=slot,
                )
            )

        match_count = len(self._matches)
        match_label = (
            f"{match_count}+ matches"
            if match_count >= self._limit
            else f"{match_count} matches"
        )
        summary = f"{match_label} · {self._index.file_count:,} files"
        if self._index.is_git:
            branch = self._index.git_branch
            summary = f"{summary} · git {branch}" if branch else f"{summary} · git"

        detail = self._detail_for_selected()
        hints = (
            "↑↓ move · ⏎ insert #path · ^A attach ^file: · Alt+↑↓ scroll · ? hide preview · Esc"
            if self._show_detail
            else "↑↓ move · ⏎ insert #path · ^A attach ^file: · ? show preview · Esc"
        )
        return SheetFrame(
            title="find file",
            summary=summary,
            rows=rows,
            cursor=self._cursor if rows else -1,
            query=self._query,
            query_placeholder="type to filter workspace files…",
            detail=detail,
            hints=hints,
            empty_message="(no matching files)",
            tall=True,
        )

    def _pop_query_segment(self) -> None:
        if not self._query:
            return
        q = self._query.rstrip()
        if "/" in q:
            trimmed = q[:-1] if q.endswith("/") else q
            slash = trimmed.rfind("/")
            self._query = trimmed[: slash + 1] if slash != -1 else ""
        else:
            self._query = ""
        self._requery()

    def handle(self, event: InputEvent) -> SheetStep[FindFileResult | None] | None:
        if isinstance(event, TextEvent):
            if event.text == "?":
                self._show_detail = not self._show_detail
                return SheetStep()
            printable = "".join(ch for ch in event.text if ch.isprintable() and ch not in "\r\n")
            if printable:
                self._query += printable
                self._requery()
                return SheetStep()
            return None

        if isinstance(event, PasteEvent):
            cleaned = event.text.replace("\r", "").replace("\n", "").strip()
            if cleaned:
                self._query += cleaned
                self._requery()
                return SheetStep()
            return None

        if not isinstance(event, KeyEvent):
            return None

        key = event.name
        if key == "escape":
            if self._query:
                self._query = ""
                self._requery()
                return SheetStep()
            return SheetStep(done=True, result=None)

        if key in ("enter", "return"):
            if not self._matches:
                return SheetStep()
            rel = self._matches[self._cursor].entry.rel_path
            self._index.record_mentioned(rel)
            return SheetStep(
                done=True,
                result=FindFileResult(action="reference", path=rel, token=f"#{rel} "),
            )

        if key == "ctrl_a":
            if not self._matches:
                return SheetStep()
            rel = self._matches[self._cursor].entry.rel_path
            self._index.record_mentioned(rel)
            encoded = encode_local_attachment_reference(rel)
            return SheetStep(
                done=True,
                result=FindFileResult(action="attach", path=rel, token=f"^file:{encoded} "),
            )

        if key in ("up", "ctrl_p", "ctrl_k"):
            if self._matches:
                self._cursor = (self._cursor - 1) % len(self._matches)
                self._detail_scroll = 0
            return SheetStep()

        if key in ("down", "ctrl_n", "ctrl_j"):
            if self._matches:
                self._cursor = (self._cursor + 1) % len(self._matches)
                self._detail_scroll = 0
            return SheetStep()

        if key in ("page_up", "pageup"):
            if self._matches:
                self._cursor = max(0, self._cursor - _PAGE_STEP)
                self._detail_scroll = 0
            return SheetStep()

        if key in ("page_down", "pagedown"):
            if self._matches:
                self._cursor = min(len(self._matches) - 1, self._cursor + _PAGE_STEP)
                self._detail_scroll = 0
            return SheetStep()

        if key == "home":
            if self._matches:
                self._cursor = 0
                self._detail_scroll = 0
            return SheetStep()

        if key == "end":
            if self._matches:
                self._cursor = len(self._matches) - 1
                self._detail_scroll = 0
            return SheetStep()

        if key == "alt_down":
            if self._show_detail and self._matches:
                self._detail_scroll += 1
            return SheetStep()

        if key == "alt_up":
            if self._show_detail and self._detail_scroll > 0:
                self._detail_scroll -= 1
            return SheetStep()

        if key == "backspace":
            if self._query:
                self._query = self._query[:-1]
                self._requery()
            return SheetStep()

        if key == "ctrl_u":
            if self._query:
                self._query = ""
                self._requery()
            return SheetStep()

        if key in ("ctrl_w", "alt_backspace"):
            self._pop_query_segment()
            return SheetStep()

        if key in ("?", "question"):
            self._show_detail = not self._show_detail
            return SheetStep()

        return None


__all__ = [
    "FindFileResult",
    "FindFileSheet",
]
