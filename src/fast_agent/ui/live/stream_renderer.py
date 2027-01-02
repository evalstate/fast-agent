"""Primary-screen differential stream renderer (`--live-mode stream`).

Guarantees 100% native terminal scrollback and mouse selection, zero-probe
``hc read`` compatibility, synchronized output (``?2026h``/``?2026l``),
strict ANSI-16 SGR (zero 24-bit RGB), zero ``CSI 2J`` (preserving Ghostty
OSC 133 prompt marks), and reflow-safe soft-wrapped scrollback commits.
"""

from __future__ import annotations

import io
import re
import shutil
from typing import TYPE_CHECKING, Any, Literal, TextIO

from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from fast_agent.types.view_mode import DEFAULT_VIEW_MODE
from fast_agent.ui.live.inspector_view import inspector_key_hint
from fast_agent.ui.live.markdown import (
    _FENCE_OPEN_RE,
    _REF_DEF_RE,
    _find_explicit_ref_keys_in_line,
    extract_markdown_link_refs,
)
from fast_agent.ui.live.model import (
    AssistantProseItem,
    ImageBlockItem,
    LifecycleNoticeItem,
    PeerReportItem,
    PluginPostTurnItem,
    ReasoningItem,
    SandboxCellItem,
    SessionActivityStore,
    SubagentGroupItem,
    ToolRowItem,
    TranscriptItem,
    TurnReceiptItem,
    TurnRecord,
    UserPromptItem,
)
from fast_agent.ui.live.queue_preview import queue_rail_previews
from fast_agent.ui.live.renderers import (
    IncrementalProseTailCache,
    current_spinner_tick,
    is_minimal_machinery_item,
    render_assistant_turn_header,
    render_composer_rule,
    render_footer_chips_line,
    render_inspector_lines,
    render_item_parts,
    render_minimal_machinery_rollup,
    render_phase_ribbon,
)
from fast_agent.ui.live.sheet_host import CARET_SENTINEL
from fast_agent.ui.live.styles import (
    DisclosureLevel,
    GlyphMode,
    GlyphSet,
    cycle_disclosure_level,
    no_color_enabled,
    resolve_glyph_set,
    resolve_style,
    sanitize_display_text,
    truncate_text_cells,
)
from fast_agent.ui.terminal_streams import unwrap_tty_stream

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fast_agent.ui.live.sheet_host import SheetHost

_INLINE_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

# Terminal control sequences (strictly primary screen, zero alt-screen, zero CSI 2J, zero mouse).
BSU = "\x1b[?2026h"
ESU = "\x1b[?2026l"
AUTOWRAP_OFF = "\x1b[?7l"
AUTOWRAP_ON = "\x1b[?7h"
ERASE_TO_END = "\x1b[J"
CURSOR_HIDE = "\x1b[?25l"
CURSOR_SHOW = "\x1b[?25h"
# Zero-width APC sentinel marking exact hardware cursor (row, col) inside the mutable tail.
CURSOR_MARKER = "\x1b_fa:c\x07"

# Strip CSI, OSC, APC/DCS (BEL or ST terminated), and 2-byte ESC sequences before measuring cell width.
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b[\]_P^X][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|\x1b\[[0-9;?]*[ -/]*[@-~]"
    r"|\x1b[@-Z\\-_]"
)

type TailLine = tuple[str, bool]  # (rendered_ansi_line, is_chrome_single_row)


def sheet_cursor_hidden(lines: Sequence[TailLine] | None) -> bool:
    """An editable field may have its caret in a row, query or input prompt."""
    return not any(CURSOR_MARKER in line for line, _ in lines or ())


def strip_ansi(value: str) -> str:
    """Remove ANSI CSI/OSC escape sequences so ``cell_len`` measures visible columns only."""
    if "\x1b" not in value:
        return value
    return _ANSI_ESCAPE_RE.sub("", value)


def measure_physical_rows(line: str, cols: int, *, autowrap: bool = True) -> int:
    """Return the exact number of physical terminal rows occupied by ``line`` at ``cols``."""
    if not autowrap or cols <= 0:
        return 1
    visible_cells = cell_len(strip_ansi(line))
    if visible_cells <= 0:
        return 1
    return ((visible_cells - 1) // cols) + 1


_ANSI16_CONSOLES: dict[bool, tuple[Console, io.StringIO]] = {}


def render_text_ansi16(text: Text, *, no_color: bool = False) -> str:
    """Serialize a Rich ``Text`` strictly to ANSI-16 SGR with zero 24-bit RGB and zero padding."""
    if not text.plain:
        return ""
    if no_color and not text.spans and not text.style:
        return text.plain
    key = bool(no_color)
    cached = _ANSI16_CONSOLES.get(key)
    if cached is None:
        buf = io.StringIO()
        console = Console(
            file=buf,
            # Non-terminal Rich output drops OSC 8 along with colour.
            color_system="standard",
            force_terminal=True,
            no_color=key,
            width=100_000,
            legacy_windows=False,
            soft_wrap=True,
        )
        _ANSI16_CONSOLES[key] = (console, buf)
    else:
        console, buf = cached
    try:
        console.print(text, end="", overflow="ignore", crop=False)
        rendered = buf.getvalue()
        # NO_COLOR suppresses SGR, not the link metadata the terminal needs.
        return re.sub(r"\x1b\[[0-9;]*m", "", rendered) if no_color else rendered
    finally:
        buf.seek(0)
        buf.truncate(0)


def _is_item_sealed(item: TranscriptItem) -> bool:
    if isinstance(
        item,
        (
            UserPromptItem,
            PeerReportItem,
            LifecycleNoticeItem,
            ImageBlockItem,
            TurnReceiptItem,
            PluginPostTurnItem,
        ),
    ):
        return True
    if isinstance(item, ReasoningItem):
        return not item.streaming
    if isinstance(item, ToolRowItem):
        return item.state in ("completed", "failed", "cancelled")
    if isinstance(item, SandboxCellItem):
        return item.state in ("completed", "failed", "cancelled")
    if isinstance(item, SubagentGroupItem):
        return bool(item.rows) and all(
            r.ended_at is not None or r.state not in ("running", "queued", "starting", "pending")
            for r in item.rows.values()
        )
    if isinstance(item, AssistantProseItem):
        return item.finalized or not item.streaming
    return True


def _sanitize_text_object(text: Text) -> Text:
    """Ensure no raw escape sequences leaked directly into a Rich ``Text`` payload."""
    plain = text.plain
    if "\x1b" not in plain and "\r" not in plain:
        return text
    cleaned = sanitize_display_text(plain, preserve_newlines=True)
    return Text(cleaned, style=text.style, no_wrap=text.no_wrap)


class PrimaryStreamRenderer:
    """Differential primary-screen renderer for ``--live-mode stream``.

    Commits completed items permanently to native terminal scrollback using
    ``renderers.render_item_parts(..., show_chevron=False)`` above a bounded,
    resize-safe mutable tail wrapped in ``?2026h`` ... ``?2026l`` where every
    mutable tail line is truncated to ``cols`` under ``?7l``...``?7h``.
    """

    def __init__(
        self,
        stream: TextIO,
        *,
        cols: int | None = None,
        rows: int | None = None,
        glyph_mode: GlyphMode = "auto",
        no_color: bool | None = None,
        disclosure: DisclosureLevel = DEFAULT_VIEW_MODE,
        interactive: bool = True,
    ) -> None:
        # Rich's stdout proxy treats ANSI frame bytes as printable console output.
        self._stream = unwrap_tty_stream(stream) or stream
        size = shutil.get_terminal_size((100, 30))
        self._last_cols: int = max(1, cols if cols is not None else size.columns)
        self._last_rows: int = max(2, rows if rows is not None else size.lines)
        self._glyphs: GlyphSet = resolve_glyph_set(glyph_mode)
        self._no_color: bool = no_color_enabled() if no_color is None else no_color
        self._disclosure: DisclosureLevel = disclosure
        self._interactive = interactive

        # Mutable tail geometry tracking (1 logical tail line == 1 physical row under ?7l)
        self._tail_line_count: int = 0
        self._cursor_row_offset: int = 0
        self._cursor_hidden: bool = False
        self._last_tail_lines: list[TailLine] = []
        self._last_rendered_rows: list[tuple[str, bool, int]] = []
        self._last_frame_geometry: tuple[int, int] | None = None
        self._last_hide_cursor: bool = False
        self._chrome_line_memo: dict[int, tuple[Text, int, int, int, bool, object, TailLine]] = {}

        # Permanent scrollback commit tracking (O(active uncommitted) cursors)
        self._committed_item_ids: set[str] = set()
        self._stream_rollbacks = 0
        self._partial_prose_chars: dict[str, int] = {}
        self._committed_prose_prefixes: dict[str, str] = {}
        self._prose_scan_state: dict[str, tuple[str, str, int, bool, int, int]] = {}
        self._active_prose_tail_caches: dict[str, IncrementalProseTailCache] = {}
        self._committed_turn_headers: set[str] = set()
        self._last_header_model: str = ""
        self._has_committed_anything: bool = False
        self._last_commit_kind: Literal[
            "none", "closed_step", "open_step", "post_turn", "other"
        ] = "none"
        self._committed_pre_turn_count: int = 0
        self._pruned_pre_turn_count: int = 0
        self._first_uncommitted_turn_idx: int = 0
        self._pruned_turn_count: int = 0
        self._last_committed_turn_id: str | None = None
        self._cursor_store: SessionActivityStore | None = None

        # Animation & cached context for on_resize()
        self._spinner_tick: int = 0
        self._last_store: SessionActivityStore | None = None
        self._last_startup_lines: list[TailLine | Text] | None = None
        self._last_composer_lines: list[TailLine] | None = None
        self._last_elicitation_lines: list[TailLine] | None = None
        self._last_inspector_lines: list[TailLine] | None = None
        self._inspector_offset = 0
        self._inspector_scroll_keys: list[str] = []
        self._last_status_lines: list[TailLine] | None = None
        self._status_toast: str | None = None
        self._multiline: bool = False

    @property
    def cols(self) -> int:
        return self._last_cols

    @property
    def rows(self) -> int:
        return self._last_rows

    @property
    def tail_line_count(self) -> int:
        return self._tail_line_count

    @property
    def disclosure(self) -> DisclosureLevel:
        return self._disclosure

    @disclosure.setter
    def disclosure(self, value: DisclosureLevel) -> None:
        self._disclosure = value

    def toggle_disclosure(self, *, reverse: bool = False) -> DisclosureLevel:
        self._disclosure = cycle_disclosure_level(self._disclosure, reverse=reverse)
        return self._disclosure

    def set_status_toast(self, message: str | None) -> None:
        self._status_toast = (
            sanitize_display_text(message, preserve_newlines=False) if message else None
        )

    # ------------------------------------------------------------------
    # Unified item formatting (delegated to renderers.py)
    # ------------------------------------------------------------------

    def _render_chrome(self, text: Text) -> TailLine:
        safe = _sanitize_text_object(text)
        # Keep 1-cell right margin on mutable tail rows to avoid rightmost-column pending-wrap quirks.
        safe_cols = max(1, self._last_cols - 1) if self._last_cols > 1 else 1
        truncated = truncate_text_cells(safe, safe_cols)
        return (render_text_ansi16(truncated, no_color=self._no_color), True)

    def _render_chrome_cached(self, text: Text) -> TailLine:
        obj_id = id(text)
        plain_len = len(text.plain)
        span_len = len(text._spans)
        cached = self._chrome_line_memo.get(obj_id)
        if (
            cached is not None
            and cached[0] is text
            and cached[1] == plain_len
            and cached[2] == span_len
            and cached[3] == self._last_cols
            and cached[4] == self._no_color
            and cached[5] is render_text_ansi16
        ):
            return cached[6]
        rendered = self._render_chrome(text)
        if len(self._chrome_line_memo) >= 256:
            self._chrome_line_memo.pop(next(iter(self._chrome_line_memo)))
        self._chrome_line_memo[obj_id] = (
            text,
            plain_len,
            span_len,
            self._last_cols,
            self._no_color,
            render_text_ansi16,
            rendered,
        )
        return rendered

    def _render_image_scrollback_lines(self, item: ImageBlockItem) -> list[str]:
        """Render an inline terminal image (Kitty TGP, Sixel, or Halfcell) into primary scrollback."""
        out: list[str] = []
        try:
            from fast_agent.config import get_settings
            from fast_agent.ui.terminal_images.renderer import (
                ImageArtifact,
                _active_terminal_image_settings,
                _render_artifact,
            )

            settings = _active_terminal_image_settings(get_settings())
            if settings is not None:
                art = ImageArtifact(
                    data=item.data,
                    mime_type=item.mime_type,
                    label=item.label or item.caption or item.mime_type,
                    uri=item.uri,
                    width=item.width,
                    height=item.height,
                )
                renderable = _render_artifact(art, settings)
                if renderable is not None:
                    buf = io.StringIO()
                    img_console = Console(
                        file=buf,
                        force_terminal=True,
                        color_system="truecolor",
                        width=max(20, self._last_cols),
                        legacy_windows=False,
                    )
                    img_console.print(renderable, end="")
                    raw = buf.getvalue().rstrip("\n")
                    if raw:
                        out.extend(raw.split("\n"))
        except Exception:
            pass
        return out

    def _needs_gap(self) -> bool:
        """Whether the next committed block needs a leading blank line.

        Post-turn blocks (receipt, plugin lines) already end with their own blank line.
        """
        return self._has_committed_anything and self._last_commit_kind != "post_turn"

    def _format_sealed_item(self, item: TranscriptItem) -> list[str]:
        """Render a sealed item for permanent scrollback commit.

        Chrome parts are strictly truncated to ``self.cols`` (never soft-wrap).
        Payload parts are emitted as column-0 logical lines so native terminal
        reflow and drag-copy work cleanly at any width.
        """
        if isinstance(item, ImageBlockItem):
            lines_img: list[str] = []
            if self._needs_gap():
                lines_img.append("")
            # Graphics capability probes may read stdin. An output-only host cannot probe.
            if self._interactive:
                lines_img.extend(self._render_image_scrollback_lines(item))
            parts = render_item_parts(
                item,
                cols=self._last_cols,
                detail=self._disclosure,
                glyphs=self._glyphs,
                no_color=self._no_color,
                show_chevron=False,
            )
            for p in parts:
                truncated = truncate_text_cells(_sanitize_text_object(p.text), self._last_cols)
                lines_img.append(render_text_ansi16(truncated, no_color=self._no_color))
            return lines_img

        parts = render_item_parts(
            item,
            cols=self._last_cols,
            detail=self._disclosure,
            glyphs=self._glyphs,
            focused=False,
            tick=self._spinner_tick,
            no_color=self._no_color,
            show_chevron=False,
        )
        lines: list[str] = []
        is_closed_step = self._is_closed_step_item(item)
        if (
            self._needs_gap()
            and not (is_closed_step and self._last_commit_kind == "closed_step")
            and isinstance(
                item,
                (
                    UserPromptItem,
                    PeerReportItem,
                    SandboxCellItem,
                    ReasoningItem,
                    ToolRowItem,
                    SubagentGroupItem,
                    LifecycleNoticeItem,
                    AssistantProseItem,
                    ImageBlockItem,
                ),
            )
        ):
            lines.append("")

        for part in parts:
            safe = _sanitize_text_object(part.text)
            if part.kind == "chrome":
                truncated = truncate_text_cells(safe, self._last_cols)
                lines.append(render_text_ansi16(truncated, no_color=self._no_color))
            else:
                rendered = render_text_ansi16(safe, no_color=self._no_color)
                if rendered == "":
                    lines.append("")
                else:
                    lines.extend(rendered.split("\n"))
        if isinstance(item, (TurnReceiptItem, PluginPostTurnItem)) and lines:
            # One blank line around the post-turn block, none between its own lines; a
            # plugin line following the receipt reuses the receipt's trailing blank.
            if self._needs_gap():
                lines.insert(0, "")
            lines.append("")

        return lines

    def _format_active_item_tail(
        self,
        item: TranscriptItem,
        *,
        extra_link_refs: Mapping[str, str] | None = None,
    ) -> list[Text]:
        """Collect an unsealed item's tail lines as Rich ``Text`` (serialized after capping)."""
        if isinstance(item, AssistantProseItem):
            cache = self._active_prose_tail_caches.get(item.item_id)
            if cache is None:
                cache = IncrementalProseTailCache()
                self._active_prose_tail_caches[item.item_id] = cache
            fast_lines = cache.render_tail_lines(
                item,
                cols=self._last_cols,
                glyphs=self._glyphs,
                no_color=self._no_color,
                extra_link_refs=extra_link_refs,
            )
            if fast_lines is not None:
                return fast_lines

        parts = render_item_parts(
            item,
            cols=self._last_cols,
            detail=self._disclosure,
            glyphs=self._glyphs,
            focused=False,
            tick=self._spinner_tick,
            no_color=self._no_color,
            show_chevron=False,
            extra_link_refs=extra_link_refs,
        )
        out: list[Text] = []
        for part in parts:
            safe = _sanitize_text_object(part.text)
            if part.kind == "chrome":
                out.append(safe)
            else:
                out.extend(safe.split("\n"))
        return out

    def _is_closed_step_item(self, item: TranscriptItem) -> bool:
        detail = "minimal" if self._disclosure == "none" else self._disclosure
        if isinstance(item, ReasoningItem):
            return not item.expanded and detail != "detail"
        if isinstance(item, ToolRowItem):
            has_diff = item.file_edit is not None and bool(item.file_edit.diff_lines)
            is_open = (
                item.expanded
                or detail == "detail"
                or (detail == "calm" and (item.state == "failed" or has_diff))
            )
            return not is_open
        if isinstance(item, SandboxCellItem):
            user_exp = item.expanded and item.auto_expanded_reason == "user"
            return detail == "minimal" and not user_exp
        if isinstance(item, SubagentGroupItem):
            return detail == "minimal" and not item.expanded
        return False

    @staticmethod
    def _is_assistant_output_item(item: TranscriptItem) -> bool:
        if isinstance(item, AssistantProseItem):
            return True
        if isinstance(item, ImageBlockItem):
            return item.role != "user"
        return False

    @staticmethod
    def _is_command_turn(turn_id: str | None, turn_obj: TurnRecord | None) -> bool:
        if turn_obj is not None:
            return turn_obj.is_command_turn
        return bool(turn_id and turn_id.startswith("cmdturn-"))

    @staticmethod
    def _turn_info_for_item(
        store: SessionActivityStore,
        item: TranscriptItem,
        turn_map: dict[str, TurnRecord],
    ) -> tuple[str | None, TurnRecord | None, str]:
        raw_tid = getattr(item, "turn_id", None)
        if not raw_tid:
            return None, None, store.world.agent_name
        turn_id = str(raw_tid)
        turn_obj = turn_map.get(turn_id)
        agent_name = (
            turn_obj.agent_name
            if turn_obj is not None and turn_obj.agent_name
            else store.world.agent_name
        )
        return turn_id, turn_obj, agent_name

    def _evict_item_transient_caches(self, item_id: str) -> None:
        self._prose_scan_state.pop(item_id, None)
        self._active_prose_tail_caches.pop(item_id, None)

    def _record_committed_prose_prefix(self, item_id: str, prefix: str) -> None:
        self._committed_prose_prefixes[item_id] = prefix
        self._partial_prose_chars[item_id] = len(prefix)

    def _clear_committed_prose_prefix(self, item_id: str) -> None:
        self._committed_prose_prefixes.pop(item_id, None)
        self._partial_prose_chars.pop(item_id, None)

    @staticmethod
    def _match_rewritten_image_prefix(prefix: str, current_md: str) -> int | None:
        if "![" not in prefix or not current_md:
            return None
        parts: list[str] = []
        pos = 0
        saw_img = False
        for m in _INLINE_MD_IMAGE_RE.finditer(prefix):
            saw_img = True
            lit = prefix[pos : m.start()]
            if pos == 0 and lit != lit.lstrip():
                parts.append(r"\s*" + re.escape(lit.lstrip()))
            else:
                parts.append(re.escape(lit))
            raw_alt = m.group(1)
            clean_alt = raw_alt.strip()
            if clean_alt:
                alt_alts = (
                    re.escape(clean_alt)
                    if raw_alt == clean_alt
                    else f"(?:{re.escape(raw_alt)}|{re.escape(clean_alt)})"
                )
                parts.append(rf"!?\[{alt_alts}\]\([^)\n]+\)")
            else:
                parts.append(r"!?\[[^\n\]]*\]\([^)\n]+\)")
            pos = m.end()
        if not saw_img:
            return None
        parts.append(re.escape(prefix[pos:]))
        mm = re.match("".join(parts), current_md)
        return mm.end() if mm is not None else None

    def _resolve_committed_prose_offset(self, item_id: str, current_md: str) -> int:
        prefix = self._committed_prose_prefixes.get(item_id)
        if prefix is None:
            raw_off = self._partial_prose_chars.get(item_id, 0)
            return max(0, min(raw_off, len(current_md)))
        if not prefix:
            return 0
        if current_md.startswith(prefix):
            return len(prefix)
        if not current_md:
            self._clear_committed_prose_prefix(item_id)
            self._evict_item_transient_caches(item_id)
            return 0

        img_end = self._match_rewritten_image_prefix(prefix, current_md)
        if img_end is not None:
            self._record_committed_prose_prefix(item_id, current_md[:img_end])
            self._evict_item_transient_caches(item_id)
            return img_end

        stripped_prefix = prefix.lstrip()
        if stripped_prefix:
            cur_lead = len(current_md) - len(current_md.lstrip())
            if current_md[cur_lead:].startswith(stripped_prefix):
                new_off = cur_lead + len(stripped_prefix)
                self._record_committed_prose_prefix(item_id, current_md[:new_off])
                self._evict_item_transient_caches(item_id)
                return new_off

            last_para = prefix.rstrip("\n").rsplit("\n\n", 1)[-1].strip()
            if last_para:
                search_limit = min(len(current_md), len(prefix) * 2 + 128)
                scan_pos = 0
                while True:
                    nn = current_md.find("\n\n", scan_pos, search_limit)
                    if nn == -1:
                        break
                    cand_end = nn + 2
                    cand_body = current_md[:nn]
                    cand_last_para = cand_body.rsplit("\n\n", 1)[-1].strip()
                    if cand_last_para == last_para:
                        self._record_committed_prose_prefix(item_id, current_md[:cand_end])
                        self._evict_item_transient_caches(item_id)
                        return cand_end
                    if len(last_para) >= 16 and cand_last_para.endswith(last_para[-16:]):
                        cand_prefix = current_md[:cand_end]
                        lcp = 0
                        max_c = min(len(prefix), len(cand_prefix))
                        while lcp < max_c and prefix[lcp] == cand_prefix[lcp]:
                            lcp += 1
                        lcs = 0
                        while (
                            lcs < (max_c - lcp)
                            and prefix[len(prefix) - 1 - lcs]
                            == cand_prefix[len(cand_prefix) - 1 - lcs]
                        ):
                            lcs += 1
                        if (lcp + lcs) >= 0.6 * max(1, max_c):
                            self._record_committed_prose_prefix(item_id, current_md[:cand_end])
                            self._evict_item_transient_caches(item_id)
                            return cand_end
                    scan_pos = cand_end

        self._clear_committed_prose_prefix(item_id)
        self._evict_item_transient_caches(item_id)
        return 0

    def _advance_commit_cursors(self, store: SessionActivityStore) -> None:
        pre_notices = store.pre_turn_notices
        while (
            self._committed_pre_turn_count < len(pre_notices)
            and pre_notices[self._committed_pre_turn_count].item_id in self._committed_item_ids
        ):
            self._committed_pre_turn_count += 1

        # Keep the immediately preceding notice as boundary sentinel; prune older ones.
        target_pre_prune = max(0, self._committed_pre_turn_count - 1)
        while self._pruned_pre_turn_count < target_pre_prune:
            old_nid = pre_notices[self._pruned_pre_turn_count].item_id
            self._committed_item_ids.discard(old_nid)
            self._evict_item_transient_caches(old_nid)
            self._pruned_pre_turn_count += 1

        turns = store.turns
        while self._first_uncommitted_turn_idx < len(turns):
            turn = turns[self._first_uncommitted_turn_idx]
            if turn.ended_at is not None and all(
                it.item_id in self._committed_item_ids for it in turn.items
            ):
                self._last_committed_turn_id = turn.turn_id
                self._first_uncommitted_turn_idx += 1
            else:
                break

        # Keep the most recently committed turn as boundary sentinel; prune older turns.
        target_turn_prune = max(0, self._first_uncommitted_turn_idx - 1)
        while self._pruned_turn_count < target_turn_prune:
            old_turn = turns[self._pruned_turn_count]
            self._committed_turn_headers.discard(old_turn.turn_id)
            for it in old_turn.items:
                self._committed_item_ids.discard(it.item_id)
                self._committed_turn_headers.discard(f"{old_turn.turn_id}:{it.item_id}")
                self._clear_committed_prose_prefix(it.item_id)
                self._evict_item_transient_caches(it.item_id)
            self._pruned_turn_count += 1

    def _sync_commit_cursors(self, store: SessionActivityStore) -> None:
        if self._cursor_store is not store:
            self._committed_pre_turn_count = 0
            self._pruned_pre_turn_count = 0
            self._first_uncommitted_turn_idx = 0
            self._pruned_turn_count = 0
            self._last_committed_turn_id = None
            self._cursor_store = store

        pre_notices = store.pre_turn_notices
        turns = store.turns
        if not pre_notices and not turns:
            self._committed_pre_turn_count = 0
            self._pruned_pre_turn_count = 0
            self._first_uncommitted_turn_idx = 0
            self._pruned_turn_count = 0
            self._last_committed_turn_id = None
            self._committed_item_ids.clear()
            self._committed_turn_headers.clear()
            self._partial_prose_chars.clear()
            self._committed_prose_prefixes.clear()
            self._prose_scan_state.clear()
            self._active_prose_tail_caches.clear()
            return

        if len(pre_notices) < self._committed_pre_turn_count or (
            self._committed_pre_turn_count > 0
            and pre_notices[self._committed_pre_turn_count - 1].item_id
            not in self._committed_item_ids
        ):
            self._committed_pre_turn_count = 0
            self._pruned_pre_turn_count = 0

        if len(turns) < self._first_uncommitted_turn_idx:
            self._first_uncommitted_turn_idx = 0
            self._pruned_turn_count = 0
            self._last_committed_turn_id = None
        elif self._first_uncommitted_turn_idx > 0:
            prev_turn = turns[self._first_uncommitted_turn_idx - 1]
            if (
                self._last_committed_turn_id is not None
                and prev_turn.turn_id != self._last_committed_turn_id
            ) or (prev_turn.items and prev_turn.items[0].item_id not in self._committed_item_ids):
                self._first_uncommitted_turn_idx = 0
                self._pruned_turn_count = 0
                self._last_committed_turn_id = None
            elif prev_turn.ended_at is None:
                self._first_uncommitted_turn_idx -= 1
                self._last_committed_turn_id = (
                    turns[self._first_uncommitted_turn_idx - 1].turn_id
                    if self._first_uncommitted_turn_idx > 0
                    else None
                )

        self._advance_commit_cursors(store)

    def _maybe_emit_assistant_header(
        self,
        to_commit: list[str],
        *,
        hdr_key: str,
        turn_id: str | None,
        turn_agent: str,
        model: str,
        after_machinery: bool,
    ) -> None:
        if not hdr_key or hdr_key in self._committed_turn_headers:
            return
        hdr_str = self._assistant_header_str(
            turn_agent,
            model=model,
            after_machinery=after_machinery,
        )
        if hdr_str:
            if self._needs_gap():
                to_commit.append("")
            to_commit.append(hdr_str)
        self._committed_turn_headers.add(hdr_key)
        if turn_id:
            self._committed_turn_headers.add(turn_id)
        self._has_committed_anything = True
        self._last_commit_kind = "other"

    def _collect_commits_and_active(
        self,
        store: SessionActivityStore,
        *,
        allow_progressive_prose: bool = True,
    ) -> tuple[
        list[str],
        list[TranscriptItem | list[TranscriptItem]],
        dict[str, TurnRecord],
        dict[str, bool],
    ]:
        self._sync_commit_cursors(store)

        active_turns = store.turns[self._first_uncommitted_turn_idx :]
        turn_map: dict[str, TurnRecord] = {t.turn_id: t for t in active_turns}
        follows_machinery: dict[str, bool] = {}
        uncommitted: list[TranscriptItem] = [
            it
            for it in store.pre_turn_notices[self._committed_pre_turn_count :]
            if it.item_id not in self._committed_item_ids
        ]
        for turn in active_turns:
            seen_machinery_since_prose = False
            for candidate in turn.items:
                if self._is_assistant_output_item(candidate):
                    follows_machinery[candidate.item_id] = seen_machinery_since_prose
                if isinstance(candidate, (ReasoningItem, SandboxCellItem, ToolRowItem)):
                    seen_machinery_since_prose = True
                elif isinstance(candidate, AssistantProseItem):
                    seen_machinery_since_prose = False
                if candidate.item_id not in self._committed_item_ids:
                    uncommitted.append(candidate)

        # Group contiguous minimal-mode machinery items within the same turn so consecutive
        # thought/read/compute hops coalesce into one live rollup before committing.
        grouped_entries: list[TranscriptItem | list[TranscriptItem]] = []
        if self._disclosure in ("none", "minimal"):
            idx_u = 0
            while idx_u < len(uncommitted):
                cur = uncommitted[idx_u]
                if is_minimal_machinery_item(cur):
                    cur_tid = getattr(cur, "turn_id", None)
                    run_grp: list[TranscriptItem] = [cur]
                    idx_u += 1
                    while (
                        idx_u < len(uncommitted)
                        and is_minimal_machinery_item(uncommitted[idx_u])
                        and getattr(uncommitted[idx_u], "turn_id", None) == cur_tid
                    ):
                        run_grp.append(uncommitted[idx_u])
                        idx_u += 1
                    grouped_entries.append(run_grp)
                else:
                    grouped_entries.append(cur)
                    idx_u += 1
        else:
            grouped_entries.extend(uncommitted)

        to_commit: list[str] = []
        if self._stream_rollbacks != store.stream_rollbacks:
            self._stream_rollbacks = store.stream_rollbacks
            # Native scrollback cannot be erased. Mark any withdrawn output
            # that made it past the mutable tail, and forget cached drafts.
            committed = self._committed_item_ids | self._partial_prose_chars.keys()
            cached = (
                committed | self._active_prose_tail_caches.keys() | self._prose_scan_state.keys()
            )
            discarded = {key for key in cached if store.get_item(key) is None}
            if discarded & committed:
                to_commit.append("[Previous streamed output discarded]")
            for key in discarded:
                self._committed_item_ids.discard(key)
                self._clear_committed_prose_prefix(key)
                self._evict_item_transient_caches(key)
        active_entries: list[TranscriptItem | list[TranscriptItem]] = []
        can_commit = True
        for e_idx, entry in enumerate(grouped_entries):
            if isinstance(entry, list):
                has_following = e_idx + 1 < len(grouped_entries)
                grp_tid = getattr(entry[0], "turn_id", None)
                grp_turn = turn_map.get(str(grp_tid)) if grp_tid else None
                turn_finished = bool(grp_turn is not None and grp_turn.ended_at is not None) or (
                    store.world.phase == "idle"
                )
                all_sealed = all(_is_item_sealed(it) for it in entry)
                if can_commit and all_sealed and (has_following or turn_finished):
                    rollup_rows = render_minimal_machinery_rollup(
                        entry,
                        cols=self._last_cols,
                        tick=self._spinner_tick,
                        glyphs=self._glyphs,
                        no_color=self._no_color,
                    )
                    if rollup_rows:
                        if self._needs_gap():
                            to_commit.append("")
                        for r_txt in rollup_rows:
                            trunc = truncate_text_cells(
                                _sanitize_text_object(r_txt), self._last_cols
                            )
                            to_commit.append(render_text_ansi16(trunc, no_color=self._no_color))
                        self._has_committed_anything = True
                        self._last_commit_kind = "other"
                    for it in entry:
                        self._committed_item_ids.add(it.item_id)
                else:
                    can_commit = False
                    active_entries.append(entry)
                continue

            item = entry
            turn_id, turn_obj, turn_agent = self._turn_info_for_item(store, item, turn_map)
            after_mach = (
                follows_machinery.get(item.item_id, False)
                if self._is_assistant_output_item(item)
                else False
            )
            is_cmd_turn = self._is_command_turn(turn_id, turn_obj)
            hdr_key = (
                ""
                if is_cmd_turn
                else (f"{turn_id}:{item.item_id}" if after_mach else (turn_id or ""))
            )
            is_growable_tail = (
                store.active_turn is not None
                and turn_obj is store.active_turn
                and turn_obj.ended_at is None
                and bool(turn_obj.items)
                and turn_obj.items[-1] is item
                and (
                    isinstance(item, SubagentGroupItem)
                    or (isinstance(item, ToolRowItem) and item.verb in ("read", "search"))
                )
            )
            if can_commit and _is_item_sealed(item) and not is_growable_tail:
                if is_cmd_turn and self._needs_gap():
                    to_commit.append("")
                if self._is_assistant_output_item(item):
                    self._maybe_emit_assistant_header(
                        to_commit,
                        hdr_key=hdr_key,
                        turn_id=turn_id,
                        turn_agent=turn_agent,
                        model=store.world.model,
                        after_machinery=after_mach,
                    )

                prev_chars = (
                    self._resolve_committed_prose_offset(item.item_id, item.markdown_text)
                    if isinstance(item, AssistantProseItem)
                    and item.item_id in self._partial_prose_chars
                    else 0
                )
                if isinstance(item, AssistantProseItem):
                    self._clear_committed_prose_prefix(item.item_id)
                if isinstance(item, AssistantProseItem) and prev_chars > 0:
                    doc_refs = (
                        extract_markdown_link_refs(item.markdown_text)
                        if "]:" in item.markdown_text
                        else None
                    )
                    rem_text = item.markdown_text[prev_chars:].strip("\n")
                    rem_lines = self._format_prose_slice_for_commit(
                        item,
                        rem_text,
                        extra_link_refs=doc_refs,
                        committed_prefix=item.markdown_text[:prev_chars],
                    )
                    to_commit.extend(rem_lines)
                    if item.footer_chips:
                        chip_t = render_footer_chips_line(
                            item.footer_chips,
                            cols=self._last_cols,
                            glyphs=self._glyphs,
                            no_color=self._no_color,
                        )
                        to_commit.append(
                            render_text_ansi16(
                                _sanitize_text_object(chip_t), no_color=self._no_color
                            )
                        )
                    self._last_commit_kind = "other"
                else:
                    sealed_lines = self._format_sealed_item(item)
                    to_commit.extend(sealed_lines)
                    if isinstance(item, (TurnReceiptItem, PluginPostTurnItem)):
                        if sealed_lines:
                            self._last_commit_kind = "post_turn"
                    elif isinstance(
                        item,
                        (SandboxCellItem, ReasoningItem, ToolRowItem, SubagentGroupItem),
                    ):
                        self._last_commit_kind = (
                            "closed_step" if self._is_closed_step_item(item) else "open_step"
                        )
                    else:
                        self._last_commit_kind = "other"
                self._committed_item_ids.add(item.item_id)
                self._evict_item_transient_caches(item.item_id)
                self._has_committed_anything = True
            else:
                if (
                    isinstance(item, AssistantProseItem)
                    and item.item_id in self._partial_prose_chars
                ):
                    prev_chars = self._resolve_committed_prose_offset(
                        item.item_id, item.markdown_text
                    )
                else:
                    prev_chars = 0
                if (
                    allow_progressive_prose
                    and can_commit
                    and isinstance(item, AssistantProseItem)
                    and item.streaming
                ):
                    new_boundary = self._committable_prose_boundary_cached(
                        item.item_id, item.markdown_text, prev_chars
                    )
                    if new_boundary > prev_chars:
                        self._maybe_emit_assistant_header(
                            to_commit,
                            hdr_key=hdr_key,
                            turn_id=turn_id,
                            turn_agent=turn_agent,
                            model=store.world.model,
                            after_machinery=after_mach,
                        )
                        doc_refs = (
                            extract_markdown_link_refs(item.markdown_text, complete_lines_only=True)
                            if "]:" in item.markdown_text
                            else None
                        )
                        chunk_md = item.markdown_text[prev_chars:new_boundary].strip("\n")
                        chunk_lines = self._format_prose_slice_for_commit(
                            item,
                            chunk_md,
                            extra_link_refs=doc_refs,
                            committed_prefix=item.markdown_text[:prev_chars]
                            if prev_chars > 0
                            else "",
                        )
                        if chunk_lines:
                            if prev_chars == 0 and self._needs_gap():
                                to_commit.append("")
                            to_commit.extend(chunk_lines)
                            self._has_committed_anything = True
                            self._last_commit_kind = "other"
                        self._record_committed_prose_prefix(
                            item.item_id, item.markdown_text[:new_boundary]
                        )
                can_commit = False
                active_entries.append(item)

        self._advance_commit_cursors(store)
        return to_commit, active_entries, turn_map, follows_machinery

    def _assistant_header_str(
        self,
        agent_name: str,
        *,
        model: str,
        after_machinery: bool = False,
    ) -> str | None:
        show_model = model if (model and model != self._last_header_model) else None
        if model:
            self._last_header_model = model
        hdr = render_assistant_turn_header(
            agent_name,
            cols=self._last_cols,
            model=show_model,
            after_machinery=after_machinery,
            glyphs=self._glyphs,
            no_color=self._no_color,
        )
        if not hdr.plain:
            return None
        return render_text_ansi16(hdr, no_color=self._no_color)

    def _committable_prose_boundary_cached(
        self,
        item_id: str,
        markdown_text: str,
        start_idx: int,
    ) -> int:
        if "][" in markdown_text[start_idx:]:
            return self._committable_prose_boundary(markdown_text, start_idx)

        state = self._prose_scan_state.get(item_id)
        if state is not None:
            s_prefix, fence_ch, fence_len, has_non_ws, next_allowed_nn, best = state
            if markdown_text.startswith(s_prefix):
                if best < start_idx:
                    best = start_idx
                if next_allowed_nn < start_idx:
                    next_allowed_nn = start_idx
                pos = len(s_prefix)
            else:
                pos = 0
                fence_ch = ""
                fence_len = 0
                has_non_ws = False
                next_allowed_nn = start_idx
                best = start_idx
        else:
            pos = 0
            fence_ch = ""
            fence_len = 0
            has_non_ws = False
            next_allowed_nn = start_idx
            best = start_idx

        total_len = len(markdown_text)
        for raw_line in markdown_text[pos:].splitlines(keepends=True):
            line_end = pos + len(raw_line)
            if not raw_line.endswith("\n") or line_end >= total_len:
                break
            stripped_nl = raw_line.rstrip("\r\n")
            fence_ch, fence_len, _ = self._advance_fence_state(stripped_nl, fence_ch, fence_len)

            if not has_non_ws and stripped_nl.strip():
                has_non_ws = True

            if markdown_text[line_end] == "\n":
                nn = line_end - 1
                if nn >= next_allowed_nn:
                    if not fence_ch and has_non_ws:
                        best = nn + 2
                    next_allowed_nn = nn + 2

            pos = line_end

        self._prose_scan_state[item_id] = (
            markdown_text[:pos],
            fence_ch,
            fence_len,
            has_non_ws,
            next_allowed_nn,
            best,
        )
        return best

    @staticmethod
    def _advance_fence_state(
        stripped_nl: str, fence_ch: str, fence_len: int
    ) -> tuple[str, int, bool]:
        if fence_ch:
            spaces = 0
            while spaces < 3 and spaces < len(stripped_nl) and stripped_nl[spaces] == " ":
                spaces += 1
            rest = stripped_nl[spaces:]
            cnt = 0
            while cnt < len(rest) and rest[cnt] == fence_ch:
                cnt += 1
            if cnt >= fence_len and not rest[cnt:].strip():
                return "", 0, False
            return fence_ch, fence_len, False
        m = _FENCE_OPEN_RE.match(stripped_nl)
        if m is not None:
            delim = m.group(1)
            ch = delim[0]
            info = m.group(2).strip()
            if not (ch == "`" and "`" in info):
                return ch, len(delim), True
        return fence_ch, fence_len, False

    @staticmethod
    def _committable_prose_boundary(markdown_text: str, start_idx: int) -> int:
        """Find the furthest ``\n\n`` paragraph boundary >= start_idx outside unclosed fences."""
        best = start_idx
        if markdown_text.find("\n\n", start_idx) == -1:
            return best

        check_refs = "][" in markdown_text[start_idx:]
        defined_refs = (
            extract_markdown_link_refs(markdown_text, complete_lines_only=True)
            if check_refs
            else None
        )
        has_unresolved_ref = False

        fence_ch = ""
        fence_len = 0
        pos = 0
        has_non_ws = False
        next_allowed_nn = start_idx

        for raw_line in markdown_text.splitlines(keepends=True):
            line_end = pos + len(raw_line)
            stripped_nl = raw_line.rstrip("\r\n")
            fence_ch, fence_len, opened_fence = PrimaryStreamRenderer._advance_fence_state(
                stripped_nl, fence_ch, fence_len
            )

            if (
                check_refs
                and not fence_ch
                and not opened_fence
                and not has_unresolved_ref
                and line_end > start_idx
                and "][" in stripped_nl
            ):
                for rk in _find_explicit_ref_keys_in_line(stripped_nl):
                    if defined_refs is None or rk not in defined_refs:
                        has_unresolved_ref = True
                        break

            if not has_non_ws and stripped_nl.strip():
                has_non_ws = True

            if (
                raw_line.endswith("\n")
                and line_end < len(markdown_text)
                and markdown_text[line_end] == "\n"
            ):
                nn = line_end - 1
                if nn >= next_allowed_nn:
                    if not fence_ch and has_non_ws and not has_unresolved_ref:
                        best = nn + 2
                    next_allowed_nn = nn + 2

            pos = line_end

        return best

    def _format_prose_slice_for_commit(
        self,
        item: AssistantProseItem,
        slice_text: str,
        *,
        extra_link_refs: Mapping[str, str] | None = None,
        committed_prefix: str = "",
    ) -> list[str]:
        if not slice_text.strip():
            return []
        if committed_prefix and "]:" in slice_text and "[" in committed_prefix:
            prior_refs = extract_markdown_link_refs(committed_prefix)
            folded_prefix = committed_prefix.casefold()
            rewritten_lines: list[str] = []
            changed = False
            for rl in slice_text.splitlines():
                rm = _REF_DEF_RE.match(rl)
                if rm is not None:
                    rk = rm.group(1).strip().casefold()
                    if rk and rk not in prior_refs and f"[{rk}]" in folded_prefix:
                        b_idx = rl.find("[")
                        rl = rl[:b_idx] + "\\[" + rl[b_idx + 1 :]
                        changed = True
                rewritten_lines.append(rl)
            if changed:
                slice_text = "\n".join(rewritten_lines)
        synthetic = AssistantProseItem(
            item_id=item.item_id,
            turn_id=item.turn_id,
            agent_name=item.agent_name,
            markdown_text=slice_text,
            streaming=False,
            finalized=True,
        )
        parts = render_item_parts(
            synthetic,
            cols=self._last_cols,
            detail=self._disclosure,
            glyphs=self._glyphs,
            focused=False,
            tick=self._spinner_tick,
            no_color=self._no_color,
            show_chevron=False,
            extra_link_refs=extra_link_refs,
        )
        lines: list[str] = []
        for part in parts:
            safe = _sanitize_text_object(part.text)
            if part.kind == "chrome":
                truncated = truncate_text_cells(safe, self._last_cols)
                lines.append(render_text_ansi16(truncated, no_color=self._no_color))
            else:
                rendered = render_text_ansi16(safe, no_color=self._no_color)
                lines.extend(rendered.split("\n") if rendered else [""])
        return lines

    def _format_phase_ribbon(self, store: SessionActivityStore) -> TailLine | None:
        avail_cols = max(1, self._last_cols - 1) if self._last_cols > 1 else 1
        ribbon = render_phase_ribbon(
            store.world,
            store.active_turn,
            cols=avail_cols,
            tick=self._spinner_tick,
            glyphs=self._glyphs,
            no_color=self._no_color,
            active_elicitation=store.active_elicitation,
            show_interrupt_hint=self._interactive,
        )
        if ribbon is None:
            if self._status_toast and not self._last_status_lines:
                return self._render_chrome(
                    Text(self._status_toast, style=resolve_style("muted", no_color=self._no_color))
                )
            return None
        return self._render_chrome(ribbon)

    def set_multiline(self, multiline: bool) -> None:
        self._multiline = multiline

    def _format_composer_rule(self, store: SessionActivityStore) -> TailLine:
        avail_cols = max(1, self._last_cols - 1) if self._last_cols > 1 else 1
        toast = self._status_toast if (self._status_toast and not self._last_status_lines) else None
        rule = render_composer_rule(
            store.world,
            store.active_turn,
            cols=avail_cols,
            tick=self._spinner_tick,
            multiline=self._multiline,
            glyphs=self._glyphs,
            no_color=self._no_color,
            active_elicitation=store.active_elicitation,
            toast=toast,
        )
        return self._render_chrome(rule)

    def _format_queued_lines(self, store: SessionActivityStore) -> list[TailLine]:
        muted = resolve_style("muted", no_color=self._no_color)
        rail = self._glyphs.queued_rail
        return [
            self._render_chrome(Text(f"{rail} {preview}", style=muted))
            for preview in queue_rail_previews(
                store.queue_rail_items, detail=self._disclosure == "detail"
            )
        ]

    @property
    def _tail_row_budget(self) -> int:
        return max(2, self._last_rows - 2)

    @property
    def _inspector_body_rows(self) -> int:
        # Leave up to five rows for the underlying prompt chrome, but keep at least
        # a single inspector body row whenever the terminal can display it.
        return min(self._tail_row_budget, max(3, self._tail_row_budget - 5)) - 2

    def scroll_inspector(self, key: str) -> None:
        if key in ("home", "end"):
            self._inspector_scroll_keys.clear()
        self._inspector_scroll_keys.append(key)

    def _apply_inspector_scroll(self, *, body_rows: int, max_offset: int) -> int:
        # Resolve navigation against the active tab and current geometry: tab selection
        # and paging can arrive together before the next coalesced frame is drawn.
        offset = min(self._inspector_offset, max_offset)
        for key in self._inspector_scroll_keys:
            if key == "home":
                offset = 0
            elif key == "end":
                offset = max_offset
            else:
                count = max(1, body_rows - 1) if key in ("pageup", "pagedown") else 1
                delta = -count if key in ("up", "pageup") else count
                offset = max(0, min(max_offset, offset + delta))
        self._inspector_scroll_keys.clear()
        self._inspector_offset = offset
        return offset

    def render_inspector_tail(
        self, store: SessionActivityStore, *, focused: bool
    ) -> list[TailLine]:
        """Render the selected F4 page as mutable tail lines, with both controls pinned."""
        cols = max(1, self._last_cols - 1)  # Match the cap in _render_chrome.
        header, *body = render_inspector_lines(
            store,
            cols=cols,
            tab=store.inspector_tab,
            glyphs=self._glyphs,
            no_color=self._no_color,
        )
        body_rows = self._inspector_body_rows
        max_offset = max(0, len(body) - body_rows)
        start = self._apply_inspector_scroll(body_rows=body_rows, max_offset=max_offset)
        stop = min(len(body), start + body_rows)
        if focused:
            hint = inspector_key_hint(cols, inference=store.inspector_tab == "inference")
        else:
            hint = next(
                hint
                for hint in (
                    "Composer focused · F4 close/reopen inspector",
                    "F4 close/reopen inspector",
                    "F4 close/reopen",
                    "F4",
                )
                if len(hint) <= max(2, cols)
            )
        if body_rows and max_offset:
            position = f"  {start + 1}-{stop}/{len(body)}"
            if len(hint) + len(position) <= cols:
                hint += position
        footer = Text(hint, style=resolve_style("muted", no_color=self._no_color))
        return [self._render_chrome(line) for line in (header, *body[start:stop], footer)]

    # ------------------------------------------------------------------
    # Tail bounding & differential frame writer
    # ------------------------------------------------------------------

    def _cap_tail_lines(
        self,
        body_tail: Sequence[TailLine | Text],
        pinned_bottom: list[TailLine],
        *,
        max_rows: int | None = None,
    ) -> list[TailLine]:
        max_rows = self._tail_row_budget if max_rows is None else max_rows
        if max_rows <= 0:
            return []
        if len(pinned_bottom) >= max_rows:
            cur_idx = next(
                (i for i, (ln, _) in enumerate(pinned_bottom) if CURSOR_MARKER in ln),
                None,
            )
            if cur_idx is not None and max_rows >= 3:
                # Keep bottom status line pinned while sliding window so CURSOR_MARKER stays visible!
                win = max_rows - 1
                pool = pinned_bottom[:-1]
                if cur_idx < len(pool):
                    start = max(0, min(cur_idx - win // 2, len(pool) - win))
                    return [*pool[start : start + win], pinned_bottom[-1]]
            return pinned_bottom[-max_rows:]
        budget = max_rows - len(pinned_bottom)
        if len(body_tail) <= budget:
            rendered = [
                self._render_chrome_cached(entry) if isinstance(entry, Text) else entry
                for entry in body_tail
            ]
            return rendered + pinned_bottom
        if budget <= 1:
            return pinned_bottom
        kept = body_tail[-(budget - 1) :]
        hidden = len(body_tail) - len(kept)
        elision = self._render_chrome(
            Text(
                f"{self._glyphs.elision} +{hidden} earlier lines",
                style=resolve_style("muted", no_color=self._no_color),
            )
        )
        rendered_kept = [
            self._render_chrome_cached(entry) if isinstance(entry, Text) else entry
            for entry in kept
        ]
        return [elision, *rendered_kept, *pinned_bottom]

    @staticmethod
    def _append_vertical_move(parts: list[str], row_delta: int) -> None:
        if row_delta < 0:
            parts.append(f"\x1b[{-row_delta}A")
        elif row_delta > 0:
            parts.append(f"\x1b[{row_delta}B")

    def _write_frame(
        self,
        to_commit: Sequence[str],
        tail_lines: Sequence[TailLine],
        *,
        hide_cursor: bool = False,
        force: bool = False,
    ) -> bool:
        geom = (self._last_cols, self._last_rows)
        if (
            not to_commit
            and list(tail_lines) == self._last_tail_lines
            and hide_cursor == self._last_hide_cursor
            and self._last_frame_geometry == geom
            and not force
        ):
            return False

        cols = self._last_cols
        new_specs: list[tuple[str, bool, int]] = []
        total_physical_rows = 0
        marker_target: tuple[int, int] | None = None
        for raw_line, is_chrome in tail_lines:
            line_start_row = total_physical_rows
            line = raw_line
            marker_prefix_cells: int | None = None
            if CURSOR_MARKER in line:
                m_idx = line.index(CURSOR_MARKER)
                marker_prefix_cells = cell_len(strip_ansi(line[:m_idx]))
                line = line.replace(CURSOR_MARKER, "")
            phys = 1 if is_chrome else measure_physical_rows(line, cols, autowrap=True)
            if marker_prefix_cells is not None:
                if is_chrome or cols <= 0:
                    marker_target = (
                        line_start_row,
                        min(marker_prefix_cells, max(0, cols - 1)),
                    )
                else:
                    wrap_row = marker_prefix_cells // cols
                    wrap_col = marker_prefix_cells % cols
                    if wrap_row >= phys:
                        wrap_row = phys - 1
                        wrap_col = cols - 1
                    marker_target = (line_start_row + wrap_row, wrap_col)
            new_specs.append((line, is_chrome, phys))
            total_physical_rows += phys

        old_specs = self._last_rendered_rows
        can_diff = (
            not force
            and not to_commit
            and self._last_frame_geometry == geom
            and 0 < self._tail_line_count <= self._last_rows
            and total_physical_rows <= self._last_rows
            and bool(self._last_tail_lines)
            and len(old_specs) == len(self._last_tail_lines)
            and sum(p for _, _, p in old_specs) == self._tail_line_count
        )
        prefix_count = 0
        prefix_phys_rows = 0
        if can_diff:
            max_prefix = min(len(old_specs), len(new_specs))
            while prefix_count < max_prefix and old_specs[prefix_count] == new_specs[prefix_count]:
                prefix_phys_rows += new_specs[prefix_count][2]
                prefix_count += 1

        parts: list[str] = [BSU]

        if prefix_count > 0:
            if prefix_count == len(new_specs) == len(old_specs):
                # Visual rows are 100% identical; only cursor position or visibility changed.
                cur_phys_row = self._cursor_row_offset
            elif prefix_count == len(new_specs):
                # New tail is a strict prefix of old tail; erase leftover trailing rows.
                self._append_vertical_move(parts, prefix_phys_rows - self._cursor_row_offset)
                parts.append("\r" + ERASE_TO_END)
                cur_phys_row = prefix_phys_rows
            elif prefix_count == len(old_specs):
                # Old tail is unchanged and new rows are appended below it.
                self._append_vertical_move(parts, (prefix_phys_rows - 1) - self._cursor_row_offset)
                parts.append("\r\n" + ERASE_TO_END)
                for rel_idx, (line, is_chrome, _phys) in enumerate(new_specs[prefix_count:]):
                    if rel_idx > 0:
                        parts.append("\n")
                    if is_chrome:
                        parts.append(AUTOWRAP_OFF)
                        parts.append(line)
                        parts.append(AUTOWRAP_ON)
                    else:
                        parts.append(line)
                cur_phys_row = max(0, total_physical_rows - 1)
            else:
                # Skip unchanged leading rows and rewrite from first changed row onward.
                self._append_vertical_move(parts, prefix_phys_rows - self._cursor_row_offset)
                parts.append("\r" + ERASE_TO_END)
                for rel_idx, (line, is_chrome, _phys) in enumerate(new_specs[prefix_count:]):
                    if rel_idx > 0:
                        parts.append("\n")
                    if is_chrome:
                        parts.append(AUTOWRAP_OFF)
                        parts.append(line)
                        parts.append(AUTOWRAP_ON)
                    else:
                        parts.append(line)
                cur_phys_row = max(0, total_physical_rows - 1)
        else:
            # Erase previous mutable tail in place (NEVER CSI 2J!).
            if self._cursor_row_offset > 0:
                parts.append(f"\x1b[{self._cursor_row_offset}A")
            if self._tail_line_count > 0:
                parts.append("\r" + ERASE_TO_END)

            # Permanently commit sealed items with natural soft-wrapping.
            for committed_line in to_commit:
                parts.append(committed_line)
                parts.append("\n")

            # Draw bounded mutable tail below committed scrollback.
            for idx, (line, is_chrome, _phys) in enumerate(new_specs):
                if idx > 0:
                    parts.append("\n")
                if is_chrome:
                    parts.append(AUTOWRAP_OFF)
                    parts.append(line)
                    parts.append(AUTOWRAP_ON)
                else:
                    parts.append(line)
            cur_phys_row = max(0, total_physical_rows - 1)

        bottom_row = max(0, total_physical_rows - 1)
        if marker_target is not None and total_physical_rows > 0:
            target_row, target_col = marker_target
            target_row = max(0, min(target_row, bottom_row))
            self._append_vertical_move(parts, target_row - cur_phys_row)
            parts.append("\r")
            if target_col > 0:
                parts.append(f"\x1b[{target_col}C")
            final_cursor_row = target_row
        else:
            self._append_vertical_move(parts, bottom_row - cur_phys_row)
            final_cursor_row = bottom_row

        if hide_cursor and not self._cursor_hidden:
            parts.append(CURSOR_HIDE)
            self._cursor_hidden = True
        elif not hide_cursor and self._cursor_hidden:
            parts.append(CURSOR_SHOW)
            self._cursor_hidden = False

        parts.append(ESU)

        self._stream.write("".join(parts))
        self._stream.flush()

        self._tail_line_count = total_physical_rows
        self._cursor_row_offset = final_cursor_row
        self._last_tail_lines = list(tail_lines)
        self._last_rendered_rows = new_specs
        self._last_frame_geometry = geom if total_physical_rows > 0 else None
        self._last_hide_cursor = hide_cursor
        return True

    def render(
        self,
        store: SessionActivityStore,
        *,
        startup_lines: Sequence[TailLine | Text] | None = None,
        composer_lines: Sequence[TailLine] | None = None,
        elicitation_lines: Sequence[TailLine] | None = None,
        inspector_lines: Sequence[TailLine] | None = None,
        status_lines: Sequence[TailLine] | None = None,
        hide_cursor: bool = False,
        force: bool = False,
    ) -> bool:
        """Diff ``store`` against committed scrollback and paint one atomic ``?2026h`` frame."""
        self._spinner_tick = current_spinner_tick()
        self._last_store = store
        self._last_startup_lines = list(startup_lines) if startup_lines is not None else None
        self._last_composer_lines = list(composer_lines) if composer_lines is not None else None
        self._last_elicitation_lines = (
            list(elicitation_lines) if elicitation_lines is not None else None
        )
        self._last_inspector_lines = list(inspector_lines) if inspector_lines is not None else None
        self._last_status_lines = list(status_lines) if status_lines is not None else None

        to_commit, active_entries, turn_map, follows_machinery = self._collect_commits_and_active(
            store,
            allow_progressive_prose=True,
        )

        body_tail: list[Text] = []
        shown_tail_headers: set[str] = set()
        for entry in active_entries:
            if isinstance(entry, list):
                rollup_rows = render_minimal_machinery_rollup(
                    entry,
                    cols=self._last_cols,
                    tick=self._spinner_tick,
                    glyphs=self._glyphs,
                    no_color=self._no_color,
                )
                if rollup_rows:
                    if body_tail or self._has_committed_anything:
                        body_tail.append(Text(""))
                    body_tail.extend(rollup_rows)
                continue

            item = entry
            turn_id, turn_obj, turn_agent = self._turn_info_for_item(store, item, turn_map)
            is_cmd_turn = self._is_command_turn(turn_id, turn_obj)
            after_mach = (
                follows_machinery.get(item.item_id, False)
                if self._is_assistant_output_item(item)
                else False
            )
            hdr_key = (
                ""
                if is_cmd_turn
                else (f"{turn_id}:{item.item_id}" if after_mach else (turn_id or ""))
            )
            if (
                hdr_key
                and hdr_key not in self._committed_turn_headers
                and hdr_key not in shown_tail_headers
                and self._is_assistant_output_item(item)
            ):
                hdr_t = render_assistant_turn_header(
                    turn_agent,
                    cols=self._last_cols,
                    model=store.world.model
                    if store.world.model != self._last_header_model
                    else None,
                    after_machinery=after_mach,
                    glyphs=self._glyphs,
                    no_color=self._no_color,
                )
                if hdr_t.plain:
                    if body_tail or self._has_committed_anything:
                        body_tail.append(Text(""))
                    body_tail.append(hdr_t)
                shown_tail_headers.add(hdr_key)

            prose_offset = (
                self._resolve_committed_prose_offset(item.item_id, item.markdown_text)
                if isinstance(item, AssistantProseItem)
                and item.item_id in self._partial_prose_chars
                else 0
            )
            if (
                (body_tail or self._has_committed_anything)
                and isinstance(
                    item,
                    (
                        UserPromptItem,
                        PeerReportItem,
                        SandboxCellItem,
                        ReasoningItem,
                        ToolRowItem,
                        AssistantProseItem,
                        ImageBlockItem,
                    ),
                )
                and not (isinstance(item, AssistantProseItem) and prose_offset > 0)
            ):
                body_tail.append(Text(""))

            if isinstance(item, AssistantProseItem) and prose_offset > 0:
                doc_refs = (
                    extract_markdown_link_refs(
                        item.markdown_text,
                        complete_lines_only=bool(item.streaming and not item.finalized),
                    )
                    if "]:" in item.markdown_text
                    else None
                )
                rem_md = item.markdown_text[prose_offset:].lstrip("\n")
                tail_item = AssistantProseItem(
                    item_id=item.item_id,
                    turn_id=item.turn_id,
                    agent_name=item.agent_name,
                    markdown_text=rem_md,
                    streaming=item.streaming,
                    finalized=item.finalized,
                )
                body_tail.extend(self._format_active_item_tail(tail_item, extra_link_refs=doc_refs))
            else:
                body_tail.extend(self._format_active_item_tail(item))

        effective_body_tail: list[TailLine | Text] = list(body_tail)
        if startup_lines and not effective_body_tail:
            if self._has_committed_anything:
                effective_body_tail.append(Text(""))
            effective_body_tail.extend(startup_lines)

        pinned_bottom: list[TailLine] = []
        has_above_content = bool(effective_body_tail or self._has_committed_anything)
        # Local slash commands start in "sending" too. A picker waiting for
        # input is not a model request; retain the ribbon for actual turns.
        local_sheet = (
            elicitation_lines and store.active_turn is None and store.world.phase == "sending"
        )
        if not composer_lines and not local_sheet:
            ribbon = self._format_phase_ribbon(store)
            if ribbon is not None:
                if has_above_content:
                    pinned_bottom.append(self._render_chrome(Text("")))
                pinned_bottom.append(ribbon)
        queued_rows = self._format_queued_lines(store)
        if queued_rows:
            pinned_bottom.extend(queued_rows)
        if composer_lines:
            if has_above_content and not pinned_bottom:
                pinned_bottom.append(self._render_chrome(Text("")))
            rule_line = self._format_composer_rule(store)
            if strip_ansi(rule_line[0]).strip():
                pinned_bottom.append(rule_line)
        if elicitation_lines:
            pinned_bottom.extend(elicitation_lines)
        if composer_lines:
            pinned_bottom.extend(composer_lines)
        if status_lines:
            pinned_bottom.extend(status_lines)

        if inspector_lines:
            chrome_rows = self._tail_row_budget - len(inspector_lines)
            if len(pinned_bottom) > chrome_rows:
                pinned_bottom = self._cap_tail_lines((), pinned_bottom, max_rows=chrome_rows)
            pinned_bottom = [*inspector_lines, *pinned_bottom]
        tail_lines = self._cap_tail_lines(effective_body_tail, pinned_bottom)
        return self._write_frame(to_commit, tail_lines, hide_cursor=hide_cursor, force=force)

    def sheet_lines(
        self,
        host: SheetHost[Any],
        *,
        reserved_rows: int,
    ) -> list[TailLine]:
        """Project a Live sheet into bounded rows and a hardware cursor."""
        _, rendered = host.layout(
            self.cols,
            self.rows,
            reserved_rows=reserved_rows,
            keyboard_only=True,
            glyphs=self._glyphs,
            no_color=self._no_color,
        )
        out: list[TailLine] = []
        for line_t, has_caret in rendered:
            if has_caret and CARET_SENTINEL in line_t.plain:
                plain = line_t.plain
                idx = plain.find(CARET_SENTINEL)
                left_ansi = render_text_ansi16(line_t[:idx], no_color=self._no_color)
                right_ansi = render_text_ansi16(line_t[idx + 1 :], no_color=self._no_color)
                out.append((f"{left_ansi}{CURSOR_MARKER}{right_ansi}", True))
            else:
                out.append((render_text_ansi16(line_t, no_color=self._no_color), True))
        return out

    def render_sheet(self, lines: list[TailLine]) -> None:
        """Paint a standalone sheet with no header, composer or transcript."""
        if len(lines) > self.rows:
            lines = self._cap_tail_lines([], lines, max_rows=self.rows)
        self._write_frame([], lines, hide_cursor=sheet_cursor_hidden(lines))

    def clear_tail(self) -> None:
        """Erase the mutable tail cleanly inside a synchronized frame (leaving cursor at col 0)."""
        if self._tail_line_count == 0 and not self._last_tail_lines and not self._cursor_hidden:
            return
        self._write_frame([], [], hide_cursor=False, force=True)

    def flush_sealed(self, store: SessionActivityStore) -> None:
        """Commit all newly sealed items and clear the mutable tail so cursor rests at col 0."""
        self._spinner_tick = current_spinner_tick()
        self._last_store = store
        to_commit, _, _, _ = self._collect_commits_and_active(
            store,
            allow_progressive_prose=False,
        )
        if to_commit or self._tail_line_count > 0 or self._last_tail_lines or self._cursor_hidden:
            self._write_frame(to_commit, [], hide_cursor=False, force=True)

    def set_viewport(self, cols: int, rows: int) -> None:
        """Set the dimensions for the next layout without emitting a frame."""
        self._last_cols = max(1, cols)
        self._last_rows = max(2, rows)

    def on_resize(
        self,
        cols: int,
        rows: int,
        *,
        store: SessionActivityStore | None = None,
        startup_lines: Sequence[TailLine | Text] | None = None,
        composer_lines: Sequence[TailLine] | None = None,
        elicitation_lines: Sequence[TailLine] | None = None,
        inspector_lines: Sequence[TailLine] | None = None,
        status_lines: Sequence[TailLine] | None = None,
    ) -> None:
        """Recompute mutable tail geometry for ``(cols, rows)`` and redraw cleanly."""
        self.set_viewport(cols, rows)
        # Retain the distance to the old tail's origin until it is erased. Clamping it
        # to the new height would leave old inspector rows behind after a shrink.
        target_store = store if store is not None else self._last_store
        target_startup = startup_lines if startup_lines is not None else self._last_startup_lines
        target_composer = (
            composer_lines if composer_lines is not None else self._last_composer_lines
        )
        target_elicitation = (
            elicitation_lines if elicitation_lines is not None else self._last_elicitation_lines
        )
        target_inspector = (
            inspector_lines if inspector_lines is not None else self._last_inspector_lines
        )
        target_status = status_lines if status_lines is not None else self._last_status_lines
        if target_store is not None:
            self.render(
                target_store,
                startup_lines=target_startup,
                composer_lines=target_composer,
                elicitation_lines=target_elicitation,
                inspector_lines=target_inspector,
                status_lines=target_status,
                hide_cursor=self._last_hide_cursor,
                force=True,
            )
        elif self._last_tail_lines:
            capped = self._cap_tail_lines(self._last_tail_lines, [])
            self._write_frame([], capped, force=True)
