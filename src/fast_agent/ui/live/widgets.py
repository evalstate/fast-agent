"""Textual 8.2.8 ANSI-16 widgets with zero-chrome selection, inspector, and live composer."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from rich.text import Text
from textual.containers import Horizontal, Vertical, VerticalGroup, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Static, TextArea
from textual.widgets.text_area import Edit

from fast_agent.integrations.hc_children import (
    hc_message_heading,
    is_hc_message,
    unwrap_hc_message,
)
from fast_agent.ui.live.chrome import ChromeStatic, DetailStatic
from fast_agent.ui.live.command_io import LIVE_EXTRA_COMMANDS
from fast_agent.ui.live.draft_tokens import (
    DraftFileAliases,
    draft_token_style_slot,
    format_draft_pill,
    resolve_missing_draft_file_refs,
    scan_draft_tokens,
)
from fast_agent.ui.live.host_services import text_cache_key as _text_cache_key
from fast_agent.ui.live.inspector_view import (
    inference_turns,
    inspector_key_hint,
    selected_turn_index,
    step_inference_turn,
)
from fast_agent.ui.live.json_display import format_json_result
from fast_agent.ui.live.keymap_spec import INSPECTOR_SCROLL_KEYS, INSPECTOR_TAB_KEYS
from fast_agent.ui.live.markdown import (
    _append_inline_md,
    _wrap_cell_text,
    extract_markdown_link_refs,
)
from fast_agent.ui.live.model import (
    AssistantProseItem,
    CopyArtifact,
    ElicitationSheetRequest,
    ImageBlockItem,
    LifecycleNoticeItem,
    PeerReportItem,
    PluginPostTurnItem,
    QueuedInputMessage,
    ReasoningItem,
    SandboxCellItem,
    SandboxChildCall,
    SessionActivityStore,
    SteeringChoice,
    SubagentGroupItem,
    ToolRowItem,
    TranscriptItem,
    TurnReceiptItem,
    TurnRecord,
    UserPromptItem,
    WorldStateSnapshot,
)
from fast_agent.ui.live.output_display import (
    _payload_lines,
    _render_sandbox_result,
    cap_detail_payload,
    render_output_preview,
)
from fast_agent.ui.live.queue_preview import queue_rail_previews
from fast_agent.ui.live.queue_state import busy_input_hint
from fast_agent.ui.live.renderers import (
    _build_live_code_rule,
    _flashing_cursor_visible,
    _render_markdown_prose_text,
    _render_sandbox_batch_line,
    append_streaming_cursor,
    build_expandable_pill,
    format_tool_progress,
    is_minimal_machinery_item,
    notice_message,
    render_assistant_turn_header,
    render_compaction_notice_lines,
    render_composer_rule,
    render_footer_chips_line,
    render_image_caption,
    render_inspector_lines,
    render_item_parts,
    render_minimal_machinery_rollup,
    render_minimal_peer_row,
    render_minimal_rollup_expanded_header,
    render_step_rows,
    render_subagent_group_parts,
    render_tool_diff_parts,
    split_markdown_fences,
    tool_row_body_text,
)
from fast_agent.ui.live.rollup import _decorate_step_rows, render_minimal_disclosure_header
from fast_agent.ui.live.search_display import search_heading, search_sources
from fast_agent.ui.live.sheet_host import layout_frame, should_keep_completion_dir_drill
from fast_agent.ui.live.sheets import _app_consume_suppressed_hc_enter, _app_handle_hc_paste
from fast_agent.ui.live.styles import (
    DisclosureLevel,
    agent_identity_color,
    highlight_code_ansi16,
    highlight_python_ansi16,
    no_color_enabled,
    render_context_gauge,
    resolve_glyph_set,
    resolve_style,
    sanitize_display_text,
    sanitize_rich_text_ansi16,
    truncate_text_cells,
    width_tier,
)
from fast_agent.ui.prompt.completion_adapter import (
    COMPLETION_DRAFT_ROWS,
    CompletionAdapter,
    CompletionCandidate,
    CompletionQuery,
    completion_frame,
)
from fast_agent.ui.prompt.herdr_completion import herdr_reference

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.style import Style
    from textual import events
    from textual.app import ComposeResult
    from textual.geometry import Size
    from textual.timer import Timer
    from textual.widgets.text_area import Document, EditResult

    from fast_agent.config import TerminalImageSettings
    from fast_agent.ui.live.draft_tokens import DraftAliasSnapshot
    from fast_agent.ui.terminal_images.renderer import ImageArtifact

logger = logging.getLogger(__name__)


_AUTO_CALL_ROWS = 40
_EXPANDED_BODY_MAX_LINES = 2000
_EXPANDED_BODY_MAX_CHARS = 256 * 1024
_EXPANDED_PAYLOAD_CACHE_MAX = 16
_EXPANDED_PAYLOAD_CACHE: OrderedDict[tuple[int, int, int, int, int], tuple[str, str, int, int]] = (
    OrderedDict()
)


def _set_display(widget: Widget, show: bool) -> None:
    if widget.display != show:
        widget.display = show


def _cap_expanded_payload(
    text: str,
    *,
    max_lines: int = _EXPANDED_BODY_MAX_LINES,
    max_chars: int = _EXPANDED_BODY_MAX_CHARS,
) -> tuple[str, str, int, int]:
    """Cap expanded tool/sandbox bodies at a generous head+tail display ceiling.

    Returns ``(head_text, tail_text, omitted_lines, omitted_chars)``. When no
    truncation is required, returns ``(text, "", 0, 0)``. Full fidelity remains
    in the store for ``c`` / ``o`` / ``r`` / ``/copy``.
    """
    key = (id(text), len(text), hash(text), max_lines, max_chars)
    cached = _EXPANDED_PAYLOAD_CACHE.get(key)
    if cached is not None:
        _EXPANDED_PAYLOAD_CACHE.move_to_end(key)
        return cached

    if len(text) <= max_chars and text.count("\n") < max_lines:
        result = (text, "", 0, 0)
    else:
        head_lines_cap = max(1, max_lines // 2)
        tail_lines_cap = max(1, max_lines - head_lines_cap)
        head_chars_cap = max(1, max_chars // 2)
        tail_chars_cap = max(1, max_chars - head_chars_cap)

        if len(text) > max_chars:
            raw_head = text[:head_chars_cap]
            raw_tail = text[-tail_chars_cap:]
            h_lines = _payload_lines(raw_head)
            head_text = (
                "\n".join(h_lines[:head_lines_cap]) if len(h_lines) > head_lines_cap else raw_head
            )
            t_lines = _payload_lines(raw_tail)
            tail_text = (
                "\n".join(t_lines[-tail_lines_cap:]) if len(t_lines) > tail_lines_cap else raw_tail
            )
            mid_start = len(head_text)
            mid_end = max(mid_start, len(text) - len(tail_text))
            omitted_lines = text.count("\n", mid_start, mid_end)
            omitted_chars = max(0, mid_end - mid_start)
        else:
            lines = _payload_lines(text)
            head_text = "\n".join(lines[:head_lines_cap])
            tail_text = "\n".join(lines[-tail_lines_cap:])
            omitted_lines = max(0, len(lines) - head_lines_cap - tail_lines_cap)
            omitted_chars = max(0, len(text) - len(head_text) - len(tail_text))
        result = (head_text, tail_text, omitted_lines, omitted_chars)

    _EXPANDED_PAYLOAD_CACHE[key] = result
    if len(_EXPANDED_PAYLOAD_CACHE) > _EXPANDED_PAYLOAD_CACHE_MAX:
        _EXPANDED_PAYLOAD_CACHE.popitem(last=False)
    return result


def _build_expanded_body_text(
    text: str,
    *,
    copy_hint: str,
    style: str | Style = "",
    no_wrap: bool | None = None,
) -> Text:
    head, tail, omitted_lines, omitted_chars = _cap_expanded_payload(text)
    out = Text(head, style=style, no_wrap=no_wrap)
    if omitted_lines > 0 or omitted_chars > 0:
        g = resolve_glyph_set()
        if omitted_lines > 0:
            notice = f"\n  {g.elision} {omitted_lines:,} lines omitted — {copy_hint}\n"
        else:
            notice = f"\n  {g.elision} {omitted_chars:,} chars omitted — {copy_hint}\n"
        out.append(notice, style=resolve_style("muted"))
        if tail:
            out.append(tail, style=style)
    return out


def _widget_ready(widget: Widget, required_selector: str) -> bool:
    """Return True only when ``widget`` is mounted, not pruning, and its composed child exists."""
    if not widget.is_mounted or getattr(widget, "_pruning", False):
        return False
    # IDs here name immediate children. Don't walk a whole call tree or prose
    # segment list just to check whether composition has finished.
    if required_selector.startswith("#"):
        try:
            widget.get_child_by_id(required_selector[1:])
        except NoMatches:
            return False
        return True
    return bool(widget.query(required_selector))


def _fmt_duration(seconds: float | None, *, omit_tiny: bool = False) -> str:
    if seconds is None:
        return ""
    if seconds < 1.0:
        ms = int(round(seconds * 1000))
        if omit_tiny and ms < 5:
            return ""
        return f"{ms}ms"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    mins = int(seconds // 60)
    rem = seconds - mins * 60
    return f"{mins}m{rem:.0f}s"


class CopyArtifactRequested(Message):
    """Posted when a transcript widget or inspector requests copying a pure ``CopyArtifact``."""

    def __init__(self, artifact: CopyArtifact) -> None:
        super().__init__()
        self.artifact = artifact


def _apply_hover_state(
    widget: Any,
    selector: str,
    *,
    hovered: bool,
    sync_state_key: bool = True,
) -> None:
    widget._hovered = hovered
    if _widget_ready(widget, selector):
        widget.query_one(selector, ChromeStatic).update(widget._render_header())
        if sync_state_key:
            widget._last_state_key = widget._state_key()


def _sync_header_focus(
    widget: Any,
    selector: str,
    *,
    focused: bool,
    sync_state_key: bool = True,
) -> None:
    if _widget_ready(widget, selector):
        widget.query_one(selector, ChromeStatic).update(widget._render_header(focused=focused))
        if sync_state_key:
            widget._last_state_key = widget._state_key(focused=focused)


def _handle_expandable_card_key(
    widget: Any,
    event: events.Key,
    *,
    is_open: bool,
    collapse_group_item_id: str | None = None,
) -> bool:
    if event.key in ("enter", "space"):
        widget.toggle_expanded()
        event.prevent_default()
        event.stop()
        return True
    if event.key in ("right", "l"):
        if not is_open or widget.has_result_preview():
            widget.toggle_expanded()
        event.prevent_default()
        event.stop()
        return True
    if event.key in ("left", "h"):
        if is_open:
            widget.fold()
        elif collapse_group_item_id is not None and isinstance(
            widget.parent, TranscriptTurnContainer
        ):
            widget.parent.collapse_minimal_group_for_item(collapse_group_item_id)
        event.prevent_default()
        event.stop()
        return True
    return _handle_transcript_movement(widget, event)


def _handle_transcript_movement(widget: Widget, event: events.Key) -> bool:
    if event.key in ("up", "k", "tab"):
        stepper = getattr(widget.app, "action_step_expandable", None)
        if callable(stepper):
            stepper(-1, wrap=False)
        event.prevent_default()
        event.stop()
        return True
    if event.key in ("down", "j", "shift+tab"):
        stepper = getattr(widget.app, "action_step_expandable", None)
        if callable(stepper):
            stepper(1, wrap=False)
        event.prevent_default()
        event.stop()
        return True
    if event.key == "home":
        edge = getattr(widget.app, "action_focus_expandable_edge", None)
        if callable(edge):
            edge(first=True)
        event.prevent_default()
        event.stop()
        return True
    if event.key == "end":
        edge = getattr(widget.app, "action_focus_expandable_edge", None)
        if callable(edge):
            edge(first=False)
        event.prevent_default()
        event.stop()
        return True
    return False


class ExpandableCard(Widget):
    """Shared base for focusable, hoverable, keyboard-expandable transcript cards."""

    can_focus = True

    DEFAULT_CSS = """
    ExpandableCard:focus {
        border-left: wide ansi_bright_cyan;
        background: ansi_default;
    }
    """

    _header_selector: ClassVar[str] = ""
    _click_toggle_ids: ClassVar[tuple[str, ...] | None] = None
    _sync_state_key_on_chrome_change: ClassVar[bool] = True

    _hovered: bool = False
    _tick: int = 0
    _last_state_key: Any = None
    _last_render_width: int | None = None

    def _effective_width(self) -> int:
        app_w = getattr(self.app.size, "width", 80) if self.is_attached else 80
        return max(24, self.content_region.width or self.size.width or app_w or 80)

    def _set_open_margin(self, opened: bool) -> None:
        # Keep the marker for queries without rematching CSS across every descendant.
        if self.has_class("-open") != opened:
            self.set_class(opened, "-open", update=False)
            self.styles.margin = (0, 0, 1, 0) if opened else None

    def _is_card_open(self) -> bool:
        return False

    def _collapse_group_item_id(self) -> str | None:
        return None

    def _state_key(self, *, focused: bool | None = None) -> Any:
        return None

    def _begin_refresh(self, *, force: bool) -> bool:
        state_key = self._state_key()
        if not force and state_key == self._last_state_key:
            return False
        self._last_state_key = state_key
        # An offscreen card can render at fallback width without receiving Hide.
        # Compare resizes with the last full render, not the last Resize event.
        self._last_render_width = self.size.width
        return True

    def _render_header(self, *, focused: bool | None = None) -> Text:
        return Text()

    def _sync_hover_chrome(self, hovered: bool) -> None:
        if self._header_selector:
            _apply_hover_state(
                self,
                self._header_selector,
                hovered=hovered,
                sync_state_key=self._sync_state_key_on_chrome_change,
            )

    def _sync_focus_chrome(self, focused: bool) -> None:
        if self._header_selector:
            _sync_header_focus(
                self,
                self._header_selector,
                focused=focused,
                sync_state_key=self._sync_state_key_on_chrome_change,
            )

    def refresh_from_item(
        self,
        item: Any,
        *,
        disclosure: DisclosureLevel | None = None,
        force: bool = False,
    ) -> None:
        pass

    def tick_animation(self, tick: int) -> None:
        self._tick = tick

    def toggle_expanded(self) -> None:
        pass

    def has_result_preview(self) -> bool:
        """Whether toggling this open card reveals more of its result."""
        return False

    def fold(self) -> None:
        """Close an open card without promoting a clipped preview."""
        self.toggle_expanded()

    def _handle_card_extra_key(self, event: events.Key) -> None:
        """Hook for subclass-specific keyboard shortcuts (copy, stdout toggle, etc.)."""

    def on_mount(self) -> None:
        item = getattr(self, "item", None)
        if item is not None:
            self.refresh_from_item(item, disclosure=getattr(self, "disclosure", None))

    def on_resize(self, _event: events.Resize) -> None:
        item = getattr(self, "item", None)
        if item is not None and self._last_render_width != self.size.width:
            self.refresh_from_item(item, disclosure=getattr(self, "disclosure", None), force=True)

    def on_enter(self, _event: events.Enter) -> None:
        self._sync_hover_chrome(True)

    def on_leave(self, _event: events.Leave) -> None:
        self._sync_hover_chrome(False)

    def on_focus(self, _event: events.Focus) -> None:
        self._sync_focus_chrome(True)

    def on_blur(self, _event: events.Blur) -> None:
        self._sync_focus_chrome(False)

    def on_click(self, event: events.Click) -> None:
        has_body_fn = getattr(self, "has_expandable_body", None)
        if callable(has_body_fn) and not has_body_fn():
            return
        if self._click_toggle_ids is None or (
            event.widget is self or getattr(event.widget, "id", None) in self._click_toggle_ids
        ):
            self.toggle_expanded()
            event.stop()

    def on_key(self, event: events.Key) -> None:
        if _handle_expandable_card_key(
            self,
            event,
            is_open=self._is_card_open(),
            collapse_group_item_id=self._collapse_group_item_id(),
        ):
            return
        self._handle_card_extra_key(event)


class PayloadStatic(Static):
    """Pure column-0 selectable payload (scripts, code fences, tool outputs, prose)."""

    ALLOW_SELECT = True

    DEFAULT_CSS = """
    PayloadStatic {
        padding: 0;
        margin: 0;
        width: 100%;
        height: auto;
        text-wrap: wrap;
        text-overflow: fold;
        background: ansi_default;
    }
    """


_USER_BLOCKQUOTE_RE = re.compile(r"^\s*(>+)\s?(.*)$")


def _format_user_prompt_body(
    text: str,
    attachments: Sequence[str],
    *,
    no_color: bool = False,
) -> Text:
    g = resolve_glyph_set()
    is_ascii = g.turn_rule == "--"
    quote_bar = "| " if is_ascii else "▎ "
    strong_s = resolve_style("strong", no_color=no_color)
    emph_s = resolve_style("emph", no_color=no_color)
    muted_s = resolve_style("muted", no_color=no_color)
    peer_s = resolve_style("role.peer", no_color=no_color)

    out = Text(no_wrap=False)
    ended_with_fence = False

    if text.strip():
        segments = split_markdown_fences(text, streaming=False)
        for seg_idx, seg in enumerate(segments):
            if seg.kind == "prose":
                prose_text = seg.text
                if seg_idx + 1 < len(segments) and prose_text.endswith("\n"):
                    prose_text = prose_text[:-1]
                lines = prose_text.split("\n")
                for line_idx, line in enumerate(lines):
                    if line_idx > 0 or (seg_idx > 0 and out.plain and not out.plain.endswith("\n")):
                        out.append("\n")
                    m = _USER_BLOCKQUOTE_RE.match(line)
                    if m is not None:
                        out.append(quote_bar, style=muted_s)
                        _append_inline_md(out, m.group(2), no_color=no_color, base_style=emph_s)
                    else:
                        _append_inline_md(out, line, no_color=no_color, base_style=strong_s)
                ended_with_fence = False
            else:
                if out.plain and not out.plain.endswith("\n"):
                    out.append("\n")
                if seg.language:
                    out.append(f"{seg.language}\n", style=muted_s)
                code_body = seg.text.rstrip("\n")
                if code_body:
                    out.append_text(
                        highlight_code_ansi16(
                            code_body,
                            seg.language or "text",
                            no_color=no_color,
                        )
                    )
                ended_with_fence = True

    if attachments:
        icon = "[img]" if is_ascii else "▣"
        chips = "  ".join(f"{icon} {a}" for a in attachments)
        if not text.strip():
            out.append(chips, style=peer_s)
        elif ended_with_fence:
            out.append("\n")
            out.append(chips, style=peer_s)
        else:
            out.append("  ")
            out.append(chips, style=peer_s)

    return out


class UserPromptWidget(Widget):
    """User prompt rendered with non-selectable `▎ ` left border at col 0 + pure selectable payload at col 2."""

    DEFAULT_CSS = """
    UserPromptWidget {
        width: 100%;
        height: auto;
        margin: 1 0 0 0;
        padding: 0;
        background: ansi_default;
    }
    UserPromptWidget .prompt-body {
        width: 100%;
        height: auto;
        padding: 0;
        background: ansi_default;
    }
    UserPromptWidget .prompt-body--rail {
        border-left: wide ansi_bright_blue;
        padding: 0 0 0 1;
    }
    UserPromptWidget .prompt-body--rail-ascii {
        border-left: ascii ansi_bright_blue;
        padding: 0 0 0 1;
    }
    UserPromptWidget .prompt-body--rail-nocolor {
        border-left: wide ansi_default;
        padding: 0 0 0 1;
    }
    UserPromptWidget .prompt-body--rail-ascii-nocolor {
        border-left: ascii ansi_default;
        padding: 0 0 0 1;
    }
    """

    def __init__(self, item: UserPromptItem, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self.item = item

    def compose(self) -> ComposeResult:
        g = resolve_glyph_set()
        if is_hc_message(self.item.text):
            heading = hc_message_heading([self.item.text]) or "hc"
            hdr = build_expandable_pill(heading, expanded=False, interactive=False, glyphs=g)
            body = unwrap_hc_message(self.item.text)
            yield ChromeStatic(hdr, classes="prompt-header")
            yield PayloadStatic(Text(body, style=resolve_style("strong")), classes="prompt-body")
            return

        is_ascii = g.turn_rule == "--"
        is_nc = no_color_enabled()
        rail_cls = (
            "prompt-body--rail-ascii-nocolor"
            if (is_ascii and is_nc)
            else (
                "prompt-body--rail-nocolor"
                if is_nc
                else ("prompt-body--rail-ascii" if is_ascii else "prompt-body--rail")
            )
        )
        body_t = _format_user_prompt_body(
            self.item.text,
            self.item.attachments,
            no_color=is_nc,
        )
        yield PayloadStatic(body_t, classes=f"prompt-body {rail_cls}")

    def refresh_from_item(
        self,
        item: UserPromptItem,
        *,
        disclosure: DisclosureLevel | None = None,
    ) -> None:
        del disclosure
        self.item = item
        if not _widget_ready(self, ".prompt-body"):
            return
        if is_hc_message(self.item.text):
            body = unwrap_hc_message(self.item.text)
            self.query_one(".prompt-body", PayloadStatic).update(
                Text(body, style=resolve_style("strong"))
            )
            return
        body_t = _format_user_prompt_body(
            self.item.text,
            self.item.attachments,
            no_color=no_color_enabled(),
        )
        self.query_one(".prompt-body", PayloadStatic).update(body_t)


def _cap_sandbox_result(text: str) -> tuple[str, str]:
    head, tail, omitted_lines, _ = _cap_expanded_payload(text)
    # At exactly the line cap a final newline can trigger a split with no rows lost.
    if tail and not omitted_lines and len(text) <= _EXPANDED_BODY_MAX_CHARS:
        return text, ""
    return head, tail


def _render_output(
    value: str, *, automatic: bool, copy_hint: str, expand_key: str = "Enter"
) -> tuple[Text, Text, bool]:
    """Render the view only. Copy targets always point to the original payload."""
    glyphs = resolve_glyph_set()
    no_color = no_color_enabled()
    if automatic:
        return render_output_preview(
            value, copy_hint=copy_hint, glyphs=glyphs, no_color=no_color, expand_key=expand_key
        )

    head, tail = _cap_sandbox_result(value)
    label, body = _render_sandbox_result(
        value,
        head,
        tail=tail,
        copy_hint=copy_hint,
        glyphs=glyphs,
        muted=resolve_style("muted", no_color=no_color),
    )
    clipped = len(value) != len(head) + len(tail)
    if not clipped:
        pretty = format_json_result(value, no_color=no_color)
        if pretty is not None:
            body = pretty
    return label, body, clipped


def _sandbox_call_key(call: SandboxChildCall) -> tuple[Any, ...]:
    return (
        call.call_id,
        call.state,
        call.verb,
        call.tool_name,
        call.server_name,
        call.subject,
        call.result_summary,
        call.search,
        call.full_result,
        call.duration_s,
        call.progress_current,
        call.progress_total,
        call.progress_message,
    )


def _sandbox_call_line(
    call: SandboxChildCall,
    *,
    last: bool,
    recovered: bool,
    cols: int,
    number: int | None = None,
    expanded: bool | None = None,
    copy_hint: str = "",
) -> Text:
    g = resolve_glyph_set()
    branch = g.tree_last if last else g.tree_mid
    row = Text()
    row.append(f" {branch} ", style=resolve_style("tree.branch"))
    if expanded is not None:
        arrow = g.expand_open if expanded else g.expand_closed
        row.append(f"{arrow} ", style=resolve_style("focus"))
    if call.state == "failed":
        row.append(f"{g.fail} ", style=resolve_style("muted" if recovered else "state.fail"))
    if number is not None:
        row.append(f"#{number} ", style=resolve_style("muted"))
        name = f"{call.server_name}.{call.tool_name}" if call.server_name else call.tool_name
    else:
        name = call.verb or call.tool_name
    if call.search is not None:
        no_color = no_color_enabled()
        hint = Text(f" · {copy_hint}") if copy_hint else Text()
        available = cols - row.cell_len - hint.cell_len
        row.append_text(search_heading(call.search, cols=available, no_color=no_color))
        row.append_text(hint)
        if number is not None:
            # A numbered call is inside an open cell. Keep its source list in the
            # non-selectable header even before the signature payload is opened.
            for source in search_sources(call.search, cols=cols - 5, no_color=no_color):
                row.append("\n     ")
                row.append_text(source)
        return row
    row.append(name, style=resolve_style("text" if expanded is not None else "strong"))
    if call.subject and call.subject != name:
        subject = call.subject.removeprefix(f"{name} ") if number is not None else call.subject
        row.append(f" {subject}")
    if copy_hint:
        row.append(f" · {copy_hint}", style=resolve_style("text"))
    elif expanded:
        row.append(" · result", style=resolve_style("muted"))
    if not expanded and call.result_summary:
        row.append(f" · {call.result_summary}", style=resolve_style("muted"))
    if call.duration_s is not None and call.duration_s >= 0.1:
        row.append(f" · {_fmt_duration(call.duration_s)}", style=resolve_style("muted"))
    elif call.state in ("queued", "running"):
        progress = format_tool_progress(
            call.progress_current, call.progress_total, call.progress_message
        )
        if progress:
            row.append(f" · {progress}", style=resolve_style("muted"))
    return row


class SandboxChildWidget(ExpandableCard):
    """One inline call. Only a retained result participates in transcript navigation."""

    _click_toggle_ids = ("sbx-child-header",)

    DEFAULT_CSS = """
    SandboxChildWidget {
        height: auto;
        background: ansi_default;
    }
    SandboxChildWidget > .sbx-child-result {
        padding-left: 5;
    }
    """

    def __init__(self, call: SandboxChildCall, number: int) -> None:
        self._header = ChromeStatic(Text(), id="sbx-child-header")
        # Only an open result needs a payload widget.
        self._body: PayloadStatic | None = None
        super().__init__(self._header)
        self.call = call
        self.number = number
        self.expanded = False
        self._rendered_result = ""
        self._copy_hint = ""

    def _is_card_open(self) -> bool:
        return self.expanded

    def has_expandable_body(self) -> bool:
        return self.can_focus

    def sync_call(self, call: SandboxChildCall, *, last: bool, recovered: bool) -> None:
        self.call = call
        key = (_sandbox_call_key(call), last, recovered)
        if key == self._last_state_key:
            return
        self._last_state_key = key
        self._last = last
        self._recovered = recovered
        self.can_focus = call.result_artifact is not None
        self._header.styles.pointer = "pointer" if self.can_focus else "default"
        if not self.can_focus:
            self.expanded = False
            if isinstance(self.parent, SandboxCellWidget) and self.screen.focused is self:
                self.screen.set_focus(self.parent)
        self._refresh_result()

    def toggle_expanded(self) -> None:
        if self.can_focus:
            self.expanded = not self.expanded
            self._refresh_result()
            if self.expanded:
                # Short bottom-anchored transcripts can retain a negative scroll offset.
                # Reclaim that space even when the expanded turn needs no scrollbar.
                self.call_after_refresh(self.scroll_visible, animate=False, force=True)

    def on_resize(self, _event: events.Resize) -> None:
        if self.call.search is not None:
            self._refresh_result()

    def _refresh_result(self) -> None:
        result = self.call.full_result if self.expanded else ""
        if not self.expanded:
            if self._body is not None:
                self._body.remove()
                self._body = None
                self._rendered_result = self._copy_hint = ""
        elif result != self._rendered_result:
            self._rendered_result = result
            _, body, clipped = _render_output(
                result, automatic=False, copy_hint="c copy full result"
            )
            self._copy_hint = "c copy full result" if clipped else ""
            if self._body is None:
                # A rapid reopen can overlap the previous payload's removal.
                self._body = PayloadStatic(body, classes="sbx-child-result")
                self.mount(self._body)
            else:
                self._body.update(body)
        self._header.update(
            _sandbox_call_line(
                self.call,
                last=self._last,
                recovered=self._recovered,
                cols=self._effective_width(),
                number=self.number,
                expanded=self.expanded if self.can_focus else None,
                copy_hint=self._copy_hint,
            )
        )

    def on_key(self, event: events.Key) -> None:
        if event.key in ("left", "h") and not self.expanded:
            if isinstance(self.parent, SandboxCellWidget):
                self.parent.focus()
            event.prevent_default()
            event.stop()

    def _handle_card_extra_key(self, event: events.Key) -> None:
        if event.key == "c":
            if artifact := self.call.result_artifact:
                self.post_message(CopyArtifactRequested(artifact))
            event.stop()
        elif event.key in ("s", "o", "r"):
            # Do not bubble parent-only shortcuts out of a focused result.
            event.stop()


class SandboxStdoutWidget(ExpandableCard):
    """Printed output is a sibling of the nested calls, not part of the last result."""

    _click_toggle_ids = ("sbx-stdout-lbl",)

    DEFAULT_CSS = """
    SandboxStdoutWidget {
        height: auto;
        background: ansi_default;
    }
    SandboxStdoutWidget > #sbx-stdout {
        padding-left: 5;
    }
    """

    def __init__(self, cell: SandboxCellWidget) -> None:
        self._cell = cell
        self.label = ChromeStatic(
            Text(), id="sbx-stdout-lbl", classes="sandbox-output-label multiline-chrome"
        )
        self.body = PayloadStatic(Text(), id="sbx-stdout", classes="sandbox-stdout")
        super().__init__(self.label, self.body)
        self.can_focus = False

    def sync_visibility(self) -> None:
        self.can_focus = self.label.display and self._cell.item.state != "executing"
        self.label.styles.pointer = "pointer" if self.can_focus else "default"
        if not self.can_focus and self.screen.focused is self:
            self.screen.set_focus(self._cell)
        _set_display(self, self.label.display)

    def has_expandable_body(self) -> bool:
        return self.can_focus

    def _is_card_open(self) -> bool:
        return self.body.display

    def has_result_preview(self) -> bool:
        return self._cell.has_stdout_preview()

    def toggle_expanded(self) -> None:
        self._cell.toggle_stdout()

    def fold(self) -> None:
        self._cell.toggle_stdout(fold=True)

    def on_key(self, event: events.Key) -> None:
        if event.key in ("left", "h") and not self._is_card_open():
            self._cell.focus()
            event.prevent_default()
            event.stop()

    def _handle_card_extra_key(self, event: events.Key) -> None:
        if event.key in ("c", "o"):
            self._cell.copy_stdout()
            event.stop()
        elif event.key == "s":
            self.toggle_expanded()
            event.stop()
        elif event.key == "r":
            event.stop()


class _SandboxBody:
    """One mount's widgets, including branches not yet composed by Textual.

    Keep references here rather than in the persistent cell's selector cache.
    """

    def __init__(self, cell: SandboxCellWidget) -> None:
        self.code = PayloadStatic(Text(), id="sbx-code", classes="sandbox-code step-body")
        self.elision = ChromeStatic(
            Text(), id="sbx-code-elision", classes="sandbox-elision step-body"
        )
        self.tail = PayloadStatic(Text(), id="sbx-code-tail", classes="sandbox-code-tail step-body")
        self.literals = ChromeStatic(Text(), classes="step-body multiline-chrome")
        self.rows: list[SandboxChildWidget] = []
        self.calls = ChromeStatic(Text(), id="sbx-calls", classes="sandbox-calls step-body")
        self.stdout = SandboxStdoutWidget(cell)
        self.result_label = ChromeStatic(
            Text(), id="sbx-result-lbl", classes="sandbox-output-label step-body multiline-chrome"
        )
        self.result = PayloadStatic(Text(), id="sbx-result", classes="sandbox-result step-body")
        self.error_label = ChromeStatic(
            Text(), id="sbx-error-lbl", classes="sandbox-output-label step-body"
        )
        self.error = PayloadStatic(Text(), id="sbx-error", classes="sandbox-error step-body")
        self.seal = ChromeStatic(Text(), id="sbx-seal", classes="sandbox-seal step-body")

    def widgets(self) -> tuple[Widget, ...]:
        return (
            self.code,
            self.elision,
            self.tail,
            self.literals,
            *self.rows,
            self.calls,
            self.stdout,
            self.result_label,
            self.result,
            self.error_label,
            self.error,
            self.seal,
        )


class SandboxCellWidget(ExpandableCard):
    """Interactive first-class PTC ``exec_sandbox`` cell with zero-chrome script selection."""

    _header_selector = "#sbx-header"
    _sync_state_key_on_chrome_change = False
    _click_toggle_ids = ("sbx-header", "sbx-seal")

    DEFAULT_CSS = """
    SandboxCellWidget {
        width: 100%;
        height: auto;
        margin: 0;
        padding: 0;
        background: ansi_default;
    }
    SandboxCellWidget > .sandbox-header {
        pointer: pointer;
    }
    SandboxCellWidget > #sbx-calls.-preview,
    SandboxCellWidget > #sbx-result-lbl.-preview {
        pointer: pointer;
    }
    SandboxCellWidget .step-body {
        padding: 0 0 0 1;
    }
    SandboxCellWidget.-step-nested .step-body {
        padding: 0 0 0 2;
    }
    """

    def __init__(
        self,
        item: SandboxCellItem,
        *,
        disclosure: DisclosureLevel = "calm",
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self.item = item
        self.disclosure: DisclosureLevel = disclosure
        self._tick = 0
        self._hovered = False
        self._fold_override: bool | None = None
        self._body: _SandboxBody | None = None
        self._removing_body = False
        self._calls_preview = False
        self._stdout_expanded: bool = False
        self._stdout_folded_by_user: bool = False
        self._result_preview = False
        self._stdout_preview = False
        self._last_state_key: tuple[Any, ...] | None = None

    @property
    def _depth(self) -> int:
        return 1 if self.has_class("-step-nested") else 0

    def has_expandable_body(self) -> bool:
        item = self.item
        return bool(
            item.code.strip()
            or item.literal_rows
            or item.calls
            or item.batches
            or item.stdout_text.strip()
            or item.return_text
            or item.return_preview
            or item.error_traceback
            or item.error_headline
        )

    def compose(self) -> ComposeResult:
        yield ChromeStatic(
            self._render_header(), id="sbx-header", classes="sandbox-header multiline-chrome"
        )
        if not self._is_collapsed():
            self._body = _SandboxBody(self)
            yield from self._body.widgets()

    def _release_body(self) -> None:
        # Keep the header and its focus/navigation identity, not a hidden
        # tree of code, calls and output. The item owns all of the data.
        self._calls_preview = self._result_preview = self._stdout_preview = False
        if self._body is None:
            return
        if self.has_focus_within and not self.has_focus:
            self.screen.set_focus(self)
        self._removing_body = True
        removal = self.remove_children(self._body.widgets())
        self._body = None

        async def finish_removal() -> None:
            # A second F3 or Enter can reopen the cell before Textual has
            # freed the old children's IDs. Render the latest state only.
            await removal
            self._removing_body = False
            if not self._is_collapsed():
                self.refresh_from_item(self.item, force=True)

        self.call_next(finish_removal)

    def _is_card_open(self) -> bool:
        return self._is_visually_open()

    def has_result_preview(self) -> bool:
        return self._result_preview or self._calls_preview

    def has_stdout_preview(self) -> bool:
        return self._stdout_preview

    def _collapse_group_item_id(self) -> str | None:
        return self.item.item_id

    @staticmethod
    def _stdout_is_compact(stdout_clean: str, stdout_lines: list[str], cols: int) -> bool:
        max_line = max(40, min(120, cols - 4))
        return (
            bool(stdout_lines)
            and len(stdout_lines) <= 3
            and len(stdout_clean) <= 240
            and all(len(ln) <= max_line for ln in stdout_lines)
        )

    _cap_detail_payload = staticmethod(cap_detail_payload)

    def _has_calm_elision(self) -> bool:
        cols = max(24, self.size.width or 80)
        code_lines = self.item.code.rstrip("\n").splitlines() if self.item.code.strip() else []
        stdout_clean = self.item.stdout_text.rstrip("\n")
        stdout_lines = stdout_clean.splitlines() if stdout_clean.strip() else []
        return (
            len(code_lines) > 12
            or bool(self.item.calls)
            or bool(self.item.return_text or self.item.return_preview)
            or (
                bool(stdout_lines) and not self._stdout_is_compact(stdout_clean, stdout_lines, cols)
            )
        )

    def _is_collapsed(self) -> bool:
        if self._fold_override is not None:
            return self._fold_override
        if self.item.expanded and self.item.auto_expanded_reason == "user":
            return False
        return self.disclosure == "minimal" or (
            isinstance(self.parent, TranscriptTurnContainer)
            and self.parent.sandbox_previews is not None
            and self.item.item_id not in self.parent.sandbox_previews
        )

    def _is_expanded(self) -> bool:
        if self._is_collapsed():
            return False
        return self.item.expanded or self.disclosure == "detail"

    def _is_visually_open(self) -> bool:
        if self._is_collapsed():
            return False
        if self._is_expanded() or self.item.state in ("streaming_code", "executing"):
            return True
        return not self._has_calm_elision()

    def _is_stdout_open(self) -> bool:
        if self._stdout_folded_by_user:
            return False
        if self._stdout_expanded:
            return True
        return self.disclosure == "detail"

    def _state_key(self, *, focused: bool | None = None) -> tuple[Any, ...]:
        item = self.item
        cols = max(24, self.size.width or 80)
        return (
            self.disclosure,
            self._is_collapsed(),
            self._stdout_expanded,
            self._stdout_folded_by_user,
            cols,
            item.state,
            item.expanded,
            item.auto_expanded_reason,
            item.retry_of_cell_number,
            tuple(item.stored_keys[:3]),
            item.duration_s,
            id(item.code),
            len(item.code),
            hash(item.code),
            item.literal_rows,
            id(item.stdout_text),
            len(item.stdout_text),
            hash(item.stdout_text),
            item.return_preview,
            item.return_text,
            item.error_headline,
            id(item.error_traceback) if item.error_traceback else 0,
            len(item.error_traceback) if item.error_traceback else 0,
            tuple((id(c), _sandbox_call_key(c)) for c in item.calls),
            tuple(
                (
                    b.batch_index,
                    len(b.calls),
                    b.completed_count,
                    b.failed_count,
                    b.running_count,
                    tuple(b.varying_values),
                    b.varying_key,
                )
                for b in item.batches
            ),
            self._depth,
        )

    def refresh_from_item(
        self,
        item: SandboxCellItem,
        *,
        disclosure: DisclosureLevel | None = None,
        force: bool = False,
    ) -> None:
        self.item = item
        if disclosure is not None and disclosure != self.disclosure:
            self.disclosure = disclosure
            self._fold_override = None
            if disclosure == "minimal" and self.item.auto_expanded_reason == "user":
                self.item.expanded = False
                self.item.auto_expanded_reason = None
        if not _widget_ready(self, "#sbx-header"):
            return
        if not self._begin_refresh(force=force):
            return

        g = resolve_glyph_set()
        collapsed = self._is_collapsed()
        expanded = self._is_expanded()
        self._set_open_margin(not collapsed and self.has_expandable_body())

        self.get_child_by_id("sbx-header", ChromeStatic).update(self._render_header())
        if self._removing_body:
            return
        if collapsed:
            self._release_body()
            return
        if self._body is None:
            self._body = _SandboxBody(self)
            self.mount(*self._body.widgets())
        body = self._body

        # Script: visible in calm mode (<=12 lines full; >12 lines head 8 + elision + tail 3)
        code_widget = body.code
        elision_widget = body.elision
        tail_widget = body.tail
        code_raw = item.code.rstrip("\n")
        if code_raw.strip():
            code_lines = code_raw.splitlines()
            if expanded or len(code_lines) <= 12 or item.state == "streaming_code":
                code_t = highlight_python_ansi16(code_raw)
                if item.state == "streaming_code":
                    append_streaming_cursor(code_t, glyphs=g, no_color=False)
                code_widget.update(code_t)
                _set_display(code_widget, True)
                _set_display(elision_widget, False)
                _set_display(tail_widget, False)
            else:
                head_text = "\n".join(code_lines[:8])
                tail_text = "\n".join(code_lines[-3:])
                omitted = len(code_lines) - 11
                code_widget.update(highlight_python_ansi16(head_text))
                _set_display(code_widget, True)
                elision_widget.update(
                    Text(f" {g.elision} +{omitted} lines", style=resolve_style("muted"))
                )
                _set_display(elision_widget, True)
                tail_widget.update(highlight_python_ansi16(tail_text))
                _set_display(tail_widget, True)
        else:
            _set_display(code_widget, False)
            _set_display(elision_widget, False)
            _set_display(tail_widget, False)

        _set_display(body.literals, bool(item.literal_rows))
        if item.literal_rows:
            body.literals.update(Text("\n".join(item.literal_rows), style=resolve_style("muted")))

        # Distinct output payloads (stdout / return / error) — computed first so child call
        # tree branches know whether a closing `╰─ stdout` branch follows underneath.
        cols = max(24, self.size.width or 80)
        stdout = body.stdout
        stdout_lbl = stdout.label
        stdout_w = stdout.body
        stdout_clean = item.stdout_text.rstrip("\n")
        stdout_lines = stdout_clean.splitlines() if stdout_clean.strip() else []

        def _stdout_branch_header(label_text: str, *, chevron: str | None = None) -> Text:
            hdr = Text()
            hdr.append(f" {g.tree_last} ", style=resolve_style("tree.branch"))
            if chevron is not None:
                hdr.append(f"{chevron} ", style=resolve_style("role.peer"))
            hdr.append(label_text, style=resolve_style("muted"))
            return hdr

        self._stdout_preview = False
        if stdout_lines:
            word = "line" if len(stdout_lines) == 1 else "lines"
            if item.state == "executing":
                tail_slice = [
                    truncate_text_cells(Text(ln), max(20, cols - 4)).plain
                    for ln in stdout_lines[-6:]
                ]
                stdout_lbl.update(_stdout_branch_header(f"stdout · {len(stdout_lines)} {word}"))
                stdout_w.update(Text("\n".join(tail_slice), no_wrap=False))
                _set_display(stdout_lbl, True)
                _set_display(stdout_w, True)
            elif self._is_stdout_open():
                hint = "o copy full stdout"
                _, stdout_body, clipped = _render_output(
                    stdout_clean,
                    automatic=not self._stdout_expanded,
                    copy_hint=hint,
                    expand_key="s",
                )
                self._stdout_preview = clipped and not self._stdout_expanded
                label_text = f"stdout · {len(stdout_lines)} {word}"
                if clipped:
                    label_text += " · s expand" if self._stdout_preview else ""
                    label_text += f" · {hint}"
                stdout_lbl.update(_stdout_branch_header(label_text, chevron=g.expand_open))
                stdout_w.update(stdout_body)
                _set_display(stdout_lbl, True)
                _set_display(stdout_w, True)
            elif expanded or item.state == "failed" or not item.return_preview:
                first_out = next((ln.strip() for ln in stdout_lines if ln.strip()), "")
                row_out = _stdout_branch_header(
                    f"stdout · {len(stdout_lines)} {word}",
                    chevron=g.expand_closed,
                )
                if first_out:
                    row_out.append(" · ", style=resolve_style("muted"))
                    row_out.append(first_out, style=resolve_style("text"))
                stdout_lbl.update(truncate_text_cells(row_out, max(20, cols - 4)))
                _set_display(stdout_lbl, True)
                _set_display(stdout_w, False)
            else:
                _set_display(stdout_lbl, False)
                _set_display(stdout_w, False)
        else:
            _set_display(stdout_lbl, False)
            _set_display(stdout_w, False)

        stdout.sync_visibility()

        # Child calls / folded batches (uses `╰─` on final row unless `╰─ stdout` follows below)
        calls_widget = body.calls
        # Bound automatic disclosure, including while a large batch is streaming.
        # Explicit expansion still makes every retained result navigable.
        self._calls_preview = (
            expanded and item.auto_expanded_reason != "user" and len(item.calls) > _AUTO_CALL_ROWS
        )
        calls_widget.set_class(self._calls_preview, "-preview")
        calls = item.calls[:_AUTO_CALL_ROWS] if self._calls_preview else item.calls
        inspect_calls = expanded and any(call.has_result for call in calls)
        self._sync_child_rows(
            calls if inspect_calls else [],
            body=body,
            following=stdout.display or self._calls_preview,
        )
        show_calls = not inspect_calls or self._calls_preview
        calls_text = (
            self._render_calls(has_following_branch=bool(stdout_lbl.display))
            if show_calls
            else Text()
        )
        if show_calls and calls_text.plain:
            calls_widget.update(calls_text)
            _set_display(calls_widget, True)
        else:
            _set_display(calls_widget, False)

        result_lbl = body.result_label
        result_w = body.result
        self._result_preview = False
        if expanded and item.return_text:
            automatic = item.auto_expanded_reason != "user"
            label, result_body, clipped = _render_output(
                item.return_text, automatic=automatic, copy_hint="r copy full result"
            )
            self._result_preview = automatic and clipped
            result_lbl.set_class(self._result_preview, "-preview")
            result_lbl.update(label)
            result_w.update(result_body)
            _set_display(result_lbl, True)
            _set_display(result_w, True)
        else:
            _set_display(result_lbl, False)
            _set_display(result_w, False)

        error_lbl = body.error_label
        error_w = body.error
        err_text = (item.error_traceback or item.error_headline or "").rstrip()
        is_redundant_tool_tb = (
            self.disclosure == "calm"
            and item.auto_expanded_reason == "failure"
            and bool(item.error_headline)
            and err_text.count('File "') <= 1
            and "<python-input-" in err_text
        )
        if err_text and not is_redundant_tool_tb:
            error_lbl.update(Text(" error", style=resolve_style("state.fail")))
            error_w.update(
                _build_expanded_body_text(
                    err_text,
                    copy_hint="/copy for full error" if item.error_traceback else "error clipped",
                    style=resolve_style("state.fail"),
                    no_wrap=False,
                )
            )
            _set_display(error_lbl, True)
            _set_display(error_w, True)
        else:
            _set_display(error_lbl, False)
            _set_display(error_w, False)

        # Crisp bottom seal line (hidden when collapsed so closed sandbox is 1 step row)
        seal_w = body.seal
        seal_text = self._render_seal()
        if seal_text.plain:
            seal_w.update(seal_text)
            _set_display(seal_w, True)
        else:
            _set_display(seal_w, False)

    def _render_header(self, *, focused: bool | None = None) -> Text:
        cols = max(24, self.size.width or 80)
        is_focused = self.has_focus if focused is None else focused
        rows = render_step_rows(
            self.item,
            cols=cols,
            depth=self._depth,
            detail=self.disclosure,
            open_=self._is_visually_open(),
            child_rows_visible=not self._is_collapsed(),
            interactive=True,
            active=bool(self._hovered or is_focused),
            focused=is_focused,
            tick=self._tick,
            no_color=False,
        )
        return Text("\n").join(rows)

    def _render_seal(self) -> Text:
        item = self.item
        if item.state in ("streaming_code", "executing", "waiting_human"):
            return Text()
        g = resolve_glyph_set()
        seal = Text()
        if item.state == "failed":
            seal.append("failed", style=resolve_style("state.fail"))
            if item.duration_s is not None:
                dur = _fmt_duration(item.duration_s)
                if dur:
                    seal.append(f" {dur}", style=resolve_style("muted"))
            if item.error_headline:
                seal.append(f" · {item.error_headline}", style=resolve_style("state.fail"))
            return seal
        if item.state == "cancelled":
            seal.append("interrupted", style=resolve_style("muted"))
            return seal
        has_stat = False

        def _append_seg(seg_text: str, *, style_slot: str = "muted") -> None:
            nonlocal has_stat
            prefix = " · " if has_stat else ""
            seal.append(f"{prefix}{seg_text}", style=resolve_style(style_slot))
            has_stat = True

        if item.duration_s is not None:
            dur = _fmt_duration(item.duration_s, omit_tiny=True)
            if dur:
                _append_seg(dur)
        if item.call_count:
            call_word = "call" if item.call_count == 1 else "calls"
            _append_seg(f"{item.call_count} {call_word}")
            if item.failed_call_count:
                _append_seg(f"{item.failed_call_count} recovered")
        if item.return_preview:
            preview = item.return_preview.splitlines()[0].strip()[:48]
            ret_arrow = "->" if g.turn_rule == "--" else "→"
            prefix = f" · {ret_arrow} " if has_stat else f"{ret_arrow} "
            seal.append(prefix, style=resolve_style("muted"))
            seal.append(preview, style=resolve_style("text"))
            has_stat = True
        stdout_lines = (
            item.stdout_text.rstrip("\n").splitlines() if item.stdout_text.strip() else []
        )
        if stdout_lines:
            word = "line" if len(stdout_lines) == 1 else "lines"
            _append_seg(f"printed {len(stdout_lines)} {word}")
        return seal

    def _sync_child_rows(
        self, calls: list[SandboxChildCall], *, body: _SandboxBody, following: bool
    ) -> None:
        if not calls and not body.rows:
            return
        # Calls append in invocation order; progress and completion mutate them in place.
        # Keep already-mounted rows (including open siblings) on each incremental sync.
        rows = body.rows
        keep = min(len(rows), len(calls))
        for i in range(keep):
            if rows[i].call.call_id != calls[i].call_id:
                keep = i
                break
        if stale := rows[keep:]:
            if self.screen.focused in stale:
                self.screen.set_focus(self)
            self.remove_children(stale)
            del rows[keep:]
        for i, call in enumerate(calls):
            if i >= keep:
                rows.append(SandboxChildWidget(call, i + 1))
            rows[i].sync_call(
                call,
                last=i == len(calls) - 1 and not following,
                recovered=self.item.state == "completed",
            )
        if len(rows) > keep:
            self.mount(*rows[keep:], before=body.calls)

    def _render_calls(self, *, has_following_branch: bool = False) -> Text:
        g = resolve_glyph_set()
        cols = max(20, self.size.width or 80)
        if self.item.batches and not self._is_expanded():
            out = Text()
            n_batches = len(self.item.batches)
            for idx, batch in enumerate(self.item.batches):
                if idx > 0:
                    out.append("\n")
                is_last_batch = (idx == n_batches - 1) and not has_following_branch
                # Reserve step-body padding so Textual doesn't clip a fitted outcome.
                search = batch.calls[-1].search
                out.append_text(
                    _render_sandbox_batch_line(
                        batch,
                        cols=cols - 1 - self._depth if search else cols,
                        glyphs=g,
                        tick=self._tick,
                        no_color=no_color_enabled() if search else False,
                        is_last=is_last_batch,
                        cell_completed=(self.item.state == "completed"),
                    )
                )
            return out

        if not self.item.calls:
            return Text()
        tier = width_tier(cols)
        out = Text()
        expanded = self._is_expanded()
        max_rows = len(self.item.calls) if expanded else (4 if tier in ("xs", "s") else 12)
        if self._calls_preview:
            max_rows = _AUTO_CALL_ROWS
        # When there are interactive rows this static block is just the overflow hint.
        calls = [] if self._body and self._body.rows else self.item.calls[:max_rows]
        for idx, call in enumerate(calls):
            if idx > 0:
                out.append("\n")
            row = _sandbox_call_line(
                call,
                last=idx == len(self.item.calls) - 1 and not has_following_branch,
                recovered=self.item.state == "completed",
                cols=cols - 1 - self._depth,
                number=idx + 1 if expanded else None,
            )
            out.append_text(row if call.search else truncate_text_cells(row, max(20, cols - 1)))
        if len(self.item.calls) > max_rows:
            if calls:
                out.append("\n")
            hint = " · Enter on sandbox to expand" if self._calls_preview else ""
            out.append(
                f" {g.elision} {len(self.item.calls) - max_rows} more calls{hint}",
                style=resolve_style("muted"),
            )
        return out

    def tick_animation(self, tick: int) -> None:
        self._tick = tick
        if not _widget_ready(self, "#sbx-header"):
            return
        if self.item.state in ("streaming_code", "executing"):
            self.get_child_by_id("sbx-header", ChromeStatic).update(self._render_header())
            body = self._body
            if body is None:
                return
            calls_widget = body.calls
            if calls_widget.display:
                calls_widget.update(
                    self._render_calls(has_following_branch=body.stdout.label.display)
                )
            if self.item.state == "streaming_code" and self.item.code.strip():
                g = resolve_glyph_set()
                code_t = highlight_python_ansi16(self.item.code.rstrip("\n"))
                append_streaming_cursor(code_t, glyphs=g, no_color=False)
                body.code.update(code_t)

    def _reveal_output(self, name: Literal["stdout", "result"]) -> None:
        # The screen runs this callback after layout, even if a transcript
        # replacement or window eviction has since pruned the originating cell.
        if not self.is_attached or self._body is None:
            return
        # The code or another payload can be taller than the whole viewport.
        if name == "stdout":
            label, body = self._body.stdout.label, self._body.stdout.body
        else:
            label, body = self._body.result_label, self._body.result
        if body.display and not (
            self.screen.can_view_entire(label) and self.screen.can_view_partial(body)
        ):
            label.scroll_visible(animate=False, top=True, force=True)

    def copy_stdout(self) -> None:
        content = self.item.stdout_text
        if content.strip():
            self.post_message(
                CopyArtifactRequested(
                    CopyArtifact(
                        item_id=f"{self.item.item_id}:stdout",
                        kind="output",
                        label=f"sandbox {self.item.cell_number} stdout",
                        content=content,
                    )
                )
            )

    def toggle_stdout(self, *, fold: bool = False) -> None:
        if not self.item.stdout_text.strip():
            return
        collapsed = self._is_collapsed()
        if collapsed:
            # Reopen the body even outside the preview budget. In Detailed,
            # keep the automatic limits on calls and the separate result.
            self._fold_override = False
            if self.disclosure != "detail":
                self.item.expanded = True
                self.item.auto_expanded_reason = "user"
        if self.item.state != "executing":
            self._stdout_expanded = not fold and (
                collapsed or not self._is_stdout_open() or self.has_stdout_preview()
            )
            self._stdout_folded_by_user = not self._stdout_expanded
        self.refresh_from_item(self.item)
        if self._stdout_expanded or collapsed:
            # Queue behind finish_removal so the refresh lays out the new body.
            self.call_next(self.call_after_refresh, self._reveal_output, "stdout")

    def fold(self) -> None:
        self.item.expanded = False
        self.item.auto_expanded_reason = None
        self._fold_override = True
        self._stdout_expanded = False
        self._stdout_folded_by_user = False
        self.refresh_from_item(self.item)

    def toggle_expanded(self) -> None:
        reveal_result = self._result_preview
        if self._is_card_open() and not self.has_result_preview():
            self.fold()
            return
        self._fold_override = None
        self.item.expanded = True
        self.item.auto_expanded_reason = "user"
        self.refresh_from_item(self.item)
        if reveal_result:
            self.call_next(self.call_after_refresh, self._reveal_output, "result")
        else:
            self.call_next(self.call_after_refresh, self.scroll_visible, animate=False, force=True)

    def on_click(self, event: events.Click) -> None:
        # Textual also dispatches to ExpandableCard.on_click for the header/seal.
        target = getattr(event.widget, "id", None)
        if (target == "sbx-result-lbl" and self._result_preview) or (
            target == "sbx-calls" and self._calls_preview
        ):
            self.toggle_expanded()
            event.stop()

    def on_key(self, event: events.Key) -> None:
        if event.key in ("right", "l") and self._body and not self.has_result_preview():
            for row in self._body.rows:
                if row.can_focus:
                    row.focus()
                    event.prevent_default()
                    event.stop()
                    break

    def _handle_card_extra_key(self, event: events.Key) -> None:
        if event.key == "s":
            self.toggle_stdout()
            event.stop()
        elif event.key == "c":
            content = self.item.code
            if content.strip():
                self.post_message(
                    CopyArtifactRequested(
                        CopyArtifact(
                            item_id=self.item.item_id,
                            kind="script",
                            label=f"sandbox {self.item.cell_number} script",
                            content=content,
                            language="python",
                        )
                    )
                )
            event.stop()
        elif event.key == "o":
            self.copy_stdout()
            event.stop()
        elif event.key == "r":
            if artifact := self.item.result_artifact:
                self.post_message(CopyArtifactRequested(artifact))
            event.stop()


class ToolRowWidget(ExpandableCard):
    """Standalone non-PTC MCP/local tool call row with collapsible pure payload."""

    _header_selector = "#tool-header"
    _click_toggle_ids = ("tool-header",)

    DEFAULT_CSS = """
    ToolRowWidget {
        width: 100%;
        height: auto;
        margin: 0;
        padding: 0;
        background: ansi_default;
    }
    ToolRowWidget > .tool-header {
        pointer: pointer;
    }
    ToolRowWidget .step-body {
        padding: 0 0 0 1;
    }
    ToolRowWidget.-step-nested .step-body {
        padding: 0 0 0 2;
    }
    """

    def __init__(
        self,
        item: ToolRowItem,
        *,
        disclosure: DisclosureLevel = "calm",
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self.item = item
        self.disclosure: DisclosureLevel = disclosure
        self._tick = 0
        self._hovered = False
        self._fold_override: bool | None = None
        self._result_clipped = False
        self._last_state_key: tuple[Any, ...] | None = None
        self._last_body_key: tuple[Any, ...] | None = None

    @property
    def _depth(self) -> int:
        return 1 if self.has_class("-step-nested") else 0

    def has_expandable_body(self) -> bool:
        item = self.item
        return bool(
            (item.file_edit is not None and bool(item.file_edit.diff_lines))
            or tool_row_body_text(item)
        )

    def _body_cols(self) -> int:
        return max(24, (self.size.width or 80) - (5 if self._depth else 3))

    def _body_key(self, *, focused: bool | None = None) -> tuple[Any, ...]:
        item = self.item
        is_focused = self.has_focus if focused is None else focused
        return (
            self.disclosure,
            item.state,
            id(item.error_text) if item.error_text else 0,
            len(item.error_text) if item.error_text else 0,
            hash(item.error_text) if item.error_text else 0,
            id(item.result_text),
            len(item.result_text),
            hash(item.result_text),
            item.file_edit,
            item.anchor_line,
            item.expanded,
            is_focused if item.file_edit is not None else False,
            self._body_cols() if item.file_edit is not None else None,
        )

    def _state_key(self, *, focused: bool | None = None) -> tuple[Any, ...]:
        item = self.item
        cols = max(24, self.size.width or 80)
        is_focused = self.has_focus if focused is None else focused
        return (
            self.disclosure,
            self._depth,
            cols,
            item.state,
            item.verb,
            item.tool_name,
            item.subject,
            tuple(item.grouped_subjects),
            item.server_name,
            item.result_summary,
            item.result_preview,
            item.search,
            item.file_edit,
            item.anchor_line,
            item.duration_s,
            item.progress_current,
            item.progress_total,
            item.progress_message,
            item.expanded,
            self._fold_override,
            bool(item.error_text),
            id(item.error_text) if item.error_text else 0,
            len(item.error_text) if item.error_text else 0,
            hash(item.error_text) if item.error_text else 0,
            id(item.result_text),
            len(item.result_text),
            hash(item.result_text),
            item.skybridge_uri,
            item.skybridge_title,
            self._show_body(),
            self._hovered,
            is_focused,
            self._tick if item.state == "running" else 0,
        )

    def compose(self) -> ComposeResult:
        has_body = self.has_expandable_body()
        if self._show_body() and has_body:
            body_text = self._render_body()
            self._last_body_key = self._body_key()
        else:
            body_text = Text()
            self._last_body_key = None
        self._last_state_key = self._state_key()
        yield ChromeStatic(
            self._render_header(), id="tool-header", classes="tool-header multiline-chrome"
        )
        yield PayloadStatic(body_text, id="tool-body", classes="tool-body step-body")

    def _is_card_open(self) -> bool:
        return self._show_body()

    def _auto_preview(self) -> bool:
        return not self.item.expanded and self.item.state != "failed"

    def has_result_preview(self) -> bool:
        return self._result_clipped and self._show_body() and self._auto_preview()

    def _result_hint(self) -> str:
        if self.has_result_preview():
            return "Enter expand · c copy full result"
        return "c copy full result"

    def _collapse_group_item_id(self) -> str | None:
        return self.item.item_id

    def on_mount(self) -> None:
        self._sync_visibility()

    def refresh_from_item(
        self,
        item: ToolRowItem,
        *,
        disclosure: DisclosureLevel | None = None,
        force: bool = False,
    ) -> None:
        self.item = item
        if disclosure is not None:
            self.disclosure = disclosure
        if not _widget_ready(self, "#tool-header"):
            return
        if not self._begin_refresh(force=force):
            return
        has_body = self.has_expandable_body()
        want_body = bool(self._show_body() and has_body)
        self._set_open_margin(want_body)
        body_widget = self.query_one("#tool-body", PayloadStatic)
        if want_body:
            body_key = self._body_key()
            if force or body_key != self._last_body_key:
                body_widget.update(self._render_body())
                self._last_body_key = body_key
        else:
            self._last_body_key = None
            self._result_clipped = False
        self.query_one("#tool-header", ChromeStatic).update(self._render_header())
        _set_display(body_widget, want_body)

    def _show_body(self) -> bool:
        if self._fold_override is not None:
            return self._fold_override
        has_diff = self.item.file_edit is not None and bool(self.item.file_edit.diff_lines)
        return (
            self.item.expanded
            or self.disclosure == "detail"
            or (self.disclosure == "calm" and (self.item.state == "failed" or has_diff))
        )

    def _sync_visibility(self) -> None:
        want_body = bool(self._show_body() and self.has_expandable_body())
        self._set_open_margin(want_body)
        _set_display(self.query_one("#tool-body", PayloadStatic), want_body)

    def _render_header(self, *, focused: bool | None = None) -> Text:
        cols = max(24, self.size.width or 80)
        is_focused = self.has_focus if focused is None else focused
        rows = render_step_rows(
            self.item,
            cols=cols,
            depth=self._depth,
            detail=self.disclosure,
            open_=self._show_body(),
            interactive=True,
            active=bool(self._hovered or is_focused),
            focused=is_focused,
            tick=self._tick,
            no_color=False,
        )
        if self._show_body() and self._result_clipped:
            rows.append(Text(f"  {self._result_hint()}", style=resolve_style("muted")))
        return Text("\n").join(rows)

    def tick_animation(self, tick: int) -> None:
        self._tick = tick
        if self.item.state == "running" and _widget_ready(self, "#tool-header"):
            self.query_one("#tool-header", ChromeStatic).update(self._render_header())
            self._last_state_key = self._state_key()

    def _render_body(self, *, focused: bool | None = None) -> Text:
        cols = self._body_cols()
        is_focused = self.has_focus if focused is None else focused
        if self.item.file_edit is not None and self.item.file_edit.diff_lines:
            self._result_clipped = False
            chunks: list[Text] = []
            if self.item.state == "failed" and self.item.error_text:
                chunks.append(
                    _build_expanded_body_text(
                        self.item.error_text.rstrip(),
                        copy_hint="c copies full",
                        style=resolve_style("state.fail"),
                    )
                )
            diff_parts = render_tool_diff_parts(
                self.item,
                cols=cols,
                detail=self.disclosure,
                no_color=False,
                interactive=True,
                focused=is_focused,
                indent=0,
            )
            for p in diff_parts:
                chunks.append(p.text)
            return Text("\n").join(chunks)
        clean = tool_row_body_text(self.item).rstrip()
        _, body, self._result_clipped = _render_output(
            clean, automatic=self._auto_preview(), copy_hint="c copy full result"
        )
        if self.item.state == "failed":
            body.style = resolve_style("state.fail")
        return body

    def toggle_expanded(self) -> None:
        if not self.has_expandable_body():
            return
        if self._show_body() and not self.has_result_preview():
            self.fold()
            return
        self._fold_override = True
        self.item.expanded = True
        self.refresh_from_item(self.item, force=True)
        self.call_after_refresh(self.scroll_visible, animate=False, force=True)

    def fold(self) -> None:
        self._fold_override = False
        self.item.expanded = False
        self.refresh_from_item(self.item, force=True)

    def _sync_focus_chrome(self, focused: bool) -> None:
        if _widget_ready(self, "#tool-header"):
            self.query_one("#tool-header", ChromeStatic).update(
                self._render_header(focused=focused)
            )
            if (
                self._show_body()
                and self.item.file_edit is not None
                and _widget_ready(self, "#tool-body")
            ):
                self.query_one("#tool-body", PayloadStatic).update(
                    self._render_body(focused=focused)
                )
                self._last_body_key = self._body_key(focused=focused)
            self._last_state_key = self._state_key(focused=focused)

    def _handle_card_extra_key(self, event: events.Key) -> None:
        if event.key == "c":
            if self.item.file_edit is not None and (
                self.item.file_edit.full_patch or self.item.file_edit.diff_lines
            ):
                self.post_message(
                    CopyArtifactRequested(
                        CopyArtifact(
                            item_id=f"{self.item.item_id}:patch",
                            kind="patch",
                            label=f"patch {self.item.subject}".strip(),
                            content=self.item.file_edit.full_patch
                            or "\n".join(self.item.file_edit.diff_lines),
                            language="diff",
                        )
                    )
                )
            else:
                content = self.item.result_text or self.item.error_text or ""
                if content.strip():
                    self.post_message(
                        CopyArtifactRequested(
                            CopyArtifact(
                                item_id=self.item.item_id,
                                kind="output",
                                label=f"{self.item.verb} {self.item.subject}".strip(),
                                content=content,
                            )
                        )
                    )
            event.stop()


class ReasoningWidget(ExpandableCard):
    """Collapsible reasoning block with dark-inverse pill, hover/focus highlight, and zero doubling."""

    _header_selector = "#thought-header"
    _click_toggle_ids = ("thought-header",)

    DEFAULT_CSS = """
    ReasoningWidget {
        width: 100%;
        height: auto;
        margin: 0;
        padding: 0;
        background: ansi_default;
    }
    ReasoningWidget > .thought-header {
        pointer: pointer;
    }
    ReasoningWidget .step-body {
        padding: 0 0 0 1;
    }
    ReasoningWidget.-step-nested .step-body {
        padding: 0 0 0 2;
    }
    """

    def __init__(
        self,
        item: ReasoningItem,
        *,
        disclosure: DisclosureLevel = "calm",
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self.item = item
        self.disclosure: DisclosureLevel = disclosure
        self._tick = 0
        self._hovered = False
        self._last_state_key: tuple[Any, ...] | None = None

    @property
    def _depth(self) -> int:
        return 1 if self.has_class("-step-nested") else 0

    def has_expandable_body(self) -> bool:
        return bool(self.item.text.strip())

    def _state_key(self, *, focused: bool | None = None) -> tuple[Any, ...]:
        item = self.item
        cols = max(24, self.content_region.width or self.size.width or 80)
        show_body = self._show_body()
        is_focused = self.has_focus if focused is None else focused
        return (
            self.disclosure,
            self._depth,
            cols,
            id(item.text),
            len(item.text),
            hash(item.text),
            item.summary_line,
            item.streaming,
            item.expanded,
            item.duration_s,
            item.token_count,
            show_body,
            self._hovered,
            is_focused,
            self._tick if item.streaming else 0,
            _flashing_cursor_visible() if item.streaming else False,
        )

    def compose(self) -> ComposeResult:
        yield ChromeStatic(
            self._render_header(), id="thought-header", classes="thought-header multiline-chrome"
        )
        body_text = (
            self._render_body() if (self._show_body() and self.item.text.strip()) else Text()
        )
        self._last_state_key = self._state_key()
        yield PayloadStatic(body_text, id="thought-body", classes="thought-body step-body")

    def _is_card_open(self) -> bool:
        return self.item.expanded

    def _collapse_group_item_id(self) -> str | None:
        return self.item.item_id

    def on_mount(self) -> None:
        self._sync_visibility()

    def refresh_from_item(
        self,
        item: ReasoningItem,
        *,
        disclosure: DisclosureLevel | None = None,
        force: bool = False,
    ) -> None:
        self.item = item
        if disclosure is not None:
            self.disclosure = disclosure
        if not _widget_ready(self, "#thought-header"):
            return
        if not self._begin_refresh(force=force):
            return
        self.query_one("#thought-header", ChromeStatic).update(self._render_header())
        if self._show_body():
            self.query_one("#thought-body", PayloadStatic).update(self._render_body())
        self._sync_visibility()

    def _show_body(self) -> bool:
        return self.item.expanded or self.disclosure == "detail"

    def _sync_visibility(self) -> None:
        want_body = bool(self._show_body() and self.item.text.strip())
        self._set_open_margin(want_body)
        _set_display(self.query_one("#thought-body", PayloadStatic), want_body)

    def _render_header(self, *, focused: bool | None = None) -> Text:
        cols = max(24, self.content_region.width or self.size.width or 80)
        is_focused = self.has_focus if focused is None else focused
        rows = render_step_rows(
            self.item,
            cols=cols,
            depth=self._depth,
            detail=self.disclosure,
            open_=self._show_body(),
            interactive=True,
            active=bool(self._hovered or is_focused),
            focused=is_focused,
            tick=self._tick,
            no_color=False,
        )
        return Text("\n").join(rows)

    def _render_body(self) -> Text:
        cols = max(24, self.content_region.width or self.size.width or 80)
        body = _render_markdown_prose_text(self.item.text.rstrip(), cols=cols, no_color=False)
        body.stylize(resolve_style("muted"))
        if self.item.streaming:
            append_streaming_cursor(body, glyphs=resolve_glyph_set(), no_color=False)
        return body

    def tick_animation(self, tick: int) -> None:
        self._tick = tick
        if self.item.streaming and _widget_ready(self, "#thought-header"):
            self.query_one("#thought-header", ChromeStatic).update(self._render_header())
            if self._show_body():
                self.query_one("#thought-body", PayloadStatic).update(self._render_body())
            self._last_state_key = self._state_key()

    def toggle_expanded(self) -> None:
        if not self.item.text.strip():
            return
        self.item.expanded = not self.item.expanded
        self.refresh_from_item(self.item)

    def _handle_card_extra_key(self, event: events.Key) -> None:
        if event.key == "c":
            if self.item.text.strip():
                self.post_message(
                    CopyArtifactRequested(
                        CopyArtifact(
                            item_id=self.item.item_id,
                            kind="prose",
                            label="reasoning",
                            content=self.item.text,
                        )
                    )
                )
            event.stop()


class AssistantProseWidget(Widget):
    """Assistant prose & fenced code blocks with zero-chrome selection on every block."""

    can_focus = True
    FOCUS_ON_CLICK = False  # Mouse selection must not enter keyboard navigation.

    DEFAULT_CSS = """
    AssistantProseWidget {
        width: 100%;
        height: auto;
        margin: 1 0 0 0;
        padding: 0;
        background: ansi_default;
    }
    AssistantProseWidget.has-answer-lead {
        margin: 0;
    }
    AssistantProseWidget > #prose-segments {
        width: 100%;
        height: auto;
        background: ansi_default;
    }
    """

    def __init__(
        self, item: AssistantProseItem, *, subdued: bool = False, id: str | None = None
    ) -> None:
        super().__init__(id=id)
        self.item = item
        self._subdued: bool = subdued
        self._hosted_steps: set[str] = set()
        self._last_state_key: tuple[Any, ...] | None = None
        self._segment_sig: list[tuple[str, str]] = []
        self._segment_keys: list[tuple[Any, ...]] = []
        self._segment_widgets: list[Static] = []
        self._segment_render_cache: dict[tuple[Any, ...], Text] = {}

    def allow_focus(self) -> bool:
        return self.item.has_response and not (
            isinstance(self.parent, TranscriptTurnContainer) and self.parent.turn.is_command_turn
        )

    def on_key(self, event: events.Key) -> None:
        if event.key == "c":
            if response := self.item.response_artifact:
                self.post_message(CopyArtifactRequested(response))
            event.prevent_default()
            event.stop()
            return
        _handle_transcript_movement(self, event)

    def set_prose_context(self, subdued: bool, hosted_steps: set[str]) -> None:
        if self._subdued != subdued or self._hosted_steps != hosted_steps:
            self._subdued = subdued
            self._hosted_steps = hosted_steps
            self.refresh_from_item(self.item, force=True)

    def _build_rendered_segments_with_keys(
        self,
        item: AssistantProseItem,
        *,
        cols: int,
        cursor_on: bool,
    ) -> list[tuple[str, str, Text, tuple[Any, ...]]]:
        g = resolve_glyph_set()
        no_color = no_color_enabled()
        glyph_id = id(g)
        old_cache: dict[tuple[Any, ...], Text] | None = getattr(self, "_segment_render_cache", None)
        if old_cache is None:
            old_cache = {}
        new_cache: dict[tuple[Any, ...], Text] = {}

        if item.rich_text is not None:
            rich_key: tuple[Any, ...] = (
                "prose",
                "rich",
                _text_cache_key(item.rich_text),
                cols,
                self._subdued,
                False,
                False,
                no_color,
                glyph_id,
            )
            rich_t = old_cache.get(rich_key)
            if rich_t is None:
                rich_t = sanitize_rich_text_ansi16(item.rich_text, no_color=False)
                if self._subdued:
                    rich_t.stylize(resolve_style("muted"))
            new_cache[rich_key] = rich_t
            out_rich: list[tuple[str, str, Text, tuple[Any, ...]]] = [
                ("prose", "rich", rich_t, rich_key)
            ]
            if item.footer_chips:
                chips = tuple(item.footer_chips)
                chips_key: tuple[Any, ...] = (
                    "footer_chips",
                    "",
                    chips,
                    cols,
                    self._subdued,
                    False,
                    False,
                    no_color,
                    glyph_id,
                )
                chips_t = old_cache.get(chips_key)
                if chips_t is None:
                    chips_t = render_footer_chips_line(
                        item.footer_chips, cols=cols, glyphs=g, no_color=False
                    )
                new_cache[chips_key] = chips_t
                out_rich.append(("footer_chips", "", chips_t, chips_key))
            self._segment_render_cache = new_cache
            return out_rich

        raw = item.markdown_text or item.plain_text
        is_streaming = bool(item.streaming and not item.finalized)
        md_segments = split_markdown_fences(raw, streaming=is_streaming)
        if not md_segments and (raw or is_streaming):
            md_segments = split_markdown_fences(raw or " ", streaming=is_streaming)

        doc_refs = (
            extract_markdown_link_refs(raw, complete_lines_only=is_streaming)
            if len(md_segments) > 1 and "]:" in raw
            else None
        )
        refs_key = tuple(sorted(doc_refs.items())) if doc_refs else ()

        segments: list[tuple[str, str, str]] = []
        if not md_segments:
            segments.append(("prose", "", ""))
        else:
            for seg in md_segments:
                if seg.kind == "prose":
                    segments.append(("prose", "", seg.text))
                else:
                    rule_label = (
                        f"{seg.language} · {seg.title}"
                        if seg.language and seg.title
                        else (seg.language or seg.title)
                    )
                    if rule_label:
                        segments.append(("fence_hdr", rule_label, ""))
                    segments.append(("fence_code", seg.language, seg.text))

        rendered: list[tuple[str, str, Text, tuple[Any, ...]]] = []
        last_idx = len(segments) - 1
        for idx, (kind, lang, body) in enumerate(segments):
            is_streaming_last = is_streaming and idx == last_idx
            seg_cursor = cursor_on if is_streaming_last else False
            seg_key: tuple[Any, ...] = (
                kind,
                lang,
                body,
                cols,
                self._subdued,
                is_streaming_last,
                seg_cursor,
                no_color,
                glyph_id,
                refs_key if kind == "prose" else (),
            )
            cached_t = old_cache.get(seg_key)
            if cached_t is not None:
                if (
                    kind == "prose"
                    and len(segments) > 1
                    and not cached_t.plain
                    and "]:" in body
                    and not (is_streaming_last and not rendered)
                ):
                    continue
                new_cache[seg_key] = cached_t
                rendered.append((kind, lang, cached_t, seg_key))
                continue

            if kind == "prose":
                t = _render_markdown_prose_text(
                    body,
                    cols=cols,
                    no_color=False,
                    streaming=is_streaming_last,
                    extra_link_refs=doc_refs,
                )
                if (
                    len(segments) > 1
                    and not t.plain
                    and "]:" in body
                    and not (is_streaming_last and not rendered)
                ):
                    new_cache[seg_key] = t
                    continue
                if self._subdued:
                    t.stylize(resolve_style("muted"))
                if is_streaming_last:
                    append_streaming_cursor(t, glyphs=g, no_color=False, visible=seg_cursor)
            elif kind == "fence_hdr":
                t = _build_live_code_rule(lang, cols=cols, glyphs=g, no_color=False)
            else:
                t = highlight_code_ansi16(body, lang or None)
                if is_streaming_last:
                    append_streaming_cursor(t, glyphs=g, no_color=False, visible=seg_cursor)
            new_cache[seg_key] = t
            rendered.append((kind, lang, t, seg_key))

        # Minimal mode already shows provider tools in the step rollup.
        chips = tuple(c for c in item.footer_chips if c.partition(" ")[0] not in self._hosted_steps)
        if chips and not is_streaming:
            chips_key = (
                "footer_chips",
                "",
                chips,
                cols,
                self._subdued,
                False,
                False,
                no_color,
                glyph_id,
            )
            chips_t = old_cache.get(chips_key)
            if chips_t is None:
                chips_t = render_footer_chips_line(chips, cols=cols, glyphs=g, no_color=False)
            new_cache[chips_key] = chips_t
            rendered.append(("footer_chips", "", chips_t, chips_key))

        self._segment_render_cache = new_cache
        return rendered

    def _build_rendered_segments(
        self,
        item: AssistantProseItem,
        *,
        cols: int,
        cursor_on: bool,
    ) -> list[tuple[str, str, Text]]:
        return [
            (kind, lang, text_obj)
            for kind, lang, text_obj, _ in self._build_rendered_segments_with_keys(
                item, cols=cols, cursor_on=cursor_on
            )
        ]

    def _effective_cols(self) -> int:
        if self.content_region.width:
            return max(24, self.content_region.width)
        if self.size.width:
            return max(24, self.size.width)
        if self.is_attached:
            with suppress(Exception):
                scroll = self.app.query_one("#transcript-scroll")
                if scroll.content_region.width:
                    return max(24, scroll.content_region.width)
            if self.app.size.width:
                return max(24, self.app.size.width - 1)
        return 80

    @staticmethod
    def _make_segment_widget(kind: str, text_obj: Text) -> Static:
        return (
            ChromeStatic(text_obj)
            if kind in ("fence_hdr", "footer_chips")
            else PayloadStatic(text_obj)
        )

    def compose(self) -> ComposeResult:
        cols = self._effective_cols()
        is_streaming = bool(self.item.streaming and not self.item.finalized)
        cursor_on = _flashing_cursor_visible() if is_streaming else False
        raw = self.item.markdown_text or self.item.plain_text
        rich_sig = _text_cache_key(self.item.rich_text) if self.item.rich_text is not None else None
        self._last_state_key = (
            raw,
            rich_sig,
            is_streaming,
            cursor_on,
            cols,
            self._subdued,
            tuple(self.item.footer_chips),
        )
        rendered = self._build_rendered_segments_with_keys(
            self.item, cols=cols, cursor_on=cursor_on
        )
        self._segment_sig = [(kind, lang) for kind, lang, _, _ in rendered]
        self._segment_keys = [seg_key for _, _, _, seg_key in rendered]
        self._segment_widgets = []
        with VerticalGroup(id="prose-segments"):
            for kind, _, text_obj, _ in rendered:
                w = self._make_segment_widget(kind, text_obj)
                self._segment_widgets.append(w)
                yield w

    def on_mount(self) -> None:
        self.refresh_from_item(self.item)

    def on_resize(self, _event: events.Resize) -> None:
        self.refresh_from_item(self.item, force=True)
        self.refresh(layout=True)

    def tick_animation(self, _tick: int) -> None:
        if self.is_mounted and self.item.streaming and not self.item.finalized:
            self.refresh_from_item(self.item)

    def refresh_from_item(
        self,
        item: AssistantProseItem,
        *,
        disclosure: DisclosureLevel | None = None,
        force: bool = False,
    ) -> None:
        del disclosure
        self.item = item
        raw = item.markdown_text or item.plain_text
        if not _widget_ready(self, "#prose-segments"):
            return
        cols = self._effective_cols()
        is_streaming = bool(item.streaming and not item.finalized)
        cursor_on = _flashing_cursor_visible() if is_streaming else False
        rich_sig = _text_cache_key(item.rich_text) if item.rich_text is not None else None
        state_key = (
            raw,
            rich_sig,
            is_streaming,
            cursor_on,
            cols,
            self._subdued,
            tuple(item.footer_chips),
        )
        if not force and state_key == self._last_state_key:
            return
        self._last_state_key = state_key

        rendered = self._build_rendered_segments_with_keys(item, cols=cols, cursor_on=cursor_on)
        new_sig = [(kind, lang) for kind, lang, _, _ in rendered]
        new_keys = [seg_key for _, _, _, seg_key in rendered]
        container = self.query_one("#prose-segments", VerticalGroup)

        existing_valid = len(self._segment_widgets) == len(self._segment_sig) and all(
            w.parent is container and not getattr(w, "_pruning", False)
            for w in self._segment_widgets
        )
        if existing_valid and new_sig == self._segment_sig:
            prev_keys = self._segment_keys
            for idx, (widget, (_, _, text_obj, seg_key)) in enumerate(
                zip(self._segment_widgets, rendered, strict=True)
            ):
                if not force and idx < len(prev_keys) and prev_keys[idx] == seg_key:
                    continue
                widget.update(text_obj)
            self._segment_keys = new_keys
            return

        if (
            existing_valid
            and self._segment_sig
            and len(new_sig) > len(self._segment_sig)
            and new_sig[: len(self._segment_sig)] == self._segment_sig
        ):
            prev_len = len(self._segment_sig)
            prev_keys = self._segment_keys
            for idx in range(prev_len):
                _, _, text_obj, seg_key = rendered[idx]
                if not force and idx < len(prev_keys) and prev_keys[idx] == seg_key:
                    continue
                self._segment_widgets[idx].update(text_obj)
            added_widgets = [
                self._make_segment_widget(kind, text_obj)
                for kind, _, text_obj, _ in rendered[prev_len:]
            ]
            container.mount(*added_widgets)
            self._segment_sig = new_sig
            self._segment_keys = new_keys
            self._segment_widgets.extend(added_widgets)
            return

        container.remove_children()
        new_widgets = [
            self._make_segment_widget(kind, text_obj) for kind, _, text_obj, _ in rendered
        ]
        if new_widgets:
            container.mount(*new_widgets)
        self._segment_sig = new_sig
        self._segment_keys = new_keys
        self._segment_widgets = new_widgets


class SourcesWidget(ExpandableCard):
    """Disclosure for a sealed source list, leaving inline citations in the answer."""

    _header_selector = "#sources-header"
    _click_toggle_ids = ("sources-header",)

    DEFAULT_CSS = """
    SourcesWidget {
        height: auto;
        margin-top: 1;
    }
    SourcesWidget > #sources-header {
        pointer: pointer;
    }
    """

    def __init__(
        self, item: AssistantProseItem, *, disclosure: DisclosureLevel, id: str | None = None
    ) -> None:
        super().__init__(id=id)
        self.item = item
        self.disclosure = disclosure

    def _is_card_open(self) -> bool:
        return self.item.expanded

    def refresh_from_item(
        self,
        item: AssistantProseItem,
        *,
        disclosure: DisclosureLevel | None = None,
        force: bool = False,
    ) -> None:
        if not force and self.disclosure == disclosure:
            return
        if disclosure is not None:
            self.disclosure = disclosure
        if _widget_ready(self, self._header_selector):
            self._last_render_width = self.size.width
            self.query_one(self._header_selector, ChromeStatic).update(self._render_header())

    def _render_header(self, *, focused: bool | None = None) -> Text:
        label = f"Sources ({self.item.source_count})"
        is_focused = self.has_focus if focused is None else focused
        active = self._hovered or is_focused
        if self.disclosure == "minimal":
            return render_minimal_disclosure_header(
                label,
                cols=self._effective_width(),
                expanded=self.item.expanded,
                active=active,
                focused=is_focused,
                glyphs=resolve_glyph_set(),
                no_color=no_color_enabled(),
            )
        return build_expandable_pill(
            label, expanded=self.item.expanded, active=active, no_color=no_color_enabled()
        )

    def compose(self) -> ComposeResult:
        yield ChromeStatic(self._render_header(), id="sources-header")
        # Replace the plain heading, keeping the numbered rows and their link spans.
        text = self.item.rich_text
        assert text is not None
        body = PayloadStatic(text[text.plain.index("\n") + 1 :], id="sources-body")
        body.display = self.item.expanded
        yield body

    def toggle_expanded(self) -> None:
        self.item.expanded = not self.item.expanded
        self.query_one("#sources-header", ChromeStatic).update(self._render_header())
        self.query_one("#sources-body", PayloadStatic).display = self.item.expanded
        if self.item.expanded:
            self.scroll_visible(animate=False)

    def _handle_card_extra_key(self, event: events.Key) -> None:
        if event.key == "c":
            self.post_message(
                CopyArtifactRequested(
                    CopyArtifact(
                        item_id=self.item.item_id,
                        kind="prose",
                        label="sources",
                        content=self.item.plain_text,
                    )
                )
            )
            event.stop()


class PeerCardWidget(ExpandableCard):
    """Structured ``<hc from="X">`` peer message card."""

    _header_selector = "#peer-header"
    _click_toggle_ids = ("peer-header",)
    _sync_state_key_on_chrome_change = False

    DEFAULT_CSS = """
    PeerCardWidget {
        width: 100%;
        height: auto;
        margin: 1 0 0 0;
        padding: 0;
        background: ansi_default;
    }
    PeerCardWidget > .peer-header {
        pointer: pointer;
    }
    """

    def __init__(
        self,
        item: PeerReportItem,
        *,
        disclosure: DisclosureLevel = "minimal",
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self.item = item
        self.disclosure: DisclosureLevel = disclosure
        self._hovered = False

    def _is_card_open(self) -> bool:
        return self.item.expanded

    def compose(self) -> ComposeResult:
        yield ChromeStatic(self._render_header(), id="peer-header", classes="peer-header")
        body_w = PayloadStatic(self._render_body(), id="peer-body", classes="peer-body")
        body_w.display = self.disclosure != "minimal" or self.item.expanded
        yield body_w
        elision_w = ChromeStatic(Text(), id="peer-elision", classes="peer-elision")
        elision_w.display = False
        yield elision_w

    def refresh_from_item(
        self,
        item: PeerReportItem,
        *,
        disclosure: DisclosureLevel | None = None,
        force: bool = False,
    ) -> None:
        self.item = item
        if disclosure is not None:
            self.disclosure = disclosure
        if not _widget_ready(self, "#peer-header"):
            return
        self._last_render_width = self.size.width
        header = self.query_one("#peer-header", ChromeStatic)
        body_w = self.query_one("#peer-body", PayloadStatic)
        elision = self.query_one("#peer-elision", ChromeStatic)
        header.update(self._render_header())
        if self.disclosure == "minimal":
            if self.item.expanded:
                body_w.update(self._render_body())
                body_w.display = True
            else:
                body_w.display = False
            elision.display = False
            return
        g = resolve_glyph_set()
        body_w.update(self._render_body())
        body_w.display = True
        lines = self.item.body.strip().splitlines()
        if not self.item.expanded and len(lines) > 6:
            elision.update(
                Text(f"{g.elision} (+{len(lines) - 6} lines)", style=resolve_style("muted"))
            )
            elision.display = True
        else:
            elision.display = False

    def _render_header(self, *, focused: bool | None = None) -> Text:
        g = resolve_glyph_set()
        is_focused = self.has_focus if focused is None else focused
        active = bool(self._hovered or is_focused)
        if self.disclosure == "minimal":
            return render_minimal_peer_row(
                self.item,
                cols=self._effective_width(),
                expanded=self.item.expanded,
                active=active,
                focused=is_focused,
                glyphs=g,
                no_color=False,
            )
        lines = self.item.body.strip().splitlines()
        return build_expandable_pill(
            f"hc · {self.item.sender}",
            expanded=self.item.expanded,
            active=active,
            interactive=len(lines) > 6,
            glyphs=g,
        )

    def _render_body(self) -> Text:
        body = self.item.body.strip()
        if self.disclosure != "minimal" and not self.item.expanded:
            lines = body.splitlines()
            if len(lines) > 6:
                body = "\n".join(lines[:6])
        return Text(body)

    def toggle_expanded(self) -> None:
        self.item.expanded = not self.item.expanded
        self.refresh_from_item(self.item)

    def _handle_card_extra_key(self, event: events.Key) -> None:
        if event.key == "c":
            if self.item.body.strip():
                self.post_message(
                    CopyArtifactRequested(
                        CopyArtifact(
                            item_id=self.item.item_id,
                            kind="peer",
                            label=f"peer {self.item.sender}",
                            content=self.item.body,
                        )
                    )
                )
            event.stop()


class LifecycleWhisperWidget(ExpandableCard):
    """Step-aligned notice with optional compaction details or an MCP event payload."""

    _header_selector = "#whisper-header"
    _click_toggle_ids = ("whisper-header",)

    DEFAULT_CSS = """
    LifecycleWhisperWidget {
        width: 100%;
        height: auto;
        margin: 0;
        padding: 0;
        background: ansi_default;
    }
    LifecycleWhisperWidget:focus {
        border-left: none;
    }
    LifecycleWhisperWidget.-open {
        margin: 0 0 1 0;
    }
    LifecycleWhisperWidget.-after-block {
        margin: 1 0 0 0;
    }
    LifecycleWhisperWidget.-after-block.-open {
        margin: 1 0 1 0;
    }
    LifecycleWhisperWidget.-expandable > .whisper-header {
        pointer: pointer;
    }
    LifecycleWhisperWidget .step-body {
        padding: 0 0 0 1;
    }
    LifecycleWhisperWidget.-step-nested .step-body {
        padding: 0 0 0 2;
    }
    """

    def __init__(
        self,
        item: LifecycleNoticeItem,
        *,
        disclosure: DisclosureLevel = "calm",
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self.item = item
        self.disclosure: DisclosureLevel = disclosure
        self._hovered = False
        self._last_state_key: tuple[Any, ...] | None = None
        self.can_focus = self.has_expandable_body()

    @property
    def _depth(self) -> int:
        return 1 if self.has_class("-step-nested") else 0

    def _summary_text(self) -> str:
        delta = self.item.compaction
        if delta is None or not delta.summary_text:
            return ""
        return sanitize_display_text(delta.summary_text, preserve_newlines=True).strip()

    def _archive_text(self) -> str:
        delta = self.item.compaction
        if delta is None or not delta.archive_file:
            return ""
        return sanitize_display_text(delta.archive_file, preserve_newlines=False).strip()

    def _has_event_payload(self) -> bool:
        compact = self.item.compact_message
        return compact is not None and compact != self.item.message

    def has_expandable_body(self) -> bool:
        return bool(self._has_event_payload() or self._summary_text() or self._archive_text())

    def _show_body(self) -> bool:
        if self.item.expanded is None:
            return self.disclosure == "detail" and self._has_event_payload()
        return self.item.expanded and self.has_expandable_body()

    def _is_card_open(self) -> bool:
        return self._show_body()

    def _collapse_group_item_id(self) -> str | None:
        return self.item.item_id

    def _state_key(self, *, focused: bool | None = None) -> tuple[Any, ...]:
        cols = max(24, self.content_region.width or self.size.width or 80)
        is_focused = self.has_focus if focused is None else focused
        delta = self.item.compaction
        return (
            self.disclosure,
            self._depth,
            cols,
            self.item.kind,
            self.item.message,
            self.item.compact_message,
            _text_cache_key(self.item.rich_text) if self.item.rich_text is not None else None,
            self.item.count,
            self.item.expanded,
            delta,
            self._show_body(),
            self._hovered,
            is_focused,
            no_color_enabled(),
            id(resolve_glyph_set()),
        )

    def compose(self) -> ComposeResult:
        self.set_class(self.has_expandable_body(), "-expandable")
        yield ChromeStatic(
            self._render_header(),
            id="whisper-header",
            classes="whisper-header multiline-chrome",
        )
        body_text = self._render_body() if self._show_body() else Text()
        self._last_state_key = self._state_key()
        yield PayloadStatic(body_text, id="whisper-body", classes="whisper-body step-body")

    def on_mount(self) -> None:
        self._sync_visibility()

    def _sync_visibility(self) -> None:
        expandable = self.has_expandable_body()
        self.can_focus = expandable
        if not expandable and self.has_focus:
            self.blur()
        self.set_class(expandable, "-expandable")
        want_body = self._show_body()
        self.set_class(want_body, "-open")
        if _widget_ready(self, "#whisper-body"):
            _set_display(self.query_one("#whisper-body", PayloadStatic), want_body)

    def refresh_from_item(
        self,
        item: LifecycleNoticeItem,
        *,
        disclosure: DisclosureLevel | None = None,
        force: bool = False,
    ) -> None:
        self.item = item
        if disclosure is not None:
            self.disclosure = disclosure
        if not _widget_ready(self, "#whisper-header"):
            return
        if not self._begin_refresh(force=force):
            return
        self.query_one("#whisper-header", ChromeStatic).update(self._render_header())
        if self._show_body():
            self.query_one("#whisper-body", PayloadStatic).update(self._render_body())
        self._sync_visibility()

    @staticmethod
    def _format_lines(
        item: LifecycleNoticeItem,
        *,
        disclosure: DisclosureLevel = "calm",
        cols: int = 80,
    ) -> list[Text]:
        if item.compaction is not None:
            return render_compaction_notice_lines(
                item,
                cols=cols,
                detail=disclosure,
                no_color=False,
            )
        g = resolve_glyph_set()
        glyph, slot = {
            "hc_notice": (g.wake, "role.peer"),
            "compaction": (g.compacted, "state.attention"),
            "mcp_notice": (g.done_dot, "role.tool"),
            "web": (g.attach, "role.peer"),
            "info": (g.done_dot, "muted"),
            "warning": (g.needs_you, "state.attention"),
            "error": (g.fail, "state.fail"),
        }.get(item.kind, (g.done_dot, "muted"))
        out = Text()
        out.append(f"{glyph} ", style=resolve_style(slot))
        out.append(
            notice_message(item, disclosure, cols - 2),
            style=resolve_style(
                "role.system"
                if item.kind == "compaction"
                else (slot if item.kind in ("warning", "error", "web") else "muted")
            ),
        )
        if item.count > 1:
            out.append(f" ×{item.count}", style=resolve_style("muted"))
        return [out]

    @staticmethod
    def _format(
        item: LifecycleNoticeItem,
        *,
        disclosure: DisclosureLevel = "calm",
        cols: int = 80,
    ) -> Text:
        return Text("\n").join(
            LifecycleWhisperWidget._format_lines(item, disclosure=disclosure, cols=cols)
        )

    def _render_header(self, *, focused: bool | None = None) -> Text:
        cols = max(24, self.content_region.width or self.size.width or 80)
        if self.item.rich_text is not None:
            [part] = render_item_parts(self.item, cols=cols, detail=self.disclosure)
            return part.text
        is_focused = self.has_focus if focused is None else focused
        has_body = self.has_expandable_body()
        depth = self._depth
        continuation: list[Text] = []
        if self.item.compaction is None:
            g = resolve_glyph_set()
            glyph, slot = {
                "hc_notice": (g.wake, "role.peer"),
                "compaction": (g.compacted, "state.attention"),
                "mcp_notice": (g.done_dot, "role.tool"),
                "web": (g.attach, "role.peer"),
                "info": (g.done_dot, "muted"),
                "warning": (g.needs_you, "state.attention"),
                "error": (g.fail, "state.fail"),
            }.get(self.item.kind, (g.done_dot, "muted"))
            hang_w = depth + 3
            if self._show_body():
                message = self.item.message.partition("\n")[0]
            else:
                # Keep warnings and task updates visible even when folded in Detailed.
                detail = "minimal" if has_body else self.disclosure
                message = notice_message(self.item, detail, cols - hang_w)
            msg_text = Text(
                message,
                style=resolve_style(
                    "role.system"
                    if self.item.kind == "compaction"
                    else (slot if self.item.kind in ("warning", "error", "web") else "muted")
                ),
            )
            if self.item.count > 1:
                msg_text.append(f" ×{self.item.count}", style=resolve_style("muted"))
            wrapped = _wrap_cell_text(msg_text, max(8, cols - hang_w)) or [Text()]
            raw_lines = [Text.assemble((f"{glyph} ", resolve_style(slot)), wrapped[0])]
            continuation = [Text.assemble(" " * hang_w, ln) for ln in wrapped[1:]]
        else:
            inner_cols = max(16, cols - depth - 1)
            raw_lines = self._format_lines(self.item, disclosure=self.disclosure, cols=inner_cols)
        decorated = _decorate_step_rows(
            raw_lines,
            cols=cols,
            indent=depth,
            open_=self._show_body(),
            has_body=has_body,
            active=bool(has_body and (self._hovered or is_focused)),
            focused=bool(has_body and is_focused),
            g=resolve_glyph_set(),
            no_color=no_color_enabled(),
        )
        return Text("\n").join(decorated + continuation)

    def _render_body(self) -> Text:
        cols = max(24, self.content_region.width or self.size.width or 80)
        if self._has_event_payload():
            return Text(self.item.message.partition("\n")[2], style=resolve_style("muted"))
        if self.item.compaction is None:
            return Text()
        summary = self._summary_text()
        archive = self._archive_text()
        out = Text()
        if summary:
            body = _render_markdown_prose_text(summary, cols=cols, no_color=False)
            body.stylize(resolve_style("muted"))
            out.append_text(body)
        if archive and archive not in summary:
            if out.plain:
                out.append("\n")
            out.append(f"archived: {archive}", style=resolve_style("muted"))
        return out

    def toggle_expanded(self) -> None:
        if not self.has_expandable_body():
            return
        self.item.expanded = not self._show_body()
        self.refresh_from_item(self.item, force=True)

    def _handle_card_extra_key(self, event: events.Key) -> None:
        if event.key == "c":
            summary = self._summary_text()
            if summary:
                self.post_message(
                    CopyArtifactRequested(
                        CopyArtifact(
                            item_id=self.item.item_id,
                            kind="prose",
                            label="compaction summary",
                            content=summary,
                            language="markdown",
                        )
                    )
                )
            event.stop()


class TurnReceiptWidget(ChromeStatic):
    """Non-selectable post-turn chrome: the multi-line turn receipt or plugin post-turn lines."""

    DEFAULT_CSS = """
    TurnReceiptWidget {
        width: 100%;
        height: auto;
        margin: 1 0 0 0;
        background: ansi_default;
    }
    """

    def __init__(
        self,
        item: TurnReceiptItem | PluginPostTurnItem,
        *,
        disclosure: DisclosureLevel = "minimal",
        id: str | None = None,
    ) -> None:
        self.item = item
        self.disclosure: DisclosureLevel = disclosure
        initial = self._render_for_width(80)
        super().__init__(initial, id=id)
        self.display = bool(initial.plain)

    def on_resize(self, _event: events.Resize) -> None:
        self._refresh_rendered()

    def refresh_from_item(
        self,
        item: TurnReceiptItem | PluginPostTurnItem,
        *,
        disclosure: DisclosureLevel | None = None,
    ) -> None:
        if disclosure is not None:
            self.disclosure = disclosure
        self.item = item
        self._refresh_rendered()

    def _refresh_rendered(self) -> None:
        rendered = self._render_for_width(max(20, self.size.width or 80))
        self.update(rendered)
        self.display = bool(rendered.plain)

    def _render_for_width(self, cols: int) -> Text:
        parts = render_item_parts(
            self.item, cols=cols, detail=self.disclosure, glyphs=resolve_glyph_set()
        )
        return Text("\n").join(part.text for part in parts)


_IMAGE_RESIZE_DEBOUNCE_S = 0.1
_HERDR_HALFCELL_WIDGET_CLS: type[Widget] | None = None


def _on_live_image_error(exc: Exception) -> Widget:
    logger.debug("Failed to render live terminal image", exc_info=exc)
    return Static("")


def _get_herdr_halfcell_widget_cls() -> type[Widget]:
    global _HERDR_HALFCELL_WIDGET_CLS
    if _HERDR_HALFCELL_WIDGET_CLS is None:
        from textual_image.widget._base import Image as BaseImageWidget

        from fast_agent.ui.terminal_images.halfcell import HerdrAwareHalfcellImage

        class _HerdrHalfcellWidget(BaseImageWidget, Renderable=HerdrAwareHalfcellImage):
            pass

        _HERDR_HALFCELL_WIDGET_CLS = _HerdrHalfcellWidget
    return _HERDR_HALFCELL_WIDGET_CLS


def _apply_live_image_dimensions(
    img_widget: Widget,
    target_cols: int | str | None,
    target_rows: int | str | None,
) -> None:
    if isinstance(target_cols, int) and target_cols > 0:
        img_widget.styles.width = max(1, target_cols)
    else:
        img_widget.styles.max_width = "80%"
    if isinstance(target_rows, int) and target_rows > 0:
        img_widget.styles.height = max(1, target_rows)
    else:
        img_widget.styles.height = 18


def _create_live_image_bundle(
    item: ImageBlockItem,
    *,
    viewport: tuple[int, int] | None = None,
) -> (
    tuple[
        Widget,
        ImageArtifact,
        TerminalImageSettings,
        tuple[int, int],
        tuple[int | str | None, int | str | None],
    ]
    | None
):
    from io import BytesIO

    from PIL import Image as PILImage

    from fast_agent.config import get_settings
    from fast_agent.ui.terminal_images.probe import prepare_terminal_image_probe
    from fast_agent.ui.terminal_images.renderer import (
        ImageArtifact,
        _active_terminal_image_settings,
        _herdr_active,
        _resolve_render_dimensions,
        _terminal_cell_pixel_size,
        resolve_render_dimensions_for_viewport,
    )

    img_settings = _active_terminal_image_settings(get_settings())
    if img_settings is None:
        return None

    # Populate probe cache BEFORE importing textual_image.widget so its import-time
    # get_cell_size()/probe_terminal() never steals or leaks onto stdin.
    prepare_terminal_image_probe()
    import textual_image.widget as ti_widget

    backend = img_settings.backend
    if backend == "halfcell" and _herdr_active():
        widget_cls: Any = _get_herdr_halfcell_widget_cls()
    else:
        widget_cls = {
            "kitty": ti_widget.TGPImage,
            "sixel": ti_widget.SixelImage,
            "halfcell": ti_widget.HalfcellImage,
            "unicode": ti_widget.UnicodeImage,
        }.get(backend, ti_widget.Image)

    pil_img = PILImage.open(BytesIO(item.data))
    pil_img.load()
    pixel_size = pil_img.size

    artifact = ImageArtifact(
        data=item.data,
        mime_type=item.mime_type,
        label=item.label or item.caption or item.mime_type,
        uri=item.uri,
        width=item.width,
        height=item.height,
    )
    if viewport is not None:
        cell_w, cell_h = _terminal_cell_pixel_size()
        target_cols, target_rows = resolve_render_dimensions_for_viewport(
            artifact,
            img_settings,
            cols=viewport[0],
            rows=viewport[1],
            cell_width_px=cell_w,
            cell_height_px=cell_h,
            pixel_size=pixel_size,
        )
    else:
        target_cols, target_rows = _resolve_render_dimensions(artifact, img_settings)

    img_widget: Widget = widget_cls(
        pil_img,
        classes="live-image-view",
        on_error=_on_live_image_error,
    )
    _apply_live_image_dimensions(img_widget, target_cols, target_rows)
    return img_widget, artifact, img_settings, pixel_size, (target_cols, target_rows)


def _build_live_image_widget(
    item: ImageBlockItem,
    *,
    viewport: tuple[int, int] | None = None,
) -> Widget | None:
    """Instantiate a sized ``textual-image`` widget honoring ``TerminalImageSettings``."""
    bundle = _create_live_image_bundle(item, viewport=viewport)
    return bundle[0] if bundle is not None else None


class ImageBlockWidget(Widget):
    """Inline terminal image widget (Kitty TGP, Sixel, or Halfcell via `textual-image`)."""

    DEFAULT_CSS = """
    ImageBlockWidget {
        width: 100%;
        height: auto;
        margin: 1 0 0 0;
        padding: 0;
        background: ansi_default;
    }
    ImageBlockWidget.user-image {
        margin: 0;
        padding: 0 0 0 2;
    }
    ImageBlockWidget .live-image-view {
        width: auto;
        height: auto;
        background: ansi_default;
    }
    """

    def __init__(self, item: ImageBlockItem, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self.item = item
        self._img_widget: Widget | None = None
        self._artifact: ImageArtifact | None = None
        self._img_settings: TerminalImageSettings | None = None
        self._pixel_size: tuple[int, int] | None = None
        self._applied_dims: tuple[int | str | None, int | str | None] | None = None
        self._last_viewport: tuple[int, int] | None = None
        self._initial_layout_applied = False
        self._resize_timer: Timer | None = None
        if item.role == "user":
            self.add_class("user-image")

    def compose(self) -> ComposeResult:
        try:
            initial_viewport = self._available_viewport()
            bundle = _create_live_image_bundle(self.item, viewport=initial_viewport)
            if bundle is not None:
                (
                    img_widget,
                    self._artifact,
                    self._img_settings,
                    self._pixel_size,
                    self._applied_dims,
                ) = bundle
                self._img_widget = img_widget
                self._last_viewport = initial_viewport
                self._initial_layout_applied = self.content_region.width > 0
                yield img_widget
        except Exception:
            logger.debug("Failed to mount live terminal image", exc_info=True)

        yield ChromeStatic(render_image_caption(self.item), classes="image-caption")

    def on_mount(self) -> None:
        if self._img_widget is None:
            return
        try:
            self.watch(self.screen, "virtual_size", self._on_screen_virtual_size, init=False)
        except Exception:
            logger.debug("Failed to attach screen resize watcher for live image", exc_info=True)

    def on_unmount(self) -> None:
        self._cancel_resize_timer()

    def on_resize(self, _event: events.Resize) -> None:
        if self._img_widget is None or self._artifact is None or not self.is_mounted:
            return
        if not self._initial_layout_applied and self.content_region.width > 0:
            self._initial_layout_applied = True
            self._cancel_resize_timer()
            self._apply_viewport_size()
            return
        self._schedule_debounced_resize()

    def _on_screen_virtual_size(self, _old: Size, _new: Size) -> None:
        if not self._initial_layout_applied:
            return
        self._schedule_debounced_resize()

    def _schedule_debounced_resize(self) -> None:
        if self._img_widget is None or self._artifact is None or not self.is_mounted:
            return
        try:
            if self._resize_timer is None and self._available_viewport() == self._last_viewport:
                return
            self._cancel_resize_timer()
            self._resize_timer = self.set_timer(_IMAGE_RESIZE_DEBOUNCE_S, self._on_resize_timer)
        except Exception:
            logger.debug("Failed to schedule live terminal image resize", exc_info=True)

    def _cancel_resize_timer(self) -> None:
        timer = self._resize_timer
        self._resize_timer = None
        if timer is not None:
            with suppress(Exception):
                timer.stop()

    def _on_resize_timer(self) -> None:
        self._resize_timer = None
        self._apply_viewport_size()

    def _available_viewport(self) -> tuple[int, int]:
        pad_x = 2 if self.has_class("user-image") else 0
        cols = 0
        if self.content_region.width > 0:
            cols = self.content_region.width
        elif self.size.width > 0:
            cols = max(1, self.size.width - self.gutter.width)
        else:
            parent = self.parent
            while parent is not None:
                if isinstance(parent, Widget) and parent.content_region.width > 0:
                    cols = max(1, parent.content_region.width - pad_x)
                    break
                parent = parent.parent
            if cols <= 0:
                with suppress(Exception):
                    scroll = self.app.query_one("#transcript-scroll", Widget)
                    if scroll.content_region.width > 0:
                        cols = max(1, scroll.content_region.width - pad_x)
            if cols <= 0:
                with suppress(Exception):
                    if self.app.size.width > 0:
                        cols = max(1, self.app.size.width - pad_x)

        rows = 0
        with suppress(Exception):
            if self.app.size.height > 0:
                rows = self.app.size.height
            elif self.screen.size.height > 0:
                rows = self.screen.size.height

        if cols <= 0 or rows <= 0:
            from fast_agent.ui.terminal_images.renderer import _terminal_viewport_geometry

            fb_cols, fb_rows, _, _ = _terminal_viewport_geometry()
            if cols <= 0:
                cols = max(1, fb_cols - pad_x)
            if rows <= 0:
                rows = max(1, fb_rows)

        return max(1, cols), max(1, rows)

    def _apply_viewport_size(self) -> None:
        if self._img_widget is None or self._artifact is None or not self.is_mounted:
            return
        try:
            from fast_agent.config import get_settings
            from fast_agent.ui.terminal_images.renderer import (
                _active_terminal_image_settings,
                _terminal_cell_pixel_size,
                resolve_render_dimensions_for_viewport,
            )

            cols, rows = self._available_viewport()
            self._last_viewport = (cols, rows)
            img_settings = _active_terminal_image_settings(get_settings()) or self._img_settings
            if img_settings is None:
                return
            self._img_settings = img_settings
            cell_w, cell_h = _terminal_cell_pixel_size()
            target_cols, target_rows = resolve_render_dimensions_for_viewport(
                self._artifact,
                img_settings,
                cols=cols,
                rows=rows,
                cell_width_px=cell_w,
                cell_height_px=cell_h,
                pixel_size=self._pixel_size,
            )
            next_dims = (target_cols, target_rows)
            if next_dims == self._applied_dims:
                return
            self._applied_dims = next_dims
            _apply_live_image_dimensions(self._img_widget, target_cols, target_rows)
        except Exception:
            logger.debug("Failed to resize live terminal image", exc_info=True)


class SubagentGroupWidget(ExpandableCard):
    """Responsive live/sealed delegated subagent group card."""

    _header_selector = "#subagent-body"
    _click_toggle_ids = None

    DEFAULT_CSS = """
    SubagentGroupWidget {
        width: 100%;
        height: auto;
        margin: 0;
        padding: 0;
        background: ansi_default;
    }
    SubagentGroupWidget.-open {
        margin: 0 0 1 0;
    }
    SubagentGroupWidget > .subagent-body {
        pointer: pointer;
    }
    """

    def __init__(
        self,
        item: SubagentGroupItem,
        *,
        disclosure: DisclosureLevel = "calm",
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self.item = item
        self.disclosure: DisclosureLevel = disclosure
        self._tick = 0
        self._hovered = False
        self._last_state_key: tuple[Any, ...] | None = None

    def has_expandable_body(self) -> bool:
        return bool(self.item.rows)

    def _is_open(self) -> bool:
        return bool(self.item.rows) and (self.item.expanded or self.disclosure != "minimal")

    def _state_key(self, *, focused: bool | None = None) -> tuple[Any, ...]:
        cols = max(24, self.size.width or 80)
        is_focused = self.has_focus if focused is None else focused
        rows_sig = tuple(
            (
                r.row_id,
                r.label,
                r.model,
                r.state,
                r.turn,
                r.context_pct,
                r.input_tokens,
                r.cache_pct,
                r.output_tokens,
                r.output_estimated,
                r.activity,
                r.ended_at is not None,
                r.child_session_id,
                r.result_line,
            )
            for r in self.item.rows.values()
        )
        running = any(
            r.ended_at is None and r.state in ("running", "queued", "starting", "pending")
            for r in self.item.rows.values()
        )
        return (
            self.disclosure,
            cols,
            self.item.expanded,
            rows_sig,
            self._hovered,
            is_focused,
            self._tick if running else 0,
        )

    def _render_group_text(self, *, focused: bool | None = None) -> Text:
        cols = max(24, self.size.width or 80)
        is_focused = self.has_focus if focused is None else focused
        parts = render_subagent_group_parts(
            self.item,
            cols=cols,
            detail=self.disclosure,
            focused=is_focused,
            active=bool(self._hovered or is_focused),
            tick=self._tick,
            no_color=False,
            show_chevron=True,
        )
        return Text("\n").join(p.text for p in parts)

    def compose(self) -> ComposeResult:
        self._last_state_key = self._state_key()
        yield ChromeStatic(
            self._render_group_text(),
            id="subagent-body",
            classes="subagent-body multiline-chrome",
        )

    def _is_card_open(self) -> bool:
        return self.item.expanded

    def _render_header(self, *, focused: bool | None = None) -> Text:
        return self._render_group_text(focused=focused)

    def on_mount(self) -> None:
        self.set_class(self._is_open(), "-open")

    def refresh_from_item(
        self,
        item: SubagentGroupItem,
        *,
        disclosure: DisclosureLevel | None = None,
        force: bool = False,
    ) -> None:
        self.item = item
        if disclosure is not None:
            self.disclosure = disclosure
        if not _widget_ready(self, "#subagent-body"):
            return
        if not self._begin_refresh(force=force):
            return
        self.set_class(self._is_open(), "-open")
        self.query_one("#subagent-body", ChromeStatic).update(self._render_group_text())

    def tick_animation(self, tick: int) -> None:
        self._tick = tick
        if _widget_ready(self, "#subagent-body") and any(
            r.ended_at is None and r.state in ("running", "queued", "starting", "pending")
            for r in self.item.rows.values()
        ):
            self.refresh_from_item(self.item)

    def toggle_expanded(self) -> None:
        if not self.has_expandable_body():
            return
        self.item.expanded = not self.item.expanded
        self.refresh_from_item(self.item, force=True)

    def _handle_card_extra_key(self, event: events.Key) -> None:
        if event.key == "c":
            sessions = [
                f"fast-agent go --resume {r.child_session_id}"
                for r in self.item.rows.values()
                if r.child_session_id
            ]
            if sessions:
                self.post_message(
                    CopyArtifactRequested(
                        CopyArtifact(
                            item_id=f"{self.item.item_id}:session",
                            kind="session",
                            label="resume subagent session",
                            content="\n".join(sessions),
                        )
                    )
                )
            event.stop()


def _prose_dom_nodes(item: AssistantProseItem) -> int:
    if item.source_count:
        return 3  # Sources card, header and body
    # Prose widget, segment group and at least one segment. Reserve the footer
    # even if Clean hides hosted tools or the last streaming chunk is pending.
    count = 3 + bool(item.footer_chips)
    raw = item.markdown_text
    if item.rich_text is None and ("```" in raw or "~~~" in raw):
        segments = split_markdown_fences(raw, streaming=item.streaming and not item.finalized)
        count += max(0, len(segments) - 1)
        count += sum(bool(seg.language or seg.title) for seg in segments)
    return count


@dataclass(slots=True, frozen=True)
class TurnDomBudget:
    """The permanent content of a turn and its optional disclosure costs."""

    content: int
    rollups: int
    cells: tuple[SandboxCellItem, ...]

    @property
    def folded(self) -> int:
        return self.content + self.rollups


def sandbox_body_nodes(cell: SandboxCellItem, disclosure: DisclosureLevel) -> int:
    # Three code parts, literal summaries, calls, stdout (three nodes), result/error pairs, seal.
    nodes = 13
    if disclosure == "detail" or (cell.expanded and cell.auto_expanded_reason != "user"):
        calls = cell.calls[:_AUTO_CALL_ROWS]
        if any(call.has_result for call in calls):
            nodes += 2 * len(calls)
    return nodes


def measure_turn(turn: TurnRecord) -> TurnDomBudget:
    """Measure the folded page without inspecting scripts or individual calls."""
    target, _, _ = TranscriptTurnContainer._compute_answer_target(turn)
    nodes = 1 + (target is not None)  # turn container and optional answer header
    rollups = 0
    cells: list[SandboxCellItem] = []
    in_group = False
    for item in turn.items:
        # Failed tools and always-visible reasoning can split adjacent rollups.
        machinery = is_minimal_machinery_item(item)
        if machinery and not in_group:
            rollups += 2  # rollup and its lines
        in_group = machinery

        if isinstance(item, SandboxCellItem):
            nodes += 2  # Cell and header survive folding.
            cells.append(item)
        elif isinstance(item, AssistantProseItem):
            nodes += _prose_dom_nodes(item)
        elif isinstance(item, UserPromptItem):
            nodes += 2 + is_hc_message(item.text)
        elif isinstance(item, PeerReportItem):
            nodes += 4  # card, header, body and elision
        elif isinstance(item, SubagentGroupItem):
            nodes += 2  # group and body
        elif isinstance(item, (TurnReceiptItem, PluginPostTurnItem)):
            nodes += 1
        else:
            # Tool, reasoning and lifecycle cards have a header and body.
            # Reserve both the caption and optional image for image blocks.
            nodes += 3
    return TurnDomBudget(nodes, rollups, tuple(cells))


def turn_dom_node_budget(turn: TurnRecord, *, disclosure: DisclosureLevel = "none") -> int:
    """Cost of showing this turn alone, before page limits and user choices."""
    budget = measure_turn(turn)
    if disclosure in ("none", "minimal"):
        return budget.folded
    return budget.content + sum(sandbox_body_nodes(cell, disclosure) for cell in budget.cells)


def build_item_widget(
    item: TranscriptItem,
    *,
    disclosure: DisclosureLevel = "calm",
) -> Widget:
    """Create the appropriate Textual widget for a ``TranscriptItem``."""
    if disclosure == "none" and not isinstance(item, (TurnReceiptItem, PluginPostTurnItem)):
        disclosure = "minimal"
    if isinstance(item, UserPromptItem):
        return UserPromptWidget(item)
    if isinstance(item, SandboxCellItem):
        return SandboxCellWidget(item, disclosure=disclosure)
    if isinstance(item, ToolRowItem):
        return ToolRowWidget(item, disclosure=disclosure)
    if isinstance(item, ReasoningItem):
        return ReasoningWidget(item, disclosure=disclosure)
    if isinstance(item, SubagentGroupItem):
        return SubagentGroupWidget(item, disclosure=disclosure)
    if isinstance(item, AssistantProseItem):
        if item.source_count:
            return SourcesWidget(item, disclosure=disclosure)
        return AssistantProseWidget(item)
    if isinstance(item, ImageBlockItem):
        return ImageBlockWidget(item)
    if isinstance(item, PeerReportItem):
        return PeerCardWidget(item, disclosure=disclosure)
    if isinstance(item, LifecycleNoticeItem):
        return LifecycleWhisperWidget(item, disclosure=disclosure)
    return TurnReceiptWidget(item, disclosure=disclosure)


create_transcript_widget = build_item_widget


class MinimalRollupWidget(ExpandableCard):
    """Coalesced minimal-mode activity rollup (click or press Enter to expand underlying steps)."""

    _header_selector = "#rollup-lines"
    _click_toggle_ids = None

    DEFAULT_CSS = """
    MinimalRollupWidget {
        width: 100%;
        height: auto;
        margin: 1 0 0 0;
        padding: 0;
        background: ansi_default;
        pointer: pointer;
    }
    MinimalRollupWidget.-continues-machinery {
        margin: 0;
    }
    MinimalRollupWidget:focus {
        border-left: none;
    }
    """

    def __init__(
        self,
        group_key: str,
        items: list[TranscriptItem],
        *,
        expanded: bool = False,
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self.group_key = group_key
        self.items: list[TranscriptItem] = list(items)
        self.expanded: bool = expanded
        self._hovered: bool = False
        self._tick: int = 0
        self._last_render_key: tuple[str, str, tuple[tuple[int, int, str], ...]] | None = None

    def compose(self) -> ComposeResult:
        rendered = self._render_lines()
        self._last_render_key = _text_cache_key(rendered)
        yield ChromeStatic(rendered, id="rollup-lines")

    def _is_card_open(self) -> bool:
        return self.expanded

    def _sync_hover_chrome(self, hovered: bool) -> None:
        self._hovered = hovered
        self._refresh_display()

    def _sync_focus_chrome(self, focused: bool) -> None:
        self._refresh_display(focused=focused)

    def _render_lines(self, *, focused: bool | None = None) -> Text:
        is_focused = self.has_focus if focused is None else focused
        active = bool(self._hovered or is_focused)
        if self.expanded:
            return render_minimal_rollup_expanded_header(
                self.items,
                cols=self._effective_width(),
                no_color=False,
                active=active,
                focused=is_focused,
            )
        rows = render_minimal_machinery_rollup(
            self.items,
            cols=self._effective_width(),
            tick=self._tick,
            no_color=False,
            interactive=True,
            active=active,
            focused=is_focused,
        )
        out = Text()
        for idx, r in enumerate(rows):
            if idx > 0:
                out.append("\n")
            out.append_text(r)
        return out

    def _refresh_display(self, *, focused: bool | None = None) -> None:
        if _widget_ready(self, "#rollup-lines"):
            rendered = self._render_lines(focused=focused)
            key = _text_cache_key(rendered)
            if key != self._last_render_key:
                self._last_render_key = key
                self.query_one("#rollup-lines", ChromeStatic).update(rendered)

    def update_items(
        self,
        items: list[TranscriptItem],
        *,
        tick: int | None = None,
        expanded: bool | None = None,
    ) -> bool:
        self.items = list(items)
        if tick is not None:
            self._tick = tick
        if expanded is not None:
            self.expanded = expanded
        rendered = self._render_lines()
        has_content = bool(rendered.plain.strip())
        if _widget_ready(self, "#rollup-lines"):
            key = _text_cache_key(rendered)
            if key != self._last_render_key:
                self._last_render_key = key
                self.query_one("#rollup-lines", ChromeStatic).update(rendered)
        return has_content

    def tick_animation(self, tick: int) -> None:
        self._tick = tick
        if self.expanded:
            return
        has_active = any(
            (isinstance(it, ReasoningItem) and it.streaming)
            or (
                isinstance(it, SandboxCellItem)
                and it.state in ("streaming_code", "executing", "waiting_human")
            )
            or (isinstance(it, ToolRowItem) and it.state == "running")
            for it in self.items
        )
        if has_active:
            self._refresh_display()

    def toggle_expanded(self) -> None:
        parent = self.parent
        if isinstance(parent, TranscriptTurnContainer):
            if self.expanded:
                parent.collapse_minimal_group(self.group_key)
            else:
                parent.expand_minimal_group(self.group_key)

    def on_resize(self, _event: events.Resize) -> None:
        self._refresh_display()


class TranscriptTurnContainer(Vertical):
    """Container managing all widgets for a single ``TurnRecord``."""

    DEFAULT_CSS = """
    TranscriptTurnContainer {
        width: 100%;
        height: auto;
        padding: 0;
        margin: 0;
        background: ansi_default;
    }
    TranscriptTurnContainer > .assistant-turn-header {
        margin: 1 0 0 0;
    }
    """

    def __init__(
        self,
        turn: TurnRecord,
        *,
        disclosure: DisclosureLevel = "calm",
        model_label: str | None = None,
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self.turn = turn
        self.disclosure: DisclosureLevel = disclosure
        self.model_label: str | None = model_label
        self.sandbox_previews: frozenset[str] | None = None
        # Model keys can recur before Textual finishes pruning the old widget.
        # Use these maps for identity rather than assigning the keys as DOM ids.
        self._widgets_by_id: dict[str, Widget] = {}
        self._rollup_widgets: dict[str, MinimalRollupWidget] = {}
        self._expanded_minimal_groups: set[str] = set()
        self._sealed_item_identity: tuple[int, ...] | None = None
        self._last_resize_width: int | None = None
        self._header_target_item_id: str | None = None
        self._last_answer_hdr_key: tuple[str, str, tuple[tuple[int, int, str], ...]] | None = None

    @property
    def _nonreceipt_disclosure(self) -> DisclosureLevel:
        return "minimal" if self.disclosure == "none" else self.disclosure

    @staticmethod
    def _compute_answer_target(turn: TurnRecord) -> tuple[str | None, bool, set[str]]:
        """Return (final_answer_item_id, after_machinery, intermediate_prose_ids).

        Only non-rich prose emitted *before* a tool call (``i < last_tool_idx``) is
        treated as intermediate narration and subdued. Post-tool prose is never
        subdued, and auxiliary ``rich_text`` blocks (citations, Mermaid links, UI
        resource links) never steal the answer-lead rule from Markdown prose.
        """
        if turn.turn_id.startswith("cmdturn-"):
            return None, False, set()
        prose_indices: list[tuple[int, AssistantProseItem]] = [
            (i, it) for i, it in enumerate(turn.items) if isinstance(it, AssistantProseItem)
        ]
        if not prose_indices:
            return None, False, set()
        last_tool_idx = -1
        has_any_machinery_before: dict[str, bool] = {}
        seen_machinery = False
        for i, it in enumerate(turn.items):
            if isinstance(it, (ReasoningItem, SandboxCellItem, ToolRowItem, LifecycleNoticeItem)):
                seen_machinery = True
            if isinstance(it, (SandboxCellItem, ToolRowItem)):
                last_tool_idx = i
            if isinstance(it, AssistantProseItem):
                has_any_machinery_before[it.item_id] = seen_machinery

        intermediate = {
            it.item_id for i, it in prose_indices if i < last_tool_idx and it.rich_text is None
        }
        post_tool = [
            it
            for i, it in prose_indices
            if i > last_tool_idx
            and (it.markdown_text.strip() or it.plain_text.strip() or it.streaming)
        ]
        if not post_tool:
            return None, False, intermediate
        primary_post = [it for it in post_tool if it.rich_text is None]
        lead = primary_post[0] if primary_post else post_tool[0]
        return lead.item_id, has_any_machinery_before.get(lead.item_id, False), intermediate

    def _render_asst_hdr(self, *, after_machinery: bool) -> Text:
        cols = max(24, self.content_region.width or self.size.width or 80)
        return render_assistant_turn_header(
            self.turn.agent_name,
            cols=cols,
            model=self.model_label,
            after_machinery=after_machinery,
            glyphs=resolve_glyph_set(),
            no_color=False,
        )

    def _minimal_hosted_steps(self) -> set[str]:
        if self._nonreceipt_disclosure != "minimal":
            return set()
        return {
            item.tool_name
            for item in self.turn.items
            if isinstance(item, ToolRowItem) and item.provider_hosted
        }

    def compose(self) -> ComposeResult:
        hosted_steps = self._minimal_hosted_steps()
        target_id, after_mach, intermediate_ids = self._compute_answer_target(self.turn)
        for item in self.turn.items:
            if item.item_id == target_id:
                hdr_t = self._render_asst_hdr(after_machinery=after_mach)
                hdr_w = ChromeStatic(
                    hdr_t,
                    id=f"asst-hdr-{self.turn.turn_id}",
                    classes="assistant-turn-header",
                )
                hdr_w.display = bool(hdr_t.plain)
                self._header_target_item_id = target_id
                self._last_answer_hdr_key = _text_cache_key(hdr_t)
                yield hdr_w
            item_disclosure = (
                self._nonreceipt_disclosure
                if not isinstance(item, (TurnReceiptItem, PluginPostTurnItem))
                else self.disclosure
            )
            widget = build_item_widget(item, disclosure=item_disclosure)
            if isinstance(widget, AssistantProseWidget):
                widget.set_prose_context(item.item_id in intermediate_ids, hosted_steps)
                if item.item_id == target_id and bool(
                    self._render_asst_hdr(after_machinery=after_mach).plain
                ):
                    widget.add_class("has-answer-lead")
            self._widgets_by_id[item.item_id] = widget
            yield widget

    def on_mount(self) -> None:
        self.call_later(self.sync_turn, self.turn)

    def _answer_header(self) -> ChromeStatic | None:
        try:
            return self.get_child_by_id(f"asst-hdr-{self.turn.turn_id}", ChromeStatic)
        except NoMatches:
            return None

    def _sync_answer_header_and_prose_roles(self) -> None:
        if not self.is_mounted:
            return
        target_id, after_mach, intermediate_ids = self._compute_answer_target(self.turn)
        hdr_t = self._render_asst_hdr(after_machinery=after_mach) if target_id else Text()
        show_hdr = bool(target_id and hdr_t.plain)

        hosted_steps = self._minimal_hosted_steps()
        for item_id, w in self._widgets_by_id.items():
            if isinstance(w, AssistantProseWidget):
                w.set_prose_context(item_id in intermediate_ids, hosted_steps)
                w.set_class(show_hdr and item_id == target_id, "has-answer-lead")

        hdr_w = self._answer_header()
        if not target_id or target_id not in self._widgets_by_id:
            self._header_target_item_id = None
            if hdr_w is not None:
                # A streamed answer can become narration or be rolled back.
                # A hidden header still consumes a node after the target is gone.
                hdr_w.remove()
                # Textual prunes asynchronously. A replacement answer can arrive
                # in the same frame and reuse the header pending removal.
                self.call_after_refresh(self._sync_answer_header_and_prose_roles)
            return

        target_w = self._widgets_by_id[target_id]
        hdr_key = _text_cache_key(hdr_t)
        if hdr_w is not None:
            children = list(self.children)
            needs_move = self._header_target_item_id != target_id or (
                hdr_w in children
                and target_w in children
                and children.index(hdr_w) + 1 != children.index(target_w)
            )
            if needs_move and target_w.parent is self:
                self.move_child(hdr_w, before=target_w)
                self._header_target_item_id = target_id
            if hdr_key != self._last_answer_hdr_key:
                self._last_answer_hdr_key = hdr_key
                hdr_w.update(hdr_t)
            _set_display(hdr_w, show_hdr)
        else:
            hdr_w = ChromeStatic(
                hdr_t,
                id=f"asst-hdr-{self.turn.turn_id}",
                classes="assistant-turn-header",
            )
            hdr_w.display = show_hdr
            self._header_target_item_id = target_id
            self._last_answer_hdr_key = hdr_key
            self.mount(hdr_w, before=target_w)

    def expand_minimal_group(self, group_key: str) -> None:
        self._expanded_minimal_groups.add(group_key)
        self._sync_minimal_rollups()
        rw = self._rollup_widgets.get(group_key)
        if rw is not None and rw.display:
            rw.focus()
            rw.scroll_visible(animate=False)
            return
        first_w = self._widgets_by_id.get(group_key)
        if first_w is not None and first_w.display:
            first_w.focus()
            first_w.scroll_visible(animate=False)

    def collapse_minimal_group(self, group_key: str) -> None:
        rw_prev = self._rollup_widgets.get(group_key)
        if rw_prev is not None:
            for it in rw_prev.items:
                w = self._widgets_by_id.get(it.item_id)
                if isinstance(it, SandboxCellItem):
                    it.expanded = False
                    it.auto_expanded_reason = None
                    if isinstance(w, SandboxCellWidget):
                        w._fold_override = None
                        w._stdout_expanded = False
                        w._stdout_folded_by_user = False
                        w.refresh_from_item(it, disclosure=self._nonreceipt_disclosure, force=True)
                elif isinstance(it, ToolRowItem):
                    it.expanded = False
                    if isinstance(w, ToolRowWidget):
                        w._fold_override = None
                        w.refresh_from_item(it, disclosure=self._nonreceipt_disclosure, force=True)
                elif isinstance(it, ReasoningItem):
                    it.expanded = False
                    if isinstance(w, ReasoningWidget):
                        w.refresh_from_item(it, disclosure=self._nonreceipt_disclosure, force=True)
        self._expanded_minimal_groups.discard(group_key)
        self._sync_minimal_rollups()
        rw = self._rollup_widgets.get(group_key)
        if rw is not None and rw.display:
            rw.focus()
            rw.scroll_visible(animate=False)

    def collapse_minimal_group_for_item(self, item_id: str) -> bool:
        detail = self._nonreceipt_disclosure
        if detail != "minimal":
            return False
        for group_key, rw in self._rollup_widgets.items():
            if group_key in self._expanded_minimal_groups and any(
                it.item_id == item_id for it in rw.items
            ):
                self.collapse_minimal_group(group_key)
                return True
        return False

    @staticmethod
    def _set_step_nested(
        widget: Widget,
        item: TranscriptItem,
        *,
        nested: bool,
        disclosure: DisclosureLevel,
    ) -> None:
        if isinstance(
            widget, (SandboxCellWidget, ToolRowWidget, ReasoningWidget, LifecycleWhisperWidget)
        ):
            if widget.has_class("-step-nested") != nested:
                widget.set_class(nested, "-step-nested")
                cast("Any", widget).refresh_from_item(item, disclosure=disclosure)

    @staticmethod
    def _reasoning_has_visible_content(item: ReasoningItem) -> bool:
        return bool(
            item.streaming
            or item.token_count
            or item.summary_line
            or item.text.strip()
            or (item.duration_s is not None and item.duration_s >= 0.05)
        )

    def _sync_minimal_rollups(self) -> None:
        if not self.is_mounted:
            return
        detail = self._nonreceipt_disclosure
        if self._nonreceipt_disclosure != "minimal":
            self._expanded_minimal_groups.clear()
            for rw in list(self._rollup_widgets.values()):
                rw.remove()
            self._rollup_widgets.clear()
            for item in self.turn.items:
                w = self._widgets_by_id.get(item.item_id)
                if w is None:
                    continue
                self._set_step_nested(w, item, nested=False, disclosure=detail)
                if isinstance(w, LifecycleWhisperWidget):
                    w.set_class(False, "-after-block")
                if isinstance(w, (SandboxCellWidget, ToolRowWidget)):
                    w.display = True
                elif isinstance(w, ReasoningWidget) and isinstance(item, ReasoningItem):
                    w.display = self._reasoning_has_visible_content(item)
            return

        def _is_group_member(item: TranscriptItem, *, in_expanded_group: bool) -> bool:
            if is_minimal_machinery_item(item):
                return True
            return in_expanded_group and isinstance(
                item, (ReasoningItem, SandboxCellItem, ToolRowItem)
            )

        active_group_keys: set[str] = set()
        hidden_item_ids: set[str] = set()
        nested_item_ids: set[str] = set()
        idx = 0
        n_items = len(self.turn.items)
        while idx < n_items:
            start_idx = idx
            cur = self.turn.items[idx]
            in_expanded = cur.item_id in self._expanded_minimal_groups
            if _is_group_member(cur, in_expanded_group=in_expanded):
                grp: list[TranscriptItem] = [cur]
                idx += 1
                while idx < n_items and _is_group_member(
                    self.turn.items[idx], in_expanded_group=in_expanded
                ):
                    grp.append(self.turn.items[idx])
                    idx += 1
                g_key = grp[0].item_id
                is_expanded = g_key in self._expanded_minimal_groups
                active_group_keys.add(g_key)
                if not is_expanded:
                    for it in grp:
                        hidden_item_ids.add(it.item_id)
                else:
                    for it in grp:
                        nested_item_ids.add(it.item_id)
                anchor_w = self._widgets_by_id.get(g_key)
                rw = self._rollup_widgets.get(g_key)
                if rw is None:
                    rw = MinimalRollupWidget(
                        g_key,
                        grp,
                        expanded=is_expanded,
                    )
                    self._rollup_widgets[g_key] = rw
                    if anchor_w is not None and anchor_w.parent is self:
                        self.mount(rw, before=anchor_w)
                    else:
                        self.mount(rw)
                continues_machinery = start_idx > 0 and isinstance(
                    self.turn.items[start_idx - 1],
                    (
                        LifecycleNoticeItem,
                        ReasoningItem,
                        SandboxCellItem,
                        ToolRowItem,
                        SubagentGroupItem,
                    ),
                )
                rw.set_class(continues_machinery, "-continues-machinery")
                has_rows = rw.update_items(grp, expanded=is_expanded)
                rw.display = has_rows or is_expanded
                if not is_expanded and rw.display:
                    focused = self.screen.focused
                    if isinstance(focused, SandboxCellWidget) and any(
                        focused.item is it for it in grp
                    ):
                        self.screen.set_focus(rw)
            else:
                idx += 1

        for stale_key in [k for k in self._rollup_widgets if k not in active_group_keys]:
            self._rollup_widgets.pop(stale_key).remove()

        for item_idx, item in enumerate(self.turn.items):
            w = self._widgets_by_id.get(item.item_id)
            if w is None:
                continue
            self._set_step_nested(
                w,
                item,
                nested=item.item_id in nested_item_ids,
                disclosure=detail,
            )
            if isinstance(w, LifecycleWhisperWidget):
                after_block = item_idx > 0 and isinstance(
                    self.turn.items[item_idx - 1],
                    (UserPromptItem, AssistantProseItem, ImageBlockItem),
                )
                w.set_class(after_block, "-after-block")
            if item.item_id in hidden_item_ids:
                w.display = False
            elif isinstance(w, (SandboxCellWidget, ToolRowWidget)):
                w.display = True
            elif isinstance(w, ReasoningWidget) and isinstance(item, ReasoningItem):
                w.display = self._reasoning_has_visible_content(item)

    def on_resize(self, _event: events.Resize) -> None:
        # Showing or hiding receipts changes height, not how the turn's steps fit.
        width = self.size.width
        if self._last_resize_width == width:
            return
        self._last_resize_width = width
        self._sync_answer_header_and_prose_roles()
        if self._nonreceipt_disclosure == "minimal":
            self._sync_minimal_rollups()

    def try_sync_receipts(self, disclosure: DisclosureLevel, model_label: str | None) -> bool:
        """Only receipt and plugin chrome differ between these two sealed-turn views."""
        if (
            {self.disclosure, disclosure} != {"minimal", "none"}
            or self.model_label != model_label
            or not self.is_mounted
            or self._sealed_item_identity != self.turn.sealed_item_identity()
        ):
            return False
        self.disclosure = disclosure
        for widget in self._widgets_by_id.values():
            if isinstance(widget, TurnReceiptWidget):
                widget.refresh_from_item(widget.item, disclosure=disclosure)
        return True

    def sync_turn(
        self,
        turn: TurnRecord,
        *,
        disclosure: DisclosureLevel | None = None,
        model_label: str | None = None,
    ) -> None:
        self.turn = turn
        if disclosure is not None:
            self.disclosure = disclosure
        if model_label is not None:
            self.model_label = model_label
        if not self.is_mounted:
            return
        live_ids = {it.item_id for it in turn.items}
        for stale_id in [iid for iid in self._widgets_by_id if iid not in live_ids]:
            stale_w = self._widgets_by_id.pop(stale_id)
            stale_w.remove()
        target_id, after_mach, _ = self._compute_answer_target(turn)
        for index, item in enumerate(turn.items):
            item_disclosure = (
                "minimal"
                if self.disclosure == "none"
                and not isinstance(item, (TurnReceiptItem, PluginPostTurnItem))
                else self.disclosure
            )
            existing = self._widgets_by_id.get(item.item_id)
            if existing is None:
                if item.item_id == target_id and self._answer_header() is None:
                    hdr_t = self._render_asst_hdr(after_machinery=after_mach)
                    hdr_w = ChromeStatic(
                        hdr_t,
                        id=f"asst-hdr-{self.turn.turn_id}",
                        classes="assistant-turn-header",
                    )
                    hdr_w.display = bool(hdr_t.plain)
                    self._header_target_item_id = target_id
                    self._last_answer_hdr_key = _text_cache_key(hdr_t)
                    self.mount(hdr_w)
                widget = build_item_widget(item, disclosure=item_disclosure)
                self._widgets_by_id[item.item_id] = widget
                # Calls reported only at completion can precede an already mounted answer.
                before = None
                if isinstance(item, ToolRowItem) and item.provider_hosted:
                    before = next(
                        (
                            self._widgets_by_id[it.item_id]
                            for it in turn.items[index + 1 :]
                            if it.item_id in self._widgets_by_id
                        ),
                        None,
                    )
                self.mount(widget, before=before)
            elif isinstance(
                existing,
                (
                    ExpandableCard,
                    AssistantProseWidget,
                    LifecycleWhisperWidget,
                    TurnReceiptWidget,
                ),
            ):
                cast("Any", existing).refresh_from_item(item, disclosure=item_disclosure)
        self._sync_minimal_rollups()
        self._sync_answer_header_and_prose_roles()
        # The receipt may precede an already mounted plugin, so widget insertion order
        # isn't a record of the sealed turn's item order.
        self._sealed_item_identity = (
            turn.sealed_item_identity() if turn.ended_at is not None else None
        )

    def tick_active(self, tick: int) -> None:
        if not self.is_mounted:
            return
        for rw in self._rollup_widgets.values():
            if rw.display:
                rw.tick_animation(tick)
        for widget in self._widgets_by_id.values():
            if widget.display and isinstance(widget, (ExpandableCard, AssistantProseWidget)):
                widget.tick_animation(tick)


class InspectorPanel(Widget):
    """F4 inspector with pinned controls and a separately scrollable body."""

    can_focus = True

    DEFAULT_CSS = """
    InspectorPanel {
        background: ansi_default;
        padding: 0 1;
        height: auto;
    }
    InspectorPanel.inspector-side {
        width: 64%;
        max-width: 112;
        height: 100%;
        border-left: solid ansi_bright_black;
    }
    InspectorPanel.inspector-drawer {
        dock: bottom;
        width: 100%;
        height: 88%;
        border-top: solid ansi_bright_black;
    }
    InspectorPanel .inspector-tabs {
        width: 100%;
        height: 1;
        background: ansi_default;
    }
    InspectorPanel #inspector-scroll {
        width: 100%;
        height: 1fr;
        min-height: 0;
        overflow-x: hidden;
        background: ansi_default;
    }
    InspectorPanel .inspector-footer {
        width: 100%;
        height: auto;
        background: ansi_default;
        color: ansi_bright_black;
    }
    """

    def __init__(self, store: SessionActivityStore, *, id: str | None = None) -> None:
        super().__init__(id=id or "inspector-panel")
        self.store = store

    @property
    def active_tab(self) -> int:
        return tuple(INSPECTOR_TAB_KEYS.values()).index(self.store.inspector_tab) + 1

    @property
    def _chrome_cols(self) -> int:
        return self.content_size.width or 64

    def compose(self) -> ComposeResult:
        yield ChromeStatic("", id="inspector-tabs", classes="inspector-tabs")
        with VerticalScroll(id="inspector-scroll", can_focus=False):
            yield DetailStatic("", id="inspector-body")
        yield ChromeStatic("", id="inspector-footer", classes="inspector-footer")

    def on_resize(self, _event: events.Resize) -> None:
        self.refresh_view()

    def select_tab_key(self, key: str) -> bool:
        tab = INSPECTOR_TAB_KEYS.get(key)
        if tab is None:
            return False
        if self.store.inspector_tab != tab:
            self.store.inspector_tab = tab
            self.store.notify()
            self.refresh_view()
            self.query_one("#inspector-scroll", VerticalScroll).scroll_home(
                animate=False, immediate=True
            )
        return True

    def scroll_body(self, key: str) -> None:
        scroll = self.query_one("#inspector-scroll", VerticalScroll)
        if key == "home":
            if self.store.inspector_tab == "inference" and self.store.inference_turn_id:
                self.store.inference_turn_id = None
                self.refresh_view()
            scroll.scroll_home(animate=False, immediate=True)
        elif key == "end":
            scroll.scroll_end(animate=False, immediate=True)
        else:
            step = max(1, scroll.size.height - 1) if key in ("pageup", "pagedown") else 1
            delta = -step if key in ("up", "pageup") else step
            scroll.scroll_relative(y=delta, animate=False, immediate=True)

    def step_turn(self, delta: int) -> None:
        step_inference_turn(self.store, delta)
        self.refresh_view()
        self.query_one("#inspector-scroll", VerticalScroll).scroll_home(
            animate=False, immediate=True
        )

    def refresh_view(self) -> None:
        if not _widget_ready(self, "#inspector-tabs"):
            return
        # Reserve one column for the scrollbar so toggling overflow never reflows the body.
        tabs, *body = render_inspector_lines(
            self.store,
            cols=max(1, self._chrome_cols - 1),
            tab=self.store.inspector_tab,
            glyphs=resolve_glyph_set(),
        )
        self.query_one("#inspector-tabs", ChromeStatic).update(tabs)
        self.query_one("#inspector-body", DetailStatic).update_detail(Text("\n").join(body))
        self.query_one("#inspector-footer", ChromeStatic).update(self._render_footer())

    def _selected_turn(self) -> TurnRecord | None:
        turns = inference_turns(self.store)
        return turns[selected_turn_index(self.store, turns)] if turns else None

    def _render_footer(self) -> Text:
        hint = inspector_key_hint(
            self._chrome_cols, inference=self.store.inspector_tab == "inference", copy=True
        )
        return Text(hint, style=resolve_style("muted"))

    def on_key(self, event: events.Key) -> None:
        if self.select_tab_key(event.key):
            event.prevent_default()
            event.stop()
        elif event.key in INSPECTOR_SCROLL_KEYS:
            self.scroll_body(event.key)
            event.prevent_default()
            event.stop()
        elif self.store.inspector_tab != "inference":
            return
        elif event.key in ("[", "left_square_bracket"):
            self.step_turn(1)
            event.stop()
        elif event.key in ("]", "right_square_bracket"):
            self.step_turn(-1)
            event.stop()
        elif event.key == "c":
            turn = self._selected_turn()
            payload: dict[str, Any] = {
                "agent": turn.agent_name if turn else self.store.world.agent_name,
                "model": (turn.hops[-1].model if turn and turn.hops else "")
                or self.store.world.model,
                "turn": turn.turn_number if turn else None,
                "hops": [
                    {
                        "hop_index": h.hop_index,
                        "ttft_s": h.ttft_s,
                        "input_tokens": h.input_tokens,
                        "cached_input_tokens": h.cached_input_tokens,
                        "output_tokens": h.output_tokens,
                        "output_tok_per_s": h.output_tok_per_s,
                        "stop_reason": h.stop_reason,
                    }
                    for h in (turn.hops if turn else [])
                ],
            }
            self.post_message(
                CopyArtifactRequested(
                    CopyArtifact(
                        item_id="inspector-json",
                        kind="output",
                        label="inspector telemetry JSON",
                        content=json.dumps(payload, indent=2),
                        language="json",
                    )
                )
            )
            event.stop()


class QueuedInputBar(ChromeStatic):
    """Displays up to two queued inputs and an overflow count above the composer."""

    _last_queue_sig: tuple[str, ...] | None = None

    DEFAULT_CSS = """
    QueuedInputBar {
        display: none;
        width: 100%;
        height: auto;
        padding: 0 1;
        background: ansi_default;
        color: ansi_bright_black;
    }
    """

    def update_queue(self, queued: Sequence[QueuedInputMessage], *, detail: bool = False) -> None:
        if not queued:
            if not self.display and self._last_queue_sig in (None, ()):
                self._last_queue_sig = ()
                return
            self._last_queue_sig = ()
            _set_display(self, False)
            self.update("")
            return
        previews = queue_rail_previews(queued, detail=detail)
        if previews == self._last_queue_sig and self.display:
            return
        self._last_queue_sig = previews
        _set_display(self, True)
        rail = resolve_glyph_set().queued_rail
        self.update(
            Text(
                "\n".join(f"{rail} {preview}" for preview in previews), style=resolve_style("muted")
            )
        )


@dataclass
class _ComposerEdit(Edit):
    """Let Textual batch, discard and replay bindings with the exact same edits as text."""

    aliases: DraftFileAliases
    before: DraftAliasSnapshot
    after_edit: DraftAliasSnapshot

    def do(self, text_area: TextArea, record_selection: bool = True) -> EditResult:
        self.aliases.restore(self.after_edit)
        return super().do(text_area, record_selection)

    def undo(self, text_area: TextArea) -> EditResult:
        self.aliases.restore(self.before)
        return super().undo(text_area)


# Textual splits with str.splitlines() but only preserves a trailing CR/LF.
# Normalize the other breaks before computing tile and caret offsets.
_COMPOSER_LINE_BREAK = re.compile(r"\r\n|[\r\v\f\x1c-\x1e\x85\u2028\u2029]")


class _ComposerTextArea(TextArea):
    """Composer with mode-dependent Enter/Ctrl+J submission and <hc> paste interception."""

    DEFAULT_CSS = """
    _ComposerTextArea, _ComposerTextArea:focus {
        width: 1fr;
        height: auto;
        min-height: 1;
        max-height: 75vh;
        border: none;
        padding: 0;
        background: ansi_default;
        scrollbar-size-vertical: 1;
        scrollbar-size-horizontal: 1;
        scrollbar-color: ansi_bright_black;
        scrollbar-background: ansi_default;
    }
    _ComposerTextArea .text-area--placeholder,
    _ComposerTextArea:focus .text-area--placeholder {
        color: ansi_bright_black;
        text-style: dim;
    }
    """

    def _composer_parent(self) -> LiveComposer | None:
        for anc in self.ancestors:
            if isinstance(anc, LiveComposer):
                return anc
        return None

    @property
    def draft_document(self) -> Document:
        # The plain-text document supports character offsets, unlike DocumentBase.
        return cast("Document", self.document)

    def load_text(
        self,
        text: str,
        *,
        snapshot: DraftAliasSnapshot | None = None,
        undoable: bool = False,
        cursor: int | None = None,
    ) -> None:
        comp = self._composer_parent()
        if comp is None:
            super().load_text(text)
            return
        aliases = comp._file_aliases
        before = aliases.clone()
        if snapshot is None:
            if cursor is not None:
                cursor -= text.count("\r\n", 0, cursor)
            text = _COMPOSER_LINE_BREAK.sub("\n", text)
            text, cursor = aliases.load(text, cursor=cursor)
        else:
            aliases.restore(snapshot)
        after = aliases.clone()
        if not undoable:
            super().load_text(text)
        elif self.text != text or before != after:
            super().edit(
                _ComposerEdit(text, (0, 0), self.document.end, False, aliases, before, after)
            )
        target = len(text) if cursor is None else max(0, min(cursor, len(text)))
        self.move_cursor(self.draft_document.get_location_from_index(target))

    def edit(self, edit: Edit, *, compact: bool | Literal["paste"] = False) -> EditResult:
        """Track exact edits, including keyboard, selection, cut and paste operations."""
        edit.text = _COMPOSER_LINE_BREAK.sub("\n", edit.text)
        comp = self._composer_parent()
        if comp is None or not (comp._file_aliases or compact):
            return super().edit(edit)
        aliases = comp._file_aliases
        doc = self.draft_document
        text = self.text
        start = doc.get_index_from_location(edit.top)
        end = doc.get_index_from_location(min(edit.bottom, doc.end))
        atomic = aliases.atomic_edit_range(text, start, end)
        if atomic:
            start, end = atomic

        before = aliases.clone()
        display, caret = aliases.replace(text, start, end, edit.text, compact=compact)
        tracked = _ComposerEdit(
            display[start:caret],
            doc.get_location_from_index(start),
            doc.get_location_from_index(end),
            edit.maintain_selection_offset,
            aliases,
            before,
            aliases.clone(),
        )
        if atomic:
            self.history.checkpoint()
        result = super().edit(tracked)
        if atomic:
            self.history.checkpoint()
        return result

    def _clipboard_selection(self, *, cut: bool) -> str | None:
        comp = self._composer_parent()
        if comp is None or not comp._file_aliases:
            return None
        aliases = comp._file_aliases
        text = self.text
        doc = self.draft_document
        if self.selection.is_empty:
            if not cut:
                return None
            # Textual cuts the cursor line, including its terminator when present.
            row, _ = self.cursor_location
            start = doc.get_index_from_location((row, 0))
            end = doc.get_index_from_location(min((row + 1, 0), doc.end))
        else:
            start, end = sorted(map(doc.get_index_from_location, self.selection))
            if cut:
                # Match the atomic deletion performed by edit(), even for a partial tile.
                start, end = aliases.atomic_edit_range(text, start, end) or (start, end)
        selected, _ = aliases.expand_range(text, start, end)
        return selected

    def action_copy(self) -> None:
        selected = self._clipboard_selection(cut=False)
        if selected is None:
            super().action_copy()
        else:
            self.app.copy_to_clipboard(selected)

    def action_cut(self) -> None:
        if self.read_only:
            return
        selected = self._clipboard_selection(cut=True)
        if selected is None:
            super().action_cut()
            return
        if self.selection.is_empty:
            self.action_delete_line()
        else:
            self.delete(*self.selection, maintain_selection_offset=False)
        self.app.copy_to_clipboard(selected)

    def action_paste(self) -> None:
        if not self.read_only and not self.handle_pasted_text(self.app.clipboard):
            super().action_paste()

    def replace_draft(self, start: int, end: int, text: str, *, compact: bool = True) -> None:
        location = self.draft_document.get_location_from_index
        self.edit(Edit(text, location(start), location(end), False), compact=compact)

    def get_line(self, line_index: int) -> Text:
        line = super().get_line(line_index)
        plain = line.plain
        if not plain:
            return line
        comp = self._composer_parent()
        missing_refs = comp._missing_file_refs if comp is not None else None
        file_aliases = comp._file_aliases if comp is not None else None
        cur_row, cur_col = self.cursor_location
        line_cursor = cur_col if cur_row == line_index else None
        code_spans = None
        line_offset = 0
        if file_aliases or "^" in plain:
            line_offset = self.draft_document.get_index_from_location((line_index, 0))
            full_text = self.text
            if "`" in full_text or "~" in full_text:
                from fast_agent.ptc.mentions import markdown_code_spans

                code_spans = markdown_code_spans(full_text)
        for tok in scan_draft_tokens(
            plain,
            is_first_line=(line_index == 0),
            cursor_offset=line_cursor,
            missing_refs=missing_refs,
            file_aliases=file_aliases,
            code_spans=code_spans,
            line_offset=line_offset,
        ):
            line.stylize(resolve_style(draft_token_style_slot(tok.kind)), tok.start, tok.end)
        return line

    async def _on_key(self, event: events.Key) -> None:
        multiline = bool(getattr(self.app, "multiline_mode", False))
        comp = self._composer_parent()
        if event.key in ("enter", "ctrl+j", "shift+enter", "alt+enter", "ctrl+m"):
            event.prevent_default()
            event.stop()
            if event.key == "enter":
                if _app_consume_suppressed_hc_enter(self):
                    return
                if comp is not None and comp.has_selected_completion():
                    comp.accept_completion()
                    return
            submit_key = "ctrl+j" if multiline else "enter"
            if event.key == submit_key:
                if comp is not None:
                    comp.submit()
            else:
                self.replace("\n", *self.selection, maintain_selection_offset=False)
            return
        if (event.character == "?" or event.key == "question_mark") and not self.text:
            toggle_help = getattr(self.app, "action_toggle_shortcuts", None)
            if callable(toggle_help):
                event.prevent_default()
                event.stop()
                toggle_help()
                return
        if getattr(self.app, "shortcuts_open", False) and event.character and event.is_printable:
            close_help = getattr(self.app, "close_shortcuts", None)
            if callable(close_help):
                close_help()
        if event.key == "ctrl+t":
            event.prevent_default()
            event.stop()
            toggle_mlt = getattr(self.app, "action_toggle_multiline", None)
            if callable(toggle_mlt):
                toggle_mlt()
            return
        if event.key == "alt+b":
            event.prevent_default()
            event.stop()
            self.action_cursor_word_left()
            return
        if event.key == "alt+f":
            event.prevent_default()
            event.stop()
            self.action_cursor_word_right()
            return
        if event.key == "ctrl+d":
            if not self.text.strip():
                event.prevent_default()
                event.stop()
                ctrl_d_fn = getattr(self.app, "action_handle_ctrl_d", None)
                if callable(ctrl_d_fn):
                    ctrl_d_fn()
                return
            # Non-empty composer: fall through to inline delete_right.
        if event.key in ("ctrl+e", "end"):
            row, col = self.cursor_location
            lines = self.text.split("\n")
            cur_line = lines[row] if 0 <= row < len(lines) else ""
            at_eol = (not self.text) or (col >= len(cur_line))
            if at_eol and not getattr(self.app, "_sticky_bottom", True):
                scroll_live = getattr(self.app, "action_scroll_to_live", None)
                if callable(scroll_live):
                    event.prevent_default()
                    event.stop()
                    scroll_live()
                    return
            if event.key == "ctrl+e" and at_eol:
                notify_mig = getattr(self.app, "notify_migration_toast", None)
                if callable(notify_mig):
                    notify_mig("ctrl+e", "editor is now ^x e")
        if event.key == "ctrl+y":
            if not getattr(self.history, "redo_stack", None):
                notify_mig = getattr(self.app, "notify_migration_toast", None)
                if callable(notify_mig):
                    notify_mig("ctrl+y", "copy latest is now ^x y")
        if event.key in ("alt+v", "ctrl+alt+v"):
            event.prevent_default()
            event.stop()
            self.run_worker(self._paste_clipboard_image_async(), exclusive=False)
            return
        if event.key == "f10":
            event.prevent_default()
            event.stop()
            self.clear_attachments()
            return
        if event.key == "ctrl+a":
            if comp is not None and comp.has_open_completion_menu():
                if comp.upgrade_completion_to_attach():
                    event.prevent_default()
                    event.stop()
                    return
        if event.key == "ctrl+w" and self.selection.is_empty:
            cur = LiveComposer._cursor_offset(self)
            if comp is not None and comp._file_aliases:
                # Ctrl+W also consumes whitespace between the caret and the previous tile.
                probe = len(self.text[:cur].rstrip())
                span = comp._file_aliases.atomic_edit_range(self.text, probe - 1, probe)
                if span is not None:
                    event.prevent_default()
                    event.stop()
                    self.replace_draft(span[0], cur, "", compact=False)
                    return
            _, new_cur, consumed = CompletionAdapter.pop_path_segment_backward(self.text, cur)
            if consumed:
                event.prevent_default()
                event.stop()
                if comp is not None:
                    comp.keep_sticky_path_menu()
                self.replace_draft(new_cur, cur, "", compact=False)
                if comp is not None:
                    comp._update_completion_hint(self.text)
                return
        if event.key == "backspace" and comp is not None:
            cur = LiveComposer._cursor_offset(self)
            if cur >= 2 and self.text[cur - 1] == "/" and not self.text[cur - 2].isspace():
                comp.keep_sticky_path_menu()
        if event.key in ("ctrl+space", "ctrl+@"):
            event.prevent_default()
            event.stop()
            if comp is not None:
                comp.force_open_completions()
            return
        if event.key == "shift+tab":
            event.prevent_default()
            event.stop()
            if comp is not None and comp.has_open_completion_menu():
                comp.move_completion(-1)
                return
            cycle_tier = getattr(self.app, "action_cycle_service_tier", None)
            if callable(cycle_tier):
                cycle_tier()
            return
        if event.key == "shift+up" and self.cursor_location[0] == 0:
            event.prevent_default()
            event.stop()
            focus_latest = getattr(self.app, "action_focus_or_toggle_latest", None)
            if callable(focus_latest):
                focus_latest()
            return
        if event.key in ("tab", "ctrl+i"):
            event.prevent_default()
            event.stop()
            if comp is not None:
                comp.request_completion()
            return
        if event.key == "up":
            if comp is not None and comp.has_open_completion_menu():
                event.prevent_default()
                event.stop()
                comp.move_completion(-1)
                return
            if self.cursor_location[0] == 0:
                event.prevent_default()
                event.stop()
                if comp is not None:
                    comp.step_history("up")
                return
        if event.key == "down":
            if comp is not None and comp.has_open_completion_menu():
                event.prevent_default()
                event.stop()
                comp.move_completion(1)
                return
            if self.cursor_location[0] >= self.document.line_count - 1:
                event.prevent_default()
                event.stop()
                if comp is not None:
                    comp.step_history("down")
                return
        if await self._dispatch_inline_edit_key(event.key):
            event.prevent_default()
            event.stop()
            return

    async def _dispatch_inline_edit_key(self, key: str) -> bool:
        """Run TextArea's own non-priority key bindings inline to preserve FIFO order.

        See docs/update-exceptions.md.
        """
        for binding in self._bindings.key_to_bindings.get(key, ()):
            if not binding.priority and await self.app.run_action(binding.action, self):
                return True
        return False

    def clear_attachments(self) -> bool:
        comp = self._composer_parent()
        if comp is None:
            return False
        cleaned = comp._file_aliases.strip_tokens(self.text)
        if cleaned != self.text:
            self.history.checkpoint()
            self.replace(cleaned, (0, 0), self.document.end)
            self.history.checkpoint()
            toast_fn = getattr(self.app, "set_toast", None)
            if callable(toast_fn):
                toast_fn("attachments cleared")
            return True
        return False

    def _insert_attachment_tokens(self, tokens: list[str]) -> None:
        if not tokens:
            return
        comp = self._composer_parent()
        if comp is not None:
            comp.mark_paste_in_progress()
        start = self.draft_document.get_index_from_location(min(self.selection))
        lead = " " if start and not self.text[start - 1].isspace() else ""
        self.edit(Edit(f"{lead}{' '.join(tokens)} ", *self.selection, False), compact=True)

    async def _paste_clipboard_image_async(self, *, quiet_if_empty: bool = False) -> None:
        comp = self._composer_parent()
        toast_fn = getattr(self.app, "set_toast", None)
        if comp is not None and not comp.image_paste_enabled:
            if not quiet_if_empty and callable(toast_fn):
                toast_fn("image paste not supported by model")
            return
        try:
            from fast_agent.ui.prompt.attachment_tokens import build_local_attachment_token
            from fast_agent.ui.prompt.clipboard_image import (
                ClipboardNoImageError,
                paste_clipboard_image_to_temp_png,
            )

            pasted = await asyncio.to_thread(paste_clipboard_image_to_temp_png)
            self._insert_attachment_tokens([build_local_attachment_token(pasted.path)])
            if callable(toast_fn):
                toast_fn("attached clipboard image")
        except ClipboardNoImageError:
            if not quiet_if_empty and callable(toast_fn):
                toast_fn("no image on clipboard")
        except Exception as exc:
            if not quiet_if_empty and callable(toast_fn):
                toast_fn(f"clipboard image: {exc}")

    def handle_pasted_text(self, text: str) -> bool:
        """Handle image paths or compactable ``^file:`` tokens in pasted text.

        Returns True if the paste was fully handled and inserted.
        """
        draft = self.text.lstrip()
        if draft.startswith(("/", "!")):
            return False
        comp = self._composer_parent()
        # Hash-led prompts accept explicit file tokens, but keep bare paths literal.
        allow_image_paste = not draft.startswith("#")
        if not text:
            if allow_image_paste and (comp is None or comp.image_paste_enabled):
                self.run_worker(
                    self._paste_clipboard_image_async(quiet_if_empty=True), exclusive=False
                )
                return True
            return False
        if allow_image_paste:
            with suppress(Exception):
                from fast_agent.ui.prompt.attachment_tokens import build_local_attachment_token
                from fast_agent.ui.prompt.pasted_paths import (
                    pasted_image_paths,
                    unsupported_image_paste_message,
                )

                toast_fn = getattr(self.app, "set_toast", None)
                if comp is None or comp.image_paste_enabled:
                    img_paths = pasted_image_paths(text)
                    if img_paths:
                        self._insert_attachment_tokens(
                            [build_local_attachment_token(p) for p in img_paths]
                        )
                        if callable(toast_fn):
                            toast_fn("attached image")
                        return True
                elif callable(toast_fn):
                    msg = unsupported_image_paste_message(text)
                    if msg:
                        toast_fn(msg)
        if comp is not None and "^file:" in text.lower():
            comp.mark_paste_in_progress()
            self.edit(Edit(text, *self.selection, False), compact="paste")
            return True
        return False

    def _on_paste(self, event: events.Paste) -> None:  # ty: ignore[incompatible-method-override]
        if is_hc_message(event.text):
            event.prevent_default()
            event.stop()
            # The trailing Enter can already be waiting in this widget's queue.
            _app_handle_hc_paste(self, event.text)
            return
        if self.handle_pasted_text(event.text):
            event.prevent_default()
            event.stop()
            return
        comp = self._composer_parent()
        if comp is not None:
            comp.mark_paste_in_progress()
        event.stop()


def _has_completion_trigger(before: str) -> bool:
    if not before:
        return False
    nl_pos = before.rfind("\n")
    line_before = before if nl_pos == -1 else before[nl_pos + 1 :]
    if not line_before:
        return False
    if line_before[0] in ("/", "@", "#", "^", "!"):
        return True
    if line_before.lstrip().startswith("!"):
        return True
    return "@" in line_before or "#" in line_before or "^" in line_before


class LiveComposer(Widget):
    """ANSI-16 prompt composer with multi-line input, history, inline completion hints, and `<hc>` paste."""

    class Submitted(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class HcPasted(Message):
        def __init__(self, raw_text: str) -> None:
            super().__init__()
            self.raw_text = raw_text

    DEFAULT_CSS = """
    LiveComposer {
        width: 100%;
        height: auto;
        background: ansi_default;
        padding: 1 0 0 0;
    }
    LiveComposer .composer-rule {
        width: 100%;
        height: 1;
        margin: 0;
        padding: 0;
        background: ansi_default;
    }
    LiveComposer .composer-row {
        width: 100%;
        height: auto;
        background: ansi_default;
    }
    LiveComposer .composer-prompt {
        width: auto;
        height: 1;
        padding: 0 1 0 0;
        background: ansi_default;
    }
    LiveComposer .composer-hint {
        display: none;
        width: 100%;
        height: auto;
        max-height: 8;
        background: ansi_default;
        color: ansi_default;
    }
    LiveComposer TextArea, LiveComposer TextArea:focus {
        border: none;
        padding: 0;
        height: auto;
        min-height: 1;
        max-height: 75vh;
        background: ansi_default;
        scrollbar-size-vertical: 1;
        scrollbar-size-horizontal: 1;
        scrollbar-color: ansi_bright_black;
        scrollbar-background: ansi_default;
    }
    LiveComposer TextArea .text-area--placeholder,
    LiveComposer TextArea:focus .text-area--placeholder {
        color: ansi_bright_black;
        text-style: dim;
    }
    """

    def __init__(
        self,
        *,
        available_agents: Sequence[str] = (),
        completion_adapter: CompletionAdapter | None = None,
        enable_clipboard_image_paste: bool = True,
        id: str | None = None,
    ) -> None:
        super().__init__(id=id or "live-composer")
        self.available_agents = list(available_agents)
        self._completion_adapter = completion_adapter or CompletionAdapter(
            agents=self.available_agents,
            cwd=Path.cwd(),
            live_extra_commands=LIVE_EXTRA_COMMANDS,
        )
        self._enable_clipboard_image_paste = enable_clipboard_image_paste
        self._busy = False
        self._steering_choice: SteeringChoice | None = None
        self._multiline = False
        self._navigating_transcript = False
        self._ctrl_x_pending = False
        self._history: list[str] = []
        self._history_index: int | None = None
        self._draft_before_history: str = ""
        self._aliases_before_history: DraftAliasSnapshot = ()
        self._current_candidates: list[CompletionCandidate] = []
        self._completion_snapshot: tuple[str, int] | None = None
        self._menu_idx: int | None = None
        self._menu_dismissed_buf: str | None = None
        self._force_open: bool = False
        self._completion_menu_rows: int = 0
        self._pasting: bool = False
        self._no_color: bool = no_color_enabled()
        self._file_aliases = DraftFileAliases()
        self._missing_file_refs: frozenset[str] = frozenset()
        self._missing_checked_text: str = ""
        self._missing_check_task: Any | None = None
        self._async_comp_task: Any | None = None
        self._last_context_gen: int = self._completion_adapter.context_gen
        self._rule_world: WorldStateSnapshot = WorldStateSnapshot()
        self._rule_turn: TurnRecord | None = None
        self._rule_tick: int = 0
        self._rule_elicitation: ElicitationSheetRequest | None = None
        self._last_had_text: bool = False
        self._last_prompt_key: tuple[str, str] | None = None
        self._last_rule_key: (
            tuple[tuple[str, str, tuple[tuple[int, int, str], ...]], bool] | None
        ) = None
        self._last_hint_key: tuple[str, str, tuple[tuple[int, int, str], ...]] | None = None

    def compose(self) -> ComposeResult:
        rule_t = self._render_top_rule()
        show_rule = bool(rule_t.plain)
        self._last_rule_key = (_text_cache_key(rule_t), show_rule)
        rule_w = ChromeStatic(rule_t, id="composer-rule", classes="composer-rule")
        rule_w.display = show_rule
        yield rule_w
        hint = ChromeStatic("", id="composer-hint", classes="composer-hint")
        hint.display = False
        yield hint
        prompt_t = self._render_prompt("")
        self._last_prompt_key = (prompt_t.plain, str(prompt_t.style))
        with Horizontal(classes="composer-row"):
            yield ChromeStatic(prompt_t, id="composer-prompt", classes="composer-prompt")
            editor = _ComposerTextArea(
                soft_wrap=True,
                show_line_numbers=False,
                highlight_cursor_line=False,
                id="composer-input",
            )
            # A steady cursor keeps a ready terminal silent until input arrives.
            editor.cursor_blink = False
            yield editor

    def _refresh_top_rule(self) -> None:
        rule_t = self._render_top_rule()
        show_rule = bool(rule_t.plain)
        rule_key = (_text_cache_key(rule_t), show_rule)
        if rule_key == self._last_rule_key:
            return
        rule_w = self.query_one("#composer-rule", ChromeStatic)
        display_changed = rule_w.display != show_rule
        self._last_rule_key = rule_key
        if display_changed:
            rule_w.display = show_rule
        rule_w.update(rule_t, layout=display_changed)

    def on_mount(self) -> None:
        self.query_one("#composer-hint", ChromeStatic).display = False
        self._refresh_top_rule()
        ta = self.query_one("#composer-input", _ComposerTextArea)
        if hasattr(ta, "placeholder"):
            ta.placeholder = self._render_placeholder()

    def on_resize(self, _event: events.Resize) -> None:
        if not self.is_mounted:
            return
        self._refresh_top_rule()
        ta = self.query_one("#composer-input", _ComposerTextArea)
        if self._current_candidates or ta.text:
            self._update_completion_hint(ta.text)

    def _effective_width(self) -> int:
        app_w = getattr(self.app.size, "width", 80) if self.is_attached else 80
        return max(20, self.content_region.width or self.size.width or app_w or 80)

    def _render_top_rule(self) -> Text:
        base = render_composer_rule(
            self._rule_world,
            self._rule_turn,
            cols=self._effective_width(),
            tick=self._rule_tick,
            multiline=self._multiline,
            active_elicitation=self._rule_elicitation,
            no_color=self._no_color,
        )
        draft_text = ""
        cur_offset: int | None = None
        if self.is_mounted:
            with suppress(NoMatches):
                ta = self.query_one("#composer-input", _ComposerTextArea)
                draft_text = ta.text
                cur_offset = self._cursor_offset(ta)
        pill = format_draft_pill(
            draft_text,
            no_color=self._no_color,
            cursor_offset=cur_offset,
            missing_refs=self._missing_file_refs,
            file_aliases=self._file_aliases,
        )
        if pill is None:
            return base
        if not base.plain:
            out = Text("  ")
            out.append_text(pill)
            return out
        out = base.copy()
        out.append(" · ", style=resolve_style("muted"))
        out.append_text(pill)
        return out

    def update_phase_rule(
        self,
        world: WorldStateSnapshot,
        turn: TurnRecord | None,
        *,
        tick: int = 0,
        active_elicitation: ElicitationSheetRequest | None = None,
    ) -> None:
        self._rule_world = world
        self._rule_turn = turn
        self._rule_tick = tick
        self._rule_elicitation = active_elicitation
        if self.is_mounted:
            self._refresh_top_rule()
            self._update_prompt()

    def set_ctrl_x_pending(self, active: bool) -> None:
        if self._ctrl_x_pending == active and self.is_mounted:
            return
        self._ctrl_x_pending = active
        if self.is_mounted:
            self._update_prompt()

    def _render_prompt(self, input_text: str | None = None) -> Text:
        g = resolve_glyph_set()
        prompt_glyph = g.prompt_multiline if self._multiline else g.prompt
        if self._ctrl_x_pending:
            return Text("^x", style=resolve_style("structure"))
        if self._navigating_transcript:
            return Text(f"{prompt_glyph}", style=resolve_style("structure"))
        if input_text is None:
            input_text = ""
            if self.is_mounted:
                with suppress(Exception):
                    input_text = self.query_one("#composer-input", _ComposerTextArea).text
        is_bang = input_text.lstrip().startswith("!")
        if (
            not is_bang
            and not self._busy
            and not input_text
            and bool(getattr(self._rule_world, "external_wake_active", False))
        ):
            return Text(f"{g.queued}", style=resolve_style("role.peer"))
        slot = (
            ("state.fail" if self._busy else "state.critical")
            if is_bang
            else ("muted" if self._busy else "role.user_strong")
        )
        return Text(f"{prompt_glyph}", style=resolve_style(slot))

    def _update_prompt(self, input_text: str | None = None) -> None:
        prompt = self._render_prompt(input_text)
        prompt_key = (prompt.plain, str(prompt.style))
        if prompt_key == self._last_prompt_key:
            return
        prev_len = len(self._last_prompt_key[0]) if self._last_prompt_key is not None else -1
        self._last_prompt_key = prompt_key
        needs_layout = prev_len != -1 and len(prompt.plain) != prev_len
        self.query_one("#composer-prompt", ChromeStatic).update(prompt, layout=needs_layout)

    def _render_placeholder(self) -> str:
        if self._navigating_transcript:
            is_ascii = resolve_glyph_set().prompt == ">"
            focused = self.app.focused
            if isinstance(focused, AssistantProseWidget):
                action = "c copy"
            elif isinstance(focused, ExpandableCard):
                action = "Enter toggle" if is_ascii else "←→ toggle"
            else:
                action = "Enter load earlier"
            if is_ascii:
                return f"up/dn navigate . {action} . Shift+Down prompt"
            return f"↑↓ navigate · {action} · ⇧↓ prompt"
        if not self._busy:
            return ""
        return busy_input_hint(
            choice=self._steering_choice, ascii_mode=resolve_glyph_set().prompt == ">"
        )

    @property
    def image_paste_enabled(self) -> bool:
        return self._enable_clipboard_image_paste

    def set_image_paste_enabled(self, enabled: bool) -> None:
        self._enable_clipboard_image_paste = enabled

    def set_multiline(self, multiline: bool) -> None:
        if self._multiline == multiline and self.is_mounted:
            self._update_prompt()
            return
        self._multiline = multiline
        if self.is_mounted:
            self._update_prompt()
            self._refresh_top_rule()

    def set_busy(self, busy: bool, *, steering_choice: SteeringChoice | None = None) -> None:
        self._busy = busy
        self._steering_choice = steering_choice
        if self.is_mounted:
            self._update_prompt()
            ta = self.query_one("#composer-input", _ComposerTextArea)
            if hasattr(ta, "placeholder"):
                ta.placeholder = self._render_placeholder()

    def set_transcript_navigation_active(self, active: bool) -> None:
        active = bool(active)
        # Moving between a response and a card changes the action hint.
        if not active and not self._navigating_transcript and self.is_mounted:
            return
        self._navigating_transcript = active
        if self.is_mounted:
            self._update_prompt()
            ta = self.query_one("#composer-input", _ComposerTextArea)
            if hasattr(ta, "placeholder"):
                ta.placeholder = self._render_placeholder()

    def invalidate_completions(self) -> None:
        """Clear stale completion candidates and cancel pending async warmup after context changes."""
        self._last_context_gen = self._completion_adapter.context_gen
        if self._async_comp_task is not None and not self._async_comp_task.done():
            self._async_comp_task.cancel()
        self._current_candidates = []
        self._completion_snapshot = None
        self._menu_idx = None
        self._force_open = False
        self._menu_dismissed_buf = None
        if self.is_mounted:
            self._render_completion_box([], None, self.text)

    def set_agents(self, agents: Sequence[str], *, cwd: Path | None = None) -> None:
        self.available_agents = list(agents)
        current_agent = getattr(self.app, "current_agent", None) if self.is_attached else None
        self._completion_adapter.update_context(
            agents=self.available_agents,
            current_agent=current_agent,
            cwd=cwd,
        )
        if self._completion_adapter.context_gen != self._last_context_gen:
            self.invalidate_completions()

    def set_completion_adapter(self, adapter: CompletionAdapter) -> None:
        self._completion_adapter = adapter
        self.invalidate_completions()

    def get_history(self) -> list[str]:
        return list(self._history)

    def set_history(self, entries: Sequence[str]) -> None:
        self._history = list(entries)
        self._history_index = None

    @property
    def text(self) -> str:
        return self.query_one("#composer-input", _ComposerTextArea).text

    @property
    def expanded_text(self) -> str:
        return self._file_aliases.expand(self.text)

    def expand_draft_with_cursor(self) -> tuple[str, int]:
        ta = self.query_one("#composer-input", _ComposerTextArea)
        cur = self._cursor_offset(ta)
        expanded, mapped = self._file_aliases.expand_text(ta.text, cursor=cur)
        return expanded, cur if mapped is None else mapped

    @staticmethod
    def _cursor_offset(ta: _ComposerTextArea) -> int:
        return ta.draft_document.get_index_from_location(ta.cursor_location)

    def mark_paste_in_progress(self) -> None:
        self._pasting = True

    def has_open_completion_menu(self) -> bool:
        return bool(self._current_candidates)

    def has_selected_completion(self) -> bool:
        return bool(self._current_candidates) and self._menu_idx is not None

    def selected_herdr_address(self) -> str:
        if self._menu_idx is None or not self._current_candidates:
            return ""
        selected = self._current_candidates[self._menu_idx]
        if selected.herdr_address and self.get_caret() == selected.end:
            return selected.herdr_address
        return ""

    def dismiss_completion_menu(self) -> bool:
        if not self._current_candidates:
            return False
        ta = self.query_one("#composer-input", _ComposerTextArea)
        self._menu_dismissed_buf = ta.text
        self._force_open = False
        self._menu_idx = None
        self._update_completion_hint(ta.text)
        return True

    def force_open_completions(self) -> None:
        self._force_open = True
        self._menu_dismissed_buf = None
        self._menu_idx = None
        ta = self.query_one("#composer-input", _ComposerTextArea)
        self._update_completion_hint(ta.text)
        self._schedule_async_warmup(ta.text[: self._cursor_offset(ta)])

    def move_completion(self, delta: int) -> None:
        if not self._current_candidates:
            return
        if self._menu_idx is None:
            self._menu_idx = 0 if delta > 0 else len(self._current_candidates) - 1
        else:
            self._menu_idx = (self._menu_idx + delta) % len(self._current_candidates)
        ta = self.query_one("#composer-input", _ComposerTextArea)
        self._render_completion_box(self._current_candidates, None, ta.text)

    def keep_sticky_path_menu(self) -> None:
        self._force_open = True
        self._menu_dismissed_buf = None
        self._menu_idx = None

    def push_history(self, entry: str) -> None:
        cleaned = entry.strip()
        if cleaned and (not self._history or self._history[-1] != cleaned):
            self._history.append(cleaned)

    def _schedule_missing_file_check(self, text: str) -> None:
        import asyncio

        expanded = self._file_aliases.expand(text)
        if "^file:" not in expanded.lower():
            if self._missing_check_task is not None and not self._missing_check_task.done():
                self._missing_check_task.cancel()
            changed = bool(self._missing_file_refs)
            self._missing_file_refs = frozenset()
            self._missing_checked_text = expanded
            if changed and self.is_mounted:
                self._refresh_top_rule()
                with suppress(NoMatches):
                    ta_clear = self.query_one("#composer-input", _ComposerTextArea)
                    ta_clear.notify_style_update()
                    ta_clear.refresh()
            return
        if expanded == self._missing_checked_text:
            return
        if self._missing_check_task is not None and not self._missing_check_task.done():
            self._missing_check_task.cancel()
        cwd = self._completion_adapter.path_index.cwd

        async def _check() -> None:
            missing = await asyncio.to_thread(resolve_missing_draft_file_refs, expanded, cwd=cwd)
            if not self.is_mounted:
                return
            try:
                ta = self.query_one("#composer-input", _ComposerTextArea)
            except NoMatches:
                return
            if self.expanded_text != expanded:
                return
            self._missing_checked_text = expanded
            if missing != self._missing_file_refs:
                self._missing_file_refs = missing
                self._refresh_top_rule()
                ta.notify_style_update()
                ta.refresh()

        with suppress(RuntimeError):
            self._missing_check_task = asyncio.create_task(_check())

    def upgrade_completion_to_attach(self) -> bool:
        if not self._current_candidates:
            return False
        ta = self.query_one("#composer-input", _ComposerTextArea)
        cur_offset = self._cursor_offset(ta)
        old_text = ta.text
        if cur_offset <= 0 or old_text[cur_offset - 1].isspace():
            return False
        cands = self._current_candidates
        eff_idx = 0 if self._menu_idx is None else (self._menu_idx % len(cands))
        active_cand = cands[eff_idx]
        if not (active_cand.start <= cur_offset <= active_cand.end):
            return False
        dir_check = getattr(CompletionAdapter, "is_directory_upgrade_target", None)
        is_dir_target = (
            bool(dir_check(old_text, cur_offset, cands, self._menu_idx))
            if callable(dir_check)
            else CompletionAdapter.is_directory_candidate(active_cand)
        )
        if is_dir_target:
            toast_fn = getattr(self.app, "set_toast", None) if self.is_attached else None
            if callable(toast_fn):
                toast_fn("^A attaches files only")
            return True
        edit = CompletionAdapter.resolve_attach_upgrade(old_text, cur_offset, cands, self._menu_idx)
        if edit is None:
            return False
        rep_start, rep_end, replacement = edit
        self._menu_idx = None
        self._menu_dismissed_buf = None
        self._force_open = False
        ta.replace_draft(rep_start, rep_end, replacement)
        self._schedule_missing_file_check(ta.text)
        self._update_completion_hint(ta.text)
        if self.is_mounted:
            self._refresh_top_rule()
        toast_fn = getattr(self.app, "set_toast", None) if self.is_attached else None
        if callable(toast_fn):
            toast_fn("attached as ^file: · Ctrl+Z undo")
        return True

    def insert_token_at_cursor(self, token: str, *, replace_from: int | None = None) -> None:
        ta = self.query_one("#composer-input", _ComposerTextArea)
        if replace_from is None:
            start, end = sorted(map(ta.draft_document.get_index_from_location, ta.selection))
        else:
            start, end = replace_from, self._cursor_offset(ta)
        lead = " " if start > 0 and not ta.text[start - 1].isspace() else ""
        self._menu_idx = None
        self._menu_dismissed_buf = None
        self._force_open = False
        ta.replace_draft(start, end, lead + token)
        self._update_completion_hint(ta.text)
        if self.is_mounted:
            self._refresh_top_rule()
            self._update_prompt(ta.text)

    def get_caret(self) -> int:
        ta = self.query_one("#composer-input", _ComposerTextArea)
        return self._cursor_offset(ta)

    def apply_external_edit(self, value: str, cursor: int | None = None) -> None:
        ta = self.query_one("#composer-input", _ComposerTextArea)
        self._menu_idx = None
        self._menu_dismissed_buf = None
        self._force_open = False
        ta.load_text(value, undoable=True, cursor=cursor)
        self._update_completion_hint(ta.text)
        if self.is_mounted:
            self._refresh_top_rule()
            self._update_prompt(ta.text)

    def accept_completion(self) -> bool:
        ta = self.query_one("#composer-input", _ComposerTextArea)
        cur_offset = self._cursor_offset(ta)
        before = ta.text[:cur_offset]
        current_agent = getattr(self.app, "current_agent", None) if self.is_attached else None
        self._completion_adapter.update_context(
            agents=self.available_agents, current_agent=current_agent
        )
        if self._completion_adapter.context_gen != self._last_context_gen:
            self._last_context_gen = self._completion_adapter.context_gen
            self._current_candidates = []
            self._completion_snapshot = None
            self._menu_idx = None
        cands = self._current_candidates
        if not cands:
            cands, _ = self._completion_adapter.query(
                CompletionQuery(text_before_cursor=before, requested=True, inserted=False)
            )
        if not cands:
            if before and self._completion_adapter.needs_async_warmup(before, requested=True):
                self._force_open = True
                self._schedule_async_warmup(before)
                return True
            return False
        old_text = ta.text
        edit = self._completion_adapter.accept_edit(old_text, cur_offset, cands, self._menu_idx)
        if edit is None:
            return False
        rep_start, rep_end, replacement = edit
        keep_dir_drill = should_keep_completion_dir_drill(cands, self._menu_idx, replacement)
        self._menu_idx = None
        self._menu_dismissed_buf = None
        self._force_open = bool(keep_dir_drill)
        compact = not keep_dir_drill and "^file:" in replacement.lower()
        if compact or old_text[rep_start:rep_end] != replacement:
            ta.replace_draft(rep_start, rep_end, replacement, compact=compact)
        else:
            ta.move_cursor(ta.draft_document.get_location_from_index(rep_end))
        self._update_completion_hint(ta.text)
        self._schedule_async_warmup(ta.text[: self._cursor_offset(ta)])
        return True

    def set_text(self, value: str, *, snapshot: DraftAliasSnapshot | None = None) -> None:
        ta = self.query_one("#composer-input", _ComposerTextArea)
        ta.load_text(value, snapshot=snapshot)
        self._update_completion_hint(ta.text)
        if self.is_mounted:
            self._refresh_top_rule()
            self._update_prompt(ta.text)

    def clear_text(self, *, undoable: bool = False) -> None:
        self._menu_idx = None
        self._menu_dismissed_buf = None
        self._force_open = False
        if undoable:
            ta = self.query_one("#composer-input", _ComposerTextArea)
            if ta.text:
                ta.history.checkpoint()
                ta.replace("", (0, 0), ta.document.end)
                ta.history.checkpoint()
            self._update_completion_hint("")
            if self.is_mounted:
                self._refresh_top_rule()
                self._update_prompt("")
        else:
            self.set_text("")
        self._history_index = None

    def clear_attachments(self) -> bool:
        if not self.is_mounted:
            return False
        return self.query_one("#composer-input", _ComposerTextArea).clear_attachments()

    def paste_clipboard_image(self) -> None:
        if not self.is_mounted:
            return
        ta = self.query_one("#composer-input", _ComposerTextArea)
        ta.run_worker(ta._paste_clipboard_image_async(), exclusive=False)

    def focus_input(self) -> None:
        if self.is_mounted:
            self.query_one("#composer-input", _ComposerTextArea).focus()

    def on_text_area_selection_changed(self, event: TextArea.SelectionChanged) -> None:
        ta = event.text_area
        if not isinstance(ta, _ComposerTextArea):
            return
        # TextArea.Changed does not fire on cursor movement or mouse clicks.
        before = ta.text[: self._cursor_offset(ta)]
        if (
            self._current_candidates and self._current_candidates[0].herdr_address
        ) or herdr_reference(before):
            self._update_completion_hint(ta.text)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id == "composer-input":
            text = event.text_area.text
            if self._pasting:
                self._pasting = False
                self._menu_dismissed_buf = text
            else:
                self._menu_dismissed_buf = None
            self._menu_idx = None
            ta_cur = event.text_area
            if self._force_open and isinstance(ta_cur, _ComposerTextArea):
                cur_pos = self._cursor_offset(ta_cur)
                if not text or (cur_pos > 0 and text[cur_pos - 1].isspace()):
                    self._force_open = False
            self._schedule_missing_file_check(text)
            self._update_completion_hint(text)
            self._refresh_top_rule()
            self._update_prompt(text)
            had_text = bool(text)
            if had_text != self._last_had_text:
                self._last_had_text = had_text
                refresh_bar = (
                    getattr(self.app, "_refresh_header_and_phase", None)
                    if self.is_attached
                    else None
                )
                if callable(refresh_bar):
                    refresh_bar()
            ta = event.text_area
            if isinstance(ta, _ComposerTextArea):
                self._schedule_async_warmup(text[: self._cursor_offset(ta)])

    def _apply_completion_results(
        self,
        cands: list[CompletionCandidate],
        ghost: str | None,
        *,
        text: str,
        before: str,
    ) -> None:
        if self._menu_dismissed_buf == text and not self._force_open:
            cands = []
        if (
            len(cands) == 1
            and not self._force_open
            and cands[0].text.rstrip(" ") == before[cands[0].start : cands[0].end]
        ):
            cands = []
        self._current_candidates = cands
        self._completion_snapshot = (text, len(before)) if cands else None
        if cands:
            if cands[0].is_reference and self._menu_idx is None:
                self._menu_idx = 0
            if self._menu_idx is not None:
                self._menu_idx = self._menu_idx % len(cands)
        else:
            self._menu_idx = None
        self._render_completion_box(cands, ghost, text)

    def _schedule_async_warmup(self, before: str) -> None:
        import asyncio

        if self._async_comp_task is not None and not self._async_comp_task.done():
            self._async_comp_task.cancel()
        if not before or not self._completion_adapter.needs_async_warmup(
            before, requested=self._force_open
        ):
            return
        ta = self.query_one("#composer-input", _ComposerTextArea)
        snap = ta.text
        snap_cur = self._cursor_offset(ta)
        snap_gen = self._completion_adapter.context_gen
        req = self._force_open

        async def _warm() -> None:
            await asyncio.sleep(0.06)
            if (
                not self.is_mounted
                or ta.text != snap
                or self._cursor_offset(ta) != snap_cur
                or self._completion_adapter.context_gen != snap_gen
            ):
                return
            cands, ghost = await self._completion_adapter.refresh(
                CompletionQuery(text_before_cursor=before, requested=req)
            )
            if (
                self.is_mounted
                and ta.text == snap
                and self._cursor_offset(ta) == snap_cur
                and self._completion_adapter.context_gen == snap_gen
            ):
                self._last_context_gen = snap_gen
                self._apply_completion_results(cands, ghost, text=ta.text, before=before)

        with suppress(RuntimeError):
            self._async_comp_task = asyncio.create_task(_warm())

    def _update_completion_hint(self, text: str) -> None:
        if not self.is_mounted:
            return
        try:
            ta = self.query_one("#composer-input", _ComposerTextArea)
        except NoMatches:
            return
        cur_offset = self._cursor_offset(ta)
        before = text[:cur_offset]
        if not self._force_open and not self._current_candidates:
            try:
                hint = self.query_one("#composer-hint", ChromeStatic)
            except NoMatches:
                return
            if not hint.display and (not text or not _has_completion_trigger(before)):
                return
        current_agent = getattr(self.app, "current_agent", None) if self.is_attached else None
        self._completion_adapter.update_context(
            agents=self.available_agents, current_agent=current_agent
        )
        self._last_context_gen = self._completion_adapter.context_gen
        if not text and not self._force_open:
            self._current_candidates = []
            self._completion_snapshot = None
            self._render_completion_box([], None, text)
            return
        cands, ghost = self._completion_adapter.query(
            CompletionQuery(
                text_before_cursor=before,
                requested=self._force_open,
                inserted=not self._force_open,
            )
        )
        self._apply_completion_results(cands, ghost, text=text, before=before)
        if not cands and herdr_reference(before) and self._menu_dismissed_buf != text:
            self._schedule_async_warmup(before)

    def _render_completion_box(
        self,
        cands: Sequence[CompletionCandidate],
        ghost: str | None,
        text: str,
    ) -> None:
        if not self.is_mounted:
            return
        try:
            hint = self.query_one("#composer-hint", ChromeStatic)
        except NoMatches:
            return
        if bool(cands) != bool(self._completion_menu_rows):
            editor = self.query_one("#composer-input", _ComposerTextArea)
            editor.styles.max_height = COMPLETION_DRAFT_ROWS if cands else None
            self.call_after_refresh(editor.scroll_cursor_visible)
        cols = max(32, self._effective_width())
        if cands:
            natural_rows = min(7, len(cands) + 1 + (1 if len(cands) > 6 else 0))
            self._completion_menu_rows = min(7, max(self._completion_menu_rows, natural_rows))
            rendered = layout_frame(
                completion_frame(
                    cands,
                    self._menu_idx,
                    cols=cols,
                    min_rows=self._completion_menu_rows,
                ),
                cols,
                max_rows=7,
                glyphs=resolve_glyph_set(),
                no_color=self._no_color,
            )
            out = Text()
            for idx, (ln, _) in enumerate(rendered):
                if idx > 0:
                    out.append("\n")
                out.append_text(ln)
            out_key = _text_cache_key(out)
            if hint.display and out_key == self._last_hint_key:
                return
            self._last_hint_key = out_key
            hint.display = True
            hint.update(out)
            return
        self._completion_menu_rows = 0
        if ghost and "\n" not in text:
            muted_s = resolve_style("muted", no_color=self._no_color)
            if ghost.startswith(" "):
                out = Text("  ", style=muted_s)
                out.append(text, style=resolve_style("strong", no_color=self._no_color))
                out.append(ghost, style=muted_s)
            else:
                out = Text(f"  {ghost}", style=muted_s)
            out_key = _text_cache_key(out)
            if hint.display and out_key == self._last_hint_key:
                return
            self._last_hint_key = out_key
            hint.display = True
            hint.update(out)
            return
        if not hint.display and self._last_hint_key is None:
            return
        self._last_hint_key = None
        if hint.display:
            hint.display = False
        hint.update("", layout=False)

    def request_completion(self) -> None:
        # Run inline in the key handler so follow-up keys in the same burst see the completion.
        ta = self.query_one("#composer-input", _ComposerTextArea)
        # Inline Tab can overtake TextArea.Changed. Candidate replacement spans
        # and the selected row are only valid for the draft and caret that produced them.
        if self._completion_snapshot is not None and self._completion_snapshot != (
            ta.text,
            self._cursor_offset(ta),
        ):
            self.invalidate_completions()
        # 1. Completion menu open -> accept selected item.
        if self.has_open_completion_menu():
            self.accept_completion()
            return
        # 2. Draft empty & menu closed -> enter transcript nav at the current viewport
        #    (if no cards exist, open completions so fresh sessions still discover `/` commands).
        if not ta.text.strip():
            focus_latest = getattr(self.app, "action_focus_or_toggle_latest", None)
            if callable(focus_latest) and focus_latest():
                return
            self.force_open_completions()
            return
        # 3. Cursor on completable token -> complete / open completion menu.
        if self.accept_completion():
            return
        # 4. Draft non-empty with nothing to complete -> no-op + dim hint/toast.
        toast_fn = getattr(self.app, "set_toast", None)
        if callable(toast_fn):
            is_ascii = resolve_glyph_set().prompt == ">"
            hint = (
                "nothing to complete . shift+up transcript"
                if is_ascii
                else "nothing to complete · shift+↑ transcript"
            )
            toast_fn(hint, duration_s=1.8)

    def step_history(self, direction: Literal["up", "down"]) -> None:
        # Run inline in the key handler so edits right after Up/Down apply to the recalled entry.
        ta = self.query_one("#composer-input", _ComposerTextArea)
        if direction == "up" and not ta.text and self.is_attached:
            pop_fn = getattr(self.app, "pop_last_user_queued_input", None)
            if callable(pop_fn):
                popped = pop_fn()
                if isinstance(popped, str):
                    self.apply_external_edit(popped, len(popped))
                    return
        if not self._history:
            return
        if direction == "up":
            if self._history_index is None:
                self._draft_before_history = ta.text
                self._aliases_before_history = self._file_aliases.clone()
                self._history_index = len(self._history) - 1
            elif self._history_index > 0:
                self._history_index -= 1
            self.set_text(self._history[self._history_index])
        else:
            if self._history_index is None:
                return
            if self._history_index < len(self._history) - 1:
                self._history_index += 1
                self.set_text(self._history[self._history_index])
            else:
                self._history_index = None
                self.set_text(self._draft_before_history, snapshot=self._aliases_before_history)

    def submit(self) -> None:
        # Clear in the key handler, not a later message: the next draft may
        # already be arriving in the same terminal read as the Enter key.
        cleaned = self._file_aliases.expand(self.text).strip()
        if not cleaned:
            return
        if not self._history or self._history[-1] != cleaned:
            self._history.append(cleaned)
        self._history_index = None
        self.clear_text()
        self.post_message(self.Submitted(cleaned))


def render_header_line(
    store: SessionActivityStore,
    *,
    width: int,
    toast: str = "",
) -> Text:
    """Render the calm 1-line ANSI-16 workbench header bar."""
    world = store.world
    g = resolve_glyph_set()
    tier = width_tier(width)
    out = Text()
    agent_color = agent_identity_color(world.agent_name)
    out.append(f" {world.agent_name}", style=resolve_style(f"bold {agent_color}"))
    if world.model:
        out.append(f" · {world.model}", style=resolve_style("muted"))
    if world.phase != "idle":
        out.append(f" · {g.running} {world.phase}", style=resolve_style("state.running"))
    else:
        out.append(f" · {g.idle} idle", style=resolve_style("muted"))

    if world.mcp_servers and tier in ("m", "l"):
        out.append(" · mcp ", style=resolve_style("muted"))
        for srv in list(world.mcp_servers.values())[:6]:
            dot_slot = (
                "role.assistant" if srv.state in ("connected", "on-demand") else "state.attention"
            )
            out.append(g.done_dot, style=resolve_style(dot_slot))

    if world.context_used_pct is not None and tier in ("m", "l"):
        gauge = render_context_gauge(world.context_used_pct, tier=tier)
        out.append(f" · {gauge} {world.context_used_pct:.0f}%", style=resolve_style("muted"))

    if toast:
        out.append(f" · {toast}", style=resolve_style("state.attention"))
    return out
