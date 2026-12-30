"""Pure interactive bottom sheet for plugin tool-call review (``ToolReviewSheet``)."""

from __future__ import annotations

from itertools import accumulate
from typing import TYPE_CHECKING, Literal

from rich.cells import chop_cells
from rich.text import Text

from fast_agent.human_input.tool_review_prompt import (
    ToolReviewDecision,
    ToolReviewItem,
    ToolReviewOutcome,
    ToolReviewRequest,
    ToolReviewSessionRules,
    ToolReviewVerdict,
    default_session_pattern,
)
from fast_agent.ui.live.sheet_host import (
    InputEvent,
    InteractiveSheet,
    PasteEvent,
    SheetDetail,
    SheetFrame,
    SheetRow,
    SheetStep,
    TextEvent,
    apply_single_line_edit_key,
    compact_viewport,
    detail_scroll_delta,
)
from fast_agent.ui.live.styles import (
    GlyphSet,
    highlight_code_ansi16,
    resolve_glyph_set,
    resolve_style,
)
from fast_agent.ui.sheet_hints import (
    PRIO_ACTION,
    SheetHint,
    action_hint,
    enter_hint,
    esc_hint,
    move_hint,
    scroll_hint,
)
from fast_agent.ui.tool_previews import ToolArgsPreview, build_tool_args_preview
from fast_agent.utils.tool_names import normalize_tool_name

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping
    from pathlib import Path

_DETAIL_SCROLL_STEP = 3
_DETAIL_PAGE_STEP = 10


class ToolReviewSheet(InteractiveSheet[ToolReviewOutcome]):
    """Interactive review sheet for single or batched plugin tool calls."""

    def __init__(
        self,
        request: ToolReviewRequest,
        *,
        previews: Mapping[str, ToolArgsPreview] | None = None,
        rules: ToolReviewSessionRules | None = None,
        cwd: Path | None = None,
        edit_fn: Callable[[str], Awaitable[str | None]] | None = None,
        glyphs: GlyphSet | None = None,
        no_color: bool = False,
    ) -> None:
        self.request = request
        self._items: tuple[ToolReviewItem, ...] = tuple(request.items)
        self._rules = rules  # retained for signature compatibility; rules are committed by caller
        self._cwd = cwd
        self._edit_fn = edit_fn
        self._glyphs = glyphs or resolve_glyph_set()
        self._no_color = no_color

        built_previews: dict[str, ToolArgsPreview] = {}
        for item in self._items:
            cid = item.call.id
            if previews is not None and cid in previews:
                built_previews[cid] = previews[cid]
            else:
                built_previews[cid] = build_tool_args_preview(
                    item.call.name,
                    item.call.arguments,
                    server_name=item.call.server_name,
                    cwd=cwd,
                )
        self._previews = built_previews

        self._cursor = 0
        self._verdicts: dict[str, ToolReviewVerdict] = {}
        self._notes: dict[str, str] = {}
        self._mode: Literal["browse", "note"] = "browse"
        self._note_buf = ""
        self._note_caret = 0
        self._preview_scroll = 0
        self._compact_cols: int | None = None
        self._status = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"
        max_detail_lines = max(
            (len(self._build_detail_lines(it, built_previews[it.call.id])) for it in self._items),
            default=1,
        )
        mid_rows = max(len(self._items), 1 + max_detail_lines)
        self._min_rows = min(26, max(7, 4 + mid_rows))

    @property
    def mode(self) -> Literal["browse", "note"]:
        return self._mode

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def preview_scroll(self) -> int:
        return self._preview_scroll

    def set_viewport(self, cols: int, rows: int) -> None:
        compact_cols = cols if compact_viewport(cols, rows) else None
        if compact_cols != self._compact_cols:
            self._compact_cols = compact_cols
            self._preview_scroll = 0

    def _focused_item(self) -> ToolReviewItem | None:
        if not self._items:
            return None
        return self._items[self._cursor % len(self._items)]

    def _base_tool_name(self, item: ToolReviewItem) -> str:
        return normalize_tool_name(item.call.name) or item.call.name

    def _build_detail_lines(
        self,
        item: ToolReviewItem,
        preview: ToolArgsPreview,
    ) -> list[Text]:
        lines: list[Text] = []
        muted_s = resolve_style("muted", no_color=self._no_color)
        attn_s = resolve_style("state.attention", no_color=self._no_color)
        crit_s = resolve_style("state.critical", no_color=self._no_color)
        fail_s = resolve_style("state.fail", no_color=self._no_color)

        if item.reason:
            reason_style = crit_s if item.severity == "critical" else attn_s
            reason_line = Text()
            reason_line.append("reason  ", style=muted_s)
            reason_line.append(item.reason, style=reason_style)
            lines.append(reason_line)

        existing_note = self._notes.get(item.call.id)
        if existing_note and self._mode != "note":
            note_line = Text()
            note_line.append("note    ", style=muted_s)
            note_line.append(existing_note, style=fail_s)
            lines.append(note_line)

        if lines:
            lines.append(Text(""))

        if preview.shell_command is not None:
            cmd_highlighted = highlight_code_ansi16(
                preview.shell_command, "bash", no_color=self._no_color
            )
            lines.extend(cmd_highlighted.split("\n"))
            if preview.file_edit is not None:
                lines.append(Text(""))
                lines.append(Text("── embedded patch preview ──", style=muted_s))
                diff_text = "\n".join(preview.file_edit.diff_lines)
                if diff_text:
                    highlighted = highlight_code_ansi16(diff_text, "diff", no_color=self._no_color)
                    lines.extend(highlighted.split("\n"))
                if preview.file_edit.truncated_lines > 0:
                    lines.append(
                        Text(
                            f"{self._glyphs.elision} {preview.file_edit.truncated_lines} more lines truncated",
                            style=muted_s,
                        )
                    )
        elif preview.file_edit is not None:
            diff_text = "\n".join(preview.file_edit.diff_lines)
            if diff_text:
                highlighted = highlight_code_ansi16(diff_text, "diff", no_color=self._no_color)
                lines.extend(highlighted.split("\n"))
            else:
                lines.append(Text("(no diff lines)", style=muted_s))
            if preview.file_edit.truncated_lines > 0:
                lines.append(
                    Text(
                        f"{self._glyphs.elision} {preview.file_edit.truncated_lines} more lines truncated",
                        style=muted_s,
                    )
                )
        elif preview.json_lines:
            json_text = "\n".join(preview.json_lines)
            highlighted = highlight_code_ansi16(json_text, "json", no_color=self._no_color)
            lines.extend(highlighted.split("\n"))
        else:
            lines.append(Text("{}", style=muted_s))

        return lines

    def _session_pattern_for(self, item: ToolReviewItem) -> str | None:
        return default_session_pattern(item, cwd=self._cwd)

    def _build_detail(self, item: ToolReviewItem, pattern: str | None) -> SheetDetail:
        preview = self._previews[item.call.id]
        base_tool = self._base_tool_name(item)
        provenance = item.call.server_name or "local"
        detail_lines = self._build_detail_lines(item, preview)
        if self._compact_cols is not None:
            title, meta = base_tool, provenance
            if pattern is not None:
                detail_lines.append(Text(f"Session: {pattern}"))
            # Leave room for the right margin and the drawer's indentation. Fold
            # styled text instead of clipping the right edge of tool arguments.
            width = max(8, self._compact_cols - 3)
            wrapped: list[Text] = []
            for line in detail_lines:
                for part in line.split("\n", allow_blank=True):
                    part.expand_tabs()
                    chunks = chop_cells(part.plain, width)
                    wrapped.extend(part.divide(accumulate(map(len, chunks[:-1]))))
            detail_lines = wrapped
        else:
            title = (
                f"{base_tool} · {preview.subject}" if preview.subject != base_tool else base_tool
            )
            if preview.shell_command is not None and preview.file_edit is not None:
                meta = f"{provenance} · shell + patch ({preview.file_edit.summary})"
            elif preview.file_edit is not None:
                meta = f"{provenance} · {preview.file_edit.summary}"
            else:
                meta = f"{provenance} · json args"

            if len(self._items) > 1 and pattern is not None:
                pat_disp = (
                    pattern if len(pattern) <= 32 else f"{pattern[:31]}{self._glyphs.elision}"
                )
                meta = f"{meta} · always: {pat_disp}"

        self._preview_scroll = max(0, min(self._preview_scroll, len(detail_lines) - 1))
        return SheetDetail(
            lines=tuple(detail_lines),
            title=title,
            meta=meta,
            scroll=self._preview_scroll,
            keep_at_narrow=True,
        )

    def frame(self) -> SheetFrame:
        g = self._glyphs
        total = len(self._items)
        is_single = total == 1
        focused = self._focused_item()

        if self.request.title:
            title = self.request.title
        elif is_single and focused is not None:
            title = f"review · {self._base_tool_name(focused)}"
        else:
            title = f"review · {total} tool calls"

        decided_count = len(self._verdicts)
        remaining_count = max(0, total - decided_count)
        if is_single:
            summary = f"{self.request.plugin_name} · 1 call"
        else:
            summary = (
                f"{self.request.plugin_name} · {decided_count} decided · {remaining_count} left"
            )

        rows: list[SheetRow] = []
        for idx, item in enumerate(self._items):
            cid = item.call.id
            preview = self._previews[cid]
            base_tool = self._base_tool_name(item)
            verdict = self._verdicts.get(cid)
            is_focused = idx == self._cursor

            if self._mode == "note" and is_focused:
                state_glyph = g.needs_you
                state_slot = "state.attention"
                badge = "note…"
                badge_slot = "state.attention"
            elif verdict == "approve":
                state_glyph = g.done
                state_slot = "state.ok_tick"
                badge = "approve"
                badge_slot = "state.ok_tick"
            elif verdict == "approve_session":
                state_glyph = g.done
                state_slot = "state.ok_tick"
                badge = "always"
                badge_slot = "state.ok_tick"
            elif verdict == "deny":
                state_glyph = g.fail
                state_slot = "state.fail"
                badge = "deny"
                badge_slot = "state.fail"
            elif verdict == "deny_with_note":
                state_glyph = g.fail
                state_slot = "state.fail"
                badge = "note"
                badge_slot = "state.fail"
            elif is_focused:
                state_glyph = g.needs_you
                state_slot = "state.attention"
                badge = "pending"
                badge_slot = "muted"
            else:
                state_glyph = g.idle
                state_slot = "muted"
                badge = "pending"
                badge_slot = "muted"

            subject = preview.subject if preview.subject != base_tool else ""
            is_path_subject = bool(subject) and (
                "/" in subject or "\\" in subject or preview.file_edit is not None
            )
            rows.append(
                SheetRow(
                    key=cid,
                    label=base_tool,
                    meta=subject,
                    badge=badge,
                    badge_slot=badge_slot,
                    state_glyph=state_glyph,
                    state_slot=state_slot,
                    elide_meta_left=is_path_subject,
                )
            )

        pattern = self._session_pattern_for(focused) if focused is not None else None
        detail = self._build_detail(focused, pattern) if focused is not None else None
        compact = self._compact_cols is not None
        compact_actions: list[SheetHint] = []

        input_value: tuple[str, int] | None = None
        status = self._status
        status_kind: Literal["info", "warning", "error"] = self._status_kind

        hint_items: list[SheetHint]
        if self._mode == "note" and focused is not None:
            input_value = (self._note_buf, self._note_caret)
            if not status:
                status = (
                    "Deny with note · sent to model"
                    if compact
                    else f"Deny with note for {self._base_tool_name(focused)} (sent to model)"
                )
                status_kind = "warning"
            if compact:
                hint_items = [esc_hint("back")]
                if self._edit_fn is not None:
                    hint_items.append(action_hint("ctrl+e", "Editor"))
                hint_items.append(enter_hint("Deny + note"))
            else:
                hint_items = [enter_hint("deny + note")]
                if self._edit_fn is not None:
                    hint_items.append(action_hint("ctrl+e", "$EDITOR"))
                hint_items.append(esc_hint("back"))
        elif compact:
            hint_items = [esc_hint("cancel")]
            if focused is not None:
                hint_items.extend(
                    [
                        action_hint("n", "Deny", priority=PRIO_ACTION),
                        action_hint("r", "Note", priority=PRIO_ACTION),
                    ]
                )
                if pattern is not None:
                    hint_items.append(action_hint("a", "Allow session"))
                hint_items.append(enter_hint("Approve"))
                if not is_single:
                    compact_actions.extend([action_hint("↑", "Prev"), action_hint("↓", "Next")])
        else:
            hint_items = (
                [enter_hint("approve")] if is_single else [move_hint("call"), enter_hint("approve")]
            )
            if pattern is not None:
                pat_disp = pattern if len(pattern) <= 32 else f"{pattern[:31]}{g.elision}"
                hint_items.append(
                    action_hint("a", f"always ({pat_disp})" if is_single else "always")
                )
            hint_items.extend([action_hint("n", "deny"), action_hint("r", "note")])
            if not is_single:
                hint_items.append(action_hint("Y/N", "all"))
            hint_items.extend([scroll_hint(), esc_hint("cancel")])

        if compact and detail is not None:
            compact_actions.extend(
                [action_hint("shift+↑", "Args ↑"), action_hint("shift+↓", "Args ↓")]
            )

        return SheetFrame(
            title=title,
            summary=summary,
            rows=tuple(rows),
            cursor=self._cursor if rows else -1,
            input_value=input_value,
            input_placeholder="Optional denial note" if compact else "",
            detail=detail,
            status=status,
            status_kind=status_kind,
            hints=tuple(hint_items),
            compact_controls=compact,
            compact_actions=tuple(compact_actions),
            empty_message="(no tool calls to review)",
            tall=True,
            min_rows=self._min_rows,
        )

    def _finish(self) -> SheetStep[ToolReviewOutcome]:
        decisions: dict[str, ToolReviewDecision] = {}
        approved = 0
        denied = 0
        noted = 0

        for item in self._items:
            cid = item.call.id
            verdict: ToolReviewVerdict = self._verdicts.get(cid, "deny")
            note = self._notes.get(cid) if verdict == "deny_with_note" else None
            decisions[cid] = ToolReviewDecision(
                call_id=cid,
                verdict=verdict,
                note=note,
                auto=False,
            )
            if verdict in ("approve", "approve_session"):
                approved += 1
            else:
                denied += 1
                if verdict == "deny_with_note" and note:
                    noted += 1

        parts = [f"review · {self.request.plugin_name}"]
        if approved:
            parts.append(f"{approved} approved")
        if denied:
            deny_part = f"{denied} denied ({noted} with note)" if noted else f"{denied} denied"
            parts.append(deny_part)
        if not approved and not denied:
            parts.append("0 calls")
        receipt = " · ".join(parts)

        return SheetStep(
            done=True,
            result=ToolReviewOutcome(decisions=decisions, available=True),
            receipt=receipt,
        )

    def _next_undecided_index(self, start: int) -> int | None:
        total = len(self._items)
        if total == 0:
            return None
        for offset in range(1, total + 1):
            idx = (start + offset) % total
            if self._items[idx].call.id not in self._verdicts:
                return idx
        return None

    def _record_verdict(
        self,
        verdict: ToolReviewVerdict,
        *,
        note: str | None = None,
    ) -> SheetStep[ToolReviewOutcome]:
        focused = self._focused_item()
        if focused is None:
            return self._finish()
        cid = focused.call.id
        self._verdicts[cid] = verdict
        if verdict == "deny_with_note" and note is not None:
            self._notes[cid] = note
        elif verdict != "deny_with_note":
            self._notes.pop(cid, None)

        self._status = ""
        self._status_kind = "info"

        if len(self._items) <= 1 or len(self._verdicts) >= len(self._items):
            return self._finish()

        next_idx = self._next_undecided_index(self._cursor)
        if next_idx is not None:
            self._cursor = next_idx
            self._preview_scroll = 0
        return SheetStep()

    async def _open_external_editor(self) -> None:
        if self._edit_fn is None:
            return
        edited = await self._edit_fn(self._note_buf)
        if edited is not None:
            cleaned = " ".join(edited.splitlines()).strip()
            self._note_buf = cleaned
            self._note_caret = len(cleaned)
            self._status = ""
            self._status_kind = "info"

    def _insert_note_text(self, text: str) -> None:
        cleaned = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
        if not cleaned:
            return
        pos = max(0, min(self._note_caret, len(self._note_buf)))
        self._note_buf = f"{self._note_buf[:pos]}{cleaned}{self._note_buf[pos:]}"
        self._note_caret = pos + len(cleaned)

    def _handle_note_event(self, event: InputEvent) -> SheetStep[ToolReviewOutcome] | None:
        if isinstance(event, (TextEvent, PasteEvent)):
            self._insert_note_text(event.text)
            self._status = ""
            return SheetStep()

        name = event.name
        if self._compact_cols is not None:
            scroll_delta = detail_scroll_delta(event, line_step=1)
            if scroll_delta is not None:
                self._scroll_detail(scroll_delta)
                return SheetStep()

        if name == "escape":
            self._mode = "browse"
            self._status = ""
            self._status_kind = "info"
            return SheetStep()

        if name == "enter":
            note_text = self._note_buf.strip()
            self._mode = "browse"
            if not note_text:
                return self._record_verdict("deny", note=None)
            return self._record_verdict("deny_with_note", note=note_text)

        if name == "ctrl_e":
            if self._edit_fn is not None:
                return SheetStep(effect=self._open_external_editor)
            self._status = "External editor unavailable."
            self._status_kind = "warning"
            return SheetStep()

        if name == "space":
            self._insert_note_text(" ")
            return SheetStep()

        if name == "ctrl_c":
            self._mode = "browse"
            return self._finish()

        edited = apply_single_line_edit_key(self._note_buf, self._note_caret, name)
        if edited is not None:
            self._note_buf, self._note_caret, _ = edited
            return SheetStep()

        if name == "ctrl_d":
            self._mode = "browse"
            return self._finish()

        return SheetStep()

    def _approve_session_focused(self) -> SheetStep[ToolReviewOutcome]:
        focused = self._focused_item()
        if focused is None:
            return self._finish()
        if self._session_pattern_for(focused) is None:
            self._status = "Session rule unavailable for this call"
            self._status_kind = "warning"
            return SheetStep()
        return self._record_verdict("approve_session")

    def _move_cursor(self, delta: int) -> None:
        if not self._items:
            return
        self._cursor = (self._cursor + delta) % len(self._items)
        self._preview_scroll = 0
        self._status = ""
        self._status_kind = "info"

    def _scroll_detail(self, delta: int) -> None:
        self._preview_scroll = max(0, self._preview_scroll + delta)

    def handle(self, event: InputEvent) -> SheetStep[ToolReviewOutcome] | None:
        if self._mode == "note":
            return self._handle_note_event(event)

        if isinstance(event, TextEvent):
            ch = event.text
            if ch == "y":
                return self._record_verdict("approve")
            if ch == "a":
                return self._approve_session_focused()
            if ch == "n":
                return self._record_verdict("deny")
            if ch == "r":
                focused = self._focused_item()
                if focused is not None:
                    self._mode = "note"
                    self._note_buf = self._notes.get(focused.call.id, "")
                    self._note_caret = len(self._note_buf)
                    self._status = ""
                    self._status_kind = "info"
                return SheetStep()
            if ch == "Y":
                for item in self._items:
                    self._verdicts.setdefault(item.call.id, "approve")
                return self._finish()
            if ch == "N":
                for item in self._items:
                    self._verdicts.setdefault(item.call.id, "deny")
                return self._finish()
            if ch == "j":
                self._move_cursor(1)
                return SheetStep()
            if ch == "k":
                self._move_cursor(-1)
                return SheetStep()
            return SheetStep()

        if isinstance(event, PasteEvent):
            return SheetStep()

        name = event.name
        if name == "focus_row":
            index = event.row_index
            if index is not None and 0 <= index < len(self._items) and index != self._cursor:
                self._move_cursor(index - self._cursor)
            return SheetStep()
        if name in ("up", "ctrl_p"):
            self._move_cursor(-1)
            return SheetStep()
        if name in ("down", "ctrl_n"):
            self._move_cursor(1)
            return SheetStep()
        if name == "home":
            if self._items:
                self._cursor = 0
                self._preview_scroll = 0
                self._status = ""
                self._status_kind = "info"
            return SheetStep()
        if name == "end":
            if self._items:
                self._cursor = len(self._items) - 1
                self._preview_scroll = 0
                self._status = ""
                self._status_kind = "info"
            return SheetStep()

        scroll_delta = detail_scroll_delta(
            event,
            line_step=1 if self._compact_cols is not None else _DETAIL_SCROLL_STEP,
            page_step=_DETAIL_PAGE_STEP,
        )
        if scroll_delta is not None:
            self._scroll_detail(scroll_delta)
            return SheetStep()
        if name == "pageup":
            self._scroll_detail(-_DETAIL_PAGE_STEP)
            return SheetStep()
        if name == "pagedown":
            self._scroll_detail(_DETAIL_PAGE_STEP)
            return SheetStep()

        if name in ("enter", "y"):
            return self._record_verdict("approve")
        if name == "a":
            return self._approve_session_focused()
        if name == "n":
            return self._record_verdict("deny")
        if name == "r":
            focused = self._focused_item()
            if focused is not None:
                self._mode = "note"
                self._note_buf = self._notes.get(focused.call.id, "")
                self._note_caret = len(self._note_buf)
                self._status = ""
                self._status_kind = "info"
            return SheetStep()
        if name == "Y":
            for item in self._items:
                self._verdicts.setdefault(item.call.id, "approve")
            return self._finish()
        if name == "N":
            for item in self._items:
                self._verdicts.setdefault(item.call.id, "deny")
            return self._finish()
        if name in ("ctrl_s", "escape", "ctrl_c", "ctrl_d"):
            return self._finish()

        return SheetStep()


__all__ = ["ToolReviewSheet"]
