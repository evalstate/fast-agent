"""Interactive live sheet for ``/helpers`` (Python source, diff, log, copy & export)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

from rich.text import Text

from fast_agent.commands.handlers.helpers import format_helper_diff, format_helper_log
from fast_agent.ui.live.clipboard import copy_text_with_fallback_file
from fast_agent.ui.live.markdown import _wrap_cell_text
from fast_agent.ui.live.sheet_host import (
    FilterListNav,
    FilterListNavMixin,
    InputEvent,
    KeyEvent,
    PasteEvent,
    SheetDetail,
    SheetFrame,
    SheetHint,
    SheetRow,
    SheetStep,
    SheetTab,
    TextEvent,
    detail_scroll_delta,
    step_tab_index,
)
from fast_agent.ui.live.styles import (
    highlight_code_ansi16,
    resolve_style,
    sanitize_display_text,
)
from fast_agent.ui.sheet_hints import PRIO_ACTION, action_hint, list_hints

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fast_agent.ptc.helper_history import HelperHistory, HelperRevision, HelperSummary

_PAGE_STEP = 8
_DETAIL_LINE_STEP = 3
_DETAIL_PAGE_STEP = 10
_WORD_SEPARATORS = re.compile(r"[\s_/@-]+")

_ViewTab = Literal["source", "diff", "log"]
_TABS: tuple[tuple[_ViewTab, str], ...] = (
    ("source", "Source"),
    ("diff", "Diff"),
    ("log", "Log"),
)


def _helper_identity(summary: HelperSummary) -> tuple[bool, str]:
    return (summary.native, summary.key)


def _matches_query(summary: HelperSummary, query: str) -> bool:
    needle = query.casefold().strip()
    if not needle:
        return True
    fields = tuple(
        value.casefold()
        for value in (
            summary.name,
            summary.key,
            summary.signature,
            summary.author or "",
            summary.status,
            summary.provenance,
        )
        if value
    )
    if any(needle in value for value in fields):
        return True
    terms = [term for term in _WORD_SEPARATORS.split(needle) if term]
    words = [word for value in fields for word in _WORD_SEPARATORS.split(value) if word]
    return bool(terms) and all(any(word.startswith(term) for word in words) for term in terms)


def _helper_badge(summary: HelperSummary) -> tuple[str, str]:
    if summary.native:
        if summary.reason:
            return ("blocked", "error")
        return ("", "muted")
    if summary.saved_in is None:
        return ("restored", "warning")
    if not summary.checked:
        return ("not checked", "muted")
    return ("", "muted")


def _helper_trail(summary: HelperSummary) -> str:
    if summary.native:
        if summary.calls_incomplete and not summary.calls:
            return "×—"
        prefix = "≥" if summary.calls_incomplete else ""
        return f"×{prefix}{summary.calls}"
    if summary.checked:
        plural = "" if summary.reloads == 1 else "s"
        return f"{summary.reloads} reload{plural}"
    return ""


def _helper_row(summary: HelperSummary, *, section: str = "") -> SheetRow:
    badge, badge_slot = _helper_badge(summary)
    name = sanitize_display_text(summary.name, preserve_newlines=False)
    signature = sanitize_display_text(summary.signature, preserve_newlines=False)
    key_prefix = "native" if summary.native else "stored"
    return SheetRow(
        key=f"{key_prefix}:{summary.key}",
        label=name,
        meta=signature,
        badge=badge,
        badge_slot=badge_slot,
        trail=_helper_trail(summary),
        section=section,
        dim=bool(summary.native and summary.reason),
    )


def _wrap_rich_lines(text: Text, width: int) -> list[Text]:
    out: list[Text] = []
    for line in text.split("\n"):
        if not line.plain:
            out.append(Text())
        else:
            out.extend(_wrap_cell_text(line, width))
    return out


class HelpersSheet(FilterListNavMixin):
    """Interactive live sheet for ``/helpers`` (Python source, diff, log, copy & export)."""

    def __init__(
        self,
        read_history: Callable[[], HelperHistory | None],
        *,
        session_helpers: bool = False,
        is_turn_active: Callable[[], bool] | None = None,
    ) -> None:
        self._read_history = read_history
        self._session_helpers = session_helpers
        self._is_turn_active = is_turn_active
        self._nav = FilterListNav(query="", focus="list", page_step=_PAGE_STEP)
        self._show_detail = True
        self._tab_index = 0
        self._anchor: tuple[bool, str] | None = None
        self._selected_rev: str | None = None
        self._status = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"

        visible = self._visible_revisions()
        if visible:
            first = visible[0].summary
            self._anchor = _helper_identity(first)
            self._selected_rev = first.revision

    def _turn_active(self) -> bool:
        return bool(self._is_turn_active()) if self._is_turn_active is not None else False

    def _history(self) -> HelperHistory | None:
        return self._read_history()

    def _ordered_revisions(self, history: HelperHistory | None) -> list[HelperRevision]:
        if history is None:
            return []
        # Keep callable/blocked native helpers ahead of stored source, matching F4 inspector.
        return sorted(history.current(), key=lambda rev: not rev.summary.native)

    def _visible_revisions(self, history: HelperHistory | None = None) -> list[HelperRevision]:
        resolved = self._history() if history is None else history
        ordered = self._ordered_revisions(resolved)
        query = self._query.strip()
        if not query:
            return ordered
        return [rev for rev in ordered if _matches_query(rev.summary, query)]

    def _sync_selection(
        self,
        visible: Sequence[HelperRevision],
        *,
        prefer_first: bool = False,
    ) -> HelperRevision | None:
        if not visible:
            self._cursor = 0
            self._selected_rev = None
            return None

        matched_index: int | None = None
        if self._anchor is not None:
            for idx, rev in enumerate(visible):
                if _helper_identity(rev.summary) == self._anchor:
                    matched_index = idx
                    break

        if matched_index is not None:
            self._cursor = matched_index
        elif prefer_first:
            self._cursor = 0
        else:
            self._cursor = max(0, min(self._cursor, len(visible) - 1))

        selected = visible[self._cursor]
        new_anchor = _helper_identity(selected.summary)
        new_rev = selected.summary.revision
        if new_anchor != self._anchor or new_rev != self._selected_rev:
            self._detail_scroll = 0
        self._anchor = new_anchor
        self._selected_rev = new_rev
        return selected

    def _active_view(self) -> _ViewTab:
        return _TABS[self._tab_index][0]

    def _build_summary(self, history: HelperHistory | None) -> str:
        if history is None:
            return "code mode off"
        items = history.summaries()
        if not items:
            return "0 helpers"
        native_items = [item for item in items if item.native]
        callable_count = sum(1 for item in native_items if not item.reason)
        blocked_count = sum(1 for item in native_items if item.reason)
        stored_count = len(items) - len(native_items)
        parts = [f"{len(items)} helper{'s' if len(items) != 1 else ''}"]
        if callable_count:
            parts.append(f"{callable_count} callable")
        if blocked_count:
            parts.append(f"{blocked_count} blocked")
        if stored_count:
            parts.append(f"{stored_count} stored")
        return " · ".join(parts)

    def _detail_width(self, cols: int) -> int:
        return max(20, int(cols * 0.56) - 6 if cols >= 96 else cols - 4)

    def _can_show_global_log(
        self,
        history: HelperHistory | None,
        selected: HelperRevision | None,
    ) -> bool:
        return (
            selected is None
            and not self._query.strip()
            and history is not None
            and bool(history.events)
            and self._active_view() == "log"
        )

    def _view_payload(
        self,
        history: HelperHistory | None,
        selected: HelperRevision | None,
    ) -> tuple[str | None, str | None, str, bool]:
        """Return ``(raw_text, language, copy_label, preserve_copy)`` for the current tab."""
        view = self._active_view()
        if selected is None:
            if self._can_show_global_log(history, selected) and history is not None:
                return (format_helper_log(history), None, "helper log", False)
            return (None, None, "", False)

        if view == "source":
            return (selected.source, "python", "helper source", True)

        if view == "diff":
            before = (
                history.previous(selected.summary.key, native=selected.summary.native)
                if history is not None
                else None
            )
            if before is None:
                return (None, None, "helper diff", True)
            diff_text, lang = format_helper_diff(before, selected)
            return (diff_text, lang, "helper diff", True)

        raw_log = (
            format_helper_log(history, selected.summary, pin_revision=False)
            if history is not None
            else "No activity recorded since start or resume."
        )
        return (raw_log, None, "helper log", False)

    def _build_detail(
        self,
        history: HelperHistory | None,
        selected: HelperRevision | None,
        *,
        cols: int,
    ) -> SheetDetail | None:
        if not self._show_detail:
            return None

        view = self._active_view()
        width = self._detail_width(cols)
        muted_s = resolve_style("muted")
        raw_text, lang, _, _ = self._view_payload(history, selected)

        if selected is None:
            if raw_text is None or history is None:
                return None
            sanitized = sanitize_display_text(raw_text, preserve_newlines=True)
            lines = _wrap_rich_lines(Text(sanitized, style=muted_s), width)
            return SheetDetail(
                lines=tuple(lines),
                title="Helper activity",
                meta=f"{len(history.events)} event{'s' if len(history.events) != 1 else ''}",
                scroll=self._detail_scroll,
            )

        summary = selected.summary
        title = sanitize_display_text(summary.ref, preserve_newlines=False)
        meta_parts = [
            sanitize_display_text(summary.provenance, preserve_newlines=False),
            sanitize_display_text(summary.status, preserve_newlines=False),
        ]
        if summary.native:
            meta_parts.append(summary.usage)
        meta = " · ".join(part for part in meta_parts if part)

        if raw_text is None:
            lines = _wrap_cell_text(
                Text("No previous revision retained for this helper.", style=muted_s),
                width,
            )
        else:
            sanitized = sanitize_display_text(raw_text, preserve_newlines=True)
            if lang in ("python", "diff"):
                highlighted = highlight_code_ansi16(sanitized, lang)
                lines = _wrap_rich_lines(highlighted, width)
            else:
                lines = _wrap_rich_lines(Text(sanitized, style=muted_s), width)

        suffix = "" if view == "source" else f" · {view}"
        return SheetDetail(
            lines=tuple(lines),
            title=f"{title}{suffix}",
            meta=meta,
            scroll=self._detail_scroll,
        )

    def _build_hints(
        self,
        history: HelperHistory | None,
        selected: HelperRevision | None,
        *,
        has_detail: bool,
    ) -> tuple[SheetHint, ...]:
        actions: list[SheetHint] = []
        if selected is not None:
            copy_label = {
                "source": "copy source",
                "diff": "copy diff",
                "log": "copy log",
            }[self._active_view()]
            actions.append(action_hint("ctrl+y", copy_label))
            actions.append(
                action_hint(
                    "ctrl+e",
                    "after turn" if self._turn_active() else "export",
                    priority=PRIO_ACTION,
                )
            )
        elif self._can_show_global_log(history, selected):
            actions.append(action_hint("ctrl+y", "copy log"))
        return list_hints(
            enter="toggle detail" if selected is not None else None,
            actions=actions,
            detail=selected is not None,
            show_scroll=has_detail,
            has_query=bool(self._query),
        )

    def _copy_current(
        self,
        history: HelperHistory | None,
        selected: HelperRevision | None,
    ) -> None:
        raw_text, _, label, preserve = self._view_payload(history, selected)
        if raw_text is None:
            if selected is not None and self._active_view() == "diff":
                self._status = "no previous revision to copy"
                self._status_kind = "info"
            return

        ok, msg = copy_text_with_fallback_file(raw_text, label=label, preserve=preserve)
        self._status = msg
        self._status_kind = "info" if ok or msg.startswith("saved to ") else "error"

    def frame(self, *, cols: int = 120) -> SheetFrame:
        history = self._history()
        all_revs = self._ordered_revisions(history)
        visible = self._visible_revisions(history)
        selected = self._sync_selection(visible)

        has_native = any(rev.summary.native for rev in visible)
        has_stored = any(not rev.summary.native for rev in visible)
        show_sections = has_native and has_stored

        rows: list[SheetRow] = []
        last_kind: bool | None = None
        for rev in visible:
            section = ""
            if show_sections and rev.summary.native != last_kind:
                section = "Session helpers" if rev.summary.native else "Stored helpers"
            last_kind = rev.summary.native
            rows.append(_helper_row(rev.summary, section=section))

        detail = self._build_detail(history, selected, cols=cols)
        tabs = tuple(SheetTab(label=label, key=key) for key, label in _TABS)

        status = self._status
        status_kind = self._status_kind
        if not status and not all_revs and history is not None:
            status = (
                "Define one with @persist or save a literal def/async def with store()."
                if self._session_helpers
                else "Save a literal def or async def with store()."
            )
            status_kind = "info"

        empty_message = "no matching helpers" if self._query.strip() else "no helpers yet"

        return SheetFrame(
            title="helpers",
            summary=self._build_summary(history),
            rows=tuple(rows),
            cursor=self._cursor,
            query=self._query,
            query_label="filter",
            query_placeholder="type to filter helpers…",
            status=status,
            status_kind=status_kind,
            hints=self._build_hints(history, selected, has_detail=detail is not None),
            enter_inspects=True,
            empty_message=empty_message,
            tabs=tabs,
            active_tab=self._tab_index,
            detail=detail,
            tall=True,
            fill_height=True,
        )

    def handle(self, event: InputEvent) -> SheetStep[str | None]:
        self._status = ""
        history = self._history()
        visible = self._visible_revisions(history)
        selected = self._sync_selection(visible)

        if isinstance(event, PasteEvent):
            clean = " ".join(event.text.splitlines()).strip()
            if self._nav.append_query(clean):
                self._sync_selection(self._visible_revisions(history), prefer_first=True)
            return SheetStep()

        if isinstance(event, TextEvent):
            for ch in event.text:
                if ch == "?" and not self._query:
                    self._show_detail = not self._show_detail
                    self._detail_scroll = 0
                elif ch.isprintable() and self._nav.append_query(ch):
                    self._sync_selection(self._visible_revisions(history), prefer_first=True)
            return SheetStep()

        if not isinstance(event, KeyEvent):
            return SheetStep()

        name = event.name
        if name == "ctrl_c":
            return SheetStep(done=True, result=None)
        if name == "ctrl_d":
            if self._query:
                return SheetStep()
            return SheetStep(done=True, result=None)
        if name == "escape":
            if self._nav.clear_query():
                self._sync_selection(self._visible_revisions(history), prefer_first=True)
                return SheetStep()
            return SheetStep(done=True, result=None)
        if name == "f1":
            self._show_detail = not self._show_detail
            self._detail_scroll = 0
            return SheetStep()

        if (next_tab := step_tab_index(self._tab_index, len(_TABS), event)) is not None:
            self._tab_index = next_tab
            self._detail_scroll = 0
            return SheetStep()

        scroll_delta = detail_scroll_delta(
            event,
            line_step=_DETAIL_LINE_STEP,
            page_step=_DETAIL_PAGE_STEP,
        )
        if scroll_delta is not None:
            self._detail_scroll = max(0, self._detail_scroll + scroll_delta)
            return SheetStep()

        if self._nav.handle_nav_key(name, len(visible), row_index=event.row_index):
            if visible:
                new_selected = visible[max(0, min(self._cursor, len(visible) - 1))]
                self._anchor = _helper_identity(new_selected.summary)
                self._selected_rev = new_selected.summary.revision
            return SheetStep()

        handled, mutated = self._nav.handle_filter_key(name)
        if handled:
            if mutated:
                self._sync_selection(self._visible_revisions(history), prefer_first=True)
            return SheetStep()

        if name == "ctrl_y":
            self._copy_current(history, selected)
            return SheetStep()

        if name == "ctrl_e":
            if selected is None:
                return SheetStep()
            if self._turn_active():
                self._status = "wait for active turn to finish"
                self._status_kind = "info"
                return SheetStep()
            summary = selected.summary
            return SheetStep(
                done=True,
                result=f"/helpers export {summary.name}@{summary.revision}",
            )

        if name == "enter":
            if selected is not None:
                self._show_detail = not self._show_detail
                self._detail_scroll = 0
            return SheetStep()

        return SheetStep()


__all__ = ["HelpersSheet"]
