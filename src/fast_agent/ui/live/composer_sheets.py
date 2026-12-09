"""Pure interactive composer sheets (``HistorySearchSheet``, ``QueueSheet``) and queue helpers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from rich.text import Text

from fast_agent.ui.live.model import QueuedInputMessage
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
from fast_agent.ui.live.styles import sanitize_display_text

if TYPE_CHECKING:
    from collections.abc import Callable

_PAGE_STEP = 8
_HC_TAG_RE = re.compile(r"</?hc[^>]*>")
_MD_HEADING_RE = re.compile(r"^#+\s*")


def _strip_md_heading_prefix(text: str) -> str:
    return _MD_HEADING_RE.sub("", text.lstrip())


def _collapse_multiline(text: str) -> str:
    """Collapse a potentially multi-line prompt into a single-line summary."""
    lines = [
        sanitize_display_text(ln, preserve_newlines=False).strip()
        for ln in text.splitlines()
    ]
    non_empty = [ln for ln in lines if ln]
    if non_empty:
        return " ↵ ".join(non_empty)
    return sanitize_display_text(text, preserve_newlines=False).strip()


def _strip_hc_wrapper(text: str) -> str:
    """Strip ``<hc ...>`` wrapper tags for clean display while keeping inner body."""
    stripped = _HC_TAG_RE.sub("", text).strip()
    return stripped or text.strip()


def _is_subsequence(needle: str, haystack: str) -> bool:
    it = iter(haystack)
    return all(ch in it for ch in needle)


def _matches_history_query(text: str, query: str) -> bool:
    terms = [t for t in query.casefold().split() if t]
    if not terms:
        return True
    haystack = text.casefold()
    return all(term in haystack or _is_subsequence(term, haystack) for term in terms)


def _detail_lines_for_text(text: str) -> tuple[Text, ...]:
    raw_lines = text.splitlines()
    if not raw_lines:
        return (Text(""),)
    return tuple(Text(sanitize_display_text(ln, preserve_newlines=False)) for ln in raw_lines)


@dataclass(frozen=True, slots=True)
class HistorySelection:
    """Result returned by ``HistorySearchSheet`` on ``Enter`` or ``Alt+Enter``."""

    text: str
    submit_now: bool = False


class HistorySearchSheet:
    """Interactive ``Ctrl+R`` prompt-history search sheet."""

    def __init__(
        self,
        history: Sequence[str],
        *,
        initial_query: str = "",
    ) -> None:
        entries: list[tuple[int, str]] = []
        seen: set[str] = set()
        for raw in reversed(history):
            if not raw or not raw.strip():
                continue
            if raw in seen:
                continue
            seen.add(raw)
            entries.append((len(entries) + 1, raw))

        self._entries: list[tuple[int, str]] = entries
        self._query: str = initial_query
        self._cursor: int = 0
        self._show_detail: bool = True
        self._detail_scroll: int = 0

    def _filtered_entries(self) -> list[tuple[int, str]]:
        if not self._query.strip():
            return self._entries
        return [
            item
            for item in self._entries
            if _matches_history_query(item[1], self._query)
        ]

    def _clamp_cursor(self, count: int) -> None:
        if count <= 0:
            self._cursor = 0
        else:
            self._cursor = max(0, min(count - 1, self._cursor))

    def frame(self, *, cols: int = 120) -> SheetFrame:
        filtered = self._filtered_entries()
        self._clamp_cursor(len(filtered))

        rows: list[SheetRow] = []
        for recency_idx, entry in filtered:
            line_count = max(1, len(entry.splitlines()))
            meta = f"{line_count} lines" if line_count > 1 else ""
            rows.append(
                SheetRow(
                    key=f"history-{recency_idx}",
                    label=_collapse_multiline(entry),
                    meta=meta,
                    trail=f"#{recency_idx}" if cols >= 100 else "",
                )
            )

        detail: SheetDetail | None = None
        if self._show_detail and filtered:
            recency_idx, selected_text = filtered[self._cursor]
            detail_lines = _detail_lines_for_text(selected_text)
            max_scroll = max(0, len(detail_lines) - 1)
            self._detail_scroll = max(0, min(max_scroll, self._detail_scroll))
            line_count = len(detail_lines)
            detail = SheetDetail(
                lines=detail_lines,
                title="prompt",
                meta=f"#{recency_idx} · {line_count} line{'s' if line_count != 1 else ''}",
                scroll=self._detail_scroll,
            )

        total = len(self._entries)
        if self._query:
            summary = f"{len(filtered)} of {total}"
        else:
            summary = f"{total} item{'s' if total != 1 else ''}"

        return SheetFrame(
            title="history",
            summary=summary,
            rows=tuple(rows),
            cursor=self._cursor if rows else -1,
            query=self._query,
            query_placeholder="type to filter history…",
            detail=detail,
            hints="↑↓/^R move · ⏎ load · Alt+⏎ send · ? preview · Alt+↑↓ scroll · Esc",
            empty_message="(no matching history)" if self._entries else "(no history yet)",
        )

    def handle(self, event: InputEvent) -> SheetStep[HistorySelection | None] | None:
        filtered = self._filtered_entries()
        self._clamp_cursor(len(filtered))

        if isinstance(event, KeyEvent):
            name = event.name
            if name == "escape":
                if self._query:
                    self._query = ""
                    self._cursor = 0
                    self._detail_scroll = 0
                    return SheetStep()
                return SheetStep(done=True, result=None)

            if name == "up":
                if filtered:
                    self._cursor = max(0, self._cursor - 1)
                    self._detail_scroll = 0
                return SheetStep()

            if name == "down":
                if filtered:
                    self._cursor = min(len(filtered) - 1, self._cursor + 1)
                    self._detail_scroll = 0
                return SheetStep()

            if name == "ctrl_r":
                if filtered:
                    self._cursor = (self._cursor + 1) % len(filtered)
                    self._detail_scroll = 0
                return SheetStep()

            if name in ("page_up", "pageup"):
                if filtered:
                    self._cursor = max(0, self._cursor - _PAGE_STEP)
                    self._detail_scroll = 0
                return SheetStep()

            if name in ("page_down", "pagedown"):
                if filtered:
                    self._cursor = min(len(filtered) - 1, self._cursor + _PAGE_STEP)
                    self._detail_scroll = 0
                return SheetStep()

            if name == "home":
                self._cursor = 0
                self._detail_scroll = 0
                return SheetStep()

            if name == "end":
                if filtered:
                    self._cursor = len(filtered) - 1
                    self._detail_scroll = 0
                return SheetStep()

            if name == "alt_up":
                if self._show_detail:
                    self._detail_scroll = max(0, self._detail_scroll - 1)
                return SheetStep()

            if name == "alt_down":
                if self._show_detail and filtered:
                    max_scroll = max(0, len(_detail_lines_for_text(filtered[self._cursor][1])) - 1)
                    self._detail_scroll = min(max_scroll, self._detail_scroll + 1)
                return SheetStep()

            if name == "backspace":
                if self._query:
                    self._query = self._query[:-1]
                    self._cursor = 0
                    self._detail_scroll = 0
                return SheetStep()

            if name == "ctrl_u":
                if self._query:
                    self._query = ""
                    self._cursor = 0
                    self._detail_scroll = 0
                return SheetStep()

            if name == "enter":
                if filtered:
                    return SheetStep(
                        done=True,
                        result=HistorySelection(text=filtered[self._cursor][1], submit_now=False),
                    )
                return SheetStep()

            if name == "alt_enter":
                if filtered:
                    return SheetStep(
                        done=True,
                        result=HistorySelection(text=filtered[self._cursor][1], submit_now=True),
                    )
                return SheetStep()

            return None

        if isinstance(event, TextEvent):
            if event.text == "?":
                self._show_detail = not self._show_detail
                self._detail_scroll = 0
                return SheetStep()
            cleaned = "".join(ch for ch in event.text if ch.isprintable() and ch not in "\r\n")
            if cleaned:
                self._query += cleaned
                self._cursor = 0
                self._detail_scroll = 0
                return SheetStep()
            return None

        if isinstance(event, PasteEvent):
            cleaned = " ".join(event.text.splitlines()).strip()
            if cleaned:
                self._query += cleaned
                self._cursor = 0
                self._detail_scroll = 0
                return SheetStep()
            return None

        return None


@dataclass(frozen=True, slots=True)
class QueueActionResult:
    """Result returned by ``QueueSheet`` when loading a queued message into the composer."""

    action: Literal["edit", "steer"]
    text: str
    removed_id: str | None = None


class QueueSheet:
    """Interactive mid-turn queue manager sheet (``Alt+Q`` / ``/queue``)."""

    def __init__(
        self,
        items: Sequence[QueuedInputMessage] | Callable[[], Sequence[QueuedInputMessage]],
        *,
        on_pop_by_id: Callable[[str], QueuedInputMessage | None] | None = None,
        on_reorder_by_id: Callable[[str, int], bool] | None = None,
        on_restore: Callable[[QueuedInputMessage], None] | None = None,
        on_pop_at: Callable[[int], QueuedInputMessage | None] | None = None,
        on_remove: Callable[[int, QueuedInputMessage], None] | None = None,
        on_reorder: Callable[[int, int], None] | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        if isinstance(items, Sequence):
            self._items_provider: Callable[[], Sequence[QueuedInputMessage]] | None = None
            self._items_seq: Sequence[QueuedInputMessage] = items
            self._static_list: list[QueuedInputMessage] | None = (
                items if isinstance(items, list) else None
            )
        else:
            self._items_provider = items
            self._items_seq = ()
            self._static_list = None
        self._on_pop_by_id = on_pop_by_id
        self._on_reorder_by_id = on_reorder_by_id
        self._on_restore = on_restore
        self._on_pop_at = on_pop_at
        self._on_remove = on_remove
        self._on_reorder = on_reorder
        self._on_change = on_change
        self._cursor: int = 0
        self._selected_id: str | None = None
        self._show_detail: bool = True
        self._detail_scroll: int = 0
        self._status: str = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"
        self._last_dropped: QueuedInputMessage | None = None
        # Initialize selection to first item if present
        initial = self._current_items()
        if initial:
            self._selected_id = initial[0].queue_id

    def _current_items(self) -> list[QueuedInputMessage]:
        if self._items_provider is not None:
            return list(self._items_provider())
        return list(self._items_seq)

    def _sync_selection(self, items: list[QueuedInputMessage]) -> QueuedInputMessage | None:
        if not items:
            self._cursor = 0
            self._selected_id = None
            return None
        if self._selected_id is not None:
            for idx, item in enumerate(items):
                if item.queue_id == self._selected_id:
                    self._cursor = idx
                    return item
        self._cursor = max(0, min(len(items) - 1, self._cursor))
        self._selected_id = items[self._cursor].queue_id
        return items[self._cursor]

    def _resolve_live_selected(
        self,
        items: list[QueuedInputMessage],
    ) -> tuple[int, QueuedInputMessage] | None:
        """Resolve the currently displayed ``_selected_id`` against live ``items``.

        Returns ``None`` (and sets a warning status) if the displayed item was already
        drained by the active turn, so actions NEVER mutate a shifted neighbor.
        """
        if not items:
            if self._selected_id is not None:
                self._status = "already sent to active turn"
                self._status_kind = "warning"
            self._cursor = 0
            self._selected_id = None
            return None

        if self._selected_id is not None:
            for idx, item in enumerate(items):
                if item.queue_id == self._selected_id:
                    self._cursor = idx
                    return (idx, item)
            # Displayed item is no longer in the live queue!
            self._status = "already sent to active turn"
            self._status_kind = "warning"
            self._cursor = max(0, min(len(items) - 1, self._cursor))
            self._selected_id = items[self._cursor].queue_id
            self._detail_scroll = 0
            return None

        self._cursor = max(0, min(len(items) - 1, self._cursor))
        self._selected_id = items[self._cursor].queue_id
        return (self._cursor, items[self._cursor])

    def _pop_item(self, idx: int, item: QueuedInputMessage) -> QueuedInputMessage | None:
        removed: QueuedInputMessage | None
        if self._on_pop_by_id is not None:
            removed = self._on_pop_by_id(item.queue_id)
        elif self._on_pop_at is not None:
            removed = self._on_pop_at(idx)
        elif self._on_remove is not None:
            self._on_remove(idx, item)
            removed = item
        elif self._static_list is not None:
            if 0 <= idx < len(self._static_list) and self._static_list[idx].queue_id == item.queue_id:
                removed = self._static_list.pop(idx)
            else:
                removed = None
        else:
            removed = None

        if removed is None:
            self._status = "already sent to active turn"
            self._status_kind = "warning"
            self._sync_selection(self._current_items())
            self._detail_scroll = 0
            return None

        if self._on_change is not None:
            self._on_change()
        # Advance selection to the next item at the same index (or last item)
        remaining = self._current_items()
        if not remaining:
            self._cursor = 0
            self._selected_id = None
        else:
            self._cursor = max(0, min(len(remaining) - 1, idx))
            self._selected_id = remaining[self._cursor].queue_id
        self._detail_scroll = 0
        return removed

    def _move_selected(self, delta: int) -> bool:
        items = self._current_items()
        resolved = self._resolve_live_selected(items)
        if resolved is None:
            return False
        idx, item = resolved
        target = idx + delta
        if target < 0 or target >= len(items):
            return False
        if self._on_reorder_by_id is not None:
            ok = self._on_reorder_by_id(item.queue_id, delta)
            if not ok:
                self._status = "already sent to active turn"
                self._status_kind = "warning"
                self._sync_selection(self._current_items())
                return False
        elif self._on_reorder is not None:
            self._on_reorder(idx, target)
        elif self._static_list is not None:
            self._static_list[idx], self._static_list[target] = (
                self._static_list[target],
                self._static_list[idx],
            )
        else:
            return False

        self._selected_id = item.queue_id
        self._sync_selection(self._current_items())
        self._detail_scroll = 0
        self._status = "moved earlier" if delta < 0 else "moved later"
        self._status_kind = "info"
        if self._on_change is not None:
            self._on_change()
        return True

    def _detail_lines_for_item(self, item: QueuedInputMessage) -> tuple[Text, ...]:
        body = _strip_hc_wrapper(item.text) if item.source != "user" else item.text
        return _detail_lines_for_text(body)

    def frame(self) -> SheetFrame:
        items = self._current_items()
        selected = self._sync_selection(items)
        rows: list[SheetRow] = []
        for item in items:
            if item.source == "hc_peer":
                sender = item.sender or "peer"
                body = _strip_md_heading_prefix(_collapse_multiline(_strip_hc_wrapper(item.text)))
                rows.append(
                    SheetRow(
                        key=item.queue_id,
                        label=body,
                        badge="",
                        state_glyph="◂",
                        state_slot="role.peer",
                        trail=sender,
                    )
                )
            elif item.source == "hc_notice":
                body = _collapse_multiline(_strip_hc_wrapper(item.text))
                rows.append(
                    SheetRow(
                        key=item.queue_id,
                        label=body,
                        badge="",
                        state_glyph="○",
                        state_slot="muted",
                        trail="hc",
                    )
                )
            else:
                body = _collapse_multiline(item.text)
                rows.append(
                    SheetRow(
                        key=item.queue_id,
                        label=body,
                        badge="",
                        state_glyph="❯",
                        state_slot="muted",
                        trail="you",
                    )
                )

        detail: SheetDetail | None = None
        if self._show_detail and selected is not None:
            detail_lines = self._detail_lines_for_item(selected)
            max_scroll = max(0, len(detail_lines) - 1)
            self._detail_scroll = max(0, min(max_scroll, self._detail_scroll))
            if selected.source == "hc_peer":
                detail_title = f"peer · {selected.sender or 'hc'}"
            elif selected.source == "hc_notice":
                detail_title = "hc notice"
            else:
                detail_title = "queued prompt"
            detail = SheetDetail(
                lines=detail_lines,
                title=detail_title,
                meta=f"#{self._cursor + 1} of {len(items)}",
                scroll=self._detail_scroll,
            )

        count = len(items)
        summary = f"{count} item{'s' if count != 1 else ''}"
        if selected is not None and selected.source != "user":
            hints = "[ ] reorder · ? preview · Esc close"
        elif self._last_dropped is not None:
            hints = "⏎/e edit · d/Del drop · u undo · [ ] reorder · ? preview · Esc close"
        else:
            hints = "⏎/e edit · d/Del drop · [ ] reorder · ? preview · Esc close"
        return SheetFrame(
            title="queue",
            summary=summary,
            rows=tuple(rows),
            cursor=self._cursor if rows else -1,
            detail=detail,
            status=self._status,
            status_kind=self._status_kind,
            hints=hints,
            empty_message="(queue is empty)",
        )

    def _drop_selected(self, *, force: bool = False) -> SheetStep[QueueActionResult | None]:
        items = self._current_items()
        resolved = self._resolve_live_selected(items)
        if resolved is None:
            return SheetStep()
        idx, item = resolved
        if item.source != "user" and not force:
            self._status = "peer <hc> reports cannot be dropped"
            self._status_kind = "warning"
            return SheetStep()
        removed = self._pop_item(idx, item)
        if removed is None:
            return SheetStep()
        self._last_dropped = removed
        self._status = "dropped 1 queued message"
        self._status_kind = "info"
        return SheetStep()

    def _undo_drop(self) -> SheetStep[QueueActionResult | None]:
        if self._last_dropped is None:
            return SheetStep()
        item = self._last_dropped
        if self._on_restore is not None:
            self._last_dropped = None
            self._on_restore(item)
        elif self._static_list is not None:
            self._last_dropped = None
            self._static_list.append(item)
        else:
            return SheetStep()
        self._selected_id = item.queue_id
        self._sync_selection(self._current_items())
        self._status = "restored 1 queued message"
        self._status_kind = "info"
        if self._on_change is not None:
            self._on_change()
        return SheetStep()

    def _edit_selected(self) -> SheetStep[QueueActionResult | None]:
        items = self._current_items()
        resolved = self._resolve_live_selected(items)
        if resolved is None:
            return SheetStep()
        idx, item = resolved
        if item.source != "user":
            self._status = "peer <hc> messages are read-only"
            self._status_kind = "warning"
            return SheetStep()
        removed = self._pop_item(idx, item)
        if removed is None:
            return SheetStep()
        return SheetStep(
            done=True,
            result=QueueActionResult(
                action="edit",
                text=removed.text,
                removed_id=removed.queue_id,
            ),
            receipt="loaded queued message into composer",
        )

    def handle(self, event: InputEvent) -> SheetStep[QueueActionResult | None] | None:
        items = self._current_items()

        if isinstance(event, KeyEvent):
            name = event.name
            if name == "escape":
                return SheetStep(done=True, result=None)

            if name == "enter":
                return self._edit_selected()

            if name == "delete":
                return self._drop_selected(force=False)

            selected = self._sync_selection(items)

            if name == "up":
                if items:
                    self._cursor = max(0, self._cursor - 1)
                    self._selected_id = items[self._cursor].queue_id
                    self._detail_scroll = 0
                    self._status = ""
                return SheetStep()

            if name == "down":
                if items:
                    self._cursor = min(len(items) - 1, self._cursor + 1)
                    self._selected_id = items[self._cursor].queue_id
                    self._detail_scroll = 0
                    self._status = ""
                return SheetStep()

            if name in ("page_up", "pageup"):
                if items:
                    self._cursor = max(0, self._cursor - _PAGE_STEP)
                    self._selected_id = items[self._cursor].queue_id
                    self._detail_scroll = 0
                return SheetStep()

            if name in ("page_down", "pagedown"):
                if items:
                    self._cursor = min(len(items) - 1, self._cursor + _PAGE_STEP)
                    self._selected_id = items[self._cursor].queue_id
                    self._detail_scroll = 0
                return SheetStep()

            if name == "home":
                if items:
                    self._cursor = 0
                    self._selected_id = items[0].queue_id
                self._detail_scroll = 0
                return SheetStep()

            if name == "end":
                if items:
                    self._cursor = len(items) - 1
                    self._selected_id = items[self._cursor].queue_id
                    self._detail_scroll = 0
                return SheetStep()

            if name == "alt_up":
                if self._show_detail and selected is not None and self._detail_scroll > 0:
                    self._detail_scroll = max(0, self._detail_scroll - 1)
                return SheetStep()

            if name == "alt_down":
                if self._show_detail and selected is not None:
                    max_scroll = max(0, len(self._detail_lines_for_item(selected)) - 1)
                    if self._detail_scroll < max_scroll:
                        self._detail_scroll += 1
                return SheetStep()

            return None

        if isinstance(event, TextEvent):
            ch = event.text
            if ch == "[":
                self._move_selected(-1)
                return SheetStep()
            if ch == "]":
                self._move_selected(1)
                return SheetStep()
            if ch == "d":
                return self._drop_selected(force=False)
            if ch == "D":
                return self._drop_selected(force=True)
            if ch == "u":
                return self._undo_drop()
            if ch == "e":
                return self._edit_selected()
            if ch == "?":
                self._show_detail = not self._show_detail
                self._detail_scroll = 0
                return SheetStep()
            return None

        return None


def pop_last_user_queued_input(
    queued_inputs: list[QueuedInputMessage],
    reducer: Any = None,
) -> str | None:
    """Pop and return the last ``source == "user"`` queued input text.

    Prefers ``reducer.remove_queued_input_by_id(queue_id)`` when available, falling back
    to ``queued_inputs.pop(idx)`` when ``reducer`` is ``None``.
    """
    for idx in range(len(queued_inputs) - 1, -1, -1):
        msg = queued_inputs[idx]
        if msg.source != "user":
            continue
        if reducer is not None and hasattr(reducer, "remove_queued_input_by_id"):
            removed = reducer.remove_queued_input_by_id(msg.queue_id)
            if isinstance(removed, QueuedInputMessage):
                return removed.text
            return None
        if reducer is not None and hasattr(reducer, "remove_queued_input"):
            removed = reducer.remove_queued_input(idx)
            if isinstance(removed, QueuedInputMessage):
                return removed.text
            return msg.text
        queued_inputs.pop(idx)
        return msg.text
    return None


__all__ = [
    "HistorySearchSheet",
    "HistorySelection",
    "QueueActionResult",
    "QueueSheet",
    "pop_last_user_queued_input",
]
