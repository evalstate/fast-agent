"""Single-pane navigation for sheets that normally share space with an inspector."""

from __future__ import annotations

from dataclasses import dataclass, replace

from rich.text import Text

from fast_agent.ui.live.markdown import _wrap_cell_text
from fast_agent.ui.sheet_primitives import SheetFrame, SheetHint


def _buttons(frame: SheetFrame) -> SheetFrame:
    """One event per target. Keep dismissal and acceptance at opposite edges."""
    nav: list[SheetHint] = []
    actions: list[SheetHint] = []
    for hint in frame.hints:
        match hint.key:
            case "esc":
                nav.insert(0, hint)
            case "↑↓":
                nav.extend((SheetHint("↑", ""), SheetHint("↓", "")))
            case "←→":
                actions.extend((SheetHint("←", "fold"), SheetHint("→", "expand")))
            case "[ ]":
                if hint.verb == "reorder":
                    actions.extend((SheetHint("[", "move up"), SheetHint("]", "move down")))
                else:
                    actions.extend(
                        (SheetHint("[", f"prev {hint.verb}"), SheetHint("]", f"next {hint.verb}"))
                    )
            case "shift+↑↓":
                if not frame.rows:
                    nav.extend((SheetHint("shift+↑", ""), SheetHint("shift+↓", "")))
            case "?":
                if frame.rows and not frame.enter_inspects:
                    key = "f1" if frame.query else "?"
                    nav.append(SheetHint(key, "preview" if "preview" in hint.verb else hint.verb))
            case "enter":
                continue
            case "tab":
                nav.append(hint)
            case _:
                actions.append(hint)
    nav.extend(h for h in frame.hints if h.key == "enter")
    if not nav:
        nav, actions = actions, []
    # Two-line tap targets must highlight the full width of both rows.
    return replace(
        frame,
        compact_controls=True,
        fit_rows=False,
        hints=tuple(nav),
        compact_actions=tuple(actions),
    )


@dataclass(slots=True)
class CompactSheet:
    """Keep mobile inspection separate from the sheet's desktop detail preference."""

    inspecting: bool = False
    can_inspect: bool = False
    has_detail: bool = False
    filtered: bool = False
    enter_inspects: bool = False
    scroll: int = 0
    max_scroll: int = 0
    _line_count: int = 0
    _chrome: int = 0

    def project(self, frame: SheetFrame, cols: int) -> SheetFrame:
        self.can_inspect = (
            bool(frame.rows)
            and any(h.key == "?" for h in frame.hints)
            and not (frame.detail and frame.detail.keep_at_narrow)
        )
        self.filtered = bool(frame.query)
        self.enter_inspects = frame.enter_inspects
        detail = frame.detail
        self.has_detail = detail is not None
        if self.can_inspect and detail is not None:
            if self.inspecting:
                lines = tuple(
                    part
                    for line in detail.lines
                    for part in _wrap_cell_text(line, max(1, cols - 3))
                )
                self._line_count = len(lines)
                self._chrome = 1 + int(bool(detail.title or detail.meta))
                if frame.status:
                    self._chrome += min(
                        3, len(_wrap_cell_text(Text(frame.status), max(1, cols - 5)))
                    )
                return SheetFrame(
                    title=frame.title,
                    show_header=False,
                    detail=replace(detail, lines=lines, scroll=self.scroll),
                    empty_message="",
                    status=frame.status,
                    status_kind=frame.status_kind,
                    tall=frame.tall,
                    fill_height=True,
                    compact_controls=True,
                    hints=(
                        SheetHint("esc", "back"),
                        SheetHint("↑", "scroll"),
                        SheetHint("↓", "scroll"),
                        SheetHint("?", "list"),
                    ),
                )
            frame = replace(frame, detail=None)
        self.inspecting = False
        return _buttons(frame)

    def note_height(self, height: int) -> None:
        if self.inspecting:
            content = max(1, height - self._chrome)
            indicator = 1 if self._line_count > content >= 2 else 0
            self.max_scroll = max(0, self._line_count - content + indicator)
            self.scroll = min(self.scroll, self.max_scroll)

    def handle(self, key: str, delta: int | None) -> bool:
        toggle = key == "f1" or (key == "?" and not self.filtered)
        if not self.inspecting:
            if self.can_inspect and (toggle or (key == "enter" and self.enter_inspects)):
                self.inspecting = True
                self.scroll = 0
                # Lazy detail sheets must first handle their own toggle.
                return self.has_detail
            return False
        if key in ("escape", "f1", "?"):
            self.inspecting = False
        elif key == "home":
            self.scroll = 0
        elif key == "end":
            self.scroll = self.max_scroll
        elif key in ("ctrl_c", "ctrl_d"):
            return False
        else:
            step = delta or {"up": -1, "down": 1, "pageup": -5, "pagedown": 5}.get(key, 0)
            self.scroll = max(0, min(self.scroll + step, self.max_scroll))
        return True
