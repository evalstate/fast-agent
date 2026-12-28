"""Read-only catalog cache report for the live MCP command."""

from __future__ import annotations

from rich.text import Text

from fast_agent.ui.live.markdown import _wrap_cell_text
from fast_agent.ui.live.sheet_host import InputEvent, KeyEvent, SheetStep, detail_scroll_delta
from fast_agent.ui.sheet_hints import esc_hint, scroll_hint
from fast_agent.ui.sheet_primitives import SheetDetail, SheetFrame


class McpCacheSheet:
    """Scroll through the same local snapshot shown by ``/tools cache status``."""

    def __init__(self, report: Text | str) -> None:
        self._report = report if isinstance(report, Text) else Text(report)
        self._scroll = 0
        self._last_line = 0

    def frame(self, *, cols: int = 80) -> SheetFrame:
        lines = _wrap_cell_text(self._report, max(1, cols - 3))
        self._last_line = len(lines) - 1
        self._scroll = min(self._scroll, self._last_line)
        return SheetFrame(
            title="mcp cache",
            cursor=-1,
            detail=SheetDetail(lines=lines, scroll=self._scroll, keep_at_narrow=True),
            tall=True,
            hints=(scroll_hint(full_pane=True), esc_hint()),
            empty_message="",
        )

    def handle(self, event: InputEvent) -> SheetStep[None] | None:
        if not isinstance(event, KeyEvent):
            return None
        key = event.name
        if key in ("escape", "ctrl_c"):
            return SheetStep(done=True)
        if key == "home":
            self._scroll = 0
        elif key == "end":
            self._scroll = self._last_line
        else:
            delta = {"up": -1, "down": 1, "pageup": -10, "pagedown": 10}.get(key)
            if delta is None:
                delta = detail_scroll_delta(event)
            if delta is None:
                return None
            self._scroll = max(0, min(self._last_line, self._scroll + delta))
        return SheetStep()
