"""Textual chrome and read-only detail widgets shared by the startup picker and workbench."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.widgets import Static

if TYPE_CHECKING:
    from rich.text import Text
    from textual import events
    from textual.selection import Selection


class ChromeStatic(Static):
    """Non-selectable structural chrome (headers, chips, footers, receipts, hints)."""

    ALLOW_SELECT = False

    DEFAULT_CSS = """
    ChromeStatic {
        width: 100%;
        height: auto;
        padding: 0;
        margin: 0;
        background: ansi_default;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    ChromeStatic.multiline-chrome {
        text-wrap: wrap;
        text-overflow: fold;
    }
    """

    # ALLOW_SELECT prevents starting a drag here, but a drag from an adjacent
    # payload can still end here. Neither highlight nor copy that endpoint.
    @property
    def text_selection(self) -> None:
        return None

    def get_selection(self, selection: Selection) -> None:
        return None

    def on_mouse_down(self, event: events.MouseDown) -> None:
        # Mouse release emits TextSelected even when this drag started on chrome.
        if event.button == 1 and self.screen.selections:
            self.screen.clear_selection()


class DetailStatic(Static):
    """Selectable text whose selection belongs only to the visible content."""

    def _clear_selection(self) -> None:
        if self.is_mounted and self.text_selection is not None:
            self.screen.clear_selection()

    def on_hide(self) -> None:
        self._clear_selection()

    def update_detail(self, content: Text) -> None:
        if self.content != content:
            self._clear_selection()
            self.update(content)
