"""Unit tests for live UI discovery host hooks (SheetHost redraw callback & slash policy)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from fast_agent.ui.live.sheet_host import InputEvent, SheetFrame, SheetHost, SheetStep
from fast_agent.ui.live.slash_policy import classify_live_slash_input

if TYPE_CHECKING:
    from collections.abc import Callable


class _StreamingStubSheet:
    """Minimal sheet implementing ``set_redraw_callback`` to test mid-effect redraw binding."""

    def __init__(self) -> None:
        self.redraw_callback: Callable[[], None] | None = None

    def set_redraw_callback(self, callback: Callable[[], None]) -> None:
        self.redraw_callback = callback

    def frame(self) -> SheetFrame:
        return SheetFrame(title="Discovery", rows=[])

    def handle(self, event: InputEvent) -> SheetStep[str] | None:
        del event
        return None


@pytest.mark.asyncio
async def test_sheet_host_binds_redraw_callback_and_guards_after_close() -> None:
    redraw_count = 0

    def on_redraw() -> None:
        nonlocal redraw_count
        redraw_count += 1

    sheet = _StreamingStubSheet()
    host = SheetHost(sheet, on_redraw=on_redraw)
    assert sheet.redraw_callback is not None

    # Streaming update triggers host redraw while open
    sheet.redraw_callback()
    assert redraw_count == 1

    # Once finished/closed, stale callbacks are ignored safely
    host.finish("done")
    assert host.closed is True
    count_after_finish = redraw_count
    sheet.redraw_callback()
    assert redraw_count == count_after_finish


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("/discover", "IMMEDIATE"),
        ("/discover weather", "IMMEDIATE"),
        ("/discover huggingface.co", "IMMEDIATE"),
        ("/discover huggingface.co flux", "IMMEDIATE"),
        ("/discover --kind mcp weather", "IMMEDIATE"),
        ("/discover tools", "DEFER"),
        ("/discover tools on", "DEFER"),
        ("/discover tools off", "DEFER"),
        ("/discover tools status", "DEFER"),
        ("/discover allow", "DEFER"),
        ("/discover allow list", "DEFER"),
        ("/discover allow add https://internal.corp", "DEFER"),
        ("/discover help", "DEFER"),
        ("/discover --help", "DEFER"),
        ("/discover -h", "DEFER"),
        ("/discover ?", "DEFER"),
        ("/mcp discover", "IMMEDIATE"),
        ("/mcp discover weather", "IMMEDIATE"),
        ("/mcp discover huggingface.co flux", "IMMEDIATE"),
        ("/mcp discover --help", "DEFER"),
        ("/skills discover", "IMMEDIATE"),
        ("/skills discover review", "IMMEDIATE"),
        ("/skills discover --help", "DEFER"),
    ],
)
def test_classify_live_slash_input_for_discover_mid_turn(
    raw_text: str,
    expected: str,
) -> None:
    assert classify_live_slash_input(raw_text, is_turn_active=True) == expected
    assert classify_live_slash_input(raw_text, is_turn_active=False) == "IMMEDIATE"
