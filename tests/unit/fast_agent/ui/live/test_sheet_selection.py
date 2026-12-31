"""Mouse selection contracts for workbench sheets."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from rich.cells import cell_len
from rich.text import Text

from fast_agent.mcp.oauth_prompt import OAuthCallbackPromptRequest
from fast_agent.ui.live.composer_sheets import HistorySearchSheet
from fast_agent.ui.live.model import CopyArtifact, SessionActivityStore
from fast_agent.ui.live.oauth_sheet import OAuthCallbackSheet
from fast_agent.ui.live.sheet_host import InputEvent, KeyEvent, SheetStep, make_copy_picker_sheet
from fast_agent.ui.live.sheets import WorkbenchSheetWidget
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.sheet_primitives import SheetDetail, SheetFrame, SheetRow

if TYPE_CHECKING:
    from textual.pilot import Pilot
    from textual.widget import Widget


@pytest.fixture
def copied_text(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    copied: list[str] = []

    def copy(text: str, **_: object) -> bool:
        copied.append(text)
        return True

    monkeypatch.setattr("fast_agent.ui.live.workbench_app.copy_text_pure", copy)
    return copied


def _offset(widget: Widget, text: str, *, last_cell: bool = False) -> tuple[int, int]:
    for y in range(widget.size.height):
        line = widget.render_line(y).text
        if text in line:
            x = cell_len(line[: line.index(text)])
            return (x + cell_len(text) - 1 if last_cell else x), y
    pytest.fail(f"{text!r} is not visible")


async def _drag(pilot: Pilot[str | None], widget: Widget, start: str, end: str) -> None:
    finish = _offset(widget, end, last_cell=True)
    await pilot.mouse_down(widget, offset=_offset(widget, start))
    await pilot.hover(widget, offset=finish)
    await pilot.mouse_up(widget, offset=finish)
    await pilot.pause()


@pytest.mark.asyncio
async def test_history_drag_copies_detail_but_not_chrome(copied_text: list[str]) -> None:
    sheet = HistorySearchSheet(["before first line\n    second line after"])
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(120, 36)) as pilot:
        task = asyncio.create_task(app.run_sheet(sheet))
        await pilot.pause()
        widget = app.query_one(WorkbenchSheetWidget)
        body = widget.query_one(".wb-sheet-body")

        for chrome in ("filter:", "before first line", "prompt"):
            await _drag(pilot, body, chrome, chrome)
            assert not app.screen.get_selected_text(), chrome
            assert copied_text == [], chrome

        detail = widget.query_one(".wb-sheet-detail")
        await _drag(pilot, detail, "first line", "second line")
        assert copied_text == ["first line\n    second line"]

        # Overshooting the first line into the header must not copy the list or controls.
        await pilot.mouse_down(detail, offset=_offset(detail, "second line"))
        await pilot.hover(body, offset=_offset(body, "prompt"))
        await pilot.mouse_up(body, offset=_offset(body, "prompt"))
        await pilot.pause()
        assert copied_text[1:] == ["before first line"]
        await _drag(pilot, body, "filter:", "prompt")
        assert not app.screen.get_selected_text()
        assert len(copied_text) == 2
        await pilot.press("escape")
        assert await task is None


@pytest.mark.asyncio
async def test_device_code_drag_and_keyboard_copy_only_the_display_code(
    copied_text: list[str],
) -> None:
    request = OAuthCallbackPromptRequest(
        "test",
        "https://example.org/approve/private",
        "",
        None,
        "",
        device_user_code="BCDF-GHJK",
        device_verification_uri="https://example.org/device",
    )
    sheet = OAuthCallbackSheet(request, copy_fn=copied_text.append)
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        task = asyncio.create_task(app.run_sheet(sheet))
        await pilot.pause()
        detail = app.query_one(WorkbenchSheetWidget).query_one(".wb-sheet-detail")
        await _drag(pilot, detail, "BCDF", "GHJK")
        assert copied_text == ["BCDF-GHJK"]
        await pilot.press("ctrl+k")
        assert copied_text == ["BCDF-GHJK", "BCDF-GHJK"]
        assert not task.done()
        await pilot.press("escape")
        assert await task is None


class _OptOutSheet:
    def frame(self) -> SheetFrame:
        return SheetFrame(
            title="opt-out",
            rows=(SheetRow(key="row", label="Example row"),),
            detail=SheetDetail(lines=(Text("Visible but not selectable"),), selectable=False),
        )

    def handle(self, event: InputEvent) -> SheetStep[None] | None:
        if isinstance(event, KeyEvent) and event.name == "escape":
            return SheetStep(done=True)
        return None


@pytest.mark.asyncio
async def test_detail_can_opt_out_of_drag_to_copy(copied_text: list[str]) -> None:
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(120, 36)) as pilot:
        task = asyncio.create_task(app.run_sheet(_OptOutSheet()))
        await pilot.pause()
        body = app.query_one(WorkbenchSheetWidget).query_one(".wb-sheet-body")

        await _drag(pilot, body, "Visible", "selectable")
        assert not app.screen.get_selected_text()
        assert copied_text == []
        await pilot.press("escape")
        assert await task is None


@pytest.mark.asyncio
async def test_copy_picker_preview_drag_does_not_choose_artifact(copied_text: list[str]) -> None:
    artifact = CopyArtifact("one", "code_fence", "Python", "first line\n    second line")
    sheet = make_copy_picker_sheet([artifact])
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(96, 30)) as pilot:
        task = asyncio.create_task(app.run_sheet(sheet))
        await pilot.pause()
        await _drag(pilot, app.query_one(".wb-sheet-detail"), "first", "second")
        assert copied_text == ["first line\n    second"]
        assert not task.done()
        await pilot.press("enter")
        assert await task is artifact


@pytest.mark.asyncio
async def test_inspector_drag_copies_body_and_switching_tabs_clears_selection(
    copied_text: list[str],
) -> None:
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.press("f4")
        await _drag(pilot, app.query_one("#inspector-body"), "inference", "requests")
        assert copied_text == ["inference requests"]
        await pilot.press("2")
        assert not app.screen.get_selected_text()
        await pilot.press("1")
        await _drag(pilot, app.query_one("#inspector-body"), "inference", "requests")
        await pilot.press("f4")
        assert not app.screen.get_selected_text()
