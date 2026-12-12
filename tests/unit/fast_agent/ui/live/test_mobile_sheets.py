"""Small-terminal Workbench input contracts and shared Stream layout checks."""

import asyncio

import pytest
from rich.cells import cell_len

from fast_agent.ui.live.composer_sheets import HistorySearchSheet, HistorySelection, QueueSheet
from fast_agent.ui.live.model import QueuedInputMessage, SessionActivityStore
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    KeyEvent,
    ListItem,
    ListSheet,
    SheetHost,
    TextSheet,
    layout_frame,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp


def _target(app: WorkbenchApp, label: str) -> tuple[int, int]:
    lines = [strip.text for strip in app.screen._compositor.render_strips()]
    for y, line in enumerate(lines):
        if label in line:
            return cell_len(line[: line.index(label)]), y
    pytest.fail(f"Missing {label!r} in " + "\n".join(lines))


@pytest.mark.asyncio
async def test_list_tap_in_metadata_padding_only_focuses_then_selects() -> None:
    sheet = ListSheet(
        "Target",
        [
            ListItem(key=name, label=name, value=name, meta=f"region {i}")
            for i, name in enumerate(("London", "Tokyo", "Berlin"))
        ],
    )
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(45, 18)) as pilot:
        task = asyncio.create_task(app.run_sheet(sheet))
        await pilot.pause()
        _, y = _target(app, "region 1")
        await pilot.click(offset=(40, y))
        assert sheet.frame().cursor == 1 and not task.done()
        await pilot.click(offset=_target(app, "select"))
        assert await task == "Tokyo"


@pytest.mark.asyncio
async def test_queue_taps_focus_reorder_and_edit() -> None:
    items = [
        QueuedInputMessage(queue_id=name, source="user", sender=None, text=name)
        for name in ("Alpha", "Bravo", "Charlie")
    ]
    sheet = QueueSheet(items)
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(40, 16)) as pilot:
        task = asyncio.create_task(app.run_sheet(sheet))
        await pilot.pause()
        await pilot.click(offset=_target(app, "Bravo"))
        assert sheet.frame().cursor == 1 and len(items) == 3 and not task.done()
        await pilot.click(offset=_target(app, "move up"))
        assert items[0].text == "Bravo"
        await pilot.click(offset=_target(app, "edit"))
        result = await task
        assert result is not None and result.text == "Bravo"
        assert [item.text for item in items] == ["Alpha", "Charlie"]


@pytest.mark.asyncio
async def test_history_inspector_wraps_scrolls_and_returns_to_filtered_selection() -> None:
    long = "shipping " + "cat " * 250 + "last word"
    sheet = HistorySearchSheet([long, "ship now", "other"], initial_query="ship")
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(45, 18)) as pilot:
        task = asyncio.create_task(app.run_sheet(sheet))
        await pilot.pause()
        await pilot.click(offset=_target(app, "shipping"))
        await pilot.click(offset=_target(app, "preview"))
        await pilot.click(offset=_target(app, "↓ scroll"))
        await pilot.press("end")
        _target(app, "last word")
        await pilot.click(offset=_target(app, "back"))
        assert sheet.frame().query == "ship" and sheet.frame().cursor == 1
        await pilot.resize_terminal(110, 30)
        await pilot.pause()
        _target(app, "shipping")
        await pilot.resize_terminal(45, 18)
        await pilot.pause()
        await pilot.click(offset=_target(app, "load"))
        assert await task == HistorySelection(text=long)


@pytest.mark.asyncio
@pytest.mark.parametrize("cols", [40, 45, 48, 72])
async def test_long_input_and_filter_carets_stay_in_view(cols: int) -> None:
    value = "東京" * 60 + "tail"
    for sheet in (TextSheet("Type", default=value), HistorySearchSheet([], initial_query=value)):
        host = SheetHost(sheet)
        host.set_viewport(cols, 18)
        rows = layout_frame(host.frame(), cols, 10)
        assert all(cell_len(line.plain) <= cols for line, _ in rows)
        assert any(caret and f"tail{CARET_SENTINEL}" in line.plain for line, caret in rows)
        if isinstance(sheet, TextSheet):
            host.handle_event(KeyEvent("home"))
            rows = layout_frame(host.frame(), cols, 10)
            assert any(f"{CARET_SENTINEL}東京" in line.plain for line, _ in rows)
        host.finish(None)
