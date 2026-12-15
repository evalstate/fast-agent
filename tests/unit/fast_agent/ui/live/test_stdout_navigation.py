"""Fullscreen NAV treats printed output as a sibling of retained MCP results."""

import pytest

from fast_agent.ui.live.model import (
    SandboxCellItem,
    SandboxChildCall,
    SessionActivityStore,
    TurnRecord,
)
from fast_agent.ui.live.widgets import (
    ChromeStatic,
    MinimalRollupWidget,
    PayloadStatic,
    SandboxCellWidget,
    SandboxChildWidget,
    SandboxStdoutWidget,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp


def _app(stdout: str) -> WorkbenchApp:
    cell = SandboxCellItem(
        item_id="cell",
        turn_id="t",
        cell_number=1,
        state="completed",
        code="print(data)",
        stdout_text=stdout,
        return_text="returned",
        calls=[
            SandboxChildCall(
                call_id=result,
                server_name="docs",
                tool_name="fetch",
                state="completed",
                full_result=result,
            )
            for result in ("first", "second")
        ],
    )
    store = SessionActivityStore()
    store.turns = [TurnRecord(turn_id="t", turn_number=1, items=[cell])]
    return WorkbenchApp(store=store)


def _bar(app: WorkbenchApp) -> str:
    return str(app.query_one("#keybar", ChromeStatic).render())


@pytest.mark.asyncio
async def test_stdout_follows_last_call_and_opens_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copied: list[str] = []
    monkeypatch.setattr(
        "fast_agent.ui.live.workbench_app.copy_text_pure", lambda s: copied.append(s) or True
    )
    printed = '{"printed":[1,2,3]}'
    app = _app(printed)
    app.disclosure = "minimal"
    async with app.run_test(size=(100, 36)) as pilot:
        group = app.query_one(MinimalRollupWidget)
        cell = app.query_one(SandboxCellWidget)
        group.focus()
        await pilot.press("right", "down")
        assert app.focused is cell
        assert app._list_expandable_widgets() == [group, cell]

        await pilot.press("right", "down")
        first, second = cell.query(SandboxChildWidget)
        stdout = cell.query_one(SandboxStdoutWidget)
        body = stdout.query_one(PayloadStatic)
        assert app.focused is first
        await pilot.press("down", "enter")
        assert app.focused is second
        assert second.expanded and not first.expanded and not body.display
        assert "c result" in _bar(app)
        await pilot.press("down")
        assert app.focused is stdout and not cell.has_class("nav-dimmed")
        bar = _bar(app)
        assert "NAV 5/5" in bar and "open" in bar and "c stdout" in bar
        assert "c code" not in bar and "result" not in bar

        await pilot.press("enter")
        assert app.focused is stdout and body.display and "fold" in _bar(app)
        assert second.expanded and not first.expanded
        assert str(cell.query_one("#sbx-result").render()) == "returned"
        call_label = second.query_one(ChromeStatic)
        stdout_label = stdout.query_one(ChromeStatic)
        call_x = call_label.content_region.x + str(call_label.render()).index("#2")
        assert stdout_label.content_region.x + str(stdout_label.render()).index("stdout") == call_x
        assert body.content_region.x == second.query_one(PayloadStatic).content_region.x
        await pilot.press("c", "o", "left")
        assert copied == [printed, printed]
        assert app.focused is stdout and not body.display and second.expanded
        await pilot.press("left")
        assert app.focused is cell
        await pilot.press("left", "left")
        assert app.focused is group and app._list_expandable_widgets() == [group]


@pytest.mark.asyncio
async def test_calm_stdout_is_selectable_only_while_available() -> None:
    app = _app("progress")
    app.disclosure = "calm"
    async with app.run_test() as pilot:
        cell = app.query_one(SandboxCellWidget)
        stdout = cell.query_one(SandboxStdoutWidget)
        cell.item.state = "executing"
        app.sync_from_store()
        await pilot.pause()
        assert stdout.display and app._list_expandable_widgets() == [cell]

        cell.item.state = "completed"
        app.sync_from_store()
        cell.display = False
        assert stdout.display and app._list_expandable_widgets() == []
        cell.display = True
        cell.focus()
        await pilot.press("down", "space")
        assert app.focused is stdout and stdout.query_one(PayloadStatic).display
        assert not cell.query(SandboxChildWidget)
        cell.item.stdout_text = "  "
        app.sync_from_store()
        await pilot.pause()
        assert app.focused is cell and app._list_expandable_widgets() == [cell]


@pytest.mark.asyncio
async def test_detail_stdout_preview_has_its_own_expand_hint_and_controls() -> None:
    app = _app("line\n" * 50 + "tail")
    app.disclosure = "detail"
    async with app.run_test(size=(94, 32)) as pilot:
        stdout = app.query_one(SandboxStdoutWidget)
        stdout.focus()
        await pilot.pause()
        assert not app._sticky_bottom
        assert "expand" in _bar(app) and "c stdout" in _bar(app)
        await pilot.press("right")
        body = stdout.query_one(PayloadStatic)
        assert "fold" in _bar(app) and str(body.render()).endswith("tail")
        viewport = app.query_one("#transcript-scroll").scrollable_content_region
        assert stdout.query_one(ChromeStatic).region in viewport
        await pilot.press("s")
        assert not body.display and "open" in _bar(app)
