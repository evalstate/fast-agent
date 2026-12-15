"""A visible automatic preview is distinct from an explicitly expanded tool."""

import pytest

from fast_agent.ui.live.model import SessionActivityStore, ToolRowItem, TurnRecord
from fast_agent.ui.live.widgets import PayloadStatic, ToolRowWidget
from fast_agent.ui.live.workbench_app import WorkbenchApp


def _app(text: str) -> WorkbenchApp:
    item = ToolRowItem(
        item_id="report",
        turn_id="t1",
        tool_name="report",
        server_name="docs",
        result_text=text,
        state="completed",
    )
    store = SessionActivityStore()
    store.turns = [TurnRecord(turn_id="t1", turn_number=1, agent_name="dev", items=[item])]
    app = WorkbenchApp(store=store)
    app.disclosure = "detail"
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["enter", "right", "space", "click"])
async def test_promote_then_fold(action: str, monkeypatch: pytest.MonkeyPatch) -> None:
    text = "row\n" * 55 + "last"
    copied: list[str] = []
    monkeypatch.setattr(
        "fast_agent.ui.live.workbench_app.copy_text_pure", lambda s: copied.append(s) or True
    )
    app = _app(text)
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        card = app.query_one(ToolRowWidget)
        body = card.query_one("#tool-body", PayloadStatic)
        header = card.query_one("#tool-header")
        card.focus()
        await pilot.pause()
        app.action_scroll_transcript_top()
        await pilot.pause()
        assert "Enter expand" in str(header.render())
        assert "last" not in str(body.render())
        await pilot.press("c")
        if action == "click":
            await pilot.click(header)
        else:
            await pilot.press(action)
        await pilot.pause()
        assert body.display and str(body.render()) == text
        assert "Enter expand" not in str(header.render())
        assert header.region.y >= 0
        await pilot.press("c", "enter")
        assert not body.display
        assert copied == [text, text]


@pytest.mark.asyncio
async def test_left_bypasses_preview_and_explicit_cap_only_promises_copy() -> None:
    app = _app("row\n" * 2100 + "last")
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        card = app.query_one(ToolRowWidget)
        body = card.query_one("#tool-body", PayloadStatic)
        header = card.query_one("#tool-header")
        card.focus()
        await pilot.press("left")
        assert not body.display
        await pilot.press("right")
        assert body.display
        assert "101 lines omitted" in str(body.render())
        assert str(body.render()).endswith("last")
        assert "c copy full result" in str(header.render())
        assert "expand" not in str(header.render())


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [2400, 2401])
async def test_character_limit_not_just_line_count(length: int) -> None:
    app = _app("a" * length)
    async with app.run_test() as pilot:
        await pilot.pause()
        card = app.query_one(ToolRowWidget)
        body = card.query_one("#tool-body", PayloadStatic)
        card.focus()
        await pilot.press("enter")
        assert body.display is (length > 2400)
        if body.display:
            assert str(body.render()) == "a" * length
