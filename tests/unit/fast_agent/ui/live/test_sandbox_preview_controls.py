"""Keyboard and pointer disclosure of fullscreen sandbox previews."""

import pytest

from fast_agent.ui.live.model import (
    SandboxCellItem,
    SandboxChildCall,
    SessionActivityStore,
    TurnRecord,
)
from fast_agent.ui.live.widgets import MinimalRollupWidget, SandboxCellWidget, SandboxChildWidget
from fast_agent.ui.live.workbench_app import WorkbenchApp


def _app(*, result: str = "", stdout: str = "") -> WorkbenchApp:
    item = SandboxCellItem(
        item_id="cell",
        turn_id="turn",
        cell_number=1,
        state="completed",
        code="print('parent')",
        stdout_text=stdout,
        return_text=result,
        return_preview=result[:160] or None,
        calls=[
            SandboxChildCall(
                call_id="child", state="completed", tool_name="fetch", full_result="child value"
            )
        ],
    )
    store = SessionActivityStore()
    store.turns = [TurnRecord(turn_id="turn", turn_number=1, agent_name="dev", items=[item])]
    app = WorkbenchApp(store=store)
    app.disclosure = "detail"
    return app


@pytest.mark.asyncio
async def test_right_promotes_before_entering_child_and_left_folds_preview() -> None:
    app = _app(result="row\n" * 60 + "last", stdout="printed\n" * 60)
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        cell.focus()
        await pilot.press("left")
        assert not cell._is_card_open()
        assert not cell.has_result_preview() and not cell.has_stdout_preview()

        await pilot.press("s")
        assert cell._is_card_open()
        assert cell.has_result_preview() and not cell.has_stdout_preview()
        stdout = cell.query_one("#sbx-stdout")
        assert stdout.display and str(stdout.render()).count("printed") == 60

        await pilot.press("right")
        assert app.focused is cell
        assert not cell.has_result_preview()
        result = cell.query_one("#sbx-result")
        assert str(result.render()) == cell.item.return_text
        viewport = app.query_one("#transcript-scroll").scrollable_content_region
        assert cell.query_one("#sbx-result-lbl").region in viewport
        assert result.region.y < viewport.bottom
        await pilot.press("right")
        assert app.focused is cell.query_one(SandboxChildWidget)
        await pilot.press("left", "enter")
        assert app.focused is cell and not cell._is_card_open()


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["enter", "space", "#sbx-header", "#sbx-result-lbl"])
async def test_result_promotion_does_not_expand_stdout(target: str) -> None:
    value = "x" * 2400 + "last"
    app = _app(result=value, stdout="row\n" * 41)
    async with app.run_test(size=(90, 28)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        cell.focus()
        await pilot.pause()
        assert cell.has_result_preview() and cell.has_stdout_preview()
        if target.startswith("#"):
            cell.query_one(target).scroll_visible(animate=False, top=True)
            await pilot.pause()
            await pilot.click(target)
        else:
            await pilot.press(target)
        assert not cell.has_result_preview() and cell.has_stdout_preview()
        assert str(cell.query_one("#sbx-result").render()) == value
        assert "Enter expand" not in str(cell.query_one("#sbx-result-lbl").render())
        await pilot.press("space")
        assert not cell._is_card_open()
        assert not cell.query("#sbx-result")


@pytest.mark.asyncio
async def test_stdout_preview_and_hard_cap_copy_the_original(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copied: list[str] = []
    stdout = "start\n" + "line\n" * 2100 + "tail\n"
    app = _app(stdout=stdout, result="short")
    monkeypatch.setattr(app, "_copy_artifact", lambda artifact: copied.append(artifact.content))
    async with app.run_test(size=(90, 28)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        cell.focus()
        await pilot.pause()
        label = cell.query_one("#sbx-stdout-lbl")
        body = cell.query_one("#sbx-stdout")
        assert cell.has_stdout_preview()
        for part in (label, body):
            assert "s expand · o copy full stdout" in str(part.render())
        await pilot.press("o")
        await pilot.click(label)
        assert body.display and not cell.has_stdout_preview()
        for part in (label, body):
            assert "o copy full stdout" in str(part.render())
            assert "s expand" not in str(part.render())
        assert str(body.render()).startswith("start")
        assert str(body.render()).endswith("tail")
        assert str(body.render()).count("line\n") == 1998
        viewport = app.query_one("#transcript-scroll").scrollable_content_region
        assert label.region in viewport and body.region.y < viewport.bottom
        await pilot.press("o", "s")
        assert copied == [stdout, stdout]
        assert not body.display and cell._is_card_open()
        await pilot.press("s")
        assert body.display and not cell.has_stdout_preview()
        assert str(body.render()).endswith("tail")
        await pilot.press("enter")
        assert not body.display and cell._is_card_open()
        await pilot.press("left", "enter")
        assert app.focused is cell and not cell._is_card_open()


@pytest.mark.asyncio
async def test_stdout_on_budget_folded_cell_keeps_calls_and_result_bounded() -> None:
    app = _app(result="row\n" * 60 + "last", stdout="printed\n" * 60)
    turn = app.store.turns[0]
    item = turn.items[0]
    assert isinstance(item, SandboxCellItem)
    item.calls = [
        SandboxChildCall(str(i), "fetch", state="completed", full_result="ok") for i in range(60)
    ]
    turn.items.append(
        SandboxCellItem(item_id="new", turn_id="turn", cell_number=2, state="completed", code="1")
    )
    app._dom_window_nodes = 30  # Only the latest cell gets an automatic preview.
    async with app.run_test(size=(90, 26)) as pilot:
        cell = app.query_one(SandboxCellWidget)
        assert not cell.query("#sbx-stdout")
        cell.focus()
        await pilot.press("s")
        assert str(cell.query_one("#sbx-stdout").render()).count("printed") == 60
        assert 0 < str(cell.query_one("#sbx-result").render()).count("row") < 60
        assert 0 < len(cell.query(SandboxChildWidget)) < len(item.calls)

        await pilot.press("right")
        assert str(cell.query_one("#sbx-result").render()) == item.return_text
        assert len(cell.query(SandboxChildWidget)) == len(item.calls)


@pytest.mark.asyncio
async def test_s_from_folded_minimal_cell_reveals_stdout() -> None:
    value = "x" * 2400 + "last"
    app = _app(stdout=value)
    app.disclosure = "minimal"
    async with app.run_test() as pilot:
        await pilot.pause()
        app.query_one(MinimalRollupWidget).focus()
        await pilot.press("right", "down")
        cell = app.query_one(SandboxCellWidget)
        assert app.focused is cell and not cell._is_card_open()
        await pilot.press("s")
        body = cell.query_one("#sbx-stdout")
        assert body.display and str(body.render()) == value
        await pilot.press("s")
        assert not body.display and cell._is_card_open()


@pytest.mark.asyncio
async def test_exact_caps_fold_without_promoting() -> None:
    app = _app(result="row\n" * 40, stdout="x" * 2400)
    async with app.run_test() as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        cell.focus()
        assert not cell.has_result_preview() and not cell.has_stdout_preview()
        await pilot.press("s")
        assert not cell.query_one("#sbx-stdout").display
        await pilot.press("enter")
        assert not cell.query("#sbx-result")


@pytest.mark.asyncio
async def test_traceback_hint_does_not_offer_the_stdout_key() -> None:
    app = _app(stdout="printed")
    async with app.run_test() as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        cell.item.state = "failed"
        cell.item.error_traceback = "error line\n" * 2100
        app.sync_from_store()
        await pilot.pause()
        body = str(cell.query_one("#sbx-error").render())
        assert "/copy for full error" in body and "o copies full" not in body


@pytest.mark.asyncio
async def test_execution_tail_is_not_a_preview_and_completion_can_promote() -> None:
    app = _app(stdout="first\n" + "progress\n" * 50)
    async with app.run_test() as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        cell.item.state = "executing"
        app.sync_from_store()
        cell.focus()
        await pilot.press("s")
        body = cell.query_one("#sbx-stdout")
        assert body.display and str(body.render()).splitlines() == ["progress"] * 6
        assert not cell.has_stdout_preview()
        cell.item.state = "completed"
        app.sync_from_store()
        await pilot.pause()
        assert cell.has_stdout_preview()
        await pilot.press("s")
        assert str(body.render()) == cell.item.stdout_text.rstrip("\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("output", ["stdout", "result"])
async def test_pending_reveal_survives_turn_replacement(output: str) -> None:
    app = _app(result="answer\n" * 60, stdout="printed\n" * 60)
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        if output == "stdout":
            cell.toggle_stdout()
        else:
            cell.toggle_expanded()
        # Replace the transcript before the queued scroll runs. The new turn
        # may reuse the same logical IDs while the old subtree is pruning.
        app.store.turns = _app(result="new answer", stdout="new text").store.turns
        app.sync_from_store()
        await pilot.pause()
        replacement = app.query_one(SandboxCellWidget)
        assert replacement is not cell
        assert str(replacement.query_one("#sbx-result").render()) == "new answer"
        assert len(app.query(SandboxChildWidget)) == 1
