"""Fullscreen history budgeting contracts against Textual's mounted tree."""

from unittest.mock import patch

import pytest

from fast_agent.ui.live.model import (
    AssistantProseItem,
    PeerReportItem,
    PluginPostTurnItem,
    ReasoningItem,
    SandboxChildCall,
    SessionActivityStore,
    SubagentGroupItem,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.widgets import TranscriptTurnContainer, turn_dom_node_budget
from fast_agent.ui.live.workbench_app import EarlierTurnsBanner, WorkbenchApp


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "results",
    [[], [" ", ""], ["", "value", ""], ["result"] * 55],
    ids=["no-calls", "no-artifacts", "mixed", "preview-limit"],
)
async def test_budget_matches_peak_mounted_turn_across_modes(results: list[str]) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    turn = reducer.begin_turn("Inspect files")
    tid = turn.turn_id
    turn.items.append(ReasoningItem("reason", tid, text="Plan", streaming=False))
    cell = reducer.start_sandbox_cell("s", code="print('ok')")
    reducer.finish_sandbox_cell("s", result_text="ok")
    cell.calls = [
        SandboxChildCall(str(i), "read", state="completed", full_result=result)
        for i, result in enumerate(results)
    ]
    turn.items.append(PeerReportItem("report", tid, sender="peer", body="Done"))
    turn.items.append(SubagentGroupItem("group", tid))
    reducer.start_tool_call("read", tool_use_id="tool")
    reducer.finish_tool_call("tool", result_text="ok")
    reducer.append_prose("Answer\n\n```python\nprint(1)\n```\n\nMore\n\n~~~\noutput\n~~~")
    reducer.end_turn()
    turn.items.append(PluginPostTurnItem("plugin", tid, text="Extra"))

    reserved = turn_dom_node_budget(turn)
    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        counts = []
        for _ in range(4):
            await pilot.pause()
            container = app.query_one(TranscriptTurnContainer)
            counts.append(1 + len(container.walk_children()))
            await pilot.press("f3")
        assert reserved == max(counts)


@pytest.mark.asyncio
async def test_window_boundary_is_stable_and_oversized_turns_can_be_revealed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for i in range(2):
        reducer.begin_turn(f"Prompt {i}")
        reducer.start_sandbox_cell(str(i), code="print(1)")
        reducer.finish_sandbox_cell(str(i), result_text="ok")
        reducer.append_prose("Done")
        if i == 0:
            reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        await pilot.pause()
        older, active = app.query(TranscriptTurnContainer)
        peak = sum(1 + len(c.walk_children()) for c in (older, active))
        app._dom_window_nodes = peak
        app.sync_from_store()
        await pilot.pause()
        assert list(app.query(TranscriptTurnContainer)) == [older, active]

        app._dom_window_nodes -= 1
        app.sync_from_store()
        await pilot.pause()
        for _ in range(4):
            await pilot.press("f3")
            await pilot.pause()
            assert list(app.query(TranscriptTurnContainer)) == [active]
            assert app.query_one(EarlierTurnsBanner).hidden_count == 1

        # Even if the active turn alone exceeds a page, one activation must
        # make progress and keep the active widget intact.
        monkeypatch.setattr(WorkbenchApp, "DEFAULT_DOM_WINDOW_NODES", 1)
        app._dom_window_nodes = 1
        app.sync_from_store()
        await pilot.pause()
        assert list(app.query(TranscriptTurnContainer)) == [active]
        await pilot.click("#earlier-turns-banner")
        await pilot.pause()
        restored, latest = app.query(TranscriptTurnContainer)
        assert restored.turn is store.turns[0]
        assert latest is active
        assert not app.query(EarlierTurnsBanner)

        reducer.start_sandbox_cell("extra", code="print(2)")
        app.sync_from_store()
        await pilot.pause()
        assert list(app.query(TranscriptTurnContainer)) == [restored, active]
        reducer.end_turn()
        app.sync_from_store()
        await pilot.pause()
        assert list(app.query(TranscriptTurnContainer)) == [restored, active]
        reducer.begin_turn("Next")
        app.sync_from_store()
        await pilot.pause()
        assert restored not in app.query(TranscriptTurnContainer)


@pytest.mark.asyncio
async def test_short_followup_keeps_large_mounted_answer_until_window_refills() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Earlier")
    reducer.end_turn()
    previous = reducer.begin_turn("Investigate")
    for i in range(8):
        cell = reducer.start_sandbox_cell(str(i), code="print(1)")
        reducer.finish_sandbox_cell(str(i), result_text="ok")
        cell.calls = [
            SandboxChildCall(f"{i}-{j}", "read", state="completed", full_result="ok")
            for j in range(4)
        ]
    reducer.append_prose("Previous answer\n" * 40)
    reducer.end_turn()

    latest = reducer.begin_turn("Follow up")
    app = WorkbenchApp(store=store, reducer=reducer)
    app._dom_window_nodes = turn_dom_node_budget(previous) + turn_dom_node_budget(latest)
    async with app.run_test(size=(90, 36)) as pilot:
        await pilot.pause()
        mounted, current = app.query(TranscriptTurnContainer)
        reducer.start_sandbox_cell("next", code="print(2)")
        reducer.finish_sandbox_cell("next", result_text="ok")
        reducer.append_prose("Short reply")
        app.sync_from_store()
        await pilot.pause()

        # Detailed reserves child rows even though Clean has room for the
        # previous answer. Crossing the cap must not blank the top of the pane.
        scroll = app.query_one("#transcript-scroll")
        assert mounted.region.overlaps(scroll.content_region)
        assert current.region.overlaps(scroll.content_region)
        for _ in range(4):
            assert list(app.query(TranscriptTurnContainer)) == [mounted, current]
            assert app.query_one(EarlierTurnsBanner).hidden_count == 1
            await pilot.press("f3")
        reducer.end_turn()
        await pilot.pause()
        assert list(app.query(TranscriptTurnContainer)) == [mounted, current]

        # The same history on a cold start still obeys the original cap.
        cold = WorkbenchApp(store=store, reducer=reducer)
        cold._dom_window_nodes = app._dom_window_nodes
        assert cold._select_windowed_turns(store.turns) == ([latest], 2)

        # The grace is bounded, not a permanent pin or a larger page.
        reducer.begin_turn("More work")
        for i in range(5):
            reducer.start_sandbox_cell(f"extra-{i}", code="print(3)")
            reducer.finish_sandbox_cell(f"extra-{i}", result_text="ok")
        app.sync_from_store()
        await pilot.pause()
        assert [c.turn for c in app.query(TranscriptTurnContainer)] == store.turns[-2:]
        assert app.query_one(EarlierTurnsBanner).hidden_count == 2


def test_sealed_fences_are_not_reparsed_on_stream_updates() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sealed = reducer.begin_turn("Code")
    reducer.append_prose("```python\nprint(1)\n```")
    reducer.end_turn()
    reducer.begin_turn("Next")
    app = WorkbenchApp(store=store, reducer=reducer)
    app._dom_window_nodes = sum(turn_dom_node_budget(turn) for turn in store.turns)
    assert app._select_windowed_turns(store.turns)[1] == 0
    with patch("fast_agent.ui.live.widgets.split_markdown_fences", side_effect=AssertionError):
        reducer.append_prose("Streaming")
        assert app._select_windowed_turns(store.turns)[1] == 1
        reducer.append_prose(" more")
        assert app._select_windowed_turns(store.turns)[1] == 1

    # A same-length replacement must invalidate the excluded turn's cost.
    index = next(i for i, item in enumerate(sealed.items) if isinstance(item, AssistantProseItem))
    sealed.items[index] = AssistantProseItem("new", sealed.turn_id, markdown_text="Short")
    app._dom_window_nodes = sum(turn_dom_node_budget(turn) for turn in store.turns)
    assert app._select_windowed_turns(store.turns)[1] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", ["failure", "reasoning"])
async def test_automatic_expansion_splits_rollups_at_window_boundary(separator: str) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store, reasoning_mode="show")
    reducer.begin_turn("Earlier")
    reducer.append_prose("First answer")
    reducer.end_turn()
    latest = reducer.begin_turn("Inspect")
    reducer.start_tool_call("read", tool_use_id="a")
    reducer.finish_tool_call("a", result_text="ok")
    if separator == "failure":
        reducer.start_tool_call("write", tool_use_id="b")
        reducer.finish_tool_call("b", result_text="denied", is_error=True)
    else:
        reducer.append_reasoning("Try again")
        reducer.seal_reasoning()
    reducer.start_tool_call("list", tool_use_id="c")
    reducer.finish_tool_call("c", result_text="ok")
    reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        await pilot.pause()
        older, newer = app.query(TranscriptTurnContainer)
        peak = sum(1 + len(c.walk_children()) for c in (older, newer))
        app._dom_window_nodes = peak - 1
        app.sync_from_store()
        await pilot.pause()
        for _ in range(4):
            assert list(app.query(TranscriptTurnContainer)) == [newer]
            assert newer.turn is latest
            await pilot.press("f3")


@pytest.mark.asyncio
async def test_rollback_does_not_leave_an_unbudgeted_header() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    turn = reducer.begin_turn("Retry")
    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        prose = reducer.append_prose("An interrupted answer")
        assert prose is not None
        await pilot.pause()
        container = app.query_one(TranscriptTurnContainer)
        assert container.query(".assistant-turn-header")
        reducer.rollback_stream_attempt({prose.item_id})
        await pilot.pause()
        assert 1 + len(container.walk_children()) == turn_dom_node_budget(turn)
        retry = reducer.append_prose("Another attempt")
        assert retry is not None
        await pilot.pause()
        # A second retry can arrive while Textual is still pruning the old header.
        reducer.rollback_stream_attempt({retry.item_id})
        app.sync_from_store()
        reducer.append_prose("Retry succeeded")
        reducer.end_turn()
        app.sync_from_store()
        await pilot.pause()
        assert len(container.query(".assistant-turn-header")) == 1
        assert 1 + len(container.walk_children()) == turn_dom_node_budget(turn)


@pytest.mark.asyncio
async def test_late_footer_rebudgets_and_renders_in_clean() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for i in range(2):
        reducer.begin_turn(f"Prompt {i}")
        reducer.append_prose("Done")
        reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        await pilot.pause()
        older, latest = app.query(TranscriptTurnContainer)
        app._dom_window_nodes = sum(1 + len(c.walk_children()) for c in (older, latest))
        previous = len(latest.walk_children())
        assert reducer.attach_assistant_footer_chips(["search ×2"])
        await pilot.pause()
        assert list(app.query(TranscriptTurnContainer)) == [latest]
        assert len(latest.walk_children()) == previous + 1


@pytest.mark.asyncio
async def test_late_failure_is_not_hidden_by_receipt_only_sync() -> None:
    from fast_agent.ui.live.widgets import ToolRowWidget

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Read")
    reducer.start_tool_call("read", tool_use_id="late")
    reducer.end_turn(cancelled=True)
    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not app.query_one(ToolRowWidget).display
        reducer.finish_tool_call("late", result_text="denied", is_error=True)
        await pilot.pause()
        await pilot.press("f3")
        assert app.query_one(ToolRowWidget).display


@pytest.mark.asyncio
async def test_repeated_compaction_in_sealed_command_updates_on_compact() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Read")
    reducer.end_turn()
    reducer.add_notice("compaction", "Compacted")
    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        await pilot.pause()
        reducer.add_notice("compaction", "Compacted")
        await pilot.press("f3")
        header = str(app.query_one("#whisper-header").render())
        assert "×2" in header or "x2" in header
