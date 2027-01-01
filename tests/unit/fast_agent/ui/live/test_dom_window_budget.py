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
from fast_agent.ui.live.widgets import (
    MinimalRollupWidget,
    PayloadStatic,
    SandboxCellWidget,
    SandboxChildWidget,
    TranscriptTurnContainer,
    turn_dom_node_budget,
)
from fast_agent.ui.live.workbench_app import EarlierTurnsBanner, WorkbenchApp


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "results",
    [[], [" ", ""], ["", "value", ""], ["result"] * 55],
    ids=["no-calls", "no-artifacts", "mixed", "preview-limit"],
)
async def test_budget_covers_mounted_turn_without_reserving_hidden_calls(
    results: list[str],
) -> None:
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

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        for _ in range(4):
            await pilot.pause()
            container = app.query_one(TranscriptTurnContainer)
            reserved = turn_dom_node_budget(turn, disclosure=app.disclosure)
            actual = 1 + len(container.walk_children())
            assert actual <= reserved
            if app.disclosure in ("none", "minimal") or container.query(SandboxChildWidget):
                assert reserved == actual
            await pilot.press("f3")


@pytest.mark.asyncio
async def test_folded_sandbox_preserves_history_and_rebuilds_only_the_requested_cell() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Earlier")
    reducer.append_prose("Keep this answer")
    reducer.end_turn()
    reducer.begin_turn("Inspect")
    for i in range(2):
        cell = reducer.start_sandbox_cell(str(i), code=f"print({i})")
        reducer.finish_sandbox_cell(str(i), result_text="ok")
        cell.calls = [SandboxChildCall(str(i), "read", state="completed", full_result=f"file {i}")]
    reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)
    # Enough for both turns with folded steps, not two full sandbox trees.
    app._dom_window_nodes = 24
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()
        earlier, latest = app.query(TranscriptTurnContainer)
        assert not app.query(EarlierTurnsBanner)
        assert not latest.query("SandboxCellWidget PayloadStatic")
        assert not latest.query(SandboxChildWidget)
        rollup = latest.query_one(MinimalRollupWidget)
        rollup.focus()
        await pilot.press("right", "down")
        first, second = latest.query(SandboxCellWidget)
        assert app.focused is first
        assert not first.query(PayloadStatic)
        for _ in range(2):
            await pilot.press("right", "right", "enter")
            child = first.query_one(SandboxChildWidget)
            assert app.focused is child
            assert str(child.query_one(PayloadStatic).render()) == "file 0"
            assert not second.query(PayloadStatic)
            assert not second.query(SandboxChildWidget)
            app.sync_from_store()
            await pilot.pause()
            assert list(app.query(TranscriptTurnContainer)) == [earlier, latest]
            await pilot.press("left", "left", "left")
            assert app.focused is first
            assert not first.query(SandboxChildWidget)
            assert not first.query(PayloadStatic)
            assert any(a.content == "file 0" for a in store.copyable_artifacts())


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
        reducer.append_prose("Done" if i == 0 else "Answer\n" * 30)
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

        # Only offscreen turns are eligible for automatic eviction.
        assert not app.screen.can_view_partial(older)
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
        app.action_scroll_transcript_top()
        await pilot.pause()
        await pilot.click("#earlier-turns-banner")
        await pilot.pause()
        restored, latest = app.query(TranscriptTurnContainer)
        assert restored.turn is store.turns[0]
        assert latest is active
        assert not app.query(EarlierTurnsBanner)

        # Explicit reveals survive the active turn even back at the live edge.
        app.action_scroll_to_live()
        await pilot.pause()
        assert not app.screen.can_view_partial(restored)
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
    for i in range(16):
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
        page = cold._select_windowed_turns(store.turns)
        assert page.turns == [latest] and page.start == 2

        # Outgrowing the short-followup grace is not enough to evict
        # an answer that is still visible in Clean.
        reducer.begin_turn("More work")
        for i in range(5):
            reducer.start_sandbox_cell(f"extra-{i}", code="print(3)")
            reducer.finish_sandbox_cell(f"extra-{i}", result_text="ok")
        app.sync_from_store()
        await pilot.pause()
        assert scroll.can_view_partial(mounted)
        # Expanding the tools can temporarily push the answer off screen.
        # Cycling views alone must not evict it when we return to Clean.
        for _ in range(4):
            await pilot.press("f3")
            assert app.query_one(EarlierTurnsBanner).hidden_count == 1
        assert scroll.can_view_partial(mounted)

        reducer.append_prose("More work\n" * 40)
        await pilot.pause()
        reducer.end_turn()
        await pilot.pause()
        assert [c.turn for c in app.query(TranscriptTurnContainer)] == store.turns[-2:]
        assert app.query_one(EarlierTurnsBanner).hidden_count == 2


@pytest.mark.asyncio
async def test_tool_burst_keeps_visible_answers_until_they_scroll_offscreen() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for i in range(2):
        reducer.begin_turn(f"Question {i}")
        reducer.append_prose("Previous answer\n" * (40 if i == 0 else 1))
        reducer.end_turn()
    latest = reducer.begin_turn("Investigate")
    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()
        scroll = app.query_one("#transcript-scroll")
        first, second, current = app.query(TranscriptTurnContainer)
        assert first.region.y < scroll.content_region.y
        assert scroll.can_view_partial(first)

        # This would fill a page in Detailed but not in Clean.
        for i in range(14):
            cell = reducer.start_sandbox_cell(str(i), code="print(1)")
            reducer.finish_sandbox_cell(str(i), result_text="ok")
            cell.calls = [
                SandboxChildCall(f"{i}-{j}", "read", state="completed", full_result="ok")
                for j in range(40)
            ]
        assert turn_dom_node_budget(latest, disclosure="detail") > app.DEFAULT_DOM_WINDOW_NODES
        cold = WorkbenchApp(store=store, reducer=reducer)
        page = cold._select_windowed_turns(store.turns)
        assert page.turns == store.turns and page.start == 0
        # Exercise viewport protection even after the cheap folded budget fills.
        app._dom_window_nodes = turn_dom_node_budget(latest)
        app.sync_from_store()
        await pilot.pause()
        assert list(app.query(TranscriptTurnContainer)) == [first, second, current]
        assert scroll.can_view_partial(first)
        assert not app.query(EarlierTurnsBanner)

        # Once real output pushes both answers clear, the next update can prune them.
        reducer.append_prose("Long result\n" * 40)
        await pilot.pause()
        assert not scroll.can_view_partial(second)
        reducer.end_turn()
        await pilot.pause()
        assert list(app.query(TranscriptTurnContainer)) == [current]
        assert app.query_one(EarlierTurnsBanner).hidden_count == 2


@pytest.mark.asyncio
async def test_window_does_not_move_under_a_scrolled_back_reader() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for i in range(6):
        reducer.begin_turn(f"Question {i}")
        reducer.append_prose(f"Answer {i}\n" * 12)
        reducer.end_turn()
    app = WorkbenchApp(store=store, reducer=reducer)
    app._dom_window_turns = 6
    async with app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()
        scroll = app.query_one("#transcript-scroll")
        first, reading, *_ = app.query(TranscriptTurnContainer)
        app.action_scroll_transcript_top()
        await pilot.pause()
        app.action_scroll_transcript_lines(reading.region.y - scroll.content_region.y + 2)
        await pilot.pause()
        assert not scroll.can_view_partial(first)
        assert scroll.can_view_partial(reading)
        before = reading.region.y

        # Even removing a turn *above* the viewport would shift the text being read.
        reducer.begin_turn("New activity")
        reducer.append_prose("Working...\n" * 30)
        await pilot.pause()
        assert scroll.can_view_partial(reading)
        assert reading.region.y == before
        assert not app.query(EarlierTurnsBanner)

        app.action_scroll_to_live()
        await pilot.pause()
        reducer.end_turn()
        await pilot.pause()
        assert scroll.scroll_y == scroll.max_scroll_y
        assert app.query_one(EarlierTurnsBanner).hidden_count == 1
        assert first not in app.query(TranscriptTurnContainer)


def test_sealed_fences_are_not_reparsed_on_stream_updates() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sealed = reducer.begin_turn("Code")
    reducer.append_prose("```python\nprint(1)\n```")
    reducer.end_turn()
    reducer.begin_turn("Next")
    app = WorkbenchApp(store=store, reducer=reducer)
    app._dom_window_nodes = sum(turn_dom_node_budget(turn) for turn in store.turns)
    assert app._select_windowed_turns(store.turns).start == 0
    with patch("fast_agent.ui.live.widgets.split_markdown_fences", side_effect=AssertionError):
        reducer.append_prose("Streaming")
        assert app._select_windowed_turns(store.turns).start == 1
        reducer.append_prose(" more")
        assert app._select_windowed_turns(store.turns).start == 1

    # A same-length replacement must invalidate the excluded turn's cost.
    index = next(i for i, item in enumerate(sealed.items) if isinstance(item, AssistantProseItem))
    sealed.items[index] = AssistantProseItem("new", sealed.turn_id, markdown_text="Short")
    app._dom_window_nodes = sum(turn_dom_node_budget(turn) for turn in store.turns)
    assert app._select_windowed_turns(store.turns).start == 0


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
    reducer.append_prose("Answer\n" * 30)
    reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        await pilot.pause()
        older, newer = app.query(TranscriptTurnContainer)
        assert not app.screen.can_view_partial(older)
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
        reducer.append_prose("Done\n" * 30)
        reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        await pilot.pause()
        older, latest = app.query(TranscriptTurnContainer)
        assert not app.screen.can_view_partial(older)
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
