"""Replay private child bodies only for their own sandbox result and ledger row."""

from __future__ import annotations

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent

from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.mcp.tool_result_metadata import update_tool_result_display_metadata
from fast_agent.ptc.transcript import ChildSnapshot, SandboxResult
from fast_agent.types import PromptMessageExtended
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import SandboxCellItem, SessionActivityStore, ToolSearchSummary
from fast_agent.ui.live.reducer import ActivityReducer


def _resume(
    *results: tuple[str, CallToolResult],
) -> tuple[SessionActivityStore, list[SandboxCellItem]]:
    history = [PromptMessageExtended(role="user", content=[TextContent(type="text", text="go")])]
    for parent, result in results:
        request = CallToolRequest(
            method="tools/call",
            params=CallToolRequestParams(name="exec_sandbox", arguments={"code": "run()"}),
        )
        history.extend(
            [
                PromptMessageExtended(role="assistant", content=[], tool_calls={parent: request}),
                PromptMessageExtended(role="user", content=[], tool_results={parent: result}),
            ]
        )
    store = SessionActivityStore()
    ActivityReducer(store).hydrate_from_history(history)
    return store, [item for item in store.all_items() if isinstance(item, SandboxCellItem)]


def test_copy_after_resume_uses_ledger_order_and_restores_full_error() -> None:
    result = SandboxResult(
        content=[TextContent(type="text", text="Script completed in 0.2s (2 calls)\nResult:\n42")],
        meta={
            FAST_AGENT_PTC_CALLS: [
                {"id": "s::ptc-1", "tool": "docs__get", "arguments": {"page": 1}},
                {
                    "id": "s::ptc-2",
                    "tool": "docs__get",
                    "arguments": {"page": 2},
                    "timing_ms": 125,
                    "status": "completed",
                    "is_error": True,
                },
            ]
        },
    )
    body = "title\n\n" + "x" * 1024 + "\n"
    result.transcript = {
        "s::ptc-2": ChildSnapshot(text="denied\nsecond line"),
        "s::ptc-1": ChildSnapshot(text="\x1b[32m" + body + "\x1b[0m"),
        "s::ptc-3": ChildSnapshot(text="orphan"),
    }
    store, (cell,) = _resume(("s", result))
    first, second = cell.calls
    assert first.args == {"page": 1} and second.args == {"page": 2}
    assert first.full_result == body and first.result_summary == "title"
    assert second.state == "failed" and second.error_text == "denied"
    assert second.duration_s == 0.125
    script, a, b, returned = store.copyable_artifacts()
    assert [script.content, a.content, b.content, returned.content] == [
        "run()",
        body,
        "denied\nsecond line",
        "42",
    ]
    assert a.kind == "output" and b.kind == "error"
    assert a.item_id != b.item_id and a.label != b.label


@pytest.mark.parametrize("parent", ["s", "other"])
def test_reused_ids_keep_results_and_copy_targets_separate(parent: str) -> None:
    first = SandboxResult(content=[], meta={FAST_AGENT_PTC_CALLS: [{"id": "c", "tool": "a"}]})
    second = SandboxResult(content=[], meta={FAST_AGENT_PTC_CALLS: [{"id": "c", "tool": "b"}]})
    first.transcript = {"c": ChildSnapshot(text="one")}
    second.transcript = {"c": ChildSnapshot(text="two")}

    store, (a, b) = _resume(("s", first), (parent, second))
    assert [(c.tool_name, c.full_result) for c in a.calls + b.calls] == [("a", "one"), ("b", "two")]
    _, one, _, two = store.copyable_artifacts()
    assert one.content == "one" and two.content == "two"
    assert one.item_id != two.item_id


def test_legacy_or_missing_snapshot_never_infers_text_from_parent() -> None:
    parent = TextContent(type="text", text="Script completed in 0.2s (1 call)\nResult:\nparent")
    ledger = {FAST_AGENT_PTC_CALLS: [{"id": "c", "tool": "get"}]}
    legacy = CallToolResult(content=[parent], meta=ledger)
    partial = SandboxResult(content=[parent], meta=ledger)
    partial.transcript = {"missing": ChildSnapshot(text="not c")}

    store, (a, b) = _resume(("s", legacy), ("t", partial))
    assert len(a.calls) == len(b.calls) == 1
    assert all(not call.full_result for call in a.calls + b.calls)
    assert [art.content for art in store.copyable_artifacts()] == ["run()", "parent"] * 2


def test_raised_and_cancelled_are_not_completed_results() -> None:
    result = SandboxResult(
        content=[],
        meta={
            FAST_AGENT_PTC_CALLS: [
                {"id": "a", "tool": "get", "status": "raised"},
                {"id": "b", "tool": "get", "status": "cancelled"},
            ]
        },
    )
    result.transcript = {"a": ChildSnapshot(text="stale"), "b": ChildSnapshot(text="stale")}
    store, (cell,) = _resume(("s", result))
    assert [call.state for call in cell.calls] == ["failed", "cancelled"]
    assert [art.content for art in store.copyable_artifacts()] == ["run()"]


def _summary(status: str) -> ToolSearchSummary:
    return ToolSearchSummary(
        query="get", server="docs", status=status, top_match=None, already_shown=0, sources=()
    )


@pytest.mark.parametrize("hidden", [True, False])
def test_discovery_only_from_visible_typed_searches(hidden: bool) -> None:
    result = SandboxResult(
        content=[],
        meta={
            FAST_AGENT_PTC_CALLS: [
                {"id": "a", "tool": "search_tools"},
                {"id": "b", "tool": "search_tools"},
                {"id": "c", "tool": "search_tools"},
                {"id": "d", "tool": "search_tools"},
                {"id": "e", "tool": "search_tools"},
                {"id": "f", "tool": "remote__search_tools"},
            ]
        },
    )
    summary = _summary("1 match")
    echo = "async def echoed() -> str:"
    result.transcript = {
        "a": ChildSnapshot(
            text="async def get() -> str:\nasync def stub(...) -> ...", search=summary
        ),
        "b": ChildSnapshot(text=echo, search=_summary("unknown server")),
        "c": ChildSnapshot(text=echo, search=_summary("no matches")),
        "d": ChildSnapshot(text=echo, search=_summary("no remaining matches")),
        "e": ChildSnapshot(text=echo),
        "f": ChildSnapshot(text=echo, search=summary),
    }
    update_tool_result_display_metadata(result, {"hide_output": hidden})
    store, (cell,) = _resume(("s", result))
    if hidden:
        assert all(not call.full_result and call.search is None for call in cell.calls)
        assert not store.discovered_tools
        assert [art.content for art in store.copyable_artifacts()] == ["run()"]
    else:
        assert store.discovered_tools == {"get"}
        assert cell.calls[0].search == summary
        assert cell.calls[1].search == _summary("unknown server")
        assert cell.calls[4].search is cell.calls[5].search is None


def test_live_parent_result_does_not_replay_stale_transcript() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    cell = reducer.start_sandbox_cell("s", "run()")
    reducer.start_sandbox_child_call("s::ptc-1", "get")
    reducer.finish_sandbox_child_call("s::ptc-1", result_text="live")
    result = SandboxResult(
        content=[],
        meta={
            FAST_AGENT_PTC_CALLS: [
                {"id": "s::ptc-1", "tool": "get"},
                {"id": "s::ptc-2", "tool": "get"},
            ]
        },
    )
    result.transcript = {
        "s::ptc-1": ChildSnapshot(text="stale"),
        "s::ptc-2": ChildSnapshot(text="stale"),
    }
    LiveDisplay(store, reducer).show_tool_result(result, tool_name="exec_sandbox", tool_call_id="s")
    assert [call.full_result for call in cell.calls] == ["live", ""]


@pytest.mark.parametrize("new_turn", [False, True])
def test_live_provider_id_reuse_cannot_overwrite_previous_cell(new_turn: bool) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    reducer.begin_turn("run")
    cid = "s::ptc-1"
    cells = []
    for name in ("first", "second"):
        if new_turn and name == "second":
            reducer.end_turn()
            reducer.begin_turn("again")
        cells.append(reducer.start_sandbox_cell("s", f"{name}()"))
        reducer.start_sandbox_child_call(cid, name)
        reducer.finish_sandbox_child_call(cid, result_text=name)
        result = SandboxResult(content=[], meta={FAST_AGENT_PTC_CALLS: [{"id": cid, "tool": name}]})
        display.show_tool_result(result, tool_name="exec_sandbox", tool_call_id="s")
        assert result.transcript[cid].text == name

    assert cells[0] is not cells[1]
    assert [c.calls[0].tool_name for c in cells] == ["first", "second"]
    _, first, _, second = store.copyable_artifacts()
    assert (first.content, second.content) == ("first", "second")
    assert first.item_id != second.item_id


def test_late_child_completion_cannot_overwrite_cancelled_turn() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("run")
    reducer.start_sandbox_cell("s", "run()")
    call = reducer.start_sandbox_child_call("s::ptc-1", "work")
    reducer.end_turn(cancelled=True)
    reducer.finish_sandbox_child_call("s::ptc-1", result_text="late data")
    assert call.state == "cancelled"
    assert call.result_artifact is None


def test_hidden_sandbox_result_excludes_both_output_channels_live_and_replayed() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    cell = reducer.start_sandbox_cell("s", "run()")
    reducer.start_sandbox_child_call("s::ptc-1", "work")
    reducer.finish_sandbox_child_call("s::ptc-1", result_text="private child result", is_error=True)
    result = SandboxResult(
        meta={FAST_AGENT_PTC_CALLS: [{"id": "s::ptc-1", "tool": "work", "is_error": True}]},
        content=[
            TextContent(
                type="text",
                text="Script completed in 0.2s (1 call)\nOutput:\nprivate\nResult:\nsecret",
            )
        ],
    )
    update_tool_result_display_metadata(result, {"hide_output": True})
    LiveDisplay(store, reducer).show_tool_result(result, tool_name="exec_sandbox", tool_call_id="s")
    restored, (resumed,) = _resume(("s", result))
    for item in (cell, resumed):
        assert not item.stdout_text and not item.return_text
        (child,) = item.calls
        assert not child.full_result and not child.result_summary and not child.error_text
    assert [a.content for a in store.copyable_artifacts()] == ["run()"]
    assert [a.content for a in restored.copyable_artifacts()] == ["run()"]
