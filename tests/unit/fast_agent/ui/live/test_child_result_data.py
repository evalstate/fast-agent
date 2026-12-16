"""Only retained, display-safe child results are available for inspection or copy."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ImageContent,
    TextContent,
)

from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.mcp.tool_result_metadata import (
    set_tool_result_media_preview,
    update_tool_result_display_metadata,
)
from fast_agent.ptc.search import ToolSearchResult
from fast_agent.types import PromptMessageExtended
from fast_agent.ui.live.display_adapter import LiveDisplay, LivePtcToolTranscript
from fast_agent.ui.live.model import ImageBlockItem, SandboxCellItem, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer


def test_copy_orders_repeated_calls_by_start_and_keeps_full_clean_bodies() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    cell = reducer.start_sandbox_cell("sb", "run()")
    transcript = LivePtcToolTranscript(reducer)
    route = SimpleNamespace(destination=SimpleNamespace(server_name="docs", tool_name="get"))
    for cid in ("sb::ptc-1", "sb::ptc-2"):
        transcript.start(route, None, {"page": 1}, cid)

    first, second = cell.calls
    transcript.finish(
        second.call_id,
        result=CallToolResult(content=[TextContent(type="text", text="denied")], is_error=True),
    )
    assert first.result_artifact is None
    failed = second.result_artifact
    assert failed is not None and failed.kind == "error"

    body = "  title\n\n" + "x" * 1024 + "\n"
    transcript.finish(
        first.call_id,
        result=CallToolResult(
            content=[
                TextContent(type="text", text="\x1b[31m  title\x1b[0m\x00\r\n"),
                TextContent(type="text", text="x" * 1024 + "\n"),
            ],
            structured_content={"other": "not appended"},
            meta={"private": "not appended"},
        ),
    )
    reducer.finish_sandbox_cell(
        "sb", result_text="Script completed in 0.2s (2 calls)\nOutput:\nprinted\nResult:\nreturned"
    )

    script, a, b, stdout, returned = store.copyable_artifacts()
    assert [script.content, a.content, b.content, stdout.content, returned.content] == [
        "run()",
        body,
        "denied",
        "printed",
        "returned",
    ]
    assert a.kind == "output" and b.kind == "error"
    assert a.label != b.label
    assert all("docs.get" in art.label for art in (a, b))
    assert first.result_artifact is not None
    assert a.item_id == first.result_artifact.item_id
    assert b.item_id == failed.item_id
    assert len({art.item_id for art in store.copyable_artifacts()}) == 5


@pytest.mark.parametrize("route", ["mcp", "shell", "builtin"])
@pytest.mark.parametrize("hidden", [False, True])
def test_child_projection_handles_structured_content_and_hidden_media(
    route: str, hidden: bool
) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    cell = reducer.start_sandbox_cell("sb", "")
    display = LiveDisplay(store, reducer)
    transcript = LivePtcToolTranscript(reducer)
    cid = "sb::ptc-1"
    data = {"records": ["café", 42]}
    result = CallToolResult(
        content=[TextContent(type="text", text="secret" if hidden else "   ")],
        structured_content=data,
        meta={"private": "not part of the body"},
    )
    update_tool_result_display_metadata(result, {"hide_output": hidden})
    image = ImageContent(
        type="image",
        mime_type="image/png",
        data="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
    )
    set_tool_result_media_preview(result, [image])

    if route == "mcp":
        transcript.start(SimpleNamespace(name="get"), None, {}, cid)
        transcript.finish(cid, result=result)
    elif route == "shell":
        transcript.start_shell(cid, {"command": "ls"})
        transcript.finish_shell(cid, result=result)
    else:
        display.show_tool_call("get", {}, tool_call_id=cid, source_label="PTC")
        display.show_tool_result(result, tool_name="get", tool_call_id=cid, source_label="PTC")

    (call,) = cell.calls
    assert call.state == "completed"
    images = [item for item in store.all_items() if isinstance(item, ImageBlockItem)]
    if hidden:
        assert not images
        assert not call.full_result and not call.result_summary and not call.error_text
        assert call.result_artifact is None
        assert not store.copyable_artifacts()
    else:
        if route != "shell":
            assert len(images) == 1
        assert call.result_artifact is not None
        assert json.loads(call.result_artifact.content) == data


@pytest.mark.parametrize("hidden", [False, True])
def test_shell_tracks_process_and_exit_without_copying_metadata(hidden: bool) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    cell = reducer.start_sandbox_cell("sb", "")
    transcript = LivePtcToolTranscript(reducer)
    transcript.start_shell("sh", {"command": "run tests"})
    result = CallToolResult(
        content=[TextContent(type="text", text="failed")],
        meta={"fast-agent.process": {"process_id": "process-9"}},
    )
    update_tool_result_display_metadata(result, {"exit_code": 2, "hide_output": hidden})
    transcript.finish_shell("sh", result=result)
    (call,) = cell.calls
    assert reducer.get_process_command("process-9") == "run tests"
    assert call.state == "failed"
    if hidden:
        assert not call.error_text and call.result_artifact is None
    else:
        assert call.result_artifact is not None
        assert call.result_artifact.kind == "error"
        assert call.result_artifact.content == "failed"


def test_missing_blank_and_metadata_only_bodies_are_not_copy_targets() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    cell = reducer.start_sandbox_cell("sb", "")
    transcript = LivePtcToolTranscript(reducer)
    transcript.start_shell("a", {"command": "sleep 5"})
    transcript.finish_shell(
        "a", result=CallToolResult(content=[], meta={"process_id": "process-2"})
    )
    transcript.start_shell("b")
    transcript.finish_shell("b", cancelled=True)
    reducer.start_sandbox_child_call("c", "get")
    reducer.finish_sandbox_child_call("c", result_text=" \r\n\x00")
    assert all(call.result_artifact is None for call in cell.calls)
    assert not store.copyable_artifacts()

    search = ToolSearchResult(text="async def get(): ...", status="matches")
    LiveDisplay(store, reducer).show_tool_search({}, search, tool_call_id="sb::ptc-4")
    (artifact,) = store.copyable_artifacts()
    assert artifact.content == search.text


def test_history_ledger_does_not_invent_child_results() -> None:
    store = SessionActivityStore()
    request = CallToolRequest(
        method="tools/call",
        params=CallToolRequestParams(name="exec_sandbox", arguments={"code": "run()"}),
    )
    result = CallToolResult(
        content=[TextContent(type="text", text="Script completed in 0.2s (1 call)\nResult:\n42")],
        meta={FAST_AGENT_PTC_CALLS: [{"id": "sb::ptc-1", "tool": "docs__get", "is_error": True}]},
    )
    ActivityReducer(store).hydrate_from_history(
        [
            PromptMessageExtended(role="user", content=[TextContent(type="text", text="go")]),
            PromptMessageExtended(role="assistant", content=[], tool_calls={"sb": request}),
            PromptMessageExtended(role="user", content=[], tool_results={"sb": result}),
        ]
    )
    (cell,) = [item for item in store.all_items() if isinstance(item, SandboxCellItem)]
    (child,) = cell.calls
    assert child.state == "failed" and child.result_artifact is None
    assert [art.content for art in store.copyable_artifacts()] == ["run()", "42"]


def test_suppressed_nested_tool_is_not_copyable() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    cell = reducer.start_sandbox_cell("sb", "work()")
    transcript = LivePtcToolTranscript(reducer)
    transcript.start(SimpleNamespace(name="work"), None, {}, "sb::ptc-1")
    result = CallToolResult(content=[TextContent(type="text", text="private")])
    update_tool_result_display_metadata(result, {"suppress_display": True})
    transcript.finish("sb::ptc-1", result=result)
    assert not cell.calls[0].full_result
    assert [a.content for a in store.copyable_artifacts()] == ["work()"]


@pytest.mark.parametrize("late_event", ["finish", "close"])
def test_late_transcript_event_cannot_seal_new_call_with_same_id(late_event: str) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("one")
    reducer.start_sandbox_cell("s", "await shell()")
    old = LivePtcToolTranscript(reducer)
    old.start_shell("s::ptc-1")
    reducer.end_turn(cancelled=True)

    reducer.begin_turn("two")
    cell = reducer.start_sandbox_cell("s", "await shell()")
    current = LivePtcToolTranscript(reducer)
    current.start_shell("s::ptc-1")
    if late_event == "finish":
        old.finish_shell(
            "s::ptc-1", result=CallToolResult(content=[TextContent(type="text", text="stale")])
        )
    else:
        old.close()
    assert cell.calls[0].state == "running"
    assert not cell.calls[0].full_result


def test_hidden_legacy_search_result_is_not_copyable_or_discovered() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    cell = reducer.start_sandbox_cell("sb", "run()")
    result = CallToolResult(content=[TextContent(type="text", text="def hidden_tool(): ...")])
    update_tool_result_display_metadata(result, {"hide_output": True})
    LiveDisplay(store, reducer).show_tool_search({}, result, tool_call_id="sb::ptc-1")
    assert not store.discovered_tools
    assert not cell.calls[0].full_result
    assert [a.content for a in store.copyable_artifacts()] == ["run()"]
