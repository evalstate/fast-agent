"""Phase 4 Track B contract tests: data producers, observer tap, compaction, and chrome state."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent
from rich.text import Text

from fast_agent.constants import (
    ANTHROPIC_CITATIONS_CHANNEL,
    ANTHROPIC_SERVER_TOOLS_CHANNEL,
    FAST_AGENT_ALERT_CHANNEL,
)
from fast_agent.event_progress import ProgressAction, ProgressEvent, SubagentMonitorSnapshot
from fast_agent.history.compaction import CompactionResult, CompactionStrategy
from fast_agent.llm.model_info import ModelInfo
from fast_agent.llm.provider_types import Provider
from fast_agent.types import PromptMessageExtended
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import (
    AssistantProseItem,
    LifecycleNoticeItem,
    SessionActivityStore,
    SubagentGroupItem,
    ToolRowItem,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.progress.display import RichProgressDisplay
from fast_agent.ui.prompt.completion_adapter import CompletionAdapter
from fast_agent.ui.prompt.status_bar.alert_flags import (
    _resolve_alert_flags_from_history,
    resolve_alert_flags_from_history,
)

if TYPE_CHECKING:
    from pathlib import Path


def _make_store_reducer_display() -> tuple[SessionActivityStore, ActivityReducer, LiveDisplay]:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    return store, reducer, display


# ---------------------------------------------------------------------------
# 1. FileEditPreview, apply_patch subject, honest anchor_line, ToolResultSummary
# ---------------------------------------------------------------------------


def test_edit_file_preview_and_honest_anchor_line(tmp_path: Path) -> None:
    target = tmp_path / "sample.py"
    target.write_text("line1\nline2\nunique_target_value = 42\nline4\n", encoding="utf-8")

    store, reducer, display = _make_store_reducer_display()
    store.world.exec_cwd = str(tmp_path)
    reducer.begin_turn("edit sample")

    row = reducer.start_tool_call(
        "edit_file",
        {
            "path": "sample.py",
            "old_string": "old_value = 1",
            "new_string": "unique_target_value = 42",
        },
        tool_use_id="call-edit-1",
    )
    assert isinstance(row, ToolRowItem)
    assert row.file_edit is not None
    assert row.file_edit.kind == "edit"
    assert row.file_edit.paths == ("sample.py",)
    assert row.anchor_line is None

    display.show_tool_result(
        CallToolResult(content=[TextContent(type="text", text="ok")]),
        tool_name="edit_file",
        tool_call_id="call-edit-1",
    )
    assert row.anchor_line == 3

    # Duplicate occurrence -> anchor_line must remain None (honest chrome)
    dup_target = tmp_path / "dup.py"
    dup_target.write_text("dup = 1\nmiddle\ndup = 1\n", encoding="utf-8")
    dup_row = reducer.start_tool_call(
        "edit_file",
        {
            "path": "dup.py",
            "old_string": "x = 0",
            "new_string": "dup = 1",
        },
        tool_use_id="call-edit-2",
    )
    assert isinstance(dup_row, ToolRowItem)
    display.show_tool_result(
        CallToolResult(content=[TextContent(type="text", text="ok")]),
        tool_name="edit_file",
        tool_call_id="call-edit-2",
    )
    assert dup_row.anchor_line is None


def test_apply_patch_subject_single_and_multi_file(tmp_path: Path) -> None:
    store, reducer, _display = _make_store_reducer_display()
    store.world.cwd = str(tmp_path)
    reducer.begin_turn("patch files")

    single_patch = "*** Begin Patch\n*** Add File: alpha.py\n+print(1)\n*** End Patch\n"
    row1 = reducer.start_tool_call(
        "apply_patch",
        {"input": single_patch},
        tool_use_id="patch-1",
    )
    assert isinstance(row1, ToolRowItem)
    assert row1.file_edit is not None
    assert row1.file_edit.kind == "patch"
    assert row1.subject == "alpha.py"

    multi_patch = (
        "*** Begin Patch\n"
        "*** Add File: a.py\n"
        "+a = 1\n"
        "*** Add File: b.py\n"
        "+b = 2\n"
        "*** Add File: c.py\n"
        "+c = 3\n"
        "*** End Patch\n"
    )
    row2 = reducer.start_tool_call(
        "apply_patch",
        {"input": multi_patch},
        tool_use_id="patch-2",
    )
    assert isinstance(row2, ToolRowItem)
    assert row2.file_edit is not None
    assert row2.subject == "3 files"


def test_tool_result_summary_live_and_hydrated() -> None:
    store, reducer, display = _make_store_reducer_display()
    reducer.begin_turn("search models")

    row = reducer.start_tool_call(
        "model_search",
        {"query": "qwen"},
        tool_use_id="hf-1",
        server_name="hf",
    )
    assert isinstance(row, ToolRowItem)
    payload = {
        "models": [
            {"id": "Qwen/Qwen3-8B"},
            {"id": "Qwen/Qwen3-8B-Base"},
            {"id": "Qwen/Qwen3-14B"},
        ]
    }
    res = CallToolResult(content=[TextContent(type="text", text=json.dumps(payload))])
    display.show_tool_result(res, tool_name="model_search", tool_call_id="hf-1")

    assert row.result_preview is not None
    assert row.result_preview.status == "3 models returned"
    assert row.result_preview.labels == ("Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base")
    assert row.result_preview.remaining == 1
    assert row.result_preview.is_collection is True

    # Now verify hydrate_from_history reproduces ToolResultSummary too
    store2 = SessionActivityStore()
    reducer2 = ActivityReducer(store2)
    history = [
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="search")]),
        PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={
                "hf-1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="hf__model_search", arguments={"query": "qwen"}
                    ),
                )
            },
        ),
        PromptMessageExtended(role="user", content=[], tool_results={"hf-1": res}),
    ]
    reducer2.hydrate_from_history(history, agent_name="agent")
    tool_items = [it for it in store2.all_items() if isinstance(it, ToolRowItem)]
    assert len(tool_items) == 1
    assert tool_items[0].result_preview is not None
    assert tool_items[0].result_preview.status == "3 models returned"
    assert tool_items[0].result_preview.labels == ("Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base")


# ---------------------------------------------------------------------------
# 2. RichProgressDisplay.observe tap + SubagentGroupItem + receipts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_progress_observe_when_stopped_and_subagent_group_receipts() -> None:
    store, reducer, display = _make_store_reducer_display()
    reducer.begin_turn("delegate work")

    # Seed two parallel subagent tool calls -> grouped into one SubagentGroupItem
    assert (
        reducer.start_tool_call(
            "subagent",
            {"label": "reviewer-a", "model": "sonnet-4.5"},
            tool_use_id="sub-1",
        )
        is None
    )
    assert (
        reducer.start_tool_call(
            "subagent",
            {"label": "reviewer-b", "model": "gpt-5.1"},
            tool_use_id="sub-2",
        )
        is None
    )

    groups = [it for it in store.all_items() if isinstance(it, SubagentGroupItem)]
    assert len(groups) == 1
    assert len(groups[0].rows) == 2

    # Progress display is STOPPED, yet observe() must still fire!
    pd = RichProgressDisplay()
    pd.stop()
    seen: list[ProgressEvent] = []

    def _tap(ev: ProgressEvent) -> None:
        seen.append(ev)
        if ev.tool_event == "subagent_monitor":
            reducer.upsert_subagent_progress(ev)

    with pd.observe(_tap):
        pd.update(
            ProgressEvent(
                action=ProgressAction.RUNNING,
                target="reviewer-a",
                agent_name="reviewer-a",
                correlation_id="sub-1",
                instance_name="main::subagent::sub-1",
                tool_name="subagent",
                tool_event="subagent_monitor",
                activity="reading reducer.py",
                subagent_monitor=SubagentMonitorSnapshot(
                    model="sonnet-4.5",
                    context_percentage=41.0,
                    state="running",
                    turn=3,
                    input_tokens=38200,
                    cache_percentage=72.0,
                    output_tokens=2100,
                ),
            )
        )
        pd.update(
            ProgressEvent(
                action=ProgressAction.READY,
                target="reviewer-a",
                agent_name="reviewer-a",
                correlation_id="sub-1",
                instance_name="main::subagent::sub-1",
                tool_name="subagent",
                tool_event="subagent_monitor",
                details="done",
                subagent_monitor=SubagentMonitorSnapshot(
                    model="sonnet-4.5",
                    context_percentage=42.0,
                    state="done",
                    turn=4,
                    input_tokens=40000,
                    cache_percentage=75.0,
                    output_tokens=2400,
                ),
            )
        )

    assert len(seen) == 2
    row_a = groups[0].rows["main::subagent::sub-1"]
    assert row_a.label == "reviewer-a"
    assert row_a.turn == 4
    assert row_a.context_pct == 42.0
    assert row_a.input_tokens == 40000
    assert row_a.output_tokens == 2400
    assert row_a.state == "done"
    assert row_a.ended_at is not None

    # Subagent assistant receipt folds into the row and exposes copyable --resume artifact
    await display.show_assistant_message(
        "Found 2 issues in reducer.py\nDetailed breakdown...",
        name="subagent: reviewer-a",
        bottom_items=["session 2612091542-a1b2c3"],
    )
    assert row_a.child_session_id == "2612091542-a1b2c3"
    assert row_a.result_line == "Found 2 issues in reducer.py"
    # Subagent receipt should NOT emit a duplicate AssistantProseItem
    assert not any(isinstance(it, AssistantProseItem) for it in store.all_items())

    artifacts = store.copyable_artifacts()
    session_artifacts = [a for a in artifacts if a.kind == "session"]
    assert len(session_artifacts) == 1
    assert session_artifacts[0].content == "fast-agent go --resume 2612091542-a1b2c3"

    # Normal assistant message propagates bottom_items to footer_chips
    await display.show_assistant_message(
        "Summary of findings.",
        name="agent",
        bottom_items=["web_search x2", "web_fetch x1"],
    )
    prose_items = [it for it in store.all_items() if isinstance(it, AssistantProseItem)]
    assert len(prose_items) == 1
    assert prose_items[0].footer_chips == ["web_search x2", "web_fetch x1"]


# ---------------------------------------------------------------------------
# 3. --resume Citations & Web Badges + Web Activity Notice
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hosted_web_search_is_a_live_step_between_preamble_and_answer() -> None:
    from fast_agent.ui.live.widgets import AssistantProseWidget

    store, reducer, display = _make_store_reducer_display()
    reducer.begin_turn("news")
    preamble = "I’ll check the headlines."
    answer = "Here is the news."
    calls = [
        {"type": "server_tool_use", "name": "web_search", "id": f"ws_{i}", "queries": [f"news {i}"]}
        for i in range(3)
    ]
    message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text=preamble + "\n" + answer)],
        channels={
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [TextContent(type="text", text=json.dumps(calls))]
        },
    )
    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test(size=(100, 30)) as pilot:
        with display.streaming_assistant_message() as handle:
            handle.update(preamble)
            for call in calls:
                event = {
                    "tool_name": "web_search",
                    "presentation_family": "web_search",
                    "tool_use_id": call["id"],
                }
                handle.handle_tool_event("start", event)
                await pilot.pause()
                assert "searching the web" in app.query_one("#rollup-lines").render_line(0).text
                handle.handle_tool_event("stop", event)
            handle.update(answer)
            handle.finalize(message)
        display.attach_assistant_footer_chips(["web_search x3"])
        reducer.end_turn(exit_code=0)
        await pilot.pause()
        steps = [it for it in store.all_items() if isinstance(it, ToolRowItem)]
        assert [it.result_text for it in steps] == ["news 0", "news 1", "news 2"]
        assert all(it.state == "completed" for it in steps)
        before, after = app.query(AssistantProseWidget)
        assert [before.item.plain_text, after.item.plain_text] == [preamble, answer]
        step = app.query_one("#rollup-lines")
        assert before.region.y < step.region.y < after.region.y
        assert "searched the web ×3" in step.render_line(0).text
        assert not after.query("ChromeStatic")
        await pilot.click(step)
        await pilot.pause()
        assert "3 steps" in step.render_line(0).text
        await pilot.click(app.query_one("#tool-header"))
        await pilot.pause()
        assert "news 0" in app.query_one("#tool-body").render_line(0).text


def test_replayed_web_search_uses_its_result_without_adding_a_second_step() -> None:
    store, reducer, _ = _make_store_reducer_display()
    reducer.begin_turn("news")
    blocks = [
        {"type": "server_tool_use", "name": "web_search", "id": "a", "input": {"query": "news"}},
        {
            "type": "web_search_tool_result",
            "tool_use_id": "a",
            "content": {"type": "web_search_tool_result_error"},
        },
    ]
    message = PromptMessageExtended(
        role="assistant",
        channels={
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [TextContent(type="text", text=json.dumps(blocks))]
        },
    )
    reducer.record_provider_tools(message, agent_name="agent")
    reducer.end_turn()
    [row] = [item for item in store.all_items() if isinstance(item, ToolRowItem)]
    assert row.state == "failed" and row.result_text == "news"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["stream", "partial", "static", "resume"])
async def test_hosted_calls_keep_order_and_results_across_live_modes(mode: str) -> None:
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.config import OpenAISettings, Settings
    from fast_agent.context import Context
    from fast_agent.llm.provider.openai.responses import ResponsesLLM

    store, reducer, display = _make_store_reducer_display()
    llm = ResponsesLLM(
        context=Context(config=Settings(responses=OpenAISettings(api_key="test-key"))),
        model="gpt-5",
    )
    response = SimpleNamespace(
        output=[
            SimpleNamespace(type="mcp_list_tools", id="list", server_label="docs", tools=[]),
            SimpleNamespace(type="web_search_call", id="web", status="completed"),
            SimpleNamespace(
                type="mcp_call",
                id="lookup",
                name="search",
                server_label="docs",
                arguments='{"q":"one"}',
                output="found",
                status="completed",
            ),
            SimpleNamespace(
                type="mcp_call",
                id="again",
                name="search",
                server_label="docs",
                arguments='{"q":"two"}',
                output="missing",
                status="failed",
            ),
        ]
    )
    message = PromptMessageExtended(
        role="assistant", channels=llm._responses_server_tool_channels(response, None)
    )
    user = PromptMessageExtended(role="user", content=[TextContent(type="text", text="find")])
    if mode == "resume":
        reducer.hydrate_from_history([user, message] * 2)
    else:
        agent = LlmAgent(AgentConfig("agent"))
        agent.display = display
        for _ in range(2):
            reducer.begin_turn("find")
            if mode == "static":
                await agent.show_assistant_message(message)
            else:
                with display.streaming_assistant_message() as handle:
                    remove = llm.add_tool_stream_listener(handle.handle_tool_event)
                    llm._emit_tool_notification_fallback(
                        response.output, {0, 2} if mode == "partial" else set(), model="gpt-5"
                    )
                    remove()
                    handle.finalize(message)
            reducer.end_turn()

    assert len(store.turns) == 2
    for turn in store.turns:
        rows = [item for item in turn.items if isinstance(item, ToolRowItem)]
        assert [(row.tool_name, row.state) for row in rows] == [
            ("docs/mcp_list_tools", "completed"),
            ("web_search", "completed"),
            ("docs/search", "completed"),
            ("docs/search", "failed"),
        ]
        assert all(row.provider_hosted for row in rows)
        assert rows[2].args == {"q": "one"} and rows[2].result_text == "found"
        assert rows[3].args == {"q": "two"} and rows[3].error_text == "missing"
        assert [row.verb for row in rows] == ["call", "search", "call", "call"]


@pytest.mark.asyncio
async def test_metadata_only_web_search_precedes_already_streamed_answer() -> None:
    from fast_agent.ui.live.widgets import AssistantProseWidget

    store, reducer, display = _make_store_reducer_display()
    reducer.begin_turn("news")
    calls = [{"type": "server_tool_use", "name": "web_search", "input": {"query": "news"}}]
    message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="Headlines")],
        channels={
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [TextContent(type="text", text=json.dumps(calls))]
        },
    )
    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test(size=(100, 30)) as pilot:
        with display.streaming_assistant_message() as handle:
            handle.update("Headlines")
            await pilot.pause()
            handle.finalize(message)
        reducer.end_turn(exit_code=0)
        await pilot.pause()
        answer = app.query_one(AssistantProseWidget)
        assert app.query_one("#rollup-lines").region.y < answer.region.y
        assert answer.item.plain_text == "Headlines"
        assert not answer._subdued


@pytest.mark.asyncio
async def test_web_sources_fold_independently_and_keep_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.ui.citation_display import render_sources_additional_text

    store, reducer, display = _make_store_reducer_display()
    reducer.begin_turn("news")
    reducer.finalize_prose("Today's headlines [1].")
    urls = [{"url": f"https://example.com/{i}"} for i in range(53)]
    message = PromptMessageExtended(
        role="assistant",
        content=[],
        channels={
            ANTHROPIC_CITATIONS_CHANNEL: [
                TextContent(type="text", text=json.dumps([*urls, urls[0]]))
            ]
        },
    )
    sources = render_sources_additional_text(message)
    assert sources is not None
    display.show_status_message(Text("Response truncated") + sources)
    reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store, reducer=reducer)
    opened: list[str] = []
    monkeypatch.setattr(app, "open_url", opened.append)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        header = app.query_one("#sources-header")
        body = app.query_one("#sources-body")
        assert header.render_line(0).text.strip() == "▸ Sources (53)"
        assert not any(style and style.reverse for _, style, _ in header.render_line(0))
        assert not body.display
        assert any(
            "Response truncated" in widget.render_line(0).text
            for widget in app.query("AssistantProseWidget PayloadStatic")
        )
        await pilot.click(header)
        await pilot.pause()
        assert body.display
        assert "collapse" in header.render_line(0).text
        assert "[1] Source 1" in body.render_line(0).text
        assert "https://example.com/52" in body.render_line(52).text
        # The terminal owns link activation. The link remains styled at the
        # click target, and clicking the selectable body does not fold the card.
        assert app.screen.get_style_at(body.region.x + 20, body.region.y).link == (
            "https://example.com/0"
        )
        assert await pilot.click(body, offset=(20, 0))
        assert opened == []
        assert body.display
        await pilot.click(header)
        assert not body.display
        await pilot.press("escape", "shift+up", "enter")
        assert body.display
        await pilot.press("left")
        assert not body.display


def test_hydrate_citations_web_badges_and_web_status_notice() -> None:
    store, reducer, display = _make_store_reducer_display()

    citation_payload = json.dumps(
        {
            "title": "MCP Elicitation Spec",
            "url": "https://modelcontextprotocol.io/specification/client/elicitation",
        }
    )
    server_tools_payload = json.dumps(
        [
            {"type": "server_tool_use", "name": "web_search"},
            {"type": "server_tool_use", "name": "web_search"},
            {"type": "server_tool_use", "name": "web_fetch"},
        ]
    )
    history = [
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="check spec")]),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="URL mode requires host display [1].")],
            channels={
                ANTHROPIC_CITATIONS_CHANNEL: [TextContent(type="text", text=citation_payload)],
                ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                    TextContent(type="text", text=server_tools_payload)
                ],
            },
        ),
    ]
    reducer.hydrate_from_history(history, agent_name="agent")

    prose_items = [it for it in store.all_items() if isinstance(it, AssistantProseItem)]
    assert len(prose_items) == 2
    answer_item = prose_items[0]
    sources_item = prose_items[1]
    steps = [it for it in store.all_items() if isinstance(it, ToolRowItem)]
    assert [it.tool_name for it in steps] == ["web_search", "web_search", "web_fetch"]
    assert store.all_items().index(steps[-1]) < store.all_items().index(answer_item)
    assert answer_item.footer_chips == ["web_search x2", "web_fetch x1"]
    assert sources_item.rich_text is not None
    assert sources_item.source_count == 1
    assert "MCP Elicitation Spec" in sources_item.plain_text

    # Web activity status message maps to kind="web"
    display.show_status_message(Text("Web activity: web_search x1"))
    web_notices = [
        it for it in store.all_items() if isinstance(it, LifecycleNoticeItem) and it.kind == "web"
    ]
    assert len(web_notices) == 1
    assert "Web activity:" in web_notices[0].message


# ---------------------------------------------------------------------------
# 4. Structured CompactionDelta & last_compaction_pct lifecycle
# ---------------------------------------------------------------------------


def test_compaction_delta_updates_world_and_clears_on_next_turn() -> None:
    store, reducer, display = _make_store_reducer_display()
    reducer.begin_turn("long conversation")
    reducer.set_phase("compacting")

    result = CompactionResult(
        agent_name="agent",
        summary_text="Condensed summary",
        messages_before=312,
        messages_after=41,
        tokens_before=84_000,
        tokens_after_estimate=22_000,
        context_window=100_000,
        archive_file=".fast-agent/sessions/s1/history-0001.json",
        strategy=CompactionStrategy.SUMMARY,
    )
    display.show_compaction_result(result, agent_name="agent")

    notices = [
        it
        for it in store.all_items()
        if isinstance(it, LifecycleNoticeItem) and it.kind == "compaction"
    ]
    assert len(notices) == 1
    delta = notices[0].compaction
    assert delta is not None
    assert delta.tokens_before == 84_000
    assert delta.tokens_after == 22_000
    assert delta.window == 100_000
    assert delta.messages_before == 312
    assert delta.messages_after == 41
    assert delta.archive_file == ".fast-agent/sessions/s1/history-0001.json"
    assert delta.native is False
    assert store.world.context_used_pct == pytest.approx(22.0)
    assert store.world.last_compaction_pct == (84, 22)

    reducer.end_turn()
    assert store.world.last_compaction_pct == (84, 22)

    # Next turn clears the idle compaction chip
    reducer.begin_turn("next question")
    assert store.world.last_compaction_pct is None


# ---------------------------------------------------------------------------
# 5. Status telemetry (model_source, tdv_supported, tdv_alerts) & attachments
# ---------------------------------------------------------------------------


@dataclass
class _FakeProvider:
    agent: Any

    def agent_names(self) -> list[str]:
        return ["agent"]

    def _agent(self, name: str) -> Any:
        assert name == "agent"
        return self.agent


def test_sync_world_model_source_tdv_supported_and_alerts() -> None:
    assert _resolve_alert_flags_from_history is resolve_alert_flags_from_history

    store, reducer, _display = _make_store_reducer_display()
    alert_msg = PromptMessageExtended(
        role="user",
        content=[TextContent(type="text", text="hello")],
        channels={
            FAST_AGENT_ALERT_CHANNEL: [
                TextContent(
                    type="text",
                    text=json.dumps({"type": "unsupported_content_removed", "flags": ["V"]}),
                )
            ]
        },
    )

    # Codex provider
    codex_llm = SimpleNamespace(
        model_name="gpt-5.1-codex",
        provider=Provider.CODEX_RESPONSES,
        model_info=ModelInfo(
            name="gpt-5.1-codex",
            provider=Provider.CODEX_RESPONSES,
            context_window=200_000,
            max_output_tokens=16_000,
            tokenizes=["text/plain", "image/png"],
            json_mode=None,
            reasoning=None,
        ),
    )
    agent = SimpleNamespace(llm=codex_llm, message_history=[alert_msg])
    reducer.sync_world_from_provider(_FakeProvider(agent), "agent")
    assert store.world.model_source == "codex"
    assert store.world.tdv_supported == (True, False, True)
    assert store.world.tdv_alerts == frozenset({"V"})

    # Copilot provider
    copilot_llm = SimpleNamespace(
        model_name="claude-sonnet-5.5",
        provider=Provider.COPILOT,
        model_info=ModelInfo(
            name="claude-sonnet-5.5",
            provider=Provider.COPILOT,
            context_window=200_000,
            max_output_tokens=16_000,
            tokenizes=["text/plain", "application/pdf", "image/png"],
            json_mode=None,
            reasoning=None,
        ),
    )
    agent.llm = copilot_llm
    agent.message_history = []
    reducer.sync_world_from_provider(_FakeProvider(agent), "agent")
    assert store.world.model_source == "copilot"
    assert store.world.tdv_supported == copilot_llm.model_info.tdv_flags
    assert store.world.tdv_alerts == frozenset()

    # Overlay model
    overlay_llm = SimpleNamespace(
        model_name="review-overlay",
        provider=Provider.OPENAI,
        resolved_model=SimpleNamespace(overlay=SimpleNamespace(name="review-overlay")),
        model_info=ModelInfo(
            name="review-overlay",
            provider=Provider.OPENAI,
            context_window=128_000,
            max_output_tokens=8_000,
            tokenizes=["text/plain"],
            json_mode=None,
            reasoning=None,
        ),
    )
    agent.llm = overlay_llm
    reducer.sync_world_from_provider(_FakeProvider(agent), "agent")
    assert store.world.model_source == "overlay"
    assert store.world.tdv_supported == (True, False, False)


@pytest.mark.asyncio
async def test_stream_session_draft_attachments_and_one_shot_toast(tmp_path: Path) -> None:
    img = tmp_path / "shot.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")

    store = SessionActivityStore()
    store.world.model = "unknown-text-only-model"
    reducer = ActivityReducer(store)
    session = StreamSession(
        store,
        reducer=reducer,
        completion_adapter=CompletionAdapter(cwd=tmp_path),
    )

    session._buffer = f"check ^file:{img}"
    session._schedule_draft_attachment_check(debounce_s=0.01)
    await asyncio.sleep(0.06)

    assert store.world.draft_attachment_count == 1
    assert store.world.draft_attachment_questionable is True
    assert store.world.draft_attachment_kinds == ("image/png",)
    toast = session._active_toast()
    assert toast is not None
    assert "image/png not supported by unknown-text-only-model" in toast
    assert "f10 clears attachments" in toast

    # Second edit with same questionable draft must NOT re-fire the one-shot toast
    session._flash_toast(None)
    session._buffer = f"check again ^file:{img}"
    session._schedule_draft_attachment_check(debounce_s=0.01)
    await asyncio.sleep(0.06)
    assert session._active_toast() is None

    # Clearing attachments resets draft attachment state
    session._handle_clear_attachments()
    assert store.world.draft_attachment_count == 0
    assert store.world.draft_attachment_questionable is False
    assert store.world.draft_attachment_kinds == ()


def test_workbench_draft_attachments_and_one_shot_toast(tmp_path: Path) -> None:
    img = tmp_path / "diagram.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")

    store = SessionActivityStore()
    store.world.model = "unknown-text-only-model"
    reducer = ActivityReducer(store)
    app = WorkbenchApp(
        store=store,
        reducer=reducer,
        completion_adapter=CompletionAdapter(cwd=tmp_path),
    )

    app._schedule_draft_attachment_check(f"inspect ^file:{img}", debounce_s=0.0)
    assert store.world.draft_attachment_count == 1
    assert store.world.draft_attachment_questionable is True
    assert store.world.draft_attachment_kinds == ("image/png",)
    assert "image/png not supported by unknown-text-only-model" in app._toast_text
    assert "f10 clears attachments" in app._toast_text

    # Second questionable check is one-shot
    app._toast_text = ""
    app._schedule_draft_attachment_check(f"inspect more ^file:{img}", debounce_s=0.0)
    assert app._toast_text == ""

    # Clearing resets state
    app._clear_draft_attachments_state()
    assert store.world.draft_attachment_count == 0
    assert store.world.draft_attachment_questionable is False
    assert store.world.draft_attachment_kinds == ()


@pytest.mark.asyncio
async def test_non_ptc_shell_and_read_text_file_live_consistency() -> None:
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.config import Settings, ShellSettings
    from fast_agent.context import Context
    from fast_agent.mcp.tool_result_metadata import tool_result_display_metadata
    from fast_agent.tools.execution_environment import ShellExecutionResult
    from fast_agent.tools.shell_display import ShellDisplayController
    from fast_agent.tools.shell_output import ShellOutputBuffer
    from fast_agent.types import LlmStopReason
    from fast_agent.ui.live.renderers import (
        render_item_parts,
        render_minimal_machinery_rollup,
    )

    store, reducer, display = _make_store_reducer_display()
    reducer.begin_turn("inspect repo with shell")

    # 1. ShellDisplayController must NOT suppress sequential shell results when manages_terminal_viewport=True
    shell_ctrl = ShellDisplayController(
        config=Settings(shell_execution=ShellSettings(show_bash=True)),
        display_provider=lambda: display,
    )
    d_state = shell_ctrl.build_state(defer_display_to_tool_result=False)
    assert d_state.use_live_shell_display is False
    out_buf = ShellOutputBuffer(output_byte_limit=8192)
    raw_res = CallToolResult(
        content=[
            TextContent(
                type="text",
                text="README.md\nsrc/\nprocess_id: proc_1\nprocess exit code was 0",
            )
        ]
    )
    finalized = shell_ctrl.finalize_result(
        raw_res,
        shell_result=ShellExecutionResult(stdout="README.md\nsrc/\n", stderr="", exit_code=0),
        output_state=out_buf,
        display_state=d_state,
        tool_use_id="sh-1",
        show_tool_call_id=False,
        defer_display_to_tool_result=False,
    )
    meta = tool_result_display_metadata(finalized)
    assert meta is not None
    assert meta["suppress_display"] is False

    # 2. McpAgent with LiveDisplay suppresses "The assistant requested shell access",
    #    keeps read_text_file tool calls visible, and filters MCP server names out of footer_chips
    agent = McpAgent(
        config=AgentConfig(name="agent", instruction="Test", servers=[], shell=True),
        context=Context(),
    )
    agent.display = display
    try:
        shell_turn_msg = PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={
                "sh-1": CallToolRequest(
                    params=CallToolRequestParams(name="exec", arguments={"command": "ls"})
                )
            },
            stop_reason=LlmStopReason.TOOL_USE,
        )
        await agent.show_assistant_message(shell_turn_msg)
        assert not any(
            isinstance(it, (AssistantProseItem, LifecycleNoticeItem))
            and "requested shell access" in getattr(it, "plain_text", getattr(it, "message", ""))
            for it in store.all_items()
        )

        # Final assistant message with McpAgent server list must NOT leak "shell" into footer_chips
        end_msg = PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="All done.")],
            stop_reason=LlmStopReason.END_TURN,
        )
        await agent.show_assistant_message(end_msg)
        prose_items = [it for it in store.all_items() if isinstance(it, AssistantProseItem)]
        assert len(prose_items) == 1
        assert prose_items[0].footer_chips == []
    finally:
        await agent._aggregator.close()

    # 3. Shell tool aliases ("exec", "execute"), silent exit-0, failed exit-1 with multi-line output,
    #    process lifecycle ("poll_process", "terminate_process"), and minimal rollup coalescing
    store2, reducer2, display2 = _make_store_reducer_display()
    reducer2.begin_turn("run commands")

    r_ls = reducer2.start_tool_call("exec", {"command": "ls"}, tool_use_id="c1")
    assert isinstance(r_ls, ToolRowItem) and r_ls.verb == "run" and r_ls.subject == "ls"
    display2.show_tool_result(finalized, tool_name="exec", tool_call_id="c1")
    assert r_ls.state == "completed"
    assert r_ls.result_text == "README.md\nsrc/"

    # Silent command -> empty cleaned result_text -> honest bodyless step (no chevron!)
    r_mkdir = reducer2.start_tool_call("execute", {"command": "mkdir -p dist"}, tool_use_id="c2")
    assert isinstance(r_mkdir, ToolRowItem)
    display2.show_tool_result(
        CallToolResult(
            content=[TextContent(type="text", text="process_id: proc_2\nprocess exit code was 0")]
        ),
        tool_name="execute",
        tool_call_id="c2",
    )
    assert r_mkdir.result_text == ""
    mkdir_calm = "\n".join(p.text.plain for p in render_item_parts(r_mkdir, cols=80, detail="calm"))
    assert "▸" not in mkdir_calm and "▾" not in mkdir_calm
    assert "✓ ran mkdir -p dist" in mkdir_calm

    # Consecutive shell calls coalesce in minimal rollup
    rollup_lines = [ln.plain for ln in render_minimal_machinery_rollup([r_ls, r_mkdir], cols=80)]
    assert len(rollup_lines) == 1
    assert "ran 2 commands (ls, mkdir -p dist)" in rollup_lines[0]

    # Background process + poll_process / terminate_process resolve _origin_command cleanly
    r_bg = reducer2.start_tool_call(
        "execute", {"command": "sleep 5", "background": True}, tool_use_id="c3"
    )
    assert isinstance(r_bg, ToolRowItem)
    display2.show_tool_result(
        CallToolResult(
            content=[TextContent(type="text", text="process_id: proc_9\nstatus: running")]
        ),
        tool_name="execute",
        tool_call_id="c3",
    )
    r_poll = reducer2.start_tool_call("poll_process", {"process_id": "proc_9"}, tool_use_id="c4")
    assert isinstance(r_poll, ToolRowItem) and r_poll.verb == "wait" and "sleep 5" in r_poll.subject
    display2.show_tool_result(
        CallToolResult(content=[TextContent(type="text", text="done")]),
        tool_name="poll_process",
        tool_call_id="c4",
    )
    poll_header = render_item_parts(r_poll, cols=80, detail="calm")[0].text.plain
    assert "✓ waited sleep 5" in poll_header

    # Failed shell command shows "ran <cmd> · exit 1" header AND full multi-line traceback body
    r_fail = reducer2.start_tool_call("execute", {"command": "pytest -q"}, tool_use_id="c5")
    assert isinstance(r_fail, ToolRowItem)
    display2.show_tool_result(
        CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text="=== test session starts ===\nFAILED test_x.py::test_boom - AssertionError: 1 != 2\nprocess_id: proc_10\nprocess exit code was 1",
                )
            ],
            is_error=True,
        ),
        tool_name="execute",
        tool_call_id="c5",
    )
    fail_calm = "\n".join(p.text.plain for p in render_item_parts(r_fail, cols=100, detail="calm"))
    assert "✗ ran pytest -q · exit 1" in fail_calm
    assert "AssertionError: 1 != 2" in fail_calm
    assert "process_id:" not in fail_calm

    # Shell startup notice normalizes Old-TUI pipe separators to " · "
    display2.show_status_message(Text("Agents have shell (direct, bash | env: local | cwd: /repo)"))
    info_notices = [
        it.message
        for it in store2.all_items()
        if isinstance(it, LifecycleNoticeItem) and it.kind == "info"
    ]
    assert info_notices[-1] == "Agents have shell (direct, bash · env: local · cwd: /repo)"


def test_subagent_monitor_lifecycle_vs_activity_and_end_turn_terminalization() -> None:
    from fast_agent.event_progress import ProgressAction, ProgressEvent, SubagentMonitorSnapshot

    store, reducer, _display = _make_store_reducer_display()
    reducer.begin_turn("delegate review")

    # Start -> Starting -> Thinking -> tool call -> READY
    row = reducer.upsert_subagent_progress(
        ProgressEvent(
            action=ProgressAction.STARTING,
            target="review",
            agent_name="parent[01_review]",
            instance_name="sub-1",
            correlation_id="call-sub-1",
            tool_event="subagent_monitor",
            subagent_monitor=SubagentMonitorSnapshot(
                state="Starting",
                model="claude-sonnet-4-5",
                turn=1,
                input_tokens=0,
                output_tokens=0,
            ),
        )
    )
    assert row.state == "running"
    assert row.activity == "Starting"
    assert row.ended_at is None

    reducer.upsert_subagent_progress(
        ProgressEvent(
            action=ProgressAction.STREAMING,
            target="review",
            agent_name="parent[01_review]",
            instance_name="sub-1",
            correlation_id="call-sub-1",
            tool_event="subagent_monitor",
            subagent_monitor=SubagentMonitorSnapshot(
                state="Thinking",
                model="claude-sonnet-4-5",
                turn=2,
                input_tokens=100,
                output_tokens=40,
            ),
        )
    )
    assert row.state == "running"
    assert row.activity == "Thinking"
    assert row.ended_at is None

    reducer.upsert_subagent_progress(
        ProgressEvent(
            action=ProgressAction.READY,
            target="review",
            agent_name="parent[01_review]",
            instance_name="sub-1",
            correlation_id="call-sub-1",
            tool_event="subagent_monitor",
            subagent_monitor=SubagentMonitorSnapshot(
                state="tool: read_text_file",
                model="claude-sonnet-4-5",
                turn=2,
                input_tokens=120,
                output_tokens=80,
            ),
        )
    )
    assert row.state == "done"
    assert row.ended_at is not None

    # Second subagent interrupted before READY must be terminalized by end_turn and counted in receipt
    row2 = reducer.upsert_subagent_progress(
        ProgressEvent(
            action=ProgressAction.STARTING,
            target="audit",
            agent_name="parent[02_audit]",
            instance_name="sub-2",
            correlation_id="call-sub-2",
            tool_event="subagent_monitor",
            subagent_monitor=SubagentMonitorSnapshot(
                state="Starting", turn=1, input_tokens=0, output_tokens=0
            ),
        )
    )
    assert row2.state == "running"
    receipt = reducer.end_turn(cancelled=True)
    assert row2.state == "cancelled"
    assert row2.ended_at is not None
    assert receipt is not None
    assert receipt.tool_calls == 2


def test_hide_output_live_background_and_replay_plus_bg_shell_launch() -> None:
    from mcp.types import CallToolRequest, CallToolRequestParams

    from fast_agent.config import Settings, ShellSettings
    from fast_agent.mcp.tool_result_metadata import update_tool_result_display_metadata
    from fast_agent.tools.shell_display import ShellDisplayController
    from fast_agent.types import PromptMessageExtended

    store, reducer, display = _make_store_reducer_display()
    reducer.begin_turn("run hidden and bg shell")

    # 1. ShellDisplayController.finalize_running_process sets hide_output=True when show_bash=False
    shell_ctrl = ShellDisplayController(
        config=Settings(shell_execution=ShellSettings(show_bash=False)),
        display_provider=lambda: display,
    )
    d_state = shell_ctrl.build_state(defer_display_to_tool_result=False)
    bg_hidden = CallToolResult(
        content=[
            TextContent(
                type="text",
                text="SECRET_PRE_YIELD_STDOUT\nprocess_id: proc_h1\nstatus: running",
            )
        ],
        meta={"fast-agent.process": {"process_id": "proc_h1", "status": "running"}},
    )
    shell_ctrl.finalize_running_process(
        bg_hidden,
        display_state=d_state,
        defer_display_to_tool_result=False,
        process_id="proc_h1",
        reason="background",
        elapsed_seconds=0.1,
        os_process_id=1234,
    )

    row_bg_hidden = reducer.start_tool_call(
        "execute", {"command": "secret_daemon"}, tool_use_id="call-bg-h"
    )
    assert isinstance(row_bg_hidden, ToolRowItem)
    display.show_tool_result(bg_hidden, tool_name="execute", tool_call_id="call-bg-h")
    assert row_bg_hidden.verb == "start"
    assert row_bg_hidden.args.get("_bg_process_id") == "proc_h1"
    assert row_bg_hidden.result_text == ""
    assert row_bg_hidden.result_summary == ""
    assert row_bg_hidden.result_preview is None
    assert "SECRET_PRE_YIELD_STDOUT" not in row_bg_hidden.result_text
    # Process command is still tracked for poll_process
    poll_row = reducer.start_tool_call(
        "poll_process", {"process_id": "proc_h1"}, tool_use_id="call-poll-h"
    )
    assert isinstance(poll_row, ToolRowItem)
    assert "secret_daemon" in poll_row.subject

    # 2. Visible background launch with boilerplate only -> result_text == ""
    row_bg_clean = reducer.start_tool_call(
        "execute", {"command": "sleep 10"}, tool_use_id="call-bg-clean"
    )
    assert isinstance(row_bg_clean, ToolRowItem)
    display.show_tool_result(
        CallToolResult(
            content=[TextContent(type="text", text="process_id: proc_b2\nstatus: running")],
            meta={"fast-agent.process": {"process_id": "proc_b2", "status": "running"}},
        ),
        tool_name="execute",
        tool_call_id="call-bg-clean",
    )
    assert row_bg_clean.verb == "start"
    assert row_bg_clean.args.get("_bg_process_id") == "proc_b2"
    assert row_bg_clean.result_text == ""

    # 3. Visible background launch WITH pre-yield stdout keeps real stdout only
    row_bg_out = reducer.start_tool_call(
        "execute", {"command": "server --port 8000"}, tool_use_id="call-bg-out"
    )
    assert isinstance(row_bg_out, ToolRowItem)
    display.show_tool_result(
        CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text="Listening on :8000\nprocess_id: proc_b3\nstatus: running",
                )
            ],
            meta={"fast-agent.process": {"process_id": "proc_b3", "status": "running"}},
        ),
        tool_name="execute",
        tool_call_id="call-bg-out",
    )
    assert row_bg_out.verb == "start"
    assert row_bg_out.result_text == "Listening on :8000"

    # 4. Replay hydration also respects hide_output=True and exit_code
    hidden_failed = CallToolResult(
        content=[TextContent(type="text", text="TOP_SECRET_ERR_LINE\nprocess exit code was 2")],
        is_error=True,
    )
    update_tool_result_display_metadata(
        hidden_failed,
        {"suppress_display": False, "hide_output": True, "exit_code": 2},
    )
    store_replay, reducer_replay, _ = _make_store_reducer_display()
    msgs = [
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="run secret")]),
        PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={
                "c-hid": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="execute", arguments={"command": "fail_secret"}
                    ),
                )
            },
        ),
        PromptMessageExtended(role="user", content=[], tool_results={"c-hid": hidden_failed}),
    ]
    reducer_replay.hydrate_from_history(msgs)
    rows = [it for it in store_replay.all_items() if isinstance(it, ToolRowItem)]
    assert len(rows) == 1
    assert rows[0].result_text == ""
    assert rows[0].result_preview is None
    assert rows[0].state == "failed"
    assert rows[0].error_text == "exit 2"
    assert "TOP_SECRET" not in (rows[0].error_text or "")


def test_history_safe_diff_previews_full_patch_and_overlapping_anchor(tmp_path: Path) -> None:
    from mcp.types import CallToolRequest, CallToolRequestParams

    from fast_agent.types import PromptMessageExtended
    from fast_agent.ui.live.display_adapter import _locate_edit_anchor_line
    from fast_agent.ui.tool_previews import build_tool_args_preview

    # 1. Disk file mutated AFTER historical write must NOT be read during hydrate_from_history
    mutated = tmp_path / "mutated.py"
    mutated.write_text("TODAY_UNRELATED_CONTENT\nLINE_2\n", encoding="utf-8")

    store, reducer, _ = _make_store_reducer_display()
    store.world.cwd = "formatted/display-label"
    store.world.exec_cwd = str(tmp_path)
    assert reducer._resolve_preview_cwd() == tmp_path

    msgs = [
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="write file")]),
        PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={
                "c-w1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="write_text_file",
                        arguments={"path": "mutated.py", "content": "historical_v1 = 1\n"},
                    ),
                )
            },
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={"c-w1": CallToolResult(content=[TextContent(type="text", text="ok")])},
        ),
    ]
    reducer.hydrate_from_history(msgs)
    rows = [it for it in store.all_items() if isinstance(it, ToolRowItem)]
    assert len(rows) == 1
    assert rows[0].file_edit is not None
    assert rows[0].file_edit.kind == "write"
    assert "TODAY_UNRELATED_CONTENT" not in rows[0].file_edit.full_patch
    assert "new" not in rows[0].file_edit.summary

    # 2. >200-line patch preserves complete uncapped full_patch while capping diff_lines
    many_lines = "\n".join(f"line_{i} = {i}" for i in range(260))
    big_preview = build_tool_args_preview(
        "write_text_file",
        {"path": "big.py", "content": many_lines},
        cwd=tmp_path,
        read_existing_files=False,
    )
    assert big_preview.file_edit is not None
    assert len(big_preview.file_edit.diff_lines) == 200
    assert big_preview.file_edit.truncated_lines > 0
    assert "+line_259 = 259" in big_preview.file_edit.full_patch

    # 3. Overlapping anchor returns None, NUL path returns None
    overlap_file = tmp_path / "overlap.txt"
    overlap_file.write_text("x\nx\nx\n", encoding="utf-8")
    assert _locate_edit_anchor_line("overlap.txt", "x\nx", cwd=tmp_path) is None
    assert _locate_edit_anchor_line("bad\x00path.txt", "x", cwd=tmp_path) is None


@pytest.mark.asyncio
async def test_persisted_subagent_receipts_live_and_replay() -> None:
    from mcp.types import CallToolRequest, CallToolRequestParams

    from fast_agent.constants import FAST_AGENT_SUBAGENT_RESULT_METADATA
    from fast_agent.event_progress import ProgressAction, ProgressEvent, SubagentMonitorSnapshot
    from fast_agent.types import PromptMessageExtended
    from fast_agent.ui.subagent_result_presentation import build_subagent_result_presentation

    store, reducer, display = _make_store_reducer_display()
    reducer.begin_turn("parallel review")

    # Two parallel subagent calls with persisted aliases [01_review] and [02_audit]
    reducer.start_tool_call("subagent", {"label": "review"}, tool_use_id="call-p1")
    reducer.start_tool_call("subagent", {"label": "audit"}, tool_use_id="call-p2")

    reducer.upsert_subagent_progress(
        ProgressEvent(
            action=ProgressAction.STARTING,
            target="review",
            agent_name="parent[01_review]",
            instance_name="inst-1",
            correlation_id="call-p1",
            tool_event="subagent_monitor",
            subagent_monitor=SubagentMonitorSnapshot(
                state="Thinking", turn=1, input_tokens=0, output_tokens=0
            ),
        )
    )
    reducer.upsert_subagent_progress(
        ProgressEvent(
            action=ProgressAction.STARTING,
            target="audit",
            agent_name="parent[02_audit]",
            instance_name="inst-2",
            correlation_id="call-p2",
            tool_event="subagent_monitor",
            subagent_monitor=SubagentMonitorSnapshot(
                state="Thinking", turn=1, input_tokens=0, output_tokens=0
            ),
        )
    )

    # Out-of-order result #2 via show_tool_result with FAST_AGENT_SUBAGENT_RESULT_METADATA
    res2 = CallToolResult(
        content=[TextContent(type="text", text="Audit clean: 0 issues")],
        meta={
            FAST_AGENT_SUBAGENT_RESULT_METADATA: {
                "alias": "02_audit",
                "label": "audit",
                "parent_tool_call_id": "call-p2",
                "child_session_id": "sess-audit-2",
                "model_spec": "claude-haiku-4-5",
                "turn_count": 3,
            }
        },
    )
    pres2 = build_subagent_result_presentation(res2)
    assert pres2.parent_tool_call_id == "call-p2"
    assert pres2.child_session_id == "sess-audit-2"

    display.show_tool_result(res2, tool_name="subagent", tool_call_id="call-p2")

    # Result #1 via attach_subagent_receipt with persisted alias "01_review" (matches [01_review] suffix)
    assert reducer.attach_subagent_receipt(
        label="01_review",
        child_session_id="sess-review-1",
        result_line="Review approved",
    )

    groups = [it for it in store.all_items() if isinstance(it, SubagentGroupItem)]
    assert len(groups) == 1
    by_parent = {r.parent_tool_use_id: r for r in groups[0].rows.values()}
    assert by_parent["call-p1"].child_session_id == "sess-review-1"
    assert by_parent["call-p1"].result_line == "Review approved"
    assert by_parent["call-p2"].child_session_id == "sess-audit-2"
    assert by_parent["call-p2"].model == "claude-haiku-4-5"
    assert by_parent["call-p2"].result_line == "Audit clean: 0 issues"

    # Replay hydration also restores child_session_id and model_spec from metadata
    store_r, reducer_r, _ = _make_store_reducer_display()
    reducer_r.hydrate_from_history(
        [
            PromptMessageExtended(role="user", content=[TextContent(type="text", text="run sub")]),
            PromptMessageExtended(
                role="assistant",
                content=[],
                tool_calls={
                    "call-p2": CallToolRequest(
                        method="tools/call",
                        params=CallToolRequestParams(name="subagent", arguments={"label": "audit"}),
                    )
                },
            ),
            PromptMessageExtended(role="user", content=[], tool_results={"call-p2": res2}),
        ]
    )
    r_groups = [it for it in store_r.all_items() if isinstance(it, SubagentGroupItem)]
    assert len(r_groups) == 1
    r_row = next(iter(r_groups[0].rows.values()))
    assert r_row.child_session_id == "sess-audit-2"
    assert r_row.model == "claude-haiku-4-5"
    assert r_row.turn == 3


@pytest.mark.asyncio
async def test_workbench_async_nonblocking_attachment_and_undo_redo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from fast_agent.ui.prompt.status_bar import attachment as att_mod

    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    img1.write_bytes(b"\x89PNG\r\n\x1a\n")
    img2.write_bytes(b"\x89PNG\r\n\x1a\n")

    # 1. WorkbenchApp offloads attachment check to worker thread without blocking event loop
    started = threading.Event()
    release = threading.Event()
    real_summarize = att_mod.summarize_draft_attachments

    def gated_summarize(text: str, *, model_name: str | None = None, cwd: Path | None = None):
        started.set()
        release.wait(timeout=2.0)
        return real_summarize(text, model_name=model_name, cwd=cwd)

    monkeypatch.setattr(att_mod, "summarize_draft_attachments", gated_summarize)

    store = SessionActivityStore()
    store.world.model = "unknown-text-only-model"
    reducer = ActivityReducer(store)
    app = WorkbenchApp(
        store=store,
        reducer=reducer,
        completion_adapter=CompletionAdapter(cwd=tmp_path),
    )

    app._schedule_draft_attachment_check(f"look ^file:{img1}", debounce_s=0.0)
    # Event loop stays responsive while worker thread is blocked on release
    for _ in range(50):
        if started.is_set():
            break
        await asyncio.sleep(0.01)
    assert started.is_set()
    assert store.world.draft_attachment_count == 0
    release.set()
    if app._attachment_check_task is not None:
        await app._attachment_check_task
    assert store.world.draft_attachment_count == 1

    # 2. StreamSession A -> B -> undo A -> redo B must never get stuck on _attachment_pending_key
    monkeypatch.setattr(att_mod, "summarize_draft_attachments", real_summarize)
    s_store = SessionActivityStore()
    s_store.world.model = "unknown-text-only-model"
    s_reducer = ActivityReducer(s_store)
    session = StreamSession(
        s_store,
        reducer=s_reducer,
        completion_adapter=CompletionAdapter(cwd=tmp_path),
    )
    draft_a = f"a ^file:{img1}"
    draft_b = f"a ^file:{img1} ^file:{img2}"
    session._buffer = draft_a
    session._schedule_draft_attachment_check(debounce_s=0.0)
    if session._attachment_check_task is not None:
        await session._attachment_check_task
    assert s_store.world.draft_attachment_count == 1

    # Schedule B with debounce, then undo to A before debounce fires
    session._buffer = draft_b
    session._schedule_draft_attachment_check(debounce_s=0.05)
    session._buffer = draft_a
    session._schedule_draft_attachment_check(debounce_s=0.0)
    await asyncio.sleep(0.08)

    # Redo B must NOT be ignored!
    session._buffer = draft_b
    session._schedule_draft_attachment_check(debounce_s=0.0)
    if session._attachment_check_task is not None:
        await session._attachment_check_task
    assert s_store.world.draft_attachment_count == 2


@pytest.mark.asyncio
async def test_streaming_web_footer_chips_and_legacy_compaction_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.context import Context
    from fast_agent.hooks import compaction as compaction_hook
    from fast_agent.types import PromptMessageExtended
    from fast_agent.ui.console_display import ConsoleDisplay

    # 1. Streaming web footer chips attach onto AssistantProseItem without duplicate Web activity block
    store, reducer, display = _make_store_reducer_display()
    reducer.begin_turn("search web")
    prose = reducer.finalize_prose("Here is the answer.")
    assert prose is not None

    agent = LlmAgent(AgentConfig(name="web-agent"), context=Context())
    agent.display = display
    msg = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="Here is the answer.")],
        channels={
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                TextContent(
                    type="text",
                    text=json.dumps([{"type": "server_tool_use", "name": "web_search"}]),
                )
            ]
        },
    )
    _pre, additional, _bottom, _hi = agent._collect_post_turn_metadata(
        msg, bottom_items=None, highlight_items=None
    )
    assert prose.footer_chips == ["web_search x1"]
    assert not any("Web activity:" in seg.plain for seg in additional)

    # 2. Legacy non-live ConsoleDisplay preserves show_hook_message in hooks/compaction.py
    from fast_agent.config import CompactionSettings, Settings

    hook_messages_called: list[str] = []
    monkeypatch.setattr(
        compaction_hook,
        "show_hook_message",
        lambda ctx, content, **kwargs: hook_messages_called.append(str(content)),
    )

    class _FakeCompactionResult:
        def __init__(self) -> None:
            self.summary = "compacted"

    async def _fake_compact(*args, **kwargs):
        return _FakeCompactionResult()

    monkeypatch.setattr(compaction_hook, "compact_conversation", _fake_compact)
    monkeypatch.setattr(compaction_hook, "should_auto_compact", lambda *a, **kw: True)
    monkeypatch.setattr(
        "fast_agent.ui.compaction_display.compaction_summary_lines",
        lambda res: [Text("Compacted 10 -> 2 messages")],
    )

    legacy_display = ConsoleDisplay()
    assert getattr(legacy_display, "manages_terminal_viewport", False) is False
    from typing import cast

    fake_agent = SimpleNamespace(
        name="legacy-agent",
        display=legacy_display,
        config=AgentConfig(name="legacy-agent"),
        llm=SimpleNamespace(resolved_model=None, compaction_support=None),
        message_history=[
            PromptMessageExtended(role="user", content=[TextContent(type="text", text="hi")])
        ],
    )
    fake_ctx = SimpleNamespace(
        hook_type="after_turn_complete",
        is_turn_complete=True,
        agent=fake_agent,
        runner=SimpleNamespace(last_llm_tools=None),
        context=SimpleNamespace(config=Settings(compaction=CompactionSettings(auto=True))),
        request_params=None,
        usage=SimpleNamespace(current_context_tokens=90000, context_window_size=100000),
        delta_messages=[],
        message=PromptMessageExtended(
            role="assistant", content=[TextContent(type="text", text="ok")]
        ),
    )
    await compaction_hook.auto_compact_history(cast("Any", fake_ctx))
    assert len(hook_messages_called) == 1
    assert "Compacted 10 -> 2 messages" in hook_messages_called[0]
