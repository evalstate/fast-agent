from __future__ import annotations

import asyncio
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock

import pytest
from acp.exceptions import RequestError
from acp.schema import AgentThoughtChunk, TextContentBlock
from mcp_types import TextContent, Tool

from fast_agent.acp.server import prompt_flow as prompt_flow_module
from fast_agent.acp.server.live_session_registry import ACPLiveSessionRegistry
from fast_agent.acp.server.models import ACPSessionState
from fast_agent.acp.server.prompt_flow import ACPPromptFlow
from fast_agent.acp.server.prompt_flow import PromptFlowHost as ACPPromptFlowHost
from fast_agent.acp.tool_progress import ACPToolProgressManager
from fast_agent.core.agent_app import AgentApp
from fast_agent.interfaces import StreamingAgentProtocol
from fast_agent.llm.repetition import repetition_replay_allowed
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.tools.tool_surface import (
    ProgrammaticSurface,
    SurfaceTool,
    ToolExposure,
    ToolSurface,
)
from fast_agent.types import LlmStopReason, PromptMessageExtended
from fast_agent.ui.prompt.resource_mentions import (
    build_prompt_with_resources,
    parse_mentions,
    resolve_mentions,
)

if TYPE_CHECKING:
    from fast_agent.agents.tool_runner import ToolRunnerHooks
    from fast_agent.core.fastagent import AgentInstance
    from fast_agent.interfaces import AgentProtocol

STRUCTURED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


class EmptyStructuredAgent:
    name = "main"
    usage_accumulator = None

    async def generate(
        self,
        _message: PromptMessageExtended,
        *,
        request_params: Any = None,
    ) -> PromptMessageExtended:
        return PromptMessageExtended(role="assistant", content=[])

    async def structured_schema(
        self,
        _message: PromptMessageExtended,
        _schema: dict[str, Any],
        *,
        request_params: Any = None,
    ) -> tuple[Any | None, PromptMessageExtended]:
        return (
            None,
            PromptMessageExtended(
                role="assistant",
                content=[],
                stop_reason=LlmStopReason.END_TURN,
            ),
        )


class BlockingAgent(EmptyStructuredAgent):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def generate(
        self,
        _message: PromptMessageExtended,
        *,
        request_params: Any = None,
    ) -> PromptMessageExtended:
        self.started.set()
        await self.release.wait()
        return PromptMessageExtended(role="assistant", content=[])


class FakePromptFlowHost(ACPPromptFlowHost):
    def __init__(self, agent: EmptyStructuredAgent) -> None:
        agents = {"main": agent}
        app = AgentApp(cast("dict[str, AgentProtocol]", agents))
        instance = cast("AgentInstance", SimpleNamespace(agents=agents, app=app))
        self._live_sessions = ACPLiveSessionRegistry(sessions={"session-1": instance})
        self._session_lock = asyncio.Lock()
        self._connection = None
        self.primary_agent_name = "main"

    def _resolve_primary_agent_name(self, instance: AgentInstance) -> str | None:
        _ = instance
        return "main"

    async def _build_session_request_params(
        self, agent: Any, session_state: ACPSessionState | None
    ) -> Any:
        _ = agent, session_state
        return None

    def _merge_tool_runner_hooks(
        self, base: ToolRunnerHooks | None, extra: ToolRunnerHooks | None
    ) -> ToolRunnerHooks | None:
        return extra or base

    def _build_status_line_meta(
        self, agent: Any, turn_start_index: int | None
    ) -> dict[str, Any] | None:
        _ = agent, turn_start_index
        return None

    async def _send_status_line_update(
        self, session_id: str, agent: Any, turn_start_index: int | None
    ) -> None:
        _ = session_id, agent, turn_start_index
        return None

    async def _provider_auth_required(
        self, agent_name: str | None, agent: object, *, rejected: bool
    ) -> RequestError:
        raise AssertionError("Unexpected provider authentication error")

    async def _provider_prompt_succeeded(self, agent_name: str | None, agent: object) -> None:
        pass


class CapturingConnection:
    def __init__(self) -> None:
        self.notifications: list[dict[str, Any]] = []

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self.notifications.append(
            {
                "session_id": session_id,
                "update": update,
                "kwargs": kwargs,
            }
        )


class DummyStructuredStreamResult:
    stop_reason = LlmStopReason.END_TURN

    def last_text(self) -> str:
        return '{"answer":"ok"}'


@pytest.mark.asyncio
async def test_unknown_agent_exception_does_not_cross_acp_boundary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class BrokenAgent(EmptyStructuredAgent):
        async def generate(self, *args: Any, **kwargs: Any) -> PromptMessageExtended:
            raise RuntimeError("private-provider-response")

    flow = ACPPromptFlow(FakePromptFlowHost(BrokenAgent()))
    with pytest.raises(RequestError) as exc:
        await flow.prompt_locked(prompt=[TextContentBlock(text="hello")], session_id="session-1")
    assert exc.value.code == -32603
    assert "private-provider-response" not in str(exc.value)
    assert "private-provider-response" not in capsys.readouterr().err


@pytest.mark.asyncio
async def test_acp_prompt_holds_herdr_working_scope_until_agent_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = BlockingAgent()
    flow = ACPPromptFlow(FakePromptFlowHost(agent))
    active_depth = 0

    @contextmanager
    def tracked_working_scope():
        nonlocal active_depth
        active_depth += 1
        try:
            yield
        finally:
            active_depth -= 1

    monkeypatch.setattr(prompt_flow_module, "herdr_working", tracked_working_scope)

    prompt_task = asyncio.create_task(
        flow.prompt_locked(
            prompt=[TextContentBlock(text="delegate this")],
            session_id="session-1",
        )
    )
    await agent.started.wait()
    assert active_depth == 1

    agent.release.set()
    await prompt_task
    assert active_depth == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("during_generation", [True, False], ids=["generating", "flushing"])
@pytest.mark.parametrize("shutdown", [False, True], ids=["cancel", "shutdown"])
@pytest.mark.parametrize("stream", ["text", "tool_call", "tool_call_update"])
async def test_pending_stream_updates_on_prompt_cancellation(
    during_generation: bool, shutdown: bool, stream: str
) -> None:
    send_started = asyncio.Event()
    release_send = asyncio.Event()
    send_stopped = asyncio.Event()
    events: list[str] = []

    class SlowConnection:
        async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
            if stream == "tool_call_update" and update.sessionUpdate == "tool_call":
                return  # Let the start through; block the argument update instead.
            send_started.set()
            try:
                await release_send.wait()
                events.append(
                    update.content.text
                    if stream == "text"
                    else f"{update.sessionUpdate}:{update.status}"
                )
            finally:
                send_stopped.set()

    agent = Mock(spec=StreamingAgentProtocol)
    agent.name = "main"
    agent.usage_accumulator = None

    async def generate(message: Any, **kwargs: Any) -> PromptMessageExtended:
        if stream == "text":
            listener = agent.add_stream_listener.call_args.args[0]
            listener(StreamChunk(text="thinking", is_reasoning=True))
            listener(StreamChunk(text="answer"))
        else:
            info = {"tool_name": "search", "tool_use_id": "call-1"}
            manager.handle_tool_stream_event("start", info)
            if stream == "tool_call_update":
                for _ in range(25):  # Reach the minimum visible argument chunk count.
                    manager.handle_tool_stream_event("delta", {**info, "chunk": "x"})
            elif during_generation:
                # A permission lookup may already be awaiting the session's writer.
                await manager.get_tool_call_id_for_tool_use("call-1")
        if during_generation:
            await asyncio.Event().wait()
        return PromptMessageExtended(role="assistant", content=[])

    agent.generate.side_effect = generate
    host = FakePromptFlowHost(agent)
    host._connection = SlowConnection()
    manager = ACPToolProgressManager(host._connection, "session-1")
    host._live_sessions.session_state["session-1"] = ACPSessionState(
        "session-1", host._live_sessions.sessions["session-1"], progress_manager=manager
    )
    flow = ACPPromptFlow(host)

    async def run_prompt() -> None:
        response = await flow.prompt(prompt=[TextContentBlock(text="go")], session_id="session-1")
        events.append(response.stop_reason)

    task = asyncio.create_task(run_prompt())
    try:
        await asyncio.wait_for(send_started.wait(), timeout=1.0)
        if shutdown:
            await asyncio.wait_for(asyncio.shield(flow.shutdown_prompts()), timeout=1.0)
            assert send_stopped.is_set()
            assert events == ["cancelled"]
        else:
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)  # Deliver cancellation with the first write still blocked.
                assert not task.done()
                assert not send_stopped.is_set()
    finally:
        release_send.set()
        await asyncio.wait_for(task, timeout=1.0)

    if not shutdown:
        expected = {
            "text": ["thinking", "answer"],
            "tool_call": ["tool_call:pending", "tool_call_update:failed"],
            "tool_call_update": ["tool_call_update:None", "tool_call_update:failed"],
        }[stream]
        assert events == [*expected, "cancelled"]


@pytest.mark.asyncio
async def test_acp_prompt_disables_repetition_replay_and_restores_context() -> None:
    observed = []

    class RecordingAgent(EmptyStructuredAgent):
        async def generate(self, *args: Any, **kwargs: Any) -> PromptMessageExtended:
            observed.append(repetition_replay_allowed())
            return await super().generate(*args, **kwargs)

    flow = ACPPromptFlow(FakePromptFlowHost(RecordingAgent()))
    await flow.prompt(prompt=[TextContentBlock(text="hello")], session_id="session-1")

    assert observed == [False]
    assert repetition_replay_allowed()


@pytest.mark.asyncio
async def test_stream_retry_delivers_failed_and_recovered_attempts_live() -> None:
    host = FakePromptFlowHost(EmptyStructuredAgent())
    host._connection = CapturingConnection()
    flow = ACPPromptFlow(host)
    agent = Mock(spec=StreamingAgentProtocol)
    listeners: list[Any] = []
    agent.add_stream_listener.side_effect = lambda listener: (
        listeners.append(listener),
        lambda: None,
    )[1]

    context = await flow._prepare_streaming_context(
        agent=agent,
        session_id="session-1",
    )
    listener = listeners[0]
    listener(StreamChunk(text="failed partial"))
    await asyncio.sleep(0)

    assert [
        notification["update"].content.text for notification in host._connection.notifications
    ] == ["failed partial"]

    listener(StreamChunk(event="rollback"))
    assert context["stream_state"].assistant_text_seen is True

    listener(StreamChunk(text="recovered"))
    listener(StreamChunk(event="commit"))
    await asyncio.gather(*context["streaming_tasks"])

    assert context["stream_state"].assistant_text_seen is True
    assert [
        notification["update"].content.text for notification in host._connection.notifications
    ] == ["failed partial", "recovered"]


@pytest.mark.asyncio
async def test_stream_retry_control_events_do_not_interrupt_live_delivery() -> None:
    host = FakePromptFlowHost(EmptyStructuredAgent())
    host._connection = CapturingConnection()
    flow = ACPPromptFlow(host)
    agent = Mock(spec=StreamingAgentProtocol)
    listeners: list[Any] = []
    agent.add_stream_listener.side_effect = lambda listener: (
        listeners.append(listener),
        lambda: None,
    )[1]

    context = await flow._prepare_streaming_context(
        agent=agent,
        session_id="session-1",
    )
    listener = listeners[0]
    listener(StreamChunk(text="before tool"))
    listener(StreamChunk(event="commit"))
    await asyncio.gather(*context["streaming_tasks"])

    assert [
        notification["update"].content.text for notification in host._connection.notifications
    ] == ["before tool"]

    listener(StreamChunk(text="failed follow-up"))
    listener(StreamChunk(event="rollback"))
    assert context["stream_state"].assistant_text_seen is True

    listener(StreamChunk(text="recovered follow-up"))
    listener(StreamChunk(event="commit"))

    await asyncio.gather(*context["streaming_tasks"])

    assert [
        notification["update"].content.text for notification in host._connection.notifications
    ] == ["before tool", "failed follow-up", "recovered follow-up"]


@pytest.mark.asyncio
async def test_stream_completion_delivers_delta_only_agent_output_live() -> None:
    host = FakePromptFlowHost(EmptyStructuredAgent())
    host._connection = CapturingConnection()
    flow = ACPPromptFlow(host)
    agent = Mock(spec=StreamingAgentProtocol)
    listeners: list[Any] = []
    agent.add_stream_listener.side_effect = lambda listener: (
        listeners.append(listener),
        lambda: None,
    )[1]

    context = await flow._prepare_streaming_context(
        agent=agent,
        session_id="session-1",
    )
    listeners[0](StreamChunk(text="remote response"))
    await asyncio.gather(*context["streaming_tasks"])

    assert [
        notification["update"].content.text for notification in host._connection.notifications
    ] == ["remote response"]


@pytest.mark.asyncio
async def test_structured_output_without_assistant_text_returns_refusal() -> None:
    flow = ACPPromptFlow(FakePromptFlowHost(EmptyStructuredAgent()))
    structured_meta: dict[str, Any] = {
        "co.huggingface": {
            "structuredOutput": {
                "schema": STRUCTURED_SCHEMA,
                "mode": "bestEffort",
            }
        }
    }

    response = await flow.prompt_locked(
        prompt=[TextContentBlock(text="return json")],
        session_id="session-1",
        **structured_meta,
    )

    assert response.stop_reason == "refusal"


@pytest.mark.asyncio
async def test_structured_output_streaming_emits_final_status_line_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = FakePromptFlowHost(EmptyStructuredAgent())
    host._connection = CapturingConnection()
    flow = ACPPromptFlow(host)
    status_line_meta = {
        "field_meta": {"openhands.dev/metrics": {"status_line": "tokens: 12 in / 7 out"}}
    }
    structured_meta: dict[str, Any] = {
        "co.huggingface": {
            "structuredOutput": {
                "schema": STRUCTURED_SCHEMA,
                "mode": "bestEffort",
            }
        }
    }

    async def fake_prepare_streaming_context(*, agent: Any, session_id: str) -> dict[str, Any]:
        _ = agent, session_id
        return {
            "stream_listener": None,
            "remove_listener": None,
            "streaming_tasks": [],
            "stream_state": SimpleNamespace(assistant_text_seen=True),
        }

    async def fake_run_with_status_hooks(**_: Any) -> dict[str, Any]:
        return {
            "result": DummyStructuredStreamResult(),
            "structured_parsed": {"answer": "ok"},
        }

    monkeypatch.setattr(host, "_build_status_line_meta", lambda _agent, _index: status_line_meta)
    monkeypatch.setattr(flow, "_prepare_streaming_context", fake_prepare_streaming_context)
    monkeypatch.setattr(flow, "_run_with_status_hooks", fake_run_with_status_hooks)

    response = await flow.prompt_locked(
        prompt=[TextContentBlock(text="return json")],
        session_id="session-1",
        **structured_meta,
    )

    assert response.stop_reason == "end_turn"
    assert response.field_meta == status_line_meta
    assert len(host._connection.notifications) == 1
    assert host._connection.notifications[0]["session_id"] == "session-1"
    assert host._connection.notifications[0]["kwargs"] == status_line_meta


@pytest.mark.asyncio
async def test_reasoning_only_streaming_preserves_final_status_line_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = FakePromptFlowHost(EmptyStructuredAgent())
    host._connection = CapturingConnection()
    flow = ACPPromptFlow(host)
    status_line_meta = {
        "field_meta": {"openhands.dev/metrics": {"status_line": "tokens: 12 in / 7 out"}}
    }
    structured_meta: dict[str, Any] = {
        "co.huggingface": {
            "structuredOutput": {
                "schema": STRUCTURED_SCHEMA,
                "mode": "bestEffort",
            }
        }
    }

    async def fake_prepare_streaming_context(*, agent: Any, session_id: str) -> dict[str, Any]:
        _ = agent

        async def send_reasoning_update() -> None:
            await host._connection.session_update(
                session_id=session_id,
                update=AgentThoughtChunk(content=TextContentBlock(text="thinking")),
            )

        return {
            "stream_listener": None,
            "remove_listener": None,
            "streaming_tasks": [asyncio.create_task(send_reasoning_update())],
            "stream_state": SimpleNamespace(assistant_text_seen=False),
        }

    monkeypatch.setattr(host, "_build_status_line_meta", lambda _agent, _index: status_line_meta)
    monkeypatch.setattr(flow, "_prepare_streaming_context", fake_prepare_streaming_context)

    response = await flow.prompt_locked(
        prompt=[TextContentBlock(text="return json")],
        session_id="session-1",
        **structured_meta,
    )

    assert response.stop_reason == "refusal"
    assert response.field_meta == status_line_meta
    assert len(host._connection.notifications) == 2
    assert host._connection.notifications[-1]["session_id"] == "session-1"
    assert host._connection.notifications[-1]["kwargs"] == status_line_meta
    assert host._connection.notifications[-1]["update"].content.text == ""


class _ToolMentionAgent(EmptyStructuredAgent):
    def __init__(self, *, programmatic: bool) -> None:
        self.programmatic = programmatic
        self.received: PromptMessageExtended | None = None

    async def tool_surface(self) -> ToolSurface:
        if not self.programmatic:
            return ToolSurface(tools=())
        return ToolSurface(
            programmatic=ProgrammaticSurface(
                tool_name="exec_sandbox",
                vocabulary=1,
                tool_format="json",
                instructions="",
                type_check=False,
                max_duration_seconds=30,
                max_memory_mb=64,
            ),
            tools=(
                SurfaceTool(
                    tool=Tool(name="jobs-list", input_schema={}),
                    exposure=ToolExposure.PROGRAMMATIC,
                    context_tokens=20,
                    python_name="jobs_list",
                    stub="def jobs_list(): ...",
                ),
            ),
        )

    async def generate(
        self,
        _message: PromptMessageExtended,
        *,
        request_params: Any = None,
    ) -> PromptMessageExtended:
        self.received = _message
        return await super().generate(_message, request_params=request_params)


@pytest.mark.parametrize("programmatic", [True, False])
@pytest.mark.asyncio
async def test_acp_prompt_appends_tool_definitions_only_for_ptc(programmatic: bool) -> None:
    agent = _ToolMentionAgent(programmatic=programmatic)
    flow = ACPPromptFlow(FakePromptFlowHost(agent))
    texts = ["Use ^tool:jobs-list, then summarize.", "About these ^tool:jobs_list"]
    await flow.prompt(
        session_id="session-1",
        prompt=[TextContentBlock(type="text", text=text) for text in texts],
    )

    assert agent.received is not None
    sent_texts = [
        block.text for block in agent.received.content[:2] if isinstance(block, TextContent)
    ]
    if programmatic:
        assert sent_texts == ["Use `jobs_list`, then summarize.", "About these"]
        [definitions] = agent.received.content[2:]
        assert isinstance(definitions, TextContent)
        assert "<fastagent:tool-definitions>" in definitions.text
        assert "def jobs_list(): ..." in definitions.text
        assert (definitions.meta or {}).get("fast_agent_tool_definitions") == ["jobs_list"]
    else:
        assert sent_texts == texts
        assert len(agent.received.content) == 2


@pytest.mark.asyncio
async def test_acp_and_tui_send_the_same_model_visible_mention_blocks() -> None:
    typed = "Use ^tool:jobs-list for\n    indented  code ^tool:jobs_list"
    agent = _ToolMentionAgent(programmatic=True)
    await ACPPromptFlow(FakePromptFlowHost(agent)).prompt(
        session_id="session-1",
        prompt=[TextContentBlock(type="text", text=typed)],
    )
    tui = build_prompt_with_resources(typed, await resolve_mentions(agent, parse_mentions(typed)))

    assert agent.received is not None
    assert [block.model_dump() for block in agent.received.content] == [
        block.model_dump() for block in tui.content
    ]
    assert tui.first_text() == "Use `jobs_list` for\n    indented  code"


@pytest.mark.asyncio
async def test_acp_prompt_reports_an_unknown_tool_mention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _ToolMentionAgent(programmatic=True)
    flow = ACPPromptFlow(FakePromptFlowHost(agent))
    logger = Mock()
    monkeypatch.setattr(prompt_flow_module, "logger", logger)

    with pytest.raises(RequestError) as exc:
        await flow.prompt(
            session_id="session-1",
            prompt=[TextContentBlock(type="text", text="Show me ^tool:missing")],
        )

    assert exc.value.code == -32602
    data = exc.value.data
    assert isinstance(data, dict)
    assert "^tool:missing" in data["reason"]
    assert agent.received is None
    assert any(
        call.kwargs.get("name") == "acp_prompt_error" for call in logger.error.call_args_list
    )
