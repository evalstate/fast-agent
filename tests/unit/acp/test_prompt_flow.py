from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest

from fast_agent.acp.server.prompt_flow import ACPInvokeSession, ACPPromptFlow, PromptFlowHost
from fast_agent.agents.tool_runner import ToolRunnerHooks
from fast_agent.mcp.prompt import Prompt
from fast_agent.types import AgentRequest
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from fast_agent.types import PromptMessageExtended


class _FakeHost:
    def __init__(self) -> None:
        self._connection = object()
        self.status_updates: list[tuple[str, Any, int | None]] = []

    @staticmethod
    def _merge_tool_runner_hooks(
        base: ToolRunnerHooks | None, extra: ToolRunnerHooks | None
    ) -> ToolRunnerHooks | None:
        if base is None:
            return extra
        if extra is None:
            return base

        def merge(one: Any, two: Any) -> Any:
            if one is None:
                return two
            if two is None:
                return one

            async def merged(*args: Any, **kwargs: Any) -> None:
                await one(*args, **kwargs)
                await two(*args, **kwargs)

            return merged

        return ToolRunnerHooks(
            before_llm_call=merge(base.before_llm_call, extra.before_llm_call),
            after_llm_call=merge(base.after_llm_call, extra.after_llm_call),
            before_tool_call=merge(base.before_tool_call, extra.before_tool_call),
            after_tool_call=merge(base.after_tool_call, extra.after_tool_call),
            after_turn_complete=merge(base.after_turn_complete, extra.after_turn_complete),
        )

    async def _send_status_line_update(
        self, session_id: str, agent: Any, turn_start_index: int | None
    ) -> None:
        self.status_updates.append((session_id, agent, turn_start_index))


class _FakeHookCapableAgent:
    def __init__(self) -> None:
        self._tool_runner_hooks: ToolRunnerHooks | None = None
        self.hook_stop_reasons: list[LlmStopReason | str | None] = []

    @property
    def tool_runner_hooks(self) -> ToolRunnerHooks | None:
        return self._tool_runner_hooks

    @tool_runner_hooks.setter
    def tool_runner_hooks(self, value: ToolRunnerHooks | None) -> None:
        self._tool_runner_hooks = value

    async def generate(
        self, prompt_message: Any, request_params: Any = None
    ) -> PromptMessageExtended:
        del prompt_message, request_params
        message = Prompt.assistant("using tools", stop_reason=LlmStopReason.TOOL_USE)
        assert self._tool_runner_hooks is not None
        after_llm_call = self._tool_runner_hooks.after_llm_call
        assert after_llm_call is not None
        await after_llm_call(cast("Any", None), message)
        self.hook_stop_reasons.append(message.stop_reason)
        return message


class _EnvelopeAgent:
    def __init__(self) -> None:
        self.requests: list[tuple[Any, Any]] = []

    async def generate(
        self,
        prompt_message: Any,
        request_params: Any = None,
    ) -> PromptMessageExtended:
        self.requests.append((prompt_message, request_params))
        return Prompt.assistant("ok")


@pytest.mark.asyncio
async def test_acp_invoke_session_wraps_agent_response() -> None:
    agent = _EnvelopeAgent()
    session = ACPInvokeSession(agent=agent, structured_output=None)
    request = AgentRequest.from_message(
        Prompt.user("hi"),
        agent="main",
        session_id="session-1",
        params=cast("Any", object()),
        metadata={"transport": "acp"},
    )

    response = await session.invoke(request)

    assert response.text_content() == "ok"
    assert response.metadata == {"structured_parsed": None, "transport": "acp"}
    assert agent.requests == [(request.message, request.params)]


@pytest.mark.asyncio
async def test_run_with_status_hooks_sends_interim_update_for_tool_use() -> None:
    host = _FakeHost()
    flow = ACPPromptFlow(cast("PromptFlowHost", host))
    agent = _FakeHookCapableAgent()

    result = await flow._run_with_status_hooks(
        agent=agent,
        session_id="session-1",
        turn_start_index=3,
        prompt_message=Prompt.user("hi"),
        session_request_params=None,
    )

    message = cast("PromptMessageExtended", result["result"])
    assert message.stop_reason == LlmStopReason.TOOL_USE
    assert agent.hook_stop_reasons == [LlmStopReason.TOOL_USE]
    assert host.status_updates == [("session-1", agent, 3)]
    assert agent.tool_runner_hooks is None


@pytest.mark.asyncio
async def test_prompt_locked_skips_agent_when_all_blocks_are_user_only() -> None:
    import asyncio
    from types import SimpleNamespace

    from acp.schema import Annotations, TextContentBlock

    from fast_agent.acp.server.live_session_registry import ACPLiveSessionRegistry

    agent = _EnvelopeAgent()
    registry = ACPLiveSessionRegistry()
    registry.sessions["session-1"] = cast("Any", SimpleNamespace(agents={"main": agent}, app=None))

    host = SimpleNamespace(
        _live_sessions=registry,
        _session_lock=asyncio.Lock(),
        _connection=None,
        primary_agent_name="main",
        _resolve_primary_agent_name=lambda _instance: "main",
    )
    flow = ACPPromptFlow(cast("PromptFlowHost", host))

    response = await flow.prompt_locked(
        prompt=[
            TextContentBlock(
                type="text",
                text="Private UI-only note",
                annotations=Annotations(audience=["user"]),
            )
        ],
        session_id="session-1",
        message_id="msg-1",
    )

    assert response.stop_reason == "end_turn"
    assert response.field_meta == {"user_message_id": "msg-1"}
    assert agent.requests == []
