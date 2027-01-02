"""Offline scripted responses for the v8/v9 differential and fault tests."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from mcp_types import CallToolRequest, CallToolRequestParams

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.session.journal.runtime import LocalSession
from fast_agent.types import LlmStopReason

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

type Reply = str | None | PromptMessageExtended | Exception


def request(**calls: str) -> PromptMessageExtended:
    return Prompt.assistant(
        "use tool",
        stop_reason=LlmStopReason.TOOL_USE,
        tool_calls={
            key: CallToolRequest(
                params=CallToolRequestParams(name=PTC_TOOL_NAME, arguments={"code": code})
            )
            for key, code in calls.items()
        },
    )


class Scripted(PassthroughLLM):
    def __init__(self, context: Context, replies: tuple[Reply, ...]) -> None:
        super().__init__(context=context)
        self.replies = iter(replies)
        self.calls = 0

    async def _apply_prompt_provider_specific(
        self, *args: Any, **kwargs: Any
    ) -> PromptMessageExtended:
        self.calls += 1
        self.usage_accumulator.add_turn(
            TurnUsage(
                provider=self.provider,
                usage_schema=UsageSchema.OPENAI_CHAT,
                model="scripted",
                prompt=PromptTokenUsage(total=10),
                completion=CompletionTokenUsage(total=2),
                cost_usd=0.01,
                timestamp=1000.0,
            )
        )
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, PromptMessageExtended):
            return reply
        if reply is None:
            return Prompt.assistant("done", stop_reason=LlmStopReason.END_TURN)
        # Reuse the same ID across different model requests on purpose.
        return request(call=reply)


@asynccontextmanager
async def scripted_agent(
    *replies: Reply, name: str = "coder", enabled: bool = True
) -> AsyncGenerator[tuple[McpAgent, Scripted]]:
    ptc = ProgrammaticToolCallingSettings(
        enabled=enabled, function_persistence="session" if enabled else "off"
    )
    context = Context(config=Settings(session_history=False, llm_retries=0, ptc=ptc))
    agent = McpAgent(AgentConfig(name, servers=[], shell=False, skills=[]), context=context)
    agent.set_session_history_persistence_enabled(False)
    try:
        llm = Scripted(context, replies)
        agent._llm = llm
        await agent.list_tools()
        yield agent, llm
    finally:
        await agent.shutdown()


@asynccontextmanager
async def scripted_session(
    workspace: Path, *replies: Reply, sid: str | None = None
) -> AsyncGenerator[tuple[LocalSession, Scripted]]:
    home = workspace / ".fast-agent"
    async with scripted_agent(*replies) as (agent, llm):
        session = (
            LocalSession.create(home, agent, workspace=workspace)
            if sid is None
            else LocalSession.open(home, sid, agent, workspace=workspace)
        )
        async with session as live:
            yield live, llm
