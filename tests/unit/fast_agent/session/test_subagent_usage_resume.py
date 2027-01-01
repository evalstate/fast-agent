"""Built-in subagent usage is a subtotal of the resumed parent ledger."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.constants import FAST_AGENT_USAGE
from fast_agent.context import Context
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageReport,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.session import SessionChildLinkSnapshot, SessionHydrationPolicy, SessionHydrator
from fast_agent.session.session_manager import SessionManager

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
async def test_resume_restores_only_direct_subagents_once_without_changing_context(
    tmp_path: Path,
) -> None:
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    lead = LlmAgent(AgentConfig("lead"), context=Context())
    try:
        llm = await lead.attach_llm(ModelFactory.create_factory("passthrough"))
        parent = manager.create_session()

        def history(tokens: int, cost: float) -> None:
            attempt = TurnUsage(
                provider=Provider.OPENAI,
                usage_schema=UsageSchema.OPENAI_CHAT,
                model=llm.model_name or "passthrough",
                prompt=PromptTokenUsage(total=tokens),
                completion=CompletionTokenUsage(total=10),
                cost_usd=cost,
            )
            payload = UsageReport(provider_attempts=[attempt]).model_dump_json(by_alias=True)
            reply = Prompt.assistant("ok")
            reply.channels = {FAST_AGENT_USAGE: [TextContent(type="text", text=payload)]}
            lead.load_message_history([Prompt.user("go"), reply])

        history(100, 0.2)
        await parent.save_history(lead)
        link = SessionChildLinkSnapshot(
            parent_session_id=parent.session_id, parent_agent_name="lead"
        )
        helper = manager.create_child_session(parent, link)
        history(300, 0.12)
        await helper.save_history(lead)
        history(900, 9.0)
        for other in (
            link.model_copy(update={"tool_name": "hc"}),
            link.model_copy(update={"parent_agent_name": "other"}),
        ):
            child = manager.create_child_session(parent, other)
            await child.save_history(lead)

        async def hydrate(policy: SessionHydrationPolicy) -> None:
            await SessionHydrator().hydrate_session(
                session=parent, agents={"lead": lead}, fallback_agent_name="lead", policy=policy
            )

        await hydrate(SessionHydrationPolicy(restore_usage=False, restore_runtime_state=False))
        assert not lead.subagent_usage_accumulator.turns

        for _ in range(2):
            await hydrate(SessionHydrationPolicy.for_refresh())
            total = lead.usage_accumulator
            assert total is not None
            assert [t.cost_usd for t in total.turns] == [0.2, 0.12]
            assert [t.cost_usd for t in lead.subagent_usage_accumulator.turns] == [0.12]
            assert total.current_context_tokens == 110
            # Mutating a restored attempt must not corrupt the next cached replay.
            lead.subagent_usage_accumulator.turns[0].cost_usd = 1.0
    finally:
        await lead.shutdown()
        manager.close()
