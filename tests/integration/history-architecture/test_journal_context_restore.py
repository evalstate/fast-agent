"""Context belongs to the selected transcript, not to its session's charges."""

from __future__ import annotations

import os
from contextlib import closing
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from mcp_types import TextContent

from fast_agent.commands.context import (
    CommandContext,
    NonInteractiveCommandIOBase,
    StaticAgentProvider,
)
from fast_agent.commands.handlers.history import handle_history_clear_last
from fast_agent.config import CompactionSettings
from fast_agent.history.compaction import should_auto_compact
from fast_agent.llm.response_telemetry import append_usage_channel
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageAccumulator,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.journal.maintenance import maintain
from fast_agent.session.journal.migrate import import_checkpoint, import_session
from fast_agent.session.session_manager import SessionManager
from fast_agent.types import LlmStopReason
from tests.support.journal import scripted_agent, scripted_session
from tests.support.legacy_session import write_legacy_session

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.llm.provider_types import Provider

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="private POSIX journal"),
]


async def test_retained_max_tokens_context_survives_purge_and_fork(workspace: Path) -> None:
    reply = Prompt.assistant("partial response", stop_reason=LlmStopReason.MAX_TOKENS)
    reply.channels = {
        "fast-agent-provider-diagnostics": [TextContent(type="text", text="x" * 40_000)]
    }
    async with scripted_session(workspace, reply) as (live, llm):
        await live.send("short")
        assert llm.usage_accumulator.current_context_tokens == 12
        sid = live.session_id
        fork = await live.fork()
    async with scripted_session(workspace, sid=sid) as (live, _):
        manifest = live.snapshot.manifest
    maintain(workspace / ".fast-agent", sid, workspace=workspace, expected=manifest, keep_turns=0)

    for selected, charges in ((sid, 1), (fork, 0)):
        async with scripted_session(workspace, sid=selected) as (live, resumed):
            assert live.agent.message_history[-1].stop_reason == LlmStopReason.MAX_TOKENS
            usage = resumed.usage_accumulator
            usage.set_context_window_size(10_000)
            assert (usage.current_context_tokens, len(usage.turns)) == (12, charges)
            assert not should_auto_compact(usage, CompactionSettings(auto=True))


# Frozen v8 transcript, including an assistant report distinct from its text estimate.
_LEGACY_REPORTED_CONTEXT = rb"""{
  "messages": [
    {
      "role": "user",
      "content": [{"type": "text", "text": "A typed question longer than the reported context would suggest. The measured context must survive import and fork instead of falling back to the text estimate."}]
    },
    {
      "role": "assistant",
      "content": [{"type": "text", "text": "done"}],
      "stop_reason": "endTurn",
      "channels": {
        "fast-agent-usage": [{
          "type": "text",
          "text": "{\"schema\":\"fast-agent.usage/v2\",\"provider_attempts\":[{\"provider\":\"fast-agent\",\"usage_schema\":\"openai-chat\",\"model\":\"scripted\",\"prompt\":{\"total\":10},\"completion\":{\"total\":2},\"cost_usd\":0.01,\"timestamp\":1000.0,\"context_tokens\":12}]}"
        }]
      }
    }
  ]
}"""


async def test_migration_import_and_manager_fork_retain_reported_context(workspace: Path) -> None:
    home = workspace / ".fast-agent"
    sid = "legacy-reported-context"
    legacy = write_legacy_session(home, workspace, sid, agent="coder")
    history = legacy / "history_coder.json"
    history.write_bytes(_LEGACY_REPORTED_CONTEXT)
    metadata = (legacy / "session.json").read_bytes()

    imported = await import_session(home, sid, workspace=workspace)
    migrated = await import_checkpoint(home, sid, workspace=workspace, migration="apply")
    assert history.read_bytes() == _LEGACY_REPORTED_CONTEXT
    assert (legacy / "session.json").read_bytes() == metadata

    async with scripted_agent() as (agent, llm):
        with closing(SessionManager(cwd=workspace, home_override=home)) as manager:
            fork = manager.fork_session(migrated.session_id)
            assert fork is not None
            for selected, costs in (
                (imported, [0.01]),
                (migrated.session_id, [0.01]),
                (fork.session_id, []),
            ):
                assert await manager.resume_session_agents_async({agent.name: agent}, selected)
                usage = llm.usage_accumulator
                assert usage.current_context_tokens == 12
                assert [turn.cost_usd for turn in usage.turns] == costs


@pytest.mark.parametrize("failed_dispatch", [False, True], ids=["unmetered", "rolled-back"])
async def test_restore_does_not_walk_back_to_an_older_assistant_report(
    workspace: Path, failed_dispatch: bool
) -> None:
    async with scripted_session(workspace, None) as (live, _):
        await live.send("context that persists " * 100)
        sid = live.session_id
        with patch.object(
            live.agent.llm,
            "_apply_prompt_provider_specific",
            return_value=Prompt.assistant("unmetered"),
            side_effect=RuntimeError("failed dispatch") if failed_dispatch else None,
        ):
            if failed_dispatch:
                with pytest.raises(RuntimeError, match="failed dispatch"):
                    await live.send("next")
            else:
                await live.send("next")

    async with scripted_session(workspace, sid=sid) as (_, llm):
        assert (llm.usage_accumulator.current_context_tokens or 0) > 100


def _attempt(llm_provider: Provider, *, context: int) -> TurnUsage:
    return TurnUsage(
        provider=llm_provider,
        usage_schema=UsageSchema.OPENAI_CHAT,
        model="scripted",
        prompt=PromptTokenUsage(total=10),
        completion=CompletionTokenUsage(total=2),
        context_tokens=context,
        cost_usd=0.01,
    )


@pytest.mark.parametrize("reported", [None, 0], ids=["direct-save", "reported-zero"])
async def test_direct_save_usage_fills_only_an_absent_tail_report(
    workspace: Path, reported: int | None
) -> None:
    home = workspace / ".fast-agent"
    with closing(SessionManager(cwd=workspace, home_override=home)) as manager:
        async with scripted_agent() as (agent, llm):
            reply = Prompt.assistant("answer")
            if reported is not None:
                append_usage_channel(
                    reply, UsageAccumulator(turns=[_attempt(llm.provider, context=reported)])
                )
            agent.load_message_history([Prompt.user("question with context " * 100), reply])
            llm.usage_accumulator.add_turn(_attempt(llm.provider, context=55))
            session = manager.create_session()
            await session.save_history(agent)
            sid = session.session_id
            await session.close_cleanly()

        for model in ("scripted", "switched-model"):
            async with scripted_agent() as (agent, llm):
                llm._model_name = model
                assert await manager.resume_session_agents_async({agent.name: agent}, sid)
                usage = llm.usage_accumulator
                assert [turn.cost_usd for turn in usage.turns] == [0.01]
                assert usage.current_context_tokens == (55 if reported is None else reported)
                assert usage.model == model


async def test_trimming_unsent_input_exposes_the_same_report_after_fork(workspace: Path) -> None:
    home = workspace / ".fast-agent"
    async with scripted_session(workspace, None, RuntimeError("failed dispatch")) as (live, _):
        await live.send("original " * 200)
        original = list(live.agent.message_history)
        with pytest.raises(RuntimeError, match="failed dispatch"):
            await live.send("unsent followup")
        sid = live.session_id

    with closing(SessionManager(cwd=workspace, home_override=home)) as manager:
        async with scripted_agent() as (agent, llm):
            assert await manager.resume_session_agents_async({agent.name: agent}, sid)
            session = manager.current_session
            assert session is not None
            assert agent.message_history[-1].first_text() == "unsent followup"
            assert (llm.usage_accumulator.current_context_tokens or 0) > 100
            command = CommandContext(
                agent_provider=StaticAgentProvider({agent.name: agent}),
                current_agent_name=agent.name,
                session_manager=manager,
                io=NonInteractiveCommandIOBase(),
            )
            result = await handle_history_clear_last(command, agent_name=agent.name)
            assert result.requires_refresh, result.messages
            assert agent.message_history == original
            assert llm.usage_accumulator.current_context_tokens == 12
            await session.close_cleanly()
        fork = manager.fork_session(sid)
        assert fork is not None

    for selected in (sid, fork.session_id):
        async with scripted_session(workspace, sid=selected) as (live, llm):
            assert live.agent.message_history == original
            assert llm.usage_accumulator.current_context_tokens == 12
