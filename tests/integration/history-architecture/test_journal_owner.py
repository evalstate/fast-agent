"""Exclusive local turn ownership and side-effect-free branch selection."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
import pytest_asyncio

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.mcp.events_subscriptions import EventSubscription, _Running
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.session.journal.local import CorruptJournal, list_sessions, read_session
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.runtime import LocalSession, inspect_session
from fast_agent.session.locking import SessionBusyError
from fast_agent.types import LlmStopReason

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage"),
]


@asynccontextmanager
async def _agent() -> AsyncGenerator[McpAgent]:
    context = Context(
        config=Settings(
            session_history=False, llm_retries=0, ptc=ProgrammaticToolCallingSettings(enabled=True)
        )
    )
    agent = McpAgent(AgentConfig("coder", servers=[], shell=False, skills=[]), context=context)
    agent.set_session_history_persistence_enabled(False)
    try:
        agent._llm = PassthroughLLM(context=context)
        await agent.list_tools()
        yield agent
    finally:
        await agent.shutdown()


@pytest_asyncio.fixture
async def live(workspace: Path) -> AsyncGenerator[LocalSession]:
    async with (
        _agent() as agent,
        LocalSession.create(workspace / ".fast-agent", agent, workspace=workspace) as session,
    ):
        args = {"code": 'await store("original", 42)'}
        await session.send(f"***CALL_TOOL {PTC_TOOL_NAME} {json.dumps(args)}")
        await session.rewind(1)
        yield session


async def test_busy_send_excludes_selection_and_another_writer(live: LocalSession) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    async def pause(*args: Any, **kwargs: Any) -> PromptMessageExtended:
        entered.set()
        await release.wait()
        return Prompt.assistant("done", stop_reason=LlmStopReason.END_TURN)

    home = live.workspace / ".fast-agent"
    with patch.object(PassthroughLLM, "_apply_prompt_provider_specific", pause):
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            sending = group.create_task(live.send("active"))
            await entered.wait()
            before = live.snapshot
            with pytest.raises(Conflict, match="busy"):
                await live.switch("b1")
            with pytest.raises(Conflict, match="busy"):
                await live.send("blocked")
            async with _agent() as other:
                contender = LocalSession.open(
                    home, live.session_id, other, workspace=live.workspace
                )
                with pytest.raises(SessionBusyError):
                    async with contender:
                        pytest.fail("second writer acquired the lease")
            assert live.snapshot == before
            release.set()
    assert sending.result().first_text() == "done"
    assert live.cursor.branch == "b2"


async def test_returning_to_same_tip_does_not_revive_a_picker(live: LocalSession) -> None:
    await live.send("alternate")
    original = live.cursor
    picker = live.show("b1")
    await live.switch(picker)
    await live.switch(original.branch)
    assert live.cursor.tip == original.tip
    before = live.snapshot
    with pytest.raises(Conflict, match="stale"):
        await live.switch(picker)
    with pytest.raises(Conflict, match="stale"):
        await live.rewind(1, expected=original)
    assert live.snapshot == before
    assert live.agent.message_history[-1].first_text() == "alternate"


@pytest.mark.parametrize("change", ["history", "store"])
async def test_external_changes_are_not_overwritten_or_adopted(
    live: LocalSession, change: str
) -> None:
    before = live.snapshot
    store = live.agent.ptc_store
    assert store is not None
    if change == "history":
        live.agent.load_message_history([Prompt.user("outside")])
    else:
        await store.functions()["store"]("outside", 42)
    with pytest.raises(Conflict, match="outside"):
        await live.switch("b1")
    with pytest.raises(Conflict, match="outside"):
        await live.send("blocked")
    assert live.snapshot == before
    if change == "history":
        assert live.agent.message_history[0].first_text() == "outside"
    else:
        assert live.agent.ptc_store is store and await store.functions()["load"]("outside") == 42


async def test_queued_wake_after_subscription_ends_blocks_selection(live: LocalSession) -> None:
    before = live.snapshot
    events = live.agent.aggregator.events
    events._terminate(_Running(EventSubscription("offline", "job", wake=True)), "job ended")
    assert not events.active_wake_subscriptions()
    with pytest.raises(Conflict):
        await live.switch("b1")
    with pytest.raises(Conflict):
        await live.send("blocked")
    assert live.snapshot == before
    [message] = live.agent.background_wake.take_wake_messages()
    assert "job ended" in message.all_text()
    await live.switch("b1")


async def test_corrupt_target_is_previewable_but_not_installed(live: LocalSession) -> None:
    home = live.workspace / ".fast-agent"
    await live.send("alternate")
    before = live.snapshot
    messages, store = list(live.agent.message_history), live.agent.ptc_store
    previews = inspect_session(home, live.session_id)
    [value] = live.history.head("b1").root.values
    path = before.path / "objects" / value.data.digest
    data = path.read_bytes()
    path.write_bytes(bytes(len(data)))

    assert list_sessions(home).sessions == (before.manifest,)
    assert live.branches() == previews
    picker = live.show("b1")
    assert picker in previews and not picker.selected and picker.keys == 1
    assert picker.common_turns == 0 and len(picker.selected_tail) == len(picker.target_tail) == 1
    with pytest.raises(CorruptJournal):
        await live.switch(picker)
    assert live.snapshot == before and not live.paused
    assert live.agent.message_history == messages and live.agent.ptc_store is store

    path.write_bytes(data)
    assert read_session(home, live.session_id) == before
    await live.switch(picker)
    assert live.agent.ptc_store is not None
    assert await live.agent.ptc_store.functions()["load"]("original") == 42
