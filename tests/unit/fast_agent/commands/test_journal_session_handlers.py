"""Session commands must select one conversation for both the writer and the agent."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from fast_agent.commands.context import (
    CommandContext,
    NonInteractiveCommandIOBase,
    StaticAgentProvider,
)
from fast_agent.commands.handlers.sessions import handle_fork_session, handle_resume_session
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.session import SessionManager
from tests.support.journal import scripted_agent
from tests.support.legacy_session import write_legacy_session

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent

pytestmark = pytest.mark.asyncio


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SessionManager]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent")
    try:
        yield manager
    finally:
        manager.close()


def _context(manager: SessionManager, agent: McpAgent, acp_id: str | None = None) -> CommandContext:
    return CommandContext(
        agent_provider=StaticAgentProvider({agent.name: agent}),
        current_agent_name=agent.name,
        io=NonInteractiveCommandIOBase(),
        session_manager=manager,
        acp_session_id=acp_id,
    )


async def test_live_fork_keeps_data_but_not_literal_provenance_or_spend(
    manager: SessionManager,
) -> None:
    literal = "def old(n): return n + 1"
    async with scripted_agent(f'await store("helper", "{literal}")', None, None) as (agent, llm):
        saved = await agent.call_tool(
            PTC_TOOL_NAME, {"code": "@persist\ndef twice(n: int): return n * 2"}
        )
        assert not saved.is_error
        assert agent.context is not None and agent.context.config is not None
        agent.context.session_manager = manager
        agent.context.config.session_history = True
        agent.set_session_history_persistence_enabled(True)
        await agent.generate("source")
        source = manager.current_session
        assert source is not None
        assert len(source.journal.view.attempts) == 2
        assert agent.usage_accumulator is not None and len(agent.usage_accumulator.turns) == 2
        assert agent.ptc_store is not None and agent.ptc_store.literal_source("helper") == literal
        before = list(agent.message_history)

        await handle_fork_session(_context(manager, agent), title="copy")
        fork = manager.current_session
        assert fork is not None and fork is not source
        assert llm.calls == 2
        assert agent.message_history == before
        assert await agent.ptc_store.functions()["load"]("helper") == literal
        assert agent.ptc_store.literal_source("helper") is None
        assert agent.ptc_bindings.helper_names == ("twice",)
        assert not agent.usage_accumulator.turns and not fork.journal.view.attempts

        await agent.generate("continue")
        assert len(agent.usage_accumulator.turns) == len(fork.journal.view.attempts) == 1


async def test_fork_install_failure_releases_the_unusable_writer(manager: SessionManager) -> None:
    source = manager.create_session()
    async with scripted_agent() as (writer, _):
        assert writer.ptc_store is not None
        await writer.ptc_store.functions()["store"]("key", 7)
        writer.load_message_history([Prompt.user("requires PTC")])
        await source.save_history(writer)
    async with scripted_agent(enabled=False) as (agent, _):
        result = await handle_fork_session(_context(manager, agent), title="copy")
        assert any(message.channel == "error" for message in result.messages)
        assert manager.current_session is None
        assert not any(manager.is_session_owned(s.directory) for s in manager.list_sessions())


async def test_unverified_resume_reports_an_error_without_replacing_the_writer(
    manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = manager.create_session()
    async with scripted_agent() as (writer, _):
        result = await writer.call_tool(
            PTC_TOOL_NAME, {"code": "@persist\ndef twice(n: int): return n * 2"}
        )
        assert not result.is_error
        writer.load_message_history([Prompt.user("private target")])
        await target.save_history(writer)
    active = manager.create_session()
    async with scripted_agent() as (agent, _):
        agent.load_message_history([Prompt.user("original")])
        await active.save_history(agent)
        monkeypatch.setenv("XDG_STATE_HOME", str(manager.workspace_dir / "different-key"))
        outcome = await handle_resume_session(
            _context(manager, agent), agent_name=agent.name, session_id=target.session_id
        )
        assert any(m.channel == "error" and "verify" in str(m.text) for m in outcome.messages)
        assert manager.current_session is active and not manager.is_session_owned(target.session_id)
        assert [item.first_text() for item in agent.message_history] == ["original"]
        assert not agent.ptc_bindings.helper_names


async def test_standalone_acp_never_activates_a_fork_or_reresolves_a_numeric_id(
    manager: SessionManager,
) -> None:
    async with scripted_agent(enabled=False) as (agent, _):
        tab = manager.create_session_with_id("1")
        agent.load_message_history([Prompt.user("original")])
        await tab.save_history(agent)
        ctx = _context(manager, agent, tab.session_id)
        await handle_fork_session(ctx, title="copy")
        assert manager.current_session is tab
        [copy] = [s for s in manager.list_sessions() if s.session_id != tab.session_id]
        assert not manager.is_session_owned(copy.directory)
        switch = await handle_resume_session(ctx, agent_name=agent.name, session_id=copy.session_id)
        assert any("Load Session" in message.plain_text() for message in switch.messages)
        assert manager.current_session is tab
        # The copy is now first. Ordinal 2 selects the original, whose ID is "1".
        assert manager.resolve_session_name("2") == tab.session_id
        outcome = await handle_resume_session(ctx, agent_name=agent.name, session_id="2")
        assert any("Resumed session:" in str(m.text) for m in outcome.messages)
        assert manager.current_session is tab
        assert not manager.is_session_owned(copy.directory)


@pytest.mark.parametrize("acp", [False, True], ids=["terminal", "acp"])
async def test_slash_resume_legacy_session_only_suggests_migration(
    manager: SessionManager, acp: bool
) -> None:
    legacy_id = "2701011000-abc123"
    legacy = write_legacy_session(manager.base_dir.parent, manager.workspace_dir, legacy_id)
    before = {path.name: path.read_bytes() for path in legacy.iterdir()}
    active = manager.create_session()
    async with scripted_agent(enabled=False) as (agent, _):
        agent.load_message_history([Prompt.user("original")])
        await active.save_history(agent)
        outcome = await handle_resume_session(
            _context(manager, agent, active.session_id if acp else None),
            agent_name=agent.name,
            session_id=legacy_id,
        )
        assert any(
            message.channel == "error" and legacy_id in message.plain_text()
            for message in outcome.messages
        )
        hint = "\n".join(message.plain_text() for message in outcome.messages)
        assert "fast-agent session migrate" in hint
        assert "fast-agent --resume <id>" in hint
        assert manager.current_session is active
        assert {session.session_id for session in manager.list_sessions()} == {active.session_id}
        assert [message.first_text() for message in agent.message_history] == ["original"]
    assert {path.name: path.read_bytes() for path in legacy.iterdir()} == before
