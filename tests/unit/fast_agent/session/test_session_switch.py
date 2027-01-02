"""An interactive resume changes both the write destination and live conversations."""

from __future__ import annotations

import os
from contextlib import closing
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from fast_agent.commands.context import CommandContext, StaticAgentProvider
from fast_agent.commands.handlers.sessions import handle_resume_session
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_serialization import load_messages
from fast_agent.session import SessionManager
from fast_agent.session.journal.application import read_messages
from fast_agent.session.journal.sandbox import SandboxImage
from tests.support.journal import scripted_agent

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.session.format import SessionVersion

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="private POSIX journal"),
]

_DEFINE = '@persist\ndef twice(n: int): return n * 2\nawait store("private", 42)'


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("FAST_AGENT_SESSION_FORMAT", raising=False)
    return tmp_path


def _command(manager: SessionManager, agent: McpAgent) -> CommandContext:
    context = agent.context
    assert context is not None and context.config is not None
    context.session_manager = manager
    context.config.session_history = True
    agent.set_session_history_persistence_enabled(True)
    return CommandContext(
        StaticAgentProvider({agent.name: agent}), agent.name, AsyncMock(), session_manager=manager
    )


@pytest.mark.parametrize("version", [8, 9])
async def test_resume_without_matching_history_starts_empty(
    workspace: Path, version: SessionVersion
) -> None:
    with closing(
        SessionManager(cwd=workspace, home_override=workspace / "home", session_format=version)
    ) as manager:
        target = manager.create_session_with_id("target")
        async with scripted_agent(name="other") as (other, _):
            other.load_message_history([Prompt.user("target only")])
            await target.save_history(other, checkpoint=True)

        source = manager.create_session_with_id("source")
        async with scripted_agent(_DEFINE, None, None) as (agent, _):
            ctx = _command(manager, agent)
            await agent.send("source only")
            if version == 8:
                await source.save_history(agent, checkpoint=True)
            assert agent.last_turn_messages and agent.ptc_bindings.helper_names
            outcome = await handle_resume_session(ctx, agent_name=agent.name, session_id="target")

            current = manager.current_session
            assert current is not None and current.session_id == "target"
            assert not any(item.channel == "error" for item in outcome.messages)
            assert agent.message_history == []
            assert agent.last_turn_messages == []
            assert agent.usage_accumulator is not None
            assert agent.usage_accumulator.summary.provider_attempts == 0
            assert not agent.ptc_bindings.helper_names
            assert agent.ptc_store is None or not agent.ptc_store.keys()

            await agent.send("new turn")
            if version == 8:
                await current.save_history(agent, checkpoint=True)
                filename = current.load_snapshot().continuation.agents[agent.name].history_file
                assert filename is not None
                saved = load_messages(str(current.directory / filename))
            else:
                saved = read_messages(current.directory, agent.name)
            assert [message.first_text() for message in saved] == ["new turn", "done"]


@pytest.mark.parametrize("retain", [False, True])
async def test_rejected_resume_keeps_source_and_never_overwrites_target(
    workspace: Path, retain: bool
) -> None:
    with closing(
        SessionManager(cwd=workspace, home_override=workspace / "home", retain_multiple=retain)
    ) as manager:
        target = manager.create_session_with_id("target")
        async with scripted_agent(_DEFINE, None) as (writer, _):
            _command(manager, writer)
            await writer.send("target only")
            assert writer.ptc_bindings.helper_names == ("twice",)

        source = manager.create_session_with_id("source")
        manifest = target.directory / "session.json"
        before = manifest.read_bytes()
        async with scripted_agent(None, None, enabled=False) as (agent, _):
            ctx = _command(manager, agent)
            await agent.send("source only")
            outcome = await handle_resume_session(ctx, agent_name=agent.name, session_id="target")

            assert any(item.channel == "error" for item in outcome.messages)
            assert manager.current_session is source
            assert manager.get_owned_session("target") is (target if retain else None)
            assert not agent.ptc_enabled
            assert agent.message_history[0].first_text() == "source only"
            await agent.send("still in source")
            saved = read_messages(source.directory, agent.name)
            assert [message.first_text() for message in saved] == [
                "source only",
                "done",
                "still in source",
                "done",
            ]
            assert manifest.read_bytes() == before


async def test_failed_install_restores_source_before_next_send(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with closing(SessionManager(cwd=workspace, home_override=workspace / "home")) as manager:
        target = manager.create_session_with_id("target")
        async with scripted_agent(None) as (writer, _):
            _command(manager, writer)
            await writer.send("target only")

        source = manager.create_session_with_id("source")
        async with scripted_agent(_DEFINE, None, None) as (agent, _):
            ctx = _command(manager, agent)
            await agent.send("source only")
            install = SandboxImage.install

            async def fail_after_install(image: SandboxImage, live: McpAgent) -> frozenset[str]:
                unresolved = await install(image, live)
                if live.message_history[0].first_text() == "target only":
                    raise ValueError("late install failure")
                return unresolved

            monkeypatch.setattr(SandboxImage, "install", fail_after_install)
            outcome = await handle_resume_session(ctx, agent_name=agent.name, session_id="target")
            assert any(item.channel == "error" for item in outcome.messages)
            assert manager.current_session is source and not manager.owns_session("target")
            assert agent.ptc_bindings.helper_names == ("twice",)
            assert agent.ptc_store is not None
            assert await agent.ptc_store.functions()["load"]("private") == 42
            await agent.send("still in source")
            messages = [msg.first_text() for msg in read_messages(source.directory, agent.name)]
            assert messages[0] == "source only"
            assert messages[-2:] == ["still in source", "done"]
            assert "target only" not in messages
            assert [msg.first_text() for msg in read_messages(target.directory, agent.name)] == [
                "target only",
                "done",
            ]
