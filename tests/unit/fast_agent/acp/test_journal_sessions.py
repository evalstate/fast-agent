"""Full ACP server, real history hooks and stores, offline scripted agents."""

from __future__ import annotations

import asyncio
import os
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from acp.exceptions import RequestError
from acp.schema import AgentMessageChunk, ClientCapabilities, TextContentBlock, UserMessageChunk

from fast_agent.acp.server.agent_acp_server import AgentACPServer
from fast_agent.acp.terminal_runtime import ACPTerminalRuntime
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.core.agent_app import AgentApp
from fast_agent.core.direct_factory import _apply_session_history_hook
from fast_agent.core.fastagent import AgentInstance
from fast_agent.session import SessionManager
from fast_agent.session.journal import application, local
from tests.support.journal import scripted_agent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session import Session


pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("FAST_AGENT_SESSION_FORMAT", raising=False)


@asynccontextmanager
async def _server(
    *,
    no_home: bool = False,
    first_cell: str | None = None,
    client_terminal: bool = False,
    dispose_instance: AsyncMock | None = None,
) -> AsyncGenerator[tuple[AgentACPServer, AsyncMock]]:
    async with AsyncExitStack() as stack:

        async def create() -> AgentInstance:
            agent, _ = await stack.enter_async_context(
                scripted_agent(first_cell, None, None, enabled=first_cell is not None)
            )
            if client_terminal:
                agent.enable_shell()
            agent.set_session_history_persistence_enabled(True)
            assert agent.context is not None and agent.context.config is not None
            agent.context.config.session_history = True
            _apply_session_history_hook(agent)
            agents: dict[str, AgentProtocol] = {agent.name: agent}
            return AgentInstance(
                app=AgentApp(agents, no_home_mode=no_home), agents=agents, registry_version=0
            )

        server = AgentACPServer(
            bootstrap_instance=await create(),
            create_instance=create,
            dispose_instance=dispose_instance if dispose_instance is not None else AsyncMock(),
            permissions_enabled=False,
            use_client_tools=client_terminal,
            reload_callback=AsyncMock(return_value=True),
        )
        client = AsyncMock()
        server.on_connect(client)
        try:
            await server.initialize(
                protocol_version=1, client_capabilities=ClientCapabilities(terminal=client_terminal)
            )
            yield server, client.session_update
        finally:
            await server._cleanup_sessions()


def _texts(updates: AsyncMock, address: str) -> list[str]:
    return [
        update.content.text
        for call in updates.await_args_list
        if call.kwargs["session_id"] == address
        and isinstance(update := call.kwargs["update"], (AgentMessageChunk, UserMessageChunk))
        and isinstance(update.content, TextContentBlock)
    ]


async def test_concurrent_prompts_list_reload_and_replay(tmp_path: Path) -> None:
    cwd = str(tmp_path)
    async with _server() as (server, updates):
        first, second = await asyncio.gather(server.new_session(cwd), server.new_session(cwd))
        left, right = first.session_id, second.session_id
        assert left != right and left.startswith("acp-v9/") and right.startswith("acp-v9/")
        assert not (await server.list_sessions(cwd=cwd)).sessions

        await asyncio.gather(
            server.prompt(left, [TextContentBlock(text="left")]),
            server.prompt(right, [TextContentBlock(text="right")]),
        )
        await server.prompt(left, [TextContentBlock(text="/session title Left title")])
        await server.prompt(left, [TextContentBlock(text="/session new")])
        await server.prompt(left, [TextContentBlock(text="/model switch passthrough")])
        await server.prompt(left, [TextContentBlock(text=f"/session resume {right.split('/')[2]}")])
        await server.prompt(left, [TextContentBlock(text=f"/session delete {left.split('/')[2]}")])
        assert "Load Session" in " ".join(_texts(updates, left))
        assert "not deleted" in " ".join(_texts(updates, left))
        assert "New Session" in " ".join(_texts(updates, left))
        assert "new ACP session" in " ".join(_texts(updates, left))
        assert all(call.kwargs["session_id"] in {left, right} for call in updates.await_args_list)
        listed = (await server.list_sessions(cwd=cwd)).sessions
        assert {row.session_id: row.title for row in listed} == {left: "Left title", right: "right"}
        await server.prompt(left, [TextContentBlock(text="/session fork Copy")])
        sessions = (await server.list_sessions(cwd=cwd)).sessions
        [copy] = [row.session_id for row in sessions if row.title == "Copy"]
        assert copy.startswith("acp-v9/") and copy not in {left, right}
        await server.load_session(cwd, copy)
        assert _texts(updates, copy) == ["left", "done"]
        assert await server._slash_runtime.reload_agent_cards_for_session(left)
        assert server.sessions[left].agents["coder"].message_history[0].first_text() == "left"

    assert not (tmp_path / "home" / "sessions").exists()
    assert not list((tmp_path / "home" / "sessions-v9").rglob("history_*.json"))
    async with _server() as (reconnected, updates):
        await reconnected.load_session(cwd, left)
        assert _texts(updates, left) == ["left", "done"]
        await reconnected.resume_session(cwd=cwd, session_id=right)
        assert not _texts(updates, right)
        assert (
            reconnected.sessions[right].agents["coder"].message_history[0].first_text() == "right"
        )
        await reconnected.prompt(left, [TextContentBlock(text="continued")])

    directory = tmp_path / "home" / "sessions-v9" / left.split("/")[2]
    assert [item.first_text() for item in application.read_messages(directory, "coder")] == [
        "left",
        "done",
        "continued",
        "done",
    ]


@pytest.mark.skipif(os.name != "posix", reason="PTC session helpers require POSIX")
async def test_slash_resume_cannot_import_another_journal_into_a_live_tab(tmp_path: Path) -> None:
    pytest.importorskip("pydantic_monty")
    cwd = str(tmp_path)
    async with _server(first_cell='await store("key", "original")') as (server, updates):
        address = (await server.new_session(cwd)).session_id
        await server.prompt(address, [TextContentBlock(text="original")])
        agent = server.sessions[address].agents["coder"]
        assert isinstance(agent, McpAgent) and agent.ptc_store is not None
        before = list(agent.message_history)

        # The newest session is now unowned, so the default and ordinal also resolve to it.
        async with _server(first_cell='await store("key", "donor")') as (other, _):
            donor = (await other.new_session(cwd)).session_id
            await other.prompt(donor, [TextContentBlock(text="donor")])
            donor_before = list(other.sessions[donor].agents["coder"].message_history)

        for suffix in (f" {donor.split('/')[2]}", " 1", ""):
            updates.reset_mock()
            await server.prompt(address, [TextContentBlock(text=f"/session resume{suffix}")])
            assert "Load Session" in " ".join(_texts(updates, address))
            assert agent.message_history == before
            assert await agent.ptc_store.functions()["load"]("key") == "original"
        await server.prompt(address, [TextContentBlock(text="continued")])

    root = tmp_path / "home" / "sessions-v9"
    messages = application.read_messages(root / address.split("/")[2], "coder")
    assert messages[:-2] == before
    assert [m.first_text() for m in messages[-2:]] == ["continued", "done"]
    assert application.read_messages(root / donor.split("/")[2], "coder") == donor_before


@pytest.mark.skipif(os.name != "posix", reason="PTC checkpoint creation requires POSIX")
async def test_acp_terminal_cannot_load_a_data_only_ptc_checkpoint(tmp_path: Path) -> None:
    pytest.importorskip("pydantic_monty")
    cwd = str(tmp_path)
    async with _server(first_cell='await store("ordinary", 42)') as (server, _):
        address = (await server.new_session(cwd)).session_id
        await server.prompt(address, [TextContentBlock(text="saved transcript")])

    home = tmp_path / "home"
    sid = address.split("/")[2]
    before = local.read_session(home, sid)
    root = before.view.agents["coder"].head().root
    assert [value.key for value in root.values] == ["ordinary"]
    assert root.registry is None

    dispose = AsyncMock()
    async with _server(client_terminal=True, dispose_instance=dispose) as (server, updates):
        with pytest.raises(RequestError) as error:
            await server.load_session(cwd, address)
        assert error.value.code == -32602
        assert isinstance(error.value.data, dict)
        reason = error.value.data["reason"]
        assert "PTC disabled" in reason and "saved PTC values" in reason
        assert "local POSIX environment with PTC enabled" in reason
        assert not server.sessions and not _texts(updates, address)
        assert not server._get_session_manager(cwd=tmp_path).is_session_owned(sid)
        assert dispose.await_args is not None
        target = dispose.await_args.args[0].agents["coder"]
        assert isinstance(target, McpAgent) and not target.message_history
        assert isinstance(target._external_runtime, ACPTerminalRuntime)
        assert target.ptc_store is None

    assert local.read_session(home, sid).manifest == before.manifest
    async with _server(first_cell='await store("ordinary", 42)') as (server, updates):
        await server.load_session(cwd, address)
        assert "saved transcript" in _texts(updates, address)
        agent = server.sessions[address].agents["coder"]
        assert isinstance(agent, McpAgent) and agent.ptc_store is not None
        assert await agent.ptc_store.functions()["load"]("ordinary") == 42


async def test_full_acp_rejects_foreign_unknown_busy_and_legacy_addresses(
    tmp_path: Path,
) -> None:
    cwd = str(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    async with _server() as (server, _), _server() as (another, _):
        address = (await server.new_session(cwd)).session_id
        prefix, scope, name, instance = address.split("/")
        await server.prompt(address, [TextContentBlock(text="journal")])
        for bad in (
            name,
            "latest",
            f"journal-v9/{scope}/{name}/{instance}",
            f"{prefix}/{scope}/../{instance}",
            f"{prefix}/{scope}/unknown/{instance}",
            f"{prefix}/{scope}/{name}/{'0' * 32}",
        ):
            with pytest.raises(RequestError) as error:
                await another.load_session(cwd, bad)
            assert error.value.code == -32002
        with pytest.raises(RequestError) as mismatch:
            await another.resume_session(cwd=str(other), session_id=address)
        assert mismatch.value.code == -32002
        with pytest.raises(RequestError) as busy:
            await another.load_session(cwd, address)
        assert busy.value.code == -31900
        assert busy.value.data and busy.value.data["sessionId"] == address
        assert not another.sessions

        other_id = (await server.new_session(str(other))).session_id
        await server.prompt(other_id, [TextContentBlock(text="other")])
        assert {r.session_id for r in (await server.list_sessions()).sessions} == {
            address,
            other_id,
        }
        assert [r.session_id for r in (await server.list_sessions(cwd=str(other))).sessions] == [
            other_id
        ]

        assert (await server.list_sessions(cwd=cwd)).sessions[0].title == "journal"


async def test_replaced_instance_between_listing_and_attachment_is_not_resumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd = str(tmp_path)
    async with _server() as (first, _):
        previous = (await first.new_session(cwd)).session_id
        await first.prompt(previous, [TextContentBlock(text="original")])

    async with _server() as (second, updates):
        manager = second._get_session_manager(cwd=tmp_path)
        load = manager.load_session

        def replace_then_attach(
            name: str, *, activate: bool, expected_instance: str | None = None
        ) -> Session | None:
            writer = SessionManager(cwd=tmp_path, home_override=tmp_path / "home")
            try:
                assert writer.delete_session(name)
                writer.create_session_with_id(name).set_title("Replacement")
            finally:
                writer.close()
            return load(name, activate=activate, expected_instance=expected_instance)

        with monkeypatch.context() as patch:
            patch.setattr(manager, "load_session", replace_then_attach)
            with pytest.raises(RequestError) as stale:
                await second.load_session(cwd, previous)
        assert stale.value.code == -32002
        assert not second.sessions and not updates.await_args_list
        assert not manager.is_session_owned(previous.split("/")[2])
        with pytest.raises(RequestError) as unknown:
            await second.resume_session(cwd=cwd, session_id=previous)
        assert unknown.value.code == -32002
        assert manager.list_sessions()[0].snapshot.metadata.title == "Replacement"


async def test_stale_live_address_cannot_write_to_or_release_replacement(tmp_path: Path) -> None:
    async with _server() as (server, updates):
        address = (await server.new_session(str(tmp_path))).session_id
        await server.prompt(address, [TextContentBlock(text="original")])
        state = server._session_state[address]
        manager = state.session_manager
        original = state.persisted_session
        assert manager is not None and original is not None
        assert manager.delete_owned_session(original, only_if_empty=False)
        replacement = manager.create_session_with_id(original.session_id)
        replacement.set_title("Replacement")

        updates.reset_mock()
        for text in ("do not append", "/session title do not rename"):
            with pytest.raises(RequestError) as stale:
                await server.prompt(address, [TextContentBlock(text=text)])
            assert stale.value.code == -32002
        assert not updates.await_args_list

        await server._cleanup_session_state(address, state)
        assert manager.owns_session(replacement)
        assert replacement.snapshot.metadata.title == "Replacement"
        assert not replacement.snapshot.continuation.agents


async def test_no_home_and_failed_setup_leave_no_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _server(no_home=True) as (server, _):
        address = (await server.new_session(str(tmp_path))).session_id
        assert "/" not in address
        await server.prompt(address, [TextContentBlock(text="ephemeral")])
        assert not (tmp_path / "home" / "sessions-v9").exists()

    async with _server() as (server, _):
        monkeypatch.setattr(
            server._session_runtime,
            "_apply_session_mcp_overlay",
            AsyncMock(side_effect=RuntimeError("setup failed")),
        )
        with pytest.raises(RuntimeError, match="setup failed"):
            await server.new_session(str(tmp_path))
        assert not server.sessions
        assert not list((tmp_path / "home" / "sessions-v9").glob("*/session.json"))
