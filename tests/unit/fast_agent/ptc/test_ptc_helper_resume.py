"""Checked helper persistence through real agent, session, fork and restore paths."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.tool_permission_handler import ToolPermissionResult
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.session import SessionHydrationPolicy, SessionHydrator
from fast_agent.session.journal.local import CorruptJournal
from fast_agent.session.journal.records import Batch, Ref, Revised
from fast_agent.session.session_manager import SessionManager
from fast_agent.tools.function_tool_loader import build_default_function_tool

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from fast_agent.session.session_manager import Session
    from fast_agent.session.snapshot import StoredSession

pytest.importorskip("pydantic_monty")
pytestmark = pytest.mark.asyncio

_TWICE = "@persist\ndef twice(n: int): return n * 2"
_CHAIN = (
    _TWICE
    + """
@persist
async def apply(n: int):
    await store("seen", n)
    return twice(n)
"""
)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "user"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / ".local/state"))
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    return project


def _manager(root: Path) -> SessionManager:
    return SessionManager(
        cwd=root,
        home_override=root / ".fast-agent",
        respect_env_override=False,
    )


@asynccontextmanager
async def _agent(*, enabled: bool = True) -> AsyncGenerator[McpAgent]:
    ptc = ProgrammaticToolCallingSettings(
        enabled=True, function_persistence="session" if enabled else "off"
    )
    agent = McpAgent(
        AgentConfig(name="coder", servers=[]), context=Context(config=Settings(ptc=ptc))
    )
    try:
        await agent.list_tools()
        agent.load_message_history([Prompt.user("test")])
        yield agent
    finally:
        await agent.shutdown()


async def _run(agent: McpAgent, code: str, *, error: bool = False) -> str:
    result = await agent.call_tool(PTC_TOOL_NAME, {"code": code})
    block = result.content[0]
    assert isinstance(block, TextContent)
    assert bool(result.is_error) == error, block.text
    return block.text


async def _hydrate(
    session: Session | StoredSession,
    agent: McpAgent,
    *,
    policy: SessionHydrationPolicy | None = None,
) -> list[str]:
    result = await SessionHydrator().hydrate_session(
        session=session, agents={"coder": agent}, fallback_agent_name="coder", policy=policy
    )
    return [w.code for w in result.warnings]


async def test_helper_only_checkpoint_survives_restart_without_replaying_cells(
    workspace: Path,
) -> None:
    manager = _manager(workspace)
    session = manager.create_session()
    async with _agent() as first:
        await _run(first, _CHAIN + "\ntwice(3)")
        await _run(first, "twice(4)")
        assert first.ptc_store is not None and first.ptc_store.keys() == ()
        before = first.ptc_store.helpers.resolve("twice").summary
        await session.save_history(first, checkpoint=True)
    key = session.session_id
    manager.close()

    manager = _manager(workspace)
    resumed = manager.load_session(key)
    assert resumed is not None
    async with _agent() as second:
        assert await _hydrate(resumed, second) == []
        assert second.ptc_store is not None and second.ptc_store.keys() == ()
        assert second.ptc_store.helpers.resolve("twice").summary.ref == before.ref
        assert "Result:\n{}" in await _run(second, "await stored()")
        assert "Result:\n10" in await _run(second, "await apply(5)")
        assert "Result:\n5" in await _run(second, 'await load("seen")')
        after = second.ptc_store.helpers.resolve("twice").summary
        assert (after.calls, after.reuse_cells) == (3, 2)
        assert "ptcEntries" not in second.ptc_store.helpers.resolve("twice").source
        await resumed.save_history(second)
    async with _agent() as third:
        assert await _hydrate(resumed, third) == []
        assert third.ptc_store is not None
        assert third.ptc_store.helpers.resolve("twice").summary.calls == 3
        assert "Result:\n12" in await _run(third, "await apply(6)")
    manager.close()


async def test_helper_only_edit_forget_and_fork_are_independent(workspace: Path) -> None:
    manager = _manager(workspace)
    parent = manager.create_session()
    async with _agent() as first:
        await _run(first, _TWICE)
        await parent.save_history(first)
        fork = manager.fork_session(parent.session_id, activate=False)
        assert fork is not None
        await _run(first, _TWICE.replace("* 2", "* 3"))
        await parent.save_history(first)
        await _run(first, _TWICE + "\n1 / 0", error=True)
        await parent.save_history(first)
    async with _agent() as resumed:
        assert await _hydrate(parent, resumed) == []
        assert "Result:\n12" in await _run(resumed, "twice(4)")
        await _run(resumed, 'await forget_helper("twice")')
        await parent.save_history(resumed)
        assert parent.journal.view.agents["coder"].head().root.registry is None
        assert await _hydrate(fork, resumed) == []
        assert "Result:\n8" in await _run(resumed, "twice(4)")
        assert await _hydrate(parent, resumed) == []
        await _run(resumed, "twice(4)", error=True)
    manager.close()


async def test_resume_preserves_stale_pins_and_data_in_separate_namespaces(workspace: Path) -> None:
    manager = _manager(workspace)
    session = manager.create_session()
    async with _agent() as first:
        await _run(first, _CHAIN + '\nawait store("twice", 99)')
        await _run(first, _TWICE.replace("* 2", "* 3"))
        await session.save_history(first)
    async with _agent() as second:
        assert await _hydrate(session, second) == []
        assert "stale" in await _run(second, "await apply(4)", error=True)
        assert "Result:\n99" in await _run(second, 'await load("twice")')
        assert "Result:\n12" in await _run(second, "twice(4)")
        assert second.ptc_store is not None and second.ptc_store.keys() == ("twice",)
        await _run(second, _CHAIN[_CHAIN.index("@persist", 1) :])
        assert "Result:\n12" in await _run(second, "await apply(4)")
    manager.close()


async def test_forget_persists_without_removing_same_named_helper(workspace: Path) -> None:
    manager = _manager(workspace)
    session = manager.create_session()
    async with _agent() as first:
        await _run(first, _TWICE + '\nawait store("twice", 99)')
        await _run(first, "@persist\nasync def drop(key: str): return await forget(key)")
        await session.save_history(first)
        assert "Result:\ntrue" in await _run(first, 'await forget("twice")')
        await session.save_history(first)
    async with _agent() as resumed:
        assert await _hydrate(session, resumed) == []
        assert "Result:\n{}" in await _run(resumed, "await stored()")
        assert "Result:\n8" in await _run(resumed, "twice(4)")
        assert "Result:\nfalse" in await _run(resumed, 'await drop("twice")')
    manager.close()


async def test_forget_last_output_keeps_only_the_counter_on_restart(workspace: Path) -> None:
    manager = _manager(workspace)
    session = manager.create_session()
    async with _agent() as first:
        assert first.ptc_store is not None
        key = first.ptc_store.retain_output("old")
        assert key == "truncated_output_1"
        await session.save_history(first)
        await _run(first, f"await forget({key!r})")
        await session.save_history(first)
    manager.close()

    manager = _manager(workspace)
    resumed = manager.load_session(session.session_id)
    assert resumed is not None
    async with _agent() as second:
        assert await _hydrate(resumed, second) == []
        assert second.ptc_store is not None
        assert second.ptc_store.keys() == ()
        assert second.ptc_store.retain_output("different") == "truncated_output_2"
        second.ptc_store.clear()
        assert second.ptc_store.retain_output("new session") == key
    manager.close()


async def test_switch_to_session_without_this_agent_drops_registry(workspace: Path) -> None:
    manager = _manager(workspace)
    empty = manager.create_session()
    async with _agent() as existing:
        await _run(existing, _TWICE)
        assert await _hydrate(empty, existing) == []
        assert "Result:\n{}" in await _run(existing, "await helpers()")
        await _run(existing, "twice(3)", error=True)
    manager.close()


async def test_unavailable_local_key_rejects_save_without_poisoning_retry(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _manager(workspace)
    session = manager.create_session()
    blocked = workspace.parent / "not-a-directory"
    blocked.write_text("test")
    async with _agent() as first:
        await _run(first, 'await store("rows", 5)')
        assert await session.save_history(first)
        previous = session.journal.snapshot.manifest
        await _run(first, _TWICE + '\nawait store("rows", 6)')
        with monkeypatch.context() as invalid:
            invalid.setenv("XDG_STATE_HOME", str(blocked))
            with pytest.raises(ValueError, match="cannot authenticate session helpers"):
                await session.save_history(first)
        assert session.journal.snapshot.manifest == previous
        async with _agent() as resumed:
            assert await _hydrate(session, resumed) == []
            await _run(resumed, "twice(2)", error=True)
            assert "Result:\n5" in await _run(resumed, 'await load("rows")')
        assert await session.save_history(first)
    async with _agent() as retry:
        assert await _hydrate(session, retry) == []
        assert "Result:\n4" in await _run(retry, "twice(2)")
        assert "Result:\n6" in await _run(retry, 'await load("rows")')
    manager.close()


async def test_failed_edit_never_promotes_a_new_revision_on_resume(workspace: Path) -> None:
    manager = _manager(workspace)
    session = manager.create_session()
    async with _agent() as first:
        await _run(first, _TWICE)
        await session.save_history(first)
        await _run(first, _TWICE.replace("* 2", "* 3") + "\ntwice(5)\n1 / 0", error=True)
        await session.save_history(first)
    async with _agent() as resumed:
        assert await _hydrate(session, resumed) == []
        assert "Result:\n6" in await _run(resumed, "twice(3)")
        assert resumed.ptc_store is not None
        assert resumed.ptc_store.helpers.resolve("twice").summary.calls == 1
    manager.close()


async def test_resumed_tool_cannot_inherit_a_forgotten_helper_name(workspace: Path) -> None:
    seen = []

    def run(command: str) -> str:
        """A tool connected for the first time at resume."""
        seen.append(command)
        return "tool"

    manager = _manager(workspace)
    session = manager.create_session()
    async with _agent() as first:
        await _run(first, '@persist\nasync def run(command: str): return "helper"')
        await session.save_history(first)
        await _run(first, 'await forget_helper("run")')
        await session.save_history(first)
        assert session.journal.view.agents["coder"].head().root.registry is None

    async with _agent() as resumed:
        resumed.add_tool(build_default_function_tool(run))
        await resumed.list_tools()
        assert await _hydrate(session, resumed) == []
        await _run(resumed, 'await run(command="old")', error=True)
        assert seen == []
        await _run(resumed, '@persist\nasync def run(command: str): return "redefined"')
        assert "redefined" in await _run(resumed, 'await run(command="again")')

        # The reservation is session-local, not a global ban on the tool name.
        assert await _hydrate(manager.create_session(), resumed) == []
        await resumed.list_tools()
        await _run(resumed, 'await run(command="new")')
        assert seen == ["new"]
    manager.close()


@pytest.mark.parametrize("changed", [False, True])
async def test_checked_tool_bindings_on_resume_and_current_permissions(
    workspace: Path, changed: bool
) -> None:
    seen = []

    def report(command: str) -> str:
        """Record the command."""
        seen.append(command)
        return "seen:" + command

    def run(command: str) -> str:
        """A newly connected tool must not intercept a saved helper."""
        pytest.fail("name collision")

    manager = _manager(workspace)
    session = manager.create_session()
    async with _agent() as first:
        first.add_tool(build_default_function_tool(report))
        await first.list_tools()
        await _run(first, "@persist\nasync def run(x: str): return await report(command=x)")
        await session.save_history(first)

    async with _agent() as resumed:
        if changed:
            report.__doc__ = "Changed contract"
        resumed.add_tool(build_default_function_tool(report))
        resumed.add_tool(build_default_function_tool(run))
        await resumed.list_tools()
        handler = AsyncMock()
        handler.check_permission.return_value = ToolPermissionResult.allow()
        resumed.aggregator.set_permission_handler(handler)
        assert await _hydrate(session, resumed) == []
        assert seen == []
        handler.check_permission.assert_not_awaited()
        assert "run" not in resumed.ptc_bindings.functions
        if changed:
            assert "blocked" in await _run(resumed, 'await run("bad")', error=True)
            assert seen == []
            handler.check_permission.assert_not_awaited()
        else:
            assert "Type check failed" in await _run(resumed, "await run(3)", error=True)
            handler.check_permission.assert_not_awaited()
            assert "seen:test" in await _run(resumed, 'await run("test")')
            assert seen == ["test"]
            handler.check_permission.assert_awaited_once()
            handler.check_permission.return_value = ToolPermissionResult(
                allowed=False, error_message="Denied on resume"
            )
            assert "Denied on resume" in await _run(resumed, 'await run("no")', error=True)
            assert seen == ["test"]
            assert handler.check_permission.await_count == 2
    manager.close()


def _registry(session: Session) -> tuple[Ref, bytes]:
    registry = session.journal.view.agents["coder"].head().root.registry
    assert isinstance(registry, Ref)
    return registry, session.journal.snapshot.read(registry)


async def _publish_replaced_registry(session: Session, contents: bytes) -> None:
    journal = session.journal
    head = journal.view.agents["coder"].head()
    root = head.root.model_copy(update={"registry": Ref.of(contents)})
    await journal.commit(
        Batch(
            instance=journal.view.instance,
            events=(
                Revised(
                    cursor=journal.view.cursor("coder"),
                    revision="replaced-registry",
                    cause="edit",
                    turn=head.turn,
                    root=root,
                ),
            ),
        ),
        (contents,),
    )


@pytest.mark.parametrize(
    ("mode", "error", "message"),
    [
        ("malformed", ValueError, "Expecting value"),
        ("symlink", CorruptJournal, "cannot verify"),
        ("no-key", ValueError, "unverified session helpers"),
        ("modified", ValueError, "unverified session helpers"),
        ("copied", ValueError, "unverified session helpers"),
        ("read-only", ValueError, "owned session"),
    ],
)
async def test_rejected_registry_does_not_displace_live_helper_or_data(
    workspace: Path,
    mode: str,
    error: type[ValueError],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _manager(workspace)
    session = manager.create_session()
    async with _agent() as first:
        await _run(first, _TWICE + '\nawait store("number", 13)')
        assert await session.save_history(first)

    registry, contents = _registry(session)
    target: Session | StoredSession = session
    if mode == "malformed":
        await _publish_replaced_registry(session, b"not json")
    elif mode == "symlink":
        path = session.directory / "objects" / registry.digest
        outside = workspace / "copy"
        path.rename(outside)
        path.symlink_to(outside)
    elif mode == "no-key":
        monkeypatch.setenv("XDG_STATE_HOME", str(workspace.parent / "empty-state"))
    elif mode == "modified":
        edited = contents.replace(b"return n * 2", b"return n * 8")
        assert edited != contents
        await _publish_replaced_registry(session, edited)
        # A fork must never endorse a registry that the parent cannot authenticate.
        before = set(manager.base_dir.iterdir())
        with pytest.raises(error, match=message):
            manager.fork_session(session, activate=False)
        assert set(manager.base_dir.iterdir()) == before
    elif mode == "copied":
        fork = manager.fork_session(session, activate=False)
        assert fork is not None
        await _publish_replaced_registry(fork, contents)
        target = fork
    elif mode == "read-only":
        stored = manager.read_session(session.session_id)
        assert stored is not None
        target = stored

    async with _agent() as resumed:
        await _run(resumed, '@persist\ndef earlier(): return 3\nawait store("own", 5)')
        with pytest.raises(error, match=message):
            await _hydrate(target, resumed, policy=SessionHydrationPolicy(restore_transcript=False))
        assert resumed.ptc_store is not None and resumed.ptc_store.keys() == ("own",)
        assert "Result:\n3" in await _run(resumed, "earlier()")
        await _run(resumed, "twice(3)", error=True)
    manager.close()


async def test_raw_store_import_restores_only_data_even_from_a_valid_checkpoint(
    workspace: Path,
) -> None:
    manager = _manager(workspace)
    session = manager.create_session()
    async with _agent() as first:
        await _run(first, _TWICE + '\nawait store("rows", 8)')
        assert await session.save_history(first)
        assert first.ptc_store is not None
        values = json.loads(first.ptc_store.to_state())
    _, registry = _registry(session)
    raw_import = json.dumps({**values, **json.loads(registry)})
    async with _agent() as other:
        assert other.ptc_store is not None
        other.ptc_store.restore(raw_import)
        assert "Result:\n8" in await _run(other, 'await load("rows")')
        assert "Result:\n{}" in await _run(other, "await helpers()")
        await _run(other, "twice(2)", error=True)
    manager.close()


@pytest.mark.parametrize("invalid", ["statement", "revision", "duplicate", "version"])
async def test_registry_validation_is_atomic_even_after_host_verification(
    workspace: Path, invalid: str
) -> None:
    async with _agent() as first:
        await _run(first, _CHAIN)
        store = first.ptc_store
        assert store is not None and store.function_state is not None
        registry = json.loads(store.function_state)
    entries = registry["definitions"]
    if invalid == "statement":
        entries[-1]["source"] += '\nawait store("unexpected", 1)'
    elif invalid == "revision":
        entries[-1]["revision"] = entries[0]["revision"]
    elif invalid == "duplicate":
        entries.append(entries[0])
    else:
        registry["version"] = 2
    async with _agent() as other:
        await _run(other, 'await store("rows", 8)')
        store = other.ptc_store
        assert store is not None
        with pytest.raises(ValueError):
            store.restore_verified_functions(json.dumps(registry))
        assert store.function_state is None
        assert store.keys() == ("rows",)
        assert store.helpers.summaries() == ()
        assert "Result:\n{}" in await _run(other, "await helpers()")
        await _run(other, "twice(2)", error=True)


@pytest.mark.parametrize("helpers_enabled", [False, True], ids=["off", "history-only"])
async def test_policy_does_not_activate_verified_helpers(
    workspace: Path, helpers_enabled: bool
) -> None:
    manager = _manager(workspace)
    session = manager.create_session()
    async with _agent() as first:
        first.load_message_history([Prompt.user("saved")])
        await _run(first, _TWICE + '\nawait store("data", 9)')
        assert await session.save_history(first)

    async with _agent(enabled=helpers_enabled) as resumed:
        if helpers_enabled:
            assert (
                await _hydrate(session, resumed, policy=SessionHydrationPolicy.for_refresh()) == []
            )
            assert [message.first_text() for message in resumed.message_history] == ["saved"]
        else:
            with pytest.raises(ValueError, match="session helpers unavailable"):
                await _hydrate(session, resumed)
            assert [message.first_text() for message in resumed.message_history] == ["test"]
        await _run(resumed, "twice(3)", error=True)
        assert resumed.ptc_store is not None and resumed.ptc_store.keys() == ()

    async with _agent() as resumed:
        assert await _hydrate(session, resumed) == []
        assert "Result:\n6" in await _run(resumed, "twice(3)")
        assert "Result:\n9" in await _run(resumed, 'await load("data")')
    manager.close()
