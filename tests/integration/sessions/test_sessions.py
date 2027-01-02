import re
import sys
from pathlib import Path

import pytest

from fast_agent import FastAgent
from fast_agent.session import get_session_manager
from fast_agent.session.format import session_root
from fast_agent.session.journal import application
from fast_agent.session.session_manager import display_session_name

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ENVIRONMENT_DIR", raising=False)


def _create_fast_agent(config_path: Path) -> FastAgent:
    original_argv = sys.argv
    sys.argv = [sys.argv[0]]
    try:
        return FastAgent(
            "Test Agent",
            config_path=str(config_path),
            ignore_unknown_args=True,
        )
    finally:
        sys.argv = original_argv


def _write_config(path: Path, *, session_history: bool | None = None) -> None:
    lines = ["default_model: passthrough"]
    if session_history is not None:
        value = "true" if session_history else "false"
        lines.append(f"session_history: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def test_session_history_autosave_default_on(tmp_path: Path):
    config_path = tmp_path / "fastagent.config.yaml"
    _write_config(config_path)

    fast = _create_fast_agent(config_path)

    @fast.agent(model="passthrough")
    async def agent_function():
        pass

    async with fast.run() as agent:
        agent_name = agent.default.name
        await agent.send("Hello session")

    home = tmp_path / ".fast-agent"
    session_dirs = [
        path for path in session_root(home).iterdir() if (path / "session.json").is_file()
    ]
    assert len(session_dirs) == 1
    (session_dir,) = session_dirs
    assert session_dir.parent == home / "sessions-v9"
    assert not (home / "sessions").exists()
    assert not list(session_dir.glob("history_*.json"))

    session_id = session_dir.name
    assert re.fullmatch(r"[0-9]{8}-[0-9]{6}-j[0-9a-f]{16}", session_id)
    assert display_session_name(session_id) == session_id.split("-")[-1][:7]

    snapshot = application.read_profile(session_dir)
    assert snapshot.schema_version == 9
    assert snapshot.metadata.first_user_preview == "Hello session"
    assert snapshot.continuation.agents[agent_name].journal

    messages = application.read_messages(session_dir, agent_name)
    assert [(message.role, message.all_text()) for message in messages] == [
        ("user", "Hello session"),
        ("assistant", "Hello session"),
    ]


async def test_resume_latest_session(tmp_path: Path):
    config_path = tmp_path / "fastagent.config.yaml"
    _write_config(config_path)

    fast = _create_fast_agent(config_path)

    @fast.agent(name="main", model="passthrough")
    async def original_agent():
        pass

    async with fast.run() as agent:
        await agent.send("Resume me")
        saved_messages = list(agent.registered_agents()["main"].message_history)
        assert saved_messages
        session = get_session_manager().current_session
        assert session is not None
        session_id = session.session_id

    restarted = _create_fast_agent(config_path)

    @restarted.agent(name="main", model="passthrough")
    async def resumed_agent():
        pass

    async with restarted.run() as agent:
        agents = agent.registered_agents()
        assert not agents["main"].message_history
        manager = get_session_manager()
        result = await manager.resume_session_agents_async(agents, fallback_agent_name="main")
        assert result is not None
        assert result.session.session_id == session_id
        assert manager.current_session is result.session
        assert set(result.loaded) == {"main"}
        assert not result.warnings
        assert agents["main"].message_history == saved_messages


async def test_resume_warns_on_missing_agents(tmp_path: Path):
    config_path = tmp_path / "fastagent.config.yaml"
    _write_config(config_path)

    fast = _create_fast_agent(config_path)

    @fast.agent(name="foo", model="passthrough", default=True)
    async def foo_agent():
        pass

    @fast.agent(name="bar", model="passthrough")
    async def bar_agent():
        pass

    async with fast.run() as agent:
        await agent.send("Hello foo")
        await agent.send("Hello bar", agent_name="bar")

    fast2 = _create_fast_agent(config_path)

    @fast2.agent(name="foo", model="passthrough", default=True)
    async def foo_only():
        pass

    async with fast2.run() as agent:
        result = await get_session_manager().resume_session_agents_async(
            agent.registered_agents(), fallback_agent_name="foo"
        )
        assert result is not None
        assert "foo" in result.loaded
        assert "bar" in result.missing_agents


async def test_session_history_disabled(tmp_path: Path):
    config_path = tmp_path / "fastagent.config.yaml"
    _write_config(config_path, session_history=False)

    fast = _create_fast_agent(config_path)

    @fast.agent(model="passthrough")
    async def agent_function():
        pass

    async with fast.run() as agent:
        assert await agent.send("No save") == "No save"

    home = tmp_path / ".fast-agent"
    assert not session_root(home).exists()
    assert not (home / "sessions").exists()


async def test_session_title_override(tmp_path: Path):
    config_path = tmp_path / "fastagent.config.yaml"
    _write_config(config_path)

    fast = _create_fast_agent(config_path)

    @fast.agent(model="passthrough")
    async def agent_function():
        pass

    async with fast.run() as agent:
        await agent.send("Title me")
        session = get_session_manager().current_session
        assert session is not None
        session.set_title("My Session Title")
        session_dir = session.directory

    snapshot = application.read_profile(session_dir)
    assert snapshot.metadata.title == "My Session Title"
    assert snapshot.metadata.first_user_preview == "Title me"


async def test_session_fork_copies_latest_histories(tmp_path: Path):
    config_path = tmp_path / "fastagent.config.yaml"
    _write_config(config_path)

    fast = _create_fast_agent(config_path)

    @fast.agent(name="foo", model="passthrough", default=True)
    async def foo_agent():
        pass

    @fast.agent(name="bar", model="passthrough")
    async def bar_agent():
        pass

    async with fast.run() as agent:
        await agent.send("Hello foo")
        await agent.send("Hello bar", agent_name="bar")
        await agent.send("Follow-up for foo")
        expected_histories = {
            name: list(registered.message_history)
            for name, registered in agent.registered_agents().items()
        }

        manager = get_session_manager()
        source = manager.current_session
        assert source is not None
        forked = manager.fork_current_session(title="Forked")
        assert forked is not None
        assert forked.session_id != source.session_id
        assert manager.current_session is forked

    fork_snapshot = application.read_profile(forked.directory)
    assert fork_snapshot.metadata.title == "Forked"
    continuation = fork_snapshot.continuation
    assert continuation.lineage.forked_from == source.session_id
    assert set(continuation.agents) == {"foo", "bar"}
    for name in continuation.agents:
        assert application.read_messages(forked.directory, name) == expected_histories[name]
