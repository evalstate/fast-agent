import json
import re
import sys
from pathlib import Path

import pytest

from fast_agent import FastAgent
from fast_agent.mcp.prompt_serialization import load_messages
from fast_agent.session import get_session_manager
from fast_agent.session.session_manager import (
    SESSION_ID_LENGTH,
    SESSION_ID_PATTERN,
    display_session_name,
)
from fast_agent.session.snapshot import SESSION_SNAPSHOT_SCHEMA_VERSION


def _as_object_dict(value: object) -> dict[str, object] | None:
    if not isinstance(value, dict):
        return None
    return {key: item for key, item in value.items() if isinstance(key, str)}


def _persisted_history_files(payload: dict[str, object]) -> list[str]:
    history_files = payload.get("history_files")
    if isinstance(history_files, list):
        return [item for item in history_files if isinstance(item, str)]

    continuation = _as_object_dict(payload.get("continuation"))
    if continuation is None:
        return []
    agents = _as_object_dict(continuation.get("agents"))
    if agents is None:
        return []

    selected: list[str] = []
    for agent_payload in agents.values():
        agent_entry = _as_object_dict(agent_payload)
        if agent_entry is None:
            continue
        history_file = agent_entry.get("history_file")
        if isinstance(history_file, str) and history_file not in selected:
            selected.append(history_file)
    return selected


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


def _reset_session_manager() -> None:
    from fast_agent.session import session_manager as session_manager_module

    session_manager_module._session_manager = None


def _write_config(path: Path, *, session_history: bool | None = None) -> None:
    lines = ["default_model: passthrough"]
    if session_history is not None:
        value = "true" if session_history else "false"
        lines.append(f"session_history: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _clear_environment_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENVIRONMENT_DIR", raising=False)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_history_autosave_default_on(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _clear_environment_override(monkeypatch)
    _reset_session_manager()
    config_path = tmp_path / "fastagent.config.yaml"
    _write_config(config_path)

    fast = _create_fast_agent(config_path)
    agent_name = None

    @fast.agent(model="passthrough")
    async def agent_function():
        nonlocal agent_name
        async with fast.run() as agent:
            agent_name = agent.default.name
            await agent.send("Hello session")

    await agent_function()
    assert agent_name

    sessions_root = tmp_path / ".fast-agent" / "sessions"
    session_dirs = [
        path for path in sessions_root.iterdir() if (path / "session.json").is_file()
    ]
    assert len(session_dirs) == 1

    session_id = session_dirs[0].name
    assert SESSION_ID_PATTERN.fullmatch(session_id)
    assert re.fullmatch(
        rf"[A-Za-z0-9]{{{SESSION_ID_LENGTH}}}",
        display_session_name(session_id),
    )

    metadata_path = session_dirs[0] / "session.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    session_meta = metadata["metadata"]
    continuation = metadata["continuation"]
    history_filename = continuation["agents"][agent_name]["history_file"]
    assert agent_name in history_filename
    assert session_meta["first_user_preview"] == "Hello session"
    assert metadata["schema_version"] == SESSION_SNAPSHOT_SCHEMA_VERSION
    assert history_filename in _persisted_history_files(metadata)

    history_files = list(session_dirs[0].glob("history_*.json"))
    assert history_files

    messages = load_messages(str(history_files[0]))
    user_messages = [msg for msg in messages if msg.role == "user"]
    assert user_messages
    assert "Hello session" in user_messages[-1].all_text()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resume_latest_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _clear_environment_override(monkeypatch)
    _reset_session_manager()
    config_path = tmp_path / "fastagent.config.yaml"
    _write_config(config_path)

    fast = _create_fast_agent(config_path)

    @fast.agent(model="passthrough")
    async def agent_function():
        async with fast.run() as agent:
            agent_obj = agent.default
            await agent.send("Resume me")

            manager = get_session_manager()
            assert manager.current_session is not None
            history_path = manager.current_session.latest_history_path(agent_obj.name)
            assert history_path is not None

            saved_messages = load_messages(str(history_path))
            agent_obj.clear(clear_prompts=True)

            result = await manager.resume_session_agents_async(
                agent.registered_agents(),
                None,
                fallback_agent_name=agent_obj.name,
            )
            assert result is not None
            loaded = result.loaded
            assert agent_obj.name in loaded
            assert len(agent_obj.message_history) == len(saved_messages)
            assert agent_obj.message_history[-1].all_text() == saved_messages[-1].all_text()

    await agent_function()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resume_warns_on_missing_agents(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _clear_environment_override(monkeypatch)
    _reset_session_manager()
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

    _reset_session_manager()
    fast2 = _create_fast_agent(config_path)

    @fast2.agent(name="foo", model="passthrough", default=True)
    async def foo_only():
        async with fast2.run() as agent:
            manager = get_session_manager()
            result = manager.resume_session_agents(
                agent._agents,
                None,
                default_agent_name="foo",
            )
            assert result is not None
            loaded = result.loaded
            missing = result.missing_agents
            assert "foo" in loaded
            assert "bar" in missing


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_history_disabled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _clear_environment_override(monkeypatch)
    _reset_session_manager()
    config_path = tmp_path / "fastagent.config.yaml"
    _write_config(config_path, session_history=False)

    fast = _create_fast_agent(config_path)

    @fast.agent(model="passthrough")
    async def agent_function():
        async with fast.run() as agent:
            await agent.send("No save")

    await agent_function()

    sessions_root = tmp_path / ".fast-agent" / "sessions"
    assert not sessions_root.exists()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_title_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _clear_environment_override(monkeypatch)
    _reset_session_manager()
    config_path = tmp_path / "fastagent.config.yaml"
    _write_config(config_path)

    fast = _create_fast_agent(config_path)

    @fast.agent(model="passthrough")
    async def agent_function():
        async with fast.run() as agent:
            await agent.send("Title me")
            manager = get_session_manager()
            assert manager.current_session is not None
            manager.current_session.set_title("My Session Title")

    await agent_function()

    sessions_root = tmp_path / ".fast-agent" / "sessions"
    session_dir = next(
        path for path in sessions_root.iterdir() if (path / "session.json").is_file()
    )
    metadata = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    assert metadata["metadata"]["title"] == "My Session Title"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_fork_copies_latest_histories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _clear_environment_override(monkeypatch)
    _reset_session_manager()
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

        manager = get_session_manager()
        source = manager.current_session
        assert source is not None
        forked = manager.fork_current_session(title="Forked")
        assert forked is not None
        assert forked.session_id != source.session_id
        continuation = forked.snapshot.continuation
        assert continuation.lineage.forked_from == source.session_id
        assert set(continuation.agents) == {"foo", "bar"}
        for agent_snapshot in continuation.agents.values():
            assert agent_snapshot.history_file is not None
            assert (forked.directory / agent_snapshot.history_file).is_file()
