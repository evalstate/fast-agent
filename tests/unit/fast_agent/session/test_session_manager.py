from __future__ import annotations

import asyncio
import json
import pathlib
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Literal, cast

import pytest
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.config import get_settings, update_global_settings
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.session import (
    SessionBusyError,
    SessionCheckpointBusyError,
    SessionChildLinkSnapshot,
    SessionManager,
    apply_session_window,
    get_session_history_window,
    get_session_manager,
    load_session_snapshot,
    reset_session_manager,
    set_session_manager,
    subagent_run_from_session,
)

if TYPE_CHECKING:
    from fast_agent.cli.runtime.run_request import AgentRunRequest
    from fast_agent.interfaces import AgentProtocol


class _Agent:
    def __init__(
        self,
        *,
        name: str,
        instruction: str,
        history: list[PromptMessageExtended] | None = None,
    ) -> None:
        self.name = name
        self.instruction = instruction
        self.config = AgentConfig(name, instruction=instruction, model="passthrough")
        self.llm = None
        self.usage_accumulator = None
        self.message_history = list(history or [])

    def clear(self, *, clear_prompts: bool = False) -> None:
        del clear_prompts
        self.message_history.clear()

    def set_instruction(self, instruction: str) -> None:
        self.instruction = instruction

    def set_model(self, model: str | None) -> None:
        self.config.model = model


def _message(role: Literal["user", "assistant"], text: str) -> PromptMessageExtended:
    return PromptMessageExtended(
        role=role,
        content=[TextContent(type="text", text=text)],
    )


def _message_texts(agent: _Agent) -> list[str]:
    return [
        content.text
        for message in agent.message_history
        for content in message.content
        if isinstance(content, TextContent)
    ]


def _registered_manager(tmp_path: pathlib.Path) -> SessionManager:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    set_session_manager(manager)
    return manager


def test_prune_sessions_skips_pinned(tmp_path) -> None:
    old_settings = get_settings()
    home = tmp_path / "env"
    override = old_settings.model_copy(
        update={
            "home": str(home),
            "session_history_window": 1,
        }
    )
    update_global_settings(override)
    reset_session_manager()

    try:
        manager = _registered_manager(tmp_path)
        first = manager.create_session()
        first.set_pinned(True)

        second = manager.create_session()
        third = manager.create_session()

        sessions = manager.list_sessions()
        names = {session.name for session in sessions}

        assert first.info.name in names
        assert third.info.name in names
        assert second.info.name not in names
    finally:
        update_global_settings(old_settings)
        reset_session_manager()


@pytest.mark.asyncio
async def test_metadata_updates_preserve_persisted_runtime_state(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session(metadata={"custom": "value"})
    agent = _Agent(
        name="main",
        instruction="Stored prompt",
        history=[_message("user", "hello"), _message("assistant", "done")],
    )
    await session.save_history(cast("AgentProtocol", agent))
    session.set_execution_status("running")
    before = session.load_snapshot()
    updated_cwd = tmp_path / "updated-workspace"
    session.info.metadata["cwd"] = str(updated_cwd)
    session.info.metadata["acp_session_id"] = "acp-updated"

    session.set_title("Renamed")
    session.set_pinned(True)

    after = session.load_snapshot()
    assert after.metadata.title == "Renamed"
    assert after.metadata.pinned is True
    assert after.metadata.extras == {"custom": "value"}
    assert after.continuation.active_agent == before.continuation.active_agent
    assert after.continuation.cwd == str(updated_cwd)
    assert after.continuation.lineage.acp_session_id == "acp-updated"
    assert after.continuation.agents == before.continuation.agents
    assert after.analysis == before.analysis
    assert after.execution == before.execution
    assert after.created_at == before.created_at
    assert after.last_activity >= before.last_activity


def test_session_history_window_rejects_boolean_config(tmp_path) -> None:
    old_settings = get_settings()
    override = old_settings.model_copy(
        update={
            "home": str(tmp_path / "env"),
            "session_history_window": True,
        }
    )
    update_global_settings(override)

    try:
        assert get_session_history_window() == 30
    finally:
        update_global_settings(old_settings)


def test_get_session_manager_requires_registered_manager() -> None:
    reset_session_manager()

    try:
        with pytest.raises(RuntimeError, match="No active session manager"):
            get_session_manager()
    finally:
        reset_session_manager()


def test_get_session_manager_returns_registered_manager_for_matching_context(tmp_path) -> None:
    manager = _registered_manager(tmp_path)

    try:
        assert get_session_manager(cwd=tmp_path, home_override=tmp_path / ".fast-agent") is manager
    finally:
        reset_session_manager()


def test_get_session_manager_rejects_workspace_switch_for_registered_store(tmp_path) -> None:
    manager = _registered_manager(tmp_path)
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()

    try:
        assert get_session_manager(cwd=tmp_path, home_override=tmp_path / ".fast-agent") is manager
        with pytest.raises(RuntimeError, match="workspace does not match"):
            get_session_manager(cwd=other_cwd, home_override=tmp_path / ".fast-agent")
        assert manager.workspace_dir == tmp_path.resolve()
    finally:
        reset_session_manager()


def test_get_session_manager_rejects_store_switch(tmp_path) -> None:
    _registered_manager(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="does not match the requested session store"):
            get_session_manager(cwd=tmp_path, home_override=tmp_path / "other-env")
    finally:
        reset_session_manager()


@pytest.mark.asyncio
async def test_save_history_preview_skips_empty_first_user_message(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    agent = _Agent(
        name="main",
        instruction="Stored prompt",
        history=[
            _message("user", "   "),
            _message("user", "actual prompt"),
            _message("assistant", "done"),
        ],
    )

    await session.save_history(cast("AgentProtocol", agent))

    assert session.info.metadata["first_user_preview"] == "actual prompt"
    assert session.info.metadata["last_user_prompt"] == "actual prompt"


@pytest.mark.asyncio
async def test_save_history_updates_and_persists_latest_user_prompt(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    agent = _Agent(
        name="main",
        instruction="Stored prompt",
        history=[
            _message("user", "first prompt"),
            _message("assistant", "first answer"),
            _message("user", "  latest\n\n" + ("prompt " * 40)),
            _message("assistant", "latest answer"),
        ],
    )

    await session.save_history(cast("AgentProtocol", agent))

    expected = ("latest " + ("prompt " * 40)).strip()[:200]
    assert session.info.metadata["first_user_preview"] == "first prompt"
    assert session.info.metadata["last_user_prompt"] == expected
    payload = json.loads((session.directory / "session.json").read_text(encoding="utf-8"))
    snapshot = load_session_snapshot(payload)
    assert snapshot.metadata.last_user_prompt == expected

    agent.message_history.extend(
        [
            _message("user", "new intent"),
            _message("assistant", "new answer"),
        ]
    )
    await session.save_history(cast("AgentProtocol", agent))

    assert session.info.metadata["first_user_preview"] == "first prompt"
    assert session.info.metadata["last_user_prompt"] == "new intent"


@pytest.mark.asyncio
async def test_checkpoint_save_writes_compact_history_that_round_trips(tmp_path) -> None:
    from fast_agent.mcp.prompt_serialization import load_messages

    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    agent = _Agent(
        name="main",
        instruction="Stored prompt",
        history=[
            _message("user", "hello"),
            _message("assistant", "done"),
        ],
    )
    history_path = session.directory / "history_main.json"

    await session.save_history(cast("AgentProtocol", agent), checkpoint=True)

    compact_raw = history_path.read_text(encoding="utf-8")
    assert "\n" not in compact_raw.strip()
    compact_loaded = load_messages(str(history_path))
    assert [message.role for message in compact_loaded] == ["user", "assistant"]
    assert _message_texts(agent) == ["hello", "done"]

    await session.save_history(cast("AgentProtocol", agent))

    pretty_raw = history_path.read_text(encoding="utf-8")
    assert pretty_raw.startswith("{\n")
    pretty_loaded = load_messages(str(history_path))
    assert [message.role for message in pretty_loaded] == ["user", "assistant"]
    # The checkpoint write rotated into the previous-file slot.
    assert (session.directory / "history_main_previous.json").exists()


@pytest.mark.asyncio
async def test_explicit_history_saves_are_serialized(tmp_path, monkeypatch) -> None:
    from fast_agent.history.history_exporter import HistoryExporter

    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    agent = _Agent(name="main", instruction="Stored prompt")
    first_save_entered = asyncio.Event()
    release_first_save = asyncio.Event()
    save_calls = 0

    async def save_history(
        _agent: AgentProtocol,
        filename: str | None = None,
        *,
        compact: bool = False,
    ) -> str:
        nonlocal save_calls
        del compact
        save_calls += 1
        if save_calls == 1:
            first_save_entered.set()
            await release_first_save.wait()
        return filename or str(session.directory / "shared.json")

    monkeypatch.setattr(HistoryExporter, "save", save_history)

    first = asyncio.create_task(
        session.save_history(cast("AgentProtocol", agent), filename="shared.json")
    )
    await first_save_entered.wait()
    second = asyncio.create_task(
        session.save_history(cast("AgentProtocol", agent), filename="shared.json")
    )
    await asyncio.sleep(0)

    assert save_calls == 1

    release_first_save.set()
    await asyncio.gather(first, second)
    assert save_calls == 2


def test_apply_session_window_appends_pinned_overflow(tmp_path) -> None:
    old_settings = get_settings()
    home = tmp_path / "env"
    override = old_settings.model_copy(
        update={
            "home": str(home),
            "session_history_window": 2,
        }
    )
    update_global_settings(override)
    reset_session_manager()

    try:
        manager = _registered_manager(tmp_path)
        oldest = manager.create_session()
        oldest.set_pinned(True)
        middle = manager.create_session()
        newest = manager.create_session()

        visible = apply_session_window(manager.list_sessions())
        names = [session.name for session in visible]

        assert names == [newest.info.name, middle.info.name, oldest.info.name]
    finally:
        update_global_settings(old_settings)
        reset_session_manager()


def test_resolve_session_name_ordinal_includes_pinned_overflow(tmp_path) -> None:
    old_settings = get_settings()
    home = tmp_path / "env"
    override = old_settings.model_copy(
        update={
            "home": str(home),
            "session_history_window": 2,
        }
    )
    update_global_settings(override)
    reset_session_manager()

    try:
        manager = _registered_manager(tmp_path)
        oldest = manager.create_session()
        oldest.set_pinned(True)
        manager.create_session()
        manager.create_session()

        assert manager.resolve_session_name("3") == oldest.info.name
    finally:
        update_global_settings(old_settings)
        reset_session_manager()


def test_resolve_session_name_strips_user_input(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    first = manager.create_session()
    second = manager.create_session()

    assert manager.resolve_session_name("  ") is None
    assert manager.resolve_session_name(" 1 ") == second.info.name
    assert manager.resolve_session_name(f" {first.info.name} ") == first.info.name


def test_delete_session_rejects_path_like_name(tmp_path) -> None:
    home = tmp_path / ".fast-agent"
    manager = SessionManager(
        cwd=tmp_path,
        home_override=home,
        respect_env_override=False,
    )
    sibling_dir = home / "agent-cards"
    sibling_dir.mkdir(parents=True)
    (sibling_dir / "support.md").write_text("---\ntype: agent\n---\n", encoding="utf-8")

    assert manager.delete_session("../agent-cards") is False
    assert sibling_dir.is_dir()
    assert (sibling_dir / "support.md").exists()


def test_get_and_load_session_reject_path_like_name(tmp_path) -> None:
    home = tmp_path / ".fast-agent"
    manager = SessionManager(
        cwd=tmp_path,
        home_override=home,
        respect_env_override=False,
    )
    source = manager.create_session()
    outside_dir = home / "outside-session"
    outside_dir.mkdir()
    shutil.copy2(source.directory / "session.json", outside_dir / "session.json")

    assert manager.get_session("../outside-session") is None
    assert manager.load_session("../outside-session") is None
    assert outside_dir.is_dir()


def test_create_and_delete_session_with_id_share_path_like_id_rules(tmp_path) -> None:
    home = tmp_path / ".fast-agent"
    manager = SessionManager(
        cwd=tmp_path,
        home_override=home,
        respect_env_override=False,
    )

    session = manager.create_session_with_id("../agent-cards")

    assert session.info.name != "../agent-cards"
    assert pathlib.Path(session.info.name).name == session.info.name
    assert manager.delete_session("../agent-cards") is False
    assert (home / "sessions" / session.info.name).is_dir()


def test_load_session_is_read_only_and_does_not_change_latest(tmp_path) -> None:
    old_settings = get_settings()
    home = tmp_path / "env"
    override = old_settings.model_copy(update={"home": str(home)})
    update_global_settings(override)
    reset_session_manager()

    try:
        manager = _registered_manager(tmp_path)
        older = manager.create_session()
        newer = manager.create_session()

        base_time = datetime(2026, 4, 15, 12, 0, 0)
        older.info.last_activity = base_time
        older._save_metadata()
        newer.info.last_activity = base_time + timedelta(minutes=1)
        newer._save_metadata()

        loaded = manager.load_session(older.info.name)
        assert loaded is not None

        latest = manager.load_latest_session()
        assert latest is not None
        assert latest.info.name == newer.info.name
        assert loaded.info.last_activity == base_time
    finally:
        update_global_settings(old_settings)
        reset_session_manager()


@pytest.mark.asyncio
async def test_second_manager_resume_is_busy_until_owner_releases(tmp_path) -> None:
    home = tmp_path / ".fast-agent"
    owner = SessionManager(
        cwd=tmp_path,
        home_override=home,
        respect_env_override=False,
        surface="test-owner",
    )
    session = owner.create_session_with_id("shared-session")
    saved = _Agent(
        name="foo",
        instruction="Stored prompt",
        history=[_message("user", "hello"), _message("assistant", "done")],
    )
    await session.save_history(cast("AgentProtocol", saved))

    contender = SessionManager(
        cwd=tmp_path,
        home_override=home,
        respect_env_override=False,
        surface="test-contender",
    )
    runtime = _Agent(name="foo", instruction="Runtime prompt")
    with pytest.raises(SessionBusyError) as exc_info:
        await contender.resume_session_agents_async(
            {"foo": cast("AgentProtocol", runtime)},
            session.info.name,
            fallback_agent_name="foo",
        )

    error = exc_info.value
    assert error.owner is not None
    assert error.owner.pid > 0
    assert error.owner.host
    assert error.owner.surface == "test-owner"
    assert "fast-agent session fork shared-session" in str(error)
    assert not (session.directory / ".session.lock").exists()
    assert list((home / "sessions" / ".locks").glob("*.owner.lock"))

    owner.close()
    resumed = await contender.resume_session_agents_async(
        {"foo": cast("AgentProtocol", runtime)},
        session.info.name,
        fallback_agent_name="foo",
    )
    assert resumed is not None
    assert _message_texts(runtime) == ["hello", "done"]
    contender.close()


def test_owner_lease_releases_when_process_exits(tmp_path) -> None:
    home = tmp_path / ".fast-agent"
    script = f"""
import time
from pathlib import Path
from fast_agent.session import SessionManager

manager = SessionManager(
    cwd=Path({str(tmp_path)!r}),
    home_override=Path({str(home)!r}),
    respect_env_override=False,
    surface="child-process",
)
manager.create_session_with_id("crash-owner")
print("ready", flush=True)
time.sleep(60)
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "ready"

    contender = SessionManager(
        cwd=tmp_path,
        home_override=home,
        respect_env_override=False,
        surface="contender",
    )
    try:
        with pytest.raises(SessionBusyError):
            contender.load_session("crash-owner")
        process.terminate()
        process.wait(timeout=10)
        assert contender.load_session("crash-owner") is not None
    finally:
        contender.close()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


@pytest.mark.asyncio
async def test_checkpoint_contention_fails_without_blocking(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session_with_id("checkpoint-owner")
    second_view = manager.get_session(session.info.name)
    assert second_view is not None
    agent = _Agent(
        name="foo",
        instruction="Stored prompt",
        history=[_message("user", "hello")],
    )

    with manager._locks.checkpoint(session.info.name):
        with pytest.raises(SessionCheckpointBusyError):
            await second_view.save_history(cast("AgentProtocol", agent))

    manager.close()


@pytest.mark.asyncio
async def test_fork_named_busy_session_uses_committed_checkpoint(tmp_path) -> None:
    home = tmp_path / ".fast-agent"
    owner = SessionManager(
        cwd=tmp_path,
        home_override=home,
        respect_env_override=False,
        surface="owner",
    )
    source = owner.create_session_with_id("busy-source")
    saved = _Agent(
        name="foo",
        instruction="Stored prompt",
        history=[_message("user", "checkpoint"), _message("assistant", "committed")],
    )
    await source.save_history(cast("AgentProtocol", saved))

    forker = SessionManager(
        cwd=tmp_path,
        home_override=home,
        respect_env_override=False,
        surface="maintenance",
    )
    forked = forker.fork_session(source.info.name, title="Safe fork")

    assert forked is not None
    assert forker.owns_session(forked.info.name)
    assert owner.owns_session(source.info.name)
    snapshot = forked.load_snapshot()
    assert snapshot.continuation.lineage.forked_from == source.info.name
    assert snapshot.metadata.title == "Safe fork"
    history_file = snapshot.continuation.agents["foo"].history_file
    assert history_file is not None
    assert json.loads((forked.directory / history_file).read_text(encoding="utf-8"))

    owner.close()
    forker.close()


def test_delete_and_prune_skip_owner_busy_session(tmp_path) -> None:
    home = tmp_path / ".fast-agent"
    owner = SessionManager(
        cwd=tmp_path,
        home_override=home,
        respect_env_override=False,
        surface="owner",
    )
    session = owner.create_session_with_id("busy-empty")
    maintenance = SessionManager(
        cwd=tmp_path,
        home_override=home,
        respect_env_override=False,
        surface="maintenance",
    )

    delete_result = maintenance.delete_session_result(session.info.name)
    prune_result = maintenance.prune_empty_sessions_result()

    assert delete_result.status == "busy"
    assert delete_result.owner is not None
    assert prune_result.removed == 0
    assert [result.session_id for result in prune_result.busy] == [session.info.name]
    assert session.directory.exists()

    owner.close()
    assert maintenance.delete_session(session.info.name)


@pytest.mark.asyncio
async def test_resume_latest_skips_sessions_owned_by_another_manager(tmp_path) -> None:
    from types import SimpleNamespace

    from fast_agent.cli.runtime.harness_startup import resolve_harness_resume_session_id

    home = tmp_path / ".fast-agent"
    owner = SessionManager(
        cwd=tmp_path, home_override=home, respect_env_override=False, surface="owner"
    )
    agent = _Agent(
        name="foo",
        instruction="Stored prompt",
        history=[_message("user", "hello"), _message("assistant", "done")],
    )
    for session_id in ("idle", "busy"):
        session = owner.create_session_with_id(session_id)
        await session.save_history(cast("AgentProtocol", agent))
    owner.release_session("idle")

    contender = SessionManager(
        cwd=tmp_path, home_override=home, respect_env_override=False, surface="contender"
    )
    request = cast("AgentRunRequest", SimpleNamespace(resume="latest"))

    assert [info.name for info in contender.list_sessions()] == ["busy", "idle"]
    assert resolve_harness_resume_session_id(request, contender) == "idle"
    latest = contender.load_latest_session(require_content=True)
    assert latest is not None and latest.info.name == "idle"

    owner.close()
    contender.close()
    assert resolve_harness_resume_session_id(request, contender) == "busy"


def test_owned_session_delete_removes_directory_and_releases_lease(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session_with_id("owned-delete")

    session.delete()

    assert not session.directory.exists()
    assert not manager.owns_session(session.info.name)


def test_multi_session_manager_retains_each_acp_owner(tmp_path) -> None:
    home = tmp_path / ".fast-agent"
    acp_manager = SessionManager(
        cwd=tmp_path,
        home_override=home,
        respect_env_override=False,
        surface="acp",
        retain_multiple=True,
    )
    first = acp_manager.create_session_with_id("acp-one")
    second = acp_manager.create_session_with_id("acp-two")
    contender = SessionManager(
        cwd=tmp_path,
        home_override=home,
        respect_env_override=False,
        surface="contender",
    )

    assert acp_manager.owns_session(first.info.name)
    assert acp_manager.owns_session(second.info.name)
    with pytest.raises(SessionBusyError):
        contender.load_session(first.info.name)
    with pytest.raises(SessionBusyError):
        contender.load_session(second.info.name)

    acp_manager.close()
    assert contender.load_session(first.info.name) is not None
    assert contender.load_session(second.info.name) is not None
    contender.close()


def test_list_sessions_normalizes_timezone_aware_timestamps(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    older = manager.create_session()
    newer = manager.create_session()

    older_payload = json.loads((older.directory / "session.json").read_text(encoding="utf-8"))
    older_payload["created_at"] = "2026-04-22T21:00:41.016804"
    older_payload["last_activity"] = "2026-04-22T21:00:41.016804"
    (older.directory / "session.json").write_text(
        json.dumps(older_payload, indent=2),
        encoding="utf-8",
    )

    newer_payload = json.loads((newer.directory / "session.json").read_text(encoding="utf-8"))
    newer_payload["created_at"] = "2026-04-22T21:01:41.016804Z"
    newer_payload["last_activity"] = "2026-04-22T21:01:41.016804Z"
    (newer.directory / "session.json").write_text(
        json.dumps(newer_payload, indent=2),
        encoding="utf-8",
    )

    sessions = manager.list_sessions()

    assert [session.name for session in sessions] == [newer.info.name, older.info.name]
    assert sessions[0].created_at.tzinfo is None
    assert sessions[0].last_activity.tzinfo is None


@pytest.mark.asyncio
async def test_resume_session_agents_uses_hydrator_active_agent_and_prompt_restore(
    tmp_path,
) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()

    saved_foo = _Agent(
        name="foo",
        instruction="Stored foo prompt",
        history=[_message("user", "hello foo"), _message("assistant", "done foo")],
    )
    saved_bar = _Agent(
        name="bar",
        instruction="Stored bar prompt",
        history=[_message("user", "hello bar"), _message("assistant", "done bar")],
    )

    await session.save_history(
        cast("AgentProtocol", saved_foo),
        agent_registry={
            "foo": cast("AgentProtocol", saved_foo),
            "bar": cast("AgentProtocol", saved_bar),
        },
    )
    await session.save_history(
        cast("AgentProtocol", saved_bar),
        agent_registry={
            "foo": cast("AgentProtocol", saved_foo),
            "bar": cast("AgentProtocol", saved_bar),
        },
    )

    runtime_foo = _Agent(name="foo", instruction="Changed foo prompt")
    runtime_bar = _Agent(name="bar", instruction="Changed bar prompt")

    result = await manager.resume_session_agents_async(
        {
            "foo": cast("AgentProtocol", runtime_foo),
            "bar": cast("AgentProtocol", runtime_bar),
        },
        session.info.name,
        fallback_agent_name="foo",
    )

    assert result is not None
    assert set(result.loaded) == {"foo", "bar"}
    assert result.active_agent == "bar"
    assert result.warnings == []
    assert runtime_foo.instruction == "Stored foo prompt"
    assert runtime_bar.instruction == "Stored bar prompt"
    assert _message_texts(runtime_foo) == ["hello foo", "done foo"]
    assert _message_texts(runtime_bar) == ["hello bar", "done bar"]


@pytest.mark.asyncio
async def test_resume_session_agents_without_id_skips_latest_empty_session(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    previous = manager.create_session()
    saved = _Agent(
        name="foo",
        instruction="Stored prompt",
        history=[_message("user", "hello"), _message("assistant", "done")],
    )
    await previous.save_history(cast("AgentProtocol", saved))

    empty = manager.create_session()
    assert manager.list_sessions()[0].name == empty.info.name

    runtime = _Agent(name="foo", instruction="Runtime prompt")
    result = await manager.resume_session_agents_async(
        {"foo": cast("AgentProtocol", runtime)},
        None,
        fallback_agent_name="foo",
    )

    assert result is not None
    assert result.session.info.name == previous.info.name
    assert _message_texts(runtime) == ["hello", "done"]
    assert not empty.directory.exists()


def test_empty_sessions_are_hidden_and_pruned_but_titled_sessions_remain(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    abandoned = manager.create_session()
    titled = manager.create_session()
    titled.info.metadata["title"] = "Keep me"
    titled._save_metadata()
    manager.set_current_session(titled)

    assert [info.name for info in manager.list_sessions(include_empty=False)] == [titled.info.name]
    assert manager.prune_empty_sessions() == 1
    assert not abandoned.directory.exists()
    assert titled.directory.exists()


def test_child_sessions_are_nested_discoverable_and_do_not_change_current_session(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    parent = manager.create_session()
    child = manager.create_child_session(
        parent,
        SessionChildLinkSnapshot(
            parent_session_id=parent.info.name,
            parent_agent_name="parent",
            parent_tool_call_id="tool-123",
        ),
    )

    assert manager.current_session is parent
    assert child.directory == parent.directory / "children" / child.info.name
    assert [info.name for info in manager.list_sessions()] == [parent.info.name]
    assert parent.has_persisted_content()

    children = manager.list_child_sessions(parent)

    assert [session.info.name for session in children] == [child.info.name]
    snapshot = load_session_snapshot(json.loads((child.directory / "session.json").read_text()))
    assert snapshot.execution.resumable is False
    assert snapshot.execution.child_link is not None
    assert snapshot.execution.child_link.parent_tool_call_id == "tool-123"
    assert snapshot.execution.status == "running"
    assert snapshot.execution.started_at is not None
    assert snapshot.execution.completed_at is None


def test_root_session_list_excludes_child_linked_snapshots(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    parent = manager.create_session()
    parent.set_title("Parent")
    child = manager.create_child_session(
        parent,
        SessionChildLinkSnapshot(
            parent_session_id=parent.info.name,
            parent_agent_name="parent",
            parent_tool_call_id="tool-123",
        ),
    )
    (child.directory / "history_subagent.json").write_text("[]")
    non_resumable_root = manager.create_session()
    non_resumable_root.set_title("Non-resumable root")
    root_metadata = non_resumable_root.directory / "session.json"
    root_snapshot = json.loads(root_metadata.read_text())
    root_snapshot["execution"]["resumable"] = False
    root_metadata.write_text(json.dumps(root_snapshot))

    child.directory.rename(manager.base_dir / child.info.name)

    expected = {parent.info.name, non_resumable_root.info.name}
    assert {info.name for info in manager.list_sessions()} == expected
    assert {info.name for info in manager.list_sessions(include_empty=False)} == expected


def test_child_subagent_aliases_are_numbered_per_parent_session(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    parent = manager.create_session()
    link = SessionChildLinkSnapshot(
        parent_session_id=parent.info.name,
        parent_agent_name="parent",
    )

    first = manager.create_child_session(
        parent,
        link,
        alias_slug="investigate_item",
        label="Investigate item",
        task_preview="Investigate item",
    )
    second = manager.create_child_session(
        parent,
        link,
        alias_slug="review_api",
        label="Review API",
        task_preview="Review API",
    )

    first_run = subagent_run_from_session(parent, first)
    second_run = subagent_run_from_session(parent, second)
    assert first_run is not None
    assert second_run is not None
    assert (first_run.alias, first_run.ordinal) == ("01_investigate_item", 1)
    assert (second_run.alias, second_run.ordinal) == ("02_review_api", 2)


def test_resume_session_includes_hydrator_warnings_in_notices(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    payload = {
        "schema_version": 8,
        "session_id": session.info.name,
        "created_at": session.info.created_at.isoformat(),
        "last_activity": session.info.last_activity.isoformat(),
        "metadata": {},
        "continuation": {
            "active_agent": "missing",
            "cwd": None,
            "lineage": {},
            "agents": {
                "foo": {
                    "history_file": "missing.json",
                    "resolved_prompt": "Stored foo prompt",
                    "card_provenance": [],
                    "attachment_refs": [],
                    "model_overlay_refs": [],
                }
            },
        },
        "analysis": {},
    }
    (session.directory / "session.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    runtime_foo = _Agent(name="foo", instruction="Runtime foo prompt")
    resumed = manager.resume_session(cast("AgentProtocol", runtime_foo), session.info.name)

    assert resumed is not None
    _resumed_session, history_path, notices = resumed
    assert history_path is None
    assert runtime_foo.instruction == "Stored foo prompt"
    assert any("Persisted active agent 'missing'" in notice for notice in notices)
    assert any("Persisted history file 'missing.json' is missing" in notice for notice in notices)


@pytest.mark.asyncio
async def test_fork_current_session_clones_typed_snapshot_state(tmp_path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    source = manager.create_session(metadata={"acp_session_id": "acp-123"})

    saved_foo = _Agent(
        name="foo",
        instruction="Stored foo prompt",
        history=[_message("user", "hello foo"), _message("assistant", "done foo")],
    )
    saved_bar = _Agent(
        name="bar",
        instruction="Stored bar prompt",
        history=[_message("user", "hello bar"), _message("assistant", "done bar")],
    )

    await source.save_history(
        cast("AgentProtocol", saved_foo),
        agent_registry={
            "foo": cast("AgentProtocol", saved_foo),
            "bar": cast("AgentProtocol", saved_bar),
        },
    )
    await source.save_history(
        cast("AgentProtocol", saved_bar),
        agent_registry={
            "foo": cast("AgentProtocol", saved_foo),
            "bar": cast("AgentProtocol", saved_bar),
        },
    )

    forked = manager.fork_current_session(title="Forked title")

    assert forked is not None
    assert forked.info.name != source.info.name

    forked_snapshot = load_session_snapshot(
        json.loads((forked.directory / "session.json").read_text(encoding="utf-8"))
    )

    assert forked_snapshot.session_id == forked.info.name
    assert forked_snapshot.metadata.title == "Forked title"
    assert forked_snapshot.continuation.active_agent == "bar"
    assert forked_snapshot.continuation.lineage.forked_from == source.info.name
    assert forked_snapshot.continuation.lineage.acp_session_id is None
    assert set(forked_snapshot.continuation.agents) == {"foo", "bar"}
    assert forked_snapshot.continuation.agents["foo"].resolved_prompt == "Stored foo prompt"
    assert forked_snapshot.continuation.agents["bar"].resolved_prompt == "Stored bar prompt"

    foo_history = forked_snapshot.continuation.agents["foo"].history_file
    bar_history = forked_snapshot.continuation.agents["bar"].history_file
    assert foo_history is not None
    assert bar_history is not None
    assert (forked.directory / foo_history).exists()
    assert (forked.directory / bar_history).exists()


def test_session_info_dict_round_trip() -> None:
    from fast_agent.session.session_manager import SessionInfo

    info = SessionInfo(
        name="2601010101-abc123",
        created_at=datetime(2026, 1, 1, 1, 1, 1),
        last_activity=datetime(2026, 1, 1, 2, 2, 2),
        history_files=["history_dev.json"],
        metadata={"title": "Round trip", "agent_name": "dev"},
    )

    assert SessionInfo.from_dict(info.to_dict()) == info


def test_session_info_from_dict_loads_current_snapshot(tmp_path: pathlib.Path) -> None:
    from fast_agent.session.session_manager import SessionInfo

    manager = _registered_manager(tmp_path)
    session = manager.create_session(metadata={"title": "Snapshot round trip"})
    snapshot_data = json.loads((session.directory / "session.json").read_text(encoding="utf-8"))

    loaded = SessionInfo.from_dict(snapshot_data)
    assert loaded.name == session.info.name
    assert loaded.metadata.get("title") == "Snapshot round trip"


def test_get_session_rejects_unversioned_session_json(tmp_path: pathlib.Path) -> None:
    from fast_agent.session.session_manager import SessionInfo

    manager = _registered_manager(tmp_path)
    session = manager.create_session()
    assert manager.get_session(session.info.name) is not None
    legacy = SessionInfo(
        name=session.info.name,
        created_at=session.info.created_at,
        last_activity=session.info.last_activity,
    ).to_dict()
    (session.directory / "session.json").write_text(json.dumps(legacy), encoding="utf-8")

    assert manager.get_session(session.info.name) is None
