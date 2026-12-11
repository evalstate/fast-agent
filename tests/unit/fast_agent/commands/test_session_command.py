from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from typer.testing import CliRunner

from fast_agent.cli.commands import session as session_command
from fast_agent.commands.context import CommandContext
from fast_agent.commands.handlers import sessions as sessions_handlers
from fast_agent.session import SessionManager


def test_prune_empty_removes_only_disposable_sessions(tmp_path: Path) -> None:
    home = tmp_path / ".fast-agent"
    manager = SessionManager(home_override=home, respect_env_override=False)
    empty = manager.create_session()
    titled = manager.create_session(metadata={"title": "Keep me"})
    pinned = manager.create_session()
    pinned.set_pinned(True)
    content = manager.create_session()
    (content.directory / "history_agent.json").write_text("[]", encoding="utf-8")

    result = CliRunner().invoke(
        session_command.app,
        ["prune", "--empty"],
        obj={"home": home},
    )

    assert result.exit_code == 0
    assert result.output == "Removed 1 empty session.\n"
    assert not empty.directory.exists()
    assert titled.directory.exists()
    assert pinned.directory.exists()
    assert content.directory.exists()
    manager.close()


def test_prune_requires_explicit_mode() -> None:
    result = CliRunner().invoke(session_command.app, ["prune"])

    assert result.exit_code == 2
    assert "Specify what to prune with --empty." in result.output


def test_fork_named_active_session_from_cli(tmp_path: Path) -> None:
    home = tmp_path / ".fast-agent"
    owner = SessionManager(home_override=home, respect_env_override=False, surface="owner")
    source = owner.create_session_with_id("active-source", metadata={"title": "Source"})

    result = CliRunner().invoke(
        session_command.app,
        ["fork", source.session_id, "--title", "Maintenance copy"],
        obj={"home": home},
    )

    assert result.exit_code == 0
    assert f"Forked session {source.session_id} as " in result.output
    forked = [
        stored
        for stored in owner.list_sessions()
        if stored.snapshot.continuation.lineage.forked_from == source.session_id
    ]
    assert len(forked) == 1
    assert forked[0].snapshot.metadata.title == "Maintenance copy"
    assert owner.owns_session(source.session_id)
    owner.close()


class _DummyProvider:
    def _agent(self, name: str) -> Any:
        raise KeyError(name)

    def agent_names(self) -> list[str]:
        return []

    async def list_prompts(self, namespace: str | None, agent_name: str | None = None) -> Any:
        return {}


class _DummyIO:
    async def emit(self, message: Any) -> None:
        return None

    async def prompt_text(
        self,
        prompt: str,
        *,
        default: str | None = None,
        allow_empty: bool = True,
    ) -> str | None:
        return default

    async def prompt_selection(
        self,
        prompt: str,
        *,
        options: Any,
        allow_cancel: bool = False,
        default: str | None = None,
    ) -> str | None:
        return default

    async def prompt_argument(
        self,
        arg_name: str,
        *,
        description: str | None = None,
        required: bool = True,
    ) -> str | None:
        return None

    async def display_history_turn(
        self,
        agent_name: str,
        turn: Any,
        *,
        turn_index: int | None = None,
        total_turns: int | None = None,
    ) -> None:
        return None

    async def display_history_overview(
        self,
        agent_name: str,
        history: Any,
        usage: Any = None,
    ) -> None:
        return None

    async def display_usage_report(self, agents: Any) -> None:
        return None

    async def display_system_prompt(
        self,
        agent_name: str,
        system_prompt: str,
        *,
        server_count: int = 0,
    ) -> None:
        return None


def _command_ctx(manager: SessionManager) -> CommandContext:
    return CommandContext(
        agent_provider=cast("Any", _DummyProvider()),
        current_agent_name="main",
        io=cast("Any", _DummyIO()),
        session_manager=manager,
    )


@pytest.mark.asyncio
async def test_title_session_preserves_current_leases_and_lineage_for_retained_owned_target(
    tmp_path: Path,
) -> None:
    home = tmp_path / ".fast-agent"
    manager = SessionManager(
        home_override=home,
        respect_env_override=False,
        retain_multiple=True,
    )
    try:
        session_b = manager.create_session(metadata={"title": "Original B"})
        session_a = manager.create_session(metadata={"title": "Current A"})
        assert manager.current_session is session_a
        assert session_b.snapshot.continuation.lineage.acp_session_id is None

        outcome = await sessions_handlers.handle_title_session(
            _command_ctx(manager),
            title="Renamed B",
            session_id=session_b.session_id,
        )

        assert any("Session title set: Renamed B" in str(m.text) for m in outcome.messages)
        assert manager.current_session is session_a
        assert manager.owns_session(session_a.session_id)
        assert manager.owns_session(session_b.session_id)
        assert session_b.snapshot.metadata.title == "Renamed B"
        assert session_b.snapshot.continuation.lineage.acp_session_id is None
        reloaded = manager.read_session(session_b.session_id)
        assert reloaded is not None
        assert reloaded.snapshot.metadata.title == "Renamed B"
        assert reloaded.snapshot.continuation.lineage.acp_session_id is None
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_title_session_patches_unowned_target_without_acquiring_lease_or_switching_current(
    tmp_path: Path,
) -> None:
    home = tmp_path / ".fast-agent"
    seed = SessionManager(home_override=home, respect_env_override=False)
    session_b = seed.create_session(metadata={"title": "Unowned B"})
    b_id = session_b.session_id
    seed.close()

    manager = SessionManager(home_override=home, respect_env_override=False)
    try:
        session_a = manager.create_session(metadata={"title": "Current A"})
        assert manager.current_session is session_a
        assert not manager.owns_session(b_id)

        outcome = await sessions_handlers.handle_title_session(
            _command_ctx(manager),
            title="Patched B",
            session_id=b_id,
        )

        assert any("Session title set: Patched B" in str(m.text) for m in outcome.messages)
        assert manager.current_session is session_a
        assert manager.owns_session(session_a.session_id)
        assert not manager.owns_session(b_id)
        reloaded = manager.read_session(b_id)
        assert reloaded is not None
        assert reloaded.snapshot.metadata.title == "Patched B"
        assert reloaded.snapshot.continuation.lineage.acp_session_id is None
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_title_session_handles_second_manager_owned_target_cleanly(
    tmp_path: Path,
) -> None:
    home = tmp_path / ".fast-agent"
    other_owner = SessionManager(
        home_override=home,
        respect_env_override=False,
        surface="other",
    )
    manager = SessionManager(
        home_override=home,
        respect_env_override=False,
        surface="caller",
    )
    try:
        session_b = other_owner.create_session(metadata={"title": "Busy B"})
        session_a = manager.create_session(metadata={"title": "Current A"})
        assert manager.current_session is session_a

        outcome = await sessions_handlers.handle_title_session(
            _command_ctx(manager),
            title="Should Not Overwrite",
            session_id=session_b.session_id,
        )

        assert len(outcome.messages) == 1
        assert outcome.messages[0].channel == "warning"
        assert manager.current_session is session_a
        assert manager.owns_session(session_a.session_id)
        assert not manager.owns_session(session_b.session_id)
        reloaded = manager.read_session(session_b.session_id)
        assert reloaded is not None
        assert reloaded.snapshot.metadata.title == "Busy B"
        assert reloaded.snapshot.continuation.lineage.acp_session_id is None
    finally:
        manager.close()
        other_owner.close()


@pytest.mark.asyncio
async def test_pin_session_owned_and_unowned_have_identical_metadata_and_last_activity_semantics(
    tmp_path: Path,
) -> None:
    home_owned = tmp_path / "owned" / ".fast-agent"
    home_unowned = tmp_path / "unowned" / ".fast-agent"
    old_ts = datetime.now(UTC) - timedelta(hours=2)

    owned_manager = SessionManager(home_override=home_owned, respect_env_override=False)
    unowned_seed = SessionManager(home_override=home_unowned, respect_env_override=False)
    unowned_manager = SessionManager(home_override=home_unowned, respect_env_override=False)
    try:
        owned_session = owned_manager.create_session()
        owned_session.patch_snapshot(lambda snap: setattr(snap, "last_activity", old_ts))

        unowned_session = unowned_seed.create_session()
        unowned_id = unowned_session.session_id
        unowned_session.patch_snapshot(lambda snap: setattr(snap, "last_activity", old_ts))
        unowned_seed.close()

        owned_outcome = await sessions_handlers.handle_pin_session(
            _command_ctx(owned_manager),
            title="Release Notes",
        )
        unowned_outcome = await sessions_handlers.handle_pin_session(
            _command_ctx(unowned_manager),
            title="Release Notes",
        )

        assert any("Pinned session: Release Notes" in str(m.text) for m in owned_outcome.messages)
        assert any("Pinned session: Release Notes" in str(m.text) for m in unowned_outcome.messages)

        owned_stored = owned_manager.read_session(owned_session.session_id)
        unowned_stored = unowned_manager.read_session(unowned_id)
        assert owned_stored is not None
        assert unowned_stored is not None

        assert owned_stored.snapshot.metadata.title == "Release Notes"
        assert unowned_stored.snapshot.metadata.title == "Release Notes"
        assert owned_stored.snapshot.metadata.pinned is True
        assert unowned_stored.snapshot.metadata.pinned is True
        assert owned_stored.snapshot.last_activity > old_ts
        assert unowned_stored.snapshot.last_activity > old_ts
        assert not unowned_manager.owns_session(unowned_id)
    finally:
        owned_manager.close()
        unowned_manager.close()
        unowned_seed.close()
