"""A discovery probe reuses validated metadata, but an owned load rechecks its pin."""

from __future__ import annotations

import os
from collections import Counter
from contextlib import closing
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest

from fast_agent.cli.runtime import harness_startup
from fast_agent.session.journal import local
from fast_agent.session.session_manager import SessionManager

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.cli.runtime.run_request import AgentRunRequest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="v9 requires local POSIX storage")

SESSION_ID = "b123fa01234567981234567812345678"


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "fixture-home"
    home.mkdir(mode=0o700)
    for key in (
        "HOME",
        "XDG_STATE_HOME",
        "XDG_CACHE_HOME",
        "XDG_DATA_HOME",
        "XDG_CONFIG_HOME",
        "XDG_RUNTIME_DIR",
    ):
        path = tmp_path / key.lower()
        path.mkdir(mode=0o700)
        monkeypatch.setenv(key, str(path))
    monkeypatch.setenv("FAST_AGENT_DISABLE_PROGRAM_STATUS", "1")
    with closing(
        SessionManager(
            cwd=tmp_path, home_override=home, respect_env_override=False, session_format=9
        )
    ) as mgr:
        yield mgr


@pytest.mark.asyncio
async def test_filtered_discovery_reads_empty_profiles_once_but_checks_disk_content(
    manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    for sid, file in (
        ("empty", None),
        ("with-history", "history_agent.json"),
        ("with-trajectory", "trajectories/example.json"),
        ("with-child", "children/child/session.json"),
    ):
        session = manager.create_session_with_id(sid, metadata_id_key=None)
        await session.close_cleanly()
        if file is not None:
            sidecar = session.directory / file
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            sidecar.touch()

    (corrupt := manager.base_dir / "corrupt").mkdir(mode=0o700)
    (corrupt / "session.json").write_text("{corrupt", encoding="utf-8")
    read_manifest = Mock(wraps=local.read_manifest)
    monkeypatch.setattr(local, "read_manifest", read_manifest)

    found = manager.list_sessions(include_empty=False)
    assert {item.session_id for item in found} == {"with-history", "with-trajectory", "with-child"}
    assert Counter(call.args[1] for call in read_manifest.call_args_list) == {
        "empty": 1,
        "with-history": 1,
        "with-trajectory": 1,
        "with-child": 1,
        "corrupt": 1,
    }

    # Discovery does not memoize emptiness across calls.
    (manager.base_dir / "empty" / "history_main.json").touch()
    assert {"empty", "with-history", "with-trajectory", "with-child"} == {
        item.session_id for item in manager.list_sessions(include_empty=False)
    }


@pytest.mark.asyncio
async def test_cli_selectors_use_the_observed_profile_and_pins_still_revalidate(
    manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = manager.create_session_with_id(SESSION_ID, metadata_id_key=None)
    session.set_title("Original")
    session.patch_snapshot(
        lambda value: setattr(value.continuation.lineage, "acp_session_id", "saved-acp")
    )
    await session.close_cleanly()

    read_manifest = Mock(wraps=local.read_manifest)
    monkeypatch.setattr(local, "read_manifest", read_manifest)

    for selector in ("1", "jb123fa", "saved-acp", SESSION_ID):
        request = cast("AgentRunRequest", Mock(resume=selector, resume_instance=None))
        read_manifest.reset_mock()
        stored = harness_startup._resolve_harness_resume_session(request, manager)
        assert stored is not None
        assert stored.snapshot.display_title == "Original"
        assert stored.session_id == SESSION_ID
        assert stored.instance is not None
        assert [call.args[1] for call in read_manifest.call_args_list] == [SESSION_ID]

    pinned = harness_startup._bind_harness_resume_session(request, manager, stored)
    assert pinned is not None and pinned.instance is not None
    assert manager.delete_session(SESSION_ID)
    replacement = manager.create_session_with_id(SESSION_ID, metadata_id_key=None)
    replacement.set_title("Replacement")
    await replacement.close_cleanly()

    assert harness_startup._resolve_harness_resume_session(request, manager) is None
    assert manager.load_session(SESSION_ID, expected_instance=pinned.instance) is None
    fresh = cast("AgentRunRequest", Mock(resume="jb123fa", resume_instance=None))
    selected = harness_startup._resolve_harness_resume_session(fresh, manager)
    assert selected is not None and selected.instance != pinned.instance
    assert selected.snapshot.display_title == "Replacement"
