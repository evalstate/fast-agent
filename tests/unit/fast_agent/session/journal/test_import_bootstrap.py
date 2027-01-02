"""Legacy routes are optional bootstrap hints, not an application profile."""

from __future__ import annotations

import json
import os
import shutil
from typing import TYPE_CHECKING

import pytest

from fast_agent.cli.runtime.harness_startup import snapshot_model_spec
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_serialization import to_json_bytes
from fast_agent.session.journal import application, local
from fast_agent.session.journal.conversation import read_revision
from fast_agent.session.journal.host import JournalHost
from fast_agent.session.journal.migrate import import_session
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.snapshot import SessionAgentSnapshot

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.session.snapshot import SessionSnapshot

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal"),
]
_LEGACY = "2601010000-aBc123"


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


def _legacy(home: Path, **agent: object) -> Path:
    path = home / "sessions" / _LEGACY
    path.mkdir(parents=True)
    metadata = {
        "schema_version": 8,
        "session_id": _LEGACY,
        "created_at": "2026-01-01T00:00:00Z",
        "last_activity": "2026-01-02T00:00:00Z",
        "metadata": {"extras": {"private": "discard-me"}},
        "execution": {"terminal_attachment": {"terminal_id": "discard-me"}},
        "continuation": {
            "active_agent": "other",
            "lineage": {"acp_session_id": "discard-me"},
            "agents": {
                "other": {"model_spec": "discard-me"},
                "dev": {
                    "history_file": "history_dev.json",
                    "ptc_store_file": "ptc_store_dev.json",
                    **agent,
                },
            },
        },
    }
    (path / "session.json").write_text(json.dumps(metadata))
    (path / "history_dev.json").write_bytes(to_json_bytes([Prompt.user("selected")]))
    (path / "ptc_store_dev.json").write_text('{"version":1,"values":{"counter":42}}')
    return path


async def test_regular_resume_uses_selected_route_only_until_first_profile(tmp_path: Path) -> None:
    home = tmp_path / "home"
    source = _legacy(
        home,
        provider="codexresponses",
        model="gpt-6.2-sol",
        model_spec=(
            "sol?reasoning=high&service_tier=fast&profile=discard-me&web_search=on"
            "&ptc=off&base_url=https://discard-me.invalid&api_key=discard-me"
        ),
        ptc_enabled=True,
        shell_enabled=True,
        image_gen="discard-me",
        resolved_prompt="discard-me",
        card_provenance=[{"ref": "discard-me"}],
        attachment_refs=[{"ref": "discard-me"}],
        http_mcp_servers=[{"name": "remote", "url": "https://discard-me.invalid"}],
        event_subscriptions=[{"server": "remote", "name": "discard-me"}],
        request_settings={"max_tokens": 12},
    )
    sid = await import_session(home, _LEGACY, workspace=tmp_path, name="dev")
    shutil.rmtree(source)

    # The dedicated host still uses its own model and can read this journal.
    host = JournalHost(home, tmp_path, "passthrough")
    target = host.read(sid)
    assert target.messages() == [Prompt.user("selected")]
    store = read_revision(target.snapshot, tmp_path, "dev", target.cursor.tip).sandbox.store
    assert store is not None and await store.functions()["load"]("counter") == 42
    path = home / "sessions-v9" / sid
    assert all(b"discard-me" not in p.read_bytes() for p in path.rglob("*") if p.is_file())
    replay = local.recover(path, use_checkpoint=False)
    expected = SessionAgentSnapshot(
        journal=True,
        provider="codexresponses",
        model="gpt-6.2-sol",
        model_spec="sol?reasoning=high&service_tier=fast",
        ptc_enabled=True,
    )
    assert application.profile(replay).continuation.agents == {"dev": expected}

    manager = SessionManager(cwd=tmp_path, home_override=home, session_format=9)
    try:
        stored = manager.read_session(sid)
        assert stored is not None and stored.snapshot.continuation.active_agent == "dev"
        assert snapshot_model_spec(stored.snapshot) == expected.model_spec
        session = manager.load_session(sid, expected_instance=stored.instance)
        assert session is not None and session.snapshot.continuation.agents["dev"] == expected

        def change_route(snapshot: SessionSnapshot) -> None:
            snapshot.continuation.agents["dev"] = SessionAgentSnapshot(
                journal=True, model_spec="passthrough", ptc_enabled=False
            )

        session.patch_snapshot(change_route)
    finally:
        manager.close()
    current = application.read_profile(path, workspace=tmp_path)
    assert snapshot_model_spec(current) == "passthrough"
    assert current.continuation.agents["dev"].ptc_enabled is False
    assert not host.list_sessions().sessions


@pytest.mark.parametrize(
    ("fields", "route"),
    [
        ({"model_spec": "passthrough"}, "passthrough"),
        ({"provider": "responses", "model": "gpt-5.4"}, "responses.gpt-5.4"),
        (
            {"model_spec": "hf.org/model:backend?reasoning=off"},
            "hf.org/model:backend?reasoning=off",
        ),
        (
            {"model_spec": "sol?reasoning=discard-me&verbosity=high&x_search=true"},
            "sol?verbosity=high",
        ),
        (
            {"model_spec": "sol?context_window=256ki&compact_at=80%25"},
            "sol?context_window=256ki&compact_at=80%25",
        ),
        (
            {"model_spec": "sol?context_window=64k&compact_at=0.75&compaction=native"},
            "sol?context_window=64k&compact_at=0.75",
        ),
        (
            {"model_spec": "sol?context_window=999&compact_at=125%&reasoning=high"},
            "sol?reasoning=high",
        ),
        (
            {"model_spec": "sol?context_window=discard-me&compact_at=40%26api_key%3Ddiscard-me"},
            "sol",
        ),
        ({"model_spec": "https://discard-me.invalid/model"}, None),
        ({"model": "passthrough,discard-me"}, None),
        ({"model_spec": "passthrough,discard-me", "model": "otherwise-valid"}, None),
        ({"model_spec": "$system.discard-me"}, None),
        ({"model_spec": "passthrough\ndiscard-me"}, None),
        ({"model": "ok", "provider": "https://discard-me.invalid"}, None),
        (
            {
                "model": "remote",
                "model_spec": "alias",
                "model_overlay_refs": [
                    {"ref": "<model-url>", "endpoint_url": "https://discard-me.invalid"}
                ],
            },
            None,
        ),
    ],
)
async def test_bootstrap_cannot_introduce_connections_or_fanout(
    tmp_path: Path, fields: dict[str, object], route: str | None
) -> None:
    _legacy(tmp_path, ptc_enabled=False, **fields)
    sid = await import_session(tmp_path, _LEGACY, workspace=tmp_path, name="dev")
    snapshot = application.read_profile(tmp_path / "sessions-v9" / sid)
    assert snapshot_model_spec(snapshot) == route
    assert snapshot.continuation.agents["dev"].ptc_enabled is False
    assert "discard-me" not in snapshot.model_dump_json()


@pytest.mark.parametrize("explicit_home", [True, False])
async def test_no_bootstrap_for_source_home_or_missing_legacy_settings(
    tmp_path: Path, explicit_home: bool
) -> None:
    fields = (
        {"model_spec": "sol?context_window=64k&compact_at=0.75", "ptc_enabled": True}
        if explicit_home
        else {}
    )
    _legacy(tmp_path, **fields)
    sid = await import_session(
        tmp_path,
        _LEGACY,
        workspace=tmp_path,
        name="dev",
        source_home=tmp_path if explicit_home else None,
    )
    target = JournalHost(tmp_path, tmp_path, "passthrough").read(sid)
    source = target.history.source
    assert source is not None and b"bootstrap" not in source.encoded()
    assert application.profile(target.snapshot).continuation.agents == {
        "dev": SessionAgentSnapshot(journal=True)
    }
