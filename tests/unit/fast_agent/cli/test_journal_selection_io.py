"""Unit contracts for v9 exact-ID resolution I/O and one-snapshot latest preview."""

from __future__ import annotations

import os
from contextlib import closing
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from fast_agent.cli.runtime import harness_startup as hs
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.journal import application, checkpoint, local
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.snapshot import SessionChildLinkSnapshot
from fast_agent.types import LlmStopReason
from tests.support.journal import scripted_agent

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(os.name != "posix", reason="v9 session journal requires POSIX")
_XDG = "HOME XDG_STATE_HOME XDG_CACHE_HOME XDG_DATA_HOME XDG_CONFIG_HOME XDG_RUNTIME_DIR".split()


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    ws, home = tmp_path / "ws", tmp_path / "home" / ".fast-agent"
    ws.mkdir(mode=0o700)
    home.mkdir(mode=0o700, parents=True)
    for key in _XDG:
        (p := tmp_path / key.lower()).mkdir(mode=0o700, exist_ok=True)
        monkeypatch.setenv(key, str(p))
    monkeypatch.setenv("FAST_AGENT_HOME", str(home))
    monkeypatch.setenv("FAST_AGENT_DISABLE_PROGRAM_STATUS", "1")
    monkeypatch.delenv("FAST_AGENT_SESSION_FORMAT", raising=False)
    return ws, home


def _mgr(ws: Path, home: Path) -> SessionManager:
    return SessionManager(cwd=ws, home_override=home, respect_env_override=False)


async def _save(mgr: SessionManager, sid: str | None, agents: dict[str, list]) -> str:
    s = mgr.create_session_with_id(sid, metadata_id_key=None) if sid else mgr.create_session()
    for name, msgs in agents.items():
        async with scripted_agent(name=name, enabled=False) as (agent, _):
            agent.load_message_history(msgs)
            assert await s.save_history(agent, checkpoint=True)
    out = s.session_id
    await s.close_cleanly()
    return out


@pytest.mark.asyncio
async def test_exact_v9_id_avoids_scan_and_preserves_aliases_and_protections(
    env: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, home = env
    (other_ws := tmp_path / "other").mkdir(mode=0o700)
    reply = [Prompt.user("hi"), Prompt.assistant("ok", stop_reason=LlmStopReason.END_TURN)]

    with closing(_mgr(ws, home)) as mgr:
        generated = [await _save(mgr, None, {"main": reply}) for _ in range(4)]
        named = await _save(mgr, "2601021200-abc123", {"main": reply})
        suffix_exact = await _save(mgr, "abc123", {"main": reply})
        acp_exact = await _save(mgr, "acp-exact", {"main": reply})
        for sid, alias in (("2601021200-xyz789", "acp-42"), ("2601021200-col999", "acp-exact")):
            s = mgr.create_session_with_id(sid, metadata_id_key=None)
            s.patch_snapshot(
                lambda sn, a=alias: setattr(sn.continuation.lineage, "acp_session_id", a)
            )
            await s.close_cleanly()
        child = mgr.create_session_with_id("child-top", metadata_id_key=None)
        link = SessionChildLinkSnapshot(
            parent_session_id=generated[0], parent_agent_name="main", tool_name="hc"
        )
        child.patch_snapshot(lambda sn: setattr(sn.execution, "child_link", link))
        await child.close_cleanly()

    with closing(_mgr(other_ws, home)) as other_mgr:
        other_id = await _save(other_mgr, None, {"main": reply})

    base = home / "sessions-v9"
    (base / "sym-alias").symlink_to(base / generated[0])
    (base / "bad-dir").mkdir(mode=0o700)
    (base / "bad-dir" / "session.json").write_text("{corrupt", encoding="utf-8")

    with closing(_mgr(ws, home)) as reader:
        inspect_profile = Mock(wraps=application.inspect_profile)
        monkeypatch.setattr(application, "inspect_profile", inspect_profile)
        exact = [
            generated[2],
            named,
            suffix_exact,
            acp_exact,
            "child-top",
            "sym-alias",
            "bad-dir",
            other_id,
        ]
        assert [reader.resolve_session_name(t) for t in exact] == exact
        inspect_profile.assert_not_called()
        assert reader.read_session("sym-alias") is None
        assert reader.read_session(f"../sessions-v9/{generated[0]}") is None
        with pytest.raises(Conflict):
            reader.read_session(other_id)
        assert reader.resolve_session_name("a" * 300) == "a" * 300
        assert reader.resolve_session_name("1") == acp_exact
        assert reader.resolve_session_name(generated[0].rsplit("-", 1)[1][:9]) == generated[0]
        assert reader.resolve_session_name("xyz789") == "2601021200-xyz789"
        assert reader.resolve_session_name("acp-42") == "2601021200-xyz789"


@pytest.mark.asyncio
async def test_multi_agent_v9_preview_uses_only_selected_chunks(
    env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, home = env
    reply = [Prompt.user("g"), Prompt.assistant("ok", stop_reason=LlmStopReason.END_TURN)]
    with closing(_mgr(ws, home)) as mgr:
        multi = await _save(
            mgr, None, {"a": [Prompt.user("a")], "b": [Prompt.user("b")], "c": reply}
        )
        none_id = await _save(mgr, None, {"a1": [Prompt.user("1")], "a2": [Prompt.user("2")]})
        empty_id = await _save(mgr, None, {})

        recover = Mock(wraps=local.recover)
        monkeypatch.setattr(local, "recover", recover)
        for sid, expected in ((multi, True), (none_id, False), (empty_id, False)):
            stored = mgr.read_session(sid)
            assert stored is not None
            recover.reset_mock()
            assert hs._session_has_assistant_preview(stored) is expected
            recover.assert_not_called()
        selected = hs.latest_resumable_session(mgr)
        assert selected is not None and selected.session_id == multi
        recover.assert_not_called()
        session = mgr.load_session(multi)
        assert session is not None
        recover.assert_called_once()
        await session.close_cleanly()


@pytest.mark.asyncio
@pytest.mark.parametrize("miss", ["missing", "wrong-key", "stale", "damaged", "oversized"])
async def test_preview_index_misses_recover_once(
    env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, miss: str
) -> None:
    ws, home = env
    with closing(_mgr(ws, home)) as mgr:
        sid = await _save(mgr, None, {"a": [Prompt.user("a")], "b": [Prompt.user("b")]})
        index = mgr.base_dir / sid / checkpoint.ACTIVE
        data = index.read_bytes()
        expected = False
        if miss == "missing":
            index.unlink()
        elif miss == "wrong-key":
            monkeypatch.setenv("XDG_STATE_HOME", str(ws / "other-state"))
        elif miss == "damaged":
            index.write_bytes(bytes(32) + data[32:])
        elif miss == "oversized":
            monkeypatch.setattr(checkpoint, "MAX_ACTIVE_BYTES", 1)
        else:
            session = mgr.load_session(sid)
            assert session is not None
            async with scripted_agent(name="b", enabled=False) as (agent, _):
                agent.load_message_history(
                    [
                        Prompt.user("b"),
                        Prompt.assistant("reply", stop_reason=LlmStopReason.END_TURN),
                    ]
                )
                assert await session.save_history(agent, checkpoint=True)
            await session.close_cleanly()
            index.write_bytes(data)
            expected = True

        stored = mgr.read_session(sid)
        assert stored is not None
        recover = Mock(wraps=local.recover)
        monkeypatch.setattr(local, "recover", recover)
        assert hs._session_has_assistant_preview(stored) is expected
        recover.assert_called_once()


@pytest.mark.asyncio
async def test_active_index_cannot_excuse_corrupt_history(env: tuple[Path, Path]) -> None:
    ws, home = env
    with closing(_mgr(ws, home)) as mgr:
        sid = await _save(mgr, None, {"a": [Prompt.user("a")]})
        stored = mgr.read_session(sid)
        assert stored is not None
        saved = application.read_snapshot(stored.directory)
        chunk = saved.view.root("a").messages[0]
        (stored.directory / "objects" / chunk.digest).write_bytes(b"bad")
        with pytest.raises(local.CorruptJournal):
            hs._session_has_assistant_preview(stored)
        with pytest.raises(local.CorruptJournal):
            mgr.load_session(sid)
