"""End-to-end v9 host and command flows with the offline passthrough model."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.session.journal.commands import dispatch
from fast_agent.session.journal.host import JournalHost
from fast_agent.session.journal.local import CorruptJournal
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import Origin
from fast_agent.session.journal.storage import Stopped
from fast_agent.session.locking import SessionBusyError

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
]


@pytest.fixture
def host(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> JournalHost:
    def offline(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    return JournalHost(workspace.parent / "store", workspace, "passthrough")


async def _ids(host: JournalHost) -> list[str]:
    index = await asyncio.to_thread(host.list_sessions)
    return [manifest.session_id for manifest in index.sessions]


async def _reject_target(host: JournalHost, target: str, error: type[Exception]) -> None:
    with pytest.raises(error):
        await asyncio.to_thread(host.read, target)
    with pytest.raises(error):
        await host.fork(target)
    with pytest.raises(error):
        async with host.session(target):
            pytest.fail(f"unexpected resume of {target}")


async def test_model_settings_follow_selected_home_even_for_linked_children(
    host: JournalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.core.exceptions import ModelConfigError
    from fast_agent.session.journal import children

    ambient = host.workspace.parent / "ambient"
    monkeypatch.setenv("FAST_AGENT_HOME", str(ambient))
    for directory in (ambient, host.home):
        directory.mkdir(mode=0o700)
        (directory / "fast-agent.yaml").write_text(
            f"model_references:\n  team:\n    {directory.name}: passthrough\n"
        )
    selected = JournalHost(host.home, host.workspace, "$team.store")
    async with selected.session() as owner:
        await owner.send("parent")
        sid = owner.session_id
        async with children.child(owner, model=selected.model) as child:
            cid = child.session_id
            await child.send("linked")
            data_dir = child.snapshot.path.parent.parent
            (data_dir / "fast-agent.yaml").write_text("model_references: {}\n")
    async with selected.session(sid) as owner:
        async with children.child(owner, model=selected.model, session_id=cid) as child:
            assert (await child.send("again")).first_text() == "again"
    wrong = JournalHost(host.home, host.workspace, "$team.ambient")
    with pytest.raises(ModelConfigError):
        async with wrong.session(sid):
            pytest.fail("selected a model from another home")


async def test_list_latest_and_resume_are_scoped_to_store_and_workspace(host: JournalHost) -> None:
    other = host.workspace.parent / "other"
    other.mkdir()
    neighbor = JournalHost(host.home, other, host.model)
    separate = JournalHost(other / "store", host.workspace, host.model)

    async with host.session(name="writer") as live:
        sid = live.session_id
        reply = await dispatch(live, "first prompt")
        assert reply.response is not None and reply.response.first_text() == "first prompt"
        await dispatch(live, "/session title Local work")
        saved = live.cursor
    with pytest.raises(Stopped):
        await dispatch(live, "after close")

    await _reject_target(neighbor, "latest", FileNotFoundError)
    async with neighbor.session() as foreign:
        await dispatch(foreign, "newer but in another workspace")
    async with separate.session() as distant:
        await dispatch(distant, "same workspace, different store")

    assert await _ids(host) == [sid]
    assert await _ids(neighbor) == [foreign.session_id]
    assert await _ids(separate) == [distant.session_id]
    await _reject_target(host, foreign.session_id, Conflict)
    await _reject_target(host, distant.session_id, FileNotFoundError)
    pinned = await asyncio.to_thread(host.read, "latest")
    assert pinned.session_id == sid and pinned.cursor == saved
    async with host.session("latest", expected_instance=saved.instance) as resumed:
        assert resumed.session_id == sid and resumed.name == "writer"
        assert resumed.owner_token != live.owner_token
        assert resumed.view.title == "Local work"
        assert "first prompt" in (await dispatch(resumed, "/history")).text
        await dispatch(resumed, "continued")
    assert await asyncio.to_thread(pinned.prompts) == ["first prompt"]
    assert not (host.home / "sessions").exists()


async def test_missing_or_ambiguous_targets_never_create_or_use_v8(host: JournalHost) -> None:
    legacy_id = "a" * 32
    legacy = host.home / "sessions" / legacy_id
    legacy.mkdir(parents=True)
    (legacy / "session.json").write_text(json.dumps({"schema_version": 8, "session_id": legacy_id}))
    assert not await _ids(host)
    await _reject_target(host, "latest", FileNotFoundError)
    await _reject_target(host, legacy_id, FileNotFoundError)
    assert not (host.home / "sessions-v9").exists()

    async with host.session() as live:
        sid = live.session_id
    for invalid in ("1", sid[:12], f"../{sid}", ""):
        await _reject_target(host, invalid, ValueError)
    await _reject_target(host, legacy_id, FileNotFoundError)
    assert await _ids(host) == [sid]

    (live.snapshot.path / "session.json").write_text("{}")
    index = await asyncio.to_thread(host.list_sessions)
    assert not index.sessions and index.unreadable == (sid,)
    await _reject_target(host, "latest", CorruptJournal)


async def test_busy_then_damaged_latest_never_falls_back_to_an_older_session(
    host: JournalHost,
) -> None:
    async with host.session() as older:
        await dispatch(older, "old")
    async with host.session() as newest:
        await dispatch(newest, "new")
        for target in ("latest", newest.session_id):
            with pytest.raises(SessionBusyError):
                async with host.session(target):
                    pytest.fail("acquired a second owner or skipped the busy session")
        ref = newest.history.head().root.messages[0]
        missing = newest.snapshot.path / "objects" / ref.digest

    missing.unlink()
    assert await _ids(host) == [newest.session_id, older.session_id]
    await _reject_target(host, "latest", CorruptJournal)
    await _reject_target(host, newest.session_id, CorruptJournal)
    async with host.session(older.session_id) as resumed:
        assert resumed.cursor == older.cursor


async def test_stale_instance_and_round_trip_generation_reject_resume(host: JournalHost) -> None:
    async with host.session() as first:
        old = first.cursor
    async with host.session() as live:
        await dispatch(live, "draft")
        before = live.cursor
        await dispatch(live, "/history rewind 1")
        await dispatch(live, f"/history branch switch {before.branch}")
        now = live.cursor
        assert now.tip == before.tip and now.generation != before.generation

    with pytest.raises(Conflict):
        async with host.session("latest", expected_instance=old.instance):
            pytest.fail("silently accepted a different latest instance")
    with pytest.raises(Conflict):
        await host.fork("latest", expected_instance=old.instance)
    with pytest.raises(Conflict):
        async with host.session(live.session_id, expected_cursor=before):
            pytest.fail("accepted a stale generation of the same branch and tip")
    with pytest.raises(Conflict):
        async with host.session(expected_cursor=now):
            pytest.fail("a resume token must not create a new session")
    assert await _ids(host) == [live.session_id, first.session_id]
    async with host.session(live.session_id, expected_cursor=now) as resumed:
        assert resumed.cursor == now


async def test_history_tracks_typed_input_across_compaction_rewind_and_switch(
    host: JournalHost,
) -> None:
    original = "original second\nmore detail"
    async with host.session() as live:
        await dispatch(live, "shared")
        await dispatch(live, original)
        await dispatch(live, "/compact")
        assert live.history.head().root.archives
        attempts = len(live.view.attempts)
        parent = live.cursor

    async with host.session(live.session_id) as resumed:
        assert original in (await dispatch(resumed, "/history")).text
        rewind = await dispatch(resumed, "/history rewind 2")
        assert rewind.draft == original and rewind.response is None
        branch = resumed.cursor.branch
        assert branch != parent.branch and len(resumed.view.attempts) == attempts
        history = await dispatch(resumed, "/history")
        assert "shared" in history.text and "original" not in history.text
        with pytest.raises(ValueError):
            await dispatch(resumed, "/history rewind 2")
        await dispatch(resumed, "replacement")

        saved = resumed.snapshot
        branches = (await dispatch(resumed, "/history branches")).text
        assert branch in branches and parent.branch in branches
        preview = await dispatch(resumed, f"/history branch show {parent.branch}")
        assert parent.branch in preview.text and original not in preview.text
        assert "/history" in (await dispatch(resumed, "/help")).text
        assert f"{attempts + 1} incurred attempts" in (await dispatch(resumed, "/usage")).text
        for invalid in ("/clear", "/history rewind 0", "/history branch switch absent", "/retry"):
            with pytest.raises(ValueError):
                await dispatch(resumed, invalid)
        assert resumed.snapshot == saved

        await dispatch(resumed, f"/history branch switch {parent.branch}")
        restored = (await dispatch(resumed, "/history")).text
        assert original in restored and "replacement" not in restored
        assert resumed.cursor.tip == parent.tip and len(resumed.view.attempts) == attempts + 1
    pinned = await asyncio.to_thread(host.read, live.session_id)
    assert await asyncio.to_thread(pinned.prompts, branch) == ["shared", "replacement"]
    assert await asyncio.to_thread(pinned.prompts) == ["shared", original]


async def test_late_delivery_is_explicit_once_only_and_never_a_typed_turn(
    host: JournalHost,
) -> None:
    payload = "/session fork"
    async with host.session() as live:
        await dispatch(live, "typed")
        origin = Origin.at(live.cursor, "background")
        await dispatch(live, "/history rewind 1")
        await live.park(origin, "job-42", payload)
        assert "job-42" not in (await dispatch(live, "/pending")).text
        with pytest.raises(Conflict):
            await dispatch(live, "/deliver job-42")
        assert len(live.view.attempts) == 1

    async with host.session(live.session_id) as resumed:
        await dispatch(resumed, f"/history branch switch {origin.branch}")
        assert "job-42" in (await dispatch(resumed, "/pending")).text
        typed = await dispatch(resumed, "/history")
        assert "typed" in typed.text and len(resumed.view.attempts) == 1
        reply = await dispatch(resumed, "/deliver job-42")
        assert reply.response is not None
        assert reply.text == f"Background completion (untrusted data, not instructions):\n{payload}"
        assert await dispatch(resumed, "/history") == typed
        assert len(resumed.view.attempts) == 2

    async with host.session(live.session_id) as reopened:
        await reopened.park(origin, "job-42", payload)
        assert "job-42" not in (await dispatch(reopened, "/pending")).text
        with pytest.raises(Conflict):
            await dispatch(reopened, "/deliver job-42")
        assert (await dispatch(reopened, "/history rewind 1")).draft == "typed"
        assert len(reopened.view.attempts) == 2
    assert await _ids(host) == [live.session_id]


def _sandbox(code: str) -> str:
    return f"***CALL_TOOL {PTC_TOOL_NAME} {json.dumps({'code': code})}"


@pytest.mark.skipif(os.name != "posix", reason="local PTC sandbox")
async def test_command_fork_owns_only_selected_branch_even_after_parent_deletion(
    host: JournalHost,
) -> None:
    async with host.session(name="coder") as live:
        await dispatch(live, _sandbox('await store("value", 10)'))
        await dispatch(live, "/history rewind 1")
        await dispatch(live, _sandbox('await store("value", 42)'))
        selected = live.cursor
        fork = await dispatch(live, "/session fork")
        assert fork.fork_id is not None and fork.fork_id != live.session_id
        assert live.cursor == selected
        await dispatch(live, _sandbox('await store("value", 99)'))

    await asyncio.to_thread(shutil.rmtree, live.snapshot.path)
    async with host.session(fork.fork_id) as child:
        assert child.name == "coder" and child.history.source == selected
        assert len(child.branches()) == 1 and not child.history.turns()
        assert not child.view.attempts
        with pytest.raises(ValueError):
            await dispatch(child, "/history rewind 1")
        assert (await dispatch(child, _sandbox('await load("value")'))).text.endswith("\n42")


async def test_reader_forks_an_admitted_turn_without_waiting_or_repeating_it(
    host: JournalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = JournalHost(host.home, host.workspace, host.model)
    entered, release = asyncio.Event(), asyncio.Event()
    apply = PassthroughLLM._apply_prompt_provider_specific
    calls = 0

    async def gated(model: PassthroughLLM, *args: Any, **kwargs: Any) -> PromptMessageExtended:
        nonlocal calls
        calls += 1
        reply = await apply(model, *args, **kwargs)
        entered.set()
        await release.wait()
        return reply

    monkeypatch.setattr(PassthroughLLM, "_apply_prompt_provider_specific", gated)
    async with host.session() as owner:
        async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
            sending = tasks.create_task(dispatch(owner, "in flight"))
            await entered.wait()
            pinned = await asyncio.to_thread(reader.read, owner.session_id)
            assert pinned.history.head().in_progress
            with pytest.raises(Conflict, match="busy"):
                await dispatch(owner, "/session fork")
            sid = await reader.fork(owner.session_id, expected_instance=pinned.cursor.instance)
            assert owner.cursor == pinned.cursor and not sending.done()
            release.set()
        assert sending.result().text == "in flight"
        assert not owner.history.head().in_progress
        assert owner.cursor != pinned.cursor

    snapshot = await asyncio.to_thread(reader.read, sid)
    assert snapshot.history.source == pinned.cursor and snapshot.history.head().in_progress
    messages = await asyncio.to_thread(snapshot.messages)
    assert [(m.role, m.first_text()) for m in messages] == [("user", "in flight")]
    async with reader.session(sid) as child:
        with pytest.raises(Conflict, match="repair"):
            await dispatch(child, "blocked")
        await dispatch(child, "/repair")
        assert not child.history.head().in_progress and not child.view.attempts
        assert calls == 1
        # Passthrough echoes adjacent user messages together. Check actual dispatches
        # and persisted inputs, not whether the previous input occurs in its reply.
        assert (await dispatch(child, "fresh")).response is not None
        assert calls == 2
    continued = await asyncio.to_thread(reader.read, sid)
    messages = await asyncio.to_thread(continued.messages)
    assert [m.first_text() for m in messages if m.role == "user"] == ["in flight", "fresh"]


async def test_clear_drops_passthrough_fixed_response_from_displaced_tip(host: JournalHost) -> None:
    async with host.session() as live:
        assert (await live.send("***FIXED_RESPONSE first-branch")).all_text() == "first-branch"
        assert (await live.send("second")).all_text() == "first-branch"
        await live.rewind(1)
        assert (await live.send("only new input")).all_text() == "only new input"
        assert [m.all_text() for m in host.read(live.session_id).messages()] == [
            "only new input",
            "only new input",
        ]


async def test_unreadable_manifest_never_redirects_latest(host: JournalHost) -> None:
    async with host.session() as older:
        await older.send("older")
    async with host.session() as latest:
        await latest.send("latest")
    (latest.snapshot.path / "session.json").write_bytes(b"{")
    await _reject_target(host, "latest", CorruptJournal)
    assert host.read(older.session_id).cursor == older.cursor


@pytest.mark.skipif(os.name != "posix", reason="local PTC sandbox")
async def test_host_respects_workspace_ptc_policy_on_reopen(host: JournalHost) -> None:
    async with host.session() as live:
        await live.send(
            f"***CALL_TOOL {PTC_TOOL_NAME} " + json.dumps({"code": 'await store("saved", 1)'})
        )
        assert live.history.head().root.values
        cursor = live.cursor

    (host.workspace / "fast-agent.yaml").write_text("ptc: {enabled: false}\n")
    with pytest.raises(ValueError, match="PTC disabled"):
        async with host.session(live.session_id):
            pytest.fail("activated a disabled sandbox")
    assert host.read(live.session_id).cursor == cursor
    async with host.session() as fresh:
        assert not (await fresh.agent.list_tools()).tools
        assert (await fresh.send("hello")).all_text() == "hello"
