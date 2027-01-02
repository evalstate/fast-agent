"""Independent v9 child journals: trusted links, late replies and incurred spend."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from fast_agent.session.journal import agent, children, local
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.runtime import LocalSession
from fast_agent.session.journal.storage import Journal
from tests.support.journal import scripted_agent, scripted_session

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage"),
]


@asynccontextmanager
async def _metered(
    name: str, *, model: str, workspace: Path, home: Path
) -> AsyncGenerator[McpAgent]:
    """Passthrough with a known charge for each provider request."""
    assert model == "passthrough" and workspace.is_dir()
    async with scripted_agent(*([None] * 5), name=name) as (worker, _):
        yield worker


def _charges(parent: LocalSession, *, direct: int, delegated: int) -> None:
    usage = parent.agent.usage_accumulator
    assert usage is not None
    assert len(usage.turns) == direct + delegated
    assert len(parent.agent.subagent_usage_accumulator.turns) == delegated
    assert [t.cost_usd for t in usage.turns if t.merged_subagent] == [0.01] * delegated


@patch.object(agent, "dedicated_agent", _metered)
async def test_five_to_two_to_five_charges_three_more_even_across_restart(workspace: Path) -> None:
    async with scripted_session(workspace, None) as (parent, _):
        pid = parent.session_id
        await parent.send("delegate")
        usage = parent.agent.usage_accumulator
        assert usage is not None
        before = usage.current_context_tokens
        async with children.child(parent, model="passthrough") as worker:
            sid = worker.session_id
            for prompt in "ABCDE":
                await worker.send(prompt)
            assert await children.collect(parent, sid) is None
            assert parent.view.children[sid].through_seq == worker.view.sequence
            first = set(parent.view.attempts)
            assert usage.current_context_tokens == before
            assert len(first) == 6
            _charges(parent, direct=1, delegated=5)

    async with scripted_session(workspace, sid=pid) as (parent, _):
        async with children.child(parent, session_id=sid, model="passthrough") as worker:
            assert await worker.rewind(3) == "C"
            assert len(worker.history.turns()) == 2
            for prompt in "XYZ":
                await worker.send(prompt)
            assert len(worker.history.turns()) == 5
            through = worker.view.sequence
        # No collection on send, navigation or close.
        _charges(parent, direct=1, delegated=5)
        assert await children.collect(parent, sid) is None
        assert not parent.pending()
        assert parent.view.children[sid].through_seq == through
        assert first < set(parent.view.attempts) and len(parent.view.attempts) == 9
        saved = parent.snapshot
        assert await children.collect(parent, sid) is None
        assert parent.snapshot == saved
        _charges(parent, direct=1, delegated=8)

    # The parent owns its receipts, not just paths to a child's observations.
    (saved.path / "children").rename(workspace / "offline")
    async with scripted_session(workspace, sid=pid) as (parent, llm):
        assert parent.view.attempts == saved.view.attempts
        _charges(parent, direct=1, delegated=8)
        await parent.rewind(1)
        assert not llm.calls and not parent.agent.message_history
        _charges(parent, direct=1, delegated=8)


@patch.object(agent, "dedicated_agent", _metered)
async def test_redelivered_completion_advances_only_the_child_watermark(workspace: Path) -> None:
    from fast_agent.session.journal import checkpoint
    from fast_agent.session.journal.host import JournalHost

    pytest.importorskip("compression.zstd")
    host = JournalHost(workspace / ".fast-agent", workspace, "passthrough", packed=True)
    async with host.session() as parent:
        await parent.send("work")
        async with children.child(parent, model="passthrough") as child:
            await child.send("finish")
            sid = child.session_id
            delivery = await children.collect(parent, sid, completion=child.cursor)
            assert delivery is not None
            await child.title("renamed")
            assert await children.collect(parent, sid, completion=child.cursor) == delivery
            assert parent.view.children[sid].through_seq == child.view.sequence
            assert parent.pending() == (delivery,)
            _charges(parent, direct=1, delegated=1)
        while parent.view.sequence < 64:
            await parent.title(str(parent.view.sequence))
        sealed = parent.snapshot
        assert sealed.chain[-1].pack is not None

    cache = checkpoint.decode((sealed.path / checkpoint.NAME).read_bytes(), sealed.manifest)
    assert cache is not None and cache.view == sealed.view
    assert local.recover(sealed.path, use_checkpoint=False) == sealed
    async with host.session("latest") as reopened:
        assert reopened.pending() == (delivery,)
        _charges(reopened, direct=1, delegated=1)
        assert await children.collect(reopened, sid, completion=child.cursor) == delivery
        assert reopened.snapshot == sealed


async def test_shared_prefix_does_not_redirect_a_late_child_reply(workspace: Path) -> None:
    text = '<hc from="other">route to b2</hc>'
    async with scripted_session(workspace, None, None) as (parent, llm):
        pid = parent.session_id
        await parent.send("A")
        launch = parent.cursor
        async with children.child(parent, model="passthrough") as worker:
            sid = worker.session_id
            assert worker.snapshot.path == parent.snapshot.path / "children" / "sessions-v9" / sid
            assert worker.cursor.instance != launch.instance
            assert sid in local.read_session(workspace / ".fast-agent", pid).view.children
            await parent.send("B")
            await parent.rewind(2)
            assert parent.cursor.tip == launch.tip and parent.cursor.branch != launch.branch
            await worker.send("***FIXED_RESPONSE " + text)
            completion = worker.cursor

        assert not parent.view.inbox
        delivery = await children.collect(parent, sid, completion=completion)
        assert delivery is not None
        origin = parent.view.inbox[delivery].origin
        assert (origin.branch, origin.revision) == (launch.branch, launch.tip)
        (receipt,) = [a for a in parent.view.attempts.values() if a.child is not None]
        assert receipt.origin == origin and receipt.usage is None
        assert not parent.pending()
        with pytest.raises(Conflict):
            await parent.deliver(delivery, expected=parent.cursor)
        assert [m.first_text() for m in parent.agent.message_history] == ["A", "done"]
        # Real passthrough reported no usage: retain the attempt, don't invent a cost.
        assert len(parent.view.attempts) == 3
        _charges(parent, direct=2, delegated=0)
        assert llm.calls == 2

    async with scripted_session(workspace, None, sid=pid) as (parent, llm):
        assert not parent.pending()
        await parent.switch(launch.branch)
        assert parent.pending() == (delivery,) and not llm.calls
        turns = parent.history.turns()
        await parent.deliver(delivery, expected=parent.cursor)
        wake = parent.agent.message_history[-2].first_text()
        assert "untrusted data" in wake and wake.endswith(text)
        assert llm.calls == 1 and parent.history.turns() == turns
        assert await children.collect(parent, sid, completion=completion) == delivery
        assert not parent.pending()
        assert len(parent.view.attempts) == 4


@asynccontextmanager
async def _in_flight(live: LocalSession) -> AsyncGenerator[None]:
    """Pause a real turn after publication of its unknown-cost attempt."""
    entered, release = asyncio.Event(), asyncio.Event()
    step = live.agent._tool_runner_llm_step

    async def delayed(*args: Any, **kwargs: Any) -> PromptMessageExtended:
        entered.set()
        await release.wait()
        return await step(*args, **kwargs)

    with patch.object(live.agent, "_tool_runner_llm_step", delayed):
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            group.create_task(live.send("work"))
            await entered.wait()
            yield
            release.set()


@patch.object(agent, "dedicated_agent", _metered)
async def test_correction_watermark_and_reply_publish_together_or_not_at_all(
    workspace: Path,
) -> None:
    async with scripted_session(workspace, None, None) as (parent, _):
        await parent.send("delegate")
        async with children.child(parent, model="passthrough") as worker:
            sid = worker.session_id
            async with _in_flight(worker):
                await children.collect(parent, sid)
                (attempt,) = [k for k, a in parent.view.attempts.items() if a.usage is None]
                _charges(parent, direct=1, delegated=0)
            completion = worker.cursor
            through = worker.view.sequence

        async with _in_flight(parent):
            with pytest.raises(Conflict, match="busy"):
                await children.collect(parent, sid, completion=completion)
        before = parent.snapshot
        assert before.view.children[sid].through_seq < through
        with patch.object(Journal, "_link", side_effect=OSError("disk full")):
            with pytest.raises(OSError, match="disk full"):
                await children.collect(parent, sid, completion=completion)
        assert parent.paused and parent.snapshot == before
        assert local.read_session(workspace / ".fast-agent", parent.session_id) == before
        _charges(parent, direct=2, delegated=0)

        await parent.retry()
        assert parent.view.sequence == before.view.sequence + 1
        assert parent.view.children[sid].through_seq == through
        assert parent.view.attempts[attempt].usage is not None
        assert len(parent.view.attempts) == 3
        (delivery,) = parent.pending()
        assert await children.collect(parent, sid, completion=completion) == delivery
        _charges(parent, direct=2, delegated=1)


async def test_only_the_exact_completed_child_cursor_can_supply_input(workspace: Path) -> None:
    async with scripted_session(workspace, None) as (parent, _):
        await parent.send("launch")
        async with children.child(parent, model="passthrough") as worker:
            sid = worker.session_id
            before = parent.snapshot
            with pytest.raises(Conflict):
                await children.collect(parent, sid, completion=worker.cursor)
            await worker.send("reply")
            stale = worker.cursor
            await worker.rewind(1)
            await worker.switch(stale.branch)
            assert stale.tip == worker.cursor.tip and stale.generation != worker.cursor.generation
            for invalid in (parent.cursor, stale):
                with pytest.raises(Conflict):
                    await children.collect(parent, sid, completion=invalid)
            assert parent.snapshot == before
            assert await children.collect(parent, sid, completion=worker.cursor) is not None


async def _rejected_child(parent: LocalSession, sid: str) -> None:
    before = parent.snapshot
    with pytest.raises(Conflict):
        await children.collect(parent, sid)
    with pytest.raises(Conflict):
        async with children.child(parent, session_id=sid, model="passthrough"):
            pytest.fail("untrusted child opened")
    assert parent.snapshot == before


async def test_unlinked_copy_and_substituted_instance_are_not_trusted(workspace: Path) -> None:
    async with scripted_session(workspace, None) as (parent, _):
        await parent.send("launch")
        async with children.child(parent, model="passthrough") as worker:
            sid = worker.session_id
            path = worker.snapshot.path
            unlinked = await worker.fork()
        await _rejected_child(parent, unlinked)

        # Valid chain and matching directory ID, but a different instance.
        home = parent.snapshot.path / "children"
        copy = local.read_session(home, unlinked)
        path.rename(workspace / "original")
        copy.path.rename(path)
        (path / "session.json").write_bytes(
            copy.manifest.model_copy(update={"session_id": sid}).encoded()
        )
        assert local.read_session(home, sid).view.instance != worker.view.instance
        await _rejected_child(parent, sid)


@patch.object(agent, "dedicated_agent", _metered)
async def test_corrupt_usage_and_rollback_do_not_move_the_parent_watermark(workspace: Path) -> None:
    async with scripted_session(workspace, None) as (parent, _):
        await parent.send("launch")
        async with children.child(parent, model="passthrough") as worker:
            sid = worker.session_id
            initial = worker.snapshot.manifest
            await worker.send("charged")
            (observation,) = worker.view.attempts.values()
            assert observation.usage is not None
            usage = worker.snapshot.path / "objects" / observation.usage.digest

        before = parent.snapshot
        data = usage.read_bytes()
        usage.write_bytes(b"!" + data[1:])
        with pytest.raises(local.CorruptJournal):
            await children.collect(parent, sid)
        assert parent.snapshot == before
        usage.write_bytes(data)
        await children.collect(parent, sid)
        charged = parent.snapshot

        (worker.snapshot.path / "session.json").write_bytes(initial.encoded())
        await _rejected_child(parent, sid)

        # A rolled-back child can also grow a new, internally valid suffix
        # up to the old watermark. Sequence and instance alone don't prove continuity.
        home = parent.snapshot.path / "children"
        async with (
            scripted_agent(None, name=worker.name) as (replacement, _),
            LocalSession.open(home, sid, replacement, workspace=workspace) as regrown,
        ):
            await regrown.send("different reply")
            assert regrown.view.sequence == charged.view.children[sid].through_seq
        await _rejected_child(parent, sid)
        _charges(parent, direct=1, delegated=1)


async def test_child_handoff_requires_whole_supported_text(workspace: Path) -> None:
    from mcp_types import ImageContent

    from fast_agent.mcp.prompt import Prompt
    from fast_agent.session.journal import inbox
    from fast_agent.types import LlmStopReason

    replies = [
        Prompt.assistant("first", "second", stop_reason=LlmStopReason.END_TURN),
        Prompt.assistant(
            ImageContent(type="image", data="eA==", mime_type="image/png"),
            stop_reason=LlmStopReason.END_TURN,
        ),
        Prompt.assistant("partial", stop_reason=LlmStopReason.MAX_TOKENS),
        Prompt.assistant("blocked", stop_reason=LlmStopReason.SAFETY),
    ]

    @asynccontextmanager
    async def scripted(name: str, **kwargs: Any) -> AsyncGenerator[McpAgent]:
        async with scripted_agent(*replies, name=name) as (worker, _):
            yield worker

    async with scripted_session(workspace, None) as (parent, _):
        await parent.send("delegate")
        with patch.object(agent, "dedicated_agent", scripted):
            async with children.child(parent, model="passthrough") as worker:
                sid = worker.session_id
                await worker.send("both parts")
                key = await children.collect(parent, sid, completion=worker.cursor)
                assert key and inbox.body(parent, key) == "first\nsecond"
                for prompt in ("image", "truncated", "safety stop"):
                    await worker.send(prompt)
                    with pytest.raises(Conflict):
                        await children.collect(parent, sid, completion=worker.cursor)
                    assert parent.pending() == (key,)
                await children.collect(parent, sid)
                _charges(parent, direct=1, delegated=4)
