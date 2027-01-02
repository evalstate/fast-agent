"""Branch-pinned inbox handoff through the real journal owner and scripted tool loop."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from fast_agent.history.compaction import is_compaction_message
from fast_agent.mcp.events_subscriptions import EventSubscription, _Running
from fast_agent.session.journal import catalog, storage
from fast_agent.session.journal.commands import dispatch
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import Origin
from fast_agent.session.journal.storage import Journal, Paused, Uncertain
from tests.support.journal import scripted_session

if TYPE_CHECKING:
    from pathlib import Path

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage"),
]


async def test_late_mail_at_shared_base_stays_on_its_branch_after_restart(workspace: Path) -> None:
    async with scripted_session(workspace, None, None) as (live, llm):
        sid = live.session_id
        await live.send("shared")
        base = live.cursor
        await live.send("original")
        await live.park(Origin.at(base, "job"), "first", "original private result")
        claim = live.cursor
        await live.rewind(2)
        assert live.cursor.tip == base.tip and live.cursor.branch == "b2"
        await live.park(Origin.at(live.cursor, "job"), "alternate", "alternate private result")
        await live.park(Origin.at(base, "late"), "second", "late private result")
        assert live.pending() == ("alternate",)
        assert llm.calls == 2

    saved = catalog.read(workspace / ".fast-agent", sid)
    assert {p.selection.branch: p.pending for p in saved.branches()} == {"b1": 2, "b2": 1}
    async with scripted_session(workspace, None, sid=sid) as (live, llm):
        assert (await dispatch(live, "/pending")).text == "alternate"
        preview = await dispatch(live, "/history branch show b1")
        assert "2 pending" in preview.text and "private" not in preview.text
        with pytest.raises(Conflict):
            await dispatch(live, "/deliver first")
        await live.switch("b1")
        assert live.cursor.tip == claim.tip and live.cursor.generation != claim.generation
        before = live.snapshot
        with pytest.raises(Conflict):
            await live.deliver("first", expected=claim)
        assert live.snapshot == before and not llm.calls
        assert (await dispatch(live, "/pending")).text.splitlines() == ["first", "second"]
        assert [m.first_text() for m in live.agent.message_history] == [
            "shared",
            "done",
            "original",
            "done",
        ]

        reply = await dispatch(live, "/deliver second")
        assert reply.response is not None and reply.text == "done"
        wake = live.agent.message_history[-2].first_text()
        assert "untrusted" in wake and wake.endswith("late private result")
        assert "original private" not in wake and "alternate private" not in wake
        assert live.pending() == ("first",)
        await live.switch("b2")
        assert live.pending() == ("alternate",) and live.show("b1").pending == 1
        assert [m.first_text() for m in live.agent.message_history] == ["shared", "done"]
        assert llm.calls == 1


async def test_delivery_id_binds_origin_and_body_even_after_consumption(workspace: Path) -> None:
    async with scripted_session(workspace, None, None, None) as (live, llm):
        sid = live.session_id
        origin = Origin.at(live.cursor, "task")
        payload = '<hc from="peer">result</hc>'
        await live.park(origin, "notice", payload)
        before = live.snapshot
        await live.park(origin, "notice", payload)
        with pytest.raises(Conflict):
            await live.park(origin, "notice", "replacement")
        with pytest.raises(Conflict):
            await live.park(Origin.at(live.cursor, "other"), "notice", payload)
        with pytest.raises(Conflict):
            await live.deliver("notice", expected=live.cursor)  # no typed turn
        assert live.snapshot == before and not llm.calls

        await live.send("start")
        claim = live.cursor
        await live.send(payload)  # Matching text is not permission to consume a delivery.
        assert len(live.history.turns()) == 2 and live.pending() == ("notice",)
        with pytest.raises(Conflict):
            await live.deliver("notice", expected=claim)  # same generation, new tip
        with pytest.raises(Conflict):
            await live.deliver("unknown", expected=live.cursor)
        await live.deliver("notice", expected=live.cursor)
        assert llm.calls == 3 and len(live.history.turns()) == 2

    async with scripted_session(workspace, sid=sid) as (live, llm):
        consumed = live.snapshot
        await live.park(origin, "notice", payload)
        with pytest.raises(Conflict):
            await live.park(origin, "notice", "replacement")
        with pytest.raises(Conflict):
            await dispatch(live, "/deliver notice")
        assert live.snapshot == consumed and not live.pending() and not llm.calls


async def test_ingress_rejects_foreign_or_unbound_origins_before_publication(
    workspace: Path,
) -> None:
    async with scripted_session(workspace, None) as (live, llm):
        await live.send("original")
        origin = Origin.at(live.cursor, "task")
        await live.rewind(1)
        before = live.snapshot
        for field, value in [
            ("instance", "foreign"),
            ("agent", "other"),
            ("revision", "missing"),
            ("branch", "b2"),  # real branch, but the original tip never belonged to it
        ]:
            with pytest.raises(Conflict):
                await live.park(origin.model_copy(update={field: value}), "notice", "result")
        for invalid in ("", "two words", "notice\nother", "id\x1b", "id\x00"):
            with pytest.raises(ValueError):
                await live.park(origin, invalid, "result")
        with pytest.raises(ValueError):
            await live.park(origin, "notice", "   ")
        assert live.snapshot == before and not live.paused
        await live.park(origin, "notice", "result")
        assert not live.pending() and live.show("b1").pending == 1 and llm.calls == 1


async def test_failed_park_is_not_acknowledged_before_durable_retry(workspace: Path) -> None:
    async with scripted_session(workspace) as (live, llm):
        origin = Origin.at(live.cursor, "job")
        with (
            patch.object(storage, "_stage", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            await live.park(origin, "notice", "result")
        assert live.paused and not live.pending()
        assert not catalog.read(workspace / ".fast-agent", live.session_id).snapshot.view.inbox
        await live.retry()
        saved = live.snapshot
        await live.park(origin, "notice", "result")
        assert live.pending() == ("notice",) and live.snapshot == saved and not llm.calls


@pytest.mark.parametrize("published", [False, True], ids=["disk-full", "lost-ack"])
async def test_wake_and_consumption_commit_together_without_replaying_inference(
    workspace: Path, published: bool
) -> None:
    async with scripted_session(workspace, None) as (live, llm):
        sid = live.session_id
        await live.send("start")
        turns = live.history.turns()
        await live.park(Origin.at(live.cursor, "job"), "notice", "job finished")
        before = live.view.sequence
        fault = (
            patch.object(Journal, "_acknowledge", side_effect=OSError("lost ack"))
            if published
            else patch.object(storage, "_stage", side_effect=OSError("disk full"))
        )
        with fault, pytest.raises(Uncertain if published else OSError):
            await live.deliver("notice", expected=live.cursor)
        assert live.paused and llm.calls == 1
        disk = catalog.read(workspace / ".fast-agent", sid)
        assert disk.snapshot.view.pending(live.name) == (() if published else ("notice",))
        assert disk.history.head().in_progress is published
        assert ("job finished" in disk.messages()[-1].first_text()) is published
        with pytest.raises(Paused):
            await live.deliver("notice", expected=live.cursor)
        await live.retry()
        assert live.view.sequence == before + 1 and not live.pending()
        assert live.history.head().cause == "wake" and live.history.turns() == turns
        assert live.agent.message_history[-1].first_text().endswith("job finished")
        assert llm.calls == 1

    async with scripted_session(workspace, sid=sid) as (live, llm):
        assert live.history.head().in_progress and not live.pending()
        await live.repair()
        with pytest.raises(Conflict):
            await live.deliver("notice", expected=live.cursor)
        assert live.history.turns() == turns and not llm.calls


async def test_compaction_and_rewind_never_promote_a_wake(workspace: Path) -> None:
    write = 'await store("only_b", 42)'
    async with scripted_session(workspace, None, None, write, None, None) as (live, llm):
        sid = live.session_id
        await live.send("A")
        first = live.history.turns()
        await live.park(Origin.at(live.cursor, "job"), "notice", "job finished")
        await live.deliver("notice", expected=live.cursor)
        assert live.history.turns() == first
        pre_b = live.cursor
        await live.send("B")
        assert live.agent.ptc_store is not None and live.agent.ptc_store.keys() == ("only_b",)
        await live.compact(keep_turns=1)
        assert is_compaction_message(live.agent.message_history[0]) and llm.calls == 5

    async with scripted_session(workspace, None, sid=sid) as (live, llm):
        assert (await dispatch(live, "/history")).text.splitlines() == ["1. A", "2. B"]
        assert await live.rewind(2) == "B"
        assert live.cursor.tip == pre_b.tip and live.history.turns() == first
        assert live.agent.ptc_store is not None and not live.agent.ptc_store.keys()
        assert live.agent.message_history[-2].first_text().endswith("job finished")
        assert not live.pending() and not llm.calls

        # Now the retained tail starts with the wake, not the original typed prompt.
        await live.compact(keep_turns=1)
        summary, wake, _ = live.agent.message_history
        assert is_compaction_message(summary) and wake.first_text().endswith("job finished")
        assert (await dispatch(live, "/history")).text == "1. A"
        with pytest.raises(ValueError):
            await live.rewind(2)
        assert await live.rewind(1) == "A"
        assert not live.agent.message_history and not live.pending() and llm.calls == 1


async def test_explicit_delivery_never_drains_a_destructive_mcp_source(workspace: Path) -> None:
    async with scripted_session(workspace, None, "40 + 2", None) as (live, llm):
        await live.send("start")
        origin = Origin.at(live.cursor, "job")
        await live.park(origin, "one", "first")
        await live.park(origin, "two", "second")
        events = live.agent.aggregator.events
        [source] = live.agent.background_wake.sources
        with patch.object(source, "take_wake_messages", return_value=[]) as drain:
            await live.deliver("one", expected=live.cursor)
            assert llm.calls == 3 and live.pending() == ("two",)
            events._terminate(_Running(EventSubscription("offline", "job", wake=True)), "ended")
            with pytest.raises(Conflict):
                await live.deliver("two", expected=live.cursor)
            drain.assert_not_called()
        assert events.has_wake_ready() and live.pending() == ("two",) and llm.calls == 3
