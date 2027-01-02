"""The live journal's selected path and incurred work in direct ATIF v2 recordings."""

from __future__ import annotations

import asyncio
import json
import os
from base64 import b64decode
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from mcp_types import ImageContent

from fast_agent import trace
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.journal import storage, turn
from fast_agent.trace.writer import Journal as TraceJournal
from fast_agent.trace.writer import journal_path
from fast_agent.types import LlmStopReason
from tests.support.journal import scripted_session

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.session.journal.local import Snapshot

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage"),
]

type Row = dict[str, Any]


def _rows(path: Path) -> list[Row]:
    # Keep the wire trajectory ID alongside each event payload.
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return [{**row, **row.get("event", {})} for row in rows]


def _notes(rows: list[Row], kind: str) -> list[Row]:
    return [
        ext["data"]
        for row in rows
        if (ext := row.get("extension"))
        and ext["namespace"] == "ai.fast-agent"
        and ext["data"]["kind"] == kind
    ]


def _recording(
    output: Path, *, calls: int, steps: int, navigation: list[tuple[str, bool]]
) -> tuple[list[Row], list[Row]]:
    raw, batch = _rows(journal_path(output)), _rows(output)
    links = _notes(raw, "session.navigation")
    assert _notes(batch, "session.navigation") == links
    assert [(link["reason"], link["gap"]) for link in links] == navigation
    assert all(link["version"] == 1 and link["operation_id"] for link in links)
    assert len({link["operation_id"] for link in links}) == len(links)
    assert not any("branch" in row and "step" in row for row in raw)
    assert len(_notes(raw, "model.request")) == calls
    (totals,) = [row["session"]["final_metrics"] for row in batch if "session" in row]
    assert totals["total_steps"] == steps
    assert totals["total_llm_calls"] == calls
    assert totals["total_input_tokens"] == 10 * calls
    assert totals["total_output_tokens"] == 2 * calls
    assert totals["total_cost_usd"] == pytest.approx(0.01 * calls)
    return raw, batch


def _texts(batch: list[Row], route: str) -> list[str]:
    return [
        row["step"]["content"][0]["text"]
        for row in batch
        if "step" in row and row["trajectory_id"] == route
    ]


async def test_switch_to_displaced_tips_preserves_exact_calls(workspace: Path) -> None:
    output = workspace / "switch.atif.jsonl"
    replies = [Prompt.assistant(f"reply {x}", stop_reason=LlmStopReason.END_TURN) for x in "ABCD"]
    async with scripted_session(workspace, *replies) as (live, llm), trace.capture_run(output):
        await live.send("A")
        await live.send("B")
        b = live.cursor
        await live.rewind(2)
        fork = live.cursor
        await live.send("C")
        c = live.cursor
        await live.switch(b.branch)
        await live.send("D")
        d = live.cursor
        await live.switch(c.branch)
        assert llm.calls == 4

    raw, batch = _recording(
        output,
        calls=4,
        steps=8,
        navigation=[("rewind", False), ("switch", False), ("switch", False)],
    )
    moves = [(b, fork), (c, b), (d, c)]
    for link, (origin, target) in zip(_notes(raw, "session.navigation"), moves, strict=True):
        assert (link["origin_branch_id"], link["origin_revision_id"]) == (origin.branch, origin.tip)
        assert (link["target_branch_id"], link["target_revision_id"]) == (target.branch, target.tip)

    (route,) = {row["trajectory_id"] for row in raw if "step" in row or "branch" in row}
    a_end, b_end, c_end, _ = [row for row in raw if "stop_reason" in row.get("step", {})]
    assert [row["branch"] for row in raw if "branch" in row] == [
        {"reason": "rewind", "after_event_id": end["event_id"]} for end in (a_end, b_end, c_end)
    ]
    assert _texts(batch, route) == ["A", "reply A", "C", "reply C"]
    displaced = [
        row["step"]["content"][0]["text"]
        for row in batch
        if "step" in row and row["trajectory_id"] != route
    ]
    assert sorted(displaced) == ["B", "D", "reply B", "reply D"]


@pytest.mark.parametrize("restore_cancelled", [False, True], ids=["rewind", "switch-back"])
async def test_terminal_status_follows_the_selected_tip(
    workspace: Path, restore_cancelled: bool
) -> None:
    output = workspace / "outcome.atif.jsonl"
    cancelled = Prompt.assistant("partial", stop_reason=LlmStopReason.CANCELLED)
    async with (
        scripted_session(workspace, None, cancelled, None) as (live, _),
        trace.capture_run(output),
    ):
        await live.send("base")
        await live.send("interrupted")
        original = live.cursor.branch
        await live.rewind(2)
        if restore_cancelled:
            await live.send("replacement")
            await live.switch(original)

    calls = 3 if restore_cancelled else 2
    moves = [("rewind", False)]
    if restore_cancelled:
        moves.append(("switch", False))
    raw, batch = _recording(output, calls=calls, steps=2 * calls, navigation=moves)
    route = _notes(raw, "session.navigation")[-1]["trajectory_id"]
    expected = "cancelled" if restore_cancelled else "completed"
    for rows in (raw, batch):
        statuses = [
            row["trajectory"]["status"]
            for row in rows
            if row.get("trajectory_id") == route and "status" in row.get("trajectory", {})
        ]
        assert statuses[-1] == expected
    assert _texts(batch, route) == ["base", "done"] + (
        ["interrupted", "partial"] if restore_cancelled else []
    )


async def test_root_rewind_preserves_ptc_receipts_by_action_id(workspace: Path) -> None:
    output = workspace / "tools.atif.jsonl"
    code = (
        "@persist\ndef twice(n: int): return n * 2\n"
        'await store("private-key", 21)\ntwice(await load("private-key"))'
    )
    async with (
        scripted_session(workspace, code, None, "43", None) as (live, _),
        trace.capture_run(output),
    ):
        await live.send("private draft")
        await live.rewind(1)
        await live.send("replacement")
        attempts = set(live.view.attempts)

    raw, batch = _recording(output, calls=4, steps=6, navigation=[("rewind", False)])
    assert {note["attempt_id"] for note in _notes(batch, "session.attempt")} == attempts
    (jump,) = [row for row in raw if "branch" in row]
    assert jump["branch"] == {"reason": "rewind"}
    assert _texts(batch, jump["trajectory_id"]) == ["replacement", "use tool", "done"]
    link = json.dumps(_notes(raw, "session.navigation"))
    for private in ("private-key", "private draft", "def twice", "coder", str(workspace)):
        assert private not in link

    # The scripted provider reuses `call`; only the native IDs survive relocation unambiguously.
    actions = [a for row in batch for a in row.get("step", {}).get("actions", [])]
    receipts = [row["action"] for row in raw if "output" in row.get("action", {})]
    assert len(actions) == len(receipts) == 2
    assert len({a["action_id"] for a in actions}) == 2
    assert {a["action_id"]: a["output"] for a in actions} == {
        a["action_id"]: a["output"] for a in receipts
    }
    (helper,) = _notes(raw, "ptc.helpers")
    assert _notes(batch, "ptc.helpers") == [helper]
    (old,) = [a for a in actions if a["action_id"] == helper["action_id"]]
    assert old["arguments"]["code"] == code
    assert old["output"][0]["text"].endswith("42")


async def test_pre_capture_and_cross_route_targets_start_new_roots(workspace: Path) -> None:
    output = workspace / "gap.atif.jsonl"
    async with scripted_session(workspace, None, None, None, None, None) as (live, _):
        await live.send("before capture")
        await live.send("also before")
        original = live.cursor.branch
        async with trace.capture_run(output):
            await live.send("first")
            await live.rewind(2)  # The target predates the capture; it isn't a known empty root.
            await live.send("second")
            await live.switch(original)  # Its event exists, but on a retired route.
            await live.send("third")

    raw, batch = _recording(
        output, calls=3, steps=6, navigation=[("rewind", True), ("switch", True)]
    )
    assert not any("branch" in row for row in raw)
    first, second, third = [
        row["trajectory_id"] for row in raw if row.get("step", {}).get("source") == "user"
    ]
    links = _notes(raw, "session.navigation")
    assert [(link["origin_trajectory_id"], link["trajectory_id"]) for link in links] == [
        (first, second),
        (second, third),
    ]
    roots = {row["trajectory_id"]: row["trajectory"] for row in batch if "trajectory" in row}
    assert len(roots) == 3
    for route, label in ((first, "first"), (second, "second"), (third, "third")):
        assert roots[route]["trajectory_depth"] == 0 and roots[route]["status"] == "completed"
        assert _texts(batch, route) == [label, "done"]


async def test_overlapping_same_name_sessions_keep_their_own_routes(workspace: Path) -> None:
    output = workspace / "overlap.atif.jsonl"
    async with (
        scripted_session(workspace, None, None) as (left, _),
        scripted_session(workspace, None, None, None) as (right, _),
        trace.capture_run(output),
    ):
        await asyncio.gather(left.send("L1"), right.send("R1"))
        await right.send("R2")
        await left.send("L2")
        await right.rewind(2)
        await right.send("R3")

    raw, batch = _recording(output, calls=5, steps=10, navigation=[("rewind", False)])
    routes = {
        row["step"]["content"][0]["text"]: row["trajectory_id"]
        for row in raw
        if row.get("step", {}).get("source") == "user"
    }
    assert routes["L1"] == routes["L2"] != routes["R1"]
    assert routes["R1"] == routes["R2"] == routes["R3"]
    assert [row["trajectory_id"] for row in raw if "branch" in row] == [routes["R1"]]
    assert _texts(batch, routes["L1"]) == ["L1", "done", "L2", "done"]
    assert _texts(batch, routes["R1"]) == ["R1", "done", "R3", "done"]


async def test_displaced_compaction_keeps_summary_child_and_media(workspace: Path) -> None:
    output = workspace / "summary.atif.jsonl"
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    image = ImageContent(type="image", data=png, mime_type="image/png")
    reply = Prompt.assistant("drawing", image, stop_reason=LlmStopReason.END_TURN)
    async with (
        scripted_session(workspace, None, reply, None, None) as (live, _),
        trace.capture_run(output),
    ):
        await live.send("one")
        await live.send("two")
        await live.compact(keep_turns=1)
        await live.send("three")
        await live.rewind(3)
        await live.rewind(2)

    raw, batch = _recording(
        output, calls=4, steps=8, navigation=[("rewind", False), ("rewind", False)]
    )
    (boundary,) = [row for row in raw if "compaction" in row.get("step", {})]
    first_jump, _ = [row["branch"] for row in raw if "branch" in row]
    assert first_jump["after_event_id"] == boundary["event_id"]
    child_id = boundary["step"]["compaction"]["compaction_trajectory_id"]
    (moved,) = [row for row in batch if "compaction" in row.get("step", {})]
    assert moved["trajectory_id"] != boundary["trajectory_id"]
    assert moved["step"]["compaction"]["compaction_trajectory_id"] == child_id
    (child,) = [
        r["trajectory"] for r in batch if r.get("trajectory_id") == child_id and "trajectory" in r
    ]
    assert child["parent_trajectory_id"] == moved["trajectory_id"]
    assert child["final_metrics"]["total_llm_calls"] == 1

    for rows in (raw, batch):
        (part,) = [
            block
            for row in rows
            for block in row.get("step", {}).get("content", [])
            if block["type"] == "image"
        ]
        assert (workspace / part["source"]["uri"]).read_bytes() == b64decode(png)


async def test_failed_compaction_charges_summary_without_replacing_context(workspace: Path) -> None:
    output = workspace / "uncommitted.atif.jsonl"
    async with (
        scripted_session(workspace, None, None, None, None) as (live, _),
        trace.capture_run(output),
    ):
        await live.send("one")
        await live.send("two")
        before = live.cursor
        with (
            patch.object(turn, "encode_messages", side_effect=ValueError("cannot encode summary")),
            pytest.raises(ValueError, match="cannot encode summary"),
        ):
            await live.compact(keep_turns=1)
        assert live.cursor == before
        await live.send("three")

    raw, batch = _recording(output, calls=4, steps=7, navigation=[])
    for rows in (raw, batch):
        assert not any("compaction" in row.get("step", {}) for row in rows)
    (child,) = [
        row["trajectory"]
        for row in batch
        if row.get("trajectory", {}).get("parent_reason") == "compaction"
    ]
    assert child["final_metrics"]["total_llm_calls"] == 1
    texts = _texts(batch, child["parent_trajectory_id"])
    assert texts == ["one", "done", "two", "done", "three", "done"]


async def test_late_compaction_ack_retains_successful_boundary(workspace: Path) -> None:
    output = workspace / "late-summary.atif.jsonl"
    acknowledge = storage.Journal._acknowledge

    def lose_ack(writer: storage.Journal, prepared: Snapshot) -> None:
        if prepared.view.agents["coder"].head().cause == "compact":
            raise OSError("lost acknowledgement")
        acknowledge(writer, prepared)

    async with (
        scripted_session(workspace, None, None, None, None) as (live, _),
        trace.capture_run(output),
    ):
        await live.send("one")
        await live.send("two")
        with (
            patch.object(storage.Journal, "_acknowledge", lose_ack),
            pytest.raises(storage.Uncertain),
        ):
            await live.compact(keep_turns=1)
        assert not any("compaction" in r.get("step", {}) for r in _rows(journal_path(output)))
        await live.retry()
        await live.send("three")
        await live.rewind(3)

    raw, batch = _recording(output, calls=4, steps=8, navigation=[("rewind", False)])
    (boundary,) = [r for r in raw if "compaction" in r.get("step", {})]
    (jump,) = [r for r in raw if "branch" in r]
    assert jump["branch"]["after_event_id"] == boundary["event_id"]
    root = boundary["trajectory_id"]
    (active,) = [r for r in batch if r.get("trajectory_id") == root and "trajectory" in r]
    assert active["trajectory"]["status"] == "completed"


async def test_navigation_reported_only_after_storage_ack(workspace: Path) -> None:
    output = workspace / "retry.atif.jsonl"
    async with scripted_session(workspace, None) as (live, _), trace.capture_run(output):
        await live.send("original")
        with (
            patch.object(storage, "_stage", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            await live.rewind(1)
        pending = _rows(journal_path(output))
        assert not any("branch" in row for row in pending)
        assert not _notes(pending, "session.navigation")
        await live.retry()
        with (
            patch.object(storage, "_stage", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            await live.send("not admitted")
        await live.abort()

    raw, _ = _recording(output, calls=1, steps=2, navigation=[("rewind", False)])
    assert len(_notes(raw, "session.attempt")) == 1
    assert "not admitted" not in journal_path(output).read_text()
    assert [row["branch"] for row in raw if "branch" in row] == [{"reason": "rewind"}]


@pytest.mark.parametrize("retry", [True, False], ids=["explicit-retry", "close-drain"])
async def test_late_prompt_ack_preserves_route_without_dispatch(
    workspace: Path, retry: bool
) -> None:
    output = workspace / "delayed.atif.jsonl"
    async with trace.capture_run(output):
        async with scripted_session(workspace, None) as (live, llm):
            sid = live.session_id
            await live.send("first")
            with (
                patch.object(storage, "_stage", side_effect=OSError("disk full")),
                pytest.raises(OSError, match="disk full"),
            ):
                await live.send("delayed")
            assert "delayed" not in journal_path(output).read_text()
            if retry:
                await live.retry()
                assert "delayed" in journal_path(output).read_text()
            assert llm.calls == 1

        # A successful final drain acknowledges the same immutable request.
        async with scripted_session(workspace, sid=sid) as (live, llm):
            assert live.history.head().in_progress
            assert live.agent.message_history[-1].first_text() == "delayed"
            attempts = set(live.view.attempts)
            await live.repair()
            await live.rewind(2)
            assert llm.calls == 0

    raw, batch = _recording(output, calls=1, steps=3, navigation=[("rewind", False)])
    first, delayed = [row for row in raw if row.get("step", {}).get("source") == "user"]
    assert first["trajectory_id"] == delayed["trajectory_id"]
    assert _texts(batch, first["trajectory_id"]) == ["first", "done"]
    notes = _notes(batch, "session.attempt")
    assert len(notes) == 2 and {n["attempt_id"] for n in notes} == attempts
    assert notes[-1]["origin_event_id"] == delayed["event_id"]


async def test_late_ack_cannot_move_a_private_prompt_between_captures(workspace: Path) -> None:
    first = workspace / "first.atif.jsonl"
    second = workspace / "second.atif.jsonl"
    async with scripted_session(workspace, None, None) as (live, llm):
        async with trace.capture_run(first):
            await live.send("first")
            with (
                patch.object(storage, "_stage", side_effect=OSError("disk full")),
                pytest.raises(OSError, match="disk full"),
            ):
                await live.send("private draft")
        published = first.read_bytes(), journal_path(first).read_bytes()
        async with trace.capture_run(second):
            await live.retry()
            assert live.agent.message_history[-1].first_text() == "private draft"
            await live.repair()
            await live.send("second")
            assert llm.calls == 2

    assert published == (first.read_bytes(), journal_path(first).read_bytes())
    for path in (second, journal_path(second)):
        assert "private draft" not in path.read_text()
    raw, batch = _recording(second, calls=1, steps=2, navigation=[])
    (attempt,) = _notes(raw, "session.attempt")
    assert _texts(batch, attempt["trajectory_id"]) == ["second", "done"]


async def test_trace_failure_cannot_undo_committed_navigation(workspace: Path) -> None:
    output = workspace / "broken.atif.jsonl"
    async with scripted_session(workspace, None, None) as (live, llm):
        sid = live.session_id
        with pytest.raises(trace.TraceError):
            async with trace.capture_run(output):
                await live.send("original")
                with patch.object(TraceJournal, "write", side_effect=OSError("trace full")):
                    await live.rewind(1)
                await live.send("replacement")
        assert llm.calls == 2 and not live.paused
        assert not output.exists()

    async with scripted_session(workspace, sid=sid) as (live, _):
        assert [m.first_text() for m in live.agent.message_history] == ["replacement", "done"]


async def test_compaction_of_shared_prefix_moves_only_with_replacement(workspace: Path) -> None:
    output = workspace / "prefix.atif.jsonl"
    async with scripted_session(workspace, *[None] * 5) as (live, _), trace.capture_run(output):
        for text in ("one", "two", "three"):
            await live.send(text)
        await live.rewind(3)
        await live.compact(keep_turns=1)
        await live.send("alternate")
        await live.switch("b1")

    batch = _rows(output)
    (boundary,) = [row for row in batch if "compaction" in row.get("step", {})]
    child = boundary["step"]["compaction"]["compaction_trajectory_id"]
    (result,) = [
        row["trajectory"]
        for row in batch
        if row.get("trajectory_id") == child and "trajectory" in row
    ]
    assert result["parent_trajectory_id"] == boundary["trajectory_id"]
    assert result["final_metrics"]["total_llm_calls"] == 1
    branch_prompts = [
        row["step"]["content"][0]["text"]
        for row in batch
        if row.get("trajectory_id") == boundary["trajectory_id"]
        and row.get("step", {}).get("source") == "user"
    ]
    assert branch_prompts == ["alternate"]


async def test_child_uses_launch_event_even_on_another_selection(workspace: Path) -> None:
    from contextlib import asynccontextmanager

    from fast_agent.session.journal import agent, children
    from tests.support.journal import scripted_agent

    @asynccontextmanager
    async def _metered(name: str, *, model: str, workspace: Path, home: Path):
        async with scripted_agent(None, name=name) as (worker, _):
            yield worker

    output = workspace / "child.atif.jsonl"
    async with scripted_session(workspace, None, None) as (parent, _), trace.capture_run(output):
        await parent.send("parent")
        with patch.object(agent, "dedicated_agent", _metered):
            async with children.child(parent, model="passthrough") as worker:
                origin = parent.view.children[worker.session_id].origin
                await parent.rewind(1)
                await parent.send("different selection")
                await worker.send("child")
                await children.collect(parent, worker.session_id)

    raw, batch = _recording(output, calls=3, steps=6, navigation=[("rewind", False)])
    (link,) = _notes(raw, "session.child")
    assert link["origin_action_id"] == origin.action and not link["gap"]
    original = next(row for row in raw if "stop_reason" in row.get("step", {}))
    assert link["parent_event_id"] == original["event_id"]
    (result,) = [
        r["trajectory"]
        for r in batch
        if "trajectory" in r and r["trajectory_id"] == link["trajectory_id"]
    ]
    parent_path = result["parent_trajectory_id"]
    assert _texts(batch, parent_path) == ["parent", "done"]
    assert _texts(batch, link["trajectory_id"]) == ["child", "done"]
    assert _notes(batch, "session.child") == [link]


async def test_advancing_inside_another_capture_breaks_the_route(workspace: Path) -> None:
    outer = workspace / "outer.atif.jsonl"
    inner = workspace / "inner.atif.jsonl"
    async with scripted_session(workspace, None, None, None) as (live, _), trace.capture_run(outer):
        await live.send("start")
        async with trace.capture_run(inner):
            await live.send("other")
        await live.send("return")

    raw, batch = _recording(outer, calls=2, steps=4, navigation=[])
    (gap,) = _notes(raw, "session.continuation")
    assert gap["gap"] and gap["origin_trajectory_id"] != gap["trajectory_id"]
    assert _texts(batch, gap["origin_trajectory_id"]) == ["start", "done"]
    assert _texts(batch, gap["trajectory_id"]) == ["return", "done"]
