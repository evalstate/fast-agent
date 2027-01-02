"""Committed journal cursors projected through the real ATIF v2 writer."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolResult, TextContent

from fast_agent.mcp.prompt import Prompt
from fast_agent.session.journal.records import AttemptObserved, Cursor, Origin, Ref
from fast_agent.trace import runtime as trace
from fast_agent.trace.writer import Journal, journal_path
from tests.unit.fast_agent.trace.test_actions import _request

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _at(tip: str, branch: str = "b1", generation: int = 1, *, instance: str = "one") -> Cursor:
    return Cursor(instance=instance, agent="same", branch=branch, tip=tip, generation=generation)


def _rows(path: Path, kind: str) -> list[dict[str, Any]]:
    return [r for r in map(json.loads, path.read_text().splitlines()) if r["type"] == kind]


def _events(output: Path, kind: str) -> list[dict[str, Any]]:
    return [r["event"] for r in _rows(journal_path(output), "event") if kind in r["event"]]


def _notes(path: Path, kind: str) -> list[dict[str, Any]]:
    notes = [r["extension"] for r in _rows(path, "extension")]
    return [
        n["data"] for n in notes if n["namespace"] == "ai.fast-agent" and n["data"]["kind"] == kind
    ]


async def test_only_execution_events_anchor_revisions_even_after_displacement(
    tmp_path: Path,
) -> None:
    output = tmp_path / "move.atif.jsonl"
    zero, a, alias, b = map(_at, ("zero", "a", "alias", "b"))
    async with trace.capture_run(output):
        with trace.journal_invocation(zero, root=True):
            trace.input_message("first")
            trace.model_progress("reply", model=None)
            trace.model_returned(Prompt.assistant("A"), response_id="reply")
            # Missing usage appends trajectory and session patches.
            trace.journal_commit(zero, a, operation="one")
        # A control-only ACK (e.g. retry/reseal) can arrive after the invocation.
        trace.journal_commit(a, alias, operation="reseal")
        with trace.journal_invocation(alias, root=False):
            trace.input_message("second")
            trace.model_returned(Prompt.assistant("B"))
            with trace.child("summary", reason="compaction") as child:
                trace.model_returned(Prompt.assistant("summary attempt"))
            trace.journal_commit(alias, b, operation="two")

        fork, shared, back = _at("alias", "b2", 2), _at("a", "b3", 3), _at("b", "b1", 4)
        trace.journal_commit(b, fork, operation="fork", reason="rewind")
        trace.journal_commit(fork, shared, operation="shared", reason="switch")
        trace.journal_commit(shared, back, operation="back", reason="switch")
        trace.journal_commit(back, _at("alias", "b2", 5), operation="end", reason="switch")

    _, _, first, _, second, _ = _events(output, "step")
    assert [e["branch"] for e in _events(output, "branch")] == [
        {"reason": "rewind", "after_event_id": e["event_id"]} for e in (first, second, first)
    ]
    links = _notes(output, "session.navigation")
    assert links == _notes(journal_path(output), "session.navigation")
    assert [link["operation_id"] for link in links] == ["fork", "shared", "back", "end"]
    assert [link["reason"] for link in links] == ["rewind", "switch", "switch", "switch"]
    assert all(link["version"] == 1 and link["gap"] is False for link in links)
    assert links[0]["origin_revision_id"] == "b" and links[0]["target_revision_id"] == "alias"
    assert links[0]["origin_branch_id"] == "b1" and links[0]["target_branch_id"] == "b2"
    wire = links[0]["trajectory_id"]
    steps = _rows(output, "step")
    assert len(steps) == 5
    assert [s["step"]["source"] for s in steps if s["trajectory_id"] == wire] == ["user", "agent"]
    [displaced] = [
        s["trajectory_id"] for s in steps if second["event_id"] in s["step"]["event_ids"]
    ]
    [summary] = [
        r["trajectory"] for r in _rows(output, "trajectory") if r["trajectory_id"] == child
    ]
    assert summary["parent_trajectory_id"] == displaced != wire
    assert summary["parent_event_id"] == second["event_id"]


async def test_root_rewind_keeps_native_receipt_and_nested_dispatch_edges(tmp_path: Path) -> None:
    output = tmp_path / "actions.atif.jsonl"
    start, a, fork, back = _at("root"), _at("a"), _at("root", "b2", 2), _at("a", "b1", 3)
    async with trace.capture_run(output):
        with trace.journal_invocation(start, root=True):
            trace.input_message("work")
            trace.model_returned(_request(outer="program"))
            with trace.action("outer", "program") as outer:
                with trace.action("inner", "delegate") as inner:
                    with trace.child("worker") as child:
                        trace.model_returned(Prompt.assistant("done"))
                    inner(CallToolResult(content=[TextContent(text="inner result")]))
                outer(CallToolResult(content=[TextContent(text="native result")]))
            trace.journal_commit(start, a, operation="work")
        trace.journal_commit(a, fork, operation="fork", reason="rewind")
        trace.journal_commit(fork, back, operation="restore", reason="switch")
        trace.journal_commit(back, _at("root", "b2", 4), operation="return", reason="switch")

    root, restore, again = _events(output, "branch")
    assert root["branch"] == again["branch"] == {"reason": "rewind"}
    assert restore["branch"]["after_event_id"] == _events(output, "action")[-1]["event_id"]
    [owner] = [s for s in _rows(output, "step") if s["step"].get("actions")]
    [action] = owner["step"]["actions"]
    assert action["output"][0]["text"] == "native result"
    [agent] = [r["trajectory"] for r in _rows(output, "trajectory") if r["trajectory_id"] == child]
    [dispatch] = _notes(output, "action.dispatched")
    [receipt] = _notes(output, "action.received")
    assert agent["parent_trajectory_id"] == owner["trajectory_id"] != dispatch["trajectory_id"]
    assert agent["parent_action_id"] == dispatch["parent_action_id"] == action["action_id"]
    assert receipt["action_id"] == dispatch["action_id"] != action["action_id"]
    assert receipt["output"][0]["text"] == "inner result"


@pytest.mark.parametrize("same_cursor", [True, False])
async def test_overlap_then_sequential_reuse_is_bound_to_the_invocation(
    tmp_path: Path, same_cursor: bool
) -> None:
    output = tmp_path / "overlap.atif.jsonl"
    both = asyncio.Barrier(2)

    async def send(label: str) -> Cursor:
        instance = "shared" if same_cursor else label
        start = _at("root", instance=instance)
        after = _at(label if same_cursor else "same-tip", instance=instance)
        with trace.journal_invocation(start, root=True):
            with trace.invocation("same", ["not a second admission"]):
                trace.input_message(label)
                trace.model_returned(_request(reused="tool"))
                await both.wait()
                with trace.action("reused", "tool") as receipt:
                    receipt(CallToolResult(content=[TextContent(text=label)]))
            trace.journal_commit(start, after, operation=label)
        return after

    async with trace.capture_run(output):
        left, right = await asyncio.gather(send("left"), send("right"))
        with trace.invocation("same", ["ordinary"]):
            pass
        for cursor, label in ((right, "right"), (left, "left")):
            with trace.journal_invocation(cursor, root=False):
                trace.input_message(f"{label} again")
        with trace.invocation("same", ["ordinary again"]):
            pass

    routes = _rows(output, "trajectory")
    assert len(routes) == 3
    for row in routes:
        steps = [
            s["step"] for s in _rows(output, "step") if s["trajectory_id"] == row["trajectory_id"]
        ]
        first, last = [s["content"][0]["text"] for s in steps if s["source"] == "user"]
        assert last == f"{first} again"
        if first != "ordinary":
            assert steps[1]["actions"][0]["output"][0]["text"] == first


async def test_unknown_prefix_and_retired_routes_never_become_root_anchors(tmp_path: Path) -> None:
    first, second = tmp_path / "old.atif.jsonl", tmp_path / "new.atif.jsonl"
    root, a, b = _at("root"), _at("a"), _at("b")
    async with trace.capture_run(first):
        with trace.journal_invocation(root, root=True):
            trace.input_message("old")
            trace.journal_commit(root, a, operation="old")
    original = first.read_bytes()
    async with trace.capture_run(second):
        with trace.journal_invocation(a, root=False):
            trace.input_message("new")
            trace.journal_commit(a, b, operation="new")
        fork, c = _at("a", "b2", 2), _at("c", "b2", 2)
        trace.journal_commit(b, fork, operation="fork", reason="rewind")
        with trace.journal_invocation(fork, root=False):
            trace.input_message("continuation")
            trace.journal_commit(fork, c, operation="continue")
        trace.journal_commit(c, _at("b", "b1", 3), operation="back", reason="switch")

    assert first.read_bytes() == original
    assert not _events(second, "branch")
    one, two = _notes(second, "session.navigation")
    assert one["gap"] is two["gap"] is True
    assert one["trajectory_id"] == two["origin_trajectory_id"]
    assert [s["trajectory_id"] for s in _rows(second, "step")] == [
        one["origin_trajectory_id"],
        one["trajectory_id"],
    ]
    roots = _rows(second, "trajectory")
    assert len(roots) == 3 and all(r["trajectory"]["status"] == "completed" for r in roots)


@pytest.mark.parametrize("text", ["<hc>completed</hc>", '<hc from="peer">done</hc>'])
async def test_typed_admission_is_not_classified_by_hc_markup(tmp_path: Path, text: str) -> None:
    output = tmp_path / "typed.atif.jsonl"
    start = _at("root")
    async with trace.capture_run(output):
        with trace.journal_invocation(start, root=True):
            trace.journal_commit(start, _at("prompt"), operation="admit", prompt=Prompt.user(text))
        with trace.invocation("same", [text]):
            pass  # Legacy input handling still identifies HC messages by their text.

    [typed] = _rows(output, "step")
    assert typed["step"]["source"] == "user"
    assert typed["step"]["content"] == [{"type": "text", "text": text}]
    [legacy] = _notes(output, "hc.message")
    assert legacy["trajectory_id"] != typed["trajectory_id"]


async def test_attempts_link_only_opaque_controls_at_the_observed_ack(tmp_path: Path) -> None:
    output = tmp_path / "attempts.atif.jsonl"
    before, prompt, answer = _at("start"), _at("prompt"), _at("answer")
    origin = Origin.at(prompt, "action")
    first = AttemptObserved(origin=origin, attempt="initial", observation=1)
    late = AttemptObserved(origin=origin, attempt="late", observation=1, usage=Ref.of(b"usage"))
    async with trace.capture_run(output):
        with trace.journal_invocation(before, root=False):
            pass  # Failed admission. The ACK arrives after this invocation.
        assert not _events(output, "step") and not _notes(journal_path(output), "session.attempt")
        trace.journal_commit(
            before, prompt, operation="admit", attempts=(first,), prompt=Prompt.user("private text")
        )
        with trace.journal_invocation(prompt, root=False):
            trace.model_returned(Prompt.assistant("result"))

        # The response write succeeds on retry. An unrelated route ran in
        # between, so neither agent name nor the file's last event is enough.
        with trace.invocation("same", ["unrelated"]):
            pass
        trace.journal_commit(prompt, answer, operation="observe", attempts=(late,))
        with trace.journal_invocation(answer, root=False):
            trace.input_message("another")
            trace.journal_commit(answer, _at("next"), operation="continue")
        trace.journal_commit(_at("next"), _at("answer", "b2", 2), operation="move", reason="rewind")

    admitted, observed = _notes(output, "session.attempt")
    [move] = _notes(output, "session.navigation")
    assert admitted["trajectory_id"] == observed["trajectory_id"] == move["trajectory_id"]
    user, result, _, _ = _events(output, "step")
    assert user["step"]["content"][0]["text"] == "private text"
    assert admitted["origin_event_id"] == observed["origin_event_id"] == user["event_id"]
    [jump] = _events(output, "branch")
    assert jump["branch"]["after_event_id"] == result["event_id"]
    assert admitted["phase"] == "admitted" and admitted["attempt_id"] == "initial"
    assert observed["phase"] == "observed" and observed["attempt_id"] == "late"
    assert admitted["origin_revision_id"] == observed["origin_revision_id"] == prompt.tip
    assert admitted["origin_action_id"] == observed["origin_action_id"] == origin.action
    assert late.usage and late.usage.digest not in output.read_text()
    assert "private text" not in str([admitted, observed])


async def test_navigation_writer_failure_only_surfaces_at_capture_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "failure.atif.jsonl"
    write = Journal.write

    def fail(self: Journal, row: dict[str, Any]) -> None:
        if "branch" in row.get("event", {}):
            raise OSError("no space")
        write(self, row)

    monkeypatch.setattr(Journal, "write", fail)
    start, a = _at("root"), _at("a")
    continued = False
    with pytest.raises(trace.TraceError, match="OSError"):
        async with trace.capture_run(output):
            with trace.journal_invocation(start, root=True):
                trace.input_message("first")
                trace.journal_commit(start, a, operation="send")
            trace.journal_commit(a, _at("root", "b2", 2), operation="move", reason="rewind")
            assert not trace.enabled()
            continued = True
    assert continued and journal_path(output).exists() and not output.exists()
