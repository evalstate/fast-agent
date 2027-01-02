"""Run ownership, failure boundaries and context changes through the native SDK."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolResult, TextContent

from fast_agent import trace
from fast_agent.config import CompactionSettings
from fast_agent.history.compaction import compact_conversation
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.mcp.prompt import Prompt
from fast_agent.trace.writer import Journal, journal_path
from fast_agent.types import LlmStopReason
from tests.unit.fast_agent.history.test_atif_reconstruction import _exchange
from tests.unit.fast_agent.history.test_compaction import _FakeAgent, _turn
from tests.unit.fast_agent.trace.test_inference import _usage

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _rows(path: Path, kind: str) -> list[dict[str, Any]]:
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return [row[kind] for row in rows if row["type"] == kind]


async def test_output_limit_is_terminal_only_for_the_affected_turn(tmp_path: Path) -> None:
    output = tmp_path / "limit.atif.jsonl"
    partial = Prompt.assistant("partial", stop_reason=LlmStopReason.MAX_TOKENS)
    async with trace.capture_run(output):
        with trace.invocation("resumed", ["hello"]):
            trace.model_returned(partial)
        with trace.invocation("resumed", ["continue"]):
            trace.model_returned(Prompt.assistant("done", stop_reason=LlmStopReason.END_TURN))
        with trace.invocation("terminal", ["hello"]):
            trace.model_returned(partial)

    resumed, terminal = _rows(output, "trajectory")
    assert resumed["status"] == "completed" and terminal["status"] == "failed"
    notes = [row["data"] for row in _rows(output, "extension")]
    assert any(n["kind"] == "turn.resumed" and n["previous_status"] == "failed" for n in notes)
    last = _rows(output, "step")[-1]
    assert last["stop_reason"] == "max_tokens" and "error" not in last
    assert last["content"] == [{"type": "text", "text": "partial"}]


async def test_separate_overlapping_routes_with_reused_action_ids(tmp_path: Path) -> None:
    both_started = asyncio.Barrier(2)
    output = tmp_path / "routes.atif.jsonl"

    async def turn(label: str) -> None:
        with trace.invocation("same", [label]):
            request, _ = _exchange(1)
            trace.model_returned(request)
            await both_started.wait()
            with trace.action("call-1", "shell") as receipt:
                result = CallToolResult(content=[TextContent(type="text", text=label)])
                receipt(result)
                receipt(result)

    async with trace.capture_run(output):
        await asyncio.gather(turn("one"), turn("two"))
    assert len(_rows(output, "trajectory")) == 2
    steps = _rows(output, "step")
    assert len(steps) == 4
    for prompt, reply in zip(steps[::2], steps[1::2], strict=True):
        [result] = reply["actions"][0]["output"]
        assert result["text"] == prompt["content"][0]["text"]


@pytest.mark.parametrize("exclude_errors", [True, False])
async def test_failure_output_policy_for_native_and_nested_tools(
    tmp_path: Path, exclude_errors: bool
) -> None:
    output = tmp_path / "errors.atif.jsonl"
    failure = CallToolResult(
        is_error=True,
        content=[TextContent(text="Moved: retry the new dataset")],
        structured_content={"retry": True, "headers": {"Authorization": "PRIVATE_KEY"}},
        meta={"debug": "PRIVATE_META"},
    )
    async with trace.capture_run(output, exclude_tool_errors=exclude_errors):
        with trace.invocation("agent", ["lookup"]):
            request, _ = _exchange(1)
            trace.model_returned(request)
            with trace.action("call-1", "program") as outer:
                with trace.action("nested", "lookup") as nested:
                    nested(failure)
                outer(failure)
            with pytest.raises(RuntimeError, match="PRIVATE_CRASH"):
                with trace.action("raised", "other"):
                    raise RuntimeError("PRIVATE_CRASH")

    for path in (journal_path(output), output):
        raw = path.read_text()
        assert "PRIVATE_" not in raw
        assert ("retry the new dataset" in raw) is not exclude_errors
    [native] = _rows(output, "step")[1]["actions"]
    [inner] = [
        row["data"]
        for row in _rows(output, "extension")
        if row["data"]["kind"] == "action.received"
    ]
    for action in (native, inner):
        assert action["errored"] and action["error"]["code"] == "tool_error"
        if not exclude_errors:
            text, data = action["output"]
            assert text["text"] == "Moved: retry the new dataset"
            assert data["data"] == {"retry": True, "headers": {"Authorization": "[redacted]"}}
        else:
            assert not action.get("output")
            [redaction] = action["modified_fields"]["output"]["redactions"]
            assert redaction["strategy"] == "omitted" and redaction["reason"] == "policy"


async def test_canonical_facts_stay_with_dispatch_across_parallel_calls(
    tmp_path: Path,
) -> None:
    from tests.unit.fast_agent.trace.test_actions import _request

    output = tmp_path / "overlay.atif.jsonl"
    both_started = asyncio.Barrier(2)

    async def dispatch(call: str) -> None:
        with trace.action(call, "read_text_file") as receipt:
            trace.canonical("mcp_tool", server_name=call, tool_name="read")
            await both_started.wait()
            trace.canonical("file_read", path=f"{call}.txt", line_start=1)
            trace.canonical_update("file_read", line_end=5, digest=None)
            receipt(CallToolResult(content=[TextContent(text="original receipt")]))

    async with trace.capture_run(output):
        trace.model_returned(_request(left="alias", right="alias", fake="read_text_file"))
        await asyncio.gather(dispatch("left"), dispatch("right"))
        with trace.action("fake", "read_text_file", local=True) as receipt:
            receipt(CallToolResult(content=[]))
        trace.canonical("shell_command", command="outside a dispatch")

    [step] = _rows(output, "step")
    left, right, fake = step["actions"]
    for action, server in [(left, "left"), (right, "right")]:
        assert action["name"] == "alias" and not action.get("arguments")
        assert action["output"][0]["text"] == "original receipt"
        assert action["canonical"] == {
            "type": "file_read",
            "mcp": {"server_name": server, "tool_name": "read"},
            "file_read": {"path": f"{server}.txt", "line_start": 1, "line_end": 5},
        }
    assert "canonical" not in fake


async def test_one_dispatch_does_not_blend_repeated_operations(tmp_path: Path) -> None:
    from tests.unit.fast_agent.trace.test_actions import _request

    output = tmp_path / "multiple.atif.jsonl"
    async with trace.capture_run(output):
        trace.model_returned(_request(a="run", b="delegate"))
        with trace.action("a", "run"):
            trace.canonical("shell_command", command="first")
            trace.canonical_update("shell_command", exit_code=0)
            trace.canonical("shell_command", command="second")
            trace.canonical_update("shell_command", task_id="second")
        with trace.action("b", "delegate"):
            with trace.child("one", prompt="first") as first:
                pass
            with trace.child("two"):
                pass
    [step] = _rows(output, "step")
    run, delegate = step["actions"]
    assert run["canonical"]["shell_command"] == {"command": "first", "exit_code": 0}
    assert delegate["canonical"]["subagent"]["trajectory_id"] == first
    assert delegate["canonical"]["subagent"]["prompt"] == "first"
    _, one, two = _rows(output, "trajectory")
    assert one["parent_action_id"] == two["parent_action_id"] == delegate["action_id"]


async def test_dynamic_child_links_to_native_action_and_exact_dispatch(tmp_path: Path) -> None:
    output = tmp_path / "nested.atif.jsonl"
    async with trace.capture_run(output):
        with trace.invocation("root", ["delegate"]):
            request, _ = _exchange(1)
            trace.model_returned(request)
            with trace.action("call-1", "program"):
                with trace.action("inner", "delegate"):
                    with trace.child("worker") as child_id:
                        trace.input_message("do the work")

    [native] = _rows(output, "step")[1]["actions"]
    [_, worker] = _rows(output, "trajectory")
    assert worker["parent_action_id"] == native["action_id"]
    assert "canonical" not in native
    dispatch, overlay = [row["data"] for row in _rows(output, "extension")]
    assert overlay["kind"] == "action.canonical"
    assert overlay["action_id"] == dispatch["action_id"]
    assert overlay["canonical"]["subagent"]["trajectory_id"] == child_id
    assert dispatch["parent_action_id"] == native["action_id"]


async def test_nested_children_without_a_canonical_slot_keep_their_edges(tmp_path: Path) -> None:
    output = tmp_path / "children.atif.jsonl"
    async with trace.capture_run(output):
        with trace.action("inner", "delegate"):
            with trace.child("worker") as first:
                pass
            with trace.child("another") as second:
                pass
            with trace.child("summary", reason="compaction") as summary:
                pass

    dispatch, overlay, *edges = [row["data"] for row in _rows(output, "extension")]
    assert overlay["canonical"]["subagent"]["trajectory_id"] == first
    assert [edge["child_trajectory_id"] for edge in edges] == [second, summary]
    assert all(
        edge["kind"] == "action.child" and edge["action_id"] == dispatch["action_id"]
        for edge in edges
    )


@pytest.mark.parametrize("native", [True, False])
async def test_another_worker_in_one_dispatch_keeps_a_separate_link(
    tmp_path: Path, native: bool
) -> None:
    from tests.unit.fast_agent.trace.test_actions import _request

    output = tmp_path / "coordinator.atif.jsonl"
    async with trace.capture_run(output):
        if native:
            trace.model_returned(_request(call="delegate"))
        with trace.action("call", "delegate"):
            trace.worker_launched("t1", "first", "Check", "a.atif.jsonl")
            trace.canonical("mcp_tool", server_name="svc", tool_name="delegate")
            trace.worker_launched("t2", "second", "Review", "b.atif.jsonl")

    notes = [row["data"] for row in _rows(output, "extension")]
    if native:
        [launch] = _rows(output, "step")[0]["actions"]
    else:
        launch = [n for n in notes if n["kind"] == "action.canonical"][-1]
    assert launch["task_id"] == "t1"
    assert launch["canonical"]["subagent"]["uri"] == "a.atif.jsonl"
    assert launch["canonical"]["mcp"]["server_name"] == "svc"
    [extra] = [n for n in notes if n["kind"] == "hc.launch"]
    assert extra["action_id"] == launch["action_id"]
    assert extra["terminal_id"] == "t2" and extra["uri"] == "b.atif.jsonl"


async def test_late_context_is_fenced_but_run_observer_survives_turn(tmp_path: Path) -> None:
    output = tmp_path / "background.atif.jsonl"
    ready = asyncio.Event()

    async def callback(kind: str) -> None:
        await ready.wait()
        trace.note(kind)

    async with trace.capture_run(output):
        with trace.invocation("one", ["hello"]):
            with trace.action("late", "external"):
                late = asyncio.create_task(callback("stale"))
                with trace.background():
                    observer = asyncio.create_task(callback("observer"))
        ready.set()
        await asyncio.gather(late, observer)
        trace.input_message('<hc from="test">external payload</hc>')
    assert not trace.enabled()
    notes = [row["data"] for row in _rows(output, "extension")]
    assert [n["kind"] for n in notes] == ["action.dispatched", "observer", "hc.message"]
    assert "action_id" not in notes[1]
    assert "external payload" not in journal_path(output).read_text()


@pytest.mark.parametrize("agent_failed", [False, True])
async def test_recording_error_is_not_a_tool_error_or_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent_failed: bool
) -> None:
    output = tmp_path / "broken.atif.jsonl"
    effects = []

    def broken(*args: object) -> None:
        raise OSError("writer fault")

    with pytest.raises(KeyError if agent_failed else trace.TraceError) as result:
        async with trace.capture_run(output):
            monkeypatch.setattr(Journal, "write", broken)
            with trace.invocation("a", ["one"]):
                with trace.action("a", "write") as receipt:
                    effects.append(1)
                    receipt(CallToolResult(content=[]))
            if agent_failed:
                raise KeyError("primary")
    if agent_failed:
        assert result.value.args == ("primary",)
        assert "ATIF v2" in result.value.__notes__[0]
    assert effects == [1]
    assert not output.exists()
    assert len(_rows(journal_path(output), "event")) == 1


async def test_single_compaction_step_spans_the_inference_without_early_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "compaction.atif.jsonl"
    agent = _FakeAgent(_turn("one", "1") + _turn("two", "2") + _turn("three", "3"))
    start = "2026-12-18T00:00:02+00:00"
    end = "2026-12-18T00:00:57.571220+00:00"
    now = "2026-12-18T00:00:00+00:00"
    monkeypatch.setattr("fast_agent.trace.runtime._now", lambda: now)

    class Summarizer(PassthroughLLM):
        async def generate(self, *args: Any, **kwargs: Any):
            nonlocal now
            now = start  # The child opened before the request.
            return await super().generate(*args, **kwargs)

        async def _apply_prompt_provider_specific(self, *args: Any, **kwargs: Any):
            nonlocal now
            now = end  # No streaming: usage and the response arrive together.
            self.usage_accumulator.add_turn(_usage(10))
            return Prompt.assistant("checkpoint summary")

    llm = Summarizer(name="summary", instruction="Keep it short")
    agent.llm = llm
    monkeypatch.setattr(
        "fast_agent.history.compaction._session_persistence_enabled", lambda _: False
    )
    async with trace.capture_run(output):
        with trace.invocation("one", ["current"]):
            await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))

    _, child = _rows(output, "trajectory")
    assert child["agent"]["system_instructions"] == "Keep it short"
    assert child["final_metrics"]["total_duration_ms"] == pytest.approx(55_571.22)
    assert (child["start_time"], child["end_time"]) == (start, end)
    assert child["final_metrics"]["total_input_tokens"] == 10
    steps = _rows(output, "step")
    (summary,) = [s for s in steps if s["source"] == "agent"]
    timing = llm.usage_accumulator.turns[-1].timing
    assert timing is not None and summary["metrics"]["duration_ms"] == timing.duration_ms
    (boundary,) = [s["compaction"] for s in steps if "compaction" in s]
    child_id = boundary["compaction_trajectory_id"]
    rows = map(json.loads, journal_path(output).read_text().splitlines())
    (terminal,) = [
        r["event"]["step"]
        for r in rows
        if r.get("trajectory_id") == child_id
        and "stop_reason" in r.get("event", {}).get("step", {})
    ]
    assert (terminal["start_time"], terminal["end_time"]) == (start, end)


@pytest.mark.parametrize("commit", [True, False])
async def test_compaction_charges_child_even_if_journal_replacement_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commit: bool
) -> None:
    from fast_agent.context import Context
    from fast_agent.session import SessionManager
    from fast_agent.session.journal.conversation import read_spend
    from fast_agent.session.journal.managed_compaction import Summary

    output = tmp_path / "summary.atif.jsonl"
    original = _turn("one", "1") + _turn("two", "2") + _turn("three", "3")
    agent = _FakeAgent(list(original))
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent")
    session = manager.create_session()
    agent.context = Context(session_manager=manager)

    publish = Summary.publish

    async def publish_or_fail(self, events, objects, *, install=None):
        if not commit and install is not None:
            raise OSError("journal replacement failed")
        await publish(self, events, objects, install=install)

    monkeypatch.setattr(Summary, "publish", publish_or_fail)

    class Summarizer(PassthroughLLM):
        async def _apply_prompt_provider_specific(self, *args: Any, **kwargs: Any):
            self.usage_accumulator.add_turn(_usage(10))
            return Prompt.assistant("checkpoint summary")

    agent.llm = Summarizer(name="summary")
    agent.usage_accumulator = agent.llm.usage_accumulator
    try:
        async with trace.capture_run(output):
            with trace.invocation("one", [Prompt.user("current")]):
                work = compact_conversation(agent, settings=CompactionSettings(keep_turns=1))
                if commit:
                    await work
                else:
                    with pytest.raises(OSError, match="journal replacement failed"):
                        await work
                    assert agent.message_history == original
        assert len(read_spend(session.journal.snapshot).turns) == 1
    finally:
        manager.close()
    trajectories = _rows(output, "trajectory")
    [root] = [row for row in trajectories if row["agent"]["role"] == "one"]
    [child] = [row for row in trajectories if row.get("parent_reason") == "compaction"]
    assert child["final_metrics"]["total_llm_calls"] == 1
    [session] = _rows(output, "session")
    assert session["final_metrics"]["total_llm_calls"] == 1
    steps = _rows(output, "step")
    assert [s["source"] for s in steps].count("user") == 1
    boundaries = [s["compaction"] for s in steps if "compaction" in s]
    if commit:
        assert boundaries[0]["boundary"] == "replace"
        assert boundaries[0]["extensions"]["ai.fast-agent"]["tail_messages"] == 2
        assert root["step_count"] == 2
    else:
        assert not boundaries


async def test_sibling_status_and_new_live_turn_do_not_inherit_failure(tmp_path: Path) -> None:
    output = tmp_path / "route-status.atif.jsonl"
    with pytest.raises(ValueError, match="second"):
        async with trace.capture_run(output):
            with trace.invocation("first", ["first"]):
                trace.outcome("cancelled")
            with trace.invocation("first", ["resume"]):
                with trace.invocation("routed", ["generated control text"]):
                    trace.model_returned(Prompt.assistant("done"))
            with trace.invocation("second", ["another"]):
                raise ValueError("second failed")
    statuses = {t["agent"]["role"]: t["status"] for t in _rows(output, "trajectory")}
    assert statuses == {"first": "completed", "second": "failed", "routed": "completed"}
    assert "generated control text" not in journal_path(output).read_text()
    assert "cancelled" in journal_path(output).read_text()


async def test_cancellation_during_finalization_waits_for_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "drain.atif.jsonl"
    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    resume = threading.Event()
    finish = Journal.finish

    def delayed(journal: Journal) -> None:
        loop.call_soon_threadsafe(started.set)
        assert resume.wait(5)
        finish(journal)

    async def run() -> None:
        async with trace.capture_run(output):
            trace.input_message("hello")

    monkeypatch.setattr(Journal, "finish", delayed)
    task = asyncio.create_task(run())
    await asyncio.wait_for(started.wait(), timeout=5)
    try:
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        assert not task.done()
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _rows(output, "trajectory")[0]["status"] == "completed"
