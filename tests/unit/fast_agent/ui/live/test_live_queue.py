"""Live queue behavior across both frontend hosts and the continuation boundary."""

from __future__ import annotations

import asyncio
import io
from typing import TYPE_CHECKING

import pytest
from mcp_types import TextContent
from rich.text import Text

from fast_agent.constants import MCP_EVENTS_BLOCK_META, MCP_TASKS_BLOCK_META
from fast_agent.mcp.background_wake import TASK_MESSAGE_PREAMBLE
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.ui.live.command_io import create_queue_sheet
from fast_agent.ui.live.controller import BoundWakePayload
from fast_agent.ui.live.host_services import make_wake_queued_input
from fast_agent.ui.live.model import QueuedInputMessage, SessionActivityStore
from fast_agent.ui.live.queue_preview import queue_preview
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.sheet_host import KeyEvent, TextEvent
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.widgets import QueuedInputBar
from fast_agent.ui.live.workbench_app import WorkbenchApp

if TYPE_CHECKING:
    from collections.abc import Callable

PEER = '<hc from="peer">peer report</hc>'
FALLBACK = "<hc>content that only looks like herdr</hc>"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "head",
    [
        QueuedInputMessage("c", "user", None, "/model"),
        QueuedInputMessage("a", "user", None, "Look at ^picture.png"),
        QueuedInputMessage("n", "user", None, "Later", new_turn_only=True),
        QueuedInputMessage("p", "hc_peer", "peer", PEER),
        QueuedInputMessage("w", "mcp_wake", None, "wake"),
    ],
)
async def test_live_steering_waits_for_plain_text_at_queue_head(head: QueuedInputMessage) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    draft = QueuedInputMessage("d", "user", None, "Go left")
    reducer.enqueue_input(draft)
    # Restoring an earlier draft must not let this steer skip the head.
    reducer.insert_queued_input(0, head)
    waiting = asyncio.create_task(reducer.reserve_steer())
    await asyncio.sleep(0)
    assert not waiting.done()
    assert reducer.remove_queued_input(0) == head
    message = await asyncio.wait_for(waiting, timeout=2)
    assert message.text == "Go left"
    assert not store.can_steer
    assert store.queued_inputs == [draft]
    assert reducer.remove_queued_input_by_id("d") is None
    message.restore()
    assert store.queued_inputs == [draft]
    assert reducer.remove_queued_input_by_id("d") == draft


@pytest.mark.asyncio
async def test_queue_choice_survives_tool_results_and_later_toggles() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    assert reducer.toggle_steering() is None
    turn = reducer.begin_turn("Start", agent_name="coder")
    turn.accepts_mid_turn_input = True
    assert store.steering_choice == "steer"
    reducer.enqueue_input(QueuedInputMessage("first", "user", None, "After the tool"))
    reducer.toggle_steering()
    assert store.steering_choice == "queue"
    reducer.enqueue_input(QueuedInputMessage("next", "user", None, "After the turn"))

    assert reducer.take_mid_turn_messages() == ["After the tool"]
    assert reducer.take_mid_turn_messages() == []
    # Dropping and restoring a queued draft must preserve its original policy.
    saved = reducer.remove_queued_input(0)
    assert saved is not None
    reducer.toggle_steering()
    assert store.steering_choice == "steer"
    reducer.insert_queued_input(0, saved)
    waiting = asyncio.create_task(reducer.reserve_steer())
    try:
        await asyncio.sleep(0)
        assert not waiting.done()
        assert reducer.take_mid_turn_messages() == []
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
    reducer.end_turn()
    assert reducer.pop_next_queued_text() == "After the turn"
    assert not store.queued_inputs


def test_removing_a_blocker_cannot_promote_a_followup_to_a_steer() -> None:
    reducer = ActivityReducer(SessionActivityStore())
    reducer.begin_turn("Start").accepts_mid_turn_input = True
    reducer.enqueue_input(QueuedInputMessage("cmd", "user", None, "/model"))
    assert reducer.store.steering_choice is None
    reducer.enqueue_input(QueuedInputMessage("later", "user", None, "Later"))
    reducer.remove_queued_input(0)
    assert reducer.take_mid_turn_messages() == []
    assert reducer.pop_next_queued_text() == "Later"
    assert reducer.store.steering_choice == "steer"


def test_unapplied_updates_do_not_steer_an_unrelated_followup() -> None:
    reducer = ActivityReducer(SessionActivityStore())
    reducer.begin_turn("Start").accepts_mid_turn_input = True
    reducer.enqueue_input(QueuedInputMessage("a", "user", None, "First"))
    reducer.enqueue_input(QueuedInputMessage("b", "user", None, "Second"))
    reducer.end_turn()
    assert reducer.pop_next_queued_text() == "First"
    reducer.begin_turn("First").accepts_mid_turn_input = True
    assert reducer.take_mid_turn_messages() == []
    assert reducer.pop_next_queued_text() == "Second"


def _fallback_wake() -> PromptMessageExtended:
    return PromptMessageExtended(role="user", content=[TextContent(type="text", text=FALLBACK)])


def test_queue_preview_uses_mcp_metadata_and_sanitizes_both_sender_and_body() -> None:
    wake = BoundWakePayload(
        PromptMessageExtended(
            role="user",
            content=[
                TextContent(
                    type="text",
                    text=(
                        f'{TASK_MESSAGE_PREAMBLE}\n\n<mcp-task server="demo">\n'
                        "finished\x1b[31m!\nsecond line\n</mcp-task>"
                    ),
                    meta={
                        MCP_TASKS_BLOCK_META: {
                            "items": [{"server": "demo", "tool": "job", "taskId": "tsk_1"}],
                        }
                    },
                )
            ],
        ),
        target_agent="dev",
    )
    queued = make_wake_queued_input("task", wake)

    assert queued.source == "mcp_wake"
    assert queue_preview(queued) == "MCP tasks · demo/job: tsk_1 finished! second line"
    assert queued.payload is wake

    peer = make_wake_queued_input("peer", '<hc from="peer\x1b[31m\nname"> hi\n there!</hc>')
    notice = make_wake_queued_input("notice", "<hc>plain notice</hc>")
    assert queue_preview(peer) == "peer name: hi there!"
    assert queue_preview(notice) == "hc: plain notice"
    assert (
        queue_preview(QueuedInputMessage("draft", "user", None, " hi\u2028there "))
        == "you: hi there"
    )


@pytest.mark.asyncio
async def test_event_queue_previews_follow_disclosure_without_changing_delivery() -> None:
    from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer

    wake = BoundWakePayload(
        PromptMessageExtended(
            role="user",
            content=[
                TextContent(
                    type="text",
                    text='<mcp-event>\n{"payload": "touchdown"}\n</mcp-event>',
                    meta={
                        MCP_EVENTS_BLOCK_META: {"items": [{"server": "lander", "name": "radio"}]}
                    },
                )
            ],
        ),
        target_agent="dev",
    )
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    queued = make_wake_queued_input("event", wake)
    assert queue_preview(queued) == "MCP events · lander/radio"
    stream = PrimaryStreamRenderer(io.StringIO(), cols=100, no_color=True)
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(100, 30)):
        reducer.enqueue_input(queued, notify=False)
        bar = app.query_one("#queued-bar", QueuedInputBar)
        for mode in ("minimal", "detail", "calm"):
            stream.disclosure = mode
            [(line, _)] = stream._format_queued_lines(store)
            app.set_disclosure(mode)
            assert isinstance(bar.content, Text)
            for preview in (line, bar.content.plain):
                assert "MCP events · lander/radio" in preview
                assert ("touchdown" in preview) == (mode == "detail")

        frame = create_queue_sheet(store, reducer).frame()
        assert "touchdown" not in frame.rows[0].label
        assert frame.detail is not None
        assert any("touchdown" in row.plain for row in frame.detail.lines)
        assert reducer.pop_next_queued_input() is wake


@pytest.mark.parametrize("use_reducer", [True, False])
def test_undo_restores_before_surviving_successor_and_new_arrival(use_reducer: bool) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    peer = make_wake_queued_input("peer", PEER)
    dropped = QueuedInputMessage("dropped", "user", None, "restore me")
    wake = _fallback_wake()
    queued_wake = make_wake_queued_input("wake", wake)
    for item in (peer, dropped, queued_wake):
        reducer.enqueue_input(item)

    sheet = create_queue_sheet(store, reducer if use_reducer else None)
    sheet.handle(KeyEvent("down"))
    sheet.handle(TextEvent("d"))
    for key in (KeyEvent("enter"), KeyEvent("delete"), TextEvent("D")):
        step = sheet.handle(key)
        assert step is not None and not step.done
        assert store.queued_inputs == [peer, queued_wake]

    # A continuation may drain Herdr reports but must stop at the structured wake.
    assert reducer.take_mid_turn_messages() == [PEER]
    assert reducer.pop_next_queued_text() is None
    late = QueuedInputMessage("late", "user", None, "/defer")
    reducer.enqueue_input(late)
    sheet.handle(TextEvent("u"))
    sheet.handle(TextEvent("u"))  # One restore per drop.

    assert store.queued_inputs == [dropped, queued_wake, late]
    assert store.queued_inputs[0] is dropped
    assert sheet.frame().cursor == 0
    assert reducer.pop_next_queued_input() == "restore me"
    assert reducer.pop_next_queued_input() is wake
    assert reducer.pop_next_queued_input() == "/defer"


async def _wait_for(predicate: Callable[[], bool]) -> None:
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_stream_queue_rail_and_live_undo_via_terminal_input() -> None:
    store = SessionActivityStore()
    output = io.StringIO()
    keys: asyncio.Queue[bytes | None] = asyncio.Queue()
    release = asyncio.Event()
    deliveries: list[object] = []

    async def submit(payload: object) -> int:
        deliveries.append(payload)
        if len(deliveries) == 1:
            await release.wait()
        return 0

    # Exercise the reducer-free host path; queue mutations and drain must still work.
    session = StreamSession(
        store, submit_turn=submit, output_stream=output, input_queue=keys, cols=100, rows=30
    )
    runner = asyncio.create_task(session.run())
    try:
        keys.put_nowait(b"initial\r")
        await _wait_for(lambda: deliveries == ["initial"])

        wake = _fallback_wake()
        session.submit_or_enqueue(PEER)
        session.dispatch_wake_payload(wake)
        session.submit_or_enqueue("draft")
        assert [item.source for item in store.queued_inputs] == ["hc_peer", "mcp_wake", "user"]
        for preview in ("peer: peer report", f"MCP wake: {FALLBACK}", "+1 more queued"):
            await _wait_for(lambda: preview in output.getvalue())

        keys.put_nowait(b"\x1bq")
        await _wait_for(lambda: session._active_sheet is not None)
        keys.put_nowait(b"\x1b[B\x1b[Bd")
        await _wait_for(lambda: len(store.queued_inputs) == 2)
        session.submit_or_enqueue("late arrival")
        keys.put_nowait(b"u")
        await _wait_for(lambda: len(store.queued_inputs) == 4)
        assert [item.text for item in store.queued_inputs] == [
            PEER,
            FALLBACK,
            "draft",
            "late arrival",
        ]

        keys.put_nowait(b"\x1b")
        await _wait_for(lambda: session._active_sheet is None)
        release.set()
        await _wait_for(lambda: len(deliveries) == 5)
        assert deliveries == ["initial", PEER, wake, "draft", "late arrival"]
        assert deliveries[2] is wake
        assert not store.queued_inputs
    finally:
        release.set()
        keys.put_nowait(None)
        await asyncio.wait_for(runner, timeout=3)


@pytest.mark.asyncio
async def test_workbench_queue_rail_and_live_undo_via_keyboard() -> None:
    store = SessionActivityStore()
    release = asyncio.Event()
    deliveries: list[object] = []

    async def send(payload: object, _agent: str) -> None:
        deliveries.append(payload)
        if len(deliveries) == 1:
            await release.wait()

    app = WorkbenchApp(
        store=store, reducer=ActivityReducer(store), send_func=send, default_agent="dev"
    )
    async with app.run_test(size=(100, 30)) as pilot:
        app._enqueue_or_run("initial")
        await _wait_for(lambda: deliveries == ["initial"])
        try:
            wake = _fallback_wake()
            app._enqueue_or_run(PEER)
            app.dispatch_wake_payload(wake)
            app._enqueue_or_run("draft")
            await pilot.pause()

            bar = app.query_one("#queued-bar", QueuedInputBar)
            assert bar.display and bar.size.height == 3
            content = bar.content
            assert isinstance(content, Text)
            assert [line.split(" ", 1)[1] for line in content.plain.splitlines()] == [
                "peer: peer report",
                f"MCP wake: {FALLBACK}",
                "+1 more queued",
            ]

            await pilot.press("alt+q", "down", "down", "d")
            assert len(store.queued_inputs) == 2
            app._enqueue_or_run("late arrival")
            await pilot.press("u")
            assert [item.text for item in store.queued_inputs] == [
                PEER,
                FALLBACK,
                "draft",
                "late arrival",
            ]

            await pilot.press("escape")
        finally:
            release.set()
        await _wait_for(lambda: len(deliveries) == 5)
        assert deliveries == ["initial", PEER, wake, "draft", "late arrival"]
        assert deliveries[2] is wake
        assert not store.queued_inputs
