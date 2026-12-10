from __future__ import annotations

import asyncio
import errno
import io
import logging
from typing import Any

import pytest

from fast_agent.types import PromptMessageExtended
from fast_agent.ui.live.controller import LiveSessionController
from fast_agent.ui.live.model import (
    LifecycleNoticeItem,
    QueuedInputMessage,
    SessionActivityStore,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.turn_supervisor import supervise_turn_task


def _notice_texts(store: SessionActivityStore) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in store.pre_turn_notices:
        if isinstance(item, LifecycleNoticeItem):
            out.append((item.kind, item.message))
    for turn in store.turns:
        for item in turn.items:
            if isinstance(item, LifecycleNoticeItem):
                out.append((item.kind, item.message))
    return out


@pytest.mark.asyncio
async def test_supervise_turn_task_logs_adds_error_notice_and_calls_on_done(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    done_tasks: list[asyncio.Task[Any]] = []
    test_logger = logging.getLogger("test.turn_supervisor")

    async def boom() -> int:
        raise RuntimeError("boom in supervised task")

    with caplog.at_level(logging.ERROR, logger="test.turn_supervisor"):
        task = asyncio.create_task(boom())
        supervise_turn_task(
            task,
            reducer=reducer,
            on_done=done_tasks.append,
            logger=test_logger,
        )
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)

    assert done_tasks == [task]
    notices = _notice_texts(store)
    assert any(
        level == "error" and "Turn failed: boom in supervised task" in text
        for level, text in notices
    )
    assert any("Live turn task failed" in rec.getMessage() for rec in caplog.records)


@pytest.mark.asyncio
async def test_supervise_turn_task_ignores_cancellation_and_calls_on_done(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    done_tasks: list[asyncio.Task[Any]] = []
    test_logger = logging.getLogger("test.turn_supervisor.cancel")

    async def hang() -> int:
        await asyncio.sleep(10)
        return 0

    with caplog.at_level(logging.ERROR, logger="test.turn_supervisor.cancel"):
        task = asyncio.create_task(hang())
        supervise_turn_task(
            task,
            reducer=reducer,
            on_done=done_tasks.append,
            logger=test_logger,
        )
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)

    assert done_tasks == [task]
    assert _notice_texts(store) == []
    assert caplog.records == []


def test_controller_pop_next_queued_input_preserves_payload_and_legacy_text() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    ctrl = LiveSessionController(store=store, reducer=reducer, current_agent="dev")

    wake_payload = PromptMessageExtended(role="user", content=[])
    ctrl.enqueue_input(
        QueuedInputMessage(queue_id="q1", source="hc_notice", sender=None, text="notice-a")
    )
    ctrl.enqueue_input(
        QueuedInputMessage(
            queue_id="q2",
            source="hc_notice",
            sender=None,
            text="[background wake]",
            payload=wake_payload,
        )
    )
    ctrl.enqueue_input(
        QueuedInputMessage(queue_id="q3", source="user", sender=None, text="plain-text")
    )

    # Text-only hc_notice does not swallow the following payload item.
    assert ctrl.pop_next_queued_input() == "notice-a"
    assert ctrl.pop_next_queued_input() is wake_payload
    assert ctrl.pop_next_queued_text() == "plain-text"
    assert ctrl.pop_next_queued_input() is None


@pytest.mark.asyncio
async def test_stream_dispatch_wake_payload_enqueues_full_payload_while_turn_active() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    buf = io.StringIO()
    renderer = PrimaryStreamRenderer(buf)
    received: list[Any] = []
    first_turn_release = asyncio.Event()
    second_turn_done = asyncio.Event()

    async def fake_submit(payload: Any) -> int:
        received.append(payload)
        if len(received) == 1:
            await first_turn_release.wait()
        else:
            second_turn_done.set()
        return 0

    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=fake_submit,
        renderer=renderer,
        output_stream=buf,
    )
    session._running = True
    session._suspended_for_overlay = True

    session._start_turn("user-turn-1")
    assert session.is_turn_active

    wake_payload = PromptMessageExtended(role="user", content=[])
    session.dispatch_wake_payload(wake_payload)
    assert len(store.queued_inputs) == 1
    assert store.queued_inputs[0].payload is wake_payload

    first_turn_release.set()
    await asyncio.wait_for(second_turn_done.wait(), timeout=2.0)
    await asyncio.sleep(0)

    assert len(received) == 2
    assert received[0] == "user-turn-1"
    assert received[1] is wake_payload
    assert store.queued_inputs == []


@pytest.mark.asyncio
async def test_stream_on_turn_done_surfaces_exception_and_drains_queue() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    buf = io.StringIO()
    renderer = PrimaryStreamRenderer(buf)
    seen: list[Any] = []
    second_done = asyncio.Event()

    async def flaky_submit(payload: Any) -> int:
        seen.append(payload)
        if payload == "boom":
            raise RuntimeError("boom in stream submit")
        second_done.set()
        return 0

    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=flaky_submit,
        renderer=renderer,
        output_stream=buf,
    )
    session._running = True
    session._suspended_for_overlay = True

    session._start_turn("boom")
    session._enqueue_input("after-boom", source="user", sender=None)
    await asyncio.wait_for(second_done.wait(), timeout=2.0)
    await asyncio.sleep(0)

    assert seen == ["boom", "after-boom"]
    assert session._active_turn_task is None
    notices = _notice_texts(store)
    assert any(
        level == "error" and "Turn failed: boom in stream submit" in text for level, text in notices
    )


@pytest.mark.asyncio
async def test_stream_adopt_turn_task_surfaces_exception() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    buf = io.StringIO()
    renderer = PrimaryStreamRenderer(buf)

    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=None,
        renderer=renderer,
        output_stream=buf,
    )
    session._running = True
    session._suspended_for_overlay = True

    async def failing_external() -> int:
        await asyncio.sleep(0)
        raise RuntimeError("adopted turn boom")

    external = asyncio.create_task(failing_external())
    session.adopt_turn_task(external)
    wrapper = session._active_turn_task
    assert wrapper is not None
    await asyncio.gather(wrapper, return_exceptions=True)
    await asyncio.sleep(0)

    assert session._active_turn_task is None
    notices = _notice_texts(store)
    assert any(
        level == "error" and "Turn failed: adopted turn boom" in text for level, text in notices
    )


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable"),
        lambda: InterruptedError(errno.EINTR, "Interrupted system call"),
    ],
    ids=["blocking-io", "interrupted"],
)
def test_stream_write_raw_and_redraw_ignore_transient_io_errors(exc_factory: Any) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    class TransientStream(io.StringIO):
        def write(self, s: str) -> int:
            raise exc_factory()

    stream = TransientStream()
    renderer = PrimaryStreamRenderer(stream)
    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=None,
        renderer=renderer,
        output_stream=stream,
    )

    session._write_raw("test")
    assert session._tty_hung_up is False
    assert session._exit_reason is None
    assert session._should_exit is False

    session._redraw_now(force=True)
    assert session._tty_hung_up is False
    assert session._exit_reason is None
    assert session._should_exit is False


@pytest.mark.parametrize(
    "hangup_errno",
    [errno.EPIPE, errno.EIO, errno.ENXIO, errno.EBADF, errno.ECONNRESET],
)
def test_stream_write_raw_triggers_hangup_only_on_tty_hangup_errnos(hangup_errno: int) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    class HangupStream(io.StringIO):
        def write(self, s: str) -> int:
            raise OSError(hangup_errno, "tty gone")

    stream = HangupStream()
    renderer = PrimaryStreamRenderer(stream)
    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=None,
        renderer=renderer,
        output_stream=stream,
    )

    session._write_raw("test")
    assert session._tty_hung_up is True
    assert session._exit_reason == "terminal_hangup"
    assert session._should_exit is True


def test_stream_write_raw_and_redraw_reraise_non_hangup_oserror() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    class PermissionStream(io.StringIO):
        def write(self, s: str) -> int:
            raise PermissionError(errno.EACCES, "permission denied")

    stream = PermissionStream()
    renderer = PrimaryStreamRenderer(stream)
    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=None,
        renderer=renderer,
        output_stream=stream,
    )

    with pytest.raises(PermissionError):
        session._write_raw("test")
    assert session._tty_hung_up is False

    with pytest.raises(PermissionError):
        session._redraw_now(force=True)
    assert session._tty_hung_up is False


def test_stream_redraw_does_not_mask_oserror_from_line_builders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    buf = io.StringIO()
    renderer = PrimaryStreamRenderer(buf)
    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=None,
        renderer=renderer,
        output_stream=buf,
    )

    def broken_builder(*_args: Any, **_kwargs: Any) -> list[Any]:
        raise OSError(errno.EPIPE, "unrelated builder error")

    monkeypatch.setattr(session, "_build_composer_lines", broken_builder)

    with pytest.raises(OSError, match="unrelated builder error"):
        session._redraw_now(force=True)
    assert session._tty_hung_up is False
    assert session._should_exit is False


@pytest.mark.asyncio
async def test_supervise_turn_task_deduplicates_handed_off_exception() -> None:
    """Ctrl+O adopt_turn_task re-raising a supervised task must emit only one error notice."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    buf = io.StringIO()
    renderer = PrimaryStreamRenderer(buf)
    done_calls: list[str] = []

    async def boom_submit(_payload: Any) -> int:
        await asyncio.sleep(0)
        raise RuntimeError("handoff boom")

    source = StreamSession(
        store,
        reducer=reducer,
        submit_turn=boom_submit,
        renderer=renderer,
        output_stream=buf,
    )
    source._running = True
    source._suspended_for_overlay = True
    source._start_turn("go")
    inner_task = source._active_turn_task
    assert inner_task is not None

    async def adopting_wrapper() -> None:
        await inner_task

    wrapper = asyncio.create_task(adopting_wrapper())
    supervise_turn_task(
        wrapper,
        reducer=reducer,
        on_done=lambda _t: done_calls.append("wrapper"),
        logger=logging.getLogger(__name__),
    )
    await asyncio.gather(inner_task, wrapper, return_exceptions=True)
    await asyncio.sleep(0)

    error_notices = [
        text for level, text in _notice_texts(store) if level == "error" and "handoff boom" in text
    ]
    assert len(error_notices) == 1
    assert done_calls == ["wrapper"]


def test_mid_turn_injection_preserves_structured_wake_payload_and_queue_sheet_is_read_only() -> (
    None
):
    """Structured queued wake payloads must not be flattened by mid-turn injection or QueueSheet."""
    from fast_agent.ui.live.command_io import create_queue_sheet
    from fast_agent.ui.live.sheet_host import KeyEvent

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    wake_payload = PromptMessageExtended(role="user", content=[])

    reducer.enqueue_input(
        QueuedInputMessage(
            queue_id="q-wake",
            source="hc_notice",
            sender=None,
            text="[background event]",
            payload=wake_payload,
        )
    )

    assert reducer.take_mid_turn_messages() == []
    assert len(store.queued_inputs) == 1

    sheet = create_queue_sheet(store, reducer)
    frame = sheet.frame()
    assert len(frame.rows) == 1
    assert "[background event]" in frame.rows[0].label

    # Attempting to edit or drop a queued wake payload item must not remove or flatten it.
    step_edit = sheet.handle(KeyEvent(name="enter"))
    assert step_edit is not None and not step_edit.done
    step_drop = sheet.handle(KeyEvent(name="delete"))
    assert step_drop is not None and not step_drop.done
    assert len(store.queued_inputs) == 1
    assert reducer.pop_next_queued_input() is wake_payload
