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


@pytest.mark.asyncio
async def test_stream_command_exit_wakes_pending_input_without_a_tick() -> None:
    received = False

    class IdleInput(asyncio.Queue[bytes | None]):
        async def get(self) -> bytes | None:
            nonlocal received
            # Slash commands finish in a separate task while run() awaits input.
            asyncio.get_running_loop().call_soon(session.request_exit)
            chunk = await super().get()
            received = True
            return chunk

    session = StreamSession(
        SessionActivityStore(), output_stream=io.StringIO(), input_queue=IdleInput()
    )
    assert await asyncio.wait_for(session.run(), timeout=2) == "command_exit"
    assert received, "the pending read timed out instead of waking on exit"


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
async def test_supervise_turn_task_deduplicates_handed_off_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Ctrl+O adopt_turn_task re-raising a supervised task emits one notice and one traceback."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    buf = io.StringIO()
    renderer = PrimaryStreamRenderer(buf)
    gate = asyncio.Event()

    async def boom_submit(_payload: Any) -> int:
        await gate.wait()
        raise RuntimeError("handoff boom")

    source = StreamSession(
        store,
        reducer=reducer,
        submit_turn=boom_submit,
        renderer=renderer,
        output_stream=buf,
    )
    test_logger = logging.getLogger("test.turn_supervisor.handoff")
    source._turn_owner._logger = test_logger
    source._running = True
    source._suspended_for_overlay = True
    source._start_turn("go")
    inner_task = source._turn_owner.detach_for_handoff()
    assert inner_task is not None

    target = StreamSession(
        store,
        reducer=reducer,
        submit_turn=None,
        renderer=PrimaryStreamRenderer(io.StringIO()),
        output_stream=io.StringIO(),
    )
    target._turn_owner._logger = test_logger
    target._running = True
    target._suspended_for_overlay = True

    with caplog.at_level(logging.ERROR, logger="test.turn_supervisor.handoff"):
        target.adopt_turn_task(inner_task)
        wrapper = target._active_turn_task
        assert wrapper is not None
        gate.set()
        await asyncio.gather(inner_task, wrapper, return_exceptions=True)
        await asyncio.sleep(0)

    error_notices = [
        item
        for item in store.pre_turn_notices
        if isinstance(item, LifecycleNoticeItem)
        and item.kind == "error"
        and "handoff boom" in item.message
    ]
    assert len(error_notices) == 1
    assert error_notices[0].count == 1
    assert len(caplog.records) == 1
    assert target._active_turn_task is None


@pytest.mark.asyncio
async def test_frozen_exception_is_reported_without_mutating_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from fast_agent.patch.errors import InvalidPatchError

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    loop = asyncio.get_running_loop()
    loop_errors: list[BaseException] = []
    orig_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx["exception"]))
    finished = asyncio.Event()
    test_logger = logging.getLogger("test.turn_supervisor.frozen")

    async def fail() -> None:
        raise InvalidPatchError("original error")

    try:
        with caplog.at_level(logging.ERROR, logger="test.turn_supervisor.frozen"):
            task = asyncio.create_task(fail())
            supervise_turn_task(
                task,
                reducer=reducer,
                logger=test_logger,
                on_done=lambda _t: finished.set(),
            )
            await asyncio.wait_for(finished.wait(), timeout=2.0)
    finally:
        loop.set_exception_handler(orig_handler)

    assert loop_errors == []
    assert len(caplog.records) == 1
    notices = _notice_texts(store)
    assert any(
        level == "error" and "Turn failed: original error" in text for level, text in notices
    )


@pytest.mark.asyncio
async def test_reused_exception_instance_reports_once_per_independent_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    shared_exc = RuntimeError("reused error")
    done_count = 0
    both_done = asyncio.Event()
    test_logger = logging.getLogger("test.turn_supervisor.reused")

    def on_done(_t: asyncio.Task[Any]) -> None:
        nonlocal done_count
        done_count += 1
        if done_count == 2:
            both_done.set()

    async def fail() -> None:
        raise shared_exc

    with caplog.at_level(logging.ERROR, logger="test.turn_supervisor.reused"):
        t1 = asyncio.create_task(fail())
        t2 = asyncio.create_task(fail())
        supervise_turn_task(t1, reducer=reducer, on_done=on_done, logger=test_logger)
        supervise_turn_task(t2, reducer=reducer, on_done=on_done, logger=test_logger)
        await asyncio.wait_for(both_done.wait(), timeout=2.0)

    assert len(caplog.records) == 2
    matching = [
        item
        for item in store.pre_turn_notices
        if isinstance(item, LifecycleNoticeItem)
        and item.kind == "error"
        and "reused error" in item.message
    ]
    assert sum(item.count for item in matching) == 2


@pytest.mark.asyncio
async def test_finding8_stream_handoff_drains_queue_when_transferred_task_already_finished() -> (
    None
):
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    received: list[Any] = []
    drained = asyncio.Event()

    async def submit(payload: Any) -> int:
        received.append(payload)
        drained.set()
        return 0

    finished_task = asyncio.create_task(asyncio.sleep(0))
    await finished_task
    assert finished_task.done()

    reducer.enqueue_input(
        QueuedInputMessage(
            queue_id="q-1",
            source="user",
            sender=None,
            text="queued-for-stream",
        )
    )

    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=submit,
        renderer=PrimaryStreamRenderer(io.StringIO()),
        output_stream=io.StringIO(),
    )
    session._running = True
    session._suspended_for_overlay = True
    session.adopt_turn_task(finished_task)

    await asyncio.wait_for(drained.wait(), timeout=2.0)
    await asyncio.sleep(0)
    assert received == ["queued-for-stream"]
    assert store.queued_inputs == []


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


@pytest.mark.asyncio
async def test_m8_stream_store_notification_during_start_queues_instead_of_parallel_turn() -> None:
    """M8: Re-entering submit_or_enqueue from a synchronous store listener queues, never runs parallel."""
    store = SessionActivityStore()
    buf = io.StringIO()
    runs: list[str] = []
    release_first = asyncio.Event()
    second_done = asyncio.Event()

    async def submit(prompt: Any) -> int:
        runs.append(str(prompt))
        if prompt == "first":
            await release_first.wait()
        elif prompt == "second":
            second_done.set()
        return 0

    stream = StreamSession(
        store,
        reducer=ActivityReducer(store),
        submit_turn=submit,
        renderer=PrimaryStreamRenderer(buf),
        output_stream=buf,
    )
    stream._running = True
    stream._suspended_for_overlay = True
    fired = False

    def listener(_version: int) -> None:
        nonlocal fired
        if not fired:
            fired = True
            stream.submit_or_enqueue("second")

    unsub = store.subscribe(listener)
    try:
        stream.submit_or_enqueue("first")
        await asyncio.sleep(0)
        assert runs == ["first"]
        assert [m.text for m in store.queued_inputs] == ["second"]
        release_first.set()
        await asyncio.wait_for(second_done.wait(), timeout=2.0)
        assert runs == ["first", "second"]
    finally:
        unsub()
        release_first.set()


@pytest.mark.asyncio
async def test_m8_cancel_adopted_turn_before_wrapper_step_cancels_original_and_waits_to_drain() -> (
    None
):
    """M8: Cancelling an adopted turn cancels the original task and drains only after it finishes."""
    store = SessionActivityStore()
    buf = io.StringIO()
    started_next = asyncio.Event()
    release_cleanup = asyncio.Event()
    original_done_when_next_started: list[bool] = []

    async def original_turn() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release_cleanup.wait()
            raise

    old = asyncio.create_task(original_turn())
    await asyncio.sleep(0)

    async def submit(_payload: Any) -> int:
        original_done_when_next_started.append(old.done())
        started_next.set()
        return 0

    stream = StreamSession(
        store,
        reducer=ActivityReducer(store),
        submit_turn=submit,
        renderer=PrimaryStreamRenderer(buf),
        output_stream=buf,
    )
    stream._suspended_for_overlay = True
    stream._running = True
    stream.adopt_turn_task(old)
    stream.submit_or_enqueue("next")
    assert stream.cancel_active_turn() is True
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    # Original task was cancelled, and next turn has NOT drained while original is still cleaning up.
    assert old.cancelling() > 0 or old.cancelled()
    assert not started_next.is_set()

    release_cleanup.set()
    await asyncio.wait_for(started_next.wait(), timeout=2.0)
    assert original_done_when_next_started == [True]
    assert old.done()


@pytest.mark.asyncio
async def test_m8_workbench_teardown_cancels_unadopted_handed_off_task() -> None:
    """M8: Teardown before mount/adoption still cancels _initial_adopted_turn_task."""
    from contextlib import suppress

    from fast_agent.ui.live.workbench_app import WorkbenchApp

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    handed_off = asyncio.create_task(asyncio.Event().wait())
    await asyncio.sleep(0)
    app = WorkbenchApp(store=store, reducer=reducer, adopted_turn_task=handed_off)
    app._begin_shutdown()
    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(handed_off, timeout=2.0)
    assert handed_off.cancelled()
