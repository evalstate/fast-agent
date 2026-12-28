"""Shared turn ownership and failure supervision for live frontends."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal
from weakref import WeakSet

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Callable

    from fast_agent.ui.live.reducer import ActivityReducer

# Tasks whose failure reporting is already owned by a supervisor/handoff chain.
# Tracked per task (never by mutating exception objects, which may be frozen or reused).
_SUPERVISED_TASKS: WeakSet[asyncio.Task[Any]] = WeakSet()


def _report_task_failure(
    task: asyncio.Task[Any],
    *,
    reducer: ActivityReducer | None,
    logger: Any,
) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is None:
        return
    logger.exception(
        "Live turn task failed",
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    if reducer is not None:
        reducer.add_notice("error", f"Turn failed: {exc}")


def supervise_turn_task(
    task: asyncio.Task[Any],
    *,
    reducer: ActivityReducer | None,
    on_done: Callable[[asyncio.Task[Any]], None],
    logger: Any,
    report_errors: bool = True,
) -> None:
    """Attach a done callback that surfaces turn failures and always runs ``on_done``."""
    _SUPERVISED_TASKS.add(task)

    def _handle_done(done_task: asyncio.Task[Any]) -> None:
        try:
            if report_errors:
                _report_task_failure(done_task, reducer=reducer, logger=logger)
        finally:
            on_done(done_task)

    task.add_done_callback(_handle_done)


class TurnOwner:
    """Single per-host owner of the active turn task, adoption, and queue drain.

    Invariants:
    - Exactly one active task handle is tracked per host.
    - A completed-but-not-yet-retired task still owns the queue (``is_busy`` stays
      True until ``_on_task_done`` retires it).
    - Retirement and starting the next queued input happen in one step.
    - Stale completions (``task is not self.active_task``) never retire or dequeue.
    - Failure reporting is owned by the original supervised task; handoff wrappers
      only report if the adopted external task was not already supervised.
    """

    def __init__(
        self,
        *,
        reducer: ActivityReducer | None,
        logger: Any,
        can_start: Callable[[], bool],
        pop_next_input: Callable[[], Any],
        create_turn_task: Callable[[Any], asyncio.Task[Any]],
        create_adopt_task: Callable[[asyncio.Task[Any]], asyncio.Task[Any]],
        can_drain: Callable[[], bool] | None = None,
        on_turn_started: Callable[[], None] | None = None,
        on_turn_retired: Callable[[], None] | None = None,
        on_idle: Callable[[], None] | None = None,
        run_in_host_context: Callable[[Callable[[], None]], None] | None = None,
    ) -> None:
        self.active_task: asyncio.Task[Any] | None = None
        self._adopted_source_task: asyncio.Task[Any] | None = None
        self._phase: Literal["idle", "starting", "active", "retiring"] = "idle"
        self._reducer = reducer
        self._logger = logger
        self._can_start = can_start
        self._can_drain = can_drain if can_drain is not None else can_start
        self._pop_next_input = pop_next_input
        self._create_turn_task = create_turn_task
        self._create_adopt_task = create_adopt_task
        self._on_turn_started = on_turn_started
        self._on_turn_retired = on_turn_retired
        self._on_idle = on_idle
        self._run_in_host_context = run_in_host_context

    @property
    def is_busy(self) -> bool:
        """True while a turn slot is starting, active, or retiring."""
        return self._phase != "idle" or self.active_task is not None

    def start(self, raw_input: Any) -> asyncio.Task[Any] | None:
        """Start a turn task as the active owner if idle and the host can start turns."""
        if self.is_busy or not self._can_start():
            return None
        self._phase = "starting"
        try:
            task = self._create_turn_task(raw_input)
        except BaseException:
            self._phase = "idle"
            raise
        self.active_task = task
        self._adopted_source_task = None
        self._phase = "active"
        supervise_turn_task(
            task,
            reducer=self._reducer,
            on_done=self._on_task_done,
            logger=self._logger,
            report_errors=True,
        )
        if self._on_turn_started is not None:
            self._on_turn_started()
        return task

    def adopt(self, external_task: asyncio.Task[Any] | None) -> asyncio.Task[Any] | None:
        """Adopt an in-flight or already-finished handed-off turn task."""
        if external_task is None:
            self.drain_if_idle()
            return None
        if self.is_busy:
            return None
        already_supervised = external_task in _SUPERVISED_TASKS
        if external_task.done():
            if not already_supervised:
                _SUPERVISED_TASKS.add(external_task)
                _report_task_failure(
                    external_task,
                    reducer=self._reducer,
                    logger=self._logger,
                )
            if self._on_turn_retired is not None:
                self._on_turn_retired()
            self.drain_if_idle()
            return None
        self._phase = "starting"
        self._adopted_source_task = external_task
        try:
            wrapper = self._create_adopt_task(external_task)
        except BaseException:
            self._adopted_source_task = None
            self._phase = "idle"
            raise
        self.active_task = wrapper
        self._phase = "active"
        supervise_turn_task(
            wrapper,
            reducer=self._reducer,
            on_done=self._on_task_done,
            logger=self._logger,
            report_errors=not already_supervised,
        )
        return wrapper

    def detach_for_handoff(self) -> asyncio.Task[Any] | None:
        """Transfer ownership of the active task for Ctrl+O mode switch."""
        source = self._adopted_source_task
        task = self.active_task
        self.active_task = None
        self._adopted_source_task = None
        self._phase = "idle"
        target = source if source is not None else task
        if target is None or target.done():
            return None
        return target

    def cancel_active(self) -> bool:
        """Cancel the active turn task (and original adopted source task, if any)."""
        cancelled = False
        source = self._adopted_source_task
        if source is not None and not source.done():
            source.cancel()
            cancelled = True
        task = self.active_task
        if task is not None and not task.done():
            task.cancel()
            cancelled = True
        return cancelled

    def drain_if_idle(self) -> bool:
        """Start the next queued input if no turn is active and the host can drain."""
        if self.is_busy or not self._can_drain():
            return False
        self._phase = "retiring"
        try:
            nxt = self._pop_next_input()
        except BaseException:
            self._phase = "idle"
            raise
        self._phase = "idle"
        if nxt is None:
            return False
        return self.start(nxt) is not None

    def _run_in_context(self, fn: Callable[[], None]) -> None:
        if self._run_in_host_context is not None:
            self._run_in_host_context(fn)
        else:
            fn()

    def _finish_retire(self, task: asyncio.Task[Any]) -> None:
        if task is not self.active_task:
            return
        self._phase = "retiring"
        self.active_task = None
        self._adopted_source_task = None
        try:
            if self._on_turn_retired is not None:
                self._on_turn_retired()
            if not self._can_drain():
                self._phase = "idle"
                return
            nxt = self._pop_next_input()
        except BaseException:
            self._phase = "idle"
            raise
        self._phase = "idle"
        if nxt is not None:
            self.start(nxt)
            return
        if self._on_idle is not None:
            self._on_idle()

    def _on_task_done(self, task: asyncio.Task[Any]) -> None:
        def _retire_and_drain() -> None:
            if task is not self.active_task:
                return
            source = self._adopted_source_task
            if source is not None and not source.done():
                # The wrapper finished (e.g. cancelled before its first step) while
                # the original adopted turn is still running; hold the slot until
                # the original task actually terminates.
                source.add_done_callback(
                    lambda _src: self._run_in_context(lambda: self._finish_retire(task))
                )
                return
            self._finish_retire(task)

        self._run_in_context(_retire_and_drain)
