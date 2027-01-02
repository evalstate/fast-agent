"""Synchronous event-loop runner for CLI requests."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from fast_agent.cli.asyncio_utils import set_asyncio_exception_handler
from fast_agent.core.exit_status import block_fast_exit, exit_status, mark_exit_ready
from fast_agent.integrations.herdr_lifecycle import release_agent
from fast_agent.integrations.program_resume import (
    capture_program_resume_token,
    deactivate_program_resume,
)
from fast_agent.ui.interactive_diagnostics import write_interactive_trace
from fast_agent.ui.startup_screen import startup_screen_scope
from fast_agent.utils.async_utils import configure_uvloop, create_event_loop, ensure_event_loop

if TYPE_CHECKING:
    from collections.abc import Generator
    from contextlib import AsyncExitStack

    from .run_request import AgentRunRequest

CTRL_C_CANCEL_MESSAGE = "fast-agent.ctrl_c"

# Runner-owned count of pending Ctrl+C cancellation requests per task.
# Recovery consumes at most one runner-owned request and never clears
# unrelated (external/shutdown) cancellations.
_RUNNER_CTRL_C_PENDING: WeakKeyDictionary[asyncio.Task[Any], int] = WeakKeyDictionary()


def request_runner_ctrl_c_cancel(task: asyncio.Task[Any]) -> None:
    """Record a runner-owned Ctrl+C interrupt request and cancel ``task`` once."""
    _RUNNER_CTRL_C_PENDING[task] = _RUNNER_CTRL_C_PENDING.get(task, 0) + 1
    task.cancel(CTRL_C_CANCEL_MESSAGE)


def listen_for_plain_repl_interrupts(stack: AsyncExitStack) -> None:
    """Deliver cooked-terminal Ctrl+C to the input task at an event-loop boundary."""
    if (
        os.name != "posix"
        or not sys.stdin.isatty()
        or threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGINT) is not signal.default_int_handler
    ):
        return
    # An asynchronous KeyboardInterrupt inside a finalizer can be discarded
    # or interrupt reader registration, leaving the next prompt without input.
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert task is not None
    loop.add_signal_handler(signal.SIGINT, request_runner_ctrl_c_cancel, task)
    stack.callback(loop.remove_signal_handler, signal.SIGINT)


def consume_runner_ctrl_c_cancel(task: asyncio.Task[Any] | None) -> bool:
    """Consume one runner-owned Ctrl+C request on ``task``.

    Returns True only when the runner owned a pending Ctrl+C request and
    uncancelling that single request leaves no other cancellation pending.
    """
    if task is None:
        return False
    pending = _RUNNER_CTRL_C_PENDING.get(task, 0)
    if pending <= 0:
        return False
    if pending == 1:
        _RUNNER_CTRL_C_PENDING.pop(task, None)
    else:
        _RUNNER_CTRL_C_PENDING[task] = pending - 1
    remaining = task.uncancel()
    return remaining == 0


def _should_convert_keyboard_interrupt_to_task_cancel(request: "AgentRunRequest") -> bool:
    """Return True when runner-level Ctrl+C should cancel the interactive task.

    In interactive REPL mode, a single Ctrl+C should cancel the active turn and
    let the session recover. If ``run_until_complete`` surfaces a raw
    ``KeyboardInterrupt`` first, convert that signal into ``main_task.cancel()``
    so the interactive stack can handle it as an in-flight turn cancellation
    instead of immediately tearing down the entire loop.
    """
    return request.mode == "interactive" and request.is_repl


def _run_task_with_optional_timeout(
    loop: asyncio.AbstractEventLoop,
    main_task: asyncio.Task[None],
    timeout_seconds: int | None,
) -> None:
    if timeout_seconds is None:
        loop.run_until_complete(main_task)
        return
    loop.run_until_complete(asyncio.wait_for(main_task, timeout=timeout_seconds))


def _timeout_seconds_for_request(request: "AgentRunRequest") -> int | None:
    """Return the process-level timeout for requests that are expected to finish."""
    if request.is_repl:
        return None
    return request.timeout_seconds


@contextmanager
def _best_effort_cleanup() -> Generator[None]:
    # Preserve the runner's best-effort cleanup even on cancellation, but do
    # not let a suppressed exception qualify for the process exit shortcut.
    try:
        yield
    except BaseException:
        block_fast_exit("runner.cleanup")


@startup_screen_scope()
def run_request(request: AgentRunRequest) -> None:
    """Run an agent request with CLI-compatible loop lifecycle semantics."""
    from .agent_setup import run_agent_request

    capture_program_resume_token()
    configure_uvloop()

    loop = ensure_event_loop()
    if loop.is_running():
        loop = create_event_loop()
    set_asyncio_exception_handler(loop)

    exit_code: int | None = None
    main_task = loop.create_task(run_agent_request(request))
    try:
        write_interactive_trace("cli.runner.start")
        timeout_seconds = _timeout_seconds_for_request(request)
        while True:
            try:
                _run_task_with_optional_timeout(loop, main_task, timeout_seconds)
                break
            except TimeoutError:
                if main_task.done() and not main_task.cancelled():
                    raise
                write_interactive_trace(
                    "cli.runner.timeout",
                    timeout_seconds=timeout_seconds,
                )
                seconds_label = "second" if timeout_seconds == 1 else "seconds"
                print(
                    f"fast-agent timed out after {timeout_seconds} {seconds_label}.",
                    file=sys.stderr,
                )
                exit_code = 124
                break
            except KeyboardInterrupt:
                convert_to_cancel = (
                    _should_convert_keyboard_interrupt_to_task_cancel(request)
                    and not main_task.done()
                )
                write_interactive_trace(
                    "cli.runner.keyboard_interrupt",
                    task_done=main_task.done(),
                    converted_to_cancel=convert_to_cancel,
                )
                if convert_to_cancel:
                    request_runner_ctrl_c_cancel(main_task)
                    continue
                if request.mode == "interactive" and not request.is_repl:
                    # Drain cleanup in finally, not the remainder of the one-shot request.
                    main_task.cancel()
                raise
    except SystemExit as exc:
        write_interactive_trace("cli.runner.system_exit", code=exc.code)
        exit_code = exc.code if isinstance(exc.code, int) else None
    finally:
        _RUNNER_CTRL_C_PENDING.pop(main_task, None)
        with _best_effort_cleanup():
            if not main_task.done():
                block_fast_exit("runner.incomplete")
                loop.run_until_complete(asyncio.gather(main_task, return_exceptions=True))

        tasks = set()
        with _best_effort_cleanup():
            tasks = {task for task in asyncio.all_tasks(loop) if task is not main_task}
        write_interactive_trace("cli.runner.finally", task_count=len(tasks))

        for task in tasks:
            with _best_effort_cleanup():
                task.cancel()

        if tasks:
            with _best_effort_cleanup():
                results = loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
                if any(isinstance(result, Exception) for result in results):
                    block_fast_exit("runner.task_failed")

        with _best_effort_cleanup():
            loop.run_until_complete(loop.shutdown_asyncgens())
            if exit_status.get() is not None and asyncio.all_tasks(loop):
                block_fast_exit("runner.pending_tasks")
        with _best_effort_cleanup():
            loop.close()
        deactivate_program_resume()
        release_agent()

    if exit_code not in (None, 0):
        raise SystemExit(exit_code)
    if request.mode == "interactive" and loop.is_closed():
        mark_exit_ready("runner")
