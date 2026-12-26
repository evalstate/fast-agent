"""Experimental CPython shutdown shortcut, exclusively for the standalone CLI."""

from __future__ import annotations

import atexit
import gc
import os
import threading
from typing import TYPE_CHECKING

from fast_agent.core.exit_status import ExitStatus, exit_status

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal


def _terminal_state(status: ExitStatus) -> object:
    if os.name != "posix" or not os.isatty(0):
        return None
    import termios

    try:
        return termios.tcgetattr(0)
    except (OSError, termios.error):
        status.blockers.add("terminal.unreadable")
        return None


def _can_freeze(status: ExitStatus, initial_frozen: int) -> bool:
    if threading.active_count() != 1:
        status.blockers.add("threads")
    if (
        gc.get_freeze_count() != initial_frozen
        or gc.get_debug()
        or not gc.isenabled()
        or gc.garbage
    ):
        status.blockers.add("gc.custom")
    return not status.blockers and not status.missing()


def _finish(status: ExitStatus, initial_frozen: int) -> None:
    # Run after exit handlers registered during the request, not instead of them.
    from fast_agent.core.shutdown import write_shutdown_trace

    selected = False
    if _can_freeze(status, initial_frozen):
        # Finalize *already unreachable* cycles first. This does not protect
        # objects still reachable through module globals at interpreter exit.
        gc.collect()
        if _can_freeze(status, initial_frozen):
            gc.freeze()
            selected = True

    write_shutdown_trace(
        "shutdown.fast_exit",
        policy=status.policy,
        selected=selected,
        missing=sorted(status.missing()),
        blockers=sorted(status.blockers),
    )


def run_standalone(main: Callable[[], None], policy: Literal["auto", "fast"]) -> None:
    """Only a completed, successful CLI invocation can arm the exit hook."""
    status = ExitStatus(policy)
    terminal = _terminal_state(status)
    # Some CPython builds start with objects in the permanent generation.
    initial_frozen = gc.get_freeze_count()
    pid = os.getpid()
    token = exit_status.set(status)
    armed = False

    def finish() -> None:
        if armed and os.getpid() == pid:
            if _terminal_state(status) != terminal:
                status.blockers.add("terminal.changed")
            token = exit_status.set(status)
            try:
                _finish(status, initial_frozen)
            finally:
                exit_status.reset(token)

    atexit.register(finish)
    try:
        main()
    except SystemExit as exc:
        armed = exc.code in (None, 0)
        raise
    else:
        armed = True
    finally:
        exit_status.reset(token)
        if not armed or "runner" not in status.completed:
            atexit.unregister(finish)
