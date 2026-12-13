"""Track fullscreen startup, with or without a preceding CLI model picker."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from typing import TextIO

    from fast_agent.ui.live.startup_workbench import StartupWorkbench

ENTER_SCREEN = "\x1b[?1049h"
LEAVE_SCREEN = "\x1b[?1049l"


class StartupScreen:
    """Only the display is handed over. Each app still tears down its own input modes."""

    stream: TextIO | None = None
    expecting_workbench = False
    workbench: StartupWorkbench | None = None
    deferred_progress: Callable[[], None] | None = None

    def take(self) -> bool:
        """Finish startup. Only skip alternate-screen entry if the picker held it."""
        self.expecting_workbench = False
        self.deferred_progress = None
        if self.stream is None:
            return False
        self.stream = None
        return True

    def fallback(self) -> None:
        """Return the primary terminal to startup code that may need to prompt."""
        start = self.deferred_progress
        self.restore()
        if start is not None:
            start()

    def restore(self) -> None:
        self.expecting_workbench = False
        self.deferred_progress = None
        stream = self.stream
        if stream is not None:
            self.stream = None
            with suppress(OSError, ValueError):
                stream.write(LEAVE_SCREEN)
                stream.flush()


startup_screen: ContextVar[StartupScreen | None] = ContextVar("startup_screen", default=None)


def startup_screen_pending() -> bool:
    screen = startup_screen.get()
    return screen is not None and (
        screen.expecting_workbench or screen.stream is not None or screen.workbench is not None
    )


def restore_startup_screen() -> None:
    """Expose the primary screen before printing a startup error."""
    screen = startup_screen.get()
    if screen is not None:
        screen.restore()


@contextmanager
def startup_screen_scope() -> Generator[None]:
    screen = StartupScreen()
    token = startup_screen.set(screen)
    try:
        yield
    finally:
        startup_screen.reset(token)
        screen.restore()
