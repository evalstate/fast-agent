"""Per-connection progress while a stdio launcher and MCP handshake share a deadline."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from itertools import count
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Generator

    from mcp.client import MCPMessage, SendNext
    from mcp.client.session import ClientSession

# Leave room for auto negotiation to fall back after the SDK's 10s discovery probe.
STDIO_STARTUP_TIMEOUT_SECONDS = 15.0


_attempt_ids = count()


@dataclass(frozen=True, slots=True)
class StdioStartupProgress:
    """One immutable event per transition, including a terminal event on every exit."""

    server_name: str
    started_at: float = field(default_factory=time.monotonic)
    attempt_id: int = field(default_factory=_attempt_ids.__next__)
    handshake: Literal["starting", "discovery", "initializing", "fallback"] = "starting"
    package_activity: Literal["", "downloading", "installing", "building"] = ""
    finished: bool = False


_Observer = Callable[[StdioStartupProgress], None]
_observer: ContextVar[_Observer | None] = ContextVar("stdio_startup_observer", default=None)


class StdioStartup:
    """Connection-local adapter for SDK middleware and the launcher's stderr hook."""

    def __init__(self, server_name: str, observer: _Observer) -> None:
        self._progress = StdioStartupProgress(server_name)
        self._observer: _Observer | None = observer
        observer(self._progress)

    def _publish(self, event: StdioStartupProgress) -> None:
        if self._observer is not None and event != self._progress:
            self._progress = event
            self._observer(event)

    def finish(self) -> None:
        # The SDK can retain middleware past initialization. Detach the listener
        # so late requests/stderr cannot resurrect progress or retain the UI.
        observer, self._observer = self._observer, None
        if observer is not None:
            observer(replace(self._progress, finished=True))

    async def observe_request(
        self, message: MCPMessage[ClientSession], call_next: SendNext
    ) -> dict[str, Any]:
        """Observe the actual SDK negotiation, not a guess based on elapsed time."""
        if message.method == "server/discover":
            self._publish(replace(self._progress, handshake="discovery"))
        elif message.method == "initialize":
            if self._progress.handshake == "discovery":
                self._publish(replace(self._progress, handshake="fallback", package_activity=""))
            else:
                self._publish(replace(self._progress, handshake="initializing"))
        return await call_next(message)

    def record_stderr(self, line: str) -> None:
        # Only fixed labels reach the status bar. A launcher may be silent, and
        # even a very noisy process must never extend the startup deadline.
        text = line.casefold()
        if text.startswith(("downloading ", "npm http fetch ", "npm notice downloading ")):
            self._publish(replace(self._progress, package_activity="downloading"))
        elif text.startswith(("installing ", "npm warn exec the following package was not found")):
            self._publish(replace(self._progress, package_activity="installing"))
        elif text.startswith("building "):
            self._publish(replace(self._progress, package_activity="building"))
        elif text.startswith(("downloaded ", "installed ", "built ", "added ")):
            self._publish(replace(self._progress, package_activity=""))


@contextmanager
def observe_stdio_startups(observer: _Observer) -> Generator[None]:
    """Route progress from connections started in this context and its child tasks."""
    token = _observer.set(observer)
    try:
        yield
    finally:
        _observer.reset(token)


@contextmanager
def track_stdio_startup(server_name: str, transport: str) -> Generator[StdioStartup | None]:
    observer = _observer.get()
    if observer is None or transport != "stdio":
        yield None
        return
    startup = StdioStartup(server_name, observer)
    try:
        yield startup
    finally:
        startup.finish()
