"""Herdr worker identities and optional passive usage readers.

Add a stable executable key to HARNESSES, e.g. "acme": Harness("Acme").
List other executable names in aliases=("acme-cli",). For optional metering,
set usage=acme.discover to bind a reader to this launch's verified session.

Readers can use any source. Give each session a stable session_id so that
overlapping launches share one reader. Return TurnUsage, not prices; the
shared catalog and receipt watermark handle pricing and rollup.

Recognition never grants permission to send messages to a terminal.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from fast_agent.integrations.harnesses import claude, codex

if TYPE_CHECKING:
    from collections.abc import Callable

    from fast_agent.llm.usage_tracking import TurnUsage


class UsageReader(Protocol):
    """One launch. Discovery and reads run off the event loop, in sequence."""

    @property
    def session_id(self) -> str:
        """Stable within this harness, including concurrent resumes. Never persisted."""
        ...

    @property
    def identified(self) -> bool:
        """True only when the source confirms the session belongs to this worker."""
        ...

    def read_new(self) -> list[TurnUsage]:
        """Return only new, completed calls since launch, never prior session history."""
        ...


@dataclass(frozen=True, slots=True)
class Harness:
    title: str
    color: str | None = None
    aliases: tuple[str, ...] = ()
    usage: Callable[[int, int], UsageReader | None] | None = None


# Keys are persisted in session ledgers. Display names and executable aliases
# can change without invalidating saved usage. fast-agent has its own linked
# sessions and must not also start a passive reader.
HARNESSES = {
    "fast-agent": Harness("fast-agent", "#43d5bc", aliases=("fast-agent-mcp",)),
    "claude": Harness("Claude", "#f28b50", aliases=("claude-code",), usage=claude.discover),
    "codex": Harness("Codex", "#60a5fa", usage=codex.discover),
}


def identify_harness(executable: object) -> str | None:
    """Match only an exact executable basename, never a label, prompt or command line."""
    if not isinstance(executable, str):
        return None
    name = Path(executable).name
    if name in HARNESSES:
        return name
    return next((key for key, harness in HARNESSES.items() if name in harness.aliases), None)


def discover_usage(key: str, pid: int, created_ms: int) -> UsageReader | None:
    """Bind while the PID is live. A missing/partial file is normal during startup."""
    harness = HARNESSES.get(key)
    if harness is None or harness.usage is None:
        return None
    try:
        return harness.usage(pid, created_ms)
    except Exception:
        # A single unavailable or outdated adapter must not cancel sibling
        # workers. Exceptions can contain transcript data; don't log them.
        return None
