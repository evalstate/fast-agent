"""Per-invocation evidence for the experimental standalone CLI shutdown policy.

The CLI owns the scope. An asyncio task inherits the mutable report, so a
cleanup failure in a child task can veto fast exit even when it is suppressed.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal


@dataclass(slots=True)
class ExitStatus:
    policy: Literal["auto", "fast"]
    completed: set[str] = field(default_factory=set)
    blockers: set[str] = field(default_factory=set)

    def missing(self) -> set[str]:
        return {"outputs", "runtime", "runner"} - self.completed


exit_status: ContextVar[ExitStatus | None] = ContextVar("exit_status", default=None)


def mark_exit_ready(reason: str) -> None:
    if (status := exit_status.get()) is not None:
        status.completed.add(reason)


def block_fast_exit(reason: str) -> None:
    if (status := exit_status.get()) is not None:
        status.blockers.add(reason)
