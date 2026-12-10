"""Shared supervision for background live turn tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Callable

    from fast_agent.ui.live.reducer import ActivityReducer

_REPORTED_ATTR = "_fast_agent_turn_reported"


def supervise_turn_task(
    task: asyncio.Task[Any],
    *,
    reducer: ActivityReducer | None,
    on_done: Callable[[asyncio.Task[Any]], None],
    logger: Any,
) -> None:
    """Attach a done callback that surfaces turn failures and always runs ``on_done``."""

    def _handle_done(done_task: asyncio.Task[Any]) -> None:
        try:
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None and not getattr(exc, _REPORTED_ATTR, False):
                    setattr(exc, _REPORTED_ATTR, True)
                    logger.exception(
                        "Live turn task failed",
                        exc_info=(type(exc), exc, exc.__traceback__),
                    )
                    if reducer is not None:
                        reducer.add_notice("error", f"Turn failed: {exc}")
        finally:
            on_done(done_task)

    task.add_done_callback(_handle_done)
