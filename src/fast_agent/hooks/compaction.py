"""Built-in auto-compaction hooks.

After a turn completes, compacts the agent's history when server-observed
context usage crosses the configured threshold (``compaction.threshold`` in
settings). Failures never break the turn; history is left untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fast_agent.context import get_current_context
from fast_agent.core.logging.logger import get_logger
from fast_agent.core.turn_scope import managed_turn, use_history
from fast_agent.history.compaction import (
    MID_TURN_RECENT_TOOL_EXCHANGES,
    CompactionSkipped,
    compact_conversation,
    estimate_tokens,
    should_auto_compact,
)
from fast_agent.hooks.hook_messages import show_hook_failure, show_hook_message
from fast_agent.llm.compaction_support import in_request_compaction_trigger

if TYPE_CHECKING:
    from fast_agent.config import CompactionSettings
    from fast_agent.hooks.hook_context import HookContext

logger = get_logger(__name__)

_HOOK_NAME = "auto-compact"


def _resolve_compaction_settings(ctx: "HookContext") -> "CompactionSettings | None":
    config = ctx.context.config if ctx.context else None
    if config is None:
        current = get_current_context()
        config = current.config if current else None
    return config.compaction if config else None


def _effective_use_history(ctx: "HookContext") -> bool:
    return use_history(ctx.request_params, default=ctx.agent.config.use_history)


def _projected_context_tokens(ctx: "HookContext", *, mid_turn: bool) -> int | None:
    usage = ctx.usage
    current = usage.current_context_tokens if usage else None
    if not mid_turn or current is None or not ctx.delta_messages:
        return current
    return current + estimate_tokens(ctx.delta_messages)


def _pending_context_tokens(ctx: "HookContext", *, mid_turn: bool) -> int:
    if not mid_turn or not ctx.delta_messages:
        return 0
    return estimate_tokens(ctx.delta_messages)


async def auto_compact_history(ctx: "HookContext") -> None:
    """Compact history after the turn when context usage crossed the threshold."""
    if not ctx.is_turn_complete:
        return
    await _auto_compact_history(ctx, mid_turn=False)


async def auto_compact_history_mid_turn(ctx: "HookContext") -> None:
    """Compact history during a tool loop while preserving recent tool exchanges."""
    if ctx.is_turn_complete:
        return
    await _auto_compact_history(ctx, mid_turn=True)


async def _auto_compact_history(ctx: "HookContext", *, mid_turn: bool) -> None:
    settings = _resolve_compaction_settings(ctx)
    if settings is None or not settings.auto:
        return

    if ctx.agent.config.tool_only:
        return

    if not _effective_use_history(ctx):
        return

    agent = ctx.agent
    turn = managed_turn(agent)
    if turn is not None and turn.compaction_deferred:
        return
    usage = ctx.usage
    window = usage.context_window_size if usage else None
    if in_request_compaction_trigger(agent.llm, settings) is not None:
        # The provider compacts during normal requests; a second compactor would fight it.
        return

    projected_context_tokens = _projected_context_tokens(ctx, mid_turn=mid_turn)
    if not should_auto_compact(
        ctx.usage,
        settings,
        llm=agent.llm,
        projected_context_tokens=projected_context_tokens,
    ):
        return

    percent = (
        (projected_context_tokens / window) * 100
        if projected_context_tokens is not None and window is not None and window > 0
        else None
    )
    suffix = " mid-turn" if mid_turn else ""

    def announce() -> None:
        # Only once planning succeeded: a skipped attempt prints nothing.
        show_hook_message(
            ctx,
            f"context at {percent:.0f}% — compacting history{suffix}"
            if percent
            else f"compacting history{suffix}",
            hook_name=_HOOK_NAME,
            style="cyan",
        )

    from fast_agent.session.journal.pressure import RECOVERY_HINT, is_disk_pressure

    try:
        result = await compact_conversation(
            agent,
            settings=settings,
            summary_tools=getattr(ctx.runner, "last_llm_tools", None),
            recent_tool_exchanges=MID_TURN_RECENT_TOOL_EXCHANGES if mid_turn else None,
            pending_context_tokens=_pending_context_tokens(ctx, mid_turn=mid_turn),
            on_start=announce,
        )
    except CompactionSkipped as exc:
        logger.info("Auto-compaction skipped", data={"reason": str(exc)})
        return
    except Exception as exc:
        if is_disk_pressure(exc):
            if turn is not None:
                turn.compaction_deferred = True
            show_hook_message(
                ctx,
                f"Could not save journal compaction. {RECOVERY_HINT}",
                hook_name=_HOOK_NAME,
                style="yellow",
            )
            return
        show_hook_failure(ctx, hook_name=_HOOK_NAME, error=exc)
        logger.exception("Auto-compaction failed; history unchanged")
        return

    display = getattr(agent, "display", None)
    show_compaction = getattr(display, "show_compaction_result", None)
    if getattr(display, "manages_terminal_viewport", False) and callable(show_compaction):
        show_compaction(result, agent_name=getattr(agent, "name", None))
        return

    from rich.text import Text

    from fast_agent.ui.compaction_display import compaction_summary_lines

    combined = Text("\n").join(compaction_summary_lines(result))
    show_hook_message(ctx, combined, hook_name=_HOOK_NAME, style="cyan")
