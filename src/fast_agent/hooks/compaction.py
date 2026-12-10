"""Built-in auto-compaction hooks.

After a turn completes, compacts the agent's history when server-observed
context usage crosses the configured threshold (``compaction.threshold`` in
settings). Failures never break the turn; history is left untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fast_agent.context import get_current_context
from fast_agent.core.logging.logger import get_logger
from fast_agent.history.compaction import (
    MID_TURN_RECENT_TOOL_EXCHANGES,
    CompactionSkipped,
    compact_conversation,
    estimate_tokens,
    prune_reasoning_history,
    should_auto_compact,
    uses_native_compaction,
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
    request_params = ctx.request_params
    if request_params is not None:
        return request_params.use_history
    return ctx.agent.config.use_history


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

    pending_tokens = _pending_context_tokens(ctx, mid_turn=mid_turn)
    result = None
    if agent.llm is not None and not uses_native_compaction(agent.llm, settings):
        result = prune_reasoning_history(
            agent,
            settings=settings,
            pending_context_tokens=pending_tokens,
            trigger="auto_mid_turn" if mid_turn else "auto",
        )

    if result is None:
        try:
            result = await compact_conversation(
                agent,
                settings=settings,
                recent_tool_exchanges=MID_TURN_RECENT_TOOL_EXCHANGES if mid_turn else None,
                pending_context_tokens=pending_tokens,
                on_start=announce,
            )
        except CompactionSkipped as exc:
            logger.info("Auto-compaction skipped", data={"reason": str(exc)})
            return
        except Exception as exc:
            show_hook_failure(ctx, hook_name=_HOOK_NAME, error=exc)
            logger.exception("Auto-compaction failed; history unchanged")
            return

    from rich.text import Text

    from fast_agent.ui.compaction_display import compaction_summary_lines

    combined = Text("\n").join(compaction_summary_lines(result))
    show_hook_message(ctx, combined, hook_name=_HOOK_NAME, style="cyan")
