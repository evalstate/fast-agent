"""Adapters that run shared command handlers and render their outcomes as ACP markdown."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from fast_agent.acp.command_io import ACPCommandIO
    from fast_agent.acp.slash_commands import SlashCommandHandler
    from fast_agent.commands.results import CommandOutcome


async def run_shared_command(
    handler: "SlashCommandHandler",
    heading: str,
    command: "Callable[..., Awaitable[CommandOutcome]]",
    /,
    *args: Any,
    **kwargs: Any,
) -> str:
    """Run ``command(ctx, ...)`` with a fresh command context and render its outcome."""
    ctx = handler._build_command_context()
    outcome = await command(ctx, *args, **kwargs)
    return handler._format_outcome_as_markdown(outcome, heading, io=cast("ACPCommandIO", ctx.io))


def missing_current_agent_error(handler: "SlashCommandHandler", heading: str) -> str | None:
    """Return error markdown when the session's current agent cannot be found."""
    _, error = handler._get_current_agent_or_error(
        heading,
        missing_template=f"Unable to locate agent '{handler.current_agent_name}' for this session.",
    )
    return error


async def run_current_agent_command(
    handler: "SlashCommandHandler",
    heading: str,
    command: "Callable[..., Awaitable[CommandOutcome]]",
    /,
    **kwargs: Any,
) -> str:
    """Run a shared command for the current agent, rendering ``# heading`` if it is missing."""
    if error := missing_current_agent_error(handler, f"# {heading}"):
        return error
    return await run_shared_command(
        handler, heading, command, agent_name=handler.current_agent_name, **kwargs
    )
