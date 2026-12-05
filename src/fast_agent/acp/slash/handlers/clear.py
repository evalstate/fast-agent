"""Clear slash command handlers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fast_agent.acp.slash.command_runner import run_current_agent_command
from fast_agent.commands.handlers import history as history_handlers
from fast_agent.utils.action_normalization import normalize_action_token

if TYPE_CHECKING:
    from fast_agent.acp.slash_commands import SlashCommandHandler


async def handle_clear(handler: "SlashCommandHandler", arguments: str | None = None) -> str:
    normalized = normalize_action_token(arguments)
    if not normalized:
        return await handle_clear_all(handler)
    if normalized != "last":
        return "Usage: /clear [last]"
    return await handle_clear_last(handler)


async def handle_clear_all(handler: "SlashCommandHandler") -> str:
    return await run_current_agent_command(
        handler, "clear conversation", history_handlers.handle_history_clear_all
    )


async def handle_clear_last(handler: "SlashCommandHandler") -> str:
    return await run_current_agent_command(
        handler, "clear last conversation turn", history_handlers.handle_history_clear_last
    )
