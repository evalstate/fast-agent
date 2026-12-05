"""Card pack slash command handlers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fast_agent.acp.slash.command_runner import run_shared_command
from fast_agent.commands.command_catalog import normalize_command_action
from fast_agent.commands.command_discovery import render_direct_command_help
from fast_agent.commands.handlers import cards_manager as cards_handlers
from fast_agent.utils.action_normalization import split_action_arguments

if TYPE_CHECKING:
    from fast_agent.acp.slash_commands import SlashCommandHandler


def _parse_packs_arguments(arguments: str | None) -> tuple[str, str]:
    requested_action, remainder = split_action_arguments(arguments)
    return normalize_command_action("packs", requested_action), remainder


async def handle_packs(handler: "SlashCommandHandler", arguments: str | None = None) -> str:
    direct_help = render_direct_command_help("packs", arguments)
    if direct_help is not None:
        return direct_help

    action, remainder = _parse_packs_arguments(arguments)

    heading = "packs" if action == "list" else f"packs {action}"
    try:
        return await run_shared_command(
            handler,
            heading,
            cards_handlers.handle_cards_command,
            agent_name=handler.current_agent_name,
            action=action,
            argument=remainder or None,
        )
    except Exception as exc:
        return f"# packs\n\nFailed to execute /packs: {exc}"
