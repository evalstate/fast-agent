"""Agent card slash handlers."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from fast_agent.acp.slash.command_runner import run_shared_command
from fast_agent.commands.handlers import agent_cards as agent_card_handlers
from fast_agent.commands.shared_command_intents import (
    parse_agent_command_intent,
    parse_card_command_intent,
)

if TYPE_CHECKING:
    from fast_agent.acp.command_io import ACPCommandIO
    from fast_agent.acp.slash_commands import SlashCommandHandler


async def handle_card(handler: "SlashCommandHandler", arguments: str | None = None) -> str:
    intent = parse_card_command_intent(arguments)
    if intent.error:
        return intent.error
    manager = handler._build_card_manager()
    current_agent = handler.current_agent_name or handler.primary_agent_name
    if intent.action == "show":
        return await run_shared_command(
            handler,
            "card",
            agent_card_handlers.handle_card_show,
            manager=manager,
            current_agent=current_agent,
            target_agent=intent.agent_name,
        )
    return await run_shared_command(
        handler,
        "card",
        agent_card_handlers.handle_card_load,
        manager=manager,
        filename=intent.source,
        add_tool=intent.as_tool,
        remove_tool=False,
        current_agent=current_agent,
    )


async def handle_agent(handler: "SlashCommandHandler", arguments: str | None = None) -> str:
    intent = parse_agent_command_intent(arguments)
    if intent.error:
        return intent.error

    target_agent = intent.agent_name or handler.current_agent_name or handler.primary_agent_name
    if not target_agent:
        return "No agent available for this session."

    ctx = handler._build_command_context()
    io = cast("ACPCommandIO", ctx.io)
    outcome = await agent_card_handlers.handle_agent_command(
        ctx,
        manager=handler._build_card_manager(),
        current_agent=handler.current_agent_name or handler.primary_agent_name or target_agent,
        action=intent.action,
        target_agent=intent.agent_name,
    )
    if outcome.switch_agent is not None:
        if not await handler._switch_current_mode(outcome.switch_agent):
            outcome.add_message(f"Unknown agent: {outcome.switch_agent}", channel="error")
        outcome.switch_agent = None
    return handler._format_outcome_as_markdown(outcome, "agent", io=io)


async def handle_reload(handler: "SlashCommandHandler") -> str:
    return await run_shared_command(
        handler,
        "reload",
        agent_card_handlers.handle_reload_agents,
        manager=handler._build_card_manager(),
    )
