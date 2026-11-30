"""Skills slash command handlers."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

from fast_agent.acp.slash.tool_updates import (
    ToolCallStatus,
    send_fetch_tool_call_start,
    send_tool_call_progress,
)
from fast_agent.commands.command_catalog import (
    format_unknown_command_action,
    normalize_command_action,
)
from fast_agent.commands.command_discovery import render_direct_command_help
from fast_agent.commands.handlers import skills as skills_handlers
from fast_agent.commands.renderers.skills_markdown import (
    render_skill_list,
    render_skills_by_directory,
    render_skills_remove_list,
)
from fast_agent.config import get_settings
from fast_agent.core.instruction_refresh import rebuild_agent_instruction
from fast_agent.skills import SKILLS_DEFAULT
from fast_agent.skills.command_support import (
    parse_skills_slash_options,
    skills_usage_lines,
)
from fast_agent.skills.operations import reload_skill_manifests
from fast_agent.skills.registry import SkillRegistry
from fast_agent.skills.scope import (
    resolve_skill_directories,
    resolve_skills_management_scope,
)
from fast_agent.utils.action_normalization import (
    is_cancel_action,
    is_help_flag,
    split_action_arguments,
)
from fast_agent.utils.markdown import markdown_code_span
from fast_agent.utils.text import strip_to_none

SkillsActionHandler = Callable[["SlashCommandHandler", str], Awaitable[str]]

if TYPE_CHECKING:
    from fast_agent.acp.command_io import ACPCommandIO
    from fast_agent.acp.slash_commands import SlashCommandHandler
    from fast_agent.interfaces import AgentProtocol


def _skills_usage_text() -> str:
    return "\n".join(skills_usage_lines())


async def handle_skills(handler: "SlashCommandHandler", arguments: str | None = None) -> str:
    if is_help_flag(arguments):
        return _skills_usage_text()

    direct_help = render_direct_command_help("skills", arguments)
    if direct_help is not None:
        return direct_help

    action, remainder = _parse_skills_action(arguments)
    action_handler = _SKILLS_ACTION_HANDLERS.get(action, _handle_unknown_skills_action)
    return await action_handler(handler, remainder)


def _parse_skills_action(arguments: str | None) -> tuple[str, str]:
    requested_action_value, remainder = split_action_arguments(arguments, default_action="")
    requested_action = requested_action_value or ""
    action = normalize_command_action("skills", requested_action)
    if action in _SKILLS_ACTION_HANDLERS:
        return action, remainder
    return "unknown", requested_action


async def _delegate_skills_command(
    handler: "SlashCommandHandler",
    *,
    action: str,
    argument: str,
    interactive: bool = False,
) -> str:
    ctx = handler._build_command_context()
    io = cast("ACPCommandIO", ctx.io)
    outcome = await skills_handlers.handle_skills_command(
        ctx,
        agent_name=handler.current_agent_name,
        action=action,
        argument=argument or None,
        interactive=interactive,
    )
    return handler._format_outcome_as_markdown(outcome, f"skills {action}", io=io)


async def _handle_skills_help_action(_handler: "SlashCommandHandler", _remainder: str) -> str:
    return _skills_usage_text()


async def _handle_skills_list_action(handler: "SlashCommandHandler", remainder: str) -> str:
    if is_help_flag(remainder):
        return _skills_usage_text()
    parsed = parse_skills_slash_options(remainder)
    if parsed.error:
        return f"# skills\n\n{parsed.error}"
    return handle_skills_list(handler, skills_dir=parsed.skills_dir)


async def _handle_skills_available_action(handler: "SlashCommandHandler", remainder: str) -> str:
    return await _delegate_skills_command(
        handler, action="available", argument=remainder, interactive=True
    )


async def _handle_skills_search_action(handler: "SlashCommandHandler", remainder: str) -> str:
    return await _delegate_skills_command(
        handler, action="search", argument=remainder, interactive=True
    )


async def _handle_unknown_skills_action(_handler: "SlashCommandHandler", remainder: str) -> str:
    return format_unknown_command_action("skills", remainder)


async def handle_skills_registry(handler: "SlashCommandHandler", argument: str) -> str:
    return await _delegate_skills_command(handler, action="registry", argument=argument)


def handle_skills_list(
    handler: "SlashCommandHandler",
    *,
    skills_dir: str | None = None,
) -> str:
    all_manifests = skills_handlers.load_local_skills_by_directory(
        get_settings(),
        managed_directory_override=skills_dir,
    )
    response = render_skills_by_directory(all_manifests, heading="skills", cwd=Path.cwd())
    override_section = skills_override_section(handler)
    if override_section:
        return "\n".join([response, "", override_section])
    return response


def skills_override_section(handler: "SlashCommandHandler") -> str | None:
    agent = handler._get_current_agent()
    if agent is None:
        return None
    config = agent.config
    if config.skills is SKILLS_DEFAULT:
        return None
    manifests = list(config.skill_manifests)
    sources = skills_handlers.get_agent_skill_override_sources(manifests)
    lines = [
        "## Active agent skills (override)",
        "",
        "Note: this agent has an explicit skills configuration. `/skills` lists global skills directories from settings, not per-agent overrides.",
        "Update settings.skills.directories or the --skills flag to change this list.",
    ]
    if sources:
        sources_list = ", ".join(markdown_code_span(source) for source in sources)
        lines.extend(["", f"Sources: {sources_list}"])
    lines.append("")
    if not manifests:
        lines.append("No skills configured for this agent.")
    else:
        lines.append("Configured skills:")
        lines.extend(render_skill_list(manifests, cwd=Path.cwd()))
    return "\n".join(lines)


async def handle_skills_add(handler: "SlashCommandHandler", argument: str) -> str:
    if is_cancel_action(argument):
        return "Cancelled."

    parsed = parse_skills_slash_options(argument)
    if parsed.error:
        return f"# skills add\n\n{parsed.error}"

    agent, error = handler._get_current_agent_or_error("# skills add")
    if error:
        return error
    if agent is None:
        return "# skills add\n\nNo agent available for this session."

    argument_value = strip_to_none(parsed.argument)
    if not argument_value:
        browse_command = skills_handlers.skills_available_command(parsed.registry)
        return "\n".join(
            (
                "# skills add",
                "",
                "A skill selector is required.",
                "",
                f"Browse with `{browse_command}` or search with `/skills search <query>`.",
            )
        )

    tool_call_id = build_tool_call_id()
    await send_skills_update(
        handler,
        agent,
        tool_call_id,
        title="Install skill",
        status="in_progress",
        message="Installing skill…",
        start=True,
    )

    ctx = handler._build_command_context()
    io = cast("ACPCommandIO", ctx.io)
    try:
        outcome = await skills_handlers.handle_add_skill(
            ctx,
            agent_name=handler.current_agent_name,
            argument=argument_value,
            interactive=False,
            marketplace_url_override=parsed.registry,
            managed_directory_override=parsed.skills_dir,
        )
    except Exception as exc:
        await send_skills_update(
            handler,
            agent,
            tool_call_id,
            title="Install failed",
            status="completed",
            message=str(exc),
        )
        return f"# skills add\n\nFailed to install skill: {exc}"

    failed = any(message.channel == "error" for message in outcome.messages)
    await send_skills_update(
        handler,
        agent,
        tool_call_id,
        title="Install failed" if failed else "Install complete",
        status="completed",
        message="Failed to install skill" if failed else "Installed skill",
    )

    return handler._format_outcome_as_markdown(outcome, "skills add", io=io)


async def handle_skills_remove(handler: "SlashCommandHandler", argument: str) -> str:
    if is_cancel_action(argument):
        return "Cancelled."

    parsed = parse_skills_slash_options(argument)
    if parsed.error:
        return f"# skills remove\n\n{parsed.error}"

    argument_value = strip_to_none(parsed.argument)
    if not argument_value:
        management_scope = resolve_skills_management_scope(
            get_settings(),
            managed_directory_override=parsed.skills_dir,
        )
        managed_skills_dir = management_scope.managed_directory
        manifests = SkillRegistry.load_directory(managed_skills_dir)
        return render_skills_remove_list(
            heading="skills remove",
            manager_dir=managed_skills_dir,
            manifests=manifests,
            cwd=Path.cwd(),
        )

    ctx = handler._build_command_context()
    io = cast("ACPCommandIO", ctx.io)
    try:
        outcome = await skills_handlers.handle_remove_skill(
            ctx,
            agent_name=handler.current_agent_name,
            argument=argument_value,
            interactive=False,
            managed_directory_override=parsed.skills_dir,
        )
    except Exception as exc:
        return f"# skills remove\n\nFailed to remove skill: {exc}"

    return handler._format_outcome_as_markdown(outcome, "skills remove", io=io)


async def handle_skills_update(handler: "SlashCommandHandler", argument: str) -> str:
    parsed = parse_skills_slash_options(argument)
    if parsed.error:
        return f"# skills update\n\n{parsed.error}"

    ctx = handler._build_command_context()
    io = cast("ACPCommandIO", ctx.io)
    try:
        outcome = await skills_handlers.handle_update_skill(
            ctx,
            agent_name=handler.current_agent_name,
            argument=strip_to_none(parsed.argument),
            managed_directory_override=parsed.skills_dir,
        )
    except Exception as exc:
        return f"# skills update\n\nFailed to update skills: {exc}"

    return handler._format_outcome_as_markdown(outcome, "skills update", io=io)


_SKILLS_ACTION_HANDLERS: dict[str, SkillsActionHandler] = {
    "help": _handle_skills_help_action,
    "list": _handle_skills_list_action,
    "available": _handle_skills_available_action,
    "search": _handle_skills_search_action,
    "add": handle_skills_add,
    "registry": handle_skills_registry,
    "remove": handle_skills_remove,
    "update": handle_skills_update,
}


async def refresh_agent_skills(agent: "AgentProtocol") -> None:
    override_dirs = resolve_skill_directories(get_settings())
    registry, manifests = reload_skill_manifests(
        base_dir=Path.cwd(), override_directories=override_dirs
    )

    await rebuild_agent_instruction(
        agent,
        skill_manifests=manifests,
        skill_registry=registry,
    )


def build_tool_call_id() -> str:
    return str(uuid.uuid4())


async def send_skills_update(
    handler: "SlashCommandHandler",
    agent: "AgentProtocol",
    tool_call_id: str,
    *,
    title: str,
    status: ToolCallStatus,
    message: str | None = None,
    start: bool = False,
) -> None:
    from fast_agent.interfaces import ACPAwareProtocol

    if not isinstance(agent, ACPAwareProtocol):
        return
    acp = agent.acp
    if not acp:
        return
    if start:
        started = await send_fetch_tool_call_start(
            acp,
            tool_call_id=tool_call_id,
            title=title,
        )
        if not started:
            return
    await send_tool_call_progress(
        acp,
        tool_call_id=tool_call_id,
        title=title,
        status=status,
        message=message,
    )
