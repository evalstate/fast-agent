"""Shared formatting and action-dispatch helpers for marketplace command handlers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rich.text import Text

from fast_agent.commands.command_catalog import (
    command_usage_lines,
    format_unknown_command_action,
    normalize_command_action,
)
from fast_agent.commands.handlers._text_formatting import (
    append_detail_line,
    append_heading,
    append_indexed_name_line,
    append_revision_line,
    append_status_line,
    append_warning_line,
    format_display_path,
    update_status_text,
)
from fast_agent.commands.handlers.shared import add_info_messages
from fast_agent.commands.results import CommandOutcome
from fast_agent.utils.action_normalization import is_help_flag

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from fast_agent.commands.context import CommandContext


def format_marketplace_updates(
    updates: Sequence[Any],
    *,
    title: str,
    empty_message: str,
    dir_attr: str,
    format_revision: Callable[[str | None], str],
    provenance_fn: Callable[[Any], tuple[str | None, str | None]] | None = None,
) -> Text:
    content = Text()
    append_heading(content, title)
    if not updates:
        append_warning_line(content, empty_message)
        return content

    for update in updates:
        append_indexed_name_line(content, update.index, update.name)
        append_detail_line(
            content,
            "source",
            format_display_path(getattr(update, dir_attr)),
            value_style="dim green",
        )
        if provenance_fn is not None:
            provenance_text, installed_text = provenance_fn(update)
            if provenance_text:
                append_detail_line(content, "provenance", provenance_text, value_style="dim")
            if installed_text:
                append_detail_line(content, "installed", installed_text, value_style="dim")
        append_revision_line(
            content,
            update.current_revision,
            update.available_revision,
            format_revision=format_revision,
        )
        append_status_line(content, update_status_text(update.status, detail=update.detail))
        content.append("\n")

    return content


async def dispatch_marketplace_command(
    ctx: CommandContext,
    *,
    command_name: str,
    action: str | None,
    argument: str | None,
    handlers: Mapping[str, Callable[[], Awaitable[CommandOutcome]]],
    help_handler: Callable[[], CommandOutcome] | None = None,
    usage_lines: Sequence[str] | None = None,
    agent_name: str | None = None,
) -> CommandOutcome:
    normalized = normalize_command_action(command_name, action)

    if is_help_flag(action) or is_help_flag(argument):
        if help_handler is not None:
            return help_handler()
        outcome = CommandOutcome()
        add_info_messages(
            outcome,
            ("\n".join(usage_lines or command_usage_lines(command_name)),),
            right_info=command_name,
            agent_name=agent_name,
        )
        return outcome

    handler = handlers.get(normalized)
    if handler is not None:
        return await handler()

    outcome = CommandOutcome()
    outcome.add_message(
        format_unknown_command_action(command_name, normalized),
        channel="warning",
        right_info=command_name,
        agent_name=agent_name,
    )
    add_info_messages(
        outcome,
        ("\n".join(usage_lines or command_usage_lines(command_name)),),
        right_info=command_name,
        agent_name=agent_name,
    )
    return outcome
