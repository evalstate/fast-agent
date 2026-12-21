"""Show and manage SEP-2663 MCP background tasks."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from mcp.client.oauth import OAuthError
from mcp.shared.exceptions import MCPError
from mcp_types import TextContent

from fast_agent.commands.command_catalog import command_usage_lines
from fast_agent.commands.results import CommandOutcome
from fast_agent.mcp.types import McpAgentProtocol
from fast_agent.utils.commandline import split_commandline
from fast_agent.utils.markdown import escape_markdown_table_cell, markdown_code_span
from fast_agent.utils.text import strip_casefold

if TYPE_CHECKING:
    from fast_agent.commands.context import CommandContext
    from fast_agent.mcp.tasks_manager import TaskEntry

TASKS_USAGE = command_usage_lines("tasks")[0]


def _add_markdown(outcome: CommandOutcome, text: str, right_info: str = "tasks") -> None:
    outcome.add_message(
        text,
        channel="info",
        right_info=right_info,
        render_markdown=True,
    )


def _format_task_table(
    entries: list[TaskEntry],
    *,
    display_server: dict[str, str],
) -> str:
    if not entries:
        return "No MCP tasks tracked in this session."
    lines = [
        "### MCP Tasks",
        "",
        "| Handle | Tool | Status | Wake | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        server = display_server.get(entry.server_name, entry.server_name)
        status = "expired" if entry.expired else entry.status
        unanswered = entry.unanswered_input_requests()
        if unanswered:
            status = f"{status} (input: {', '.join(entry.display_input_keys())})"
        elif entry.last_poll_error and not entry.is_terminal:
            status = f"{status} (retrying)"
        if entry.status_message and entry.last_poll_error:
            detail = f"{entry.status_message} (poll error: {entry.last_poll_error})"
        else:
            detail = entry.status_message or entry.last_poll_error or ""
        lines.append(
            "| "
            + " | ".join(
                [
                    markdown_code_span(entry.handle),
                    escape_markdown_table_cell(f"{server}/{entry.tool_name}"),
                    escape_markdown_table_cell(status),
                    "on" if entry.wake else "off",
                    escape_markdown_table_cell(detail),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _format_task_detail(entry: TaskEntry, *, server_display_name: str) -> str:
    status = "expired" if entry.expired else entry.status
    lines = [
        f"### MCP Task {markdown_code_span(entry.handle)}",
        "",
        f"- **Tool**: `{server_display_name}/{entry.tool_name}`",
        f"- **Status**: `{status}`",
        f"- **Wake**: `{'on' if entry.wake else 'off'}`",
        f"- **Created**: `{entry.created_at}`",
        f"- **Updated**: `{entry.last_updated_at}`",
    ]
    if entry.status_message:
        lines.append(f"- **Message**: {entry.status_message}")
    display_keys = entry.display_input_keys()
    if display_keys:
        keys = ", ".join(display_keys)
        lines.append(
            f"- **Pending input**: `{keys}` (run `/tasks input {entry.handle}` or `/tasks wait {entry.handle}`)"
        )
    if entry.cancellation_requested and not entry.is_terminal:
        lines.append("- **Cancellation**: requested (waiting for server confirmation)")
    if entry.last_poll_error:
        lines.append(f"- **Last error**: {entry.last_poll_error}")
    if entry.last_url_elicitations:
        lines.append("")
        lines.append("**Authorization URLs**:")
        for item in entry.last_url_elicitations:
            msg_prefix = f"{item.message}: " if item.message else ""
            lines.append(f"- {msg_prefix}{item.url}")
    if entry.result is not None:
        texts = [
            block.text
            for block in entry.result.content
            if isinstance(block, TextContent) and block.text
        ]
        non_text_count = sum(
            1 for block in entry.result.content if not isinstance(block, TextContent)
        )
        summary = "\n".join(texts) if texts else ""
        if not summary and entry.result.structured_content is not None:
            summary = json.dumps(entry.result.structured_content, indent=2, sort_keys=True)
        if summary:
            lines.append("")
            lines.append("**Result**:")
            lines.append("```")
            lines.append(summary)
            lines.append("```")
        if non_text_count > 0:
            noun = "block" if non_text_count == 1 else "blocks"
            lines.append(f"- **Attachments**: `{non_text_count}` non-text content {noun}")
    elif entry.error is not None:
        lines.append(f"- **Error**: `({entry.error.code}) {entry.error.message}`")
    return "\n".join(lines)


async def handle_tasks(
    ctx: CommandContext,
    *,
    agent_name: str,
    argument: str | None = None,
) -> CommandOutcome:
    """Handle ``/tasks`` slash commands in TUI and ACP."""
    outcome = CommandOutcome()
    agent = ctx.agent_provider._agent(agent_name)
    if not isinstance(agent, McpAgentProtocol):
        outcome.add_message(
            "Current agent does not support MCP tasks.",
            channel="warning",
            right_info="tasks",
        )
        return outcome

    aggregator = agent.aggregator
    manager = aggregator.tasks

    raw = (argument or "").strip()
    try:
        tokens = split_commandline(raw) if raw else []
    except ValueError as exc:
        outcome.add_message(f"Invalid arguments: {exc}", channel="error", right_info="tasks")
        return outcome

    action = strip_casefold(tokens[0]) if tokens else "list"
    rest = tokens[1:]

    try:
        if action in {"help", "-h", "--help"}:
            outcome.add_message(
                "\n".join(command_usage_lines("tasks")),
                channel="info",
                right_info="tasks",
            )
            return outcome

        if action == "list":
            entries = manager.entries()
            display_map = {
                entry.server_name: aggregator.server_display_name(entry.server_name)
                for entry in entries
            }
            _add_markdown(outcome, _format_task_table(entries, display_server=display_map))
            return outcome

        if action == "clear":
            removed = manager.clear_terminal()
            noun = "task" if removed == 1 else "tasks"
            outcome.add_message(
                f"Cleared {removed} finished MCP {noun}.",
                channel="info",
                right_info="tasks",
            )
            return outcome

        if action in {"status", "wait", "input", "cancel", "wake"}:
            if not rest:
                outcome.add_message(TASKS_USAGE, channel="error", right_info="tasks")
                return outcome
            handle = rest[0]

            if action == "status":
                entry = await manager.refresh_task(handle, interactive=True)
                _add_markdown(
                    outcome,
                    _format_task_detail(
                        entry,
                        server_display_name=aggregator.server_display_name(entry.server_name),
                    ),
                )
                return outcome

            if action == "wait":
                wait_sec = 30.0
                if len(rest) >= 2:
                    wait_sec = float(rest[1])
                    if wait_sec < 0:
                        raise ValueError("Wait seconds must be non-negative.")
                entry = await manager.wait_for_task(handle, wait_sec=wait_sec, consume=False)
                _add_markdown(
                    outcome,
                    _format_task_detail(
                        entry,
                        server_display_name=aggregator.server_display_name(entry.server_name),
                    ),
                )
                return outcome

            if action == "input":
                entry = await manager.fulfill_input(handle)
                _add_markdown(
                    outcome,
                    _format_task_detail(
                        entry,
                        server_display_name=aggregator.server_display_name(entry.server_name),
                    ),
                )
                return outcome

            if action == "cancel":
                entry = await manager.cancel_task(handle, consume=False)
                if entry.status == "cancelled":
                    msg = f"Cancelled MCP task {entry.handle} (status: {entry.status})."
                elif entry.is_terminal:
                    status_label = "expired" if entry.expired else entry.status
                    msg = f"MCP task {entry.handle} already finished (status: {status_label})."
                else:
                    msg = (
                        f"Cancellation requested for MCP task {entry.handle} "
                        f"(current status: {entry.status})."
                    )
                outcome.add_message(msg, channel="info", right_info="tasks")
                return outcome

            # action == "wake"
            if len(rest) < 2:
                entry = manager.require_entry(handle)
                state = "on" if entry.wake else "off"
                outcome.add_message(
                    f"MCP task {entry.handle} wake is currently {state}.",
                    channel="info",
                    right_info="tasks",
                )
                return outcome
            toggle = strip_casefold(rest[1])
            if toggle in {"on", "true", "yes", "1"}:
                wake_flag = True
            elif toggle in {"off", "false", "no", "0"}:
                wake_flag = False
            else:
                raise ValueError("Expected 'on' or 'off' for `/tasks wake <handle> [on|off]`.")
            entry = manager.set_wake(handle, wake=wake_flag)
            outcome.add_message(
                f"MCP task {entry.handle} wake set to {'on' if entry.wake else 'off'}.",
                channel="info",
                right_info="tasks",
            )
            return outcome

        outcome.add_message(TASKS_USAGE, channel="error", right_info="tasks")
        return outcome
    except (ValueError, LookupError, RuntimeError, MCPError, OAuthError) as exc:
        outcome.add_message(manager.redact_all(str(exc)), channel="error", right_info="tasks")
        return outcome
