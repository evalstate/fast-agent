"""Mid-turn concurrent execution for read-only slash commands.

Shell commands and other deferred input stay queued in ``TurnInputReader`` and
follow the normal prompt path when the active turn completes.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from rich.markup import escape as escape_markup

from fast_agent.ui.command_payloads import (
    A2ACommand,
    CheckCommand,
    CommandPayload,
    CommandsCommand,
    EnvironmentCommand,
    EventsCommand,
    HistoryViewCommand,
    ImageGenCommand,
    ListPromptsCommand,
    ListSessionsCommand,
    ListSkillsCommand,
    ListToolsCommand,
    McpCacheCommand,
    McpListCommand,
    ModelStatusCommand,
    ProcessCommand,
    ShowMarkdownCommand,
    ShowMcpStatusCommand,
    ShowSystemCommand,
    ShowUsageCommand,
    SkillsCommand,
    SubagentsCommand,
    TasksCommand,
    WarmCommand,
    is_command_payload,
)
from fast_agent.ui.console import rich_print
from fast_agent.ui.prompt.parser import parse_special_input

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.core.agent_app import AgentApp
    from fast_agent.session.session_manager import SessionManager
    from fast_agent.ui.interactive_prompt import InteractivePrompt

_CONCURRENT_SAFE_STRINGS = frozenset({"HELP", "HELP:STATUS"})


def is_concurrent_safe_command(parsed: str | CommandPayload) -> bool:
    """Return True if ``parsed`` is safe to execute concurrently during an active turn."""
    if isinstance(parsed, str):
        return parsed in _CONCURRENT_SAFE_STRINGS

    if isinstance(
        parsed,
        (
            ShowUsageCommand,
            ShowSystemCommand,
            ShowMarkdownCommand,
            ShowMcpStatusCommand,
            McpListCommand,
            EnvironmentCommand,
            CommandsCommand,
            CheckCommand,
            ModelStatusCommand,
            ListPromptsCommand,
            ListSkillsCommand,
            HistoryViewCommand,
            ImageGenCommand,
        ),
    ):
        return True

    if isinstance(parsed, ListSessionsCommand):
        # An interactive browser needs exclusive access to the terminal.
        return parsed.browser_arguments is None

    if isinstance(parsed, McpCacheCommand):
        return parsed.argument.subaction == "status"

    if isinstance(parsed, ListToolsCommand):
        from fast_agent.commands.handlers.tools import ToolsCacheQuery, parse_tools_query

        try:
            query = parse_tools_query(parsed.argument)
        except ValueError:
            return False
        return not isinstance(query, ToolsCacheQuery) or query.subaction == "status"

    if isinstance(parsed, SkillsCommand):
        return parsed.action == "list"

    if isinstance(parsed, ProcessCommand):
        return parsed.attach_process_id is None and parsed.terminate_process_id is None

    if isinstance(parsed, WarmCommand):
        return parsed.action == "status"

    if isinstance(parsed, EventsCommand):
        arg = (parsed.argument or "").strip().lower()
        return arg in ("", "status", "list")

    if isinstance(parsed, TasksCommand):
        arg = (parsed.argument or "").strip().lower()
        return arg in ("", "list", "help") or arg == "wake" or arg.startswith("wake ")

    if isinstance(parsed, A2ACommand):
        return parsed.action in ("status", "tasks") and parsed.error is None

    if isinstance(parsed, SubagentsCommand):
        return parsed.action in ("", "list", "status", "help") and parsed.error is None

    return False


def parse_concurrent_command(
    text: str,
    *,
    prompt_provider: AgentApp | None = None,
    agent_name: str | None = None,
) -> str | CommandPayload | None:
    """Parse ``text`` and return it if it can run immediately while a turn is active."""
    if not text.lstrip().startswith("/"):
        return None
    parsed = parse_special_input(text)
    if isinstance(parsed, ListSessionsCommand) and parsed.browser_arguments is not None:
        if prompt_provider is None or agent_name is None:
            return None

        from fast_agent.ui.interactive.command_dispatch import has_plugin_command_action

        if has_plugin_command_action(parsed, prompt_provider=prompt_provider, agent=agent_name):
            return None

        # Pin the native fallback so a plugin added before dispatch cannot take over.
        parsed = replace(parsed, browser_arguments=None)

    if is_concurrent_safe_command(parsed):
        return parsed
    return None


async def execute_concurrent_command(
    parsed: str | CommandPayload,
    *,
    raw_text: str,
    prompt_prefix: str,
    interactive_prompt: InteractivePrompt,
    prompt_provider: AgentApp,
    agent_name: str,
    available_agents: list[str],
    session_manager: SessionManager | None = None,
    shell_working_dir: Path | None = None,
) -> None:
    """Execute a concurrent-safe command and print its output above the live dock."""
    first_line = raw_text.lstrip().splitlines()[0]
    rich_print(f"[dim]{escape_markup(prompt_prefix)} {escape_markup(first_line)}[/dim]")

    from fast_agent.ui.prompt.special_commands import handle_special_commands

    command_result = handle_special_commands(parsed, prompt_provider)
    if not is_command_payload(command_result):
        return

    from fast_agent.ui.interactive.command_dispatch import dispatch_command_payload

    await dispatch_command_payload(
        interactive_prompt,
        command_result,
        prompt_provider=prompt_provider,
        agent=agent_name,
        available_agents=available_agents,
        available_agents_set=set(available_agents),
        merge_pinned_agents=lambda names: list(names),
        buffer_prefill="",
        shell_working_dir=shell_working_dir,
        session_manager=session_manager,
    )
