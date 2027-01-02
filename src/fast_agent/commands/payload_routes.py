"""Unified CommandPayload -> CommandOutcome route table and standard dispatcher."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, TypeGuard, cast

from fast_agent.commands.context import CommandContext
from fast_agent.commands.handlers import agent_cards as agent_card_handlers
from fast_agent.commands.handlers import cards_manager as cards_handlers
from fast_agent.commands.handlers import compact as compact_handlers
from fast_agent.commands.handlers import discover as discover_handlers
from fast_agent.commands.handlers import display as display_handlers
from fast_agent.commands.handlers import events as events_handlers
from fast_agent.commands.handlers import helpers as helpers_handlers
from fast_agent.commands.handlers import history as history_handlers
from fast_agent.commands.handlers import mcp_runtime as mcp_runtime_handlers
from fast_agent.commands.handlers import model as model_handlers
from fast_agent.commands.handlers import models_manager as models_manager_handlers
from fast_agent.commands.handlers import plugins as plugins_handlers
from fast_agent.commands.handlers import prompts as prompt_handlers
from fast_agent.commands.handlers import session_export as session_export_handlers
from fast_agent.commands.handlers import sessions as sessions_handlers
from fast_agent.commands.handlers import skills as skills_handlers
from fast_agent.commands.handlers import subagents as subagents_handlers
from fast_agent.commands.handlers import tasks as tasks_handlers
from fast_agent.commands.handlers import tools as tools_handlers
from fast_agent.commands.handlers import warm as warm_handlers
from fast_agent.commands.results import CommandOutcome
from fast_agent.commands.session_export_help import render_session_export_help_markdown
from fast_agent.ui.command_payloads import (
    AgentCommand,
    CardCommand,
    CheckCommand,
    ClearCommand,
    ClearSessionsCommand,
    CommandPayload,
    CommandsCommand,
    CompactCommand,
    CreateSessionCommand,
    DiscoverCommand,
    EnvironmentCommand,
    EventsCommand,
    ExportSessionCommand,
    ForkSessionCommand,
    HelpersCommand,
    HistoryBranchCommand,
    HistoryFixCommand,
    HistoryReviewCommand,
    HistoryRewindCommand,
    HistoryViewCommand,
    HistoryWebClearCommand,
    ListPromptsCommand,
    ListSessionsCommand,
    ListSkillsCommand,
    ListToolsCommand,
    LoadHistoryCommand,
    LoadPromptCommand,
    McpAttachCommand,
    McpCacheCommand,
    McpConfigCommand,
    McpDisconnectCommand,
    McpListCommand,
    McpReconnectCommand,
    ModelFastCommand,
    ModelManagerCommand,
    ModelReasoningCommand,
    ModelStatusCommand,
    ModelSwitchCommand,
    ModelTaskBudgetCommand,
    ModelVerbosityCommand,
    ModelWebFetchCommand,
    ModelWebSearchCommand,
    ModelXSearchCommand,
    PacksCommand,
    PinSessionCommand,
    PluginsCommand,
    ProcessCommand,
    ReloadAgentsCommand,
    ResumeSessionCommand,
    SaveHistoryCommand,
    SelectPromptCommand,
    ShowMarkdownCommand,
    ShowMcpStatusCommand,
    ShowSystemCommand,
    ShowUsageCommand,
    SkillsCommand,
    SubagentsCommand,
    SwitchSessionCommand,
    TasksCommand,
    TitleSessionCommand,
    UnpinSessionCommand,
    WarmCommand,
)

CommandOutcomeHandler = Callable[[CommandContext], Awaitable[CommandOutcome]]
CommandHandlerFunction = Callable[..., Awaitable[CommandOutcome]]
CatalogActionCommand = SkillsCommand | PacksCommand | PluginsCommand | ModelManagerCommand
CommandRouteGroup = Literal["catalog", "display", "mcp", "model"]
CommandRouteKind = Literal[
    "agent_name",
    "argument",
    "catalog_action",
    "discover",
    "mcp_list",
    "mcp_server",
    "process_view",
    "value",
]


@dataclass(frozen=True)
class CommandOutcomeRoute:
    """Descriptor mapping a ``CommandPayload`` type to a ``CommandOutcome`` handler."""

    payload_type: type[CommandPayload]
    group: CommandRouteGroup
    kind: CommandRouteKind
    handler: CommandHandlerFunction


OUTCOME_ROUTES: tuple[CommandOutcomeRoute, ...] = (
    CommandOutcomeRoute(HelpersCommand, "catalog", "argument", helpers_handlers.handle_helpers),
    CommandOutcomeRoute(ListToolsCommand, "catalog", "argument", tools_handlers.handle_list_tools),
    CommandOutcomeRoute(
        ListSkillsCommand, "catalog", "agent_name", skills_handlers.handle_list_skills
    ),
    CommandOutcomeRoute(
        SkillsCommand, "catalog", "catalog_action", skills_handlers.handle_skills_command
    ),
    CommandOutcomeRoute(
        PacksCommand, "catalog", "catalog_action", cards_handlers.handle_cards_command
    ),
    CommandOutcomeRoute(
        PluginsCommand, "catalog", "catalog_action", plugins_handlers.handle_plugins_command
    ),
    CommandOutcomeRoute(
        ModelManagerCommand,
        "catalog",
        "catalog_action",
        models_manager_handlers.handle_models_command,
    ),
    CommandOutcomeRoute(
        DiscoverCommand,
        "catalog",
        "discover",
        discover_handlers.handle_discover_command,
    ),
    CommandOutcomeRoute(
        ShowUsageCommand, "display", "agent_name", display_handlers.handle_show_usage
    ),
    CommandOutcomeRoute(
        ShowSystemCommand, "display", "agent_name", display_handlers.handle_show_system
    ),
    CommandOutcomeRoute(
        ShowMarkdownCommand, "display", "agent_name", display_handlers.handle_show_markdown
    ),
    CommandOutcomeRoute(
        ShowMcpStatusCommand, "display", "agent_name", display_handlers.handle_show_mcp_status
    ),
    CommandOutcomeRoute(
        EnvironmentCommand, "display", "agent_name", display_handlers.handle_environment
    ),
    CommandOutcomeRoute(
        ProcessCommand, "display", "process_view", display_handlers.handle_processes
    ),
    CommandOutcomeRoute(EventsCommand, "display", "argument", events_handlers.handle_events),
    CommandOutcomeRoute(TasksCommand, "display", "argument", tasks_handlers.handle_tasks),
    CommandOutcomeRoute(CheckCommand, "display", "argument", display_handlers.handle_check),
    CommandOutcomeRoute(CommandsCommand, "display", "argument", display_handlers.handle_commands),
    CommandOutcomeRoute(McpCacheCommand, "mcp", "argument", tools_handlers.handle_mcp_cache),
    CommandOutcomeRoute(
        McpConfigCommand, "mcp", "argument", mcp_runtime_handlers.handle_mcp_config
    ),
    CommandOutcomeRoute(McpListCommand, "mcp", "mcp_list", mcp_runtime_handlers.handle_mcp_list),
    CommandOutcomeRoute(
        McpAttachCommand, "mcp", "mcp_server", mcp_runtime_handlers.handle_mcp_attach
    ),
    CommandOutcomeRoute(
        McpDisconnectCommand, "mcp", "mcp_server", mcp_runtime_handlers.handle_mcp_disconnect
    ),
    CommandOutcomeRoute(
        McpReconnectCommand, "mcp", "mcp_server", mcp_runtime_handlers.handle_mcp_reconnect
    ),
    CommandOutcomeRoute(ModelStatusCommand, "model", "value", model_handlers.handle_model_status),
    CommandOutcomeRoute(
        ModelReasoningCommand, "model", "value", model_handlers.handle_model_reasoning
    ),
    CommandOutcomeRoute(
        ModelTaskBudgetCommand, "model", "value", model_handlers.handle_model_task_budget
    ),
    CommandOutcomeRoute(
        ModelVerbosityCommand, "model", "value", model_handlers.handle_model_verbosity
    ),
    CommandOutcomeRoute(ModelFastCommand, "model", "value", model_handlers.handle_model_fast),
    CommandOutcomeRoute(
        ModelWebSearchCommand, "model", "value", model_handlers.handle_model_web_search
    ),
    CommandOutcomeRoute(
        ModelXSearchCommand, "model", "value", model_handlers.handle_model_x_search
    ),
    CommandOutcomeRoute(
        ModelWebFetchCommand, "model", "value", model_handlers.handle_model_web_fetch
    ),
    CommandOutcomeRoute(ModelSwitchCommand, "model", "value", model_handlers.handle_model_switch),
)

OUTCOME_ROUTES_BY_PAYLOAD_TYPE: dict[type[CommandPayload], CommandOutcomeRoute] = {
    route.payload_type: route for route in OUTCOME_ROUTES
}


def is_catalog_action_command(payload: CommandPayload) -> TypeGuard[CatalogActionCommand]:
    """Return True when ``payload`` is a catalog action command with ``action`` and ``argument``."""
    return isinstance(payload, (SkillsCommand, PacksCommand, PluginsCommand, ModelManagerCommand))


def mcp_server_command_error(server_name: str | None, error: str | None) -> str | None:
    """Return a validation error message when an MCP server command lacks a target."""
    if error:
        return error
    if not server_name:
        return "Server name is required."
    return None


def lookup_outcome_route(
    payload: CommandPayload,
    *,
    group: CommandRouteGroup | None = None,
) -> CommandOutcomeRoute | None:
    """Look up a ``CommandOutcomeRoute`` by payload type, optionally filtering by group."""
    route = OUTCOME_ROUTES_BY_PAYLOAD_TYPE.get(type(payload))
    if route is None:
        return None
    if group is not None and route.group != group:
        return None
    return route


def _error_outcome(message: str, *, right_info: str | None = None) -> CommandOutcome:
    outcome = CommandOutcome()
    outcome.add_message(message, channel="error", right_info=right_info)
    return outcome


def build_route_handler(
    payload: CommandPayload,
    *,
    route: CommandOutcomeRoute,
    prompt_provider: Any,
    agent: str,
    on_mcp_error: Callable[[str], None] | None = None,
) -> CommandOutcomeHandler | None:
    """Bind a ``CommandOutcomeRoute`` and payload into a single-argument ``CommandOutcomeHandler``."""
    if route.kind == "agent_name":
        return partial(route.handler, agent_name=agent)

    if route.kind == "argument":
        argument_payload = cast("Any", payload)
        return partial(
            route.handler,
            agent_name=agent,
            argument=argument_payload.argument,
        )

    if route.kind == "catalog_action":
        if not is_catalog_action_command(payload):
            return None
        return partial(
            route.handler,
            agent_name=agent,
            action=payload.action,
            argument=payload.argument,
        )

    if route.kind == "discover":
        discover_payload = cast("DiscoverCommand", payload)
        if discover_payload.error:
            error_message = discover_payload.error

            async def _discover_error_handler(_context: CommandContext) -> CommandOutcome:
                return _error_outcome(error_message, right_info="discover")

            return _discover_error_handler

        return partial(
            route.handler,
            agent_name=agent,
            argument=discover_payload.argument,
            preset_kind=discover_payload.preset_kind,
            manager=getattr(prompt_provider, "mcp_runtime", None),
        )

    if route.kind == "mcp_list":
        return partial(
            route.handler,
            manager=prompt_provider.mcp_runtime,
            agent_name=agent,
        )

    if route.kind == "mcp_server":
        server_payload = cast("Any", payload)
        if message := mcp_server_command_error(server_payload.server_name, server_payload.error):
            if on_mcp_error is not None:
                on_mcp_error(message)
                return None

            async def _mcp_error_handler(_context: CommandContext) -> CommandOutcome:
                return _error_outcome(message, right_info="mcp")

            return _mcp_error_handler

        return partial(
            route.handler,
            manager=prompt_provider.mcp_runtime,
            agent_name=agent,
            server_name=cast("str", server_payload.server_name),
        )

    if route.kind == "process_view":
        process_payload = cast("ProcessCommand", payload)
        return partial(
            route.handler,
            agent_name=agent,
            show_history=process_payload.show_history,
            attach_process_id=process_payload.attach_process_id,
            terminate_process_id=process_payload.terminate_process_id,
        )

    value_payload = cast("Any", payload)
    return partial(route.handler, agent_name=agent, value=getattr(value_payload, "value", None))


@dataclass(frozen=True, slots=True)
class _StandardDispatchArgs:
    context: CommandContext
    prompt_provider: Any
    current_agent: str
    quiet_send_func: Callable[[Any, str], Awaitable[str]] | None
    on_agents_refreshed: Callable[[CommandOutcome], None] | None
    on_history_mutated: Callable[[str], None] | None
    on_history_cleared_all: Callable[[str], None] | None


_StandardPayloadHandler = Callable[[Any, _StandardDispatchArgs], Awaitable[CommandOutcome]]


async def _handle_list_prompts(
    _payload: ListPromptsCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await prompt_handlers.handle_list_prompts(args.context, agent_name=args.current_agent)


async def _handle_select_prompt(
    payload: SelectPromptCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await prompt_handlers.handle_select_prompt(
        args.context,
        agent_name=args.current_agent,
        requested_name=payload.prompt_name,
        prompt_index=payload.prompt_index,
    )


async def _handle_load_prompt(
    payload: LoadPromptCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await prompt_handlers.handle_load_prompt(
        args.context,
        agent_name=args.current_agent,
        filename=payload.filename,
        error=payload.error,
    )


async def _handle_compact(payload: CompactCommand, args: _StandardDispatchArgs) -> CommandOutcome:
    if payload.action == "preview":
        return await compact_handlers.handle_compact_preview(
            args.context, agent_name=args.current_agent
        )
    if payload.action == "prompt":
        return await compact_handlers.handle_compact_prompt(
            args.context, agent_name=args.current_agent
        )
    outcome = await compact_handlers.handle_compact(
        args.context,
        agent_name=args.current_agent,
        instructions=payload.instructions,
    )
    if args.on_history_mutated is not None:
        args.on_history_mutated(args.current_agent)
    return outcome


async def _handle_warm(payload: WarmCommand, args: _StandardDispatchArgs) -> CommandOutcome:
    if payload.error:
        return _error_outcome(payload.error)
    return await warm_handlers.handle_warm(
        args.context,
        agent_name=args.current_agent,
        action=payload.action,
        minutes=payload.minutes,
    )


async def _handle_list_sessions(
    payload: ListSessionsCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await sessions_handlers.handle_list_sessions(args.context, show_help=payload.show_help)


async def _handle_create_session(
    payload: CreateSessionCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    outcome = await sessions_handlers.handle_create_session(
        args.context, session_name=payload.session_name
    )
    await sessions_handlers.apply_session_new_history_reset(args.context, outcome)
    if args.on_history_cleared_all is not None:
        args.on_history_cleared_all(args.current_agent)
    return outcome


async def _handle_resume_or_switch_session(
    payload: ResumeSessionCommand | SwitchSessionCommand,
    args: _StandardDispatchArgs,
) -> CommandOutcome:
    session_id = (
        payload.session_id if isinstance(payload, ResumeSessionCommand) else payload.session_name
    )
    outcome = await sessions_handlers.handle_resume_session(
        args.context, agent_name=args.current_agent, session_id=session_id
    )
    if args.on_history_mutated is not None:
        args.on_history_mutated(outcome.switch_agent or args.current_agent)
    return outcome


async def _handle_clear_sessions(
    payload: ClearSessionsCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await sessions_handlers.handle_clear_sessions(args.context, target=payload.target)


async def _handle_pin_session(
    payload: PinSessionCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await sessions_handlers.handle_pin_session(args.context, title=payload.title)


async def _handle_unpin_session(
    _payload: UnpinSessionCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await sessions_handlers.handle_unpin_session(args.context)


async def _handle_title_session(
    payload: TitleSessionCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await sessions_handlers.handle_title_session(args.context, title=payload.title)


async def _handle_fork_session(
    payload: ForkSessionCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await sessions_handlers.handle_fork_session(args.context, title=payload.title)


async def _handle_export_session(
    payload: ExportSessionCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    if payload.show_help:
        outcome = CommandOutcome()
        outcome.add_message(render_session_export_help_markdown(), render_markdown=True)
        return outcome

    current_sid: str | None = ""
    if args.context.no_home:
        current_sid = None
    elif args.context.session_runtime is not None:
        current_sid = args.context.session_runtime.current_session_id()
        if payload.target is None and current_sid is None:
            current_sid = ""
    if current_sid == "":
        return _error_outcome("No active session to export.", right_info="session")

    return await session_export_handlers.handle_session_export(
        args.context,
        target=payload.target,
        agent_name=payload.agent_name or (args.current_agent if payload.target is None else None),
        output_path=payload.output_path,
        export_format=payload.export_format,
        hf_url=payload.hf_url,
        hf_dataset=payload.hf_dataset,
        hf_dataset_path=payload.hf_dataset_path,
        privacy_filter=payload.privacy_filter,
        privacy_filter_path=payload.privacy_filter_path,
        download_privacy_filter=payload.download_privacy_filter,
        privacy_filter_device=payload.privacy_filter_device,
        privacy_filter_variant=payload.privacy_filter_variant,
        show_redactions=payload.show_redactions,
        current_session_id=current_sid,
        error=payload.error,
    )


async def _handle_subagents(
    payload: SubagentsCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    if payload.error is not None:
        return _error_outcome(payload.error)
    return await subagents_handlers.handle_subagents_command(
        args.context, agent_name=args.current_agent, action=payload.action
    )


async def _handle_card(payload: CardCommand, args: _StandardDispatchArgs) -> CommandOutcome:
    if payload.error:
        return _error_outcome(payload.error)
    if payload.action == "show":
        outcome = await agent_card_handlers.handle_card_show(
            args.context,
            manager=args.prompt_provider,
            current_agent=args.current_agent,
            target_agent=payload.agent_name,
        )
    else:
        outcome = await agent_card_handlers.handle_card_load(
            args.context,
            manager=args.prompt_provider,
            filename=payload.source,
            add_tool=payload.as_tool,
            remove_tool=False,
            current_agent=args.current_agent,
        )
    if outcome.requires_refresh and args.on_agents_refreshed is not None:
        args.on_agents_refreshed(outcome)
    return outcome


async def _handle_agent(payload: AgentCommand, args: _StandardDispatchArgs) -> CommandOutcome:
    if payload.error:
        return _error_outcome(payload.error)
    return await agent_card_handlers.handle_agent_command(
        args.context,
        manager=args.prompt_provider,
        current_agent=args.current_agent,
        action=payload.action,
        target_agent=payload.agent_name,
    )


async def _handle_reload_agents(
    _payload: ReloadAgentsCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    outcome = await agent_card_handlers.handle_reload_agents(
        args.context, manager=args.prompt_provider
    )
    if outcome.requires_refresh and args.on_agents_refreshed is not None:
        args.on_agents_refreshed(outcome)
    return outcome


async def _handle_save_history(
    payload: SaveHistoryCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await history_handlers.handle_history_save(
        args.context,
        agent_name=args.current_agent,
        filename=payload.filename,
        send_func=args.quiet_send_func,
    )


async def _handle_load_history(
    payload: LoadHistoryCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    outcome = await history_handlers.handle_history_load(
        args.context,
        agent_name=args.current_agent,
        filename=payload.filename,
        error=payload.error,
    )
    if args.on_history_mutated is not None:
        args.on_history_mutated(args.current_agent)
    return outcome


async def _handle_history_view(
    payload: HistoryViewCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await history_handlers.handle_show_history(
        args.context,
        agent_name=payload.agent or args.current_agent,
        typed_turns=payload.view == "overview",
    )


async def _handle_history_navigation(
    payload: HistoryRewindCommand | HistoryBranchCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    if isinstance(payload, HistoryRewindCommand):
        outcome = await history_handlers.handle_history_rewind(
            args.context,
            agent_name=args.current_agent,
            turn_index=payload.turn_index,
            error=payload.error,
        )
    else:
        outcome = await history_handlers.handle_journal_history(
            args.context,
            agent_name=args.current_agent,
            action=payload.action,
            branch=payload.branch,
        )
    if args.on_history_mutated and (outcome.requires_refresh or outcome.buffer_prefill is not None):
        args.on_history_mutated(args.current_agent)
    return outcome


async def _handle_history_review(
    payload: HistoryReviewCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await history_handlers.handle_history_review(
        args.context,
        agent_name=args.current_agent,
        turn_index=payload.turn_index,
        error=payload.error,
        action=payload.action,
    )


async def _handle_history_fix(
    payload: HistoryFixCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    target = payload.agent or args.current_agent
    outcome = await history_handlers.handle_history_fix(args.context, agent_name=target)
    if target == args.current_agent and args.on_history_mutated and outcome.requires_refresh:
        args.on_history_mutated(target)
    return outcome


async def _handle_history_webclear(
    payload: HistoryWebClearCommand, args: _StandardDispatchArgs
) -> CommandOutcome:
    return await history_handlers.handle_history_webclear(
        args.context, agent_name=payload.agent or args.current_agent
    )


async def _handle_clear(payload: ClearCommand, args: _StandardDispatchArgs) -> CommandOutcome:
    target_agent = payload.agent or args.current_agent
    if payload.kind == "clear_last":
        outcome = await history_handlers.handle_history_clear_last(
            args.context, agent_name=target_agent
        )
        if target_agent == args.current_agent and args.on_history_mutated is not None:
            args.on_history_mutated(target_agent)
        return outcome

    outcome = await history_handlers.handle_history_clear_all(args.context, agent_name=target_agent)
    if (
        target_agent == args.current_agent
        and args.on_history_cleared_all is not None
        and not any(message.channel == "error" for message in outcome.messages)
    ):
        args.on_history_cleared_all(target_agent)
    return outcome


_STANDARD_PAYLOAD_HANDLERS: dict[type[CommandPayload], _StandardPayloadHandler] = {
    ListPromptsCommand: _handle_list_prompts,
    SelectPromptCommand: _handle_select_prompt,
    LoadPromptCommand: _handle_load_prompt,
    CompactCommand: _handle_compact,
    WarmCommand: _handle_warm,
    ListSessionsCommand: _handle_list_sessions,
    CreateSessionCommand: _handle_create_session,
    ResumeSessionCommand: _handle_resume_or_switch_session,
    SwitchSessionCommand: _handle_resume_or_switch_session,
    ClearSessionsCommand: _handle_clear_sessions,
    PinSessionCommand: _handle_pin_session,
    UnpinSessionCommand: _handle_unpin_session,
    TitleSessionCommand: _handle_title_session,
    ForkSessionCommand: _handle_fork_session,
    ExportSessionCommand: _handle_export_session,
    SubagentsCommand: _handle_subagents,
    CardCommand: _handle_card,
    AgentCommand: _handle_agent,
    ReloadAgentsCommand: _handle_reload_agents,
    SaveHistoryCommand: _handle_save_history,
    LoadHistoryCommand: _handle_load_history,
    HistoryViewCommand: _handle_history_view,
    HistoryRewindCommand: _handle_history_navigation,
    HistoryBranchCommand: _handle_history_navigation,
    HistoryReviewCommand: _handle_history_review,
    HistoryFixCommand: _handle_history_fix,
    HistoryWebClearCommand: _handle_history_webclear,
    ClearCommand: _handle_clear,
}


async def dispatch_standard_command_payload(
    payload: CommandPayload,
    *,
    context: CommandContext,
    prompt_provider: Any,
    current_agent: str,
    quiet_send_func: Callable[[Any, str], Awaitable[str]] | None = None,
    on_agents_refreshed: Callable[[CommandOutcome], None] | None = None,
    on_history_mutated: Callable[[str], None] | None = None,
    on_history_cleared_all: Callable[[str], None] | None = None,
) -> CommandOutcome | None:
    """Dispatch any standard ``CommandOutcome``-producing ``CommandPayload``.

    Returns ``None`` when ``payload`` is a UI-specific command not in the standard
    route table (such as ``SwitchAgentCommand``, ``ShellCommand``, ``AttachCommand``,
    ``McpConnectCommand``, ``A2ACommand``, ``UnknownCommand``, or ``CommandError``).
    """
    route = OUTCOME_ROUTES_BY_PAYLOAD_TYPE.get(type(payload))
    if route is not None:
        handler = build_route_handler(
            payload,
            route=route,
            prompt_provider=prompt_provider,
            agent=current_agent,
        )
        if handler is None:
            return None
        return await handler(context)

    standard_handler = _STANDARD_PAYLOAD_HANDLERS.get(type(payload))
    if standard_handler is None:
        return None

    return await standard_handler(
        payload,
        _StandardDispatchArgs(
            context=context,
            prompt_provider=prompt_provider,
            current_agent=current_agent,
            quiet_send_func=quiet_send_func,
            on_agents_refreshed=on_agents_refreshed,
            on_history_mutated=on_history_mutated,
            on_history_cleared_all=on_history_cleared_all,
        ),
    )
