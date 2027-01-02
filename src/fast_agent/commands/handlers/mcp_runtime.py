"""Runtime MCP connect/list/disconnect command handlers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, TypeAlias, cast

from rich.text import Text

from fast_agent.commands.mcp_command_intents import mcp_server_command
from fast_agent.commands.results import CommandOutcome
from fast_agent.mcp.connect_targets import (
    McpConnectMode,
    ParsedMcpConnectRequest,
    build_server_config_from_target,
    connect_env_name,
    redact_mcp_url,
    render_normalized_target,
    resolve_connect_auth_token,
)
from fast_agent.mcp.events_extension import server_supports_mcp_events
from fast_agent.mcp.failures import (
    MCPFailureSurface,
    classify_mcp_failure,
    render_mcp_failure,
    startup_failure_diagnostic,
)
from fast_agent.mcp.mcp_aggregator import MCPAttachOptions, MCPAttachResult
from fast_agent.mcp.runtime import McpInventoryUnavailable
from fast_agent.mcp.server_config import McpConfig
from fast_agent.mcp.server_entry import McpEnvBinding
from fast_agent.mcp.server_lifecycle import ServerPhase
from fast_agent.mcp.stdio_startup import STDIO_STARTUP_TIMEOUT_SECONDS
from fast_agent.mcp.tasks_extension import server_supports_tasks
from fast_agent.tools.tool_surface import CachedToolSurfaceProvider, ToolSurfaceProvider
from fast_agent.utils.commandline import join_commandline
from fast_agent.utils.count_display import format_count_parts
from fast_agent.utils.numeric import nonnegative_int_or_none
from fast_agent.utils.text import strip_to_none

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from fast_agent.commands.context import CommandContext
    from fast_agent.commands.mcp_command_intents import McpConfigQuery
    from fast_agent.config import MCPServerSettings
    from fast_agent.mcp.oauth_client import OAuthEvent
    from fast_agent.mcp.runtime import McpRuntime
    from fast_agent.mcp.server_config import McpServerConfig
    from fast_agent.mcp.server_lifecycle import ServerInventory
    from fast_agent.tools.tool_surface import ToolSurface


_McpConnectRuntimeMode: TypeAlias = McpConnectMode


@dataclass(slots=True)
class _OAuthProgressState:
    links_seen: set[str]
    links_ordered: list[str]


@dataclass(frozen=True, slots=True)
class _McpConnectPlan:
    mode: _McpConnectRuntimeMode
    server_name: str
    config: "MCPServerSettings | None"
    configured: bool
    attach_options: MCPAttachOptions


def _resolve_request_auth(request: ParsedMcpConnectRequest) -> ParsedMcpConnectRequest:
    auth_token = request.options.auth_token
    if auth_token is None:
        return request
    return replace(
        request,
        options=replace(
            request.options,
            auth_token=resolve_connect_auth_token(auth_token),
        ),
    )


def _describe_server_config_source(
    server_config: Mapping[str, object] | MCPServerSettings,
) -> str | None:
    """Return a concise url/command description for an MCP server config."""

    if isinstance(server_config, Mapping):
        config_mapping = cast("Mapping[str, object]", server_config)
        url_value = config_mapping.get("url")
        command_value = config_mapping.get("command")
        args_value = config_mapping.get("args")
    else:
        url_value = server_config.url
        command_value = server_config.command
        args_value = server_config.args

    url = strip_to_none(url_value) if isinstance(url_value, str) else None
    if url is not None:
        return redact_mcp_url(url)

    command = strip_to_none(command_value) if isinstance(command_value, str) else None
    if command is not None:
        args: list[str] = []
        if isinstance(args_value, list):
            args = [str(value) for value in args_value]
        return join_commandline([command, *args], syntax="posix")

    return None


def _agent_config(ctx: CommandContext, agent_name: str) -> McpConfig | None:
    try:
        agent = ctx.agent_provider._agent(agent_name)
    except LookupError:
        return None
    config = getattr(agent, "mcp_config", None)
    return config if isinstance(config, McpConfig) else None


def _resolve_configured_source_from_context(
    ctx: "CommandContext",
    server_name: str,
) -> str | None:
    """Resolve configured server description from runtime settings."""

    config = _agent_config(ctx, ctx.current_agent_name)
    if config and server_name in config.session_keys():
        # The original settings may describe an entirely different connection.
        return None
    try:
        settings = ctx.resolve_settings()
    except Exception:
        return None

    mcp_settings = settings.mcp
    if mcp_settings is None:
        return None

    server_config = mcp_settings.servers.get(server_name)
    if server_config is None:
        return None
    return _describe_server_config_source(server_config)


def _configured_connect_server(
    ctx: "CommandContext",
    parsed: ParsedMcpConnectRequest,
    *,
    enabled: bool,
) -> tuple[str, _McpConnectRuntimeMode] | None:
    target = parsed.target
    candidate = parsed.configured_name_candidate
    if not enabled or (
        candidate is None
        and (
            target.mode != "stdio"
            or target.command is None
            or target.args
            or target.server_name is not None
            or parsed.options.auth_token is not None
            or parsed.options.protocol_mode is not None
        )
    ):
        return None

    server_name = candidate or target.command
    if server_name is None:
        return None
    config = _agent_config(ctx, ctx.current_agent_name)
    if config and (transport := config.configured_transport(server_name)):
        return server_name, "stdio" if transport == "stdio" else "url"
    mcp_settings = ctx.resolve_settings().mcp
    if mcp_settings is None or (server_config := mcp_settings.servers.get(server_name)) is None:
        return None
    return server_name, "url" if server_config.url is not None else "stdio"


@dataclass(frozen=True, slots=True)
class _McpAttachCounts:
    tools_added_count: int
    prompts_added_count: int
    tools_refreshed_count: int
    prompts_refreshed_count: int
    skills_count: int | None = None

    @property
    def new_count(self) -> int:
        return self.tools_added_count + self.prompts_added_count

    @property
    def added(self) -> "_McpResourceCounts":
        return _McpResourceCounts(
            tools=self.tools_added_count,
            prompts=self.prompts_added_count,
        )

    @property
    def refreshed(self) -> "_McpResourceCounts":
        return _McpResourceCounts(
            tools=self.tools_refreshed_count,
            prompts=self.prompts_refreshed_count,
        )


@dataclass(frozen=True, slots=True)
class _McpResourceCounts:
    tools: int
    prompts: int


def _format_connect_summary(
    *,
    server_name: str,
    verb: str,
    counts: _McpAttachCounts,
    reconnected: bool = False,
    tools_via_search: bool = False,
    events_supported: bool = False,
    tasks_supported: bool = False,
) -> Text:
    summary = Text()
    summary.append(server_name)
    summary.append(f" {verb}", style="dim")

    tool_count = counts.tools_refreshed_count if reconnected else counts.tools_added_count
    prompt_count = counts.prompts_refreshed_count if reconnected else counts.prompts_added_count

    summary.append(" · ", style="dim")
    _append_counted_resource(summary, tool_count, "tool")
    if tools_via_search:
        summary.append(" via search", style="dim")

    if prompt_count > 0:
        summary.append(" · ", style="dim")
        _append_counted_resource(summary, prompt_count, "prompt")

    if reconnected and counts.new_count > 0:
        summary.append(" · ", style="dim")
        summary.append(str(counts.new_count), style="bold bright_cyan")
        summary.append(" new", style="dim")

    if counts.skills_count is not None and counts.skills_count > 0:
        summary.append(" · ", style="dim")
        _append_counted_resource(summary, counts.skills_count, "skill")

    if events_supported:
        summary.append(" · events", style="dim")

    if tasks_supported:
        summary.append(" · tasks", style="dim")

    return summary


def _format_removed_summary(counts: _McpResourceCounts) -> Text:
    return _format_resource_change_summary("Removed", counts)


def _format_resource_change_summary(
    action: str,
    counts: _McpResourceCounts,
    *,
    trailing_period: bool = True,
) -> Text:
    summary = Text()
    summary.append(f"{action} ", style="dim")
    _append_resource_pair(summary, counts)
    if trailing_period:
        summary.append(".", style="dim")
    return summary


def _append_resource_pair(summary: Text, counts: _McpResourceCounts) -> None:
    _append_counted_resource(summary, counts.tools, "tool")
    summary.append(" and ", style="dim")
    _append_counted_resource(summary, counts.prompts, "prompt")


def _append_counted_resource(summary: Text, count: int, singular: str) -> None:
    count_text, label = format_count_parts(count, singular)
    summary.append(count_text, style="bold bright_cyan")
    summary.append(f" {label}", style="dim")


def _mcp_attach_counts(result: MCPAttachResult) -> _McpAttachCounts:
    tools_added_count = len(result.tools_added)
    prompts_added_count = len(result.prompts_added)
    tools_total = nonnegative_int_or_none(result.tools_total)
    prompts_total = nonnegative_int_or_none(result.prompts_total)
    skills_total = nonnegative_int_or_none(result.skills_total)
    tools_refreshed_count = tools_total if tools_total is not None else tools_added_count
    prompts_refreshed_count = prompts_total if prompts_total is not None else prompts_added_count
    return _McpAttachCounts(
        tools_added_count=tools_added_count,
        prompts_added_count=prompts_added_count,
        tools_refreshed_count=tools_refreshed_count,
        prompts_refreshed_count=prompts_refreshed_count,
        skills_count=skills_total,
    )


async def _server_tools_via_search(
    ctx: CommandContext,
    *,
    agent_name: str,
    server_name: str,
) -> bool:
    """Return True when the attached server's functions are deferred behind PTC tool search."""
    agent = ctx.agent_provider._agent(agent_name)
    if isinstance(agent, CachedToolSurfaceProvider):
        # The attachment already populated the catalog. Reporting it must not
        # refresh unrelated servers, or turn their failures into attach failures.
        surface = await agent.cached_tool_surface()
    elif isinstance(agent, ToolSurfaceProvider):
        surface = await agent.tool_surface()
    else:
        return False
    return server_name in _deferred_sources(surface)


def _deferred_sources(surface: ToolSurface) -> set[str]:
    if surface.programmatic is None:
        return set()
    return {tool.source for tool in surface.programmatic_functions(deferred=True) if tool.source}


async def startup_connect_summaries(agent: object, server_names: Sequence[str]) -> list[Text]:
    """Describe CLI-requested attachments without connecting or refreshing any servers."""
    aggregator = getattr(agent, "aggregator", None)
    if aggregator is None:
        return []
    statuses = {
        status.server_key or status.server_name: status
        for status in aggregator.cached_server_status().values()
    }
    deferred = (
        _deferred_sources(await agent.cached_tool_surface())
        if isinstance(agent, CachedToolSurfaceProvider)
        else set()
    )
    summaries = []
    for key in dict.fromkeys(server_names):
        status = statuses.get(key)
        if status is None or status.is_connected is False:
            continue
        capabilities = aggregator.cached_capabilities(key)
        summaries.append(
            _format_connect_summary(
                server_name=status.server_name,
                verb="connected" if status.is_connected else "attached",
                counts=_McpAttachCounts(
                    tools_added_count=status.tools_count or 0,
                    prompts_added_count=status.prompts_count or 0,
                    tools_refreshed_count=0,
                    prompts_refreshed_count=0,
                    skills_count=status.skills_count,
                ),
                tools_via_search=status.server_name in deferred,
                events_supported=server_supports_mcp_events(capabilities),
                tasks_supported=server_supports_tasks(capabilities),
            )
        )
    return summaries


def _agent_has_tool_cache_tags(ctx: CommandContext | None, agent_name: str) -> bool:
    if ctx is None:
        return False
    try:
        agent = ctx.agent_provider._agent(agent_name)
    except Exception:
        return False
    aggregator = getattr(agent, "aggregator", None)
    get_states = getattr(aggregator, "get_tool_cache_states", None)
    if not callable(get_states):
        return False
    with suppress(Exception):
        return any(state.tool_tags for state in get_states())
    return False


async def handle_mcp_config(
    ctx: CommandContext, *, agent_name: str, argument: McpConfigQuery
) -> CommandOutcome:
    outcome = CommandOutcome()
    config = _agent_config(ctx, agent_name)
    if config is None:
        outcome.add_message("MCP configuration is unavailable for this agent.", channel="error")
        return outcome
    try:
        if argument.description is None:
            server = config.get(argument.server_name)
        else:
            server = config.set_description(argument.server_name, argument.description)
    except ValueError as exc:
        outcome.add_message(str(exc), channel="error")
        return outcome

    payload = json.dumps(asdict(server), ensure_ascii=False, indent=2)
    outcome.direct_response = payload
    outcome.add_message(payload, verbatim=True, right_info="mcp config", agent_name=agent_name)
    return outcome


async def handle_mcp_list(
    ctx: "CommandContext | None" = None,
    *,
    manager: McpRuntime,
    agent_name: str,
) -> CommandOutcome:
    outcome = CommandOutcome()
    try:
        inventory = await manager.inventory(agent_name)
    except McpInventoryUnavailable as exc:
        outcome.add_message(str(exc), channel="error")
        return outcome
    attached = [s.label for s in inventory.attached]
    failed_names = sorted(s.label for s in inventory.failed)
    detached = sorted(s.label for s in inventory.attachable)

    if not attached:
        outcome.add_message("No MCP servers attached.", channel="warning", right_info="mcp")
    else:
        outcome.add_message(
            "Attached MCP servers: " + ", ".join(attached),
            right_info="mcp",
            agent_name=agent_name,
        )
        if _agent_has_tool_cache_tags(ctx, agent_name):
            outcome.add_message(
                "Use /tools cache to inspect or refresh tool list caches.",
                channel="info",
                right_info="mcp",
                agent_name=agent_name,
            )

    if failed_names:
        outcome.add_message(
            "Failed MCP connections: " + ", ".join(failed_names) + ". See /mcp for details.",
            channel="warning",
            right_info="mcp",
            agent_name=agent_name,
        )
    if detached:
        outcome.add_message(
            "Configured but detached: " + ", ".join(detached),
            channel="info",
            right_info="mcp",
            agent_name=agent_name,
        )

    return outcome


async def _mutation_inventory(manager: McpRuntime, agent_name: str) -> ServerInventory | None:
    try:
        return await manager.inventory(agent_name)
    except McpInventoryUnavailable:
        # Callback-only hosts without listing support still accept exact keys.
        return None


async def handle_mcp_attach(
    ctx: CommandContext,
    *,
    manager: McpRuntime,
    agent_name: str,
    server_name: str,
) -> CommandOutcome:
    outcome = CommandOutcome()
    key = server_name
    try:
        inventory = await _mutation_inventory(manager, agent_name)
        try:
            server = inventory.resolve(server_name) if inventory is not None else None
        except ValueError as exc:
            outcome.add_message(
                str(exc), channel="warning", right_info="mcp", agent_name=agent_name
            )
            return outcome
        # The runtime can still attach definitions outside the current selection.
        if server is not None:
            key = server.key
        result = await manager.attach(agent_name, key)
    except Exception as exc:
        source = _resolve_configured_source_from_context(ctx, key)
        failure = classify_mcp_failure(
            exc,
            server_name=server_name,
            origin="central" if source else "card",
            surface="configured_attach",
            input_ref=source or server_name,
            stage="initialize",
        )
        outcome.add_message(
            render_mcp_failure(failure),
            channel="error",
            metadata={"mcp_failure": failure},
        )
        return outcome

    if result.already_attached:
        reconnect_command = mcp_server_command("reconnect", server_name)
        outcome.add_message(
            (
                f"MCP server '{server_name}' is already attached via {result.transport}. "
                f"Use `{reconnect_command}` to reconnect and refresh capabilities."
            ),
            channel="warning",
            right_info="mcp",
            agent_name=agent_name,
        )
        return outcome

    tools_via_search = await _server_tools_via_search(
        ctx, agent_name=agent_name, server_name=result.server_name
    )
    summary = _format_connect_summary(
        server_name=server_name,
        verb="attached",
        counts=_mcp_attach_counts(result),
        tools_via_search=tools_via_search,
        events_supported=result.events_supported,
        tasks_supported=result.tasks_supported,
    )
    outcome.add_message(
        summary,
        right_info="mcp",
        agent_name=agent_name,
    )
    for warning in result.warnings:
        outcome.add_message(warning, channel="warning", right_info="mcp", agent_name=agent_name)
    return outcome


async def _emit_connect_progress(
    on_progress: Callable[[str], Awaitable[None]] | None,
    message: str,
) -> None:
    if on_progress is None:
        return
    with suppress(Exception):
        await on_progress(message)


async def _emit_connect_oauth_event(
    event: OAuthEvent,
    *,
    on_progress: Callable[[str], Awaitable[None]] | None,
    on_oauth_event: Callable[[OAuthEvent], Awaitable[None]] | None,
    progress_state: _OAuthProgressState,
) -> None:
    if on_oauth_event is not None:
        with suppress(Exception):
            await on_oauth_event(event)

    if event.event_type == "authorization_url" and event.url:
        if event.url not in progress_state.links_seen:
            progress_state.links_seen.add(event.url)
            progress_state.links_ordered.append(event.url)
            await _emit_connect_progress(
                on_progress,
                f"Open this link to authorize: {event.url}",
            )
        return

    oauth_progress_messages = {
        "wait_start": event.message or "Waiting for OAuth callback (startup timer paused)…",
        "wait_end": event.message or "OAuth callback wait complete.",
        "callback_received": event.message or "OAuth callback received. Completing token exchange…",
    }
    if event.event_type in oauth_progress_messages:
        await _emit_connect_progress(on_progress, oauth_progress_messages[event.event_type])
        return

    if event.event_type == "oauth_error" and event.message:
        await _emit_connect_progress(on_progress, f"OAuth status: {event.message}")


def _default_connect_timeout_seconds(
    *,
    mode: _McpConnectRuntimeMode,
    trigger_oauth: bool | None,
) -> float:
    # OAuth-backed URL servers often need additional non-callback time for
    # metadata discovery and token exchange after the browser callback.
    if mode == "url":
        return 30.0 if trigger_oauth is not False else 10.0
    return STDIO_STARTUP_TIMEOUT_SECONDS


def _connect_server_config(
    *,
    ctx: "CommandContext",
    parsed: ParsedMcpConnectRequest,
) -> tuple[str, MCPServerSettings | None]:
    overrides: dict[str, object] = {}
    settings = ctx.resolve_settings()
    if settings.mcp is not None:
        overrides["definition_cache"] = settings.mcp.defaults.definition_cache
        overrides["zero_ttl_policy"] = settings.mcp.defaults.zero_ttl_policy
    if parsed.options.protocol_mode is not None:
        overrides["protocol_mode"] = parsed.options.protocol_mode
    built_config = build_server_config_from_target(
        parsed.target,
        auth_token=parsed.options.auth_token,
        overrides=overrides or None,
    )
    return built_config.server_name, built_config.settings


def _build_connect_plan(
    *,
    ctx: "CommandContext",
    parsed: ParsedMcpConnectRequest,
    resolve_configured_name: bool,
) -> _McpConnectPlan:
    configured_server = _configured_connect_server(
        ctx,
        parsed,
        enabled=resolve_configured_name,
    )
    if configured_server is None:
        if parsed.configured_name_parse_error is not None:
            raise ValueError(parsed.configured_name_parse_error)
        server_name, config = _connect_server_config(ctx=ctx, parsed=parsed)
        mode = parsed.target.mode
    else:
        server_name, mode = configured_server
        config = None

    startup_timeout_seconds = parsed.options.timeout_seconds
    if startup_timeout_seconds is None:
        startup_timeout_seconds = _default_connect_timeout_seconds(
            mode=mode,
            trigger_oauth=parsed.options.trigger_oauth,
        )
    attach_options = MCPAttachOptions(
        startup_timeout_seconds=startup_timeout_seconds,
        trigger_oauth=parsed.options.trigger_oauth,
        force_reconnect=parsed.options.force_reconnect,
        reconnect_on_disconnect=parsed.options.reconnect_on_disconnect,
    )
    return _McpConnectPlan(
        mode=mode,
        server_name=server_name,
        config=config,
        configured=configured_server is not None,
        attach_options=attach_options,
    )


async def _add_connect_success_messages(
    outcome: CommandOutcome,
    ctx: CommandContext,
    *,
    result: MCPAttachResult,
    force_reconnect: bool,
    server_name: str,
    agent_name: str,
    on_progress: Callable[[str], Awaitable[None]] | None,
) -> None:
    if result.already_attached and not force_reconnect:
        message_text = (
            f"MCP server '{server_name}' is already attached. "
            "Use --reconnect to force reconnect and refresh tools."
        )
        outcome.add_message(
            message_text,
            channel="warning",
            right_info="mcp",
            agent_name=agent_name,
            metadata={
                "mcp_connect_status": "already_attached",
                "mcp_connect_details": message_text,
            },
        )
        await _emit_connect_progress(
            on_progress,
            f"MCP server '{server_name}' is already connected.",
        )
        return

    reconnected = result.already_attached and force_reconnect
    verb = "reconnected" if reconnected else "connected"
    tools_via_search = await _server_tools_via_search(
        ctx, agent_name=agent_name, server_name=result.server_name
    )
    summary = _format_connect_summary(
        server_name=server_name,
        verb=verb,
        counts=_mcp_attach_counts(result),
        reconnected=reconnected,
        tools_via_search=tools_via_search,
        events_supported=result.events_supported,
        tasks_supported=result.tasks_supported,
    )
    outcome.add_message(
        summary,
        right_info="mcp",
        agent_name=agent_name,
        metadata={
            "mcp_connect_status": verb,
            "mcp_connect_details": summary.plain,
        },
    )
    await _emit_connect_progress(on_progress, summary.plain)


async def handle_mcp_connect(
    ctx: "CommandContext",
    *,
    manager: McpRuntime,
    agent_name: str,
    request: ParsedMcpConnectRequest,
    resolve_configured_name: bool = False,
    surface: MCPFailureSurface = "terminal_connect",
    on_progress: Callable[[str], Awaitable[None]] | None = None,
    on_oauth_event: Callable[[OAuthEvent], Awaitable[None]] | None = None,
) -> CommandOutcome:
    outcome = CommandOutcome()
    await _emit_connect_progress(on_progress, "Preparing MCP connection…")

    try:
        parsed = _resolve_request_auth(request)
        plan = _build_connect_plan(
            ctx=ctx,
            parsed=parsed,
            resolve_configured_name=resolve_configured_name,
        )
        if plan.config and plan.config.url and request.options.auth_token:
            if variable := connect_env_name(request.options.auth_token, allow_bearer=True):
                plan.config._env_binding = McpEnvBinding(
                    "headers", "Authorization", variable, bearer=True
                )
    except ValueError as exc:
        failure = classify_mcp_failure(
            exc,
            server_name=request.target.server_name,
            origin="session",
            surface=surface,
            input_ref=render_normalized_target(request.target),
            stage="parse",
            explicit_auth=request.options.auth_token is not None,
        )
        outcome.add_message(
            render_mcp_failure(
                failure,
                output_format="markdown" if surface == "acp_connect" else "terminal",
            ),
            channel="error",
            render_markdown=surface == "acp_connect",
            metadata={"mcp_failure": failure},
        )
        return outcome
    return await _execute_connect_plan(
        ctx,
        manager=manager,
        agent_name=agent_name,
        plan=plan,
        parsed=parsed,
        surface=surface,
        on_progress=on_progress,
        on_oauth_event=on_oauth_event,
    )


async def handle_mcp_connect_selected(
    ctx: CommandContext,
    *,
    manager: McpRuntime,
    agent_name: str,
    server: McpServerConfig,
) -> CommandOutcome:
    """Connect the exact row, never parsing a missing or renamed key as a shell command."""
    config = _agent_config(ctx, agent_name)
    if not config or not server.target_editable or server not in config.servers():
        raise ValueError("Server changed. Choose a server again.")
    mode = "stdio" if server.transport == "stdio" else "url"
    plan = _McpConnectPlan(
        mode=mode,
        server_name=server.key,
        configured=True,
        config=None,
        attach_options=MCPAttachOptions(
            startup_timeout_seconds=_default_connect_timeout_seconds(mode=mode, trigger_oauth=None)
        ),
    )
    return await _execute_connect_plan(
        ctx,
        manager=manager,
        agent_name=agent_name,
        plan=plan,
        parsed=None,
        surface="terminal_connect",
        on_progress=None,
        on_oauth_event=None,
    )


async def handle_mcp_connect_settings(
    ctx: CommandContext,
    *,
    manager: McpRuntime,
    agent_name: str,
    server_name: str,
    server_config: MCPServerSettings,
    attach_options: MCPAttachOptions | None = None,
    surface: MCPFailureSurface = "terminal_connect",
    on_progress: Callable[[str], Awaitable[None]] | None = None,
    on_oauth_event: Callable[[OAuthEvent], Awaitable[None]] | None = None,
) -> CommandOutcome:
    """Attach prevalidated settings without reparsing an advertised URL as CLI input."""
    await _emit_connect_progress(on_progress, "Preparing MCP connection…")
    mode = "url" if server_config.url else "stdio"
    plan = _McpConnectPlan(
        mode=mode,
        server_name=server_name,
        config=server_config,
        configured=False,
        attach_options=attach_options
        or MCPAttachOptions(
            startup_timeout_seconds=_default_connect_timeout_seconds(mode=mode, trigger_oauth=None)
        ),
    )
    return await _execute_connect_plan(
        ctx,
        manager=manager,
        agent_name=agent_name,
        plan=plan,
        parsed=None,
        surface=surface,
        on_progress=on_progress,
        on_oauth_event=on_oauth_event,
    )


@asynccontextmanager
async def _guard_connect(
    manager: McpRuntime, agent_name: str, server_key: str, surface: MCPFailureSurface
) -> AsyncGenerator[None]:
    """Cancel only a new terminal connection, never an existing retry target."""
    cleanup = surface == "terminal_connect" and bool(server_key)
    if cleanup:
        # Direct connect does not require the host to support listing.
        with suppress(Exception):
            before = await manager.inventory(agent_name)
            previous = before.resolve(server_key, selected=True)
            cleanup = previous is None or previous in before.attachable
    try:
        yield
    except asyncio.CancelledError:
        if cleanup:
            with suppress(Exception, asyncio.CancelledError):
                await manager.detach(agent_name, server_key)
        raise


async def _execute_connect_plan(
    ctx: CommandContext,
    *,
    manager: McpRuntime,
    agent_name: str,
    plan: _McpConnectPlan,
    parsed: ParsedMcpConnectRequest | None,
    surface: MCPFailureSurface,
    on_progress: Callable[[str], Awaitable[None]] | None,
    on_oauth_event: Callable[[OAuthEvent], Awaitable[None]] | None,
) -> CommandOutcome:
    outcome = CommandOutcome()
    oauth_progress_state = _OAuthProgressState(links_seen=set(), links_ordered=[])

    async def emit_oauth_event(event: OAuthEvent) -> None:
        if plan.attach_options.oauth_event_handler:
            await plan.attach_options.oauth_event_handler(event)
        await _emit_connect_oauth_event(
            event,
            on_progress=on_progress,
            on_oauth_event=on_oauth_event,
            progress_state=oauth_progress_state,
        )

    options = plan.attach_options
    if on_progress is not None or on_oauth_event is not None:
        options = replace(
            options, oauth_event_handler=emit_oauth_event, allow_oauth_paste_fallback=False
        )
    progress_message = (
        f"Connecting configured MCP server '{plan.server_name}'…"
        if plan.configured
        else f"Connecting MCP server '{plan.server_name}' via {plan.mode}…"
    )
    await _emit_connect_progress(on_progress, progress_message)

    async with _guard_connect(manager, agent_name, plan.server_name, surface):
        try:
            result = await manager.attach(
                agent_name, plan.server_name, config=plan.config, options=options
            )
        except Exception as exc:
            await _emit_connect_progress(
                on_progress, f"Failed to connect MCP server '{plan.server_name}'."
            )
            if plan.configured:
                input_ref = _resolve_configured_source_from_context(ctx, plan.server_name)
            elif parsed is not None:
                input_ref = parsed.target.input_url or render_normalized_target(parsed.target)
            else:
                assert plan.config is not None
                input_ref = _describe_server_config_source(plan.config)
            failure = classify_mcp_failure(
                exc,
                server_name=plan.server_name,
                origin="central" if plan.configured else "session",
                surface=surface,
                input_ref=input_ref or plan.server_name,
                stage="initialize",
                explicit_auth=(
                    parsed.options.auth_token is not None
                    if parsed is not None
                    else bool(plan.config and plan.config.access_token)
                ),
            )
            outcome.add_message(
                render_mcp_failure(
                    failure,
                    output_format="markdown" if surface == "acp_connect" else "terminal",
                ),
                channel="error",
                right_info="mcp",
                agent_name=agent_name,
                render_markdown=surface == "acp_connect",
                metadata={"mcp_failure": failure},
            )
            return outcome

        await _add_connect_success_messages(
            outcome,
            ctx,
            result=result,
            force_reconnect=options.force_reconnect,
            server_name=plan.server_name,
            agent_name=agent_name,
            on_progress=on_progress,
        )
    if (
        parsed is not None
        and parsed.target.mode == "url"
        and parsed.target.input_url is not None
        and parsed.target.url != parsed.target.input_url
    ):
        outcome.add_message(
            (
                f"Resolved MCP URL '{redact_mcp_url(parsed.target.input_url)}' to "
                f"'{redact_mcp_url(parsed.target.url or parsed.target.input_url)}'. "
                "Automatic '/mcp' suffixing is deprecated; pass the complete URL explicitly."
            ),
            channel="warning",
            right_info="mcp",
            agent_name=agent_name,
        )
    for warning in result.warnings:
        outcome.add_message(warning, channel="warning", right_info="mcp", agent_name=agent_name)

    if oauth_progress_state.links_ordered:
        outcome.add_message(
            f"OAuth authorization link: {oauth_progress_state.links_ordered[-1]}",
            channel="info",
            right_info="mcp",
            agent_name=agent_name,
        )

    return outcome


async def handle_mcp_disconnect(
    ctx: CommandContext | None,
    *,
    manager: McpRuntime,
    agent_name: str,
    server_name: str,
) -> CommandOutcome:
    outcome = CommandOutcome()
    try:
        inventory = await _mutation_inventory(manager, agent_name)
        try:
            server = inventory.resolve(server_name) if inventory is not None else None
        except ValueError as exc:
            outcome.add_message(
                str(exc), channel="warning", right_info="mcp", agent_name=agent_name
            )
            return outcome
        if inventory is None:
            result = await manager.detach(agent_name, server_name)
        elif server is not None and server.phase.can_reconnect:
            result = await manager.detach(agent_name, server.key)
        else:
            result = None
    except Exception as exc:
        outcome.add_message(f"Failed to disconnect MCP server: {exc}", channel="error")
        return outcome

    if result is None or not result.detached:
        outcome.add_message(
            f"MCP server '{server_name}' was not attached.",
            channel="warning",
            right_info="mcp",
            agent_name=agent_name,
        )
        return outcome

    if server is not None and server.phase is ServerPhase.FAILED:
        outcome.add_message(
            f"Dismissed failed MCP server '{server_name}'.", right_info="mcp", agent_name=agent_name
        )
        return outcome

    outcome.add_message(
        f"Disconnected MCP server '{server_name}'.",
        right_info="mcp",
        agent_name=agent_name,
    )
    outcome.add_message(
        _format_removed_summary(
            _McpResourceCounts(tools=len(result.tools_removed), prompts=len(result.prompts_removed))
        ),
        right_info="mcp",
        agent_name=agent_name,
    )

    return outcome


async def handle_mcp_reconnect(
    ctx: CommandContext,
    *,
    manager: McpRuntime,
    agent_name: str,
    server_name: str,
    selected: bool = False,
) -> CommandOutcome:
    outcome = CommandOutcome()
    try:
        inventory = await manager.inventory(agent_name)
    except Exception as exc:
        outcome.add_message(f"Failed to list attached MCP servers: {exc}", channel="error")
        return outcome
    try:
        server = inventory.resolve(server_name, selected=selected)
    except ValueError as exc:
        outcome.add_message(str(exc), channel="warning", right_info="mcp", agent_name=agent_name)
        return outcome

    if server is None or not server.phase.can_reconnect:
        if server is not None and server in inventory.attachable:
            attach_command = mcp_server_command("attach", server.label if selected else server_name)
            message = (
                f"MCP server '{server_name}' is configured but not attached. "
                f"Use `{attach_command}`."
            )
        else:
            message = (
                f"MCP server '{server_name}' is not currently attached. "
                "Use `/mcp connect --name <name> <target>` to connect it first."
            )
        outcome.add_message(message, channel="warning", right_info="mcp", agent_name=agent_name)
        return outcome

    try:
        result = await manager.attach(
            agent_name, server.key, options=MCPAttachOptions(force_reconnect=True)
        )
    except Exception as exc:
        saved = None
        with suppress(Exception):
            saved = (await manager.inventory(agent_name)).failure(server.key)
        # An aborted retry may have restored an older diagnostic.
        reason = (
            saved.summary
            if saved is not None and saved is not server.failure
            else startup_failure_diagnostic(exc)[1]
        )
        outcome.add_message(f"Failed to reconnect MCP server: {reason}", channel="error")
        return outcome

    tools_via_search = await _server_tools_via_search(
        ctx, agent_name=agent_name, server_name=result.server_name
    )
    summary = _format_connect_summary(
        server_name=server.label,
        verb="reconnected",
        counts=_mcp_attach_counts(result),
        reconnected=True,
        tools_via_search=tools_via_search,
        events_supported=result.events_supported,
        tasks_supported=result.tasks_supported,
    )
    outcome.add_message(
        summary,
        right_info="mcp",
        agent_name=agent_name,
        metadata={
            "mcp_connect_status": "reconnected",
            "mcp_connect_details": summary.plain,
        },
    )

    for warning in result.warnings:
        outcome.add_message(warning, channel="warning", right_info="mcp", agent_name=agent_name)

    return outcome


# Text-based callers parse the same three one-server commands.
SERVER_ACTIONS = {
    "attach": handle_mcp_attach,
    "disconnect": handle_mcp_disconnect,
    "reconnect": handle_mcp_reconnect,
}
