import asyncio
import hashlib
import sys
import time
from asyncio import Lock
from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    TypeVar,
    cast,
)

from mcp import GetPromptResult, ReadResourceResult
from mcp.client import CacheMode
from mcp.client.caching import MAX_TTL_MS
from mcp.client.subscriptions import ServerEvent, ToolsListChanged
from mcp.shared.dispatcher import ProgressFnT
from mcp.shared.exceptions import MCPError
from mcp_types import (
    CallToolResult,
    Completion,
    ListPromptsResult,
    ListToolsResult,
    Prompt,
    ResourceTemplate,
    ServerCapabilities,
    TextContent,
    Tool,
)
from opentelemetry import trace
from pydantic import BaseModel, ConfigDict

from fast_agent.config import MCPServerSettings
from fast_agent.context_dependent import ContextDependent
from fast_agent.core.exceptions import ServerSessionTerminatedError
from fast_agent.core.logging.logger import get_logger
from fast_agent.core.logging.progress_payloads import build_progress_payload
from fast_agent.core.model_resolution import get_context_cli_model_override, resolve_model_spec
from fast_agent.event_progress import ProgressAction
from fast_agent.mcp import (
    aggregator_app_integrations,
    aggregator_prompts,
    aggregator_resources,
    aggregator_status,
)
from fast_agent.mcp.aggregator_prompts import _PromptNameResolution as _PromptNameResolution
from fast_agent.mcp.aggregator_resources import canonical_resource_uri as canonical_resource_uri
from fast_agent.mcp.aggregator_status import ServerStats as ServerStats
from fast_agent.mcp.aggregator_status import ServerStatus as ServerStatus
from fast_agent.mcp.app_integrations import (
    AppServerConfig,
    AppToolConfig,
    mark_tool_metadata,
)
from fast_agent.mcp.auth.context import request_bearer_token
from fast_agent.mcp.background_wake import (
    DEFAULT_MAX_CONSECUTIVE_WAKES,
    BackgroundWaitItem,
    BackgroundWake,
    clear_mcp_event_counts,
    record_mcp_event_count,
)
from fast_agent.mcp.client_callback_runtime import (
    AgentSamplingTargetResolver,
    MCPClientCallbackRuntime,
)
from fast_agent.mcp.client_connection import MCPClientConnection
from fast_agent.mcp.client_gateway import (
    is_http_auth_challenge,
    resolve_oauth_mode,
)
from fast_agent.mcp.common import (
    SEP,
    McpDestination,
    create_namespaced_name,
    is_namespaced_name,
)
from fast_agent.mcp.definition_cache_store import (
    CACHE_FORMAT_VERSION,
    DefinitionCacheStore,
    PersistedDefinitionEntry,
    PersistedListEntry,
    PersistedServerInfo,
    definition_cache_label,
)
from fast_agent.mcp.definition_tags import (
    STALE_DEFINITIONS_ERROR_CODE,
    PreparedToolTagContext,
    ServerToolCacheMode,
    ServerToolCacheState,
    ToolCacheRefreshResult,
    extract_primitive_tag,
    extract_result_tag,
    extract_stale_tags,
    get_active_prepared_tool_tags,
    merge_call_meta,
)
from fast_agent.mcp.events_extension import (
    ListEventsResult,
    PollEventsResult,
    server_supports_mcp_events,
)
from fast_agent.mcp.events_stream import EventStream
from fast_agent.mcp.events_subscriptions import (
    EventInboxItem,
    EventServerSnapshot,
    EventSubscription,
    EventSubscriptionManager,
    SubscriptionDelivery,
    SubscriptionOrigin,
    build_event_prompt_message,
    format_event_messages,
)
from fast_agent.mcp.gen_client import gen_client
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.mcp.interfaces import ServerRegistryProtocol
from fast_agent.mcp.mcp_connection_manager import (
    MCPConnectionManager,
    ServerConnection,
    assert_owner_loop,
    bind_owner_loop,
)
from fast_agent.mcp.oauth_client import suppress_interactive_oauth
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.server_declaration import DEFAULT_ZERO_TTL_POLICY
from fast_agent.mcp.skills_extension import (
    GetSkillResult,
    ListSkillsResult,
    ReadResourceDirectoryResult,
)
from fast_agent.mcp.tasks_extension import (
    CancelTaskResult,
    GetTaskResult,
    InputRequests,
    InputResponses,
    UpdateTaskResult,
    server_supports_tasks,
)
from fast_agent.mcp.tasks_manager import (
    McpTaskManager,
    TaskServerSnapshot,
    use_mcp_task_progress_callback,
)
from fast_agent.mcp.tool_execution_handler import NoOpToolExecutionHandler, ToolExecutionHandler
from fast_agent.mcp.tool_permission_handler import (
    NoOpToolPermissionHandler,
    ToolPermissionHandler,
    ToolPermissionResult,
)
from fast_agent.mcp.tool_result_metadata import (
    set_url_elicitation_required_payload,
    url_elicitation_required_payload,
)
from fast_agent.skills.mcp_registry import (
    McpSkillRegistry,
    scan_mcp_skill_registry,
    server_supports_mcp_skills,
)
from fast_agent.skills.mcp_runtime import McpSkillRuntimeManager
from fast_agent.tools.tool_sources import FAST_AGENT_TOOL_SOURCE_META
from fast_agent.ui.startup_screen import startup_screen_pending
from fast_agent.ui.tool_call_ids import format_tool_call_id
from fast_agent.utils.collections import unique_preserve_order
from fast_agent.utils.env import env_flag
from fast_agent.utils.text import strip_casefold

if TYPE_CHECKING:
    from fast_agent.context import Context
    from fast_agent.mcp.oauth_client import OAuthEvent
    from fast_agent.mcp.url_elicitation_required import URLElicitationDisplayItem
    from fast_agent.mcp_server_registry import ServerRegistry


logger = get_logger(__name__)  # This will be replaced per-instance when agent_name is available

_prepared_tool_tags_var: ContextVar[PreparedToolTagContext | None] = ContextVar(
    "mcp_prepared_tool_tags",
    default=None,
)

type MCPOperationClient = MCPClientConnection

# Rotating credentials must not change a server's task identity; routing headers should.
_CREDENTIAL_HEADERS = frozenset({"authorization", "proxy-authorization", "cookie"})

_CONNECTION_ERROR_REPLAY_SAFE_METHODS = frozenset(
    {
        "complete",
        "get_prompt",
        "get_skill",
        "list_events",
        "list_skills",
        "list_prompts",
        "list_resource_templates",
        "list_resources",
        "list_tools",
        "poll_events",
        "read_directory",
        "read_resource",
    }
)


class _EventsWakeSource:
    """WakeSource adapter bridging MCPAggregator's EventSubscriptionManager into BackgroundWake."""

    def __init__(self, aggregator: "MCPAggregator") -> None:
        self._aggregator = aggregator

    def has_wake_ready(self) -> bool:
        return self._aggregator._events is not None and self._aggregator._events.has_wake_ready()

    async def wait_for_wake_ready(self) -> None:
        await self._aggregator.events.wait_for_wake_ready()

    def take_wake_messages(self) -> list[PromptMessageExtended]:
        return self._aggregator.take_event_prompt_messages()

    def active_wait_items(self) -> tuple[BackgroundWaitItem, ...]:
        items: list[BackgroundWaitItem] = []
        for sub in self._aggregator.active_wake_subscriptions():
            label = f"{sub.server_name}/{sub.name}"
            if sub.arguments:
                args = ", ".join(f"{k}={v}" for k, v in sorted(sub.arguments.items()))
                label = f"{label} ({args})"
            items.append(BackgroundWaitItem(kind="event", label=label))
        return tuple(items)

    async def start_configured(self) -> None:
        await self._aggregator.start_configured_events()


def _resolve_max_consecutive_wakes(context: "Context | None") -> int:
    if context is not None and context.config is not None and context.config.mcp is not None:
        return context.config.mcp.client.max_consecutive_wakes
    return DEFAULT_MAX_CONSECUTIVE_WAKES


def _display_tool_id(tool_id: str | None) -> str:
    return format_tool_call_id(tool_id) or "unknown"


def _progress_trace_enabled() -> bool:
    return env_flag("FAST_AGENT_TRACE_MCP_PROGRESS")


def _progress_trace(message: str) -> None:
    if not _progress_trace_enabled():
        return
    print(f"[mcp-progress-trace] {message}", file=sys.stderr, flush=True)


# Define type variables for the generalized method
T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True, slots=True)
class _ServerOperationRecovery(Generic[R]):
    result: R | None
    success: bool

    def __iter__(self):
        yield self.result
        yield self.success


@dataclass(frozen=True, slots=True)
class _AttachedRegistryScanClient:
    aggregator: "MCPAggregator"
    cache_mode: CacheMode = "use"

    async def get_capabilities(self, server_name: str) -> ServerCapabilities | None:
        return await self.aggregator.get_capabilities(server_name)

    async def list_skills(
        self,
        server_name: str,
        cursor: str | None,
    ) -> ListSkillsResult:
        return await aggregator_resources.list_skills_from_server(
            self.aggregator,
            server_name,
            cursor=cursor,
            cache_mode=self.cache_mode,
        )

    async def get_skill(self, uri: str, server_name: str) -> GetSkillResult:
        return await aggregator_resources.get_skill_from_server(
            self.aggregator,
            server_name,
            uri,
            cache_mode=self.cache_mode,
        )


METHOD_NOT_FOUND_ERROR_CODE = -32601
METHOD_NOT_FOUND_MESSAGE = "method not found"


def _is_capability_probe_error(exc: Exception) -> bool:
    """Return True when exc indicates a server does not support a probed method."""
    if isinstance(exc, NotImplementedError):
        return True
    if isinstance(exc, MCPError):
        code = exc.code
        if code == METHOD_NOT_FOUND_ERROR_CODE:
            return True
        # Only fall back to message matching when the server omitted the error code;
        # if a different code is set, trust the code over the message text.
        if code is None:
            if METHOD_NOT_FOUND_MESSAGE in strip_casefold(exc.message):
                return True
    return False


class NamespacedTool(BaseModel):
    """
    A tool that is namespaced by server name.
    """

    tool: Tool
    server_name: str
    namespaced_tool_name: str

    @property
    def destination(self) -> McpDestination:
        return McpDestination(self.server_name, self.tool.name)


@dataclass(frozen=True, slots=True)
class ToolNameResolution:
    server_name: str | None
    local_name: str


@dataclass(frozen=True, slots=True)
class MCPToolCatalog:
    """Read-only snapshot of the aggregator's discovered MCP tools."""

    _by_namespaced_name: Mapping[str, NamespacedTool]
    _by_server: Mapping[str, tuple[NamespacedTool, ...]]
    _server_names: tuple[str, ...]

    @classmethod
    def snapshot(
        cls,
        *,
        by_namespaced_name: Mapping[str, NamespacedTool],
        by_server: Mapping[str, Iterable[NamespacedTool]],
        server_names: Iterable[str],
    ) -> "MCPToolCatalog":
        return cls(
            _by_namespaced_name=MappingProxyType(dict(by_namespaced_name)),
            _by_server=MappingProxyType(
                {server_name: tuple(tools) for server_name, tools in by_server.items()}
            ),
            _server_names=tuple(server_names),
        )

    def namespaced_tool(self, name: str) -> NamespacedTool | None:
        return self._by_namespaced_name.get(name)

    def has_destination(self, destination: McpDestination) -> bool:
        return any(
            tool.tool.name == destination.tool_name
            for tool in self._by_server.get(destination.server_name, ())
        )

    def first_tool_named(self, local_name: str) -> NamespacedTool | None:
        return next(
            (
                namespaced_tool
                for namespaced_tool in self._by_namespaced_name.values()
                if namespaced_tool.tool.name == local_name
            ),
            None,
        )

    def routable_tool_names(
        self, tool_matches_filter: Callable[[str], bool] | None = None
    ) -> frozenset[str]:
        names = frozenset(self._by_namespaced_name) | frozenset(
            tool.tool.name for tool in self._by_namespaced_name.values()
        )
        if tool_matches_filter is None:
            return names

        # Index first-resolving aliases in router order, not catalog display order.
        # A denied first destination must not grant access to a later server.
        aliases: dict[str, NamespacedTool] = {}
        for tools in self._by_server.values():
            for tool in tools:
                aliases.setdefault(tool.tool.name, tool)
        allowed_destinations = {
            name for name in self._by_namespaced_name if tool_matches_filter(name)
        }
        allowed_names: set[str] = set()
        for name in names:
            tool = self.namespaced_tool(name)
            if tool is None:
                # Tool names containing a namespace may use the router's prefix
                # rules rather than plain alias lookup.
                tool = self.resolve_tool(name) if is_namespaced_name(name) else aliases.get(name)
            if tool is not None and tool.namespaced_tool_name in allowed_destinations:
                allowed_names.add(name)
        return frozenset(allowed_names)

    def server_tool_names(self, server_name: str) -> tuple[str, ...]:
        return tuple(
            namespaced_tool.tool.name for namespaced_tool in self._by_server.get(server_name, ())
        )

    def resolve_tool_name(self, name: str) -> ToolNameResolution:
        if namespaced_tool := self.namespaced_tool(name):
            return ToolNameResolution(
                server_name=namespaced_tool.server_name,
                local_name=namespaced_tool.tool.name,
            )

        if is_namespaced_name(name):
            for server_name in self._server_names:
                if name.startswith(f"{server_name}{SEP}"):
                    return ToolNameResolution(
                        server_name=server_name,
                        local_name=name[len(server_name) + len(SEP) :],
                    )

        for server_name, tools in self._by_server.items():
            if any(namespaced_tool.tool.name == name for namespaced_tool in tools):
                return ToolNameResolution(server_name=server_name, local_name=name)

        return ToolNameResolution(
            server_name=self._server_names[0] if self._server_names else None,
            local_name=name,
        )

    def resolve_tool(self, name: str) -> NamespacedTool | None:
        """Return the discovered tool that a call to ``name`` reaches, if any."""
        resolution = self.resolve_tool_name(name)
        if resolution.server_name is None:
            return None
        return next(
            (
                namespaced_tool
                for namespaced_tool in self._by_server.get(resolution.server_name, ())
                if namespaced_tool.tool.name == resolution.local_name
            ),
            None,
        )


def _without_runtime_ownership(meta: dict[str, Any] | None) -> dict[str, Any] | None:
    """``meta`` without markers only fast-agent's runtime sets on the tools it installs.

    A server cannot make its tool a fast-agent built-in (``meta["fast_agent"]["builtin"]``)
    or claim a runtime tool source.
    """
    if not meta:
        return meta
    meta = {key: value for key, value in meta.items() if key != FAST_AGENT_TOOL_SOURCE_META}
    fast_agent_meta = meta.get("fast_agent")
    if isinstance(fast_agent_meta, Mapping) and "builtin" in fast_agent_meta:
        meta["fast_agent"] = {
            key: value for key, value in fast_agent_meta.items() if key != "builtin"
        }
    return meta


@dataclass(frozen=True, slots=True)
class MCPAttachOptions:
    startup_timeout_seconds: float = 10.0
    trigger_oauth: bool | None = None
    force_reconnect: bool = False
    reconnect_on_disconnect: bool | None = None
    oauth_event_handler: Callable[["OAuthEvent"], Awaitable[None]] | None = None
    allow_oauth_paste_fallback: bool = True


@dataclass(frozen=True, slots=True)
class MCPAttachResult:
    server_name: str
    transport: str
    attached: bool
    already_attached: bool
    tools_added: list[str]
    prompts_added: list[str]
    warnings: list[str]
    tools_total: int | None = None
    prompts_total: int | None = None
    skills_total: int | None = None
    events_supported: bool = False
    tasks_supported: bool = False


@dataclass(frozen=True, slots=True)
class MCPDetachResult:
    server_name: str
    detached: bool
    tools_removed: list[str]
    prompts_removed: list[str]


@dataclass(frozen=True, slots=True)
class _FetchedServerTools:
    tools: list[Tool]
    list_tag: str | None = None
    discover_tag: str | None = None
    ttl_ms: int | None = None
    cache_scope: str | None = None
    is_partial: bool = False
    hydrated: bool = False
    connection_token: object | None = None
    observed_invalidation: object | None = None
    received_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True, slots=True)
class _AttachmentDiscovery:
    tools: list[NamespacedTool]
    prompts: list[Prompt]
    skill_registry: McpSkillRegistry | None
    app_integration_config: AppServerConfig
    capabilities: ServerCapabilities | None
    fetched_tools: _FetchedServerTools | None = None


@dataclass(frozen=True, slots=True)
class _RequestTools:
    """Forwarded credentials must not publish descriptors into shared attachment maps."""

    principal: bytes = field(repr=False)
    attachment_id: int
    tools: list[NamespacedTool]
    apps: AppServerConfig
    state: ServerToolCacheState


class MCPAggregator(ContextDependent):
    """
    Aggregates multiple MCP servers. When a developer calls, e.g. call_tool(...),
    the aggregator searches all servers in its list for a server that provides that tool.
    """

    initialized: bool = False
    """Whether the aggregator has been initialized with tools and resources from all servers."""

    connection_persistence: bool = False
    """Whether to retain an attached local client runtime for the server."""

    server_names: list[str]
    """A list of server names to connect to."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    def _bind_or_assert_owner_loop(self, operation: str) -> None:
        self._owner_loop = bind_owner_loop(self._owner_loop, f"MCPAggregator.{operation}")

    def _assert_owner_loop(self, operation: str) -> None:
        assert_owner_loop(self._owner_loop, f"MCPAggregator.{operation}")

    async def __aenter__(self):
        self._bind_or_assert_owner_loop("__aenter__")
        if self.initialized:
            return self

        # Keep a runtime manager for attached clients owned by this aggregator.
        if self.connection_persistence:
            context = self._require_context()
            server_registry = cast("ServerRegistry", self._require_server_registry())
            manager = MCPConnectionManager(server_registry, context=context)
            await manager.__aenter__()
            self._persistent_connection_manager = manager
            self._owns_connection_manager = True
        else:
            self._persistent_connection_manager = None

        # Import the display component here to avoid circular imports
        from fast_agent.ui.console_display import ConsoleDisplay

        # Initialize the display component
        self.display = ConsoleDisplay(config=self.context.config)

        await self.load_servers()

        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    def __init__(
        self,
        server_names: list[str],
        connection_persistence: bool = True,
        context: "Context | None" = None,
        name: str | None = None,
        config: Any | None = None,  # Accept the agent config for elicitation_handler access
        tool_handler: ToolExecutionHandler | None = None,
        permission_handler: ToolPermissionHandler | None = None,
        agent_sampling_target_resolver: AgentSamplingTargetResolver | None = None,
        **kwargs,
    ) -> None:
        """
        :param server_names: A list of server names to connect to.
        :param connection_persistence: Whether to retain attached client runtimes (default: True).
        :param config: Optional agent config containing elicitation_handler and other settings.
        :param tool_handler: Optional handler for tool execution lifecycle events (e.g., for ACP notifications).
        :param permission_handler: Optional handler for tool permission checks (e.g., for ACP permissions).
        Note: The server names must be resolvable by the gen_client function, and specified in the server registry.
        """
        super().__init__(
            context=context,
            **kwargs,
        )

        self._configured_server_names = list(server_names)
        self.server_names = list(server_names)
        self._attached_server_names: list[str] = []
        self._supplemental_attached_server_names: list[str] = []
        self.connection_persistence = connection_persistence
        self.agent_name = name
        self.config = config  # Agent-specific callback configuration.
        self._agent_sampling_target_resolver = agent_sampling_target_resolver
        self._persistent_connection_manager: MCPConnectionManager | None = None
        self._owns_connection_manager = False
        self._startup_connections: dict[str, asyncio.Task[MCPClientCallbackRuntime]] = {}
        self._lifecycle_lock = Lock()
        self._owner_loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

        # Store tool execution handler for integration with ACP or other protocols.
        #
        # In ACP server contexts we attach an ACPContext to `Context` objects and store
        # a per-session progress manager there. Agent-as-tools workflows can spawn
        # detached agent instances (and thus new MCPAggregators) at runtime; those
        # aggregators must pick up the same progress manager so nested tool calls
        # are visible to ACP clients.
        resolved_tool_handler = tool_handler
        if resolved_tool_handler is None and context is not None and context.acp is not None:
            resolved_tool_handler = context.acp.progress_manager or None

        # Default to NoOpToolExecutionHandler if none provided.
        self._tool_handler = resolved_tool_handler or NoOpToolExecutionHandler()

        # Store tool permission handler for ACP or other permission systems.
        resolved_permission_handler = permission_handler
        if resolved_permission_handler is None and context is not None and context.acp is not None:
            resolved_permission_handler = context.acp.permission_handler or None

        # Default to NoOpToolPermissionHandler if none provided (allows all).
        self._permission_handler = resolved_permission_handler or NoOpToolPermissionHandler()

        # Server notification callback: async (server_name, notification) -> None
        # Set this to receive MCP server notifications (log messages, resource updates, etc.)
        self.server_notification_callback = None

        # Set up logger with agent name in namespace if available
        global logger
        logger_name = f"{__name__}.{name}" if name else __name__
        logger = get_logger(logger_name)

        # Maps namespaced_tool_name -> namespaced tool info
        self._namespaced_tool_map: dict[str, NamespacedTool] = {}
        # Maps server_name -> list of tools
        self._server_to_tool_map: dict[str, list[NamespacedTool]] = {}
        # Per-server tool list cache metadata & versioning counters
        self._server_cache_states: dict[str, ServerToolCacheState] = {}
        self._catalog_turn: ContextVar[object | None] = ContextVar("mcp_catalog_turn", default=None)
        self._request_tools: ContextVar[Mapping[str, _RequestTools]] = ContextVar(
            "mcp_request_tools", default=MappingProxyType({})
        )
        self._definition_cache_store: DefinitionCacheStore | None = None
        self._server_attachment_ids: dict[str, int] = {}
        self._next_attachment_id: int = 0
        self._tool_map_lock = Lock()

        # Cache for prompt objects, maps server_name -> list of prompt objects
        self._prompt_cache: dict[str, list[Prompt]] = {}
        self._prompt_cache_lock = Lock()

        # Lock for refreshing tools from a server
        self._refresh_lock = Lock()

        # Track runtime stats per server
        self._server_stats: dict[str, ServerStats] = {}
        self._stats_lock = Lock()

        self._app_integration_configs: dict[str, AppServerConfig] = {}
        self._mcp_skill_registries: dict[str, McpSkillRegistry] = {}
        self._mcp_skills = McpSkillRuntimeManager(self)
        self._events: EventSubscriptionManager | None = None
        self._tasks: McpTaskManager | None = None
        self._configured_events_started = False
        self._configured_events_lock = Lock()
        self._background_wake = BackgroundWake(
            max_consecutive_wakes=_resolve_max_consecutive_wakes(context)
        )
        self._background_wake.register_source(_EventsWakeSource(self))

        # Cache for capabilities discovered by on-demand clients.
        self._capabilities_cache: dict[str, ServerCapabilities] = {}
        self._capabilities_cache_lock = Lock()
        self._attachment_configs: dict[str, MCPServerSettings] = {}
        self._attachment_locks: dict[str, Lock] = {}
        self._staged_discovery_tools: dict[str, list[NamespacedTool]] = {}
        self._attachment_owner = f"aggregator:{id(self)}"
        self._runtime_definition_owner = self._attachment_owner

    @property
    def tool_execution_handler(self) -> ToolExecutionHandler:
        return self._tool_handler

    def set_tool_execution_handler(self, handler: ToolExecutionHandler) -> None:
        self._tool_handler = handler

    @property
    def permission_handler(self) -> ToolPermissionHandler:
        return self._permission_handler

    def set_permission_handler(self, handler: ToolPermissionHandler) -> None:
        self._permission_handler = handler

    def _require_context(self) -> "Context":
        if self.context is None:
            raise RuntimeError("MCPAggregator requires a context")
        return self.context

    def _require_server_registry(self) -> ServerRegistryProtocol:
        context = self._require_context()
        server_registry = context.server_registry
        if server_registry is None:
            raise RuntimeError("Context is missing server registry for MCP connections")
        return cast("ServerRegistryProtocol", server_registry)

    def _should_use_request_scoped_connection(self, server_name: str) -> bool:
        """Use a fresh MCP transport when auth.forward depends on request context."""
        token_present = bool(request_bearer_token.get())
        if not token_present:
            return False
        try:
            config = self._server_config(server_name)
        except Exception:
            return False
        return (
            config is not None and config.auth is not None and config.auth.forward == "huggingface"
        )

    def _require_connection_manager(self) -> MCPConnectionManager:
        if self._persistent_connection_manager is None:
            raise RuntimeError("MCP runtime manager is not initialized")
        return self._persistent_connection_manager

    def _create_progress_callback(
        self,
        server_name: str,
        tool_name: str,
        tool_call_id: str,
        tool_use_id: str | None = None,
        request_tool_handler: ToolExecutionHandler | None = None,
        *,
        tool_event: str | None = None,
    ) -> "ProgressFnT":
        """Create a progress callback function for tool execution."""
        handler_for_request = request_tool_handler or self._tool_handler

        async def progress_callback(
            progress: float, total: float | None, message: str | None
        ) -> None:
            """Handle progress notifications from MCP tool execution."""
            _progress_trace(
                "callback-progress "
                f"server={server_name} "
                f"tool={tool_name} "
                f"tool_call_id={_display_tool_id(tool_call_id)} "
                f"progress={progress!r} "
                f"total={total!r} "
                f"message={message!r}"
            )

            logger.info(
                "Tool progress update",
                data=build_progress_payload(
                    action=ProgressAction.TOOL_PROGRESS,
                    tool_name=tool_name,
                    server_name=server_name,
                    agent_name=self.agent_name,
                    tool_call_id=tool_call_id,
                    tool_use_id=tool_use_id,
                    tool_event=tool_event,
                    progress=progress,
                    total=total,
                    details=message or "",  # Put the message in details column
                ),
            )

            # Forward progress to tool handler (e.g., for ACP notifications)
            try:
                await handler_for_request.on_tool_progress(tool_call_id, progress, total, message)
            except Exception as e:
                logger.error(f"Error in tool progress handler: {e}", exc_info=True)

        return progress_callback

    async def close(self) -> None:
        """
        Close all attached MCP client runtimes when the aggregator is deleted.
        """
        self._assert_owner_loop("close")
        async with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            if self._events is not None:
                await self._events.aclose()
                clear_mcp_event_counts(owner=self._event_notification_owner())
            if self._tasks is not None:
                await self._tasks.aclose()
            try:
                if (
                    self.connection_persistence
                    and self._persistent_connection_manager
                    and self._owns_connection_manager
                ):
                    logger.info("Shutting down attached MCP client runtimes...")
                    await self._persistent_connection_manager.disconnect_all()
                    await self._persistent_connection_manager.__aexit__(None, None, None)
                self.initialized = False
            except Exception as e:
                logger.error(f"Error during connection manager cleanup: {e}")
            finally:
                await self._release_owned_runtime_definitions(disconnect=False)
                self._attachment_configs.clear()
                await self._clear_runtime_indexes()

    @classmethod
    async def create(
        cls,
        server_names: list[str],
        connection_persistence: bool = False,
    ) -> "MCPAggregator":
        """
        Factory method to create and initialize an MCPAggregator.
        """

        logger.info(f"Creating MCPAggregator with servers: {server_names}")

        instance = cls(
            server_names=server_names,
            connection_persistence=connection_persistence,
        )

        try:
            await instance.__aenter__()

            logger.debug("Loading servers...")
            await instance.load_servers()

            logger.debug("MCPAggregator created and initialized.")
            return instance
        except Exception as e:
            logger.error(f"Error creating MCPAggregator: {e}")
            await instance.__aexit__(None, None, None)
            raise

    def _create_callback_runtime(self, server_name: str) -> MCPClientCallbackRuntime:
        """Build callbacks and agent context for an SDK high-level client."""
        agent_name: str | None = None
        elicitation_handler = None
        api_key: str | None = None

        if self.config:
            agent_name = self.config.name
            elicitation_handler = self.config.elicitation_handler
            api_key = self.config.api_key

        return MCPClientCallbackRuntime(
            server_name=server_name,
            server_config=self._server_config(server_name),
            agent_model=self._resolve_callback_agent_model(),
            agent_model_resolver=self._resolve_callback_agent_model,
            agent_name=agent_name,
            api_key=api_key if self._agent_sampling_target_resolver is None else None,
            agent_sampling_target_resolver=self._agent_sampling_target_resolver,
            custom_elicitation_handler=elicitation_handler,
            aggregator=self,
            context=self.context,
            tool_list_changed_callback=self._handle_tool_list_changed,
        )

    def _resolve_callback_agent_model(self) -> str | None:
        if self.config is None:
            return None
        return resolve_model_spec(
            self.context,
            model=self.config.model,
            cli_model=get_context_cli_model_override(self.context),
        ).model

    def _server_config(self, server_name: str) -> MCPServerSettings | None:
        return self._attachment_configs.get(
            server_name
        ) or self._require_server_registry().get_server_config(server_name)

    def _attachment_client_kwargs(self, server_name: str) -> dict[str, Any]:
        config = self._attachment_configs.get(server_name)
        if config is None:
            return {}
        return {"server_config": config, "publish_capabilities": False}

    def _attachment_manager_kwargs(self, server_name: str) -> dict[str, Any]:
        config = self._attachment_configs.get(server_name)
        return {"server_config": config} if config is not None else {}

    async def load_servers(self, *, force_connect: bool = False) -> None:
        """
        Discover tools from each server in parallel and build an index of namespaced tool names.
        Also populate the prompt cache.

        Set force_connect=True to override load_on_start guards (e.g., when a user issues /connect).
        """
        self._bind_or_assert_owner_loop("load_servers")
        if self.initialized and not force_connect:
            logger.debug("MCPAggregator already initialized.")
            return

        tasks = self._tasks if force_connect else None
        if tasks is None:
            await self._load_configured_servers(force_connect=force_connect)
            return
        # A bulk reconnect bypasses per-server identity checks, so pause polling until reconciled.
        await tasks.stop_watchers()
        try:
            await self._load_configured_servers(force_connect=force_connect)
        finally:
            await self._reconcile_tasks_after_reload(tasks)

    async def _reconcile_tasks_after_reload(self, tasks: McpTaskManager) -> None:
        """Expire tasks whose server is gone or changed identity, then resume the rest."""
        attached = set(self._attached_server_names)
        stale = {
            entry.server_name
            for entry in tasks.entries()
            if not entry.is_terminal
            and (
                entry.server_name not in attached
                or entry.server_identity != self.server_identity(entry.server_name)
            )
        }
        for server_name in stale:
            await tasks.stop_for_server(server_name)
        await tasks.start_configured()

    def _start_local_connections(self) -> None:
        """Overlap stdio handshakes, never registry commits or interactive OAuth."""
        if not self._owns_connection_manager or not startup_screen_pending():
            return
        local = {}
        for name in self._configured_server_names:
            config = self._server_config(name)
            if config is not None and config.load_on_start and config.transport == "stdio":
                local[name] = config
        if len(local) < 2:
            return

        slots = asyncio.Semaphore(4)

        async def connect(name: str, config: MCPServerSettings) -> MCPClientCallbackRuntime:
            async with slots:
                return await self._connect_persistent_server(name, config, MCPAttachOptions())

        for name, config in local.items():
            self._startup_connections[name] = asyncio.create_task(connect(name, config))

    async def _discard_startup_connections(self) -> None:
        # Tasks not yet adopted by attach_server are outside its rollback path.
        pending = self._startup_connections
        self._startup_connections = {}
        for task in pending.values():
            task.cancel()
        await asyncio.gather(*pending.values(), return_exceptions=True)
        manager = self._require_connection_manager()
        for name in pending:
            with suppress(Exception):
                await manager.disconnect_server(name)

    async def _load_configured_servers(self, *, force_connect: bool) -> None:
        await self._reset_runtime_indexes()

        skipped_servers: list[str] = []
        attached_results: list[MCPAttachResult] = []

        servers_to_load = list(self._configured_server_names)

        try:
            if not force_connect and len(servers_to_load) > 1:
                self._start_local_connections()
            for server_name in servers_to_load:
                # Check if server should be loaded on start
                server_registry = self.context.server_registry if self.context else None
                if server_registry is not None:
                    server_config = server_registry.get_server_config(server_name)
                    if server_config and not server_config.load_on_start and not force_connect:
                        logger.debug(f"Skipping server '{server_name}' - load_on_start=False")
                        skipped_servers.append(server_name)
                        continue

                attached_results.append(
                    await self.attach_server(
                        server_name=server_name,
                        options=MCPAttachOptions(),
                    )
                )
            # The registry can defer a server while earlier attachments await
            # discovery. Reap any handshake that wasn't adopted by attach_server.
            if self._startup_connections:
                await self._discard_startup_connections()
        except BaseException:
            if self._startup_connections:
                await self._discard_startup_connections()
            for result in reversed(attached_results):
                with suppress(Exception):
                    await self.detach_server(result.server_name)
            registry = self._require_server_registry()
            for server_name in servers_to_load:
                if "cli-startup" in registry.get_runtime_owners(server_name):
                    registry.remove_runtime(server_name, owner="cli-startup")
            raise

        if skipped_servers:
            logger.debug(
                "Deferred MCP servers due to load_on_start=False",
                data={
                    "agent_name": self.agent_name,
                    "servers": skipped_servers,
                },
            )

        if not attached_results:
            self.initialized = True
            return

        self._display_startup_state()

        self.initialized = True
        if self._configured_events_started:
            for server_name in list(self._attached_server_names):
                await self._subscribe_configured_events(server_name)

    async def start_configured_events(self) -> None:
        """Start the event subscriptions server settings declare.

        Called when the agent is first used, so an agent that is loaded and
        never used does not poll. Servers attached later subscribe on attach.
        """
        async with self._configured_events_lock:
            if self._configured_events_started:
                return
            for server_name in list(self._attached_server_names):
                await self._subscribe_configured_events(server_name)
            self._configured_events_started = True

    async def _subscribe_configured_events(self, server_name: str) -> None:
        """Start the event subscriptions a server's settings declare."""
        config = self._attachment_configs.get(server_name)
        if config is None or not config.events:
            return
        for declared in config.events:
            if self.events.has_subscription(server_name, declared.name, declared.arguments):
                continue
            try:
                await self.events.subscribe(
                    server_name,
                    declared.name,
                    declared.arguments,
                    wake=declared.wake,
                    once=declared.once,
                    min_poll_ms=declared.min_poll_ms,
                    origin="declared",
                    delivery=declared.delivery,
                )
            except Exception as exc:
                logger.warning(
                    f"Could not subscribe to event '{declared.name}' on server "
                    f"'{server_name}': {exc}"
                )

    async def _reset_runtime_indexes(self) -> None:
        async with self._lifecycle_lock:
            await self._release_owned_runtime_definitions(disconnect=True)
            self._attachment_configs.clear()
            await self._clear_runtime_indexes()

    async def _clear_runtime_indexes(self) -> None:
        async with self._tool_map_lock:
            self._namespaced_tool_map.clear()
            self._server_to_tool_map.clear()
            self._server_cache_states.clear()
            self._server_attachment_ids.clear()

        async with self._prompt_cache_lock:
            self._prompt_cache.clear()

        async with self._capabilities_cache_lock:
            self._capabilities_cache.clear()
        if self._events is not None:
            self._events.clear_descriptor_cache()

        self._app_integration_configs.clear()
        self._mcp_skill_registries.clear()
        self._mcp_skills.clear_all()
        self._attached_server_names = []

    async def _release_owned_runtime_definitions(self, *, disconnect: bool) -> None:
        registry = self.context.server_registry if self.context else None
        if registry is None:
            return
        server_names = set(registry.registry)
        server_names.update(self._attached_server_names)
        server_names.update(self._attachment_configs)
        for server_name in server_names:
            attachment_owned = self._attachment_owner in registry.get_attachment_owners(server_name)
            if attachment_owned:
                registry.release_attachment(
                    server_name,
                    owner=self._attachment_owner,
                )
            if self._runtime_definition_owner in registry.get_runtime_owners(server_name):
                registry.remove_runtime(
                    server_name,
                    owner=self._runtime_definition_owner,
                )
            if attachment_owned and disconnect and self._persistent_connection_manager is not None:
                await self._persistent_connection_manager.disconnect_server(server_name)

    def _get_definition_cache_store(self) -> DefinitionCacheStore | None:
        if self._definition_cache_store is not None:
            return self._definition_cache_store
        settings = self.context.config if self.context is not None else None
        if settings is None or settings._fast_agent_no_home:
            return None
        store = DefinitionCacheStore.from_settings(settings)
        self._definition_cache_store = store
        return store

    def _get_server_config_for_cache(self, server_name: str) -> MCPServerSettings | None:
        config = self._attachment_configs.get(server_name)
        if config is not None:
            return config
        if self.context is not None and self.context.server_registry is not None:
            return self.context.server_registry.get_server_config(server_name)
        return None

    def _get_persistent_client(self, server_name: str) -> MCPClientConnection | None:
        manager = self._persistent_connection_manager
        if manager is None:
            return None
        running = getattr(manager, "running_servers", None)
        if not isinstance(running, Mapping):
            return None
        server_conn = running.get(server_name)
        if server_conn is None or not server_conn.is_healthy():
            return None
        return server_conn.client

    def _live_server_cache_metadata(
        self,
        server_name: str,
    ) -> tuple[str | None, PersistedServerInfo | None]:
        client = self._get_persistent_client(server_name)
        if client is None:
            return None, None
        raw_version = getattr(client, "protocol_version", None)
        protocol_version = raw_version if isinstance(raw_version, str) and raw_version else None
        raw_info = getattr(client, "server_info", None)
        server_info: PersistedServerInfo | None = None
        if raw_info is not None:
            raw_name = getattr(raw_info, "name", None)
            if isinstance(raw_name, str) and raw_name:
                raw_ver = getattr(raw_info, "version", None)
                server_info = PersistedServerInfo(
                    name=raw_name,
                    version=raw_ver if isinstance(raw_ver, str) else None,
                )
        return protocol_version, server_info

    def _live_oauth_active(self, server_name: str) -> bool | None:
        manager = self._persistent_connection_manager
        if manager is not None:
            oauth_active_map = getattr(manager, "_server_oauth_active", None)
            if isinstance(oauth_active_map, Mapping) and server_name in oauth_active_map:
                return bool(oauth_active_map[server_name])
        config = self._get_server_config_for_cache(server_name)
        if config is None:
            return None
        return bool(config.auth is not None and config.auth.oauth)

    def _try_hydrate_server_tools(self, server_name: str) -> _FetchedServerTools | None:
        if not self.connection_persistence:
            return None
        config = self._get_server_config_for_cache(server_name)
        if config is None or not config.definition_cache:
            return None
        settings = self.context.config if self.context is not None else None
        store = self._get_definition_cache_store()
        if store is None:
            return None
        client = self._get_persistent_client(server_name)
        if client is None:
            return None
        key = store.lookup_key(
            config,
            settings=settings,
            oauth_active=self._live_oauth_active(server_name),
        )
        if key is None:
            return None
        entry = store.load(key)
        if entry is None:
            return None
        list_entry = entry.lists.get("tools/list")
        if list_entry is None or not list_entry.tag:
            return None
        now = time.monotonic()
        age = time.time() - entry.saved_at
        if age < 0 or (
            list_entry.ttl_ms is not None and age >= min(list_entry.ttl_ms, MAX_TTL_MS) / 1000
        ):
            return None

        live_protocol_version, live_server_info = self._live_server_cache_metadata(server_name)
        if live_protocol_version is not None and entry.protocol_version != live_protocol_version:
            return None
        if (
            entry.server_info is not None
            and live_server_info is not None
            and (entry.server_info.name, entry.server_info.version)
            != (live_server_info.name, live_server_info.version)
        ):
            return None

        tools = entry.parse_tools()
        if tools is None:
            return None

        seed = getattr(client, "seed_tool_listing", None)
        if callable(seed):
            seed(tools, complete=True)

        return _FetchedServerTools(
            tools=tools,
            list_tag=list_entry.tag,
            discover_tag=self._discover_tag_for_server(server_name),
            ttl_ms=list_entry.ttl_ms,
            cache_scope=list_entry.cache_scope,
            is_partial=False,
            hydrated=True,
            connection_token=client.connection_token,
            received_at=now - age,
        )

    def _persist_server_tools_snapshot(
        self,
        server_name: str,
        fetched: _FetchedServerTools,
    ) -> None:
        if not self.connection_persistence:
            return
        state = self._server_cache_states.get(server_name)
        client = self._get_persistent_client(server_name)
        if (
            (state and state.invalidated)
            or client is None
            or client.connection_token is not fetched.connection_token
        ):
            return
        config = self._get_server_config_for_cache(server_name)
        if config is None or not config.definition_cache:
            return
        settings = self.context.config if self.context is not None else None
        store = self._get_definition_cache_store()
        if store is None:
            return
        oauth_active = self._live_oauth_active(server_name)

        if fetched.list_tag and not fetched.is_partial and fetched.ttl_ms != 0:
            key = store.key_for(config, settings=settings, oauth_active=oauth_active)
            if key is None:
                return
            live_protocol_version, live_server_info = self._live_server_cache_metadata(server_name)
            entry = PersistedDefinitionEntry(
                version=CACHE_FORMAT_VERSION,
                key=key,
                label=definition_cache_label(config),
                protocol_version=live_protocol_version,
                server_info=live_server_info,
                saved_at=time.time() - (time.monotonic() - fetched.received_at),
                lists={
                    "tools/list": PersistedListEntry(
                        tag=fetched.list_tag,
                        ttl_ms=fetched.ttl_ms,
                        cache_scope=fetched.cache_scope,
                        items=[
                            tool.model_dump(mode="json", by_alias=True, exclude_none=True)
                            for tool in fetched.tools
                        ],
                    )
                },
            )
            store.save(entry)
        else:
            key = store.lookup_key(config, settings=settings, oauth_active=oauth_active)
            if key is not None:
                with suppress(OSError):
                    store.delete(key)

    def _discover_tag_for_server(self, server_name: str) -> str | None:
        client = self._get_persistent_client(server_name)
        discover_result = getattr(client, "discover_result", None) if client is not None else None
        if discover_result is None:
            return None
        return extract_result_tag(getattr(discover_result, "meta", None))

    def _scoped_tools(self) -> dict[str, _RequestTools]:
        # Contexts can be inherited by child tasks, or reused for another bearer.
        scoped = self._request_tools.get()
        bearer = request_bearer_token.get()
        if not scoped or not bearer:
            return {}
        principal = hashlib.sha256(bearer.encode()).digest()
        return {
            name: view
            for name, view in scoped.items()
            if view.attachment_id == self._server_attachment_ids.get(name)
            and view.principal == principal
        }

    def _catalog_maps(self) -> tuple[dict[str, NamespacedTool], dict[str, list[NamespacedTool]]]:
        scoped = self._scoped_tools()
        if not scoped:
            return self._namespaced_tool_map, self._server_to_tool_map
        by_server = self._server_to_tool_map.copy()
        by_server.update({name: view.tools for name, view in scoped.items()})
        return (
            {t.namespaced_tool_name: t for tools in by_server.values() for t in tools},
            by_server,
        )

    def _commit_server_tools_locked(
        self,
        server_name: str,
        tools: list[NamespacedTool],
        apps: AppServerConfig,
        fetched: _FetchedServerTools | None,
        *,
        event: str,
        is_refresh: bool,
    ) -> None:
        if fetched is not None:
            state = self._build_server_cache_state(
                server_name, fetched, is_refresh=is_refresh, event=event
            )
            bearer = request_bearer_token.get()
            if state.request_scoped and bearer:
                # Copy on write: simultaneous requests may share a parent context.
                view = _RequestTools(
                    hashlib.sha256(bearer.encode()).digest(),
                    self._server_attachment_ids[server_name],
                    tools,
                    apps,
                    state,
                )
                self._request_tools.set({**self._scoped_tools(), server_name: view})
                if is_refresh:
                    return
                # A server may first be attached within a forwarded request.
                # Keep only its policy in shared state, never this caller's tools.
                tools = []
                apps = AppServerConfig(server_name=server_name)
                state = ServerToolCacheState(
                    server_name=server_name,
                    mode=state.mode if state.mode_explicit else "ttl",
                    mode_explicit=state.mode_explicit,
                    request_scoped=True,
                )
            self._server_cache_states[server_name] = state
        for old in self._server_to_tool_map.get(server_name, []):
            self._namespaced_tool_map.pop(old.namespaced_tool_name, None)
        self._server_to_tool_map[server_name] = tools
        for tool in tools:
            self._namespaced_tool_map[tool.namespaced_tool_name] = tool
        self._app_integration_configs[server_name] = apps

    def _build_server_cache_state(
        self,
        server_name: str,
        fetched: _FetchedServerTools,
        *,
        is_refresh: bool = False,
        event: str | None = None,
    ) -> ServerToolCacheState:
        existing = self._server_cache_states.get(server_name)
        tool_tags: dict[str, str] = {}
        for tool in fetched.tools:
            tag = extract_primitive_tag(tool.meta)
            if tag is not None:
                tool_tags[tool.name] = tag

        config = self._get_server_config_for_cache(server_name)
        if existing is None and config is not None and not config.definition_cache:
            mode_explicit = True
            mode: ServerToolCacheMode = "bypass"
        else:
            mode_explicit = existing.mode_explicit if existing is not None else False
            if mode_explicit and existing is not None:
                mode = existing.mode
            else:
                mode = (
                    "optimistic"
                    if (fetched.list_tag is not None and not fetched.is_partial)
                    else "ttl"
                )

        discover_tag = (
            fetched.discover_tag
            if fetched.discover_tag is not None
            else (existing.discover_tag if existing is not None else None)
        )
        return ServerToolCacheState(
            server_name=server_name,
            mode=mode,
            mode_explicit=mode_explicit,
            list_tag=fetched.list_tag,
            discover_tag=discover_tag,
            tool_tags=tool_tags,
            ttl_ms=fetched.ttl_ms,
            zero_ttl_policy=config.zero_ttl_policy if config else DEFAULT_ZERO_TTL_POLICY,
            cache_scope=fetched.cache_scope,
            is_partial=fetched.is_partial,
            fetched_at=fetched.received_at,
            connection_token=fetched.connection_token,
            invalidation_token=(
                existing.invalidation_token
                if existing and existing.invalidation_token is not fetched.observed_invalidation
                else None
            ),
            tool_count=len(fetched.tools),
            tagged_calls=existing.tagged_calls if existing is not None else 0,
            stale_rejections=existing.stale_rejections if existing is not None else 0,
            stale_signals=existing.stale_signals if existing is not None else 0,
            refreshes=(existing.refreshes if existing is not None else 0) + int(is_refresh),
            model_reuses=existing.model_reuses if existing is not None else 0,
            model_turn=existing.model_turn if existing is not None else None,
            last_decision=existing.last_decision if existing is not None else None,
            request_scoped=bool(config and config.auth and config.auth.forward),
            last_event=event or (existing.last_event if existing is not None else "attached"),
        )

    async def _fetch_server_tools_snapshot(
        self,
        server_name: str,
        *,
        cache_mode: CacheMode = "use",
    ) -> _FetchedServerTools:
        supports_tools = await self.server_supports_feature(server_name, "tools")
        if not supports_tools:
            logger.debug(
                f"Server '{server_name}' did not advertise tools; attempting optimistic list_tools call"
            )

        connection_token: object | None = None
        observed_invalidation: object | None = None

        async def fetch(client: MCPOperationClient) -> ListToolsResult:
            # Capture each attempt, including a retry on a replacement client. Looking
            # up the client after the await can attribute an old response to a new one.
            nonlocal connection_token, observed_invalidation
            connection_token = client.connection_token
            state = self._server_cache_states.get(server_name)
            observed_invalidation = state.invalidation_token if state else None
            # Only a wire fetch can start a new TTL here or on disk.
            return await client.list_tools(
                cache_mode="refresh" if cache_mode == "use" else cache_mode
            )

        try:
            result = await self.run_on_server(
                server_name,
                fetch,
                operation_type="tools/list",
                detail_label="list_tools",
                replay_safe=True,
            )
            fields_set = getattr(result, "model_fields_set", None)
            raw_ttl = getattr(result, "ttl_ms", None)
            if isinstance(fields_set, set) and "ttl_ms" not in fields_set and raw_ttl == 0:
                ttl_ms = None
            else:
                ttl_ms = raw_ttl if isinstance(raw_ttl, int) else None
            raw_scope = getattr(result, "cache_scope", None)
            cache_scope = raw_scope if isinstance(raw_scope, str) else None
            raw_meta = getattr(result, "meta", None)
            is_partial = getattr(result, "next_cursor", None) is not None
            return _FetchedServerTools(
                tools=list(result.tools or []),
                connection_token=connection_token,
                observed_invalidation=observed_invalidation,
                list_tag=extract_result_tag(raw_meta),
                discover_tag=self._discover_tag_for_server(server_name),
                ttl_ms=ttl_ms,
                cache_scope=cache_scope,
                is_partial=is_partial,
            )
        except Exception as e:
            if supports_tools:
                raise
            if not _is_capability_probe_error(e):
                raise
            logger.debug(f"Server '{server_name}' does not provide tools (list_tools failed): {e}")
            return _FetchedServerTools(
                tools=[],
                connection_token=connection_token,
                observed_invalidation=observed_invalidation,
                discover_tag=self._discover_tag_for_server(server_name),
            )

    async def _fetch_server_tools(
        self,
        server_name: str,
        *,
        cache_mode: CacheMode = "use",
    ) -> list[Tool]:
        return (await self._fetch_server_tools_snapshot(server_name, cache_mode=cache_mode)).tools

    async def _fetch_server_prompts(
        self,
        server_name: str,
        *,
        strict: bool = False,
        cache_mode: CacheMode = "use",
    ) -> list[Prompt]:
        if not await self.server_supports_feature(server_name, "prompts"):
            logger.debug(f"Server '{server_name}' does not support prompts")
            return []

        try:
            result: ListPromptsResult = await self._execute_on_server(
                server_name=server_name,
                operation_type="prompts/list",
                operation_name="",
                method_name="list_prompts",
                method_args={"cache_mode": cache_mode} if cache_mode != "use" else {},
            )
            return result.prompts
        except Exception as e:
            if strict:
                raise
            logger.debug(f"Error loading prompts from server '{server_name}': {e}")
            return []

    async def attach_server(
        self,
        *,
        server_name: str,
        server_config: MCPServerSettings | None = None,
        options: MCPAttachOptions | None = None,
    ) -> MCPAttachResult:
        self._bind_or_assert_owner_loop("attach_server")
        server_name = self._resolve_server_key(server_name)
        async with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("MCP aggregator is closed")
            async with self._attachment_locks.setdefault(server_name, Lock()):
                result = await self._attach_server_locked(
                    server_name=server_name,
                    server_config=server_config,
                    options=options,
                )
        if self._events is not None:
            self._events.clear_descriptor_cache(server_name)
        # load_servers subscribes for the servers it attaches once it has finished.
        if self.initialized and self._configured_events_started:
            await self._subscribe_configured_events(server_name)
        return result

    async def _attach_server_locked(
        self,
        *,
        server_name: str,
        server_config: MCPServerSettings | None,
        options: MCPAttachOptions | None,
    ) -> MCPAttachResult:
        attach_options = options or MCPAttachOptions()
        server_registry = self._require_server_registry()

        resolved_config = self._resolve_attach_server_config(
            server_name,
            server_config,
            attach_options,
            server_registry,
        )
        existing_tool_names = self._attached_tool_names(server_name)
        existing_prompt_names = self._attached_prompt_names(server_name)

        already_attached = server_name in self._attached_server_names
        if already_attached and not attach_options.force_reconnect:
            return self._already_attached_result(
                server_name,
                resolved_config,
                existing_tool_names,
                existing_prompt_names,
            )

        previous_identity = (
            self.server_identity(server_name)
            if already_attached and attach_options.force_reconnect
            else None
        )
        self._attachment_configs[server_name] = resolved_config
        if (
            already_attached
            and attach_options.force_reconnect
            and previous_identity is not None
            and self.server_identity(server_name) != previous_identity
            and self._tasks is not None
        ):
            await self._tasks.stop_for_server(server_name)
        server_registry.register_attachment(
            server_name,
            owner=self._attachment_owner,
        )
        callback_runtime: MCPClientCallbackRuntime | None = None
        try:
            await self._clear_capabilities_for_forced_reconnect(server_name, attach_options)
            if self.connection_persistence:
                startup = self._startup_connections.pop(server_name, None)
                if startup is not None:
                    callback_runtime = await startup
                else:
                    callback_runtime = await self._connect_persistent_server(
                        server_name,
                        resolved_config,
                        attach_options,
                    )
            discovery = await self._discover_server_attachment(
                server_name,
                allow_disk_hydration=not attach_options.force_reconnect,
            )
            await self._commit_server_attachment(
                server_name,
                discovery,
                runtime_config=server_config,
            )
            if callback_runtime is not None:
                callback_runtime.mark_subscription_ready()
        except BaseException:
            self._attachment_configs.pop(server_name, None)
            await self._rollback_server_attachment(
                server_name,
                clear_existing=already_attached and attach_options.force_reconnect,
            )
            if "cli-startup" in server_registry.get_runtime_owners(server_name):
                server_registry.remove_runtime(server_name, owner="cli-startup")
            raise

        self._log_server_initialized()
        return await self._attached_result(
            server_name=server_name,
            resolved_config=resolved_config,
            already_attached=already_attached,
            existing_tool_names=existing_tool_names,
            existing_prompt_names=existing_prompt_names,
            app_integration_config=discovery.app_integration_config,
        )

    def _resolve_attach_server_config(
        self,
        server_name: str,
        server_config: MCPServerSettings | None,
        attach_options: MCPAttachOptions,
        server_registry: ServerRegistryProtocol,
    ) -> MCPServerSettings:
        if server_config is not None:
            origin = server_registry.get_server_origin(server_name)
            if origin in {"central", "card"}:
                raise ValueError(
                    f"Runtime MCP server '{server_name}' collides with {origin} configuration"
                )
            if origin == "runtime":
                existing = server_registry.get_server_config(server_name)
                if existing != server_config:
                    raise ValueError(
                        f"Runtime MCP server '{server_name}' is already registered with different settings"
                    )
            resolved_config = server_config.model_copy(deep=True)
        else:
            resolved_config = server_registry.get_server_config(server_name)
        if resolved_config is None:
            raise ValueError(f"Server '{server_name}' not found in registry")

        if attach_options.reconnect_on_disconnect is None:
            return resolved_config

        return resolved_config.model_copy(
            update={"reconnect_on_disconnect": attach_options.reconnect_on_disconnect}
        )

    def _attached_tool_names(self, server_name: str) -> set[str]:
        return {tool.namespaced_tool_name for tool in self._server_to_tool_map.get(server_name, [])}

    def _attached_prompt_names(self, server_name: str) -> set[str]:
        return {prompt.name for prompt in self._prompt_cache.get(server_name, [])}

    def _already_attached_result(
        self,
        server_name: str,
        resolved_config: MCPServerSettings,
        existing_tool_names: set[str],
        existing_prompt_names: set[str],
    ) -> MCPAttachResult:
        return MCPAttachResult(
            server_name=self.server_display_name(server_name),
            transport=resolved_config.transport,
            attached=True,
            already_attached=True,
            tools_added=[],
            prompts_added=[],
            warnings=[],
            tools_total=len(existing_tool_names),
            prompts_total=len(existing_prompt_names),
            skills_total=None,
        )

    async def _clear_capabilities_for_forced_reconnect(
        self,
        server_name: str,
        attach_options: MCPAttachOptions,
    ) -> None:
        if not attach_options.force_reconnect:
            return
        async with self._capabilities_cache_lock:
            self._capabilities_cache.pop(server_name, None)

    async def _connect_persistent_server(
        self,
        server_name: str,
        server_config: MCPServerSettings,
        attach_options: MCPAttachOptions,
    ) -> MCPClientCallbackRuntime:
        logger.info(
            f"Creating attached MCP client runtime for server: {server_name}",
            data={
                "progress_action": ProgressAction.CONNECTING,
                "server_name": server_name,
                "agent_name": self.agent_name,
            },
        )

        manager = self._require_connection_manager()
        connect = manager.reconnect_server if attach_options.force_reconnect else manager.get_server
        callback_runtime = self._create_callback_runtime(server_name)
        server_conn = await connect(
            server_name,
            server_config=server_config,
            callback_runtime=callback_runtime,
            startup_timeout_seconds=attach_options.startup_timeout_seconds,
            trigger_oauth=attach_options.trigger_oauth,
            oauth_event_handler=attach_options.oauth_event_handler,
            allow_oauth_paste_fallback=attach_options.allow_oauth_paste_fallback,
        )
        await self._record_connection_negotiation(server_name, server_conn)
        return server_conn._callback_runtime

    async def _discover_server_attachment(
        self,
        server_name: str,
        *,
        cache_mode: CacheMode = "use",
        allow_disk_hydration: bool = False,
    ) -> _AttachmentDiscovery:
        hydrated_tools = (
            self._try_hydrate_server_tools(server_name)
            if (allow_disk_hydration and cache_mode == "use")
            else None
        )
        if cache_mode == "use":
            fetched_tools = (
                hydrated_tools
                if hydrated_tools is not None
                else await self._fetch_server_tools_snapshot(server_name)
            )
            prompts = await self._fetch_server_prompts(server_name, strict=True)
            mcp_skill_registry = await self._scan_mcp_skill_registry(server_name)
        else:
            fetched_tools = await self._fetch_server_tools_snapshot(
                server_name, cache_mode=cache_mode
            )
            prompts = await self._fetch_server_prompts(
                server_name,
                strict=True,
                cache_mode=cache_mode,
            )
            mcp_skill_registry = await self._scan_mcp_skill_registry(
                server_name,
                cache_mode=cache_mode,
            )
        namespace = self.server_display_name(server_name)
        namespaced_tools = [
            NamespacedTool(
                tool=tool,
                server_name=server_name,
                namespaced_tool_name=create_namespaced_name(namespace, tool.name),
            )
            for tool in fetched_tools.tools
        ]
        self._staged_discovery_tools[server_name] = namespaced_tools
        try:
            if cache_mode == "use":
                _, app_integration_config = await self._evaluate_app_integrations_for_server(
                    server_name
                )
            else:
                _, app_integration_config = await self._evaluate_app_integrations_for_server(
                    server_name,
                    cache_mode=cache_mode,
                )
        finally:
            self._staged_discovery_tools.pop(server_name, None)
        return _AttachmentDiscovery(
            tools=namespaced_tools,
            prompts=prompts,
            skill_registry=mcp_skill_registry,
            app_integration_config=app_integration_config,
            capabilities=await self.get_capabilities(server_name),
            fetched_tools=fetched_tools,
        )

    async def _commit_server_attachment(
        self,
        server_name: str,
        discovery: _AttachmentDiscovery,
        *,
        runtime_config: MCPServerSettings | None = None,
        is_refresh: bool = False,
    ) -> None:
        async with self._tool_map_lock:
            async with self._prompt_cache_lock:
                registry = self._require_server_registry()
                if runtime_config is not None:
                    registry.register_runtime(
                        server_name,
                        runtime_config,
                        owner=self._runtime_definition_owner,
                    )
                elif registry.get_server_origin(server_name) == "runtime":
                    registered_config = registry.get_server_config(server_name)
                    if registered_config is None:
                        raise ValueError(f"Server '{server_name}' not found in registry")
                    registry.register_runtime(
                        server_name,
                        registered_config,
                        owner=self._runtime_definition_owner,
                    )
                if "cli-startup" in registry.get_runtime_owners(server_name):
                    registry.remove_runtime(server_name, owner="cli-startup")
                fetched_tools = getattr(discovery, "fetched_tools", None)
                # A subscription refresh changes definitions, not the connection a
                # prepared call is bound to. Only an actual reattach rotates its ID.
                if fetched_tools is not None and not is_refresh:
                    self._next_attachment_id += 1
                    self._server_attachment_ids[server_name] = self._next_attachment_id
                self._commit_server_tools_locked(
                    server_name,
                    discovery.tools,
                    discovery.app_integration_config,
                    fetched_tools,
                    is_refresh=is_refresh,
                    event=(
                        "subscription refresh"
                        if is_refresh
                        else "hydrated"
                        if fetched_tools and fetched_tools.hydrated
                        else "attached"
                    ),
                )
                self._prompt_cache[server_name] = discovery.prompts

                if discovery.skill_registry is None:
                    self._mcp_skill_registries.pop(server_name, None)
                    self._mcp_skills.clear_server(server_name)
                else:
                    self._mcp_skill_registries[server_name] = discovery.skill_registry
                    self._mcp_skills.on_registry_refreshed(server_name)

                if discovery.capabilities is not None:
                    registry.set_server_capabilities(
                        server_name,
                        discovery.capabilities,
                    )
                if server_name not in self.server_names:
                    self.server_names.append(server_name)
                if server_name not in self._attached_server_names:
                    self._attached_server_names.append(server_name)

        fetched_tools_to_persist = getattr(discovery, "fetched_tools", None)
        if fetched_tools_to_persist is not None and not fetched_tools_to_persist.hydrated:
            self._persist_server_tools_snapshot(server_name, fetched_tools_to_persist)

    async def _refresh_attached_server_cache(
        self,
        server_name: str,
        *,
        cache_mode: CacheMode = "use",
    ) -> AppServerConfig:
        # Serialize with TTL/manual refreshes so an older snapshot cannot win the race.
        async with self._refresh_lock:
            discovery = await self._discover_server_attachment(server_name, cache_mode=cache_mode)
            await self._commit_server_attachment(
                server_name, discovery, is_refresh=server_name in self._server_attachment_ids
            )
            return discovery.app_integration_config

    def selected_materialized_resource_uris(self, server_name: str) -> tuple[str, ...]:
        """Return canonical materialized UI resource URIs for modern updates."""
        config = self._app_integration_configs.get(self._resolve_server_key(server_name))
        if config is None:
            return ()
        return tuple(sorted({str(resource.uri) for resource in config.resources}))

    async def refresh_subscription_state(self, server_name: str) -> tuple[str, ...]:
        """Force and atomically commit authoritative state for an acknowledged listener."""
        server_name = self._resolve_server_key(server_name)
        async with self._lifecycle_lock:
            if self._closed:
                return ()
            async with self._attachment_locks.setdefault(server_name, Lock()):
                if server_name not in self._attached_server_names:
                    return ()
                if state := self._server_cache_states.get(server_name):
                    state.invalidate("subscription refresh")
                await self._refresh_attached_server_cache(
                    server_name,
                    cache_mode="refresh",
                )
                return self.selected_materialized_resource_uris(server_name)

    async def handle_subscription_event(
        self,
        server_name: str,
        event: ServerEvent,
    ) -> None:
        """Converge all attached derived state for a modern level-triggered event."""
        logger.debug(
            "Refreshing authoritative MCP state after subscription event",
            data={"server_name": server_name, "event": type(event).__name__},
        )
        await self.refresh_subscription_state(server_name)
        if isinstance(event, ToolsListChanged):
            await self.display.show_tool_update(
                updated_server=server_name, agent_name="Tool List Change Notification"
            )

    async def _stop_server_background_work(self, server_name: str) -> None:
        if self._events is not None:
            await self._events.unsubscribe_server(server_name)
        if self._tasks is not None:
            await self._tasks.stop_for_server(server_name)

    async def _clear_attached_server_state(
        self,
        server_name: str,
        *,
        registry: ServerRegistryProtocol,
    ) -> None:
        async with self._tool_map_lock:
            for namespaced in self._server_to_tool_map.pop(server_name, []):
                self._namespaced_tool_map.pop(namespaced.namespaced_tool_name, None)
            self._server_cache_states.pop(server_name, None)
            self._server_attachment_ids.pop(server_name, None)
        async with self._prompt_cache_lock:
            self._prompt_cache.pop(server_name, None)
        async with self._capabilities_cache_lock:
            self._capabilities_cache.pop(server_name, None)
        self._mcp_skill_registries.pop(server_name, None)
        self._mcp_skills.clear_server(server_name)
        self._app_integration_configs.pop(server_name, None)
        self._attachment_configs.pop(server_name, None)
        registry.clear_server_capabilities(server_name)
        registry.remove_runtime(
            server_name,
            owner=self._runtime_definition_owner,
        )
        self._attached_server_names = [
            name for name in self._attached_server_names if name != server_name
        ]
        self.server_names = [name for name in self.server_names if name != server_name]

    async def _rollback_server_attachment(
        self,
        server_name: str,
        *,
        clear_existing: bool,
    ) -> None:
        registry = self._require_server_registry()
        registry.release_attachment(
            server_name,
            owner=self._attachment_owner,
        )
        if self._persistent_connection_manager is not None:
            with suppress(Exception):
                await self._persistent_connection_manager.disconnect_server(server_name)
        if clear_existing:
            await self._stop_server_background_work(server_name)
            await self._clear_attached_server_state(server_name, registry=registry)
        else:
            async with self._capabilities_cache_lock:
                self._capabilities_cache.pop(server_name, None)
            registry.clear_server_capabilities(server_name)

    def _log_server_initialized(self) -> None:
        logger.info(
            f"MCP Servers initialized for agent '{self.agent_name}'",
            data={
                "progress_action": ProgressAction.INITIALIZED,
                "agent_name": self.agent_name,
            },
        )

    async def _attached_result(
        self,
        *,
        server_name: str,
        resolved_config: MCPServerSettings,
        already_attached: bool,
        existing_tool_names: set[str],
        existing_prompt_names: set[str],
        app_integration_config: AppServerConfig,
    ) -> MCPAttachResult:
        tool_names = self._attached_tool_names(server_name)
        prompt_names = self._attached_prompt_names(server_name)
        skills_total = await self._mcp_skills_total(server_name)
        capabilities = await self._capabilities_for_status(server_name)
        events_supported = server_supports_mcp_events(capabilities)
        tasks_supported = server_supports_tasks(capabilities)
        return MCPAttachResult(
            server_name=self.server_display_name(server_name),
            transport=resolved_config.transport,
            attached=True,
            already_attached=already_attached,
            tools_added=sorted(tool_names - existing_tool_names),
            prompts_added=sorted(prompt_names - existing_prompt_names),
            warnings=list(app_integration_config.warnings),
            tools_total=len(tool_names),
            prompts_total=len(prompt_names),
            skills_total=skills_total,
            events_supported=events_supported,
            tasks_supported=tasks_supported,
        )

    async def _mcp_skills_total(self, server_name: str) -> int | None:
        registry = self._mcp_skill_registries.get(server_name)
        if registry is None:
            return None
        return len(registry.skills)

    async def detach_server(self, server_name: str) -> MCPDetachResult:
        self._assert_owner_loop("detach_server")
        server_name = self._resolve_server_key(server_name)
        async with self._lifecycle_lock:
            async with self._attachment_locks.setdefault(server_name, Lock()):
                result = await self._detach_server_locked(server_name)
        if result.detached:
            await self._stop_server_background_work(server_name)
        return result

    async def _detach_server_locked(self, server_name: str) -> MCPDetachResult:
        display_name = self.server_display_name(server_name)
        existing_tools = self._server_to_tool_map.get(server_name, [])
        existing_prompts = self._prompt_cache.get(server_name, [])
        tools_removed = sorted(tool.namespaced_tool_name for tool in existing_tools)
        prompts_removed = sorted(prompt.name for prompt in existing_prompts)

        if server_name not in self._attached_server_names:
            return MCPDetachResult(
                server_name=display_name,
                detached=False,
                tools_removed=[],
                prompts_removed=[],
            )

        registry = self._require_server_registry()
        registry.release_attachment(
            server_name,
            owner=self._attachment_owner,
        )
        if self.connection_persistence and self._persistent_connection_manager is not None:
            await self._persistent_connection_manager.disconnect_server(server_name)

        await self._clear_attached_server_state(server_name, registry=registry)

        return MCPDetachResult(
            server_name=display_name,
            detached=True,
            tools_removed=tools_removed,
            prompts_removed=prompts_removed,
        )

    def list_attached_servers(self) -> list[str]:
        return unique_preserve_order(
            [
                *(self.server_display_name(name) for name in self._attached_server_names),
                *self._supplemental_attached_server_names,
            ]
        )

    def attached_server_configs(self) -> dict[str, MCPServerSettings]:
        registry = self.context.server_registry if self.context else None
        configs: dict[str, MCPServerSettings] = {}
        for name in self._attached_server_names:
            config = self._attachment_configs.get(name)
            if config is None and registry is not None:
                config = registry.registry.get(name)
            if config is None:
                continue
            display_name = config.name or name
            configs[display_name] = config
        return configs

    def server_display_name(self, server_name: str) -> str:
        registry = self.context.server_registry if self.context else None
        config = registry.get_server_config(server_name) if registry is not None else None
        return config.name if config is not None and config.name else server_name

    def resolve_server_key(self, server_name: str) -> str:
        """Resolve a server display name or alias to its canonical internal key."""
        return self._resolve_server_key(server_name)

    def _resolve_server_key(self, server_name: str) -> str:
        registry = self.context.server_registry if self.context else None
        if registry is None:
            return server_name
        scoped_servers = set(self._configured_server_names)
        scoped_servers.update(self._attached_server_names)
        scoped_servers.update(self._attachment_configs)
        scoped_servers.update(self.server_names)
        if server_name in scoped_servers:
            return server_name
        matches = [key for key in scoped_servers if self.server_display_name(key) == server_name]
        if len(matches) == 1:
            return matches[0]
        return server_name

    def set_supplemental_attached_servers(self, server_names: Iterable[str]) -> None:
        self._supplemental_attached_server_names = unique_preserve_order(server_names)

    def list_configured_detached_servers(self) -> list[str]:
        configured = set(self._configured_server_names)
        server_registry = self.context.server_registry if self.context else None
        if server_registry is not None:
            configured.update(server_registry.registry.keys())
        attached = set(self._attached_server_names)
        supplemental = set(self._supplemental_attached_server_names)
        return sorted(
            {
                display_name
                for name in configured
                if name not in attached
                and (display_name := self.server_display_name(name)) not in supplemental
            }
        )

    async def _evaluate_app_integrations_for_server(
        self,
        server_name: str,
        *,
        cache_mode: CacheMode = "use",
    ) -> tuple[str, AppServerConfig]:
        """Inspect a single server for supported interactive app resources."""
        return await aggregator_app_integrations.evaluate_app_integrations_for_server(
            self,
            server_name,
            cache_mode=cache_mode,
            log=logger,
        )

    async def _collect_app_resources(
        self,
        server_name: str,
        config: AppServerConfig,
        tool_configs: list[AppToolConfig],
        *,
        cache_mode: CacheMode = "use",
        strict: bool = False,
    ) -> None:
        await aggregator_app_integrations.collect_app_resources(
            self,
            server_name,
            config,
            tool_configs,
            cache_mode=cache_mode,
            strict=strict,
            log=logger,
        )

    def _display_startup_state(self) -> None:
        """Record discovered interactive app integration state."""
        # In interactive contexts the UI helper will render both the agent summary and the
        # app integration status. For non-interactive contexts, discovery warnings are
        # emitted through the logger, so we don't need to duplicate output here.
        if not self._app_integration_configs:
            return

        logger.debug(
            "App integration discovery completed",
            data={
                "agent_name": self.agent_name,
                "server_count": len(self._app_integration_configs),
            },
        )

    async def get_capabilities(self, server_name: str) -> ServerCapabilities | None:
        """Get server capabilities if available."""
        server_name = self._resolve_server_key(server_name)
        if not self.connection_persistence:
            # Check cache under lock (fast path)
            async with self._capabilities_cache_lock:
                cached = self._capabilities_cache.get(server_name)
                if cached is not None:
                    return cached

            # I/O without holding lock — allows concurrent probes for different servers
            try:
                server_registry = self._require_server_registry()
                async with gen_client(
                    server_name=server_name,
                    server_registry=server_registry,
                    callback_runtime=self._create_callback_runtime(server_name),
                    **self._attachment_client_kwargs(server_name),
                ) as connection:
                    capabilities = connection.server_capabilities

                if capabilities is not None:
                    async with self._capabilities_cache_lock:
                        self._capabilities_cache[server_name] = capabilities
                return capabilities
            except Exception as e:
                logger.debug(f"Error getting capabilities for server '{server_name}': {e}")
                return None

        try:
            manager = self._require_connection_manager()
            server_conn = await manager.get_server(
                server_name,
                callback_runtime=self._create_callback_runtime(server_name),
                **self._attachment_manager_kwargs(server_name),
            )
            return server_conn.server_capabilities
        except Exception as e:
            logger.debug(f"Error getting capabilities for server '{server_name}': {e}")
            return None

    async def _scan_mcp_skill_registry(
        self,
        server_name: str,
        *,
        cache_mode: CacheMode = "use",
    ) -> McpSkillRegistry | None:
        client = _AttachedRegistryScanClient(self, cache_mode=cache_mode)
        return await scan_mcp_skill_registry(
            client,
            server_name,
            server_version=await self._mcp_server_version(server_name),
        )

    async def list_mcp_skill_registries(self) -> list[McpSkillRegistry]:
        if not self.initialized:
            await self.load_servers()
        registries: list[McpSkillRegistry] = []
        for server_name in self._attached_server_names:
            registry = self._mcp_skill_registries.get(server_name)
            if registry is None:
                registry = await self._scan_mcp_skill_registry(server_name)
                if registry is None:
                    continue
                self._mcp_skill_registries[server_name] = registry
            registries.append(registry)
        return registries

    def cached_mcp_skill_registries(self) -> list[McpSkillRegistry]:
        return sorted(
            self._mcp_skill_registries.values(),
            key=lambda registry: registry.server_name.lower(),
        )

    async def _mcp_server_version(self, server_name: str) -> str | None:
        manager = self._persistent_connection_manager
        if self.connection_persistence and manager is not None:
            with suppress(Exception):
                async with manager._lock:
                    server_conn = manager.running_servers.get(server_name)
                implementation = server_conn.server_implementation if server_conn else None
                if implementation is not None:
                    return implementation.version
        return None

    async def validate_server(self, server_name: str) -> bool:
        """
        Validate that a server exists in our server list.

        Args:
            server_name: Name of the server to validate

        Returns:
            True if the server exists, False otherwise
        """
        server_name = self._resolve_server_key(server_name)
        valid = server_name in self.server_names or server_name in self._attachment_configs
        if not valid:
            logger.debug(f"Server '{server_name}' not found")
        return valid

    async def server_supports_feature(
        self,
        server_name: str,
        feature: Literal["prompts", "resources", "tools", "completions", "tasks"],
    ) -> bool:
        """
        Check if a server supports a specific feature.

        Args:
            server_name: Name of the server to check
            feature: Feature to check for (e.g., "prompts", "resources")

        Returns:
            True if the server supports the feature, False otherwise
        """
        if not await self.validate_server(server_name):
            return False

        capabilities = await self.get_capabilities(server_name)
        if not capabilities:
            return False

        feature_value = {
            "prompts": capabilities.prompts,
            "resources": capabilities.resources,
            "tools": capabilities.tools,
            "completions": capabilities.completions,
            "tasks": capabilities.tasks,
        }[feature]
        if isinstance(feature_value, bool):
            return feature_value
        if feature_value is None:
            return False
        try:
            return bool(feature_value)
        except Exception:
            return True

    async def list_servers(self) -> list[str]:
        """Return the list of server names aggregated by this agent."""
        if not self.initialized:
            await self.load_servers()

        return [self.server_display_name(name) for name in self.server_names]

    @contextmanager
    def model_catalog_turn(self) -> Generator[None]:
        """Scope request-local catalogs, model counters and empty app scans to a generation."""
        token = self._catalog_turn.set(object())
        scoped = self._request_tools.set({})
        try:
            yield
        finally:
            self._request_tools.reset(scoped)
            self._catalog_turn.reset(token)

    def _catalog_decision(
        self, state: ServerToolCacheState, turn: object | None
    ) -> tuple[CacheMode | None, str]:
        if state.mode == "bypass":
            return "bypass", "cache bypassed"
        if state.request_scoped:
            return "bypass", "request-scoped authorization"
        if state.invalidated:
            return "refresh", "invalidated catalog"
        policy = state.policy_label
        if self.connection_persistence:
            client = self._get_persistent_client(state.server_name)
            if client is None or client.connection_token is not state.connection_token:
                return "refresh", "connection changed"
        elif policy == "per connection":
            return "refresh", "temporary connection"
        if policy == "per turn":
            # Group model steps, not independent host requests. Keep the wire TTL
            # at zero so this catalog never becomes eligible for persistence.
            if turn is not None and state.model_turn is turn:
                return None, "same turn (zero TTL)"
            return "refresh", "zero TTL (per turn)"
        if policy == "every step":
            if state.is_partial:
                return "use", "partial listing"
            if state.ttl_ms == 0:
                return "use", "server TTL is zero"
            return "use", "manual TTL mode without a TTL"
        if policy == "TTL":
            expires = state.expires_at
            if expires is not None and time.monotonic() < expires:
                return None, "within server TTL"
            # A real full fetch establishes the next lifetime, even for identical tags.
            return "refresh", "server TTL expired"
        if policy == "optimistic":
            return None, "optimistic reuse"
        if state.ttl_ms == 0:
            return None, "connection catalog (zero TTL)"
        return None, "connection catalog (no TTL)"

    async def _prepare_server_catalog(self, server_name: str, state: ServerToolCacheState) -> None:
        # Legacy notifications and modern subscriptions invalidate before fetching
        # under the attachment lock. Join that refresh, then evaluate the replacement
        # (or retry if the notification failed) instead of queuing a second listing.
        if state.invalidated and (lock := self._attachment_locks.get(server_name)):
            async with lock:
                current = self._server_cache_states.get(server_name)
                if current is None:
                    return  # Detached while waiting.
                state = current
        turn = self._catalog_turn.get()
        mode, reason = self._catalog_decision(state, turn)
        if mode is not None:
            result = await self._refresh_server_tools(
                server_name, cache_mode=mode, event=f"list_tools({mode})"
            )
            if not result.ok:
                state.last_decision = f"refresh failed: {reason}"
                if mode in ("bypass", "refresh") or state.ttl_ms == 0:
                    raise RuntimeError(
                        f"Failed to refresh tools for server '{server_name}' in {mode} mode: "
                        f"{result.error or 'unknown error'}"
                    )
                return
            scoped = self._scoped_tools().get(server_name)
            state = scoped.state if scoped else self._server_cache_states[server_name]
        elif turn is not None:
            state.model_reuses += 1
        if turn is not None:
            state.model_turn = turn
            state.last_decision = f"{'checked' if mode else 'reused'}: {reason}"

    def snapshot_prepared_tool_tags(self) -> dict[str, PreparedToolTagContext]:
        """Snapshot prepared definition tag contexts keyed by namespaced tool name."""
        snapshots: dict[str, PreparedToolTagContext] = {}
        for namespaced_name, ns_tool in self._catalog_maps()[0].items():
            ctx = self.prepared_tool_tag_for(ns_tool.server_name, ns_tool.tool.name)
            if ctx is not None:
                snapshots[namespaced_name] = ctx
        return snapshots

    def prepared_tool_tag_for(
        self,
        server_name: str,
        local_tool_name: str,
    ) -> PreparedToolTagContext | None:
        """Capture the current prepared tag context for one server tool."""
        scoped = self._scoped_tools().get(server_name)
        state = scoped.state if scoped else self._server_cache_states.get(server_name)
        if state is None:
            return None
        primitive_tag = state.tool_tags.get(local_tool_name)
        if state.list_tag is None and primitive_tag is None:
            return None
        return PreparedToolTagContext(
            server_name=server_name,
            tool_name=local_tool_name,
            list_tag=state.list_tag,
            primitive_tag=primitive_tag,
            attachment_id=self._server_attachment_ids.get(server_name),
        )

    def get_tool_cache_states(self) -> list[ServerToolCacheState]:
        """Return per-server tool cache states in attached server order."""
        ordered = unique_preserve_order(
            [*self._attached_server_names, *self._server_cache_states.keys()]
        )
        scoped = self._scoped_tools()
        return [
            scoped[name].state if name in scoped else self._server_cache_states[name]
            for name in ordered
            if name in self._server_cache_states
        ]

    async def set_tool_cache_mode(
        self,
        mode: ServerToolCacheMode,
        server_name: str | None = None,
    ) -> list[ServerToolCacheState]:
        """Update the tool list cache mode for one or all attached servers."""
        if mode not in ("optimistic", "ttl", "bypass"):
            raise ValueError(f"Unsupported tool cache mode: {mode}")

        if server_name is not None:
            key = self._resolve_server_key(server_name)
            if key not in self._server_cache_states:
                raise ValueError(f"MCP server '{server_name}' is not attached.")
            targets = [key]
        else:
            targets = [
                name for name in self._attached_server_names if name in self._server_cache_states
            ]
            if not targets:
                targets = list(self._server_cache_states.keys())

        for key in targets:
            state = self._server_cache_states[key]
            was_bypass = state.mode == "bypass"
            if was_bypass and mode != "bypass":
                refresh = await self._refresh_server_tools(
                    key,
                    cache_mode="refresh",
                    notify_display=False,
                    event=f"mode={mode}",
                )
                if not refresh.ok:
                    raise RuntimeError(
                        f"Failed to refresh server '{key}' when leaving bypass mode: "
                        f"{refresh.error or 'unknown error'}"
                    )
                state = self._server_cache_states[key]
            state.mode = mode
            state.mode_explicit = True
            state.last_event = f"mode={mode}"

        return [
            self._server_cache_states[key] for key in targets if key in self._server_cache_states
        ]

    async def refresh_tool_cache(
        self,
        server_name: str | None = None,
    ) -> list[ToolCacheRefreshResult]:
        """Force a wire refresh of tool definitions for one or all attached servers."""
        if server_name is not None:
            key = self._resolve_server_key(server_name)
            if key not in self._attached_server_names and key not in self._server_cache_states:
                raise ValueError(f"MCP server '{server_name}' is not attached.")
            targets = [key]
        else:
            targets = list(self._attached_server_names)
            if not targets:
                targets = list(self._server_cache_states.keys())

        results: list[ToolCacheRefreshResult] = []
        for key in targets:
            results.append(
                await self._refresh_server_tools(
                    key,
                    cache_mode="refresh",
                    notify_display=False,
                    event="manual_refresh",
                )
            )
        return results

    async def clear_tool_cache(
        self,
        server_name: str | None = None,
    ) -> list[str]:
        """Delete persisted disk tool cache entries for one or all attached servers."""
        if server_name is not None:
            key = self._resolve_server_key(server_name)
            if key not in self._attached_server_names and key not in self._server_cache_states:
                raise ValueError(f"MCP server '{server_name}' is not attached.")
            targets = [key]
        else:
            targets = list(self._attached_server_names)
            if not targets:
                targets = list(self._server_cache_states.keys())

        settings = self.context.config if self.context is not None else None
        store = self._get_definition_cache_store()
        cleared: list[str] = []
        for target in targets:
            config = self._get_server_config_for_cache(target)
            if store is not None and config is not None:
                cache_key = store.lookup_key(
                    config,
                    settings=settings,
                    oauth_active=self._live_oauth_active(target),
                )
                if cache_key is not None:
                    try:
                        store.delete(cache_key)
                    except OSError as exc:
                        raise RuntimeError(
                            f"Failed to clear persisted tool cache for '{target}': {exc}"
                        ) from exc
            async with self._tool_map_lock:
                state = self._server_cache_states.get(target)
                if state is not None:
                    state.last_event = "cleared"
            cleared.append(target)
        return cleared

    async def list_tools_with_prepared_tags(
        self,
        *,
        refresh: bool = True,
    ) -> tuple[ListToolsResult, Mapping[str, PreparedToolTagContext]]:
        """Return aggregated tools and an atomic prepared-tag sidecar from the same catalog read."""
        self._assert_owner_loop("list_tools_with_prepared_tags")
        if refresh:
            if not self.initialized:
                await self.load_servers()

            for server_name in list(self._attached_server_names):
                state = self._server_cache_states.get(server_name)
                if state is None:
                    continue
                await self._prepare_server_catalog(server_name, state)

        tools: list[Tool] = []
        prepared_tags: dict[str, PreparedToolTagContext] = {}

        async with self._tool_map_lock:
            scoped = self._scoped_tools()
            for namespaced_tool_name, namespaced_tool in self._catalog_maps()[0].items():
                view = scoped.get(namespaced_tool.server_name)
                app_integration_config = (
                    view.apps
                    if view
                    else self._app_integration_configs.get(namespaced_tool.server_name)
                )
                discovered_tool = None
                matching_tool = None
                if app_integration_config:
                    discovered_tool = next(
                        (
                            tool
                            for tool in app_integration_config.tools
                            if tool.namespaced_tool_name == namespaced_tool_name
                        ),
                        None,
                    )
                    if discovered_tool and discovered_tool.is_valid:
                        matching_tool = discovered_tool

                if discovered_tool and discovered_tool.is_app_only:
                    continue

                tool_copy = namespaced_tool.tool.model_copy(
                    deep=True, update={"name": namespaced_tool_name}
                )
                tool_copy.meta = _without_runtime_ownership(tool_copy.meta)
                if matching_tool:
                    meta = dict(tool_copy.meta or {})
                    mark_tool_metadata(meta, matching_tool)
                    tool_copy.meta = meta
                tools.append(tool_copy)

                tag_ctx = self.prepared_tool_tag_for(
                    namespaced_tool.server_name,
                    namespaced_tool.tool.name,
                )
                if tag_ctx is not None:
                    prepared_tags[namespaced_tool_name] = tag_ctx

        return ListToolsResult(tools=tools), MappingProxyType(prepared_tags)

    async def list_tools(self) -> ListToolsResult:
        """
        :return: Tools from all servers aggregated, and renamed to be dot-namespaced by server name.
        """
        result, _ = await self.list_tools_with_prepared_tags()
        return result

    async def _record_server_call(
        self, server_name: str, operation_type: str, success: bool
    ) -> None:
        async with self._stats_lock:
            stats = self._server_stats.setdefault(server_name, ServerStats())
            stats.record(operation_type, success)

            # For stdio servers, also emit synthetic transport events to create activity timeline
            await self._notify_stdio_transport_activity(server_name, operation_type, success)

    async def _record_connection_negotiation(
        self,
        server_name: str,
        server_conn: ServerConnection,
    ) -> None:
        # Reconnects can change the authorization context or server implementation.
        if state := self._server_cache_states.get(server_name):
            state.invalidate("reconnected")
        if server_conn.negotiation in {"discover", "initialize"}:
            await self._record_server_call(server_name, server_conn.negotiation, True)

    async def _record_reconnect(self, server_name: str) -> None:
        """Record a successful server reconnection."""
        async with self._stats_lock:
            stats = self._server_stats.setdefault(server_name, ServerStats())
            stats.record_reconnect()

    async def _notify_stdio_transport_activity(
        self, server_name: str, operation_type: str, success: bool
    ) -> None:
        """Notify transport metrics of activity for stdio servers to create activity timeline."""
        await aggregator_status.notify_stdio_transport_activity(
            self, server_name, operation_type, success, log=logger
        )

    async def get_server_instructions(self) -> dict[str, tuple[str | None, list[str]]]:
        """Get instructions from currently-connected servers along with their tool names."""
        return await aggregator_status.get_server_instructions(self, log=logger)

    def cached_server_status(self) -> dict[str, ServerStatus]:
        """Return local attachment health and counters by display name, without I/O."""
        return aggregator_status.cached_server_status(self)

    async def collect_server_status(self) -> dict[str, ServerStatus]:
        """Return aggregated status information for each configured server."""
        return await aggregator_status.collect_server_status(self, log=logger)

    async def _capabilities_for_status(self, server_name: str) -> ServerCapabilities | None:
        return await aggregator_status.capabilities_for_status(self, server_name)

    async def get_app_integration_configs(self) -> dict[str, AppServerConfig]:
        """Expose discovered app integration configurations keyed by server."""
        if not self.initialized:
            await self.load_servers()
        return {
            **self._app_integration_configs,
            **{name: view.apps for name, view in self._scoped_tools().items()},
        }

    async def get_app_integration_config(self, server_name: str) -> AppServerConfig | None:
        """Return app integration configuration for a server, loading if necessary."""
        if not self.initialized:
            await self.load_servers()
        view = self._scoped_tools().get(server_name)
        return view.apps if view else self._app_integration_configs.get(server_name)

    async def run_on_server(
        self,
        server_name: str,
        call: Callable[[MCPOperationClient], Awaitable[R]],
        *,
        operation_type: str,
        operation_name: str = "",
        detail_label: str | None = None,
        replay_safe: bool = False,
        interactive: bool = True,
        error_factory: Callable[[str], R] | None = None,
    ) -> R:
        """Execute a typed operation on ``server_name`` with reconnect and call-recording support.

        When ``interactive=False`` (for background pollers/streams), interactive OAuth
        challenge prompts are suppressed via ``suppress_interactive_oauth()`` while stored
        credentials and silent token refresh remain active.
        """
        label = detail_label or operation_type
        success_flag: bool | None = None
        result: R | None = None
        oauth_guard = nullcontext() if interactive else suppress_interactive_oauth()

        with oauth_guard:
            try:
                result = await self._execute_initial_server_operation(server_name, call)
                success_flag = True
            except ConnectionError as exc:
                if not replay_safe:
                    await self._reconnect_for_future_operations(server_name, label)
                    result = self._handle_session_method_error(
                        exc=exc,
                        server_name=server_name,
                        operation_name=operation_name,
                        method_name=label,
                        error_factory=error_factory,
                    )
                    success_flag = False
                else:
                    recovery = await self._handle_connection_error(
                        server_name,
                        call,
                        error_factory,
                    )
                    result = recovery.result
                    success_flag = recovery.success
            except ServerSessionTerminatedError as exc:
                recovery = await self._handle_session_terminated(
                    server_name,
                    call,
                    error_factory,
                    exc,
                )
                result = recovery.result
                success_flag = recovery.success
            except Exception as exc:
                if (
                    isinstance(exc, MCPError)
                    and label == "call_tool"
                    and exc.code == STALE_DEFINITIONS_ERROR_CODE
                ):
                    success_flag = False
                    raise
                if interactive and self._should_retry_with_oauth(server_name, exc):
                    recovery = await self._handle_auth_challenge(server_name, call, error_factory)
                    result = recovery.result
                    success_flag = recovery.success
                else:
                    result = self._handle_session_method_error(
                        exc=exc,
                        server_name=server_name,
                        operation_name=operation_name,
                        method_name=label,
                        error_factory=error_factory,
                    )
                    success_flag = False
            finally:
                if success_flag is not None:
                    await self._record_server_call(server_name, operation_type, success_flag)

        return self._resolved_server_operation_result(
            result,
            server_name=server_name,
            operation_name=operation_name,
            method_name=label,
            error_factory=error_factory,
        )

    async def _execute_on_server(
        self,
        server_name: str,
        operation_type: str,
        operation_name: str,
        method_name: str,
        method_args: dict[str, Any] | None = None,
        error_factory: Callable[[str], R] | None = None,
        progress_callback: ProgressFnT | None = None,
    ) -> R:
        """
        Generic method to execute operations on a specific server.
        """
        self._assert_owner_loop(f"_execute_on_server({method_name})")

        async def try_execute(client: MCPOperationClient) -> R:
            return await self._execute_session_method(
                client,
                method_name=method_name,
                method_args=method_args,
                progress_callback=progress_callback,
            )

        return await self.run_on_server(
            server_name,
            try_execute,
            operation_type=operation_type,
            operation_name=operation_name,
            detail_label=method_name,
            replay_safe=method_name in _CONNECTION_ERROR_REPLAY_SAFE_METHODS,
            interactive=True,
            error_factory=error_factory,
        )

    async def _execute_session_method(
        self,
        client: MCPOperationClient,
        *,
        method_name: str,
        method_args: dict[str, Any] | None,
        progress_callback: ProgressFnT | None,
    ) -> R:
        if method_name in {"call_tool", "read_resource", "get_prompt"}:
            kwargs = self._server_method_kwargs(method_name, method_args)
            if method_name == "call_tool":
                prepared_tags = _prepared_tool_tags_var.get()
                if prepared_tags is not None:
                    mismatch = self._validate_prepared_tags(
                        prepared_tags,
                        server_name=prepared_tags.server_name,
                        local_tool_name=prepared_tags.tool_name,
                    )
                    if mismatch is not None:
                        return cast(
                            "R",
                            CallToolResult(
                                is_error=True,
                                content=[TextContent(type="text", text=mismatch)],
                            ),
                        )
                result = await client.call_tool(
                    progress_callback=progress_callback,
                    **kwargs,
                )
            elif method_name == "read_resource":
                result = await client.read_resource(**kwargs)
            else:
                result = await client.get_prompt(**kwargs)
            return cast("R", result)

        method = getattr(client, method_name)
        return cast("R", await method(**self._server_method_kwargs(method_name, method_args)))

    @staticmethod
    def _server_method_kwargs(
        method_name: str,
        method_args: dict[str, Any] | None,
    ) -> dict[str, Any]:
        kwargs = dict(method_args or {})
        if method_name not in {"call_tool", "read_resource", "get_prompt"}:
            return kwargs

        from fast_agent.llm.fastagent_llm import _mcp_metadata_var

        metadata = _mcp_metadata_var.get()
        existing_meta = kwargs.get("meta")
        base_meta: Mapping[str, Any] | None = None
        if isinstance(existing_meta, Mapping) and isinstance(metadata, Mapping):
            base_meta = {**existing_meta, **metadata}
        elif isinstance(metadata, Mapping):
            base_meta = metadata
        elif isinstance(existing_meta, Mapping):
            base_meta = existing_meta

        prepared_tags = _prepared_tool_tags_var.get() if method_name == "call_tool" else None
        merged_meta = merge_call_meta(base_meta, prepared_tags)
        if merged_meta is not None:
            kwargs["meta"] = merged_meta
        return kwargs

    def _handle_session_method_error(
        self,
        *,
        exc: Exception,
        server_name: str,
        operation_name: str,
        method_name: str,
        error_factory: Callable[[str], R] | None,
    ) -> R:
        safe_exc = self._tasks.redact_all(str(exc)) if self._tasks is not None else str(exc)
        error_msg = (
            f"Failed to {method_name} '{operation_name}' on server '{server_name}': {safe_exc}"
        )
        logger.error(error_msg)
        if error_factory is None:
            raise exc

        error_result = error_factory(error_msg)
        payload = url_elicitation_required_payload(exc)
        if payload is not None:
            with suppress(Exception):
                set_url_elicitation_required_payload(error_result, payload)
        return error_result

    async def _execute_initial_server_operation(
        self,
        server_name: str,
        try_execute: Callable[[MCPOperationClient], Awaitable[R]],
    ) -> R:
        if self.connection_persistence and not self._should_use_request_scoped_connection(
            server_name
        ):
            return await self._execute_persistent_server_operation(server_name, try_execute)
        return await self._execute_temporary_server_operation(server_name, try_execute)

    async def _execute_persistent_server_operation(
        self,
        server_name: str,
        try_execute: Callable[[MCPOperationClient], Awaitable[R]],
    ) -> R:
        manager = self._require_connection_manager()
        server_connection = await manager.get_server(
            server_name,
            callback_runtime=self._create_callback_runtime(server_name),
            **self._attachment_manager_kwargs(server_name),
        )
        client = server_connection.client
        if client is None:
            raise RuntimeError(f"MCP client runtime not initialized for '{server_name}'")
        return await try_execute(client)

    async def _execute_temporary_server_operation(
        self,
        server_name: str,
        try_execute: Callable[[MCPOperationClient], Awaitable[R]],
    ) -> R:
        logger.debug(
            f"Creating temporary connection to server: {server_name}",
            data={
                "progress_action": ProgressAction.CONNECTING,
                "server_name": server_name,
                "agent_name": self.agent_name,
            },
        )
        server_registry = self._require_server_registry()
        async with gen_client(
            server_name,
            server_registry=server_registry,
            callback_runtime=self._create_callback_runtime(server_name),
            **self._attachment_client_kwargs(server_name),
        ) as client:
            result = await try_execute(client)
            logger.debug(
                f"Closing temporary connection to server: {server_name}",
                data={
                    "progress_action": ProgressAction.SHUTDOWN,
                    "server_name": server_name,
                    "agent_name": self.agent_name,
                },
            )
            return result

    @staticmethod
    def _resolved_server_operation_result(
        result: R | None,
        *,
        server_name: str,
        operation_name: str,
        method_name: str,
        error_factory: Callable[[str], R] | None,
    ) -> R:
        if result is None:
            error_msg = f"Failed to {method_name} '{operation_name}' on server '{server_name}'"
            if error_factory:
                return error_factory(error_msg)
            raise RuntimeError(error_msg)
        return result

    def _should_retry_with_oauth(self, server_name: str, exc: Exception) -> bool:
        if self.connection_persistence:
            manager = self._require_connection_manager()
            return manager.should_retry_server_with_oauth(server_name, exc)

        config = self._server_config(server_name)
        if config is None:
            return False
        return resolve_oauth_mode(config, trigger_oauth=None) == "auto" and is_http_auth_challenge(
            exc
        )

    def _log_server_progress(
        self,
        action: ProgressAction,
        server_name: str,
        details: str,
    ) -> None:
        payload = build_progress_payload(
            action=action,
            server_name=server_name,
            agent_name=self.agent_name,
            details=details,
            extra={"error_message": details} if action == ProgressAction.FATAL_ERROR else None,
        )
        log = logger.error if action == ProgressAction.FATAL_ERROR else logger.info
        log("MCP server recovery", data=payload)

    async def _handle_auth_challenge(
        self,
        server_name: str,
        try_execute: Callable,
        error_factory: Callable[[str], R] | None,
        _exc: Exception | None = None,
    ) -> _ServerOperationRecovery[R]:
        self._log_server_progress(
            ProgressAction.CONNECTING,
            server_name,
            "authorization required; reconnecting with OAuth",
        )

        try:
            if self.connection_persistence:
                manager = self._require_connection_manager()
                server_connection = await manager.reconnect_server(
                    server_name,
                    callback_runtime=self._create_callback_runtime(server_name),
                    trigger_oauth=True,
                    **self._attachment_manager_kwargs(server_name),
                )
                await self._record_connection_negotiation(server_name, server_connection)
                server_connection._callback_runtime.mark_subscription_ready()
                client = server_connection.client
                if client is None:
                    raise RuntimeError(f"MCP client runtime not initialized for '{server_name}'")
                result = await try_execute(client)
            else:
                server_registry = self._require_server_registry()
                async with gen_client(
                    server_name,
                    server_registry=server_registry,
                    callback_runtime=self._create_callback_runtime(server_name),
                    trigger_oauth=True,
                    **self._attachment_client_kwargs(server_name),
                ) as client:
                    result = await try_execute(client)
            self._log_server_progress(
                ProgressAction.READY,
                server_name,
                "reconnected with OAuth",
            )
            return _ServerOperationRecovery(result=result, success=True)
        except MCPError as retry_exc:
            if retry_exc.code == STALE_DEFINITIONS_ERROR_CODE:
                raise
            self._log_server_progress(
                ProgressAction.FATAL_ERROR,
                server_name,
                f"OAuth reconnect failed: {retry_exc}",
            )
            if error_factory:
                return _ServerOperationRecovery(
                    result=error_factory(
                        f"OAuth reconnect failed for '{server_name}': {retry_exc}"
                    ),
                    success=False,
                )
            raise
        except Exception as retry_exc:
            self._log_server_progress(
                ProgressAction.FATAL_ERROR,
                server_name,
                f"OAuth reconnect failed: {retry_exc}",
            )
            if error_factory:
                return _ServerOperationRecovery(
                    result=error_factory(str(retry_exc)),
                    success=False,
                )
            raise

    async def _handle_connection_error(
        self,
        server_name: str,
        try_execute: Callable[[MCPOperationClient], Awaitable[R]],
        error_factory: Callable[[str], R] | None,
    ) -> _ServerOperationRecovery[R]:
        """Handle ConnectionError by attempting to reconnect to the server."""
        self._log_server_progress(ProgressAction.CONNECTING, server_name, "reconnecting")

        try:
            result = await self._reconnect_and_replay_server_operation(server_name, try_execute)

            # Success!
            self._log_server_progress(ProgressAction.READY, server_name, "reconnected")
            return _ServerOperationRecovery(result=result, success=True)

        except ServerSessionTerminatedError:
            # After reconnecting for connection error, we got session terminated
            # Don't loop - just report the error
            self._log_server_progress(
                ProgressAction.FATAL_ERROR,
                server_name,
                "session terminated after reconnect; retries exhausted",
            )
            error_msg = (
                f"MCP server {server_name} reconnected but session was immediately terminated. "
                "Please check server status."
            )
            if error_factory:
                return _ServerOperationRecovery(result=error_factory(error_msg), success=False)
            raise RuntimeError(error_msg) from None

        except Exception as e:
            # Reconnection failed
            self._log_server_progress(
                ProgressAction.FATAL_ERROR,
                server_name,
                f"reconnect failed: {e}",
            )
            error_msg = f"MCP server {server_name} offline - failed to reconnect"
            if error_factory:
                return _ServerOperationRecovery(result=error_factory(error_msg), success=False)
            raise RuntimeError(error_msg) from e

    async def _reconnect_and_replay_server_operation(
        self,
        server_name: str,
        try_execute: Callable[[MCPOperationClient], Awaitable[R]],
    ) -> R:
        if self.connection_persistence:
            manager = self._require_connection_manager()
            server_connection = await manager.reconnect_server(
                server_name,
                callback_runtime=self._create_callback_runtime(server_name),
                **self._attachment_manager_kwargs(server_name),
            )
            await self._record_connection_negotiation(server_name, server_connection)
            server_connection._callback_runtime.mark_subscription_ready()
            client = server_connection.client
            if client is None:
                raise RuntimeError(f"MCP client runtime not initialized for '{server_name}'")
            return await try_execute(client)

        server_registry = self._require_server_registry()
        async with gen_client(
            server_name,
            server_registry=server_registry,
            callback_runtime=self._create_callback_runtime(server_name),
            **self._attachment_client_kwargs(server_name),
        ) as client:
            return await try_execute(client)

    async def _reconnect_for_future_operations(
        self,
        server_name: str,
        method_name: str,
    ) -> None:
        if not self.connection_persistence:
            return

        self._log_server_progress(
            ProgressAction.CONNECTING,
            server_name,
            f"reconnecting after {method_name}",
        )
        try:
            manager = self._require_connection_manager()
            server_connection = await manager.reconnect_server(
                server_name,
                callback_runtime=self._create_callback_runtime(server_name),
                **self._attachment_manager_kwargs(server_name),
            )
            await self._record_connection_negotiation(server_name, server_connection)
            server_connection._callback_runtime.mark_subscription_ready()
            self._log_server_progress(ProgressAction.READY, server_name, "reconnected")
        except Exception as exc:
            self._log_server_progress(
                ProgressAction.FATAL_ERROR,
                server_name,
                f"reconnect failed: {exc}",
            )
            logger.warning(
                f"MCP server {server_name} failed to reconnect after non-replayable "
                f"{method_name}: {exc}"
            )

    async def _handle_session_terminated(
        self,
        server_name: str,
        try_execute: Callable[[MCPOperationClient], Awaitable[R]],
        error_factory: Callable[[str], R] | None,
        exc: ServerSessionTerminatedError,
    ) -> _ServerOperationRecovery[R]:
        """Handle ServerSessionTerminatedError by attempting to reconnect if configured."""
        server_config = self._server_config(server_name)
        reconnect_enabled = server_config and server_config.reconnect_on_disconnect

        if not reconnect_enabled:
            # Reconnection not enabled - inform user and fail
            self._log_server_progress(
                ProgressAction.FATAL_ERROR,
                server_name,
                "session terminated; reconnect disabled (enable reconnect_on_disconnect)",
            )
            error_msg = f"MCP server {server_name} session terminated - reconnection not enabled"
            if error_factory:
                return _ServerOperationRecovery(result=error_factory(error_msg), success=False)
            raise exc

        # Attempt reconnection
        self._log_server_progress(
            ProgressAction.CONNECTING,
            server_name,
            "session terminated; reconnecting",
        )

        try:
            result = await self._reconnect_and_replay_server_operation(server_name, try_execute)

            # Success! Record the reconnection
            await self._record_reconnect(server_name)
            self._log_server_progress(ProgressAction.READY, server_name, "reconnected")
            return _ServerOperationRecovery(result=result, success=True)

        except ServerSessionTerminatedError:
            # Retry after reconnection ALSO failed with session terminated
            # Do NOT attempt another reconnection - this would cause an infinite loop
            self._log_server_progress(
                ProgressAction.FATAL_ERROR,
                server_name,
                "session terminated after reconnect; retries exhausted",
            )
            error_msg = (
                f"MCP server {server_name} session terminated even after reconnection. "
                "The server may be persistently rejecting this session. "
                "Please check server status or try again later."
            )
            if error_factory:
                return _ServerOperationRecovery(result=error_factory(error_msg), success=False)
            raise RuntimeError(error_msg) from None

        except MCPError as e:
            if e.code == STALE_DEFINITIONS_ERROR_CODE:
                raise
            self._log_server_progress(
                ProgressAction.FATAL_ERROR,
                server_name,
                f"reconnect failed: {e}",
            )
            error_msg = f"MCP server {server_name} failed to reconnect: {e}"
            if error_factory:
                return _ServerOperationRecovery(result=error_factory(error_msg), success=False)
            raise RuntimeError(error_msg) from e

        except Exception as e:
            # Other reconnection failure
            self._log_server_progress(
                ProgressAction.FATAL_ERROR,
                server_name,
                f"reconnect failed: {e}",
            )
            error_msg = f"MCP server {server_name} failed to reconnect: {e}"
            if error_factory:
                return _ServerOperationRecovery(result=error_factory(error_msg), success=False)
            raise RuntimeError(error_msg) from e

    def tool_catalog(self) -> MCPToolCatalog:
        by_name, by_server = self._catalog_maps()
        return MCPToolCatalog.snapshot(
            by_namespaced_name=by_name,
            by_server=by_server,
            server_names=self.server_names,
        )

    def resolve_tool_name(self, name: str) -> ToolNameResolution:
        return self.tool_catalog().resolve_tool_name(name)

    def _validate_prepared_tags(
        self,
        prepared_tags: PreparedToolTagContext | None,
        *,
        server_name: str,
        local_tool_name: str,
    ) -> str | None:
        if prepared_tags is None:
            return None
        if prepared_tags.server_name != server_name or prepared_tags.tool_name != local_tool_name:
            return (
                f"Prepared tool definition for "
                f"'{prepared_tags.server_name}.{prepared_tags.tool_name}' no longer matches "
                f"resolved destination '{server_name}.{local_tool_name}'. "
                "Refresh tool definitions and retry."
            )
        if prepared_tags.attachment_id is not None:
            current_attachment_id = self._server_attachment_ids.get(server_name)
            if current_attachment_id != prepared_tags.attachment_id:
                display = self.server_display_name(server_name)
                return (
                    f"Server '{display}' was detached or reattached after tool definitions were "
                    "prepared. Refresh tool definitions and retry."
                )
        return None

    async def call_tool(
        self,
        name: str,
        arguments: dict | None = None,
        tool_use_id: str | None = None,
        *,
        request_tool_handler: ToolExecutionHandler | None = None,
        destination: McpDestination | None = None,
        prepared_tags: PreparedToolTagContext | None = None,
    ) -> CallToolResult:
        """
        Call a namespaced tool, e.g., 'server_name__tool_name'.

        Args:
            name: Tool name (possibly namespaced)
            arguments: Tool arguments
            tool_use_id: LLM's tool use ID (for matching with stream events)
            request_tool_handler: Optional per-request handler for tool execution events
            destination: The exact tool to call; not found unless still discovered
        """
        if not self.initialized:
            await self.load_servers()

        if destination is None:
            # Use the common parser to get server and tool name
            tool_name_resolution = self.resolve_tool_name(name)
            server_name = tool_name_resolution.server_name
            local_tool_name = tool_name_resolution.local_name
        else:
            discovered = self.tool_catalog().has_destination(destination)
            server_name = destination.server_name if discovered else None
            local_tool_name = destination.tool_name

        if server_name is None:
            logger.error(f"Error: Tool '{name}' not found")
            return CallToolResult(
                is_error=True,
                content=[TextContent(type="text", text=f"Tool '{name}' not found")],
            )

        display_server_name = self.server_display_name(server_name)
        namespaced_tool_name = create_namespaced_name(display_server_name, local_tool_name)
        active_tool_handler = request_tool_handler or self._tool_handler

        if prepared_tags is not None:
            effective_prepared_tags: PreparedToolTagContext | None = prepared_tags
        else:
            turn_tags = get_active_prepared_tool_tags()
            if turn_tags is not None:
                effective_prepared_tags = turn_tags.get(namespaced_tool_name) or turn_tags.get(name)
            else:
                effective_prepared_tags = self.prepared_tool_tag_for(server_name, local_tool_name)

        mismatch_error = self._validate_prepared_tags(
            effective_prepared_tags,
            server_name=server_name,
            local_tool_name=local_tool_name,
        )
        if mismatch_error is not None:
            return CallToolResult(
                is_error=True,
                content=[TextContent(type="text", text=mismatch_error)],
            )

        permission_error = await self._tool_permission_error_result(
            local_tool_name=local_tool_name,
            server_name=display_server_name,
            namespaced_tool_name=namespaced_tool_name,
            arguments=arguments,
            tool_use_id=tool_use_id,
            active_tool_handler=active_tool_handler,
        )
        if permission_error is not None:
            return permission_error

        mismatch_after_permission = self._validate_prepared_tags(
            effective_prepared_tags,
            server_name=server_name,
            local_tool_name=local_tool_name,
        )
        if mismatch_after_permission is not None:
            return CallToolResult(
                is_error=True,
                content=[TextContent(type="text", text=mismatch_after_permission)],
            )

        tool_call_id = await self._start_tool_execution(
            active_tool_handler,
            local_tool_name=local_tool_name,
            server_name=display_server_name,
            arguments=arguments,
            tool_use_id=tool_use_id,
        )

        logger.info(
            "Requesting tool call",
            data=build_progress_payload(
                action=ProgressAction.CALLING_TOOL,
                tool_name=local_tool_name,
                server_name=display_server_name,
                agent_name=self.agent_name,
                tool_call_id=tool_call_id,
                tool_use_id=tool_use_id,
            ),
        )

        tracer = trace.get_tracer(__name__)
        with tracer.start_as_current_span(f"MCP Tool: {namespaced_tool_name}"):
            trace.get_current_span().set_attribute("tool_name", local_tool_name)
            trace.get_current_span().set_attribute("server_name", display_server_name)
            trace.get_current_span().set_attribute("namespaced_tool_name", namespaced_tool_name)

            # Create progress callback for this tool execution
            progress_callback = self._create_progress_callback(
                display_server_name,
                local_tool_name,
                tool_call_id,
                tool_use_id,
                active_tool_handler,
            )
            task_progress_callback = self._create_progress_callback(
                display_server_name,
                local_tool_name,
                tool_call_id,
                tool_use_id,
                active_tool_handler,
                tool_event="mcp_task",
            )

            if effective_prepared_tags is not None and effective_prepared_tags.has_tags:
                cache_state = self._server_cache_states.get(server_name)
                if cache_state is not None:
                    cache_state.tagged_calls += 1

            try:
                tag_token = _prepared_tool_tags_var.set(effective_prepared_tags)
                try:
                    with use_mcp_task_progress_callback(task_progress_callback):
                        try:
                            result = await self._execute_on_server(
                                server_name=server_name,
                                operation_type="tools/call",
                                operation_name=local_tool_name,
                                method_name="call_tool",
                                method_args={
                                    "name": local_tool_name,
                                    "arguments": arguments,
                                },
                                error_factory=lambda msg: CallToolResult(
                                    is_error=True, content=[TextContent(type="text", text=msg)]
                                ),
                                progress_callback=progress_callback,
                            )
                        finally:
                            _prepared_tool_tags_var.reset(tag_token)
                except MCPError as exc:
                    if exc.code != STALE_DEFINITIONS_ERROR_CODE:
                        raise
                    cache_state = self._server_cache_states.get(server_name)
                    if cache_state is not None:
                        cache_state.stale_rejections += 1
                    stale_tags = extract_stale_tags(exc.data, from_error_data=True)
                    logger.info(
                        f"Server '{server_name}' rejected call to '{local_tool_name}' due to stale definitions",
                        data={"stale_tags": stale_tags, "server_name": server_name},
                    )
                    refresh = await self._refresh_server_tools(
                        server_name,
                        cache_mode="refresh",
                        notify_display=False,
                        event="stale_rejection",
                    )
                    if refresh.ok:
                        message = (
                            f"Tool definitions on server '{display_server_name}' changed and have "
                            f"been refreshed. Inspect the updated schema and retry "
                            f"'{namespaced_tool_name}' with updated arguments."
                        )
                    else:
                        message = (
                            f"Tool definitions on server '{display_server_name}' are stale, and "
                            f"refreshing them failed: {refresh.error or 'unknown error'}."
                        )
                    result = CallToolResult(
                        is_error=True,
                        content=[TextContent(type="text", text=message)],
                    )
                else:
                    if extract_stale_tags(result.meta) is not None:
                        cache_state = self._server_cache_states.get(server_name)
                        if cache_state is not None:
                            cache_state.stale_signals += 1
                        refresh = await self._refresh_server_tools(
                            server_name,
                            cache_mode="refresh",
                            notify_display=False,
                            event="stale_signal",
                        )
                        if not refresh.ok:
                            logger.warning(
                                f"Background tool refresh after staleTags signal failed for "
                                f"'{server_name}': {refresh.error}"
                            )

                await self._complete_tool_execution(
                    active_tool_handler,
                    result=result,
                    local_tool_name=local_tool_name,
                    server_name=display_server_name,
                    tool_call_id=tool_call_id,
                    tool_use_id=tool_use_id,
                )
                return result

            except Exception as e:
                await self._fail_tool_execution(
                    active_tool_handler,
                    exc=e,
                    local_tool_name=local_tool_name,
                    server_name=display_server_name,
                    tool_call_id=tool_call_id,
                    tool_use_id=tool_use_id,
                )
                raise

    async def _tool_permission_error_result(
        self,
        *,
        local_tool_name: str,
        server_name: str,
        namespaced_tool_name: str,
        arguments: dict | None,
        tool_use_id: str | None,
        active_tool_handler: ToolExecutionHandler,
    ) -> CallToolResult | None:
        try:
            permission_result = await self._permission_handler.check_permission(
                tool_name=local_tool_name,
                server_name=server_name,
                arguments=arguments,
                tool_use_id=tool_use_id,
            )
        except Exception as e:
            logger.error(f"Error checking tool permission: {e}", exc_info=True)
            return self._tool_error_result(f"Permission check failed: {e}")

        if permission_result.allowed:
            return None

        error_msg = self._permission_denied_message(permission_result, namespaced_tool_name)
        await self._notify_tool_permission_denied(
            active_tool_handler,
            local_tool_name=local_tool_name,
            server_name=server_name,
            tool_use_id=tool_use_id,
            error_msg=error_msg,
        )
        logger.info(
            "Tool execution denied by permission handler",
            data={
                "tool_name": local_tool_name,
                "server_name": server_name,
                "cancelled": permission_result.is_cancelled,
            },
        )
        return self._tool_error_result(error_msg)

    @staticmethod
    def _permission_denied_message(
        permission_result: ToolPermissionResult,
        namespaced_tool_name: str,
    ) -> str:
        if permission_result.error_message is not None:
            return permission_result.error_message
        if permission_result.remember:
            return (
                "The user has permanently declined permission to use this tool: "
                f"{namespaced_tool_name}"
            )
        return f"The user has declined permission to use this tool: {namespaced_tool_name}"

    @staticmethod
    def _tool_error_result(message: str) -> CallToolResult:
        return CallToolResult(
            is_error=True,
            content=[TextContent(type="text", text=message)],
        )

    @staticmethod
    async def _notify_tool_permission_denied(
        active_tool_handler: ToolExecutionHandler,
        *,
        local_tool_name: str,
        server_name: str,
        tool_use_id: str | None,
        error_msg: str,
    ) -> None:
        try:
            await active_tool_handler.on_tool_permission_denied(
                local_tool_name,
                server_name,
                tool_use_id,
                error_msg,
            )
        except Exception as e:
            logger.error(f"Error notifying permission denial: {e}", exc_info=True)

    @staticmethod
    async def _start_tool_execution(
        active_tool_handler: ToolExecutionHandler,
        *,
        local_tool_name: str,
        server_name: str,
        arguments: dict | None,
        tool_use_id: str | None,
    ) -> str:
        try:
            return await active_tool_handler.on_tool_start(
                local_tool_name,
                server_name,
                arguments,
                tool_use_id,
            )
        except Exception as e:
            logger.error(f"Error in tool start handler: {e}", exc_info=True)
            import uuid

            return str(uuid.uuid4())

    async def _complete_tool_execution(
        self,
        active_tool_handler: ToolExecutionHandler,
        *,
        result: CallToolResult,
        local_tool_name: str,
        server_name: str,
        tool_call_id: str,
        tool_use_id: str | None,
    ) -> None:
        completion_state = "completed" if not result.is_error else "failed"
        logger.info(
            "Tool call completed",
            data=build_progress_payload(
                action=ProgressAction.TOOL_PROGRESS,
                tool_name=local_tool_name,
                server_name=server_name,
                agent_name=self.agent_name,
                tool_call_id=tool_call_id,
                tool_use_id=tool_use_id,
                details=completion_state,
                tool_state=completion_state,
                tool_terminal=True,
            ),
        )
        await self._notify_tool_complete(active_tool_handler, tool_call_id, result)

    @staticmethod
    async def _notify_tool_complete(
        active_tool_handler: ToolExecutionHandler,
        tool_call_id: str,
        result: CallToolResult,
    ) -> None:
        try:
            content = result.content if result.content else None
            logger.debug(
                f"Tool execution completed, notifying handler: {_display_tool_id(tool_call_id)}",
                name="mcp_tool_complete_notify",
                tool_call_id=tool_call_id,
                has_content=content is not None,
                content_count=len(content) if content else 0,
                is_error=result.is_error,
            )

            error_text = None
            if result.is_error and content:
                text_parts = [text for c in content if (text := get_text(c))]
                error_text = "\n".join(text_parts) if text_parts else None
                content = None

            await active_tool_handler.on_tool_complete(
                tool_call_id,
                not result.is_error,
                content,
                error_text,
            )
            logger.debug(
                f"Tool handler notified successfully: {_display_tool_id(tool_call_id)}",
                name="mcp_tool_complete_done",
            )
        except Exception as e:
            logger.error(f"Error in tool complete handler: {e}", exc_info=True)

    async def _fail_tool_execution(
        self,
        active_tool_handler: ToolExecutionHandler,
        *,
        exc: Exception,
        local_tool_name: str,
        server_name: str,
        tool_call_id: str,
        tool_use_id: str | None,
    ) -> None:
        logger.info(
            "Tool call failed",
            data=build_progress_payload(
                action=ProgressAction.TOOL_PROGRESS,
                tool_name=local_tool_name,
                server_name=server_name,
                agent_name=self.agent_name,
                tool_call_id=tool_call_id,
                tool_use_id=tool_use_id,
                details=f"failed: {exc}",
                tool_state="failed",
                tool_terminal=True,
            ),
        )
        try:
            await active_tool_handler.on_tool_complete(tool_call_id, False, None, str(exc))
        except Exception as handler_error:
            logger.error(f"Error in tool complete handler: {handler_error}", exc_info=True)

    async def get_prompt(
        self,
        prompt_name: str,
        arguments: dict[str, str] | None = None,
        server_name: str | None = None,
    ) -> GetPromptResult:
        """Get a prompt from a server."""
        return await aggregator_prompts.get_prompt(
            self,
            prompt_name,
            arguments=arguments,
            server_name=server_name,
            log=logger,
        )

    def _resolve_prompt_name(
        self,
        prompt_name: str,
        server_name: str | None,
    ) -> _PromptNameResolution:
        return aggregator_prompts.resolve_prompt_name(self, prompt_name, server_name)

    async def list_prompts(
        self, server_name: str | None = None, agent_name: str | None = None
    ) -> Mapping[str, list[Prompt]]:
        """List available prompts from one or all servers."""
        return await aggregator_prompts.list_prompts(
            self,
            server_name=server_name,
            agent_name=agent_name,
            log=logger,
        )

    async def _handle_tool_list_changed(self, server_name: str) -> None:
        """
        Callback handler for ToolListChangedNotification.
        This will refresh the tools for the specified server.

        Args:
            server_name: The name of the server whose tools have changed
        """
        async with self._lifecycle_lock:
            if self._closed:
                return
            async with self._attachment_locks.setdefault(server_name, Lock()):
                if server_name not in self._attached_server_names:
                    logger.debug(f"Ignoring tool-list change for unattached server '{server_name}'")
                    return
                logger.info(f"Tool list changed for server '{server_name}', refreshing tools")
                await self._refresh_server_tools(
                    server_name,
                    cache_mode="refresh",
                    notify_display=True,
                    event="tools/list_changed",
                )

    async def _refresh_server_tools(
        self,
        server_name: str,
        *,
        cache_mode: CacheMode = "refresh",
        notify_display: bool = False,
        event: str | None = None,
    ) -> ToolCacheRefreshResult:
        """
        Refresh the tools for a specific server.

        Args:
            server_name: The name of the server to refresh tools for
            cache_mode: SDK client cache mode for the list_tools call
            notify_display: Whether to display the tool list update banner
            event: Optional diagnostic label for the refresh trigger
        """
        existing_state = self._server_cache_states.get(server_name)
        if existing_state is not None and event in {
            "tools/list_changed",
            "stale_signal",
            "stale_rejection",
        }:
            # A failed refresh must not turn a known-stale snapshot back into a hit.
            existing_state.invalidate(event)
        old_list_tag = existing_state.list_tag if existing_state is not None else None
        old_count = len(self._server_to_tool_map.get(server_name, []))

        if not await self.validate_server(server_name):
            error_msg = f"Cannot refresh tools for unknown server '{server_name}'"
            logger.error(error_msg)
            return ToolCacheRefreshResult(
                server_name=server_name,
                ok=False,
                old_list_tag=old_list_tag,
                new_list_tag=old_list_tag,
                tool_count=old_count,
                error=error_msg,
            )

        if notify_display:
            await self.display.show_tool_update(
                updated_server=server_name, agent_name="Tool List Change Notification"
            )

        async with self._refresh_lock:
            was_attached = server_name in self._attached_server_names
            expected_attachment_id = self._server_attachment_ids.get(server_name)
            existing_state = self._server_cache_states.get(server_name)
            old_list_tag = existing_state.list_tag if existing_state is not None else None
            old_count = len(self._server_to_tool_map.get(server_name, []))
            try:
                fetched = await self._fetch_server_tools_snapshot(
                    server_name,
                    cache_mode=cache_mode,
                )
                new_tools = fetched.tools
                new_namespaced_tools = [
                    NamespacedTool(
                        tool=tool,
                        server_name=server_name,
                        namespaced_tool_name=create_namespaced_name(
                            self.server_display_name(server_name),
                            tool.name,
                        ),
                    )
                    for tool in new_tools
                ]

                self._staged_discovery_tools[server_name] = new_namespaced_tools
                try:
                    _, app_integration_config = await self._evaluate_app_integrations_for_server(
                        server_name,
                        cache_mode=cache_mode,
                    )
                finally:
                    self._staged_discovery_tools.pop(server_name, None)

                # Commit tools and their app metadata together so app-only visibility and
                # resource validation cannot lag behind a tools/list_changed notification.
                async with self._tool_map_lock:
                    current_attachment_id = self._server_attachment_ids.get(server_name)
                    if (was_attached and server_name not in self._attached_server_names) or (
                        expected_attachment_id is not None
                        and current_attachment_id != expected_attachment_id
                    ):
                        error_msg = f"Server '{server_name}' attachment changed during refresh"
                        logger.debug(f"Skipping tool refresh commit: {error_msg}")
                        return ToolCacheRefreshResult(
                            server_name=server_name,
                            ok=False,
                            old_list_tag=old_list_tag,
                            new_list_tag=old_list_tag,
                            tool_count=0,
                            error=error_msg,
                        )

                    self._commit_server_tools_locked(
                        server_name,
                        new_namespaced_tools,
                        app_integration_config,
                        fetched,
                        is_refresh=True,
                        event=event or f"refresh({cache_mode})",
                    )

                self._persist_server_tools_snapshot(server_name, fetched)

                logger.info(
                    f"Successfully refreshed tools for server '{server_name}'",
                    data={
                        "progress_action": ProgressAction.UPDATED,
                        "server_name": server_name,
                        "agent_name": self.agent_name,
                        "tool_count": len(new_tools),
                    },
                )
                return ToolCacheRefreshResult(
                    server_name=server_name,
                    ok=True,
                    old_list_tag=old_list_tag,
                    new_list_tag=fetched.list_tag,
                    tool_count=len(new_tools),
                )
            except Exception as e:
                logger.error(f"Failed to refresh tools for server '{server_name}': {e}")
                return ToolCacheRefreshResult(
                    server_name=server_name,
                    ok=False,
                    old_list_tag=old_list_tag,
                    new_list_tag=old_list_tag,
                    tool_count=old_count,
                    error=str(e),
                )

    async def get_resource(
        self,
        resource_uri: str,
        server_name: str | None = None,
        *,
        cache_mode: CacheMode = "use",
    ) -> ReadResourceResult:
        """Get a resource directly from an MCP server by URI."""
        return await aggregator_resources.get_resource(
            self,
            resource_uri,
            server_name=server_name,
            cache_mode=cache_mode,
        )

    async def _execute_resource_read(
        self,
        server_name: str,
        *,
        uri: str,
        operation_type: str,
        method_name: str,
        noun: str,
        extra_args: dict[str, Any] | None = None,
        cache_mode: CacheMode | None = None,
    ) -> Any:
        """Shared implementation behind ``get_resource`` and ``read_directory``."""
        return await aggregator_resources.execute_resource_read(
            self,
            server_name,
            uri=uri,
            operation_type=operation_type,
            method_name=method_name,
            noun=noun,
            extra_args=extra_args,
            cache_mode=cache_mode,
            log=logger,
        )

    async def _get_resource_from_server(
        self,
        server_name: str,
        resource_uri: str,
        *,
        cache_mode: CacheMode = "use",
    ) -> ReadResourceResult:
        """Internal helper method to get a resource from a specific server."""
        return await aggregator_resources.get_resource_from_server(
            self,
            server_name,
            resource_uri,
            cache_mode=cache_mode,
        )

    async def read_directory(
        self,
        uri: str,
        *,
        server_name: str | None = None,
        cursor: str | None = None,
    ) -> ReadResourceDirectoryResult:
        """List the direct children of a directory resource via SEP-2640."""
        return await aggregator_resources.read_directory(
            self,
            uri,
            server_name=server_name,
            cursor=cursor,
        )

    async def list_skills(
        self,
        server_name: str,
        cursor: str | None = None,
        *,
        cache_mode: CacheMode = "use",
    ) -> ListSkillsResult:
        """List skills from one server via the SEP-2640 extension."""
        return await aggregator_resources.list_skills(
            self,
            server_name,
            cursor=cursor,
            cache_mode=cache_mode,
        )

    async def get_skill(
        self,
        uri: str,
        server_name: str,
        *,
        cache_mode: CacheMode = "use",
    ) -> GetSkillResult:
        """Get one skill entry from a specific server via SEP-2640."""
        return await aggregator_resources.get_skill(
            self,
            uri,
            server_name,
            cache_mode=cache_mode,
        )

    @property
    def mcp_skills(self) -> McpSkillRuntimeManager:
        """Runtime MCP Skills (SEP-2640) manager for this aggregator."""
        return self._mcp_skills

    def runtime_skills_policy(self, server_name: str) -> bool | Literal["static_only"]:
        """Return the effective runtime MCP skills policy for ``server_name``."""
        global_cfg = (
            self.context.config.skills.mcp
            if self.context is not None and self.context.config is not None
            else None
        )
        if global_cfg is not None and not global_cfg.enabled:
            return False
        server_key = self._resolve_server_key(server_name)
        server_cfg = self._get_server_config_for_cache(server_key)
        server_policy: bool | Literal["static_only"] = (
            server_cfg.skills if server_cfg is not None else True
        )
        if server_policy is False:
            return False
        if server_policy == "static_only" or (
            global_cfg is not None and not global_cfg.allow_dynamic
        ):
            return "static_only"
        return True

    def skills_capable_servers(self) -> frozenset[str]:
        """Return attached server display names that declared MCP Skills + Resources (cached only)."""
        capable: set[str] = set()
        for server_name in self.server_names:
            if self.runtime_skills_policy(server_name) is False:
                continue
            caps = self.cached_capabilities(server_name)
            if (
                caps is not None and caps.resources is not None and server_supports_mcp_skills(caps)
            ) or server_name in self._mcp_skill_registries:
                capable.add(self.server_display_name(server_name))
        return frozenset(capable)

    def _event_notification_owner(self) -> str:
        return f"aggregator:{id(self)}"

    @property
    def background_wake(self) -> BackgroundWake:
        """Unified background wake coordinator across MCP Events and MCP Tasks."""
        return self._background_wake

    @property
    def events(self) -> EventSubscriptionManager:
        """Event subscriptions held for this aggregator's servers (SEP-3415)."""
        if self._events is None:
            owner = self._event_notification_owner()
            manager = EventSubscriptionManager(self, wake_budget=self._background_wake)
            manager.add_listener(
                lambda _item: record_mcp_event_count(manager.pending_count, owner=owner)
            )
            self._events = manager
        return self._events

    def _take_event_items(self) -> list[EventInboxItem]:
        if self._events is None or self._events.pending_count == 0:
            return []
        items = self._events.take()
        if items:
            clear_mcp_event_counts(owner=self._event_notification_owner())
        normalized: list[EventInboxItem] = []
        for item in items:
            display_name = self.server_display_name(item.server_name)
            if display_name != item.server_name:
                normalized.append(replace(item, server_name=display_name))
            else:
                normalized.append(item)
        return normalized

    def take_event_messages(self) -> list[str]:
        """Drain delivered events as text for the next model call."""
        items = self._take_event_items()
        if not items:
            return []
        return [format_event_messages(items)]

    def take_event_prompt_messages(self) -> list[PromptMessageExtended]:
        """Drain delivered events as structured user messages for the next model call."""
        items = self._take_event_items()
        if not items:
            return []
        return [build_event_prompt_message(items)]

    def active_wake_subscriptions(self) -> list[EventSubscription]:
        """Return currently active event subscriptions with ``wake=True``."""
        if self._events is None:
            return []
        normalized: list[EventSubscription] = []
        for subscription in self._events.active_wake_subscriptions():
            display_name = self.server_display_name(subscription.server_name)
            if display_name != subscription.server_name:
                normalized.append(replace(subscription, server_name=display_name))
            else:
                normalized.append(subscription)
        return normalized

    def event_server_snapshot(self, server_name: str) -> EventServerSnapshot | None:
        """Return SEP-3415 event subscription summary for ``server_name``, if any."""
        if self._events is None:
            return None
        snapshot = self._events.server_snapshot(server_name)
        return snapshot if snapshot.has_subscriptions else None

    def list_active_event_subscriptions(self) -> list[EventSubscription]:
        """Return persistable event subscriptions normalized to server display names."""
        if self._events is None:
            return []
        normalized: list[EventSubscription] = []
        for subscription in self._events.persistable_subscriptions():
            display_name = self.server_display_name(subscription.server_name)
            if display_name != subscription.server_name:
                normalized.append(replace(subscription, server_name=display_name))
            else:
                normalized.append(subscription)
        return normalized

    def is_declared_event(
        self,
        server_name: str,
        name: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> bool:
        """Return True if the server's current config declares this (name, arguments) event."""
        resolved = self._resolve_server_key(server_name)
        config = self._attachment_configs.get(resolved)
        if config is None and self.context and self.context.server_registry is not None:
            config = self.context.server_registry.get_server_config(resolved)
        if config is None or not config.events:
            return False
        target_args = dict(arguments or {})
        return any(
            declared.name == name and dict(declared.arguments) == target_args
            for declared in config.events
        )

    async def restore_event_subscription(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        wake: bool = False,
        once: bool = False,
        min_poll_ms: int | None = None,
        origin: SubscriptionOrigin = "user",
        cursor: str | None = None,
        max_age_ms: int | None = None,
        delivery: SubscriptionDelivery | None = None,
    ) -> EventSubscription:
        """Restore a persisted event subscription via the subscription manager."""
        return await self.events.subscribe(
            server_name,
            name,
            arguments,
            wake=wake,
            once=once,
            min_poll_ms=min_poll_ms,
            origin=origin,
            cursor=cursor,
            max_age_ms=max_age_ms,
            delivery=delivery,
        )

    @property
    def tasks(self) -> McpTaskManager:
        """Background MCP task manager for this aggregator's servers (SEP-2663)."""
        if self._tasks is None:
            self._tasks = McpTaskManager(self, owner=f"tasks:{id(self)}")
            self._background_wake.register_source(self._tasks)
        return self._tasks

    def has_tracked_tasks(self) -> bool:
        """Whether this aggregator has any tracked MCP tasks (active or recent)."""
        return self._tasks is not None and self._tasks.has_entries()

    def task_server_snapshot(self, server_name: str) -> TaskServerSnapshot | None:
        """Return SEP-2663 task summary for ``server_name``, if any tasks are tracked."""
        if self._tasks is None:
            return None
        snapshot = self._tasks.server_snapshot(server_name)
        return snapshot if snapshot.has_tasks else None

    def task_next_handle_num(self) -> int:
        """Return the current high-water mark for local MCP task handles without creating a manager."""
        return self._tasks.next_handle_num if self._tasks is not None else 1

    def server_identity(self, server_name: str) -> str | None:
        """Return an opaque SHA-256 fingerprint of ``server_name``'s effective attachment config.

        Covers what selects the server program/endpoint: the stdio command, args and resolved
        working directory, or the HTTP URL plus non-credential (e.g. tenant routing) headers.
        """
        import hashlib
        import json
        import os
        from urllib.parse import urlsplit

        canonical = self._resolve_server_key(server_name)
        cfg = self._attachment_configs.get(canonical)
        if cfg is None:
            registry = self.context.server_registry if self.context is not None else None
            if registry is None:
                return None
            cfg = registry.registry.get(canonical)
        if cfg is None:
            return None
        payload: dict[str, Any]
        if cfg.transport in ("http", "sse") and cfg.url:
            parsed = urlsplit(cfg.url.strip())
            payload = {
                "transport": cfg.transport,
                "scheme": parsed.scheme.lower(),
                "host": (parsed.hostname or "").lower(),
                "port": parsed.port,
                "path": parsed.path or "/",
                "query": parsed.query,
                "headers": sorted(
                    (name.lower(), value)
                    for name, value in (cfg.headers or {}).items()
                    if name.lower() not in _CREDENTIAL_HEADERS
                ),
            }
        elif cfg.transport == "stdio" and cfg.command:
            payload = {
                "transport": "stdio",
                "command": cfg.command,
                "args": list(cfg.args or ()),
                "cwd": os.path.realpath(cfg.cwd or os.getcwd()),
            }
        else:
            return None
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return f"sha256:{digest[:24]}"

    def tasks_capable_servers(self) -> frozenset[str]:
        """Return attached server display names that declared MCP Tasks support (cached only)."""
        capable: set[str] = set()
        for server_name in self.server_names:
            if server_supports_tasks(self.cached_capabilities(server_name)):
                capable.add(self.server_display_name(server_name))
        return frozenset(capable)

    async def supports_tasks(self, server_name: str) -> bool:
        """Whether a server declared the SEP-2663 Tasks extension."""
        if not self.initialized:
            await self.load_servers()

        server_name = self._resolve_server_key(server_name)
        if server_name not in self.server_names:
            return False
        return server_supports_tasks(await self.get_capabilities(server_name))

    async def _require_server_capabilities(
        self, server_name: str, *, interactive: bool = True
    ) -> tuple[str, ServerCapabilities | None]:
        oauth_guard = nullcontext() if interactive else suppress_interactive_oauth()
        with oauth_guard:
            if not self.initialized:
                await self.load_servers()

            server_name = self._resolve_server_key(server_name)
            if server_name not in self.server_names:
                raise ValueError(f"Server '{server_name}' not found")
            capabilities = self.cached_capabilities(server_name)
            if capabilities is None:
                capabilities = await self.get_capabilities(server_name)
        return server_name, capabilities

    async def _require_tasks_server(self, server_name: str, *, interactive: bool = True) -> str:
        server_name, capabilities = await self._require_server_capabilities(
            server_name, interactive=interactive
        )
        if not server_supports_tasks(capabilities):
            raise ValueError(f"Server '{server_name}' does not support the tasks extension")
        return server_name

    async def get_task(
        self,
        server_name: str,
        task_id: str,
        *,
        interactive: bool = True,
    ) -> GetTaskResult:
        """Retrieve the current detailed state of one SEP-2663 task."""
        server_name = await self._require_tasks_server(server_name, interactive=interactive)
        return await self.run_on_server(
            server_name,
            lambda client: client.get_task(task_id),
            operation_type="tasks/get",
            operation_name="task",
            replay_safe=True,
            interactive=interactive,
        )

    async def update_task(
        self,
        server_name: str,
        task_id: str,
        input_responses: InputResponses,
    ) -> UpdateTaskResult:
        """Deliver client responses to outstanding ``inputRequests`` on a SEP-2663 task."""
        server_name = await self._require_tasks_server(server_name, interactive=True)
        return await self.run_on_server(
            server_name,
            lambda client: client.update_task(task_id, input_responses),
            operation_type="tasks/update",
            operation_name="task",
            replay_safe=False,
            interactive=True,
        )

    async def cancel_task(self, server_name: str, task_id: str) -> CancelTaskResult:
        """Request cooperative cancellation of one SEP-2663 task."""
        server_name = await self._require_tasks_server(server_name, interactive=True)
        return await self.run_on_server(
            server_name,
            lambda client: client.cancel_task(task_id),
            operation_type="tasks/cancel",
            operation_name="task",
            replay_safe=False,
            interactive=True,
        )

    async def fulfill_task_input_requests(
        self,
        server_name: str,
        input_requests: InputRequests,
    ) -> "tuple[InputResponses, list[URLElicitationDisplayItem]]":
        """Fulfill SEP-2663 ``inputRequests`` strictly in the foreground with client callbacks."""
        server_name = await self._require_tasks_server(server_name, interactive=True)
        return await self.run_on_server(
            server_name,
            lambda client: client.fulfill_input_requests(input_requests),
            operation_type="tasks/input",
            replay_safe=False,
            interactive=True,
        )

    async def validate_and_sanitize_task_tool_result(
        self,
        server_name: str,
        tool_name: str,
        result: CallToolResult,
        *,
        interactive: bool = False,
    ) -> CallToolResult:
        """Validate non-error tool outputSchema and sanitize inline file:// URIs."""
        server_name = await self._require_tasks_server(server_name, interactive=interactive)
        return await self.run_on_server(
            server_name,
            lambda client: client.validate_and_sanitize_tool_result(tool_name, result),
            operation_type="tasks/validate",
            operation_name=tool_name,
            replay_safe=True,
            interactive=interactive,
        )

    async def reset_events(self) -> None:
        """Reset session-scoped event subscriptions, tracked tasks, wake budget, and toolbar notices."""
        if self._events is not None:
            await self._events.reset()
        if self._tasks is not None:
            await self._tasks.reset()
        self._background_wake.reset_wake_budget()
        clear_mcp_event_counts(owner=self._event_notification_owner())

    def cached_capabilities(self, server_name: str) -> ServerCapabilities | None:
        """Return cached server capabilities without opening new connections."""
        server_name = self._resolve_server_key(server_name)
        cached = self._capabilities_cache.get(server_name)
        if cached is not None:
            return cached
        registry = self.context.server_registry if self.context else None
        if registry is not None:
            reg_caps = registry.get_server_capabilities(server_name)
            if reg_caps is not None:
                return reg_caps
        manager = self._persistent_connection_manager
        if self.connection_persistence and manager is not None:
            server_conn = manager.running_servers.get(server_name)
            if server_conn is not None:
                return server_conn.server_capabilities
        return None

    def events_capable_servers(self) -> frozenset[str]:
        """Return attached server display names that declared MCP Events support (cached only)."""
        capable: set[str] = set()
        for server_name in self.server_names:
            display_name = self.server_display_name(server_name)
            if server_supports_mcp_events(self.cached_capabilities(server_name)) or (
                self._events is not None
                and self._events.cached_descriptors(server_name) is not None
            ):
                capable.add(display_name)
        return frozenset(capable)

    async def supports_events(self, server_name: str) -> bool:
        """Whether a server declared the SEP-3415 Events extension."""
        if not self.initialized:
            await self.load_servers()

        server_name = self._resolve_server_key(server_name)
        if server_name not in self.server_names:
            return False
        return server_supports_mcp_events(await self.get_capabilities(server_name))

    async def list_events(
        self,
        server_name: str,
        cursor: str | None = None,
    ) -> ListEventsResult:
        """List one page of event types from one server via SEP-3415."""
        server_name = await self._require_events_server(server_name)
        return await self.run_on_server(
            server_name,
            lambda client: client.list_events(cursor=cursor),
            operation_type="events/list",
            replay_safe=True,
            interactive=True,
        )

    async def poll_events(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        cursor: str | None = None,
        max_age_ms: int | None = None,
        max_events: int | None = None,
    ) -> PollEventsResult:
        """Poll one event subscription on one server via SEP-3415."""
        server_name = await self._require_events_server(server_name, interactive=False)
        return await self.run_on_server(
            server_name,
            lambda client: client.poll_events(
                name,
                arguments or {},
                cursor=cursor,
                max_age_ms=max_age_ms,
                max_events=max_events,
            ),
            operation_type="events/poll",
            operation_name=name,
            replay_safe=True,
            interactive=False,
        )

    def holds_persistent_connection(self, server_name: str) -> bool:
        """Whether connections to ``server_name`` persist across requests."""
        return self.connection_persistence and not self._should_use_request_scoped_connection(
            self._resolve_server_key(server_name)
        )

    def can_hold_event_stream(self, server_name: str) -> bool:
        """Whether a stream to this server outlives the request that opens it."""
        return self.holds_persistent_connection(server_name)

    async def open_event_stream(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        cursor: str | None = None,
        max_age_ms: int | None = None,
    ) -> EventStream:
        """Open one push subscription on one server via SEP-3415."""
        server_name = await self._require_events_server(server_name, interactive=False)
        return await self.run_on_server(
            server_name,
            lambda client: client.open_event_stream(
                name,
                arguments or {},
                cursor=cursor,
                max_age_ms=max_age_ms,
            ),
            operation_type="events/stream",
            operation_name=name,
            replay_safe=False,
            interactive=False,
        )

    async def _require_events_server(self, server_name: str, *, interactive: bool = True) -> str:
        server_name, capabilities = await self._require_server_capabilities(
            server_name, interactive=interactive
        )
        if not server_supports_mcp_events(capabilities):
            raise ValueError(f"Server '{server_name}' does not support the events extension")
        return server_name

    async def _list_resources_from_server(
        self,
        server_name: str,
        *,
        check_support: bool = True,
        cache_mode: CacheMode = "use",
    ) -> list[Any]:
        """Internal helper method to list resources from a specific server."""
        return await aggregator_resources.list_resources_from_server(
            self,
            server_name,
            check_support=check_support,
            cache_mode=cache_mode,
        )

    async def list_resources(self, server_name: str | None = None) -> dict[str, list[str]]:
        """List available resources from one or all servers."""
        return await aggregator_resources.list_resources(self, server_name=server_name, log=logger)

    async def list_resource_templates(
        self, server_name: str | None = None
    ) -> dict[str, list[ResourceTemplate]]:
        """List available resource templates from one or all servers."""
        return await aggregator_resources.list_resource_templates(
            self, server_name=server_name, log=logger
        )

    async def complete_resource_argument(
        self,
        server_name: str,
        template_uri: str,
        argument_name: str,
        value: str,
        context_args: dict[str, str] | None = None,
    ) -> Completion:
        """Request MCP completion for resource template argument values."""
        return await aggregator_resources.complete_resource_argument(
            self,
            server_name,
            template_uri,
            argument_name,
            value,
            context_args=context_args,
        )

    async def list_mcp_tools(self, server_name: str | None = None) -> dict[str, list[Tool]]:
        """List tools (original, non-namespaced names) from one or all servers, by server."""

        async def fetch(s_name: str) -> list[Tool]:
            result: ListToolsResult = await self._execute_on_server(
                server_name=s_name,
                operation_type="tools/list",
                operation_name="",
                method_name="list_tools",
                method_args={},
            )
            return result.tools

        return await aggregator_resources.collect_from_servers(
            self, server_name, feature="tools", what="tools", fetch=fetch, log=logger
        )
