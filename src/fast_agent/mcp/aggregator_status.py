"""Status, diagnostics, and server-instruction helpers for MCPAggregator."""

from collections import Counter
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from mcp_types import ServerCapabilities
from pydantic import BaseModel, ConfigDict, Field

from fast_agent.config import MCPServerSettings
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.app_integrations import AppServerConfig
from fast_agent.mcp.definition_tags import ServerToolCacheState
from fast_agent.mcp.events_extension import server_supports_mcp_events
from fast_agent.mcp.events_subscriptions import EventServerSnapshot
from fast_agent.mcp.mcp_connection_manager import ServerConnection
from fast_agent.mcp.server_lifecycle import ServerInventory, StartupFailure
from fast_agent.mcp.tasks_extension import server_supports_tasks
from fast_agent.mcp.tasks_manager import TaskServerSnapshot
from fast_agent.mcp.transport_tracking import TransportSnapshot
from fast_agent.skills.mcp_registry import server_supports_mcp_skills

if TYPE_CHECKING:
    from fast_agent.mcp.mcp_aggregator import MCPAggregator

logger = get_logger("fast_agent.mcp.mcp_aggregator")


@dataclass
class ServerStats:
    call_counts: Counter = field(default_factory=Counter)
    last_call_at: datetime | None = None
    last_error_at: datetime | None = None
    reconnect_count: int = 0

    def record(self, operation_type: str, success: bool) -> None:
        self.call_counts[operation_type] += 1
        now = datetime.now(timezone.utc)
        self.last_call_at = now
        if not success:
            self.last_error_at = now

    def record_reconnect(self) -> None:
        """Record a successful reconnection."""
        self.reconnect_count += 1


@dataclass(frozen=True, slots=True)
class ToolCacheSnapshot:
    """Local diagnostics only: no raw tags, tool names or turn identity."""

    policy: str
    ttl_ms: int | None
    scope: str | None
    fetched_at: float | None
    expires_at: float | None
    invalidated: bool
    partial: bool
    tool_count: int
    tagged_tools: int
    model_reuses: int
    refreshes: int
    last_decision: str | None
    tagged_calls: int
    stale_rejections: int
    stale_signals: int
    persisted: bool | None = None

    @classmethod
    def from_state(
        cls, state: ServerToolCacheState, *, persisted: bool | None = None
    ) -> "ToolCacheSnapshot":
        return cls(
            policy=state.policy_label,
            ttl_ms=state.ttl_ms,
            scope=state.cache_scope,
            fetched_at=state.fetched_at,
            expires_at=state.expires_at,
            invalidated=state.invalidated,
            partial=state.is_partial,
            tool_count=state.tool_count,
            tagged_tools=len(state.tool_tags),
            model_reuses=state.model_reuses,
            refreshes=state.refreshes,
            last_decision=state.last_decision,
            tagged_calls=state.tagged_calls,
            stale_rejections=state.stale_rejections,
            stale_signals=state.stale_signals,
            persisted=persisted,
        )


class ServerStatus(BaseModel):
    server_name: str
    # Retain the registry identity when presenting a display-keyed status map.
    server_key: str | None = Field(default=None, exclude=True)
    protocol_mode: Literal["auto", "modern", "legacy"] = "auto"
    implementation_name: str | None = None
    implementation_version: str | None = None
    protocol_version: str | None = None
    protocol_era: str | None = None
    supported_protocol_versions: tuple[str, ...] = ()
    negotiation: str | None = None
    server_capabilities: ServerCapabilities | None = None
    client_capabilities: Mapping[str, Any] | None = None
    client_info_name: str | None = None
    client_info_version: str | None = None
    transport: str | None = None
    endpoint: str | None = None
    auth_mode: str | None = None
    is_connected: bool | None = None
    last_call_at: datetime | None = None
    last_error_at: datetime | None = None
    staleness_seconds: float | None = None
    call_counts: dict[str, int] = Field(default_factory=dict)
    error_message: str | None = None
    startup_failure: StartupFailure | None = None
    instructions_available: bool | None = None
    instructions_enabled: bool | None = None
    instructions_included: bool | None = None
    roots_configured: bool | None = None
    roots_count: int | None = None
    elicitation_mode: str | None = None
    sampling_mode: str | None = None
    spoofing_enabled: bool | None = None
    session_id: str | None = None
    subscription_state: str | None = None
    transport_channels: TransportSnapshot | None = None
    app_integration_config: AppServerConfig | None = None
    tools_count: int | None = None
    tool_cache_mode: str | None = None
    tool_cache: ToolCacheSnapshot | None = None
    prompts_count: int | None = None
    skills_count: int | None = None
    skills_policy: str | None = None
    mcp_skills_enabled: bool | None = None
    mcp_events_enabled: bool | None = None
    mcp_events_subscriptions: EventServerSnapshot | None = None
    mcp_tasks_enabled: bool | None = None
    mcp_tasks_summary: TaskServerSnapshot | None = None
    reconnect_count: int = 0
    ping_interval_seconds: int | None = None
    ping_max_missed: int | None = None
    ping_ok_count: int | None = None
    ping_fail_count: int | None = None
    ping_consecutive_failures: int | None = None
    ping_last_ok_at: datetime | None = None
    ping_last_fail_at: datetime | None = None
    ping_last_error: str | None = None
    ping_activity_buckets: list[str] | None = None
    ping_activity_bucket_seconds: int | None = None
    ping_activity_bucket_count: int | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Discovery also caches empty lists for unsupported capabilities. A non-empty
    # catalogue is useful evidence when the capability snapshot is unavailable.
    @property
    def has_tools(self) -> bool:
        count = self.tools_count
        if count is None and self.tool_cache is not None:
            count = self.tool_cache.tool_count
        return bool(count) or (
            self.server_capabilities is not None and self.server_capabilities.tools is not None
        )

    @property
    def has_prompts(self) -> bool:
        return bool(self.prompts_count) or (
            self.server_capabilities is not None and self.server_capabilities.prompts is not None
        )

    @property
    def operation_count(self) -> int:
        """Aggregator operations, including discovery and SDK cache hits."""
        return sum(self.call_counts.values())

    @property
    def tool_call_count(self) -> int:
        return self.call_counts.get("tools/call", 0)

    @property
    def discovery_count(self) -> int:
        """Connection negotiation and catalogue listings, not tool invocations."""
        return sum(
            count
            for method, count in self.call_counts.items()
            if method in {"initialize", "discover"} or method.endswith("/list")
        )


async def notify_stdio_transport_activity(
    aggregator: "MCPAggregator",
    server_name: str,
    operation_type: str,
    success: bool,
    *,
    log: Any = None,
) -> None:
    """Notify transport metrics of activity for stdio servers to create activity timeline."""
    active_logger = log if log is not None else logger
    if not aggregator._persistent_connection_manager:
        return

    try:
        server_conn = aggregator._persistent_connection_manager.running_servers.get(server_name)
        if not server_conn:
            return

        server_config = server_conn.server_config
        if server_config.transport != "stdio":
            return

        transport_metrics = server_conn.transport_metrics
        if transport_metrics:
            from fast_agent.mcp.transport_tracking import ChannelEvent

            event = ChannelEvent(
                channel="stdio",
                event_type="message",
                detail=f"{operation_type} ({'success' if success else 'error'})",
            )
            transport_metrics.record_event(event)
    except Exception:
        active_logger.debug(
            f"Failed to notify stdio transport activity for {server_name}", exc_info=True
        )


async def get_server_instructions(
    aggregator: "MCPAggregator",
    *,
    log: Any = None,
) -> dict[str, tuple[str | None, list[str]]]:
    """Get instructions from currently-connected servers along with their tool names."""
    active_logger = log if log is not None else logger
    instructions: dict[str, tuple[str | None, list[str]]] = {}

    if not aggregator.connection_persistence:
        return instructions

    manager = aggregator._persistent_connection_manager
    if manager is None:
        return instructions

    running_servers = manager.running_servers
    for server_name in aggregator.server_names:
        server_conn = running_servers.get(server_name)
        if not server_conn:
            continue

        try:
            if not server_conn.is_healthy():
                continue
        except Exception:
            continue

        tool_names = [
            namespaced_tool.tool.name
            for _, namespaced_tool in aggregator._namespaced_tool_map.items()
            if namespaced_tool.server_name == server_name
        ]

        try:
            instructions[aggregator.server_display_name(server_name)] = (
                server_conn.server_instructions,
                tool_names,
            )
        except Exception as e:
            active_logger.debug(f"Failed to get instructions from server {server_name}: {e}")

    return instructions


def visible_server_status(
    statuses: Mapping[str, ServerStatus], inventory: ServerInventory
) -> dict[str, ServerStatus]:
    """Use the same labels as commands even if the snapshot omits cold clients."""
    return {
        inventory.label(key): status.model_copy(
            update={"server_name": inventory.label(key), "server_key": key}
        )
        for key, status in statuses.items()
    }


def _failed_statuses(
    aggregator: "MCPAggregator", inventory: ServerInventory
) -> dict[str, ServerStatus]:
    """Failed targets have no live session. Inspection never probes or retries them."""
    statuses: dict[str, ServerStatus] = {}
    for server in inventory.servers:
        if (failure := server.failure) is None:
            continue
        config = aggregator._server_config(server.key)
        statuses[server.key] = ServerStatus(
            server_name=server.name,
            server_key=server.key,
            transport=config.transport if config else None,
            protocol_mode=config.protocol_mode if config else "auto",
            is_connected=False,
            last_error_at=failure.occurred_at,
            error_message=failure.summary,
            startup_failure=failure,
        )
    return statuses


def cached_server_status(aggregator: "MCPAggregator") -> dict[str, ServerStatus]:
    """Snapshot local attachment health without loading servers or timelines."""
    now = datetime.now(timezone.utc)
    manager = aggregator._persistent_connection_manager
    statuses: dict[str, ServerStatus] = {}
    for key in aggregator.attached_server_keys:
        status = server_status_from_stats(aggregator, key, now, include_disk=False)
        conn = manager.running_servers.get(key) if manager is not None else None
        if conn is not None:
            apply_connection_health(status, conn)
            config = conn.server_config
        else:
            if aggregator.connection_persistence:
                status.is_connected = False
            config = server_config_for_status(aggregator, key)
        if config is not None:
            status.transport = config.transport
            status.server_name = config.name or key
        statuses[key] = status
    inventory = aggregator.mcp_server_inventory()
    statuses.update(_failed_statuses(aggregator, inventory))
    return visible_server_status(statuses, inventory)


async def collect_server_status(
    aggregator: "MCPAggregator",
    *,
    initialize: bool = True,
    log: Any = None,
) -> dict[str, ServerStatus]:
    """Return aggregated status information for each configured server."""
    active_logger = log if log is not None else logger
    if initialize and not aggregator.initialized:
        await aggregator.load_servers()

    now = datetime.now(timezone.utc)
    status_map: dict[str, ServerStatus] = {}

    for server_name in aggregator.server_names:
        status = server_status_from_stats(aggregator, server_name, now, include_disk=True)
        server_cfg, server_conn = await collect_persistent_server_status(
            aggregator,
            server_name,
            status,
            log=active_logger,
        )
        if server_cfg is None:
            server_cfg = server_config_for_status(aggregator, server_name)

        apply_config_status(aggregator, status, server_cfg, server_conn)
        if status.server_capabilities is None:
            status.server_capabilities = await aggregator._capabilities_for_status(server_name)
        status.mcp_skills_enabled = server_supports_mcp_skills(status.server_capabilities)
        status.mcp_events_enabled = server_supports_mcp_events(status.server_capabilities)
        status.mcp_events_subscriptions = aggregator.event_server_snapshot(server_name)
        status.mcp_tasks_enabled = server_supports_tasks(status.server_capabilities)
        status.mcp_tasks_summary = aggregator.task_server_snapshot(server_name)
        status_map[server_name] = status

    status_map.update(_failed_statuses(aggregator, aggregator.mcp_server_inventory()))
    return status_map


async def capabilities_for_status(
    aggregator: "MCPAggregator",
    server_name: str,
) -> ServerCapabilities | None:
    async with aggregator._capabilities_cache_lock:
        cached = aggregator._capabilities_cache.get(server_name)
    if cached is not None:
        return cached

    manager = aggregator._persistent_connection_manager
    if aggregator.connection_persistence and manager is not None:
        with suppress(Exception):
            async with manager._lock:
                server_conn = manager.running_servers.get(server_name)
            return server_conn.server_capabilities if server_conn else None
    return None


def server_status_from_stats(
    aggregator: "MCPAggregator",
    server_name: str,
    now: datetime,
    *,
    include_disk: bool,
) -> ServerStatus:
    stats = aggregator._server_stats.get(server_name)
    last_call = stats.last_call_at if stats else None

    tool_map = getattr(aggregator, "_server_to_tool_map", None)
    cache_map = getattr(aggregator, "_server_cache_states", None)
    cache_state = cache_map.get(server_name) if isinstance(cache_map, Mapping) else None
    tools_count: int | None = None
    if isinstance(tool_map, Mapping) and server_name in tool_map:
        tools_count = len(tool_map[server_name])
    elif cache_state is not None:
        tools_count = cache_state.tool_count

    prompt_map = getattr(aggregator, "_prompt_cache", None)
    prompts_count = (
        len(prompt_map[server_name])
        if isinstance(prompt_map, Mapping) and server_name in prompt_map
        else None
    )

    skill_regs = getattr(aggregator, "_mcp_skill_registries", None)
    skill_reg = skill_regs.get(server_name) if isinstance(skill_regs, Mapping) else None
    skills_count = (
        len(skill_reg.skills)
        if skill_reg is not None and not getattr(skill_reg, "list_failed", False)
        else None
    )

    return ServerStatus(
        server_name=server_name,
        last_call_at=last_call,
        last_error_at=stats.last_error_at if stats else None,
        staleness_seconds=(now - last_call).total_seconds() if last_call else None,
        call_counts=dict(stats.call_counts) if stats else {},
        reconnect_count=stats.reconnect_count if stats else 0,
        app_integration_config=aggregator._app_integration_configs.get(server_name),
        tools_count=tools_count,
        tool_cache_mode=cache_state.mode if cache_state is not None else None,
        tool_cache=(
            ToolCacheSnapshot.from_state(
                cache_state,
                persisted=aggregator._has_persisted_tools(server_name) if include_disk else None,
            )
            if cache_state is not None
            else None
        ),
        prompts_count=prompts_count,
        skills_count=skills_count,
    )


async def collect_persistent_server_status(
    aggregator: "MCPAggregator",
    server_name: str,
    status: ServerStatus,
    *,
    log: Any = None,
) -> tuple[MCPServerSettings | None, ServerConnection | None]:
    active_logger = log if log is not None else logger
    manager = aggregator._persistent_connection_manager
    if not aggregator.connection_persistence or manager is None:
        return None, None

    server_conn: ServerConnection | None = None
    server_cfg: MCPServerSettings | None = None
    try:
        async with manager._lock:
            server_conn = manager.running_servers.get(server_name)
        if server_conn is None:
            status.is_connected = False
            return None, None

        server_cfg = server_conn.server_config
        apply_connection_status(status, server_conn, log=active_logger)
    except Exception as exc:
        active_logger.debug(
            f"Failed to collect status for server '{server_name}'",
            data={"error": str(exc)},
        )
    return server_cfg, server_conn


def apply_connection_health(status: ServerStatus, server_conn: ServerConnection) -> None:
    if server_conn._initialized_event.is_set():
        status.is_connected = server_conn.is_healthy()
    else:
        status.is_connected = False
        status.error_message = status.error_message or "initializing..."

    status.error_message = status.error_message or server_conn._error_message


def apply_connection_status(
    status: ServerStatus,
    server_conn: ServerConnection,
    *,
    log: Any = None,
) -> None:
    implementation = server_conn.server_implementation
    if implementation is not None:
        status.implementation_name = implementation.name
        status.implementation_version = implementation.version
    status.protocol_version = server_conn.protocol_version
    status.protocol_era = server_conn.protocol_era
    status.supported_protocol_versions = server_conn.supported_protocol_versions
    status.negotiation = server_conn.negotiation

    status.server_capabilities = server_conn.server_capabilities
    status.mcp_skills_enabled = server_supports_mcp_skills(server_conn.server_capabilities)
    status.mcp_events_enabled = server_supports_mcp_events(server_conn.server_capabilities)
    status.mcp_tasks_enabled = server_supports_tasks(server_conn.server_capabilities)
    client_info = server_conn._callback_runtime.client_info
    status.client_info_name = client_info.name
    status.client_info_version = client_info.version

    apply_connection_health(status, server_conn)
    status.instructions_available = server_conn.server_instructions_available
    status.instructions_enabled = server_conn.server_instructions_enabled
    status.instructions_included = bool(server_conn.server_instructions)
    status.subscription_state = server_conn.subscription_state

    apply_ping_status(status, server_conn)
    apply_session_status(status, server_conn)
    apply_transport_status(status, server_conn, log=log)


def apply_ping_status(status: ServerStatus, server_conn: ServerConnection) -> None:
    server_cfg = server_conn.server_config
    status.ping_interval_seconds = server_cfg.ping_interval_seconds
    status.ping_max_missed = server_cfg.max_missed_pings
    status.ping_ok_count = server_conn._ping_ok_count
    status.ping_fail_count = server_conn._ping_fail_count
    status.ping_consecutive_failures = server_conn._ping_consecutive_failures
    status.ping_last_ok_at = server_conn._ping_last_ok_at
    status.ping_last_fail_at = server_conn._ping_last_fail_at
    status.ping_last_error = server_conn._ping_last_error


def apply_session_status(
    status: ServerStatus,
    server_conn: ServerConnection,
) -> None:
    status.elicitation_mode = server_conn._callback_runtime.effective_elicitation_mode
    status.session_id = server_conn.session_id


def _latest_transport_message_at(snapshot: TransportSnapshot | None) -> datetime | None:
    if snapshot is None:
        return None
    channels = (
        snapshot.post,
        snapshot.post_sse,
        snapshot.post_json,
        snapshot.listen,
        snapshot.get,
        snapshot.resumption,
        snapshot.stdio,
    )
    timestamps: list[datetime] = []
    for channel in channels:
        if channel is None or channel.last_message_at is None:
            continue
        ts = channel.last_message_at
        timestamps.append(ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc))
    return max(timestamps) if timestamps else None


def apply_transport_status(
    status: ServerStatus,
    server_conn: ServerConnection,
    *,
    log: Any = None,
) -> None:
    transport_snapshot = transport_snapshot_for_status(server_conn, log=log)
    status.transport_channels = transport_snapshot

    latest_channel_at = _latest_transport_message_at(transport_snapshot)
    if latest_channel_at is not None:
        existing_call_at = status.last_call_at
        if existing_call_at is not None and existing_call_at.tzinfo is None:
            existing_call_at = existing_call_at.replace(tzinfo=timezone.utc)
        if existing_call_at is None or latest_channel_at > existing_call_at:
            status.last_call_at = latest_channel_at
            status.staleness_seconds = max(
                0.0, (datetime.now(timezone.utc) - latest_channel_at).total_seconds()
            )

    bucket_seconds = (
        transport_snapshot.activity_bucket_seconds
        if transport_snapshot and transport_snapshot.activity_bucket_seconds
        else 30
    )
    bucket_count = (
        transport_snapshot.activity_bucket_count
        if transport_snapshot and transport_snapshot.activity_bucket_count
        else 20
    )
    status.ping_activity_buckets = server_conn.build_ping_activity_buckets(
        bucket_seconds,
        bucket_count,
    )
    status.ping_activity_bucket_seconds = bucket_seconds
    status.ping_activity_bucket_count = bucket_count


def transport_snapshot_for_status(
    server_conn: ServerConnection,
    *,
    log: Any = None,
) -> TransportSnapshot | None:
    active_logger = log if log is not None else logger
    metrics = server_conn.transport_metrics
    if metrics is None:
        return None
    try:
        return metrics.snapshot()
    except Exception:
        active_logger.debug(
            f"Failed to snapshot transport metrics for server '{server_conn.server_name}'",
            exc_info=True,
        )
        return None


def server_config_for_status(
    aggregator: "MCPAggregator",
    server_name: str,
) -> MCPServerSettings | None:
    return aggregator._server_config(server_name)


def apply_config_status(
    aggregator: "MCPAggregator",
    status: ServerStatus,
    server_cfg: MCPServerSettings | None,
    server_conn: ServerConnection | None,
) -> None:
    del server_conn
    if server_cfg is None:
        status.sampling_mode = status.sampling_mode or auto_sampling_mode(aggregator)
        return

    if status.instructions_enabled is None:
        status.instructions_enabled = server_cfg.include_instructions
    status.protocol_mode = server_cfg.protocol_mode
    roots = server_cfg.roots
    status.roots_configured = bool(roots)
    status.roots_count = len(roots) if roots else 0
    status.transport = server_cfg.transport or status.transport
    elicitation = server_cfg.elicitation
    if elicitation:
        status.elicitation_mode = elicitation.mode
    status.ping_interval_seconds = status.ping_interval_seconds or server_cfg.ping_interval_seconds
    status.ping_max_missed = status.ping_max_missed or server_cfg.max_missed_pings
    status.spoofing_enabled = server_cfg.implementation is not None
    if status.implementation_name is None and server_cfg.implementation is not None:
        status.implementation_name = server_cfg.implementation.name
        status.implementation_version = server_cfg.implementation.version
    apply_config_session_id(status, server_cfg)
    status.sampling_mode = (
        "configured" if server_cfg.sampling is not None else auto_sampling_mode(aggregator)
    )
    if server_cfg.skills is False:
        status.skills_policy = "disabled"
    elif server_cfg.skills == "static_only":
        status.skills_policy = "static_only"

    if status.endpoint is None:
        if server_cfg.url:
            with suppress(ValueError):
                parsed = urlsplit(server_cfg.url.strip())
                if parsed.scheme and parsed.hostname:
                    port_sfx = f":{parsed.port}" if parsed.port else ""
                    status.endpoint = f"{parsed.scheme}://{parsed.hostname}{port_sfx}{parsed.path}"
        elif server_cfg.command:
            first_arg = ""
            if server_cfg.args:
                cand = server_cfg.args[0].strip()
                if (
                    cand
                    and "=" not in cand
                    and not cand.startswith(("--token", "--key", "--secret"))
                ):
                    first_arg = f" {cand}"
            status.endpoint = f"{server_cfg.command}{first_arg}"

    if status.auth_mode is None:
        if server_cfg.auth is not None and server_cfg.auth.oauth:
            status.auth_mode = "oauth · hf" if server_cfg.auth.forward == "huggingface" else "oauth"
        elif server_cfg.access_token:
            status.auth_mode = "bearer"
        elif server_cfg.headers and any(k.lower() == "authorization" for k in server_cfg.headers):
            status.auth_mode = "header"


def apply_config_session_id(
    status: ServerStatus,
    server_cfg: MCPServerSettings,
) -> None:
    if status.session_id is not None:
        return
    if server_cfg.transport == "stdio":
        status.session_id = "local"


def auto_sampling_mode(aggregator: "MCPAggregator") -> Literal["auto", "off"]:
    auto_sampling = True
    if (
        aggregator.context
        and aggregator.context.config is not None
        and aggregator.context.config.mcp is not None
    ):
        auto_sampling = aggregator.context.config.mcp.client.auto_sampling
    return "auto" if auto_sampling else "off"
