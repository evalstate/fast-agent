"""Interactive MCP app integration discovery and validation helpers."""

from typing import TYPE_CHECKING, Any

from mcp import ReadResourceResult
from mcp.client import CacheMode
from mcp_types import Resource
from pydantic import AnyUrl

from fast_agent.core.logging.logger import get_logger
from fast_agent.core.logging.progress_payloads import build_progress_payload
from fast_agent.event_progress import ProgressAction
from fast_agent.mcp.app_integrations import (
    AppResourceConfig,
    AppServerConfig,
    AppToolConfig,
    expected_mime_type,
    extract_app_tool_metadata,
    integration_kind_for_mime_type,
    supported_mime_types,
)

if TYPE_CHECKING:
    from fast_agent.mcp.mcp_aggregator import MCPAggregator, NamespacedTool

logger = get_logger("fast_agent.mcp.mcp_aggregator")


async def evaluate_app_integrations_for_server(
    aggregator: "MCPAggregator",
    server_name: str,
    *,
    tools: list["NamespacedTool"] | None = None,
    cache_mode: CacheMode = "use",
    log: Any = None,
) -> tuple[str, AppServerConfig]:
    """Inspect a single server for supported interactive app resources."""
    active_logger = log if log is not None else logger
    config = AppServerConfig(server_name=server_name)
    tool_configs = _app_tool_configs_for_server(
        aggregator,
        server_name,
        config,
        tools,
        log=active_logger,
    )

    raw_resources_capability = await aggregator.server_supports_feature(server_name, "resources")
    supports_resources = bool(raw_resources_capability)
    config.supports_resources = supports_resources
    config.tools = tool_configs

    if not supports_resources:
        return server_name, config

    # Some policies check tools/list on every step (e.g. zero_ttl_policy: step).
    # That does not require rescanning unrelated app resources in the same turn.
    if cache_mode == "use" and not tool_configs:
        turn = aggregator._catalog_turn.get()
        state = aggregator._server_cache_states.get(server_name)
        previous = aggregator._app_integration_configs.get(server_name)
        if (
            turn is not None
            and state is not None
            and state.model_turn is turn
            and previous is not None
            and previous.supports_resources
            and not (previous.tools or previous.resources or previous.warnings)
        ):
            capabilities = await aggregator.get_capabilities(server_name)
            resources = capabilities.resources if capabilities is not None else None
            if resources is not None and not resources.list_changed:
                return server_name, previous

    await aggregator._collect_app_resources(
        server_name,
        config,
        tool_configs,
        cache_mode=cache_mode,
        strict=cache_mode == "refresh",
    )
    _link_app_tools_to_resources(config, tool_configs, log=active_logger)
    _warn_if_app_resources_are_unexposed(server_name, config, tool_configs, log=active_logger)
    config.tools = tool_configs
    return server_name, config


def _app_tool_configs_for_server(
    aggregator: "MCPAggregator",
    server_name: str,
    config: AppServerConfig,
    tools: list["NamespacedTool"] | None = None,
    *,
    log: Any = None,
) -> list[AppToolConfig]:
    active_logger = log if log is not None else logger
    tool_configs: list[AppToolConfig] = []
    for namespaced_tool in (
        tools if tools is not None else aggregator._server_to_tool_map.get(server_name, [])
    ):
        tool_config = _app_tool_config(namespaced_tool, config, log=active_logger)
        if tool_config is not None:
            tool_configs.append(tool_config)
    return tool_configs


def _metadata_error_tool_config(
    namespaced_tool: "NamespacedTool",
    warning: str,
) -> AppToolConfig:
    return AppToolConfig(
        tool_name=namespaced_tool.tool.name,
        namespaced_tool_name=namespaced_tool.namespaced_tool_name,
        warning=warning,
    )


def _app_tool_config(
    namespaced_tool: "NamespacedTool",
    config: AppServerConfig,
    *,
    log: Any = None,
) -> AppToolConfig | None:
    active_logger = log if log is not None else logger
    tool_meta = namespaced_tool.tool.meta or {}
    try:
        app_metadata = extract_app_tool_metadata(
            tool_meta,
            namespaced_tool_name=namespaced_tool.namespaced_tool_name,
        )
    except ValueError as exc:
        warning = str(exc)
        config.warnings.append(warning)
        active_logger.error(warning)
        return _metadata_error_tool_config(namespaced_tool, warning)

    if app_metadata is None:
        return None

    for metadata_warning in app_metadata.warnings:
        warning = f"Tool '{namespaced_tool.namespaced_tool_name}' {metadata_warning}"
        config.warnings.append(warning)
        active_logger.warning(warning)

    return AppToolConfig(
        tool_name=namespaced_tool.tool.name,
        namespaced_tool_name=namespaced_tool.namespaced_tool_name,
        resource_uri=app_metadata.resource_uri,
        kind=app_metadata.kind,
        visibility=app_metadata.visibility,
    )


async def collect_app_resources(
    aggregator: "MCPAggregator",
    server_name: str,
    config: AppServerConfig,
    tool_configs: list[AppToolConfig],
    *,
    cache_mode: CacheMode = "use",
    strict: bool = False,
    log: Any = None,
) -> None:
    active_logger = log if log is not None else logger
    active_logger.info(
        "Scanning MCP app resources",
        data=build_progress_payload(
            action=ProgressAction.READING_RESOURCE,
            server_name=server_name,
            agent_name=aggregator.agent_name,
            details="Apps",
        ),
    )
    try:
        if cache_mode == "use":
            resources = await aggregator._list_resources_from_server(
                server_name,
                check_support=False,
            )
        else:
            resources = await aggregator._list_resources_from_server(
                server_name,
                check_support=False,
                cache_mode=cache_mode,
            )
    except Exception as exc:
        config.warnings.append(f"Failed to list resources: {exc}")
        active_logger.error(
            "MCP app resource scan failed",
            data=build_progress_payload(
                action=ProgressAction.FATAL_ERROR,
                server_name=server_name,
                agent_name=aggregator.agent_name,
                details="Apps",
                extra={"error_message": str(exc)},
            ),
        )
        if strict:
            raise
        return
    active_logger.info(
        "MCP app resource scan complete",
        data=build_progress_payload(
            action=ProgressAction.RESOURCE_READ,
            server_name=server_name,
            agent_name=aggregator.agent_name,
            details="Apps",
        ),
    )

    expected_mime_by_uri = {
        str(tool.resource_uri): expected_mime_type(tool.kind)
        for tool in tool_configs
        if tool.resource_uri is not None and tool.kind is not None
    }

    for resource_entry in resources:
        uri_str, app_resource = _app_resource_candidate(
            resource_entry,
            config,
            log=active_logger,
        )
        if app_resource is None:
            continue

        config.resources.append(app_resource)
        if cache_mode == "use":
            await _read_app_resource(
                aggregator,
                server_name,
                uri_str,
                app_resource,
                config,
                expected_mime_by_uri,
                strict=strict,
            )
        else:
            await _read_app_resource(
                aggregator,
                server_name,
                uri_str,
                app_resource,
                config,
                expected_mime_by_uri,
                cache_mode=cache_mode,
                strict=strict,
            )


def _app_resource_candidate(
    resource_entry: Resource,
    config: AppServerConfig,
    *,
    log: Any = None,
) -> tuple[str, AppResourceConfig | None]:
    active_logger = log if log is not None else logger
    uri = resource_entry.uri
    if not uri:
        return "", None

    uri_str = str(uri)
    if not uri_str.startswith("ui://"):
        return uri_str, None

    try:
        uri_value = AnyUrl(uri_str)
    except Exception as exc:
        warning = f"Ignoring app resource candidate '{uri_str}': invalid URI ({exc})"
        config.warnings.append(warning)
        active_logger.debug(warning)
        return uri_str, None

    entry_meta = getattr(resource_entry, "meta", None)
    return uri_str, AppResourceConfig(
        uri=uri_value,
        meta=dict(entry_meta) if isinstance(entry_meta, dict) else {},
    )


async def _read_app_resource(
    aggregator: "MCPAggregator",
    server_name: str,
    uri_str: str,
    app_resource: AppResourceConfig,
    config: AppServerConfig,
    expected_mime_by_uri: dict[str, str],
    *,
    cache_mode: CacheMode = "use",
    strict: bool = False,
) -> None:
    try:
        if cache_mode == "use":
            read_result = await aggregator._get_resource_from_server(server_name, uri_str)
        else:
            read_result = await aggregator._get_resource_from_server(
                server_name,
                uri_str,
                cache_mode=cache_mode,
            )
    except Exception as exc:
        warning = f"Failed to read resource '{uri_str}': {exc}"
        app_resource.warning = warning
        config.warnings.append(warning)
        if strict:
            raise
        return

    _apply_app_resource_contents(app_resource, read_result)
    if not app_resource.is_valid:
        _warn_invalid_app_resource(
            uri_str,
            app_resource,
            config,
            expected_mime_by_uri,
        )


def _apply_app_resource_contents(
    app_resource: AppResourceConfig,
    read_result: ReadResourceResult,
) -> None:
    seen_mime_types: list[str] = []
    for content in read_result.contents:
        mime_type = content.mime_type
        if mime_type:
            seen_mime_types.append(mime_type)
        if kind := integration_kind_for_mime_type(mime_type):
            app_resource.mime_type = mime_type
            app_resource.kind = kind

        content_meta = getattr(content, "meta", None)
        if isinstance(content_meta, dict):
            app_resource.meta.update(content_meta)

    if app_resource.mime_type is None and seen_mime_types:
        app_resource.mime_type = seen_mime_types[0]


def _warn_invalid_app_resource(
    uri_str: str,
    app_resource: AppResourceConfig,
    config: AppServerConfig,
    expected_mime_by_uri: dict[str, str],
) -> None:
    observed_type = app_resource.mime_type or "unknown MIME type"
    expected_mime = expected_mime_by_uri.get(uri_str)
    openai_mime_type, mcp_apps_mime_type = supported_mime_types()
    expected_label = (
        f"'{expected_mime}'" if expected_mime else f"'{openai_mime_type}' or '{mcp_apps_mime_type}'"
    )
    warning = f"served as '{observed_type}' instead of {expected_label}"
    app_resource.warning = warning
    config.warnings.append(f"{uri_str}: {warning}")


def _link_app_tools_to_resources(
    config: AppServerConfig,
    tool_configs: list[AppToolConfig],
    *,
    log: Any = None,
) -> None:
    active_logger = log if log is not None else logger
    resource_lookup = {str(resource.uri): resource for resource in config.resources}
    for tool_config in tool_configs:
        if tool_config.resource_uri is None:
            continue

        resource_match = resource_lookup.get(str(tool_config.resource_uri))
        if not resource_match:
            _warn_missing_app_resource(tool_config, config, log=active_logger)
            continue

        _apply_app_tool_resource_match(tool_config, resource_match, config, log=active_logger)


def _warn_missing_app_resource(
    tool_config: AppToolConfig,
    config: AppServerConfig,
    *,
    log: Any = None,
) -> None:
    active_logger = log if log is not None else logger
    resource_label = tool_config.kind.display_name if tool_config.kind else "App integration"
    warning = (
        f"Tool '{tool_config.namespaced_tool_name}' references missing "
        f"{resource_label} resource '{tool_config.resource_uri}'"
    )
    tool_config.warning = warning
    config.warnings.append(warning)
    active_logger.error(warning)


def _apply_app_tool_resource_match(
    tool_config: AppToolConfig,
    resource_match: AppResourceConfig,
    config: AppServerConfig,
    *,
    log: Any = None,
) -> None:
    active_logger = log if log is not None else logger
    if tool_config.kind is None:
        return
    required_mime_type = expected_mime_type(tool_config.kind)
    if resource_match.kind is tool_config.kind:
        tool_config.linked_resource_uri = resource_match.uri

    if tool_config.is_valid:
        return

    warning = (
        f"Tool '{tool_config.namespaced_tool_name}' references resource "
        f"'{resource_match.uri}' served as '{resource_match.mime_type or 'unknown'}' "
        f"instead of '{required_mime_type}'"
    )
    tool_config.warning = warning
    config.warnings.append(warning)
    active_logger.warning(warning)


def _warn_if_app_resources_are_unexposed(
    server_name: str,
    config: AppServerConfig,
    tool_configs: list[AppToolConfig],
    *,
    log: Any = None,
) -> None:
    active_logger = log if log is not None else logger
    valid_tool_count = sum(1 for tool in tool_configs if tool.is_valid)
    if config.enabled and valid_tool_count == 0:
        warning = f"App resources detected on server '{server_name}' but no tools expose them"
        config.warnings.append(warning)
        active_logger.warning(warning)
