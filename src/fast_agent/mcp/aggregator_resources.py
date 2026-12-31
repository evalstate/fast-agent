"""Resource, directory, skills-extension, and completion helpers for MCPAggregator."""

from typing import TYPE_CHECKING, Any, Literal, TypeVar

from mcp import ReadResourceResult
from mcp.client import CacheMode
from mcp_types import (
    CompleteResult,
    Completion,
    ListResourcesResult,
    ListResourceTemplatesResult,
    Resource,
    ResourceTemplate,
    ResourceTemplateReference,
)
from pydantic import AnyUrl

from fast_agent.core.logging.logger import get_logger
from fast_agent.core.logging.progress_payloads import build_progress_payload
from fast_agent.event_progress import ProgressAction
from fast_agent.mcp.skills_extension import (
    GetSkillResult,
    ListSkillsResult,
    ReadResourceDirectoryResult,
)
from fast_agent.skills.mcp_registry import (
    server_supports_directory_read,
    server_supports_mcp_skills,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from fast_agent.mcp.mcp_aggregator import MCPAggregator

logger = get_logger("fast_agent.mcp.mcp_aggregator")

T = TypeVar("T")


def canonical_resource_uri(uri: str) -> str:
    """The URI form sent in resources/read (scheme/host case, dot segments, backslashes)."""
    return str(AnyUrl(uri))


async def get_resource(
    aggregator: "MCPAggregator",
    resource_uri: str,
    server_name: str | None = None,
    *,
    cache_mode: CacheMode = "use",
) -> ReadResourceResult:
    """Get a resource directly from an MCP server by URI."""
    if not aggregator.initialized:
        await aggregator.load_servers()

    if server_name is not None:
        server_name = aggregator._resolve_server_key(server_name)
        if server_name not in aggregator.server_names:
            raise ValueError(f"Server '{server_name}' not found")

        return await aggregator._get_resource_from_server(
            server_name,
            resource_uri,
            cache_mode=cache_mode,
        )

    if not aggregator.server_names:
        raise ValueError("No servers available to get resource from")

    for s_name in aggregator.server_names:
        try:
            return await aggregator._get_resource_from_server(
                s_name,
                resource_uri,
                cache_mode=cache_mode,
            )
        except Exception:
            continue

    raise ValueError(f"Resource '{resource_uri}' not found on any server")


async def execute_resource_read(
    aggregator: "MCPAggregator",
    server_name: str,
    *,
    uri: str,
    operation_type: str,
    method_name: str,
    noun: str,
    extra_args: dict[str, Any] | None = None,
    cache_mode: CacheMode | None = None,
    log: Any = None,
) -> Any:
    """Shared implementation behind ``get_resource`` and ``read_directory``."""
    active_logger = log if log is not None else logger
    if not await aggregator.server_supports_feature(server_name, "resources"):
        raise ValueError(f"Server '{server_name}' does not support resources")

    active_logger.info(
        "Requesting resource",
        data=build_progress_payload(
            action=ProgressAction.READING_RESOURCE,
            server_name=server_name,
            agent_name=aggregator.agent_name,
            details=uri,
            extra={"resource_uri": uri},
        ),
    )

    try:
        uri_value = canonical_resource_uri(uri)
    except Exception as e:
        raise ValueError(f"Invalid {noun.lower()} URI: {uri}. Error: {e}") from e

    method_args: dict[str, Any] = {"uri": uri_value}
    if extra_args:
        method_args.update(extra_args)
    if cache_mode is not None and method_name == "read_resource":
        method_args["cache_mode"] = cache_mode

    try:
        result = await aggregator._execute_on_server(
            server_name=server_name,
            operation_type=operation_type,
            operation_name=uri,
            method_name=method_name,
            method_args=method_args,
        )
    except Exception as exc:
        active_logger.error(
            f"{noun} read failed",
            data=build_progress_payload(
                action=ProgressAction.FATAL_ERROR,
                server_name=server_name,
                agent_name=aggregator.agent_name,
                details=uri,
                extra={
                    "resource_uri": uri,
                    "error_message": str(exc),
                },
            ),
        )
        raise

    if result is None:
        error = ValueError(f"{noun} '{uri}' not found on server '{server_name}'")
        active_logger.error(
            f"{noun} read failed",
            data=build_progress_payload(
                action=ProgressAction.FATAL_ERROR,
                server_name=server_name,
                agent_name=aggregator.agent_name,
                details=uri,
                extra={
                    "resource_uri": uri,
                    "error_message": str(error),
                },
            ),
        )
        raise error

    active_logger.info(
        f"{noun} read complete",
        data=build_progress_payload(
            action=ProgressAction.RESOURCE_READ,
            server_name=server_name,
            agent_name=aggregator.agent_name,
            details=uri,
            extra={
                "resource_uri": uri,
                "success": True,
            },
        ),
    )

    return result


async def get_resource_from_server(
    aggregator: "MCPAggregator",
    server_name: str,
    resource_uri: str,
    *,
    cache_mode: CacheMode = "use",
) -> ReadResourceResult:
    """Internal helper to get a resource from a specific server."""
    return await aggregator._execute_resource_read(
        server_name,
        uri=resource_uri,
        operation_type="resources/read",
        method_name="read_resource",
        noun="Resource",
        cache_mode=cache_mode if cache_mode != "use" else None,
    )


async def read_directory(
    aggregator: "MCPAggregator",
    uri: str,
    *,
    server_name: str | None = None,
    cursor: str | None = None,
) -> ReadResourceDirectoryResult:
    """List the direct children of a directory resource via SEP-2640."""
    if not aggregator.initialized:
        await aggregator.load_servers()

    if server_name is None:
        raise ValueError("read_directory requires an explicit server_name")
    server_name = aggregator._resolve_server_key(server_name)
    if server_name not in aggregator.server_names:
        raise ValueError(f"Server '{server_name}' not found")
    if not server_supports_directory_read(await aggregator.get_capabilities(server_name)):
        raise ValueError(f"Server '{server_name}' does not support directoryRead")
    return await read_directory_from_server(aggregator, server_name, uri, cursor=cursor)


async def read_directory_from_server(
    aggregator: "MCPAggregator",
    server_name: str,
    uri: str,
    *,
    cursor: str | None = None,
) -> ReadResourceDirectoryResult:
    """Internal helper to call ``resources/directory/read`` on a server."""
    return await aggregator._execute_resource_read(
        server_name,
        uri=uri,
        operation_type="resources/directory/read",
        method_name="read_directory",
        noun="Directory",
        extra_args={"cursor": cursor} if cursor is not None else None,
    )


async def _require_skills_server(aggregator: "MCPAggregator", server_name: str) -> str:
    if not aggregator.initialized:
        await aggregator.load_servers()

    server_name = aggregator._resolve_server_key(server_name)
    if server_name not in aggregator.server_names:
        raise ValueError(f"Server '{server_name}' not found")
    capabilities = await aggregator.get_capabilities(server_name)
    if capabilities is None:
        raise ValueError(f"Server '{server_name}' is unavailable")
    if not server_supports_mcp_skills(capabilities):
        raise ValueError(f"Server '{server_name}' does not support the skills extension")
    if not await aggregator.server_supports_feature(server_name, "resources"):
        raise ValueError(f"Server '{server_name}' does not support resources")
    return server_name


async def list_skills(
    aggregator: "MCPAggregator",
    server_name: str,
    cursor: str | None = None,
    *,
    cache_mode: CacheMode = "use",
) -> ListSkillsResult:
    """List skills from one server via the SEP-2640 extension."""
    server_name = await _require_skills_server(aggregator, server_name)
    return await list_skills_from_server(
        aggregator,
        server_name,
        cursor=cursor,
        cache_mode=cache_mode,
    )


async def list_skills_from_server(
    aggregator: "MCPAggregator",
    server_name: str,
    *,
    cursor: str | None = None,
    cache_mode: CacheMode = "use",
) -> ListSkillsResult:
    """Internal helper to call ``skills/list`` on a server."""
    del cache_mode  # skills/list bypasses SDK response caching via Client.request
    method_args = {"cursor": cursor} if cursor is not None else None
    return await aggregator._execute_on_server(
        server_name=server_name,
        operation_type="skills/list",
        operation_name="",
        method_name="list_skills",
        method_args=method_args,
    )


async def get_skill(
    aggregator: "MCPAggregator",
    uri: str,
    server_name: str,
    *,
    cache_mode: CacheMode = "use",
) -> GetSkillResult:
    """Get one skill entry from a specific server via SEP-2640."""
    server_name = await _require_skills_server(aggregator, server_name)
    return await get_skill_from_server(aggregator, server_name, uri, cache_mode=cache_mode)


async def get_skill_from_server(
    aggregator: "MCPAggregator",
    server_name: str,
    uri: str,
    *,
    cache_mode: CacheMode = "use",
) -> GetSkillResult:
    """Internal helper to call ``skills/get`` on a server."""
    del cache_mode  # skills/get bypasses SDK response caching via Client.request
    return await aggregator._execute_on_server(
        server_name=server_name,
        operation_type="skills/get",
        operation_name=uri,
        method_name="get_skill",
        method_args={"uri": uri},
    )


async def list_resources_from_server(
    aggregator: "MCPAggregator",
    server_name: str,
    *,
    check_support: bool = True,
    cache_mode: CacheMode = "use",
) -> list[Any]:
    """Internal helper to list resources from a specific server."""
    if check_support and not await aggregator.server_supports_feature(server_name, "resources"):
        return []

    result: ListResourcesResult = await aggregator._execute_on_server(
        server_name=server_name,
        operation_type="resources/list",
        operation_name="",
        method_name="list_resources",
        method_args={"cache_mode": cache_mode} if cache_mode != "use" else {},
    )

    return result.resources


async def list_resource_templates_from_server(
    aggregator: "MCPAggregator",
    server_name: str,
    *,
    check_support: bool = True,
) -> list[ResourceTemplate]:
    """Internal helper to list resource templates from a specific server."""
    if check_support and not await aggregator.server_supports_feature(server_name, "resources"):
        return []

    result: ListResourceTemplatesResult = await aggregator._execute_on_server(
        server_name=server_name,
        operation_type="resources/templates/list",
        operation_name="",
        method_name="list_resource_templates",
        method_args={},
        error_factory=lambda _: ListResourceTemplatesResult(resource_templates=[]),
    )

    return result.resource_templates


async def collect_from_servers(
    aggregator: "MCPAggregator",
    server_name: str | None,
    *,
    feature: Literal["resources", "tools"],
    what: str,
    fetch: "Callable[[str], Awaitable[list[T]]]",
    log: Any = None,
) -> dict[str, list[T]]:
    """Fetch ``what`` from one or all servers supporting ``feature``, keyed by display name."""
    active_logger = log if log is not None else logger
    if not aggregator.initialized:
        await aggregator.load_servers()

    results: dict[str, list[T]] = {}
    servers_to_check = (
        [aggregator._resolve_server_key(server_name)] if server_name else aggregator.server_names
    )
    for s_name in servers_to_check:
        if s_name not in aggregator.server_names:
            active_logger.error(f"Server '{s_name}' not found")
            continue

        display_name = aggregator.server_display_name(s_name)
        results[display_name] = []
        if not await aggregator.server_supports_feature(s_name, feature):
            active_logger.debug(f"Server '{s_name}' does not support {feature}")
            continue
        try:
            results[display_name] = await fetch(s_name)
        except Exception as e:
            active_logger.error(f"Error fetching {what} from {s_name}: {e}")
    return results


async def list_resources(
    aggregator: "MCPAggregator",
    server_name: str | None = None,
    *,
    log: Any = None,
) -> dict[str, list[str]]:
    """List available resources from one or all servers."""

    async def fetch(s_name: str) -> list[str]:
        resources: list[Resource] = await aggregator._list_resources_from_server(
            s_name, check_support=False
        )
        return [str(resource.uri) for resource in resources if resource.uri is not None]

    return await collect_from_servers(
        aggregator, server_name, feature="resources", what="resources", fetch=fetch, log=log
    )


async def list_resource_templates(
    aggregator: "MCPAggregator",
    server_name: str | None = None,
    *,
    log: Any = None,
) -> dict[str, list[ResourceTemplate]]:
    """List available resource templates from one or all servers."""

    async def fetch(s_name: str) -> list[ResourceTemplate]:
        return list(
            await list_resource_templates_from_server(aggregator, s_name, check_support=False)
        )

    return await collect_from_servers(
        aggregator,
        server_name,
        feature="resources",
        what="resource templates",
        fetch=fetch,
        log=log,
    )


async def complete_resource_argument(
    aggregator: "MCPAggregator",
    server_name: str,
    template_uri: str,
    argument_name: str,
    value: str,
    context_args: dict[str, str] | None = None,
) -> Completion:
    """Request MCP completion for resource template argument values."""
    server_name = aggregator._resolve_server_key(server_name)
    if not await aggregator.validate_server(server_name):
        return Completion(values=[])

    if not await aggregator.server_supports_feature(server_name, "completions"):
        return Completion(values=[])

    result: CompleteResult = await aggregator._execute_on_server(
        server_name=server_name,
        operation_type="completion/complete",
        operation_name=template_uri,
        method_name="complete",
        method_args={
            "ref": ResourceTemplateReference(type="ref/resource", uri=template_uri),
            "argument": {"name": argument_name, "value": value},
            "context_arguments": context_args,
        },
        error_factory=lambda _msg: CompleteResult(completion=Completion(values=[])),
    )

    return result.completion
