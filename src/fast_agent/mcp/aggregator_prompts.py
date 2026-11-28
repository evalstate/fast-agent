"""Prompt discovery, resolution, caching, and retrieval helpers for MCPAggregator."""

from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mcp import GetPromptResult
from mcp_types import ListPromptsResult, Prompt

from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.common import SEP, create_namespaced_name, is_namespaced_name
from fast_agent.mcp.prompt_metadata import with_prompt_metadata

if TYPE_CHECKING:
    from fast_agent.mcp.mcp_aggregator import MCPAggregator

logger = get_logger("fast_agent.mcp.mcp_aggregator")


@dataclass(frozen=True, slots=True)
class _PromptNameResolution:
    server_name: str | None
    local_name: str


def resolve_prompt_name(
    aggregator: "MCPAggregator",
    prompt_name: str,
    server_name: str | None,
) -> _PromptNameResolution:
    if server_name:
        return _PromptNameResolution(
            server_name=aggregator._resolve_server_key(server_name),
            local_name=prompt_name,
        )
    if not is_namespaced_name(prompt_name):
        return _PromptNameResolution(server_name=None, local_name=prompt_name)

    potential_server, local_name = prompt_name.split(SEP, 1)
    resolved_server = aggregator._resolve_server_key(potential_server)
    if resolved_server in aggregator.server_names:
        return _PromptNameResolution(server_name=resolved_server, local_name=local_name)

    return _PromptNameResolution(server_name=None, local_name=prompt_name)


async def get_prompt(
    aggregator: "MCPAggregator",
    prompt_name: str,
    arguments: dict[str, str] | None = None,
    server_name: str | None = None,
    *,
    log: Any = None,
) -> GetPromptResult:
    """Get a prompt from a server, searching cached and prompt-capable servers if unnamespaced."""
    active_logger = log if log is not None else logger
    if not aggregator.initialized:
        await aggregator.load_servers()

    prompt = aggregator._resolve_prompt_name(prompt_name, server_name)
    if prompt.server_name is not None:
        return await _get_prompt_from_specific_server(
            aggregator,
            prompt,
            arguments,
            log=active_logger,
        )

    active_logger.debug(f"Searching for prompt '{prompt.local_name}' using cache")
    cached_result = await _search_cached_prompt_servers(
        aggregator,
        prompt.local_name,
        arguments,
        log=active_logger,
    )
    if cached_result is not None:
        return cached_result

    fallback_result = await _search_all_prompt_servers(
        aggregator,
        prompt.local_name,
        arguments,
        log=active_logger,
    )
    if fallback_result is not None:
        return fallback_result

    active_logger.info(f"Prompt '{prompt.local_name}' not found on any server")
    return GetPromptResult(
        description=f"Prompt '{prompt.local_name}' not found on any server",
        messages=[],
    )


async def _get_prompt_from_specific_server(
    aggregator: "MCPAggregator",
    prompt: _PromptNameResolution,
    arguments: dict[str, str] | None,
    *,
    log: Any = None,
) -> GetPromptResult:
    active_logger = log if log is not None else logger
    server_name = prompt.server_name
    if server_name is None:
        raise ValueError("Expected resolved prompt server")

    unavailable = await _prompt_server_unavailable_result(
        aggregator,
        server_name,
        log=active_logger,
    )
    if unavailable is not None:
        return unavailable

    if await _cached_prompt_missing(aggregator, server_name, prompt.local_name):
        active_logger.debug(
            f"Prompt '{prompt.local_name}' not found in cache for server '{server_name}'"
        )
        return GetPromptResult(
            description=f"Prompt '{prompt.local_name}' not found on server '{server_name}'",
            messages=[],
        )

    result = await _fetch_prompt_from_server(
        aggregator,
        server_name,
        prompt.local_name,
        arguments,
        error_factory=lambda msg: GetPromptResult(description=msg, messages=[]),
    )
    if result and result.messages:
        return _prompt_result_with_metadata(
            aggregator, result, server_name, prompt.local_name, arguments
        )
    return result or GetPromptResult(
        description=f"Prompt '{prompt.local_name}' not found on server '{server_name}'",
        messages=[],
    )


async def _prompt_server_unavailable_result(
    aggregator: "MCPAggregator",
    server_name: str,
    *,
    log: Any = None,
) -> GetPromptResult | None:
    active_logger = log if log is not None else logger
    if not await aggregator.validate_server(server_name):
        active_logger.error(f"Error: Server '{server_name}' not found")
        return GetPromptResult(
            description=f"Error: Server '{server_name}' not found",
            messages=[],
        )

    if await aggregator.server_supports_feature(server_name, "prompts"):
        return None

    active_logger.debug(f"Server '{server_name}' does not support prompts")
    return GetPromptResult(
        description=f"Server '{server_name}' does not support prompts",
        messages=[],
    )


async def _cached_prompt_missing(
    aggregator: "MCPAggregator",
    server_name: str,
    prompt_name: str,
) -> bool:
    if not prompt_name:
        return False
    async with aggregator._prompt_cache_lock:
        if server_name not in aggregator._prompt_cache:
            return False
        prompt_names = {prompt.name for prompt in aggregator._prompt_cache[server_name]}
        return prompt_name not in prompt_names


async def _search_cached_prompt_servers(
    aggregator: "MCPAggregator",
    prompt_name: str,
    arguments: dict[str, str] | None,
    *,
    log: Any = None,
) -> GetPromptResult | None:
    active_logger = log if log is not None else logger
    potential_servers = await _servers_with_cached_prompt(aggregator, prompt_name)
    if not potential_servers:
        active_logger.debug(f"Prompt '{prompt_name}' not found in any server's cache")
        return None

    active_logger.debug(f"Found prompt '{prompt_name}' in cache for servers: {potential_servers}")
    return await _search_prompt_servers(
        aggregator,
        potential_servers,
        prompt_name,
        arguments,
        update_cache_on_hit=False,
        log=active_logger,
    )


async def _servers_with_cached_prompt(
    aggregator: "MCPAggregator",
    prompt_name: str,
) -> list[str]:
    potential_servers: list[str] = []
    async with aggregator._prompt_cache_lock:
        for s_name, prompt_list in aggregator._prompt_cache.items():
            if any(prompt.name == prompt_name for prompt in prompt_list):
                potential_servers.append(s_name)
    return potential_servers


async def _search_all_prompt_servers(
    aggregator: "MCPAggregator",
    prompt_name: str,
    arguments: dict[str, str] | None,
    *,
    log: Any = None,
) -> GetPromptResult | None:
    active_logger = log if log is not None else logger
    supported_servers: list[str] = []
    for s_name in aggregator.server_names:
        if await _server_supports_prompts(aggregator, s_name):
            supported_servers.append(s_name)
        else:
            active_logger.debug(
                f"Server '{s_name}' does not support prompts, skipping from fallback search"
            )

    return await _search_prompt_servers(
        aggregator,
        supported_servers,
        prompt_name,
        arguments,
        update_cache_on_hit=True,
        log=active_logger,
    )


async def _search_prompt_servers(
    aggregator: "MCPAggregator",
    server_names: list[str],
    prompt_name: str,
    arguments: dict[str, str] | None,
    *,
    update_cache_on_hit: bool,
    log: Any = None,
) -> GetPromptResult | None:
    active_logger = log if log is not None else logger
    for s_name in server_names:
        if not await _server_supports_prompts(aggregator, s_name):
            active_logger.debug(f"Server '{s_name}' does not support prompts, skipping")
            continue

        result = await _fetch_prompt_quietly(
            aggregator,
            s_name,
            prompt_name,
            arguments,
            log=active_logger,
        )
        if not result or not result.messages:
            continue

        active_logger.debug(f"Successfully retrieved prompt '{prompt_name}' from server '{s_name}'")
        if update_cache_on_hit:
            await _cache_prompt_from_server(aggregator, s_name, prompt_name)
        return _prompt_result_with_metadata(aggregator, result, s_name, prompt_name, arguments)
    return None


async def _fetch_prompt_quietly(
    aggregator: "MCPAggregator",
    server_name: str,
    prompt_name: str,
    arguments: dict[str, str] | None,
    *,
    log: Any = None,
) -> GetPromptResult | None:
    active_logger = log if log is not None else logger
    try:
        return await _fetch_prompt_from_server(
            aggregator,
            server_name,
            prompt_name,
            arguments,
            error_factory=lambda _: None,
        )
    except Exception as e:
        active_logger.debug(f"Error retrieving prompt from server '{server_name}': {e}")
        return None


async def _fetch_prompt_from_server(
    aggregator: "MCPAggregator",
    server_name: str,
    prompt_name: str,
    arguments: dict[str, str] | None,
    *,
    error_factory: Callable[[str], GetPromptResult | None],
) -> GetPromptResult | None:
    return await aggregator._execute_on_server(
        server_name=server_name,
        operation_type="prompts/get",
        operation_name=prompt_name or "default",
        method_name="get_prompt",
        method_args=_prompt_method_args(prompt_name, arguments),
        error_factory=error_factory,
    )


def _prompt_method_args(
    prompt_name: str,
    arguments: dict[str, str] | None,
) -> dict[str, Any]:
    method_args: dict[str, Any] = {"name": prompt_name} if prompt_name else {}
    if arguments:
        method_args["arguments"] = arguments
    return method_args


def _prompt_result_with_metadata(
    aggregator: "MCPAggregator",
    result: GetPromptResult,
    server_name: str,
    prompt_name: str,
    arguments: dict[str, str] | None,
) -> GetPromptResult:
    return with_prompt_metadata(
        result,
        namespaced_name=create_namespaced_name(
            aggregator.server_display_name(server_name),
            prompt_name,
        ),
        arguments=arguments,
    )


async def _cache_prompt_from_server(
    aggregator: "MCPAggregator",
    server_name: str,
    prompt_name: str,
) -> None:
    with suppress(Exception):
        prompt_list_result: ListPromptsResult | None = await aggregator._execute_on_server(
            server_name=server_name,
            operation_type="prompts/list",
            operation_name="",
            method_name="list_prompts",
            error_factory=lambda _: None,
        )
        if prompt_list_result is None:
            return

        matching_prompt = next(
            (prompt for prompt in prompt_list_result.prompts if prompt.name == prompt_name),
            None,
        )
        if matching_prompt is None:
            return

        async with aggregator._prompt_cache_lock:
            cached_prompts = aggregator._prompt_cache.setdefault(server_name, [])
            if all(prompt.name != prompt_name for prompt in cached_prompts):
                cached_prompts.append(matching_prompt)


async def list_prompts(
    aggregator: "MCPAggregator",
    server_name: str | None = None,
    agent_name: str | None = None,
    *,
    log: Any = None,
) -> Mapping[str, list[Prompt]]:
    """List available prompts from one or all servers."""
    del agent_name
    active_logger = log if log is not None else logger
    if not aggregator.initialized:
        await aggregator.load_servers()

    if server_name:
        return await _list_prompts_for_server(aggregator, server_name, log=active_logger)

    cached_results = await _cached_prompts_for_all_servers(aggregator, log=active_logger)
    if cached_results is not None:
        return cached_results

    results: dict[str, list[Prompt]] = {}
    supported_servers: list[str] = []
    for s_name in aggregator.server_names:
        if await _server_supports_prompts(aggregator, s_name):
            supported_servers.append(s_name)
        else:
            active_logger.debug(f"Server '{s_name}' does not support prompts, skipping")
            results[aggregator.server_display_name(s_name)] = []

    for s_name in supported_servers:
        results[aggregator.server_display_name(s_name)] = await _fetch_and_cache_prompts(
            aggregator,
            s_name,
            log=active_logger,
        )

    active_logger.debug(f"Available prompts across servers: {results}")
    return results


async def _list_prompts_for_server(
    aggregator: "MCPAggregator",
    server_name: str,
    *,
    log: Any = None,
) -> dict[str, list[Prompt]]:
    active_logger = log if log is not None else logger
    server_name = aggregator._resolve_server_key(server_name)
    if server_name not in aggregator.server_names:
        active_logger.error(f"Server '{server_name}' not found")
        return {}

    cached_prompts = await _cached_prompts_for_server(
        aggregator,
        server_name,
        log=active_logger,
    )
    display_name = aggregator.server_display_name(server_name)
    if cached_prompts is not None:
        return {display_name: cached_prompts}

    if not await _server_supports_prompts(aggregator, server_name):
        active_logger.debug(f"Server '{server_name}' does not support prompts")
        return {display_name: []}

    return {
        display_name: await _fetch_and_cache_prompts(
            aggregator,
            server_name,
            log=active_logger,
        )
    }


async def _cached_prompts_for_server(
    aggregator: "MCPAggregator",
    server_name: str,
    *,
    log: Any = None,
) -> list[Prompt] | None:
    active_logger = log if log is not None else logger
    async with aggregator._prompt_cache_lock:
        if server_name not in aggregator._prompt_cache:
            return None
        active_logger.debug(f"Returning cached prompts for server '{server_name}'")
        return aggregator._prompt_cache[server_name]


async def _cached_prompts_for_all_servers(
    aggregator: "MCPAggregator",
    *,
    log: Any = None,
) -> dict[str, list[Prompt]] | None:
    active_logger = log if log is not None else logger
    async with aggregator._prompt_cache_lock:
        if not all(s_name in aggregator._prompt_cache for s_name in aggregator.server_names):
            return None
        active_logger.debug("Returning cached prompts for all servers")
        return {
            aggregator.server_display_name(server_name): prompts
            for server_name, prompts in aggregator._prompt_cache.items()
        }


async def _server_supports_prompts(aggregator: "MCPAggregator", server_name: str) -> bool:
    capabilities = await aggregator.get_capabilities(server_name)
    return bool(capabilities and capabilities.prompts)


async def _fetch_and_cache_prompts(
    aggregator: "MCPAggregator",
    server_name: str,
    *,
    log: Any = None,
) -> list[Prompt]:
    active_logger = log if log is not None else logger
    try:
        result: ListPromptsResult | None = await aggregator._execute_on_server(
            server_name=server_name,
            operation_type="prompts/list",
            operation_name="",
            method_name="list_prompts",
            error_factory=lambda _: None,
        )
        if result is None:
            return []

        prompts = result.prompts
        async with aggregator._prompt_cache_lock:
            aggregator._prompt_cache[server_name] = prompts
        return prompts
    except Exception as e:
        active_logger.debug(f"Error fetching prompts from {server_name}: {e}")
        return []
