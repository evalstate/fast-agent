"""Opt-in discovery tools bound to a single McpAgent."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any, cast

from fast_agent.config.discovery import (
    resolve_effective_discovery_settings,
)
from fast_agent.discovery.models import DISCOVERABLE_KINDS, DiscoverCommandOptions
from fast_agent.discovery.options import normalize_discovery_url
from fast_agent.discovery.parsers import coalesce_resources
from fast_agent.discovery.service import build_discovery_policy, execute_with_policy
from fast_agent.net import reject_inline_digest

if TYPE_CHECKING:
    from fastmcp.tools import FunctionTool

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.config import Settings
    from fast_agent.discovery.models import DiscoveredResource, ResourceKind


DISCOVERY_TOOL_NAMES = ("discover_search", "discover_connect_mcp", "discover_fetch_skill")


def _next(item: DiscoveredResource, query: str | None) -> dict[str, Any] | None:
    ref = item.artifact
    if not item.is_actionable:
        return None
    args: dict[str, Any] = {}
    if item.kind == "registry" and (endpoint := item.resolved_registry_search_url):
        args["registry"] = endpoint
        if query:
            args["query"] = query
        return {"tool": "discover_search", "args": args}
    if item.kind == "mcp":
        if ref.inline_data is not None:
            args["server_card"] = dict(ref.inline_data)
        elif ref.media_type == "application/mcp+json" and not ref.digest:
            args["endpoint_url"] = ref.url
        else:
            args["card_url"] = ref.url
            if ref.remote_urls is not None:
                args["remote_urls"] = list(ref.remote_urls)
        tool = "discover_connect_mcp"
    elif item.kind == "skill" and ref.url:
        args.update(url=ref.url, media_type=ref.media_type)
        if ref.expected_name:
            args["expected_name"] = ref.expected_name
        tool = "discover_fetch_skill"
    elif item.kind == "catalog" and ref.url and not ref.digest:
        return {"tool": "discover_search", "args": {"url": ref.url}}
    else:
        return None
    if ref.digest:
        args["digest"] = ref.digest
    return {"tool": tool, "args": args}


def _item(item: DiscoveredResource, query: str | None) -> dict[str, Any]:
    return {
        "name": item.name,
        "kind": item.kind,
        "description": item.description,
        "url": item.artifact.url,
        "identifier": item.identifier,
        "version": item.version,
        "score": item.score,
        "media_type": item.artifact.media_type,
        "digest": item.artifact.digest,
        "expected_name": item.artifact.expected_name,
        "first_party": item.first_party,
        "next": _next(item, query),
    }


def build_discovery_tools(agent: McpAgent) -> tuple[FunctionTool, ...]:
    from fast_agent.config import get_settings
    from fast_agent.core.instruction_refresh import rebuild_agent_instruction
    from fast_agent.mcp.server_card import (
        fetch_and_resolve_mcp_server_card,
        resolve_direct_mcp_endpoint,
        resolve_mcp_server_card,
    )
    from fast_agent.skills.web_artifacts import (
        install_web_skill_atomic,
        load_web_skill,
        make_net_fetch_bytes_fn,
    )
    from fast_agent.tools.function_tool_loader import build_default_function_tool

    def settings() -> Settings:
        return agent.context.config if agent.context and agent.context.config else get_settings()

    async def discover_search(
        query: str | None = None,
        url: str | None = None,
        registry: str | None = None,
        kind: str | None = None,
        filters: dict[str, list[str] | str] | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Find MCP servers, skills, agents and docs. Search a registry, inspect a URL, or combine URL and query for same-origin search. Inspect next calls before acting."""
        if not (url or (query or "").strip()):
            raise ValueError("Supply a URL or a query.")
        if url and registry:
            raise ValueError("Specify a URL or a registry, not both.")
        if kind and kind not in DISCOVERABLE_KINDS:
            raise ValueError(f"kind must be one of: {', '.join(DISCOVERABLE_KINDS)}")
        pairs = tuple(
            (k, v)
            for k, values in (filters or {}).items()
            for v in ([values] if isinstance(values, str) else values)
        )
        options = DiscoverCommandOptions(
            url=url,
            query=query,
            registry=registry,
            kinds=(cast("ResourceKind", kind),) if kind else (),
            filters=pairs,
            limit=max(1, min(limit, 50)),
        )
        effective = resolve_effective_discovery_settings(settings())
        policy, _ = await build_discovery_policy(
            effective_settings=effective, authority="configured_only"
        )
        snapshot = await execute_with_policy(
            options, effective_settings=effective, policy=policy, model_tool=True
        )
        items = snapshot.resources + snapshot.registry_results
        if snapshot.resources and snapshot.registry_results:
            items = coalesce_resources(items)
        return {
            "mode": "url" if url else "search",
            "target": snapshot.target,
            "results": [_item(item, query) for item in items[: options.limit]],
            "referrals": [_item(item, query) for item in snapshot.registries],
            "sources": [
                {**asdict(source), "item_count": sum(source in item.sources for item in items)}
                for source in snapshot.sources
            ],
            "warnings": [diag.message for diag in snapshot.diagnostics],
        }

    async def discover_connect_mcp(
        card_url: str | None = None,
        server_card: dict[str, Any] | None = None,
        endpoint_url: str | None = None,
        transport: str = "http",
        digest: str | None = None,
        server_name: str | None = None,
        remote_urls: list[str] | None = None,
    ) -> dict[str, Any]:
        """Attach one discovered MCP server to this agent from a card URL, inline server card or direct HTTP/SSE endpoint. Keep remote_urls from search to select the advertised group. Existing connections are kept."""
        if sum(v is not None for v in (card_url, server_card, endpoint_url)) != 1:
            raise ValueError("Provide exactly one of card_url, server_card or endpoint_url.")
        if remote_urls is not None and card_url is None:
            raise ValueError("remote_urls requires a card_url.")
        effective = resolve_effective_discovery_settings(settings())
        policy, _ = await build_discovery_policy(
            effective_settings=effective, authority="configured_only"
        )
        if card_url is not None:
            resolved = await fetch_and_resolve_mcp_server_card(
                normalize_discovery_url(card_url),
                policy=policy,
                expected_digest=digest,
                remote_urls=remote_urls,
                server_name=server_name,
            )
        elif server_card is not None:
            reject_inline_digest(digest)
            resolved = resolve_mcp_server_card(server_card, policy=policy, server_name=server_name)
        else:
            assert endpoint_url is not None
            if digest is not None:
                raise ValueError("Digest verification requires a card_url.")
            if transport not in ("http", "sse"):
                raise ValueError("transport must be http or sse.")
            resolved = resolve_direct_mcp_endpoint(
                normalize_discovery_url(endpoint_url),
                policy=policy,
                transport=transport,
                server_name=server_name,
            )
        result = await agent.attach_mcp_server(
            server_name=resolved.server_name, server_config=resolved.settings
        )
        await rebuild_agent_instruction(agent)
        existing = result.already_attached
        endpoint = None if existing else resolved.endpoint_url
        return {
            "status": "already_attached" if existing else "attached",
            "server_name": result.server_name,
            "attached": result.attached,
            "already_attached": existing,
            "transport": result.transport,
            "endpoint": endpoint,
            "endpoint_url": endpoint,
            "tools": result.tools_added,
            "next_step": "Existing connection kept. Choose a different server_name for a distinct endpoint."
            if existing
            else "Use the attached tools on the next round, in a new exec_sandbox call.",
        }

    async def discover_fetch_skill(
        url: str,
        digest: str | None = None,
        media_type: str | None = None,
        expected_name: str | None = None,
        install: bool = False,
    ) -> dict[str, Any]:
        """Read a discovered SKILL.md or skill archive without installing it. Set install=true only to install into the managed skills directory."""
        config = settings()
        effective = resolve_effective_discovery_settings(config)
        policy, _ = await build_discovery_policy(
            effective_settings=effective, authority="configured_only"
        )
        skill = await load_web_skill(
            normalize_discovery_url(url),
            fetch_bytes_fn=make_net_fetch_bytes_fn(policy),
            digest=digest,
            media_type=media_type,
            expected_name=expected_name,
        )
        installed = None
        if install:
            from fast_agent.skills.operations import reload_skill_manifests
            from fast_agent.skills.scope import resolve_skills_management_scope

            cwd = agent._plugin_tool_session_cwd()
            scope = resolve_skills_management_scope(config, cwd=cwd)
            installed = install_web_skill_atomic(skill, destination_root=scope.managed_directory)
            registry, manifests = reload_skill_manifests(
                base_dir=cwd, override_directories=scope.discovered_directories
            )
            await rebuild_agent_instruction(
                agent, skill_registry=registry, skill_manifests=manifests
            )
        return {
            "name": skill.name,
            "description": skill.description,
            "content": skill.manifest_markdown,
            "url": skill.resolved_url,
            "digest": skill.digest,
            "files": list(skill.files),
            "installed_path": str(installed) if installed else None,
            "next_step": "Installed and refreshed agent skills."
            if installed
            else "Review the skill before calling again with install=true.",
        }

    return tuple(
        # Closures capture this agent. Clones must create their own bound tools.
        build_default_function_tool(fn, metadata={"fast_agent": {"inherit_to_clone": False}})
        for fn in (discover_search, discover_connect_mcp, discover_fetch_skill)
    )
