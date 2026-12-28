"""Read-only orchestration for native discovery commands and model tools."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

from fast_agent.discovery.ard import search_ard_registry as search_ard_registry
from fast_agent.discovery.ard import search_endpoint
from fast_agent.discovery.models import DiscoveryDiagnostic
from fast_agent.discovery.options import normalize_discovery_url, normalize_explicit_registry
from fast_agent.discovery.site import inspect_site as inspect_site
from fast_agent.discovery.site import inspect_site_stream as inspect_site_stream
from fast_agent.discovery.site import load_nested_catalog as load_nested_catalog
from fast_agent.net import (
    BoundedFetchLimits,
    OutboundNetworkPolicy,
    fetch_document,
    inspect_private_origin,
    normalize_http_origin,
    reject_inline_digest,
)

if TYPE_CHECKING:
    from fast_agent.config.discovery import EffectiveDiscoverySettings
    from fast_agent.discovery.models import (
        DiscoverCommandOptions,
        DiscoveredResource,
        DiscoverySnapshot,
    )
    from fast_agent.net import CallerAuthority, PrivateOriginNotice


async def build_discovery_policy(
    *,
    effective_settings: EffectiveDiscoverySettings,
    authority: CallerAuthority = "configured_only",
    explicit_url: str | None = None,
) -> tuple[OutboundNetworkPolicy, PrivateOriginNotice | None]:
    notice = None
    if explicit_url and authority == "human_interactive":
        notice = await inspect_private_origin(
            normalize_discovery_url(explicit_url), effective_settings.allow_private_origins
        )
    return OutboundNetworkPolicy(
        authority=authority,
        allow_any_loopback=effective_settings.allow_local,
        allowed_local_origins=effective_settings.local_registry_origins,
        allowed_private_origins=effective_settings.allow_private_origins,
        ephemeral_private_origins=frozenset({notice.origin}) if notice else frozenset(),
        source_origin=notice.origin if notice else None,
    ), notice


async def execute_discover_options(
    options: DiscoverCommandOptions,
    *,
    effective_settings: EffectiveDiscoverySettings,
    authority: CallerAuthority = "configured_only",
) -> DiscoverySnapshot:
    policy, notice = await build_discovery_policy(
        effective_settings=effective_settings,
        authority=authority,
        explicit_url=options.url or options.registry,
    )
    return await execute_with_policy(
        options, effective_settings=effective_settings, policy=policy, notice=notice
    )


async def execute_with_policy(
    options: DiscoverCommandOptions,
    *,
    effective_settings: EffectiveDiscoverySettings,
    policy: OutboundNetworkPolicy,
    notice: PrivateOriginNotice | None = None,
    model_tool: bool = False,
) -> DiscoverySnapshot:
    query = (options.query or "").strip()

    async def search(endpoint: str, *, exact: bool = False) -> DiscoverySnapshot:
        search_fn = search_endpoint if exact else search_ard_registry
        return await search_fn(
            endpoint,
            query=query,
            # Implicit model searches may not forward the query to a third-party 307/308.
            policy=replace(policy, max_redirects=0) if model_tool and options.url else policy,
            kinds=options.kinds,
            media_types=options.media_types,
            publishers=options.publishers,
            tags=options.tags,
            capabilities=options.capabilities,
            extra_filters=options.filters,
            contexts=options.contexts,
            federation=options.federation,
            follow_referrals=options.follow_referrals,
            page=options.page,
            limit=options.limit,
        )

    if not options.url:
        registry = options.registry or next(iter(effective_settings.registry_urls), None)
        if not registry:
            raise RuntimeError(
                "No ARD registries configured. Specify a registry or configure discovery.registries."
            )
        result = await search(
            normalize_explicit_registry(registry) if options.registry else registry,
            exact=bool(options.registry),
        )
        return replace(result, private_origin_notices=(notice,) if notice else ())

    site = await inspect_site(
        options.url,
        policy=policy,
        effective_settings=effective_settings,
        private_notice=notice,
        kinds=options.kinds,
    )
    if not query:
        return site

    def matches(item: DiscoveredResource) -> bool:
        return any(
            query.casefold() in (v or "").casefold()
            for v in (item.name, item.description, item.identifier, item.publisher, item.kind)
        )

    site = replace(site, resources=tuple(r for r in site.resources if matches(r)), query=query)
    for registry in site.registries:
        endpoint = registry.resolved_registry_search_url
        if not registry.is_actionable or not endpoint:
            continue
        # A site cannot authorize sending user query text to an arbitrary
        # third party. Return that registry as an explicit next step instead.
        if normalize_http_origin(endpoint) != normalize_http_origin(site.target):
            continue
        try:
            found = await search(endpoint, exact=True)
        except (RuntimeError, ValueError, OSError, RecursionError) as exc:
            diagnostic = DiscoveryDiagnostic(
                "warning", "registry_failed", f"Registry search failed: {exc}", endpoint
            )
            return replace(site, diagnostics=(*site.diagnostics, diagnostic))
        return replace(
            site,
            registry_results=found.registry_results,
            registries=site.registries + found.registries,
            sources=site.sources + found.sources,
            origins_contacted=tuple(
                dict.fromkeys(site.origins_contacted + found.origins_contacted)
            ),
            diagnostics=site.diagnostics + found.diagnostics,
            page=found.page,
            page_size=found.page_size,
            has_more=found.has_more,
        )
    return site


async def fetch_document_preview(
    resource: DiscoveredResource,
    *,
    policy: OutboundNetworkPolicy,
    max_bytes: int = 65536,
) -> str:
    artifact = resource.artifact
    if artifact.inline_data is not None:
        reject_inline_digest(artifact.digest)
        body = json.dumps(artifact.inline_data, indent=2, ensure_ascii=False).encode()
        if len(body) > max_bytes:
            raise ValueError(f"Inline document exceeds {max_bytes} bytes.")
    elif artifact.url:
        document = await fetch_document(
            artifact.url,
            policy=policy,
            limits=BoundedFetchLimits(max_bytes=max_bytes),
            expected_digest=artifact.digest,
        )
        body = document.body
    else:
        raise ValueError("No document URL or inline data.")
    return body.decode("utf-8", errors="replace")


def snapshot_to_json_dict(snapshot: DiscoverySnapshot) -> dict[str, Any]:
    """Convert even nested frozen records and tuples to plain JSON objects/arrays."""
    return json.loads(json.dumps(asdict(snapshot)))
