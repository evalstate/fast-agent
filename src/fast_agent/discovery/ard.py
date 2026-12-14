"""ARD v0.91 registry queries and explicit, one-hop referral traversal."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, TypedDict, Unpack

from fast_agent.config.discovery import normalize_registry_search_url
from fast_agent.discovery.models import DiscoveryDiagnostic, DiscoverySnapshot, DiscoverySourceRef
from fast_agent.discovery.options import build_ard_filters
from fast_agent.discovery.parsers import (
    document_object,
    label_versions,
    normalized_url,
    parse_entries,
)
from fast_agent.net import SafeAsyncHTTPTransport, normalize_http_origin, post_json_document

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fast_agent.discovery.models import (
        DiscoveredResource,
        DiscoveryFederationMode,
        ResourceKind,
    )
    from fast_agent.net import OutboundNetworkPolicy


_MAX_REFERRAL_REQUESTS = 16


class _SearchOptions(TypedDict, total=False):
    kinds: Sequence[ResourceKind]
    media_types: Sequence[str]
    publishers: Sequence[str]
    tags: Sequence[str]
    capabilities: Sequence[str]
    extra_filters: Sequence[tuple[str, str]]
    contexts: Sequence[tuple[str, str]]
    federation: DiscoveryFederationMode
    follow_referrals: bool
    page: int
    limit: int
    page_token: str | None


async def search_ard_registry(
    registry_url: str,
    *,
    query: str,
    policy: OutboundNetworkPolicy,
    **options: Unpack[_SearchOptions],
) -> DiscoverySnapshot:
    return await search_endpoint(
        normalize_registry_search_url(registry_url),
        query=query,
        policy=policy,
        **options,
    )


async def search_endpoint(
    registry_url: str,
    *,
    query: str,
    policy: OutboundNetworkPolicy,
    **options: Unpack[_SearchOptions],
) -> DiscoverySnapshot:
    """Query an already resolved endpoint (referrals need not end in /search)."""
    contexts = options.get("contexts")
    federation = options.get("federation", "auto")
    follow_referrals = options.get("follow_referrals", False)
    page = max(options.get("page", 1), 1)
    limit = max(1, min(options.get("limit", 10), 50))
    page_token = (options.get("page_token") or "").strip() or None
    offset = 0 if page_token else (page - 1) * limit
    request_page_size = limit if page_token else min(page * limit, 100)
    filters = build_ard_filters(
        kinds=options.get("kinds", ()),
        media_types=options.get("media_types", ()),
        publishers=options.get("publishers", ()),
        tags=options.get("tags", ()),
        capabilities=options.get("capabilities", ()),
        extra_filters=options.get("extra_filters", ()),
    )
    request: dict[str, Any] = {"text": query}
    if contexts:
        request["@context"] = dict(contexts)
    if filters:
        request["filter"] = filters
    payload: dict[str, Any] = {
        "query": request,
        "pageSize": request_page_size,
        "federation": "referrals" if follow_referrals and federation == "none" else federation,
    }
    if page_token:
        payload["pageToken"] = page_token
    origins: dict[str, None] = {}
    sources: list[DiscoverySourceRef] = []
    diagnostics: list[DiscoveryDiagnostic] = []
    results: list[DiscoveredResource] = []
    seen: set[tuple[str, str | None]] = set()
    next_tokens: list[str] = []
    limit_requests = asyncio.Semaphore(4)

    async def request_page(endpoint: str, *, child: bool = False) -> tuple[str, dict[str, Any]]:
        async with limit_requests:
            origins[normalize_http_origin(endpoint)] = None
            child_payload = (
                {k: v for k, v in payload.items() if k != "pageToken"} | {"federation": "none"}
                if child
                else payload
            )
            doc = await post_json_document(
                endpoint,
                child_payload,
                policy=policy,
                transport=transport,
            )
            for hop in doc.redirect_chain:
                origins[normalize_http_origin(hop)] = None
            return doc.url, document_object(doc.body)

    def collect(endpoint: str, response: dict[str, Any], *, is_primary: bool = False) -> bool:
        source = DiscoverySourceRef("ard_search", "search", endpoint, "ARD search", "registry")
        parsed = parse_entries(response, source, site=registry_url)
        sources.append(source)
        diagnostics.extend(parsed.diagnostics)
        raw_entries = parsed.resources
        entries = raw_entries[offset : offset + limit]
        for item in entries:
            key = item.identifier or item.resource_id, item.version
            if key not in seen:
                seen.add(key)
                results.append(item)
        raw_tok = response.get("pageToken") or response.get("nextCursor")
        if is_primary and isinstance(raw_tok, str) and raw_tok.strip():
            next_tokens.append(raw_tok.strip())
        return bool(
            raw_tok
            or response.get(
                "hasMore",
                len(raw_entries) > offset + limit or (not offset and len(entries) >= limit),
            )
        )

    async def follow(endpoint: str) -> tuple[str, dict[str, Any]] | DiscoveryDiagnostic:
        try:
            return await request_page(endpoint, child=True)
        except (RuntimeError, ValueError, RecursionError, OSError) as exc:
            return DiscoveryDiagnostic(
                "warning", "referral_failed", f"Referral {endpoint} failed: {exc}", endpoint
            )

    async with SafeAsyncHTTPTransport(policy) as transport:
        final_url, body = await request_page(registry_url)
        has_more = collect(final_url, body, is_primary=True)
        referral_source = DiscoverySourceRef(
            "ard_search", "referral", final_url, "ARD referral", "registry"
        )
        referrals = parse_entries(body, referral_source, site=registry_url, referrals=True)
        diagnostics.extend(referrals.diagnostics)
        if referrals.resources:
            sources.append(referral_source)
        if follow_referrals:
            visited = {normalized_url(registry_url), normalized_url(final_url)}
            endpoints = []
            for referral in referrals.resources:
                endpoint = referral.resolved_registry_search_url
                if (
                    not referral.is_actionable
                    or not endpoint
                    or normalized_url(endpoint) in visited
                ):
                    continue
                if len(endpoints) >= _MAX_REFERRAL_REQUESTS:
                    diagnostics.append(
                        DiscoveryDiagnostic(
                            "warning",
                            "referral_limit",
                            f"Only the first {_MAX_REFERRAL_REQUESTS} unique referrals were followed.",
                            final_url,
                        )
                    )
                    break
                visited.add(normalized_url(endpoint))
                endpoints.append(endpoint)
            for result in await asyncio.gather(*(follow(e) for e in endpoints)):
                if isinstance(result, DiscoveryDiagnostic):
                    diagnostics.append(result)
                    continue
                try:
                    has_more = collect(*result) or has_more
                except (ValueError, RecursionError) as exc:
                    diagnostics.append(
                        DiscoveryDiagnostic(
                            "warning",
                            "referral_failed",
                            f"Referral {result[0]} failed: {exc}",
                            result[0],
                        )
                    )
    return DiscoverySnapshot(
        "search",
        registry_url,
        query=query,
        registry_results=label_versions(results),
        registries=referrals.resources,
        sources=tuple(sources),
        diagnostics=tuple(diagnostics),
        origins_contacted=tuple(origins),
        page=page,
        page_size=limit,
        has_more=has_more,
        next_page_token=next_tokens[0] if next_tokens else None,
    )
