"""Bounded, streaming single-site discovery."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

from fast_agent.config.discovery import normalize_registry_search_url
from fast_agent.discovery.models import (
    AGENT_SKILLS_JSON_MEDIA_TYPE,
    MCP_SERVER_LEGACY_MEDIA_TYPES,
    MCP_SERVER_MEDIA_TYPE,
    DiscoveredResource,
    DiscoveryDiagnostic,
    DiscoverySnapshot,
    DiscoverySourceRef,
    ProbeFinishedEvent,
    ProbeRecord,
    ProbeStartedEvent,
    SnapshotUpdatedEvent,
    normalize_content_media_type,
)
from fast_agent.discovery.options import normalize_discovery_url
from fast_agent.discovery.parsers import (
    ParsedResources,
    UnsupportedSpecVersionError,
    catalog_kind,
    coalesce_resources,
    document_object,
    normalized_url,
    parse_direct,
    parse_entries,
    parse_page,
    registry_resource,
)
from fast_agent.net import (
    FetchedDocument,
    FetchError,
    NetworkPolicyError,
    SafeAsyncHTTPTransport,
    fetch_document,
    normalize_http_origin,
    reject_inline_digest,
    verify_digest,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from fast_agent.config.discovery import EffectiveDiscoverySettings
    from fast_agent.discovery.models import DiscoverySourceKind, ResourceKind, SiteStreamEvent
    from fast_agent.net import OutboundNetworkPolicy, PrivateOriginNotice

_MAX_LINKED_PROBES = 16

_WELL_KNOWN: tuple[tuple[DiscoverySourceKind, str, str], ...] = (
    ("ard_manifest", "/.well-known/ard.json", "ARD Manifest"),
    ("ai_catalog", "/.well-known/ai-catalog.json", "AI Catalog"),
    ("agent_skills", "/.well-known/agent-skills/index.json", "Agent Skills v0.2"),
    ("mcp_card", "/.well-known/mcp/server-card.json", "MCP Server Card"),
    ("a2a_card", "/.well-known/agent-card.json", "A2A Agent Card"),
    ("llms_txt", "/llms.txt", "llms.txt"),
)


def _parse_advertised(
    doc: FetchedDocument, refs: list[DiscoverySourceRef], site: str
) -> ParsedResources:
    refs = [replace(ref, document_url=doc.url) for ref in refs]
    if refs[0].kind not in {"ard_manifest", "ai_catalog", "agent_skills"}:
        return parse_direct(doc, site, expected=refs[0])
    payload = document_object(doc.body)
    by_kind = {ref.kind: ref for ref in refs}
    candidates = []
    errors = []
    for ref in by_kind.values():
        try:
            candidates.append(parse_entries(payload, ref, site=site))
        except ValueError as exc:
            if len(by_kind) == 1:
                raise
            errors.append(
                DiscoveryDiagnostic(
                    "warning",
                    "unsupported_spec_version"
                    if isinstance(exc, UnsupportedSpecVersionError)
                    else "parse_error",
                    str(exc),
                    doc.url,
                )
            )
    if not candidates:
        raise ValueError(errors[0].message)
    best = max(candidates, key=lambda c: (len(c.resources), c.sources[0].kind == "ai_catalog"))
    sources = tuple(
        dict.fromkeys(
            (*best.sources, *(ref for ref in refs if ref != by_kind[best.sources[0].kind]))
        )
    )
    return ParsedResources(
        tuple(replace(item, sources=sources) for item in best.resources),
        best.diagnostics + tuple(errors),
        sources,
    )


def _same_origin_catalog_links(
    resources: Sequence[DiscoveredResource], origin: str
) -> tuple[DiscoverySourceRef, ...]:
    extra: list[DiscoverySourceRef] = []
    for item in resources:
        item_url = item.artifact.url
        if not item_url:
            continue
        try:
            if normalize_http_origin(item_url) != origin:
                continue
        except ValueError:
            continue
        media = item.artifact.media_type
        if media == AGENT_SKILLS_JSON_MEDIA_TYPE:
            extra.append(
                DiscoverySourceRef(
                    "agent_skills", "catalog", item_url, item.name or "Agent Skills", "page"
                )
            )
        elif media in MCP_SERVER_LEGACY_MEDIA_TYPES and media != "application/mcp+json":
            extra.append(
                DiscoverySourceRef(
                    "mcp_card", "catalog", item_url, item.name or "MCP Server Card", "page"
                )
            )
    return tuple(extra[:_MAX_LINKED_PROBES])


def _verified(item: DiscoveredResource, cache: dict[str, FetchedDocument]) -> DiscoveredResource:
    if item.digest_state != "present" or not item.artifact.url:
        return item
    doc = cache.get(normalized_url(item.artifact.url))
    if doc is None:
        return item
    try:
        verify_digest(doc.body, item.artifact.digest)
    except ValueError as exc:
        error = DiscoveryDiagnostic("error", "digest_mismatch", str(exc), doc.url)
        return replace(item, digest_state="invalid", diagnostics=(*item.diagnostics, error))
    return replace(item, digest_state="verified")


def _invalid_expansions(
    parts: Sequence[ParsedResources], cache: dict[str, FetchedDocument]
) -> dict[str, DiscoveryDiagnostic]:
    """Check pins before flattening documents into independent actions.

    A well-known probe can finish before the catalog that pins it. Reconcile
    both on every snapshot, using the final URL to cover redirected links.
    """
    expanded = {
        normalized_url(source.document_url)
        for part in parts
        for source in part.sources
        if source.kind in {"ard_manifest", "ai_catalog", "agent_skills", "mcp_card"}
    }
    blocked: dict[str, DiscoveryDiagnostic] = {}
    verified: set[tuple[str, str]] = set()
    for part in parts:
        for item in part.resources:
            ref = item.artifact
            if not ref.url or ref.digest is None:
                continue
            doc = cache.get(normalized_url(ref.url))
            if doc is None:
                continue
            key = normalized_url(doc.url)
            if key not in expanded or key in blocked or (key, ref.digest) in verified:
                continue
            try:
                verify_digest(doc.body, ref.digest)
            except ValueError as exc:
                blocked[key] = DiscoveryDiagnostic("error", "digest_mismatch", str(exc), doc.url)
            else:
                verified.add((key, ref.digest))

    return {
        url: blocked[key]
        for url, doc in cache.items()
        if (key := normalized_url(doc.url)) in blocked
    }


def _snapshot(
    initial: DiscoverySnapshot,
    parts: Sequence[ParsedResources],
    *,
    kinds: Sequence[ResourceKind] = (),
    cache: dict[str, FetchedDocument] | None = None,
) -> DiscoverySnapshot:
    # A valid page-level catalog takes precedence over the origin fallback.
    # Retain probe statuses/diagnostics even for an unused fallback document.
    selected = parts
    if any(
        src.kind == "ai_catalog" and src.scope == "page" for part in parts for src in part.sources
    ):
        selected = [
            part
            for part in parts
            if not (
                part.sources
                and all(src.kind == "ai_catalog" and src.scope == "origin" for src in part.sources)
            )
        ]
    blocked = _invalid_expansions(selected, cache) if cache else {}
    if blocked and cache:
        # Drop derived rows, including secondary remotes with their own URLs.
        selected = [
            part
            for part in selected
            if not any(normalized_url(src.document_url) in blocked for src in part.sources)
        ]
    if cache and len(selected) < len(parts):
        # A superseded or invalid catalog cannot authorize expansions. Keep
        # independent probes and links from surviving catalogs, following redirects.
        origin = normalize_http_origin(initial.target)
        linked = {
            (link.kind, normalized_url(doc.url))
            for part in selected
            if any(src.kind in {"ard_manifest", "ai_catalog"} for src in part.sources)
            for link in _same_origin_catalog_links(part.resources, origin)
            if (doc := cache.get(normalized_url(link.document_url)))
        }
        selected = [
            part
            for part in selected
            if any(
                src.method != "catalog" or (src.kind, normalized_url(src.document_url)) in linked
                for src in part.sources
            )
        ]
    expanded_containers = {
        normalized_url(src.document_url)
        for part in selected
        if part.resources
        for src in part.sources
        if src.kind in {"ard_manifest", "ai_catalog", "agent_skills"}
    }
    raw_items = (
        item
        for part in selected
        for item in part.resources
        if not (
            item.artifact.url
            and item.kind in {"skill", "doc", "catalog"}
            and normalized_url(item.artifact.url) in expanded_containers
        )
    )
    resources = coalesce_resources(raw_items)
    if cache:
        resources = tuple(
            replace(item, digest_state="invalid")
            if item.artifact.url and normalized_url(item.artifact.url) in blocked
            else _verified(item, cache)
            for item in resources
        )
    diagnostics = [d for part in parts for d in part.diagnostics]
    diagnostics.extend(blocked.values())
    diagnostics.extend(d for item in resources for d in item.diagnostics)
    return replace(
        initial,
        resources=tuple(r for r in resources if not kinds or r.kind in kinds),
        registries=tuple(r for r in resources if r.kind == "registry"),
        sources=tuple(dict.fromkeys(s for part in selected for s in part.sources)),
        diagnostics=tuple(dict.fromkeys(diagnostics)),
    )


async def inspect_site_stream(
    url: str,
    *,
    policy: OutboundNetworkPolicy,
    effective_settings: EffectiveDiscoverySettings | None = None,
    private_notice: PrivateOriginNotice | None = None,
    kinds: Sequence[ResourceKind] = (),
) -> AsyncGenerator[SiteStreamEvent]:
    """Stream a site. Early-stopping consumers should use contextlib.aclosing."""
    url = normalize_discovery_url(url)
    origin = normalize_http_origin(url)
    parsed = urlsplit(url)
    root = parsed.path in {"", "/"} and not parsed.query
    initial = DiscoverySnapshot(
        "site",
        url,
        parent_site_url=None if root else origin,
        private_origin_notices=(private_notice,) if private_notice else (),
    )
    if parsed.path.rstrip("/").endswith("/search"):
        source = DiscoverySourceRef("direct", "direct", url, "ARD registry", "page")
        result = ParsedResources((registry_resource(url, source, url),), sources=(source,))
        yield SnapshotUpdatedEvent("registry", _snapshot(initial, [result], kinds=kinds))
        return

    # Keep probe order deterministic while publishing results in completion order.
    probes: dict[str, ProbeRecord] = {}
    advertised: dict[str, list[DiscoverySourceRef]] = {}
    parts: dict[str, ParsedResources] = {}
    origins: dict[str, None] = {}
    cache: dict[str, FetchedDocument] = {}
    catalog_aliases: dict[str, set[str]] = {}
    tasks: dict[asyncio.Task[FetchedDocument], str] = {}
    limit = asyncio.Semaphore(4)
    page_key = normalized_url(url)

    def current() -> DiscoverySnapshot:
        base = replace(initial, probes=tuple(probes.values()), origins_contacted=tuple(origins))
        return _snapshot(
            base, [parts[key] for key in probes if key in parts], kinds=kinds, cache=cache
        )

    def register(ref: DiscoverySourceRef) -> bool:
        key = normalized_url(ref.document_url)
        if key not in probes:
            probes[key] = ProbeRecord(ref.document_url, ref.title, "running")
        refs = advertised.setdefault(key, [])
        if any(
            (old.kind, old.method, old.scope) == (ref.kind, ref.method, ref.scope) for old in refs
        ):
            return False
        refs.append(ref)
        return True

    register(DiscoverySourceRef("direct", "direct", url, "Page", "page"))
    if root:
        for kind, path, title in _WELL_KNOWN:
            register(DiscoverySourceRef(kind, "well_known", origin + path, title))
    snapshot = current()
    for probe in probes.values():
        yield ProbeStartedEvent(probe.url, probe.label, snapshot)

    async def fetch(key: str) -> FetchedDocument:
        async with limit:
            if key in cache:
                return cache[key]
            probe = probes[key]
            origins[normalize_http_origin(probe.url)] = None
            accept = MCP_SERVER_MEDIA_TYPE if advertised[key][0].kind == "mcp_card" else None
            doc = await fetch_document(probe.url, policy=policy, transport=transport, accept=accept)
            # Concurrent aliases must parse and verify the same bytes.
            cache[key] = cache.setdefault(normalized_url(doc.url), doc)
            for hop in doc.redirect_chain:
                origins[normalize_http_origin(hop)] = None
            return cache[key]

    async with SafeAsyncHTTPTransport(policy) as transport:
        try:
            for key in probes:
                tasks[asyncio.create_task(fetch(key))] = key
            while tasks:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    key = tasks.pop(task)
                    probe = probes[key]
                    links: tuple[DiscoverySourceRef, ...] = ()
                    aliases = {key}
                    try:
                        doc = task.result()
                        if key == page_key:
                            if not root:
                                initial = replace(
                                    initial, parent_site_url=normalize_http_origin(doc.url)
                                )
                            links, embedded = parse_page(doc, url)
                            if len(links) > _MAX_LINKED_PROBES:
                                links = links[:_MAX_LINKED_PROBES]
                                warning = DiscoveryDiagnostic(
                                    "warning",
                                    "probe_limit",
                                    f"Only the first {_MAX_LINKED_PROBES} discovery links were inspected.",
                                    doc.url,
                                )
                                embedded = replace(
                                    embedded, diagnostics=(*embedded.diagnostics, warning)
                                )
                            direct = parse_direct(doc, url)
                            if any(
                                s.kind in {"ard_manifest", "ai_catalog"} for s in direct.sources
                            ):
                                extra = _same_origin_catalog_links(direct.resources, origin)
                                if extra:
                                    links = (*links, *extra)[:_MAX_LINKED_PROBES]
                            result = ParsedResources(
                                direct.resources + embedded.resources,
                                direct.diagnostics + embedded.diagnostics,
                                direct.sources + embedded.sources,
                            )
                        else:
                            is_opportunistic = all(
                                ref.method == "well_known" for ref in advertised[key]
                            )
                            if is_opportunistic and "html" in normalize_content_media_type(
                                doc.content_type
                            ):
                                probe = replace(probe, status="not_found")
                                for alias in aliases:
                                    probes[alias] = replace(
                                        probe, url=probes[alias].url, label=probes[alias].label
                                    )
                                yield ProbeFinishedEvent(probe, current())
                                continue
                            if advertised[key][0].kind in {"ard_manifest", "ai_catalog"}:
                                # Redirects can reveal that distinct links identify one document.
                                aliases = catalog_aliases.setdefault(normalized_url(doc.url), set())
                                aliases.add(key)
                            refs = [ref for k in probes if k in aliases for ref in advertised[k]]
                            result = _parse_advertised(doc, refs, url)
                            if refs[0].kind in {"ard_manifest", "ai_catalog"}:
                                links = _same_origin_catalog_links(result.resources, origin)

                        for alias in aliases:
                            parts.pop(alias, None)
                        parts[key] = result
                        detail = result.diagnostics[0].message if result.diagnostics else ""
                        probe = replace(
                            probe,
                            status="error" if detail else "ok" if result.resources else "empty",
                            item_count=len(result.resources),
                            detail=detail,
                        )
                    except (RuntimeError, ValueError, RecursionError, OSError) as exc:
                        status = exc.status_code if isinstance(exc, FetchError) else None
                        is_opportunistic = all(
                            ref.method == "well_known" for ref in advertised[key]
                        )
                        if status in {401, 403, 404, 410} and is_opportunistic:
                            probe = replace(probe, status="not_found")
                        elif status == 405 and key == page_key and not root:
                            card_url = urlunsplit(
                                parsed._replace(
                                    path=parsed.path.rstrip("/") + "/server-card", fragment=""
                                )
                            )
                            links = (
                                DiscoverySourceRef(
                                    "mcp_card", "direct", card_url, "MCP Server Card", "page"
                                ),
                            )
                            probe = replace(
                                probe, status="empty", detail="HTTP 405; trying server-card"
                            )
                        else:
                            blocked = isinstance(exc, NetworkPolicyError)
                            code = (
                                "blocked"
                                if blocked
                                else "unsupported_spec_version"
                                if isinstance(exc, UnsupportedSpecVersionError)
                                else "probe_error"
                            )
                            detail = str(exc) or type(exc).__name__
                            probe = replace(
                                probe, status="blocked" if blocked else "error", detail=detail
                            )
                            parts[key] = ParsedResources(
                                diagnostics=(
                                    DiscoveryDiagnostic("warning", code, detail, probe.url),
                                )
                            )
                    for alias in aliases:
                        probes[alias] = replace(
                            probe, url=probes[alias].url, label=probes[alias].label
                        )
                    yield ProbeFinishedEvent(probe, current())
                    # Queue linked documents once even if advertised under both specs.
                    new_keys: dict[str, None] = {}
                    for link in links:
                        target = normalized_url(link.document_url)
                        if target in {key, page_key}:
                            continue
                        previous = probes.get(target)
                        # Reparse cached documents for new advertisements only.
                        # A cycle must not keep scheduling the same interpretation.
                        if not register(link):
                            continue
                        if previous is None or (previous.status != "running" and target in cache):
                            new_keys[target] = None
                    for target in new_keys:
                        linked = replace(probes[target], status="running")
                        probes[target] = linked
                        yield ProbeStartedEvent(linked.url, linked.label, current())
                        tasks[asyncio.create_task(fetch(target))] = target
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    snapshot = current()
    site = effective_settings.sites.get(parsed.hostname or "") if effective_settings else None
    if site and site.registry:
        endpoint = normalize_registry_search_url(site.registry)
        if not any(
            r.resolved_registry_search_url
            and normalized_url(r.resolved_registry_search_url) == normalized_url(endpoint)
            for r in snapshot.registries
        ):
            source = DiscoverySourceRef(
                "configured_site", "configured", endpoint, "Configured registry", "configured", True
            )
            item = registry_resource(endpoint, source, url)
            snapshot = replace(
                snapshot,
                registries=(*snapshot.registries, item),
                sources=(*snapshot.sources, source),
                resources=(*snapshot.resources, item)
                if not kinds or "registry" in kinds
                else snapshot.resources,
            )
    yield SnapshotUpdatedEvent("complete", snapshot)


async def inspect_site(
    url: str,
    *,
    policy: OutboundNetworkPolicy,
    effective_settings: EffectiveDiscoverySettings | None = None,
    private_notice: PrivateOriginNotice | None = None,
    kinds: Sequence[ResourceKind] = (),
) -> DiscoverySnapshot:
    async for event in inspect_site_stream(
        url,
        policy=policy,
        effective_settings=effective_settings,
        private_notice=private_notice,
        kinds=kinds,
    ):
        snapshot = event.snapshot
    return snapshot


async def load_nested_catalog(
    resource: DiscoveredResource,
    *,
    policy: OutboundNetworkPolicy,
    visited_urls: frozenset[str] = frozenset(),
    depth: int = 1,
) -> DiscoverySnapshot:
    if depth > 4:
        raise ValueError("Maximum catalog depth (4) exceeded.")
    artifact = resource.artifact
    origins: tuple[str, ...] = ()
    if artifact.inline_data is not None:
        reject_inline_digest(artifact.digest)
        payload = dict(artifact.inline_data)
        url = resource.fetch_origin
    elif artifact.url:
        seen = {normalized_url(u) for u in visited_urls}
        if normalized_url(artifact.url) in seen:
            raise ValueError("Catalog cycle detected.")
        doc = await fetch_document(artifact.url, policy=policy, expected_digest=artifact.digest)
        if normalized_url(doc.url) in seen:
            raise ValueError("Catalog cycle detected after redirect.")
        payload = document_object(doc.body)
        url = doc.url
        origins = tuple(
            dict.fromkeys(normalize_http_origin(u) for u in (artifact.url, *doc.redirect_chain))
        )
    else:
        raise ValueError("Catalog requires a URL or inline data.")
    kind = catalog_kind(payload, artifact.media_type, urlsplit(url).path)
    if not kind:
        raise ValueError("Expected a catalog, manifest or Agent Skills index.")
    source = DiscoverySourceRef(kind, "catalog", url, resource.name, "page")
    result = parse_entries(payload, source, site=url)
    return _snapshot(DiscoverySnapshot("site", url, origins_contacted=origins), [result])
