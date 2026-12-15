"""Read-only native CLI for `fast-agent discover`."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import TYPE_CHECKING, Annotated, Literal, cast

import typer
from rich.markdown import Markdown

from fast_agent.config import get_settings
from fast_agent.config.discovery import resolve_effective_discovery_settings
from fast_agent.discovery.models import (
    DISCOVERABLE_KINDS,
    KIND_TO_MEDIA_TYPES,
    DiscoverCommandOptions,
    DiscoveryFederationMode,
    DiscoverySnapshot,
    ResourceKind,
)
from fast_agent.discovery.options import (
    DISCOVER_USAGE,
    FEDERATION_MODES,
    normalize_discovery_url,
    resolve_search_target,
)
from fast_agent.discovery.service import execute_discover_options, snapshot_to_json_dict
from fast_agent.ui.console import console as shared_console

if TYPE_CHECKING:
    from collections.abc import Sequence

app = typer.Typer(
    help="Discover MCP servers, skills, docs, agents, and registries from a URL or ARD search.",
    context_settings={"allow_interspersed_args": True},
    add_completion=False,
)


def _render_snapshot_markdown(snapshot: DiscoverySnapshot) -> str:
    from fast_agent.commands.renderers.discover_markdown import (
        render_discovery_snapshot_markdown,
    )

    return render_discovery_snapshot_markdown(snapshot)


def _build_cli_options(
    *,
    target_or_query: Sequence[str],
    url: str | None,
    query: str | None,
    registry: str | None,
    kinds: Sequence[str],
    media_types: Sequence[str],
    publishers: Sequence[str],
    tags: Sequence[str],
    capabilities: Sequence[str],
    filters: Sequence[str],
    contexts: Sequence[str],
    federation: str,
    follow_referrals: bool,
    page: int,
    limit: int,
    output_json: bool,
) -> DiscoverCommandOptions:
    fed_lower = federation.strip().lower()
    if fed_lower not in FEDERATION_MODES:
        raise ValueError("federation must be one of: auto, referrals, none")
    resolved_federation = cast("DiscoveryFederationMode", fed_lower)

    parsed_kinds: list[ResourceKind] = []
    for raw_kind in kinds:
        kind_lower = raw_kind.strip().lower()
        if kind_lower not in KIND_TO_MEDIA_TYPES:
            valid = ", ".join(DISCOVERABLE_KINDS)
            raise ValueError(f"kind must be one of: {valid}")
        typed_kind = cast("ResourceKind", kind_lower)
        if typed_kind not in parsed_kinds:
            parsed_kinds.append(typed_kind)

    parsed_filters: list[tuple[str, str]] = []
    for raw_filter in filters:
        fkey, sep, fval = raw_filter.partition("=")
        if not sep or not fkey.strip() or not fval.strip():
            raise ValueError("--filter must be in key=value format")
        pair = (fkey.strip(), fval.strip())
        if pair not in parsed_filters:
            parsed_filters.append(pair)

    parsed_contexts: dict[str, str] = {}
    for raw_context in contexts:
        prefix_key, sep, iri = raw_context.partition("=")
        if not sep or not prefix_key.strip() or not iri.strip():
            raise ValueError("--context must be in prefix=iri format")
        parsed_contexts[prefix_key.strip()] = iri.strip()

    if page < 1:
        raise ValueError("--page must be >= 1")
    if limit < 1:
        raise ValueError("--limit must be >= 1")
    clamped_limit = max(1, min(50, limit))

    explicit_mode: Literal["url", "query"] | None = None
    resolved_url: str | None = None
    resolved_query: str | None = None
    if url is not None and url.strip():
        resolved_url = normalize_discovery_url(url)
        explicit_mode = "url"
    if query is not None and query.strip():
        resolved_query = query.strip()
        if explicit_mode is None:
            explicit_mode = "query"

    positional = [token for token in target_or_query if token.strip()]
    resolved_url, resolved_query = resolve_search_target(
        positional, url=resolved_url, query=resolved_query, registry=registry
    )
    if resolved_url is None and not resolved_query:
        raise ValueError(DISCOVER_USAGE)

    if follow_referrals and resolved_federation == "none":
        resolved_federation = "referrals"

    def _dedupe(values: Sequence[str]) -> tuple[str, ...]:
        seen: list[str] = []
        for entry in values:
            cleaned = entry.strip()
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
        return tuple(seen)

    return DiscoverCommandOptions(
        subcommand="browse",
        url=resolved_url,
        query=resolved_query,
        registry=registry.strip() if registry and registry.strip() else None,
        kinds=tuple(parsed_kinds),
        media_types=_dedupe(media_types),
        publishers=_dedupe(publishers),
        tags=_dedupe(tags),
        capabilities=_dedupe(capabilities),
        filters=tuple(parsed_filters),
        contexts=tuple(parsed_contexts.items()),
        federation=resolved_federation,
        follow_referrals=follow_referrals,
        page=page,
        limit=clamped_limit,
        output_json=output_json,
        explicit_mode=explicit_mode,
    )


def _snapshot_failed_without_results(snapshot: DiscoverySnapshot) -> bool:
    has_items = bool(snapshot.resources or snapshot.registries or snapshot.registry_results)
    if has_items:
        return False
    if any(diag.level == "error" for diag in snapshot.diagnostics):
        return True
    return bool(snapshot.probes) and all(
        probe.status in {"blocked", "error"} for probe in snapshot.probes
    )


@app.callback(invoke_without_command=True, no_args_is_help=False)
def discover(
    target_or_query: Annotated[
        list[str] | None,
        typer.Argument(
            help="Website URL/domain to inspect and/or ARD search query terms.",
        ),
    ] = None,
    url: Annotated[
        str | None,
        typer.Option("--url", help="Explicitly inspect a URL or domain."),
    ] = None,
    query: Annotated[
        str | None,
        typer.Option("--query", help="Explicit ARD search query text."),
    ] = None,
    registry: Annotated[
        str | None,
        typer.Option("--registry", "-r", help="Query a specific ARD registry URL."),
    ] = None,
    kind: Annotated[
        list[str] | None,
        typer.Option(
            "--kind",
            help="Filter by resource kind (mcp|skill|doc|a2a|plugin|catalog|registry).",
        ),
    ] = None,
    media_type: Annotated[
        list[str] | None,
        typer.Option("--type", help="Filter by media type (repeatable)."),
    ] = None,
    publisher: Annotated[
        list[str] | None,
        typer.Option("--publisher", help="Filter by publisher domain (repeatable)."),
    ] = None,
    tag: Annotated[
        list[str] | None,
        typer.Option("--tag", help="Filter by tag (repeatable)."),
    ] = None,
    capability: Annotated[
        list[str] | None,
        typer.Option("--capability", help="Filter by capability (repeatable)."),
    ] = None,
    filter_expr: Annotated[
        list[str] | None,
        typer.Option("--filter", help="Extra ARD filter in KEY=VAL format (repeatable)."),
    ] = None,
    context_expr: Annotated[
        list[str] | None,
        typer.Option(
            "--context", help="JSON-LD context mapping in PREFIX=IRI format (repeatable)."
        ),
    ] = None,
    federation: Annotated[
        str,
        typer.Option("--federation", help="ARD federation mode: auto, referrals, or none."),
    ] = "auto",
    follow_referrals: Annotated[
        bool,
        typer.Option(
            "--follow-referrals/--no-follow-referrals",
            help="Follow one level of ARD referrals.",
        ),
    ] = False,
    page: Annotated[
        int,
        typer.Option("--page", help="1-based result page number."),
    ] = 1,
    limit: Annotated[
        int,
        typer.Option("--limit", help="Maximum results per page (1-50)."),
    ] = 10,
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Print structured JSON to stdout without ANSI formatting."),
    ] = False,
) -> None:
    """Inspect a website storefront or search ARD registries (read-only)."""
    try:
        options = _build_cli_options(
            target_or_query=target_or_query or (),
            url=url,
            query=query,
            registry=registry,
            kinds=kind or (),
            media_types=media_type or (),
            publishers=publisher or (),
            tags=tag or (),
            capabilities=capability or (),
            filters=filter_expr or (),
            contexts=context_expr or (),
            federation=federation,
            follow_referrals=follow_referrals,
            page=page,
            limit=limit,
            output_json=output_json,
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    settings = get_settings()
    effective_settings = resolve_effective_discovery_settings(settings)

    try:
        snapshot = asyncio.run(
            execute_discover_options(
                options,
                effective_settings=effective_settings,
                authority="configured_only",
            )
        )
    except Exception as exc:
        typer.echo(f"Discovery failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if output_json:
        payload = json.dumps(snapshot_to_json_dict(snapshot), indent=2)
        sys.stdout.write(payload + "\n")
        sys.stdout.flush()
    else:
        markdown_text = _render_snapshot_markdown(snapshot)
        shared_console.print(Markdown(markdown_text))

    if _snapshot_failed_without_results(snapshot):
        raise typer.Exit(code=1)
