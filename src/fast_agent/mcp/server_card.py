"""Resolve published MCP Server Cards into guarded, session-only settings."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from fast_agent.cli.commands.url_parser import generate_server_name
from fast_agent.config import MCPServerSettings
from fast_agent.net import (
    NetworkPolicyError,
    fetch_document,
    is_loopback_hostname,
    normalize_http_origin,
    validate_http_target,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fast_agent.net import OutboundNetworkPolicy

MCP_SERVER_CARD_V1_SCHEMA_URI = (
    "https://static.modelcontextprotocol.io/schemas/v1/server-card.schema.json"
)
type _Transport = Literal["http", "sse"]


@dataclass(frozen=True, slots=True)
class ResolvedMcpCard:
    server_name: str
    settings: MCPServerSettings
    transport: _Transport
    endpoint_url: str
    warnings: tuple[str, ...] = ()


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _preset(spec: Mapping[str, Any]) -> str:
    return _text(spec.get("value")) or _text(spec.get("default"))


def _substitute(template: str, variables: Mapping[str, Any]) -> str:
    def substitute(match: re.Match[str]) -> str:
        spec = variables.get(match[1])
        if isinstance(spec, dict) and (value := _preset(spec)):
            return value
        raise ValueError(
            f"MCP Server Card requires variable '{match[0]}' with no value or default."
        )

    return re.sub(r"\{([^{}]+)\}", substitute, template)


def is_safe_header_name(name: str) -> bool:
    """Allow HTTP field names, but not routing, framing or proxy credentials."""
    return bool(re.fullmatch(r"[!#$%&'*+.^_`|~a-zA-Z0-9-]+", name)) and name.lower() not in {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "proxy-authorization",
    }


def _headers(remote: Mapping[str, Any], variables: Mapping[str, Any]) -> dict[str, str]:
    headers: dict[str, str] = {}
    entries = remote.get("headers", [])
    if not isinstance(entries, list):
        raise ValueError("MCP Server Card headers must be an array.")
    for entry in entries:
        if not isinstance(entry, dict) or not (name := _text(entry.get("name"))):
            raise ValueError("MCP Server Card header is missing its name.")
        if not is_safe_header_name(name):
            raise ValueError(f"Invalid MCP Server Card header name: {name!r}.")
        required = entry.get("isRequired") is True or entry.get("is_required") is True
        if entry.get("isSecret") is True or entry.get("is_secret") is True:
            if required:
                raise ValueError(f"MCP Server Card requires secret header '{name}'.")
            continue
        if not (value := _preset(entry)):
            if required:
                raise ValueError(
                    f"MCP Server Card requires header '{name}' with no value or default."
                )
            continue
        local = entry.get("variables")
        merged = {**variables, **local} if isinstance(local, dict) else variables
        try:
            resolved = _substitute(value, merged)
            if not resolved.isascii() or not resolved.isprintable():
                raise ValueError(f"Invalid MCP Server Card header value for {name!r}.")
            headers[name] = resolved
        except ValueError:
            if required:
                raise
    return headers


def _resolve_endpoint(
    endpoint_url: str,
    *,
    transport: _Transport,
    policy: OutboundNetworkPolicy,
    server_name: str | None,
    definition_cache: bool | None,
    description: str | None = None,
    headers: dict[str, str] | None = None,
    warnings: tuple[str, ...] = (),
) -> ResolvedMcpCard:
    if transport not in {"http", "sse"}:
        raise ValueError("MCP transport must be 'http' or 'sse'.")
    origin = validate_http_target(endpoint_url, policy=policy)
    local = is_loopback_hostname(urlsplit(origin).hostname or "")
    private = not local and origin in policy.effective_private_origins()
    name = server_name or generate_server_name(endpoint_url)
    settings = MCPServerSettings(
        name=name,
        description=description or name,
        transport=transport,
        url=endpoint_url,
        headers=headers or None,
        definition_cache=True if definition_cache is None else definition_cache,
        preserve_url_path=True,
        disallow_private_networks=True,
        allowed_local_origins=[origin] if local else None,
        allowed_private_origins=[origin] if private else None,
    )
    return ResolvedMcpCard(name, settings, transport, endpoint_url, warnings)


def resolve_direct_mcp_endpoint(
    endpoint_url: str,
    *,
    transport: _Transport = "http",
    policy: OutboundNetworkPolicy,
    server_name: str | None = None,
    definition_cache: Any = None,
) -> ResolvedMcpCard:
    return _resolve_endpoint(
        endpoint_url,
        transport=transport,
        policy=policy,
        server_name=server_name,
        definition_cache=definition_cache,
    )


def resolve_mcp_server_card(
    card: Mapping[str, Any],
    *,
    policy: OutboundNetworkPolicy,
    remote_urls: Sequence[str] | None = None,
    server_name: str | None = None,
    definition_cache: Any = None,
) -> ResolvedMcpCard:
    """Resolve without DNS or connecting; the pinned backend enforces DNS at dial time."""
    selected = frozenset(remote_urls) if remote_urls is not None else None
    if "$schema" in card and card["$schema"] != MCP_SERVER_CARD_V1_SCHEMA_URI:
        raise ValueError("Unsupported MCP Server Card $schema.")
    if not server_name:
        title = _text(card.get("name")) or _text(card.get("title"))
        server_name = re.sub(r"[^a-zA-Z0-9_-]+", "-", title).strip("-") or None
    description = _text(card.get("description"))
    if "remotes" not in card:
        if "$schema" in card:
            raise ValueError("MCP Server Card v1 requires a 'remotes' array.")
        if not (url := _text(card.get("url"))):
            raise ValueError("MCP Server Card did not include a usable remote URL.")
        if selected is not None and url not in selected:
            raise ValueError("The selected remote is no longer available in this MCP Server Card.")
        return _resolve_endpoint(
            url,
            transport="sse" if _text(card.get("transport")).lower() == "sse" else "http",
            policy=policy,
            server_name=server_name,
            description=description,
            definition_cache=definition_cache,
        )

    remotes = card["remotes"]
    if not isinstance(remotes, list):
        raise ValueError("MCP Server Card 'remotes' must be an array.")
    errors: list[ValueError | NetworkPolicyError] = []
    for kind in ("streamable-http", "sse"):
        for remote in remotes:
            if not isinstance(remote, dict) or _text(remote.get("type")).lower() != kind:
                continue
            if not (template := _text(remote.get("url"))):
                continue
            variables = remote.get("variables")
            if not isinstance(variables, dict):
                variables = {}
            try:
                url = _substitute(template, variables)
            except ValueError as exc:
                if selected is None:
                    errors.append(exc)
                continue
            if selected is not None and url not in selected:
                continue
            try:
                return _resolve_endpoint(
                    url,
                    transport="http" if kind == "streamable-http" else "sse",
                    policy=policy,
                    server_name=server_name,
                    definition_cache=definition_cache,
                    description=description,
                    headers=_headers(remote, variables),
                    warnings=tuple(str(exc) for exc in errors),
                )
            except (ValueError, NetworkPolicyError) as exc:
                errors.append(exc)
    if errors:
        raise errors[0]
    if selected is not None:
        raise ValueError("The selected remote is no longer available in this MCP Server Card.")
    raise ValueError("MCP Server Card requires a usable 'streamable-http' or 'sse' remote URL.")


async def fetch_and_resolve_mcp_server_card(
    card_url: str,
    *,
    policy: OutboundNetworkPolicy,
    expected_digest: str | None = None,
    remote_urls: Sequence[str] | None = None,
    server_name: str | None = None,
    definition_cache: Any = None,
) -> ResolvedMcpCard:
    document = await fetch_document(
        card_url,
        policy=policy,
        accept="application/mcp-server-card+json, application/json",
        expected_digest=expected_digest,
    )
    card = json.loads(document.body)
    if not isinstance(card, dict):
        raise ValueError("MCP Server Card must be a JSON object.")
    source = normalize_http_origin(card_url)
    if any(normalize_http_origin(hop) != source for hop in document.redirect_chain):
        policy = policy.for_cross_origin_redirect()
    return resolve_mcp_server_card(
        card,
        policy=policy,
        remote_urls=remote_urls,
        server_name=server_name,
        definition_cache=definition_cache,
    )


def rebuild_edited_mcp_card_settings(
    resolved: ResolvedMcpCard,
    edited_url: str,
    *,
    policy: OutboundNetworkPolicy,
) -> ResolvedMcpCard:
    headers = resolved.settings.headers
    warnings = resolved.warnings
    origin = policy.validate_origin(edited_url)
    if headers and origin != normalize_http_origin(resolved.endpoint_url):
        headers = None
        warnings += ("Dropped card headers because the endpoint origin changed.",)
    return _resolve_endpoint(
        edited_url,
        transport=resolved.transport,
        policy=policy,
        server_name=resolved.server_name,
        definition_cache=resolved.settings.definition_cache,
        description=resolved.settings.description,
        headers=headers,
        warnings=warnings,
    )
