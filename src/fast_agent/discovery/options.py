"""Command-line and slash-command option parsing for native `/discover`."""

from __future__ import annotations

import ipaddress
import re
import shlex
from typing import TYPE_CHECKING, Literal, cast
from urllib.parse import urlsplit

from fast_agent.config.discovery import normalize_discovery_url as normalize_discovery_url
from fast_agent.config.discovery import normalize_registry_search_url
from fast_agent.discovery.models import (
    DISCOVERABLE_KINDS,
    KIND_TO_MEDIA_TYPES,
    DiscoverCommandOptions,
    DiscoveryFederationMode,
    ResourceKind,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

FEDERATION_MODES: frozenset[str] = frozenset({"auto", "referrals", "none"})

_BARE_DOMAIN_PATTERN = re.compile(
    r"^(?:localhost|\[\:\:1\]|[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
    r"(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)+)(?::\d{1,5})?(?:/\S*)?$"
)

DISCOVER_USAGE = (
    "Usage: /discover [url-or-domain] [query] [--kind mcp|skill|doc|a2a|plugin|catalog|registry] "
    "[--registry <url>] [--federation auto|referrals|none] [--follow-referrals] "
    "[--type <media-type>] [--publisher <fqdn>] [--tag <tag>] [--capability <cap>] "
    "[--context <prefix=iri>] [--filter <key=value>] [--page <N>] [--limit <N>] [--json]\n"
    "   or: /discover tools [on|off|status]\n"
    "   or: /discover allow [list|add|remove] [origin]"
)


def is_absolute_http_url(value: str) -> bool:
    parsed = urlsplit(value.strip())
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def looks_like_discovery_url(value: str) -> bool:
    """Return True when ``value`` is an explicit HTTP(S) URL, loopback host, or bare domain."""
    stripped = value.strip()
    if not stripped:
        return False
    if is_absolute_http_url(stripped):
        return True
    if "://" in stripped or any(ch.isspace() for ch in stripped):
        return False
    host_part = stripped.split("/", 1)[0]
    if host_part.startswith("[") and "]" in host_part:
        bracket_host = host_part[1 : host_part.index("]")]
        try:
            ipaddress.ip_address(bracket_host)
            return True
        except ValueError:
            return False
    host_only = host_part.split(":", 1)[0]
    try:
        ipaddress.ip_address(host_only)
        return True
    except ValueError:
        pass
    # Avoid misclassifying pure numeric version tokens like `v1.2` without TLD alpha characters
    if _BARE_DOMAIN_PATTERN.fullmatch(stripped) is None:
        return False
    if host_only.lower() == "localhost" or host_only.lower().endswith(".localhost"):
        return True
    tld = host_only.rsplit(".", 1)[-1]
    return len(tld) >= 2 and tld.isalpha()


def normalize_explicit_registry(value: str) -> str:
    """A pasted referral is an exact endpoint; shorthand hosts default to /search."""
    url = normalize_discovery_url(value)
    return url if urlsplit(url).path.strip("/") else normalize_registry_search_url(url)


def resolve_search_target(
    positional: Sequence[str], *, url: str | None, query: str | None, registry: str | None
) -> tuple[str | None, str | None]:
    if url and registry:
        raise ValueError("Specify a URL or a registry, not both.")
    if not url and not registry and positional and looks_like_discovery_url(positional[0]):
        url = normalize_discovery_url(positional[0])
        positional = positional[1:]
    text = " ".join((query or "", *positional)).strip()
    return url, text or None


def build_ard_filters(
    *,
    kinds: Sequence[str] = (),
    media_types: Sequence[str] = (),
    publishers: Sequence[str] = (),
    tags: Sequence[str] = (),
    capabilities: Sequence[str] = (),
    extra_filters: Sequence[tuple[str, str]] = (),
) -> dict[str, list[str]]:
    """Build deduplicated ARD v0.91 filter map from structured options."""
    merged: dict[str, list[str]] = {}

    def _add(key: str, val: str) -> None:
        cleaned = val.strip()
        if not cleaned:
            return
        bucket = merged.setdefault(key, [])
        if cleaned not in bucket:
            bucket.append(cleaned)

    for key, val in extra_filters:
        _add(key, val)
    for kind in kinds:
        kind_key = kind.strip().lower()
        mts = KIND_TO_MEDIA_TYPES.get(kind_key)
        if mts is None:
            valid = ", ".join(DISCOVERABLE_KINDS)
            raise ValueError(f"kind must be one of: {valid}")
        for mt in mts:
            _add("type", mt)
    for mt in media_types:
        _add("type", mt)
    for pub in publishers:
        _add("publisher", pub)
    for tag in tags:
        _add("tags", tag)
    for cap in capabilities:
        _add("capabilities", cap)
    return merged


def _take_option_value(tokens: list[str], index: int, flag: str) -> tuple[str, int]:
    token = tokens[index]
    prefix = f"{flag}="
    if token.startswith(prefix):
        value = token[len(prefix) :].strip()
        if not value:
            raise ValueError(f"{flag} requires a value")
        return value, index + 1
    if index + 1 >= len(tokens):
        raise ValueError(f"{flag} requires a value")
    value = tokens[index + 1].strip()
    if not value:
        raise ValueError(f"{flag} requires a value")
    return value, index + 2


def _parse_tools_subcommand(tokens: list[str]) -> DiscoverCommandOptions:
    if len(tokens) == 1:
        return DiscoverCommandOptions(subcommand="tools", subcommand_action="status")
    if len(tokens) > 2:
        raise ValueError("Usage: /discover tools [on|off|status]")
    raw = tokens[1].strip().lower()
    if raw in {"status", "show"}:
        return DiscoverCommandOptions(subcommand="tools", subcommand_action="status")
    if raw in {"on", "enable", "true"}:
        return DiscoverCommandOptions(subcommand="tools", subcommand_action="on")
    if raw in {"off", "disable", "false"}:
        return DiscoverCommandOptions(subcommand="tools", subcommand_action="off")
    raise ValueError("Usage: /discover tools [on|off|status]")


def _parse_allow_subcommand(tokens: list[str]) -> DiscoverCommandOptions:
    if len(tokens) == 1:
        return DiscoverCommandOptions(subcommand="allow", subcommand_action="list")
    action = tokens[1].strip().lower()
    if action in {"list", "show", "status"}:
        if len(tokens) > 2:
            raise ValueError("Usage: /discover allow [list|add <origin>|remove <origin>]")
        return DiscoverCommandOptions(subcommand="allow", subcommand_action="list")
    if action == "add":
        if len(tokens) != 3 or not tokens[2].strip():
            raise ValueError("Usage: /discover allow add <https://origin>")
        return DiscoverCommandOptions(
            subcommand="allow",
            subcommand_action="add",
            subcommand_target=tokens[2].strip(),
        )
    if action in {"remove", "rm", "del", "delete"}:
        if len(tokens) != 3 or not tokens[2].strip():
            raise ValueError("Usage: /discover allow remove <https://origin>")
        return DiscoverCommandOptions(
            subcommand="allow",
            subcommand_action="remove",
            subcommand_target=tokens[2].strip(),
        )
    raise ValueError("Usage: /discover allow [list|add <origin>|remove <origin>]")


def parse_discover_arguments(
    arguments: str = "",
    *,
    preset_kind: ResourceKind | None = None,
    allow_empty: bool = True,
) -> DiscoverCommandOptions:
    """Parse slash or CLI argument text into immutable ``DiscoverCommandOptions``."""
    stripped = (arguments or "").strip()
    if not stripped:
        if not allow_empty:
            raise ValueError(DISCOVER_USAGE)
        kinds = (preset_kind,) if preset_kind is not None else ()
        return DiscoverCommandOptions(kinds=kinds)

    tokens = shlex.split(stripped)
    if not tokens:
        if not allow_empty:
            raise ValueError(DISCOVER_USAGE)
        kinds = (preset_kind,) if preset_kind is not None else ()
        return DiscoverCommandOptions(kinds=kinds)

    head_lower = tokens[0].lower()
    if head_lower in {"help", "--help", "-h", "?"} and len(tokens) == 1:
        return DiscoverCommandOptions(subcommand="help")
    if preset_kind is None and head_lower == "tools":
        return _parse_tools_subcommand(tokens)
    if preset_kind is None and head_lower == "allow":
        return _parse_allow_subcommand(tokens)

    federation: DiscoveryFederationMode = "auto"
    follow_referrals = False
    output_json = False
    explicit_url: str | None = None
    explicit_query: str | None = None
    explicit_mode: Literal["url", "query"] | None = None
    registry: str | None = None
    kinds_list: list[ResourceKind] = [preset_kind] if preset_kind is not None else []
    media_types: list[str] = []
    publishers: list[str] = []
    tags: list[str] = []
    capabilities: list[str] = []
    filters: list[tuple[str, str]] = []
    contexts: dict[str, str] = {}
    page = 1
    limit = 10
    positional: list[str] = []

    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in {"--help", "-h"}:
            return DiscoverCommandOptions(subcommand="help")
        if token == "--json":
            output_json = True
            index += 1
            continue
        if token == "--follow-referrals":
            follow_referrals = True
            index += 1
            continue
        if token == "--no-follow-referrals":
            follow_referrals = False
            index += 1
            continue
        if token == "--federation" or token.startswith("--federation="):
            value, index = _take_option_value(tokens, index, "--federation")
            fed_lower = value.lower()
            if fed_lower not in FEDERATION_MODES:
                raise ValueError("federation must be one of: auto, referrals, none")
            federation = cast("DiscoveryFederationMode", fed_lower)
            continue
        if token == "--kind" or token.startswith("--kind="):
            value, index = _take_option_value(tokens, index, "--kind")
            kind_lower = value.lower()
            if kind_lower not in KIND_TO_MEDIA_TYPES:
                valid = ", ".join(DISCOVERABLE_KINDS)
                raise ValueError(f"kind must be one of: {valid}")
            typed_kind = cast("ResourceKind", kind_lower)
            if typed_kind not in kinds_list:
                kinds_list.append(typed_kind)
            continue
        if token == "--type" or token.startswith("--type="):
            value, index = _take_option_value(tokens, index, "--type")
            if value not in media_types:
                media_types.append(value)
            continue
        if token == "--publisher" or token.startswith("--publisher="):
            value, index = _take_option_value(tokens, index, "--publisher")
            if value not in publishers:
                publishers.append(value)
            continue
        if token == "--tag" or token.startswith("--tag="):
            value, index = _take_option_value(tokens, index, "--tag")
            if value not in tags:
                tags.append(value)
            continue
        if token == "--capability" or token.startswith("--capability="):
            value, index = _take_option_value(tokens, index, "--capability")
            if value not in capabilities:
                capabilities.append(value)
            continue
        if token == "--context" or token.startswith("--context="):
            value, index = _take_option_value(tokens, index, "--context")
            prefix_key, sep, iri = value.partition("=")
            if not sep or not prefix_key.strip() or not iri.strip():
                raise ValueError("--context must be in prefix=iri format")
            contexts[prefix_key.strip()] = iri.strip()
            continue
        if token == "--filter" or token.startswith("--filter="):
            value, index = _take_option_value(tokens, index, "--filter")
            fkey, sep, fval = value.partition("=")
            if not sep or not fkey.strip() or not fval.strip():
                raise ValueError("--filter must be in key=value format")
            pair = (fkey.strip(), fval.strip())
            if pair not in filters:
                filters.append(pair)
            continue
        if token in {"--registry", "-r"} or token.startswith("--registry="):
            flag = "-r" if token == "-r" else "--registry"
            value, index = _take_option_value(tokens, index, flag)
            registry = normalize_explicit_registry(value)
            continue
        if token == "--url" or token.startswith("--url="):
            value, index = _take_option_value(tokens, index, "--url")
            explicit_url = normalize_discovery_url(value)
            explicit_mode = "url"
            continue
        if token == "--query" or token.startswith("--query="):
            value, index = _take_option_value(tokens, index, "--query")
            explicit_query = value
            if explicit_mode is None:
                explicit_mode = "query"
            continue
        if token == "--page" or token.startswith("--page="):
            value, index = _take_option_value(tokens, index, "--page")
            try:
                page = int(value)
            except ValueError as exc:
                raise ValueError("--page must be a positive integer") from exc
            if page < 1:
                raise ValueError("--page must be >= 1")
            continue
        if token == "--limit" or token.startswith("--limit="):
            value, index = _take_option_value(tokens, index, "--limit")
            try:
                limit = int(value)
            except ValueError as exc:
                raise ValueError("--limit must be a positive integer") from exc
            limit = max(1, min(50, limit))
            continue
        if token.startswith("-"):
            raise ValueError(f"Unknown option: {token}")
        positional.append(token)
        index += 1

    url, query = resolve_search_target(
        positional, url=explicit_url, query=explicit_query, registry=registry
    )
    if not allow_empty and url is None and not query:
        raise ValueError(DISCOVER_USAGE)

    if follow_referrals and federation == "none":
        federation = "referrals"

    return DiscoverCommandOptions(
        subcommand="browse",
        url=url,
        query=query,
        registry=registry,
        kinds=tuple(kinds_list),
        media_types=tuple(media_types),
        publishers=tuple(publishers),
        tags=tuple(tags),
        capabilities=tuple(capabilities),
        filters=tuple(filters),
        contexts=tuple(contexts.items()),
        federation=federation,
        follow_referrals=follow_referrals,
        page=page,
        limit=limit,
        output_json=output_json,
        explicit_mode=explicit_mode,
    )
