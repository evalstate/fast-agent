"""Markdown renderers for ``/discover`` (non-TUI, ACP, CLI, and admin subcommands).

The intent grouping, badge vocabulary and follow-up commands defined here are shared
with the live ``DiscoverySheet`` so the sheet, Markdown and JSON outputs show the same
sections in the same order with the same (written-out) badges.
"""

from __future__ import annotations

import re
import shlex
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from fast_agent.discovery.models import (
    MCP_SERVER_LEGACY_MEDIA_TYPES,
    normalize_content_media_type,
)
from fast_agent.discovery.options import DISCOVER_USAGE
from fast_agent.net import normalize_http_origin
from fast_agent.utils.markdown import escape_markdown_text, markdown_code_span

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from fast_agent.discovery.models import (
        DiscoveredResource,
        DiscoverySnapshot,
        DiscoverySourceRef,
        ResourceKind,
    )

type DiscoverySectionKey = Literal["mcp", "skill", "a2a", "doc", "catalog", "other"]

DISCOVERY_SECTIONS: tuple[tuple[DiscoverySectionKey, str], ...] = (
    ("mcp", "Connect (MCP)"),
    ("skill", "Skills"),
    ("a2a", "Agents"),
    ("doc", "Docs"),
    ("catalog", "Catalogs"),
    ("other", "Other"),
)
"""Fixed intent-grouped section order shared by the sheet and Markdown renderer."""

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_SAFE_URL_CHARS = re.compile(r"^[^\s\x00-\x1f\x7f]+$")


def section_for_kind(kind: ResourceKind) -> DiscoverySectionKey:
    """Map a resource kind onto its intent section (registries are rendered separately)."""
    if kind in ("mcp", "skill", "a2a", "doc", "catalog"):
        return kind
    return "other"


def resource_endpoint_url(resource: DiscoveredResource) -> str | None:
    """Return the resolved service endpoint URL if distinct or stored in metadata."""
    meta_ep = (resource.metadata or {}).get("endpoint_url")
    if isinstance(meta_ep, str) and meta_ep.strip():
        return meta_ep.strip()
    return None


def resource_host(resource: DiscoveredResource) -> str:
    """Return the lowercase host that serves the resource (endpoint URL, artifact URL, else origin)."""
    for candidate in (
        resource_endpoint_url(resource),
        resource.artifact.url,
        resource.fetch_origin,
    ):
        if candidate:
            host = urlsplit(candidate).hostname
            if host:
                return host.lower()
    return ""


def url_host(url: str | None) -> str:
    if not url:
        return ""
    return (urlsplit(url).hostname or "").lower()


def digest_words(resource: DiscoveredResource) -> str:
    """Written-out integrity badge (never implies endorsement)."""
    return {
        "verified": "digest verified",
        "present": "digest declared",
        "none": "no digest",
        "invalid": "invalid digest",
    }[resource.digest_state]


def auth_words(resource: DiscoveredResource) -> str:
    return {"none": "", "oauth": "oauth", "key": "key"}[resource.auth_hint]


def party_words(resource: DiscoveredResource) -> str:
    """``first-party`` only when the discovery layer established it; never from metadata."""
    if resource.first_party:
        return "first-party"
    host = resource_host(resource)
    return f"third-party: {host}" if host else "third-party"


def is_mcp_card(resource: DiscoveredResource) -> bool:
    media = normalize_content_media_type(resource.artifact.media_type)
    return (
        resource.kind == "mcp"
        and media in MCP_SERVER_LEGACY_MEDIA_TYPES
        and (media != "application/mcp+json" or bool(resource.artifact.digest))
    )


def source_words(source: DiscoverySourceRef) -> str:
    method = source.method.replace("_", " ")
    label = source.title or source.kind.replace("_", " ")
    text = f"{label} ({method})"
    if source.configured_not_advertised:
        text += " · configured, not advertised by site"
    return text


def provenance_words(resource: DiscoveredResource) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for source in resource.sources:
        words = source_words(source)
        if words not in seen:
            seen.add(words)
            out.append(words)
    return out


def safe_command_url(url: str | None) -> str | None:
    """Return a shell-quoted absolute http(s) URL, or ``None`` if unusable in a command."""
    if not url or not _SAFE_URL_CHARS.fullmatch(url):
        return None
    try:
        normalize_http_origin(url)
    except ValueError:
        return None
    return shlex.quote(url)


def follow_up_commands(resource: DiscoveredResource, *, query: str | None = None) -> list[str]:
    """Ready-to-run follow-ups built only from validated structured fields.

    The printed command is a convenience: running it re-resolves the resource rather than
    trusting any string copied from remote metadata.
    """
    if not resource.is_actionable:
        return []
    if resource.kind == "registry":
        endpoint = safe_command_url(resource.resolved_registry_search_url)
        if endpoint is None:
            return []
        suffix = f" {shlex.quote(query)}" if query and query.strip() else ""
        return [f"/discover --registry {endpoint}{suffix}"]
    url = safe_command_url(resource.artifact.url)
    if url is None:
        return []
    if resource.kind == "mcp" and not is_mcp_card(resource):
        return [f"/connect {url}"]
    if resource.kind == "a2a":
        return [f"/discover {url}", f"/a2a connect {url}"]
    return [f"/discover {url}"]


def clean_text(value: str | None) -> str:
    """Strip control characters from untrusted remote text."""
    if not value:
        return ""
    return _CONTROL_CHARS.sub("", value.replace("\r\n", "\n").replace("\r", "\n"))


def _one_line(value: str | None, *, limit: int = 240) -> str:
    collapsed = " ".join(clean_text(value).split())
    if len(collapsed) > limit:
        collapsed = collapsed[: limit - 1].rstrip() + "…"
    return escape_markdown_text(collapsed).replace("<", "&lt;").replace(">", "&gt;")


def resource_badges(resource: DiscoveredResource) -> list[str]:
    badges = [party_words(resource), digest_words(resource)]
    if auth := auth_words(resource):
        badges.append(auth)
    if resource.is_referral:
        badges.append("referral")
    if not resource.is_actionable:
        badges.append("not actionable")
    return badges


def _render_resource(resource: DiscoveredResource, *, query: str | None) -> list[str]:
    name = _one_line(resource.name) or _one_line(resource.identifier) or "(unnamed)"
    head = f"- **{name}**"
    facts: list[str] = []
    if resource.version:
        facts.append(f"v{_one_line(resource.version, limit=40)}")
    if resource.score is not None:
        facts.append(f"score {resource.score:.2f}")
    if facts:
        head += f" ({', '.join(facts)})"
    if description := _one_line(resource.description):
        head += f" — {description}"
    lines = [head]
    lines.append(
        "  - " + " · ".join(markdown_code_span(badge) for badge in resource_badges(resource))
    )
    if resource.identifier and resource.identifier != resource.name:
        lines.append(f"  - id: {markdown_code_span(clean_text(resource.identifier))}")
    if resource.publisher:
        lines.append(f"  - publisher: {_one_line(resource.publisher, limit=80)} (self-declared)")
    target_url = (
        resource.resolved_registry_search_url
        if resource.kind == "registry"
        else resource.artifact.url
    )
    ep_url = resource_endpoint_url(resource)
    if ep_url and ep_url != target_url:
        lines.append(f"  - endpoint: {markdown_code_span(clean_text(ep_url))}")
    if target_url:
        lines.append(f"  - url: {markdown_code_span(clean_text(target_url))}")
    elif resource.artifact.inline_data is not None:
        lines.append("  - url: (inline data)")
    if provenance := provenance_words(resource):
        lines.append(f"  - found via: {_one_line('; '.join(provenance))}")
    for diag in resource.diagnostics:
        lines.append(f"  - {diag.level}: {_one_line(diag.message)}")
    commands = follow_up_commands(resource, query=query)
    if commands:
        lines.append("  - next: " + " · ".join(markdown_code_span(cmd) for cmd in commands))
    return lines


def _matches_featured(hit: DiscoveredResource, featured: Sequence[DiscoveredResource]) -> bool:
    for item in featured:
        if hit.identifier and item.identifier == hit.identifier and item.version == hit.version:
            return True
        if hit.artifact.url and item.artifact.url == hit.artifact.url:
            return True
    return False


def render_discovery_snapshot_markdown(snapshot: DiscoverySnapshot) -> str:
    """Render a site storefront or registry search snapshot as Markdown."""
    lines: list[str] = [f"## Discover · {_one_line(snapshot.target)}", ""]
    scope = "site storefront" if snapshot.mode == "site" else "registry search"
    header = [f"scope: {scope}"]
    if snapshot.query:
        header.append(f"query: {markdown_code_span(clean_text(snapshot.query))}")
    lines.append(" · ".join(header))
    if snapshot.origins_contacted:
        hosts = ", ".join(url_host(origin) or origin for origin in snapshot.origins_contacted)
        lines.extend(["", f"talked to: {escape_markdown_text(hosts)}"])
    if snapshot.parent_site_url:
        lines.extend(["", f"parent site: <{clean_text(snapshot.parent_site_url)}>"])
    for notice in snapshot.private_origin_notices:
        lines.extend(["", f"> ⚠ {notice.markdown_notice()}"])
    lines.append("")

    featured = [r for r in snapshot.resources if r.kind != "registry"]
    advertised_registries = [r for r in snapshot.resources if r.kind == "registry"]
    any_section = False
    for key, title in DISCOVERY_SECTIONS:
        items = [r for r in featured if section_for_kind(r.kind) == key]
        if not items:
            continue
        any_section = True
        lines.append(f"### {title} ({len(items)})")
        for resource in items:
            lines.extend(_render_resource(resource, query=snapshot.query))
            if _matches_featured(resource, snapshot.registry_results):
                lines.append("  - also in registry")
        lines.append("")
    if snapshot.mode == "site" and not any_section:
        message = (
            "No local matches in this site."
            if snapshot.query
            else "Nothing advertised by this site."
        )
        lines.extend([f"_{message}_", ""])
    if snapshot.mode == "site":
        empty = [
            title
            for key, title in DISCOVERY_SECTIONS
            if key != "other" and not any(section_for_kind(r.kind) == key for r in featured)
        ]
        if empty and any_section:
            label = "No local matches in" if snapshot.query else "Nothing advertised for"
            lines.extend([f"_{label}: {', '.join(empty).lower()}._", ""])

    results = [
        r
        for r in snapshot.registry_results
        if not r.is_referral and not _matches_featured(r, featured)
    ]
    referrals = [r for r in snapshot.registry_results if r.is_referral]
    if snapshot.registry_results or snapshot.mode == "search":
        page_info = f"page {snapshot.page}"
        if snapshot.has_more:
            page_info += ", more available"
        query_part = (
            f" · {markdown_code_span(clean_text(snapshot.query))}" if snapshot.query else ""
        )
        lines.append(f"### Registry results{query_part} ({len(results)} · {page_info})")
        if results:
            for resource in results:
                lines.extend(_render_resource(resource, query=snapshot.query))
        else:
            lines.append("_No matching results._")
        if snapshot.has_more:
            lines.append(f"- next page: add `--page {snapshot.page + 1}`")
        lines.append("")

    registries = {
        r.resolved_registry_search_url or r.resource_id: r
        for r in (*advertised_registries, *snapshot.registries, *referrals)
    }
    if registries:
        lines.append(f"### Registries & referrals ({len(registries)})")
        for resource in registries.values():
            lines.extend(_render_resource(resource, query=snapshot.query))
        lines.append("")

    if snapshot.probes:
        lines.append(f"### Probes ({len(snapshot.probes)})")
        for probe in snapshot.probes:
            detail = f" — {_one_line(probe.detail)}" if probe.detail else ""
            count = f" · {probe.item_count} items" if probe.item_count else ""
            lines.append(
                f"- {markdown_code_span(probe.status)} {_one_line(probe.label)}{count}: "
                f"{markdown_code_span(clean_text(probe.url))}{detail}"
            )
        lines.append("")

    if snapshot.diagnostics:
        lines.append(f"### Diagnostics ({len(snapshot.diagnostics)})")
        for diag in snapshot.diagnostics:
            where = f" ({markdown_code_span(clean_text(diag.url))})" if diag.url else ""
            lines.append(
                f"- **{diag.level}** {markdown_code_span(diag.code)}: {_one_line(diag.message)}{where}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_discover_help_markdown() -> str:
    usage = "\n".join(f"    {line.strip()}" for line in DISCOVER_USAGE.splitlines())
    return "\n".join(
        [
            "## /discover",
            "",
            (
                "Browse what a site publishes (MCP servers, skills, agents, docs, catalogs) or search "
                "Agent Resource Discovery registries. Browsing is read-only; connecting, installing "
                "and adding to the draft are separate, explicit actions."
            ),
            "",
            usage,
            "",
            "### Examples",
            "- `/discover huggingface.co` — site storefront",
            "- `/discover huggingface.co flux` — filter the site and search its registry",
            "- `/discover weather forecast` — search configured registries",
            "- `/discover --kind skill pdf` — only skills",
            "- `/mcp discover`, `/skills discover` — same browser, kind preset",
            "",
            "### Admin",
            "- `/discover tools [on|off|status]` — expose `discover_*` model tools",
            "- `/discover allow [list|add|remove] <https://origin>` — private origin allowlist",
            "",
            (
                "Queries to third-party registries are disclosures: in the interactive sheet the "
                "first query to a new origin asks for confirmation."
            ),
        ]
    )


def _config_line(config_path: Path | None) -> str:
    if config_path is None:
        return "config: (no config file; settings apply to this session only)"
    return f"config: {markdown_code_span(str(config_path))}"


def render_discover_tools_status_markdown(
    *,
    enabled: bool,
    tool_names: Sequence[str],
    config_path: Path | None,
) -> str:
    state = "enabled" if enabled else "disabled"
    lines = [
        "## Discover model tools",
        "",
        f"status: **{state}**",
        "tools: " + (", ".join(markdown_code_span(name) for name in tool_names) or "(none)"),
        _config_line(config_path),
        "",
        "Toggle with `/discover tools on` or `/discover tools off` (interactive only).",
    ]
    return "\n".join(lines)


def render_discover_allow_markdown(
    *,
    origins: Sequence[str],
    allow_local: bool,
    config_path: Path | None,
    action_note: str | None = None,
) -> str:
    lines = ["## Discover private origin allowlist", ""]
    if action_note:
        lines.extend([escape_markdown_text(action_note), ""])
    if origins:
        lines.extend(f"- {markdown_code_span(origin)}" for origin in sorted(origins))
    else:
        lines.append("_No private origins allowlisted._")
    lines.extend(
        [
            "",
            f"loopback (allow_local): **{'allowed' if allow_local else 'blocked'}**",
            _config_line(config_path),
            "",
            (
                "Manage with `/discover allow add <https://origin>` and "
                "`/discover allow remove <https://origin>` (interactive only)."
            ),
        ]
    )
    return "\n".join(lines)


__all__ = [
    "DISCOVERY_SECTIONS",
    "DiscoverySectionKey",
    "auth_words",
    "clean_text",
    "digest_words",
    "follow_up_commands",
    "is_mcp_card",
    "party_words",
    "provenance_words",
    "render_discover_allow_markdown",
    "render_discover_help_markdown",
    "render_discover_tools_status_markdown",
    "render_discovery_snapshot_markdown",
    "resource_badges",
    "resource_endpoint_url",
    "resource_host",
    "safe_command_url",
    "section_for_kind",
    "source_words",
    "url_host",
]
