"""Immutable domain models, media-type taxonomy, options, and streaming events for native discovery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from fast_agent.config.discovery import normalize_ard_service_url, normalize_registry_search_url
from fast_agent.net import normalize_http_origin

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fast_agent.net import PrivateOriginNotice

ResourceKind = Literal["mcp", "skill", "doc", "catalog", "registry", "a2a", "plugin", "unknown"]
DiscoveryScopeMode = Literal["site", "site_registry", "configured_registries"]
DiscoveryFederationMode = Literal["auto", "none", "referrals"]
DiscoverySourceKind = Literal[
    "ard_manifest",
    "ai_catalog",
    "agent_skills",
    "mcp_card",
    "a2a_card",
    "llms_txt",
    "jsonld",
    "direct",
    "ard_search",
    "configured_site",
]
DiscoverySourceMethod = Literal[
    "direct",
    "link_header",
    "html_link",
    "well_known",
    "inline_jsonld",
    "catalog",
    "search",
    "referral",
    "configured",
]
DiscoveryScopeLevel = Literal["page", "origin", "registry", "configured"]
ProbeStatus = Literal["running", "ok", "empty", "not_found", "slow", "blocked", "error"]
DigestState = Literal["verified", "present", "none", "invalid"]
AuthHint = Literal["none", "oauth", "key"]

ARD_MANIFEST_MEDIA_TYPE = "application/ard+json"
AI_CATALOG_MEDIA_TYPE = "application/ai-catalog+json"
AI_CATALOG_LEGACY_MEDIA_TYPE = "application/vnd.ai-catalog+json"
AI_REGISTRY_MEDIA_TYPE = "application/ai-registry+json"
AI_REGISTRY_LEGACY_MEDIA_TYPE = "application/ard-registry+json"

MCP_SERVER_MEDIA_TYPE = "application/mcp-server-card+json"
MCP_SERVER_LEGACY_MEDIA_TYPES: frozenset[str] = frozenset(
    {
        MCP_SERVER_MEDIA_TYPE,
        "application/mcp+json",
        "application/vnd.mcp.server-card+json",
    }
)

AGENT_SKILLS_SCHEMA_URI = "https://schemas.agentskills.io/discovery/0.2.0/schema.json"
AGENT_SKILLS_JSON_MEDIA_TYPE = "application/agent-skills+json"
AGENT_SKILLS_MARKDOWN_MEDIA_TYPE = "application/agent-skills+md"
AGENT_SKILLS_ZIP_MEDIA_TYPE = "application/agent-skills+zip"
AGENT_SKILLS_GZIP_MEDIA_TYPE = "application/agent-skills+gzip"
AI_SKILL_LEGACY_MEDIA_TYPE = "application/ai-skill"

A2A_AGENT_CARD_MEDIA_TYPE = "application/a2a-agent-card+json"
A2A_LEGACY_MEDIA_TYPES: frozenset[str] = frozenset(
    {
        A2A_AGENT_CARD_MEDIA_TYPE,
        "application/agent-card+json",
        "application/vnd.a2a.agent-card+json",
    }
)

AGENT_PLUGIN_ZIP_MEDIA_TYPE = "application/agent-plugin+zip"
AGENT_PLUGIN_GZIP_MEDIA_TYPE = "application/agent-plugin+gzip"

LLMS_TXT_MEDIA_TYPE = "text/llms.txt"
OPENAPI_JSON_MEDIA_TYPE = "application/vnd.oai.openapi+json"
DOCUMENT_MEDIA_TYPES: frozenset[str] = frozenset(
    {
        "text/plain",
        "text/markdown",
        LLMS_TXT_MEDIA_TYPE,
        "application/json",
        OPENAPI_JSON_MEDIA_TYPE,
    }
)

KIND_TO_MEDIA_TYPES: dict[str, tuple[str, ...]] = {
    "mcp": (
        MCP_SERVER_MEDIA_TYPE,
        "application/mcp+json",
        "application/vnd.mcp.server-card+json",
    ),
    "skill": (
        AGENT_SKILLS_JSON_MEDIA_TYPE,
        AGENT_SKILLS_MARKDOWN_MEDIA_TYPE,
        AGENT_SKILLS_ZIP_MEDIA_TYPE,
        AGENT_SKILLS_GZIP_MEDIA_TYPE,
        AI_SKILL_LEGACY_MEDIA_TYPE,
    ),
    "doc": (
        LLMS_TXT_MEDIA_TYPE,
        "text/markdown",
        "text/plain",
        OPENAPI_JSON_MEDIA_TYPE,
        "application/json",
    ),
    "a2a": (
        A2A_AGENT_CARD_MEDIA_TYPE,
        "application/agent-card+json",
        "application/vnd.a2a.agent-card+json",
    ),
    "plugin": (
        AGENT_PLUGIN_ZIP_MEDIA_TYPE,
        AGENT_PLUGIN_GZIP_MEDIA_TYPE,
    ),
    "catalog": (
        AI_CATALOG_MEDIA_TYPE,
        AI_CATALOG_LEGACY_MEDIA_TYPE,
        ARD_MANIFEST_MEDIA_TYPE,
    ),
    "registry": (
        AI_REGISTRY_MEDIA_TYPE,
        AI_REGISTRY_LEGACY_MEDIA_TYPE,
    ),
}

DISCOVERABLE_KINDS: tuple[ResourceKind, ...] = (
    "mcp",
    "skill",
    "doc",
    "a2a",
    "plugin",
    "catalog",
    "registry",
)


def normalize_content_media_type(content_type: str | None) -> str:
    """Normalize a Content-Type or mediaType string, respecting Agent Skills profile parameter."""
    if not content_type:
        return ""
    parts = [segment.strip() for segment in content_type.split(";") if segment.strip()]
    if not parts:
        return ""
    base = parts[0].lower()
    if base == "text/markdown":
        for param in parts[1:]:
            key, sep, val = param.partition("=")
            if sep and key.strip().lower() == "profile":
                cleaned = val.strip().strip('"').strip("'").lower()
                if "urn:air:agent-skills" in cleaned:
                    return AGENT_SKILLS_MARKDOWN_MEDIA_TYPE
    return base


def media_type_to_kind(media_type: str | None) -> ResourceKind:
    """Classify a normalized media type into its canonical ``ResourceKind``."""
    norm = normalize_content_media_type(media_type)
    if not norm or norm in {"invalid", "unsupported"}:
        return "unknown"
    if norm in MCP_SERVER_LEGACY_MEDIA_TYPES:
        return "mcp"
    if norm in {
        AGENT_SKILLS_JSON_MEDIA_TYPE,
        AGENT_SKILLS_MARKDOWN_MEDIA_TYPE,
        AGENT_SKILLS_ZIP_MEDIA_TYPE,
        AGENT_SKILLS_GZIP_MEDIA_TYPE,
        AI_SKILL_LEGACY_MEDIA_TYPE,
    }:
        return "skill"
    if norm in A2A_LEGACY_MEDIA_TYPES:
        return "a2a"
    if norm in {AGENT_PLUGIN_ZIP_MEDIA_TYPE, AGENT_PLUGIN_GZIP_MEDIA_TYPE}:
        return "plugin"
    if norm in {AI_CATALOG_MEDIA_TYPE, AI_CATALOG_LEGACY_MEDIA_TYPE, ARD_MANIFEST_MEDIA_TYPE}:
        return "catalog"
    if norm in {AI_REGISTRY_MEDIA_TYPE, AI_REGISTRY_LEGACY_MEDIA_TYPE}:
        return "registry"
    if norm in DOCUMENT_MEDIA_TYPES:
        return "doc"
    return "unknown"


def kind_badge_label(kind: ResourceKind) -> str:
    """Short UI badge label for a ``ResourceKind``."""
    return {
        "mcp": "MCP",
        "skill": "skill",
        "doc": "doc",
        "a2a": "agent",
        "plugin": "plugin",
        "catalog": "catalog",
        "registry": "registry",
        "unknown": "other",
    }[kind]


@dataclass(frozen=True, slots=True)
class DiscoverySourceRef:
    """Provenance of a document, manifest, or search endpoint that advertised a resource."""

    kind: DiscoverySourceKind
    method: DiscoverySourceMethod
    document_url: str
    title: str
    scope: DiscoveryScopeLevel = "origin"
    configured_not_advertised: bool = False


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    """Verified or verifiable remote/inline resource payload reference."""

    url: str | None
    inline_data: Mapping[str, Any] | None
    media_type: str
    raw_media_type: str
    digest: str | None = None
    expected_name: str | None = None
    is_search_endpoint: bool = False
    # Only these resolved remotes belong to the selected row of a fetched card.
    remote_urls: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class DiscoveryDiagnostic:
    """Structured diagnostic emitted during probing, parsing, or search."""

    level: Literal["info", "warning", "error"]
    code: str
    message: str
    url: str | None = None


@dataclass(frozen=True, slots=True)
class DiscoveredResource:
    """Single immutable resource representation across URL inspection, catalogs, and ARD search."""

    resource_id: str
    name: str
    kind: ResourceKind
    description: str
    artifact: ArtifactRef
    sources: tuple[DiscoverySourceRef, ...]
    fetch_origin: str
    identifier: str | None = None
    version: str | None = None
    publisher: str | None = None
    score: float | None = None
    is_referral: bool = False
    first_party: bool = False
    auth_hint: AuthHint = "none"
    digest_state: DigestState = "none"
    metadata: Mapping[str, Any] | None = None
    diagnostics: tuple[DiscoveryDiagnostic, ...] = ()

    @property
    def target_origin(self) -> str | None:
        if not self.artifact.url:
            return None
        return normalize_http_origin(self.artifact.url)

    @property
    def resolved_registry_search_url(self) -> str | None:
        if self.kind != "registry" or not self.artifact.url:
            return None
        rewritten = normalize_ard_service_url(self.artifact.url.strip())
        if self.artifact.is_search_endpoint or self.is_referral:
            return rewritten
        return normalize_registry_search_url(rewritten)

    @property
    def is_actionable(self) -> bool:
        if self.digest_state == "invalid" or self.kind in {"unknown", "plugin"}:
            return False
        if self.artifact.remote_urls == ():
            return False  # No resolvable remotes in the fetched card.
        return self.artifact.url is not None or self.artifact.inline_data is not None


@dataclass(frozen=True, slots=True)
class ProbeRecord:
    """Per-endpoint probe status for transparent disclosure and progressive UI."""

    url: str
    label: str
    status: ProbeStatus
    item_count: int = 0
    detail: str = ""


@dataclass(frozen=True, slots=True)
class DiscoverySnapshot:
    """Immutable snapshot of site inspection, registry search, or combined storefront state."""

    mode: Literal["site", "search"]
    target: str
    query: str | None = None
    resources: tuple[DiscoveredResource, ...] = ()
    registries: tuple[DiscoveredResource, ...] = ()
    registry_results: tuple[DiscoveredResource, ...] = ()
    sources: tuple[DiscoverySourceRef, ...] = ()
    probes: tuple[ProbeRecord, ...] = ()
    origins_contacted: tuple[str, ...] = ()
    diagnostics: tuple[DiscoveryDiagnostic, ...] = ()
    private_origin_notices: tuple[PrivateOriginNotice, ...] = ()
    page: int = 1
    page_size: int = 10
    has_more: bool = False
    next_page_token: str | None = None
    parent_site_url: str | None = None


@dataclass(frozen=True, slots=True)
class ProbeStartedEvent:
    url: str
    label: str
    snapshot: DiscoverySnapshot


@dataclass(frozen=True, slots=True)
class SnapshotUpdatedEvent:
    reason: str
    snapshot: DiscoverySnapshot


@dataclass(frozen=True, slots=True)
class ProbeFinishedEvent:
    probe: ProbeRecord
    snapshot: DiscoverySnapshot


type SiteStreamEvent = ProbeStartedEvent | SnapshotUpdatedEvent | ProbeFinishedEvent


@dataclass(frozen=True, slots=True)
class DiscoverCommandOptions:
    """Normalized parsed arguments for `/discover`, `/mcp discover`, `/skills discover`, and CLI."""

    subcommand: Literal["browse", "tools", "allow", "help"] = "browse"
    subcommand_action: str | None = None
    subcommand_target: str | None = None
    url: str | None = None
    query: str | None = None
    registry: str | None = None
    kinds: tuple[ResourceKind, ...] = ()
    media_types: tuple[str, ...] = ()
    publishers: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    filters: tuple[tuple[str, str], ...] = ()
    contexts: tuple[tuple[str, str], ...] = ()
    federation: DiscoveryFederationMode = "auto"
    follow_referrals: bool = False
    page: int = 1
    limit: int = 10
    output_json: bool = False
    explicit_mode: Literal["url", "query"] | None = None
