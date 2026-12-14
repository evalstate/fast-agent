"""Discovery settings, legacy plugin config fallback, and YAML persistence."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field

from fast_agent.net.policy import (
    is_loopback_hostname as is_loopback_host,
)
from fast_agent.net.policy import (
    normalize_http_origin,
    normalize_private_https_origin,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fast_agent.config.settings import Settings

DEFAULT_DISCOVERY_START_URL = "https://huggingface.co"
DEFAULT_HF_DISCOVER_BASE_URL = "https://huggingface-hf-discover.hf.space"
DEFAULT_ARD_REGISTRY_URL = f"{DEFAULT_HF_DISCOVER_BASE_URL}/search"
LEGACY_EVALSTATE_HF_SPACE_PREFIX = "https://evalstate-hf-discover.hf.space"

_ARD_SERVICE_URL_REWRITES: tuple[tuple[str, str], ...] = (
    (LEGACY_EVALSTATE_HF_SPACE_PREFIX, DEFAULT_HF_DISCOVER_BASE_URL),
)

DiscoveryLiveSearchMode = Literal["same-site", "explicit", "off"]
DiscoveryPresetEntryKind = Literal["site", "catalog", "ard_search"]


@dataclass(frozen=True, slots=True)
class DiscoveryEndpointPreset:
    """Curated discovery starting point (site hub, AI Catalog, or ARD /search endpoint)."""

    url: str
    label: str
    description: str
    entry_kind: DiscoveryPresetEntryKind = "site"
    aliases: tuple[str, ...] = ()


DEFAULT_DISCOVERY_PRESETS: tuple[DiscoveryEndpointPreset, ...] = (
    DiscoveryEndpointPreset(
        url="https://huggingface.co",
        label="huggingface.co",
        description="Hugging Face Hub — MCP server, Agent Skills & ARD search",
        entry_kind="site",
        aliases=("hf", "huggingface"),
    ),
    DiscoveryEndpointPreset(
        url="https://developers.cloudflare.com",
        label="developers.cloudflare.com",
        description="Cloudflare — 7 MCP servers, 25 Agent Skills, OpenAPI & llms.txt",
        entry_kind="site",
        aliases=("cloudflare",),
    ),
    DiscoveryEndpointPreset(
        url="https://ai-catalog.outshift.io/.well-known/ai-catalog.json",
        label="AGNTCY Directory",
        description="AGNTCY / Outshift AI Catalog — A2A agents, MCP servers & skills",
        entry_kind="catalog",
        aliases=("agntcy", "agntcy.org", "agntcy.com", "outshift", "ai-catalog.outshift.io"),
    ),
    DiscoveryEndpointPreset(
        url="https://agent-card.github.io/awesome-ai-catalogs/ai-catalog.json",
        label="Awesome AI Catalogs",
        description="Curated directory of 28 public AI Catalogs across MCP, A2A & Skills",
        entry_kind="catalog",
        aliases=("awesome-ai-catalogs", "agent-card.github.io"),
    ),
    DiscoveryEndpointPreset(
        url=DEFAULT_ARD_REGISTRY_URL,
        label="Hugging Face ARD Search",
        description="Query indexed Spaces, MCP servers & skills via POST /search",
        entry_kind="ard_search",
        aliases=("hf-discover", "ard"),
    ),
)


def normalize_discovery_url(value: str) -> str:
    """Accept HTTP(S) URLs and bare hosts, defaulting to HTTPS outside loopback."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("URL cannot be empty.")
    if "://" not in cleaned:
        host = urlsplit(f"//{cleaned}").hostname or ""
        scheme = "http" if is_loopback_host(host) else "https"
        cleaned = f"{scheme}://{cleaned}"
    normalize_http_origin(cleaned)
    return cleaned


def normalize_ard_service_url(url: str) -> str:
    """Rewrite legacy ARD service URL prefixes to their canonical equivalents."""
    cleaned = url.strip()
    lower = cleaned.lower()
    for old_prefix, new_prefix in _ARD_SERVICE_URL_REWRITES:
        if lower == old_prefix or lower.startswith(tuple(old_prefix + c for c in "/?#:")):
            return f"{new_prefix}{cleaned[len(old_prefix) :]}"
    return cleaned


def normalize_registry_search_url(url: str) -> str:
    """Normalize a configured ARD registry URL and ensure a trailing ``/search`` path."""
    with_scheme = normalize_discovery_url(url)
    rewritten = normalize_ard_service_url(with_scheme)
    parsed = urlsplit(rewritten)
    path = parsed.path.rstrip("/")
    if not path.endswith("/search"):
        path = f"{path}/search"
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))


def normalize_private_origin(value: str) -> str:
    """Validate and canonicalize an exact private HTTPS origin for the allowlist."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Origin or hostname cannot be empty.")
    return normalize_private_https_origin(cleaned)


def _extract_loopback_origin(value: str) -> str | None:
    try:
        origin = normalize_http_origin(normalize_discovery_url(value))
    except ValueError:
        return None
    return origin if is_loopback_host(urlsplit(origin).hostname or "") else None


class DiscoverySiteSettings(BaseModel):
    """Per-site discovery configuration (e.g., provider-default ARD registry)."""

    registry: str | None = None
    """Optional ARD registry URL associated with this site (None disables a built-in default)."""

    configured_not_advertised: bool = True
    """Label this site registry as configured locally rather than advertised by the site."""

    model_config = ConfigDict(extra="ignore")


def default_discovery_sites() -> dict[str, DiscoverySiteSettings]:
    """Return built-in provider-default site mappings."""
    return {
        "huggingface.co": DiscoverySiteSettings(
            registry=DEFAULT_ARD_REGISTRY_URL,
            configured_not_advertised=True,
        ),
    }


class DiscoverySettings(BaseModel):
    """Native ``/discover`` registry, site, and network policy configuration."""

    default_url: str | None = None
    """Default site/catalog URL opened by bare ``/discover`` (effective default: https://huggingface.co)."""

    registries: list[str] = Field(default_factory=list)
    """Configured ARD registry URLs (normalized with ``/search``)."""

    include_default_registries: bool | None = None
    """Include built-in default ARD registries (effective default: True)."""

    sites: dict[str, DiscoverySiteSettings] = Field(default_factory=default_discovery_sites)
    """Known-site discovery mappings merged over built-in defaults unless overridden."""

    live_search: DiscoveryLiveSearchMode = "same-site"
    """When site inspection may automatically query an associated registry."""

    tools_enabled: bool | None = None
    """Expose native ``discover_*`` model tools on McpAgent (effective default: False)."""

    allow_local: bool | None = None
    """Allow loopback/localhost targets for discovery (effective default: False)."""

    allow_private_origins: list[str] | None = None
    """Exact private HTTPS origins allowlisted for discovery (effective default: [])."""

    model_config = ConfigDict(extra="ignore")


@dataclass(frozen=True, slots=True)
class EffectiveDiscoverySettings:
    """Resolved, normalized discovery settings after legacy plugin fallback."""

    default_url: str | None
    registry_urls: tuple[str, ...]
    sites: dict[str, DiscoverySiteSettings]
    live_search: DiscoveryLiveSearchMode
    tools_enabled: bool
    allow_local: bool
    allow_private_origins: frozenset[str]
    local_registry_origins: frozenset[str]
    using_legacy_plugin_config: bool


def _read_legacy_discover_plugin_config(settings: Settings) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for key in ("discover", "discover-dev"):
        raw = settings.plugins.config.get(key)
        if isinstance(raw, dict):
            merged.update(raw)
    return merged


def _coerce_string_entries(raw: object) -> list[str]:
    if isinstance(raw, str):
        cleaned = raw.strip()
        return [cleaned] if cleaned else []
    if isinstance(raw, list):
        return [entry.strip() for entry in raw if isinstance(entry, str) and entry.strip()]
    return []


def resolve_effective_discovery_settings(settings: Settings) -> EffectiveDiscoverySettings:
    """Resolve effective discovery settings, falling back read-only to legacy plugin config.

    Explicit native ``settings.discovery`` fields always take precedence over
    legacy ``plugins.config.discover`` / ``plugins.config.discover-dev`` and
    ``plugins.tools_enabled["discover"]`` entries. Never widens trust by default:
    ``tools_enabled`` and ``allow_local`` remain ``False`` unless explicitly enabled.
    """
    disc = settings.discovery
    fields_set = disc.model_fields_set
    legacy = _read_legacy_discover_plugin_config(settings)
    using_legacy = False

    # 1. Configured registries
    if "registries" in fields_set:
        raw_registries = [entry.strip() for entry in disc.registries if entry.strip()]
    else:
        raw_registries = []
        found_legacy_registries = False
        for key in ("urls", "registries", "registry_urls"):
            if key in legacy:
                found_legacy_registries = True
                raw_registries.extend(_coerce_string_entries(legacy.get(key)))
        if found_legacy_registries:
            using_legacy = True

    # 2. Include default registries
    if "include_default_registries" in fields_set and disc.include_default_registries is not None:
        include_defaults = bool(disc.include_default_registries)
    elif "include_default_urls" in legacy:
        include_defaults = legacy.get("include_default_urls") is not False
        using_legacy = True
    else:
        include_defaults = True

    combined_registries = list(raw_registries)
    if include_defaults:
        combined_registries.append(DEFAULT_ARD_REGISTRY_URL)

    normalized_registries: list[str] = []
    seen_registries: set[str] = set()
    local_registry_origins: set[str] = set()
    for entry in raw_registries:
        local_origin = _extract_loopback_origin(entry)
        if local_origin is not None:
            local_registry_origins.add(local_origin)

    for entry in combined_registries:
        try:
            normalized = normalize_registry_search_url(entry)
        except ValueError:
            continue
        if normalized not in seen_registries:
            seen_registries.add(normalized)
            normalized_registries.append(normalized)

    # 3. allow_local (never widens trust)
    if "allow_local" in fields_set and disc.allow_local is not None:
        allow_local = bool(disc.allow_local)
    elif "allow_local" in legacy:
        using_legacy = True
        legacy_allow_local = legacy.get("allow_local")
        if legacy_allow_local is True:
            allow_local = True
        else:
            allow_local = False
            for entry in _coerce_string_entries(legacy_allow_local):
                local_origin = _extract_loopback_origin(entry)
                if local_origin is not None:
                    local_registry_origins.add(local_origin)
    else:
        allow_local = False

    # 4. allow_private_origins
    private_origins: set[str] = set()
    if "allow_private_origins" in fields_set and disc.allow_private_origins is not None:
        raw_private = [entry.strip() for entry in disc.allow_private_origins if entry.strip()]
    else:
        raw_private = []
        found_legacy_private = False
        for key in ("allow_private_origins", "allow_private_hosts"):
            if key in legacy:
                found_legacy_private = True
                raw_private.extend(_coerce_string_entries(legacy.get(key)))
        if found_legacy_private:
            using_legacy = True

    for entry in raw_private:
        try:
            private_origins.add(normalize_private_origin(entry))
        except ValueError:
            continue

    # 5. tools_enabled (never widens trust)
    if "tools_enabled" in fields_set and disc.tools_enabled is not None:
        tools_enabled = bool(disc.tools_enabled)
    elif "discover" in settings.plugins.tools_enabled:
        tools_enabled = bool(settings.plugins.tools_enabled["discover"])
        using_legacy = True
    else:
        tools_enabled = False

    # 6. Sites (merge user sites over built-in defaults; normalize registry URLs)
    merged_sites: dict[str, DiscoverySiteSettings] = default_discovery_sites()
    for host, site_cfg in disc.sites.items():
        normalized_host = host.strip().lower()
        if not normalized_host:
            continue
        normalized_registry: str | None = None
        if site_cfg.registry is not None and site_cfg.registry.strip():
            try:
                normalized_registry = normalize_registry_search_url(site_cfg.registry)
            except ValueError:
                normalized_registry = None
        merged_sites[normalized_host] = DiscoverySiteSettings(
            registry=normalized_registry,
            configured_not_advertised=site_cfg.configured_not_advertised,
        )

    if "default_url" in fields_set:
        raw_default = (disc.default_url or "").strip()
        default_url = normalize_discovery_url(raw_default) if raw_default else None
    else:
        default_url = DEFAULT_DISCOVERY_START_URL

    return EffectiveDiscoverySettings(
        default_url=default_url,
        registry_urls=tuple(normalized_registries),
        sites=merged_sites,
        live_search=disc.live_search,
        tools_enabled=tools_enabled,
        allow_local=allow_local,
        allow_private_origins=frozenset(private_origins),
        local_registry_origins=frozenset(local_registry_origins),
        using_legacy_plugin_config=using_legacy,
    )


def resolve_discovery_config_path(
    settings: Settings | None,
    *,
    cwd: Path | None = None,
) -> Path | None:
    """Write to the loaded config or the home that normal config discovery searches."""
    if settings is None:
        return None

    from fast_agent.home import PREFERRED_CONFIG_FILENAME, find_config_in_directory
    from fast_agent.paths import resolve_home_dir

    if settings._config_file:
        return Path(settings._config_file)

    # The global plugin home contributes only plugins, not native discovery settings.
    if settings._fast_agent_no_home:
        directory = cwd or Path.cwd()
    else:
        directory = resolve_home_dir(settings, cwd=cwd)
    return find_config_in_directory(directory) or directory / PREFERRED_CONFIG_FILENAME


def _persist_discovery_setting(
    settings: Settings, key: str, value: bool | list[str], cwd: Path | None
) -> Path | None:
    """Preserve unrelated YAML and commit to disk before changing runtime trust."""
    from ruamel.yaml import YAML, YAMLError

    path = resolve_discovery_config_path(settings, cwd=cwd)
    if path is None:
        return None
    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    codec = YAML(typ="rt")
    codec.preserve_quotes = True
    try:
        data = codec.load(target) if target.exists() else None
        if data is None:
            data = {}
        if isinstance(data, dict) and data.get("discovery") is None:
            data["discovery"] = {}
        if not isinstance(data, dict) or not isinstance(data["discovery"], dict):
            raise ValueError(f"Expected a YAML mapping for discovery settings in {path}.")
        data["discovery"][key] = value
        staged: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=target.parent, delete=False
            ) as temporary:
                staged = Path(temporary.name)
                codec.dump(data, temporary)
            staged.replace(target)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
    except YAMLError as exc:
        raise ValueError(f"Could not update discovery settings in {path}: {exc}") from exc
    return path


def persist_discovery_tools_enabled(
    settings: Settings | None,
    enabled: bool,
    *,
    cwd: Path | None = None,
) -> Path | None:
    """Update ``settings.discovery.tools_enabled`` and persist under ``discovery:`` in YAML."""
    if settings is None:
        return None
    path = _persist_discovery_setting(settings, "tools_enabled", enabled, cwd)
    settings.discovery.tools_enabled = enabled
    return path


def persist_discovery_private_origins(
    settings: Settings | None,
    origins: Sequence[str],
    *,
    cwd: Path | None = None,
) -> Path | None:
    """Normalize, update ``settings.discovery.allow_private_origins``, and persist in YAML."""
    if settings is None:
        return None
    normalized = sorted({normalize_private_origin(origin) for origin in origins})
    path = _persist_discovery_setting(settings, "allow_private_origins", normalized, cwd)
    settings.discovery.allow_private_origins = normalized
    return path


__all__ = [
    "DEFAULT_ARD_REGISTRY_URL",
    "DEFAULT_DISCOVERY_PRESETS",
    "DEFAULT_DISCOVERY_START_URL",
    "DEFAULT_HF_DISCOVER_BASE_URL",
    "DiscoveryEndpointPreset",
    "DiscoveryPresetEntryKind",
    "LEGACY_EVALSTATE_HF_SPACE_PREFIX",
    "DiscoveryLiveSearchMode",
    "DiscoverySettings",
    "DiscoverySiteSettings",
    "EffectiveDiscoverySettings",
    "default_discovery_sites",
    "is_loopback_host",
    "normalize_ard_service_url",
    "normalize_discovery_url",
    "normalize_private_origin",
    "normalize_registry_search_url",
    "persist_discovery_private_origins",
    "persist_discovery_tools_enabled",
    "resolve_discovery_config_path",
    "resolve_effective_discovery_settings",
]
