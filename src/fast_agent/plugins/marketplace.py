"""Plugin marketplace payload parsing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import ValidationInfo, model_validator

from fast_agent.marketplace import fetch as marketplace_fetch
from fast_agent.marketplace import provenance_io as marketplace_provenance_io
from fast_agent.marketplace import source_urls as marketplace_source_urls
from fast_agent.marketplace.models import MarketplaceEntryFieldsModel, MarketplacePayloadBaseModel
from fast_agent.plugins.models import PLUGIN_MANIFEST_FILENAME, MarketplacePlugin
from fast_agent.plugins.provenance import normalize_repo_path
from fast_agent.utils.action_normalization import normalize_action_token

if TYPE_CHECKING:
    from collections.abc import Sequence

_CARD_PACK_ENTRY_KINDS = frozenset(("card", "card_pack", "card-pack", "bundle"))
_ENTRY_REPO_PATH_KEYS = ("path", "plugin_path", "directory", "dir", "repo_path")


def _is_card_pack_marketplace_entry(kind: str | None) -> bool:
    return normalize_action_token(kind) in _CARD_PACK_ENTRY_KINDS


def _extract_marketplace_entries(payload: Any) -> list[dict[str, Any]]:
    return marketplace_fetch.extract_dict_entries(
        payload,
        ("command_plugins", "fast_agent_plugins", "plugins", "entries"),
        error_message="Unsupported plugin marketplace payload format.",
    )


def _plugin_name_from_repo_path(repo_path: str) -> str:
    return marketplace_provenance_io.repo_name_for_manifest_path(
        repo_path,
        PLUGIN_MANIFEST_FILENAME,
    )


class MarketplacePluginEntryModel(MarketplaceEntryFieldsModel):
    version: str | None = None
    path_oid: str | None = None
    requires_fast_agent: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_entry(cls, data: Any, info: ValidationInfo) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = marketplace_source_urls.normalize_marketplace_entry_fields(
            data,
            info.context,
            repo_path_keys=_ENTRY_REPO_PATH_KEYS,
            url_keys=("source_url", "url"),
            source_or_path_keys=("source",),
            fallback_name=_plugin_name_from_repo_path,
        )
        normalized["version"] = marketplace_source_urls.first_nonempty_str(data, "version")
        normalized["path_oid"] = marketplace_source_urls.first_nonempty_str(data, "path_oid")
        normalized["requires_fast_agent"] = marketplace_source_urls.first_nonempty_str(
            data, "requires_fast_agent"
        )
        return normalized


class MarketplacePluginPayloadModel(MarketplacePayloadBaseModel[MarketplacePluginEntryModel]):
    @staticmethod
    def extract_entries(payload: Any) -> list[dict[str, Any]]:
        return _extract_marketplace_entries(payload)


def parse_marketplace_plugins(
    payload: Any,
    *,
    source_url: str | None = None,
) -> list[MarketplacePlugin]:
    bundles = _bundles_by_plugin(payload)

    def convert_entry(entry: MarketplacePluginEntryModel) -> MarketplacePlugin | None:
        if _is_card_pack_marketplace_entry(entry.kind):
            return None
        if not entry.repo_url or not entry.repo_path:
            return None
        repo_path = normalize_repo_path(entry.repo_path)
        if not repo_path:
            return None
        name = entry.name or repo_path
        if marketplace_provenance_io.normalize_install_dir_name(name) is None:
            return None
        return MarketplacePlugin(
            name=name,
            description=entry.description,
            repo_url=entry.repo_url,
            repo_ref=entry.repo_ref,
            repo_path=repo_path,
            source_url=entry.source_url,
            bundle_name=entry.bundle_name,
            version=entry.version,
            path_oid=entry.path_oid,
            requires_fast_agent=entry.requires_fast_agent,
            bundles=bundles.get(name, ()),
        )

    return marketplace_fetch.parse_marketplace_entries(
        payload,
        payload_model=MarketplacePluginPayloadModel,
        source_url=source_url,
        convert_entry=convert_entry,
    )


def _bundles_by_plugin(payload: Any) -> dict[str, tuple[str, ...]]:
    """Map plugin name to the ``plugin_bundles`` that list it."""
    raw_bundles = payload.get("plugin_bundles") if isinstance(payload, dict) else None
    if not isinstance(raw_bundles, list):
        return {}
    members: dict[str, list[str]] = {}
    for bundle in raw_bundles:
        if not isinstance(bundle, dict):
            continue
        name = marketplace_source_urls.first_nonempty_str(bundle, "name")
        plugins = bundle.get("plugins")
        if name is None or not isinstance(plugins, list):
            continue
        for plugin in plugins:
            if isinstance(plugin, str):
                members.setdefault(plugin, []).append(name)
    return {plugin: tuple(names) for plugin, names in members.items()}


def plugin_bundle_names(plugins: Sequence[MarketplacePlugin]) -> list[str]:
    return sorted({bundle for plugin in plugins for bundle in plugin.bundles})
