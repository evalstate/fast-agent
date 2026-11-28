"""Public facade for card pack management operations and models."""

from __future__ import annotations

from typing import Any

from fast_agent.cards.install import (
    format_missing_installed_files_detail,
    install_marketplace_card_pack,
    install_marketplace_card_pack_sync,
    list_local_card_packs,
    remove_local_card_pack,
    validate_pack_source_dir,
)
from fast_agent.cards.marketplace import (
    MarketplaceEntryModel,
    MarketplacePayloadModel,
    candidate_marketplace_urls,
    card_pack_from_entry_model,
    format_marketplace_display_url,
    get_manager_directory,
    get_marketplace_url,
    parse_marketplace_payload,
    resolve_card_registries,
    select_card_pack_by_name_or_index,
    select_card_pack_updates,
    select_installed_card_pack_by_name_or_index,
)
from fast_agent.cards.marketplace import (
    fetch_marketplace_card_packs_with_source as _fetch_marketplace_card_packs_with_source,
)
from fast_agent.cards.models import (
    CARD_PACK_MANIFEST_FILENAME,
    CARD_PACK_SOURCE_FILENAME,
    CARD_PACK_SOURCE_SCHEMA_VERSION,
    DEFAULT_CARD_REGISTRIES,
    DEFAULT_CARD_REGISTRY_URL,
    LOCAL_REVISION,
    CardPackHeadCache,
    CardPackHeadResolution,
    CardPackInstallResult,
    CardPackKind,
    CardPackManifest,
    CardPackPathCache,
    CardPackPathResolution,
    CardPackPublishResult,
    CardPackPublishStatus,
    CardPackRemovalResult,
    CardPackSourceOrigin,
    CardPackUpdateInfo,
    CardPackUpdateStatus,
    InstalledCardPackSource,
    LocalCardPack,
    MarketplaceCardPack,
    OwnershipConflictError,
    load_card_pack_manifest,
    load_card_pack_readme,
)
from fast_agent.cards.provenance import (
    compute_card_pack_content_fingerprint,
    format_installed_at_display,
    format_revision_short,
    get_card_pack_source_sidecar_path,
    parse_installed_card_pack_source,
    read_installed_card_pack_source,
    write_installed_card_pack_source,
)
from fast_agent.cards.publish import (
    CARD_PACK_PUBLISH_FAILURE_STATUSES,
    CARD_PACK_PUBLISH_STATUS_LABELS,
    CARD_PACK_PUBLISH_STATUS_STYLES,
    CARD_PACK_PUBLISH_SUCCESS_STATUSES,
    CARD_PACK_PUBLISH_WARNING_STATUSES,
    format_card_pack_publish_status,
    is_card_pack_publish_failure,
    is_card_pack_publish_success,
    publish_local_card_pack,
)
from fast_agent.cards.updates import (
    apply_card_pack_updates,
    check_card_pack_updates,
)

# Backwards-compatible internal aliases exercised directly or monkeypatched by tests.
_card_pack_from_entry_model = card_pack_from_entry_model
_format_missing_installed_files_detail = format_missing_installed_files_detail
_install_marketplace_card_pack_sync = install_marketplace_card_pack_sync
_parse_installed_card_pack_source = parse_installed_card_pack_source
_validate_pack_source_dir = validate_pack_source_dir


def _parse_marketplace_payload(
    payload: Any,
    *,
    source_url: str | None = None,
) -> list[MarketplaceCardPack]:
    return parse_marketplace_payload(
        payload,
        source_url=source_url,
        entry_converter=_card_pack_from_entry_model,
    )


async def fetch_marketplace_card_packs_with_source(
    url: str,
) -> tuple[list[MarketplaceCardPack], str]:
    return await _fetch_marketplace_card_packs_with_source(
        url,
        candidate_urls=candidate_marketplace_urls,
        parse_payload=lambda payload, source_url: _parse_marketplace_payload(
            payload,
            source_url=source_url,
        ),
    )


__all__ = [
    "CARD_PACK_MANIFEST_FILENAME",
    "CARD_PACK_PUBLISH_FAILURE_STATUSES",
    "CARD_PACK_PUBLISH_STATUS_LABELS",
    "CARD_PACK_PUBLISH_STATUS_STYLES",
    "CARD_PACK_PUBLISH_SUCCESS_STATUSES",
    "CARD_PACK_PUBLISH_WARNING_STATUSES",
    "CARD_PACK_SOURCE_FILENAME",
    "CARD_PACK_SOURCE_SCHEMA_VERSION",
    "CardPackHeadCache",
    "CardPackHeadResolution",
    "CardPackInstallResult",
    "CardPackKind",
    "CardPackManifest",
    "CardPackPathCache",
    "CardPackPathResolution",
    "CardPackPublishResult",
    "CardPackPublishStatus",
    "CardPackRemovalResult",
    "CardPackSourceOrigin",
    "CardPackUpdateInfo",
    "CardPackUpdateStatus",
    "DEFAULT_CARD_REGISTRIES",
    "DEFAULT_CARD_REGISTRY_URL",
    "InstalledCardPackSource",
    "LOCAL_REVISION",
    "LocalCardPack",
    "MarketplaceCardPack",
    "MarketplaceEntryModel",
    "MarketplacePayloadModel",
    "OwnershipConflictError",
    "apply_card_pack_updates",
    "candidate_marketplace_urls",
    "check_card_pack_updates",
    "compute_card_pack_content_fingerprint",
    "fetch_marketplace_card_packs_with_source",
    "format_card_pack_publish_status",
    "format_installed_at_display",
    "format_marketplace_display_url",
    "format_revision_short",
    "get_card_pack_source_sidecar_path",
    "get_manager_directory",
    "get_marketplace_url",
    "install_marketplace_card_pack",
    "is_card_pack_publish_failure",
    "is_card_pack_publish_success",
    "list_local_card_packs",
    "load_card_pack_manifest",
    "load_card_pack_readme",
    "publish_local_card_pack",
    "read_installed_card_pack_source",
    "remove_local_card_pack",
    "resolve_card_registries",
    "select_card_pack_by_name_or_index",
    "select_card_pack_updates",
    "select_installed_card_pack_by_name_or_index",
    "write_installed_card_pack_source",
]
