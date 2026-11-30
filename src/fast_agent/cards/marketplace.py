"""Card pack registry URL resolution, marketplace fetching/parsing, and selection helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence  # noqa: TC003 - runtime type hints
from pathlib import Path  # noqa: TC003 - runtime type hints
from typing import Any

from pydantic import ValidationInfo, model_validator

from fast_agent.cards.models import (
    CARD_PACK_MANIFEST_FILENAME,
    DEFAULT_CARD_REGISTRIES,
    DEFAULT_CARD_REGISTRY_URL,
    CardPackUpdateInfo,
    LocalCardPack,
    MarketplaceCardPack,
    normalize_card_pack_kind,
    normalize_repo_path,
)
from fast_agent.config import Settings, get_settings
from fast_agent.core.logging.logger import get_logger
from fast_agent.marketplace import fetch as marketplace_fetch
from fast_agent.marketplace import provenance_io as marketplace_provenance_io
from fast_agent.marketplace import registry_urls as marketplace_registry_urls
from fast_agent.marketplace import source_urls as marketplace_source_urls
from fast_agent.marketplace.models import MarketplaceEntryFieldsModel, MarketplacePayloadBaseModel
from fast_agent.marketplace.registry_urls import format_marketplace_display_url
from fast_agent.marketplace.selection import (
    select_one_by_name_or_index,
    select_updates_by_name_or_index,
)
from fast_agent.paths import resolve_home_paths

logger = get_logger(__name__)
_ENTRY_REPO_PATH_KEYS = ("path", "repo_path", "directory", "dir", "location")
_ENTRY_REPO_REF_KEYS = ("ref", "branch", "tag", "revision", "commit")


def extract_marketplace_entries(payload: Any) -> list[dict[str, Any]]:
    return marketplace_fetch.extract_dict_entries(
        payload,
        ("card_packs", "cards", "entries", "items", "marketplace", "plugins"),
        allow_mapping_values=True,
    )


def card_pack_name_from_repo_path(repo_path: str) -> str:
    return marketplace_provenance_io.repo_name_for_manifest_path(
        repo_path,
        CARD_PACK_MANIFEST_FILENAME,
    )


def candidate_marketplace_urls(url: str) -> list[str]:
    return marketplace_source_urls.candidate_marketplace_urls(url)


class MarketplaceEntryModel(MarketplaceEntryFieldsModel):
    @model_validator(mode="before")
    @classmethod
    def _normalize_entry(cls, data: Any, info: ValidationInfo) -> Any:
        if not isinstance(data, dict):
            return data
        return marketplace_source_urls.normalize_marketplace_entry_fields(
            data,
            info.context,
            repo_path_keys=_ENTRY_REPO_PATH_KEYS,
            repo_ref_keys=_ENTRY_REPO_REF_KEYS,
            prefer_url_ref_without_path=True,
            preserve_non_git_source_url=True,
            preserve_repo_path_with_source_url=True,
            fallback_name=card_pack_name_from_repo_path,
        )


class MarketplacePayloadModel(MarketplacePayloadBaseModel[MarketplaceEntryModel]):
    @staticmethod
    def extract_entries(payload: Any) -> list[dict[str, Any]]:
        return extract_marketplace_entries(payload)


def get_manager_directory(settings: Settings | None = None, *, cwd: Path | None = None) -> Path:
    resolved = settings or get_settings()
    return resolve_home_paths(resolved, cwd=cwd).card_packs


def get_marketplace_url(settings: Settings | None = None) -> str:
    cards_settings = (settings or get_settings()).cards
    return marketplace_registry_urls.resolve_active_registry_url(
        cards_settings.marketplace_url,
        cards_settings.marketplace_urls,
        default_url=DEFAULT_CARD_REGISTRY_URL,
    )


def resolve_card_registries(settings: Settings | None = None) -> list[str]:
    cards_settings = (settings or get_settings()).cards
    return marketplace_registry_urls.resolve_registry_urls(
        cards_settings.marketplace_urls,
        default_urls=DEFAULT_CARD_REGISTRIES,
        active_url=cards_settings.marketplace_url,
    )


def select_card_pack_by_name_or_index(
    entries: Iterable[MarketplaceCardPack], selector: str
) -> MarketplaceCardPack | None:
    return select_one_by_name_or_index(entries, selector, names=lambda entry: (entry.name,))


def select_installed_card_pack_by_name_or_index(
    entries: Iterable[LocalCardPack], selector: str
) -> LocalCardPack | None:
    return select_one_by_name_or_index(
        entries,
        selector,
        names=lambda entry: (entry.name, entry.pack_dir.name),
    )


def select_card_pack_updates(
    updates: Sequence[CardPackUpdateInfo],
    selector: str,
) -> list[CardPackUpdateInfo]:
    return select_updates_by_name_or_index(
        updates,
        selector,
        names=lambda update: (update.name, update.pack_dir.name),
    )


async def fetch_marketplace_card_packs_with_source(
    url: str,
    *,
    candidate_urls: Callable[[str], Sequence[str]] | None = None,
    parse_payload: Callable[[Any, str | None], list[MarketplaceCardPack]] | None = None,
) -> tuple[list[MarketplaceCardPack], str]:
    payload_parser = parse_payload or (
        lambda payload, source_url: parse_marketplace_payload(payload, source_url=source_url)
    )
    return await marketplace_fetch.fetch_marketplace_entries_with_source(
        url,
        parse_payload=payload_parser,
        candidate_urls=candidate_urls or candidate_marketplace_urls,
    )


def parse_marketplace_payload(
    payload: Any,
    *,
    source_url: str | None = None,
    entry_converter: Callable[[MarketplaceEntryModel], MarketplaceCardPack | None] | None = None,
) -> list[MarketplaceCardPack]:
    return marketplace_fetch.parse_marketplace_entries(
        payload,
        payload_model=MarketplacePayloadModel,
        source_url=source_url,
        convert_entry=entry_converter or card_pack_from_entry_model,
        warning_logger=logger,
        warning_message="Failed to parse card marketplace payload",
    )


def card_pack_from_entry_model(model: MarketplaceEntryModel) -> MarketplaceCardPack | None:
    if not model.repo_url or not model.repo_path:
        return None

    repo_path = normalize_repo_path(model.repo_path)
    if not repo_path:
        return None

    return MarketplaceCardPack(
        name=model.name or card_pack_name_from_repo_path(repo_path),
        description=model.description,
        kind=normalize_card_pack_kind(model.kind) or "card",
        repo_url=model.repo_url,
        repo_ref=model.repo_ref,
        repo_path=repo_path,
        source_url=model.source_url,
        bundle_name=model.bundle_name,
    )


__all__ = [
    "MarketplaceEntryModel",
    "MarketplacePayloadModel",
    "candidate_marketplace_urls",
    "card_pack_from_entry_model",
    "card_pack_name_from_repo_path",
    "extract_marketplace_entries",
    "fetch_marketplace_card_packs_with_source",
    "format_marketplace_display_url",
    "get_manager_directory",
    "get_marketplace_url",
    "parse_marketplace_payload",
    "resolve_card_registries",
    "select_card_pack_by_name_or_index",
    "select_card_pack_updates",
    "select_installed_card_pack_by_name_or_index",
]
