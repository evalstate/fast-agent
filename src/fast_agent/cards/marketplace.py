"""Card pack registry URL resolution, marketplace fetching/parsing, and selection helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence  # noqa: TC003 - runtime type hints
from pathlib import Path  # noqa: TC003 - runtime type hints
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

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
from fast_agent.marketplace.models import MarketplaceEntryFieldsModel
from fast_agent.marketplace.selection import (
    select_one_by_name_or_index,
    select_updates_by_name_or_index,
)
from fast_agent.paths import resolve_home_paths

if TYPE_CHECKING:
    from pydantic import ValidationInfo

logger = get_logger(__name__)


class MarketplaceEntryModel(MarketplaceEntryFieldsModel):
    @model_validator(mode="before")
    @classmethod
    def _normalize_entry(cls, data: Any, info: ValidationInfo) -> Any:
        if not isinstance(data, dict):
            return data

        context = info.context or {}
        default_repo_url = context.get("repo_url")
        default_repo_ref = context.get("repo_ref")
        default_source_url = context.get("source_url")

        repo_url = marketplace_source_urls.first_nonempty_str(
            data,
            "repo",
            "repository",
            "git",
            "repo_url",
        )
        repo_ref = marketplace_source_urls.first_nonempty_str(
            data,
            "ref",
            "branch",
            "tag",
            "revision",
            "commit",
        )
        repo_path = marketplace_source_urls.first_nonempty_str(
            data,
            "path",
            "repo_path",
            "directory",
            "dir",
            "location",
        )
        explicit_source_url = marketplace_source_urls.explicit_entry_source_url(
            data,
            "url",
            "source_url",
            default_source_url=default_source_url,
        )

        parsed = marketplace_source_urls.parse_github_url(repo_url) if repo_url else None
        if parsed and not repo_path:
            repo_url = parsed.repo_url
            repo_ref = parsed.repo_ref
            repo_path = parsed.repo_path
        elif parsed:
            repo_url = parsed.repo_url
            repo_ref = repo_ref or parsed.repo_ref

        source_parsed = (
            marketplace_source_urls.parse_github_url(explicit_source_url)
            if explicit_source_url
            else None
        )
        if source_parsed and (not repo_url or not repo_path):
            repo_url = source_parsed.repo_url
            repo_ref = source_parsed.repo_ref
            repo_path = source_parsed.repo_path
        elif (
            explicit_source_url
            and marketplace_source_urls.is_git_source_url(explicit_source_url)
            and (not repo_url or repo_url == default_repo_url)
        ):
            repo_url = explicit_source_url
        elif explicit_source_url and repo_path and not repo_url:
            repo_url = explicit_source_url

        name = marketplace_source_urls.first_nonempty_str(data, "name", "id", "slug", "title")
        description = marketplace_source_urls.first_nonempty_str(data, "description", "summary")
        kind = marketplace_source_urls.first_nonempty_str(data, "kind", "type")
        bundle_name = marketplace_source_urls.first_nonempty_str(data, "bundle_name")

        repo_url = repo_url or default_repo_url
        repo_ref = repo_ref or default_repo_ref
        source_url = explicit_source_url or default_source_url

        if not name and repo_path:
            name = card_pack_name_from_repo_path(repo_path)

        return {
            "name": name,
            "description": description,
            "kind": kind,
            "repo_url": repo_url,
            "repo_ref": repo_ref,
            "repo_path": repo_path,
            "source_url": source_url,
            "bundle_name": bundle_name,
        }


class MarketplacePayloadModel(BaseModel):
    entries: list[MarketplaceEntryModel] = Field(default_factory=list)

    model_config = ConfigDict(extra="ignore")

    @model_validator(mode="before")
    @classmethod
    def _normalize_payload(cls, data: Any, info: ValidationInfo) -> Any:
        return marketplace_fetch.normalize_marketplace_payload(
            data,
            info,
            extract_entries=extract_marketplace_entries,
        )


def get_manager_directory(settings: Settings | None = None, *, cwd: Path | None = None) -> Path:
    resolved = settings or get_settings()
    home_paths = resolve_home_paths(resolved, cwd=cwd)
    return home_paths.card_packs


def get_marketplace_url(settings: Settings | None = None) -> str:
    resolved_settings = settings or get_settings()
    cards_settings = resolved_settings.cards
    url = cards_settings.marketplace_url
    if not url and cards_settings.marketplace_urls:
        url = cards_settings.marketplace_urls[0]
    return marketplace_source_urls.normalize_marketplace_url(url or DEFAULT_CARD_REGISTRY_URL)


def resolve_card_registries(settings: Settings | None = None) -> list[str]:
    resolved_settings = settings or get_settings()
    return marketplace_registry_urls.resolve_registry_urls(
        resolved_settings.cards.marketplace_urls,
        default_urls=DEFAULT_CARD_REGISTRIES,
        active_url=resolved_settings.cards.marketplace_url,
    )


def format_marketplace_display_url(url: str) -> str:
    return marketplace_registry_urls.format_marketplace_display_url(url)


def candidate_marketplace_urls(url: str) -> list[str]:
    return marketplace_source_urls.candidate_marketplace_urls(url)


def select_card_pack_by_name_or_index(
    entries: Iterable[MarketplaceCardPack], selector: str
) -> MarketplaceCardPack | None:
    def names(entry: MarketplaceCardPack) -> list[str]:
        return [entry.name]

    return select_one_by_name_or_index(entries, selector, names=names)


def select_installed_card_pack_by_name_or_index(
    entries: Iterable[LocalCardPack], selector: str
) -> LocalCardPack | None:
    def names(entry: LocalCardPack) -> list[str]:
        return [entry.name, entry.pack_dir.name]

    return select_one_by_name_or_index(
        entries,
        selector,
        names=names,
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
    candidate_urls: Callable[[str], Sequence[str]] = candidate_marketplace_urls,
    parse_payload: Callable[[Any, str | None], list[MarketplaceCardPack]] | None = None,
) -> tuple[list[MarketplaceCardPack], str]:
    payload_parser = parse_payload or (
        lambda payload, source_url: parse_marketplace_payload(payload, source_url=source_url)
    )
    return await marketplace_fetch.fetch_marketplace_entries_with_source(
        url,
        candidate_urls=candidate_urls,
        normalize_url=marketplace_source_urls.normalize_marketplace_url,
        load_local_payload=marketplace_fetch.load_local_marketplace_payload,
        parse_payload=payload_parser,
    )


def parse_marketplace_payload(
    payload: Any,
    *,
    source_url: str | None = None,
    entry_converter: Callable[[MarketplaceEntryModel], MarketplaceCardPack | None] | None = None,
) -> list[MarketplaceCardPack]:
    source_context = marketplace_fetch.marketplace_source_context(source_url)

    try:
        model = MarketplacePayloadModel.model_validate(
            payload,
            context=source_context.as_validation_context(),
        )
    except ValidationError as exc:
        logger.warning("Failed to parse card marketplace payload", data={"error": str(exc)})
        return []

    converter = entry_converter or card_pack_from_entry_model
    entries: list[MarketplaceCardPack] = []
    for entry in model.entries:
        parsed_entry = converter(entry)
        if parsed_entry is not None:
            entries.append(parsed_entry)
    return entries


def card_pack_from_entry_model(model: MarketplaceEntryModel) -> MarketplaceCardPack | None:
    if not model.repo_url or not model.repo_path:
        return None

    repo_path = normalize_repo_path(model.repo_path)
    if not repo_path:
        return None

    kind = normalize_card_pack_kind(model.kind) or "card"

    return MarketplaceCardPack(
        name=model.name or card_pack_name_from_repo_path(repo_path),
        description=model.description,
        kind=kind,
        repo_url=model.repo_url,
        repo_ref=model.repo_ref,
        repo_path=repo_path,
        source_url=model.source_url,
        bundle_name=model.bundle_name,
    )


def card_pack_name_from_repo_path(repo_path: str) -> str:
    return marketplace_provenance_io.repo_name_for_manifest_path(
        repo_path,
        CARD_PACK_MANIFEST_FILENAME,
    )


def extract_marketplace_entries(payload: Any) -> list[dict[str, Any]]:
    return marketplace_fetch.extract_dict_entries(
        payload,
        ("card_packs", "cards", "entries", "items", "marketplace", "plugins"),
        allow_mapping_values=True,
    )
