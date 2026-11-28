"""Data models, manifest parsing, and shared constants for card packs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path  # noqa: TC003 - runtime type hints and Pydantic TypeAdapter
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fast_agent.core.exceptions import ModelConfigError
from fast_agent.core.model_resolution import parse_model_reference_token
from fast_agent.marketplace import provenance_io as marketplace_provenance_io
from fast_agent.marketplace import source_models as marketplace_source_models
from fast_agent.marketplace.provenance_io import normalize_repo_path
from fast_agent.marketplace.source_models import LOCAL_REVISION as LOCAL_REVISION
from fast_agent.marketplace.update_status import CommonMarketplaceUpdateStatus
from fast_agent.utils.action_normalization import normalize_action_token
from fast_agent.utils.text import strip_str_to_none

DEFAULT_CARD_REGISTRIES = [
    "https://github.com/fast-agent-ai/card-packs",
]

DEFAULT_CARD_REGISTRY_URL = "https://github.com/fast-agent-ai/card-packs/blob/main/marketplace.json"

CARD_PACK_SOURCE_FILENAME = ".card-pack-source.json"
CARD_PACK_SOURCE_SCHEMA_VERSION = 1
CARD_PACK_MANIFEST_FILENAME = "card-pack.yaml"

CardPackSourceOrigin = Literal["remote", "local"]
CardPackKind = Literal["card", "bundle"]
_CARD_PACK_KINDS: tuple[CardPackKind, ...] = ("card", "bundle")
CardPackUpdateStatus = (
    CommonMarketplaceUpdateStatus
    | Literal[
        "invalid_local_pack",
        "ownership_conflict",
    ]
)

CardPackPublishStatus = Literal[
    "published",
    "committed",
    "no_changes",
    "unmanaged",
    "invalid_metadata",
    "source_unreachable",
    "source_path_missing",
    "missing_managed_files",
    "publish_failed",
]

CardPackHeadResolution = marketplace_source_models.SourceRevision[CardPackUpdateStatus]
CardPackPathResolution = marketplace_source_models.SourcePathOid[CardPackUpdateStatus]
CardPackHeadCache = dict[tuple[str, str | None], CardPackHeadResolution]
CardPackPathCache = dict[tuple[str, str | None, str, str], CardPackPathResolution]


class OwnershipConflictError(ValueError):
    """Raised when an install/update would overwrite protected files."""


@dataclass(frozen=True)
class InstalledCardPackSource:
    schema_version: int
    installed_via: str
    source_origin: CardPackSourceOrigin
    name: str
    kind: CardPackKind
    repo_url: str
    repo_ref: str | None
    repo_path: str
    source_url: str | None
    installed_commit: str | None
    installed_path_oid: str | None
    installed_revision: str
    installed_at: str
    content_fingerprint: str
    installed_files: tuple[str, ...]


@dataclass(frozen=True)
class CardPackUpdateInfo:
    index: int
    name: str
    pack_dir: Path
    status: CardPackUpdateStatus
    detail: str | None = None
    current_revision: str | None = None
    available_revision: str | None = None
    managed_source: InstalledCardPackSource | None = None


@dataclass(frozen=True)
class CardPackPublishResult:
    pack_name: str
    pack_dir: Path
    status: CardPackPublishStatus
    detail: str | None = None
    repo_root: Path | None = None
    repo_path: str | None = None
    commit: str | None = None
    patch_path: Path | None = None
    retained_temp_dir: Path | None = None


@dataclass(frozen=True)
class CardPackManifest:
    schema_version: int
    name: str
    kind: CardPackKind
    version: str | None
    agent_cards: tuple[str, ...]
    tool_cards: tuple[str, ...]
    files: tuple[str, ...]
    model_references_required: tuple[str, ...] = ()
    model_references_recommended: tuple[str, ...] = ()
    plugins_required: tuple[str, ...] = ()
    plugins_recommended: tuple[str, ...] = ()


@dataclass(frozen=True)
class CardPackInstallResult:
    pack_dir: Path
    installed_files: tuple[str, ...]
    source: InstalledCardPackSource


@dataclass(frozen=True)
class CardPackRemovalResult:
    pack_name: str
    removed_paths: tuple[str, ...]
    skipped_paths: tuple[str, ...]


@dataclass(frozen=True)
class MarketplaceCardPack:
    name: str
    description: str | None
    kind: CardPackKind
    repo_url: str
    repo_ref: str | None
    repo_path: str
    source_url: str | None = None
    bundle_name: str | None = None

    @property
    def repo_subdir(self) -> str:
        return marketplace_provenance_io.repo_subdir_for_manifest_path(
            self.repo_path,
            CARD_PACK_MANIFEST_FILENAME,
        )


@dataclass(frozen=True)
class LocalCardPack:
    index: int
    name: str
    pack_dir: Path
    source: InstalledCardPackSource | None
    metadata_error: str | None = None


@dataclass(frozen=True)
class PlannedCopy:
    source: Path
    destination_relative: str


class _InstallModel(BaseModel):
    agent_cards: list[str] = Field(default_factory=list)
    tool_cards: list[str] = Field(default_factory=list)
    files: list[str] = Field(default_factory=list)

    model_config = ConfigDict(extra="ignore")


class _CardPackManifestModel(BaseModel):
    schema_version: int = 1
    name: str
    kind: CardPackKind = "card"
    version: str | None = None
    install: _InstallModel = Field(default_factory=_InstallModel)
    model_references_required: list[str] = Field(default_factory=list)
    model_references_recommended: list[str] = Field(default_factory=list)
    plugins: dict[str, list[str]] = Field(default_factory=dict)

    model_config = ConfigDict(extra="ignore")

    @field_validator("model_references_required", "model_references_recommended")
    @classmethod
    def _validate_model_alias_tokens(cls, value: list[str]) -> list[str]:
        normalized_tokens: list[str] = []
        for token in value:
            try:
                namespace, key = parse_model_reference_token(token)
            except ModelConfigError as exc:
                raise ValueError(exc.details) from exc
            normalized_tokens.append(f"${namespace}.{key}")
        return normalized_tokens


def load_card_pack_readme(pack_dir: Path) -> str | None:
    for candidate in ("README.md", "README.markdown", "readme.md", "readme.markdown"):
        path = pack_dir / candidate
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    return None


def load_card_pack_manifest(pack_root: Path) -> CardPackManifest:
    manifest_path = pack_root / CARD_PACK_MANIFEST_FILENAME
    if not manifest_path.exists() or not manifest_path.is_file():
        raise FileNotFoundError(f"{CARD_PACK_MANIFEST_FILENAME} not found in {pack_root}")

    raw_text = manifest_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if data is None:
        data = {}

    model = _CardPackManifestModel.model_validate(data)
    if model.schema_version not in {1, 2}:
        raise ValueError(f"Unsupported card pack schema_version: {model.schema_version}")

    agent_cards = tuple(
        validate_manifest_install_path(entry) for entry in model.install.agent_cards
    )
    tool_cards = tuple(validate_manifest_install_path(entry) for entry in model.install.tool_cards)
    files = tuple(validate_manifest_install_path(entry) for entry in model.install.files)

    return CardPackManifest(
        schema_version=model.schema_version,
        name=model.name,
        kind=model.kind,
        version=model.version,
        agent_cards=agent_cards,
        tool_cards=tool_cards,
        files=files,
        model_references_required=tuple(model.model_references_required),
        model_references_recommended=tuple(model.model_references_recommended),
        plugins_required=tuple(_validate_plugin_refs(model.plugins.get("required", []))),
        plugins_recommended=tuple(_validate_plugin_refs(model.plugins.get("recommended", []))),
    )


def _validate_plugin_refs(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("card pack plugins.required/recommended must be lists")
    refs: list[str] = []
    for item in value:
        cleaned = strip_str_to_none(item)
        if cleaned is None:
            raise ValueError("card pack plugin references must be non-empty strings")
        if cleaned not in refs:
            refs.append(cleaned)
    return refs


def normalize_card_pack_kind(value: object) -> CardPackKind | None:
    if not isinstance(value, str):
        return None
    normalized = normalize_action_token(value)
    if normalized == "card":
        return "card"
    if normalized == "bundle":
        return "bundle"
    return None


def validate_manifest_install_path(value: str) -> str:
    normalized = normalize_repo_path(value)
    if not normalized:
        raise ValueError(f"Invalid install path: {value}")
    return normalized
