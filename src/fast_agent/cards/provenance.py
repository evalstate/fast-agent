"""Card pack sidecar provenance and file ownership tracking."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence  # noqa: TC003 - runtime type hints on public exports
from dataclasses import replace
from pathlib import Path  # noqa: TC003 - runtime type hints on public exports
from typing import Any

from fast_agent.cards.models import (
    CARD_PACK_SOURCE_FILENAME,
    CARD_PACK_SOURCE_SCHEMA_VERSION,
    LOCAL_REVISION,
    CardPackSourceOrigin,
    InstalledCardPackSource,
    MarketplaceCardPack,
    normalize_card_pack_kind,
    normalize_repo_path,
)
from fast_agent.core.logging.logger import get_logger
from fast_agent.marketplace import formatting as marketplace_formatting
from fast_agent.marketplace import git_sources as marketplace_git_sources
from fast_agent.marketplace import provenance_io as marketplace_provenance_io
from fast_agent.marketplace.formatting import (
    format_installed_at_display,
    format_revision_short,
)
from fast_agent.paths import HomePaths  # noqa: TC001 - runtime type hints

logger = get_logger(__name__)


def get_card_pack_source_sidecar_path(pack_dir: Path) -> Path:
    return pack_dir / CARD_PACK_SOURCE_FILENAME


def compute_card_pack_content_fingerprint(
    home_root: Path,
    installed_files: Sequence[str],
) -> str:
    digest = hashlib.sha256()
    root = home_root.resolve()

    for relative in sorted(installed_files):
        normalized = normalize_repo_path(relative)
        if not normalized:
            continue
        target = (root / normalized).resolve()
        digest.update(normalized.encode("utf-8"))
        digest.update(b"\0")
        if target.exists() and target.is_file():
            file_digest = hashlib.sha256(target.read_bytes()).hexdigest()
            digest.update(file_digest.encode("utf-8"))
        else:
            digest.update(b"<missing>")
        digest.update(b"\0")

    return f"sha256:{digest.hexdigest()}"


def read_installed_card_pack_source(
    pack_dir: Path,
) -> tuple[InstalledCardPackSource | None, str | None]:
    read_result = marketplace_provenance_io.read_installed_source_file(
        get_card_pack_source_sidecar_path(pack_dir),
        parse_payload=parse_installed_card_pack_source,
    )
    return read_result.source, read_result.error


def write_installed_card_pack_source(pack_dir: Path, source: InstalledCardPackSource) -> None:
    marketplace_provenance_io.write_installed_source_file(
        get_card_pack_source_sidecar_path(pack_dir),
        source,
        extra_payload={
            "name": source.name,
            "kind": source.kind,
            "installed_files": list(source.installed_files),
        },
    )


def parse_installed_card_pack_source(payload: dict[str, Any]) -> InstalledCardPackSource:
    parsed = marketplace_provenance_io.parse_installed_source_fields(
        payload,
        expected_schema_version=CARD_PACK_SOURCE_SCHEMA_VERSION,
        normalize_repo_path=normalize_repo_path,
    )

    name_value = marketplace_provenance_io.required_installed_source_string(payload, "name")

    kind_raw = payload.get("kind")
    kind = normalize_card_pack_kind(kind_raw)
    if kind is None:
        raise ValueError("kind must be 'card' or 'bundle'")

    installed_files_raw = payload.get("installed_files")
    if not isinstance(installed_files_raw, list):
        raise ValueError("installed_files must be a list")

    installed_files: list[str] = []
    for entry in installed_files_raw:
        if not isinstance(entry, str):
            raise ValueError("installed_files entries must be strings")
        normalized = normalize_repo_path(entry)
        if not normalized:
            raise ValueError(f"invalid installed_files entry: {entry}")
        installed_files.append(normalized)

    return InstalledCardPackSource(
        schema_version=CARD_PACK_SOURCE_SCHEMA_VERSION,
        installed_via="marketplace",
        source_origin=parsed.source_origin,
        name=name_value,
        kind=kind,
        repo_url=parsed.repo_url,
        repo_ref=parsed.repo_ref,
        repo_path=parsed.repo_path,
        source_url=parsed.source_url,
        installed_commit=parsed.installed_commit,
        installed_path_oid=parsed.installed_path_oid,
        installed_revision=parsed.installed_revision,
        installed_at=parsed.installed_at,
        content_fingerprint=parsed.content_fingerprint,
        installed_files=tuple(sorted(dict.fromkeys(installed_files))),
    )


def build_installed_card_pack_source(
    *,
    pack: MarketplaceCardPack,
    source_origin: CardPackSourceOrigin,
    installed_commit: str | None,
    installed_path_oid: str | None,
    fingerprint: str,
    installed_files: Sequence[str],
) -> InstalledCardPackSource:
    installed_revision = installed_commit or LOCAL_REVISION
    return InstalledCardPackSource(
        schema_version=CARD_PACK_SOURCE_SCHEMA_VERSION,
        installed_via="marketplace",
        source_origin=source_origin,
        name=pack.name,
        kind=pack.kind,
        repo_url=pack.repo_url,
        repo_ref=pack.repo_ref,
        repo_path=pack.repo_subdir,
        source_url=pack.source_url,
        installed_commit=installed_commit,
        installed_path_oid=installed_path_oid,
        installed_revision=installed_revision,
        installed_at=marketplace_formatting.iso_utc_now(),
        content_fingerprint=fingerprint,
        installed_files=tuple(sorted(installed_files)),
    )


def refresh_published_sidecar(
    *,
    pack_dir: Path,
    source: InstalledCardPackSource,
    home_paths: HomePaths,
    repo_root: Path,
    commit: str,
) -> None:
    installed_path_oid = marketplace_git_sources.resolve_git_path_oid(
        repo_root,
        commit,
        source.repo_path,
    )
    fingerprint = compute_card_pack_content_fingerprint(
        home_paths.root,
        source.installed_files,
    )
    updated = replace(
        source,
        installed_commit=commit,
        installed_path_oid=installed_path_oid,
        installed_revision=commit,
        installed_at=marketplace_formatting.iso_utc_now(),
        content_fingerprint=fingerprint,
    )
    write_installed_card_pack_source(pack_dir, updated)


def collect_installed_file_owners(destination_root: Path) -> dict[str, set[str]]:
    owners: dict[str, set[str]] = defaultdict(set)
    if not destination_root.exists() or not destination_root.is_dir():
        return owners

    for pack_dir in sorted(destination_root.iterdir()):
        if not pack_dir.is_dir():
            continue
        source, error = read_installed_card_pack_source(pack_dir)
        if source is None:
            if error:
                logger.warning(
                    "Failed to read card pack metadata while collecting ownership",
                    data={"pack_dir": str(pack_dir), "error": error},
                )
            continue
        for relative in source.installed_files:
            owners[relative].add(source.name)

    return owners


__all__ = [
    "build_installed_card_pack_source",
    "collect_installed_file_owners",
    "compute_card_pack_content_fingerprint",
    "format_installed_at_display",
    "format_revision_short",
    "get_card_pack_source_sidecar_path",
    "parse_installed_card_pack_source",
    "read_installed_card_pack_source",
    "refresh_published_sidecar",
    "write_installed_card_pack_source",
]
