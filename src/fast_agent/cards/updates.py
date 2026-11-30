"""Card pack update checks and update application."""

from __future__ import annotations

from collections.abc import Sequence  # noqa: TC003 - runtime type hints on public exports
from pathlib import Path  # noqa: TC003 - runtime type hints

from fast_agent.cards.install import install_marketplace_card_pack_sync, validate_pack_source_dir
from fast_agent.cards.models import (
    CARD_PACK_MANIFEST_FILENAME,
    CardPackUpdateInfo,
    MarketplaceCardPack,
    OwnershipConflictError,
)
from fast_agent.cards.provenance import (
    collect_installed_file_owners,
    compute_card_pack_content_fingerprint,
    read_installed_card_pack_source,
)
from fast_agent.marketplace import git_sources as marketplace_git_sources
from fast_agent.marketplace.update_status import (
    SKIPPED_DIRTY_DETAIL,
    format_applied_update_detail,
    is_update_applicable,
)
from fast_agent.paths import HomePaths  # noqa: TC001 - runtime type hints on public exports


def check_card_pack_updates(
    *,
    home_paths: HomePaths,
) -> list[CardPackUpdateInfo]:
    destination_root = home_paths.card_packs.resolve()
    if not destination_root.exists() or not destination_root.is_dir():
        return []

    owners = collect_installed_file_owners(destination_root)
    updates: list[CardPackUpdateInfo] = []
    head_cache: marketplace_git_sources.SourceHeadCache = {}
    path_cache: marketplace_git_sources.SourcePathCache = {}

    index = 0
    for pack_dir in sorted(destination_root.iterdir()):
        if not pack_dir.is_dir():
            continue
        index += 1
        updates.append(
            _evaluate_card_pack_update(
                pack_dir=pack_dir,
                index=index,
                owners=owners,
                head_cache=head_cache,
                path_cache=path_cache,
            )
        )

    return updates


def apply_card_pack_updates(
    updates: Sequence[CardPackUpdateInfo],
    *,
    home_paths: HomePaths,
    force: bool,
) -> list[CardPackUpdateInfo]:
    destination_root = home_paths.card_packs.resolve()
    owners = collect_installed_file_owners(destination_root)
    head_cache: marketplace_git_sources.SourceHeadCache = {}
    path_cache: marketplace_git_sources.SourcePathCache = {}
    results: list[CardPackUpdateInfo] = []

    for update in updates:
        refreshed = _evaluate_card_pack_update(
            pack_dir=update.pack_dir,
            index=update.index,
            owners=owners,
            head_cache=head_cache,
            path_cache=path_cache,
        )

        if not is_update_applicable(refreshed.status):
            results.append(refreshed)
            continue

        source = refreshed.managed_source
        if source is None:
            results.append(
                CardPackUpdateInfo(
                    index=refreshed.index,
                    name=refreshed.name,
                    pack_dir=refreshed.pack_dir,
                    status="invalid_metadata",
                    detail="missing source metadata",
                )
            )
            continue

        current_fingerprint = compute_card_pack_content_fingerprint(
            home_paths.root,
            source.installed_files,
        )
        is_dirty = current_fingerprint != source.content_fingerprint
        if is_dirty and not force:
            results.append(
                CardPackUpdateInfo(
                    index=refreshed.index,
                    name=refreshed.name,
                    pack_dir=refreshed.pack_dir,
                    status="skipped_dirty",
                    detail=SKIPPED_DIRTY_DETAIL,
                    current_revision=refreshed.current_revision,
                    available_revision=refreshed.available_revision,
                    managed_source=source,
                )
            )
            continue

        pack = MarketplaceCardPack(
            name=source.name,
            description=None,
            kind=source.kind,
            repo_url=source.repo_url,
            repo_ref=source.repo_ref,
            repo_path=source.repo_path,
            source_url=source.source_url,
            bundle_name=None,
        )

        try:
            install_result = install_marketplace_card_pack_sync(
                pack,
                home_paths,
                force,
                True,
                refreshed.available_revision,
            )
        except OwnershipConflictError as exc:
            results.append(
                CardPackUpdateInfo(
                    index=refreshed.index,
                    name=refreshed.name,
                    pack_dir=refreshed.pack_dir,
                    status="ownership_conflict",
                    detail=str(exc),
                    current_revision=refreshed.current_revision,
                    available_revision=refreshed.available_revision,
                    managed_source=source,
                )
            )
            continue
        except FileNotFoundError as exc:
            results.append(
                CardPackUpdateInfo(
                    index=refreshed.index,
                    name=refreshed.name,
                    pack_dir=refreshed.pack_dir,
                    status="source_path_missing",
                    detail=str(exc),
                    current_revision=refreshed.current_revision,
                    available_revision=refreshed.available_revision,
                    managed_source=source,
                )
            )
            continue
        except Exception as exc:
            results.append(
                CardPackUpdateInfo(
                    index=refreshed.index,
                    name=refreshed.name,
                    pack_dir=refreshed.pack_dir,
                    status="source_unreachable",
                    detail=str(exc),
                    current_revision=refreshed.current_revision,
                    available_revision=refreshed.available_revision,
                    managed_source=source,
                )
            )
            continue

        results.append(
            CardPackUpdateInfo(
                index=refreshed.index,
                name=refreshed.name,
                pack_dir=install_result.pack_dir,
                status="updated",
                detail=format_applied_update_detail(is_dirty=is_dirty, force=force),
                current_revision=source.installed_revision,
                available_revision=install_result.source.installed_revision,
                managed_source=install_result.source,
            )
        )

    return results


def _evaluate_card_pack_update(
    *,
    pack_dir: Path,
    index: int,
    owners: dict[str, set[str]],
    head_cache: marketplace_git_sources.SourceHeadCache,
    path_cache: marketplace_git_sources.SourcePathCache,
) -> CardPackUpdateInfo:
    source, error = read_installed_card_pack_source(pack_dir)
    if source is None:
        return CardPackUpdateInfo(
            index=index,
            name=pack_dir.name,
            pack_dir=pack_dir,
            status="unmanaged" if error is None else "invalid_metadata",
            detail="no sidecar metadata" if error is None else error,
        )

    if not (pack_dir / CARD_PACK_MANIFEST_FILENAME).is_file():
        return CardPackUpdateInfo(
            index=index,
            name=source.name,
            pack_dir=pack_dir,
            status="invalid_local_pack",
            detail=f"{CARD_PACK_MANIFEST_FILENAME} not found",
            current_revision=source.installed_revision,
            managed_source=source,
        )

    conflicting_paths = [
        path for path in source.installed_files if owners.get(path, set()) - {source.name}
    ]
    if conflicting_paths:
        preview = ", ".join(conflicting_paths[:3])
        if len(conflicting_paths) > 3:
            preview = f"{preview}, ..."
        return CardPackUpdateInfo(
            index=index,
            name=source.name,
            pack_dir=pack_dir,
            status="ownership_conflict",
            detail=f"ownership overlaps detected: {preview}",
            current_revision=source.installed_revision,
            managed_source=source,
        )

    evaluation = marketplace_git_sources.evaluate_installed_source_update(
        source,
        head_cache=head_cache,
        path_cache=path_cache,
        validate_local_source_path=lambda: marketplace_git_sources.validate_local_source_subdir(
            repo_url=source.repo_url,
            repo_subdir=source.repo_path,
            label="Card pack",
            validate_source_dir=lambda source_dir: validate_pack_source_dir(
                source_dir, source.repo_path
            ),
        ),
        content_changed_detail="card pack content changed",
        preflight_unpinned_local_path=True,
    )
    return CardPackUpdateInfo(
        index=index,
        name=source.name,
        pack_dir=pack_dir,
        status=evaluation.status,
        detail=evaluation.detail,
        current_revision=evaluation.current_revision,
        available_revision=evaluation.available_revision,
        managed_source=source,
    )
