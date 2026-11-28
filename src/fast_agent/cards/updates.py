"""Card pack update checks and update application."""

from __future__ import annotations

from collections.abc import Sequence  # noqa: TC003 - runtime type hints on public exports
from pathlib import Path  # noqa: TC003 - runtime type hints

from fast_agent.cards.install import install_marketplace_card_pack_sync, validate_pack_source_dir
from fast_agent.cards.models import (
    CARD_PACK_MANIFEST_FILENAME,
    LOCAL_REVISION,
    CardPackHeadCache,
    CardPackHeadResolution,
    CardPackPathCache,
    CardPackPathResolution,
    CardPackUpdateInfo,
    CardPackUpdateStatus,
    InstalledCardPackSource,
    MarketplaceCardPack,
    OwnershipConflictError,
)
from fast_agent.cards.provenance import (
    collect_installed_file_owners,
    compute_card_pack_content_fingerprint,
    read_installed_card_pack_source,
)
from fast_agent.marketplace import git_sources as marketplace_git_sources
from fast_agent.marketplace import update_status as marketplace_update_status
from fast_agent.marketplace.update_status import is_update_applicable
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
    head_cache: CardPackHeadCache = {}
    path_cache: CardPackPathCache = {}

    index = 0
    for pack_dir in sorted(destination_root.iterdir()):
        if not pack_dir.is_dir():
            continue
        index += 1
        update = _evaluate_card_pack_update(
            pack_dir=pack_dir,
            index=index,
            owners=owners,
            head_cache=head_cache,
            path_cache=path_cache,
        )
        updates.append(update)

    return updates


def apply_card_pack_updates(
    updates: Sequence[CardPackUpdateInfo],
    *,
    home_paths: HomePaths,
    force: bool,
) -> list[CardPackUpdateInfo]:
    destination_root = home_paths.card_packs.resolve()
    owners = collect_installed_file_owners(destination_root)
    head_cache: CardPackHeadCache = {}
    path_cache: CardPackPathCache = {}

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
                    detail="local modifications detected; rerun with --force",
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

        detail = "updated"
        if is_dirty and force:
            detail = "updated with --force (local changes overwritten)"

        results.append(
            CardPackUpdateInfo(
                index=refreshed.index,
                name=refreshed.name,
                pack_dir=install_result.pack_dir,
                status="updated",
                detail=detail,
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
    head_cache: CardPackHeadCache,
    path_cache: CardPackPathCache,
) -> CardPackUpdateInfo:
    source, error = read_installed_card_pack_source(pack_dir)
    if source is None:
        result = CardPackUpdateInfo(
            index=index,
            name=pack_dir.name,
            pack_dir=pack_dir,
            status="unmanaged" if error is None else "invalid_metadata",
            detail="no sidecar metadata" if error is None else error,
        )
    else:
        result = _evaluate_managed_card_pack_update(
            source,
            index=index,
            pack_dir=pack_dir,
            owners=owners,
            head_cache=head_cache,
            path_cache=path_cache,
        )
    return result


def _evaluate_managed_card_pack_update(
    source: InstalledCardPackSource,
    *,
    index: int,
    pack_dir: Path,
    owners: dict[str, set[str]],
    head_cache: CardPackHeadCache,
    path_cache: CardPackPathCache,
) -> CardPackUpdateInfo:
    preflight_update = _managed_card_pack_update_preflight(
        source,
        index=index,
        pack_dir=pack_dir,
        owners=owners,
    )
    if preflight_update is not None:
        result = preflight_update
    else:
        revision = _resolve_available_card_pack_revision(
            source,
            index=index,
            pack_dir=pack_dir,
            head_cache=head_cache,
        )
        if isinstance(revision, CardPackUpdateInfo):
            result = revision
        else:
            result = _evaluate_card_pack_path_update(
                source,
                index=index,
                pack_dir=pack_dir,
                available_revision=revision,
                path_cache=path_cache,
            )
    return result


def _managed_card_pack_update_preflight(
    source: InstalledCardPackSource,
    *,
    index: int,
    pack_dir: Path,
    owners: dict[str, set[str]],
) -> CardPackUpdateInfo | None:
    if not (pack_dir / CARD_PACK_MANIFEST_FILENAME).is_file():
        return _managed_card_pack_update(
            source,
            index=index,
            pack_dir=pack_dir,
            status="invalid_local_pack",
            detail=f"{CARD_PACK_MANIFEST_FILENAME} not found",
        )

    invalid_update = _preflight_card_pack_update(
        source,
        index=index,
        pack_dir=pack_dir,
        owners=owners,
    )
    if invalid_update is not None:
        return invalid_update

    if source.installed_commit is None and source.installed_revision == LOCAL_REVISION:
        return _managed_card_pack_update(
            source,
            index=index,
            pack_dir=pack_dir,
            status="unknown_revision",
            detail="source is local non-git; compare unavailable",
            available_revision=source.installed_revision,
        )
    return None


def _resolve_available_card_pack_revision(
    source: InstalledCardPackSource,
    *,
    index: int,
    pack_dir: Path,
    head_cache: CardPackHeadCache,
) -> str | CardPackUpdateInfo:
    resolved_revision = _resolve_source_revision(
        source,
        head_cache,
    )
    if resolved_revision.status is not None:
        return _managed_card_pack_update(
            source,
            index=index,
            pack_dir=pack_dir,
            status=resolved_revision.status,
            detail=resolved_revision.detail,
        )

    available_revision = resolved_revision.revision
    if available_revision is None:
        return _managed_card_pack_update(
            source,
            index=index,
            pack_dir=pack_dir,
            status="source_unreachable",
            detail="unable to resolve source revision",
        )
    return available_revision


def _evaluate_card_pack_path_update(
    source: InstalledCardPackSource,
    *,
    index: int,
    pack_dir: Path,
    available_revision: str,
    path_cache: CardPackPathCache,
) -> CardPackUpdateInfo:
    available_path = _resolve_source_path_oid(
        source,
        available_revision,
        path_cache,
    )
    if available_path.status is not None:
        return _managed_card_pack_update(
            source,
            index=index,
            pack_dir=pack_dir,
            status=available_path.status,
            detail=available_path.detail,
        )

    current_path_oid = source.installed_path_oid
    if current_path_oid is None and source.installed_commit is not None:
        current_path_oid = _resolve_source_path_oid(
            source,
            source.installed_commit,
            path_cache,
        ).path_oid

    current_revision = source.installed_commit or source.installed_revision
    decision = marketplace_update_status.decide_source_update_status(
        available_path_oid=available_path.path_oid,
        current_path_oid=current_path_oid,
        available_revision=available_revision,
        current_revision=current_revision,
        content_changed_detail="card pack content changed",
    )

    return CardPackUpdateInfo(
        index=index,
        name=source.name,
        pack_dir=pack_dir,
        status=decision.status,
        detail=decision.detail,
        current_revision=current_revision,
        available_revision=available_revision,
        managed_source=source,
    )


def _managed_card_pack_update(
    source: InstalledCardPackSource,
    *,
    index: int,
    pack_dir: Path,
    status: CardPackUpdateStatus,
    detail: str | None,
    current_revision: str | None = None,
    available_revision: str | None = None,
) -> CardPackUpdateInfo:
    return CardPackUpdateInfo(
        index=index,
        name=source.name,
        pack_dir=pack_dir,
        status=status,
        detail=detail,
        current_revision=current_revision or source.installed_revision,
        available_revision=available_revision,
        managed_source=source,
    )


def _preflight_card_pack_update(
    source: InstalledCardPackSource,
    *,
    index: int,
    pack_dir: Path,
    owners: dict[str, set[str]],
) -> CardPackUpdateInfo | None:
    conflicting_paths = _conflicting_installed_paths(source, owners)
    if conflicting_paths:
        return _managed_card_pack_update(
            source,
            index=index,
            pack_dir=pack_dir,
            status="ownership_conflict",
            detail=f"ownership overlaps detected: {_preview_paths(conflicting_paths)}",
        )

    source_path_error = _validate_source_path_exists(source)
    if source_path_error is not None:
        return _managed_card_pack_update(
            source,
            index=index,
            pack_dir=pack_dir,
            status="source_path_missing",
            detail=source_path_error,
        )

    return None


def _conflicting_installed_paths(
    source: InstalledCardPackSource,
    owners: dict[str, set[str]],
) -> list[str]:
    return [path for path in source.installed_files if owners.get(path, set()) - {source.name}]


def _preview_paths(paths: Sequence[str]) -> str:
    preview = ", ".join(paths[:3])
    if len(paths) > 3:
        return f"{preview}, ..."
    return preview


def _validate_source_path_exists(source: InstalledCardPackSource) -> str | None:
    local_repo = marketplace_git_sources.resolve_local_repo(source.repo_url)
    if local_repo is None:
        return None

    try:
        source_dir = marketplace_git_sources.resolve_repo_subdir(
            local_repo,
            source.repo_path,
            label="Card pack",
        )
    except ValueError as exc:
        return str(exc)

    try:
        validate_pack_source_dir(source_dir, source.repo_path)
    except FileNotFoundError as exc:
        return str(exc)

    return None


def _resolve_source_revision(
    source: InstalledCardPackSource,
    head_cache: CardPackHeadCache,
) -> CardPackHeadResolution:
    return marketplace_git_sources.resolve_source_revision(
        repo_url=source.repo_url,
        repo_ref=source.repo_ref,
        head_cache=head_cache,
        local_revision=LOCAL_REVISION,
        source_ref_missing_status="source_ref_missing",
        source_unreachable_status="source_unreachable",
        resolve_local_repo_fn=marketplace_git_sources.resolve_local_repo,
        resolve_git_commit_fn=marketplace_git_sources.resolve_git_commit,
    )


def _resolve_source_path_oid(
    source: InstalledCardPackSource,
    commit: str,
    path_cache: CardPackPathCache,
) -> CardPackPathResolution:
    return marketplace_git_sources.resolve_source_path_oid(
        repo_url=source.repo_url,
        repo_ref=source.repo_ref,
        repo_path=source.repo_path,
        commit=commit,
        path_cache=path_cache,
        source_ref_missing_status="source_ref_missing",
        source_unreachable_status="source_unreachable",
        source_path_missing_status="source_path_missing",
        resolve_local_repo_fn=marketplace_git_sources.resolve_local_repo,
        resolve_git_path_oid_fn=marketplace_git_sources.resolve_git_path_oid,
    )
