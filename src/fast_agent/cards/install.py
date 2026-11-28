"""Card pack installation, copy planning, ownership conflict checks, and removal."""

from __future__ import annotations

import shutil
import tempfile
from collections import defaultdict
from collections.abc import Sequence  # noqa: TC003 - runtime type hints
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

from fast_agent.cards.models import (
    CARD_PACK_MANIFEST_FILENAME,
    LOCAL_REVISION,
    CardPackInstallResult,
    CardPackManifest,
    CardPackRemovalResult,
    CardPackSourceOrigin,
    InstalledCardPackSource,
    LocalCardPack,
    MarketplaceCardPack,
    OwnershipConflictError,
    PlannedCopy,
    load_card_pack_manifest,
    normalize_repo_path,
    validate_manifest_install_path,
)
from fast_agent.cards.provenance import (
    build_installed_card_pack_source,
    collect_installed_file_owners,
    compute_card_pack_content_fingerprint,
    read_installed_card_pack_source,
    write_installed_card_pack_source,
)
from fast_agent.core.logging.logger import get_logger
from fast_agent.home import CONFIG_FILENAMES, PREFERRED_CONFIG_FILENAME, find_config_in_directory
from fast_agent.marketplace import git_sources as marketplace_git_sources
from fast_agent.marketplace import source_models as marketplace_source_models
from fast_agent.paths import HomePaths  # noqa: TC001 - runtime type hints on public exports
from fast_agent.utils.async_utils import run_in_thread
from fast_agent.utils.count_display import plural_label

logger = get_logger(__name__)

_ROUND_TRIP_YAML = YAML()
_ROUND_TRIP_YAML.preserve_quotes = True


def list_local_card_packs(*, home_paths: HomePaths) -> list[LocalCardPack]:
    destination_root = home_paths.card_packs.resolve()
    if not destination_root.exists() or not destination_root.is_dir():
        return []

    packs: list[LocalCardPack] = []
    index = 0
    for pack_dir in sorted(destination_root.iterdir()):
        if not pack_dir.is_dir():
            continue
        index += 1
        source, error = read_installed_card_pack_source(pack_dir)
        if source is not None:
            packs.append(
                LocalCardPack(
                    index=index,
                    name=source.name,
                    pack_dir=pack_dir,
                    source=source,
                    metadata_error=None,
                )
            )
            continue
        packs.append(
            LocalCardPack(
                index=index,
                name=pack_dir.name,
                pack_dir=pack_dir,
                source=None,
                metadata_error=error,
            )
        )
    return packs


async def install_marketplace_card_pack(
    pack: MarketplaceCardPack,
    *,
    home_paths: HomePaths,
    force: bool = False,
) -> CardPackInstallResult:
    return await run_in_thread(
        install_marketplace_card_pack_sync,
        pack,
        home_paths,
        force,
        False,
        None,
    )


def remove_local_card_pack(
    pack_name: str,
    *,
    home_paths: HomePaths,
) -> CardPackRemovalResult:
    destination_root = home_paths.card_packs.resolve()
    pack_dir = (destination_root / pack_name).resolve()
    if destination_root not in pack_dir.parents:
        raise ValueError("Card pack path is outside of managed card-packs directory.")
    if not pack_dir.exists():
        raise FileNotFoundError(f"Card pack not found: {pack_name}")

    source, error = read_installed_card_pack_source(pack_dir)
    if source is None:
        if error is not None:
            raise ValueError(f"invalid metadata: {error}")
        shutil.rmtree(pack_dir)
        return CardPackRemovalResult(pack_name=pack_name, removed_paths=(), skipped_paths=())

    owners = collect_installed_file_owners(destination_root)
    removed_paths: list[str] = []
    skipped_paths: list[str] = []
    for relative in source.installed_files:
        owner_set = owners.get(relative, set())
        target = (home_paths.root / relative).resolve()
        if owner_set != {source.name}:
            skipped_paths.append(relative)
            continue
        if target.exists() and target.is_file():
            target.unlink()
            removed_paths.append(relative)
            prune_empty_parents(target.parent, stop_at=home_paths.root.resolve())

    shutil.rmtree(pack_dir)
    return CardPackRemovalResult(
        pack_name=source.name,
        removed_paths=tuple(sorted(removed_paths)),
        skipped_paths=tuple(sorted(skipped_paths)),
    )


def install_marketplace_card_pack_sync(
    pack: MarketplaceCardPack,
    home_paths: HomePaths,
    force: bool,
    replace_existing: bool,
    pinned_revision: str | None,
) -> CardPackInstallResult:
    destination_root = home_paths.card_packs.resolve()
    destination_root.mkdir(parents=True, exist_ok=True)
    home_paths.agent_cards.mkdir(parents=True, exist_ok=True)
    home_paths.tool_cards.mkdir(parents=True, exist_ok=True)

    install_root = destination_root / pack.name
    if install_root.exists() and not replace_existing:
        raise FileExistsError(f"Card pack already exists: {pack.name}")

    previous_source: InstalledCardPackSource | None = None
    if install_root.exists():
        previous_source, previous_error = read_installed_card_pack_source(install_root)
        if previous_source is None and previous_error is not None:
            raise ValueError(f"invalid metadata for existing pack: {previous_error}")

    current_owned_files = set(previous_source.installed_files if previous_source else ())
    owners = collect_installed_file_owners(destination_root)

    with tempfile.TemporaryDirectory(
        dir=destination_root,
        prefix=f".{pack.name}.staging-",
    ) as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        staged_pack_dir = temp_dir / pack.name
        copied_source = _copy_pack_from_marketplace_source(
            pack,
            destination_dir=staged_pack_dir,
            pinned_revision=pinned_revision,
        )

        manifest = load_card_pack_manifest(staged_pack_dir)
        plan = build_install_copy_plan(
            staged_pack_dir,
            manifest,
            home_root=home_paths.root,
        )
        plan, mergeable_unmanaged_files = _merge_last_used_model_into_copy_plan(
            copy_plan=plan,
            temp_dir=temp_dir,
            home_root=home_paths.root,
            owners=owners,
            current_pack=pack.name,
            current_owned_files=current_owned_files,
        )

        conflicts, overwritten_by_owner = _collect_install_conflicts(
            copy_plan=plan,
            home_root=home_paths.root,
            owners=owners,
            current_pack=pack.name,
            current_owned_files=current_owned_files,
            mergeable_unmanaged_files=mergeable_unmanaged_files,
            force=force,
        )
        if conflicts:
            raise OwnershipConflictError("; ".join(conflicts))

        installed_files = tuple(sorted(item.destination_relative for item in plan))
        _apply_copy_plan(
            copy_plan=plan,
            home_root=home_paths.root,
            current_owned_files=current_owned_files,
            new_owned_files=set(installed_files),
        )

        _revoke_overwritten_ownership(
            home_paths=home_paths,
            overwritten_by_owner=overwritten_by_owner,
        )

        fingerprint = compute_card_pack_content_fingerprint(
            home_paths.root,
            installed_files,
        )
        source = build_installed_card_pack_source(
            pack=pack,
            source_origin=copied_source.origin,
            installed_commit=copied_source.commit,
            installed_path_oid=copied_source.path_oid,
            fingerprint=fingerprint,
            installed_files=installed_files,
        )
        write_installed_card_pack_source(staged_pack_dir, source)

        if install_root.exists():
            marketplace_git_sources.atomic_replace_directory(
                existing_dir=install_root,
                staged_dir=staged_pack_dir,
            )
        else:
            staged_pack_dir.replace(install_root)

    return CardPackInstallResult(
        pack_dir=install_root,
        installed_files=installed_files,
        source=source,
    )


def _copy_pack_from_marketplace_source(
    pack: MarketplaceCardPack,
    *,
    destination_dir: Path,
    pinned_revision: str | None,
) -> marketplace_source_models.SourceCopyResult[CardPackSourceOrigin]:
    checkout_ref = marketplace_git_sources.pinned_checkout_ref(
        pinned_revision,
        local_revision=LOCAL_REVISION,
    )
    local_repo = marketplace_git_sources.resolve_local_repo(pack.repo_url)
    if local_repo is not None:
        requested_revision = checkout_ref or pack.repo_ref
        if requested_revision:
            commit = marketplace_git_sources.resolve_git_commit(local_repo, requested_revision)
            if commit is None:
                raise FileNotFoundError(f"Card pack source ref not found: {requested_revision}")
            _copy_pack_source_from_git_commit(
                repo_root=local_repo,
                commit=commit,
                repo_path=pack.repo_subdir,
                destination_dir=destination_dir,
            )
        else:
            source_dir = marketplace_git_sources.resolve_repo_subdir(
                local_repo,
                pack.repo_subdir,
                label="Card pack",
            )
            validate_pack_source_dir(source_dir, pack.repo_subdir)
            shutil.copytree(source_dir, destination_dir)
            if marketplace_git_sources.is_git_source_dirty(local_repo, source_dir):
                return marketplace_source_models.SourceCopyResult(
                    origin="local",
                    commit=None,
                    path_oid=None,
                )
            commit = marketplace_git_sources.resolve_git_commit(local_repo, "HEAD")

        path_oid = marketplace_git_sources.resolve_git_path_oid_if_commit(
            local_repo,
            commit,
            pack.repo_subdir,
            resolve_git_path_oid_fn=marketplace_git_sources.resolve_git_path_oid,
        )
        return marketplace_source_models.SourceCopyResult(
            origin="local",
            commit=commit,
            path_oid=path_oid,
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        marketplace_git_sources.clone_sparse_checkout(
            repo_url=pack.repo_url,
            repo_ref=pack.repo_ref,
            repo_subdir=pack.repo_subdir,
            destination_dir=tmp_path,
            checkout_ref=checkout_ref,
        )

        source_dir = marketplace_git_sources.resolve_repo_subdir(
            tmp_path,
            pack.repo_subdir,
            label="Card pack",
        )
        validate_pack_source_dir(source_dir, pack.repo_subdir)

        shutil.copytree(source_dir, destination_dir)

        commit = marketplace_git_sources.resolve_git_commit(tmp_path, "HEAD")
        path_oid = marketplace_git_sources.resolve_git_path_oid_if_commit(
            tmp_path,
            commit,
            pack.repo_subdir,
            resolve_git_path_oid_fn=marketplace_git_sources.resolve_git_path_oid,
        )
        return marketplace_source_models.SourceCopyResult(
            origin="remote",
            commit=commit,
            path_oid=path_oid,
        )


def validate_pack_source_dir(source_dir: Path, repo_path: str) -> None:
    if not source_dir.exists() or not source_dir.is_dir():
        raise FileNotFoundError(f"Card pack path not found in repository: {repo_path}")
    if not (source_dir / CARD_PACK_MANIFEST_FILENAME).is_file():
        raise FileNotFoundError(
            f"{CARD_PACK_MANIFEST_FILENAME} not found in repository path: {repo_path}"
        )


def _copy_pack_source_from_git_commit(
    *,
    repo_root: Path,
    commit: str,
    repo_path: str,
    destination_dir: Path,
) -> None:
    marketplace_git_sources.copy_git_path_from_commit(
        repo_root=repo_root,
        commit=commit,
        repo_subdir=repo_path,
        destination_dir=destination_dir,
        missing_message=f"Card pack source path not found at revision {commit}: {repo_path}",
    )
    validate_pack_source_dir(destination_dir, repo_path)


def build_install_copy_plan(
    pack_root: Path,
    manifest: CardPackManifest,
    *,
    home_root: Path,
) -> list[PlannedCopy]:
    plan: list[PlannedCopy] = []

    for entry in manifest.agent_cards:
        source = _resolve_pack_source_path(pack_root, entry)
        destination_relative = str(PurePosixPath("agent-cards") / PurePosixPath(entry).name)
        _ensure_home_target_path(destination_relative, home_root)
        plan.append(PlannedCopy(source=source, destination_relative=destination_relative))

    for entry in manifest.tool_cards:
        source = _resolve_pack_source_path(pack_root, entry)
        destination_relative = str(PurePosixPath("tool-cards") / PurePosixPath(entry).name)
        _ensure_home_target_path(destination_relative, home_root)
        plan.append(PlannedCopy(source=source, destination_relative=destination_relative))

    for entry in manifest.files:
        source = _resolve_pack_source_path(pack_root, entry)
        destination_relative = _resolve_manifest_file_install_path(
            validate_manifest_install_path(entry),
            home_root=home_root,
        )
        _ensure_home_target_path(destination_relative, home_root)
        plan.append(PlannedCopy(source=source, destination_relative=destination_relative))

    deduped: dict[str, PlannedCopy] = {}
    for item in plan:
        deduped[item.destination_relative] = item
    return [deduped[key] for key in sorted(deduped.keys())]


def _collect_install_conflicts(
    *,
    copy_plan: Sequence[PlannedCopy],
    home_root: Path,
    owners: dict[str, set[str]],
    current_pack: str,
    current_owned_files: set[str],
    mergeable_unmanaged_files: set[str],
    force: bool,
) -> tuple[list[str], dict[str, set[str]]]:
    conflicts: list[str] = []
    overwritten_by_owner: dict[str, set[str]] = defaultdict(set)

    for item in copy_plan:
        relative = item.destination_relative
        owner_set = set(owners.get(relative, set()))
        owner_set.discard(current_pack)

        target = (home_root / relative).resolve()

        if owner_set and not force:
            owner_list = ", ".join(sorted(owner_set))
            conflicts.append(f"{relative} is owned by another pack: {owner_list}")
            continue

        if (
            target.exists()
            and not owner_set
            and relative not in current_owned_files
            and relative not in mergeable_unmanaged_files
        ):
            conflicts.append(f"{relative} already exists and is unmanaged")
            continue

        if owner_set and force:
            for owner in owner_set:
                overwritten_by_owner[owner].add(relative)

    return conflicts, overwritten_by_owner


def _merge_last_used_model_into_copy_plan(
    *,
    copy_plan: Sequence[PlannedCopy],
    temp_dir: Path,
    home_root: Path,
    owners: dict[str, set[str]],
    current_pack: str,
    current_owned_files: set[str],
) -> tuple[list[PlannedCopy], set[str]]:
    merged_plan: list[PlannedCopy] = []
    mergeable_unmanaged_files: set[str] = set()

    for item in copy_plan:
        if item.destination_relative not in CONFIG_FILENAMES:
            merged_plan.append(item)
            continue

        target = (home_root / item.destination_relative).resolve()
        if not target.exists() or not target.is_file():
            merged_plan.append(item)
            continue

        owner_set = set(owners.get(item.destination_relative, set()))
        owner_set.discard(current_pack)
        if owner_set:
            merged_plan.append(item)
            continue

        is_unmanaged_target = item.destination_relative not in current_owned_files
        preserved_last_used = _extract_installable_last_used_model(
            target,
            require_last_used_only=is_unmanaged_target,
        )
        if preserved_last_used is None:
            merged_plan.append(item)
            continue

        merged_source = temp_dir / f".merged-{Path(item.destination_relative).name}"
        _write_merged_last_used_config(
            source_path=item.source,
            destination_path=merged_source,
            last_used_model=preserved_last_used,
        )
        merged_plan.append(
            PlannedCopy(
                source=merged_source,
                destination_relative=item.destination_relative,
            )
        )
        if is_unmanaged_target:
            mergeable_unmanaged_files.add(item.destination_relative)

    return merged_plan, mergeable_unmanaged_files


def _resolve_manifest_file_install_path(relative: str, *, home_root: Path) -> str:
    if relative not in CONFIG_FILENAMES:
        return relative

    existing_config = find_config_in_directory(home_root)
    if existing_config is not None:
        return existing_config.name

    return PREFERRED_CONFIG_FILENAME


def _extract_installable_last_used_model(
    config_path: Path,
    *,
    require_last_used_only: bool,
) -> str | None:
    payload = _load_yaml_mapping(config_path)
    last_used_model = _system_last_used_model_reference(payload)
    if payload is None or last_used_model is None:
        return None

    if require_last_used_only and not _is_last_used_only_config(payload):
        return None

    return last_used_model


def _load_yaml_mapping(config_path: Path) -> dict[str, Any] | None:
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError):
        return None

    if not isinstance(payload, dict):
        return None
    return payload


def _system_last_used_model_reference(payload: dict[str, Any] | None) -> str | None:
    if payload is None:
        return None
    model_references = payload.get("model_references")
    if not isinstance(model_references, dict):
        return None

    system_references = model_references.get("system")
    if not isinstance(system_references, dict):
        return None

    raw_last_used = system_references.get("last_used")
    if not isinstance(raw_last_used, str):
        return None

    last_used_model = raw_last_used.strip()
    if not last_used_model:
        return None
    return last_used_model


def _is_last_used_only_config(payload: dict[str, Any]) -> bool:
    normalized_payload = _prune_empty_config_nodes(payload)
    return normalized_payload == {
        "model_references": {
            "system": {
                "last_used": normalized_payload["model_references"]["system"]["last_used"],
            }
        }
    }


def _prune_empty_config_nodes(value: Any) -> Any:
    if isinstance(value, dict):
        normalized_mapping: dict[str, Any] = {}
        for key, child in value.items():
            normalized_child = _prune_empty_config_nodes(child)
            if normalized_child in ({}, [], None):
                continue
            normalized_mapping[key] = normalized_child
        return normalized_mapping

    if isinstance(value, list):
        return [
            normalized_child
            for child in value
            if (normalized_child := _prune_empty_config_nodes(child)) not in ({}, [], None)
        ]

    return value


def _write_merged_last_used_config(
    *,
    source_path: Path,
    destination_path: Path,
    last_used_model: str,
) -> None:
    document = _load_round_trip_mapping(source_path)
    _set_last_used_model_reference(document, last_used_model)
    _write_round_trip_mapping(document, destination_path)


def _load_round_trip_mapping(path: Path) -> CommentedMap:
    with path.open("r", encoding="utf-8") as handle:
        payload = _ROUND_TRIP_YAML.load(handle)

    if payload is None:
        return CommentedMap()
    if isinstance(payload, CommentedMap):
        return payload
    if isinstance(payload, dict):
        return CommentedMap(payload)
    raise ValueError(f"Top-level YAML at {path} must be a mapping")


def _set_last_used_model_reference(document: CommentedMap, last_used_model: str) -> None:
    model_references = document.get("model_references")
    if not isinstance(model_references, dict):
        model_references = CommentedMap()
        document["model_references"] = model_references

    system_references = model_references.get("system")
    if not isinstance(system_references, dict):
        system_references = CommentedMap()
        model_references["system"] = system_references

    system_references["last_used"] = last_used_model


def _write_round_trip_mapping(document: CommentedMap, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        _ROUND_TRIP_YAML.dump(document, handle)


def _apply_copy_plan(
    *,
    copy_plan: Sequence[PlannedCopy],
    home_root: Path,
    current_owned_files: set[str],
    new_owned_files: set[str],
) -> None:
    for item in copy_plan:
        target = (home_root / item.destination_relative).resolve()
        _atomic_copy_file(item.source, target)

    stale_files = sorted(current_owned_files - new_owned_files)
    for relative in stale_files:
        target = (home_root / relative).resolve()
        if target.exists() and target.is_file():
            target.unlink()
            prune_empty_parents(target.parent, stop_at=home_root.resolve())


def sync_pack_from_environment(
    *,
    copy_plan: Sequence[PlannedCopy],
    home_root: Path,
) -> list[str]:
    missing: list[str] = []
    home_root_resolved = home_root.resolve()
    for item in copy_plan:
        env_file = (home_root_resolved / item.destination_relative).resolve()
        try:
            env_file.relative_to(home_root_resolved)
        except ValueError:
            missing.append(item.destination_relative)
            continue

        if not env_file.exists() or not env_file.is_file():
            missing.append(item.destination_relative)
            continue

        _atomic_copy_file(env_file, item.source)

    return missing


def format_missing_installed_files_detail(missing_files: Sequence[str]) -> str:
    preview = ", ".join(missing_files[:3])
    if len(missing_files) > 3:
        preview = f"{preview}, ..."
    file_label = plural_label(len(missing_files), "file")
    return f"missing installed {file_label} in environment: {preview}"


def sync_directory_contents(
    *,
    source_root: Path,
    target_root: Path,
    ignore_names: set[str] | None = None,
) -> None:
    source_root = source_root.resolve()
    target_root = target_root.resolve()
    ignored = ignore_names or set()

    source_files: set[str] = set()
    for path in source_root.rglob("*"):
        if not path.is_file():
            continue
        relative_parts = path.relative_to(source_root).parts
        if path.name in ignored or any(part in ignored for part in relative_parts):
            continue
        relative = path.relative_to(source_root).as_posix()
        source_files.add(relative)
        _atomic_copy_file(path, target_root / relative)

    if not target_root.exists() or not target_root.is_dir():
        return

    stale_files: list[Path] = []
    for path in target_root.rglob("*"):
        if not path.is_file():
            continue
        relative_parts = path.relative_to(target_root).parts
        if path.name in ignored or any(part in ignored for part in relative_parts):
            continue
        relative = path.relative_to(target_root).as_posix()
        if relative not in source_files:
            stale_files.append(path)

    for path in stale_files:
        path.unlink(missing_ok=True)
        prune_empty_parents(path.parent, stop_at=target_root)


def _atomic_copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    ) as temp_file:
        temp_path = Path(temp_file.name)

    try:
        shutil.copy2(source, temp_path)
        temp_path.replace(target)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def _revoke_overwritten_ownership(
    *,
    home_paths: HomePaths,
    overwritten_by_owner: dict[str, set[str]],
) -> None:
    if not overwritten_by_owner:
        return

    destination_root = home_paths.card_packs.resolve()
    for owner, overwritten in overwritten_by_owner.items():
        owner_dir = destination_root / owner
        source, error = read_installed_card_pack_source(owner_dir)
        if source is None:
            if error:
                logger.warning(
                    "Unable to update overwritten card pack sidecar",
                    data={"owner": owner, "error": error},
                )
            continue

        retained = tuple(path for path in source.installed_files if path not in overwritten)
        updated = replace(
            source,
            content_fingerprint=compute_card_pack_content_fingerprint(
                home_paths.root,
                retained,
            ),
            installed_files=retained,
        )
        write_installed_card_pack_source(owner_dir, updated)


def _resolve_pack_source_path(pack_root: Path, relative_path: str) -> Path:
    pack_root = pack_root.resolve()
    source = (pack_root / relative_path).resolve()
    try:
        source.relative_to(pack_root)
    except ValueError as exc:
        raise ValueError(f"Path escapes pack root: {relative_path}") from exc

    if not source.exists() or not source.is_file():
        raise FileNotFoundError(f"Referenced file not found: {relative_path}")

    return source


def _ensure_home_target_path(relative_path: str, home_root: Path) -> None:
    normalized = normalize_repo_path(relative_path)
    if not normalized:
        raise ValueError(f"Invalid install target path: {relative_path}")
    target = (home_root / normalized).resolve()
    try:
        target.relative_to(home_root.resolve())
    except ValueError as exc:
        raise ValueError(f"Install target escapes environment root: {relative_path}") from exc


def prune_empty_parents(path: Path, *, stop_at: Path) -> None:
    current = path.resolve()
    root = stop_at.resolve()
    while current != root and root in current.parents:
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent
