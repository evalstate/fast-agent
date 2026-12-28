"""Card pack publishing workspace, git sync, and status formatting."""

from __future__ import annotations

import contextlib
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fast_agent.cards.install import (
    build_install_copy_plan,
    format_missing_installed_files_detail,
    sync_directory_contents,
    sync_pack_from_environment,
)
from fast_agent.cards.models import (
    CARD_PACK_SOURCE_FILENAME,
    CardPackPublishResult,
    CardPackPublishStatus,
    InstalledCardPackSource,
    load_card_pack_manifest,
)
from fast_agent.cards.provenance import (
    read_installed_card_pack_source,
    refresh_published_sidecar,
)
from fast_agent.marketplace import git_sources as marketplace_git_sources
from fast_agent.marketplace.update_status import clean_update_status_detail
from fast_agent.paths import HomePaths  # noqa: TC001 - runtime type hints on public exports

CARD_PACK_PUBLISH_SUCCESS_STATUSES: frozenset[CardPackPublishStatus] = frozenset(
    {"published", "committed", "no_changes"}
)
CARD_PACK_PUBLISH_FAILURE_STATUSES: frozenset[CardPackPublishStatus] = frozenset({"publish_failed"})
CARD_PACK_PUBLISH_STATUS_LABELS: dict[CardPackPublishStatus, str] = {
    "published": "published",
    "committed": "committed locally",
    "no_changes": "no changes",
    "unmanaged": "unmanaged",
    "invalid_metadata": "invalid metadata",
    "source_unreachable": "source unavailable",
    "source_path_missing": "source path missing",
    "missing_managed_files": "missing managed files",
    "publish_failed": "publish failed",
}
CARD_PACK_PUBLISH_WARNING_STATUSES: frozenset[CardPackPublishStatus] = frozenset(
    status
    for status in CARD_PACK_PUBLISH_STATUS_LABELS
    if status not in CARD_PACK_PUBLISH_SUCCESS_STATUSES and status != "unmanaged"
)
CARD_PACK_PUBLISH_STATUS_STYLES: dict[CardPackPublishStatus, str | None] = {
    **{status: "green" for status in CARD_PACK_PUBLISH_SUCCESS_STATUSES},
    **{status: "yellow" for status in CARD_PACK_PUBLISH_WARNING_STATUSES},
}


def format_card_pack_publish_status(result: CardPackPublishResult) -> tuple[str, str | None]:
    status_text = CARD_PACK_PUBLISH_STATUS_LABELS[result.status]
    detail = clean_update_status_detail(result.detail)
    if detail:
        status_text = f"{status_text}: {detail}"

    return status_text, CARD_PACK_PUBLISH_STATUS_STYLES.get(result.status)


def is_card_pack_publish_success(status: CardPackPublishStatus) -> bool:
    return status in CARD_PACK_PUBLISH_SUCCESS_STATUSES


def is_card_pack_publish_failure(status: CardPackPublishStatus) -> bool:
    return status in CARD_PACK_PUBLISH_FAILURE_STATUSES


@dataclass(frozen=True)
class _PublishWorkspace:
    repo_root: Path
    retained_temp_dir: Path | None


def publish_local_card_pack(
    pack_dir: Path,
    *,
    home_paths: HomePaths,
    push: bool = True,
    commit_message: str | None = None,
    temp_dir: Path | None = None,
    keep_temp: bool = False,
) -> CardPackPublishResult:
    source, error = read_installed_card_pack_source(pack_dir)
    if source is None:
        result = CardPackPublishResult(
            pack_name=pack_dir.name,
            pack_dir=pack_dir,
            status="unmanaged" if error is None else "invalid_metadata",
            detail="no sidecar metadata" if error is None else error,
        )
    else:
        with contextlib.ExitStack() as stack:
            result = _publish_managed_local_card_pack(
                source,
                pack_dir=pack_dir,
                home_paths=home_paths,
                push=push,
                commit_message=commit_message,
                temp_dir=temp_dir,
                keep_temp=keep_temp,
                stack=stack,
            )
    return result


def _publish_managed_local_card_pack(
    source: InstalledCardPackSource,
    *,
    pack_dir: Path,
    home_paths: HomePaths,
    push: bool,
    commit_message: str | None,
    temp_dir: Path | None,
    keep_temp: bool,
    stack: contextlib.ExitStack,
) -> CardPackPublishResult:
    workspace = _prepare_publish_workspace(
        source,
        pack_dir=pack_dir,
        temp_dir=temp_dir,
        keep_temp=keep_temp,
        stack=stack,
    )
    if isinstance(workspace, CardPackPublishResult):
        result = workspace
    else:
        destination = _resolve_publish_destination(source, pack_dir, workspace)
        if isinstance(destination, CardPackPublishResult):
            result = destination
        else:
            sync_result = _sync_publish_content(
                source,
                pack_dir=pack_dir,
                home_paths=home_paths,
                destination_pack_dir=destination,
                workspace=workspace,
            )
            if sync_result is not None:
                result = sync_result
            else:
                result = _finish_staged_publish(
                    source,
                    pack_dir=pack_dir,
                    home_paths=home_paths,
                    workspace=workspace,
                    push=push,
                    commit_message=commit_message,
                )
    return result


def _finish_staged_publish(
    source: InstalledCardPackSource,
    *,
    pack_dir: Path,
    home_paths: HomePaths,
    workspace: _PublishWorkspace,
    push: bool,
    commit_message: str | None,
) -> CardPackPublishResult:
    status = _stage_publish_changes(source, pack_dir, workspace)
    if isinstance(status, CardPackPublishResult):
        result = status
    elif not status:
        result = _finish_publish_without_changes(
            source,
            pack_dir=pack_dir,
            home_paths=home_paths,
            workspace=workspace,
        )
    else:
        commit = _commit_publish_changes(
            source,
            pack_dir=pack_dir,
            home_paths=home_paths,
            workspace=workspace,
            commit_message=commit_message,
        )
        if isinstance(commit, CardPackPublishResult):
            result = commit
        elif not push:
            result = _publish_result(
                source,
                pack_dir=pack_dir,
                workspace=workspace,
                status="committed",
                detail="changes committed locally; push skipped (--no-push)",
                commit=commit,
            )
        else:
            result = _push_published_card_pack(
                source,
                pack_dir=pack_dir,
                workspace=workspace,
                commit=commit,
            )
    return result


def _publish_result(
    source: InstalledCardPackSource,
    *,
    pack_dir: Path,
    workspace: _PublishWorkspace,
    status: CardPackPublishStatus,
    detail: str | None,
    commit: str | None = None,
    patch_path: Path | None = None,
) -> CardPackPublishResult:
    return CardPackPublishResult(
        pack_name=source.name,
        pack_dir=pack_dir,
        status=status,
        detail=detail,
        repo_root=workspace.repo_root,
        repo_path=source.repo_path,
        commit=commit,
        patch_path=patch_path,
        retained_temp_dir=workspace.retained_temp_dir,
    )


def _prepare_publish_workspace(
    source: InstalledCardPackSource,
    *,
    pack_dir: Path,
    temp_dir: Path | None,
    keep_temp: bool,
    stack: contextlib.ExitStack,
) -> _PublishWorkspace | CardPackPublishResult:
    local_repo = marketplace_git_sources.resolve_local_repo(source.repo_url)
    if local_repo is not None:
        return _PublishWorkspace(repo_root=local_repo, retained_temp_dir=None)

    temp_parent = temp_dir.expanduser().resolve() if temp_dir is not None else None
    if temp_parent is not None:
        temp_parent.mkdir(parents=True, exist_ok=True)

    retained_temp_dir: Path | None = None
    if keep_temp:
        repo_root = Path(
            tempfile.mkdtemp(
                dir=str(temp_parent) if temp_parent is not None else None,
                prefix=f".{source.name}.publish-",
            )
        )
        retained_temp_dir = repo_root
    else:
        repo_root = Path(
            stack.enter_context(
                tempfile.TemporaryDirectory(
                    dir=str(temp_parent) if temp_parent is not None else None,
                    prefix=f".{source.name}.publish-",
                )
            )
        )

    workspace = _PublishWorkspace(repo_root=repo_root, retained_temp_dir=retained_temp_dir)
    clone_error = _clone_publish_repository(source=source, destination_dir=repo_root)
    if clone_error is None:
        return workspace
    return _publish_result(
        source,
        pack_dir=pack_dir,
        workspace=workspace,
        status="source_unreachable",
        detail=clone_error,
    )


def _resolve_publish_destination(
    source: InstalledCardPackSource,
    pack_dir: Path,
    workspace: _PublishWorkspace,
) -> Path | CardPackPublishResult:
    try:
        return marketplace_git_sources.resolve_repo_subdir(
            workspace.repo_root,
            source.repo_path,
            label="Card pack",
        )
    except ValueError as exc:
        return _publish_result(
            source,
            pack_dir=pack_dir,
            workspace=workspace,
            status="source_path_missing",
            detail=str(exc),
        )


def _sync_publish_content(
    source: InstalledCardPackSource,
    *,
    pack_dir: Path,
    home_paths: HomePaths,
    destination_pack_dir: Path,
    workspace: _PublishWorkspace,
) -> CardPackPublishResult | None:
    try:
        manifest = load_card_pack_manifest(pack_dir)
        plan = build_install_copy_plan(pack_dir, manifest, home_root=home_paths.root)
        missing_files = sync_pack_from_environment(
            copy_plan=plan,
            home_root=home_paths.root,
        )
    except Exception as exc:
        return _publish_result(
            source,
            pack_dir=pack_dir,
            workspace=workspace,
            status="publish_failed",
            detail=str(exc),
        )

    if missing_files:
        return _publish_result(
            source,
            pack_dir=pack_dir,
            workspace=workspace,
            status="missing_managed_files",
            detail=format_missing_installed_files_detail(missing_files),
        )

    try:
        sync_directory_contents(
            source_root=pack_dir,
            target_root=destination_pack_dir,
            ignore_names={CARD_PACK_SOURCE_FILENAME, ".publish"},
        )
    except Exception as exc:
        return _publish_result(
            source,
            pack_dir=pack_dir,
            workspace=workspace,
            status="publish_failed",
            detail=str(exc),
        )
    return None


def _stage_publish_changes(
    source: InstalledCardPackSource,
    pack_dir: Path,
    workspace: _PublishWorkspace,
) -> str | CardPackPublishResult:
    _ensure_git_identity(workspace.repo_root)

    add_result = subprocess.run(
        ["git", "-C", str(workspace.repo_root), "add", "--all", "--", source.repo_path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if add_result.returncode != 0:
        return _publish_result(
            source,
            pack_dir=pack_dir,
            workspace=workspace,
            status="publish_failed",
            detail=marketplace_git_sources.subprocess_failure_detail(
                add_result,
                "git add failed",
            ),
        )

    status_result = subprocess.run(
        ["git", "-C", str(workspace.repo_root), "status", "--porcelain", "--", source.repo_path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if status_result.returncode != 0:
        return _publish_result(
            source,
            pack_dir=pack_dir,
            workspace=workspace,
            status="publish_failed",
            detail=marketplace_git_sources.subprocess_failure_detail(
                status_result,
                "git status failed",
            ),
        )
    return status_result.stdout.strip()


def _finish_publish_without_changes(
    source: InstalledCardPackSource,
    *,
    pack_dir: Path,
    home_paths: HomePaths,
    workspace: _PublishWorkspace,
) -> CardPackPublishResult:
    current_commit = marketplace_git_sources.resolve_git_commit(workspace.repo_root, "HEAD")
    if current_commit:
        metadata_error = _refresh_publish_sidecar_safely(
            pack_dir=pack_dir,
            source=source,
            home_paths=home_paths,
            repo_root=workspace.repo_root,
            commit=current_commit,
            detail_prefix="published content but failed to update metadata",
        )
        if metadata_error is not None:
            return _publish_result(
                source,
                pack_dir=pack_dir,
                workspace=workspace,
                status="publish_failed",
                detail=metadata_error,
                commit=current_commit,
            )
    return _publish_result(
        source,
        pack_dir=pack_dir,
        workspace=workspace,
        status="no_changes",
        detail="source repository already matches local pack",
        commit=current_commit,
    )


def _commit_publish_changes(
    source: InstalledCardPackSource,
    *,
    pack_dir: Path,
    home_paths: HomePaths,
    workspace: _PublishWorkspace,
    commit_message: str | None,
) -> str | CardPackPublishResult | None:
    message = commit_message or f"Update card pack {source.name}"
    commit_result = subprocess.run(
        ["git", "-C", str(workspace.repo_root), "commit", "-m", message],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if commit_result.returncode != 0:
        return _publish_result(
            source,
            pack_dir=pack_dir,
            workspace=workspace,
            status="publish_failed",
            detail=marketplace_git_sources.subprocess_failure_detail(
                commit_result,
                "git commit failed",
            ),
        )

    commit = marketplace_git_sources.resolve_git_commit(workspace.repo_root, "HEAD")
    if not commit:
        return commit

    metadata_error = _refresh_publish_sidecar_safely(
        pack_dir=pack_dir,
        source=source,
        home_paths=home_paths,
        repo_root=workspace.repo_root,
        commit=commit,
        detail_prefix="committed but failed to update metadata",
    )
    if metadata_error is None:
        return commit
    return _publish_result(
        source,
        pack_dir=pack_dir,
        workspace=workspace,
        status="publish_failed",
        detail=metadata_error,
        commit=commit,
    )


def _push_published_card_pack(
    source: InstalledCardPackSource,
    *,
    pack_dir: Path,
    workspace: _PublishWorkspace,
    commit: str | None,
) -> CardPackPublishResult:
    push_result = subprocess.run(
        ["git", "-C", str(workspace.repo_root), "push"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if push_result.returncode == 0:
        return _publish_result(
            source,
            pack_dir=pack_dir,
            workspace=workspace,
            status="published",
            detail="changes pushed to remote",
            commit=commit,
        )

    push_error = marketplace_git_sources.subprocess_failure_detail(
        push_result,
        "git push failed",
    )
    patch_path = _write_publish_patch(
        repo_root=workspace.repo_root,
        pack_dir=pack_dir,
        commit=commit,
    )
    return _publish_result(
        source,
        pack_dir=pack_dir,
        workspace=workspace,
        status="publish_failed",
        detail=f"push failed: {push_error}" if push_error else "push failed",
        commit=commit,
        patch_path=patch_path,
    )


def _refresh_publish_sidecar_safely(
    *,
    pack_dir: Path,
    source: InstalledCardPackSource,
    home_paths: HomePaths,
    repo_root: Path,
    commit: str,
    detail_prefix: str,
) -> str | None:
    try:
        refresh_published_sidecar(
            pack_dir=pack_dir,
            source=source,
            home_paths=home_paths,
            repo_root=repo_root,
            commit=commit,
        )
    except Exception as exc:
        return f"{detail_prefix}: {exc}"
    return None


def _clone_publish_repository(
    *, source: InstalledCardPackSource, destination_dir: Path
) -> str | None:
    clone_args = [
        "git",
        "clone",
        "--depth",
        "1",
        "--filter=blob:none",
        "--sparse",
    ]
    if source.repo_ref:
        clone_args.extend(["--branch", source.repo_ref])
    clone_args.extend([source.repo_url, str(destination_dir)])

    clone_result = subprocess.run(
        clone_args, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    if clone_result.returncode != 0:
        return marketplace_git_sources.subprocess_failure_detail(
            clone_result,
            "git clone failed",
        )

    sparse_result = subprocess.run(
        ["git", "-C", str(destination_dir), "sparse-checkout", "set", source.repo_path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if sparse_result.returncode != 0:
        return marketplace_git_sources.subprocess_failure_detail(
            sparse_result,
            "git sparse-checkout failed",
        )

    checkout_target = source.repo_ref or "HEAD"
    checkout_result = subprocess.run(
        ["git", "-C", str(destination_dir), "checkout", checkout_target],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if checkout_result.returncode != 0:
        return marketplace_git_sources.subprocess_failure_detail(
            checkout_result,
            "git checkout failed",
        )

    return None


def _ensure_git_identity(repo_root: Path) -> None:
    name_result = subprocess.run(
        ["git", "-C", str(repo_root), "config", "--get", "user.name"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    email_result = subprocess.run(
        ["git", "-C", str(repo_root), "config", "--get", "user.email"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    if name_result.returncode != 0 or not name_result.stdout.strip():
        subprocess.run(
            ["git", "-C", str(repo_root), "config", "user.name", "fast-agent"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

    if email_result.returncode != 0 or not email_result.stdout.strip():
        subprocess.run(
            ["git", "-C", str(repo_root), "config", "user.email", "fast-agent@localhost"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )


def _write_publish_patch(*, repo_root: Path, pack_dir: Path, commit: str | None) -> Path | None:
    if not commit:
        return None

    # Keep the patch as bytes: it may contain files that are not UTF-8.
    patch_result = subprocess.run(
        ["git", "-C", str(repo_root), "format-patch", "-1", commit, "--stdout"],
        capture_output=True,
        check=False,
    )
    if patch_result.returncode != 0 or not patch_result.stdout:
        return None

    publish_dir = pack_dir / ".publish"
    publish_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    commit_short = commit[:7]
    patch_path = publish_dir / f"{timestamp}-{commit_short}.patch"
    patch_path.write_bytes(patch_result.stdout)
    return patch_path
