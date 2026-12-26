"""Canonical observations at the filesystem tool boundary, never in staging I/O."""

from __future__ import annotations

from pathlib import Path, PurePath, PurePosixPath
from typing import TYPE_CHECKING

from fast_agent import trace

if TYPE_CHECKING:
    from fast_agent.patch.parser import Hunk
    from fast_agent.tools.edit_file_engine import EditFileResult
    from fast_agent.tools.execution_environment import EnvironmentFilesystem
    from fast_agent.tools.filesystem_tool_args import ReadTextFileArguments


def file_scope(path: PurePath, root: PurePath | None) -> str | None:
    """Classify known workspace paths without probing files or guessing special scopes."""
    if root is None or not root.is_absolute() or ".." in root.parts or ".." in path.parts:
        return None
    return "workspace" if (root / path).is_relative_to(root) else "computer"


def environment_root(filesystem: EnvironmentFilesystem) -> PurePosixPath | None:
    # Paths live on the provider, not on the host running fast-agent.
    return PurePosixPath(filesystem.cwd) if trace.enabled() else None


def environment_scope(path: str, filesystem: EnvironmentFilesystem) -> str | None:
    return file_scope(PurePosixPath(path), environment_root(filesystem))


def record_read(args: ReadTextFileArguments, scope: str | None = None) -> None:
    # ATIF records the requested range (inclusive, positive int32), not returned lines.
    start = args.line
    end = None
    if args.limit is not None:
        start = start or 1
        end = start + args.limit - 1
    trace.canonical(
        "file_read",
        path=args.path,
        scope=scope,
        line_start=start if start is not None and start < 2**31 else None,
        line_end=end if end is not None and end < 2**31 else None,
    )


def record_edit_result(result: EditFileResult) -> None:
    # Only a successful edit has a "created" flag; staged changes must be synced first.
    created = result.get("created")
    if created is not None:
        trace.canonical_update("file_write", operation="create" if created else "edit")


def _patch_scope(path: PurePath, root: PurePath | None) -> str | None:
    # Only local roots are concrete Paths. Never resolve a provider's path here.
    if isinstance(root, Path):
        try:
            path = (root / path).resolve()
        except (OSError, RuntimeError):
            return None
    return file_scope(path, root)


def _patch_action(hunk: Hunk, root: PurePath | None) -> tuple[str, dict[str, str]]:
    scope = _patch_scope(hunk.path, root)
    fields = {"path": str(hunk.path)}
    if hunk.kind == "delete":
        kind = "file_delete"
    elif hunk.kind == "update" and hunk.move_path is not None and hunk.move_path != hunk.path:
        kind = "file_move"
        fields = {"source": str(hunk.path), "destination": str(hunk.move_path)}
        if scope != _patch_scope(hunk.move_path, root):
            scope = None
    else:
        kind = "file_write"
        # Add File, like write_text_file, can also overwrite an existing file.
        if hunk.kind == "update":
            fields["operation"] = "edit"
    if scope is not None:
        fields["scope"] = scope
    return kind, fields


def record_patch(hunks: list[Hunk], root: PurePath | None) -> None:
    """Use the engine's ordered hunks only after successful application and sync."""
    if not trace.enabled() or not hunks:
        return
    if len(hunks) == 1:
        kind, fields = _patch_action(hunks[0], root)
        trace.canonical(kind, **fields)
        return
    actions = []
    for hunk in hunks:
        kind, fields = _patch_action(hunk, root)
        actions.append({"type": kind, kind: fields})
    trace.canonical("multi", actions=actions)
