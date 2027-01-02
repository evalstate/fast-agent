"""Build and verify a detached tree of application journals before migration."""

from __future__ import annotations

import asyncio
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from . import _files, checkpoint, local, packing, wire
from ._tree_source import TREE_MAX_DEPTH, TREE_MAX_NODES
from .runtime import owned

if TYPE_CHECKING:
    from .records import Batch

ROOT = Path()
type Request = tuple[Batch, tuple[bytes, ...]]
type Prepared = dict[Path, tuple[wire.Manifest, Request]]
type Committed = dict[Path, tuple[wire.Manifest, Batch]]


def manifest_digest(tree: Committed) -> bytes:
    if len(tree) == 1:
        # Preserve pending receipts written before tree migration.
        return sha256(tree[ROOT][0].encoded()).digest()
    rows = [
        (path.as_posix(), sha256(manifest.encoded()).hexdigest())
        for path, (manifest, _) in sorted(tree.items())
    ]
    return sha256(json.dumps(rows).encode()).digest()


def read_tree(path: Path, folder: local.Directory, *, workspace: str | None) -> Committed:
    """Check the full detached topology and every reachable object without caches."""
    tree: Committed = {}

    def visit(current: Path, handle: local.Directory, depth: int) -> None:
        if depth > TREE_MAX_DEPTH or len(tree) >= TREE_MAX_NODES:
            raise ValueError("pending journal tree exceeds migration limits")
        manifest = local.read_manifest(handle, current.name)
        if manifest.workspace != workspace:
            raise ValueError("pending migration belongs to a different workspace")
        if (
            manifest.tip is None
            or manifest.tip.sequence != 1
            or manifest.baseline is not None
            or manifest.profile is None
            or manifest.profile_dirty
        ):
            raise ValueError("expected a complete initial migration commit")
        names = set(_files.listdir(handle))
        if names - {"session.json", "objects", "journal", "children", checkpoint.ACTIVE}:
            raise ValueError("unexpected files in pending migration")
        local._load(current, handle, manifest, use_checkpoint=False)
        with local.directory("journal", parent=handle) as segments:
            raw = packing.Reader(segments, manifest).segment(manifest.tip)
        _, batch, _ = wire.decode(manifest, manifest.tip, raw)
        tree[current.relative_to(path)] = manifest, batch
        if "children" in names:
            with local.directory("children", parent=handle) as children:
                ids = sorted(_files.listdir(children))
                if not ids:
                    raise ValueError("unexpected empty children directory in pending migration")
                for child in ids:
                    wire.SESSION_ID.validate_python(child, strict=True)
                    with local.directory(child, parent=children) as child_handle:
                        visit(current / "children" / child, child_handle, depth + 1)

    with local._verify("cannot verify pending migration tree"):
        visit(path, folder, 0)
    return tree


def _install_child(staged: Path, parent: Path, child: str) -> None:
    with local.directory(parent) as folder:
        try:
            _files.mkdir("children", dir_fd=folder)
        except FileExistsError:
            pass
        _files.sync(folder)
        with (
            local.directory("children", parent=folder) as children,
            local.directory(staged.parent) as staging,
        ):
            staged.rename(parent / "children" / child)
            _files.sync(children)
            _files.sync(staging)


async def stage_tree(home: Path, tree: Prepared) -> Path:
    """Commit in ordinary stores, moving only completed nodes under the detached root."""
    target, request = tree[ROOT]
    async with owned(home, target) as journal:
        await journal.commit(*request)
        staged = journal.snapshot.path
    for relative, (target, request) in tree.items():
        if relative == ROOT:
            continue
        # Each scratch store is outside sessions-v9 (required by Windows) and
        # independent (legacy IDs can repeat under different parents).
        with TemporaryDirectory(dir=home, prefix=".child-", ignore_cleanup_errors=True) as slot:
            async with owned(Path(slot), target) as journal:
                await journal.commit(*request)
                path = journal.snapshot.path
            await asyncio.to_thread(
                _install_child, path, staged / relative.parent.parent, relative.name
            )
    return staged
