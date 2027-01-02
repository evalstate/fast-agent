"""Offline v9 maintenance. The caller confirms an exact manifest, never a moving selector."""

from __future__ import annotations

import os
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from types import MappingProxyType
from typing import TYPE_CHECKING
from uuid import uuid4

from fast_agent.session.locking import SessionCheckpointBusyError, SessionLockStore

from . import baseline, local, retention, storage, wire
from .projection import Conflict

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from .projection import Agent, Projection


@dataclass(frozen=True, slots=True)
class Branch:
    agent: str
    branch: str
    selected: bool
    turns: int
    oldest: str | None


@dataclass(frozen=True, slots=True)
class Summary:
    sequence: int
    retained: int  # logical bytes, deduplicated across branches
    branches: tuple[Branch, ...]


@dataclass(frozen=True, slots=True)
class Report:
    before: Summary
    after: Summary
    reclaimed: retention.Sweep
    dry_run: bool


def _summary(view: Projection, retained: int) -> Summary:
    branches = []
    for name, history in view.agents.items():
        for branch in history.tips:
            turns = history.turns(branch)
            branches.append(
                Branch(
                    name,
                    branch,
                    branch == history.selected,
                    len(turns),
                    turns[0] if turns else None,
                )
            )
    return Summary(view.sequence, retained, tuple(branches))


def summarize(snapshot: local.Snapshot) -> Summary:
    """Report one pinned prefix, including during ordinary publication."""
    return _summary(snapshot.view, snapshot.retained)


@contextmanager
def _maintenance(home: Path, session_id: str) -> Generator[Path]:
    """Same writer lease, but never republish an unconfirmed manifest on entry."""
    if os.name != "posix":
        raise NotImplementedError("session journal requires local POSIX storage")
    sid = retention._SESSION_ID.validate_python(session_id, strict=True)
    path = home.resolve(strict=True) / "sessions-v9" / sid
    with retention._tree(path) as (top, store, _):
        if top != path:
            raise Conflict("maintenance requires a top-level session")
        with suppress(FileExistsError):
            os.mkdir(".locks", mode=0o700, dir_fd=store)
        with local.directory(".locks", parent=store):
            locks = SessionLockStore(path.parent)

    lease = locks.acquire_owner(
        path,
        started_at=datetime.now(UTC).isoformat(),
        surface="journal-maintenance",
        token=uuid4().hex,
        timeout=0,
    )
    try:
        with retention.exclusive(path), locks.checkpoint(path, timeout=0):
            yield path
    except SessionCheckpointBusyError as exc:
        raise retention.Busy(str(exc)) from exc
    finally:
        lease.release()


def _retain(history: Agent, drop: str | None, keep: int | None) -> Agent:
    """Union the paths needed by surviving tips, preserving original revision order.

    A shared path can keep more than N turns on another branch. A floor retains
    its typed-turn ID for wakes but has no edge back into discarded history.
    """
    tips = {branch: tip for branch, tip in history.tips.items() if branch != drop}
    retained: set[str] = set()
    edges: set[str] = set()
    for branch, tip in tips.items():
        floor = None
        if keep == 0:
            floor = tip
        elif keep is not None:
            turns = history.turns(branch)
            if len(turns) >= keep:
                floor = history.bases[turns[-keep]]
        while True:
            retained.add(tip)
            parent = history.revisions[tip].parent
            if tip == floor or parent is None:
                break
            edges.add(tip)
            tip = parent

    revisions = {
        key: rev if key in edges else replace(rev, parent=None)
        for key, rev in history.revisions.items()
        if key in retained
    }
    bases = {
        rev.turn: rev.parent
        for rev in revisions.values()
        if rev.cause == "prompt" and rev.turn is not None and rev.parent is not None
    }
    forks = {branch: fork for branch, fork in history.forks.items() if branch in tips}
    return replace(
        history,
        generation=history.generation + 1,
        tips=MappingProxyType(tips),
        revisions=MappingProxyType(revisions),
        bases=MappingProxyType(bases),
        forks=MappingProxyType(forks),
    )


def _plan(
    view: Projection, agent: str | None, drop_branch: str | None, keep_turns: int | None
) -> Projection:
    if agent is not None and agent not in view.agents:
        raise Conflict("unknown agent")
    if any(h.head(b).in_progress for h in view.agents.values() for b in h.tips):
        raise Conflict("finish or repair interrupted turns before maintenance")

    # Keep consumed IDs as tombstones, not their message bodies. Incurred
    # attempts and corrections, including origins on retired branches, survive.
    pending = {key: item for key, item in view.inbox.items() if key not in view.consumed}
    if drop_branch is not None:
        if agent is None:
            if len(view.agents) != 1:
                raise Conflict("specify an agent to remove a branch")
            agent = next(iter(view.agents))
        history = view.agents[agent]
        if drop_branch not in history.tips:
            raise Conflict("unknown branch")
        if history.selected == drop_branch:
            raise Conflict("cannot remove the selected branch")
        for item in (*pending.values(), *view.children.values()):
            if item.origin.agent == agent and item.origin.branch == drop_branch:
                raise Conflict("cannot remove a branch with pending input or linked children")

    histories = {
        name: _retain(history, drop_branch, keep_turns)
        if agent is None or name == agent
        else replace(history, generation=history.generation + 1)
        for name, history in view.agents.items()
    }
    return replace(view, agents=MappingProxyType(histories), inbox=MappingProxyType(pending))


def _verify_helpers(path: Path, workspace: Path, view: Projection) -> None:
    """Verify each retained binding in place. Do not load or reseal definitions."""
    from . import sandbox

    with local.directory(path) as folder, local.directory("objects", parent=folder) as objects:
        for name, history in view.agents.items():
            # A failed seal has no registry to verify. Its exact replacement is
            # checked below, and the projection permits no other reseal edits.
            resealed = {rev.parent for rev in history.revisions.values() if rev.cause == "reseal"}
            for key, revision in history.revisions.items():
                ref = revision.root.registry
                if ref is None:
                    continue
                if ref == "unavailable":
                    if key in resealed and key not in history.tips.values():
                        continue
                    raise ValueError("retained session helpers unavailable")
                scope = sandbox.SandboxScope(workspace, path, name, view.instance, key)
                sandbox._verify(scope, local.read_object(objects, ref))


def _estimate(snapshot: local.Snapshot, view: Projection) -> retention.Sweep:
    """Current orphans plus entries that would lose their last reference."""
    orphans = retention.sweep(snapshot, dry_run=True)
    sizes = [ref.size for ref in snapshot.reachable.difference(view.live_references())]
    if cut := snapshot.manifest.baseline:
        sizes.append(cut.ref.size)
    # Count physical packs once; obsolete optional index pages are also swept.
    with local.directory(snapshot.path) as root, local.directory("journal", parent=root) as journal:
        for name in retention._segments(snapshot):
            sizes.append(os.stat(name, dir_fd=journal, follow_symlinks=False).st_size)
        for name in retention._indexes(snapshot):
            with suppress(FileNotFoundError):
                info = os.stat(name, dir_fd=journal, follow_symlinks=False)
                if retention._sweepable(info):
                    sizes.append(info.st_size)
    return retention.Sweep(orphans.files + len(sizes), orphans.bytes + sum(sizes))


def maintain(
    home: Path,
    session_id: str,
    *,
    workspace: Path,
    expected: wire.Manifest,
    drop_branch: str | None = None,
    keep_turns: int | None = None,
    agent: str | None = None,
    dry_run: bool = False,
    gc_only: bool = False,
) -> Report:
    """Rebase all history by default. GC alone never changes the visible generation."""
    if keep_turns is not None and (type(keep_turns) is not int or keep_turns < 0):
        raise ValueError("keep_turns must be a non-negative integer")
    if gc_only and (drop_branch is not None or keep_turns is not None or agent is not None):
        raise ValueError("gc_only cannot change retention policy")

    workspace = workspace.resolve(strict=True)
    with _maintenance(home, session_id) as path:
        snapshot = local.recover(path, use_checkpoint=False)
        if snapshot.manifest != expected:
            raise Conflict("stale manifest; review the latest session before maintenance")
        if snapshot.manifest.workspace != wire.workspace_id(workspace):
            raise Conflict("session not registered for this workspace")
        before = summarize(snapshot)
        if gc_only:
            if not dry_run:
                # Settle a possible earlier kill between replace and directory sync
                # before deleting anything the previous generation could require.
                storage._republish(snapshot)
            return Report(before, before, retention.sweep(snapshot, dry_run=dry_run), dry_run)

        view = _plan(snapshot.view, agent, drop_branch, keep_turns)
        _verify_helpers(path, workspace, view)
        if dry_run:
            retained = baseline.estimate(snapshot, view)
            after = _summary(replace(view, sequence=view.sequence + 1), retained)
            return Report(before, after, _estimate(snapshot, view), True)

        # No cleanup if publication or its durability is uncertain.
        published = baseline.publish(snapshot, view)
        after = summarize(published)
        try:
            reclaimed = retention.sweep(published)
        except (OSError, ValueError) as exc:
            exc.add_note("History already published. Refresh the manifest and retry GC only.")
            raise
        return Report(before, after, reclaimed, False)
