"""Import one observed v4–8 agent into an independent local journal.

The locks protect the read, not the original save: a killed v8 owner could have
published files from different checkpoints. No earlier roots or missing spend
can be inferred from a previous history, rolled-up statistics or sibling agents.
"""

from __future__ import annotations

import asyncio
import errno
import os
import re
import stat
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from mcp_types import TextContent

from fast_agent.constants import FAST_AGENT_COMPACTION_CHANNEL
from fast_agent.history.atif_reconstruction import _count, _same_sequence
from fast_agent.history.turns import is_user_prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.session.locking import (
    SessionBusyError,
    SessionCheckpointBusyError,
    SessionLockStore,
)
from fast_agent.session.ptc_checkpoint import HelperScope

from . import local, wire
from .copy import _prepare_observed, _scope
from .legacy import _MAX_HISTORY, Baseline, _checkpoint, _document, _history
from .records import Batch, Profiled, Ref, Titled
from .runtime import fence, owned

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from fast_agent.session.snapshot import SessionSnapshot

    from .legacy import _Checkpoint
    from .records import SnapshotBootstrap


def _probe(path: Path, session_id: str) -> None:
    """Check a legacy lock without creating, truncating or publishing owner files."""
    import fcntl

    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SessionBusyError(session_id, None) from exc
    finally:
        os.close(fd)


@contextmanager
def _guard(directory: Path, *, preview: bool) -> Generator[os.stat_result]:
    """Use the manager's directory key, without invoking any v8 load or save."""
    root = directory.parent
    if not stat.S_ISDIR(root.lstat().st_mode) or (root / ".locks").is_symlink():
        raise ValueError("unsafe legacy sessions directory")
    before = directory.lstat()
    if not stat.S_ISDIR(before.st_mode):
        raise ValueError("expected a legacy session directory, not a link")

    if preview and not (root / ".locks").exists():
        yield before
        return

    locks = SessionLockStore(root)
    key = locks.lock_key_for(directory)
    # The lock protocol is the only writer here. Don't let a supplied store
    # redirect even a lock write (or a busy-owner metadata read) elsewhere.
    for name in (
        "_namespace.lock",
        f"{key}.owner.lock",
        f"{key}.owner.json",
        f"{key}.checkpoint.lock",
    ):
        try:
            info = (locks.directory / name).lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("unsafe legacy lock file")

    if preview:
        # Advisory only. Apply re-reads the entire checkpoint under both leases.
        for kind in ("owner", "checkpoint"):
            _probe(locks.directory / f"{key}.{kind}.lock", directory.name)
        yield before
        return

    lease = locks.acquire_owner(
        directory,
        started_at=datetime.now(UTC).isoformat(),
        surface="journal-import",
        token=uuid4().hex,
        timeout=0,
    )
    try:
        with locks.checkpoint(directory, timeout=0):
            if directory.resolve(strict=True) != directory:
                raise ValueError("legacy session directory changed during lock acquisition")
            yield before
    finally:
        lease.release()


def _boundary(
    current: list[PromptMessageExtended],
    archived: list[PromptMessageExtended],
    index: int,
    metadata: dict[str, object],
) -> int:
    """Return the first new message, excluding copied templates and retained context."""
    compacted = _count(metadata, "messages_compacted")
    tail = index + compacted
    count = (
        _count(metadata, "retained_prompt_messages")
        if "retained_prompt_messages" in metadata
        else 0
    )
    start = _count(metadata, "retained_prompt_index") if count else index
    prompts = archived[start : start + count]
    retained = prompts + archived[tail:]
    if (
        not compacted
        or tail > len(archived)
        or _count(metadata, "template_messages") != index
        or not all(m.is_template for m in current[:index])
        or not _same_sequence(archived[:index], current[:index])
        or start < index
        or start + count > tail
        or not all(is_user_prompt(m) for m in prompts)
        or _count(metadata, "retained_messages") != len(retained)
        or not _same_sequence(retained, current[index + 1 : index + 1 + len(retained)])
    ):
        raise ValueError("compaction archive does not match the checkpoint")
    return index + 1 + len(retained)


def _archives(
    source: _Checkpoint, baseline: Baseline, *, visible_only: bool
) -> tuple[Baseline, list[PromptMessageExtended]]:
    """Preserve verified snapshots, counting provider attempts only once across overlap."""
    current = baseline.messages
    archives = []
    suffixes = []
    remaining = _MAX_HISTORY
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in baseline.agent)
    # Neither glob unlinked legacy files nor follow metadata to arbitrary names.
    suffix = f"_{safe}.json"
    while True:
        markers = [
            i for i, m in enumerate(current) if FAST_AGENT_COMPACTION_CHANNEL in (m.channels or {})
        ]
        if not markers:
            break
        if len(markers) != 1:
            raise ValueError("ambiguous compaction checkpoints")
        index = markers[0]
        marker = current[index]
        blocks = (marker.channels or {})[FAST_AGENT_COMPACTION_CHANNEL]
        if marker.role != "user" or len(blocks) != 1 or not isinstance(blocks[0], TextContent):
            raise ValueError("invalid compaction checkpoint")
        metadata = _document(blocks[0].text.encode())
        if visible_only:
            # Count only what the current checkpoint actually records. A
            # visible summary can carry the original response's usage, but
            # never follow its path or combine it with unlinked transcripts.
            usage = list(current)
            if (response := metadata.get("summary_response")) is not None:
                usage[index] = PromptMessageExtended.model_validate(response)
            return replace(baseline, visible_only=True), usage
        name = metadata.get("archive_file")
        digest = metadata.get("archive_sha256")
        if (
            not isinstance(name, str)
            or not name.endswith(suffix)
            or not re.fullmatch(
                r"compacted_[0-9]{8}-[0-9]{6}(?:_[0-9a-f]{32})?", name.removesuffix(suffix)
            )
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError("missing or unsafe linked compaction archive; consider --visible-only")
        try:
            data = source.read(name, remaining)
        except FileNotFoundError as exc:
            raise ValueError("missing linked compaction archive; consider --visible-only") from exc
        remaining -= len(data)
        if sha256(data).hexdigest() != digest:
            raise ValueError("compaction archive digest mismatch")
        archived = _history(data)
        first_new = _boundary(current, archived, index, metadata)
        # A summary is itself an inference. v8 kept its response inside
        # the checkpoint, not as an assistant in the visible history.
        response = metadata.get("summary_response")
        summary = PromptMessageExtended.model_validate(response) if response is not None else marker
        # A mid-turn summary can land between a pending poll and its folded
        # result. Keep that pair together for audit verification; the summary
        # still follows the pending inference and precedes the next one.
        additions = current[first_new:]
        additions.insert(1 if additions and additions[0].tool_results else 0, summary)
        suffixes.append(additions)
        archives.append(archived)
        current = archived

    usage = current + [m for suffix in reversed(suffixes) for m in suffix]
    return replace(baseline, archives=tuple(reversed(archives))), usage


async def import_session(
    home: Path,
    session_id: str,
    *,
    workspace: Path,
    name: str | None = None,
    data_only: bool = False,
    source_home: Path | None = None,
    packed: bool = False,
    visible_only: bool = False,
) -> str:
    """Import an exact v8-store ID, never a path or alias. No agent is installed.

    Select the sole agent or require its exact name. Only recorded attempts are
    known; an observed baseline is a restore floor, not a complete spend ledger.
    Compacted histories require the complete, explicitly linked archive chain
    unless explicitly importing only the visible context (coverage is marked).
    Explicit data-only mode omits callable definitions, not ordinary stored data.
    """
    manifest = await import_checkpoint(
        home,
        session_id,
        workspace=workspace,
        name=name,
        data_only=data_only,
        source_home=source_home,
        packed=packed,
        visible_only=visible_only,
    )
    return manifest.session_id


class ReceiptError(RuntimeError):
    """Publication succeeded but a subsequent deletion might allow re-import."""


class MigrationSkipped(ValueError):
    """A safe, user-facing reason to leave a legacy session alone."""


# Source path problems are per-session skips. Do not hide storage failures
# (e.g. disk full while acquiring the legacy owner lease).
_SOURCE_ERRORS = {
    errno.ENOENT,
    errno.ENOTDIR,
    errno.EISDIR,
    errno.EACCES,
    errno.ELOOP,
    errno.ENAMETOOLONG,
}


def _reason(exc: Exception) -> str:
    # Do not render arbitrary validation errors, filenames from metadata or
    # provider payloads. A lossy override is never a fallback for migration.
    if isinstance(exc, (SessionBusyError, SessionCheckpointBusyError, TimeoutError)):
        return "busy; close the session and retry"
    if type(exc) is ValueError:
        message = str(exc)
        if message == "unsupported legacy snapshot version":
            return "unsupported snapshot version"
        if "data_only=True" in message:
            return "cannot verify saved helpers"
        if "compaction" in message:
            return "cannot verify compaction archives"
        if "child spend" in message:
            return "child usage needs a child ledger"
    return "unsafe, unreadable or invalid checkpoint"


def _present(path: Path) -> bool:
    # Path.exists() also suppresses I/O errors. Never treat an unreadable
    # migration receipt or destination as a free ID.
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _eligible(directory: Path, saved: SessionSnapshot, workspace: Path) -> None:
    if saved.execution.child_link or _present(directory / "children"):
        raise MigrationSkipped("child session or parent with children")
    if not saved.execution.resumable:
        raise MigrationSkipped("non-resumable session")
    if len(saved.continuation.agents) > 1:
        raise MigrationSkipped("multi-agent checkpoint; use session journal import --name")
    if not saved.history_files:
        raise MigrationSkipped("empty or missing agent history")
    if saved.continuation.cwd and saved.continuation.cwd != str(workspace):
        raise MigrationSkipped("different workspace")


def _with_profile(
    target: wire.Manifest,
    request: tuple[Batch, tuple[bytes, ...]],
    saved: SessionSnapshot,
    agent: str,
    bootstrap: SnapshotBootstrap | None,
) -> tuple[Batch, tuple[bytes, ...]]:
    """Publish a minimal application profile in the same commit as its history."""
    from fast_agent.session.snapshot import SessionAgentSnapshot, SessionSnapshot

    value = SessionSnapshot(
        schema_version=9,
        session_id=target.session_id,
        created_at=saved.created_at,
        last_activity=saved.last_activity,
    )
    value.continuation.active_agent = agent
    value.continuation.agents[agent] = SessionAgentSnapshot(
        journal=True, **(bootstrap.model_dump() if bootstrap else {})
    )
    value.metadata.pinned = saved.metadata.pinned
    for field in ("title", "label", "first_user_preview"):
        text = getattr(saved.metadata, field)
        if text and len(text) <= 4096 and text.isprintable():
            setattr(value.metadata, field, text)
    data = value.model_dump_json(exclude_computed_fields=True).encode()
    batch, objects = request
    events = (*batch.events, Titled(title=value.metadata.title), Profiled(profile=Ref.of(data)))
    batch = Batch(instance=target.instance, events=events)
    wire.encode(target, uuid4().hex, batch)
    return batch, (*objects, data)


_RECEIPTS = ".migrated-v8"


def _check_destination(home: Path, session_id: str) -> None:
    base = home / "sessions-v9"
    if not _present(base):
        return
    with local.directory(base) as parent:
        if _present(base / session_id):
            raise MigrationSkipped("v9 ID already exists")
        if _present(base / _RECEIPTS):
            with local.directory(_RECEIPTS, parent=parent):
                if _present(base / _RECEIPTS / session_id):
                    raise MigrationSkipped("previously migrated; not restoring deleted v9 session")


def _receipt(home: Path, session_id: str) -> None:
    # Finalize while still holding the destination lease, before another
    # manager can delete this journal. The receipt outlives the journal.
    with local.directory(home / "sessions-v9") as parent:
        try:
            os.mkdir(_RECEIPTS, mode=0o700, dir_fd=parent)
        except FileExistsError:
            pass
        os.fsync(parent)
        with local.directory(_RECEIPTS, parent=parent) as receipts:
            os.mkdir(session_id, mode=0o700, dir_fd=receipts)
            os.fsync(receipts)


async def import_checkpoint(
    home: Path,
    session_id: str,
    *,
    workspace: Path,
    name: str | None = None,
    data_only: bool = False,
    source_home: Path | None = None,
    packed: bool = False,
    visible_only: bool = False,
    migration: Literal["preview", "apply"] | None = None,
) -> wire.Manifest:
    """Copy a verified checkpoint. Preview only returns the proposed identity.

    The one-off migration keeps the public ID, profile and a durable receipt.
    Explicit imports always make independent copies under fresh IDs.
    """
    if os.name != "posix":
        raise NotImplementedError("legacy import requires local POSIX storage")
    if migration not in (None, "preview", "apply"):
        raise ValueError("expected preview or apply")
    if not re.fullmatch(r"[\w-][\w.-]{0,254}", session_id) or session_id.casefold() == "latest":
        raise ValueError("expected an exact legacy session ID")
    workspace = workspace.resolve(strict=True)
    root = (source_home or home).resolve(strict=True) / "sessions"
    home = home.resolve()
    if home.is_relative_to(root):
        raise ValueError("journal destination must be outside the legacy sessions directory")
    target = wire.Manifest.empty(
        session_id if migration else uuid4().hex, workspace=workspace, packed=packed
    )
    directory = root / session_id

    if migration is not None:
        if name is not None or source_home is not None or visible_only or data_only:
            raise ValueError("migration requires a full local checkpoint")
        _check_destination(home, session_id)

    def prepare():
        from .application import import_bootstrap

        with (
            _guard(directory, preview=migration == "preview") as before,
            _checkpoint(directory, expected=before) as source,
        ):
            if source.snapshot.session_id != directory.name:
                raise ValueError("legacy session ID does not match its directory")
            if migration:
                _eligible(directory, source.snapshot, workspace)
            agents = source.snapshot.continuation.agents
            if name is None and len(agents) != 1:
                raise ValueError("select a single legacy agent by name")
            agent = name if name is not None else next(iter(agents))
            original = HelperScope(workspace, directory, agent)
            baseline = source.select(agent, data_only=data_only, original=original)
            baseline, usage = _archives(source, baseline, visible_only=visible_only)
            bootstrap = import_bootstrap(agents[agent]) if source_home is None else None

        # Everything is now detached. Re-seal under a fresh destination scope
        # and preflight the complete batch before allocating a directory.
        scope = _scope(home, target, workspace, agent)
        _, request = _prepare_observed(
            target, scope, baseline, usage, source_id=session_id, bootstrap=bootstrap
        )
        if migration:
            return _with_profile(target, request, source.snapshot, agent, bootstrap)
        return request

    try:
        request = await fence(asyncio.to_thread(prepare))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError) as exc:
        if not migration or isinstance(exc, MigrationSkipped):
            raise
        if (
            isinstance(exc, OSError)
            and not isinstance(exc, TimeoutError)
            and exc.errno not in _SOURCE_ERRORS
        ):
            raise
        raise MigrationSkipped(_reason(exc)) from exc
    if migration == "preview":
        return target
    async with owned(home, target) as journal:

        async def publish() -> None:
            await journal.commit(*request)
            if migration:
                try:
                    await asyncio.to_thread(_receipt, home, session_id)
                except (OSError, ValueError) as exc:
                    raise ReceiptError("v9 copy committed but could not save receipt") from exc

        await fence(publish())
        return journal.snapshot.manifest
