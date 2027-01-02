"""Import one observed v4–8 agent into an independent local journal.

The locks protect the read, not the original save: a killed v8 owner could have
published files from different checkpoints. No earlier roots or missing spend
can be inferred from a previous history, rolled-up statistics or sibling agents.
"""

from __future__ import annotations

import asyncio
import errno
import json
import os
import re
import stat
import sys
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from mcp_types import TextContent

from fast_agent.constants import FAST_AGENT_COMPACTION_CHANNEL
from fast_agent.history.atif_reconstruction import _count, _same_sequence
from fast_agent.history.turns import is_user_prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.session.atomic_io import atomic_write_bytes
from fast_agent.session.format import session_root
from fast_agent.session.locking import (
    SessionBusyError,
    SessionCheckpointBusyError,
    SessionLockStore,
)
from fast_agent.session.ptc_checkpoint import HelperScope

from . import _files, checkpoint, local, packing, retention, wire
from .copy import _prepare_observed, _scope
from .legacy import _MAX_HISTORY, Baseline, _checkpoint, _document, _history
from .records import AttemptObserved, Batch, Initialized, Profiled, Ref, Titled
from .runtime import fence, owned

if TYPE_CHECKING:
    from collections.abc import Generator

    from fast_agent.session.snapshot import SessionSnapshot

    from .legacy import _Checkpoint
    from .records import SnapshotBootstrap


def _probe(path: Path, session_id: str) -> None:
    """Check a legacy lock without creating, truncating or publishing owner files."""
    if os.name != "posix":
        raise NotImplementedError("POSIX lock probe only")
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
    if sys.platform == "win32":
        from . import _windows_legacy

        with _windows_legacy.guard(directory, preview=preview) as before:
            yield before
        return
    root = directory.parent
    if not stat.S_ISDIR(root.lstat().st_mode) or (root / ".locks").is_symlink():
        raise ValueError("unsafe legacy sessions directory")
    before = directory.lstat()
    if not stat.S_ISDIR(before.st_mode):
        raise ValueError("expected a legacy session directory, not a link")

    if preview and not (root / ".locks").exists():
        yield before
        return

    locks = SessionLockStore(root, create=not preview)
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
    """Could not durably record a detached migration before publication."""


class MigrationSkipped(ValueError):
    """A safe, user-facing reason to leave a legacy session alone."""


class MigrationCompleted(MigrationSkipped):
    """The receipt is complete and its v9 copy has been deleted."""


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


def matches_workspace(saved: str | None, workspace: Path) -> bool:
    """Never resolve a path supplied by an old checkpoint (it could be a share)."""
    if not saved or saved == str(workspace):
        return True
    if sys.platform == "win32" and len(workspace.drive) == 2:
        # Earlier shells could record a lowercase drive letter. Match only
        # that alias, not differently cased names on case-sensitive volumes.
        return saved[:2].upper() == workspace.drive.upper() and saved[2:] == str(workspace)[2:]
    return False


def _eligible(directory: Path, saved: SessionSnapshot, workspace: Path) -> None:
    if saved.execution.child_link or _present(directory / "children"):
        raise MigrationSkipped("child session or parent with children")
    if not saved.execution.resumable:
        raise MigrationSkipped("non-resumable session")
    if len(saved.continuation.agents) > 1:
        raise MigrationSkipped("multi-agent checkpoint; use session journal import --name")
    if not saved.history_files:
        raise MigrationSkipped("empty or missing agent history")
    if not matches_workspace(saved.continuation.cwd, workspace):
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
_INTENT = "intent"
_SEPARATE_COPY = "; use session journal import for a separate copy"


def _check_destination(destination: Path) -> Path | None:
    base = destination.parent
    receipts_path = base / _RECEIPTS
    receipt_path = receipts_path / destination.name
    if not _present(base):
        return None
    with local.directory(base) as parent:
        if _present(destination):
            raise MigrationSkipped("v9 ID already exists")
        if _present(receipts_path):
            with local.directory(_RECEIPTS, parent=parent) as receipts:
                if _present(receipt_path):
                    with local.directory(destination.name, parent=receipts):
                        pending = receipt_path / destination.name
                        if _present(pending):
                            return pending
                    raise MigrationCompleted(
                        "previously migrated; not restoring deleted v9 session"
                    )
    return None


def _source_digest(observed: dict[str, str]) -> bytes:
    return sha256(json.dumps(observed, sort_keys=True).encode()).digest()


def _receipt(
    destination: Path, staged: Path, manifest: wire.Manifest, source_digest: bytes
) -> Path:
    """Durably install a receipt *containing* the committed journal."""
    base = destination.parent
    receipts_path = base / _RECEIPTS
    receipt_path = receipts_path / destination.name
    intent = sha256(manifest.encoded()).digest() + source_digest
    with local.directory(base) as parent:
        try:
            _files.mkdir(_RECEIPTS, dir_fd=parent)
        except FileExistsError:
            pass
        _files.sync(parent)
        with local.directory(_RECEIPTS, parent=parent) as receipts:
            slot = "." + uuid4().hex
            _files.mkdir(slot, dir_fd=receipts)
            temporary = receipts_path / slot
            with (
                local.directory(slot, parent=receipts) as folder,
                local.directory(staged.parent) as staging,
            ):
                staged.rename(temporary / destination.name)
                atomic_write_bytes(temporary / _INTENT, intent)
                _files.sync(folder)
                _files.sync(staging)
            if _present(receipt_path):
                raise FileExistsError(receipt_path)
            temporary.rename(receipt_path)
            _files.sync(receipts)
    return receipt_path / destination.name


def _read_intent(
    destination: Path, pending: Path, *, workspace: str | None
) -> tuple[wire.Manifest, Batch, bytes]:
    with (
        local.directory(destination.parent) as store,
        local.directory(_RECEIPTS, parent=store) as receipts,
        local.directory(destination.name, parent=receipts) as receipt,
        local.directory(destination.name, parent=receipt) as folder,
    ):
        intent = local.read_file(receipt, _INTENT, 64)
        manifest = local.read_manifest(folder, destination.name)
        if len(intent) != 64 or sha256(manifest.encoded()).digest() != intent[:32]:
            raise ValueError("pending journal does not match the receipt")
        if manifest.workspace != workspace:
            raise MigrationSkipped("pending migration belongs to a different workspace")
        if (
            manifest.tip is None
            or manifest.tip.sequence != 1
            or manifest.baseline is not None
            or manifest.profile is None
            or manifest.profile_dirty
        ):
            raise ValueError("expected a complete initial migration commit")
        if set(_files.listdir(folder)) - {"session.json", "objects", "journal", checkpoint.ACTIVE}:
            raise ValueError("unexpected files in pending migration")
        local.recover(pending, use_checkpoint=False)
        with local.directory("journal", parent=folder) as segments:
            raw = packing.Reader(segments, manifest).segment(manifest.tip)
        _, batch, _ = wire.decode(manifest, manifest.tip, raw)
        return manifest, batch, intent[32:]


def _matches_pending(expected: Batch, actual: Batch) -> bool:
    # Compare every record and reachable object hash, ignoring only freshly
    # allocated operation / attempt / action IDs. A forged receipt does not
    # authorize any content not independently rebuilt from the locked source.
    if expected.instance != actual.instance or len(expected.events) != len(actual.events):
        return False
    seen: set[str] = set()
    action = None
    for fresh, saved in zip(expected.events, actual.events, strict=True):
        if isinstance(fresh, AttemptObserved) and isinstance(saved, AttemptObserved):
            if saved.attempt in seen or (action is not None and saved.origin.action != action):
                return False
            seen.add(saved.attempt)
            action = saved.origin.action
            fresh = fresh.model_copy(
                update={
                    "attempt": saved.attempt,
                    "origin": fresh.origin.model_copy(update={"action": action}),
                }
            )
        if fresh != saved:
            return False
    return True


@contextmanager
def _destination_lease(destination: Path) -> Generator[SessionLockStore]:
    base = destination.parent
    with local.directory(base) as parent:
        try:
            _files.mkdir(".locks", dir_fd=parent)
        except FileExistsError:
            pass
        with local.directory(".locks", parent=parent):
            locks = SessionLockStore(base)
            lease = locks.acquire_owner(
                destination,
                started_at=datetime.now(UTC).isoformat(),
                surface="journal-migration",
                token=uuid4().hex,
                timeout=0,
            )
            try:
                yield locks
            finally:
                lease.release()


def _publish_ready(
    destination: Path, pending: Path, locks: SessionLockStore, manifest: wire.Manifest
) -> None:
    # The directory move consumes the pending journal and leaves a tombstone
    # in a single step. A process death cannot turn a deletion into a retry.
    with (
        locks.checkpoint(destination, timeout=0),
        local.directory(destination.parent) as store,
        local.directory(_RECEIPTS, parent=store) as receipts,
        local.directory(destination.name, parent=receipts) as receipt,
    ):
        with local.directory(destination.name, parent=receipt) as folder:
            if local.read_manifest(folder, destination.name) != manifest:
                raise ValueError("pending journal changed before publication")
        if _present(destination):
            raise MigrationSkipped("v9 ID already exists")
        # Even a previous attempt whose receipt rename succeeded but sync failed
        # must make the receipt durable before publishing.
        _files.sync(receipts)
        retention.prepare_publication(destination)
        pending.rename(destination)
        _files.sync(receipt)
        _files.sync(store)


async def _apply_migration(
    home: Path,
    target: wire.Manifest,
    request: tuple[Batch, tuple[bytes, ...]],
    observed: dict[str, str],
    pending: Path | None,
    pending_manifest: wire.Manifest | None,
) -> wire.Manifest:
    destination = await asyncio.to_thread(local.location, home, target.session_id, create=True)
    # The lease protects conflict detection, receipt installation and publication
    # from ordinary v9 create/delete, even for callers not using bulk._scan.
    with _destination_lease(destination) as locks:
        if _check_destination(destination) != pending:
            raise MigrationSkipped("pending migration changed; retry")
        if pending is None:
            # Windows requires the staged Journal's sessions-v9 to be its
            # outermost store, not nested inside the public v9 store. Both
            # locations are on the same volume as the destination.
            scratch = home if sys.platform == "win32" else destination.parent
            with TemporaryDirectory(
                dir=scratch, prefix=".migration-v8-", ignore_cleanup_errors=True
            ) as slot:
                stage_home = Path(slot)
                async with owned(stage_home, target) as journal:
                    await journal.commit(*request)
                    manifest = journal.snapshot.manifest
                    staged = journal.snapshot.path
                try:
                    pending = await asyncio.to_thread(
                        _receipt, destination, staged, manifest, _source_digest(observed)
                    )
                except (OSError, ValueError, RuntimeError) as exc:
                    raise ReceiptError(
                        "could not save the migration receipt; no v9 copy published"
                    ) from exc
        else:
            assert pending_manifest is not None
            manifest = pending_manifest
        await asyncio.to_thread(_publish_ready, destination, pending, locks, manifest)
        return manifest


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
    require_recorded_workspace: bool = False,
) -> wire.Manifest:
    """Copy a verified checkpoint. Preview only returns the proposed identity.

    A one-off migration keeps the public ID, profile and a durable receipt.
    A detached journal is never resume-visible before its receipt exists.
    Explicit imports always make independent copies under fresh IDs.
    """
    if sys.platform == "win32":
        from . import _windows

        _windows.validate_id(session_id)
    elif os.name != "posix":
        raise NotImplementedError("legacy import requires local journal storage")
    if migration not in (None, "preview", "apply"):
        raise ValueError("expected preview or apply")
    if migration is not None and session_id.casefold() == "sessions-v9":
        raise MigrationSkipped("unsafe or unsupported ID")
    if not re.fullmatch(r"[\w-][\w.-]{0,254}", session_id) or session_id.casefold() == "latest":
        raise ValueError("expected an exact legacy session ID")
    workspace = workspace.resolve(strict=True)
    root = (source_home or home).resolve(strict=True) / "sessions"
    home = home.resolve()
    if sys.platform == "win32":
        _windows.prepare(root.parent, create=False)
        if source_home is not None:
            _windows.prepare(home, create=False)
    if home.is_relative_to(root):
        raise ValueError("journal destination must be outside the legacy sessions directory")
    target = wire.Manifest.empty(
        session_id if migration else uuid4().hex, workspace=workspace, packed=packed
    )
    directory = root / session_id

    pending = None
    pending_manifest = None
    pending_batch = None
    pending_source = None
    revision = None
    destination = session_root(home) / session_id
    observed: dict[str, str] = {}
    if migration is not None:
        if name is not None or source_home is not None or visible_only or data_only:
            raise ValueError("migration requires a full local checkpoint")
        pending = _check_destination(destination)
        if pending is not None:
            pending_manifest, pending_batch, pending_source = await asyncio.to_thread(
                _read_intent, destination, pending, workspace=target.workspace
            )
            first = pending_batch.events[0]
            if not isinstance(first, Initialized):
                raise ValueError("expected initialized pending migration")
            revision = first.revision
            target = pending_manifest.model_copy(
                update={"tip": None, "profile": None, "updated": pending_manifest.created}
            )

    def prepare() -> tuple[Batch, tuple[bytes, ...]]:
        from .application import import_bootstrap

        with (
            _guard(directory, preview=migration == "preview") as before,
            _checkpoint(
                directory, expected=before, observed=observed if migration else None
            ) as source,
        ):
            if source.snapshot.session_id != directory.name:
                raise ValueError("legacy session ID does not match its directory")
            if migration:
                _eligible(directory, source.snapshot, workspace)
                if require_recorded_workspace and not source.snapshot.continuation.cwd:
                    raise MigrationSkipped(
                        "latest legacy session has no recorded workspace; "
                        "run --resume with its full ID in the intended workspace"
                    )
            agents = source.snapshot.continuation.agents
            if name is None and len(agents) != 1:
                raise ValueError("select a single legacy agent by name")
            agent = name if name is not None else next(iter(agents))
            # No helper authorization on Windows. Refuse the registry before
            # parsing unless explicitly stripping it in an independent import.
            original = HelperScope(workspace, directory, agent) if os.name == "posix" else None
            baseline = source.select(agent, data_only=data_only, original=original)
            baseline, usage = _archives(source, baseline, visible_only=visible_only)
            bootstrap = import_bootstrap(agents[agent]) if source_home is None else None

        if pending_source is not None and pending_source != _source_digest(observed):
            raise MigrationSkipped(
                "legacy checkpoint changed since migration began" + _SEPARATE_COPY
            )

        # Everything is now detached. Re-seal under a fresh destination scope
        # and preflight the complete batch before allocating a directory.
        scope = _scope(home, target, workspace, agent)
        if migration == "preview":
            scope = replace(scope, create_key=False)
        if revision is not None:
            scope = replace(scope, revision=revision)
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
    if pending_batch is not None and not _matches_pending(request[0], pending_batch):
        raise MigrationSkipped(
            "pending journal does not match the verified legacy checkpoint" + _SEPARATE_COPY
        )
    if migration == "preview":
        return pending_manifest or target
    if migration == "apply":
        return await fence(
            _apply_migration(home, target, request, observed, pending, pending_manifest)
        )
    async with owned(home, target) as journal:
        await fence(journal.commit(*request))
        return journal.snapshot.manifest
