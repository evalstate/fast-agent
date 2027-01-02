"""Import a v4–8 checkpoint or migrate a closed tree of application sessions.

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
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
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

from . import _files, local, retention, wire
from ._migration_stage import ROOT, manifest_digest, read_tree, stage_tree
from ._tree_source import UnsafeLegacyTree, guarded_session, guarded_tree
from .copy import _prepare_observed, _scope
from .legacy import _MAX_HISTORY, Baseline, _checkpoint, _document, _history
from .records import AttemptObserved, Batch, Initialized, Profiled, Ref, Titled
from .runtime import fence, owned
from .sandbox import SandboxScope

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from fast_agent.session.snapshot import SessionSnapshot

    from ._migration_stage import Committed, Prepared, Request
    from .legacy import _Checkpoint
    from .records import SnapshotBootstrap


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


class ParentCheckpoint(MigrationSkipped):
    """A tree cannot be migrated, but the parent can be imported separately."""


@dataclass(slots=True)
class MigrationDetails:
    children: int = 0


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
    if isinstance(exc, TimeoutError):
        return "busy; close the session and retry"
    if type(exc) is ValueError:
        message = str(exc)
        if message == "unsupported legacy snapshot version":
            return "unsupported snapshot version"
        if "data_only=True" in message:
            return "cannot verify saved helpers"
        if "compaction" in message:
            return "cannot verify compaction archives"
        if "changed during import" in message:
            return "legacy checkpoint changed during migration; retry"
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


def _eligible(saved: SessionSnapshot, workspace: Path) -> None:
    if saved.execution.child_link:
        raise MigrationSkipped("child session")
    if not saved.execution.resumable:
        raise MigrationSkipped("non-resumable session")
    if len(saved.continuation.agents) > 1:
        raise MigrationSkipped("multi-agent checkpoint; use session journal import --name")
    if not matches_workspace(saved.continuation.cwd, workspace):
        raise MigrationSkipped("different workspace")
    if not saved.history_files:
        raise MigrationSkipped("empty or missing agent history")


def _workspace_scoped(saved: SessionSnapshot, directory: Path, workspace: Path) -> bool:
    """After _eligible, distinguish a local continuation from an unscoped copy."""
    if saved.continuation.cwd is not None:
        return bool(saved.continuation.cwd)
    # Older CLI harnesses omitted cwd. Prefer recorded Git provenance, otherwise
    # only accept the workspace's own harness store, never a shared home.
    if saved.metadata.extras.get("harness_session_id") != saved.session_id:
        return False
    git = saved.continuation.git
    if git and (state := git.current or git.started):
        return bool(state.cwd) and matches_workspace(state.cwd, workspace)
    return directory.parent.parent == workspace / ".fast-agent"


def _display_text(text: object) -> str | None:
    if isinstance(text, str) and text and len(text) <= 4096 and text.isprintable():
        return text
    return None


def _with_profile(
    target: wire.Manifest,
    request: Request,
    saved: SessionSnapshot,
    agent: str,
    bootstrap: SnapshotBootstrap | None,
    watermark: dict[str, int],
    *,
    local_root: bool,
) -> Request:
    """Publish a minimal application profile in the same commit as its history."""
    from fast_agent.session.snapshot import SessionAgentSnapshot, SessionSnapshot
    from fast_agent.session.subagent_runs import (
        SUBAGENT_ALIAS_KEY,
        SUBAGENT_LABEL_KEY,
        SUBAGENT_ORDINAL_KEY,
        SUBAGENT_TASK_PREVIEW_KEY,
    )

    value = SessionSnapshot(
        schema_version=9,
        session_id=target.session_id,
        created_at=saved.created_at,
        last_activity=saved.last_activity,
    )
    value.continuation.active_agent = agent
    # Never put shell access in bootstrap: it also feeds separate imports.
    inherit_shell = local_root and saved.continuation.lineage.acp_session_id is None
    value.continuation.agents[agent] = SessionAgentSnapshot(
        journal=True,
        shell_enabled=saved.continuation.agents[agent].shell_enabled if inherit_shell else None,
        **(bootstrap.model_dump() if bootstrap else {}),
    )
    value.metadata.pinned = saved.metadata.pinned
    for field in ("title", "label", "first_user_preview"):
        if text := _display_text(getattr(saved.metadata, field)):
            setattr(value.metadata, field, text)
    if link := saved.execution.child_link:
        value.execution = saved.execution.model_copy(
            update={
                "terminal_attachment": None,
                "child_link": link.model_copy(
                    update={
                        "hc_terminal_id": None,
                        "hc_name": _display_text(link.hc_name),
                        "parent_tool_call_id": _display_text(link.parent_tool_call_id),
                    }
                ),
            }
        )
        # Historical display for /subagents, not a source of billed attempts.
        value.analysis.usage_summary = saved.analysis.usage_summary
        for field in (SUBAGENT_ALIAS_KEY, SUBAGENT_LABEL_KEY, SUBAGENT_TASK_PREVIEW_KEY):
            if text := _display_text(saved.metadata.extras.get(field)):
                value.metadata.extras[field] = text
        ordinal = saved.metadata.extras.get(SUBAGENT_ORDINAL_KEY)
        if type(ordinal) is int and ordinal >= 0:
            value.metadata.extras[SUBAGENT_ORDINAL_KEY] = ordinal
    value.analysis.receipt_watermark = watermark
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


def _source_digest(observed: dict[Path, dict[str, str]]) -> bytes:
    value = (
        observed[ROOT]
        if len(observed) == 1
        else {path.as_posix(): files for path, files in observed.items()}
    )
    return sha256(json.dumps(value, sort_keys=True).encode()).digest()


def _receipt(destination: Path, staged: Path, tree: Committed, source_digest: bytes) -> Path:
    """Durably install a receipt *containing* every committed journal."""
    base = destination.parent
    receipts_path = base / _RECEIPTS
    receipt_path = receipts_path / destination.name
    intent = manifest_digest(tree) + source_digest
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
) -> tuple[Committed, bytes]:
    with (
        local.directory(destination.parent) as store,
        local.directory(_RECEIPTS, parent=store) as receipts,
        local.directory(destination.name, parent=receipts) as receipt,
        local.directory(destination.name, parent=receipt) as folder,
    ):
        intent = local.read_file(receipt, _INTENT, 64)
        if local.read_manifest(folder, pending.name).workspace != workspace:
            raise MigrationSkipped("pending migration belongs to a different workspace")
        tree = read_tree(pending, folder, workspace=workspace)
        if len(intent) != 64 or manifest_digest(tree) != intent[:32]:
            raise ValueError("pending journal does not match the receipt")
    return tree, intent[32:]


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
    destination: Path,
    pending: Path,
    locks: SessionLockStore,
    tree: Committed,
    source_digest: bytes,
    check_source: Callable[[], None],
) -> None:
    # The directory move consumes the pending tree and leaves a tombstone
    # in a single step. A process death cannot turn a deletion into a retry.
    with (
        locks.checkpoint(destination, timeout=0),
        local.directory(destination.parent) as store,
        local.directory(_RECEIPTS, parent=store) as receipts,
        local.directory(destination.name, parent=receipts) as receipt,
    ):
        intent = local.read_file(receipt, _INTENT, 64)
        with local.directory(destination.name, parent=receipt) as folder:
            verified = read_tree(pending, folder, workspace=tree[ROOT][0].workspace)
            if tree != verified or manifest_digest(verified) + source_digest != intent:
                raise ValueError("pending journal changed before publication")
        if _present(destination):
            raise MigrationSkipped("v9 ID already exists")
        # Even a previous attempt whose receipt rename succeeded but sync failed
        # must make the receipt durable before publishing.
        _files.sync(receipts)
        retention.prepare_publication(destination)
        check_source()
        pending.rename(destination)
        _files.sync(receipt)
        _files.sync(store)


async def _apply_migration(
    home: Path,
    tree: Prepared,
    source_digest: bytes,
    pending: Path | None,
    committed: Committed | None,
    check_source: Callable[[], None],
) -> wire.Manifest:
    target = tree[ROOT][0]
    destination = await asyncio.to_thread(local.location, home, target.session_id, create=True)
    # Protect conflict detection, receipt installation and publication from
    # ordinary v9 create/delete, even for callers not using bulk._scan.
    with _destination_lease(destination) as locks:
        if _check_destination(destination) != pending:
            raise MigrationSkipped("pending migration changed; retry")
        if pending is None:
            # Windows requires the scratch journal's sessions-v9 to be its
            # outermost store. Use scratch on the destination volume.
            scratch = home if sys.platform == "win32" else destination.parent
            with TemporaryDirectory(
                dir=scratch, prefix=".migration-v8-", ignore_cleanup_errors=True
            ) as slot:
                staged = await stage_tree(Path(slot), tree)
                await asyncio.to_thread(check_source)
                try:
                    with local.directory(staged) as folder:
                        committed = await asyncio.to_thread(
                            read_tree, staged, folder, workspace=target.workspace
                        )
                    if committed.keys() != tree.keys() or any(
                        not manifest.same_session(tree[relative][0])
                        or batch != tree[relative][1][0]
                        for relative, (manifest, batch) in committed.items()
                    ):
                        raise ValueError("staging changed before receipt")
                    pending = await asyncio.to_thread(
                        _receipt, destination, staged, committed, source_digest
                    )
                except (OSError, ValueError, RuntimeError) as exc:
                    raise ReceiptError(
                        "could not save the migration receipt; no v9 copy published"
                    ) from exc
        assert committed is not None
        await asyncio.to_thread(
            _publish_ready, destination, pending, locks, committed, source_digest, check_source
        )
        return committed[ROOT][0]


@contextmanager
def _source_errors(*, child: bool = False) -> Generator[None]:
    try:
        yield
    except UnsafeLegacyTree as exc:
        raise MigrationSkipped(str(exc)) from exc
    except (MigrationSkipped, SessionBusyError, SessionCheckpointBusyError):
        raise
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError) as exc:
        if isinstance(exc, OSError) and exc.errno in (errno.EMFILE, errno.ENFILE):
            raise MigrationSkipped(
                "too many open files for this session tree; raise the open-file limit and retry"
            ) from exc
        if (
            isinstance(exc, OSError)
            and not isinstance(exc, TimeoutError)
            and exc.errno not in _SOURCE_ERRORS
        ):
            raise
        if child:
            raise ParentCheckpoint(f"parent with children: {_reason(exc)}") from exc
        raise MigrationSkipped(_reason(exc)) from exc


def _select_source(
    path: Path,
    source: _Checkpoint,
    *,
    workspace: Path,
    name: str | None,
    data_only: bool,
    visible_only: bool,
    bootstrap_route: bool,
) -> tuple[str, Baseline, list[PromptMessageExtended], SnapshotBootstrap | None]:
    from .application import import_bootstrap

    if source.snapshot.session_id != path.name:
        raise ValueError("legacy session ID does not match its directory")
    agents = source.snapshot.continuation.agents
    if name is None and len(agents) != 1:
        raise ValueError("select a single legacy agent by name")
    agent = name if name is not None else next(iter(agents))
    # Never authenticate against an untrusted path from old metadata.
    # Windows does not authorize legacy helper registries.
    original = None
    if os.name == "posix":
        original = HelperScope(workspace, path, agent)
    baseline = source.select(agent, data_only=data_only, original=original)
    baseline, usage = _archives(source, baseline, visible_only=visible_only)
    bootstrap = import_bootstrap(agents[agent]) if bootstrap_route else None
    return agent, baseline, usage, bootstrap


def _prepare_tree(
    nodes: dict[Path, os.stat_result],
    readers: ExitStack,
    destination: Path,
    target: wire.Manifest,
    *,
    workspace: Path,
    preview: bool,
    require_recorded_workspace: bool,
    committed: Committed | None,
) -> tuple[Prepared, bytes]:
    type Source = tuple[wire.Manifest, Request, SessionSnapshot, str, SnapshotBootstrap | None]
    sources: dict[Path, Source] = {}
    observed: dict[Path, dict[str, str]] = {}
    directory = next(iter(nodes))
    root_scoped = False
    for path, before in nodes.items():
        relative = path.relative_to(directory)
        with _source_errors(child=relative != ROOT):
            source = readers.enter_context(
                _checkpoint(path, expected=before, observed=observed.setdefault(relative, {}))
            )
            saved = source.snapshot
            if relative == ROOT:
                _eligible(saved, workspace)
                root_scoped = _workspace_scoped(saved, directory, workspace)
                if require_recorded_workspace and not root_scoped:
                    raise MigrationSkipped(
                        "latest legacy session has no recorded workspace; "
                        "run --resume with its full ID in the intended workspace"
                    )
            else:
                _, _, parent_saved, parent_agent, _ = sources[relative.parent.parent]
                link = saved.execution.child_link
                if (
                    link is None
                    or link.parent_session_id != parent_saved.session_id
                    or link.parent_agent_name != parent_agent
                ):
                    raise ParentCheckpoint("parent with children: invalid child backlink")
                # Older writers omit the child cwd; a verified backlink then
                # inherits the parent's workspace instead of guessing a new one.
                if not matches_workspace(saved.continuation.cwd, workspace):
                    raise ParentCheckpoint(
                        "parent with children: child belongs to a different workspace"
                    )
                if len(saved.continuation.agents) != 1 or not saved.history_files:
                    raise ParentCheckpoint(
                        "parent with children: child has no single agent history"
                    )
            manifest = (
                target
                if relative == ROOT
                else wire.Manifest.empty(
                    path.name, workspace=workspace, packed=target.layout is not None
                )
            )
            revision = None
            if committed is not None and relative in committed:
                pending, batch = committed[relative]
                first = batch.events[0]
                if not isinstance(first, Initialized):
                    raise ValueError("expected initialized pending migration")
                manifest = pending.model_copy(
                    update={"tip": None, "profile": None, "updated": pending.created}
                )
                revision = first.revision
            agent, baseline, usage, bootstrap = _select_source(
                path,
                source,
                workspace=workspace,
                name=None,
                data_only=False,
                visible_only=False,
                bootstrap_route=True,
            )
            scope = SandboxScope(
                workspace,
                destination / relative,
                agent,
                manifest.instance,
                revision or uuid4().hex,
                create_key=not preview,
            )
            _, request = _prepare_observed(
                manifest, scope, baseline, usage, source_id=path.name, bootstrap=bootstrap
            )
            sources[relative] = manifest, request, saved, agent, bootstrap

    # Seed the UI watermark only with attempts verifiable in migrated HC
    # ledgers, not legacy aggregate statistics or older watermarks.
    watermarks: dict[Path, dict[str, int]] = {}
    profiles: Prepared = {}
    for relative, (manifest, request, saved, agent, bootstrap) in reversed(sources.items()):
        with _source_errors(child=relative != ROOT):
            watermark = watermarks.setdefault(relative, {})
            profiles[relative] = (
                manifest,
                _with_profile(
                    manifest,
                    request,
                    saved,
                    agent,
                    bootstrap,
                    watermark,
                    local_root=relative == ROOT and root_scoped,
                ),
            )
            if (link := saved.execution.child_link) is not None and link.tool_name == "hc":
                parent_watermark = watermarks.setdefault(relative.parent.parent, {})
                attempts = sum(
                    isinstance(event, AttemptObserved) and event.usage is not None
                    for event in request[0].events
                )
                for child_id, count in (*watermark.items(), (manifest.session_id, attempts)):
                    if count:
                        parent_watermark[child_id] = max(parent_watermark.get(child_id, 0), count)
    return {relative: profiles[relative] for relative in sources}, _source_digest(observed)


async def _migrate_checkpoint(
    home: Path,
    directory: Path,
    target: wire.Manifest,
    *,
    workspace: Path,
    preview: bool,
    require_recorded_workspace: bool,
    details: MigrationDetails | None,
) -> wire.Manifest:
    destination = session_root(home) / directory.name
    pending = _check_destination(destination)
    committed = None
    previous_digest = None
    if pending is not None:
        try:
            committed, previous_digest = await asyncio.to_thread(
                _read_intent, destination, pending, workspace=target.workspace
            )
        except MigrationSkipped:
            raise
        except ValueError as exc:
            raise MigrationSkipped(
                "pending journal does not match its migration receipt" + _SEPARATE_COPY
            ) from exc

    with ExitStack() as guards, ExitStack() as readers:
        with _source_errors():
            nodes = guards.enter_context(guarded_tree(directory, preview=preview))

        def check_source() -> None:
            with _source_errors():
                readers.close()
                nodes.verify()

        tree, source_digest = await asyncio.to_thread(
            _prepare_tree,
            nodes,
            readers,
            destination,
            target,
            workspace=workspace,
            preview=preview,
            require_recorded_workspace=require_recorded_workspace,
            committed=committed,
        )
        if previous_digest is not None and previous_digest != source_digest:
            raise MigrationSkipped(
                "legacy checkpoint changed since migration began" + _SEPARATE_COPY
            )
        if committed is not None and (
            committed.keys() != tree.keys()
            or any(
                not _matches_pending(request[0], committed[relative][1])
                for relative, (_, request) in tree.items()
            )
        ):
            raise MigrationSkipped(
                "pending journal does not match the verified legacy checkpoint" + _SEPARATE_COPY
            )
        if preview:
            await asyncio.to_thread(check_source)
            result = committed[ROOT][0] if committed is not None else target
        else:
            result = await _apply_migration(
                home, tree, source_digest, pending, committed, check_source
            )
    if details is not None:
        details.children = len(tree) - 1
    return result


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
    migration_details: MigrationDetails | None = None,
) -> wire.Manifest:
    """Preview or migrate a verified tree; explicit imports are independent single copies."""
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

    if migration:
        if name is not None or source_home is not None or visible_only or data_only:
            raise ValueError("migration requires a full local checkpoint")
        return await fence(
            _migrate_checkpoint(
                home,
                directory,
                target,
                workspace=workspace,
                preview=migration == "preview",
                require_recorded_workspace=require_recorded_workspace,
                details=migration_details,
            )
        )

    def prepare() -> Request:
        with (
            guarded_session(directory, preview=False) as before,
            _checkpoint(directory, expected=before) as source,
        ):
            agent, baseline, usage, bootstrap = _select_source(
                directory,
                source,
                workspace=workspace,
                name=name,
                data_only=data_only,
                visible_only=visible_only,
                bootstrap_route=source_home is None,
            )
        scope = _scope(home, target, workspace, agent)
        _, request = _prepare_observed(
            target, scope, baseline, usage, source_id=session_id, bootstrap=bootstrap
        )
        return request

    request = await fence(asyncio.to_thread(prepare))
    async with owned(home, target) as journal:
        await fence(journal.commit(*request))
        return journal.snapshot.manifest
