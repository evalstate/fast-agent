"""The full host's metadata and read API. History always comes from a selected root."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import ValidationError

from fast_agent.session.snapshot import SessionAgentSnapshot, SessionSnapshot, StoredSession

from . import local, retention, wire
from .catalog import Pinned
from .conversation import Objects
from .projection import Conflict
from .records import Batch, Profiled, SnapshotBootstrap, SnapshotSource, Titled

SESSION_ID = wire.SESSION_ID

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

    from .records import Record, Ref
    from .storage import Journal


def check_workspace(manifest: wire.Manifest, workspace: Path | None) -> None:
    if workspace is not None and manifest.workspace != wire.workspace_id(workspace):
        raise Conflict("journal belongs to another workspace")


def read_snapshot(path: Path, *, workspace: Path | None = None) -> local.Snapshot:
    with retention.reading(path):
        snapshot = local.recover(path)
        check_workspace(snapshot.manifest, workspace)
        return snapshot


def _decode(manifest: wire.Manifest, data: bytes) -> SessionSnapshot:
    value = SessionSnapshot.model_validate_json(data)
    if (
        "schema_version" not in value.model_fields_set
        or value.schema_version != 9
        or value.session_id != manifest.session_id
    ):
        raise local.CorruptJournal("foreign journal profile")
    for saved in value.continuation.agents.values():
        if saved.history_file is not None or saved.ptc_store_file is not None:
            raise local.CorruptJournal("file reference in journal profile")
    return value


def import_bootstrap(saved: SessionAgentSnapshot) -> SnapshotBootstrap | None:
    """Keep a same-home route, not an endpoint or instructions to reconnect."""
    if not saved.model_overlay_refs and (saved.model_spec or saved.model):
        try:
            return SnapshotBootstrap(
                provider=saved.provider,
                model=saved.model,
                model_spec=saved.model_spec,
                ptc_enabled=saved.ptc_enabled,
            )
        except ValidationError:
            # Do not fall back to a partial route or reject an otherwise usable history.
            pass
    if saved.ptc_enabled is None:
        return None
    return SnapshotBootstrap(ptc_enabled=saved.ptc_enabled)


def profile(snapshot: local.Snapshot, *, exclusive: bool = False) -> SessionSnapshot:
    """Use the same pinned generation for metadata, messages and execution state."""
    view, manifest = snapshot.view, snapshot.manifest
    if view.profile is None:
        # Imported and single-agent journals do not require a full-host profile.
        value = SessionSnapshot(
            schema_version=9,
            session_id=manifest.session_id,
            created_at=manifest.created,
            last_activity=manifest.updated,
        )
        value.continuation.active_agent = next(iter(view.agents), None)
        for name, history in view.agents.items():
            source = history.source
            if isinstance(source, SnapshotSource) and source.bootstrap is not None:
                hints = source.bootstrap
                value.continuation.agents[name] = SessionAgentSnapshot(
                    provider=hints.provider,
                    model=hints.model,
                    model_spec=hints.model_spec,
                    ptc_enabled=hints.ptc_enabled,
                )
    elif exclusive:
        # The caller already holds the exclusive tree guard. A new shared
        # lock here would conflict even in the same process.
        with (
            local.directory(snapshot.path) as folder,
            local.directory("objects", parent=folder) as objects,
        ):
            value = _decode(manifest, local.read_object(objects, view.profile))
    else:
        value = _decode(manifest, snapshot.read(view.profile))
    if any(
        saved.journal and name not in view.agents
        for name, saved in value.continuation.agents.items()
    ):
        raise local.CorruptJournal("journal profile references a missing agent")
    value.metadata.title = view.title
    for name in view.agents:
        value.continuation.agents.setdefault(name, SessionAgentSnapshot()).journal = True
    return value


def read_profile(path: Path, *, workspace: Path | None = None) -> SessionSnapshot:
    return inspect_profile(path, workspace=workspace).snapshot


def inspect_profile(path: Path, *, workspace: Path | None = None) -> StoredSession:
    """Listing only: the manifest mirrors one bounded, digest-checked object."""
    with retention.reading(path), local.directory(path) as folder:
        manifest = local.read_manifest(folder, path.name)
        check_workspace(manifest, workspace)
        if manifest.tip is None:
            raise local.CorruptJournal("incomplete journal creation")
        if manifest.profile is not None and not manifest.profile_dirty:
            with local.directory("objects", parent=folder) as objects:
                value = _decode(manifest, local.read_object(objects, manifest.profile))
        else:
            current = local.recover(path)
            value = profile(current)
            manifest = current.manifest
        return StoredSession(path, value, instance=manifest.instance)


def has_assistant_preview(path: Path, names: list[str]) -> bool:
    """Discovery only. A subsequent owned open must still verify the entire graph."""
    from fast_agent.session.preview import find_last_assistant_preview_text

    from . import checkpoint
    from .messages import decode_messages

    with retention.reading(path), local.directory(path) as folder:
        manifest = local.read_manifest(folder, path.name)
        windows = checkpoint.read_active(folder, manifest)
        if windows is None or any(name not in windows for name in names):
            snapshot = local.recover(path)
            return any(
                find_last_assistant_preview_text(Pinned(snapshot, name).messages())
                for name in names
            )

        # Only the index can miss. A bad authoritative object must still fail.
        with (
            local._verify("cannot verify preview"),
            local.directory("objects", parent=folder) as objects,
        ):

            def read(ref: Ref) -> bytes:
                return local.read_object(objects, ref)

            for name in names:
                window = windows[name]
                messages = decode_messages(window.messages, read, expected_pending=window.pending)
                if find_last_assistant_preview_text(messages):
                    return True
        return False


def read_messages(path: Path, name: str) -> list[PromptMessageExtended]:
    with retention.reading(path):
        return Pinned(read_snapshot(path), name).messages()


def publish(
    journal: Journal,
    value: SessionSnapshot,
    events: Iterable[Record] = (),
    objects: Objects | None = None,
    *,
    operation: str | None = None,
) -> None:
    """Commit profile and any root changes together. Caller serializes metadata merges."""
    if value.session_id != journal.session_id:
        raise ValueError("cannot change session identity")
    value.schema_version = 9
    for saved in value.continuation.agents.values():
        if saved.history_file is not None or saved.ptc_store_file is not None:
            raise ValueError("file references cannot be saved in journal metadata")
    changes = list(events)
    view = journal.view
    if value.metadata.title != view.title:
        changes.append(Titled(title=value.metadata.title))
    payloads = objects or Objects()
    ref = payloads.put(value.model_dump_json(exclude_computed_fields=True).encode())
    if changes or view.profile != ref or journal.snapshot.manifest.profile_dirty:
        changes.append(Profiled(profile=ref))
    if changes:
        journal.commit_sync(
            Batch(
                instance=view.instance, operation=operation or uuid4().hex, events=tuple(changes)
            ),
            tuple(payloads.data.values()),
        )
