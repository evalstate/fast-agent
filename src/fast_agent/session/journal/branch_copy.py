"""Inert full-host fork preflight: one selected baseline per agent, no spend ledger."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

from . import local, wire
from .conversation import Objects
from .messages import decode_messages, pending_calls
from .projection import Conflict
from .records import Batch, Initialized, Ref
from .sandbox import SandboxScope, decode_sandbox, encode_sandbox

if TYPE_CHECKING:
    from pathlib import Path


def prepare(
    source: local.Snapshot, home: Path, target: wire.Manifest, *, workspace: Path
) -> tuple[list[Initialized], Objects]:
    """Caller pins the source until return, before taking any destination lease."""
    workspace = workspace.resolve(strict=True)
    route = wire.workspace_id(workspace)
    if any(m.workspace not in (None, route) for m in (source.manifest, target)):
        raise Conflict("fork belongs to another workspace")
    directory = home.resolve() / "sessions-v9" / target.session_id
    if (
        target.tip is not None
        or target.instance == source.view.instance
        or directory == source.path
    ):
        raise Conflict("fork requires a new session")

    events: list[Initialized] = []
    objects = Objects()
    with source.reader() as read:
        for name, history in source.view.agents.items():
            cursor = source.view.cursor(name)
            head = history.head()
            root = head.root

            # Archives can overlap the transcript or earlier compactions. Check
            # one chunk at a time, retaining exact order and multiplicity by ref.
            pending = ()
            for ref in dict.fromkeys(root.messages + root.archives):
                if ref not in objects.data:
                    objects.data[ref] = read(ref)
                chunk = decode_messages((ref,), objects.data.__getitem__)
                if root.messages and ref == root.messages[-1]:
                    pending = pending_calls(chunk)
            if pending != head.pending:
                raise ValueError("pending tool batch does not match the request")

            original = SandboxScope(workspace, source.path, name, cursor.instance, cursor.tip)
            image = decode_sandbox(root, original, read, output_index=history.output_index)
            scope = SandboxScope(workspace, directory, name, target.instance, uuid4().hex)
            sandbox = encode_sandbox(image.store, image.bindings, scope, objects.put)
            if root.registry is not None:
                if not isinstance(sandbox.registry, Ref):
                    raise ValueError("cannot seal a fork of these helpers")
                decode_sandbox(
                    sandbox, scope, objects.data.__getitem__, output_index=history.output_index
                )
            events.append(
                Initialized(
                    agent=name,
                    revision=scope.revision,
                    source=cursor,
                    interrupted=head.in_progress,
                    pending=head.pending,
                    root=sandbox.model_copy(
                        update={"messages": root.messages, "archives": root.archives}
                    ),
                )
            )

    if events:
        batch = Batch(instance=target.instance, events=tuple(events))
        wire.encode(target, uuid4().hex, batch)
    return events, objects
