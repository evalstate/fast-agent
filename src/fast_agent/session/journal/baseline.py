"""Authoritative retained control state. Only the manifest switch changes reachability.

Unlike a checkpoint this is untrusted input, has its own immutable format, and
must recover with no local key and no access to the pre-maintenance journal.
"""

from __future__ import annotations

import os
import re
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NamedTuple
from uuid import uuid4

from . import _files, local, packing, retention, storage, wire
from .checkpoint import State
from .projection import Conflict, Projection
from .records import Cursor, FileId, Ref, Revised, _Frozen

if TYPE_CHECKING:
    from .projection import Agent
    from .records import Origin


# Size of the single authoritative v1 image (not the history it can point to).
# Preserve the old decoder's per-file envelope and refuse larger images before CAS.
MAX_IMAGE_BYTES = 256 * 1024**2


class _Image(_Frozen):
    version: Literal[1]
    source: wire.Manifest
    commit_id: FileId
    state: State


def _branch(agent: Agent, branch: str) -> int:
    if not re.fullmatch(r"b[1-9][0-9]*", branch) or int(branch[1:]) >= agent.next_branch:
        raise ValueError("invalid retained branch allocator")
    return int(branch[1:])


def _validate_agent(instance: str, name: str, agent: Agent) -> None:
    if agent.selected not in agent.tips or agent.next_branch > agent.generation + 1:
        raise ValueError("invalid retained selection")
    for branch, fork in agent.forks.items():
        if (
            fork.branch != branch
            or fork.cursor.instance != instance
            or fork.cursor.agent != name
            or fork.cursor.generation >= agent.generation
            or _branch(agent, fork.cursor.branch) >= _branch(agent, branch)
            or agent.bases.get(fork.before, fork.base) != fork.base
        ):
            raise ValueError("invalid retained fork")
    for branch, tip in agent.tips.items():
        _branch(agent, branch)
        head = agent.revisions.get(tip)
        fork = agent.forks.get(branch)
        if head is None or (head.branch != branch and not (fork and fork.base == tip)):
            raise ValueError("invalid retained branch tip")

    # Revision maps retain publication order. Both parent and turn-base links
    # must lead strictly backwards. A missing parent explicitly ends ancestry.
    seen: set[str] = set()
    prompts: dict[str, str] = {}
    for key, rev in agent.revisions.items():
        _branch(agent, rev.branch)
        if (
            rev.root.output_index > agent.output_index
            or (
                rev.turn is not None
                and rev.turn in agent.bases
                and agent.bases[rev.turn] not in seen
            )
            or len(rev.pending) > 64
            or len(rev.receipts) > 64
            or (rev.pending and (not rev.in_progress or len(set(rev.pending)) != len(rev.pending)))
        ):
            raise ValueError("invalid retained revision")
        if rev.parent is not None:
            if rev.parent not in seen or rev.cause is None:
                raise ValueError("invalid retained parent")
            parent = agent.revisions[rev.parent]
            fork = agent.forks.get(rev.branch)
            if (
                parent.branch != rev.branch
                and rev.branch in agent.tips
                and not (fork and fork.base == rev.parent)
            ):
                raise ValueError("invalid retained branch ancestry")
            # Reuse the transition rules, including pending tool batches, seals
            # and receipts, without copying a growing history for every edge.
            edge = replace(
                agent,
                selected=rev.branch,
                tips=MappingProxyType({rev.branch: rev.parent}),
                revisions=MappingProxyType({rev.parent: parent}),
                bases=MappingProxyType({}),
            )
            event = Revised(
                cursor=Cursor(
                    instance=instance, agent=name, branch=rev.branch, tip=rev.parent, generation=1
                ),
                revision=key,
                cause=rev.cause,
                turn=rev.turn,
                root=rev.root,
                pending=rev.pending,
                receipts=rev.receipts,
            )
            if edge.advance(event).head() != rev:
                raise ValueError("invalid retained transition")
            if rev.cause == "prompt":
                if rev.turn is None or rev.turn in prompts:
                    raise ValueError("invalid retained turn")
                prompts[rev.turn] = rev.parent
        seen.add(key)
    if prompts != agent.bases:
        raise ValueError("invalid retained turn bases")


def _validate(view: Projection, source: wire.Manifest) -> None:
    for name, agent in view.agents.items():
        _validate_agent(view.instance, name, agent)

    def origin(item: Origin, *, live: bool) -> None:
        # A historical receipt can outlive its branch, a parked input cannot.
        agent = view.agents.get(item.agent)
        if (
            item.instance != view.instance
            or agent is None
            or (live and item.branch not in agent.tips)
        ):
            raise ValueError("invalid retained origin")
        _branch(agent, item.branch)
        if item.branch in agent.tips and item.revision in agent.revisions:
            agent.check_origin(item)

    instances = {view.instance}
    for key, child in view.children.items():
        origin(child.origin, live=True)
        if key != child.session_id or child.instance in instances:
            raise ValueError("invalid retained child")
        instances.add(child.instance)
    for delivery in view.inbox.values():
        origin(delivery.origin, live=delivery.delivery not in view.consumed)
    for item in view.attempts.values():
        origin(item.origin, live=False)
        if item.child is not None:
            link = view.children.get(item.child.session_id)
            if (
                link is None
                or item.origin != link.origin
                or item.attempt != item.child.key(link.instance)
            ):
                raise ValueError("invalid retained child receipt")

    # Maintenance consumes a sequence, not a client operation ID. The
    # superseded chain must have one receipt per ordinary publication.
    marker = source.baseline.sequence if source.baseline else 0
    previous = count = 0
    for _, seq in view._operations.values():
        if seq == marker or not previous < seq < view.sequence or (not previous and seq != 1):
            raise ValueError("invalid retained operation sequence")
        previous = seq
        if seq > marker:
            count += 1
    if not previous or count != view.sequence - 1 - marker:
        raise ValueError("missing retained operation history")


def decode(data: bytes, manifest: wire.Manifest, tip: wire.Tip, prior: wire.Tip) -> Projection:
    image = _Image.model_validate_json(data)
    state = image.state
    source = image.source
    if (
        image.model_dump_json().encode() != data
        or image.commit_id != tip.commit_id
        or not source.same_session(manifest)
        or source.tip != prior
        or source.depth < 1
        or state.profile != source.profile
        or (prior.pack is not None and (not source.layout or source.depth % packing.WIDTH))
    ):
        raise ValueError("foreign or noncanonical journal baseline")
    try:
        view = state.projection(manifest.instance, tip.sequence)
    except IndexError as exc:
        raise ValueError("invalid retained object index") from exc
    if (
        len(view.attempts) != len(state.attempts)
        or len(view.inbox) != len(state.inbox)
        or tuple(sorted(view.consumed)) != state.consumed
        or tuple(dict.fromkeys(view.live_references())) != state.objects
    ):
        raise ValueError("invalid retained control directory")
    _validate(view, source)
    return view


class _Cut(NamedTuple):
    manifest: wire.Manifest
    data: bytes
    segment: bytes
    retained: int


def _encode(snapshot: local.Snapshot, view: Projection) -> _Cut:
    current = snapshot.view
    if (
        view.instance != current.instance
        or view.sequence != current.sequence
        or view._operations != current._operations
        or view.profile != current.profile
        or view.attempts != current.attempts
        or view.children != current.children
        or view.consumed != current.consumed
        or view.agents.keys() != current.agents.keys()
    ):
        raise Conflict("retention changed publication identity")
    for name, agent in view.agents.items():
        old = current.agents[name]
        if (
            agent.generation < old.generation
            or agent.next_branch < old.next_branch
            or agent.output_index < old.output_index
        ):
            raise Conflict("retention cannot lower an allocator")
        for key, rev in agent.revisions.items():
            prior = old.revisions.get(key)
            if prior is None or (rev != prior and rev != replace(prior, parent=None)):
                raise Conflict("retention cannot rebind a revision")

    refs = tuple(dict.fromkeys(view.live_references()))
    if not snapshot.reachable.issuperset(refs):
        raise Conflict("unpublished object in retained state")
    commit_id = uuid4().hex
    image = _Image(
        version=1, source=snapshot.manifest, commit_id=commit_id, state=State.pack(view, refs)
    )
    data = image.model_dump_json().encode()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("oversized retention image")
    ref = Ref.of(data)
    manifest, segment = wire.encode_cut(snapshot.manifest, commit_id, ref)
    retained = len(data) + len(segment) + sum(item.size for item in refs)
    return _Cut(manifest, data, segment, retained)


def estimate(snapshot: local.Snapshot, view: Projection) -> int:
    """Exact post-cut logical bytes: marker, image and unique retained objects."""
    return _encode(snapshot, view).retained


def publish(snapshot: local.Snapshot, view: Projection) -> local.Snapshot:
    """Publish a retention policy's projection at the next absolute sequence.

    Caller holds ownership, exclusive retention guard and checkpoint lock.
    Never sweep on failure: a replace or final sync may be indeterminate.
    """
    if os.name not in ("posix", "nt"):
        raise NotImplementedError("journal compaction requires local POSIX or Windows storage")
    manifest, data, segment, retained = _encode(snapshot, view)
    assert manifest.baseline is not None and manifest.tip is not None
    pointer = manifest.encoded()
    if len(pointer) > wire.MAX_MANIFEST:
        raise ValueError("oversized retained manifest")

    path = snapshot.path
    with retention._tree(path) as (_, _, folder), storage._staging(path) as tmp:
        staged = storage._stage(Path(tmp), data)
        marker = storage._stage(Path(tmp), segment)
        replacement = storage._stage(Path(tmp), pointer)
        if local.read_manifest(folder, path.name) != snapshot.manifest:
            raise Conflict("published manifest changed during retention")
        try:
            _files.mkdir("baselines", dir_fd=folder)
        except FileExistsError:
            pass
        with local.directory("baselines", parent=folder) as baselines:
            _files.link(staged, manifest.baseline.ref.digest, dst_dir_fd=baselines)
            _files.sync(baselines)
        _files.sync(folder)  # Make the directory itself durable before the cut.
        with local.directory("journal", parent=folder) as segments:
            _files.link(marker, packing.filename(manifest.tip), dst_dir_fd=segments)
            _files.sync(segments)

        # Verify the complete staged graph by the normal cold-open path.
        prepared = local._load(path, folder, manifest, use_checkpoint=False)
        if prepared.retained != retained or prepared.view != replace(
            view, sequence=view.sequence + 1
        ):
            raise ValueError("retained state changed during publication")
        if local.read_manifest(folder, path.name) != snapshot.manifest:
            raise Conflict("published manifest changed during retention")
        try:
            _files.replace(replacement, "session.json", dst_dir_fd=folder)
            _files.sync(folder)
        except OSError as exc:
            raise storage.Uncertain("retention durability requires reconciliation") from exc
    return prepared
