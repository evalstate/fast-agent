"""Disposable local projection of a verified v9 prefix, never a recovery authority.

Only the lease owner seals these bytes. Anyone able to edit a session could
write a self-consistent checksum, so authenticate before decoding, with a
dedicated key outside the session. This grants no authority to run helpers.
Every segment and object must still be verified by the reader.
"""

from __future__ import annotations

import hmac
import zlib
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NamedTuple

from pydantic import Field, NonNegativeInt, PositiveInt

from fast_agent.session.local_key import checkpoint_key

from . import local, packing, wire
from .projection import Agent, Projection, Revision
from .records import (
    AttemptObserved,
    Cause,
    ChildObserved,
    Cursor,
    Digest,
    FileId,
    Id,
    Parked,
    Receipt,
    Ref,
    Rewind,
    Root,
    SnapshotSource,
    Value,
    _Frozen,
)

if TYPE_CHECKING:
    from threading import Event

    from .local import Snapshot

NAME = "checkpoint"
ACTIVE = "active.index"
MAX_ACTIVE_BYTES = 1024 * 1024
MIN_COMMITS = 64
MAX_BYTES = 16 * 1024 * 1024
# Optional envelope around the existing JSON image. Older readers see a
# disposable cache miss. Never compress an admission or a receipt on this path.
_DEFLATE = b"z1:"
PAGE_COMMITS = packing.WIDTH
MAX_PAGE_BYTES = 64 * 1024
# Bound construction too, before materializing the packed index.
_MAX_INPUT = 128 * 1024 * 1024
# Bump the format for codec changes; bump the projector for *any* change
# to the accepted wire language, transition rules or derived state.
_FORMAT = 3
_PROJECTOR = 3


class _Revision(NamedTuple):
    parent: Id | None
    branch: Id
    turn: Id | None
    in_progress: bool
    cause: Cause | None
    pending: tuple[Id, ...]
    receipts: tuple[Receipt, ...]
    # Long transcripts repeat the same chunk refs in hundreds of roots.
    # Index those refs once; do not embed payloads or expand them on read.
    messages: tuple[NonNegativeInt, ...]
    values: tuple[tuple[Id, NonNegativeInt, bool], ...]
    output_index: NonNegativeInt
    helper_index: Ref | None
    registry: Ref | Literal["unavailable"] | None
    bindings: Ref | None
    archives: tuple[NonNegativeInt, ...]

    @classmethod
    def pack(cls, rev: Revision, index: dict[str, int]) -> _Revision:
        root = rev.root
        return cls(
            rev.parent,
            rev.branch,
            rev.turn,
            rev.in_progress,
            rev.cause,
            rev.pending,
            rev.receipts,
            tuple(index[ref.digest] for ref in root.messages),
            tuple((v.key, index[v.data.digest], v.automatic) for v in root.values),
            root.output_index,
            root.helper_index,
            root.registry,
            root.bindings,
            tuple(index[ref.digest] for ref in root.archives),
        )

    def unpack(self, refs: tuple[Ref, ...], values: tuple[Value, ...]) -> Revision:
        root = Root(
            messages=tuple(map(refs.__getitem__, self.messages)),
            values=values,
            output_index=self.output_index,
            helper_index=self.helper_index,
            registry=self.registry,
            bindings=self.bindings,
            archives=tuple(map(refs.__getitem__, self.archives)),
        )
        return Revision(
            self.parent,
            self.branch,
            root,
            self.turn,
            self.in_progress,
            self.cause,
            self.pending,
            self.receipts,
        )


class _Agent(NamedTuple):
    selected: Id
    generation: PositiveInt
    tips: dict[Id, Id]
    revisions: dict[Id, _Revision]
    bases: dict[Id, Id]
    output_index: NonNegativeInt
    forks: dict[Id, Rewind]
    next_branch: PositiveInt
    source: Cursor | SnapshotSource | None

    @classmethod
    def pack(cls, agent: Agent, index: dict[str, int], interrupt: Event | None) -> _Agent:
        revisions = {}
        for name, rev in agent.revisions.items():
            if interrupt is not None and interrupt.is_set():
                raise InterruptedError("idle checkpoint superseded")
            revisions[name] = _Revision.pack(rev, index)
        return cls(
            agent.selected,
            agent.generation,
            agent.tips.copy(),
            revisions,
            agent.bases.copy(),
            agent.output_index,
            agent.forks.copy(),
            agent.next_branch,
            agent.source,
        )

    def unpack(self, refs: tuple[Ref, ...]) -> Agent:
        # Consecutive roots commonly repeat hundreds of frozen stored values.
        # Reuse exact runs, or match unchanged entries against just the preceding
        # list in this object table. Root still validates every revision.
        revisions = {}
        previous = ()
        values: tuple[Value, ...] = ()
        for name, packed in self.revisions.items():
            if packed.values != previous:
                known = dict(zip(previous, values, strict=True))
                previous = packed.values
                values = tuple(
                    known.get((k, i, a)) or Value(key=k, data=refs[i], automatic=a)
                    for k, i, a in previous
                )
            revisions[name] = packed.unpack(refs, values)
        return Agent(
            self.selected,
            self.generation,
            MappingProxyType(self.tips),
            MappingProxyType(revisions),
            MappingProxyType(self.bases),
            self.output_index,
            MappingProxyType(self.forks),
            self.next_branch,
            self.source,
        )


class State(_Frozen):
    """Shared projection codec. Also persisted in authoritative v1 baselines."""

    objects: tuple[Ref, ...]
    agents: dict[Id, _Agent]
    attempts: tuple[AttemptObserved, ...]
    children: dict[FileId, ChildObserved]
    inbox: tuple[Parked, ...]
    consumed: tuple[Id, ...]
    title: str | None = Field(max_length=4096)
    profile: Ref | None = None
    operations: dict[Id, tuple[Digest, PositiveInt]]

    @classmethod
    def pack(
        cls, view: Projection, refs: tuple[Ref, ...], *, interrupt: Event | None = None
    ) -> State:
        # Look up the digest, not entire models for repeated historical references.
        index = {ref.digest: i for i, ref in enumerate(refs)}
        return cls(
            objects=refs,
            agents={k: _Agent.pack(v, index, interrupt) for k, v in view.agents.items()},
            attempts=tuple(view.attempts.values()),
            children=view.children.copy(),
            inbox=tuple(view.inbox.values()),
            consumed=tuple(sorted(view.consumed)),
            title=view.title,
            profile=view.profile,
            operations={k: (digest.hex(), seq) for k, (digest, seq) in view._operations.items()},
        )

    def projection(self, instance: str, sequence: int) -> Projection:
        return Projection(
            instance=instance,
            sequence=sequence,
            agents=MappingProxyType({k: v.unpack(self.objects) for k, v in self.agents.items()}),
            children=MappingProxyType(self.children),
            attempts=MappingProxyType({v.attempt: v for v in self.attempts}),
            inbox=MappingProxyType({v.delivery: v for v in self.inbox}),
            consumed=frozenset(self.consumed),
            title=self.title,
            profile=self.profile,
            _operations=MappingProxyType(
                {k: (bytes.fromhex(digest), seq) for k, (digest, seq) in self.operations.items()}
            ),
        )


class _Image(_Frozen):
    format_version: int
    projector_version: int
    manifest: wire.Manifest
    chain: tuple[wire.Tip, ...]
    state: State


def encode_body(snapshot: Snapshot, interrupt: Event | None = None) -> bytes | None:
    """Pure, bounded preparation. No key access or lease-dependent I/O."""
    baseline = snapshot.manifest.baseline
    total = sum(t.segment.size for t in snapshot.chain) + (baseline.ref.size if baseline else 0)
    if total > _MAX_INPUT:
        return None
    image = _Image(
        format_version=_FORMAT,
        projector_version=_PROJECTOR,
        manifest=snapshot.manifest,
        chain=snapshot.chain,
        # Unlike baselines, caches must cover superseded usage observations too.
        state=State.pack(snapshot.view, tuple(snapshot.reachable), interrupt=interrupt),
    )
    if interrupt is not None and interrupt.is_set():
        return None
    # MAC the exact bytes. Sorting dynamic maps would change iteration order.
    body = image.model_dump_json().encode()
    if len(body) + 32 > MAX_BYTES or (interrupt is not None and interrupt.is_set()):
        return None
    if len(body) >= 64 * 1024:
        compressed = _DEFLATE + zlib.compress(body, level=1)
        if len(compressed) < len(body):
            body = compressed
    return body


def seal(body: bytes) -> bytes:
    return hmac.digest(checkpoint_key("journal", create=True), body, "sha256") + body


def encode(snapshot: Snapshot) -> bytes | None:
    body = encode_body(snapshot)
    return seal(body) if body is not None else None


class Prefix(NamedTuple):
    chain: tuple[wire.Tip, ...]
    objects: tuple[Ref, ...]
    view: Projection


def decode(data: bytes, manifest: wire.Manifest, *, key: bytes | None = None) -> Prefix | None:
    if key is None:
        key = checkpoint_key("journal", create=False)
    tag, body = data[:32], data[32:]
    expected = hmac.digest(key, body, "sha256")
    if not hmac.compare_digest(tag, expected):
        return None
    if body.startswith(_DEFLATE):
        # Authenticate first, then enforce the same limit as the raw image.
        stream = zlib.decompressobj()
        try:
            body = stream.decompress(body[len(_DEFLATE) :], MAX_BYTES)
        except zlib.error:
            return None
        if not stream.eof or stream.unused_data or len(body) + 32 > MAX_BYTES:
            return None
    image = _Image.model_validate_json(body)
    source = image.manifest
    if (
        image.format_version != _FORMAT
        or image.projector_version != _PROJECTOR
        or not source.same_session(manifest)
        or source.baseline != manifest.baseline
        or image.state.profile != source.profile
        or source.tip is None
        or manifest.tip is None
        or not image.chain
        or len(image.chain) != source.depth
        or image.chain[-1] != source.tip
        or source.tip.sequence > manifest.tip.sequence
        # Only a suffix would re-check the latest header timestamp.
        or (source.tip.sequence == manifest.tip.sequence and source != manifest)
    ):
        return None
    # For an older image the caller must still reach this *exact* tip.
    view = image.state.projection(source.instance, source.tip.sequence)
    return Prefix(image.chain, image.state.objects, view)


class Window(NamedTuple):
    messages: tuple[Ref, ...]
    pending: tuple[Id, ...]


class _Active(_Frozen):
    projector: int
    manifest: wire.Manifest
    agents: dict[Id, Window]


def encode_active(snapshot: Snapshot) -> bytes | None:
    """Discovery only. Index selected chunks without copying or decoding messages."""
    windows = {}
    slots = 0
    for name, agent in snapshot.view.agents.items():
        head = agent.head()
        slots += 1 + len(head.root.messages) + len(head.pending)
        if slots > 8192:
            return None
        windows[name] = Window(head.root.messages, head.pending)
    index = _Active(projector=_PROJECTOR, manifest=snapshot.manifest, agents=windows)
    body = index.model_dump_json().encode()
    if len(body) + 32 > MAX_ACTIVE_BYTES:
        return None
    key = checkpoint_key("journal", create=True)
    return hmac.digest(key, b"active-v1:" + body, "sha256") + body


def read_active(folder: local.Directory, manifest: wire.Manifest) -> dict[str, Window] | None:
    """An older tip, even on the same branch, cannot answer a preview query."""
    try:
        data = local.read_file(folder, ACTIVE, MAX_ACTIVE_BYTES)
        key = checkpoint_key("journal", create=False)
        tag, body = data[:32], data[32:]
        if not hmac.compare_digest(tag, hmac.digest(key, b"active-v1:" + body, "sha256")):
            return None
        index = _Active.model_validate_json(body)
        if index.projector == _PROJECTOR and index.manifest == manifest:
            return index.agents
    except (OSError, ValueError, RuntimeError):
        pass
    return None


class Page(_Frozen):
    """Bounded, optional chain index, independent of the size of the projection."""

    version: Literal[1] = 1
    instance: FileId
    offset: NonNegativeInt
    prior: wire.Tip | None
    tips: tuple[wire.Tip, ...]


def page_name(tip: wire.Tip) -> str:
    return tip.commit_id + ".index"


def encode_page(snapshot: Snapshot) -> bytes:
    body = (
        Page(
            instance=snapshot.manifest.instance,
            offset=snapshot.manifest.offset,
            prior=snapshot.chain[-PAGE_COMMITS - 1] if len(snapshot.chain) > PAGE_COMMITS else None,
            tips=snapshot.chain[-PAGE_COMMITS:],
        )
        .model_dump_json()
        .encode()
    )
    # Independent domain from the projection image.
    return hmac.digest(checkpoint_key("journal", create=True), b"index:" + body, "sha256") + body


def read_page(
    folder: local.Directory, manifest: wire.Manifest, tip: wire.Tip, key: bytes
) -> Page | None:
    try:
        data = local.read_file(folder, page_name(tip), MAX_PAGE_BYTES)
        tag, body = data[:32], data[32:]
        expected = hmac.digest(key, b"index:" + body, "sha256")
        if not hmac.compare_digest(tag, expected):
            return None
        page = Page.model_validate_json(body)
        first = tip.sequence - PAGE_COMMITS + 1
        if (
            page.instance != manifest.instance
            or page.offset != manifest.offset
            or len(page.tips) != PAGE_COMMITS
            or page.tips[-1] != tip
            or any(t.sequence != first + i for i, t in enumerate(page.tips))
            or (page.prior is None and first != manifest.offset + 1)
            or (
                page.prior is not None
                and (first <= manifest.offset + 1 or page.prior.sequence != first - 1)
            )
        ):
            return None
        return page
    except (OSError, ValueError, RuntimeError):
        return None
