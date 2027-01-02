"""J1 framing: a small manifest and immutable, reverse-linked JSONL segments.

No filename or clock ordering, permissive JSON decoding, or last-good-prefix
fallback. These digests detect damage; they do not authenticate a session.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import TYPE_CHECKING, Annotated, Literal
from uuid import uuid4

from pydantic import AfterValidator, AwareDatetime, Field, TypeAdapter, field_serializer

from .records import (
    Batch,
    Digest,
    FileId,
    Id,
    Initialized,
    Profiled,
    Record,
    Ref,
    SessionId,
    Titled,
    _canonical,
    _Frozen,
)

if TYPE_CHECKING:
    from pathlib import Path

MAX_MANIFEST = 4096
MAX_SEGMENT = 8 * 1024 * 1024
MAX_OBJECT = 128 * 1024 * 1024

FILE_ID = TypeAdapter(FileId)
SESSION_ID = TypeAdapter(SessionId)
# Generated public IDs, not instance IDs, commit filenames or arbitrary custom names.
GENERATED_SESSION_PATTERN = r"^(?:[0-9a-f]{32}|[0-9]{8}-[0-9]{6}-j[0-9a-f]{16})$"
GENERATED_SESSION_ID = TypeAdapter(Annotated[str, Field(pattern=GENERATED_SESSION_PATTERN)])
_RECORD = TypeAdapter(Record)


def _utc(value: datetime) -> datetime:
    if value.utcoffset() != timedelta(0):
        raise ValueError("expected UTC timestamp")
    return value


type Timestamp = Annotated[AwareDatetime, AfterValidator(_utc)]


class Tip(_Frozen):
    sequence: int = Field(ge=1)
    commit_id: FileId
    segment: Ref
    # Logical tip always identifies one segment. A physical pack replaces the
    # loose file for this tip and covers its 63 immediate predecessors.
    pack: Ref | None = Field(None, exclude_if=lambda v: v is None)


class Baseline(_Frozen):
    sequence: int = Field(ge=2)
    ref: Ref


def workspace_id(workspace: Path) -> str:
    """An explicit routing check, not a credential or permission to load code."""
    return sha256(os.fsencode(workspace.resolve(strict=True))).hexdigest()


class Manifest(_Frozen):
    version: Literal[9]
    session_id: SessionId
    instance: FileId
    created: Timestamp
    updated: Timestamp
    tip: Tip | None
    workspace: Digest | None = Field(None, exclude_if=lambda v: v is None)
    layout: Literal["zstd-64"] | None = Field(None, exclude_if=lambda v: v is None)
    baseline: Baseline | None = Field(None, exclude_if=lambda v: v is None)
    profile: Ref | None = Field(None, exclude_if=lambda v: v is None)
    profile_dirty: bool = Field(False, exclude_if=lambda v: not v)

    def same_session(self, other: Manifest) -> bool:
        return (
            self.session_id == other.session_id
            and self.instance == other.instance
            and self.created == other.created
            and self.workspace == other.workspace
            and self.layout == other.layout
        )

    @property
    def offset(self) -> int:
        """Number of superseded publications, not retained dependencies."""
        return self.baseline.sequence - 1 if self.baseline else 0

    @property
    def depth(self) -> int:
        return self.tip.sequence - self.offset if self.tip else 0

    @classmethod
    def empty(
        cls, session_id: str, *, workspace: Path | None = None, packed: bool = False
    ) -> Manifest:
        if packed:
            from .packing import codec

            codec()  # Refuse unsupported formats before allocating a directory.
        now = datetime.now(UTC)
        return cls(
            version=9,
            session_id=session_id,
            instance=uuid4().hex,
            created=now,
            updated=now,
            tip=None,
            layout="zstd-64" if packed else None,
            workspace=workspace_id(workspace) if workspace is not None else None,
        )

    @classmethod
    def decode(cls, data: bytes, session_id: str) -> Manifest:
        manifest = cls.model_validate_json(data)
        if (
            manifest.session_id != session_id
            or (manifest.baseline is not None and manifest.depth < 1)
            or manifest.encoded() != data
        ):
            raise ValueError("foreign or noncanonical manifest")
        return manifest


class _Cut(_Frozen):
    """One-line retention segment. The prior tip is provenance, never followed."""

    version: Literal[1]
    instance: FileId
    commit_id: FileId
    at: Timestamp
    baseline: Baseline
    prior: Tip

    @field_serializer("at", when_used="json")
    def _timestamp(self, at: datetime) -> str:
        # Fixed width even at a whole second: maintenance dry runs are exact.
        return at.isoformat(timespec="microseconds").replace("+00:00", "Z")


def encode_cut(manifest: Manifest, commit_id: str, ref: Ref) -> tuple[Manifest, bytes]:
    previous = manifest.tip
    if previous is None:
        raise ValueError("cannot retain an empty journal")
    baseline = Baseline(sequence=previous.sequence + 1, ref=ref)
    cut = _Cut(
        version=1,
        instance=manifest.instance,
        commit_id=commit_id,
        at=datetime.now(UTC),
        baseline=baseline,
        prior=previous,
    )
    data = cut.encoded() + b"\n"
    if len(data) > MAX_SEGMENT:
        raise ValueError("oversized retention segment")
    tip = Tip(sequence=baseline.sequence, commit_id=commit_id, segment=Ref.of(data))
    return manifest.model_copy(update={"tip": tip, "updated": cut.at, "baseline": baseline}), data


def decode_cut(manifest: Manifest, tip: Tip, data: bytes) -> Tip:
    cut = _Cut.model_validate_json(data)
    if (
        cut.encoded() + b"\n" != data
        or cut.instance != manifest.instance
        or cut.commit_id != tip.commit_id
        or cut.baseline != manifest.baseline
        or cut.baseline.sequence != tip.sequence
        or cut.prior.sequence != tip.sequence - 1
        or cut.prior.commit_id == tip.commit_id
        or (tip == manifest.tip and cut.at != manifest.updated)
    ):
        raise ValueError("invalid journal retention boundary")
    return cut.prior


class _Header(_Frozen):
    version: Literal[1]
    instance: FileId
    sequence: int = Field(ge=1)
    commit_id: FileId
    previous: Tip | None
    operation: Id
    request_digest: Digest
    at: Timestamp
    count: int = Field(ge=1, le=4096)


def encode(manifest: Manifest, commit_id: str, batch: Batch) -> tuple[Manifest, bytes]:
    lines, fingerprint = _encode_request(batch)
    return _encode(manifest, commit_id, batch, lines, fingerprint)


def _encode_request(batch: Batch) -> tuple[list[bytes], bytes]:
    """Share canonical record bytes and operation identity with live projection."""
    lines = [event.encoded() for event in batch.events]
    return lines, _request_digest(batch, lines)


def _encode(
    manifest: Manifest, commit_id: str, batch: Batch, lines: list[bytes], fingerprint: bytes
) -> tuple[Manifest, bytes]:
    previous = manifest.tip
    header = _Header(
        version=1,
        instance=batch.instance,
        sequence=previous.sequence + 1 if previous else 1,
        commit_id=commit_id,
        previous=previous,
        operation=batch.operation,
        request_digest=fingerprint.hex(),
        at=datetime.now(UTC),
        count=len(batch.events),
    )
    segment = b"\n".join([header.encoded(), *lines, b""])
    if len(segment) > MAX_SEGMENT:
        raise ValueError("oversized journal segment")
    tip = Tip(sequence=header.sequence, commit_id=commit_id, segment=Ref.of(segment))
    profile = next(
        (event.profile for event in reversed(batch.events) if isinstance(event, Profiled)),
        manifest.profile,
    )
    # Low-level journal callers may publish a title or add an agent without
    # refreshing the full host's index. In that case listing must project.
    dirty = (
        profile is not None
        and not any(isinstance(e, Profiled) for e in batch.events)
        and (
            manifest.profile_dirty
            or any(isinstance(e, (Titled, Initialized)) for e in batch.events)
        )
    )
    updated = manifest.model_copy(
        update={"tip": tip, "updated": header.at, "profile": profile, "profile_dirty": dirty}
    )
    return updated, segment


def _request_digest(batch: Batch, lines: list[bytes]) -> bytes:
    # Reproduce Batch.encoded() in sorted key order, reusing the canonical records.
    suffix = _canonical({"instance": batch.instance, "operation": batch.operation})
    digest = sha256(b'{"events":[')
    digest.update(b",".join(lines))
    digest.update(b"],")
    digest.update(suffix[1:])  # The opening brace was supplied before "events".
    return digest.digest()


def _framed(manifest: Manifest, tip: Tip, data: bytes) -> tuple[_Header, bytes]:
    first, _, body = data.partition(b"\n")
    header = _Header.model_validate_json(first)
    previous = header.previous
    if (
        header.encoded() != first
        or header.instance != manifest.instance
        or header.commit_id != tip.commit_id
        or header.sequence != tip.sequence
        or (tip == manifest.tip and header.at != manifest.updated)
        or (previous.sequence if previous else 0) != tip.sequence - 1
        or body.count(b"\n") != header.count
        or not body.endswith(b"\n")
    ):
        raise ValueError("invalid journal header or segment framing")
    return header, body


def previous(manifest: Manifest, tip: Tip, data: bytes) -> Tip | None:
    """Discover the chain without retaining a decoded batch or its payload."""
    return _framed(manifest, tip, data)[0].previous


def decode(manifest: Manifest, tip: Tip, data: bytes) -> tuple[Tip | None, Batch, bytes]:
    """Return the predecessor, validated batch and its independently verified identity."""
    header, body = _framed(manifest, tip, data)
    lines = body[:-1].split(b"\n")
    events = tuple(_RECORD.validate_json(line) for line in lines)
    if any(event.encoded() != line for event, line in zip(events, lines, strict=True)):
        raise ValueError("noncanonical journal record")
    batch = Batch(instance=header.instance, operation=header.operation, events=events)
    fingerprint = _request_digest(batch, lines)
    if fingerprint.hex() != header.request_digest:
        raise ValueError("operation digest mismatch")
    return header.previous, batch, fingerprint
