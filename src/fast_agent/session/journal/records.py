"""Immutable inputs to the journal fold. No runtime handles or executable payloads."""

from __future__ import annotations

import json
import re
from hashlib import sha256
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import unquote_plus
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fast_agent.llm.compaction_support import CompactAt, parse_context_window

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Self


type Id = Annotated[str, Field(min_length=1, max_length=256)]
type Digest = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]
type FileId = Annotated[str, Field(pattern="^[0-9a-f]{32}$")]
# The application also issues human-readable IDs and accepts caller-chosen IDs.
# Never use these as commit IDs, instance IDs or digest filenames.
type SessionId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,199}$")]


def _canonical(value: object) -> bytes:
    """Canonical UTF-8. The v1 vocabulary has no floats or dynamic maps."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


class _Frozen(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    def encoded(self) -> bytes:
        return _canonical(self.model_dump(mode="json"))


class Ref(_Frozen):
    """A session-private, content-addressed object. Its slot determines its codec."""

    digest: Digest
    size: int = Field(ge=0)

    @classmethod
    def of(cls, data: bytes) -> Self:
        return cls(digest=sha256(data).hexdigest(), size=len(data))

    def matches(self, data: bytes) -> bool:
        # Recovery already has the validated ref. Don't construct and validate
        # a second Pydantic object for every file on the read path.
        return len(data) == self.size and sha256(data).hexdigest() == self.digest


class Value(_Frozen):
    key: Id
    data: Ref
    automatic: bool = False


class Root(_Frozen):
    """Complete conversation by reference, not a delta against the prior save.

    Messages (or chunks) and stored values retain order. A registry reference is
    opaque: a digest alone *never* authorizes installing functions.
    """

    messages: tuple[Ref, ...] = ()
    values: tuple[Value, ...] = ()
    output_index: int = Field(0, ge=0)
    helper_index: Ref | None = None
    registry: Ref | Literal["unavailable"] | None = None
    bindings: Ref | None = None
    archives: tuple[Ref, ...] = ()

    @model_validator(mode="after")
    def unique_keys(self) -> Self:
        if len({v.key for v in self.values}) != len(self.values):
            raise ValueError("duplicate stored key")
        return self

    def references(self) -> Iterator[Ref]:
        yield from self.messages
        yield from self.archives
        for value in self.values:
            yield value.data
        for item in (self.helper_index, self.registry, self.bindings):
            if isinstance(item, Ref):
                yield item


class Cursor(_Frozen):
    """Selection token captured before starting work or displaying a picker."""

    instance: Id
    agent: Id
    branch: Id
    tip: Id
    generation: int = Field(ge=1)


class Origin(_Frozen):
    """Captured before dispatch, including on a branch with no new revisions."""

    instance: Id
    agent: Id
    branch: Id
    revision: Id
    action: Id

    @classmethod
    def at(cls, cursor: Cursor, action: str) -> Self:
        return cls(
            instance=cursor.instance,
            agent=cursor.agent,
            branch=cursor.branch,
            revision=cursor.tip,
            action=action,
        )


# One model or alias, including provider/model and :backend syntax. Never resolve
# overlays or expand configuration references when reading a journal.
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*(?:[./:][A-Za-z0-9][A-Za-z0-9_-]*)*")
_OPTION = re.compile(
    r"reasoning=(?:auto|none|minimal|low|medium|high|xhigh|max|persistent|on|off|[0-9]{1,7})"
    r"|service_tier=(?:fast|flex|ultrafast)|verbosity=(?:low|medium|high)"
)


# Keep numeric startup hints small and validate their decoded values exactly
# as the runtime does. Never resolve a model (or its config) to check a hint.
_HINT_VALUE = re.compile(r"[0-9A-Za-z_.%+-]{1,32}")


def _safe_option(part: str) -> bool:
    if _OPTION.fullmatch(part):
        return True
    key, _, raw = part.partition("=")
    if key not in ("context_window", "compact_at") or not _HINT_VALUE.fullmatch(raw):
        return False
    value = unquote_plus(raw)
    if key == "context_window":
        return parse_context_window(value) is not None
    try:
        CompactAt.parse(value)
    except ValueError:
        return False
    return True


class SnapshotBootstrap(_Frozen):
    """Startup hints for the ordinary host only, never a runtime configuration."""

    provider: str | None = Field(
        None, pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$", exclude_if=lambda v: v is None
    )
    model: str | None = Field(None, max_length=2048, exclude_if=lambda v: v is None)
    model_spec: str | None = Field(None, max_length=2048, exclude_if=lambda v: v is None)
    ptc_enabled: bool | None = Field(None, exclude_if=lambda v: v is None)

    @field_validator("model", "model_spec")
    @classmethod
    def single_route(cls, value: str | None) -> str | None:
        if value is None:
            return None
        name, _, query = value.partition("?")
        if len(name) > 256 or not _MODEL.fullmatch(name):
            raise ValueError("expected a single model selector")
        # Keep only complete, known key/value pairs, not credentials, tool
        # switches or arbitrary values smuggled under an allowed key.
        options = "&".join(part for part in query.split("&") if _safe_option(part))
        return f"{name}?{options}" if options else name


class SnapshotSource(_Frozen):
    """An observed pre-journal baseline; earlier roots and spend may be missing."""

    version: int = Field(ge=4, le=8)
    stripped_helpers: bool
    visible_only: bool = Field(False, exclude_if=lambda v: not v)
    session_id: Id | None = Field(None, exclude_if=lambda v: v is None)
    bootstrap: SnapshotBootstrap | None = Field(None, exclude_if=lambda v: v is None)


class Initialized(_Frozen):
    kind: Literal["agent.initialized"] = "agent.initialized"
    agent: Id
    revision: Id
    root: Root
    source: Cursor | SnapshotSource | None = Field(None, exclude_if=lambda v: v is None)
    interrupted: bool = Field(False, exclude_if=lambda v: not v)
    pending: tuple[Id, ...] = Field((), max_length=64, exclude_if=lambda v: not v)


type Cause = Literal[
    "prompt",
    "wake",
    "activity",
    "checkpoint",
    "completed",
    "failed",
    "cancelled",
    "compact",
    "edit",
    "reseal",
]


class Receipt(_Frozen):
    """A tool action is identified by (agent, request revision, provider call ID)."""

    call: Id
    outcome: Literal["completed", "error", "unknown", "skipped"]
    order: int | None = Field(None, ge=1, le=64, exclude_if=lambda v: v is None)


class Revised(_Frozen):
    kind: Literal["revision.committed"] = "revision.committed"
    cursor: Cursor
    revision: Id
    cause: Cause
    turn: Id | None
    root: Root
    deliveries: tuple[Id, ...] = ()
    # Record dispatch intent with the request root, then settle *all* calls
    # with the resulting state. Never append divorced execution receipts.
    pending: tuple[Id, ...] = Field((), max_length=64, exclude_if=lambda v: not v)
    receipts: tuple[Receipt, ...] = Field((), max_length=64, exclude_if=lambda v: not v)


class Rewind(_Frozen):
    """Create and select an alternative atomically, even with no follow-up input."""

    kind: Literal["branch.rewound"] = "branch.rewound"
    cursor: Cursor
    before: Id  # Stable typed turn ID, never a visible row number.
    branch: Id
    base: Id


class BranchStarted(_Frozen):
    """A fresh transcript baseline, not a rewind into another sandbox."""

    kind: Literal["branch.started"] = "branch.started"
    cursor: Cursor
    branch: Id
    revision: Id
    messages: tuple[Ref, ...]


class BranchSelected(_Frozen):
    kind: Literal["branch.selected"] = "branch.selected"
    cursor: Cursor
    branch: Id
    tip: Id


class ChildObserved(_Frozen):
    """Last collected prefix of a child, rooted at its original launch."""

    kind: Literal["child.observed"] = "child.observed"
    origin: Origin
    session_id: FileId
    instance: FileId
    through_seq: int = Field(ge=1)
    segment: Digest


class ChildAttempt(_Frozen):
    session_id: FileId
    attempt: Id

    def key(self, instance: str) -> str:
        return "child:" + sha256(_canonical([instance, self.attempt])).hexdigest()


class AttemptObserved(_Frozen):
    kind: Literal["attempt.observed"] = "attempt.observed"
    origin: Origin
    attempt: Id
    observation: int = Field(ge=1)
    usage: Ref | None = None  # Unknown, not zero; a later observation may fill it.
    child: ChildAttempt | None = Field(None, exclude_if=lambda v: v is None)


class Parked(_Frozen):
    kind: Literal["inbox.parked"] = "inbox.parked"
    origin: Origin
    delivery: Id
    message: Ref


class Profiled(_Frozen):
    """Application metadata for the full host; never a source of history or tools."""

    kind: Literal["session.profiled"] = "session.profiled"
    profile: Ref


class Titled(_Frozen):
    kind: Literal["session.titled"] = "session.titled"
    title: str | None = Field(max_length=4096)


type Record = Annotated[
    Initialized
    | Revised
    | Rewind
    | BranchSelected
    | BranchStarted
    | ChildObserved
    | AttemptObserved
    | Parked
    | Profiled
    | Titled,
    Field(discriminator="kind"),
]


class Batch(_Frozen):
    """One atomic operation. Retries must reuse its identity and contents."""

    instance: Id
    operation: Id = Field(default_factory=lambda: uuid4().hex)
    events: tuple[Record, ...] = Field(min_length=1)

    def fingerprint(self) -> bytes:
        return sha256(self.encoded()).digest()

    def references(self) -> Iterator[Ref]:
        for event in self.events:
            if isinstance(event, (Initialized, Revised)):
                yield from event.root.references()
            elif isinstance(event, BranchStarted):
                yield from event.messages
            elif isinstance(event, Profiled):
                yield event.profile
            elif isinstance(event, Parked):
                yield event.message
            elif isinstance(event, AttemptObserved) and event.usage is not None:
                yield event.usage
