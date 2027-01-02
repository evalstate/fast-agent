"""Versioned, inert transcript chunks. No prompt loading or usage rehydration."""

from __future__ import annotations

from collections import OrderedDict
from hashlib import sha256
from itertools import zip_longest
from threading import Lock
from typing import TYPE_CHECKING, Annotated, Literal, NamedTuple, NotRequired, TypedDict

from mcp_types import CallToolResult
from pydantic import Field, JsonValue, TypeAdapter

from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.tool_result_metadata import (
    ProcessPreviewResult,
    tool_result_metadata_for_comparison,
)
from fast_agent.ptc.transcript import (
    SandboxResult,
    restore_session_transcript,
    session_transcript_metadata,
)
from fast_agent.types import LlmStopReason

from . import wire
from .records import Id, Ref

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence


_MAX_MESSAGES = 8
_TARGET_BYTES = 512 * 1024
_MAX_CHECKS = 512


class _Chunk(TypedDict):
    version: Literal[1]
    messages: Annotated[list[PromptMessageExtended], Field(min_length=1, max_length=_MAX_MESSAGES)]
    metadata: NotRequired[dict[str, JsonValue]]


_CHUNK = TypeAdapter(_Chunk)
_PENDING = TypeAdapter(Annotated[tuple[Id, ...], Field(max_length=64)])


def pending_calls(messages: Sequence[PromptMessageExtended]) -> tuple[str, ...]:
    """A trailing request must be safe to close by explicit interruption repair."""
    if not messages:
        return ()
    last = messages[-1]
    # A terminal (including cancelled) response may carry partial calls.
    # ToolRunner dispatches only on TOOL_USE, so do not synthesize results
    # for calls the provider didn't ask the runner to execute.
    if last.stop_reason != LlmStopReason.TOOL_USE:
        return ()
    if (
        last.role != "assistant"
        or not last.tool_calls
        or last.tool_results
        or any(
            not key.strip() or not call.params.name.strip() for key, call in last.tool_calls.items()
        )
    ):
        raise ValueError("invalid pending tool request")
    return _PENDING.validate_python(tuple(last.tool_calls), strict=True)


def _stored_result(result: CallToolResult) -> CallToolResult:
    # Never restore an in-process budgeting exemption. A sandbox error with no
    # private display state is also an ordinary MCP result, as in v8.
    if type(result) is ProcessPreviewResult or (
        type(result) is SandboxResult and not result.transcript and not result.section_lengths
    ):
        result = CallToolResult.model_validate(dict(result), strict=True)
    metadata = tool_result_metadata_for_comparison(result)
    return result if metadata is result.meta else result.model_copy(update={"meta": metadata})


def _stored_message(message: PromptMessageExtended) -> PromptMessageExtended:
    # model_copy(update=...) can add fields ignored by both dumping and equality.
    if not isinstance(message, PromptMessageExtended) or not message.model_fields_set.issubset(
        PromptMessageExtended.model_fields
    ):
        raise ValueError("invalid extended journal message")
    if message.channels:
        # Channel blocks may be tuples; JSON arrays always load as lists.
        channels = {k: list(v) if isinstance(v, tuple) else v for k, v in message.channels.items()}
        message = message.model_copy(update={"channels": channels})
    if results := message.tool_results:
        stored = {
            key: normalized
            for key, result in results.items()
            if (normalized := _stored_result(result)) is not result
        }
        if stored or type(results) is not dict:
            message = message.model_copy(update={"tool_results": {**results, **stored}})
    return message


def _dump(messages: list[PromptMessageExtended]) -> bytes:
    # Keep sandbox child output outside the model-facing messages. Metadata
    # indices are chunk-local: a provider may reuse the same tool call ID.
    chunk = _Chunk(version=1, messages=messages)
    if metadata := session_transcript_metadata(messages):
        chunk["metadata"] = metadata
    return _CHUNK.dump_json(chunk, by_alias=True, warnings="error")


def _load(data: bytes) -> list[PromptMessageExtended]:
    chunk = _CHUNK.validate_json(data, strict=True)
    messages = chunk["messages"]
    if "metadata" in chunk:
        restore_session_transcript(messages, chunk["metadata"])
    return messages


class Stamp(NamedTuple):
    """Chunk identities and boundaries, independent of the comparison cache."""

    refs: tuple[Ref, ...] = ()
    counts: tuple[int, ...] = ()


class _Checked:
    def __init__(self, ref: Ref, messages: list[PromptMessageExtended]) -> None:
        self.messages = messages
        self.has_sandbox = any(
            isinstance(result, SandboxResult)
            for message in messages
            for result in (message.tool_results or {}).values()
        )
        # Compare individual canonical records across chunk boundaries. Model
        # equality alone treats distinct JSON values (true, 1, 1.0) as equal.
        self.digests = (
            (ref.digest,)
            if len(messages) == 1
            else tuple(sha256(_dump([message])).hexdigest() for message in messages)
        )

    def checked_dump(self, ref: Ref, group: Sequence[PromptMessageExtended]) -> bytes | None:
        batch = [_stored_message(message) for message in group]
        # Reject lossy mutations and avoid bulk serialization of enlarged
        # inputs. The digest still distinguishes JSON values that compare equal.
        if self.messages != batch:
            return None
        data = _dump(batch)
        return data if ref.matches(data) else None


class MessageChecks:
    """Private, bounded comparisons for one writer. Never a source of restored state.

    A digest alone is insufficient: e.g. a nested NaN serializes like null. Always
    compare the live normalized input to the *decoded* chunk, never to an alias
    of the live objects. Only these detached comparison copies may be reused.
    """

    def __init__(self) -> None:
        self._chunks: OrderedDict[Ref, _Checked] = OrderedDict()
        self._size = 0
        self._packing = Stamp()
        self._lock = Lock()  # capture and the previous save's worker can overlap

    def _get(self, ref: Ref) -> _Checked | None:
        with self._lock:
            chunk = self._chunks.get(ref)
            if chunk is not None:
                self._chunks.move_to_end(ref)
            return chunk

    def _keep(self, ref: Ref, messages: list[PromptMessageExtended]) -> _Checked:
        chunk = _Checked(ref, messages)
        if ref.size > _TARGET_BYTES:
            return chunk
        with self._lock:
            if ref not in self._chunks:
                self._chunks[ref] = chunk
                self._size += ref.size
                while self._size > 4 * 1024 * 1024 or len(self._chunks) > _MAX_CHECKS:
                    old, _ = self._chunks.popitem(last=False)
                    self._size -= old.size
        return chunk

    def scan(self) -> dict[Ref, _Checked]:
        # A sequential scan slightly larger than the cache must not evict
        # every useful suffix entry before reaching it. Pin references only
        # for this synchronous pass, not the lifetime of the turn.
        with self._lock:
            return dict(self._chunks)

    def capture(
        self, history: Sequence[PromptMessageExtended], put: Callable[[bytes], Ref] = Ref.of
    ) -> Stamp:
        # Reuse packing, not live messages or their identities. For an ordinary
        # full chunk, matching decoded messages and canonical bytes also proves
        # each message has the same encoding and size as before. Partial chunks
        # can grow, and sandbox display metadata depends on chunk boundaries,
        # so resume the usual per-message sizing at either of those.
        hint = self._packing
        refs: list[Ref] = []
        offset = 0
        for ref, width in zip(hint.refs, hint.counts, strict=True):
            if width != _MAX_MESSAGES or offset + width > len(history):
                break
            chunk = self._get(ref)
            if chunk is None or chunk.has_sandbox:
                break
            data = chunk.checked_dump(ref, history[offset : offset + width])
            if data is None:
                break
            refs.append(put(data))
            offset += width
        tail = _encode(history[offset:] if offset else history, put, self)
        return self._remember_packing(
            Stamp(tuple(refs) + tail.refs, (_MAX_MESSAGES,) * len(refs) + tail.counts)
        )

    def _remember_packing(self, stamp: Stamp) -> Stamp:
        self._packing = Stamp(stamp.refs[:_MAX_CHECKS], stamp.counts[:_MAX_CHECKS])
        return stamp

    def matches(self, stamp: Stamp, history: Sequence[PromptMessageExtended]) -> bool:
        """Verify one chunk at a time, including on a partial cache miss."""
        offset = 0
        for ref, width in zip(stamp.refs, stamp.counts, strict=True):
            group = history[offset : offset + width]
            offset += width
            chunk = self._get(ref)
            if chunk is None:
                # Size even an edited group before combining it. Don't displace
                # the still-useful suffix during a probe of a large history.
                if encode_messages(group, Ref.of) != (ref,):
                    return False
                continue
            if chunk.checked_dump(ref, group) is None:
                return False
        return offset == len(history)

    def extend(self, stamp: Stamp, length: int, history: Sequence[PromptMessageExtended]) -> Stamp:
        """Immediately after a prefix match, only the last partial chunk can grow."""
        end = len(stamp.refs)
        if end and stamp.counts[-1] < _MAX_MESSAGES and stamp.refs[-1].size <= _TARGET_BYTES:
            length -= stamp.counts[-1]
            end -= 1
        tail = _encode(history[length:], Ref.of, self)
        return self._remember_packing(
            Stamp(stamp.refs[:end] + tail.refs, stamp.counts[:end] + tail.counts)
        )

    def same(
        self,
        left: Sequence[Ref],
        read: Callable[[Ref], bytes],
        right: Sequence[Ref],
        staged: Callable[[Ref], bytes],
    ) -> bool:
        """Compare a runner's incremental chunks with a differently packed save."""

        known = self.scan()

        def unpack(refs: Sequence[Ref], load: Callable[[Ref], bytes]) -> Iterator[str]:
            for ref in refs:
                chunk = (
                    known.get(ref)
                    or self._get(ref)
                    or self._keep(ref, decode_messages((ref,), load))
                )
                yield from chunk.digests

        return all(a == b for a, b in zip_longest(unpack(left, read), unpack(right, staged)))


def encode_messages(
    messages: Sequence[PromptMessageExtended], put: Callable[[bytes], Ref]
) -> tuple[Ref, ...]:
    return _encode(messages, put, None).refs


def _encode(
    messages: Sequence[PromptMessageExtended],
    put: Callable[[bytes], Ref],
    checks: MessageChecks | None,
) -> Stamp:
    """Greedily pack ordered messages so appends only change an unfinished tail."""

    known = checks.scan() if checks is not None and len(messages) > _MAX_MESSAGES else {}

    def save() -> Ref:
        counts.append(len(batch))
        data = first if len(batch) == 1 else _dump(batch)
        # Reject lossy conversions in untyped MCP arguments/results (e.g.
        # NaN to null, bytes to text) and silently dropped private state.
        if checks is not None:
            # Only detached staging or Ref.of; nothing is published on failure.
            ref = put(data)
            chunk = known.pop(ref, None) or checks._get(ref) or checks._keep(ref, _load(data))
            if chunk.messages != batch:
                raise ValueError("journal message is not losslessly JSON serializable")
            return ref
        if _load(data) != batch:
            raise ValueError("journal message is not losslessly JSON serializable")
        return put(data)

    counts: list[int] = []
    refs: list[Ref] = []
    batch: list[PromptMessageExtended] = []
    limit = min(_TARGET_BYTES, wire.MAX_OBJECT)
    size = 0
    first = b""
    for original in messages:
        message = _stored_message(original)
        # Bound even transient buffers. A single tool result can be as large
        # as MAX_OBJECT, and private metadata is indexed within its chunk.
        data = _dump([message])
        if len(data) > wire.MAX_OBJECT:
            raise ValueError("oversized journal message")
        if batch and (len(batch) == _MAX_MESSAGES or size + len(data) > limit):
            refs.append(save())
            batch = []
            size = 0
        if not batch:
            first = data
        batch.append(message)
        size += len(data)
    if batch:
        refs.append(save())
    return Stamp(tuple(refs), tuple(counts))


def decode_messages(
    refs: Sequence[Ref],
    read: Callable[[Ref], bytes],
    *,
    expected_pending: tuple[str, ...] | None = None,
) -> list[PromptMessageExtended]:
    """Read verified objects in root order; never skip or reinterpret a bad message."""
    messages: list[PromptMessageExtended] = []
    for ref in refs:
        data = read(ref)
        if not isinstance(data, bytes) or len(data) > wire.MAX_OBJECT:
            raise ValueError("invalid journal message object")
        chunk = _load(data)
        if len(chunk) > 1 and len(data) > _TARGET_BYTES:
            raise ValueError("oversized journal message chunk")
        # Detect duplicate keys, ignored fields and damaged display metadata.
        # Keep insertion order: in particular tool call/result IDs must not sort.
        if _dump(chunk) != data:
            raise ValueError("noncanonical journal message chunk")
        messages.extend(chunk)
    if expected_pending is not None and pending_calls(messages) != expected_pending:
        raise ValueError("pending tool batch does not match the request")
    return messages
