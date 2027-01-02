"""Inert v4–8 checkpoint codecs shared by private copies and locked imports."""

from __future__ import annotations

import json
import math
import os
import stat
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

from pydantic import BaseModel

from fast_agent.mcp.prompt_serialization import _SERIALIZED_MESSAGES_ADAPTER, unique_json_object
from fast_agent.ptc import store as ptc
from fast_agent.ptc.catalog import PtcNameLedger
from fast_agent.ptc.session_helpers import HelperCheckpoint
from fast_agent.ptc.store import MAX_STORE_BYTES, SandboxStore
from fast_agent.ptc.transcript import restore_session_transcript
from fast_agent.session.snapshot import UtcDatetime, _ptc_store_filename, load_session_snapshot

from .messages import pending_calls
from .sandbox import _object, validated_value

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.ptc.catalog import PtcBindings
    from fast_agent.session.ptc_checkpoint import HelperScope
    from fast_agent.session.snapshot import SessionSnapshot

_MAX_SNAPSHOT = 16 * 1024 * 1024
_MAX_HISTORY = 256 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Baseline:
    agent: str
    version: int
    messages: list[PromptMessageExtended]
    store: SandboxStore | None
    bindings: PtcBindings | None
    stripped: bool
    # Only a locked import can supply independently verified archives.
    archives: tuple[list[PromptMessageExtended], ...] = ()
    visible_only: bool = False


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _finite(number: str) -> float:
    value = float(number)
    if not math.isfinite(value):
        raise ValueError("non-finite legacy JSON number")
    return value


def _document(data: bytes) -> dict[str, object]:
    document = json.loads(
        data.decode(),
        object_pairs_hook=unique_json_object,
        parse_constant=_finite,
        parse_float=_finite,
    )
    if not isinstance(document, dict):
        raise ValueError("expected legacy JSON object")
    return document


def _history(data: bytes) -> list[PromptMessageExtended]:
    # Check ambiguous JSON before using the writer's typed codec. The general
    # prompt reader also accepts basic MCP blocks, merging or skipping rows.
    _document(data)
    payload = _SERIALIZED_MESSAGES_ADAPTER.validate_json(data, strict=True, extra="forbid")
    messages = payload["messages"]
    if any("content" not in message.model_fields_set for message in messages):
        raise ValueError("missing legacy message content")
    # Unlike a live reply, a snapshot with an ambiguous trailing batch
    # has no dispatch record to tell whether it was already executed.
    pending = pending_calls(messages)
    if messages and messages[-1].tool_calls and not pending:
        raise ValueError("ambiguous trailing legacy tool request")
    restore_session_transcript(messages, payload.get("metadata"))
    return messages


def _store(
    data: bytes, *, data_only: bool, original: HelperScope | None, ledger: PtcNameLedger
) -> tuple[SandboxStore, bool]:
    document = _document(data)
    has_registry = "functions" in document or "functions_mac" in document
    stripped = has_registry and data_only is True
    functions = None
    if has_registry and not stripped:
        if original is None:
            raise ValueError("copied session helpers cannot be imported; specify data_only=True")
        try:
            functions = original.verify(document)
        except (KeyError, OSError, ValueError, RuntimeError) as exc:
            raise ValueError("unverified session helpers; specify data_only=True to omit") from exc
    # Neither copied nor stripped code ever reaches the registry parser.
    document.pop("functions", None)
    document.pop("functions_mac", None)
    if document.keys() - {"version", "values", "auto_keys", "last_output_index", "helper_index"}:
        raise ValueError("unknown legacy sandbox field")
    store = SandboxStore()
    store.restore_values(document)
    # Older stores lacked the counter; restore_values infers it from the keys.
    last = document.get("last_output_index", store._last_output_index)
    if (
        type(document["version"]) is not int
        or type(last) is not int
        or last != store._last_output_index
        or len(store._auto_keys) > ptc.AUTO_RETAINED_MAX_ENTRIES
        or document.get("auto_keys", []) != sorted(store._auto_keys)
        or document.get("helper_index", {}) != store.helpers.checkpoint()
        or store._size > MAX_STORE_BYTES
        or "" in store._values
    ):
        raise ValueError("invalid legacy sandbox data")
    # The next retained output must itself be a loadable store key.
    ptc._check_key(f"{ptc.AUTO_RETAINED_PREFIX}{last + 1}")
    for key, value in store._values.items():
        ptc._check_key(key)
        if key in store._auto_keys:
            number = ptc._auto_retained_index(key)
            if (
                not number
                or key != f"{ptc.AUTO_RETAINED_PREFIX}{number}"
                or value.size > ptc.AUTO_RETAINED_MAX_BYTES
            ):
                raise ValueError("invalid legacy sandbox output handle")
        # Raw restore packs tagged JSON without decoding it. Require the same
        # validation that reopening a published v9 root will perform.
        validated_value(_object("value", value.encoded))
    if functions is not None:
        # Parse and validate pins before the destination can sign anything.
        # This new store has no runtime callbacks or literal provenance.
        try:
            HelperCheckpoint.model_validate_json(functions).rebuild(store.helpers, ledger)
        except ValueError:
            # Validation diagnostics can contain the private definition itself.
            raise ValueError("invalid session helpers; specify data_only=True to omit") from None
        store.restore_verified_functions(functions)
    return store, stripped


def read_baseline(directory: Path, agent: str, *, data_only: bool = False) -> Baseline:
    """Read one named agent from a trusted private copy, never a live session.

    A v4–8 save has no atomic generation covering all three files. Check for
    changes throughout this read, not for consistency of the original copy.
    """
    with _checkpoint(directory) as source:
        return source.select(agent, data_only=data_only)


@dataclass(frozen=True, slots=True)
class _Checkpoint:
    snapshot: SessionSnapshot
    version: int
    read: Callable[[str, int], bytes]

    def select(
        self, agent: str, *, data_only: bool, original: HelperScope | None = None
    ) -> Baseline:
        selected = self.snapshot.continuation.agents.get(agent)
        if not agent.strip() or selected is None:
            raise ValueError("unknown legacy agent")

        # Both writers use the same sanitized agent component. Open only
        # derived names, never an arbitrary path or a fallback from metadata.
        checkpoint = _ptc_store_filename(agent)
        history = "history_" + checkpoint.removeprefix("ptc_store_")

        def key(filename: str) -> str:
            return filename.casefold() if os.name == "nt" else filename

        if (
            key(history).endswith("_previous.json")
            or selected.history_file != history
            or selected.ptc_store_file not in (None, checkpoint)
        ):
            # An agent ending in _previous can share its only "current" file
            # with a sibling's rotated backup, even if that sibling is now gone.
            raise ValueError("unexpected legacy agent filename")
        if any(
            key(_ptc_store_filename(other)) == key(checkpoint)
            or key(sibling.history_file or "") == key(history)
            or key(sibling.ptc_store_file or "") == key(checkpoint)
            for other, sibling in self.snapshot.continuation.agents.items()
            if other != agent
        ):
            raise ValueError("ambiguous legacy agent filenames")
        bindings = selected.ptc_bindings
        ledger = PtcNameLedger()
        if bindings is not None:
            ledger.restore(bindings)
        messages = _history(self.read(history, _MAX_HISTORY))
        store, stripped = None, False
        if selected.ptc_store_file is not None:
            store, stripped = _store(
                self.read(checkpoint, 2 * MAX_STORE_BYTES),
                data_only=data_only,
                original=original,
                ledger=ledger,
            )
        if bindings is not None and ledger.helper_names.intersection(bindings.functions):
            raise ValueError("conflicting legacy sandbox reservations")
        return Baseline(agent, self.version, messages, store, bindings, stripped)


def _read_file(fd: int, limit: int) -> tuple[bytes, tuple[int, ...]]:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
        raise ValueError("invalid legacy file type, link count or size")
    with os.fdopen(fd, "rb", closefd=False) as stream:
        data = stream.read(info.st_size + 1)
    if len(data) != info.st_size:
        raise ValueError("legacy file changed while reading")
    return data, _stamp(info)


class EarlySnapshot(BaseModel):
    """The only fields used from pre-v4 sessions. They are not importable."""

    session_id: str
    last_activity: UtcDatetime


def _snapshot_document(read: Callable[[str, int], bytes]) -> tuple[dict[str, object], int]:
    document = _document(read("session.json", _MAX_SNAPSHOT))
    version = document.get("schema_version")
    if type(version) is not int or not 1 <= version <= 8:
        raise ValueError("unsupported legacy snapshot version")
    return document, version


@contextmanager
def checkpoint_metadata(directory: Path) -> Generator[SessionSnapshot | EarlySnapshot]:
    """Read just session.json under the same file checks as a full import."""
    with _reader(directory) as read:
        document, version = _snapshot_document(read)
        if version < 4:
            yield EarlySnapshot.model_validate(document)
        else:
            yield load_session_snapshot(document)


@contextmanager
def _checkpoint(
    directory: Path,
    *,
    expected: os.stat_result | None = None,
    observed: dict[str, str] | None = None,
) -> Generator[_Checkpoint]:
    with _reader(directory, expected=expected) as reader:

        def read(name: str, limit: int) -> bytes:
            data = reader(name, limit)
            if observed is not None:
                observed[name] = sha256(data).hexdigest()
            return data

        document, version = _snapshot_document(read)
        if version < 4:
            raise ValueError("unsupported legacy snapshot version")
        yield _Checkpoint(load_session_snapshot(document), version, read)


@contextmanager
def _reader(
    directory: Path, *, expected: os.stat_result | None = None
) -> Generator[Callable[[str, int], bytes]]:
    """Pin a folder and recheck every file read, including any linked archives."""

    if sys.platform == "win32":
        from . import _windows_legacy

        with _windows_legacy.reader(directory, expected) as reader:
            yield reader
        return
    if os.name != "posix":
        raise NotImplementedError("legacy import requires local journal storage")
    folder = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    seen: dict[str, tuple[int, ...]] = {}

    def read(name: str, limit: int) -> bytes:
        if name in seen or "/" in name or "\\" in name or name in ("", ".", ".."):
            raise ValueError("invalid or repeated legacy filename")
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
        try:
            data, seen[name] = _read_file(fd, limit)
            return data
        finally:
            os.close(fd)

    try:
        info = os.fstat(folder)
        if expected is not None and not os.path.samestat(expected, info):
            raise ValueError("legacy session directory changed during lock acquisition")
        folder_stamp = _stamp(info)
        yield read
        for name, stamp in seen.items():
            if _stamp(os.stat(name, dir_fd=folder, follow_symlinks=False)) != stamp:
                raise ValueError("legacy snapshot changed during import")
        if _stamp(directory.lstat()) != folder_stamp:
            raise ValueError("legacy directory changed during import")
    finally:
        os.close(folder)
