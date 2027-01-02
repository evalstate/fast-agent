"""Values sandbox code keeps between ``exec_sandbox`` runs.

Every run starts in a fresh Monty sandbox, so ``store``/``load`` are how a run hands values to
later ones. Values live host-side as tagged JSON: that bounds their size exactly, isolates them
from later mutation, and makes the store a plain document the session can persist and restore.
"""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Awaitable, Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fast_agent.ptc.helper_history import HelperCell, HelperHistory

if TYPE_CHECKING:
    from collections.abc import Generator

    from fast_agent.ptc.stored_exec import HelperDeclaration

STORE_FUNCTION_NAMES = frozenset({"store", "load", "stored", "forget"})
_STORE_STUBS = """\
async def store(key: str, value: Any) -> None:
    \"\"\"Keep a value for later runs, replacing any value under the same key. {types}\"\"\"
    ...

async def load(key: str, default: Any = ...) -> Any:
    \"\"\"Return a value kept by `store`, or `default`; raises KeyError when it is missing and
    no default is given.\"\"\"
    ...

async def stored() -> dict[str, int]:
    \"\"\"Return the stored keys with the size of each value in bytes.\"\"\"
    ...
"""
BASE_STORE_STUBS = _STORE_STUBS.format(
    types="Supports str, bytes,\n    int, float, bool, None, RuntimeError and lists, tuples, dicts and sets of them."
)
STORE_STUBS = f"""{BASE_STORE_STUBS}
async def forget(key: str) -> bool:
    \"\"\"Remove one stored value immediately. Return True if removed, False if absent.\"\"\"
    ...
"""
# ptc-vocab-v0: keep the profile comparison arm unchanged.
PROFILE_STORE_STUBS = _STORE_STUBS.format(
    types="Plain data only:\n    str, bytes, int, float, bool, None and lists, tuples, dicts and sets of them."
)
MAX_STORE_BYTES = 64 * 1024 * 1024
AUTO_RETAINED_PREFIX = "truncated_output_"
AUTO_RETAINED_MAX_BYTES = 2 * 1024 * 1024
AUTO_RETAINED_MAX_ENTRIES = 8
_MAX_KEY_LENGTH = 200
_STATE_VERSION = 1
# Tags for values JSON cannot represent directly. A dict whose keys are all strings and do not
# start with "$" is written as an object; any other dict becomes a list of pairs.
_BYTES, _TUPLE, _SET, _FROZENSET, _DICT, _FLOAT = (
    "$bytes",
    "$tuple",
    "$set",
    "$frozenset",
    "$dict",
    "$float",
)
_RUNTIME_ERROR = "$runtime_error"
_MISSING = object()


@dataclass(frozen=True, slots=True)
class StoredEntry:
    """Public metadata only. Size matches the sandbox's stored() result."""

    key: str
    size: int
    kind: str


@dataclass(frozen=True, slots=True)
class StoreInventory:
    used_bytes: int
    limit_bytes: int
    entries: tuple[StoredEntry, ...]

    @property
    def count(self) -> int:
        return len(self.entries)


@dataclass(frozen=True, slots=True)
class _Value:
    encoded: str = field(repr=False)
    size: int
    kind: str


def _pack(data: Any) -> _Value:
    """Measure tagged JSON once on write or restore, never on an inspector tick."""
    encoded = _dumps(data)
    kind = type(data).__name__
    if isinstance(data, str):
        kind = "text"
    elif data is None:
        kind = "null"
    elif isinstance(data, dict) and len(data) == 1:
        tag = next(iter(data))
        if tag in _TAG_DECODERS:
            kind = "error" if tag == _RUNTIME_ERROR else tag[1:]
    return _Value(encoded, _utf8_len(encoded), kind)


class SandboxStore:
    """Host-side key/value store shared across sandbox runs."""

    def __init__(
        self,
        *,
        on_reset: Callable[[], None] | None = None,
        on_restore_functions: Callable[[str], None] | None = None,
    ) -> None:
        self._on_reset = on_reset
        self._on_restore_functions = on_restore_functions
        # Kept apart from values, eviction and the source-only helper index. Only
        # the session layer can authorize a saved registry, never a raw data load.
        self._function_state: str | None = None
        self._values: dict[str, _Value] = {}
        self._inventory: StoreInventory | None = None
        self._auto_keys: set[str] = set()
        # Never reuse an output reference after its value has been forgotten.
        self._last_output_index = 0
        # Only a literal written by a live cell qualifies for checked exec recovery.
        # Never serialize this provenance or infer it from the value on restore.
        self._literal_keys: set[str] = set()
        self.helpers = HelperHistory()
        self._size = 0
        self._entry_limit: int | None = None
        # Bumped on every change, so savers can skip writing an unchanged store.
        self.revision = 0

    def __len__(self) -> int:
        return len(self._values)

    @property
    def has_state(self) -> bool:
        """An empty inventory can still have session helpers or an output counter."""
        return bool(self._values or self._last_output_index or self._function_state is not None)

    @property
    def function_state(self) -> str | None:
        """An immutable snapshot for the same commit as the ordinary values."""
        return self._function_state

    def update_functions(self, state: str | None) -> None:
        if state != self._function_state:
            self._function_state = state
            self.revision += 1

    def restore_verified_functions(self, state: str) -> None:
        """Install only after host verification. With the preview off, keep it inert."""
        if self._on_restore_functions:
            self._on_restore_functions(state)
        self.update_functions(state)

    def keys(self) -> tuple[str, ...]:
        """Snapshot the stored names without reading or measuring their values."""
        return tuple(self._values)

    def _entry(self, key: str) -> StoredEntry:
        value = self._values[key]
        return StoredEntry(key, value.size, "output" if key in self._auto_keys else value.kind)

    def inventory(self) -> StoreInventory:
        """Largest values first. Only the quota total also counts key bytes."""
        if self._inventory is None:
            entries = sorted(map(self._entry, self._values), key=lambda item: -item.size)
            self._inventory = StoreInventory(self._size, MAX_STORE_BYTES, tuple(entries))
        return self._inventory

    def preview(self, key: str) -> tuple[StoredEntry, str]:
        """A bounded, inert JSON prefix for explicit local inspection only."""
        value = self._values[key].encoded
        return self._entry(key), value[:2048] + ("…" if len(value) > 2048 else "")

    def _values_changed(self) -> None:
        self._inventory = None
        self.revision += 1

    def functions(
        self,
        *,
        literal: tuple[str, HelperDeclaration] | None = None,
        cell: HelperCell = HelperCell(0),
        allow_forget: bool = True,
    ) -> dict[str, Any]:
        async def store(key: Any = _MISSING, value: Any = _MISSING) -> None:
            nonlocal literal
            self._write(key, value)
            # Only the first statement was verified. Even an identical subsequent
            # dynamic write invalidates both the provenance and the current listing.
            declaration = None
            if literal is not None and key == literal[0] and value == literal[1].source:
                declaration = literal[1]
                self._literal_keys.add(key)
            literal = None
            self.helpers.written(key, declaration, cell)

        async def forget(key: Any = _MISSING) -> bool:
            if key is _MISSING:
                raise TypeError("forget() needs key=")
            _check_key(key)
            packed = self._values.pop(key, None)
            if packed is None:
                return False
            self._size -= _entry_bytes(key, packed)
            self._auto_keys.discard(key)
            self._literal_keys.discard(key)
            self.helpers.stored_forgotten(cell, key)
            self._values_changed()
            return True

        functions = {"store": store, "load": self._load, "stored": self._stored}
        if allow_forget:
            functions["forget"] = forget
        return functions

    def literal_source(self, key: str) -> str | None:
        """Only expose bounded declaration literals from this live store to the checker."""
        return json.loads(self._values[key].encoded) if key in self._literal_keys else None

    def checked_loader(
        self, expected_key: str, source: str, *, cell: HelperCell = HelperCell(0)
    ) -> Callable[..., Awaitable[Any]]:
        """The recognized prefix's first load must still match what Monty checked."""
        first = True

        async def load(key: Any = _MISSING, default: Any = _MISSING) -> Any:
            nonlocal first
            value = await self._load(key, default)
            if first:
                if key != expected_key or key not in self._literal_keys or value != source:
                    raise RuntimeError("Stored function changed after type checking")
                first = False
                self.helpers.checked_load(key, cell)
            return value

        return load

    def clear(self) -> None:
        if self._on_reset:
            self._on_reset()
        self.helpers = HelperHistory()
        if self.has_state:
            self._function_state = None
            self._values.clear()
            self._auto_keys.clear()
            self._last_output_index = 0
            self._literal_keys.clear()
            self._size = 0
            self._values_changed()

    def to_state(self) -> str:
        """Serialize data only. Session checkpoints add a separate verified registry."""
        values = ",".join(
            f"{json.dumps(key)}:{value.encoded}" for key, value in self._values.items()
        )
        auto_part = (
            f',"auto_keys":{json.dumps(sorted(self._auto_keys), ensure_ascii=False, separators=(",", ":"))}'
            if self._auto_keys
            else ""
        )
        if self._last_output_index:
            auto_part += f',"last_output_index":{self._last_output_index}'
        index = self.helpers.checkpoint()
        helper_part = f',"helper_index":{_dumps(index)}' if index else ""
        return f'{{"version":{_STATE_VERSION},"values":{{{values}}}{auto_part}{helper_part}}}'

    def restore(self, state: str) -> None:
        """Raw imports restore data, not callable functions."""
        self.restore_values(json.loads(state))

    def restore_values(self, document: object) -> None:
        self.clear()
        if not isinstance(document, Mapping) or document.get("version") != _STATE_VERSION:
            raise ValueError("unsupported sandbox store document")
        values = document.get("values")
        if not isinstance(values, Mapping):
            raise ValueError("sandbox store document has no values")
        self._values = {str(key): _pack(value) for key, value in values.items()}
        self._literal_keys.clear()
        raw_auto = document.get("auto_keys", ())
        self._auto_keys = (
            {key for key in raw_auto if isinstance(key, str) and key in self._values}
            if isinstance(raw_auto, list)
            else set()
        )
        # Older checkpoints only have the keys themselves.
        last = document.get("last_output_index")
        if type(last) is int and 0 < last < 10**_MAX_KEY_LENGTH:
            self._last_output_index = last
        for key in self._values:
            self._track_output_index(key)
        self._size = sum(_entry_bytes(key, value) for key, value in self._values.items())
        self.helpers.restore(document.get("helper_index"), values, self._auto_keys)
        self._values_changed()

    def copy_values_from(self, source: SandboxStore) -> None:
        """Install already-packed immutable data without a JSON round trip.

        As with restore_values, copy neither live provenance nor executable
        state. Only read the small subset of values used for display hints.
        """
        self.clear()
        self._values = source._values.copy()
        self._size = source._size
        self._auto_keys = source._auto_keys.copy()
        self._last_output_index = source._last_output_index
        hints = source.helpers.checkpoint()
        sources = {k: json.loads(self._values[k].encoded) for k in hints if k in self._values}
        self.helpers.restore(hints, sources, self._auto_keys)
        self._values_changed()

    @contextmanager
    def limit_entries(self, maximum: int) -> Generator[None]:
        """Let an owner bound its checkpoint index before a cell can mutate it."""
        previous = self._entry_limit
        self._entry_limit = maximum
        try:
            yield
        finally:
            self._entry_limit = previous

    def _track_output_index(self, key: str) -> None:
        if (index := _auto_retained_index(key)) is not None:
            self._last_output_index = max(index, self._last_output_index)

    def _write(self, key: Any, value: Any) -> None:
        if key is _MISSING or value is _MISSING:
            raise TypeError("store() needs key= and value=")
        _check_key(key)
        packed = _pack(_encode(value))
        previous = self._values.get(key)
        if previous is None and self._entry_limit is not None and len(self) >= self._entry_limit:
            raise ValueError(f"store(): session limit of {self._entry_limit} entries reached")
        size = self._size - (_entry_bytes(key, previous) if previous is not None else 0)
        size += _entry_bytes(key, packed)
        if size > MAX_STORE_BYTES:
            raise ValueError(
                f"store(): {key!r} would bring the store to {size} bytes, over its "
                f"{MAX_STORE_BYTES // (1024 * 1024)} MB limit; keep large data in files instead"
            )
        self._values[key] = packed
        self._track_output_index(key)
        self._auto_keys.discard(key)
        self._literal_keys.discard(key)
        self._size = size
        self._values_changed()

    async def _load(self, key: Any = _MISSING, default: Any = _MISSING) -> Any:
        if key is _MISSING:
            raise TypeError("load() needs key=")
        _check_key(key)
        packed = self._values.get(key)
        if packed is None:
            if default is not _MISSING:
                return default
            kept = ", ".join(repr(name) for name in self._values) or "nothing"
            raise KeyError(f"{key!r} was not stored; stored keys: {kept}")
        return _decode(json.loads(packed.encoded))

    def retain_output(
        self,
        value: Any,
        *,
        max_bytes: int = AUTO_RETAINED_MAX_BYTES,
        max_entries: int = AUTO_RETAINED_MAX_ENTRIES,
    ) -> str | None:
        """Keep an auto-retained tool output under a monotonic key with bounded retention.

        Returns the assigned key, or ``None`` if the encoded value exceeds ``max_bytes`` or
        cannot fit within ``MAX_STORE_BYTES`` even after evicting older auto-retained entries.
        Never evicts keys stored by sandbox code.
        """
        if max_entries <= 0 or max_bytes <= 0:
            return None
        packed = _pack(_encode(value))
        if packed.size > max_bytes:
            return None

        next_index = self._last_output_index + 1
        key = f"{AUTO_RETAINED_PREFIX}{next_index}"
        if len(key) > _MAX_KEY_LENGTH:
            return None  # A user-supplied handle can exhaust the key space.

        auto_keys = sorted(
            (index, existing_key)
            for existing_key in self._auto_keys
            if existing_key in self._values
            and (index := _auto_retained_index(existing_key)) is not None
        )

        evict: list[str] = []
        projected_size = self._size
        overflow_count = max(0, len(auto_keys) - max_entries + 1)
        for _, old_key in auto_keys[:overflow_count]:
            evict.append(old_key)
            projected_size -= _entry_bytes(old_key, self._values[old_key])

        entry_size = _entry_bytes(key, packed)
        for _, old_key in auto_keys[overflow_count:]:
            if projected_size + entry_size <= MAX_STORE_BYTES:
                break
            evict.append(old_key)
            projected_size -= _entry_bytes(old_key, self._values[old_key])

        if projected_size + entry_size > MAX_STORE_BYTES:
            return None
        if self._entry_limit is not None and len(self) - len(evict) >= self._entry_limit:
            return None

        for old_key in evict:
            self._values.pop(old_key)
            self._auto_keys.discard(old_key)
        self._values[key] = packed
        self._auto_keys.add(key)
        self._last_output_index = next_index
        self._size = projected_size + entry_size
        self._values_changed()
        return key

    async def _stored(self) -> dict[str, int]:
        return {key: value.size for key, value in self._values.items()}


def _auto_retained_index(key: str) -> int | None:
    if not key.startswith(AUTO_RETAINED_PREFIX):
        return None
    suffix = key[len(AUTO_RETAINED_PREFIX) :]
    if not suffix or not suffix.isascii() or not suffix.isdigit():
        return None
    index = int(suffix)
    return index if index > 0 else None


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _entry_bytes(key: str, value: _Value) -> int:
    return _utf8_len(key) + value.size


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _check_key(key: Any) -> None:
    if not isinstance(key, str) or not key:
        raise TypeError("the store key must be a non-empty str")
    if len(key) > _MAX_KEY_LENGTH:
        raise ValueError(f"store keys are limited to {_MAX_KEY_LENGTH} characters")


def _encode(value: Any) -> Any:
    match value:
        case None | bool() | int() | str():
            return value
        case float():
            return value if math.isfinite(value) else {_FLOAT: repr(value)}
        case bytes():
            return {_BYTES: base64.b64encode(value).decode()}
        case RuntimeError() if type(value) is RuntimeError:
            # Settled tool failures carry a message, not a traceback or arbitrary exception state.
            return {_RUNTIME_ERROR: str(value)}
        case Exception():
            raise TypeError(
                f"store(): a {type(value).__name__} value cannot be stored; "
                "convert it with str(exc) before storing; do not repeat completed calls"
            )
        case list():
            return [_encode(item) for item in value]
        case tuple():
            return {_TUPLE: [_encode(item) for item in value]}
        case frozenset():
            return {_FROZENSET: [_encode(item) for item in value]}
        case set():
            return {_SET: [_encode(item) for item in value]}
        case dict():
            if all(isinstance(key, str) and not key.startswith("$") for key in value):
                return {key: _encode(item) for key, item in value.items()}
            return {_DICT: [[_encode(key), _encode(item)] for key, item in value.items()]}
    raise TypeError(
        f"store(): a {type(value).__name__} value cannot be stored; store plain data (str, bytes, "
        "int, float, bool, None, RuntimeError and lists, tuples, dicts and sets of them)"
    )


def _decode(value: Any) -> Any:
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if not isinstance(value, dict):
        return value
    if len(value) == 1:
        ((tag, payload),) = value.items()
        if (decode := _TAG_DECODERS.get(tag)) is not None:
            return decode(payload)
    return {key: _decode(item) for key, item in value.items()}


def _decode_runtime_error(message: Any) -> RuntimeError:
    if not isinstance(message, str):
        raise ValueError("invalid stored RuntimeError message")
    return RuntimeError(message)


_TAG_DECODERS: dict[str, Any] = {
    _RUNTIME_ERROR: _decode_runtime_error,
    _BYTES: base64.b64decode,
    _TUPLE: lambda items: tuple(_decode(item) for item in items),
    _SET: lambda items: {_decode(item) for item in items},
    _FROZENSET: lambda items: frozenset(_decode(item) for item in items),
    _DICT: lambda pairs: {_decode(key): _decode(item) for key, item in pairs},
    _FLOAT: float,
}
