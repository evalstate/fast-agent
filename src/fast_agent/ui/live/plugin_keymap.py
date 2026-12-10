"""Plugin command keybinding normalization, conflict detection, and chord matching for `--live`."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fast_agent.ui.live.keymap_spec import (
    RESERVED_CTRL_X_SECOND_KEYS,
    RESERVED_LIVE_KEYS,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fast_agent.command_actions.models import PluginCommandActionSpec

logger = logging.getLogger(__name__)

DEFAULT_CHORD_TIMEOUT_S: float = 2.0

_NAMED_KEY_ALIASES: dict[str, str] = {
    "tab": "tab",
    "backtab": "shift_tab",
    "enter": "enter",
    "return": "enter",
    "esc": "escape",
    "escape": "escape",
    "space": "space",
    "backspace": "backspace",
    "delete": "delete",
    "del": "delete",
    "insert": "insert",
    "home": "home",
    "end": "end",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "pageup": "pageup",
    "page_up": "pageup",
    "pgup": "pageup",
    "pagedown": "pagedown",
    "page_down": "pagedown",
    "pgdn": "pagedown",
}

_FUNCTION_KEY_RE = re.compile(r"^f([1-9]|1[0-9]|2[0-4])$")
_MODIFIABLE_NAMED_KEYS = frozenset(
    {
        "tab",
        "enter",
        "space",
        "backspace",
        "delete",
        "insert",
        "home",
        "end",
        "up",
        "down",
        "left",
        "right",
        "pageup",
        "pagedown",
    }
)


def _normalize_base_key(raw: str) -> str:
    low = raw.lower()
    if low in _NAMED_KEY_ALIASES:
        return _NAMED_KEY_ALIASES[low]
    if _FUNCTION_KEY_RE.match(low):
        return low
    if len(low) == 1 and low.isascii() and low.isprintable() and not low.isspace():
        return low
    raise ValueError(f"Unknown key token: {raw!r}")


def _normalize_single_token(token: str) -> str:
    low = token.strip().lower()
    if not low:
        raise ValueError("Empty key token")

    # Ctrl+Alt combined prefixes
    for prefix in ("c-m-", "m-c-", "ctrl-alt-", "alt-ctrl-", "ctrl+alt+", "alt+ctrl+", "ctrl_alt_"):
        if low.startswith(prefix):
            rest = low[len(prefix) :]
            if not rest:
                raise ValueError(f"Incomplete key token: {token!r}")
            base = _normalize_base_key(rest)
            if len(base) == 1 or base in _MODIFIABLE_NAMED_KEYS or _FUNCTION_KEY_RE.match(base):
                return f"ctrl_alt_{base}"
            raise ValueError(f"Unsupported ctrl+alt key token: {token!r}")

    # Ctrl prefix
    for prefix in ("c-", "ctrl-", "ctrl+", "ctrl_"):
        if low.startswith(prefix):
            rest = low[len(prefix) :]
            if not rest:
                raise ValueError(f"Incomplete key token: {token!r}")
            if rest in ("@", "space"):
                return "ctrl_space"
            if rest.startswith(("m-", "alt-", "alt+")):
                inner = rest.split("-", 1)[1] if "-" in rest else rest.split("+", 1)[1]
                base = _normalize_base_key(inner)
                return f"ctrl_alt_{base}"
            base = _normalize_base_key(rest)
            if (
                (len(base) == 1 and base.isalpha())
                or base in _MODIFIABLE_NAMED_KEYS
                or _FUNCTION_KEY_RE.match(base)
            ):
                return f"ctrl_{base}"
            raise ValueError(f"Unsupported ctrl key token: {token!r}")

    # Alt / Meta prefix
    for prefix in ("m-", "alt-", "alt+", "alt_"):
        if low.startswith(prefix):
            rest = low[len(prefix) :]
            if not rest:
                raise ValueError(f"Incomplete key token: {token!r}")
            if rest.startswith(("c-", "ctrl-", "ctrl+")):
                inner = rest.split("-", 1)[1] if "-" in rest else rest.split("+", 1)[1]
                base = _normalize_base_key(inner)
                return f"ctrl_alt_{base}"
            base = _normalize_base_key(rest)
            if len(base) == 1 or base in _MODIFIABLE_NAMED_KEYS or _FUNCTION_KEY_RE.match(base):
                return f"alt_{base}"
            raise ValueError(f"Unsupported alt key token: {token!r}")

    # Shift prefix
    for prefix in ("s-", "shift-", "shift+", "shift_"):
        if low.startswith(prefix):
            rest = low[len(prefix) :]
            if not rest:
                raise ValueError(f"Incomplete key token: {token!r}")
            base = _normalize_base_key(rest)
            if base in _MODIFIABLE_NAMED_KEYS or _FUNCTION_KEY_RE.match(base):
                return f"shift_{base}"
            raise ValueError(f"Unsupported shift key token: {token!r}")

    return _normalize_base_key(low)


def normalize_plugin_key(spec_key: str) -> tuple[str, ...]:
    """Normalize a prompt_toolkit-style key spec into live key names.

    Examples:
        ``"c-x c-r"`` -> ``("ctrl_x", "ctrl_r")``
        ``"m-r"`` / ``"escape r"`` -> ``("alt_r",)``
        ``"f12"`` -> ``("f12",)``
        ``"s-tab"`` -> ``("shift_tab",)``
    """
    if not isinstance(spec_key, str) or not spec_key.strip():
        raise ValueError("Plugin key specification must be a non-empty string")

    raw_tokens = [tok for tok in spec_key.strip().split() if tok]
    if not raw_tokens:
        raise ValueError("Plugin key specification must be a non-empty string")

    out: list[str] = []
    idx = 0
    while idx < len(raw_tokens):
        tok = raw_tokens[idx]
        low = tok.lower()
        if low in ("escape", "esc") and idx + 1 < len(raw_tokens):
            nxt = _normalize_single_token(raw_tokens[idx + 1])
            if nxt.startswith("ctrl_"):
                out.append(f"ctrl_alt_{nxt[len('ctrl_') :]}")
            elif nxt.startswith("alt_"):
                out.append(nxt)
            else:
                out.append(f"alt_{nxt}")
            idx += 2
            continue
        out.append(_normalize_single_token(tok))
        idx += 1

    return tuple(out)


def format_key_sequence(sequence: Sequence[str]) -> str:
    """Format normalized key names for human display (e.g. ``('ctrl_x', 'ctrl_r')`` -> ``'ctrl+x ctrl+r'``)."""
    parts: list[str] = []
    for key in sequence:
        if key.startswith("ctrl_alt_"):
            parts.append(f"ctrl+alt+{key[len('ctrl_alt_') :]}")
        elif key.startswith("ctrl_"):
            parts.append(f"ctrl+{key[len('ctrl_') :]}")
        elif key.startswith("alt_"):
            parts.append(f"alt+{key[len('alt_') :]}")
        elif key.startswith("shift_"):
            parts.append(f"shift+{key[len('shift_') :]}")
        else:
            parts.append(key)
    return " ".join(parts)


@dataclass(frozen=True, slots=True)
class PluginKeyBinding:
    """One validated plugin shortcut binding."""

    command: str
    spec_key: str
    sequence: tuple[str, ...]
    plugin_name: str | None = None
    description: str = ""


@dataclass(frozen=True, slots=True)
class PluginKeymap:
    """Validated plugin keymap plus human-readable conflict notices."""

    bindings: tuple[PluginKeyBinding, ...]
    conflicts: tuple[str, ...] = ()


_LEADER_FKEY_RE = re.compile(r"^f([1-9]|1[0-2])$")


def _is_valid_leader(key: str) -> bool:
    """Return True if ``key`` is allowed as the first key of a plugin shortcut or chord."""
    if key.startswith(("ctrl_", "alt_", "ctrl_alt_")):
        return True
    return bool(_LEADER_FKEY_RE.match(key))


def _is_strict_prefix(short: tuple[str, ...], long: tuple[str, ...]) -> bool:
    return len(short) < len(long) and long[: len(short)] == short


def build_plugin_keymap(
    commands: Mapping[str, PluginCommandActionSpec],
    *,
    reserved: frozenset[str] = RESERVED_LIVE_KEYS,
    reserved_ctrl_x_second: frozenset[str] = RESERVED_CTRL_X_SECOND_KEYS,
    plugin_names: Mapping[str, str] | None = None,
) -> PluginKeymap:
    """Compile plugin command ``spec.key`` definitions into a conflict-free ``PluginKeymap``."""
    accepted: dict[tuple[str, ...], PluginKeyBinding] = {}
    conflicts: list[str] = []

    for cmd_name, spec in commands.items():
        if not spec.key:
            continue
        slash_cmd = cmd_name if cmd_name.startswith("/") else f"/{cmd_name}"
        plugin_name = plugin_names.get(cmd_name) if plugin_names else None

        try:
            seq = normalize_plugin_key(spec.key)
        except ValueError as exc:
            conflicts.append(f"key {spec.key!r} for {slash_cmd} ignored ({exc})")
            continue

        disp = format_key_sequence(seq)
        if not _is_valid_leader(seq[0]):
            conflicts.append(
                f"key {disp} for {slash_cmd} ignored "
                f"(leader {format_key_sequence((seq[0],))} must use ctrl+/alt+ or f1..f12)"
            )
            continue

        if seq[0] in reserved:
            conflicts.append(
                f"key {disp} for {slash_cmd} ignored (conflicts with built-in {seq[0]})"
            )
            continue

        if seq[0] == "ctrl_x":
            if len(seq) == 1:
                msg = f"key {disp} for {slash_cmd} ignored (ctrl+x is reserved as built-in chord prefix)"
                logger.warning(msg)
                conflicts.append(msg)
                continue
            second_norm = seq[1][len("ctrl_") :] if seq[1].startswith("ctrl_") else seq[1]
            if second_norm in reserved_ctrl_x_second:
                msg = (
                    f"key {disp} for {slash_cmd} ignored "
                    f"(conflicts with built-in ^X {second_norm})"
                )
                logger.warning(msg)
                conflicts.append(msg)
                continue

        # Exact collision: later (e.g. agent-level) overrides earlier.
        if seq in accepted:
            prev = accepted[seq]
            conflicts.append(
                f"key {disp} for {slash_cmd} overrides earlier binding for {prev.command}"
            )
            del accepted[seq]

        # Prefix-vs-leaf chord collision: later wins and evicts conflicting prefix/descendants.
        evict: list[tuple[str, ...]] = []
        for existing_seq, prev in accepted.items():
            if _is_strict_prefix(seq, existing_seq) or _is_strict_prefix(existing_seq, seq):
                evict.append(existing_seq)
                conflicts.append(
                    f"key {disp} for {slash_cmd} conflicts with chord "
                    f"{format_key_sequence(existing_seq)} for {prev.command}; replacing earlier binding"
                )
        for existing_seq in evict:
            del accepted[existing_seq]

        accepted[seq] = PluginKeyBinding(
            command=slash_cmd,
            spec_key=spec.key,
            sequence=seq,
            plugin_name=plugin_name,
            description=spec.description,
        )

    return PluginKeymap(
        bindings=tuple(accepted.values()),
        conflicts=tuple(conflicts),
    )


@dataclass(frozen=True, slots=True)
class ChordMatch:
    """A full plugin shortcut sequence matched."""

    binding: PluginKeyBinding


ChordHit = ChordMatch


@dataclass(frozen=True, slots=True)
class ChordPending:
    """Keys so far form a valid prefix of at least one chord."""

    prefix_display: str
    continuations: tuple[tuple[str, str], ...] = ()
    prefix: tuple[str, ...] = ()
    expires_at: float = 0.0


def format_chord_pending(pending: ChordPending, max_cols: int = 72) -> str:
    """Format a pending chord toast showing valid continuations within ``max_cols``."""
    head = f"{pending.prefix_display} …"
    tail = "Esc cancel"
    cap = max(8, max_cols)
    if pending.continuations:
        items = [f"{keys} {cmd}" for keys, cmd in pending.continuations]
        shown: list[str] = []
        for idx, item in enumerate(items):
            trial = [*shown, item]
            remaining = len(items) - len(trial)
            suffix = f" · +{remaining} · {tail}" if remaining > 0 else f" · {tail}"
            candidate = f"{head} {' · '.join(trial)}{suffix}"
            if len(candidate) <= cap:
                shown.append(item)
            else:
                if idx == 0:
                    # Try without +N suffix if there was only 1 item
                    single = f"{head} {item} · {tail}"
                    if len(single) <= cap:
                        return single
                break
        if shown:
            remaining = len(items) - len(shown)
            if remaining > 0:
                candidate = f"{head} {' · '.join(shown)} · +{remaining} · {tail}"
                if len(candidate) <= cap:
                    return candidate
            candidate = f"{head} {' · '.join(shown)} · {tail}"
            if len(candidate) <= cap:
                return candidate
    fallback = f"{head} · {tail}"
    if len(fallback) <= cap:
        return fallback
    return f"{fallback[: cap - 1]}…"


@dataclass(frozen=True, slots=True)
class ChordMiss:
    """No chord matched (or an active prefix expired); replay these keys/events normally."""

    buffered_keys: tuple[str, ...]
    buffered_events: tuple[Any, ...] = ()

    @property
    def replay_keys(self) -> tuple[str, ...]:
        return self.buffered_keys


type ChordStep = ChordMatch | ChordPending | ChordMiss


class ChordMatcher:
    """Stateful multi-key chord matcher with bounded timeout."""

    def __init__(
        self,
        keymap: PluginKeymap,
        *,
        timeout_s: float = DEFAULT_CHORD_TIMEOUT_S,
    ) -> None:
        self._timeout_s = max(0.05, float(timeout_s))
        self._exact: dict[tuple[str, ...], PluginKeyBinding] = {}
        self._prefixes: set[tuple[str, ...]] = set()
        for binding in keymap.bindings:
            self._exact[binding.sequence] = binding
            for length in range(1, len(binding.sequence)):
                self._prefixes.add(binding.sequence[:length])
        self._buffer: list[str] = []
        self._events: list[Any] = []
        self._deadline: float = 0.0

    @property
    def is_pending(self) -> bool:
        return bool(self._buffer)

    @property
    def pending_prefix(self) -> tuple[str, ...]:
        return tuple(self._buffer)

    def _clear(self) -> None:
        self._buffer.clear()
        self._events.clear()
        self._deadline = 0.0

    def _continuations_for(self, prefix: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
        plen = len(prefix)
        out: list[tuple[str, str]] = []
        for seq, binding in self._exact.items():
            if len(seq) > plen and seq[:plen] == prefix:
                out.append((format_key_sequence(seq[plen:]), binding.command))
        return tuple(out)

    def cancel(self) -> tuple[str, ...]:
        """Cancel any pending chord prefix and return the dropped keys."""
        dropped = tuple(self._buffer)
        self._clear()
        return dropped

    def flush_timeout(self, *, now: float | None = None) -> ChordMiss | None:
        """If a pending prefix has timed out at ``now``, clear it and return ``ChordMiss``."""
        ts = time.monotonic() if now is None else float(now)
        if self._buffer and ts >= self._deadline:
            replay = tuple(self._buffer)
            events = tuple(e for e in self._events if e is not None)
            self._clear()
            return ChordMiss(buffered_keys=replay, buffered_events=events)
        return None

    def flush_expired(self, now: float | None = None) -> ChordMiss | None:
        """Alias for ``flush_timeout(now=now)``."""
        return self.flush_timeout(now=now)

    def force_flush(self) -> ChordMiss | None:
        """Immediately flush any pending chord buffer and reset state."""
        if not self._buffer:
            return None
        replay = tuple(self._buffer)
        events = tuple(e for e in self._events if e is not None)
        self._clear()
        return ChordMiss(buffered_keys=replay, buffered_events=events)

    def feed(
        self,
        key: str,
        raw_event: Any = None,
        *,
        now: float | None = None,
    ) -> ChordPending | ChordMatch | ChordMiss | None:
        """Feed one normalized key name (and optional raw event) at monotonic timestamp ``now``."""
        if now is None and isinstance(raw_event, (int, float)) and not isinstance(raw_event, bool):
            now = float(raw_event)
            raw_event = None
        ts = time.monotonic() if now is None else float(now)

        if self._buffer and ts >= self._deadline:
            expired_keys = tuple(self._buffer)
            expired_events = tuple(e for e in self._events if e is not None)
            self._clear()
            all_events = (*expired_events, raw_event) if raw_event is not None else expired_events
            return ChordMiss(
                buffered_keys=(*expired_keys, key),
                buffered_events=all_events,
            )

        candidate = (*self._buffer, key)
        candidate_events = (*self._events, raw_event)
        if candidate in self._exact:
            self._clear()
            return ChordMatch(binding=self._exact[candidate])

        if candidate in self._prefixes:
            self._buffer = list(candidate)
            self._events = list(candidate_events)
            self._deadline = ts + self._timeout_s
            return ChordPending(
                prefix_display=format_key_sequence(candidate),
                continuations=self._continuations_for(candidate),
                prefix=candidate,
                expires_at=self._deadline,
            )

        self._clear()
        return ChordMiss(
            buffered_keys=candidate,
            buffered_events=tuple(e for e in candidate_events if e is not None),
        )


def extract_ctrl_x_plugin_items(
    keymap: PluginKeymap | None,
) -> tuple[tuple[str, str], ...]:
    """Return ``(second_key, label)`` pairs for plugin 2-key ``ctrl_x`` chords."""
    if keymap is None or not keymap.bindings:
        return ()
    out: list[tuple[str, str]] = []
    for binding in keymap.bindings:
        if len(binding.sequence) == 2 and binding.sequence[0] == "ctrl_x":
            sec = binding.sequence[1]
            disp = sec[len("ctrl_") :] if sec.startswith("ctrl_") else sec
            label = binding.command.lstrip("/")
            out.append((disp, label))
    return tuple(out)


def lookup_ctrl_x_plugin_binding(
    keymap: PluginKeymap | None,
    second_key: str,
) -> PluginKeyBinding | None:
    """Find a plugin 2-key ``ctrl_x`` binding matching ``second_key`` (with or without Ctrl)."""
    if keymap is None or not keymap.bindings:
        return None
    norm = second_key.strip().lower()
    if norm.startswith("ctrl_"):
        norm = norm[len("ctrl_") :]
    for binding in keymap.bindings:
        if len(binding.sequence) == 2 and binding.sequence[0] == "ctrl_x":
            sec = binding.sequence[1]
            sec_norm = sec[len("ctrl_") :] if sec.startswith("ctrl_") else sec
            if sec_norm == norm:
                return binding
    return None


__all__ = [
    "DEFAULT_CHORD_TIMEOUT_S",
    "RESERVED_CTRL_X_SECOND_KEYS",
    "RESERVED_LIVE_KEYS",
    "extract_ctrl_x_plugin_items",
    "lookup_ctrl_x_plugin_binding",
    "ChordHit",
    "ChordMatch",
    "ChordMatcher",
    "ChordMiss",
    "ChordPending",
    "ChordStep",
    "PluginKeyBinding",
    "PluginKeymap",
    "build_plugin_keymap",
    "format_chord_pending",
    "format_key_sequence",
    "normalize_plugin_key",
]
