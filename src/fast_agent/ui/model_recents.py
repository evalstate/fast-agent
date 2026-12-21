"""Best-effort, private MRU of model selections for one active fast-agent home."""

from __future__ import annotations

import json
import os
import re
import stat
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, urlencode

from fast_agent.core.exceptions import ConfigFileError, ModelConfigError
from fast_agent.llm.model_aliases import BUILTIN_MODEL_ALIASES
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_overlays import load_model_overlay_registry
from fast_agent.session.atomic_io import atomic_write_json

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.llm.model_overlays import LoadedModelOverlay

_FILENAME = "model-recents.json"
_MAX_RECENTS = 5
_MAX_SPEC_CHARS = 512
_MAX_FILE_BYTES = 16 * 1024
_QUERY_KEYS = ("reasoning", "context_window", "compact_at", "profile")
_BUILTIN_ROUTES = frozenset(spec.partition("?")[0] for spec in BUILTIN_MODEL_ALIASES.values())
_MODEL_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._/-]*")
_ALIAS_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")
_QUERY_VALUE = re.compile(r"[A-Za-z0-9._/+%-]+")


def _recent_path(start_path: Path | None) -> Path | None:
    if start_path is None:
        return None
    try:
        root = start_path.expanduser().resolve()
        return root / _FILENAME if root.is_dir() else None
    except (OSError, RuntimeError):
        return None


def _read_history(path: Path) -> tuple[object, ...]:
    try:
        if path.is_symlink():
            return ()
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), "rb") as handle:
            mode = os.fstat(handle.fileno()).st_mode
            if not stat.S_ISREG(mode) or (os.name == "posix" and mode & 0o077):
                return ()
            data = handle.read(_MAX_FILE_BYTES + 1)
        if len(data) > _MAX_FILE_BYTES:
            return ()
        payload = json.loads(data)
    except (OSError, ValueError, RecursionError):
        return ()
    return tuple(payload) if isinstance(payload, list) else ()


def _recents_overlay_index(home: Path) -> dict[str, LoadedModelOverlay] | None:
    try:
        return load_model_overlay_registry(home=home).by_name()
    except (ConfigFileError, OSError, ValueError):
        # If we cannot establish which aliases are durable, don't replay or store them.
        return None


def _safe_spec(value: object, *, home: Path, overlays: dict[str, LoadedModelOverlay]) -> str | None:
    if not isinstance(value, str) or len(value) > _MAX_SPEC_CHARS:
        return None
    base, _, query = value.strip().partition("?")
    base = base.strip()
    overlay = overlays.get(base)
    if overlay is not None:
        # Explicitly exclude ephemeral rows, including ones that shadow a saved alias.
        if overlay.manifest_path.parent != home / "model-overlays" or not _ALIAS_TOKEN.fullmatch(
            base
        ):
            return None
        presets = {base: overlay.compiled_model_spec}
    else:
        presets = BUILTIN_MODEL_ALIASES

    trusted_base = overlay is not None or base in presets or base in _BUILTIN_ROUTES
    if not trusted_base and not _MODEL_TOKEN.fullmatch(base):
        return None
    try:
        parsed = ModelFactory.parse_model_spec(base, presets=presets)
    except ModelConfigError:
        return None
    if (
        not trusted_base
        and ModelDatabase.get_static_model_params(parsed.model_name, provider=parsed.provider)
        is None
    ):
        # An explicit provider prefix also accepts arbitrary wire IDs; do not store those.
        return None

    raw_pairs = dict(parse_qsl(query, keep_blank_values=True))
    safe_pairs: list[tuple[str, str]] = []
    for key in _QUERY_KEYS:
        setting = raw_pairs.get(key, "").strip()
        if not _QUERY_VALUE.fullmatch(setting):
            continue
        try:
            ModelFactory.parse_model_spec(f"{base}?{urlencode([(key, setting)])}", presets=presets)
        except ModelConfigError:
            continue
        safe_pairs.append((key, setting))

    return f"{base}?{urlencode(safe_pairs)}" if safe_pairs else base


def _history(
    items: tuple[object, ...], *, home: Path, overlays: dict[str, LoadedModelOverlay]
) -> tuple[str, ...]:
    recents: dict[str, str] = {}
    for item in items:
        spec = _safe_spec(item, home=home, overlays=overlays)
        if spec is not None:
            recents.setdefault(spec.partition("?")[0], spec)
            if len(recents) == _MAX_RECENTS:
                break
    return tuple(recents.values())


def load_recents(start_path: Path | None) -> tuple[str, ...]:
    """Load newest-first model specs. Pass the active home root, or None to disable."""
    path = _recent_path(start_path)
    if path is None or not (items := _read_history(path)):
        return ()
    overlays = _recents_overlay_index(path.parent)
    return _history(items, home=path.parent, overlays=overlays) if overlays is not None else ()


def record_recent(start_path: Path | None, spec: str) -> None:
    """Record a committed selection without creating a home or storing request secrets."""
    path = _recent_path(start_path)
    if path is None:
        return
    overlays = _recents_overlay_index(path.parent)
    if (
        overlays is None
        or (safe_spec := _safe_spec(spec, home=path.parent, overlays=overlays)) is None
    ):
        return

    base = safe_spec.partition("?")[0]
    prior = _history(_read_history(path), home=path.parent, overlays=overlays)
    recents = (safe_spec, *(item for item in prior if item.partition("?")[0] != base))
    try:
        atomic_write_json(path, recents[:_MAX_RECENTS], indent=None)
    except OSError:
        # A history failure must not interfere with starting or switching models.
        return
