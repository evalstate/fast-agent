"""Crash-safe atomic file I/O primitives for persisted sessions (INV-5)."""

from __future__ import annotations

import json
import os
import secrets
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import threading


def _apply_mode_open_fd(fd: int, mode: int) -> bool:
    """Apply file permissions via fchmod when supported by the platform."""
    fchmod = getattr(os, "fchmod", None)
    if fchmod is not None:
        fchmod(fd, mode)
        return True
    return False


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    mode: int = 0o600,
    cancelled: threading.Event | None = None,
) -> None:
    """Atomically write bytes to ``path`` with ``mode`` and ``os.fsync`` before ``os.replace``."""
    if cancelled is not None and cancelled.is_set():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            delete=False,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        ) as handle:
            tmp_path = Path(handle.name)
            applied = _apply_mode_open_fd(handle.fileno(), mode)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if not applied:
            os.chmod(tmp_path, mode)
        if cancelled is not None and cancelled.is_set():
            return
        os.replace(tmp_path, path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)


def atomic_write_json(
    path: Path,
    payload: object,
    *,
    indent: int | None = 2,
    mode: int = 0o600,
) -> None:
    """Serialize ``payload`` as UTF-8 JSON and atomically write it to ``path``."""
    data = json.dumps(payload, indent=indent).encode("utf-8")
    atomic_write_bytes(path, data, mode=mode)


def atomic_stage_bytes(
    staging_dir: Path,
    prefix: str,
    data: bytes,
    *,
    suffix: str = ".tmp",
    mode: int = 0o600,
    cancelled: threading.Event | None = None,
) -> Path | None:
    """Write and ``fsync`` bytes into a staging file, honoring ``cancelled``."""
    if cancelled is not None and cancelled.is_set():
        return None
    staging_dir.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    committed = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            delete=False,
            dir=staging_dir,
            prefix=f".{prefix}.",
            suffix=suffix,
        ) as handle:
            tmp_path = Path(handle.name)
            applied = _apply_mode_open_fd(handle.fileno(), mode)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if not applied:
            os.chmod(tmp_path, mode)
        if cancelled is not None and cancelled.is_set():
            return None
        committed = True
        return tmp_path
    finally:
        if tmp_path is not None and not committed:
            tmp_path.unlink(missing_ok=True)


def rotate_and_replace_history(
    *,
    current_path: Path,
    previous_path: Path,
    staged_path: Path,
) -> None:
    """Non-destructively rotate ``current_path`` to ``previous_path`` before replacing it."""
    current_path.parent.mkdir(parents=True, exist_ok=True)
    if current_path.is_file():
        previous_path.parent.mkdir(parents=True, exist_ok=True)
        prev_tmp = previous_path.parent / f".{previous_path.name}.{secrets.token_hex(6)}.tmp"
        prev_replaced = False
        try:
            try:
                os.link(current_path, prev_tmp)
            except OSError:
                data = current_path.read_bytes()
                with prev_tmp.open("wb") as handle:
                    applied = _apply_mode_open_fd(handle.fileno(), 0o600)
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                if not applied:
                    os.chmod(prev_tmp, 0o600)
            os.replace(prev_tmp, previous_path)
            prev_replaced = True
        finally:
            if not prev_replaced:
                prev_tmp.unlink(missing_ok=True)
    os.replace(staged_path, current_path)


__all__ = [
    "atomic_stage_bytes",
    "atomic_write_bytes",
    "atomic_write_json",
    "rotate_and_replace_history",
]
