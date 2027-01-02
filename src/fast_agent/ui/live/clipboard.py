"""Pure clipboard helpers: chrome-free text normalization, OSC 52, and best-effort OS copy."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile

from fast_agent.ui.terminal_streams import emit_tty_control

DEFAULT_OSC52_MAX_BYTES = 74_994


def strip_copy_chrome(text: str) -> str:
    """Normalize line endings and strip trailing whitespace padding while preserving indentation."""
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip(" \t") for line in normalized.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def format_osc52_sequence(
    text: str,
    *,
    max_bytes: int = DEFAULT_OSC52_MAX_BYTES,
) -> str | None:
    """Encode UTF-8 text as an OSC 52 clipboard sequence, or ``None`` if empty/oversized."""
    if not text:
        return None
    raw = text.encode("utf-8")
    if len(raw) > max_bytes:
        return None
    encoded = base64.b64encode(raw).decode("ascii")
    return f"\x1b]52;c;{encoded}\x1b\\"


def _write_system_clipboard(text: str) -> bool:
    """Best-effort write to local OS clipboard without blocking long or raising."""
    try:
        import pyperclip  # type: ignore[import-untyped]

        pyperclip.copy(text)
        return True
    except Exception:
        pass

    commands: tuple[tuple[str, ...], ...] = (
        ("wl-copy",),
        ("xclip", "-selection", "clipboard"),
        ("xsel", "--clipboard", "--input"),
        ("pbcopy",),
    )
    for cmd in commands:
        exe = shutil.which(cmd[0])
        if not exe:
            continue
        try:
            proc = subprocess.run(
                [exe, *cmd[1:]],
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=0.5,
                check=False,
            )
            if proc.returncode == 0:
                return True
        except Exception:
            continue
    return False


def copy_text_pure(
    text: str,
    *,
    stream: object | None = None,
    try_system_clipboard: bool = True,
    preserve: bool = False,
) -> bool:
    """Copy text via OSC 52, falling back to local OS clipboard only if OSC 52 fails."""
    payload = text if preserve else strip_copy_chrome(text)
    if not payload:
        return False

    seq = format_osc52_sequence(payload)
    if seq is not None:
        if emit_tty_control(seq, stream=stream):
            return True

    if try_system_clipboard:
        return _write_system_clipboard(payload)
    return False


def copy_text_with_fallback_file(
    text: str,
    *,
    label: str = "snippet",
    stream: object | None = None,
    try_system_clipboard: bool = True,
    preserve: bool = False,
) -> tuple[bool, str]:
    """Copy text to clipboard or save it to a private ``0600`` temp file on failure."""
    payload = text if preserve else strip_copy_chrome(text)
    if not payload:
        return (False, f"nothing to copy ({label})")

    if copy_text_pure(
        payload,
        stream=stream,
        try_system_clipboard=try_system_clipboard,
        preserve=preserve,
    ):
        return (True, f"copied {label}")

    try:
        fd, out_path = tempfile.mkstemp(prefix="fast-agent-copy-", suffix=".txt")
        try:
            os.fchmod(fd, 0o600)
            stream_out = os.fdopen(fd, "w", encoding="utf-8")
        except Exception:
            os.close(fd)
            raise
        with stream_out:
            stream_out.write(payload)
        return (False, f"saved to {out_path}")
    except OSError:
        return (False, f"copy failed: {label}")
