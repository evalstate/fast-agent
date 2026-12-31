"""Clipboard image paste helpers for prompt input."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
import uuid
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fast_agent.mcp.mime_utils import guess_mime_type, is_image_mime_type
from fast_agent.trace.runtime import current_staging
from fast_agent.utils.text import casefold_text

if TYPE_CHECKING:
    from PIL.Image import Image


class ClipboardImagePasteError(RuntimeError):
    """Raised when an image cannot be read from the clipboard."""


class ClipboardNoImageError(ClipboardImagePasteError):
    """Raised when the clipboard is accessible but does not contain an image."""


@dataclass(frozen=True, slots=True)
class PastedClipboardImage:
    path: Path
    width: int | None = None
    height: int | None = None


def paste_clipboard_image_to_temp_png() -> PastedClipboardImage:
    """Save the current clipboard image to a temporary PNG file."""
    try:
        return _paste_clipboard_image_with_pillow()
    except ClipboardImagePasteError as pillow_error:
        if _is_probably_wsl():
            try:
                return _paste_clipboard_image_with_wsl_powershell()
            except ClipboardNoImageError:
                raise
            except ClipboardImagePasteError as powershell_error:
                raise ClipboardImagePasteError(
                    f"{pillow_error}; WSL fallback failed: {powershell_error}"
                ) from powershell_error
        raise


def _paste_clipboard_image_with_pillow() -> PastedClipboardImage:
    try:
        from PIL import Image, ImageGrab
    except Exception as exc:
        raise ClipboardImagePasteError(f"Pillow clipboard support is unavailable: {exc}") from exc

    try:
        clipboard_data = ImageGrab.grabclipboard()
    except Exception as exc:
        raise ClipboardImagePasteError(f"clipboard unavailable: {exc}") from exc

    if isinstance(clipboard_data, Image.Image):
        return _save_image_as_png(clipboard_data)

    if isinstance(clipboard_data, list):
        image_path = _first_image_path(clipboard_data)
        if image_path is None:
            raise ClipboardNoImageError("clipboard contains files, but none are images")
        try:
            with Image.open(image_path) as image:
                return _save_image_as_png(image)
        except Exception as exc:
            raise ClipboardImagePasteError(f"failed to open clipboard image file: {exc}") from exc

    raise ClipboardNoImageError("no image on clipboard")


def _save_image_as_png(image: "Image") -> PastedClipboardImage:
    target_path = _new_clipboard_image_path()
    normalized = image.convert("RGBA") if image.mode not in ("RGB", "RGBA") else image.copy()
    fd = os.open(target_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as image_file:
            normalized.save(image_file, format="PNG")
    except Exception:
        with suppress(OSError):
            target_path.unlink()
        raise
    target_path.chmod(0o600)
    if (staging := current_staging()) is not None:
        staging.record_clipboard_png(target_path.stem)
    return PastedClipboardImage(path=target_path, width=normalized.width, height=normalized.height)


def _first_image_path(paths: list[str]) -> Path | None:
    for value in paths:
        path = Path(value).expanduser()
        if path.is_file() and is_image_mime_type(guess_mime_type(str(path))):
            return path
    return None


def _clipboard_image_directory() -> Path:
    user_id: int | str = "user" if platform.system() == "Windows" else os.getuid()
    return Path(tempfile.gettempdir()) / f"fast-agent-clipboard-{user_id}"


def is_captured_clipboard_png(path: Path) -> bool:
    """Recognize a PNG produced by the clipboard path in this trace, not by name alone."""
    staging = current_staging()
    return (
        staging is not None
        and path.suffix == ".png"
        and staging.is_clipboard_png(path.stem)
        and path.parent == _clipboard_image_directory()
    )


def _new_clipboard_image_path() -> Path:
    image_dir = _clipboard_image_directory()
    image_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    image_dir.chmod(0o700)
    return image_dir / f"fast-agent-clipboard-{uuid.uuid4().hex}.png"


def _is_probably_wsl() -> bool:
    if platform.system() != "Linux":
        return False
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        release = casefold_text(Path("/proc/sys/kernel/osrelease").read_text(encoding="utf-8"))
    except OSError:
        return False
    return "microsoft" in release or "wsl" in release


def _paste_clipboard_image_with_wsl_powershell() -> PastedClipboardImage:
    script = (
        "$ErrorActionPreference = 'Stop'; "
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "$img = Get-Clipboard -Format Image; "
        "if ($null -eq $img) { return }; "
        # Write PNG bytes into the allocated file instead of leaving an empty .tmp behind.
        "$p = [System.IO.Path]::GetTempFileName(); "
        "$img.Save($p, [System.Drawing.Imaging.ImageFormat]::Png); "
        "Write-Output $p"
    )
    completed = _run_powershell_clipboard_script(script)
    windows_path = completed.stdout.strip()
    if not windows_path:
        raise ClipboardNoImageError("no image on clipboard")

    image_path = _wslpath_to_linux(windows_path)
    if not image_path.is_file():
        raise ClipboardImagePasteError("PowerShell did not create an image file")

    try:
        from PIL import Image

        with Image.open(image_path) as image:
            return _save_image_as_png(image)
    except Exception as exc:
        raise ClipboardImagePasteError(f"failed to inspect PowerShell image file: {exc}") from exc
    finally:
        with suppress(OSError):
            image_path.unlink()


def _wslpath_to_linux(windows_path: str) -> Path:
    try:
        completed = subprocess.run(
            ["wslpath", "-u", windows_path],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except Exception as exc:
        raise ClipboardImagePasteError(f"failed to convert Windows path: {exc}") from exc
    return Path(completed.stdout.strip())


def _run_powershell_clipboard_script(script: str) -> subprocess.CompletedProcess[str]:
    # WSL sessions launched by a background terminal host may lack the Windows PATH.
    windows_powershell = shutil.which("powershell.exe") or (
        "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    )
    last_error = "PowerShell unavailable"
    for command in (windows_powershell, "pwsh", "powershell"):
        try:
            return subprocess.run(
                [command, "-NoProfile", "-NonInteractive", "-Command", script],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_error = str(exc)
    raise ClipboardImagePasteError(last_error)
