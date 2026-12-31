from __future__ import annotations

import stat
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageGrab

from fast_agent.ui.prompt import clipboard_image
from fast_agent.ui.prompt.clipboard_image import (
    ClipboardImagePasteError,
    paste_clipboard_image_to_temp_png,
)


def test_paste_clipboard_image_to_temp_png_saves_image(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    target_path = tmp_path / "pasted.png"
    image = Image.new("RGB", (2, 3), color=(255, 0, 0))

    monkeypatch.setattr(ImageGrab, "grabclipboard", lambda: image)
    monkeypatch.setattr(clipboard_image, "_new_clipboard_image_path", lambda: target_path)

    pasted = paste_clipboard_image_to_temp_png()

    assert pasted.path == target_path
    assert pasted.width == 2
    assert pasted.height == 3
    assert target_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_clipboard_image_temp_path_uses_private_permissions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

    target_path = clipboard_image._new_clipboard_image_path()
    image = Image.new("RGB", (2, 3), color=(255, 0, 0))
    pasted = clipboard_image._save_image_as_png(image)

    assert pasted.path.parent == target_path.parent
    assert stat.S_IMODE(pasted.path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(pasted.path.stat().st_mode) == 0o600


def test_paste_clipboard_image_to_temp_png_raises_without_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ImageGrab, "grabclipboard", lambda: None)
    monkeypatch.setattr(clipboard_image, "_is_probably_wsl", lambda: False)

    with pytest.raises(ClipboardImagePasteError, match="no image"):
        paste_clipboard_image_to_temp_png()


def test_wsl_detection_normalizes_kernel_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class KernelReleasePath:
        def __init__(self, path: str) -> None:
            self.path = path

        def read_text(self, *, encoding: str) -> str:
            assert self.path == "/proc/sys/kernel/osrelease"
            assert encoding == "utf-8"
            return "5.15.167.4-MICROSOFT-standard-WSL2"

    monkeypatch.delenv("WSL_DISTRO_NAME", raising=False)
    monkeypatch.setattr(clipboard_image.platform, "system", lambda: "Linux")
    monkeypatch.setattr(clipboard_image, "Path", KernelReleasePath)

    assert clipboard_image._is_probably_wsl() is True


def test_wsl_paste_without_display_or_windows_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A Herdr core running under WSL can inherit neither WSLg nor the Windows PATH.
    monkeypatch.setattr(clipboard_image, "_is_probably_wsl", lambda: True)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

    def no_display() -> None:
        raise OSError("Can't open display")

    monkeypatch.setattr(ImageGrab, "grabclipboard", no_display)
    windows_temp = tmp_path / "win.tmp"
    Image.new("RGB", (7, 3)).save(windows_temp, format="PNG")

    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[0] == "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe":
            return subprocess.CompletedProcess(args, 0, stdout="C:\\Temp\\win.tmp\r\n")
        if args == ["wslpath", "-u", "C:\\Temp\\win.tmp"]:
            return subprocess.CompletedProcess(args, 0, stdout=f"{windows_temp}\n")
        raise FileNotFoundError(args[0])

    monkeypatch.setattr(subprocess, "run", run)
    pasted = paste_clipboard_image_to_temp_png()
    assert (pasted.width, pasted.height) == (7, 3)
    assert pasted.path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert not windows_temp.exists()


def test_wsl_empty_clipboard_is_not_a_powershell_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clipboard_image, "_is_probably_wsl", lambda: True)
    monkeypatch.setattr(ImageGrab, "grabclipboard", lambda: None)
    monkeypatch.setattr(
        clipboard_image, "_run_powershell_clipboard_script", lambda _: SimpleNamespace(stdout="")
    )

    with pytest.raises(clipboard_image.ClipboardNoImageError, match="no image"):
        paste_clipboard_image_to_temp_png()


def test_wsl_powershell_fallback_maps_windows_temp_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    image_path = tmp_path / "windows-temp.png"
    secure_path = tmp_path / "secure.png"
    Image.new("RGB", (4, 5), color=(0, 0, 255)).save(image_path, format="PNG")

    def fake_run_powershell_clipboard_script(_script: str):
        return SimpleNamespace(stdout="C:\\Users\\me\\AppData\\Local\\Temp\\clip.png\n")

    monkeypatch.setattr(
        clipboard_image,
        "_run_powershell_clipboard_script",
        fake_run_powershell_clipboard_script,
    )
    monkeypatch.setattr(
        clipboard_image,
        "_wslpath_to_linux",
        lambda _windows_path: Path(image_path),
    )
    monkeypatch.setattr(clipboard_image, "_new_clipboard_image_path", lambda: secure_path)

    pasted = clipboard_image._paste_clipboard_image_with_wsl_powershell()

    assert pasted.path == secure_path
    assert pasted.width == 4
    assert pasted.height == 5
    assert not image_path.exists()
