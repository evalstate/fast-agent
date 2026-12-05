from __future__ import annotations

import pytest

from fast_agent.utils import shell_detection

CMD = r"C:\Windows\System32\cmd.exe"


def _platform(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    *,
    available: dict[str, str] | None = None,
    **env: str | None,
) -> None:
    """Simulate ``system`` with only ``available`` executables on PATH and the given env."""
    monkeypatch.setattr(shell_detection.platform, "system", lambda: system)
    executables = available or {}
    monkeypatch.setattr(shell_detection.shutil, "which", lambda name: executables.get(name))
    for name, value in env.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def test_default_shell_command_prefers_windows_candidate(monkeypatch) -> None:
    pwsh = r"C:\Program Files\PowerShell\7\pwsh.exe"
    _platform(monkeypatch, "Windows", available={"pwsh": pwsh}, COMSPEC=CMD)

    assert shell_detection.default_shell_command() == pwsh


def test_default_shell_command_uses_comspec_when_no_windows_candidate(monkeypatch) -> None:
    _platform(monkeypatch, "Windows", COMSPEC=CMD)

    assert shell_detection.default_shell_command() == CMD


@pytest.mark.parametrize(
    ("shell_name", "env_template"),
    [
        pytest.param("custom-sh", "{path}", id="shell-env"),
        pytest.param("custom-sh", " {path} ", id="strips-shell-env"),
        pytest.param("custom sh", ' " {path} " ', id="strips-quoted-shell-env"),
    ],
)
def test_shell_runtime_info_uses_shell_env_on_posix(
    monkeypatch, tmp_path, shell_name: str, env_template: str
) -> None:
    shell_path = tmp_path / shell_name
    shell_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(shell_detection.platform, "system", lambda: "Linux")
    monkeypatch.setenv("SHELL", env_template.format(path=shell_path))

    assert shell_detection.shell_runtime_info() == {"name": shell_name, "path": str(shell_path)}


def test_posix_shell_detection_uses_first_available_candidate(monkeypatch) -> None:
    _platform(monkeypatch, "Linux", available={"zsh": "/usr/bin/zsh"}, SHELL=None)

    assert shell_detection.default_shell_command() == "/usr/bin/zsh"
    assert shell_detection.shell_runtime_info() == {"name": "zsh", "path": "/usr/bin/zsh"}


def test_shell_runtime_info_falls_back_to_generic_sh(monkeypatch) -> None:
    _platform(monkeypatch, "Linux", SHELL=None)

    assert shell_detection.shell_runtime_info() == {"name": "sh", "path": None}


@pytest.mark.parametrize(
    ("comspec", "expected_path"),
    [
        pytest.param(CMD, CMD, id="windows-basename-for-comspec"),
        pytest.param(" ", "cmd.exe", id="default-cmd-when-comspec-blank"),
        pytest.param(
            r'"C:\Program Files\Shell\cmd.exe"',
            r"C:\Program Files\Shell\cmd.exe",
            id="strips-quoted-comspec",
        ),
    ],
)
def test_windows_shell_runtime_info_uses_comspec(
    monkeypatch, comspec: str, expected_path: str
) -> None:
    _platform(monkeypatch, "Windows", COMSPEC=comspec)

    assert shell_detection.shell_runtime_info() == {"name": "cmd.exe", "path": expected_path}
