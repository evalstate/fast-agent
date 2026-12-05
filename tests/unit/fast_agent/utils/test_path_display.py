from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from fast_agent.utils.path_display import (
    fit_path_for_display,
    format_home_relative_path,
    format_parent_current_path,
    format_relative_path,
    format_working_directory,
    left_truncate_with_ellipsis,
)


def test_format_relative_path_prefers_cwd_relative_path() -> None:
    cwd = Path("/tmp/project")

    assert format_relative_path(cwd / "src/app.py", cwd=cwd) == "src/app.py"


def test_format_relative_path_uses_absolute_path_outside_cwd() -> None:
    assert format_relative_path(Path("/opt/app.py"), cwd=Path("/tmp/project")) == "/opt/app.py"


def test_format_home_relative_path_prefers_tilde_path_under_home() -> None:
    home = Path("/tmp/home")

    assert format_home_relative_path(home / "fast-agent/config.yaml", home=home) == (
        "~/fast-agent/config.yaml"
    )


def test_format_home_relative_path_displays_home_directory_as_tilde() -> None:
    home = Path("/tmp/home")

    assert format_home_relative_path(home, home=home) == "~"


def test_format_home_relative_path_keeps_expanded_path_outside_home() -> None:
    assert format_home_relative_path(Path("/opt/config.yaml"), home=Path("/tmp/home")) == (
        "/opt/config.yaml"
    )


def test_format_working_directory_names_current_directory() -> None:
    assert format_working_directory(Path("/tmp/project"), cwd=Path("/tmp/project")) == "tmp/project"


def test_format_working_directory_keeps_relative_child_directory() -> None:
    cwd = Path("/tmp/project")

    assert format_working_directory(cwd / "subdir", cwd=cwd) == "subdir"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permits deleting the process cwd")
def test_path_display_falls_back_to_absolute_path_when_process_cwd_is_deleted(
    tmp_path: Path,
) -> None:
    previous_cwd = Path.cwd()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    displayed_path = workspace / "src/app.py"

    try:
        os.chdir(workspace)
        shutil.rmtree(workspace)
        workspace.mkdir()

        assert format_relative_path(displayed_path) == str(displayed_path)
        assert format_working_directory(workspace) == str(workspace)
    finally:
        os.chdir(previous_cwd)


@pytest.mark.parametrize(
    ("value", "width", "ellipsis", "expected"),
    [
        ("superlongcurrent", 8, "…", "…current"),
        ("superlongcurrent", 1, "…", "…"),
        ("current", 10, "…", "current"),
        ("superlongcurrent", 8, "...", "...rrent"),
        ("superlongcurrent", 2, "...", ".."),
    ],
)
def test_left_truncate_with_ellipsis(value: str, width: int, ellipsis: str, expected: str) -> None:
    assert left_truncate_with_ellipsis(value, width, ellipsis=ellipsis) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("parent/current", "parent/current"),
        ("current", "current"),
        ("", ""),
        ("  parent/current  ", "parent/current"),
        ("   ", ""),
        (r"C:\Users\me\file.txt", "me/file.txt"),
    ],
)
def test_format_parent_current_path(value: str, expected: str) -> None:
    assert format_parent_current_path(value) == expected


@pytest.mark.parametrize(
    ("value", "width", "expected"),
    [
        ("parent/current", 20, "parent/current"),
        ("very-long-parent/current", 7, "current"),
        ("parent/superlongcurrent", 8, "…current"),
        ("", 10, ""),
        ("  parent/current  ", 20, "parent/current"),
        ("   ", 10, ""),
        (r"C:\very-long-parent\current", 7, "current"),
        (r"C:\parent\superlongcurrent", 8, "…current"),
    ],
)
def test_fit_path_for_display(value: str, width: int, expected: str) -> None:
    assert fit_path_for_display(value, width) == expected
