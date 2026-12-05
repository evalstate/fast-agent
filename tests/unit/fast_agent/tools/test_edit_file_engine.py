from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeGuard

import pytest

from fast_agent.tools.edit_file_engine import (
    EditFileError,
    EditFileResult,
    EditFileSuccess,
    edit_file,
)

if TYPE_CHECKING:
    from pathlib import Path


def _read_text(path: Path) -> str:
    with path.open(encoding="utf-8", newline="") as handle:
        return handle.read()


def _is_success(result: EditFileResult) -> TypeGuard[EditFileSuccess]:
    return result["success"] is True


def _is_error(result: EditFileResult) -> TypeGuard[EditFileError]:
    return result["success"] is False


def _edit(
    tmp_path: Path, content: str | None, old_string: str, new_string: str, **kwargs: Any
) -> tuple[Path, EditFileResult]:
    """Run edit_file on ``target.txt``; ``content=None`` leaves the file missing."""
    target_file = tmp_path / "target.txt"
    if content is not None:
        target_file.write_text(content, encoding="utf-8", newline="")
    result = edit_file(
        target_file,
        display_path="target.txt",
        old_string=old_string,
        new_string=new_string,
        **kwargs,
    )
    return target_file, result


def test_edit_file_reports_missing_file_before_reading(tmp_path: Path) -> None:
    _, result = _edit(tmp_path, None, "before", "after")

    assert _is_error(result)
    assert result["error"] == "file_not_found"


def test_edit_file_creates_missing_file_and_parent_directories(tmp_path: Path) -> None:
    target_file = tmp_path / "nested" / "created.txt"

    result = edit_file(
        target_file,
        display_path="nested/created.txt",
        old_string="",
        new_string="created\n",
    )

    assert _is_success(result)
    assert result["created"] is True
    assert result["replacements"] == 0
    assert _read_text(target_file) == "created\n"


@pytest.mark.parametrize(
    ("content", "old_string", "new_string", "error", "matches"),
    [
        pytest.param(
            "keep\n", "", "replace\n", "file_exists", None, id="creation-refuses-overwrite"
        ),
        pytest.param(
            "one\none\n",
            "one",
            "two",
            "multiple_matches",
            [{"line_start": 1, "line_end": 1}, {"line_start": 2, "line_end": 2}],
            id="multiple-matches-with-locations",
        ),
        pytest.param(
            "aaa",
            "aa",
            "b",
            "multiple_matches",
            [{"line_start": 1, "line_end": 1}, {"line_start": 1, "line_end": 1}],
            id="overlapping-matches-are-ambiguous",
        ),
        pytest.param("keep\n", "keep", "keep", "no_op", None, id="no-op-before-writing"),
    ],
)
def test_edit_file_rejects_without_writing(
    tmp_path: Path,
    content: str,
    old_string: str,
    new_string: str,
    error: str,
    matches: list[dict[str, int]] | None,
) -> None:
    target_file, result = _edit(tmp_path, content, old_string, new_string)

    assert _is_error(result)
    assert result["error"] == error
    if matches is not None:
        assert result["matches"] == matches
    assert _read_text(target_file) == content


@pytest.mark.parametrize(
    ("content", "old_string", "new_string", "expected"),
    [
        pytest.param("aaaa", "aa", "b", "bb", id="non-overlapping-single-pass"),
        pytest.param("aa", "a", "aa", "aaaa", id="does-not-loop-when-new-contains-old"),
    ],
)
def test_edit_file_replace_all(
    tmp_path: Path, content: str, old_string: str, new_string: str, expected: str
) -> None:
    target_file, result = _edit(tmp_path, content, old_string, new_string, replace_all=True)

    assert _is_success(result)
    assert result["created"] is False
    assert _read_text(target_file) == expected
    assert result["replacements"] == 2
    assert result["line_start"] == 1
    assert result["line_end"] == 1
