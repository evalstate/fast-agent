from __future__ import annotations

import os
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from fast_agent.patch.engine import apply_patch


def _read_text(path: Path) -> str:
    with path.open(encoding="utf-8", newline="") as handle:
        return handle.read()


def _run_patch(patch: str, *, base_directory: Path | None = None) -> tuple[str, str]:
    stdout = StringIO()
    stderr = StringIO()
    apply_patch(patch, stdout, stderr, base_directory=base_directory)
    return stdout.getvalue(), stderr.getvalue()


@pytest.mark.parametrize(
    ("original", "hunks", "expected"),
    [
        pytest.param("foo\nbar\n", "@@\n foo\n-bar\n+baz\n", "foo\nbaz\n", id="modifies-content"),
        pytest.param(
            "a\nb\nc\n", "@@\n c\n+d\n*** End of File\n", "a\nb\nc\nd\n", id="end-of-file-anchor"
        ),
        pytest.param(
            "header\nfoo\nold\nfoo\nold\n",
            "@@ foo\n-old\n+new\n",
            "header\nfoo\nnew\nfoo\nold\n",
            id="change-context-disambiguates",
        ),
        pytest.param(
            "import asyncio  # local import \u2013 avoids top\u2011level dep\n",
            "@@\n-import asyncio  # local import - avoids top-level dep\n+import asyncio  # HELLO\n",
            "import asyncio  # HELLO\n",
            id="unicode-dash",
        ),
        pytest.param(
            "def a():\n    pass\n\f\ndef b():\n    return 1\n",
            "@@\n \f\n def b():\n-    return 1\n+    return 2\n",
            "def a():\n    pass\n\f\ndef b():\n    return 2\n",
            id="form-feed-context",
        ),
        pytest.param(
            "line1\nline2\nline3\n",
            "@@\n+after-context\n+second-line\n@@\n line1\n-line2\n-line3\n+line2-replacement\n",
            "line1\nline2-replacement\nafter-context\nsecond-line\n",
            id="pure-addition-chunk-followed-by-removal",
        ),
    ],
)
def test_update_file_hunk_applies_in_place(
    tmp_path: Path, original: str, hunks: str, expected: str
) -> None:
    path = tmp_path / "update.txt"
    path.write_text(original, encoding="utf-8", newline="")

    stdout, stderr = _run_patch(f"*** Begin Patch\n*** Update File: {path}\n{hunks}*** End Patch")

    assert stdout == f"Success. Updated the following files:\nM {path}\n"
    assert stderr == ""
    assert _read_text(path) == expected


def test_update_file_hunk_can_move_file() -> None:
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "src.txt"
        dest = Path(tmp) / "dst.txt"
        src.write_text("line\n", encoding="utf-8", newline="")

        patch = (
            "*** Begin Patch\n"
            f"*** Update File: {src}\n"
            f"*** Move to: {dest}\n"
            "@@\n"
            "-line\n"
            "+line2\n"
            "*** End Patch"
        )

        stdout, stderr = _run_patch(patch)

        assert stdout == f"Success. Updated the following files:\nM {dest}\n"
        assert stderr == ""
        assert not src.exists()
        assert _read_text(dest) == "line2\n"


@pytest.mark.parametrize("move_to", ["same.txt", "sub/../same.txt"])
def test_update_file_hunk_move_to_same_path_preserves_file(move_to: str) -> None:
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base / "sub").mkdir()
        path = base / "same.txt"
        path.write_text("line\n", encoding="utf-8", newline="")

        patch = (
            "*** Begin Patch\n"
            "*** Update File: same.txt\n"
            f"*** Move to: {move_to}\n"
            "@@\n"
            "-line\n"
            "+line2\n"
            "*** End Patch"
        )

        stdout, stderr = _run_patch(patch, base_directory=base)

        assert stdout == f"Success. Updated the following files:\nM {Path(move_to)}\n"
        assert stderr == ""
        assert path.exists()
        assert _read_text(path) == "line2\n"


def test_update_file_hunk_case_only_move_preserves_and_renames_file() -> None:
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        src = base / "readme.txt"
        src.write_text("line\n", encoding="utf-8", newline="")

        patch = (
            "*** Begin Patch\n"
            "*** Update File: readme.txt\n"
            "*** Move to: README.txt\n"
            "@@\n"
            "-line\n"
            "+line2\n"
            "*** End Patch"
        )

        stdout, stderr = _run_patch(patch, base_directory=base)

        assert stdout == "Success. Updated the following files:\nM README.txt\n"
        assert stderr == ""
        assert os.listdir(base) == ["README.txt"]
        assert _read_text(base / "README.txt") == "line2\n"


def test_update_file_hunk_move_to_hardlink_removes_source() -> None:
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        src = base / "src.txt"
        dest = base / "dst.txt"
        src.write_text("line\n", encoding="utf-8", newline="")
        os.link(src, dest)

        patch = (
            "*** Begin Patch\n"
            "*** Update File: src.txt\n"
            "*** Move to: dst.txt\n"
            "@@\n"
            "-line\n"
            "+line2\n"
            "*** End Patch"
        )

        stdout, stderr = _run_patch(patch, base_directory=base)

        assert stdout == "Success. Updated the following files:\nM dst.txt\n"
        assert stderr == ""
        assert not src.exists()
        assert _read_text(dest) == "line2\n"
