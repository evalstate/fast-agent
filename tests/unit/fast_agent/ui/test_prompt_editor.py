from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

import pytest

from fast_agent.ui.prompt.editor import edit_in_external_editor_async


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "edited,exit_code,expected,cursor",
    [
        ("  hello brave world\n", 0, "  hello brave world", 14),
        ("  hello world", 0, "  hello world", 8),
        ("\n", 0, "", 0),
        ("corrupted", 1, "  hello world", 8),
    ],
)
async def test_editor_round_trip(
    tmp_path: Path, edited: str, exit_code: int, expected: str, cursor: int, capsys
) -> None:
    script = tmp_path / "test editor.py"
    draft_path = tmp_path / "draft-path"
    script.write_text(
        """from pathlib import Path
import os
import sys

draft = Path(sys.argv[-1])
assert draft.read_text(encoding="utf-8") == "  hello world"
Path(os.environ["DRAFT_PATH"]).write_text(str(draft), encoding="utf-8")
draft.write_text(os.environ["EDITED"], encoding="utf-8")
sys.exit(int(os.environ["EXIT_CODE"]))
""",
        encoding="utf-8",
    )
    initial = "  hello world"
    outcome = await edit_in_external_editor_async(
        initial,
        cursor=8,
        env={
            **os.environ,
            "VISUAL": shlex.join([sys.executable, str(script)]),
            "EDITOR": "should-not-run",
            "DRAFT_PATH": str(draft_path),
            "EDITED": edited,
            "EXIT_CODE": str(exit_code),
        },
    )
    draft = Path(draft_path.read_text(encoding="utf-8"))
    assert draft.suffix == ".md" and not draft.exists()
    assert outcome.text == expected
    assert outcome.cursor == cursor
    assert outcome.changed == (initial != expected)
    assert outcome.cleared == (expected == "")
    assert outcome.aborted == (exit_code != 0)
    assert outcome.error is None
    assert not any(capsys.readouterr())


@pytest.mark.asyncio
async def test_missing_editor_reports_literal_name_without_writing_to_terminal(capsys) -> None:
    outcome = await edit_in_external_editor_async(
        "keep me", cursor=2, env={"EDITOR": "[missing-editor]"}
    )
    assert outcome.aborted and outcome.text == "keep me" and outcome.cursor == 2
    assert outcome.error and "Editor command '[missing-editor]' not found" in outcome.error
    assert not any(capsys.readouterr())
