"""The CLI must resolve missing shell directories before reading a chat prompt."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.integration.cli.terminal import cli as _cli  # noqa: F401

if TYPE_CHECKING:
    from tests.integration.cli.terminal import _Cli

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    ("policy", "reply", "created"),
    [("ask", b"y", True), ("ask", b"", False), ("warn", None, False)],
)
def test_plain_shell_cwd_preflight(
    cli: _Cli, policy: str, reply: bytes | None, created: bool
) -> None:
    (cli.cwd / "fastagent.config.yaml").write_text(
        f"shell_execution:\n  missing_cwd_policy: {policy}\n", encoding="utf-8"
    )
    (cli.cwd / "card.yaml").write_text(
        "name: coder\nmodel: passthrough\nshell: true\ncwd: missing-workspace\n", encoding="utf-8"
    )
    workspace = cli.cwd / "missing-workspace"
    question = b"Create missing shell directories now?"
    with cli.command(
        "go",
        "--quiet",
        "--model",
        "passthrough",
        "--card",
        "card.yaml",
        "--agent",
        "coder",
        "--no-home",
        "--no-subagents",
    ) as tty:
        tty.expect(b"missing-workspace")
        assert not workspace.exists()
        if reply is not None:
            tty.expect(question)
            tty.send(reply + b"\r")
        tty.expect(b"> ")
        assert workspace.is_dir() is created
        tty.send(b"/exit\r")
        tty.finish()
        assert tty.output.count(question) == (1 if reply is not None else 0)
