"""Exercise public form calls through the real inline terminal host."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from tests.integration.cli.terminal import TIMEOUT
from tests.integration.cli.terminal import cli as _cli  # noqa: F401

if TYPE_CHECKING:
    from tests.integration.cli.terminal import _Cli

pytestmark = pytest.mark.integration


def test_standalone_form_input_validation_and_resize(cli: _Cli) -> None:
    program = """
import json
from fast_agent.human_input.form_fields import FormSchema, choice, integer, string
from fast_agent.human_input.simple_form import form_sync

schema = FormSchema(
    note=string("Note", max_length=256),
    count=integer("Copies", minimum=2),
    mode=choice(["on", "off", "plain", "none"], title="Mode"),
).required("note", "count", "mode")
print("ANSWER", json.dumps(form_sync(schema, title="Request copies")))
"""
    with cli.program(sys.executable, "-c", program) as tty:
        tty.expect(b"Request copies")
        # The same aliases exercised in the PR #1216 review, plus Shift+Enter,
        # unambiguous Ctrl+M and plain Enter in Ctrl+T text-editing mode.
        tty.send(b"one\ntwo\x1b\rthree\x1b\nfour\x1b[13;66ufive\x1b[109;5usix\x14\rseven\x14")
        tty.expect(b"seven")
        mark = len(tty.output)
        tty.resize(cols=48, rows=14)
        tty.expect(b"seven", start=mark)
        tty.send(b"\t1\tplain\r")
        tty.expect(b"1 field needs attention")
        tty.send(b"\x153\r")
        tty.finish()
        assert (
            r'ANSWER {"note": "one\ntwo\nthree\nfour\nfive\nsix\nseven", "count": 3, "mode": "plain"}'
            in tty.visible()
        )
        tty.assert_primary_screen()


def test_standalone_decline_cancel_and_disable_server(cli: _Cli) -> None:
    program = """
import asyncio
from fast_agent.human_input.simple_form import form_sync
from fast_agent.ui.elicitation_form import ElicitationForm

async def main():
    # Synchronous use in an unrelated running loop gets its own terminal worker.
    print("nested", form_sync({"properties": {}}, title="Nested form"), flush=True)
    for server in ("one", "two", "three"):
        prompt = ElicitationForm({"properties": {}}, "Continue?", "demo", server)
        print(server, await prompt.run_async(), flush=True)

asyncio.run(main())
"""
    with cli.program(sys.executable, "-c", program) as tty:
        tty.expect(b"Nested form")
        tty.send(b"\r")
        tty.expect(b"nested {}")
        tty.expect(b"one needs input")
        tty.send(b"\x04")
        tty.expect(b"one ('decline', None)")
        tty.expect(b"two needs input")
        tty.send(b"\x1b")
        tty.expect(b"two ('cancel', None)")
        tty.expect(b"three needs input")
        tty.send(b"\x18")
        tty.expect(b"again to disable prompts from three")
        tty.send(b"\x18")
        tty.finish()
        assert "three ('disable', None)" in tty.visible()
        tty.assert_primary_screen()


def test_non_interactive_form_does_not_consume_piped_input(cli: _Cli) -> None:
    program = """
import sys
from fast_agent.human_input.simple_form import form_sync

print(form_sync({"properties": {"a": {"type": "string"}}}), sys.stdin.read())
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=cli.cwd,
        env=cli.env,
        input="piped data",
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=True,
    )
    assert result.stdout == "None piped data\n"
