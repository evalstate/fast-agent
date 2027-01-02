"""Exercise model references and local llama.cpp through the installed CLI."""

from __future__ import annotations

from contextlib import closing
from typing import TYPE_CHECKING

import pytest
import yaml

from tests.integration.cli.terminal import ALT_ENTER, ALT_LEAVE
from tests.integration.cli.terminal import cli as _cli  # noqa: F401
from tests.support.llamacpp_server import start_llamacpp_server

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tests.integration.cli.terminal import _Cli
    from tests.support.llamacpp_server import LlamaCppServer

pytestmark = pytest.mark.integration

_SECOND_MODEL = "meta-llama/Llama-3.2-3B-Instruct"


@pytest.fixture
def router() -> Iterator[LlamaCppServer]:
    with closing(start_llamacpp_server(router_mode=True)) as server:
        yield server


def test_setup_removes_only_the_selected_reference_and_returns_to_list(cli: _Cli) -> None:
    config = cli.cwd / "fast-agent.yaml"
    config.write_text(
        "model_references:\n  system:\n    fast: gpt-5-mini\n  team:\n    reviewer: gpt-5\n",
        encoding="utf-8",
    )
    with cli.command("model", "setup", "--target", "project", cols=45, rows=18) as tty:
        tty.expect(b"Model references")
        tty.expect(b"chats and cards")
        assert b"Used by" not in tty.output
        original = config.read_bytes()
        tty.send(b"fast")
        tty.expect(b"Current")
        tty.expect(b"remove")
        tty.send(b"x")
        tty.expect(b"No matches")
        tty.send(b"\x7f\x1b[3~")
        tty.expect(b"Remove $system.fast?")
        tty.expect(b"Project config")
        start = len(tty.output)
        tty.send(b"\x1b")
        tty.expect(b"Current", start=start)
        assert config.read_bytes() == original
        tty.send(b"\x1b[3~\r")
        tty.resize(cols=100, rows=30)
        tty.expect(b"1 configured", start=start)
        tty.send(b"done\r")
        tty.finish()
        tty.assert_primary_screen()
    refs = yaml.safe_load(config.read_text(encoding="utf-8"))["model_references"]
    assert "fast" not in refs.get("system", {})
    assert refs["team"]["reviewer"] == "gpt-5"


def test_llamacpp_preview_does_not_autoload_before_write_overlay_only(
    cli: _Cli, router: LlamaCppServer
) -> None:
    with cli.command("model", "llamacpp", "--url", router.base_url) as tty:
        tty.expect(b"llama.cpp models")
        tty.expect(b"75,264")
        tty.send(b"qwen")
        tty.expect(b"1 of 1")
        tty.send(b"\x15llama")
        tty.expect(b"16,384")  # Configured on the unloaded model.
        tty.expect(b"32,768")  # Live result from /props.
        tty.send(b"\t")
        tty.expect(b"llama.cpp actions")
        tty.send(b"k")
        tty.expect(b"for later")
        assert router.state.props_queries == [
            ("unsloth/Qwen3.5-9B-GGUF", "false"),
            (_SECOND_MODEL, "false"),
        ]
        tty.send(b"\r")
        tty.finish()
        tty.assert_primary_screen()
    assert router.state.props_queries[-1] == (_SECOND_MODEL, None)
    (overlay,) = (cli.cwd / ".fast-agent" / "model-overlays").glob("*.yaml")
    saved = yaml.safe_load(overlay.read_text(encoding="utf-8"))
    assert saved["model"] == _SECOND_MODEL
    assert saved["metadata"]["context_window"] == 32768


@pytest.mark.parametrize("mode", ["scrollback", "fullscreen"])
def test_local_model_choice_starts_session_without_writing_an_overlay(
    cli: _Cli, router: LlamaCppServer, mode: str
) -> None:
    with cli.command(
        "local",
        "--no-home",
        "--no-shell",
        "--base-url",
        router.base_url,
        "--live-mode",
        mode,
        "--model",
        cols=45,
        rows=18,
    ) as tty:
        tty.expect(b"session only")
        tty.send(b"llama")
        tty.expect(b"32,768")
        # Both previews run concurrently. The original row can finish last.
        assert (_SECOND_MODEL, "false") in router.state.props_queries
        assert all(autoload == "false" for _, autoload in router.state.props_queries)
        tty.send(b"\r")
        tty.expect(f"Local llama.cpp: {_SECOND_MODEL}".encode())
        tty.expect(b"\x1b]133;B\x07" if mode == "scrollback" else b"\x1b]7501;state=idle")
        assert b"llama.cpp actions" not in tty.output
        tty.send(b"/exit\r")
        tty.finish()
        if mode == "scrollback":
            tty.assert_primary_screen()
        else:
            assert tty.output.count(ALT_ENTER) == tty.output.count(ALT_LEAVE) == 1
    assert not (cli.cwd / ".fast-agent" / "model-overlays").exists()
