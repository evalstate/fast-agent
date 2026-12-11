"""Plugins can offer text instead of opening a picker when terminal handoff is unavailable."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fast_agent.command_actions import PluginCommandActionContext, TerminalInteractionUnavailable
from fast_agent.ui.live import terminal_interaction
from fast_agent.ui.live.command_io import LiveCommandIO


def _plugin_result(ctx: PluginCommandActionContext) -> str:
    try:
        with ctx.terminal_interaction():
            pytest.fail("The plugin should not construct a picker without a terminal")
    except TerminalInteractionUnavailable:
        return "text summary"


def test_plugin_fallback_without_terminal_host() -> None:
    ctx = PluginCommandActionContext(command_name="pick", arguments="", agent=Mock(), is_acp=True)
    assert _plugin_result(ctx) == "text summary"


@pytest.mark.parametrize(("platform", "tty"), [("nt", True), ("posix", False)])
def test_live_plugin_fallback_before_host_suspension(
    monkeypatch: pytest.MonkeyPatch, platform: str, tty: bool
) -> None:
    monkeypatch.setattr(
        terminal_interaction, "os", SimpleNamespace(name=platform, isatty=lambda fd: tty)
    )

    @contextmanager
    def suspend():
        pytest.fail("An unsupported terminal must not suspend the live host")
        yield

    io = LiveCommandIO(
        terminal_interaction_callback=lambda: terminal_interaction.terminal_app_session(
            0, 1, suspend()
        )
    )
    ctx = PluginCommandActionContext(
        command_name="pick",
        arguments="",
        agent=Mock(),
        is_tui=True,
        terminal_interaction=io.terminal_interaction,
    )
    assert _plugin_result(ctx) == "text summary"
