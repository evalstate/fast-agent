"""Output routing and tool visibility contracts for output-only scrollback."""

from __future__ import annotations

import asyncio
import io
import os
import sys
from contextlib import ExitStack, suppress
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from fast_agent.config import LoggerSettings, Settings, TUISettings
from fast_agent.core.agent_app import AgentApp
from fast_agent.core.logging.events import Event
from fast_agent.core.logging.transport import AsyncEventBus, NoOpTransport
from fast_agent.event_progress import ProgressAction
from fast_agent.ptc.prompt import PTC_TOOL_NAME
from fast_agent.ui.console import console, error_console
from fast_agent.ui.display_suppression import display_tools_enabled
from fast_agent.ui.live.one_shot import one_shot_scrollback
from fast_agent.ui.live.stream_renderer import strip_ansi

if TYPE_CHECKING:
    from pathlib import Path
    from typing import TextIO

    from fast_agent.interfaces import AgentProtocol


def _agent(*, show_tools: bool = True) -> AgentProtocol:
    config = Settings(
        logger=LoggerSettings(show_tools=show_tools), tui=TUISettings(detail="detail")
    )
    return cast(
        "AgentProtocol",
        SimpleNamespace(name="agent", display=object(), context=SimpleNamespace(config=config)),
    )


@pytest.mark.asyncio
async def test_one_shot_keeps_minimal_receipt_when_interactive_none_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.ui.live.stream_renderer import DisclosureLevel, GlyphMode, PrimaryStreamRenderer

    agent = cast(
        "AgentProtocol",
        SimpleNamespace(
            name="agent",
            display=object(),
            context=SimpleNamespace(config=Settings(tui=TUISettings(detail="none"))),
        ),
    )
    received: list[str] = []
    original_init = PrimaryStreamRenderer.__init__

    def capture_init(
        self: PrimaryStreamRenderer,
        stream: TextIO,
        *,
        cols: int | None = None,
        rows: int | None = None,
        glyph_mode: GlyphMode = "auto",
        no_color: bool | None = None,
        disclosure: DisclosureLevel = "minimal",
        interactive: bool = True,
    ) -> None:
        received.append(disclosure)
        original_init(
            self,
            stream,
            cols=cols,
            rows=rows,
            glyph_mode=glyph_mode,
            no_color=no_color,
            disclosure=disclosure,
            interactive=interactive,
        )

    monkeypatch.setattr(PrimaryStreamRenderer, "__init__", capture_init)
    async with one_shot_scrollback(AgentApp({agent.name: agent}), agent, "Prompt"):
        pass
    assert received == ["minimal"]


def _open_pty(stack: ExitStack) -> tuple[int, TextIO]:
    master, slave = os.openpty()
    stack.callback(os.close, master)
    output = stack.enter_context(os.fdopen(slave, "w", encoding="utf-8"))
    os.set_blocking(master, False)
    return master, output


def _read_pty(master: int) -> str:
    with suppress(BlockingIOError):
        return os.read(master, 8192).decode("utf-8")
    return ""


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "openpty"), reason="requires POSIX PTYs")
@pytest.mark.parametrize("stderr_route", ["file", "other_terminal", "same_terminal"])
async def test_scrollback_respects_stderr_destination(
    stderr_route: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _agent()
    stderr_path = tmp_path / "stderr"
    with ExitStack() as stack, monkeypatch.context() as patch:
        stdout_master, stdout = _open_pty(stack)
        stderr_master = None
        if stderr_route == "same_terminal":
            stderr = stack.enter_context(os.fdopen(os.dup(stdout.fileno()), "w", encoding="utf-8"))
        elif stderr_route == "other_terminal":
            stderr_master, stderr = _open_pty(stack)
        else:
            stderr = stack.enter_context(stderr_path.open("w", encoding="utf-8"))
        patch.setattr(sys, "stdout", stdout)
        patch.setattr(sys, "stderr", stderr)

        async with one_shot_scrollback(AgentApp({agent.name: agent}), agent, "Prompt") as view:
            console.print("ordinary stdout notice")
            error_console.print("diagnostic marker", end="")
            view.finish("Final answer")

        terminal_output = _read_pty(stdout_master)
        assert "Final answer" in terminal_output
        assert "ordinary stdout notice" in terminal_output
        assert ("diagnostic marker" in terminal_output) is (stderr_route == "same_terminal")
        if stderr_master is not None:
            assert "diagnostic marker" in _read_pty(stderr_master)
        if stderr_route == "file":
            assert "diagnostic marker" in stderr_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize("show_tools", [False, True])
async def test_tool_visibility_does_not_suppress_answer(
    show_tools: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdout", output)
    agent = _agent(show_tools=show_tools)
    bus = AsyncEventBus(transport=NoOpTransport())
    monkeypatch.setattr(AsyncEventBus, "get", lambda: bus)
    # Start the progress consumer outside of the turn's tool visibility context.
    await bus.start()
    try:
        async with one_shot_scrollback(AgentApp({agent.name: agent}), agent, "Prompt") as view:
            view.show_tool_call("ordinary_probe", {"arg": "sample"}, tool_call_id="ordinary")
            with view.streaming_assistant_message(name=agent.name) as stream:
                stream.handle_tool_event(
                    "start",
                    {
                        "tool_use_id": "hosted",
                        "tool_name": "web_search",
                        "presentation_family": "web_search",
                    },
                )
                stream.handle_tool_event(
                    "delta",
                    {
                        "tool_use_id": "sandbox",
                        "tool_name": PTC_TOOL_NAME,
                        "chunk": "print('demo')",
                    },
                )
                stream.update("Visible answer")
                stream.finalize("Visible answer")
            view.finish("Visible answer")
            await bus.emit(
                Event(
                    type="info",
                    namespace="fast_agent.tools.shell_runtime",
                    message="shell process lifecycle",
                    data={
                        "data": {
                            "progress_action": ProgressAction.TOOL_PROGRESS,
                            "process_id": "demo-process",
                            "process_status": "running",
                            "process_command": "echo test",
                        }
                    },
                )
            )
            assert bus._queue is not None
            await asyncio.wait_for(bus._queue.join(), timeout=1)
            assert ("demo-process" in view.store.world.background_tasks) is show_tools
    finally:
        await bus.stop()

    assert display_tools_enabled()
    rendered = strip_ansi(output.getvalue())
    assert "Visible answer" in rendered
    for marker in ("ordinary_probe", "searched the web", "print('demo')"):
        assert (marker in rendered) is show_tools, rendered
