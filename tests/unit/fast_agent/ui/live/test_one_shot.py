from __future__ import annotations

import asyncio
import io
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp_types import TextContent

from fast_agent.config import Settings
from fast_agent.core.agent_app import AgentApp
from fast_agent.core.logging.transport import AsyncEventBus
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.ui.live.one_shot import one_shot_scrollback
from fast_agent.ui.progress_display import progress_display
from fast_agent.ui.terminal_streams import supports_one_shot_scrollback

from .test_stream_renderer import RecordingStream, VirtualVT, _assert_hygiene

if TYPE_CHECKING:
    from typing import Protocol

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.ui.console_display import ConsoleDisplay

    class _DisplayAgent(AgentProtocol, Protocol):
        display: ConsoleDisplay


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> tuple[RecordingStream, VirtualVT]:
    terminal = VirtualVT(cols=100, rows=30)
    output = RecordingStream(terminal)
    monkeypatch.setattr(progress_display, "stop", lambda: None)
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("LINES", "30")
    return output, terminal


def _agent(name: str = "agent", **kwargs: Any) -> _DisplayAgent:
    return cast(
        "_DisplayAgent",
        SimpleNamespace(
            name=name, display=object(), context=SimpleNamespace(config=Settings()), **kwargs
        ),
    )


def test_scrollback_capability_depends_only_on_stdout_and_term(
    monkeypatch: pytest.MonkeyPatch, terminal: tuple[RecordingStream, VirtualVT]
) -> None:
    monkeypatch.setattr(sys, "stdout", terminal[0])
    monkeypatch.setattr(sys, "stdin", object())
    monkeypatch.setenv("TERM", "xterm")
    assert supports_one_shot_scrollback()
    monkeypatch.setenv("TERM", "dumb")
    assert not supports_one_shot_scrollback()
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert not supports_one_shot_scrollback()


@pytest.mark.asyncio
async def test_streams_and_seals_only_one_answer(
    terminal: tuple[RecordingStream, VirtualVT], monkeypatch: pytest.MonkeyPatch
) -> None:
    output, vt = terminal
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setattr(sys, "stdin", object())  # An input reader or probe would fail.
    agent = _agent()
    app = AgentApp({agent.name: agent})
    original = agent.display
    async with one_shot_scrollback(app, agent, "One-shot prompt") as view:
        agent.display.show_user_message("One-shot prompt")
        with agent.display.streaming_assistant_message() as stream:
            stream.update("Live answer")
            await asyncio.sleep(0)
            assert "Live answer" in "\n".join(vt.lines)
            stream.update(" is complete")
            stream.finalize("Live answer is complete")
        view.finish("Live answer is complete")

    assert agent.display is original
    assert "\n".join(vt.lines).count("Live answer is complete") == 1
    assert "\n".join(vt.lines).count("One-shot prompt") == 1
    assert "sending" not in "\n".join(vt.lines)
    assert "esc to interrupt" not in output.getvalue()
    assert vt.cursor_visible and vt.autowrap
    _assert_hygiene(output.getvalue(), output.frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("emitted", ["none", "multiblock", "intermediate"])
async def test_fallback_and_multiblock_final(
    terminal: tuple[RecordingStream, VirtualVT], emitted: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    output, vt = terminal
    monkeypatch.setattr(sys, "stdout", output)
    agent = _agent()
    app = AgentApp({agent.name: agent})
    async with one_shot_scrollback(app, agent, "Prompt") as view:
        if emitted == "intermediate":
            await agent.display.show_assistant_message("Intermediate status")
        elif emitted == "multiblock":
            await agent.display.show_assistant_message(
                PromptMessageExtended(
                    role="assistant",
                    content=[
                        TextContent(type="text", text="First text block"),
                        TextContent(type="text", text="Final text block"),
                    ],
                )
            )
        view.finish("Final text block")

    assert "\n".join(vt.lines).count("Final text block") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "final_tail",
    ["Draft tail.", "Draft tail. Final marker.", "Corrected tail. Final marker."],
)
async def test_final_response_reconciles_a_hosted_tool_split(
    terminal: tuple[RecordingStream, VirtualVT], final_tail: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    output, vt = terminal
    monkeypatch.setattr(sys, "stdout", output)
    agent = _agent()
    app = AgentApp({agent.name: agent})
    first = "Pre-search prose."
    async with one_shot_scrollback(app, agent, "Prompt") as view:
        with agent.display.streaming_assistant_message() as stream:
            stream.update(f"{first}\n\n")
            stream.handle_tool_event(
                "start",
                {
                    "tool_use_id": "search",
                    "tool_name": "web_search",
                    "presentation_family": "web_search",
                },
            )
            stream.handle_tool_event("stop", {"tool_use_id": "search"})
            stream.update("Draft tail.")
            await asyncio.sleep(0)
            assert "Draft tail." in "\n".join(vt.lines)
            final_response = f"{first}\n\n{final_tail}"
            stream.finalize(final_response)
        view.finish(final_response)

    text = "\n".join(vt.lines)
    assert text.count(first) == text.count(final_tail) == 1
    if not final_tail.startswith("Draft tail."):
        assert "Draft tail." not in text


@pytest.mark.asyncio
async def test_parallel_results_are_not_interleaved_or_reprinted(
    terminal: tuple[RecordingStream, VirtualVT], monkeypatch: pytest.MonkeyPatch
) -> None:
    output, vt = terminal
    monkeypatch.setattr(sys, "stdout", output)
    first = _agent(
        "first",
        message_history=[
            PromptMessageExtended(
                role="assistant", content=[TextContent(type="text", text="First result")]
            )
        ],
    )
    second = _agent(
        "second",
        message_history=[
            PromptMessageExtended(
                role="assistant", content=[TextContent(type="text", text="Second result")]
            )
        ],
    )
    parallel = _agent("parallel", fan_out_agents=[first, second])
    app = AgentApp({agent.name: agent for agent in (parallel, first, second)})
    async with one_shot_scrollback(app, parallel, "Compare") as view:
        with (
            second.display.streaming_assistant_message(name=second.name) as second_stream,
            first.display.streaming_assistant_message(name=first.name) as first_stream,
        ):
            second_stream.update("Second result")
            first_stream.update("First result")
            await asyncio.sleep(0)
            assert "First result" not in "\n".join(vt.lines)
        await second.display.show_assistant_message("Second result", name=second.name)
        view.show_parallel_results(parallel)

    text = "\n".join(vt.lines)
    assert text.count("First result") == text.count("Second result") == 1
    assert (
        text.index("@first")
        < text.index("First result")
        < text.index("@second")
        < text.index("Second result")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("exception", [RuntimeError, asyncio.CancelledError])
async def test_teardown_on_failure(
    terminal: tuple[RecordingStream, VirtualVT],
    exception: type[BaseException],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output, vt = terminal
    monkeypatch.setattr(sys, "stdout", output)
    agent = _agent()
    app = AgentApp({agent.name: agent})
    original = agent.display
    listeners = set(AsyncEventBus.get().listeners)
    with pytest.raises(exception):
        async with one_shot_scrollback(app, agent, "Prompt"):
            await asyncio.sleep(0)
            with agent.display.streaming_assistant_message() as stream:
                stream.update("Partial output")
                raise exception

    assert agent.display is original
    assert set(AsyncEventBus.get().listeners) == listeners
    assert vt.cursor_visible and vt.autowrap
    _assert_hygiene(output.getvalue(), output.frames)
    frames = len(output.frames)
    await asyncio.sleep(0.03)
    assert len(output.frames) == frames


@pytest.mark.asyncio
async def test_disconnected_tty_does_not_fail_background_redraw(
    terminal: tuple[RecordingStream, VirtualVT], monkeypatch: pytest.MonkeyPatch
) -> None:
    output, _ = terminal
    monkeypatch.setattr(sys, "stdout", output)

    writes = 0

    def disconnected(_text: str) -> int:
        nonlocal writes
        writes += 1
        raise OSError("TTY disconnected")

    monkeypatch.setattr(output, "write", disconnected)
    agent = _agent()
    app = AgentApp({agent.name: agent})
    original = agent.display
    async with one_shot_scrollback(app, agent, "Prompt") as view:
        await asyncio.sleep(0)
        view.finish("Final answer")

    assert writes == 1
    assert agent.display is original
