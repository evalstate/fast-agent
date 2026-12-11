from __future__ import annotations

import asyncio
import io

import pytest
from rich.cells import cell_len

from fast_agent.cli.update_check import format_update_notice
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.runner import _drain_queued_startup_notices
from fast_agent.ui.live.splash.variants.minimal import render_startup_lines
from fast_agent.ui.live.stream_renderer import strip_ansi
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.workbench_app import WorkbenchApp


def test_render_startup_lines_wide_with_update_notice() -> None:
    lines = render_startup_lines(
        cols=90,
        version="0.10.69",
        latest_version="0.10.70",
        update_command="uv tool install -U fast-agent-mcp",
    )
    plains = [line.plain for line in lines]
    joined = "\n".join(plains)

    assert "fast-agent 0.10.69" in plains[0]
    assert "0.10.70 available" in plains[0]
    assert "uv tool install -U fast-agent-mcp" in plains[0]
    assert "enter" in joined
    assert "F3" in joined
    assert "view mode" in joined
    assert "commands" in joined
    assert "agents" in joined
    assert "files" in joined
    assert "? / F1" in joined
    assert all(cell_len(p) <= 90 for p in plains)


def test_render_startup_lines_respects_narrow_short_and_ascii_constraints() -> None:
    narrow = render_startup_lines(cols=34, version="0.10.69")
    assert narrow
    assert all(cell_len(line.plain) <= 34 for line in narrow)
    assert "F3" in "\n".join(line.plain for line in narrow)

    short = render_startup_lines(cols=80, max_rows=4, version="0.10.69")
    assert 1 <= len(short) <= 4
    assert "fast-agent 0.10.69" in short[0].plain
    assert "F3" in "\n".join(line.plain for line in short)

    tiny = render_startup_lines(cols=80, max_rows=1, version="0.10.69")
    assert len(tiny) == 1
    assert "fast-agent 0.10.69" in tiny[0].plain

    ascii_lines = render_startup_lines(
        cols=90,
        version="0.10.69",
        latest_version="0.10.70",
        update_command="uv tool install -U fast-agent-mcp",
        ascii_only=True,
    )
    assert all(line.plain.isascii() for line in ascii_lines)
    assert ">" in ascii_lines[0].plain


def test_drain_queued_startup_notices_extracts_release_update_without_duplicating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.ui import enhanced_prompt
    from fast_agent.ui.prompt import input as prompt_input

    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    combined = "\n".join(
        [
            format_update_notice(latest_version="0.10.70"),
            "Plugin updates: [cyan]demo[/cyan] 1.0 → 1.1",
        ]
    )
    monkeypatch.setattr(prompt_input, "_startup_notices", [combined, "MCP server connected"])
    monkeypatch.setattr(enhanced_prompt, "_startup_notices", [])

    _drain_queued_startup_notices(reducer)

    assert store.world.latest_version == "0.10.70"
    assert store.world.update_command == "uv tool install -U fast-agent-mcp"
    notice_texts = [n.message for n in store.pre_turn_notices]
    assert not any("0.10.70 is available" in msg for msg in notice_texts)
    assert any("Plugin updates:" in msg for msg in notice_texts)
    assert any("MCP server connected" in msg for msg in notice_texts)


@pytest.mark.asyncio
async def test_stream_session_startup_screen_shows_initially_and_disappears_on_first_submit() -> (
    None
):
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    store.world.version = "0.10.69"

    out = io.StringIO()
    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()

    async def fake_turn(text: str) -> None:
        reducer.begin_turn(text, agent_name="assistant")
        reducer.append_prose("Hello back!")
        reducer.end_turn()

    session = StreamSession(
        store,
        submit_turn=fake_turn,
        output_stream=out,
        input_queue=input_q,
        cols=90,
        rows=24,
        no_color=True,
    )

    run_task = asyncio.create_task(session.run())
    try:
        await asyncio.sleep(0.05)
        initial_frame = strip_ansi(out.getvalue())
        assert "fast-agent 0.10.69" in initial_frame
        assert "all shortcuts" in initial_frame
        assert store.show_startup_screen is True

        # Typing before submit keeps the startup screen visible.
        await input_q.put(b"hi")
        await asyncio.sleep(0.05)
        assert store.show_startup_screen is True

        # Submitting the first prompt dismisses the startup screen.
        before_submit_pos = out.tell()
        await input_q.put(b"\r")
        await asyncio.sleep(0.1)
        assert store.show_startup_screen is False
        after_submit = strip_ansi(out.getvalue()[before_submit_pos:])
        assert "Hello back!" in after_submit
        assert "all shortcuts" not in after_submit
    finally:
        session.request_exit()
        await asyncio.wait_for(run_task, timeout=2.0)


@pytest.mark.asyncio
async def test_workbench_startup_screen_shows_initially_and_disappears_on_first_submit() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    store.world.version = "0.10.69"
    store.world.latest_version = "0.10.70"
    store.world.update_command = "uv tool install -U fast-agent-mcp"

    async def fake_send(prompt: str, agent_name: str) -> str:
        reducer.append_prose(f"Echo: {prompt}")
        return f"Echo: {prompt}"

    app = WorkbenchApp(
        send_func=fake_send,
        reducer=reducer,
        store=store,
        default_agent="assistant",
    )
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        startup_widgets = list(app.query("#startup-screen"))
        assert len(startup_widgets) == 1
        rendered = str(startup_widgets[0].render())
        assert "fast-agent 0.10.69" in rendered
        assert "0.10.70 available" in rendered
        assert "all shortcuts" in rendered

        await pilot.press("h", "i", "enter")
        await pilot.pause(0.1)

        assert store.show_startup_screen is False
        assert list(app.query("#startup-screen")) == []


@pytest.mark.asyncio
async def test_workbench_startup_screen_hidden_when_resuming_existing_turns() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    store.world.version = "0.10.69"
    reducer.begin_turn("earlier prompt", agent_name="assistant")
    reducer.append_prose("earlier reply")
    reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="assistant")
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        assert store.show_startup_screen is False
        assert list(app.query("#startup-screen")) == []
