from __future__ import annotations

import asyncio
import io
import sys
from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from pathlib import Path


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
    assert any("ctrl+j" in line and "new line" in line for line in plains)
    assert "F3" in joined
    assert "view mode" in joined
    assert "commands" in joined
    assert "agents" in joined
    assert "files" in joined
    assert "? / F1" in joined
    assert all(cell_len(p) <= 90 for p in plains)


def test_support_link_fits_header_and_defers_to_release_news() -> None:
    from fast_agent.ui.live.stream_renderer import render_text_ansi16

    for cols in (90, 48):
        header = render_startup_lines(cols=cols, version="0.12.0", show_support_link=True)[0]
        assert "GitHub" in header.plain
        assert cell_len(header.plain) <= cols
        assert "https://github.com/evalstate/fast-agent" in render_text_ansi16(header)

    narrow = render_startup_lines(cols=24, version="0.12.0", show_support_link=True)
    assert narrow[0].plain.strip() == "fast-agent 0.12.0"
    update = render_startup_lines(
        cols=120, version="0.12.0", latest_version="0.12.1", show_support_link=True
    )
    assert "0.12.1 available" in update[0].plain
    assert "GitHub" not in update[0].plain


def test_startup_shortcuts_match_multiline_mode() -> None:
    lines = render_startup_lines(cols=90, multiline=True)
    assert any("ctrl+j" in line.plain and "send" in line.plain for line in lines)
    assert any("enter" in line.plain and "new line" in line.plain for line in lines)


def test_startup_context_keeps_directory_name_and_herdr_id_on_narrow_screens() -> None:
    lines = render_startup_lines(
        cols=34,
        cwd="/workspace/長いディレクトリ/project",
        herdr_terminal_id=" t42 ",
        ascii_only=True,
    )
    context = lines[-1].plain
    assert context.strip().startswith("cwd: ...")
    assert "project" in context
    assert context.endswith("herdr: t42")
    assert cell_len(context) <= 34


def test_render_startup_lines_respects_narrow_short_and_ascii_constraints() -> None:
    narrow = render_startup_lines(cols=34, version="0.10.69")
    assert narrow
    assert all(cell_len(line.plain) <= 34 for line in narrow)
    assert "F3" in "\n".join(line.plain for line in narrow)

    short = render_startup_lines(cols=80, max_rows=4, version="0.10.69")
    assert 1 <= len(short) <= 4
    assert "fast-agent 0.10.69" in short[0].plain
    assert "F3" in "\n".join(line.plain for line in short)

    tiny = render_startup_lines(cols=80, max_rows=1, version="0.10.69", cwd="/work")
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
    from fast_agent.ui import startup_notices

    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    combined = "\n".join(
        [
            format_update_notice(latest_version="0.10.70"),
            "Plugin updates: [cyan]demo[/cyan] 1.0 → 1.1",
        ]
    )
    monkeypatch.setattr(startup_notices, "_startup_notices", [combined, "MCP server connected"])

    _drain_queued_startup_notices(reducer)

    assert store.world.latest_version == "0.10.70"
    assert store.world.update_command == "fast-agent update"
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
    store.world.show_support_link = True

    store.world.exec_cwd = "/work/project"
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
        assert "Support fast-agent by starring on GitHub" in initial_frame
        assert "https://github.com/evalstate/fast-agent" in out.getvalue()
        assert initial_frame.index("all shortcuts") < initial_frame.index("cwd: /work/project")
        assert "herdr:" not in initial_frame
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

    store.world.exec_cwd = "/work/project"
    store.world.herdr_terminal_id = "t42"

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
        assert rendered.index("all shortcuts") < rendered.index("cwd: /work/project")
        assert "herdr: t42" in rendered

        store.world.exec_cwd = "/work/agent"
        app.sync_from_store()
        assert "cwd: /work/agent" in str(startup_widgets[0].render())

        store.world.latest_version = ""
        app.sync_from_store()
        assert "GitHub" not in str(startup_widgets[0].render())
        store.world.show_support_link = True
        app.sync_from_store()
        assert "Support fast-agent by starring on GitHub" in str(startup_widgets[0].render())

        await pilot.press("h", "i", "enter")
        await pilot.pause(0.1)

        assert store.show_startup_screen is False
        assert list(app.query("#startup-screen")) == []


@pytest.mark.asyncio
async def test_startup_screen_resync_and_dismiss_before_mount_finishes() -> None:
    store = SessionActivityStore()
    store.startup_dismissed = True
    app = WorkbenchApp(store=store, reducer=ActivityReducer(store))
    async with app.run_test() as pilot:
        store.startup_dismissed = False
        app.sync_from_store()
        store.world.version = "0.10.70"
        app.sync_from_store()
        assert len(app.query("#startup-screen")) == 1
        store.startup_dismissed = True
        app.sync_from_store()
        await pilot.pause()

        assert not app.query("#startup-screen")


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


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX Textual driver")
@pytest.mark.parametrize("launch", ["picker", "missing_server", "resume"])
def test_cli_to_workbench_uses_one_screen(tmp_path: Path, launch: str) -> None:
    """Headless Textual tests bypass terminal ownership and cannot detect flashing."""
    import os
    import pty
    import select
    import subprocess
    import termios
    import time

    (tmp_path / "fastagent.config.yaml").write_text("tui:\n  live: true\n")
    env = {
        "HOME": str(tmp_path),
        "PATH": os.environ["PATH"],
        "TERM": "xterm-256color",
        "OPENAI_API_KEY": "test-only",
        "FAST_AGENT_AUTH_FILE": str(tmp_path / "auth.json"),
        "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring",
    }
    cli = [sys.executable, "-m", "fast_agent.cli", "--no-update-check"]
    args = [*cli, "-x"]
    if launch == "resume":
        subprocess.run(
            [*cli, "--model", "passthrough", "--message", "hello"],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            timeout=15,
        )
        args.append("--resume")
    if launch == "missing_server":
        args.extend(["--servers", "nonexistent"])
    master, slave = pty.openpty()
    termios.tcsetwinsize(slave, (32, 108))
    output = bytearray()

    def read_until(marker: bytes) -> None:
        deadline = time.monotonic() + 15
        while marker not in output:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([master], [], [], remaining)[0]:
                pytest.fail(f"Timed out waiting for {marker!r}: {output[-400:]!r}")
            output.extend(os.read(master, 65536))

    try:
        proc = subprocess.Popen(
            args,
            cwd=tmp_path,
            env=env,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
        )
        try:
            if launch != "resume":
                read_until(b"Choose a model")
                os.write(master, b"\r")
            if launch == "missing_server":
                read_until(b"Server Configuration Error")
                assert b"Starting workbench" in output
                assert output.index(b"\x1b[?1049l") < output.index(b"Server Configuration Error")
                assert proc.wait(timeout=10) != 0
                return
            if launch == "resume":
                read_until(b"passthrough")
                assert b"Choose a model" not in output
                assert b"\x1b[?25l" not in output.split(b"\x1b[?1049h")[0]
            else:
                read_until(b"ctrl+o scrollback")
                assert b"Starting workbench" in output
            assert output.count(b"\x1b[?1049h") == 1
            assert b"\x1b[?1049l" not in output
            assert b"\x1b[2J" not in output
            assert b"Starting local" not in output
            os.write(master, b"\x04")
            read_until(b"\x1b[?1049l")
            assert proc.wait(timeout=10) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    finally:
        os.close(master)
        os.close(slave)
