"""Live progress is driven by connection transitions, even outside a model turn."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from fast_agent.mcp.aggregator_status import ServerStatus
from fast_agent.mcp.server_lifecycle import StartupFailure
from fast_agent.mcp.stdio_startup import observe_stdio_startups, track_stdio_startup
from fast_agent.ui.live.chrome import ChromeStatic
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.picker_sheets import McpServerSheet
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.workbench_app import WorkbenchApp


def test_stdio_transitions_notify_once_and_do_not_mutate_prior_frames() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    frames = []
    store.subscribe(lambda _: frames.append(store.world.stdio_startups))

    with observe_stdio_startups(reducer.update_stdio_startup):
        with track_stdio_startup("remote", "http") as remote:
            assert remote is None
        with track_stdio_startup("local", "stdio") as first:
            assert first is not None
            first.record_stderr("Downloading one")
            first.record_stderr("Downloading another")
            first.record_stderr("unrecognized private diagnostic")
            assert len(frames) == 2
            assert not frames[0][0].package_activity
            assert frames[1][0].package_activity == "downloading"
            with track_stdio_startup("local", "stdio"):
                first.record_stderr("Downloaded one")
                assert frames[-1][0] == frames[0][0]
                assert len(frames[-1]) == 2
            assert frames[-1] == frames[0]
        first.record_stderr("Building late")
    assert frames[-1] == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("in_sheet", [False, True])
async def test_slow_idle_retry_updates_visible_status(
    monkeypatch: pytest.MonkeyPatch, in_sheet: bool
) -> None:
    app = WorkbenchApp()
    world = app.store.world
    failed = ServerStatus(
        server_name="missing",
        is_connected=False,
        startup_failure=StartupFailure.from_error(ConnectionError("offline")),
    )
    agent = SimpleNamespace(
        aggregator=SimpleNamespace(cached_server_status=lambda: {"missing": failed})
    )
    app.reducer.sync_mcp_and_ptc(agent)
    assert world.mcp_servers["missing"].state == "failed"
    started = asyncio.Event()
    finish = asyncio.Event()

    async def retry(server: str) -> str:
        with track_stdio_startup(server, "stdio") as startup:
            assert startup is not None
            startup.record_stderr("Installing private-package")
            started.set()
            await finish.wait()
        return "connected"

    with observe_stdio_startups(app.reducer.update_stdio_startup):
        async with app.run_test(size=(110, 26)) as pilot:
            if in_sheet:
                sheet = McpServerSheet(
                    {"missing": failed},
                    reconnect_server=retry,
                    read_startups=lambda: world.stdio_startups,
                )
                task = asyncio.create_task(app.run_sheet(sheet))
                await pilot.pause()
                await pilot.press("r")
            else:
                task = asyncio.create_task(retry("missing"))
            try:
                await asyncio.wait_for(started.wait(), timeout=2)
                await pilot.pause()
                widget = app.query_one(".wb-sheet-body" if in_sheet else "#keybar", ChromeStatic)
                assert widget.display
                assert world.phase == "idle"
                assert "installing" not in str(widget.content)

                # No further MCP events arrive: only the display clock advances.
                now = world.stdio_startups[0].started_at + 5
                monkeypatch.setattr(
                    "fast_agent.ui.live.status_bar.time",
                    SimpleNamespace(time=time.time, monotonic=lambda: now),
                )
                app._on_tick()
                visible = str(widget.content)
                assert "missing" in visible and "installing dependencies (5s)" in visible
                assert "private-package" not in visible
                assert "esc to interrupt" not in visible
                if in_sheet:
                    # A toast hides the keybar but must not stop the visible sheet clock.
                    app.set_toast("Copied")
                now += 1
                app._on_tick()
                assert "installing dependencies (6s)" in str(widget.content)
            finally:
                finish.set()
                await pilot.pause()
                if in_sheet:
                    await pilot.press("escape")
                await asyncio.wait_for(task, timeout=2)
            assert not world.stdio_startups
            assert "installing" not in str(app.query_one("#keybar", ChromeStatic).content)
