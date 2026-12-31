"""Startup-only behavior of the live unified picker."""

from __future__ import annotations

import asyncio
import threading
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import httpx
import pytest

from fast_agent.llm.model_selection import CatalogModelEntry
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.model_picker_sheet import ModelPickerOutcome
from fast_agent.ui.live.sheet_host import InputEvent, KeyEvent, SheetStep
from fast_agent.ui.live.startup_model_picker import StartupModelPickerApp
from fast_agent.ui.model_picker_common import ModelPickerSnapshot, ProviderOption
from fast_agent.ui.model_picker_state import ModelPickerController, StartupSession
from fast_agent.ui.sheet_primitives import SheetFrame

if TYPE_CHECKING:
    from collections.abc import Callable

_MODEL = "anthropic.claude-sonnet-4-5"


def _controller() -> ModelPickerController:
    provider = ProviderOption(
        provider=Provider.ANTHROPIC,
        active=True,
        curated_entries=(CatalogModelEntry(alias="sonnet", model=_MODEL, current=True),),
    )
    return ModelPickerController(ModelPickerSnapshot((provider,), {}), unified=True)


def _session(session_id: str = "session-new", *, hours_ago: int = 1) -> StartupSession:
    return StartupSession(
        session_id,
        f"Conversation {session_id}",
        datetime.now(UTC) - timedelta(hours=hours_ago),
        _MODEL,
    )


@pytest.mark.asyncio
async def test_resume_is_pinned_only_in_unfiltered_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(lambda _: httpx.Response(404))
    )
    controller = _controller()
    previous = _session()
    app = StartupModelPickerApp(controller, load_session=lambda: previous)
    async with app.run_test(size=(110, 22)) as pilot:
        await app.workers.wait_for_complete()
        header = str(app.startup.render())
        assert "↑ Resume previous" in header
        assert previous.title in header
        assert _MODEL in header
        assert "1h ago" in header
        first_row = app.sheet.frame().rows[0].key

        await pilot.press("up", "up", "up")
        assert app.sheet.frame().echo == "--resume session-new"
        await pilot.press("down")
        frame = app.sheet.frame()
        assert frame.rows[frame.cursor].key == first_row

        await pilot.press("up", "escape")
        assert app.sheet.frame().cursor == 0
        await pilot.press("s", "up", "ctrl+r")
        assert "Resume previous" not in str(app.startup.render())
        assert app.sheet.frame().cursor == 0
        assert not app.host.closed

        await pilot.press("escape", "right", "up", "ctrl+r")
        assert "Resume previous" not in str(app.startup.render())
        assert not app.host.closed
        await pilot.press("left", "ctrl+r")
    assert app.return_value == previous


@pytest.mark.asyncio
async def test_all_sessions_is_lazy_and_can_resume_an_older_target() -> None:
    controller = _controller()
    previous = _session()
    older = _session("session-older", hours_ago=4)
    started = threading.Event()
    release = threading.Event()

    def read_sessions() -> tuple[StartupSession, ...]:
        started.set()
        release.wait(5)
        return (previous, older)

    app = StartupModelPickerApp(
        controller, load_session=lambda: previous, load_sessions=read_sessions
    )
    async with app.run_test(size=(110, 22)) as pilot:
        await app.workers.wait_for_complete()
        assert not started.is_set()
        await pilot.press("s", "ctrl+o")
        await asyncio.to_thread(started.wait, 3)
        assert started.is_set()
        assert app.sheet.frame().empty_message == "Loading sessions…"
        await pilot.press("escape")
        assert controller.query == "s"
        release.set()

        await pilot.press("ctrl+o")
        async with asyncio.timeout(3):
            while not app.sheet.frame().rows:
                await pilot.pause(0.01)
        frame = app.sheet.frame()
        assert frame.summary == "All sessions"
        assert [row.label for row in frame.rows] == [previous.title, older.title]
        assert frame.rows[1].meta == _MODEL
        await pilot.press("down", "enter")
    assert app.return_value == older


@pytest.mark.asyncio
async def test_startup_uses_connection_child_async_result(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = "temporary-test-model?context_window=4096"

    class FakeConnection:
        def __init__(self, **_kwargs: object) -> None:
            self.finish: Callable[[str | None], None]

        def set_finish_callback(self, finish: Callable[[str | None], None]) -> None:
            self.finish = finish

        def frame(self) -> SheetFrame:
            return SheetFrame(title="Fake connection")

        def handle(self, event: InputEvent) -> SheetStep[str]:
            async def finish() -> None:
                await asyncio.sleep(0)
                self.finish(spec)

            if isinstance(event, KeyEvent) and event.name == "enter":
                return SheetStep(effect=finish)
            return SheetStep()

    monkeypatch.setattr("fast_agent.ui.live.model_connection.ModelConnection", FakeConnection)
    app = StartupModelPickerApp(_controller(), load_session=_session)
    async with app.run_test(size=(110, 22)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.press("+")
        assert app.sheet.frame().title == "Fake connection"
        assert "Resume previous" not in str(app.startup.render())
        await pilot.press("ctrl+r", "enter")
    assert isinstance(app.return_value, ModelPickerOutcome)
    assert app.return_value.resolved_model == spec


@pytest.mark.asyncio
async def test_find_local_inside_connect_does_not_resume_previous_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.port == 8000 and request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "local-demo", "owned_by": "vllm"}]})
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(respond))
    previous = _session()
    app = StartupModelPickerApp(_controller(), load_session=lambda: previous)
    async with app.run_test(size=(96, 18)) as pilot:
        await app.workers.wait_for_complete()
        assert not requests
        await pilot.press("f4")
        await pilot.pause()
        assert requests
        await pilot.press("ctrl+r", "down", "down", "enter")
        assert app.sheet.frame().rows[0].label == "local-demo"
        await pilot.press("escape", "home", "enter", "ctrl+r")
        await pilot.pause()
        assert app.sheet.frame().title == "Local servers"
        await pilot.press("enter")
        assert app.sheet.frame().rows[0].label == "local-demo"
        await pilot.press("escape", "escape", "escape", "left", "ctrl+r")
    assert app.return_value == previous
