from __future__ import annotations

import asyncio
import io
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from fast_agent.cli.runtime.agent_setup import _early_workbench_status
from fast_agent.config import LoggerSettings, Settings, TUISettings
from fast_agent.config.mcp import MCPServerSettings
from fast_agent.core.logging.events import Event
from fast_agent.core.logging.listeners import EventListener
from fast_agent.core.logging.transport import AsyncEventBus
from fast_agent.event_progress import ProgressAction
from fast_agent.ui.console import console, error_console
from fast_agent.ui.live.startup_workbench import startup_workbench
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.startup_screen import (
    startup_screen,
    startup_screen_pending,
    startup_screen_scope,
)


def _make_request(
    *,
    mode: str = "interactive",
    is_repl: bool = True,
    server_list: list[str] | None = None,
    startup_mcp_servers: dict[str, MCPServerSettings] | None = None,
) -> Any:
    return SimpleNamespace(
        mode=mode,
        is_repl=is_repl,
        server_list=server_list,
        startup_mcp_servers=startup_mcp_servers,
    )


def _make_fast(
    *,
    agent_servers: list[str] | None = None,
    config_servers: dict[str, dict[str, Any]] | None = None,
) -> Any:
    agents = {
        "agent": {
            "config": SimpleNamespace(servers=list(agent_servers or ())),
        }
    }
    return SimpleNamespace(
        agents=agents,
        config={"mcp": {"servers": config_servers or {}}},
        app=SimpleNamespace(context=SimpleNamespace(server_registry=None)),
    )


def test_early_workbench_status_gating() -> None:
    with startup_screen_scope():
        screen = startup_screen.get()
        assert screen is not None
        screen.expecting_workbench = True

        # No MCP servers
        assert _early_workbench_status(_make_fast(), _make_request()) == "Starting agent"

        # Stdio startup server via request.startup_mcp_servers
        stdio_cfg = MCPServerSettings(transport="stdio", command="echo")
        req_stdio = _make_request(
            server_list=["local"],
            startup_mcp_servers={"local": stdio_cfg},
        )
        assert _early_workbench_status(_make_fast(), req_stdio) == "Connecting tools"

        # Stdio server in fast.config
        fast_cfg_stdio = _make_fast(
            agent_servers=["fs"],
            config_servers={"fs": {"transport": "stdio", "load_on_start": True}},
        )
        assert _early_workbench_status(fast_cfg_stdio, _make_request()) == "Connecting tools"

        # Remote servers authenticate inside the workbench, so they start there too
        http_cfg = MCPServerSettings(transport="http", url="https://example.com/mcp")
        req_mixed = _make_request(
            server_list=["local", "remote"],
            startup_mcp_servers={"local": stdio_cfg, "remote": http_cfg},
        )
        assert _early_workbench_status(_make_fast(), req_mixed) == "Connecting tools"

        url_only = _make_fast(
            agent_servers=["remote"],
            config_servers={"remote": {"url": "https://example.com/mcp"}},
        )
        assert _early_workbench_status(url_only, _make_request()) == "Connecting tools"

        # load_on_start=False only
        deferred = _make_fast(
            agent_servers=["fs"],
            config_servers={"fs": {"transport": "stdio", "load_on_start": False}},
        )
        assert _early_workbench_status(deferred, _make_request()) == "Starting agent"

        # provider-managed only
        provider_only = _make_fast(
            agent_servers=["p"],
            config_servers={"p": {"transport": "http", "management": "provider"}},
        )
        assert _early_workbench_status(provider_only, _make_request()) == "Starting agent"

        # Unknown server
        assert (
            _early_workbench_status(
                _make_fast(agent_servers=["missing"]),
                _make_request(),
            )
            is None
        )

        # expecting_workbench=False
        screen.expecting_workbench = False
        assert _early_workbench_status(_make_fast(), req_stdio) is None


@pytest.fixture
def headless(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use real Textual mount/shutdown and exercise the normal startup ownership contract."""
    original = WorkbenchApp.run_async

    async def run(self: WorkbenchApp, **kwargs: Any) -> str | None:
        return await original(self, headless=True, **kwargs)

    monkeypatch.setattr(WorkbenchApp, "run_async", run)
    monkeypatch.setattr(
        "fast_agent.ui.live.startup_workbench.prepare_live_terminal", lambda _settings, _app: None
    )


@pytest.mark.asyncio
async def test_startup_workbench_handoff_lifecycle(headless: None) -> None:
    settings = Settings(
        tui=TUISettings(detail="calm"), logger=LoggerSettings(code_theme="ansi_dark")
    )
    with startup_screen_scope():
        initial_stdout = sys.stdout
        loop = asyncio.get_running_loop()
        original_factory = loop.get_task_factory()
        async with startup_workbench(default_agent="main", settings=settings) as wb:
            assert wb.app.disclosure == "calm"
            assert wb.app.theme == "ansi-dark"
            # Textual must not change task scheduling for the agent and MCP runtime.
            assert loop.get_task_factory() is original_factory
            assert wb.stdout is initial_stdout
            assert wb.app.is_connecting
            assert startup_screen_pending()
            console.print("benign startup notice")
            assert any("benign startup notice" in n.message for n in wb.app.store.pre_turn_notices)
            wb.stop_capture()
            wb.adopt()
            assert not startup_screen_pending()

            # After adoption, app exit no longer cancels the caller.
            wb.app.exit("ctrl_d")
            assert await wb.task == "ctrl_d"
        assert sys.stdout is initial_stdout
        assert loop.get_task_factory() is original_factory


@pytest.mark.asyncio
async def test_startup_workbench_early_exit_cancels_init_and_exits_cleanly(headless: None) -> None:
    with startup_screen_scope(), pytest.raises(SystemExit) as exc:
        async with startup_workbench(default_agent="main") as wb:
            wb.app.exit("ctrl_c")
            await asyncio.wait_for(asyncio.Event().wait(), timeout=3)
    assert exc.value.code == 0
    owner = asyncio.current_task()
    assert owner is not None and not owner.cancelling()


@pytest.mark.asyncio
async def test_external_cancellation_is_not_user_exit(headless: None) -> None:
    async def run() -> None:
        async with startup_workbench(default_agent="main"):
            owner = asyncio.current_task()
            assert owner is not None
            owner.cancel()
            await asyncio.sleep(0)

    with startup_screen_scope(), pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(run())


@pytest.mark.asyncio
async def test_failure_without_input_exits_and_replays_stderr(
    headless: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with startup_screen_scope(), pytest.raises(SystemExit) as exc:
        async with startup_workbench(default_agent="main") as wb:
            error_console.print("Server Initialization Error: boom")
            raise SystemExit(1)
    assert exc.value.code == 1
    assert wb.task.done()
    assert "Server Initialization Error: boom" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_startup_status_names_the_connecting_server(headless: None) -> None:
    def progress(action: ProgressAction, **data: str) -> Event:
        return Event(
            type="info",
            namespace="test",
            message="progress",
            data={"data": {"progress_action": action, **data}},
        )

    with startup_screen_scope():
        async with startup_workbench(default_agent="main") as wb:
            wb.capture_prompts()
            bus = AsyncEventBus.get()
            listener = next(
                value for name, value in bus.listeners.items() if name.startswith("startup-status-")
            )
            assert isinstance(listener, EventListener)

            await listener.handle_event(progress(ProgressAction.CONNECTING, server_name="hf_co"))
            assert "connecting hf_co" in _status_bar(wb.app)
            await listener.handle_event(progress(ProgressAction.INITIALIZED))
            assert "starting agent" in _status_bar(wb.app)

            wb.stop_capture()
            assert listener not in bus.listeners.values()
            wb.adopt()
            wb.app.exit("ctrl_d")
            await wb.task


def _status_bar(app: WorkbenchApp) -> str:
    # The label is deliberately withheld for fast launches.
    app._startup_started_at -= 10
    return app._render_keybar(cols=120).plain


@pytest.mark.asyncio
async def test_startup_login_signals_herdr_while_textual_captures_stdout(
    headless: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.integrations import herdr_lifecycle
    from fast_agent.mcp.oauth_client import _capture_pasted_oauth_callback, _OAuthCallbackContext
    from fast_agent.mcp.oauth_prompt import (
        OAuthCallbackPromptRequest,
        use_live_oauth_callback_prompt,
    )

    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    terminal = Terminal()
    monkeypatch.setattr(sys, "stdout", terminal)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("FAST_AGENT_DISABLE_PROGRAM_STATUS", raising=False)

    async def prompt(request: OAuthCallbackPromptRequest) -> str:
        assert "7501;state=blocked:app=fast-agent:kind=auth" in terminal.getvalue()
        return request.redirect_uri + "?code=test&state=state"

    context = _OAuthCallbackContext(
        event_handler=None,
        server_name="startup",
        emit_console_output=False,
        abort_event=None,
        selected_redirect_port=3030,
        redirect_path="/callback",
        allow_paste_fallback=True,
    )
    herdr_lifecycle._reset_for_tests()
    try:
        with startup_screen_scope():
            async with startup_workbench(default_agent="main"):
                with use_live_oauth_callback_prompt(prompt):
                    await _capture_pasted_oauth_callback(context)
                assert "7501;state=working:app=fast-agent" in terminal.getvalue()
    finally:
        herdr_lifecycle._reset_for_tests()
