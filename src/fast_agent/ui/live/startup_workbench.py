"""Own the early fullscreen composer until the live runner takes over."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import ExitStack, asynccontextmanager, suppress
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from fast_agent.config import get_settings
from fast_agent.core.logging.listeners import EventListener, convert_log_event
from fast_agent.core.logging.transport import AsyncEventBus
from fast_agent.event_progress import ProgressAction
from fast_agent.llm.model_display_name import format_model_display_name
from fast_agent.mcp.stdio_startup import observe_stdio_startups
from fast_agent.ui.console import capture_console_for_live
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.runner import prepare_live_terminal, prepare_workbench_size, run_workbench
from fast_agent.ui.live.styles import sanitize_display_text
from fast_agent.ui.startup_screen import startup_screen
from fast_agent.ui.terminal_streams import is_tty_stream, use_tty_control_stream

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from fast_agent.config import Settings
    from fast_agent.core.exceptions import ServerInitializationError
    from fast_agent.core.logging.events import Event
    from fast_agent.ui.live.model import LifecycleNoticeItem
    from fast_agent.ui.live.workbench_app import WorkbenchApp


class _StartupStatusListener(EventListener):
    """Name the MCP server being connected while the composer waits."""

    def __init__(self, app: WorkbenchApp) -> None:
        self.app = app

    async def handle_event(self, event: Event) -> None:
        progress = convert_log_event(event)
        if progress is None:
            return
        if progress.action == ProgressAction.CONNECTING and progress.server_name:
            name = sanitize_display_text(progress.server_name, preserve_newlines=False)
            self.app.set_startup_status(f"Connecting {name}")
        elif progress.action == ProgressAction.INITIALIZED:
            self.app.set_startup_status("Starting agent")


class StartupWorkbench:
    """A single Textual app task shared by CLI initialization and the live runner."""

    def __init__(self, app: WorkbenchApp) -> None:
        self.app = app
        self.stdout = sys.stdout
        self.capture = ExitStack()
        self.task: asyncio.Task[str | None]
        self.server_failure: LifecycleNoticeItem | None = None

    def report_server_error(self, error: ServerInitializationError) -> None:
        """Lead with the process's last diagnostic, not just 'Connection closed'."""
        from fast_agent.mcp.failures import redact_mcp_failure_text, startup_failure_diagnostic

        name = sanitize_display_text(error.server_name or "", preserve_newlines=False)
        title = (
            f"MCP server '{redact_mcp_failure_text(name)}' failed to start"
            if name
            else "MCP server failed to start"
        )
        reason, details = startup_failure_diagnostic(error)
        self.server_failure = self.app.reducer.add_notice(
            "error", f"{title}\n{details}", compact_message=f"{title}\n{reason}"
        )

    def capture_prompts(self) -> None:
        """Use the mounted workbench for questions during MCP initialization."""
        from fast_agent.human_input.elicitation_handler import use_live_elicitation_prompt
        from fast_agent.mcp.oauth_prompt import use_live_oauth_callback_prompt

        controller = self.app.controller
        bus = AsyncEventBus.get()
        listener = f"startup-status-{id(self):x}"
        bus.add_listener(listener, _StartupStatusListener(self.app))
        self.capture.callback(bus.remove_listener, listener)
        self.capture.enter_context(use_live_elicitation_prompt(controller.handle_elicitation))
        self.capture.enter_context(
            use_live_oauth_callback_prompt(controller.handle_oauth_callback_prompt)
        )

    def stop_capture(self) -> None:
        """Release temporary console and prompt handlers before the runner installs its own."""
        self.capture.close()

    def adopt(self) -> None:
        """The live runner now awaits the app directly; exit must not cancel it."""
        screen = startup_screen.get()
        assert screen is not None
        screen.workbench = None
        screen.expecting_workbench = False


@asynccontextmanager
async def startup_workbench(
    *,
    default_agent: str,
    status: str = "Starting agent",
    model: str | None = None,
    settings: Settings | None = None,
) -> AsyncGenerator[StartupWorkbench]:
    """Mount before agent startup without moving initialization out of its owning task."""
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    screen = startup_screen.get()
    owner = asyncio.current_task()
    assert screen is not None and owner is not None
    if settings is None:
        settings = get_settings()
    prepare_workbench_size()
    store = SessionActivityStore()
    with suppress(PackageNotFoundError):
        store.world.version = version("fast-agent-mcp")
    with suppress(OSError):
        store.world.exec_cwd = os.getcwd()
    store.world.herdr_terminal_id = os.environ.get("HC_TERMINAL_ID")
    reducer = ActivityReducer(
        store,
        tools_expand=settings.tui.tools_expand,
        reasoning_mode=settings.tui.reasoning,
    )
    # A display-only preview. Session hydration supplies the authoritative
    # model; don't resolve aliases or initialize a provider to draw frame zero.
    if model and "://" not in model and "," not in model:
        label = format_model_display_name(model)
        if label:
            reducer.set_model(sanitize_display_text(label, preserve_newlines=False), notify=False)
            if model.startswith(("copilot.", "copilot/")):
                store.world.model_source = "copilot"
            elif model.startswith(("codexresponses.", "codexresponses/")):
                store.world.model_source = "codex"
    app = WorkbenchApp(
        connecting=True,
        startup_status=status,
        store=store,
        reducer=reducer,
        default_agent=default_agent,
        settings=settings,
    )
    app.disclosure = settings.tui.detail
    prepare_live_terminal(settings, app)
    startup = StartupWorkbench(app)
    errors: list[str] = []
    ready = asyncio.Event()
    exited = False

    def capture(line: str, is_error: bool) -> None:
        if is_error:
            errors.append(line)
        reducer.add_notice("warning" if is_error else "info", line)

    def on_exit(_task: asyncio.Task[str | None]) -> None:
        nonlocal exited
        if screen.workbench is startup and not owner.cancelling():
            exited = owner.cancel()

    # Keep Herdr status visible during login, before the live runner takes over.
    startup.capture.enter_context(use_tty_control_stream(startup.stdout))
    startup.capture.enter_context(capture_console_for_live(capture))
    startup.capture.enter_context(observe_stdio_startups(reducer.update_stdio_startup))
    screen.workbench = startup
    startup.task = asyncio.create_task(run_workbench(app, ready=ready), name="startup-workbench")
    startup.task.add_done_callback(on_exit)
    failed = False
    try:
        await ready.wait()
        yield startup
    except asyncio.CancelledError:
        # Consume only our own early-exit cancellation. The CLI still rolls
        # back registered servers on SystemExit, after MCP has unwound.
        if not exited or owner.uncancel():
            raise
        startup.task.result()
        if app.return_code:
            raise RuntimeError("Live workbench exited after an internal error") from app._exception
        raise SystemExit(0) from None
    except BaseException as exc:
        failed = not isinstance(exc, SystemExit) or exc.code not in (None, 0)
        raise
    finally:
        if screen.workbench is startup:
            startup.task.remove_done_callback(on_exit)
            screen.workbench = None
            screen.expecting_workbench = False
            try:
                if not startup.task.done():
                    if failed and (startup.server_failure or app.startup_has_input()):
                        app.show_startup_failure()
                    else:
                        app.exit("startup_error" if failed else None)
                    await startup.task
            finally:
                startup.stop_capture()
                # Preserve redirected diagnostics, but don't dump a second copy
                # onto the shell after the user dismisses the fullscreen error.
                if (
                    failed
                    and startup.server_failure
                    and (not app.is_startup_failed or not is_tty_stream(sys.stderr))
                ):
                    errors.append(startup.server_failure.message)
                if failed and errors:
                    # The CLI may already have reported the error to Rich
                    # and raised SystemExit while the alternate screen was up.
                    with suppress(OSError, ValueError):
                        print(*errors, sep="\n", file=sys.stderr)
