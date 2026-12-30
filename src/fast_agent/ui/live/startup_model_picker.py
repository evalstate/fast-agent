"""Fullscreen startup chrome and handoff for the shared model picker."""

from __future__ import annotations

import asyncio
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.chrome import ChromeStatic
from fast_agent.ui.live.clipboard import copy_text_pure
from fast_agent.ui.live.fullscreen import FullscreenApp
from fast_agent.ui.live.sheet_host import SheetHost
from fast_agent.ui.live.sheets import WorkbenchSheetWidget
from fast_agent.ui.live.splash.variants.minimal import render_startup_lines
from fast_agent.ui.live.styles import no_color_enabled, resolve_style
from fast_agent.ui.model_picker import StandaloneModelPicker, StartupChoice, resume_line
from fast_agent.ui.model_picker_state import ModelPickerController, StartupSession

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual import events
    from textual.app import ComposeResult


class StartupModelPickerApp(FullscreenApp[StartupChoice]):
    """Display the same picker as Ctrl+x m, without the workbench or composer."""

    # Don't spend a full 100 ms input-thread poll joining after Enter.
    input_poll_interval = 0.02
    ansi_color: Any = True
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen {
        align: left bottom;
        background: ansi_default;
        color: ansi_default;
    }
    #startup-screen {
        height: auto;
        margin-bottom: 1;
        background: ansi_default;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    """

    def __init__(
        self,
        controller: ModelPickerController,
        *,
        load_session: Callable[[], StartupSession | None] | None = None,
        load_sessions: Callable[[], tuple[StartupSession, ...]] | None = None,
    ) -> None:
        super().__init__()
        logger = controller.snapshot.config_payload.get("logger")
        light = isinstance(logger, dict) and logger.get("code_theme") == "ansi_light"
        self.theme = "ansi-light" if light else "ansi-dark"
        self.sheet = StandaloneModelPicker(
            controller, load_session=load_session, load_sessions=load_sessions, header=True
        )
        try:
            self._version = version("fast-agent-mcp")
        except PackageNotFoundError:
            self._version = ""

    def startup_message(self) -> str | None:
        choice = self.return_value
        if self.return_code or choice is None:
            return None
        if isinstance(choice, StartupSession):
            return "  Resuming session..."
        if choice.activation_action is None:
            return "  Starting workbench..."
        # Activation needs the normal terminal.
        return None

    def compose(self) -> ComposeResult:
        self.host = SheetHost(
            self.sheet,
            on_redraw=self._refresh_layout,
            on_finish=self.exit,
        )
        self.startup = ChromeStatic(id="startup-screen")
        yield self.startup
        self.picker = WorkbenchSheetWidget(self.host, reserved_rows=3)
        yield self.picker

    def on_text_selected(self, _event: events.TextSelected) -> None:
        if selected := self.screen.get_selected_text():
            copy_text_pure(selected, try_system_clipboard=False)

    def on_click(self, event: events.Click) -> None:
        if event.button == 1 and event.style.meta.get("resume") and self.sheet.previous_session:
            self.sheet.prefer_account = False
            self.sheet.pending_choice = None
            self.sheet.models.controller.set_cursor(0)
            self.sheet.resume_focused = True
            self._refresh_layout()
            self.picker.focus()

    def on_resize(self) -> None:
        # Textual updates App.size after dispatching the resize event.
        self.call_later(self._refresh_layout)

    async def on_unmount(self) -> None:
        await self.host.aclose()

    def _refresh_layout(self) -> None:
        if (
            not self.is_running
            or not hasattr(self, "picker")
            or self.host.closed
            or not self.picker.is_mounted
        ):
            return
        # Layout resolves which hints fit in the sheet and which belong in the header.
        self.picker.refresh_sheet()
        (header,) = render_startup_lines(
            cols=self.size.width, max_rows=1, version=self._version, no_color=no_color_enabled()
        )
        if (session := self.sheet.previous_session) is not None:
            header.append("\n")
            header.append_text(
                resume_line(
                    session,
                    self.size.width,
                    focused=self.sheet.resume_focused,
                )
            )
        elif self.sheet.browsing and self.size.width >= 54 and self.size.height >= 16:
            header.append("\n  Choose a model to start. ", style=resolve_style("text"))
            header.append("Switch later with ", style=resolve_style("muted"))
            header.append("Ctrl+x m", style="bold")
            if self.sheet.show_sessions_in_header:
                header.append("  ·  ", style=resolve_style("muted"))
                header.append("Ctrl+O", style="bold")
                header.append(" sessions", style=resolve_style("muted"))
        self.startup.update(header)

    def on_ready(self) -> None:
        # Warm the next screen first, after the picker has painted.
        # No clients, credentials or server connections are started here.
        if not self.is_headless:
            self.run_worker(self._warm_imports(), exit_on_error=False)

    async def _warm_imports(self) -> None:
        await asyncio.to_thread(import_module, "fast_agent.ui.live.workbench_app")
        await asyncio.to_thread(import_module, "fast_agent.ui.live.startup_workbench")
        await asyncio.to_thread(import_module, "fast_agent.core.fastagent")
        await asyncio.to_thread(import_module, "mcp")
        # Only warm the SDK of the highlighted provider, not the client or
        # every installed backend. Normal startup still reports import errors.
        if self.sheet.highlighted_provider in {
            Provider.RESPONSES.config_name,
            Provider.CODEX_RESPONSES.config_name,
            Provider.OPENAI.config_name,
        }:
            await asyncio.to_thread(import_module, "openai")
