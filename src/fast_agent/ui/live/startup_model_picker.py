"""Standalone host for the live model sheet before a chat session exists."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from rich.cells import cell_len
from rich.text import Text
from textual.widgets import Static

from fast_agent.core.keyring_utils import maybe_print_keyring_access_notice
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.fullscreen import FullscreenApp
from fast_agent.ui.live.model_picker_sheet import ModelPickerOutcome, ModelPickerSheet
from fast_agent.ui.live.sheet_host import InputEvent, KeyEvent, SheetHost, SheetStep
from fast_agent.ui.live.sheets import WorkbenchSheetWidget
from fast_agent.ui.live.splash.variants.minimal import render_startup_lines
from fast_agent.ui.live.styles import no_color_enabled, resolve_style
from fast_agent.ui.model_picker import _preflight_copilot_auth
from fast_agent.ui.model_picker_state import ModelPickerController, StartupSession
from fast_agent.ui.sheet_hints import action_hint, enter_hint, esc_hint
from fast_agent.ui.sheet_primitives import SheetDetail, SheetFrame
from fast_agent.utils.time import format_duration

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from textual import events
    from textual.app import ComposeResult


type StartupChoice = ModelPickerOutcome | StartupSession | None


def _resume_line(session: StartupSession, cols: int, *, focused: bool) -> Text:
    seconds = (datetime.now(UTC) - session.last_activity).total_seconds()
    age = "just now" if seconds < 60 else f"{format_duration(seconds).split()[0]} ago"
    line = Text("  ")
    line.append("Ctrl+R", style=resolve_style("role.peer_strong"))
    line.append("  Resume  ", style=resolve_style("strong"))

    # Preserve a readable title before spending cells on the model and age.
    trail = ""
    metadata_budget = cols - line.cell_len - 14
    for part in (age, (session.model_spec or "").partition("?")[0]):
        if part and cell_len(trail + "  ·  " + part) <= metadata_budget:
            trail += "  ·  " + part
    title = Text(session.title)
    title.truncate(max(0, cols - line.cell_len - cell_len(trail) - 2), overflow="ellipsis")
    line.append_text(title)
    line.append(trail, style=resolve_style("muted"))
    if focused:
        line = Text(line.plain, style=resolve_style("row.cursor"))
    line.apply_meta({"resume": True})
    return line


class _StartupSheet:
    """One extra stop above the model list, never a model or a filter match."""

    def __init__(self, controller: ModelPickerController) -> None:
        controller.pin_initial_model()
        self.models = ModelPickerSheet(controller, startup=True)
        self.session: StartupSession | None = None
        self.resume_focused = False

    def set_viewport(self, cols: int, rows: int) -> None:
        self.models.set_viewport(cols, rows)

    def frame(self) -> SheetFrame:
        frame = self.models.frame()
        if self.session is None or self.models.mode != "browse":
            return frame
        if not self.resume_focused:
            if frame.cursor == 0 and not frame.query:
                return replace(frame, query_placeholder=frame.query_placeholder + "  ·  ↑ resume")
            return frame
        session = self.session
        detail = SheetDetail(
            title="Resume session",
            lines=[
                Text(session.title),
                Text(session.model_spec or "", style=resolve_style("muted")),
            ],
        )
        return replace(
            frame,
            cursor=-1,
            compact_actions=(),
            detail=detail if self.models.show_detail else None,
            echo=f"--resume {session.session_id}",
            hints=(
                (esc_hint("back"), action_hint("↓", "models"), enter_hint("resume"))
                if frame.compact_controls
                else (enter_hint("resume"), action_hint("↓", "models"), esc_hint("back"))
            ),
        )

    def handle(self, event: InputEvent) -> SheetStep[StartupChoice] | None:
        if self.session is None or self.models.mode != "browse":
            return self.models.handle(event)

        key = event.name if isinstance(event, KeyEvent) else None
        if key == "ctrl_r" or (self.resume_focused and key == "enter"):
            return SheetStep(done=True, result=self.session)
        if self.resume_focused:
            if key in ("up", "ctrl_p"):
                return SheetStep()
            self.resume_focused = False
            if key in ("down", "ctrl_n", "escape"):
                return SheetStep()
            # Provider navigation and typing continue in the model picker.
        elif key in ("up", "ctrl_p"):
            controller = self.models.controller
            if controller.cursor == 0 and not controller.query and not self.models.inspecting:
                self.resume_focused = True
        return self.models.handle(event)


class StartupModelPickerApp(FullscreenApp[StartupChoice]):
    """Display the same picker as Ctrl+X m, without the workbench or composer."""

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
    ) -> None:
        super().__init__()
        self._load_session = load_session
        logger = controller.snapshot.config_payload.get("logger")
        light = isinstance(logger, dict) and logger.get("code_theme") == "ansi_light"
        self.theme = "ansi-light" if light else "ansi-dark"
        self.sheet = _StartupSheet(controller)
        try:
            self._version = version("fast-agent-mcp")
        except PackageNotFoundError:
            self._version = ""

    def compose(self) -> ComposeResult:
        self.host = SheetHost(
            self.sheet,
            on_redraw=self._refresh_layout,
            on_finish=self.exit,
        )
        self.startup = Static(id="startup-screen")
        yield self.startup
        self.picker = WorkbenchSheetWidget(self.host, reserved_rows=3)
        yield self.picker

    def on_click(self, event: events.Click) -> None:
        if event.button == 1 and event.style.meta.get("resume"):
            self.sheet.resume_focused = True
            self._refresh_layout()
            self.picker.focus()

    def on_resize(self) -> None:
        # Textual updates App.size after dispatching the resize event.
        self.call_later(self._refresh_layout)

    def _refresh_layout(self) -> None:
        # Show the workbench identity, but not shortcuts for a composer that
        # doesn't exist yet. Leave the available rows to the picker on small TTYs.
        (header,) = render_startup_lines(
            cols=self.size.width, max_rows=1, version=self._version, no_color=no_color_enabled()
        )
        if self.sheet.session and self.sheet.models.mode == "browse":
            header.append("\n")
            header.append_text(
                _resume_line(self.sheet.session, self.size.width, focused=self.sheet.resume_focused)
            )
        elif self.size.width >= 54 and self.size.height >= 16:
            header.append("\n  Choose a model to start. ", style=resolve_style("text"))
            header.append("Switch later with ", style=resolve_style("muted"))
            header.append("Ctrl+X m", style="bold")
        self.startup.update(header)
        self.picker.refresh_sheet()

    def on_mount(self) -> None:
        if self._load_session is not None:
            self.run_worker(self._find_session(self._load_session))
        snapshot = self.sheet.models.controller.snapshot
        if any(p.provider == Provider.COPILOT and not p.active for p in snapshot.providers):
            self.run_worker(self._check_copilot())

    async def _find_session(self, load: Callable[[], StartupSession | None]) -> None:
        session = await asyncio.to_thread(load)
        if session is not None:
            self.sheet.session = session
            self._refresh_layout()

    async def _check_copilot(self) -> None:
        if await _preflight_copilot_auth(self.sheet.models.controller.snapshot.config_payload):
            if self.sheet.models.apply_copilot_status(True):
                self.picker.refresh_sheet()


async def run_startup_model_picker(
    *,
    config_path: Path | None,
    config_payload: dict[str, object] | None,
    start_path: Path,
    initial_provider: str | None,
    initial_model_spec: str | None,
    load_session: Callable[[], StartupSession | None] | None = None,
) -> StartupChoice:
    controller = ModelPickerController.from_config(
        config_path=config_path,
        config_payload=config_payload,
        start_path=start_path,
        initial_provider=initial_provider,
        initial_model_spec=initial_model_spec,
    )
    # Print before Textual takes over the terminal, never from the background probe.
    maybe_print_keyring_access_notice(purpose="checking Copilot credentials")
    app = StartupModelPickerApp(controller, load_session=load_session)
    # Textual installs an eager task factory. Don't change scheduling for the
    # agent runtime after the picker exits.
    loop = asyncio.get_running_loop()
    task_factory = loop.get_task_factory()
    try:
        result = await app.run_async()
    finally:
        loop.set_task_factory(task_factory)
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError
    if app.return_code:
        raise RuntimeError("Startup model picker exited after an internal error")
    return result
