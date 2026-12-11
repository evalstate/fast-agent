"""Standalone host for the live model sheet before a chat session exists."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from textual.app import App, ComposeResult

from fast_agent.core.keyring_utils import maybe_print_keyring_access_notice
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.model_picker_sheet import ModelPickerOutcome, ModelPickerSheet
from fast_agent.ui.live.sheet_host import SheetHost
from fast_agent.ui.live.sheets import WorkbenchSheetWidget
from fast_agent.ui.model_picker import _preflight_copilot_auth
from fast_agent.ui.model_picker_state import ModelPickerController

if TYPE_CHECKING:
    from pathlib import Path


class StartupModelPickerApp(App[ModelPickerOutcome | None]):
    """Display the same picker as Ctrl+X m, without the workbench or composer."""

    ansi_color: Any = True
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen {
        align: center bottom;
        background: ansi_default;
        color: ansi_default;
    }
    WorkbenchSheetWidget {
        dock: none;
        max-width: 142;
        padding: 0 1;
    }
    """

    def __init__(self, controller: ModelPickerController) -> None:
        super().__init__()
        logger = controller.snapshot.config_payload.get("logger")
        light = isinstance(logger, dict) and logger.get("code_theme") == "ansi_light"
        self.theme = "ansi-light" if light else "ansi-dark"
        self.sheet = ModelPickerSheet(controller, startup=True)

    def compose(self) -> ComposeResult:
        self.host = SheetHost(
            self.sheet,
            on_redraw=lambda: self.picker.refresh_sheet(),
            on_finish=self.exit,
        )
        self.picker = WorkbenchSheetWidget(self.host)
        yield self.picker

    def on_mount(self) -> None:
        snapshot = self.sheet.controller.snapshot
        if any(p.provider == Provider.COPILOT and not p.active for p in snapshot.providers):
            self.run_worker(self._check_copilot())

    async def _check_copilot(self) -> None:
        if await _preflight_copilot_auth(self.sheet.controller.snapshot.config_payload):
            if self.sheet.apply_copilot_status(True):
                self.picker.refresh_sheet()


async def run_startup_model_picker(
    *,
    config_path: Path | None,
    config_payload: dict[str, object] | None,
    start_path: Path,
    initial_provider: str | None,
    initial_model_spec: str | None,
) -> ModelPickerOutcome | None:
    controller = ModelPickerController.from_config(
        config_path=config_path,
        config_payload=config_payload,
        start_path=start_path,
        initial_provider=initial_provider,
        initial_model_spec=initial_model_spec,
    )
    # Print before Textual takes over the terminal, never from the background probe.
    maybe_print_keyring_access_notice(purpose="checking Copilot credentials")
    app = StartupModelPickerApp(controller)
    # Textual installs an eager task factory. Don't change scheduling for the
    # agent runtime (including classic, non-live sessions) after the picker exits.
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
