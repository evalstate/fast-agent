"""Model selection before chat and for standalone setup commands."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Literal

from rich.cells import cell_len
from rich.text import Text

from fast_agent.core.keyring_utils import maybe_print_keyring_access_notice
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.model_picker_sheet import ModelPickerSheet
from fast_agent.ui.live.sheet_host import (
    FilterListNav,
    InputEvent,
    KeyEvent,
    ListItem,
    ListSheet,
    SheetStep,
    compact_viewport,
)
from fast_agent.ui.live.styles import resolve_style, sanitize_display_text
from fast_agent.ui.model_picker_common import (
    ProviderCredentialSummary,
    oauth_credential_summary,
    preflight_copilot_auth,
)
from fast_agent.ui.model_picker_state import (
    READY_TAB_KEY,
    ModelPickerController,
    ModelPickerResult,
    StartupSession,
)
from fast_agent.ui.model_recents import load_recents
from fast_agent.ui.sheet_hints import PRIO_ACTION, action_hint, enter_hint, esc_hint
from fast_agent.ui.sheet_primitives import SheetDetail, SheetFrame
from fast_agent.utils.async_utils import run_in_daemon_thread
from fast_agent.utils.time import format_duration

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from fast_agent.commands.context import ModelReferenceSelection


type StartupChoice = ModelPickerResult | StartupSession | None


def session_age(session: StartupSession) -> str:
    seconds = (datetime.now(UTC) - session.last_activity).total_seconds()
    return "just now" if seconds < 60 else f"{format_duration(seconds).split()[0]} ago"


def resume_line(session: StartupSession, cols: int, *, focused: bool) -> Text:
    line = Text("  ")
    line.append("❯" if focused else "↑", style=resolve_style("role.peer_strong"))
    line.append(" Resume previous  ", style=resolve_style("strong"))
    separator = " · "
    age = session_age(session)
    model = Text((session.model_spec or "").partition("?")[0])

    # Reserve space for a readable title and age; abbreviate long model specs.
    budget = cols - line.cell_len
    trail = separator + age if budget >= 8 + cell_len(separator + age) else ""
    model.truncate(max(0, budget - 12 - cell_len(trail + separator)), overflow="ellipsis")
    if model.plain:
        trail = separator + model.plain + trail
    title = Text(sanitize_display_text(session.title, preserve_newlines=False))
    title.truncate(max(0, budget - cell_len(trail)), overflow="ellipsis")
    line.append_text(title)
    line.append(trail, style=resolve_style("muted"))
    if focused:
        line = Text(line.plain, style=resolve_style("row.cursor"))
    line.apply_meta({"resume": True})
    return line


class _AllSessions(ListSheet[StartupSession]):
    def __init__(self) -> None:
        super().__init__(
            "Resume session", (), enter_verb="resume", esc_step="back", navigation=FilterListNav()
        )
        self.loading = True

    async def load(self, read: Callable[[], tuple[StartupSession, ...]]) -> None:
        sessions = await run_in_daemon_thread(read, name="picker-sessions")
        self.set_items(
            [
                ListItem(
                    key=session.session_id,
                    label=session.title,
                    meta=session.model_spec or "",
                    trail=session_age(session),
                    search_blob=f"{session.session_id} {session.resume_label}",
                    value=session,
                )
                for session in sessions
            ]
        )
        self.loading = False

    def frame(self, *, compact: bool = False) -> SheetFrame:
        frame = super().frame()
        empty = "Loading sessions…" if self.loading else "No resumable sessions found."
        selected = self._filtered[frame.cursor].value if frame.rows else None
        return replace(
            frame,
            summary=f"{frame.summary} sessions" if frame.query else "All sessions",
            echo=f"--resume {selected.resume_label}" if selected is not None else None,
            query_placeholder="title, model or ID…" if not compact else "search…",
            empty_message="No matching sessions." if frame.query and not self.loading else empty,
            fit_rows=True,
            compact_controls=compact,
            hints=frame.hints if frame.rows or frame.query else (esc_hint("back"),),
        )


class StandaloneModelPicker:
    """Host-independent picker. Only startup adds resume above the unfiltered model list."""

    def __init__(
        self,
        controller: ModelPickerController,
        *,
        purpose: Literal["start", "setup"] = "start",
        reference: ModelReferenceSelection | None = None,
        load_session: Callable[[], StartupSession | None] | None = None,
        load_sessions: Callable[[], tuple[StartupSession, ...]] | None = None,
        header: bool = False,
    ) -> None:
        self.models = ModelPickerSheet(
            controller,
            startup=purpose == "start",
            reference=reference,
            copilot_preflight=preflight_copilot_auth,
        )
        self._load_session = load_session
        self._header = header
        self._finish: Callable[[StartupChoice], None]
        self._redraw: Callable[[], None]
        self._load_sessions = load_sessions
        self._all_sessions: _AllSessions | None = None
        self._compact = False
        self._cols, self._rows = 100, 24
        self.session: StartupSession | None = None
        self.pending_choice: ModelPickerResult | None = None
        # If only the built-in fallback is available on first paint, prefer
        # a newly discovered account until the user starts navigating.
        self.prefer_account = (
            purpose == "start"
            and controller.current_model_spec is None
            and self.highlighted_provider == Provider.FAST_AGENT.config_name
        )
        self.resume_focused = False

    @property
    def highlighted_provider(self) -> str | None:
        row = self.models.controller.selected_row()
        return row.provider_key if row is not None else None

    @property
    def browsing(self) -> bool:
        return (
            self._all_sessions is None
            and self.models.mode == "browse"
            and not self.models.controller.exact_entry
            and not self.models.inspecting
        )

    @property
    def show_sessions_in_header(self) -> bool:
        return (
            self._header
            and self._cols >= 76
            and self._rows >= 16
            and self._load_sessions is not None
            and self.browsing
            and self.previous_session is None
        )

    @property
    def previous_session(self) -> StartupSession | None:
        """Keep resume separate from the catalog and unavailable in filtered views."""
        if not self.browsing:
            return None
        controller = self.models.controller
        if controller.active_tab.key != READY_TAB_KEY or controller.query:
            return None
        return self.session

    def initial_effect(self) -> Callable[[], Awaitable[None]] | None:
        return self._prepare

    async def _prepare(self) -> None:
        """Check availability alongside the first paint. The sheet host owns cancellation."""
        checks = []
        if self._load_session is not None:
            checks.append(self._find_session(self._load_session))
        providers = self.models.controller.snapshot.providers
        if any(p.oauth_pending for p in providers):
            checks.append(self._check_oauth())
        if probe := self.models.initial_effect():
            checks.append(probe())
        if checks:
            await asyncio.gather(*checks)

    def set_redraw_callback(self, redraw: Callable[[], None]) -> None:
        self._redraw = redraw
        self.models.set_redraw_callback(redraw)

    def set_finish_callback(self, finish: Callable[[StartupChoice], None]) -> None:
        self._finish = finish
        self.models.set_finish_callback(finish)

    def set_viewport(self, cols: int, rows: int) -> None:
        self._cols, self._rows = cols, rows
        self._compact = compact_viewport(cols, rows)
        self.models.set_viewport(cols, rows)

    def frame(self) -> SheetFrame:
        if self._all_sessions is not None:
            return self._all_sessions.frame(compact=self._compact)
        frame = self.models.frame()
        if self._header and self.browsing:
            frame = replace(frame, title="Models")
        if self.pending_choice is not None:
            return replace(frame, status="Waiting for credentials… · esc cancel")
        actions = []
        session = self.previous_session
        if session is not None:
            actions.append(action_hint("ctrl+r", "resume", priority=PRIO_ACTION))
            if not self._header:
                line = resume_line(session, self._cols - 1, focused=self.resume_focused)
                frame = replace(frame, prompt=line.plain.lstrip())
        if self.browsing and self._load_sessions is not None and not self.show_sessions_in_header:
            actions.append(
                action_hint(
                    "ctrl+o", "sessions" if self._compact else "all sessions", priority=PRIO_ACTION
                )
            )
        if session is None or not self.resume_focused:
            if self._header and session is not None and frame.cursor == 0 and not frame.query:
                frame = replace(frame, query_placeholder="↑ resume  ·  " + frame.query_placeholder)
            if actions:
                if frame.compact_controls:
                    return replace(frame, compact_actions=(*actions, *frame.compact_actions))
                return replace(frame, hints=(*frame.hints, *actions))
            return frame
        detail = SheetDetail(
            title="Resume session",
            lines=[
                Text(session.title),
                Text(
                    f"{session.model_spec or 'Original model'} · {session_age(session)}",
                    style=resolve_style("muted"),
                ),
            ],
        )
        return replace(
            frame,
            cursor=-1,
            compact_actions=tuple(actions) if frame.compact_controls else (),
            preview=detail.lines if self.models.show_detail else (),
            detail=None,
            echo=f"--resume {session.resume_label}",
            hints=(
                (esc_hint("back"), action_hint("↓", "models"), enter_hint("resume"))
                if frame.compact_controls
                else (enter_hint("resume"), action_hint("↓", "models"), esc_hint("back"), *actions)
            ),
        )

    def handle(self, event: InputEvent) -> SheetStep[StartupChoice] | None:
        # Navigation cancels a queued Enter. Never launch a sign-in flow just
        # because the keyring hasn't replied yet.
        self.prefer_account = False
        if self.pending_choice and isinstance(event, KeyEvent) and event.name == "escape":
            self.pending_choice = None
            return SheetStep()
        self.pending_choice = None
        step = self._handle(event)
        if step and isinstance(step.result, ModelPickerResult) and step.result.activation_action:
            row = self.models.controller.selected_row()
            if row is not None and row.credential_pending:
                self.pending_choice = step.result
                return SheetStep()
        return step

    def _handle(self, event: InputEvent) -> SheetStep[StartupChoice] | None:
        key = event.name if isinstance(event, KeyEvent) else None
        if self._all_sessions is not None:
            step = self._all_sessions.handle(event)
            if key == "ctrl_o" or (key == "escape" and step and step.done):
                self._all_sessions = None
                return SheetStep()
            return step
        if self.browsing and key == "ctrl_o" and self._load_sessions is not None:
            self._all_sessions = chooser = _AllSessions()
            return SheetStep(effect=partial(chooser.load, self._load_sessions))

        session = self.previous_session
        if session is None:
            self.resume_focused = False
            return self.models.handle(event)
        if key == "ctrl_r" or (self.resume_focused and key == "enter"):
            return SheetStep(done=True, result=session)
        if self.resume_focused:
            if key in ("up", "ctrl_p"):
                return SheetStep()
            self.resume_focused = False
            if key in ("down", "ctrl_n", "escape"):
                return SheetStep()
            # Tab/row changes and typing continue in the catalog.
        elif key in ("up", "ctrl_p"):
            controller = self.models.controller
            if controller.cursor == 0 and not controller.query:
                self.resume_focused = True
                return SheetStep()
        return self.models.handle(event)

    async def _find_session(self, load: Callable[[], StartupSession | None]) -> None:
        session = await asyncio.to_thread(load)
        if session is not None:
            self.session = session
            self._redraw()

    async def _check_oauth(self) -> None:
        controller = self.models.controller
        pending = [p for p in controller.snapshot.providers if p.oauth_pending]
        highlighted_provider = self.highlighted_provider
        pending.sort(key=lambda p: p.option_key != highlighted_provider)
        # Serialize OS keyring access, prioritizing the last-used provider.
        for option in pending:
            provider = option.provider
            assert provider is not None
            try:
                summary = await run_in_daemon_thread(
                    partial(oauth_credential_summary, provider),
                    name="picker-oauth",
                )
            except Exception:
                summary = ProviderCredentialSummary(False)
            controller.apply_oauth_status(provider, summary)
            if summary.active and self.prefer_account:
                self.prefer_account = False
                for idx, row in enumerate(controller.visible_rows()):
                    if row.provider_key == option.option_key:
                        controller.set_cursor(idx)
                        break
            choice = self.pending_choice
            if choice is not None and choice.provider == option.option_key:
                self.pending_choice = None
                current = controller.selected_result()
                if (
                    current is not None
                    and current.resolved_model
                    and current.resolved_model == choice.selected_model
                ):
                    self._finish(current)
                    return
            self._redraw()


async def run_startup_model_picker(
    *,
    config_path: Path | None,
    config_payload: dict[str, object] | None,
    start_path: Path,
    initial_provider: str | None,
    initial_model_spec: str | None,
    load_session: Callable[[], StartupSession | None] | None = None,
    load_sessions: Callable[[], tuple[StartupSession, ...]] | None = None,
    recents_path: Path | None = None,
    no_home: bool = False,
    fullscreen: bool = True,
) -> StartupChoice:
    controller = ModelPickerController.from_config(
        config_path=config_path,
        config_payload=config_payload,
        start_path=start_path,
        initial_provider=initial_provider,
        initial_model_spec=initial_model_spec,
        defer_oauth=True,
        no_home=no_home,
        recent_models=load_recents(recents_path),
    )
    # Never print a notice from the background credential check.
    maybe_print_keyring_access_notice(purpose="checking provider credentials")

    if fullscreen:
        from fast_agent.ui.live.sheets import run_sheet_app
        from fast_agent.ui.live.startup_model_picker import StartupModelPickerApp

        app = StartupModelPickerApp(
            controller, load_session=load_session, load_sessions=load_sessions
        )
        return await run_sheet_app(app)

    from fast_agent.ui.live.standalone import run_standalone_sheet

    return await run_standalone_sheet(
        StandaloneModelPicker(controller, load_session=load_session, load_sessions=load_sessions)
    )


async def run_model_picker_async(
    *,
    config_path: Path | None = None,
    config_payload: dict[str, object] | None = None,
    start_path: Path | None = None,
    initial_provider: str | None = None,
    initial_model_spec: str | None = None,
    reference: ModelReferenceSelection | None = None,
) -> ModelPickerResult | None:
    """Choose a model for a command without starting a chat or changing the recent list."""
    from fast_agent.ui.live.standalone import run_standalone_sheet

    controller = ModelPickerController.from_config(
        config_path=config_path,
        config_payload=config_payload,
        start_path=start_path,
        initial_provider=initial_provider,
        initial_model_spec=initial_model_spec,
        defer_oauth=True,
    )
    maybe_print_keyring_access_notice(purpose="checking provider credentials")
    result = await run_standalone_sheet(
        StandaloneModelPicker(controller, purpose="setup", reference=reference)
    )
    assert not isinstance(result, StartupSession)
    return result
