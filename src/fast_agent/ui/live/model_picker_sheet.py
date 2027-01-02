"""Interactive live bottom-sheet for model selection, provider activation, and local llama.cpp discovery."""

from __future__ import annotations

import asyncio
import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import parse_qsl

from rich.text import Text

from fast_agent.llm.provider.anthropic.vertex_config import (
    anthropic_vertex_project_setting,
    resolve_anthropic_vertex_location,
)
from fast_agent.llm.provider.google.vertex_config import (
    google_vertex_settings,
    vertex_location,
    vertex_project,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import persistent_budget_label
from fast_agent.ui.live.model_connection import LocalServer, find_local_servers, local_choices
from fast_agent.ui.live.sheet_host import (
    InputEvent,
    InteractiveSheet,
    KeyEvent,
    PasteEvent,
    SheetStep,
    TextEvent,
    apply_single_line_edit_key,
    compact_viewport,
    detail_scroll_delta,
    step_list_cursor,
    step_tab_index,
)
from fast_agent.ui.live.styles import resolve_style
from fast_agent.ui.model_picker_common import (
    NO_HOME_SAVE_MESSAGE,
    VERTEX_DOCTOR_COMMANDS,
    ModelAvailability,
    ModelPickerSnapshot,
    ProviderActivation,
    build_snapshot,
    infer_initial_picker_provider,
    preflight_copilot_auth,
)
from fast_agent.ui.model_picker_state import (
    OVERLAYS_TAB_KEY,
    PROVIDER_DISPLAY_NAME_OVERRIDES,
    READY_TAB_KEY,
    ModelPickerController,
    ModelPickerRow,
    format_context_window,
)
from fast_agent.ui.model_picker_state import ModelPickerResult as ModelPickerOutcome
from fast_agent.ui.sheet_hints import (
    PRIO_ACTION,
    action_hint,
    enter_hint,
    esc_step_hint,
    list_hints,
)
from fast_agent.ui.sheet_primitives import SheetDetail, SheetFrame, SheetHint, SheetRow, SheetTab

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from fast_agent.commands.context import ModelReferenceSelection
    from fast_agent.config import Settings
    from fast_agent.llm.model_overlays import LoadedModelOverlay

type _SheetMode = Literal["browse", "tune", "connect", "save"]

_RECONNECT = "Session bearer. Press + to reconnect using an environment variable."
_CONNECT_ACTION = SheetRow(
    key="connect",
    state_glyph="+",
    state_slot="focus",
    label="Connect to endpoint…",
    trail="paste URL",
    trail_slot="focus",
)


def _availability_slot(availability: ModelAvailability) -> str:
    if availability == "active":
        return "state.ok_tick"
    if availability == "attention":
        return "state.attention"
    return "muted"


class ModelPickerSheet(InteractiveSheet[ModelPickerOutcome | None]):
    """Interactive live bottom-sheet for browsing, filtering, and switching models."""

    def __init__(
        self,
        controller: ModelPickerController,
        *,
        agent_name: str | None = None,
        initial_status: str = "",
        copilot_preflight: Callable[[dict[str, object]], Awaitable[bool]] | None = None,
        is_turn_active: Callable[[], bool] | bool = False,
        show_detail: bool = True,
        startup: bool = False,
        insert: bool = False,
        reference: ModelReferenceSelection | None = None,
    ) -> None:
        self.controller = controller
        self._startup = startup
        self._insert = insert
        self._reference = reference.token if reference else None
        self._dry_run = reference.dry_run if reference else False
        # Assigning or inserting a discovered route requires a saved name.
        self._can_connect = not self._dry_run and not (controller.no_home and (insert or reference))
        self._child: InteractiveSheet[str | None] | None = None
        self._editing_row: ModelPickerRow | None = None
        self._connect_cursor: int | None = None if controller.query else 0
        self._local_choices = local_choices(())
        self._checking_local = False
        self._checked_local = False
        self._return_to_tune: InteractiveSheet[str | None] | None = None
        self._query_caret = len(controller.query)
        self._chord = False
        self._cols = 100
        self._agent_name = agent_name
        self._mode: _SheetMode = "browse"
        self._compact = False
        self._compact_detail = False
        self._show_detail = show_detail
        self._detail_scroll = 0
        self._status = initial_status
        self._status_kind: Literal["info", "warning", "error"] = "info"
        self._copilot_preflight = copilot_preflight
        self._is_turn_active = is_turn_active
        self._finish_cb: Callable[[ModelPickerOutcome | None], None] | None = None
        self._armed_inactive_spec: str | None = None

    def set_finish_callback(self, callback: Callable[[ModelPickerOutcome | None], None]) -> None:
        self._finish_cb = callback

    def _turn_active(self) -> bool:
        if self._insert:
            return False
        if callable(self._is_turn_active):
            return bool(self._is_turn_active())
        return bool(self._is_turn_active)

    @property
    def mode(self) -> _SheetMode:
        return self._mode

    def set_viewport(self, cols: int, rows: int) -> None:
        # A stacked inspector crowds the list on phones and short landscape screens.
        self._cols = cols
        self._compact = compact_viewport(cols, rows)
        if not self._compact:
            self._compact_detail = False

    @property
    def inspecting(self) -> bool:
        """The compact inspector replaces the list, rather than sharing it."""
        return self._compact_detail

    @property
    def show_detail(self) -> bool:
        return self._compact_detail if self._compact else self._show_detail

    def _toggle_detail(self) -> None:
        if self._compact:
            self._compact_detail = (
                not self._compact_detail and self.controller.selected_row() is not None
            )
        else:
            self._show_detail = not self._show_detail
        self._detail_scroll = 0

    def set_redraw_callback(self, redraw: Callable[[], None]) -> None:
        self._redraw = redraw

    def frame(self) -> SheetFrame:
        if self._child is not None:
            return self._child.frame()
        return self._browse_frame()

    def initial_effect(self) -> Callable[[], Awaitable[None]] | None:
        # The host cancels all probes on close, including during sign-in or handoff.
        refresh = self._refresh_local().effect if self._local_actions() else None
        check = self._copilot_preflight
        snapshot = self.controller.snapshot
        if check is None or not any(
            p.provider == Provider.COPILOT and not p.active for p in snapshot.providers
        ):
            return refresh

        async def check_copilot() -> None:
            if await check(snapshot.config_payload) and self.controller.apply_copilot_status(True):
                self._redraw()

        async def prepare() -> None:
            if refresh:
                await asyncio.gather(check_copilot(), refresh())
            else:
                await check_copilot()

        return prepare

    def handle(self, event: InputEvent) -> SheetStep[ModelPickerOutcome | None] | None:
        if isinstance(event, KeyEvent) and event.name == "ctrl_c":
            return SheetStep(done=True)
        if self._child is not None:
            step = self._child.handle(event)
            if step is not None and step.done:
                if (
                    self._mode == "tune"
                    and isinstance(event, KeyEvent)
                    and event.name == "ctrl_s"
                    and step.result
                ):
                    self._return_to_tune = self._child
                    return self._save_as(step.result)
                if self._mode == "save" and self._return_to_tune:
                    tune, self._return_to_tune = self._return_to_tune, None
                    if step.result is None:
                        self._mode, self._child = "tune", tune
                        return SheetStep()
                return self._finish_child(step.result)
            return SheetStep(effect=step.effect if step else None)
        return self._handle_browse(event)

    def _verb(self) -> str:
        if self._dry_run:
            return "preview"
        if self._reference:
            return "select"
        if self._insert:
            return "insert"
        if self._startup:
            return "start"
        return "queue" if self._turn_active() else "switch"

    def _resolved(self, spec: str) -> SheetStep[ModelPickerOutcome | None]:
        return SheetStep(
            done=True,
            result=ModelPickerOutcome(
                selected_model=spec,
                provider=infer_initial_picker_provider(spec),
            ),
        )

    def _finish_child(self, spec: str | None) -> SheetStep[ModelPickerOutcome | None]:
        mode, row = self._mode, self._editing_row
        self._mode, self._child, self._editing_row = "browse", None, None
        # Save as… can open My Models without a tab-navigation event.
        if self._local_actions() and not self._checked_local and (spec is None or mode == "save"):
            return self._refresh_local()
        if spec is None:
            return SheetStep()
        if mode == "connect":
            return self._resolved(spec)
        if mode == "tune" and row is not None:
            self.controller.set_selection_spec(row, spec)
            self._detail_scroll = 0
        return SheetStep()

    def _on_saved(self, overlay: LoadedModelOverlay, spec: str) -> None:
        self.controller.show_saved_model(overlay, spec)
        self._query_caret = self._detail_scroll = 0
        self._connect_cursor = None
        self._compact_detail = False
        self._status = f"Saved {overlay.name} in My Models. Press Enter to {self._verb()}."
        self._status_kind = "info"

    def _save_as(self, spec: str) -> SheetStep[ModelPickerOutcome | None]:
        from fast_agent.ui.live.model_overlay_save import ModelOverlaySave

        self._child = ModelOverlaySave(
            spec,
            home=self.controller.snapshot.overlay_home,
            start_path=self.controller.start_path,
            config_path=self.controller.config_path,
            on_saved=self._on_saved,
        )
        self._mode = "save"
        return SheetStep()

    def _connect(
        self, url: str = "", *, server: LocalServer | None = None
    ) -> SheetStep[ModelPickerOutcome | None]:
        if self._dry_run:
            self._status = "Dry run · choose a saved model or a catalog entry."
            self._status_kind = "info"
            return SheetStep()

        if not self._can_connect:
            self._status, self._status_kind = NO_HOME_SAVE_MESSAGE, "warning"
            return SheetStep()

        from fast_agent.ui.live.model_connection import ModelConnection

        child = ModelConnection(
            initial_url=url,
            no_home=self.controller.no_home,
            home=self.controller.snapshot.overlay_home,
            config_payload=self.controller.snapshot.config_payload,
            insert=self._insert,
            reference=self._reference,
            on_saved=self._on_saved,
            config_path=self.controller.config_path,
            start_path=self.controller.start_path,
        )
        if server is not None:
            child.open_server(server)
        self._mode, self._child = "connect", child

        def finish(spec: str | None) -> None:
            if self._child is child:
                step = self._finish_child(spec)
                if step.done and self._finish_cb is not None:
                    self._finish_cb(step.result)

        child.set_finish_callback(finish)
        return SheetStep()

    @staticmethod
    def _can_edit(row: ModelPickerRow) -> bool:
        return not (
            row.credential_pending
            or row.option.activation_action
            or row.manual_entry
            or (row.availability != "active" and not row.entered_spec)
        )

    def _save_block_reason(self, spec: str) -> str:
        if self._dry_run:
            return "Dry run · saving is disabled."
        if self.controller.no_home:
            return NO_HOME_SAVE_MESSAGE
        access = self.controller.snapshot.overlay_access.get(spec.partition("?")[0])
        return _RECONNECT if access is not None and access.session_bearer else ""

    def _edit_model(self, name: str) -> SheetStep[ModelPickerOutcome | None]:
        row = self.controller.selected_row()
        if row is None or not self._can_edit(row):
            return SheetStep()
        spec = self.controller.selection_spec(row)
        if name == "ctrl_s":
            if reason := self._save_block_reason(spec):
                self._status = reason
                self._status_kind = "info" if self._dry_run else "warning"
                return SheetStep()
            return self._save_as(spec)

        from fast_agent.ui.live.model_tuning import ModelTuning, cycle_effort

        caps = self.controller.get_capabilities(self.controller.display_spec(row))
        if name == "f3":
            self._editing_row = row
            self._child = ModelTuning(
                spec,
                caps,
                config_payload=self.controller.snapshot.config_payload,
                allow_save=not self._save_block_reason(spec),
                allow_profile=bool(
                    caps and caps.provider in {Provider.GENERIC, Provider.OPENRESPONSES}
                ),
            )
            self._mode = "tune"
        else:
            tuned = cycle_effort(spec, caps, -1 if name == "shift_f6" else 1)
            if tuned != spec:
                self.controller.set_selection_spec(row, tuned)
            else:
                self._status = "No adjustable reasoning levels for this model."
                self._status_kind = "info"
        return SheetStep()

    def _url_query(self) -> bool:
        return self.controller.query.lower().startswith(("http://", "https://"))

    # ── Browse mode ──────────────────────────────────────────────────────────

    def _my_models(self) -> bool:
        return (
            not self.controller.exact_entry and self.controller.active_tab.key == OVERLAYS_TAB_KEY
        )

    def _local_actions(self) -> bool:
        return self._can_connect and self._my_models()

    def _refresh_local(self) -> SheetStep[ModelPickerOutcome | None]:
        if self._checking_local:
            return SheetStep()
        self._checking_local = True

        async def refresh() -> None:
            try:
                servers = await find_local_servers(self.controller.snapshot.config_payload)
                selected = self._selected_server()
                self._local_choices = local_choices(servers)
                self._checked_local = True
                # A second server can appear above the cursor during a refresh.
                if selected is not None:
                    self._connect_cursor = 0
                    for i, server in enumerate(self._local_choices, 1):
                        if server.url == selected.url:
                            self._connect_cursor = i
                            break
                        if not selected.catalog and server.name == selected.name:
                            self._connect_cursor = i
            finally:
                self._checking_local = False

        return SheetStep(effect=refresh)

    def _action_count(self) -> int:
        if not self._local_actions():
            return 0
        return 1 if self.controller.query else 1 + len(self._local_choices)

    def _on_connect(self) -> bool:
        return self._local_actions() and (
            self._connect_cursor is not None
            or (not self.controller.query and not self.controller.visible_rows())
        )

    def _selected_server(self) -> LocalServer | None:
        if self._local_actions() and self._connect_cursor and not self.controller.query:
            return self._local_choices[self._connect_cursor - 1]
        return None

    def _browse_cursor(self) -> int:
        if not self._local_actions():
            return self.controller.cursor
        if self._on_connect():
            return self._connect_cursor or 0
        if not self.controller.visible_rows() or self.controller.cursor < 0:
            return -1
        return self._action_count() + self.controller.cursor

    def _set_browse_cursor(self, index: int) -> None:
        if self._local_actions():
            count = self._action_count()
            self._connect_cursor = index if 0 <= index < count else None
            index -= count
        self.controller.set_cursor(index)
        self._detail_scroll = 0

    def _toggle_exact_entry(self) -> None:
        self.controller.toggle_exact_entry()
        self._query_caret = len(self.controller.query)
        self._compact_detail = False
        self._detail_scroll = 0

    def _select_tab(self, index: int) -> SheetStep[ModelPickerOutcome | None]:
        self.controller.select_tab(index)
        self._connect_cursor = None if self.controller.query else 0
        if self._local_actions():
            self.controller.home()
        self._compact_detail = False
        self._detail_scroll = 0
        return self._refresh_local() if self._local_actions() else SheetStep()

    def _browse_frame(self) -> SheetFrame:
        connecting = self._url_query()
        mine = self._my_models() and not connecting
        action = self._on_connect() and not connecting
        exact = self.controller.exact_entry
        rows = () if connecting else self.controller.visible_rows()
        tabs = tuple(
            SheetTab(
                label=tab.label,
                key=tab.key,
                badge="" if tab.synthetic else tab.glyph,
                badge_slot=_availability_slot(tab.availability),
                label_slot="state.ok_tick" if tab.key == "ready" else "",
            )
            for tab in self.controller.tabs
        )

        sheet_rows = [_CONNECT_ACTION] if mine and self._can_connect else []
        if mine and self._can_connect and not self.controller.query:
            sheet_rows.extend(self._server_row(s) for s in self._local_choices)
        grouped = (
            not self._compact
            and not self.controller.query
            and self.controller.active_tab.key == READY_TAB_KEY
        )
        for idx, row in enumerate(rows):
            entry = self._to_sheet_row(row, index=idx)
            if grouped and (idx == 0 or rows[idx - 1].is_recent != row.is_recent):
                entry = replace(entry, section="Recent" if row.is_recent else "Available")
            if row.entered_spec:
                entry = replace(entry, section="Use this model")
            elif mine and (idx == 0 or rows[idx - 1].temporary != row.temporary):
                entry = replace(entry, section="This session" if row.temporary else "Saved")
            sheet_rows.append(entry)

        selected = self.controller.selected_row() if rows and not action else None
        detail = (
            self._build_detail(selected) if (self.show_detail and selected is not None) else None
        )

        turn_active = self._turn_active()
        summary_parts: list[str] = []
        if self._dry_run:
            summary_parts.append("dry run")
        if self._insert:
            summary_parts.append("chat unchanged")
        elif self._agent_name and self._agent_name != "agent":
            summary_parts.append(f"agent {self._agent_name}")
        if self.controller.current_model_spec:
            label = "last used" if self._startup else "current"
            summary_parts.append(f"{label} {self.controller.current_model_spec}")
        if mine:
            temporary = sum(row.temporary for row in rows)
            summary_parts.append(f"{len(rows) - temporary} saved")
            if temporary:
                summary_parts.append(f"{temporary} this session")
        elif not exact:
            count = "1 model" if len(rows) == 1 else f"{len(rows)} models"
            summary_parts.append("temporary model" if connecting else count)
        if self.controller.source != "curated" and not mine and not exact:
            summary_parts.append(self.controller.source)
        if turn_active:
            summary_parts.append("⧗ queued for next turn")
        summary = " · ".join(summary_parts)

        echo: str | None = None
        if connecting:
            echo = "Review URL and credentials before discovery"
        elif action:
            server = self._selected_server()
            echo = (
                server.url
                if server
                else "Enter a server URL"
                if self._compact
                else "Discover models on a llama.cpp, vLLM or compatible server"
            )
        elif selected is not None:
            echo = self._echo_for_row(selected)

        status = self._status
        status_kind = self._status_kind
        if not status and not rows and not connecting:
            if self.controller.query:
                if mine:
                    status = "No saved matches. Esc clears the filter."
                elif self.controller.query_error:
                    status = self.controller.query_error
                elif self.controller.source == "curated":
                    status = "No matches. Alt+A searches the full catalog."
                elif self.controller.active_tab.key == READY_TAB_KEY:
                    status = "No match on Ready. Try Not ready or Ctrl+G for an exact name."
                else:
                    status = "No matches on this tab. Try Ready or Ctrl+G."
                status_kind = "warning"
            elif exact:
                status = "Enter a saved name or provider.model, e.g. generic.llama3.2."
                status_kind = "info"
            elif mine and not self._selected_server():
                status = (
                    "No saved models. Shift+Tab returns to Ready."
                    if not self._can_connect
                    else "Choose a server or paste a URL."
                    if self._compact or self.controller.no_home
                    else "Choose a server or paste a URL. To save a model from Ready, press Ctrl+S there."
                )
                status_kind = "info"
        if (
            not status
            and self.controller.active_tab.key == READY_TAB_KEY
            and not exact
            and not self.controller.query
            and rows
            and all(row.provider_key == Provider.FAST_AGENT.config_name for row in rows)
        ):
            status = (
                "Test models only. Tab for My Models, then Not ready for provider setup."
                if not self._compact
                else "Test models. Tab for local, twice for provider setup."
            )
            status_kind = "info"

        actions: list[SheetHint] = []
        if mine and self._can_connect and not self.controller.query:
            actions.append(action_hint("ctrl+r", "refresh", priority=PRIO_ACTION))

        if selected is not None and self.controller.context_options(selected) is not None:
            actions.append(action_hint("alt+c", "context", priority=1))
        catalog_action = "all" if self.controller.source == "curated" else "curated"
        if not mine and not exact:
            actions.append(action_hint("alt+a", catalog_action))

        inspecting = self.inspecting and detail is not None
        verb = self._verb()
        can_save = False
        if action or connecting:
            server = self._selected_server()
            verb = "show models" if server and server.catalog else "connect"
        elif selected is None:
            verb = ""
        elif selected.manual_entry:
            verb = "type ID"
        elif selected.option.activation_action and not self._dry_run:
            verb = "sign in"
        elif self._can_edit(selected):
            caps = self.controller.get_capabilities(self.controller.display_spec(selected))
            if caps and caps.reasoning_values:
                actions.insert(0, action_hint("f6", "effort", priority=PRIO_ACTION))
            actions.insert(0, action_hint("f3", "tune", priority=PRIO_ACTION))
            can_save = not self._save_block_reason(selected.selected_value)
            if can_save:
                actions.insert(
                    0, action_hint("ctrl+s", "save" if self._cols < 44 else "save as…", priority=3)
                )
        if selected:
            details = "info" if self._cols < 44 else "details"
            actions.insert(
                0, action_hint("f2", "hide" if self.show_detail else details, priority=3)
            )
        if not exact:
            actions.insert(0, action_hint("ctrl+g", "exact", priority=PRIO_ACTION))
        if self.controller.provider_suggestion:
            actions.insert(0, action_hint("tab", "fix provider", priority=PRIO_ACTION))
        if self.controller.query and not exact:
            actions.insert(0, action_hint("f4", "tabs", priority=3))
        if (
            not self._compact
            and not self._reference
            and selected
            and self._access(selected)[0].startswith("$ Metered")
        ):
            verb += " · $ Metered"
        hints = list_hints(
            enter=verb or None,
            actions=actions,
            has_query=bool(self.controller.query) and not exact,
            esc="back" if exact else True,
            blocking=self._startup or bool(self._reference),
            move=len(sheet_rows) > 1,
            in_subview=inspecting,
        )
        if self._compact:
            actions = [
                a
                for a in actions
                if a.key in {"ctrl+g", "f2", "f3", "f6", "ctrl+s", "ctrl+r", "tab"}
            ]
            hints = (
                esc_step_hint(
                    has_query=bool(self.controller.query) and not inspecting and not exact,
                    in_subview=inspecting or exact,
                    blocking=self._startup or bool(self._reference),
                ),
                action_hint("↑", ""),
                action_hint("↓", ""),
                *((enter_hint(verb),) if verb else ()),
            )
        return SheetFrame(
            title=self._title(),
            compact_controls=self._compact,
            show_header=bool(self._reference) or not self._compact,
            compact_actions=tuple(actions) if self._compact else (),
            summary=summary,
            rows=() if inspecting else tuple(sheet_rows),
            cursor=self._browse_cursor() if sheet_rows else -1,
            query=None if inspecting else self.controller.query,
            query_caret=self._query_caret,
            query_label="model"
            if exact
            else "filter all"
            if self.controller.source == "all" and not mine
            else "filter",
            query_placeholder=self._query_placeholder(catalog_action, can_save=can_save),
            status=status,
            status_kind=status_kind,
            hints=hints,
            empty_message="Enter to connect to a model endpoint"
            if connecting
            else ""
            if inspecting or status
            else "No models on this tab.",
            tabs=() if exact else tabs,
            active_tab=0 if exact else self.controller.active_tab_index,
            # Keep the list full-width: provider, model and access must be visible together.
            preview=detail.lines if detail and not inspecting else (),
            preview_share=0.45,
            detail=detail if inspecting else None,
            echo=None if inspecting else echo,
            echo_break="?",
            tall=True,
            fill_height=True,
        )

    def _query_placeholder(self, catalog_action: str, *, can_save: bool) -> str:
        if self.controller.exact_entry:
            return "e.g. responses.gpt-6.2-sol?reasoning=high"
        if self._my_models():
            return "saved name or URL…" if self._can_connect else "saved name…"
        if self._cols < 38 and catalog_action == "curated":
            return "alt+a curated"
        if self._cols < 48:
            return f"search · alt+a {catalog_action}"
        target = "model, provider or URL…" if self._can_connect else "model or provider…"
        connect = "  ·  + connect" if self._can_connect and self._cols >= 68 else ""
        save = "  ·  ctrl+s save as…" if self._cols >= 92 and can_save else ""
        return f"{target}  ·  alt+a {catalog_action}{connect}{save}"

    def _to_sheet_row(self, row: ModelPickerRow, *, index: int) -> SheetRow:
        badge = ""
        badge_slot = "muted"
        if row.is_current and not self._insert:
            badge = "last used" if self._startup else "current"
            badge_slot = "state.ok_tick"
        elif row.is_recent and (
            self._compact
            or self.controller.query
            or self.controller.active_tab.key != READY_TAB_KEY
        ):
            badge = "recent"
        elif row.is_default and not self._insert:
            badge = "default"
            badge_slot = "focus"
        elif row.is_overlay:
            badge = "overlay"
            badge_slot = "role.peer"
        elif row.option.fast:
            badge = "fast"
            badge_slot = "state.attention"

        spec = self.controller.display_spec(row)
        return self._route_row(row, index, spec, badge, badge_slot)

    @staticmethod
    def _row_effort(row: ModelPickerRow, spec: str) -> str:
        effort = dict(parse_qsl(spec.partition("?")[2])).get("reasoning", "")
        if (row.is_overlay or row.entered_spec) and not effort:
            effort = dict(parse_qsl(row.option.spec.partition("?")[2])).get("reasoning", "")
        return effort

    def _route_label(self, provider: str, value: str) -> str:
        """Share the provider column across model, alias and local server rows."""
        if self._cols < 48:
            width = 7 if self._cols < 38 else 9
            return f"{provider:<{width}} {value}"
        width = 15 if self._cols >= 56 else 11
        return f"{provider:<{width}}  {value}"

    def _server_row(self, server: LocalServer) -> SheetRow:
        ready = server.catalog is not None
        address = server.url.removeprefix("http://").removesuffix("/v1")
        return SheetRow(
            key=f"local:{server.name}:{server.url}",
            label=self._route_label(server.name, address),
            state_glyph="●" if ready else "○",
            state_slot="state.ok_tick" if ready else "muted",
            trail="Checking…" if self._checking_local else server.status,
        )

    def _route_row(
        self, row: ModelPickerRow, index: int, spec: str, badge: str, badge_slot: str
    ) -> SheetRow:
        provider = row.provider_label
        label = row.option.preset_token or row.option.label
        if row.is_overlay:
            inherited = row.inherited_provider
            provider = (
                PROVIDER_DISPLAY_NAME_OVERRIDES.get(inherited.config_name, inherited.display_name)
                if inherited
                else row.option.spec.partition(".")[0]
            )
            badge = "" if self._my_models() else ("session" if row.temporary else "saved")
            badge_slot = "role.peer"
        effort = self._row_effort(row, spec)
        access, slot = self._access(row)
        provider = provider.removesuffix(" (Plan)").removeprefix("GitHub ")
        # Reserve the trailing cells for the route, even on a narrow terminal.
        if self._cols < 66:
            access = access.partition(" · ")[0]
        if self._cols < 48:
            # Effort remains in the selected spec. Reserve short rows for the name and cost.
            effort = ""
            if badge == "fast":
                badge = ""
        if self._cols < 48 and row.provider_key == Provider.OPENAI.config_name:
            provider = "Legacy"
            label = label.removeprefix("openai.")
        if self._cols < 38 and access == "$ Metered":
            access = "$"
        return SheetRow(
            key=f"{row.provider_key}:{row.option.spec}:{index}",
            label=self._route_label(provider, label),
            meta=badge,
            meta_slot=badge_slot,
            badge=effort,
            badge_slot="muted",
            trail=access,
            trail_slot="state.warn_dim" if access.startswith("$") else slot,
            state_glyph=row.glyph if row.availability != "active" else "",
            state_slot=_availability_slot(row.availability),
            dim=row.availability == "inactive",
        )

    def _access(self, row: ModelPickerRow) -> tuple[str, str]:
        if row.credential_pending:
            return "checking…", "muted"
        if row.option.activation_action:
            return "Needs sign-in" if self._dry_run else "Sign in", "state.attention"
        if row.availability == "attention" and row.entered_spec:
            return "Access not checked", "muted"
        if row.availability != "active":
            if row.provider_key in VERTEX_DOCTOR_COMMANDS and row.disabled_reason:
                return row.disabled_reason, "muted"
            return "Not configured", "muted"
        if row.is_overlay and row.inherited_provider is None:
            label = f" · {row.credential_label}" if row.credential_label else ""
            return f"Cost unknown{label}", "role.peer"
        key = row.inherited_provider.config_name if row.inherited_provider else row.provider_key
        if key == Provider.CODEX_RESPONSES.config_name:
            return (
                "Plan · Token" if row.credential_label in ("api key", "env") else "Plan · OAuth"
            ), "state.ok_tick"
        if key == Provider.COPILOT.config_name:
            return "Quota · GitHub", "state.ok_tick"
        if key == Provider.FAST_AGENT.config_name:
            return "Local", "muted"
        if key == Provider.GENERIC.config_name:
            return "Cost unknown", "muted"
        cred = row.credential_label or ""
        if cred in ("api key", "env", "hf login") and key != Provider.META_AI.config_name:
            return "$ Metered · " + (
                "HF login" if cred == "hf login" else "API key"
            ), "state.attention"
        return cred or "Ready", "text"

    def _build_detail(self, row: ModelPickerRow) -> SheetDetail:
        strong_s = resolve_style("strong")
        muted_s = resolve_style("muted")
        ok_s = resolve_style("state.ok_tick")
        attn_s = resolve_style("state.attention")
        focus_s = resolve_style("focus")

        lines: list[Text] = []

        spec_line = Text()
        spec_line.append("model ID    " if row.manual_entry else "spec        ", style=muted_s)
        spec = self.controller.display_spec(row)
        if row.manual_entry:
            spec_line.append(f"{row.provider_key}.<model-id>", style=strong_s)
        else:
            spec_line.append(row.option.spec if row.is_overlay else spec, style=strong_s)
        lines.append(spec_line)

        doctor_command = VERTEX_DOCTOR_COMMANDS.get(row.provider_key)
        auth_line = Text()
        auth_line.append("auth        ", style=muted_s)
        if row.credential_pending:
            auth_line.append("checking credentials…", style=muted_s)
        elif row.option.activation_action is not None:
            auth_line.append(
                f"{row.glyph} sign-in required to run"
                if self._dry_run
                else f"{row.glyph} sign in / activate on select",
                style=attn_s,
            )
        elif row.provider_available and doctor_command:
            auth_line.append(f"{row.glyph} ADC found", style=ok_s)
            auth_line.append(" · model access not checked", style=muted_s)
        elif row.provider_available:
            access, slot = self._access(row)
            auth_line.append(f"{row.glyph} ready", style=ok_s)
            auth_line.append(f" · {access}", style=resolve_style(slot))
        else:
            reason = row.disabled_reason or "not configured"
            auth_line.append(f"{row.glyph} {reason}", style=muted_s)
        lines.append(auth_line)

        if doctor_command:
            config = self.controller.snapshot.config_payload
            if row.provider_key == Provider.ANTHROPIC_VERTEX.config_name:
                # The detail pane only describes config/env; don't discover ADC here.
                project, _ = anthropic_vertex_project_setting(config)
                location = resolve_anthropic_vertex_location(config)
            else:
                settings = google_vertex_settings(config)
                project = vertex_project(settings)
                location = vertex_location(settings)
            if project:
                lines.append(Text(f"project     {project}", style=muted_s))
            if location:
                lines.append(Text(f"location    {location}", style=muted_s))
            if not row.provider_available:
                lines.append(
                    Text(
                        "Needs a Cloud project and Application Default Credentials (ADC).",
                        style=muted_s,
                    )
                )
                lines.append(Text("The gcloud CLI is optional with existing ADC.", style=muted_s))
                lines.append(Text(doctor_command, style=focus_s))

        if row.is_overlay:
            ov_line = Text()
            ov_line.append("name        ", style=muted_s)
            ov_line.append(row.option.preset_token or row.option.spec, style=focus_s)
            if self._insert:
                ov_line.append(" · worker needs the same saved model", style=muted_s)
            lines.append(ov_line)

        if row.option.fast:
            fast_line = Text()
            fast_line.append("tier        ", style=muted_s)
            fast_line.append("fast", style=attn_s)
            lines.append(fast_line)

        caps = None if row.manual_entry else self.controller.get_capabilities(spec)
        if caps is not None:
            if caps.context_window:
                ctx_line = Text()
                ctx_line.append("context     ", style=muted_s)
                ctx_line.append(format_context_window(caps.context_window), style=strong_s)
                if caps.supports_long_context:
                    if caps.long_context_enabled:
                        ctx_line.append(" · long context on", style=focus_s)
                    else:
                        available = format_context_window(caps.long_context_window)
                        ctx_line.append(f" · {available} available", style=muted_s)
                    ctx_line.append(" · alt+c", style=muted_s)
                if caps.compact_at:
                    point = caps.compact_at.describe(caps.context_window)
                    ctx_line.append(f" · compact at {point}", style=muted_s)
                lines.append(ctx_line)
            if caps.reasoning_values:
                r_line = Text()
                r_line.append("reasoning   ", style=muted_s)
                setting = self._row_effort(row, spec) or caps.default_reasoning.removeprefix(
                    "effort="
                )
                for level in caps.reasoning_values:
                    if level == setting:
                        r_line.append(f"[{level}] ", style=focus_s)
                    else:
                        r_line.append(f"{level} ", style=muted_s)
                lines.append(r_line)
                if setting == "persistent":
                    lines.append(
                        Text(
                            f"{persistent_budget_label(caps.provider)} · /stop to end",
                            style=attn_s,
                        )
                    )
            if caps.web_search_supported:
                ws_line = Text()
                ws_line.append("web search  ", style=muted_s)
                ws_line.append("● supported", style=ok_s)
                lines.append(ws_line)
            if caps.cache_ttl_default:
                c_line = Text()
                c_line.append("cache       ", style=muted_s)
                c_line.append(f"{caps.cache_ttl_default} default ttl", style=muted_s)
                lines.append(c_line)

        if not self.inspecting:
            # The exact selection already has its own echo line.
            if not row.is_overlay and not row.manual_entry:
                lines.pop(0)
            if row.description:
                lines.append(Text(row.description, style=muted_s))
            return SheetDetail(lines=tuple(lines))

        if row.description:
            lines.append(Text(""))
            lines.append(Text(row.description, style=muted_s))

        lines.append(Text(""))
        act_line = Text()
        act_line.append("enter       ", style=muted_s)
        act_line.append(self._echo_for_row(row), style=strong_s)
        lines.append(act_line)

        legend_line = Text()
        legend_line.append("● ready · ○ sign-in required · ✗ not configured", style=muted_s)
        lines.append(legend_line)

        detail_title = row.option.preset_token or row.option.label
        return SheetDetail(
            title=detail_title,
            meta=row.provider_label,
            lines=tuple(lines),
            scroll=self._detail_scroll,
        )

    def _title(self) -> str:
        if self._dry_run:
            return f"Preview {self._reference}"
        if self._reference:
            return (
                f"Set {self._reference}" if self._compact else f"Select model for {self._reference}"
            )
        if self._startup:
            return "Start with a model"
        return "Insert model name" if self._insert else "Switch model"

    def _echo_for_row(self, row: ModelPickerRow) -> str:
        if row.manual_entry:
            return f"Enter a model ID for {row.provider_label}"
        if not self._dry_run:
            if row.credential_pending:
                return f"Checking {row.provider_label} credentials…"
            if row.option.activation_action:
                return f"Sign in / activate {row.provider_label}"
        return self.controller.selection_spec(row)

    def _handle_picker_key(self, event: InputEvent) -> SheetStep[ModelPickerOutcome | None] | None:
        """Editing the filter never changes a route or its reasoning level."""
        query = self.controller.query
        if self._chord:
            self._chord = False
            if isinstance(event, TextEvent) and event.text in ("2", "3", "6"):
                event = KeyEvent("f" + event.text)
            else:
                return SheetStep()
        if isinstance(event, KeyEvent):
            name = event.name
            if name == "ctrl_x":
                self._chord = True
                self._status = "^x 2 details · 3 configure · 6 reasoning"
                self._status_kind = "info"
                return SheetStep()
            if name == "ctrl_g" or (
                name == "escape" and self.controller.exact_entry and not self.inspecting
            ):
                self._toggle_exact_entry()
                return SheetStep()
            if name == "tab" and self.controller.provider_suggestion:
                corrected = re.sub(
                    r"^[^./]+", self.controller.provider_suggestion, query.strip(), count=1
                )
                self.controller.set_query(corrected)
                self._query_caret = len(corrected)
                return SheetStep()
            if self.controller.exact_entry and name in (
                "tab",
                "shift_tab",
                "f4",
                "ctrl_l",
                "alt_a",
                "ctrl_r",
            ):
                return SheetStep()
            if name == "ctrl_r" and self._local_actions():
                return self._refresh_local()
            if self._on_connect():
                if name == "enter":
                    return self._connect(server=self._selected_server())
                if name in ("f1", "f2", "f3", "f6", "shift_f6", "ctrl_s", "alt_c"):
                    return SheetStep()
            if name in ("f1", "f2"):
                self._toggle_detail()
                return SheetStep()
            if name == "f4":
                return self._select_tab(
                    (self.controller.active_tab_index + 1) % len(self.controller.tabs)
                )
            if name in ("f3", "f6", "shift_f6", "ctrl_s"):
                return self._edit_model(name)
            if name == "enter" and self._url_query():
                return self._connect(query)
            if not query or (self.inspecting and name not in ("backspace", "ctrl_u", "ctrl_w")):
                if self.controller.exact_entry and name in ("left", "right"):
                    return SheetStep()
                return None
            edit = apply_single_line_edit_key(
                query, self._query_caret, name, clear_all_at_zero_ctrl_u=True
            )
            if edit is None:
                return None
            value, self._query_caret, changed = edit
            if changed:
                self.controller.set_query(value)
                self._compact_detail = False
                self._connect_cursor = None
                self._detail_scroll = 0
            return SheetStep()
        text = event.text
        if isinstance(event, PasteEvent):
            text = text.strip()
            if "--model-auth" in text.casefold() or "--model-api-key-env" in text.casefold():
                self._status = "Paste only the URL. Choose credentials separately in + Connect."
                self._status_kind = "warning"
                return SheetStep()
            text = re.sub(r"^--model-url(?:\s+|=)", "", text, flags=re.I).strip()
            if text.lstrip("\"'").casefold().startswith(("http://", "https://")):
                return self._connect(text)
            if "://" in text:
                self._status = "Paste just the endpoint URL to connect."
                self._status_kind = "warning"
                return SheetStep()
        if not query and text == "?":
            if not self._on_connect():
                self._toggle_detail()
            return SheetStep()
        if text == "+" and not self.controller.exact_entry:
            return self._connect()
        text = "".join(c for c in text if c.isprintable())
        at = min(self._query_caret, len(query))
        value = query[:at] + text + query[at:]
        if value.casefold().startswith(("http://", "https://")):
            self.controller.clear_query()
            self._query_caret = 0
            return self._connect(value)
        self.controller.set_query(value)
        self._connect_cursor = None
        self._query_caret = at + len(text)
        self._compact_detail = False
        self._detail_scroll = 0
        return SheetStep()

    def _handle_browse(self, event: InputEvent) -> SheetStep[ModelPickerOutcome | None] | None:
        self._status = ""
        is_enter = isinstance(event, KeyEvent) and event.name == "enter"
        if not is_enter:
            self._armed_inactive_spec = None

        if isinstance(event, KeyEvent) and event.row_index is not None:
            self._set_browse_cursor(event.row_index)
            return SheetStep()

        step = self._handle_picker_key(event)
        if step is not None:
            return step

        if self.inspecting and isinstance(event, KeyEvent):
            if event.name == "escape":
                self._toggle_detail()
                return SheetStep()
            if event.name in ("up", "down", "pageup", "pagedown"):
                event = KeyEvent(f"shift_{event.name}")

        if isinstance(event, KeyEvent):
            name = event.name
            if name == "ctrl_d":
                if self.controller.query:
                    return SheetStep()
                return SheetStep(done=True, result=None)
            if name == "escape":
                if self.controller.query:
                    self.controller.clear_query()
                    self._query_caret = 0
                    self._detail_scroll = 0
                    return SheetStep()
                return SheetStep(done=True, result=None)
            if name == "alt_c":
                self.controller.toggle_long_context()
                self._detail_scroll = 0
                return SheetStep()
            if name in ("ctrl_l", "alt_a"):
                self.controller.toggle_catalog_source()
                self._compact_detail = False
                self._detail_scroll = 0
                return SheetStep()
            if (
                next_tab := step_tab_index(
                    self.controller.active_tab_index, len(self.controller.tabs), event
                )
            ) is not None:
                return self._select_tab(next_tab)
            new_cursor = step_list_cursor(
                self._browse_cursor(),
                len(self.controller.visible_rows()) + self._action_count(),
                name,
                page_step=8,
            )
            if new_cursor is not None:
                self._set_browse_cursor(new_cursor)
                return SheetStep()
            scroll_delta = detail_scroll_delta(event)
            if scroll_delta is not None:
                self._detail_scroll = max(0, self._detail_scroll + scroll_delta)
                return SheetStep()
            if name == "enter":
                return self._confirm_browse_selection()
            return SheetStep()

        return SheetStep()

    def _confirm_browse_selection(self) -> SheetStep[ModelPickerOutcome | None]:
        row = self.controller.selected_row()
        if row is None:
            return SheetStep()
        if row.manual_entry:
            self._toggle_exact_entry()
            self.controller.set_query(f"{row.provider_key}.")
            self._query_caret = len(self.controller.query)
            return SheetStep()

        result = self.controller.selected_result()
        if result is None:
            return SheetStep()

        if self._dry_run:
            if row.temporary:
                self._status = "Dry run · choose a saved model or a catalog entry."
                self._status_kind = "info"
                return SheetStep()
            return self._resolved(result.selected_model)

        if result.activation_action:
            return SheetStep(done=True, result=result)

        if (self._insert or self._reference) and row.temporary:
            self._status = self._save_block_reason(row.selected_value) or (
                "Press Ctrl+S to save this temporary model before assigning a reference."
                if self._reference
                else "Session only · save a copy before sharing it with workers."
            )
            self._status_kind = "warning"
            return SheetStep()
        if row.availability == "inactive":
            if self._armed_inactive_spec != row.option.spec:
                self._armed_inactive_spec = row.option.spec
                reason = row.disabled_reason or "not configured"
                self._status = (
                    "See details for Vertex setup · press enter again to select anyway"
                    if row.provider_key in VERTEX_DOCTOR_COMMANDS
                    else f"{row.provider_label} ({reason}) — press enter again to select anyway"
                )
                self._status_kind = "warning"
                return SheetStep()
            self._armed_inactive_spec = None

        return SheetStep(done=True, result=result)


async def run_live_model_selection(
    run_sheet_fn: Callable[
        [InteractiveSheet[ModelPickerOutcome | None]],
        Awaitable[ModelPickerOutcome | None],
    ],
    *,
    settings: Settings | None = None,
    config_path: str | Path | None = None,
    env_dir: str | Path | None = None,
    initial_provider: str | None = None,
    default_model: str | None = None,
    recent_models: Sequence[str] = (),
    activate_provider_fn: Callable[[ProviderActivation], Awaitable[bool]] | None = None,
    snapshot_builder: Callable[..., ModelPickerSnapshot] | None = None,
    copilot_preflight_fn: Callable[[dict[str, object]], Awaitable[bool]] | None = None,
    is_turn_active: Callable[[], bool] | bool = False,
    agent_name: str | None = None,
    insert: bool = False,
    reference: ModelReferenceSelection | None = None,
    initial_query: str = "",
) -> str | None:
    """Coordinate ``ModelPickerSheet`` with provider activation and snapshot refreshes.

    Loops ``ModelPickerSheet``: when an unauthenticated/activatable provider is chosen,
    invokes ``activate_provider_fn(action)`` and re-opens the sheet with a refreshed
    snapshot on the same provider until a concrete ``resolved_model`` is returned or the
    user cancels.
    """
    provider = initial_provider
    pending_query = initial_query
    focus_spec: str | None = None
    confirmed_copilot_auth = False
    start_path = Path(env_dir) if env_dir is not None else None
    resolved_config_path = Path(config_path) if isinstance(config_path, str) else config_path
    pending_status = ""
    if copilot_preflight_fn is None and snapshot_builder is None:
        copilot_preflight_fn = preflight_copilot_auth

    while True:
        if snapshot_builder is not None:
            snapshot = await asyncio.to_thread(
                snapshot_builder,
                config_path=resolved_config_path,
                start_path=start_path,
            )
        else:
            snapshot = await asyncio.to_thread(
                build_snapshot,
                resolved_config_path,
                config_payload=settings.model_dump() if settings is not None else None,
                start_path=start_path,
                copilot_authenticated=confirmed_copilot_auth,
                defer_adc=insert,
            )

        controller = await asyncio.to_thread(
            ModelPickerController,
            snapshot,
            config_path=resolved_config_path,
            start_path=start_path,
            no_home=settings is not None and settings._fast_agent_no_home,
            initial_provider=initial_provider,
            initial_model_spec=default_model,
            default_model=default_model,
            recent_models=recent_models,
        )
        if confirmed_copilot_auth:
            controller.apply_copilot_status(True)
        if pending_status and provider:
            controller.select_tab(provider)
        elif insert:
            # The current chat is context, not an insertion preference.
            if any(
                tab.key == "ready" and controller.tab_total_count(tab) for tab in controller.tabs
            ):
                controller.select_tab("ready")
            controller.home()
        if pending_query:
            controller.set_query(pending_query)
        if focus_spec:
            for i, row in enumerate(controller.visible_rows()):
                if controller.selection_spec(row) == focus_spec:
                    controller.set_cursor(i)
                    break

        sheet = ModelPickerSheet(
            controller,
            agent_name=agent_name,
            insert=insert,
            reference=reference,
            show_detail=False,
            initial_status=pending_status,
            copilot_preflight=copilot_preflight_fn,
            is_turn_active=is_turn_active,
        )
        outcome = await run_sheet_fn(sheet)
        if outcome is None:
            return None
        action = outcome.activation_action
        if action is None:
            return outcome.selected_model
        if activate_provider_fn is None or not await activate_provider_fn(action):
            return None
        confirmed_copilot_auth = action.provider == Provider.COPILOT or any(
            p.provider == Provider.COPILOT and p.active for p in controller.snapshot.providers
        )
        pending_query = controller.query
        provider = action.provider.config_name
        focus_spec = outcome.selected_model
        pending_status = f"{action.provider.display_name} activated."


__all__ = [
    "ModelPickerOutcome",
    "ModelPickerSheet",
    "run_live_model_selection",
]
