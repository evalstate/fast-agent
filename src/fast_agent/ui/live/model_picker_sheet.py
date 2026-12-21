"""Interactive live bottom-sheet for model selection, provider activation, and local llama.cpp discovery."""

from __future__ import annotations

import asyncio
import os
import re
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import parse_qsl

from rich.text import Text

from fast_agent.llm.llamacpp_discovery import (
    LlamaCppDiscoveryError,
    candidate_local_llamacpp_urls,
    default_overlay_name_for_model,
    discover_llamacpp_models,
    normalize_llamacpp_url,
    uniquify_overlay_name,
)
from fast_agent.llm.model_overlays import (
    LoadedModelOverlay,
    ModelOverlayConnection,
    ModelOverlayManifest,
    ModelOverlayMetadata,
    ModelOverlayPicker,
    is_ephemeral_model_overlay,
    load_model_overlay_registry,
    write_model_overlay_manifest,
)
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
from fast_agent.ui.live.model_connection import LocalServer, find_local_servers, local_choices
from fast_agent.ui.live.sheet_host import (
    FilterListNav,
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
    LLAMACPP_PROVIDER_KEY,
    VERTEX_DOCTOR_COMMANDS,
    ModelAvailability,
    ModelPickerSnapshot,
    ProviderActivation,
    build_snapshot,
    infer_initial_picker_provider,
    normalize_generic_model_spec,
)
from fast_agent.ui.model_picker_state import (
    LOCAL_TAB_KEY,
    OVERLAYS_TAB_KEY,
    PROVIDER_DISPLAY_NAME_OVERRIDES,
    READY_TAB_KEY,
    LocalLlamaCppModel,
    ModelPickerController,
    ModelPickerRow,
    format_context_window,
    format_reasoning_gauge,
    is_generic_custom_model,
    is_llamacpp_import_model,
    validate_custom_model_spec,
)
from fast_agent.ui.sheet_hints import (
    PRIO_ACTION,
    action_hint,
    enter_hint,
    esc_hint,
    esc_step_hint,
    list_hints,
)
from fast_agent.ui.sheet_primitives import SheetDetail, SheetFrame, SheetHint, SheetRow, SheetTab

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

DEFAULT_LLAMACPP_PROBE_TIMEOUT_SECONDS = 1.5
_LLAMACPP_CUSTOM_ROW_KEY = "__llamacpp_custom__"

type _SheetMode = Literal["browse", "custom_spec", "llamacpp", "tune", "connect", "save"]

_RECONNECT = "Session bearer. Press + to reconnect using an environment variable."
_CONNECT_ACTION = SheetRow(
    key="connect",
    state_glyph="+",
    state_slot="focus",
    label="Connect to endpoint…",
    trail="paste URL",
    trail_slot="focus",
)


@dataclass(frozen=True, slots=True)
class ModelPickerOutcome:
    """Result returned when ``ModelPickerSheet`` finishes."""

    resolved_model: str | None
    activation_action: ProviderActivation | None = None
    refer_to_docs_provider: str | None = None
    provider: str | None = None
    selected_model: str | None = None


@dataclass(frozen=True, slots=True)
class LlamaCppProbeResult:
    """Normalized result of probing a local ``llama-server`` endpoint."""

    models: tuple[LocalLlamaCppModel, ...] = ()
    server_url: str | None = None
    router_mode: bool = False
    error: str | None = None


def _availability_slot(availability: ModelAvailability) -> str:
    if availability == "active":
        return "state.ok_tick"
    if availability == "attention":
        return "state.attention"
    return "muted"


def normalize_llamacpp_model_spec(raw: str) -> str | None:
    """Normalize a user-entered llama.cpp model ID into a resolvable ``ModelFactory`` spec."""
    candidate = raw.strip()
    if not candidate:
        return None
    if candidate.startswith("llamacpp."):
        candidate = candidate[len("llamacpp.") :].strip()
    elif candidate.startswith("llamacpp/"):
        candidate = candidate[len("llamacpp/") :].strip()
    if not candidate:
        return None
    if candidate.startswith(
        ("openresponses.", "openresponses/", "generic.", "generic/", "openai.", "openai/")
    ):
        return candidate
    return f"openresponses.{candidate}"


def _persist_llamacpp_overlay_sync(
    model: LocalLlamaCppModel,
    *,
    start_path: Path | None = None,
) -> str:
    """Write or reuse a runnable OpenResponses overlay manifest for a discovered llama.cpp model."""
    assert model.server_url is not None
    endpoints = normalize_llamacpp_url(model.server_url)
    base_url = endpoints.request_base_url

    registry = load_model_overlay_registry(start_path=start_path)
    existing_names: set[str] = set()
    overlay_name: str | None = None
    replace_existing = False
    for existing in registry.overlays:
        existing_names.add(existing.name)
        if (
            existing.provider == Provider.OPENRESPONSES
            and existing.model_name == model.model_id
            and (existing.manifest.connection.base_url or "").rstrip("/") == base_url.rstrip("/")
        ):
            overlay_name = existing.name
            replace_existing = True
            break

    if overlay_name is None:
        base_name = default_overlay_name_for_model(model.model_id)
        overlay_name = uniquify_overlay_name(base_name, existing_names=existing_names)

    manifest = ModelOverlayManifest(
        name=overlay_name,
        provider=Provider.OPENRESPONSES,
        model=model.model_id,
        connection=ModelOverlayConnection(
            base_url=base_url,
            auth="none",
        ),
        metadata=ModelOverlayMetadata(
            context_window=model.effective_context_window,
        ),
        picker=ModelOverlayPicker(
            label=model.model_id,
            description="Imported from llama.cpp",
            current=True,
        ),
    )
    write_model_overlay_manifest(
        manifest,
        start_path=start_path,
        replace=replace_existing,
    )
    return overlay_name


async def persist_llamacpp_overlay(
    model: LocalLlamaCppModel,
    *,
    start_path: Path | None = None,
) -> str:
    """Persist a runnable llama.cpp overlay manifest off the event loop and return its alias."""
    return await asyncio.to_thread(
        _persist_llamacpp_overlay_sync,
        model,
        start_path=start_path,
    )


def _is_http_url(text: str) -> bool:
    stripped = text.strip().casefold()
    return stripped.startswith(("http://", "https://"))


def _probe_candidate_urls(explicit_url: str | None = None) -> tuple[str, ...]:
    candidates: list[str] = []
    if explicit_url and explicit_url.strip():
        candidates.append(explicit_url.strip())
    else:
        env_url = os.environ.get("LLAMA_CPP_URL", "").strip()
        if env_url:
            candidates.append(env_url)
        candidates.append("http://127.0.0.1:8080/v1")
        for url in candidate_local_llamacpp_urls():
            if url not in candidates:
                candidates.append(url)
    return tuple(dict.fromkeys(candidates))


async def probe_local_llamacpp(
    url: str | None = None,
    *,
    timeout_seconds: float = DEFAULT_LLAMACPP_PROBE_TIMEOUT_SECONDS,
) -> LlamaCppProbeResult:
    """Probe local ``llama-server`` endpoints with a short timeout and return discovered models."""
    candidates = _probe_candidate_urls(url)
    last_error: str | None = None
    for candidate in candidates:
        try:
            catalog = await discover_llamacpp_models(
                url=candidate,
                timeout_seconds=timeout_seconds,
            )
        except LlamaCppDiscoveryError as exc:
            last_error = str(exc)
            continue
        except Exception as exc:
            last_error = str(exc)
            continue

        models = tuple(
            LocalLlamaCppModel(
                model_id=entry.model_id,
                spec=normalize_llamacpp_model_spec(entry.model_id)
                or f"openresponses.{entry.model_id}",
                status=entry.status,
                runtime_context_window=entry.runtime_context_window,
                configured_context_window=entry.configured_context_window,
                training_context_window=entry.training_context_window,
                server_url=catalog.endpoints.server_url,
                router_mode=catalog.router_mode,
            )
            for entry in catalog.models
        )
        return LlamaCppProbeResult(
            models=models,
            server_url=catalog.endpoints.server_url,
            router_mode=catalog.router_mode,
        )

    attempted = ", ".join(candidates)
    return LlamaCppProbeResult(
        error=last_error or f"No running llama-server found (tried {attempted}).",
    )


class ModelPickerSheet(InteractiveSheet[ModelPickerOutcome | None]):
    """Interactive live bottom-sheet for browsing, filtering, and switching models."""

    def __init__(
        self,
        controller: ModelPickerController,
        *,
        agent_name: str | None = None,
        initial_status: str = "",
        initial_status_kind: Literal["info", "warning", "error"] = "info",
        llamacpp_probe_fn: Callable[[str | None], Awaitable[LlamaCppProbeResult]] | None = None,
        llamacpp_overlay_fn: Callable[[LocalLlamaCppModel], Awaitable[str]] | None = None,
        is_turn_active: Callable[[], bool] | bool = False,
        show_detail: bool = True,
        startup: bool = False,
        insert: bool = False,
    ) -> None:
        self.controller = controller
        self._startup = startup
        self._insert = insert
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
        self._status_kind: Literal["info", "warning", "error"] = initial_status_kind
        self._is_turn_active = is_turn_active
        self._finish_cb: Callable[[ModelPickerOutcome | None], None] | None = None
        self._armed_inactive_spec: str | None = None

        # Inline custom-spec sub-mode state
        self._custom_text = ""
        self._custom_caret = 0
        self._armed_custom_spec: str | None = None

        # Inline llama.cpp discovery sub-mode state
        self._llamacpp_probe_fn = llamacpp_probe_fn or probe_local_llamacpp
        self._llamacpp_overlay_fn = llamacpp_overlay_fn
        self._llamacpp_nav = FilterListNav(page_step=8)
        self._llamacpp_models: tuple[LocalLlamaCppModel, ...] = controller.llamacpp_models
        self._llamacpp_server_url: str | None = None
        self._llamacpp_router_mode = False
        self._llamacpp_probing = False
        self._llamacpp_probe_gen = 0
        self._llamacpp_error = ""

    def set_finish_callback(self, callback: Callable[[ModelPickerOutcome | None], None]) -> None:
        self._finish_cb = callback

    def _turn_active(self) -> bool:
        if self._insert:
            return False
        if callable(self._is_turn_active):
            return bool(self._is_turn_active())
        return bool(self._is_turn_active)

    @property
    def _llamacpp_query(self) -> str:
        return self._llamacpp_nav.query

    @_llamacpp_query.setter
    def _llamacpp_query(self, value: str) -> None:
        self._llamacpp_nav.query = value

    @property
    def _llamacpp_cursor(self) -> int:
        return self._llamacpp_nav.cursor

    @_llamacpp_cursor.setter
    def _llamacpp_cursor(self, value: int) -> None:
        self._llamacpp_nav.cursor = value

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

    def apply_copilot_status(
        self,
        authenticated: bool,
        *,
        credential_label: str | None = None,
    ) -> bool:
        """Apply an async Copilot credential probe result to the underlying controller."""
        return self.controller.apply_copilot_status(
            authenticated,
            credential_label=credential_label,
        )

    def frame(self) -> SheetFrame:
        if self._child is not None:
            return self._child.frame()
        if self._mode == "custom_spec":
            return self._custom_spec_frame()
        if self._mode == "llamacpp":
            return self._llamacpp_frame()
        return self._browse_frame()

    def initial_effect(self) -> Callable[[], Awaitable[None]] | None:
        return self._refresh_local().effect if self._my_models() else None

    def handle(self, event: InputEvent) -> SheetStep[ModelPickerOutcome | None] | None:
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
        if self._mode == "custom_spec":
            return self._handle_custom_spec(event)
        if self._mode == "llamacpp":
            return self._handle_llamacpp(event)
        return self._handle_browse(event)

    def _verb(self) -> str:
        if self._insert:
            return "insert"
        if self._startup:
            return "start"
        return "queue" if self._turn_active() else "switch"

    def _resolved(self, spec: str) -> SheetStep[ModelPickerOutcome | None]:
        return SheetStep(
            done=True,
            result=ModelPickerOutcome(
                resolved_model=spec,
                selected_model=spec,
                provider=infer_initial_picker_provider(spec),
            ),
        )

    def _finish_child(self, spec: str | None) -> SheetStep[ModelPickerOutcome | None]:
        mode, row = self._mode, self._editing_row
        self._mode, self._child, self._editing_row = "browse", None, None
        # Save as… can open My Models without a tab-navigation event.
        if self._my_models() and not self._checked_local and (spec is None or mode == "save"):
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
            start_path=self.controller.start_path,
            config_path=self.controller.config_path,
            on_saved=self._on_saved,
        )
        self._mode = "save"
        return SheetStep()

    def _connect(
        self, url: str = "", *, server: LocalServer | None = None
    ) -> SheetStep[ModelPickerOutcome | None]:
        from fast_agent.ui.live.model_connection import ModelConnection

        child = ModelConnection(
            initial_url=url,
            config_payload=self.controller.snapshot.config_payload,
            insert=self._insert,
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
            or row.refer_to_docs
            or row.llamacpp_model
            or (row.availability != "active" and not row.entered_spec)
            or is_generic_custom_model(row.provider_key, row.option)
            or is_llamacpp_import_model(row.provider_key, row.option)
        )

    def _session_bearer(self, spec: str) -> bool:
        access = self.controller.snapshot.overlay_access.get(spec.partition("?")[0])
        return access is not None and access.session_bearer

    def _edit_model(self, name: str) -> SheetStep[ModelPickerOutcome | None]:
        row = self.controller.selected_row()
        if row is None or not self._can_edit(row):
            return SheetStep()
        spec = self.controller.selection_spec(row)
        if name == "ctrl_s":
            if self._session_bearer(spec):
                self._status, self._status_kind = _RECONNECT, "warning"
                return SheetStep()
            return self._save_as(spec)

        from fast_agent.ui.live.model_tuning import ModelTuning, cycle_effort

        caps = self.controller.get_capabilities(self.controller.display_spec(row))
        if name == "f3":
            self._editing_row = row
            self._child = ModelTuning(
                spec,
                caps,
                allow_save=not self._session_bearer(spec),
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
            self.controller.unified
            and not self.controller.exact_entry
            and self.controller.active_tab.key == OVERLAYS_TAB_KEY
        )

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
        if not self._my_models():
            return 0
        return 1 if self.controller.query else 1 + len(self._local_choices)

    def _on_connect(self) -> bool:
        return self._my_models() and (
            self._connect_cursor is not None
            or (not self.controller.query and not self.controller.visible_rows())
        )

    def _selected_server(self) -> LocalServer | None:
        if self._my_models() and self._connect_cursor and not self.controller.query:
            return self._local_choices[self._connect_cursor - 1]
        return None

    def _browse_cursor(self) -> int:
        if not self._my_models():
            return self.controller.cursor
        if self._on_connect():
            return self._connect_cursor or 0
        if not self.controller.visible_rows() or self.controller.cursor < 0:
            return -1
        return self._action_count() + self.controller.cursor

    def _set_browse_cursor(self, index: int) -> None:
        if self._my_models():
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
        if self._my_models():
            self.controller.home()
        self._compact_detail = False
        self._detail_scroll = 0
        return self._refresh_local() if self._my_models() else SheetStep()

    def _browse_frame(self) -> SheetFrame:
        unified = self.controller.unified
        connecting = unified and self._url_query()
        mine = self._my_models() and not connecting
        action = self._on_connect() and not connecting
        exact = self.controller.exact_entry
        rows = () if connecting else self.controller.visible_rows()
        tabs = tuple(
            SheetTab(
                label=tab.label,
                key=tab.key,
                badge="" if unified and tab.synthetic else tab.glyph,
                badge_slot=_availability_slot(tab.availability),
                label_slot="state.ok_tick" if tab.key == "ready" else "",
            )
            for tab in self.controller.tabs
        )

        sheet_rows = [_CONNECT_ACTION] if mine else []
        if mine and not self.controller.query:
            sheet_rows.extend(self._server_row(s) for s in self._local_choices)
        grouped = (
            unified
            and not self._compact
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
        elif unified and not exact:
            count = "1 model" if len(rows) == 1 else f"{len(rows)} models"
            summary_parts.append("temporary model" if connecting else count)
        if not unified or self.controller.source != "curated":
            summary_parts.append(self.controller.source)
        if self.controller.widened_all_providers:
            summary_parts.append("all providers")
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
                else "Discover models on a llama.cpp, vLLM or compatible server"
            )
        elif selected is not None:
            echo = self._echo_for_row(selected)

        status = self._status
        status_kind = self._status_kind
        if not status and unified and not rows and not action and not connecting:
            if exact and not self.controller.query:
                status = "Use the same name or provider.model as --model. Paste a URL to connect."
                status_kind = "info"
            elif self.controller.query:
                status = (
                    self.controller.query_error or "No matches on this tab. Try Ready or Ctrl+G."
                )
                status_kind = "warning"
        if not status and mine and not rows:
            status = (
                "No matching models. Esc clears the filter."
                if self.controller.query
                else "Use Ctrl+S on a model to save a copy here."
            )
            status_kind = "info"
        if not status and self.controller.widened_all_providers:
            status = f"widened across all providers ({len(rows)} matches)"
            status_kind = "info"

        actions: list[SheetHint] = []
        if mine and not self.controller.query:
            actions.append(action_hint("ctrl+r", "refresh", priority=PRIO_ACTION))
        if not self._startup and self.controller.active_tab.key == LOCAL_TAB_KEY:
            actions.append(action_hint("ctrl+r", "probe"))
        if not turn_active and not exact:
            actions.append(action_hint("ctrl+g", "exact" if unified else "custom"))
        if selected is not None and self.controller.context_options(selected) is not None:
            actions.append(action_hint("alt+c", "context", priority=1 if unified else PRIO_ACTION))
        if not mine and not exact:
            actions.append(action_hint("alt+a", "all"))

        inspecting = self.inspecting and detail is not None
        if unified:
            verb = self._verb()
            if action or connecting:
                server = self._selected_server()
                verb = "show models" if server and server.catalog else "connect"
            elif selected is None:
                verb = ""
            elif selected.option.activation_action:
                verb = "sign in"
            elif self._can_edit(selected):
                caps = self.controller.get_capabilities(self.controller.display_spec(selected))
                if caps and caps.reasoning_values:
                    actions.insert(0, action_hint("f6", "effort", priority=PRIO_ACTION))
                actions.insert(0, action_hint("f3", "tune", priority=PRIO_ACTION))
                if not self._session_bearer(selected.selected_value):
                    actions.insert(0, action_hint("ctrl+s", "save as…", priority=3))
            if selected:
                actions.insert(
                    0, action_hint("f2", "hide" if self.show_detail else "details", priority=3)
                )
            if self.controller.provider_suggestion:
                actions.insert(0, action_hint("tab", "fix provider", priority=PRIO_ACTION))
            if not exact:
                actions.insert(
                    0, action_hint("f4" if self.controller.query else "←→", "tabs", priority=3)
                )
            if not self._compact and selected and self._access(selected)[0].startswith("$ Metered"):
                verb += " · $ Metered"
            hints = list_hints(
                enter=verb or None,
                actions=actions,
                has_query=bool(self.controller.query) and not exact,
                esc="back" if exact else True,
                blocking=self._startup,
                move=len(sheet_rows) > 1,
                in_subview=inspecting,
            )
            if self._compact:
                actions = [a for a in actions if a.key in {"f2", "f3", "f6", "ctrl+s", "ctrl+r"}]
                hints = (
                    esc_step_hint(
                        has_query=bool(self.controller.query) and not inspecting,
                        in_subview=inspecting,
                        blocking=self._startup,
                    ),
                    action_hint("↑", ""),
                    action_hint("↓", ""),
                    *((enter_hint(verb),) if verb else ()),
                )
        elif self._compact:
            hints = (
                esc_step_hint(
                    has_query=bool(self.controller.query) and not inspecting,
                    in_subview=inspecting,
                    blocking=self._startup,
                ),
                action_hint("↑", ""),
                action_hint("↓", ""),
                action_hint(
                    "f1" if self.controller.query else "?", "list" if inspecting else "detail"
                ),
                enter_hint("queue" if turn_active else "select"),
            )
        else:
            hints = list_hints(
                enter="queue for next turn" if turn_active else "select",
                actions=actions,
                detail=True,
                show_scroll=self.show_detail,
                has_query=bool(self.controller.query),
                blocking=self._startup,
            )
        return SheetFrame(
            title=(
                ("start with" if self._startup else "insert" if self._insert else "switch")
                + " model"
            )
            if unified
            else "model",
            compact_controls=self._compact,
            show_header=not self._compact,
            compact_actions=tuple(actions) if self._compact else (),
            summary=summary,
            rows=() if inspecting else tuple(sheet_rows),
            cursor=self._browse_cursor() if sheet_rows else -1,
            query=None if inspecting else self.controller.query,
            query_caret=self._query_caret if unified else None,
            query_label="model" if exact else "filter",
            query_placeholder="e.g. responses.gpt-6.2-sol?reasoning=high"
            if exact
            else "model, provider or URL…"
            if mine or (unified and self._cols < 48)
            else "model, provider or URL…  ·  + connect"
            if unified
            else "type to filter…"
            if self._compact
            else "type to filter models…  ·  ←→ providers",
            status=status,
            status_kind=status_kind,
            hints=hints,
            empty_message="Enter to connect to a model endpoint"
            if connecting
            else ""
            if inspecting or (unified and status)
            else "No models on this tab."
            if unified
            else "(no matching models — press ctrl+g to enter a custom spec)",
            tabs=() if exact else tabs,
            active_tab=0 if exact else self.controller.active_tab_index,
            # Keep the list full-width: provider, model and access must be visible together.
            preview=detail.lines if unified and detail and not inspecting else (),
            preview_share=0.45,
            detail=detail if inspecting or not unified else None,
            echo=None if inspecting else echo,
            echo_label="→",
            tall=True,
            fill_height=True,
        )

    def _to_sheet_row(self, row: ModelPickerRow, *, index: int) -> SheetRow:
        badge = ""
        badge_slot = "muted"
        if row.is_current and not self._insert:
            badge = "last used" if self._startup else "current"
            badge_slot = "state.ok_tick"
        elif (
            row.is_recent
            and self.controller.unified
            and (
                self._compact
                or self.controller.query
                or self.controller.active_tab.key != READY_TAB_KEY
            )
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

        # Drop row meta when detail pane is visible (detail pane already displays spec)
        # or when auto-widen already places provider_label in trail.
        spec = self.controller.display_spec(row)
        if self.show_detail:
            meta = ""
        elif spec == row.option.label:
            meta = ""
        else:
            meta = spec

        trail = ""
        trail_slot = "muted"
        if self.controller.unified and row.llamacpp_model is None:
            return self._route_row(row, index, spec, badge, badge_slot)
        if self.controller.widened_all_providers:
            trail = row.provider_label
        elif row.llamacpp_model is not None:
            lm = row.llamacpp_model
            ctx_parts = [
                p
                for p in (
                    format_context_window(
                        lm.runtime_context_window or lm.configured_context_window
                    ),
                    format_context_window(lm.training_context_window),
                )
                if p
            ]
            trail = "/".join(ctx_parts) if ctx_parts else (lm.status or "local")
        else:
            caps = self.controller.get_capabilities(spec)
            if caps is not None:
                parts: list[str] = []
                if caps.context_window:
                    parts.append(format_context_window(caps.context_window))
                gauge = format_reasoning_gauge(caps.reasoning_values, caps.default_reasoning)
                if gauge:
                    parts.append(gauge)
                trail = " ".join(p for p in parts if p)

        label = row.option.preset_token or row.option.label
        if len(label) > 48 and row.option.spec != label:
            label = row.option.spec

        return SheetRow(
            key=f"{row.provider_key}:{row.option.spec}:{index}",
            label=label,
            meta=meta,
            badge=badge,
            badge_slot=badge_slot,
            folded=None,
            marked=None,
            state_glyph=row.glyph,
            state_slot=_availability_slot(row.availability),
            dim=row.availability == "inactive",
            trail=trail,
            trail_slot=trail_slot,
        )

    @staticmethod
    def _row_effort(row: ModelPickerRow, spec: str) -> str:
        effort = dict(parse_qsl(spec.partition("?")[2])).get("reasoning", "")
        if (row.is_overlay or row.entered_spec) and not effort:
            effort = dict(parse_qsl(row.option.spec.partition("?")[2])).get("reasoning", "")
        return effort

    def _route_label(self, provider: str, value: str) -> str:
        """Share the provider column across model, alias and local server rows."""
        if self._cols < 48:
            return f"{provider:<9} {value}"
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
        return SheetRow(
            key=f"{row.provider_key}:{row.option.spec}:{index}",
            label=self._route_label(provider, label),
            meta=badge,
            meta_slot=badge_slot,
            badge=effort,
            badge_slot="muted",
            trail=access,
            trail_slot=slot,
            state_glyph=row.glyph if row.availability != "active" else "",
            state_slot=_availability_slot(row.availability),
            dim=row.availability == "inactive",
        )

    @staticmethod
    def _access(row: ModelPickerRow) -> tuple[str, str]:
        if row.credential_pending:
            return "checking…", "muted"
        if row.option.activation_action:
            return "Sign in", "state.attention"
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
        spec_line.append("spec        ", style=muted_s)
        spec = self.controller.display_spec(row)
        spec_line.append(row.option.spec if row.is_overlay else spec, style=strong_s)
        lines.append(spec_line)

        doctor_command = VERTEX_DOCTOR_COMMANDS.get(row.provider_key)
        auth_line = Text()
        auth_line.append("auth        ", style=muted_s)
        if row.credential_pending:
            auth_line.append("checking credentials…", style=muted_s)
        elif row.option.activation_action is not None:
            auth_line.append(f"{row.glyph} sign in / activate on select", style=attn_s)
        elif row.provider_available and doctor_command:
            auth_line.append(f"{row.glyph} ADC found", style=ok_s)
            auth_line.append(" · model access not checked", style=muted_s)
        elif self.controller.unified and row.provider_available:
            access, slot = self._access(row)
            auth_line.append(f"{row.glyph} ready", style=ok_s)
            auth_line.append(f" · {access}", style=resolve_style(slot))
        elif row.provider_available:
            cred = (row.credential_label or "").strip()
            if cred and cred.casefold() != "ready":
                auth_line.append(f"{row.glyph} ready · {cred}", style=ok_s)
            else:
                auth_line.append(f"{row.glyph} ready", style=ok_s)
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

        if row.llamacpp_model is not None:
            lm = row.llamacpp_model
            if lm.effective_context_window:
                ctx_line = Text()
                ctx_line.append("context     ", style=muted_s)
                parts: list[str] = []
                if lm.runtime_context_window:
                    parts.append(f"runtime {format_context_window(lm.runtime_context_window)}")
                elif lm.configured_context_window:
                    parts.append(
                        f"configured {format_context_window(lm.configured_context_window)}"
                    )
                if lm.training_context_window:
                    parts.append(f"training {format_context_window(lm.training_context_window)}")
                ctx_line.append(" · ".join(parts), style=strong_s)
                lines.append(ctx_line)
            if lm.server_url:
                srv_line = Text()
                srv_line.append("server      ", style=muted_s)
                srv_line.append(lm.server_url, style=muted_s)
                if lm.router_mode:
                    srv_line.append(" · router mode", style=muted_s)
                lines.append(srv_line)
        else:
            caps = self.controller.get_capabilities(spec)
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
                    if self.controller.unified and caps.compact_at:
                        point = caps.compact_at.describe(caps.context_window)
                        ctx_line.append(f" · compact at {point}", style=muted_s)
                    lines.append(ctx_line)
                if caps.reasoning_values:
                    gauge = format_reasoning_gauge(caps.reasoning_values, caps.default_reasoning)
                    r_line = Text()
                    r_line.append("reasoning   ", style=muted_s)
                    if self.controller.unified:
                        setting = self._row_effort(
                            row, spec
                        ) or caps.default_reasoning.removeprefix("effort=")
                        for level in caps.reasoning_values:
                            if level == setting:
                                r_line.append(f"[{level}] ", style=focus_s)
                            else:
                                r_line.append(f"{level} ", style=muted_s)
                    else:
                        r_line.append(" · ".join(caps.reasoning_values), style=strong_s)
                        if caps.default_reasoning:
                            r_line.append(f"  default {caps.default_reasoning}", style=muted_s)
                        if gauge:
                            r_line.append(f"  {gauge}", style=focus_s)
                    lines.append(r_line)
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

        if self.controller.unified and not self.inspecting:
            # The exact selection already has its own echo line.
            if not row.is_overlay:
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
        act_line.append(self._enter_action_description(row), style=strong_s)
        lines.append(act_line)

        legend_line = Text()
        legend_line.append("● ready · ○ sign in on select · ✗ not configured", style=muted_s)
        lines.append(legend_line)

        detail_title = row.option.preset_token or row.option.label
        return SheetDetail(
            title=detail_title,
            meta=row.provider_label,
            lines=tuple(lines),
            scroll=self._detail_scroll,
        )

    def _enter_action_description(self, row: ModelPickerRow) -> str:
        if row.credential_pending:
            return f"Checking {row.provider_label} credentials…"
        if row.option.activation_action is not None:
            return f"Sign in / activate {row.provider_label}"
        if is_generic_custom_model(row.provider_key, row.option):
            return "Enter custom model spec…"
        if is_llamacpp_import_model(row.provider_key, row.option):
            return "Browse/import llama.cpp model…"
        if row.refer_to_docs:
            return f"Refer to docs ({row.provider_label})"
        spec = self.controller.selection_spec(row)
        if self._turn_active():
            return f"Queue {spec} for next turn"
        if self._insert:
            return f"Insert {spec} · chat unchanged"
        if self._startup:
            return f"Start with {spec}"
        return f"Switch to {spec}"

    def _echo_for_row(self, row: ModelPickerRow) -> str:
        if row.credential_pending:
            return f"Checking {row.provider_label} credentials…"
        if row.option.activation_action is not None:
            return f"Sign in / activate {row.provider_label}"
        if is_generic_custom_model(row.provider_key, row.option):
            return "Enter custom model spec…"
        if is_llamacpp_import_model(row.provider_key, row.option):
            return "Browse/import llama.cpp model…"
        if row.refer_to_docs:
            return f"Refer to docs for {row.provider_label}"
        return self._model_echo(self.controller.selection_spec(row))

    def _model_echo(self, spec: str) -> str:
        if self._insert or self.controller.unified:
            return spec
        if self._startup:
            return f"--model {spec}"
        base = f"/model switch {spec}"
        if self._turn_active():
            return f"{base} · ⧗ queued for next turn"
        return base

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
                self._status = "^X 2 details · 3 configure · 6 reasoning"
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
            if name == "ctrl_r" and self._my_models():
                return self._refresh_local()
            if self._on_connect():
                if name == "enter":
                    return self._connect(server=self._selected_server())
                if name in ("f1", "f2", "f3", "f6", "shift_f6", "ctrl_s", "alt_c"):
                    return SheetStep()
            if name == "f2":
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
            if not query or self.inspecting:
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
            return None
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

        if self.controller.unified:
            step = self._handle_picker_key(event)
            if step is not None:
                return step

        if self.inspecting and isinstance(event, KeyEvent):
            if event.name == "escape":
                self._toggle_detail()
                return SheetStep()
            if event.name in ("up", "down", "pageup", "pagedown"):
                event = KeyEvent(f"shift_{event.name}")

        if isinstance(event, TextEvent):
            for ch in event.text:
                if ch == "?" and not self.controller.query and not self._on_connect():
                    self._toggle_detail()
                elif ch.isprintable() and ch not in ("\r", "\n"):
                    self._compact_detail = False
                    self.controller.append_query(ch)
                    self._detail_scroll = 0
            return SheetStep()

        if isinstance(event, PasteEvent):
            cleaned = event.text.replace("\r", " ").replace("\n", " ").strip()
            if cleaned:
                self._compact_detail = False
                self.controller.append_query(cleaned)
                self._detail_scroll = 0
            return SheetStep()

        if isinstance(event, KeyEvent):
            name = event.name
            if name == "ctrl_c":
                return SheetStep(done=True, result=None)
            if name == "ctrl_d":
                if self.controller.query:
                    return SheetStep()
                return SheetStep(done=True, result=None)
            if name == "escape":
                if self.controller.query:
                    self.controller.clear_query()
                    self._detail_scroll = 0
                    return SheetStep()
                return SheetStep(done=True, result=None)
            if name == "f1":
                self._toggle_detail()
                return SheetStep()
            if name == "alt_c":
                self.controller.toggle_long_context()
                self._detail_scroll = 0
                return SheetStep()
            if name in ("ctrl_l", "alt_a"):
                self.controller.toggle_catalog_source()
                self._compact_detail = False
                self._detail_scroll = 0
                return SheetStep()
            if name == "ctrl_g":
                self._enter_custom_spec_mode(initial_text=self.controller.query)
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
            if name == "backspace":
                self._compact_detail = False
                self.controller.backspace_query()
                self._detail_scroll = 0
                return SheetStep()
            if name == "ctrl_u":
                self._compact_detail = False
                self.controller.clear_query()
                self._detail_scroll = 0
                return SheetStep()
            if name == "ctrl_w":
                self._compact_detail = False
                self.controller.delete_query_word()
                self._detail_scroll = 0
                return SheetStep()
            if (
                not self._startup
                and name == "ctrl_r"
                and self.controller.active_tab.key == LOCAL_TAB_KEY
            ):
                return self._trigger_llamacpp_probe(url=None)
            if name == "enter":
                return self._confirm_browse_selection()
            return SheetStep()

        return SheetStep()

    def _confirm_browse_selection(self) -> SheetStep[ModelPickerOutcome | None]:
        row = self.controller.selected_row()
        if row is None:
            if self.controller.unified:
                return SheetStep()
            if self.controller.query.strip():
                self._enter_custom_spec_mode(initial_text=self.controller.query.strip())
                return SheetStep()
            self._status = "No model selected."
            self._status_kind = "warning"
            return SheetStep()

        if self.controller.unified and is_generic_custom_model(row.provider_key, row.option):
            self._toggle_exact_entry()
            self.controller.set_query("generic.")
            self._query_caret = len(self.controller.query)
            return SheetStep()

        # Startup owns the prefilled local prompt and home-aware overlay importer.
        if self._startup and (
            is_generic_custom_model(row.provider_key, row.option)
            or is_llamacpp_import_model(row.provider_key, row.option)
        ):
            return SheetStep(
                done=True,
                result=ModelPickerOutcome(resolved_model=None, provider=row.provider_key),
            )

        if is_generic_custom_model(row.provider_key, row.option):
            self._enter_custom_spec_mode(initial_text="")
            return SheetStep()

        if is_llamacpp_import_model(row.provider_key, row.option):
            self._mode = "llamacpp"
            self._llamacpp_query = ""
            self._llamacpp_cursor = 0
            return self._trigger_llamacpp_probe(url=None)

        if row.llamacpp_model is not None:
            return self._resolve_discovered_llamacpp_model(row.llamacpp_model)

        result = self.controller.selected_result()
        if result is None:
            return SheetStep()

        if result.activation_action is not None:
            return SheetStep(
                done=True,
                result=ModelPickerOutcome(
                    resolved_model=None,
                    activation_action=result.activation_action,
                    provider=result.provider,
                    selected_model=result.selected_model,
                ),
            )

        if result.refer_to_docs:
            return SheetStep(
                done=True,
                result=ModelPickerOutcome(
                    resolved_model=None,
                    refer_to_docs_provider=result.provider,
                    provider=result.provider,
                ),
            )

        if self._insert and row.temporary:
            self._status = (
                _RECONNECT
                if self._session_bearer(row.selected_value)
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

        return SheetStep(
            done=True,
            result=ModelPickerOutcome(
                resolved_model=result.resolved_model,
                provider=result.provider,
                selected_model=result.selected_model,
            ),
        )

    # ── Inline custom-spec sub-mode ──────────────────────────────────────────

    @staticmethod
    def _validate_custom_input(raw: str, normalized: str):
        if raw != normalized and ("." in raw or "/" in raw):
            raw_val = validate_custom_model_spec(raw)
            if not raw_val.valid and raw_val.suggested_provider:
                return raw_val
        return validate_custom_model_spec(normalized)

    def _enter_custom_spec_mode(self, *, initial_text: str) -> None:
        self._compact_detail = False
        self._mode = "custom_spec"
        self._custom_text = initial_text
        self._custom_caret = len(initial_text)
        self._armed_custom_spec = None
        self._status = ""

    def _custom_spec_frame(self) -> SheetFrame:
        raw = self._custom_text.strip()
        normalized = normalize_generic_model_spec(raw) if raw else None
        status = self._status
        status_kind = self._status_kind
        echo: str | None = None
        turn_active = self._turn_active()

        has_suggestion = False
        if normalized:
            echo = self._model_echo(normalized)
            validation = self._validate_custom_input(raw, normalized)
            has_suggestion = bool(validation.suggested_provider)
            if not status:
                if validation.valid:
                    status = f"valid · {validation.provider_label or 'custom'}"
                    status_kind = "info"
                elif validation.suggested_provider:
                    status = (
                        f"unknown provider — did you mean {validation.suggested_provider}? "
                        "(tab to fix)"
                    )
                    status_kind = "warning"
                else:
                    status = validation.error or "custom model spec"
                    status_kind = "info"

        summary = "Enter custom model spec (e.g. generic.llama3.2 or provider.model):"
        if turn_active:
            summary = f"{summary} · ⧗ queued for next turn"
        custom_hints: list[SheetHint] = [
            enter_hint("queue for next turn" if turn_active else "confirm"),
        ]
        if has_suggestion:
            custom_hints.append(action_hint("tab", "fix", priority=PRIO_ACTION))
        custom_hints.append(esc_hint("back"))
        return SheetFrame(
            title="model · custom spec",
            compact_controls=self._compact,
            summary=summary,
            input_value=(self._custom_text, self._custom_caret),
            status=status,
            status_kind=status_kind,
            echo=echo,
            echo_label="→",
            hints=tuple(reversed(custom_hints)) if self._compact else tuple(custom_hints),
            tall=True,
            fill_height=True,
        )

    def _handle_custom_spec(self, event: InputEvent) -> SheetStep[ModelPickerOutcome | None] | None:
        self._status = ""
        is_enter = isinstance(event, KeyEvent) and event.name == "enter"
        if not is_enter:
            self._armed_custom_spec = None

        if isinstance(event, TextEvent):
            for ch in event.text:
                if ch.isprintable() and ch not in ("\r", "\n"):
                    self._custom_text = (
                        self._custom_text[: self._custom_caret]
                        + ch
                        + self._custom_text[self._custom_caret :]
                    )
                    self._custom_caret += 1
            return SheetStep()

        if isinstance(event, PasteEvent):
            cleaned = event.text.replace("\r", "").replace("\n", "")
            if cleaned:
                self._custom_text = (
                    self._custom_text[: self._custom_caret]
                    + cleaned
                    + self._custom_text[self._custom_caret :]
                )
                self._custom_caret += len(cleaned)
            return SheetStep()

        if isinstance(event, KeyEvent):
            name = event.name
            if name == "ctrl_c":
                return SheetStep(done=True, result=None)
            if name == "escape":
                self._mode = "browse"
                self._status = ""
                return SheetStep()
            edited = apply_single_line_edit_key(
                self._custom_text,
                self._custom_caret,
                name,
                clear_all_at_zero_ctrl_u=True,
            )
            if edited is not None:
                self._custom_text, self._custom_caret, _ = edited
                return SheetStep()
            if name == "ctrl_d":
                return SheetStep(done=True, result=None)
            if name == "tab":
                raw = self._custom_text.strip()
                normalized = normalize_generic_model_spec(raw) if raw else None
                if normalized:
                    validation = self._validate_custom_input(raw, normalized)
                    if validation.suggested_provider:
                        sep = "." if "." in raw else ("/" if "/" in raw else None)
                        if sep is not None:
                            _, rest = raw.split(sep, 1)
                            self._custom_text = f"{validation.suggested_provider}{sep}{rest}"
                            self._custom_caret = len(self._custom_text)
                return SheetStep()
            if name in ("enter", "return"):
                raw = self._custom_text.strip()
                normalized = normalize_generic_model_spec(raw)
                if not normalized:
                    self._status = "Please enter a non-empty model spec."
                    self._status_kind = "warning"
                    return SheetStep()
                if self._insert and is_ephemeral_model_overlay(raw.partition("?")[0]):
                    self._status = (
                        "Reconnect using an environment variable to share this model."
                        if self._session_bearer(raw)
                        else "Save this model before sharing it with workers."
                    )
                    self._status_kind = "warning"
                    return SheetStep()
                validation = self._validate_custom_input(raw, normalized)
                if not validation.valid and self._armed_custom_spec != normalized:
                    self._armed_custom_spec = normalized
                    if validation.suggested_provider:
                        self._status = (
                            f"unknown provider — did you mean {validation.suggested_provider}? "
                            "press enter again to confirm anyway"
                        )
                    else:
                        self._status = (
                            f"{validation.error or 'unverified spec'} — "
                            "press enter again to confirm anyway"
                        )
                    self._status_kind = "warning"
                    return SheetStep()
                self._armed_custom_spec = None
                provider_key = infer_initial_picker_provider(normalized) or "generic"
                return SheetStep(
                    done=True,
                    result=ModelPickerOutcome(
                        resolved_model=normalized,
                        provider=provider_key,
                        selected_model=normalized,
                    ),
                )
            return SheetStep()

        return SheetStep()

    # ── Inline llama.cpp discovery sub-mode ──────────────────────────────────

    def _trigger_llamacpp_probe(self, *, url: str | None) -> SheetStep[ModelPickerOutcome | None]:
        self._llamacpp_probe_gen += 1
        gen = self._llamacpp_probe_gen
        self._llamacpp_probing = True
        self._llamacpp_error = ""
        self._status = f"Probing llama.cpp ({url})…" if url else "Probing local llama.cpp server…"
        self._status_kind = "info"

        async def _probe() -> None:
            result = await self._llamacpp_probe_fn(url)
            if gen != self._llamacpp_probe_gen:
                return
            self._llamacpp_probing = False
            in_local_context = (
                self._mode == "llamacpp" or self.controller.active_tab.key == LOCAL_TAB_KEY
            )
            if result.error and not result.models:
                self._llamacpp_error = result.error
                if in_local_context:
                    self._status = result.error
                    self._status_kind = "warning"
                return
            self._llamacpp_models = result.models
            self._llamacpp_server_url = result.server_url
            self._llamacpp_router_mode = result.router_mode
            self._llamacpp_error = ""
            self.controller.set_llamacpp_models(result.models)
            self._llamacpp_cursor = 0
            if in_local_context:
                count = len(result.models)
                srv = f" at {result.server_url}" if result.server_url else ""
                self._status = f"Discovered {count} llama.cpp model{'s' if count != 1 else ''}{srv}"
                self._status_kind = "info"

        return SheetStep(effect=_probe)

    def _filtered_llamacpp_models(self) -> tuple[LocalLlamaCppModel, ...]:
        q = self._llamacpp_query.strip().casefold()
        if not q:
            return self._llamacpp_models
        return tuple(
            m for m in self._llamacpp_models if q in m.model_id.casefold() or q in m.spec.casefold()
        )

    def _llamacpp_frame(self) -> SheetFrame:
        filtered = self._filtered_llamacpp_models()
        rows: list[SheetRow] = []
        for idx, m in enumerate(filtered):
            is_loaded = (m.status or "").casefold() == "loaded"
            glyph = "●" if is_loaded else "○"
            slot = "state.ok_tick" if is_loaded else "state.attention"
            ctx = format_context_window(m.effective_context_window)
            rows.append(
                SheetRow(
                    key=f"llamacpp:{m.model_id}:{idx}",
                    label=m.model_id,
                    meta=m.spec,
                    badge=m.status or "local",
                    badge_slot=slot,
                    folded=None,
                    marked=None,
                    state_glyph=glyph,
                    state_slot=slot,
                    trail=ctx,
                    trail_slot="muted",
                )
            )

        typed = self._llamacpp_query.strip()
        if typed:
            if _is_http_url(typed):
                rows.append(
                    SheetRow(
                        key=_LLAMACPP_CUSTOM_ROW_KEY,
                        label=f"Probe server {typed}",
                        meta="discover /v1/models",
                        folded=None,
                        state_glyph="○",
                        state_slot="focus",
                    )
                )
            else:
                norm = normalize_llamacpp_model_spec(typed) or typed
                rows.append(
                    SheetRow(
                        key=_LLAMACPP_CUSTOM_ROW_KEY,
                        label=f"Use {norm}",
                        meta="custom llama.cpp model / HF GGUF",
                        folded=None,
                        state_glyph="●",
                        state_slot="focus",
                    )
                )

        if rows:
            self._llamacpp_cursor = max(0, min(self._llamacpp_cursor, len(rows) - 1))
        else:
            self._llamacpp_cursor = 0

        turn_active = self._turn_active()
        summary = self._llamacpp_server_url or "local discovery"
        if self._llamacpp_probing:
            summary = "probing…"
        elif self._llamacpp_models:
            n_models = len(self._llamacpp_models)
            summary = f"{n_models} model{'s' if n_models != 1 else ''} · {summary}"
        if turn_active:
            summary = f"{summary} · ⧗ queued for next turn"

        echo: str | None = None
        if rows and self._llamacpp_cursor < len(filtered):
            chosen_m = filtered[self._llamacpp_cursor]
            target_label = (
                default_overlay_name_for_model(chosen_m.model_id)
                if chosen_m.server_url
                else chosen_m.spec
            )
            echo = (
                f"/model switch {target_label} · ⧗ queued for next turn"
                if turn_active
                else f"/model switch {target_label}"
            )
        elif typed and not _is_http_url(typed):
            norm = normalize_llamacpp_model_spec(typed)
            if norm:
                echo = (
                    f"/model switch {norm} · ⧗ queued for next turn"
                    if turn_active
                    else f"/model switch {norm}"
                )

        status = self._status or self._llamacpp_error
        status_kind: Literal["info", "warning", "error"] = (
            "warning" if self._llamacpp_error and not self._status else self._status_kind
        )

        llamacpp_hints = list_hints(
            enter="queue for next turn" if turn_active else "confirm",
            actions=(action_hint("ctrl+r", "probe"),),
            has_query=bool(self._llamacpp_query),
            in_subview=True,
        )
        if self._compact:
            llamacpp_hints = (
                esc_hint("clear" if self._llamacpp_query else "back"),
                action_hint("↑", ""),
                action_hint("↓", ""),
                action_hint("ctrl+r", "probe"),
                enter_hint("queue" if turn_active else "confirm"),
            )
        return SheetFrame(
            title="model · llama.cpp",
            compact_controls=self._compact,
            summary=summary,
            rows=tuple(rows),
            cursor=self._llamacpp_cursor if rows else -1,
            query=self._llamacpp_query,
            query_placeholder="filter models, enter model ID / HF GGUF, or http://… URL",
            status=status,
            status_kind=status_kind,
            echo=echo,
            echo_label="→",
            hints=llamacpp_hints,
            empty_message=(
                "Probing local llama-server…"
                if self._llamacpp_probing
                else "No local llama.cpp models found — type a model ID, HF GGUF repo, or server URL"
            ),
            tall=True,
            fill_height=True,
        )

    def _handle_llamacpp(self, event: InputEvent) -> SheetStep[ModelPickerOutcome | None] | None:
        if isinstance(event, KeyEvent) and event.row_index is not None:
            self._llamacpp_cursor = event.row_index
            return SheetStep()
        self._status = ""

        if isinstance(event, TextEvent):
            for ch in event.text:
                if ch.isprintable() and ch not in ("\r", "\n"):
                    self._llamacpp_query += ch
                    self._llamacpp_cursor = 0
            return SheetStep()

        if isinstance(event, PasteEvent):
            cleaned = event.text.replace("\r", "").replace("\n", "").strip()
            if cleaned:
                self._llamacpp_query += cleaned
                self._llamacpp_cursor = 0
            return SheetStep()

        if isinstance(event, KeyEvent):
            name = event.name
            if name == "ctrl_c":
                return SheetStep(done=True, result=None)
            if name == "ctrl_d":
                if self._llamacpp_query:
                    return SheetStep()
                return SheetStep(done=True, result=None)
            if name == "escape":
                if self._llamacpp_query:
                    self._llamacpp_query = ""
                    self._llamacpp_cursor = 0
                    return SheetStep()
                self._mode = "browse"
                self._status = ""
                return SheetStep()
            if name == "ctrl_r":
                url = self._llamacpp_query.strip() if _is_http_url(self._llamacpp_query) else None
                return self._trigger_llamacpp_probe(url=url)
            total = len(self._filtered_llamacpp_models()) + (
                1 if self._llamacpp_query.strip() else 0
            )
            if self._llamacpp_nav.handle_nav_key(name, total):
                return SheetStep()
            handled, mutated = self._llamacpp_nav.handle_filter_key(name)
            if handled:
                if mutated:
                    self._llamacpp_cursor = 0
                return SheetStep()
            if name == "enter":
                return self._confirm_llamacpp_selection()
            return SheetStep()

        return SheetStep()

    def _resolve_discovered_llamacpp_model(
        self, chosen: LocalLlamaCppModel
    ) -> SheetStep[ModelPickerOutcome | None]:
        if chosen.server_url:
            self._status = f"Saving llama.cpp overlay for {chosen.model_id}…"
            self._status_kind = "info"

            async def _persist() -> None:
                try:
                    if self._llamacpp_overlay_fn is not None:
                        overlay_name = await self._llamacpp_overlay_fn(chosen)
                    else:
                        overlay_name = await persist_llamacpp_overlay(
                            chosen,
                            start_path=self.controller._start_path,
                        )
                except Exception as exc:
                    self._status = f"Failed to save llama.cpp overlay: {exc}"
                    self._status_kind = "error"
                    return

                outcome = ModelPickerOutcome(
                    resolved_model=overlay_name,
                    provider=LLAMACPP_PROVIDER_KEY,
                    selected_model=overlay_name,
                )
                if self._finish_cb is not None:
                    self._finish_cb(outcome)

            return SheetStep(effect=_persist)

        spec = normalize_llamacpp_model_spec(chosen.model_id) or normalize_llamacpp_model_spec(
            chosen.spec
        )
        if not spec:
            self._status = "Could not resolve llama.cpp model specification."
            self._status_kind = "warning"
            return SheetStep()
        return SheetStep(
            done=True,
            result=ModelPickerOutcome(
                resolved_model=spec,
                provider=LLAMACPP_PROVIDER_KEY,
                selected_model=spec,
            ),
        )

    def _confirm_llamacpp_selection(self) -> SheetStep[ModelPickerOutcome | None]:
        filtered = self._filtered_llamacpp_models()
        typed = self._llamacpp_query.strip()

        if filtered and self._llamacpp_cursor < len(filtered):
            chosen = filtered[self._llamacpp_cursor]
            return self._resolve_discovered_llamacpp_model(chosen)

        if typed:
            if _is_http_url(typed):
                self._llamacpp_query = ""
                return self._trigger_llamacpp_probe(url=typed)
            spec = normalize_llamacpp_model_spec(typed)
            if spec:
                return SheetStep(
                    done=True,
                    result=ModelPickerOutcome(
                        resolved_model=spec,
                        provider=LLAMACPP_PROVIDER_KEY,
                        selected_model=spec,
                    ),
                )

        self._status = "Select a discovered model or type a model ID / server URL."
        self._status_kind = "warning"
        return SheetStep()


async def _default_copilot_preflight(config_payload: dict[str, object]) -> bool:
    from fast_agent.ui.model_picker import _preflight_copilot_auth

    return await _preflight_copilot_auth(config_payload)


async def run_live_model_selection(
    run_sheet_fn: Callable[
        [InteractiveSheet[ModelPickerOutcome | None]],
        Awaitable[ModelPickerOutcome | None],
    ],
    *,
    config_path: str | Path | None = None,
    env_dir: str | Path | None = None,
    initial_provider: str | None = None,
    default_model: str | None = None,
    recent_models: Sequence[str] = (),
    activate_provider_fn: Callable[[ProviderActivation], Awaitable[bool]] | None = None,
    snapshot_builder: Callable[..., ModelPickerSnapshot] | None = None,
    llamacpp_probe_fn: Callable[[str | None], Awaitable[LlamaCppProbeResult]] | None = None,
    llamacpp_overlay_fn: Callable[[LocalLlamaCppModel], Awaitable[str]] | None = None,
    copilot_preflight_fn: Callable[[dict[str, object]], Awaitable[bool]] | None = None,
    is_turn_active: Callable[[], bool] | bool = False,
    agent_name: str | None = None,
    insert: bool = False,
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
    pending_status_kind: Literal["info", "warning", "error"] = "info"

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
                start_path=start_path,
                copilot_authenticated=confirmed_copilot_auth,
                defer_adc=insert,
            )

        controller = await asyncio.to_thread(
            ModelPickerController,
            snapshot,
            config_path=resolved_config_path,
            start_path=start_path,
            initial_provider=initial_provider,
            initial_model_spec=default_model,
            default_model=default_model,
            recent_models=recent_models,
            unified=True,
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
            show_detail=False,
            initial_status=pending_status,
            initial_status_kind=pending_status_kind,
            llamacpp_probe_fn=llamacpp_probe_fn,
            llamacpp_overlay_fn=llamacpp_overlay_fn,
            is_turn_active=is_turn_active,
        )
        pending_status = ""
        pending_status_kind = "info"

        preflight_task: asyncio.Task[None] | None = None
        copilot_inactive = any(
            opt.provider == Provider.COPILOT and not opt.active for opt in snapshot.providers
        )
        effective_preflight = (
            copilot_preflight_fn
            if copilot_preflight_fn is not None
            else (_default_copilot_preflight if snapshot_builder is None else None)
        )
        if not confirmed_copilot_auth and copilot_inactive and effective_preflight is not None:

            async def _run_preflight(
                fn: Callable[[dict[str, object]], Awaitable[bool]] = effective_preflight,
                payload: dict[str, object] = snapshot.config_payload,
                target_sheet: ModelPickerSheet = sheet,
            ) -> None:
                nonlocal confirmed_copilot_auth
                try:
                    ok = await fn(payload)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    return
                if ok:
                    confirmed_copilot_auth = True
                    target_sheet.apply_copilot_status(True)

            preflight_task = asyncio.create_task(_run_preflight())

        try:
            outcome = await run_sheet_fn(sheet)
        finally:
            if preflight_task is not None and not preflight_task.done():
                preflight_task.cancel()
                with suppress(asyncio.CancelledError):
                    await preflight_task

        if outcome is None:
            return None

        pending_query = sheet.controller.query
        if outcome.provider:
            provider = outcome.provider
        else:
            provider = sheet.controller.active_tab.key

        if outcome.activation_action is not None:
            if activate_provider_fn is None:
                return None
            activated = await activate_provider_fn(outcome.activation_action)
            if not activated:
                return None
            if outcome.activation_action.provider == Provider.COPILOT:
                confirmed_copilot_auth = True
            provider = outcome.provider or outcome.activation_action.provider.config_name
            focus_spec = outcome.selected_model
            pending_status = f"{outcome.activation_action.provider.display_name} activated."
            pending_status_kind = "info"
            continue

        if outcome.refer_to_docs_provider is not None:
            pending_status = (
                f"{outcome.refer_to_docs_provider} requires a concrete model ID "
                "(press ctrl+g for custom spec or pick another provider)."
            )
            pending_status_kind = "warning"
            continue

        if outcome.resolved_model:
            return outcome.resolved_model

        return None


__all__ = [
    "DEFAULT_LLAMACPP_PROBE_TIMEOUT_SECONDS",
    "LlamaCppProbeResult",
    "ModelPickerOutcome",
    "ModelPickerSheet",
    "normalize_llamacpp_model_spec",
    "persist_llamacpp_overlay",
    "probe_local_llamacpp",
    "run_live_model_selection",
]
