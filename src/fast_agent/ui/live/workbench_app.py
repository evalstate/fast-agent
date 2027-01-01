"""Textual 8.2.8 ANSI-16 Workbench TUI (single VerticalScroll, F4 inspector, sheets, queue drain)."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import os
import signal
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeVar

from rich.text import Text
from textual import events
from textual._context import active_app as _textual_active_app
from textual.app import ComposeResult, SuspendNotSupported
from textual.containers import Horizontal, Middle, VerticalScroll
from textual.css.query import NoMatches
from textual.errors import NoWidget
from textual.widgets import Static, TextArea

from fast_agent.command_actions.models import TerminalInteractionUnavailable
from fast_agent.config import get_settings
from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.integrations.herdr_lifecycle import report_prompt_mark
from fast_agent.types.view_mode import DEFAULT_VIEW_MODE
from fast_agent.ui.live.animation import TV_FRAME_SECONDS, TV_SWITCH_OFF_TICKS
from fast_agent.ui.live.clipboard import copy_text_pure, strip_copy_chrome
from fast_agent.ui.live.command_io import (
    LIVE_EXTRA_COMMANDS,
    LiveCommandIO,
    _resolve_no_home,
    collect_prompt_history,
    create_queue_sheet,
    extract_mentioned_paths,
    history_initial_query_for_draft,
    is_leading_file_mention,
)
from fast_agent.ui.live.composer_sheets import (
    HistorySearchSheet,
    HistorySelection,
    QueueActionResult,
    pop_last_user_queued_input,
)
from fast_agent.ui.live.controller import (
    LiveSessionController,
    supports_live_image_paste,
)
from fast_agent.ui.live.find_file_sheet import FindFileResult, FindFileSheet
from fast_agent.ui.live.frame_scheduler import FrameScheduler
from fast_agent.ui.live.fullscreen import FullscreenApp
from fast_agent.ui.live.host_services import (
    CompletionWarmupTracker,
    LiveHostServices,
    dispatch_plugin_shortcut,
    flush_expired_chord,
    invoke_editor_callable,
    make_wake_queued_input,
    normalize_editor_outcome,
)
from fast_agent.ui.live.host_services import (
    classify_queued_input as _classify_queued_input,
)
from fast_agent.ui.live.host_services import (
    text_cache_key as _text_cache_key,
)
from fast_agent.ui.live.keymap_spec import (
    build_workbench_bindings,
    format_ctrl_x_strip,
    lookup_ctrl_x_spec,
    normalize_ctrl_x_second_key,
)
from fast_agent.ui.live.model import (
    CopyArtifact,
    ElicitationResponsePayload,
    ElicitationSheetRequest,
    QueuedInputMessage,
    SessionActivityStore,
    TurnRecord,
)
from fast_agent.ui.live.plugin_keymap import (
    DEFAULT_CHORD_TIMEOUT_S,
    ChordHit,
    ChordMatcher,
    ChordMiss,
    ChordPending,
    PluginKeyBinding,
    PluginKeymap,
    extract_ctrl_x_plugin_items,
    format_chord_pending,
    lookup_ctrl_x_plugin_binding,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import (
    current_spinner_tick,
    render_shortcuts_card,
    render_status_bar,
)
from fast_agent.ui.live.sheet_host import (
    ElicitationInteractiveSheet,
    InteractiveSheet,
    KeyEvent,
    SheetHost,
    TextSheet,
    make_copy_picker_sheet,
    make_selection_sheet,
)
from fast_agent.ui.live.sheets import WorkbenchSheetWidget
from fast_agent.ui.live.status_bar import render_startup_status_bar
from fast_agent.ui.live.styles import cycle_disclosure_level, resolve_style, view_mode_toast
from fast_agent.ui.live.terminal_interaction import terminal_app_session
from fast_agent.ui.live.turn_supervisor import TurnOwner
from fast_agent.ui.live.widgets import (
    AssistantProseWidget,
    ChromeStatic,
    CopyArtifactRequested,
    ExpandableCard,
    InspectorPanel,
    LifecycleWhisperWidget,
    LiveComposer,
    MinimalRollupWidget,
    PeerCardWidget,
    QueuedInputBar,
    ReasoningWidget,
    SandboxCellWidget,
    SandboxChildWidget,
    SandboxStdoutWidget,
    SourcesWidget,
    SubagentGroupWidget,
    ToolRowWidget,
    TranscriptTurnContainer,
    _ComposerTextArea,
    turn_dom_node_budget,
)
from fast_agent.ui.prompt.editor import (
    EditorOutcome,
)
from fast_agent.ui.prompt.editor import (
    edit_text_in_editor as _REAL_EDIT_TEXT_IN_EDITOR,
)
from fast_agent.ui.terminal_streams import use_tty_control_writer

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Generator, Sequence

    from textual.binding import Binding
    from textual.widget import AwaitMount, Widget

    from fast_agent.config import Settings
    from fast_agent.ui.live.styles import DisclosureLevel
    from fast_agent.ui.prompt.completion_adapter import CompletionAdapter


logger = logging.getLogger(__name__)
_T = TypeVar("_T")


class EarlierTurnsBanner(Static):
    """Focusable, clickable banner for revealing earlier turns in the DOM window."""

    ALLOW_SELECT = False
    can_focus = True

    DEFAULT_CSS = """
    EarlierTurnsBanner {
        width: 100%;
        height: 1;
        padding: 0 1;
        margin: 0 0 1 0;
        background: ansi_default;
        color: ansi_bright_black;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        pointer: pointer;
    }
    EarlierTurnsBanner:hover {
        color: ansi_cyan;
    }
    EarlierTurnsBanner:focus {
        color: ansi_bright_cyan;
        text-style: bold;
    }
    """

    def __init__(self, hidden_count: int, *, id: str = "earlier-turns-banner") -> None:
        self.hidden_count = max(0, hidden_count)
        super().__init__(self._format_label(), id=id)

    def _format_label(self) -> Text:
        noun = "turn" if self.hidden_count == 1 else "turns"
        return Text(f"↑ Show earlier {self.hidden_count} {noun} (Enter/click)")

    def set_hidden_count(self, hidden_count: int) -> None:
        count = max(0, hidden_count)
        if count == self.hidden_count:
            return
        self.hidden_count = count
        self.update(self._format_label(), layout=False)

    def _activate(self) -> None:
        app = self.app
        if isinstance(app, WorkbenchApp):
            app.action_load_earlier_turns()

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self._activate()

    def on_key(self, event: events.Key) -> None:
        if event.key in ("enter", "space"):
            event.prevent_default()
            event.stop()
            self._activate()
        elif event.key in ("up", "k"):
            app = self.app
            if isinstance(app, WorkbenchApp):
                event.prevent_default()
                event.stop()
                app.action_step_expandable(-1)
        elif event.key in ("down", "j"):
            app = self.app
            if isinstance(app, WorkbenchApp):
                event.prevent_default()
                event.stop()
                app.action_step_expandable(1)
        elif event.key == "tab":
            app = self.app
            if isinstance(app, WorkbenchApp):
                event.prevent_default()
                event.stop()
                app.action_step_expandable(-1, wrap=False)
        elif event.key == "shift+tab":
            app = self.app
            if isinstance(app, WorkbenchApp):
                event.prevent_default()
                event.stop()
                app.action_step_expandable(1, wrap=False)
        elif event.key == "home":
            app = self.app
            if isinstance(app, WorkbenchApp):
                event.prevent_default()
                event.stop()
                app.action_focus_expandable_edge(first=True)
        elif event.key == "end":
            app = self.app
            if isinstance(app, WorkbenchApp):
                event.prevent_default()
                event.stop()
                app.action_focus_expandable_edge(first=False)


class _LiveBadge(ChromeStatic):
    """Clickable jump-to-live badge shown when scrolled away from live bottom."""

    def on_click(self, event: events.Click) -> None:
        app = self.app
        if isinstance(app, WorkbenchApp):
            event.stop()
            app.action_scroll_to_live()


_SANDBOX_BRANCH_TYPES = (SandboxChildWidget, SandboxStdoutWidget)
_EXPANDABLE_WIDGET_TYPES = (
    EarlierTurnsBanner,
    AssistantProseWidget,
    MinimalRollupWidget,
    SandboxCellWidget,
    *_SANDBOX_BRANCH_TYPES,
    SourcesWidget,
    ToolRowWidget,
    ReasoningWidget,
    LifecycleWhisperWidget,
    PeerCardWidget,
    SubagentGroupWidget,
)


def _nav_actions(focused: Widget) -> tuple[str, str, list[str]]:
    """Enter action, optional stdout toggle, and copy targets for the focused card."""
    if isinstance(focused, AssistantProseWidget):
        return "", "", ["c response"]
    if not isinstance(focused, ExpandableCard):
        return "load earlier", "", []
    if focused.has_result_preview():
        action = "expand"
    else:
        action = "fold" if focused._is_card_open() else "open"

    stdout = ""
    copies = []
    if isinstance(focused, SandboxCellWidget):
        item = focused.item
        if item.code and not item.code.isspace():
            copies.append("c code")
        if item.stdout_text and not item.stdout_text.isspace():
            if item.state != "executing" or action == "open":
                stdout = "s expand" if focused.has_stdout_preview() else "s toggle"
            copies.append("o stdout")
        if item.result_artifact:
            copies.append("r result")
    elif isinstance(focused, SandboxChildWidget):
        copies.append("c result")  # Only rows with a result artifact are focusable.
    elif isinstance(focused, SandboxStdoutWidget):
        copies.append("c stdout")
    elif isinstance(focused, ToolRowWidget):
        edit = focused.item.file_edit
        result = focused.item.result_text or focused.item.error_text
        if edit and (edit.full_patch or edit.diff_lines):
            copies.append("c patch")
        elif result and not result.isspace():
            copies.append("c result")
    elif isinstance(focused, ReasoningWidget):
        copies.append("c reasoning")
    elif isinstance(focused, SourcesWidget):
        copies.append("c sources")
    elif isinstance(focused, PeerCardWidget):
        copies.append("c message")
    elif isinstance(focused, LifecycleWhisperWidget) and focused._summary_text():
        copies.append("c summary")
    elif isinstance(focused, SubagentGroupWidget) and any(
        row.child_session_id for row in focused.item.rows.values()
    ):
        copies.append("c resume")
    return action, stdout, copies


class _TranscriptScroll(VerticalScroll):
    """Transcript scroll container that unsticks auto-scroll immediately on upward wheel scroll."""

    def nav_items_in_view(self) -> set[Widget]:
        """Use Textual's cached layout, including a wheel step of overscan on both edges."""
        viewport = self.scrollable_content_region.at_offset(self.scroll_offset)
        window = viewport.grow((4, 0, 4, 0))
        items: set[Widget] = set()
        for placement in self.arrange(viewport.size).get_visible_placements(window):
            widget = placement.widget
            if isinstance(widget, TranscriptTurnContainer):
                # A single turn may span many screens. Its children use turn-local coordinates.
                local = window - placement.region.offset
                turn = widget.arrange(placement.region.size)
                items.update(child.widget for child in turn.get_visible_placements(local))
            else:
                items.add(widget)
        return items

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        if not event.ctrl and not event.shift:
            app = self.app
            if isinstance(app, WorkbenchApp):
                step = float(getattr(app, "scroll_sensitivity_y", 3) or 3)
                if app._scroll_transcript_by(-step):
                    event.prevent_default()
                    event.stop()

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        if not event.ctrl and not event.shift:
            app = self.app
            if isinstance(app, WorkbenchApp):
                step = float(getattr(app, "scroll_sensitivity_y", 3) or 3)
                if app._scroll_transcript_by(step):
                    event.prevent_default()
                    event.stop()


class _ShortcutsOverlay(Middle):
    """Centered full-screen transparent overlay hosting the `?` / `F1` shortcuts card."""

    async def _on_click(self, event: events.Click) -> None:
        app = self.app
        if isinstance(app, WorkbenchApp) and app.shortcuts_open:
            app.close_shortcuts()
            event.stop()
            return
        await super()._on_click(event)


class WorkbenchApp(FullscreenApp[str | None]):
    """Full-screen ANSI-16 Textual workbench with single-scroll transcript and zero-chrome copy."""

    accept_startup_screen = True
    ansi_color: Any = True
    ENABLE_COMMAND_PALETTE = False
    AUTO_FOCUS = "#composer-input"
    DEFAULT_DOM_WINDOW_TURNS: ClassVar[int] = 40
    DEFAULT_DOM_WINDOW_NODES: ClassVar[int] = 1200

    DEFAULT_CSS = """
    *, Widget, ScrollView, VerticalScroll, TextArea {
        scrollbar-size-vertical: 1;
        scrollbar-size-horizontal: 1;
        scrollbar-color: ansi_bright_black;
        scrollbar-background: ansi_default;
        scrollbar-color-hover: ansi_white;
        scrollbar-color-active: ansi_white;
        link-color: ansi_cyan;
        link-background: ansi_default;
        link-style: underline;
        link-color-hover: ansi_bright_cyan;
        link-background-hover: ansi_default;
        link-style-hover: bold underline;
    }
    Screen {
        layers: base overlay;
        background: ansi_default;
        color: ansi_default;
        layout: vertical;
    }
    Screen > .screen--selection {
        background: ansi_default !important;
        color: ansi_default !important;
        text-style: reverse !important;
    }
    TextArea > .text-area--selection {
        background: ansi_default !important;
        color: ansi_default !important;
        text-style: reverse !important;
    }

    #main-body {
        width: 100%;
        height: 1fr;
        background: ansi_default;
    }
    #transcript-scroll {
        width: 1fr;
        height: 1fr;
        background: ansi_default;
        padding: 0;
        scrollbar-size-vertical: 1;
        scrollbar-color: ansi_bright_black;
        scrollbar-background: ansi_default;
    }
    /* Trade one gutter cell for the rail on focus; the payload never moves. */
    #transcript-scroll ExpandableCard, #transcript-scroll EarlierTurnsBanner {
        padding-left: 1;
    }
    #transcript-scroll ExpandableCard:focus, #transcript-scroll EarlierTurnsBanner:focus {
        padding-left: 0;
        border-left: wide ansi_cyan;
    }
    #transcript-scroll ExpandableCard:focus, #transcript-scroll ExpandableCard:focus Static,
    #transcript-scroll AssistantProseWidget:focus, #transcript-scroll AssistantProseWidget:focus Static,
    #transcript-scroll EarlierTurnsBanner:focus {
        background: ansi_black;
        color: ansi_white;
    }
    #transcript-scroll .nav-dimmed,
    #transcript-scroll .nav-dimmed Static {
        text-style: dim;
        color: ansi_bright_black;
    }
    #startup-screen {
        width: 100%;
        height: auto;
        padding: 1 0 0 0;
        background: ansi_default;
    }
    #inspector-panel {
        display: none;
    }
    #phase-ribbon {
        display: none;
        width: 100%;
        height: 1;
        margin: 1 0 0 0;
        padding: 0;
        background: ansi_default;
    }
    #live-badge {
        display: none;
        width: 100%;
        height: 1;
        padding: 0 1;
        background: ansi_default;
        color: ansi_bright_black;
        text-align: right;
    }
    #queued-bar {
        display: none;
    }
    #inspect-banner {
        width: 100%;
        height: 2;
        padding: 0 1;
        background: ansi_default;
        border-top: solid ansi_bright_black;
        color: ansi_bright_black;
    }
    #shortcuts-overlay {
        layer: overlay;
        display: none;
        width: 100%;
        height: 100%;
        align: center middle;
        background: transparent;
    }
    #shortcuts-scroll {
        width: auto;
        height: auto;
        max-width: 96%;
        max-height: 92%;
        background: ansi_default;
        padding: 0;
    }
    #shortcuts-panel {
        display: none;
        width: auto;
        height: auto;
        padding: 0;
        background: ansi_default;
    }
    #keybar {
        width: 100%;
        height: 1;
        padding: 0;
        background: ansi_default;
        color: ansi_bright_black;
    }
    """

    # Generated from keymap_spec.py (never binds Herdr-reserved keys, ctrl+q, ctrl+e, ctrl+y, ctrl+d).
    BINDINGS: ClassVar[list[Binding | tuple[str, str] | tuple[str, str, str]]] = list(
        build_workbench_bindings()
    )

    _SHEET_BLOCKED_APP_ACTIONS: ClassVar[frozenset[str]] = frozenset(
        {
            "handle_ctrl_o",
            "copy_latest",
            "open_copy_picker",
            "copy_picker",
            "stage_tools",
            "handle_ctrl_d",
            "scroll_transcript_page",
            "scroll_transcript_lines",
            "scroll_transcript_top",
            "scroll_to_live",
            "toggle_shortcuts",
            "toggle_disclosure",
            "cycle_disclosure",
            "toggle_inspector",
            "cycle_agent",
            "cycle_reasoning",
            "cycle_verbosity",
            "cycle_web_search",
            "toggle_web_search",
            "cycle_web_fetch",
            "toggle_web_fetch",
            "cycle_service_tier",
            "toggle_multiline",
            "paste_clipboard_image",
            "open_model_picker",
            "insert_model",
            "clear_attachments",
            "force_redraw",
            "clear_screen",
            "find_file",
            "open_external_editor",
            "search_history",
            "open_queue_sheet",
        }
    )

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "quit":
            return False
        if self._open_sheet() is not None and action in self._SHEET_BLOCKED_APP_ACTIONS:
            return False
        if (
            action in {"open_external_editor", "search_history", "find_file"}
            and self._is_startup_blocked()
        ):
            return False
        if action == "stage_tools":
            if self._suspended_for_shell:
                return False
        if action == "open_external_editor":
            if self._suspended_for_shell:
                return False
            if not isinstance(self.focused, _ComposerTextArea):
                return False
        return True

    def __init__(
        self,
        *,
        controller: LiveSessionController | None = None,
        send_func: Callable[..., Awaitable[Any]] | None = None,
        quiet_send_func: Callable[..., Awaitable[Any]] | None = None,
        prompt_provider: Any = None,
        reducer: ActivityReducer | None = None,
        store: SessionActivityStore | None = None,
        default_agent: str = "fast-agent",
        available_agents: list[str] | None = None,
        session_manager: Any | None = None,
        allow_mode_switch: bool = False,
        initial_draft: str = "",
        initial_prompt: str = "",
        initial_multiline: bool = False,
        initial_history: Sequence[str] = (),
        adopted_turn_task: asyncio.Task[Any] | None = None,
        external_cancel_turn: Callable[[], bool] | None = None,
        on_cycle_service_tier: Callable[[], str | None] | None = None,
        on_cycle_agent_mode: Callable[[], str | None] | None = None,
        on_cycle_reasoning: Callable[[], str | None] | None = None,
        on_cycle_verbosity: Callable[[], str | None] | None = None,
        on_cycle_web_search: Callable[[], str | None] | None = None,
        on_cycle_web_fetch: Callable[[], str | None] | None = None,
        completion_adapter: Any | None = None,
        editor_fn: Callable[..., Any] | None = None,
        copy_fn: Callable[[str], bool] | None = None,
        plugin_keymap: PluginKeymap | None = None,
        on_plugin_shortcut: Callable[[PluginKeyBinding], Awaitable[None]] | None = None,
        connecting: bool = False,
        startup_status: str = "Connecting tools",
        settings: Settings | None = None,
    ) -> None:
        super().__init__()
        self._app_context: contextvars.Context | None = None
        self._turn_context: contextvars.Context | None = None
        self._connecting: bool = connecting
        self._startup_status = startup_status
        self._startup_started_at = time.monotonic()
        self._startup_failed: bool = False
        self._startup_ready_at: float | None = None
        self._on_cycle_service_tier = on_cycle_service_tier
        self._on_cycle_agent_mode = on_cycle_agent_mode
        self._on_cycle_reasoning = on_cycle_reasoning
        self._on_cycle_verbosity = on_cycle_verbosity
        self._on_cycle_web_search = on_cycle_web_search
        self._on_cycle_web_fetch = on_cycle_web_fetch

        if controller is not None:
            self.controller = controller
            self.store = controller.store
            self.reducer: ActivityReducer = controller.reducer
            self.prompt_provider = controller.prompt_provider
            self.send_func = controller.send_func
            self.quiet_send_func = controller.quiet_send_func
            self.session_manager = controller.session_manager
            self.current_agent = controller.current_agent
            self.available_agents = list(controller.available_agents)
        else:
            self.store = store if store is not None else SessionActivityStore()
            self.reducer = reducer if reducer is not None else ActivityReducer(self.store)
            self.prompt_provider = prompt_provider
            self.send_func = send_func
            self.quiet_send_func = quiet_send_func
            self.session_manager = session_manager
            self.current_agent = default_agent
            self.available_agents = list(available_agents) if available_agents else [default_agent]
            if self.current_agent not in self.available_agents:
                self.available_agents.insert(0, self.current_agent)
            self.controller = LiveSessionController(
                store=self.store,
                reducer=self.reducer,
                prompt_provider=self.prompt_provider,
                send_func=self.send_func,
                quiet_send_func=self.quiet_send_func,
                session_manager=self.session_manager,
                current_agent=self.current_agent,
                available_agents=self.available_agents,
            )

        self._copy_fn = copy_fn
        self._plugin_keymap: PluginKeymap | None = plugin_keymap
        self._chord_matcher: ChordMatcher | None = (
            ChordMatcher(plugin_keymap) if (plugin_keymap and plugin_keymap.bindings) else None
        )
        self._chord_timer: Any = None
        self._on_plugin_shortcut = on_plugin_shortcut
        self._replaying_chord: bool = False

        self.reducer.set_active_agent(
            self.current_agent,
            available_agents=self.available_agents,
            notify=False,
        )
        self.controller.attach_view(self)

        self.auto_focus = "#composer-input"
        self.allow_mode_switch = allow_mode_switch
        self.initial_draft = initial_draft
        self.saved_draft: str = initial_draft
        self.saved_history: list[str] = list(initial_history)
        self.multiline_mode: bool = initial_multiline
        self._initial_adopted_turn_task: asyncio.Task[Any] | None = adopted_turn_task
        self._initial_prompt: str | None = initial_prompt if initial_prompt.strip() else None
        self._external_cancel_turn = external_cancel_turn
        self._switching_mode: bool = False
        self.handoff_turn_task: asyncio.Task[Any] | None = None

        self.disclosure: DisclosureLevel = DEFAULT_VIEW_MODE
        self._ui_mounted: bool = False
        self._turn_owner = TurnOwner(
            reducer=self.reducer,
            logger=logger,
            can_start=self._can_start_turn,
            pop_next_input=self._pop_next_queued_input,
            create_turn_task=self._create_turn_task,
            create_adopt_task=self._create_adopt_task,
            on_turn_retired=self._on_turn_retired,
            on_idle=self._on_turn_idle,
            run_in_host_context=self._run_turn_owner_callback,
        )
        self._unsubscribe_store: Callable[[], None] | None = None
        # Key replaceable rows here, not by DOM id: their predecessors can still
        # be awaiting Textual removal when a window change brings them back.
        self._notice_widgets: dict[str, LifecycleWhisperWidget] = {}
        self._turn_containers: dict[str, TranscriptTurnContainer] = {}
        self._sealed_synced_turn_ids: set[str] = set()
        self._cleared_notice_ids: set[str] = set()
        self._cleared_turn_ids: set[str] = set()
        self._last_sync_turn_ids: tuple[str, ...] = ()
        self._last_sync_first_visible_turn_id: str | None = None
        self._dom_window_turns: int = self.DEFAULT_DOM_WINDOW_TURNS
        self._dom_window_nodes: int = self.DEFAULT_DOM_WINDOW_NODES
        self._expanded_during_turn: str | None = None
        self._sealed_dom_budgets: dict[str, tuple[tuple[int, ...], int]] = {}
        self._earlier_banner: EarlierTurnsBanner | None = None
        self._startup_screen: ChromeStatic | None = None
        self._startup_screen_key: tuple[object, ...] | None = None
        self._sticky_bottom: bool = True
        self._pending_bottom_scroll: bool = True
        self._tick: int = 0
        self._last_wake_refresh_sec: int = -1
        self._request_clock: tuple[int, float | None] | None = None
        # Unbind Textual's inherited App.BINDINGS ctrl+q -> quit so it never kills the app.
        self._bindings.key_to_bindings.pop("ctrl+q", None)
        self._toast_text: str = ""
        self._toast_expires_at: float = 0.0
        self._seen_compaction_pct: tuple[int, int] | None = self.store.world.last_compaction_pct
        self._last_ctrl_c_at: float = 0.0
        self._last_ctrl_d_at: float = 0.0
        self._ctrl_x_pending: bool = False
        self._migration_toasts_shown: set[str] = set()
        self._was_sticky_before_nav: bool = False
        self._nav_dimmed: set[Widget] = set()
        self._nav_bar_cache: tuple[Widget, int, Text] | None = None
        self._live_badge_baseline_count: int = 0
        self._last_live_badge_label: str = "↓ live · End"
        self._sync_scheduler = FrameScheduler(self._flush_store_sync, interval_s=0.033)
        self._resize_post_pending: bool = False
        self._stopping: bool = False
        self._suspended_for_shell: bool = False
        self._tool_staging_in_flight: bool = False
        self._restore_sighup: Callable[[], None] | None = None
        self._tty_control_writer_cm: Any | None = None
        self._suppress_hc_enter_until: float = 0.0
        self.shortcuts_open: bool = False
        self.last_copied_text: str | None = None
        self._active_sheets: list[WorkbenchSheetWidget] = []
        self._sheet_kinds: dict[WorkbenchSheetWidget, Literal["user", "blocking"]] = {}
        self._last_composer_input_at: float = 0.0
        self._last_keybar_key: tuple[str, str, tuple[tuple[int, int, str], ...]] | None = None
        self._editor_fn = editor_fn
        self._w_keybar: ChromeStatic | None = None
        self._w_phase_ribbon: ChromeStatic | None = None
        self._w_composer: LiveComposer | None = None
        self._w_shortcuts_overlay: _ShortcutsOverlay | None = None
        self._w_shortcuts_panel: ChromeStatic | None = None
        self._w_live_badge: ChromeStatic | None = None

        from fast_agent.ui.prompt.completion_adapter import CompletionAdapter

        if settings is None:
            settings = get_settings()
        self.completion_adapter = (
            completion_adapter
            if completion_adapter is not None
            else CompletionAdapter(
                settings=settings,
                recent_models=lambda: self.store.recent_models,
                agents=self.available_agents,
                current_agent=self.current_agent,
                agent_provider=self.prompt_provider,
                no_home_mode=_resolve_no_home(self.prompt_provider),
                cwd=self.controller.resolve_active_cwd(),
                session_manager=self.session_manager,
                live_extra_commands=LIVE_EXTRA_COMMANDS,
            )
        )
        self._host_services = LiveHostServices(
            self.store,
            self.completion_adapter,
            get_current_text=self._get_mounted_composer_text,
            is_active=lambda: self._ui_mounted,
            is_stopping=lambda: self._stopping,
            notify_toast=self.set_toast,
            on_draft_state_changed=self._refresh_header_and_phase,
            copy_fn=copy_fn,
            allow_sync_attachment_fallback=True,
            settings=settings,
        )
        if hasattr(self.reducer, "add_file_touched_listener"):
            self.reducer.add_file_touched_listener(self._on_file_touched)
        if hasattr(self.reducer, "add_file_mutated_listener"):
            self.reducer.add_file_mutated_listener(self._on_file_mutated)
        self.command_io = LiveCommandIO(
            store=self.store,
            prompt_text_callback=self._prompt_text_sheet,
            prompt_selection_callback=self._prompt_selection_sheet,
            run_sheet_callback=self.run_sheet,
            interactive_shell_callback=self._run_interactive_shell,
            terminal_interaction_callback=self.terminal_interaction,
            terminal_width_provider=lambda: max(40, self.size.width or 80),
            agent_name=self.current_agent,
        )

        self.theme = "ansi-light" if settings.logger.code_theme == "ansi_light" else "ansi-dark"

    def compose(self) -> ComposeResult:
        with Horizontal(id="main-body"):
            yield _TranscriptScroll(id="transcript-scroll", can_focus=False)
            inspector = InspectorPanel(self.store, id="inspector-panel")
            inspector.display = self.store.inspector_open
            yield inspector
        ribbon = ChromeStatic("", id="phase-ribbon")
        ribbon.display = False
        yield ribbon
        badge = _LiveBadge(
            Text("↓ live · End", style=resolve_style("state.attention")),
            id="live-badge",
        )
        badge.display = False
        yield badge
        queued_bar = QueuedInputBar("", id="queued-bar")
        queued_bar.display = bool(self.store.queue_rail_items)
        yield queued_bar
        yield LiveComposer(
            available_agents=self.available_agents,
            completion_adapter=self.completion_adapter,
            enable_clipboard_image_paste=supports_live_image_paste(
                self.prompt_provider, self.current_agent
            ),
            id="live-composer",
        )
        initial_keybar = self._render_keybar()
        self._last_keybar_key = _text_cache_key(initial_keybar)
        yield ChromeStatic(initial_keybar, id="keybar")
        shortcuts_overlay = _ShortcutsOverlay(id="shortcuts-overlay")
        shortcuts_overlay.display = False
        with shortcuts_overlay:
            with VerticalScroll(id="shortcuts-scroll", can_focus=False):
                shortcuts_panel = ChromeStatic("", id="shortcuts-panel")
                shortcuts_panel.display = False
                yield shortcuts_panel

    def _enter_tty_control_writer(self) -> None:
        if self.is_headless or self._tty_control_writer_cm is not None:
            return
        driver = getattr(self, "_driver", None)
        write_fn = getattr(driver, "write", None)
        if not callable(write_fn):
            return
        cm = use_tty_control_writer(write_fn)
        cm.__enter__()
        self._tty_control_writer_cm = cm

    def _exit_tty_control_writer(self) -> None:
        cm = self._tty_control_writer_cm
        if cm is None:
            return
        self._tty_control_writer_cm = None
        with suppress(Exception):
            cm.__exit__(None, None, None)

    def _report_prompt_mark(self, code: str) -> None:
        if self.is_headless:
            return
        report_prompt_mark(code)

    def _in_app_context(self) -> bool:
        return _textual_active_app.get(None) is self

    def _run_in_app_context(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        if self._in_app_context() or self._app_context is None:
            return fn(*args, **kwargs)
        return self._app_context.copy().run(fn, *args, **kwargs)

    async def _await_in_app_context(
        self,
        coro_factory: Callable[[], Coroutine[Any, Any, _T]],
    ) -> _T:
        if self._in_app_context() or self._app_context is None:
            return await coro_factory()
        task = asyncio.create_task(coro_factory(), context=self._app_context.copy())
        try:
            return await task
        except asyncio.CancelledError:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            raise

    @property
    def _active_turn_task(self) -> asyncio.Task[Any] | None:
        return self._turn_owner.active_task

    @_active_turn_task.setter
    def _active_turn_task(self, task: asyncio.Task[Any] | None) -> None:
        self._turn_owner.active_task = task

    @property
    def is_connecting(self) -> bool:
        return self._connecting

    @property
    def is_startup_failed(self) -> bool:
        return self._startup_failed

    def _is_startup_blocked(self) -> bool:
        return self._connecting or self._startup_failed

    def _notify_startup_blocked(self) -> None:
        self.set_toast(
            "startup failed" if self._startup_failed else f"{self._startup_status.lower()}...",
            duration_s=1.5,
        )

    def _on_file_touched(self, path: str) -> None:
        self.completion_adapter.record_agent_touched(path)

    def _on_file_mutated(self, _path: str) -> None:
        self.completion_adapter.invalidate_paths()

    def set_startup_status(self, status: str) -> None:
        """Say what startup is waiting on, in the connecting status bar."""
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self.set_startup_status, status)
            return
        if not self._connecting or status == self._startup_status:
            return
        self._startup_status = status
        if self._ui_mounted and self._w_keybar is not None:
            self._refresh_keybar(self._w_keybar)

    def startup_has_input(self) -> bool:
        """Return True when the user has a non-empty draft or queued startup input."""
        if not self._in_app_context() and self._app_context is not None:
            return self._run_in_app_context(self.startup_has_input)
        draft = self._w_composer.text if self._ui_mounted and self._w_composer else self.saved_draft
        return bool(self.store.queued_inputs or draft.strip())

    def show_startup_failure(self) -> None:
        """Stop dispatch and allow the user to recover drafts before exiting."""
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self.show_startup_failure)
            return
        self._connecting = False
        self._startup_failed = True
        self.store.startup_dismissed = True
        self.reducer.add_notice(
            "error",
            "Startup failed. Nothing was sent. Copy your draft before exiting; "
            "use ↑ in an empty composer to recover queued messages.",
        )
        self.sync_from_store()

    def finish_startup(
        self,
        *,
        controller: LiveSessionController,
        completion_adapter: CompletionAdapter,
        initial_prompt: str = "",
    ) -> None:
        """Bind the ready session in-place, then and only then let the turn owner drain."""
        if self._stopping or not self._connecting:
            return
        if not self._in_app_context():
            self._bind_startup_context()
            self._run_in_app_context(
                self.finish_startup,
                controller=controller,
                completion_adapter=completion_adapter,
                initial_prompt=initial_prompt,
            )
            return
        if controller.store is not self.store or controller.reducer is not self.reducer:
            raise ValueError("finish_startup requires the same store and reducer")

        self.controller.attach_view(None)
        self.controller = controller
        self.prompt_provider = controller.prompt_provider
        self.send_func = controller.send_func
        self.quiet_send_func = controller.quiet_send_func
        self.session_manager = controller.session_manager
        self.current_agent = controller.current_agent
        self.available_agents = list(controller.available_agents)
        self.command_io.agent_name = self.current_agent
        self.allow_mode_switch = True
        shortcuts = controller.build_shortcut_callbacks()
        self._on_cycle_service_tier = shortcuts["on_cycle_service_tier"]
        self._on_cycle_agent_mode = shortcuts["on_cycle_agent_mode"]
        self._on_cycle_reasoning = shortcuts["on_cycle_reasoning"]
        self._on_cycle_verbosity = shortcuts["on_cycle_verbosity"]
        self._on_cycle_web_search = shortcuts["on_cycle_web_search"]
        self._on_cycle_web_fetch = shortcuts["on_cycle_web_fetch"]

        self.reducer.set_active_agent(
            self.current_agent,
            available_agents=self.available_agents,
            notify=False,
        )

        self.controller.attach_view(self)
        self.completion_adapter = completion_adapter
        self._host_services.completion_adapter = completion_adapter
        self._host_services.completion_warmup.invalidate()
        self._host_services.completion_warmup = CompletionWarmupTracker(completion_adapter)

        comp = self.query_one("#live-composer", LiveComposer)
        comp.set_completion_adapter(completion_adapter)
        comp.set_agents(self.available_agents, cwd=controller.resolve_active_cwd())
        if comp.text:
            self._schedule_draft_attachment_check(comp.expanded_text)
        self._sync_composer_image_paste()

        self._connecting = False
        self._startup_ready_at = time.monotonic()
        if initial_prompt.strip():
            self._enqueue_or_run(initial_prompt)
        else:
            if self.store.queued_inputs:
                self.store.startup_dismissed = True
                self._request_bottom_scroll()
            self._turn_owner.drain_if_idle()
        # The runner has now restored TTY control output under Textual capture.
        # Report readiness only after initial or queued input has claimed its turn.
        self._report_prompt_mark("C" if self._turn_owner.is_busy else "A")
        self.sync_from_store()

    def _can_start_turn(self) -> bool:
        return (
            self._ui_mounted
            and self._app_context is not None
            and not self._stopping
            and not self._is_startup_blocked()
        )

    def _run_turn_owner_callback(self, fn: Callable[[], None]) -> None:
        if self._app_context is not None and not self._in_app_context():
            self._app_context.copy().run(fn)
            return
        fn()

    def _bind_startup_context(self) -> None:
        """Include the runner's live prompts in turns spawned by the already-running UI."""
        assert self._app_context is not None
        context = self._app_context.copy()
        for var, value in contextvars.copy_context().items():
            context.run(var.set, value)
        self._turn_context = context

    def _create_turn_task(self, raw_input: Any) -> asyncio.Task[Any]:
        context = self._turn_context.copy() if self._turn_context is not None else None
        return asyncio.create_task(self._execute_single_turn(raw_input), context=context)

    def _create_adopt_task(self, external_task: asyncio.Task[Any]) -> asyncio.Task[Any]:
        async def _await_adopted() -> None:
            exit_code = 0
            try:
                result = await external_task
                exit_code = 0 if result is None else int(result)
            except asyncio.CancelledError:
                exit_code = 130
                raise
            except Exception:
                exit_code = 1
                raise
            finally:
                if not self._switching_mode:
                    self._report_prompt_mark(f"D;{exit_code}")

        return asyncio.create_task(_await_adopted())

    def _on_turn_retired(self) -> None:
        self.completion_adapter.invalidate_paths()

    def _on_turn_idle(self) -> None:
        if not self._stopping:
            self.store.notify()
            self._sync_scheduler.flush_if_dirty()

    async def run_async(self, *args: Any, **kwargs: Any) -> Any:
        try:
            result = await super().run_async(*args, **kwargs)
        finally:
            if not self._stopping:
                self._begin_shutdown()
        task = asyncio.current_task()
        if task is not None and task.cancelling() > 0:
            raise asyncio.CancelledError
        return result

    def adopt_turn_task(self, task: asyncio.Task[Any]) -> None:
        """Adopt an in-flight (or already-finished) turn task handed off via Ctrl+O."""
        if self._stopping:
            return
        if not self._can_start_turn():
            self._initial_adopted_turn_task = task
            return
        if not self._in_app_context():
            assert self._app_context is not None
            self._app_context.copy().run(self.adopt_turn_task, task)
            return
        self._turn_owner.adopt(task)

    def _clear_and_repaint_alt_screen(self) -> None:
        """Erase alt-screen via Textual's single WriterThread and force full compositor repaint."""
        if not self._ui_mounted:
            return
        driver = getattr(self, "_driver", None)
        if not self.is_headless and driver is not None and not getattr(driver, "is_inline", False):
            with suppress(Exception):
                driver.write("\x1b[2J")
        self.refresh(repaint=True, layout=True)

    def _on_terminal_hangup(self) -> None:
        if self._stopping:
            return
        self._switching_mode = False
        with suppress(Exception):
            import io as _io

            sys.stdout = _io.StringIO()
            sys.stderr = _io.StringIO()
        self._request_exit("terminal_hangup")

    def on_mount(self) -> None:
        if self._in_app_context():
            self._app_context = contextvars.copy_context()
            self._sync_scheduler.set_context(self._app_context)
        self._ui_mounted = True
        self._enter_tty_control_writer()
        if not self.is_headless and hasattr(signal, "SIGHUP"):
            with suppress(NotImplementedError, RuntimeError, ValueError, OSError):
                loop = asyncio.get_running_loop()
                sighup = signal.SIGHUP
                prev_handler = signal.getsignal(sighup)

                def _on_sighup(_signum: int, _frame: object) -> None:
                    with suppress(RuntimeError):
                        loop.call_soon_threadsafe(self._on_terminal_hangup)

                signal.signal(sighup, _on_sighup)
                signal.siginterrupt(sighup, False)

                def _restore_sighup() -> None:
                    with suppress(Exception):
                        if prev_handler is not None and signal.getsignal(sighup) is _on_sighup:
                            signal.signal(sighup, prev_handler)
                            if callable(prev_handler):
                                signal.siginterrupt(sighup, False)

                self._restore_sighup = _restore_sighup
        self._w_keybar = self.query_one("#keybar", ChromeStatic)
        self._w_phase_ribbon = self.query_one("#phase-ribbon", ChromeStatic)
        self._w_composer = self.query_one("#live-composer", LiveComposer)
        self._w_shortcuts_overlay = self.query_one("#shortcuts-overlay", _ShortcutsOverlay)
        self._w_shortcuts_panel = self.query_one("#shortcuts-panel", ChromeStatic)
        self._w_live_badge = self.query_one("#live-badge", ChromeStatic)
        self._w_phase_ribbon.display = False
        self._w_live_badge.display = False
        inspector = self.query_one("#inspector-panel", InspectorPanel)
        inspector.display = self.store.inspector_open
        self._apply_inspector_layout()

        # Scrolling, resizing and expanding cards can expose rows without changing focus.
        self.screen.screen_layout_refresh_signal.subscribe(
            self, lambda _: self._on_nav_layout(), immediate=True
        )
        self._unsubscribe_store = self.store.subscribe(self._on_store_changed)
        self.set_interval(0.10, self._on_tick)
        if self._connecting:
            self._animate_startup()
        if self._initial_adopted_turn_task is not None:
            adopted = self._initial_adopted_turn_task
            self._initial_adopted_turn_task = None
            self.adopt_turn_task(adopted)
        if not self._is_startup_blocked():
            if self._initial_prompt is not None:
                first_prompt = self._initial_prompt
                self._initial_prompt = None
                self._enqueue_or_run(first_prompt)
            else:
                self._turn_owner.drain_if_idle()
            self._report_prompt_mark("C" if self._turn_owner.is_busy else "A")
        self._request_bottom_scroll()
        self.sync_from_store()
        self.call_later(self._request_bottom_scroll)

        comp = self.query_one("#live-composer", LiveComposer)
        if self.saved_history:
            comp.set_history(self.saved_history)
        if self.initial_draft:
            comp.set_text(self.initial_draft)
        # A draft carried across Ctrl+O is still being edited, even with F4 visible.
        if self.store.inspector_open and not self.initial_draft:
            inspector.focus()
        else:
            comp.focus_input()
        self._sync_composer_nav_visuals()

    def _begin_shutdown(self) -> None:
        self._stopping = True
        self._sync_scheduler.close()
        if self._switching_mode:
            detached = self._turn_owner.detach_for_handoff()
            if detached is None and self._initial_adopted_turn_task is not None:
                pending = self._initial_adopted_turn_task
                self._initial_adopted_turn_task = None
                if not pending.done():
                    detached = pending
            if detached is not None:
                self.handoff_turn_task = detached
        else:
            self._turn_owner.cancel_active()
            if self._initial_adopted_turn_task is not None:
                pending = self._initial_adopted_turn_task
                self._initial_adopted_turn_task = None
                if not pending.done():
                    pending.cancel()
        if self._ui_mounted:
            for sheet in list(self._active_sheets):
                sheet.host.finish(None)
            self._active_sheets.clear()
            self._sheet_kinds.clear()
        if self.store.active_elicitation is not None and not self._switching_mode:
            req = self.store.active_elicitation
            if req.future is not None and not req.future.done():
                req.future.set_result(ElicitationResponsePayload(action="cancel", data=None))
            self.reducer.end_elicitation(notify=False)

    def _request_exit(self, result: str | None) -> None:
        self._begin_shutdown()
        self.exit(result)

    def on_unmount(self) -> None:
        self._exit_tty_control_writer()
        if self._restore_sighup is not None:
            self._restore_sighup()
            self._restore_sighup = None
        with suppress(Exception):
            comp = self.query_one("#live-composer", LiveComposer)
            self.saved_history = comp.get_history()
        self._begin_shutdown()
        self._host_services.cancel_background_tasks()
        self._sync_scheduler.close()
        self._sync_scheduler.set_context(None)
        self._app_context = None
        self._ui_mounted = False
        self._nav_dimmed.clear()
        self._nav_bar_cache = None
        self._w_keybar = None
        self._w_phase_ribbon = None
        self._w_composer = None
        self._w_shortcuts_panel = None
        self._w_live_badge = None
        if self._unsubscribe_store is not None:
            self._unsubscribe_store()
            self._unsubscribe_store = None

    def _check_resize(self) -> None:
        super()._check_resize()
        if self._ui_mounted and not self._resize_post_pending:
            self._resize_post_pending = True
            # Schedule after Screen processes the queued Resize message posted by super()._check_resize()!
            self.call_later(lambda: self.call_after_refresh(self._after_screen_resized))

    def _request_bottom_scroll(self) -> None:
        self._sticky_bottom = True
        self._pending_bottom_scroll = True
        if self._ui_mounted:
            scroll = self.query_one("#transcript-scroll", VerticalScroll)
            scroll.anchor()
            self.call_after_refresh(self._scroll_to_bottom_if_sticky)

    def _scroll_to_bottom_if_sticky(self) -> None:
        if not self._ui_mounted or not self._sticky_bottom:
            self._pending_bottom_scroll = False
            return
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        scroll.anchor()
        scroll.scroll_end(animate=False, immediate=True)
        self._pending_bottom_scroll = False

    def _after_screen_resized(self) -> None:
        self._resize_post_pending = False
        if not self._ui_mounted:
            return
        self._apply_inspector_layout()
        self._sync_startup_screen()
        # A height-only resize need not resize the docked widget itself.
        if sheet := self._open_sheet():
            sheet.refresh_sheet()
        self._refresh_header_and_phase()
        self.call_after_refresh(self._scroll_to_bottom_if_sticky)

    def _mount_transcript_header(self, scroll: VerticalScroll, widget: Static) -> bool:
        # mount() registers the ID immediately, before is_mounted. Keep the reference
        # from then on. Conversely, remove() leaves the ID occupied until pruning
        # finishes; if the header is needed again that soon, reconcile next frame.
        if any(child.id == widget.id for child in scroll.children):
            self._sync_scheduler.mark_dirty()
            return False
        scroll.mount(widget, before=0 if scroll.children else None)
        return True

    def _sync_startup_screen(self, scroll: VerticalScroll | None = None) -> None:
        if not self._ui_mounted:
            return
        if not self.store.show_startup_screen:
            if self._startup_screen is not None:
                self._startup_screen.remove()
                self._startup_screen = None
                self._startup_screen_key = None
            return

        if scroll is None:
            try:
                scroll = self.query_one("#transcript-scroll", VerticalScroll)
            except NoMatches:
                return

        from fast_agent.ui.live.splash.variants.minimal import render_startup_lines
        from fast_agent.ui.live.styles import ASCII_GLYPHS, no_color_enabled, resolve_glyph_set

        cols = max(20, scroll.content_size.width or scroll.size.width or self.size.width or 80)
        avail_rows = max(1, (scroll.size.height or max(6, (self.size.height or 24) - 6)) - 1)
        world = self.store.world
        no_color = no_color_enabled()
        ascii_only = resolve_glyph_set() is ASCII_GLYPHS
        key: tuple[object, ...] = (
            cols,
            avail_rows,
            world.version,
            world.latest_version,
            world.update_command,
            world.exec_cwd or world.cwd,
            world.herdr_terminal_id,
            self.multiline_mode,
            no_color,
            ascii_only,
        )
        if self._startup_screen is not None and self._startup_screen_key == key:
            return

        lines = render_startup_lines(
            multiline=self.multiline_mode,
            cols=cols,
            max_rows=avail_rows,
            version=world.version,
            latest_version=world.latest_version,
            update_command=world.update_command,
            cwd=world.exec_cwd or world.cwd,
            herdr_terminal_id=world.herdr_terminal_id,
            no_color=no_color,
            ascii_only=ascii_only,
        )
        content = Text("\n").join(lines)
        if self._startup_screen is None:
            widget = ChromeStatic(content, id="startup-screen")
            if not self._mount_transcript_header(scroll, widget):
                return
            self._startup_screen = widget
        else:
            self._startup_screen.update(content)
        self._startup_screen_key = key

    def _restore_composer_focus_on_app_focus(self) -> None:
        if (
            self._stopping
            or not self._ui_mounted
            or self._open_sheet() is not None
            or self.focused is not None
        ):
            return
        with suppress(NoMatches, Exception):
            inp = self.query_one("#live-composer", LiveComposer).query_one(
                "#composer-input", TextArea
            )
            self.screen.set_focus(inp, scroll_visible=False, from_app_focus=True)

    def on_app_focus(self, _event: events.AppFocus) -> None:
        if self._stopping or not self.is_running:
            return
        sync_fn = getattr(self._driver, "_sync_pty_size", None)
        if callable(sync_fn):
            sync_fn()
        if self.focused is None and getattr(self, "_last_focused_on_app_blur", None) is None:
            self._restore_composer_focus_on_app_focus()
        self.call_after_refresh(self._restore_composer_focus_on_app_focus)

    def _apply_inspector_layout(self) -> None:
        if not self._ui_mounted:
            return
        inspector = self.query_one("#inspector-panel", InspectorPanel)
        wide = self.size.width >= 120
        inspector.set_class(wide, "inspector-side")
        inspector.set_class(not wide, "inspector-drawer")

    @property
    def is_suspended_for_shell(self) -> bool:
        return self._suspended_for_shell

    @contextmanager
    def terminal_interaction(self) -> Generator[None]:
        """Hand the terminal to a picker until its application has exited."""
        if self._suspended_for_shell:
            raise TerminalInteractionUnavailable(
                "Workbench terminal interaction is already suspended"
            )
        if not self._ui_mounted or not self.is_running or self.is_headless or self._stopping:
            raise TerminalInteractionUnavailable(
                "Workbench terminal interaction requires an active TTY"
            )
        with terminal_app_session(sys.__stdin__, sys.__stderr__, self._suspend_terminal()):
            yield

    @contextmanager
    def _suspend_terminal(self) -> Generator[None]:
        suspension = ExitStack()
        self._suspended_for_shell = True
        try:
            self._exit_tty_control_writer()
            try:
                suspension.enter_context(self.suspend())
            except SuspendNotSupported as exc:
                raise TerminalInteractionUnavailable(
                    "Workbench terminal interaction is not supported"
                ) from exc
            yield
        finally:
            try:
                # Textual resumes after a normal exit from App.suspend(). Let it finish
                # even if the caller was cancelled or raised while it owned the TTY.
                suspension.close()
            finally:
                self._suspended_for_shell = False
                if not self._stopping and self.is_running:
                    self._enter_tty_control_writer()
                    self.sync_from_store()
                    self._clear_and_repaint_alt_screen()
                    if self._open_sheet() is None:
                        with suppress(NoMatches, Exception):
                            self.query_one("#live-composer", LiveComposer).focus_input()

    async def _run_interactive_shell(self, payload: Any) -> Any:
        if (
            self.is_headless
            or self._stopping
            or self._suspended_for_shell
            or self._is_startup_blocked()
        ):
            return None
        driver = getattr(self, "_driver", None)
        if driver is None or not getattr(driver, "can_suspend", False):
            return None
        if getattr(driver, "_hung_up", False):
            return None
        tty_in_fd = getattr(driver, "fileno", None)
        if not isinstance(tty_in_fd, int) or not os.isatty(tty_in_fd):
            return None
        tty_out_fd = tty_in_fd
        drv_file = getattr(driver, "_file", None)
        fileno_fn = getattr(drv_file, "fileno", None)
        if callable(fileno_fn):
            with suppress(OSError, ValueError):
                cand = fileno_fn()
                if isinstance(cand, int) and os.isatty(cand):
                    tty_out_fd = cand

        from fast_agent.ui.interactive_shell import run_interactive_shell_with_meta
        from fast_agent.ui.prompt_marks import emit_prompt_mark

        outcome: Any = None
        with self._suspend_terminal():
            emit_prompt_mark("C")
            try:
                outcome = await asyncio.to_thread(
                    run_interactive_shell_with_meta,
                    payload.command,
                    echo_command=True,
                    restore_scroll_region=True,
                    tty_in_fd=tty_in_fd,
                    tty_out_fd=tty_out_fd,
                )
            finally:
                exit_code = int(outcome.result.exit_code or 0) if outcome is not None else 1
                emit_prompt_mark(f"D;{exit_code}")
        return outcome

    def _on_store_changed(self, _version: int) -> None:
        if not self._ui_mounted or self._suspended_for_shell or self._stopping:
            return
        self._sync_scheduler.mark_dirty()

    def _flush_store_sync(self) -> None:
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self._flush_store_sync)
            return
        if self._ui_mounted and not self._suspended_for_shell and not self._stopping:
            self.sync_from_store()

    def _on_tick(self) -> None:
        # Textual can clear the screen stack before our unmount handler runs.
        if (
            not self.is_running
            or not self._ui_mounted
            or self._stopping
            or self._suspended_for_shell
        ):
            return
        if self._sync_scheduler.is_dirty:
            self._sync_scheduler.flush_if_dirty()
        if not self.is_headless and not self._stopping:
            drv = getattr(self, "_driver", None)
            if drv is not None:
                wt = getattr(drv, "_writer_thread", None)
                if getattr(drv, "_hung_up", False) or (wt is not None and not wt.is_alive()):
                    self._on_terminal_hangup()
                    return
        self._tick = current_spinner_tick()
        self._sync_compaction_toast()
        if self.store.inspector_open and self.store.inspector_tab == "inference":
            turn = self.store.active_turn
            if turn is not None and (request := turn.active_request) is not None:
                # No store events while waiting for the first token.
                clock = (int(time.perf_counter() - request.start_time), request.ttft_ms)
                if clock != self._request_clock:
                    self._request_clock = clock
                    self.query_one("#inspector-panel", InspectorPanel).refresh_view()
        if self._toast_text and time.monotonic() >= self._toast_expires_at:
            self._toast_text = ""
            self._refresh_header_and_phase()
        elif self.store.world.phase != "idle":
            self._refresh_header_and_phase()
            active = self.store.active_turn
            if active is not None:
                container = self._turn_containers.get(active.turn_id)
                if container is not None:
                    container.tick_active(self._tick)
        elif self.store.world.external_wake_active:
            now_sec = int(time.monotonic())
            if now_sec != self._last_wake_refresh_sec:
                self._last_wake_refresh_sec = now_sec
                self._refresh_header_and_phase()
        else:
            self._last_wake_refresh_sec = -1

    def _sync_compaction_toast(self) -> None:
        """Announce a finished compaction once as a transient toast instead of a standing chip."""
        compaction_pct = self.store.world.last_compaction_pct
        if compaction_pct == self._seen_compaction_pct:
            return
        self._seen_compaction_pct = compaction_pct
        if compaction_pct is None:
            return
        from fast_agent.ui.live.styles import ASCII_GLYPHS, resolve_glyph_set

        before, after = compaction_pct
        arrow = "->" if resolve_glyph_set() is ASCII_GLYPHS else "→"
        self.set_toast(f"compacted {before}{arrow}{after}%", duration_s=8.0)

    def set_toast(self, message: str, *, duration_s: float = 2.5) -> None:
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self.set_toast, message, duration_s=duration_s)
            return
        self._toast_text = message
        self._toast_expires_at = time.monotonic() + duration_s
        self._refresh_header_and_phase()

    def _select_windowed_turns(
        self,
        visible_turns: list[TurnRecord],
    ) -> tuple[list[TurnRecord], int]:
        """Select newest-first turns within the DOM turn/node budgets."""
        # Keep only this window and its first excluded turn. A large fenced
        # reply just outside the window is considered on every streaming tick.
        previous_budgets = self._sealed_dom_budgets
        self._sealed_dom_budgets = {}
        if not visible_turns or visible_turns[-1].turn_id != self._expanded_during_turn:
            self._expanded_during_turn = None
        if not visible_turns:
            return [], 0
        active_turn_id = (
            self.store.active_turn.turn_id if self.store.active_turn is not None else None
        )
        max_turns = max(1, int(self._dom_window_turns))
        max_nodes = max(1, int(self._dom_window_nodes))
        selected_rev: list[TurnRecord] = []
        node_budget_used = 0
        for turn in reversed(visible_turns):
            if turn.ended_at is None:
                turn_nodes = turn_dom_node_budget(turn)
            else:
                # Sealed payloads are stable; late items or replacements
                # invalidate the same identity check used by receipt sync.
                identity = turn.sealed_item_identity()
                cached = previous_budgets.get(turn.turn_id)
                if cached is not None and cached[0] == identity:
                    turn_nodes = cached[1]
                else:
                    turn_nodes = turn_dom_node_budget(turn)
                    self._sealed_synced_turn_ids.discard(turn.turn_id)
                self._sealed_dom_budgets[turn.turn_id] = (identity, turn_nodes)
            is_active = active_turn_id is not None and turn.turn_id == active_turn_id
            # Keep explicitly revealed history through growth and sealing of
            # the current turn. Resume normal eviction on the next turn.
            revealed = (
                self._expanded_during_turn is not None and turn.turn_id in self._turn_containers
            )
            must_include = (not selected_rev) or is_active or revealed
            if not must_include:
                if len(selected_rev) >= max_turns:
                    break
                if node_budget_used + turn_nodes > max_nodes:
                    # A tool-heavy turn can fill a page by itself. Don't tear
                    # down its visible answer for a short follow-up: allow up
                    # to a quarter page of newer turns beside one existing tree.
                    # Never mount extra history or depend on the current F3 mode.
                    grace_nodes = min(max_nodes, self.DEFAULT_DOM_WINDOW_NODES) // 4
                    container = self._turn_containers.get(turn.turn_id)
                    if (
                        node_budget_used <= grace_nodes
                        and container is not None
                        and container.turn is turn
                    ):
                        selected_rev.append(turn)
                    break
            selected_rev.append(turn)
            node_budget_used += turn_nodes
        selected_rev.reverse()
        if active_turn_id is not None and not any(
            t.turn_id == active_turn_id for t in selected_rev
        ):
            for idx, turn in enumerate(visible_turns):
                if turn.turn_id == active_turn_id:
                    selected_rev = visible_turns[idx:]
                    break
        hidden_earlier = len(visible_turns) - len(selected_rev)
        return selected_rev, hidden_earlier

    def action_load_earlier_turns(self) -> None:
        """Grow the DOM window to reveal earlier turns while preserving scroll position."""
        if not self._ui_mounted or self._stopping:
            return
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        old_max_y = float(scroll.max_scroll_y)
        old_scroll_y = float(scroll.scroll_y)
        self._release_sticky_bottom()
        self._dom_window_turns += self.DEFAULT_DOM_WINDOW_TURNS
        self._dom_window_nodes += self.DEFAULT_DOM_WINDOW_NODES
        # A single large turn can exceed a whole page. One activation must
        # still reveal at least the next older turn, without splitting it.
        if self._earlier_banner is not None:
            if active := self.store.active_turn:
                self._expanded_during_turn = active.turn_id
            required = 0
            for turn in reversed(self.store.turns):
                if turn.turn_id in self._cleared_turn_ids:
                    continue
                required += turn_dom_node_budget(turn)
                if turn.turn_id not in self._turn_containers:
                    break
            self._dom_window_nodes = max(self._dom_window_nodes, required)
        self.sync_from_store()

        def _restore_scroll_anchor() -> None:
            if not self._ui_mounted or self._stopping or self._sticky_bottom:
                return
            delta = max(0.0, float(scroll.max_scroll_y) - old_max_y)
            target_y = min(float(scroll.max_scroll_y), old_scroll_y + delta)
            scroll.scroll_to(y=target_y, animate=False, immediate=True)

        self.call_after_refresh(_restore_scroll_anchor)

    def sync_from_store(self) -> None:
        """Synchronize transcript widgets, header, phase ribbon, queue bar, and inspector."""
        if not self._ui_mounted:
            return
        self._sync_scheduler.close()
        scroll = self.query_one("#transcript-scroll", VerticalScroll)

        if not self._pending_bottom_scroll:
            is_anchored = bool(getattr(scroll, "_anchored", False)) and not bool(
                getattr(scroll, "_anchor_released", False)
            )
            if is_anchored:
                self._sticky_bottom = True
            elif scroll.max_scroll_y > 0:
                self._sticky_bottom = scroll.scroll_y >= scroll.max_scroll_y - 0.5
                if self._sticky_bottom:
                    scroll.anchor()
            else:
                self._sticky_bottom = True
                scroll.anchor()

        if not self.store.turns and not self.store.pre_turn_notices:
            self._cleared_turn_ids.clear()
            self._cleared_notice_ids.clear()
            self._dom_window_turns = self.DEFAULT_DOM_WINDOW_TURNS
            self._dom_window_nodes = self.DEFAULT_DOM_WINDOW_NODES

        visible_notices = [
            n for n in self.store.pre_turn_notices if n.item_id not in self._cleared_notice_ids
        ]
        visible_turns = [t for t in self.store.turns if t.turn_id not in self._cleared_turn_ids]
        windowed_turns, hidden_earlier_count = self._select_windowed_turns(visible_turns)

        first_visible_turn_id = visible_turns[0].turn_id if visible_turns else None
        current_turn_ids = tuple(t.turn_id for t in windowed_turns)
        turn_by_id = {t.turn_id: t for t in windowed_turns}
        retained_prev = tuple(tid for tid in self._last_sync_turn_ids if tid in turn_by_id)
        retained_curr = tuple(tid for tid in current_turn_ids if tid in self._turn_containers)
        if retained_prev != retained_curr:
            self._sealed_synced_turn_ids.clear()
        elif (
            first_visible_turn_id != self._last_sync_first_visible_turn_id
            and first_visible_turn_id is not None
        ):
            self._sealed_synced_turn_ids.discard(first_visible_turn_id)
        self._last_sync_turn_ids = current_turn_ids
        self._last_sync_first_visible_turn_id = first_visible_turn_id

        live_notice_ids = {n.item_id for n in visible_notices}
        for nid in list(self._notice_widgets):
            if nid not in live_notice_ids:
                self._notice_widgets.pop(nid).remove()
        for tid in list(self._turn_containers):
            existing_turn = turn_by_id.get(tid)
            if existing_turn is None or self._turn_containers[tid].turn is not existing_turn:
                self._turn_containers.pop(tid).remove()
                self._sealed_synced_turn_ids.discard(tid)

        if hidden_earlier_count > 0:
            if self._earlier_banner is None:
                banner = EarlierTurnsBanner(hidden_earlier_count)
                if self._mount_transcript_header(scroll, banner):
                    self._earlier_banner = banner
            else:
                self._earlier_banner.set_hidden_count(hidden_earlier_count)
        elif self._earlier_banner is not None:
            self._earlier_banner.remove()
            self._earlier_banner = None

        self._sync_startup_screen(scroll)

        first_existing_turn: TranscriptTurnContainer | None = None
        for turn in windowed_turns:
            existing = self._turn_containers.get(turn.turn_id)
            if existing is not None:
                first_existing_turn = existing
                break

        for notice in visible_notices:
            existing_notice = self._notice_widgets.get(notice.item_id)
            if existing_notice is None:
                widget = LifecycleWhisperWidget(
                    notice,
                    disclosure=self.disclosure,
                )
                self._notice_widgets[notice.item_id] = widget
                if first_existing_turn is not None:
                    scroll.mount(widget, before=first_existing_turn)
                else:
                    scroll.mount(widget)
            else:
                existing_notice.refresh_from_item(notice, disclosure=self.disclosure)

        older_mounts: list[tuple[TurnRecord, TranscriptTurnContainer, str | None]] = []
        newer_mounts: list[tuple[TurnRecord, TranscriptTurnContainer, str | None]] = []
        seen_existing = False
        to_sync: list[tuple[TurnRecord, TranscriptTurnContainer, str | None]] = []

        for w_idx, turn in enumerate(windowed_turns):
            store_idx = hidden_earlier_count + w_idx
            model_lbl = self.store.world.model if store_idx == 0 else None
            container = self._turn_containers.get(turn.turn_id)
            if container is not None:
                seen_existing = True
                if turn.ended_at is not None and turn.turn_id in self._sealed_synced_turn_ids:
                    if container.disclosure == self.disclosure or container.try_sync_receipts(
                        self.disclosure, model_lbl
                    ):
                        continue
                to_sync.append((turn, container, model_lbl))
                continue
            container = TranscriptTurnContainer(
                turn,
                disclosure=self.disclosure,
                model_label=model_lbl,
            )
            self._turn_containers[turn.turn_id] = container
            if first_existing_turn is not None and not seen_existing:
                older_mounts.append((turn, container, model_lbl))
            else:
                newer_mounts.append((turn, container, model_lbl))

        if older_mounts:
            scroll.mount(*(c for _, c, _ in older_mounts), before=first_existing_turn)
            to_sync = older_mounts + to_sync
        if newer_mounts:
            scroll.mount(*(c for _, c, _ in newer_mounts))
            to_sync.extend(newer_mounts)

        for turn, container, model_lbl in to_sync:
            container.sync_turn(turn, disclosure=self.disclosure, model_label=model_lbl)
            if turn.ended_at is not None:
                self._sealed_synced_turn_ids.add(turn.turn_id)
            else:
                self._sealed_synced_turn_ids.discard(turn.turn_id)

        if self._sticky_bottom:
            scroll.anchor()
            scroll.scroll_end(animate=False, immediate=True)
            self._pending_bottom_scroll = False

        self.query_one("#queued-bar", QueuedInputBar).update_queue(
            self.store.queue_rail_items, detail=self.disclosure == "detail"
        )
        inspector = self.query_one("#inspector-panel", InspectorPanel)
        inspector.display = self.store.inspector_open
        if inspector.display:
            inspector.refresh_view()

        composer = self.query_one("#live-composer", LiveComposer)
        composer.set_busy(self.is_turn_active)
        composer.set_multiline(self.multiline_mode)

        self._refresh_header_and_phase()

    def _refresh_header_and_phase(self) -> None:
        if not self._ui_mounted or self._stopping:
            return
        keybar_widget = self._w_keybar
        ribbon_widget = self._w_phase_ribbon
        comp = self._w_composer
        shortcuts_overlay = self._w_shortcuts_overlay
        shortcuts_widget = self._w_shortcuts_panel
        badge = self._w_live_badge
        if (
            keybar_widget is None
            or ribbon_widget is None
            or comp is None
            or shortcuts_overlay is None
            or shortcuts_widget is None
            or badge is None
        ):
            try:
                keybar_widget = self.query_one("#keybar", ChromeStatic)
                ribbon_widget = self.query_one("#phase-ribbon", ChromeStatic)
                comp = self.query_one("#live-composer", LiveComposer)
                shortcuts_overlay = self.query_one("#shortcuts-overlay", _ShortcutsOverlay)
                shortcuts_widget = self.query_one("#shortcuts-panel", ChromeStatic)
                badge = self.query_one("#live-badge", ChromeStatic)
            except NoMatches:
                return
            self._w_keybar = keybar_widget
            self._w_phase_ribbon = ribbon_widget
            self._w_composer = comp
            self._w_shortcuts_overlay = shortcuts_overlay
            self._w_shortcuts_panel = shortcuts_widget
            self._w_live_badge = badge
        cols = max(
            24,
            keybar_widget.content_region.width or (self.size.width if self.size.width > 4 else 80),
        )

        ribbon_widget.display = False
        comp.set_multiline(self.multiline_mode)
        comp.update_phase_rule(
            self.store.world,
            self.store.active_turn,
            tick=self._tick,
            active_elicitation=self.store.active_elicitation,
        )

        if self.shortcuts_open and self._open_sheet() is None:
            overlay_cols = max(24, min(cols - 4, 102) if cols >= 32 else cols)
            card_lines = render_shortcuts_card(
                self.store.world,
                cols=overlay_cols,
                disclosure=self.disclosure,
                multiline=self.multiline_mode,
                view_mode="fullscreen",
            )
            joined = Text()
            for idx, ln in enumerate(card_lines):
                if idx > 0:
                    joined.append("\n")
                joined.append_text(ln)
            shortcuts_overlay.display = True
            shortcuts_widget.display = True
            shortcuts_widget.update(joined)
        else:
            shortcuts_overlay.display = False
            shortcuts_widget.display = False

        total_items = self._count_transcript_items()
        new_items = max(0, total_items - self._live_badge_baseline_count)
        # When everything fits, adding a badge row would reset the transcript's
        # bottom alignment on Tab, even though there's nothing to scroll to.
        show_badge = (
            not self._sticky_bottom
            and (self.store.world.phase != "idle" or new_items > 0)
            and self.query_one("#transcript-scroll", VerticalScroll).max_scroll_y > 0
        )
        if show_badge:
            badge_label = (
                f"↓ {new_items} new · End"
                if (new_items > 0 and self.store.world.phase == "idle")
                else (
                    "↓ live · End"
                    if self.store.world.phase != "idle"
                    else f"↓ {new_items} new · End"
                )
            )
            if badge_label != self._last_live_badge_label:
                self._last_live_badge_label = badge_label
                badge.update(
                    Text(badge_label, style=resolve_style("state.attention")), layout=False
                )
        if badge.display != show_badge:
            badge.display = show_badge

        self._refresh_keybar(keybar_widget, cols=cols)

    def _animate_startup(self) -> None:
        """Only the keybar needs the faster snow cadence. Never hold up prompt dispatch."""

        def advance() -> None:
            if not self.is_running or self._stopping or self._w_keybar is None:
                timer.stop()
                return
            if not self._connecting and (
                self._startup_exit_tick() is None
                or self.store.world.phase != "idle"
                or self.store.active_elicitation is not None
            ):
                self._startup_ready_at = None
                timer.stop()
            if not self._suspended_for_shell:
                self._refresh_keybar(self._w_keybar)

        timer = self.set_interval(TV_FRAME_SECONDS, advance)

    def _startup_exit_tick(self) -> int | None:
        if self._startup_ready_at is None:
            return None
        tick = int((time.monotonic() - self._startup_ready_at) / TV_FRAME_SECONDS)
        return tick if tick < TV_SWITCH_OFF_TICKS else None

    def _refresh_keybar(self, keybar_widget: ChromeStatic, *, cols: int | None = None) -> None:
        keybar_text = self._render_keybar(cols=cols)
        keybar_key = _text_cache_key(keybar_text)
        if keybar_key != self._last_keybar_key:
            self._last_keybar_key = keybar_key
            keybar_widget.update(keybar_text, layout=False)

    def _count_transcript_items(self) -> int:
        return sum(len(turn.items) for turn in self.store.turns)

    def notify_migration_toast(self, key: str, message: str) -> None:
        """Show a one-time-per-session migration toast for a moved keybinding."""
        if key in self._migration_toasts_shown:
            return
        self._migration_toasts_shown.add(key)
        self.set_toast(message, duration_s=2.5)

    def _set_ctrl_x_pending(self, active: bool) -> None:
        if self._ctrl_x_pending == active:
            return
        self._ctrl_x_pending = active
        if self._ui_mounted:
            with suppress(NoMatches, Exception):
                self.query_one("#live-composer", LiveComposer).set_ctrl_x_pending(active)
            self._refresh_header_and_phase()

    def _render_nav_keybar(self, *, cols: int) -> Text | None:
        if not self._ui_mounted or self._open_sheet() is not None:
            return None
        focused = self.focused
        if not isinstance(focused, _EXPANDABLE_WIDGET_TYPES):
            return None
        # Reuse the card list position and disclosure hints across animation ticks.
        cached = self._nav_bar_cache
        if cached is not None and cached[0] is focused and cached[1] == cols:
            return cached[2]
        expandables = self._list_expandable_widgets()
        if not expandables or focused not in expandables:
            return None
        idx = expandables.index(focused) + 1
        total = len(expandables)
        from fast_agent.ui.live.styles import ASCII_GLYPHS, resolve_glyph_set

        ascii_mode = resolve_glyph_set() is ASCII_GLYPHS
        sep = " . " if ascii_mode else " · "
        enter = "enter" if ascii_mode else "⏎"
        position = f"NAV {idx}/{total}"
        action, stdout, copies = _nav_actions(focused)
        toggle = f"{enter} {action}" if action else ""
        hints = [position]
        if toggle:
            hints.append(toggle)
        if stdout:
            hints.append(f"{stdout} stdout")
        if copies:
            hints.append("copy: " + "  ".join(copies))
        base = sep.join(hints)
        if len(base) > cols:
            # Compact the copy group first; drop the counter before dropping commands.
            sep = "  "
            local = sep.join(filter(None, (toggle, stdout, " ".join(copies))))
            if len(position) + len(sep) + len(local) > cols:
                position = "NAV"
            base = position + sep + local
            if len(base) > cols:
                base = position
                for hint in (toggle, stdout, *copies):
                    if hint and len(base) + len(sep) + len(hint) <= cols:
                        base += sep + hint
        move = "up/dn navigate" if ascii_mode else "↑↓ navigate"
        for suffix in (f"{move}{sep}esc back", "esc back", "esc"):
            if len(base) + len(sep) + len(suffix) <= cols:
                base += sep + suffix
                break
        bar = Text(base, style=resolve_style("structure"))
        self._nav_bar_cache = (focused, cols, bar)
        return bar

    def _render_keybar(self, *, cols: int | None = None) -> Text:
        if cols is None:
            inner_w = 0
            if self._ui_mounted:
                with suppress(NoMatches):
                    inner_w = self.query_one("#keybar", ChromeStatic).content_region.width
            cols = max(24, inner_w or (self.size.width if self.size.width > 4 else 80))
        if self._ctrl_x_pending:
            from fast_agent.ui.live.styles import ASCII_GLYPHS, resolve_glyph_set

            ascii_mode = resolve_glyph_set() is ASCII_GLYPHS
            strip = format_ctrl_x_strip(
                max_cols=cols,
                plugin_items=extract_ctrl_x_plugin_items(self._plugin_keymap),
                ascii_mode=ascii_mode,
            )
            return Text(strip, style=resolve_style("structure"))
        if self._startup_failed:
            from fast_agent.ui.live.styles import ASCII_GLYPHS, resolve_glyph_set

            ascii_mode = resolve_glyph_set() is ASCII_GLYPHS
            sep = " . " if ascii_mode else " · "
            hint = "up edit queue" if ascii_mode else "↑ edit queue"
            out = Text("Startup failed", style=resolve_style("state.fail"))
            out.append(
                sep + (self._toast_text or f"{hint}{sep}ctrl+c twice to exit"),
                style=resolve_style("structure"),
            )
            out.truncate(cols)
            return out
        if self._connecting and self.store.active_elicitation is None:
            return render_startup_status_bar(
                self.store.world,
                cols=cols,
                elapsed=time.monotonic() - self._startup_started_at,
                status=self._startup_status,
                toast=self._toast_text or None,
            )
        if not self._toast_text:
            nav_bar = self._render_nav_keybar(cols=cols)
            if nav_bar is not None:
                return nav_bar
        has_draft = False
        with suppress(Exception):
            has_draft = bool(self.query_one("#live-composer", LiveComposer).text)
        show_startup = not self.store.turns and not has_draft and not self.shortcuts_open
        return render_status_bar(
            self.store.world,
            cols=cols,
            turn=self.store.active_turn,
            tick=self._tick,
            active_elicitation=self.store.active_elicitation,
            multiline=self.multiline_mode,
            disclosure=self.disclosure,
            toast=self._toast_text or None,
            show_startup_hints=show_startup,
            startup_exit_tick=self._startup_exit_tick(),
            view_mode="fullscreen",
            scrolled_up=not self._sticky_bottom,
        )

    @property
    def is_turn_active(self) -> bool:
        return (
            self._turn_owner.is_busy
            or self._initial_adopted_turn_task is not None
            or self._initial_prompt is not None
            or self.store.active_turn is not None
        )

    def on_text_selected(self, _event: events.TextSelected) -> None:
        selected = self.screen.get_selected_text()
        if not selected:
            return
        cleaned = strip_copy_chrome(selected)
        if not cleaned:
            return
        ok = copy_text_pure(cleaned, try_system_clipboard=False)
        if ok:
            self.last_copied_text = cleaned
            line_count = len(cleaned.splitlines())
            word = "line" if line_count == 1 else "lines"
            self.set_toast(f"copied {line_count} {word}")

    def on_copy_artifact_requested(self, event: CopyArtifactRequested) -> None:
        self._copy_artifact(event.artifact)

    def _write_copy_fallback_file(self, text: str) -> Path | None:
        try:
            target = Path(tempfile.gettempdir()) / f"fast-agent-copy-{uuid.uuid4().hex[:8]}.txt"
            target.write_text(text, encoding="utf-8")
            return target
        except Exception:
            return None

    def _copy_artifact(self, artifact: CopyArtifact) -> None:
        cleaned = strip_copy_chrome(artifact.content)
        if not cleaned:
            self.set_toast("nothing to copy")
            return
        ok = copy_text_pure(cleaned)
        self.last_copied_text = cleaned
        line_count = len(cleaned.splitlines())
        word = "line" if line_count == 1 else "lines"
        if ok:
            self.set_toast(f"copied {artifact.label} ({line_count} {word})")
            return
        fallback = self._write_copy_fallback_file(cleaned)
        if fallback is not None:
            self.set_toast(f"saved {artifact.label} to {fallback}")
        else:
            self.set_toast(f"copy failed for {artifact.label}")

    def _submit_text_direct(self, raw_text: str) -> None:
        text = raw_text.strip()
        if not text:
            return
        for mentioned_path in extract_mentioned_paths(text):
            self.completion_adapter.record_mentioned(mentioned_path)
        leading_file = is_leading_file_mention(
            text,
            known_agents=self.available_agents,
            cwd=self.completion_adapter.path_index.cwd,
        )
        if self._is_startup_blocked():
            self._enqueue_or_run(text)
            if self._connecting and (
                text.startswith(("/", "!", "@"))
                or (text.startswith("#") and not text.startswith("###") and not leading_file)
            ):
                cmd_head = text.split(None, 1)[0]
                self.set_toast(f"queued {cmd_head} · runs after startup · ↑ edit")
            return
        if self.is_turn_active:
            from fast_agent.ui.live.slash_policy import classify_live_slash_input

            policy = classify_live_slash_input(text, is_turn_active=True)
            if policy == "IMMEDIATE":
                self.run_worker(self._handle_slash_command(text), exclusive=False)
                return
            self._enqueue_or_run(text)
            if text.startswith(("/", "!", "@")) or (
                text.startswith("#") and not text.startswith("###") and not leading_file
            ):
                cmd_head = text.split(None, 1)[0]
                self.set_toast(f"queued {cmd_head} · runs after turn · ↑ edit")
            return
        self._enqueue_or_run(text)

    @property
    def _attachment_check_task(self) -> asyncio.Task[None] | None:
        return self._host_services.attachments.task

    def _get_mounted_composer_text(self) -> str:
        comp = self._w_composer
        if comp is not None:
            return comp.expanded_text
        return self.query_one("#live-composer", LiveComposer).expanded_text

    def _clear_draft_attachments_state(self, *, refresh: bool = False) -> None:
        self._host_services.attachments.clear(notify_change=refresh)

    def _apply_draft_attachment_summary(
        self,
        key: tuple[str, str | None, str],
        summary: Any,
    ) -> None:
        if self._host_services.attachments.apply_summary(key, summary) and self._ui_mounted:
            self._refresh_header_and_phase()

    def _schedule_draft_attachment_check(self, text: str, *, debounce_s: float = 0.15) -> None:
        self._host_services.attachments.schedule(
            text,
            cwd=self.completion_adapter.path_index.cwd,
            debounce_s=debounce_s,
            clear_notify=True,
        )

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id == "composer-input":
            self._schedule_draft_attachment_check(self._get_mounted_composer_text())

    def on_live_composer_submitted(self, event: LiveComposer.Submitted) -> None:
        self._clear_draft_attachments_state(refresh=False)
        self._submit_text_direct(event.text)

    def handle_hc_paste(self, raw_text: str) -> None:
        """Intercept `<hc>` peer/notice paste and swallow the trailing CR sent ~200ms later."""
        self._suppress_hc_enter_until = time.monotonic() + 1.0
        self._enqueue_or_run(raw_text)

    def consume_suppressed_hc_enter(self) -> bool:
        """Return True (and clear window) if an Enter event is the trailing CR of an `<hc>` paste."""
        if time.monotonic() <= self._suppress_hc_enter_until:
            self._suppress_hc_enter_until = 0.0
            return True
        return False

    def on_live_composer_hc_pasted(self, event: LiveComposer.HcPasted) -> None:
        self.handle_hc_paste(event.raw_text)

    def on_paste(self, event: events.Paste) -> None:
        if is_hc_message(event.text):
            self._last_composer_input_at = 0.0
            event.prevent_default()
            event.stop()
            self.handle_hc_paste(event.text)
            return
        if self._open_sheet() is None and event.text:
            composer = self.query_one("#live-composer", LiveComposer)
            inp = composer.query_one("#composer-input", _ComposerTextArea)
            if self.focused is not inp:
                inp.focus()
                if not inp.handle_pasted_text(event.text):
                    composer.mark_paste_in_progress()
                    inp.replace(event.text, *inp.selection, maintain_selection_offset=False)
                event.stop()

    # -- LiveFrontendView public hooks ---------------------------------------

    def set_buffer(self, text: str) -> None:
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self.set_buffer, text)
            return
        if not self._ui_mounted:
            return
        comp = self.query_one("#live-composer", LiveComposer)
        comp.set_text(text)
        comp.focus_input()

    def get_buffer(self) -> str:
        if not self._in_app_context() and self._app_context is not None:
            return self._run_in_app_context(self.get_buffer)
        if not self._ui_mounted:
            return ""
        return self.query_one("#live-composer", LiveComposer).expanded_text

    def get_caret(self) -> int:
        if not self._in_app_context() and self._app_context is not None:
            return self._run_in_app_context(self.get_caret)
        if not self._ui_mounted:
            return 0
        return self.query_one("#live-composer", LiveComposer).expand_draft_with_cursor()[1]

    def set_buffer_with_caret(self, text: str, caret: int | None = None) -> None:
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self.set_buffer_with_caret, text, caret)
            return
        if not self._ui_mounted:
            return
        comp = self.query_one("#live-composer", LiveComposer)
        comp.apply_external_edit(text, caret)
        comp.focus_input()

    def set_agents(
        self,
        agents: Sequence[str],
        *,
        current_agent: str | None = None,
        cwd: Path | None = None,
    ) -> None:
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self.set_agents, agents, current_agent=current_agent, cwd=cwd)
            return
        self.available_agents = list(agents)
        if current_agent is not None:
            self.current_agent = current_agent
            self.command_io.agent_name = current_agent
        self.completion_adapter.update_context(
            agents=self.available_agents,
            current_agent=self.current_agent,
            cwd=cwd,
        )
        if self._ui_mounted:
            with suppress(Exception):
                self.query_one("#live-composer", LiveComposer).set_agents(
                    self.available_agents,
                    cwd=cwd,
                )

    def set_image_paste_enabled(self, enabled: bool) -> None:
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self.set_image_paste_enabled, enabled)
            return
        if not self._ui_mounted:
            return
        with suppress(Exception):
            self.query_one("#live-composer", LiveComposer).set_image_paste_enabled(enabled)

    def set_disclosure(self, disclosure: DisclosureLevel) -> None:
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self.set_disclosure, disclosure)
            return
        self.disclosure = disclosure
        self.set_toast(view_mode_toast(disclosure))
        self.sync_from_store()

    def copy_latest_artifact(self) -> None:
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self.copy_latest_artifact)
            return
        if len(self.store.copyable_artifacts()) > 1:
            self.action_open_copy_picker()
            return
        self.action_copy_latest()

    def toggle_inspector(self) -> None:
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self.toggle_inspector)
            return
        self._apply_inspector_layout()
        self.sync_from_store()

    def cancel_active_turn(self) -> bool:
        if not self._in_app_context() and self._app_context is not None:
            return self._run_in_app_context(self.cancel_active_turn)
        return self._cancel_active_turn()

    def request_exit(self) -> None:
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self.request_exit)
            return
        self._request_exit("command_exit")

    def _make_wake_queued_message(self, payload: Any) -> QueuedInputMessage:
        return make_wake_queued_input(f"q-{uuid.uuid4().hex[:8]}", payload)

    def dispatch_wake_payload(self, payload: Any) -> None:
        """Start (or queue) a background-wake turn synchronously inside the app's context."""
        if self._stopping:
            return
        if not self._can_start_turn():
            self.controller.enqueue_input(self._make_wake_queued_message(payload), notify=False)
            return
        if not self._in_app_context():
            assert self._app_context is not None
            self._app_context.copy().run(self.dispatch_wake_payload, payload)
            return
        self._start_wake_turn(payload)

    def _start_wake_turn(self, payload: Any) -> None:
        if not self._can_start_turn():
            return
        if self.is_turn_active:
            self.controller.enqueue_input(self._make_wake_queued_message(payload))
            return
        self._request_bottom_scroll()
        self._turn_owner.start(payload)

    def _enqueue_or_run(self, raw_text: str) -> None:
        if self._stopping:
            return
        source, sender = _classify_queued_input(raw_text)
        if not self._can_start_turn():
            notify = self._ui_mounted and self._is_startup_blocked()
            self.controller.enqueue_input(
                QueuedInputMessage(
                    queue_id=f"q-{uuid.uuid4().hex[:8]}",
                    source=source,
                    sender=sender,
                    text=raw_text,
                    new_turn_only=self._connecting,
                ),
                notify=notify,
            )
            return
        if not self._in_app_context():
            assert self._app_context is not None
            self._app_context.copy().run(self._enqueue_or_run, raw_text)
            return
        self.store.startup_dismissed = True
        self._sync_startup_screen()
        if self.is_turn_active:
            self.controller.enqueue_input(
                QueuedInputMessage(
                    queue_id=f"q-{uuid.uuid4().hex[:8]}",
                    source=source,
                    sender=sender,
                    text=raw_text,
                )
            )
            return
        self._request_bottom_scroll()
        self._turn_owner.start(raw_text)

    def _start_turn_task(self, raw_input: Any) -> None:
        if not self._can_start_turn():
            return
        if not self._in_app_context():
            assert self._app_context is not None
            self._app_context.copy().run(self._start_turn_task, raw_input)
            return
        self._turn_owner.start(raw_input)

    def _pop_next_queued_input(self) -> Any:
        return self.controller.pop_next_queued_input()

    def set_active_agent(self, agent_name: str) -> None:
        self.current_agent = agent_name
        self.command_io.agent_name = agent_name
        self.controller.set_active_agent(agent_name, command_io=self.command_io)
        self._sync_composer_image_paste()

    def _sync_composer_image_paste(self) -> None:
        if not self.is_running:
            return
        self.set_image_paste_enabled(
            supports_live_image_paste(self.prompt_provider, self.current_agent)
        )

    async def _handle_slash_command(self, raw_line: str) -> None:
        if self._startup_failed:
            return
        if self._connecting:
            self._enqueue_or_run(raw_line)
            return
        self.controller.current_agent = self.current_agent
        self.controller.available_agents = list(self.available_agents)
        outcome, forwarded = await self.controller.dispatch_slash(
            raw_line,
            mode="fullscreen",
            command_io=self.command_io,
            is_turn_active=self.is_turn_active,
            is_turn_active_fn=lambda: self.is_turn_active,
        )
        self.current_agent = self.controller.current_agent
        self.available_agents = list(self.controller.available_agents)
        if outcome.requeue_text:
            self._enqueue_or_run(outcome.requeue_text)
        elif not outcome.handled and forwarded is None:
            self._enqueue_or_run(raw_line)
        elif forwarded is not None:
            self._enqueue_or_run(forwarded)

    async def _execute_single_turn(self, raw_input: Any) -> None:
        self._report_prompt_mark("C")
        exit_code = 0
        try:
            self.controller.current_agent = self.current_agent
            self.controller.available_agents = list(self.available_agents)
            exit_code = await self.controller.execute_turn(
                raw_input,
                mode="fullscreen",
                command_io=self.command_io,
                cancel_uncancels_task=True,
                is_turn_active=False,
            )
            self.current_agent = self.controller.current_agent
            self.available_agents = list(self.controller.available_agents)
        except asyncio.CancelledError:
            exit_code = 130
            raise
        except Exception:
            exit_code = 1
            raise
        finally:
            if not self._switching_mode:
                self._report_prompt_mark(f"D;{exit_code}")
            if not self._stopping:
                self._sync_scheduler.flush_if_dirty()

    def set_plugin_keymap(self, keymap: PluginKeymap) -> None:
        if not self._in_app_context() and self._app_context is not None:
            self._run_in_app_context(self.set_plugin_keymap, keymap)
            return
        self._plugin_keymap = keymap
        self._cancel_pending_chord()
        self._chord_matcher = ChordMatcher(keymap) if keymap.bindings else None

    def copy_text(self, text: str) -> bool:
        if not self._in_app_context() and self._app_context is not None:
            return self._run_in_app_context(self.copy_text, text)
        self.last_copied_text = text
        return self._host_services.copy_text(text)

    async def edit_text_externally(
        self,
        text: str,
        cursor: int | None = None,
    ) -> tuple[str, int] | None:
        """Suspend Textual and open ``$EDITOR`` on ``text`` for an open sheet."""
        if not self._in_app_context() and self._app_context is not None:
            return await self._await_in_app_context(
                lambda: self.edit_text_externally(text, cursor=cursor)
            )
        from fast_agent.ui.prompt.editor import (
            edit_in_external_editor_async,
            edit_text_in_editor,
        )

        eff_cursor = len(text) if cursor is None else max(0, min(cursor, len(text)))
        driver = getattr(self, "_driver", None)
        can_suspend = (
            not self.is_headless
            and not self._stopping
            and driver is not None
            and bool(getattr(driver, "can_suspend", False))
            and not getattr(driver, "_hung_up", False)
        )
        use_async_editor = (
            self._editor_fn is None and edit_text_in_editor is _REAL_EDIT_TEXT_IN_EDITOR
        )
        if not can_suspend and use_async_editor:
            return None

        async def _run_editor() -> Any:
            if use_async_editor:
                return await edit_in_external_editor_async(text, cursor=eff_cursor)
            editor_callable = self._editor_fn or edit_text_in_editor
            return await invoke_editor_callable(
                editor_callable, text, cursor=eff_cursor, pass_cursor=True
            )

        outcome: Any = None
        err_msg: str | None = None
        if can_suspend:
            self._suspended_for_shell = True
            self._exit_tty_control_writer()
            reraise_exc: BaseException | None = None
            try:
                with self.suspend():
                    try:
                        outcome = await _run_editor()
                    except Exception as exc:
                        err_msg = f"editor error: {exc}"
                    except BaseException as exc:
                        reraise_exc = exc
            except Exception as exc:
                err_msg = f"editor error: {exc}"
            finally:
                self._suspended_for_shell = False
                if not self._stopping and self.is_running:
                    self._enter_tty_control_writer()
                    self.sync_from_store()
                    self._clear_and_repaint_alt_screen()
            if reraise_exc is not None:
                raise reraise_exc
        else:
            try:
                outcome = await _run_editor()
            except Exception as exc:
                err_msg = f"editor error: {exc}"

        if err_msg is not None:
            self.set_toast(err_msg)
            return None
        return normalize_editor_outcome(outcome)

    async def request_elicitation(
        self,
        request: ElicitationSheetRequest,
    ) -> ElicitationResponsePayload:
        """Mount the unified ``ElicitationInteractiveSheet`` and await its resolved payload."""
        if not self._in_app_context() and self._app_context is not None:
            return await self._await_in_app_context(lambda: self.request_elicitation(request))
        prev_phase, prev_detail = self.reducer.begin_elicitation(request)
        try:
            sheet = ElicitationInteractiveSheet(
                request,
                copy_fn=self.copy_text,
                edit_fn=self.edit_text_externally,
            )
            payload = await self.run_sheet(sheet, kind="blocking")
            return payload or ElicitationResponsePayload(action="cancel", data=None)
        finally:
            if self.store.active_elicitation is request:
                self.reducer.end_elicitation(restore_phase=prev_phase, restore_detail=prev_detail)
            if not self._stopping:
                self._sync_scheduler.flush_if_dirty()

    async def run_sheet(
        self,
        sheet: InteractiveSheet[Any],
        *,
        on_receipt: Callable[[str], None] | None = None,
        kind: Literal["user", "blocking"] = "user",
    ) -> Any:
        """Mount a docked ``WorkbenchSheetWidget`` replacing the composer dock while open.

        ``kind="user"`` replaces any other user picker; ``kind="blocking"`` stacks on top
        of any open user picker so the picker resumes intact when the blocking sheet closes.
        """
        if not self._in_app_context() and self._app_context is not None:
            return await self._await_in_app_context(
                lambda: self.run_sheet(sheet, on_receipt=on_receipt, kind=kind)
            )
        self._cancel_pending_chord()

        arm_delay_s = (
            0.4
            if kind == "blocking"
            and self._last_composer_input_at > 0.0
            and (time.monotonic() - self._last_composer_input_at) < 0.45
            else 0.0
        )

        widget_ref: list[WorkbenchSheetWidget | None] = [None]

        def _set_composer_dock_visible(visible: bool) -> None:
            if not self._ui_mounted:
                return
            for sel in ("#live-composer", "#keybar"):
                with suppress(NoMatches):
                    self.query_one(sel).display = visible

        def _default_receipt(msg: str) -> None:
            if self.reducer is not None:
                self.reducer.add_notice("info", msg)

        def _on_redraw() -> None:
            w = widget_ref[0]
            if w is not None and w.is_mounted and not self._stopping:
                with suppress(NoMatches):
                    w.refresh_sheet()

        def _other_open_sheets(exclude: WorkbenchSheetWidget | None) -> list[WorkbenchSheetWidget]:
            return [
                s
                for s in self._active_sheets
                if s is not exclude and s.is_mounted and not s.host.closed
            ]

        def _restore_top_or_composer(exclude: WorkbenchSheetWidget | None) -> None:
            others = _other_open_sheets(exclude)
            if others:
                for buried in others[:-1]:
                    buried.display = False
                top = others[-1]
                top.display = True
                top.focus()
                top.refresh_sheet()
            else:
                _set_composer_dock_visible(True)
                self._refocus_composer()

        def _on_finish(_res: Any) -> None:
            w = widget_ref[0]
            if w is not None:
                self._unregister_sheet(w)
                # mount() attaches synchronously. Cancellation can close the
                # host before the Mount event has run; still prune the sheet.
                if w.is_attached:
                    w.remove()
            if not self._stopping:
                _restore_top_or_composer(w)

        host: SheetHost[Any] = SheetHost(
            sheet,
            on_redraw=_on_redraw,
            on_receipt=on_receipt or _default_receipt,
            on_finish=_on_finish,
            arm_delay_s=arm_delay_s,
        )
        widget = WorkbenchSheetWidget(host)
        widget_ref[0] = widget
        self._sheet_kinds[widget] = kind

        try:
            is_buried = False
            if kind == "user":
                for existing in list(self._active_sheets):
                    if self._sheet_kinds.get(existing, "user") == "user":
                        existing.host.finish(None)
                        # Directly mounted sheets may not have our finish callback.
                        if existing in self._active_sheets:
                            self._unregister_sheet(existing)
                            if existing.is_attached:
                                existing.remove()
                first_blocking_idx = next(
                    (
                        i
                        for i, s in enumerate(self._active_sheets)
                        if self._sheet_kinds.get(s, "user") == "blocking"
                    ),
                    None,
                )
                if first_blocking_idx is not None:
                    self._active_sheets.insert(first_blocking_idx, widget)
                    widget.display = False
                    is_buried = True
                else:
                    self._active_sheets.append(widget)
            else:
                for existing in list(self._active_sheets):
                    if existing.is_mounted:
                        existing.display = False
                self._active_sheets.append(widget)

            _set_composer_dock_visible(False)
            await self.mount(widget)
            if not is_buried and self._active_sheets and self._active_sheets[-1] is widget:
                for existing in self._active_sheets[:-1]:
                    if existing.is_mounted:
                        existing.display = False
                widget.display = True
                widget.focus()
            else:
                widget.display = False
                top = self._open_sheet()
                if top is not None and top is not widget:
                    top.display = True
                    top.focus()
            self._sync_scheduler.flush_if_dirty()
            return await host.future
        finally:
            host.finish(None)
            self._unregister_sheet(widget)
            if not self._stopping:
                _restore_top_or_composer(widget)
                self._sync_scheduler.flush_if_dirty()

    async def _prompt_text_sheet(
        self,
        prompt: str,
        default: str | None,
        allow_empty: bool,
    ) -> str | None:
        return await self.run_sheet(TextSheet(prompt, default=default, allow_empty=allow_empty))

    async def _prompt_selection_sheet(
        self,
        prompt: str,
        options: Sequence[str],
        allow_cancel: bool,
        default: str | None,
    ) -> str | None:
        if not options:
            return None
        return await self.run_sheet(
            make_selection_sheet(
                prompt,
                options,
                allow_cancel=allow_cancel,
                default=default,
            )
        )

    def _transcript_nav_active(self) -> bool:
        return self._open_sheet() is None and isinstance(self.focused, _EXPANDABLE_WIDGET_TYPES)

    def _on_nav_layout(self) -> None:
        # Card toggles consume their own key/click events without changing focus.
        self._nav_bar_cache = None
        self._sync_nav_lowlight()
        if self._ui_mounted and self._w_keybar is not None and self._transcript_nav_active():
            self._refresh_keybar(self._w_keybar)

    def _sync_nav_lowlight(self) -> None:
        dimmed: set[Widget] = set()
        if self._ui_mounted and self._transcript_nav_active():
            scroll = self.query_one("#transcript-scroll", _TranscriptScroll)
            dimmed = scroll.nav_items_in_view()
            if self.focused is not None:
                dimmed.discard(self.focused)
                if isinstance(self.focused, _SANDBOX_BRANCH_TYPES) and isinstance(
                    self.focused.parent, SandboxCellWidget
                ):
                    dimmed.discard(self.focused.parent)

        for widget in self._nav_dimmed - dimmed:
            widget.remove_class("nav-dimmed")
        for widget in dimmed - self._nav_dimmed:
            widget.add_class("nav-dimmed")
        self._nav_dimmed = dimmed

    def _sync_composer_nav_visuals(self) -> None:
        if not self._ui_mounted:
            return
        with suppress(NoMatches, Exception):
            composer = self.query_one("#live-composer", LiveComposer)
            composer.set_transcript_navigation_active(self._transcript_nav_active())
        self._sync_nav_lowlight()
        self._refresh_header_and_phase()

    def on_descendant_focus(self, _event: events.DescendantFocus) -> None:
        # Opening a long source list or result should reveal its start, not its end.
        if self._sticky_bottom and isinstance(
            self.focused, (SourcesWidget, SandboxCellWidget, *_SANDBOX_BRANCH_TYPES, ToolRowWidget)
        ):
            self._was_sticky_before_nav = True
            self._release_sticky_bottom()
        sheet = self._open_sheet()
        if sheet is not None:
            focused = self.focused
            if focused is None or sheet not in focused.ancestors_with_self:
                sheet.focus()
        self._sync_composer_nav_visuals()

    def on_descendant_blur(self, _event: events.DescendantBlur) -> None:
        self._sync_composer_nav_visuals()

    def on_click(self, event: events.Click) -> None:
        if event.button != 1 or self.shortcuts_open or self._open_sheet() is not None:
            return
        target = event.widget
        if target is None or target.id == "composer-input":
            return  # Let the editor position the caret and handle selection normally.
        if target.id in ("keybar", "queued-bar", "phase-ribbon") or any(
            isinstance(widget, LiveComposer) for widget in target.ancestors_with_self
        ):
            self._return_from_nav_to_composer()
            event.stop()

    def _refocus_composer(self) -> None:
        if self._ui_mounted and not self._stopping:
            with suppress(NoMatches):
                self.query_one("#live-composer", LiveComposer).focus_input()
                self._sync_composer_nav_visuals()

    def _register_sheet(self, sheet: WorkbenchSheetWidget) -> None:
        if self._ctrl_x_pending:
            self._set_ctrl_x_pending(False)
        if sheet not in self._active_sheets:
            self._active_sheets.append(sheet)

    def _unregister_sheet(self, sheet: WorkbenchSheetWidget) -> None:
        if sheet in self._active_sheets:
            self._active_sheets = [s for s in self._active_sheets if s is not sheet]
        self._sheet_kinds.pop(sheet, None)

    def mount(
        self,
        *widgets: Widget,
        before: int | str | Widget | None = None,
        after: int | str | Widget | None = None,
    ) -> AwaitMount:
        for w in widgets:
            if isinstance(w, WorkbenchSheetWidget):
                self._register_sheet(w)
        return super().mount(*widgets, before=before, after=after)

    def _open_sheet(self) -> WorkbenchSheetWidget | None:
        for sheet in reversed(self._active_sheets):
            if sheet.is_mounted and not sheet.host.closed:
                return sheet
        return None

    def _offer_to_sheet(self, key_name: str) -> bool:
        sheet = self._open_sheet()
        if sheet is None:
            return False
        consumed = sheet.host.handle_event(KeyEvent(key_name))
        if sheet.is_mounted:
            sheet.refresh_sheet()
        return consumed

    def on_key(self, event: events.Key) -> None:
        if event.key == "enter" and self.consume_suppressed_hc_enter():
            event.prevent_default()
            event.stop()
            return
        sheet = self._open_sheet()
        if sheet is not None:
            focused = self.focused
            if focused is None or sheet not in focused.ancestors_with_self:
                sheet.focus()
                from fast_agent.ui.live.sheets import textual_key_to_input_event

                ev = textual_key_to_input_event(event)
                if ev is not None:
                    event.prevent_default()
                    event.stop()
                    sheet.host.handle_event(ev)
                    return
        if event.key in ("shift+up", "shift+down") and self._transcript_nav_active():
            event.prevent_default()
            event.stop()
            if event.key == "shift+up":
                self.action_step_expandable(-1)
            else:
                self._return_from_nav_to_composer()
            return
        if (
            event.key == "shift+tab"
            and self._open_sheet() is None
            and not isinstance(self.focused, _EXPANDABLE_WIDGET_TYPES)
        ):
            event.prevent_default()
            event.stop()
            self.action_cycle_service_tier()
            return
        if self._open_sheet() is None and event.key == "tab" and self.focused is None:
            event.prevent_default()
            event.stop()
            self.action_focus_or_toggle_latest()
            return
        if self.store.inspector_open and self.focused is None:
            inspector = self.query_one("#inspector-panel", InspectorPanel)
            if inspector.select_tab_key(event.key):
                inspector.focus()
                event.prevent_default()
                event.stop()
                return
        # Type-anywhere auto-focus: never swallow typing when #transcript-scroll or Screen holds focus!
        if self._open_sheet() is None:
            composer = self.query_one("#live-composer", LiveComposer)
            inp = composer.query_one("#composer-input", TextArea)
            focused = self.focused
            # Responses consume copy and movement in their own key handler.
            # Unhandled printable keys (including card shortcuts) are typing.
            is_expandable_focus = isinstance(focused, _EXPANDABLE_WIDGET_TYPES) and not isinstance(
                focused, AssistantProseWidget
            )
            is_expandable_hotkey = is_expandable_focus and event.key in (
                "enter",
                "space",
                "c",
                "s",
                "o",
                "r",
                "up",
                "down",
                "left",
                "right",
                "h",
                "j",
                "k",
                "l",
                "tab",
                "shift+tab",
                "home",
                "end",
            )
            if focused is not inp and not is_expandable_hotkey:
                if (event.character == "?" or event.key == "question_mark") and not composer.text:
                    event.prevent_default()
                    event.stop()
                    self.action_toggle_shortcuts()
                    return
                if event.is_printable and event.character:
                    if self.shortcuts_open:
                        self.close_shortcuts()
                    event.prevent_default()
                    event.stop()
                    inp.focus()
                    inp.replace(event.character, *inp.selection, maintain_selection_offset=False)
                    return
                if event.key == "backspace":
                    event.prevent_default()
                    event.stop()
                    inp.focus()
                    inp.action_delete_left()
                    return

    def action_toggle_shortcuts(self) -> None:
        if self._open_sheet() is not None:
            return
        self.shortcuts_open = not self.shortcuts_open
        self._refresh_header_and_phase()

    def close_shortcuts(self) -> None:
        if not self.shortcuts_open:
            return
        self.shortcuts_open = False
        self._refresh_header_and_phase()

    def action_toggle_inspector(self) -> None:
        is_open = self.reducer.toggle_inspector(notify=False)
        inspector = self.query_one("#inspector-panel", InspectorPanel)
        inspector.display = is_open
        self._apply_inspector_layout()
        if is_open:
            inspector.refresh_view()
            inspector.focus()
        else:
            self._refocus_composer()
        self.store.notify()
        self._sync_scheduler.flush_if_dirty()

    def action_copy_latest(self) -> None:
        if self._offer_to_sheet("ctrl_y"):
            return
        artifacts = self.store.copyable_artifacts()
        if not artifacts:
            self.set_toast("nothing to copy")
            return
        self._copy_artifact(artifacts[-1])

    def action_open_copy_picker(self) -> None:
        if self._open_sheet() is not None:
            return
        artifacts = self.store.copyable_artifacts()
        if not artifacts:
            self.set_toast("nothing to copy")
            return

        async def _pick_and_copy() -> None:
            artifact = await self.run_sheet(make_copy_picker_sheet(artifacts))
            if artifact is not None:
                self._copy_artifact(artifact)

        asyncio.create_task(_pick_and_copy())

    def pop_last_user_queued_input(self) -> str | None:
        if not self.store.queued_inputs:
            return None
        popped = pop_last_user_queued_input(self.store.queued_inputs, self.reducer)
        if popped is not None:
            if self._ui_mounted:
                with suppress(NoMatches):
                    bar = self.query_one("#queued-bar", QueuedInputBar)
                    bar.update_queue(
                        self.store.queue_rail_items, detail=self.disclosure == "detail"
                    )
            self.store.notify()
        return popped

    def _collected_history(self) -> list[str]:
        composer_history: list[str] = []
        if self._ui_mounted:
            with suppress(NoMatches):
                composer_history = self.query_one("#live-composer", LiveComposer).get_history()
        return collect_prompt_history(composer_history, self.store)

    def action_insert_model(self) -> None:
        if self._open_sheet() is not None:
            return
        self.run_worker(self._run_insert_model(), group="insert_model", exclusive=True)

    async def _run_insert_model(self) -> None:
        comp = self.query_one("#live-composer", LiveComposer)
        comp.dismiss_completion_menu()
        edit = await self._host_services.pick_model(
            self.run_sheet,
            lambda: comp.text[: comp.get_caret()],
            activate_provider_fn=self.command_io.activate_model_provider,
            is_turn_active=lambda: self.is_turn_active,
        )
        if edit and self._ui_mounted:
            start, text = edit
            comp.insert_token_at_cursor(text, replace_from=start)
            comp.focus_input()

    def action_find_file(self) -> None:
        if self._open_sheet() is not None:
            return
        self.run_worker(self._run_find_file_sheet(), exclusive=False)

    async def _run_find_file_sheet(self) -> None:
        path_index = self.completion_adapter.path_index
        sheet = FindFileSheet(path_index)
        refresh_task: asyncio.Task[None] | None = None
        if not path_index.loaded or getattr(path_index, "dirty", False):

            async def _refresh_in_bg() -> None:
                await path_index.refresh_async()
                w = self._open_sheet()
                if (
                    isinstance(w, WorkbenchSheetWidget)
                    and w.host.sheet is sheet
                    and w.is_mounted
                    and not w.host.closed
                ):
                    refresh_fn = getattr(sheet, "refresh_results", None)
                    if callable(refresh_fn):
                        refresh_fn()
                    with suppress(NoMatches):
                        w.refresh_sheet()

            refresh_task = asyncio.create_task(_refresh_in_bg())
        try:
            result = await self.run_sheet(sheet)
        finally:
            if refresh_task is not None and not refresh_task.done():
                refresh_task.cancel()
        if isinstance(result, FindFileResult) and self._ui_mounted:
            with suppress(NoMatches):
                comp = self.query_one("#live-composer", LiveComposer)
                comp.insert_token_at_cursor(result.token)
                self.completion_adapter.record_mentioned(result.path)
                comp.focus_input()

    def action_stage_tools(self) -> None:
        if self._is_startup_blocked():
            self._notify_startup_blocked()
            return
        if (
            self._open_sheet() is not None
            or self._suspended_for_shell
            or self._tool_staging_in_flight
        ):
            return
        self._tool_staging_in_flight = True
        self.run_worker(self._run_tool_staging_sheet(), exclusive=False)

    async def _run_tool_staging_sheet(self) -> None:
        try:
            if not self._ui_mounted:
                return
            try:
                comp = self.query_one("#live-composer", LiveComposer)
            except NoMatches:
                return

            comp.dismiss_completion_menu()
            opened_agent = self.current_agent
            pre_open_draft, pre_open_caret = comp.expand_draft_with_cursor()

            from fast_agent.ui.live.command_io import (
                build_live_tool_capability_sheet,
                format_tool_staging_toast,
                resolve_live_tool_replace_partial,
                tool_sheet_has_disabled_plugin_tools,
                tool_sheet_has_stageable_tools,
            )
            from fast_agent.ui.prompt.attachment_tokens import restage_tool_mentions
            from fast_agent.ui.tool_capabilities import ToolStagingResult

            sheet = await build_live_tool_capability_sheet(
                self.prompt_provider,
                opened_agent,
                store=self.store,
                intent="stage",
                draft=pre_open_draft,
                caret=pre_open_caret,
                is_turn_active=lambda: self.is_turn_active,
            )
            if (
                not self._ui_mounted
                or self._open_sheet() is not None
                or self._suspended_for_shell
                or self.current_agent != opened_agent
            ):
                return

            if sheet is None or not tool_sheet_has_stageable_tools(sheet):
                msg = (
                    "no stageable tools · /tools to enable plugins"
                    if tool_sheet_has_disabled_plugin_tools(sheet)
                    else "no stageable tools on current agent"
                )
                self.set_toast(msg)
                return

            res = await self.run_sheet(sheet)
            if (
                isinstance(res, ToolStagingResult)
                and (res.added or res.removed)
                and self._ui_mounted
                and self.current_agent == opened_agent
            ):
                with suppress(NoMatches):
                    comp = self.query_one("#live-composer", LiveComposer)
                    live_draft, live_caret = comp.expand_draft_with_cursor()
                    replace_partial = resolve_live_tool_replace_partial(
                        sheet,
                        pre_open_draft,
                        live_draft,
                        added=res.added,
                    )
                    new_draft, new_caret = restage_tool_mentions(
                        live_draft,
                        live_caret,
                        added=res.added,
                        removed=res.removed,
                        replace_partial=replace_partial,
                    )
                    comp.apply_external_edit(new_draft, new_caret)
                    comp.focus_input()
                toast = format_tool_staging_toast(res)
                if toast:
                    self.set_toast(toast)
            elif self._ui_mounted:
                with suppress(NoMatches):
                    self.query_one("#live-composer", LiveComposer).focus_input()
        finally:
            self._tool_staging_in_flight = False

    def action_search_history(self) -> None:
        if self._open_sheet() is not None:
            return
        self.run_worker(self._run_history_search_sheet(), exclusive=False)

    async def _run_history_search_sheet(self) -> None:
        initial_query = ""
        if self._ui_mounted:
            with suppress(NoMatches):
                draft = self.query_one("#live-composer", LiveComposer).text
                initial_query = history_initial_query_for_draft(draft)
        history = self._collected_history()
        sel = await self.run_sheet(HistorySearchSheet(history, initial_query=initial_query))
        if isinstance(sel, HistorySelection) and self._ui_mounted:
            with suppress(NoMatches):
                comp = self.query_one("#live-composer", LiveComposer)
                if sel.submit_now:
                    comp.push_history(sel.text)
                    comp.clear_text()
                    self._submit_text_direct(sel.text)
                else:
                    comp.apply_external_edit(sel.text, len(sel.text))
                comp.focus_input()

    def action_open_queue_sheet(self) -> None:
        if self._open_sheet() is not None:
            return
        self.run_worker(self._run_queue_sheet(), exclusive=False)

    async def _run_queue_sheet(self) -> None:
        res = await self.run_sheet(create_queue_sheet(self.store, self.reducer))
        if self._ui_mounted:
            with suppress(NoMatches):
                bar = self.query_one("#queued-bar", QueuedInputBar)
                bar.update_queue(self.store.queue_rail_items, detail=self.disclosure == "detail")
        if isinstance(res, QueueActionResult) and res.action == "edit" and self._ui_mounted:
            with suppress(NoMatches):
                comp = self.query_one("#live-composer", LiveComposer)
                if comp.text.strip():
                    ta = comp.query_one("#composer-input", _ComposerTextArea)
                    end = len(ta.text)
                    ta.replace_draft(end, end, "\n" + res.text)
                else:
                    comp.apply_external_edit(res.text)
                comp.focus_input()

    def action_open_external_editor(self) -> None:
        if self._offer_to_sheet("ctrl_e"):
            return
        if self._open_sheet() is not None or self._suspended_for_shell:
            return
        self.run_worker(self._run_external_editor(), exclusive=False)

    async def _run_external_editor(self) -> None:
        if not self._ui_mounted:
            return
        try:
            comp = self.query_one("#live-composer", LiveComposer)
            ta = comp.query_one("#composer-input", _ComposerTextArea)
        except NoMatches:
            return

        from fast_agent.ui.prompt.editor import edit_text_in_editor

        draft, cursor_offset = comp.expand_draft_with_cursor()
        driver = getattr(self, "_driver", None)
        can_suspend = (
            not self.is_headless
            and not self._stopping
            and driver is not None
            and bool(getattr(driver, "can_suspend", False))
            and not getattr(driver, "_hung_up", False)
        )
        editor_callable = self._editor_fn or edit_text_in_editor
        if (
            not can_suspend
            and self._editor_fn is None
            and edit_text_in_editor is _REAL_EDIT_TEXT_IN_EDITOR
        ):
            ta.action_cursor_line_end()
            return

        outcome: Any = None
        err_msg: str | None = None
        if can_suspend:
            self._suspended_for_shell = True
            self._exit_tty_control_writer()
            reraise_exc: BaseException | None = None
            try:
                with self.suspend():
                    try:
                        outcome = await asyncio.to_thread(
                            editor_callable, draft, cursor=cursor_offset
                        )
                    except Exception as exc:
                        err_msg = f"editor error: {exc}"
                    except BaseException as exc:
                        reraise_exc = exc
            except Exception as exc:
                err_msg = f"editor error: {exc}"
            finally:
                self._suspended_for_shell = False
                if not self._stopping and self.is_running:
                    self._enter_tty_control_writer()
                    self.sync_from_store()
                    self._clear_and_repaint_alt_screen()
            if reraise_exc is not None:
                raise reraise_exc
        else:
            try:
                outcome = await asyncio.to_thread(editor_callable, draft, cursor=cursor_offset)
            except Exception as exc:
                err_msg = f"editor error: {exc}"
            if not self._stopping and self.is_running:
                self.sync_from_store()

        if err_msg is not None:
            self.set_toast(err_msg)
        elif isinstance(outcome, EditorOutcome):
            if outcome.error:
                self.set_toast(outcome.error)
            elif outcome.aborted:
                self.set_toast("edit cancelled · draft unchanged")
            elif outcome.changed:
                if comp.expanded_text == draft:
                    comp.apply_external_edit(outcome.text, outcome.cursor)
                    if outcome.cleared:
                        self.set_toast("draft cleared in editor · Ctrl+Z undo")
                    elif outcome.editor_label:
                        self.set_toast(f"edited in {outcome.editor_label} · Ctrl+Z undo")
                else:
                    comp.push_history(outcome.text)
                    self.set_toast("draft changed while editing · editor result kept in history")
        elif isinstance(outcome, str):
            comp.apply_external_edit(outcome, len(outcome))

        if not self._stopping and self._open_sheet() is None:
            comp.focus_input()

    def action_force_redraw(self) -> None:
        active_turn_id = (
            self.store.active_turn.turn_id if self.store.active_turn is not None else None
        )
        for notice in self.store.pre_turn_notices:
            self._cleared_notice_ids.add(notice.item_id)
        for turn in self.store.turns:
            if turn.turn_id != active_turn_id:
                self._cleared_turn_ids.add(turn.turn_id)
        self._sticky_bottom = True
        self._pending_bottom_scroll = True
        self._after_screen_resized()
        self.sync_from_store()
        self.refresh(layout=True)

    def action_toggle_disclosure(self, reverse: bool = False) -> None:
        self.set_disclosure(cycle_disclosure_level(self.disclosure, reverse=reverse))

    def _list_expandable_widgets(self) -> list[Widget]:
        from fast_agent.ui.live import widgets as _w

        extra_subagent = getattr(_w, "SubagentGroupWidget", None)
        expandable_types: tuple[type, ...] = (
            (*_EXPANDABLE_WIDGET_TYPES, extra_subagent)
            if isinstance(extra_subagent, type)
            else _EXPANDABLE_WIDGET_TYPES
        )
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        expandables: list[Widget] = []
        for widget in scroll.walk_children():
            if not widget.display:
                continue
            if isinstance(widget, expandable_types):
                if isinstance(widget, AssistantProseWidget) and not widget.allow_focus():
                    continue
                if isinstance(widget, _SANDBOX_BRANCH_TYPES) and not all(
                    ancestor.display for ancestor in widget.ancestors
                ):
                    continue
                has_body_fn = getattr(widget, "has_expandable_body", None)
                if callable(has_body_fn) and not has_body_fn():
                    continue
                if isinstance(widget, PeerCardWidget):
                    body_lines = widget.item.body.strip().splitlines()
                    if widget.disclosure == "minimal":
                        if not body_lines:
                            continue
                    elif len(body_lines) <= 6:
                        continue
                expandables.append(widget)
        return expandables

    def _release_sticky_bottom(self) -> None:
        if not self._ui_mounted:
            return
        if self._sticky_bottom:
            self._live_badge_baseline_count = self._count_transcript_items()
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        self._sticky_bottom = False
        self._pending_bottom_scroll = False
        scroll.release_anchor()
        scroll._anchored = False

    def _return_from_nav_to_composer(self) -> None:
        restore_live = self._was_sticky_before_nav
        self._was_sticky_before_nav = False
        self._refocus_composer()
        if restore_live:
            self._request_bottom_scroll()
            self._refresh_header_and_phase()

    def action_step_expandable(self, delta: int, *, wrap: bool = False) -> None:
        self._sync_scheduler.flush_if_dirty()
        expandables = self._list_expandable_widgets()
        if not expandables:
            self._refocus_composer()
            return
        if delta < 0:
            self._release_sticky_bottom()
        focused = self.focused
        if focused is not None and focused in expandables:
            idx = expandables.index(focused)
            nxt = idx + delta
            if nxt < 0:
                # Clamp at oldest item; never wrap from top back into composer.
                target = expandables[0]
                target.focus()
                target.scroll_visible(animate=False)
                if isinstance(target, EarlierTurnsBanner):
                    self.set_toast("top · enter loads earlier", duration_s=1.5)
                else:
                    self.set_toast("top of transcript", duration_s=1.5)
                self._sync_composer_nav_visuals()
                return
            if nxt >= len(expandables):
                self._return_from_nav_to_composer()
                return
            expandables[nxt].focus()
            expandables[nxt].scroll_visible(animate=False)
            self._sync_composer_nav_visuals()
            return
        self._was_sticky_before_nav = self._sticky_bottom
        target = expandables[-1] if delta < 0 else expandables[0]
        target.focus()
        target.scroll_visible(animate=False)
        self._sync_composer_nav_visuals()

    def action_focus_expandable_edge(self, *, first: bool) -> None:
        self._sync_scheduler.flush_if_dirty()
        expandables = self._list_expandable_widgets()
        if not expandables:
            self._refocus_composer()
            return
        if first:
            self._release_sticky_bottom()
        target = expandables[0] if first else expandables[-1]
        target.focus()
        target.scroll_visible(animate=False)
        self._sync_composer_nav_visuals()

    def action_focus_or_toggle_latest(self) -> bool:
        self._sync_scheduler.flush_if_dirty()
        expandables = self._list_expandable_widgets()
        if expandables:
            self._was_sticky_before_nav = self._sticky_bottom
            self._release_sticky_bottom()
            target = expandables[-1]
            scroll = self.query_one("#transcript-scroll", VerticalScroll)
            if scroll.scroll_y < scroll.max_scroll_y:
                # Prefer the last visible block without jumping back to the live end.
                bottom = scroll.scrollable_content_region.bottom
                target = expandables[0]
                for card in reversed(expandables):
                    region = card.region
                    if region and region.y < bottom:
                        target = card
                        break
            target.focus(scroll_visible=False)
            if not scroll.can_view_partial(target):
                target.scroll_visible(animate=False)
            self._sync_composer_nav_visuals()
            return True
        return False

    def _invoke_shortcut(self, cb: Callable[[], str | None] | None) -> None:
        if self._is_startup_blocked():
            self._notify_startup_blocked()
            return
        if cb is None:
            return
        try:
            msg = cb()
        except Exception as exc:
            msg = str(exc)
        if msg:
            self.set_toast(msg)
        if self._open_sheet() is None and not self.store.inspector_open:
            self._refocus_composer()
        self.sync_from_store()

    def action_cycle_agent(self) -> None:
        if self._is_startup_blocked():
            self._notify_startup_blocked()
            return
        if self._on_cycle_agent_mode is not None:
            msg = self._on_cycle_agent_mode()
            if msg:
                self.current_agent = self.store.world.agent_name
                self.command_io.agent_name = self.current_agent
                self.set_toast(msg)
                self.sync_from_store()
                return
        if len(self.available_agents) <= 1:
            return
        idx = (
            self.available_agents.index(self.current_agent)
            if self.current_agent in self.available_agents
            else -1
        )
        self.current_agent = self.available_agents[(idx + 1) % len(self.available_agents)]
        self.store.world.agent_name = self.current_agent
        self.command_io.agent_name = self.current_agent
        self.set_toast(f"agent: {self.current_agent}")
        self.store.notify()

    def action_cycle_reasoning(self) -> None:
        self._invoke_shortcut(self._on_cycle_reasoning)

    def action_cycle_verbosity(self) -> None:
        self._invoke_shortcut(self._on_cycle_verbosity)

    def action_cycle_web_search(self) -> None:
        self._invoke_shortcut(self._on_cycle_web_search)

    def action_cycle_service_tier(self) -> None:
        if self._on_cycle_service_tier is None:
            self.set_toast("service tier n/a", duration_s=1.8)
            return
        self._invoke_shortcut(self._on_cycle_service_tier)

    def action_open_model_picker(self) -> None:
        if self._is_startup_blocked():
            self._notify_startup_blocked()
            return
        if self._open_sheet() is not None or self._suspended_for_shell:
            return
        if not getattr(self, "is_turn_active", True):
            enqueue = getattr(self, "_enqueue_or_run", None)
            if callable(enqueue):
                enqueue("/models")
                return
        self.run_worker(self._handle_slash_command("/models"), exclusive=False)

    def action_paste_clipboard_image(self) -> None:
        if self._open_sheet() is not None or not self._ui_mounted:
            return
        with suppress(NoMatches):
            self.query_one("#live-composer", LiveComposer).paste_clipboard_image()

    def action_clear_attachments(self) -> None:
        if self._open_sheet() is not None or not self._ui_mounted:
            return
        with suppress(NoMatches):
            if not self.query_one("#live-composer", LiveComposer).clear_attachments():
                self.set_toast("no attachments to clear", duration_s=1.5)

    def action_toggle_multiline(self) -> None:
        self.multiline_mode = not self.multiline_mode
        self._sync_startup_screen()
        mode_lbl = "multiline (Ctrl+J submits)" if self.multiline_mode else "normal"
        self.set_toast(f"input: {mode_lbl}")
        self._refresh_header_and_phase()

    def action_cycle_web_fetch(self) -> None:
        self._invoke_shortcut(self._on_cycle_web_fetch)

    def _scroll_transcript_by(self, delta: float) -> bool:
        if not self._ui_mounted or delta == 0:
            return False
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        if scroll.max_scroll_y <= 0:
            return False
        target_y = max(
            0.0,
            min(float(scroll.max_scroll_y), float(scroll.scroll_y) + delta),
        )
        if delta < 0:
            self._release_sticky_bottom()
            scroll.scroll_to(y=target_y, animate=False, immediate=True)
        else:
            scroll.scroll_to(y=target_y, animate=False, immediate=True)
            if target_y >= scroll.max_scroll_y - 0.5:
                self._sticky_bottom = True
                scroll.anchor()
        self._refresh_header_and_phase()
        return True

    def action_scroll_transcript_page(self, direction: int) -> None:
        sheet = self._open_sheet()
        if isinstance(sheet, WorkbenchSheetWidget):
            from fast_agent.ui.live.sheet_host import KeyEvent as SheetKeyEvent

            sheet.host.handle_event(SheetKeyEvent("pageup" if direction < 0 else "pagedown"))
            sheet.refresh_sheet()
            return

        if isinstance(self.focused, InspectorPanel):
            self.focused.scroll_body("pageup" if direction < 0 else "pagedown")
            return
        if not self._ui_mounted:
            return
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        step = max(3, scroll.size.height - 2)
        self._scroll_transcript_by(direction * step)

    def action_scroll_transcript_lines(self, delta: int) -> None:
        if self._open_sheet() is not None or not self._ui_mounted:
            return
        self._scroll_transcript_by(float(delta))

    def action_scroll_transcript_top(self) -> None:
        if self._open_sheet() is not None or not self._ui_mounted:
            return
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        self._release_sticky_bottom()
        scroll.scroll_home(animate=False, immediate=True)
        self._refresh_header_and_phase()

    @staticmethod
    def _is_scroll_passthrough_widget(widget: Any) -> bool:
        node = widget
        while node is not None:
            node_id = getattr(node, "id", None)
            if node_id in ("transcript-scroll", "inspector-panel"):
                return True
            if node_id == "composer-input" and getattr(node, "max_scroll_y", 0) > 0:
                return True
            node = getattr(node, "parent", None)
        return False

    def _scroll_transcript_wheel(
        self, direction: int, event: events.MouseScrollUp | events.MouseScrollDown
    ) -> None:
        if not self._ui_mounted or self._open_sheet() is not None:
            return
        if event.ctrl or event.shift:
            return
        if self._is_scroll_passthrough_widget(event.widget):
            return
        step = float(getattr(self, "scroll_sensitivity_y", 3) or 3)
        if self._scroll_transcript_by(direction * step):
            event.stop()

    def _stop_chord_timer(self) -> None:
        if self._chord_timer is not None:
            with suppress(Exception):
                self._chord_timer.stop()
            self._chord_timer = None

    def _cancel_pending_chord(self) -> None:
        self._stop_chord_timer()
        if self._chord_matcher is not None and self._chord_matcher.is_pending:
            self._chord_matcher.cancel()
            self.set_toast("", duration_s=0.0)

    async def _replay_chord_events(self, buffered_events: tuple[Any, ...]) -> None:
        self._replaying_chord = True
        try:
            for ev in buffered_events:
                if self._open_sheet() is not None or self._stopping or not self._ui_mounted:
                    break
                if isinstance(ev, events.Key):
                    if (
                        ev.is_printable
                        and ev.character
                        and not ev.key.startswith(("ctrl+", "alt+"))
                    ):
                        target = self.focused
                        if isinstance(target, TextArea):
                            target.insert(ev.character)
        finally:
            self._replaying_chord = False

    async def _on_chord_timeout(self) -> None:
        self._chord_timer = None
        await flush_expired_chord(
            self._chord_matcher,
            clear_toast=lambda: self.set_toast("", duration_s=0.0),
            can_replay=lambda: (
                self._open_sheet() is None and self._ui_mounted and not self._stopping
            ),
            replay_events=self._replay_chord_events,
        )

    @staticmethod
    def _is_composer_typing_key(event: events.Key) -> bool:
        if event.is_printable and event.character:
            return True
        return event.key in {
            "space",
            "backspace",
            "delete",
            "ctrl+u",
            "ctrl+k",
            "ctrl+w",
        }

    def _textual_event_to_chord_key(self, event: events.Key) -> str | None:
        k = event.key
        if k == "escape":
            return "escape"
        if k.startswith(("ctrl+", "alt+", "shift+")):
            return k.replace("+", "_")
        if k.startswith("f") and k[1:].isdigit():
            return k
        if self._chord_matcher is not None and self._chord_matcher.is_pending:
            ch = event.character
            if ch and len(ch) == 1 and ch.isascii() and ch.isprintable() and not ch.isspace():
                return ch.lower()
            if len(k) == 1 and k.isascii() and k.isprintable() and not k.isspace():
                return k.lower()
        return None

    async def _dispatch_plugin_shortcut(self, binding: PluginKeyBinding) -> None:
        """Dispatch a matched plugin shortcut without modifying the composer draft."""
        if self._is_startup_blocked():
            self._notify_startup_blocked()
            return

        async def _run_idle(cmd: str) -> None:
            self._enqueue_or_run(cmd)

        await dispatch_plugin_shortcut(
            binding,
            is_turn_running=self.is_turn_active,
            on_plugin_shortcut=self._on_plugin_shortcut,
            run_immediate_slash=self._handle_slash_command,
            enqueue_command=lambda cmd: self.controller.enqueue_input(
                QueuedInputMessage(
                    queue_id=f"q-{uuid.uuid4().hex[:8]}",
                    text=cmd,
                    source="user",
                    sender=None,
                )
            ),
            notify_toast=self.set_toast,
            run_idle_command=_run_idle,
        )

    def _dispatch_ctrl_x_action(self, action_name: str) -> None:
        method = getattr(self, f"action_{action_name}", None)
        if callable(method):
            method()

    def _handle_ctrl_x_prefix_event(self, event: events.Key) -> bool:
        """Handle built-in ``Ctrl+X`` prefix and second key before plugin chords.

        Returns True if ``event`` was consumed.
        """
        if self._ctrl_x_pending:
            event.prevent_default()
            event.stop()
            if event.key in ("escape", "ctrl+g"):
                self._set_ctrl_x_pending(False)
                return True
            second = normalize_ctrl_x_second_key(event.key, event.character)
            self._set_ctrl_x_pending(False)
            if second is not None:
                spec = lookup_ctrl_x_spec(second)
                if spec is not None:
                    self._dispatch_ctrl_x_action(spec.action)
                    return True
                plugin_binding = lookup_ctrl_x_plugin_binding(self._plugin_keymap, second)
                if plugin_binding is not None:
                    if self._is_startup_blocked():
                        self._notify_startup_blocked()
                        return True
                    self.run_worker(self._dispatch_plugin_shortcut(plugin_binding), exclusive=False)
                    return True
            disp = second or event.key
            self.set_toast(f"^x {disp} undefined", duration_s=1.2)
            return True

        if event.key == "ctrl+x":
            focused = self.focused
            if (
                isinstance(focused, _ComposerTextArea)
                and focused.selection.start != focused.selection.end
            ):
                # Non-empty text selection in composer: let Ctrl+X pass through to TextArea cut.
                return False
            if self._chord_matcher is not None and self._chord_matcher.is_pending:
                self._cancel_pending_chord()
            self._set_ctrl_x_pending(True)
            event.prevent_default()
            event.stop()
            return True
        return False

    async def on_event(self, event: events.Event) -> None:
        # xterm Shift+F3 (CSI 1;2R) looks like a cursor report. Fullscreen never queries it.
        if (
            isinstance(event, events.CursorPosition)
            and (event.x, event.y) == (1, 0)
            and not self.is_inline
        ):
            event = events.Key("shift+f3", None)
        if (
            isinstance(event, events.Paste)
            and not event.is_forwarded
            and self._ui_mounted
            and self._open_sheet() is None
            and self._ctrl_x_pending
        ):
            self._set_ctrl_x_pending(False)
        if (
            isinstance(event, events.Paste)
            and not event.is_forwarded
            and self._ui_mounted
            and self._open_sheet() is None
            and self._chord_matcher is not None
            and self._chord_matcher.is_pending
            and not self._replaying_chord
        ):
            miss = self._chord_matcher.force_flush()
            self._stop_chord_timer()
            self.set_toast("", duration_s=0.0)
            if miss is not None:
                await self._replay_chord_events(miss.buffered_events)
        if (
            isinstance(event, events.Key)
            and not event.is_forwarded
            and self._ui_mounted
            and self._open_sheet() is None
        ):
            if event.key == "enter":
                self._last_composer_input_at = 0.0
            bypass_chord_matcher = (
                event.key == "ctrl+x"
                and not self._ctrl_x_pending
                and isinstance(self.focused, _ComposerTextArea)
                and self.focused.selection.start != self.focused.selection.end
            )
            if not self._replaying_chord and self._handle_ctrl_x_prefix_event(event):
                return
            if (
                not self._is_startup_blocked()
                and self._chord_matcher is not None
                and not self._replaying_chord
                and not bypass_chord_matcher
            ):
                chord_key = self._textual_event_to_chord_key(event)
                if chord_key is None and self._chord_matcher.is_pending:
                    miss = self._chord_matcher.force_flush()
                    self._stop_chord_timer()
                    self.set_toast("", duration_s=0.0)
                    if miss is not None:
                        await self._replay_chord_events(miss.buffered_events)
                elif chord_key is not None:
                    if chord_key == "escape" and self._chord_matcher.is_pending:
                        self._cancel_pending_chord()
                        event.prevent_default()
                        event.stop()
                        return
                    step = self._chord_matcher.feed(
                        chord_key, raw_event=event, now=time.monotonic()
                    )
                    if isinstance(step, ChordPending):
                        self._stop_chord_timer()
                        self._chord_timer = self.set_timer(
                            DEFAULT_CHORD_TIMEOUT_S, self._on_chord_timeout
                        )
                        cols = max(32, (self.size.width if self.size else 80) - 4)
                        self.set_toast(
                            format_chord_pending(step, max_cols=cols),
                            duration_s=max(2.5, DEFAULT_CHORD_TIMEOUT_S + 0.5),
                        )
                        event.prevent_default()
                        event.stop()
                        return
                    if isinstance(step, ChordHit):
                        self._stop_chord_timer()
                        self.set_toast("", duration_s=0.0)
                        event.prevent_default()
                        event.stop()
                        self.run_worker(
                            self._dispatch_plugin_shortcut(step.binding), exclusive=False
                        )
                        return
                    if isinstance(step, ChordMiss) and len(step.buffered_events) > 1:
                        self._stop_chord_timer()
                        self.set_toast("", duration_s=0.0)
                        event.prevent_default()
                        event.stop()
                        await self._replay_chord_events(step.buffered_events)
                        return
            # The global Find file / Cycle agent bindings have priority over the editor.
            if (
                event.key in ("ctrl+p", "ctrl+g")
                and isinstance(self.focused, _ComposerTextArea)
                and self._w_composer is not None
                and (address := self._w_composer.selected_herdr_address())
            ):
                event.prevent_default()
                event.stop()
                self._host_services.navigate_herdr(address, peek=event.key == "ctrl+p")
                return
            if self._is_composer_typing_key(event):
                self._last_composer_input_at = time.monotonic()
        if (
            isinstance(event, (events.MouseScrollUp, events.MouseScrollDown))
            and not event.is_forwarded
            and self._ui_mounted
        ):
            try:
                self.screen.get_widget_at(event.x, event.y)
            except NoWidget:
                self._scroll_transcript_wheel(
                    -1 if isinstance(event, events.MouseScrollUp) else 1,
                    event,
                )
                return
        await super().on_event(event)

    def _on_transcript_user_scroll(self, *, scrolling_up: bool) -> None:
        if not self._ui_mounted:
            return
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        if scrolling_up:
            self._sticky_bottom = False
            self._pending_bottom_scroll = False
            scroll.release_anchor()
            scroll._anchored = False
        elif scroll.scroll_y >= scroll.max_scroll_y - 0.5:
            self._sticky_bottom = True
            scroll.anchor()
        self._refresh_header_and_phase()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self._scroll_transcript_wheel(-1, event)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        self._scroll_transcript_wheel(1, event)

    def action_scroll_to_live(self) -> None:
        self._request_bottom_scroll()
        self._refresh_header_and_phase()

    def _cancel_active_turn(self) -> bool:
        if self._turn_owner.cancel_active():
            return True
        if self._external_cancel_turn is not None and self._external_cancel_turn():
            return True
        return False

    def action_handle_escape(self) -> None:
        if self._offer_to_sheet("escape"):
            return
        sheet = self._open_sheet()
        if sheet is not None:
            sheet.action_cancel()
            return
        if self._ctrl_x_pending:
            self._set_ctrl_x_pending(False)
            return
        if self.shortcuts_open:
            self.close_shortcuts()
            return
        comp = self.query_one("#live-composer", LiveComposer)
        if comp.dismiss_completion_menu():
            return
        if self.store.inspector_open:
            self.action_toggle_inspector()
            return
        if isinstance(self.focused, _EXPANDABLE_WIDGET_TYPES):
            self._return_from_nav_to_composer()
            return
        if self.is_turn_active and not comp.text.strip() and self._cancel_active_turn():
            self.set_toast("cancelling turn...")
            return
        self.query_one("#live-composer", LiveComposer).focus_input()

    def action_handle_ctrl_o(self) -> None:
        if self._offer_to_sheet("ctrl_o"):
            return
        if self._is_startup_blocked():
            self._notify_startup_blocked()
            return
        if self.allow_mode_switch:
            if self.store.active_elicitation is not None or self._open_sheet() is not None:
                self.set_toast("finish or Esc active prompt before Ctrl+O")
                return
            comp = self.query_one("#live-composer", LiveComposer)
            self.saved_draft = comp.expanded_text
            self.saved_history = comp.get_history()
            self._switching_mode = True
            self._request_exit("switch_to_stream")

    def action_handle_ctrl_c(self) -> None:
        if self._offer_to_sheet("ctrl_c"):
            return
        sheet = self._open_sheet()
        if sheet is not None:
            sheet.action_cancel()
            return
        if self.is_turn_active and self._cancel_active_turn():
            self.set_toast("cancelling turn...")
            return
        composer = self.query_one("#live-composer", LiveComposer)
        if composer.text.strip():
            composer.clear_text(undoable=True)
            self._clear_draft_attachments_state(refresh=False)
            self.set_toast("draft cleared · ctrl+z restores", duration_s=2.0)
            return
        now = time.monotonic()
        if now - self._last_ctrl_c_at <= 2.0:
            self._request_exit("ctrl_c")
            return
        self._last_ctrl_c_at = now
        self.set_toast("ctrl+c again to exit", duration_s=2.0)

    def action_handle_ctrl_d(self) -> None:
        if self._offer_to_sheet("ctrl_d"):
            return
        sheet = self._open_sheet()
        if sheet is not None:
            sheet.action_cancel()
            return
        composer = self.query_one("#live-composer", LiveComposer)
        if composer.text.strip():
            return
        if self.is_turn_active or bool(self.store.queued_inputs):
            now = time.monotonic()
            if now - self._last_ctrl_d_at <= 2.0:
                self._request_exit("ctrl_d")
                return
            self._last_ctrl_d_at = now
            self.set_toast("ctrl+d again to exit", duration_s=2.0)
            return
        self._request_exit("ctrl_d")
