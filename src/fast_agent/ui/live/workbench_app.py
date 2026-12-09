"""Textual 8.2.8 ANSI-16 Workbench TUI (single VerticalScroll, F4 inspector, sheets, queue drain)."""

from __future__ import annotations

import asyncio
import inspect
import os
import re
import selectors
import signal
import sys
import tempfile
import time
import uuid
from codecs import getincrementaldecoder
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.errors import NoWidget
from textual.widgets import Static, TextArea

from fast_agent.config import get_settings
from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.integrations.herdr_lifecycle import report_prompt_mark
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
from fast_agent.ui.live.model import (
    CopyArtifact,
    ElicitationResponsePayload,
    ElicitationSheetRequest,
    QueuedInputMessage,
    SandboxCellItem,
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
    format_chord_pending,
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
    notify_questionable_attachment,
)
from fast_agent.ui.live.sheets import WorkbenchSheetWidget
from fast_agent.ui.live.styles import resolve_style
from fast_agent.ui.live.widgets import (
    ChromeStatic,
    CopyArtifactRequested,
    InspectorPanel,
    LifecycleWhisperWidget,
    LiveComposer,
    MinimalRollupWidget,
    PeerCardWidget,
    QueuedInputBar,
    ReasoningWidget,
    SandboxCellWidget,
    ToolRowWidget,
    TranscriptTurnContainer,
    _ComposerTextArea,
)
from fast_agent.ui.prompt.editor import (
    EditorOutcome,
)
from fast_agent.ui.prompt.editor import (
    edit_text_in_editor as _REAL_EDIT_TEXT_IN_EDITOR,
)
from fast_agent.ui.terminal_streams import use_tty_control_writer

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from textual.driver import Driver
    from textual.widget import AwaitMount, Widget

    from fast_agent.ui.live.styles import DisclosureLevel


def _text_cache_key(text: Text) -> tuple[str, str, tuple[tuple[int, int, str], ...]]:
    return (
        text.plain,
        str(text.style),
        tuple((s.start, s.end, str(s.style)) for s in text._spans),
    )


_HC_FROM_RE = re.compile(r'<hc\s+from="(?P<sender>[^"]*)"', re.S)
_KITTY_APC_ACK_RE = re.compile(r"\x1b_G[^\x1b]*\x1b\\")
_IN_BAND_RESIZE_RE = re.compile(r"\x1b\[48;[0-9;]*t")


def _classify_queued_input(
    raw_text: str,
) -> tuple[Literal["user", "hc_peer", "hc_notice"], str | None]:
    if not is_hc_message(raw_text):
        return "user", None
    match = _HC_FROM_RE.search(raw_text)
    if match:
        return "hc_peer", match.group("sender") or "hc"
    return "hc_notice", None


def _build_hangup_safe_linux_driver_class() -> type[Driver] | None:
    if sys.platform == "win32":
        return None
    try:
        from textual import events as textual_events
        from textual._parser import ParseError
        from textual._xterm_parser import XTermParser
        from textual.drivers.linux_driver import LinuxDriver
        from textual.geometry import Size
    except Exception:
        return None

    class _HangupSafeLinuxDriver(LinuxDriver):
        """LinuxDriver subclass with PTY-hangup safety and reliable TIOCGWINSZ/SIGWINCH sync."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._hung_up: bool = False
            self._suspended: bool = False
            self._loop: asyncio.AbstractEventLoop | None = None
            self._last_pty_size: tuple[int, int] | None = None

        def _trigger_hangup(self) -> None:
            if self._hung_up:
                return
            self._hung_up = True
            self.exit_event.set()
            notify_fn = getattr(self._app, "_on_terminal_hangup", None)
            if callable(notify_fn):
                with suppress(RuntimeError, Exception):
                    self._app.call_from_thread(notify_fn)

        def _get_terminal_size(self) -> tuple[int, int]:
            # Query kernel TIOCGWINSZ on self.fileno directly first so stale $COLUMNS/$LINES
            # environment variables never mask live PTY resizes across herdr/tmux viewers.
            with suppress(OSError, ValueError):
                sz = os.get_terminal_size(self.fileno)
                if sz.columns > 0 and sz.lines > 0:
                    return (sz.columns, sz.lines)
            return super()._get_terminal_size()

        def _sync_pty_size(self) -> bool:
            if self._hung_up or self._suspended or self.exit_event.is_set():
                return False
            width, height = self._get_terminal_size()
            app_size = getattr(self._app, "size", None)
            app_dims = (int(app_size.width), int(app_size.height)) if app_size is not None else None
            if self._last_pty_size == (width, height) and app_dims == (width, height):
                return False
            self._last_pty_size = (width, height)
            if app_dims == (width, height):
                return False
            loop = self._loop
            if loop is None or loop.is_closed():
                return False
            textual_size = Size(width, height)
            resize_ev = textual_events.Resize(textual_size, textual_size)
            with suppress(RuntimeError, Exception):
                asyncio.run_coroutine_threadsafe(
                    self._app._post_message(resize_ev),
                    loop=loop,
                )
                return True
            return False

        def _enable_mouse_support(self) -> None:
            """Enable cell-coordinate SGR click, wheel, and button-drag (`?1002h`) without `?1003h`, `?1015h`, or `?1016h`."""
            if not self._mouse:
                return
            write = self.write
            write("\x1b[?1003l")
            write("\x1b[?1015l")
            write("\x1b[?1016l")
            write("\x1b[?1000h")
            write("\x1b[?1002h")
            write("\x1b[?1006h")
            self.flush()

        def _query_in_band_window_resize(self) -> None:
            """Keep kernel TIOCGWINSZ + SIGWINCH as single source of truth (never query ?2048$p)."""

        def _enable_in_band_window_resize(self) -> None:
            """Keep kernel TIOCGWINSZ + SIGWINCH as single source of truth (never enable ?2048h)."""

        def _enable_mouse_pixels(self) -> None:
            """Keep SGR mouse reporting in cell coordinates.

            DEC Mode 2048 (`CSI 48;...t`) in-band resize reporting is disabled so kernel
            `TIOCGWINSZ` stays the single source of truth; enabling `?1016h` pixel mouse
            reporting without `CSI 48;...t` leaves `terminal_pixel_size` unset and delivers
            raw pixel coordinates as cells.
            """
            self._mouse_pixels = False

        def _disable_mouse_support(self) -> None:
            if not self._mouse:
                return
            write = self.write
            write("\x1b[?1000l")
            write("\x1b[?1002l")
            write("\x1b[?1003l")
            write("\x1b[?1015l")
            write("\x1b[?1006l")
            write("\x1b[?1016l")
            self.flush()

        def _disable_herdr_focus_reporting(self) -> None:
            # Inside herdr-core, any non-observer viewer losing focus forwards ESC[O
            # while dec_mode(1004) is enabled. Disable ?1004 so another active viewer
            # does not get blurred; herdr-core still tracks viewer_focus and SIGWINCH.
            if os.environ.get("HC_TERMINAL_ID"):
                self.write("[?1004l")
                self.flush()

        def start_application_mode(self) -> None:
            with suppress(RuntimeError):
                self._loop = asyncio.get_running_loop()
            super().start_application_mode()
            self._disable_herdr_focus_reporting()
            self._last_pty_size = self._get_terminal_size()
            # LinuxDriver ignores SIGWINCH once DEC Mode 2048 (_in_band_window_resize) is
            # negotiated, which drops TIOCSWINSZ-only resizes on multiplexer viewer switches.
            if hasattr(signal, "SIGWINCH") and self._writer_thread is not None:

                def _on_sigwinch(_signum: int, _frame: Any) -> None:
                    self._sync_pty_size()

                with suppress(OSError, ValueError):
                    signal.signal(signal.SIGWINCH, _on_sigwinch)

        def suspend_application_mode(self) -> None:
            # Keep writes enabled until super().suspend_application_mode() finishes
            # flushing terminal teardown sequences (Kitty keyboard protocol pop,
            # alt-screen exit, mouse/paste/focus disable) and stops WriterThread.
            try:
                super().suspend_application_mode()
            finally:
                self._suspended = True

        def resume_application_mode(self) -> None:
            self._suspended = False
            super().resume_application_mode()
            self._disable_herdr_focus_reporting()
            self._last_pty_size = None
            self._sync_pty_size()

        def write(self, data: str) -> None:
            if self._hung_up or self._suspended:
                return
            wt = self._writer_thread
            if wt is not None and not wt.is_alive():
                self._trigger_hangup()
                return
            super().write(data)

        def stop_application_mode(self) -> None:
            wt = self._writer_thread
            if self._hung_up or (wt is not None and not wt.is_alive()):
                with suppress(Exception):
                    self.disable_input()
                return
            super().stop_application_mode()

        def close(self) -> None:
            wt = self._writer_thread
            if self._hung_up or (wt is not None and not wt.is_alive()):
                for stream in (
                    self._file,
                    sys.stdout,
                    sys.stderr,
                    sys.__stdout__,
                    sys.__stderr__,
                ):
                    if stream is None:
                        continue
                    try:
                        stream.flush()
                    except OSError:
                        with suppress(Exception):
                            devnull_fd = os.open(os.devnull, os.O_WRONLY)
                            try:
                                os.dup2(devnull_fd, stream.fileno())
                            finally:
                                os.close(devnull_fd)
                            stream.flush()
                return
            super().close()

        def run_input_thread(self) -> None:
            selector = selectors.SelectSelector()
            try:
                selector.register(self.fileno, selectors.EVENT_READ)
            except (OSError, ValueError):
                selector.close()
                self._trigger_hangup()
                return

            fileno = self.fileno
            event_read = selectors.EVENT_READ
            parser = XTermParser(self._debug)
            feed = parser.feed
            tick = parser.tick
            get_time = time.monotonic
            decode = getincrementaldecoder("utf-8")(errors="replace").decode
            apc_carry = ""

            try:
                while not self.exit_event.is_set():
                    timeout_time = parser._timeout_time
                    if timeout_time is not None:
                        select_timeout = min(0.1, max(0.005, timeout_time - get_time()))
                    else:
                        select_timeout = 0.1
                    try:
                        ready = selector.select(select_timeout)
                    except (OSError, ValueError):
                        self._trigger_hangup()
                        return
                    if not ready and apc_carry:
                        carry = apc_carry
                        apc_carry = ""
                        for ev in feed(carry):
                            self.process_message(ev)
                    for _idx, (_key, mask) in enumerate(ready):
                        if mask & event_read:
                            try:
                                raw = os.read(fileno, 4096)
                            except (BlockingIOError, InterruptedError):
                                continue
                            except OSError:
                                self._trigger_hangup()
                                return
                            if not raw:
                                # EOF on stdin / deleted PTY / /dev/null — never spin!
                                self._trigger_hangup()
                                return
                            unicode_data = apc_carry + decode(raw, final=False)
                            apc_carry = ""
                            if "\x1b_G" in unicode_data:
                                unicode_data = _KITTY_APC_ACK_RE.sub("", unicode_data)
                                apc_idx = unicode_data.rfind("\x1b_G")
                                if apc_idx != -1 and len(unicode_data) - apc_idx < 512:
                                    apc_carry = unicode_data[apc_idx:]
                                    unicode_data = unicode_data[:apc_idx]
                            if "\x1b[48;" in unicode_data:
                                # Let kernel TIOCGWINSZ (`_sync_pty_size`) be the single source of truth
                                # so dual-screen multiplexer viewers never ping-pong via DEC Mode 2048!
                                unicode_data = _IN_BAND_RESIZE_RE.sub("", unicode_data)
                            if unicode_data:
                                for ev in feed(unicode_data):
                                    self.process_message(ev)
                    for ev in tick():
                        self.process_message(ev)

                with suppress(OSError, ValueError, KeyError):
                    selector.unregister(fileno)
            finally:
                with suppress(Exception):
                    selector.close()
                with suppress(EOFError, ParseError, Exception):
                    for _ in feed(""):
                        pass

    return _HangupSafeLinuxDriver


_HANGUP_SAFE_LINUX_DRIVER_CLS = _build_hangup_safe_linux_driver_class()


def _estimate_turn_dom_nodes(turn: TurnRecord) -> int:
    """Lightweight upper-bound estimate of DOM widgets a turn mounts."""
    return 4 + sum(5 if isinstance(it, SandboxCellItem) else 3 for it in turn.items)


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
                app.action_step_expandable(1, wrap=True)
        elif event.key == "shift+tab":
            app = self.app
            if isinstance(app, WorkbenchApp):
                event.prevent_default()
                event.stop()
                app.action_step_expandable(-1, wrap=True)


_EXPANDABLE_WIDGET_TYPES = (
    EarlierTurnsBanner,
    MinimalRollupWidget,
    SandboxCellWidget,
    ToolRowWidget,
    ReasoningWidget,
    PeerCardWidget,
)


class _TranscriptScroll(VerticalScroll):
    """Transcript scroll container that unsticks auto-scroll immediately on upward wheel scroll."""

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


class WorkbenchApp(App[str | None]):
    """Full-screen ANSI-16 Textual workbench with single-scroll transcript and zero-chrome copy."""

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
    #shortcuts-panel {
        display: none;
        width: 100%;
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

    # Never bind Herdr-reserved Alt+Arrows, F2, or Ctrl+Shift+*!
    BINDINGS: ClassVar[list[Binding | tuple[str, str] | tuple[str, str, str]]] = [
        Binding("f1", "toggle_shortcuts", "Shortcuts", show=False, priority=True),
        Binding("f3", "toggle_disclosure", "View mode", show=False, priority=True),
        Binding("f4", "toggle_inspector", "Inspector", show=False, priority=True),
        Binding("f5", "cycle_agent", "Cycle agent", show=False, priority=True),
        Binding("f6", "cycle_reasoning", "Reasoning", show=False, priority=True),
        Binding("f7", "cycle_verbosity", "Verbosity", show=False, priority=True),
        Binding("f8", "cycle_web_search", "Web search", show=False, priority=True),
        Binding("f9", "cycle_web_fetch", "Web fetch", show=False, priority=True),
        Binding("ctrl+y", "copy_latest", "Copy latest", show=False, priority=True),
        Binding("alt+y", "open_copy_picker", "Copy picker", show=False, priority=True),
        Binding("alt+t", "stage_tools", "Stage tools", show=False, priority=True),
        Binding("ctrl+l", "force_redraw", "Clear screen", show=False, priority=True),
        Binding("alt+r", "force_redraw", "Reflow", show=False, priority=True),
        Binding("ctrl+p", "find_file", "Find file", show=False, priority=True),
        Binding("ctrl+e", "open_external_editor", "External editor", show=False, priority=True),
        Binding("ctrl+r", "search_history", "History search", show=False, priority=True),
        Binding("alt+q", "open_queue_sheet", "Queue", show=False, priority=True),
        Binding("ctrl+g", "cycle_agent", "Cycle agent", show=False, priority=True),
        Binding("pageup", "scroll_transcript_page(-1)", "Page up", show=False, priority=True),
        Binding("pagedown", "scroll_transcript_page(1)", "Page down", show=False, priority=True),
        Binding("shift+pageup", "scroll_transcript_page(-1)", "Page up", show=False, priority=True),
        Binding(
            "shift+pagedown", "scroll_transcript_page(1)", "Page down", show=False, priority=True
        ),
        Binding("ctrl+up", "scroll_transcript_lines(-4)", "Scroll up", show=False, priority=True),
        Binding(
            "ctrl+down", "scroll_transcript_lines(4)", "Scroll down", show=False, priority=True
        ),
        Binding("ctrl+home", "scroll_transcript_top", "Top", show=False, priority=True),
        Binding("ctrl+end", "scroll_to_live", "Live bottom", show=False, priority=True),
        Binding("end", "scroll_to_live", "Live bottom", show=False),
        Binding("escape", "handle_escape", "Stop/Close", show=False, priority=True),
        Binding("ctrl+c", "handle_ctrl_c", "Cancel/Exit", show=False, priority=True),
        Binding("ctrl+d", "handle_ctrl_d", "Exit", show=False, priority=True),
        Binding("ctrl+o", "handle_ctrl_o", "Return", show=False, priority=True),
    ]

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
            "force_redraw",
            "clear_screen",
            "find_file",
            "open_external_editor",
            "search_history",
            "open_queue_sheet",
        }
    )

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if self._open_sheet() is not None and action in self._SHEET_BLOCKED_APP_ACTIONS:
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
        open_url_fn: Callable[[str], object] | None = None,
        copy_fn: Callable[[str], bool] | None = None,
        plugin_keymap: PluginKeymap | None = None,
        on_plugin_shortcut: Callable[[PluginKeyBinding], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__()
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

        self._open_url_fn = open_url_fn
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
        self._external_cancel_turn = external_cancel_turn
        self._switching_mode: bool = False
        self.handoff_turn_task: asyncio.Task[Any] | None = None

        self.disclosure: DisclosureLevel = "minimal"
        self._ui_mounted: bool = False
        self._active_turn_task: asyncio.Task[None] | None = None
        self._unsubscribe_store: Callable[[], None] | None = None
        self._notice_widgets: dict[str, LifecycleWhisperWidget] = {}
        self._turn_containers: dict[str, TranscriptTurnContainer] = {}
        self._sealed_synced_turn_ids: set[str] = set()
        self._cleared_notice_ids: set[str] = set()
        self._cleared_turn_ids: set[str] = set()
        self._last_sync_turn_ids: tuple[str, ...] = ()
        self._last_sync_first_visible_turn_id: str | None = None
        self._last_sync_disclosure: DisclosureLevel | None = None
        self._last_sync_raw_mode: bool = False
        self._dom_window_turns: int = self.DEFAULT_DOM_WINDOW_TURNS
        self._dom_window_nodes: int = self.DEFAULT_DOM_WINDOW_NODES
        self._earlier_banner: EarlierTurnsBanner | None = None
        self._sticky_bottom: bool = True
        self._pending_bottom_scroll: bool = True
        self._tick: int = 0
        self._last_wake_refresh_sec: int = -1
        self._toast_text: str = ""
        self._toast_expires_at: float = 0.0
        self._last_ctrl_c_at: float = 0.0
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
        self._attachment_check_task: asyncio.Task[None] | None = None
        self._attachment_checked_key: tuple[str, str | None, str] | None = None
        self._attachment_pending_key: tuple[str, str | None, str] | None = None
        self._attachment_gen: int = 0
        self._questionable_attachment_toasted: bool = False
        self._editor_fn = editor_fn

        from fast_agent.ui.prompt.completion_adapter import CompletionAdapter

        self.completion_adapter = (
            completion_adapter
            if completion_adapter is not None
            else CompletionAdapter(
                agents=self.available_agents,
                current_agent=self.current_agent,
                agent_provider=self.prompt_provider,
                no_home_mode=_resolve_no_home(self.prompt_provider),
                cwd=self.controller.resolve_active_cwd(),
                session_manager=self.session_manager,
                live_extra_commands=LIVE_EXTRA_COMMANDS,
            )
        )
        if hasattr(self.reducer, "add_file_touched_listener"):
            self.reducer.add_file_touched_listener(self.completion_adapter.record_agent_touched)
        if hasattr(self.reducer, "add_file_mutated_listener"):
            self.reducer.add_file_mutated_listener(
                lambda _p: self.completion_adapter.invalidate_paths()
            )
        self.command_io = LiveCommandIO(
            store=self.store,
            prompt_text_callback=self._prompt_text_sheet,
            prompt_selection_callback=self._prompt_selection_sheet,
            run_sheet_callback=self.run_sheet,
            interactive_shell_callback=self._run_interactive_shell,
            terminal_width_provider=lambda: max(40, self.size.width or 80),
            agent_name=self.current_agent,
        )

        settings = get_settings()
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
        badge = ChromeStatic(
            Text("↓ live (End)", style=resolve_style("state.attention")),
            id="live-badge",
        )
        badge.display = False
        yield badge
        queued_bar = QueuedInputBar("", id="queued-bar")
        queued_bar.display = bool(self.store.queued_inputs)
        yield queued_bar
        yield LiveComposer(
            available_agents=self.available_agents,
            completion_adapter=self.completion_adapter,
            enable_clipboard_image_paste=supports_live_image_paste(
                self.prompt_provider, self.current_agent
            ),
            id="live-composer",
        )
        shortcuts_panel = ChromeStatic("", id="shortcuts-panel")
        shortcuts_panel.display = False
        yield shortcuts_panel
        initial_keybar = self._render_keybar()
        self._last_keybar_key = _text_cache_key(initial_keybar)
        yield ChromeStatic(initial_keybar, id="keybar")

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

    def adopt_turn_task(self, task: asyncio.Task[Any]) -> None:
        """Adopt an in-flight turn task handed off from StreamSession via Ctrl+O."""
        if task.done():
            return

        async def _await_adopted_and_drain() -> None:
            exit_code = 0
            try:
                result = await task
                exit_code = 0 if result is None else int(result)
            except asyncio.CancelledError:
                exit_code = 130
            except Exception:
                exit_code = 1
            finally:
                if not self._switching_mode:
                    self._report_prompt_mark(f"D;{exit_code}")
            while not self._stopping:
                nxt = self._pop_next_queued_text()
                if nxt is None:
                    break
                await self._execute_single_turn(nxt)
            self._active_turn_task = None
            if not self._stopping:
                self.store.notify()

        self._active_turn_task = asyncio.create_task(_await_adopted_and_drain())

    def _clear_and_repaint_alt_screen(self) -> None:
        """Erase alt-screen via Textual's single WriterThread and force full compositor repaint."""
        if not self._ui_mounted:
            return
        driver = getattr(self, "_driver", None)
        if not self.is_headless and driver is not None and not getattr(driver, "is_inline", False):
            with suppress(Exception):
                driver.write("\x1b[2J")
        self.refresh(repaint=True, layout=True)

    def get_driver_class(self) -> type[Driver]:
        cls = super().get_driver_class()
        if _HANGUP_SAFE_LINUX_DRIVER_CLS is not None and cls.__name__ == "LinuxDriver":
            return _HANGUP_SAFE_LINUX_DRIVER_CLS
        return cls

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
        self.query_one("#phase-ribbon", ChromeStatic).display = False
        self.query_one("#live-badge", ChromeStatic).display = False
        self.query_one("#queued-bar", QueuedInputBar).display = bool(self.store.queued_inputs)
        inspector = self.query_one("#inspector-panel", InspectorPanel)
        inspector.display = self.store.inspector_open
        self._apply_inspector_layout()

        self._unsubscribe_store = self.store.subscribe(self._on_store_changed)
        self.set_interval(0.10, self._on_tick)
        if self._initial_adopted_turn_task is not None:
            self.adopt_turn_task(self._initial_adopted_turn_task)
            self._initial_adopted_turn_task = None
        if self._active_turn_task is not None and not self._active_turn_task.done():
            self._report_prompt_mark("C")
        else:
            self._report_prompt_mark("A")
        self._request_bottom_scroll()
        self.sync_from_store()
        self.call_later(self._request_bottom_scroll)

        comp = self.query_one("#live-composer", LiveComposer)
        if self.saved_history:
            comp.set_history(self.saved_history)
        if self.initial_draft:
            comp.set_text(self.initial_draft)
        comp.focus_input()
        self._sync_composer_nav_visuals()
        self.call_after_refresh(self._clear_and_repaint_alt_screen)

    def _begin_shutdown(self) -> None:
        self._stopping = True
        self._sync_scheduler.close()
        if self._switching_mode:
            if self._active_turn_task is not None and not self._active_turn_task.done():
                self.handoff_turn_task = self._active_turn_task
                self._active_turn_task = None
        elif self._active_turn_task is not None and not self._active_turn_task.done():
            self._active_turn_task.cancel()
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
        self._attachment_gen += 1
        if self._attachment_check_task is not None and not self._attachment_check_task.done():
            self._attachment_check_task.cancel()
        self._attachment_check_task = None
        self._attachment_pending_key = None
        self._sync_scheduler.close()
        self._ui_mounted = False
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
        self._refresh_header_and_phase()
        self.call_after_refresh(self._scroll_to_bottom_if_sticky)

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

    async def _run_interactive_shell(self, payload: Any) -> Any:
        if self.is_headless or self._stopping:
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

        self._suspended_for_shell = True
        outcome: Any = None
        self._exit_tty_control_writer()
        try:
            with self.suspend():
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
        finally:
            self._suspended_for_shell = False
            if not self._stopping and self.is_running:
                self._enter_tty_control_writer()
                self.sync_from_store()
                self._clear_and_repaint_alt_screen()
                if self._open_sheet() is None:
                    with suppress(NoMatches, Exception):
                        self.query_one("#live-composer", LiveComposer).focus_input()
        return outcome

    def _on_store_changed(self, _version: int) -> None:
        if not self._ui_mounted or self._suspended_for_shell or self._stopping:
            return
        self._sync_scheduler.mark_dirty()

    def _flush_store_sync(self) -> None:
        if self._ui_mounted and not self._suspended_for_shell and not self._stopping:
            self.sync_from_store()

    def _on_tick(self) -> None:
        if not self._ui_mounted or self._stopping or self._suspended_for_shell:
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

    def set_toast(self, message: str, *, duration_s: float = 2.5) -> None:
        self._toast_text = message
        self._toast_expires_at = time.monotonic() + duration_s
        self._refresh_header_and_phase()

    def _select_windowed_turns(
        self,
        visible_turns: list[TurnRecord],
    ) -> tuple[list[TurnRecord], int]:
        """Select newest-first turns within the DOM turn/node budgets."""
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
            turn_nodes = _estimate_turn_dom_nodes(turn)
            is_active = active_turn_id is not None and turn.turn_id == active_turn_id
            must_include = (not selected_rev) or is_active
            if not must_include:
                if len(selected_rev) >= max_turns:
                    break
                if node_budget_used + turn_nodes > max_nodes:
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
        if (
            retained_prev != retained_curr
            or self._last_sync_disclosure != self.disclosure
            or self._last_sync_raw_mode != self.store.raw_stream_mode
        ):
            self._sealed_synced_turn_ids.clear()
        elif (
            first_visible_turn_id != self._last_sync_first_visible_turn_id
            and first_visible_turn_id is not None
        ):
            self._sealed_synced_turn_ids.discard(first_visible_turn_id)
        self._last_sync_turn_ids = current_turn_ids
        self._last_sync_first_visible_turn_id = first_visible_turn_id
        self._last_sync_disclosure = self.disclosure
        self._last_sync_raw_mode = self.store.raw_stream_mode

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
            if self._earlier_banner is None or not self._earlier_banner.is_mounted:
                banner = EarlierTurnsBanner(hidden_earlier_count, id="earlier-turns-banner")
                if scroll.children:
                    scroll.mount(banner, before=0)
                else:
                    scroll.mount(banner)
                self._earlier_banner = banner
            else:
                self._earlier_banner.set_hidden_count(hidden_earlier_count)
        elif self._earlier_banner is not None:
            if self._earlier_banner.is_mounted:
                self._earlier_banner.remove()
            self._earlier_banner = None

        first_existing_turn: TranscriptTurnContainer | None = None
        for turn in windowed_turns:
            existing = self._turn_containers.get(turn.turn_id)
            if existing is not None:
                first_existing_turn = existing
                break

        for notice in visible_notices:
            existing_notice = self._notice_widgets.get(notice.item_id)
            if existing_notice is None:
                widget = LifecycleWhisperWidget(notice, id=f"notice-{notice.item_id}")
                self._notice_widgets[notice.item_id] = widget
                if first_existing_turn is not None:
                    scroll.mount(widget, before=first_existing_turn)
                else:
                    scroll.mount(widget)
            else:
                existing_notice.refresh_from_item(notice)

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
                if turn.turn_id not in self._sealed_synced_turn_ids:
                    to_sync.append((turn, container, model_lbl))
                continue
            container = TranscriptTurnContainer(
                turn,
                disclosure=self.disclosure,
                model_label=model_lbl,
                id=f"turn-{turn.turn_id}",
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

        if self._sticky_bottom:
            scroll.anchor()
            scroll.scroll_end(animate=False, immediate=True)
            self._pending_bottom_scroll = False

        self.query_one("#queued-bar", QueuedInputBar).update_queue(self.store.queued_inputs)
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
        try:
            keybar_widget = self.query_one("#keybar", ChromeStatic)
        except NoMatches:
            return
        cols = max(
            24,
            keybar_widget.content_region.width or (self.size.width if self.size.width > 4 else 80),
        )

        ribbon_widget = self.query_one("#phase-ribbon", ChromeStatic)
        ribbon_widget.display = False
        comp = self.query_one("#live-composer", LiveComposer)
        comp.set_multiline(self.multiline_mode)
        comp.update_phase_rule(
            self.store.world,
            self.store.active_turn,
            tick=self._tick,
            active_elicitation=self.store.active_elicitation,
        )

        shortcuts_widget = self.query_one("#shortcuts-panel", ChromeStatic)
        if self.shortcuts_open and self._open_sheet() is None:
            card_lines = render_shortcuts_card(
                self.store.world,
                cols=cols,
                disclosure=self.disclosure,
                multiline=self.multiline_mode,
                view_mode="workbench",
            )
            joined = Text()
            for idx, ln in enumerate(card_lines):
                if idx > 0:
                    joined.append("\n")
                joined.append_text(ln)
            shortcuts_widget.display = True
            shortcuts_widget.update(joined)
        else:
            shortcuts_widget.display = False

        badge = self.query_one("#live-badge", ChromeStatic)
        show_badge = (not self._sticky_bottom) and (self.store.world.phase != "idle")
        if badge.display != show_badge:
            badge.display = show_badge

        keybar_text = self._render_keybar(cols=cols)
        keybar_key = _text_cache_key(keybar_text)
        if keybar_key != self._last_keybar_key:
            self._last_keybar_key = keybar_key
            keybar_widget.update(keybar_text, layout=False)

    def _render_keybar(self, *, cols: int | None = None) -> Text:
        if cols is None:
            inner_w = 0
            if self._ui_mounted:
                with suppress(NoMatches):
                    inner_w = self.query_one("#keybar", ChromeStatic).content_region.width
            cols = max(24, inner_w or (self.size.width if self.size.width > 4 else 80))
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
            view_mode="workbench",
        )

    @property
    def is_turn_active(self) -> bool:
        return (
            self._active_turn_task is not None and not self._active_turn_task.done()
        ) or self.store.active_turn is not None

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
        if text.startswith(("/", "@", "!")) or (
            text.startswith("#") and not text.startswith("###") and not leading_file
        ):
            self.run_worker(self._handle_slash_command(text), exclusive=False)
            return
        self._enqueue_or_run(text)

    def _clear_draft_attachments_state(self, *, refresh: bool = False) -> None:
        self._attachment_gen += 1
        if self._attachment_check_task is not None and not self._attachment_check_task.done():
            self._attachment_check_task.cancel()
        self._attachment_check_task = None
        self._attachment_checked_key = None
        self._attachment_pending_key = None
        self._questionable_attachment_toasted = False
        changed = self.store.set_draft_attachments(count=0, questionable=False, kinds=())
        if changed and refresh and self._ui_mounted:
            self._refresh_header_and_phase()

    def _apply_draft_attachment_summary(
        self,
        key: tuple[str, str | None, str],
        summary: Any,
    ) -> None:
        self._attachment_checked_key = key
        model_name = key[1]
        if summary is None:
            self._questionable_attachment_toasted = False
            changed = self.store.set_draft_attachments(count=0, questionable=False, kinds=())
            if changed and self._ui_mounted:
                self._refresh_header_and_phase()
            return
        changed = self.store.set_draft_attachments(
            count=summary.count,
            questionable=summary.any_questionable,
            kinds=summary.mime_types,
        )
        self._questionable_attachment_toasted, toasted = notify_questionable_attachment(
            summary,
            model_name,
            already_toasted=self._questionable_attachment_toasted,
            notify_fn=self.set_toast,
        )
        if (changed or toasted) and self._ui_mounted:
            self._refresh_header_and_phase()

    def _schedule_draft_attachment_check(self, text: str, *, debounce_s: float = 0.15) -> None:
        model_name = self.store.world.model or None
        cwd = self.completion_adapter.path_index.cwd
        key = (text, model_name, str(cwd))
        if "^" not in text:
            self._clear_draft_attachments_state(refresh=True)
            self._attachment_checked_key = key
            return
        if key == self._attachment_checked_key or key == self._attachment_pending_key:
            return
        self._attachment_gen += 1
        gen = self._attachment_gen
        if self._attachment_check_task is not None and not self._attachment_check_task.done():
            self._attachment_check_task.cancel()
        snap = text
        self._attachment_pending_key = key

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is None:
            try:
                if debounce_s <= 0 and not self._stopping:
                    from fast_agent.ui.prompt.status_bar.attachment import (
                        summarize_draft_attachments,
                    )

                    summary = summarize_draft_attachments(snap, model_name=model_name, cwd=cwd)
                    if not self._stopping and gen == self._attachment_gen:
                        self._apply_draft_attachment_summary(key, summary)
            finally:
                if gen == self._attachment_gen:
                    self._attachment_pending_key = None
            return

        async def _check() -> None:
            try:
                if debounce_s > 0:
                    await asyncio.sleep(debounce_s)
                if self._stopping or gen != self._attachment_gen:
                    return
                if self._ui_mounted:
                    with suppress(Exception):
                        if self.query_one("#live-composer", LiveComposer).text != snap:
                            return
                from fast_agent.ui.prompt.status_bar.attachment import summarize_draft_attachments

                summary = await asyncio.to_thread(
                    summarize_draft_attachments,
                    snap,
                    model_name=model_name,
                    cwd=cwd,
                )
                if self._stopping or gen != self._attachment_gen:
                    return
                if self._ui_mounted:
                    with suppress(Exception):
                        if self.query_one("#live-composer", LiveComposer).text != snap:
                            return
                self._apply_draft_attachment_summary(key, summary)
            finally:
                if gen == self._attachment_gen:
                    self._attachment_pending_key = None

        self._attachment_check_task = loop.create_task(_check())

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id == "composer-input":
            self._schedule_draft_attachment_check(event.text_area.text)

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
            inp = composer.query_one("#composer-input", TextArea)
            if self.focused is not inp:
                composer.mark_paste_in_progress()
                inp.insert(event.text)
                inp.focus()
                event.stop()

    # -- LiveFrontendView public hooks ---------------------------------------

    def set_buffer(self, text: str) -> None:
        if not self._ui_mounted:
            return
        comp = self.query_one("#live-composer", LiveComposer)
        comp.set_text(text)
        comp.focus_input()

    def get_buffer(self) -> str:
        if not self._ui_mounted:
            return ""
        return self.query_one("#live-composer", LiveComposer).text

    def get_caret(self) -> int:
        if not self._ui_mounted:
            return 0
        return self.query_one("#live-composer", LiveComposer).get_caret()

    def set_buffer_with_caret(self, text: str, caret: int | None = None) -> None:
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
        if not self._ui_mounted:
            return
        with suppress(Exception):
            self.query_one("#live-composer", LiveComposer).set_image_paste_enabled(enabled)

    def set_disclosure(self, disclosure: DisclosureLevel) -> None:
        self.disclosure = disclosure
        self.set_toast(f"view: {self.disclosure}")
        self.sync_from_store()

    def copy_latest_artifact(self) -> None:
        self.action_copy_latest()

    def toggle_inspector(self) -> None:
        self._apply_inspector_layout()
        self.sync_from_store()

    def cancel_active_turn(self) -> bool:
        return self._cancel_active_turn()

    def request_exit(self) -> None:
        self._request_exit("command_exit")

    def dispatch_wake_payload(self, payload: Any) -> None:
        if self._stopping or self.is_turn_active:
            return
        self._request_bottom_scroll()
        self._start_turn_task(payload)

    def _enqueue_or_run(self, raw_text: str) -> None:
        if self._stopping:
            return
        source, sender = _classify_queued_input(raw_text)
        if self.is_turn_active:
            msg = QueuedInputMessage(
                queue_id=f"q-{uuid.uuid4().hex[:8]}",
                source=source,
                sender=sender,
                text=raw_text,
            )
            self.controller.enqueue_input(msg)
            return
        self._request_bottom_scroll()
        self._start_turn_task(raw_text)

    def _start_turn_task(self, raw_input: Any) -> None:
        self._active_turn_task = asyncio.create_task(self._run_turn_loop(raw_input))

    async def _run_turn_loop(self, initial_input: Any) -> None:
        pending_input: Any = initial_input
        while pending_input is not None and not self._stopping:
            await self._execute_single_turn(pending_input)
            self.completion_adapter.invalidate_paths()
            if self._stopping:
                break
            pending_input = self._pop_next_queued_text()
        self._active_turn_task = None
        if not self._stopping:
            self.store.notify()
            self._sync_scheduler.flush_if_dirty()

    def _pop_next_queued_text(self) -> str | None:
        return self.controller.pop_next_queued_text()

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
        self.controller.current_agent = self.current_agent
        self.controller.available_agents = list(self.available_agents)
        outcome, forwarded = await self.controller.dispatch_slash(
            raw_line,
            mode="workbench",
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
                mode="workbench",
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
        self._plugin_keymap = keymap
        self._cancel_pending_chord()
        self._chord_matcher = ChordMatcher(keymap) if keymap.bindings else None

    def open_external_url(self, url: str) -> bool:
        from fast_agent.mcp.oauth_callback_parse import parse_safe_http_url

        info = parse_safe_http_url(url)
        if info is None:
            return False
        if self._open_url_fn is not None:
            try:
                return bool(self._open_url_fn(info.url))
            except Exception:
                return False
        import webbrowser

        try:
            return bool(webbrowser.open(info.url))
        except Exception:
            return False

    def copy_text(self, text: str) -> bool:
        self.last_copied_text = text
        if self._copy_fn is not None:
            return bool(self._copy_fn(text))
        from fast_agent.ui.live.clipboard import copy_text_pure

        return bool(copy_text_pure(text))

    async def edit_text_externally(
        self,
        text: str,
        cursor: int | None = None,
    ) -> tuple[str, int] | None:
        """Suspend Textual and open ``$EDITOR`` on ``text`` for an open sheet."""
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
            if inspect.iscoroutinefunction(editor_callable):
                return await editor_callable(text, cursor=eff_cursor)
            res = await asyncio.to_thread(editor_callable, text, cursor=eff_cursor)
            return await res if inspect.isawaitable(res) else res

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
        if isinstance(outcome, EditorOutcome):
            return (outcome.text, outcome.cursor) if outcome.changed else None
        if isinstance(outcome, str):
            return (outcome, len(outcome))
        return None

    async def request_elicitation(
        self,
        request: ElicitationSheetRequest,
    ) -> ElicitationResponsePayload:
        """Mount the unified ``ElicitationInteractiveSheet`` and await its resolved payload."""
        prev_phase, prev_detail = self.reducer.begin_elicitation(request)
        try:
            sheet = ElicitationInteractiveSheet(
                request,
                open_url_fn=self.open_external_url,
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
                if w.is_mounted:
                    with suppress(Exception):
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
                        self._unregister_sheet(existing)
                        if existing.is_mounted:
                            with suppress(Exception):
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
            if widget.is_mounted:
                with suppress(Exception):
                    widget.remove()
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

    def _sync_composer_nav_visuals(self) -> None:
        if not self._ui_mounted:
            return
        with suppress(NoMatches, Exception):
            composer = self.query_one("#live-composer", LiveComposer)
            nav_active = self._open_sheet() is None and isinstance(
                self.focused, _EXPANDABLE_WIDGET_TYPES
            )
            composer.set_transcript_navigation_active(nav_active)

    def on_descendant_focus(self, _event: events.DescendantFocus) -> None:
        sheet = self._open_sheet()
        if sheet is not None:
            focused = self.focused
            if focused is None or sheet not in focused.ancestors_with_self:
                sheet.focus()
        self._sync_composer_nav_visuals()

    def on_descendant_blur(self, _event: events.DescendantBlur) -> None:
        self._sync_composer_nav_visuals()

    def _refocus_composer(self) -> None:
        if self._ui_mounted and not self._stopping:
            with suppress(NoMatches):
                self.query_one("#live-composer", LiveComposer).focus_input()
                self._sync_composer_nav_visuals()

    def _register_sheet(self, sheet: WorkbenchSheetWidget) -> None:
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
        if (
            event.key == "shift+tab"
            and self._on_cycle_service_tier is not None
            and self._open_sheet() is None
            and not isinstance(self.focused, _EXPANDABLE_WIDGET_TYPES)
        ):
            composer = self.query_one("#live-composer", LiveComposer)
            if not composer.text.strip():
                event.prevent_default()
                event.stop()
                self._invoke_shortcut(self._on_cycle_service_tier)
                return
        if self._open_sheet() is None and event.key == "tab" and self.focused is None:
            event.prevent_default()
            event.stop()
            self.action_focus_or_toggle_latest()
            return
        if self.store.inspector_open and event.key in ("1", "2", "3", "4"):
            focused = self.focused
            if focused is None or isinstance(focused, (InspectorPanel, VerticalScroll)):
                inspector = self.query_one("#inspector-panel", InspectorPanel)
                tab_map: dict[str, Literal[1, 2, 3, 4]] = {"1": 1, "2": 2, "3": 3, "4": 4}
                inspector.set_tab(tab_map[event.key])
                event.stop()
                return
        # Type-anywhere auto-focus: never swallow typing when #transcript-scroll or Screen holds focus!
        if self._open_sheet() is None:
            composer = self.query_one("#live-composer", LiveComposer)
            inp = composer.query_one("#composer-input", TextArea)
            focused = self.focused
            is_expandable_focus = isinstance(focused, _EXPANDABLE_WIDGET_TYPES)
            is_inspector_hotkey = (
                self.store.inspector_open
                and isinstance(focused, InspectorPanel)
                and event.key
                in ("1", "2", "3", "4", "c", "left_square_bracket", "right_square_bracket")
            )
            is_expandable_hotkey = is_expandable_focus and event.key in (
                "enter",
                "space",
                "c",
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
            )
            if focused is not inp and not is_inspector_hotkey and not is_expandable_hotkey:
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
                    inp.insert(event.character)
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
                    bar.update_queue(self.store.queued_inputs)
                    bar.display = bool(self.store.queued_inputs)
            self.store.notify()
        return popped

    def _collected_history(self) -> list[str]:
        composer_history: list[str] = []
        if self._ui_mounted:
            with suppress(NoMatches):
                composer_history = self.query_one("#live-composer", LiveComposer).get_history()
        return collect_prompt_history(composer_history, self.store)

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
            pre_open_draft = comp.text
            pre_open_caret = comp.get_caret()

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
                    live_draft = comp.text
                    live_caret = comp.get_caret()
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
                bar.update_queue(self.store.queued_inputs)
                bar.display = bool(self.store.queued_inputs)
        if isinstance(res, QueueActionResult) and res.action == "edit" and self._ui_mounted:
            with suppress(NoMatches):
                comp = self.query_one("#live-composer", LiveComposer)
                if comp.text.strip():
                    merged = f"{comp.text}\n{res.text}"
                else:
                    merged = res.text
                comp.apply_external_edit(merged, len(merged))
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

        draft = ta.text
        cursor_offset = LiveComposer._cursor_offset(ta)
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
                if ta.text == draft:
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

    def action_toggle_disclosure(self) -> None:
        from fast_agent.ui.live.styles import cycle_disclosure_level

        self.disclosure = cycle_disclosure_level(self.disclosure)
        self.set_toast(f"view: {self.disclosure}")
        self.sync_from_store()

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
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        self._sticky_bottom = False
        self._pending_bottom_scroll = False
        scroll.release_anchor()
        scroll._anchored = False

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
                if wrap:
                    self._refocus_composer()
                    return
                target = expandables[0]
                target.focus()
                target.scroll_visible(animate=False)
                if delta < 0:
                    self._refresh_header_and_phase()
                self._sync_composer_nav_visuals()
                return
            if nxt >= len(expandables):
                self._refocus_composer()
                return
            expandables[nxt].focus()
            expandables[nxt].scroll_visible(animate=False)
            if delta < 0:
                self._refresh_header_and_phase()
            self._sync_composer_nav_visuals()
            return
        target = expandables[-1] if delta < 0 else expandables[0]
        target.focus()
        target.scroll_visible(animate=False)
        if delta < 0:
            self._refresh_header_and_phase()
        self._sync_composer_nav_visuals()

    def action_focus_or_toggle_latest(self) -> None:
        self._sync_scheduler.flush_if_dirty()
        expandables = self._list_expandable_widgets()
        if expandables:
            self._release_sticky_bottom()
            latest = expandables[-1]
            latest.focus()
            latest.scroll_visible(animate=False)
            self._refresh_header_and_phase()
            self._sync_composer_nav_visuals()

    def _invoke_shortcut(self, cb: Callable[[], str | None] | None) -> None:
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
        self._invoke_shortcut(self._on_cycle_service_tier)

    def action_toggle_multiline(self) -> None:
        self.multiline_mode = not self.multiline_mode
        mode_lbl = "multiline (Alt+Enter submits)" if self.multiline_mode else "normal"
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
        if self._chord_matcher is None or not self._chord_matcher.is_pending:
            return
        miss = self._chord_matcher.flush_timeout(now=time.monotonic())
        if miss is not None:
            self.set_toast("", duration_s=0.0)
            if self._open_sheet() is None and self._ui_mounted and not self._stopping:
                await self._replay_chord_events(miss.buffered_events)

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
        if self._on_plugin_shortcut is not None:
            await self._on_plugin_shortcut(binding)
            return

        cmd = binding.command
        if self.is_turn_active:
            from fast_agent.ui.live.slash_policy import classify_live_slash_input

            policy = classify_live_slash_input(cmd, is_turn_active=True)
            if policy == "IMMEDIATE":
                await self._handle_slash_command(cmd)
            else:
                self.controller.enqueue_input(
                    QueuedInputMessage(
                        queue_id=f"q-{uuid.uuid4().hex[:8]}",
                        text=cmd,
                        source="user",
                        sender=None,
                    )
                )
                self.set_toast(f"{cmd} queued")
            return

        await self._handle_slash_command(cmd)

    async def on_event(self, event: events.Event) -> None:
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
            if self._chord_matcher is not None and not self._replaying_chord:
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
        if self._active_turn_task is not None and not self._active_turn_task.done():
            self._active_turn_task.cancel()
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
            self.query_one("#live-composer", LiveComposer).focus_input()
            return
        if self.is_turn_active and self._cancel_active_turn():
            self.set_toast("cancelling turn...")
            return
        self.query_one("#live-composer", LiveComposer).focus_input()

    def action_handle_ctrl_o(self) -> None:
        if self._offer_to_sheet("ctrl_o"):
            return
        if self.allow_mode_switch:
            if self.store.active_elicitation is not None or self._open_sheet() is not None:
                self.set_toast("finish or Esc active prompt before Ctrl+O")
                return
            comp = self.query_one("#live-composer", LiveComposer)
            self.saved_draft = comp.text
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
            composer.clear_text()
            self._clear_draft_attachments_state(refresh=False)
            self.set_toast("composer cleared")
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
        if not composer.text.strip():
            self._request_exit("ctrl_d")
