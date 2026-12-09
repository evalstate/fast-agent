"""Textual 8.2.8 ANSI-16 Workbench TUI (single VerticalScroll, F4 inspector, sheets, queue drain)."""

from __future__ import annotations

import asyncio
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
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import TextArea

from fast_agent.config import get_settings
from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.ui.live.clipboard import copy_text_pure, strip_copy_chrome
from fast_agent.ui.live.command_io import (
    LIVE_EXTRA_COMMANDS,
    LiveCommandIO,
)
from fast_agent.ui.live.controller import (
    LiveSessionController,
    supports_live_image_paste,
)
from fast_agent.ui.live.model import (
    CopyArtifact,
    ElicitationResponsePayload,
    ElicitationSheetRequest,
    QueuedInputMessage,
    SessionActivityStore,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import (
    current_spinner_tick,
    render_phase_ribbon,
    render_shortcuts_card,
    render_status_bar,
)
from fast_agent.ui.live.sheet_host import (
    InteractiveSheet,
    SheetHost,
    TextSheet,
    make_copy_picker_sheet,
    make_selection_sheet,
)
from fast_agent.ui.live.sheets import ElicitationSheet, WorkbenchSheetWidget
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
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from textual import events
    from textual.driver import Driver
    from textual.widget import Widget

    from fast_agent.ui.live.styles import DisclosureLevel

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
            app_dims = (
                (int(app_size.width), int(app_size.height)) if app_size is not None else None
            )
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
            """Enable cell-coordinate SGR click, wheel, and button-drag (`?1002h`) without `?1003h` or `?1016h`."""
            if not self._mouse:
                return
            write = self.write
            write("\x1b[?1003l")
            write("\x1b[?1016l")
            write("\x1b[?1000h")
            write("\x1b[?1002h")
            write("\x1b[?1015h")
            write("\x1b[?1006h")
            self.flush()

        def _enable_mouse_pixels(self) -> None:
            """Keep SGR mouse reporting in cell coordinates.

            `run_input_thread` suppresses DEC Mode 2048 (`CSI 48;...t`) in-band resize
            packets so kernel `TIOCGWINSZ` stays the single source of truth; enabling
            `?1016h` pixel mouse reporting without feeding `CSI 48;...t` to `XTermParser`
            leaves `terminal_pixel_size` unset and delivers raw pixel coordinates as cells.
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

        def start_application_mode(self) -> None:
            with suppress(RuntimeError):
                self._loop = asyncio.get_running_loop()
            super().start_application_mode()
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
            decode = getincrementaldecoder("utf-8")(errors="replace").decode

            try:
                while not self.exit_event.is_set():
                    try:
                        ready = selector.select(0.1)
                    except (OSError, ValueError):
                        self._trigger_hangup()
                        return
                    for idx, (_key, mask) in enumerate(ready):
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
                            has_tty_size = False
                            with suppress(OSError, ValueError):
                                sz = os.get_terminal_size(fileno)
                                has_tty_size = sz.columns > 0 and sz.lines > 0
                            self._sync_pty_size()
                            unicode_data = decode(raw, final=False)
                            if "\x1b_G" in unicode_data:
                                unicode_data = _KITTY_APC_ACK_RE.sub("", unicode_data)
                            if has_tty_size and "\x1b[48;" in unicode_data:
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


class _TranscriptScroll(VerticalScroll):
    """Transcript scroll container that unsticks auto-scroll immediately on upward wheel scroll."""

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        super()._on_mouse_scroll_up(event)
        if not event.ctrl and not event.shift and self.max_scroll_y > 0:
            app = self.app
            if isinstance(app, WorkbenchApp):
                app._on_transcript_user_scroll(scrolling_up=True)

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        super()._on_mouse_scroll_down(event)
        if not event.ctrl and not event.shift and self.max_scroll_y > 0:
            app = self.app
            if isinstance(app, WorkbenchApp):
                app._on_transcript_user_scroll(scrolling_up=False)


class WorkbenchApp(App[str | None]):
    """Full-screen ANSI-16 Textual workbench with single-scroll transcript and zero-chrome copy."""

    ansi_color: Any = True
    ENABLE_COMMAND_PALETTE = False
    AUTO_FOCUS = "#composer-input"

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
        Binding("ctrl+l", "force_redraw", "Clear screen", show=False, priority=True),
        Binding("ctrl+g", "cycle_agent", "Cycle agent", show=False, priority=True),
        Binding("pageup", "scroll_transcript_page(-1)", "Page up", show=False, priority=True),
        Binding("pagedown", "scroll_transcript_page(1)", "Page down", show=False, priority=True),
        Binding("shift+pageup", "scroll_transcript_page(-1)", "Page up", show=False, priority=True),
        Binding("shift+pagedown", "scroll_transcript_page(1)", "Page down", show=False, priority=True),
        Binding("ctrl+home", "scroll_transcript_top", "Top", show=False, priority=True),
        Binding("ctrl+end", "scroll_to_live", "Live bottom", show=False, priority=True),
        Binding("end", "scroll_to_live", "Live bottom", show=False),
        Binding("escape", "handle_escape", "Stop/Close", show=False, priority=True),
        Binding("ctrl+c", "handle_ctrl_c", "Cancel/Exit", show=False, priority=True),
        Binding("ctrl+d", "handle_ctrl_d", "Exit", show=False, priority=True),
        Binding("ctrl+o", "handle_ctrl_o", "Return", show=False, priority=True),
    ]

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
        inspect_only: bool = False,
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

        self.reducer.set_active_agent(
            self.current_agent,
            available_agents=self.available_agents,
            notify=False,
        )
        self.controller.attach_view(self)

        self.inspect_only = inspect_only
        self.auto_focus = "#transcript-scroll" if inspect_only else "#composer-input"
        self.allow_mode_switch = allow_mode_switch
        self.initial_draft = initial_draft
        self.saved_draft: str = initial_draft
        self.saved_history: list[str] = list(initial_history)
        self.multiline_mode: bool = initial_multiline
        self._initial_adopted_turn_task: asyncio.Task[Any] | None = adopted_turn_task
        self._external_cancel_turn = external_cancel_turn
        self._switching_mode: bool = False
        self.handoff_turn_task: asyncio.Task[Any] | None = None

        self.disclosure: DisclosureLevel = "detail" if inspect_only else "minimal"
        self._ui_mounted: bool = False
        self._active_turn_task: asyncio.Task[None] | None = None
        self._unsubscribe_store: Callable[[], None] | None = None
        self._notice_widgets: dict[str, LifecycleWhisperWidget] = {}
        self._turn_containers: dict[str, TranscriptTurnContainer] = {}
        self._sealed_synced_turn_ids: set[str] = set()
        self._cleared_notice_ids: set[str] = set()
        self._cleared_turn_ids: set[str] = set()
        self._last_sync_turn_ids: tuple[str, ...] = ()
        self._last_sync_disclosure: DisclosureLevel | None = None
        self._last_sync_raw_mode: bool = False
        self._sticky_bottom: bool = True
        self._pending_bottom_scroll: bool = True
        self._tick: int = 0
        self._toast_text: str = ""
        self._toast_expires_at: float = 0.0
        self._last_ctrl_c_at: float = 0.0
        self._sync_pending: bool = False
        self._stopping: bool = False
        self._suspended_for_shell: bool = False
        self._restore_sighup: Callable[[], None] | None = None
        self._suppress_hc_enter_until: float = 0.0
        self.shortcuts_open: bool = False
        self.last_copied_text: str | None = None

        from fast_agent.ui.prompt.completion_adapter import CompletionAdapter

        self.completion_adapter = (
            completion_adapter
            if completion_adapter is not None
            else CompletionAdapter(
                agents=self.available_agents,
                current_agent=self.current_agent,
                agent_provider=self.prompt_provider,
                session_manager=self.session_manager,
                live_extra_commands=LIVE_EXTRA_COMMANDS,
            )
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
            yield _TranscriptScroll(id="transcript-scroll")
            inspector = InspectorPanel(self.store, id="inspector-panel")
            inspector.display = self.store.inspector_open
            yield inspector
        ribbon = ChromeStatic("", id="phase-ribbon")
        ribbon.display = False
        yield ribbon
        badge = ChromeStatic("", id="live-badge")
        badge.display = False
        yield badge
        queued_bar = QueuedInputBar("", id="queued-bar")
        queued_bar.display = bool(self.store.queued_inputs)
        yield queued_bar
        if self.inspect_only:
            yield ChromeStatic(
                Text(
                    "Transcript view · Tab block · Enter fold · y/Ctrl+Y copy · Esc/Ctrl+O/q return",
                    style=resolve_style("muted"),
                ),
                id="inspect-banner",
            )
        else:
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
        yield ChromeStatic(self._render_keybar(), id="keybar")

    def adopt_turn_task(self, task: asyncio.Task[Any]) -> None:
        """Adopt an in-flight turn task handed off from StreamSession via Ctrl+O."""
        if task.done():
            return

        async def _await_adopted_and_drain() -> None:
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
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
        if (
            not self.is_headless
            and driver is not None
            and not getattr(driver, "is_inline", False)
        ):
            with suppress(Exception):
                driver.write("\x1b[2J")
        self.refresh(repaint=True, layout=True)

    def get_driver_class(self) -> type[Driver]:
        cls = super().get_driver_class()
        if (
            _HANGUP_SAFE_LINUX_DRIVER_CLS is not None
            and cls.__name__ == "LinuxDriver"
        ):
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
        self._request_bottom_scroll()
        self.sync_from_store()
        self.call_later(self._request_bottom_scroll)

        if not self.inspect_only:
            comp = self.query_one("#live-composer", LiveComposer)
            if self.saved_history:
                comp.set_history(self.saved_history)
            if self.initial_draft:
                comp.set_text(self.initial_draft)
            comp.focus_input()
        else:
            self.query_one("#transcript-scroll", VerticalScroll).focus()
        self.call_after_refresh(self._clear_and_repaint_alt_screen)

    def _begin_shutdown(self) -> None:
        self._stopping = True
        if self._switching_mode:
            if self._active_turn_task is not None and not self._active_turn_task.done():
                self.handoff_turn_task = self._active_turn_task
                self._active_turn_task = None
        elif self._active_turn_task is not None and not self._active_turn_task.done():
            self._active_turn_task.cancel()
        if self._ui_mounted:
            for sheet in list(self.query(ElicitationSheet)):
                sheet.action_cancel()
            for wb_sheet in list(self.query(WorkbenchSheetWidget)):
                wb_sheet.host.finish(None)
        if (
            self.store.active_elicitation is not None
            and not self._switching_mode
            and not self.inspect_only
        ):
            req = self.store.active_elicitation
            if req.future is not None and not req.future.done():
                req.future.set_result(ElicitationResponsePayload(action="cancel", data=None))
            self.reducer.end_elicitation(notify=False)

    def _request_exit(self, result: str | None) -> None:
        self._begin_shutdown()
        self.exit(result)

    def on_unmount(self) -> None:
        if self._restore_sighup is not None:
            self._restore_sighup()
            self._restore_sighup = None
        if not self.inspect_only:
            with suppress(Exception):
                comp = self.query_one("#live-composer", LiveComposer)
                self.saved_history = comp.get_history()
        self._begin_shutdown()
        self._ui_mounted = False
        if self._unsubscribe_store is not None:
            self._unsubscribe_store()
            self._unsubscribe_store = None

    def _check_resize(self) -> None:
        super()._check_resize()
        if self._ui_mounted:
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
        if not self._ui_mounted:
            return
        self._apply_inspector_layout()
        self._refresh_header_and_phase()
        self._clear_and_repaint_alt_screen()
        self.call_after_refresh(self._scroll_to_bottom_if_sticky)

    def on_resize(self, _event: events.Resize) -> None:
        self._after_screen_resized()

    def on_app_focus(self, _event: events.AppFocus) -> None:
        if self._stopping or not self.is_running:
            return
        sync_fn = getattr(self._driver, "_sync_pty_size", None)
        if callable(sync_fn):
            sync_fn()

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
                self.sync_from_store()
                self._clear_and_repaint_alt_screen()
                if not self.inspect_only and self._open_sheet() is None:
                    with suppress(NoMatches, Exception):
                        self.query_one("#live-composer", LiveComposer).focus_input()
        return outcome

    def _on_store_changed(self, _version: int) -> None:
        if not self._ui_mounted or self._suspended_for_shell:
            return
        if not self._sync_pending:
            self._sync_pending = True
            self.call_later(self._flush_store_sync)

    def _flush_store_sync(self) -> None:
        self._sync_pending = False
        if self._ui_mounted and not self._suspended_for_shell:
            self.sync_from_store()

    def _on_tick(self) -> None:
        if not self._ui_mounted or self._stopping or self._suspended_for_shell:
            return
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

    def set_toast(self, message: str, *, duration_s: float = 2.5) -> None:
        self._toast_text = message
        self._toast_expires_at = time.monotonic() + duration_s
        self._refresh_header_and_phase()

    def sync_from_store(self) -> None:
        """Synchronize transcript widgets, header, phase ribbon, queue bar, and inspector."""
        if not self._ui_mounted:
            return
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

        visible_notices = [
            n for n in self.store.pre_turn_notices if n.item_id not in self._cleared_notice_ids
        ]
        visible_turns = [t for t in self.store.turns if t.turn_id not in self._cleared_turn_ids]

        current_turn_ids = tuple(t.turn_id for t in visible_turns)
        prev_len = len(self._last_sync_turn_ids)
        if (
            len(current_turn_ids) < prev_len
            or current_turn_ids[:prev_len] != self._last_sync_turn_ids
            or self._last_sync_disclosure != self.disclosure
            or self._last_sync_raw_mode != self.store.raw_stream_mode
        ):
            self._sealed_synced_turn_ids.clear()
        self._last_sync_turn_ids = current_turn_ids
        self._last_sync_disclosure = self.disclosure
        self._last_sync_raw_mode = self.store.raw_stream_mode

        live_notice_ids = {n.item_id for n in visible_notices}
        turn_by_id = {t.turn_id: t for t in visible_turns}
        for nid in list(self._notice_widgets):
            if nid not in live_notice_ids:
                self._notice_widgets.pop(nid).remove()
        for tid in list(self._turn_containers):
            existing_turn = turn_by_id.get(tid)
            if existing_turn is None or self._turn_containers[tid].turn is not existing_turn:
                self._turn_containers.pop(tid).remove()
                self._sealed_synced_turn_ids.discard(tid)

        for notice in visible_notices:
            existing_notice = self._notice_widgets.get(notice.item_id)
            if existing_notice is None:
                widget = LifecycleWhisperWidget(notice, id=f"notice-{notice.item_id}")
                self._notice_widgets[notice.item_id] = widget
                scroll.mount(widget)
            else:
                existing_notice.refresh_from_item(notice)

        for t_idx, turn in enumerate(visible_turns):
            model_lbl = self.store.world.model if t_idx == 0 else None
            container = self._turn_containers.get(turn.turn_id)
            if container is not None and turn.turn_id in self._sealed_synced_turn_ids:
                continue
            if container is None:
                container = TranscriptTurnContainer(
                    turn,
                    disclosure=self.disclosure,
                    model_label=model_lbl,
                    id=f"turn-{turn.turn_id}",
                )
                self._turn_containers[turn.turn_id] = container
                scroll.mount(container)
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

        if not self.inspect_only:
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
        cols = max(24, keybar_widget.content_region.width or (self.size.width if self.size.width > 4 else 80))

        ribbon_widget = self.query_one("#phase-ribbon", ChromeStatic)
        if not self.inspect_only:
            ribbon_widget.display = False
            comp = self.query_one("#live-composer", LiveComposer)
            comp.set_multiline(self.multiline_mode)
            comp.update_phase_rule(
                self.store.world,
                self.store.active_turn,
                tick=self._tick,
                active_elicitation=self.store.active_elicitation,
            )
        else:
            ribbon = render_phase_ribbon(
                self.store.world,
                self.store.active_turn,
                cols=cols,
                tick=self._tick,
                active_elicitation=self.store.active_elicitation,
            )
            if ribbon is not None:
                ribbon_widget.display = True
                ribbon_widget.update(ribbon)
            else:
                ribbon_widget.display = False

        shortcuts_widget = self.query_one("#shortcuts-panel", ChromeStatic)
        if self.shortcuts_open and not self.inspect_only and self._open_sheet() is None:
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
        badge.display = show_badge
        if show_badge:
            badge.update(Text("↓ live (End)", style=resolve_style("state.attention")))

        keybar_widget.update(self._render_keybar())

    def _render_keybar(self) -> Text:
        mode_tag = self.disclosure
        if self.inspect_only:
            return Text(
                f"Transcript · Esc/Ctrl+O/q back · Tab block · Enter fold · y/Ctrl+Y copy · F3 {mode_tag} · F4 metrics",
                style=resolve_style("muted"),
            )
        keybar_w = self.query("#keybar")
        inner_w = keybar_w.first().content_region.width if keybar_w else 0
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

    def on_live_composer_submitted(self, event: LiveComposer.Submitted) -> None:
        text = event.text.strip()
        if not text:
            return
        if text.startswith("!") and self.is_turn_active:
            self._enqueue_or_run(text)
            return
        if text.startswith(("/", "@", "!")) or (text.startswith("#") and not text.startswith("###")):
            self.run_worker(self._handle_slash_command(text), exclusive=False)
            return
        self._enqueue_or_run(text)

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
            event.prevent_default()
            event.stop()
            self.handle_hc_paste(event.text)
            return
        if not self.inspect_only and self._open_sheet() is None and event.text:
            composer = self.query_one("#live-composer", LiveComposer)
            inp = composer.query_one("#composer-input", TextArea)
            if self.focused is not inp:
                composer.mark_paste_in_progress()
                inp.insert(event.text)
                inp.focus()
                event.stop()

    # -- LiveFrontendView public hooks ---------------------------------------

    def set_buffer(self, text: str) -> None:
        if self.inspect_only or not self._ui_mounted:
            return
        comp = self.query_one("#live-composer", LiveComposer)
        comp.set_text(text)
        comp.focus_input()

    def get_buffer(self) -> str:
        if self.inspect_only or not self._ui_mounted:
            return ""
        return self.query_one("#live-composer", LiveComposer).text

    def set_agents(self, agents: Sequence[str], *, current_agent: str | None = None) -> None:
        self.available_agents = list(agents)
        if current_agent is not None:
            self.current_agent = current_agent
            self.command_io.agent_name = current_agent
        if not self.inspect_only and self._ui_mounted:
            with suppress(Exception):
                self.query_one("#live-composer", LiveComposer).set_agents(self.available_agents)

    def set_image_paste_enabled(self, enabled: bool) -> None:
        if self.inspect_only or not self._ui_mounted:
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
        if self.inspect_only or self.is_turn_active:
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
            if self._stopping:
                break
            pending_input = self._pop_next_queued_text()
        self._active_turn_task = None
        if not self._stopping:
            self.store.notify()

    def _pop_next_queued_text(self) -> str | None:
        return self.controller.pop_next_queued_text()

    def set_active_agent(self, agent_name: str) -> None:
        self.current_agent = agent_name
        self.command_io.agent_name = agent_name
        self.controller.set_active_agent(agent_name, command_io=self.command_io)
        self._sync_composer_image_paste()

    def _sync_composer_image_paste(self) -> None:
        if self.inspect_only or not self.is_running:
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
        )
        self.current_agent = self.controller.current_agent
        self.available_agents = list(self.controller.available_agents)
        if not outcome.handled and forwarded is None:
            self._enqueue_or_run(raw_line)
        elif forwarded is not None:
            self._enqueue_or_run(forwarded)

    async def _execute_single_turn(self, raw_input: Any) -> None:
        self.controller.current_agent = self.current_agent
        self.controller.available_agents = list(self.available_agents)
        await self.controller.execute_turn(
            raw_input,
            mode="workbench",
            command_io=self.command_io,
            cancel_uncancels_task=True,
            is_turn_active=False,
        )
        self.current_agent = self.controller.current_agent
        self.available_agents = list(self.controller.available_agents)

    async def request_elicitation(
        self,
        request: ElicitationSheetRequest,
    ) -> ElicitationResponsePayload:
        """Mount an inline ``ElicitationSheet`` and await its resolved payload."""
        loop = asyncio.get_running_loop()
        if request.future is None:
            request.future = loop.create_future()
        prev_phase, prev_detail = self.reducer.begin_elicitation(request)

        def _on_resolve(_payload: ElicitationResponsePayload) -> None:
            self.reducer.end_elicitation(restore_phase=prev_phase, restore_detail=prev_detail)
            if not self.inspect_only and self._ui_mounted:
                self.query_one("#live-composer", LiveComposer).focus_input()

        sheet = ElicitationSheet(request, on_resolve=_on_resolve)
        await self.mount(sheet)
        try:
            return await request.future
        finally:
            if request.future is not None and not request.future.done():
                request.future.set_result(ElicitationResponsePayload(action="cancel", data=None))
            if self.store.active_elicitation is request:
                self.reducer.end_elicitation(restore_phase=prev_phase, restore_detail=prev_detail)
            if sheet.is_mounted:
                sheet.remove()

    async def run_sheet(
        self,
        sheet: InteractiveSheet[Any],
        *,
        on_receipt: Callable[[str], None] | None = None,
    ) -> Any:
        """Mount a docked ``WorkbenchSheetWidget`` replacing the composer dock while open."""
        for existing in list(self.query(WorkbenchSheetWidget)):
            existing.host.finish(None)
            if existing.is_mounted:
                existing.remove()

        widget_ref: list[WorkbenchSheetWidget | None] = [None]

        def _set_composer_dock_visible(visible: bool) -> None:
            if not self._ui_mounted or self.inspect_only:
                return
            for sel in ("#live-composer", "#keybar"):
                with suppress(NoMatches):
                    self.query_one(sel).display = visible

        def _default_receipt(msg: str) -> None:
            if self.reducer is not None and hasattr(self.reducer, "add_notice"):
                self.reducer.add_notice("info", msg)

        def _on_redraw() -> None:
            w = widget_ref[0]
            if w is not None and w.is_mounted:
                w.refresh_sheet()

        def _other_open_sheets(exclude: WorkbenchSheetWidget | None) -> list[WorkbenchSheetWidget]:
            return [
                s
                for s in self.query(WorkbenchSheetWidget)
                if s is not exclude and not s.host.closed
            ]

        def _on_finish(_res: Any) -> None:
            w = widget_ref[0]
            if w is not None and w.is_mounted:
                w.remove()
            if not _other_open_sheets(w):
                _set_composer_dock_visible(True)
                self._refocus_composer()

        host: SheetHost[Any] = SheetHost(
            sheet,
            on_redraw=_on_redraw,
            on_receipt=on_receipt or _default_receipt,
            on_finish=_on_finish,
        )
        widget = WorkbenchSheetWidget(host)
        widget_ref[0] = widget
        _set_composer_dock_visible(False)
        await self.mount(widget)
        try:
            return await host.future
        finally:
            host.finish(None)
            if widget.is_mounted:
                widget.remove()
            if not _other_open_sheets(widget):
                _set_composer_dock_visible(True)
                self._refocus_composer()

    async def _prompt_text_sheet(
        self,
        prompt: str,
        default: str | None,
        allow_empty: bool,
    ) -> str | None:
        return await self.run_sheet(
            TextSheet(prompt, default=default, allow_empty=allow_empty)
        )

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

    def _refocus_composer(self) -> None:
        if not self.inspect_only and self._ui_mounted:
            self.query_one("#live-composer", LiveComposer).focus_input()

    def _open_sheet(self) -> ElicitationSheet | WorkbenchSheetWidget | None:
        for cls in (ElicitationSheet, WorkbenchSheetWidget):
            matches = self.query(cls)
            if matches:
                return matches.first()
        return None

    def on_key(self, event: events.Key) -> None:
        if event.key == "enter" and self.consume_suppressed_hc_enter():
            event.prevent_default()
            event.stop()
            return
        if self.inspect_only and self._open_sheet() is None:
            if event.key == "q":
                event.stop()
                self._request_exit("return_to_stream")
                return
            if event.key == "y":
                event.stop()
                self.action_copy_latest()
                return
        if (
            event.key == "shift+tab"
            and not self.inspect_only
            and self._on_cycle_service_tier is not None
            and self._open_sheet() is None
        ):
            composer = self.query_one("#live-composer", LiveComposer)
            if not composer.text.strip():
                event.prevent_default()
                event.stop()
                self._invoke_shortcut(self._on_cycle_service_tier)
                return
        if self.store.inspector_open and event.key in ("1", "2", "3"):
            focused = self.focused
            if focused is None or isinstance(focused, (InspectorPanel, VerticalScroll)):
                inspector = self.query_one("#inspector-panel", InspectorPanel)
                tab_map: dict[str, Literal[1, 2, 3]] = {"1": 1, "2": 2, "3": 3}
                inspector.set_tab(tab_map[event.key])
                event.stop()
                return
        # Type-anywhere auto-focus: never swallow typing when #transcript-scroll or Screen holds focus!
        if not self.inspect_only and self._open_sheet() is None:
            composer = self.query_one("#live-composer", LiveComposer)
            inp = composer.query_one("#composer-input", TextArea)
            focused = self.focused
            is_expandable_focus = isinstance(
                focused,
                (MinimalRollupWidget, SandboxCellWidget, ToolRowWidget, ReasoningWidget, PeerCardWidget),
            )
            is_inspector_hotkey = (
                self.store.inspector_open
                and isinstance(focused, InspectorPanel)
                and event.key in ("1", "2", "3", "c", "left_square_bracket", "right_square_bracket")
            )
            is_expandable_hotkey = is_expandable_focus and event.key in ("enter", "space", "c", "o", "r", "up", "down", "j", "k")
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
        if self.inspect_only or self._open_sheet() is not None:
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

    def action_copy_latest(self) -> None:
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

    def action_force_redraw(self) -> None:
        if not self.inspect_only:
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
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        expandables: list[Widget] = []
        for widget in scroll.walk_children():
            if not widget.display:
                continue
            if isinstance(
                widget,
                (MinimalRollupWidget, SandboxCellWidget, ToolRowWidget, ReasoningWidget, PeerCardWidget),
            ):
                if isinstance(widget, PeerCardWidget) and len(widget.item.body.strip().splitlines()) <= 6:
                    continue
                expandables.append(widget)
        return expandables

    def action_step_expandable(self, delta: int) -> None:
        expandables = self._list_expandable_widgets()
        if not expandables:
            self._refocus_composer()
            return
        focused = self.focused
        if focused is not None and focused in expandables:
            idx = expandables.index(focused)
            nxt = idx + delta
            if nxt < 0:
                expandables[0].focus()
                expandables[0].scroll_visible(animate=False)
                return
            if nxt >= len(expandables):
                self._refocus_composer()
                return
            expandables[nxt].focus()
            expandables[nxt].scroll_visible(animate=False)
            return
        target = expandables[-1] if delta < 0 else expandables[0]
        target.focus()
        target.scroll_visible(animate=False)

    def action_focus_or_toggle_latest(self) -> None:
        expandables = self._list_expandable_widgets()
        if expandables:
            latest = expandables[-1]
            latest.focus()
            latest.scroll_visible(animate=False)
        else:
            self.query_one("#transcript-scroll", VerticalScroll).focus()

    def _invoke_shortcut(self, cb: Callable[[], str | None] | None) -> None:
        if cb is None:
            return
        try:
            msg = cb()
        except Exception as exc:
            msg = str(exc)
        if msg:
            self.set_toast(msg)
        if not self.inspect_only and self._open_sheet() is None and not self.store.inspector_open:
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

    def action_scroll_transcript_page(self, direction: int) -> None:
        sheet = self._open_sheet()
        if isinstance(sheet, WorkbenchSheetWidget):
            from fast_agent.ui.live.sheet_host import KeyEvent as SheetKeyEvent

            sheet.host.handle_event(SheetKeyEvent("pageup" if direction < 0 else "pagedown"))
            sheet._refresh_sheet()
            return
        if isinstance(sheet, ElicitationSheet):
            if direction < 0:
                sheet.scroll_page_up(animate=False)
            else:
                sheet.scroll_page_down(animate=False)
            return
        if not self._ui_mounted:
            return
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        step = max(3, scroll.size.height - 2)
        target_y = max(
            0.0,
            min(float(scroll.max_scroll_y), float(scroll.scroll_y) + (direction * step)),
        )
        if direction < 0:
            self._sticky_bottom = False
            self._pending_bottom_scroll = False
            scroll.release_anchor()
            scroll._anchored = False
            scroll.scroll_to(y=target_y, animate=False, immediate=True)
        else:
            scroll.scroll_to(y=target_y, animate=False, immediate=True)
            if target_y >= scroll.max_scroll_y - 0.5:
                self._sticky_bottom = True
                scroll.anchor()
        self._refresh_header_and_phase()

    def action_scroll_transcript_top(self) -> None:
        if self._open_sheet() is not None or not self._ui_mounted:
            return
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        self._sticky_bottom = False
        self._pending_bottom_scroll = False
        scroll.release_anchor()
        scroll._anchored = False
        scroll.scroll_home(animate=False, immediate=True)
        self._refresh_header_and_phase()

    @staticmethod
    def _is_scroll_passthrough_widget(widget: Any) -> bool:
        node = widget
        while node is not None:
            if getattr(node, "id", None) in ("transcript-scroll", "inspector-panel"):
                return True
            node = getattr(node, "parent", None)
        return False

    def _scroll_transcript_wheel(
        self, direction: int, event: events.MouseScrollUp | events.MouseScrollDown
    ) -> None:
        if not self._ui_mounted or self._open_sheet() is not None:
            return
        if self._is_scroll_passthrough_widget(event.widget):
            return
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        if scroll.max_scroll_y <= 0:
            return
        step = 3
        target_y = max(
            0.0,
            min(float(scroll.max_scroll_y), float(scroll.scroll_y) + (direction * step)),
        )
        if direction < 0:
            self._sticky_bottom = False
            self._pending_bottom_scroll = False
            scroll.release_anchor()
            scroll._anchored = False
            scroll.scroll_to(y=target_y, animate=False, immediate=True)
        else:
            scroll.scroll_to(y=target_y, animate=False, immediate=True)
            if target_y >= scroll.max_scroll_y - 0.5:
                self._sticky_bottom = True
                scroll.anchor()
        event.stop()
        self._refresh_header_and_phase()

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
        sheet = self._open_sheet()
        if sheet is not None:
            sheet.action_cancel()
            return
        if self.shortcuts_open:
            self.close_shortcuts()
            return
        if not self.inspect_only:
            comp = self.query_one("#live-composer", LiveComposer)
            if comp.dismiss_completion_menu():
                return
        if self.inspect_only:
            self._request_exit("return_to_stream")
            return
        if self.store.inspector_open:
            self.action_toggle_inspector()
            return
        if self.is_turn_active and self._cancel_active_turn():
            self.set_toast("cancelling turn...")
            return
        self.query_one("#live-composer", LiveComposer).focus_input()

    def action_handle_ctrl_o(self) -> None:
        if self.inspect_only:
            self._request_exit("return_to_stream")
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
        sheet = self._open_sheet()
        if sheet is not None:
            sheet.action_cancel()
            return
        if self.is_turn_active and self._cancel_active_turn():
            self.set_toast("cancelling turn...")
            return
        if not self.inspect_only:
            composer = self.query_one("#live-composer", LiveComposer)
            if composer.text.strip():
                composer.clear_text()
                self.set_toast("composer cleared")
                return
        now = time.monotonic()
        if now - self._last_ctrl_c_at <= 2.0:
            self._request_exit("ctrl_c")
            return
        self._last_ctrl_c_at = now
        self.set_toast("ctrl+c again to exit", duration_s=2.0)

    def action_handle_ctrl_d(self) -> None:
        sheet = self._open_sheet()
        if sheet is not None:
            sheet.action_cancel()
            return
        if self.inspect_only:
            self._request_exit("return_to_stream")
            return
        composer = self.query_one("#live-composer", LiveComposer)
        if not composer.text.strip():
            self._request_exit("ctrl_d")
