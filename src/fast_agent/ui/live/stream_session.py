"""Interactive primary-screen stream session (`--live-mode stream`).

Drives ``PrimaryStreamRenderer`` on a shared ``SessionActivityStore`` with a
single raw POSIX stdin reader (or injectable async byte queue for tests),
incremental UTF-8 + ANSI escape + bracketed paste state machine, inline MCP
elicitation, OSC 133 prompt marks, and ``Ctrl+O`` Workbench handoff.
"""

from __future__ import annotations

import asyncio
import codecs
import errno
import glob
import io
import os
import re
import shutil
import signal
import sys
import time
import uuid
from collections import deque
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TextIO, cast

from rich.cells import chop_cells
from rich.text import Text

from fast_agent.command_actions.models import TerminalInteractionUnavailable
from fast_agent.core.logging.logger import get_logger
from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.integrations.herdr_lifecycle import report_queued_input
from fast_agent.ui.live.command_io import (
    LIVE_EXTRA_COMMANDS,
    collect_prompt_history,
    create_queue_sheet,
    draft_token_style_slot,
    extract_mentioned_paths,
    format_draft_pill,
    history_initial_query_for_draft,
    is_leading_file_mention,
    scan_draft_tokens,
)
from fast_agent.ui.live.composer_sheets import (
    HistorySearchSheet,
    HistorySelection,
    QueueActionResult,
    pop_last_user_queued_input,
)
from fast_agent.ui.live.draft_tokens import DraftFileAliases
from fast_agent.ui.live.find_file_sheet import FindFileResult, FindFileSheet
from fast_agent.ui.live.frame_scheduler import FrameScheduler
from fast_agent.ui.live.host_services import (
    LiveHostServices,
    classify_queued_input,
    dispatch_plugin_shortcut,
    flush_expired_chord,
    invoke_editor_callable,
    make_wake_queued_input,
    normalize_editor_outcome,
)
from fast_agent.ui.live.host_services import (
    classify_hc_paste as _classify_hc_paste,
)
from fast_agent.ui.live.inspector_view import step_inference_turn
from fast_agent.ui.live.keymap_spec import (
    INSPECTOR_SCROLL_KEYS,
    INSPECTOR_TAB_KEYS,
    format_ctrl_x_strip,
    lookup_ctrl_x_spec,
    normalize_ctrl_x_second_key,
)
from fast_agent.ui.live.model import (
    ElicitationResponsePayload,
    ElicitationSheetRequest,
    LivePhase,
    QueuedInputMessage,
    SessionActivityStore,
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
from fast_agent.ui.live.queue_state import pop_queued_delivery
from fast_agent.ui.live.renderers import render_shortcuts_card, render_status_bar
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    ElicitationInteractiveSheet,
    InputEvent,
    InteractiveSheet,
    KeyEvent,
    PasteEvent,
    SheetFrame,
    SheetHost,
    TextEvent,
    layout_frame,
    make_copy_picker_sheet,
    should_keep_completion_dir_drill,
)
from fast_agent.ui.live.stream_renderer import (
    CURSOR_MARKER,
    PrimaryStreamRenderer,
    TailLine,
    render_text_ansi16,
)
from fast_agent.ui.live.styles import (
    ASCII_GLYPHS,
    DisclosureLevel,
    GlyphMode,
    no_color_enabled,
    resolve_glyph_set,
    resolve_style,
    truncate_text_cells,
    view_mode_toast,
)
from fast_agent.ui.live.terminal_interaction import terminal_app_session
from fast_agent.ui.live.turn_supervisor import TurnOwner
from fast_agent.ui.prompt.completion_adapter import (
    COMPLETION_DRAFT_ROWS,
    CompletionAdapter,
    CompletionCandidate,
    CompletionQuery,
    completion_frame,
)
from fast_agent.ui.prompt.herdr_completion import herdr_reference
from fast_agent.ui.prompt_marks import emit_prompt_mark
from fast_agent.ui.terminal_streams import ensure_blocking_tty_outputs, unwrap_tty_stream

try:
    import termios
    import tty
except ImportError:  # pragma: no cover - non-POSIX
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator, Sequence

    from fast_agent.config import Settings
    from fast_agent.ui.model_picker_common import ProviderActivation

    type _CycleCallback = Callable[[], str | None]

# Terminal mode sequences (NEVER alt-screen, NEVER mouse tracking, NEVER CSI 2J).
BRACKETED_PASTE_ON = "\x1b[?2004h"
BRACKETED_PASTE_OFF = "\x1b[?2004l"
FOCUS_EVENTS_ON = "\x1b[?1004h"
FOCUS_EVENTS_OFF = "\x1b[?1004l"
IN_BAND_RESIZE_ON = "\x1b[?2048h"
IN_BAND_RESIZE_OFF = "\x1b[?2048l"
MOUSE_TRACKING_OFF = "\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1015l\x1b[?1016l\x1b[?1006l\x1b[?1007l"
CURSOR_SHOW = "\x1b[?25h"
AUTOWRAP_ON = "\x1b[?7h"
ESU = "\x1b[?2026l"
TERMINAL_CLEANUP_SEQ = (
    MOUSE_TRACKING_OFF
    + BRACKETED_PASTE_OFF
    + FOCUS_EVENTS_OFF
    + IN_BAND_RESIZE_OFF
    + CURSOR_SHOW
    + AUTOWRAP_ON
    + ESU
)

_PASTE_START = "\x1b[200~"
_PASTE_END = "\x1b[201~"

logger = get_logger(__name__)

_TTY_HANGUP_ERRNOS = frozenset({errno.EPIPE, errno.EIO, errno.ENXIO, errno.EBADF, errno.ECONNRESET})

# Slash command completions & descriptions come from AgentCompleter + LIVE_EXTRA_COMMANDS


# InputEvent, KeyEvent, TextEvent, PasteEvent imported from sheet_host


class TerminalInputParser:
    """Incremental UTF-8 + ANSI escape + bracketed paste state machine."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf: str = ""
        self._in_paste: bool = False
        self._paste_chunks: list[str] = []

    def feed(self, data: bytes) -> list[InputEvent]:
        """Decode ``data`` and return all complete input events parsed so far."""
        if not data:
            return []
        self._buf += self._decoder.decode(data, final=False)
        return self._drain(flush_escape=False)

    def flush_pending_escape(self) -> list[InputEvent]:
        """Flush a trailing bare ``ESC`` if no continuation bytes arrived."""
        return self._drain(flush_escape=True)

    def _drain(self, *, flush_escape: bool) -> list[InputEvent]:
        events: list[InputEvent] = []
        buf = self._buf
        idx = 0
        n = len(buf)

        while idx < n:
            if self._in_paste:
                end_pos = buf.find(_PASTE_END, idx)
                if end_pos != -1:
                    self._paste_chunks.append(buf[idx:end_pos])
                    events.append(PasteEvent(text="".join(self._paste_chunks)))
                    self._paste_chunks.clear()
                    self._in_paste = False
                    idx = end_pos + len(_PASTE_END)
                    continue
                # Keep potential partial prefix of _PASTE_END in buffer.
                keep = len(_PASTE_END) - 1
                if n - idx > keep:
                    self._paste_chunks.append(buf[idx : n - keep])
                    idx = n - keep
                break

            ch = buf[idx]
            if ch == "\x1b":
                if idx + 1 >= n:
                    if flush_escape:
                        events.append(KeyEvent("escape"))
                        idx += 1
                    break

                nxt = buf[idx + 1]
                if nxt in ("\x7f", "\x08"):
                    events.append(KeyEvent("alt_backspace"))
                    idx += 2
                    continue
                if nxt in ("\r", "\n"):
                    events.append(KeyEvent("alt_enter"))
                    idx += 2
                    continue
                if nxt == "\x16":
                    events.append(KeyEvent("ctrl_alt_v"))
                    idx += 2
                    continue
                if nxt in ("r", "R"):
                    events.append(KeyEvent("alt_r"))
                    idx += 2
                    continue
                if nxt in ("y", "Y"):
                    events.append(KeyEvent("alt_y"))
                    idx += 2
                    continue
                if nxt in ("t", "T"):
                    events.append(KeyEvent("alt_t"))
                    idx += 2
                    continue

                if nxt == "_":
                    # APC sequence (e.g. Kitty graphics ack \x1b_Gi=...;OK\x1b\\): swallow cleanly.
                    end_apc = buf.find("\x1b\\", idx + 2)
                    if end_apc == -1:
                        if flush_escape:
                            idx = n
                        break
                    idx = end_apc + 2
                    continue

                if nxt == "[":
                    # Check bracketed paste start first.
                    if buf.startswith(_PASTE_START, idx):
                        self._in_paste = True
                        self._paste_chunks.clear()
                        idx += len(_PASTE_START)
                        continue
                    if _PASTE_START.startswith(buf[idx:]):
                        # Incomplete prefix of [200~
                        break

                    # Parse CSI sequence: [ <params> <final byte 0x40..0x7E>
                    j = idx + 2
                    while j < n and not (0x40 <= ord(buf[j]) <= 0x7E):
                        j += 1
                    if j >= n:
                        # Incomplete CSI sequence — wait for more bytes.
                        break
                    seq = buf[idx : j + 1]
                    if seq == "\x1b[M":
                        # Legacy X10 mouse packet (`CSI M Cb Cx Cy`): swallow 3 payload bytes cleanly.
                        if j + 4 > n:
                            break
                        idx = j + 4
                        continue
                    idx = j + 1
                    if seq.startswith("\x1b[48;") and seq.endswith("t"):
                        parts = seq[5:-1].split(";")
                        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                            rows_val = int(parts[0])
                            cols_val = int(parts[1])
                            if cols_val > 0 and rows_val > 0:
                                events.append(KeyEvent(f"resize:{cols_val}x{rows_val}"))
                        continue
                    key = _CSI_MAP.get(seq)
                    if key is not None:
                        events.append(KeyEvent(key))
                    continue

                if nxt == "O":
                    if idx + 2 >= n:
                        break
                    seq = buf[idx : idx + 3]
                    idx += 3
                    key = _SS3_MAP.get(seq)
                    if key is not None:
                        events.append(KeyEvent(key))
                    continue

                # Unrecognized ESC+printable -> alt_<char> (never synthesize bare escape on Alt+letter!)
                if nxt.isprintable() and not nxt.isspace():
                    events.append(KeyEvent(f"alt_{nxt.lower()}"))
                    idx += 2
                    continue
                events.append(KeyEvent("escape"))
                idx += 1
                continue

            ctrl_key = _CTRL_MAP.get(ch)
            if ctrl_key is not None:
                events.append(KeyEvent(ctrl_key))
                idx += 1
                continue

            # Batch contiguous printable characters into one TextEvent.
            start = idx
            while idx < n and buf[idx] != "\x1b" and buf[idx] not in _CTRL_MAP:
                idx += 1
            text_chunk = buf[start:idx]
            if text_chunk:
                events.append(TextEvent(text=text_chunk))

        self._buf = buf[idx:]
        return events


_CTRL_MAP: dict[str, str] = {
    "\x00": "ctrl_space",
    "\r": "enter",
    "\n": "ctrl_j",
    "\x7f": "backspace",
    "\x08": "backspace",
    "\x09": "tab",
    "\x01": "ctrl_a",
    "\x02": "ctrl_b",
    "\x03": "ctrl_c",
    "\x04": "ctrl_d",
    "\x05": "ctrl_e",
    "\x06": "ctrl_f",
    "\x07": "ctrl_g",
    "\x0b": "ctrl_k",
    "\x0c": "ctrl_l",
    "\x0e": "ctrl_n",
    "\x0f": "ctrl_o",
    "\x10": "ctrl_p",
    "\x12": "ctrl_r",
    "\x13": "ctrl_s",
    "\x14": "ctrl_t",
    "\x15": "ctrl_u",
    "\x16": "ctrl_v",
    "\x17": "ctrl_w",
    "\x18": "ctrl_x",
    "\x19": "ctrl_y",
    "\x1a": "ctrl_z",
}

_CSI_MAP: dict[str, str] = {
    "\x1b[A": "up",
    "\x1b[B": "down",
    "\x1b[C": "right",
    "\x1b[D": "left",
    "\x1b[1;2A": "shift_up",
    "\x1b[1;2B": "shift_down",
    "\x1b[1;3A": "alt_up",
    "\x1b[1;3B": "alt_down",
    "\x1b[1;3C": "alt_right",
    "\x1b[1;3D": "alt_left",
    "\x1b[1;5C": "ctrl_right",
    "\x1b[1;5D": "ctrl_left",
    "\x1b[127;3u": "alt_backspace",
    "\x1b[13;2u": "shift_enter",
    "\x1b[27;2;13~": "shift_enter",
    "\x1b[Z": "shift_tab",
    "\x1b[1;2Z": "shift_tab",
    "\x1b[H": "home",
    "\x1b[F": "end",
    "\x1b[1~": "home",
    "\x1b[4~": "end",
    "\x1b[3~": "delete",
    "\x1b[5~": "pageup",
    "\x1b[6~": "pagedown",
    "\x1b[5;2~": "shift_pageup",
    "\x1b[6;2~": "shift_pagedown",
    "\x1b[5;3~": "alt_pageup",
    "\x1b[6;3~": "alt_pagedown",
    "\x1b[116;3u": "alt_t",
    "\x1b[27;3;116~": "alt_t",
    "\x1b[13~": "f3",
    "\x1b[13;2~": "shift_f3",
    "\x1b[1;2R": "shift_f3",
    "\x1b[14~": "f4",
    "\x1b[15~": "f5",
    "\x1b[17~": "f6",
    "\x1b[17;2~": "shift_f6",
    "\x1b[18~": "f7",
    "\x1b[19~": "f8",
    "\x1b[20~": "f9",
    "\x1b[21~": "f10",
    "\x1b[118;3u": "alt_v",
    "\x1b[27;3;118~": "alt_v",
    "\x1b[103;5u": "ctrl_g",
    "\x1b[27;5;103~": "ctrl_g",
    "\x1b[110;5u": "ctrl_n",
    "\x1b[27;5;110~": "ctrl_n",
    "\x1b[118;5u": "ctrl_v",
    "\x1b[27;5;118~": "ctrl_v",
    "\x1b[118;7u": "ctrl_alt_v",
    "\x1b[27;7;118~": "ctrl_alt_v",
    "\x1b[I": "focus_in",
    "\x1b[O": "focus_out",
}

_SS3_MAP: dict[str, str] = {
    "\x1bOA": "up",
    "\x1bOB": "down",
    "\x1bOC": "right",
    "\x1bOD": "left",
    "\x1bOH": "home",
    "\x1bOF": "end",
    "\x1bOP": "f1",
    "\x1bOQ": "f2",
    "\x1bOR": "f3",
    "\x1bOS": "f4",
}


def _default_copy_text(text: str, stream: TextIO, *, label: str = "snippet") -> tuple[bool, str]:
    try:
        from fast_agent.ui.live.clipboard import copy_text_with_fallback_file

        return copy_text_with_fallback_file(text, label=label, stream=stream)
    except Exception:
        return (False, f"copy failed: {label}")


def _default_file_completer(prefix: str) -> list[str]:
    pattern = f"{prefix}*" if prefix else "*"
    matches = sorted(glob.glob(pattern))[:20]
    return [f"{m}/" if os.path.isdir(m) and not m.endswith("/") else m for m in matches]


class _LiveStderrCapture:
    """Intercept TTY stderr writes while StreamSession owns the primary screen so raw newlines never shift cursor row tracking."""

    def __init__(self, real_stderr: Any, on_line: Callable[[str], None]) -> None:
        self._real = real_stderr
        self._on_line = on_line
        self._buf = ""

    def isatty(self) -> bool:
        return True

    def fileno(self) -> int:
        return int(self._real.fileno())

    def write(self, data: str) -> int:
        if not data:
            return 0
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            stripped = line.strip()
            if stripped:
                self._on_line(stripped)
        return len(data)

    def flush(self) -> None:
        if self._buf.strip():
            line = self._buf.strip()
            self._buf = ""
            self._on_line(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


def _completion_draft_window(lines: list[str], cursor: int, width: int) -> tuple[list[str], int]:
    """Window the display only, counting soft wraps as rows just like the fullscreen editor."""
    rows: list[str] = []
    caret_row = caret_col = 0
    offset = 0
    for line in lines:
        for row in chop_cells(line, width) or [""]:
            if offset <= cursor:
                caret_row, caret_col = len(rows), cursor - offset
            rows.append(row)
            offset += len(row)
        offset += 1  # Real newline, not a soft wrap.

    start = max(0, min(caret_row - COMPLETION_DRAFT_ROWS // 2, len(rows) - COMPLETION_DRAFT_ROWS))
    # Rendering treats each visible row as a separate line.
    local_cursor = sum(len(row) + 1 for row in rows[start:caret_row]) + caret_col
    return rows[start : start + COMPLETION_DRAFT_ROWS], local_cursor


class StreamSession:
    """Async primary-screen interactive session for ``--live-mode stream``."""

    def __init__(
        self,
        store: SessionActivityStore,
        *,
        reducer: Any = None,
        submit_turn: Callable[[str], Awaitable[int | None]] | None = None,
        renderer: PrimaryStreamRenderer | None = None,
        output_stream: TextIO | None = None,
        input_fd: int | None = None,
        input_queue: asyncio.Queue[bytes | None] | None = None,
        command_completions: Sequence[str] | None = None,
        agent_completions: Sequence[str] = (),
        file_completer: Callable[[str], Sequence[str]] | None = None,
        completion_adapter: CompletionAdapter | None = None,
        settings: Settings | None = None,
        activate_model_provider: Callable[[ProviderActivation], Awaitable[bool]] | None = None,
        allow_mode_switch: bool = False,
        initial_multiline: bool = False,
        initial_history: Sequence[str] = (),
        immediate_slash_handler: Callable[[str], Awaitable[None]] | None = None,
        on_cycle_service_tier: _CycleCallback | None = None,
        on_cycle_agent_mode: _CycleCallback | None = None,
        on_cycle_reasoning: _CycleCallback | None = None,
        on_cycle_verbosity: _CycleCallback | None = None,
        on_cycle_web_search: _CycleCallback | None = None,
        on_cycle_web_fetch: _CycleCallback | None = None,
        editor_fn: Callable[[str], str] | None = None,
        enable_clipboard_image_paste: bool = True,
        copy_fn: Callable[[str], bool] | None = None,
        plugin_keymap: PluginKeymap | None = None,
        on_plugin_shortcut: Callable[[PluginKeyBinding], Awaitable[None]] | None = None,
        prompt_mark_fn: Callable[[str], None] | None = None,
        prompt_provider: Any = None,
        tool_sheet_builder: Callable[[str, int], Awaitable[Any]] | None = None,
        on_agent_changed: Callable[[str], None] | None = None,
        cols: int | None = None,
        rows: int | None = None,
        glyph_mode: GlyphMode = "auto",
        no_color: bool | None = None,
    ) -> None:
        self.store = store
        self.reducer = reducer
        self._submit_turn = submit_turn
        self._activate_model_provider = activate_model_provider
        stream = sys.stdout if output_stream is None else output_stream
        # Raw mode control sequences must bypass the same proxy as frame writes.
        self._output_stream = cast("TextIO", unwrap_tty_stream(stream) or stream)
        self._no_color = no_color_enabled() if no_color is None else no_color
        self._glyphs = resolve_glyph_set(glyph_mode)
        self.renderer = (
            renderer
            if renderer is not None
            else PrimaryStreamRenderer(
                self._output_stream,
                cols=cols,
                rows=rows,
                glyph_mode=glyph_mode,
                no_color=self._no_color,
            )
        )

        self._input_fd = input_fd
        self._external_input_queue = input_queue
        self._input_queue: asyncio.Queue[bytes | None] = (
            input_queue if input_queue is not None else asyncio.Queue()
        )
        self._parser = TerminalInputParser()

        self._agent_completions = list(agent_completions)
        self._file_completer = file_completer or _default_file_completer
        merged_agents = list(
            dict.fromkeys([*self._agent_completions, *self.store.world.available_agents])
        )
        self._completion_adapter = (
            completion_adapter
            if completion_adapter is not None
            else CompletionAdapter(
                settings=settings,
                recent_models=lambda: self.store.recent_models,
                agents=merged_agents,
                current_agent=self.store.world.agent_name,
                cwd=Path.cwd(),
                live_extra_commands=LIVE_EXTRA_COMMANDS,
                custom_command_completions=command_completions,
                file_completer=(lambda p: list(file_completer(p)))
                if file_completer is not None
                else None,
            )
        )
        self._allow_mode_switch = allow_mode_switch
        self._immediate_slash_handler = immediate_slash_handler
        self._on_cycle_service_tier = on_cycle_service_tier
        self._on_cycle_agent_mode = on_cycle_agent_mode
        self._on_cycle_reasoning = on_cycle_reasoning
        self._on_cycle_verbosity = on_cycle_verbosity
        self._on_cycle_web_search = on_cycle_web_search
        self._on_cycle_web_fetch = on_cycle_web_fetch
        self._editor_fn = editor_fn
        self._enable_clipboard_image_paste = enable_clipboard_image_paste
        self._copy_fn = copy_fn
        self._plugin_keymap: PluginKeymap | None = plugin_keymap
        self._chord_matcher: ChordMatcher | None = (
            ChordMatcher(plugin_keymap) if (plugin_keymap and plugin_keymap.bindings) else None
        )
        self._on_plugin_shortcut = on_plugin_shortcut
        self._replaying_chord: bool = False
        self._ctrl_x_pending: bool = False
        self._prompt_mark_fn = prompt_mark_fn
        self._prompt_provider = prompt_provider
        self._tool_sheet_builder = tool_sheet_builder
        self._on_agent_changed = on_agent_changed
        self._tool_staging_in_flight: bool = False

        # Compose buffer, multiline mode, inline menu & history
        self._draft_effects_ready: bool = False
        self._buffer_text: str = ""
        self._cursor: int = 0
        self._file_aliases = DraftFileAliases()
        self._multiline_mode: bool = initial_multiline
        self.renderer.set_multiline(self._multiline_mode)
        self._menu_idx: int | None = None
        self._menu_dismissed_buf: str | None = None
        self._force_path_menu: bool = False
        self._help_open: bool = False
        self._inspector_focused: bool = self.store.inspector_open
        self._toast_expires_at: float = 0.0
        self._seen_compaction_pct: tuple[int, int] | None = self.store.world.last_compaction_pct
        self._history: list[str] = list(initial_history)
        self._history_idx: int | None = None
        self._history_draft: str = ""
        self._aliases_before_history: dict[str, str] = {}
        self._undo_stack: deque[tuple[str, int]] = deque(maxlen=200)
        self._redo_stack: list[tuple[str, int]] = []
        self._composer_lines_cache_key: Any = None
        self._composer_lines_cache_value: list[TailLine] = []
        self._completion_query_cache_key: Any = None
        self._completion_query_cache_value: tuple[list[CompletionCandidate], str | None] = (
            [],
            None,
        )
        self._host_services = LiveHostServices(
            self.store,
            self._completion_adapter,
            get_current_text=lambda: self.expanded_buffer,
            is_active=lambda: self._running,
            is_stopping=lambda: self._stopping,
            notify_toast=self.set_toast,
            on_draft_state_changed=lambda: self._redraw(),
            copy_fn=copy_fn,
            settings=settings,
        )
        self._draft_effects_ready = True
        if self.reducer is not None and hasattr(self.reducer, "add_file_touched_listener"):
            self.reducer.add_file_touched_listener(self._completion_adapter.record_agent_touched)
        if self.reducer is not None and hasattr(self.reducer, "add_file_mutated_listener"):
            self.reducer.add_file_mutated_listener(
                lambda _p: self._completion_adapter.invalidate_paths()
            )

        # Lifecycle & turn execution state
        self._running: bool = False
        self._stopping: bool = False
        self._should_exit: bool = False
        self._exit_reason: str | None = None
        self._input_chunk_depth: int = 0
        self._pending_chunk_redraw: bool = False
        self._pending_chunk_force_repaint: bool = False
        self._frame_scheduler = FrameScheduler(
            lambda: self._redraw_now(force=False, from_scheduler=True)
        )
        self.handoff_turn_task: asyncio.Task[Any] | None = None
        self._handed_off_to_workbench: bool = False
        self._suspended_for_overlay: bool = False
        self._turn_owner = TurnOwner(
            reducer=self.reducer,
            logger=logger,
            can_start=self._can_start_turn,
            can_drain=self._can_drain_turns,
            pop_next_input=self._pop_next_queued_input,
            create_turn_task=self._create_turn_task,
            create_adopt_task=self._create_adopt_task,
            on_turn_started=self._on_turn_started,
            on_turn_retired=self._on_turn_retired,
            on_idle=self._on_turn_idle,
        )
        self._last_ctrl_c_at: float = 0.0
        self._last_composer_input_at: float = 0.0
        self._suppress_trailing_enter_until: float = 0.0
        self._sheet_stack: list[tuple[SheetHost[Any], Literal["user", "blocking"]]] = []

        # POSIX TTY state
        self._active_tty_fd: int | None = None
        self._saved_termios: list[Any] | None = None
        self._reader_registered: bool = False
        self._tty_hung_up: bool = False
        self._completion_menu_rows: int = 0
        self._restore_sigwinch: Callable[[], None] | None = None
        self._restore_sighup: Callable[[], None] | None = None
        self._saved_stderr: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._unsubscribe_store: Callable[[], None] | None = None

    @property
    def _active_sheet(self) -> SheetHost[Any] | None:
        return self._sheet_stack[-1][0] if self._sheet_stack else None

    @_active_sheet.setter
    def _active_sheet(self, host: SheetHost[Any] | None) -> None:
        if host is None:
            self._sheet_stack.clear()
        else:
            self._sheet_stack = [(host, "user")]

    @property
    def _has_blocking_sheet(self) -> bool:
        return any(kind == "blocking" for _, kind in self._sheet_stack)

    def set_plugin_keymap(self, keymap: PluginKeymap) -> None:
        self._plugin_keymap = keymap
        self._chord_matcher = ChordMatcher(keymap) if keymap.bindings else None

    @property
    def _buffer(self) -> str:
        return self._buffer_text

    @_buffer.setter
    def _buffer(self, value: str) -> None:
        if value == self._buffer_text:
            return
        self._buffer_text = value
        # Any draft edit (including a prefill on host handoff) belongs to the composer.
        self._inspector_focused = False
        if self._draft_effects_ready:
            self._sync_draft_effects()

    def _sync_draft_effects(self) -> None:
        if not self._buffer_text:
            self._clear_draft_attachments_state(redraw=False)
            self._schedule_missing_file_check()
            return
        self._schedule_missing_file_check()
        self._schedule_draft_attachment_check()

    @property
    def _missing_file_refs(self) -> frozenset[str]:
        return self._host_services.missing_files.missing_refs

    @property
    def _attachment_check_task(self) -> asyncio.Task[None] | None:
        return self._host_services.attachments.task

    @property
    def buffer(self) -> str:
        return self._buffer_text

    @property
    def expanded_buffer(self) -> str:
        return self._file_aliases.expand(self._buffer_text)

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def multiline_mode(self) -> bool:
        return self._multiline_mode

    @property
    def history(self) -> list[str]:
        return list(self._history)

    def _emit_prompt_mark(self, code: str) -> None:
        if self._tty_hung_up:
            return
        if self._prompt_mark_fn is not None:
            self._prompt_mark_fn(code)
            return
        with suppress(OSError):
            emit_prompt_mark(code, stream=self._output_stream)

    def _detach_tty_reader(self) -> None:
        if self._reader_registered and self._active_tty_fd is not None and self._loop is not None:
            with suppress(Exception):
                self._loop.remove_reader(self._active_tty_fd)
            self._reader_registered = False

    def _on_tty_hangup(self) -> None:
        if self._tty_hung_up:
            return
        self._tty_hung_up = True
        self._frame_scheduler.close()
        self._detach_tty_reader()
        # Drain/clear any buffered TextIOWrapper bytes now under suppress(OSError)
        # so CPython's interpreter finalizer never fails flushing sys.stdout with exit 120!
        with suppress(Exception):
            self._output_stream.flush()
        self._exit_reason = "terminal_hangup"
        self._should_exit = True
        with suppress(Exception):
            self._input_queue.put_nowait(None)

    def _write_raw(self, seq: str) -> None:
        if self._tty_hung_up:
            return
        try:
            self._output_stream.write(seq)
            self._output_stream.flush()
        except (BlockingIOError, InterruptedError):
            return
        except OSError as exc:
            if exc.errno in _TTY_HANGUP_ERRNOS:
                self._on_tty_hangup()
                return
            raise

    @property
    def is_turn_active(self) -> bool:
        return self._is_turn_running()

    def set_tool_sheet_builder(
        self,
        builder: Callable[[str, int], Awaitable[Any]] | None,
    ) -> None:
        self._tool_sheet_builder = builder

    def get_buffer(self) -> str:
        return self._buffer

    def get_caret(self) -> int:
        return self._cursor

    def set_buffer(self, text: str, caret: int | None = None) -> None:
        compacted, mapped = self._file_aliases.compact_text(text, cursor=caret)
        self._buffer = compacted
        self._cursor = len(compacted) if mapped is None else max(0, min(mapped, len(compacted)))
        if self._running:
            self._redraw()

    def set_buffer_with_caret(self, text: str, caret: int | None = None) -> None:
        self._record_undo()
        compacted, mapped = self._file_aliases.compact_text(text, cursor=caret)
        self._buffer = compacted
        self._cursor = len(compacted) if mapped is None else max(0, min(mapped, len(compacted)))
        self._menu_idx = None
        self._menu_dismissed_buf = None
        self._force_path_menu = False
        self._redraw()

    def set_agents(
        self,
        agents: Sequence[str],
        *,
        current_agent: str | None = None,
        cwd: Path | None = None,
    ) -> None:
        if current_agent is not None and self._on_agent_changed is not None:
            self._on_agent_changed(current_agent)
        self._agent_completions = list(agents)
        changed = self._completion_adapter.update_context(
            agents=list(agents),
            current_agent=current_agent,
            cwd=cwd,
        )
        if changed:
            self.invalidate_completions()

    def set_image_paste_enabled(self, enabled: bool) -> None:
        self._enable_clipboard_image_paste = enabled

    def set_disclosure(self, disclosure: DisclosureLevel) -> None:
        self.renderer.disclosure = disclosure
        self.set_toast(view_mode_toast(disclosure))

    def set_toast(self, message: str) -> None:
        self._flash_toast(message)
        self._redraw()

    def copy_latest_artifact(self) -> None:
        if len(self.store.copyable_artifacts()) > 1:
            self._handle_open_copy_picker()
            return
        self._handle_copy_latest()

    def toggle_inspector(self) -> None:
        # The slash command has already toggled visibility in the store.
        self._inspector_focused = self.store.inspector_open
        if not self.store.inspector_open:
            self._flash_toast(None)
        self._redraw()

    def _focus_composer(self) -> None:
        if self._inspector_focused:
            self._inspector_focused = False
            self._redraw()

    def request_exit(self) -> None:
        self._exit_reason = "command_exit"
        self._should_exit = True
        # The slash-command task can finish while run() is waiting for input.
        # Wake it without signalling EOF, which would wait for the active turn.
        if self._running and self._input_queue.empty():
            self._input_queue.put_nowait(b"")

    @property
    def _active_turn_task(self) -> asyncio.Task[Any] | None:
        return self._turn_owner.active_task

    @_active_turn_task.setter
    def _active_turn_task(self, task: asyncio.Task[Any] | None) -> None:
        self._turn_owner.active_task = task

    def _can_start_turn(self) -> bool:
        return (
            not self._should_exit
            and not self._stopping
            and not self._tty_hung_up
            and self._submit_turn is not None
        )

    def _can_drain_turns(self) -> bool:
        return self._running and self._can_start_turn()

    def _is_turn_running(self) -> bool:
        return self._turn_owner.is_busy

    def submit_or_enqueue(self, raw_text: str) -> None:
        """Run ``raw_text`` immediately if idle, or enqueue it behind the active turn."""
        if self._stopping:
            return
        if self._is_turn_running():
            source, sender = classify_queued_input(raw_text)
            self._enqueue_input(raw_text, source=source, sender=sender)
        else:
            self._start_turn(raw_text)

    def _query_live_tty_size(self) -> os.terminal_size | None:
        for candidate_fd in (self._active_tty_fd, self._resolve_tty_fd()):
            if candidate_fd is not None:
                with suppress(OSError, ValueError):
                    size = os.get_terminal_size(candidate_fd)
                    if size.columns > 0 and size.lines > 0:
                        return size
        out_fileno = getattr(self._output_stream, "fileno", None)
        if callable(out_fileno):
            with suppress(OSError, ValueError):
                fd = out_fileno()
                if os.isatty(fd):
                    size = os.get_terminal_size(fd)
                    if size.columns > 0 and size.lines > 0:
                        return size
        return None

    def _query_terminal_size(self) -> os.terminal_size:
        live = self._query_live_tty_size()
        if live is not None:
            return live
        return shutil.get_terminal_size((self.renderer.cols, self.renderer.rows))

    # ------------------------------------------------------------------
    # POSIX terminal setup / suspend / guaranteed teardown
    # ------------------------------------------------------------------

    def _resolve_tty_fd(self) -> int | None:
        if self._external_input_queue is not None:
            return None
        if self._input_fd is not None:
            return self._input_fd
        try:
            if sys.stdin.isatty():
                return sys.stdin.fileno()
        except Exception:
            return None
        return None

    def _enter_raw_mode(self, loop: asyncio.AbstractEventLoop) -> None:
        fd = self._resolve_tty_fd()
        if self._external_input_queue is None:
            if fd is None or termios is None or tty is None:
                raise RuntimeError(
                    "StreamSession requires an interactive POSIX TTY or an injected input_queue"
                )

        try:
            if fd is not None and termios is not None and tty is not None:
                ensure_blocking_tty_outputs()
                saved = termios.tcgetattr(fd)
                self._saved_termios = saved
                self._active_tty_fd = fd
                mode = termios.tcgetattr(fd)
                # Clear CR/LF translations (ICRNL so Return arrives as \r, not \n) and
                # flow control (IXON/IXOFF), plus cbreak/no-echo/no-ISIG.
                mode[0] &= ~(
                    termios.ICRNL | termios.INLCR | termios.IGNCR | termios.IXON | termios.IXOFF
                )
                mode[3] &= ~(termios.ECHO | termios.ICANON | termios.ISIG)
                mode[6][termios.VMIN] = 1
                mode[6][termios.VTIME] = 0
                termios.tcsetattr(fd, termios.TCSADRAIN, mode)

                loop.add_reader(fd, self._on_stdin_readable, fd)
                self._reader_registered = True
                with suppress(Exception):
                    from fast_agent.ui.terminal_images.probe import mark_live_stdin_owner

                    mark_live_stdin_owner(1)

            def _install_loop_safe_signal(
                sig: signal.Signals,
                cb: Callable[[], None],
            ) -> Callable[[], None] | None:
                with suppress(NotImplementedError, RuntimeError, ValueError, OSError):
                    prev_handler = signal.getsignal(sig)

                    def _on_sig(_signum: int, _frame: object) -> None:
                        with suppress(RuntimeError):
                            loop.call_soon_threadsafe(cb)

                    signal.signal(sig, _on_sig)
                    signal.siginterrupt(sig, False)

                    def _restore() -> None:
                        with suppress(Exception):
                            if prev_handler is not None and signal.getsignal(sig) is _on_sig:
                                signal.signal(sig, prev_handler)
                                if callable(prev_handler):
                                    signal.siginterrupt(sig, False)

                    return _restore
                return None

            if hasattr(signal, "SIGWINCH"):
                self._restore_sigwinch = _install_loop_safe_signal(
                    signal.SIGWINCH,
                    self._on_sigwinch,
                )

            if hasattr(signal, "SIGHUP") and self._restore_sighup is None:
                self._restore_sighup = _install_loop_safe_signal(
                    signal.SIGHUP,
                    self._on_tty_hangup,
                )

            if self._saved_stderr is None and hasattr(sys.stderr, "isatty"):
                with suppress(Exception):
                    if sys.stderr.isatty():
                        self._saved_stderr = sys.stderr

                        def _route_stderr_line(msg: str) -> None:
                            if loop.is_running():
                                loop.call_soon_threadsafe(self.reducer.add_notice, "info", msg)

                        sys.stderr = _LiveStderrCapture(self._saved_stderr, _route_stderr_line)

            self._write_raw(
                MOUSE_TRACKING_OFF + BRACKETED_PASTE_ON + FOCUS_EVENTS_ON + IN_BAND_RESIZE_ON
            )
        except Exception:
            self._leave_raw_mode(loop)
            raise

    def _leave_raw_mode(
        self, loop: asyncio.AbstractEventLoop | None, *, keep_hangup_handler: bool = False
    ) -> None:
        if loop is not None:
            if self._reader_registered and self._active_tty_fd is not None:
                with suppress(Exception):
                    loop.remove_reader(self._active_tty_fd)
                self._reader_registered = False
                with suppress(Exception):
                    from fast_agent.ui.terminal_images.probe import mark_live_stdin_owner

                    mark_live_stdin_owner(-1)
            if self._restore_sigwinch is not None:
                self._restore_sigwinch()
                self._restore_sigwinch = None
            if self._restore_sighup is not None and not keep_hangup_handler:
                self._restore_sighup()
                self._restore_sighup = None

        if self._saved_stderr is not None:
            with suppress(Exception):
                sys.stderr.flush()
            sys.stderr = self._saved_stderr
            self._saved_stderr = None

        if (
            self._saved_termios is not None
            and self._active_tty_fd is not None
            and termios is not None
        ):
            with suppress(Exception):
                termios.tcsetattr(self._active_tty_fd, termios.TCSADRAIN, self._saved_termios)
            self._saved_termios = None

        with suppress(OSError, ValueError):
            self._write_raw(TERMINAL_CLEANUP_SEQ)

    def _on_stdin_readable(self, fd: int) -> None:
        try:
            chunk = os.read(fd, 4096)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            self._on_tty_hangup()
            return
        if not chunk:
            self._on_tty_hangup()
            return
        self._input_queue.put_nowait(chunk)

    def _should_hide_cursor(self, *, sheet_frame: SheetFrame | None = None) -> bool:
        if self._active_sheet is not None:
            self._active_sheet.set_viewport(self.renderer.cols, self.renderer.rows)
            fr = sheet_frame if sheet_frame is not None else self._active_sheet.frame()
            return fr.query is None and fr.input_value is None
        return bool(self._is_turn_running() and not self._buffer)

    def _flash_toast(self, message: str | None, *, duration: float = 2.5) -> None:
        self.renderer.set_status_toast(message)
        self._toast_expires_at = (time.monotonic() + duration) if message else 0.0

    def _sync_compaction_toast(self) -> None:
        """Announce a finished compaction once as a transient toast instead of a standing chip."""
        compaction_pct = self.store.world.last_compaction_pct
        if compaction_pct == self._seen_compaction_pct:
            return
        self._seen_compaction_pct = compaction_pct
        if compaction_pct is None:
            return
        before, after = compaction_pct
        arrow = "->" if self._glyphs is ASCII_GLYPHS else "→"
        self._flash_toast(f"compacted {before}{arrow}{after}%", duration=8.0)

    def _active_toast(self) -> str | None:
        self._sync_compaction_toast()
        toast = self.renderer._status_toast
        if not toast:
            return None
        if self._toast_expires_at > 0.0 and time.monotonic() > self._toast_expires_at:
            self.renderer.set_status_toast(None)
            self._toast_expires_at = 0.0
            return None
        return toast

    def _apply_terminal_size(self, cols: int, rows: int) -> None:
        safe_cols = max(1, cols)
        safe_rows = max(2, rows)
        if (safe_cols, safe_rows) == (self.renderer.cols, self.renderer.rows):
            return
        self.renderer.set_viewport(safe_cols, safe_rows)
        if self._input_chunk_depth > 0:
            self._redraw(force=True)
            return
        started_at = time.monotonic()
        if self._active_sheet is not None:
            self._active_sheet.set_viewport(self.renderer.cols, self.renderer.rows)
            sheet_frame: SheetFrame | None = self._active_sheet.frame()
        else:
            sheet_frame = None
        inspector_lines = self._build_inspector_lines()
        completions = self._query_completions() if self._active_sheet is None else None
        self.renderer._last_hide_cursor = self._should_hide_cursor(sheet_frame=sheet_frame)
        self.renderer.on_resize(
            cols,
            rows,
            store=self.store,
            composer_lines=self._build_composer_lines(completions=completions),
            elicitation_lines=self._build_overlay_lines(
                sheet_frame=sheet_frame,
                inspector_line_count=len(inspector_lines or ()),
                completions=completions,
            ),
            inspector_lines=inspector_lines or [],
            status_lines=self._build_status_and_menu_lines(),
        )
        self._frame_scheduler.note_rendered(time.monotonic() - started_at)

    def _reconcile_terminal_size(self, *, force_redraw: bool = False) -> None:
        if self._suspended_for_overlay or self._tty_hung_up:
            return
        live = self._query_live_tty_size()
        if live is not None and (live.columns, live.lines) != (
            self.renderer.cols,
            self.renderer.rows,
        ):
            self._apply_terminal_size(live.columns, live.lines)
            return
        if force_redraw:
            self._redraw(force=True)

    def _on_sigwinch(self) -> None:
        if self._suspended_for_overlay or self._tty_hung_up:
            return
        size = self._query_terminal_size()
        self._apply_terminal_size(size.columns, size.lines)

    # ------------------------------------------------------------------
    # Rendering helpers (composer, inline menu, status bar & elicitation)
    # ------------------------------------------------------------------

    def invalidate_completions(self) -> None:
        """Clear stale menu selection and cached warmed candidates on context change."""
        self._host_services.completion_warmup.invalidate()
        self._completion_query_cache_key = None
        self._menu_idx = None
        self._force_path_menu = False
        self._menu_dismissed_buf = None

    def _query_completions(
        self, *, requested: bool = False
    ) -> tuple[list[CompletionCandidate], str | None]:
        merged_agents = list(
            dict.fromkeys([*self._agent_completions, *self.store.world.available_agents])
        )
        self._completion_adapter.update_context(
            agents=merged_agents,
            current_agent=self.store.world.agent_name,
        )
        warmup = self._host_services.completion_warmup
        if self._completion_adapter.context_gen != warmup.last_context_gen:
            self.invalidate_completions()
        is_requested = bool(requested or self._force_path_menu)
        if not self._buffer and not is_requested:
            return ([], None)
        cache_key = (
            self._buffer,
            self._cursor,
            is_requested,
            self._menu_dismissed_buf == self._buffer,
            self._completion_adapter.context_gen,
            id(warmup.warmed),
        )
        if cache_key == self._completion_query_cache_key:
            cached_cands, cached_ghost = self._completion_query_cache_value
            return (list(cached_cands), cached_ghost)

        before = self._buffer[: self._cursor]
        # Herdr owns a short-lived snapshot. Never replay an older listing just
        # because the user returned to an earlier search string.
        matched = (
            None if herdr_reference(before) else warmup.match_warmed(before, requested=is_requested)
        )
        if matched is not None:
            cands, ghost = matched
        else:
            q = CompletionQuery(
                text_before_cursor=before,
                requested=is_requested,
                inserted=not is_requested,
            )
            cands, ghost = self._completion_adapter.query(q)
        if self._menu_dismissed_buf == self._buffer and not is_requested:
            result: tuple[list[CompletionCandidate], str | None] = ([], ghost)
        elif (
            len(cands) == 1
            and not is_requested
            and cands[0].text.rstrip(" ") == before[cands[0].start : cands[0].end]
        ):
            # Hide single exact-match leaf command unless explicitly requested
            result = ([], ghost)
        else:
            result = (cands, ghost)
        if result[0] and result[0][0].is_reference and self._menu_idx is None:
            self._menu_idx = 0
        self._completion_query_cache_key = cache_key
        self._completion_query_cache_value = (list(result[0]), result[1])
        return result

    def _schedule_async_completion_warmup(self) -> None:
        self._host_services.completion_warmup.schedule_warmup(
            before=self._buffer[: self._cursor],
            requested=self._force_path_menu,
            get_snapshot=lambda: (self._buffer, self._cursor),
            is_active=lambda: self._running,
            on_ready=lambda: self._redraw(),
        )

    def _build_composer_lines(
        self,
        *,
        completions: tuple[list[CompletionCandidate], str | None] | None = None,
    ) -> list[TailLine]:
        if self._active_sheet is not None:
            return []
        buf = self._buffer
        g = self._glyphs
        ascii_mode = g is ASCII_GLYPHS
        busy = self._is_turn_running()
        is_bang = buf.lstrip().startswith("!")
        external_wake_idle = (
            not is_bang
            and not busy
            and self.store.world.phase == "idle"
            and not buf
            and self.store.world.external_wake_active
        )
        safe_cols = max(2, self.renderer.cols - 1)
        clamped_cursor = max(0, min(self._cursor, len(buf)))
        ghost: str | None = None
        candidates, hint = completions if completions is not None else self._query_completions()
        if buf and clamped_cursor == len(buf) and "\n" not in buf:
            ghost = hint

        cache_key = (
            buf,
            clamped_cursor,
            safe_cols,
            busy,
            self._multiline_mode,
            external_wake_idle,
            self._missing_file_refs,
            self._file_aliases.version,
            bool(candidates),
            ghost,
            self._no_color,
            ascii_mode,
        )
        if cache_key == self._composer_lines_cache_key:
            return list(self._composer_lines_cache_value)

        muted = resolve_style("muted", no_color=self._no_color)
        text_s = resolve_style("text", no_color=self._no_color)
        prompt_slot = (
            ("state.fail" if busy else "state.critical")
            if is_bang
            else ("role.peer" if external_wake_idle else ("muted" if busy else "role.user_strong"))
        )
        prompt_style = resolve_style(prompt_slot, no_color=self._no_color)
        is_mlt = self._multiline_mode or ("\n" in buf)
        base_prompt = g.prompt_multiline if self._multiline_mode else g.prompt
        prompt_glyph = ("~" if ascii_mode else g.queued) if external_wake_idle else base_prompt

        if not buf:
            prefix_t = Text(f"{prompt_glyph} ", style=prompt_style)
            prefix_ansi = render_text_ansi16(prefix_t, no_color=self._no_color)
            if busy:
                ph_txt = "type to queue..." if ascii_mode else "type to queue…"
                ph = truncate_text_cells(Text(ph_txt, style=muted), max(1, safe_cols - 2))
                ph_ansi = render_text_ansi16(ph, no_color=self._no_color)
                out: list[TailLine] = [(f"{prefix_ansi}{CURSOR_MARKER}{ph_ansi}", True)]
            else:
                out = [(f"{prefix_ansi}{CURSOR_MARKER}", True)]
            self._composer_lines_cache_key = cache_key
            self._composer_lines_cache_value = out
            return list(out)

        missing_refs = self._missing_file_refs
        full_code_spans: Sequence[tuple[int, int]] | None = None
        if not candidates and self._file_aliases and ("`" in buf or "~" in buf):
            from fast_agent.ptc.mentions import markdown_code_spans

            full_code_spans = markdown_code_spans(buf)

        def _build_styled_line(
            segment: str,
            *,
            is_first_line: bool = False,
            cursor_offset: int | None = None,
            line_offset: int = 0,
        ) -> Text:
            dst = Text()
            pos = 0
            for tok in scan_draft_tokens(
                segment,
                is_first_line=is_first_line,
                cursor_offset=cursor_offset,
                missing_refs=missing_refs,
                file_aliases=self._file_aliases,
                code_spans=full_code_spans,
                line_offset=line_offset,
            ):
                if tok.start > pos:
                    dst.append(segment[pos : tok.start], style=text_s)
                tok_style = resolve_style(draft_token_style_slot(tok.kind), no_color=self._no_color)
                dst.append(segment[tok.start : tok.end], style=tok_style)
                pos = tok.end
            if pos < len(segment):
                dst.append(segment[pos:], style=text_s)
            return dst

        def _append_styled_draft(
            dst: Text,
            segment: str,
            *,
            is_first_line: bool = False,
            line_offset: int = 0,
        ) -> None:
            dst.append_text(
                _build_styled_line(segment, is_first_line=is_first_line, line_offset=line_offset)
            )

        raw_lines = buf.split("\n")
        out = []
        draft_pill = format_draft_pill(
            buf,
            no_color=self._no_color,
            ascii_mode=ascii_mode,
            cursor_offset=clamped_cursor,
            missing_refs=missing_refs,
            file_aliases=self._file_aliases,
        )
        if draft_pill is not None:
            pill_line = Text("  ")
            pill_line.append_text(draft_pill)
            out.append(
                (
                    render_text_ansi16(
                        truncate_text_cells(pill_line, safe_cols), no_color=self._no_color
                    ),
                    True,
                )
            )
        if candidates:
            raw_lines, clamped_cursor = _completion_draft_window(
                raw_lines, clamped_cursor, max(1, safe_cols - 2)
            )
        char_offset = 0
        marker_placed = False

        for i, ln in enumerate(raw_lines):
            line_start = char_offset
            line_end = char_offset + len(ln)
            lead_t = (
                Text(f"{prompt_glyph} ", style=prompt_style)
                if i == 0
                else Text(
                    f"{g.prompt_multiline} "
                    if self._multiline_mode
                    else (f"{g.rail} " if is_mlt else "  "),
                    style=prompt_style if self._multiline_mode else muted,
                )
            )
            if not marker_placed and line_start <= clamped_cursor <= line_end:
                col_in_line = clamped_cursor - line_start
                before_str = ln[:col_in_line]
                after_str = ln[col_in_line:]
                styled_ln = _build_styled_line(
                    ln,
                    is_first_line=(i == 0),
                    cursor_offset=col_in_line,
                    line_offset=line_start,
                )
                left_t = Text()
                left_t.append_text(lead_t)
                if col_in_line > 0:
                    left_t.append_text(styled_ln[:col_in_line])
                right_t = Text()
                if after_str:
                    right_t.append_text(styled_ln[col_in_line:])
                if not after_str and i == 0 and len(raw_lines) == 1 and ghost:
                    display_ghost = ghost if ghost.startswith(" ") else f"  {ghost}"
                    rem_cols = max(0, safe_cols - len(lead_t.plain) - len(before_str) - 1)
                    if rem_cols >= 6:
                        right_t.append_text(
                            truncate_text_cells(Text(display_ghost, style=muted), rem_cols)
                        )
                left_ansi = render_text_ansi16(left_t, no_color=self._no_color)
                right_ansi = render_text_ansi16(right_t, no_color=self._no_color)
                # Soft-wrap (is_chrome=False) so drafts wider than terminal wrap cleanly without clipping!
                out.append((f"{left_ansi}{CURSOR_MARKER}{right_ansi}", False))
                marker_placed = True
            else:
                row_t = Text()
                row_t.append_text(lead_t)
                if ln:
                    _append_styled_draft(row_t, ln, is_first_line=(i == 0), line_offset=line_start)
                out.append((render_text_ansi16(row_t, no_color=self._no_color), False))
            char_offset = line_end + 1  # +1 for '\n'

        self._composer_lines_cache_key = cache_key
        self._composer_lines_cache_value = out
        return list(out)

    def _build_status_and_menu_lines(self) -> list[TailLine]:
        if self._active_sheet is not None:
            return []
        safe_cols = max(1, self.renderer.cols - 1) if self.renderer.cols > 1 else 1

        is_mlt = self._multiline_mode or ("\n" in self._buffer)
        out: list[TailLine] = []

        # 1. `?` / `F1` unified live shortcuts & ambient status card
        if self._help_open:
            card_rows = render_shortcuts_card(
                self.store.world,
                cols=safe_cols,
                disclosure=self.renderer.disclosure,
                multiline=self._multiline_mode,
                view_mode="scrollback",
                glyphs=self._glyphs,
                no_color=self._no_color,
                max_rows=max(8, self.renderer.rows - 4),
            )
            out.extend((render_text_ansi16(r, no_color=self._no_color), True) for r in card_rows)

        # 2. Ultra-quiet 1-line status bar (with dim keyboard shortcuts on fresh session start)
        show_startup = not self.store.turns and not self._buffer and not self._help_open
        bar = render_status_bar(
            self.store.world,
            cols=safe_cols,
            turn=self.store.active_turn,
            tick=self.renderer._spinner_tick,
            active_elicitation=self.store.active_elicitation,
            multiline=is_mlt,
            disclosure=self.renderer.disclosure,
            toast=self._active_toast(),
            show_startup_hints=show_startup,
            view_mode="scrollback",
            glyphs=self._glyphs,
            no_color=self._no_color,
        )
        out.append((render_text_ansi16(bar, no_color=self._no_color), True))
        return out

    def _build_inspector_lines(self) -> list[TailLine] | None:
        if not self.store.inspector_open or self._active_sheet is not None:
            return None
        return self.renderer.render_inspector_tail(self.store, focused=self._inspector_focused)

    def _build_overlay_lines(
        self,
        *,
        sheet_frame: SheetFrame | None = None,
        inspector_line_count: int | None = None,
        completions: tuple[list[CompletionCandidate], str | None] | None = None,
    ) -> list[TailLine] | None:
        if self._active_sheet is not None:
            return self._build_active_sheet_lines(
                frame=sheet_frame,
                inspector_line_count=inspector_line_count,
            )
        cands, _ = completions if completions is not None else self._query_completions()
        if cands:
            max_rows = 5 if self.renderer.rows < 20 else 7
            natural_rows = min(max_rows, len(cands) + 1 + (1 if len(cands) >= max_rows else 0))
            self._completion_menu_rows = min(
                max_rows, max(self._completion_menu_rows, natural_rows)
            )
            rendered = layout_frame(
                completion_frame(
                    cands,
                    self._menu_idx,
                    cols=self.renderer.cols,
                    min_rows=self._completion_menu_rows,
                ),
                self.renderer.cols,
                max_rows,
                glyphs=self._glyphs,
                no_color=self._no_color,
            )
            return [(render_text_ansi16(ln, no_color=self._no_color), True) for ln, _ in rendered]
        self._completion_menu_rows = 0
        return None

    def _build_active_sheet_lines(
        self,
        *,
        frame: SheetFrame | None = None,
        inspector_line_count: int | None = None,
    ) -> list[TailLine] | None:
        host = self._active_sheet
        if host is None:
            return None
        host.set_viewport(self.renderer.cols, self.renderer.rows)
        resolved_frame = frame if frame is not None else host.frame()
        insp_count = (
            inspector_line_count
            if inspector_line_count is not None
            else len(self._build_inspector_lines() or ())
        )
        ribbon_count = 1 if self.store.world.phase != "idle" else 0
        queued_count = min(3, len(self.store.queue_rail_items))
        cap = 26 if resolved_frame.tall else 18
        budget = max(5, min(cap, self.renderer.rows - 3 - insp_count - ribbon_count - queued_count))
        rendered = layout_frame(
            resolved_frame,
            self.renderer.cols,
            budget,
            glyphs=self._glyphs,
            no_color=self._no_color,
        )
        host.note_rendered_rows(len(rendered), cols=self.renderer.cols, max_rows=budget)
        out: list[TailLine] = []
        for line_t, has_caret in rendered:
            if has_caret and CARET_SENTINEL in line_t.plain:
                plain = line_t.plain
                idx = plain.find(CARET_SENTINEL)
                left_ansi = render_text_ansi16(line_t[:idx], no_color=self._no_color)
                right_ansi = render_text_ansi16(line_t[idx + 1 :], no_color=self._no_color)
                out.append((f"{left_ansi}{CURSOR_MARKER}{right_ansi}", True))
            else:
                out.append((render_text_ansi16(line_t, no_color=self._no_color), True))
        return out

    def _set_world_phase(self, phase: LivePhase, detail: str = "") -> None:
        if self.reducer is not None:
            self.reducer.set_phase(phase, detail)
            return
        self.store.world.phase = phase
        self.store.world.phase_detail = detail
        self.store.world.phase_started_at = time.monotonic()

    def _on_store_changed(self, _version: int) -> None:
        if (
            not self._running
            or self._stopping
            or self._should_exit
            or self._suspended_for_overlay
            or self._tty_hung_up
        ):
            return
        self._frame_scheduler.mark_dirty()

    def _redraw(self, *, force: bool = False, immediate: bool = False) -> None:
        if self._suspended_for_overlay or self._tty_hung_up:
            return
        if self._input_chunk_depth > 0 and not immediate:
            self._pending_chunk_redraw = True
            if force:
                self._pending_chunk_force_repaint = True
            return
        eff_force = force or self._pending_chunk_force_repaint
        self._pending_chunk_redraw = False
        self._pending_chunk_force_repaint = False
        self._redraw_now(force=eff_force, from_scheduler=False)

    def _redraw_now(self, *, force: bool = False, from_scheduler: bool = False) -> None:
        if self._suspended_for_overlay or self._tty_hung_up:
            return
        started_at = time.monotonic()
        if self._active_sheet is not None:
            self._active_sheet.set_viewport(self.renderer.cols, self.renderer.rows)
            sheet_frame: SheetFrame | None = self._active_sheet.frame()
        else:
            sheet_frame = None
        inspector_lines = self._build_inspector_lines()
        completions = self._query_completions() if self._active_sheet is None else None
        composer_lines = self._build_composer_lines(completions=completions)
        elicitation_lines = self._build_overlay_lines(
            sheet_frame=sheet_frame,
            inspector_line_count=len(inspector_lines or ()),
            completions=completions,
        )
        status_lines = self._build_status_and_menu_lines()
        reserved_bottom = (
            len(inspector_lines or ())
            + len(elicitation_lines or ())
            + len(composer_lines or ())
            + len(status_lines or ())
            + (2 if composer_lines else 0)
        )
        startup_lines = self._build_startup_lines(reserved_bottom_rows=reserved_bottom)
        hide_cursor = self._should_hide_cursor(sheet_frame=sheet_frame)
        try:
            self.renderer.render(
                self.store,
                startup_lines=startup_lines,
                composer_lines=composer_lines,
                elicitation_lines=elicitation_lines,
                inspector_lines=inspector_lines,
                status_lines=status_lines,
                hide_cursor=hide_cursor,
                force=force,
            )
        except (BlockingIOError, InterruptedError):
            return
        except OSError as exc:
            if exc.errno in _TTY_HANGUP_ERRNOS:
                self._on_tty_hangup()
                return
            raise
        finally:
            if not from_scheduler:
                self._frame_scheduler.note_rendered(time.monotonic() - started_at)

    def _build_startup_lines(self, *, reserved_bottom_rows: int) -> list[Text] | None:
        if not self.store.show_startup_screen or self._active_sheet is not None or self._help_open:
            return None
        max_rows = self.renderer.rows - reserved_bottom_rows - 2
        if max_rows < 1:
            return None
        from fast_agent.ui.live.splash.variants.minimal import render_startup_lines
        from fast_agent.ui.live.styles import ASCII_GLYPHS

        world = self.store.world
        lines = render_startup_lines(
            multiline=self._multiline_mode,
            cols=self.renderer.cols,
            max_rows=max_rows,
            version=world.version,
            latest_version=world.latest_version,
            update_command=world.update_command,
            cwd=world.exec_cwd or world.cwd,
            herdr_terminal_id=world.herdr_terminal_id,
            no_color=self.renderer._no_color,
            ascii_only=self.renderer._glyphs is ASCII_GLYPHS,
        )
        return lines or None

    def _flush_dirty_after_event(self) -> None:
        if not self._frame_scheduler.is_dirty:
            return
        if self._input_chunk_depth > 0:
            self._pending_chunk_redraw = True
            return
        self._frame_scheduler.flush_if_dirty()

    def _render_idle_prompt(self) -> None:
        if self._tty_hung_up:
            return
        self._frame_scheduler.close()
        self._set_world_phase("idle", "")
        # Ensure cursor is at column 0 before OSC 133;A (Ghostty VT fresh-line semantics).
        with suppress(OSError):
            self.renderer.flush_sealed(self.store)
        self._emit_prompt_mark("A")
        self._redraw(force=True, immediate=True)
        self._emit_prompt_mark("B")

    # ------------------------------------------------------------------
    # Unified Sheet & Elicitation API
    # ------------------------------------------------------------------

    def copy_text(self, text: str) -> bool:
        return self._host_services.copy_text(text)

    async def edit_text_externally(
        self,
        text: str,
        cursor: int | None = None,
    ) -> tuple[str, int] | None:
        """Temporarily leave raw mode and open ``$EDITOR`` on ``text``."""
        from fast_agent.ui.prompt.editor import edit_in_external_editor_async

        eff_cursor = len(text) if cursor is None else max(0, min(cursor, len(text)))
        if self._editor_fn is not None:
            try:
                outcome = await invoke_editor_callable(self._editor_fn, text)
            except Exception as exc:
                self._flash_toast(f"editor error: {exc}")
                return None
            return normalize_editor_outcome(outcome)

        if self._resolve_tty_fd() is None:
            return None

        loop = asyncio.get_running_loop()
        self._suspended_for_overlay = True
        self._frame_scheduler.close()
        with suppress(Exception):
            self.renderer.clear_tail()
        self._leave_raw_mode(loop)
        outcome: Any = None
        err_msg: str | None = None
        try:
            outcome = await edit_in_external_editor_async(text, cursor=eff_cursor)
        except Exception as exc:
            err_msg = f"editor error: {exc}"
        finally:
            self._suspended_for_overlay = False
            if not self._stopping and self._running:
                size = self._query_terminal_size()
                self._enter_raw_mode(loop)
                with suppress(Exception):
                    self._write_raw("\r\x1b[J")
                with suppress(OSError):
                    self.renderer.flush_sealed(self.store)
                if err_msg is not None:
                    self._flash_toast(err_msg)
                self._apply_terminal_size(size.columns, size.lines)
                self._redraw(force=True)

        if err_msg is not None:
            return None
        return normalize_editor_outcome(outcome)

    async def request_elicitation(
        self,
        request: ElicitationSheetRequest,
    ) -> ElicitationResponsePayload:
        """Display the unified ``ElicitationInteractiveSheet`` and await resolution."""
        if self.reducer is not None:
            prev_phase, prev_detail = self.reducer.begin_elicitation(request)
        else:
            prev_phase = self.store.world.phase
            prev_detail = self.store.world.phase_detail
            self.store.active_elicitation = request
            self._set_world_phase("waiting", f"{request.server_name} needs input")
        try:
            sheet = ElicitationInteractiveSheet(
                request,
                copy_fn=self.copy_text,
                edit_fn=self.edit_text_externally,
            )
            payload = await self.run_sheet(sheet, kind="blocking")
            return payload or ElicitationResponsePayload(action="cancel", data=None)
        finally:
            if self.reducer is not None:
                self.reducer.end_elicitation(
                    restore_phase=prev_phase,
                    restore_detail=prev_detail,
                )
            else:
                self.store.active_elicitation = None
                self._set_world_phase(prev_phase, prev_detail)
            self._redraw(force=True)

    async def run_sheet(
        self,
        sheet: InteractiveSheet[Any],
        *,
        on_receipt: Callable[[str], None] | None = None,
        kind: Literal["user", "blocking"] = "user",
    ) -> Any:
        """Display any ``InteractiveSheet`` in the mutable tail and await its result.

        ``kind="user"`` replaces any other user picker; ``kind="blocking"`` stacks on top
        of any open user picker so the picker resumes intact when the blocking sheet closes.
        """

        def _default_receipt(msg: str) -> None:
            if self.reducer is not None:
                self.reducer.add_notice("info", msg)

        self._ctrl_x_pending = False
        if self._chord_matcher is not None and self._chord_matcher.is_pending:
            self._chord_matcher.cancel()
            self._flash_toast(None)

        arm_delay_s = (
            0.4
            if kind == "blocking"
            and self._last_composer_input_at > 0.0
            and (time.monotonic() - self._last_composer_input_at) < 0.45
            else 0.0
        )

        host: SheetHost[Any] = SheetHost(
            sheet,
            on_redraw=lambda: self._redraw(),
            on_receipt=on_receipt or _default_receipt,
            arm_delay_s=arm_delay_s,
        )
        try:
            if kind == "user":
                remaining: list[tuple[SheetHost[Any], Literal["user", "blocking"]]] = []
                for existing_host, existing_kind in self._sheet_stack:
                    if existing_kind == "user":
                        existing_host.finish(None)
                    else:
                        remaining.append((existing_host, existing_kind))
                first_blocking_idx = next(
                    (i for i, (_, k) in enumerate(remaining) if k == "blocking"),
                    None,
                )
                if first_blocking_idx is not None:
                    remaining.insert(first_blocking_idx, (host, kind))
                else:
                    remaining.append((host, kind))
                self._sheet_stack = remaining
            else:
                self._sheet_stack.append((host, kind))
            self._redraw(force=True)
            return await host.future
        finally:
            self._sheet_stack = [(h, k) for (h, k) in self._sheet_stack if h is not host]
            host.finish(None)
            self._redraw(force=True)

    # ------------------------------------------------------------------
    # Tab completion, shortcuts, Ctrl+Y copy, F4 inspector, Ctrl+O transcript
    # ------------------------------------------------------------------

    def _record_undo(self) -> None:
        snap = (self._buffer, self._cursor)
        if not self._undo_stack or self._undo_stack[-1] != snap:
            self._undo_stack.append(snap)
        self._redo_stack.clear()

    def _undo_buffer(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append((self._buffer, self._cursor))
        prev_buf, prev_cur = self._undo_stack.pop()
        self._buffer = prev_buf
        self._cursor = max(0, min(prev_cur, len(prev_buf)))
        self._menu_idx = None
        self._menu_dismissed_buf = None
        return True

    def _redo_buffer(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append((self._buffer, self._cursor))
        next_buf, next_cur = self._redo_stack.pop()
        self._buffer = next_buf
        self._cursor = max(0, min(next_cur, len(next_buf)))
        self._menu_idx = None
        self._menu_dismissed_buf = None
        return True

    def _splice_token_at_cursor(self, token: str, *, replace_from: int | None = None) -> None:
        self._record_undo()
        before = self._buffer[: self._cursor if replace_from is None else replace_from]
        after = self._buffer[self._cursor :]
        lead = " " if before and not before[-1].isspace() else ""
        compact_tok = self._file_aliases.compact(token)
        insert = f"{lead}{compact_tok}"
        self._buffer = before + insert + after
        self._cursor = len(before) + len(insert)
        self._menu_idx = None
        self._menu_dismissed_buf = None
        self._force_path_menu = False

    def _apply_tab_completion(self, cands: Sequence[CompletionCandidate]) -> None:
        # Commit exactly the reference on screen, even if its snapshot just expired.
        if not cands or not cands[0].is_reference:
            cands, _ = self._query_completions(requested=True)
        if not cands:
            self._schedule_async_completion_warmup()
            return
        edit = self._completion_adapter.accept_edit(
            self._buffer, self._cursor, cands, self._menu_idx
        )
        if edit is None:
            return
        start, end, replacement = edit
        keep_dir_drill = should_keep_completion_dir_drill(cands, self._menu_idx, replacement)
        new_buf = self._buffer[:start] + replacement + self._buffer[end:]
        new_cur = start + len(replacement)
        if not keep_dir_drill and "^file:" in new_buf.lower():
            new_buf, mapped_cur = self._file_aliases.compact_text(new_buf, cursor=new_cur)
            if mapped_cur is not None:
                new_cur = mapped_cur
        if new_buf != self._buffer:
            self._record_undo()
        self._buffer = new_buf
        self._cursor = new_cur
        self._menu_idx = None
        self._menu_dismissed_buf = None
        self._warmed_completions = None
        self._force_path_menu = bool(keep_dir_drill)
        self._flash_toast(None)
        if self._force_path_menu:
            self._query_completions(requested=True)
        self._schedule_async_completion_warmup()

    def _invoke_cycle_shortcut(self, cb: Callable[[], str | None] | None) -> None:
        if cb is None:
            return
        try:
            notice = cb()
        except Exception as exc:
            notice = str(exc)
        if notice:
            self._flash_toast(notice)
        self._redraw()

    def _handle_clear_attachments(self) -> None:
        try:
            if self._file_aliases:
                cleared = self._file_aliases.strip_tokens(self._buffer)
            else:
                from fast_agent.ui.prompt.attachment_tokens import strip_local_attachment_tokens

                cleared = strip_local_attachment_tokens(self._buffer)
        except Exception:
            cleared = re.sub(r"\s*\^(?:file|url):\S+", "", self._buffer)
        if cleared != self._buffer:
            self._record_undo()
            self._buffer = cleared
            self._cursor = min(self._cursor, len(self._buffer))
            self._clear_draft_attachments_state(redraw=False)
            self._flash_toast("attachments cleared")
            self._redraw()

    async def _handle_clipboard_image_paste(self, *, quiet_if_empty: bool = False) -> None:
        if not self._enable_clipboard_image_paste:
            if not quiet_if_empty:
                self._flash_toast("image paste not supported by model")
                self._redraw()
            return
        try:
            from fast_agent.ui.prompt.clipboard_image import (
                ClipboardNoImageError,
                paste_clipboard_image_to_temp_png,
            )

            pasted = await asyncio.to_thread(paste_clipboard_image_to_temp_png)
            token = self._file_aliases.register_path(pasted.path, avoid_in=self._buffer)
            self._record_undo()
            before = self._buffer[: self._cursor]
            lead = " " if before and not before[-1].isspace() else ""
            insert = f"{lead}{token} "
            self._buffer = before + insert + self._buffer[self._cursor :]
            self._cursor += len(insert)
            self._menu_idx = None
            self._menu_dismissed_buf = self._buffer
            self._flash_toast("attached clipboard image")
        except ClipboardNoImageError:
            if quiet_if_empty:
                return
            self._flash_toast("no image on clipboard")
        except Exception as exc:
            if quiet_if_empty:
                return
            self._flash_toast(f"clipboard image: {exc}")
        self._redraw()

    def _schedule_missing_file_check(self) -> None:
        self._host_services.missing_files.schedule(
            self.expanded_buffer,
            cwd=self._completion_adapter.path_index.cwd,
        )

    def _clear_draft_attachments_state(self, *, redraw: bool = False) -> None:
        self._host_services.attachments.clear(notify_change=redraw)

    def _apply_draft_attachment_summary(
        self, key: tuple[str, str | None, str], summary: Any
    ) -> bool:
        return self._host_services.attachments.apply_summary(key, summary)

    def _schedule_draft_attachment_check(self, *, debounce_s: float = 0.15) -> None:
        self._host_services.attachments.schedule(
            self.expanded_buffer,
            cwd=self._completion_adapter.path_index.cwd,
            debounce_s=debounce_s,
            clear_notify=False,
        )

    def _apply_editor_outcome(self, outcome: Any) -> None:
        from fast_agent.ui.prompt.editor import EditorOutcome

        if isinstance(outcome, EditorOutcome):
            if outcome.error:
                self._flash_toast(outcome.error)
                return
            if outcome.aborted:
                self._flash_toast("edit cancelled · draft unchanged")
                return
            if outcome.changed:
                self._record_undo()
                compacted, mapped = self._file_aliases.compact_text(
                    outcome.text, cursor=outcome.cursor
                )
                self._buffer = compacted
                self._cursor = max(
                    0,
                    min(len(compacted) if mapped is None else mapped, len(compacted)),
                )
                self._menu_idx = None
                self._menu_dismissed_buf = None
                self._force_path_menu = False
                if outcome.cleared:
                    self._flash_toast("draft cleared in editor · Ctrl+Z undo")
                elif outcome.editor_label:
                    self._flash_toast(f"edited in {outcome.editor_label} · Ctrl+Z undo")
            return
        if isinstance(outcome, str):
            compacted = self._file_aliases.compact(outcome)
            if compacted != self._buffer:
                self._record_undo()
            self._buffer = compacted
            self._cursor = len(compacted)
            self._menu_idx = None
            self._menu_dismissed_buf = None
            self._force_path_menu = False

    async def _handle_external_editor(self) -> None:
        self._focus_composer()
        loop = self._loop or asyncio.get_running_loop()
        expanded_buf, expanded_cur = self._file_aliases.expand_text(
            self._buffer, cursor=self._cursor
        )
        eff_editor_cursor = self._cursor if expanded_cur is None else expanded_cur
        if self._editor_fn is not None:
            result = self._editor_fn(expanded_buf)
            self._apply_editor_outcome(result)
            self._redraw()
            return

        from fast_agent.ui.prompt.editor import edit_text_in_editor

        if self._resolve_tty_fd() is None:
            # Headless fallback: standard emacs end-of-line
            line_end = self._buffer.find("\n", self._cursor)
            self._cursor = len(self._buffer) if line_end == -1 else line_end
            self._redraw()
            return

        self._suspended_for_overlay = True
        self._frame_scheduler.close()
        with suppress(Exception):
            self.renderer.clear_tail()
        self._leave_raw_mode(loop)
        outcome: Any = None
        err_msg: str | None = None
        try:
            outcome = await asyncio.to_thread(
                edit_text_in_editor, expanded_buf, cursor=eff_editor_cursor
            )
        except Exception as exc:
            err_msg = f"editor error: {exc}"
        finally:
            size = self._query_terminal_size()
            self._suspended_for_overlay = False
            self._enter_raw_mode(loop)
            with suppress(Exception):
                self._write_raw("\r\x1b[J")
            with suppress(OSError):
                self.renderer.flush_sealed(self.store)
            if err_msg is not None:
                self._flash_toast(err_msg)
            elif outcome is not None:
                self._apply_editor_outcome(outcome)
            self._apply_terminal_size(size.columns, size.lines)
            self._redraw(force=True)

    @contextmanager
    def terminal_interaction(self) -> Generator[None]:
        """Hand the terminal to a picker until its application has exited."""
        if self._suspended_for_overlay:
            raise TerminalInteractionUnavailable(
                "Scrollback terminal interaction is already suspended"
            )
        loop = self._loop
        if (
            loop is None
            or not self._running
            or self._stopping
            or self._should_exit
            or self._tty_hung_up
            or not self._reader_registered
        ):
            raise TerminalInteractionUnavailable(
                "Scrollback terminal interaction requires an active TTY"
            )
        with terminal_app_session(
            self._active_tty_fd, self._output_stream, self._suspend_terminal(loop)
        ):
            yield

    @contextmanager
    def _suspend_terminal(self, loop: asyncio.AbstractEventLoop) -> Generator[None]:
        self._suspended_for_overlay = True
        try:
            self._frame_scheduler.close()
            with suppress(Exception):
                self.renderer.clear_tail()
            # Keep hangup handling while prompt_toolkit owns the input reader.
            self._leave_raw_mode(loop, keep_hangup_handler=True)
            if self._tty_hung_up:
                raise TerminalInteractionUnavailable("TTY hung up before terminal interaction")
            yield
        finally:
            self._suspended_for_overlay = False
            if self._running and not (self._stopping or self._should_exit or self._tty_hung_up):
                self._enter_raw_mode(loop)
                self._reconcile_terminal_size(force_redraw=True)

    async def run_interactive_shell(self, payload: Any) -> Any:
        """Suspend raw mode and run an interactive `!` subshell or TTY command."""
        if self._tty_hung_up or self._should_exit or self._suspended_for_overlay:
            return None
        tty_in_fd = self._resolve_tty_fd()
        if tty_in_fd is None or not os.isatty(tty_in_fd):
            return None
        tty_out_fd = tty_in_fd
        out_fileno = getattr(self._output_stream, "fileno", None)
        if callable(out_fileno):
            with suppress(OSError, ValueError):
                cand = out_fileno()
                if isinstance(cand, int) and os.isatty(cand):
                    tty_out_fd = cand

        from fast_agent.ui.interactive_shell import run_interactive_shell_with_meta

        loop = self._loop or asyncio.get_running_loop()
        self._suspended_for_overlay = True
        self._frame_scheduler.close()
        with suppress(Exception):
            self.renderer.clear_tail()
        self._leave_raw_mode(loop)
        outcome: Any = None
        try:
            outcome = await asyncio.to_thread(
                run_interactive_shell_with_meta,
                payload.command,
                echo_command=True,
                restore_scroll_region=True,
                tty_in_fd=tty_in_fd,
                tty_out_fd=tty_out_fd,
            )
            if (
                outcome is not None
                and outcome.used_pty
                and not outcome.saw_alt_screen
                and outcome.result.stdout
                and not outcome.result.stdout.endswith("\n")
            ):
                with suppress(OSError):
                    os.write(tty_out_fd, b"\r\n")
        finally:
            size = self._query_terminal_size()
            self.renderer._has_committed_anything = True
            self.renderer._tail_line_count = 0
            self.renderer._last_tail_lines = []
            self.renderer.set_viewport(size.columns, size.lines)
            self._set_world_phase("idle", "")
            self._suspended_for_overlay = False
            if not self._tty_hung_up and not self._should_exit:
                self._enter_raw_mode(loop)
        return outcome

    def _handle_copy_latest(self) -> None:
        artifacts = self.store.copyable_artifacts()
        if not artifacts:
            self._flash_toast("nothing to copy")
            self._redraw()
            return
        latest = artifacts[-1]
        n_lines = max(1, len(latest.content.splitlines()))
        if self._copy_fn is not None:
            ok = self._copy_fn(latest.content)
            msg = (
                f"copied {latest.label} ({n_lines} lines)" if ok else f"copy failed: {latest.label}"
            )
        else:
            _, msg = _default_copy_text(latest.content, self._output_stream, label=latest.label)
        self._flash_toast(msg)
        self._redraw()

    def _handle_open_copy_picker(self) -> None:
        if self._active_sheet is not None:
            return
        artifacts = self.store.copyable_artifacts()
        if not artifacts:
            self._flash_toast("nothing to copy")
            self._redraw()
            return

        async def _pick() -> None:
            chosen = await self.run_sheet(make_copy_picker_sheet(artifacts))
            if chosen is not None:
                n_lines = max(1, len(chosen.content.splitlines()))
                if self._copy_fn is not None:
                    ok = self._copy_fn(chosen.content)
                    msg = (
                        f"copied {chosen.label} ({n_lines} lines)"
                        if ok
                        else f"copy failed: {chosen.label}"
                    )
                else:
                    _, msg = _default_copy_text(
                        chosen.content, self._output_stream, label=chosen.label
                    )
                self._flash_toast(msg)
                self._redraw()

        asyncio.create_task(_pick())

    def _handle_toggle_inspector(self) -> None:
        if self.reducer is not None:
            self.reducer.toggle_inspector()
        else:
            self.store.inspector_open = not self.store.inspector_open
        self.toggle_inspector()

    # ------------------------------------------------------------------
    # Queueing & turn lifecycle
    # ------------------------------------------------------------------

    def _enqueue_input(
        self,
        text: str,
        *,
        source: Literal["user", "hc_peer", "hc_notice"],
        sender: str | None,
    ) -> QueuedInputMessage:
        msg = QueuedInputMessage(
            queue_id=uuid.uuid4().hex[:10],
            source=source,
            sender=sender,
            text=text,
        )
        self._queue_message(msg)
        return msg

    def _queue_message(self, message: QueuedInputMessage) -> None:
        if self.reducer is not None:
            self.reducer.enqueue_input(message)
        else:
            self.store.queued_inputs.append(message)
            report_queued_input(len(self.store.queued_inputs))
            self.store.notify()
        self._redraw()

    def _pop_next_queued_input(self) -> Any:
        if not self.store.queued_inputs:
            return None
        if self.reducer is not None:
            return self.reducer.pop_next_queued_input()
        delivery = pop_queued_delivery(self.store.queued_inputs)
        report_queued_input(len(self.store.queued_inputs))
        self.store.notify()
        return delivery

    def dispatch_wake_payload(self, payload: Any) -> None:
        """Start a background-wake turn, or enqueue the full payload if busy or not ready."""
        if self._should_exit or self._stopping or self._tty_hung_up:
            return
        if self.is_turn_active or not self._running:
            self._queue_message(make_wake_queued_input(uuid.uuid4().hex[:10], payload))
            return
        self._start_turn(payload)

    def _pop_last_user_queued_text(self) -> str | None:
        if not self.store.queued_inputs:
            return None
        popped = pop_last_user_queued_input(self.store.queued_inputs, self.reducer)
        if popped is not None and self.reducer is None:
            report_queued_input(len(self.store.queued_inputs))
            self.store.notify()
        return popped

    def _collected_history(self) -> list[str]:
        return collect_prompt_history(self._history, self.store)

    def _handle_open_tool_staging(self) -> None:
        if self._active_sheet is not None or self._tool_staging_in_flight:
            return
        self._tool_staging_in_flight = True
        opened_agent = self.store.world.agent_name
        pre_open_draft = self._buffer
        pre_open_caret = self._cursor
        self._menu_idx = None
        self._menu_dismissed_buf = None
        self._force_path_menu = False

        async def _stage() -> None:
            from fast_agent.ui.live.command_io import (
                build_live_tool_capability_sheet,
                format_tool_staging_toast,
                resolve_live_tool_replace_partial,
                tool_sheet_has_disabled_plugin_tools,
                tool_sheet_has_stageable_tools,
            )
            from fast_agent.ui.prompt.attachment_tokens import restage_tool_mentions
            from fast_agent.ui.tool_capabilities import ToolStagingResult

            try:
                sheet: Any = None
                if self._tool_sheet_builder is not None:
                    sheet = await self._tool_sheet_builder(pre_open_draft, pre_open_caret)
                elif self._prompt_provider is not None:
                    sheet = await build_live_tool_capability_sheet(
                        self._prompt_provider,
                        opened_agent,
                        store=self.store,
                        intent="stage",
                        draft=pre_open_draft,
                        caret=pre_open_caret,
                        is_turn_active=lambda: self.is_turn_active,
                    )

                if (
                    self._stopping
                    or self._active_sheet is not None
                    or self.store.world.agent_name != opened_agent
                ):
                    return

                if sheet is None or not tool_sheet_has_stageable_tools(sheet):
                    msg = (
                        "no stageable tools · /tools to enable plugins"
                        if tool_sheet_has_disabled_plugin_tools(sheet)
                        else "no stageable tools on current agent"
                    )
                    self._flash_toast(msg)
                    self._redraw()
                    return

                res = await self.run_sheet(sheet)
                if (
                    isinstance(res, ToolStagingResult)
                    and (res.added or res.removed)
                    and not self._stopping
                    and self.store.world.agent_name == opened_agent
                ):
                    live_draft = self._buffer
                    live_caret = self._cursor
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
                    self.set_buffer_with_caret(new_draft, new_caret)
                    toast = format_tool_staging_toast(res)
                    if toast:
                        self._flash_toast(toast)
                        self._redraw()
            finally:
                self._tool_staging_in_flight = False

        asyncio.create_task(_stage())

    async def _insert_model(self) -> None:
        edit = await self._host_services.pick_model(
            self.run_sheet,
            lambda: self._buffer[: self._cursor],
            activate_provider_fn=self._activate_model_provider,
            is_turn_active=lambda: self.is_turn_active,
        )
        if edit:
            start, text = edit
            self._warmed_completions = None
            self._splice_token_at_cursor(text, replace_from=start)
        self._redraw()

    def _handle_open_find_file(self) -> None:
        if self._active_sheet is not None:
            return

        async def _pick() -> None:
            path_index = self._completion_adapter.path_index
            sheet = FindFileSheet(path_index, no_color=self._no_color)
            refresh_task: asyncio.Task[None] | None = None
            if not path_index.loaded or getattr(path_index, "dirty", False):

                async def _refresh_in_bg() -> None:
                    await path_index.refresh_async()
                    active = self._active_sheet
                    if active is not None and active.sheet is sheet:
                        refresh_fn = getattr(sheet, "refresh_results", None)
                        if callable(refresh_fn):
                            refresh_fn()
                        self._redraw()

                refresh_task = asyncio.create_task(_refresh_in_bg())
            try:
                result = await self.run_sheet(sheet)
            finally:
                if refresh_task is not None and not refresh_task.done():
                    refresh_task.cancel()
            if isinstance(result, FindFileResult):
                self._splice_token_at_cursor(result.token)
                self._completion_adapter.record_mentioned(result.path)
                self._redraw()

        asyncio.create_task(_pick())

    def _handle_open_history_search(self) -> None:
        if self._active_sheet is not None:
            return
        initial_query = history_initial_query_for_draft(self._buffer)
        history = self._collected_history()

        async def _pick() -> None:
            sel = await self.run_sheet(HistorySearchSheet(history, initial_query=initial_query))
            if isinstance(sel, HistorySelection):
                self._record_undo()
                self._buffer = self._file_aliases.compact(sel.text)
                self._cursor = len(self._buffer)
                self._menu_idx = None
                self._menu_dismissed_buf = None
                self._force_path_menu = False
                if sel.submit_now:
                    self._submit_current_buffer()
                else:
                    self._redraw()

        asyncio.create_task(_pick())

    def _handle_open_queue_sheet(self) -> None:
        if self._active_sheet is not None:
            return

        async def _open_q() -> None:
            res = await self.run_sheet(create_queue_sheet(self.store, self.reducer))
            if isinstance(res, QueueActionResult) and res.action == "edit":
                self._record_undo()
                compacted_queued = self._file_aliases.compact(res.text)
                if self._buffer.strip():
                    self._buffer = f"{self._buffer}\n{compacted_queued}"
                else:
                    self._buffer = compacted_queued
                self._cursor = len(self._buffer)
                self._menu_idx = None
                self._menu_dismissed_buf = None
                self._force_path_menu = False
                self._redraw()

        asyncio.create_task(_open_q())

    def _create_turn_task(self, prompt_text: Any) -> asyncio.Task[int]:
        self.store.startup_dismissed = True
        self._set_world_phase("sending", "")
        # Clear idle prompt tail first so OSC 133;C lands cleanly at column 0.
        if not self._suspended_for_overlay:
            self._frame_scheduler.close()
            self.renderer.clear_tail()
            self._emit_prompt_mark("C")

        async def _runner() -> int:
            exit_code = 0
            try:
                assert self._submit_turn is not None
                result = await self._submit_turn(prompt_text)
                exit_code = 0 if result is None else int(result)
            except asyncio.CancelledError:
                exit_code = 130
                raise
            except Exception:
                exit_code = 1
                raise
            finally:
                # Commit final sealed items ONLY while this StreamSession still owns the terminal!
                if (
                    not self._suspended_for_overlay
                    and not self._handed_off_to_workbench
                    and not self._tty_hung_up
                ):
                    self._frame_scheduler.close()
                    with suppress(OSError):
                        self.renderer.flush_sealed(self.store)
                    self._emit_prompt_mark(f"D;{exit_code}")
            return exit_code

        return asyncio.create_task(_runner())

    def _create_adopt_task(self, external_task: asyncio.Task[Any]) -> asyncio.Task[int]:
        async def _adopted_runner() -> int:
            exit_code = 0
            try:
                await external_task
            except asyncio.CancelledError:
                exit_code = 130
                raise
            except Exception:
                exit_code = 1
                raise
            finally:
                if (
                    not self._suspended_for_overlay
                    and not self._handed_off_to_workbench
                    and not self._tty_hung_up
                ):
                    self._frame_scheduler.close()
                    with suppress(OSError):
                        self.renderer.flush_sealed(self.store)
                    self._emit_prompt_mark(f"D;{exit_code}")
            return exit_code

        return asyncio.create_task(_adopted_runner())

    def _on_turn_started(self) -> None:
        if not self._suspended_for_overlay:
            self._redraw(force=True)

    def _on_turn_retired(self) -> None:
        self._completion_adapter.invalidate_paths()

    def _on_turn_idle(self) -> None:
        if self._running and not self._should_exit and not self._suspended_for_overlay:
            self._render_idle_prompt()

    def _start_turn(self, prompt_text: Any) -> None:
        if self._submit_turn is None:
            self._redraw()
            return
        self._turn_owner.start(prompt_text)

    def cancel_active_turn(self) -> bool:
        """Cancel the active turn task if one is running."""
        return self._turn_owner.cancel_active()

    def adopt_turn_task(self, external_task: asyncio.Task[Any] | None) -> None:
        """Adopt an in-flight (or already-finished) turn task handed off via Ctrl+O."""
        if self._should_exit or self._stopping or self._tty_hung_up:
            return
        self._turn_owner.adopt(external_task)

    # ------------------------------------------------------------------
    # Event dispatch
    # ------------------------------------------------------------------

    def _submit_current_buffer(self) -> None:
        submitted = self._file_aliases.expand(self._buffer)
        if not submitted.strip():
            return
        self._last_composer_input_at = 0.0
        self._file_aliases.clear()
        self._buffer = ""
        self._cursor = 0
        self._clear_draft_attachments_state(redraw=False)
        self._menu_idx = None
        self._menu_dismissed_buf = None
        self._force_path_menu = False
        self._help_open = False
        for mentioned_path in extract_mentioned_paths(submitted):
            self._completion_adapter.record_mentioned(mentioned_path)
        self._history.append(submitted)
        self._history_idx = None
        self._history_draft = ""
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._flash_toast(None)

        if self._is_turn_running():
            if is_hc_message(submitted):
                src, sender = _classify_hc_paste(submitted)
                self._enqueue_input(submitted, source=src, sender=sender)
            else:
                from fast_agent.ui.live.slash_policy import classify_live_slash_input

                s_strip = submitted.strip()
                policy = classify_live_slash_input(s_strip, is_turn_active=True)
                if policy == "IMMEDIATE" and self._immediate_slash_handler is not None:
                    handler = self._immediate_slash_handler

                    async def _run_immediate() -> None:
                        await handler(s_strip)

                    asyncio.create_task(_run_immediate())
                    self._redraw()
                else:
                    self._enqueue_input(submitted, source="user", sender=None)
                    leading_file = is_leading_file_mention(
                        s_strip,
                        known_agents=self._completion_adapter.completer.agents,
                        cwd=self._completion_adapter.path_index.cwd,
                    )
                    if s_strip.startswith(("/", "!", "@")) or (
                        s_strip.startswith("#")
                        and not s_strip.startswith("###")
                        and not leading_file
                    ):
                        cmd_head = s_strip.split(None, 1)[0]
                        self._flash_toast(f"queued {cmd_head} · runs after turn · ↑ edit")
                        self._redraw()
        else:
            self._start_turn(submitted)

    def _handle_window_event(self, event: KeyEvent) -> bool:
        if event.name == "focus_out":
            return True
        if event.name == "focus_in":
            # Reconcile size only if PTY dimensions actually changed — never force redraw on hover focus!
            self._reconcile_terminal_size(force_redraw=False)
            return True
        if event.name.startswith("resize:"):
            live = self._query_live_tty_size()
            if live is not None:
                self._apply_terminal_size(live.columns, live.lines)
            else:
                cols_s, _, rows_s = event.name[7:].partition("x")
                if cols_s.isdigit() and rows_s.isdigit():
                    self._apply_terminal_size(int(cols_s), int(rows_s))
            return True
        return False

    def _handle_hc_paste_event(self, event: InputEvent) -> bool:
        # P0-6: Intercept <hc> bracketed pastes BEFORE elicitation forms and BEFORE draft buffer!
        if isinstance(event, PasteEvent) and event.text and is_hc_message(event.text):
            self._last_composer_input_at = 0.0
            # Guard trailing CR that herdr-core sends ~200ms after bracketed paste,
            # even when a human draft or elicitation form is active.
            self._suppress_trailing_enter_until = time.monotonic() + 1.0
            if not self._is_turn_running() and not self._has_blocking_sheet:
                self._start_turn(event.text)
            else:
                src, sender = _classify_hc_paste(event.text)
                self._enqueue_input(event.text, source=src, sender=sender)
            return True

        # Swallow the single trailing CR arriving within 1.0s of an intercepted <hc> paste,
        # even if the human has an unfinished draft or an open elicitation form.
        if (
            isinstance(event, KeyEvent)
            and event.name == "enter"
            and time.monotonic() <= self._suppress_trailing_enter_until
        ):
            self._suppress_trailing_enter_until = 0.0
            return True
        return False

    async def _handle_paste_event(self, event: PasteEvent) -> None:
        text = event.text.replace("\r\n", "\n").replace("\r", "\n")
        literal_context = self._buffer.lstrip().startswith(("/", "!", "#"))
        if not text:
            if self._enable_clipboard_image_paste and not literal_context:
                await self._handle_clipboard_image_paste(quiet_if_empty=True)
            return
        self._help_open = False
        paste_toast: str | None = None
        if not literal_context:
            with suppress(Exception):
                from fast_agent.ui.prompt.pasted_paths import (
                    pasted_image_paths,
                    unsupported_image_paste_message,
                )

                if self._enable_clipboard_image_paste:
                    img_paths = pasted_image_paths(text)
                    if img_paths:
                        img_tokens = [
                            self._file_aliases.register_path(p, avoid_in=self._buffer)
                            for p in img_paths
                        ]
                        before = self._buffer[: self._cursor]
                        lead = " " if before and not before[-1].isspace() else ""
                        text = f"{lead}{' '.join(img_tokens)} "
                        paste_toast = "attached image"
                else:
                    paste_toast = unsupported_image_paste_message(text)
            if paste_toast is None and "^file:" in text.lower():
                text = self._file_aliases.compact(text, avoid_in=self._buffer)
        self._record_undo()
        self._buffer = self._buffer[: self._cursor] + text + self._buffer[self._cursor :]
        self._cursor += len(text)
        self._menu_idx = None
        # Suppress completion menu pop-open on paste bursts!
        self._menu_dismissed_buf = self._buffer
        self._flash_toast(paste_toast)
        self._redraw()

    def _handle_text_event(self, event: TextEvent) -> None:
        if event.text == "?" and not self._buffer:
            self._help_open = not self._help_open
            self._flash_toast(None)
            self._redraw()
            return
        self._help_open = False
        self._record_undo()
        self._buffer = self._buffer[: self._cursor] + event.text + self._buffer[self._cursor :]
        self._cursor += len(event.text)
        self._menu_idx = None
        self._menu_dismissed_buf = None
        if any(ch.isspace() for ch in event.text):
            self._force_path_menu = False
        self._flash_toast(None)
        self._schedule_async_completion_warmup()
        self._redraw()

    def _handle_completion_key(
        self,
        name: str,
        menu_candidates: Sequence[CompletionCandidate],
    ) -> bool:
        if name == "tab":
            self._apply_tab_completion(menu_candidates)
            self._redraw()
            return True

        if name == "ctrl_space":
            self._force_path_menu = True
            self._schedule_async_completion_warmup()
            self._menu_dismissed_buf = None
            self._menu_idx = None
            self._redraw()
            return True

        if not menu_candidates:
            return False

        if name in ("ctrl_p", "ctrl_g") and self._menu_idx is not None:
            selected = menu_candidates[self._menu_idx % len(menu_candidates)]
            if selected.herdr_address:
                self._host_services.navigate_herdr(selected.herdr_address, peek=name == "ctrl_p")
                return True

        if name == "alt_t":
            self._handle_open_tool_staging()
            return True

        if name == "ctrl_a":
            if self._cursor <= 0 or self._buffer[self._cursor - 1].isspace():
                return False
            eff_idx = 0 if self._menu_idx is None else (self._menu_idx % len(menu_candidates))
            active_cand = menu_candidates[eff_idx]
            if not (active_cand.start <= self._cursor <= active_cand.end):
                return False
            dir_check = getattr(CompletionAdapter, "is_directory_upgrade_target", None)
            is_dir_target = (
                bool(dir_check(self._buffer, self._cursor, menu_candidates, self._menu_idx))
                if callable(dir_check)
                else CompletionAdapter.is_directory_candidate(active_cand)
            )
            if is_dir_target:
                self._flash_toast("^A attaches files only")
                self._redraw()
                return True
            edit = CompletionAdapter.resolve_attach_upgrade(
                self._buffer, self._cursor, menu_candidates, self._menu_idx
            )
            if edit is not None:
                start, end, replacement = edit
                new_buf = self._buffer[:start] + replacement + self._buffer[end:]
                new_cur = start + len(replacement)
                if "^file:" in new_buf.lower():
                    new_buf, mapped_cur = self._file_aliases.compact_text(new_buf, cursor=new_cur)
                    if mapped_cur is not None:
                        new_cur = mapped_cur
                self._record_undo()
                self._buffer = new_buf
                self._cursor = new_cur
                self._menu_idx = None
                self._menu_dismissed_buf = None
                self._force_path_menu = False
                self._warmed_completions = None
                self._flash_toast("attached as ^file: · Ctrl+Z undo")
                self._redraw()
                return True
            return False

        if name == "enter" and self._menu_idx is not None:
            self._apply_tab_completion(menu_candidates)
            self._redraw()
            return True

        if name in ("up", "shift_tab"):
            self._menu_idx = (
                len(menu_candidates) - 1
                if self._menu_idx is None
                else (self._menu_idx - 1) % len(menu_candidates)
            )
            self._redraw()
            return True

        if name == "down":
            self._menu_idx = (
                0 if self._menu_idx is None else (self._menu_idx + 1) % len(menu_candidates)
            )
            self._redraw()
            return True

        if name == "escape" and not self._help_open:
            self._menu_dismissed_buf = self._buffer
            self._force_path_menu = False
            self._menu_idx = None
            self._redraw()
            return True

        return False

    def _handle_inspector_event(self, event: InputEvent) -> bool:
        if isinstance(event, KeyEvent) and event.name == "f4":
            self._handle_toggle_inspector()
            return True
        if not self.store.inspector_open:
            return False
        if isinstance(event, KeyEvent) and event.name == "escape":
            self._handle_toggle_inspector()
            return True
        if not self._inspector_focused:
            return False
        if isinstance(event, TextEvent):
            # Validate the whole burst before consuming anything from the draft.
            tab = self.store.inspector_tab
            for key in event.text:
                if key in INSPECTOR_TAB_KEYS:
                    tab = INSPECTOR_TAB_KEYS[key]
                elif tab != "inference" or key not in "[]":
                    return False
            for key in event.text:
                if key in "[]":
                    step_inference_turn(self.store, 1 if key == "[" else -1)
                    self.renderer.scroll_inspector("home")
                elif self.store.inspector_tab != INSPECTOR_TAB_KEYS[key]:
                    self.store.inspector_tab = INSPECTOR_TAB_KEYS[key]
                    self.renderer.scroll_inspector("home")
        elif isinstance(event, KeyEvent):
            if event.name not in INSPECTOR_SCROLL_KEYS:
                return False
            if event.name == "home" and self.store.inspector_tab == "inference":
                self.store.inference_turn_id = None
            self.renderer.scroll_inspector(event.name)
        else:
            return False
        self._redraw()
        return True

    def _handle_composer_key(self, name: str) -> bool:
        if name == "enter":
            if self._multiline_mode:
                self._record_undo()
                self._buffer = self._buffer[: self._cursor] + "\n" + self._buffer[self._cursor :]
                self._cursor += 1
                self._redraw()
                return True
            self._submit_current_buffer()
            return True

        if name == "shift_enter":
            self._record_undo()
            self._buffer = self._buffer[: self._cursor] + "\n" + self._buffer[self._cursor :]
            self._cursor += 1
            self._force_path_menu = False
            self._redraw()
            return True

        if name in ("ctrl_j", "alt_enter"):
            if self._multiline_mode:
                self._submit_current_buffer()
                return True
            self._record_undo()
            self._buffer = self._buffer[: self._cursor] + "\n" + self._buffer[self._cursor :]
            self._cursor += 1
            self._force_path_menu = False
            self._redraw()
            return True

        if name == "backspace":
            self._help_open = False
            if self._cursor > 0:
                span = self._file_aliases.atomic_delete_span(self._buffer, self._cursor, "backward")
                if span is not None:
                    self._record_undo()
                    start, end = span
                    self._buffer = self._buffer[:start] + self._buffer[end:]
                    self._cursor = start
                    self._menu_idx = None
                    self._menu_dismissed_buf = None
                    self._warmed_completions = None
                    if not self._buffer:
                        self._force_path_menu = False
                    self._redraw()
                    return True
                self._record_undo()
                deleted_ch = self._buffer[self._cursor - 1]
                self._buffer = self._buffer[: self._cursor - 1] + self._buffer[self._cursor :]
                self._cursor -= 1
                self._menu_idx = None
                self._menu_dismissed_buf = None
                self._warmed_completions = None
                if not self._buffer:
                    self._force_path_menu = False
                elif (
                    deleted_ch == "/"
                    and self._cursor > 0
                    and not self._buffer[self._cursor - 1].isspace()
                ):
                    self._force_path_menu = True
                elif self._force_path_menu and (
                    self._cursor == 0 or self._buffer[self._cursor - 1].isspace()
                ):
                    self._force_path_menu = False
                self._redraw()
            return True

        if name == "delete":
            if self._cursor < len(self._buffer):
                span = self._file_aliases.atomic_delete_span(self._buffer, self._cursor, "forward")
                self._record_undo()
                if span is not None:
                    start, end = span
                    self._buffer = self._buffer[:start] + self._buffer[end:]
                    self._cursor = start
                else:
                    self._buffer = self._buffer[: self._cursor] + self._buffer[self._cursor + 1 :]
                self._menu_idx = None
                self._menu_dismissed_buf = None
                self._redraw()
            return True

        if name == "left":
            if self._cursor > 0:
                self._cursor -= 1
                self._redraw()
            return True

        if name == "right":
            if self._cursor < len(self._buffer):
                self._cursor += 1
                self._redraw()
            return True

        if name in ("ctrl_left", "alt_left", "alt_b"):
            i = self._cursor
            while i > 0 and self._buffer[i - 1].isspace():
                i -= 1
            while i > 0 and not self._buffer[i - 1].isspace():
                i -= 1
            self._cursor = i
            self._redraw()
            return True

        if name in ("ctrl_right", "alt_right", "alt_f"):
            i = self._cursor
            n = len(self._buffer)
            while i < n and not self._buffer[i].isspace():
                i += 1
            while i < n and self._buffer[i].isspace():
                i += 1
            self._cursor = i
            self._redraw()
            return True

        if name == "alt_d":
            i = self._cursor
            n = len(self._buffer)
            while i < n and self._buffer[i].isspace():
                i += 1
            while i < n and not self._buffer[i].isspace():
                i += 1
            if i > self._cursor:
                self._record_undo()
                self._buffer = self._buffer[: self._cursor] + self._buffer[i:]
                self._menu_idx = None
                self._menu_dismissed_buf = None
                self._redraw()
            return True

        if name == "ctrl_z":
            if self._undo_buffer():
                self._redraw()
            return True

        if name == "alt_z":
            if self._redo_buffer() or self._undo_buffer():
                self._redraw()
            return True

        if name in ("home", "ctrl_a"):
            line_start = self._buffer.rfind("\n", 0, self._cursor)
            self._cursor = 0 if line_start == -1 else line_start + 1
            self._redraw()
            return True

        if name == "end":
            line_end = self._buffer.find("\n", self._cursor)
            self._cursor = len(self._buffer) if line_end == -1 else line_end
            self._redraw()
            return True

        if name == "ctrl_u":
            line_start = self._buffer.rfind("\n", 0, self._cursor)
            cut_from = 0 if line_start == -1 else line_start + 1
            if cut_from < self._cursor:
                self._record_undo()
            self._buffer = self._buffer[:cut_from] + self._buffer[self._cursor :]
            self._cursor = cut_from
            self._menu_idx = None
            self._force_path_menu = False
            self._redraw()
            return True

        if name == "ctrl_k":
            line_end = self._buffer.find("\n", self._cursor)
            cut_to = len(self._buffer) if line_end == -1 else line_end
            if cut_to > self._cursor:
                self._record_undo()
            self._buffer = self._buffer[: self._cursor] + self._buffer[cut_to:]
            self._redraw()
            return True

        if name == "ctrl_w":
            new_buf, new_cur, consumed = CompletionAdapter.pop_path_segment_backward(
                self._buffer, self._cursor
            )
            if consumed:
                self._record_undo()
                self._buffer = new_buf
                self._cursor = new_cur
                self._menu_idx = None
                self._menu_dismissed_buf = None
                self._warmed_completions = None
                self._force_path_menu = True
                self._redraw()
                return True
            i = self._cursor
            while i > 0 and self._buffer[i - 1].isspace():
                i -= 1
            while i > 0 and not self._buffer[i - 1].isspace():
                i -= 1
            if i < self._cursor:
                self._record_undo()
            self._buffer = self._buffer[:i] + self._buffer[self._cursor :]
            self._cursor = i
            self._menu_idx = None
            self._redraw()
            return True

        if name == "alt_backspace":
            _word_delims = "/_-.: "
            i = self._cursor
            while i > 0 and (self._buffer[i - 1].isspace() or self._buffer[i - 1] in _word_delims):
                i -= 1
            while i > 0 and not (
                self._buffer[i - 1].isspace() or self._buffer[i - 1] in _word_delims
            ):
                i -= 1
            if i < self._cursor:
                self._record_undo()
            self._buffer = self._buffer[:i] + self._buffer[self._cursor :]
            self._cursor = i
            self._menu_idx = None
            self._redraw()
            return True

        if name == "up":
            if "\n" in self._buffer:
                cur_line_start = self._buffer.rfind("\n", 0, self._cursor)
                if cur_line_start != -1:
                    col = self._cursor - (cur_line_start + 1)
                    prev_line_start = self._buffer.rfind("\n", 0, cur_line_start)
                    prev_start = 0 if prev_line_start == -1 else prev_line_start + 1
                    prev_len = cur_line_start - prev_start
                    self._cursor = prev_start + min(col, prev_len)
                    self._redraw()
                    return True
            # Pop last queued user message back into composer when buffer is empty!
            if not self._buffer and self.store.queued_inputs:
                popped_text = self._pop_last_user_queued_text()
                if popped_text is not None:
                    self._buffer = self._file_aliases.compact(popped_text)
                    self._cursor = len(self._buffer)
                    self._redraw()
                    return True
            if self._history:
                if self._history_idx is None:
                    self._history_draft = self._buffer
                    self._aliases_before_history = self._file_aliases.clone()
                    self._history_idx = len(self._history) - 1
                elif self._history_idx > 0:
                    self._history_idx -= 1
                self._file_aliases.clear()
                self._buffer = self._file_aliases.compact(self._history[self._history_idx])
                self._cursor = len(self._buffer)
                self._redraw()
            return True

        if name == "down":
            if "\n" in self._buffer:
                cur_line_end = self._buffer.find("\n", self._cursor)
                if cur_line_end != -1:
                    cur_line_start = self._buffer.rfind("\n", 0, self._cursor)
                    col = self._cursor - (0 if cur_line_start == -1 else cur_line_start + 1)
                    next_start = cur_line_end + 1
                    next_end = self._buffer.find("\n", next_start)
                    if next_end == -1:
                        next_end = len(self._buffer)
                    self._cursor = next_start + min(col, next_end - next_start)
                    self._redraw()
                    return True
            if self._history_idx is not None:
                if self._history_idx + 1 < len(self._history):
                    self._history_idx += 1
                    self._file_aliases.clear()
                    self._buffer = self._file_aliases.compact(self._history[self._history_idx])
                else:
                    self._history_idx = None
                    self._file_aliases.restore(self._aliases_before_history)
                    self._buffer = self._history_draft
                self._cursor = len(self._buffer)
                self._redraw()
            return True

        return False

    async def _handle_shortcut_key(self, name: str) -> bool:
        if name == "ctrl_e":
            await self._handle_external_editor()
            return True

        if name == "ctrl_p":
            self._handle_open_find_file()
            return True

        if name == "ctrl_r":
            self._handle_open_history_search()
            return True

        if name == "alt_q":
            self._handle_open_queue_sheet()
            return True

        if name == "alt_r":
            if not self._tty_hung_up:
                with suppress(Exception):
                    self.renderer.clear_tail()
            self._redraw(force=True)
            return True

        if name == "shift_tab":
            if not self._buffer.strip():
                self._invoke_cycle_shortcut(self._on_cycle_service_tier)
            return True

        if name == "ctrl_t":
            self._multiline_mode = not self._multiline_mode
            self.renderer.set_multiline(self._multiline_mode)
            mode_label = "multiline (Ctrl+J submits)" if self._multiline_mode else "normal"
            self._flash_toast(f"input: {mode_label}")
            self._redraw()
            return True

        if name in ("ctrl_alt_v", "alt_v", "ctrl_v"):
            await self._handle_clipboard_image_paste()
            return True

        cycle_map: dict[str, Callable[[], str | None] | None] = {
            "f5": self._on_cycle_agent_mode,
            "f6": self._on_cycle_reasoning,
            "f7": self._on_cycle_verbosity,
            "f8": self._on_cycle_web_search,
            "f9": self._on_cycle_web_fetch,
        }
        if name in cycle_map:
            self._invoke_cycle_shortcut(cycle_map[name])
            return True

        if name == "f10":
            self._handle_clear_attachments()
            return True

        if name == "ctrl_y":
            self._handle_copy_latest()
            return True

        if name == "alt_y":
            self._handle_open_copy_picker()
            return True

        if name == "alt_t":
            self._handle_open_tool_staging()
            return True

        if name == "escape":
            if self._help_open:
                self._help_open = False
                self._redraw()
                return True
            if self._is_turn_running() and self._active_turn_task is not None:
                self._active_turn_task.cancel()
                self._flash_toast("interrupting…")
                self._redraw()
                return True
            return True

        if name == "f1":
            self._help_open = not self._help_open
            self._flash_toast(None)
            self._redraw()
            return True

        if name in ("f3", "shift_f3"):
            level = self.renderer.toggle_disclosure(reverse=name == "shift_f3")
            self.set_toast(view_mode_toast(level))
            return True

        if name == "ctrl_l":
            if not self._tty_hung_up:
                with suppress(Exception):
                    self.renderer.clear_tail()
            self._redraw(force=True)
            return True

        if name == "ctrl_o":
            if self._has_blocking_sheet:
                self._flash_toast("finish or Esc active prompt before Ctrl+O")
                self._redraw()
                return True
            if self._allow_mode_switch:
                self._handed_off_to_workbench = True
                detached = self._turn_owner.detach_for_handoff()
                if detached is not None:
                    self.handoff_turn_task = detached
                self._exit_reason = "switch_to_workbench"
                self._should_exit = True
                return True
            self._flash_toast("mode switch unavailable")
            self._redraw()
            return True

        if name == "ctrl_c":
            if self.cancel_active_turn():
                self._flash_toast("interrupting…")
                self._redraw()
                return True
            if self._buffer:
                self._buffer = ""
                self._cursor = 0
                self._menu_idx = None
                self._force_path_menu = False
                self._flash_toast("cleared")
                self._redraw()
                return True
            now = time.monotonic()
            if now - self._last_ctrl_c_at <= 2.0:
                self._exit_reason = "ctrl_c"
                self._should_exit = True
                return True
            self._last_ctrl_c_at = now
            self._flash_toast("press Ctrl+C again to exit")
            self._redraw()
            return True

        if name == "ctrl_d":
            if not self._buffer and not self._is_turn_running():
                self._exit_reason = "ctrl_d"
                self._should_exit = True
            return True

        return False

    async def handle_event(self, event: InputEvent) -> None:
        """Process one decoded ``InputEvent``."""
        if isinstance(event, KeyEvent) and self._handle_window_event(event):
            return

        # Reconcile any drifted PTY dimensions before handling user input (e.g. herdr viewer switch).
        self._reconcile_terminal_size(force_redraw=False)

        if self._handle_hc_paste_event(event):
            self._flush_dirty_after_event()
            return

        if self._active_sheet is not None:
            self._ctrl_x_pending = False
            if self._chord_matcher is not None and self._chord_matcher.is_pending:
                self._chord_matcher.cancel()
            consumed = self._active_sheet.handle_event(event)
            if (
                not consumed
                and self._active_sheet is not None
                and isinstance(event, KeyEvent)
                and event.name in ("ctrl_c", "escape")
            ):
                if event.name == "ctrl_c":
                    self._active_sheet.handle_event(KeyEvent("escape"))
                if self._active_sheet is not None:
                    self._active_sheet.finish(None)
            self._flush_dirty_after_event()
            return

        if not self._replaying_chord and await self._handle_ctrl_x_event(event):
            self._flush_dirty_after_event()
            return

        if self._chord_matcher is not None and not self._replaying_chord:
            chord_key: str | None = None
            if isinstance(event, KeyEvent):
                chord_key = event.name
            elif (
                isinstance(event, TextEvent)
                and self._chord_matcher.is_pending
                and len(event.text) == 1
                and event.text.isascii()
                and event.text.isprintable()
                and not event.text.isspace()
            ):
                chord_key = event.text.lower()

            if chord_key is None and self._chord_matcher.is_pending:
                miss = self._chord_matcher.force_flush()
                self._flash_toast(None)
                if miss is not None:
                    await self._replay_chord_events(miss.buffered_events)
                if self._active_sheet is not None:
                    self._active_sheet.handle_event(event)
                    self._flush_dirty_after_event()
                    return
            elif chord_key is not None:
                if chord_key == "escape" and self._chord_matcher.is_pending:
                    self._chord_matcher.cancel()
                    self._flash_toast(None)
                    self._redraw()
                    return
                step = self._chord_matcher.feed(chord_key, raw_event=event, now=time.monotonic())
                if isinstance(step, ChordPending):
                    self._flash_toast(
                        format_chord_pending(step, max_cols=max(32, self.renderer.cols - 4)),
                        duration=max(2.5, DEFAULT_CHORD_TIMEOUT_S + 0.5),
                    )
                    self._redraw()
                    return
                if isinstance(step, ChordHit):
                    self._flash_toast(None)
                    await self._dispatch_plugin_shortcut(step.binding)
                    self._flush_dirty_after_event()
                    return
                if isinstance(step, ChordMiss) and len(step.buffered_events) > 1:
                    self._flash_toast(None)
                    await self._replay_chord_events(step.buffered_events)
                    self._flush_dirty_after_event()
                    return

        if isinstance(event, KeyEvent):
            if event.name == "escape" and self._help_open:
                self._help_open = False
                self._redraw()
                return
            menu_candidates, _ = self._query_completions()
            if self._handle_completion_key(event.name, menu_candidates):
                if event.name != "escape":
                    self._focus_composer()
                self._flush_dirty_after_event()
                return

        if self._handle_inspector_event(event):
            self._flush_dirty_after_event()
            return

        if isinstance(event, PasteEvent):
            await self._handle_paste_event(event)
            self._flush_dirty_after_event()
            return

        if isinstance(event, TextEvent):
            self._last_composer_input_at = time.monotonic()
            self._handle_text_event(event)
            self._flush_dirty_after_event()
            return

        name = event.name
        prev_snapshot = (self._buffer, self._cursor)
        if self._handle_composer_key(name):
            if (
                (self._buffer, self._cursor) != prev_snapshot
                and (self._menu_dismissed_buf != self._buffer or self._force_path_menu)
                and herdr_reference(self._buffer[: self._cursor])
            ):
                self._schedule_async_completion_warmup()
            self._focus_composer()
            if self._buffer:
                self._last_composer_input_at = time.monotonic()
            self._flush_dirty_after_event()
            return

        await self._handle_shortcut_key(name)
        self._flush_dirty_after_event()

    async def _dispatch_ctrl_x_action(self, action_name: str) -> None:
        if action_name == "open_external_editor":
            await self._handle_external_editor()
        elif action_name == "find_file":
            self._handle_open_find_file()
        elif action_name == "copy_latest":
            self._handle_copy_latest()
        elif action_name == "open_copy_picker":
            self._handle_open_copy_picker()
        elif action_name == "stage_tools":
            self._handle_open_tool_staging()
        elif action_name == "open_queue_sheet":
            self._handle_open_queue_sheet()
        elif action_name == "paste_clipboard_image":
            await self._handle_clipboard_image_paste()
        elif action_name == "insert_model":
            asyncio.create_task(self._insert_model())
        elif action_name == "open_model_picker":
            if self._immediate_slash_handler is not None:
                asyncio.ensure_future(self._immediate_slash_handler("/models"))
            elif self._submit_turn is not None:
                self._start_turn("/models")
        elif action_name == "cycle_service_tier":
            self._invoke_cycle_shortcut(self._on_cycle_service_tier)
        elif action_name == "clear_attachments":
            self._handle_clear_attachments()
        elif action_name == "toggle_shortcuts":
            self._help_open = not self._help_open
            self._flash_toast(None)
            self._redraw()
        elif action_name == "toggle_disclosure":
            level = self.renderer.toggle_disclosure()
            self.set_toast(view_mode_toast(level))
        elif action_name == "toggle_inspector":
            self._handle_toggle_inspector()
        elif action_name == "cycle_agent":
            self._invoke_cycle_shortcut(self._on_cycle_agent_mode)
        elif action_name == "cycle_reasoning":
            self._invoke_cycle_shortcut(self._on_cycle_reasoning)
        elif action_name == "cycle_verbosity":
            self._invoke_cycle_shortcut(self._on_cycle_verbosity)
        elif action_name == "cycle_web_search":
            self._invoke_cycle_shortcut(self._on_cycle_web_search)
        elif action_name == "cycle_web_fetch":
            self._invoke_cycle_shortcut(self._on_cycle_web_fetch)

    async def _handle_ctrl_x_event(self, event: InputEvent) -> bool:
        if self._ctrl_x_pending:
            if isinstance(event, PasteEvent):
                self._ctrl_x_pending = False
                self._flash_toast(None)
                return False
            if isinstance(event, KeyEvent) and event.name in ("escape", "ctrl_g"):
                self._ctrl_x_pending = False
                self._flash_toast(None)
                self._redraw()
                return True
            second: str | None = None
            raw_disp = ""
            if isinstance(event, KeyEvent):
                raw_disp = event.name
                second = normalize_ctrl_x_second_key(event.name)
            elif isinstance(event, TextEvent) and len(event.text) == 1:
                raw_disp = event.text
                second = normalize_ctrl_x_second_key(event.text, event.text)
            self._ctrl_x_pending = False
            self._flash_toast(None)
            if second is not None:
                spec = lookup_ctrl_x_spec(second)
                if spec is not None:
                    await self._dispatch_ctrl_x_action(spec.action)
                    return True
                plugin_binding = lookup_ctrl_x_plugin_binding(self._plugin_keymap, second)
                if plugin_binding is not None:
                    await self._dispatch_plugin_shortcut(plugin_binding)
                    return True
            self._flash_toast(f"^x {second or raw_disp} undefined", duration=1.2)
            self._redraw()
            return True

        if isinstance(event, KeyEvent) and event.name == "ctrl_x":
            if self._chord_matcher is not None and self._chord_matcher.is_pending:
                self._chord_matcher.cancel()
            self._ctrl_x_pending = True
            strip = format_ctrl_x_strip(
                max_cols=max(32, self.renderer.cols - 4),
                plugin_items=extract_ctrl_x_plugin_items(self._plugin_keymap),
            )
            self._flash_toast(strip, duration=3600.0)
            self._redraw()
            return True
        return False

    async def _dispatch_plugin_shortcut(self, binding: PluginKeyBinding) -> None:
        """Dispatch a matched plugin shortcut without modifying the user's draft."""

        async def _spawn_immediate(cmd: str) -> None:
            handler = self._immediate_slash_handler
            if handler is not None:
                asyncio.ensure_future(handler(cmd))

        async def _run_idle(cmd: str) -> None:
            if self._submit_turn is not None:
                self._start_turn(cmd)
            elif self._immediate_slash_handler is not None:
                asyncio.ensure_future(self._immediate_slash_handler(cmd))

        await dispatch_plugin_shortcut(
            binding,
            is_turn_running=self._is_turn_running(),
            on_plugin_shortcut=self._on_plugin_shortcut,
            run_immediate_slash=_spawn_immediate if self._immediate_slash_handler else None,
            enqueue_command=lambda cmd: self._enqueue_input(cmd, source="user", sender=None),
            notify_toast=self._flash_toast,
            run_idle_command=_run_idle,
        )
        self._redraw()

    async def _dispatch_input_events(self, events: Sequence[InputEvent]) -> None:
        if not events:
            return
        self._input_chunk_depth += 1
        try:
            for ev in events:
                await self.handle_event(ev)
                if self._should_exit:
                    break
        finally:
            self._input_chunk_depth -= 1
            if self._input_chunk_depth == 0:
                force_repaint = self._pending_chunk_force_repaint
                should_draw = self._pending_chunk_redraw or self._frame_scheduler.is_dirty
                self._pending_chunk_redraw = False
                self._pending_chunk_force_repaint = False
                if should_draw and not self._should_exit:
                    self._redraw(force=force_repaint)

    async def _dispatch_input_chunk(self, chunk: bytes) -> None:
        await self._dispatch_input_events(self._parser.feed(chunk))

    async def _replay_chord_events(self, buffered_events: tuple[Any, ...]) -> None:
        self._replaying_chord = True
        self._input_chunk_depth += 1
        try:
            for ev in buffered_events:
                if self._active_sheet is not None:
                    break
                if isinstance(ev, (KeyEvent, TextEvent, PasteEvent)):
                    await self.handle_event(ev)
        finally:
            self._replaying_chord = False
            self._input_chunk_depth -= 1
            if self._input_chunk_depth == 0:
                force_repaint = self._pending_chunk_force_repaint
                should_draw = self._pending_chunk_redraw or self._frame_scheduler.is_dirty
                self._pending_chunk_redraw = False
                self._pending_chunk_force_repaint = False
                if should_draw and not self._should_exit:
                    self._redraw(force=force_repaint)

    async def _flush_expired_chord(self) -> None:
        flushed = await flush_expired_chord(
            self._chord_matcher,
            clear_toast=lambda: self._flash_toast(None),
            can_replay=lambda: self._active_sheet is None,
            replay_events=self._replay_chord_events,
        )
        if flushed:
            self._redraw()

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    async def run(self) -> str | None:
        """Run the interactive primary-screen stream session until exit, mode switch, or EOF."""
        loop = asyncio.get_running_loop()
        self._loop = loop
        self._running = True
        self._stopping = False
        self._should_exit = False
        self._exit_reason = None

        self._unsubscribe_store = self.store.subscribe(self._on_store_changed)

        try:
            self._enter_raw_mode(loop)
            # A reused renderer may still have the other viewer's dimensions.
            # Size it before committing any scrollback, without a premature redraw.
            if (live := self._query_live_tty_size()) is not None:
                self.renderer.set_viewport(live.columns, live.lines)
            self._render_idle_prompt()
            self._turn_owner.drain_if_idle()
            while not self._should_exit:
                try:
                    # 10 Hz tick cadence (0.10s), or 0.03s when flushing a pending bare ESC.
                    has_pending_esc = bool(self._parser._buf and not self._parser._in_paste)
                    wait_timeout = 0.03 if has_pending_esc else 0.10
                    chunk = await asyncio.wait_for(self._input_queue.get(), timeout=wait_timeout)
                except TimeoutError:
                    if self._suspended_for_overlay:
                        continue
                    # Flush any pending bare ESC and re-render spinner / expire toast.
                    await self._dispatch_input_events(self._parser.flush_pending_escape())
                    await self._flush_expired_chord()
                    toast_expired = (
                        self._toast_expires_at > 0.0 and time.monotonic() >= self._toast_expires_at
                    )
                    if not self._suspended_for_overlay:
                        if toast_expired:
                            self._redraw()
                        elif self._frame_scheduler.is_dirty:
                            self._frame_scheduler.flush_if_dirty()
                        elif self._is_turn_running() or self.store.world.phase != "idle":
                            self._redraw(force=False)
                    continue

                if chunk is None:
                    # EOF or hangup on stdin: dismiss any open sheet/elicitation.
                    for host, _kind in list(self._sheet_stack):
                        host.finish(None)
                    self._sheet_stack.clear()
                    if self._tty_hung_up:
                        if self._active_turn_task is not None and not self._active_turn_task.done():
                            self._active_turn_task.cancel()
                        break
                    while self._is_turn_running() and self._active_turn_task is not None:
                        try:
                            await self._active_turn_task
                        except (asyncio.CancelledError, Exception):
                            pass
                        await asyncio.sleep(0)
                    if self._exit_reason is None:
                        self._exit_reason = "ctrl_d"
                    break

                if not self._should_exit and not self._suspended_for_overlay:
                    await self._dispatch_input_chunk(chunk)
        finally:
            self._stopping = True
            self._running = False
            self._frame_scheduler.close()
            if self._unsubscribe_store is not None:
                self._unsubscribe_store()
                self._unsubscribe_store = None
            self._host_services.cancel_background_tasks()
            if self._active_turn_task is not None and not self._active_turn_task.done():
                self._active_turn_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await self._active_turn_task
            if not self._tty_hung_up:
                with suppress(Exception):
                    self.renderer.clear_tail()
            elif self._output_stream is sys.stdout:
                with suppress(Exception):
                    sys.stdout = io.StringIO()
            if self._exit_reason == "switch_to_workbench":
                with suppress(Exception):
                    self._write_raw("\r\x1b[J")
            self._leave_raw_mode(loop)
        return self._exit_reason
