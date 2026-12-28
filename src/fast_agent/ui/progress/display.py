"""Rich-based progress display for MCP Agent."""

import json
import math
import os
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager, suppress
from copy import copy
from itertools import groupby
from pathlib import Path
from threading import RLock, Timer
from typing import Any

from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.control import Control
from rich.live_render import LiveRender
from rich.markup import escape as escape_markup
from rich.progress import Progress, ProgressColumn, Task, TaskID, TextColumn
from rich.segment import Segment
from rich.spinner import SPINNERS, Spinner
from rich.style import Style
from rich.table import Column
from rich.text import Text

from fast_agent.event_progress import ProgressAction, ProgressEvent
from fast_agent.tools.invocation_context import outer_tool_call_id
from fast_agent.tools.tool_sources import ACP_TERMINAL_TOOL_SOURCE
from fast_agent.ui.agent_identity import is_default_agent_name
from fast_agent.ui.console import console as default_console
from fast_agent.ui.console import ensure_blocking_console
from fast_agent.ui.display_suppression import interactive_display_mode
from fast_agent.ui.progress.process_poll import (
    ProcessMonitorStats,
    format_process_poll_countdown_track,
    render_compact_process_monitor_stats,
    render_process_monitor_stats,
)
from fast_agent.ui.progress.subagent_table import render_subagent_table
from fast_agent.ui.prompt.turn_input import (
    active_turn_input_snapshot,
    add_turn_input_listener,
    queued_input_count,
)
from fast_agent.ui.prompt.turn_input_dock import render_turn_input_dock
from fast_agent.ui.startup_screen import startup_screen, startup_screen_pending
from fast_agent.ui.tool_call_ids import format_tool_call_id
from fast_agent.utils.count_display import format_count
from fast_agent.utils.text import collapse_whitespace
from fast_agent.utils.time import format_process_elapsed
from fast_agent.utils.tool_names import (
    EXECUTE_TOOL_NAME,
    POLL_PROCESS_TOOL_NAME,
    matches_tool_name,
)

# Braille pulses moving through a 3-cell track.
PROGRESS_SPINNER_NAME = "braille_dense"
_BRAILLE_DENSE = {
    "interval": 110,
    "frames": [
        "   ",
        "⡇  ",
        "⣿  ",
        "⢸⡇ ",
        " ⣿ ",
        " ⢸⡇",
        "  ⣿",
        "  ⢸",
        "   ",
    ],
}

# A two-dot ribbon sampled from sine across a 3-cell (6×4 dot) braille canvas.
# Decreasing phase produces a continuous right-moving wave with no blank frames.
SUBAGENT_SPINNER_NAME = "braille_sine"
_BRAILLE_SINE = {
    "interval": 100,
    "frames": [
        "⡼⢷⣤",
        "⡼⢻⣤",
        "⣰⠻⣆",
        "⣠⠟⣧",
        "⣀⡞⢷",
        "⣤⡼⢻",
        "⣤⡴⠻",
        "⢶⣰⠻",
        "⢻⣤⠟",
        "⠻⣆⡞",
        "⠛⣧⡼",
        "⠞⢷⣰",
    ],
}

_COMPACTING_FRAME_SECONDS = 0.18
_PROCESS_POLL_BLINK_FRAME_SECONDS = 0.5
# Match the streaming dot cursor (STREAM_CURSOR_*) so silent live phases
# (e.g. dock-only shell execution) still signal activity at the same 1 Hz pulse.
_IDLE_CURSOR_GLYPH = "●"
_IDLE_CURSOR_HALF_CYCLE_SECONDS = 0.5
_IDLE_CURSOR_STYLE = Style(color="bright_green", bold=True, dim=False)
_COMPACTING_FRAMES = (
    "⣿⣿⣿",
    "⣶⣶⣶",
    "⣤⣤⣤",
    "⣀⣀⣀",
    "   ",
)
_DESCRIPTION_MIN_WIDTH = 17
_TARGET_MIN_WIDTH = 9
_TARGET_MAX_WIDTH = 16
_PROCESS_COMMAND_MAX_WIDTH = 48
_PROCESS_COMMAND_MIN_CONSOLE_WIDTH = 98
_PROCESS_STATS_ELAPSED_MIN_CONSOLE_WIDTH = 60
_PROCESS_STATS_SIZE_MIN_CONSOLE_WIDTH = 70
_PROCESS_STATS_FULL_MIN_CONSOLE_WIDTH = 84
_DETAIL_SEPARATOR_WIDTH = 3
_DETAILS_MIN_WIDTH = 0


def _strip_trailing_spaces(line: list[Segment]) -> list[Segment]:
    """Strip trailing unstyled/non-background spaces so rows do not wrap on resize."""
    end = len(line)
    while end > 0:
        seg = line[end - 1]
        if seg.control is not None:
            break
        style = seg.style
        if style is not None and (style.bgcolor is not None or style.reverse):
            break
        trimmed = seg.text.rstrip(" ")
        if trimmed == seg.text:
            break
        if trimmed:
            return [*line[: end - 1], Segment(trimmed, style)]
        end -= 1
    return line[:end]


class _TrimRightPadding:
    """Wrap a Rich renderable and strip trailing right-edge spaces from each line."""

    def __init__(self, renderable: RenderableType) -> None:
        self._renderable = renderable

    def __rich_console__(
        self,
        console: Console,
        options: ConsoleOptions,
    ) -> RenderResult:
        lines = console.render_lines(self._renderable, options, pad=False)
        new_line = Segment.line()
        for line in lines:
            yield from _strip_trailing_spaces(line)
            yield new_line


class _ResizeAwareLiveRender(LiveRender):
    """LiveRender that rewinds the reflowed physical height after a terminal shrink."""

    def __init__(self, *args: Any, console: Console, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._console = console
        self._line_lengths: list[int] = []
        self._rendered_width: int | None = None

    def position_cursor(self) -> Control:
        if self._shape is not None and self._line_lengths and self._rendered_width is not None:
            current_width = self._console.size.width
            if 0 < current_width < self._rendered_width:
                reflowed_height = sum(
                    max(1, math.ceil(length / current_width)) for length in self._line_lengths
                )
                max_visible = self._console.size.height
                if max_visible > 0:
                    reflowed_height = min(reflowed_height, max_visible)
                self._shape = (self._shape[0], max(self._shape[1], reflowed_height))
        return super().position_cursor()

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        line_lengths: list[int] = []
        current_length = 0
        for segment in super().__rich_console__(console, options):
            if isinstance(segment, Segment):
                if segment.text == "\n" and segment.control is None:
                    line_lengths.append(current_length)
                    current_length = 0
                elif segment.control is None:
                    current_length += segment.cell_length
            yield segment
        line_lengths.append(current_length)
        self._line_lengths = line_lengths
        self._rendered_width = console.size.width


def _fold_ptc_progress_rows(tasks: Iterable[Task]) -> Iterable[Task]:
    """Keep child lifecycles separate, but draw at most one live row per sandbox call."""
    groups: dict[tuple[str, str], list[Task]] = {}
    rows: list[Task | list[Task]] = []
    for task in tasks:
        key = task.fields.get("ptc_progress_group")
        if key is None:
            rows.append(task)
            continue
        if key not in groups:
            groups[key] = []
            rows.append(groups[key])
        groups[key].append(task)

    for row in rows:
        if isinstance(row, Task):
            yield row
        elif len(row) == 1:
            # Preserve server-reported progress when there is only one child.
            yield row[0]
        else:
            aggregate = copy(row[0])
            aggregate.description = "[magenta]▎[dim]◀[/dim] PTC tools".ljust(28)
            aggregate.finished_time = None
            aggregate.fields = {
                "target": row[0].fields["target"],
                "details": f"{format_count(len(row), 'nested call')} running",
            }
            yield aggregate


class _MonitoringProgress(Progress):
    """Render subagents as a compact table while retaining normal progress rows."""

    def __init__(
        self,
        *columns: str | ProgressColumn,
        subagent_spinner: Spinner,
        **kwargs: Any,
    ) -> None:
        self._subagent_spinner = subagent_spinner
        self.dock_active = False
        super().__init__(*columns, **kwargs)
        self.live._live_render = _ResizeAwareLiveRender(
            self.live.get_renderable(),
            console=self.console,
            vertical_overflow=self.live.vertical_overflow,
        )

    def get_renderables(self) -> Iterable[RenderableType]:
        tasks = list(self.tasks)
        subagents = [
            task for task in tasks if task.visible and bool(task.fields.get("is_subagent_monitor"))
        ]
        generic = [
            task
            for task in tasks
            if task.visible and not bool(task.fields.get("is_subagent_monitor"))
        ]
        if subagents:
            spinner_frame = self._subagent_spinner.render(self.get_time())
            yield _TrimRightPadding(
                render_subagent_table(
                    subagents,
                    tasks,
                    console_width=self.console.width,
                    spinner_frame=(
                        spinner_frame
                        if isinstance(spinner_frame, Text)
                        else Text(str(spinner_frame))
                    ),
                )
            )
        if generic:
            for _, tasks in groupby(
                _fold_ptc_progress_rows(generic),
                key=lambda task: bool(task.fields.get("is_process_poll")),
            ):
                yield _TrimRightPadding(self.make_tasks_table(tasks))
        elif not subagents:
            yield _TrimRightPadding(self.make_tasks_table(()))
        # Pausing clears dock_active and hides every task before stopping, so
        # the final stopped frame never leaves transient UI in scrollback.
        dock_snapshot = active_turn_input_snapshot() if self.dock_active else None
        if dock_snapshot is not None:
            if not subagents and not generic:
                yield self._render_idle_activity_cursor()
            yield render_turn_input_dock(
                dock_snapshot,
                width=self.console.width,
                terminal_height=self.console.size.height,
            ).renderable
        elif (subagents or generic) and (queued := queued_input_count()):
            yield Text(f"⧗ {queued} queued", style="yellow")

    def _render_idle_activity_cursor(self) -> Text:
        visible = int(max(self.get_time(), 0.0) / _IDLE_CURSOR_HALF_CYCLE_SECONDS) % 2 == 0
        if visible:
            return Text(_IDLE_CURSOR_GLYPH, style=_IDLE_CURSOR_STYLE, no_wrap=True)
        return Text(" ", no_wrap=True)


def _ensure_spinners() -> None:
    SPINNERS.setdefault(PROGRESS_SPINNER_NAME, _BRAILLE_DENSE)
    SPINNERS.setdefault(SUBAGENT_SPINNER_NAME, _BRAILLE_SINE)


def _format_compacting_track(elapsed_seconds: float) -> str:
    frame = int(max(elapsed_seconds, 0.0) / _COMPACTING_FRAME_SECONDS)
    return _COMPACTING_FRAMES[frame % len(_COMPACTING_FRAMES)]


def _process_poll_blink_next(elapsed_seconds: float) -> bool:
    frame = int(max(elapsed_seconds, 0.0) / _PROCESS_POLL_BLINK_FRAME_SECONDS)
    return frame % 2 == 1


_ACTION_DESCRIPTION_ICONS = {
    ProgressAction.UPLOADING: "▲",
    ProgressAction.SENDING: "▶",
    ProgressAction.CALLING_TOOL: "◀",
    ProgressAction.READING_RESOURCE: "◀",
    ProgressAction.RESOURCE_READ: "✓",
    ProgressAction.TOOL_PROGRESS: "▶",
}
_ACTION_STYLES = {
    ProgressAction.STARTING: "bold yellow",
    ProgressAction.CONNECTING: "bold yellow",
    ProgressAction.LOADED: "dim green",
    ProgressAction.INITIALIZED: "dim green",
    ProgressAction.UPLOADING: "blue",
    ProgressAction.SENDING: "blue",
    ProgressAction.STREAMING: "green",  # Assistant Colour
    ProgressAction.THINKING: "yellow",  # Assistant Colour
    ProgressAction.COMPACTING: "cyan",
    ProgressAction.COMPACTING_IN_REQUEST: "cyan",
    ProgressAction.COMPACTING_CHECKPOINT: "cyan",
    ProgressAction.WARMING_CACHE: "cyan",
    ProgressAction.ROUTING: "blue",
    ProgressAction.PLANNING: "blue",
    ProgressAction.MONITORING: "blue",
    ProgressAction.RUNNING: "bold green",
    ProgressAction.READY: "dim green",
    ProgressAction.CALLING_TOOL: "magenta",
    ProgressAction.READING_RESOURCE: "magenta",
    ProgressAction.RESOURCE_READ: "dim green",
    ProgressAction.TOOL_PROGRESS: "magenta",
    ProgressAction.FINISHED: "black on green",
    ProgressAction.SHUTDOWN: "black on red",
    ProgressAction.AGGREGATOR_INITIALIZED: "bold green",
    ProgressAction.FATAL_ERROR: "black on red",
}


class SpinnerDescriptionColumn(ProgressColumn):
    """Render the task description with an inline spinner (no column padding gap)."""

    def __init__(
        self,
        *,
        spinner_name: str = "dots",
        spinner_style: str | None = "progress.spinner",
        speed: float = 1.0,
        finished_text: str = " ",
        description_style: str = "progress.description",
        markup: bool = True,
        table_column: Column | None = None,
    ) -> None:
        self.spinner = Spinner(spinner_name, style=spinner_style, speed=speed)
        self.finished_text = Text.from_markup(finished_text)
        self.description_style = description_style
        self.markup = markup
        super().__init__(table_column=table_column or Column(no_wrap=True))

    def render(self, task: "Task") -> Text:
        if self.markup:
            description_text = Text.from_markup(
                task.description,
                style=self.description_style,
            )
        else:
            description_text = Text(task.description, style=self.description_style)

        if task.finished:
            spinner_text = self.finished_text
        else:
            spinner_text = self._render_activity_glyph(task)

        # Glyph trails the padded label (historical layout). Narrow terminals may
        # clip it; countdown still reads from colour/shape when visible.
        return Text.assemble(description_text, spinner_text)

    def _render_activity_glyph(self, task: "Task") -> Text:
        """Pulse spinner, pause glyph when awaiting task input, or braille track for process poll."""
        if bool(task.fields.get("is_task_input")):
            return Text("⏸", style="bright_yellow bold")

        if bool(task.fields.get("is_compacting")):
            return Text(_format_compacting_track(task.elapsed or 0.0), style="cyan")

        if bool(task.fields.get("is_process_poll")):
            wait_seconds = task.fields.get("process_wait_seconds")
            elapsed_seconds = task.elapsed or 0.0
            countdown = format_process_poll_countdown_track(
                wait_seconds=wait_seconds if type(wait_seconds) is int else None,
                elapsed_seconds=elapsed_seconds,
                blink_next=_process_poll_blink_next(elapsed_seconds),
            )
            if countdown is not None:
                return Text(countdown, style="magenta")

        rendered = self.spinner.render(task.get_time())
        return rendered if isinstance(rendered, Text) else Text(str(rendered))


class DynamicDetailsColumn(ProgressColumn):
    """Render optional process elapsed time without emitting timer events."""

    def __init__(
        self,
        *,
        console: Console | None = None,
        style: str = "dim white",
        table_column: Column | None = None,
    ) -> None:
        self.console = console
        self.style = style
        super().__init__(table_column=table_column)

    def render(self, task: "Task") -> Text:
        details = str(task.fields.get("details") or "").strip()
        is_process_poll = bool(task.fields.get("is_process_poll"))
        parts: list[str | Text] = []
        if details:
            parts.append(details)
        elapsed_base = task.fields.get("process_elapsed_seconds")
        if is_process_poll:
            local_tick = self._local_tick_seconds(task, "process_snapshot_task_elapsed")
            elapsed = self._numeric_field(elapsed_base)
            stdout_age = self._numeric_field(task.fields.get("process_seconds_since_last_stdout"))
            stderr_age = self._numeric_field(task.fields.get("process_seconds_since_last_stderr"))
            stats = ProcessMonitorStats(
                elapsed_seconds=elapsed + local_tick if elapsed is not None else None,
                stdout_age_seconds=stdout_age + local_tick if stdout_age is not None else None,
                stderr_age_seconds=stderr_age + local_tick if stderr_age is not None else None,
                stdout_bytes=self._integer_field(task.fields.get("process_stdout_bytes")),
                stderr_bytes=self._integer_field(task.fields.get("process_stderr_bytes")),
                total_output_bytes=self._integer_field(
                    task.fields.get("process_total_output_bytes")
                ),
            )
            console_width = self.console.width if self.console is not None else None
            if console_width is not None and console_width < _PROCESS_STATS_FULL_MIN_CONSOLE_WIDTH:
                parts.append(
                    render_compact_process_monitor_stats(
                        stats,
                        include_elapsed=(console_width >= _PROCESS_STATS_ELAPSED_MIN_CONSOLE_WIDTH),
                        include_size=console_width >= _PROCESS_STATS_SIZE_MIN_CONSOLE_WIDTH,
                    )
                )
            else:
                parts.append(render_process_monitor_stats(stats))
        elif (elapsed := self._numeric_field(elapsed_base)) is not None:
            local_tick = self._local_tick_seconds(task, "process_snapshot_task_elapsed")
            parts.append(format_process_elapsed(elapsed + local_tick))
        elif (elapsed := self._numeric_field(task.fields.get("elapsed_seconds"))) is not None:
            local_tick = self._local_tick_seconds(task, "elapsed_snapshot_task_elapsed")
            parts.append(format_process_elapsed(elapsed + local_tick))
        command = task.fields.get("process_command")
        show_command = (
            self.console is None or self.console.width >= _PROCESS_COMMAND_MIN_CONSOLE_WIDTH
        )
        line = self._join_detail_parts(parts)
        if show_command and isinstance(command, str) and command:
            command_preview = Text(collapse_whitespace(command), style=self.style)
            command_preview.truncate(
                self._command_preview_width(task, detail_width=line.cell_len),
                overflow="ellipsis",
            )
            if command_preview:
                line.append(" · ", style=self.style)
                line.append_text(command_preview)
        return line

    def _command_preview_width(self, task: Task, *, detail_width: int) -> int:
        if self.console is None:
            return _PROCESS_COMMAND_MAX_WIDTH
        target_width = min(
            max(Text(str(task.fields.get("target") or "")).cell_len, _TARGET_MIN_WIDTH),
            _TARGET_MAX_WIDTH,
        )
        available = (
            self.console.width
            - _DESCRIPTION_MIN_WIDTH
            - target_width
            - 2
            - detail_width
            - _DETAIL_SEPARATOR_WIDTH
        )
        return min(max(available, 0), _PROCESS_COMMAND_MAX_WIDTH)

    @staticmethod
    def _numeric_field(value: object) -> float | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None

    @staticmethod
    def _integer_field(value: object) -> int | None:
        if type(value) is int and value >= 0:
            return value
        return None

    @staticmethod
    def _local_tick_seconds(task: "Task", snapshot_field: str) -> float:
        """Seconds since the latest elapsed field snapshot was applied."""
        task_elapsed = task.elapsed or 0.0
        snapshot = task.fields.get(snapshot_field)
        if isinstance(snapshot, (int, float)) and not isinstance(snapshot, bool):
            return max(task_elapsed - float(snapshot), 0.0)
        return task_elapsed

    def _join_detail_parts(self, parts: list[str | Text]) -> Text:
        line = Text(style=self.style)
        first = True
        for part in parts:
            if not part:
                continue
            if not first:
                line.append(" · ", style=self.style)
            first = False
            if isinstance(part, Text):
                line.append_text(part)
            else:
                line.append(part, style=self.style)
        return line


class RichProgressDisplay:
    """Rich-based display for progress events."""

    def __init__(
        self,
        console: Console | None = None,
        *,
        default_agent_name: str | None = None,
    ) -> None:
        """Initialize the progress display."""
        self.console = console or default_console
        self.default_agent_name = default_agent_name
        self._lock = RLock()
        self._observers: list[Callable[[ProgressEvent], None]] = []
        self._taskmap: dict[str, TaskID] = {}
        self._task_kind: dict[str, str] = {}
        self._folded_agent_progress: set[str] = set()
        self._subagent_row_by_agent: dict[str, str] = {}
        _ensure_spinners()
        self._description_spinner = SpinnerDescriptionColumn(
            spinner_name=PROGRESS_SPINNER_NAME,
            table_column=Column(
                min_width=_DESCRIPTION_MIN_WIDTH,
                overflow="ellipsis",
                no_wrap=True,
            ),
        )
        self._subagent_spinner = Spinner(SUBAGENT_SPINNER_NAME, style="progress.spinner")
        self._progress = _MonitoringProgress(
            self._description_spinner,
            TextColumn(
                text_format="{task.fields[target]}",
                style="Blue",
                table_column=Column(
                    min_width=_TARGET_MIN_WIDTH,
                    max_width=_TARGET_MAX_WIDTH,
                    overflow="ellipsis",
                    no_wrap=True,
                ),
            ),
            DynamicDetailsColumn(
                console=self.console,
                style="dim white",
                table_column=Column(
                    ratio=1,
                    min_width=_DETAILS_MIN_WIDTH,
                    overflow="ellipsis",
                    no_wrap=True,
                ),
            ),
            subagent_spinner=self._subagent_spinner,
            console=self.console,
            transient=False,
        )
        self._paused = False
        self._modal_pause_depth = 0
        self._stopped = False
        self._deferred_resume_at: float | None = None
        self._unsubscribe_turn_input: Callable[[], None] | None = None
        trace_path_raw = os.getenv("FAST_AGENT_PROGRESS_DEBUG_TRACE", "").strip()
        self._trace_path: Path | None = (
            Path(trace_path_raw).expanduser() if trace_path_raw else None
        )

    def set_default_agent_name(self, default_agent_name: str | None) -> None:
        self.default_agent_name = default_agent_name

    def is_default_agent_name(self, agent_name: str | None) -> bool:
        return is_default_agent_name(
            agent_name,
            default_agent_name=self.default_agent_name,
        )

    def _live_started(self) -> bool:
        """Return whether Rich's Live renderer has been started."""
        return bool(getattr(self._progress.live, "is_started", False))

    def _ensure_turn_input_listener_locked(self) -> None:
        if self._unsubscribe_turn_input is None:
            self._unsubscribe_turn_input = add_turn_input_listener(self._refresh_for_turn_input)

    def _refresh_for_turn_input(self) -> None:
        with self._lock:
            if (
                not self._stopped
                and self._paused
                and self._deferred_resume_at is not None
                and active_turn_input_snapshot() is not None
            ):
                self._flush_deferred_resume_locked(force=False)
            if (
                self._stopped
                or (self._paused and not self._progress.dock_active)
                or not self._live_started()
            ):
                return
            if getattr(self._progress.live, "_nested", False):
                return
            self._progress.refresh()

    @property
    def is_modal_paused(self) -> bool:
        """True while inside a non-dock ``paused()`` scope (e.g., a modal dialog owns the terminal)."""
        with self._lock:
            return self._modal_pause_depth > 0

    def print_transcript(self, output: Console, renderable: RenderableType) -> None:
        """Print above live progress without racing its cursor reset and redraw."""
        if output is not self.console:
            output.print(renderable)
            return
        # Rich captures the cursor reset in its render hook, then releases the Live
        # lock before Console renders and writes. Keep the refresh thread from
        # changing the frame's height in that gap.
        with self._lock, self._progress.live._lock:
            output.print(renderable)

    def start(self) -> None:
        """Keep the event listener, but don't paint a Rich dock over the picker."""
        screen = startup_screen.get()
        if screen is not None and startup_screen_pending():
            self.stop()
            if screen.workbench is None:
                screen.deferred_progress = self.start
            return
        with self._lock:
            ensure_blocking_console()
            self._stopped = False
            self._paused = False
            self._deferred_resume_at = None
            self._ensure_turn_input_listener_locked()
            self._progress.dock_active = True
            self._progress.start()
            self._trace("start")

    def stop(self) -> None:
        """Stop and clear the progress display permanently."""
        screen = startup_screen.get()
        if screen is not None and screen.deferred_progress == self.start:
            screen.deferred_progress = None
        with self._lock:
            ensure_blocking_console()
            # Mark as permanently stopped — resume() will be a no-op after this
            self._stopped = True
            self._paused = True
            self._deferred_resume_at = None
            self._progress.dock_active = False
            if self._unsubscribe_turn_input is not None:
                self._unsubscribe_turn_input()
                self._unsubscribe_turn_input = None
            # Hide all tasks before stopping (like pause does)
            for task in self._progress.tasks:
                task.visible = False
            if self._live_started():
                self._progress.stop()
            self._trace("stop")

    def _has_other_live_locked(self) -> bool:
        try:
            live_stack = getattr(self.console, "_live_stack", [])
        except Exception:
            live_stack = []
        return bool(live_stack and any(live is not self._progress.live for live in live_stack))

    def _enter_dock_only_pause_locked(self) -> None:
        self._deferred_resume_at = None
        ensure_blocking_console()
        self._paused = True
        for task in self._progress.tasks:
            task.visible = False
        self._ensure_turn_input_listener_locked()
        self._progress.dock_active = True
        if self._live_started():
            self._progress.refresh()
        else:
            if getattr(self._progress.live, "_nested", False):
                self._progress.live._nested = False
            self._progress.start()
        self._trace("pause.dock_only")

    def pause(
        self,
        *,
        cancel_deferred_on_noop: bool = False,
        keep_dock: bool = False,
    ) -> None:
        """Pause the progress display.

        When ``keep_dock`` is True and mid-turn input is active, hide progress
        rows while keeping the live inline turn-input dock visible so console
        output (such as live shell output) prints above the dock.
        """
        with self._lock:
            if self._stopped:
                if cancel_deferred_on_noop:
                    self._deferred_resume_at = None
                self._trace(
                    "pause.noop",
                    stopped=self._stopped,
                    paused=self._paused,
                    cancel_deferred_on_noop=cancel_deferred_on_noop,
                )
                return

            dock_only = (
                keep_dock
                and active_turn_input_snapshot() is not None
                and (
                    not self._paused
                    or self._deferred_resume_at is not None
                    or self._progress.dock_active
                )
                and not self._has_other_live_locked()
            )
            if dock_only:
                self._enter_dock_only_pause_locked()
                return

            if self._paused and not self._progress.dock_active:
                if cancel_deferred_on_noop:
                    self._deferred_resume_at = None
                self._trace(
                    "pause.noop",
                    stopped=self._stopped,
                    paused=self._paused,
                    cancel_deferred_on_noop=cancel_deferred_on_noop,
                )
                return

            self._deferred_resume_at = None
            ensure_blocking_console()
            self._paused = True
            self._progress.dock_active = False
            for task in self._progress.tasks:
                task.visible = False
            if self._live_started():
                self._progress.stop()
            self._trace("pause")

    def _resume_locked(self) -> None:
        """Resume live rendering while lock is held."""
        # Never resume after a permanent stop()
        if self._stopped or not self._paused:
            self._trace("resume_locked.noop", stopped=self._stopped, paused=self._paused)
            return
        if self._has_other_live_locked():
            # A concurrent Rich Live (for example, a streaming renderer that is
            # still unwinding after cancellation) temporarily blocks the shared
            # progress display from resuming. Keep an immediate deferred retry
            # armed so the next update() can re-attempt resume once the other
            # Live is gone instead of silently remaining paused for the turn.
            self._deferred_resume_at = time.monotonic()
            self._trace("resume_locked.blocked_nested_live")
            return
        ensure_blocking_console()
        if getattr(self._progress.live, "_nested", False):
            self._progress.live._nested = False
        for task in self._progress.tasks:
            task.visible = task.fields.get("process_owner_row") is None
        # Start the Live display before clearing the flag so that
        # update() never runs against an un-started Progress.
        self._ensure_turn_input_listener_locked()
        self._progress.dock_active = True
        if self._live_started():
            self._progress.refresh()
        else:
            self._progress.start()
        self._paused = False
        self._trace("resume_locked.applied")

    def resume(self, *, debounce_seconds: float = 0.0) -> None:
        """Resume the progress display."""
        with self._lock:
            if self._stopped or not self._paused:
                self._deferred_resume_at = None
                self._trace(
                    "resume.noop",
                    debounce_seconds=debounce_seconds,
                    stopped=self._stopped,
                    paused=self._paused,
                )
                return

            if debounce_seconds > 0:
                self._deferred_resume_at = time.monotonic() + debounce_seconds
                self._trace(
                    "resume.deferred",
                    debounce_seconds=debounce_seconds,
                    resume_at=self._deferred_resume_at,
                )
                return

            self._deferred_resume_at = None
            self._trace("resume.immediate")
            self._resume_locked()

    def _flush_deferred_resume_locked(self, *, force: bool = False) -> None:
        """Apply deferred resume request if debounce window has elapsed."""
        resume_at = self._deferred_resume_at
        if resume_at is None:
            return
        if not force and time.monotonic() < resume_at:
            self._trace("resume.deferred_pending", force=force, resume_at=resume_at)
            return
        self._deferred_resume_at = None
        self._trace("resume.deferred_flushed", force=force)
        self._resume_locked()

    def _trace(self, event: str, **fields: Any) -> None:
        """Write optional debug traces when FAST_AGENT_PROGRESS_DEBUG_TRACE is set."""
        if self._trace_path is None:
            return

        payload = {
            "ts": time.time(),
            "mono": time.monotonic(),
            "event": event,
            "paused": self._paused,
            "stopped": self._stopped,
            "deferred_resume_at": self._deferred_resume_at,
            **fields,
        }
        try:
            self._trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self._trace_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
        except Exception:
            # Never let diagnostics interfere with user-facing progress behavior.
            pass

    def clear_agent_tasks(self, agent_name: str | None) -> None:
        """Remove all progress rows for an agent, including correlated tool rows."""
        normalized_agent = (agent_name or "").strip()
        if not normalized_agent:
            return

        correlated_prefix = f"{normalized_agent}::"
        clone_prefix = f"{normalized_agent}["
        with self._lock:
            task_names = [
                task_name
                for task_name in list(self._taskmap)
                if task_name == normalized_agent
                or task_name.startswith(correlated_prefix)
                or task_name.startswith(clone_prefix)
            ]
            if not task_names:
                return

            for task_name in task_names:
                task_id = self._taskmap.get(task_name)
                if task_id is None:
                    continue
                self._drop_task(task_name, task_id)

            self._trace(
                "clear_agent_tasks",
                agent_name=normalized_agent,
                cleared=len(task_names),
            )

    def fold_agent_progress(self, agent_name: str) -> None:
        """Fold one agent's generic lifecycle rows into an external monitor row."""
        normalized_agent = agent_name.strip()
        if not normalized_agent:
            return
        with self._lock:
            self._folded_agent_progress.add(normalized_agent)
            self.clear_agent_tasks(normalized_agent)

    @contextmanager
    def paused(self, *, keep_dock: bool = False):
        """Context manager for temporarily pausing the display."""
        with self._lock:
            was_paused = self._paused
            was_dock_active = self._progress.dock_active
            had_pending_resume = self._deferred_resume_at is not None
        if not keep_dock:
            with self._lock:
                self._modal_pause_depth += 1
        self.pause(keep_dock=keep_dock)
        try:
            yield
        finally:
            if not keep_dock:
                with self._lock:
                    self._modal_pause_depth = max(0, self._modal_pause_depth - 1)
            if not was_paused or had_pending_resume:
                self.resume()
            elif was_dock_active and not keep_dock:
                with self._lock:
                    if (
                        not self._stopped
                        and active_turn_input_snapshot() is not None
                        and not self._has_other_live_locked()
                    ):
                        self._enter_dock_only_pause_locked()

    def _get_action_style(self, action: ProgressAction) -> str:
        """Map actions to appropriate styles."""
        return _ACTION_STYLES.get(action, "white")

    def _drop_task(self, task_name: str, task_id: TaskID) -> None:
        """Remove a task from visible progress tracking and internal maps."""
        task = next((item for item in self._progress.tasks if item.id == task_id), None)
        if task is not None and bool(task.fields.get("is_subagent_monitor")):
            self._release_owned_processes(
                task_name,
                promote=task.fields.get("subagent_status") not in {"cancelled", "failed"},
            )
        self._taskmap.pop(task_name, None)
        self._task_kind.pop(task_name, None)

        remove_task = getattr(self._progress, "remove_task", None)
        if callable(remove_task):
            try:
                remove_task(task_id)
                return
            except Exception:
                # Fall back to hiding when remove_task is unavailable/unsupported.
                pass

        for task in self._progress.tasks:
            if task.id == task_id:
                task.visible = False
                break

    def _release_owned_processes(self, owner_row: str, *, promote: bool) -> None:
        """Promote active monitors, or discard orphaned monitors after child failure."""
        self._subagent_row_by_agent = {
            agent_name: row_id
            for agent_name, row_id in self._subagent_row_by_agent.items()
            if row_id != owner_row
        }
        owned_tasks = [
            task
            for task in self._progress.tasks
            if task.fields.get("process_owner_row") == owner_row
        ]
        for task in owned_tasks:
            task_name = str(task.fields.get("task_name") or "")
            task_id = self._taskmap.get(task_name)
            if task.stop_time is not None:
                continue
            if not promote:
                if task_id is not None:
                    self._drop_task(task_name, task_id)
                continue
            task.fields["process_owner_row"] = None
            task.visible = not self._paused and not self._stopped

    @staticmethod
    def _is_internal_shell_tool(tool_name: str | None, server_name: str | None) -> bool:
        """Return True when event is for the built-in ACP shell tool."""
        if not tool_name or not server_name:
            return False
        return (
            matches_tool_name(tool_name, EXECUTE_TOOL_NAME)
            and server_name == ACP_TERMINAL_TOOL_SOURCE
        )

    @staticmethod
    def _short_correlation_id(correlation_id: str) -> str:
        """Return a concise correlation identifier for display."""
        return format_tool_call_id(correlation_id.strip()) or ""

    def _max_details_chars(self) -> int:
        """Estimate available width for the details column."""
        console_width = getattr(self.console, "width", 100)
        # Rough budget: action+spinner (~22), target (<=16), table/padding (~10).
        # Keep a sane lower bound so details remain informative.
        return max(24, int(console_width) - 48)

    @staticmethod
    def _truncate_text(value: str, max_chars: int) -> str:
        """Truncate with ellipsis when text exceeds max display chars."""
        if max_chars <= 0:
            return ""
        if len(value) <= max_chars:
            return value
        if max_chars == 1:
            return "…"
        return f"{value[: max_chars - 1]}…"

    def _count_correlated_tool_rows(self, agent_name: str) -> int:
        """Return number of active correlated tool rows for an agent."""
        prefix = f"{agent_name}::"
        return sum(
            1
            for task_name, task_kind in self._task_kind.items()
            if task_kind == "tool" and task_name.startswith(prefix)
        )

    def _format_correlated_details(
        self,
        *,
        details: str,
        correlation_id: str | None,
        force_show_id: bool,
    ) -> str:
        """Format details for correlated tool events with width-aware id handling."""
        if not correlation_id:
            return details

        correlation_marker = f"id: {self._short_correlation_id(correlation_id)}"
        if not force_show_id:
            budget = self._max_details_chars()
            if len(details) + 3 + len(correlation_marker) > budget:
                return self._truncate_text(details, budget)
            return f"{details} • {correlation_marker}" if details else correlation_marker

        budget = self._max_details_chars()
        # Reserve room for separator and id marker when id must be shown.
        message_budget = max(0, budget - (3 + len(correlation_marker)))
        details_part = self._truncate_text(details, message_budget)
        if details_part:
            return f"{details_part} • {correlation_marker}"
        return correlation_marker

    @staticmethod
    def _task_kind_for_event(event: ProgressEvent, *, is_correlated_tool_event: bool) -> str:
        """Classify the row kind for task lifecycle handling."""
        if is_correlated_tool_event:
            return "tool"
        if event.action in {ProgressAction.STREAMING, ProgressAction.THINKING}:
            return "stream"
        return "agent"

    def _task_name_for_event(
        self,
        event: ProgressEvent,
        *,
        is_correlated_tool_event: bool,
    ) -> str:
        if event.tool_event == "subagent_monitor" and event.instance_name:
            return event.instance_name
        task_name = event.agent_name or "default"
        if is_correlated_tool_event and event.correlation_id:
            return f"{task_name}::{event.correlation_id}"
        return task_name

    def _ptc_progress_group(self, event: ProgressEvent) -> tuple[str, str] | None:
        call_id = event.correlation_id
        if (
            not call_id
            or not event.server_name
            or event.action not in {ProgressAction.CALLING_TOOL, ProgressAction.TOOL_PROGRESS}
            or self._is_internal_shell_tool(event.tool_name, event.server_name)
            or self._is_process_poll_event(event)
        ):
            return None
        parent = outer_tool_call_id(call_id)
        return (event.agent_name or "default", parent) if parent != call_id else None

    def _task_id_for_event(self, event: ProgressEvent, task_name: str) -> TaskID:
        if task_name in self._taskmap:
            return self._taskmap[task_name]

        task_id = self._progress.add_task(
            "",
            total=None,
            visible=not self._paused,
            target=event.target or task_name,
            details=event.details or "",
            task_name=task_name,
            ptc_progress_group=self._ptc_progress_group(event),
        )
        self._taskmap[task_name] = task_id
        return task_id

    def _description_for_event(self, event: ProgressEvent) -> str:
        action_style = self._get_action_style(event.action)
        if event.action in (ProgressAction.STREAMING, ProgressAction.THINKING):
            tokens = event.streaming_tokens
            if tokens:
                formatted_tokens = f"▎[dim]◀[/dim] {escape_markup(tokens.strip())}".ljust(17 + 11)
                return f"[{action_style}]{formatted_tokens}"

        if event.action == ProgressAction.TOOL_PROGRESS and event.tool_event == "mcp_task":
            if self._is_mcp_task_awaiting_input(event):
                formatted_text = "▎[reverse] TASK INPUT [/reverse]".ljust(17 + 19)
                return f"[bright_yellow bold]{formatted_text}"
            tick = f" {int(event.progress)}" if event.progress is not None else ""
            formatted_text = f"▎[reverse] MCP TASK [/reverse]{tick}".ljust(17 + 19)
            return f"[{action_style}]{formatted_text}"

        icon = _ACTION_DESCRIPTION_ICONS.get(event.action, "•")
        label = (
            self._tool_progress_label(event)
            if event.action == ProgressAction.TOOL_PROGRESS
            else self._action_label(event)
        )
        if self._is_process_poll_event(event):
            return f"[{action_style}]▎[dim]{icon}[/dim] {label} "
        formatted_text = f"▎[dim]{icon}[/dim] {label}".ljust(17 + 11)
        return f"[{action_style}]{formatted_text}"

    @staticmethod
    def _is_mcp_task_awaiting_input(event: ProgressEvent) -> bool:
        if event.action != ProgressAction.TOOL_PROGRESS or event.tool_event != "mcp_task":
            return False
        details = event.details or ""
        return "awaiting browser input" in details or "input_required" in details

    @staticmethod
    def _is_process_poll_event(event: ProgressEvent) -> bool:
        return matches_tool_name(event.tool_name, POLL_PROCESS_TOOL_NAME) and event.action in {
            ProgressAction.CALLING_TOOL,
            ProgressAction.TOOL_PROGRESS,
        }

    @classmethod
    def _action_label(cls, event: ProgressEvent) -> str:
        if cls._is_process_poll_event(event):
            return "Monitoring"
        if event.action == ProgressAction.RUNNING:
            if event.tool_event == "subagent_monitor" and event.activity:
                return event.activity
            return "Running"
        return event.action.value.strip()

    @staticmethod
    def _tool_progress_label(event: ProgressEvent) -> str:
        if event.progress is None:
            return "Processing"
        if event.total is None:
            return str(int(event.progress))
        return f"{int(event.progress)}/{int(event.total)}"

    def _details_for_event(
        self,
        event: ProgressEvent,
        *,
        is_correlated_tool_event: bool,
    ) -> str:
        details_value = event.details or ""
        if not is_correlated_tool_event:
            return details_value
        if self._is_process_poll_event(event):
            if self.is_default_agent_name(event.agent_name):
                return ""
            return (event.process_id or details_value).strip()

        active_correlated = self._count_correlated_tool_rows(event.agent_name or "default")
        return self._format_correlated_details(
            details=details_value.strip(),
            correlation_id=event.correlation_id,
            force_show_id=active_correlated > 1,
        )

    def _update_kwargs_for_event(
        self,
        event: ProgressEvent,
        *,
        task_name: str,
        is_correlated_tool_event: bool,
    ) -> dict[str, Any]:
        is_process_poll = self._is_process_poll_event(event)
        target = event.target or task_name
        if is_process_poll and self.is_default_agent_name(event.agent_name):
            target = event.process_id or ""
        update_kwargs: dict[str, Any] = {
            "description": self._description_for_event(event),
            "target": target,
            "details": self._details_for_event(
                event,
                is_correlated_tool_event=is_correlated_tool_event,
            ),
            "task_name": task_name,
            "is_process_poll": is_process_poll,
            "is_task_input": self._is_mcp_task_awaiting_input(event),
            "is_subagent_monitor": event.tool_event == "subagent_monitor",
            "agent_name": event.agent_name,
            "is_compacting": event.action
            in (
                ProgressAction.COMPACTING,
                ProgressAction.COMPACTING_IN_REQUEST,
                ProgressAction.COMPACTING_CHECKPOINT,
            ),
        }
        if event.subagent_monitor is not None:
            update_kwargs["subagent_monitor"] = event.subagent_monitor
        if event.tool_event == "subagent_monitor" and event.action == ProgressAction.READY:
            update_kwargs["subagent_status"] = (event.details or "").strip().casefold()
        if is_process_poll:
            update_kwargs["process_owner_row"] = self._subagent_row_by_agent.get(
                event.agent_name or ""
            )
        if event.process_elapsed_seconds is not None:
            update_kwargs["process_elapsed_seconds"] = event.process_elapsed_seconds
        if event.elapsed_seconds is not None:
            update_kwargs["elapsed_seconds"] = event.elapsed_seconds
        if event.process_command is not None:
            update_kwargs["process_command"] = event.process_command
        if event.process_wait_seconds is not None:
            update_kwargs["process_wait_seconds"] = event.process_wait_seconds
        if event.process_has_observed_output is not None:
            update_kwargs["process_has_observed_output"] = event.process_has_observed_output
        if event.process_seconds_since_last_output is not None:
            update_kwargs["process_seconds_since_last_output"] = (
                event.process_seconds_since_last_output
            )
        if event.process_total_output_bytes is not None:
            update_kwargs["process_total_output_bytes"] = event.process_total_output_bytes
        if event.process_seconds_since_last_stdout is not None:
            update_kwargs["process_seconds_since_last_stdout"] = (
                event.process_seconds_since_last_stdout
            )
        if event.process_seconds_since_last_stderr is not None:
            update_kwargs["process_seconds_since_last_stderr"] = (
                event.process_seconds_since_last_stderr
            )
        if event.process_stdout_bytes is not None:
            update_kwargs["process_stdout_bytes"] = event.process_stdout_bytes
        if event.process_stderr_bytes is not None:
            update_kwargs["process_stderr_bytes"] = event.process_stderr_bytes
        if event.action == ProgressAction.TOOL_PROGRESS and event.progress is not None:
            self._add_tool_progress_update_kwargs(event, update_kwargs)
        return update_kwargs

    @staticmethod
    def _add_tool_progress_update_kwargs(
        event: ProgressEvent,
        update_kwargs: dict[str, Any],
    ) -> None:
        if event.total is not None:
            update_kwargs["completed"] = event.progress
            update_kwargs["total"] = event.total
            return

        # Reset to indeterminate in a single update call to avoid
        # an intermediate render of the cleared state.
        update_kwargs["completed"] = 0
        update_kwargs["total"] = None

    def _apply_post_update_lifecycle(
        self,
        event: ProgressEvent,
        *,
        task_name: str,
        task_id: TaskID,
        should_drop_tool_task: bool,
    ) -> None:
        if event.action in {
            ProgressAction.INITIALIZED,
            ProgressAction.READY,
            ProgressAction.LOADED,
            ProgressAction.RESOURCE_READ,
            ProgressAction.UPDATED,
        }:
            # Keep lifecycle transitions visible very briefly, then clear them.
            # This prevents idle/inactive agents from permanently cluttering the board.
            self._drop_task(task_name, task_id)
        elif event.action == ProgressAction.FINISHED:
            self._mark_finished_task(event, task_name=task_name, task_id=task_id)
        elif event.action == ProgressAction.FATAL_ERROR:
            self._mark_fatal_error_task(event, task_name=task_name, task_id=task_id)
        elif should_drop_tool_task:
            self._drop_task(task_name, task_id)
        elif event.action != ProgressAction.TOOL_PROGRESS and not self._is_process_poll_event(
            event
        ):
            # Process polls keep a stable start_time so the braille countdown
            # track can drain across refresh updates.
            self._progress.reset(task_id)

    def _finish_process_poll_task(
        self,
        task_name: str,
        task_id: TaskID,
        task: Task,
    ) -> None:
        """Show an empty countdown track briefly, then remove the poll row."""
        wait_seconds = task.fields.get("process_wait_seconds")
        if type(wait_seconds) is not int or wait_seconds <= 0:
            wait_seconds = 1
        # Freeze elapsed past the wait budget so the glyph stays blank.
        now = time.time()
        if task.start_time is not None:
            task.start_time = now - float(wait_seconds) - 0.05
        task.stop_time = now
        self._progress.update(
            task_id,
            is_process_poll=True,
            process_wait_seconds=wait_seconds,
            process_snapshot_task_elapsed=float(wait_seconds),
            description=task.description,
        )
        # Force one Live refresh so the empty track paints before teardown.
        if self._live_started() and not self._paused:
            self._progress.refresh()

        def _drop_later() -> None:
            with self._lock:
                if self._taskmap.get(task_name) != task_id:
                    return
                self._drop_task(task_name, task_id)

        timer = Timer(0.7, _drop_later)
        timer.daemon = True
        timer.start()

    def _mark_finished_task(
        self,
        event: ProgressEvent,
        *,
        task_name: str,
        task_id: TaskID,
    ) -> None:
        finished_task = next((task for task in self._progress.tasks if task.id == task_id), None)
        elapsed = finished_task.elapsed if finished_task is not None else None
        elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed if elapsed is not None else 0))
        self._progress.update(
            task_id,
            completed=100,
            total=100,
            target=event.target or task_name,
            details=f" / Elapsed Time {elapsed_str}",
            task_name=task_name,
        )

    def _mark_fatal_error_task(
        self,
        event: ProgressEvent,
        *,
        task_name: str,
        task_id: TaskID,
    ) -> None:
        self._progress.update(
            task_id,
            completed=100,
            total=100,
            target=event.target or task_name,
            details=f" / {event.details}",
            task_name=task_name,
        )
        # Keep fatal errors visible via command output/logging, but avoid
        # permanently pinning stale "Error" rows in the live progress board.
        self._drop_task(task_name, task_id)

    @contextmanager
    def observe(self, fn: Callable[[ProgressEvent], None]) -> Generator[None]:
        """Register a read-only observer invoked on every progress event, even when stopped."""
        self._observers.append(fn)
        try:
            yield
        finally:
            with suppress(ValueError):
                self._observers.remove(fn)

    def update(self, event: ProgressEvent) -> None:
        """Update the progress display with a new event."""
        for fn in tuple(self._observers):
            with suppress(Exception):
                fn(event)
        is_process_poll = self._is_process_poll_event(event)
        if (
            interactive_display_mode() == "monitor_only"
            and event.tool_event != "subagent_monitor"
            and not is_process_poll
        ):
            return
        with self._lock:
            if (
                event.agent_name in self._folded_agent_progress
                and event.tool_event != "subagent_monitor"
                and not is_process_poll
            ):
                return
            # Skip updates when display is stopped
            if self._stopped:
                self._trace("update.skipped_stopped", action=event.action.value)
                return

            self._flush_deferred_resume_locked(force=True)
            self._trace(
                "update",
                action=event.action.value,
                agent_name=event.agent_name,
                target=event.target,
            )

            self._apply_update_locked(event)

    def _apply_update_locked(self, event: ProgressEvent) -> None:
        """Apply an update while holding lock and with active display state."""
        if (
            event.action == ProgressAction.AGGREGATOR_INITIALIZED
            and not (event.details or "").strip()
        ):
            # "Running" without additional details is redundant noise because
            # active rows already imply the app is running.
            return

        is_correlated_tool_event = (
            event.action in {ProgressAction.CALLING_TOOL, ProgressAction.TOOL_PROGRESS}
            and event.correlation_id is not None
            and not self._is_internal_shell_tool(event.tool_name, event.server_name)
        )
        task_name = self._task_name_for_event(
            event,
            is_correlated_tool_event=is_correlated_tool_event,
        )
        if (
            event.tool_event == "subagent_monitor"
            and event.action == ProgressAction.RUNNING
            and event.agent_name
        ):
            self._subagent_row_by_agent[event.agent_name] = task_name
        should_drop_tool_task = is_correlated_tool_event and event.tool_terminal
        task_id = self._task_id_for_event(event, task_name)

        self._task_kind[task_name] = self._task_kind_for_event(
            event,
            is_correlated_tool_event=is_correlated_tool_event,
        )

        existing = next((item for item in self._progress.tasks if item.id == task_id), None)
        finishing_process_poll = (
            should_drop_tool_task
            and existing is not None
            and bool(existing.fields.get("is_process_poll"))
            and event.process_yield_reason == "deadline"
        )
        if finishing_process_poll:
            # Hold the monitoring row with an empty countdown; skip overwriting
            # the description with a terminal "Processing" label.
            self._finish_process_poll_task(task_name, task_id, existing)
            return

        update_kwargs = self._update_kwargs_for_event(
            event,
            task_name=task_name,
            is_correlated_tool_event=is_correlated_tool_event,
        )
        self._progress.update(task_id, **update_kwargs)
        if self._is_process_poll_event(event):
            task = next((item for item in self._progress.tasks if item.id == task_id), None)
            if task is not None:
                task.visible = not self._paused and task.fields.get("process_owner_row") is None
        if self._is_process_poll_event(event):
            snapshot_field = "process_snapshot_task_elapsed"
        elif event.elapsed_seconds is not None:
            snapshot_field = "elapsed_snapshot_task_elapsed"
        else:
            snapshot_field = None
        if snapshot_field is not None:
            # Anchor field baselines to the current task clock so local ticks
            # between refresh events do not double-count process age.
            task = next(
                (item for item in self._progress.tasks if item.id == task_id),
                None,
            )
            if task is not None:
                task.fields[snapshot_field] = task.elapsed or 0.0
        self._apply_post_update_lifecycle(
            event,
            task_name=task_name,
            task_id=task_id,
            should_drop_tool_task=should_drop_tool_task,
        )
