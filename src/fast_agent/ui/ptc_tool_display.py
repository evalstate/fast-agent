"""Per-cell rendering for compact programmatic tool calls."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from mcp_types import TextContent
from rich.console import Group
from rich.text import Text

from fast_agent.constants import EVENTS_TOOL_NAME
from fast_agent.mcp.tool_result_metadata import (
    get_tool_result_media_preview,
    tool_result_display_metadata,
)
from fast_agent.tools.shell_process import process_result_metadata
from fast_agent.ui import console
from fast_agent.ui.display_suppression import display_tools_enabled
from fast_agent.ui.events_tool_display import events_pending, preview_events_result
from fast_agent.ui.tool_call_ids import format_tool_call_id
from fast_agent.ui.tool_result_preview import preview_tool_result, single_line_label
from fast_agent.utils.count_display import format_count

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mcp_types import CallToolResult, Tool

    from fast_agent.config import ToolDisplaySettings
    from fast_agent.ptc.catalog import ToolRoute
    from fast_agent.ui.events_tool_display import EventsActivity
    from fast_agent.ui.tool_result_preview import ToolResultPreview

_SLOW_CALL_SECONDS = 0.6
_MAX_SAMPLE_ROWS = 2
_OPAQUE_ARGUMENTS = {"after", "before", "continuation", "cursor", "nextcursor", "pagetoken"}


def compact_ptc_width() -> int:
    return min(96, console.console.width)


def print_compact_ptc_rows(*rows: Text) -> None:
    """Commit an entire PTC entry above the spinner in one console write."""
    if not display_tools_enabled():
        return
    from fast_agent.ui.progress_display import progress_display

    console.ensure_blocking_console()
    for row in rows:
        row.no_wrap = True
    progress_display.print_transcript(console.console, Group(*rows))


def _opaque_argument(key: str) -> bool:
    return "".join(c for c in key.casefold() if c.isalnum()) in _OPAQUE_ARGUMENTS


def _argument_text(argument: "_Argument", *, first: bool) -> Text:
    return Text.assemble(
        "  " if first else (" · ", "dim"),
        (argument.key + "=", "dim"),
        (argument.value, "yellow"),
    )


@dataclass(frozen=True, slots=True)
class _Argument:
    key: str
    value: str
    fingerprint: bytes
    opaque: bool = False


def _arguments(
    arguments: Mapping[str, object],
    tool: Tool,
    is_sensitive: Callable[[object], bool],
) -> dict[str, _Argument]:
    required = tool.input_schema.get("required")
    keys = (
        dict.fromkeys(key for key in required if isinstance(key, str) and key in arguments)
        if isinstance(required, list)
        else {}
    )
    keys.update(dict.fromkeys(arguments))
    summary = {}
    for key in keys:
        value = arguments[key]
        sensitive = is_sensitive(key)
        opaque = not sensitive and isinstance(value, str) and _opaque_argument(key)
        if sensitive:
            label = "<redacted>"
        elif isinstance(value, list):
            label = f"[{format_count(len(value), 'item')}]"
        elif isinstance(value, dict):
            label = f"{{{format_count(len(value), 'field')}}}"
        elif isinstance(value, str):
            if opaque:
                label = f"<{format_count(len(value), 'char')}>"
            else:
                label = single_line_label(value) or '""'
                if not label.startswith('"') and any(c.isspace() for c in label):
                    label = f'"{label}"'
        else:
            label = json.dumps(value)
        text = Text(label)
        text.truncate(56, overflow="ellipsis")
        # Compare the original JSON values, not a clipped, redacted or count-only label.
        canonical = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        summary[key] = _Argument(
            single_line_label(key), text.plain, hashlib.sha256(canonical.encode()).digest(), opaque
        )
    return summary


@dataclass(slots=True)
class _Call:
    call_id: str
    arguments: dict[str, _Argument]
    status: Literal["running", "done", "failed", "cancelled"] = "running"
    timing_ms: float = 0.0
    error_detail: str = ""
    preview: ToolResultPreview | None = None
    serial_read: bool = False
    previous: dict[str, _Argument] | None = None
    events_pending: str | None = None
    events_activity: EventsActivity | None = None


@dataclass(slots=True)
class _Batch:
    route: ToolRoute
    label: str
    can_fold: bool
    started: float
    calls: list[_Call] = field(default_factory=list)
    pending: int = 0
    announced: bool = False
    timer: asyncio.TimerHandle | None = None


@dataclass(slots=True)
class _ShellBatch:
    total: int = 0
    pending: int = 0
    fast_count: int = 0
    fastest_ms: float = 0.0
    slowest_ms: float = 0.0
    timer: asyncio.TimerHandle | None = None
    announced_call_id: str | None = None

    def record_success(self, timing_ms: float) -> None:
        self.fastest_ms = min(self.fastest_ms, timing_ms) if self.fast_count else timing_ms
        self.slowest_ms = max(self.slowest_ms, timing_ms)
        self.fast_count += 1


class PtcToolDisplay:
    def __init__(
        self,
        settings: ToolDisplaySettings,
        prefix: Callable[[bool, bool], Text],
        is_sensitive: Callable[[object], bool],
        format_elapsed: Callable[[float], str],
        *,
        show_bash: bool,
    ) -> None:
        self._settings = settings
        self._prefix = prefix
        self._is_sensitive = is_sensitive
        self._format_elapsed = format_elapsed
        self._show_bash = show_bash
        self._tail: _Batch | None = None
        self._active: dict[str, tuple[_Batch, _Call]] = {}
        self._previous: dict[ToolRoute, dict[str, _Argument]] = {}
        self._shell_tail: _ShellBatch | None = None
        self._shell_active: dict[str, _ShellBatch] = {}

    def seal(self) -> None:
        """Do not fold across another tool's activity."""
        self._tail = None
        self._shell_tail = None

    def start_shell(
        self, call_id: str, arguments: Mapping[str, object] | None = None
    ) -> bool:
        """Defer a foreground shell header when compact aggregation is enabled."""
        _ = arguments
        if not (self._show_bash and self._settings.aggregate_parallel):
            return False
        self._tail = None
        batch = self._shell_tail
        if batch is None:
            batch = _ShellBatch()
            batch.timer = asyncio.get_running_loop().call_later(
                _SLOW_CALL_SECONDS, self._announce_running_shell, batch
            )
            self._shell_tail = batch
        batch.total += 1
        batch.pending += 1
        self._shell_active[call_id] = batch
        return True

    def _announce_running_shell(self, batch: _ShellBatch) -> None:
        from fast_agent.ui.progress_display import progress_display

        if not batch.pending or not display_tools_enabled() or progress_display.is_modal_paused:
            return
        detail = f"{batch.pending}/{batch.total} running…" if batch.total > 1 else "running…"
        if batch.pending == 1:
            call_id = next(
                call_id for call_id, active in self._shell_active.items() if active is batch
            )
            if short_id := format_tool_call_id(call_id):
                batch.announced_call_id = call_id
                detail += f" · id: {short_id}"
        self._show_shell_row(detail, pending=True)

    def _show_shell_row(
        self, detail: str, *, count: int = 1, pending: bool = False, error: bool = False
    ) -> None:
        header = self._prefix(pending, error)
        header.append(f" {count}× bash" if count > 1 else " bash")
        print_compact_ptc_rows(self._format_line(header, {}, Text(detail, "dim")))

    @staticmethod
    def _fast_shell_success_ms(result: CallToolResult, timing_ms: float) -> float | None:
        process = process_result_metadata(result)
        if (
            result.is_error
            or process is None
            or process.get("process_status") != "completed"
            or process.get("exit_code") != 0
            or tool_result_display_metadata(result).get("exit_code") != 0
            or result.structured_content is not None
            or get_tool_result_media_preview(result)
            or any(not isinstance(block, TextContent) for block in result.content)
        ):
            return None

        # Dispatch time includes serialized setup before the process can start.
        process_seconds = process.get("process_elapsed_seconds")
        elapsed_ms = timing_ms if process_seconds is None else process_seconds * 1000
        return elapsed_ms if elapsed_ms < _SLOW_CALL_SECONDS * 1000 else None

    def finish_shell(
        self,
        call_id: str,
        *,
        result: CallToolResult | None,
        cancelled: bool,
        timing_ms: float,
        show_result: Callable[[CallToolResult, float], None],
    ) -> None:
        batch = self._shell_active.pop(call_id)
        batch.pending -= 1
        try:
            if result is None:
                self._show_interrupted_shell(call_id, cancelled=cancelled)
            elif (
                call_id != batch.announced_call_id
                and (elapsed_ms := self._fast_shell_success_ms(result, timing_ms)) is not None
            ):
                batch.record_success(elapsed_ms)
            else:
                show_result(result, timing_ms)
        finally:
            if not batch.pending:
                self._complete_shell_batch(batch)

    def _show_interrupted_shell(self, call_id: str, *, cancelled: bool) -> None:
        status = "cancelled" if cancelled else "failed"
        if short_id := format_tool_call_id(call_id):
            status += f" · id: {short_id}"
        self._show_shell_row(status, error=not cancelled)

    def _complete_shell_batch(self, batch: _ShellBatch) -> None:
        if batch.timer is not None:
            batch.timer.cancel()
        if self._shell_tail is batch:
            self._shell_tail = None
        if batch.fast_count:
            fastest = self._format_elapsed(batch.fastest_ms / 1000)
            slowest = self._format_elapsed(batch.slowest_ms / 1000)
            elapsed = f"{fastest}–{slowest}" if fastest != slowest else fastest
            status = "exit code 0" if batch.fast_count == 1 else "exited 0"
            if batch.fast_count > 1:
                elapsed += " each"
            self._show_shell_row(f"{status} · {elapsed}", count=batch.fast_count)

    def start(
        self, route: ToolRoute, tool: Tool, arguments: Mapping[str, object], call_id: str
    ) -> None:
        self._shell_tail = None
        is_events = route.origin == "builtin" and route.name == EVENTS_TOOL_NAME
        pending = None
        if is_events:
            pending = events_pending(arguments if self._settings.arguments != "none" else {})
        preview = (
            _arguments(arguments, tool, self._is_sensitive)
            if not is_events and self._settings.arguments != "none"
            else {}
        )
        read_only = (
            not is_events
            and tool.annotations is not None
            and tool.annotations.read_only_hint is True
            and tool.annotations.destructive_hint is not True
        )
        call = _Call(call_id, preview, events_pending=pending)
        previous = self._previous.pop(route, None)
        if read_only and self._settings.arguments != "none":
            overlaps = [active for batch, active in self._active.values() if batch.route == route]
            if overlaps:
                # Neither overlapping call should become a serial baseline.
                for active in overlaps:
                    active.serial_read = False
                    active.previous = None
            else:
                call.serial_read = True
                call.previous = previous
        can_fold = self._settings.aggregate_parallel and read_only
        batch = self._tail
        if batch is None or not (batch.pending and batch.route == route and batch.can_fold):
            label = (
                f"{route.destination.server_name} · {route.destination.tool_name}"
                if route.destination is not None
                else route.name
            )
            batch = _Batch(route, label, can_fold, time.perf_counter())
            batch.timer = asyncio.get_running_loop().call_later(
                _SLOW_CALL_SECONDS, self._announce_running, batch
            )
            self._tail = batch
        batch.calls.append(call)
        batch.pending += 1
        self._active[call_id] = (batch, call)

    def finish(
        self,
        call_id: str,
        *,
        result: CallToolResult | None = None,
        cancelled: bool = False,
        timing_ms: float,
    ) -> bool:
        """Record a completion. Return whether the standard media renderer is also needed."""
        entry = self._active.pop(call_id, None)
        if entry is None:
            return False
        batch, call = entry
        batch.pending -= 1
        call.timing_ms = timing_ms
        call.status = (
            "cancelled" if cancelled else "failed" if result is None or result.is_error else "done"
        )
        show_media = result is not None and (
            bool(get_tool_result_media_preview(result))
            or any(not isinstance(block, TextContent) for block in result.content)
        )
        if result is not None and self._settings.results != "none":
            if result.is_error:
                for block in result.content:
                    if isinstance(block, TextContent) and block.text.strip():
                        call.error_detail = single_line_label(block.text.strip().splitlines()[0])[
                            :160
                        ]
                        break
            elif call.events_pending is not None:
                call.events_activity = preview_events_result(result)
            else:
                call.preview = preview_tool_result(result)
        if call.serial_read and call.status == "done":
            self._previous[batch.route] = call.arguments
        if not batch.pending:
            if batch.timer is not None:
                batch.timer.cancel()
            if self._tail is batch:
                self._tail = None
            self._show_completed(batch)
        return show_media

    def close(self) -> None:
        """Settle any display entries left behind by an interrupted cell."""
        for call_id, batch in self._shell_active.items():
            self._show_interrupted_shell(call_id, cancelled=True)
            batch.pending -= 1
            if not batch.pending:
                self._complete_shell_batch(batch)
        self._shell_active.clear()
        for call_id in tuple(self._active):
            batch, _ = self._active[call_id]
            self.finish(
                call_id, cancelled=True, timing_ms=(time.perf_counter() - batch.started) * 1000
            )

    def _announce_running(self, batch: _Batch) -> None:
        from fast_agent.ui.progress_display import progress_display

        if not batch.pending or not display_tools_enabled() or progress_display.is_modal_paused:
            return
        batch.announced = True
        if len(batch.calls) == 1:
            call = batch.calls[0]
            self._show_single(batch, call, pending=True)
        else:
            main = f"{batch.pending}/{len(batch.calls)} running…"
            row = self._format_line(
                self._header(batch, pending=True), {}, self._correlation(batch, main)
            )
            print_compact_ptc_rows(row)

    def _header(self, batch: _Batch, *, pending: bool = False, error: bool = False) -> Text:
        line = self._prefix(pending, error)
        line.append(f" {single_line_label(batch.label)}")
        return line

    @staticmethod
    def _correlation(batch: _Batch, label: str) -> Text:
        tail = Text(label, "dim")
        if batch.announced and (short := format_tool_call_id(batch.calls[0].call_id)):
            tail.append(f" · id: {short}", "dim")
        return tail

    def _show_completed(self, batch: _Batch) -> None:
        if len(batch.calls) == 1:
            self._show_single(batch, batch.calls[0])
            return

        failed = sum(call.status == "failed" for call in batch.calls)
        cancelled = sum(call.status == "cancelled" for call in batch.calls)
        elapsed = self._format_elapsed(time.perf_counter() - batch.started)
        header = self._header(batch, error=bool(failed))
        header.append(f" · {format_count(len(batch.calls), 'call')} · {elapsed}", style="dim")
        status = f"{failed} failed"
        if cancelled:
            status += f" · {cancelled} cancelled"
        rows = [self._format_line(header, {}, self._correlation(batch, status))]
        first = batch.calls[0].arguments
        shared = {
            key: value
            for key, value in first.items()
            if all(
                (other := call.arguments.get(key)) is not None
                and other.fingerprint == value.fingerprint
                for call in batch.calls[1:]
            )
        }
        if shared:
            rows.append(self._format_line(Text("   shared:", "dim"), shared, Text()))
        shown = 0
        for call in batch.calls:
            if shown >= _MAX_SAMPLE_ROWS and call.status == "done":
                continue
            varying = {key: value for key, value in call.arguments.items() if key not in shared}
            rows.append(
                self._format_line(
                    Text("   ├─", "dim magenta"), varying, self._outcome(call, tree_leaf=True)
                )
            )
            shown += 1
        if hidden := len(batch.calls) - shown:
            rows.append(
                self._format_line(
                    Text(f"   ╰─ {format_count(hidden, 'more call')}", "dim"), {}, Text()
                )
            )
        print_compact_ptc_rows(*rows)

    def _show_single(self, batch: _Batch, call: _Call, *, pending: bool = False) -> None:
        if call.events_pending is not None:
            self._show_events(batch, call, call.events_pending, pending=pending)
            return

        header = self._header(batch, pending=pending, error=call.status == "failed")
        outcome = (
            self._correlation(batch, "running…")
            if pending
            else self._outcome(call, show_id=batch.announced)
        )
        rows = [self._format_line(header, {}, outcome)]
        if pending or not batch.announced or call.status != "done":
            if (request := self._request_row(call, show_delta=not pending)) is not None:
                rows.append(request)
        width = compact_ptc_width()
        if call.error_detail:
            detail = Text.assemble(("   err: ", "red"), (call.error_detail, "red"))
            detail.truncate(width, overflow="ellipsis")
            rows.append(detail)
        elif call.preview is not None:
            prefix = Text("   out: ", "cyan")
            if not call.preview.is_collection:
                prefix.append(f"{call.preview.status} · ", "dim")
            if (detail := call.preview.body(width, prefix=prefix)) is not None:
                rows.append(detail)
        print_compact_ptc_rows(*rows)

    def _show_events(self, batch: _Batch, call: _Call, request: str, *, pending: bool) -> None:
        header = self._header(batch, pending=pending, error=call.status == "failed")
        activity = call.events_activity
        tail = Text(style="dim")
        details: tuple[str, ...] = ()
        style = ""
        if pending:
            summary = request
        else:
            if activity is not None:
                summary, details = activity.summary, activity.details
            elif call.status == "failed":
                summary, style = "Failed", "red"
                if call.error_detail:
                    details = (call.error_detail,)
            elif call.status == "cancelled":
                summary, style = "Cancelled", "yellow"
            else:
                summary = "Done"
            tail.append(self._format_elapsed(call.timing_ms / 1000))
        if batch.announced and (short := format_tool_call_id(call.call_id)):
            if tail:
                tail.append(" · ")
            tail.append(short)
        width = compact_ptc_width()
        header.append(" · ", "dim")
        headline = Text(summary, style)
        suffix = Text.assemble((" · ", "dim"), tail) if tail else Text()
        headline.truncate(max(0, width - header.cell_len - suffix.cell_len), overflow="ellipsis")
        header.append_text(headline)
        header.append_text(suffix)
        header.truncate(width, overflow="ellipsis")
        rows = [header]
        for index, detail in enumerate(details, 1):
            branch = "╰─" if index == len(details) else "├─"
            row = Text.assemble((f"   {branch} ", "dim magenta"), (detail, style))
            row.truncate(width, overflow="ellipsis")
            rows.append(row)
        print_compact_ptc_rows(*rows)

    def _request_row(self, call: _Call, *, show_delta: bool) -> Text | None:
        args, previous = call.arguments, call.previous
        if show_delta and call.status == "done" and previous is not None and (args or previous):
            changes: list[Text] = []
            unchanged = False
            for key, arg in args.items():
                old = previous.get(key)
                if old is not None and old.fingerprint == arg.fingerprint:
                    unchanged = True
                elif old is not None and old.value == arg.value and not arg.opaque:
                    changes.append(Text(f"{arg.key} changed", "yellow"))
                else:
                    change = Text.assemble((f"{arg.key}=", "dim"), (arg.value, "yellow"))
                    if arg.opaque and old is not None and old.opaque:
                        change.append(" (changed)", "dim")
                    changes.append(change)
            for key, arg in previous.items():
                if key not in args:
                    changes.append(Text(f"{arg.key} omitted", "yellow"))
            # A delta should be simpler than the full summary.
            if len(changes) <= 2 and (unchanged or not args):
                detail = Text(" · ", "dim").join(changes) if changes else Text("same args", "dim")
                label = "   in:  Δ " if changes else "   in:  "
                return self._format_line(Text.assemble((label, "yellow"), detail), {}, Text())
        if not args:
            return None
        return self._format_line(Text("   in:", "yellow"), args, Text())

    def _outcome(self, call: _Call, *, show_id: bool = False, tree_leaf: bool = False) -> Text:
        label, style = {
            "running": ("running…", "dim"),
            "done": ("✓", "green"),
            "failed": ("✗ failed", "red"),
            "cancelled": ("cancelled", "yellow"),
        }[call.status]
        outcome = Text(label, style)
        outcome.append(f" {self._format_elapsed(call.timing_ms / 1000)}", "dim")
        if show_id and (short := format_tool_call_id(call.call_id)):
            outcome.append(f" · id: {short}", "dim")
        if call.preview is not None and (call.preview.is_collection or tree_leaf):
            outcome.append(f" · {call.preview.status}", "dim")
        elif tree_leaf and call.error_detail:
            outcome.append(f" · {call.error_detail}", "red")
        return outcome

    @staticmethod
    def _format_line(prefix: Text, arguments: Mapping[str, _Argument], outcome: Text) -> Text:
        width = compact_ptc_width()
        # Prefer a bounded outcome and reserve space for the tool name and arguments.
        outcome.truncate(
            max(0, width - min(prefix.cell_len, width // 2) - (14 if arguments else 3)),
            overflow="ellipsis",
        )
        tail = Text.assemble((" · ", "dim"), outcome) if outcome else Text()
        prefix.truncate(width - tail.cell_len, overflow="ellipsis")
        for index, argument in enumerate(arguments.values()):
            part = _argument_text(argument, first=index == 0)
            remaining = len(arguments) - index
            marker = f" · +{remaining} args"
            room = width - prefix.cell_len - tail.cell_len
            reserve = len(marker) if remaining > 1 else 0
            if part.cell_len > room - reserve:
                if index == 0 and room - reserve >= 12:
                    part.truncate(room - reserve, overflow="ellipsis")
                    prefix.append_text(part)
                    remaining -= 1
                if (
                    remaining
                    and prefix.cell_len + tail.cell_len + len(f" · +{remaining} args") <= width
                ):
                    prefix.append(f" · +{remaining} args", "dim")
                break
            prefix.append_text(part)
        prefix.append_text(tail)
        return prefix
