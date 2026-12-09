"""Live shell output rendering, truncation/timeout notices, and result display controller."""

from collections import deque
from collections.abc import Callable, Sequence

from mcp_types import CallToolResult
from rich.text import Text

from fast_agent.config import Settings
from fast_agent.constants import TERMINAL_BYTES_PER_TOKEN
from fast_agent.mcp.tool_result_metadata import (
    ToolResultDisplayMetadata,
    update_tool_result_display_metadata,
)
from fast_agent.tools.durable_processes import DurableProcessSnapshot
from fast_agent.tools.execution_environment import ShellExecutionResult
from fast_agent.tools.shell_output import ShellOutputBuffer
from fast_agent.tools.shell_process import ManagedShellProcess, ShellDisplayState
from fast_agent.ui import console
from fast_agent.ui.console_display import ConsoleDisplay
from fast_agent.ui.display_suppression import display_tools_enabled
from fast_agent.ui.shell_output_truncation import (
    SHELL_OUTPUT_TRUNCATION_MARKER,
    split_shell_output_line_limit,
)


class ShellDisplayController:
    """Owns live shell output rendering, truncation/timeout notices, and display finalization."""

    def __init__(
        self,
        *,
        config: Settings | None = None,
        display_provider: Callable[[], ConsoleDisplay | None] | None = None,
    ) -> None:
        self._has_config = config is not None
        self._console_display = ConsoleDisplay(config=config)
        self._display_provider = display_provider
        shell_config = config.shell_execution if config is not None else None
        self.output_display_lines: int | None = (
            shell_config.output_display_lines if shell_config is not None else None
        )
        self.show_bash_output: bool = shell_config.show_bash if shell_config is not None else True

    @property
    def display(self) -> ConsoleDisplay:
        if (
            self._display_provider is not None
            and (resolved := self._display_provider()) is not None
        ):
            return resolved
        return self._console_display

    def compact_summary_only(self) -> bool:
        display = self.display
        return self._has_config and (
            display.tool_display_layout == "compact"
            and display.tool_display_settings.results != "all"
        )

    def build_state(
        self,
        *,
        defer_display_to_tool_result: bool,
        display_line_limit: int | None = None,
        respect_tool_display: bool = True,
    ) -> ShellDisplayState:
        compact_summary = respect_tool_display and self.compact_summary_only()
        use_live_shell_display = (
            self.show_bash_output
            and not defer_display_to_tool_result
            and not compact_summary
            and display_tools_enabled()
            and not getattr(self.display, "manages_terminal_viewport", False)
        )
        state = ShellDisplayState(
            use_live_shell_display=use_live_shell_display,
            display_line_limit=display_line_limit,
        )
        if display_line_limit is not None and display_line_limit > 0:
            display_window = split_shell_output_line_limit(display_line_limit)
            state.display_head_limit = display_window.head_lines
            state.display_tail_limit = display_window.tail_lines
            state.display_tail_buffer = deque(maxlen=max(display_window.tail_lines, 1))
        return state

    def render_display_line(self, text: str, style: str | None) -> Text:
        display_text = text.rstrip("\n").expandtabs()
        renderable = Text(display_text, style=style or "")
        renderable.no_wrap = True
        width = max(1, console.console.size.width)
        if len(display_text) > width:
            renderable.truncate(width, overflow="ellipsis")
        return renderable

    @staticmethod
    def truncation_notice_style(output_state: ShellOutputBuffer) -> str:
        return "black on blue" if output_state.output_byte_limit_requested else "black on red"

    def maybe_print_truncation_notice(
        self,
        *,
        output_state: ShellOutputBuffer,
        display_state: ShellDisplayState,
    ) -> None:
        if not output_state.output_truncated or output_state.truncation_notice_printed:
            return
        if display_state.use_live_shell_display and (
            display_state.display_line_limit is None or display_state.display_line_limit > 0
        ):
            estimated_tokens = int(output_state.output_byte_limit / TERMINAL_BYTES_PER_TOKEN)
            console.console.print(
                " ".join(
                    [
                        "▶ Shell to agent output reached",
                        f"{output_state.output_byte_limit} bytes",
                        f"(~{estimated_tokens} tokens);",
                        "additional output omitted from tool result.",
                    ]
                ),
                style=self.truncation_notice_style(output_state),
            )
        output_state.truncation_notice_printed = True

    def print_timeout_notice(
        self,
        display_state: ShellDisplayState,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        if not display_state.use_live_shell_display or display_state.timeout_notice_printed:
            return
        message = "▶ Timeout exceeded - terminating process"
        if timeout_seconds is not None:
            message = f"▶ Timeout after {timeout_seconds:g}s - process terminated"
        console.console.print(message, style="black on red")
        display_state.timeout_notice_printed = True

    def render_live_output(
        self,
        text: str,
        style: str | None,
        *,
        display_state: ShellDisplayState,
    ) -> None:
        if not display_state.use_live_shell_display:
            return
        if display_state.display_line_limit is None:
            console.console.print(
                self.render_display_line(text, style),
                markup=False,
            )
            return
        if display_state.display_line_limit <= 0:
            return

        display_state.display_total_line_count += 1
        current_line_index = display_state.display_total_line_count
        if display_state.displayed_head_count < display_state.display_head_limit:
            console.console.print(
                self.render_display_line(text, style),
                markup=False,
            )
            display_state.displayed_head_count += 1
            return

        if display_state.display_tail_limit > 0:
            display_state.display_tail_buffer.append((current_line_index, text, style))
        if current_line_index > display_state.display_line_limit:
            display_state.display_overflowed = True
            if not display_state.display_ellipsis_printed:
                console.console.print(
                    SHELL_OUTPUT_TRUNCATION_MARKER,
                    style="dim",
                    markup=False,
                )
                display_state.display_ellipsis_printed = True

    def record_stream_output(
        self,
        text: str,
        *,
        style: str | None,
        output_state: ShellOutputBuffer,
        display_state: ShellDisplayState,
        is_stderr: bool,
        count_bytes: bool = True,
    ) -> None:
        output_state.had_stream_output = True
        output_state.unread_output_activity = True
        output_state.output_line_count += 1
        output_state.unread_output_line_count += 1
        output_state.append_stream(
            text,
            is_stderr=is_stderr,
            count_bytes=count_bytes,
        )
        self.maybe_print_truncation_notice(
            output_state=output_state,
            display_state=display_state,
        )
        self.render_live_output(
            text,
            style,
            display_state=display_state,
        )

    def record_buffered_streams(
        self,
        *,
        stdout: str,
        stderr: str,
        output_state: ShellOutputBuffer,
        display_state: ShellDisplayState,
    ) -> tuple[bool, bool]:
        """Record buffered stdout/stderr when an executor returned non-streamed output."""
        recorded_stdout = bool(stdout)
        recorded_stderr = bool(stderr)
        if recorded_stdout:
            self.record_stream_output(
                stdout,
                style=None,
                output_state=output_state,
                display_state=display_state,
                is_stderr=False,
            )
        if recorded_stderr:
            self.record_stream_output(
                stderr,
                style="red",
                output_state=output_state,
                display_state=display_state,
                is_stderr=True,
            )
        return recorded_stdout, recorded_stderr

    async def emit_watchdog_progress(self, elapsed: float) -> None:
        from fast_agent.agents.tool_agent import _tool_progress_context

        ctx = _tool_progress_context.get()
        if not ctx:
            return
        handler, tool_call_id = ctx
        try:
            await handler.on_tool_progress(
                tool_call_id,
                0.5,
                None,
                f"Waiting for output ({int(elapsed)}) seconds ...",
            )
        except Exception:
            return

    def flush_live_tail(self, display_state: ShellDisplayState) -> None:
        if (
            not display_state.use_live_shell_display
            or display_state.display_line_limit is None
            or display_state.display_line_limit <= 0
        ):
            return
        if display_state.display_overflowed and not display_state.display_ellipsis_printed:
            console.console.print(
                SHELL_OUTPUT_TRUNCATION_MARKER,
                style="dim",
                markup=False,
            )
        for buffered_index, buffered_text, buffered_style in display_state.display_tail_buffer:
            if (
                display_state.display_overflowed
                and buffered_index <= display_state.display_line_limit
            ):
                continue
            console.console.print(
                self.render_display_line(buffered_text, buffered_style),
                markup=False,
            )

    def finalize_result(
        self,
        result: CallToolResult,
        *,
        shell_result: ShellExecutionResult,
        output_state: ShellOutputBuffer,
        display_state: ShellDisplayState,
        tool_use_id: str | None,
        show_tool_call_id: bool,
        defer_display_to_tool_result: bool,
    ) -> CallToolResult:
        self.flush_live_tail(display_state)
        if display_state.use_live_shell_display:
            self.display.show_shell_exit_code(
                shell_result.exit_code,
                no_output=not output_state.had_stream_output,
                output_line_count=output_state.output_line_count
                if output_state.had_stream_output
                else None,
                tool_call_id=tool_use_id if show_tool_call_id else None,
            )

        manages_viewport = bool(getattr(self.display, "manages_terminal_viewport", False))
        suppress_display = not (
            manages_viewport
            or (
                (defer_display_to_tool_result or self.compact_summary_only())
                and self.show_bash_output
            )
        )
        metadata: ToolResultDisplayMetadata = {
            "suppress_display": suppress_display,
            "exit_code": shell_result.exit_code,
            "output_line_count": output_state.output_line_count,
        }
        if manages_viewport and not self.show_bash_output:
            metadata["hide_output"] = True
        update_tool_result_display_metadata(result, metadata)
        return result

    def finalize_running_process(
        self,
        result: CallToolResult,
        *,
        display_state: ShellDisplayState,
        defer_display_to_tool_result: bool,
        process_id: str,
        reason: str | None,
        elapsed_seconds: float,
        os_process_id: int | None,
    ) -> None:
        self.flush_live_tail(display_state)
        display_state.use_live_shell_display = False
        manages_viewport = bool(getattr(self.display, "manages_terminal_viewport", False))
        if defer_display_to_tool_result or manages_viewport:
            meta: ToolResultDisplayMetadata = {"suppress_display": False}
            if manages_viewport and not self.show_bash_output:
                meta["hide_output"] = True
            update_tool_result_display_metadata(result, meta)
            return
        self.display.show_managed_process_status(
            process_id=process_id,
            status="running",
            reason=reason,
            elapsed_seconds=elapsed_seconds,
            os_process_id=os_process_id,
        )

    def print_shutdown_warnings(
        self,
        *,
        running_managed: Sequence[ManagedShellProcess],
        running_durable: Sequence[DurableProcessSnapshot],
    ) -> None:
        if getattr(self.display, "manages_terminal_viewport", False):
            lines: list[str] = []
            if running_managed:
                lines.append(
                    f"Warning: {len(running_managed)} background process"
                    f"{'es are' if len(running_managed) != 1 else ' is'} still running "
                    "at fast-agent shutdown:"
                )
                for process in running_managed:
                    os_pid = process.callbacks.os_process_id
                    pid_details = f", os_pid={os_pid}" if os_pid is not None else ""
                    lines.append(
                        f"  {process.process_id}{pid_details}, "
                        f"lifecycle={process.lifecycle}"
                        + (
                            f", output_spool={process.request.output_spool_path}"
                            if process.request.output_spool_path is not None
                            else ""
                        )
                    )
            if running_durable:
                lines.append(
                    f"{len(running_durable)} durable background process"
                    f"{'es remain' if len(running_durable) != 1 else ' remains'} available "
                    "for a later fast-agent invocation:"
                )
                for snapshot in running_durable:
                    lines.append(
                        f"  {snapshot.spec.process_id}, os_pid={snapshot.status.child_pid}, "
                        "lifecycle=persistent"
                    )
            if lines:
                self.display.show_status_message(Text("\n".join(lines), style="yellow"))
            return
        if running_managed:
            console.console.print(
                f"Warning: {len(running_managed)} background process"
                f"{'es are' if len(running_managed) != 1 else ' is'} still running "
                "at fast-agent shutdown:",
                style="yellow",
            )
            for process in running_managed:
                os_pid = process.callbacks.os_process_id
                pid_details = f", os_pid={os_pid}" if os_pid is not None else ""
                console.console.print(
                    f"  {process.process_id}{pid_details}, "
                    f"lifecycle={process.lifecycle}"
                    + (
                        f", output_spool={process.request.output_spool_path}"
                        if process.request.output_spool_path is not None
                        else ""
                    ),
                    style="yellow",
                )
        if running_durable:
            console.console.print(
                f"{len(running_durable)} durable background process"
                f"{'es remain' if len(running_durable) != 1 else ' remains'} available "
                "for a later fast-agent invocation:",
                style="yellow",
            )
            for snapshot in running_durable:
                console.console.print(
                    f"  {snapshot.spec.process_id}, os_pid={snapshot.status.child_pid}, "
                    "lifecycle=persistent",
                    style="yellow",
                )
