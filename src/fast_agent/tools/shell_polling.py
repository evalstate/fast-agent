"""Shared poll-loop, output-activity, and termination primitives for shell processes."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from mcp_types import CallToolResult, TextContent

from fast_agent.constants import MAX_TERMINAL_OUTPUT_BYTE_LIMIT
from fast_agent.tools.shell_process import process_result, process_result_metadata
from fast_agent.utils.text import split_lines

type ProcessTerminationState = Literal[
    "terminated",
    "stop_requested",
    "stop_already_requested",
    "already_exited",
    "unavailable",
    "not_found",
    "termination_failed",
]

type PollYieldReason = Literal["completion", "output", "deadline", "nonblocking"]


@dataclass(frozen=True, slots=True)
class ProcessTerminationOutcome:
    process_id: str
    state: ProcessTerminationState
    error: str | None = None


@dataclass(frozen=True, slots=True)
class PollWaitStep:
    woke_on_output: bool
    timeout: float | None


@dataclass(frozen=True, slots=True)
class RetainedOutputSlice:
    offset: int
    content: str
    returned_bytes: int
    next_offset: int
    has_more: bool
    match_count: int | None


def text_result(message: str, *, is_error: bool) -> CallToolResult:
    return CallToolResult(
        is_error=is_error,
        content=[TextContent(type="text", text=message)],
    )


def process_not_found_result(process_id: str) -> CallToolResult:
    return text_result(
        f"Error: managed shell process {process_id!r} was not found",
        is_error=True,
    )


def append_text_content(result: CallToolResult, line: str) -> None:
    for block in result.content:
        if isinstance(block, TextContent):
            block.text = f"{block.text}\n{line}"
            return


def prepend_text_content(result: CallToolResult, prefix: str) -> None:
    for block in result.content:
        if isinstance(block, TextContent):
            block.text = f"{prefix}\n{block.text}"
            return


def effective_read_output_limit(
    requested_limit: int | None,
    *,
    default_output_byte_limit: int,
) -> int:
    return requested_limit or min(default_output_byte_limit, MAX_TERMINAL_OUTPUT_BYTE_LIMIT)


def compute_poll_wait_step(
    *,
    now: float,
    deadline: float,
    wake_on_output: bool,
    pending_output: bool,
    seconds_since_last_output: float,
    debounce_seconds: float,
) -> PollWaitStep:
    """Compute the next bounded sleep/wait interval for a process poll loop."""
    remaining = deadline - now
    if remaining <= 0:
        return PollWaitStep(woke_on_output=False, timeout=None)
    if wake_on_output and pending_output:
        if seconds_since_last_output >= debounce_seconds:
            return PollWaitStep(woke_on_output=True, timeout=None)
        quiet_wait = debounce_seconds - seconds_since_last_output
        return PollWaitStep(woke_on_output=False, timeout=min(remaining, quiet_wait))
    return PollWaitStep(woke_on_output=False, timeout=remaining)


def resolve_poll_yield_reason(
    *,
    is_running: bool,
    output_wake: bool,
    waited: bool,
) -> PollYieldReason:
    if not is_running:
        return "completion"
    if output_wake:
        return "output"
    if waited:
        return "deadline"
    return "nonblocking"


def format_poll_output_activity(
    *,
    output_bytes: int,
    output_lines: int,
    seconds_since_last_output: float,
    output_observed: bool,
) -> str:
    activity = (
        f"{seconds_since_last_output:.1f}s since last output"
        if output_observed
        else f"no output observed for {seconds_since_last_output:.1f}s"
    )
    return (
        f"output_activity: {output_lines} lines / {output_bytes} bytes since last poll; {activity}"
    )


def finalize_poll_result(
    result: CallToolResult,
    *,
    is_running: bool,
    output_wake: bool,
    waited: bool,
    wait_sec: int,
    wake_on_output: bool,
    poll_elapsed_seconds: float,
    output_bytes: int,
    output_lines: int,
    seconds_since_last_output: float,
    output_observed: bool,
    extra_lines: Sequence[str] = (),
) -> PollYieldReason:
    """Attach canonical poll telemetry metadata and activity lines to a poll result."""
    poll_yield_reason = resolve_poll_yield_reason(
        is_running=is_running,
        output_wake=output_wake,
        waited=waited,
    )
    metadata = process_result_metadata(result)
    if metadata is not None:
        metadata["process_yield_reason"] = poll_yield_reason
        metadata["output_bytes_since_last_poll"] = output_bytes
        metadata["seconds_since_last_output"] = seconds_since_last_output
        metadata["has_observed_output"] = output_observed
        metadata["poll_wait_sec"] = wait_sec
        metadata["poll_wake_on_output"] = wake_on_output
        metadata["poll_elapsed_seconds"] = poll_elapsed_seconds
        if poll_yield_reason == "deadline":
            metadata["poll_deadline_overshoot_seconds"] = max(
                poll_elapsed_seconds - wait_sec,
                0.0,
            )
    for line in extra_lines:
        append_text_content(result, line)
    append_text_content(
        result,
        format_poll_output_activity(
            output_bytes=output_bytes,
            output_lines=output_lines,
            seconds_since_last_output=seconds_since_last_output,
            output_observed=output_observed,
        ),
    )
    return poll_yield_reason


def slice_retained_output(
    retained_blob: bytes,
    *,
    offset: int,
    limit: int,
    query: str | None,
) -> RetainedOutputSlice:
    """Slice or search retained UTF-8 process output within a byte budget."""
    clamped_offset = min(offset, len(retained_blob))
    if query is None:
        content_blob = retained_blob[clamped_offset : clamped_offset + limit]
        next_offset = clamped_offset + len(content_blob)
        return RetainedOutputSlice(
            offset=clamped_offset,
            content=content_blob.decode("utf-8", errors="replace"),
            returned_bytes=len(content_blob),
            next_offset=next_offset,
            has_more=next_offset < len(retained_blob),
            match_count=None,
        )

    matching_lines = [
        line
        for line in split_lines(
            retained_blob[clamped_offset:].decode("utf-8", errors="replace"),
            keepends=True,
        )
        if query in line
    ]
    match_count = len(matching_lines)
    selected = bytearray()
    returned_matches = 0
    truncated_match = False
    for line in matching_lines:
        line_blob = line.encode("utf-8", errors="replace")
        remaining = limit - len(selected)
        if remaining <= 0:
            break
        selected.extend(line_blob[:remaining])
        returned_matches += 1
        if len(line_blob) > remaining:
            truncated_match = True
            break
    content_blob = bytes(selected)
    return RetainedOutputSlice(
        offset=clamped_offset,
        content=content_blob.decode("utf-8", errors="replace"),
        returned_bytes=len(content_blob),
        next_offset=clamped_offset,
        has_more=truncated_match or returned_matches < match_count,
        match_count=match_count,
    )


def termination_tool_result(outcome: ProcessTerminationOutcome) -> CallToolResult:
    process_id = outcome.process_id
    if outcome.state == "not_found":
        return process_not_found_result(process_id)
    if outcome.state == "termination_failed":
        error = outcome.error or "process termination failed"
        if error.startswith("durable process "):
            return text_result(f"Error: {error}", is_error=True)
        return process_result(
            f"process_id: {process_id}\noutcome: termination_failed\nerror: {error}",
            is_error=True,
            metadata={
                "process_id": process_id,
                "process_status": "termination_failed",
            },
        )
    if outcome.state == "unavailable":
        return process_result(
            f"process_id: {process_id}\noutcome: unavailable\n"
            "The supervisor is no longer available; no stop request was sent.",
            is_error=True,
            metadata={
                "process_id": process_id,
                "process_status": "unavailable",
            },
        )
    process_status = (
        "stopping"
        if outcome.state in {"stop_requested", "stop_already_requested"}
        else outcome.state
    )
    return process_result(
        f"process_id: {process_id}\noutcome: {outcome.state}",
        is_error=False,
        metadata={
            "process_id": process_id,
            "process_status": process_status,
        },
    )
