"""Wall-time phase attribution, TTFT, and tok/s for one user turn.

Pure functions over the turn's stored messages (timing channels) or, when no
messages are available, over ``TurnUsage.timing``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

from fast_agent.constants import (
    FAST_AGENT_PROCESS_POLL_FOLD,
    FAST_AGENT_PTC_CALLS,
    FAST_AGENT_TIMING,
    FAST_AGENT_TOOL_TIMING,
    FAST_AGENT_USAGE,
)
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.utils.tool_names import (
    POLL_PROCESS_TOOL_NAME,
    PROCESS_TOOL_NAME,
    matches_tool_name,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mcp_types import CallToolResult

    from fast_agent.llm.usage_tracking import TurnUsage
    from fast_agent.types import PromptMessageExtended

type Phase = Literal["wait", "stream", "tools", "process", "other"]
PHASES: tuple[Phase, ...] = ("wait", "stream", "tools", "process", "other")
_PRIORITY: tuple[Phase, ...] = ("stream", "wait", "tools", "process")
"""Overlapping spans count once, as the first active phase in this order."""
type _Span = tuple[float, float, Phase]

DEFAULT_BURST_MS = 250.0
PTC_TOOL_NAME = "exec_sandbox"


@dataclass(frozen=True, slots=True)
class TurnPerfSummary:
    """Phases partition the turn's wall time, so they sum to ``wall_s``."""

    wall_s: float = 0.0
    call_count: int = 0
    wait_s: float = 0.0
    """Time to first streamed activity (queueing, prefill, hidden reasoning), plus
    whole calls whose output arrived in one burst."""
    stream_s: float = 0.0
    tools_s: float = 0.0
    process_s: float = 0.0
    """Blocking waits on managed processes, including folded polls."""
    other_s: float = 0.0
    """Wall time covered by neither a model call nor a tool (approvals, overhead)."""
    ttft_s: float | None = None
    """First call's time to first activity."""
    ttft_min_s: float | None = None
    ttft_max_s: float | None = None
    tok_per_s: float | None = None
    """Token-weighted decode rate over calls that streamed for at least the burst
    threshold."""
    tok_per_s_coverage: tuple[int, int] | None = None
    """``(calls counted in tok_per_s, timed calls)``; ``None`` without a rate."""


@dataclass(frozen=True, slots=True)
class _Call:
    end: float
    duration_ms: float
    ttft_ms: float | None
    tokens: int | None

    @property
    def start(self) -> float:
        return self.end - self.duration_ms / 1000

    @property
    def first_activity_ms(self) -> float:
        if self.ttft_ms is None:
            return self.duration_ms
        return min(self.ttft_ms, self.duration_ms)

    def gen_ms(self, burst_ms: float) -> float | None:
        """Streaming time, or ``None`` when the output arrived in a single burst."""
        if self.ttft_ms is None:
            return None
        gen = self.duration_ms - self.ttft_ms
        return gen if gen >= burst_ms else None


@dataclass(frozen=True, slots=True)
class _NestedCall:
    start_offset_ms: float | None
    duration_ms: float | None
    process_wait: bool


@dataclass(frozen=True, slots=True)
class _ToolRun:
    name: str
    start: float
    duration_ms: float
    process_wait: bool
    nested: tuple[_NestedCall, ...] = ()

    @property
    def end(self) -> float:
        return self.start + self.duration_ms / 1000


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _channel_json(message: PromptMessageExtended, channel: str) -> object:
    blocks = (message.channels or {}).get(channel) or ()
    text = get_text(blocks[0]) if blocks else None
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _is_process_wait(name: str, arguments: Mapping[str, object]) -> bool:
    if matches_tool_name(name, POLL_PROCESS_TOOL_NAME):
        wait_sec = _number(arguments.get("wait_sec"))
        return wait_sec is not None and wait_sec > 0
    if matches_tool_name(name, PROCESS_TOOL_NAME):
        action = arguments.get("action")
        if action == "wait":
            return True
        if action is None:
            wait_sec = _number(arguments.get("wait_sec"))
            return wait_sec is not None and wait_sec > 0
    return False


def _completion_tokens(usage: object) -> int | None:
    """Completion tokens of a usage report's final attempt."""
    if not isinstance(usage, dict):
        return None
    attempts = usage.get("provider_attempts")
    if not isinstance(attempts, list) or not attempts or not isinstance(attempts[-1], dict):
        return None
    completion = attempts[-1].get("completion")
    total = completion.get("total") if isinstance(completion, dict) else None
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        return None
    return total


def _nested_calls(result: CallToolResult | None) -> tuple[_NestedCall, ...]:
    raw = (result.meta or {}).get(FAST_AGENT_PTC_CALLS) if result is not None else None
    if not isinstance(raw, list):
        return ()
    nested: list[_NestedCall] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("tool") or entry.get("function")
        if not isinstance(name, str) or not name.strip():
            continue
        arguments = entry.get("arguments")
        duration_ms = _number(entry.get("timing_ms"))
        start_offset_ms = _number(entry.get("start_offset_ms"))
        nested.append(
            _NestedCall(
                start_offset_ms=None if start_offset_ms is None else max(0.0, start_offset_ms),
                duration_ms=None if duration_ms is None else max(0.0, duration_ms),
                process_wait=_is_process_wait(
                    name.strip(), arguments if isinstance(arguments, Mapping) else {}
                ),
            )
        )
    return tuple(nested)


def _restore_folds(messages: Sequence[PromptMessageExtended]) -> Sequence[PromptMessageExtended]:
    """History with folded process polls restored; damaged folds are used as stored."""
    if not any(FAST_AGENT_PROCESS_POLL_FOLD in (message.channels or {}) for message in messages):
        return messages
    from fast_agent.history.process_poll_fold_audit import restore_process_poll_history

    try:
        return restore_process_poll_history(messages)
    except ValueError:
        return messages


def _record_from_messages(
    messages: Sequence[PromptMessageExtended],
) -> tuple[list[_Call], list[_ToolRun]]:
    """Calls and tool runs from timing channels.

    Tool runs start when the requesting assistant message ended (parallel calls
    start together).
    """
    calls: list[_Call] = []
    tools: list[_ToolRun] = []
    pending: dict[str, tuple[str, bool, float]] = {}
    for message in _restore_folds(messages):
        if message.role == "user":
            timings = _channel_json(message, FAST_AGENT_TOOL_TIMING)
            if not isinstance(timings, dict):
                continue
            results = message.tool_results or {}
            for call_id, info in timings.items():
                request = pending.pop(call_id, None)
                duration_ms = _number(info.get("timing_ms")) if isinstance(info, dict) else None
                if request is None or duration_ms is None:
                    continue
                name, process_wait, start = request
                nested = _nested_calls(results.get(call_id))
                tools.append(
                    _ToolRun(
                        name=name,
                        start=start,
                        duration_ms=max(0.0, duration_ms),
                        process_wait=process_wait
                        or (
                            name == PTC_TOOL_NAME
                            and bool(nested)
                            and all(call.process_wait for call in nested)
                        ),
                        nested=nested,
                    )
                )
            continue
        timing = _channel_json(message, FAST_AGENT_TIMING)
        if not isinstance(timing, dict):
            continue
        duration_ms = _number(timing.get("duration_ms"))
        end_time = _number(timing.get("end_time"))
        if duration_ms is None or end_time is None:
            continue
        for call_id, request in (message.tool_calls or {}).items():
            name = request.params.name
            pending[call_id] = (
                name,
                _is_process_wait(name, request.params.arguments or {}),
                end_time,
            )
        calls.append(
            _Call(
                end=end_time,
                duration_ms=max(0.0, duration_ms),
                ttft_ms=_number(timing.get("ttft_ms")),
                tokens=_completion_tokens(_channel_json(message, FAST_AGENT_USAGE)),
            )
        )
    return calls, tools


def _calls_from_usage(attempts: Sequence[TurnUsage]) -> list[_Call]:
    """Timed calls from canonical usage; untimed attempts (failed retries) are skipped."""
    return [
        _Call(
            end=attempt.timestamp,
            duration_ms=attempt.timing.duration_ms,
            ttft_ms=attempt.timing.ttft_ms,
            tokens=attempt.completion.total,
        )
        for attempt in attempts
        if attempt.timing is not None and attempt.timestamp is not None
    ]


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted((start, end) for start, end in intervals if end > start):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _subtract_intervals(
    base: tuple[float, float], cuts: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    pieces: list[tuple[float, float]] = []
    cursor, end = base
    for cut_start, cut_end in _merge_intervals(cuts):
        if cut_end <= cursor:
            continue
        if cut_start >= end:
            break
        if cut_start > cursor:
            pieces.append((cursor, cut_start))
        cursor = max(cursor, cut_end)
    if cursor < end:
        pieces.append((cursor, end))
    return pieces


def _tool_spans(tool: _ToolRun) -> list[_Span]:
    if tool.process_wait:
        return [(tool.start, tool.end, "process")]
    if tool.name == PTC_TOOL_NAME and tool.nested:
        waits: list[tuple[float, float]] = []
        others: list[tuple[float, float]] = []
        for nested in tool.nested:
            if nested.start_offset_ms is None or nested.duration_ms is None:
                continue
            start = tool.start + nested.start_offset_ms / 1000
            end = min(tool.end, start + nested.duration_ms / 1000)
            if end > start:
                (waits if nested.process_wait else others).append((start, end))
        pure_waits = [
            piece
            for interval in _merge_intervals(waits)
            for piece in _subtract_intervals(interval, others)
        ]
        if pure_waits:
            spans: list[_Span] = [(start, end, "process") for start, end in pure_waits]
            spans.extend(
                (start, end, "tools")
                for start, end in _subtract_intervals((tool.start, tool.end), pure_waits)
            )
            return spans
    return [(tool.start, tool.end, "tools")]


def _attribute_wall_time(spans: Sequence[_Span]) -> dict[Phase, float]:
    """Sweep the span edges, giving each slice to its highest-priority active phase."""
    totals: dict[Phase, float] = dict.fromkeys(PHASES, 0.0)
    bounds = sorted({edge for start, end, _phase in spans for edge in (start, end)})
    for low, high in pairwise(bounds):
        active = {phase for start, end, phase in spans if start < high and end > low}
        phase: Phase = next((p for p in _PRIORITY if p in active), "other")
        totals[phase] += high - low
    return totals


def compute_turn_perf(
    turn_messages: Sequence[PromptMessageExtended] = (),
    turn_usage: Sequence[TurnUsage] = (),
    *,
    burst_ms: float = DEFAULT_BURST_MS,
) -> TurnPerfSummary:
    """Summarise one turn's timing.

    ``turn_messages`` is preferred because only history shares one clock between
    model calls and tool runs; ``turn_usage`` (calls only) is the fallback when no
    messages are supplied. A turn without timed calls yields an empty summary.
    """
    calls, tools = _record_from_messages(turn_messages) if turn_messages else ([], [])
    if not turn_messages:
        calls = _calls_from_usage(turn_usage)
    if not calls:
        return TurnPerfSummary()
    calls.sort(key=lambda call: call.start)

    spans: list[_Span] = []
    pool_tokens = 0
    pool_ms = 0.0
    pool_calls = 0
    for call in calls:
        gen = call.gen_ms(burst_ms)
        split = call.end - (gen or 0.0) / 1000
        spans.append((call.start, split, "wait"))
        if split < call.end:
            spans.append((split, call.end, "stream"))
        if gen and call.tokens:
            pool_tokens += call.tokens
            pool_ms += gen
            pool_calls += 1
    for tool in tools:
        spans.extend(_tool_spans(tool))
    phases = _attribute_wall_time(spans)

    streamed = [call.first_activity_ms / 1000 for call in calls if call.ttft_ms is not None]
    return TurnPerfSummary(
        wall_s=sum(phases.values()),
        call_count=len(calls),
        wait_s=phases["wait"],
        stream_s=phases["stream"],
        tools_s=phases["tools"],
        process_s=phases["process"],
        other_s=phases["other"],
        ttft_s=streamed[0] if streamed else None,
        ttft_min_s=min(streamed) if streamed else None,
        ttft_max_s=max(streamed) if streamed else None,
        tok_per_s=pool_tokens / pool_ms * 1000 if pool_ms else None,
        tok_per_s_coverage=(pool_calls, len(calls)) if pool_ms else None,
    )
