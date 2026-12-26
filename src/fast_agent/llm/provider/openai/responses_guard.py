"""Replay boundaries for Responses. Only the normalized wire copy may receive a hint."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fast_agent.llm.repetition import RepetitionError, repetition_replay_allowed

if TYPE_CHECKING:
    from fast_agent.llm.usage_tracking import RequestUsage


def guarded_arguments(arguments: dict[str, Any], usage: RequestUsage | None) -> dict[str, Any]:
    """Check the final SSE body or WS plan, including server-side continuations."""
    if usage is None or usage.guard is None:
        return arguments
    guard = usage.guard
    extra = arguments.get("extra_body") or {}
    items = arguments.get("input")
    tools = list(arguments.get("tools") or ())
    # Responses Lite carries declarations in the input instead of top-level tools.
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and item.get("type") == "additional_tools":
                tools.extend(item.get("tools") or ())

    guard.unsafe_replay = (
        not repetition_replay_allowed()
        or not isinstance(items, list)
        or any(key in extra for key in ("input", "model", "tools", "tool_choice", "instructions"))
        or any(
            body.get(key)
            for body in (arguments, extra)
            for key in ("previous_response_id", "conversation", "background", "store", "plugins")
        )
        or any(
            not isinstance(tool, dict)
            or tool.get("type") not in {"function", "custom"}
            or tool.get("execution") == "server"
            for tool in tools
        )
    )
    guard.length_request_skip = None
    if guard.unsafe_replay:
        guard.length_request_skip = "unsafe_replay"
    elif not tools or arguments.get("tool_choice") == "none":
        guard.length_request_skip = "no_tools"
    elif (
        arguments.get("max_output_tokens") not in (None, guard.catalog_output_limit)
        or extra.get("max_output_tokens") is not None
        or any(
            body.get(key) is not None
            for body in (arguments, extra)
            for key in ("max_tokens", "max_completion_tokens")
        )
    ):
        guard.length_request_skip = "explicit_limit"
    elif any(
        body.get("response_format") is not None
        or (isinstance(body.get("text"), dict) and body["text"].get("format") is not None)
        for body in (arguments, extra)
    ):
        guard.length_request_skip = "structured"

    if guard.last_rejected_id and guard.unsafe_replay:
        raise RepetitionError("repetition_unsafe_replay", "unsafe Responses request")
    usage.guard_dispatched()
    if not guard.hint:
        return arguments
    assert isinstance(items, list)
    note = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": guard.hint}],
    }
    return {**arguments, "input": [*items, note]}
