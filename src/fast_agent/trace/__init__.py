"""Optional native execution tracing. No ATIF SDK import until capture starts."""

from fast_agent.trace.runtime import (
    Capture,
    TraceError,
    action,
    background,
    capture_run,
    child,
    compacted,
    enabled,
    input_message,
    invocation,
    model_returned,
    note,
    note_changed,
    observation,
    observation_snapshot,
    outcome,
)

__all__ = [
    "Capture",
    "TraceError",
    "action",
    "background",
    "capture_run",
    "child",
    "compacted",
    "enabled",
    "input_message",
    "invocation",
    "model_returned",
    "note",
    "note_changed",
    "observation",
    "observation_snapshot",
    "outcome",
]
