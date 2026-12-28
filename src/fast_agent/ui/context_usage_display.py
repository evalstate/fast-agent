"""Shared compact context-usage helpers for UI surfaces."""

from __future__ import annotations

import math
from typing import Literal, Protocol

from fast_agent.utils.numeric import (
    finite_number_or_none,
    nonnegative_number_or_none,
    positive_number_or_none,
)

type ContextSeverity = Literal["normal", "warn", "critical"]
type CostStatus = Literal["priced", "partial", "unpriced", "free"]

CONTEXT_WARN_REL_THRESHOLD: float = 0.75
CONTEXT_CRITICAL_REL_THRESHOLD: float = 0.95
DEFAULT_COMPACTION_TRIGGER_FRACTION: float = 0.85


class ContextUsageAccumulator(Protocol):
    @property
    def context_window_size(self) -> int | float | None: ...

    @property
    def current_context_tokens(self) -> int | float | None: ...


def normalize_context_usage_percent(value: object) -> float | None:
    number = finite_number_or_none(value)
    if number is None:
        return None
    return float(number)


def _positive_number_or_fallback(
    value: object,
    fallback: int | float | None,
) -> int | float | None:
    number = positive_number_or_none(value)
    return number if number is not None else positive_number_or_none(fallback)


def resolve_context_usage_percent(
    *,
    context_pct: float | None,
    usage_accumulator: ContextUsageAccumulator | None,
    fallback_window_size: int | float | None = None,
) -> float | None:
    """Resolve context usage percent from an accumulator when needed."""
    if context_pct is not None or usage_accumulator is None:
        return context_pct

    try:
        raw_window_size = usage_accumulator.context_window_size
        raw_current_context_tokens = usage_accumulator.current_context_tokens
    except AttributeError:
        return None

    window_size = _positive_number_or_fallback(raw_window_size, fallback_window_size)
    if window_size is None:
        return None

    current_context_tokens = nonnegative_number_or_none(raw_current_context_tokens)
    if current_context_tokens is None:
        return None
    return (current_context_tokens / window_size) * 100


def format_compact_context_usage_percent(pct: float | None) -> str | None:
    """Format context usage with stable width for compact displays."""
    if pct is None or not math.isfinite(pct):
        return None

    safe_pct = max(pct, 0.0)
    if safe_pct >= 100.0:
        return "100%+"
    if safe_pct < 10.0:
        return f"{min(safe_pct, 9.99):.2f}%"
    return f"{min(safe_pct, 99.9):.1f}%"


def resolve_compaction_trigger_fraction(
    *,
    context_window: int | float | None = None,
    compaction_trigger_tokens: int | float | None = None,
    compaction_auto: bool = True,
    default_fraction: float = DEFAULT_COMPACTION_TRIGGER_FRACTION,
) -> float | None:
    """Return the compaction trigger position as a fraction ``(0, 1]`` of window, or ``None`` if off."""
    if not compaction_auto:
        return None
    win = positive_number_or_none(context_window)
    trig = positive_number_or_none(compaction_trigger_tokens)
    if win is not None and trig is not None:
        return max(0.01, min(1.0, float(trig) / float(win)))
    return max(0.01, min(1.0, float(default_fraction)))


def resolve_context_relative_ratio(
    *,
    context_used_pct: float | None = None,
    context_tokens: int | float | None = None,
    context_window: int | float | None = None,
    compaction_trigger_tokens: int | float | None = None,
    compaction_auto: bool = True,
    default_fraction: float = DEFAULT_COMPACTION_TRIGGER_FRACTION,
) -> float | None:
    """Return usage relative to the compaction trigger (or raw window when auto-compaction is off)."""
    tok = nonnegative_number_or_none(context_tokens)
    win = positive_number_or_none(context_window)
    trig = positive_number_or_none(compaction_trigger_tokens)
    pct = normalize_context_usage_percent(context_used_pct)
    if pct is None and tok is not None and win is not None:
        pct = (float(tok) / float(win)) * 100.0

    if not compaction_auto:
        return (max(0.0, pct) / 100.0) if pct is not None else None

    if tok is not None and trig is not None and (pct is None or tok > 0 or pct == 0.0):
        return max(0.0, float(tok) / float(trig))

    if pct is None:
        return None

    frac = resolve_compaction_trigger_fraction(
        context_window=win,
        compaction_trigger_tokens=trig,
        compaction_auto=compaction_auto,
        default_fraction=default_fraction,
    )
    if frac is None or frac <= 0:
        return max(0.0, pct) / 100.0
    return max(0.0, (pct / 100.0) / frac)


def resolve_context_severity(
    *,
    context_used_pct: float | None = None,
    context_tokens: int | float | None = None,
    context_window: int | float | None = None,
    compaction_trigger_tokens: int | float | None = None,
    compaction_auto: bool = True,
    warn_threshold: float = CONTEXT_WARN_REL_THRESHOLD,
    critical_threshold: float = CONTEXT_CRITICAL_REL_THRESHOLD,
) -> ContextSeverity:
    """Classify context headroom relative to compaction trigger (``normal``, ``warn``, ``critical``)."""
    rel = resolve_context_relative_ratio(
        context_used_pct=context_used_pct,
        context_tokens=context_tokens,
        context_window=context_window,
        compaction_trigger_tokens=compaction_trigger_tokens,
        compaction_auto=compaction_auto,
    )
    if rel is None:
        return "normal"
    if rel >= critical_threshold:
        return "critical"
    if rel >= warn_threshold:
        return "warn"
    return "normal"
