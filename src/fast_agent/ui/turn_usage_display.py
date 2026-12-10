"""Compact post-turn usage rendering."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from rich.markup import escape
from rich.text import Text

from fast_agent.ui.console import console
from fast_agent.ui.progress_display import progress_display
from fast_agent.utils.time import format_two_unit_duration

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fast_agent.command_actions.models import PluginCommandActionImage
    from fast_agent.config import TerminalImageSettings


@dataclass(frozen=True, slots=True)
class CacheTTLExpiry:
    expires_at: float


@dataclass(frozen=True, slots=True)
class CacheTTLMinimum:
    seconds: int


type CacheTTLDisplay = CacheTTLExpiry | CacheTTLMinimum


type ReceiptCostStatus = Literal["priced", "partial", "unpriced", "free"]
type ReceiptRole = Literal["edge", "muted", "text", "warn", "critical", "fail"]
type ReceiptSegment = tuple[str, ReceiptRole]

_SESSION_COST_EPSILON = 0.005


@dataclass(frozen=True, slots=True)
class TurnUsageDisplay:
    """UI projection of canonical usage consumed by one user-initiated turn."""

    input_tokens: int
    output_tokens: int
    tool_calls: int
    cache_percentage: float | None
    cache_write_tokens: int | None
    context_percentage: float | None
    cache_ttl: CacheTTLDisplay | None
    wall_time_s: float | None = None
    cost_usd: float | None = None
    cost_status: ReceiptCostStatus = "unpriced"
    cost_is_approx: bool = False
    session_cost_usd: float | None = None
    session_cost_status: ReceiptCostStatus = "unpriced"
    session_cost_is_approx: bool = False


@dataclass(frozen=True, slots=True)
class NamedTurnUsageDisplay:
    name: str
    usage: TurnUsageDisplay


# ----------------------------------------------------------------------
# Shared "R2 words" receipt vocabulary (classic and live surfaces)
# ----------------------------------------------------------------------


def format_receipt_tokens(count: int) -> str:
    """Compact token count (``179``, ``133.9k``, ``2.9M``)."""
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


def format_receipt_duration(seconds: float) -> str:
    """Compact receipt duration (``420ms``, ``5.0s``, ``12s``, ``6m02s``)."""
    if seconds < 1.0:
        return f"{max(1, round(seconds * 1000))}ms"
    if seconds < 9.95:
        return f"{seconds:.1f}s"
    whole = round(seconds)
    if whole < 60:
        return f"{whole}s"
    mins, secs = divmod(whole, 60)
    if mins < 60:
        return f"{mins}m{secs:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h{mins:02d}m"


def format_receipt_cache_percentage(percentage: float) -> str:
    if 99.5 <= percentage < 100:
        return ">99%"
    return f"{percentage:.0f}%"


def receipt_money_segments(
    amount: float | None,
    status: ReceiptCostStatus,
    is_approx: bool = False,
    accruing: bool = False,
    *,
    ascii_only: bool = False,
) -> list[ReceiptSegment]:
    """Styled ``[≥][≈]$X.XX[+]`` pieces; empty when the amount is unpriced."""
    if status == "free":
        return [("free", "text")]
    if status == "unpriced" or amount is None:
        return []
    segments: list[ReceiptSegment] = []
    if status == "partial":
        segments.append((">=" if ascii_only else "≥", "warn"))
    approx = ("~" if ascii_only else "≈") if is_approx else ""
    value = "<$0.01" if 0 < amount < 0.01 else f"${amount:.2f}"
    segments.append((f"{approx}{value}", "text"))
    if accruing:
        segments.append(("+", "warn"))
    return segments


def format_receipt_money(
    amount: float | None,
    status: ReceiptCostStatus,
    is_approx: bool = False,
    accruing: bool = False,
    *,
    ascii_only: bool = False,
) -> str | None:
    """Plain ``[≥][≈]$X.XX[+]`` / ``free``; ``None`` (never ``$0.00``) when unpriced."""
    segments = receipt_money_segments(amount, status, is_approx, accruing, ascii_only=ascii_only)
    return "".join(text for text, _ in segments) or None


def receipt_cost_groups(
    *,
    cost_usd: float | None,
    cost_status: ReceiptCostStatus,
    cost_is_approx: bool = False,
    session_cost_usd: float | None = None,
    session_cost_status: ReceiptCostStatus = "unpriced",
    session_cost_is_approx: bool = False,
    accruing: bool = False,
    include_session: bool = True,
    show_unpriced: bool = False,
    ascii_only: bool = False,
    turn_breakdown: Sequence[ReceiptSegment] = (),
) -> list[list[ReceiptSegment]]:
    """Turn + session cost as separator-joined groups (``$0.05 of $0.94``, ``free`` · ``$0.94 session``)."""
    turn = receipt_money_segments(
        cost_usd, cost_status, cost_is_approx, accruing, ascii_only=ascii_only
    )
    session_valid = (
        include_session
        and session_cost_usd is not None
        and session_cost_usd > 0
        and session_cost_status in ("priced", "partial")
    )
    if not turn:
        if session_valid:
            # The session total is a floor: this turn contributed an unknown amount.
            session = receipt_money_segments(
                session_cost_usd,
                session_cost_status,
                session_cost_is_approx,
                True,
                ascii_only=ascii_only,
            )
            return [[*session, (" session", "muted")]]
        return [[("unpriced", "muted")]] if show_unpriced else []

    turn_full = [*turn, *turn_breakdown] if turn_breakdown else turn
    if not session_valid or session_cost_usd is None:
        return [turn_full]
    session = receipt_money_segments(
        session_cost_usd,
        session_cost_status,
        session_cost_is_approx,
        accruing,
        ascii_only=ascii_only,
    )
    if cost_status == "free":
        return [turn_full, [*session, (" session", "muted")]]
    if session_cost_usd > (cost_usd or 0.0) + _SESSION_COST_EPSILON:
        return [[*turn_full, (" of ", "muted"), *session]]
    return [turn_full]


def turn_usage_receipt_segments(usage: TurnUsageDisplay) -> list[ReceiptSegment]:
    """R2 words fields for a classic turn (no leading rule): ``5.0s · 2 tools · 1.5k in, …``."""
    fields: list[list[ReceiptSegment]] = []
    if usage.wall_time_s is not None and usage.wall_time_s > 0:
        fields.append([(format_receipt_duration(usage.wall_time_s), "text")])
    if usage.tool_calls > 0:
        fields.append(
            [
                (str(usage.tool_calls), "text"),
                (" tool" if usage.tool_calls == 1 else " tools", "muted"),
            ]
        )
    in_field: list[ReceiptSegment] = [
        (format_receipt_tokens(usage.input_tokens), "text"),
        (" in", "muted"),
    ]
    if usage.cache_percentage is not None:
        in_field += [
            (", ", "muted"),
            (format_receipt_cache_percentage(usage.cache_percentage), "text"),
            (" cached", "muted"),
        ]
    if usage.cache_write_tokens:
        in_field += [
            (", ", "muted"),
            (format_receipt_tokens(usage.cache_write_tokens), "text"),
            (" cache write", "muted"),
        ]
    fields.append(in_field)
    fields.append([(format_receipt_tokens(usage.output_tokens), "text"), (" out", "muted")])
    if usage.context_percentage is not None:
        fields.append([("ctx ", "muted"), (f"{usage.context_percentage:.0f}%", "text")])
    if isinstance(usage.cache_ttl, CacheTTLExpiry):
        expiry = datetime.fromtimestamp(usage.cache_ttl.expires_at).strftime("%H:%M")
        fields.append([("cache ttl ", "muted"), (expiry, "text")])
    elif isinstance(usage.cache_ttl, CacheTTLMinimum):
        fields.append(
            [
                ("cache ttl ", "muted"),
                (f"{format_two_unit_duration(usage.cache_ttl.seconds)}+", "text"),
            ]
        )
    fields.extend(
        receipt_cost_groups(
            cost_usd=usage.cost_usd,
            cost_status=usage.cost_status,
            cost_is_approx=usage.cost_is_approx,
            session_cost_usd=usage.session_cost_usd,
            session_cost_status=usage.session_cost_status,
            session_cost_is_approx=usage.session_cost_is_approx,
        )
    )
    segments: list[ReceiptSegment] = []
    for index, field in enumerate(fields):
        if index:
            segments.append((" · ", "muted"))
        segments.extend(field)
    return segments


_CLASSIC_ROLE_MARKUP: dict[ReceiptRole, str | None] = {
    "edge": "dim",
    "muted": "dim",
    "text": None,
    "warn": "dim yellow",
    "critical": "dim red",
    "fail": "red",
}


def _segments_markup(segments: Sequence[ReceiptSegment]) -> str:
    """Serialize segments to Rich markup, merging adjacent runs that share a style."""
    out: list[str] = []
    run_style: str | None = None
    run: list[str] = []

    def flush() -> None:
        if not run:
            return
        body = escape("".join(run))
        out.append(f"[{run_style}]{body}[/{run_style}]" if run_style else body)
        run.clear()

    for text, role in segments:
        style = _CLASSIC_ROLE_MARKUP[role]
        if style != run_style:
            flush()
            run_style = style
        run.append(text)
    flush()
    return "".join(out)


def format_turn_usage(usage: TurnUsageDisplay) -> str:
    """R2 words usage fields as Rich markup (``133.9k in, 99% cached · 179 out · ctx 13%``)."""
    return _segments_markup(turn_usage_receipt_segments(usage))


def format_regular_turn_usage(usage: TurnUsageDisplay) -> str:
    return _segments_markup([(" ─ ", "edge"), *turn_usage_receipt_segments(usage)])


def _render_turn_usage(line: str) -> Text:
    """Parse usage markup without Rich's automatic repr highlighting."""
    return Text.from_markup(line)


def format_regular_turn_usage_with_subagents(
    usage: TurnUsageDisplay,
    subagent_usage: TurnUsageDisplay,
) -> list[str]:
    return [
        format_regular_turn_usage(usage),
        _segments_markup(
            [("   ⑂ subagents ", "muted"), *turn_usage_receipt_segments(subagent_usage)]
        ),
    ]


def format_parallel_turn_usage(children: Sequence[NamedTurnUsageDisplay]) -> list[str]:
    total_input = sum(child.usage.input_tokens for child in children)
    cache_percentages = [child.usage.cache_percentage for child in children]
    cache_percentage = None
    if total_input > 0 and all(value is not None for value in cache_percentages):
        cached_tokens = sum(
            child.usage.input_tokens * child.usage.cache_percentage / 100
            for child in children
            if child.usage.cache_percentage is not None
        )
        cache_percentage = cached_tokens / total_input * 100
    cache_writes = [child.usage.cache_write_tokens for child in children]
    cache_write_tokens = (
        sum(value for value in cache_writes if value is not None)
        if all(value is not None for value in cache_writes)
        else None
    )

    total = TurnUsageDisplay(
        input_tokens=total_input,
        output_tokens=sum(child.usage.output_tokens for child in children),
        tool_calls=sum(child.usage.tool_calls for child in children),
        cache_percentage=cache_percentage,
        cache_write_tokens=cache_write_tokens,
        context_percentage=None,
        cache_ttl=None,
    )
    lines = [
        _segments_markup(
            [(" ─ ", "edge"), ("parallel · ", "muted"), *turn_usage_receipt_segments(total)]
        )
    ]
    lines.extend(
        _segments_markup(
            [(f"   ⑂ {child.name} ", "muted"), *turn_usage_receipt_segments(child.usage)]
        )
        for child in children
    )
    return lines


def display_regular_turn_usage(usage: TurnUsageDisplay) -> None:
    with progress_display.paused():
        console.print()
        console.print(_render_turn_usage(format_regular_turn_usage(usage)))


def display_regular_turn_usage_with_subagents(
    usage: TurnUsageDisplay,
    subagent_usage: TurnUsageDisplay,
) -> None:
    with progress_display.paused():
        console.print()
        for line in format_regular_turn_usage_with_subagents(usage, subagent_usage):
            console.print(_render_turn_usage(line))


def display_parallel_turn_usage(children: Sequence[NamedTurnUsageDisplay]) -> None:
    with progress_display.paused():
        for line in format_parallel_turn_usage(children):
            console.print(_render_turn_usage(line))


def display_plugin_post_user_turn(line: str) -> None:
    """Render one trusted Rich-markup line returned by a display plugin."""
    with progress_display.paused():
        console.print(_render_turn_usage(line))


def display_plugin_post_user_turn_images(
    images: Sequence[PluginCommandActionImage],
    *,
    settings: TerminalImageSettings | None,
) -> None:
    """Render terminal images returned by a post-user-turn display plugin."""
    from fast_agent.ui.terminal_images import render_plugin_command_images_for_settings

    renderable = render_plugin_command_images_for_settings(settings, images)
    if renderable is None:
        return
    with progress_display.paused():
        console.print()
        console.print(renderable)
