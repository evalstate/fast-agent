"""Live receipt fields and console output for post-turn plugins."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from rich.text import Text

from fast_agent.ui.console import console
from fast_agent.ui.progress_display import progress_display

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fast_agent.command_actions.models import PluginCommandActionImage
    from fast_agent.config import TerminalImageSettings


type ReceiptCostStatus = Literal["priced", "partial", "unpriced", "free"]
type ReceiptRole = Literal["edge", "muted", "text", "warn", "critical", "fail"]
type ReceiptSegment = tuple[str, ReceiptRole]

_SESSION_COST_EPSILON = 0.005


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


def display_plugin_post_user_turn(line: str) -> None:
    """Render one trusted Rich-markup line returned by a display plugin."""
    with progress_display.paused():
        console.print(Text.from_markup(line))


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
