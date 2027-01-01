"""Compact cost formatting for terminal status and the Live cost inspector."""

from __future__ import annotations


def format_cost(amount: float | None, status: str = "priced", approx: bool = False) -> str:
    if amount is None or status == "unpriced":
        return "unpriced"
    if status == "partial" and amount == 0:
        return "unpriced"
    if status == "free" or amount == 0:
        return "free"
    prefix = ("≥" if status == "partial" else "") + ("≈" if approx else "")
    # Preserve small per-call prices instead of reporting $0.000.
    value = "<$0.0001" if amount < 0.0001 else f"${amount:.4f}"
    return prefix + value
