from fast_agent.ui.turn_usage_display import (
    format_receipt_cache_percentage,
    format_receipt_money,
    format_receipt_tokens,
)


def test_compact_receipt_tokens() -> None:
    assert format_receipt_tokens(179) == "179"
    assert format_receipt_tokens(12_345) == "12.3k"
    assert format_receipt_tokens(1_234_567) == "1.2M"


def test_cache_percentage_only_shows_100_when_exact() -> None:
    assert format_receipt_cache_percentage(99.9) == ">99%"
    assert format_receipt_cache_percentage(100) == "100%"


def test_unpriced_turn_never_renders_a_zero_dollar_cost() -> None:
    assert format_receipt_money(None, "unpriced") is None
    assert format_receipt_money(0.0, "unpriced") is None


def test_receipt_money_marks_partial_approximate_accruing_and_tiny_amounts() -> None:
    assert format_receipt_money(0.004, "priced") == "<$0.01"
    assert format_receipt_money(1.836, "partial", True, True) == "≥≈$1.84+"
    assert format_receipt_money(1.836, "partial", True, True, ascii_only=True) == ">=~$1.84+"
    assert format_receipt_money(12.0, "free") == "free"
