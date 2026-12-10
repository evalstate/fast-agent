from datetime import datetime

from fast_agent.ui.turn_usage_display import (
    CacheTTLExpiry,
    NamedTurnUsageDisplay,
    TurnUsageDisplay,
    _render_turn_usage,
    format_parallel_turn_usage,
    format_receipt_money,
    format_regular_turn_usage,
    format_regular_turn_usage_with_subagents,
)


def _usage(
    *,
    input_tokens: int,
    output_tokens: int,
    tool_calls: int = 0,
    cache_percentage: float | None = None,
    cache_write_tokens: int | None = None,
    context_percentage: float | None = None,
    cache_ttl: CacheTTLExpiry | None = None,
) -> TurnUsageDisplay:
    return TurnUsageDisplay(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tool_calls=tool_calls,
        cache_percentage=cache_percentage,
        cache_write_tokens=cache_write_tokens,
        context_percentage=context_percentage,
        cache_ttl=cache_ttl,
    )


def test_regular_turn_usage_uses_compact_detail_hierarchy() -> None:
    expiry = datetime(2030, 1, 1, 14, 32).timestamp()

    rendered = format_regular_turn_usage(
        _usage(
            input_tokens=1_234_567,
            output_tokens=12_345,
            tool_calls=3,
            cache_percentage=82,
            cache_write_tokens=1_200,
            context_percentage=14.2,
            cache_ttl=CacheTTLExpiry(expires_at=expiry),
        )
    )

    assert (
        rendered == "[dim] ─ [/dim]3[dim] tools · [/dim]1.2M[dim] in, [/dim]82%"
        "[dim] cached, [/dim]1.2k[dim] cache write · [/dim]12.3k[dim] out · ctx [/dim]14%"
        "[dim] · cache ttl [/dim]14:32"
    )
    assert (
        _render_turn_usage(rendered).plain
        == " ─ 3 tools · 1.2M in, 82% cached, 1.2k cache write · 12.3k out · ctx 14%"
        " · cache ttl 14:32"
    )


def test_turn_usage_rendering_does_not_auto_highlight_numbers() -> None:
    rendered = _render_turn_usage(
        format_regular_turn_usage(_usage(input_tokens=2_200_000, output_tokens=20))
    )

    assert rendered.plain == " ─ 2.2M in · 20 out"
    number_start = rendered.plain.index("2.2M")
    number_end = number_start + len("2.2M")
    # Quantities stay in the default foreground: only the words around them are dimmed.
    assert not [
        span for span in rendered.spans if span.start < number_end and span.end > number_start
    ]
    assert {str(span.style) for span in rendered.spans} == {"dim"}


def test_regular_turn_usage_includes_delegated_breakdown() -> None:
    lines = format_regular_turn_usage_with_subagents(
        _usage(
            input_tokens=400,
            output_tokens=30,
            tool_calls=3,
            cache_percentage=80,
            context_percentage=5.3,
        ),
        _usage(
            input_tokens=300,
            output_tokens=20,
            tool_calls=2,
            cache_percentage=90,
        ),
    )

    assert len(lines) == 2
    assert _render_turn_usage(lines[0]).plain == (
        " ─ 3 tools · 400 in, 80% cached · 30 out · ctx 5%"
    )
    assert _render_turn_usage(lines[1]).plain == (
        "   ⑂ subagents 2 tools · 300 in, 90% cached · 20 out"
    )


def test_parallel_turn_usage_weights_cache_percentage_by_input_tokens() -> None:
    lines = format_parallel_turn_usage(
        [
            NamedTurnUsageDisplay(
                name="one",
                usage=_usage(
                    input_tokens=100,
                    output_tokens=10,
                    cache_percentage=50,
                    cache_write_tokens=10,
                ),
            ),
            NamedTurnUsageDisplay(
                name="two",
                usage=_usage(
                    input_tokens=300,
                    output_tokens=20,
                    cache_percentage=25,
                    cache_write_tokens=20,
                ),
            ),
        ]
    )

    plain = [_render_turn_usage(line).plain for line in lines]
    assert plain == [
        " ─ parallel · 400 in, 31% cached, 30 cache write · 30 out",
        "   ⑂ one 100 in, 50% cached, 10 cache write · 10 out",
        "   ⑂ two 300 in, 25% cached, 20 cache write · 20 out",
    ]


def test_cache_percentage_only_shows_100_when_exact() -> None:
    almost_all = format_regular_turn_usage(
        _usage(input_tokens=454_471, output_tokens=20, cache_percentage=99.9)
    )
    all_cached = format_regular_turn_usage(
        _usage(input_tokens=454_471, output_tokens=20, cache_percentage=100)
    )

    assert ", [/dim]>99%[dim] cached" in almost_all
    assert ", [/dim]100%[dim] cached" in all_cached


def test_regular_turn_usage_reads_duration_and_cost_in_r2_order() -> None:
    usage = TurnUsageDisplay(
        input_tokens=133_900,
        output_tokens=179,
        tool_calls=2,
        cache_percentage=99.0,
        cache_write_tokens=None,
        context_percentage=13.0,
        cache_ttl=None,
        wall_time_s=5.0,
        cost_usd=0.05,
        cost_status="priced",
        session_cost_usd=0.94,
        session_cost_status="priced",
    )

    assert _render_turn_usage(format_regular_turn_usage(usage)).plain == (
        " ─ 5.0s · 2 tools · 133.9k in, 99% cached · 179 out · ctx 13% · $0.05 of $0.94"
    )


def test_unpriced_turn_never_renders_a_zero_dollar_cost() -> None:
    rendered = format_regular_turn_usage(_usage(input_tokens=100, output_tokens=20))

    assert "$" not in rendered
    assert format_receipt_money(None, "unpriced") is None
    assert format_receipt_money(0.0, "unpriced") is None


def test_receipt_money_marks_partial_approximate_accruing_and_tiny_amounts() -> None:
    assert format_receipt_money(0.004, "priced") == "<$0.01"
    assert format_receipt_money(1.836, "partial", True, True) == "≥≈$1.84+"
    assert format_receipt_money(1.836, "partial", True, True, ascii_only=True) == ">=~$1.84+"
    assert format_receipt_money(12.0, "free") == "free"


def test_plugin_agent_names_with_markup_are_escaped_in_parallel_usage() -> None:
    lines = format_parallel_turn_usage(
        [NamedTurnUsageDisplay(name="a[bold]b", usage=_usage(input_tokens=1, output_tokens=1))]
    )

    assert _render_turn_usage(lines[1]).plain == "   ⑂ a[bold]b 1 in · 1 out"
