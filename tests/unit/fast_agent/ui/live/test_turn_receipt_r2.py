"""Behavior of the R2 words end-of-turn receipt and plugin post-turn lines."""

from __future__ import annotations

import io
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import (
    AssistantProseItem,
    DelegatedReceiptEntry,
    PluginPostTurnItem,
    SessionActivityStore,
    TurnReceiptItem,
    TurnRecord,
    UserPromptItem,
)
from fast_agent.ui.live.renderers import render_item_parts
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer, strip_ansi
from fast_agent.ui.live.styles import ASCII_GLYPHS, UNICODE_GLYPHS, resolve_style
from fast_agent.ui.live.widgets import TurnReceiptWidget, build_item_widget

if TYPE_CHECKING:
    from rich.text import Text

    from fast_agent.ui.live.styles import DisclosureLevel


def _receipt(**overrides: Any) -> TurnReceiptItem:
    fields: dict[str, Any] = {
        "item_id": "r1",
        "turn_id": "t1",
        "wall_time_s": 5.0,
        "input_tokens": 133_900,
        "cached_input_tokens": 132_561,
        "cache_hit_pct": 99.0,
        "output_tokens": 179,
        "context_used_pct": 13.0,
        "cost_usd": 0.05,
        "cost_status": "priced",
        "session_cost_usd": 0.94,
        "session_cost_status": "priced",
    }
    fields.update(overrides)
    return TurnReceiptItem(**fields)


def _texts(
    item: TurnReceiptItem | PluginPostTurnItem,
    *,
    cols: int = 100,
    disclosure: DisclosureLevel = "minimal",
    ascii_only: bool = False,
    no_color: bool = True,
) -> list[Text]:
    parts = render_item_parts(
        item,
        cols=cols,
        detail=disclosure,
        glyphs=ASCII_GLYPHS if ascii_only else UNICODE_GLYPHS,
        no_color=no_color,
    )
    assert all(part.kind == "chrome" for part in parts)
    return [part.text for part in parts]


def _lines(item: TurnReceiptItem | PluginPostTurnItem, **kwargs: Any) -> list[str]:
    return [text.plain for text in _texts(item, **kwargs)]


def _style_of(text: Text, needle: str) -> str:
    start = text.plain.index(needle)
    end = start + len(needle)
    styles = {str(span.style) for span in text.spans if span.start <= start and span.end >= end}
    assert len(styles) == 1, f"{needle!r} styled by {styles}"
    return styles.pop()


def _style(name: str) -> str:
    return str(resolve_style(name, no_color=False))


def test_headline_reads_in_r2_word_order() -> None:
    assert _lines(_receipt(tool_calls=22)) == [
        " ─ 5.0s · 22 tools · 133.9k in, 99% cached · 179 out · ctx 13% · $0.05 of $0.94"
    ]
    assert _lines(_receipt(tool_calls=1, wall_time_s=0.0))[0].startswith(" ─ 1 tool · 133.9k in")
    assert "Last" not in _lines(_receipt())[0]


def test_none_disclosure_hides_receipt_entirely() -> None:
    assert _lines(_receipt(), disclosure="none") == []


def test_none_hides_supplemental_plugin_receipt_lines() -> None:
    plugin = PluginPostTurnItem(item_id="p1", turn_id="t1", text="plugin summary")
    assert _lines(plugin, disclosure="none") == []
    assert _lines(plugin, disclosure="minimal") == ["   plugin summary"]


def test_none_keeps_nonreceipt_renderer_at_minimal_semantics() -> None:
    prose = AssistantProseItem(item_id="a1", turn_id="t1", markdown_text="answer", finalized=True)
    minimal = render_item_parts(
        prose, cols=80, detail="minimal", glyphs=ASCII_GLYPHS, no_color=True
    )
    none = render_item_parts(prose, cols=80, detail="none", glyphs=ASCII_GLYPHS, no_color=True)
    assert [part.text.plain for part in none] == [part.text.plain for part in minimal]


@pytest.mark.asyncio
async def test_workbench_none_keeps_sandbox_widget_at_minimal_disclosure() -> None:
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.widgets import (
        MinimalRollupWidget,
        SandboxCellWidget,
    )
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("inspect", agent_name="agent")
    reducer.append_reasoning("thinking", agent_name="agent")
    reducer.seal_reasoning()
    reducer.start_sandbox_cell("sbx-1", code="print('ok')", agent_name="agent")
    reducer.finish_sandbox_cell("sbx-1", result_text="ok", is_error=False)
    reducer.end_turn(exit_code=0)
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="agent")

    async with app.run_test(size=(80, 24)):
        app.set_disclosure("none")
        rollup = app.query_one(MinimalRollupWidget)
        cell = app.query_one(SandboxCellWidget)
        assert rollup.display is True
        assert cell.display is False
        assert cell.disclosure == "minimal"


def test_ascii_glyphs_replace_rule_separator_and_money_markers() -> None:
    line = _lines(
        _receipt(cost_is_approx=True, session_cost_is_approx=True, cost_status="partial"),
        ascii_only=True,
    )[0]

    assert line == " - 5.0s . 133.9k in, 99% cached . 179 out . ctx 13% . >=~$0.05 of ~$0.94"
    assert line.isascii()


def test_durations_scale_from_milliseconds_to_minutes() -> None:
    assert _lines(_receipt(wall_time_s=0.42))[0].startswith(" ─ 420ms · ")
    assert _lines(_receipt(wall_time_s=12.2))[0].startswith(" ─ 12s · ")
    assert _lines(_receipt(wall_time_s=362.0))[0].startswith(" ─ 6m02s · ")


def test_cancelled_and_error_follow_the_duration() -> None:
    cancelled = _receipt(
        wall_time_s=12.0,
        cancelled=True,
        output_tokens=0,
        cost_status="unpriced",
        cost_usd=None,
        session_cost_usd=None,
    )
    assert _lines(cancelled) == [" ─ 12s · cancelled · 133.9k in, 99% cached · 0 out · ctx 13%"]

    failed = _texts(_receipt(error_summary="rate limited"), no_color=False)[0]
    assert failed.plain.startswith(" ─ 5.0s · rate limited · ")
    assert _style_of(failed, "rate limited") == _style("state.fail")
    assert _style_of(_texts(cancelled, no_color=False)[0], "cancelled") == _style("state.warn_dim")


def test_cache_percentage_wording() -> None:
    assert ", >99% cached" in _lines(_receipt(cache_hit_pct=99.7))[0]
    assert ", 100% cached" in _lines(_receipt(cache_hit_pct=100.0))[0]
    # A percentage without any cached tokens says nothing about the cache.
    assert "cached" not in _lines(_receipt(cached_input_tokens=0, cache_hit_pct=0.0))[0]
    busted = _receipt(cached_input_tokens=0, cache_hit_pct=0.0, cache_busted=True)
    assert "133.9k in, cache miss · " in _lines(busted)[0]


def test_low_cache_hit_is_the_only_coloured_cache_state() -> None:
    healthy = _texts(_receipt(), no_color=False)[0]
    assert _style_of(healthy, "99%") == _style("text")
    assert _style_of(healthy, " cached") == _style("muted")

    low = _texts(_receipt(cache_hit_pct=31.0, cached_input_tokens=41_000), no_color=False)[0]
    assert _style_of(low, ", 31% cached") == _style("state.warn_dim")

    busted = _texts(_receipt(cache_hit_pct=80.0, cache_busted=True), no_color=False)[0]
    assert _style_of(busted, ", 80% cached") == _style("state.warn_dim")


def test_quantities_use_default_text_and_words_are_muted() -> None:
    line = _texts(_receipt(tool_calls=2), no_color=False)[0]

    assert _style_of(line, " ─ ") == _style("code.edge")
    for quantity in ("5.0s", "133.9k", "179", "13%", "$0.05", "$0.94"):
        assert _style_of(line, quantity) == _style("text")
    for word in (" tools", " in", " out", "ctx ", " of ", " · "):
        assert _style_of(line, word) == _style("muted")


def test_context_severity_follows_compaction_headroom() -> None:
    normal = _texts(_receipt(context_used_pct=40.0), no_color=False)[0]
    assert _style_of(normal, "ctx ") == _style("muted")

    # 70% of the window is 82% of the way to an 85% auto-compaction trigger.
    warn = _texts(_receipt(context_used_pct=70.0), no_color=False)[0]
    assert _style_of(warn, "ctx 70%") == _style("state.warn_dim")

    critical = _texts(
        _receipt(
            context_used_pct=84.0,
            context_tokens_used=168_000,
            context_window_max=200_000,
            compaction_trigger_tokens=170_000,
        ),
        no_color=False,
    )[0]
    assert _style_of(critical, "ctx 84%") == _style("state.fail_dim")

    # Without auto-compaction the same 70% is measured against the whole window.
    manual = _texts(_receipt(context_used_pct=70.0, compaction_auto=False), no_color=False)[0]
    assert _style_of(manual, "ctx ") == _style("muted")


def test_cost_combinations() -> None:
    def cost(**overrides: Any) -> str:
        return _lines(_receipt(**overrides))[0].split("ctx 13%")[1]

    assert cost() == " · $0.05 of $0.94"
    assert cost(cost_is_approx=True, session_cost_is_approx=True) == " · ≈$0.05 of ≈$0.94"
    assert cost(cost_usd=1.84, session_cost_usd=4.10, cost_accruing=True) == " · $1.84+ of $4.10+"
    assert cost(cost_status="partial") == " · ≥$0.05 of $0.94"
    assert cost(cost_usd=0.004) == " · <$0.01 of $0.94"
    # First turn: the session total would only repeat the turn cost.
    assert cost(session_cost_usd=0.052) == " · $0.05"
    assert cost(session_cost_usd=None, session_cost_status="unpriced") == " · $0.05"
    assert cost(cost_status="free", cost_usd=0.0) == " · free · $0.94 session"
    assert cost(cost_status="free", cost_usd=0.0, session_cost_usd=None) == " · free"
    # An unpriced turn makes the session total a floor.
    assert cost(cost_status="unpriced", cost_usd=None) == " · $0.94+ session"


def test_unpriced_turns_never_show_a_zero_cost() -> None:
    unpriced = _receipt(
        cost_status="unpriced", cost_usd=0.0, session_cost_status="unpriced", session_cost_usd=0.0
    )

    for disclosure in ("minimal", "calm"):
        line = _lines(unpriced, disclosure=disclosure)[0]
        assert line.endswith("ctx 13%")
        assert "$" not in line
    assert _lines(unpriced, disclosure="detail")[0].endswith("ctx 13% · unpriced")


def test_accruing_and_partial_markers_are_warn_dim() -> None:
    line = _texts(
        _receipt(cost_status="partial", cost_accruing=True, session_cost_usd=None), no_color=False
    )[0]

    assert line.plain.endswith(" · ≥$0.05+")
    assert _style_of(line, "≥") == _style("state.warn_dim")
    assert _style_of(line, "+") == _style("state.warn_dim")
    assert _style_of(line, "$0.05") == _style("text")


def test_narrow_widths_shed_words_before_truncating() -> None:
    item = _receipt(tool_calls=22)

    assert _lines(item, cols=75) == [
        " ─ 5.0s · 22 tools · 133.9k in (99%) · 179 out · ctx 13% · $0.05 of $0.94"
    ]
    assert _lines(item, cols=64) == [
        " ─ 5.0s · 133.9k in (99%) · 179 out · ctx 13% · $0.05 of $0.94"
    ]
    # Below 52 columns the session total goes even when the turn has no tools to shed.
    assert _lines(_receipt(wall_time_s=0.0), cols=50) == [
        " ─ 133.9k in (99%) · 179 out · ctx 13% · $0.05"
    ]
    for cols in (20, 30, 40, 50, 64, 72, 100):
        for disclosure in ("minimal", "calm", "detail"):
            rich = _receipt(
                tool_calls=22,
                wait_s=1.0,
                stream_s=2.0,
                cache_write_tokens=10,
                delegated=(DelegatedReceiptEntry("hc", "impl-mcp", 0.71, "priced"),),
            )
            assert all(
                text.cell_len <= cols for text in _texts(rich, cols=cols, disclosure=disclosure)
            )


_PERF: dict[str, Any] = {
    "hop_count": 3,
    "wait_s": 1.2,
    "stream_s": 3.1,
    "tools_s": 0.42,
    "ttft_min_s": 0.4,
    "ttft_max_s": 1.1,
    "output_tok_per_s": 58.2,
}


def test_disclosure_tiers_add_perf_then_cache_lines() -> None:
    item = _receipt(cache_write_tokens=500, **_PERF)
    headline = " ─ 5.0s · 133.9k in, 99% cached · 179 out · ctx 13% · $0.05 of $0.94"
    perf = "   3 calls · wait 1.2s · stream 3.1s · tools 420ms · ttft 400ms–1.1s · 58 tok/s"

    assert _lines(item, disclosure="minimal") == [headline]
    assert _lines(item, disclosure="calm") == [headline, perf]
    assert _lines(item, disclosure="detail") == [
        headline,
        perf,
        "   cache 132.6k hit · 839 miss · 500 write",
    ]


def test_perf_line_omits_single_call_count_and_collapses_equal_ttft() -> None:
    item = _receipt(wait_s=0.8, ttft_min_s=0.8, ttft_max_s=0.8, process_s=0.0)

    assert _lines(item, disclosure="calm")[1] == "   wait 800ms · ttft 800ms"
    assert len(_lines(_receipt(), disclosure="calm")) == 1


def test_detail_reports_unpriced_calls_and_explicit_cache_misses() -> None:
    item = _receipt(unpriced_calls=1, uncached_input_tokens=1_339, **_PERF)

    lines = _lines(item, cols=120, disclosure="detail")
    assert lines[1].endswith(" · 58 tok/s · 1 of 3 calls unpriced")
    assert lines[2] == "   cache 132.6k hit · 1.3k miss"
    assert "unpriced" not in _lines(item, disclosure="calm")[1]


def test_single_delegate_renders_inline_option_b_parenthesized_sum() -> None:
    worker = _receipt(
        tool_calls=22,
        cost_usd=0.76,
        main_cost_usd=0.05,
        main_cost_status="priced",
        session_cost_usd=1.94,
        delegated=(DelegatedReceiptEntry("hc", "impl-mcp", 0.71, "priced"),),
    )
    subagent = _receipt(
        tool_calls=22,
        cost_usd=0.13,
        main_cost_usd=0.05,
        main_cost_status="priced",
        session_cost_usd=1.94,
        delegated=(DelegatedReceiptEntry("subagent", "explore", 0.08, "priced"),),
    )

    assert _lines(worker, cols=120) == [
        " ─ 5.0s · 22 tools · 133.9k in, 99% cached · 179 out · ctx 13% · $0.76 ($0.05 + 1 worker $0.71) of $1.94"
    ]
    assert _lines(subagent, cols=120, ascii_only=True) == [
        " - 5.0s . 22 tools . 133.9k in, 99% cached . 179 out . ctx 13% . $0.13 ($0.05 + 1 worker $0.08) of $1.94"
    ]


def test_multi_worker_option_b_sum_stays_one_line_without_worker_name_list() -> None:
    item = _receipt(
        cost_usd=17.81,
        cost_is_approx=True,
        main_cost_usd=1.35,
        main_cost_status="priced",
        main_cost_is_approx=True,
        session_cost_usd=22.22,
        session_cost_is_approx=True,
        delegated=(
            DelegatedReceiptEntry("hc", "impl-telemetry", 5.64, "priced", True),
            DelegatedReceiptEntry("hc", "impl-receipt", 3.84, "priced", True),
            DelegatedReceiptEntry("hc", "impl-statusbar", 3.21, "priced", True),
            DelegatedReceiptEntry("hc", "survey-a", 1.97, "priced", True),
            DelegatedReceiptEntry("subagent", "3 subagents", 1.80, "priced", True, count=3),
        ),
    )

    min_lines = _lines(item, cols=140, disclosure="minimal")
    assert len(min_lines) == 1
    assert min_lines[0].endswith("≈$17.81 (≈$1.35 + 7 workers ≈$16.46) of ≈$22.22")
    assert "⑂" not in min_lines[0]
    assert "impl-telemetry" not in min_lines[0]


def test_option_b_worker_breakdown_sheds_cleanly_on_narrow_terminals() -> None:
    item = _receipt(
        cost_usd=17.81,
        cost_is_approx=True,
        main_cost_usd=1.35,
        main_cost_status="priced",
        main_cost_is_approx=True,
        session_cost_usd=22.22,
        session_cost_is_approx=True,
        delegated=(DelegatedReceiptEntry("hc", "w0", 16.46, "priced", True, count=7),),
    )

    narrow = _lines(item, cols=68, disclosure="minimal")[0]
    assert "(≈$1.35" not in narrow
    assert "≈$17.81 of ≈$22.22" in narrow


def test_running_delegates_show_accruing_option_b_or_running_count() -> None:
    priced = _receipt(
        cost_usd=1.28,
        main_cost_usd=0.05,
        main_cost_status="priced",
        session_cost_usd=2.50,
        cost_accruing=True,
        delegated=(
            DelegatedReceiptEntry("hc", "impl-mcp", 0.71, "priced", running=True),
            DelegatedReceiptEntry("hc", "impl-a2a", 0.52, "priced", running=True),
        ),
    )
    just_launched = _receipt(
        cost_usd=0.05,
        main_cost_usd=0.05,
        main_cost_status="priced",
        session_cost_usd=0.94,
        cost_accruing=True,
        delegated=(
            DelegatedReceiptEntry("hc", "impl-mcp", running=True),
            DelegatedReceiptEntry("hc", "impl-a2a", running=True),
        ),
    )

    assert _lines(priced, cols=120)[0].endswith("$1.28+ ($0.05 + 2 workers $1.23+) of $2.50+")
    assert _lines(just_launched, cols=120)[0].endswith("$0.05+ (2 workers running) of $0.94+")


def test_partially_priced_delegation_total_is_a_floor() -> None:
    item = _receipt(
        cost_usd=0.76,
        cost_status="partial",
        main_cost_usd=0.05,
        main_cost_status="priced",
        session_cost_usd=1.94,
        session_cost_status="partial",
        delegated=(
            DelegatedReceiptEntry("hc", "impl-mcp", 0.71, "priced"),
            DelegatedReceiptEntry("hc", "local-model"),
        ),
    )

    assert _lines(item, cols=120)[0].endswith("≥$0.76 ($0.05 + 2 workers ≥$0.71) of ≥$1.94")


def test_empty_receipt_renders_nothing() -> None:
    assert _lines(TurnReceiptItem(item_id="r", turn_id="t", wall_time_s=3.0)) == []


def test_plugin_post_turn_renders_wrapped_markup_as_chrome() -> None:
    item = PluginPostTurnItem(
        item_id="p1", turn_id="t1", text="[bold]saved[/bold] 3 files\n" + "word " * 12
    )

    texts = _texts(item, cols=40, no_color=False)
    assert [text.plain.rstrip() for text in texts] == [
        "   saved 3 files",
        "   word word word word word word word",
        "   word word word word word",
    ]
    assert "bold" in _style_of(texts[0], "saved")
    assert _lines(PluginPostTurnItem(item_id="p2", turn_id="t1", text="  \n")) == []


# ---------------------------------------------------------------------------
# Scrollback spacing
# ---------------------------------------------------------------------------


def _committed(store: SessionActivityStore, *, disclosure: DisclosureLevel = "detail") -> list[str]:
    stream = io.StringIO()
    renderer = PrimaryStreamRenderer(
        stream, cols=100, rows=40, glyph_mode="unicode", no_color=True, disclosure=disclosure
    )
    lines, _, _, _ = renderer._collect_commits_and_active(store, allow_progressive_prose=False)
    return [strip_ansi(line) for line in lines]


def _turn(store: SessionActivityStore, number: int, *items: Any) -> None:
    turn = TurnRecord(turn_id=f"t{number}", turn_number=number, ended_at=1.0)
    store.turns.append(turn)
    for item in items:
        store.register_item(turn, item)


def _prose(item_id: str, text: str) -> AssistantProseItem:
    return AssistantProseItem(
        item_id=item_id, turn_id="t1", markdown_text=text, streaming=False, finalized=True
    )


def test_scrollback_nonreceipt_output_is_same_for_none_and_minimal() -> None:
    store = SessionActivityStore()
    _turn(
        store,
        1,
        UserPromptItem(item_id="u1", turn_id="t1", text="Question"),
        _prose("a1", "Answer."),
    )

    assert _committed(store, disclosure="none") == _committed(store, disclosure="minimal")


def _multi_line_receipt() -> TurnReceiptItem:
    return _receipt(
        cache_write_tokens=500,
        delegated=(DelegatedReceiptEntry("hc", "impl-mcp", 0.71, "priced"),),
        **_PERF,
    )


def test_receipt_block_has_one_blank_line_around_and_none_inside() -> None:
    store = SessionActivityStore()
    _turn(store, 1, _prose("a1", "Done.\n"), _multi_line_receipt())
    _turn(store, 2, UserPromptItem(item_id="u2", turn_id="t2", text="next question"))

    lines = _committed(store)
    start = next(i for i, line in enumerate(lines) if line.startswith(" ─ "))

    assert lines[start - 1] == ""
    assert lines[start - 2] != ""
    assert [line[:9] for line in lines[start : start + 3]] == [
        " ─ 5.0s ·",
        "   3 call",
        "   cache ",
    ]
    assert lines[start + 3] == ""
    assert "next question" in lines[start + 4]


def test_plugin_line_after_receipt_shares_a_single_blank_line() -> None:
    store = SessionActivityStore()
    _turn(
        store,
        1,
        _prose("a1", "Done.\n"),
        _receipt(),
        PluginPostTurnItem(item_id="p1", turn_id="t1", text="[dim]saved 3 files[/dim]"),
    )
    _turn(store, 2, UserPromptItem(item_id="u2", turn_id="t2", text="next question"))

    lines = _committed(store, disclosure="minimal")
    start = next(i for i, line in enumerate(lines) if line.startswith(" ─ "))

    assert lines[start + 1 : start + 4] == ["", "   saved 3 files", ""]
    assert "next question" in lines[start + 4]


def test_plugin_line_without_receipt_is_still_set_off_by_blank_lines() -> None:
    store = SessionActivityStore()
    _turn(
        store,
        1,
        _prose("a1", "Done.\n"),
        TurnReceiptItem(item_id="r1", turn_id="t1"),
        PluginPostTurnItem(item_id="p1", turn_id="t1", text="saved 3 files"),
    )

    lines = _committed(store)

    assert lines[-3:] == ["", "   saved 3 files", ""]
    assert lines[-4] != ""


# ---------------------------------------------------------------------------
# Widget and adapter wiring
# ---------------------------------------------------------------------------


def test_receipt_widget_keeps_every_line_and_follows_disclosure() -> None:
    widget = build_item_widget(_multi_line_receipt(), disclosure="minimal")
    assert isinstance(widget, TurnReceiptWidget)
    assert len(widget._render_for_width(100).plain.split("\n")) == 1

    widget.disclosure = "detail"
    rendered = widget._render_for_width(100).plain.split("\n")
    assert [line[:9] for line in rendered] == [" ─ 5.0s ·", "   3 call", "   cache "]


def test_plugin_post_turn_item_mounts_as_chrome_widget() -> None:
    item = PluginPostTurnItem(item_id="p1", turn_id="t1", text="one\ntwo")

    widget = build_item_widget(item)

    assert isinstance(widget, TurnReceiptWidget)
    assert widget._render_for_width(80).plain == "   one\n   two"


def test_plugin_post_turn_widget_obeys_none_disclosure() -> None:
    item = PluginPostTurnItem(item_id="p1", turn_id="t1", text="plugin summary")

    minimal = build_item_widget(item, disclosure="minimal")
    hidden = build_item_widget(item, disclosure="none")

    assert isinstance(minimal, TurnReceiptWidget)
    assert minimal._render_for_width(80).plain == "   plugin summary"
    assert isinstance(hidden, TurnReceiptWidget)
    assert hidden._render_for_width(80).plain == ""


class _RecordingReducer:
    def __init__(self) -> None:
        self.rich_blocks: list[str] = []

    def add_rich_block(self, text: Text, *, agent_name: str = "agent") -> None:
        self.rich_blocks.append(text.plain)


class _PostTurnReducer(_RecordingReducer):
    def __init__(self) -> None:
        super().__init__()
        self.post_turn: list[str] = []

    def add_plugin_post_turn(self, text: str) -> None:
        self.post_turn.append(text)


def _show_plugin_line(reducer: _RecordingReducer, line: str) -> None:
    adapter = SimpleNamespace(
        reducer=reducer, store=SimpleNamespace(world=SimpleNamespace(agent_name="dev"))
    )
    LiveDisplay.show_plugin_post_user_turn(cast("LiveDisplay", adapter), line)


def test_adapter_prefers_post_turn_item_and_falls_back_to_rich_block() -> None:
    dedicated = _PostTurnReducer()
    _show_plugin_line(dedicated, "[dim]saved[/dim]")
    _show_plugin_line(dedicated, "   ")
    assert dedicated.post_turn == ["[dim]saved[/dim]"]
    assert dedicated.rich_blocks == []

    legacy = _RecordingReducer()
    _show_plugin_line(legacy, "[dim]saved[/dim]")
    assert legacy.rich_blocks == ["saved"]
