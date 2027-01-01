"""F4 worker totals for histories without per-turn delegation records."""

from fast_agent.llm.provider_types import Provider
from fast_agent.llm.turn_summary import ReceiptWatermark, build_turn_summary, session_worker_totals
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)
from fast_agent.session.subagent_runs import HcChildLedgerSnapshot
from fast_agent.ui.live.cost_inspector import render_cost
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.styles import UNICODE_GLYPHS


def _attempt(cost: float | None) -> TurnUsage:
    return TurnUsage(
        provider=Provider.OPENAI,
        usage_schema=UsageSchema.OPENAI_CHAT,
        model="unknown",
        prompt=PromptTokenUsage(total=100, cache_read=30),
        completion=CompletionTokenUsage(total=20),
        cost_usd=cost,
    )


def _ledger(store: SessionActivityStore, cols: int = 90) -> str:
    rows = render_cost(store, cols=cols, glyphs=UNICODE_GLYPHS, no_color=True)
    assert all(row.cell_len <= cols for row in rows)
    return "\n".join(row.plain for row in rows)


def test_worker_totals_without_turns_preserve_partial_and_missing_usage() -> None:
    store = SessionActivityStore()
    store.world.worker_totals = session_worker_totals(
        (
            HcChildLedgerSnapshot("a", "review", False, (_attempt(0.3), _attempt(None)), "codex"),
            HcChildLedgerSnapshot("b", "build", False, (), "claude"),
            HcChildLedgerSnapshot("c", "busy", True, (), "fast-agent"),
        )
    )
    store.world.total_cost_status = "partial"
    store.world.total_cost_usd = 0.3
    store.world.unpriced_calls = 1

    for cols in (90, 42):
        ledger = _ledger(store, cols)
        assert "Worker totals · included in session" in ledger
        assert "No completed calls yet" not in ledger
        assert ledger.splitlines()[0].endswith("≥$0.3000")
        for label, price in (
            ("Codex · review", "≥$0.3000"),
            ("Claude · build", "unavailable"),
            ("fast-agent · busy", "pending"),
        ):
            assert next(row for row in ledger.splitlines() if label in row).endswith(price)


def test_partial_receipt_coverage_shows_whole_worker_total_not_an_inferred_delta() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    worker = HcChildLedgerSnapshot("a", "review", False, (_attempt(0.3), _attempt(0.2)))
    store.world.worker_totals = session_worker_totals((worker,))
    store.world.total_cost_status = "priced"
    store.world.total_cost_usd = 0.5
    reducer.begin_turn("continue")
    reducer.set_pending_turn_summary(
        build_turn_summary(hc_children=[worker], watermark=ReceiptWatermark({"a": 1}))
    )
    reducer.end_turn()

    ledger = _ledger(store)
    worker_rows = [row.split()[-5:] for row in ledger.splitlines() if "hc:review" in row]
    assert worker_rows == [
        ["2", "200", "60", "40", "$0.5000"],
        ["1", "100", "30", "20", "$0.2000"],
    ]
    assert ledger.splitlines()[0].endswith("$0.5000")
    assert "Worker totals · included in session" in ledger
    assert "1 · agent total" in ledger


def test_worker_totals_hidden_when_turns_cover_every_call_and_unavailable_worker() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    watermark = ReceiptWatermark()
    attempts = (_attempt(0.3), _attempt(0.2))
    for count in (1, 2):
        children = (
            HcChildLedgerSnapshot("a", "review", False, attempts[:count]),
            HcChildLedgerSnapshot("b", "build", False, (), "claude"),
        )
        store.world.worker_totals = session_worker_totals(children)
        reducer.begin_turn("continue")
        reducer.set_pending_turn_summary(
            build_turn_summary(hc_children=children, watermark=watermark)
        )
        reducer.end_turn()

    ledger = _ledger(store)
    assert "Worker totals" not in ledger
    assert ledger.count("hc:review") == 2
    assert ledger.count("Claude · build") == 1
