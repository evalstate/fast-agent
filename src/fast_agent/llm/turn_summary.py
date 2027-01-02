"""End-of-turn conservation rollup: tokens, cost, perf, and delegated work.

A turn's totals are the main agent's attempts plus in-process subagent attempts
plus whatever each ``hc`` child added since the previous sealed receipt. The
:class:`ReceiptWatermark` records how much of each child has been attributed, so
every provider attempt lands in exactly one turn and the turn deltas sum to the
session total.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from fast_agent.llm.pricing import PricedRollup, aggregate_priced, aggregate_priced_attempts
from fast_agent.llm.turn_perf import DEFAULT_BURST_MS, TurnPerfSummary, compute_turn_perf

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from fast_agent.llm.usage_tracking import TurnUsage
    from fast_agent.session.subagent_runs import HcChildLedgerSnapshot
    from fast_agent.types import PromptMessageExtended
    from fast_agent.ui.live.model import TurnReceiptItem


@dataclass(frozen=True, slots=True)
class DelegatedReceiptEntry:
    """Per-worker or subagent attribution row for the end-of-turn receipt."""

    kind: Literal["subagent", "hc"]
    name: str
    cost_usd: float | None = None
    cost_status: Literal["priced", "partial", "unpriced", "free"] = "unpriced"
    cost_is_approx: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    running: bool = False
    count: int = 1
    calls: int = 0
    cached_input_tokens: int = 0
    harness: str | None = None
    child_session_id: str | None = None
    unpriced_calls: int = 0

    @property
    def price(self) -> PricedRollup:
        return PricedRollup(
            cost_usd=self.cost_usd,
            status=self.cost_status,
            is_approx=self.cost_is_approx,
            priced_calls=self.calls - self.unpriced_calls,
            unpriced_calls=self.unpriced_calls,
            total_calls=self.calls,
        )


@dataclass(frozen=True, slots=True)
class TurnCosts:
    """Display attribution at seal time. Never replay these prices as usage."""

    main_cost: PricedRollup
    turn_cost: PricedRollup
    session_cost: PricedRollup
    cost_accruing: bool
    delegated: tuple[DelegatedReceiptEntry, ...]

    def apply_to(self, receipt: TurnReceiptItem) -> None:
        receipt.cost_usd = self.turn_cost.cost_usd
        receipt.cost_status = self.turn_cost.status
        receipt.cost_is_approx = self.turn_cost.is_approx
        receipt.main_cost_usd = self.main_cost.cost_usd
        receipt.main_cost_status = self.main_cost.status
        receipt.main_cost_is_approx = self.main_cost.is_approx
        receipt.session_cost_usd = self.session_cost.cost_usd
        receipt.session_cost_status = self.session_cost.status
        receipt.session_cost_is_approx = self.session_cost.is_approx
        receipt.cost_accruing = self.cost_accruing
        receipt.unpriced_calls = self.turn_cost.unpriced_calls
        receipt.delegated = self.delegated


@dataclass(slots=True)
class ReceiptWatermark:
    """Per ``hc`` child, the provider attempts already attributed to a sealed turn."""

    hc_attempt_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, int]:
        return dict(self.hc_attempt_counts)

    @classmethod
    def from_dict(cls, payload: Mapping[str, object] | None) -> ReceiptWatermark:
        """Tolerant of persisted junk: non-integer or negative counts are dropped."""
        return cls(
            {
                str(child_id): count
                for child_id, count in (payload or {}).items()
                if isinstance(count, int) and not isinstance(count, bool) and count >= 0
            }
        )

    def delta(
        self,
        child_session_id: str,
        attempts: Sequence[TurnUsage],
        *,
        advance: bool = True,
    ) -> tuple[TurnUsage, ...]:
        """Attempts not yet attributed to a turn.

        A child holding fewer attempts than the watermark rewrote its history
        (compaction, rewind): nothing new can be identified, so the delta is empty
        and the watermark resets to the current length.
        """
        previous = self.hc_attempt_counts.get(child_session_id, 0)
        current = len(attempts)
        new = tuple(attempts[previous:]) if current >= previous else ()
        if advance:
            self.hc_attempt_counts[child_session_id] = current
        return new


@dataclass(frozen=True, slots=True)
class _TokenTotals:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    uncached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    tool_calls: int = 0


def _token_totals(attempts: Sequence[TurnUsage]) -> _TokenTotals:
    """Sum attempts; a count the provider did not report contributes zero."""
    input_tokens = cached = uncached = cache_write = output = reasoning = tool_calls = 0
    for attempt in attempts:
        prompt = attempt.prompt
        total = prompt.total or 0
        read = prompt.cache_read or 0
        write = prompt.cache_write or 0
        input_tokens += total
        cached += read
        cache_write += write
        uncached += prompt.uncached if prompt.uncached is not None else max(0, total - read - write)
        output += attempt.completion.total or 0
        reasoning += attempt.completion.reasoning or 0
        tool_calls += attempt.tool_calls
    return _TokenTotals(input_tokens, cached, uncached, cache_write, output, reasoning, tool_calls)


@dataclass(frozen=True, slots=True)
class TurnSummary:
    """Everything a turn receipt shows, independent of any UI."""

    # Main-model turn token/tool totals (subagent & hc-worker costs roll into turn_cost/session_cost).
    input_tokens: int = 0
    cached_input_tokens: int = 0
    uncached_input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_hit_pct: float | None = None
    output_tokens: int = 0
    reasoning_tokens: int = 0
    reasoning_pct: float | None = None
    tool_calls: int = 0
    hop_count: int = 0
    """Main-agent provider attempts in this turn."""
    main_cost: PricedRollup = field(default_factory=lambda: aggregate_priced_attempts(()))
    turn_cost: PricedRollup = field(default_factory=lambda: aggregate_priced_attempts(()))

    # Session total: every main, subagent, and hc-child attempt so far.
    session_cost: PricedRollup = field(default_factory=lambda: aggregate_priced_attempts(()))
    total_input_tokens: int = 0
    total_cached_tokens: int = 0
    total_output_tokens: int = 0

    cost_accruing: bool = False
    """An ``hc`` child is still running, so the session cost will keep growing."""
    delegated: tuple[DelegatedReceiptEntry, ...] = ()
    perf: TurnPerfSummary = field(default_factory=TurnPerfSummary)

    context_tokens: int | None = None
    context_window: int | None = None
    compaction_trigger_tokens: int | None = None
    compaction_auto: bool = True
    cache_busted: bool = False
    cancelled: bool = False
    error_summary: str | None = None

    watermark: ReceiptWatermark = field(default_factory=ReceiptWatermark)
    """The watermark after this turn (advanced only when requested)."""

    @property
    def context_used_pct(self) -> float | None:
        if self.context_tokens is None or not self.context_window or self.context_window <= 0:
            return None
        return self.context_tokens / self.context_window * 100.0

    def costs(self) -> TurnCosts:
        return TurnCosts(
            self.main_cost, self.turn_cost, self.session_cost, self.cost_accruing, self.delegated
        )

    def to_turn_receipt_item(self, *, item_id: str, turn_id: str) -> TurnReceiptItem:
        from fast_agent.ui.live.model import TurnReceiptItem

        perf = self.perf
        timed = perf.call_count > 0
        receipt = TurnReceiptItem(
            item_id=item_id,
            turn_id=turn_id,
            wall_time_s=perf.wall_s,
            hop_count=max(1, self.hop_count),
            tool_calls=self.tool_calls,
            input_tokens=self.input_tokens,
            cached_input_tokens=self.cached_input_tokens,
            uncached_input_tokens=self.uncached_input_tokens,
            cache_write_tokens=self.cache_write_tokens,
            cache_hit_pct=self.cache_hit_pct,
            cache_busted=self.cache_busted,
            output_tokens=self.output_tokens,
            reasoning_tokens=self.reasoning_tokens,
            reasoning_pct=self.reasoning_pct,
            ttft_s=perf.ttft_s,
            ttft_min_s=perf.ttft_min_s,
            ttft_max_s=perf.ttft_max_s,
            output_tok_per_s=perf.tok_per_s,
            tok_per_s_coverage=perf.tok_per_s_coverage,
            wait_s=perf.wait_s if timed else None,
            stream_s=perf.stream_s if timed else None,
            tools_s=perf.tools_s if timed else None,
            process_s=perf.process_s if timed else None,
            other_s=perf.other_s if timed else None,
            context_used_pct=self.context_used_pct,
            context_tokens_used=self.context_tokens,
            context_window_max=self.context_window,
            compaction_trigger_tokens=self.compaction_trigger_tokens,
            compaction_auto=self.compaction_auto,
            cancelled=self.cancelled,
            error_summary=self.error_summary,
        )
        self.costs().apply_to(receipt)
        return receipt


def delegated_entry(
    kind: Literal["subagent", "hc"],
    name: str,
    attempts: Sequence[TurnUsage],
    *,
    running: bool = False,
    count: int = 1,
    harness: str | None = None,
    child_session_id: str | None = None,
) -> DelegatedReceiptEntry:
    """Describe a worker's observed usage without modifying any accounting state."""
    cost = aggregate_priced_attempts(attempts)
    totals = _token_totals(attempts)
    return DelegatedReceiptEntry(
        kind=kind,
        name=name,
        cost_usd=cost.cost_usd,
        cost_status=cost.status,
        cost_is_approx=cost.is_approx,
        calls=len(attempts),
        unpriced_calls=cost.unpriced_calls,
        input_tokens=totals.input_tokens,
        cached_input_tokens=totals.cached_input_tokens,
        output_tokens=totals.output_tokens,
        running=running,
        count=count,
        harness=harness,
        child_session_id=child_session_id,
    )


def session_worker_totals(
    children: Sequence[HcChildLedgerSnapshot],
    subagents: Sequence[TurnUsage] = (),
    receipts: Iterable[DelegatedReceiptEntry] = (),
) -> tuple[DelegatedReceiptEntry, ...]:
    """Use each ledger once, retaining sealed spend if its source disappeared or shrank."""
    workers: dict[str | None, DelegatedReceiptEntry] = {
        child.child_session_id: delegated_entry(
            "hc",
            child.display_name,
            child.attempts,
            running=child.running,
            harness=child.harness,
            child_session_id=child.child_session_id,
        )
        for child in children
    }
    # Built-in subagents share one ledger. Never pool different hc workers by name.
    if subagents:
        workers[None] = delegated_entry("subagent", "subagents", subagents)
    saved: dict[str | None, list[DelegatedReceiptEntry]] = defaultdict(list)
    for entry in receipts:
        if entry.calls and (entry.kind == "subagent" or entry.child_session_id is not None):
            saved[entry.child_session_id].append(entry)

    for worker_id, rows in saved.items():
        current = workers.get(worker_id)
        paid = aggregate_priced(row.price for row in rows)
        # A shorter ledger may still report more spend (e.g. after compaction).
        if current and (current.cost_usd or 0, current.calls) >= (
            paid.cost_usd or 0,
            paid.total_calls,
        ):
            continue
        workers[worker_id] = replace(
            rows[-1],
            running=bool(current and current.running),
            calls=paid.total_calls,
            unpriced_calls=paid.unpriced_calls,
            cost_usd=paid.cost_usd,
            cost_status=paid.status,
            cost_is_approx=paid.is_approx,
            input_tokens=sum(row.input_tokens for row in rows),
            cached_input_tokens=sum(row.cached_input_tokens for row in rows),
            output_tokens=sum(row.output_tokens for row in rows),
        )
    return tuple(workers.values())


def session_totals(
    main: Sequence[TurnUsage],
    workers: Sequence[DelegatedReceiptEntry],
    *,
    missing_receipts: int = 0,
) -> tuple[PricedRollup, _TokenTotals]:
    """Roll up observed usage and count missing receipts without estimating tokens or cost."""
    prices = [aggregate_priced_attempts(main), *(row.price for row in workers)]
    if missing_receipts:
        prices.append(
            PricedRollup(
                None, "unpriced", unpriced_calls=missing_receipts, total_calls=missing_receipts
            )
        )
    price = aggregate_priced(prices)
    tokens = _token_totals(main)
    return price, _TokenTotals(
        input_tokens=tokens.input_tokens + sum(row.input_tokens for row in workers),
        cached_input_tokens=tokens.cached_input_tokens
        + sum(row.cached_input_tokens for row in workers),
        output_tokens=tokens.output_tokens + sum(row.output_tokens for row in workers),
    )


def build_turn_summary(
    *,
    main_turn_attempts: Sequence[TurnUsage] = (),
    subagent_turn_attempts: Sequence[TurnUsage] = (),
    all_main_attempts: Sequence[TurnUsage] = (),
    all_subagent_attempts: Sequence[TurnUsage] = (),
    hc_children: Sequence[HcChildLedgerSnapshot] = (),
    session_workers: Sequence[DelegatedReceiptEntry] | None = None,
    watermark: ReceiptWatermark | None = None,
    advance_watermark: bool = True,
    subagent_ledgers_count: int | None = None,
    turn_messages: Sequence[PromptMessageExtended] = (),
    perf: TurnPerfSummary | None = None,
    burst_ms: float = DEFAULT_BURST_MS,
    context_tokens: int | None = None,
    context_window: int | None = None,
    compaction_trigger_tokens: int | None = None,
    compaction_auto: bool = True,
    cache_busted: bool = False,
    cancelled: bool = False,
    error_summary: str | None = None,
) -> TurnSummary:
    """Roll one turn up for its receipt.

    ``watermark`` is updated in place when ``advance_watermark`` is true (seal the
    turn); pass ``False`` for a mid-turn preview so the same ``hc`` attempts are
    still attributed when the turn is sealed. ``perf`` defaults to
    ``compute_turn_perf(turn_messages, main_turn_attempts)``.
    """
    if watermark is None:
        watermark = ReceiptWatermark()

    hc_delta: list[TurnUsage] = []
    hc_entries: list[DelegatedReceiptEntry] = []
    for child in hc_children:
        # An identified session with no readable usage gets one row, not a
        # fictitious free call or a permanent entry on every subsequent turn.
        unavailable = (
            child.harness is not None
            and not child.attempts
            and child.child_session_id not in watermark.hc_attempt_counts
        )
        delta = watermark.delta(child.child_session_id, child.attempts, advance=advance_watermark)
        hc_delta.extend(delta)
        if delta or child.running or unavailable:
            hc_entries.append(
                delegated_entry(
                    "hc",
                    child.display_name,
                    delta,
                    running=child.running,
                    harness=child.harness,
                    child_session_id=child.child_session_id,
                )
            )
    hc_entries.sort(key=lambda entry: (not entry.running, -(entry.cost_usd or 0.0), entry.name))

    delegated = hc_entries
    if subagent_turn_attempts:
        subagent_count = subagent_ledgers_count or 1
        delegated.append(
            delegated_entry(
                "subagent",
                f"{subagent_count} subagent{'s' if subagent_count != 1 else ''}",
                subagent_turn_attempts,
                count=subagent_count,
            )
        )

    turn_attempts = [*main_turn_attempts, *subagent_turn_attempts, *hc_delta]
    main = _token_totals(main_turn_attempts)
    if session_workers is None:
        session_workers = session_worker_totals(hc_children, all_subagent_attempts)
    session_cost, session = session_totals(all_main_attempts, session_workers)
    if perf is None:
        perf = compute_turn_perf(turn_messages, main_turn_attempts, burst_ms=burst_ms)

    return TurnSummary(
        input_tokens=main.input_tokens,
        cached_input_tokens=main.cached_input_tokens,
        uncached_input_tokens=main.uncached_input_tokens,
        cache_write_tokens=main.cache_write_tokens,
        cache_hit_pct=(
            main.cached_input_tokens / main.input_tokens * 100.0 if main.input_tokens > 0 else None
        ),
        output_tokens=main.output_tokens,
        reasoning_tokens=main.reasoning_tokens,
        reasoning_pct=(
            main.reasoning_tokens / main.output_tokens * 100.0
            if main.output_tokens > 0 and main.reasoning_tokens > 0
            else None
        ),
        tool_calls=main.tool_calls,
        hop_count=len(main_turn_attempts),
        main_cost=aggregate_priced_attempts(main_turn_attempts),
        turn_cost=aggregate_priced_attempts(turn_attempts),
        session_cost=session_cost,
        total_input_tokens=session.input_tokens,
        total_cached_tokens=session.cached_input_tokens,
        total_output_tokens=session.output_tokens,
        cost_accruing=any(child.running for child in hc_children),
        delegated=tuple(delegated),
        perf=perf,
        context_tokens=context_tokens,
        context_window=context_window,
        compaction_trigger_tokens=compaction_trigger_tokens,
        compaction_auto=compaction_auto,
        cache_busted=cache_busted,
        cancelled=cancelled,
        error_summary=error_summary,
        watermark=watermark,
    )
