"""F4 cost ledger for live requests and completed turn receipts."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from rich.style import Style
from rich.text import Text

from fast_agent.integrations.harnesses import HARNESSES
from fast_agent.ui.cost_display import format_cost
from fast_agent.ui.live.status_bar import _fit_line, _fmt_tokens, _join_left_right
from fast_agent.ui.live.styles import resolve_style, sanitize_display_text

if TYPE_CHECKING:
    from fast_agent.llm.turn_summary import DelegatedReceiptEntry
    from fast_agent.ui.live.model import SessionActivityStore, TurnRecord
    from fast_agent.ui.live.styles import GlyphSet


def turn_cost(turn: TurnRecord) -> str:
    """Receipts include delegated spend; until then only count completed requests."""
    if receipt := turn.receipt:
        return format_cost(receipt.cost_usd, receipt.cost_status, receipt.cost_is_approx)
    if not turn.hops:
        return "pending"
    known = [h.cost_usd for h in turn.hops if h.cost_usd is not None]
    status = "partial" if len(known) < len(turn.hops) else "priced"
    return format_cost(
        sum(known) if known else None, status, any(h.cost_is_approx for h in turn.hops)
    )


def _session_workers(store: SessionActivityStore) -> tuple[DelegatedReceiptEntry, ...]:
    """Show whole worker ledgers when receipts cannot account for all their calls."""
    workers = store.world.worker_totals
    if not workers:
        return ()

    # A recorded zero-call row also covers a pending or unavailable worker.
    covered: Counter[str | None] = Counter()
    for turn in store.turns:
        if turn.is_command_turn or not turn.receipt:
            continue
        for entry in turn.receipt.delegated:
            covered[entry.child_session_id] += entry.calls
    if all(covered.get(row.child_session_id, -1) >= row.calls for row in workers):
        return ()
    return workers


def render_cost(
    store: SessionActivityStore, *, cols: int, glyphs: GlyphSet, no_color: bool
) -> list[Text]:
    muted = resolve_style("muted", no_color=no_color)
    strong = resolve_style("strong", no_color=no_color)
    focus = resolve_style("focus", no_color=no_color)
    world = store.world
    total = format_cost(world.total_cost_usd, world.total_cost_status, world.total_cost_is_approx)
    title = Text("Session", style=strong)
    if world.agent_name:
        agent = sanitize_display_text(world.agent_name, preserve_newlines=False)
        title.append(f" · {agent}")
    if world.unpriced_calls and world.total_cost_status == "partial":
        title.append(f" · {world.unpriced_calls} unpriced", style=muted)
    lines = [_join_left_right(title, Text(total, style=strong), cols=cols)]

    def columns(calls: str, incoming: str, cached: str, outgoing: str, cost: str) -> str:
        gap = "   " if cols >= 72 else "  " if cols >= 64 else " "
        fields = [f"{calls:>5}"] if cols >= 36 else []
        if cols >= 57:
            fields.extend([f"{incoming:>6}", f"{cached:>6}", f"{outgoing:>6}"])
        fields.append(f"{cost:>10}")
        return gap.join(fields)

    def row(label: Text, calls: int, incoming: int, cached: int, outgoing: int, cost: str) -> None:
        values = columns(
            str(calls), _fmt_tokens(incoming), _fmt_tokens(cached), _fmt_tokens(outgoing), cost
        )
        lines.append(_join_left_right(label, Text(values, style=label.style), cols=cols))
        if 40 <= cols < 57:
            summary = f"  {_fmt_tokens(incoming)} in · {_fmt_tokens(cached)} cached · {_fmt_tokens(outgoing)} out"
            lines.append(_fit_line(Text(summary, muted), cols))

    def delegated_rows(children: tuple[DelegatedReceiptEntry, ...], *, indent: bool) -> None:
        for index, child in enumerate(children):
            branch = glyphs.tree_last if index == len(children) - 1 else glyphs.tree_mid
            child_name = sanitize_display_text(child.name, preserve_newlines=False)
            ledger = Text(f"  {branch} " if indent else "", muted)
            if child.harness and (harness := HARNESSES.get(child.harness)):
                color = None if no_color else harness.color
                ledger.append(harness.title, Style(color=color, bold=True, dim=False))
                ledger.append(f" · {child_name}")
            else:
                ledger.append(f"hc:{child_name}" if child.kind == "hc" else "subagents")
            price = format_cost(child.cost_usd, child.cost_status, child.cost_is_approx)
            if child.running and not child.calls:
                price = "pending"
            elif child.kind == "hc" and not child.calls:
                # No observation is different from a call with zero tokens.
                values = columns("—", "—", "—", "—", "unavailable")
                lines.append(_join_left_right(ledger, Text(values, muted), cols=cols))
                continue
            row(
                ledger,
                child.calls,
                child.input_tokens,
                child.cached_input_tokens,
                child.output_tokens,
                price,
            )

    header = columns("calls", "input", "cached", "output", "cost")
    workers = _session_workers(store)
    if workers:
        lines.append(Text())
        lines.append(_fit_line(Text("Worker totals · included in session", strong), cols))
        lines.append(_join_left_right(Text("Worker", muted), Text(header, muted), cols=cols))
        delegated_rows(workers, indent=False)

    has_turns = False
    has_delegates = False
    for turn in reversed(store.turns):
        receipt = turn.receipt
        hops = turn.hops
        children = receipt.delegated if receipt else ()
        if turn.is_command_turn or not (hops or children):
            continue
        if not has_turns:
            lines.append(Text())
            lines.append(
                _join_left_right(Text("Turn · agent", muted), Text(header, muted), cols=cols)
            )
            has_turns = True
        name = sanitize_display_text(turn.agent_name, preserve_newlines=False)
        label = f"{turn.turn_number} · {name}"
        if not receipt:
            row(
                Text(f"{glyphs.running} {label}", focus),
                len(hops),
                sum(h.input_tokens for h in hops),
                sum(h.cached_input_tokens for h in hops),
                sum(h.output_tokens for h in hops),
                turn_cost(turn),
            )
            continue

        # Receipt prices already include delegates. Its token counts are main-only.
        main = (len(hops), receipt.input_tokens, receipt.cached_input_tokens, receipt.output_tokens)
        if not children:
            row(Text(label), *main, turn_cost(turn))
            continue

        has_delegates = True
        row(
            Text(f"{label} total", strong),
            len(hops) + sum(c.calls for c in children),
            receipt.input_tokens + sum(c.input_tokens for c in children),
            receipt.cached_input_tokens + sum(c.cached_input_tokens for c in children),
            receipt.output_tokens + sum(c.output_tokens for c in children),
            turn_cost(turn),
        )
        if hops:
            main_cost = format_cost(
                receipt.main_cost_usd, receipt.main_cost_status, receipt.main_cost_is_approx
            )
            row(Text(f"  {glyphs.tree_mid} main", muted), *main, main_cost)
        delegated_rows(children, indent=True)

    if not has_turns and not workers:
        lines.append(_fit_line(Text("No completed calls yet", muted), cols))
    if has_delegates:
        lines.append(Text())
        lines.append(_fit_line(Text("Indented rows included in turn totals", muted), cols))
    return lines
