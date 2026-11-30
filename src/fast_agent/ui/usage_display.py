"""
Utility module for displaying usage statistics in a consistent format.
Consolidates the usage display logic that was duplicated between fastagent.py and interactive_prompt.py.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rich.table import Table
from rich.text import Text

from fast_agent.interfaces import LlmCapableProtocol
from fast_agent.llm.model_display_name import resolve_llm_display_name
from fast_agent.ui.console import SurrogateSafeConsole
from fast_agent.ui.context_usage_display import normalize_context_usage_percent
from fast_agent.utils.count_display import format_compact_count

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import Console

    from fast_agent.session.subagent_runs import HcChildUsageRollup


@dataclass(frozen=True, slots=True)
class UsageDisplayRow:
    name: str
    model: str
    input_tokens: int | None
    cache_read_tokens: int | None
    output_tokens: int | None
    provider_attempts: int
    tool_calls: int
    context_percentage: float | None
    cost_usd: float | None = None


_UsageDisplayRow = UsageDisplayRow


@dataclass(frozen=True, slots=True)
class _UsageDisplayData:
    rows: list[UsageDisplayRow]
    total_input: int | None
    total_cache_read: int | None
    total_output: int | None
    total_tool_calls: int
    total_cost_usd: float | None
    has_any_cost: bool


@dataclass(frozen=True, slots=True)
class _AccumulatorSnapshot:
    input_tokens: int | None
    cache_read_tokens: int | None
    output_tokens: int | None
    provider_attempts: int
    tool_calls: int
    context_usage_percentage: float | None
    cost_usd: float | None
    models: frozenset[object]


_MISSING = object()


def _opt_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _opt_float(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _format_context_percentage(context_percentage: float | None) -> str:
    if context_percentage is None:
        return "-"
    return f"{context_percentage:.1f}%"


def _format_token_count(tokens: int | None) -> str:
    if tokens is None:
        return "-"
    return format_compact_count(tokens, significant_digits=4)


def _format_cache_percentage(cache_read_tokens: int | None, input_tokens: int | None) -> str:
    if cache_read_tokens is None or input_tokens is None or input_tokens <= 0:
        return "-"
    percentage = cache_read_tokens / input_tokens * 100
    if percentage < 100 and round(percentage) == 100:
        return ">99%"
    return f"{percentage:.0f}%"


def _format_cost_usd(cost_usd: float | None) -> str:
    if cost_usd is None:
        return "-"
    if cost_usd < 0.01:
        return f"${cost_usd:.4f}"
    return f"${cost_usd:.2f}"


def _accumulator_cost_usd(turns: Sequence[object]) -> float | None:
    if not turns:
        return None
    total = 0.0
    for turn in turns:
        cost = _opt_float(getattr(turn, "cost_usd", None))
        if cost is None:
            return None
        total += cost
    return total


def _snapshot_accumulator(usage_accumulator: object) -> _AccumulatorSnapshot | None:
    if usage_accumulator is None:
        return None
    summary = getattr(usage_accumulator, "summary", None)
    if summary is None:
        return None
    prompt = getattr(summary, "prompt", None)
    completion = getattr(summary, "completion", None)
    if prompt is None or completion is None:
        return None

    raw_turns = getattr(usage_accumulator, "turns", None)
    turns = (
        list(raw_turns)
        if isinstance(raw_turns, Iterable) and not isinstance(raw_turns, str | bytes)
        else []
    )
    models = frozenset(getattr(turn, "model", None) for turn in turns)
    return _AccumulatorSnapshot(
        input_tokens=_opt_int(getattr(prompt, "total", None)),
        cache_read_tokens=_opt_int(getattr(prompt, "cache_read", None)),
        output_tokens=_opt_int(getattr(completion, "total", None)),
        provider_attempts=_opt_int(getattr(summary, "provider_attempts", None)) or 0,
        tool_calls=_opt_int(getattr(summary, "tool_calls", None)) or 0,
        context_usage_percentage=_opt_float(
            getattr(usage_accumulator, "context_usage_percentage", None)
        ),
        cost_usd=_accumulator_cost_usd(turns),
        models=models,
    )


def usage_rows_from_hc_rollups(
    rollups: Sequence[HcChildUsageRollup],
) -> tuple[UsageDisplayRow, ...]:
    """Convert persisted ``hc`` child usage rollups into pure display rows."""
    return tuple(
        UsageDisplayRow(
            name=(
                f"{rollup.parent_agent_name} › hc"
                if rollup.child_count == 1
                else f"{rollup.parent_agent_name} › hc ({rollup.child_count})"
            ),
            model=rollup.model,
            input_tokens=rollup.input_tokens,
            cache_read_tokens=rollup.cache_read_tokens,
            output_tokens=rollup.output_tokens,
            provider_attempts=rollup.provider_attempts,
            tool_calls=rollup.tool_calls,
            context_percentage=None,
            cost_usd=rollup.cost_usd,
        )
        for rollup in rollups
    )


def _progress_display_enabled() -> bool:
    try:
        from fast_agent import config

        settings = config.get_settings()
        return bool(settings.logger.progress_display)
    except (ImportError, AttributeError):
        # If we can't check settings, assume we should display.
        return True


def _usage_row(
    agent_name: str,
    agent: object,
    *,
    subtract: _AccumulatorSnapshot | None = None,
) -> _UsageDisplayRow | None:
    snapshot = _snapshot_accumulator(getattr(agent, "usage_accumulator", None))
    if snapshot is None:
        return None

    input_tokens = snapshot.input_tokens
    output_tokens = snapshot.output_tokens
    cache_read_tokens = snapshot.cache_read_tokens
    provider_attempts = snapshot.provider_attempts
    tool_calls = snapshot.tool_calls
    cost_usd = snapshot.cost_usd
    if provider_attempts <= 0 or input_tokens is None or output_tokens is None:
        return None

    if subtract is not None and subtract.provider_attempts > 0:
        if subtract.input_tokens is not None:
            input_tokens -= subtract.input_tokens
        if subtract.output_tokens is not None:
            output_tokens -= subtract.output_tokens
        if cache_read_tokens is not None and subtract.cache_read_tokens is not None:
            cache_read_tokens -= subtract.cache_read_tokens
        else:
            cache_read_tokens = None
        if cost_usd is not None and subtract.cost_usd is not None:
            cost_usd = max(0.0, cost_usd - subtract.cost_usd)
        else:
            cost_usd = None
        provider_attempts -= subtract.provider_attempts
        tool_calls -= subtract.tool_calls

    if provider_attempts <= 0:
        return None

    model = "unknown"
    if isinstance(agent, LlmCapableProtocol) and agent.llm:
        model = resolve_llm_display_name(agent.llm, max_len=25) or "unknown"

    return UsageDisplayRow(
        name=agent_name,
        model=model,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read_tokens,
        output_tokens=output_tokens,
        provider_attempts=provider_attempts,
        tool_calls=tool_calls,
        context_percentage=normalize_context_usage_percent(snapshot.context_usage_percentage),
        cost_usd=cost_usd,
    )


def _subagent_usage_row(
    agent_name: str,
    snapshot: _AccumulatorSnapshot,
) -> UsageDisplayRow | None:
    if (
        snapshot.provider_attempts <= 0
        or snapshot.input_tokens is None
        or snapshot.output_tokens is None
    ):
        return None

    single_model = next(iter(snapshot.models)) if len(snapshot.models) == 1 else None
    model = single_model if isinstance(single_model, str) else "multiple"
    return UsageDisplayRow(
        name=f"{agent_name} › subagents",
        model=model,
        input_tokens=snapshot.input_tokens,
        cache_read_tokens=snapshot.cache_read_tokens,
        output_tokens=snapshot.output_tokens,
        provider_attempts=snapshot.provider_attempts,
        tool_calls=snapshot.tool_calls,
        context_percentage=None,
        cost_usd=snapshot.cost_usd,
    )


def _collect_usage_display_data(
    agents: Mapping[str, object],
    *,
    extra_rows: Sequence[UsageDisplayRow] = (),
) -> _UsageDisplayData | None:
    rows: list[UsageDisplayRow] = []
    total_input = 0
    input_complete = True
    total_cache_read = 0
    cache_read_complete = True
    total_output = 0
    output_complete = True
    total_tool_calls = 0
    total_cost = 0.0
    cost_complete = True
    has_any_cost = False

    def _append_row(row: UsageDisplayRow | None) -> None:
        nonlocal total_input, input_complete, total_cache_read, cache_read_complete
        nonlocal \
            total_output, \
            output_complete, \
            total_tool_calls, \
            total_cost, \
            cost_complete, \
            has_any_cost
        if row is None:
            return
        rows.append(row)
        if row.input_tokens is None:
            input_complete = False
        else:
            total_input += row.input_tokens
        if row.output_tokens is None:
            output_complete = False
        else:
            total_output += row.output_tokens
        total_tool_calls += row.tool_calls
        if row.cache_read_tokens is None:
            cache_read_complete = False
        else:
            total_cache_read += row.cache_read_tokens
        if row.cost_usd is None:
            cost_complete = False
        else:
            has_any_cost = True
            total_cost += row.cost_usd

    for agent_name, agent in agents.items():
        if isinstance(agent, UsageDisplayRow):
            _append_row(agent)
            continue
        subagent_usage = _snapshot_accumulator(getattr(agent, "subagent_usage_accumulator", None))
        _append_row(_usage_row(agent_name, agent, subtract=subagent_usage))
        if subagent_usage is not None:
            _append_row(_subagent_usage_row(agent_name, subagent_usage))

    for extra_row in extra_rows:
        _append_row(extra_row)

    if not rows:
        return None

    return _UsageDisplayData(
        rows=rows,
        total_input=total_input if input_complete else None,
        total_cache_read=total_cache_read if cache_read_complete else None,
        total_output=total_output if output_complete else None,
        total_tool_calls=total_tool_calls,
        total_cost_usd=total_cost if cost_complete else None,
        has_any_cost=has_any_cost,
    )


def _print_usage_header(console: Console) -> None:
    console.print()
    console.print("─" * console.size.width, style="dim")
    console.print()
    console.print("[dim]▎[/dim] [bold dim]Usage Summary[/bold dim]")
    console.print()


def _usage_cells(row: UsageDisplayRow, *, include_cost: bool = False) -> tuple[Text, ...]:
    cells = [
        Text(row.name),
        Text(_format_token_count(row.input_tokens), style="blue"),
        Text(_format_cache_percentage(row.cache_read_tokens, row.input_tokens), style="blue"),
        Text(_format_token_count(row.output_tokens), style="green"),
        Text(str(row.tool_calls), style="blue"),
        Text(_format_context_percentage(row.context_percentage), style="blue"),
    ]
    if include_cost:
        cells.append(Text(_format_cost_usd(row.cost_usd), style="yellow"))
    cells.append(Text(row.model, style="dim"))
    return tuple(cells)


def _total_cells(usage_data: _UsageDisplayData) -> tuple[Text, ...]:
    cells = [
        Text("TOTAL", style="bold"),
        Text(_format_token_count(usage_data.total_input), style="bold blue"),
        Text(
            _format_cache_percentage(usage_data.total_cache_read, usage_data.total_input),
            style="bold blue",
        ),
        Text(_format_token_count(usage_data.total_output), style="bold green"),
        Text(str(usage_data.total_tool_calls), style="bold blue"),
        Text(),
    ]
    if usage_data.has_any_cost:
        cells.append(
            Text(
                _format_cost_usd(usage_data.total_cost_usd)
                if usage_data.total_cost_usd is not None
                else "",
                style="bold yellow",
            )
        )
    cells.append(Text())
    return tuple(cells)


def _usage_table(
    usage_data: _UsageDisplayData,
    *,
    subdued_colors: bool,
) -> Table:
    table = Table(
        box=None,
        collapse_padding=True,
        expand=True,
        pad_edge=False,
        header_style="dim",
    )
    table.add_column("Agent", min_width=5, max_width=24, overflow="ellipsis", no_wrap=True)
    table.add_column("▶ Input", justify="right", overflow="ellipsis", no_wrap=True)
    table.add_column("Cache hit", justify="right", overflow="ellipsis", no_wrap=True)
    table.add_column("◀ Output", justify="right", overflow="ellipsis", no_wrap=True)
    table.add_column("Tool calls", justify="right", overflow="ellipsis", no_wrap=True)
    table.add_column("Last context", justify="right", overflow="ellipsis", no_wrap=True)
    if usage_data.has_any_cost:
        table.add_column("Cost", justify="right", overflow="ellipsis", no_wrap=True)
    table.add_column("Model", ratio=2, min_width=4, max_width=25, overflow="ellipsis", no_wrap=True)

    row_style = "dim" if subdued_colors else None
    for row in usage_data.rows:
        table.add_row(*_usage_cells(row, include_cost=usage_data.has_any_cost), style=row_style)

    if len(usage_data.rows) > 1:
        table.add_section()
        table.add_row(*_total_cells(usage_data), style="bold dim" if subdued_colors else "bold")
    return table


def _markdown_table_row(cells: tuple[Text, ...]) -> str:
    values = (cell.plain.replace("|", "\\|").replace("\n", " ") for cell in cells)
    return "| " + " | ".join(values) + " |"


def format_usage_markdown(
    agents: Mapping[str, object],
    *,
    extra_rows: Sequence[UsageDisplayRow] = (),
) -> str:
    """Render model-visible usage data without terminal styling."""
    usage_data = _collect_usage_display_data(agents, extra_rows=extra_rows)
    if usage_data is None:
        return "No usage data available."

    if usage_data.has_any_cost:
        lines = [
            "| Agent | Input | Cache hit | Output | Tool calls | Last context | Cost | Model |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    else:
        lines = [
            "| Agent | Input | Cache hit | Output | Tool calls | Last context | Model |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    for row in usage_data.rows:
        lines.append(_markdown_table_row(_usage_cells(row, include_cost=usage_data.has_any_cost)))
    if len(usage_data.rows) > 1:
        lines.append(_markdown_table_row(_total_cells(usage_data)))
    return "\n".join(lines)


def display_usage_report(
    agents: Mapping[str, object],
    show_if_progress_disabled: bool = False,
    subdued_colors: bool = False,
    *,
    extra_rows: Sequence[UsageDisplayRow] = (),
) -> None:
    """
    Display a formatted table of token usage for all agents.

    Args:
        agents: Dictionary of agent name -> agent object
        show_if_progress_disabled: If True, show even when progress display is disabled
        subdued_colors: If True, use dim styling for a more subdued appearance
        extra_rows: Additional pre-aggregated rows (e.g. persisted ``hc`` children)
    """
    if not show_if_progress_disabled and not _progress_display_enabled():
        return

    usage_data = _collect_usage_display_data(agents, extra_rows=extra_rows)
    if usage_data is None:
        return

    usage_console = SurrogateSafeConsole()
    _print_usage_header(usage_console)
    usage_console.print(_usage_table(usage_data, subdued_colors=subdued_colors))
    usage_console.print()


def finalize_usage_report(
    agents: Mapping[str, object],
    *,
    show: bool,
    extra_rows: Sequence[UsageDisplayRow] = (),
) -> None:
    """Stop transient progress and optionally render the final usage report."""
    from fast_agent.ui.progress_display import progress_display

    progress_display.stop()
    if show:
        display_usage_report(
            agents,
            show_if_progress_disabled=True,
            subdued_colors=True,
            extra_rows=extra_rows,
        )


def collect_agents_from_provider(prompt_provider: object) -> dict[str, object]:
    """
    Collect agents from a prompt provider for usage display.

    Args:
        prompt_provider: Provider that has access to agents

    Returns:
        Dictionary of agent name -> agent object
    """
    registered_agents = getattr(prompt_provider, "registered_agents", None)
    if callable(registered_agents):
        agents = registered_agents()
        if isinstance(agents, Mapping):
            return dict(agents)
        if isinstance(agents, Iterable) and not isinstance(agents, str | bytes):
            return dict(agents)

    agent = getattr(prompt_provider, "agent", _MISSING)
    if agent is not _MISSING:
        agent_name = getattr(agent, "name", None)
        if isinstance(agent_name, str):
            return {agent_name: agent}

    return {}
