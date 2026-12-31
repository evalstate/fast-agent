"""Presentation helpers for model command handlers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from rich.text import Text

from fast_agent.commands.model_capabilities import (
    describe_service_tier_state,
    resolve_reasoning_effort,
    resolve_reasoning_effort_spec,
    resolve_resolved_model,
    resolve_service_tier_supported,
    resolve_task_budget_supported,
    resolve_task_budget_tokens,
    resolve_text_verbosity,
    resolve_text_verbosity_spec,
    resolve_web_fetch_enabled,
    resolve_web_fetch_supported,
    resolve_web_search_enabled,
    resolve_web_search_supported,
    resolve_x_search_enabled,
    resolve_x_search_supported,
)
from fast_agent.constants import TERMINAL_BYTES_PER_TOKEN
from fast_agent.history.compaction import uses_native_compaction
from fast_agent.llm.compaction_support import (
    CompactAt,
    compaction_trigger_tokens,
    in_request_compaction_trigger,
    resolve_compact_at,
)
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_display_name import (
    resolve_llm_display_name,
    resolve_resolved_model_display_name,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import (
    ReasoningEffortSpec,
    available_reasoning_values,
    format_reasoning_setting,
    persistent_budget_label,
)
from fast_agent.llm.task_budget import format_task_budget_tokens
from fast_agent.llm.terminal_output_limits import (
    calculate_terminal_output_limit_for_max_tokens,
)
from fast_agent.llm.text_verbosity import format_text_verbosity
from fast_agent.utils.action_normalization import (
    enabled_disabled_label as enabled_label,
)
from fast_agent.utils.numeric import finite_number_or_none, positive_int_or_none
from fast_agent.utils.text import strip_str_to_none

_STRUCTURED_OUTPUT_LABELS: dict[str | None, str] = {
    "schema": "schema",
    "object": "object",
}

_STRUCTURED_TOOL_POLICY_LABELS: dict[str | None, str] = {
    "defer": "two-phase (tools first, schema-only final)",
    "no_tools": "structured-only (regular tools suppressed)",
    "always": "same-request compatible",
}

if TYPE_CHECKING:
    from fast_agent.commands.context import CommandContext
    from fast_agent.commands.results import CommandOutcome
    from fast_agent.config import CompactionSettings
    from fast_agent.interfaces import FastAgentLLMProtocol
    from fast_agent.llm.resolved_model import ResolvedModelSpec
    from fast_agent.mcp.types import McpAgentProtocol


@runtime_checkable
class ResponseTransportAware(Protocol):
    @property
    def configured_transport(self) -> str | None: ...

    @property
    def active_transport(self) -> str | None: ...


@runtime_checkable
class ShellRuntimeAware(Protocol):
    @property
    def shell_runtime(self): ...


@dataclass(frozen=True, slots=True)
class _DetailRow:
    label: str
    value: str
    emphasize: bool = False
    hint: str | None = None


def _transport_label(value: object) -> str | None:
    return strip_str_to_none(value)


def format_shell_budget(byte_limit: int, source: str) -> str:
    estimated_tokens = max(int(byte_limit / TERMINAL_BYTES_PER_TOKEN), 1)
    return f"{byte_limit:,} bytes (~{_format_token_estimate(estimated_tokens)} tokens, {source})"


def _format_token_estimate(estimated_tokens: int) -> str:
    if estimated_tokens >= 1000:
        compact = estimated_tokens / 1000
        formatted = f"{compact:.1f}".rstrip("0").rstrip(".")
        return f"{formatted}k"
    return str(estimated_tokens)


def format_reasoning_allowed_values(spec: ReasoningEffortSpec) -> str:
    allowed = ", ".join(available_reasoning_values(spec))
    if spec.kind != "budget" or not spec.budget_presets:
        return allowed
    return (
        f"{allowed} (presets; any value between {spec.min_budget_tokens} "
        f"and {spec.max_budget_tokens} is allowed)"
    )


def styled_model_line(
    label: str,
    value: str,
    *,
    suffix: str = ".",
    emphasize_value: bool = False,
) -> Text:
    line = Text()
    line.append(f"{label}: ", style="dim")
    value_style = "bold cyan" if emphasize_value else "cyan"
    line.append(value, style=value_style)
    if suffix:
        line.append(suffix, style="dim")
    return line


def styled_selected_with_allowed(label: str, selected: str, allowed: str) -> Text:
    line = Text()
    line.append(f"{label}: ", style="dim")
    line.append(selected, style="bold cyan")
    line.append(". Allowed values: ", style="dim")
    line.append(allowed, style="cyan")
    line.append(".", style="dim")
    return line


def styled_set_line(label: str, selected: str) -> Text:
    line = Text()
    line.append(f"{label}: ", style="dim")
    line.append("set to ", style="dim")
    line.append(selected, style="bold cyan")
    line.append(".", style="dim")
    return line


def styled_switch_line(previous: str, current: str) -> Text:
    line = Text()
    line.append("Model: ", style="dim")
    line.append("switched from ", style="dim")
    line.append(previous, style="cyan")
    line.append(" to ", style="dim")
    line.append(current, style="bold cyan")
    line.append(".", style="dim")
    return line


def _render_sampling_overrides(llm: FastAgentLLMProtocol) -> str | None:
    request_params = llm.default_request_params
    if request_params is None:
        return None

    parts: list[str] = []
    for label, value in (
        ("temperature", request_params.temperature),
        ("top_p", request_params.top_p),
        ("top_k", request_params.top_k),
        ("min_p", request_params.min_p),
        ("presence_penalty", request_params.presence_penalty),
        ("frequency_penalty", request_params.frequency_penalty),
        ("repetition_penalty", request_params.repetition_penalty),
    ):
        sampling_value = finite_number_or_none(value)
        if sampling_value is None:
            continue
        parts.append(f"{label}={_format_sampling_value(sampling_value)}")

    if not parts:
        return None
    return ", ".join(parts)


def _format_sampling_value(value: object) -> str:
    if isinstance(value, float):
        rounded = round(value, 6)
        if rounded.is_integer():
            return f"{rounded:.1f}"
        return f"{rounded:.6f}".rstrip("0").rstrip(".")
    return str(value)


def _provider_value(llm: FastAgentLLMProtocol) -> str:
    return llm.provider.config_name


def _identity_rows(
    llm: "FastAgentLLMProtocol",
    resolved_model: "ResolvedModelSpec | None",
) -> list[_DetailRow]:
    selected_model = (
        resolved_model.selected_model_name if resolved_model is not None else llm.model_name
    )
    wire_model = resolved_model.wire_model_name if resolved_model is not None else llm.model_name
    display_model = resolve_llm_display_name(llm) or wire_model

    rows: list[_DetailRow] = [_DetailRow("Provider", _provider_value(llm), emphasize=True)]
    if selected_model:
        rows.append(_DetailRow("Selected model", selected_model, emphasize=True))
    if display_model and display_model not in {selected_model, wire_model}:
        rows.append(_DetailRow("Display model", display_model))
    if wire_model and wire_model != selected_model:
        rows.append(_DetailRow("Wire model", wire_model))
    return rows


def _format_compaction_value(
    llm: "FastAgentLLMProtocol",
    resolved_model: "ResolvedModelSpec | None",
    compaction_settings: "CompactionSettings",
) -> str:
    in_request_trigger = in_request_compaction_trigger(llm, compaction_settings)
    if in_request_trigger is not None:
        compaction = "provider-native (in-request)"
    elif uses_native_compaction(llm, compaction_settings):
        compaction = "provider-native (on-demand)"
    else:
        compaction = "client (fast-agent summary)"

    if not compaction_settings.auto:
        return f"{compaction}; auto-compaction off"

    usage = llm.usage_accumulator
    window = usage.context_window_size if usage else None
    if window is None and resolved_model is not None:
        window = positive_int_or_none(resolved_model.context_window)

    compact_at = resolve_compact_at(llm, compaction_settings)
    effective_trigger = (
        in_request_trigger
        if in_request_trigger is not None
        else compaction_trigger_tokens(llm, compaction_settings, window)
    )
    if effective_trigger is not None and effective_trigger != compact_at.trigger_tokens(window):
        trigger_description = CompactAt(tokens=effective_trigger).describe(window)
    else:
        trigger_description = compact_at.describe(window)
    return f"{compaction}; auto at {trigger_description}"


def _format_structured_output_value(resolved_model: "ResolvedModelSpec") -> str:
    json_mode = resolved_model.json_mode
    structured_output = _STRUCTURED_OUTPUT_LABELS.get(json_mode)
    if structured_output is None and json_mode is None and resolved_model.model_params is not None:
        structured_output = "prompt-only + local validation"
    elif structured_output is None:
        structured_output = "unknown (defaulting to provider behavior)"

    policy = resolved_model.structured_tool_policy
    structured_tools = _STRUCTURED_TOOL_POLICY_LABELS.get(policy, "default policy")
    return f"{structured_output} · {structured_tools}"


def _transport_row(
    llm: "FastAgentLLMProtocol",
    resolved_model: "ResolvedModelSpec | None",
) -> _DetailRow | None:
    if resolved_model is None:
        return None
    response_transports = resolved_model.response_transports
    if not response_transports:
        return None

    supported = ", ".join(response_transports)
    configured = (
        _transport_label(llm.configured_transport)
        if isinstance(llm, ResponseTransportAware)
        else None
    )
    active = (
        _transport_label(llm.active_transport) if isinstance(llm, ResponseTransportAware) else None
    )

    if active is not None:
        if configured in {"websocket", "auto"} and active == "sse":
            hint = f"(websocket fallback; configured: {configured}; available: {supported})"
        elif configured is not None and configured != active:
            hint = f"(configured: {configured}; available: {supported})"
        elif len(response_transports) > 1:
            hint = f"(available: {supported})"
        else:
            hint = None
        return _DetailRow("Transport", active, emphasize=True, hint=hint)

    if configured is not None:
        hint = f"(available: {supported})" if len(response_transports) > 1 else None
        return _DetailRow("Transport", configured, emphasize=True, hint=hint)

    return _DetailRow("Transport", supported)


def _resolve_shell_budget_line(
    *,
    ctx: "CommandContext",
    agent: McpAgentProtocol | object,
    max_output_tokens: int | None,
    wire_model_name: str,
) -> str | None:
    if isinstance(agent, ShellRuntimeAware):
        shell_runtime = agent.shell_runtime
        if shell_runtime is not None:
            runtime_limit = shell_runtime.output_byte_limit
            if runtime_limit > 0:
                return format_shell_budget(runtime_limit, "active runtime")

    settings = ctx.resolve_settings()
    shell_config = settings.shell_execution
    config_limit = positive_int_or_none(shell_config.output_byte_limit)
    if shell_config.output_byte_limit_selection == "explicit" and config_limit is not None:
        return format_shell_budget(config_limit, "config override")

    if shell_config.output_byte_limit_selection == "auto":
        max_output_tokens = positive_int_or_none(max_output_tokens)
        if max_output_tokens is None:
            return None
        return format_shell_budget(
            calculate_terminal_output_limit_for_max_tokens(max_output_tokens),
            "auto from model",
        )

    model_override = (
        ModelDatabase.get_shell_output_byte_limit(wire_model_name) if wire_model_name else None
    )
    if model_override is not None:
        return format_shell_budget(
            model_override,
            "model catalog",
        )

    if config_limit is not None:
        return format_shell_budget(config_limit, "global default")
    return None


def _limits_rows(
    *,
    ctx: "CommandContext",
    agent: object,
    llm: "FastAgentLLMProtocol",
    resolved_model: "ResolvedModelSpec | None",
    include_shell_budget: bool,
) -> list[_DetailRow]:
    rows: list[_DetailRow] = []
    context_window = (
        positive_int_or_none(resolved_model.context_window) if resolved_model is not None else None
    )
    if context_window is not None:
        rows.append(_DetailRow("Context window", f"{context_window:,} tokens"))

    if include_shell_budget and resolved_model is not None:
        max_output_tokens = positive_int_or_none(resolved_model.max_output_tokens)
        if max_output_tokens is not None:
            rows.append(_DetailRow("Max output", f"{max_output_tokens:,} tokens"))
    else:
        max_output_tokens = None

    compaction_settings = ctx.resolve_settings().compaction
    rows.append(
        _DetailRow(
            "Compaction",
            _format_compaction_value(llm, resolved_model, compaction_settings),
        )
    )

    if include_shell_budget and resolved_model is not None:
        shell_budget = _resolve_shell_budget_line(
            ctx=ctx,
            agent=agent,
            max_output_tokens=max_output_tokens,
            wire_model_name=resolved_model.wire_model_name,
        )
        if shell_budget is not None:
            rows.append(_DetailRow("Shell budget", shell_budget))

    return rows


def _capabilities_rows(
    llm: "FastAgentLLMProtocol",
    resolved_model: "ResolvedModelSpec | None",
) -> list[_DetailRow]:
    rows: list[_DetailRow] = []
    if resolved_model is not None:
        rows.append(
            _DetailRow("Structured output", _format_structured_output_value(resolved_model))
        )
        model_params = resolved_model.model_params
        if (
            resolved_model.provider == Provider.CODEX_RESPONSES
            and model_params is not None
            and model_params.codex_responses_lite
        ):
            lite = "on" if resolved_model.model_config.lite else "off (enable with ?lite=on)"
            rows.append(_DetailRow("Responses Lite", lite))

    wire_model_name = (
        resolved_model.wire_model_name if resolved_model is not None else llm.model_name or ""
    )
    if wire_model_name:
        transport = _transport_row(llm, resolved_model)
        if transport is not None:
            rows.append(transport)
    return rows


def _settings_rows(
    llm: "FastAgentLLMProtocol",
    *,
    include_runtime_settings: bool,
    include_reasoning: bool,
) -> list[_DetailRow]:
    rows: list[_DetailRow] = []

    if include_reasoning:
        reasoning_spec = resolve_reasoning_effort_spec(llm)
        if reasoning_spec is not None:
            current = format_reasoning_setting(
                resolve_reasoning_effort(llm) or reasoning_spec.default
            )
            rows.append(
                _DetailRow(
                    "Reasoning",
                    current,
                    emphasize=True,
                    hint=f"({format_reasoning_allowed_values(reasoning_spec)})",
                )
            )
            if current == "persistent":
                rows.append(
                    _DetailRow(
                        "Time budget",
                        persistent_budget_label(llm.provider),
                        hint="/stop to interrupt",
                    )
                )

    if include_runtime_settings:
        text_verbosity_spec = resolve_text_verbosity_spec(llm)
        if text_verbosity_spec is not None:
            rows.append(
                _DetailRow(
                    "Text verbosity",
                    format_text_verbosity(
                        resolve_text_verbosity(llm) or text_verbosity_spec.default
                    ),
                )
            )

        if resolve_service_tier_supported(llm):
            rows.append(_DetailRow("Service tier", describe_service_tier_state(llm)))

        if resolve_task_budget_supported(llm):
            rows.append(
                _DetailRow(
                    "Task budget", format_task_budget_tokens(resolve_task_budget_tokens(llm))
                )
            )

        if resolve_web_search_supported(llm):
            rows.append(_DetailRow("Web search", enabled_label(resolve_web_search_enabled(llm))))

        if resolve_x_search_supported(llm):
            rows.append(_DetailRow("X Search", enabled_label(resolve_x_search_enabled(llm))))

        if resolve_web_fetch_supported(llm):
            rows.append(_DetailRow("Web fetch", enabled_label(resolve_web_fetch_enabled(llm))))

    sampling_overrides = _render_sampling_overrides(llm)
    if sampling_overrides:
        rows.append(_DetailRow("Sampling", sampling_overrides))

    return rows


def _render_detail_sections(sections: list[list[_DetailRow]]) -> Text:
    non_empty = [section for section in sections if section]
    if not non_empty:
        return Text()

    label_width = max(len(row.label) for section in non_empty for row in section)
    lines: list[Text] = []
    for section_index, section in enumerate(non_empty):
        if section_index > 0:
            lines.append(Text())
        for row in section:
            line = Text()
            line.append(f"{row.label:<{label_width}}  ", style="dim")
            line.append(row.value, style="bold cyan" if row.emphasize else "cyan")
            if row.hint:
                line.append(f"  {row.hint}", style="dim")
            lines.append(line)

    return Text("\n").join(lines)


def add_model_details(
    outcome: CommandOutcome,
    *,
    ctx: "CommandContext",
    agent: object,
    llm: "FastAgentLLMProtocol",
    include_shell_budget: bool,
    include_runtime_settings: bool = False,
    include_reasoning: bool = False,
) -> None:
    resolved_model = resolve_resolved_model(llm)
    sections = [
        _identity_rows(llm, resolved_model),
        _limits_rows(
            ctx=ctx,
            agent=agent,
            llm=llm,
            resolved_model=resolved_model,
            include_shell_budget=include_shell_budget,
        ),
        _capabilities_rows(llm, resolved_model),
        _settings_rows(
            llm,
            include_runtime_settings=include_runtime_settings,
            include_reasoning=include_reasoning,
        ),
    ]
    body = _render_detail_sections(sections)
    if body.plain:
        outcome.add_message(body, channel="system", right_info="model")


def format_model_switch_value(resolved_model: "ResolvedModelSpec | None") -> str:
    if resolved_model is None:
        return "<unknown>"

    display_name = (
        resolve_resolved_model_display_name(resolved_model) or resolved_model.wire_model_name
    )
    if display_name not in (
        resolved_model.selected_model_name,
        resolved_model.wire_model_name,
    ):
        return (
            f"{resolved_model.selected_model_name} "
            f"(display: {display_name}) → {resolved_model.wire_model_name}"
        )

    if resolved_model.selected_model_name != resolved_model.wire_model_name:
        return f"{resolved_model.selected_model_name} → {resolved_model.wire_model_name}"

    return resolved_model.selected_model_name or "<unknown>"
