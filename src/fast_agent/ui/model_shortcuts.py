"""Model-control shortcut helpers for the interactive prompt."""

from __future__ import annotations

from fast_agent.commands.model_capabilities import SERVICE_TIER_VALUES, ServiceTierValue
from fast_agent.llm.reasoning_effort import (
    ReasoningEffortSetting,
    ReasoningEffortSpec,
    available_reasoning_values,
    parse_reasoning_setting,
    validate_reasoning_setting,
)
from fast_agent.llm.text_verbosity import (
    TextVerbosityLevel,
    TextVerbositySpec,
    available_text_verbosity_values,
    parse_text_verbosity,
)
from fast_agent.utils.collections import cycle_next, unique_preserve_order


def _shortcut_reasoning_values(spec: ReasoningEffortSpec) -> list[str]:
    values = [
        token
        for token in available_reasoning_values(spec)
        if token != "default"
        and not (
            token == "off" and spec.kind == "effort" and "none" in (spec.allowed_efforts or [])
        )
    ]
    if "auto" in values:
        values = [token for token in values if token != "auto"] + ["auto"]
    return values


def cycle_reasoning_setting(
    current: ReasoningEffortSetting | None,
    spec: ReasoningEffortSpec | None,
) -> ReasoningEffortSetting | None:
    if spec is None:
        return None

    candidates: list[ReasoningEffortSetting] = []
    for token in _shortcut_reasoning_values(spec):
        parsed = parse_reasoning_setting(token)
        if parsed is None:
            continue
        try:
            candidates.append(validate_reasoning_setting(parsed, spec))
        except ValueError:
            continue

    candidates = unique_preserve_order(candidates)
    return cycle_next(current, candidates, default=spec.default)


def cycle_text_verbosity(
    current: TextVerbosityLevel | None,
    spec: TextVerbositySpec | None,
) -> TextVerbosityLevel | None:
    if spec is None:
        return None

    candidates = [
        value
        for token in available_text_verbosity_values(spec)
        if (value := parse_text_verbosity(token)) is not None
    ]
    candidates = unique_preserve_order(candidates)
    return cycle_next(current, candidates, default=spec.default)


def cycle_service_tier(
    service_tier: ServiceTierValue | None,
    *,
    allowed_tiers: tuple[ServiceTierValue, ...] | None = None,
) -> ServiceTierValue | None:
    tiers = SERVICE_TIER_VALUES if allowed_tiers is None else allowed_tiers
    available = unique_preserve_order(tier for tier in tiers if tier in SERVICE_TIER_VALUES)
    return cycle_next(service_tier, (*available, None))
