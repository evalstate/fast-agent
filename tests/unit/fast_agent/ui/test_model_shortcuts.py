"""Model controls shared by both Live hosts."""

from fast_agent.llm.reasoning_effort import ReasoningEffortSetting, ReasoningEffortSpec
from fast_agent.llm.text_verbosity import TextVerbositySpec
from fast_agent.ui.model_shortcuts import (
    cycle_reasoning_setting,
    cycle_text_verbosity,
)


def test_cycle_reasoning_setting_uses_available_values_order() -> None:
    spec = ReasoningEffortSpec(
        kind="effort",
        allowed_efforts=["low", "medium", "high"],
        allow_toggle_disable=True,
        default=ReasoningEffortSetting(kind="effort", value="medium"),
    )

    assert cycle_reasoning_setting(None, spec) == ReasoningEffortSetting(
        kind="effort", value="high"
    )
    assert cycle_reasoning_setting(
        ReasoningEffortSetting(kind="effort", value="high"), spec
    ) == ReasoningEffortSetting(kind="toggle", value=False)


def test_cycle_reasoning_setting_returns_to_adaptive_in_f6_rotation() -> None:
    spec = ReasoningEffortSpec(
        kind="effort",
        allowed_efforts=["low", "medium", "high"],
        allow_auto=True,
        allow_toggle_disable=True,
        default=ReasoningEffortSetting(kind="effort", value="auto"),
    )

    assert cycle_reasoning_setting(None, spec) == ReasoningEffortSetting(kind="effort", value="low")
    assert cycle_reasoning_setting(
        ReasoningEffortSetting(kind="effort", value="auto"), spec
    ) == ReasoningEffortSetting(kind="effort", value="low")
    assert cycle_reasoning_setting(
        ReasoningEffortSetting(kind="toggle", value=False), spec
    ) == ReasoningEffortSetting(kind="effort", value="auto")


def test_cycle_reasoning_setting_does_not_add_off_when_none_exists() -> None:
    spec = ReasoningEffortSpec(
        kind="effort",
        allowed_efforts=["none", "low", "medium", "high", "xhigh"],
        default=ReasoningEffortSetting(kind="effort", value="none"),
    )

    assert cycle_reasoning_setting(None, spec) == ReasoningEffortSetting(kind="effort", value="low")
    assert cycle_reasoning_setting(
        ReasoningEffortSetting(kind="effort", value="xhigh"), spec
    ) == ReasoningEffortSetting(kind="effort", value="none")


def test_cycle_text_verbosity_uses_spec_default_first() -> None:
    spec = TextVerbositySpec(allowed=("low", "medium", "high"), default="medium")

    assert cycle_text_verbosity(None, spec) == "high"
    assert cycle_text_verbosity("high", spec) == "low"
