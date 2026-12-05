from pathlib import Path

import pytest

from fast_agent.agents.agent_types import AgentType
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting, ReasoningEffortSpec
from fast_agent.llm.text_verbosity import TextVerbositySpec
from fast_agent.ui.enhanced_prompt import (
    _can_fit_shell_path_and_version,
    _fit_shell_identity_for_toolbar,
    _fit_shell_path_for_toolbar,
    _format_context_usage_percent_for_toolbar,
    _format_parent_current_path,
    _format_toolbar_agent_identity,
    _left_truncate_with_ellipsis,
    _render_model_gauges,
)


@pytest.mark.parametrize(
    ("text", "budget", "expected"),
    [
        pytest.param("current", 10, "current", id="keeps-short-text"),
        pytest.param("superlongcurrent", 8, "…current", id="truncates-from-left"),
        pytest.param("superlongcurrent", 1, "…", id="single-char-budget"),
    ],
)
def test_left_truncate_with_ellipsis(text: str, budget: int, expected: str) -> None:
    assert _left_truncate_with_ellipsis(text, budget) == expected


def test_format_parent_current_path_prefers_parent_and_current() -> None:
    assert _format_parent_current_path(Path("parent/current")) == "parent/current"


@pytest.mark.parametrize(
    ("path", "width", "expected"),
    [
        pytest.param(
            Path("parent/current"), len("parent/current"), "parent/current", id="parent-current"
        ),
        pytest.param(Path("verylongparent/current"), len("current"), "current", id="current-only"),
        pytest.param(Path("verylongparent/superlongcurrent"), 8, "…current", id="left-truncated"),
        pytest.param(Path("parent/current"), 0, "", id="zero-width"),
    ],
)
def test_fit_shell_path_for_toolbar(path: Path, width: int, expected: str) -> None:
    assert _fit_shell_path_for_toolbar(path, width) == expected


@pytest.mark.parametrize(
    ("percent", "expected"),
    [
        pytest.param(None, None, id="none"),
        pytest.param(0.9, "0.90%", id="low-sub-1"),
        pytest.param(3.1, "3.10%", id="low"),
        pytest.param(15.1, "15.1%", id="medium"),
        pytest.param(99.94, "99.9%", id="medium-near-100"),
        pytest.param(100.0, "100%+", id="high-exact-100"),
        pytest.param(145.2, "100%+", id="high-over-100"),
        pytest.param(-1, "0.00%", id="negative-clamped"),
    ],
)
def test_format_context_usage_percent_for_toolbar(
    percent: float | None, expected: str | None
) -> None:
    assert _format_context_usage_percent_for_toolbar(percent) == expected


@pytest.mark.parametrize(
    ("path", "width", "expected"),
    [
        pytest.param(
            Path("parent/current"),
            len("parent/current | fast-agent 1.2.3"),
            "parent/current | fast-agent 1.2.3",
            id="parent-current-with-version",
        ),
        pytest.param(
            Path("verylongparent/current"),
            len("current | fast-agent 1.2.3"),
            "current | fast-agent 1.2.3",
            id="current-with-version",
        ),
        pytest.param(
            Path("verylongparent/superlongcurrent"),
            8,
            "…current",
            id="tight-path-only-fallback",
        ),
    ],
)
def test_fit_shell_identity_for_toolbar(path: Path, width: int, expected: str) -> None:
    assert _fit_shell_identity_for_toolbar(path, "fast-agent 1.2.3", width) == expected


@pytest.mark.parametrize(
    ("path", "width", "expected"),
    [
        pytest.param(
            Path("parent/current"),
            len("parent/current | fast-agent 1.2.3"),
            True,
            id="parent-current-fits",
        ),
        pytest.param(
            Path("verylongparent/current"),
            len("current | fast-agent 1.2.3"),
            True,
            id="current-fits",
        ),
        pytest.param(Path("verylongparent/superlongcurrent"), 12, False, id="none-fit"),
    ],
)
def test_can_fit_shell_path_and_version(path: Path, width: int, expected: bool) -> None:
    assert _can_fit_shell_path_and_version(path, "fast-agent 1.2.3", width) is expected


@pytest.mark.parametrize(
    ("verbosity", "verbosity_spec", "expected"),
    [
        pytest.param(None, None, "<style bg='ansigreen'>⣶</style>", id="standalone-reasoning"),
        pytest.param(
            "medium",
            TextVerbositySpec(default="medium"),
            "<style bg='ansigreen'>⢰</style><style bg='ansiyellow'>⡆</style>",
            id="paired-reasoning-and-verbosity",
        ),
    ],
)
def test_render_model_gauges(
    verbosity: str | None, verbosity_spec: TextVerbositySpec | None, expected: str
) -> None:
    reasoning_spec = ReasoningEffortSpec(
        kind="effort",
        allowed_efforts=["low", "medium", "high"],
        default=ReasoningEffortSetting(kind="effort", value="medium"),
    )
    gauges = _render_model_gauges(
        ReasoningEffortSetting(kind="effort", value="medium"),
        reasoning_spec,
        verbosity,
        verbosity_spec,
    )
    assert gauges == expected


class _StubAgent:
    def __init__(self, agent_type: AgentType) -> None:
        self.agent_type = agent_type


def test_format_toolbar_agent_identity_escapes_prompt_toolkit_html() -> None:
    identity = _format_toolbar_agent_identity("research<draft&1>", "bad'color", None)
    assert identity == (
        " <style fg='bad&#x27;color' bg='ansiblack'> research&lt;draft&amp;1&gt; </style>"
    )


def test_format_toolbar_agent_identity_omits_badge_for_basic_agent() -> None:
    identity = _format_toolbar_agent_identity("agent", "ansiblue", _StubAgent(AgentType.BASIC))
    assert "[S]" not in identity
    assert " agent </style>" in identity
