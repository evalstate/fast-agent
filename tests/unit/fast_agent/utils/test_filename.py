from __future__ import annotations

import pytest

from fast_agent.utils.filename import sanitize_filename_component, sanitize_filename_suffix


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("agent-1_run.trace", "agent-1_run.trace", id="common-safe-characters"),
        pytest.param("café-東京", "café-東京", id="unicode-alphanumerics"),
        pytest.param("My Agent/row:1", "My_Agent_row_1", id="unsafe-characters"),
        pytest.param("  ../agent!!!  ", "agent", id="outer-separators"),
        pytest.param("__agent__", "agent", id="outer-underscores"),
        pytest.param("", "item", id="empty-uses-fallback"),
        pytest.param("///", "item", id="only-slashes-use-fallback"),
        pytest.param("...", "item", id="only-dots-use-fallback"),
        pytest.param("CON", "item", id="windows-reserved-con"),
        pytest.param("nul.txt", "item", id="windows-reserved-nul-with-suffix"),
        pytest.param("COM1", "item", id="windows-reserved-com1"),
    ],
)
def test_sanitize_filename_component(value: str, expected: str) -> None:
    assert sanitize_filename_component(value, fallback="item") == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("openai/gpt-4o mini", "openai_gpt-4o_mini", id="path-and-space-separators"),
        pytest.param("café/東京 agent", "café_東京_agent", id="unicode-alphanumerics"),
        pytest.param("  ../agent!!!  ", "agent", id="collapses-and-strips-separators"),
        pytest.param("__", "item", id="only-underscores-use-fallback"),
        pytest.param("!!!", "item", id="only-punctuation-uses-fallback"),
        pytest.param("aux", "item", id="windows-reserved-aux"),
        pytest.param("LPT9.log", "item", id="windows-reserved-lpt9-with-suffix"),
    ],
)
def test_sanitize_filename_suffix(value: str, expected: str) -> None:
    assert sanitize_filename_suffix(value, fallback="item") == expected
