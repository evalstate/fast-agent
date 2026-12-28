"""Contracts for pretty-printing complete JSON results in the fullscreen transcript."""

from __future__ import annotations

import json

import pytest
from rich.console import Console

from fast_agent.ui.live.json_display import format_json_result


@pytest.mark.parametrize("no_color", [False, True])
def test_json_layout_and_semantic_colors(no_color: bool) -> None:
    source = ' \n {"items" \t: [ "hi", -1.25e+2, true, false, null, { }, [ ] ]}\r\n'
    result = format_json_result(source, no_color=no_color)
    assert result is not None
    assert result.no_wrap is False
    assert (
        result.plain
        == """{
  "items": [
    "hi",
    -1.25e+2,
    true,
    false,
    null,
    {},
    []
  ]
}"""
    )
    if no_color:
        assert not result.spans
        return
    console = Console(color_system="standard")
    for token, expected in (
        ('"items"', "cyan"),
        ('"hi"', "green"),
        ("-1.25e+2", "yellow"),
        ("true", "magenta"),
        ("false", "magenta"),
        ("null", "magenta"),
    ):
        color = result.get_style_at_offset(console, result.plain.index(token)).color
        assert color is not None and color.name == expected


def test_preserves_duplicate_keys_escapes_and_arbitrary_precision_numbers() -> None:
    digits = "9" * 5_000
    quoted = r'"a\"b\\c,{}:[]\n\u001b[31m\u009b\uD800 ☃"'
    source = '{"v":' + quoted + ',"v":-0,"v":1.234567890123456789e999,"v":' + digits + "}"
    result = format_json_result(source, no_color=False)
    assert result is not None
    assert result.plain.splitlines() == [
        "{",
        f'  "v": {quoted},',
        '  "v": -0,',
        '  "v": 1.234567890123456789e999,',
        f'  "v": {digits}',
        "}",
    ]


def test_terminal_controls_and_line_separators_stay_inside_one_json_string() -> None:
    source = '["[bold]\x9b31m\u2028\u2029"]'
    result = format_json_result(source, no_color=False)
    assert result is not None
    assert result.plain.splitlines() == ["[", r'  "[bold]\u009b31m\u2028\u2029"', "]"]
    assert json.loads(result.plain) == json.loads(source)
    assert format_json_result('["' + "\u2028" * 10_000 + '"]', no_color=False) is None


@pytest.mark.parametrize(
    "source",
    [
        "",
        "null",
        "true",
        "42",
        '"[1]"',
        "log: {}",
        "{}\n[]",
        "[1] trailing",
        "\u00a0{}",
        "[1,]",
        '{"v":',
        '{"v":NaN}',
        "[Infinity]",
        "[-Infinity]",
        '["\x1b[31m"]',
    ],
)
def test_only_complete_strict_json_containers(source: str) -> None:
    assert format_json_result(source, no_color=False) is None


def test_large_arrays_are_bounded_by_pretty_lines() -> None:
    source = "[" + ",".join(["0"] * 1_998) + "]"
    result = format_json_result(source, no_color=False)
    assert result is not None and len(result.plain.splitlines()) == 2_000
    assert len(result.spans) <= 2_000
    assert format_json_result("[0," + source[1:], no_color=False) is None
    assert format_json_result("[0," + source[1:], no_color=True) is None


def test_input_and_pretty_output_must_fit_the_character_budget() -> None:
    exact = '["' + "x" * (262_144 - 8) + '"]'
    result = format_json_result(exact, no_color=True)
    assert result is not None and len(result.plain) == 262_144
    assert format_json_result('["x' + exact[2:], no_color=True) is None
    assert format_json_result(" " * 262_143 + "[]", no_color=True) is None


@pytest.mark.parametrize("depth", [65, 10_000])
def test_excessive_nesting_falls_back_without_raising(depth: int) -> None:
    assert format_json_result("[" * depth + "]" * depth, no_color=False) is None
