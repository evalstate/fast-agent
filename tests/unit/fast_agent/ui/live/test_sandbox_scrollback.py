"""Sandbox rows committed to native terminal scrollback, not the mutable tail."""

from __future__ import annotations

from io import StringIO
from typing import TYPE_CHECKING

import pytest

from fast_agent.ptc.search import ToolSearchResult, ToolSearchSourceResult
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer, strip_ansi

if TYPE_CHECKING:
    from fast_agent.ui.live.styles import DisclosureLevel


@pytest.fixture
def reducer() -> ActivityReducer:
    reducer = ActivityReducer(SessionActivityStore())
    reducer.begin_turn("run")
    return reducer


def _committed(reducer: ActivityReducer, level: DisclosureLevel) -> str:
    reducer.end_turn()
    stream = StringIO()
    renderer = PrimaryStreamRenderer(
        stream, cols=120, rows=24, disclosure=level, glyph_mode="unicode", no_color=True
    )
    renderer.flush_sealed(reducer.store)
    text = strip_ansi(stream.getvalue())
    for hint in ("▸", "▾", "Enter", "c copy", "o copy", "r copy"):
        assert hint not in text
    return text


def test_minimal_coalesces_adjacent_cells_into_one_read(reducer: ActivityReducer) -> None:
    for name in ("one.md", "two.md"):
        reducer.start_sandbox_cell(name, f'open("{name}").read()')
        reducer.finish_sandbox_cell(
            name, result_text="Script completed in 0.1s (0 calls)\nResult:\nsecret"
        )

    text = _committed(reducer, "minimal")
    assert "read one.md, two.md" in text
    assert "open(" not in text and "secret" not in text


@pytest.mark.parametrize("level", ["calm", "detail"])
def test_parallel_children_keep_start_order_and_recovered_failure(
    reducer: ActivityReducer, level: DisclosureLevel
) -> None:
    reducer.start_sandbox_cell("sb", "await collect()")
    names = ("west", "east", "south", "north")
    for name in names:
        reducer.start_sandbox_child_call(name, "shell", {"command": f"check {name}"})
    for name in reversed(names):
        summary = "denied" if name == "east" else "ready"
        reducer.finish_sandbox_child_call(
            name, is_error=name == "east", result_text=f"{summary}\nprivate {name}"
        )
    reducer.finish_sandbox_cell("sb", result_text="Script completed in 0.2s (4 calls)")

    text = _committed(reducer, level)
    rows = [line for line in text.splitlines() if "#" in line]
    assert len(rows) == len(names)
    for number, name in enumerate(names, 1):
        row = rows[number - 1]
        assert f"#{number} " in row and "shell" in row and f"check {name}" in row
    assert "✗" in rows[1] and "denied" in rows[1]
    assert "private" not in text
    assert "ready\nprivate west" in [a.content for a in reducer.store.copyable_artifacts()]


@pytest.mark.parametrize("level", ["calm", "detail"])
def test_search_shows_source_below_numbered_summary_not_signature(
    reducer: ActivityReducer, level: DisclosureLevel
) -> None:
    reducer.start_sandbox_cell("sb", "discover()")
    result = ToolSearchResult(
        "async def docs__find(): ...",
        "1 match",
        sources=(ToolSearchSourceResult("docs", 1, 1, "docs__find"),),
    )
    LiveDisplay(reducer.store, reducer).show_tool_search({"query": "guide"}, result)
    reducer.finish_sandbox_cell("sb", result_text="Script completed in 0.2s (1 call)")

    text = _committed(reducer, level)
    rows = text.splitlines()
    (heading,) = [row for row in rows if "#1" in row]
    assert "╰─ #1" in heading and "guide" in heading and "1 match" in heading
    source = rows[rows.index(heading) + 1]
    assert "docs" in source and "find" in source
    assert "async def" not in text


@pytest.mark.parametrize("level", ["calm", "detail"])
def test_print_and_return_each_appear_once_with_originals_for_copy(
    reducer: ActivityReducer, level: DisclosureLevel
) -> None:
    stdout, result = '{"posted":10}', '{"pending":20}'
    reducer.start_sandbox_cell("sb", "run()")
    reducer.finish_sandbox_cell(
        "sb",
        result_text=f"Script completed in 0.1s (0 calls)\nOutput:\n{stdout}\nResult:\n{result}",
    )

    text = _committed(reducer, level)
    assert text.count("posted") == text.count("pending") == 1
    assert text.index("stdout") < text.index("posted") < text.index("result")
    assert text.index("result") < text.index("pending")
    if level == "detail":
        assert '{\n  "posted": 10\n}' in text
        assert '{\n  "pending": 20\n}' in text
    assert [a.content for a in reducer.store.copyable_artifacts()][-2:] == [stdout, result]


def test_fullscreen_expansion_does_not_lift_scrollback_caps(reducer: ActivityReducer) -> None:
    cell = reducer.start_sandbox_cell("sb", "run()")
    stdout = "line\n" * 45 + "stdout tail"
    result = "x" * 3000 + "result tail"
    reducer.finish_sandbox_cell(
        "sb",
        result_text=f"Script completed in 0.1s (0 calls)\nOutput:\n{stdout}\nResult:\n{result}",
    )
    cell.expanded = True
    cell.auto_expanded_reason = "user"

    text = _committed(reducer, "detail")
    assert "line\nline" in text and "x" * 100 in text
    assert "stdout tail" not in text and "result tail" not in text
    assert "/copy for full stdout" in text and "/copy for full result" in text
    assert [a.content for a in reducer.store.copyable_artifacts()][-2:] == [stdout, result]


def test_standalone_tool_respects_preview_cap_after_json_formatting(
    reducer: ActivityReducer,
) -> None:
    result = "[" + ",".join(str(n) for n in range(60)) + "]"
    reducer.start_tool_call("list_pages", tool_use_id="pages")
    reducer.finish_tool_call("pages", result_text=result)

    text = _committed(reducer, "detail")
    assert "[\n  0,\n  1," in text
    assert "  59\n" not in text
    assert "/copy for full result" in text
    assert reducer.store.copyable_artifacts()[-1].content == result


def test_empty_stdout_does_not_get_an_uncopyable_branch(reducer: ActivityReducer) -> None:
    reducer.start_sandbox_cell("sb", "run()")
    reducer.start_sandbox_child_call("c", "read")
    reducer.finish_sandbox_child_call("c", result_text="content")
    reducer.finish_sandbox_cell("sb", result_text="Script completed in 0.1s (1 call)\nOutput:\n   ")
    text = _committed(reducer, "detail")
    assert "╰─ #1" in text and "stdout" not in text
