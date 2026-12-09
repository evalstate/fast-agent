import io

import pytest
from rich.console import Console

from fast_agent.ui.markdown.renderables import build_markdown_renderable
from fast_agent.ui.message_styles import SHORT_RULE_WIDTH


def _render_lines(
    markdown: str,
    *,
    width: int = 80,
    code_theme: str = "monokai",
    soft_wrap: bool = False,
) -> list[str]:
    renderable = build_markdown_renderable(markdown, code_theme=code_theme, escape_xml=True)
    buf = io.StringIO()
    console = Console(file=buf, width=width, force_terminal=False)
    console.print(renderable, soft_wrap=soft_wrap)
    return buf.getvalue().splitlines()


@pytest.mark.parametrize("code_theme", ["monokai", "ansi_light"])
def test_nested_unordered_lists_cycle_bullet_glyphs_by_depth(code_theme: str) -> None:
    markdown = (
        "- Level zero\n"
        "  - Level one\n"
        "    - Level two\n"
        "      - Level three\n"
        "- Back to root\n"
    )

    lines = [line for line in _render_lines(markdown, code_theme=code_theme) if line]

    assert lines == [
        " • Level zero",
        "    ◦ Level one",
        "       ▪ Level two",
        "          • Level three",
        " • Back to root",
    ]


def test_nested_bullet_hanging_indent_alignment() -> None:
    markdown = (
        "- Depth zero item with enough text to wrap onto another line cleanly\n"
        "  - Depth one item with enough text to wrap onto another line cleanly\n"
        "    - Depth two item with enough text to wrap onto another line cleanly\n"
    )

    lines = [line for line in _render_lines(markdown, width=36) if line]

    depth_zero_start = next(i for i, line in enumerate(lines) if line.startswith(" • Depth zero"))
    depth_one_start = next(i for i, line in enumerate(lines) if line.startswith("    ◦ Depth one"))
    depth_two_start = next(
        i for i, line in enumerate(lines) if line.startswith("       ▪ Depth two")
    )

    assert depth_one_start > depth_zero_start + 1
    for cont in lines[depth_zero_start + 1 : depth_one_start]:
        assert cont.startswith("   ") and not cont.startswith("    ")

    assert depth_two_start > depth_one_start + 1
    for cont in lines[depth_one_start + 1 : depth_two_start]:
        assert cont.startswith("      ") and not cont.startswith("       ")

    assert len(lines) > depth_two_start + 1
    for cont in lines[depth_two_start + 1 :]:
        assert cont.startswith("         ") and not cont.startswith("          ")


def test_nested_bullets_preserve_soft_wrap_reflow_safety() -> None:
    long_child = (
        "Deeply nested item text that exceeds forty columns and stays unbroken when "
        "printed with soft_wrap enabled."
    )
    markdown = f"- Parent\n  - Child\n    - {long_child}\n"

    lines = [line for line in _render_lines(markdown, width=40, soft_wrap=True) if line]

    assert lines == [
        " • Parent",
        "    ◦ Child",
        f"       ▪ {long_child}",
    ]
    for line in lines:
        assert line == line.rstrip(" "), f"Unexpected trailing space padding: {line!r}"


def test_ordered_lists_and_horizontal_rules_remain_unchanged() -> None:
    markdown = (
        "1. First ordered\n"
        "   - Nested bullet under ordered\n"
        "2. Second ordered\n"
        "\n"
        "---\n"
    )

    lines = _render_lines(markdown, width=60)

    assert " 1 First ordered" in lines
    assert "    ◦ Nested bullet under ordered" in lines
    assert " 2 Second ordered" in lines
    assert "─" * SHORT_RULE_WIDTH in lines
