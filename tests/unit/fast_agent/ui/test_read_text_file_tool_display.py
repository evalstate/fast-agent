import pytest
from mcp_types import CallToolResult, TextContent

from fast_agent.config import Settings, ShellSettings
from fast_agent.mcp.tool_result_metadata import (
    ToolResultDisplayMetadata,
    update_tool_result_display_metadata,
)
from fast_agent.ui import console
from fast_agent.ui.console_display import ConsoleDisplay
from fast_agent.ui.tool_display import ToolDisplay


def _full_display(output_display_lines: int | None = None) -> ConsoleDisplay:
    config = (
        Settings(shell_execution=ShellSettings(output_display_lines=output_display_lines))
        if output_display_lines is not None
        else None
    )
    return ConsoleDisplay(config=config, tool_display_layout="full")


def _render_read_result(
    text: str,
    *,
    output_display_lines: int,
    metadata: ToolResultDisplayMetadata | None = None,
    type_label: str | None = None,
) -> str:
    display = _full_display(output_display_lines)
    result = CallToolResult(content=[TextContent(type="text", text=text)], is_error=False)
    if metadata is not None:
        update_tool_result_display_metadata(result, metadata)
    with console.console.capture() as capture:
        if type_label is None:
            display.show_tool_result(result, name="dev", tool_name="read_text_file")
        else:
            display.show_tool_result(
                result, name="dev", tool_name="read_text_file", type_label=type_label
            )
    return capture.get()


@pytest.mark.parametrize(
    ("tool_args", "must_contain", "must_omit"),
    [
        pytest.param(
            {
                "path": "/tmp/" + "/".join(["very-long-directory-name"] * 8) + "/target_file.py",
                "line": 93,
                "limit": 30,
            },
            ("The assistant is reading 30 lines from", "(offset 93).", "target_file.py"),
            (),
            id="summary-with-offset",
        ),
        pytest.param(
            {"path": "/tmp/example.py", "line": True, "limit": True},
            ("The assistant is reading a file from",),
            ("offset True", "1 line"),
            id="ignores-boolean-line-and-limit",
        ),
    ],
)
def test_read_text_file_tool_call_summary(
    tool_args: dict[str, object],
    must_contain: tuple[str, ...],
    must_omit: tuple[str, ...],
) -> None:
    display = _full_display()
    with console.console.capture() as capture:
        display.show_tool_call(tool_name="read_text_file", tool_args=tool_args, name="dev")

    rendered = capture.get()
    for text in must_contain:
        assert text in rendered
    for text in must_omit:
        assert text not in rendered


@pytest.mark.parametrize(
    ("output_display_lines", "line_count", "must_contain", "must_omit"),
    [
        pytest.param(
            4,
            7,
            ("line-1", "line-2", "line-3", "line-4", "(+3 more lines)"),
            ("line-5", "line-6", "line-7"),
            id="truncates-with-head-and-more-lines-note",
        ),
        pytest.param(
            4,
            6,
            ("line-1", "line-2", "line-3", "line-4", "line-5", "line-6"),
            ("more lines",),
            id="skips-truncation-when-two-lines-over-limit",
        ),
        pytest.param(
            0,
            3,
            ("(+3 more lines)",),
            ("line-1", "line-2", "line-3", "(No lines returned)"),
            id="hides-content-when-line-limit-is-zero",
        ),
    ],
)
def test_read_text_file_result_line_limiting(
    output_display_lines: int,
    line_count: int,
    must_contain: tuple[str, ...],
    must_omit: tuple[str, ...],
) -> None:
    text = "\n".join(f"line-{i}" for i in range(1, line_count + 1))
    rendered = _render_read_result(text, output_display_lines=output_display_lines)

    for expected in must_contain:
        assert expected in rendered
    for unexpected in must_omit:
        assert unexpected not in rendered


def test_read_text_file_result_shows_no_lines_message_when_empty() -> None:
    rendered = _render_read_result(
        "",
        output_display_lines=4,
        metadata={
            "read_text_file_path": "/tmp/one/two/example.py",
            "read_text_file_line": 300,
            "read_text_file_limit": 80,
        },
        type_label="file read",
    )

    assert "file read - two/example.py (offset 300, 80 lines)" in rendered
    assert "(No lines returned)" in rendered
    assert "(empty text)" not in rendered
    assert not [line for line in rendered.splitlines() if line and not line.strip()]


def test_read_text_file_truncation_skips_leading_blank_lines() -> None:
    tool_display = ToolDisplay(_full_display())
    limited = tool_display._limit_read_text_output_text(
        "\n\n   \nline-1\nline-2\nline-3\nline-4\nline-5\nline-6",
        line_limit=4,
    )
    assert limited.text.splitlines() == ["line-1", "line-2", "line-3", "line-4"]
    assert limited.omitted_line_count == 5


def test_read_text_file_markdown_wrap_uses_language_from_path() -> None:
    tool_display = ToolDisplay(_full_display())
    wrapped = tool_display._format_read_text_file_content_as_markdown(
        [TextContent(type="text", text="def f() -> int:\n    return 1")],
        path_value="/tmp/example.PY",
    )
    assert wrapped is not None
    assert wrapped.startswith("```python\n")
    assert wrapped.endswith("\n```")


@pytest.mark.parametrize(
    ("metadata", "expected_header", "must_omit"),
    [
        pytest.param(None, "file read - preview", ("text only",), id="preview-status"),
        pytest.param(
            {"read_text_file_path": "/tmp/one/two/example.py"},
            "file read - two/example.py",
            (),
            id="short-path",
        ),
        pytest.param(
            {
                "read_text_file_path": "/tmp/one/two/example.py",
                "read_text_file_line": 93,
                "read_text_file_limit": 30,
            },
            "file read - two/example.py (offset 93, 30 lines)",
            (),
            id="short-path-with-offset-and-limit",
        ),
    ],
)
def test_read_text_file_result_header(
    metadata: ToolResultDisplayMetadata | None,
    expected_header: str,
    must_omit: tuple[str, ...],
) -> None:
    rendered = _render_read_result(
        "\n".join(["a", "b", "c", "d", "e"]),
        output_display_lines=3,
        metadata=metadata,
        type_label="file read",
    )
    assert expected_header in rendered
    for unexpected in must_omit:
        assert unexpected not in rendered
