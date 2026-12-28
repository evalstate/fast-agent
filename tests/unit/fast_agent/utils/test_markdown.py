import pytest
from markdown_it import MarkdownIt

from fast_agent.utils.markdown import (
    escape_markdown_table_cell,
    markdown_code_block,
    markdown_code_span,
)


def _inline_code_content(markdown: str) -> str:
    tokens = MarkdownIt().parse(markdown)
    inline = tokens[1]
    assert inline.children is not None
    code_token = inline.children[0]
    assert code_token.type == "code_inline"
    return code_token.content


@pytest.mark.parametrize(
    ("value", "fence"),
    [
        pytest.param(" token ", None, id="surrounding-spaces"),
        pytest.param("use `code` here", None, id="backticks"),
        pytest.param("use ``code`` here", "``` ", id="consecutive-backticks"),
        pytest.param("use ```code``` here", "```` ", id="fence-longer-than-backtick-run"),
        pytest.param("   ", None, id="all-space-value-without-extra-padding"),
    ],
)
def test_markdown_code_span_round_trips_value(value: str, fence: str | None) -> None:
    rendered = markdown_code_span(value)

    assert _inline_code_content(rendered) == value
    if fence is not None:
        assert rendered.startswith(fence)


def test_markdown_code_span_keeps_simple_values_compact() -> None:
    assert markdown_code_span("token") == "`token`"


def test_markdown_code_span_renders_empty_value_as_inline_code() -> None:
    assert _inline_code_content(markdown_code_span("")) == " "


def test_markdown_code_block_uses_fence_longer_than_nested_fence() -> None:
    value = "```python\nprint('hello')\n```"

    assert markdown_code_block(value) == f"````\n{value}\n````"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("one\r\ntwo\rthree\nfour", "one two three four", id="line-breaks"),
        pytest.param(r"path\to|tool", r"path\\to\|tool", id="pipes-and-backslashes"),
        pytest.param(r"*agent* `run` [docs]", r"\*agent\* \`run\` \[docs\]", id="inline-markdown"),
        pytest.param("my_server", "my_server", id="preserves-underscores"),
    ],
)
def test_escape_markdown_table_cell(value: str, expected: str) -> None:
    assert escape_markdown_table_cell(value) == expected
