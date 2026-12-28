from __future__ import annotations

import pytest
from mcp_types import Tool

from fast_agent.commands.renderers.tools_markdown import (
    render_tool_schema_markdown,
    render_tools_markdown,
)
from fast_agent.commands.tool_summaries import (
    PROVIDER_HOSTED_SUFFIX,
    PROVIDER_MANAGED_CONNECTOR_SUFFIX,
    PROVIDER_MANAGED_MCP_SUFFIX,
    ProviderToolSummary,
    ToolsListing,
    ToolSummary,
)


def _render(
    summaries: list[ToolSummary],
    *,
    heading: str = "tools",
    provider_summaries: list[ProviderToolSummary] | None = None,
) -> str:
    listing = ToolsListing(model=summaries, programmatic=[], provider=provider_summaries or [])
    return render_tools_markdown(listing, heading=heading)


def _tool(
    name: str,
    *,
    title: str | None = None,
    description: str = "Tool description.",
    args: list[str] | None = None,
    suffix: str | None = None,
    template: str | None = None,
) -> ToolSummary:
    return ToolSummary(
        name=name,
        title=title,
        description=description,
        args=args,
        suffix=suffix,
        template=template,
    )


@pytest.mark.parametrize(
    ("output_schema", "must_contain", "must_omit"),
    [
        pytest.param(
            None,
            ("## Input schema",),
            ("Structured output schema",),
            id="omits-undeclared-structured-output",
        ),
        pytest.param(
            {"type": "array", "items": {"type": "string"}},
            ("## Structured output schema", "Supplied by the MCP tool declaration.", '"items": {'),
            (),
            id="includes-declared-structured-output",
        ),
    ],
)
def test_render_tool_schema_markdown(
    output_schema: dict[str, object] | None,
    must_contain: tuple[str, ...],
    must_omit: tuple[str, ...],
) -> None:
    tool = (
        Tool(name="search", input_schema={"type": "object"})
        if output_schema is None
        else Tool(name="search", input_schema={"type": "object"}, output_schema=output_schema)
    )
    rendered = render_tool_schema_markdown(tool)
    for text in must_contain:
        assert text in rendered
    for text in must_omit:
        assert text not in rendered


@pytest.mark.parametrize(
    ("summaries", "must_contain", "must_omit"),
    [
        pytest.param(
            [
                _tool(
                    "read_text_file",
                    title="Read text",
                    description="Read a UTF-8 file from disk.",
                    args=["path", "limit"],
                    suffix="(Shell)",
                    template="ui://file-reader",
                )
            ],
            (
                "1. **read\\_text\\_file** _(Shell)_ — Read text",
                "    > **Args:** `path`, `limit`",
                "    > **Template:** `ui://file-reader`",
            ),
            ("    > \n    > **Args:**",),
            id="local-tool-details",
        ),
        pytest.param(
            [
                _tool(
                    "dynamic_tool",
                    description="Tool with unusual schema values.",
                    args=["path`name"],
                    template="ui://file`reader",
                )
            ],
            (
                "    > **Args:** `` path`name ``",
                "    > **Template:** `` ui://file`reader ``",
            ),
            (),
            id="backticks-in-code-span-values",
        ),
        pytest.param(
            [
                _tool(
                    "dynamic_tool",
                    description="Tool with padded schema values.",
                    args=[" path ", "   ", "\tlimit\n"],
                )
            ],
            ("    > **Args:** `path`, `limit`",),
            ("`   `",),
            id="trims-and-omits-blank-args",
        ),
        pytest.param(
            [
                _tool(
                    "with_template",
                    description="Tool with padded template.",
                    template=" ui://file-reader ",
                ),
                _tool(
                    "blank_template",
                    description="Tool with blank template.",
                    template="   ",
                ),
            ],
            ("    > **Template:** `ui://file-reader`",),
            ("`   `",),
            id="trims-and-omits-blank-template",
        ),
        pytest.param(
            [
                _tool(
                    "read_[file]",
                    title="Use *carefully*",
                    description="See [docs](bad) and *bold*.",
                    suffix="(MCP)_x",
                )
            ],
            (
                "1. **read\\_\\[file\\]** _(MCP)\\_x_ — Use \\*carefully\\*",
                "See \\[docs\\](bad) and \\*bold\\*.",
            ),
            ("See [docs](bad)",),
            id="escapes-external-tool-metadata",
        ),
        pytest.param(
            [
                _tool(
                    "read_text_file",
                    title=" Read text ",
                    description="Read a UTF-8 file from disk.",
                    suffix="   ",
                )
            ],
            ("1. **read\\_text\\_file** — Read text",),
            ("   _",),
            id="trims-title-and-omits-blank-suffix",
        ),
    ],
)
def test_render_tools_markdown_local_tools(
    summaries: list[ToolSummary],
    must_contain: tuple[str, ...],
    must_omit: tuple[str, ...],
) -> None:
    rendered = _render(summaries)
    for text in must_contain:
        assert text in rendered
    for text in must_omit:
        assert text not in rendered


@pytest.mark.parametrize(
    ("heading", "expected_exact", "expected_prefix", "forbidden_prefix"),
    [
        pytest.param("# tools", None, "# tools", "# #", id="normalizes-markdown-heading"),
        pytest.param(
            "tools_[draft]*", "# tools\\_\\[draft\\]\\*", None, None, id="escapes-heading"
        ),
    ],
)
def test_render_tools_markdown_heading(
    heading: str,
    expected_exact: str | None,
    expected_prefix: str | None,
    forbidden_prefix: str | None,
) -> None:
    rendered = _render([], heading=heading)
    if expected_exact is not None:
        assert rendered == expected_exact
    if expected_prefix is not None:
        assert rendered.startswith(expected_prefix)
    if forbidden_prefix is not None:
        assert not rendered.startswith(forbidden_prefix)


def test_render_tools_markdown_truncates_long_description_blockquote() -> None:
    rendered = _render([_tool("verbose_tool", description=" ".join(["description"] * 80))])
    assert rendered.count("    > ") == 5
    assert "    > …" in rendered


@pytest.mark.parametrize(
    ("provider_summary", "must_contain"),
    [
        pytest.param(
            ProviderToolSummary(
                name="web_search",
                enabled=True,
                description="Provider-hosted web search tool.",
            ),
            (
                "## Provider-managed / hosted tools",
                f"**web\\_search** _({PROVIDER_HOSTED_SUFFIX}, enabled)_",
            ),
            id="hosted-enabled",
        ),
        pytest.param(
            ProviderToolSummary(
                name="gmail/search_gmail",
                enabled=True,
                description="Gmail connector",
                suffix=PROVIDER_MANAGED_CONNECTOR_SUFFIX,
            ),
            (f"**gmail/search\\_gmail** _({PROVIDER_MANAGED_CONNECTOR_SUFFIX}, enabled)_",),
            id="connector-suffix",
        ),
        pytest.param(
            ProviderToolSummary(
                name="web_fetch",
                enabled=False,
                description="Provider-hosted web fetch tool.",
            ),
            (f"**web\\_fetch** _({PROVIDER_HOSTED_SUFFIX}, disabled)_",),
            id="hosted-disabled",
        ),
        pytest.param(
            ProviderToolSummary(
                name="provider_managed_mcp",
                enabled=None,
                description="Provider-managed MCP state is unavailable.",
                suffix=PROVIDER_MANAGED_MCP_SUFFIX,
            ),
            (f"**provider\\_managed\\_mcp** _({PROVIDER_MANAGED_MCP_SUFFIX}, Unknown)_",),
            id="managed-mcp-unknown-state",
        ),
        pytest.param(
            ProviderToolSummary(
                name="gmail/search_[mail]",
                enabled=True,
                description="Connector *beta*",
                suffix=PROVIDER_MANAGED_CONNECTOR_SUFFIX,
            ),
            ("**gmail/search\\_\\[mail\\]**", "Connector \\*beta\\*"),
            id="escapes-provider-metadata",
        ),
    ],
)
def test_render_tools_markdown_provider_tools(
    provider_summary: ProviderToolSummary,
    must_contain: tuple[str, ...],
) -> None:
    rendered = _render([], provider_summaries=[provider_summary])
    for text in must_contain:
        assert text in rendered
