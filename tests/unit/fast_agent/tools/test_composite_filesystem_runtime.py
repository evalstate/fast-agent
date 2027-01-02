from __future__ import annotations

from typing import Any

import pytest
from mcp_types import CallToolResult, TextContent, Tool

from fast_agent.mcp.tool_result_metadata import fatal_tool_error
from fast_agent.tools.composite_filesystem_runtime import CompositeFilesystemRuntime
from fast_agent.types import RequestParams


class _Runtime:
    def __init__(self, *tool_names: str, runtime_type: str = "test") -> None:
        self.tools = [Tool(name=name, input_schema={}) for name in tool_names]
        self.calls: list[tuple[str, dict[str, Any] | None, str | None, RequestParams | None]] = []
        self.runtime_type = runtime_type

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
        *,
        request_params: RequestParams | None = None,
    ) -> CallToolResult:
        self.calls.append((name, arguments, tool_use_id, request_params))
        return CallToolResult(content=[TextContent(type="text", text=name)], is_error=False)

    def metadata(self) -> dict[str, Any]:
        return {"type": self.runtime_type, "tools": [tool.name for tool in self.tools]}


@pytest.mark.asyncio
async def test_composite_runtime_routes_to_first_runtime_with_tool() -> None:
    primary = _Runtime("read_text_file")
    fallback = _Runtime("read_text_file", "apply_patch")
    runtime = CompositeFilesystemRuntime(primary=primary, fallback=fallback)
    request_params = RequestParams(use_history=False)

    result = await runtime.call_tool(
        "read_text_file",
        {"path": "sample.txt"},
        "tool-use-1",
        request_params=request_params,
    )

    assert result.is_error is False
    assert primary.calls == [
        ("read_text_file", {"path": "sample.txt"}, "tool-use-1", request_params)
    ]
    assert fallback.calls == []


@pytest.mark.asyncio
async def test_composite_runtime_routes_to_fallback_for_unique_tool() -> None:
    primary = _Runtime("read_text_file")
    fallback = _Runtime("apply_patch")
    runtime = CompositeFilesystemRuntime(primary=primary, fallback=fallback)

    result = await runtime.call_tool("apply_patch", {"input": "*** Begin Patch"})

    assert result.is_error is False
    assert primary.calls == []
    assert fallback.calls == [("apply_patch", {"input": "*** Begin Patch"}, None, None)]


@pytest.mark.asyncio
async def test_composite_runtime_reports_unsupported_tool() -> None:
    runtime = CompositeFilesystemRuntime(
        primary=_Runtime("read_text_file"),
        fallback=_Runtime("apply_patch"),
    )

    result = await runtime.call_tool("missing")

    assert result.is_error is True
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "Error: unsupported filesystem tool 'missing'"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "disabled"),
    [("read_text_file", "write_text_file"), ("write_text_file", "read_text_file")],
)
@pytest.mark.parametrize("nested", [False, True])
async def test_composite_runtime_does_not_advertise_or_fallback_for_disabled_acp_tool(
    enabled: str, disabled: str, nested: bool
) -> None:
    primary = _Runtime(enabled, runtime_type="acp_filesystem")
    fallback = _Runtime("read_text_file", "write_text_file", "edit_file", "apply_patch")
    runtime = CompositeFilesystemRuntime(primary=primary, fallback=fallback)
    if nested:
        runtime = CompositeFilesystemRuntime(primary=runtime, fallback=fallback)

    assert [tool.name for tool in runtime.tools] == [enabled, "edit_file", "apply_patch"]
    result = await runtime.call_tool(disabled, {"path": "x", "content": "y"})

    assert result.is_error is True
    assert fatal_tool_error(result) == f"Error: unsupported filesystem tool '{disabled}'"
    assert primary.calls == []
    assert fallback.calls == []


def test_composite_runtime_tools_are_deduplicated_in_priority_order() -> None:
    runtime = CompositeFilesystemRuntime(
        primary=_Runtime("read_text_file", "write_text_file"),
        fallback=_Runtime("write_text_file", "apply_patch"),
    )

    assert [tool.name for tool in runtime.tools] == [
        "read_text_file",
        "write_text_file",
        "apply_patch",
    ]
