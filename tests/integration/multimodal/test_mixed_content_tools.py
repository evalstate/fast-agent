"""Direct tool calls preserve mixed content through the agent and real stdio MCP transport.

The passthrough model keeps this offline. Provider request serialization (issue #314)
is separate from these direct call_tool checks.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio
import yaml
from mcp_types import ImageContent, TextContent

from fast_agent import FastAgent
from fast_agent.agents.tool_agent import ToolAgent

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mcp_types import CallToolResult

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

_PAGE = TextContent(
    type="text",
    text="Page snapshot: Navigation complete, DOM ready, elements loaded successfully",
)
_SCREENSHOT = ImageContent(
    type="image",
    mime_type="image/png",
    data="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAACklEQVR4nGMAAQAABQABDQottAAAAABJRU5ErkJggg==",
)
_COMBINED = (
    TextContent(type="text", text="Combined data: Page loaded, screenshot taken"),
    TextContent(type="text", text="Navigation state: Ready"),
    _SCREENSHOT,
)


@pytest_asyncio.fixture
async def mixed_content_agent(tmp_path: Path) -> AsyncIterator[ToolAgent]:
    server = Path(__file__).with_name("mixed_content_server.py").resolve()
    config = tmp_path / "fastagent.config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "default_model": "passthrough",
                "mcp": {
                    "servers": {
                        "mixed_content_server": {
                            "command": sys.executable,
                            "args": [str(server)],
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    fast = FastAgent(
        "Mixed Content Test",
        config_path=str(config),
        parse_cli_args=False,
        no_home=True,
        workspace=tmp_path,
        isolated=True,
        quiet=True,
    )

    @fast.agent("mixed_content", servers=["mixed_content_server"], model="passthrough")
    async def register() -> None:
        pass

    async with fast.run() as app:
        agent = app.mixed_content
        assert isinstance(agent, ToolAgent)
        yield agent


def _assert_content(result: CallToolResult, *expected: TextContent | ImageContent) -> None:
    assert result.is_error is False
    assert result.content == list(expected)


async def test_parallel_tool_calls_with_mixed_content_ordering(
    mixed_content_agent: ToolAgent,
) -> None:
    page, screenshot = await asyncio.gather(
        mixed_content_agent.call_tool("get_page_data", {}),
        mixed_content_agent.call_tool("take_screenshot", {}),
    )

    _assert_content(page, _PAGE)
    _assert_content(
        screenshot, TextContent(type="text", text="Screenshot captured successfully"), _SCREENSHOT
    )


async def test_parallel_mixed_and_text_tool_results(mixed_content_agent: ToolAgent) -> None:
    combined, page = await asyncio.gather(
        mixed_content_agent.call_tool("get_both_data", {}),
        mixed_content_agent.call_tool("get_page_data", {}),
    )

    _assert_content(combined, *_COMBINED)
    _assert_content(page, _PAGE)


async def test_single_mixed_content_tool(mixed_content_agent: ToolAgent) -> None:
    result = await mixed_content_agent.call_tool("get_both_data", {})
    _assert_content(result, *_COMBINED)
