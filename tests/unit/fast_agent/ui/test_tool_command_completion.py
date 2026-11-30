"""``/tools`` completes actions and function names in PTC mode."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from mcp_types import ListToolsResult
from prompt_toolkit.document import Document

from fast_agent.core.agent_app import AgentApp
from fast_agent.ui.prompt.completer import AgentCompleter
from tests.unit.fast_agent.ui.test_tool_mentions import _ToolAgent

if TYPE_CHECKING:
    from fast_agent.interfaces import AgentProtocol


class _ListingToolAgent(_ToolAgent):
    async def list_tools(self) -> ListToolsResult:
        surface = await self.tool_surface()
        return ListToolsResult(tools=[surface_tool.tool for surface_tool in surface.tools])


def _completions(text: str) -> list[str]:
    completer = AgentCompleter(
        agents=["main"],
        current_agent="main",
        agent_provider=AgentApp({"main": cast("AgentProtocol", _ListingToolAgent())}),
    )
    return [entry.text for entry in completer.get_completions(Document(text), None)]


def test_plural_tools_completes_actions_and_select_arguments() -> None:
    assert _completions("/tools ") == ["list", "view", "select", "ptc"]
    assert _completions("/tools list ") == ["--all"]
    view_items = _completions("/tools view ")
    assert view_items[0] == "ptc"
    assert view_items.count("ptc") == 1
    assert "jobs-list" in view_items
    assert _completions("/tools select ") == ["jobs_list", "jobs_status"]
    assert _completions("/tools add ") == ["jobs_list", "jobs_status"]


def test_compact_tool_display_and_local_name_matching() -> None:
    from fast_agent.ui.prompt.completion_sources import (
        compact_tool_display,
        make_tool_completion_entry,
        match_tool_completion_entry,
    )

    entry = make_tool_completion_entry(
        "huggingface_co__gr1_z_image_turbo_generate_highres",
        source="huggingface_co",
        exposure_tag="search",
        description="Generate an image from a text prompt\nSecond line ignored.",
        attached_servers=("huggingface_co",),
    )
    assert entry.name == "huggingface_co__gr1_z_image_turbo_generate_highres"
    assert entry.local_name == "gr1_z_image_turbo_generate_highres"
    assert len(entry.display) <= 26
    assert "…" in entry.display
    assert entry.display == compact_tool_display("gr1_z_image_turbo_generate_highres")
    assert "huggingface_co" in entry.display_meta
    assert "Second line" not in entry.display_meta
    assert match_tool_completion_entry(entry, "gr1_")
    assert match_tool_completion_entry(entry, "huggingface_co__gr1")


def test_tools_view_completes_local_name_for_tool_only_mcp_server() -> None:
    from types import SimpleNamespace

    from mcp_types import Tool

    class _ToolOnlyServerAgent:
        aggregator = SimpleNamespace(list_attached_servers=lambda: ["github"])

        async def list_tools(self) -> ListToolsResult:
            return ListToolsResult(
                tools=[
                    Tool(
                        name="github__list_issues",
                        description="List repository issues",
                        input_schema={"type": "object", "properties": {}},
                    )
                ]
            )

    completer = AgentCompleter(
        agents=["main"],
        current_agent="main",
        agent_provider=AgentApp({"main": cast("AgentProtocol", _ToolOnlyServerAgent())}),
    )
    completions = list(completer.get_completions(Document("/tools view list"), None))
    assert [c.text for c in completions] == ["github__list_issues"]
    assert completions[0].display_text == "list_issues"
    assert "github" in str(completions[0].display_meta)
