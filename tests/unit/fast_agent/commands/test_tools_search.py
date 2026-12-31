"""Contract tests for /tools when PTC Tool Search defers function stubs."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, Tool
from rich.text import Text

from fast_agent.acp.slash_commands import SlashCommandHandler
from fast_agent.commands.context import CommandContext, NonInteractiveCommandIOBase
from fast_agent.commands.handlers.tools import (
    ToolsAddQuery,
    ToolsQuery,
    ToolsSelectQuery,
    handle_list_tools,
    parse_tools_query,
)
from fast_agent.commands.renderers.tools_markdown import (
    render_tool_detail_markdown,
    render_tools_markdown,
)
from fast_agent.commands.tool_summaries import build_tools_listing, tool_activity_badges
from fast_agent.config import Settings
from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.core.fastagent import AgentInstance
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.tools.tool_surface import (
    ProgrammaticSurface,
    SurfaceTool,
    ToolExposure,
    ToolSurface,
)
from tests.unit.fast_agent.commands.test_tools_handler import _Agent, _MutableLlm, _Provider

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fast_agent.commands.results import CommandOutcome
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.interfaces import AgentProtocol

PTC = ProgrammaticSurface(
    tool_name="exec_sandbox",
    vocabulary=1,
    tool_format="json",
    instructions="Run Python.",
    type_check=False,
    max_duration_seconds=30,
    max_memory_mb=256,
    search_active=True,
)


def _tool(name: str, description: str = "") -> Tool:
    return Tool(name=name, description=description, input_schema={"type": "object"})


def _function(
    tool_name: str,
    python_name: str,
    *,
    source: str,
    tokens: int,
    deferred: bool,
) -> SurfaceTool:
    return SurfaceTool(
        tool=_tool(tool_name, f"{python_name} description"),
        exposure=ToolExposure.PROGRAMMATIC,
        context_tokens=0 if deferred else tokens,
        python_name=python_name,
        signature=f"{python_name}(*, value: str) -> Any",
        stub=f"async def {python_name}(*, value: str) -> Any: ...",
        deferred=deferred,
        stub_tokens=tokens,
        source=source,
    )


def _surface(*, deferred: bool = True) -> ToolSurface:
    return ToolSurface(
        tools=(
            SurfaceTool(tool=_tool("exec_sandbox"), exposure=ToolExposure.MODEL, context_tokens=90),
            SurfaceTool(
                tool=_tool("lookup_order"),
                exposure=ToolExposure.MODEL,
                context_tokens=20,
                direct_reason="declared by tool",
            ),
            _function("read_file", "read_file", source="local", tokens=50, deferred=False),
            _function(
                "github__create_issue",
                "create_issue",
                source="github",
                tokens=120,
                deferred=deferred,
            ),
            _function(
                "github__list_issues", "list_issues", source="github", tokens=80, deferred=deferred
            ),
            _function(
                "orders__cancel_order",
                "cancel_order",
                source="orders",
                tokens=60,
                deferred=deferred,
            ),
        ),
        programmatic=replace(PTC, search_active=deferred),
    )


class _SurfaceAgent(_Agent):
    def __init__(self, surface: ToolSurface) -> None:
        super().__init__(_MutableLlm())
        self.surface = surface

    async def tool_surface(self) -> ToolSurface:
        return self.surface


class _PickerIO(NonInteractiveCommandIOBase):
    def __init__(self, picked: Sequence[str] | None) -> None:
        self.picked = picked
        self.surfaces: list[ToolSurface] = []

    async def pick_tools(self, surface: ToolSurface) -> Sequence[str] | None:
        self.surfaces.append(surface)
        return self.picked


def _context(surface: ToolSurface, io: NonInteractiveCommandIOBase | None = None) -> CommandContext:
    return CommandContext(
        agent_provider=_Provider(_SurfaceAgent(surface)),
        current_agent_name="main",
        io=io or NonInteractiveCommandIOBase(),
        settings=Settings(),
    )


async def _run(argument: str, *, surface: ToolSurface | None = None) -> CommandOutcome:
    return await handle_list_tools(
        _context(surface or _surface()), agent_name="main", argument=argument
    )


def _rendered(outcome: CommandOutcome) -> str:
    return "\n".join(
        message.text.plain if isinstance(message.text, Text) else str(message.text)
        for message in outcome.messages
    )


def test_upfront_token_totals_exclude_deferred_functions() -> None:
    listing = build_tools_listing(object(), _surface())

    assert [summary.name for summary in listing.upfront] == ["read_file"]
    assert listing.programmatic_tokens == 50
    assert listing.deferred_tokens == 260
    assert [group for group, _ in listing.deferred_groups()] == ["github", "orders"]


@pytest.mark.asyncio
async def test_tools_listing_separates_upfront_from_searchable_functions() -> None:
    rendered = _rendered(await _run(""))

    assert "Code mode · exec_sandbox" in rendered
    assert "vocabulary" not in rendered
    assert "Callable from exec_sandbox (1 upfront · ~50 tokens inside exec_sandbox)" in rendered
    assert "Runs Python that calls the 1 function listed below. 3 more are found" in rendered
    assert "Searchable from exec_sandbox (3 · ~260 tokens on demand)" in rendered
    github_line = next(line for line in rendered.splitlines() if "create_issue" in line)
    assert "github" in github_line and "list_issues" in github_line
    assert "search_tools(query=..., server=...)" in rendered
    assert "^tool:<name>" in rendered
    assert "/tools select" in rendered


@pytest.mark.asyncio
async def test_tools_all_lists_deferred_signatures_with_on_demand_cost() -> None:
    rendered = _rendered(await _run("--all"))

    issue_line = next(line for line in rendered.splitlines() if "create_issue " in line)
    assert "~120 tokens on demand" in issue_line
    assert "await create_issue(*, value: str) -> Any" in rendered
    assert rendered.index("read_file") < rendered.index("Searchable from")


@pytest.mark.asyncio
async def test_tools_listing_without_deferred_functions_has_no_search_section() -> None:
    rendered = _rendered(await _run("", surface=_surface(deferred=False)))

    assert "Callable from exec_sandbox (4 · ~310 tokens inside exec_sandbox)" in rendered
    assert "Searchable" not in rendered
    assert "upfront" not in rendered


def test_tools_markdown_separates_upfront_from_searchable_functions() -> None:
    surface = _surface()
    listing = build_tools_listing(object(), surface)

    summary = render_tools_markdown(listing, heading="tools")
    full = render_tools_markdown(listing, heading="tools", show_all=True)

    assert r"Code mode · exec\_sandbox" in summary
    assert "## Callable from exec\\_sandbox (1 upfront · ~50 tokens inside" in summary
    assert "## Searchable from exec\\_sandbox (3 · ~260 tokens on demand)" in summary
    assert "- **github** (2): `create_issue`, `list_issues`" in summary
    issue_line = next(line for line in full.splitlines() if "`create_issue(" in line)
    assert issue_line.endswith("· ~120 tokens on demand")


@pytest.mark.asyncio
async def test_tools_detail_explains_deferred_function() -> None:
    rendered = _rendered(await _run("create_issue"))

    assert (
        "Callable from `exec_sandbox` as `await create_issue(...)`; deferred from the initial "
        "`exec_sandbox` description (discoverable via `search_tools` or attachable with "
        "`^tool:create_issue`, ~120 tokens)."
    ) in rendered
    assert "async def create_issue(*, value: str) -> Any: ..." in rendered


@pytest.mark.asyncio
async def test_tools_detail_for_upfront_function_is_unchanged() -> None:
    rendered = _rendered(await _run("read_file"))

    assert "The stub adds ~50 tokens to the `exec_sandbox` description." in rendered
    assert "deferred" not in rendered


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("select create_issue ^tool:list_issues", ToolsAddQuery(("create_issue", "list_issues"))),
        ("add create_issue ^tool:list_issues", ToolsAddQuery(("create_issue", "list_issues"))),
        ("select", ToolsSelectQuery()),
        ("browse", ToolsSelectQuery()),
        ("explore", ToolsSelectQuery()),
        ("--all", ToolsQuery(show_all=True)),
        ("create_issue", ToolsQuery(tool_name="create_issue")),
        ("-- add", ToolsQuery(tool_name="add")),
    ],
)
def test_parse_tools_query_subcommands(argument: str, expected: object) -> None:
    assert parse_tools_query(argument) == expected


@pytest.mark.parametrize("argument", ["add", "add --all", "select --all"])
def test_parse_tools_query_rejects_malformed_subcommands(argument: str) -> None:
    with pytest.raises(ValueError, match="Usage: /tools"):
        parse_tools_query(argument)


@pytest.mark.asyncio
async def test_tools_add_prefills_deduplicated_mentions() -> None:
    outcome = await _run("add create_issue github__create_issue cancel_order")

    assert outcome.buffer_prefill == "^tool:create_issue ^tool:cancel_order"
    assert "2 function definitions (~180 tokens)" in _rendered(outcome)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("argument", "surface", "message"),
    [
        ("add create_issue nope", _surface(), "^tool:nope: no `exec_sandbox` function"),
        ("add lookup_order", _surface(), "lookup_order is sent to the model as a tool"),
    ],
)
async def test_tools_add_rejects_names_that_are_not_ptc_functions(
    argument: str, surface: ToolSurface, message: str
) -> None:
    outcome = await _run(argument, surface=surface)

    assert outcome.buffer_prefill is None
    assert [item.channel for item in outcome.messages] == ["error"]
    assert message in _rendered(outcome)


@pytest.mark.asyncio
@pytest.mark.parametrize("argument", ["select", "select create_issue", "add create_issue"])
async def test_tools_select_when_ptc_off_returns_neutral_info(argument: str) -> None:
    outcome = await _run(argument, surface=ToolSurface.direct([_tool("create_issue")]))

    assert outcome.buffer_prefill is None
    assert [item.channel for item in outcome.messages] == ["info"]
    assert "All tools are already sent to the model" in _rendered(outcome)


@pytest.mark.asyncio
async def test_tools_select_without_picker_suggests_tools_select_args() -> None:
    outcome = await _run("select")

    assert outcome.buffer_prefill is None
    assert "/tools select [<function>...]" in _rendered(outcome)


@pytest.mark.asyncio
async def test_tools_select_prefills_picked_functions() -> None:
    io = _PickerIO(["list_issues", "create_issue"])

    outcome = await handle_list_tools(
        _context(_surface(), io), agent_name="main", argument="browse"
    )

    assert io.surfaces == [_surface()]
    assert outcome.buffer_prefill == "^tool:list_issues ^tool:create_issue"


@pytest.mark.asyncio
async def test_tools_select_cancel_has_no_side_effects() -> None:
    outcome = await handle_list_tools(
        _context(_surface(), _PickerIO(None)), agent_name="main", argument="select"
    )

    assert outcome.buffer_prefill is None
    assert outcome.messages == []


class _AcpApp:
    def __init__(self, agent: _SurfaceAgent) -> None:
        self.agent = agent

    def _agent(self, name: str) -> _SurfaceAgent:
        del name
        return self.agent


@pytest.mark.asyncio
async def test_acp_tools_reports_nested_calls_separately_from_seen_signatures() -> None:
    surface = _surface()
    surface = replace(
        surface,
        tools=tuple(
            replace(tool, seen=True) if tool.python_name == "list_issues" else tool
            for tool in surface.tools
        ),
    )
    agent = _SurfaceAgent(surface)
    agent.message_history = [
        PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={"cell": CallToolRequest(params=CallToolRequestParams(name="exec_sandbox"))},
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={
                "cell": CallToolResult(
                    content=[],
                    meta={
                        FAST_AGENT_PTC_CALLS: [
                            {
                                "id": "cell::ptc-1",
                                "tool": "github__list_issues",
                                "function": "list_issues",
                            }
                        ]
                    },
                )
            },
        ),
    ]
    handler = SlashCommandHandler(
        session_id="s1",
        instance=AgentInstance(
            app=cast("AgentApp", _AcpApp(agent)),
            agents={"main": cast("AgentProtocol", agent)},
            registry_version=0,
        ),
        primary_agent_name="main",
    )

    listing = await handler.execute_command("tools", "")
    detail = await handler.execute_command("tools", "view list_issues")

    assert "`list_issues` (seen · 1 call)" in listing
    assert "Signature: seen in context." in detail
    assert "1 call in retained history." in detail


@pytest.mark.asyncio
async def test_acp_tools_add_shows_draft_text_and_select_suggests_add() -> None:
    agent = _SurfaceAgent(_surface())
    handler = SlashCommandHandler(
        session_id="s1",
        instance=AgentInstance(
            app=cast("AgentApp", _AcpApp(agent)),
            agents={"main": cast("AgentProtocol", agent)},
            registry_version=0,
        ),
        primary_agent_name="main",
    )

    added = await handler.execute_command("tools", "select create_issue")
    selected = await handler.execute_command("tools", "select")

    assert "Command produced draft text:\n\n```text\n^tool:create_issue\n```" in added
    assert "/tools select" in selected
    advertised_names = {cmd.name for cmd in handler.get_available_commands()}
    assert "tools" in advertised_names
    assert "tool" not in advertised_names


@pytest.mark.asyncio
async def test_changed_ptc_definition_renders_changed_across_cli_and_markdown() -> None:
    assert tool_activity_badges(seen=False, call_count=0) == ""
    assert tool_activity_badges(seen=True, call_count=0) == "seen"
    assert tool_activity_badges(seen=False, call_count=2) == "2 calls"
    assert tool_activity_badges(seen=False, call_count=0, changed=True) == "changed"
    assert tool_activity_badges(seen=False, call_count=1, changed=True) == "changed · 1 call"

    surface = _surface()
    surface = replace(
        surface,
        tools=tuple(
            replace(tool, seen=False, changed=True)
            if tool.python_name in ("list_issues", "read_file")
            else tool
            for tool in surface.tools
        ),
    )
    agent = _SurfaceAgent(surface)
    agent.message_history = [
        PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={"cell": CallToolRequest(params=CallToolRequestParams(name="exec_sandbox"))},
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={
                "cell": CallToolResult(
                    content=[],
                    meta={
                        FAST_AGENT_PTC_CALLS: [
                            {
                                "id": "cell::ptc-1",
                                "tool": "github__list_issues",
                                "function": "list_issues",
                            }
                        ]
                    },
                )
            },
        ),
    ]
    listing = build_tools_listing(agent, surface)

    md_grouped = render_tools_markdown(listing, heading="Tools", show_all=False)
    assert "`list_issues` (changed · 1 call)" in md_grouped
    assert "`read_file` (changed)" in md_grouped

    md_all = render_tools_markdown(listing, heading="Tools", show_all=True)
    assert "on demand · changed · 1 call" in md_all
    assert "· changed" in md_all

    deferred_tool = surface.find("list_issues")
    upfront_tool = surface.find("read_file")
    assert deferred_tool is not None and upfront_tool is not None
    deferred_detail = render_tool_detail_markdown(deferred_tool, surface)
    upfront_detail = render_tool_detail_markdown(upfront_tool, surface)
    assert "Definition changed since it was shown to the model." in deferred_detail
    assert "Signature: not seen in context." not in deferred_detail
    assert "Definition changed since it was shown to the model." in upfront_detail

    ctx = CommandContext(
        agent_provider=_Provider(agent),
        current_agent_name="main",
        io=NonInteractiveCommandIOBase(),
        settings=Settings(),
    )
    cli_grouped_text = _rendered(await handle_list_tools(ctx, agent_name="main"))
    assert "list_issues (changed · 1 call)" in cli_grouped_text
    assert "read_file (changed)" in cli_grouped_text

    cli_all_text = _rendered(await handle_list_tools(ctx, agent_name="main", argument="--all"))
    assert "on demand · changed · 1 call" in cli_all_text
    assert "· changed" in cli_all_text


@pytest.mark.asyncio
async def test_tools_view_suggests_qualified_names_for_ambiguous_short_name() -> None:
    surface = ToolSurface.direct(
        [_tool("docs__search"), _tool("git__search"), _tool("docs__deep_search")]
    )
    detail = _rendered(await _run("view search", surface=surface))
    assert "/tools view docs__search" in detail
    assert "/tools view git__search" in detail
    assert "deep_search" not in detail
    assert "Input schema" not in detail

    qualified = _rendered(await _run("view git__search", surface=surface))
    assert "Input schema" in qualified
    assert "docs__search" not in qualified


@pytest.mark.asyncio
async def test_tools_view_prefers_exact_names_and_preserves_unknown_queries() -> None:
    surface = ToolSurface.direct([_tool("docs__search"), _tool("git__search"), _tool("search")])
    assert "Tool schema: search" in _rendered(await _run("view search", surface=surface))
    assert "Tool not found" in _rendered(await _run("view missing", surface=surface))


@pytest.mark.asyncio
async def test_acp_tools_view_suggests_the_visible_qualified_name() -> None:
    agent = _SurfaceAgent(ToolSurface.direct([_tool("docs__search")]))
    handler = SlashCommandHandler(
        session_id="s1",
        instance=AgentInstance(
            app=cast("AgentApp", _AcpApp(agent)),
            agents={"main": cast("AgentProtocol", agent)},
            registry_version=0,
        ),
        primary_agent_name="main",
    )
    assert "/tools view docs__search" in await handler.execute_command("tools", "view search")
