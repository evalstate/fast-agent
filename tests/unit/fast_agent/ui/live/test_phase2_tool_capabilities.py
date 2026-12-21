"""Contract and layout tests for Phase 2A: ToolCapabilityModel, restage_tool_mentions, ToolCapabilitySheet."""

from __future__ import annotations

import ast
import asyncio
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, Tool
from rich.cells import cell_len

from fast_agent.command_actions.runtime import PluginToolsState
from fast_agent.commands.tool_summaries import (
    ProviderToolSummary,
    ToolsListing,
    ToolSummary,
    build_tools_listing,
)
from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.mcp.definition_tags import ServerToolCacheState
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import load_messages, save_messages
from fast_agent.tools.tool_surface import (
    LARGE_STUB_TOKENS,
    ProgrammaticSurface,
    SurfaceTool,
    ToolExposure,
    ToolSurface,
)
from fast_agent.ui.live.command_io import build_live_tool_capability_sheet
from fast_agent.ui.live.picker_sheets import ToolCapabilitySheet
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    KeyEvent,
    PasteEvent,
    TextEvent,
    layout_frame,
)
from fast_agent.ui.live.stream_renderer import render_text_ansi16
from fast_agent.ui.live.styles import resolve_glyph_set
from fast_agent.ui.prompt.attachment_tokens import (
    find_partial_tool_mention_at_caret,
    restage_tool_mentions,
)
from fast_agent.ui.tool_capabilities import (
    ToolCapabilityModel,
    ToolStagingResult,
    build_tool_capability_model,
    format_stub_for_width,
)


def _make_sample_surface_and_listing() -> tuple[ToolsListing, ToolSurface]:
    long_stub = (
        'async def list_repo_files(*, repo_id: str, revision: str = "main", '
        'repo_type: str = "model", path_prefix: str | None = None) -> list[str]:\n'
        '    """Tool `hf__list_repo_files`.\n\n'
        "    List files in a Hub repository.\n"
        '    """\n'
        "    ..."
    )
    surface_tools = (
        SurfaceTool(
            tool=Tool(
                name="exec_sandbox", description="Execute Python in sandbox", input_schema={}
            ),
            exposure=ToolExposure.MODEL,
            context_tokens=1100,
            direct_reason="code tool",
        ),
        SurfaceTool(
            tool=Tool(name="search_tools", description="Search deferred tools", input_schema={}),
            exposure=ToolExposure.MODEL,
            context_tokens=310,
            direct_reason="search",
        ),
        SurfaceTool(
            tool=Tool(
                name="hf__list_repo_files", description="List files in a Hub repo", input_schema={}
            ),
            exposure=ToolExposure.PROGRAMMATIC,
            context_tokens=0,
            python_name="list_repo_files",
            stub=long_stub,
            deferred=True,
            stub_tokens=140,
            source="hf",
            seen=False,
        ),
        SurfaceTool(
            tool=Tool(name="hf__get_repo_file", description="Download one file", input_schema={}),
            exposure=ToolExposure.PROGRAMMATIC,
            context_tokens=0,
            python_name="get_repo_file",
            stub="async def get_repo_file(*, repo_id: str, filename: str) -> str: ...",
            deferred=True,
            stub_tokens=96,
            source="hf",
            seen=False,
        ),
        SurfaceTool(
            tool=Tool(name="hf__repo_files_diff", description="Diff repo files", input_schema={}),
            exposure=ToolExposure.PROGRAMMATIC,
            context_tokens=0,
            python_name="repo_files_diff",
            stub="async def repo_files_diff(*, repo_id: str) -> str: ...",
            deferred=True,
            stub_tokens=120,
            source="hf",
            seen=True,
        ),
        SurfaceTool(
            tool=Tool(
                name="github__search_repo_files",
                description="Search code on GitHub",
                input_schema={},
            ),
            exposure=ToolExposure.PROGRAMMATIC,
            context_tokens=0,
            python_name="search_repo_files",
            stub="async def search_repo_files(*, query: str) -> list[str]: ...",
            deferred=True,
            stub_tokens=210,
            source="github",
            seen=False,
        ),
        SurfaceTool(
            tool=Tool(name="read_text", description="Read local text file", input_schema={}),
            exposure=ToolExposure.PROGRAMMATIC,
            context_tokens=45,
            python_name="read_text",
            stub="async def read_text(*, path: str) -> str: ...",
            deferred=False,
            stub_tokens=45,
            source="local",
            seen=False,
        ),
    )
    ptc = ProgrammaticSurface(
        tool_name="exec_sandbox",
        vocabulary=1,
        tool_format="json",
        instructions="",
        type_check=False,
        max_duration_seconds=30,
        max_memory_mb=256,
        search_active=True,
    )
    surface = ToolSurface(tools=surface_tools, programmatic=ptc)
    listing = ToolsListing(
        model=[
            ToolSummary(
                name="exec_sandbox",
                title=None,
                description="Execute Python in sandbox",
                args=["code: str"],
                suffix=None,
                template=None,
                context_tokens=1100,
                direct_reason="code tool",
            ),
            ToolSummary(
                name="search_tools",
                title=None,
                description="Search deferred tools",
                args=["query: str"],
                suffix=None,
                template=None,
                context_tokens=310,
                direct_reason="search",
            ),
        ],
        programmatic=[
            ToolSummary(
                name="hf__list_repo_files",
                title=None,
                description="List files in a Hub repo",
                args=None,
                suffix=None,
                template=None,
                is_mcp=True,
                group="hf",
                exposure=ToolExposure.PROGRAMMATIC,
                python_name="list_repo_files",
                deferred=True,
                stub_tokens=140,
                source="hf",
            ),
            ToolSummary(
                name="hf__get_repo_file",
                title=None,
                description="Download one file",
                args=None,
                suffix=None,
                template=None,
                is_mcp=True,
                group="hf",
                exposure=ToolExposure.PROGRAMMATIC,
                python_name="get_repo_file",
                deferred=True,
                stub_tokens=96,
                source="hf",
            ),
            ToolSummary(
                name="hf__repo_files_diff",
                title=None,
                description="Diff repo files",
                args=None,
                suffix=None,
                template=None,
                is_mcp=True,
                group="hf",
                exposure=ToolExposure.PROGRAMMATIC,
                python_name="repo_files_diff",
                deferred=True,
                stub_tokens=120,
                source="hf",
            ),
            ToolSummary(
                name="github__search_repo_files",
                title=None,
                description="Search code on GitHub",
                args=None,
                suffix=None,
                template=None,
                is_mcp=True,
                group="github",
                exposure=ToolExposure.PROGRAMMATIC,
                python_name="search_repo_files",
                deferred=True,
                stub_tokens=210,
                source="github",
            ),
            ToolSummary(
                name="read_text",
                title=None,
                description="Read local text file",
                args=None,
                suffix=None,
                template=None,
                is_mcp=False,
                group="local",
                exposure=ToolExposure.PROGRAMMATIC,
                context_tokens=45,
                python_name="read_text",
                deferred=False,
                stub_tokens=45,
                source="local",
            ),
        ],
        provider=[
            ProviderToolSummary(name="web_search", enabled=True, description="Search the web"),
        ],
        ptc=ptc,
    )
    return listing, surface


def _make_sample_model(
    *,
    draft: str = "check ^tool:get_repo_file ^tool:read_text",
    plugin_enabled: bool = False,
    hf_stale: bool = False,
) -> ToolCapabilityModel:
    listing, surface = _make_sample_surface_and_listing()
    caches = [
        ServerToolCacheState(
            server_name="hf",
            mode="ttl",
            ttl_ms=300_000,
            fetched_at=time.time() - 120,
            tool_count=3,
            refreshes=1,
            stale_rejections=1 if hf_stale else 0,
        ),
        ServerToolCacheState(
            server_name="github",
            mode="ttl",
            fetched_at=time.time() - 600,
            tool_count=1,
            stale_rejections=1,
        ),
    ]
    plugins = [
        PluginToolsState(
            plugin_name="notes",
            enabled=plugin_enabled,
            tool_names=("notes_search", "notes_append"),
            config_path=Path("fastagent.config.yaml"),
        ),
    ]
    return build_tool_capability_model(
        listing,
        surface,
        discovered={"list_repo_files"},
        draft=draft,
        cache_states=caches,
        plugin_states=plugins,
    )


@pytest.mark.asyncio
async def test_live_tools_separate_signatures_and_calls_in_restored_history(tmp_path: Path) -> None:
    _, surface = _make_sample_surface_and_listing()
    path = str(tmp_path / "history.json")
    save_messages(
        [
            PromptMessageExtended(
                role="assistant",
                content=[],
                tool_calls={
                    "direct": CallToolRequest(params=CallToolRequestParams(name="search_tools")),
                    "cell": CallToolRequest(params=CallToolRequestParams(name="exec_sandbox")),
                },
            ),
            PromptMessageExtended(
                role="user",
                content=[],
                tool_results={
                    "direct": CallToolResult(content=[]),
                    "cell": CallToolResult(
                        content=[],
                        meta={
                            FAST_AGENT_PTC_CALLS: [
                                {
                                    "id": "cell::ptc-1",
                                    "tool": "hf__get_repo_file",
                                    "function": "get_repo_file",
                                },
                                {
                                    "id": "cell::ptc-2",
                                    "tool": "hf__get_repo_file",
                                    "function": "get_repo_file",
                                    "is_error": True,
                                },
                            ]
                        },
                    ),
                },
            ),
        ],
        path,
    )
    provider = SimpleNamespace(
        _agent=lambda _name: SimpleNamespace(message_history=load_messages(path))
    )

    for name, activity, detail_lines in (
        ("search_tools", "×1", ("Called ×1 in retained history", "direct: search")),
        (
            "get_repo_file",
            "×2  ○",
            ("Called ×2 in retained history", "Not in context: model lacks the signature"),
        ),
        (
            "repo_files_diff",
            "●",
            ("Called ×0 in retained history", "In context: model has the signature"),
        ),
    ):
        sheet = await build_live_tool_capability_sheet(provider, "main", surface_override=surface)
        assert sheet is not None
        sheet.handle(TextEvent(name))
        frame = sheet.frame()
        assert frame.rows[frame.cursor].label == name
        assert frame.detail is not None
        assert set(detail_lines) <= {line.plain for line in frame.detail.lines}
        rows = layout_frame(frame, 96, max_rows=20, glyphs=resolve_glyph_set(), no_color=True)
        # At split-pane width the routing reason may clip, but the activity must fit.
        assert any(name in line.plain and activity in line.plain for line, _ in rows)


def test_tool_activity_remains_visible_in_detail_when_row_badges_clip() -> None:
    listing, surface = _make_sample_surface_and_listing()
    tool = next(s for s in listing.programmatic if s.python_name == "repo_files_diff")
    tool.call_count = 2
    model = build_tool_capability_model(listing, surface, discovered={"repo_files_diff"})
    sheet = ToolCapabilitySheet(model, initial_query="repo_files_diff")
    frame = sheet.frame()

    rows = layout_frame(frame, 96, max_rows=20, glyphs=resolve_glyph_set(), no_color=True)
    rendered = "\n".join(line.plain for line, _ in rows)
    assert "×2  ●" in rendered
    assert "Discovered: search_tools returned the definition" in rendered
    assert "In context: model has the signature" in rendered
    assert "Called ×2 in retained history" in rendered


def test_tool_activity_tabs_distinguish_calls_from_current_definitions() -> None:
    listing, surface = _make_sample_surface_and_listing()
    listing.model[0].call_count = 1
    for tool in listing.programmatic:
        if tool.python_name in ("get_repo_file", "repo_files_diff"):
            tool.call_count = 2
    sheet = ToolCapabilitySheet(build_tool_capability_model(listing, surface))

    # Wrap back from All. Upfront definitions count even without a discovery event.
    sheet.handle(KeyEvent("shift_tab"))
    frame = sheet.frame()
    tab = frame.tabs[frame.active_tab]
    assert (tab.label, tab.badge) == ("in context", "2")
    assert {r.label for r in frame.rows if r.folded is None} == {"read_text", "repo_files_diff"}

    sheet.handle(KeyEvent("left"))
    frame = sheet.frame()
    tab = frame.tabs[frame.active_tab]
    assert (tab.label, tab.badge) == ("called", "3")
    assert {r.label for r in frame.rows if r.folded is None} == {
        "exec_sandbox",
        "get_repo_file",
        "repo_files_diff",
    }

    # Search and state filters narrow the tab without losing the query.
    sheet.handle(TextEvent("repo"))
    sheet.handle(KeyEvent("ctrl_f"))  # In context
    frame = sheet.frame()
    assert [r.label for r in frame.rows if r.folded is None] == ["repo_files_diff"]
    sheet.handle(KeyEvent("ctrl_f"))  # Not shown
    frame = sheet.frame()
    assert frame.query == "repo"
    assert [r.label for r in frame.rows if r.folded is None] == ["get_repo_file"]


def test_staging_is_independent_of_stub_visibility_and_state_filter() -> None:
    sheet = ToolCapabilitySheet(_make_sample_model(draft=""))
    assert [tab.label for tab in sheet.frame().tabs][:3] == ["all", "API", "upfront"]

    def row_text(name: str) -> str:
        lines = layout_frame(sheet.frame(), 120, max_rows=32, no_color=True)
        return next(
            line.plain.split("│")[0]
            for line, _ in lines
            if "│" in line.plain and name in line.plain.split("│")[0]
        )

    assert "●" in row_text("read_text")  # Upfront, not a discovery event.
    sheet.handle(TextEvent("get_repo_file"))
    assert "☐" in row_text("get_repo_file") and "○" in row_text("get_repo_file")
    sheet.handle(KeyEvent("ctrl_space"))
    assert "☑" in row_text("get_repo_file") and "○" in row_text("get_repo_file")
    sheet.handle(KeyEvent("ctrl_f"))  # In context
    assert not sheet.frame().rows
    sheet.handle(KeyEvent("ctrl_f"))  # Not shown
    assert "☑" in row_text("get_repo_file")
    assert sheet.frame().query == "get_repo_file"
    sheet.handle(KeyEvent("ctrl_f"))  # Called
    assert not sheet.frame().rows
    sheet.handle(KeyEvent("ctrl_f"))  # All
    assert "☑" in row_text("get_repo_file")


def test_tool_capabilities_module_is_toolkit_neutral() -> None:
    """tool_capabilities.py must not import textual, prompt_toolkit, or ui.live."""
    src = Path("src/fast_agent/ui/tool_capabilities.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    for mod in imported:
        assert not mod.startswith("textual"), f"Forbidden textual import: {mod}"
        assert not mod.startswith("prompt_toolkit"), f"Forbidden prompt_toolkit import: {mod}"
        assert "ui.live" not in mod, f"Forbidden ui.live import: {mod}"


def test_build_tool_capability_model_combinations_and_disabled_plugins() -> None:
    """Model builds cleanly from (listing, surface), listing-only, and surface-only."""
    listing, surface = _make_sample_surface_and_listing()
    disabled_plugin = PluginToolsState(
        plugin_name="notes",
        enabled=False,
        tool_names=("notes_search", "notes_append"),
        config_path=Path("fastagent.config.yaml"),
    )

    # 1. Both listing & surface, draft with real mention + backticked mention
    m_both = build_tool_capability_model(
        listing,
        surface,
        discovered={"list_repo_files"},
        draft="use `^tool:search_repo_files` and ^tool:get_repo_file",
        plugin_states=[disabled_plugin],
    )
    by_py = {e.python_name: e for e in m_both.entries if e.python_name}
    assert by_py["get_repo_file"].in_draft is True
    assert by_py["search_repo_files"].in_draft is False  # inside markdown code span
    assert by_py["list_repo_files"].discovered is True
    assert by_py["list_repo_files"].net_tokens == 140  # deferred & not seen
    assert by_py["repo_files_diff"].net_tokens == 0  # deferred & seen -> 0
    assert by_py["read_text"].net_tokens == 0  # upfront callable -> 0
    assert by_py["notes_search"].enabled is False
    assert by_py["notes_search"].stageable is False
    assert by_py["list_repo_files"].matches("repo fi")
    assert by_py["list_repo_files"].matches("HF LIST")
    assert not by_py["list_repo_files"].matches("github")

    # 2. Listing only
    m_listing = build_tool_capability_model(listing, None, draft="^tool:list_repo_files")
    assert m_listing.surface_tokens == 1410
    assert m_listing.code_tool == "exec_sandbox"
    assert any(e.python_name == "list_repo_files" and e.in_draft for e in m_listing.entries)

    # 3. Surface only
    m_surface = build_tool_capability_model(None, surface, discovered={"list_repo_files"})
    assert m_surface.surface_tokens == 1410
    assert m_surface.searchable_tokens == 140 + 96 + 120 + 210
    assert any(e.python_name == "list_repo_files" and e.discovered for e in m_surface.entries)


def test_format_stub_for_width_ast_reflow_and_fallback() -> None:
    """Long signatures explode onto one param per line while preserving docstring; invalid syntax falls back."""
    wide_stub = (
        'async def list_repo_files(*, repo_id: str, revision: str = "main", '
        "path_prefix: str | None = None) -> list[str]:\n"
        '    """List files in a Hub repo.\n\n'
        "    Args:\n"
        "        repo_id: Repository identifier.\n"
        '    """\n'
        "    ..."
    )
    reflowed = format_stub_for_width(wide_stub, width=50)
    lines = reflowed.splitlines()
    assert lines[0] == "async def list_repo_files("
    assert "    *," in lines
    assert "    repo_id: str," in lines
    assert "    path_prefix: str | None = None," in lines
    assert ") -> list[str]:" in lines
    assert '    """List files in a Hub repo.' in reflowed
    assert "        repo_id: Repository identifier." in reflowed
    # Must still parse as valid Python
    ast.parse(reflowed)

    # Short stub stays untouched
    short_stub = "def ping(x: int) -> bool:\n    ..."
    assert format_stub_for_width(short_stub, width=72) == short_stub

    # Non-Python stub falls back cleanly
    non_py = "web_search (provider-hosted, enabled)"
    assert format_stub_for_width(non_py, width=20) == non_py


def test_find_partial_and_restage_tool_mentions_in_place_and_caret() -> None:
    """restage_tool_mentions edits in-place, respects code spans, replaces partials, and tracks caret."""
    # Partial detection at caret
    draft = "compare ^tool:list_re files"
    assert find_partial_tool_mention_at_caret(draft, 21) == (8, 21, "list_re")
    assert find_partial_tool_mention_at_caret("compare `^tool:list_re`", 20) is None
    assert find_partial_tool_mention_at_caret("plain words", 5) is None

    # Replace partial at end of draft + caret moves to end
    d1 = "check ^tool:list_r"
    partial = find_partial_tool_mention_at_caret(d1, len(d1))
    assert partial == (6, 18, "list_r")
    new_d1, new_c1 = restage_tool_mentions(
        d1,
        len(d1),
        added=("list_repo_files",),
        removed=(),
        replace_partial=(partial[0], partial[1]),
    )
    assert new_d1 == "check ^tool:list_repo_files"
    assert new_c1 == len(new_d1)

    # Code-span preservation: `^tool:keep` is NEVER deleted even if in removed
    d2 = "use `^tool:keep` and ^tool:keep plus ^tool:drop\nnext line"
    new_d2, new_c2 = restage_tool_mentions(
        d2,
        len(d2),
        added=("fresh",),
        removed=("keep", "drop"),
    )
    assert "`^tool:keep`" in new_d2
    assert "^tool:drop" not in new_d2
    assert "\nnext line" in new_d2
    assert new_d2.endswith("^tool:fresh")
    assert new_c2 == len(new_d2)

    # Caret in middle shifts accurately when earlier token is removed
    d3 = "fix ^tool:old_fn then inspect"
    # Caret right after "then" (index 21)
    caret_pos = d3.index("then") + 4
    new_d3, new_c3 = restage_tool_mentions(
        d3,
        caret_pos,
        added=("new_fn",),
        removed=("old_fn",),
    )
    assert new_d3 == "fix then inspect ^tool:new_fn"
    assert new_d3[:new_c3] == "fix then"


def test_tool_capability_sheet_smart_space_and_batched_text_events() -> None:
    """Smart Space handles batched TextEvents, double-space toggle, Down+Space, and Ctrl+Space."""
    model = _make_sample_model(draft="")
    sheet = ToolCapabilitySheet(model, intent="stage")

    # 1. Batched TextEvent("repo fi") types into filter and sets focus="filter"
    step = sheet.handle(TextEvent("repo fi"))
    assert step is not None and not step.done
    assert sheet.frame().query == "repo fi"
    assert sheet.focus == "filter"

    # 2. Ctrl+Space ALWAYS toggles even when focus == "filter"
    step = sheet.handle(KeyEvent("ctrl_space"))
    assert step is not None
    assert "staged" in sheet.frame().status
    assert sheet.focus == "list"

    # 3. Clear query, then batched double space "repo  " filters and toggles top match
    sheet.handle(KeyEvent("ctrl_u"))
    assert sheet.frame().query == ""
    step = sheet.handle(TextEvent("repo  "))
    assert step is not None
    assert sheet.focus == "list"
    # Was staged in step 2 -> toggled back to unstaged
    assert "unstaged" in sheet.frame().status

    # 4. Type "repo", press Down (focus -> list), then Space toggles highlighted row
    sheet.handle(KeyEvent("ctrl_u"))
    sheet.handle(TextEvent("repo"))
    assert sheet.focus == "filter"
    step_dn = sheet.handle(KeyEvent("down"))
    assert step_dn is not None
    assert sheet.focus == "list"
    step_sp = sheet.handle(TextEvent(" "))
    assert step_sp is not None
    assert "staged" in sheet.frame().status

    # 5. Enter returns ToolStagingResult
    done_step = sheet.handle(KeyEvent("enter"))
    assert done_step is not None and done_step.done is True
    assert isinstance(done_step.result, ToolStagingResult)
    assert len(done_step.result.added) == 1


def test_net_token_meter_and_draft_echo_and_large_warning() -> None:
    """Net token meter adds deferred unseen, +0 for seen, subtracts removed in_draft, and flags large stubs."""
    model = _make_sample_model(draft="fix ^tool:get_repo_file ^tool:read_text")
    sheet = ToolCapabilitySheet(
        model,
        intent="stage",
        draft="fix ^tool:get_repo_file ^tool:read_text",
    )

    f0 = sheet.frame()
    assert "staged 2" in f0.summary
    assert "+0 tok" in f0.summary
    assert f0.echo == "fix ^tool:get_repo_file ^tool:read_text"
    assert f0.echo_label == "draft"

    # Cursor starts on list_repo_files (deferred, unseen, +140 tok) -> Space stages it
    sheet.handle(TextEvent(" "))
    f1 = sheet.frame()
    assert "staged 3" in f1.summary
    assert "+140 tok" in f1.summary
    assert f1.echo is not None and "^tool:list_repo_files" in f1.echo

    # Move down to get_repo_file (in_draft, +96 tok) -> Space unstages it -> net = 140 - 96 = +44
    sheet.handle(KeyEvent("down"))
    sheet.handle(TextEvent(" "))
    f2 = sheet.frame()
    assert "staged 2" in f2.summary
    assert "+44 tok" in f2.summary
    assert f2.echo is not None and "^tool:get_repo_file" not in f2.echo

    # Move down to repo_files_diff (seen=True, net_tokens=0) -> Space stages it -> net stays +44
    sheet.handle(KeyEvent("down"))
    sheet.handle(TextEvent(" "))
    f3 = sheet.frame()
    assert "staged 3" in f3.summary
    assert "+44 tok" in f3.summary

    # Large definition warning when net >= LARGE_STUB_TOKENS
    huge_surface = ToolSurface(
        tools=(
            SurfaceTool(
                tool=Tool(name="huge__tool", description="Huge", input_schema={}),
                exposure=ToolExposure.PROGRAMMATIC,
                context_tokens=0,
                python_name="huge_tool",
                stub="async def huge_tool() -> None: ...",
                deferred=True,
                stub_tokens=LARGE_STUB_TOKENS + 50,
                source="huge",
                seen=False,
            ),
        )
    )
    huge_sheet = ToolCapabilitySheet(
        build_tool_capability_model(None, huge_surface),
        intent="stage",
    )
    huge_sheet.handle(TextEvent(" "))
    assert "◆ large definitions" in huge_sheet.frame().summary


@pytest.mark.asyncio
async def test_plugin_toggle_and_mcp_cache_refresh_effects() -> None:
    """Ctrl+E toggles plugin tools via async effect; Ctrl+R refreshes MCP cache via async effect."""
    toggled: list[tuple[str, bool]] = []
    refreshed: list[str] = []

    async def _on_toggle(plugin_name: str, enabled: bool) -> ToolCapabilityModel:
        toggled.append((plugin_name, enabled))
        return _make_sample_model(plugin_enabled=enabled)

    async def _on_refresh(server_name: str) -> ToolCapabilityModel:
        refreshed.append(server_name)
        return _make_sample_model(hf_stale=False)

    model = _make_sample_model(plugin_enabled=False, hf_stale=True)
    sheet = ToolCapabilitySheet(
        model,
        intent="explore",
        on_toggle_plugin_tools=_on_toggle,
        on_refresh_mcp_cache=_on_refresh,
    )

    # Navigate to MCP group `hf` and press Ctrl+R
    rows = sheet.frame().rows
    hf_idx = next(i for i, r in enumerate(rows) if r.key == "group:mcp:hf")
    sheet.handle(KeyEvent("home"))
    for _ in range(hf_idx):
        sheet.handle(KeyEvent("down"))
    step_r = sheet.handle(KeyEvent("ctrl_r"))
    assert step_r is not None and step_r.effect is not None
    await step_r.effect()
    assert refreshed == ["hf"]
    assert "refreshed" in sheet.frame().status

    # Navigate to disabled plugin group `notes` and press Ctrl+E
    rows2 = sheet.frame().rows
    notes_idx = next(i for i, r in enumerate(rows2) if r.key == "group:plugin:notes")
    assert rows2[notes_idx].folded is True  # disabled plugin starts folded
    sheet.handle(KeyEvent("home"))
    for _ in range(notes_idx):
        sheet.handle(KeyEvent("down"))
    step_e = sheet.handle(KeyEvent("ctrl_e"))
    assert step_e is not None and step_e.effect is not None
    await step_e.effect()
    assert toggled == [("notes", True)]
    assert "enabled" in sheet.frame().status
    # Group unfolded after enabling
    rows3 = sheet.frame().rows
    notes_row3 = next(r for r in rows3 if r.key == "group:plugin:notes")
    assert notes_row3.folded is False


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [120, 72])
async def test_tool_detail_drag_copies_only_selected_python(
    monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    from fast_agent.ui.live.model import SessionActivityStore
    from fast_agent.ui.live.sheets import WorkbenchSheetWidget
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    model = _make_sample_model()
    entry = next(e for g in model.groups for e in g.entries if e.python_name == "list_repo_files")
    sheet = ToolCapabilitySheet(model)
    sheet.focus_tool(entry)
    copied: list[str] = []

    def copy(text: str, **kwargs: object) -> bool:
        copied.append(text)
        return True

    monkeypatch.setattr("fast_agent.ui.live.workbench_app.copy_text_pure", copy)
    monkeypatch.setattr("fast_agent.ui.live.clipboard.copy_text_pure", copy)
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(width, 36)) as pilot:
        task = asyncio.create_task(app.run_sheet(sheet))
        await pilot.pause()
        widget = app.query_one(WorkbenchSheetWidget)
        detail = widget.query_one(".wb-sheet-detail")
        lines = [detail.render_line(y).text for y in range(detail.size.height)]
        start = next(i for i, line in enumerate(lines) if "async def" in line)
        end = lines[start + 2].index("str") + 2
        await pilot.mouse_down(detail, offset=(6, start))
        await pilot.hover(detail, offset=(end, start + 2))
        await pilot.mouse_up(detail, offset=(end, start + 2))
        await pilot.pause()
        assert copied == ["def list_repo_files(\n    *,\n    repo_id: str"]
        if width == 120:
            await pilot.press("ctrl+y")
            assert copied[1:] == [entry.stub]
            assert not task.done()
            await pilot.press("down")
            assert not app.screen.get_selected_text()
        await pilot.press("escape")
        assert await task is None
        assert not app.screen.get_selected_text()


def test_layout_frame_responsive_120_72_40_honest_folds_and_ansi16() -> None:
    """ToolCapabilitySheet renders cleanly at 120 (split), 72 (drawer), and 40 cols with honest folds and ANSI-16."""
    g = resolve_glyph_set("unicode")
    model = _make_sample_model()
    sheet = ToolCapabilitySheet(model, intent="stage", draft="fix ^tool:get_repo_file")

    frame = sheet.frame()
    assert frame.tall is True
    assert frame.detail is not None

    # Honest fold contract: group rows have folded=True/False; leaf rows have folded=None
    group_rows = [r for r in frame.rows if r.key.startswith("group:")]
    leaf_rows = [r for r in frame.rows if r.key.startswith("entry:")]
    assert group_rows and all(r.folded is not None for r in group_rows)
    assert leaf_rows and all(r.folded is None for r in leaf_rows)

    for cols in (120, 72, 40):
        rendered = layout_frame(frame, cols, max_rows=20, glyphs=g, no_color=False)
        assert rendered
        plains = [ln.plain.replace(CARET_SENTINEL, "") for ln, _ in rendered]
        for ln, plain in zip((t for t, _ in rendered), plains, strict=True):
            assert cell_len(plain) <= cols, f"Overflow at {cols} cols: {plain!r}"
            ansi = render_text_ansi16(ln, no_color=False)
            assert "38;2;" not in ansi
            assert "48;2;" not in ansi

        if cols == 120:
            # Side-by-side split pane uses vertical gutter `│`
            assert any("│" in p for p in plains)
        if cols == 72:
            # Narrow inspector drawer renders detail below list
            assert any("^tool:list_repo_files" in p for p in plains)

    # Every mutating handle() call returns non-None SheetStep; detail scrolling & `?` work
    for ev in (
        KeyEvent("alt_down"),
        KeyEvent("alt_pagedown"),
        KeyEvent("alt_up"),
        KeyEvent("alt_pageup"),
        KeyEvent("right"),
        KeyEvent("left"),
        KeyEvent("tab"),
        KeyEvent("shift_tab"),
        TextEvent("?"),
        TextEvent("?"),
        PasteEvent("repo"),
        KeyEvent("backspace"),
        KeyEvent("ctrl_u"),
    ):
        step = sheet.handle(ev)
        assert step is not None


def test_find_partial_tool_mention_strict_grammar_preserves_punctuation() -> None:
    # Caret at end of "Use ^tool:rea,then" is after ",then" -> NOT inside ^tool:rea.
    draft = "Use ^tool:rea,then"
    assert find_partial_tool_mention_at_caret(draft, len(draft)) is None

    # Caret right after "rea" returns exact (4, 13, "rea") so ",then" is preserved.
    res = find_partial_tool_mention_at_caret(draft, 13)
    assert res == (4, 13, "rea")

    # Restaging with added=("read",) preserves ",then".
    updated, _ = restage_tool_mentions(
        draft,
        13,
        added=("read",),
        removed=(),
        replace_partial=(4, 13),
    )
    assert ",then" in updated
    assert "^tool:read" in updated

    # Restaging with empty added NEVER deletes replace_partial.
    unchanged, _ = restage_tool_mentions(
        draft,
        13,
        added=(),
        removed=(),
        replace_partial=(4, 13),
    )
    assert unchanged == draft


def test_tool_sheet_public_properties_remove_badge_tab_stability_and_no_double_glyph() -> None:
    g = resolve_glyph_set("unicode")
    model = _make_sample_model()
    draft = "Use ^tool:get_repo_file and ^tool:list"
    partial = find_partial_tool_mention_at_caret(draft, len(draft))
    assert partial is not None

    sheet = ToolCapabilitySheet(
        model,
        intent="stage",
        draft=draft,
        caret=len(draft),
        initial_query=partial[2],
        replace_partial=(partial[0], partial[1]),
    )
    # Public properties expose stageable status and partial token without private attr access.
    assert sheet.has_stageable_tools is True
    assert sheet.replace_partial == (partial[0], partial[1])
    assert sheet.partial_token_text == "^tool:list"

    # Opened from replace_partial: starts with list focus so Space immediately stages top match!
    assert sheet.focus == "list"
    sheet.handle(KeyEvent("space"))
    frame_after_stage = sheet.frame()
    assert "list_repo_files staged" in frame_after_stage.status
    assert not frame_after_stage.status.startswith(("●", "○"))
    assert "staged 3 (1 new)" in frame_after_stage.summary

    # Rendered layout_frame has NO doubled ● ● or ● ○ glyph on status line.
    rendered = layout_frame(frame_after_stage, 120, max_rows=20, glyphs=g, no_color=True)
    plains = [ln.plain.replace(CARET_SENTINEL, "") for ln, _ in rendered]
    assert not any("● ●" in p or "● ○" in p for p in plains)

    # Unstaging an already-in-draft tool shows "- remove" badge instead of stale "in draft".
    sheet.handle(KeyEvent("ctrl_u"))
    # 40-col layout sheds lower-priority hints cleanly, keeping anchors (`enter apply` and `esc close`).
    rendered_40 = layout_frame(sheet.frame(), 40, max_rows=20, glyphs=g, no_color=True)
    plains_40 = [ln.plain.replace(CARET_SENTINEL, "") for ln, _ in rendered_40]
    assert any("enter apply" in p and "esc close" in p for p in plains_40)
    rows = sheet.frame().rows
    get_idx = next(i for i, r in enumerate(rows) if r.label == "get_repo_file")
    sheet._cursor = get_idx
    sheet.handle(KeyEvent("space"))
    unstaged_rows = sheet.frame().rows
    get_row = next(r for r in unstaged_rows if r.label == "get_repo_file")
    assert get_row.badge == "- remove"


def test_tool_sheet_tab_key_stability_mid_turn_gating_and_refresh_error() -> None:
    model = _make_sample_model()
    turn_active = True

    async def _toggle(_plugin: str, _enabled: bool) -> ToolCapabilityModel:
        return model

    async def _refresh_fail(_server: str) -> tuple[bool, ToolCapabilityModel | None, str]:
        return (False, None, "connection refused")

    sheet = ToolCapabilitySheet(
        model,
        intent="explore",
        on_toggle_plugin_tools=_toggle,
        on_refresh_mcp_cache=_refresh_fail,
        is_turn_active=lambda: turn_active,
    )
    # Switch to "searchable" tab by key.
    while sheet._active_tab_key() != "searchable":
        sheet.handle(KeyEvent("right"))
    assert sheet._active_tab_key() == "searchable"

    # Mid-turn gating blocks Ctrl+E and Ctrl+R with calm info status.
    rows = sheet.frame().rows
    mcp_idx = next(i for i, r in enumerate(rows) if r.key.startswith("group:mcp:"))
    sheet._cursor = mcp_idx
    step_r_blocked = sheet.handle(KeyEvent("ctrl_r"))
    assert step_r_blocked.effect is None
    assert sheet.frame().status == "wait for active turn to finish"
    assert sheet.frame().status_kind == "info"

    # Once turn finishes, Ctrl+R runs and surfaces error status on ok=False!
    turn_active = False
    step_r = sheet.handle(KeyEvent("ctrl_r"))
    assert step_r.effect is not None
    eff = step_r.effect

    async def _run_refresh() -> None:
        await eff()

    asyncio.run(_run_refresh())
    assert sheet.frame().status == "connection refused"
    assert sheet.frame().status_kind == "error"

    # Active tab key stays "searchable" even when a new tier tab is added by model update!
    assert sheet._active_tab_key() == "searchable"


def test_tool_capability_sheet_shared_chrome_hints_badges_and_explore_enter() -> None:
    from fast_agent.ui.sheet_hints import format_hints_plain
    from fast_agent.ui.sheet_primitives import SheetHint

    model = _make_sample_model()
    sheet = ToolCapabilitySheet(model, intent="explore")
    f = sheet.frame()

    # Tab counts live in SheetTab.badge, never baked into label.
    assert all(not any(c.isdigit() for c in t.label) and t.badge.isdigit() for t in f.tabs)

    # Structured hints: no ctrl+c, no tab-switch item, truthful esc close.
    assert isinstance(f.hints, tuple) and all(isinstance(h, SheetHint) for h in f.hints)
    plain = format_hints_plain(f.hints)
    assert "ctrl+c" not in plain
    assert "tab" not in plain.lower()
    assert "esc close" in plain

    # Non-stageable row in explore mode advertises `enter detail` and Enter toggles detail (not close).
    sent_idx = next(i for i, r in enumerate(f.rows) if r.label == "exec_sandbox")
    sheet._cursor = sent_idx
    f_sent = sheet.frame()
    assert "enter detail" in format_hints_plain(f_sent.hints)
    assert f_sent.detail is not None
    step = sheet.handle(KeyEvent("enter"))
    assert step.done is False
    assert sheet.frame().detail is None
    assert "shift+↑↓" not in format_hints_plain(sheet.frame().hints)

    # Non-empty filter advertises `esc clear`, and ←/→ still switch tabs.
    sheet.handle(TextEvent("list"))
    assert "esc clear" in format_hints_plain(sheet.frame().hints)
    tab_before = sheet.frame().active_tab
    sheet.handle(KeyEvent("right"))
    assert sheet.frame().active_tab != tab_before


def test_changed_ptc_tool_shows_changed_badge_and_signature_in_live_sheet() -> None:
    """SurfaceTool.changed propagates to ToolEntry and renders 'changed' in live sheet."""
    _, base = _make_sample_surface_and_listing()
    surface = ToolSurface(
        tools=tuple(
            replace(st, seen=False, changed=True)
            if st.python_name in ("get_repo_file", "repo_files_diff", "read_text")
            else st
            for st in base.tools
        ),
        programmatic=base.programmatic,
    )
    listing = build_tools_listing(SimpleNamespace(message_history=[]), surface)
    for summary in listing.programmatic:
        if summary.python_name == "get_repo_file":
            summary.call_count = 2

    # Propagation works from both listing+surface and surface-only paths.
    model_from_listing = build_tool_capability_model(listing, surface)
    model_from_surface = build_tool_capability_model(None, surface)
    for model in (model_from_listing, model_from_surface):
        by_py = {e.python_name: e for e in model.entries if e.python_name}
        assert by_py["get_repo_file"].changed is True
        assert by_py["repo_files_diff"].changed is True
        assert by_py["read_text"].changed is True
        assert by_py["list_repo_files"].changed is False

    for name in ("get_repo_file", "repo_files_diff", "read_text"):
        sheet = ToolCapabilitySheet(model_from_listing)
        sheet.handle(TextEvent(name))
        frame = sheet.frame()
        assert frame.rows[frame.cursor].label == name
        assert frame.rows[frame.cursor].badge == "changed"
        rendered = layout_frame(frame, 128, max_rows=20)
        row = next(
            line.plain.split("│")[0]
            for line, _ in rendered
            if "│" in line.plain and name in line.plain.split("│")[0]
        )
        assert "○" in row
        if name == "get_repo_file":
            assert "×2" in row
        assert frame.detail is not None
        detail_lines = {line.plain for line in frame.detail.lines}
        assert "Definition changed since it was shown to the model" in detail_lines
        assert not any("in context" in line.lower() for line in detail_lines)


def test_mcp_badge_tracks_current_validity_not_historical_stale_counts() -> None:
    model = _make_sample_model(hf_stale=True)
    cache = next(group.cache for group in model.groups if group.key == "hf")
    assert cache is not None
    cache.stale_signals = 2
    sheet = ToolCapabilitySheet(model, intent="explore")

    def badge() -> str:
        return next(row.meta for row in sheet.frame().rows if row.key == "group:mcp:hf")

    cache.fetched_at = time.monotonic() - 301
    assert "stale" in badge()
    cache.fetched_at = time.monotonic()
    assert "catalog" in badge() and "stale" not in badge()
    cache.invalidate("tools changed")
    assert "stale" in badge()
