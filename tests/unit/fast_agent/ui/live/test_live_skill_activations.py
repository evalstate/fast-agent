"""Contract tests for Live Renderer skill-activation visibility and MCP local-copy flagging."""

from __future__ import annotations

from io import StringIO
from typing import TYPE_CHECKING, Any

import pytest
from rich.console import Console

from fast_agent.commands.handlers.skills import _format_install_result
from fast_agent.mcp.aggregator_status import ServerStatus
from fast_agent.ui import mcp_display
from fast_agent.ui.live.model import (
    SandboxCellItem,
    SandboxChildCall,
    SessionActivityStore,
    ToolRowItem,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_item_parts
from fast_agent.ui.live.rollup import render_minimal_machinery_rollup
from fast_agent.ui.live.sheet_host import KeyEvent, TextEvent
from fast_agent.ui.live.skill_sheet import SkillCapabilitySheet
from fast_agent.ui.skill_capabilities import (
    CatalogSkillEntry,
    CatalogSkillGroup,
    SkillCapabilityModel,
    SkillRegistryEntry,
)

if TYPE_CHECKING:
    from pathlib import Path


def _plain_lines(rows: list[Any]) -> list[str]:
    return [row.plain for row in rows]


def _make_reducer() -> tuple[SessionActivityStore, ActivityReducer]:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("test prompt")
    return store, reducer


# ----------------------------------------------------------------------
# 1. MCP runtime skills (`read_mcp_skill`)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "expected_subject", "expected_label"),
    [
        (
            {"action": "read", "server": "docs", "skill": "api-guide"},
            "docs:api-guide",
            "skill docs:api-guide",
        ),
        (
            {"server": "docs", "skill": "api-guide"},
            "docs:api-guide",
            "skill docs:api-guide",
        ),
        (
            {"action": "read", "server": "docs", "skill": "api-guide", "path": "SKILL.md"},
            "docs:api-guide",
            "skill docs:api-guide",
        ),
        (
            {
                "action": "read",
                "server": "docs",
                "skill": "api-guide",
                "path": "references/auth.md",
            },
            "file docs:api-guide/references/auth.md",
            "skill file docs:api-guide/references/auth.md",
        ),
        (
            {"action": "list_files", "server": "docs", "skill": "api-guide"},
            "files docs:api-guide",
            "skill files docs:api-guide",
        ),
        (
            {"action": "read", "server": "acme", "uri": "skill://acme/refunds/SKILL.md"},
            "acme:refunds",
            "skill acme:refunds",
        ),
        (
            {
                "action": "read",
                "server": "acme",
                "uri": "skill://acme/refunds/SKILL.md",
                "path": "references/GUIDE.md",
            },
            "file acme:refunds/references/GUIDE.md",
            "skill file acme:refunds/references/GUIDE.md",
        ),
        (
            {
                "action": "list_files",
                "server": "acme",
                "uri": "skill://acme/refunds/SKILL.md",
                "path": "templates",
            },
            "files acme:refunds/templates",
            "skill files acme:refunds/templates",
        ),
        (
            {"action": "list_skills", "server": "docs"},
            "list docs",
            "skill list docs",
        ),
    ],
)
def test_mcp_read_mcp_skill_classifications_and_minimal_rollup(
    args: dict[str, Any],
    expected_subject: str,
    expected_label: str,
) -> None:
    store, reducer = _make_reducer()
    row = reducer.start_tool_call(
        "read_mcp_skill",
        args,
        tool_use_id="mcp-sk-1",
    )
    assert row is not None
    assert row.verb == "skill"
    assert row.subject == expected_subject
    assert store.active_turn is not None

    # Running state in minimal mode
    running_lines = _plain_lines(
        render_minimal_machinery_rollup(store.active_turn.items, cols=100, no_color=True)
    )
    assert len(running_lines) == 1
    assert expected_label in running_lines[0]
    assert "read_mcp_skill" not in running_lines[0]

    # Completed state in minimal mode
    reducer.finish_tool_call("mcp-sk-1", result_text="# API Guide")
    done_lines = _plain_lines(
        render_minimal_machinery_rollup(store.active_turn.items, cols=100, no_color=True)
    )
    assert len(done_lines) == 1
    assert expected_label in done_lines[0]
    assert "read_mcp_skill" not in done_lines[0]

    # Standard (calm) rendering also surfaces the skill label clearly
    parts = render_item_parts(row, cols=100, detail="calm", no_color=True)
    assert any(expected_label in p.text.plain for p in parts)


def test_mcp_skill_failure_surfaces_skill_name_in_minimal_mode() -> None:
    store, reducer = _make_reducer()
    reducer.start_tool_call(
        "read_mcp_skill",
        {"action": "read", "server": "docs", "skill": "missing-skill"},
        tool_use_id="mcp-sk-fail",
    )
    reducer.finish_tool_call(
        "mcp-sk-fail",
        is_error=True,
        result_text="skill not found",
    )
    assert store.active_turn is not None
    lines = _plain_lines(
        render_minimal_machinery_rollup(store.active_turn.items, cols=100, no_color=True)
    )
    assert len(lines) == 1
    assert "skill docs:missing-skill" in lines[0]
    assert "skill not found" in lines[0]


# ----------------------------------------------------------------------
# 2. Local filesystem skills (direct tools & dedicated tools)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool_name", "path", "expected_skill"),
    [
        ("read_text_file", "/home/user/.fast-agent/skills/claude-api/SKILL.md", "claude-api"),
        ("read_file", "skills/deploy-check/SKILL.md", "deploy-check"),
        ("slice_file", ".fast-agent/skills/pdf-reader/SKILL.md", "pdf-reader"),
        ("view_file", r"C:\Users\me\.fast-agent\skills\win-skill\SKILL.md", "win-skill"),
        ("read", "/opt/skills/sql-analyst/SKILL.md", "sql-analyst"),
    ],
)
def test_local_direct_file_read_skill_md_classified_as_skill(
    tool_name: str,
    path: str,
    expected_skill: str,
) -> None:
    store, reducer = _make_reducer()
    row = reducer.start_tool_call(
        tool_name,
        {"path": path},
        tool_use_id="local-sk-1",
    )
    assert row is not None
    assert row.verb == "skill"
    assert row.subject == expected_skill

    reducer.finish_tool_call("local-sk-1", result_text="---\nname: skill\n---")
    assert store.active_turn is not None
    lines = _plain_lines(
        render_minimal_machinery_rollup(store.active_turn.items, cols=100, no_color=True)
    )
    assert len(lines) == 1
    assert f"skill {expected_skill}" in lines[0]
    assert "SKILL.md" not in lines[0]
    assert "read 1 file" not in lines[0]


def test_local_skill_read_does_not_merge_with_subsequent_file_read() -> None:
    store, reducer = _make_reducer()
    reducer.start_tool_call(
        "read_text_file",
        {"path": "/repo/.fast-agent/skills/claude-api/SKILL.md"},
        tool_use_id="t1",
    )
    reducer.finish_tool_call("t1", result_text="skill body")

    reducer.start_tool_call(
        "read_text_file",
        {"path": "src/app.py"},
        tool_use_id="t2",
    )
    reducer.finish_tool_call("t2", result_text="print('hi')")

    assert store.active_turn is not None
    tool_items = [it for it in store.active_turn.items if isinstance(it, ToolRowItem)]
    assert len(tool_items) == 2
    lines = _plain_lines(
        render_minimal_machinery_rollup(store.active_turn.items, cols=100, no_color=True)
    )
    assert len(lines) == 2
    assert "skill claude-api" in lines[0]
    assert "read app.py" in lines[1]


@pytest.mark.parametrize(
    ("tool_name", "args", "expected_skill"),
    [
        ("read_skill", {"name": "release-notes"}, "release-notes"),
        ("load_skill", {"skill": "triage"}, "triage"),
        ("skill", {"skill_name": "code-review"}, "code-review"),
    ],
)
def test_dedicated_skill_tools_surface_in_minimal_mode(
    tool_name: str,
    args: dict[str, Any],
    expected_skill: str,
) -> None:
    store, reducer = _make_reducer()
    row = reducer.start_tool_call(tool_name, args, tool_use_id="ded-1")
    assert row is not None
    assert row.verb == "skill"
    assert row.subject == expected_skill
    reducer.finish_tool_call("ded-1", result_text="loaded")

    assert store.active_turn is not None
    lines = _plain_lines(
        render_minimal_machinery_rollup(store.active_turn.items, cols=100, no_color=True)
    )
    assert len(lines) == 1
    assert f"skill {expected_skill}" in lines[0]


# ----------------------------------------------------------------------
# 3. PTC `exec_sandbox` skill reads (host code + inner child calls)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "expected_skill"),
    [
        (
            'with open("/home/u/.fast-agent/skills/claude-api/SKILL.md") as f:\n    print(f.read())',
            "claude-api",
        ),
        (
            'print(slice_file("/repo/.fast-agent/skills/pdf-reader/SKILL.md", start=1, end=80))',
            "pdf-reader",
        ),
        (
            'txt = Path(".fast-agent/skills/sql-analyst/SKILL.md").read_text()',
            "sql-analyst",
        ),
    ],
)
def test_ptc_sandbox_code_skill_md_reads_surface_as_skill_activation(
    code: str,
    expected_skill: str,
) -> None:
    cell = SandboxCellItem(
        item_id="cell-1",
        turn_id="turn-1",
        cell_number=1,
        state="completed",
        code=code,
    )
    lines = _plain_lines(render_minimal_machinery_rollup([cell], cols=100, no_color=True))
    assert len(lines) == 1
    assert f"skill {expected_skill}" in lines[0]
    assert "SKILL.md" not in lines[0]
    assert "ran python step" not in lines[0]


def test_ptc_sandbox_code_reading_skill_and_other_files_surfaces_both() -> None:
    code = (
        's = Path("/repo/.fast-agent/skills/claude-api/SKILL.md").read_text()\n'
        'a = open("src/foo.py").read()\n'
        'b = open("src/bar.py").read()\n'
    )
    cell = SandboxCellItem(
        item_id="cell-2",
        turn_id="turn-1",
        cell_number=2,
        state="completed",
        code=code,
    )
    lines = _plain_lines(render_minimal_machinery_rollup([cell], cols=100, no_color=True))
    assert len(lines) == 2
    assert "skill claude-api" in lines[0]
    assert "read foo.py, bar.py" in lines[1]
    assert "SKILL.md" not in lines[1]


def test_ptc_sandbox_inner_child_mcp_skill_and_local_skill_calls() -> None:
    cell = SandboxCellItem(
        item_id="cell-3",
        turn_id="turn-1",
        cell_number=3,
        state="completed",
        code="await read_mcp_skill(server='docs', skill='api-guide')",
        calls=[
            SandboxChildCall(
                call_id="c1",
                tool_name="read_mcp_skill",
                verb="skill",
                subject="docs:api-guide",
                args={"action": "read", "server": "docs", "skill": "api-guide"},
                state="completed",
            ),
            SandboxChildCall(
                call_id="c2",
                tool_name="read_text_file",
                verb="skill",
                subject="claude-api",
                args={"path": "/repo/.fast-agent/skills/claude-api/SKILL.md"},
                state="completed",
            ),
        ],
    )
    lines = _plain_lines(render_minimal_machinery_rollup([cell], cols=100, no_color=True))
    assert len(lines) == 2
    assert "skill docs:api-guide" in lines[0]
    assert "skill claude-api" in lines[1]


# ----------------------------------------------------------------------
# 4. MCP remote-skill local-copy install flagging (advanced / not recommended)
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skill_sheet_flags_mcp_local_copy_install_as_advanced_and_keeps_install_working(
    tmp_path: Path,
) -> None:
    mcp_entry = CatalogSkillEntry(
        name="hub-search",
        description="Search Hub datasets over MCP.",
        source_label="mcp:hf",
        repo_subdir="",
        bundle_name=None,
        bundle_description=None,
        installed=False,
    )
    model = SkillCapabilityModel(
        installed_groups=(),
        managed_directory=tmp_path / ".fast-agent/skills",
        managed_directory_display=".fast-agent/skills",
        managed_source="default",
        has_agent_override=False,
        remote_env_warning=None,
        active_registry_url="mcp://hf",
        active_registry_display="mcp-server hf@1.0",
        registries=(
            SkillRegistryEntry(
                key="mcp://hf",
                display_name="mcp-server hf@1.0",
                kind="mcp",
                active=True,
                skill_count=1,
            ),
        ),
        catalog_groups=(CatalogSkillGroup(key="mcp:hf", description="", entries=(mcp_entry,)),),
        catalog_loaded=True,
    )

    installed_names: list[str] = []

    async def _install_fn(
        entry: CatalogSkillEntry,
    ) -> tuple[bool, SkillCapabilityModel | None, str]:
        installed_names.append(entry.name)
        return True, model, ""

    sheet = SkillCapabilitySheet(
        model,
        initial_tab="available",
        install_skill_fn=_install_fn,
    )

    # Available tab: hints and detail pane clearly flag advanced / not recommended local copy
    from fast_agent.ui.sheet_hints import format_hints_plain

    frame_avail = sheet.frame()
    avail_hints = format_hints_plain(frame_avail.hints).lower()
    assert "advanced" in avail_hints
    assert "local copy" in avail_hints
    assert frame_avail.detail is not None
    detail_text = "\n".join(line.plain for line in frame_avail.detail.lines).lower()
    assert "advanced" in detail_text
    assert "not recommended" in detail_text
    assert "live without installing" in detail_text

    # Local-copy install still works when invoked
    step = sheet.handle(TextEvent("i"))
    assert step.effect is not None
    await step.effect()
    assert installed_names == ["hub-search"]
    assert "local copy" in (sheet.frame().status or "").lower()

    # Registries tab: MCP registry detail also flags local copy as advanced / not recommended
    sheet.handle(KeyEvent("right"))
    assert sheet.active_tab == "registries"
    frame_reg = sheet.frame()
    assert frame_reg.detail is not None
    reg_detail = "\n".join(line.plain for line in frame_reg.detail.lines).lower()
    assert "advanced" in reg_detail
    assert "not recommended" in reg_detail


def test_mcp_display_hint_explains_live_runtime_and_advanced_local_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buf = StringIO()
    test_console = Console(file=buf, force_terminal=False, color_system=None, width=160)
    monkeypatch.setattr(mcp_display, "_status_console", lambda: test_console)

    status = ServerStatus(server_name="docs", mcp_skills_enabled=True)
    mcp_display._render_mcp_skills_hint("docs", status, indent="  ")

    output = buf.getvalue()
    assert "Skills over MCP" in output
    assert "live at runtime" in output
    assert "/skills add --registry mcp:docs" in output
    assert "advanced" in output.lower()
    assert "not recommended" in output.lower()


def test_skills_add_mcp_install_result_flags_advanced_local_copy(tmp_path: Path) -> None:
    rendered = _format_install_result(
        "hub-search",
        tmp_path / "hub-search",
        mcp_integrity=True,
    ).plain
    assert "Installed skill: hub-search" in rendered
    assert "local copy" in rendered.lower()
    assert "advanced" in rendered.lower()
    assert "not recommended" in rendered.lower()
    assert "live" in rendered.lower()


def test_minimal_rollup_surfaces_variable_bound_ptc_skill_reads() -> None:
    cell_open = SandboxCellItem(
        item_id="sb-var-open",
        turn_id="turn-1",
        cell_number=1,
        code='p = "/home/user/.fast-agent/skills/claude-api/SKILL.md"\ntext = open(p).read()',
        state="completed",
    )
    cell_path = SandboxCellItem(
        item_id="sb-var-path",
        turn_id="turn-1",
        cell_number=2,
        code='p = Path("/home/user/.fast-agent/skills/hf-hub/SKILL.md")\ntext = p.read_text()',
        state="completed",
    )
    plain_open = _plain_lines(render_minimal_machinery_rollup([cell_open], cols=100, no_color=True))
    plain_path = _plain_lines(render_minimal_machinery_rollup([cell_path], cols=100, no_color=True))
    assert any("skill claude-api" in line for line in plain_open), plain_open
    assert any("skill hf-hub" in line for line in plain_path), plain_path


def test_skill_sheet_shows_live_mcp_skills_in_primary_tab(tmp_path: Path) -> None:
    from fast_agent.skills.mcp_registry import McpRegistrySkill, McpSkillRegistry
    from fast_agent.ui.skill_capabilities import build_skill_capability_model

    reg = McpSkillRegistry(
        server_name="docs",
        server_version="1.0.0",
        skills=[
            McpRegistrySkill(
                name="api-guide",
                description="API reference skill",
                uri="skill://docs/api-guide/SKILL.md",
                server_name="docs",
            )
        ],
    )
    model = build_skill_capability_model(
        mcp_registries=[reg],
        managed_directory_override=tmp_path / "skills",
        cwd=tmp_path,
    )
    mcp_groups = [g for g in model.installed_groups if g.kind == "mcp_registry"]
    assert len(mcp_groups) == 1
    assert mcp_groups[0].key == "mcp:docs"
    assert len(mcp_groups[0].entries) == 1
    assert mcp_groups[0].entries[0].is_live_mcp is True

    sheet = SkillCapabilitySheet(model=model)
    assert sheet.active_tab == "installed"
    frame = sheet.frame()
    row_labels = [r.label for r in frame.rows]
    assert "mcp:docs" in row_labels
    assert "api-guide" in row_labels
    api_row = next(r for r in frame.rows if r.label == "api-guide")
    assert api_row.badge == "live mcp"

    # Navigate to the live MCP skill and check its detail pane (no disk read / lazy notice)
    for _ in range(len(frame.rows)):
        cur_detail = sheet.frame().detail
        if cur_detail is not None and cur_detail.title == "api-guide":
            break
        sheet.handle(KeyEvent("down"))
    detail = sheet.frame().detail
    assert detail is not None
    detail_text = "\n".join(line.plain for line in detail.lines)
    assert "skill://docs/api-guide/SKILL.md" in detail_text
    assert "read_mcp_skill" in detail_text

    # Removing a live MCP skill explains it is live (not a local file)
    sheet.handle(TextEvent("x"))
    assert "live mcp skill" in (sheet.frame().status or "").lower()


@pytest.mark.asyncio
async def test_skill_sheet_pre_activation_fetch_and_post_activation_display(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from fast_agent.skills.mcp_registry import McpRegistrySkill, McpSkillRegistry
    from fast_agent.ui.skill_capabilities import build_skill_capability_model

    reg = McpSkillRegistry(
        server_name="docs",
        server_version="1.0.0",
        skills=[
            McpRegistrySkill(
                name="api-guide",
                description="API reference skill",
                uri="skill://docs/api-guide/SKILL.md",
                server_name="docs",
            )
        ],
    )

    # 1. Pre-activation: unfetched skill prompts user to press v to fetch & read
    model_pre = build_skill_capability_model(
        mcp_registries=[reg],
        managed_directory_override=tmp_path / "skills",
        cwd=tmp_path,
    )
    fetched_calls: list[tuple[str | None, str | None]] = []

    async def _fetch_fn(entry: Any) -> tuple[bool, str | None, str]:
        fetched_calls.append((entry.mcp_server, entry.remote_uri))
        return True, "# API Guide\n\nUse the REST endpoint.", "fetched api-guide SKILL.md"

    sheet_pre = SkillCapabilitySheet(model=model_pre, fetch_mcp_skill_fn=_fetch_fn)
    for _ in range(len(sheet_pre.frame().rows)):
        d = sheet_pre.frame().detail
        if d is not None and d.title == "api-guide":
            break
        sheet_pre.handle(KeyEvent("down"))

    from fast_agent.ui.sheet_hints import format_hints_plain

    assert "enter fetch & read" in format_hints_plain(sheet_pre.frame().hints)
    pre_detail = sheet_pre.frame().detail
    detail_pre = "\n".join(line.plain for line in (pre_detail.lines if pre_detail else ()))
    assert "press v to fetch" in detail_pre.lower()

    step = sheet_pre.handle(TextEvent("v"))
    assert step.effect is not None
    await step.effect()
    assert fetched_calls == [("docs", "skill://docs/api-guide/SKILL.md")]
    reader_frame = sheet_pre.frame()
    assert reader_frame.detail is not None
    reader_text = "\n".join(line.plain for line in reader_frame.detail.lines)
    assert "skill://docs/api-guide/SKILL.md" in reader_text
    assert "Use the REST endpoint." in reader_text

    # 2. Post-activation: cached SKILL.md is shown immediately in detail & reader (0 RPC)
    fake_runtime = SimpleNamespace(
        cached_skill_markdown=lambda srv, uri: (
            "---\nname: api-guide\ndescription: API reference skill\n---\n# Loaded Body\n\nAlready active!"
        ),
        is_skill_active=lambda srv, uri: True,
    )
    fake_agent = SimpleNamespace(aggregator=SimpleNamespace(mcp_skills=fake_runtime), config=None)
    model_post = build_skill_capability_model(
        agent_obj=fake_agent,
        mcp_registries=[reg],
        managed_directory_override=tmp_path / "skills",
        cwd=tmp_path,
    )
    sheet_post = SkillCapabilitySheet(model=model_post)
    for _ in range(len(sheet_post.frame().rows)):
        d = sheet_post.frame().detail
        if d is not None and d.title == "api-guide":
            break
        sheet_post.handle(KeyEvent("down"))
    post_detail = sheet_post.frame().detail
    detail_post = "\n".join(line.plain for line in (post_detail.lines if post_detail else ()))
    assert "Already active!" in detail_post
    assert "fetch & read" not in format_hints_plain(sheet_post.frame().hints)
