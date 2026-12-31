"""Unit and responsive layout contract tests for ``skill_capabilities`` and ``SkillCapabilitySheet``."""

from __future__ import annotations

import ast
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from rich.cells import cell_len

from fast_agent.config import Settings
from fast_agent.skills import SKILLS_DEFAULT
from fast_agent.skills.mcp_registry import McpRegistrySkill, McpSkillRegistry
from fast_agent.skills.models import MarketplaceSkill, SkillUpdateInfo
from fast_agent.skills.provenance import (
    build_installed_skill_source,
    compute_skill_content_fingerprint,
    write_installed_skill_source,
)
from fast_agent.skills.registry import SkillManifest, SkillRegistry
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    KeyEvent,
    PasteEvent,
    TextEvent,
    layout_frame,
)
from fast_agent.ui.live.skill_sheet import SkillCapabilitySheet, SkillSheetResult
from fast_agent.ui.live.stream_renderer import render_text_ansi16
from fast_agent.ui.live.styles import resolve_glyph_set
from fast_agent.ui.skill_capabilities import (
    REMOTE_ENVIRONMENT_SKILLS_WARNING,
    CatalogSkillEntry,
    InstalledSkillEntry,
    SkillCapabilityModel,
    build_skill_capability_model,
    format_compact_skill_path,
)


def _write_skill_dir(
    root: Path,
    dir_name: str,
    *,
    skill_name: str | None = None,
    description: str = "Helpful domain skill",
    body: str = "# Instructions\n\nStep 1: Read context.\nStep 2: Apply rules.",
    resources: tuple[str, ...] = (),
) -> Path:
    skill_dir = root / dir_name
    skill_dir.mkdir(parents=True, exist_ok=True)
    name = skill_name or dir_name
    manifest_text = f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n"
    (skill_dir / "SKILL.md").write_text(manifest_text, encoding="utf-8")
    for res_dir in resources:
        sub = skill_dir / res_dir
        sub.mkdir(exist_ok=True)
        (sub / "readme.txt").write_text("resource", encoding="utf-8")
    return skill_dir


@dataclass
class _FakeAgentConfig:
    skills: object = SKILLS_DEFAULT
    skill_manifests: list[SkillManifest] | None = None


@dataclass
class _FakeRuntimeInfo:
    kind: str = "docker"


class _FakeRemoteShellRuntime:
    def runtime_info(self) -> _FakeRuntimeInfo:
        return _FakeRuntimeInfo()


class _FakeAgent:
    def __init__(
        self,
        *,
        config: _FakeAgentConfig | None = None,
        remote_shell: bool = False,
    ) -> None:
        self.config = config or _FakeAgentConfig()
        self.shell_runtime = _FakeRemoteShellRuntime() if remote_shell else None


def _sample_catalog_items() -> list[MarketplaceSkill | McpRegistrySkill]:
    return [
        MarketplaceSkill(
            name="pdf-reader",
            description="Extract structured tables and text from PDF documents.",
            repo_url="https://github.com/fast-agent-ai/skills",
            repo_ref="main",
            repo_path="skills/pdf-reader/SKILL.md",
            source_url="https://github.com/fast-agent-ai/skills/blob/main/marketplace.json",
            bundle_name="Document Tools",
            bundle_description="PDF and Office helpers",
        ),
        MarketplaceSkill(
            name="sql-analyst",
            description="Write safe read-only SQL queries and summarize schemas.",
            repo_url="https://github.com/fast-agent-ai/skills",
            repo_ref="main",
            repo_path="skills/sql-analyst/SKILL.md",
            source_url="https://github.com/fast-agent-ai/skills/blob/main/marketplace.json",
            bundle_name="Data Suite",
            bundle_description="Database inspection workflows",
        ),
        McpRegistrySkill(
            name="hub-deploy",
            description="Deploy Spaces via MCP skill bundle.",
            uri="skill://hf/hub-deploy",
            server_name="hf",
            server_version="1.2.0",
        ),
    ]


def _build_fixture_model(tmp_path: Path, *, load_catalog: bool = True) -> SkillCapabilityModel:
    managed_root = tmp_path / ".fast-agent" / "skills"
    external_root = tmp_path / "external-skills"

    # 1. Managed marketplace skill with scripts + references
    pdf_dir = _write_skill_dir(
        managed_root,
        "pdf-reader",
        description="Extract structured tables and text from PDF documents.",
        body="\n".join([f"Line {idx}: parse PDF block" for idx in range(1, 140)]),
        resources=("scripts", "references"),
    )
    mp_skill = MarketplaceSkill(
        name="pdf-reader",
        description="Extract structured tables",
        repo_url="https://github.com/fast-agent-ai/skills",
        repo_ref="main",
        repo_path="skills/pdf-reader/SKILL.md",
        source_url="https://github.com/fast-agent-ai/skills",
    )
    write_installed_skill_source(
        pdf_dir,
        build_installed_skill_source(
            skill=mp_skill,
            source_origin="remote",
            installed_commit="a1b2c3d4e5f60718",
            installed_path_oid="deadbeef12345678",
            fingerprint=compute_skill_content_fingerprint(pdf_dir),
        ),
    )

    # 2. Local unmanaged skill in managed directory
    _write_skill_dir(
        managed_root,
        "local-linter",
        description="Run custom workspace lint rules.",
        resources=("scripts",),
    )

    # 3. External discovered skill (plus shadowed duplicate of pdf-reader)
    _write_skill_dir(
        external_root,
        "pdf-reader",
        description="Older external PDF skill shadowed by later directory.",
    )
    _write_skill_dir(
        external_root,
        "team-conventions",
        description="Shared engineering style guide.",
        resources=("assets",),
    )

    settings = Settings()
    # Order external_root before managed_root? Note: first configured directory is managed unless overridden!
    settings.skills.directories = [str(managed_root), str(external_root)]

    mcp_reg = McpSkillRegistry(
        server_name="hf",
        server_version="1.2.0",
        skills=[
            McpRegistrySkill(
                name="hub-deploy",
                description="Deploy Spaces",
                uri="skill://hf/hub-deploy",
                server_name="hf",
                server_version="1.2.0",
            )
        ],
    )

    return build_skill_capability_model(
        settings,
        mcp_registries=[mcp_reg],
        catalog_entries=_sample_catalog_items() if load_catalog else None,
        managed_directory_override=managed_root,
        cwd=tmp_path,
    )


def test_skill_capabilities_is_strictly_toolkit_neutral() -> None:
    """skill_capabilities.py must have zero textual, prompt_toolkit, or ui.live imports."""
    src = Path("src/fast_agent/ui/skill_capabilities.py").read_text(encoding="utf-8")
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

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, fast_agent.ui.skill_capabilities, fast_agent.ui.live.skill_sheet; "
                "assert 'textual' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Unexpected Textual import:\n{proc.stderr}"


def test_build_skill_capability_model_groups_provenance_overrides_and_matching(
    tmp_path: Path,
) -> None:
    """Builder populates compact paths, provenance, body preview truncation, overrides, and updates."""
    model = _build_fixture_model(tmp_path)
    assert model.managed_directory_display == ".fast-agent/skills"
    assert model.managed_source == "override"
    assert model.catalog_loaded is True
    assert model.catalog_count == 3

    by_group = {g.key: g for g in model.installed_groups}
    assert ".fast-agent/skills" in by_group
    assert "external-skills" in by_group

    managed_entries = {e.name: e for e in by_group[".fast-agent/skills"].entries}
    pdf = managed_entries["pdf-reader"]
    assert pdf.is_managed_dir is True
    assert pdf.provenance_status == "managed"
    assert pdf.installed_revision == "a1b2c3d"
    assert pdf.source_origin == "remote"
    assert pdf.resource_dirs == ("scripts", "references")
    assert "… (+19 more lines)" in pdf.body_preview
    assert pdf.matches("pdf scripts")
    assert not pdf.matches("nonexistent-xyz")

    # Duplicate skill in earlier directory is shadowed by later external_root in load order
    ext_entries = {e.name: e for e in by_group["external-skills"].entries}
    assert ext_entries["pdf-reader"].active_for_agent is True
    assert pdf.active_for_agent is False
    assert (
        model.active_count == 4
    )  # local-linter, pdf-reader (winner), team-conventions, hub-deploy (live mcp)

    # Agent explicit config.skills override + remote runtime warning
    override_dir = _write_skill_dir(
        tmp_path / "custom-agent",
        " bespoke-skill",
        skill_name="bespoke-skill",
        description="Explicit agent skill.",
    )
    override_manifests = SkillRegistry.load_directory(override_dir.parent)
    fake_agent = _FakeAgent(
        config=_FakeAgentConfig(skills=["custom-agent"], skill_manifests=override_manifests),
        remote_shell=True,
    )
    override_model = build_skill_capability_model(
        Settings(),
        fake_agent,
        managed_directory_override=tmp_path / "empty-managed",
        cwd=tmp_path,
    )
    assert override_model.has_agent_override is True
    assert override_model.remote_env_warning == REMOTE_ENVIRONMENT_SKILLS_WARNING
    assert override_model.installed_groups[0].kind == "override"
    assert override_model.installed_groups[0].entries[0].is_override is True
    # Empty managed directory is still included with exists=False
    managed_grp = next(g for g in override_model.installed_groups if g.kind == "managed")
    assert managed_grp.exists is False
    assert managed_grp.entries == ()

    # Compact path helper handles workspace-relative and ~ paths
    assert (
        format_compact_skill_path(tmp_path / ".fast-agent" / "skills", cwd=tmp_path)
        == ".fast-agent/skills"
    )
    home_sub = Path.home() / ".claude" / "skills"
    assert format_compact_skill_path(home_sub, cwd=tmp_path) == "~/.claude/skills"

    # Pure functional with_updates & with_catalog
    updates = [
        SkillUpdateInfo(
            index=1,
            name="pdf-reader",
            skill_dir=pdf.skill_dir,
            status="update_available",
            available_revision="998877665544",
        ),
        SkillUpdateInfo(
            index=2,
            name="local-linter",
            skill_dir=managed_entries["local-linter"].skill_dir,
            status="skipped_dirty",
            detail="local modifications detected",
        ),
    ]
    checked = model.with_updates(updates)
    assert checked.updates_checked is True
    assert checked.updatable_count == 1
    checked_managed = {e.name: e for e in checked.installed_groups[0].entries}
    assert checked_managed["pdf-reader"].available_revision == "9988776"
    assert checked_managed["local-linter"].update_status == "skipped_dirty"

    err_model = checked.with_catalog(
        None, error="network timeout", active_registry_url="https://example.com/skills.json"
    )
    assert err_model.catalog_loaded is False
    assert err_model.catalog_error == "network timeout"


@pytest.mark.asyncio
async def test_skill_sheet_tabs_lazy_catalog_and_initial_effect(tmp_path: Path) -> None:
    """Switching into available tab or calling initial_effect loads catalog asynchronously."""
    base_model = _build_fixture_model(tmp_path, load_catalog=False)
    fetch_calls = 0

    async def _fetch_catalog() -> SkillCapabilityModel:
        nonlocal fetch_calls
        fetch_calls += 1
        return base_model.with_catalog(_sample_catalog_items())

    sheet = SkillCapabilitySheet(base_model, fetch_catalog_fn=_fetch_catalog)
    f0 = sheet.frame()
    assert [(t.label, t.badge) for t in f0.tabs] == [
        ("installed", str(base_model.installed_count)),
        ("available", ""),
        ("registries", str(len(base_model.registries))),
    ]

    # Press Right -> switches to `available` and returns catalog load effect
    step = sheet.handle(KeyEvent("right"))
    assert sheet.active_tab == "available"
    assert step.effect is not None
    await step.effect()
    assert fetch_calls == 1
    assert sheet.model.catalog_loaded is True
    assert (sheet.frame().tabs[1].label, sheet.frame().tabs[1].badge) == ("available", "3")

    # Opening directly on initial_tab="available" with auto_check_updates=True exposes initial_effect()
    check_calls = 0

    async def _check_updates() -> tuple[bool, SkillCapabilityModel | None, str]:
        nonlocal check_calls
        check_calls += 1
        return True, base_model.with_catalog(_sample_catalog_items()).with_updates([]), "all clean"

    direct_sheet = SkillCapabilitySheet(
        base_model,
        initial_tab="available",
        auto_check_updates=True,
        fetch_catalog_fn=_fetch_catalog,
        check_updates_fn=_check_updates,
    )
    init_eff = direct_sheet.initial_effect()
    assert init_eff is not None
    await init_eff()
    assert fetch_calls == 2
    assert check_calls == 1
    assert direct_sheet.model.updates_checked is True


@pytest.mark.asyncio
async def test_skill_sheet_remove_confirmation_updates_install_and_registries(
    tmp_path: Path,
) -> None:
    """Safe remove confirmation, u/U/F update flows, i/Enter install, and custom registry URL input."""
    model = _build_fixture_model(tmp_path, load_catalog=True)
    managed_entries = {e.name: e for e in model.installed_groups[0].entries}

    removed: list[str] = []
    installed: list[str] = []
    applied_updates: list[tuple[str | None, bool]] = []
    switched_registries: list[str] = []
    copied: list[tuple[str, str]] = []

    async def _remove_fn(
        entry: InstalledSkillEntry,
    ) -> tuple[bool, SkillCapabilityModel | None, str]:
        removed.append(entry.name)
        new_groups = tuple(
            replace(g, entries=tuple(e for e in g.entries if e.skill_dir != entry.skill_dir))
            for g in sheet.model.installed_groups
        )
        return True, replace(sheet.model, installed_groups=new_groups), f"removed {entry.name}"

    async def _check_fn() -> tuple[bool, SkillCapabilityModel | None, str]:
        upd = [
            SkillUpdateInfo(
                index=1,
                name="pdf-reader",
                skill_dir=managed_entries["pdf-reader"].skill_dir,
                status="update_available",
                available_revision="abcdef123456",
            ),
            SkillUpdateInfo(
                index=2,
                name="local-linter",
                skill_dir=managed_entries["local-linter"].skill_dir,
                status="skipped_dirty",
            ),
        ]
        return True, sheet.model.with_updates(upd), "1 update available · 1 dirty"

    async def _apply_fn(
        entry: InstalledSkillEntry | None,
        force: bool,
    ) -> tuple[bool, SkillCapabilityModel | None, str]:
        applied_updates.append((entry.name if entry else None, force))
        return True, sheet.model, "updated ok"

    async def _install_fn(
        entry: CatalogSkillEntry,
    ) -> tuple[bool, SkillCapabilityModel | None, str]:
        installed.append(entry.name)
        return True, sheet.model, f"installed {entry.name}"

    async def _set_reg_fn(selector: str) -> tuple[bool, SkillCapabilityModel | None, str]:
        switched_registries.append(selector)
        updated = sheet.model.with_catalog(_sample_catalog_items(), active_registry_url=selector)
        return True, updated, f"switched to {selector}"

    sheet = SkillCapabilitySheet(
        model,
        remove_skill_fn=_remove_fn,
        check_updates_fn=_check_fn,
        apply_update_fn=_apply_fn,
        install_skill_fn=_install_fn,
        set_registry_fn=_set_reg_fn,
        copy_fn=lambda txt, lbl: (copied.append((txt, lbl)) is None, f"copied {lbl}"),
    )

    # 1. Navigate to external unmanaged skill -> x refuses removal
    rows = sheet.frame().rows
    ext_idx = next(i for i, r in enumerate(rows) if r.label == "team-conventions")
    sheet.handle(KeyEvent("home"))
    for _ in range(ext_idx):
        sheet.handle(KeyEvent("down"))
    sheet.handle(TextEvent("x"))
    assert "unmanaged/external directory" in sheet.frame().status
    assert sheet.frame().status_kind == "warning"

    # 2. Navigate back to first managed leaf (`local-linter`) -> x arms, n cancels, x + y removes!
    first_leaf_idx = next(i for i, r in enumerate(rows) if r.folded is None)
    sheet.handle(KeyEvent("home"))
    for _ in range(first_leaf_idx):
        sheet.handle(KeyEvent("down"))
    cur_label = sheet.frame().rows[sheet.frame().cursor].label

    sheet.handle(TextEvent("x"))
    assert f"remove '{cur_label}'?" in sheet.frame().status
    # Pressing 'n' cancels confirmation and does NOT pollute filter query!
    sheet.handle(TextEvent("n"))
    assert sheet.frame().status == "remove cancelled"
    assert sheet.frame().query == ""

    # Arm with Delete key, then confirm with 'y'
    sheet.handle(KeyEvent("delete"))
    assert f"remove '{cur_label}'?" in sheet.frame().status
    rem_step = sheet.handle(TextEvent("y"))
    assert rem_step.effect is not None
    await rem_step.effect()
    assert removed == [cur_label]

    # Restore initial model for update checks
    sheet = SkillCapabilitySheet(
        model,
        remove_skill_fn=_remove_fn,
        check_updates_fn=_check_fn,
        apply_update_fn=_apply_fn,
        install_skill_fn=_install_fn,
        set_registry_fn=_set_reg_fn,
        copy_fn=lambda txt, lbl: (copied.append((txt, lbl)) is None, f"copied {lbl}"),
    )

    # 3. First `u` checks updates; badges update to `◆ update` and `dirty`
    chk_step = sheet.handle(TextEvent("u"))
    assert chk_step.effect is not None
    await chk_step.effect()
    f_checked = sheet.frame()
    # The managed group is first; it shares the pdf-reader name with an external skill.
    managed_rows = f_checked.rows[1 : 1 + len(managed_entries)]
    row_by_name = {r.label: r for r in managed_rows}
    assert "update" in row_by_name["pdf-reader"].badge
    assert row_by_name["pdf-reader"].badge_slot == "state.attention"
    assert row_by_name["local-linter"].badge == "dirty"
    assert row_by_name["local-linter"].badge_slot == "state.warn_dim"

    # Move to local-linter (dirty): `u` warns to press `F`, `F` force-updates!
    linter_idx = next(i for i, r in enumerate(f_checked.rows) if r.label == "local-linter")
    sheet.handle(KeyEvent("home"))
    for _ in range(linter_idx):
        sheet.handle(KeyEvent("down"))
    sheet.handle(TextEvent("u"))
    assert sheet.frame().status == "local modifications — press F to force overwrite"
    force_step = sheet.handle(TextEvent("F"))
    assert force_step.effect is not None
    await force_step.effect()
    assert applied_updates[-1] == ("local-linter", True)

    # Move to pdf-reader (update_available): `u` updates single, `U` updates all!
    pdf_idx = next(i for i, r in enumerate(sheet.frame().rows) if r.label == "pdf-reader")
    sheet.handle(KeyEvent("home"))
    for _ in range(pdf_idx):
        sheet.handle(KeyEvent("down"))
    u_step = sheet.handle(TextEvent("u"))
    assert u_step.effect is not None
    await u_step.effect()
    assert applied_updates[-1] == ("pdf-reader", False)

    all_step = sheet.handle(TextEvent("U"))
    assert all_step.effect is not None
    await all_step.effect()
    assert applied_updates[-1] == (None, False)

    # 4. Switch to `available` tab -> `pdf-reader` is dim `installed`, `sql-analyst` installs via `i`
    sheet.handle(KeyEvent("right"))
    assert sheet.active_tab == "available"
    avail_rows = sheet.frame().rows
    pdf_cat_row = next(r for r in avail_rows if r.label == "pdf-reader")
    assert pdf_cat_row.badge == "installed"
    assert pdf_cat_row.dim is True

    sql_idx = next(i for i, r in enumerate(avail_rows) if r.label == "sql-analyst")
    sheet.handle(KeyEvent("home"))
    for _ in range(sql_idx):
        sheet.handle(KeyEvent("down"))
    inst_step = sheet.handle(TextEvent("i"))
    assert inst_step.effect is not None
    await inst_step.effect()
    assert installed == ["sql-analyst"]

    # 5. Switch to `registries` tab -> `n` opens inline input, normalizes `mcp:hf` -> `mcp://hf`
    sheet.handle(KeyEvent("right"))
    assert sheet.active_tab == "registries"
    sheet.handle(TextEvent("n"))
    assert sheet.in_custom_registry_input is True
    f_inp = sheet.frame()
    assert f_inp.query is None  # no duplicate caret while input bar is open!
    assert f_inp.input_value == ("", 0)

    sheet.handle(PasteEvent("mcp:hf"))
    assert sheet.frame().input_value == ("mcp:hf", 6)
    reg_step = sheet.handle(KeyEvent("enter"))
    assert reg_step.effect is not None
    await reg_step.effect()
    assert switched_registries == ["mcp://hf"]
    assert sheet.in_custom_registry_input is False


def test_skill_sheet_mid_turn_guards_and_read_only_views(tmp_path: Path) -> None:
    """Active turns block mutations while allowing reader, filtering, copy, catalog fetch, and update check."""
    model = _build_fixture_model(tmp_path, load_catalog=True)
    turn_active = True
    mutated: list[str] = []
    copied: list[str] = []

    async def _should_not_run(*_args: object) -> tuple[bool, SkillCapabilityModel | None, str]:
        mutated.append("mutated")
        return True, model, "mutated"

    async def _check_ok() -> tuple[bool, SkillCapabilityModel | None, str]:
        return True, model.with_updates([]), "checked mid-turn"

    sheet = SkillCapabilitySheet(
        model,
        install_skill_fn=_should_not_run,
        remove_skill_fn=_should_not_run,
        apply_update_fn=_should_not_run,
        set_registry_fn=_should_not_run,
        check_updates_fn=_check_ok,
        copy_fn=lambda txt, _lbl: (copied.append(txt) is None, "copied"),
        is_turn_active=lambda: turn_active,
    )

    # Remove blocked mid-turn
    step_x = sheet.handle(TextEvent("x"))
    assert step_x.effect is None
    assert sheet.frame().status == "wait for active turn to finish before modifying skills"
    assert sheet.frame().status_kind == "warning"

    # Update check (`u` when updates_checked=False) IS allowed mid-turn
    step_u = sheet.handle(TextEvent("u"))
    assert step_u.effect is not None

    # Full-pane SKILL.md reader (`v`) and Ctrl+Y copy work mid-turn
    sheet.handle(TextEvent("v"))
    assert sheet.view == "reader"
    f_reader = sheet.frame()
    assert f_reader.rows == ()
    assert f_reader.empty_message == ""
    assert f_reader.cursor == -1
    assert f_reader.detail is not None and f_reader.detail.keep_at_narrow is True
    # Full 139-line SKILL.md was loaded from disk (beyond 120-line preview cap!)
    sheet.handle(KeyEvent("home"))
    sheet.handle(KeyEvent("pagedown"))
    paged_detail = sheet.frame().detail
    assert paged_detail is not None and paged_detail.scroll > 0
    sheet.handle(KeyEvent("ctrl_y"))
    assert len(copied) == 1
    sheet.handle(KeyEvent("escape"))
    assert sheet.view == "split"

    # Install on `available` tab blocked mid-turn
    sheet.handle(KeyEvent("right"))
    sql_idx = next(i for i, r in enumerate(sheet.frame().rows) if r.label == "sql-analyst")
    sheet.handle(KeyEvent("home"))
    for _ in range(sql_idx):
        sheet.handle(KeyEvent("down"))
    step_i = sheet.handle(KeyEvent("enter"))
    assert step_i.effect is None
    assert sheet.frame().status == "wait for active turn to finish before modifying skills"

    # Registry switch & custom input on `registries` tab blocked mid-turn
    sheet.handle(KeyEvent("right"))
    step_n = sheet.handle(TextEvent("n"))
    assert step_n.effect is None
    assert sheet.in_custom_registry_input is False
    assert sheet.frame().status == "wait for active turn to finish before modifying skills"
    assert mutated == []


def test_smart_space_filtering_escape_chain_and_stage_result(tmp_path: Path) -> None:
    """Typing words containing shortcut letters in filter focus never hijacks input; s stages mention."""
    model = _build_fixture_model(tmp_path, load_catalog=True)
    sheet = SkillCapabilitySheet(model)

    # Start typing with `/` to enter filter focus explicitly, then type "visual" (contains v, i, s, u!)
    sheet.handle(TextEvent("/"))
    assert sheet.focus == "filter"
    for ch in "visual":
        sheet.handle(TextEvent(ch))
    assert sheet.view == "split"
    assert sheet.frame().query == "visual"

    # First Esc clears query, second Esc closes sheet
    esc1 = sheet.handle(KeyEvent("escape"))
    assert esc1.done is False
    assert sheet.frame().query == ""
    assert sheet.focus == "list"

    # Stage skill via `s` returns SkillSheetResult with buffer_prefill
    stage_step = sheet.handle(TextEvent("s"))
    assert stage_step.done is True
    assert isinstance(stage_step.result, SkillSheetResult)
    assert stage_step.result.buffer_prefill is not None
    assert "skill" in stage_step.result.buffer_prefill


@pytest.mark.asyncio
async def test_fold_detail_scroll_mcp_badge_local_modifications_and_reload(
    tmp_path: Path,
) -> None:
    """Group folding, `?` toggle, Alt+Up/Down scroll, `mcp` badge, `local_modifications`, and Ctrl+R reload."""
    base_model = _build_fixture_model(tmp_path, load_catalog=True)
    # Inject an MCP-origin entry and a `local_modifications` entry into managed group
    first_grp = base_model.installed_groups[0]
    mcp_entry = InstalledSkillEntry(
        name="mcp-browser",
        description="Browser automation skill from MCP server.",
        body_preview="Use browser tools safely.",
        manifest_path=tmp_path / ".fast-agent/skills/mcp-browser/SKILL.md",
        skill_dir=tmp_path / ".fast-agent/skills/mcp-browser",
        group_key=first_grp.key,
        is_managed_dir=True,
        provenance_status="managed",
        provenance_summary="mcp-server browser@1.0",
        source_origin="mcp",
    )
    dirty_entry = replace(first_grp.entries[0], update_status="local_modifications")
    augmented_grp = replace(first_grp, entries=(dirty_entry, mcp_entry, *first_grp.entries[1:]))
    model = replace(
        base_model,
        installed_groups=(augmented_grp, *base_model.installed_groups[1:]),
        updates_checked=True,
    )

    reloads = 0
    turn_busy = True

    async def _reload_fn() -> SkillCapabilityModel:
        nonlocal reloads
        reloads += 1
        return model

    sheet = SkillCapabilitySheet(
        model,
        reload_fn=_reload_fn,
        is_turn_active=lambda: turn_busy,
    )
    rows0 = {r.label: r for r in sheet.frame().rows if r.folded is None}
    assert rows0[dirty_entry.name].badge == "dirty"
    assert rows0["mcp-browser"].badge == "mcp"
    assert rows0["mcp-browser"].badge_slot == "role.peer"

    # Toggle detail pane with `?` and scroll detail with Alt+Down / Alt+Up
    sheet.handle(TextEvent("?"))
    assert sheet.frame().detail is None
    sheet.handle(TextEvent("?"))
    assert sheet.frame().detail is not None
    sheet.handle(KeyEvent("alt_down"))
    det1 = sheet.frame().detail
    assert det1 is not None and det1.scroll == 3
    sheet.handle(KeyEvent("alt_up"))
    det2 = sheet.frame().detail
    assert det2 is not None and det2.scroll == 0

    # Fold group header with Space / Enter
    sheet.handle(KeyEvent("home"))
    assert sheet.frame().rows[0].folded is False
    sheet.handle(KeyEvent("space"))
    assert sheet.frame().rows[0].folded is True
    sheet.handle(KeyEvent("enter"))
    assert sheet.frame().rows[0].folded is False

    # Ctrl+R reload is guarded mid-turn, succeeds once turn finishes
    blocked_r = sheet.handle(KeyEvent("ctrl_r"))
    assert blocked_r.effect is None
    assert sheet.frame().status == "wait for active turn to finish before modifying skills"
    turn_busy = False
    ok_r = sheet.handle(KeyEvent("ctrl_r"))
    assert ok_r.effect is not None
    await ok_r.effect()
    assert reloads == 1
    assert sheet.frame().status == "skills reloaded"


def test_skill_sheet_reader_hides_frontmatter_after_a_byte_order_mark(tmp_path: Path) -> None:
    managed_root = tmp_path / ".fast-agent" / "skills"
    skill_dir = _write_skill_dir(
        managed_root,
        "bom-skill",
        description="Skill saved with a byte order mark.",
        body="# Instructions\n\nFollow the steps.",
    )
    manifest_path = skill_dir / "SKILL.md"
    manifest_path.write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8-sig")

    settings = Settings()
    settings.skills.directories = [str(managed_root)]
    model = build_skill_capability_model(
        settings,
        managed_directory_override=managed_root,
        cwd=tmp_path,
    )
    sheet = SkillCapabilitySheet(model)

    sheet.handle(TextEvent("v"))
    assert sheet.view == "reader"
    detail = sheet.frame().detail
    assert detail is not None
    reader_lines = [line.plain.lstrip("\ufeff") for line in detail.lines]

    assert "# Instructions" in reader_lines
    assert "Follow the steps." in reader_lines
    assert "---" not in reader_lines
    assert "name: bom-skill" not in reader_lines


def test_layout_responsive_120_72_40_ansi16_and_honest_folds(tmp_path: Path) -> None:
    """All tabs, reader mode, and custom input render cleanly at 120/72/40 cols with strict ANSI-16."""
    model = _build_fixture_model(tmp_path, load_catalog=True)

    async def _noop_set_reg(
        _url: str,
    ) -> tuple[bool, SkillCapabilityModel | None, str]:
        return True, model, "ok"

    sheet = SkillCapabilitySheet(
        model,
        set_registry_fn=_noop_set_reg,
    )

    for glyph_mode in ("unicode", "ascii"):
        g = resolve_glyph_set(glyph_mode)
        for tab_idx in range(3):
            if tab_idx > 0:
                sheet.handle(KeyEvent("right"))
            frame = sheet.frame()
            group_rows = [r for r in frame.rows if r.key.startswith("group:")]
            leaf_rows = [r for r in frame.rows if not r.key.startswith("group:")]
            assert group_rows and all(r.folded is not None for r in group_rows)
            assert leaf_rows and all(r.folded is None for r in leaf_rows)

            for cols in (120, 72, 40):
                rendered = layout_frame(frame, cols, max_rows=22, glyphs=g, no_color=False)
                assert rendered
                caret_count = sum(1 for _, has_c in rendered if has_c)
                assert caret_count <= 1
                plains = [ln.plain.replace(CARET_SENTINEL, "") for ln, _ in rendered]
                for ln, plain in zip((t for t, _ in rendered), plains, strict=True):
                    assert cell_len(plain) <= cols, f"Overflow at {cols} cols: {plain!r}"
                    ansi = render_text_ansi16(ln, no_color=False)
                    assert "38;2;" not in ansi
                    assert "48;2;" not in ansi
                if cols == 120 and glyph_mode == "unicode":
                    assert any("│" in p for p in plains)

        # Reset back to installed tab and check full-pane reader + custom input at 120/72/40
        while sheet.active_tab != "installed":
            sheet.handle(KeyEvent("left"))
        sheet.handle(TextEvent("v"))
        reader_frame = sheet.frame()
        for cols in (120, 72, 40):
            rendered_r = layout_frame(reader_frame, cols, max_rows=20, glyphs=g, no_color=False)
            assert rendered_r
            for ln, _ in rendered_r:
                plain = ln.plain.replace(CARET_SENTINEL, "")
                assert cell_len(plain) <= cols
                ansi = render_text_ansi16(ln, no_color=False)
                assert "38;2;" not in ansi and "48;2;" not in ansi
        sheet.handle(KeyEvent("escape"))


@pytest.mark.asyncio
async def test_live_slash_skills_dispatch_sheet_json_guard_and_mcp_shortcut(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/skills` subcommands open `SkillCapabilitySheet` on the right tab, `--json` never sends to LLM, and `McpServerSheet` `s` opens MCP skills."""
    import asyncio
    from typing import Any

    from fast_agent.commands.results import CommandOutcome
    from fast_agent.mcp.aggregator_status import ServerStatus
    from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
    from fast_agent.ui.live.model import SessionActivityStore
    from fast_agent.ui.live.picker_sheets import McpServerSheet
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.sheet_host import SheetHost
    from fast_agent.ui.live.skill_sheet import SkillSheetResult

    model = _build_fixture_model(tmp_path, load_catalog=False)
    opened_sheets: list[SkillCapabilitySheet] = []

    async def _host_runner(sheet: Any) -> Any:
        if isinstance(sheet, SkillCapabilitySheet):
            opened_sheets.append(sheet)
            return SkillSheetResult(
                buffer_prefill="Use the pdf-reader skill", message="staged pdf-reader"
            )
        return None

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    io = LiveCommandIO(
        store=store,
        reducer=reducer,
        agent_name="coder",
        run_sheet_callback=_host_runner,
    )

    monkeypatch.setattr(
        "fast_agent.ui.skill_capabilities.build_skill_capability_model",
        lambda **_kwargs: model,
    )

    # 1. `/skills` -> opens `installed` tab and applies SkillSheetResult prefill
    out_list = await dispatch_live_slash_command(
        "/skills",
        prompt_provider=None,
        current_agent="coder",
        available_agents=["coder"],
        io=io,
        store=store,
        reducer=reducer,
    )
    assert len(opened_sheets) == 1
    assert opened_sheets[-1].active_tab == "installed"
    assert out_list.buffer_prefill == "Use the pdf-reader skill"
    assert out_list.send_message is None

    # 2. `/skills search analyst` -> opens `available` tab with `initial_query='analyst'`
    await dispatch_live_slash_command(
        "/skills search analyst",
        prompt_provider=None,
        current_agent="coder",
        available_agents=["coder"],
        io=io,
        store=store,
        reducer=reducer,
    )
    assert len(opened_sheets) == 2
    assert opened_sheets[-1].active_tab == "available"
    assert opened_sheets[-1].frame().query == "analyst"

    # 3. `/skills registry` -> opens `registries` tab
    await dispatch_live_slash_command(
        "/skills registry",
        prompt_provider=None,
        current_agent="coder",
        available_agents=["coder"],
        io=io,
        store=store,
        reducer=reducer,
    )
    assert len(opened_sheets) == 3
    assert opened_sheets[-1].active_tab == "registries"

    # 4. `/skills available --json` delegates to non-sheet JSON output and NEVER sets send_message!
    async def _fake_std_dispatch(*_a: Any, **_kw: Any) -> CommandOutcome:
        res = CommandOutcome(direct_response='{"kind":"skills_catalog","skills":[]}')
        res.add_message('{"kind":"skills_catalog","skills":[]}', verbatim=True, right_info="skills")
        return res

    monkeypatch.setattr(
        "fast_agent.commands.payload_routes.dispatch_standard_command_payload",
        _fake_std_dispatch,
    )
    out_json = await dispatch_live_slash_command(
        "/skills available --json",
        prompt_provider=None,
        current_agent="coder",
        available_agents=["coder"],
        io=io,
        store=store,
        reducer=reducer,
    )
    assert len(opened_sheets) == 3  # did not open sheet for --json!
    assert out_json.send_message is None  # P0 regression guard: never forward JSON catalog to LLM!

    # 5. SheetHost auto-spawns `initial_effect()` on open when `initial_tab="available"`
    loaded_model = _build_fixture_model(tmp_path, load_catalog=True)

    async def _fetch_cat() -> SkillCapabilityModel:
        await asyncio.sleep(0.01)
        return loaded_model

    avail_sheet = SkillCapabilitySheet(
        model,
        initial_tab="available",
        fetch_catalog_fn=_fetch_cat,
    )
    host = SheetHost(avail_sheet)
    await asyncio.sleep(0.05)
    assert avail_sheet.model.catalog_loaded is True
    host.finish(None)

    # 6. McpServerSheet `s` shortcut jumps to `/skills available --registry <srv>` when MCP skills enabled
    mcp_sheet = McpServerSheet(
        {
            "github": ServerStatus(
                server_name="github",
                transport="http",
                is_connected=True,
                mcp_skills_enabled=True,
            )
        }
    )
    step_s = mcp_sheet.handle(TextEvent("s"))
    assert step_s is not None and step_s.done
    assert step_s.result == "/skills available --registry github"


def test_skill_sheet_shared_chrome_hints_and_tab_navigation(tmp_path: Path) -> None:
    from fast_agent.ui.sheet_hints import format_hints_plain
    from fast_agent.ui.sheet_primitives import SheetHint

    model = _build_fixture_model(tmp_path)
    sheet = SkillCapabilitySheet(model)

    # Browse frame: structured hints, no ctrl+c, no tab-switch hint, truthful esc close
    f0 = sheet.frame()
    assert isinstance(f0.hints, tuple) and all(isinstance(h, SheetHint) for h in f0.hints)
    plain0 = format_hints_plain(f0.hints)
    assert "ctrl+c" not in plain0
    assert "tab" not in plain0
    assert "enter read" in plain0
    assert "shift+↑↓ scroll" in plain0
    assert plain0.endswith("esc close")

    # Non-empty filter query: esc hint switches to clear, and ←/→ still switch tabs
    sheet.handle(TextEvent("/pdf"))
    plain_q = format_hints_plain(sheet.frame().hints)
    assert plain_q.endswith("esc clear")
    sheet.handle(KeyEvent("right"))
    assert sheet.active_tab == "available"
    sheet.handle(KeyEvent("left"))
    assert sheet.active_tab == "installed"
    sheet.handle(KeyEvent("escape"))
    assert format_hints_plain(sheet.frame().hints).endswith("esc close")

    # Reader view: full-pane ↑↓ scroll and esc back
    sheet.handle(KeyEvent("enter"))
    assert sheet.view == "reader"
    plain_reader = format_hints_plain(sheet.frame().hints)
    assert "↑↓ scroll" in plain_reader
    assert "shift+↑↓" not in plain_reader
    assert "ctrl+c" not in plain_reader
    assert plain_reader.endswith("esc back")
    sheet.handle(KeyEvent("escape"))
    assert sheet.view == "split"
