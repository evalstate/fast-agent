"""Phase 4 Track A contract tests: unified step grammar, diff cards, JSON previews,
subagent cards, compaction whispers, footer chips, and alert-only status bar chrome.
"""

from __future__ import annotations

import io
import time
from typing import TYPE_CHECKING

import pytest
from rich.console import Console
from rich.style import Style

from fast_agent.ui.live.model import (
    AssistantProseItem,
    CompactionDelta,
    LifecycleNoticeItem,
    ReasoningItem,
    SandboxCellItem,
    SandboxChildCall,
    SessionActivityStore,
    SubagentGroupItem,
    SubagentRow,
    ToolResultSummary,
    ToolRowItem,
    TranscriptItem,
    TurnRecord,
    UserPromptItem,
    WorldStateSnapshot,
)
from fast_agent.ui.live.renderers import (
    render_compaction_notice_lines,
    render_footer_chips_line,
    render_inspector_lines,
    render_item_parts,
    render_minimal_machinery_rollup,
    render_status_bar,
    render_step_rows,
    render_subagent_group_parts,
    render_tool_diff_parts,
    tool_row_body_text,
)
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer, strip_ansi
from fast_agent.ui.live.styles import ASCII_GLYPHS, UNICODE_GLYPHS
from fast_agent.ui.live.widgets import (
    ChromeStatic,
    MinimalRollupWidget,
    PayloadStatic,
    ReasoningWidget,
    SandboxCellWidget,
    SubagentGroupWidget,
    ToolRowWidget,
    TranscriptTurnContainer,
    build_item_widget,
    create_transcript_widget,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.tool_previews import FileEditPreview

if TYPE_CHECKING:
    from rich.text import Text


def _has_reverse_span(text: Text) -> bool:
    base = text.style
    if isinstance(base, Style) and base.reverse:
        return True
    if isinstance(base, str) and "reverse" in base:
        return True
    for span in text.spans:
        st = span.style
        if isinstance(st, Style) and st.reverse:
            return True
        if isinstance(st, str) and "reverse" in st:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Unified Step Grammar: semantic equivalence & zero reverse-video spans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("no_color", [False, True])
def test_minimal_rollup_dims_success_icons_not_live_or_failed_icons(no_color: bool) -> None:
    done = ToolRowItem(item_id="1", turn_id="t", tool_name="lookup", state="completed")
    failed = ToolRowItem(item_id="2", turn_id="t", tool_name="lookup", state="failed")
    live = ToolRowItem(item_id="3", turn_id="t", tool_name="lookup", state="running")
    rows = render_minimal_machinery_rollup(
        [done, failed, live], cols=80, glyphs=UNICODE_GLYPHS, no_color=no_color, interactive=True
    )
    console = Console()
    # Column 0 is the group disclosure handle, not the step status.
    success, failure, running = rows
    assert success.plain[1] == UNICODE_GLYPHS.done
    assert success.get_style_at_offset(console, 1).dim
    assert failure.plain[1] == UNICODE_GLYPHS.fail
    assert not failure.get_style_at_offset(console, 1).dim
    assert running.plain[1] in UNICODE_GLYPHS.spinner_frames
    assert not running.get_style_at_offset(console, 1).dim


def test_render_step_rows_semantic_equivalence_and_zero_reverse_spans() -> None:
    sbx_shell = SandboxCellItem(
        item_id="sbx-shell",
        turn_id="t1",
        cell_number=1,
        code=(
            'shell(command="uv run ruff check src/fast_agent/ui/live")\n'
            'shell(command="uv run ty check src/fast_agent/ui/live")\n'
        ),
        state="completed",
        duration_s=12.4,
        calls=[
            SandboxChildCall(
                call_id="c1",
                tool_name="shell",
                verb="run",
                args={"command": "uv run ruff check src/fast_agent/ui/live"},
                state="completed",
                duration_s=5.1,
            ),
            SandboxChildCall(
                call_id="c2",
                tool_name="shell",
                verb="run",
                args={"command": "uv run ty check src/fast_agent/ui/live"},
                state="completed",
                duration_s=7.3,
            ),
        ],
    )
    sbx_read_hc = SandboxCellItem(
        item_id="sbx-hc",
        turn_id="t1",
        cell_number=2,
        code='print(slice_file("p2-frames.txt", 1, 40))\nshell(command="hc kill t27n && hc rm t27n")\n',
        state="completed",
        duration_s=4.2,
        calls=[
            SandboxChildCall(
                call_id="c3",
                tool_name="shell",
                verb="run",
                args={"command": "hc kill t27n && hc rm t27n"},
                state="completed",
                duration_s=0.4,
            )
        ],
    )
    sbx_failed = SandboxCellItem(
        item_id="sbx-fail",
        turn_id="t1",
        cell_number=3,
        code="1 / 0",
        state="failed",
        duration_s=0.2,
        error_headline="ZeroDivisionError: division by zero",
    )
    sbx_cancelled = SandboxCellItem(
        item_id="sbx-cancel",
        turn_id="t1",
        cell_number=4,
        code="import time",
        state="cancelled",
    )
    tool_edit = ToolRowItem(
        item_id="tool-edit",
        turn_id="t1",
        tool_name="edit_file",
        verb="edit",
        subject="src/fast_agent/ui/live/renderers.py",
        state="completed",
        duration_s=0.4,
        file_edit=FileEditPreview(
            kind="edit",
            paths=("src/fast_agent/ui/live/renderers.py",),
            added_lines=14,
            removed_lines=3,
            hunk_count=1,
            diff_lines=("@@ -1,3 +1,14 @@", "-old", "+new"),
            summary="+14 -3",
        ),
    )
    tool_read = ToolRowItem(
        item_id="tool-read",
        turn_id="t1",
        tool_name="read_text_file",
        verb="read",
        subject="src/fast_agent/ui/live/model.py",
        state="completed",
    )
    tool_cancelled = ToolRowItem(
        item_id="tool-cancel",
        turn_id="t1",
        tool_name="shell",
        verb="run",
        subject="sleep 60",
        state="cancelled",
    )
    thought_done = ReasoningItem(
        item_id="th-1",
        turn_id="t1",
        text="Inspecting the diff carefully.",
        summary_line="**Checking p2 frames**",
        streaming=False,
        duration_s=4.7,
    )
    thought_empty = ReasoningItem(
        item_id="th-empty",
        turn_id="t1",
        text="",
        summary_line="Quick check",
        streaming=False,
        duration_s=1.2,
    )

    # Non-reasoning machinery items MUST satisfy exact semantic equivalence
    machinery_items: list[SandboxCellItem | ToolRowItem] = [
        sbx_shell,
        sbx_read_hc,
        sbx_failed,
        sbx_cancelled,
        tool_edit,
        tool_read,
        tool_cancelled,
    ]
    for it in machinery_items:
        non_inter = render_step_rows(
            it, cols=110, interactive=False, glyphs=UNICODE_GLYPHS, no_color=False
        )
        rollup = render_minimal_machinery_rollup(
            [it], cols=110, glyphs=UNICODE_GLYPHS, no_color=False, cmd_max=48
        )
        assert [r.plain for r in non_inter] == [r.plain for r in rollup]
        for row in non_inter:
            assert not _has_reverse_span(row)

        inter = render_step_rows(
            it,
            cols=110,
            depth=1,
            interactive=True,
            focused=True,
            glyphs=UNICODE_GLYPHS,
            no_color=False,
        )
        for row in inter:
            assert not _has_reverse_span(row)

    # Specific semantic phrase checks
    shell_row0 = render_step_rows(sbx_shell, cols=120, interactive=True, no_color=False)[0]
    assert "ran 2 commands (uv run ruff" in shell_row0.plain
    assert not _has_reverse_span(shell_row0)

    # Thought step strips ** and omits chevron when body is empty (honest chevron)
    th_rows = render_step_rows(thought_done, cols=100, interactive=True, no_color=False)
    assert "∴ thought 4.7s · Checking p2 frames" in th_rows[0].plain
    assert "**" not in th_rows[0].plain
    assert "▸" in th_rows[0].plain
    assert not _has_reverse_span(th_rows[0])

    th_empty_rows = render_step_rows(thought_empty, cols=100, interactive=True, no_color=False)
    assert "▸" not in th_empty_rows[0].plain
    assert "▾" not in th_empty_rows[0].plain


# ---------------------------------------------------------------------------
# 2. Workbench Pilot: 11-step minimal rollup expand -> open -> collapse -> re-expand
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workbench_minimal_rollup_11_steps_expand_open_collapse_regression() -> None:
    store = SessionActivityStore()
    store.world.agent_name = "agent"
    store.world.model = "claude-sonnet-4-5"

    items: list[TranscriptItem] = [UserPromptItem(item_id="u1", turn_id="t1", text="verify build")]
    for idx in range(5):
        items.append(
            ReasoningItem(
                item_id=f"th-{idx}",
                turn_id="t1",
                text=f"Detailed thought {idx} about step {idx}.",
                summary_line=f"Step {idx} reasoning",
                streaming=False,
                duration_s=2.0 + idx,
            )
        )
        items.append(
            SandboxCellItem(
                item_id=f"sbx-{idx}",
                turn_id="t1",
                cell_number=idx + 1,
                code=f'print("hello {idx}")\n',
                state="completed",
                duration_s=1.5 + idx,
                stdout_text=f"hello {idx}\n",
                stdout_line_count=1,
            )
        )
    # 11th machinery item: a tool edit
    items.append(
        ToolRowItem(
            item_id="tool-10",
            turn_id="t1",
            tool_name="edit_file",
            verb="edit",
            subject="p2-commit-msg.txt",
            state="completed",
            duration_s=0.3,
            result_text="ok",
        )
    )
    items.append(
        AssistantProseItem(item_id="a1", turn_id="t1", markdown_text="All done.", finalized=True)
    )

    store.turns = [
        TurnRecord(
            turn_id="t1",
            turn_number=1,
            agent_name="agent",
            ended_at=1.0,
            items=items,
        )
    ]

    app = WorkbenchApp(store=store, default_agent="agent", available_agents=["agent"])
    app.disclosure = "minimal"
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        turn_c = app.query_one(TranscriptTurnContainer)
        rollups = list(turn_c.query(MinimalRollupWidget))
        assert len(rollups) == 1
        rw = rollups[0]
        assert rw.expanded is False

        # Expand the 11-step rollup -> tight 0-margin semantic rows, all nested, none open
        rw.toggle_expanded()
        await pilot.pause()
        assert rw.expanded is True

        sbx_widgets = list(turn_c.query(SandboxCellWidget))
        th_widgets = list(turn_c.query(ReasoningWidget))
        tool_widgets = list(turn_c.query(ToolRowWidget))
        assert len(sbx_widgets) == 5
        assert len(th_widgets) == 5
        assert len(tool_widgets) == 1
        for w in (*sbx_widgets, *th_widgets, *tool_widgets):
            assert w.display is True
            assert w.has_class("-step-nested")
            assert not w.has_class("-open")
            assert w.styles.margin.top == 0

        # Open ONE sandbox step -> only that widget gains -open and shows #sbx-code
        target_sbx = sbx_widgets[2]
        target_sbx.toggle_expanded()
        await pilot.pause()
        assert target_sbx.has_class("-open")
        assert target_sbx.query_one("#sbx-code", PayloadStatic).display is True
        for other in sbx_widgets:
            if other is not target_sbx:
                assert not other.has_class("-open")
                assert other.query_one("#sbx-code", PayloadStatic).display is False
                assert other.query_one("#sbx-seal", ChromeStatic).display is False

        # Collapse the group -> regression: must reset open child so rollup NEVER splits!
        rw.toggle_expanded()
        await pilot.pause()
        rollups_after = list(turn_c.query(MinimalRollupWidget))
        assert len(rollups_after) == 1
        assert rollups_after[0].expanded is False
        assert target_sbx.item.expanded is False
        assert target_sbx.display is False

        # Re-expand -> all 11 children are closed and nested under the single rollup
        rollups_after[0].toggle_expanded()
        await pilot.pause()
        assert len(list(turn_c.query(MinimalRollupWidget))) == 1
        for w in (*sbx_widgets, *th_widgets, *tool_widgets):
            assert not w.has_class("-open")
            assert w.has_class("-step-nested")


@pytest.mark.asyncio
async def test_nested_sandbox_command_summaries_stay_one_line_when_resized() -> None:
    cell = SandboxCellItem(
        item_id="sbx",
        turn_id="t1",
        cell_number=1,
        state="completed",
        calls=[
            SandboxChildCall(
                call_id=name,
                tool_name="shell",
                verb="run",
                state="completed",
                subject=f"{name} " + "a long path " * 20,
            )
            for name in ("cat", "rg")
        ],
    )
    store = SessionActivityStore()
    store.turns = [TurnRecord(turn_id="t1", turn_number=1, agent_name="agent", items=[cell])]
    app = WorkbenchApp(store=store)
    app.disclosure = "minimal"
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.query_one(MinimalRollupWidget).toggle_expanded()
        await pilot.pause()
        sandbox = app.query_one(SandboxCellWidget)
        sandbox.toggle_expanded()
        calls = sandbox.query_one("#sbx-calls", ChromeStatic)
        for width in (100, 56):
            await pilot.resize_terminal(width, 30)
            await pilot.pause()
            assert calls.size.height == 2
            for i, name in enumerate(("cat", "rg")):
                line = calls.render_line(i).text.rstrip()
                assert name in line
                assert line.endswith("…")


# ---------------------------------------------------------------------------
# 3. Stream calm: no blank separator between consecutive closed steps; col-0 payloads
# ---------------------------------------------------------------------------


def test_stream_calm_consecutive_closed_steps_no_blank_and_col0_payloads() -> None:
    store = SessionActivityStore()
    store.world.agent_name = "agent"
    store.world.model = "claude-sonnet-4-5"

    th = ReasoningItem(
        item_id="th-1",
        turn_id="t1",
        text="Thinking through the edit.",
        summary_line="Plan edit",
        streaming=False,
        duration_s=2.4,
    )
    tool_closed = ToolRowItem(
        item_id="tool-1",
        turn_id="t1",
        tool_name="read_text_file",
        verb="read",
        subject="src/app.py",
        state="completed",
        duration_s=0.1,
    )
    sbx_open = SandboxCellItem(
        item_id="sbx-1",
        turn_id="t1",
        cell_number=1,
        code="x = 42\nprint(x)\n",
        state="completed",
        duration_s=0.2,
        stdout_text="42\n",
        stdout_line_count=1,
    )
    tool_diff = ToolRowItem(
        item_id="tool-diff",
        turn_id="t1",
        tool_name="edit_file",
        verb="edit",
        subject="src/app.py",
        state="completed",
        duration_s=0.1,
        file_edit=FileEditPreview(
            kind="edit",
            paths=("src/app.py",),
            added_lines=1,
            removed_lines=1,
            hunk_count=1,
            diff_lines=("@@ -1,1 +1,1 @@", "-old_val = 1", "+new_val = 2"),
            summary="+1 -1",
        ),
    )

    store.turns = [
        TurnRecord(
            turn_id="t1",
            turn_number=1,
            agent_name="agent",
            ended_at=1.0,
            items=[th, tool_closed, sbx_open, tool_diff],
        )
    ]

    buf = io.StringIO()
    renderer = PrimaryStreamRenderer(buf, cols=100, rows=30, disclosure="calm", no_color=True)
    to_commit, _active, _tm, _fm = renderer._collect_commits_and_active(store)
    plain_lines = [strip_ansi(ln) for ln in to_commit]

    # Thought and closed tool row are consecutive with NO blank line between them
    idx_th = next(i for i, ln in enumerate(plain_lines) if "thought 2.4s" in ln)
    idx_read = next(i for i, ln in enumerate(plain_lines) if "read app.py" in ln)
    assert idx_read == idx_th + 1

    # Sandbox code payload starts at column 0; ToolRowItem diff body is indented 3 cols!
    assert "x = 42" in plain_lines
    assert "   -old_val = 1" in plain_lines
    assert "   +new_val = 2" in plain_lines


# ---------------------------------------------------------------------------
# 4. Inline Diff Cards & ToolResultSummary header shedding
# ---------------------------------------------------------------------------


def test_tool_diff_card_calm_detail_anchor_and_patch_artifact() -> None:
    diff_lines = tuple(
        ["@@ -10,2 +10,20 @@", "-removed_line = 0"] + [f"+added_line_{i} = {i}" for i in range(18)]
    )
    item = ToolRowItem(
        item_id="edit-1",
        turn_id="t1",
        tool_name="edit_file",
        verb="edit",
        subject="src/fast_agent/ui/live/runner.py",
        state="completed",
        duration_s=0.3,
        file_edit=FileEditPreview(
            kind="edit",
            paths=("src/fast_agent/ui/live/runner.py",),
            added_lines=18,
            removed_lines=1,
            hunk_count=1,
            diff_lines=diff_lines,
            summary="+18 -1",
            truncated_lines=5,
        ),
    )

    # Calm mode, NO anchor_line: header has +18 −1, body <=12 lines at col 0, truncation footer, patch artifact
    parts_calm = render_item_parts(
        item, cols=100, detail="calm", glyphs=UNICODE_GLYPHS, no_color=True
    )
    hdr_plain = parts_calm[0].text.plain
    assert "edited runner.py" in hdr_plain
    assert "+18" in hdr_plain and "−1" in hdr_plain

    payload_parts = [p for p in parts_calm if p.kind == "payload"]
    assert len(payload_parts) == 1
    body_lines = payload_parts[0].text.plain.splitlines()
    assert len(body_lines) == 12
    assert body_lines[0].startswith("   @@")
    assert "│" not in payload_parts[0].text.plain
    assert payload_parts[0].copy_artifact is not None
    assert payload_parts[0].copy_artifact.kind == "patch"
    assert payload_parts[0].copy_artifact.content == "\n".join(diff_lines)
    assert any("more lines" in p.text.plain and "expand" in p.text.plain for p in parts_calm)

    # With anchor_line set and real hunk header @@ -10,2 +10,20 @@: starts at hunk line 10!
    item.anchor_line = 146
    parts_anchor = render_item_parts(
        item, cols=100, detail="calm", glyphs=UNICODE_GLYPHS, no_color=True
    )
    anchor_body = [p for p in parts_anchor if p.kind == "payload"][0].text.plain
    assert " 10 │ -removed_line = 0" in anchor_body
    assert " 10 │ +added_line_0 = 0" in anchor_body
    assert " 11 │ +added_line_1 = 1" in anchor_body

    # Detail mode: shows all 20 lines + truncated footer because truncated_lines=5
    parts_detail = render_item_parts(
        item, cols=100, detail="detail", glyphs=UNICODE_GLYPHS, no_color=True
    )
    detail_body = [p for p in parts_detail if p.kind == "payload"][0].text.plain.splitlines()
    assert len(detail_body) == len(diff_lines)
    assert any("truncated" in p.text.plain and "c copy patch" in p.text.plain for p in parts_detail)


def test_tool_result_summary_header_shedding_120_vs_72() -> None:
    item = ToolRowItem(
        item_id="mcp-1",
        turn_id="t1",
        tool_name="model_search",
        server_name="hf",
        verb="search",
        subject='"qwen3 8b"',
        state="completed",
        duration_s=1.2,
        result_preview=ToolResultSummary(
            status="24 models returned",
            labels=("Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base"),
            remaining=22,
            is_collection=True,
        ),
    )

    wide = render_step_rows(
        item, cols=120, interactive=False, glyphs=UNICODE_GLYPHS, no_color=True
    )[0].plain
    assert "24 models returned" in wide
    assert "Qwen/Qwen3-8B" in wide
    assert "Qwen/Qwen3-8B-Base" in wide
    assert "+22 more" in wide

    mid = render_step_rows(item, cols=84, interactive=False, glyphs=UNICODE_GLYPHS, no_color=True)[
        0
    ].plain
    assert "24 models returned" in mid
    assert "Qwen/Qwen3-8B" in mid
    assert "Qwen/Qwen3-8B-Base" not in mid
    # 1 of 2 labels shown + 22 remaining => +23 more
    assert "+23 more" in mid

    narrow = render_step_rows(
        item, cols=72, interactive=False, glyphs=UNICODE_GLYPHS, no_color=True
    )[0].plain
    assert "24 models returned" in narrow
    # When 0 labels fit, status already states full count (no redundant +N more)
    assert "Qwen/Qwen3-8B" not in narrow
    assert "more" not in narrow


# ---------------------------------------------------------------------------
# 5. SubagentGroupItem, CompactionDelta, footer_chips, & Alert-Only Status Bar
# ---------------------------------------------------------------------------


def test_subagent_group_responsive_rendering_and_inspector_agents_tab() -> None:
    now = time.monotonic()
    r1 = SubagentRow(
        row_id="p::sub::1",
        label="reviewer-a",
        child_agent="reviewer",
        model="claude-sonnet-4-5",
        state="running",
        turn=3,
        context_pct=41.0,
        input_tokens=38200,
        cache_pct=72.0,
        output_tokens=2100,
        activity="reading reducer.py",
        started_at=now - 42,
    )
    r2 = SubagentRow(
        row_id="p::sub::2",
        label="spec-check",
        child_agent="checker",
        model="claude-haiku-4-5",
        state="completed",
        turn=2,
        context_pct=9.0,
        input_tokens=6400,
        cache_pct=80.0,
        output_tokens=900,
        started_at=now - 42,
        ended_at=now - 11,
        child_session_id="2612091542-a1b2c3",
        result_line="all checks passed",
    )
    grp = SubagentGroupItem(item_id="sg-1", turn_id="t1", rows={"1": r1, "2": r2})

    # Minimal running
    min_parts = render_subagent_group_parts(
        grp, cols=100, detail="minimal", show_chevron=False, no_color=True
    )
    assert "⠶ 2 subagents" in min_parts[0].text.plain
    assert "1 running" in min_parts[0].text.plain
    assert "1 done" in min_parts[0].text.plain

    # Responsive widths: 120, 72, 40
    parts_120 = render_subagent_group_parts(
        grp, cols=120, detail="calm", show_chevron=False, no_color=True
    )
    row1_120 = parts_120[1].text.plain
    assert "reviewer-a" in row1_120
    assert "cache 72%" in row1_120
    assert "reading reducer.py" in row1_120

    parts_72 = render_subagent_group_parts(
        grp, cols=72, detail="calm", show_chevron=False, no_color=True
    )
    row1_72 = parts_72[1].text.plain
    assert "reviewer-a" in row1_72
    assert "cache 72%" not in row1_72

    parts_40 = render_subagent_group_parts(
        grp, cols=40, detail="calm", show_chevron=False, no_color=True
    )
    row1_40 = parts_40[1].text.plain
    assert "reviewer-a" in row1_40
    assert "running" in row1_40
    assert "ctx" not in row1_40

    # Sealed + CopyArtifact(kind="session")
    r1.state = "completed"
    r1.ended_at = now
    r1.child_session_id = "2612091542-d4e5f6"
    r1.result_line = "2 issues found"
    sealed_parts = render_subagent_group_parts(
        grp, cols=120, detail="calm", show_chevron=False, no_color=True
    )
    assert "✓ 2 subagents" in sealed_parts[0].text.plain
    session_arts = [p.copy_artifact for p in sealed_parts if p.copy_artifact is not None]
    assert len(session_arts) == 2
    assert session_arts[0].kind == "session"
    assert session_arts[0].content == "fast-agent go --resume 2612091542-d4e5f6"

    # Widget factory registration
    w = build_item_widget(grp, disclosure="calm")
    assert isinstance(w, SubagentGroupWidget)
    assert create_transcript_widget is build_item_widget
    assert w.has_expandable_body() is True

    # F4 Inspector `agents` tab
    store = SessionActivityStore()
    store.turns = [TurnRecord(turn_id="t1", turn_number=1, agent_name="agent", items=[grp])]
    insp_lines = render_inspector_lines(store, cols=100, tab="agents", no_color=True)
    insp_plain = "\n".join(ln.plain for ln in insp_lines)
    assert "[4 Agents]" in insp_plain
    assert "reviewer-a" in insp_plain
    assert "spec-check" in insp_plain


def test_compaction_whisper_footer_chips_and_web_notice() -> None:
    notice = LifecycleNoticeItem(
        item_id="cmp-1",
        turn_id="t1",
        kind="compaction",
        message="compacted",
        compaction=CompactionDelta(
            tokens_before=168000,
            tokens_after=44000,
            window=200000,
            messages_before=312,
            messages_after=41,
            archive_file=".fast-agent/sessions/s1/history-0003.json",
            strategy="auto",
        ),
    )
    calm_lines = render_compaction_notice_lines(notice, cols=120, detail="calm", no_color=True)
    assert len(calm_lines) == 1
    p1 = calm_lines[0].plain
    assert "⇣ compacted" in p1
    assert "ctx 84% → 22%" in p1
    assert "312 → 41 msgs" in p1
    assert "▸" not in p1

    detail_lines = render_compaction_notice_lines(notice, cols=120, detail="detail", no_color=False)
    assert len(detail_lines) == 2
    assert "█" in detail_lines[1].plain
    assert "archived .fast-agent/sessions/s1/history-0003.json" in detail_lines[1].plain
    # Pure ANSI-16 only (no 24-bit hex colors)
    for ln in detail_lines:
        for sp in ln.spans:
            st = sp.style
            if isinstance(st, Style) and st.color is not None:
                assert st.color.triplet is None

    # Native provider checkpoint
    native_notice = LifecycleNoticeItem(
        item_id="cmp-2",
        turn_id="t1",
        kind="compaction",
        message="compacted",
        compaction=CompactionDelta(
            tokens_before=168000,
            tokens_after=None,
            window=200000,
            messages_before=312,
            messages_after=1,
            native=True,
            checkpoint_bytes=421888,
        ),
    )
    nat_p = render_compaction_notice_lines(native_notice, cols=120, detail="calm", no_color=True)[
        0
    ].plain
    assert "provider checkpoint" in nat_p
    assert "ctx 84% → —" in nat_p
    assert "412 KB encrypted" in nat_p
    assert "312 → 1 msgs" in nat_p

    # AssistantProseItem.footer_chips & LifecycleNoticeItem(kind="web")
    prose = AssistantProseItem(
        item_id="a1",
        turn_id="t1",
        markdown_text="Answer with citations.",
        finalized=True,
        streaming=False,
        footer_chips=["⊕ web search ×2", "⇣ fetch ×1"],
    )
    prose_parts = render_item_parts(prose, cols=100, detail="calm", no_color=True)
    assert any("⊕ web search ×2 · ⇣ fetch ×1" in p.text.plain for p in prose_parts)

    web_notice = LifecycleNoticeItem(
        item_id="w1", turn_id="t1", kind="web", message="Web activity: 2 searches"
    )
    web_parts = render_item_parts(web_notice, cols=100, detail="calm", no_color=False)
    assert "Web activity: 2 searches" in web_parts[0].text.plain


def test_status_bar_alert_only_tdv_model_source_attachments_and_compaction() -> None:
    # 1. Healthy baseline: ZERO TDV, ZERO attachment, ZERO compaction characters
    healthy = WorldStateSnapshot(
        agent_name="agent",
        model="claude-sonnet-4-5",
        context_used_pct=38.0,
        tdv_supported=(True, True, True),
    )
    bar_healthy = render_status_bar(healthy, cols=120, no_color=True).plain
    assert "!T" not in bar_healthy
    assert "!V" not in bar_healthy
    assert "!D" not in bar_healthy
    assert "▲" not in bar_healthy
    assert "📎" not in bar_healthy
    assert "compacted" not in bar_healthy

    # 2. Model source prefixes
    for src, expected_uni, expected_asc in (
        ("codex", "∞gpt-5.1-codex", "inf:gpt-5.1-codex"),
        ("overlay", "▼gpt-5.1-codex", "v:gpt-5.1-codex"),
        ("copilot", "(cp) gpt-5.1-codex", "(cp) gpt-5.1-codex"),
        ("copilot_codex", "(cp) ∞gpt-5.1-codex", "(cp) inf:gpt-5.1-codex"),
    ):
        w = WorldStateSnapshot(
            model="gpt-5.1-codex",
            model_source=src,
            context_used_pct=38.0,  # type: ignore[arg-type]
        )
        assert (
            expected_uni
            in render_status_bar(w, cols=120, glyphs=UNICODE_GLYPHS, no_color=True).plain
        )
        assert (
            expected_asc in render_status_bar(w, cols=120, glyphs=ASCII_GLYPHS, no_color=True).plain
        )

    # 3. Plain-language 'no vision' from unsupported image draft + ▲2 + !mime (no cryptic '!V')
    alert_world = WorldStateSnapshot(
        model="gpt-oss-120b",
        context_used_pct=22.0,
        tdv_supported=(True, False, False),
        draft_attachment_count=2,
        draft_attachment_questionable=True,
        draft_attachment_kinds=("image/png",),
        last_compaction_pct=(84, 22),
        phase="idle",
    )
    bar_alert = render_status_bar(alert_world, cols=120, glyphs=UNICODE_GLYPHS, no_color=True).plain
    assert "no vision" in bar_alert
    assert "!V" not in bar_alert
    assert "▲2 !mime" in bar_alert
    assert "📎" not in bar_alert
    assert "compacted" not in bar_alert

    # ASCII mode uses att2
    bar_ascii = render_status_bar(alert_world, cols=120, glyphs=ASCII_GLYPHS, no_color=True).plain
    assert "no vision" in bar_ascii
    assert "!V" not in bar_ascii
    assert "att2 !mime" in bar_ascii
    assert "compacted" not in bar_ascii


# ---------------------------------------------------------------------------
# 6. Phase 4 Interim Screenshot & Audit Fixes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_open_step_zero_top_margin_and_stdout_collapsible_and_single_focus_cursor() -> None:
    """Opening a step must not shift its header down; sandbox stdout starts collapsed and toggles
    via click/#sbx-stdout-lbl or `s`; focusing across steps leaves strictly ONE `›` cursor."""
    store = SessionActivityStore()
    store.world.agent_name = "agent"
    store.world.model = "claude-sonnet-4-5"

    sbx = SandboxCellItem(
        item_id="sbx-1",
        turn_id="t1",
        cell_number=1,
        code="print('alpha')\nprint('beta')\n",
        state="completed",
        duration_s=0.4,
        stdout_text="alpha line\nbeta line\ngamma line\n",
        stdout_line_count=3,
    )
    tool_ok = ToolRowItem(
        item_id="tool-1",
        turn_id="t1",
        tool_name="read_text_file",
        verb="read",
        subject="src/app.py",
        state="completed",
        duration_s=0.1,
        result_text="line 1\nline 2\n",
    )
    thought = ReasoningItem(
        item_id="th-1",
        turn_id="t1",
        text="Thinking carefully.",
        summary_line="Plan",
        streaming=False,
        duration_s=1.2,
    )
    store.turns = [
        TurnRecord(
            turn_id="t1",
            turn_number=1,
            agent_name="agent",
            ended_at=1.0,
            items=[
                UserPromptItem(item_id="u1", turn_id="t1", text="run checks"),
                sbx,
                tool_ok,
                thought,
            ],
        )
    ]

    app = WorkbenchApp(store=store, default_agent="agent", available_agents=["agent"])
    app.disclosure = "calm"
    async with app.run_test(size=(110, 34)) as pilot:
        await pilot.pause()
        sbx_w = app.query_one(SandboxCellWidget)
        tool_w = app.query_one(ToolRowWidget)
        th_w = app.query_one(ReasoningWidget)

        # 1. Zero top margin when opening a step: header y-coordinate must NEVER move down!
        tool_hdr = tool_w.query_one("#tool-header", ChromeStatic)
        y_before = tool_hdr.region.y
        tool_w.toggle_expanded()
        await pilot.pause()
        assert tool_w.has_class("-open")
        assert tool_w.styles.margin.top == 0
        assert tool_w.styles.margin.bottom == 1
        assert tool_hdr.region.y <= y_before

        # Sandbox starts open in calm mode; fold it then re-open to verify zero top margin
        sbx_w.toggle_expanded()
        await pilot.pause()
        assert not sbx_w.has_class("-open")
        sbx_hdr = sbx_w.query_one("#sbx-header", ChromeStatic)
        sbx_y_before = sbx_hdr.region.y
        sbx_w.toggle_expanded()
        await pilot.pause()
        assert sbx_w.has_class("-open")
        assert sbx_w.styles.margin.top == 0
        assert sbx_w.styles.margin.bottom == 1
        assert sbx_hdr.region.y <= sbx_y_before

        # 2. SandboxCellWidget stdout starts collapsed (`▸ stdout · 3 lines`) even when cell is open!
        stdout_lbl = sbx_w.query_one("#sbx-stdout-lbl", ChromeStatic)
        stdout_w = sbx_w.query_one("#sbx-stdout", PayloadStatic)
        assert stdout_lbl.display is True
        assert stdout_w.display is False
        lbl_plain = str(stdout_lbl.render())
        assert "▸ stdout · 3 lines" in lbl_plain
        assert "alpha line" in lbl_plain

        # Clicking #sbx-stdout-lbl opens stdout WITHOUT collapsing the cell
        await pilot.click("#sbx-stdout-lbl")
        await pilot.pause()
        assert sbx_w._is_visually_open() is True
        assert stdout_w.display is True
        assert "▾ stdout · 3 lines" in str(stdout_lbl.render())

        # Pressing `s` toggles stdout closed again without collapsing the cell
        sbx_w.focus()
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        assert sbx_w._is_visually_open() is True
        assert stdout_w.display is False
        assert "▸ stdout · 3 lines" in str(stdout_lbl.render())

        # 3. Focusing step 1 -> step 2 -> step 3 leaves strictly ONE focused card (and dims the rest)!
        def _count_focused() -> int:
            return sum(1 for w in (sbx_w, tool_w, th_w) if w.has_focus)

        sbx_w.focus()
        await pilot.pause()
        assert _count_focused() == 1
        assert not sbx_w.has_class("nav-dimmed")
        assert tool_w.has_class("nav-dimmed")

        tool_w.focus()
        await pilot.pause()
        assert _count_focused() == 1
        assert not tool_w.has_class("nav-dimmed")
        assert sbx_w.has_class("nav-dimmed")

        th_w.focus()
        await pilot.pause()
        assert _count_focused() == 1
        assert not th_w.has_class("nav-dimmed")
        assert tool_w.has_class("nav-dimmed")


@pytest.mark.asyncio
async def test_tool_row_widget_folds_auto_opened_calm_diff() -> None:
    """Clicking an auto-opened calm diff card cleanly folds it via `_fold_override`."""
    store = SessionActivityStore()
    diff_tool = ToolRowItem(
        item_id="edit-calm-1",
        turn_id="t1",
        tool_name="edit_file",
        verb="edit",
        subject="src/demo.py",
        state="completed",
        file_edit=FileEditPreview(
            kind="edit",
            paths=("src/demo.py",),
            added_lines=1,
            removed_lines=1,
            hunk_count=1,
            diff_lines=("@@ -1,1 +1,1 @@", "-a = 1", "+a = 2"),
            summary="+1 -1",
            full_patch="diff --git a/src/demo.py b/src/demo.py\n@@ -1,1 +1,1 @@\n-a = 1\n+a = 2\n",
        ),
    )
    store.turns = [
        TurnRecord(
            turn_id="t1",
            turn_number=1,
            agent_name="agent",
            ended_at=1.0,
            items=[diff_tool],
        )
    ]
    app = WorkbenchApp(store=store, default_agent="agent", available_agents=["agent"])
    app.disclosure = "calm"
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        tw = app.query_one(ToolRowWidget)
        body = tw.query_one("#tool-body", PayloadStatic)
        assert tw._show_body() is True
        assert body.display is True

        tw.toggle_expanded()
        await pilot.pause()
        assert tw._show_body() is False
        assert body.display is False

        tw.toggle_expanded()
        await pilot.pause()
        assert tw._show_body() is True
        assert body.display is True


def test_stream_renderer_defers_growable_tail_and_emits_partial_prose_footer_chips() -> None:
    """PrimaryStreamRenderer defers committing growable read/search/SubagentGroupItem at the
    tail of an active turn until the next item or turn end, and emits footer_chips when
    finalizing partially committed prose."""
    store = SessionActivityStore()
    store.world.agent_name = "agent"
    store.world.model = "claude-sonnet-4-5"

    read_item = ToolRowItem(
        item_id="r1",
        turn_id="t1",
        tool_name="read_text_file",
        verb="read",
        subject="a.py",
        state="completed",
    )
    turn = TurnRecord(turn_id="t1", turn_number=1, agent_name="agent", items=[read_item])
    store.turns = [turn]
    assert store.active_turn is turn

    renderer = PrimaryStreamRenderer(
        io.StringIO(), cols=100, rows=30, disclosure="calm", no_color=True
    )
    to_commit, active, _tm, _fm = renderer._collect_commits_and_active(store)
    assert to_commit == []
    assert active == [read_item]

    # Once another item follows, read_item commits; new SubagentGroupItem at tail is deferred!
    now = time.monotonic()
    sg = SubagentGroupItem(
        item_id="sg-tail",
        turn_id="t1",
        rows={
            "1": SubagentRow(
                row_id="1",
                label="worker",
                state="completed",
                started_at=now - 5,
                ended_at=now,
            )
        },
    )
    turn.items.append(sg)
    to_commit2, active2, _tm2, _fm2 = renderer._collect_commits_and_active(store)
    assert any("read a.py" in strip_ansi(ln) for ln in to_commit2)
    assert active2 == [sg]

    # Ending the turn commits the SubagentGroupItem
    turn.ended_at = now
    assert store.active_turn is None
    to_commit3, active3, _tm3, _fm3 = renderer._collect_commits_and_active(store)
    assert any("1 subagent" in strip_ansi(ln) for ln in to_commit3)
    assert active3 == []

    # Partially committed prose emits footer_chips on finalization
    prose = AssistantProseItem(
        item_id="p-chips",
        turn_id="t2",
        markdown_text="First paragraph.\n\nSecond paragraph.",
        streaming=True,
        finalized=False,
    )
    turn2 = TurnRecord(turn_id="t2", turn_number=2, agent_name="agent", items=[prose])
    store.turns.append(turn2)
    assert store.active_turn is turn2
    _c1, _a1, _tm4, _fm4 = renderer._collect_commits_and_active(store)
    assert prose.item_id in renderer._partial_prose_chars

    prose.streaming = False
    prose.finalized = True
    prose.footer_chips = ["web_search x2", "fetch x1"]
    turn2.ended_at = now + 1.0
    c_final, _a_final, _tm5, _fm5 = renderer._collect_commits_and_active(store)
    final_plain = "\n".join(strip_ansi(ln) for ln in c_final)
    assert "◇ web_search ×2 · fetch ×1" in final_plain


def test_renderer_polish_40col_diff_bg_start_failed_read_and_narrow_status() -> None:
    """Verify 40-col non-wrapping diffs, stream diff footer without `▸ expand`, `started <cmd> · pid`,
    failed `read missing.py · file not found` with no duplicate body, footer chips `◇` + `×`,
    compaction `via <strategy>`, and `<48`-col `▲2!` / `att2!` status indicator."""
    # 1. 40-col diff crops cleanly without wrapping, uses full_patch, omits `▸ expand` when non-interactive
    long_line = "+" + "very_long_identifier_name_" * 4
    diff_item = ToolRowItem(
        item_id="e-narrow",
        turn_id="t1",
        tool_name="edit_file",
        verb="edit",
        subject="src/mod.py",
        state="completed",
        anchor_line=10,
        file_edit=FileEditPreview(
            kind="edit",
            paths=("src/mod.py",),
            added_lines=14,
            removed_lines=1,
            hunk_count=1,
            diff_lines=tuple(["@@ -1,1 +1,14 @@", "-old"] + [long_line] * 14),
            summary="+14 -1",
            full_patch="FULL PATCH CONTENT\n",
        ),
    )
    stream_parts = render_tool_diff_parts(
        diff_item,
        cols=40,
        detail="calm",
        glyphs=UNICODE_GLYPHS,
        no_color=True,
        interactive=False,
        indent=3,
    )
    payload_p = stream_parts[0]
    assert payload_p.text.no_wrap is True
    assert payload_p.copy_artifact is not None
    assert payload_p.copy_artifact.content == "FULL PATCH CONTENT\n"
    for ln in payload_p.text.plain.splitlines():
        assert len(ln) <= 40
        assert ln.startswith("   ")
    footer_plain = stream_parts[-1].text.plain
    assert "more lines" in footer_plain
    assert "expand" not in footer_plain

    # 2. Background shell `verb == "start"` renders `started <cmd> · proc_N` (never coalesced into `ran N commands`)
    bg_start = ToolRowItem(
        item_id="bg-1",
        turn_id="t1",
        tool_name="shell",
        verb="start",
        subject="uv run pytest",
        args={"command": "uv run pytest", "_bg_process_id": "proc_7"},
        state="completed",
    )
    rollup_bg = "\n".join(
        r.plain
        for r in render_minimal_machinery_rollup(
            [bg_start], cols=100, glyphs=UNICODE_GLYPHS, no_color=True
        )
    )
    assert "started uv run pytest · proc_7" in rollup_bg
    assert "ran 1 command" not in rollup_bg

    # 3. Failed `read missing.py · file not found` with no duplicate single-line body
    failed_read = ToolRowItem(
        item_id="fr-1",
        turn_id="t1",
        tool_name="read_text_file",
        verb="read",
        subject="src/missing.py",
        state="failed",
        error_text="Error: file not found",
    )
    rollup_fr = "\n".join(
        r.plain
        for r in render_minimal_machinery_rollup(
            [failed_read], cols=100, glyphs=UNICODE_GLYPHS, no_color=True
        )
    )
    assert "✗ read missing.py · file not found" in rollup_fr
    assert tool_row_body_text(failed_read) == ""

    # 4. Footer chips helper uses `  ◇ ` and `×`
    chips_u = render_footer_chips_line(
        ["web_search x2", "fetch x1"], glyphs=UNICODE_GLYPHS, no_color=True
    ).plain
    assert chips_u == "  ◇ web_search ×2 · fetch ×1"

    # 5. Compaction whisper at >=90 cols includes `via <strategy>`
    cmp_notice = LifecycleNoticeItem(
        item_id="c-via",
        turn_id="t1",
        kind="compaction",
        message="compacted",
        compaction=CompactionDelta(
            tokens_before=100000,
            tokens_after=20000,
            window=200000,
            messages_before=50,
            messages_after=10,
            strategy="auto",
        ),
    )
    cmp_plain = render_compaction_notice_lines(cmp_notice, cols=120, detail="calm", no_color=True)[
        0
    ].plain
    assert "via auto" in cmp_plain

    # 6. Status bar <48 cols preserves warning indicator as `▲2!` / `att2!` when `!mime` is shed
    narrow_world = WorldStateSnapshot(
        model="claude-sonnet-4-5-20250929",
        context_used_pct=22.0,
        draft_attachment_count=2,
        draft_attachment_questionable=True,
    )
    bar_34_u = render_status_bar(narrow_world, cols=34, glyphs=UNICODE_GLYPHS, no_color=True).plain
    bar_34_a = render_status_bar(narrow_world, cols=34, glyphs=ASCII_GLYPHS, no_color=True).plain
    assert "▲2!" in bar_34_u
    assert "att2!" in bar_34_a


def test_streaming_reasoning_summary_grows_single_line_and_shows_flashing_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming reasoning updates summary across chunks, collapses whitespace, and flashes cursor."""
    from fast_agent.ui.live.reducer import ActivityReducer

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("design it")

    item = reducer.append_reasoning("I'm going to design this")
    assert item is not None
    assert item.summary_line == "I'm going to design this"

    reducer.append_reasoning("\n\nwith   clean\twhitespace and more words.")
    assert item.summary_line == "I'm going to design this with clean whitespace and more words."

    # Flashing cursor appears on collapsed streaming header & minimal rollup when blink phase is on
    monkeypatch.setattr("fast_agent.ui.live.status_bar._flashing_cursor_visible", lambda: True)
    step_on = render_step_rows(
        item, cols=60, open_=False, interactive=False, glyphs=UNICODE_GLYPHS, no_color=True
    )[0].plain
    rollup_on = render_minimal_machinery_rollup(
        [item], cols=60, glyphs=UNICODE_GLYPHS, no_color=True
    )[0].plain
    assert step_on.endswith(f" {UNICODE_GLYPHS.stream_cursor}")
    assert rollup_on.endswith(f" {UNICODE_GLYPHS.stream_cursor}")

    # Off-phase replaces the cursor dot with a space (stable width, no trailing dot)
    monkeypatch.setattr("fast_agent.ui.live.status_bar._flashing_cursor_visible", lambda: False)
    step_off = render_step_rows(
        item, cols=60, open_=False, interactive=False, glyphs=UNICODE_GLYPHS, no_color=True
    )[0].plain
    rollup_off = render_minimal_machinery_rollup(
        [item], cols=60, glyphs=UNICODE_GLYPHS, no_color=True
    )[0].plain
    assert not step_off.endswith(UNICODE_GLYPHS.stream_cursor)
    assert not rollup_off.endswith(UNICODE_GLYPHS.stream_cursor)

    # Expanded header omits the cursor (body renders it instead)
    monkeypatch.setattr("fast_agent.ui.live.status_bar._flashing_cursor_visible", lambda: True)
    step_open = render_step_rows(
        item, cols=60, open_=True, interactive=False, glyphs=UNICODE_GLYPHS, no_color=True
    )[0].plain
    assert not step_open.endswith(UNICODE_GLYPHS.stream_cursor)


@pytest.mark.asyncio
async def test_compaction_row_aligns_with_machinery_has_no_gap_and_expands_summary() -> None:
    """Compaction row aligns `⇣` at col 1 with `✓`, leaves zero blank line before continuing
    machinery in minimal mode, expands to show the checkpoint summary, and hydrates cleanly."""
    from fast_agent.history.compaction import CompactionStrategy, build_summary_message
    from fast_agent.mcp.prompt import Prompt
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.widgets import LifecycleWhisperWidget, MinimalRollupWidget

    store = SessionActivityStore()
    store.world.agent_name = "agent"
    store.world.model = "claude-sonnet-4-5"

    sbx1 = SandboxCellItem(
        item_id="sbx-pre",
        turn_id="t1",
        cell_number=1,
        code='await shell(command="git status -sb")\n',
        state="completed",
        duration_s=0.4,
        calls=[
            SandboxChildCall(
                call_id="c1",
                tool_name="shell",
                verb="run",
                subject="git status -sb",
                state="completed",
                duration_s=0.4,
            )
        ],
    )
    comp = LifecycleNoticeItem(
        item_id="cmp-mid",
        turn_id="t1",
        kind="compaction",
        message="compacted 229->9 msgs",
        compaction=CompactionDelta(
            tokens_before=285_000,
            tokens_after=11_600,
            window=950_000,
            messages_before=229,
            messages_after=9,
            archive_file="compacted_0001.json",
            strategy="summary",
            summary_text="# Context Checkpoint\n\nAll status bar and receipt work pushed.",
        ),
    )
    sbx2 = SandboxCellItem(
        item_id="sbx-post",
        turn_id="t1",
        cell_number=2,
        code='await shell(command="git diff")\n',
        state="completed",
        duration_s=0.2,
        calls=[
            SandboxChildCall(
                call_id="c2",
                tool_name="shell",
                verb="run",
                subject="git diff",
                state="completed",
                duration_s=0.2,
            )
        ],
    )
    store.turns = [
        TurnRecord(
            turn_id="t1",
            turn_number=1,
            agent_name="agent",
            ended_at=1.0,
            items=[
                UserPromptItem(item_id="u1", turn_id="t1", text="commit and push"),
                sbx1,
                comp,
                sbx2,
                AssistantProseItem(
                    item_id="a1",
                    turn_id="t1",
                    markdown_text="All committed and pushed.",
                    finalized=True,
                    streaming=False,
                ),
            ],
        )
    ]

    artifacts = store.copyable_artifacts()
    assert any(
        a.label == "compaction summary" and "Context Checkpoint" in a.content for a in artifacts
    )

    app = WorkbenchApp(store=store, default_agent="agent", available_agents=["agent"])
    app.disclosure = "minimal"
    async with app.run_test(size=(110, 34)) as pilot:
        await pilot.pause()
        rollups = list(app.query(MinimalRollupWidget))
        assert len(rollups) == 2
        comp_w = app.query_one(LifecycleWhisperWidget)
        comp_hdr = comp_w.query_one("#whisper-header", ChromeStatic)
        comp_body = comp_w.query_one("#whisper-body", PayloadStatic)

        r1_plain = str(rollups[0].query_one("#rollup-lines", ChromeStatic).render())
        comp_plain = str(comp_hdr.render())
        r2_plain = str(rollups[1].query_one("#rollup-lines", ChromeStatic).render())

        # `✓` and `⇣` both sit at column 1 with `▸` chevron at column 0
        assert r1_plain.startswith("▸✓")
        assert comp_plain.startswith("▸⇣ compacted")
        assert r2_plain.startswith("▸✓")

        # Zero spurious blank line between `compacted` and the second rollup when collapsed
        assert rollups[1].has_class("-continues-machinery")
        assert rollups[1].styles.margin.top == 0
        assert rollups[1].region.y == comp_w.region.bottom
        assert comp_body.display is False

        # Clicking or pressing Enter expands the checkpoint summary response
        await pilot.click("#whisper-header")
        await pilot.pause()
        assert comp_w.has_class("-open")
        assert str(comp_hdr.render()).startswith("▾⇣ compacted")
        assert comp_body.display is True
        body_rendered = str(comp_body.render())
        assert "All status bar and receipt work pushed." in body_rendered
        assert "archived: compacted_0001.json" in body_rendered

    # Hydrating a compacted session turns [COMPACTED HISTORY] into an expandable compaction notice
    store_resumed = SessionActivityStore()
    reducer = ActivityReducer(store_resumed)
    checkpoint_msg = build_summary_message(
        "## Resumed Handoff\n\nEverything preserved.",
        strategy=CompactionStrategy.SUMMARY,
        prompt_text="summarize",
        instructions=None,
        messages_compacted=180,
        tokens_before=300_000,
        context_window=1_000_000,
        model="claude-sonnet-4-5",
        archive_metadata={"archive_file": "compacted_resume.json"},
    )
    reducer.hydrate_from_history(
        [checkpoint_msg, Prompt.user("what next?"), Prompt.assistant("ready to continue.")],
        agent_name="agent",
    )
    assert len(store_resumed.pre_turn_notices) == 1
    hydrated_notice = store_resumed.pre_turn_notices[0]
    assert hydrated_notice.kind == "compaction"
    assert hydrated_notice.compaction is not None
    assert hydrated_notice.compaction.messages_before == 180
    assert hydrated_notice.compaction.summary_text == "## Resumed Handoff\n\nEverything preserved."
    assert len(store_resumed.turns) == 1
    assert isinstance(store_resumed.turns[0].items[0], UserPromptItem)
    assert store_resumed.turns[0].items[0].text == "what next?"


@pytest.mark.asyncio
async def test_compaction_and_whisper_edge_cases_sanitization_wrap_focus_and_midturn_hydration() -> (
    None
):
    """Regression coverage for terminal sanitization, error wrapping, non-expandable click focus,
    between-turn placeholder cleanup, and mid-turn checkpoint hydration."""
    from fast_agent.history.compaction import CompactionStrategy, build_summary_message
    from fast_agent.mcp.prompt import Prompt
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.widgets import LifecycleWhisperWidget

    # 1. Terminal escape sanitization + between-turn pending placeholder cleanup
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("first turn")
    reducer.finalize_prose("done")
    reducer.end_turn()

    reducer.add_notice("compaction", "auto-compact · compacting history")
    done = reducer.add_compaction_notice(
        CompactionDelta(
            tokens_before=200_000,
            tokens_after=10_000,
            window=1_000_000,
            messages_before=90,
            messages_after=5,
            archive_file="bad\x1b]52;c;Y3Bp\x07name.json",
            strategy="sum\x1b[31mmary",
            summary_text="Clean \x1b[2J\x1b]0;pwn\x07summary text",
        )
    )
    assert done.compaction is not None
    assert "\x1b" not in done.compaction.summary_text
    assert "\x07" not in done.compaction.summary_text
    assert done.compaction.summary_text == "Clean summary text"
    assert done.compaction.archive_file is not None
    assert "\x1b" not in done.compaction.archive_file
    assert "\x1b" not in done.compaction.strategy
    compaction_items = [
        it
        for it in store.all_items()
        if isinstance(it, LifecycleNoticeItem) and it.kind == "compaction"
    ]
    assert compaction_items == [done]

    # 2. Long error notice wraps without losing reason; clicking it never steals composer focus
    store_ui = SessionActivityStore()
    store_ui.world.agent_name = "agent"
    long_reason = (
        "Connection to upstream model gateway timed out after 60s while streaming "
        "final tail_sentinel_token_xyz"
    )
    err_notice = LifecycleNoticeItem(
        item_id="err-1",
        turn_id="t1",
        kind="error",
        message=long_reason,
    )
    store_ui.turns = [
        TurnRecord(
            turn_id="t1",
            turn_number=1,
            agent_name="agent",
            ended_at=1.0,
            items=[
                UserPromptItem(item_id="u1", turn_id="t1", text="run"),
                err_notice,
            ],
        )
    ]
    app = WorkbenchApp(store=store_ui, default_agent="agent", available_agents=["agent"])
    async with app.run_test(size=(44, 24)) as pilot:
        await pilot.pause()
        err_w = app.query_one(LifecycleWhisperWidget)
        assert err_w.can_focus is False
        rendered_err = str(err_w.query_one("#whisper-header", ChromeStatic).render())
        assert "tail_sentinel_token_xyz" in rendered_err
        assert "…" not in rendered_err
        await pilot.click("#whisper-header")
        await pilot.pause()
        assert app.focused is not err_w
        assert not any(w.has_class("nav-dimmed") for w in app.query("*"))

    # 3. Mid-turn checkpoint during hydrate_from_history keeps the single turn intact
    store_mid = SessionActivityStore()
    reducer_mid = ActivityReducer(store_mid)
    mid_ckpt = build_summary_message(
        "Mid-turn handoff summary.",
        strategy=CompactionStrategy.SUMMARY,
        prompt_text="summarize",
        instructions=None,
        messages_compacted=40,
        tokens_before=150_000,
        context_window=1_000_000,
        model="claude-sonnet-4-5",
    )
    reducer_mid.hydrate_from_history(
        [
            Prompt.user("do multi-step task"),
            mid_ckpt,
            Prompt.assistant("completed after mid-turn compaction."),
        ],
        agent_name="agent",
    )
    assert store_mid.pre_turn_notices == []
    assert len(store_mid.turns) == 1
    turn_items = store_mid.turns[0].items
    assert isinstance(turn_items[0], UserPromptItem)
    assert isinstance(turn_items[1], LifecycleNoticeItem)
    assert turn_items[1].compaction is not None
    assert turn_items[1].compaction.summary_text == "Mid-turn handoff summary."
    assert isinstance(turn_items[2], AssistantProseItem)
