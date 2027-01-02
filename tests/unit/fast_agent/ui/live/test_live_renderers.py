"""Unit tests for ANSI-16 renderers, strict width compliance, and copy purity."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from rich.text import Text

    from fast_agent.types.view_mode import LiveDetailLevel
from rich.cells import cell_len

from fast_agent.ui.live.model import (
    BackgroundTaskSnapshot,
    ElicitationSheetRequest,
    MCPServerHealth,
    SandboxCellItem,
    SessionActivityStore,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import (
    export_ansi16_lines,
    render_header_bar,
    render_inspector_lines,
    render_item_parts,
    render_phase_ribbon,
)

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_RGB_SGR_RE = re.compile(r"\x1b\[[0-9;]*(?:38|48);2;")
_FORBIDDEN_CHROME_CHARS = ("│", "╭", "╰", "▸")


def _strip_ansi(line: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", line)


def _build_rich_session() -> tuple[SessionActivityStore, ActivityReducer]:
    store = SessionActivityStore()
    store.world.agent_name = "dev-core"
    store.world.provider = "anthropic"
    store.world.model = "claude-sonnet-4-5"
    store.world.reasoning_effort = "high"
    store.world.ptc_enabled = True
    store.world.context_used_pct = 42.0
    store.world.context_window_max = 200_000
    store.world.cache_warm_remaining_s = 250.0
    store.world.sandbox_stored_keys = ["rows", "summary"]
    store.world.mcp_servers["hf"] = MCPServerHealth(
        server_name="hf",
        state="connected",
        transport="stdio",
        tool_count=12,
        tool_call_count=5,
        operation_count=7,
    )
    store.world.mcp_servers["jira"] = MCPServerHealth(
        server_name="jira",
        state="degraded",
        transport="http",
        tool_count=4,
        tool_call_count=1,
        operation_count=1,
    )
    store.world.background_tasks["proc-1"] = BackgroundTaskSnapshot(
        task_id="proc-1",
        kind="shell_process",
        label="pytest -q",
        state="running",
        progress_text="12/40",
        elapsed_s=4.2,
    )

    reducer = ActivityReducer(store)
    reducer.begin_turn("Inspect repository and run tests", agent_name="dev-core")
    reducer.append_reasoning(
        "First I will inspect git status and run pytest.", agent_name="dev-core"
    )
    reducer.seal_reasoning(token_count=42)

    # First sandbox cell fails
    reducer.start_sandbox_cell("sbx-1", "x = {}\nprint(x['missing'])", agent_name="dev-core")
    reducer.finish_sandbox_cell(
        "sbx-1",
        result_text=(
            "Script failed in 0.11s (0 calls)\n"
            "Error:\n"
            '  File "<python-input-1>", line 2, in <module>\n'
            "KeyError: 'missing'"
        ),
        is_error=True,
    )

    # Second sandbox cell retries with parallel batch + long script
    long_code = "\n".join(
        [
            "x = {'ok': 1}",
            "res = await asyncio.gather(*[",
            "    search(repo=r, query='live')",
            "    for r in ('evalstate/fast-agent', 'evalstate/fa-docs')",
            "])",
            *[f"v_{i} = {i}" for i in range(15)],
            "print(len(res))",
        ]
    )
    reducer.start_sandbox_cell("sbx-2", long_code, agent_name="dev-core")
    reducer.start_sandbox_child_call(
        "c1", "search", {"repo": "evalstate/fast-agent", "query": "live"}, server_name="hf"
    )
    reducer.start_sandbox_child_call(
        "c2", "search", {"repo": "evalstate/fa-docs", "query": "live"}, server_name="hf"
    )
    reducer.finish_sandbox_child_call("c1", duration_ms=55.0, result_text="ok")
    reducer.finish_sandbox_child_call("c2", duration_ms=61.0, result_text="ok")
    reducer.finish_sandbox_cell(
        "sbx-2",
        result_text="Script completed in 0.27s (2 calls)\nOutput:\n2\nResult:\n{'status': 'ok'}",
    )

    # Standalone tool with skybridge UI URI
    reducer.start_tool_call(
        "open_panel", {"path": "README.md"}, tool_use_id="t-1", agent_name="dev-core"
    )
    reducer.finish_tool_call(
        "t-1",
        result_text="Opened ui://dashboard/overview successfully",
        duration_ms=22.0,
    )

    # Assistant prose with python & diff fences
    prose = (
        "# Summary\n\n"
        "Ran `pytest -q` and **all tests passed**.\n\n"
        "```python\n"
        "async def run():\n"
        "    return await shell(command='pytest -q')\n"
        "```\n\n"
        "```diff\n"
        "-old_line\n"
        "+new_line\n"
        "```"
    )
    reducer.finalize_prose(prose, agent_name="dev-core")

    reducer.record_hop_metrics(
        agent_name="dev-core",
        provider="anthropic",
        model="claude-sonnet-4-5",
        stop_reason="tool_use",
        input_tokens=18_200,
        cached_input_tokens=16_500,
        output_tokens=640,
        ttft_s=0.42,
        output_tok_per_s=68.0,
        cost_usd=0.014,
    )
    reducer.record_hop_metrics(
        agent_name="dev-core",
        provider="anthropic",
        model="claude-sonnet-4-5",
        stop_reason="end_turn",
        input_tokens=19_000,
        cached_input_tokens=1_200,
        output_tokens=320,
        ttft_s=0.38,
        output_tok_per_s=72.0,
        cost_usd=0.022,
    )
    reducer.end_turn()
    return store, reducer


@pytest.mark.parametrize("cols", [56, 68, 96, 140])
def test_zero_rgb_and_strict_width_compliance(cols: int) -> None:
    store, _ = _build_rich_session()

    # Header bar
    header = render_header_bar(store.world, cols=cols, no_color=False)
    header_lines = export_ansi16_lines([header], cols=cols, wrap=False, no_color=False)
    assert len(header_lines) == 1
    assert not _RGB_SGR_RE.search(header_lines[0])
    assert cell_len(_strip_ansi(header_lines[0])) <= cols

    # Phase ribbon while running
    store.world.phase = "running"
    store.world.phase_detail = "shell · pytest -q"
    ribbon = render_phase_ribbon(store.world, store.turns[-1], cols=cols, tick=1, no_color=False)
    assert ribbon is not None
    ribbon_lines = export_ansi16_lines([ribbon], cols=cols, wrap=False, no_color=False)
    assert len(ribbon_lines) == 1
    assert not _RGB_SGR_RE.search(ribbon_lines[0])
    assert cell_len(_strip_ansi(ribbon_lines[0])) <= cols

    # All transcript items (calm + detail)
    for detail in ("calm", "detail"):
        all_texts = []
        for item in store.all_items():
            parts = render_item_parts(item, cols=cols, detail=detail, no_color=False)
            for part in parts:
                all_texts.append(part.text)
        rendered_lines = export_ansi16_lines(all_texts, cols=cols, wrap=True, no_color=False)
        for line in rendered_lines:
            assert not _RGB_SGR_RE.search(line), f"Found 24-bit RGB SGR in: {line!r}"
            assert cell_len(_strip_ansi(line)) <= cols, (
                f"Line exceeded {cols} cols ({cell_len(_strip_ansi(line))}): {_strip_ansi(line)!r}"
            )

    # All 3 F4 inspector tabs
    for tab in ("inference", "mcp", "tasks"):
        insp_texts = render_inspector_lines(store, cols=cols, tab=tab, no_color=False)
        insp_lines = export_ansi16_lines(insp_texts, cols=cols, wrap=False, no_color=False)
        for line in insp_lines:
            assert not _RGB_SGR_RE.search(line)
            assert cell_len(_strip_ansi(line)) <= cols


def test_copy_purity_no_borders_or_gutters() -> None:
    store, _ = _build_rich_session()

    artifacts = store.copyable_artifacts()
    assert len(artifacts) > 0
    for art in artifacts:
        for ch in _FORBIDDEN_CHROME_CHARS:
            assert ch not in art.content, (
                f"Chrome char {ch!r} leaked into copy artifact {art.label}"
            )

    for item in store.all_items():
        parts = render_item_parts(item, cols=96, detail="detail", no_color=False)
        for part in parts:
            if part.kind == "payload":
                plain = part.text.plain
                for ch in _FORBIDDEN_CHROME_CHARS:
                    assert ch not in plain, f"Chrome char {ch!r} leaked into payload: {plain!r}"
                # Ensure no line-number gutter prefix like "  1 | " or "  1 │ "
                for ln in plain.splitlines():
                    assert not re.match(r"^\s*\d+\s*[│|]\s", ln)


def test_phase_ribbon_idle_and_elicitation() -> None:
    store, _ = _build_rich_session()
    store.world.phase = "idle"
    assert render_phase_ribbon(store.world, None, cols=80) is None

    req = ElicitationSheetRequest(
        request_id="req-1",
        server_name="hf",
        agent_name="dev-core",
        message="Enter API token",
    )
    ribbon = render_phase_ribbon(store.world, None, cols=80, active_elicitation=req, no_color=False)
    assert ribbon is not None
    assert "hf needs input" in ribbon.plain
    assert "form below" in ribbon.plain
    assert "NEEDS INPUT" not in ribbon.plain


def test_header_ribbon_receipt_sandbox_and_inspector_polish() -> None:
    store, _ = _build_rich_session()
    store.world.model = "anthropic/claude-sonnet-4-6-20250929"
    store.world.context_used_pct = 24.0

    # Header strips -YYYYMMDD suffix, keeps ctx label at S tier, renders MCP dots
    hdr_s = render_header_bar(store.world, cols=68, no_color=True)
    assert "claude-sonnet-4-6" in hdr_s.plain
    assert "20250929" not in hdr_s.plain
    assert "ctx 24%" in hdr_s.plain
    assert "mcp " in hdr_s.plain
    assert "(1!)" not in hdr_s.plain

    # Phase ribbon only shows phases actually seen (never fabricates scripting)
    prose_only_store = SessionActivityStore()
    prose_only_reducer = ActivityReducer(prose_only_store)
    prose_only_turn = prose_only_reducer.begin_turn("hello")
    prose_only_reducer.append_prose("hi there")
    ribbon = render_phase_ribbon(prose_only_store.world, prose_only_turn, cols=100, no_color=True)
    assert ribbon is not None
    assert "scripting" not in ribbon.plain
    assert "thinking" not in ribbon.plain  # Single active phase word, no breadcrumb trail
    assert "writing" in ribbon.plain
    assert "esc to interrupt" in ribbon.plain
    assert "ms" not in ribbon.plain

    # Sandbox calm mode folds >12 lines to 8 head + elision + 3 tail, hides chevrons when show_chevron=False
    sandbox_items = [i for i in store.all_items() if isinstance(i, SandboxCellItem)]
    long_cell = sandbox_items[1]
    long_cell.retry_diff_lines = []
    parts_no_chev = render_item_parts(
        long_cell, cols=100, detail="calm", no_color=True, show_chevron=False
    )
    joined = "\n".join(p.text.plain for p in parts_no_chev)
    assert "▸" not in joined and "▾" not in joined
    assert "searched ×2" in joined
    assert "+15 lines" in joined
    assert "✓" in joined and "{'status': 'ok'}" in joined

    # Narrow S-tier receipt uses labeled tokens and cache miss alert
    receipt = store.turns[-1].receipt
    assert receipt is not None
    receipt.wall_time_s = 2.4
    receipt.context_used_pct = 24.0
    rec_Text = render_item_parts(receipt, cols=68, no_color=False)[0].text
    rec_s = rec_Text.plain
    assert "ctx 24%" in rec_s
    assert "48% cached" in rec_s or "(48%)" in rec_s
    assert "!bust" not in rec_s

    # Inspector uses req, includes think column when reasoning_tokens > 0, omits empty provider
    store.world.provider = ""
    store.turns[-1].hops[0].reasoning_tokens = 120
    insp_lines = [
        t.plain for t in render_inspector_lines(store, cols=100, tab="inference", no_color=True)
    ]
    insp_text = "\n".join(insp_lines)
    assert "req " in insp_text
    assert "think" in insp_text
    assert "provider" not in insp_text


def test_markdown_gfm_tables_alignment_and_narrow_reflow() -> None:
    from fast_agent.ui.live.model import AssistantProseItem, UserPromptItem
    from fast_agent.ui.live.renderers import (
        build_expandable_pill,
        render_assistant_turn_header,
    )

    table_md = """Here are 3 airports:

| IATA code | Altitude (ft) | Airport name |
|---|---:|---|
| SIN | 22 | **Singapore** Changi Airport |
| AMS | -11 | Amsterdam Airport `Schiphol` |
| DEN | 5,434 | Denver International Airport |
"""
    item = AssistantProseItem(
        item_id="p-tbl",
        turn_id="t-tbl",
        markdown_text=table_md,
        finalized=True,
    )
    parts = render_item_parts(item, cols=88, detail="calm", no_color=False)
    rendered = "\n".join(p.text.plain for p in parts)
    assert "|---|---:|---|" not in rendered
    assert "───┼───" in rendered
    # Right-aligned numeric column: '22', '-11', and '5,434' end at the exact same column before ' │ '
    row_lines = [ln for ln in rendered.splitlines() if "│" in ln and "IATA code" not in ln]
    assert len(row_lines) == 3
    second_sep_cols = {ln.index("│", ln.index("│") + 1) for ln in row_lines}
    assert len(second_sep_cols) == 1
    for ln in row_lines:
        col2 = ln.split("│")[1]
        assert col2.startswith("  ") and col2.endswith(" ")
    # Inline markdown stripped inside cells
    assert "**Singapore**" not in rendered and "Singapore Changi Airport" in rendered
    assert "`Schiphol`" not in rendered and "Schiphol" in rendered

    # Narrow terminal reflow wraps cells without overflowing cols or emitting 24-bit RGB
    narrow_parts = render_item_parts(item, cols=40, detail="calm", no_color=False)
    narrow_ansi = export_ansi16_lines(
        [p.text for p in narrow_parts], cols=40, wrap=True, no_color=False
    )
    for line in narrow_ansi:
        assert not _RGB_SGR_RE.search(line)
        assert cell_len(_strip_ansi(line)) <= 40

    # User prompt renders inline with 1-char `▎ ` rail at col 0 + text at col 2 (including multi-line)
    up_parts = render_item_parts(
        UserPromptItem(item_id="u-1", turn_id="t-1", text="good morning\nline two"),
        cols=80,
        detail="calm",
        no_color=True,
    )
    assert len(up_parts) == 1
    assert up_parts[0].text.plain == "▎ good morning\n▎ line two"

    # Sandbox child shell lifecycle never duplicates `shell · shell`, upgrades when args arrive,
    # and reverts to `sandbox N` when the child call completes while the cell continues executing
    store_sh = SessionActivityStore()
    red_sh = ActivityReducer(store_sh)
    turn_sh = red_sh.begin_turn("run tests")
    red_sh.start_sandbox_cell("sbx-sh", code="await shell(command='pytest -q')")
    # 1) Initial `start_shell` arrives with empty `{}` args -> detail is `"shell"`, NEVER `"shell · shell"`
    red_sh.start_sandbox_child_call("call-sh-1", "shell", {}, parent_tool_use_id="sbx-sh")
    assert store_sh.world.phase_detail == "shell"
    rib_1 = render_phase_ribbon(store_sh.world, turn_sh, cols=100, tick=0, no_color=True)
    assert rib_1 is not None and "shell · shell" not in rib_1.plain
    assert "running · shell ·" in rib_1.plain
    # 2) `show_tool_call` arrives with real command args -> detail upgrades live to `"shell · pytest -q"`
    red_sh.start_sandbox_child_call(
        "call-sh-1", "shell", {"command": "pytest -q"}, parent_tool_use_id="sbx-sh"
    )
    assert store_sh.world.phase_detail == "shell · pytest -q"
    # 3) Inner shell finishes while sandbox cell is still executing -> reverts to `"sandbox 1"`
    red_sh.finish_sandbox_child_call("call-sh-1", result_text="ok", duration_ms=50.0)
    assert store_sh.world.phase_detail == "sandbox 1"

    # Assistant prose omits superfluous `▎◀` header / rule across default, named, and post-tool turns
    assert render_assistant_turn_header("agent", cols=80, model=None, no_color=True).plain == ""
    assert (
        render_assistant_turn_header(
            "agent", cols=80, model="gpt-6.2-sol", after_machinery=True, no_color=True
        ).plain
        == ""
    )
    assert (
        render_assistant_turn_header(
            "coder", cols=80, model="gpt-6.2-sol", after_machinery=True, no_color=True
        ).plain
        == ""
    )

    # Expandable pill keeps reverse span scoped to pill so appended text has plain background
    pill = build_expandable_pill("search", expanded=False, active=True, no_color=False)
    pill.append(" ✓ done")
    assert pill.style == "" or "reverse" not in str(pill.style)
    assert any("reverse" in str(sp.style) for sp in pill.spans)


def test_markdown_gfm_table_leaves_room_for_long_explanations() -> None:
    from fast_agent.ui.live.model import AssistantProseItem

    reopened_streams = (
        "Reopened each standard stream on its own controlling device instead of duplicating stdout "
        "onto stderr when nonblocking flags were cleared."
    )
    restored_handler = (
        "Saved and restored the active event-loop callback before installing the prompt SIGHUP "
        "handler, verified with an end-to-end regression test."
    )
    table_md = (
        "| Priority | Finding | Verdict | Verification & Fix |\n"
        "| --- | --- | --- | --- |\n"
        "| P1 | Legacy output can go to the wrong terminal (`console.py:162`) | Confirmed | "
        f"{reopened_streams} |\n"
        "| P2 | Legacy prompt drops an existing asyncio `SIGHUP` handler (`input_runtime.py:350`) | "
        f"Confirmed | {restored_handler} |"
    )
    item = AssistantProseItem(
        item_id="p-tbl", turn_id="t-tbl", markdown_text=table_md, finalized=True
    )
    cols = 110
    parts = render_item_parts(item, cols=cols, detail="calm", no_color=True)
    lines = "\n".join(part.text.plain for part in parts).splitlines()

    # Wrapping must stay compact, with enough room for prose in the last column.
    assert len(lines) <= 12
    assert all(cell_len(line) <= cols for line in lines)
    assert [cell.strip() for cell in lines[0].split("│")] == [
        "Priority",
        "Finding",
        "Verdict",
        "Verification & Fix",
    ]
    separator_cells = lines[1].split("─┼─")
    assert len(separator_cells) == 4
    assert cell_len(separator_cells[-1]) >= 40

    body_cells = [line.split("│") for line in lines[2:] if "│" in line]
    assert [(row[0].strip(), row[2].strip()) for row in body_cells if row[0].strip()] == [
        ("P1", "Confirmed"),
        ("P2", "Confirmed"),
    ]
    rendered_explanations = " ".join(row[-1].strip() for row in body_cells)
    assert reopened_streams in rendered_explanations
    assert restored_handler in rendered_explanations


def test_status_bar_cache_warmth_and_context_use_dim_semantic_colors() -> None:
    """Cache warmth uses dim green/yellow; context shows as the conduit gauge, never `ctx N%`."""
    import time

    from fast_agent.ui.live.model import WorldStateSnapshot
    from fast_agent.ui.live.renderers import render_status_bar

    def _span_style_at(text: Text, needle: str) -> object:
        idx = text.plain.index(needle)
        for sp in text.spans:
            if sp.start <= idx < sp.end:
                return sp.style
        raise AssertionError(f"No span covering {needle!r} in {text.plain!r}")

    now = time.time()

    # 1. Warm cache -> dim green; low context -> muted conduit gauge, no percent on the bar
    w_warm = WorldStateSnapshot(
        model="claude-sonnet-4-6",
        context_used_pct=25.0,
        cache_warm_state="off",
        cache_warm_lapses_at=now + 180.0,
    )
    bar_warm = render_status_bar(w_warm, cols=100, no_color=False)
    warm_sty = _span_style_at(bar_warm, "cache ")
    assert "25%" not in bar_warm.plain
    ctx_low_sty = _span_style_at(bar_warm, "⠶")
    assert (
        getattr(warm_sty, "dim", False)
        and getattr(getattr(warm_sty, "color", None), "name", None) == "green"
    )
    assert getattr(ctx_low_sty, "dim", False) and getattr(ctx_low_sty, "color", None) is None

    # 2. Missed cache + context near the compaction trigger -> both dim yellow
    w_miss = WorldStateSnapshot(
        model="claude-sonnet-4-6",
        context_used_pct=78.0,
        cache_warm_state="active",
        cache_warm_last_outcome="miss",
    )
    bar_miss = render_status_bar(w_miss, cols=100, no_color=False)
    miss_sty = _span_style_at(bar_miss, "warm miss")
    assert "78%" not in bar_miss.plain
    ctx_mid_sty = _span_style_at(bar_miss, "⠶")
    assert (
        getattr(miss_sty, "dim", False)
        and getattr(getattr(miss_sty, "color", None), "name", None) == "yellow"
    )
    assert (
        getattr(ctx_mid_sty, "dim", False)
        and getattr(getattr(ctx_mid_sty, "color", None), "name", None) == "yellow"
    )

    # 3. Expired cache says nothing at all; context past the trigger -> dim red gauge
    w_cold = WorldStateSnapshot(
        model="claude-sonnet-4-6",
        context_used_pct=94.0,
        cache_warm_state="off",
        cache_warm_lapses_at=now - 10.0,
    )
    bar_cold = render_status_bar(w_cold, cols=100, no_color=False)
    assert "cache" not in bar_cold.plain
    assert "94%" not in bar_cold.plain
    ctx_high_sty = _span_style_at(bar_cold, "⠶")
    assert (
        getattr(ctx_high_sty, "dim", False)
        and getattr(getattr(ctx_high_sty, "color", None), "name", None) == "red"
    )

    # 4. Active streaming never spends bar width on a healthy `ctx N%`
    w_stream = WorldStateSnapshot(
        model="google/gemini-3-flash",
        phase="responding",
        context_used_pct=42.0,
    )
    bar_stream = render_status_bar(w_stream, cols=68, no_color=True)
    assert "ctx" not in bar_stream.plain
    assert "esc stop" in bar_stream.plain


def test_minimal_rollup_chevron_handles_unicode_ascii_and_ansi16_bounds() -> None:
    """Interactive minimal rollup & expanded header render unicode/ASCII chevrons cleanly within cols."""
    from fast_agent.ui.live.model import ReasoningItem, ToolRowItem
    from fast_agent.ui.live.renderers import (
        render_minimal_machinery_rollup,
        render_minimal_rollup_expanded_header,
    )
    from fast_agent.ui.live.styles import ASCII_GLYPHS, UNICODE_GLYPHS

    items = [
        ReasoningItem(
            item_id="r-1",
            turn_id="turn-1",
            text="Inspecting widgets",
            summary_line="Inspecting widgets",
            duration_s=0.8,
        ),
        ToolRowItem(
            item_id="t-1",
            turn_id="turn-1",
            tool_name="read",
            verb="read",
            subject="src/fast_agent/ui/live/widgets.py",
            state="completed",
            duration_s=0.4,
        ),
        ToolRowItem(
            item_id="t-2",
            turn_id="turn-1",
            tool_name="edit",
            verb="edit",
            subject="src/fast_agent/ui/live/widgets.py",
            state="completed",
            duration_s=0.6,
        ),
    ]

    # Stream mode (interactive=False) stays free of interactive disclosure chevrons
    stream_rows = render_minimal_machinery_rollup(
        items, cols=80, glyphs=UNICODE_GLYPHS, no_color=True
    )
    assert len(stream_rows) == 2
    assert not stream_rows[0].plain.lstrip().startswith("▸")

    def _style_at(txt, needle: str):
        idx = txt.plain.index(needle)
        for sp in txt.spans:
            if sp.start <= idx < sp.end:
                return sp.style
        return None

    # Workbench interactive collapsed rollup: unicode `▸` and ASCII `>`
    uni_rows = render_minimal_machinery_rollup(
        items,
        cols=80,
        glyphs=UNICODE_GLYPHS,
        no_color=False,
        interactive=True,
        active=True,
        focused=True,
    )
    assert len(uni_rows) == 2
    assert uni_rows[0].plain.startswith("▸")
    assert not uni_rows[0].plain.startswith("▸ ")
    assert uni_rows[1].plain.startswith(" ")
    assert not uni_rows[1].plain.startswith("  ")
    chev_sty = _style_at(uni_rows[0], "▸")
    assert (
        getattr(chev_sty, "bold", False)
        and getattr(getattr(chev_sty, "color", None), "name", None) == "cyan"
    )

    ascii_rows = render_minimal_machinery_rollup(
        items,
        cols=80,
        glyphs=ASCII_GLYPHS,
        no_color=True,
        interactive=True,
        active=False,
        focused=False,
    )
    assert ascii_rows[0].plain.startswith(">")
    assert not ascii_rows[0].plain.startswith("> ")
    assert ascii_rows[1].plain.startswith(" ")
    assert not ascii_rows[1].plain.startswith("  ")

    # Expanded group header: unicode `▾ ... ── collapse` and ASCII `v ... -- collapse`
    exp_uni = render_minimal_rollup_expanded_header(
        items, cols=80, glyphs=UNICODE_GLYPHS, no_color=False, active=True, focused=True
    )
    assert exp_uni.plain.startswith("▾ 3 steps · 1.8s ── collapse")
    exp_chev_sty = _style_at(exp_uni, "▾")
    assert (
        getattr(exp_chev_sty, "bold", False)
        and getattr(getattr(exp_chev_sty, "color", None), "name", None) == "cyan"
    )

    exp_ascii = render_minimal_rollup_expanded_header(
        items, cols=80, glyphs=ASCII_GLYPHS, no_color=True, active=False, focused=False
    )
    assert exp_ascii.plain == "v 3 steps . 1.8s -- collapse"

    # ANSI-16 purity & strict width compliance across narrow widths
    for cols in (32, 60, 100):
        for txt in (
            *render_minimal_machinery_rollup(
                items,
                cols=cols,
                glyphs=UNICODE_GLYPHS,
                no_color=False,
                interactive=True,
                active=True,
            ),
            render_minimal_rollup_expanded_header(
                items, cols=cols, glyphs=UNICODE_GLYPHS, no_color=False, active=True, focused=True
            ),
        ):
            ansi_lines = export_ansi16_lines([txt], cols=cols, wrap=False, no_color=False)
            assert len(ansi_lines) == 1
            assert not _RGB_SGR_RE.search(ansi_lines[0])
            assert cell_len(_strip_ansi(ansi_lines[0])) <= cols


def test_minimal_peer_row_unicode_ascii_and_ansi16_bounds() -> None:
    """Minimal peer row renders collapsed/expanded inline chevrons cleanly in Unicode/ASCII within cols."""
    from fast_agent.ui.live.model import PeerReportItem
    from fast_agent.ui.live.renderers import render_minimal_peer_row
    from fast_agent.ui.live.styles import ASCII_GLYPHS, UNICODE_GLYPHS

    multi_item = PeerReportItem(
        item_id="peer-1",
        turn_id="turn-1",
        sender="worker-1",
        body="First line summary\nSecond detail line\nThird detail line\nFourth detail line",
    )
    single_item = PeerReportItem(
        item_id="peer-2",
        turn_id="turn-1",
        sender="worker-2",
        body="Single line report",
    )

    def _style_at(txt, needle: str):
        idx = txt.plain.index(needle)
        for sp in txt.spans:
            if sp.start <= idx < sp.end:
                return sp.style
        return None

    # Collapsed Unicode (focused + active)
    col_uni = render_minimal_peer_row(
        multi_item,
        cols=90,
        expanded=False,
        active=True,
        focused=True,
        glyphs=UNICODE_GLYPHS,
        no_color=False,
    )
    assert col_uni.plain.startswith("▸◈ hc · worker-1  First line summary")
    assert "(+3 lines)" in col_uni.plain
    chev_sty = _style_at(col_uni, "▸")
    assert (
        getattr(chev_sty, "bold", False)
        and getattr(getattr(chev_sty, "color", None), "name", None) == "cyan"
    )

    # Collapsed single-line has no (+N lines)
    col_single = render_minimal_peer_row(
        single_item,
        cols=90,
        expanded=False,
        active=False,
        focused=False,
        glyphs=UNICODE_GLYPHS,
        no_color=True,
    )
    assert col_single.plain == "▸◈ hc · worker-2  Single line report"

    # Collapsed ASCII (unfocused + idle)
    col_ascii = render_minimal_peer_row(
        multi_item,
        cols=90,
        expanded=False,
        active=False,
        focused=False,
        glyphs=ASCII_GLYPHS,
        no_color=True,
    )
    assert col_ascii.plain.startswith(">* hc . worker-1  First line summary")
    assert "(+3 lines)" in col_ascii.plain

    # Expanded Unicode (focused + active)
    exp_uni = render_minimal_peer_row(
        multi_item,
        cols=90,
        expanded=True,
        active=True,
        focused=True,
        glyphs=UNICODE_GLYPHS,
        no_color=False,
    )
    assert exp_uni.plain == "▾◈ hc · worker-1 · 4 lines ── collapse"
    exp_chev_sty = _style_at(exp_uni, "▾")
    assert (
        getattr(exp_chev_sty, "bold", False)
        and getattr(getattr(exp_chev_sty, "color", None), "name", None) == "cyan"
    )
    collapse_sty = _style_at(exp_uni, "collapse")
    assert getattr(collapse_sty, "underline", False)

    # Expanded ASCII (unfocused + idle)
    exp_ascii = render_minimal_peer_row(
        multi_item,
        cols=90,
        expanded=True,
        active=False,
        focused=False,
        glyphs=ASCII_GLYPHS,
        no_color=True,
    )
    assert exp_ascii.plain == "v* hc . worker-1 . 4 lines -- collapse"

    # ANSI-16 purity and strict width bounds across narrow & wide columns
    for cols in (28, 48, 80, 120):
        for expanded in (False, True):
            txt = render_minimal_peer_row(
                multi_item,
                cols=cols,
                expanded=expanded,
                active=True,
                focused=True,
                glyphs=UNICODE_GLYPHS,
                no_color=False,
            )
            ansi_lines = export_ansi16_lines([txt], cols=cols, wrap=False, no_color=False)
            assert len(ansi_lines) == 1
            assert not _RGB_SGR_RE.search(ansi_lines[0])
            assert cell_len(_strip_ansi(ansi_lines[0])) <= cols


def test_status_bar_waiting_count_elapsed_and_revert() -> None:
    """Idle waiting shows a right-zone `⧗ <summary> · <elapsed>` chip and reverts cleanly when done."""
    import time

    from fast_agent.ui.live.background_monitor import _project_external_wake
    from fast_agent.ui.live.model import SessionActivityStore, WorldStateSnapshot
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.renderers import render_status_bar
    from fast_agent.ui.live.styles import ASCII_GLYPHS, UNICODE_GLYPHS

    now_mono = time.monotonic()

    # 1. Active external wake with count=2 and 45s elapsed
    w_sec = WorldStateSnapshot(
        model="claude-sonnet-4-6",
        context_used_pct=25.0,
        external_wake_active=True,
        external_wake_summary="w1, w2",
        external_wake_count=2,
        external_wake_since=now_mono - 45.2,
    )
    bar_sec = render_status_bar(w_sec, cols=100, glyphs=UNICODE_GLYPHS, no_color=False)
    assert bar_sec.plain.startswith("▏⠶⠶⠀⠀⠀⢸⠀▕ ")
    assert "⧗ w1, w2 · 45s" in bar_sec.plain
    assert "ctx 25%" not in bar_sec.plain

    # 2. Active external wake with count=1 and 1m12s elapsed (72s)
    w_min = WorldStateSnapshot(
        model="claude-sonnet-4-6",
        context_used_pct=30.0,
        external_wake_active=True,
        external_wake_summary="2 hc",
        external_wake_count=1,
        external_wake_since=now_mono - 72.2,
    )
    bar_min = render_status_bar(w_min, cols=100, glyphs=UNICODE_GLYPHS, no_color=False)
    assert "⧗ 2 hc · 1m12s" in bar_min.plain

    # 3. Count == 0 omits the count; narrow width falls back to the compact `⧗ <count>` chip
    w_zero = WorldStateSnapshot(
        model="claude-sonnet-4-6",
        external_wake_active=True,
        external_wake_summary="",
        external_wake_count=0,
        external_wake_since=now_mono - 12.2,
    )
    bar_zero = render_status_bar(w_zero, cols=80, glyphs=UNICODE_GLYPHS, no_color=True)
    assert "⧗" in bar_zero.plain
    assert "⧗ 0" not in bar_zero.plain
    assert "⧗ 12s" in bar_zero.plain

    bar_narrow = render_status_bar(w_sec, cols=34, glyphs=UNICODE_GLYPHS, no_color=True)
    assert "⧗ 2" in bar_narrow.plain
    assert "w1, w2" not in bar_narrow.plain
    assert cell_len(bar_narrow.plain) <= 34

    # 4. Reverts cleanly (conduit gauge unchanged) when external_wake_active=False
    w_done = WorldStateSnapshot(
        model="claude-sonnet-4-6",
        context_used_pct=25.0,
        external_wake_active=False,
        external_wake_summary="",
        external_wake_count=0,
        external_wake_since=None,
    )
    bar_done = render_status_bar(w_done, cols=100, glyphs=UNICODE_GLYPHS, no_color=True)
    assert "⧗" not in bar_done.plain
    assert bar_done.plain.startswith("▏⠶⠶⠀⠀⠀⢸⠀▕ ")

    # 5. Controller projection tracks count, monotonic since, and store notifications
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    notifies = 0

    def _on_notify(_ver: int) -> None:
        nonlocal notifies
        notifies += 1

    store.subscribe(_on_notify)
    _project_external_wake(reducer, True, "w1", count=1, since=None)
    assert store.world.external_wake_active is True
    assert store.world.external_wake_count == 1
    first_since = store.world.external_wake_since
    assert first_since is not None
    assert notifies == 1

    # Count change alone still notifies and preserves started timestamp
    _project_external_wake(reducer, True, "w1", count=2, since=None)
    assert store.world.external_wake_count == 2
    assert store.world.external_wake_since == first_since
    assert notifies == 2

    # Explicit hc_waiting_since overrides timestamp; clearing resets count & since
    _project_external_wake(reducer, True, "w1, w2", count=2, since=123.5)
    assert store.world.external_wake_since == 123.5
    _project_external_wake(reducer, False, None, count=0, since=None)
    assert store.world.external_wake_active is False
    assert store.world.external_wake_count == 0
    assert store.world.external_wake_since is None

    # 6. Strict ANSI-16 & width bounds across Unicode and ASCII glyphs
    for glyphs in (UNICODE_GLYPHS, ASCII_GLYPHS):
        for cols in (32, 45, 64, 100):
            bar = render_status_bar(w_sec, cols=cols, glyphs=glyphs, no_color=False)
            ansi_lines = export_ansi16_lines([bar], cols=cols, wrap=False, no_color=False)
            assert len(ansi_lines) == 1
            assert not _RGB_SGR_RE.search(ansi_lines[0])
            assert cell_len(_strip_ansi(ansi_lines[0])) <= cols


def test_status_bar_idle_omits_tab_navigation_hint() -> None:
    """The idle bar never carries the `tab ↑ transcript` hint: it lives in startup hints and `?`."""
    import time

    from fast_agent.ui.live.model import WorldStateSnapshot
    from fast_agent.ui.live.renderers import render_status_bar
    from fast_agent.ui.live.styles import UNICODE_GLYPHS

    world = WorldStateSnapshot(
        model="claude-sonnet-4-6",
        context_used_pct=25.0,
        cache_warm_lapses_at=time.time() + 180.0,
    )

    # 1. Workbench idle (not startup-empty) keeps cache warmth and `?` without a nav hint
    bar_wb = render_status_bar(
        world,
        cols=100,
        show_startup_hints=False,
        view_mode="fullscreen",
        glyphs=UNICODE_GLYPHS,
        no_color=False,
    )
    assert "tab ↑ transcript" not in bar_wb.plain
    assert "cache " in bar_wb.plain
    assert bar_wb.plain.endswith("?")

    # 2. Startup-empty workbench keeps startup hints instead of nav hint
    bar_startup = render_status_bar(
        world,
        cols=110,
        show_startup_hints=True,
        view_mode="fullscreen",
        no_color=True,
    )
    assert "tab ↑ transcript" not in bar_startup.plain
    assert "? shortcuts" in bar_startup.plain

    # 3. Stream mode default omits workbench nav hint (backwards-compatible)
    bar_stream = render_status_bar(
        world,
        cols=100,
        show_startup_hints=False,
        view_mode="scrollback",
        no_color=True,
    )
    assert "tab ↑ transcript" not in bar_stream.plain

    # 4. Narrow widths still preserve cache warmth
    bar_tight = render_status_bar(
        world,
        cols=50,
        show_startup_hints=False,
        view_mode="fullscreen",
        no_color=True,
    )
    assert "tab ↑ transcript" not in bar_tight.plain
    assert "cache " in bar_tight.plain
    assert cell_len(bar_tight.plain) <= 50

    # 5. Toast / alerts take priority over nav hint
    bar_toast = render_status_bar(
        world,
        cols=100,
        toast="copied",
        show_startup_hints=False,
        view_mode="fullscreen",
        no_color=True,
    )
    assert "copied" in bar_toast.plain
    assert "tab ↑ transcript" not in bar_toast.plain

    # 6. Strict ANSI-16 & width bounds
    for cols in (32, 48, 64, 100):
        bar = render_status_bar(
            world,
            cols=cols,
            show_startup_hints=False,
            view_mode="fullscreen",
            no_color=False,
        )
        ansi_lines = export_ansi16_lines([bar], cols=cols, wrap=False, no_color=False)
        assert len(ansi_lines) == 1
        assert not _RGB_SGR_RE.search(ansi_lines[0])
        assert cell_len(_strip_ansi(ansi_lines[0])) <= cols


def test_payload_capping_cache_and_expanded_ceiling() -> None:
    """A3 + Option 2: detail cap caches results and expanded bodies have a safe head+tail ceiling."""
    from fast_agent.ui.live.model import QueuedInputMessage, ToolRowItem
    from fast_agent.ui.live.widgets import (
        QueuedInputBar,
        SandboxCellWidget,
        ToolRowWidget,
        _cap_expanded_payload,
    )

    big_lines = "\n".join(f"line-{i:04d} payload" for i in range(3000))
    c1, o1 = SandboxCellWidget._cap_detail_payload(big_lines)
    c2, o2 = SandboxCellWidget._cap_detail_payload(big_lines)
    assert c1 == c2 and o1 == o2 and o1 > 0
    assert len(c1.splitlines()) <= 40

    head, tail, omitted_lines, omitted_chars = _cap_expanded_payload(big_lines)
    assert omitted_lines == 1000
    assert omitted_chars > 0
    assert "line-0000" in head
    assert "line-2999" in tail

    item = ToolRowItem(
        item_id="t-big",
        turn_id="turn-1",
        tool_name="read_file",
        state="completed",
        result_text=big_lines,
        expanded=True,
    )
    widget = ToolRowWidget(item)
    rendered = widget._render_body().plain
    assert "1,000 lines omitted · c copy full result" in rendered
    assert "line-0000" in rendered
    assert "line-2999" in rendered
    assert item.result_text == big_lines

    bar = QueuedInputBar("")
    bar.display = False
    updates: list[object] = []

    def _capture_update(content: object = "", *, layout: bool = True) -> None:
        del layout
        updates.append(content)

    bar.update = _capture_update
    bar.update_queue([])
    bar.update_queue([])
    assert updates == []

    q1 = [QueuedInputMessage(queue_id="q1", source="user", sender=None, text="hello")]
    bar.update_queue(q1)
    bar.update_queue(q1)
    assert len(updates) == 1

    bar.update_queue([])
    bar.update_queue([])
    assert len(updates) == 2


def test_event_steps_name_the_operation_and_target_once() -> None:
    from fast_agent.ui.live.rollup import render_step_rows

    reducer = ActivityReducer(SessionActivityStore())
    reducer.begin_turn("Set a clock", agent_name="dev")
    cell = reducer.start_sandbox_cell("sandbox", "await events()")
    reducer.start_sandbox_child_call(
        "sub", "events", {"action": "subscribe", "server": "croncierge", "name": "clocks"}
    )
    reducer.finish_sandbox_child_call("sub")
    reducer.finish_sandbox_cell("sandbox", result_text="ok")
    row = reducer.start_tool_call(
        "events", {"action": "unsubscribe", "id": "sub-123"}, tool_use_id="unsub"
    )
    assert row is not None
    reducer.finish_tool_call("unsub")

    [subscribe] = render_step_rows(cell, cols=80)
    [unsubscribe] = render_step_rows(row, cols=80)
    assert subscribe.plain.endswith("events subscribe croncierge/clocks")
    assert unsubscribe.plain.endswith("events unsubscribe sub-123")
    assert "events events" not in subscribe.plain + unsubscribe.plain


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["none", "minimal", "calm", "detail"])
async def test_mcp_event_disclosure_in_scrollback_and_fullscreen(mode: LiveDetailLevel) -> None:
    from fast_agent.mcp.events_extension import EventOccurrence
    from fast_agent.mcp.events_subscriptions import EventInboxItem, build_event_prompt_message
    from fast_agent.ui.live.model import LifecycleNoticeItem
    from fast_agent.ui.live.widgets import ChromeStatic, LifecycleWhisperWidget, PayloadStatic
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    event = EventInboxItem(
        "event",
        "sub-123",
        "jobs",
        "job.done",
        occurrence=EventOccurrence(
            event_id="ev-1",
            name="job.done",
            timestamp="2026-12-12T00:00:00Z",
            data={"result": "finished"},
        ),
    )
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    turn = reducer.begin_wake_turn(build_event_prompt_message([event]), agent_name="dev")
    [notice] = turn.items
    reducer.end_turn()
    assert isinstance(notice, LifecycleNoticeItem)
    [part] = render_item_parts(notice, cols=80, detail=mode)
    assert "events · jobs/job.done" in part.text.plain
    if mode == "detail":
        assert '"result": "finished"' in part.text.plain
        assert "subscription sub-123" in part.text.plain
    else:
        assert "\n" not in part.text.plain

    [narrow] = render_item_parts(notice, cols=18, detail="minimal")
    assert "\n" not in narrow.text.plain
    assert cell_len(narrow.text.plain) <= 18

    app = WorkbenchApp(store=store, default_agent="dev", available_agents=["dev"])
    app.disclosure = mode
    async with app.run_test(size=(90, 28)) as pilot:
        await pilot.pause()
        card = app.query_one(LifecycleWhisperWidget)
        header = card.query_one("#whisper-header", ChromeStatic)
        body = card.query_one("#whisper-body", PayloadStatic)
        assert card in app._list_expandable_widgets()
        assert body.display == (mode == "detail")
        if body.display:
            await pilot.click("#whisper-header")
        assert not body.display
        assert str(header.render()).rstrip() == "▸● events · jobs/job.done"
        await pilot.click("#whisper-header")
        assert str(header.render()).startswith("▾● events · jobs/job.done")
        assert "finished" not in str(header.render())
        assert body.display
        assert '"result": "finished"' in str(body.render())
        assert "subscription sub-123" in str(body.render())
        card.focus()
        await pilot.press("enter")
        assert not body.display


def test_auto_compact_notice_is_yellow_tidy_and_replaces_in_progress_line() -> None:
    """Auto-compact hook prefix is tidied, rendered in bold-yellow/yellow, and replaced on completion."""
    from fast_agent.ui.live.display_adapter import _tidy_auto_compact_notice
    from fast_agent.ui.live.model import CompactionDelta, LifecycleNoticeItem, SessionActivityStore
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.renderers import render_compaction_notice_lines

    assert (
        _tidy_auto_compact_notice(
            "│  extension auto-compact — context at 30% — compacting history mid-turn"
        )
        == "auto-compact · context at 30% · compacting history mid-turn"
    )

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("hello", agent_name="assistant")
    reducer.add_notice("compaction", "auto-compact · context at 30% · compacting history mid-turn")
    assert store.active_turn is not None
    assert sum(1 for it in store.active_turn.items if isinstance(it, LifecycleNoticeItem)) == 1

    done = reducer.add_compaction_notice(
        CompactionDelta(
            tokens_before=287_000,
            tokens_after=8_900,
            window=950_000,
            messages_before=145,
            messages_after=9,
            strategy="summary",
        )
    )
    notices = [it for it in store.active_turn.items if isinstance(it, LifecycleNoticeItem)]
    assert notices == [done]

    lines = render_compaction_notice_lines(done, cols=120, detail="minimal", no_color=False)
    assert len(lines) == 1
    assert lines[0].plain.startswith("⇣ compacted · ctx 30% → 1%")
    icon_span = next(sp for sp in lines[0].spans if sp.start == 0)
    assert getattr(icon_span.style, "bold", False) is True
    assert getattr(getattr(icon_span.style, "color", None), "name", None) == "yellow"
