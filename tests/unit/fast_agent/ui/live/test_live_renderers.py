"""Unit tests for ANSI-16 renderers, strict width compliance, and copy purity."""

from __future__ import annotations

import re

import pytest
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
        call_count=5,
        avg_latency_ms=44.0,
    )
    store.world.mcp_servers["jira"] = MCPServerHealth(
        server_name="jira",
        state="degraded",
        transport="http",
        tool_count=4,
        call_count=1,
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
    reducer.append_reasoning("First I will inspect git status and run pytest.", agent_name="dev-core")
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
    reducer.start_sandbox_child_call("c1", "search", {"repo": "evalstate/fast-agent", "query": "live"}, server_name="hf")
    reducer.start_sandbox_child_call("c2", "search", {"repo": "evalstate/fa-docs", "query": "live"}, server_name="hf")
    reducer.finish_sandbox_child_call("c1", duration_ms=55.0, result_text="ok")
    reducer.finish_sandbox_child_call("c2", duration_ms=61.0, result_text="ok")
    reducer.finish_sandbox_cell(
        "sbx-2",
        result_text="Script completed in 0.27s (2 calls)\nOutput:\n2\nResult:\n{'status': 'ok'}",
    )

    # Standalone tool with skybridge UI URI
    reducer.start_tool_call("open_panel", {"path": "README.md"}, tool_use_id="t-1", agent_name="dev-core")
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
            assert ch not in art.content, f"Chrome char {ch!r} leaked into copy artifact {art.label}"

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
    assert "python (sandbox)" in joined and "21 lines" in joined
    assert "+15 lines" in joined
    assert "✓" in joined and "{'status': 'ok'}" in joined

    # Narrow S-tier receipt uses labeled tokens and cache miss alert
    receipt = store.turns[-1].receipt
    assert receipt is not None
    receipt.wall_time_s = 2.4
    receipt.context_used_pct = 24.0
    rec_s = render_item_parts(receipt, cols=68, no_color=True)[0].text.plain
    assert "ctx 24%" in rec_s
    assert "cache miss" in rec_s
    assert "!bust" not in rec_s

    # Inspector uses req, includes think column when reasoning_tokens > 0, omits empty provider
    store.world.provider = ""
    store.turns[-1].hops[0].reasoning_tokens = 120
    insp_lines = [t.plain for t in render_inspector_lines(store, cols=100, tab="inference", no_color=True)]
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
    narrow_ansi = export_ansi16_lines([p.text for p in narrow_parts], cols=40, wrap=True, no_color=False)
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
    assert render_assistant_turn_header("agent", cols=80, model="gpt-6.2-sol", after_machinery=True, no_color=True).plain == ""
    assert render_assistant_turn_header("coder", cols=80, model="gpt-6.2-sol", after_machinery=True, no_color=True).plain == "" 

    # Expandable pill keeps reverse span scoped to pill so appended text has plain background
    pill = build_expandable_pill("search", expanded=False, active=True, no_color=False)
    pill.append(" ✓ done")
    assert pill.style == "" or "reverse" not in str(pill.style)
    assert any("reverse" in str(sp.style) for sp in pill.spans)


def test_status_bar_cache_warmth_and_context_use_dim_semantic_colors() -> None:
    """Cache warmth indicator and context usage use dim green/yellow/red semantics."""
    import time

    from fast_agent.ui.live.model import WorldStateSnapshot
    from fast_agent.ui.live.renderers import render_status_bar

    def _span_style_at(text: object, needle: str) -> object:
        assert hasattr(text, "plain") and hasattr(text, "spans")
        idx = text.plain.index(needle)
        for sp in text.spans:
            if sp.start <= idx < sp.end:
                return sp.style
        raise AssertionError(f"No span covering {needle!r} in {text.plain!r}")

    now = time.time()

    # 1. Warm cache + low context -> both dim green
    w_warm = WorldStateSnapshot(
        model="claude-sonnet-4-6",
        context_used_pct=25.0,
        cache_warm_state="off",
        cache_warm_lapses_at=now + 180.0,
    )
    bar_warm = render_status_bar(w_warm, cols=100, no_color=False)
    warm_sty = _span_style_at(bar_warm, "cache ")
    ctx_low_sty = _span_style_at(bar_warm, "25%")
    assert getattr(warm_sty, "dim", False) and getattr(getattr(warm_sty, "color", None), "name", None) == "green"
    assert getattr(ctx_low_sty, "dim", False) and getattr(getattr(ctx_low_sty, "color", None), "name", None) == "green"

    # 2. Missed cache + warning context (>70%) -> both dim yellow
    w_miss = WorldStateSnapshot(
        model="claude-sonnet-4-6",
        context_used_pct=78.0,
        cache_warm_state="active",
        cache_warm_last_outcome="miss",
    )
    bar_miss = render_status_bar(w_miss, cols=100, no_color=False)
    miss_sty = _span_style_at(bar_miss, "warm miss")
    ctx_mid_sty = _span_style_at(bar_miss, "78%")
    assert getattr(miss_sty, "dim", False) and getattr(getattr(miss_sty, "color", None), "name", None) == "yellow"
    assert getattr(ctx_mid_sty, "dim", False) and getattr(getattr(ctx_mid_sty, "color", None), "name", None) == "yellow"

    # 3. Expired cache ("cache cold") + critical context (>90%) -> both dim red
    w_cold = WorldStateSnapshot(
        model="claude-sonnet-4-6",
        context_used_pct=94.0,
        cache_warm_state="off",
        cache_warm_lapses_at=now - 10.0,
    )
    bar_cold = render_status_bar(w_cold, cols=100, no_color=False)
    cold_sty = _span_style_at(bar_cold, "cache cold")
    ctx_high_sty = _span_style_at(bar_cold, "94%")
    assert getattr(cold_sty, "dim", False) and getattr(getattr(cold_sty, "color", None), "name", None) == "red"
    assert getattr(ctx_high_sty, "dim", False) and getattr(getattr(ctx_high_sty, "color", None), "name", None) == "red"

    # 4. During active streaming on tighter widths, ctx% stays visible by dropping `esc to interrupt` first
    w_stream = WorldStateSnapshot(
        model="google/gemini-3-flash",
        phase="responding",
        context_used_pct=42.0,
    )
    bar_stream = render_status_bar(w_stream, cols=68, no_color=True)
    assert "ctx 42%" in bar_stream.plain

