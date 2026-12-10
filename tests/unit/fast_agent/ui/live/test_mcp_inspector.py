"""Contract tests for the refreshed `/mcp` technical inspector (`McpServerSheet` + `mcp_inspector`)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from mcp.types import (
    PromptsCapability,
    ResourcesCapability,
    ServerCapabilities,
    ToolsCapability,
)
from rich.cells import cell_len

from fast_agent.mcp.aggregator_status import ServerStatus
from fast_agent.mcp.app_integrations.models import AppServerConfig
from fast_agent.mcp.events_subscriptions import EventServerSnapshot
from fast_agent.mcp.skills_extension import SKILLS_EXTENSION
from fast_agent.mcp.tasks_manager import TaskServerSnapshot
from fast_agent.mcp.transport_tracking import (
    ChannelSnapshot,
    DiscoverySnapshot,
    TransportSnapshot,
)
from fast_agent.ui.live.mcp_inspector import (
    INSPECT_WIDTH,
    build_mcp_inspection,
    build_mcp_view_lines,
    render_mcp_report_text,
)
from fast_agent.ui.live.picker_sheets import McpServerSheet
from fast_agent.ui.live.renderers import export_ansi16_lines
from fast_agent.ui.live.sheet_host import KeyEvent, TextEvent, layout_frame
from fast_agent.ui.live.styles import ASCII_GLYPHS, UNICODE_GLYPHS


def _make_full_nuance_statuses() -> dict[str, ServerStatus]:
    now = datetime.now(timezone.utc)
    modern = ServerStatus(
        server_name="github",
        implementation_name="github-mcp-server",
        implementation_version="1.4.0",
        client_info_name="fast-agent-mcp",
        client_info_version="0.4.2",
        protocol_version="2025-11-25",
        protocol_era="modern",
        transport="http",
        endpoint="https://api.githubcopilot.com/mcp",
        auth_mode="oauth",
        tool_cache_mode="optimistic",
        tools_count=53,
        prompts_count=2,
        skills_count=4,
        is_connected=True,
        staleness_seconds=4.0,
        call_counts={"tools/call": 8, "tools/list": 1, "prompts/list": 1, "initialize": 1},
        ping_ok_count=0,
        ping_fail_count=0,
        instructions_available=True,
        instructions_enabled=True,
        instructions_included=True,
        roots_configured=True,
        roots_count=2,
        elicitation_mode="form",
        sampling_mode="auto",
        mcp_skills_enabled=True,
        mcp_events_enabled=True,
        mcp_events_subscriptions=EventServerSnapshot(
            active_push_count=1,
            open_push_streams=1,
            active_poll_count=1,
            delivered_count=14,
            queued_count=0,
            completed_count=1,
        ),
        mcp_tasks_enabled=True,
        mcp_tasks_summary=TaskServerSnapshot(
            working_count=1,
            completed_count=3,
            failed_count=1,
            queued_count=0,
        ),
        server_capabilities=ServerCapabilities(
            tools=ToolsCapability(list_changed=True),
            prompts=PromptsCapability(list_changed=False),
            resources=ResourcesCapability(subscribe=True, list_changed=True),
        ),
        transport_channels=TransportSnapshot(
            activity_bucket_seconds=30,
            activity_bucket_count=20,
            listen=ChannelSnapshot(
                state="open",
                notification_count=3,
                last_message_at=now - timedelta(seconds=4),
                activity_buckets=["none"] * 9 + ["notification"] + ["none"] * 10,
            ),
            get=ChannelSnapshot(
                state="error",
                last_status_code=405,
                last_error="405 Method Not Allowed",
            ),
            post_sse=ChannelSnapshot(
                state="open",
                request_count=8,
                response_count=8,
                last_message_at=now - timedelta(seconds=2),
                activity_buckets=["none"] * 6
                + ["request", "response"]
                + ["none"] * 4
                + ["request", "response"]
                + ["none"] * 6,
            ),
            post_json=ChannelSnapshot(
                state="open",
                request_count=2,
                response_count=2,
                notification_count=1,
                activity_buckets=["none", "none", "request", "response"] + ["none"] * 16,
            ),
        ),
    )

    legacy = ServerStatus(
        server_name="linear",
        implementation_name="linear-mcp",
        implementation_version="0.9.2",
        client_info_name="fast-agent-mcp",
        client_info_version="0.4.2",
        protocol_mode="legacy",
        protocol_version="2025-06-18",
        protocol_era="legacy",
        negotiation="fallback",
        session_id="3f9a0c11d288aa1122334477b0e4a1c9",
        transport="http",
        is_connected=True,
        staleness_seconds=41.0,
        reconnect_count=2,
        call_counts={"tools/call": 4, "initialize": 1},
        instructions_available=True,
        instructions_enabled=None,
        instructions_included=False,
        spoofing_enabled=True,
        elicitation_mode="auto-cancel",
        ping_interval_seconds=30,
        ping_max_missed=3,
        ping_ok_count=14,
        ping_fail_count=1,
        ping_consecutive_failures=1,
        ping_last_ok_at=now - timedelta(seconds=72),
        ping_last_fail_at=now - timedelta(seconds=20),
        ping_last_error="ReadTimeout",
        app_integration_config=AppServerConfig(
            server_name="linear",
            warnings=["skybridge CSP missing frame-src"],
        ),
        server_capabilities=ServerCapabilities(tools=ToolsCapability()),
        transport_channels=TransportSnapshot(
            activity_bucket_seconds=30,
            activity_bucket_count=20,
            discovery=DiscoverySnapshot(
                state="legacy-fallback",
                detail="HTTP 404 on /.well-known/mcp",
            ),
            get=ChannelSnapshot(
                state="error",
                notification_count=2,
                ping_count=14,
                last_status_code=504,
                last_error="Gateway Timeout",
                activity_buckets=["none", "ping", "notification", "request", "response", "error"]
                + ["none"] * 14,
            ),
            post_json=ChannelSnapshot(
                state="open",
                request_count=2,
                response_count=2,
                activity_buckets=["none"] * 16 + ["request", "response", "none", "none"],
            ),
        ),
    )

    stdio = ServerStatus(
        server_name="filesystem",
        implementation_name="fs-mcp",
        implementation_version="2.1.0",
        protocol_version="2025-11-25",
        protocol_era="modern",
        transport="stdio",
        is_connected=True,
        call_counts={"tools/call": 19},
        server_capabilities=ServerCapabilities(tools=ToolsCapability()),
        transport_channels=TransportSnapshot(
            stdio=ChannelSnapshot(
                state="open",
                message_count=37,
                activity_buckets=["none"] * 10 + ["request", "response"] + ["none"] * 8,
            ),
        ),
    )

    offline = ServerStatus(
        server_name="search",
        transport="http",
        is_connected=False,
        reconnect_count=3,
        error_message="connection refused on port 8912",
    )
    return {
        "github": modern,
        "linear": legacy,
        "filesystem": stdio,
        "search": offline,
    }


def test_mcp_inspector_preserves_all_classic_nuances_within_50_cells() -> None:
    statuses = _make_full_nuance_statuses()
    for name, st in statuses.items():
        insp = build_mcp_inspection(name, st, template_expected=False, glyphs=UNICODE_GLYPHS)
        assert all(cell_len(ln.plain) <= INSPECT_WIDTH for ln in insp.lines), (
            f"{name} exceeded {INSPECT_WIDTH} cells"
        )

    report = render_mcp_report_text(statuses, template_expected=False)
    for expected in (
        "github-mcp-server 1.4.0",
        "2025-11-25 · modern",
        "405 not allowed",
        "tools/call 8",
        "2 active (1 push, 1 poll)",
        "push stream open",
        "delivered 14",
        "1 active (1 working)",
        "/skills registry github",
        "listChanged",
        "subscribe · listChanged",
        "forced legacy",
        "3f9a0c11d2...77b0e4a1c9",
        "1/3 missed",
        "ReadTimeout",
        "Gateway Timeout (504)",
        "HTTP 404 on /.well-known/mcp;",
        "legacy fallback succeeded",
        "not in system prompt",
        "spoofed",
        "skybridge CSP missing frame-src",
        "auto-cancel",
        "connection refused on port 8912",
    ):
        assert expected in report, f"Missing {expected!r} in report:\n{report}"


def test_mcp_server_sheet_responsive_widths_height_stability_and_ansi16_discipline() -> None:
    statuses = _make_full_nuance_statuses()
    sheet = McpServerSheet(statuses, template_expected=False)
    frame = sheet.frame(cols=110)
    assert frame.summary == "3/4 connected · 1 error · 1 offline"
    assert frame.detail is None
    assert frame.tall is True
    assert frame.fill_height is True

    # Normal full-width menu maintains exact budget height across widths
    for cols in (120, 96, 72, 48):
        laid_out = layout_frame(sheet.frame(cols=cols), cols, max_rows=24, glyphs=UNICODE_GLYPHS)
        texts = [ln for ln, _ in laid_out]
        assert len(texts) == 24
        assert all(cell_len(ln.plain) <= cols for ln in texts), f"Overflow at {cols} cols"
        ansi = export_ansi16_lines(texts, cols=cols)
        assert "38;2;" not in ansi
        assert "48;2;" not in ansi
        joined = "\n".join(ln.plain for ln in texts)
        assert "github" in joined
        assert "linear" in joined

    # Split [connection] ('i') and [activity] ('a') views use wide side-by-side layout cleanly
    # and adapt cleanly down to 48 cols without any height jump across transitions.
    sheet.handle(TextEvent("i"))
    for view_key, expected_sections, unexpected_section in (
        ("connection", ("connection", "capabilities"), "channels"),
        ("activity", ("channels", "activity"), "capabilities"),
    ):
        cur_frame = sheet.frame(cols=120)
        assert cur_frame.rows == ()
        assert cur_frame.detail is not None
        assert cur_frame.tall is True
        assert cur_frame.fill_height is True
        assert cur_frame.title == "mcp · github"
        assert [t.key for t in cur_frame.tabs] == ["connection", "activity"]
        assert cur_frame.tabs[cur_frame.active_tab].key == view_key

        for cols in (120, 104, 96, 72, 48):
            vf = sheet.frame(cols=cols)
            laid_out = layout_frame(vf, cols, max_rows=24, glyphs=UNICODE_GLYPHS, no_color=False)
            texts = [ln for ln, _ in laid_out]
            assert len(texts) == 24, f"Height jumped at {cols} cols in {view_key}"
            assert all(cell_len(ln.plain) <= cols for ln in texts), f"Overflow at {cols} cols"
            ansi = export_ansi16_lines(texts, cols=cols)
            assert "38;2;" not in ansi
            assert "48;2;" not in ansi
            joined = "\n".join(ln.plain for ln in texts)
            for sec in expected_sections:
                assert sec in joined
            assert unexpected_section not in joined

        # Wide terminal renders full-width stacked section rules cleanly
        wide_lines = build_mcp_view_lines("github", statuses["github"], tab=view_key, cols=120)
        assert all(cell_len(ln.plain) <= 117 for ln in wide_lines)
        assert wide_lines[0].plain.startswith(f"{expected_sections[0]} ")
        assert any(ln.plain.startswith(f"{expected_sections[1]} ") for ln in wide_lines[1:])

        sheet.handle(KeyEvent("right"))

    # [connection] @ 120 cols: 2-col KV block + 3-col capabilities grid with counts and endpoint
    conn_wide = "\n".join(
        ln.plain
        for ln in build_mcp_view_lines("github", statuses["github"], tab="connection", cols=120)
    )
    for token in (
        "https://api.githubcopilot.com/mcp",
        "oauth",
        "optimistic",
        "server primitives",
        "extensions & features",
        "client policy",
        "53 · listChanged",
        "4 live",
        "2 configured",
    ):
        assert token in conn_wide, f"Missing {token!r} in [connection]:\n{conn_wide}"

    # [activity] @ 120 cols: spaced 2-cell buckets, honest 10m/5m/now scale, state/last columns,
    # 2-up RPC method/calls/share table, and active subsystem table without static duplicates
    act_wide_lines = build_mcp_view_lines("github", statuses["github"], tab="activity", cols=120)
    act_wide = "\n".join(ln.plain for ln in act_wide_lines)
    for token in (
        "10m window",
        "10m",
        "5m",
        "now",
        "state",
        "last",
        "405 not allowed",
        "· · ·",
        "11 calls · last 4s ago",
        "method",
        "share",
        "73%",
        "subsystems",
        "push open",
        "14 delivered",
        "3 completed",
        "1 failed",
    ):
        assert token in act_wide, f"Missing {token!r} in [activity]:\n{act_wide}"

    # At 80 cols, tab strip cue (⇥ tab) and subsystem issues ('1 failed') remain visible without clipping
    sheet.handle(KeyEvent("escape"))  # back to list
    sheet._select_server_by_name("github")
    sheet.handle(TextEvent("a"))
    narrow_out = "\n".join(
        ln.plain
        for ln, _ in layout_frame(sheet.frame(cols=80), 80, max_rows=24, glyphs=UNICODE_GLYPHS)
    )
    assert "⇥ tab" in narrow_out
    assert "1 failed" in narrow_out

    # Warnings use ▲ (never colliding with req ◆), and transport-error servers auto-expand in menu
    linear_conn = "\n".join(
        ln.plain
        for ln in build_mcp_view_lines("linear", statuses["linear"], tab="connection", cols=120)
    )
    assert "✗ get" in linear_conn
    assert "▲ discovery" in linear_conn
    assert "◆ discovery" not in linear_conn
    assert "client id    spoofed" in linear_conn
    assert "forced legacy · fallback" not in linear_conn
    assert "/skills registry" not in act_wide

    # Server without active runtime subsystems omits subsystem table and static hints on [activity]
    stdio_act = "\n".join(
        ln.plain
        for ln in build_mcp_view_lines(
            "filesystem", statuses["filesystem"], tab="activity", cols=120
        )
    )
    assert "19 calls" in stdio_act
    assert "100%" in stdio_act
    assert "subsystem" not in stdio_act

    # Offline server with 0 calls shows empty-state line cleanly
    offline_act = "\n".join(
        ln.plain
        for ln in build_mcp_view_lines("search", statuses["search"], tab="activity", cols=120)
    )
    assert "0 calls · 3 reconnects" in offline_act
    assert "no RPC calls recorded yet" in offline_act


def test_mcp_inspector_ascii_no_color_distinct_bucket_glyphs_and_skills_directory_read() -> None:
    statuses = _make_full_nuance_statuses()
    insp = build_mcp_inspection(
        "linear",
        statuses["linear"],
        template_expected=False,
        glyphs=ASCII_GLYPHS,
        no_color=True,
    )
    plain = "\n".join(ln.plain for ln in insp.lines)
    # get channel has ["none", "ping", "notification", "request", "response", "error"] -> ".~*^vx"
    assert ".~*^vx" in plain

    # Spaced ASCII timeline on [activity] uses pure ASCII glyphs (no Unicode em-dashes/bullets)
    ascii_act = "\n".join(
        ln.plain
        for ln in build_mcp_view_lines(
            "linear",
            statuses["linear"],
            tab="activity",
            cols=120,
            glyphs=ASCII_GLYPHS,
            no_color=True,
        )
    )
    assert ". ~ * ^ v x" in ascii_act
    assert "—" not in ascii_act

    # Runtime MCP skills qualify directoryRead + count when advertised, and policy when disabled
    with_dir_read = ServerStatus(
        server_name="skills-srv",
        transport="http",
        is_connected=True,
        mcp_skills_enabled=True,
        skills_count=4,
        server_capabilities=ServerCapabilities(
            extensions={SKILLS_EXTENSION: {"directoryRead": True}}
        ),
    )
    conn_lines = build_mcp_view_lines("skills-srv", with_dir_read, tab="connection", cols=120)
    conn_plain = "\n".join(ln.plain for ln in conn_lines)
    assert "4 live · directoryRead" in conn_plain

    disabled_skills = ServerStatus(
        server_name="no-skills-srv",
        transport="http",
        is_connected=True,
        skills_policy="disabled",
    )
    dis_plain = "\n".join(
        ln.plain
        for ln in build_mcp_view_lines("no-skills-srv", disabled_skills, tab="connection", cols=120)
    )
    assert "disabled in config" in dis_plain


@pytest.mark.asyncio
async def test_mcp_server_sheet_flat_list_drill_in_tabs_navigation_copy_and_shortcuts() -> None:
    statuses = _make_full_nuance_statuses()
    copied: list[tuple[str, str]] = []
    sheet = McpServerSheet(
        statuses,
        template_expected=False,
        copy_fn=lambda text, label: (copied.append((text, label)), (True, f"copied {label}"))[1],
    )

    # Flat list: one row per server, no fold indicators, no child rows, no tabs.
    f0 = sheet.frame()
    assert f0.detail is None
    assert f0.tabs == ()
    assert [r.label for r in f0.rows] == ["github", "linear", "filesystem", "search"]
    assert all(r.folded is None and r.depth == 0 for r in f0.rows)
    assert "11 calls" in f0.rows[0].meta
    assert f0.rows[0].wrap_meta is False

    # Offline/error server surfaces error text directly in list row meta (wrap_meta=True)
    # and in the error status line when highlighted.
    search_row = f0.rows[3]
    assert "3 reconnects" in search_row.meta
    assert "connection refused on port 8912" in search_row.meta
    assert search_row.wrap_meta is True

    # Left/Right do nothing in the list view (no fold tree, no tabs).
    sheet.handle(KeyEvent("right"))
    assert sheet.frame().detail is None
    assert sheet.frame().cursor == 0
    sheet.handle(KeyEvent("left"))
    assert sheet.frame().detail is None
    assert sheet.frame().cursor == 0

    # Highlighting the error server surfaces its error in status with status_kind='error'.
    sheet._select_server_by_name("search")
    f_err = sheet.frame()
    assert f_err.status_kind == "error"
    assert "connection refused on port 8912" in f_err.status
    sheet._select_server_by_name("github")

    # Pressing Enter opens the detail view on the [connection] tab.
    sheet.handle(KeyEvent("enter"))
    f_conn = sheet.frame(cols=120)
    assert f_conn.rows == ()
    assert f_conn.detail is not None
    assert f_conn.title == "mcp · github"
    assert [t.key for t in f_conn.tabs] == ["connection", "activity"]
    assert f_conn.tabs[f_conn.active_tab].key == "connection"
    conn_joined = "\n".join(ln.plain for ln in f_conn.detail.lines)
    assert "connection" in conn_joined and "capabilities" in conn_joined
    assert "channels" not in conn_joined

    # Left/Right, Tab/Shift+Tab, and 'a'/'i' switch cleanly between [connection] and [activity].
    sheet.handle(KeyEvent("right"))
    f_act = sheet.frame(cols=120)
    assert f_act.tabs[f_act.active_tab].key == "activity"
    assert f_act.detail is not None
    act_joined = "\n".join(ln.plain for ln in f_act.detail.lines)
    assert "channels" in act_joined and "tools/call" in act_joined
    assert "capabilities" not in act_joined

    sheet.handle(KeyEvent("shift_tab"))
    assert sheet.frame().tabs[sheet.frame().active_tab].key == "connection"
    sheet.handle(KeyEvent("tab"))
    assert sheet.frame().tabs[sheet.frame().active_tab].key == "activity"
    sheet.handle(TextEvent("i"))
    assert sheet.frame().tabs[sheet.frame().active_tab].key == "connection"
    sheet.handle(TextEvent("a"))
    assert sheet.frame().tabs[sheet.frame().active_tab].key == "activity"
    # Pressing 'a' again on activity stays on activity (does not dump back to list).
    sheet.handle(TextEvent("a"))
    assert sheet.frame().detail is not None
    assert sheet.frame().tabs[sheet.frame().active_tab].key == "activity"

    # Up/Down scroll inside detail view; ']' cycles to next server preserving active tab.
    sheet.handle(KeyEvent("down"))
    d_down = sheet.frame().detail
    assert d_down is not None and d_down.scroll >= 1
    sheet.handle(TextEvent("]"))
    f_linear = sheet.frame()
    assert f_linear.title == "mcp · linear"
    assert f_linear.tabs[f_linear.active_tab].key == "activity"
    assert f_linear.detail is not None and f_linear.detail.scroll == 0

    # Ctrl+Y copies selected server's plain diagnostics from inside detail view.
    sheet.handle(KeyEvent("ctrl_y"))
    assert len(copied) == 1
    assert copied[0][1] == "linear diagnostics"
    assert "linear-mcp 0.9.2" in copied[0][0]
    assert sheet.frame().status == "copied linear diagnostics"

    # Per-server shortcuts work in detail view as well (including 'c' connect).
    step_c_det = sheet.handle(TextEvent("c"))
    assert step_c_det is not None and step_c_det.done and step_c_det.result == "/connect"

    # Esc returns cleanly to list with cursor preserved on 'linear'.
    step_back = sheet.handle(KeyEvent("escape"))
    assert step_back is not None and not step_back.done
    f_back = sheet.frame()
    assert f_back.detail is None
    assert f_back.rows[f_back.cursor].label == "linear"

    # Space from list also opens detail view on [connection].
    sheet.handle(KeyEvent("space"))
    assert sheet.frame().title == "mcp · linear"
    assert sheet.frame().tabs[sheet.frame().active_tab].key == "connection"
    sheet.handle(KeyEvent("escape"))

    # 'a' from list opens directly on [activity].
    sheet.handle(TextEvent("a"))
    assert sheet.frame().tabs[sheet.frame().active_tab].key == "activity"
    sheet.handle(KeyEvent("escape"))

    # Per-server letters in list view: 'e', 's', 't', 'c', 'p', 'd'.
    sheet._select_server_by_name("github")
    step_ev = sheet.handle(TextEvent("e"))
    assert step_ev is not None and step_ev.done and step_ev.result == "/events select"
    step_sk = sheet.handle(TextEvent("s"))
    assert (
        step_sk is not None
        and step_sk.done
        and step_sk.result == "/skills available --registry github"
    )
    step_t = sheet.handle(TextEvent("t"))
    assert step_t is not None and step_t.done and step_t.result == "/tools"
    step_c = sheet.handle(TextEvent("c"))
    assert step_c is not None and step_c.done and step_c.result == "/connect"

    sheet._select_server_by_name("linear")
    step_p = sheet.handle(TextEvent("p"))
    assert step_p is not None and step_p.done and step_p.result == "@print:linear"
    step_d = sheet.handle(TextEvent("d"))
    assert step_d is not None and step_d.done and step_d.result == "/mcp disconnect linear"


def test_mcp_server_sheet_shared_chrome_hints_and_empty_state() -> None:
    from fast_agent.ui.sheet_hints import PRIO_LOW, format_hints_plain
    from fast_agent.ui.sheet_primitives import SheetHint

    statuses = _make_full_nuance_statuses()
    sheet = McpServerSheet(statuses, template_expected=False)
    f_list = sheet.frame(cols=100)
    assert f_list.tabs == ()
    assert isinstance(f_list.hints, tuple) and all(isinstance(h, SheetHint) for h in f_list.hints)
    assert len(f_list.hints) <= 6
    list_plain = format_hints_plain(f_list.hints)
    assert "enter open" in list_plain
    assert "←→" not in list_plain
    assert "fold" not in list_plain
    assert "esc close" in list_plain
    assert "ctrl+c" not in list_plain
    # Per-server letters are low priority so they shed first.
    low_keys = {h.key for h in f_list.hints if h.priority == PRIO_LOW}
    assert {"a", "r", "c"}.issubset(low_keys)

    # Detail view has tabs, <=6 hints, no tab-switch hint, lowercase ctrl+r/ctrl+y, truthful esc back,
    # and low-priority [ ] server stepping.
    sheet.handle(TextEvent("i"))
    f_det = sheet.frame(cols=100)
    assert len(f_det.hints) <= 6
    det_plain = format_hints_plain(f_det.hints)
    assert "ctrl+r refresh" in det_plain
    assert "ctrl+y copy" in det_plain
    assert "[ ] server" in det_plain
    assert "esc back" in det_plain
    assert "ctrl+c" not in det_plain
    assert "←→" not in det_plain and "tab" not in det_plain.lower()
    det_low_keys = {h.key for h in f_det.hints if h.priority == PRIO_LOW}
    assert "[ ]" in det_low_keys

    # Empty server list advertises `c connect` and `esc close`.
    empty_sheet = McpServerSheet({})
    empty_plain = format_hints_plain(empty_sheet.frame().hints)
    assert "c connect" in empty_plain
    assert "esc close" in empty_plain
