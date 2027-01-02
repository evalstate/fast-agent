"""Contract tests for the refreshed `/mcp` technical inspector (`McpServerSheet` + `mcp_inspector`)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import pytest
from mcp.types import (
    PromptsCapability,
    ResourcesCapability,
    ServerCapabilities,
    ToolsCapability,
)
from rich.cells import cell_len
from rich.console import Console

from fast_agent.mcp.aggregator_status import ServerStatus, ToolCacheSnapshot
from fast_agent.mcp.app_integrations.models import AppServerConfig
from fast_agent.mcp.definition_tags import ServerToolCacheState
from fast_agent.mcp.events_subscriptions import EventServerSnapshot
from fast_agent.mcp.server_lifecycle import StartupFailure
from fast_agent.mcp.skills_extension import SKILLS_EXTENSION
from fast_agent.mcp.tasks_manager import TaskServerSnapshot
from fast_agent.mcp.transport_tracking import (
    ChannelSnapshot,
    DiscoverySnapshot,
    TransportSnapshot,
)
from fast_agent.tools.tool_surface import ToolContextCounts
from fast_agent.ui.live.mcp_inspector import (
    INSPECT_WIDTH,
    build_mcp_inspection,
    build_mcp_view_lines,
    render_mcp_report_text,
)
from fast_agent.ui.live.picker_sheets import McpServerSheet
from fast_agent.ui.live.renderers import export_ansi16_lines
from fast_agent.ui.live.sheet_host import KeyEvent, SheetHost, TextEvent, layout_frame
from fast_agent.ui.live.styles import ASCII_GLYPHS, UNICODE_GLYPHS

if TYPE_CHECKING:
    from fast_agent.commands.mcp_command_intents import ToolsCacheQuery


def test_oauth_configuration_and_verified_connection_are_distinct_without_color() -> None:
    console = Console()
    status = ServerStatus(server_name="docs", auth_mode="oauth", is_connected=True)
    colors = []
    for verified in (False, True):
        status.oauth_succeeded = verified
        colored = build_mcp_view_lines("docs", status, tab="connection", no_color=False)
        plain = build_mcp_view_lines("docs", status, tab="connection", no_color=True)
        auth = next(line for line in colored if "OAuth" in line.plain)
        unstyled = next(line for line in plain if "OAuth" in line.plain)
        assert auth.plain == unstyled.plain
        offset = auth.plain.index("Signed in" if verified else "Configured")
        assert unstyled.get_style_at_offset(console, offset).color is None
        colors.append(auth.get_style_at_offset(console, offset).color)
        explanation = " ".join(line.plain for line in plain)
        assert ("Signed in" in explanation) is verified
        assert ("Configured" in auth.plain) is not verified
    assert all(colors) and colors[0] != colors[1]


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
        "OAuth",
        "Configured",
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
        "8 tool calls · 11 ops · 3 discovery · last 4s ago",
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
    assert "19 tool calls · 19 ops" in stdio_act
    assert "100%" in stdio_act
    assert "subsystem" not in stdio_act

    # Offline server with 0 calls shows empty-state line cleanly
    offline_act = "\n".join(
        ln.plain
        for ln in build_mcp_view_lines("search", statuses["search"], tab="activity", cols=120)
    )
    assert "0 tool calls · 0 ops · 3 reconnects" in offline_act
    assert "no RPC calls recorded yet" in offline_act


def test_unmeasured_sse_replies_are_not_reported_as_zero() -> None:
    status = ServerStatus(
        server_name="hf",
        transport="http",
        protocol_era="modern",
        transport_channels=TransportSnapshot(
            post_sse=ChannelSnapshot(state="open", request_count=4),
            post_json=ChannelSnapshot(state="open", request_count=2),
        ),
    )
    lines = build_mcp_view_lines("hf", status, tab="activity", cols=120, glyphs=ASCII_GLYPHS)
    sse = next(line.plain.split() for line in lines if "post sse" in line.plain)
    json_post = next(line.plain.split() for line in lines if "post json" in line.plain)
    assert sse[-4:-1] == ["4", "-", "0"]
    assert json_post[-4:-1] == ["2", "0", "0"]


def test_mcp_discovery_does_not_imply_tool_use() -> None:
    status = ServerStatus(
        server_name="hf",
        is_connected=True,
        transport="http",
        call_counts={"discover": 1, "tools/list": 78, "resources/list": 78, "skills/list": 1},
    )
    for cols in (48, 120):
        lines = build_mcp_view_lines("hf", status, tab="activity", cols=cols)
        activity = "\n".join(line.plain for line in lines)
        assert "0 tool calls · 158 ops" in activity
        if cols == 120:
            assert "158 discovery" in activity
    assert "0 tool calls · 158 ops" in McpServerSheet({"hf": status}).frame().rows[0].meta

    status.call_counts.update({"tools/call": 1, "resources/read": 2})
    lines = build_mcp_view_lines("hf", status, tab="activity", cols=120)
    assert "1 tool call · 161 ops · 158 discovery" in "\n".join(line.plain for line in lines)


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
    assert "8 tool calls · 11 ops" in f0.rows[0].meta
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
    assert "ctrl+r refresh status" in det_plain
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


@pytest.mark.asyncio
async def test_mcp_config_jump_uses_server_key_and_stays_read_only_mid_turn() -> None:
    visits: list[str | None] = []

    async def visit(key: str | None) -> str | None:
        visits.append(key)
        return key

    busy = True
    sheet = McpServerSheet({}, open_config=visit, is_turn_active=lambda: busy)
    for event in (KeyEvent("enter"), TextEvent("c")):
        step = sheet.handle(event)
        assert step and not step.done and step.effect is None
    assert all(h.key != "c" for h in sheet.frame().hints)
    step = sheet.handle(KeyEvent("f5"))
    assert step and step.effect
    await step.effect()
    assert visits == [None]
    busy = False
    step = sheet.handle(TextEvent("c"))
    assert step and step.result == "/connect"

    status = ServerStatus(
        server_key="work",
        server_name="Docs team",
        is_connected=True,
        transport="http",
        endpoint="https://example.net/v1/mcp",
        oauth_succeeded=True,
    )
    sheet = McpServerSheet({"Docs team": status}, open_config=visit)
    row = sheet.frame().rows[0]
    badges = row.meta.split(" · ")
    assert "OAuth" in badges
    assert badges[-1] == "example.net"
    sheet.handle(KeyEvent("enter"))
    detail = sheet.frame().detail
    assert detail is not None
    assert any("OAuth" in line.plain and "Signed in" in line.plain for line in detail.lines)
    step = sheet.handle(KeyEvent("f5"))
    assert step and step.effect
    await step.effect()
    assert visits == [None, "work"]
    assert sheet.frame().tabs


@pytest.mark.asyncio
async def test_mcp_server_sheet_prompts_and_resources_tabs_lazy_load_actions_and_stepping() -> None:
    from types import SimpleNamespace

    from fast_agent.mcp.common import SEP
    from fast_agent.ui.sheet_hints import format_hints_plain

    statuses = _make_full_nuance_statuses()
    statuses["linear"] = statuses["linear"].model_copy(
        update={
            "server_capabilities": ServerCapabilities(
                tools=ToolsCapability(),
                prompts=PromptsCapability(),
            )
        }
    )
    # github has prompts + resources; linear has prompts only (resources=None); search has neither.
    prompt_calls: list[str] = []
    resource_calls: list[str] = []
    copied: list[tuple[str, str]] = []
    turn_active = False

    fake_prompts: dict[str, list[object]] = {
        "github": [
            SimpleNamespace(
                name="review_pr",
                title="Review PR",
                description="Review a GitHub pull request with diff context",
                arguments=[
                    SimpleNamespace(name="pr_number", required=True, description="PR #"),
                    SimpleNamespace(name="focus", required=False, description="Area to focus on"),
                ],
            ),
            SimpleNamespace(
                name="release_notes",
                title=None,
                description="Draft release notes for a milestone",
                arguments=[SimpleNamespace(name="tag", required=True, description="Release tag")],
            ),
        ],
        "linear": [
            SimpleNamespace(
                name="triage_issue",
                title=None,
                description="Triage an incoming Linear issue",
                arguments=[],
            ),
        ],
    }
    fake_resources: dict[str, list[object]] = {
        "github": [
            SimpleNamespace(
                name="README.md",
                uri="github://org/repo/README.md",
                description="Repository overview",
                mime_type="text/markdown",
                size=4320,
            ),
            SimpleNamespace(
                name="Issue",
                uri_template="github://org/repo/issues/{number}",
                description="Fetch a single issue by number",
                mime_type="application/json",
            ),
        ],
    }

    async def _list_prompts(srv: str) -> list[object]:
        prompt_calls.append(srv)
        return list(fake_prompts.get(srv, []))

    async def _list_resources(srv: str) -> list[object]:
        resource_calls.append(srv)
        return list(fake_resources.get(srv, []))

    sheet = McpServerSheet(
        statuses,
        list_prompts=_list_prompts,
        list_resources=_list_resources,
        copy_fn=lambda text, label: (copied.append((text, label)), (True, f"copied {label}"))[1],
        is_turn_active=lambda: turn_active,
    )

    # Open detail view on github: all 4 tabs present; prompts badge pre-populated from prompts_count.
    sheet.handle(KeyEvent("enter"))
    f_conn = sheet.frame(cols=100)
    assert [t.key for t in f_conn.tabs] == ["connection", "activity", "prompts", "resources"]
    assert f_conn.tabs[2].badge == "2"
    assert f_conn.tabs[3].badge == ""
    assert prompt_calls == [] and resource_calls == []

    # Tab -> activity -> prompts: lazy fetch effect fires once and shows "loading…" while pending.
    step_act = sheet.handle(KeyEvent("tab"))
    assert step_act is not None and step_act.effect is None
    step_p = sheet.handle(KeyEvent("tab"))
    assert step_p is not None and step_p.effect is not None
    f_loading = sheet.frame(cols=100)
    assert f_loading.tabs[f_loading.active_tab].key == "prompts"
    assert f_loading.empty_message == "loading…"

    await step_p.effect()
    assert prompt_calls == ["github"]
    f_prompts = sheet.frame(cols=100)
    assert f_prompts.tabs[2].badge == "2"
    assert [r.label for r in f_prompts.rows] == ["review_pr", "release_notes"]
    assert "Review a GitHub pull request" in f_prompts.rows[0].meta
    assert f_prompts.rows[0].trail == "1 req · 1 opt"
    assert f_prompts.rows[1].trail == "1 req"
    assert len(f_prompts.hints) <= 6
    p_hints_plain = format_hints_plain(f_prompts.hints)
    assert "enter load" in p_hints_plain
    assert "esc back" in p_hints_plain
    assert "tab" not in p_hints_plain.lower()

    # Mid-turn guard hides `enter load` and blocks enter with wait status.
    turn_active = True
    f_p_busy = sheet.frame(cols=100)
    assert "enter load" not in format_hints_plain(f_p_busy.hints)
    step_blocked = sheet.handle(KeyEvent("enter"))
    assert step_blocked is not None and not step_blocked.done
    assert sheet.frame().status == "wait for active turn to finish"
    assert sheet.frame().status_kind == "warning"
    turn_active = False

    # Detail toggle (`?`) shows prompt arguments and command preview.
    sheet.handle(TextEvent("?"))
    f_p_det = sheet.frame(cols=100)
    assert f_p_det.detail is not None
    det_text = "\n".join(ln.plain for ln in f_p_det.detail.lines)
    assert "pr_number" in det_text and "(required)" in det_text
    assert f"/prompt github{SEP}review_pr" in det_text
    sheet.handle(TextEvent("?"))

    # Enter on prompt returns /prompt <server>__<name> follow-up.
    sheet.handle(KeyEvent("down"))
    step_load = sheet.handle(KeyEvent("enter"))
    assert step_load is not None and step_load.done
    assert step_load.result == f"/prompt github{SEP}release_notes"

    # Tab -> resources: lazy fetch fires and populates resource + resource template rows.
    step_r = sheet.handle(KeyEvent("tab"))
    assert step_r is not None and step_r.effect is not None
    assert sheet.frame(cols=100).empty_message == "loading…"
    await step_r.effect()
    assert resource_calls == ["github"]
    f_res = sheet.frame(cols=100)
    assert f_res.tabs[3].badge == "2"
    assert [r.label for r in f_res.rows] == ["README.md", "Issue"]
    assert f_res.rows[0].badge == ""
    assert "text/markdown" in f_res.rows[0].meta and "4.2 KB" in f_res.rows[0].meta
    assert f_res.rows[1].badge == "tmpl"
    assert len(f_res.hints) <= 6
    r_hints_plain = format_hints_plain(f_res.hints)
    assert "enter attach" in r_hints_plain
    assert "esc back" in r_hints_plain

    # Ctrl+Y copies resource URI; Space toggles resource detail.
    sheet.handle(KeyEvent("ctrl_y"))
    assert copied[-1] == ("github://org/repo/README.md", "github resource URI")
    sheet.handle(KeyEvent("space"))
    f_r_det = sheet.frame(cols=100)
    assert f_r_det.detail is not None
    r_det_text = "\n".join(ln.plain for ln in f_r_det.detail.lines)
    assert "github://org/repo/README.md" in r_det_text
    assert "^github:github://org/repo/README.md" in r_det_text
    sheet.handle(KeyEvent("space"))

    # Enter on concrete resource returns @prefill:^server:uri (even mid-turn).
    turn_active = True
    step_attach = sheet.handle(KeyEvent("enter"))
    assert step_attach is not None and step_attach.done
    assert step_attach.result == "@prefill:^github:github://org/repo/README.md "
    # Enter on resource template opens `{` for template argument completion.
    sheet.handle(KeyEvent("down"))
    step_tmpl = sheet.handle(KeyEvent("enter"))
    assert step_tmpl is not None and step_tmpl.done
    assert step_tmpl.result == "@prefill:^github:github://org/repo/issues/{number}{"
    turn_active = False

    # Ctrl+R refreshes current tab.
    step_ref = sheet.handle(KeyEvent("ctrl_r"))
    assert step_ref is not None and step_ref.effect is not None
    await step_ref.effect()
    assert resource_calls == ["github", "github"]

    # `[ ]` stepping from github[prompts] -> linear keeps prompts tab and triggers lazy fetch for linear.
    sheet.handle(KeyEvent("shift_tab"))  # back to prompts (cached, no refetch)
    assert prompt_calls == ["github"]
    step_next_srv = sheet.handle(TextEvent("]"))
    assert step_next_srv is not None and step_next_srv.effect is not None
    await step_next_srv.effect()
    f_lin = sheet.frame(cols=100)
    assert f_lin.title == "mcp · linear"
    assert [t.key for t in f_lin.tabs] == ["connection", "activity", "prompts"]
    assert f_lin.tabs[f_lin.active_tab].key == "prompts"
    assert [r.label for r in f_lin.rows] == ["triage_issue"]

    # Stepping to search (no prompts capability) falls back cleanly to connection with only 2 tabs.
    sheet._select_server_by_name("linear")
    sheet.handle(TextEvent("]"))  # filesystem
    sheet.handle(TextEvent("]"))  # search
    f_search = sheet.frame(cols=100)
    assert f_search.title == "mcp · search"
    assert [t.key for t in f_search.tabs] == ["connection", "activity"]
    assert f_search.tabs[f_search.active_tab].key == "connection"


@pytest.mark.asyncio
async def test_mcp_server_sheet_prompts_and_resources_error_and_empty_states() -> None:
    statuses = _make_full_nuance_statuses()

    async def _fail_prompts(_srv: str) -> list[object]:
        raise RuntimeError("timed out")

    async def _empty_resources(_srv: str) -> list[object]:
        return []

    sheet = McpServerSheet(
        statuses,
        list_prompts=_fail_prompts,
        list_resources=_empty_resources,
    )
    sheet.handle(KeyEvent("enter"))
    sheet.handle(KeyEvent("tab"))  # activity
    step_p = sheet.handle(KeyEvent("tab"))  # prompts
    assert step_p is not None and step_p.effect is not None
    await step_p.effect()
    f_err = sheet.frame(cols=100)
    assert "timed out" in f_err.empty_message
    assert f_err.rows == ()

    step_r = sheet.handle(KeyEvent("tab"))  # resources
    assert step_r is not None and step_r.effect is not None
    await step_r.effect()
    f_empty = sheet.frame(cols=100)
    assert f_empty.empty_message == "no resources"
    assert f_empty.tabs[3].badge == "0"


@pytest.mark.parametrize("cols", [48, 88, 120])
def test_mcp_sheet_shows_catalog_policy_and_tag_activity(
    monkeypatch: pytest.MonkeyPatch, cols: int
) -> None:
    state = ServerToolCacheState(
        server_name="hf",
        ttl_ms=300_000,
        cache_scope="private",
        fetched_at=100,
        tool_count=4,
        tool_tags={"search": "opaque"},
        model_reuses=38,
        refreshes=2,
        tagged_calls=6,
        stale_rejections=1,
        stale_signals=2,
        last_decision="reused: within server TTL",
    )
    status = ServerStatus(server_name="hf", tool_cache=ToolCacheSnapshot.from_state(state))
    monkeypatch.setattr("fast_agent.ui.live.mcp_inspector.monotonic", lambda: 180)
    sheet = McpServerSheet({"hf": status}, template_expected=False)

    def details() -> str:
        detail = sheet.frame(cols=cols).detail
        assert detail is not None
        assert all(cell_len(line.plain) <= cols for line in detail.lines)
        return " ".join(" ".join(line.plain for line in detail.lines).split())

    sheet.handle(TextEvent("i"))
    connection = details()
    for label in (
        "TTL · private",
        "300000ms",
        "expires in 3m40s",
        "age 1m20s",
        "4 tools",
        "38 model reuses",
        "2 refreshes",
        "reused: within server TTL",
    ):
        assert label in connection
    monkeypatch.setattr("fast_agent.ui.live.mcp_inspector.monotonic", lambda: 401)
    assert "expired" in details()
    sheet.handle(KeyEvent("tab"))
    activity = details()
    for label in ("1/4 tools", "6 tagged calls", "1 rejection", "2 stale signals"):
        assert label in activity
    assert "opaque" not in activity
    sheet.handle(KeyEvent("tab"))
    cache = details()
    for label in (
        "Tool catalog",
        "TTL · private",
        "expired",
        "Model context",
        "Tag activity",
        "1/4 tools",
        "6 calls",
        "2 stale signals",
        "rejected 1",
    ):
        assert label in cache
    assert "opaque" not in cache
    report = render_mcp_report_text({"hf": status}, template_expected=False)
    assert "300000ms" in report and "1/4 tools" in report


@pytest.mark.parametrize(
    ("ttl", "policy", "label"),
    [
        (None, "per connection", "none"),
        (0, "per connection", "0ms"),
    ],
)
def test_mcp_sheet_distinguishes_absent_from_zero_ttl(
    ttl: int | None, policy: str, label: str
) -> None:
    state = ServerToolCacheState(server_name="hf", ttl_ms=ttl, fetched_at=100)
    status = ServerStatus(server_name="hf", tool_cache=ToolCacheSnapshot.from_state(state))
    lines = build_mcp_view_lines("hf", status, tab="connection")
    assert any("cache" in line.plain and policy in line.plain for line in lines)
    assert any("ttlMs" in line.plain and label in line.plain for line in lines)
    assert not any("expired" in line.plain for line in lines)


def _cached_server(name: str) -> ServerStatus:
    return ServerStatus(
        server_name=name,
        tool_cache=ToolCacheSnapshot.from_state(ServerToolCacheState(server_name=name)),
    )


@pytest.mark.asyncio
async def test_startup_failure_inspects_and_copies_stderr_without_fetching() -> None:
    from unittest.mock import AsyncMock

    from fast_agent.ui.sheet_hints import format_hints_plain

    summary = "Error initializing server"
    trace = 'stderr:\nTraceback:\n  File "boot.py", line 1\n    run()\n\n'
    details = f"{summary}\n{trace}" + "界" * 50 + "\n" + "more\n" * 20 + "missing dependency"
    failed = _cached_server("Demo").model_copy(
        update={
            "server_key": "demo-key",
            "is_connected": False,
            "error_message": summary,
            "startup_failure": StartupFailure.from_error(ConnectionError(details)),
            "tools_count": 2,
            "mcp_events_enabled": True,
        }
    )
    copied: list[str] = []

    def copy(text: str, label: str) -> tuple[bool, str]:
        copied.append(text)
        return True, label

    unexpected = AsyncMock(side_effect=AssertionError("inspection must stay local"))
    sheet = McpServerSheet(
        {"Demo": failed, "off": ServerStatus(server_name="off", is_connected=False)},
        reconnect_server=unexpected,
        read_context=unexpected,
        read_tools=unexpected,
        load_events=unexpected,
        copy_fn=copy,
    )
    listing = sheet.frame()
    assert listing.summary == "0/2 connected · 1 failed · 1 offline"
    assert listing.rows[0].meta == f"failed · {summary}"
    assert "r retry" in format_hints_plain(listing.hints)

    await sheet.open_cache()
    step = sheet.handle(KeyEvent("enter"))
    assert step and not step.effect
    frame = sheet.frame(cols=48)
    assert [tab.key for tab in frame.tabs] == ["connection", "activity"]
    assert "r retry" in format_hints_plain(frame.hints)
    assert "d dismiss" in format_hints_plain(frame.hints)
    assert frame.detail
    lines = [line.plain for line in frame.detail.lines]
    assert all(cell_len(line) <= 45 for line in lines)
    text = "\n".join(lines)
    assert trace in text and text.count(summary) == 1
    assert text.count("界") == 50
    sheet.handle(KeyEvent("end"))
    visible = layout_frame(sheet.frame(cols=48), 48, max_rows=16, glyphs=UNICODE_GLYPHS)
    assert any("missing dependency" in line.plain for line, _ in visible)
    sheet.handle(KeyEvent("ctrl_y"))
    assert trace in copied[0] and copied[0].count(summary) == 1
    unexpected.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
async def test_reconnect_replaces_healthy_inspector_row_with_failure(
    error: type[BaseException],
) -> None:
    label = "docs [docs]"
    initial = ServerStatus(server_name=label, server_key="docs", is_connected=True)
    failed = ServerStatus(
        server_name=label,
        server_key="docs",
        is_connected=False,
        startup_failure=StartupFailure.from_error(ConnectionError("went offline")),
    )

    async def reconnect(key: str) -> str:
        assert key == "docs"
        raise error("went offline")

    async def refresh() -> dict[str, ServerStatus]:
        return {label: failed}

    sheet = McpServerSheet({label: initial}, reconnect_server=reconnect, refresh_status=refresh)
    step = sheet.handle(TextEvent("r"))
    assert step and step.effect
    with pytest.raises(error, match="went offline"):
        await step.effect()
    assert "1 failed" in sheet.frame().summary
    disconnect = sheet.handle(TextEvent("d"))
    assert disconnect and disconnect.result == "/mcp disconnect 'docs [docs]'"

    for letter, action in (("d", "disconnect"), ("r", "reconnect")):
        fallback = McpServerSheet({label: initial}).handle(TextEvent(letter))
        assert fallback and fallback.result == f"/mcp {action} 'docs [docs]'"


@pytest.mark.asyncio
async def test_manual_startup_retry_refreshes_diagnostics_then_recovers_by_key() -> None:
    from fast_agent.ui.sheet_hints import format_hints_plain

    attempts: list[str] = []
    failed = ServerStatus(
        server_name="Demo",
        server_key="demo-key",
        is_connected=False,
        error_message="Launch failed",
        startup_failure=StartupFailure.from_error(
            ConnectionError("Launch failed\nstderr: first failure")
        ),
    )

    async def reconnect(key: str) -> str:
        attempts.append(key)
        if len(attempts) == 1:
            raise RuntimeError("still failed")
        return "connected"

    async def refresh() -> dict[str, ServerStatus]:
        if len(attempts) == 1:
            return {
                "Demo": failed.model_copy(
                    update={
                        "startup_failure": StartupFailure.from_error(
                            ConnectionError("Launch failed\nstderr: retry")
                        )
                    }
                )
            }
        return {
            "other": ServerStatus(server_name="other"),
            "Ready": ServerStatus(server_name="Ready", server_key="demo-key", is_connected=True),
        }

    sheet = McpServerSheet({"Demo": failed}, reconnect_server=reconnect, refresh_status=refresh)
    sheet.handle(KeyEvent("enter"))
    sheet.handle(KeyEvent("end"))
    retry = sheet.handle(TextEvent("r"))
    assert retry and retry.effect
    with pytest.raises(RuntimeError, match="still failed"):
        await retry.effect()
    frame = sheet.frame()
    assert frame.detail and frame.detail.scroll == 0
    text = "\n".join(line.plain for line in frame.detail.lines)
    assert "Launch failed" in text and "stderr: retry" in text and "first failure" not in text

    sheet.handle(KeyEvent("escape"))
    retry = sheet.handle(TextEvent("r"))
    assert retry and retry.effect
    await retry.effect()
    assert attempts == ["demo-key", "demo-key"]
    frame = sheet.frame()
    assert frame.rows[frame.cursor].label == "Ready"
    assert "failed" not in frame.summary
    assert "r reconnect" in format_hints_plain(frame.hints)


@pytest.mark.asyncio
async def test_cache_tab_switch_validates_server_before_next_keystroke() -> None:
    async def unexpected(query: ToolsCacheQuery) -> str:
        pytest.fail(f"Cache action for a server with no cache: {query}")

    sheet = McpServerSheet(
        {"one": _cached_server("one"), "other": ServerStatus(server_name="other")},
        cache_action=unexpected,
    )
    await sheet.open_cache()
    host = SheetHost(sheet)
    # A single input batch can switch servers and request the mode picker before a redraw.
    host.handle_event(TextEvent("]m"))
    frame = sheet.frame()
    assert frame.title == "mcp · other"
    assert frame.tabs[frame.active_tab].key == "connection"
    assert "Choose cache mode" not in frame.status
    step = sheet.handle(TextEvent("t"))
    assert step and step.done and step.result == "/tools"
    host.finish(None)


@pytest.mark.asyncio
@pytest.mark.parametrize("removed", [False, True])
async def test_refresh_cancels_mode_picker_if_cache_disappears(removed: bool) -> None:
    async def act(query: ToolsCacheQuery) -> str:
        return "refreshed"

    async def refresh() -> dict[str, ServerStatus]:
        return {} if removed else {"one": ServerStatus(server_name="one")}

    sheet = McpServerSheet({"one": _cached_server("one")}, cache_action=act, refresh_status=refresh)
    await sheet.open_cache()
    step = sheet.handle(KeyEvent("ctrl_r"))
    assert step and step.effect
    sheet.handle(TextEvent("m"))
    await step.effect()
    # Even without a redraw, `t` is now the tools shortcut, not a mode change.
    tools = sheet.handle(TextEvent("t"))
    assert tools and tools.done and tools.result == "/tools"


@pytest.mark.asyncio
async def test_reconnect_keeps_cache_selection_and_reloads_model_context() -> None:
    statuses = {"one": _cached_server("one"), "two": _cached_server("two")}
    reconnected = False

    async def reconnect(server: str) -> None:
        nonlocal reconnected
        assert server == "one"
        reconnected = True

    async def refresh() -> dict[str, ServerStatus]:
        return dict(reversed(statuses.items()))

    async def read_context() -> dict[str, ToolContextCounts]:
        return {
            "one": ToolContextCounts(changed=1) if reconnected else ToolContextCounts(current=1)
        }

    sheet = McpServerSheet(
        statuses, reconnect_server=reconnect, refresh_status=refresh, read_context=read_context
    )
    await sheet.open_cache()
    # Missing Ctrl on Ctrl+D must not disconnect the selected server.
    plain_d = sheet.handle(TextEvent("d"))
    assert plain_d and not plain_d.done and plain_d.effect is None
    step = sheet.handle(TextEvent("r"))
    assert step and step.effect
    await step.effect()
    frame = sheet.frame()
    assert frame.title == "mcp · one"
    assert frame.detail and any(
        line.plain.split() == ["changed", "1"] for line in frame.detail.lines
    )


@pytest.mark.asyncio
async def test_completed_cache_action_resets_intervening_feedback_severity() -> None:
    async def act(query: ToolsCacheQuery) -> str:
        sheet.handle(KeyEvent("ctrl_y"))
        assert sheet.frame().status_kind == "error"
        return "refreshed"

    sheet = McpServerSheet(
        {"one": _cached_server("one")},
        cache_action=act,
        copy_fn=lambda text, label: (False, "clipboard unavailable"),
    )
    await sheet.open_cache()
    step = sheet.handle(KeyEvent("ctrl_r"))
    assert step and step.effect
    await step.effect()
    frame = sheet.frame()
    assert frame.status == "refreshed" and frame.status_kind == "info"


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation_failed", [False, True])
async def test_cache_reload_error_does_not_replace_mutation_result(mutation_failed: bool) -> None:
    async def act(query: ToolsCacheQuery) -> str:
        if mutation_failed:
            raise RuntimeError("permission denied")
        return "disk entry cleared"

    async def refresh() -> dict[str, ServerStatus]:
        raise RuntimeError("status offline")

    sheet = McpServerSheet({"one": _cached_server("one")}, cache_action=act, refresh_status=refresh)
    await sheet.open_cache()
    step = sheet.handle(KeyEvent("ctrl_d"))
    assert step and step.effect
    if mutation_failed:
        with pytest.raises(RuntimeError, match="permission denied") as exc:
            await step.effect()
        sheet.on_effect_error(exc.value)
        frame = sheet.frame()
        assert frame.status_kind == "error" and "permission denied" in frame.status
    else:
        await step.effect()
        frame = sheet.frame()
        assert frame.status_kind == "warning"
        assert "disk entry cleared" in frame.status and "diagnostics refresh failed" in frame.status
    sheet.handle(KeyEvent("down"))  # Clear the transient status.
    detail = sheet.frame().detail
    assert detail and any("status offline" in line.plain for line in detail.lines)
    assert not any("disk entry" in line.plain for line in detail.lines)


@pytest.mark.asyncio
async def test_server_tools_are_read_only_and_ignore_late_results() -> None:
    from fast_agent.ui.tool_capabilities import ToolEntry

    reads: list[str] = []
    copied: list[str] = []

    async def read_tools(key: str) -> tuple[ToolEntry, ...]:
        reads.append(key)
        if key == "empty":
            return ()
        if key == "broken":
            raise RuntimeError("catalog missing")
        return tuple(
            ToolEntry(
                tier="searchable",
                name=f"{key}__{name}",
                python_name=name,
                source=key,
                description=f"Read {name} from {key}",
                stub=f"def {name}() -> str: ...",
                stub_tokens=23,
                context_tokens=0,
                seen=name == "second",
                deferred=True,
                discovered=True,
                in_draft=False,
                call_count=3 if name == "first" else 0,
            )
            for name in ("first", "second")
        )

    sheet = McpServerSheet(
        {
            "one": ServerStatus(server_name="one", tools_count=2),
            "two": ServerStatus(server_name="two", server_key="internal", tools_count=2),
            "empty": ServerStatus(server_name="empty", tools_count=5),
            "broken": ServerStatus(server_name="broken", tools_count=1),
            "other": ServerStatus(server_name="other"),
        },
        read_tools=read_tools,
        copy_fn=lambda text, label: (copied.append(text), (True, label))[1],
        is_turn_active=lambda: True,
    )
    sheet.handle(KeyEvent("enter"))
    assert sheet.frame().tabs[-1].badge == "2"
    sheet.handle(KeyEvent("tab"))
    assert not reads
    first = sheet.handle(KeyEvent("tab"))
    assert first and first.effect
    assert sheet.frame().empty_message == "loading…"
    second = sheet.handle(TextEvent("]"))
    assert second and second.effect
    await second.effect()
    await first.effect()
    assert reads == ["internal", "one"]
    frame = sheet.frame()
    assert frame.tabs[frame.active_tab].key == "tools"
    assert [r.label for r in frame.rows] == ["first", "second"]
    assert all(r.marked is None and r.depth == 0 for r in frame.rows)
    rendered = layout_frame(frame, 120, max_rows=20)
    first_row = next(
        line.plain.split("│")[0] for line, _ in rendered if "first" in line.plain.split("│")[0]
    )
    assert "×3  ○" in first_row and "+23" in first_row and "☐" not in first_row
    sheet.handle(KeyEvent("ctrl_f"))
    assert [r.label for r in sheet.frame().rows] == ["second"]
    assert sheet.frame().tabs[frame.active_tab].badge == "1/2 · in context"
    sheet.handle(KeyEvent("ctrl_y"))
    assert copied.pop() == "def second() -> str: ..."
    sheet.handle(KeyEvent("ctrl_f"))
    assert [r.label for r in sheet.frame().rows] == ["first"]
    sheet.handle(KeyEvent("ctrl_f"))
    assert [r.label for r in sheet.frame().rows] == ["first"]
    sheet.handle(KeyEvent("ctrl_f"))
    sheet.handle(KeyEvent("down"))
    detail = sheet.frame().detail
    assert detail
    text = "\n".join(line.plain for line in detail.lines)
    assert "def second()" in text and "Read second from internal" in text
    assert "In context" in text and "retained history" in text
    sheet.handle(KeyEvent("ctrl_y"))
    assert copied == ["def second() -> str: ..."]
    step = sheet.handle(KeyEvent("enter"))
    assert step and not step.done and sheet.frame().detail is None
    sheet.handle(TextEvent(" "))
    assert sheet.frame().detail is not None
    step = sheet.handle(TextEvent("t"))
    assert step and step.result == "/tools"

    for expected in ("no tools", "catalog missing"):
        step = sheet.handle(TextEvent("]"))
        assert step and step.effect
        await step.effect()
        frame = sheet.frame()
        assert not frame.rows and expected in frame.empty_message
        assert frame.detail is None
        if expected == "no tools":
            assert frame.tabs[frame.active_tab].badge == "0"
    sheet.handle(TextEvent("]"))
    frame = sheet.frame()
    assert frame.tabs[frame.active_tab].key == "connection"
    assert "tools" not in {tab.key for tab in frame.tabs}


@pytest.mark.asyncio
async def test_server_tools_keep_selection_during_refresh_and_reconnect() -> None:
    from fast_agent.ui.tool_capabilities import ToolEntry

    names = ["first", "second", "third"]
    statuses = {"docs": ServerStatus(server_name="docs", tools_count=len(names))}

    async def read_tools(key: str) -> tuple[ToolEntry, ...]:
        return tuple(
            ToolEntry(
                tier="sent",
                name=name,
                python_name=None,
                source=key,
                description="",
                stub=name,
                stub_tokens=0,
                context_tokens=10,
                seen=False,
                deferred=False,
                discovered=False,
                in_draft=False,
            )
            for name in names
        )

    async def reconnect(key: str) -> None:
        names.reverse()

    async def refresh_status() -> dict[str, ServerStatus]:
        return statuses

    sheet = McpServerSheet(
        statuses, read_tools=read_tools, reconnect_server=reconnect, refresh_status=refresh_status
    )
    sheet.handle(KeyEvent("enter"))
    sheet.handle(KeyEvent("tab"))
    step = sheet.handle(KeyEvent("tab"))
    assert step and step.effect
    await step.effect()
    sheet.handle(KeyEvent("end"))

    def selected() -> str:
        frame = sheet.frame()
        assert frame.cursor >= 0
        return frame.rows[frame.cursor].label

    assert selected() == "third"
    step = sheet.handle(KeyEvent("ctrl_r"))
    assert step and step.effect
    # The host redraws before the effect runs. Keep the previous snapshot visible.
    assert selected() == "third"
    await step.effect()
    assert selected() == "third"

    step = sheet.handle(TextEvent("r"))
    assert step and step.effect
    await step.effect()
    assert selected() == "third" and sheet.frame().cursor == 0
