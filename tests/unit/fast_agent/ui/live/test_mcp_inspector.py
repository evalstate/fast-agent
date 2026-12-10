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
from fast_agent.mcp.tasks_manager import TaskServerSnapshot
from fast_agent.mcp.transport_tracking import (
    ChannelSnapshot,
    DiscoverySnapshot,
    TransportSnapshot,
)
from fast_agent.ui.live.mcp_inspector import (
    INSPECT_WIDTH,
    build_mcp_inspection,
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


def test_mcp_server_sheet_responsive_widths_and_ansi16_discipline() -> None:
    statuses = _make_full_nuance_statuses()
    sheet = McpServerSheet(statuses, template_expected=False)
    frame = sheet.frame()
    assert frame.summary == "3/4 connected · 1 attention · 1 offline"
    assert frame.detail is None
    assert frame.tall is False

    # Normal full-width menu
    for cols in (110, 96, 72, 44):
        laid_out = layout_frame(frame, cols, max_rows=24, glyphs=UNICODE_GLYPHS, no_color=False)
        texts = [ln for ln, _ in laid_out]
        assert all(cell_len(ln.plain) <= cols for ln in texts), f"Overflow at {cols} cols"
        ansi = export_ansi16_lines(texts, cols=cols)
        assert "38;2;" not in ansi
        assert "48;2;" not in ansi
        joined = "\n".join(ln.plain for ln in texts)
        assert "github" in joined
        assert "linear" in joined

    # Full-pane activity view ('a') uses the whole pane without a split divider
    sheet.handle(TextEvent("a"))
    act_frame = sheet.frame()
    assert act_frame.rows == ()
    assert act_frame.detail is not None
    assert act_frame.tall is True
    assert act_frame.title == "mcp · github"
    for cols in (110, 96, 72, 48):
        laid_out = layout_frame(act_frame, cols, max_rows=28, glyphs=UNICODE_GLYPHS, no_color=False)
        texts = [ln for ln, _ in laid_out]
        assert all(cell_len(ln.plain) <= cols for ln in texts), f"Overflow at {cols} cols"
        ansi = export_ansi16_lines(texts, cols=cols)
        assert "38;2;" not in ansi
        assert "48;2;" not in ansi
        joined = "\n".join(ln.plain for ln in texts)
        assert "│" not in joined
        assert "connection" in joined
        assert "channels" in joined


def test_mcp_inspector_ascii_no_color_distinct_bucket_glyphs() -> None:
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


@pytest.mark.asyncio
async def test_mcp_server_sheet_keys_navigation_copy_and_print() -> None:
    statuses = _make_full_nuance_statuses()
    copied: list[tuple[str, str]] = []
    sheet = McpServerSheet(
        statuses,
        template_expected=False,
        copy_fn=lambda text, label: (copied.append((text, label)), (True, f"copied {label}"))[1],
    )

    # Opens in calm full-width menu mode (no split pane)
    f0 = sheet.frame()
    assert f0.detail is None
    assert f0.rows[0].label == "github"

    # Unfolding modern server suppresses 'ping: 0 ok / 0 fail' and tags activity row with 'a →'
    sheet.handle(KeyEvent("enter"))
    f_exp = sheet.frame()
    act_rows = [r for r in f_exp.rows if r.key.startswith("srv:github:") and r.label == "activity"]
    assert len(act_rows) == 1
    assert "ping:" not in act_rows[0].meta
    assert "tools/call 8" in act_rows[0].meta
    assert act_rows[0].trail == "a →"

    # Moving onto 'activity' child row and pressing Enter opens full-pane activity view
    for _ in range(len(f_exp.rows)):
        cur_row = sheet.frame().rows[sheet.frame().cursor]
        if cur_row.label == "activity":
            break
        sheet.handle(KeyEvent("down"))
    sheet.handle(KeyEvent("enter"))

    f_act = sheet.frame()
    assert f_act.rows == ()
    assert f_act.detail is not None
    assert f_act.title == "mcp · github"
    assert f_act.detail.scroll == 0

    # Tab jumps across section anchors and Shift+Tab jumps back
    sheet.handle(KeyEvent("tab"))
    d1 = sheet.frame().detail
    assert d1 is not None and d1.scroll > 0
    sheet.handle(KeyEvent("shift_tab"))
    d2 = sheet.frame().detail
    assert d2 is not None and d2.scroll == 0

    # Up/Down/PageDown scroll inside full-pane activity view; ']' cycles to next server
    sheet.handle(KeyEvent("down"))
    d_down = sheet.frame().detail
    assert d_down is not None and d_down.scroll == 1
    sheet.handle(KeyEvent("pagedown"))
    d3 = sheet.frame().detail
    assert d3 is not None and d3.scroll > 1

    sheet.handle(TextEvent("]"))
    f_linear = sheet.frame()
    assert f_linear.title == "mcp · linear"
    assert f_linear.detail is not None and f_linear.detail.scroll == 0

    # Ctrl+Y copies selected server's plain diagnostics from inside activity view
    sheet.handle(KeyEvent("ctrl_y"))
    assert len(copied) == 1
    assert copied[0][1] == "linear diagnostics"
    assert "linear-mcp 0.9.2" in copied[0][0]
    assert sheet.frame().status == "copied linear diagnostics"

    # 'a' or Esc returns cleanly to normal menu (does not exit sheet)
    step_back = sheet.handle(KeyEvent("escape"))
    assert step_back is not None and not step_back.done
    assert sheet.frame().detail is None
    assert sheet.frame().rows

    # Pressing 'a' from normal menu opens full-pane activity view directly
    sheet.handle(TextEvent("a"))
    assert sheet.frame().detail is not None
    assert sheet.frame().title == "mcp · linear"
    sheet.handle(TextEvent("a"))
    assert sheet.frame().detail is None

    # 'p' returns @print:<srv>; 'd' returns /mcp disconnect <srv>
    step_p = sheet.handle(TextEvent("p"))
    assert step_p is not None and step_p.done and step_p.result == "@print:linear"

    step_d = sheet.handle(TextEvent("d"))
    assert step_d is not None and step_d.done and step_d.result == "/mcp disconnect linear"
