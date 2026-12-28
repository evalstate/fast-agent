"""Phase 8 behaviour tests: transient MCP tool progress on running tool lines in live mode."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from fast_agent.core.logging.events import Event
from fast_agent.core.logging.progress_payloads import build_progress_payload
from fast_agent.event_progress import ProgressAction
from fast_agent.ui.live.display_adapter import LiveProgressBusListener
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_item_parts, render_minimal_machinery_rollup
from fast_agent.ui.live.status_bar import format_tool_progress
from fast_agent.ui.live.widgets import SandboxCellWidget, ToolRowWidget

if TYPE_CHECKING:
    from fast_agent.ui.live.styles import DisclosureLevel


def _tool_progress_event(
    *,
    tool_name: str,
    server_name: str,
    tool_use_id: str | None,
    tool_call_id: str = "agg-call-1",
    progress: float | None = None,
    total: float | None = None,
    details: str | None = "",
    tool_event: str | None = None,
    tool_terminal: bool = False,
) -> Event:
    return Event(
        type="info",
        namespace="fast_agent.mcp.mcp_aggregator",
        message="Tool progress update",
        data={
            "data": build_progress_payload(
                action=ProgressAction.TOOL_PROGRESS,
                tool_name=tool_name,
                server_name=server_name,
                agent_name="agent",
                tool_call_id=tool_call_id,
                tool_use_id=tool_use_id,
                tool_event=tool_event,
                progress=progress,
                total=total,
                details=details,
                tool_terminal=tool_terminal if tool_terminal else None,
            )
        },
    )


def _rendered_lines(item, *, detail: DisclosureLevel, cols: int = 120) -> list[str]:
    parts = render_item_parts(item, cols=cols, detail=detail, no_color=True, show_chevron=False)
    return [line for part in parts for line in part.text.plain.splitlines()]


def _rollup_lines(items, *, cols: int = 120) -> list[str]:
    rows = render_minimal_machinery_rollup(items, cols=cols, no_color=True)
    return [row.plain for row in rows]


@pytest.mark.asyncio
async def test_direct_mcp_tool_progress_replaces_in_place_and_clears_on_terminal_or_finish() -> (
    None
):
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    listener = LiveProgressBusListener(store=store, reducer=reducer)

    notifications = 0

    def _on_notify(_version: int) -> None:
        nonlocal notifications
        notifications += 1

    store.subscribe(_on_notify)

    reducer.begin_turn("generate an image", agent_name="agent")
    row = reducer.start_tool_call(
        "Z_Image_Turbo_generate_image",
        {"prompt": "sunset"},
        tool_use_id="call_direct_1",
        server_name="huggingface_co",
    )
    assert row is not None
    notifications = 0

    await listener.handle_event(
        _tool_progress_event(
            tool_name="Z_Image_Turbo_generate_image",
            server_name="huggingface_co",
            tool_use_id="call_direct_1",
            progress=4.0,
            total=9.0,
            details="Diffusing…",
        )
    )
    assert notifications == 1

    for mode in ("minimal", "calm", "detail"):
        lines = _rendered_lines(row, detail=mode)
        assert len(lines) == 1
        assert "huggingface_co.Z_Image_Turbo_generate_image" in lines[0]
        assert "4/9 · Diffusing…" in lines[0]
        # Must not duplicate the tool name from convert_log_event's prefixed details.
        assert "Z_Image_Turbo_generate_image - Diffusing" not in lines[0]

    rollup = _rollup_lines([row])
    assert len(rollup) == 1
    assert "4/9 · Diffusing…" in rollup[0]

    # Duplicate update does not trigger redundant notify.
    await listener.handle_event(
        _tool_progress_event(
            tool_name="Z_Image_Turbo_generate_image",
            server_name="huggingface_co",
            tool_use_id="call_direct_1",
            progress=4.0,
            total=9.0,
            details="Diffusing…",
        )
    )
    assert notifications == 1

    # Second update replaces the first in place without appending lines.
    await listener.handle_event(
        _tool_progress_event(
            tool_name="Z_Image_Turbo_generate_image",
            server_name="huggingface_co",
            tool_use_id="call_direct_1",
            progress=7.0,
            total=9.0,
            details="Upscaling…",
        )
    )
    assert notifications == 2
    lines = _rendered_lines(row, detail="calm")
    assert len(lines) == 1
    assert "7/9 · Upscaling…" in lines[0]
    assert "4/9" not in lines[0]
    assert "Diffusing" not in lines[0]

    # Terminal TOOL_PROGRESS event clears transient progress immediately.
    await listener.handle_event(
        _tool_progress_event(
            tool_name="Z_Image_Turbo_generate_image",
            server_name="huggingface_co",
            tool_use_id="call_direct_1",
            details="completed",
            tool_terminal=True,
        )
    )
    assert row.progress_current is None
    assert row.progress_total is None
    assert row.progress_message is None
    lines_after_terminal = _rendered_lines(row, detail="calm")
    assert "7/9" not in lines_after_terminal[0]
    assert "Upscaling" not in lines_after_terminal[0]

    # Re-apply progress then finish_tool_call -> completion clears progress & renders clean ✓ line.
    await listener.handle_event(
        _tool_progress_event(
            tool_name="Z_Image_Turbo_generate_image",
            server_name="huggingface_co",
            tool_use_id="call_direct_1",
            progress=9.0,
            total=9.0,
            details="Finalizing",
        )
    )
    reducer.finish_tool_call("call_direct_1", result_text="saved image.png", duration_ms=1200)
    assert row.progress_current is None
    assert row.progress_total is None
    assert row.progress_message is None
    for mode in ("minimal", "calm", "detail"):
        joined = "\n".join(_rendered_lines(row, detail=mode))
        assert "9/9" not in joined
        assert "Finalizing" not in joined


@pytest.mark.asyncio
async def test_sandbox_child_call_progress_across_minimal_calm_detail_and_completion() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    listener = LiveProgressBusListener(store=store, reducer=reducer)

    reducer.begin_turn("run sandbox image gen", agent_name="agent")
    cell = reducer.start_sandbox_cell(
        "outer_call_1",
        code='await huggingface_co_Z_Image_Turbo_generate_image(prompt="cat")',
        agent_name="agent",
    )
    child = reducer.start_sandbox_child_call(
        "outer_call_1:1",
        "Z_Image_Turbo_generate_image",
        {"prompt": "cat"},
        server_name="huggingface_co",
        parent_tool_use_id="outer_call_1",
    )

    await listener.handle_event(
        _tool_progress_event(
            tool_name="Z_Image_Turbo_generate_image",
            server_name="huggingface_co",
            tool_use_id="outer_call_1:1",
            tool_call_id="agg-internal-99",
            progress=4.0,
            total=9.0,
            details="Diffusing…",
        )
    )

    assert child.progress_current == 4.0
    assert child.progress_total == 9.0
    assert child.progress_message == "Diffusing…"

    # Minimal mode collapsed rollup row shows the running child's progress.
    minimal_rollup = _rollup_lines([cell])
    assert len(minimal_rollup) == 1
    assert "huggingface_co.Z_Image_Turbo_generate_image" in minimal_rollup[0]
    assert "4/9 · Diffusing…" in minimal_rollup[0]

    # Minimal, calm, and detail render_item_parts all reflect the progress on the running line.
    minimal_parts = _rendered_lines(cell, detail="minimal")
    assert any("4/9 · Diffusing…" in ln for ln in minimal_parts)

    for mode in ("calm", "detail"):
        mode_lines = _rendered_lines(cell, detail=mode)
        child_lines = [ln for ln in mode_lines if "Z_Image_Turbo_generate_image" in ln]
        assert any("4/9 · Diffusing…" in ln for ln in child_lines)

    # Second update replaces the first.
    await listener.handle_event(
        _tool_progress_event(
            tool_name="Z_Image_Turbo_generate_image",
            server_name="huggingface_co",
            tool_use_id="outer_call_1:1",
            tool_call_id="agg-internal-99",
            progress=8.0,
            total=9.0,
            details="Decoding VAE",
        )
    )
    calm_joined = "\n".join(_rendered_lines(cell, detail="calm"))
    assert "8/9 · Decoding VAE" in calm_joined
    assert "4/9" not in calm_joined
    assert "Diffusing" not in calm_joined

    # Finishing the child call removes progress completely.
    reducer.finish_sandbox_child_call("outer_call_1:1", result_text="done", duration_ms=1500)
    assert child.progress_current is None
    assert child.progress_total is None
    assert child.progress_message is None
    for mode in ("minimal", "calm", "detail"):
        joined = "\n".join(_rendered_lines(cell, detail=mode))
        assert "8/9" not in joined
        assert "Decoding VAE" not in joined
    assert "8/9" not in "\n".join(_rollup_lines([cell]))


@pytest.mark.asyncio
async def test_no_total_no_message_mcp_task_and_unknown_call_id() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    listener = LiveProgressBusListener(store=store, reducer=reducer)

    notifications = 0

    def _on_notify(_version: int) -> None:
        nonlocal notifications
        notifications += 1

    store.subscribe(_on_notify)
    reducer.begin_turn("check edge cases", agent_name="agent")
    row = reducer.start_tool_call(
        "long_job",
        {},
        tool_use_id="call_edge_1",
        server_name="worker_srv",
    )
    assert row is not None
    notifications = 0

    # Unknown call id is ignored and does not notify.
    await listener.handle_event(
        _tool_progress_event(
            tool_name="ghost_tool",
            server_name="worker_srv",
            tool_use_id="call_unknown_999",
            progress=1.0,
            total=5.0,
            details="ignored",
        )
    )
    assert notifications == 0

    # No total + message (also mirrors mcp_task poll updates): shows message only, not poll count.
    await listener.handle_event(
        _tool_progress_event(
            tool_name="long_job",
            server_name="worker_srv",
            tool_use_id="call_edge_1",
            progress=3.0,
            total=None,
            details="working: indexing shard\nline2",
            tool_event="mcp_task",
        )
    )
    assert notifications == 1
    line = _rendered_lines(row, detail="calm")[0]
    assert "working: indexing shard line2" in line
    assert "3 ·" not in line

    # No total + no message: shows bare current value.
    await listener.handle_event(
        _tool_progress_event(
            tool_name="long_job",
            server_name="worker_srv",
            tool_use_id="call_edge_1",
            progress=5.0,
            total=None,
            details="",
        )
    )
    line_bare = _rendered_lines(row, detail="calm")[0]
    assert line_bare.endswith(" · 5")

    # Total + no message: shows fraction only.
    await listener.handle_event(
        _tool_progress_event(
            tool_name="long_job",
            server_name="worker_srv",
            tool_use_id="call_edge_1",
            progress=2.0,
            total=8.0,
            details="",
        )
    )
    line_frac = _rendered_lines(row, detail="calm")[0]
    assert line_frac.endswith(" · 2/8")

    # Progress arriving after failure is ignored.
    reducer.finish_tool_call("call_edge_1", is_error=True, result_text="boom")
    notifications = 0
    await listener.handle_event(
        _tool_progress_event(
            tool_name="long_job",
            server_name="worker_srv",
            tool_use_id="call_edge_1",
            progress=3.0,
            total=8.0,
            details="late",
        )
    )
    assert notifications == 0
    assert row.progress_current is None
    assert "late" not in "\n".join(_rendered_lines(row, detail="calm"))


def test_format_tool_progress_numeric_and_truncation_rules() -> None:
    assert format_tool_progress(4.0, 9.0, "Diffusing…") == "4/9 · Diffusing…"
    assert format_tool_progress(0.45, 1.0, "Encoding") == "45% · Encoding"
    assert format_tool_progress(42.0, 100.0, "Downloading") == "42% · Downloading"
    assert format_tool_progress(1.5, 4.0, "Sampling") == "38% · Sampling"
    assert format_tool_progress(4.0, None, "Working") == "Working"
    assert format_tool_progress(4.0, None, None) == "4"
    assert format_tool_progress(None, None, "Queued") == "Queued"
    assert format_tool_progress(None, None, None) is None

    long_msg = "x" * 100
    formatted = format_tool_progress(1, 2, long_msg, max_message_len=20)
    assert formatted is not None
    assert formatted.startswith("1/2 · ")
    assert formatted.endswith("…")
    assert len(formatted) <= len("1/2 · ") + 20


def test_workbench_widget_state_keys_track_progress_updates() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("workbench check", agent_name="agent")

    row = reducer.start_tool_call("gen", {}, tool_use_id="wb_1", server_name="hf")
    assert row is not None
    tool_widget = ToolRowWidget(row, disclosure="calm")
    k0 = tool_widget._state_key(focused=False)
    reducer.update_tool_progress("wb_1", progress=2.0, total=5.0, message="Step 2")
    k1 = tool_widget._state_key(focused=False)
    assert k1 != k0

    cell = reducer.start_sandbox_cell("wb_sbx", code="await gen()", agent_name="agent")
    reducer.start_sandbox_child_call(
        "wb_sbx:1", "gen", {}, server_name="hf", parent_tool_use_id="wb_sbx"
    )
    sbx_widget = SandboxCellWidget(cell, disclosure="detail")
    sk0 = sbx_widget._state_key(focused=False)
    reducer.update_tool_progress("wb_sbx:1", progress=3.0, total=6.0, message="Diffusing")
    sk1 = sbx_widget._state_key(focused=False)
    assert sk1 != sk0
    assert "3/6 · Diffusing" in sbx_widget._render_calls().plain
