"""Status-bar contracts: protected idle conduit gauge, evicted badges, and active step detail."""

from __future__ import annotations

import asyncio
import io
import time
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from fast_agent.mcp.stdio_startup import StdioStartupProgress
from fast_agent.ui.live.animation import TV_SWITCH_OFF_TICKS
from fast_agent.ui.live.model import (
    AssistantProseItem,
    BackgroundTaskSnapshot,
    ElicitationSheetRequest,
    SessionActivityStore,
    ToolRowItem,
    TurnRecord,
    UserPromptItem,
    WorldStateSnapshot,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.status_bar import (
    format_stdio_retry_status,
    render_shortcuts_card,
    render_startup_status_bar,
    render_status_bar,
)
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.styles import (
    ASCII_GLYPHS,
    UNICODE_GLYPHS,
    render_conduit_context_gauge,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp

if TYPE_CHECKING:
    from rich.text import Text

WINDOW = 200_000


def _world(pct: float | None, *, trigger: float = 0.85, auto: bool = True) -> WorldStateSnapshot:
    return WorldStateSnapshot(
        model="claude-sonnet-4-6",
        context_used_pct=pct,
        context_window_max=WINDOW,
        compaction_trigger_tokens=int(WINDOW * trigger),
        compaction_auto=auto,
    )


def _style_at(text: Text, index: int) -> str:
    for span in text.spans:
        if span.start <= index < span.end:
            return str(span.style)
    return ""


def _conduit(bar: Text) -> str:
    plain = bar.plain
    return plain[1 : plain.index(UNICODE_GLYPHS.conduit_border_right)]


def _bar(world: WorldStateSnapshot, *, cols: int = 110, **kwargs: object) -> Text:
    return render_status_bar(world, cols=cols, glyphs=UNICODE_GLYPHS, no_color=False, **kwargs)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("pct", "expected"),
    [
        (0.0, "⠀⠀⠀⠀⠀⢸⠀"),
        (13.0, "⠶⠀⠀⠀⠀⢸⠀"),
        (45.0, "⠶⠶⠶⠀⠀⢸⠀"),
        (68.0, "⠶⠶⠶⠶⠶⢸⠀"),
        (80.0, "⠶⠶⠶⠶⠶⢾⠀"),
        (100.0, "⠶⠶⠶⠶⠶⢾⠶"),
    ],
)
def test_gauge_cells_with_85_percent_trigger(pct: float, expected: str) -> None:
    assert render_conduit_context_gauge(_world(pct), cells=7).plain == expected


@pytest.mark.parametrize(
    ("pct", "expected"),
    [
        (0.0, "⠀⠀⠀⢸⠀⠀⠀"),
        (13.0, "⠶⠀⠀⢸⠀⠀⠀"),
        (45.0, "⠶⠶⠶⢸⠀⠀⠀"),
        (68.0, "⠶⠶⠶⢾⠶⠀⠀"),
        (80.0, "⠶⠶⠶⢾⠶⠆⠀"),
        (100.0, "⠶⠶⠶⢾⠶⠶⠶"),
    ],
)
def test_gauge_cells_with_50_percent_trigger(pct: float, expected: str) -> None:
    assert render_conduit_context_gauge(_world(pct, trigger=0.5), cells=7).plain == expected


def test_gauge_narrow_ascii_and_no_post_variants() -> None:
    assert render_conduit_context_gauge(_world(45.0), cells=4).plain == "⠶⠶⠀⡇"
    assert render_conduit_context_gauge(_world(45.0, auto=False), cells=7).plain == "⠶⠶⠶⠀⠀⠀⠀"

    def ascii_gauge(pct: float, cells: int) -> str:
        return render_conduit_context_gauge(_world(pct), cells=cells, ascii_mode=True).plain

    assert ascii_gauge(0.0, 5) == "    |"
    assert ascii_gauge(45.0, 5) == "==  |"
    assert ascii_gauge(100.0, 5) == "====="
    assert ascii_gauge(45.0, 3) == "= |"


def test_gauge_blank_only_when_window_and_usage_unknown() -> None:
    unknown = WorldStateSnapshot(model="m")
    assert render_conduit_context_gauge(unknown, cells=7).plain == " " * 7

    fresh = WorldStateSnapshot(model="m", context_window_max=WINDOW)
    assert render_conduit_context_gauge(fresh, cells=7).plain == "⠀⠀⠀⠀⠀⢸⠀"

    from_tokens = WorldStateSnapshot(
        model="m", context_window_max=WINDOW, context_tokens_used=WINDOW // 2
    )
    assert render_conduit_context_gauge(from_tokens, cells=7).plain == "⠶⠶⠶⠆⠀⢸⠀"


def test_gauge_colour_tracks_headroom_relative_to_compaction_trigger() -> None:
    # 45% of window is 53% of an 85% trigger: calm fill, fainter post, muted empties.
    normal = render_conduit_context_gauge(_world(45.0), cells=7, no_color=False)
    assert _style_at(normal, 0) == "dim"
    assert _style_at(normal, 4) == "dim"
    assert _style_at(normal, 5) == "dim bright_black"

    # 68% of window is 80% of the trigger: everything warns.
    warn = render_conduit_context_gauge(_world(68.0), cells=7, no_color=False)
    assert {_style_at(warn, i) for i in (0, 5)} == {"dim yellow"}

    # 82% of window is 96% of the trigger: everything is critical.
    critical = render_conduit_context_gauge(_world(82.0), cells=7, no_color=False)
    assert {_style_at(critical, i) for i in (0, 5)} == {"dim red"}

    # The same 45% is critical against a 45% trigger: severity is relative, not absolute.
    relative = render_conduit_context_gauge(_world(45.0, trigger=0.45), cells=7, no_color=False)
    assert _style_at(relative, 0) == "dim red"


def test_merged_fill_and_post_cell_uses_fill_style() -> None:
    gauge = render_conduit_context_gauge(_world(80.0), cells=7, no_color=False)
    assert gauge.plain[5] == "⢾"
    assert _style_at(gauge, 5) == _style_at(gauge, 0) == "dim yellow"


def test_idle_conduit_keeps_gauge_under_external_wake() -> None:
    world = _world(45.0)
    baseline = _conduit(_bar(world))
    assert baseline == "⠶⠶⠶⠀⠀⢸⠀"

    world.external_wake_active = True
    world.external_wake_summary = "impl-mcp, impl-a2a"
    world.external_wake_count = 2
    world.external_wake_since = time.monotonic() - 459.4
    bar = _bar(world)
    assert _conduit(bar) == baseline
    assert "⧗ impl-mcp, impl-a2a · 7m39s" in bar.plain

    # Too narrow for the summary: a compact count chip survives outside the conduit.
    tight = _bar(world, cols=38)
    assert "⧗ 2" in tight.plain
    assert "impl-mcp" not in tight.plain
    assert "⧗" not in _conduit(tight)

    ascii_bar = render_status_bar(world, cols=110, glyphs=ASCII_GLYPHS, no_color=True).plain
    assert ascii_bar.startswith("[==  |] ")
    assert ".. impl-mcp, impl-a2a . 7m39s" in ascii_bar


def test_idle_conduit_keeps_gauge_with_background_shells() -> None:
    world = _world(45.0)
    for idx in range(2):
        world.background_tasks[f"sh{idx}"] = BackgroundTaskSnapshot(
            task_id=f"sh{idx}", kind="shell_process", label=f"sh{idx}"
        )
    bar = _bar(world)
    assert _conduit(bar) == "⠶⠶⠶⠀⠀⢸⠀"
    assert "▷ 2" in bar.plain
    assert "> 2" in render_status_bar(world, cols=110, glyphs=ASCII_GLYPHS, no_color=True).plain

    # The chip is ambient: it is dropped rather than squeezing the model label.
    tight = _bar(world, cols=30)
    assert "▷" not in tight.plain
    assert "claude-sonnet-4-6" in tight.plain


def test_idle_conduit_keeps_gauge_during_elicitation() -> None:
    world = _world(45.0)
    request = ElicitationSheetRequest(
        request_id="r1", server_name="github", agent_name="agent", message="token?"
    )
    bar = _bar(world, active_elicitation=request)
    assert _conduit(bar) == "⠶⠶⠶⠀⠀⢸⠀"
    assert "▕ ◆ github needs input · claude-sonnet-4-6" in bar.plain
    assert _style_at(bar, bar.plain.index("◆")) == "reverse yellow"

    tight = _bar(world, cols=34, active_elicitation=request)
    assert "◆ github needs input" in tight.plain
    assert "claude-sonnet-4-6" not in tight.plain


def test_startup_snow_changes_texture_without_pulsing_or_moving_the_model() -> None:
    world = _world(45.0)

    def loading(elapsed: float) -> Text:
        return render_startup_status_bar(
            world,
            cols=100,
            elapsed=elapsed,
            status="Connecting tools",
            glyphs=UNICODE_GLYPHS,
            no_color=False,
        )

    first = loading(0)
    assert _conduit(first) == _conduit(loading(0.04))
    # These times share a frame even though the ramp crosses a dot boundary.
    assert _conduit(loading(2.15)) == _conduit(loading(2.198))
    snow = {_conduit(loading(t)) for t in (0, 0.06, 0.12, 1.55, 1.99)}
    assert len(snow) == 5
    assert "cyan" in _style_at(first, 1)
    assert "connecting tools" not in loading(1.99).plain
    slow = loading(2)
    assert "connecting tools" in slow.plain
    assert "yellow" not in _style_at(slow, slow.plain.index("connecting tools"))
    assert first.plain.index("enter queue") == slow.plain.index("enter queue")
    ready = _bar(world, cols=100)
    assert first.plain.index(world.model) == ready.plain.index(world.model)
    assert _conduit(first) != _conduit(ready)


@pytest.mark.parametrize("cols", [40, 100])
@pytest.mark.parametrize(
    ("elapsed", "density"),
    [(0, 0.30), (2, 0.30), (5.5, 0.525), (9, 0.75), (15, 0.75)],
)
def test_startup_snow_density_ramps_and_holds(cols: int, elapsed: float, density: float) -> None:
    bar = render_startup_status_bar(
        _world(None), cols=cols, elapsed=elapsed, status="Starting agent", glyphs=UNICODE_GLYPHS
    )
    frame = _conduit(bar)
    dots = sum((ord(ch) - 0x2800).bit_count() for ch in frame if ch != " ")
    assert dots == round(len(frame) * 8 * density)


def test_stdio_status_respects_individual_clocks_and_interactive_priority() -> None:
    world = _world(None)
    world.phase = "waiting"
    world.phase_detail = "Connecting tools"
    now = time.monotonic()
    first = StdioStartupProgress("local", now - 7, handshake="discovery")
    second = StdioStartupProgress("new", now - 2, handshake="initializing")
    world.stdio_startups = (first, second)

    assert "waiting for MCP discovery (7s)" in _bar(world).plain
    assert "new" not in _bar(world).plain
    assert "esc" not in _bar(world).plain
    assert "esc to interrupt" in _bar(world, can_interrupt_stdio=True).plain
    assert "discovery" not in _bar(world, toast="Copied").plain

    world.stdio_startups = (second,)
    assert "Connecting tools" in _bar(world).plain
    world.stdio_startups = (replace(second, started_at=now - 6),)
    assert "waiting for MCP initialization (6s)" in _bar(world).plain


@pytest.mark.parametrize("cols", [24, 40, 65, 80, 110])
@pytest.mark.parametrize("ascii_mode", [False, True])
def test_stdio_status_fits_complete_servers_and_counts_overflow(
    cols: int, ascii_mode: bool
) -> None:
    world = _world(None)
    now = time.monotonic()
    world.stdio_startups = (
        StdioStartupProgress("\x1b[31mcroncierge\x1b[0m", now - 6, package_activity="downloading"),
        StdioStartupProgress("notes", now - 7, handshake="discovery"),
        StdioStartupProgress("search", now - 10, handshake="fallback"),
    )
    bar = render_startup_status_bar(
        world,
        cols=cols,
        elapsed=11,
        status="Connecting",
        glyphs=ASCII_GLYPHS if ascii_mode else UNICODE_GLYPHS,
        no_color=True,
    )
    assert bar.cell_len <= cols
    assert "enter queue" in bar.plain
    assert "\x1b" not in bar.plain
    if ascii_mode:
        assert bar.plain.isascii()
    if cols < 80:
        assert "+2" in bar.plain
        assert "notes" not in bar.plain
    elif cols == 80:
        assert "notes discovery" in bar.plain and "+1" in bar.plain
        assert "search" not in bar.plain
    else:
        assert all(s in bar.plain for s in ("croncierge", "notes", "search", "legacy init"))
        assert "+1" not in bar.plain and "+2" not in bar.plain


def test_narrow_sheet_keeps_the_phase_and_clock_for_a_long_server_name() -> None:
    name = "\x1b[31m" + "long-" * 20
    pending = (StdioStartupProgress(name, time.monotonic() - 5, handshake="discovery"),)
    status = format_stdio_retry_status(pending, cols=32)
    assert len(status) <= 28
    assert "\x1b" not in status
    assert status.endswith("discovery 5s")


def test_ready_holds_the_flash_then_contracts_in_the_idle_gauge_only() -> None:
    world = _world(45.0)
    ready = _bar(world)
    frames = [_bar(world, startup_exit_tick=tick) for tick in range(TV_SWITCH_OFF_TICKS)]
    assert all(frame.plain[8:] == ready.plain[8:] for frame in frames)
    assert all("enter queue" not in frame.plain for frame in frames)
    slots = [_conduit(frame) for frame in frames]
    assert slots[:3] == ["⠶" * 7] * 3
    assert slots[3:6] == ["⠤" * 7] * 3
    assert [len(row.strip()) for row in slots[6:-6]] == [5, 5, 3, 3, 1, 1]
    assert slots[-6:-3] == ["   ⠄   "] * 3
    assert slots[-3:] == [" " * 7] * 3

    world.phase = "responding"
    assert _bar(world, tick=0, startup_exit_tick=0) == _bar(world, tick=0)


@pytest.mark.parametrize("cols", [24, 40, 80])
@pytest.mark.parametrize("ascii_mode", [False, True])
def test_startup_motion_and_queue_hint_survive_without_colour(cols: int, ascii_mode: bool) -> None:
    glyphs = ASCII_GLYPHS if ascii_mode else UNICODE_GLYPHS
    world = _world(None)
    frames = [
        render_startup_status_bar(
            world, cols=cols, elapsed=t, status="Starting agent", glyphs=glyphs, no_color=True
        )
        for t in (0.0, 0.12, 2.1)
    ]
    assert frames[0].plain != frames[1].plain
    ready = render_status_bar(world, cols=cols, glyphs=glyphs, no_color=True)
    for frame in frames:
        assert frame.cell_len <= cols
        assert "enter queue" in frame.plain
        assert "cyan" not in _style_at(frame, 1)
        assert frame.plain.index(glyphs.conduit_border_right) == ready.plain.index(
            glyphs.conduit_border_right
        )
        if ascii_mode:
            assert frame.plain.isascii()


def test_active_phase_conduit_keeps_animation() -> None:
    world = _world(45.0)
    world.phase = "thinking"
    conduit = _conduit(_bar(world, tick=1))
    assert conduit == UNICODE_GLYPHS.braille_pulse_frames[1]
    assert "⢸" not in conduit


def test_context_percent_only_surfaces_as_manual_compaction_alert() -> None:
    assert "ctx" not in _bar(_world(13.0)).plain
    assert "ctx" not in _bar(_world(99.0)).plain  # auto-compaction will handle it
    assert "ctx" not in _bar(_world(80.0, auto=False)).plain

    for phase in ("idle", "responding"):
        world = _world(96.0, auto=False)
        world.phase = phase
        bar = _bar(world)
        assert "ctx 96%" in bar.plain
        assert _style_at(bar, bar.plain.index("ctx 96%")) == "dim red"


def test_shortcuts_card_always_carries_exact_context_stats() -> None:
    world = _world(13.0)
    world.context_tokens_used = 26_000
    card = "\n".join(row.plain for row in render_shortcuts_card(world, cols=120, no_color=True))
    assert "ctx: 13% (26.0k/200.0k, compacts at 170.0k)" in card

    bare = WorldStateSnapshot(model="m", context_used_pct=42.4)
    bare_card = "\n".join(row.plain for row in render_shortcuts_card(bare, cols=120, no_color=True))
    assert "ctx: 42%" in bare_card
    assert "compacts at" not in bare_card


def test_cache_warmth_is_kept_and_only_cold_is_silent() -> None:
    now = time.time()

    def warm_bar(**fields: object) -> str:
        world = _world(13.0)
        for key, value in fields.items():
            setattr(world, key, value)
        return _bar(world).plain

    assert "cache 4:3" in warm_bar(cache_warm_lapses_at=now + 272.5)
    assert "cache 12m" in warm_bar(cache_warm_lapses_at=now + 720.5)
    assert "cache 1h05m" in warm_bar(cache_warm_lapses_at=now + 3900.5)
    assert "warm ✓ 1" in warm_bar(
        cache_warm_state="active", cache_warm_pings_total=1, cache_warm_pings_ok=1
    )
    assert "warm ✓ 2/3" in warm_bar(
        cache_warm_state="active", cache_warm_pings_total=3, cache_warm_pings_ok=2
    )
    assert "warm miss" in warm_bar(cache_warm_state="active", cache_warm_last_outcome="miss")
    assert "warm failed" in warm_bar(cache_warm_state="failed")
    assert "warm 5m" in warm_bar(cache_warm_state="active", cache_warm_until=now + 299.0)
    assert warm_bar(cache_warm_state="active").rstrip(" ?·").endswith("warm")

    cold = warm_bar(cache_warm_lapses_at=now - 30.0)
    assert "cache" not in cold
    assert "cold" not in cold
    assert "cache" not in warm_bar(cache_warm_remaining_s=0.0)


def test_idle_bar_drops_mode_clutter() -> None:
    world = _world(13.0)
    world.reasoning_effort = "medium"
    world.text_verbosity = "medium"
    world.service_tier_supported = True
    world.web_search_supported = True
    world.web_fetch_supported = True
    world.last_compaction_pct = (84, 22)
    quiet = _bar(world, disclosure="detail", view_mode="fullscreen").plain
    assert f"{world.model}⠰⠶" in quiet
    for absent in ("▲", "▼", "»", "⊕", "⇣", "detail", "tab ↑ transcript", "compacted"):
        assert absent not in quiet

    world.text_verbosity = "low"
    world.service_tier = "fast"
    world.web_search_enabled = True
    world.web_fetch_enabled = True
    loud = _bar(world).plain
    assert f"{world.model}⠰⠶ ▼ » ⊕ ⇣" in loud

    world.reasoning_effort = "off"
    assert f"{world.model}⠀ ▼ » ⊕ ⇣" in _bar(world).plain


def _active_world(detail: str, *, phase: str = "running") -> WorldStateSnapshot:
    world = _world(13.0)
    world.phase = phase  # ty: ignore[invalid-assignment]
    world.phase_detail = detail
    world.phase_started_at = time.monotonic() - 4.2
    return world


def _turn(*items: object) -> TurnRecord:
    turn = TurnRecord(turn_id="t1", turn_number=1, started_at=time.monotonic() - 13.2)
    turn.items.extend(items)  # ty: ignore[invalid-argument-type]
    return turn


def test_active_bar_omits_step_detail_when_live_row_is_visible() -> None:
    world = _active_world("2 calls running")
    turn = _turn(
        UserPromptItem(item_id="u1", turn_id="t1", text="go"),
        ToolRowItem(item_id="i1", turn_id="t1", tool_name="hf_buckets"),
    )
    bar = _bar(world, turn=turn, tick=0).plain
    assert "claude-sonnet-4-6 · running · 00:13" in bar
    assert "calls" not in bar

    prose = _turn(AssistantProseItem(item_id="p1", turn_id="t1"))
    writing = _bar(_active_world("drafting", phase="responding"), turn=prose, tick=0).plain
    assert "· writing · 00:13" in writing


def test_active_bar_shows_step_detail_and_clock_without_a_live_row() -> None:
    # Only the user's prompt exists so far: nothing above the bar narrates the step.
    turn = _turn(UserPromptItem(item_id="u1", turn_id="t1", text="go"))
    thinking = _bar(_active_world("", phase="thinking"), turn=turn, tick=0).plain
    assert "· thinking 4s · 00:13" in thinking

    # A step that started with the turn has no separate clock worth showing.
    fresh = _active_world("", phase="thinking")
    fresh.phase_started_at = turn.started_at
    assert "· thinking · 00:13" in _bar(fresh, turn=turn, tick=0).plain

    bare = _bar(_active_world("2 calls running"), turn=turn, tick=0).plain
    assert "· running 2 calls 4s · 00:13" in bare


def test_active_bar_restores_step_detail_when_scrolled_up() -> None:
    world = _active_world("hf buckets")
    turn = _turn(ToolRowItem(item_id="i1", turn_id="t1", tool_name="hf_buckets"))
    sticky = _bar(world, turn=turn, tick=0).plain
    scrolled = _bar(world, turn=turn, tick=0, scrolled_up=True).plain
    assert "hf buckets" not in sticky
    assert "· running hf buckets 4s · 00:13" in scrolled


def test_stream_session_toasts_compaction_once() -> None:
    store = SessionActivityStore()

    async def _submit(_text: str) -> int:
        return 0

    session = StreamSession(
        store,
        reducer=ActivityReducer(store),
        submit_turn=_submit,
        output_stream=io.StringIO(),
        input_queue=asyncio.Queue(),
        cols=100,
        rows=24,
        no_color=True,
    )
    assert session._active_toast() is None

    store.world.last_compaction_pct = (84, 22)
    assert session._active_toast() in ("compacted 84→22%", "compacted 84->22%")
    assert session._toast_expires_at - time.monotonic() > 7.0

    session._flash_toast(None)
    assert session._active_toast() is None  # same value never re-announces


@pytest.mark.asyncio
async def test_workbench_toasts_compaction_once_and_passes_scroll_state() -> None:
    store = SessionActivityStore()
    store.world.model = "claude-sonnet-4-6"
    app = WorkbenchApp(store=store, default_agent="dev")
    async with app.run_test(size=(110, 24)) as pilot:
        await pilot.pause()
        app._on_tick()
        assert "compacted" not in app._toast_text

        store.world.last_compaction_pct = (84, 22)
        app._on_tick()
        assert app._toast_text in ("compacted 84→22%", "compacted 84->22%")
        assert app._toast_expires_at - time.monotonic() > 7.0

        app.set_toast("")
        app._on_tick()
        assert app._toast_text == ""

        reducer = ActivityReducer(store)
        reducer.begin_turn("go", agent_name="dev")
        turn = store.active_turn
        assert turn is not None
        turn.items.append(ToolRowItem(item_id="i1", turn_id=turn.turn_id, tool_name="hf"))
        store.world.phase = "running"
        store.world.phase_detail = "hf buckets"
        app._sticky_bottom = True
        assert "hf buckets" not in app._render_keybar().plain
        app._sticky_bottom = False
        assert "hf buckets" in app._render_keybar().plain


def test_tdv_tuple_order_vision_true_document_false_does_not_false_alarm_on_image() -> None:
    """`tdv_supported` is `(Text, Document, Vision)`; `(True, False, True)` must NOT warn on images."""
    vision_model_world = WorldStateSnapshot(
        model="gemini-4-carbon",
        model_source="copilot",
        tdv_supported=(True, False, True),
        draft_attachment_count=1,
        draft_attachment_kinds=("image/png",),
        phase="idle",
    )
    bar_img = render_status_bar(vision_model_world, cols=120, no_color=True).plain
    assert "no vision" not in bar_img
    assert "!V" not in bar_img
    assert "no pdf" not in bar_img

    pdf_world = WorldStateSnapshot(
        model="gemini-4-carbon",
        model_source="copilot",
        tdv_supported=(True, False, True),
        draft_attachment_count=1,
        draft_attachment_kinds=("application/pdf",),
        phase="idle",
    )
    bar_pdf = render_status_bar(pdf_world, cols=120, no_color=True).plain
    assert "no pdf" in bar_pdf
    assert "!D" not in bar_pdf
    assert "no vision" not in bar_pdf
