"""Behavioral tests for WorkbenchApp startup connecting mode and finish_startup handoff."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from textual.widgets.text_area import Selection

from fast_agent.ui.live.controller import LiveSessionController
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.plugin_keymap import PluginKeyBinding, PluginKeymap
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.widgets import (
    ChromeStatic,
    LiveComposer,
    QueuedInputBar,
    _ComposerTextArea,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.prompt.completion_adapter import CompletionAdapter

if TYPE_CHECKING:
    from pathlib import Path


def _keybar_plain(app: WorkbenchApp) -> str:
    return app._render_keybar(cols=100).plain


@pytest.mark.asyncio
async def test_connecting_mode_keybar_queue_and_no_premature_dispatch() -> None:
    """While connecting, the queue hint is visible, inputs queue, and nothing runs."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    dispatched: list[Any] = []
    plugin_hits: list[str] = []
    shortcut_hits: list[str] = []

    async def fake_send(msg: Any, agent_name: str) -> str:
        dispatched.append((agent_name, msg))
        return "ok"

    plugin_keymap = PluginKeymap(
        bindings=(
            PluginKeyBinding(
                command="/plugin-ping",
                spec_key="ctrl+g",
                sequence=("ctrl_g",),
                plugin_name="test-plugin",
                description="Ping",
            ),
            PluginKeyBinding(
                command="/plugin-x",
                spec_key="ctrl+x p",
                sequence=("ctrl_x", "p"),
                plugin_name="test-plugin",
                description="PingX",
            ),
        )
    )

    app = WorkbenchApp(
        connecting=True,
        store=store,
        reducer=reducer,
        default_agent="boot",
        send_func=fake_send,
        allow_mode_switch=True,
        plugin_keymap=plugin_keymap,
        on_plugin_shortcut=lambda b: asyncio.sleep(0, result=plugin_hits.append(b.command)),
        on_cycle_service_tier=lambda: shortcut_hits.append("tier") or "tier",
        on_cycle_agent_mode=lambda: shortcut_hits.append("agent") or "agent",
        on_cycle_reasoning=lambda: shortcut_hits.append("reasoning") or "reasoning",
        on_cycle_verbosity=lambda: shortcut_hits.append("verbosity") or "verbosity",
        on_cycle_web_search=lambda: shortcut_hits.append("search") or "search",
        on_cycle_web_fetch=lambda: shortcut_hits.append("fetch") or "fetch",
    )

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        assert app.is_connecting is True
        assert app.startup_has_input() is False
        assert "enter queue" in _keybar_plain(app)

        comp = app.query_one("#live-composer", LiveComposer)
        ta = comp.query_one("#composer-input", _ComposerTextArea)
        assert app.focused is ta

        # Typing updates draft and startup_has_input()
        ta.insert("first queued prompt")
        await pilot.pause()
        assert app.startup_has_input() is True

        # Enter queues visibly without running any turn
        await pilot.press("enter")
        await pilot.pause()
        assert len(store.queued_inputs) == 1
        assert store.queued_inputs[0].text == "first queued prompt"
        queued_bar = app.query_one("#queued-bar", QueuedInputBar)
        assert queued_bar.display is True
        assert dispatched == []

        # Immediate slash command, shell command, and <hc> paste all queue and never execute
        app._submit_text_direct("/help")
        app._submit_text_direct("!echo hi")
        app.handle_hc_paste('<hc from="t1">peer task</hc>')
        await pilot.pause()

        assert [q.text for q in store.queued_inputs] == [
            "first queued prompt",
            "/help",
            "!echo hi",
            '<hc from="t1">peer task</hc>',
        ]
        assert dispatched == []
        assert app.is_turn_active is False

        # Interactive shell helper is blocked before ready
        assert await app._run_interactive_shell(object()) is None

        # Dependent shortcuts and Ctrl+O mode switch are guarded
        app.action_stage_tools()
        app.action_open_model_picker()
        app.action_open_harness()
        app.action_cycle_agent()
        app.action_cycle_reasoning()
        app.action_cycle_verbosity()
        app.action_cycle_web_search()
        app.action_cycle_web_fetch()
        app.action_cycle_service_tier()
        app.action_handle_ctrl_o()
        await pilot.press("ctrl+g")
        await pilot.press("ctrl+x")
        await pilot.press("p")
        await pilot.pause()

        assert shortcut_hits == []
        assert plugin_hits == []
        assert dispatched == []
        assert app._switching_mode is False
        assert app._open_sheet() is None

        # Up-arrow on empty composer pops the last user-queued item for editing
        ta.clear()
        await pilot.pause()
        await pilot.press("up")
        await pilot.pause()
        assert ta.text == "!echo hi"
        assert [q.text for q in store.queued_inputs] == [
            "first queued prompt",
            "/help",
            '<hc from="t1">peer task</hc>',
        ]


@pytest.mark.asyncio
async def test_finish_startup_binds_in_place_preserves_draft_and_drains_sequentially(
    tmp_path: Path,
) -> None:
    """finish_startup binds live deps in-place, preserves draft/history/selection, drains 1-by-1."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    turn1_started = asyncio.Event()
    turn1_release = asyncio.Event()
    turn2_started = asyncio.Event()
    events_log: list[str] = []

    async def live_send(msg: Any, agent_name: str) -> str:
        text = str(msg)
        events_log.append(f"start:{agent_name}:{text}")
        if text == "queued one":
            turn1_started.set()
            await turn1_release.wait()
        elif text == "queued two":
            turn2_started.set()
        events_log.append(f"end:{agent_name}:{text}")
        return f"reply:{text}"

    app = WorkbenchApp(
        connecting=True,
        store=store,
        reducer=reducer,
        default_agent="boot",
        initial_history=["old cmd"],
    )

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        comp = app.query_one("#live-composer", LiveComposer)
        ta = comp.query_one("#composer-input", _ComposerTextArea)

        # Queue two prompts while connecting
        ta.insert("queued one")
        await pilot.press("enter")
        ta.insert("queued two")
        await pilot.press("enter")
        await pilot.pause()
        assert len(store.queued_inputs) == 2
        assert events_log == []

        # Leave an active draft with a specific text selection
        ta.insert("draft in progress")
        ta.selection = Selection(start=(0, 6), end=(0, 17))
        await pilot.pause()
        history_before = comp.get_history()
        assert history_before == ["old cmd", "queued one", "queued two"]

        # Build live controller on SAME store & reducer
        live_controller = LiveSessionController(
            store=store,
            reducer=reducer,
            send_func=live_send,
            current_agent="live-agent",
            available_agents=["live-agent", "helper"],
        )
        live_adapter = CompletionAdapter(
            agents=["live-agent", "helper"],
            current_agent="live-agent",
            cwd=tmp_path,
        )
        app.finish_startup(
            controller=live_controller,
            completion_adapter=live_adapter,
            initial_prompt="",
        )

        # Wait for turn 1 to start; turn 2 must NOT start while turn 1 is still running
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)
        await pilot.pause()

        assert app.is_connecting is False
        assert app.store is store
        assert app.reducer is reducer
        assert app.controller is live_controller
        assert app.allow_mode_switch is True
        assert app.completion_adapter is live_adapter
        assert app._host_services.completion_adapter is live_adapter
        assert comp._completion_adapter is live_adapter
        assert "enter queue" not in _keybar_plain(app)

        # Draft, selection, and history were preserved smoothly
        assert ta.text == "draft in progress"
        assert ta.selection == Selection(start=(0, 6), end=(0, 17))
        assert comp.get_history() == history_before

        # Strictly one-by-one drain: turn 2 is still queued
        assert not turn2_started.is_set()
        assert reducer.take_mid_turn_messages() == []
        assert [q.text for q in store.queued_inputs] == ["queued two"]

        # Release turn 1 -> turn 2 runs next
        turn1_release.set()
        await asyncio.wait_for(turn2_started.wait(), timeout=2.0)
        await pilot.pause()
        if app._active_turn_task is not None:
            await app._active_turn_task
        await pilot.pause()

        assert events_log == [
            "start:live-agent:queued one",
            "end:live-agent:queued one",
            "start:live-agent:queued two",
            "end:live-agent:queued two",
        ]
        assert list(store.queued_inputs) == []


@pytest.mark.asyncio
async def test_idle_startup_plays_switch_off_once_then_repaints_the_gauge(tmp_path: Path) -> None:
    app = WorkbenchApp(connecting=True)
    async with app.run_test(size=(100, 30)) as pilot:
        bar = app.query_one("#keybar", ChromeStatic)
        assert "enter queue" in str(bar.content)
        app.finish_startup(
            controller=LiveSessionController(
                store=app.store,
                reducer=app.reducer,
                current_agent="agent",
                available_agents=["agent"],
            ),
            completion_adapter=CompletionAdapter(
                agents=["agent"], current_agent="agent", cwd=tmp_path
            ),
        )
        assert not app.is_connecting
        flash = _keybar_plain(app)
        assert "enter queue" not in flash
        assert "⠶" * 7 in flash or "=====" in flash

        # No further store events or keystrokes should be needed to restore the idle gauge.
        await pilot.pause(1.1)
        assert str(bar.content) == _keybar_plain(app)
        assert str(bar.content) != flash


@pytest.mark.asyncio
async def test_finish_startup_enables_live_plugin_shortcuts(tmp_path: Path) -> None:
    from fast_agent.command_actions import PluginCommandActionSpec

    hits: list[str] = []

    async def record(binding: PluginKeyBinding) -> None:
        hits.append(binding.command)

    app = WorkbenchApp(connecting=True, on_plugin_shortcut=record)
    async with app.run_test() as pilot:
        spec = PluginCommandActionSpec(
            name="review", description="Review", handler="example:review", key="ctrl+x ctrl+r"
        )
        provider = SimpleNamespace(
            plugin_commands={"review": spec}, plugin_command_base_path=tmp_path
        )
        controller = LiveSessionController(
            store=app.store,
            reducer=app.reducer,
            prompt_provider=provider,
            current_agent="agent",
            available_agents=["agent"],
        )
        app.finish_startup(
            controller=controller,
            completion_adapter=CompletionAdapter(
                agents=["agent"], current_agent="agent", cwd=tmp_path
            ),
        )
        await pilot.press("ctrl+x", "ctrl+r")
        await pilot.pause()
        assert hits == ["/review"]


@pytest.mark.asyncio
async def test_finish_startup_runs_initial_prompt_before_queued_messages(tmp_path: Path) -> None:
    """When initial_prompt is passed to finish_startup, it runs first and queued items follow."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    seen: list[str] = []
    done_event = asyncio.Event()

    async def live_send(msg: Any, _agent: str) -> str:
        seen.append(str(msg))
        if len(seen) == 2:
            done_event.set()
        return "ok"

    app = WorkbenchApp(connecting=True, store=store, reducer=reducer, default_agent="boot")

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._submit_text_direct("queued while connecting")
        await pilot.pause()
        assert seen == []

        live_controller = LiveSessionController(
            store=store,
            reducer=reducer,
            send_func=live_send,
            current_agent="boot",
            available_agents=["boot"],
        )
        live_adapter = CompletionAdapter(agents=["boot"], current_agent="boot", cwd=tmp_path)
        app.finish_startup(
            controller=live_controller,
            completion_adapter=live_adapter,
            initial_prompt="cli initial prompt",
        )
        await asyncio.wait_for(done_event.wait(), timeout=2.0)
        if app._active_turn_task is not None:
            await app._active_turn_task
        await pilot.pause()

        assert seen == ["cli initial prompt", "queued while connecting"]


@pytest.mark.asyncio
async def test_finish_startup_rejects_mismatched_store_or_reducer(tmp_path: Path) -> None:
    """finish_startup enforces the SAME store and reducer invariant."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    other_store = SessionActivityStore()
    other_reducer = ActivityReducer(other_store)

    app = WorkbenchApp(connecting=True, store=store, reducer=reducer, default_agent="boot")

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        bad_controller = LiveSessionController(
            store=other_store,
            reducer=other_reducer,
            current_agent="boot",
            available_agents=["boot"],
        )
        adapter = CompletionAdapter(agents=["boot"], current_agent="boot", cwd=tmp_path)
        with pytest.raises(ValueError, match="same store and reducer"):
            app.finish_startup(
                controller=bad_controller,
                completion_adapter=adapter,
                initial_prompt="",
            )


@pytest.mark.asyncio
async def test_startup_failure_stops_dispatch_and_preserves_recoverable_input() -> None:
    """show_startup_failure stops dispatch, preserves draft & queue, and allows ↑ recovery & exit."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    dispatched: list[str] = []

    async def fake_send(msg: Any, _agent: str) -> str:
        dispatched.append(str(msg))
        return "ok"

    app = WorkbenchApp(
        connecting=True,
        store=store,
        reducer=reducer,
        default_agent="boot",
        send_func=fake_send,
    )

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        comp = app.query_one("#live-composer", LiveComposer)
        ta = comp.query_one("#composer-input", _ComposerTextArea)

        # Queue one prompt and leave another in draft
        ta.insert("queued prompt to recover")
        await pilot.press("enter")
        ta.insert("unsent draft text")
        await pilot.pause()

        assert app.startup_has_input() is True

        # Signal startup failure
        app.show_startup_failure()
        await pilot.pause()

        assert app.is_connecting is False
        assert app.is_startup_failed is True
        assert "Startup failed" in _keybar_plain(app)
        assert ta.text == "unsent draft text"
        assert [q.text for q in store.queued_inputs] == ["queued prompt to recover"]
        assert app.query_one("#queued-bar", QueuedInputBar).display is True

        # Submitting after failure must never dispatch
        app._submit_text_direct("another attempt")
        await pilot.pause()
        assert dispatched == []

        # User can clear draft and press ↑ to recover queued prompt into composer
        ta.clear()
        await pilot.pause()
        await pilot.press("up")
        await pilot.pause()
        assert ta.text == "another attempt"
        ta.clear()
        await pilot.press("up")
        await pilot.pause()
        assert ta.text == "queued prompt to recover"


@pytest.mark.asyncio
async def test_connecting_mode_allows_ctrl_c_and_ctrl_d_exit() -> None:
    """Ctrl+C and Ctrl+D remain able to exit WorkbenchApp while connecting."""
    # Ctrl+D exits cleanly on empty composer & queue
    app_d = WorkbenchApp(connecting=True, default_agent="boot")
    async with app_d.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+d")
        await pilot.pause()
    assert app_d.return_value == "ctrl_d"

    # Double Ctrl+C exits cleanly on empty composer
    app_c = WorkbenchApp(connecting=True, default_agent="boot")
    async with app_c.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app_c.is_running
        await pilot.press("ctrl+c")
        await pilot.pause()
    assert app_c.return_value == "ctrl_c"
