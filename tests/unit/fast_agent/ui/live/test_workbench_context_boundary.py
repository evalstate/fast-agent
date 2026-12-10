"""Regression & contract tests for WorkbenchApp context boundary, wake dispatch, and turn supervision."""

from __future__ import annotations

import asyncio
import contextvars
from typing import Any

import pytest

from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.ui.live.controller import LiveFrontendView, LiveSessionController
from fast_agent.ui.live.frame_scheduler import FrameScheduler
from fast_agent.ui.live.model import (
    ElicitationSheetRequest,
    LifecycleNoticeItem,
    SessionActivityStore,
)
from fast_agent.ui.live.plugin_keymap import PluginKeymap
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.sheet_host import TextSheet
from fast_agent.ui.live.widgets import AssistantProseWidget
from fast_agent.ui.live.workbench_app import WorkbenchApp


@pytest.mark.asyncio
async def test_frame_scheduler_runs_timer_callback_in_bound_context() -> None:
    """C1 (unit): FrameScheduler invokes scheduled callbacks in its bound context."""
    marker: contextvars.ContextVar[str] = contextvars.ContextVar("marker", default="unset")
    seen: list[str] = []
    fired = asyncio.Event()

    def on_render() -> None:
        seen.append(marker.get())
        fired.set()

    token = marker.set("app-ctx")
    try:
        bound_ctx = contextvars.copy_context()
    finally:
        marker.reset(token)

    scheduler = FrameScheduler(on_render, interval_s=0.0, context=bound_ctx)

    async def outside_caller() -> None:
        assert marker.get() == "unset"
        scheduler.mark_dirty()

    await asyncio.create_task(outside_caller(), context=contextvars.Context())
    await asyncio.wait_for(fired.wait(), timeout=1.0)
    scheduler.close()
    assert seen == ["app-ctx"]


@pytest.mark.asyncio
async def test_c1_prose_from_outside_app_context_mounts_without_crash() -> None:
    """C1: store.notify() from an outside-app task schedules sync in the app context."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    async def fake_send(_payload: object, _agent: str) -> None:
        return None

    app = WorkbenchApp(send_func=fake_send, reducer=reducer, store=store, default_agent="dev")

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.05)

        async def outside_task() -> None:
            reducer.begin_turn("hi", agent_name="dev")
            reducer.append_prose("PULSE", agent_name="dev")
            reducer.finalize_prose(agent_name="dev")

        await asyncio.create_task(outside_task(), context=contextvars.Context())
        await pilot.pause(0.1)

        assert app.return_code is None
        assert len(app.query(AssistantProseWidget)) == 1


@pytest.mark.asyncio
async def test_c2_adopted_turn_task_from_outside_context_mounts_prose() -> None:
    """C2: Stream -> Workbench handoff task running outside app context renders cleanly."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    async def fake_send(_payload: object, _agent: str) -> None:
        return None

    gate = asyncio.Event()

    async def stream_turn() -> int:
        await gate.wait()
        reducer.begin_turn("stream prompt", agent_name="dev")
        reducer.append_prose("FROM STREAM", agent_name="dev")
        reducer.finalize_prose(agent_name="dev")
        return 0

    adopted_task = asyncio.create_task(stream_turn(), context=contextvars.Context())
    app = WorkbenchApp(
        send_func=fake_send,
        reducer=reducer,
        store=store,
        default_agent="dev",
        adopted_turn_task=adopted_task,
    )

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.05)
        gate.set()
        await pilot.pause(0.1)

        assert app.return_code is None
        assert len(app.query(AssistantProseWidget)) == 1


@pytest.mark.asyncio
async def test_c2_adopted_turn_task_failure_surfaces_notice_and_drains_queue() -> None:
    """C2 + S2: Adopted turn failure surfaces an error notice and drains queued turns."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sent: list[object] = []

    async def fake_send(payload: object, _agent: str) -> None:
        sent.append(payload)

    gate = asyncio.Event()

    async def failing_stream_turn() -> int:
        await gate.wait()
        raise RuntimeError("adopted boom")

    adopted_task = asyncio.create_task(failing_stream_turn(), context=contextvars.Context())
    app = WorkbenchApp(
        send_func=fake_send,
        reducer=reducer,
        store=store,
        default_agent="dev",
        adopted_turn_task=adopted_task,
    )

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.05)
        app._enqueue_or_run("queued-after-adopted")
        gate.set()
        await pilot.pause(0.15)

        assert app.return_code is None
        assert sent == ["queued-after-adopted"]
        all_items = [
            *store.pre_turn_notices,
            *(item for turn in store.turns for item in turn.items),
        ]
        notices = [
            item.message
            for item in all_items
            if isinstance(item, LifecycleNoticeItem) and item.kind == "error"
        ]
        assert any("adopted boom" in n for n in notices)


@pytest.mark.asyncio
async def test_c3_request_elicitation_and_sheets_from_outside_context_with_dirty_prose() -> None:
    """C3: request_elicitation, run_sheet, and edit_text_externally marshal into app context."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    async def fake_send(_payload: object, _agent: str) -> None:
        return None

    def fake_editor(text: str, cursor: int | None = None) -> str:
        return f"{text} edited"

    app = WorkbenchApp(
        send_func=fake_send,
        reducer=reducer,
        store=store,
        default_agent="dev",
        editor_fn=fake_editor,
    )

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.05)

        req = ElicitationSheetRequest(
            request_id="elicit-1",
            server_name="srv",
            agent_name="dev",
            message="Enter token",
            mode="form",
        )

        async def outside_elicitation() -> Any:
            reducer.begin_turn("hi", agent_name="dev")
            reducer.append_prose("Let me ask you...", agent_name="dev")
            return await app.request_elicitation(req)

        elicit_task = asyncio.create_task(outside_elicitation(), context=contextvars.Context())
        await pilot.pause(0.05)
        assert not elicit_task.done()
        # Cancel the open elicitation sheet via Escape
        await pilot.press("escape")
        result = await asyncio.wait_for(elicit_task, timeout=1.0)
        assert result.action == "cancel"

        async def outside_edit() -> tuple[str, int] | None:
            reducer.append_prose("More prose...", agent_name="dev")
            return await app.edit_text_externally("hello", cursor=5)

        edited = await asyncio.create_task(outside_edit(), context=contextvars.Context())
        assert edited == ("hello edited", 12)
        assert app.return_code is None


@pytest.mark.asyncio
async def test_s1_wake_dispatch_synchronous_no_drop_on_immediate_user_turn() -> None:
    """S1: dispatch_wake_payload starts synchronously so an immediate user turn queues instead of dropping wake."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sent: list[object] = []

    async def fake_send(payload: object, _agent: str) -> None:
        sent.append(payload)
        await asyncio.sleep(0.02)

    app = WorkbenchApp(send_func=fake_send, reducer=reducer, store=store, default_agent="dev")

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.05)

        async def outside_wake() -> None:
            app.dispatch_wake_payload("wake-event-1")
            # Immediately submit a user turn on the same tick (no await in between):
            # wake must already be active so user-turn-1 queues behind it instead of dropping wake.
            app._enqueue_or_run("user-turn-1")

        await asyncio.create_task(outside_wake(), context=contextvars.Context())

        await pilot.pause(0.15)
        assert sent == ["wake-event-1", "user-turn-1"]
        assert app.return_code is None


@pytest.mark.asyncio
async def test_s1_wake_payload_enqueued_intact_when_turn_active() -> None:
    """S1: Wake PromptMessageExtended arriving while a turn is active is queued with payload intact."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sent: list[object] = []
    release_first = asyncio.Event()

    async def fake_send(payload: object, _agent: str) -> None:
        sent.append(payload)
        if payload == "first-turn":
            await release_first.wait()

    app = WorkbenchApp(send_func=fake_send, reducer=reducer, store=store, default_agent="dev")

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.05)
        app._enqueue_or_run("first-turn")
        await pilot.pause(0.02)
        assert app.is_turn_active

        wake_msg = PromptMessageExtended(role="user", content=[])

        async def outside_wake() -> None:
            app.dispatch_wake_payload(wake_msg)

        await asyncio.create_task(outside_wake(), context=contextvars.Context())
        assert len(store.queued_inputs) == 1
        assert store.queued_inputs[0].payload is wake_msg

        release_first.set()
        await pilot.pause(0.1)

        assert sent == ["first-turn", wake_msg]
        assert app.return_code is None


@pytest.mark.asyncio
async def test_s2_workbench_turn_exception_surfaces_notice_and_drains_queue() -> None:
    """S2: Unhandled exception in execute_turn surfaces an error notice and drains queued turns."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    executed: list[object] = []

    class FlakyController(LiveSessionController):
        async def execute_turn(self, raw_input: Any, *args: Any, **kwargs: Any) -> int:
            executed.append(raw_input)
            if raw_input == "boom":
                raise RuntimeError("boom in execute_turn")
            return 0

    ctrl = FlakyController(store=store, reducer=reducer, current_agent="dev")
    app = WorkbenchApp(controller=ctrl, default_agent="dev")

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.05)
        app._enqueue_or_run("boom")
        app._enqueue_or_run("after-boom")
        await pilot.pause(0.15)

        assert app.return_code is None
        assert app._active_turn_task is None
        assert executed == ["boom", "after-boom"]
        all_items = [
            *store.pre_turn_notices,
            *(item for turn in store.turns for item in turn.items),
        ]
        notices = [
            item.message
            for item in all_items
            if isinstance(item, LifecycleNoticeItem) and item.kind == "error"
        ]
        assert any("boom in execute_turn" in n for n in notices)


@pytest.mark.asyncio
async def test_live_frontend_view_contract_from_empty_context() -> None:
    """Contract test: every LiveFrontendView method + wake + store.notify works from empty context."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    async def fake_send(_payload: object, _agent: str) -> None:
        return None

    def fake_editor(text: str, cursor: int | None = None) -> str:
        return text

    app = WorkbenchApp(
        send_func=fake_send,
        reducer=reducer,
        store=store,
        default_agent="dev",
        editor_fn=fake_editor,
        open_url_fn=lambda _url: True,
        copy_fn=lambda _txt: True,
    )

    async def invoke_method(name: str, pilot: Any) -> None:
        # Ensure dirty prose is pending before every call so sync_from_store() mounts widgets.
        reducer.append_prose(f"dirty-{name}", agent_name="dev")

        async def _outside() -> Any:
            if name == "set_buffer":
                app.set_buffer("abc")
            elif name == "get_buffer":
                return app.get_buffer()
            elif name == "get_caret":
                return app.get_caret()
            elif name == "set_buffer_with_caret":
                app.set_buffer_with_caret("abcd", 2)
            elif name == "set_agents":
                app.set_agents(["dev", "ops"], current_agent="dev")
            elif name == "set_image_paste_enabled":
                app.set_image_paste_enabled(True)
            elif name == "set_disclosure":
                app.set_disclosure("full")
            elif name == "set_toast":
                app.set_toast("hello")
            elif name == "copy_latest_artifact":
                app.copy_latest_artifact()
            elif name == "toggle_inspector":
                app.toggle_inspector()
            elif name == "cancel_active_turn":
                return app.cancel_active_turn()
            elif name == "open_external_url":
                return app.open_external_url("https://example.com")
            elif name == "copy_text":
                return app.copy_text("copied")
            elif name == "set_plugin_keymap":
                app.set_plugin_keymap(PluginKeymap(bindings=()))
            elif name == "edit_text_externally":
                return await app.edit_text_externally("draft", cursor=2)
            elif name == "request_elicitation":
                req = ElicitationSheetRequest(
                    request_id="elicit-contract",
                    server_name="srv",
                    agent_name="dev",
                    message="Confirm",
                    mode="form",
                )
                return await app.request_elicitation(req)
            elif name == "run_sheet":
                sheet = TextSheet("Input")
                return await app.run_sheet(sheet)
            elif name == "request_exit":
                app.request_exit()
            else:
                raise AssertionError(f"Unhandled LiveFrontendView method in contract test: {name}")

        task = asyncio.create_task(_outside(), context=contextvars.Context())
        if name in {"request_elicitation", "run_sheet"}:
            await pilot.pause(0.05)
            await pilot.press("escape")
        await asyncio.wait_for(task, timeout=1.0)

    protocol_methods = sorted(
        name
        for name, val in LiveFrontendView.__dict__.items()
        if callable(val) and not name.startswith("_")
    )
    # Run request_exit last so the app stays mounted for all other methods.
    ordered_methods = [m for m in protocol_methods if m != "request_exit"] + ["request_exit"]

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.05)
        reducer.begin_turn("contract", agent_name="dev")

        # Also cover store.notify() and dispatch_wake_payload() from empty context.
        async def _notify_and_wake() -> None:
            reducer.append_prose("notify-prose", agent_name="dev")
            store.notify()
            app.dispatch_wake_payload("wake-contract")

        await asyncio.create_task(_notify_and_wake(), context=contextvars.Context())
        await pilot.pause(0.05)

        for method_name in ordered_methods:
            await invoke_method(method_name, pilot)
            await pilot.pause(0.02)

        assert app.return_code in (None, 0)
