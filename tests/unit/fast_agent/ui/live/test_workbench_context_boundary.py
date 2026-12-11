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
                app.set_disclosure("detail")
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


@pytest.mark.asyncio
async def test_finding7_ready_wake_at_startup_waits_for_mount_and_adoption() -> None:
    from contextlib import suppress
    from types import SimpleNamespace

    from mcp.types import TextContent

    from fast_agent.ui.live.controller import background_wake_pump

    class _Wake:
        def __init__(self) -> None:
            self.ready = asyncio.Event()
            self.ready.set()
            self.calls = 0

        async def wait_for_wake(self) -> None:
            await self.ready.wait()

        def take_wake_messages(self) -> list[PromptMessageExtended]:
            self.calls += 1
            self.ready.clear()
            return [
                PromptMessageExtended(
                    role="user", content=[TextContent(type="text", text="wake-msg")]
                )
            ]

        def record_wake_turn(self) -> None:
            pass

    wake = _Wake()
    provider = SimpleNamespace(_agent=lambda _: SimpleNamespace(background_wake=wake))
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    seen: list[tuple[bool, bool]] = []
    wake_ran = asyncio.Event()
    adopted_gate = asyncio.Event()
    adopted = asyncio.create_task(adopted_gate.wait())

    async def send(_payload: object, _agent: str) -> None:
        seen.append((app._ui_mounted, app._in_app_context()))
        wake_ran.set()

    app = WorkbenchApp(
        send_func=send,
        store=store,
        reducer=reducer,
        adopted_turn_task=adopted,
    )
    pump = asyncio.create_task(
        background_wake_pump(
            prompt_provider=provider,
            get_agent_name=lambda: "a",
            is_idle=lambda: (
                not app._stopping
                and not app.is_turn_active
                and not app.is_suspended_for_shell
                and store.active_elicitation is None
                and app._open_sheet() is None
            ),
            dispatch_wake_payload=app.dispatch_wake_payload,
        )
    )
    # Even before run_async mounts, pump must see not-idle and never start wake early.
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert wake.calls == 0
    assert seen == []

    async def driver(pilot: Any) -> None:
        try:
            await pilot.pause(0.05)
            # While adopted turn is still pending, wake has still not started.
            assert wake.calls == 0
            assert seen == []
            adopted_gate.set()
            await asyncio.wait_for(wake_ran.wait(), timeout=2.0)
        finally:
            app.exit()

    try:
        await app.run_async(headless=True, auto_pilot=driver)
        assert seen == [(True, True)]
        assert wake.calls == 1
    finally:
        adopted_gate.set()
        pump.cancel()
        with suppress(asyncio.CancelledError):
            await pump


@pytest.mark.asyncio
async def test_finding7_pre_mount_wake_queues_for_mount_and_post_teardown_ignored() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sent: list[object] = []
    ran = asyncio.Event()

    async def fake_send(payload: object, _agent: str) -> None:
        sent.append(payload)
        ran.set()

    app = WorkbenchApp(send_func=fake_send, reducer=reducer, store=store, default_agent="dev")
    # Dispatch before mount: must queue without starting a turn or touching mounted widgets.
    app.dispatch_wake_payload("early-wake")
    assert app._active_turn_task is None
    assert len(store.queued_inputs) == 1
    assert sent == []

    async with app.run_test(size=(100, 30)) as pilot:
        await asyncio.wait_for(ran.wait(), timeout=2.0)
        await pilot.pause(0.02)
        assert sent == ["early-wake"]
        assert store.queued_inputs == []

    # After teardown/unmount: wake dispatch is ignored.
    app.dispatch_wake_payload("post-teardown-wake")
    assert app._active_turn_task is None
    assert store.queued_inputs == []


@pytest.mark.asyncio
async def test_finding8_completed_unretired_turn_queues_submits_no_parallel_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    gate = asyncio.Event()
    new_user_started = asyncio.Event()
    wake_started = asyncio.Event()
    running: list[object] = []

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    loop = asyncio.get_running_loop()

    def submit_between_finish_and_done_cb() -> None:
        app._enqueue_or_run("new user")
        app.dispatch_wake_payload("wake")

    async def fake_exec(payload: object) -> None:
        if payload == "old":
            loop.call_soon(submit_between_finish_and_done_cb)
            return
        running.append(payload)
        if payload == "new user":
            new_user_started.set()
            await gate.wait()
        elif payload == "wake":
            wake_started.set()

    monkeypatch.setattr(app, "_execute_single_turn", fake_exec)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.02)
        app._start_turn_task("old")
        await asyncio.wait_for(new_user_started.wait(), timeout=2.0)
        for _ in range(4):
            await asyncio.sleep(0)
        # Only "new user" may be running; "wake" must remain queued (no parallel turn).
        assert running == ["new user"]
        assert len(store.queued_inputs) == 1

        gate.set()
        await asyncio.wait_for(wake_started.wait(), timeout=2.0)
        await asyncio.sleep(0)
        assert running == ["new user", "wake"]
        assert store.queued_inputs == []
        assert app._active_turn_task is None


@pytest.mark.asyncio
async def test_finding8_workbench_handoff_drains_queue_when_transferred_task_already_finished() -> (
    None
):
    from fast_agent.ui.live.model import QueuedInputMessage

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sent: list[object] = []
    drained = asyncio.Event()

    async def fake_send(payload: object, _agent: str) -> None:
        sent.append(payload)
        drained.set()

    finished_task = asyncio.create_task(asyncio.sleep(0))
    await finished_task
    assert finished_task.done()

    reducer.enqueue_input(
        QueuedInputMessage(
            queue_id="q-wb-1",
            source="user",
            sender=None,
            text="queued-for-wb",
        )
    )

    app = WorkbenchApp(
        send_func=fake_send,
        reducer=reducer,
        store=store,
        default_agent="dev",
        adopted_turn_task=finished_task,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await asyncio.wait_for(drained.wait(), timeout=2.0)
        await pilot.pause(0.02)
        assert sent == ["queued-for-wb"]
        assert store.queued_inputs == []


@pytest.mark.asyncio
async def test_m10_wake_stays_bound_to_source_agent_across_agent_switch() -> None:
    """M10: A wake taken for agent A delivers to A even if current_agent switches to B before send."""
    from contextlib import suppress
    from types import SimpleNamespace

    from mcp.types import TextContent

    from fast_agent.ui.live.controller import background_wake_pump

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    received: list[tuple[str | None, str]] = []
    delivered = asyncio.Event()

    class _Wake:
        async def wait_for_wake(self) -> None:
            pass

        def take_wake_messages(self) -> list[PromptMessageExtended]:
            return [
                PromptMessageExtended(
                    role="user", content=[TextContent(type="text", text="A-only event")]
                )
            ]

        def record_wake_turn(self) -> None:
            pass

    async def fake_send(payload: Any, agent: str) -> None:
        received.append((payload.first_text(), agent))
        delivered.set()

    agents = {name: SimpleNamespace(background_wake=_Wake()) for name in ("A", "B")}
    provider = SimpleNamespace(_agent=lambda name: agents[name])
    app = WorkbenchApp(
        send_func=fake_send,
        reducer=reducer,
        store=store,
        default_agent="A",
        prompt_provider=provider,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        def dispatch(payload: Any) -> None:
            asyncio.get_running_loop().call_soon(app.set_active_agent, "B")
            app.dispatch_wake_payload(payload)

        pump = asyncio.create_task(
            background_wake_pump(
                prompt_provider=provider,
                get_agent_name=lambda: app.current_agent,
                is_idle=lambda: not app.is_turn_active,
                dispatch_wake_payload=dispatch,
            )
        )
        try:
            await asyncio.wait_for(delivered.wait(), timeout=2.0)
            assert received == [("A-only event", "A")]
            assert app.current_agent == "B"
        finally:
            pump.cancel()
            with suppress(asyncio.CancelledError):
                await pump


@pytest.mark.asyncio
async def test_m10_wake_for_removed_agent_is_visibly_discarded_not_retargeted() -> None:
    """M10: If a wake's target agent no longer exists when it runs, visibly discard it."""
    from types import SimpleNamespace

    from mcp.types import TextContent

    from fast_agent.ui.live.controller import BoundWakePayload
    from fast_agent.ui.live.model import LifecycleNoticeItem

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    received: list[tuple[Any, str]] = []

    async def fake_send(payload: Any, agent: str) -> None:
        received.append((payload, agent))

    agents: dict[str, Any] = {"B": SimpleNamespace()}
    provider = SimpleNamespace(_agent=lambda name: agents[name])
    app = WorkbenchApp(
        send_func=fake_send,
        reducer=reducer,
        store=store,
        default_agent="B",
        prompt_provider=provider,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.dispatch_wake_payload(
            BoundWakePayload(
                payload=PromptMessageExtended(
                    role="user", content=[TextContent(type="text", text="ghost event")]
                ),
                target_agent="A",
            )
        )
        await pilot.pause(0.05)
        assert received == []
        warnings = [
            item
            for item in store.pre_turn_notices
            if isinstance(item, LifecycleNoticeItem)
            and item.kind == "warning"
            and "unavailable agent 'A'" in item.message
        ]
        assert len(warnings) == 1
