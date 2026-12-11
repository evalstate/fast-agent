"""Background-wake turns start outside the Textual app context and must not crash it."""

from __future__ import annotations

import asyncio
import contextvars

import pytest

from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.widgets import AssistantProseWidget
from fast_agent.ui.live.workbench_app import WorkbenchApp


@pytest.mark.asyncio
async def test_wake_turn_dispatched_from_outside_the_app_context_mounts_widgets() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sent: list[object] = []

    async def fake_send(payload: object, _agent: str) -> None:
        sent.append(payload)
        reducer.append_prose("PULSE", agent_name="dev")
        reducer.finalize_prose(agent_name="dev")

    app = WorkbenchApp(send_func=fake_send, reducer=reducer, store=store, default_agent="dev")

    async with app.run_test(size=(100, 30)) as pilot:

        async def wake_pump() -> None:
            app.dispatch_wake_payload("background event")

        # The real wake pump task is created before the app runs, so it has no active app.
        await asyncio.create_task(wake_pump(), context=contextvars.Context())
        await pilot.pause(0.2)

        assert sent == ["background event"]
        assert app.return_code is None
        assert len(app.query(AssistantProseWidget)) == 1
