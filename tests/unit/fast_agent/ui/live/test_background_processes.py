from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from fast_agent.core.logging.events import Event
from fast_agent.event_progress import ProgressAction
from fast_agent.tools.shell_process import ManagedProcessSnapshot
from fast_agent.ui.live.background_processes import reconcile_processes
from fast_agent.ui.live.display_adapter import LiveProgressBusListener
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer


@pytest.mark.asyncio
async def test_partial_shell_events_preserve_progress_until_the_process_exits() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    listener = LiveProgressBusListener(store=store, reducer=reducer)

    async def emit(status: str, *, terminal: bool = False, **fields: Any) -> None:
        await listener.handle_event(
            Event(
                type="info",
                namespace="fast_agent.tools.shell_runtime",
                message="shell process lifecycle",
                data={
                    "data": {
                        "progress_action": ProgressAction.TOOL_PROGRESS,
                        "process_id": "process-1",
                        "process_status": status,
                        "tool_terminal": terminal,
                        **fields,
                    }
                },
            )
        )

    reducer.set_phase("running", "process · wait process-1")
    await emit("foreground", process_command="make test")
    assert not store.world.background_tasks
    await emit(
        "running", terminal=True, process_elapsed_seconds=7.0, process_total_output_bytes=8192
    )
    task = store.world.background_tasks["process-1"]
    assert (task.label, task.elapsed_s, task.progress_text) == ("make test", 7.0, "8KB")
    assert store.world.phase_detail == "wait process-1 · 8KB"

    # These end tool calls, not the underlying process.
    await emit("running", terminal=True)
    await emit("termination_failed", terminal=True)
    await emit("stopping", terminal=True)
    assert store.world.background_tasks["process-1"] == task
    assert store.world.phase_detail == "wait process-1 · 8KB"

    await emit("terminated", terminal=True)
    assert not store.world.background_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("transition", ["stop", "stop_before_first_sample", "reload"])
async def test_reconcile_rejects_stale_snapshots_after_stop_or_reload(transition: str) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    started = asyncio.Event()
    resume = asyncio.Event()
    snapshot = ManagedProcessSnapshot(
        process_id="process-1",
        command="make test",
        working_directory=".",
        status="running",
        elapsed_seconds=1.0,
        os_process_id=None,
        total_output_bytes=0,
        exit_code=None,
        lifecycle="persistent",
    )

    class Runtime:
        async def process_snapshots(
            self, *, active_background_only: bool = False
        ) -> tuple[ManagedProcessSnapshot, ...]:
            assert active_background_only
            started.set()
            await resume.wait()
            return (snapshot,)

    agent = SimpleNamespace(shell_runtime=Runtime())
    if transition != "stop_before_first_sample":
        reducer.update_shell_process_task("process-1", state="running", command="make test")
    async with asyncio.TaskGroup() as group:
        group.create_task(reconcile_processes(lambda: agent, reducer))
        await started.wait()
        if transition == "reload":
            agent = SimpleNamespace(shell_runtime=None)
        else:
            reducer.update_shell_process_task("process-1", state="exited")
        resume.set()
    assert not reducer.get_process_command("process-1")
    if transition == "reload":
        await reconcile_processes(lambda: agent, reducer)
    assert not store.world.background_tasks
