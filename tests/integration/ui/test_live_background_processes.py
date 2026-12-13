from __future__ import annotations

import asyncio
import logging
import os
import shlex
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.core.logging.events import Event
from fast_agent.tools.shell_process import process_result_metadata
from fast_agent.tools.shell_runtime import ShellRuntime
from fast_agent.ui.live.background_processes import reconcile_processes
from fast_agent.ui.live.display_adapter import LiveProgressBusListener
from fast_agent.ui.live.model import BackgroundTaskSnapshot, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.utils.tool_names import POLL_PROCESS_TOOL_NAME, TERMINATE_PROCESS_TOOL_NAME

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.name == "nt", reason="uses a POSIX shell"),
]


class LifecycleLogger(logging.Logger):
    def __init__(self) -> None:
        super().__init__("live-background-processes-test")
        self.events: list[Event] = []
        self.auto_awaiting = asyncio.Event()

    def info(self, msg: object, *args: Any, **kwargs: Any) -> None:
        data = kwargs.get("data")
        if isinstance(data, dict) and "progress_action" in data:
            self.events.append(
                Event(type="info", namespace=self.name, message=str(msg), data={"data": data})
            )
            if data.get("process_status") == "foreground":
                self.auto_awaiting.set()

    async def deliver(self, listener: LiveProgressBusListener) -> None:
        for event in self.events:
            await listener.handle_event(event)
        self.events.clear()


def _command(directory: Path, *, exit_code: int = 0) -> str:
    project = directory / "gated_process.py"
    project.write_text(
        "from pathlib import Path\n"
        "import time\n"
        "print('ready', flush=True)\n"
        "deadline = time.monotonic() + 10\n"
        "while not Path('release').exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.01)\n"
        "print('retained output from the process', flush=True)\n"
        f"raise SystemExit({exit_code})\n"
    )
    return shlex.join([sys.executable, str(project)])


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["success", "failure", "stop"])
async def test_live_shell_rows_follow_real_managed_processes(tmp_path: Path, finish: str) -> None:
    logger = LifecycleLogger()
    runtime = ShellRuntime("test", logger, working_directory=tmp_path)
    agent = SimpleNamespace(shell_runtime=runtime)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    listener = LiveProgressBusListener(store=store, reducer=reducer)
    store.world.background_tasks["mcp-1"] = BackgroundTaskSnapshot("mcp-1", "mcp_task", "unrelated")
    try:
        result = await runtime.execute(
            {
                "command": _command(tmp_path, exit_code=7 if finish == "failure" else 0),
                "background": True,
                "lifecycle": "session",
            }
        )
        launched = process_result_metadata(result)
        assert launched is not None and launched["process_status"] == "running"
        pid = launched["process_id"]
        await logger.deliver(listener)
        assert store.world.background_tasks[pid].state == "running"
        async with asyncio.timeout(5):
            while store.world.background_tasks[pid].progress_text != "6B":
                await reconcile_processes(lambda: agent, reducer)
                await asyncio.sleep(0.02)
        assert store.world.background_tasks[pid].elapsed_s > 0

        if finish == "stop":
            result = await runtime.call_tool(TERMINATE_PROCESS_TOOL_NAME, {"process_id": pid})
            assert not result.is_error
            await logger.deliver(listener)
            assert pid not in store.world.background_tasks
        else:
            (tmp_path / "release").touch()
            # No shell tool call or progress event occurs after the real process exits.
            # Only the inspector's periodic reconciliation can remove the stale row.
            async with asyncio.timeout(5):
                while pid in store.world.background_tasks:
                    await reconcile_processes(lambda: agent, reducer)
                    await asyncio.sleep(0.02)
            assert not logger.events
            result = await runtime.call_tool(
                POLL_PROCESS_TOOL_NAME, {"process_id": pid, "wait_sec": 0}
            )
            completed = process_result_metadata(result)
            assert completed is not None
            assert completed["process_status"] == ("failed" if finish == "failure" else "completed")
            assert "retained output from the process" in str(result.content)
            await logger.deliver(listener)
            assert pid not in store.world.background_tasks
        await reconcile_processes(lambda: agent, reducer)
        assert list(store.world.background_tasks) == ["mcp-1"]
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_foreground_auto_await_only_becomes_background_when_it_yields(tmp_path: Path) -> None:
    logger = LifecycleLogger()
    runtime = ShellRuntime(
        "test",
        logger,
        working_directory=tmp_path,
        idle_yield_seconds=0.05,
        foreground_auto_await_max_seconds=0.5,
    )
    agent = SimpleNamespace(shell_runtime=runtime)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    listener = LiveProgressBusListener(store=store, reducer=reducer)
    try:
        async with asyncio.TaskGroup() as tg:
            execute = tg.create_task(runtime.execute({"command": _command(tmp_path)}))
            await asyncio.wait_for(logger.auto_awaiting.wait(), timeout=5)
            await logger.deliver(listener)
            await reconcile_processes(lambda: agent, reducer)
            assert not store.world.background_tasks
        metadata = process_result_metadata(execute.result())
        assert metadata is not None and metadata["process_yield_reason"] == "auto_await_cap"
        # Reconciliation does not depend on a progress event arriving at the UI.
        await reconcile_processes(lambda: agent, reducer)
        assert store.world.background_tasks[metadata["process_id"]].elapsed_s >= 0.5
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_attached_durable_process_is_reconciled_without_consuming_output(
    tmp_path: Path,
) -> None:
    logger = LifecycleLogger()
    root = tmp_path / "durable"
    owner = ShellRuntime("test", logger, working_directory=tmp_path, durable_process_root=root)
    observer = ShellRuntime("test", logger, working_directory=tmp_path, durable_process_root=root)
    agent = SimpleNamespace(shell_runtime=observer)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    try:
        result = await owner.execute({"command": _command(tmp_path), "background": True})
        metadata = process_result_metadata(result)
        assert metadata is not None and metadata["process_status"] == "running"
        pid = metadata["process_id"]
        await reconcile_processes(lambda: agent, reducer)
        assert pid not in store.world.background_tasks  # Unattached records are not session tasks.
        await observer.attach_durable_process(pid)
        await reconcile_processes(lambda: agent, reducer)
        assert store.world.background_tasks[pid].state == "running"
        (tmp_path / "release").touch()
        async with asyncio.timeout(5):
            while pid in store.world.background_tasks:
                await reconcile_processes(lambda: agent, reducer)
                await asyncio.sleep(0.02)
        assert not await observer.process_snapshots(active_background_only=True)
        retained = await observer.process_snapshots()
        assert [(p.process_id, p.status) for p in retained] == [(pid, "completed")]
        result = await observer.call_tool(
            POLL_PROCESS_TOOL_NAME, {"process_id": pid, "wait_sec": 0}
        )
        finished = process_result_metadata(result)
        assert finished is not None and finished["process_status"] == "completed"
        assert "retained output from the process" in str(result.content)
    finally:
        (tmp_path / "release").touch(exist_ok=True)
        await observer.close()
        await owner.close()
