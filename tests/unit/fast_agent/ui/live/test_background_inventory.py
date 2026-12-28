"""Inventory, wake clock and queue must agree without consuming or double counting work."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace

import pytest
from rich.cells import cell_len

from fast_agent.core.cache_warmer import WarmStatus
from fast_agent.integrations.hc_children import HcAttachments, HcChild
from fast_agent.mcp.background_wake import BackgroundWaitItem, BackgroundWake
from fast_agent.ui.live.background_monitor import (
    _project_inventory,
    idle_cache_and_wake_status_pump,
)
from fast_agent.ui.live.model import (
    BackgroundTaskSnapshot,
    QueuedInputMessage,
    SessionActivityStore,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_inspector_lines, render_status_bar
from fast_agent.ui.live.styles import ASCII_GLYPHS, UNICODE_GLYPHS


def test_inventory_keeps_the_three_counts_independent() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    world = store.world
    # The child and the shell happen to have the same handle.
    world.background_tasks["process-1"] = BackgroundTaskSnapshot(
        task_id="process-1", kind="shell_process", label="make build", elapsed_s=71
    )
    attached = HcAttachments(
        resuming=(HcChild("process-1", "reviewer"),),
        event_waits=("jobs/changed",),
        task_waits=("jobs/test",),
    )
    assert _project_inventory(reducer, None, attached)
    assert not _project_inventory(reducer, None, attached)
    assert world.running_processes == 1
    assert world.external_wake_count == 3
    assert not store.queued_inputs
    bar = render_status_bar(world, cols=120, show_startup_hints=True).plain
    assert "▷ 1" in bar and "⧗ reviewer · 1 ev · 1 task" in bar

    store.queued_inputs.extend(
        [
            QueuedInputMessage("q1", "hc_peer", "reviewer", '<hc from="reviewer">ready</hc>'),
            QueuedInputMessage("q2", "user", None, "Check the release notes"),
        ]
    )
    world.background_tasks["blocked"] = BackgroundTaskSnapshot(
        task_id="task-2", kind="mcp_task", label="jobs/promote", state="blocked"
    )
    rows = render_inspector_lines(store, cols=100, tab="tasks")
    body = "\n".join(line.plain for line in rows)
    assert (
        body.index("task-2") < body.index("Running") < body.index("Watching") < body.index("Queued")
    )
    assert "reviewer: ready" in body and "you: Check the release notes" in body
    assert "1m11s" in body
    assert body.count("jobs/test") == 1 and len(store.queued_inputs) == 2
    assert "task-2 needs input" in render_status_bar(world, cols=120).plain
    assert _project_inventory(reducer, None, HcAttachments())
    assert list(world.background_tasks) == ["process-1"]
    assert world.external_wake_since is None
    assert len(store.queued_inputs) == 2


@pytest.mark.parametrize("cols", [24, 36, 68, 132])
def test_attention_and_wake_state_fit_without_color(cols: int) -> None:
    store = SessionActivityStore()
    _project_inventory(
        ActivityReducer(store),
        None,
        HcAttachments(event_waits=("CI/事件" * 12,), event_wake_paused=True),
    )
    store.world.background_tasks["task-7"] = BackgroundTaskSnapshot(
        task_id="task-7", kind="mcp_task", label="long name " * 20, state="failed"
    )
    assert not store.world.external_wake_active
    for glyphs in (ASCII_GLYPHS, UNICODE_GLYPHS):
        lines = render_inspector_lines(store, cols=cols, tab="tasks", glyphs=glyphs, no_color=True)
        assert all(cell_len(line.plain) <= cols for line in lines)
        body = "\n".join(line.plain for line in lines)
        assert "MCP wake paused" in body and "task-7" in body and "failed" in body


@pytest.mark.asyncio
async def test_busy_inventory_and_warming_transitions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HC_TERMINAL_ID", raising=False)
    enters: list[str] = []
    waits = [BackgroundWaitItem(kind="event", label="jobs/update")]
    wake = BackgroundWake(max_consecutive_wakes=1)
    wake.register_source(SimpleNamespace(active_wait_items=lambda: waits))  # ty: ignore[invalid-argument-type]
    release = asyncio.Event()

    @asynccontextmanager
    async def keep_warm(reason: str, **_kwargs: object):
        enters.append(reason)
        try:
            yield
        finally:
            enters.append("exit")
            await release.wait()

    store = SessionActivityStore()
    world = store.world
    agent = SimpleNamespace(
        background_wake=wake,
        cache_warmer=SimpleNamespace(
            keep_warm=keep_warm, status=lambda: WarmStatus("off", None, None, None, None, (), None)
        ),
    )
    idle = False
    pump = asyncio.create_task(
        idle_cache_and_wake_status_pump(
            prompt_provider=SimpleNamespace(_agent=lambda _name: agent),
            reducer=ActivityReducer(store),
            get_agent_name=lambda: "ops",
            is_idle=lambda: idle,
        )
    )
    try:
        async with asyncio.timeout(5):
            while not world.background_watches:
                await asyncio.sleep(0.01)
            assert not enters
            idle = True
            while not enters:
                await asyncio.sleep(0.01)
            waits.append(BackgroundWaitItem(kind="task", label="jobs/deploy"))
            while world.external_wake_count != 2:
                await asyncio.sleep(0.01)
            assert enters == ["events"]
            wake.record_wake_turn()
            while not world.wake_paused or enters[-1] != "exit":
                await asyncio.sleep(0.01)
            assert len(world.background_tasks) == len(world.background_watches) == 1
            assert not world.external_wake_active
            assert "MCP wake paused" in render_status_bar(world, cols=100).plain
            # Releasing an in-flight cache request must not block projection.
            wake.reset_wake_budget()
            while not world.external_wake_active:
                await asyncio.sleep(0.01)
            assert enters == ["events", "exit"]
            release.set()
            while enters[-1] == "exit":
                await asyncio.sleep(0.01)
            assert world.external_wake_active
    finally:
        release.set()
        pump.cancel()
        with suppress(asyncio.CancelledError):
            await pump
    assert enters == ["events", "exit", "events", "exit"]
