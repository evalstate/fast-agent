"""Project runtime inventories and manage the lifetime of idle cache warming.

A wake source is not a queued input. Inventory sampling continues during turns,
but only idle sessions own a warming scope. Never drain a provider inbox here.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from fast_agent.core.cache_warmer import format_status_summary
from fast_agent.core.logging.logger import get_logger
from fast_agent.integrations import hc_children as hc
from fast_agent.integrations.herdr_lifecycle import report_session_attached, report_session_warm
from fast_agent.ui.live.reducer import ActivityReducer, _resolve_provider_agent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from fast_agent.core.cache_warmer import WarmReason

logger = get_logger(__name__)


class IdleCacheWarming:
    """Hand off one live session between its idle monitor and its foreground turn."""

    def __init__(self) -> None:
        self._lease = asyncio.Lock()
        self._stop_idle: asyncio.Event | None = None

    @asynccontextmanager
    async def idle(self, stop: asyncio.Event) -> AsyncGenerator[None]:
        async with self._lease:
            self._stop_idle = stop
            try:
                yield
            finally:
                self._stop_idle = None

    @asynccontextmanager
    async def foreground(self) -> AsyncGenerator[None]:
        if self._stop_idle is not None:
            self._stop_idle.set()
        # The idle scope joins its in-flight ping before handing us the lease.
        # This is independent of the foreground turn's own tool-phase warming.
        async with self._lease:
            yield


@dataclass(frozen=True, slots=True)
class _WarmPlan:
    """Changes to inventory details must not restart a running cache warmer."""

    agent_name: str
    agent_id: int
    armed_until: float | None
    automatic: bool
    has_children: bool

    @property
    def reason(self) -> WarmReason:
        return "/warm" if self.armed_until is not None else "hc" if self.has_children else "events"


def _project_external_wake(
    reducer: ActivityReducer,
    active: bool,
    summary: str | None,
    *,
    count: int = 0,
    since: float | None = None,
    notify: bool = True,
) -> bool:
    """A continuous wait keeps its start time; leaving waiting resets the clock."""
    world = reducer.store.world
    if active and since is None:
        since = world.external_wake_since if world.external_wake_active else None
        if since is None:
            since = time.monotonic()
    return reducer.set_external_wake(active, summary or "", count=count, since=since, notify=notify)


def _project_inventory(reducer: ActivityReducer, agent: Any, attachments: hc.HcAttachments) -> bool:
    from fast_agent.ui.live.background_sources import project_sources

    world = reducer.store.world
    tasks, watches = project_sources(agent, attachments)
    # Shell events use bare process handles. Namespace server/worker handles so
    # that overlapping identifiers cannot overwrite each other or a process.
    inventory = {
        key: task for key, task in world.background_tasks.items() if task.kind == "shell_process"
    }
    inventory.update((f"{task.kind}:{task.task_id}", task) for task in tasks)
    changed = (
        world.background_tasks != inventory
        or world.background_watches != watches
        or world.wake_paused != attachments.event_wake_paused
    )
    if changed:
        world.background_tasks = inventory
        world.background_watches = watches
        world.wake_paused = attachments.event_wake_paused

    children = attachments.resuming
    events = 0 if world.wake_paused else len(attachments.event_waits)
    jobs = 0 if world.wake_paused else len(attachments.task_waits)
    count = len(children) + events + jobs
    parts: list[str] = []
    if children:
        names = ", ".join(c.name or c.address for c in children[:2])
        parts.append(f"{names} +{len(children) - 2}" if len(children) > 2 else names)
    if events:
        parts.append(f"{events} ev")
    if jobs:
        parts.append("1 task" if jobs == 1 else f"{jobs} tasks")
    wake_changed = _project_external_wake(
        reducer,
        count > 0,
        " · ".join(parts),
        count=count,
        since=hc.hc_waiting_since() if children else None,
        notify=False,
    )
    return changed or wake_changed


async def _periodic(refresh: Callable[[], Awaitable[object]], interval: float) -> None:
    """Each provider owns its polling cadence; a slow read never queues more reads."""
    while True:
        try:
            await refresh()
        except Exception:
            logger.debug(f"Background refresh failed: {refresh}", exc_info=True)
            await asyncio.sleep(1)
        await asyncio.sleep(interval)


async def idle_cache_and_wake_status_pump(
    *,
    prompt_provider: Any,
    reducer: ActivityReducer,
    get_agent_name: Callable[[], str],
    is_idle: Callable[[], bool],
    idle_cache_warming: IdleCacheWarming | None = None,
) -> None:
    """Run the inventory continuously, but hold a cache lease only while idle.

    A lease can take a full provider timeout to release. The desired plan is
    latest-only: on release we re-read it, never replay stale agent transitions.
    """
    from fast_agent.ui.live.background_processes import reconcile_processes

    warming = idle_cache_warming or IdleCacheWarming()
    world = reducer.store.world
    desired: _WarmPlan | None = None
    transition = asyncio.Event()
    last_report: str | None = None
    next_tick = 0.0
    next_health_check = 0.0

    def current_agent() -> Any:
        return _resolve_provider_agent(prompt_provider, get_agent_name())

    async def inventory() -> None:
        nonlocal desired, last_report, next_tick, next_health_check
        name = get_agent_name()
        agent = current_agent()
        events, tasks, paused = hc.active_background_waits(agent)
        attachments = replace(
            hc.current_hc_attachments(),
            event_waits=events,
            task_waits=tasks,
            event_wake_paused=paused,
        )
        changed = _project_inventory(reducer, agent, attachments)
        now = time.monotonic()
        inspecting = reducer.store.inspector_open and reducer.store.inspector_tab == "mcp"
        if inspecting or (world.mcp_servers and now >= next_health_check):
            # Health also drives status-bar warnings while F4 is closed.
            # Reuse the inventory tick; no diagnostics or discovery RPCs.
            next_health_check = now + 1.0
            inspected = (
                agent
                if world.agent_name == name
                else _resolve_provider_agent(prompt_provider, world.agent_name)
            )
            changed |= reducer.sync_mcp_and_ptc(inspected, notify=False)
        idle = is_idle()
        if changed or (idle and world.external_wake_active and now >= next_tick):
            reducer.store.notify()
            next_tick = now + 1.0

        summary = hc.format_status_summary(attachments, world.running_processes) if idle else None
        if summary != last_report:
            report_session_attached(summary)
            last_report = summary

        plan = None
        if idle:
            warmer = getattr(agent, "cache_warmer", None)
            plan = _WarmPlan(
                name,
                id(agent),
                getattr(warmer, "armed_until", None),
                world.external_wake_active,
                bool(attachments.resuming),
            )
        if plan != desired:
            desired = plan
            transition.set()

    async def warm() -> None:
        if desired is None:
            transition.clear()
            await transition.wait()
            return
        async with warming.idle(transition):
            # Foreground (or a previous ping) may have delayed us. Re-read the
            # plan and host state only after acquiring the lease.
            transition.clear()
            plan = desired
            if plan is None:
                return
            if is_idle() and get_agent_name() == plan.agent_name:
                owner = _resolve_provider_agent(prompt_provider, plan.agent_name)
                if id(owner) == plan.agent_id:
                    await warm_scope(plan, owner)
                    return
        await asyncio.sleep(0.25)

    async def warm_scope(plan: _WarmPlan, owner: Any) -> None:
        warmer = getattr(owner, "cache_warmer", None)

        def report(line: str | None = None) -> None:
            if (
                plan.agent_name != get_agent_name()
                or _resolve_provider_agent(prompt_provider, plan.agent_name) is not owner
            ):
                return
            status = warmer.status() if warmer is not None else None
            if line and status is not None and status.state == "failed":
                reducer.add_notice("warning", line)
            if line is None:
                reducer.sync_cache_warmer(warmer)
            if transition.is_set() or desired is not plan:
                # The finishing ping may fail, but it no longer owns idle
                # status or session accounting. Foreground will sync on entry.
                return
            if status is not None:
                report_session_warm(format_status_summary(status))
            if line is not None:
                reducer.sync_world_from_provider(prompt_provider, plan.agent_name)

        armed = plan.armed_until is not None
        scope = (
            warmer.keep_warm(
                plan.reason, automatic=plan.automatic, armed=armed, stop=transition, report=report
            )
            if warmer is not None and (armed or plan.automatic)
            else nullcontext()
        )
        async with scope:
            try:
                while not transition.is_set():
                    report()
                    expiry = world.cache_warm_lapses_at
                    remaining = expiry - time.time() if expiry else 0
                    delay = min(5.0, remaining) if 0 < remaining < 600 else 15.0
                    try:
                        await asyncio.wait_for(transition.wait(), timeout=delay)
                    except TimeoutError:
                        pass
            finally:
                transition.set()
                report_session_warm(None)

    async def processes() -> None:
        await reconcile_processes(current_agent, reducer)

    async def children() -> None:
        await hc.refresh_hc_attachments(reuse_recent=True)

    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(_periodic(children, 2))
            group.create_task(_periodic(processes, 1))
            group.create_task(_periodic(inventory, 0.25))
            await _periodic(warm, 0)
    finally:
        report_session_attached(None)
