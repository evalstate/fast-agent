"""Reconcile the live inspector's shell rows from the managed shell runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from fast_agent.tools.shell_runtime import ShellRuntime
    from fast_agent.ui.live.reducer import ActivityReducer


async def reconcile_processes(get_agent: Callable[[], object], reducer: ActivityReducer) -> None:
    """Refresh the active agent's running background handles without polling their output."""
    store = reducer.store
    world = store.world
    runtime: ShellRuntime | None = getattr(get_agent(), "shell_runtime", None)
    reducer.bind_shell_runtime(runtime)
    revision = reducer.shell_exit_revision
    before = {
        pid: task for pid, task in world.background_tasks.items() if task.kind == "shell_process"
    }
    snapshots = await runtime.process_snapshots(active_background_only=True) if runtime else ()
    # An exit may arrive even before the first row for that handle was published.
    if (
        reducer.shell_exit_revision != revision
        or getattr(get_agent(), "shell_runtime", None) is not runtime
    ):
        return

    running = {snapshot.process_id: snapshot for snapshot in snapshots}
    changed = False
    for pid in dict.fromkeys((*before, *running)):
        # Durable snapshots involve I/O. A launch, poll, or stop may have projected
        # a newer event while we awaited the snapshot; leave that row for the next tick.
        if world.background_tasks.get(pid) is not before.get(pid):
            continue
        snapshot = running.get(pid)
        if snapshot is None:
            changed |= reducer.update_shell_process_task(pid, state="exited", notify=False)
        else:
            reducer.register_process_command(pid, snapshot.command)
            changed |= reducer.update_shell_process_task(
                pid,
                state="running",
                command=snapshot.command,
                elapsed_s=snapshot.elapsed_seconds,
                output_bytes=snapshot.total_output_bytes,
                notify=False,
            )
    if changed:
        store.notify()
