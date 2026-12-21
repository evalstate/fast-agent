"""Read-only inspector projections of the current agent's background work."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, TypeGuard

from fast_agent.session.history_agent import HistoryAgent
from fast_agent.ui.live.model import BackgroundTaskSnapshot, BackgroundWatchSnapshot
from fast_agent.ui.live.styles import sanitize_display_text

if TYPE_CHECKING:
    from typing import Literal

    from fast_agent.a2a.remote_agent import A2ARemoteAgent
    from fast_agent.integrations.hc_children import HcAttachments
    from fast_agent.mcp.mcp_aggregator import MCPAggregator
    from fast_agent.mcp.tasks_manager import TaskEntry


def _label(text: str) -> str:
    return sanitize_display_text(text, preserve_newlines=False)


def _task_state(
    entry: TaskEntry,
) -> tuple[Literal["running", "completed", "failed", "blocked"], str]:
    # Prefer controlled descriptions to server messages: the latter can echo
    # invocation data, bearer IDs, or authorization URLs.
    if entry.expired:
        return "failed", "Task expired or is no longer available"
    match entry.status:
        case "failed":
            return "failed", "Task failed"
        case "cancelled":
            return "completed", "Cancelled"
        case "completed" if entry.result is not None:
            if entry.result.is_error:
                return "failed", "Tool returned an error"
            return "completed", "Result available"
        case "input_required":
            return "blocked", f"Input required · /tasks input {entry.handle}"
    if entry.last_poll_error:
        if entry.watcher_task is None:
            return "blocked", f"Polling stopped · /tasks status {entry.handle}"
        return "running", "Retrying after a poll error"
    if entry.cancellation_requested:
        return "running", "Cancellation requested"
    if entry.status == "completed":
        return "running", "Fetching result"
    return "running", ""


def _mcp_tasks(aggregator: MCPAggregator) -> list[BackgroundTaskSnapshot]:
    if not aggregator.has_tracked_tasks():
        return []  # The .tasks property would instantiate and register an unused source.
    tasks = []
    for entry in aggregator.tasks.entries():
        if entry.is_terminal and entry.consumed:
            continue
        state, detail = _task_state(entry)
        server = aggregator.server_display_name(entry.server_name)
        tasks.append(
            BackgroundTaskSnapshot(
                task_id=entry.handle,
                kind="mcp_task",
                label=_label(f"{server}/{entry.tool_name}"),
                state=state,
                progress_text=detail,
                wake=entry.wake,
            )
        )
    return tasks


def _mcp_watches(aggregator: MCPAggregator) -> list[BackgroundWatchSnapshot]:
    return [
        BackgroundWatchSnapshot(
            label=_label(f"{sub.server_name}/{sub.name}"),
            wake=sub.wake,
            delivery=sub.delivery,
            detail="Retrying" if sub.last_error else "Once" if sub.once else "",
        )
        for sub in aggregator.list_active_event_subscriptions()
        if sub.status == "active"
    ]


def _is_mcp_aggregator(aggregator: object) -> TypeGuard[MCPAggregator]:
    # An existing aggregator already loaded the SDK; the idle inspector needn't.
    if "fast_agent.mcp.mcp_aggregator" not in sys.modules:
        return False
    from fast_agent.mcp.mcp_aggregator import MCPAggregator

    return isinstance(aggregator, MCPAggregator)


def _is_a2a_remote_agent(agent: object) -> TypeGuard[A2ARemoteAgent]:
    # A remote agent would already have loaded its class. Don't import the
    # A2A SDK just to rule it out for a local workflow or tool agent.
    if "fast_agent.a2a.remote_agent" not in sys.modules:
        return False
    from fast_agent.a2a.remote_agent import A2ARemoteAgent

    return isinstance(agent, A2ARemoteAgent)


def _a2a_tasks(agent: A2ARemoteAgent) -> list[BackgroundTaskSnapshot]:
    pending = set(agent.task_status_summary().pending_task_ids)
    tasks = []
    # The A2A agent retains its task states in insertion order until reset.
    # Number against the entire history so finishing one task doesn't renumber another.
    for index, (remote_id, status) in enumerate(agent.task_states.items(), start=1):
        if remote_id not in pending:
            continue
        blocked = status == "TASK_STATE_INPUT_REQUIRED"
        handle = f"a2a-{index}"
        tasks.append(
            BackgroundTaskSnapshot(
                task_id=handle,
                kind="a2a_task",
                label=_label(agent.name),
                state="blocked" if blocked else "running",
                progress_text="Input required" if blocked else "",
            )
        )
    return tasks


def project_sources(
    agent: Any, attachments: HcAttachments
) -> tuple[list[BackgroundTaskSnapshot], list[BackgroundWatchSnapshot]]:
    """Project existing local state only; do not poll or drain any source."""
    if isinstance(agent, HistoryAgent):
        agent = agent.agent
    aggregator = getattr(agent, "aggregator", None)
    if _is_mcp_aggregator(aggregator):
        tasks = _mcp_tasks(aggregator)
        watches = _mcp_watches(aggregator)
    elif _is_a2a_remote_agent(agent):
        tasks, watches = _a2a_tasks(agent), []
    else:
        # The legacy labels may carry arguments or a task handle after the name.
        tasks = [
            BackgroundTaskSnapshot(
                task_id=f"wait-{index}",
                kind="mcp_task",
                label=_label(label.partition(" (")[0]),
                wake=True,
            )
            for index, label in enumerate(attachments.task_waits, start=1)
        ]
        watches = [
            BackgroundWatchSnapshot(_label(label.partition(" (")[0]), wake=True)
            for label in attachments.event_waits
        ]

    tasks.extend(
        BackgroundTaskSnapshot(
            task_id=child.address,
            kind="hc_worker",
            label=_label(child.name or child.address),
            wake=True,
        )
        for child in attachments.resuming
    )
    if attachments.services:
        noun = "service" if attachments.services == 1 else "services"
        tasks.append(
            BackgroundTaskSnapshot(
                task_id="services",
                kind="hc_worker",
                label=f"{attachments.services} hc {noun}",
                wake=False,
            )
        )
    return tasks, watches
