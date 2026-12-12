"""Read-only Tasks & Queue view shared by Workbench and Stream."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.cells import cell_len
from rich.text import Text

from fast_agent.ui.live.queue_preview import queue_preview
from fast_agent.ui.live.status_bar import _fit_line, _format_wait_elapsed, _join_left_right
from fast_agent.ui.live.styles import resolve_style

if TYPE_CHECKING:
    from rich.style import Style

    from fast_agent.ui.live.model import BackgroundTaskSnapshot, SessionActivityStore
    from fast_agent.ui.live.styles import GlyphSet


def render_tasks(
    store: SessionActivityStore, *, cols: int, glyphs: GlyphSet, no_color: bool
) -> list[Text]:
    """Put actionable states first. Each job appears once, even if it can also wake us."""
    world = store.world
    g = glyphs
    strong = resolve_style("strong", no_color=no_color)
    muted = resolve_style("muted", no_color=no_color)
    accent = resolve_style("role.peer", no_color=no_color)
    warn = resolve_style("state.attention", no_color=no_color)
    fail = resolve_style("state.fail", no_color=no_color)
    lines: list[Text] = [Text()] if cols >= 64 else []

    def heading(label: str, count: int, shortcut: str = "") -> None:
        if len(lines) > 1:
            lines.append(Text())
        title = Text(label, style=strong)
        title.append(f"  {count}", style=accent)
        if cell_len(shortcut) + len(title) + 2 > cols:
            shortcut = ""
        lines.append(_join_left_right(title, Text(shortcut, style=muted), cols=cols))

    def row(left: Text, right: str, style: Style) -> None:
        # Don't let a long command hide a handle or an actionable status.
        tail = Text(right, style=style)
        if right and cell_len(right) + min(cell_len(left.plain), 40) + 3 > cols:
            lines.append(_fit_line(left, cols))
            tail = Text("   ").append_text(tail)
            lines.append(_fit_line(tail, cols))
        else:
            lines.append(_join_left_right(left, tail, cols=cols))

    def wake_label(wake: bool | None, *, mcp: bool = True) -> str:
        if wake is None:
            return ""
        if not wake:
            return "passive"
        return "wake paused" if mcp and world.wake_paused else "wake"

    def job(task: BackgroundTaskSnapshot) -> None:
        symbol, style = {
            "blocked": (g.needs_you, warn),
            "failed": (g.fail, fail),
            "completed": (g.done, muted),
            "idle": (g.idle, muted),
            "running": (g.background if task.kind == "shell_process" else g.running, accent),
        }[task.state]
        handle = task.task_id
        if task.kind == "hc_worker" and handle != "services":
            handle = f"hc {handle}"
        left = Text(f" {symbol} ", style=style)
        left.append(handle, style=strong)
        if task.label != task.task_id:
            left.append(f"  {task.label}", style=resolve_style("text", no_color=no_color))
        detail = task.progress_text
        elapsed = _format_wait_elapsed(task.elapsed_s) if task.elapsed_s > 0 else ""
        wake = wake_label(task.wake, mcp=task.kind == "mcp_task")
        if task.state in ("blocked", "failed", "completed"):
            detail = detail or ("needs input" if task.state == "blocked" else task.state)
            wake = ""
        right = g.dot_sep.join(filter(None, (detail, elapsed, wake)))
        row(left, right or task.state, style if task.state in ("blocked", "failed") else muted)

    jobs = list(world.background_tasks.values())
    attention = [t for t in jobs if t.state in ("blocked", "failed")]
    active = [t for t in jobs if t.state in ("running", "idle")]
    finished = [t for t in jobs if t.state == "completed"]
    if attention or world.wake_paused:
        heading("Needs attention", len(attention) + int(world.wake_paused))
        if world.wake_paused:
            lines.append(
                _fit_line(
                    Text(
                        f" {g.needs_you} MCP wake paused{g.dot_sep}send a message to resume",
                        style=warn,
                    ),
                    cols,
                )
            )
        for task in sorted(attention, key=lambda t: t.state != "blocked"):
            job(task)

    if active:
        heading("Running", len(active))
        for task in active:
            job(task)
    if finished:
        heading("Results", len(finished))
        for task in finished:
            job(task)
    if world.background_watches:
        heading("Watching", len(world.background_watches), "/events")
        for watch in world.background_watches:
            left = Text(
                f" {g.queued if watch.wake else g.idle} ", style=accent if watch.wake else muted
            )
            left.append(watch.label, style=strong)
            right = g.dot_sep.join(
                filter(None, (watch.detail, watch.delivery, wake_label(watch.wake)))
            )
            row(left, right, muted)

    if store.queued_inputs:
        heading("Queued", len(store.queued_inputs), "Alt+Q  /queue")
        for item in store.queued_inputs:
            preview = Text(f" {g.queued_rail} ", style=muted)
            preview.append(queue_preview(item), style=strong if item.source == "user" else accent)
            lines.append(_fit_line(preview, cols))
    if not (jobs or world.background_watches or store.queued_inputs or world.wake_paused):
        lines.append(_fit_line(Text("No background work or queued inputs", style=muted), cols))
    links = ["/tasks", "/process", "/events status"]
    if any(t.kind == "a2a_task" for t in jobs):
        links.append("/a2a tasks")
    lines.extend([Text(), _fit_line(Text(g.dot_sep.join(links), style=muted), cols)])
    return lines
