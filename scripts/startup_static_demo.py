#!/usr/bin/env python3
"""Compare the old fixed startup TV snow with the adjustable elapsed-time ramp.

    uv run python scripts/startup_static_demo.py
    uv run python scripts/startup_static_demo.py --duration 2 --cells 4
    uv run python scripts/startup_static_demo.py --at 0 2 5.5 9 12

No agents or MCP servers are started. The percentages are Braille dot fill,
not animation speed. The default width matches the fullscreen startup keybar.
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING, Any, ClassVar

from rich.console import Console
from rich.text import Text
from textual.widgets import Static

from fast_agent.ui.live.animation import (
    DEFAULT_STARTUP_SNOW_RAMP,
    TV_FRAME_SECONDS,
    TV_SWITCH_OFF_TICKS,
    StartupSnowRamp,
    render_startup_tv_static,
    render_tv_static,
    render_tv_switch_off,
)
from fast_agent.ui.live.fullscreen import FullscreenApp
from fast_agent.ui.live.styles import UNICODE_GLYPHS, resolve_style

if TYPE_CHECKING:
    from textual.app import ComposeResult
    from textual.events import Key


TUNERS = ("Early fill", "Late fill", "Ramp starts", "Ramp ends", "Startup duration")
OUTRO_SECONDS = TV_SWITCH_OFF_TICKS * TV_FRAME_SECONDS


def snow_frames(
    cells: int, elapsed: float, ramp: StartupSnowRamp = DEFAULT_STARTUP_SNOW_RAMP
) -> tuple[str, str]:
    tick = int(elapsed / TV_FRAME_SECONDS)
    return render_tv_static(cells, random.Random(tick)), render_startup_tv_static(
        cells, elapsed, ramp=ramp
    )


def comparison(
    cells: int,
    elapsed: float,
    *,
    ramp: StartupSnowRamp = DEFAULT_STARTUP_SNOW_RAMP,
    ready_tick: int | None = None,
    paused: bool = False,
) -> Text:
    state = "ready" if ready_tick is not None else "paused" if paused else "connecting"
    out = Text(f"Simulated startup  {elapsed:5.2f}s  ·  {state}\n\n", style="strong")
    density = ramp.density_at(elapsed)
    current, adaptive = (
        snow_frames(cells, elapsed, ramp)
        if ready_tick is None
        else (render_tv_switch_off(cells, ready_tick),) * 2
    )
    edge = resolve_style("code.edge")
    loading = resolve_style("state.loading")
    for label, fill, frame in (("Previous", 0.45, current), ("Ramp", density, adaptive)):
        out.append(f"{label:<8}  {fill:3.0%}  " if ready_tick is None else f"{label:<8}       ")
        out.append(UNICODE_GLYPHS.conduit_border_left, style=edge)
        out.append(frame, style=loading)
        out.append(UNICODE_GLYPHS.conduit_border_right, style=edge)
        out.append("\n\n")
    out.append(
        f"{ramp.early}% through {ramp.start:g}s → ramp to {ramp.late}% at {ramp.end:g}s → hold",
        style="dim",
    )
    return out


class StaticDemo(FullscreenApp[None]):
    """Replay the same simulated startup while tuning the proposed animation."""

    ansi_color: Any = True
    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar = [("q,ctrl+c", "quit", "Quit")]
    CSS = """
    Screen { background: ansi_default; color: ansi_default; overflow-y: auto; }
    Static { height: auto; padding: 0 1; }
    #preview, #help { margin-top: 1; }
    #tuning { margin-top: 1; }
    """

    def __init__(self, *, duration: float, cells: int) -> None:
        super().__init__()
        self.duration = self.initial_duration = duration
        self.cells = self.initial_cells = cells
        self.ramp = DEFAULT_STARTUP_SNOW_RAMP
        self.selected = 0
        self.position = 0.0
        self.resumed_at: float | None = None

    def compose(self) -> ComposeResult:
        yield Static(id="preview")
        yield Static(id="tuning")
        yield Static(
            "↑/↓ select   -/+ adjust   W width   D defaults\n"
            "Space play/pause   ←/→ scrub 1s   R replay   Q quit",
            id="help",
        )

    def on_mount(self) -> None:
        self._seek(0, playing=True)
        self._draw()
        self.set_interval(TV_FRAME_SECONDS, self._tick)

    def _tick(self) -> None:
        if self.resumed_at is not None:
            self._draw_preview()

    def _playhead(self) -> float:
        return self.position + (monotonic() - self.resumed_at if self.resumed_at is not None else 0)

    def _seek(self, position: float, *, playing: bool = False) -> None:
        self.position = max(0.0, min(position, self.duration + OUTRO_SECONDS))
        self.resumed_at = monotonic() if playing else None

    def _draw_preview(self) -> None:
        playhead = self._playhead()
        if playhead >= self.duration + OUTRO_SECONDS:
            self._seek(playhead)
        ready_tick = (
            int((playhead - self.duration) / TV_FRAME_SECONDS)
            if playhead >= self.duration
            else None
        )
        self.query_one("#preview", Static).update(
            comparison(
                self.cells,
                min(playhead, self.duration),
                ramp=self.ramp,
                ready_tick=ready_tick,
                paused=self.resumed_at is None,
            ),
            layout=False,
        )

    def _draw(self) -> None:
        self._draw_preview()
        ramp = self.ramp
        values = (
            f"{ramp.early}%",
            f"{ramp.late}%",
            f"{ramp.start:g}s",
            f"{ramp.end:g}s",
            f"{self.duration:g}s",
        )
        tuning = Text(f"Tuning  ·  {self.cells} cells\n", style="strong")
        for i, (label, value) in enumerate(zip(TUNERS, values, strict=True)):
            selected = i == self.selected
            tuning.append(
                f"{'›' if selected else ' '} {label:<16} {value}\n",
                style=resolve_style("state.loading") if selected else None,
            )
        self.query_one("#tuning", Static).update(tuning)

    def _nudge(self, direction: int) -> None:
        ramp = self.ramp
        match self.selected:
            case 0:
                self.ramp = replace(ramp, early=max(0, min(ramp.late, ramp.early + direction * 5)))
            case 1:
                self.ramp = replace(ramp, late=max(ramp.early, min(100, ramp.late + direction * 5)))
            case 2:
                self.ramp = replace(
                    ramp, start=max(0.0, min(ramp.end - 0.5, ramp.start + direction * 0.5))
                )
            case 3:
                self.ramp = replace(ramp, end=max(ramp.start + 0.5, ramp.end + direction * 0.5))
            case 4:
                self.duration = max(0.0, self.duration + direction)

    def on_key(self, event: Key) -> None:
        match event.key:
            case "space":
                playhead = self._playhead()
                if self.resumed_at is not None:
                    self._seek(playhead)
                else:
                    self._seek(
                        0 if playhead >= self.duration + OUTRO_SECONDS else playhead, playing=True
                    )
            case "left" | "right":
                step = -1 if event.key == "left" else 1
                self._seek(min(self.duration, min(self._playhead(), self.duration) + step))
            case "r":
                self._seek(0, playing=True)
            case "up" | "down":
                self.selected = (self.selected + (-1 if event.key == "up" else 1)) % len(TUNERS)
            case "minus" | "plus" | "equals_sign":
                self._nudge(-1 if event.key == "minus" else 1)
            case "w":
                self.cells = 4 if self.cells == 7 else 7
            case "d":
                self.ramp = DEFAULT_STARTUP_SNOW_RAMP
                self.cells = self.initial_cells
                self.duration = self.initial_duration
            case _:
                return
        event.stop()
        event.prevent_default()
        self._draw()


def seconds(value: str) -> float:
    elapsed = float(value)
    if elapsed < 0 or not math.isfinite(elapsed):
        raise argparse.ArgumentTypeError("expected a finite, non-negative number of seconds")
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--duration", type=seconds, default=12.0, help="simulated startup in seconds"
    )
    parser.add_argument("--cells", type=int, choices=(4, 7), default=7, help="snow width in cells")
    parser.add_argument("--at", type=seconds, nargs="+", help="print snapshots without animation")
    args = parser.parse_args()
    console = Console()
    if args.at is not None or not console.is_terminal:
        start, end = DEFAULT_STARTUP_SNOW_RAMP.start, DEFAULT_STARTUP_SNOW_RAMP.end
        for elapsed in args.at or (0.0, start, (start + end) / 2, end):
            console.print(comparison(args.cells, elapsed), end="\n\n")
        return

    StaticDemo(duration=args.duration, cells=args.cells).run()


if __name__ == "__main__":
    main()
