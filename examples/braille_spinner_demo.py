#!/usr/bin/env python3
"""Interactive Braille spinner laboratory — exploring volumetric "diffuse" styles and friends.

Run live animation (with keyboard controls):
    uv run python examples/braille_spinner_demo.py

Preview the CRT switch-off at startup-indicator width:
    uv run python examples/braille_spinner_demo.py --solo tv_static --cells 7 --interval 55

adjust initial geometry / speed:
    uv run python examples/braille_spinner_demo.py --cells 4 --interval 65

Print static multi-cycle frame strips (shows how each cycle picks a new pattern):
    uv run python examples/braille_spinner_demo.py --strips
"""

from __future__ import annotations

import argparse
import math
import os
import random
import select
import sys
import time
from dataclasses import dataclass
from typing import Protocol

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from fast_agent.ui.live.animation import (
    TV_SWITCH_OFF_TICKS,
    render_tv_static,
    render_tv_switch_off,
)

# Unicode Braille block starts at U+2800.
# Every subset of the 8 dots in a 2x4 cell is addressable via an 8-bit mask (0..255):
#
#   dx=0   dx=1
#   0x01   0x08   (y=0, dots 1 & 4)
#   0x02   0x10   (y=1, dots 2 & 5)
#   0x04   0x20   (y=2, dots 3 & 6)
#   0x40   0x80   (y=3, dots 7 & 8)  <-- note bits 6 & 7 for bottom row!
_BRAILLE_BASE = 0x2800
_DOT_BIT: tuple[tuple[int, int], ...] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


class BrailleCanvas:
    """A (2 * cells) x 4 boolean dot buffer rendered as `cells` Unicode Braille characters."""

    def __init__(self, cells: int) -> None:
        self.cells = max(1, cells)
        self.width = self.cells * 2
        self.height = 4
        self.capacity = self.width * self.height
        self._lit: set[tuple[int, int]] = set()

    def clear(self) -> None:
        self._lit.clear()

    def fill_all(self) -> None:
        self._lit = {(x, y) for x in range(self.width) for y in range(self.height)}

    def set_dots(self, coords: set[tuple[int, int]]) -> None:
        self._lit = set(coords)

    @property
    def volume(self) -> int:
        return len(self._lit)

    def all_coords(self) -> list[tuple[int, int]]:
        return [(x, y) for y in range(self.height) for x in range(self.width)]

    def render(self, *, blank_space: bool = True) -> str:
        chars: list[str] = []
        for cell in range(self.cells):
            mask = 0
            base_x = cell * 2
            for y in range(4):
                if (base_x, y) in self._lit:
                    mask |= _DOT_BIT[y][0]
                if (base_x + 1, y) in self._lit:
                    mask |= _DOT_BIT[y][1]
            chars.append(" " if (mask == 0 and blank_space) else chr(_BRAILLE_BASE + mask))
        return "".join(chars)


class DotSpinner(Protocol):
    name: str
    category: str
    description: str

    def reset(self, cells: int, rng: random.Random) -> None: ...
    def step(self, rng: random.Random) -> tuple[str, int, int]:
        """Advance one tick and return (glyph_string, lit_dots, total_dots)."""
        ...


# ---------------------------------------------------------------------------
# 1. DIFFUSE FAMILY — cloud-like volumetric single-dot accumulation
# ---------------------------------------------------------------------------


class UniformDiffuseSpinner:
    """Every dot lights one-by-one in a fresh random order; drains in a fresh random order."""

    name = "diffuse_uniform"
    category = "diffuse"
    description = "1 dot/tick random fill 0→max, brief full hold, fresh random drain max→0"

    def __init__(self, *, fifo_drain: bool = False, hold_ticks: int = 3) -> None:
        self.fifo_drain = fifo_drain
        self.hold_ticks = hold_ticks
        if fifo_drain:
            self.name = "diffuse_fifo"
            self.description = (
                "Random fill 0→max, then drains oldest-lit dots first (rolling cloud)"
            )
        self._canvas = BrailleCanvas(3)
        self._lit: set[tuple[int, int]] = set()
        self._fill_queue: list[tuple[int, int]] = []
        self._drain_queue: list[tuple[int, int]] = []
        self._phase = "fill"
        self._hold = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        self._canvas = BrailleCanvas(cells)
        self._lit.clear()
        self._start_fill(rng)

    def _start_fill(self, rng: random.Random) -> None:
        coords = self._canvas.all_coords()
        rng.shuffle(coords)
        self._fill_queue = coords
        self._saved_fill_order = list(coords)
        self._phase = "fill"

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        if self._phase == "fill":
            if self._fill_queue:
                self._lit.add(self._fill_queue.pop(0))
            if not self._fill_queue:
                self._phase = "hold_full"
                self._hold = self.hold_ticks
        elif self._phase == "hold_full":
            self._hold -= 1
            if self._hold <= 0:
                if self.fifo_drain:
                    self._drain_queue = list(self._saved_fill_order)
                else:
                    coords = list(self._lit)
                    rng.shuffle(coords)
                    self._drain_queue = coords
                self._phase = "drain"
        elif self._phase == "drain":
            if self._drain_queue:
                self._lit.discard(self._drain_queue.pop(0))
            if not self._drain_queue:
                self._phase = "hold_empty"
                self._hold = 1
        else:
            self._hold -= 1
            if self._hold <= 0:
                self._start_fill(rng)

        self._canvas.set_dots(self._lit)
        return self._canvas.render(), len(self._lit), self._canvas.capacity


def _weighted_pop(
    candidates: list[tuple[int, int]],
    weights: list[float],
    rng: random.Random,
) -> tuple[int, int]:
    total = sum(weights)
    r = rng.random() * total
    acc = 0.0
    for idx, w in enumerate(weights):
        acc += w
        if acc >= r:
            return candidates.pop(idx)
    return candidates.pop()


class CloudNucleateSpinner:
    """Center-weighted nucleation: mist condenses in the middle and expands to fill all cells."""

    name = "diffuse_cloud"
    category = "diffuse"
    description = (
        "Gaussian center-biased nucleation outward to full block; evaporates from edges in"
    )

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._lit: set[tuple[int, int]] = set()
        self._phase = "fill"
        self._hold = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._canvas = BrailleCanvas(cells)
        self._lit.clear()
        self._phase = "fill"
        self._hold = 0

    def _center_weight(self, x: float, y: float, *, invert: bool = False) -> float:
        cx = (self._canvas.width - 1) / 2.0
        cy = (self._canvas.height - 1) / 2.0
        nx = (x - cx) / max(1.0, cx)
        ny = (y - cy) / max(1.0, cy)
        dist_sq = nx * nx + ny * ny
        # Core preference with generous randomness so every cycle takes a unique path
        return (0.25 + dist_sq * 1.8) if invert else (0.25 + math.exp(-1.6 * dist_sq) * 2.0)

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        all_coords = self._canvas.all_coords()
        if self._phase == "fill":
            unlit = [c for c in all_coords if c not in self._lit]
            if unlit:
                weights = [self._center_weight(x, y, invert=False) for x, y in unlit]
                self._lit.add(_weighted_pop(unlit, weights, rng))
            if len(self._lit) >= self._canvas.capacity:
                self._phase = "hold_full"
                self._hold = 3
        elif self._phase == "hold_full":
            self._hold -= 1
            if self._hold <= 0:
                self._phase = "drain"
        elif self._phase == "drain":
            lit_list = list(self._lit)
            if lit_list:
                weights = [self._center_weight(x, y, invert=True) for x, y in lit_list]
                self._lit.discard(_weighted_pop(lit_list, weights, rng))
            if not self._lit:
                self._phase = "fill"

        self._canvas.set_dots(self._lit)
        return self._canvas.render(), len(self._lit), self._canvas.capacity


class ClusterDiffuseSpinner:
    """Organic contagion/condensation: new dots prefer neighbors of lit dots, with occasional sparks."""

    name = "diffuse_cluster"
    category = "diffuse"
    description = (
        "Neighbor-biased growth (frost/condensation) from random seed; erodes from boundary"
    )

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._lit: set[tuple[int, int]] = set()
        self._phase = "fill"
        self._hold = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._canvas = BrailleCanvas(cells)
        self._lit.clear()
        self._phase = "fill"
        self._hold = 0

    def _neighbor_count(self, x: int, y: int) -> int:
        count = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (dx or dy) and (x + dx, y + dy) in self._lit:
                    count += 1
        return count

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        all_coords = self._canvas.all_coords()
        if self._phase == "fill":
            unlit = [c for c in all_coords if c not in self._lit]
            if unlit:
                if not self._lit:
                    self._lit.add(rng.choice(unlit))
                else:
                    # 0.15 baseline lets stray droplets nucleate ahead of the main cloud front
                    weights = [0.15 + 2.2 * self._neighbor_count(x, y) for x, y in unlit]
                    self._lit.add(_weighted_pop(unlit, weights, rng))
            if len(self._lit) >= self._canvas.capacity:
                self._phase = "hold_full"
                self._hold = 3
        elif self._phase == "hold_full":
            self._hold -= 1
            if self._hold <= 0:
                self._phase = "drain"
        elif self._phase == "drain":
            lit_list = list(self._lit)
            if lit_list:
                # Exposed boundary dots (fewer lit neighbors) evaporate fastest
                weights = [0.2 + 1.8 * (8 - self._neighbor_count(x, y)) for x, y in lit_list]
                self._lit.discard(_weighted_pop(lit_list, weights, rng))
            if not self._lit:
                self._phase = "fill"

        self._canvas.set_dots(self._lit)
        return self._canvas.render(), len(self._lit), self._canvas.capacity


class TravelingDiffuseSpinner:
    """A continuous density cloud drifting left→right; each cell reshuffles its dot order per wave."""

    name = "diffuse_wave"
    category = "diffuse"
    description = "Per-cell phase-shifted volume wave; each crest lights a fresh random dot cloud"

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._cell_orders: list[list[tuple[int, int]]] = []
        self._prev_levels: list[int] = []
        self._tick = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        self._canvas = BrailleCanvas(cells)
        self._cell_orders = []
        for c in range(self._canvas.cells):
            cell_dots = [(c * 2 + dx, y) for y in range(4) for dx in range(2)]
            rng.shuffle(cell_dots)
            self._cell_orders.append(cell_dots)
        self._prev_levels = [0] * self._canvas.cells
        self._tick = 0

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        self._tick += 1
        lit: set[tuple[int, int]] = set()
        # Period scales gently with cell count so the cloud traverses smoothly
        period = max(20, self._canvas.cells * 8)
        phase = (self._tick / period) * math.tau

        for c in range(self._canvas.cells):
            # Traveling raised-cosine envelope across cells, peaking at 8/8 dots
            cell_angle = phase - c * (math.tau / max(2.5, self._canvas.cells + 0.8))
            raw = 0.5 * (1.0 + math.sin(cell_angle))
            # Sharpen slightly so cells hit both empty (0) and solid (8) cleanly
            shaped = min(1.0, max(0.0, (raw - 0.08) / 0.84))
            level = round(shaped * 8)

            # Reshuffle this cell's dot permutation every time it empties!
            if level == 0 and self._prev_levels[c] > 0:
                rng.shuffle(self._cell_orders[c])
            self._prev_levels[c] = level
            lit.update(self._cell_orders[c][:level])

        self._canvas.set_dots(lit)
        return self._canvas.render(), len(lit), self._canvas.capacity


class ShimmerDiffuseSpinner:
    """Breathing volume + Brownian dot swaps: the cloud boils/twinkles while condensing to solid."""

    name = "diffuse_shimmer"
    category = "diffuse"
    description = "Smooth volume curve + 1 dot swap/tick so partial clouds actively shimmer"

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._lit: set[tuple[int, int]] = set()
        self._tick = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._canvas = BrailleCanvas(cells)
        self._lit.clear()
        self._tick = 0

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        self._tick += 1
        cap = self._canvas.capacity
        cycle_ticks = cap * 2 + 6
        angle = (self._tick % cycle_ticks) / cycle_ticks * math.tau
        # Cosine breathing: 0 -> cap -> 0 with slight dwell at full & empty
        raw = 0.5 * (1.0 - math.cos(angle))
        shaped = min(1.0, max(0.0, (raw - 0.04) / 0.90))
        target = round(shaped * cap)

        all_coords = self._canvas.all_coords()
        while len(self._lit) < target:
            unlit = [c for c in all_coords if c not in self._lit]
            self._lit.add(rng.choice(unlit))
        while len(self._lit) > target:
            self._lit.discard(rng.choice(list(self._lit)))

        # Brownian shimmer when partially filled: swap 1 lit dot with 1 unlit dot
        if 1 < len(self._lit) < cap - 1:
            unlit = [c for c in all_coords if c not in self._lit]
            drop = rng.choice(list(self._lit))
            gain = rng.choice(unlit)
            self._lit.discard(drop)
            self._lit.add(gain)

        self._canvas.set_dots(self._lit)
        return self._canvas.render(), len(self._lit), cap


# ---------------------------------------------------------------------------
# 2. ADJACENT VOLUMETRIC IDEAS — gravity / rainfall & reference baselines
# ---------------------------------------------------------------------------


class SandfallSpinner:
    """Single dots spawn at the top and fall under gravity, stacking until solid, then draining."""

    name = "braille_sand"
    category = "idea"
    description = (
        "Dots rain into random columns and fall under gravity until full, then floor opens"
    )

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._lit: set[tuple[int, int]] = set()
        self._draining = False
        self._hold = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._canvas = BrailleCanvas(cells)
        self._lit.clear()
        self._draining = False
        self._hold = 0

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        w, h = self._canvas.width, self._canvas.height
        # Apply 1 step of gravity bottom-up
        next_lit: set[tuple[int, int]] = set()
        for y in range(h - 1, -1, -1):
            cols = list(range(w))
            rng.shuffle(cols)
            for x in cols:
                if (x, y) not in self._lit:
                    continue
                if self._draining and y == h - 1:
                    # Drain ~2 dots per tick through the open floor
                    if rng.random() < 0.45:
                        continue
                if y + 1 < h and (x, y + 1) not in next_lit:
                    next_lit.add((x, y + 1))
                elif (
                    y + 1 < h
                    and x > 0
                    and (x - 1, y + 1) not in next_lit
                    and (x - 1, y) not in self._lit
                ):
                    next_lit.add((x - 1, y + 1))
                elif (
                    y + 1 < h
                    and x + 1 < w
                    and (x + 1, y + 1) not in next_lit
                    and (x + 1, y) not in self._lit
                ):
                    next_lit.add((x + 1, y + 1))
                else:
                    next_lit.add((x, y))
        self._lit = next_lit

        if not self._draining:
            top_open = [x for x in range(w) if (x, 0) not in self._lit]
            if top_open:
                self._lit.add((rng.choice(top_open), 0))
            if len(self._lit) >= self._canvas.capacity:
                self._hold += 1
                if self._hold >= 3:
                    self._draining = True
                    self._hold = 0
        elif not self._lit:
            self._draining = False

        self._canvas.set_dots(self._lit)
        return self._canvas.render(), len(self._lit), self._canvas.capacity


class TVStaticSpinner:
    """A noisy CRT raster collapses into a scanline, then a lingering phosphor dot."""

    name = "tv_static"
    category = "signal"
    description = "TV snow → horizontal flash → shrinking scanline → one dot → dark"

    snow_ticks = 24
    cycle_ticks = snow_ticks + TV_SWITCH_OFF_TICKS

    def __init__(self) -> None:
        self._cells = 3
        self._tick = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._cells = cells
        self._tick = 0

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        off = self._tick - self.snow_ticks
        self._tick = (self._tick + 1) % self.cycle_ticks
        if off < 0:
            glyph = render_tv_static(self._cells, rng)
        else:
            glyph = render_tv_switch_off(self._cells, off)
        lit = sum((ord(ch) - _BRAILLE_BASE).bit_count() for ch in glyph if ch != " ")
        return glyph, lit, self._cells * 8


class StaticReferenceSpinner:
    """Wraps existing fast-agent fixed-frame spinners for visual side-by-side comparison."""

    category = "current"

    def __init__(self, name: str, description: str, frames: list[str]) -> None:
        self.name = name
        self.description = description
        self._base_frames = frames
        self._cells = 3
        self._idx = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._cells = cells
        self._idx = 0

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        del rng
        raw = self._base_frames[self._idx % len(self._base_frames)]
        self._idx += 1
        # Pad or tile to match current cell count if resized
        if self._cells <= len(raw):
            frame = raw[: self._cells]
        else:
            frame = raw.ljust(self._cells)
        lit = sum((ord(ch) - _BRAILLE_BASE).bit_count() for ch in frame if ord(ch) >= _BRAILLE_BASE)
        return frame, lit, self._cells * 8


def build_spinners() -> list[DotSpinner]:
    return [
        UniformDiffuseSpinner(fifo_drain=False),
        UniformDiffuseSpinner(fifo_drain=True),
        CloudNucleateSpinner(),
        ClusterDiffuseSpinner(),
        TravelingDiffuseSpinner(),
        ShimmerDiffuseSpinner(),
        SandfallSpinner(),
        StaticReferenceSpinner(
            "braille_dense",
            "Current progress spinner (fixed 9-frame solid pulse)",
            ["   ", "⡇  ", "⣿  ", "⢸⡇ ", " ⣿ ", " ⢸⡇", "  ⣿", "  ⢸", "   "],
        ),
        StaticReferenceSpinner(
            "braille_sine",
            "Current subagent spinner (fixed 12-frame sine ribbon)",
            ["⡼⢷⣤", "⡼⢻⣤", "⣰⠻⣆", "⣠⠟⣧", "⣀⡞⢷", "⣤⡼⢻", "⣤⡴⠻", "⢶⣰⠻", "⢻⣤⠟", "⠻⣆⡞", "⠛⣧⡼", "⠞⢷⣰"],
        ),
        TVStaticSpinner(),
    ]


@dataclass
class DemoState:
    cells: int = 3
    interval_ms: int = 70
    paused: bool = False
    theme_idx: int = 0
    tick_count: int = 0
    selected_idx: int = 0
    solo: bool = False
    minimal: bool = False
    show_loupe: bool = False


THEMES: tuple[tuple[str, str], ...] = (
    ("green", "bold green"),
    ("cyan", "bold bright_cyan"),
    ("amber", "bold yellow"),
    ("volume-heat", "heat"),
    ("mono", "white"),
)


def _style_glyph(glyph: str, lit: int, cap: int, theme_style: str) -> Text:
    if theme_style != "heat":
        return Text(glyph, style=theme_style)
    ratio = lit / max(1, cap)
    if ratio < 0.25:
        style = "dim cyan"
    elif ratio < 0.60:
        style = "cyan"
    elif ratio < 0.90:
        style = "bright_cyan"
    else:
        style = "bold bright_white"
    return Text(glyph, style=style)


def _volume_bar(lit: int, cap: int, width: int = 12) -> Text:
    filled = round((lit / max(1, cap)) * width)
    bar = Text()
    bar.append("█" * filled, style="bright_blue")
    bar.append("░" * (width - filled), style="dim")
    bar.append(f" {lit:>2}/{cap:<2}", style="dim")
    return bar


def _render_loupe(glyph: str, lit: int, cap: int, theme_style: str) -> Text:
    """Render a magnified 2N×4 dot-matrix view of `glyph`."""
    dot_style = _style_glyph("⣿", lit, cap, theme_style).style
    lines = Text()
    for y in range(4):
        if y:
            lines.append("\n")
        lines.append("    ", style="dim")
        for cell_idx, ch in enumerate(glyph):
            if cell_idx > 0:
                lines.append("┆", style="bright_black")
            code = ord(ch)
            mask = (code - _BRAILLE_BASE) if (_BRAILLE_BASE <= code <= _BRAILLE_BASE + 0xFF) else 0
            for dx in (0, 1):
                on = bool(mask & _DOT_BIT[y][dx])
                lines.append("● " if on else "· ", style=dot_style if on else "bright_black")
    return lines


def render_dashboard(
    state: DemoState,
    snapshots: list[tuple[DotSpinner, str, int, int]],
    *,
    console_width: int = 100,
) -> Panel:
    theme_name, theme_style = THEMES[state.theme_idx % len(THEMES)]
    count = len(snapshots)
    sel = state.selected_idx % max(1, count)

    status = "PAUSED" if state.paused else "RUNNING"
    mode_badge = f"SOLO {sel + 1}/{count}" if state.solo else "ALL"
    header = Text.assemble(
        ("View: ", "dim"),
        (f"{mode_badge}   ", "bold cyan" if state.solo else "bold"),
        ("Cells: ", "dim"),
        (f"{state.cells} ", "bold"),
        (f"({state.cells * 2}×4 = {state.cells * 8} dots)", "dim"),
        ("   Interval: ", "dim"),
        (f"{state.interval_ms}ms", "bold"),
        ("   Theme: ", "dim"),
        (theme_name, "bold"),
        ("   Tick: ", "dim"),
        (f"{state.tick_count}", "bold"),
        (f"   [{status}]", "yellow" if state.paused else "green"),
    )

    body_items: list[Text | Table] = [header, Text("")]

    if state.solo and snapshots:
        spinner, glyph, lit, cap = snapshots[sel]
        styled_glyph = _style_glyph(glyph, lit, cap, theme_style)
        title_line = Text.assemble(
            (f"[{sel + 1}/{count}] ", "dim"),
            (spinner.name, "bold cyan"),
            ("  —  ", "dim"),
            (spinner.description, "dim"),
        )
        mock_row = Text.assemble(
            "    ",
            styled_glyph,
            " ",
            ("▎", "cyan"),
            ("◀ ", "dim cyan"),
            ("Thinking", "white"),
            ("  fast-agent · 00:04", "dim"),
        )
        body_items.extend([title_line, Text(""), mock_row])
        if not state.minimal:
            meta_row = Text.assemble(
                ("    raw: ", "dim"),
                ("▕", "bright_black"),
                styled_glyph,
                ("▏", "bright_black"),
                ("    volume: ", "dim"),
                _volume_bar(lit, cap, width=14),
            )
            body_items.extend([Text(""), meta_row])
        if state.show_loupe:
            body_items.extend(
                [
                    Text(""),
                    Text("    dot matrix (2×4 per cell):", style="dim"),
                    _render_loupe(glyph, lit, cap, theme_style),
                ]
            )
    else:
        show_mock = console_width >= 100
        table = Table(box=None, pad_edge=False, padding=(0, 2), expand=True)
        table.add_column("#", width=3, no_wrap=True)
        table.add_column("style", min_width=16, no_wrap=True)
        table.add_column("live", justify="left", min_width=state.cells + 2, no_wrap=True)
        if show_mock:
            table.add_column("in progress row", min_width=state.cells + 24, no_wrap=True)
        table.add_column("volume", min_width=18, no_wrap=True)
        table.add_column("notes", style="dim", ratio=1, overflow="ellipsis", no_wrap=True)

        last_cat = None
        for idx, (spinner, glyph, lit, cap) in enumerate(snapshots):
            if last_cat is not None and spinner.category != last_cat:
                table.add_row(*([""] * (6 if show_mock else 5)))
            last_cat = spinner.category

            is_sel = idx == sel
            styled_glyph = _style_glyph(glyph, lit, cap, theme_style)
            framed = Text.assemble(("▕", "dim"), styled_glyph, ("▏", "dim"))
            num_label = Text(
                f"{'▸' if is_sel else ' '}{idx + 1}",
                style="bold cyan" if is_sel else "dim",
            )
            name_label = Text(spinner.name, style="bold cyan" if is_sel else "bold")

            row: list[str | Text] = [num_label, name_label, framed]
            if show_mock:
                row.append(
                    Text.assemble(
                        styled_glyph,
                        " ",
                        ("▎", "cyan"),
                        ("◀ ", "dim cyan"),
                        ("Thinking", "white"),
                        ("  fast-agent · 00:04", "dim"),
                    )
                )
            row.extend([_volume_bar(lit, cap, width=10), spinner.description])
            table.add_row(*row)

        body_items.append(table)
        if state.show_loupe and snapshots:
            spinner, glyph, lit, cap = snapshots[sel]
            body_items.extend(
                [
                    Text(""),
                    Text(f"    loupe ({spinner.name}):", style="dim"),
                    _render_loupe(glyph, lit, cap, theme_style),
                ]
            )

    controls_1 = Text(
        "Isolate: [1-9] solo #   [↑/↓ or j/k] prev/next   [s/Enter] solo   [0/a/Esc] all   [v] minimal   [m] loupe",
        style="dim",
    )
    controls_2 = Text(
        "Tuning:  [+/-] cells    [[/]] speed   [space] pause   [n] step   [c] color   [r] reseed   [q] quit",
        style="dim",
    )
    body_items.extend([Text(""), controls_1, controls_2])
    return Panel(
        Group(*body_items),
        title="[bold]Braille Spinner Lab — Volumetric / Diffuse Styles[/bold]",
        border_style="bright_black",
    )


def print_static_strips(cells: int, seed: int) -> None:
    """Print two consecutive cycles per spinner to show non-repeating patterns."""
    console = Console()
    rng = random.Random(seed)
    spinners = [s for s in build_spinners() if s.category != "current"]
    cap = cells * 8
    # Subsample frames so an entire fill+drain cycle fits cleanly on one line
    stride = max(1, math.ceil((cap * 2 + 4) / 14))
    fill_drain_ticks = cap * 2 + 5

    console.print(
        f"\n[bold]Static Frame Strips[/bold] — {cells} cells ({cap} dots), "
        "showing 2 back-to-back cycles (selected frames):\n"
    )
    for spinner in spinners:
        spinner.reset(cells, rng)
        cycle_1: list[str] = []
        cycle_2: list[str] = []
        if isinstance(spinner, TVStaticSpinner):
            # Sample the snow sparsely, but show every change during switch-off.
            half = spinner.cycle_ticks
            picks = {0, 8, 16, *range(spinner.snow_ticks, half)}
        else:
            half = fill_drain_ticks
            picks = range(0, half, stride)
        for t in range(half * 2):
            glyph, _, _ = spinner.step(rng)
            if t % half in picks:
                cycle = cycle_1 if t < half else cycle_2
                frame = f"▕{glyph}▏"
                if not isinstance(spinner, TVStaticSpinner) or not cycle or cycle[-1] != frame:
                    cycle.append(frame)

        console.print(f"[bold cyan]{spinner.name}[/bold cyan]  [dim]{spinner.description}[/dim]")
        console.print("  cycle 1: " + " ".join(cycle_1))
        console.print("  cycle 2: " + " ".join(cycle_2))
        console.print()


def _read_key_nonblocking() -> str | None:
    if not sys.stdin.isatty():
        return None
    fd = sys.stdin.fileno()
    ready, _, _ = select.select([fd], [], [], 0.0)
    if not ready:
        return None
    raw = os.read(fd, 32).decode("utf-8", errors="ignore")
    if not raw:
        return None
    if raw in {"\x1b[A", "\x1bOA", "\x1b[D", "\x1bOD"}:
        return "UP"
    if raw in {"\x1b[B", "\x1bOB", "\x1b[C", "\x1bOC"}:
        return "DOWN"
    if raw == "\x1b":
        return "ESC"
    return raw[0]


def _resolve_solo_arg(solo_arg: str | None, spinners: list[DotSpinner]) -> tuple[int, bool]:
    if solo_arg is None:
        return 0, False
    if solo_arg.isdigit():
        idx = int(solo_arg) - 1
        if 0 <= idx < len(spinners):
            return idx, True
    for idx, s in enumerate(spinners):
        if s.name == solo_arg:
            return idx, True
    valid = ", ".join(f"{i + 1}:{s.name}" for i, s in enumerate(spinners))
    raise SystemExit(f"Unknown --solo target {solo_arg!r}. Choose from: {valid}")


def run_live(
    cells: int,
    interval_ms: int,
    duration: float | None,
    seed: int,
    *,
    solo_arg: str | None = None,
) -> None:
    console = Console()
    rng = random.Random(seed)
    spinners = build_spinners()
    sel_idx, solo_enabled = _resolve_solo_arg(solo_arg, spinners)
    state = DemoState(
        cells=cells,
        interval_ms=interval_ms,
        selected_idx=sel_idx,
        solo=solo_enabled,
    )
    for s in spinners:
        s.reset(state.cells, rng)

    snapshots = [(s, *s.step(rng)) for s in spinners]
    state.tick_count = 1

    old_tty = None
    if sys.stdin.isatty():
        import termios
        import tty

        fd = sys.stdin.fileno()
        old_tty = termios.tcgetattr(fd)
        tty.setcbreak(fd)

    start_time = time.monotonic()
    last_step = start_time
    try:
        with Live(
            render_dashboard(state, snapshots, console_width=console.size.width),
            console=console,
            refresh_per_second=30,
            transient=False,
        ) as live:
            while True:
                now = time.monotonic()
                if duration is not None and (now - start_time) >= duration:
                    break

                key = _read_key_nonblocking()
                force_step = False
                if key is not None:
                    if key == "UP":
                        state.selected_idx = (state.selected_idx - 1) % len(spinners)
                    elif key == "DOWN":
                        state.selected_idx = (state.selected_idx + 1) % len(spinners)
                    elif key == "ESC":
                        state.solo = False
                    else:
                        k = key.lower()
                        if k == "q":
                            break
                        if k in "123456789":
                            idx = int(k) - 1
                            if idx < len(spinners):
                                if state.solo and state.selected_idx == idx:
                                    state.solo = False
                                else:
                                    state.selected_idx = idx
                                    state.solo = True
                        elif k in {"0", "a"}:
                            state.solo = False
                        elif k in {"s", "\r", "\n"}:
                            state.solo = not state.solo
                        elif k == "k":
                            state.selected_idx = (state.selected_idx - 1) % len(spinners)
                        elif k == "j":
                            state.selected_idx = (state.selected_idx + 1) % len(spinners)
                        elif k == "v":
                            state.minimal = not state.minimal
                        elif k == "m":
                            state.show_loupe = not state.show_loupe
                        elif k in {"+", "="}:
                            state.cells = min(8, state.cells + 1)
                            for s in spinners:
                                s.reset(state.cells, rng)
                            force_step = True
                        elif k in {"-", "_"}:
                            state.cells = max(1, state.cells - 1)
                            for s in spinners:
                                s.reset(state.cells, rng)
                            force_step = True
                        elif k == "[":
                            state.interval_ms = min(300, state.interval_ms + 10)
                        elif k == "]":
                            state.interval_ms = max(20, state.interval_ms - 10)
                        elif k == " ":
                            state.paused = not state.paused
                        elif k == "n" and state.paused:
                            force_step = True
                        elif k == "c":
                            state.theme_idx += 1
                        elif k == "r":
                            for s in spinners:
                                s.reset(state.cells, rng)
                            force_step = True

                due = (not state.paused) and ((now - last_step) * 1000.0 >= state.interval_ms)
                if due or force_step:
                    snapshots = [(s, *s.step(rng)) for s in spinners]
                    state.tick_count += 1
                    last_step = now

                live.update(render_dashboard(state, snapshots, console_width=console.size.width))
                time.sleep(0.015)
    except KeyboardInterrupt:
        pass
    finally:
        if old_tty is not None:
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_tty)


def bake_spinner_frames(
    style_name: str, cells: int, interval_ms: int, cycles: int, seed: int
) -> None:
    """Bake multiple non-repeating cycles into a Rich-compatible SPINNERS dict literal."""
    by_name = {s.name: s for s in build_spinners()}
    if style_name not in by_name:
        valid = ", ".join(by_name)
        raise SystemExit(f"Unknown style {style_name!r}. Choose from: {valid}")
    spinner = by_name[style_name]
    rng = random.Random(seed)
    spinner.reset(cells, rng)
    target_cycles = max(1, cycles)
    frames: list[str] = []
    if isinstance(spinner, TVStaticSpinner):
        frames = [spinner.step(rng)[0] for _ in range(spinner.cycle_ticks * target_cycles)]
    elif style_name == "diffuse_wave":
        period = max(20, cells * 8)
        frames = [spinner.step(rng)[0] for _ in range(period * target_cycles)]
    else:
        completed = 0
        peaked = False
        max_ticks = (cells * 24 + 20) * target_cycles
        for _ in range(max_ticks):
            glyph, lit, cap = spinner.step(rng)
            frames.append(glyph)
            if lit >= cap:
                peaked = True
            elif peaked and lit == 0:
                completed += 1
                peaked = False
                if completed >= target_cycles:
                    break
    print(
        f"# {cycles} non-repeating cycles ({len(frames)} frames) for {style_name} ({cells} cells)"
    )
    print(f"_{style_name.upper()} = {{")
    print(f'    "interval": {interval_ms},')
    print('    "frames": [')
    for i in range(0, len(frames), 8):
        chunk = ", ".join(repr(f) for f in frames[i : i + 8])
        print(f"        {chunk},")
    print("    ],")
    print("}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Braille spinner style explorer")
    parser.add_argument("--cells", type=int, default=3, help="Number of Braille cells (default: 3)")
    parser.add_argument(
        "--interval", type=int, default=70, help="Frame interval in ms (default: 70)"
    )
    parser.add_argument(
        "--strips", action="store_true", help="Print static 2-cycle frame strips and exit"
    )
    parser.add_argument(
        "--bake",
        type=str,
        default=None,
        metavar="STYLE",
        help="Export multi-cycle Rich frames for STYLE",
    )
    parser.add_argument(
        "--cycles", type=int, default=4, help="Cycles to export with --bake (default: 4)"
    )
    parser.add_argument(
        "--solo",
        type=str,
        default=None,
        metavar="STYLE_OR_NUM",
        help="Start isolated on one style (e.g. --solo 3 or --solo diffuse_cloud)",
    )
    parser.add_argument(
        "--duration", type=float, default=None, help="Auto-exit live mode after N seconds"
    )
    parser.add_argument("--seed", type=int, default=42, help="Initial RNG seed")
    args = parser.parse_args()

    cells = max(1, args.cells)
    interval = max(20, args.interval)
    if args.bake:
        bake_spinner_frames(args.bake, cells, interval, args.cycles, args.seed)
    elif args.strips:
        print_static_strips(cells, args.seed)
    else:
        run_live(cells, interval, args.duration, args.seed, solo_arg=args.solo)


if __name__ == "__main__":
    main()
