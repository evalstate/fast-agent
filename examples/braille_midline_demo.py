#!/usr/bin/env python3
"""Interactive Braille spinner lab #2 — 2-middle-line (y=1,2) & horizontal-band styles.

Focuses on animations built around the two optical-center rows of the 2x4 Braille grid
(`⠒`, `⠤`, `⠶`), plus styles where the middle two lines interact with outer rails/sparks.

Run live animation (with solo/isolation & keyboard controls):
    uv run python examples/braille_midline_demo.py
    uv run python examples/braille_midline_demo.py --solo 1
    uv run python examples/braille_midline_demo.py --solo conduit_pulse

Print static frame strips:
    uv run python examples/braille_midline_demo.py --strips

Export a Rich-compatible SPINNERS dict:
    uv run python examples/braille_midline_demo.py --bake mid_zipper --cycles 3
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

# Unicode Braille 2x4 dot bitmask layout:
#   y=0 (top):         0x01  0x08   -> ⠉
#   y=1 (upper-mid):   0x02  0x10   -> ⠒  ┐  "middle 2 lines" -> ⠶ (0x36)
#   y=2 (lower-mid):   0x04  0x20   -> ⠤  ┘
#   y=3 (bottom):      0x40  0x80   -> ⣀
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

    def set_dots(self, coords: set[tuple[int, int]]) -> None:
        self._lit = set(coords)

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
    cycle_hint: int

    def reset(self, cells: int, rng: random.Random) -> None: ...
    def step(self, rng: random.Random) -> tuple[str, int, int]:
        """Advance one tick and return (glyph_string, active_metric_dots, metric_capacity)."""
        ...


# ---------------------------------------------------------------------------
# GROUP A: PURE 2-MIDDLE-LINES (strictly y in {1, 2}, max glyph = ⠶)
# ---------------------------------------------------------------------------


class MidZipperSpinner:
    """Opposing 2-dot runners on the 2 middle rows: y=1 glides → while y=2 glides ←."""

    name = "mid_zipper"
    category = "mid-only"
    description = "Opposing middle-line runners: row 1 (⠒) glides → while row 2 (⠤) glides ←"
    cycle_hint = 8

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._tick = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._canvas = BrailleCanvas(cells)
        self._tick = 0
        self.cycle_hint = self._canvas.width + 2

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        del rng
        w = self._canvas.width
        span = w + 1
        step = self._tick % span
        x_top = step
        x_bot = (w - 1) - step
        lit: set[tuple[int, int]] = set()
        for dx in (0, -1):
            if 0 <= x_top + dx < w:
                lit.add((x_top + dx, 1))
        for dx in (0, 1):
            if 0 <= x_bot + dx < w:
                lit.add((x_bot + dx, 2))
        self._tick += 1
        self._canvas.set_dots(lit)
        return self._canvas.render(), len(lit), w * 2


class MidScannerSpinner:
    """Sine-eased shuttle bouncing left↔right strictly inside the 2 middle rows."""

    name = "mid_scanner"
    category = "mid-only"
    description = "Sine-eased ping-pong shuttle inside the 2 middle rows; compresses at edges"
    cycle_hint = 20

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._tick = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._canvas = BrailleCanvas(cells)
        self._tick = 0
        self.cycle_hint = max(10, cells * 4)

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        del rng
        w = self._canvas.width
        period = self.cycle_hint
        angle = (self._tick / period) * math.tau
        # Position in [0, w - 1] and velocity sign/magnitude
        pos = 0.5 * (1.0 - math.cos(angle)) * (w - 1)
        vel = math.sin(angle)  # >0 moving right, <0 moving left
        head_x = round(pos)

        lit: set[tuple[int, int]] = {(head_x, 1), (head_x, 2)}
        # Velocity-dependent tail in the middle band: stretches mid-flight, compacts at turnarounds
        speed = abs(vel)
        trail_dir = -1 if vel >= 0 else 1
        if speed > 0.30:
            tx1 = head_x + trail_dir
            if 0 <= tx1 < w:
                # Alternate staggered row in wake so it feels sleek rather than blocky
                lit.add((tx1, 1 if vel >= 0 else 2))
                if speed > 0.72:
                    lit.add((tx1, 2 if vel >= 0 else 1))
        if speed > 0.65:
            tx2 = head_x + 2 * trail_dir
            if 0 <= tx2 < w:
                lit.add((tx2, 2 if vel >= 0 else 1))

        self._tick += 1
        self._canvas.set_dots(lit)
        return self._canvas.render(), len(lit), w * 2


class MidWeaveSpinner:
    """Two strands braiding across y=1 and y=2 (⠢⠔⠢ ↔ ⠔⠢⠔ with smooth phase travel)."""

    name = "mid_weave"
    category = "mid-only"
    description = "Braided wave weaving strictly between the 2 middle lines (no blank frames)"
    cycle_hint = 8

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._tick = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._canvas = BrailleCanvas(cells)
        self._tick = 0
        self.cycle_hint = 6

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        del rng
        w = self._canvas.width
        lit: set[tuple[int, int]] = set()
        # Primary diagonal ribbon + crossing node every 3 columns
        for x in range(w):
            phase = (x - self._tick) % 6
            if phase in {0, 1}:
                lit.add((x, 1))
            elif phase == 2:
                lit.add((x, 1))
                lit.add((x, 2))
            elif phase in {3, 4}:
                lit.add((x, 2))
            else:
                lit.add((x, 1))
                lit.add((x, 2))
        self._tick += 1
        self._canvas.set_dots(lit)
        return self._canvas.render(), len(lit), w * 2


class MidDiffuseSpinner:
    """Diffuse single-dot cloud confined strictly to the 2 middle rows (0 → ⠶⠶⠶ → 0)."""

    name = "mid_diffuse"
    category = "mid-only"
    description = (
        "Diffuse cloud confined to the 2 middle lines: fills dot-by-dot to ⠶⠶⠶, fresh drain"
    )
    cycle_hint = 28

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._lit: set[tuple[int, int]] = set()
        self._queue: list[tuple[int, int]] = []
        self._phase = "fill"
        self._hold = 0

    def _mid_coords(self) -> list[tuple[int, int]]:
        return [(x, y) for y in (1, 2) for x in range(self._canvas.width)]

    def reset(self, cells: int, rng: random.Random) -> None:
        self._canvas = BrailleCanvas(cells)
        self._lit.clear()
        coords = self._mid_coords()
        rng.shuffle(coords)
        self._queue = coords
        self._phase = "fill"
        self._hold = 0
        self.cycle_hint = cells * 8 + 4

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        cap = self._canvas.width * 2
        if self._phase == "fill":
            if self._queue:
                self._lit.add(self._queue.pop(0))
            if not self._queue:
                self._phase = "hold_full"
                self._hold = 3
        elif self._phase == "hold_full":
            self._hold -= 1
            if self._hold <= 0:
                coords = list(self._lit)
                rng.shuffle(coords)
                self._queue = coords
                self._phase = "drain"
        elif self._phase == "drain":
            if self._queue:
                self._lit.discard(self._queue.pop(0))
            if not self._queue:
                self._phase = "hold_empty"
                self._hold = 1
        else:
            self._hold -= 1
            if self._hold <= 0:
                coords = self._mid_coords()
                rng.shuffle(coords)
                self._queue = coords
                self._phase = "fill"

        self._canvas.set_dots(self._lit)
        return self._canvas.render(), len(self._lit), cap


class MidChaseSpinner:
    """Unidirectional comet streaming left→right through the 2 middle lines with tapered wake."""

    name = "mid_chase"
    category = "mid-only"
    description = "2-row comet head (⠶) streaming → with a tapered 1-dot wake along the center band"
    cycle_hint = 10

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._tick = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._canvas = BrailleCanvas(cells)
        self._tick = 0
        self.cycle_hint = self._canvas.width + 4

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        del rng
        w = self._canvas.width
        span = w + 4
        head = self._tick % span
        lit: set[tuple[int, int]] = set()
        for offset, rows in (
            (0, (1, 2)),
            (1, (1, 2)),
            (2, (1,) if (self._tick % 2 == 0) else (2,)),
            (3, (2,) if (self._tick % 2 == 0) else (1,)),
        ):
            x = head - offset
            if 0 <= x < w:
                for y in rows:
                    lit.add((x, y))
        self._tick += 1
        self._canvas.set_dots(lit)
        return self._canvas.render(), len(lit), w * 2


# ---------------------------------------------------------------------------
# GROUP B: MIDDLE-2-LINES + OUTER RAILS / EXPANSION / CORONA
# ---------------------------------------------------------------------------


class ConduitPulseSpinner:
    """Outer top/bottom rails (⣉⣉⣉) stay fixed while pulses race through the 2 middle lines."""

    name = "conduit_pulse"
    category = "mid+outer"
    description = "Fixed outer rails (y=0,3 ⣉⣉⣉) with a packet shooting through the 2 middle lines"
    cycle_hint = 10

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._tick = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._canvas = BrailleCanvas(cells)
        self._tick = 0
        self.cycle_hint = self._canvas.width + 3

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        del rng
        w = self._canvas.width
        # Static top & bottom rails
        lit: set[tuple[int, int]] = {(x, y) for x in range(w) for y in (0, 3)}
        # Interior middle-band packet
        head = self._tick % (w + 3)
        mid_lit = 0
        for offset, rows in ((0, (1, 2)), (1, (1, 2)), (2, (1,) if head % 2 else (2,))):
            x = head - offset
            if 0 <= x < w:
                for y in rows:
                    lit.add((x, y))
                    mid_lit += 1
        self._tick += 1
        self._canvas.set_dots(lit)
        return self._canvas.render(), mid_lit, w * 2


class MidAudioSpinner:
    """Center-line EQ/waveform: baseline lives in y=1,2 and blooms outward into y=0,3 on peaks."""

    name = "mid_audio"
    category = "mid+outer"
    description = (
        "Live EQ/oscilloscope anchored on the middle 2 lines, blooming to full height on peaks"
    )
    cycle_hint = 24

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._levels: list[float] = []

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._canvas = BrailleCanvas(cells)
        self._levels = [1.0] * self._canvas.width
        self.cycle_hint = 24

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        w = self._canvas.width
        lit: set[tuple[int, int]] = set()
        for x in range(w):
            # Mean-reverting random walk biased toward middle-band energy
            target = rng.choices([0, 1, 2, 3], weights=[1, 4, 4, 2])[0]
            self._levels[x] = 0.45 * self._levels[x] + 0.55 * target
            lvl = round(self._levels[x])
            if lvl == 1:
                lit.add((x, 1 if (x + rng.randint(0, 1)) % 2 == 0 else 2))
            elif lvl == 2:
                lit.add((x, 1))
                lit.add((x, 2))
            elif lvl >= 3:
                for y in (0, 1, 2, 3):
                    lit.add((x, y))
        self._canvas.set_dots(lit)
        return self._canvas.render(), len(lit), self._canvas.capacity


class FilamentArcSpinner:
    """Hot shimmering 2-middle-line filament with occasional stray sparks popping into y=0/3."""

    name = "filament_arc"
    category = "mid+outer"
    description = "Active 2-line center core (⠶/⠖/⠲) with occasional stray sparks into outer rows"
    cycle_hint = 24

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._canvas = BrailleCanvas(cells)
        self.cycle_hint = 24

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        w = self._canvas.width
        lit: set[tuple[int, int]] = set()
        # Dense shimmering middle core (~78% lit)
        for x in range(w):
            for y in (1, 2):
                if rng.random() < 0.78:
                    lit.add((x, y))
        # Ensure core never looks empty
        if not lit:
            lit.add((w // 2, 1))
        # 1 or 2 transient corona sparks in y=0 or y=3 above/below lit core columns
        if rng.random() < 0.70:
            sx = rng.randrange(w)
            sy = rng.choice((0, 3))
            lit.add((sx, sy))

        self._canvas.set_dots(lit)
        return self._canvas.render(), len(lit), self._canvas.capacity


class MidShearSpinner:
    """Solid middle bar (⠶⠶⠶) splits apart into outer rails (⣉⣉⣉) in a wave and snaps back."""

    name = "mid_shear"
    category = "mid+outer"
    description = (
        "Middle bar (⠶⠶⠶) splits outward into top/bottom rails (⣉) in a wave and snaps shut"
    )
    cycle_hint = 14

    def __init__(self) -> None:
        self._canvas = BrailleCanvas(3)
        self._tick = 0

    def reset(self, cells: int, rng: random.Random) -> None:
        del rng
        self._canvas = BrailleCanvas(cells)
        self._tick = 0
        self.cycle_hint = self._canvas.width + 6

    def step(self, rng: random.Random) -> tuple[str, int, int]:
        del rng
        w = self._canvas.width
        period = w + 6
        front = self._tick % period
        lit: set[tuple[int, int]] = set()
        for x in range(w):
            dist = front - x
            if dist in {1, 2}:
                # Fully split to outer rails
                lit.add((x, 0))
                lit.add((x, 3))
            elif dist in {0, 3}:
                # Transition diagonal/straddle
                lit.add((x, 0 if dist == 0 else 1))
                lit.add((x, 2 if dist == 0 else 3))
            else:
                # Resting cleanly on the 2 middle lines
                lit.add((x, 1))
                lit.add((x, 2))
        self._tick += 1
        self._canvas.set_dots(lit)
        return self._canvas.render(), len(lit), w * 2


def build_spinners() -> list[DotSpinner]:
    return [
        MidZipperSpinner(),
        MidScannerSpinner(),
        MidWeaveSpinner(),
        MidDiffuseSpinner(),
        MidChaseSpinner(),
        ConduitPulseSpinner(),
        MidAudioSpinner(),
        FilamentArcSpinner(),
        MidShearSpinner(),
    ]


@dataclass
class DemoState:
    cells: int = 3
    interval_ms: int = 85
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
    if ratio < 0.30:
        style = "dim cyan"
    elif ratio < 0.65:
        style = "cyan"
    elif ratio < 0.90:
        style = "bright_cyan"
    else:
        style = "bold bright_white"
    return Text(glyph, style=style)


def _volume_bar(lit: int, cap: int, width: int = 10) -> Text:
    ratio = min(1.0, lit / max(1, cap))
    filled = round(ratio * width)
    bar = Text()
    bar.append("█" * filled, style="bright_blue")
    bar.append("░" * (width - filled), style="dim")
    bar.append(f" {lit:>2}/{cap:<2}", style="dim")
    return bar


def _render_loupe(glyph: str, lit: int, cap: int, theme_style: str) -> Text:
    """Render a magnified 2N×4 dot-matrix view, highlighting rows y=1,2 as the middle band."""
    dot_style = _style_glyph("⣿", lit, cap, theme_style).style
    lines = Text()
    for y in range(4):
        if y:
            lines.append("\n")
        row_tag = "mid " if y in {1, 2} else "out "
        lines.append(f"    {row_tag}", style="cyan" if y in {1, 2} else "bright_black")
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
        (f"({state.cells * 2} cols × 2 mid / 4 total rows)", "dim"),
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
            (f" ({spinner.category})  —  ", "dim"),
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
                ("    active: ", "dim"),
                _volume_bar(lit, cap, width=12),
            )
            body_items.extend([Text(""), meta_row])
        if state.show_loupe:
            body_items.extend(
                [
                    Text(""),
                    Text("    dot matrix (rows 1–2 = middle band):", style="dim"),
                    _render_loupe(glyph, lit, cap, theme_style),
                ]
            )
    else:
        show_mock = console_width >= 100
        table = Table(box=None, pad_edge=False, padding=(0, 2), expand=True)
        table.add_column("#", width=3, no_wrap=True)
        table.add_column("style", min_width=15, no_wrap=True)
        table.add_column("band", width=9, style="dim", no_wrap=True)
        table.add_column("live", justify="left", min_width=state.cells + 2, no_wrap=True)
        if show_mock:
            table.add_column("in progress row", min_width=state.cells + 24, no_wrap=True)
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

            row: list[str | Text] = [num_label, name_label, spinner.category, framed]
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
            row.append(spinner.description)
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
        title="[bold]Braille Spinner Lab #2 — Middle-2-Line (⠒⠤⠶) & Band Styles[/bold]",
        border_style="bright_black",
    )


def print_static_strips(cells: int, seed: int) -> None:
    console = Console()
    rng = random.Random(seed)
    spinners = build_spinners()
    console.print(
        f"\n[bold]Middle-Band Frame Strips[/bold] — {cells} cells ({cells * 2} cols), 14 consecutive ticks:\n"
    )
    for idx, spinner in enumerate(spinners, start=1):
        spinner.reset(cells, rng)
        frames = [f"▕{spinner.step(rng)[0]}▏" for _ in range(14)]
        console.print(
            f"[bold cyan]{idx}. {spinner.name}[/bold cyan] [dim]({spinner.category}) — {spinner.description}[/dim]"
        )
        console.print("   " + " ".join(frames))
        console.print()


def bake_spinner_frames(
    style_name: str, cells: int, interval_ms: int, cycles: int, seed: int
) -> None:
    by_name = {s.name: s for s in build_spinners()}
    if style_name not in by_name:
        valid = ", ".join(by_name)
        raise SystemExit(f"Unknown style {style_name!r}. Choose from: {valid}")
    spinner = by_name[style_name]
    rng = random.Random(seed)
    spinner.reset(cells, rng)
    total = spinner.cycle_hint * max(1, cycles)
    frames = [spinner.step(rng)[0] for _ in range(total)]
    print(f"# {cycles} cycle(s) ({len(frames)} frames) for {style_name} ({cells} cells)")
    print(f"_{style_name.upper()} = {{")
    print(f'    "interval": {interval_ms},')
    print('    "frames": [')
    for i in range(0, len(frames), 8):
        chunk = ", ".join(repr(f) for f in frames[i : i + 8])
        print(f"        {chunk},")
    print("    ],")
    print("}")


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Braille spinner lab #2 — middle-2-line & horizontal-band styles"
    )
    parser.add_argument("--cells", type=int, default=3, help="Number of Braille cells (default: 3)")
    parser.add_argument(
        "--interval", type=int, default=85, help="Frame interval in ms (default: 85)"
    )
    parser.add_argument("--strips", action="store_true", help="Print static frame strips and exit")
    parser.add_argument(
        "--bake",
        type=str,
        default=None,
        metavar="STYLE",
        help="Export Rich SPINNERS dict for STYLE",
    )
    parser.add_argument(
        "--cycles", type=int, default=2, help="Cycles to export with --bake (default: 2)"
    )
    parser.add_argument(
        "--solo",
        type=str,
        default=None,
        metavar="STYLE_OR_NUM",
        help="Start isolated on one style (e.g. --solo 1 or --solo conduit_pulse)",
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
