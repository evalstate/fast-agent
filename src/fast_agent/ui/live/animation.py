"""Spinner cadence and braille animations for the live UI."""

from __future__ import annotations

import functools
import math
import random
import time
from dataclasses import dataclass

SPINNER_FRAME_SECONDS: float = 0.110


def current_spinner_tick(now: float | None = None) -> int:
    """Return the monotonic 110ms spinner frame index."""
    ts = time.monotonic() if now is None else now
    return int(ts / SPINNER_FRAME_SECONDS)


_BRAILLE_BASE = 0x2800
_BRAILLE_DOT_BIT: tuple[tuple[int, int], ...] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def _weighted_dot_pop(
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
            weights.pop(idx)
            return candidates.pop(idx)
    weights.pop()
    return candidates.pop()


def _render_braille_lit(cells: int, lit: set[tuple[int, int]]) -> str:
    chars: list[str] = []
    for cell in range(cells):
        mask = 0
        base_x = cell * 2
        for y in range(4):
            if (base_x, y) in lit:
                mask |= _BRAILLE_DOT_BIT[y][0]
            if (base_x + 1, y) in lit:
                mask |= _BRAILLE_DOT_BIT[y][1]
        chars.append(" " if mask == 0 else chr(_BRAILLE_BASE + mask))
    return "".join(chars)


TV_FRAME_SECONDS = 0.055
# Linger on the flash and full-width line, then snap inward at the original pace.
_TV_LINE_FRAMES = (0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4)
TV_LINE_TICKS = len(_TV_LINE_FRAMES)
TV_SWITCH_OFF_TICKS = TV_LINE_TICKS + 3 + 3  # Phosphor dot, then darkness.


@dataclass(frozen=True, slots=True)
class StartupSnowRamp:
    """Braille dot fill in percent, with ramp times in seconds since startup."""

    early: int = 30
    late: int = 75
    start: float = 2.0
    end: float = 9.0

    def density_at(self, elapsed: float) -> float:
        fraction = min(1.0, max(0.0, (elapsed - self.start) / (self.end - self.start)))
        return (self.early + (self.late - self.early) * fraction) / 100


DEFAULT_STARTUP_SNOW_RAMP = StartupSnowRamp()


def render_tv_static(
    cells: int, rng: random.Random, *, ascii_mode: bool = False, density: float = 0.45
) -> str:
    """Randomize the texture at a fixed dot fill for this frame."""
    if ascii_mode:
        return "".join(rng.choices(".:;*+", k=cells))
    dots = rng.sample(range(cells * 8), round(cells * 8 * density))
    return _render_braille_lit(cells, {divmod(dot, 4) for dot in dots})


def render_startup_tv_static(
    cells: int,
    elapsed: float,
    *,
    ascii_mode: bool = False,
    ramp: StartupSnowRamp = DEFAULT_STARTUP_SNOW_RAMP,
) -> str:
    # Use the frame clock for both the seed and the fill so repainting the
    # same frame (e.g. while typing) does not change the snow.
    tick = int(elapsed / TV_FRAME_SECONDS)
    density = ramp.density_at(tick * TV_FRAME_SECONDS)
    return render_tv_static(cells, random.Random(tick), ascii_mode=ascii_mode, density=density)


def render_tv_switch_off(cells: int, tick: int, *, ascii_mode: bool = False) -> str:
    """Collapse the raster to a line, pull both ends in, then let the last dot fade."""
    if tick >= TV_LINE_TICKS + 3:
        return " " * cells
    if tick >= TV_LINE_TICKS:
        return ".".center(cells) if ascii_mode else _render_braille_lit(cells, {(cells - 1, 2)})

    frame = _TV_LINE_FRAMES[tick]
    if frame == 0:
        return ("=" if ascii_mode else "⠶") * cells
    if ascii_mode:
        width = 1 + 2 * round((cells // 2) * (4 - frame) / 3)
        return ("-" * width).center(cells)
    radius = 1 + round((cells - 1) * (4 - frame) / 3)
    return _render_braille_lit(cells, {(x, 2) for x in range(cells - radius, cells + radius)})


@functools.lru_cache(maxsize=16)
def _diffuse_cloud_cycle_frames(cells: int, seed_token: float, cycle_idx: int) -> tuple[str, ...]:
    """Generate one Gaussian center-nucleating / edge-evaporating ``diffuse_cloud`` breath cycle."""
    safe_cells = max(1, cells)
    width = safe_cells * 2
    height = 4
    all_coords = [(x, y) for y in range(height) for x in range(width)]
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    def _center_weight(x: int, y: int, *, invert: bool) -> float:
        nx = (x - cx) / max(1.0, cx)
        ny = (y - cy) / max(1.0, cy)
        dist_sq = nx * nx + ny * ny
        return (0.25 + dist_sq * 1.8) if invert else (0.25 + math.exp(-1.6 * dist_sq) * 2.0)

    rng = random.Random(f"diffuse_cloud:{safe_cells}:{seed_token:.6f}:{cycle_idx}")
    dots_per_step = 2 if safe_cells >= 6 else 1
    lit: set[tuple[int, int]] = set()
    frames: list[str] = []

    # 1. Center-biased condensation (fill)
    unlit = list(all_coords)
    fill_weights = [_center_weight(x, y, invert=False) for x, y in unlit]
    while unlit:
        for _ in range(min(dots_per_step, len(unlit))):
            lit.add(_weighted_dot_pop(unlit, fill_weights, rng))
        frames.append(_render_braille_lit(safe_cells, lit))

    # 2. Brief full-cloud hold (3 ticks)
    full_frame = frames[-1]
    frames.extend((full_frame, full_frame, full_frame))

    # 3. Edge-biased evaporation inward (drain)
    lit_list = list(lit)
    drain_weights = [_center_weight(x, y, invert=True) for x, y in lit_list]
    while lit_list:
        for _ in range(min(dots_per_step, len(lit_list))):
            lit.discard(_weighted_dot_pop(lit_list, drain_weights, rng))
        frames.append(_render_braille_lit(safe_cells, lit))

    return tuple(frames)


_CLOUD_PHASE_ANCHOR_TICK: dict[float, int] = {}


def render_diffuse_cloud_frame(
    *,
    cells: int,
    tick: int,
    seed_token: float,
    ascii_mode: bool = False,
) -> str:
    """Render the ``diffuse_cloud`` frame for ``tick``, reseeding on new operations and cycles."""
    safe_cells = max(1, cells)
    key = round(seed_token, 4)
    if key in _CLOUD_PHASE_ANCHOR_TICK:
        anchor = _CLOUD_PHASE_ANCHOR_TICK[key]
    elif tick > 256:
        anchor = tick
        if len(_CLOUD_PHASE_ANCHOR_TICK) >= 16:
            _CLOUD_PHASE_ANCHOR_TICK.pop(next(iter(_CLOUD_PHASE_ANCHOR_TICK)))
        _CLOUD_PHASE_ANCHOR_TICK[key] = anchor
    else:
        anchor = 0
    step = max(0, tick - anchor)
    if ascii_mode:
        ascii_cycle = (
            " " * safe_cells,
            ".".center(safe_cells),
            "..".center(safe_cells),
            "::".center(safe_cells),
            "#" * safe_cells,
            "::".center(safe_cells),
            ".".center(safe_cells),
        )
        return ascii_cycle[step % len(ascii_cycle)]
    # Peak-computing cycle length is deterministic per cell count (all 4 braille rows = 8 dots/cell):
    dots_per_step = 2 if safe_cells >= 6 else 1
    steps_half = math.ceil((safe_cells * 8) / dots_per_step)
    cycle_len = steps_half + 3 + steps_half
    cycle_idx, step_in_cycle = divmod(step, cycle_len)
    frames = _diffuse_cloud_cycle_frames(safe_cells, round(seed_token, 3), cycle_idx)
    return frames[min(step_in_cycle, len(frames) - 1)]
