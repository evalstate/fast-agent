"""splash — the website's wordmark splash, in braille.

"fast-" / "agent" stacked and tilted over one big amber burst, a few teal atomic sparkles at
the corners and the tagline typed out underneath. The one loud, salesman variant.

Rendering notes: every layer is a whole-canvas byte string (one byte per dot) held as a Python
big int, so compositing (texture, keyline erosion, lettering halo, dissolves) is a handful of
C-speed ``&`` / ``|`` / shift operations. Only the burst polygon is re-rasterised while it moves,
and finished frames are memoised on their quantised animation state, so a resting splash costs
a dictionary lookup.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache
from operator import itemgetter
from typing import TYPE_CHECKING

from rich.text import Text

from fast_agent.ui.live.splash.canvas import ACCENT, INK, LINK, MUTED, BrailleCanvas
from fast_agent.ui.live.splash.core import (
    Knob,
    SplashContext,
    center_block,
    clamp01,
    ease_in,
    ease_in_out,
    ease_out,
    ease_pop,
    hash01,
    stagger,
    vcenter,
)
from fast_agent.ui.live.splash.hints import hint_block
from fast_agent.ui.live.splash.variants._splash_data import STACKS

if TYPE_CHECKING:
    from collections.abc import Sequence

type Point = tuple[float, float]
type Shape = tuple[tuple[Point, ...], ...]

TAGLINE = "The harness your model deserves."
CURSOR = "█"

BURSTS = ("score", "capsule", "star")
FILLS = ("halftone", "hatch", "outline", "solid")
TONES = ("ink", "accent")
LANDS = ("pop", "stamp", "dissolve")
IDLES = ("off", "twinkle", "ratchet")

REST_ANGLE = 28.0  # the site's resting rotation of the burst
SWING_FROM = -18.0
SWING_OVER = 35.0
# One ratchet notch per burst shape: a notch lands on an identical silhouette.
NOTCH = {"score": 20.0, "capsule": 72.0, "star": 72.0}
RATCHET_EVERY_S = 7.0
RATCHET_MOVE_S = 0.6
TWINKLE_EVERY_S = 2.6
TWINKLE_MOVE_S = 1.3
CURSOR_BLINK_S = 0.6
CURSOR_BLINKS = 3

MIN_ART_ROWS = 11  # the smallest baked lettering is 43 dots tall
# Lettering width relative to the burst diameter: slimmer shapes need more room to show.
LETTER_SPAN = {"score": 1.0, "capsule": 0.88, "star": 0.88}

# Sparkle slots around the burst: (x, y, size) in burst radii, in order of appearance.
_SPARK_SLOTS: tuple[tuple[float, float, float], ...] = (
    (-1.22, -0.66, 0.062),
    (1.26, 0.46, 0.05),
    (1.08, -0.88, 0.04),
    (-1.12, 0.84, 0.045),
    (-1.5, 0.12, 0.036),
    (1.55, -0.26, 0.04),
)


# -- burst shapes (unit radius, y down) --------------------------------------------------
def _capsule_outline(ax: float, ay: float, bx: float, by: float, r: float) -> tuple[Point, ...]:
    """Polygon outline of a round-capped segment."""
    heading = math.atan2(by - ay, bx - ax)
    steps = 8
    pts: list[Point] = []
    for cx, cy, start in ((bx, by, heading - math.pi / 2), (ax, ay, heading + math.pi / 2)):
        for i in range(steps + 1):
            a = start + math.pi * i / steps
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return tuple(pts)


def _radial(count: int, radii: Sequence[float], phase: float = -math.pi / 2) -> tuple[Point, ...]:
    """Regular polygon whose vertices cycle through ``radii`` (star / burst outlines)."""
    return tuple(
        (
            radii[i % len(radii)] * math.cos(phase + math.tau * i / count),
            radii[i % len(radii)] * math.sin(phase + math.tau * i / count),
        )
        for i in range(count)
    )


@lru_cache(maxsize=4)
def _unit_shape(kind: str) -> Shape:
    if kind == "capsule":  # assets/mono/burst.svg: five round capsules
        arms = _radial(5, (1.0,))
        return tuple(
            _capsule_outline(x * -0.16, y * -0.16, x * 0.765, y * 0.765, 0.235) for x, y in arms
        )
    if kind == "star":  # assets/mono/star.svg: fat five-point star with a round keyline
        core = _radial(10, (0.86, 0.47))
        edges = tuple(
            _capsule_outline(*core[i], *core[(i + 1) % 10], 0.13) for i in range(len(core))
        )
        return (core, *edges)
    return (_radial(36, (1.0, 0.835)),)  # assets/mono/score.svg: 36-point score burst


def _fill_polygon(buf: bytearray, w: int, h: int, pts: Sequence[Point], ones: bytes) -> None:
    """Even-odd scanline fill writing ``0xFF`` spans (a one-dot side margin is kept clear)."""
    crossings: dict[int, list[float]] = {}
    bx, by = pts[-1]
    for ax, ay in pts:
        x0, y0, x1, y1 = (ax, ay, bx, by) if ay < by else (bx, by, ax, ay)
        bx, by = ax, ay
        first = max(0, math.ceil(y0))
        last = min(h - 1, math.ceil(y1) - 1)
        if last < first:
            continue
        slope = (x1 - x0) / (y1 - y0)
        x = x0 + (first - y0) * slope
        for y in range(first, last + 1):
            crossings.setdefault(y, []).append(x)
            x += slope
    for y, xs in crossings.items():
        xs.sort()
        base = y * w
        for i in range(0, len(xs) - 1, 2):
            a = max(1, math.ceil(xs[i]))
            b = min(w - 2, math.floor(xs[i + 1]))
            if b >= a:
                buf[base + a : base + b + 1] = ones[: b - a + 1]


# -- big-int dot layers ------------------------------------------------------------------
def _layer(data: bytes | bytearray) -> int:
    return int.from_bytes(data, "little")


def _dilate(layer: int, w: int, k: int, full: int) -> int:
    for _ in range(k):
        layer |= (layer << 8) | (layer >> 8)
        layer |= (layer << 8 * w) | (layer >> 8 * w)
    return layer & full


def _erode(layer: int, w: int, k: int) -> int:
    for _ in range(k):
        layer &= (layer << 8) & (layer >> 8)
        layer &= (layer << 8 * w) & (layer >> 8 * w)
    return layer


@lru_cache(maxsize=257)
def _below_table(level: int) -> bytes:
    return bytes(0xFF if i < level else 0 for i in range(256))


@lru_cache(maxsize=4)
def _thresholds(count: int, seed: int) -> bytes:
    """Stable per-dot dissolve thresholds (one byte per dot)."""
    return random.Random(seed * 7919 + count).randbytes(count)


def _dissolve(count: int, seed: int, level: int) -> int:
    """Layer keeping the dots whose threshold is below ``level`` (0..256)."""
    return _layer(_thresholds(count, seed).translate(_below_table(level)))


@lru_cache(maxsize=8)
def _texture(w: int, h: int, fill: str, shade: float) -> int:
    """Screen-space burst texture as a 0xFF / 0x00 layer (stable while the burst turns)."""
    if fill == "hatch":
        period = 6
        width = max(1, min(period - 1, round(shade * period)))
        tiles = [bytes(0xFF if (x + y) % period < width else 0 for x in range(w)) for y in range(6)]
    else:  # halftone: 45-degree clustered-dot screen on a 4x4 tile
        rank = _halftone_ranks()
        level = max(1, round(shade * 16))
        tiles = [bytes(0xFF if rank[y][x % 4] < level else 0 for x in range(w)) for y in range(4)]
    return _layer(b"".join(tiles[y % len(tiles)] for y in range(h)))


@lru_cache(maxsize=1)
def _halftone_ranks() -> tuple[tuple[int, ...], ...]:
    def dist(x: int, y: int) -> float:
        best = 99.0
        for cx, cy in ((0.5, 0.5), (2.5, 2.5)):
            dx = min(abs(x - cx), 4 - abs(x - cx))
            dy = min(abs(y - cy), 4 - abs(y - cy))
            best = min(best, dx * dx + dy * dy)
        return best

    order = sorted(((dist(x, y), (x * 5 + y * 3) % 16, x, y) for y in range(4) for x in range(4)))
    rank = [[0] * 4 for _ in range(4)]
    for i, (_, _, x, y) in enumerate(order):
        rank[y][x] = i
    return tuple(tuple(row) for row in rank)


@lru_cache(maxsize=4)
def _letter_rows(px: int) -> tuple[int, tuple[bytes, ...]]:
    """Unpack a baked stack into one 0xFF / 0x00 byte string per dot row."""
    w, rows = STACKS[px]
    bits = len(rows[0]) * 4
    table = bytes.maketrans(b"01", b"\x00\xff")
    return w, tuple(format(int(r, 16), f"0{bits}b")[:w].encode().translate(table) for r in rows)


def _stamp_letters(geo: _Geometry, scale: float) -> int:
    """Lettering layer, centred on the burst, nearest-neighbour scaled by ``scale``."""
    mw, rows = _letter_rows(geo.px)
    mh = len(rows)
    dw, dh = max(2, round(mw * scale)), max(1, round(mh * scale))
    if dw == mw and dh == mh:
        scaled: Sequence[bytes] = rows
    else:
        pick = itemgetter(*[min(mw - 1, int(i * mw / dw)) for i in range(dw)])
        scaled = [bytes(pick(rows[min(mh - 1, int(j * mh / dh))])) for j in range(dh)]
    buf = bytearray(geo.w * geo.h)
    ox, oy = round(geo.cx - dw / 2), round(geo.cy - dh / 2)
    a, b = max(1, ox), min(geo.w - 1, ox + dw)
    if b <= a:
        return 0
    for j, row in enumerate(scaled):
        y = oy + j
        if 0 <= y < geo.h:
            buf[y * geo.w + a : y * geo.w + b] = row[a - ox : b - ox]
    return _layer(buf)


# -- layout ------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _Geometry:
    """Art canvas for one pane size: all in dots except ``cols`` / ``rows``."""

    cols: int
    rows: int
    w: int
    h: int
    d: float  # burst diameter
    cx: float
    cy: float
    px: int  # baked lettering size


def _geometry(cols: int, max_rows: int, scale: float, span: float) -> _Geometry:
    smallest = STACKS[min(STACKS)][1]
    w = cols * 2
    fit = min(max_rows * 4 - 2, (w - 4) / span)
    d = max(len(smallest) + 4.0, min(fit, fit * 0.9 * scale))
    px = min(STACKS)
    for size, (mask_w, mask_rows) in STACKS.items():
        if mask_w <= min(d * span, w - 4) and len(mask_rows) <= d * 0.86 * span:
            px = max(px, size)
    rows = min(max_rows, math.ceil((d + 2) / 4))
    h = rows * 4
    return _Geometry(cols, rows, w, h, d, w / 2, h / 2, px)


@dataclass(frozen=True, slots=True)
class _Look:
    """Knob values that decide the static look."""

    burst: str
    fill: str
    shade: float
    tone: str
    land: str
    idle: str
    density: float
    seed: int


def _look(ctx: SplashContext) -> _Look:
    params = ctx.params

    def choice(name: str, options: tuple[str, ...]) -> str:
        return options[int(params.get(name)) % len(options)]

    return _Look(
        burst=choice("burst", BURSTS),
        fill=choice("burst_fill", FILLS),
        shade=round(params.get("shade", 0.5), 3),
        tone=choice("tone", TONES),
        land=choice("land", LANDS),
        idle=choice("idle", IDLES),
        density=params.get("density", 0.5),
        seed=int(params.get("seed", 1)),
    )


@dataclass(frozen=True, slots=True)
class _Spark:
    x: float
    y: float
    r: float


def _sparks(geo: _Geometry, look: _Look) -> tuple[_Spark, ...]:
    """Sparkles that fit beside the burst; how many follows ``density``."""
    want = round(look.density * 5 + 0.01)
    radius = geo.d / 2
    out: list[_Spark] = []
    for i, (sx, sy, size) in enumerate(_SPARK_SLOTS):
        if len(out) >= want:
            break
        r = max(3.0, size * geo.d)
        x = geo.cx + radius * (sx + (hash01(i, 1, look.seed) - 0.5) * 0.12)
        y = geo.cy + radius * (sy + (hash01(i, 2, look.seed) - 0.5) * 0.12)
        x = min(max(x, r + 2), geo.w - r - 3) if abs(sx) < 1.5 else x
        y = min(max(y, r + 1), geo.h - r - 2)
        clear_of_burst = math.hypot(x - geo.cx, y - geo.cy) >= radius + r * 0.6
        if clear_of_burst and r + 1 <= x <= geo.w - r - 2:
            out.append(_Spark(round(x), round(y), r))
    return tuple(out)


# -- animation state ---------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _Frame:
    """Quantised animation state: equal frames render identically (and are memoised)."""

    angle: float
    burst_scale: float
    burst_level: int  # dissolve level 0..256
    letter_scale: float
    letter_level: int
    sparks: tuple[tuple[float, float], ...]  # (grow, twinkle) per sparkle
    typed: int
    cursor: bool
    hints: float


def _q(value: float, steps: int) -> float:
    return round(value * steps) / steps


def _span(p: float, start: float, end: float) -> float:
    return clamp01((p - start) / (end - start))


def _enter_frame(p: float, look: _Look, n_sparks: int) -> _Frame:
    pop = ease_pop(_span(p, 0.0, 0.3))
    angle = SWING_FROM + (SWING_OVER - SWING_FROM) * ease_in_out(_span(p, 0.28, 0.56))
    angle += (REST_ANGLE - SWING_OVER) * ease_in_out(_span(p, 0.56, 0.72))
    land = _span(p, 0.2, 0.5)
    letter_scale, letter_level = 1.0, 256
    if look.land == "pop":
        letter_scale = 0.55 + 0.45 * ease_pop(land)
    elif look.land == "stamp":
        letter_scale = 1.9 - 0.9 * ease_out(land)
    else:
        letter_level = round(256 * ease_in_out(_span(p, 0.2, 0.6)))
    if land <= 0:
        letter_level = 0
    sparks = tuple(
        (_q(ease_pop(stagger(_span(p, 0.42, 0.86), i, n_sparks, 0.4)), 16), 0.0)
        for i in range(n_sparks)
    )
    typing = _span(p, 0.45, 0.97)
    return _Frame(
        angle=_q(angle, 2),
        burst_scale=_q(0.4 + 0.6 * pop, 100),
        burst_level=round(256 * _span(p, 0.0, 0.12)),
        letter_scale=_q(letter_scale, 100),
        letter_level=letter_level,
        sparks=sparks,
        typed=int(len(TAGLINE) * typing),
        cursor=0.0 < typing,
        hints=_q(_span(p, 0.35, 1.0), 128),
    )


def _idle_frame(t: float, look: _Look, n_sparks: int, motion: bool) -> _Frame:
    angle = REST_ANGLE
    twinkle = [0.0] * n_sparks
    if motion and look.idle != "off" and n_sparks:
        beat, into = divmod(t, TWINKLE_EVERY_S)
        if beat >= 1 and into < TWINKLE_MOVE_S:
            order = int(hash01(int(beat), 7, look.seed) * n_sparks) if n_sparks > 1 else 0
            which = (int(beat) + order) % n_sparks
            twinkle[which] = _q(math.sin(math.pi * into / TWINKLE_MOVE_S), 12)
    if motion and look.idle == "ratchet":
        into = t % RATCHET_EVERY_S - (RATCHET_EVERY_S - RATCHET_MOVE_S)
        if into > 0:
            angle += NOTCH[look.burst] * ease_in_out(into / RATCHET_MOVE_S)
    blinking = motion and t < CURSOR_BLINK_S * CURSOR_BLINKS
    return _Frame(
        angle=_q(angle, 2),
        burst_scale=1.0,
        burst_level=256,
        letter_scale=1.0,
        letter_level=256,
        sparks=tuple((1.0, tw) for tw in twinkle),
        typed=len(TAGLINE),
        cursor=blinking and (t % CURSOR_BLINK_S) < CURSOR_BLINK_S / 2,
        hints=1.0,
    )


def _exit_frame(p: float, n_sparks: int) -> _Frame:
    fade = round(256 * (1 - ease_out(_span(p, 0.0, 0.8))))
    return _Frame(
        angle=_q(REST_ANGLE - 14 * ease_in(p), 2),
        burst_scale=_q(1 - 0.3 * ease_in(p), 100),
        burst_level=fade,
        letter_scale=1.0,
        letter_level=round(fade * 0.8),
        sparks=tuple(
            (_q(1 - ease_in(_span(p, 0.45 + 0.08 * (i % 3), 0.92)), 16), 0.0)
            for i in range(n_sparks)
        ),
        typed=int(len(TAGLINE) * (1 - _span(p, 0.0, 0.6))),
        cursor=False,
        hints=_q(1 - _span(p, 0.0, 0.8), 128),
    )


# -- drawing -----------------------------------------------------------------------------
class _Scene:
    """Static layers for one geometry + look, plus a small cache of rotated bursts."""

    def __init__(self, geo: _Geometry, look: _Look) -> None:
        self.geo = geo
        self.look = look
        self.count = geo.w * geo.h
        self.full = (1 << (8 * self.count)) - 1
        self.unit = self.full // 0xFF  # 0x01 in every byte: multiply by an ink id
        self.ones = b"\xff" * geo.w
        self.sparks = _sparks(geo, look)
        big = geo.d >= 96
        self.keyline = (3 if big else 2) if look.fill == "outline" else (2 if big else 1)
        self.halo = (2 if big else 1) + (1 if look.fill == "solid" else 0)
        self.letter_ink = INK if look.tone == "ink" else ACCENT
        self.burst_ink = ACCENT if look.tone == "ink" else MUTED
        self.letters = _stamp_letters(geo, 1.0)
        self.keep = self._knockout(self.letters)
        self._bursts: dict[tuple[float, float], int] = {}

    def _knockout(self, letters: int) -> int:
        """Everything except the lettering, its halo and a short drop shadow."""
        w, k = self.geo.w, self.halo
        shadow = letters << 8 * (k + k * w)
        return self.full ^ _dilate(letters | shadow, w, k, self.full)

    def burst(self, angle: float, scale: float) -> int:
        """Burst layer (0xFF dots) at ``angle`` degrees clockwise, keyline + texture applied."""
        key = (angle % NOTCH[self.look.burst], scale)
        cached = self._bursts.get(key)
        if cached is not None:
            return cached
        geo = self.geo
        radius = geo.d / 2 * scale
        ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        buf = bytearray(self.count)
        for poly in _unit_shape(self.look.burst):
            pts = [
                (geo.cx + radius * (x * ca - y * sa), geo.cy + radius * (x * sa + y * ca))
                for x, y in poly
            ]
            _fill_polygon(buf, geo.w, geo.h, pts, self.ones)
        solid = _layer(buf)
        fill = self.look.fill
        if fill != "solid":
            inner = _erode(solid, geo.w, self.keyline)
            body = 0 if fill == "outline" else inner & _texture(geo.w, geo.h, fill, self.look.shade)
            solid = (solid ^ inner) | body
        if len(self._bursts) >= 24:
            self._bursts.clear()
        self._bursts[key] = solid
        return solid

    def art(self, frame: _Frame, styles: Sequence[str]) -> list[Text]:
        geo, seed = self.geo, self.look.seed
        if frame.letter_level <= 0:
            letters, keep = 0, self.full
        elif frame.letter_scale == 1.0:
            letters, keep = self.letters, self.keep
        else:
            letters = _stamp_letters(geo, frame.letter_scale)
            keep = self._knockout(letters)
        if 0 < frame.letter_level < 256:
            letters &= _dissolve(self.count, seed + 1, frame.letter_level)
            keep = self._knockout(letters)
        burst = 0
        if frame.burst_level > 0:
            burst = self.burst(frame.angle, frame.burst_scale) & keep
            if frame.burst_level < 256:
                burst &= _dissolve(self.count, seed, frame.burst_level)
        # 0xFF & (0x01 * ink) == ink, so one multiply paints a whole layer.
        dots = (burst & (self.unit * self.burst_ink)) | (letters & (self.unit * self.letter_ink))
        canvas = BrailleCanvas(geo.cols, geo.rows)
        canvas.ink = bytearray(dots.to_bytes(self.count, "little"))
        for spark, (grow, twinkle) in zip(self.sparks, frame.sparks, strict=False):
            _draw_spark(canvas, spark, grow, twinkle)
        return canvas.to_lines(styles)


def _draw_spark(canvas: BrailleCanvas, spark: _Spark, grow: float, twinkle: float) -> None:
    """Atomic sparkle: four long rays, four short diagonals, dot terminals."""
    r = spark.r * grow
    if r < 0.75:
        return
    x, y = spark.x, spark.y
    long_r = r * (1 - 0.45 * twinkle)
    short_r = r * 0.6 * (1 + 0.55 * twinkle) * math.sqrt(0.5)
    rays = [(1, 0, long_r), (0, 1, long_r)]
    if spark.r >= 4.5:
        rays += [(1, 1, short_r), (1, -1, short_r)]
    for dx, dy, reach in rays:
        ex, ey = round(dx * reach), round(dy * reach)
        canvas.line(x - ex, y - ey, x + ex, y + ey, LINK)
        if spark.r >= 6 and dx * dy == 0 and grow >= 1:
            for sign in (-1, 1):
                canvas.circle(x + sign * ex, y + sign * ey, 1.0, LINK)


def _tagline(ctx: SplashContext, frame: _Frame) -> Text:
    """Typed tagline; fixed width so the cursor never shifts the layout."""
    palette = ctx.palette
    line = Text(TAGLINE[: frame.typed], style=palette.ink)
    used = frame.typed
    if frame.cursor:
        line.append(CURSOR, style=palette.campaign)
        used += 1
    line.append(" " * (len(TAGLINE) + 1 - used))
    return line


@lru_cache(maxsize=6)
def _scene(geo: _Geometry, look: _Look) -> _Scene:
    return _Scene(geo, look)


class SplashWordmarkVariant:
    name: str = "splash"
    title: str = "splash — tilted wordmark on a score burst, sparkles, typed tagline"
    knobs: tuple[Knob, ...] = (
        Knob("burst", 0, 0, len(BURSTS) - 1, 1, "burst shape behind the wordmark", BURSTS),
        Knob("burst_fill", 0, 0, len(FILLS) - 1, 1, "how the burst is inked", FILLS),
        Knob("shade", 0.35, 0.1, 0.9, 0.05, "halftone / hatch weight of the burst"),
        Knob(
            "tone", 0, 0, len(TONES) - 1, 1, "lettering colour (accent = on a muted burst)", TONES
        ),
        Knob("land", 0, 0, len(LANDS) - 1, 1, "how the lettering arrives", LANDS),
        Knob("idle", 1, 0, len(IDLES) - 1, 1, "idle loop", IDLES),
    )
    defaults: dict[str, float]

    def __init__(self) -> None:
        self.defaults = {"enter_s": 1.8}  # room for pop, swing, landing and the typed tagline
        self._art: dict[tuple[object, ...], list[Text]] = {}

    def render(self, ctx: SplashContext) -> list[Text]:
        look = _look(ctx)
        hints = hint_block(ctx, reveal=1.0)
        below = 2 + (1 + len(hints) if hints else 0)  # blank, tagline, [blank, hints]
        if ctx.rows - below < MIN_ART_ROWS and len(hints) > 1:
            hints = hints[-1:]  # keep the footer line only
            below = 4
        if ctx.rows - below < MIN_ART_ROWS:
            hints, below = [], 2
        scale = ctx.params.get("scale", 1.0)
        geo = _geometry(ctx.cols, max(1, ctx.rows - below), scale, LETTER_SPAN[look.burst])
        scene = _scene(geo, look)
        frame = self._frame(ctx, look, len(scene.sparks))

        lines = list(self._art_lines(scene, frame, ctx.palette.ink_styles))
        lines.append(Text(""))
        lines += center_block([_tagline(ctx, frame)], ctx.cols)
        if hints:
            if frame.hints < 1:
                hints = hint_block(ctx, reveal=frame.hints)[-len(hints) :]
            lines.append(Text(""))
            lines += center_block(hints, ctx.cols)
        return vcenter(lines, ctx.rows, bias=0.5)

    @staticmethod
    def _frame(ctx: SplashContext, look: _Look, n_sparks: int) -> _Frame:
        if ctx.phase == "enter":
            return _enter_frame(ctx.p, look, n_sparks)
        if ctx.phase == "exit":
            return _exit_frame(ctx.p, n_sparks)
        return _idle_frame(ctx.phase_t, look, n_sparks, ctx.params.motion)

    def _art_lines(self, scene: _Scene, frame: _Frame, styles: Sequence[str]) -> list[Text]:
        """Memoise art on its visible state (tagline / hint progress do not touch it)."""
        key = (
            scene.geo,
            scene.look,
            tuple(styles),
            frame.angle,
            frame.burst_scale,
            frame.burst_level,
            frame.letter_scale,
            frame.letter_level,
            frame.sparks,
        )
        lines = self._art.get(key)
        if lines is None:
            if len(self._art) >= 16:
                self._art.clear()
            lines = self._art[key] = scene.art(frame, styles)
        return lines


VARIANT = SplashWordmarkVariant()
