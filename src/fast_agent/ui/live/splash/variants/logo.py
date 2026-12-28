"""``logo`` splash: the chevron-tile app icon, drawn in braille, with a lockup and hints.

The icon geometry follows ``assets/mono/tile.svg`` (rounded tile, soft round-capped chevron)
and ``assets/mono/chevron.svg`` for the bare mark. Everything static is rasterised once per
size/knob key; a frame only walks the lit dots of the tile and the chevron.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING

from rich.text import Text

from fast_agent.ui.live.splash.canvas import ACCENT, EMPTY, LINK, BrailleCanvas
from fast_agent.ui.live.splash.core import (
    Knob,
    SplashContext,
    block_width,
    center_block,
    clamp01,
    ease_in,
    ease_in_out,
    ease_out,
    ease_pop,
    hash01,
    hstack,
    pad_line,
    reveal_text,
    stagger,
    vcenter,
)
from fast_agent.ui.live.splash.hints import hint_block, hint_pairs, identity_line

if TYPE_CHECKING:
    from collections.abc import Sequence

TAGLINE = "The harness your model deserves."

TILES: tuple[str, ...] = ("keyline", "halftone", "solid", "inverse", "none")
LAYOUTS: tuple[str, ...] = ("auto", "stacked", "side")
ENTRANCES: tuple[str, ...] = ("draw", "slide", "dissolve")
IDLES: tuple[str, ...] = ("chase", "caret", "glint", "still")
LEAVES: tuple[str, ...] = ("dash", "dissolve")

_BAYER: tuple[tuple[int, ...], ...] = ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5))
_MIN_ICON_ROWS = 5
_SIDE_GAP = 4
_CHASE_PERIOD = 7.0
_CARET_PERIOD = 1.6
_GLINT_PERIOD = 6.0

type _Pt = tuple[float, float]


@dataclass(frozen=True, slots=True)
class _Geometry:
    """Icon geometry on the brand's 100-unit box."""

    points: tuple[_Pt, _Pt, _Pt]
    stroke: float
    echo_dx: tuple[float, float]  # x offsets of the two chase echoes
    echo_r: tuple[float, float]  # echo stroke radius as a fraction of the hero radius
    caret: tuple[float, float, float, float]  # x0, x1, y, radius
    extent: float  # art width in units (the bare chevron's echoes overhang the box)


_TILE_GEOMETRY = _Geometry(
    points=((38, 26), (62, 50), (38, 74)),
    stroke=15,
    echo_dx=(17, 27),
    echo_r=(0.24, 0.16),
    caret=(67, 81, 71, 3.4),
    extent=100,
)
_BARE_GEOMETRY = _Geometry(
    points=((34, 16), (70, 50), (34, 84)),
    stroke=24,
    echo_dx=(26, 41),
    echo_r=(0.24, 0.16),
    caret=(74, 100, 78, 5.5),
    extent=118,
)


@dataclass(frozen=True, slots=True)
class _Extra:
    """A small secondary shape (chase echo, caret): dot indices plus reveal thresholds."""

    idx: tuple[int, ...]
    thr: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _Art:
    """Pre-rasterised icon for one canvas size / knob combination."""

    cols: int
    rows: int
    w: int
    size: int
    inverse: bool  # chevron is knocked out of the tile instead of inked
    carve: bool  # extras are knocked out of the fill instead of inked
    clip: bool  # moving chevron is clipped to the tile interior
    chev_idx: tuple[int, ...]
    chev_x: tuple[int, ...]
    chev_u: tuple[float, ...]  # position along the stroke, slightly beyond 0..1 at the caps
    chev_thr: tuple[float, ...]
    chev_even: tuple[bool, ...]  # checkerboard parity, for the glint's halftone band
    chev_row: tuple[float, ...]  # per-row hash: picks the rows that become speed lines
    chev_lag: tuple[float, ...]  # 0 at the chevron's right edge .. 1 at its left
    u_lo: float
    u_hi: float
    x_lo: int
    x_hi: int
    tile_idx: tuple[int, ...]
    tile_ink: bytes
    tile_order: tuple[float, ...]  # trace order (perimeter angle for the keyline)
    tile_thr: tuple[float, ...]
    tile_rest: bytes
    rest: bytes
    inside: bytes
    echoes: tuple[_Extra, _Extra]
    caret: _Extra
    # Resting lines can outlive the raster cache. Keep a unique token, not a
    # recyclable id or a strong reference to the full raster.
    cache_token: object = field(default_factory=object, init=False, repr=False, compare=False)


# -- static rasterisation ---------------------------------------------------------------
def _stroke_field(points: Sequence[_Pt], x: float, y: float) -> tuple[float, float]:
    """Distance to the polyline's centre line and the position ``u`` along it."""
    best = math.inf
    best_u = 0.0
    lengths = [math.dist(points[i], points[i + 1]) for i in range(len(points) - 1)]
    total = sum(lengths)
    run = 0.0
    last = len(lengths) - 1
    for i, seg_len in enumerate(lengths):
        (ax, ay), (bx, by) = points[i], points[i + 1]
        dx, dy = bx - ax, by - ay
        t = ((x - ax) * dx + (y - ay) * dy) / (seg_len * seg_len)
        tc = 0.0 if t < 0 else 1.0 if t > 1 else t
        dist = math.hypot(x - ax - dx * tc, y - ay - dy * tc)
        if dist < best:
            best = dist
            # Let u run past the ends so the round caps draw in rather than pop.
            free = (i == 0 and t < 0) or (i == last and t > 1)
            best_u = (run + (t if free else tc) * seg_len) / total
        run += seg_len
    return best, best_u


def _tile_sdf(size: int, x: float, y: float) -> float:
    half = size / 2
    rad = 0.23 * size
    qx = abs(x - half) - (half - 0.5 - rad)
    qy = abs(y - half) - (half - 0.5 - rad)
    return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - rad


def _scaled(points: Sequence[_Pt], k: float, dx: float = 0.0) -> list[_Pt]:
    return [((px + dx) * k, py * k) for px, py in points]


def _raster_stroke(
    points: Sequence[_Pt], r: float, w: int, h: int
) -> list[tuple[int, int, float, float]]:
    """Lit dots of a round-capped stroke as ``(x, y, u, distance)``."""
    x0 = max(0, math.floor(min(p[0] for p in points) - r))
    x1 = min(w - 1, math.ceil(max(p[0] for p in points) + r))
    y0 = max(0, math.floor(min(p[1] for p in points) - r))
    y1 = min(h - 1, math.ceil(max(p[1] for p in points) + r))
    out: list[tuple[int, int, float, float]] = []
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            dist, u = _stroke_field(points, x + 0.5, y + 0.5)
            if dist <= r:
                out.append((x, y, u, dist))
    return out


def _extra(dots: Sequence[tuple[int, int, float]], w: int, allowed: bytes | None) -> _Extra:
    """Pack ``(x, y, threshold)`` dots, dropping any outside ``allowed``."""
    kept = [d for d in dots if allowed is None or allowed[d[1] * w + d[0]]]
    return _Extra(idx=tuple(y * w + x for x, y, _t in kept), thr=tuple(t for _x, _y, t in kept))


def _tile_dot(tile: str, level: int, x: int, y: int, d: float, keyline: float) -> int:
    """Ink for one tile dot at signed distance ``d`` (<= 0 inside) from the tile edge."""
    if tile == "inverse":
        return ACCENT
    if tile == "solid" or d > -keyline:
        return LINK
    if tile == "halftone" and d < -keyline - 1 and _BAYER[y & 3][x & 3] < level:
        return LINK
    return EMPTY


@lru_cache(maxsize=24)
def _build_art(size: int, cols: int, tile: str, weight: float, level: int, seed: int) -> _Art:
    geo = _BARE_GEOMETRY if tile == "none" else _TILE_GEOMETRY
    w, h = cols * 2, size
    k = size / 100
    r = max(1.2, geo.stroke * weight * k / 2)
    hero = _raster_stroke(_scaled(geo.points, k), r, w, h)
    keyline = max(2.0, round(size / 40))
    margin = max(3.0, 0.04 * size)

    # Chevron clearance: a tile dot sharing a braille cell with amber would take its colour.
    blocked = bytearray(w * h)
    if tile in ("halftone", "solid"):
        for x, y, _u, _d in _raster_stroke(_scaled(geo.points, k), r + margin, w, h):
            blocked[y * w + x] = 1

    inside = bytearray(w * h)
    tile_dots: list[tuple[int, int, int]] = []
    interior = bytearray(w * h)
    for y in range(h):
        for x in range(min(w, size)):
            if tile == "none":
                inside[y * w + x] = 1
                continue
            d = _tile_sdf(size, x + 0.5, y + 0.5)
            if d > 0:
                continue
            inside[y * w + x] = 1
            if d < -keyline - 2:
                interior[y * w + x] = 1
            ink = _tile_dot(tile, level, x, y, d, keyline)
            if ink and not blocked[y * w + x]:
                tile_dots.append((x, y, ink))
    if tile == "none":
        inside = bytearray(b"\x01" * (w * h))

    half = size / 2
    tile_rest = bytearray(w * h)
    for x, y, ink in tile_dots:
        tile_rest[y * w + x] = ink
    rest = bytearray(tile_rest)
    for x, y, _u, _d in hero:
        rest[y * w + x] = EMPTY if tile == "inverse" else ACCENT

    def order(x: int, y: int) -> float:
        """Clockwise sweep from the top-left corner; the fill trails the keyline slightly."""
        ang = math.atan2(y + 0.5 - half, x + 0.5 - half) + 0.75 * math.pi
        sweep = (ang % math.tau) / math.tau * 0.8
        if _tile_sdf(size, x + 0.5, y + 0.5) > -keyline:
            return sweep
        return sweep + 0.04 + 0.14 * hash01(x, y, seed + 3)

    allowed = None if tile == "none" else bytes(interior)
    echo_min = 0.0 if tile == "none" else max(0.8, 0.017 * size)
    channel = {"halftone": 1.2, "solid": 0.6, "inverse": 0.6}.get(tile, 0.0)
    echoes = []
    for n, dx in enumerate(geo.echo_dx):
        er = max(echo_min * (1.0 - 0.3 * n), r * geo.echo_r[n]) + channel
        line = _raster_stroke(_scaled(geo.points, k, dx), er, w, h)
        # Echoes open out from the tip towards both ends.
        echoes.append(_extra([(x, y, abs(u - 0.5) * 1.9) for x, y, u, _d in line], w, allowed))
    cx0, cx1, cy, cr = geo.caret
    caret_pts = [(cx0 * k, cy * k), (cx1 * k, cy * k)]
    caret_line = _raster_stroke(caret_pts, max(1.0, cr * k), w, h)
    caret = _extra([(x, y, hash01(x, y, seed + 17)) for x, y, _u, _d in caret_line], w, allowed)

    us = [u for _x, _y, u, _d in hero]
    xs = [x for x, _y, _u, _d in hero]
    span = max(1, max(xs) - min(xs))
    return _Art(
        cols=cols,
        rows=size // 4,
        w=w,
        size=size,
        inverse=tile == "inverse",
        carve=tile in ("halftone", "solid", "inverse"),
        clip=tile != "none",
        chev_idx=tuple(y * w + x for x, y, _u, _d in hero),
        chev_x=tuple(xs),
        chev_u=tuple(us),
        chev_thr=tuple(hash01(x, y, seed) for x, y, _u, _d in hero),
        chev_even=tuple((x + y) % 2 == 0 for x, y, _u, _d in hero),
        chev_row=tuple(hash01(y, 5, seed + 23) for _x, y, _u, _d in hero),
        chev_lag=tuple(1.0 - (x - min(xs)) / span for x in xs),
        u_lo=min(us, default=0.0),
        u_hi=max(us, default=1.0),
        x_lo=min(xs, default=0),
        x_hi=max(xs, default=0),
        tile_idx=tuple(y * w + x for x, y, _ink in tile_dots),
        tile_ink=bytes(ink for _x, _y, ink in tile_dots),
        tile_order=tuple(order(x, y) for x, y, _ink in tile_dots),
        tile_thr=tuple(hash01(x, y, seed + 7) for x, y, _ink in tile_dots),
        tile_rest=bytes(tile_rest),
        rest=bytes(rest),
        inside=bytes(inside),
        echoes=(echoes[0], echoes[1]),
        caret=caret,
    )


@lru_cache(maxsize=8)
def _widen(art: _Art, cols: int) -> _Art:
    """Same art on a wider canvas (the exit dash needs room to the right)."""
    w0, w1 = art.w, cols * 2
    h = art.size

    def remap(idx: Sequence[int]) -> tuple[int, ...]:
        return tuple((i // w0) * w1 + i % w0 for i in idx)

    def grid(data: bytes) -> bytes:
        out = bytearray(w1 * h)
        for y in range(h):
            out[y * w1 : y * w1 + w0] = data[y * w0 : (y + 1) * w0]
        return bytes(out)

    return replace(
        art,
        cols=cols,
        w=w1,
        chev_idx=remap(art.chev_idx),
        tile_idx=remap(art.tile_idx),
        tile_rest=grid(art.tile_rest),
        rest=grid(art.rest),
        inside=grid(art.inside),
        echoes=(
            replace(art.echoes[0], idx=remap(art.echoes[0].idx)),
            replace(art.echoes[1], idx=remap(art.echoes[1].idx)),
        ),
        caret=replace(art.caret, idx=remap(art.caret.idx)),
    )


# -- per-frame state --------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _Frame:
    """What to draw this frame. All fields at their defaults is the resting icon."""

    tile_p: float = 1.0
    tile_trace: bool = False
    chev_mode: str = "rest"  # rest | draw | slide | fade | dash | glint
    chev_p: float = 1.0
    echo: tuple[float, float] = (0.0, 0.0)
    caret: float = 0.0
    text_p: float = 1.0

    @property
    def static(self) -> bool:
        return self.tile_p >= 1 and self.chev_mode == "rest"


def _pulse(
    c: float, start: float, rise: float = 0.5, hold: float = 0.9, fall: float = 0.9
) -> float:
    """0 -> 1 -> 0 envelope starting ``start`` seconds into a cycle."""
    x = c - start
    if x <= 0 or x >= rise + hold + fall:
        return 0.0
    if x < rise:
        return ease_out(x / rise)
    if x < rise + hold:
        return 1.0
    return 1.0 - ease_in_out((x - rise - hold) / fall)


def _idle_frame(ctx: SplashContext, idle: str, fade: float) -> _Frame:
    """Idle loop state; ``fade`` (1 -> 0) winds the loop down during the exit."""
    if idle == "still" or fade <= 0:
        return _Frame()
    if not ctx.params.motion:
        return _Frame(caret=1.0) if idle == "caret" else _Frame()
    it = ctx.t - ctx.params["enter_s"] * ctx.params["speed"]
    if it < 0:
        return _Frame()
    if idle == "caret":
        on = (it % _CARET_PERIOD) < _CARET_PERIOD * 0.55
        return _Frame(caret=fade if on else 0.0)
    if idle == "glint":
        c = it % _GLINT_PERIOD - 0.6
        if 0 < c < 1.1 and fade >= 1:
            return _Frame(chev_mode="glint", chev_p=c / 1.1)
        return _Frame()
    c = it % _CHASE_PERIOD
    second = fade if ctx.params["density"] >= 0.25 else 0.0  # low density: a single echo
    return _Frame(echo=(_pulse(c, 0.4) * fade, _pulse(c, 0.8) * second))


def _frame(ctx: SplashContext, entrance: str, idle: str, leave: str) -> _Frame:
    p = ctx.p
    if ctx.phase == "enter":
        text_p = clamp01((p - 0.25) / 0.75)
        if entrance == "draw":
            return _Frame(
                tile_p=ease_in_out(p / 0.6),
                tile_trace=True,
                chev_mode="draw",
                chev_p=ease_in_out((p - 0.22) / 0.63),
                text_p=text_p,
            )
        if entrance == "slide":
            return _Frame(
                tile_p=ease_out(p / 0.5),
                chev_mode="slide",
                chev_p=clamp01((p - 0.12) / 0.7),
                text_p=text_p,
            )
        return _Frame(
            tile_p=ease_out(p / 0.8),
            chev_mode="fade",
            chev_p=ease_out((p - 0.1) / 0.8),
            text_p=text_p,
        )
    if ctx.phase == "exit":
        base = _idle_frame(ctx, idle, 1.0 - clamp01(p * 3))
        text_p = 1.0 - clamp01(p / 0.6)
        if leave == "dash":
            return replace(
                base,
                tile_p=1.0 - ease_out(p / 0.7),
                chev_mode="dash",
                chev_p=p,
                text_p=text_p,
            )
        vis = (1.0 - clamp01(p / 0.9)) ** 1.5
        return replace(base, tile_p=vis, chev_mode="fade", chev_p=vis, text_p=text_p)
    return _idle_frame(ctx, idle, 1.0)


# -- composition ------------------------------------------------------------------------
def _draw_tile(art: _Art, buf: bytearray, frame: _Frame) -> None:
    if frame.tile_p <= 0:
        return
    p = frame.tile_p
    thresholds = art.tile_order if frame.tile_trace else art.tile_thr
    for i, ink, thr in zip(art.tile_idx, art.tile_ink, thresholds, strict=True):
        if thr < p:
            buf[i] = ink


def _chevron_dots(art: _Art, frame: _Frame, trail: float) -> list[int]:
    """Buffer indices covered by the chevron this frame."""
    mode, p = frame.chev_mode, frame.chev_p
    if mode == "rest":
        return list(art.chev_idx)
    if mode == "draw":
        head = art.u_lo + (art.u_hi - art.u_lo) * p + (1e-6 if p >= 1 else 0.0)
        return [i for i, u in zip(art.chev_idx, art.chev_u, strict=True) if u < head]
    if mode == "fade":
        return [i for i, thr in zip(art.chev_idx, art.chev_thr, strict=True) if thr < p]
    if mode == "glint":
        head = -0.2 + 1.4 * p
        return [
            i
            for i, u, even in zip(art.chev_idx, art.chev_u, art.chev_even, strict=True)
            if even or abs(u - head) > 0.1
        ]
    if mode == "slide":
        return _slide_dots(art, p)
    return _dash_dots(art, p, trail)


def _slide_dots(art: _Art, p: float) -> list[int]:
    if p <= 0:
        return []
    travel = art.x_hi + 2
    dx = round((ease_pop(p) - 1.0) * travel)
    gate = p * 4  # quick fade-up so the bare mark does not pop at the canvas edge
    w, inside, clip = art.w, art.inside, art.clip
    out: list[int] = []
    for i, x, thr in zip(art.chev_idx, art.chev_x, art.chev_thr, strict=True):
        nx = x + dx
        if 0 <= nx < w and thr < gate and (not clip or inside[i + dx]):
            out.append(i + dx)
    return out


def _dash_dots(art: _Art, p: float, trail: float) -> list[int]:
    """Chevron accelerating off to the right; a few rows smear into speed lines and wink out."""
    travel = art.w - art.x_lo + 2
    lead = ease_in(p / 0.85) * travel
    fade = (p - 0.45) / 0.45
    w = art.w
    out: list[int] = []
    rows = zip(art.chev_idx, art.chev_x, art.chev_thr, art.chev_row, art.chev_lag, strict=True)
    for i, x, thr, row, lag in rows:
        if row < trail:
            if thr < fade:
                continue
            dx = round(lead * (1.0 - 0.8 * lag))
        else:
            dx = round(lead)
        if x + dx < w:
            out.append(i + dx)
    return out


def _draw_extra(art: _Art, buf: bytearray, extra: _Extra, amount: float) -> None:
    if amount <= 0:
        return
    ink = EMPTY if art.carve else ACCENT
    if amount >= 1:
        for i in extra.idx:
            buf[i] = ink
        return
    for i, thr in zip(extra.idx, extra.thr, strict=True):
        if thr < amount:
            buf[i] = ink


def _compose(art: _Art, frame: _Frame, trail: float) -> bytearray:
    if frame.tile_p >= 1:
        buf = bytearray(art.rest if frame.chev_mode == "rest" else art.tile_rest)
    else:
        buf = bytearray(len(art.rest))
        _draw_tile(art, buf, frame)
    if frame.chev_mode != "rest":
        ink = EMPTY if art.inverse else ACCENT
        for i in _chevron_dots(art, frame, trail):
            buf[i] = ink
    _draw_extra(art, buf, art.echoes[0], frame.echo[0])
    _draw_extra(art, buf, art.echoes[1], frame.echo[1])
    _draw_extra(art, buf, art.caret, frame.caret)
    return buf


_rest_lines: dict[tuple[object, tuple[str, ...], float], list[Text]] = {}


def _art_lines(art: _Art, frame: _Frame, styles: tuple[str, ...], trail: float) -> list[Text]:
    """Braille lines for the icon; resting frames (with or without caret) are cached."""
    cache_key = None
    if frame.static and frame.echo == (0.0, 0.0) and frame.caret in (0.0, 1.0):
        cache_key = (art.cache_token, styles, frame.caret)
        cached = _rest_lines.get(cache_key)
        if cached is not None:
            return [line.copy() for line in cached]
    canvas = BrailleCanvas(art.cols, art.rows)
    canvas.ink = _compose(art, frame, trail)
    lines = canvas.to_lines(styles)
    if cache_key is not None:
        if len(_rest_lines) >= 32:
            _rest_lines.clear()
        _rest_lines[cache_key] = [line.copy() for line in lines]
    return lines


# -- text and layout --------------------------------------------------------------------
def _lockup(ctx: SplashContext, max_cols: int) -> list[Text]:
    identity = identity_line(ctx)
    if len(identity.plain) > max_cols:
        identity = identity_line(replace(ctx, agent="", model=""))
    if len(identity.plain) > max_cols:
        identity = identity_line(replace(ctx, agent="", model="", version=""))
    lines = [identity]
    if len(TAGLINE) <= max_cols:
        lines.append(Text(TAGLINE, style=ctx.palette.label))
    return lines


def _hint_list(ctx: SplashContext, max_rows: int) -> list[Text]:
    """Compact hints as a vertical key / wording list (for the column beside the icon)."""
    pairs = hint_pairs("compact")[: max(0, max_rows)]
    key_w = max((len(key) for key, _ in pairs), default=0)
    out: list[Text] = []
    for key, wording in pairs:
        line = Text()
        line.append(key.ljust(key_w), style=ctx.palette.key)
        line.append(f"  {wording}", style=ctx.palette.label)
        out.append(line)
    return out


def _reveal(lines: list[Text], p: float) -> list[Text]:
    if p >= 1:
        return lines
    return [reveal_text(line, stagger(p, i, len(lines), 0.7)) for i, line in enumerate(lines)]


def _hints(ctx: SplashContext, max_cols: int) -> list[Text]:
    if ctx.params.hint_mode == "off":
        return []
    lines = hint_block(ctx, max_cols=max_cols, reveal=1.0)
    return lines if block_width(lines) <= max_cols else []


@dataclass(frozen=True, slots=True)
class _Plan:
    side: bool
    icon_rows: int
    text: list[Text]  # stacked: lockup + hints, already centred; side: left-aligned column


def _wanted_rows(ctx: SplashContext, side: bool) -> int:
    base = min(26.0, max(10.0, ctx.rows * (0.6 if side else 0.42)))
    return max(_MIN_ICON_ROWS, round(base * ctx.params["scale"]))


def _plan_side(ctx: SplashContext, extent: float) -> _Plan | None:
    """Icon left, lockup + hints right. ``None`` when the pane is too narrow for it."""
    want = min(_wanted_rows(ctx, True), ctx.rows - 2)

    def icon_cols(rows: int) -> int:
        return math.ceil(rows * 2 * extent / 100)

    def fit(text_w: int, floor: int) -> int:
        rows = want
        while rows >= floor and icon_cols(rows) + _SIDE_GAP + text_w > ctx.cols:
            rows -= 1
        return rows if rows >= floor else 0

    hints = _hints(ctx, ctx.cols)
    rows = 0
    if len(hints) > 1:  # the grouped columns: keep them if the icon need not shrink much
        rows = fit(block_width(hints), max(_MIN_ICON_ROWS, round(want * 0.7)))
    if not rows:
        hints = _hint_list(ctx, ctx.rows - 5) if ctx.params.hint_mode != "off" else []
        lockup_w = max(len(TAGLINE), block_width(hints))
        rows = fit(lockup_w, _MIN_ICON_ROWS)
        if not rows:
            return None
    avail = ctx.cols - icon_cols(rows) - _SIDE_GAP
    text = _lockup(ctx, avail)
    if hints:
        text += [Text(""), *hints]
    if len(text) > ctx.rows:
        return None
    return _Plan(side=True, icon_rows=rows, text=text)


def _plan_stacked(ctx: SplashContext) -> _Plan:
    lockup = [pad_line(line, ctx.cols) for line in _lockup(ctx, ctx.cols)]
    hints = center_block(_hints(ctx, ctx.cols), ctx.cols)
    text = [*lockup, Text(""), *hints] if hints else lockup
    spare = ctx.rows - len(text) - 1
    if spare < _MIN_ICON_ROWS + 2 and len(lockup) > 1:  # drop the tagline before the icon
        text = [lockup[0], Text(""), *hints] if hints else lockup[:1]
        spare = ctx.rows - len(text) - 1
    margin = 2 if spare >= _MIN_ICON_ROWS + 2 else 0
    rows = max(3, min(_wanted_rows(ctx, False), spare - margin))
    return _Plan(side=False, icon_rows=rows, text=text)


def _plan(ctx: SplashContext, layout: str, extent: float) -> _Plan:
    side = layout == "side" or (layout == "auto" and (ctx.tier == "compact" or ctx.rows < 36))
    if side:
        plan = _plan_side(ctx, extent)
        if plan is not None:
            return plan
    return _plan_stacked(ctx)


def _choice(ctx: SplashContext, name: str, choices: tuple[str, ...]) -> str:
    return choices[int(ctx.params[name]) % len(choices)]


class LogoVariant:
    name: str = "logo"
    title: str = "logo — the chevron tile app icon with lockup and hints"
    knobs: tuple[Knob, ...] = (
        Knob("tile", 0, 0, len(TILES) - 1, 1, "tile treatment behind the chevron", TILES),
        Knob("layout", 0, 0, len(LAYOUTS) - 1, 1, "icon above or beside the hints", LAYOUTS),
        Knob("entrance", 0, 0, len(ENTRANCES) - 1, 1, "how the icon arrives", ENTRANCES),
        Knob("idle", 0, 0, len(IDLES) - 1, 1, "idle loop after the entrance", IDLES),
        Knob("leave", 0, 0, len(LEAVES) - 1, 1, "how the icon exits", LEAVES),
        Knob("weight", 1.0, 0.6, 1.4, 0.05, "chevron stroke weight multiplier"),
    )

    def __init__(self) -> None:
        self.defaults: dict[str, float] = {}

    def render(self, ctx: SplashContext) -> list[Text]:
        tile = _choice(ctx, "tile", TILES)
        leave = _choice(ctx, "leave", LEAVES)
        frame = _frame(ctx, _choice(ctx, "entrance", ENTRANCES), _choice(ctx, "idle", IDLES), leave)
        extent = (_BARE_GEOMETRY if tile == "none" else _TILE_GEOMETRY).extent
        plan = _plan(ctx, _choice(ctx, "layout", LAYOUTS), extent)

        icon_cols = plan.icon_rows * 2
        art_cols = min(ctx.cols, math.ceil(icon_cols * extent / 100))
        left = max(0, (ctx.cols - icon_cols) // 2)
        density = ctx.params["density"]
        art = _build_art(
            plan.icon_rows * 4,
            art_cols,
            tile,
            round(ctx.params["weight"], 2),
            round(4 + 8 * density),
            int(ctx.params["seed"]),
        )
        if frame.chev_mode == "dash" and not plan.side:  # room to run off to the right
            wide = min(ctx.cols - left, icon_cols * 2)
            if wide > art_cols:
                art = _widen(art, wide)
        icon = _art_lines(art, frame, ctx.palette.ink_styles, 0.06 + 0.16 * density)
        text = _reveal(plan.text, frame.text_p)
        if plan.side:
            lines = center_block(hstack(icon, text, _SIDE_GAP), ctx.cols)
            return vcenter(lines, ctx.rows, bias=0.45)
        pad = " " * left
        lines = [Text(pad).append_text(line) for line in icon]
        lines += [Text(""), *text]
        return vcenter(lines, ctx.rows, bias=0.45)


VARIANT = LogoVariant()
