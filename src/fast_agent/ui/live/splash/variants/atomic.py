"""atomic — the capsule burst in a field of atomic sparkles (the brand's "mark universe").

Everything is composed from small cached braille *sprites* (hero mark, sparkles, baked
lettering) stamped into a sparse per-row cell map, so a frame costs time proportional to the
lit cells rather than the pane area. Sparkles sit on a seeded, non-overlapping placement that
avoids the lockup and the hint block, so text and art never share a cell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rich.cells import cell_len
from rich.text import Span, Text

from fast_agent.ui.live.splash.canvas import (
    ACCENT,
    CAMPAIGN,
    INK,
    LINK,
    MUTED,
    BrailleCanvas,
    DotMask,
)
from fast_agent.ui.live.splash.core import (
    Knob,
    SplashContext,
    clamp01,
    ease_in,
    ease_in_out,
    ease_out,
    ease_pop,
    hash01,
    reveal_text,
    stagger,
)
from fast_agent.ui.live.splash.hints import hint_block, identity_line
from fast_agent.ui.live.splash.variants._atomic_data import WORDMARKS

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

# A sprite is a tuple of (d_col, d_row, braille_bits, ink) relative to its anchor cell.
type Sprite = tuple[tuple[int, int, int, int], ...]
type Rect = tuple[int, int, int, int]  # col0, row0, col1, row1 (exclusive)
type Grid = list[dict[int, tuple[int, int]]]

_BITS: tuple[tuple[int, int], ...] = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))
_BRAILLE = 0x2800

LAYOUTS = ("asymmetric", "centred")
MARKS = ("burst", "star", "sparkle")
SPARKLES = ("atomic", "dots", "none")
LETTERING = ("wordmark", "text")
IDLES = ("off", "twinkle", "ratchet", "both")

TAGLINE = "The harness your model deserves."
REST_TILT = -8.0  # the brand tilt
ENTER_SWING = -18.0  # the mark swings in from -26 degrees
RATCHET_S = 0.64
TWINKLE_SLOT_S = 2.6
# Parts that pop out one after another, and the rotation that lands each mark on itself.
_MARK_PARTS = {"burst": 5, "star": 1, "sparkle": 8}
_MARK_STEP = {"burst": 72.0, "star": 72.0, "sparkle": 90.0}
_STAR_POINTS: tuple[tuple[float, float], ...] = (
    (0.0, -41.0), (14.1, -17.4), (40.0, -11.6), (22.8, 7.4), (25.9, 33.6),
    (0.0, 24.0), (-25.9, 33.6), (-22.8, 7.4), (-40.0, -11.6), (-14.1, -17.4),
)  # fmt: skip
_CACHE_CAP = 384


# -- sprites ----------------------------------------------------------------------------
def _sprite(canvas: BrailleCanvas, anchor_col: int = 0, anchor_row: int = 0) -> Sprite:
    """Collapse a small canvas into its lit cells."""
    w = canvas.w
    cells: dict[tuple[int, int], tuple[int, int]] = {}
    for i, ink in enumerate(canvas.ink):
        if not ink:
            continue
        x, y = i % w, i // w
        key = ((x >> 1) - anchor_col, (y >> 2) - anchor_row)
        bits = cells[key][0] if key in cells else 0
        cells[key] = (bits | _BITS[y & 3][x & 1], ink)
    return tuple((c, r, bits, ink) for (c, r), (bits, ink) in cells.items())


def _cached[K, V](cache: dict[K, V], key: K, build: Callable[[], V]) -> V:
    hit = cache.get(key)
    if hit is None:
        if len(cache) >= _CACHE_CAP:
            cache.clear()
        hit = cache[key] = build()
    return hit


def _draw_hero(mark: str, rows: int, angle: float, ext: Sequence[float]) -> Sprite:
    """Rasterise the hero mark in a ``rows``-tall square, rotated ``angle`` degrees clockwise."""
    canvas = BrailleCanvas(rows * 2, rows)
    size = rows * 4
    mid = (size - 1) / 2
    k = size / 100
    if mark == "star":
        _draw_soft_star(canvas, mid, k * ext[0], angle)
    elif mark == "sparkle":
        _draw_big_sparkle(canvas, mid, k, angle, ext)
    else:
        _draw_burst(canvas, mid, k, angle, ext)
    return _sprite(canvas)


def _draw_burst(
    canvas: BrailleCanvas, mid: float, k: float, angle: float, ext: Sequence[float]
) -> None:
    """Five round capsules at 72 degree steps (burst.svg); ``ext`` extends each from the hub."""
    for i, e in enumerate(ext):
        if e <= 0.02:
            continue
        a = math.radians(angle + 72 * i)
        ux, uy = math.sin(a), -math.cos(a)
        grow = min(1.0, e * 2.5)
        inner = 8 * k * grow
        outer = max(inner, (8 + 28 * e) * k)
        canvas.capsule(
            mid + ux * inner,
            mid + uy * inner,
            mid + ux * outer,
            mid + uy * outer,
            11 * k * grow,
            ACCENT,
        )


def _draw_soft_star(canvas: BrailleCanvas, mid: float, k: float, angle: float) -> None:
    """Round-cornered five-point star (star.svg)."""
    if k <= 0.01:
        return
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    pts = [(mid + (x * ca - y * sa) * k, mid + (x * sa + y * ca) * k) for x, y in _STAR_POINTS]
    canvas.polygon(pts, ACCENT)
    canvas.polyline([*pts, pts[0]], 6 * k, ACCENT)


def _draw_big_sparkle(
    canvas: BrailleCanvas, mid: float, k: float, angle: float, ext: Sequence[float]
) -> None:
    """Eight rays with dot terminals (sparkle.svg), heavy enough to read as the hero."""
    for i, e in enumerate(ext):
        if e <= 0.02:
            continue
        a = math.radians(angle + 45 * i)
        ux, uy = math.sin(a), -math.cos(a)
        diagonal = i % 2 == 1
        reach = (30.0 if diagonal else 44.0) * k * e
        ex, ey = mid + ux * reach, mid + uy * reach
        canvas.capsule(mid, mid, ex, ey, max(0.9, 2.2 * k), ACCENT)
        canvas.circle(ex, ey, max(1.2, (4.2 if diagonal else 5.4) * k * min(1.0, e)), ACCENT)


def _draw_star_sprite(radius: int, level: int, ink: int) -> Sprite:
    """A background sparkle of full size ``radius`` dots, grown to ``level`` dots of ray.

    ``radius`` 0 is a plain starfield dot, which blossoms into a small plus when it twinkles.
    """
    reach = max(radius, level) + 2
    anchor_col, anchor_row = reach // 2 + 1, reach // 4 + 1
    canvas = BrailleCanvas(anchor_col * 2 + 1, anchor_row * 2 + 1)
    cx, cy = anchor_col * 2, anchor_row * 4 + 1
    canvas.set(cx, cy, ink)
    if level > 0:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            canvas.line(cx, cy, cx + dx * level, cy + dy * level, ink)
            if radius >= 8 and level >= radius - 2:
                canvas.circle(cx + dx * level, cy + dy * level, 1, ink)
        diag = round(level * 0.5) if radius >= 4 else 0
        if diag:
            for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                canvas.line(cx, cy, cx + dx * diag, cy + dy * diag, ink)
    return _sprite(canvas, anchor_col, anchor_row)


@dataclass(frozen=True, slots=True)
class _Lettering:
    """Baked wordmark: cells for the settled frame plus per-dot wipe thresholds."""

    cols: int
    rows: int
    sprite: Sprite
    dots: tuple[tuple[float, int, int, int], ...]  # (threshold, d_col, d_row, bit)

    def partial(self, reveal: float) -> Sprite:
        cells: dict[tuple[int, int], int] = {}
        for threshold, col, row, bit in self.dots:
            if threshold < reveal:
                cells[(col, row)] = cells.get((col, row), 0) | bit
        return tuple((c, r, bits, INK) for (c, r), bits in cells.items())


def _build_lettering(width: int, packed: Sequence[str]) -> _Lettering:
    mask = DotMask.from_packed(width, packed, ink=INK)
    cols, rows = (mask.w + 1) // 2, (mask.h + 3) // 4
    canvas = BrailleCanvas(cols, rows)
    canvas.blit(mask, 0, 0)
    dots = tuple(
        (0.88 * x / mask.w + 0.12 * hash01(x, y, 7), x >> 1, y >> 2, _BITS[y & 3][x & 1])
        for x, y, _ink in mask.lit()
    )
    return _Lettering(cols, rows, _sprite(canvas), dots)


# -- layout -----------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _Star:
    col: int
    row: int
    radius: int  # 0 = single dot
    ink: int
    order: float  # 0..1 position in the twinkle-on sequence
    jitter: float  # 0..1 exit stagger


@dataclass(frozen=True, slots=True)
class _TextItem:
    col: int
    row: int
    text: Text
    start: float  # entrance progress at which the typewriter reveal begins
    span: float


@dataclass(frozen=True, slots=True)
class _Plan:
    hero_col: int
    hero_row: int
    hero_rows: int
    word: tuple[int, int, int] | None  # (WORDMARKS index, col, row)
    texts: tuple[_TextItem, ...]
    stars: tuple[_Star, ...]


@dataclass(frozen=True, slots=True)
class _Pose:
    """How far every element is 'on' this frame; shared by enter, idle and exit."""

    enter: float  # 0..1 entrance progress (frozen at its value when an exit starts)
    idle_t: float  # seconds of idle elapsed
    leave: float  # 0..1 exit progress


def _fit(text: Text, cols: int) -> Text:
    if cell_len(text.plain) > cols:
        text = text.copy()
        text.truncate(max(0, cols))
    return text


def _meta_line(ctx: SplashContext) -> Text | None:
    parts = [part for part in (ctx.version, ctx.agent, ctx.model) if part]
    if not parts:
        return None
    line = Text()
    for i, part in enumerate(parts):
        if i:
            line.append("  ·  ", style=ctx.palette.muted)
        line.append(part, style=ctx.palette.muted)
    return line


def _name_lines(ctx: SplashContext, *, tagline: bool, lettered: bool) -> list[Text]:
    """Text under (or instead of) the baked lettering."""
    lines: list[Text] = []
    if not lettered:
        lines.append(identity_line(ctx))
    if tagline:
        lines.append(Text(TAGLINE, style=ctx.palette.ink))
    if lettered and (meta := _meta_line(ctx)) is not None:
        lines.append(meta)
    return lines


def _desired_hero_rows(ctx: SplashContext, hint_rows: int) -> int:
    """Hero height in cells: 18 at the 116x50 design size, tracking the pane either way."""
    auto = max(0.5, min(1.4, ctx.cols / 116, (ctx.rows - hint_rows - 4) / 32))
    return max(5, round(18 * ctx.params["scale"] * auto))


def _lettering_options(ctx: SplashContext, hero_rows: int) -> list[int]:
    """Wordmark indices worth trying (largest first) for a hero of ``hero_rows``."""
    if LETTERING[int(ctx.params["lettering"]) % len(LETTERING)] != "wordmark":
        return []
    limit = max(4, round(hero_rows * 0.45))
    return [i for i in range(len(WORDMARKS)) if _lettering(i).rows <= limit]


class _PlanBuilder:
    """Places the lockup, the hints and then the sparkle field around them."""

    def __init__(self, ctx: SplashContext) -> None:
        self.ctx = ctx
        self.cols, self.rows = ctx.cols, ctx.rows
        self.hints = [
            _fit(line, ctx.cols) for line in hint_block(ctx, max_cols=ctx.cols - 2, reveal=1.0)
        ]
        self.hint_w = max((cell_len(line.plain) for line in self.hints), default=0)
        self.texts: list[_TextItem] = []
        self.reserved: list[Rect] = []

    def build(self) -> _Plan:
        centred = LAYOUTS[int(self.ctx.params["layout"]) % len(LAYOUTS)] == "centred"
        hero, word = self._centred() if centred else self._asymmetric()
        stars = self._scatter()
        return _Plan(hero[0], hero[1], hero[2], word, tuple(self.texts), stars)

    # lockup: mark left, name right; hints hang lower-right of it
    def _asymmetric(self) -> tuple[tuple[int, int, int], tuple[int, int, int] | None]:
        hint_h = len(self.hints)
        gap_v = 0 if not hint_h else 3 if self.ctx.tier == "full" else 2
        want = max(4, min(_desired_hero_rows(self.ctx, hint_h), self.rows - hint_h - gap_v - 2))
        gap = 3 if self.cols >= 100 else 2
        hero_rows, index = want, -1
        for rows in range(want, max(4, want - 3) - 1, -1):
            fits = [
                i for i in _lettering_options(self.ctx, rows)
                if rows * 2 + gap + _lettering(i).cols <= self.cols - 2
            ]  # fmt: skip
            if fits:
                hero_rows, index = rows, fits[0]
                break
        word_cols = _lettering(index).cols if index >= 0 else 0
        word_rows = _lettering(index).rows if index >= 0 else 0
        side_room = self.cols - hero_rows * 2 - gap - 1
        tagline = hero_rows >= word_rows + 3 and side_room >= len(TAGLINE)
        lines = [
            _fit(line, side_room)
            for line in _name_lines(self.ctx, tagline=tagline, lettered=index >= 0)
        ]
        side_w = max([word_cols, *(cell_len(line.plain) for line in lines)])
        side_h = word_rows + (1 if word_rows and lines else 0) + len(lines)
        lock_w = hero_rows * 2 + gap + side_w
        total_h = hero_rows + gap_v + hint_h
        top = max(0, round((self.rows - total_h) * 0.4))
        left = max(1, round((self.cols - max(lock_w, self.hint_w)) * 0.3))
        side_col = left + hero_rows * 2 + gap
        side_row = top + max(0, (hero_rows - side_h + 1) // 2)
        word = (index, side_col, side_row) if index >= 0 else None
        self._add_lines(lines, side_col, side_row + side_h - len(lines), 0.4)
        self._reserve(left, top, hero_rows * 2, hero_rows, 2, 1)
        self._reserve(side_col, side_row, side_w, side_h, 2, 1)
        self._add_hints(max(0, min(left + 1, self.cols - self.hint_w)), top + hero_rows + gap_v)
        return (left, top, hero_rows), word

    # stacked: mark, name, tagline, hints on one axis
    def _centred(self) -> tuple[tuple[int, int, int], tuple[int, int, int] | None]:
        hint_h = len(self.hints)
        gap_v = 2 if hint_h else 0
        want = _desired_hero_rows(self.ctx, hint_h)
        room = self.rows - hint_h - gap_v - 1
        hero_rows, index, tagline = 4, -1, False
        for with_tag, with_word in ((True, True), (False, True), (True, False), (False, False)):
            found = self._stack_fit(want, room, with_tag=with_tag, with_word=with_word)
            if found is not None:
                hero_rows, index, tagline = found[0], found[1], with_tag
                break
        lines = [
            _fit(line, self.cols - 2)
            for line in _name_lines(self.ctx, tagline=tagline, lettered=index >= 0)
        ]
        word_rows = _lettering(index).rows if index >= 0 else 0
        name_h = (word_rows + 1 if word_rows else 1) + len(lines)
        total_h = hero_rows + name_h + gap_v + hint_h
        top = max(0, round((self.rows - total_h) * 0.42))
        left = (self.cols - hero_rows * 2) // 2
        row = top + hero_rows + 1
        word = None
        self._reserve(left, top, hero_rows * 2, hero_rows, 2, 1)
        if index >= 0:
            word_cols = _lettering(index).cols
            word = (index, (self.cols - word_cols) // 2, top + hero_rows)
            self._reserve(word[1], word[2], word_cols, word_rows, 2, 1)
            row = top + hero_rows + word_rows + 1
        for i, line in enumerate(lines):
            self._add_lines([line], (self.cols - cell_len(line.plain)) // 2, row + i, 0.4 + 0.1 * i)
        self._add_hints((self.cols - self.hint_w) // 2, top + hero_rows + name_h + gap_v)
        return (left, top, hero_rows), word

    def _stack_fit(
        self, want: int, room: int, *, with_tag: bool, with_word: bool
    ) -> tuple[int, int] | None:
        """Largest hero (and lettering) that stacks into ``room`` rows, or None."""
        extra = (1 if with_tag else 0) + 1  # tagline + meta/identity line
        floor = max(5, round(want * 0.6)) if with_word else 4
        for rows in range(want, floor - 1, -1):
            if not with_word:
                if rows + 1 + extra <= room:
                    return rows, -1
                continue
            for i in _lettering_options(self.ctx, rows + 4):
                mark = _lettering(i)
                if mark.cols <= self.cols - 2 and rows + mark.rows + 1 + extra <= room:
                    return rows, i
        return None

    def _add_lines(self, lines: Sequence[Text], col: int, row: int, start: float) -> None:
        for i, line in enumerate(lines):
            self.texts.append(_TextItem(col, row + i, line, start + 0.12 * i, 0.35))
            self._reserve(col, row + i, cell_len(line.plain), 1, 2, 0)

    def _add_hints(self, col: int, row: int) -> None:
        count = len(self.hints)
        for i, line in enumerate(self.hints):
            start = 0.5 + 0.3 * (i / max(1, count - 1) if count > 1 else 0.0)
            self.texts.append(_TextItem(col, row + i, line, start, 0.2))
        if count:
            self._reserve(col, row, self.hint_w, count, 4, 2)

    def _reserve(self, col: int, row: int, w: int, h: int, pad_c: int, pad_r: int) -> None:
        self.reserved.append((col - pad_c, row - pad_r, col + w + pad_c, row + h + pad_r))

    # -- sparkle field ------------------------------------------------------------------
    def _radii(self) -> list[int]:
        """Sizes for the field, largest first: a few statement sparkles, many small ones."""
        params = self.ctx.params
        style = SPARKLES[int(params["sparkles"]) % len(SPARKLES)]
        density = params["density"]
        area = self.cols * self.rows
        if style == "none" or density <= 0:
            return []
        if style == "dots":
            return [0] * round(density * area / 55)
        count = round(density * area / 210)
        big = (12, 9, 9) if self.ctx.tier == "full" else (6,)
        ladder = [*big[: max(1, count // 8)], *([6] * (count // 6)), *([4] * (count // 4))]
        ladder += [2] * max(0, count - len(ladder))
        return ladder[:count] + [0] * round(count * 0.6)

    def _scatter(self) -> tuple[_Star, ...]:
        seed = int(self.ctx.params["seed"])
        placed: list[_Star] = []
        boxes: list[Rect] = list(self.reserved)
        for n, radius in enumerate(self._radii()):
            half_c, half_r = _star_extent(radius)
            if self.cols <= 2 * half_c + 2 or self.rows <= 2 * half_r + 2:
                continue
            best: tuple[float, int, int] | None = None
            for attempt in range(12):
                col = half_c + int(hash01(n, attempt * 2, seed) * (self.cols - 2 * half_c))
                row = half_r + int(hash01(n, attempt * 2 + 1, seed + 17) * (self.rows - 2 * half_r))
                box = (col - half_c - 1, row - half_r, col + half_c + 2, row + half_r + 1)
                if any(_overlap(box, other) for other in boxes):
                    continue
                score = min(
                    ((s.col - col) ** 2 + (2 * (s.row - row)) ** 2 for s in placed), default=0.0
                )
                if best is None or score > best[0]:
                    best = (score, col, row)
            if best is None:
                continue
            _, col, row = best
            ink = _star_ink(radius, hash01(col, row, seed + 3))
            placed.append(
                _Star(col, row, radius, ink, hash01(row, col, seed + 5), hash01(col, n, seed + 9))
            )
            boxes.append((col - half_c - 1, row - half_r, col + half_c + 2, row + half_r + 1))
        return tuple(placed)


def _star_extent(radius: int) -> tuple[int, int]:
    """Half-size in cells (cols, rows) of a sparkle sprite, terminals included."""
    if radius == 0:
        return 0, 0
    terminal = 1 if radius >= 8 else 0
    return (radius + terminal + 2) // 2, (radius + terminal + 2) // 4


def _overlap(a: Rect, b: Rect) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _star_ink(radius: int, roll: float) -> int:
    if radius >= 9:
        return LINK if roll < 0.6 else CAMPAIGN
    if radius >= 4:
        return LINK if roll < 0.45 else CAMPAIGN if roll < 0.65 else MUTED
    if radius >= 2:
        return MUTED if roll < 0.6 else LINK
    return MUTED if roll < 0.7 else INK if roll < 0.85 else LINK


_LETTERING_CACHE: dict[int, _Lettering] = {}


def _lettering(index: int) -> _Lettering:
    return _cached(_LETTERING_CACHE, index, lambda: _build_lettering(*WORDMARKS[index]))


# -- composition ------------------------------------------------------------------------
def _stamp(grid: Grid, cols: int, sprite: Sprite, col: int, row: int) -> None:
    height = len(grid)
    for d_col, d_row, bits, ink in sprite:
        r = row + d_row
        c = col + d_col
        if 0 <= r < height and 0 <= c < cols:
            cells = grid[r]
            old = cells.get(c)
            cells[c] = (bits | old[0], ink) if old else (bits, ink)


def _row_text(cells: dict[int, tuple[int, int]], styles: Sequence[str]) -> Text:
    """One braille line from a sparse ``col -> (bits, ink)`` map."""
    if not cells:
        return Text("")
    chars: list[str] = []
    spans: list[Span] = []
    pos = 0
    run_start, run_ink = 0, 0
    for col in sorted(cells):
        bits, ink = cells[col]
        if col > pos or ink != run_ink:
            if run_ink and styles[run_ink]:
                spans.append(Span(run_start, pos, styles[run_ink]))
            run_start, run_ink = col, ink
        if col > pos:
            chars.append(" " * (col - pos))
        chars.append(chr(_BRAILLE + bits))
        pos = col + 1
    if run_ink and styles[run_ink]:
        spans.append(Span(run_start, pos, styles[run_ink]))
    return Text("".join(chars), spans=spans)


def _overlay(line: Text, col: int, item: Text, cols: int) -> Text:
    """Lay ``item`` over ``line`` starting at ``col`` (both single-cell glyph runs)."""
    width = min(len(item.plain), cols - col)
    if width <= 0:
        return line
    if len(line.plain) < col + width:
        line = line.copy()
        line.append(" " * (col + width - len(line.plain)))
    out = line[:col]
    out.append_text(item[:width] if width < len(item.plain) else item)
    out.append_text(line[col + width :])
    return out


class AtomicVariant:
    name: str = "atomic"
    title: str = "atomic — ratcheting capsule burst in a twinkling sparkle field"
    knobs: tuple[Knob, ...] = (
        Knob(
            "layout", 0, 0, len(LAYOUTS) - 1, 1, "print-ad lockup or stacked on one axis", LAYOUTS
        ),
        Knob("mark", 0, 0, len(MARKS) - 1, 1, "hero mark", MARKS),
        Knob("sparkles", 0, 0, len(SPARKLES) - 1, 1, "ambient field style", SPARKLES),
        Knob(
            "lettering", 0, 0, len(LETTERING) - 1, 1, "baked Fraunces name or plain text", LETTERING
        ),
        Knob("idle", 3, 0, len(IDLES) - 1, 1, "idle loop", IDLES),
        Knob("ratchet_s", 5.0, 1.5, 20.0, 0.5, "pause between 72° ratchets (seconds)"),
    )

    def __init__(self) -> None:
        self.defaults: dict[str, float] = {}
        self._plans: dict[tuple[object, ...], _Plan] = {}
        self._heroes: dict[tuple[object, ...], Sprite] = {}
        self._stars: dict[tuple[int, int, int], Sprite] = {}

    # -- public -------------------------------------------------------------------------
    def render(self, ctx: SplashContext) -> list[Text]:
        if ctx.cols < 8 or ctx.rows < 4:
            return []
        plan = self._plan(ctx)
        pose = _pose(ctx)
        grid: Grid = [{} for _ in range(ctx.rows)]
        self._stamp_stars(grid, ctx, plan, pose)
        self._stamp_hero(grid, ctx, plan, pose)
        _stamp_word(grid, ctx, plan, pose)
        styles = ctx.palette.ink_styles
        lines = [_row_text(cells, styles) for cells in grid]
        for item in plan.texts:
            shown = clamp01((pose.enter - item.start) / item.span) if pose.enter < 1 else 1.0
            shown = min(shown, 1 - clamp01(pose.leave / 0.7))
            if shown > 0 and 0 <= item.row < ctx.rows:
                text = item.text if shown >= 1 else reveal_text(item.text, shown)
                lines[item.row] = _overlay(lines[item.row], item.col, text, ctx.cols)
        return lines

    # -- pieces -------------------------------------------------------------------------
    def _plan(self, ctx: SplashContext) -> _Plan:
        params = ctx.params
        key = (
            ctx.cols, ctx.rows, ctx.tier, ctx.version, ctx.agent, ctx.model,
            *(params.get(name) for name in ("palette", "scale", "density", "hints", "seed")),
            *(params.get(name) for name in ("layout", "sparkles", "lettering")),
        )  # fmt: skip
        return _cached(self._plans, key, lambda: _PlanBuilder(ctx).build())

    def _stamp_hero(self, grid: Grid, ctx: SplashContext, plan: _Plan, pose: _Pose) -> None:
        mark = MARKS[int(ctx.params["mark"]) % len(MARKS)]
        parts = _MARK_PARTS[mark]
        grow = clamp01(pose.enter / 0.62)
        shrink = clamp01(pose.leave / 0.8)
        ext = tuple(
            round(
                ease_pop(stagger(grow, i, parts, 0.55))
                * (1 - ease_in(stagger(shrink, i, parts, 0.5))),
                2,
            )
            for i in range(parts)
        )
        if not any(ext):
            return
        swing = ENTER_SWING * (1 - ease_out(pose.enter / 0.7))
        turn = _ratchet(ctx, pose.idle_t) * _MARK_STEP[mark]
        angle = round((REST_TILT + swing + turn) * 2) / 2
        if all(e == 1.0 for e in ext):  # settled: fold onto the mark's symmetry for cache hits
            angle = (angle - REST_TILT) % _MARK_STEP[mark] + REST_TILT
        key = (mark, plan.hero_rows, angle, ext)
        sprite = _cached(self._heroes, key, lambda: _draw_hero(mark, plan.hero_rows, angle, ext))
        _stamp(grid, ctx.cols, sprite, plan.hero_col, plan.hero_row)

    def _stamp_stars(self, grid: Grid, ctx: SplashContext, plan: _Plan, pose: _Pose) -> None:
        stars = plan.stars
        if not stars:
            return
        dips = _twinkles(ctx, pose.idle_t, len(stars))
        for i, star in enumerate(stars):
            level = _star_level(star, pose, dips.get(i, 0.0))
            if level < 0:
                continue
            key = (star.radius, level, star.ink)
            sprite = self._stars.get(key)
            if sprite is None:
                sprite = _cached(
                    self._stars,
                    key,
                    lambda s=star, lv=level: _draw_star_sprite(s.radius, lv, s.ink),
                )
            _stamp(grid, ctx.cols, sprite, star.col, star.row)


def _pose(ctx: SplashContext) -> _Pose:
    if ctx.phase == "enter":
        return _Pose(ctx.p, 0.0, 0.0)
    if ctx.phase != "exit":
        return _Pose(1.0, ctx.phase_t, 0.0)
    enter_len = ctx.params["enter_s"] * ctx.params["speed"]
    before = ctx.t - ctx.phase_t  # splash clock when the exit was requested
    if before < enter_len:
        return _Pose(clamp01(before / enter_len), 0.0, ctx.p)
    return _Pose(1.0, before - enter_len, ctx.p)


def _idle_mode(ctx: SplashContext) -> str:
    return IDLES[int(ctx.params["idle"]) % len(IDLES)]


def _ratchet(ctx: SplashContext, idle_t: float) -> float:
    """Fraction (0..1) of one ratchet step: pause, then a quick eased turn."""
    if _idle_mode(ctx) not in ("ratchet", "both") or idle_t <= 0:
        return 0.0
    pause = ctx.params["ratchet_s"]
    into = idle_t % (pause + RATCHET_S) - pause
    return ease_in_out(into / RATCHET_S) if into > 0 else 0.0


def _twinkles(ctx: SplashContext, idle_t: float, count: int) -> dict[int, float]:
    """Star index -> dip (0..1). Two offset tracks, so one or two stars move at a time."""
    if _idle_mode(ctx) not in ("twinkle", "both") or idle_t <= 0:
        return {}
    seed = int(ctx.params["seed"])
    dips: dict[int, float] = {}
    for track in range(2):
        clock = idle_t / TWINKLE_SLOT_S - track * 0.5
        if clock < 0:
            continue
        slot = int(clock)
        local = clamp01((clock - slot - 0.08) / 0.84)
        dip = math.sin(math.pi * local) ** 2
        index = int(hash01(slot, track, seed + 31) * count)
        dips[index] = max(dip, dips.get(index, 0.0))
    return dips


def _star_level(star: _Star, pose: _Pose, dip: float) -> int:
    """Ray length in dots for this frame, or -1 when the star is not shown at all."""
    on = 1.0
    if pose.enter < 1:
        on = clamp01((pose.enter - 0.3 - 0.45 * star.order) / 0.22)
    if pose.leave > 0:
        on *= 1 - clamp01((pose.leave - 0.35 * star.jitter) / 0.4)
    if on <= 0:
        return -1
    if star.radius == 0:
        return round(2 * dip) if on >= 1 else 0
    return round(star.radius * ease_out(on) * (1 - dip))


def _stamp_word(grid: Grid, ctx: SplashContext, plan: _Plan, pose: _Pose) -> None:
    if plan.word is None:
        return
    index, col, row = plan.word
    mark = _lettering(index)
    reveal = min(
        clamp01((pose.enter - 0.2) / 0.45) if pose.enter < 1 else 1.0, 1 - clamp01(pose.leave / 0.7)
    )
    if reveal <= 0:
        return
    _stamp(
        grid,
        ctx.cols,
        mark.sprite if reveal >= 1 else mark.partial(ease_in_out(reveal) * 1.001),
        col,
        row,
    )


VARIANT = AtomicVariant()
