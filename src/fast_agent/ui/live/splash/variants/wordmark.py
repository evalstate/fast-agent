"""``wordmark`` — the horizontal "fast-agent" wordmark set like a title page.

Editorial and calm: big Fraunces lettering in braille, an amber rule, the tagline, then the
hints, all hung off one strong left edge (the ``❯`` mark hangs in the margin). The lettering is
baked (see ``_wordmark_data``); everything static is rasterised once per size/knob key and the
per-frame work only touches lit dots.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rich.cells import cell_len
from rich.text import Text

from fast_agent.ui.live.splash.canvas import ACCENT, CAMPAIGN, INK, LINK, BrailleCanvas, DotMask
from fast_agent.ui.live.splash.core import (
    Knob,
    SplashContext,
    center_block,
    clamp01,
    ease_in_out,
    ease_out,
    ease_pop,
    hash01,
    pad_line,
    reveal_text,
    vcenter,
)
from fast_agent.ui.live.splash.hints import hint_block, hint_pairs, hint_strip
from fast_agent.ui.live.splash.variants._wordmark_data import WORDMARKS, WordmarkData

if TYPE_CHECKING:
    from collections.abc import Callable

TAGLINE = "The harness your model deserves."
CARET = "▌"

ENTRANCES = ("type", "condense", "wipe")
FILLS = ("solid", "halftone", "outline")
TONES = ("ink", "accent", "two-tone", "hyphen")
RULES = ("off", "stub", "bar", "full")
RULE_SPAN = (0.0, 0.22, 0.72, 1.0)
MARKS = ("off", "chevron")
LAYOUTS = ("left", "centre")
IDLES = ("rest", "caret", "sheen")

LETTERS = 10  # len("fast-agent")
HYPHEN = 4  # letter index of "-"
WIDTH_SHARE = 0.78  # wordmark width as a share of the pane at scale 1
CONDENSE_SPAN = 0.35  # share of the entrance a condensing dot spends in flight
WIPE_SOFT = 0.14  # width of the dithered wipe edge
CARET_BLINK_S = 0.3
CARET_REST_S = 3.6
SHEEN_PERIOD_S = 8.0
SHEEN_FIRST_S = 2.0
SHEEN_SWEEP_S = 1.6
SPARKLE_MIN_R = 4.0  # below this the atomic sparkle turns to mush
_PLAN_CACHE_MAX = 12


def _choice(ctx: SplashContext, name: str, choices: tuple[str, ...]) -> str:
    return choices[int(ctx.params.get(name)) % len(choices)]


# -- static rasterisation ---------------------------------------------------------------
def _edge_dots(mask: DotMask) -> bytearray:
    """1 where a lit dot touches an unlit 4-neighbour (or the mask border)."""
    w, h, data = mask.w, mask.h, mask.data
    edge = bytearray(w * h)
    for y in range(h):
        row = y * w
        for x in range(w):
            i = row + x
            if not data[i]:
                continue
            if (
                x == 0
                or y == 0
                or x == w - 1
                or y == h - 1
                or not (data[i - 1] and data[i + 1] and data[i - w] and data[i + w])
            ):
                edge[i] = 1
    return edge


def _filled(mask: DotMask, fill: str) -> list[tuple[int, int]]:
    """Lit ``(x, y)`` dots of the lettering for a fill style."""
    w = mask.w
    lit = [(i % w, i // w) for i, v in enumerate(mask.data) if v]
    if fill == "solid":
        return lit
    edge = _edge_dots(mask)
    if fill == "outline":
        return [(x, y) for x, y in lit if edge[y * w + x]]
    return [(x, y) for x, y in lit if edge[y * w + x] or (x + y) % 2 == 0]


def _letter_ink(letter: int, tone: str) -> int:
    if tone == "accent":
        return ACCENT
    if tone == "two-tone":
        return INK if letter <= HYPHEN else ACCENT
    if tone == "hyphen":
        return ACCENT if letter == HYPHEN else INK
    return INK


def _threshold_fn(entrance: str, w: int, h: int, seed: int) -> Callable[[int, int, int], float]:
    """Per-dot reveal threshold in [0, 1): a dot is lit once progress passes it."""
    if entrance == "type":
        return lambda _x, _y, letter: letter / LETTERS
    if entrance == "wipe":
        return lambda x, y, _l: (x / w) * (1 - WIPE_SOFT) + hash01(x, y, seed) * WIPE_SOFT
    hw, hh = w / 2, h / 2

    def condense(x: int, y: int, _letter: int) -> float:
        d = math.hypot((x - hw) / hw, (y - hh) / hh) / math.sqrt(2)
        return (0.55 * d + 0.45 * hash01(x, y, seed)) * (1 - CONDENSE_SPAN)

    return condense


@dataclass(slots=True)
class _Plan:
    """Everything static for one (size, knobs) key: geometry, sorted dots, cached rest frame."""

    data: WordmarkData
    cols: int
    rows: int
    ox: int  # wordmark origin in canvas dots
    oy: int
    hint_strip: bool
    show_tagline: bool
    show_meta: bool
    entrance: str
    # lettering dots, sorted by reveal threshold
    ths: list[float] = field(default_factory=list)
    idx: list[int] = field(default_factory=list)
    inks: list[int] = field(default_factory=list)
    drift: list[tuple[int, int, float, float]] = field(default_factory=list)  # x, y, dx, dy
    sheen_keys: list[float] = field(default_factory=list)
    sheen_idx: list[tuple[int, int]] = field(default_factory=list)  # canvas index, swapped ink
    chevron: tuple[float, float, float] | None = None  # centre x, centre y, size
    rule: tuple[int, int, int, int] | None = None  # x0, x1, y0, thickness
    sparkles: tuple[tuple[float, float, float], ...] = ()
    rest: bytearray = field(default_factory=bytearray)
    rest_lines: dict[str, list[Text]] = field(default_factory=dict)

    @property
    def w(self) -> int:
        return self.cols * 2

    @property
    def indent(self) -> int:
        return self.ox // 2

    @property
    def mark_cols(self) -> int:
        """Cells from the canvas left edge to the right edge of the lettering."""
        return (self.ox + self.data[0] + 1) // 2


def _populate_dots(plan: _Plan, fill: str, tone: str, seed: int) -> None:
    width, _xtop, _base, cuts, packed = plan.data
    mask = DotMask.from_packed(width, packed)
    th_fn = _threshold_fn(plan.entrance, mask.w, mask.h, seed)
    scatter = mask.h * 0.7
    dots: list[tuple[float, int, int, int, int]] = []
    for x, y in _filled(mask, fill):
        letter = min(LETTERS - 1, bisect_right(cuts, x))
        dots.append((th_fn(x, y, letter), x + plan.ox, y + plan.oy, _letter_ink(letter, tone), 0))
    dots.sort()
    cw = plan.w
    for th, x, y, ink, _ in dots:
        plan.ths.append(th)
        plan.idx.append(y * cw + x)
        plan.inks.append(ink)
        if plan.entrance == "condense":
            dx = (hash01(x, y, seed + 7) - 0.5) * 2 * scatter * 1.6
            dy = (hash01(x, y, seed + 13) - 0.5) * 2 * scatter
            plan.drift.append((x, y, dx, dy))
    sheen = sorted(
        (x + 0.6 * y, y * cw + x, ACCENT if ink == INK else INK) for _, x, y, ink, _ in dots
    )
    plan.sheen_keys = [k for k, _, _ in sheen]
    plan.sheen_idx = [(i, ink) for _, i, ink in sheen]


def _strip(ctx: SplashContext, max_cols: int) -> Text:
    """One-line hints that fit ``max_cols``: the shared strip, else fewer pairs (F1 stays)."""
    palette = ctx.palette
    for line in (hint_strip(palette), hint_strip(palette, sep="  ", mode="compact")):
        if cell_len(line.plain) <= max_cols:
            return line
    pairs = hint_pairs("compact")
    while True:
        line = Text()
        for i, (key, wording) in enumerate(pairs):
            line.append("  " if i else "")
            line.append(key, style=palette.key)
            line.append(f" {wording}", style=palette.label)
        if cell_len(line.plain) <= max_cols or len(pairs) <= 1:
            return line
        del pairs[-2]


def _hint_lines(ctx: SplashContext, plan_strip: bool, max_cols: int, reveal: float) -> list[Text]:
    if ctx.params.hint_mode == "off":
        return []
    if not plan_strip:
        lines = hint_block(ctx, max_cols=max_cols, reveal=reveal)
        if len(lines) != 1 or cell_len(lines[0].plain) <= max_cols:
            return lines
    return [reveal_text(_strip(ctx, max_cols), reveal)]


def _meta_text(ctx: SplashContext) -> str:
    return "  ·  ".join(part for part in (ctx.version, ctx.agent, ctx.model) if part)


def _build_plan(ctx: SplashContext) -> _Plan:
    """Pick the largest lettering that fits, then lay out mark / rule / sparkles around it."""
    params = ctx.params
    centre = _choice(ctx, "layout", LAYOUTS) == "centre"
    rule_span = RULE_SPAN[int(params.get("rule")) % len(RULE_SPAN)]
    avail = ctx.cols - 4
    target = min(avail, avail * WIDTH_SHARE * params.get("scale", 1.0))
    has_hints = params.hint_mode != "off"
    meta = _meta_text(ctx)
    gap = 2 if ctx.tier == "full" else 1

    def art_rows(data: WordmarkData) -> int:
        height = len(data[4])
        return (height + (sum(_rule_metrics(height)) if rule_span else 0) + 3) // 4

    def text_rows(strip: bool, tagline: bool, meta_line: bool) -> int:
        rows = (2 if tagline else 0) + (1 if meta_line else 0)
        if has_hints:
            hints = 1 if strip else len(hint_block(ctx, max_cols=avail, reveal=1.0))
            rows += gap + hints
        return rows

    fitting = [d for d in WORDMARKS if d[0] / 2 <= target] or [WORDMARKS[0]]
    options = [(d, s, True) for d in reversed(fitting) for s in (False, True)]
    options.append((WORDMARKS[0], True, False))
    chosen = options[-1]
    for option in options:
        data, strip, tagline = option
        if art_rows(data) + text_rows(strip, tagline, centre and bool(meta)) <= ctx.rows:
            chosen = option
            break
    data, strip, tagline = chosen
    return _layout_plan(ctx, data, strip, tagline, centre, rule_span, art_rows(data))


def _rule_metrics(height: int) -> tuple[int, int]:
    """``(gap above, thickness)`` in dots for the amber rule under lettering of ``height``."""
    return max(2, round(height * 0.07)), max(2, round(height * 0.08))


def _layout_plan(
    ctx: SplashContext,
    data: WordmarkData,
    strip: bool,
    tagline: bool,
    centre: bool,
    rule_span: float,
    rows: int,
) -> _Plan:
    width, xtop, base, _cuts, packed = data
    height = len(packed)
    xh = base - xtop
    limit = (ctx.cols - 2) * 2
    # hanging chevron in the left margin
    mark_w = 0
    if _choice(ctx, "mark", MARKS) == "chevron":
        mark_w = _even(xh * 0.6 + xh * 0.4)
        if width + mark_w * (2 if centre else 1) > limit:
            mark_w = 0
    # sparkle margin on the right (mirrored when centred so the lettering stays on axis)
    density = ctx.params.get("density", 0.5)
    spark_r = height * 0.12
    sparkles = 0 if spark_r < SPARKLE_MIN_R or density < 0.3 else 2 if density >= 0.7 else 1
    spark_w = _even(spark_r * (3.4 if sparkles == 2 else 2.2) + 3) if sparkles else 0
    left = max(mark_w, spark_w) if centre else mark_w
    if width + left + spark_w > limit:
        spark_w = 0
        left = mark_w
    cols = (left + width + spark_w + 1) // 2
    meta = _meta_text(ctx)
    mark_cols = (left + width + 1) // 2
    show_meta = bool(meta) and (centre or left // 2 + len(TAGLINE) + 5 + len(meta) <= mark_cols)
    plan = _Plan(
        data=data,
        cols=cols,
        rows=rows,
        ox=left,
        oy=0,
        hint_strip=strip,
        show_tagline=tagline,
        show_meta=show_meta and tagline,
        entrance=_choice(ctx, "entrance", ENTRANCES),
    )
    if mark_w:
        plan.chevron = (left - mark_w + xh * 0.3, xtop + xh / 2 + 0.5, float(xh))
    if rule_span:
        gap, thick = _rule_metrics(height)
        length = max(thick * 3, round(width * rule_span))
        x0 = left + ((width - length) // 2 if centre else 0)
        plan.rule = (x0, x0 + length, height + gap, thick)
    if spark_w:
        sx = left + width + spark_r + 2
        marks = [(sx, spark_r + 1, spark_r)]
        if sparkles == 2:
            marks.append((sx + spark_r * 1.5, spark_r * 3.1, spark_r * 0.55))
        plan.sparkles = tuple(marks)
    _populate_dots(
        plan, _choice(ctx, "fill", FILLS), _choice(ctx, "tone", TONES), int(ctx.params.get("seed"))
    )
    canvas = BrailleCanvas(plan.cols, plan.rows)
    _paint_extras(plan, canvas, 1.0, 1.0, 1.0)
    for i, ink in zip(plan.idx, plan.inks, strict=True):
        canvas.ink[i] = ink
    plan.rest = canvas.ink
    return plan


def _even(value: float) -> int:
    return int(math.ceil(value / 2)) * 2


# -- per-frame painting -----------------------------------------------------------------
def _paint_chevron(canvas: BrailleCanvas, cx: float, cy: float, size: float, scale: float) -> None:
    """The brand chevron (viewBox polyline 34,16 70,50 34,84; stroke 24) at ``scale``."""
    if scale <= 0.05:
        return
    s = size * scale
    pts = [(cx - 0.18 * s, cy - 0.34 * s), (cx + 0.18 * s, cy), (cx - 0.18 * s, cy + 0.34 * s)]
    canvas.polyline(pts, max(1.0, 0.12 * s), ACCENT)


def _paint_rule(canvas: BrailleCanvas, rule: tuple[int, int, int, int], grow: float) -> None:
    """Thick amber bar with softened corners, growing from its left end."""
    x0, x1, y0, thick = rule
    end = x0 + round((x1 - x0) * grow)
    if end - x0 < 2:
        return
    w, buf = canvas.w, canvas.ink
    for dy in range(thick):
        trim = 1 if thick >= 3 and dy in (0, thick - 1) else 0
        row = (y0 + dy) * w
        if row + end > len(buf):
            break
        for x in range(x0 + trim, end - trim):
            buf[row + x] = ACCENT


def _paint_sparkle(canvas: BrailleCanvas, cx: float, cy: float, r: float) -> None:
    """Atomic sparkle: four hairlines through a point, the diagonals shorter.

    Snapped to whole dots so the arms stay crisp and symmetric at any pop scale.
    """
    ix, iy, ir = round(cx), round(cy), round(r)
    if ir < 1:
        return
    canvas.line(ix - ir, iy, ix + ir, iy, LINK)
    canvas.line(ix, iy - ir, ix, iy + ir, LINK)
    d = round(ir * 0.5)
    if ir >= 3 and d >= 1:
        canvas.line(ix - d, iy - d, ix + d, iy + d, LINK)
        canvas.line(ix + d, iy - d, ix - d, iy + d, LINK)


def _paint_extras(
    plan: _Plan, canvas: BrailleCanvas, chevron: float, rule: float, sparkle: float
) -> None:
    if plan.chevron is not None:
        _paint_chevron(canvas, *plan.chevron, chevron)
    if plan.rule is not None and rule > 0:
        _paint_rule(canvas, plan.rule, rule)
    for cx, cy, r in plan.sparkles:
        _paint_sparkle(canvas, cx, cy, r * sparkle)


def _paint_letters(plan: _Plan, canvas: BrailleCanvas, q: float, *, tail: bool) -> None:
    """Light dots whose threshold is below ``q`` (or, for ``tail``, at/above ``1 - q``)."""
    buf, idx, inks = canvas.ink, plan.idx, plan.inks
    if tail:
        lo, hi = bisect_left(plan.ths, 1.0 - q), len(idx)
    else:
        lo, hi = 0, bisect_left(plan.ths, q)
    settled = hi
    if plan.drift:
        settled = bisect_left(plan.ths, q - CONDENSE_SPAN)
        _paint_drift(plan, canvas, q, settled, hi)
    for i in range(lo, settled):
        buf[idx[i]] = inks[i]


def _paint_drift(plan: _Plan, canvas: BrailleCanvas, q: float, lo: int, hi: int) -> None:
    """Condensing dots in flight: each glides from its scatter offset to its home."""
    w, h, buf = canvas.w, canvas.h, canvas.ink
    ths, inks, drift = plan.ths, plan.inks, plan.drift
    for i in range(lo, hi):
        away = (1.0 - (q - ths[i]) / CONDENSE_SPAN) ** 3
        x, y, dx, dy = drift[i]
        px, py = int(x + dx * away), int(y + dy * away)
        if 0 <= px < w and 0 <= py < h:
            buf[py * w + px] = inks[i]


def _paint_caret(plan: _Plan, canvas: BrailleCanvas, q: float) -> None:
    """Block caret just ahead of the last typed letter (x-height tall, campaign ink)."""
    _width, xtop, base, cuts, _ = plan.data
    typed = min(LETTERS, math.ceil(q * LETTERS - 1e-9))
    if typed >= LETTERS:
        return
    x0 = plan.ox + (cuts[typed - 1] + 2 if typed > 0 else 0)
    cw = max(2, round((base - xtop) * 0.3))
    w, buf = canvas.w, canvas.ink
    for y in range(plan.oy + xtop, plan.oy + base):
        row = y * w
        for x in range(x0, min(w, x0 + cw)):
            buf[row + x] = CAMPAIGN


def _paint_sheen(plan: _Plan, buf: bytearray, pos: float) -> None:
    """Swap ink along a slanted band at sweep position ``pos`` (0..1)."""
    height = len(plan.data[4])
    band = max(4.0, height * 0.32)
    lo_key, hi_key = plan.sheen_keys[0] - band, plan.sheen_keys[-1] + band
    centre = lo_key + (hi_key - lo_key) * pos
    lo = bisect_left(plan.sheen_keys, centre - band / 2)
    hi = bisect_left(plan.sheen_keys, centre + band / 2)
    for i, ink in plan.sheen_idx[lo:hi]:
        buf[i] = ink


@dataclass(frozen=True, slots=True)
class _Beat:
    """Where each element is in its own animation for this frame (all 0..1)."""

    letters: float
    tail: bool  # letters erase from the leading edge (wipe exit)
    caret: bool  # block caret travelling with the lettering
    chevron: float
    rule: float
    sparkle: float
    tagline: float
    tagline_caret: bool
    meta: float
    hints: float
    sheen: float | None

    @property
    def at_rest(self) -> bool:
        return (
            self.letters >= 1
            and self.chevron == 1
            and self.rule >= 1
            and self.sparkle == 1
            and self.sheen is None
        )


def _span(p: float, start: float, end: float) -> float:
    return clamp01((p - start) / (end - start))


def _enter_beat(p: float, entrance: str) -> _Beat:
    typed = entrance == "type"
    if typed:
        letters = _span(p, 0.08, 0.58)
        chevron = ease_pop(_span(p, 0.0, 0.2))
    elif entrance == "wipe":
        letters = ease_in_out(_span(p, 0.0, 0.62))
        chevron = ease_pop(_span(p, 0.0, 0.25))
    else:
        letters = _span(p, 0.0, 0.66)
        chevron = ease_pop(_span(p, 0.45, 0.72))
    tagline = _span(p, 0.6, 0.94)
    return _Beat(
        letters=letters,
        tail=False,
        caret=typed and letters < 1,
        chevron=chevron,
        rule=ease_out(_span(p, 0.52, 0.8)),
        sparkle=ease_pop(_span(p, 0.7, 1.0)),
        tagline=tagline,
        tagline_caret=0 < tagline,
        meta=_span(p, 0.82, 1.0),
        hints=_span(p, 0.45, 1.0),
        sheen=None,
    )


def _exit_beat(p: float, entrance: str) -> _Beat:
    text = 1.0 - _span(p, 0.0, 0.55)
    letters = 1.0 - _span(p, 0.0, 0.85)
    if entrance != "type":
        letters = 1.0 - ease_in_out(1.0 - letters)
    return _Beat(
        letters=letters,
        tail=entrance == "wipe",
        caret=entrance == "type" and 0 < letters < 1,
        chevron=1.0 - _span(p, 0.55, 0.88),
        rule=text * text,
        sparkle=1.0 - _span(p, 0.0, 0.3),
        tagline=text,
        tagline_caret=False,
        meta=text,
        hints=text,
        sheen=None,
    )


def _idle_beat(ctx: SplashContext, idle: str) -> _Beat:
    moving = ctx.params.motion and ctx.phase == "idle"
    blink = (
        moving
        and idle == "caret"
        and ctx.phase_t < CARET_REST_S
        and int(ctx.phase_t / CARET_BLINK_S) % 2 == 0
    )
    sheen: float | None = None
    if moving and idle == "sheen" and ctx.phase_t >= SHEEN_FIRST_S:
        into = (ctx.phase_t - SHEEN_FIRST_S) % SHEEN_PERIOD_S
        if into < SHEEN_SWEEP_S:
            sheen = ease_in_out(into / SHEEN_SWEEP_S)
    return _Beat(1.0, False, False, 1.0, 1.0, 1.0, 1.0, blink, 1.0, 1.0, sheen)


class WordmarkVariant:
    name: str = "wordmark"
    title: str = "wordmark — editorial title page: lettering, rule, tagline, hints"
    knobs: tuple[Knob, ...] = (
        Knob("entrance", 0, 0, len(ENTRANCES) - 1, 1, "how the lettering arrives", ENTRANCES),
        Knob("fill", 0, 0, len(FILLS) - 1, 1, "lettering fill style", FILLS),
        Knob("tone", 0, 0, len(TONES) - 1, 1, "lettering colour split", TONES),
        Knob("rule", 2, 0, len(RULES) - 1, 1, "amber rule under the wordmark", RULES),
        Knob("mark", 1, 0, len(MARKS) - 1, 1, "hanging prompt mark", MARKS),
        Knob("layout", 0, 0, len(LAYOUTS) - 1, 1, "block alignment", LAYOUTS),
        Knob("idle", 1, 0, len(IDLES) - 1, 1, "idle loop", IDLES),
    )
    defaults: dict[str, float]

    def __init__(self) -> None:
        self.defaults = {"enter_s": 1.6}
        self._plans: dict[tuple[object, ...], _Plan] = {}

    # -- plan cache ---------------------------------------------------------------------
    def _plan(self, ctx: SplashContext) -> _Plan:
        params = ctx.params
        key: tuple[object, ...] = (
            ctx.cols,
            ctx.rows,
            params.hint_mode,
            bool(ctx.version),
            len(_meta_text(ctx)),
            round(params.get("scale", 1.0), 3),
            round(params.get("density", 0.5), 2),
            int(params.get("seed")),
            *(int(params.get(k.name)) for k in self.knobs if k.name != "idle"),
        )
        plan = self._plans.get(key)
        if plan is None:
            if len(self._plans) >= _PLAN_CACHE_MAX:
                self._plans.pop(next(iter(self._plans)))
            plan = self._plans[key] = _build_plan(ctx)
        return plan

    # -- frame --------------------------------------------------------------------------
    def render(self, ctx: SplashContext) -> list[Text]:
        plan = self._plan(ctx)
        if ctx.phase == "enter":
            beat = _enter_beat(ctx.p, plan.entrance)
        elif ctx.phase == "exit":
            beat = _exit_beat(ctx.p, plan.entrance)
        else:
            beat = _idle_beat(ctx, _choice(ctx, "idle", IDLES))
        lines = self._art(plan, ctx, beat)
        text = self._text(plan, ctx, beat)
        centre = _choice(ctx, "layout", LAYOUTS) == "centre"
        if centre:
            body = [pad_line(line, ctx.cols) for line in lines + text[0]]
            body += center_block(text[1], ctx.cols)
        else:
            body = center_block(lines + text[0] + text[1], ctx.cols)
        return vcenter(body, ctx.rows, bias=0.42)

    def _art(self, plan: _Plan, ctx: SplashContext, beat: _Beat) -> list[Text]:
        palette = ctx.palette
        if beat.at_rest:
            cached = plan.rest_lines.get(palette.name)
            if cached is None:
                canvas = BrailleCanvas(plan.cols, plan.rows)
                canvas.ink = plan.rest
                cached = plan.rest_lines[palette.name] = canvas.to_lines(palette.ink_styles)
            return list(cached)
        canvas = BrailleCanvas(plan.cols, plan.rows)
        if beat.sheen is not None:
            canvas.ink = bytearray(plan.rest)
            _paint_sheen(plan, canvas.ink, beat.sheen)
        else:
            _paint_extras(plan, canvas, beat.chevron, beat.rule, beat.sparkle)
            _paint_letters(plan, canvas, beat.letters, tail=beat.tail)
            if beat.caret:
                _paint_caret(plan, canvas, beat.letters)
        return canvas.to_lines(palette.ink_styles)

    def _text(self, plan: _Plan, ctx: SplashContext, beat: _Beat) -> tuple[list[Text], list[Text]]:
        """``(title lines, hint lines)``; widths are phase-independent so nothing shifts."""
        palette = ctx.palette
        centre = _choice(ctx, "layout", LAYOUTS) == "centre"
        indent = "" if centre else " " * plan.indent
        title: list[Text] = []
        if plan.show_tagline:
            typed = int(len(TAGLINE) * clamp01(beat.tagline))
            line = Text(indent)
            line.append(TAGLINE[:typed], style=palette.ink)
            line.append(CARET if beat.tagline_caret else " ", style=palette.campaign)
            line.append(" " * (len(TAGLINE) - typed))
            meta = reveal_text(Text(_meta_text(ctx), style=palette.muted), beat.meta)
            title = [Text(""), line]
            if plan.show_meta and centre:
                title.append(meta)
            elif plan.show_meta:
                line.append(" " * (plan.mark_cols - cell_len(line.plain) - len(meta.plain)))
                line.append_text(meta)
        max_cols = ctx.cols - 2 - len(indent)
        hints = _hint_lines(ctx, plan.hint_strip, max_cols, beat.hints)
        if hints:
            gap = [Text("")] * (2 if ctx.tier == "full" else 1)
            hints = gap + [Text(indent) + h for h in hints] if indent else gap + hints
        return title, hints


VARIANT = WordmarkVariant()
