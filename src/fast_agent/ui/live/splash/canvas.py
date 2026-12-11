"""Pure-Python braille dot canvas for the live splash (no Textual, no numpy).

Coordinates are in *dots*: each terminal cell is 2 dots wide and 4 dots tall, and a
terminal cell is roughly twice as tall as it is wide, so dot space is close to square.
Every dot carries an ink id (0 = empty); a cell takes the style of its dominant ink.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from rich.text import Text

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

# Ink ids. Styles are resolved through a palette so variants never hard-code colours.
EMPTY = 0
ACCENT = 1  # amber: "means fast-agent"
CAMPAIGN = 2  # orange: bursts / stickers
LINK = 3  # teal
INK = 4  # default foreground
MUTED = 5  # dim foreground
INK_COUNT = 6

_BRAILLE_BASE = 0x2800
# bit for dot (dx, dy) inside a cell
_DOT_BITS: tuple[tuple[int, int], ...] = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))

type Point = tuple[float, float]


class DotMask:
    """Immutable-ish pre-rasterised art: ``data[y * w + x]`` is an ink id."""

    __slots__ = ("data", "h", "w")

    def __init__(self, w: int, h: int, data: bytes | bytearray | None = None) -> None:
        self.w = w
        self.h = h
        self.data = bytearray(data) if data is not None else bytearray(w * h)

    @classmethod
    def from_rows(cls, rows: Sequence[str], *, ink: int = ACCENT) -> DotMask:
        """Build from strings; any non-space/non-'.' char is lit. Digits 1-5 pick an ink."""
        w = max((len(r) for r in rows), default=0)
        mask = cls(w, len(rows))
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                if ch in " .":
                    continue
                mask.data[y * w + x] = int(ch) if ch in "12345" else ink
        return mask

    @classmethod
    def from_packed(cls, w: int, rows: Sequence[str], *, ink: int = ACCENT) -> DotMask:
        """Build from ``scripts/bake_splash_glyphs.py`` output: one hex string per dot row, MSB = x 0."""
        mask = cls(w, len(rows))
        for y, row in enumerate(rows):
            bits = int(row, 16) if row else 0
            total = len(row) * 4
            for x in range(w):
                if bits >> (total - 1 - x) & 1:
                    mask.data[y * w + x] = ink
        return mask

    def get(self, x: int, y: int) -> int:
        if 0 <= x < self.w and 0 <= y < self.h:
            return self.data[y * self.w + x]
        return EMPTY

    def lit(self) -> list[tuple[int, int, int]]:
        """All lit dots as ``(x, y, ink)``."""
        w = self.w
        return [(i % w, i // w, v) for i, v in enumerate(self.data) if v]


class BrailleCanvas:
    """Mutable dot grid sized in terminal cells; renders to Rich ``Text`` lines."""

    __slots__ = ("cols", "h", "ink", "rows", "w")

    def __init__(self, cols: int, rows: int) -> None:
        self.cols = max(0, cols)
        self.rows = max(0, rows)
        self.w = self.cols * 2
        self.h = self.rows * 4
        self.ink = bytearray(self.w * self.h)

    # -- primitives -----------------------------------------------------------------
    def clear(self) -> None:
        self.ink = bytearray(self.w * self.h)

    def set(self, x: int, y: int, ink: int = ACCENT) -> None:
        if 0 <= x < self.w and 0 <= y < self.h:
            self.ink[y * self.w + x] = ink

    def get(self, x: int, y: int) -> int:
        if 0 <= x < self.w and 0 <= y < self.h:
            return self.ink[y * self.w + x]
        return EMPTY

    def fill_sdf(
        self,
        sdf: Callable[[float, float], float],
        bbox: tuple[float, float, float, float],
        ink: int = ACCENT,
        *,
        keep: Callable[[int, int], bool] | None = None,
    ) -> None:
        """Light every dot whose centre has ``sdf(x, y) <= 0`` inside ``bbox`` (x0, y0, x1, y1)."""
        x0 = max(0, math.floor(bbox[0]))
        y0 = max(0, math.floor(bbox[1]))
        x1 = min(self.w - 1, math.ceil(bbox[2]))
        y1 = min(self.h - 1, math.ceil(bbox[3]))
        w = self.w
        buf = self.ink
        for y in range(y0, y1 + 1):
            row = y * w
            for x in range(x0, x1 + 1):
                if sdf(x, y) <= 0 and (keep is None or keep(x, y)):
                    buf[row + x] = ink

    def circle(self, cx: float, cy: float, r: float, ink: int = ACCENT) -> None:
        rr = r * r
        self.fill_sdf(
            lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 - rr, (cx - r, cy - r, cx + r, cy + r), ink
        )

    def capsule(
        self, x0: float, y0: float, x1: float, y1: float, r: float, ink: int = ACCENT
    ) -> None:
        """Round-capped thick segment (the brand's capsule / soft stroke)."""
        dx, dy = x1 - x0, y1 - y0
        ll = dx * dx + dy * dy
        rr = r * r

        def sdf(x: float, y: float) -> float:
            px, py = x - x0, y - y0
            t = 0.0 if ll == 0 else max(0.0, min(1.0, (px * dx + py * dy) / ll))
            ex, ey = px - t * dx, py - t * dy
            return ex * ex + ey * ey - rr

        self.fill_sdf(
            sdf, (min(x0, x1) - r, min(y0, y1) - r, max(x0, x1) + r, max(y0, y1) + r), ink
        )

    def polyline(self, points: Sequence[Point], r: float, ink: int = ACCENT) -> None:
        """Round-joined, round-capped stroke of half-width ``r`` through ``points``."""
        for (ax, ay), (bx, by) in zip(points, points[1:], strict=False):
            self.capsule(ax, ay, bx, by, r, ink)

    def line(self, x0: float, y0: float, x1: float, y1: float, ink: int = ACCENT) -> None:
        """1-dot hairline."""
        steps = int(max(abs(x1 - x0), abs(y1 - y0))) or 1
        for i in range(steps + 1):
            t = i / steps
            self.set(round(x0 + (x1 - x0) * t), round(y0 + (y1 - y0) * t), ink)

    def polygon(self, points: Sequence[Point], ink: int = ACCENT) -> None:
        """Even-odd scanline fill."""
        if len(points) < 3:
            return
        ys = [p[1] for p in points]
        n = len(points)
        for y in range(max(0, math.floor(min(ys))), min(self.h - 1, math.ceil(max(ys))) + 1):
            xs: list[float] = []
            for i in range(n):
                (ax, ay), (bx, by) = points[i], points[(i + 1) % n]
                if (ay <= y < by) or (by <= y < ay):
                    xs.append(ax + (y - ay) / (by - ay) * (bx - ax))
            xs.sort()
            for xa, xb in zip(xs[0::2], xs[1::2], strict=False):
                for x in range(max(0, math.ceil(xa)), min(self.w - 1, math.floor(xb)) + 1):
                    self.ink[y * self.w + x] = ink

    def blit(
        self,
        mask: DotMask,
        ox: int,
        oy: int,
        *,
        ink: int | None = None,
        keep: Callable[[int, int], bool] | None = None,
    ) -> None:
        """Stamp ``mask`` at dot offset; ``keep(mx, my)`` (mask coords) gates each lit dot."""
        mw, w, h = mask.w, self.w, self.h
        data, buf = mask.data, self.ink
        for my in range(mask.h):
            y = oy + my
            if y < 0 or y >= h:
                continue
            src = my * mw
            dst = y * w + ox
            for mx in range(mw):
                v = data[src + mx]
                if not v:
                    continue
                x = ox + mx
                if x < 0 or x >= w or (keep is not None and not keep(mx, my)):
                    continue
                buf[dst + mx] = v if ink is None else ink

    # -- output ---------------------------------------------------------------------
    def to_lines(self, styles: Sequence[str]) -> list[Text]:
        """Render to ``rows`` Rich Text lines; ``styles[ink]`` is a Rich style string."""
        w, buf = self.w, self.ink
        lines: list[Text] = []
        counts = [0] * INK_COUNT
        for row in range(self.rows):
            y0 = row * 4
            if not any(buf[y0 * w : (y0 + 4) * w]):
                lines.append(Text(" " * self.cols))
                continue
            text = Text()
            run: list[str] = []
            run_ink = EMPTY
            for col in range(self.cols):
                x0 = col * 2
                bits = 0
                for i in range(INK_COUNT):
                    counts[i] = 0
                for dy in range(4):
                    base = (y0 + dy) * w + x0
                    a, b = buf[base], buf[base + 1]
                    if a:
                        bits |= _DOT_BITS[dy][0]
                        counts[a] += 1
                    if b:
                        bits |= _DOT_BITS[dy][1]
                        counts[b] += 1
                if bits:
                    ink = max(range(1, INK_COUNT), key=counts.__getitem__)
                    ch = chr(_BRAILLE_BASE + bits)
                else:
                    ink = run_ink  # keep runs long across gaps
                    ch = " "
                if ink != run_ink and run:
                    text.append("".join(run), style=styles[run_ink] if run_ink else "")
                    run = []
                run_ink = ink
                run.append(ch)
            if run:
                text.append("".join(run), style=styles[run_ink] if run_ink else "")
            lines.append(text)
        return lines


def render_mask(mask: DotMask, styles: Sequence[str]) -> list[Text]:
    """Convenience: render a mask tightly as braille lines."""
    canvas = BrailleCanvas((mask.w + 1) // 2, (mask.h + 3) // 4)
    canvas.blit(mask, 0, 0)
    return canvas.to_lines(styles)
