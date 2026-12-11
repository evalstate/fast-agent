"""Minimal reference variant: shows the contract end to end. Not a shipping candidate."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from fast_agent.ui.live.splash.canvas import ACCENT, BrailleCanvas
from fast_agent.ui.live.splash.core import (
    Knob,
    SplashContext,
    center_block,
    ease_out,
    hash01,
    vcenter,
)
from fast_agent.ui.live.splash.hints import hint_block, identity_line

if TYPE_CHECKING:
    from rich.text import Text


class ReferenceVariant:
    name = "reference"
    title = "reference — plain chevron, dissolve in/out"
    knobs = (Knob("weight", 0.12, 0.05, 0.25, 0.01, "stroke half-width as a fraction of size"),)
    defaults: ClassVar[dict[str, float]] = {}

    def render(self, ctx: SplashContext) -> list[Text]:
        hints = hint_block(ctx)
        art_rows = max(6, min(int(18 * ctx.params["scale"]), ctx.rows - len(hints) - 4))
        canvas = BrailleCanvas(art_rows * 2, art_rows)  # square in dot space
        size = canvas.h
        r = size * ctx.params["weight"]
        canvas.polyline(
            [(size * 0.34, size * 0.2), (size * 0.66, size * 0.5), (size * 0.34, size * 0.8)],
            r,
            ACCENT,
        )
        # Dissolve: each dot has a stable random threshold; visibility sweeps past it.
        vis = ease_out(ctx.visibility)
        seed = int(ctx.params["seed"])
        if vis < 1:
            for y in range(canvas.h):
                for x in range(canvas.w):
                    if canvas.get(x, y) and hash01(x, y, seed) > vis:
                        canvas.set(x, y, 0)
        block = canvas.to_lines(ctx.palette.ink_styles)
        lines = center_block(block, ctx.cols)
        lines += [type(block[0])("")]
        lines += center_block([identity_line(ctx)], ctx.cols)
        if hints:
            lines += [type(block[0])("")]
            lines += center_block(hints, ctx.cols)
        return vcenter(lines, ctx.rows, bias=0.45)


VARIANT = ReferenceVariant()
