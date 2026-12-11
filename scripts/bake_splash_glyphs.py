"""Dev-only: rasterise brand lettering (Fraunces 900, SOFT 100) into packed dot masks.

The live splash must not need fonts at runtime, so lettering is baked into Python data:

    curl -sL -o /tmp/splashfonts/Fraunces.ttf \\
      "https://github.com/google/fonts/raw/main/ofl/fraunces/Fraunces%5BSOFT%2CWONK%2Copsz%2Cwght%5D.ttf"
    uv run python scripts/bake_splash_glyphs.py --text "fast-agent" --px 44 --name WORDMARK_44 --preview
    uv run python scripts/bake_splash_glyphs.py --text "fast-|agent" --px 60 --rotate 7 --name STACK_60 >> _data.py
    uv run python scripts/bake_splash_glyphs.py --text "fast-agent" --px 16 --tracking 0 --threshold 100 \\
      --font /tmp/splashfonts/DMMono-Medium.ttf --axes static --name MONO_16

``|`` splits lines. Output is ``NAME = (width, (hex_row, ...))`` for ``DotMask.from_packed``.
Fraunces is OFL-licensed; baked bitmaps carry no font binary.
"""

from __future__ import annotations

import argparse
import sys

from PIL import Image, ImageDraw, ImageFont

DEFAULT_FONT = "/tmp/splashfonts/Fraunces.ttf"


def bake(
    text: str,
    px: int,
    *,
    font_path: str = DEFAULT_FONT,
    rotate: float = 0.0,
    tracking: float = -0.035,
    leading: float = 0.86,
    weight: int = 900,
    soft: int = 100,
    wonk: int = 0,
    threshold: int = 110,
    oversample: int = 4,
    axes: list[float] | None = None,
) -> tuple[int, list[str]]:
    """Return ``(width_dots, hex_rows)``; rotation is counter-clockwise degrees."""
    big = px * oversample
    font = ImageFont.truetype(font_path, big)
    if axes is not None:
        if axes:  # explicit variable-font axes; pass an empty list for static fonts
            font.set_variation_by_axes(axes)
    else:  # Fraunces: opsz, wght, SOFT, WONK
        font.set_variation_by_axes([min(144, big), weight, soft, wonk])
    lines = text.split("|")
    pad = big
    line_h = int(big * leading)
    widths = []
    for line in lines:
        widths.append(sum(font.getlength(ch) + tracking * big for ch in line))
    img = Image.new("L", (int(max(widths)) + pad * 2, line_h * len(lines) + pad * 2), 0)
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        x = pad + (max(widths) - widths[i]) / 2
        for ch in line:
            draw.text((x, pad + i * line_h), ch, font=font, fill=255)
            x += font.getlength(ch) + tracking * big
    if rotate:
        img = img.rotate(rotate, resample=Image.Resampling.BICUBIC, expand=True)
    img = img.crop(img.getbbox())
    img = img.resize(
        (max(1, img.width // oversample), max(1, img.height // oversample)),
        Image.Resampling.LANCZOS,
    )
    w, h = img.size
    pixels = img.load()
    rows: list[str] = []
    hex_len = (w + 3) // 4
    for y in range(h):
        bits = 0
        for x in range(w):
            bits = (bits << 1) | (1 if pixels[x, y] >= threshold else 0)
        bits <<= hex_len * 4 - w
        rows.append(f"{bits:0{hex_len}x}")
    return w, rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--text", required=True)
    parser.add_argument(
        "--px", type=int, required=True, help="font size in dots (cap+descender box)"
    )
    parser.add_argument("--name", default="MASK")
    parser.add_argument("--font", default=DEFAULT_FONT)
    parser.add_argument("--rotate", type=float, default=0.0)
    parser.add_argument("--tracking", type=float, default=-0.035)
    parser.add_argument("--leading", type=float, default=0.86)
    parser.add_argument("--weight", type=int, default=900)
    parser.add_argument("--threshold", type=int, default=110)
    parser.add_argument(
        "--axes",
        default=None,
        help='variable-font axes, e.g. "700" for Figtree; "static" for non-variable fonts (DM Mono)',
    )
    parser.add_argument("--preview", action="store_true", help="print braille preview to stderr")
    args = parser.parse_args()
    axes = None
    if args.axes is not None:
        axes = [] if args.axes == "static" else [float(a) for a in args.axes.split(",")]
    w, rows = bake(
        args.text,
        args.px,
        font_path=args.font,
        rotate=args.rotate,
        tracking=args.tracking,
        leading=args.leading,
        weight=args.weight,
        threshold=args.threshold,
        axes=axes,
    )
    print(f"# {args.text!r} px={args.px} rotate={args.rotate} ({w}x{len(rows)} dots)")
    print(f"{args.name} = ({w}, (")
    for row in rows:
        print(f'    "{row}",')
    print("))")
    if args.preview:
        from fast_agent.ui.live.splash.canvas import DotMask, render_mask

        for line in render_mask(DotMask.from_packed(w, rows), ("",) * 6):
            print(line.plain, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
