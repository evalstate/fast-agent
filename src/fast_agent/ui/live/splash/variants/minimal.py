"""Minimal splash: a small plain-face "fast-agent" condenses bottom-left, above the composer.

Meant to be shown only when there is something to say (first run, or a newer release), and to
say only that: the name, the version, and the handful of keys needed to work and to discover
the rest. Everything else stays dark.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING

from rich.cells import cell_len, split_text
from rich.text import Text

from fast_agent.ui.live.splash.canvas import ACCENT, INK, MUTED, BrailleCanvas, DotMask
from fast_agent.ui.live.splash.core import (
    PALETTES,
    Knob,
    SplashContext,
    clamp01,
    ease_in_out,
    hash01,
    reveal_text,
    stagger,
)
from fast_agent.ui.live.splash.hints import pick_pairs
from fast_agent.ui.live.splash.variants._minimal_data import FACES
from fast_agent.ui.live.styles import make_link_style, sanitize_display_text

if TYPE_CHECKING:
    from fast_agent.ui.live.splash.core import Palette

FACE_CHOICES = ("mono", "sans", "text")
SIZE_CHOICES = ("small", "medium", "large")
TONE_CHOICES = ("ink", "accent", "muted")
NOTICE_CHOICES = ("auto", "first run", "update")
ANCHOR_CHOICES = ("bottom-left", "top-left", "centre")
IDLE_CHOICES = ("still", "shimmer")
LEAVE_CHOICES = ("evaporate", "fall")

# Shown only in the playground when ``notice=update`` and no real update data was supplied.
SAMPLE_LATEST = "0.9.26"
SAMPLE_UPDATE_COMMAND = "fast-agent update"

# Fraction of the entrance each dot spends in flight.
FLIGHT = 0.3
# Left column: what you need to work. Right column: how to discover the rest.
_WORK = (
    ("send", "send", "send"),
    ("send", "newline", "new line"),
    ("view", "view mode", "view mode"),
    ("move", "home", "stop / back"),
    ("exit", "cancel/clear (×2 quit)", "cancel · ×2 quit"),
)
_DISCOVER = (
    ("find", "commands", "commands"),
    ("find", "agents", "agents"),
    ("find", "files", "files"),
    ("^x", "model", "model"),
    ("help", "", "all shortcuts"),
)
_ESSENTIAL = (
    _WORK[0],
    _WORK[2],
    _DISCOVER[0],
    _DISCOVER[1],
    _DISCOVER[2],
    _DISCOVER[4],
    _WORK[4],
)
# Strip order puts discovery and view mode first, so narrow panes keep the essentials.
_STRIP = (
    _WORK[0],
    _WORK[2],
    _DISCOVER[0],
    _DISCOVER[4],
    _DISCOVER[1],
    _DISCOVER[2],
    _WORK[4],
)


@dataclass(frozen=True, slots=True)
class _Art:
    """Lettering as a flight plan: dots sorted by the progress at which they start to settle."""

    cols: int
    rows: int
    pad_rows: int  # blank rows above the lettering that give in-flight dots headroom
    home: tuple[tuple[int, int], ...]
    start: tuple[float, ...]
    drift: tuple[tuple[int, int], ...]
    # Resting lines can outlive the raster cache. Keep a unique token, not a
    # recyclable id or a strong reference to the full raster.
    cache_token: object = field(default_factory=object, init=False, repr=False, compare=False)


@lru_cache(maxsize=32)
def _art(face: str, size: int, seed: int, scatter: int) -> _Art:
    w, packed = FACES[face][size]
    mask = DotMask.from_packed(w, packed)
    cols, rows = (mask.w + 1) // 2, (mask.h + 3) // 4
    pad_rows = min(2, (scatter + 3) // 4)
    hw, hh = mask.w / 2, mask.h / 2
    plan: list[tuple[float, int, int, int, int]] = []
    for x, y, _ink in mask.lit():
        # Centre-biased nucleation, as in the bottom-left ``diffuse_cloud`` spinner.
        dist = math.hypot((x - hw) / hw, (y - hh) / hh) / math.sqrt(2)
        start = (0.5 * dist + 0.5 * hash01(x, y, seed)) * (1 - FLIGHT)
        dx = round((hash01(x, y, seed + 7) * 1.3 - 0.3) * scatter * 2)
        dy = -round(hash01(x, y, seed + 13) * scatter)
        plan.append((start, x, y + pad_rows * 4, dx, dy))
    plan.sort()
    return _Art(
        cols=cols,
        rows=rows,
        pad_rows=pad_rows,
        home=tuple((x, y) for _, x, y, _, _ in plan),
        start=tuple(s for s, *_ in plan),
        drift=tuple((dx, dy) for *_, dx, dy in plan),
    )


def _paint(art: _Art, canvas: BrailleCanvas, q: float, ink: int, *, fall: bool) -> None:
    """Light settled dots at home and in-flight dots along their glide path."""
    w, h, buf = canvas.w, canvas.h, canvas.ink
    for (x, y), start, (dx, dy) in zip(art.home, art.start, art.drift, strict=True):
        if q < start:
            break
        if q < start + FLIGHT:
            away = (1.0 - (q - start) / FLIGHT) ** 3
            x += int(dx * away) if not fall else 0
            y += int(dy * away) if not fall else int(-dy * away * 1.5)
            if not (0 <= x < w and 0 <= y < h):
                continue
        buf[y * w + x] = ink


def _shimmer(art: _Art, canvas: BrailleCanvas, t: float, seed: int) -> None:
    """A few dots at a time wink out briefly; each dot is dark ~2% of an 8 s cycle."""
    w, buf = canvas.w, canvas.ink
    for x, y in art.home:
        if (t / 8.0 + hash01(x, y, seed + 31)) % 1.0 < 0.02:
            buf[y * w + x] = 0


def _smooth(x: float) -> float:
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def _choice(ctx: SplashContext, name: str, choices: tuple[str, ...]) -> str:
    return choices[int(ctx.params.get(name)) % len(choices)]


def _key_style(palette: Palette) -> str:
    # Keys stay colourless: in this variant amber is reserved for news (the update).
    return "bold" if "bold" not in palette.ink else palette.ink


def _pair_line(key: str, wording: str, key_w: int, palette: Palette) -> Text:
    line = Text()
    line.append(key.ljust(key_w), style=_key_style(palette))
    line.append(f"  {wording}", style=palette.muted)
    return line


def _column(pairs: list[tuple[str, str]], palette: Palette) -> list[Text]:
    key_w = max((cell_len(k) for k, _ in pairs), default=0)
    return [_pair_line(k, w, key_w, palette) for k, w in pairs]


def _key_list(palette: Palette, avail: int, *, multiline: bool = False) -> list[Text]:
    """Two columns (work | discover); one essential column when the pane is narrow."""
    left, right = (
        _column(pick_pairs(_WORK, multiline=multiline), palette),
        _column(pick_pairs(_DISCOVER), palette),
    )
    left_w = max(cell_len(line.plain) for line in left)
    if left_w + 4 + max(cell_len(line.plain) for line in right) > avail:
        return _column(pick_pairs(_ESSENTIAL, multiline=multiline), palette)
    out: list[Text] = []
    for i in range(max(len(left), len(right))):
        line = left[i].copy() if i < len(left) else Text("")
        if i < len(right):
            line.append(" " * (left_w - cell_len(line.plain) + 4))
            line.append_text(right[i])
        out.append(line)
    return out


def _key_strip(palette: Palette, avail: int, *, multiline: bool = False) -> list[Text]:
    """Essential keys on one line, wrapping to a second when the pane is narrow."""
    lines = [Text()]
    for key, wording in pick_pairs(_STRIP, multiline=multiline):
        piece = Text()
        piece.append(key, style=_key_style(palette))
        piece.append(f" {wording}", style=palette.muted)
        gap = 3 if lines[-1].plain else 0
        if cell_len(lines[-1].plain) + gap + cell_len(piece.plain) > avail:
            if len(lines) == 2:
                break
            lines.append(Text())
            gap = 0
        lines[-1].append(" " * gap)
        lines[-1].append_text(piece)
    return [line for line in lines if line.plain]


def _format_version_line(
    *,
    palette: Palette,
    version: str,
    latest: str,
    command: str,
    avail: int,
    named: bool,
    ascii_only: bool = False,
) -> Text:
    line = Text()
    if named:
        line.append("fast-agent ", style="bold")
    line.append(version or "dev", style=palette.muted)
    if latest:
        line.append("  >  " if ascii_only else "  ❯  ", style=palette.muted)
        line.append(latest, style=f"bold {palette.accent}")
        line.append(" available", style=palette.accent)
        if command and cell_len(line.plain) + 3 + cell_len(command) <= avail:
            line.append("   ")
            line.append(command, style=palette.muted)
    return line


def _version_line(ctx: SplashContext, notice: str, avail: int, *, named: bool) -> Text:
    latest, command = ctx.latest_version, ctx.update_command
    if notice == "update" and not latest:
        latest, command = SAMPLE_LATEST, SAMPLE_UPDATE_COMMAND
    if notice == "first run":
        latest = ""
    return _format_version_line(
        palette=ctx.palette,
        version=ctx.version,
        latest=latest,
        command=command,
        avail=avail,
        named=named,
    )


def render_startup_lines(
    *,
    cols: int,
    max_rows: int | None = None,
    version: str = "",
    latest_version: str = "",
    update_command: str = "",
    show_support_link: bool = False,
    cwd: str = "",
    herdr_terminal_id: str | None = None,
    no_color: bool = False,
    ascii_only: bool = False,
    multiline: bool = False,
) -> list[Text]:
    """Render the minimal text-only live startup screen (version, shortcuts and working directory)."""
    if max_rows is not None and max_rows <= 0:
        return []
    margin = 2 if cols >= 40 else 1
    avail = max(8, cols - margin * 2)
    palette = PALETTES[4] if no_color else PALETTES[0]

    header = _format_version_line(
        palette=palette,
        version=version,
        latest=latest_version,
        command=update_command,
        avail=avail,
        named=True,
        ascii_only=ascii_only,
    )
    if show_support_link and not latest_version:
        prefix = "  -  " if ascii_only else "  ·  ★ "
        for label in ("Support fast-agent by starring on GitHub", "Star on GitHub"):
            if cell_len(header.plain + prefix + label) <= avail:
                header.append(prefix, style=palette.muted)
                header.append(
                    label,
                    style=make_link_style(
                        "https://github.com/evalstate/fast-agent", no_color=no_color
                    ),
                )
                break

    keys = _key_list(palette, avail, multiline=multiline)
    if max_rows is not None and 2 + len(keys) > max_rows:
        keys = _key_strip(palette, avail, multiline=multiline)
    if max_rows is not None and 2 + len(keys) > max_rows:
        keys = []

    raw_lines: list[Text] = [header, Text(""), *keys] if keys else [header]
    if cwd and (max_rows is None or len(raw_lines) < max_rows):
        path = sanitize_display_text(cwd, preserve_newlines=False)
        terminal = sanitize_display_text(herdr_terminal_id or "", preserve_newlines=False).strip()
        suffix = f"   herdr: {terminal}" if terminal else ""
        # Keep the directory name and terminal ID visible when the path is long.
        if cell_len(f"cwd: ...{suffix}") > avail:
            suffix = ""
        overflow = cell_len(f"cwd: {path}{suffix}") - avail
        if overflow > 0:
            marker = "..." if ascii_only else "…"
            _, tail = split_text(path, overflow + len(marker))
            path = marker + tail
        if keys and (max_rows is None or len(raw_lines) + 2 <= max_rows):
            raw_lines.append(Text(""))
        raw_lines.append(Text(f"cwd: {path}{suffix}", style=palette.muted))

    pad = " " * margin
    out: list[Text] = []
    for line in raw_lines:
        if not line.plain:
            out.append(Text(""))
            continue
        row = Text(pad)
        if ascii_only:
            plain_line = line.copy()
            plain_line.plain = plain_line.plain.replace("·", "-").replace("×", "x")
            row.append_text(plain_line)
        else:
            row.append_text(line)
        out.append(row)
    return out


class MinimalVariant:
    """Small, dark, bottom-left. Name, version, the keys that matter."""

    name = "minimal"
    title = "minimal — small plain-face name condenses bottom-left; version + essential keys"
    handles_text_tier = True
    knobs: tuple[Knob, ...] = (
        Knob(
            "face", 0, 0, 2, 1, "lettering: DM Mono / Figtree / plain terminal text", FACE_CHOICES
        ),
        Knob("size", 1, 0, 2, 1, "lettering height: 3 / 4 / 5 rows", SIZE_CHOICES),
        Knob("tone", 0, 0, 2, 1, "lettering colour role", TONE_CHOICES),
        Knob(
            "notice",
            0,
            0,
            2,
            1,
            "why we are showing: auto = update if one is known",
            NOTICE_CHOICES,
        ),
        Knob("anchor", 0, 0, 2, 1, "where the block sits", ANCHOR_CHOICES),
        Knob("margin", 2, 0, 12, 1, "left indent in cells (bottom gap = margin / 2)"),
        Knob("scatter", 16, 0, 40, 2, "how far dots travel while condensing (dots)"),
        Knob("idle", 0, 0, 1, 1, "still, or a faint shimmer of single dots", IDLE_CHOICES),
        Knob(
            "leave", 0, 0, 1, 1, "exit: evaporate back to cloud, or dots fall away", LEAVE_CHOICES
        ),
        Knob("linger_s", 0, 0, 30, 1, "auto-dismiss after N idle seconds (0 = until typing)"),
    )

    def __init__(self) -> None:
        # Hints "full" = two-column key list, "compact" = one-line strip.
        self.defaults: dict[str, float] = {"enter_s": 1.4, "exit_s": 0.5}
        self._rest: dict[tuple[object, ...], list[Text]] = {}

    # -- timing ---------------------------------------------------------------------
    def _progress(self, ctx: SplashContext) -> tuple[float, float]:
        """Return ``(art q 0..1, text visibility 0..1)`` including the optional auto-dismiss."""
        phase, p = ctx.phase, ctx.p
        linger = ctx.params.get("linger_s")
        if phase == "idle" and linger > 0 and ctx.params.motion and ctx.phase_t > linger:
            exit_s = max(0.05, ctx.params.get("exit_s"))
            phase, p = "exit", clamp01((ctx.phase_t - linger) / exit_s)
        if phase == "enter":
            return _smooth(p / 0.85), clamp01((p - 0.45) / 0.55)
        if phase == "exit":
            return 1.0 - ease_in_out(p), clamp01(1.0 - p / 0.45)
        return 1.0, 1.0

    # -- render ---------------------------------------------------------------------
    def render(self, ctx: SplashContext) -> list[Text]:
        q, vis = self._progress(ctx)
        if q <= 0 and vis <= 0:
            return []
        params = ctx.params
        margin = int(params.get("margin")) if ctx.cols >= 40 else 1
        avail = max(8, ctx.cols - margin * 2)
        art = self._pick_art(ctx, avail)

        bottom_gap = margin // 2
        art_rows = (art.rows + art.pad_rows + 1) if art else 0
        room = ctx.rows - bottom_gap
        # Never outgrow the pane: key list -> one-line strip -> drop the lettering -> name only.
        text = self._text_lines(ctx, avail, named=art is None, strip=False)
        if art_rows + len(text) > room:
            text = self._text_lines(ctx, avail, named=art is None, strip=True)
        if art is not None and art_rows + len(text) > room:
            art = None
            text = self._text_lines(ctx, avail, named=True, strip=True)
        text = text[: max(1, room)]

        block: list[Text] = []
        if art is not None:
            block += self._art_lines(ctx, art, q, avail)
            block.append(Text(""))
        if vis < 1:
            text = [
                reveal_text(line, stagger(vis, i, len(text), 0.75)) for i, line in enumerate(text)
            ]
        block += text
        return self._place(ctx, block, margin, bottom_gap)

    def _pick_art(self, ctx: SplashContext, avail: int) -> _Art | None:
        face = _choice(ctx, "face", FACE_CHOICES)
        if face == "text":
            return None
        want = int(round(ctx.params.get("size") + (ctx.params.get("scale", 1.0) - 1.0) * 4))
        seed, scatter = int(ctx.params.get("seed")), int(ctx.params.get("scatter"))
        for size in range(max(0, min(2, want)), -1, -1):
            art = _art(face, size, seed, scatter)
            if art.cols <= avail:
                return art
        return None

    def _text_lines(
        self, ctx: SplashContext, avail: int, *, named: bool, strip: bool
    ) -> list[Text]:
        notice = _choice(ctx, "notice", NOTICE_CHOICES)
        lines = [_version_line(ctx, notice, avail, named=named)]
        mode = ctx.params.hint_mode
        if mode == "off":
            return lines
        compact = strip or mode == "compact"
        keys = _key_strip(ctx.palette, avail) if compact else _key_list(ctx.palette, avail)
        return [*lines, Text(""), *keys] if keys else lines

    def _art_lines(self, ctx: SplashContext, art: _Art, q: float, avail: int) -> list[Text]:
        params = ctx.params
        tone = _choice(ctx, "tone", TONE_CHOICES)
        ink = {"ink": INK, "accent": ACCENT, "muted": MUTED}[tone]
        shimmer = _choice(ctx, "idle", IDLE_CHOICES) == "shimmer" and params.motion and q >= 1
        key = (art.cache_token, ink, ctx.palette.name, avail)
        if q >= 1 and not shimmer and key in self._rest:
            return self._rest[key]
        # Canvas is wider than the lettering so dots can arrive from the right.
        cols = min(avail, art.cols + int(params.get("scatter")))
        canvas = BrailleCanvas(cols, art.rows + art.pad_rows)
        fall = ctx.phase == "exit" and _choice(ctx, "leave", LEAVE_CHOICES) == "fall"
        _paint(art, canvas, q * (1 + 1e-9) if q >= 1 else q, ink, fall=fall)
        if shimmer:
            _shimmer(art, canvas, ctx.t, int(params.get("seed")))
        lines = canvas.to_lines(ctx.palette.ink_styles)
        if q >= 1 and not shimmer:
            if len(self._rest) > 16:
                self._rest.clear()
            self._rest[key] = lines
        return lines

    def _place(
        self, ctx: SplashContext, block: list[Text], margin: int, bottom_gap: int
    ) -> list[Text]:
        anchor = _choice(ctx, "anchor", ANCHOR_CHOICES)
        block = block[: ctx.rows]
        spare = ctx.rows - len(block)
        if anchor == "centre":
            left = max(0, (ctx.cols - max((cell_len(b.plain) for b in block), default=0)) // 2)
            top = spare // 2
        else:
            left = margin
            top = max(0, spare - bottom_gap) if anchor == "bottom-left" else min(spare, bottom_gap)
        pad = " " * left
        out = [Text("") for _ in range(top)]
        for line in block:
            row = Text(pad)
            row.append_text(line)
            out.append(row)
        return out


VARIANT = MinimalVariant()
