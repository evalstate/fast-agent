"""Splash contract: params, knobs, timeline, context, variant protocol and frame assembly.

Pure Python + Rich only (no Textual) so both the workbench and stream mode can host it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from rich.cells import cell_len
from rich.text import Text

from fast_agent.ui.live.splash.canvas import INK_COUNT

if TYPE_CHECKING:
    from collections.abc import Sequence

type Phase = Literal["enter", "idle", "exit", "done"]
type Tier = Literal["text", "compact", "full"]

# Below this the splash is text only ("mobile" width or a very short pane).
TEXT_TIER_MAX_COLS = 60
TEXT_TIER_MAX_ROWS = 16
# Below this, variants should use their smaller art / compact hints.
COMPACT_TIER_MAX_COLS = 90
COMPACT_TIER_MAX_ROWS = 30


def resolve_tier(cols: int, rows: int) -> Tier:
    if cols < TEXT_TIER_MAX_COLS or rows < TEXT_TIER_MAX_ROWS:
        return "text"
    if cols < COMPACT_TIER_MAX_COLS or rows < COMPACT_TIER_MAX_ROWS:
        return "compact"
    return "full"


# -- palettes (strict ANSI-16: the live TUI never emits RGB) ----------------------------
@dataclass(frozen=True, slots=True)
class Palette:
    name: str
    accent: str  # amber
    campaign: str  # orange
    link: str  # teal
    ink: str
    muted: str
    key: str  # keycap text in hints
    label: str  # hint description text

    @property
    def ink_styles(self) -> tuple[str, ...]:
        """Indexable by canvas ink id."""
        styles = ("", self.accent, self.campaign, self.link, self.ink, self.muted)
        assert len(styles) == INK_COUNT
        return styles


PALETTES: tuple[Palette, ...] = (
    Palette("brand", "yellow", "red", "cyan", "default", "dim", "bold yellow", "default"),
    Palette(
        "bright",
        "bright_yellow",
        "bright_red",
        "bright_cyan",
        "bold",
        "dim",
        "bold bright_yellow",
        "default",
    ),
    Palette("amber", "yellow", "yellow", "dim yellow", "default", "dim", "bold", "dim"),
    Palette("teal", "cyan", "yellow", "dim cyan", "default", "dim", "bold cyan", "default"),
    Palette("mono", "bold", "default", "dim", "default", "dim", "bold", "dim"),
)


# -- knobs / params ---------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Knob:
    """One adjustable parameter. ``choices`` turns the value into an index with labels."""

    name: str
    default: float
    lo: float
    hi: float
    step: float
    help: str = ""
    choices: tuple[str, ...] = ()

    def clamp(self, value: float) -> float:
        return max(self.lo, min(self.hi, round(value / self.step) * self.step))

    def fmt(self, value: float) -> str:
        if self.choices:
            return self.choices[int(value) % len(self.choices)]
        if self.step >= 1:
            return str(int(value))
        return f"{value:.2f}".rstrip("0").rstrip(".")


HINT_MODES: tuple[str, ...] = ("full", "compact", "off")

# Knobs every variant honours (variants add their own via ``SplashVariant.knobs``).
COMMON_KNOBS: tuple[Knob, ...] = (
    Knob("palette", 0, 0, len(PALETTES) - 1, 1, "colour scheme", tuple(p.name for p in PALETTES)),
    Knob("scale", 1.0, 0.5, 1.6, 0.05, "art size multiplier"),
    Knob("speed", 1.0, 0.25, 3.0, 0.25, "animation clock multiplier"),
    Knob("density", 0.5, 0.0, 1.0, 0.1, "amount of ambient decoration"),
    Knob("enter_s", 1.2, 0.0, 4.0, 0.1, "entrance duration (seconds)"),
    Knob("exit_s", 0.4, 0.0, 2.0, 0.05, "exit duration (seconds)"),
    Knob("hints", 0, 0, len(HINT_MODES) - 1, 1, "shortcut hint block", HINT_MODES),
    Knob("motion", 1, 0, 1, 1, "0 = reduced motion (static frame)", ("off", "on")),
    Knob("seed", 1, 1, 99, 1, "random seed for scatter / ordering"),
)


@dataclass(slots=True)
class SplashParams:
    """Flat bag of knob values (common + variant-specific), keyed by knob name."""

    values: dict[str, float] = field(default_factory=dict)

    def get(self, name: str, default: float = 0.0) -> float:
        return self.values.get(name, default)

    def __getitem__(self, name: str) -> float:
        return self.values[name]

    @property
    def palette(self) -> Palette:
        return PALETTES[int(self.get("palette")) % len(PALETTES)]

    @property
    def hint_mode(self) -> str:
        return HINT_MODES[int(self.get("hints")) % len(HINT_MODES)]

    @property
    def motion(self) -> bool:
        return bool(self.get("motion", 1))


def default_params(variant: SplashVariant | None = None) -> SplashParams:
    values = {k.name: k.default for k in COMMON_KNOBS}
    if variant is not None:
        for k in variant.knobs:
            values[k.name] = k.default
        values.update(variant.defaults)
    return SplashParams(values)


# -- timeline ---------------------------------------------------------------------------
@dataclass(slots=True)
class SplashTimeline:
    """enter -> idle -> (exit requested) -> exit -> done. Times are wall-clock seconds."""

    started_at: float = 0.0
    exit_at: float | None = None

    def restart(self, now: float) -> None:
        self.started_at = now
        self.exit_at = None

    def request_exit(self, now: float) -> None:
        if self.exit_at is None:
            self.exit_at = now

    def state(self, now: float, params: SplashParams) -> tuple[Phase, float, float]:
        """Return ``(phase, seconds_in_phase, progress 0..1)``."""
        if not params.motion:
            return ("done", 0.0, 1.0) if self.exit_at is not None else ("idle", 0.0, 1.0)
        enter_s, exit_s = params.get("enter_s"), params.get("exit_s")
        if self.exit_at is not None:
            dt = now - self.exit_at
            if dt >= exit_s:
                return ("done", dt - exit_s, 1.0)
            return ("exit", dt, dt / exit_s if exit_s > 0 else 1.0)
        dt = now - self.started_at
        if dt < enter_s:
            return ("enter", dt, dt / enter_s)
        return ("idle", dt - enter_s, 1.0)


@dataclass(frozen=True, slots=True)
class SplashContext:
    """Everything a variant needs to draw one frame."""

    cols: int
    rows: int
    tier: Tier
    phase: Phase
    p: float  # linear progress through enter/exit (1.0 when idle)
    phase_t: float  # seconds in the current phase, already scaled by ``speed``
    t: float  # seconds since splash start, already scaled by ``speed`` (0 if motion off)
    params: SplashParams
    version: str = ""
    agent: str = ""
    model: str = ""
    latest_version: str = ""  # set when the update check found a newer release
    update_command: str = ""

    @property
    def palette(self) -> Palette:
        return self.params.palette

    @property
    def visibility(self) -> float:
        """0..1 convenience: rises through enter, 1 while idle, falls through exit."""
        if self.phase == "enter":
            return self.p
        if self.phase == "exit":
            return 1.0 - self.p
        return 0.0 if self.phase == "done" else 1.0


@runtime_checkable
class SplashVariant(Protocol):
    """A splash design. ``render`` returns at most ``ctx.rows`` lines of at most ``ctx.cols`` cells.

    Variants own layout of art + hints for the "compact" and "full" tiers; the shared text
    fallback handles the "text" tier, and ``render_splash`` pads/crops and blanks the "done" phase.
    """

    name: str  # short id, e.g. "burst"
    title: str  # one-line description for the playground
    knobs: tuple[Knob, ...]  # variant-specific knobs (names must not clash with COMMON_KNOBS)
    defaults: dict[str, float]  # overrides for COMMON_KNOBS defaults, may be empty

    def render(self, ctx: SplashContext) -> list[Text]: ...


# -- easing (brand motion tokens) -------------------------------------------------------
def clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def ease_out(x: float) -> float:
    """Approximates --ease-ui cubic-bezier(.2,.7,.2,1)."""
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def ease_in(x: float) -> float:
    x = clamp01(x)
    return x * x * x


def ease_in_out(x: float) -> float:
    """Approximates --ease-ratchet cubic-bezier(.7,0,.3,1)."""
    x = clamp01(x)
    return 4 * x * x * x if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_pop(x: float) -> float:
    """Overshoot, approximating --ease-pop cubic-bezier(.34,1.56,.64,1)."""
    x = clamp01(x)
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def stagger(p: float, index: int, count: int, overlap: float = 0.5) -> float:
    """Local 0..1 progress for item ``index`` of ``count`` within global progress ``p``."""
    if count <= 1:
        return clamp01(p)
    span = 1.0 / (1 + (count - 1) * (1 - overlap))
    start = index * span * (1 - overlap)
    return clamp01((p - start) / span)


def hash01(x: int, y: int, seed: int = 0) -> float:
    """Cheap deterministic per-dot noise in [0, 1) — handy for dissolve thresholds."""
    n = (x * 374761393 + y * 668265263 + seed * 2246822519) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / 0x1000000


# -- line / block helpers ---------------------------------------------------------------
def pad_line(line: Text, cols: int, align: Literal["left", "center"] = "center") -> Text:
    """Crop to ``cols`` cells, then pad (centred by default)."""
    width = cell_len(line.plain)
    if width > cols:
        out = line.copy()
        out.truncate(cols)
        return out
    left = (cols - width) // 2 if align == "center" else 0
    out = Text(" " * left)
    out.append_text(line)
    return out


def block_width(lines: Sequence[Text]) -> int:
    return max((cell_len(line.plain) for line in lines), default=0)


def center_block(lines: Sequence[Text], cols: int) -> list[Text]:
    """Centre a block as a unit (preserves internal left alignment)."""
    left = max(0, (cols - block_width(lines)) // 2)
    out: list[Text] = []
    for line in lines:
        padded = Text(" " * left)
        padded.append_text(line)
        out.append(padded)
    return out


def hstack(left: Sequence[Text], right: Sequence[Text], gap: int = 4) -> list[Text]:
    """Place two blocks side by side, vertically centred against each other."""
    lw = block_width(left)
    rows = max(len(left), len(right))
    lo = (rows - len(left)) // 2
    ro = (rows - len(right)) // 2
    out: list[Text] = []
    for i in range(rows):
        line = Text()
        if 0 <= i - lo < len(left):
            line.append_text(left[i - lo])
        line.append(" " * (lw - cell_len(line.plain) + gap))
        if 0 <= i - ro < len(right):
            line.append_text(right[i - ro])
        out.append(line)
    return out


def vcenter(lines: Sequence[Text], rows: int, *, bias: float = 0.5) -> list[Text]:
    """Pad/crop a block to exactly ``rows``; ``bias`` 0 = top, 0.5 = centred, 1 = bottom."""
    body = list(lines[:rows])
    spare = rows - len(body)
    top = math.floor(spare * bias)
    return [Text("") for _ in range(top)] + body + [Text("") for _ in range(spare - top)]


def reveal_text(line: Text, p: float) -> Text:
    """Typewriter reveal: keep the first ``p`` fraction of cells (layout width preserved)."""
    if p >= 1:
        return line
    total = len(line.plain)
    keep = int(total * clamp01(p))
    out = line.copy()
    out.truncate(keep)
    out.append(" " * (total - keep))
    return out


# -- frame assembly ---------------------------------------------------------------------
def build_context(
    *,
    cols: int,
    rows: int,
    now: float,
    timeline: SplashTimeline,
    params: SplashParams,
    version: str = "",
    agent: str = "",
    model: str = "",
    latest_version: str = "",
    update_command: str = "",
) -> SplashContext:
    phase, phase_t, p = timeline.state(now, params)
    speed = params.get("speed", 1.0)
    return SplashContext(
        cols=cols,
        rows=rows,
        tier=resolve_tier(cols, rows),
        phase=phase,
        p=p,
        phase_t=phase_t * speed,
        t=(now - timeline.started_at) * speed if params.motion else 0.0,
        params=params,
        version=version,
        agent=agent,
        model=model,
        latest_version=latest_version,
        update_command=update_command,
    )


def render_splash(variant: SplashVariant, ctx: SplashContext) -> list[Text]:
    """Render one frame as exactly ``ctx.rows`` lines, each at most ``ctx.cols`` cells."""
    from fast_agent.ui.live.splash.hints import render_text_splash

    if ctx.phase == "done" or ctx.cols <= 0 or ctx.rows <= 0:
        return [Text("") for _ in range(max(0, ctx.rows))]
    # Variants may opt in to drawing the narrow "text" tier themselves (``handles_text_tier``).
    own_text = bool(getattr(variant, "handles_text_tier", False))
    lines = render_text_splash(ctx) if ctx.tier == "text" and not own_text else variant.render(ctx)
    out: list[Text] = []
    for line in lines[: ctx.rows]:
        if cell_len(line.plain) > ctx.cols:
            line = line.copy()
            line.truncate(ctx.cols)
        out.append(line)
    out.extend(Text("") for _ in range(ctx.rows - len(out)))
    return out
