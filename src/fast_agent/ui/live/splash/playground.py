"""Interactive playground for comparing splash variants and tuning their knobs.

    uv run python -m fast_agent.ui.live.splash [--variant NAME] [--load FILE]

Keys are shown in the control strip at the bottom. Settings persist to ``--save`` (default
``~/.cache/fast-agent/splash-playground.json``) when you press ``s`` and on quit.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from rich.console import Group
from rich.text import Text
from textual.widgets import Static

from fast_agent.ui.live.fullscreen import FullscreenApp
from fast_agent.ui.live.splash.core import (
    COMMON_KNOBS,
    Knob,
    SplashParams,
    SplashTimeline,
    SplashVariant,
    build_context,
    default_params,
    render_splash,
)
from fast_agent.ui.live.splash.variants import load_variants

if TYPE_CHECKING:
    from textual import events
    from textual.app import ComposeResult

DEFAULT_SAVE = Path.home() / ".cache" / "fast-agent" / "splash-playground.json"

# Simulated pane sizes (cols, rows of splash area); None = use the real terminal.
VIEWPORTS: tuple[tuple[str, tuple[int, int] | None], ...] = (
    ("terminal", None),
    ("116x50", (116, 50)),
    ("80x24", (80, 20)),
    ("split 58x40", (58, 40)),
    ("mobile 44x24", (44, 20)),
    ("tiny 30x12", (30, 10)),
)
CHROME_ROWS = 4  # mock composer (3) + keybar (1), to judge the splash against real chrome
CONTROL_ROWS = 3


class SplashPlayground(FullscreenApp[None]):
    """One full-screen surface: splash frame, optional mock chrome, control strip."""

    ansi_color: Any = True
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen { background: ansi_default; color: ansi_default; }
    #frame { width: 100%; height: 100%; }
    """
    FPS: ClassVar[int] = 30

    def __init__(self, variants: list[SplashVariant], start: str | None, save_path: Path) -> None:
        super().__init__()
        self.variants = variants
        self.save_path = save_path
        self.params: dict[str, SplashParams] = {v.name: default_params(v) for v in variants}
        self.index = next((i for i, v in enumerate(variants) if v.name == start), 0)
        self.knob_index = 0
        self.viewport_index = 0
        self.chrome = True
        self.controls = True
        self.loop = False
        self.paused_at: float | None = None
        self.timeline = SplashTimeline()
        self.typed = ""
        self.message = ""
        self.frame_ms = 0.0
        self._load()

    # -- state ----------------------------------------------------------------------
    @property
    def variant(self) -> SplashVariant:
        return self.variants[self.index]

    @property
    def current(self) -> SplashParams:
        return self.params[self.variant.name]

    @property
    def knobs(self) -> tuple[Knob, ...]:
        return (*self.variant.knobs, *COMMON_KNOBS)

    def _now(self) -> float:
        return self.paused_at if self.paused_at is not None else time.monotonic()

    def _replay(self) -> None:
        self.typed = ""
        if self.paused_at is not None:
            self.paused_at = time.monotonic()
        self.timeline.restart(self._now())

    def _load(self) -> None:
        if not self.save_path.exists():
            return
        try:
            saved = json.loads(self.save_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for name, values in saved.get("variants", {}).items():
            if name in self.params:
                known = self.params[name].values
                known.update({k: float(v) for k, v in values.items() if k in known})

    def _save(self) -> None:
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "selected": self.variant.name,
            "variants": {name: params.values for name, params in self.params.items()},
        }
        self.save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.message = f"saved {self.save_path}"

    # -- textual --------------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Static("", id="frame")

    def on_mount(self) -> None:
        self.timeline.restart(time.monotonic())
        self.set_interval(1 / self.FPS, self._tick)

    def on_unmount(self) -> None:
        self._save()

    def _tick(self) -> None:
        now = self._now()
        phase, phase_t, _ = self.timeline.state(now, self.current)
        if self.loop and self.paused_at is None:
            if phase == "idle" and phase_t > 4.0:
                self.timeline.request_exit(now)
            elif phase == "done" and phase_t > 0.8:
                self._replay()
        self.query_one("#frame", Static).update(self._render_frame(now))

    def on_key(self, event: events.Key) -> None:
        key = event.key
        event.stop()
        knobs = self.knobs
        self.message = ""
        if key in ("q", "ctrl+c", "ctrl+d"):
            self.exit()
        elif key.isdigit() and 1 <= int(key) <= len(self.variants):
            self.index = int(key) - 1
            self.knob_index = 0
            self._replay()
        elif key in ("tab", "down", "j"):
            self.knob_index = (self.knob_index + 1) % len(knobs)
        elif key in ("shift+tab", "up", "k"):
            self.knob_index = (self.knob_index - 1) % len(knobs)
        elif key in ("left", "h", "minus", "right", "l", "plus", "equals_sign"):
            self._nudge(
                knobs[self.knob_index % len(knobs)], -1 if key in ("left", "h", "minus") else 1
            )
        elif key == "0":
            knob = knobs[self.knob_index % len(knobs)]
            self.current.values[knob.name] = default_params(self.variant)[knob.name]
        elif key == "D":
            self.params[self.variant.name] = default_params(self.variant)
            self.message = "variant reset to defaults"
        elif key == "r":
            self._replay()
        elif key in ("x", "enter"):
            self.timeline.request_exit(self._now())
        elif key == "space":
            self.paused_at = None if self.paused_at is not None else time.monotonic()
            if self.paused_at is None:
                self.message = "resumed (clock jumps; press r to replay)"
        elif key in ("comma", "full_stop") and self.paused_at is not None:
            self.paused_at += (-1 if key == "comma" else 1) / self.FPS
        elif key == "a":
            self.loop = not self.loop
        elif key == "v":
            self.viewport_index = (self.viewport_index + 1) % len(VIEWPORTS)
        elif key == "V":
            self.viewport_index = (self.viewport_index - 1) % len(VIEWPORTS)
        elif key == "c":
            self.chrome = not self.chrome
        elif key == "f":
            self.controls = not self.controls
        elif key == "s":
            self._save()
        elif key == "t":
            # Simulate the real trigger: the user starts typing, the splash gets out of the way.
            self.typed = "refactor the splash screen"
            self.timeline.request_exit(self._now())

    def _nudge(self, knob: Knob, direction: int) -> None:
        values = self.current.values
        value = values[knob.name] + direction * knob.step
        if knob.choices:
            value = value % len(knob.choices)
        values[knob.name] = knob.clamp(value)
        if knob.name in ("enter_s",) or knob.choices and knob.name not in ("palette", "hints"):
            self._replay()

    # -- drawing --------------------------------------------------------------------
    def _render_frame(self, now: float) -> Group:
        term_cols, term_rows = self.size.width, self.size.height
        controls_rows = CONTROL_ROWS if self.controls else 0
        chrome_rows = CHROME_ROWS if self.chrome else 0
        avail_cols = term_cols
        avail_rows = max(1, term_rows - controls_rows - chrome_rows)
        label, forced = VIEWPORTS[self.viewport_index]
        cols, rows = (
            (avail_cols, avail_rows)
            if forced is None
            else (min(forced[0], avail_cols), min(forced[1], avail_rows))
        )

        ctx = build_context(
            cols=cols,
            rows=rows,
            now=now,
            timeline=self.timeline,
            params=self.current,
            version="0.9.24",
            agent="dev",
            model="sonnet",
        )
        started = time.perf_counter()
        try:
            lines = render_splash(self.variant, ctx)
        except Exception as exc:  # playground only: keep running so knobs can be backed out
            lines = [Text(f"{type(exc).__name__}: {exc}", style="red")]
            lines += [Text("") for _ in range(rows - 1)]
        elapsed = (time.perf_counter() - started) * 1000
        self.frame_ms = elapsed if self.frame_ms == 0 else self.frame_ms * 0.9 + elapsed * 0.1

        out: list[Text] = []
        for line in lines:
            row = line.copy()
            if forced is not None:
                row.pad_right(max(0, cols - row.cell_len))
                row.append("│", style="dim")
            out.append(row)
        if forced is not None:
            out.append(Text("─" * cols + "┘", style="dim"))
        if forced is not None:
            out = out[: rows + 1]
        if self.chrome:
            out.extend(self._mock_chrome(cols))
        body_rows = avail_rows + chrome_rows
        out.extend(Text("") for _ in range(body_rows - len(out)))
        out = out[:body_rows]
        if self.controls:
            out.extend(
                self._control_strip(term_cols, ctx.phase, ctx.tier, f"{label} {cols}x{rows}")
            )
        return Group(*out)

    def _mock_chrome(self, cols: int) -> list[Text]:
        rule = Text("─" * cols, style="dim")
        prompt = Text("❯ ", style="bold yellow")
        if self.typed:
            prompt.append(self.typed)
        else:
            prompt.append("Ask anything…", style="dim")
        keybar = Text(" dev · sonnet", style="dim")
        keybar.append("   F1 shortcuts  ^X …", style="dim")
        return [rule, prompt, rule, keybar]

    def _control_strip(self, cols: int, phase: str, tier: str, viewport: str) -> list[Text]:
        head = Text("─ ", style="dim")
        for i, variant in enumerate(self.variants):
            style = "reverse bold" if i == self.index else "dim"
            head.append(f" {i + 1} {variant.name} ", style=style)
            head.append(" ")
        flags = f"  {phase:<5} {tier:<7} {viewport}  {self.frame_ms:4.1f}ms"
        flags += "  PAUSED" if self.paused_at is not None else ""
        flags += "  LOOP" if self.loop else ""
        head.append(flags, style="dim")

        knob_line = Text(" ")
        knobs = self.knobs
        selected = self.knob_index % len(knobs)
        for i, knob in enumerate(knobs):
            value = knob.fmt(self.current[knob.name])
            if i == selected:
                knob_line.append(f"‹{knob.name}={value}›", style="reverse bold")
            else:
                knob_line.append(f"{knob.name}=", style="dim")
                knob_line.append(value)
            knob_line.append("  ")
            if i == len(self.variant.knobs) - 1:
                knob_line.append("│  ", style="dim")
        if knob_line.cell_len > cols:  # keep the selected knob visible
            knob_line = Text(" ")
            for i in range(selected, len(knobs)):
                knob = knobs[i]
                value = knob.fmt(self.current[knob.name])
                text = f"‹{knob.name}={value}›" if i == selected else f"{knob.name}={value}"
                knob_line.append(text, style="reverse bold" if i == selected else "")
                knob_line.append("  ")

        if self.message:
            help_line = Text(f" {self.message}", style="yellow")
        else:
            help_line = Text(" ", style="dim")
            for key, what in (
                ("1-9", "variant"),
                ("↑↓", "knob"),
                ("←→", "adjust"),
                ("0", "reset"),
                ("r", "replay"),
                ("x", "exit"),
                ("t", "type"),
                ("a", "loop"),
                ("space", "pause"),
                (",.", "step"),
                ("v", "size"),
                ("c", "chrome"),
                ("f", "strip"),
                ("s", "save"),
                ("q", "quit"),
            ):
                help_line.append(key, style="bold")
                help_line.append(f" {what}  ", style="dim")
            knob = knobs[selected]
            if knob.help:
                help_line.append(f"· {knob.name}: {knob.help}", style="dim italic")
        for line in (head, knob_line, help_line):
            line.truncate(cols)
        return [head, knob_line, help_line]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--variant", default=None)
    parser.add_argument(
        "--save", type=Path, default=DEFAULT_SAVE, help="settings file (loaded if present)"
    )
    args = parser.parse_args(argv)
    variants = load_variants()
    app = SplashPlayground(variants, args.variant, args.save)
    app.run()
    print(f"settings: {args.save}")
    values = app.current.values
    defaults = default_params(app.variant).values
    changed = {k: v for k, v in values.items() if v != defaults.get(k)}
    print(f"selected: {app.variant.name}  changed knobs: {changed or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
