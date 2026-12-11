"""Headless frame dump for iterating on splash variants.

    uv run python -m fast_agent.ui.live.splash.snapshot --variant burst --size 116x52 --at 0.4,1.2,idle,exit:0.5
    uv run python -m fast_agent.ui.live.splash.snapshot --variant logo --ansi --set scale=1.3 --set palette=2

``--at`` takes seconds since start, ``idle`` (settled, 3s in), or ``exit:<progress>``.
"""

from __future__ import annotations

import argparse
import sys
import time

from rich.console import Console

from fast_agent.ui.live.splash.core import (
    COMMON_KNOBS,
    SplashTimeline,
    build_context,
    default_params,
    render_splash,
)
from fast_agent.ui.live.splash.variants import get_variant, load_variants


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--variant", default="reference")
    parser.add_argument("--size", default="116x52", help="COLSxROWS")
    parser.add_argument("--at", default="idle", help="comma list: seconds | idle | exit:<0..1>")
    parser.add_argument("--set", action="append", default=[], metavar="KNOB=VALUE")
    parser.add_argument("--ansi", action="store_true", help="emit colour (default: plain text)")
    parser.add_argument("--time", action="store_true", help="report render milliseconds per frame")
    parser.add_argument("--list", action="store_true", help="list variants and knobs")
    args = parser.parse_args(argv)

    if args.list:
        for variant in load_variants():
            print(f"{variant.name}: {variant.title}")
            for knob in (*COMMON_KNOBS, *variant.knobs):
                print(
                    f"    {knob.name:<12} {knob.fmt(default_params(variant)[knob.name]):<8} {knob.help}"
                )
        return 0

    variant = get_variant(args.variant)
    params = default_params(variant)
    for item in args.set:
        name, _, raw = item.partition("=")
        if name not in params.values:
            parser.error(f"unknown knob {name!r}; try --list")
        params.values[name] = float(raw)
    cols, _, rows = args.size.partition("x")
    console = Console(
        file=sys.stdout,
        force_terminal=args.ansi,
        color_system="standard" if args.ansi else None,
        width=int(cols),
        highlight=False,
        soft_wrap=True,
    )
    for at in args.at.split(","):
        timeline = SplashTimeline(started_at=0.0)
        if at == "idle":
            now = params["enter_s"] + 3.0
        elif at.startswith("exit:"):
            timeline.exit_at = params["enter_s"] + 3.0
            now = timeline.exit_at + float(at[5:]) * params["exit_s"]
        else:
            now = float(at)
        ctx = build_context(
            cols=int(cols),
            rows=int(rows),
            now=now,
            timeline=timeline,
            params=params,
            version="0.9.24",
            agent="dev",
            model="sonnet",
        )
        started = time.perf_counter()
        lines = render_splash(variant, ctx)
        elapsed_ms = (time.perf_counter() - started) * 1000
        timing = f" {elapsed_ms:.1f}ms" if args.time else ""
        print(f"--- {variant.name} @ {at} phase={ctx.phase} p={ctx.p:.2f} tier={ctx.tier}{timing}")
        for line in lines:
            console.print(line)
        print("--- end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
