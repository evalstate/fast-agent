"""Behaviour contract for the ``wordmark`` splash variant."""

from __future__ import annotations

import pytest
from rich.cells import cell_len

from fast_agent.ui.live.splash.core import (
    COMMON_KNOBS,
    PALETTES,
    SplashParams,
    SplashTimeline,
    build_context,
    default_params,
    render_splash,
)
from fast_agent.ui.live.splash.variants.wordmark import TAGLINE, VARIANT

SIZES = [(116, 52), (116, 30), (80, 24), (62, 18), (60, 16), (200, 60), (140, 40), (200, 70)]
MOMENTS = ["enter:0.0", "enter:0.2", "enter:0.6", "enter:0.97", "idle:0.1", "idle:2.5", "idle:30"]
MOMENTS += ["exit:0.0", "exit:0.3", "exit:0.7", "exit:1.0"]


def _params(**overrides: float) -> SplashParams:
    params = default_params(VARIANT)
    params.values.update(overrides)
    return params


def _frame(cols: int, rows: int, moment: str, params: SplashParams) -> list[str]:
    phase, _, raw = moment.partition(":")
    value = float(raw)
    enter_s, exit_s = params["enter_s"], params["exit_s"]
    timeline = SplashTimeline(started_at=0.0)
    if phase == "enter":
        now = enter_s * value
    elif phase == "idle":
        now = enter_s + value
    else:
        timeline.exit_at = enter_s + 5.0
        now = timeline.exit_at + exit_s * value
    ctx = build_context(
        cols=cols, rows=rows, now=now, timeline=timeline, params=params,
        version="0.9.24", agent="dev", model="sonnet",
    )  # fmt: skip
    lines = render_splash(VARIANT, ctx)
    assert len(lines) == rows
    assert all(cell_len(line.plain) <= cols for line in lines)
    return [line.plain.rstrip() for line in lines]


def _ink(frame: list[str]) -> int:
    return sum(1 for line in frame for ch in line if not ch.isspace() and ch != "\u2800")


def _knob_sweep() -> list[dict[str, float]]:
    sweep: list[dict[str, float]] = [{}]
    for knob in VARIANT.knobs:
        sweep += [{knob.name: float(i)} for i in range(len(knob.choices))]
    sweep += [{"hints": 2.0}, {"density": 0.0}, {"density": 1.0}, {"scale": 0.5}, {"scale": 1.6}]
    return sweep


@pytest.mark.parametrize(("cols", "rows"), SIZES)
def test_frames_stay_in_bounds_for_every_knob_choice(cols: int, rows: int) -> None:
    for overrides in _knob_sweep():
        params = _params(**overrides)
        for moment in MOMENTS:
            _frame(cols, rows, moment, params)


def test_knob_names_do_not_clash_and_defaults_are_valid() -> None:
    params = default_params(VARIANT)
    names = [knob.name for knob in VARIANT.knobs]
    assert len(set(names)) == len(names)
    assert not set(names) & {knob.name for knob in COMMON_KNOBS}
    for knob in VARIANT.knobs:
        assert knob.choices and 0 <= params[knob.name] < len(knob.choices)


@pytest.mark.parametrize("entrance", [0, 1, 2])
def test_entrance_fills_in_and_exit_ends_empty(entrance: int) -> None:
    params = _params(entrance=entrance)
    inks = [_ink(_frame(116, 52, f"enter:{p}", params)) for p in (0.1, 0.4, 0.7, 0.999)]
    assert inks == sorted(inks) and inks[0] < inks[-1]
    settled = _ink(_frame(116, 52, "idle:30", params))
    assert inks[-1] >= settled * 0.97
    assert _ink(_frame(116, 52, "exit:0.5", params)) < settled
    assert _ink(_frame(116, 52, "exit:0.9", params)) == 0
    assert _ink(_frame(116, 52, "exit:1.0", params)) == 0


@pytest.mark.parametrize("layout", [0, 1])
def test_text_reveals_in_place(layout: int) -> None:
    params = _params(layout=layout, idle=0)
    settled = _frame(116, 52, "idle:30", params)
    late = _frame(116, 52, "enter:0.9", params)
    row = next(i for i, line in enumerate(settled) if TAGLINE in line)
    typed = late[row].strip().split("▌")[0]
    assert typed and TAGLINE.startswith(typed)
    assert late[row].index(typed) == settled[row].index(TAGLINE)
    for before, after in zip(late, settled, strict=True):
        assert not before.strip() or after.strip()


def test_motion_off_is_one_static_settled_frame() -> None:
    params = _params(motion=0, idle=2)
    timeline = SplashTimeline(started_at=0.0)
    frames = []
    for now in (0.0, 0.3, 4.0, 60.0):
        ctx = build_context(cols=116, rows=52, now=now, timeline=timeline, params=params)
        assert ctx.phase == "idle"
        frames.append([line.plain for line in render_splash(VARIANT, ctx)])
    assert all(frame == frames[0] for frame in frames)
    assert any(TAGLINE in line for line in frames[0])
    assert "▌" not in "".join(frames[0])


@pytest.mark.parametrize("idle", [0, 1, 2])
def test_idle_comes_to_rest(idle: int) -> None:
    params = _params(idle=idle)
    rest = _frame(116, 52, "idle:300", _params(idle=0))
    assert _frame(116, 52, "idle:7.0", params) == rest


def test_same_inputs_give_same_frame_and_seed_changes_scatter() -> None:
    params = _params(entrance=1)
    first = _frame(116, 52, "enter:0.3", params)
    _frame(80, 24, "idle:1", params)  # disturb the cache
    assert _frame(116, 52, "enter:0.3", params) == first
    assert _frame(116, 52, "enter:0.3", _params(entrance=1, seed=7)) != first


def test_every_palette_renders_with_palette_styles_only() -> None:
    for index, palette in enumerate(PALETTES):
        params = _params(palette=index, tone=2, density=1.0)
        timeline = SplashTimeline(started_at=0.0)
        ctx = build_context(cols=116, rows=52, now=10.0, timeline=timeline, params=params)
        allowed = {"", *palette.ink_styles, palette.key, palette.label, palette.muted}
        allowed |= {f"bold {palette.accent}", "bold", "dim", "default"}
        for line in render_splash(VARIANT, ctx):
            assert {str(span.style) for span in line.spans} <= allowed
