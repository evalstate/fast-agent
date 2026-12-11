"""Contract tests for the ``atomic`` splash variant (frame bounds, phases, determinism)."""

from __future__ import annotations

import pytest
from rich.cells import cell_len

from fast_agent.ui.live.splash.core import (
    COMMON_KNOBS,
    SplashTimeline,
    SplashVariant,
    build_context,
    default_params,
    render_splash,
)
from fast_agent.ui.live.splash.variants.atomic import VARIANT

SIZES = [(60, 16), (62, 18), (80, 24), (116, 30), (116, 52), (140, 40), (200, 60)]
# (seconds since start, exit requested at) — enter, idle, mid-ratchet, exit, exit during enter.
MOMENTS = [(0.0, None), (0.3, None), (0.9, None), (4.0, None), (6.5, None), (8.2, 8.0), (0.7, 0.6)]


def _frame(
    cols: int, rows: int, now: float, exit_at: float | None = None, **knobs: float
) -> list[str]:
    params = default_params(VARIANT)
    params.values.update(knobs)
    timeline = SplashTimeline(started_at=0.0, exit_at=exit_at)
    ctx = build_context(
        cols=cols, rows=rows, now=now, timeline=timeline, params=params,
        version="0.9.24", agent="dev", model="sonnet",
    )  # fmt: skip
    lines = VARIANT.render(ctx)
    assert len(lines) <= rows
    assert all(cell_len(line.plain) <= cols for line in lines)
    return [line.plain.rstrip() for line in render_splash(VARIANT, ctx)]


def _ink(frame: list[str]) -> int:
    return sum(1 for line in frame for ch in line if not ch.isspace())


def test_variant_contract() -> None:
    assert isinstance(VARIANT, SplashVariant)
    assert VARIANT.name == "atomic"
    names = [knob.name for knob in VARIANT.knobs]
    assert 3 <= len(names) <= 6
    assert not set(names) & {knob.name for knob in COMMON_KNOBS}
    for knob in VARIANT.knobs:
        assert knob.lo <= knob.default <= knob.hi


@pytest.mark.parametrize(("cols", "rows"), SIZES)
@pytest.mark.parametrize(("now", "exit_at"), MOMENTS)
def test_frames_stay_in_bounds(cols: int, rows: int, now: float, exit_at: float | None) -> None:
    frame = _frame(cols, rows, now, exit_at)
    assert len(frame) == rows


@pytest.mark.parametrize(
    "knob", [knob for knob in VARIANT.knobs if knob.choices], ids=lambda k: k.name
)
@pytest.mark.parametrize(("cols", "rows"), [(62, 18), (116, 52)])
def test_every_choice_renders(knob, cols: int, rows: int) -> None:
    for value in range(len(knob.choices)):
        for now, exit_at in MOMENTS:
            _frame(cols, rows, now, exit_at, **{knob.name: value})


@pytest.mark.parametrize(
    "extreme", [{"scale": 0.5}, {"scale": 1.6}, {"density": 0.0}, {"density": 1.0}, {"hints": 2}]
)
@pytest.mark.parametrize(("cols", "rows"), SIZES)
def test_common_knob_extremes_stay_in_bounds(
    extreme: dict[str, float], cols: int, rows: int
) -> None:
    assert _ink(_frame(cols, rows, 4.0, **extreme)) > 0


@pytest.mark.parametrize(("cols", "rows"), SIZES)
def test_exit_ends_empty(cols: int, rows: int) -> None:
    settled = _ink(_frame(cols, rows, 5.0))
    half = _ink(_frame(cols, rows, 5.0 + 0.2, 5.0))
    last = _ink(_frame(cols, rows, 5.0 + 0.4 * 0.9, 5.0))
    assert settled > half > last
    assert last <= 4


def test_entrance_starts_empty_and_settles() -> None:
    assert _ink(_frame(116, 52, 0.0)) == 0
    assert _frame(116, 52, 1.2) == _frame(116, 52, 1.2 + 0.05, idle=0)


def test_hints_reveal_in_place() -> None:
    settled = _frame(116, 52, 4.0, idle=0)
    row = next(i for i, line in enumerate(settled) if "all shortcuts" in line)
    start = settled[row].index("type to begin")
    end = settled[row].index("quit") + 4
    partial = _frame(116, 52, 1.1)[row][start:end].rstrip()
    assert partial
    assert partial != settled[row][start:end]
    assert settled[row][start:end].startswith(partial)


def test_motion_off_is_static() -> None:
    first = _frame(116, 52, 0.0, motion=0)
    assert _ink(first) > 0
    assert first == _frame(116, 52, 6.5, motion=0) == _frame(116, 52, 40.0, motion=0)


def test_idle_off_is_static_and_idle_loop_is_calm() -> None:
    assert _frame(116, 52, 3.0, idle=0) == _frame(116, 52, 6.5, idle=0)
    rest = _frame(116, 52, 3.0, idle=0)
    # twinkle only: a frame differs from rest on a handful of rows at most
    for now in (3.0, 4.3, 7.7, 11.1):
        moving = _frame(116, 52, now, idle=1)
        assert sum(a != b for a, b in zip(rest, moving, strict=True)) <= 8


def test_ratchet_lands_on_itself() -> None:
    # enter 1.2s + pause 5s + 0.64s turn: mid-turn differs, the landed pose is identical
    rest = _frame(116, 52, 2.0, idle=2)
    assert _frame(116, 52, 1.2 + 5.3, idle=2) != rest
    assert _frame(116, 52, 1.2 + 5.7, idle=2) == rest


def test_deterministic_and_seeded() -> None:
    assert _frame(116, 52, 0.7) == _frame(116, 52, 0.7)
    assert _frame(116, 52, 4.0, seed=1) != _frame(116, 52, 4.0, seed=2)
