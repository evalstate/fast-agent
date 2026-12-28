"""Contract tests for the ``logo`` splash variant (chevron tile app icon)."""

from __future__ import annotations

import pytest
from rich.cells import cell_len

from fast_agent.ui.live.splash.core import (
    COMMON_KNOBS,
    SplashParams,
    SplashTimeline,
    SplashVariant,
    build_context,
    default_params,
    render_splash,
)
from fast_agent.ui.live.splash.variants.logo import VARIANT

SIZES = [(116, 52), (116, 30), (80, 24), (62, 18), (60, 16), (200, 60), (140, 40), (91, 70)]
# seconds since start, or ("exit", progress)
MOMENTS: list[float | tuple[str, float]] = [
    0.0,
    0.3,
    0.9,
    1.19,
    2.2,
    4.0,
    ("exit", 0.0),
    ("exit", 0.5),
    ("exit", 0.97),
]


def _params(**overrides: float) -> SplashParams:
    params = default_params(VARIANT)
    params.values.update(overrides)
    return params


def _frame(
    cols: int, rows: int, moment: float | tuple[str, float], params: SplashParams
) -> list[str]:
    timeline = SplashTimeline(started_at=0.0)
    if isinstance(moment, tuple):
        timeline.exit_at = params["enter_s"] + 3.0
        now = timeline.exit_at + moment[1] * params["exit_s"]
    else:
        now = moment
    ctx = build_context(
        cols=cols,
        rows=rows,
        now=now,
        timeline=timeline,
        params=params,
        version="0.9.24",
        agent="dev",
        model="sonnet",
    )
    return [line.plain for line in render_splash(VARIANT, ctx)]


def _ink(lines: list[str]) -> int:
    return sum(1 for line in lines for ch in line if not ch.isspace() and ch != "\u2800")


def _choice_combos() -> list[dict[str, float]]:
    combos: list[dict[str, float]] = []
    for knob in VARIANT.knobs:
        if knob.choices:
            combos += [{knob.name: float(i)} for i in range(len(knob.choices))]
    combos += [{"hints": 1.0}, {"hints": 2.0}, {"scale": 0.5}, {"scale": 1.6}, {"weight": 1.4}]
    combos += [{"tile": 4.0, "layout": 2.0}, {"tile": 2.0, "entrance": 1.0, "leave": 1.0}]
    return combos


def test_variant_satisfies_the_contract() -> None:
    assert isinstance(VARIANT, SplashVariant)
    assert VARIANT.name == "logo"
    names = [knob.name for knob in VARIANT.knobs]
    assert 3 <= len(names) <= 6
    assert not set(names) & {knob.name for knob in COMMON_KNOBS}
    assert any(knob.name == "idle" for knob in VARIANT.knobs)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("overrides", _choice_combos(), ids=str)
def test_frames_stay_inside_the_pane(size: tuple[int, int], overrides: dict[str, float]) -> None:
    cols, rows = size
    params = _params(**overrides)
    for moment in MOMENTS:
        lines = _frame(cols, rows, moment, params)
        assert len(lines) == rows
        assert max(cell_len(line) for line in lines) <= cols


@pytest.mark.parametrize("leave", [0.0, 1.0])
@pytest.mark.parametrize("tile", [0.0, 2.0, 4.0])
@pytest.mark.parametrize("size", [(116, 52), (80, 24)])
def test_exit_ends_empty(size: tuple[int, int], tile: float, leave: float) -> None:
    params = _params(tile=tile, leave=leave)
    settled = _ink(_frame(*size, 4.0, params))
    assert settled > 100
    assert _ink(_frame(*size, ("exit", 0.97), params)) <= settled * 0.02
    assert _ink(_frame(*size, ("exit", 1.0), params)) == 0


@pytest.mark.parametrize("entrance", [0.0, 1.0, 2.0])
def test_entrance_starts_empty_and_lands_on_the_resting_frame(entrance: float) -> None:
    params = _params(entrance=entrance, idle=3.0)
    assert _ink(_frame(116, 52, 0.0, params)) == 0
    assert _frame(116, 52, 1.2, params) == _frame(116, 52, 3.0, params)


@pytest.mark.parametrize("size", [(116, 52), (80, 24)])
def test_layout_does_not_shift_between_phases(size: tuple[int, int]) -> None:
    params = _params(idle=3.0)
    settled = _frame(*size, 4.0, params)
    for moment in (0.5, 1.0, ("exit", 0.2)):
        for line, rest in zip(_frame(*size, moment, params), settled, strict=True):
            # Text reveals in place: whatever is already shown sits where it will rest.
            for ch, final in zip(line, rest, strict=False):
                if ch.isascii() and not ch.isspace():
                    assert ch == final


def test_resting_layout_survives_art_cache_eviction() -> None:
    params = _params(idle=3.0)
    expected = _frame(80, 24, 4.0, params)
    _frame(116, 52, 4.0, params)
    # Render enough distinct entrances to evict both rasters without replacing
    # their resting frames. Neither old frame should leak into a new layout.
    for seed in range(24):
        _frame(62, 18, 0.5, _params(seed=float(seed)))
    assert _frame(80, 24, 4.0, params) == expected


def test_motion_off_is_one_static_frame() -> None:
    for idle in (0.0, 1.0, 2.0, 3.0):
        params = _params(motion=0.0, idle=idle)
        first = _frame(116, 52, 0.0, params)
        assert _ink(first) > 100
        assert first == _frame(116, 52, 0.7, params) == _frame(116, 52, 9.3, params)


def test_idle_loop_rests_between_pulses_and_still_never_moves() -> None:
    chase = _params()
    rest = _frame(116, 52, 1.2 + 5.0, chase)
    assert _frame(116, 52, 1.2 + 2.0, chase) != rest  # mid-pulse
    assert _frame(116, 52, 1.2 + 6.0, chase) == rest
    still = _params(idle=3.0)
    assert {tuple(_frame(116, 52, 1.2 + t / 4, still)) for t in range(40)} == {tuple(rest)}


def test_equal_inputs_render_identically() -> None:
    for moment in MOMENTS:
        assert _frame(116, 52, moment, _params()) == _frame(116, 52, moment, _params())
    assert _frame(116, 52, 0.6, _params(seed=1.0, entrance=2.0)) != _frame(
        116, 52, 0.6, _params(seed=2.0, entrance=2.0)
    )


def test_tile_knob_changes_the_art_and_product_name_is_lowercase() -> None:
    frames = {tuple(_frame(116, 52, 4.0, _params(tile=float(i)))) for i in range(5)}
    assert len(frames) == 5
    text = "\n".join(_frame(116, 52, 4.0, _params()))
    assert "fast-agent" in text
    assert "The harness your model deserves." in text
