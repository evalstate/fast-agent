"""Contract tests for the ``splash`` start-up variant (tilted wordmark on a burst)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from rich.cells import cell_len

from fast_agent.ui.live.splash.core import (
    COMMON_KNOBS,
    SplashTimeline,
    SplashVariant,
    build_context,
    default_params,
)
from fast_agent.ui.live.splash.variants.splash import TAGLINE, VARIANT

if TYPE_CHECKING:
    from rich.text import Text

    from fast_agent.ui.live.splash.core import SplashContext

SIZES = [(116, 52), (116, 30), (80, 24), (62, 18), (60, 16), (200, 60), (140, 40), (200, 70)]
ENTER_S = 1.8
BRAILLE_BLANK = "\u2800"


def _ctx(
    cols: int,
    rows: int,
    now: float,
    *,
    exit_at: float | None = None,
    **knobs: float,
) -> SplashContext:
    params = default_params(VARIANT)
    params.values.update(knobs)
    timeline = SplashTimeline(started_at=0.0, exit_at=exit_at)
    return build_context(
        cols=cols, rows=rows, now=now, timeline=timeline, params=params, version="0.9.24"
    )


def _plain(lines: list[Text]) -> list[str]:
    return [line.plain for line in lines]


def _ink(lines: list[Text]) -> int:
    """Count of visible (non-blank) cells."""
    return sum(1 for line in lines for ch in line.plain if ch not in (" ", BRAILLE_BLANK))


def _spans(lines: list[Text]) -> list[list[tuple[int, int, str]]]:
    return [[(s.start, s.end, str(s.style)) for s in line.spans] for line in lines]


def test_variant_satisfies_the_contract() -> None:
    assert isinstance(VARIANT, SplashVariant)
    assert VARIANT.name == "splash"
    names = [knob.name for knob in VARIANT.knobs]
    assert 3 <= len(names) <= 6
    assert not set(names) & {knob.name for knob in COMMON_KNOBS}
    assert default_params(VARIANT)["enter_s"] == ENTER_S


@pytest.mark.parametrize(("cols", "rows"), SIZES)
def test_frames_stay_inside_the_pane_through_every_phase(cols: int, rows: int) -> None:
    moments: list[tuple[float, float | None]] = [
        (0.0, None),
        (0.3, None),
        (0.8, None),
        (1.4, None),
        (4.0, None),
        (5.1, 5.0),
        (5.3, 5.0),
        (5.39, 5.0),
    ]
    for now, exit_at in moments:
        lines = VARIANT.render(_ctx(cols, rows, now, exit_at=exit_at))
        assert len(lines) <= rows
        assert max(cell_len(text) for text in _plain(lines)) <= cols


def test_compact_splash_keeps_shortcut_help_on_one_line() -> None:
    lines = VARIANT.render(_ctx(60, 16, 4.0))
    assert any("? / F1 all shortcuts" in line.plain for line in lines)


@pytest.mark.parametrize(("cols", "rows"), [(116, 52), (62, 18), (200, 70)])
def test_every_style_choice_renders_within_bounds(cols: int, rows: int) -> None:
    for knob in VARIANT.knobs:
        if not knob.choices:
            continue
        for value in range(len(knob.choices)):
            for now in (0.5, 4.0):
                lines = VARIANT.render(_ctx(cols, rows, now, **{knob.name: value}))
                assert len(lines) <= rows
                assert max(cell_len(text) for text in _plain(lines)) <= cols
                assert _ink(lines) > 0


@pytest.mark.parametrize(("cols", "rows"), [(116, 52), (80, 24), (62, 18)])
def test_layout_does_not_shift_between_phases(cols: int, rows: int) -> None:
    idle = VARIANT.render(_ctx(cols, rows, 6.0))
    entering = VARIANT.render(_ctx(cols, rows, 1.7))
    exiting = VARIANT.render(_ctx(cols, rows, 5.04, exit_at=5.0))
    assert len(idle) == len(entering) == len(exiting)
    row = next(i for i, text in enumerate(_plain(idle)) if TAGLINE in text)
    column = _plain(idle)[row].index(TAGLINE)
    for frame in (entering, exiting):
        text = _plain(frame)[row]
        assert text.strip() and TAGLINE.startswith(text.strip().rstrip("█"))
        assert len(text) - len(text.lstrip()) == column


def test_entrance_starts_empty_and_settles_on_the_idle_frame() -> None:
    first = VARIANT.render(_ctx(116, 52, 0.0))
    settled = VARIANT.render(_ctx(116, 52, ENTER_S + 2.0, idle=0))
    assert _ink(first) == 0
    assert any(TAGLINE in text for text in _plain(settled))
    assert _ink(settled) > 1000


@pytest.mark.parametrize(("cols", "rows"), [(116, 52), (62, 18)])
def test_exit_thins_out_and_ends_empty(cols: int, rows: int) -> None:
    exit_s = default_params(VARIANT)["exit_s"]
    counts = [
        _ink(VARIANT.render(_ctx(cols, rows, 5.0 + exit_s * p, exit_at=5.0)))
        for p in (0.0, 0.3, 0.6, 0.85, 0.97)
    ]
    assert counts == sorted(counts, reverse=True)
    assert counts[2] < counts[0] * 0.5
    assert counts[-1] == 0


def test_reduced_motion_is_one_static_complete_frame() -> None:
    frames = [VARIANT.render(_ctx(116, 52, now, motion=0, idle=2)) for now in (0.0, 0.7, 9.3, 60.0)]
    assert all(_plain(frame) == _plain(frames[0]) for frame in frames)
    assert any(TAGLINE in text for text in _plain(frames[0]))
    assert not any("█" in text for text in _plain(frames[0]))


def test_idle_off_holds_still_and_default_idle_only_moves_sparkles() -> None:
    held = [VARIANT.render(_ctx(116, 52, ENTER_S + t, idle=0)) for t in (2.5, 3.1, 7.2, 14.4)]
    assert all(_plain(frame) == _plain(held[0]) for frame in held)

    twinkling = [VARIANT.render(_ctx(116, 52, ENTER_S + 2.0 + i / 10)) for i in range(60)]
    changed = [
        sum(a != b for a, b in zip(_plain(frame), _plain(held[0]), strict=True))
        for frame in twinkling
    ]
    assert max(changed) > 0  # something twinkles ...
    assert max(changed) <= 8  # ... but only a sparkle's worth of rows


def test_equal_inputs_give_equal_frames() -> None:
    for now, exit_at in ((0.6, None), (1.1, None), (4.0, None), (5.2, 5.0)):
        a = VARIANT.render(_ctx(116, 52, now, exit_at=exit_at))
        VARIANT.render(_ctx(80, 24, 0.9))  # unrelated frame in between must not leak state
        b = VARIANT.render(_ctx(116, 52, now, exit_at=exit_at))
        assert _plain(a) == _plain(b)
        assert _spans(a) == _spans(b)


def test_palette_changes_colour_but_never_the_dots() -> None:
    frames = [VARIANT.render(_ctx(116, 52, 4.0, idle=0, palette=i)) for i in range(5)]
    assert all(_plain(frame) == _plain(frames[0]) for frame in frames)
    assert _spans(frames[0]) != _spans(frames[4])
    styles = {style for frame in frames for line in _spans(frame) for _, _, style in line}
    assert not any("#" in style or "rgb" in style or " on " in style for style in styles)


def test_density_sets_the_sparkle_count_and_scale_shrinks_the_art() -> None:
    bare = _ink(VARIANT.render(_ctx(140, 44, 4.0, idle=0, density=0.0)))
    busy = _ink(VARIANT.render(_ctx(140, 44, 4.0, idle=0, density=1.0)))
    small = _ink(VARIANT.render(_ctx(140, 44, 4.0, idle=0, scale=0.6)))
    normal = _ink(VARIANT.render(_ctx(140, 44, 4.0, idle=0)))
    assert bare < normal < busy
    assert small < normal
