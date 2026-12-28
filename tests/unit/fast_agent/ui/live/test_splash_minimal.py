"""Behaviour tests for the minimal (bottom-left, small-face) splash variant."""

from __future__ import annotations

import pytest
from rich.cells import cell_len

from fast_agent.ui.live.splash.core import (
    SplashContext,
    SplashTimeline,
    build_context,
    default_params,
    render_splash,
)
from fast_agent.ui.live.splash.variants.minimal import VARIANT

SIZES = [(116, 50), (116, 12), (80, 24), (60, 16), (44, 20), (30, 10), (20, 4), (200, 60), (116, 3)]
MOMENTS = ["0.2", "0.9", "idle", "exit:0.5", "exit:0.99"]


def _ctx(cols: int, rows: int, at: str, **knobs: float) -> SplashContext:
    params = default_params(VARIANT)
    params.values.update(knobs)
    timeline = SplashTimeline(started_at=0.0)
    if at == "idle":
        now = params["enter_s"] + 3.0
    elif at.startswith("exit:"):
        timeline.exit_at = params["enter_s"] + 3.0
        now = timeline.exit_at + float(at[5:]) * params["exit_s"]
    else:
        now = float(at)
    return build_context(
        cols=cols,
        rows=rows,
        now=now,
        timeline=timeline,
        params=params,
        version="0.9.24",
        latest_version=str(knobs.get("_latest", "")),
    )


def _plain(ctx: SplashContext) -> list[str]:
    return [line.plain for line in render_splash(VARIANT, ctx)]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("at", MOMENTS)
@pytest.mark.parametrize("face", [0, 1, 2])
def test_frame_stays_inside_pane(size: tuple[int, int], at: str, face: int) -> None:
    cols, rows = size
    lines = _plain(_ctx(cols, rows, at, face=face, notice=2))
    assert len(lines) == rows
    assert all(cell_len(line) <= cols for line in lines)


def test_block_is_anchored_bottom_left_and_rest_is_dark() -> None:
    lines = _plain(_ctx(116, 50, "idle"))
    used = [i for i, line in enumerate(lines) if line.strip()]
    assert used[0] >= 50 - 16, "only the bottom rows may be used"
    assert used[-1] >= 50 - 3
    assert all(not line[70:].strip() for line in lines), "right side stays empty"


def test_shows_version_and_discovery_key_but_no_update_on_first_run() -> None:
    text = "\n".join(_plain(_ctx(116, 50, "idle", notice=1)))
    assert "0.9.24" in text
    assert "F1" in text and "all shortcuts" in text
    assert "available" not in text


def test_update_notice_names_the_new_version() -> None:
    params = default_params(VARIANT)
    ctx = build_context(
        cols=116,
        rows=50,
        now=10.0,
        timeline=SplashTimeline(),
        params=params,
        version="0.9.24",
        latest_version="0.9.30",
        update_command="uv tool install -U fast-agent-mcp",
    )
    text = "\n".join(line.plain for line in render_splash(VARIANT, ctx))
    assert "0.9.30 available" in text
    assert "uv tool install -U fast-agent-mcp" in text


def test_narrow_pane_keeps_name_version_and_shortcuts_key() -> None:
    text = "\n".join(_plain(_ctx(40, 12, "idle")))
    assert "0.9.24" in text
    assert "F1" in text


def test_exit_ends_empty_and_layout_does_not_shift() -> None:
    assert not "".join(_plain(_ctx(116, 50, "exit:0.99"))).strip()
    rest = _plain(_ctx(116, 50, "idle"))
    entering = _plain(_ctx(116, 50, "1.3"))
    first = next(i for i, line in enumerate(rest) if line.strip())
    assert all(not line.strip() for line in entering[: first - 2])


def test_motion_off_is_the_rest_frame_and_deterministic() -> None:
    still = _plain(_ctx(116, 50, "0.1", motion=0))
    assert still == _plain(_ctx(116, 50, "idle"))
    assert _plain(_ctx(116, 50, "0.6")) == _plain(_ctx(116, 50, "0.6"))


def test_linger_auto_dismisses() -> None:
    params = default_params(VARIANT)
    params.values["linger_s"] = 2
    ctx = build_context(
        cols=116,
        rows=50,
        now=params["enter_s"] + 2 + params["exit_s"] + 0.2,
        timeline=SplashTimeline(),
        params=params,
        version="0.9.24",
    )
    assert not "".join(line.plain for line in render_splash(VARIANT, ctx)).strip()
