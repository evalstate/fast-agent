import pytest
from rich.text import Text
from textual.widgets import Static

from scripts import startup_static_demo as demo
from scripts.startup_static_demo import StaticDemo, comparison


def test_comparison_has_a_blank_line_between_previews() -> None:
    lines = comparison(7, 0).plain.splitlines()
    current = next(i for i, line in enumerate(lines) if line.startswith("Previous"))
    assert lines[current + 1] == ""
    assert lines[current + 2].startswith("Ramp")


def _content(app: StaticDemo, selector: str) -> str:
    content = app.query_one(selector, Static).content
    assert isinstance(content, Text)
    return content.plain


@pytest.mark.asyncio
async def test_keyboard_controls_scrub_pause_and_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 0.0
    monkeypatch.setattr(demo, "monotonic", lambda: now)
    app = StaticDemo(duration=12, cells=7)
    async with app.run_test() as pilot:
        assert "0.00s  ·  connecting" in _content(app, "#preview")
        await pilot.press("right", "right", "left")
        assert "1.00s  ·  paused" in _content(app, "#preview")
        now = 10
        await pilot.press("space")
        assert "1.00s  ·  connecting" in _content(app, "#preview")
        now = 12
        await pilot.press("space")
        assert "3.00s  ·  paused" in _content(app, "#preview")
        await pilot.press("r")
        assert "0.00s  ·  connecting" in _content(app, "#preview")


@pytest.mark.asyncio
async def test_keyboard_controls_tune_the_proposal_and_reset() -> None:
    app = StaticDemo(duration=12, cells=7)
    async with app.run_test() as pilot:
        await pilot.press("space", "plus", "down", "minus", "down", "equals_sign", "w")
        preview = _content(app, "#preview")
        assert "35% through 2.5s → ramp to 70% at 9s" in preview
        assert "4 cells" in _content(app, "#tuning")
        await pilot.press("up", "up", "up", "minus")
        assert "Startup duration 11s" in _content(app, "#tuning")
        await pilot.press("r")
        assert "35% through 2.5s" in _content(app, "#preview")
        await pilot.press("d")
        assert "30% through 2s → ramp to 75% at 9s" in _content(app, "#preview")
        assert "7 cells" in _content(app, "#tuning")
        assert "Startup duration 12s" in _content(app, "#tuning")
