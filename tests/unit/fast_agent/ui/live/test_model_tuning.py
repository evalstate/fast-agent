from __future__ import annotations

import pytest

from fast_agent.config import CompactionSettings, Settings
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.ui.live import model_tuning
from fast_agent.ui.live.model_tuning import ModelTuning, cycle_effort
from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, TextEvent, layout_frame
from fast_agent.ui.model_picker_common import model_capabilities


@pytest.fixture(autouse=True)
def _default_compaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_tuning, "get_settings", Settings)


def test_cycle_wraps_and_preserves_qualified_spelling_and_exact_other_query() -> None:
    raw = "responses/gpt-5.4?ptc_names=pro%66ile&reason%69ng=off&web_search=on"
    caps = model_capabilities(raw)

    result = cycle_effort(raw, caps)
    assert result == "responses/gpt-5.4?ptc_names=pro%66ile&reason%69ng=none&web_search=on"
    assert cycle_effort(result, caps, -1) == raw
    assert cycle_effort(raw, None) == raw


def test_cycle_steps_from_alias_default_not_provider_default() -> None:
    raw = "astra?web_search=on"
    caps = model_capabilities(raw)

    assert cycle_effort(raw, caps) == "astra?web_search=on&reasoning=xhigh"
    assert cycle_effort(raw, caps, -1) == "astra?web_search=on&reasoning=medium"


def test_tune_previews_reasoning_window_and_compaction_and_applies() -> None:
    raw = "gpt54?web_search=on"
    tune = ModelTuning(raw, model_capabilities(raw))
    first_frame = tune.frame()

    assert first_frame.rows[first_frame.cursor].badge == "[medium]"
    assert first_frame.echo == raw
    assert "231,200 tokens (Auto)" in first_frame.status

    tune.handle(KeyEvent("right"))
    tune.handle(KeyEvent("tab"))
    tune.handle(PasteEvent("128k"))
    tune.handle(KeyEvent("down"))
    tune.handle(TextEvent("60%"))

    frame = tune.frame()
    assert frame.echo == "gpt54?web_search=on&reasoning=high&context_window=128k&compact_at=0.6"
    assert "76,800 tokens" in frame.status
    rendered = "\n".join(line.plain for line, _ in layout_frame(frame, 96, 14))
    assert frame.echo in rendered
    assert "76,800 tokens" in rendered
    assert "60.0%" in rendered
    applied = tune.handle(KeyEvent("enter"))
    assert applied is not None and applied.done and applied.result == frame.echo

    assert applied.result is not None
    config = ModelFactory.resolve_model_spec(applied.result).model_config
    assert config.context_window == 128_000
    assert config.compact_at is not None and config.compact_at.fraction == 0.6


def test_tune_validates_context_and_compaction_and_cancels() -> None:
    raw = "gpt54?context_window=128k"
    tune = ModelTuning(raw, model_capabilities(raw))
    tune.handle(KeyEvent("tab"))
    tune.handle(KeyEvent("ctrl+u"))
    tune.handle(TextEvent("64"))

    step = tune.handle(KeyEvent("enter"))
    assert step is not None and not step.done
    assert tune.frame().status_kind == "error"
    assert "at least 1,000" in tune.frame().status

    tune.handle(KeyEvent("ctrl+u"))
    tune.handle(TextEvent("1m"))
    assert "exceeds the model limit" in tune.frame().status
    tune.handle(KeyEvent("ctrl+u"))
    tune.handle(TextEvent("256k"))
    assert tune.frame().echo == "gpt54?context_window=256k"

    tune.handle(KeyEvent("down"))
    tune.handle(TextEvent("96"))
    assert "from 1 to 95" in tune.frame().status
    cancelled = tune.handle(KeyEvent("escape"))
    assert cancelled is not None and cancelled.done and cancelled.result is None


def test_tune_clears_compaction_override_and_uses_configured_auto_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(compaction=CompactionSettings(threshold=0.8))
    monkeypatch.setattr(model_tuning, "get_settings", lambda: settings)
    raw = "gpt54?compact_at=40%25&context_window=200k"
    tune = ModelTuning(raw, model_capabilities(raw))

    assert tune.frame().echo == raw
    assert "80,000 tokens" in tune.frame().status
    tune.handle(KeyEvent("focus_row", row_index=2))
    tune.handle(KeyEvent("ctrl+u"))
    assert tune.frame().echo == "gpt54?context_window=200k"
    assert "160,000 tokens (Auto)" in tune.frame().status


def test_tune_ephemeral_wire_id_and_validate_profile_without_registration() -> None:
    raw = "test-unlisted/edge-v2?temperature=0.2"
    tune = ModelTuning(raw, None, allow_profile=True)
    assert tune.frame().echo == raw

    tune.handle(TextEvent("64k"))
    tune.handle(KeyEvent("shift_tab"))
    tune.handle(TextEvent("not-a-real-profile"))
    assert "Unknown model profile" in tune.frame().status
    step = tune.handle(KeyEvent("enter"))
    assert step is not None and not step.done

    tune.handle(KeyEvent("ctrl+u"))
    tune.handle(PasteEvent("gpt-5.4"))
    expected = f"{raw}&context_window=64k&profile=gpt-5.4"
    assert tune.frame().echo == expected
    assert "54,400 tokens" in tune.frame().status
    applied = tune.handle(KeyEvent("enter"))
    assert applied is not None and applied.done and applied.result == expected


def test_unchanged_tuning_does_not_add_overrides() -> None:
    raw = "generic.wire-9b?context_window=131072&compact_at=90k&profile=gpt-5.4&ptc=on"
    tune = ModelTuning(raw, model_capabilities(raw))
    assert not any(row.label == "Model profile" for row in tune.frame().rows)
    applied = tune.handle(KeyEvent("enter"))
    assert applied is not None and applied.done and applied.result == raw


@pytest.mark.parametrize(("cols", "height"), [(34, 8), (30, 6)])
def test_tune_fits_each_focused_field_in_a_short_narrow_terminal(cols: int, height: int) -> None:
    raw = "gpt54?reasoning=off&context_window=128k&compact_at=0.6&profile=gpt-5.4"
    tune = ModelTuning(raw, model_capabilities(raw), allow_profile=True)
    rows = layout_frame(tune.frame(), cols, height, no_color=True)
    assert any("[off]" in line.plain for line, _ in rows)

    for text in ("128k", "60", "gpt-5.4"):
        tune.handle(KeyEvent("tab"))
        rendered = layout_frame(tune.frame(), cols, height, no_color=True)
        assert len(rendered) <= height
        assert any(caret and text in line.plain for line, caret in rendered)
