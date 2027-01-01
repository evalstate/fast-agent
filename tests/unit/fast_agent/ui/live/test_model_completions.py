"""Model mentions edit the draft; they do not activate providers or run commands."""

from __future__ import annotations

import io

import pytest
from textual.widgets import TextArea

from fast_agent.ui.live.draft_tokens import format_draft_pill
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.sheet_host import KeyEvent, layout_frame
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.widgets import LiveComposer
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.model_mentions import ModelMention
from fast_agent.ui.prompt.completion_adapter import (
    CompletionAdapter,
    CompletionQuery,
    completion_frame,
)
from fast_agent.ui.prompt.model_completion import ModelCompletionIndex

PLAN = ModelMention(
    "codexresponses.gpt-6.2-sol?reasoning=high", "Codex", "Sol · high", "Plan · OAuth", True, False
)
API = ModelMention(
    "responses.gpt-6.2-sol?reasoning=medium",
    "OpenAI",
    "Sol · medium",
    "$ Metered · API key",
    False,
    True,
)


def test_active_model_trigger_does_not_count_as_a_resource() -> None:
    draft = "Use ^m:sol"
    assert format_draft_pill(draft, cursor_offset=len(draft)) is None
    resource = "^m:s3://file"
    assert format_draft_pill(resource, cursor_offset=len(resource)) is not None


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    calls: list[tuple[str, ...]] = []

    def load(_index: ModelCompletionIndex, recent: tuple[str, ...]) -> tuple[ModelMention, ...]:
        calls.append(recent)
        return PLAN, API

    monkeypatch.setattr(ModelCompletionIndex, "_load", load)
    return calls


@pytest.mark.asyncio
async def test_model_completion_is_lazy_and_never_inserts_partial_provider(
    catalog: list[tuple[str, ...]],
) -> None:
    adapter = CompletionAdapter(recent_models=lambda: [PLAN.spec])
    for line in ("Use model sol", "not^m:sol", "!echo ^m:sol", "/model sol"):
        assert not any(c.model_spec for c in adapter.query(CompletionQuery(line))[0])
    assert not catalog

    for prefix in ("^model:", "^m:", "^delegate:"):
        before = f"Review this.\n{prefix}sol"
        candidates, _ = await adapter.refresh(CompletionQuery(before))
        assert {c.model_spec for c in candidates} == {PLAN.spec, API.spec}
        frame = completion_frame(candidates, 1, cols=80)
        assert frame.echo and API.spec in frame.echo
        if prefix == "^delegate:":
            assert frame.echo.startswith("Delegate to Herdr workers using ")
        rendered = "\n".join(row.plain for row, _ in layout_frame(frame, 80, 7))
        assert "Codex" in rendered and "OpenAI" in rendered
        assert "Plan" in rendered and "$ Metered" in rendered
        assert "^x i" in rendered
        draft, _ = adapter.apply_candidate(before, len(before), candidates, None)
        expected = (
            f"Delegate to Herdr workers using {PLAN.spec}: "
            if prefix == "^delegate:"
            else PLAN.spec + " "
        )
        assert draft == "Review this.\n" + expected
    assert catalog == [(PLAN.spec,)]


@pytest.mark.asyncio
async def test_workbench_inline_model_reference_and_snippet(
    catalog: list[tuple[str, ...]],
) -> None:
    app = WorkbenchApp()
    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one(LiveComposer)
        composer.set_text("Use model sol")
        await pilot.press("ctrl+space")
        await pilot.pause(0.15)
        assert composer.has_open_completion_menu()
        await pilot.press("down", "tab")
        assert composer.text == f"Use model {API.spec} "
        assert not app.store.recent_models

        composer.set_text("^delegate:sol")
        await pilot.pause()
        await pilot.press("tab")
        assert composer.text == f"Delegate to Herdr workers using {API.spec}: "
        assert not app.is_turn_active
        assert len(catalog) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["Draft line\n" * 20, "word " * 320])
async def test_fullscreen_completion_stays_near_caret_in_long_draft(
    catalog: list[tuple[str, ...]], prefix: str
) -> None:
    app = WorkbenchApp()
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one(LiveComposer)
        editor = composer.query_one(TextArea)
        hint = composer.query_one("#composer-hint")
        await app.completion_adapter.model_mentions.load()
        draft = prefix + "Use ^model:"
        composer.set_text(draft)
        await pilot.pause()

        assert hint.display and hint.region.y >= 0
        assert hint.region.bottom <= editor.cursor_screen_offset.y < 24
        assert editor.cursor_screen_offset.y - hint.region.bottom <= 2
        compact_height = editor.size.height
        await pilot.press("escape")
        await pilot.pause()
        assert not hint.display and editor.size.height > compact_height
        assert composer.text == draft and composer.get_caret() == len(draft)
        assert editor.cursor_screen_offset.y < 24


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["Draft line\n" * 20, "word " * 320])
async def test_scrollback_completion_stays_near_caret_in_long_draft(
    catalog: list[tuple[str, ...]], prefix: str
) -> None:
    adapter = CompletionAdapter()
    await adapter.model_mentions.load()
    session = StreamSession(
        SessionActivityStore(),
        completion_adapter=adapter,
        output_stream=io.StringIO(),
        cols=100,
        rows=24,
        no_color=True,
    )
    before = prefix + "Use ^model:"
    after = "\nKeep this too." * 10
    session.set_buffer(before + after, caret=len(before))
    session._redraw_now()

    rows = session.renderer._last_rendered_rows
    assert any("Codex" in line for line, _, _ in rows)
    menu_end = next(i for i, (line, _, _) in enumerate(rows) if "tab insert" in line)
    caret = next(i for i, (line, _, _) in enumerate(rows) if "^model:" in line)
    assert menu_end < caret
    assert sum(height for _, _, height in rows[menu_end + 1 : caret + 1]) <= 3
    await session.handle_event(KeyEvent("tab"))
    assert session.buffer == prefix + f"Use {PLAN.spec} " + after
