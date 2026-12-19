"""Model mentions edit the draft; they do not activate providers or run commands."""

from __future__ import annotations

import pytest

from fast_agent.ui.live.draft_tokens import format_draft_pill
from fast_agent.ui.live.sheet_host import layout_frame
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
