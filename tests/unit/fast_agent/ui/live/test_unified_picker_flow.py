"""Exercise picker boundaries shared by startup, Switch, and Insert."""

from pathlib import Path

import pytest

from fast_agent.constants import FAST_AGENT_RUNTIME_HOME
from fast_agent.llm.model_selection import CatalogModelEntry
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.model_picker_sheet import ModelPickerSheet
from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, TextEvent, layout_frame
from fast_agent.ui.model_picker_common import ModelPickerSnapshot, ProviderOption
from fast_agent.ui.model_picker_state import ModelPickerController

PLAN = "codexresponses.gpt-6.2-sol?reasoning=high"
API = "responses.gpt-6.2-sol?reasoning=medium"


def _sheet(*, insert: bool = False, start: Path | None = None) -> ModelPickerSheet:
    snapshot = ModelPickerSnapshot(
        providers=tuple(
            ProviderOption(
                provider=provider,
                active=True,
                credential_label="api key",
                curated_entries=(CatalogModelEntry(alias="sol", model=model, current=True),),
            )
            for provider, model in [(Provider.RESPONSES, API), (Provider.CODEX_RESPONSES, PLAN)]
        ),
        config_payload={},
    )
    controller = ModelPickerController(
        snapshot, unified=True, start_path=start, recent_models=(API,)
    )
    return ModelPickerSheet(controller, insert=insert, show_detail=False)


def _screen(sheet: ModelPickerSheet) -> str:
    return "\n".join(line.plain for line, _ in layout_frame(sheet.frame(), 110, 25))


def test_filter_preserves_route_while_editing_and_tuning() -> None:
    sheet = _sheet()
    screen = _screen(sheet)
    assert screen.index("Recent") < screen.index("$ Metered") < screen.index("Available")
    sheet.handle(TextEvent("sl"))
    sheet.handle(KeyEvent("left"))
    sheet.handle(TextEvent("o"))
    assert sheet.frame().query == "sol" and sheet.frame().query_caret == 2
    assert sheet.frame().echo == PLAN
    sheet.handle(KeyEvent("f4"))
    assert sheet.frame().query == "sol" and sheet.frame().active_tab == 1
    sheet.handle(KeyEvent("shift_tab"))
    sheet.handle(KeyEvent("f2"))
    assert "[high]" in _screen(sheet)
    sheet.handle(KeyEvent("f6"))
    assert sheet.frame().echo == PLAN.replace("high", "xhigh")
    sheet.handle(KeyEvent("shift_f6"))
    assert sheet.frame().echo == PLAN
    sheet.handle(KeyEvent("ctrl_x"))
    sheet.handle(TextEvent("6"))
    sheet.handle(KeyEvent("f3"))
    sheet.handle(KeyEvent("down"))
    sheet.handle(TextEvent("128k"))
    sheet.handle(KeyEvent("escape"))
    assert sheet.frame().echo == PLAN.replace("high", "xhigh")
    sheet.handle(KeyEvent("down"))
    assert sheet.frame().echo == API
    sheet.handle(KeyEvent("up"))
    sheet.handle(KeyEvent("f3"))
    for text in ("128k", "70"):
        sheet.handle(KeyEvent("down"))
        sheet.handle(TextEvent(text))
    applied = sheet.handle(KeyEvent("enter"))
    assert applied and not applied.done
    expected = PLAN.replace("high", "xhigh") + "&context_window=128k&compact_at=0.7"
    assert sheet.frame().echo == expected
    assert "70% of context (89,600 tokens)" in _screen(sheet)
    step = sheet.handle(KeyEvent("enter"))
    assert step and step.done and step.result and step.result.resolved_model == expected


@pytest.mark.parametrize("prefix", ["", "--model-url ", "--model-url="])
def test_endpoint_paste_over_filter_is_private_and_requires_confirmation(prefix: str) -> None:
    sheet = _sheet()
    sheet.handle(TextEvent("sol"))
    step = sheet.handle(PasteEvent(prefix + "https://user:hidden@example.test?token=secret"))
    assert step and not step.done and step.effect is None
    assert "Endpoint URL" in _screen(sheet)
    assert "hidden" not in _screen(sheet) and "secret" not in _screen(sheet)
    sheet.handle(KeyEvent("escape"))
    assert sheet.frame().query == "sol"
    sheet.handle(PasteEvent("--model-url https://example.test --MODEL-AUTH bearer:hidden"))
    assert "hidden" not in _screen(sheet) and sheet.frame().query == "sol"


def test_typed_endpoint_transfers_to_connect_before_credentials() -> None:
    sheet = _sheet()
    for char in "https://example.test?token=hidden":
        sheet.handle(TextEvent(char))
    assert "Endpoint URL" in _screen(sheet)
    assert "hidden" not in _screen(sheet)
    sheet.handle(KeyEvent("escape"))
    assert not sheet.frame().query


def test_confirm_save_is_not_confirm_insert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(FAST_AGENT_RUNTIME_HOME, raising=False)
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    sheet = _sheet(insert=True, start=tmp_path)
    sheet.handle(TextEvent("sol"))
    sheet.handle(KeyEvent("ctrl_s"))
    sheet.handle(KeyEvent("ctrl_u"))
    sheet.handle(TextEvent("lab-test"))
    assert not list(tmp_path.rglob("lab-test.yaml"))
    saved = sheet.handle(KeyEvent("enter"))
    assert saved and not saved.done
    assert list(tmp_path.rglob("lab-test.yaml")) == [
        tmp_path / ".fast-agent" / "model-overlays" / "lab-test.yaml"
    ]
    step = sheet.handle(KeyEvent("enter"))
    assert step and step.done and step.result and step.result.resolved_model == "lab-test"
