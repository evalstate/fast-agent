"""Exercise picker boundaries shared by startup, Switch, and Insert."""

from pathlib import Path

import pytest

from fast_agent.constants import FAST_AGENT_RUNTIME_HOME
from fast_agent.llm import model_overlays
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
    controller = ModelPickerController(snapshot, start_path=start, recent_models=(API,))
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
    assert sheet.frame().query == "sol"
    assert sheet.controller.active_tab.label == "My Models"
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


def test_my_models_actions_work_without_saved_models_and_stay_during_search() -> None:
    sheet = _sheet()
    sheet.handle(KeyEvent("tab"))
    screen = _screen(sheet)
    assert "paste a URL" in screen
    assert "from Ready" in screen and "Ctrl+S" in screen
    assert sheet.frame().cursor == 0
    sheet.handle(KeyEvent("enter"))
    assert "Endpoint URL" in _screen(sheet)
    sheet.handle(KeyEvent("escape"))
    sheet.handle(TextEvent("missing"))
    assert len(sheet.frame().rows) == 1
    assert "+ Connect to endpoint…" in _screen(sheet)
    step = sheet.handle(KeyEvent("enter"))
    assert not (step and step.done) and "Endpoint URL" not in _screen(sheet)
    sheet.handle(KeyEvent("ctrl_u"))
    sheet.handle(TextEvent("responses.example"))
    assert sheet.frame().rows[1].section == "Use this model"
    assert sheet.frame().echo == "responses.example"
    sheet.handle(KeyEvent("escape"))
    sheet.handle(TextEvent("+"))
    assert "Endpoint URL" in _screen(sheet)


def test_tune_save_as_focuses_a_new_copy_without_changing_the_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(FAST_AGENT_RUNTIME_HOME, raising=False)
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    sheet = _sheet(start=tmp_path)
    sheet.handle(TextEvent("sol"))
    sheet.handle(KeyEvent("f3"))
    sheet.handle(KeyEvent("right"))
    preview = sheet.frame().echo
    assert preview and "xhigh" in preview
    sheet.handle(KeyEvent("ctrl_s"))
    assert sheet.frame().title == "Save as…"
    sheet.handle(KeyEvent("escape"))
    assert sheet.frame().echo == preview
    assert not list(tmp_path.rglob("*.yaml"))
    for name in ("review-one", "review-two"):
        sheet.handle(KeyEvent("ctrl_s"))
        sheet.handle(KeyEvent("ctrl_u"))
        sheet.handle(TextEvent(name))
        step = sheet.handle(KeyEvent("enter"))
        assert step and not step.done
        frame = sheet.frame()
        assert frame.tabs[frame.active_tab].label == "My Models"
        assert frame.rows[frame.cursor].section == "Saved"
        assert name in frame.rows[frame.cursor].label
        if name == "review-one":
            first = next(tmp_path.rglob("review-one.yaml"))
            original = first.read_text()
            assert "xhigh" in original
            sheet.handle(KeyEvent("f2"))
            assert "[xhigh]" in _screen(sheet)
            sheet.handle(KeyEvent("f3"))
            sheet.handle(KeyEvent("left"))
    assert first.read_text() == original
    sheet.handle(TextEvent("review-one"))
    assert sheet.frame().cursor == 1
    sheet.handle(KeyEvent("up"))
    sheet.handle(KeyEvent("ctrl_s"))
    assert sheet.frame().cursor == 0 and "Save as…" not in _screen(sheet)
    sheet.handle(KeyEvent("down"))
    assert sheet.frame().echo == "review-one"
    sheet.handle(KeyEvent("shift_tab"))
    assert "review-one" in _screen(sheet)


def test_saved_and_session_models_have_distinct_sections_and_hit_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_overlays, "_EPHEMERAL_MODEL_OVERLAYS", {})
    temporary = model_overlays.LoadedModelOverlay(
        model_overlays.ModelOverlayManifest(
            name="lab-now", provider=Provider.GENERIC, model="qwen"
        ),
        Path("<model-url>"),
    )
    model_overlays.register_ephemeral_model_overlay(temporary)
    group = ProviderOption(
        None,
        True,
        tuple(
            CatalogModelEntry(alias=name, model="generic.qwen") for name in ("lab-now", "lab-saved")
        ),
        key="overlays",
        overlay_group=True,
    )
    controller = ModelPickerController(ModelPickerSnapshot((group,), {}))
    sheet = ModelPickerSheet(controller, show_detail=False)
    sheet.handle(KeyEvent("tab"))
    screen = _screen(sheet)
    columns = [
        line.index(value)
        for line in screen.splitlines()
        for value in ("localhost:9931", "lab-saved", "lab-now")
        if value in line
    ]
    assert len(columns) == 3 and len(set(columns)) == 1
    sheet.handle(TextEvent("lab"))
    frame = sheet.frame()
    assert [r.section for r in frame.rows[1:]] == ["Saved", "This session"]
    assert frame.cursor == 1 and frame.echo == "lab-saved"
    sheet.handle(KeyEvent("focus_row", row_index=2))
    assert sheet.frame().echo == "lab-now"
    step = sheet.handle(KeyEvent("enter"))
    assert step and step.done and step.result and step.result.resolved_model == "lab-now"


def test_exact_preset_is_cli_input_not_a_search_result() -> None:
    sheet = _sheet()
    sheet.handle(TextEvent("sol"))
    assert len(sheet.frame().rows) == 2
    sheet.handle(KeyEvent("ctrl_g"))
    frame = sheet.frame()
    assert len(frame.rows) == 1 and frame.rows[0].section == "Use this model"
    assert "Codex" in frame.rows[0].label and frame.rows[0].badge == "high"
    assert frame.echo == "sol" and not frame.tabs
    step = sheet.handle(KeyEvent("enter"))
    assert step and step.done and step.result and step.result.resolved_model == "sol"


def test_exact_entry_errors_do_not_select_a_generic_model_or_lose_filter() -> None:
    sheet = _sheet()
    sheet.handle(TextEvent("sol"))
    sheet.handle(KeyEvent("ctrl_g"))
    sheet.handle(PasteEvent("https://user:hidden@example.test?token=secret"))
    assert "Endpoint URL" in _screen(sheet) and "hidden" not in _screen(sheet)
    sheet.handle(KeyEvent("escape"))
    for value in ("unknown-new-model", "responses.", API.replace("medium", "bad")):
        sheet.handle(KeyEvent("ctrl_u"))
        sheet.handle(TextEvent(value))
        for _ in range(2):
            step = sheet.handle(KeyEvent("enter"))
            assert not (step and step.done) and not sheet.frame().rows
    sheet.handle(KeyEvent("ctrl_u"))
    sheet.handle(TextEvent("responess.example"))
    assert "Did you mean responses?" in _screen(sheet)
    sheet.handle(KeyEvent("tab"))
    assert sheet.frame().echo == "responses.example"
    sheet.handle(KeyEvent("escape"))
    assert sheet.frame().query == "sol" and sheet.frame().echo == PLAN


def test_exact_query_tunes_and_saves_without_adopting_recent_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(FAST_AGENT_RUNTIME_HOME, raising=False)
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    sheet = _sheet(start=tmp_path)
    spec = API.replace("medium", "high")
    sheet.handle(PasteEvent(spec))
    assert sheet.frame().echo == spec and "$ Metered" in _screen(sheet)
    sheet.handle(KeyEvent("f3"))
    sheet.handle(KeyEvent("right"))
    sheet.handle(KeyEvent("enter"))
    assert sheet.frame().echo == spec.replace("high", "xhigh")
    sheet.handle(KeyEvent("ctrl_s"))
    sheet.handle(KeyEvent("ctrl_u"))
    sheet.handle(TextEvent("exact-api"))
    sheet.handle(KeyEvent("enter"))
    assert sheet.frame().echo == "exact-api"
    assert "xhigh" in next(tmp_path.rglob("exact-api.yaml")).read_text()
    sheet.handle(KeyEvent("ctrl_g"))
    sheet.handle(TextEvent("exact-api?reasoning=low"))
    assert sheet.frame().rows[0].badge == "low"
    step = sheet.handle(KeyEvent("enter"))
    assert step and step.done and step.result
    assert step.result.resolved_model == "exact-api?reasoning=low"


def test_cli_provider_without_a_curated_tab_is_still_selectable() -> None:
    sheet = _sheet()
    spec = "openresponses.local-gemma"
    sheet.handle(PasteEvent(spec))
    assert sheet.frame().echo == spec and "Access not checked" in _screen(sheet)
    sheet.handle(KeyEvent("f3"))
    assert "Model profile" in _screen(sheet)
    sheet.handle(KeyEvent("escape"))
    step = sheet.handle(KeyEvent("enter"))
    assert step and step.done and step.result and step.result.resolved_model == spec


@pytest.mark.parametrize("cols", [40, 60, 76, 96])
def test_my_models_aligns_endpoint_shortcuts(cols: int) -> None:
    sheet = _sheet()
    sheet.set_viewport(cols, 24)
    sheet.handle(KeyEvent("tab"))
    frame = sheet.frame()
    assert frame.tabs[frame.active_tab].label == "My Models"
    lines = [line.plain.rstrip() for line, _ in layout_frame(frame, cols, 24)]
    assert not any(line.strip() == "Connect" for line in lines)
    connect = next(line for line in lines if "Connect to endpoint" in line)
    llama = next(line for line in lines if "llama.cpp" in line)
    vllm = next(line for line in lines if "vLLM" in line)
    assert connect.startswith("+ Connect to endpoint…")
    assert llama.startswith("○ llama.cpp") and vllm.startswith("○ vLLM")
    assert llama.index("localhost:9931") == vllm.index("localhost:8000")
    assert "paste URL" in connect and "+ connect" not in "\n".join(lines)
    sheet.handle(KeyEvent("tab"))
    assert sheet.controller.active_tab.label == "Not ready"
