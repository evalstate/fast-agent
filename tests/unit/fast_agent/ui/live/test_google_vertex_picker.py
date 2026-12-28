"""Google Vertex picker flows use the real catalog without Cloud or gcloud access."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from fast_agent.config import Settings
from fast_agent.llm.provider.google import vertex_config
from fast_agent.ui import model_picker_common
from fast_agent.ui.live.model_picker_sheet import (
    ModelPickerOutcome,
    ModelPickerSheet,
    run_live_model_selection,
)
from fast_agent.ui.live.sheet_host import KeyEvent, TextEvent, layout_frame

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["unconfigured", "insert", "adc"])
async def test_vertex_picker_guides_without_starting_login(
    scenario: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))  # No gcloud in any scenario.
    for var in (
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_CLOUD_PROJECT",
        "GCLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
    ):
        monkeypatch.delenv(var, raising=False)

    vertex = (
        {}
        if scenario == "unconfigured"
        else {"project_id": "picker-example", "location": "us-central1"}
    )
    settings = Settings.model_validate({"google": {"api_key": "test-only", "vertex_ai": vertex}})
    monkeypatch.setattr(model_picker_common, "get_settings", lambda _: settings)
    probes = 0

    def detect_adc() -> vertex_config.GoogleAdcStatus:
        nonlocal probes
        probes += 1
        assert scenario == "adc", "The picker should not probe ADC in this scenario"
        return vertex_config.GoogleAdcStatus(available=True)

    async def no_copilot(_: dict[str, object]) -> bool:
        return False

    async def no_activation(*_: object) -> bool:
        pytest.fail("Choosing Vertex must not launch login")

    monkeypatch.setattr(vertex_config, "detect_google_adc", detect_adc)

    command = "fast-agent model doctor --provider google-vertex"

    async def run_sheet(sheet: Any) -> ModelPickerOutcome | None:
        assert isinstance(sheet, ModelPickerSheet)
        sheet.set_viewport(62, 24)
        # A Developer API key still gives a ready route, regardless of Vertex.
        assert sheet.controller.select_tab("ready")
        sheet.handle(TextEvent("google."))
        row = sheet.controller.selected_row()
        assert row is not None and row.provider_key == "google"
        sheet.handle(KeyEvent("f2"))
        details = sheet.frame().detail
        assert details is not None
        assert all(command not in line.plain for line in details.lines)
        sheet.handle(KeyEvent("f2"))
        sheet.handle(KeyEvent("escape"))

        assert sheet.controller.select_tab("ready" if scenario == "adc" else "not-ready")
        sheet.handle(TextEvent("google-vertex"))
        row = sheet.controller.selected_row()
        assert row is not None
        assert sheet.controller.selection_spec(row) == "google-vertex.gemini-4-neon"

        sheet.handle(KeyEvent("f2"))
        frame = sheet.frame()
        assert frame.detail is not None
        detail = "\n".join(line.plain for line in frame.detail.lines)
        assert "Requires verified enterprise access on Google Cloud." in detail
        if scenario == "adc":
            assert "ADC found · model access not checked" in detail
            assert command not in detail
        else:
            assert "Application Default Credentials (ADC)" in detail
            assert "gcloud CLI is optional" in detail
            assert command in "\n".join(line.plain for line, _ in layout_frame(frame, 62, 24))
        if scenario == "unconfigured":
            assert "location    global" in detail
        else:
            assert "project     picker-example" in detail
            assert "location    us-central1" in detail
        if scenario == "insert":
            assert "ADC not checked" in detail

        sheet.handle(KeyEvent("f2"))
        sheet.handle(KeyEvent("escape"))
        sheet.handle(TextEvent("google-vertex helium"))
        sheet.handle(KeyEvent("f2"))
        frame = sheet.frame()
        assert frame.detail is not None
        assert frame.detail.title == "google-vertex.helium"
        assert any(
            "Requires verified enterprise access on Google Cloud." in line.plain
            for line in frame.detail.lines
        )
        sheet.handle(KeyEvent("f2"))
        step = sheet.handle(KeyEvent("enter"))
        assert step is not None
        if scenario != "adc":
            assert not step.done
            assert "See details for Vertex setup" in sheet.frame().status
            step = sheet.handle(KeyEvent("enter"))
            assert step is not None
        assert step.done
        return step.result

    assert (
        await run_live_model_selection(
            run_sheet,
            env_dir=tmp_path,
            activate_provider_fn=no_activation,
            copilot_preflight_fn=no_copilot,
            insert=scenario == "insert",
        )
        == "google-vertex.gemini-helium"
    )
    assert probes == (1 if scenario == "adc" else 0)
