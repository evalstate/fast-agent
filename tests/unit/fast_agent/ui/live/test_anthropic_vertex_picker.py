"""Claude on Vertex picker behavior without Cloud or gcloud access."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from fast_agent.config import Settings
from fast_agent.llm.provider.anthropic import vertex_config as anthropic_vertex
from fast_agent.llm.provider.google import vertex_config as google_vertex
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
@pytest.mark.parametrize("scenario", ["unconfigured", "config", "adc_project", "insert"])
async def test_anthropic_vertex_picker_guides_without_checking_model_access(
    scenario: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))  # No gcloud in any scenario.

    for var in (
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_PROJECT_ID",
        "GCLOUD_PROJECT",
        "GCP_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_CLOUD_REGION",
        "CLOUD_ML_REGION",
        "VERTEX_REGION",
        "ANTHROPIC_VERTEX_PROJECT_ID",
        "ANTHROPIC_VERTEX_LOCATION",
    ):
        monkeypatch.delenv(var, raising=False)

    vertex: dict[str, object] = {}
    if scenario == "config":
        vertex = {"project_id": "config-project", "location": "us-central1"}
    elif scenario == "adc_project":
        vertex = {"enabled": True}
    elif scenario == "insert":
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "env-project")
        monkeypatch.setenv("ANTHROPIC_VERTEX_LOCATION", "europe-west1")

    settings = Settings.model_validate({"anthropic": {"api_key": "test-only", "vertex_ai": vertex}})
    monkeypatch.setattr(model_picker_common, "get_settings", lambda _: settings)
    ready = scenario in ("config", "adc_project")
    probes = 0

    def detect_adc() -> google_vertex.GoogleAdcStatus:
        nonlocal probes
        probes += 1
        assert ready and probes == 1, "ADC is only checked by the initial readiness evaluation"
        return google_vertex.GoogleAdcStatus(available=True, project_id="adc-project")

    def no_google_adc() -> google_vertex.GoogleAdcStatus:
        pytest.fail("Anthropic config alone must not trigger ADC for Google Vertex")

    async def no_copilot(_: dict[str, object]) -> bool:
        return False

    async def no_activation(*_: object) -> bool:
        pytest.fail("Choosing Vertex must not launch login")

    monkeypatch.setattr(anthropic_vertex, "detect_google_adc", detect_adc)
    monkeypatch.setattr(google_vertex, "detect_google_adc", no_google_adc)
    command = "fast-agent model doctor --provider anthropic-vertex"

    async def run_sheet(sheet: Any) -> ModelPickerOutcome | None:
        assert isinstance(sheet, ModelPickerSheet)
        sheet.set_viewport(62, 24)
        assert sheet.controller.select_tab("ready" if ready else "not-ready")
        sheet.handle(TextEvent("anthropic-vertex"))
        row = sheet.controller.selected_row()
        assert row is not None and row.provider_key == "anthropic-vertex"
        assert row.option.preset_token == "anthropic-vertex.sonnet"
        assert "Claude Sonnet 5.5 · Vertex" in row.option.label
        assert sheet.controller.selection_spec(row) == "anthropic-vertex.claude-sonnet-5-5"

        sheet.handle(KeyEvent("f2"))
        frame = sheet.frame()
        assert frame.detail is not None
        detail = "\n".join(line.plain for line in frame.detail.lines)
        if ready:
            assert "ADC found · model access not checked" in detail
            assert command not in detail
        else:
            assert "Application Default Credentials (ADC)" in detail
            assert "gcloud CLI is optional" in detail
            assert command in "\n".join(line.plain for line, _ in layout_frame(frame, 62, 24))
        if scenario == "config":
            assert "project     config-project" in detail
            assert "location    us-central1" in detail
        elif scenario == "insert":
            assert "ADC not checked" in detail
            assert "project     env-project" in detail
            assert "location    europe-west1" in detail
        else:
            assert "project     " not in detail
            assert "location    global" in detail

        sheet.handle(KeyEvent("f2"))
        step = sheet.handle(KeyEvent("enter"))
        assert step is not None
        if not ready:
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
        == "anthropic-vertex.claude-sonnet-5-5"
    )
    assert probes == int(ready)
