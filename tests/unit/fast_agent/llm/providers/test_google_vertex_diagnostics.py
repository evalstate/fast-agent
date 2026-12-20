from __future__ import annotations

from typing import TYPE_CHECKING

import google.auth
import pytest
from google.auth.exceptions import DefaultCredentialsError

from fast_agent.llm.provider.anthropic.vertex_config import anthropic_vertex_ready
from fast_agent.llm.provider.google import vertex_config
from fast_agent.llm.provider_types import Provider

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def isolate_adc(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in (
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_PROJECT_ID",
        "GCLOUD_PROJECT",
        "GCP_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_CLOUD_REGION",
        "CLOUD_ML_REGION",
        "VERTEX_REGION",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "ANTHROPIC_VERTEX_PROJECT_ID",
        "ANTHROPIC_VERTEX_LOCATION",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))

    def unexpected_probe(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected ADC or gcloud discovery")

    monkeypatch.setattr(google.auth, "default", unexpected_probe)
    monkeypatch.setattr(vertex_config.shutil, "which", unexpected_probe)


def test_readiness_without_vertex_intent_does_not_probe_adc_or_gcloud() -> None:
    config = {"google": {"api_key": "developer-key"}}
    assert not vertex_config.google_vertex_intent(config)
    assert vertex_config.google_vertex_ready(config) == (False, None)


def test_local_adc_file_signals_vertex_intent(tmp_path: Path) -> None:
    adc_file = tmp_path / "application_default_credentials.json"
    assert vertex_config.google_adc_file() == adc_file
    adc_file.touch()
    assert vertex_config.google_vertex_intent({})


@pytest.mark.parametrize(
    ("project", "env_project", "legacy_project", "expected_project", "expected_source"),
    [
        ("configured", "env", "legacy", "configured", "google.vertex_ai.project_id"),
        (None, "env", "legacy", "env", "GOOGLE_CLOUD_PROJECT"),
        (None, None, "legacy", "legacy", "GCLOUD_PROJECT"),
        (None, None, None, "adc", "ADC"),
    ],
)
def test_diagnostics_resolve_routing_without_requiring_gcloud(
    monkeypatch: pytest.MonkeyPatch,
    project: str | None,
    env_project: str | None,
    legacy_project: str | None,
    expected_project: str,
    expected_source: str,
) -> None:
    def discover(*, scopes: list[str] | None) -> tuple[object, str]:
        # Scopes would allow google-auth to exchange tokens for external account project lookup.
        assert scopes is None
        return object(), "adc"

    monkeypatch.setattr(google.auth, "default", discover)
    monkeypatch.setattr(vertex_config.shutil, "which", lambda _: None)
    if env_project:
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", env_project)
    if legacy_project:
        monkeypatch.setenv("GCLOUD_PROJECT", legacy_project)
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "env-region")
    config_location = "config-region" if project else None
    status = vertex_config.diagnose_google_vertex(
        {"google": {"vertex_ai": {"project_id": project, "location": config_location}}}
    )

    assert (status.project_id, status.project_source) == (expected_project, expected_source)
    assert (status.location, status.location_source) == (
        ("config-region", "google.vertex_ai.location")
        if config_location
        else ("env-region", "GOOGLE_CLOUD_LOCATION")
    )
    assert status.adc_available and not status.gcloud_available and status.ready
    assert status.guidance is None
    lines = "\n".join(vertex_config.google_vertex_diagnostic_lines(status))
    assert f"{expected_project} ({expected_source})" in lines
    assert "not found on PATH" in lines
    assert "access was not checked" in lines


def test_diagnostics_can_find_adc_without_a_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(google.auth, "default", lambda **_: (object(), None))
    monkeypatch.setattr(vertex_config.shutil, "which", lambda _: None)

    status = vertex_config.diagnose_google_vertex({})

    assert status.adc_available and not status.ready
    assert status.project_id is None and status.project_source is None
    assert (status.location, status.location_source) == ("global", "default")
    assert status.guidance is not None
    assert "project detected" in status.guidance
    assert "GOOGLE_CLOUD_PROJECT" in status.guidance


@pytest.mark.parametrize(
    ("source", "cli_path", "expected_guidance"),
    [
        (None, None, "install the Google Cloud CLI"),
        (None, "/bin/gcloud", "gcloud auth application-default login"),
        ("env", None, "GOOGLE_APPLICATION_CREDENTIALS"),
        ("file", None, "local Cloud SDK ADC file could not be loaded"),
        ("file", "/bin/gcloud", "gcloud auth application-default login"),
    ],
)
def test_adc_failure_guidance_does_not_expose_credential_details(
    monkeypatch: pytest.MonkeyPatch,
    source: str | None,
    cli_path: str | None,
    expected_guidance: str,
) -> None:
    def missing_adc(**_: object) -> None:
        raise DefaultCredentialsError("private-credential-details")

    monkeypatch.setattr(google.auth, "default", missing_adc)
    monkeypatch.setattr(vertex_config.shutil, "which", lambda _: cli_path)
    if source == "env":
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/private-credential-path")
    elif source == "file":
        vertex_config.google_adc_file().touch()

    status = vertex_config.diagnose_google_vertex(
        {"google": {"api_key": "private-developer-key", "vertex_ai": {"project_id": "configured"}}}
    )

    assert status.project_id == "configured"
    assert not status.adc_available and not status.ready
    assert status.gcloud_available == (cli_path is not None)
    assert status.guidance is not None and expected_guidance in status.guidance
    lines = "\n".join(vertex_config.google_vertex_diagnostic_lines(status))
    assert "private-" not in lines
    assert "ADC): unavailable" in lines


def test_anthropic_vertex_adc_alone_does_not_signal_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adc_file = tmp_path / "application_default_credentials.json"
    adc_file.touch()
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(adc_file))
    config = {"anthropic": {"api_key": "direct-anthropic-key"}}

    assert anthropic_vertex_ready(config) == (False, None)
    assert anthropic_vertex_ready(
        config, adc_status=vertex_config.GoogleAdcStatus(available=True, project_id="adc-project")
    ) == (False, None)


@pytest.mark.parametrize(
    ("env", "expected_project", "expected_location"),
    [
        (
            {
                "ANTHROPIC_VERTEX_PROJECT_ID": " claude-project ",
                "GOOGLE_CLOUD_PROJECT": "fallback-project",
                "ANTHROPIC_VERTEX_LOCATION": " claude-region ",
                "GOOGLE_CLOUD_LOCATION": "fallback-region",
            },
            ("claude-project", "ANTHROPIC_VERTEX_PROJECT_ID"),
            ("claude-region", "ANTHROPIC_VERTEX_LOCATION"),
        ),
        (
            {"GOOGLE_PROJECT_ID": "generic-project", "GOOGLE_CLOUD_REGION": "generic-region"},
            ("generic-project", "GOOGLE_PROJECT_ID"),
            ("generic-region", "GOOGLE_CLOUD_REGION"),
        ),
        ({}, ("adc-project", "ADC"), ("global", "default")),
    ],
)
def test_anthropic_vertex_uses_runtime_env_and_adc_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    expected_project: tuple[str, str],
    expected_location: tuple[str, str],
) -> None:
    def discover(*, scopes: list[str] | None) -> tuple[object, str]:
        assert scopes is None
        return object(), "adc-project"

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(google.auth, "default", discover)
    monkeypatch.setattr(vertex_config.shutil, "which", lambda _: None)

    status = vertex_config.diagnose_vertex(
        {"google": {"vertex_ai": {"project_id": "gemini-project", "location": "gemini-region"}}},
        provider=Provider.ANTHROPIC_VERTEX,
    )

    assert status.ready
    assert (status.project_id, status.project_source) == expected_project
    assert (status.location, status.location_source) == expected_location


def test_anthropic_vertex_missing_project_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(google.auth, "default", lambda **_: (object(), None))
    monkeypatch.setattr(vertex_config.shutil, "which", lambda _: None)

    status = vertex_config.diagnose_vertex({}, provider=Provider.ANTHROPIC_VERTEX)

    assert status.adc_available and not status.ready
    assert status.guidance is not None
    assert "ANTHROPIC_VERTEX_PROJECT_ID" in status.guidance
    assert "anthropic.vertex_ai.project_id" in status.guidance
    assert "Model Garden" in status.guidance
