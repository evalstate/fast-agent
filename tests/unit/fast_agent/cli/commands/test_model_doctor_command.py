from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING
from unittest.mock import patch

from typer.testing import CliRunner

from fast_agent.cli.main import app
from fast_agent.ui.live.stream_renderer import strip_ansi

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_vertex_model_doctor_without_adc_or_gcloud(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "fast_agent.cli",
            "--no-update-check",
            "model",
            "doctor",
            "--provider",
            "google-vertex",
        ],
        cwd=tmp_path,
        env={
            "HOME": str(tmp_path),
            "PATH": str(tmp_path),
            "GOOGLE_APPLICATION_CREDENTIALS": str(tmp_path / "missing-adc.json"),
            "GOOGLE_API_KEY": "developer-key-is-not-vertex-adc",
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    output = result.stdout
    assert "Google Vertex AI (local configuration)" in output
    assert "Google Cloud project: not detected" in output
    assert "Vertex location: global" in output
    assert "Application Default Credentials (ADC): unavailable" in output
    assert "Google Cloud CLI (gcloud): not found on PATH" in output
    assert "Vertex AI access was not checked." in output
    assert "GOOGLE_APPLICATION_CREDENTIALS" in output
    assert "Once configured, try a model:" in output
    assert "fast-agent go --model google-vertex.neon" in output
    assert "requires verified enterprise access" in output
    assert "fast-agent go --model google-vertex.hydrogen" in output
    assert "developer-key-is-not-vertex-adc" not in output


def test_vertex_model_doctor_uses_selected_home_without_gcloud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "fast-agent.yaml").write_text(
        "google:\n  vertex_ai:\n    project_id: fixture-project\n    location: europe-west4\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("google.auth.default", lambda **_: (object(), "adc-project"))

    result = CliRunner().invoke(
        app,
        ["model", "doctor", "--home", str(workspace / ".fast-agent"), "-p", "google-vertex"],
    )

    assert result.exit_code == 0, result.output
    assert "fixture-project" in result.output
    assert "europe-west4" in result.output
    assert "Application Default Credentials (ADC): found" in result.output
    assert "Google Cloud CLI (gcloud): not found on PATH" in result.output
    assert "Once configured" not in result.output
    assert "fast-agent go --model google-vertex.neon" in result.output


def test_model_doctor_rejects_an_unsupported_provider() -> None:
    result = CliRunner().invoke(app, ["model", "doctor", "--provider", "google"])

    assert result.exit_code == 2
    error = strip_ansi(result.output)
    assert "Invalid value for --provider" in error
    assert "google-vertex" in error
    assert "anthropic-vertex" in error


def test_unscoped_model_doctor_without_cloud_setup_does_not_probe_vertex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def detect_adc(**kwargs: object) -> None:
        calls.append(kwargs)
        raise AssertionError("unscoped model doctor should not query Google ADC")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("google.auth.default", detect_adc)

    with patch.dict(
        "os.environ", {"HOME": str(tmp_path), "CLOUDSDK_CONFIG": str(tmp_path)}, clear=True
    ):
        result = CliRunner().invoke(
            app, ["model", "doctor", "--home", str(tmp_path / ".fast-agent")]
        )

    assert result.exit_code == 0, result.output
    assert "model doctor" in result.output
    assert not calls


def test_anthropic_vertex_doctor_uses_selected_home_and_recommends_sonnet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "fast-agent.yaml").write_text(
        "anthropic:\n  vertex_ai:\n    project_id: fixture-project\n    location: us-east5\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("google.auth.default", lambda **_: (object(), "adc-project"))

    result = CliRunner().invoke(
        app,
        ["model", "doctor", "--home", str(workspace / ".fast-agent"), "-p", "anthropicvertex"],
    )

    assert result.exit_code == 0, result.output
    assert "Claude on Vertex AI (local configuration)" in result.output
    assert "fixture-project (anthropic.vertex_ai.project_id)" in result.output
    assert "us-east5 (anthropic.vertex_ai.location)" in result.output
    assert "ADC): found" in result.output
    assert "Vertex AI access was not checked." in result.output
    assert "Model Garden" in result.output
    model_lines = [line.strip() for line in result.output.splitlines() if "--model" in line]
    assert model_lines[0].startswith("Claude Sonnet 5.5 (recommended): ")
    assert [line.split("--model ")[1] for line in model_lines] == [
        "anthropic-vertex.sonnet",
        "anthropic-vertex.opus",
        "anthropic-vertex.haiku",
        "anthropic-vertex.fable",
    ]
