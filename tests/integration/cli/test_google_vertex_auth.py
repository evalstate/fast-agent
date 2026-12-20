from __future__ import annotations

import json
import shutil
import subprocess
from types import SimpleNamespace
from typing import TYPE_CHECKING

import google.auth
import pytest
from google.auth.exceptions import DefaultCredentialsError
from typer.testing import CliRunner

from fast_agent.cli.commands import auth as auth_command
from fast_agent.cli.main import app

if TYPE_CHECKING:
    from pathlib import Path

    from typer.testing import Result


def _invoke(*args: str) -> Result:
    return CliRunner().invoke(app, ["--no-update-check", "auth", "provider", *args])


def _missing_adc(**kwargs: object) -> tuple[object, str | None]:
    raise DefaultCredentialsError("credential-error-detail")


@pytest.fixture(autouse=True)
def _isolate_vertex_auth(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path / ".fast-agent"))
    monkeypatch.setenv("FAST_AGENT_AUTH_FILE", str(tmp_path / "auth.json"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("FAST_AGENT_KEYRING_NOTICE", "false")
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path / "cloud-sdk"))
    for key in (
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_CLOUD_PROJECT",
        "GCLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "CODEX_AUTH_JSON_PATH",
        "COPILOT_GITHUB_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)

    def unexpected_subprocess(*args: object, **kwargs: object) -> None:
        pytest.fail("This command must not launch the Google Cloud CLI.")

    monkeypatch.setattr(google.auth, "default", _missing_adc)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(subprocess, "run", unexpected_subprocess)


def test_show_without_adc_or_cli() -> None:
    result = _invoke("show", "google-vertex", "--json")

    assert result.exit_code == 0, result.output
    provider = json.loads(result.output)["provider"]
    assert provider["id"] == "google-vertex"
    assert provider["state"] == "not_configured"
    assert provider["project_id"] is None
    assert provider["location"] == "global"
    assert provider["adc_available"] is False
    assert provider["gcloud_available"] is False
    assert "credential-error-detail" not in result.output

    human = _invoke("show", "google-vertex")
    assert human.exit_code == 0, human.output
    assert "Google Vertex AI" in human.output
    assert "global" in human.output
    assert "Vertex AI access was not checked" in human.output
    assert "credential-error-detail" not in human.output


def test_show_with_config_and_adc(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "vertex.yaml"
    path.write_text(
        "google:\n  vertex_ai:\n    project_id: yaml-project\n    location: us-central1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "environment-project")
    monkeypatch.setattr(google.auth, "default", lambda **kw: (object(), "adc-project"))

    result = _invoke("show", "GOOGLE-VERTEX", "--config-path", str(path), "--json")

    assert result.exit_code == 0, result.output
    provider = json.loads(result.output)["provider"]
    assert provider["state"] == "ready"
    assert provider["access_checked"] is False
    assert provider["project_id"] == "yaml-project"
    assert provider["project_source"] == "google.vertex_ai.project_id"
    assert provider["location"] == "us-central1"
    assert provider["location_source"] == "google.vertex_ai.location"
    assert provider["adc_available"] is True
    assert provider["gcloud_available"] is False


def test_provider_list_help_and_oauth_only_commands_do_not_probe_vertex(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def unexpected_probe(*args: object, **kwargs: object) -> None:
        pytest.fail("Only Vertex show and login should probe Vertex setup.")

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "environment-project")
    monkeypatch.setattr(google.auth, "default", unexpected_probe)
    monkeypatch.setattr(shutil, "which", unexpected_probe)

    result = _invoke("list", "--json")
    assert result.exit_code == 0, result.output
    assert {p["id"] for p in json.loads(result.output)["providers"]} == {"xai", "codex", "copilot"}

    for command in ("show", "login"):
        help_result = _invoke(command, "--help")
        assert help_result.exit_code == 0, help_result.output
        assert "google-vertex" in help_result.output

    exported = tmp_path / "export.json"
    for args in [("token",), ("logout", "--yes"), ("export", str(exported))]:
        command, *options = args
        result = _invoke(command, "google-vertex", *options)
        assert result.exit_code == 1
        assert "Unsupported OAuth provider" in result.output
    assert not exported.exists()


def test_login_without_gcloud_is_actionable() -> None:
    result = _invoke("login", "google-vertex")

    assert result.exit_code == 1, result.output
    assert "gcloud is not available on PATH" in result.output
    assert "Application Default Credentials" in result.output
    assert "credential-error-detail" not in result.output


def test_login_does_not_replace_usable_adc_without_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(google.auth, "default", lambda **kw: (object(), None))

    result = _invoke("login", "google-vertex")

    assert result.exit_code == 0, result.output
    assert "already available; no login needed" in result.output


def test_login_does_not_bypass_an_unusable_adc_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "do-not-echo-this-path")

    result = _invoke("login", "google-vertex")

    assert result.exit_code == 1, result.output
    assert "Fix or unset it" in result.output
    assert "do-not-echo-this-path" not in result.output


def test_login_does_not_overwrite_unusable_local_adc(tmp_path: Path) -> None:
    adc_file = tmp_path / "cloud-sdk" / "application_default_credentials.json"
    adc_file.parent.mkdir()
    adc_file.write_text("fixture-not-a-credential", encoding="utf-8")

    result = _invoke("login", "google-vertex")

    assert result.exit_code == 1, result.output
    assert "will not replace it" in result.output
    assert adc_file.read_text(encoding="utf-8") == "fixture-not-a-credential"


def test_login_requires_terminal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: str(tmp_path / "gcloud"))

    result = _invoke("login", "google-vertex")

    assert result.exit_code == 1, result.output
    assert "requires an interactive terminal" in result.output


@pytest.mark.parametrize("returncode", [0, 7])
def test_explicit_interactive_login_delegates_to_gcloud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, returncode: int
) -> None:
    gcloud = str(tmp_path / "gcloud")
    monkeypatch.setattr(shutil, "which", lambda name: gcloud if name == "gcloud" else None)
    monkeypatch.setattr(
        auth_command, "sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True))
    )
    calls: list[list[str]] = []

    def fake_run(args: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, returncode)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = _invoke("login", "google-vertex")

    assert calls == [[gcloud, "auth", "application-default", "login"]]
    if returncode == 0:
        assert result.exit_code == 0, result.output
        assert "login completed" in result.output
    else:
        assert result.exit_code == 1, result.output
        assert "exited with status 7" in result.output
        assert "login completed" not in result.output
    assert not (tmp_path / "auth.json").exists()
