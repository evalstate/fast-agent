"""CLI recovery of ephemeral model routes across process boundaries."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from typer.testing import CliRunner

from fast_agent.cli.commands import go
from fast_agent.cli.main import app
from fast_agent.cli.runtime.agent_setup import _select_startup_model_if_needed
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_overlays import (
    clear_ephemeral_model_overlays,
    load_model_overlay_registry,
)
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.snapshot import (
    SessionAgentSnapshot,
    SessionModelOverlayRef,
    SessionSnapshot,
    _capture_model_overlay_refs,
)

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.cli.runtime.run_request import AgentRunRequest
    from fast_agent.interfaces import AgentProtocol

MODEL = "org/model:Q4"
SPEC = "saved-route?temperature=0.25"
SESSION = "session-endpoint"


def seed(home: Path, ref: SessionModelOverlayRef) -> None:
    manager = SessionManager(home_override=home)
    session = manager.create_session_with_id(SESSION)
    (session.directory / "history_agent.json").write_text("[]")

    def patch(snapshot: SessionSnapshot) -> None:
        snapshot.continuation.active_agent = "agent"
        snapshot.continuation.agents["agent"] = SessionAgentSnapshot(
            history_file="history_agent.json",
            model=MODEL,
            model_spec=SPEC,
            provider="openresponses",
            model_overlay_refs=[ref],
        )

    session.patch_snapshot(patch)
    manager.close()


@pytest.fixture
def probes(monkeypatch: pytest.MonkeyPatch):
    requests: list[httpx.Request] = []

    async def respond(self, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "offline.test":
            raise httpx.ConnectError("offline")
        if request.url.path.endswith("/models"):
            ids = [MODEL + "-other"]
            if request.url.port != 9931:
                ids.append(MODEL)
            return httpx.Response(200, json={"data": [{"id": name} for name in ids]})
        if request.url.path.endswith("/props"):
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 8192}})
        return httpx.Response(404)

    def bootstrap(request: AgentRunRequest) -> None:
        asyncio.run(_select_startup_model_if_needed(request))
        assert request.model == SPEC
        resolved = ModelFactory.resolve_model_spec(request.model)
        assert resolved.wire_model_name == MODEL
        assert resolved.model_config.temperature == 0.25

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    monkeypatch.setattr(go, "run_request", bootstrap)
    monkeypatch.delenv("LLAMA_ARG_HOST", raising=False)
    monkeypatch.delenv("LLAMA_ARG_PORT", raising=False)
    clear_ephemeral_model_overlays()
    yield requests
    clear_ephemeral_model_overlays()


def resume(home: Path, *args: str, command: str = "go"):
    return CliRunner().invoke(app, ["--home", str(home), command, "--resume", SESSION, *args])


@pytest.mark.parametrize("command", ["local", "go"])
def test_legacy_local_resume_finds_exact_id_on_second_server(tmp_path, probes, command):
    seed(tmp_path, SessionModelOverlayRef(ref="/old/workspace/<local>"))
    result = resume(tmp_path, command=command)
    assert result.exit_code == 0, (result.output, result.exception)
    assert [r.url.port for r in probes if r.url.path.endswith("/models")] == [9931, 8080]
    overlay = load_model_overlay_registry(home=tmp_path).resolve_model_string("saved-route")
    assert overlay and overlay.model_name == MODEL
    assert overlay.manifest.connection.base_url == "http://localhost:8080/v1"


@pytest.mark.parametrize(
    "marker, flag", [("<local>", "--base-url"), ("<model-url>", "--model-url")]
)
def test_custom_endpoint_override_and_next_plain_resume(
    tmp_path, probes, marker, flag, monkeypatch
):
    seed(tmp_path, SessionModelOverlayRef(ref=marker, endpoint_url="https://offline.test/v1"))
    result = resume(tmp_path, flag, "https://new.test/proxy", "--model", MODEL)
    assert result.exit_code == 0, (result.output, result.exception)
    overlay = load_model_overlay_registry(home=tmp_path).resolve_model_string("saved-route")
    assert overlay and overlay.model_name == MODEL
    assert overlay.provider.config_name == "openresponses"
    llm = SimpleNamespace(resolved_model=SimpleNamespace(overlay=overlay))
    (ref,) = _capture_model_overlay_refs(cast("AgentProtocol", SimpleNamespace(llm=llm)))
    assert ref.endpoint_url == "https://new.test/proxy/v1"
    assert not ref.requires_auth

    clear_ephemeral_model_overlays()
    monkeypatch.setenv("GENERIC_API_KEY", "not-for-saved-endpoints")
    other = tmp_path / "next"
    seed(other, ref)
    result = resume(other)
    assert result.exit_code == 0, (result.output, result.exception)
    assert [r.url.path for r in probes].count("/proxy/v1/models") == 2
    assert all(r.url.host == "new.test" and "Authorization" not in r.headers for r in probes)


def test_local_wrong_model_and_offline_explain_recovery(tmp_path, probes):
    seed(tmp_path, SessionModelOverlayRef(ref="<local>", endpoint_url="https://offline.test/v1"))
    result = resume(tmp_path)
    assert result.exit_code == 1
    assert "offline.test" in result.output and MODEL in result.output
    assert f"--resume {SESSION} --base-url" in result.output
    assert all(r.url.host == "offline.test" for r in probes)

    result = resume(tmp_path, "--base-url", "http://localhost:9931")
    assert result.exit_code == 1
    assert "available models" in result.output and MODEL + "-other" in result.output
    assert not any(r.url.path.endswith("/props") for r in probes)


def test_explicit_mismatched_selector_does_not_change_session_model(tmp_path, probes):
    seed(tmp_path, SessionModelOverlayRef(ref="<local>"))
    result = resume(tmp_path, "--model", "different", command="local")
    assert result.exit_code == 1
    assert MODEL in result.output and "Omit --model" in result.output
    assert not probes


def test_old_model_url_requires_explicit_url_and_does_not_save_token(tmp_path, probes):
    seed(tmp_path, SessionModelOverlayRef(ref=r"C:\old\<model-url>"))
    result = resume(tmp_path)
    assert result.exit_code == 1
    assert "--model-url" in result.output and not probes

    result = resume(tmp_path, "--model-url", "https://custom.test", "--model-auth", "secret-token")
    assert result.exit_code == 0, (result.output, result.exception)
    assert probes[0].headers["Authorization"] == "Bearer secret-token"
    overlay = load_model_overlay_registry(home=tmp_path).resolve_model_string("saved-route")
    llm = SimpleNamespace(resolved_model=SimpleNamespace(overlay=overlay))
    (ref,) = _capture_model_overlay_refs(cast("AgentProtocol", SimpleNamespace(llm=llm)))
    assert ref.requires_auth and "secret-token" not in ref.model_dump_json()
    assert "secret-token" not in result.output
    probes.clear()
    clear_ephemeral_model_overlays()
    other = tmp_path / "next"
    seed(other, ref)
    result = resume(other)
    assert result.exit_code == 1
    assert "--model-api-key-env" in result.output and not probes


def test_endpoint_override_cannot_redirect_a_configured_model(tmp_path, probes):
    seed(tmp_path, SessionModelOverlayRef(ref="/overlays/regular.yaml"))
    result = resume(tmp_path, "--model", "generic.one", "--base-url", "https://gateway.test")
    assert result.exit_code == 1
    assert "no --local or --model-url model" in result.output
    assert not probes
