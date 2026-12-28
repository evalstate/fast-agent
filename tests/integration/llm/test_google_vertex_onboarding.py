"""Offline CLI onboarding for users with and without Google Cloud credentials."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import google.auth
import httpx
import pytest
import pytest_asyncio
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from typer.testing import CliRunner

from fast_agent.cli.main import app

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

PROMPT = "Say hello."
REPLY = "Hello from the mocked Google endpoint."


@pytest.fixture(autouse=True)
def offline_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for key in tuple(os.environ):
        monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("FAST_AGENT_DISABLE_PROGRAM_STATUS", "1")

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Only the mocked Google transport may send requests")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)


@pytest.fixture
def no_vertex_probes(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    probe = Mock(side_effect=AssertionError("Unexpected Google ADC probe"))
    monkeypatch.setattr(google.auth, "default", probe)
    which = Mock(wraps=shutil.which)
    monkeypatch.setattr(shutil, "which", which)
    yield
    # Readiness checks can catch exceptions from google.auth.default.
    probe.assert_not_called()
    assert not any(call.args[:1] == ("gcloud",) for call in which.call_args_list)


@pytest_asyncio.fixture
async def google_requests(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.method == "POST"
        assert request.url.params["alt"] == "sse"
        assert json.loads(request.content)["contents"][-1]["parts"][0]["text"] == PROMPT
        chunk = {
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": REPLY}]}, "finishReason": "STOP"}
            ],
        }
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=f"data: {json.dumps(chunk)}\n\n",
        )

    real_client = genai.Client

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport:

        def make_client(*, http_options: types.HttpOptions | None, **kwargs: Any) -> genai.Client:
            options = http_options or types.HttpOptions()
            options.httpx_async_client = transport
            options.retry_options = types.HttpRetryOptions(attempts=1)
            return real_client(http_options=options, **kwargs)

        monkeypatch.setattr(genai, "Client", make_client)
        yield requests


async def _cli(*args: str) -> str:
    # The CLI owns its event loop; don't let it close pytest's fixture loop.
    result = await asyncio.to_thread(
        CliRunner().invoke, app, ["--no-update-check", *args], catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    return result.stdout


async def _go(model: str) -> str:
    return (await _cli("go", "--model", model, "--message", PROMPT)).strip()


@pytest.mark.usefixtures("no_vertex_probes")
async def test_clean_home_can_check_onboarding_and_run_a_local_model() -> None:
    report = await _cli("model", "doctor")
    assert "No provider credentials detected." in report
    assert "Google (Vertex): not configured" in report
    diagnostics = await _cli("check", "models", "--for-model", "passthrough", "--json")
    (resolved,) = json.loads(diagnostics)["resolved"]
    assert resolved["resolved_model"] == "passthrough"
    assert await _go("passthrough") == PROMPT


@pytest.mark.simulated_endpoints
@pytest.mark.usefixtures("no_vertex_probes")
async def test_developer_api_key_does_not_probe_adc(
    monkeypatch: pytest.MonkeyPatch, google_requests: list[httpx.Request]
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-developer-key")

    report = await _cli("model", "doctor")
    assert "Google: configured" in report
    assert "Google (Vertex): not configured" in report
    assert await _go("gemini") == REPLY

    (request,) = google_requests
    assert request.url.host == "generativelanguage.googleapis.com"
    assert request.url.path.endswith("/models/gemini-helium:streamGenerateContent")
    assert request.headers["x-goog-api-key"] == "offline-developer-key"
    assert "authorization" not in request.headers


@pytest.mark.simulated_endpoints
async def test_vertex_gemini_defaults_to_neon_with_adc_and_no_gcloud(
    monkeypatch: pytest.MonkeyPatch, google_requests: list[httpx.Request]
) -> None:
    monkeypatch.setattr(
        google.auth,
        "default",
        lambda **_: (Credentials(token="offline-adc-token"), "offline-project"),
    )

    assert await _go("google-vertex.gemini") == REPLY

    (request,) = google_requests
    assert request.url.host == "aiplatform.googleapis.com"
    assert request.url.path.endswith(
        "/projects/offline-project/locations/global/publishers/google/models/"
        "gemini-4-neon:streamGenerateContent"
    )
    assert request.headers["authorization"] == "Bearer offline-adc-token"
    assert "x-goog-api-key" not in request.headers
