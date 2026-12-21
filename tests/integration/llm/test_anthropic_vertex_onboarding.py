"""Offline CLI-to-SDK coverage for Claude on Google Vertex AI."""

from __future__ import annotations

import asyncio
import json
import os
import socket
from functools import partial
from typing import TYPE_CHECKING

import google.auth
import httpx2
import pytest
from anthropic import AsyncAnthropicVertex
from google.oauth2.credentials import Credentials
from typer.testing import CliRunner

from fast_agent.cli.main import app
from fast_agent.core.logging.logger import LoggingConfig
from fast_agent.core.logging.transport import AsyncEventBus
from fast_agent.llm.provider.anthropic import llm_anthropic_vertex

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.integration, pytest.mark.simulated_endpoints, pytest.mark.asyncio]

PROMPT = "Say hello."
REPLY = "Hello from the mocked Anthropic Vertex endpoint."


@pytest.fixture(autouse=True)
def offline_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for key in tuple(os.environ):
        monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("NO_GCE_CHECK", "true")
    monkeypatch.setenv("FAST_AGENT_DISABLE_PROGRAM_STATUS", "1")

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Only the mocked Anthropic Vertex transport may send requests")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)


def _response_stream(model: str) -> str:
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_offline",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 4, "output_tokens": 0},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": REPLY},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 8},
        },
        {"type": "message_stop"},
    ]
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


@pytest.mark.parametrize(
    ("alias", "wire_model", "location", "host"),
    [
        ("sonnet", "claude-sonnet-5-6", "global", "aiplatform.googleapis.com"),
        ("opus", "claude-opus-5-6", "global", "aiplatform.googleapis.com"),
        ("sonnet55", "claude-sonnet-5-5", "global", "aiplatform.googleapis.com"),
        ("opus55", "claude-opus-5-5", "global", "aiplatform.googleapis.com"),
        ("haiku", "claude-haiku-5-5", "global", "aiplatform.googleapis.com"),
        ("fable", "claude-fable-5-2", "global", "aiplatform.googleapis.com"),
        ("sonnet?web_search=on", "claude-sonnet-5-6", "eu", "aiplatform.eu.rep.googleapis.com"),
        ("opus56", "claude-opus-5-6", "us", "aiplatform.us.rep.googleapis.com"),
    ],
)
async def test_claude_vertex_aliases_stream_using_adc(
    monkeypatch: pytest.MonkeyPatch, alias: str, wire_model: str, location: str, host: str
) -> None:
    # Discard any bus left by earlier tests before clearing the logging configuration.
    # Its listener tasks may belong to a loop that the CLI cannot await.
    AsyncEventBus.reset()
    await LoggingConfig.shutdown()

    if location != "global":
        monkeypatch.setenv("ANTHROPIC_VERTEX_LOCATION", location)
    monkeypatch.setattr(
        google.auth,
        "default",
        lambda **_: (Credentials(token="offline-adc-token"), "offline-project"),
    )
    requests: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_response_stream(wire_model),
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        monkeypatch.setattr(
            llm_anthropic_vertex,
            "AsyncAnthropicVertex",
            partial(AsyncAnthropicVertex, http_client=client, max_retries=0),
        )
        result = await asyncio.to_thread(
            CliRunner().invoke,
            app,
            [
                "--no-update-check",
                "go",
                "--isolated",
                "--model",
                f"anthropic-vertex.{alias}",
                "--message",
                PROMPT,
            ],
            catch_exceptions=False,
        )

    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == REPLY
    (request,) = requests
    assert request.method == "POST"
    assert request.url.host == host
    assert request.url.path == (
        f"/v1/projects/offline-project/locations/{location}/publishers/anthropic/models/"
        f"{wire_model}:streamRawPredict"
    )
    assert request.headers["authorization"] == "Bearer offline-adc-token"
    assert "x-api-key" not in request.headers
    body = json.loads(request.content)
    assert body["stream"] is True
    assert body["anthropic_version"] == "vertex-2023-10-16"
    assert "model" not in body
    assert body["messages"][-1]["role"] == "user"
    assert body["messages"][-1]["content"][0]["text"] == PROMPT
    betas = request.headers.get("anthropic-beta", "")
    assert "thinking-binding-controls-2026-08-01" in betas
    assert body["thinking"]["block_binding"]["prefix_mismatch_behavior"] == "drop_block"
    tools = {tool["name"]: tool for tool in body.get("tools", [])}
    if os.name == "posix" and wire_model in {"claude-opus-5-6", "claude-sonnet-5-6"}:
        assert "exec_sandbox" in tools
    if "?web_search=on" in alias:
        assert tools["web_search"]["type"] == "web_search_20250305"
        assert "fine-grained-tool-streaming-2025-05-14" not in betas
        assert "code-execution-web-tools-2026-02-09" not in betas
