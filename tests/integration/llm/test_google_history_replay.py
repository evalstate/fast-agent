"""Offline Gemini tool replay and cache accounting through the real Google SDK."""

from __future__ import annotations

import json
from collections import deque
from typing import TYPE_CHECKING, Any

import httpx
import pytest
import pytest_asyncio
from atif import load
from atif.v2 import AtifTrajectoriesDocument
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials

from fast_agent import FastAgent, trace
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.agents.tool_runner import ToolRunner
from fast_agent.constants import GOOGLE_SIGNED_PARTS
from fast_agent.history.history_exporter import HistoryExporter
from fast_agent.llm.turn_summary import build_turn_summary
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompts.prompt_load import load_transcript_into_agent

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

pytestmark = [pytest.mark.integration, pytest.mark.simulated_endpoints, pytest.mark.asyncio]

MODEL = "gemini-helium"
SWITCHED_MODEL = "gemini-3.8-flash"


def flex_route(model: str) -> str:
    return f"google.{model}?service_tier=flex&ptc=false"


Reply = tuple[str, list[dict[str, Any]]]
Exchange = tuple[deque[Reply], list[dict[str, Any]]]

INITIAL_TEXT = "What is the forecast for Paris?"
FINAL_PART = {"text": "Paris is sunny.", "thoughtSignature": "ZmluYWw="}
CALL_PART = {
    "functionCall": {"id": "forecast-1", "name": "forecast", "args": {"city": "Paris"}},
    "thoughtSignature": "Y2FsbA==",
}
INTERLEAVED_PARTS = [
    {"text": "I will look that up.", "thoughtSignature": "cHJlZmFjZQ=="},
    CALL_PART,
    {"thoughtSignature": "b3BhcXVl"},
    {"text": "Checking the latest data.", "thoughtSignature": "cG9zdHNjcmlwdA=="},
]
RESULT_PART = {
    "functionResponse": {
        "id": "forecast-1",
        "name": "forecast",
        "response": {"result": "Sunny in Paris"},
    }
}


def tool_exchange(call_parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"role": "user", "parts": [{"text": INITIAL_TEXT}]},
        {"role": "model", "parts": call_parts},
        {"role": "user", "parts": [RESULT_PART]},
    ]


def candidate(*parts: dict[str, Any]) -> dict[str, Any]:
    return {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}]}


@pytest_asyncio.fixture
async def google_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Exchange]:
    replies: deque[Reply] = deque()
    requests: list[dict[str, Any]] = []
    vertex = False

    def respond(request: httpx.Request) -> httpx.Response:
        model, chunks = replies.popleft()
        assert request.url.path.endswith(f"/models/{model}:streamGenerateContent")
        requests.append(json.loads(request.content))
        if vertex:
            assert request.url.host == "aiplatform.googleapis.com"
            assert request.url.path.startswith("/v1beta1/projects/cloud-test/locations/global/")
            assert "serviceTier" not in requests[-1]
            assert "x-goog-api-key" not in request.headers
            assert "x-developer-only" not in request.headers
            assert "x-vertex-ai-llm-shared-request-type" not in request.headers
            assert request.headers["authorization"] == "Bearer test-adc"
        else:
            assert request.url.host == "generativelanguage.googleapis.com"
            assert requests[-1]["serviceTier"] == "flex"
        assert request.url.params["alt"] == "sse"
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks),
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path / ".fast-agent"))
    monkeypatch.delenv("GOOGLE__VERTEX_AI__ENABLED", raising=False)
    (tmp_path / "fastagent.config.yaml").write_text("logger:\n  type: none\n", encoding="utf-8")
    real_client = genai.Client

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport:

        def create_client(*, http_options: types.HttpOptions | None, **kwargs: Any) -> genai.Client:
            nonlocal vertex
            vertex = bool(kwargs.get("vertexai"))
            if vertex:
                assert "api_key" not in kwargs
            http_options = http_options or types.HttpOptions()
            http_options.httpx_async_client = transport
            http_options.retry_options = types.HttpRetryOptions(attempts=1)
            return real_client(http_options=http_options, **kwargs)

        for variable in (
            "GOOGLE_GENAI_API_VERSION",
            "GOOGLE_GENAI_USE_VERTEXAI",
            "GOOGLE_GENAI_HTTP_CLIENT",
        ):
            monkeypatch.delenv(variable, raising=False)
        monkeypatch.setenv("GOOGLE_API_KEY", "developer-env-key")
        monkeypatch.setattr(
            "google.auth.default", lambda **_: (Credentials(token="test-adc"), "cloud-test")
        )
        monkeypatch.setattr(genai, "Client", create_client)
        yield replies, requests


def make_weather_agent(visited: list[str]) -> FastAgent:
    fast = FastAgent(
        "Google replay test",
        config_path="fastagent.config.yaml",
        parse_cli_args=False,
        quiet=True,
        no_home=True,
        isolated=True,
    )

    def forecast(city: str) -> str:
        """Look up the local forecast."""
        visited.append(city)
        return f"Sunny in {city}"

    @fast.agent(model=flex_route(MODEL), function_tools=[forecast], api_key="offline-test")
    async def weather() -> None:
        pass

    return fast


@pytest.mark.parametrize("replay", ["reload", "switch"])
@pytest.mark.parametrize(
    "call_parts", [[CALL_PART], INTERLEAVED_PARTS], ids=["tool", "interleaved"]
)
async def test_google_tool_history_replays_like_warm_history(
    tmp_path: Path,
    google_transport: Exchange,
    call_parts: list[dict[str, Any]],
    replay: str,
) -> None:
    replies, requests = google_transport
    history_file = tmp_path / "history.json"
    visited: list[str] = []
    followup = "Summarize the forecast."
    summary = {"text": "Sunny."}
    switch_prompt = "Which city?"
    continuation = [
        *tool_exchange(call_parts),
        {"role": "model", "parts": [FINAL_PART]},
        {"role": "user", "parts": [{"text": followup}]},
    ]
    replies.extend(
        [
            (MODEL, [candidate(*call_parts)]),
            (MODEL, [candidate(FINAL_PART)]),
            (MODEL, [candidate(summary)]),
        ]
    )

    async with make_weather_agent(visited).run() as app:
        assert await app.default.send(INITIAL_TEXT) == FINAL_PART["text"]
        assert requests[1]["contents"] == tool_exchange(call_parts)
        if replay == "reload":
            await HistoryExporter.save(app.default, str(history_file))

        assert await app.default.send(followup) == summary["text"]
        assert requests[2]["contents"] == continuation

        if replay == "switch":
            original_llm = app.default.llm
            await app.default.set_model(flex_route(SWITCHED_MODEL))
            assert app.default.llm is not original_llm
            replies.append((SWITCHED_MODEL, [candidate({"text": "Paris."})]))
            assert await app.default.send(switch_prompt) == "Paris."

    if replay == "reload":
        async with make_weather_agent(visited).run() as app:
            load_transcript_into_agent(app.default, history_file)
            replies.append((MODEL, [candidate(summary)]))
            assert await app.default.send(followup) == summary["text"]

    assert visited == ["Paris"], "Replaying history must not execute the tool again"
    assert len(requests) == 4
    if replay == "reload":
        assert requests[3]["contents"] == requests[2]["contents"]
    else:
        assert requests[3]["contents"] == [
            *continuation,
            {"role": "model", "parts": [summary]},
            {"role": "user", "parts": [{"text": switch_prompt}]},
        ]


async def test_google_pending_tool_turn_resumes_after_reload(
    tmp_path: Path, google_transport: Exchange
) -> None:
    replies, requests = google_transport
    history_file = tmp_path / "pending.json"
    visited: list[str] = []
    replies.extend([(MODEL, [candidate(*INTERLEAVED_PARTS)]), (MODEL, [candidate(FINAL_PART)])])

    async with make_weather_agent(visited).run() as app:
        agent = app.default
        assert isinstance(agent, ToolAgent)
        # Stop iterating before the runner executes the tool or sends its result.
        pending = await anext(ToolRunner(agent=agent, messages=[Prompt.user(INITIAL_TEXT)]))
        assert pending.tool_calls and list(pending.tool_calls) == ["forecast-1"]
        await HistoryExporter.save(agent, str(history_file))

    assert not visited
    assert len(requests) == 1

    async with make_weather_agent(visited).run() as app:
        agent = app.default
        load_transcript_into_agent(agent, history_file)
        result = await agent.run_tools(agent.message_history[-1])
        assert await agent.send(result) == FINAL_PART["text"]

    assert visited == ["Paris"]
    assert len(requests) == 2
    # Resume the current turn with only the function response, no new user text.
    assert requests[1]["contents"] == tool_exchange(INTERLEAVED_PARTS)


@pytest.mark.parametrize("vertex", [False, True], ids=["developer-flex", "vertex-standard"])
async def test_google_stream_cache_accounting_in_atif_v2(
    tmp_path: Path, google_transport: Exchange, vertex: bool
) -> None:
    replies, requests = google_transport
    if vertex:
        # Both routes are configured. The explicit Vertex route must not inherit
        # the Developer key, proxy headers, transport endpoint, or default tier.
        (tmp_path / "fastagent.config.yaml").write_text(
            "logger:\n  type: none\n"
            "google:\n"
            "  api_key: developer-only\n"
            "  base_url: https://developer.invalid\n"
            "  default_headers: {X-Developer-Only: private}\n"
            "  service_tier: flex\n"
            "  vertex_ai: {project_id: cloud-test, location: global}\n",
            encoding="utf-8",
        )
    fast = FastAgent(
        "Google cache test",
        config_path="fastagent.config.yaml",
        parse_cli_args=False,
        quiet=True,
        no_home=True,
        isolated=True,
    )

    @fast.agent(
        model="google-vertex.helium?ptc=false" if vertex else flex_route(MODEL),
        api_key=None if vertex else "offline-test",
    )
    async def summarize() -> None:
        pass

    prompts = ("Summarize the introduction.", "Now summarize the conclusion.")
    answers = ("Introduction summary.", "Conclusion summary.")
    usage = (
        {
            "promptTokenCount": 7200,
            "cachedContentTokenCount": 0,
            "candidatesTokenCount": 7,
            "thoughtsTokenCount": 3,
            "totalTokenCount": 7210,
        },
        {
            "promptTokenCount": 7500,
            "cachedContentTokenCount": 5120,
            "candidatesTokenCount": 11,
            "thoughtsTokenCount": 5,
            "totalTokenCount": 7516,
        },
    )
    signature = "c2lnbmVkLWNhY2hlLW1hcmtlcg=="
    tier = {"trafficType": "ON_DEMAND"} if vertex else {"serviceTier": "flex"}
    for answer, counts in zip(answers, usage, strict=True):
        # Usage arrives after the candidate, in a chunk without content.
        replies.append(
            (
                MODEL,
                [
                    candidate({"text": answer, "thoughtSignature": signature}),
                    {"usageMetadata": {**counts, **tier}},
                ],
            )
        )

    output = tmp_path / "google-cache.atif.jsonl"
    async with fast.run() as app:
        async with trace.capture_run(output):
            assert [await app.default.send(prompt) for prompt in prompts] == list(answers)
        accumulated = app.default.usage_accumulator
        assert accumulated is not None
        receipt = build_turn_summary(main_turn_attempts=accumulated.turns)

    assert len(requests) == 2
    assert (receipt.input_tokens, receipt.cached_input_tokens, receipt.uncached_input_tokens) == (
        14700,
        5120,
        9580,
    )

    assert requests[1]["contents"][1]["parts"][0]["thoughtSignature"] == signature
    for path in (output, output.with_name("google-cache.atif-e.jsonl")):
        serialized = path.read_text(encoding="utf-8")
        assert signature not in serialized
        assert GOOGLE_SIGNED_PARTS not in serialized
    document = load(output)
    assert isinstance(document, AtifTrajectoriesDocument)
    assert document.meta.schema_version == "ATIF-v2.0"
    (root,) = document.trajectories
    cold, warm = [step for step in root.steps if step.source == "agent"]
    assert (cold.message_text, warm.message_text) == answers
    for step, expected in ((cold, (7200, 0, 10, 3)), (warm, (7500, 5120, 16, 5))):
        metrics = step.metrics
        assert metrics is not None
        assert metrics.extensions is not None
        assert step.model is not None
        assert step.model.provider == ("google-vertex" if vertex else "google")
        assert metrics.extensions["ai.fast-agent"]["service_tier"] == (
            "standard" if vertex else "flex"
        )
        # Cached input and reasoning output are subsets, not additional tokens.
        assert (
            metrics.input_tokens,
            metrics.cache_read_tokens,
            metrics.output_tokens,
            metrics.reasoning_tokens,
        ) == expected
        assert metrics.cache_write_tokens is None  # Not reported by native Gemini.

    totals = root.trajectory.final_metrics
    assert totals is not None
    assert totals.total_llm_calls == 2
    assert totals.total_input_tokens == 14700
    assert totals.total_cache_read_tokens == 5120
    assert totals.total_cache_write_tokens is None
    assert totals.total_output_tokens == 26
    assert totals.total_reasoning_tokens == 8
