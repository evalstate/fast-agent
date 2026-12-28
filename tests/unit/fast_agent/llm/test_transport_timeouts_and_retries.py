"""Contract tests for SDK timeout/retry alignment, TTFT vs idle timeouts, and ATIF retries."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import httpx2
import pytest
from openai import APIStatusError, AuthenticationError, NotFoundError, Timeout
from openai._models import FinalRequestOptions

from fast_agent.constants import (
    DEFAULT_GENERIC_STREAM_START_TIMEOUT,
    DEFAULT_GENERIC_STREAMING_TIMEOUT,
)
from fast_agent.context import Context
from fast_agent.llm.provider.openai.llm_generic import GenericLLM
from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.provider.streaming_timeouts import (
    StreamIdleTimeoutError,
    with_stream_idle_timeout,
)
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.trace_export_atif import AtifRunSource, build_atif_trajectory

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fast_agent.types import PromptMessageExtended


@pytest.mark.asyncio
async def test_plain_http_chat_does_not_upgrade_with_implicit_roots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    async def redirect(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.read(4096)
        port = writer.get_extra_info("sockname")[1]
        writer.write(
            b"HTTP/1.1 307 Temporary Redirect\r\n"
            + f"Location: https://127.0.0.1:{port}/v1/models\r\n".encode()
            + b"Content-Length: 0\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        writer.close()

    async with await asyncio.start_server(redirect, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        llm = OpenAILLM(
            context=Context(),
            model="local",
            api_key="unused",
            base_url=f"http://127.0.0.1:{port}/v1",
        )
        async with llm._openai_client() as client:
            with pytest.raises(APIStatusError) as exc:
                await client.models.list()
    assert exc.value.status_code == 307


def test_openai_client_disables_sdk_retries_and_scopes_read_none_to_streaming() -> None:
    from fast_agent.llm.provider.openai.llm_openai import _openai_streaming_timeout

    llm = OpenAILLM(context=Context(), model="gpt-4o-mini", api_key="test-key")
    client = llm._openai_client()

    assert client.max_retries == 0
    assert isinstance(client.timeout, Timeout)
    assert client.timeout.connect == 5.0
    assert client.timeout.read is not None and client.timeout.read > 0

    # Unguarded helper requests keep the SDK's finite default read timeout.
    files_req = client._build_request(FinalRequestOptions.construct(method="post", url="/files"))
    assert files_req.extensions["timeout"]["read"] == client.timeout.read

    # Guarded streaming requests pass _openai_streaming_timeout() with read=None.
    stream_timeout = _openai_streaming_timeout()
    assert stream_timeout.connect == 5.0
    assert stream_timeout.read is None
    stream_req = client._build_request(
        FinalRequestOptions.construct(
            method="post", url="/chat/completions", timeout=stream_timeout
        )
    )
    assert stream_req.extensions["timeout"]["read"] is None
    assert stream_req.extensions["timeout"]["connect"] == 5.0


@pytest.mark.asyncio
async def test_with_stream_idle_timeout_separates_first_event_and_chunk_idle() -> None:
    async def slow_first_then_fast() -> AsyncIterator[str]:
        await asyncio.sleep(0.06)
        yield "first"
        await asyncio.sleep(0.01)
        yield "second"

    timed = with_stream_idle_timeout(
        slow_first_then_fast(),
        idle_timeout_seconds=0.03,
        first_event_timeout_seconds=0.2,
    )
    items = [item async for item in timed]
    assert items == ["first", "second"]
    assert timed.timing.events_received == 2

    async def fast_first_then_stall() -> AsyncIterator[str]:
        yield "first"
        await asyncio.sleep(0.2)
        yield "never"

    timed_stall = with_stream_idle_timeout(
        fast_first_then_stall(),
        idle_timeout_seconds=0.03,
        first_event_timeout_seconds=0.2,
    )
    with pytest.raises(StreamIdleTimeoutError) as exc_info:
        async for _ in timed_stall:
            pass
    assert exc_info.value.timeout_seconds == 0.03
    assert exc_info.value.events_received == 1

    async def stall_before_first() -> AsyncIterator[str]:
        await asyncio.sleep(0.2)
        yield "never"

    timed_ttft = with_stream_idle_timeout(
        stall_before_first(),
        idle_timeout_seconds=0.5,
        first_event_timeout_seconds=0.03,
    )
    with pytest.raises(StreamIdleTimeoutError) as ttft_exc:
        async for _ in timed_ttft:
            pass
    assert ttft_exc.value.timeout_seconds == 0.03
    assert ttft_exc.value.events_received == 0


def test_generic_llm_raises_unpinned_timeouts_and_preserves_explicit_overrides() -> None:
    llm = GenericLLM(context=Context(), model="qwen3")

    unpinned = llm.get_request_params()
    assert unpinned.streaming_timeout == DEFAULT_GENERIC_STREAMING_TIMEOUT
    assert "streaming_timeout" not in unpinned.model_fields_set
    assert llm._stream_start_timeout(unpinned) == DEFAULT_GENERIC_STREAM_START_TIMEOUT

    pinned_low = llm.get_request_params(RequestParams(streaming_timeout=45.0))
    assert pinned_low.streaming_timeout == 45.0
    assert "streaming_timeout" in pinned_low.model_fields_set
    assert llm._stream_start_timeout(pinned_low) == 45.0

    pinned_none = llm.get_request_params(RequestParams(streaming_timeout=None))
    assert pinned_none.streaming_timeout is None
    assert "streaming_timeout" in pinned_none.model_fields_set
    assert llm._stream_start_timeout(pinned_none) is None

    pinned_high = llm.get_request_params(RequestParams(streaming_timeout=900.0))
    assert pinned_high.streaming_timeout == 900.0
    assert llm._stream_start_timeout(pinned_high) == 900.0


@pytest.mark.asyncio
async def test_exponential_backoff_with_bounded_jitter_matches_sleep(monkeypatch) -> None:
    llm = GenericLLM(context=Context(), model="qwen3")
    llm.retry_count = 3
    llm.retry_backoff_seconds = 10.0

    llm._retry_jitter = lambda lo, hi: lo
    assert [llm._retry_wait_seconds(i) for i in range(3)] == [7.5, 15.0, 30.0]

    llm._retry_jitter = lambda lo, hi: hi
    assert [llm._retry_wait_seconds(i) for i in range(3)] == [12.5, 25.0, 50.0]

    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    llm._retry_jitter = lambda lo, hi: 1.1
    attempts = 0

    async def flaky(_messages: object) -> PromptMessageExtended:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise StreamIdleTimeoutError(300.0, events_received=0)
        return Prompt.assistant("ok")

    response = await llm._execute_with_retry(flaky, [])
    assert slept == [11.0, 22.0]
    history = [Prompt.user("hi"), response]
    trajectory = build_atif_trajectory(
        AtifRunSource(
            session_id="test-backoff",
            agent_name="test",
            model_name="qwen3",
            provider="generic",
            history=history,
            message_timestamps=(None,) * len(history),
        )
    )
    agent_step = next(step for step in trajectory.steps if step.source == "agent")
    assert agent_step.extra is not None
    assert [r["wait_seconds"] for r in agent_step.extra["retry"]["retries"]] == [11.0, 22.0]


@pytest.mark.asyncio
async def test_generic_retries_pre_output_404_while_openai_and_401_fail_fast() -> None:
    request = httpx2.Request("POST", "http://localhost:8000/v1/chat/completions")
    err_404 = NotFoundError("not ready", response=httpx2.Response(404, request=request), body=None)
    err_401 = AuthenticationError(
        "bad key", response=httpx2.Response(401, request=request), body=None
    )

    generic = GenericLLM(context=Context(), model="qwen3")
    generic.retry_count = 2
    generic.retry_backoff_seconds = 0.0
    generic_calls = 0

    async def generic_flaky_404(_messages: object) -> PromptMessageExtended:
        nonlocal generic_calls
        generic_calls += 1
        if generic_calls == 1:
            raise err_404
        return Prompt.assistant("ready")

    result = await generic._execute_with_retry(generic_flaky_404, [])
    assert generic_calls == 2
    assert result.first_text() == "ready"

    openai_llm = OpenAILLM(context=Context(), model="gpt-4o-mini", api_key="test-key")
    openai_llm.retry_count = 2
    openai_llm.retry_backoff_seconds = 0.0
    openai_calls = 0

    async def openai_404(_messages: object) -> PromptMessageExtended:
        nonlocal openai_calls
        openai_calls += 1
        raise err_404

    with pytest.raises(NotFoundError):
        await openai_llm._execute_with_retry(openai_404, [])
    assert openai_calls == 1

    auth_calls = 0

    async def generic_401(_messages: object) -> PromptMessageExtended:
        nonlocal auth_calls
        auth_calls += 1
        raise err_401

    with pytest.raises(AuthenticationError):
        await generic._execute_with_retry(generic_401, [])
    assert auth_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["503", "idle_timeout"])
async def test_generic_transient_retry_records_atif_attempt_counts(failure_kind: str) -> None:
    llm = GenericLLM(context=Context(), model="qwen3")
    llm.retry_count = 2
    llm.retry_backoff_seconds = 0.0
    attempts = 0

    async def transient(_messages: object) -> PromptMessageExtended:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            if failure_kind == "503":
                request = httpx2.Request("POST", "http://localhost:8000/v1/chat/completions")
                raise APIStatusError(
                    "Service Unavailable",
                    response=httpx2.Response(503, request=request),
                    body=None,
                )
            raise StreamIdleTimeoutError(300.0, events_received=0)
        return Prompt.assistant("recovered")

    response = await llm._execute_with_retry(transient, [])
    assert attempts == 2

    history = [Prompt.user("hello"), response]
    trajectory = build_atif_trajectory(
        AtifRunSource(
            session_id=f"test-atif-{failure_kind}",
            agent_name="generic-agent",
            model_name="qwen3",
            provider="generic",
            history=history,
            message_timestamps=(None,) * len(history),
        )
    )
    agent_step = next(step for step in trajectory.steps if step.source == "agent")
    assert agent_step.extra is not None
    assert agent_step.extra["retry"]["provider_attempts"] == 2
    assert agent_step.llm_call_count == 2


def test_extended_stream_timeouts_apply_to_custom_openai_hf_dedicated_and_openresponses() -> None:
    from fast_agent.config import HuggingFaceSettings, OpenAISettings, Settings
    from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
    from fast_agent.llm.provider.openai.openresponses import OpenResponsesLLM
    from fast_agent.llm.provider.openai.responses import ResponsesLLM

    # 1) Custom-base_url OpenAILLM & ResponsesLLM get 300s idle / 600s start; official keeps 150s
    custom_oa_ctx = Context(
        config=Settings(openai=OpenAISettings(base_url="http://localhost:8000/v1", api_key="local"))
    )
    custom_oa = OpenAILLM(context=custom_oa_ctx, model="Qwen/Qwen4-35B-A3B-FP8")
    oa_params = custom_oa.get_request_params()
    assert oa_params.streaming_timeout == DEFAULT_GENERIC_STREAMING_TIMEOUT
    assert "streaming_timeout" not in oa_params.model_fields_set
    assert custom_oa._stream_start_timeout(oa_params) == DEFAULT_GENERIC_STREAM_START_TIMEOUT
    oa_override = custom_oa.get_request_params(RequestParams(streaming_timeout=45.0))
    assert oa_override.streaming_timeout == 45.0
    assert custom_oa._stream_start_timeout(oa_override) == 45.0

    official_oa = OpenAILLM(context=Context(config=Settings()), model="gpt-4.1-mini", api_key="k")
    official_params = official_oa.get_request_params()
    assert official_params.streaming_timeout == 150.0
    assert official_oa._stream_start_timeout(official_params) == 150.0

    custom_resp = ResponsesLLM(context=custom_oa_ctx, model="gpt-5-mini")
    resp_params = custom_resp.get_request_params()
    assert resp_params.streaming_timeout == DEFAULT_GENERIC_STREAMING_TIMEOUT
    assert custom_resp._stream_start_timeout(resp_params) == DEFAULT_GENERIC_STREAM_START_TIMEOUT

    # 2) Dedicated HuggingFace endpoint gets 300s/600s; router.huggingface.co keeps standard 150s
    dedicated_hf = HuggingFaceLLM(
        context=Context(
            config=Settings(
                hf=HuggingFaceSettings(
                    base_url="https://qwen4.us-east-1.aws.endpoints.huggingface.cloud/v1"
                )
            )
        ),
        model="Qwen/Qwen4-35B-A3B-FP8",
    )
    hf_params = dedicated_hf.get_request_params()
    assert hf_params.streaming_timeout == DEFAULT_GENERIC_STREAMING_TIMEOUT
    assert dedicated_hf._stream_start_timeout(hf_params) == DEFAULT_GENERIC_STREAM_START_TIMEOUT

    router_hf = HuggingFaceLLM(
        context=Context(config=Settings()), model="moonshotai/Kimi-K2-Instruct"
    )
    router_params = router_hf.get_request_params()
    assert router_params.streaming_timeout == 150.0
    assert router_hf._stream_start_timeout(router_params) == 150.0

    # 3) OpenResponsesLLM (--local / llamacpp) gets 300s idle / 600s TTFT start floor
    open_resp = OpenResponsesLLM(context=Context(config=Settings()), model="llamacpp-local")
    or_params = open_resp.get_request_params()
    assert or_params.streaming_timeout == DEFAULT_GENERIC_STREAMING_TIMEOUT
    assert "streaming_timeout" not in or_params.model_fields_set
    assert open_resp._stream_start_timeout(or_params) == DEFAULT_GENERIC_STREAM_START_TIMEOUT
    or_override = open_resp.get_request_params(RequestParams(streaming_timeout=45.0))
    assert or_override.streaming_timeout == 45.0
    assert open_resp._stream_start_timeout(or_override) == 45.0
