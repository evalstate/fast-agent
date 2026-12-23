"""TLS failures stay terminal and safe even when the SDK reports a timeout."""

import json
import ssl
from unittest.mock import Mock

import httpx2
import pytest
from openai import APITimeoutError

from fast_agent.constants import FAST_AGENT_PROVIDER_ERROR, FAST_AGENT_RETRY
from fast_agent.context import Context
from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.provider.tls_errors import (
    ProviderTLSConfigurationError,
    is_tls_verification_error,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.trace_export_atif import AtifRunSource, build_atif_trajectory
from fast_agent.session.trace_export_common import last_json_channel_object
from fast_agent.trace.mapping import agent_step
from fast_agent.types.llm_stop_reason import LlmStopReason

_SECRET = "sentinel-private-ca-or-bearer"


def _request_timeout() -> APITimeoutError:
    return APITimeoutError(request=httpx2.Request("POST", f"https://{_SECRET}.example"))


def _wrapped_verification_error() -> APITimeoutError:
    error = _request_timeout()
    error.__cause__ = httpx2.ConnectTimeout(_SECRET)
    error.__cause__.__cause__ = ssl.SSLCertVerificationError(_SECRET)
    return error


def test_verification_is_typed_and_follows_groups_and_context_cycles() -> None:
    error = TimeoutError("certificate verify failed")
    assert not is_tls_verification_error(error)
    error.__cause__ = ssl.SSLError("certificate verify failed")
    assert not is_tls_verification_error(error)
    grouped = ExceptionGroup("nested", [_wrapped_verification_error()])
    error.__context__ = grouped
    grouped.__cause__ = error
    assert is_tls_verification_error(error)


@pytest.mark.asyncio
async def test_timeout_while_handling_an_unrelated_tls_failure_still_retries() -> None:
    llm = OpenAILLM(context=Context(), model="gpt-4o-mini", api_key="test-key")
    llm.retry_count = 1
    llm.retry_backoff_seconds = 0
    attempts = 0

    async def attempt() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _request_timeout() from None
        return "ok"

    try:
        raise ssl.SSLCertVerificationError()
    except ssl.SSLCertVerificationError:
        result = await llm._execute_with_retry(attempt)
    assert result == "ok"
    assert attempts == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "earlier_timeout", "category", "remediation"),
    [
        ("verification", False, "tls_verification", "check_certificate_and_ca_trust"),
        ("verification", True, "tls_verification", "check_certificate_and_ca_trust"),
        ("configuration", False, "tls_configuration", "check_ca_trust_configuration"),
    ],
)
async def test_terminal_tls_result_retains_prior_retries_and_is_safe_to_export(
    kind: str,
    earlier_timeout: bool,
    category: str,
    remediation: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    llm = OpenAILLM(context=Context(), model="gpt-4o-mini", api_key="test-key")
    llm.retry_count = 2
    llm.retry_backoff_seconds = 0
    monkeypatch.setenv("FAST_AGENT_WEBDEBUG", "1")
    log_error = Mock()
    monkeypatch.setattr(llm.logger, "error", log_error)

    error: Exception
    if kind == "verification":
        error = _wrapped_verification_error()
    else:
        error = ProviderTLSConfigurationError()
        error.__cause__ = FileNotFoundError(_SECRET)

    attempts = 0
    events: list[str] = []
    failures: list[Exception] = []
    llm.add_stream_listener(lambda chunk: events.append(chunk.event))

    async def attempt() -> None:
        nonlocal attempts
        attempts += 1
        if earlier_timeout and attempts == 1:
            # Genuine timeouts still retry.
            raise APITimeoutError(request=httpx2.Request("POST", "https://test.invalid"))
        llm._record_stream_outcome(None, error=error, model=_SECRET, timeout_seconds=1)
        raise error

    def final_error_handler(failure: Exception):
        failures.append(failure)
        return llm._handle_retry_failure(failure)

    reply = await llm._execute_with_retry(attempt, on_final_error=final_error_handler)
    assert attempts == (2 if earlier_timeout else 1)
    assert events == ["rollback"] * attempts
    assert reply.stop_reason == LlmStopReason.ERROR
    assert category in reply.content[0].text
    assert "Check" in reply.content[0].text
    assert _SECRET not in reply.model_dump_json()

    retry = last_json_channel_object(reply, FAST_AGENT_RETRY)
    assert (retry is not None) == earlier_timeout
    if retry:
        records = retry["retries"]
        assert isinstance(records, list)
        assert [item["error_type"] for item in records] == ["APITimeoutError"]

    provider_error = last_json_channel_object(reply, FAST_AGENT_PROVIDER_ERROR)
    assert provider_error is not None
    assert provider_error["category"] == category
    assert provider_error["remediation"] == remediation
    (failure,) = failures
    assert failure.__cause__ is None
    assert failure.__context__ is None

    log_error.assert_called_once()
    assert "exc_info" not in log_error.call_args.kwargs
    data = log_error.call_args.kwargs["data"]
    assert data["category"] == category
    assert data["remediation"] == remediation
    assert not data["stream_timing"]["timed_out"]
    assert _SECRET not in repr(log_error.call_args)
    assert _SECRET not in "".join(capsys.readouterr())

    live = agent_step(Prompt.assistant(""), {}, None, live=True, failure=failure)
    replay = agent_step(reply, {}, None)
    for projected in (live, replay):
        assert projected["error"]["code"] == category
        assert projected["extensions"]["ai.fast-agent"]["remediation"] == remediation
        assert _SECRET not in json.dumps(projected)

    legacy = build_atif_trajectory(
        AtifRunSource(
            session_id="test",
            agent_name="agent",
            model_name="model",
            provider="openai",
            history=[reply],
            message_timestamps=(None,),
        )
    ).to_json_dict()
    assert legacy["steps"][0]["extra"]["provider_error"] == provider_error
    assert _SECRET not in json.dumps(legacy)
