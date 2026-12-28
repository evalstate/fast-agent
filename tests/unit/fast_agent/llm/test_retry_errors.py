import httpx2
import pytest
from anthropic import BadRequestError as AnthropicBadRequestError
from anthropic import RequestTooLargeError as AnthropicRequestTooLargeError
from openai import APIError as OpenAIAPIError
from openai import BadRequestError as OpenAIBadRequestError

from fast_agent.core.exceptions import ModelConfigError, ProviderKeyError
from fast_agent.llm.fastagent_llm import FastAgentLLM
from fast_agent.llm.provider.openai.responses_websocket import ResponsesWebSocketError


def test_provider_key_errors_with_retryable_terms_are_not_fatal() -> None:
    error = ProviderKeyError("Provider unavailable", "QUOTA exhausted; retry after timeout")

    assert FastAgentLLM._is_fatal_retry_error(error) is False


def test_provider_key_errors_without_retryable_terms_are_fatal() -> None:
    error = ProviderKeyError("Missing API key")

    assert FastAgentLLM._is_fatal_retry_error(error) is True


def test_model_config_errors_are_fatal() -> None:
    error = ModelConfigError("Set model directly in metadata, not extra_body")

    assert FastAgentLLM._is_fatal_retry_error(error) is True


def test_context_length_code_is_fatal() -> None:
    error = RuntimeError("request failed (code: context_length_exceeded)")

    assert FastAgentLLM._is_fatal_retry_error(error) is True


def test_openai_api_error_context_length_code_is_fatal() -> None:
    error = OpenAIAPIError(
        "Your input exceeds the context window.",
        httpx2.Request("POST", "https://api.openai.com/v1/responses"),
        body={"code": "context_length_exceeded"},
    )

    assert "context_length_exceeded" not in str(error)
    assert FastAgentLLM._is_fatal_retry_error(error) is True


def test_openai_bad_request_is_fatal() -> None:
    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx2.Response(400, request=request)
    error = OpenAIBadRequestError(
        "input exceeds the context window",
        response=response,
        body={"code": "context_length_exceeded"},
    )

    assert FastAgentLLM._is_fatal_retry_error(error) is True


def test_openai_api_error_with_non_string_code_is_not_fatal() -> None:
    error = OpenAIAPIError(
        "rate limited",
        httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions"),
        body={"code": 429},
    )

    # The SDK may normalize numeric response codes; classification must remain retryable.
    assert FastAgentLLM._is_fatal_retry_error(error) is False


def test_anthropic_bad_request_is_fatal() -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(400, request=request)
    error = AnthropicBadRequestError(
        "prompt is too long",
        response=response,
        body={"error": {"type": "invalid_request_error"}},
    )

    assert FastAgentLLM._is_fatal_retry_error(error) is True


def test_anthropic_request_too_large_skips_retry_without_raising() -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(413, request=request)
    error = AnthropicRequestTooLargeError(
        "Request body too large.",
        response=response,
        body={"error": {"type": "request_too_large"}},
    )

    assert FastAgentLLM._is_request_too_large(error) is True
    assert FastAgentLLM._is_fatal_retry_error(error) is False


def test_openai_api_error_subclass_outside_sdk_module_is_classified() -> None:
    class WrappedOpenAIError(OpenAIAPIError):
        pass

    error = WrappedOpenAIError(
        "Your input exceeds the context window.",
        httpx2.Request("POST", "https://api.openai.com/v1/responses"),
        body={"code": "context_length_exceeded"},
    )

    assert FastAgentLLM._is_fatal_retry_error(error) is True


@pytest.mark.parametrize(
    ("code", "status"),
    [("model_not_supported", None), ("context_length_exceeded", None), (None, 400)],
)
def test_websocket_request_errors_are_fatal(code: str | None, status: int | None) -> None:
    error = ResponsesWebSocketError("Request rejected", error_code=code, status=status)

    assert FastAgentLLM._is_fatal_retry_error(error) is True


@pytest.mark.parametrize("status", [None, 429, 500, 503])
def test_websocket_transient_errors_remain_retryable(status: int | None) -> None:
    error = ResponsesWebSocketError("Temporarily unavailable", status=status)

    assert FastAgentLLM._is_fatal_retry_error(error) is False


def test_openai_unsupported_model_is_fatal() -> None:
    error = OpenAIAPIError(
        "The requested model is not supported.",
        httpx2.Request("POST", "https://api.openai.com/v1/responses"),
        body={"code": "model_not_supported"},
    )

    assert FastAgentLLM._is_fatal_retry_error(error) is True


@pytest.mark.parametrize(
    ("status", "too_large"), [(413, True), (400, False), (429, False), (None, False)]
)
def test_request_too_large_is_recognised_from_its_status(
    status: int | None, too_large: bool
) -> None:
    assert (
        FastAgentLLM._is_request_too_large(ResponsesWebSocketError("rejected", status=status))
        is too_large
    )


def test_request_too_large_is_not_fatal() -> None:
    """413 skips retries but keeps the provider's error response (not a raise)."""
    from openai import APIStatusError

    request = httpx2.Request("POST", "https://router.huggingface.co/v1/chat/completions")
    error = APIStatusError(
        "Error code: 413", response=httpx2.Response(413, request=request), body=None
    )

    assert FastAgentLLM._is_request_too_large(error) is True
    assert FastAgentLLM._is_fatal_retry_error(error) is False


@pytest.mark.parametrize("status", [401, 403, 405, 418, 422])
def test_openai_non_transient_4xx_errors_are_fatal(status: int) -> None:
    from openai import (
        APIStatusError,
        AuthenticationError,
        PermissionDeniedError,
        UnprocessableEntityError,
    )

    request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx2.Response(status, request=request)
    cls_map = {
        401: AuthenticationError,
        403: PermissionDeniedError,
        422: UnprocessableEntityError,
    }
    exc_cls = cls_map.get(status, APIStatusError)
    error = exc_cls(f"HTTP {status}", response=response, body=None)

    assert FastAgentLLM._is_fatal_retry_error(error) is True


@pytest.mark.parametrize("status", [401, 403, 422])
def test_anthropic_non_transient_4xx_errors_are_fatal(status: int) -> None:
    from anthropic import (
        APIStatusError,
        AuthenticationError,
        PermissionDeniedError,
        UnprocessableEntityError,
    )

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request)
    cls_map = {
        401: AuthenticationError,
        403: PermissionDeniedError,
        422: UnprocessableEntityError,
    }
    exc_cls = cls_map.get(status, APIStatusError)
    error = exc_cls(f"HTTP {status}", response=response, body=None)

    assert FastAgentLLM._is_fatal_retry_error(error) is True


@pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503, 504])
def test_openai_transient_status_errors_remain_retryable(status: int) -> None:
    from openai import APIStatusError

    request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx2.Response(status, request=request)
    error = APIStatusError(f"HTTP {status}", response=response, body=None)

    assert FastAgentLLM._is_fatal_retry_error(error) is False


def test_not_found_404_only_retries_pre_output_on_generic_provider() -> None:
    from openai import NotFoundError

    from fast_agent.llm.provider_types import Provider

    request = httpx2.Request("POST", "http://localhost:8000/v1/chat/completions")
    error = NotFoundError(
        "model loading", response=httpx2.Response(404, request=request), body=None
    )

    assert FastAgentLLM._is_fatal_retry_error(error) is True
    assert FastAgentLLM._is_fatal_retry_error(error, provider=Provider.OPENAI) is True
    assert FastAgentLLM._is_fatal_retry_error(error, provider=Provider.ANTHROPIC) is True
    assert FastAgentLLM._is_fatal_retry_error(error, provider=Provider.GENERIC) is False
    assert (
        FastAgentLLM._is_fatal_retry_error(
            error, provider=Provider.GENERIC, stream_events_received=0
        )
        is False
    )
    assert (
        FastAgentLLM._is_fatal_retry_error(
            error, provider=Provider.GENERIC, stream_events_received=1
        )
        is True
    )
