from __future__ import annotations

from typing import ClassVar

import httpx
import pytest

from fast_agent.config import Settings
from fast_agent.context import Context
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.openrouter_model_lookup import (
    OpenRouterModelLookupResult,
    clear_openrouter_model_cache,
    list_openrouter_model_specs_sync,
    lookup_openrouter_models,
    register_runtime_openrouter_models,
)
from fast_agent.llm.provider.openai.llm_openrouter import OpenRouterLLM
from fast_agent.llm.provider_types import Provider


def _make_result() -> OpenRouterModelLookupResult:
    return OpenRouterModelLookupResult.model_validate(
        {
            "models": [
                {
                    "id": "google/gemini-2.5-pro",
                    "context_length": 1_048_576,
                    "architecture": {"input_modalities": [" text ", "IMAGE"]},
                    "top_provider": {
                        "context_length": 1_048_576,
                        "max_completion_tokens": 65_536,
                    },
                    "supported_parameters": [" STRUCTURED_OUTPUTS "],
                },
                {
                    "id": "openai/gpt-4.1-mini",
                    "context_length": 128_000,
                    "architecture": {"input_modalities": ["text"]},
                    "top_provider": {
                        "context_length": 128_000,
                        "max_completion_tokens": 16_384,
                    },
                    "supported_parameters": [" RESPONSE_FORMAT "],
                },
            ]
        }
    )


class _FakeAsyncClient:
    responses: ClassVar[list[httpx.Response]] = []
    calls: ClassVar[list[tuple[str, dict[str, str]]]] = []

    def __init__(self, *, timeout: float) -> None:
        self.timeout = timeout

    async def __aenter__(self) -> _FakeAsyncClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def get(self, url: str, *, headers: dict[str, str]) -> httpx.Response:
        self.calls.append((url, headers))
        return self.responses[len(self.calls) - 1]


def _openrouter_response(status_code: int, payload: object) -> httpx.Response:
    return httpx.Response(
        status_code,
        json=payload,
        request=httpx.Request("GET", "https://openrouter.example/models/user"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("other_key", "other_url"),
    [
        ("or-other", "https://openrouter.example"),
        ("or-test", "https://another.example"),
    ],
)
async def test_lookup_openrouter_models_caches_per_key_and_endpoint(
    monkeypatch, other_key: str, other_url: str
) -> None:
    clear_openrouter_model_cache()
    _FakeAsyncClient.calls = []
    _FakeAsyncClient.responses = [
        _openrouter_response(
            200,
            {
                "data": [
                    {
                        "id": "openai/gpt-4.1-mini",
                        "architecture": {"input_modalities": ["text"]},
                    }
                ]
            },
        ),
        _openrouter_response(200, {"data": []}),
    ]
    monkeypatch.setattr(
        "fast_agent.llm.openrouter_model_lookup.httpx.AsyncClient",
        _FakeAsyncClient,
    )

    first = await lookup_openrouter_models("or-test", "https://openrouter.example/")
    second = await lookup_openrouter_models("or-test", "https://openrouter.example")

    assert [model.id for model in first.models] == ["openai/gpt-4.1-mini"]
    assert second == first
    assert len(_FakeAsyncClient.calls) == 1
    assert _FakeAsyncClient.calls[0] == (
        "https://openrouter.example/models/user",
        {"Authorization": "Bearer or-test"},
    )

    other = await lookup_openrouter_models(other_key, other_url)
    assert other.models == []
    assert other.error is None
    assert len(_FakeAsyncClient.calls) == 2
    clear_openrouter_model_cache()


@pytest.mark.asyncio
async def test_lookup_openrouter_models_does_not_cache_auth_errors(monkeypatch) -> None:
    clear_openrouter_model_cache()
    _FakeAsyncClient.calls = []
    _FakeAsyncClient.responses = [
        _openrouter_response(401, {"error": "bad key"}),
        _openrouter_response(200, {"data": []}),
    ]
    monkeypatch.setattr(
        "fast_agent.llm.openrouter_model_lookup.httpx.AsyncClient",
        _FakeAsyncClient,
    )

    rejected = await lookup_openrouter_models("or-test", "https://openrouter.example")
    refreshed = await lookup_openrouter_models("or-test", "https://openrouter.example")

    assert rejected.error == "OpenRouter API key rejected while listing available models"
    assert refreshed.error is None
    assert len(_FakeAsyncClient.calls) == 2
    clear_openrouter_model_cache()


def test_list_openrouter_model_specs_registers_runtime_metadata(monkeypatch) -> None:
    ModelDatabase.clear_runtime_model_params(Provider.OPENROUTER)

    def _stub_lookup(*args, **kwargs):
        return _make_result()

    monkeypatch.setattr(
        "fast_agent.llm.openrouter_model_lookup.lookup_openrouter_models_sync",
        _stub_lookup,
    )

    specs = list_openrouter_model_specs_sync(api_key="or-test")

    assert "openrouter.google/gemini-2.5-pro" in specs
    assert "openrouter.openai/gpt-4.1-mini" in specs

    params = ModelDatabase.get_model_params("openrouter.google/gemini-2.5-pro")
    assert params is not None
    assert params.context_window == 1_048_576
    assert params.max_output_tokens == 65_536
    assert "image/png" in params.tokenizes
    assert params.json_mode == "schema"

    text_params = ModelDatabase.get_model_params("openrouter.openai/gpt-4.1-mini")
    assert text_params is not None
    assert text_params.json_mode == "object"

    ModelDatabase.clear_runtime_model_params(Provider.OPENROUTER)


def test_openrouter_runtime_registration_does_not_override_static_models(monkeypatch) -> None:
    ModelDatabase.clear_runtime_model_params(Provider.OPENROUTER)
    lookup_result = OpenRouterModelLookupResult.model_validate(
        {
            "models": [
                {
                    "id": "moonshotai/kimi-k2",
                    "context_length": 999_999,
                    "architecture": {"input_modalities": ["text"]},
                    "top_provider": {
                        "context_length": 999_999,
                        "max_completion_tokens": 999_999,
                    },
                    "supported_parameters": ["structured_outputs"],
                }
            ]
        }
    )

    monkeypatch.setattr(
        "fast_agent.llm.openrouter_model_lookup.lookup_openrouter_models_sync",
        lambda *args, **kwargs: lookup_result,
    )

    _ = list_openrouter_model_specs_sync(api_key="or-test")

    # Static metadata should remain unchanged for known models.
    assert ModelDatabase.get_max_output_tokens("moonshotai/kimi-k2") == 16384
    assert ModelDatabase.get_default_provider("moonshotai/kimi-k2") == Provider.HUGGINGFACE

    ModelDatabase.clear_runtime_model_params(Provider.OPENROUTER)


def test_openrouter_runtime_registration_ignores_boolean_limit_metadata() -> None:
    ModelDatabase.clear_runtime_model_params(Provider.OPENROUTER)
    lookup_result = OpenRouterModelLookupResult.model_validate(
        {
            "models": [
                {
                    "id": "example/bool-limits",
                    "context_length": 64_000,
                    "architecture": {"input_modalities": ["text"]},
                    "top_provider": {
                        "context_length": True,
                        "max_completion_tokens": False,
                    },
                }
            ]
        }
    )

    try:
        assert register_runtime_openrouter_models(lookup_result) == 1
        params = ModelDatabase.get_model_params("openrouter.example/bool-limits")
        assert params is not None
        assert params.context_window == 64_000
        assert params.max_output_tokens == 16_384
    finally:
        ModelDatabase.clear_runtime_model_params(Provider.OPENROUTER)


def test_openrouter_runtime_metadata_stays_on_its_route() -> None:
    result = OpenRouterModelLookupResult.model_validate(
        {"models": [{"id": "demo/tiny", "context_length": 4321}]}
    )
    try:
        register_runtime_openrouter_models(result)
        assert ModelDatabase.get_context_window("openrouter.demo/tiny") == 4321
        assert ModelDatabase.get_default_provider("hf.demo/tiny") is Provider.HUGGINGFACE
        assert ModelDatabase.get_context_window("hf.demo/tiny") is None
        assert ModelDatabase.get_context_window("demo/tiny", provider=Provider.HUGGINGFACE) is None
        assert ModelFactory.resolve_model_spec("hf.demo/tiny").model_params is None
        assert (
            ModelDatabase.get_request_model_params(
                "demo/tiny", request_provider=Provider.HUGGINGFACE
            )
            is None
        )
    finally:
        ModelDatabase.clear_runtime_model_params(Provider.OPENROUTER)


@pytest.mark.parametrize("wire_id", ["openai/gpt-5.4", "openrouter/auto"])
def test_openrouter_factory_preserves_wire_id(wire_id: str) -> None:
    result = OpenRouterModelLookupResult.model_validate(
        {"models": [{"id": wire_id, "context_length": 4321}]}
    )
    native = ModelDatabase.get_model_params("openai/gpt-5.4")
    try:
        assert register_runtime_openrouter_models(result) == 1
        qualified = f"openrouter.{wire_id}?temperature=0.2"
        resolved = ModelFactory.resolve_model_spec(qualified)
        assert resolved.wire_model_name == wire_id
        assert resolved.context_window == 4321
        assert resolved.model_params == ModelDatabase.get_model_params(qualified)
        assert resolved.model_params == ModelDatabase.get_model_params(
            qualified, provider=Provider.OPENROUTER
        )
        assert resolved.model_params == ModelDatabase.get_request_model_params(
            wire_id, request_provider=Provider.OPENROUTER
        )
        assert ModelDatabase.get_model_params("openai/gpt-5.4") == native
        assert ModelDatabase.get_default_provider("openai/gpt-5.4") is Provider.OPENAI
    finally:
        ModelDatabase.clear_runtime_model_params(Provider.OPENROUTER)


@pytest.mark.parametrize("through_factory", [False, True])
def test_openrouter_discovers_provider_prefixed_wire_id(
    monkeypatch: pytest.MonkeyPatch, through_factory: bool
) -> None:
    wire_id = "openai/gpt-5.4"
    result = OpenRouterModelLookupResult.model_validate(
        {
            "models": [
                {
                    "id": wire_id,
                    "context_length": 4321,
                    "top_provider": {"max_completion_tokens": 123},
                }
            ]
        }
    )
    monkeypatch.setattr(
        "fast_agent.llm.openrouter_model_lookup.lookup_openrouter_models_sync",
        lambda **kwargs: result,
    )
    monkeypatch.setattr(OpenRouterLLM, "_api_key", lambda self: "or-test")
    try:
        spec = ModelFactory.resolve_model_spec(f"openrouter.{wire_id}") if through_factory else None
        llm = OpenRouterLLM(
            context=Context(config=Settings()), model=wire_id, resolved_model_spec=spec
        )
        assert llm.default_request_params.model == wire_id
        assert llm.default_request_params.max_tokens == 123
        assert llm.resolved_model.context_window == 4321
        # A request override without the namespace is a different wire ID.
        assert llm._get_model_context_window("gpt-5.4") == ModelDatabase.get_context_window(
            "gpt-5.4", provider=Provider.OPENROUTER
        )
    finally:
        ModelDatabase.clear_runtime_model_params(Provider.OPENROUTER)


def test_openrouter_discovery_preserves_curated_route_overrides() -> None:
    model = "x-ai/grok-4.7"
    curated = ModelDatabase.get_model_params(model, provider=Provider.OPENROUTER)
    assert curated is not None
    result = OpenRouterModelLookupResult.model_validate(
        {"models": [{"id": model, "context_length": 4321}]}
    )
    try:
        assert register_runtime_openrouter_models(result) == 0
        assert ModelFactory.resolve_model_spec(f"openrouter.{model}").model_params == curated
    finally:
        ModelDatabase.clear_runtime_model_params(Provider.OPENROUTER)
