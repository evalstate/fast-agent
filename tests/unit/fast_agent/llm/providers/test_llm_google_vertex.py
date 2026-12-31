from io import StringIO
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import pytest
from google.auth.exceptions import DefaultCredentialsError, RefreshError
from google.genai import errors as google_errors
from google.genai import types as google_types
from mcp import Tool
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent
from pydantic import BaseModel
from rich.console import Console

from fast_agent.config import GoogleSettings, GoogleVertexSettings, Settings
from fast_agent.constants import GOOGLE_SIGNED_PARTS, REASONING
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError, ProviderKeyError
from fast_agent.core.fastagent import FastAgent
from fast_agent.llm.provider.google.llm_google_native import GoogleNativeLLM, GoogleVertexLLM
from fast_agent.llm.provider.google.vertex_config import (
    GoogleAdcStatus,
    google_vertex_legacy_enabled,
    google_vertex_ready,
)
from fast_agent.llm.provider_key_manager import ProviderKeyManager
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_serialization import from_json, to_json
from fast_agent.types import PromptMessageExtended, RequestParams
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from fast_agent.llm.request_params import StructuredToolPolicy


class StructuredSample(BaseModel):
    name: str
    count: int = 3
    tags: dict[str, str]


def _build_llm(config: Settings) -> GoogleNativeLLM:
    """Create a Google LLM instance with the provided config."""
    return GoogleNativeLLM(context=Context(config=config))


def test_vertex_and_developer_routes_are_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "cloud")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us")
    settings = Settings(
        google=GoogleSettings(
            api_key="developer",
            service_tier="flex",
            base_url="https://developer.example",
            default_headers={"X-Developer": "dev"},
            vertex_ai=GoogleVertexSettings(
                base_url="https://vertex.example", default_headers={"X-Vertex": "cloud"}
            ),
        )
    )
    ctx = Context(config=settings)
    developer = GoogleNativeLLM(context=ctx, model="gemini-helium")
    vertex = GoogleVertexLLM(context=ctx, model="gemini-helium")
    assert developer._resolve_model_name("gemini-helium") == "gemini-helium"
    assert developer.service_tier == "flex"
    assert vertex.service_tier is None
    assert vertex._resolve_model_name("gemini-helium") == (
        "projects/cloud/locations/us/publishers/google/models/gemini-helium"
    )
    assert ProviderKeyManager.get_api_key("google-vertex", settings) == ""
    assert ProviderKeyManager.get_env_key_name("google-vertex") is None
    assert vertex._base_url() == "https://vertex.example"
    assert vertex._default_headers() == {"X-Vertex": "cloud"}
    assert developer._base_url() == "https://developer.example"
    assert developer._default_headers() == {"X-Developer": "dev"}


@pytest.mark.asyncio
@pytest.mark.parametrize("project", [None, "cloud"])
async def test_vertex_explains_missing_adc(
    monkeypatch: pytest.MonkeyPatch, project: str | None
) -> None:
    def missing_adc(**kwargs: object) -> None:
        raise DefaultCredentialsError("private credential filename")

    monkeypatch.setattr("google.auth.default", missing_adc)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GCLOUD_PROJECT", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "developer-only")
    monkeypatch.setenv("PATH", "")
    google = GoogleSettings(vertex_ai=GoogleVertexSettings(project_id=project))
    llm = GoogleVertexLLM(
        context=Context(config=Settings(google=google)), model="gemini-4-hydrogen"
    )
    with pytest.raises(ProviderKeyError) as exc:
        await llm.generate([Prompt.user("hello")])

    output = _render_provider_error(monkeypatch, exc.value)
    assert "could not load Application Default Credentials (ADC)" in output
    assert "fast-agent model doctor --provider google-vertex" in output
    assert "fast-agent.secrets.yaml" not in output
    assert "private credential filename" not in output
    assert "developer-only" not in output


def _render_provider_error(monkeypatch: pytest.MonkeyPatch, error: ProviderKeyError) -> str:
    output = StringIO()
    monkeypatch.setattr(
        "fast_agent.core.error_handling.error_console", Console(file=output, width=120)
    )
    FastAgent.__new__(FastAgent)._handle_error(error)
    return output.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "guidance"),
    [
        (None, "could not refresh Application Default Credentials (ADC)"),
        (401, "could not authenticate the request (401)"),
        (403, "Check IAM permissions and model access"),
        (404, "Check the model, location, and project access"),
    ],
)
async def test_vertex_request_access_errors(
    monkeypatch: pytest.MonkeyPatch, status: int | None, guidance: str
) -> None:
    sdk_detail = "private SDK error detail"
    error = (
        RefreshError(sdk_detail)
        if status is None
        else google_errors.ClientError(status, {"error": {"message": sdk_detail}})
    )
    aio = AsyncMock()
    aio.models.generate_content_stream = AsyncMock(side_effect=error)
    aio.models.generate_content = AsyncMock()
    monkeypatch.setattr(
        "fast_agent.llm.provider.google.llm_google_native.genai.Client",
        lambda **_kwargs: SimpleNamespace(aio=aio),
    )
    config = Settings(google=GoogleSettings(vertex_ai=GoogleVertexSettings(project_id="cloud")))
    llm = GoogleVertexLLM(context=Context(config=config))

    with pytest.raises(ProviderKeyError) as exc:
        await llm.generate([Prompt.user("hello")])

    aio.models.generate_content_stream.assert_awaited_once()
    aio.models.generate_content.assert_not_awaited()
    output = _render_provider_error(monkeypatch, exc.value)
    assert guidance in output
    assert "fast-agent model doctor --provider google-vertex" in output
    assert "fast-agent.secrets.yaml" not in output
    assert sdk_detail not in output


@pytest.mark.asyncio
async def test_developer_api_error_keeps_api_key_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    aio = AsyncMock()
    aio.models.generate_content_stream = AsyncMock(
        side_effect=google_errors.ClientError(
            403, {"error": {"message": "Developer denied access"}}
        )
    )
    monkeypatch.setattr(
        "fast_agent.llm.provider.google.llm_google_native.genai.Client",
        lambda **_kwargs: SimpleNamespace(aio=aio),
    )
    llm = GoogleNativeLLM(context=Context(config=Settings(google=GoogleSettings(api_key="test"))))

    with pytest.raises(ProviderKeyError) as exc:
        await llm.generate([Prompt.user("hello")])

    output = _render_provider_error(monkeypatch, exc.value)
    assert "Developer denied access" in output
    assert "fast-agent.secrets.yaml" in output
    assert "doctor --provider google-vertex" not in output


@pytest.mark.parametrize("legacy", [False, True])
def test_neon_is_only_the_explicit_vertex_default(legacy: bool) -> None:
    ctx = Context(
        config=Settings(google=GoogleSettings(vertex_ai=GoogleVertexSettings(enabled=legacy)))
    )
    assert GoogleVertexLLM(context=ctx).default_request_params.model == "gemini-4-neon"
    assert GoogleNativeLLM(context=ctx).default_request_params.model == "gemini3"


def test_vertex_readiness_does_not_treat_a_developer_key_as_adc() -> None:
    google = {"api_key": "developer", "vertex_ai": {"project_id": "cloud"}}
    assert google_vertex_ready({"google": google}, adc_status=GoogleAdcStatus(available=False)) == (
        False,
        "Google ADC not found",
    )
    assert google_vertex_ready({"google": google}, adc_status=GoogleAdcStatus(available=True)) == (
        True,
        None,
    )
    assert not google_vertex_legacy_enabled({"google": google})


@pytest.mark.parametrize("legacy", [False, True])
def test_vertex_rejects_flex_for_hydrogen_at_runtime(legacy: bool) -> None:
    ctx = Context(
        config=Settings(google=GoogleSettings(vertex_ai=GoogleVertexSettings(enabled=legacy)))
    )
    cls = GoogleNativeLLM if legacy else GoogleVertexLLM
    llm = cls(context=ctx, model="gemini-4-hydrogen")
    assert not llm.service_tier_supported
    with pytest.raises(ValueError, match="does not support service tier 'flex'"):
        llm.set_service_tier("flex")
    with pytest.raises(ModelConfigError, match="does not support service tier 'flex'"):
        llm.get_request_params(RequestParams(service_tier="flex"))


def test_explicit_vertex_flex_config_uses_global_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    google = GoogleSettings(vertex_ai=GoogleVertexSettings(project_id="cloud", service_tier="flex"))
    ctx = Context(config=Settings(google=google))
    llm = GoogleVertexLLM(context=ctx, model="gemini-3.8-flash")
    assert llm._vertex_cfg() == (True, "cloud", "global")
    assert llm.service_tier == "flex"
    assert GoogleNativeLLM(context=ctx, model="gemini-3.8-flash").service_tier is None


def test_vertex_cfg_accepts_model_object_and_expands_model_names() -> None:
    """Vertex config may arrive as a pydantic model with a custom attr object."""
    google_settings = GoogleSettings.model_validate(
        {"vertex_ai": {"enabled": True, "project_id": "proj", "location": "loc"}}
    )
    config = Settings(google=google_settings)

    llm = _build_llm(config)
    enabled, project_id, location = llm._vertex_cfg()

    assert enabled is True
    assert project_id == "proj"
    assert location == "loc"

    resolved = llm._resolve_model_name("gemini-2.5-flash")
    assert resolved == "projects/proj/locations/loc/publishers/google/models/gemini-2.5-flash"


def test_vertex_cfg_accepts_dict_and_provider_key_manager_allows_adc() -> None:
    """Vertex config may also arrive as a dict after merging secrets/model_dump."""
    config = Settings.model_validate(
        {
            "google": {
                "vertex_ai": {
                    "enabled": True,
                    "project_id": "proj",
                    "location": "europe-west4",
                }
            }
        }
    )

    llm = _build_llm(config)
    enabled, project_id, location = llm._vertex_cfg()

    assert enabled is True
    assert project_id == "proj"
    assert location == "europe-west4"

    resolved = llm._resolve_model_name("gemini-3-flash-preview")
    assert resolved.endswith("gemini-3-flash-preview")
    assert resolved.startswith("projects/proj/locations/europe-west4/publishers/google/models/")

    # When Vertex is enabled, no API key should be required (ADC path).
    assert ProviderKeyManager.get_api_key("google", config) == ""


def test_vertex_partner_model_names_are_not_rewritten_to_google_publisher() -> None:
    """Vertex partner models should keep the provider-native model id."""
    config = Settings.model_validate(
        {
            "google": {
                "vertex_ai": {
                    "enabled": True,
                    "project_id": "proj",
                    "location": "global",
                }
            }
        }
    )

    llm = _build_llm(config)

    assert llm._resolve_model_name("claude-sonnet-4-6") == "claude-sonnet-4-6"
    mixed_case_model = "  Claude-Sonnet-4-6  "
    assert llm._resolve_model_name(mixed_case_model) == mixed_case_model
    assert (
        llm._resolve_model_name("publishers/anthropic/models/claude-sonnet-4-6")
        == "publishers/anthropic/models/claude-sonnet-4-6"
    )


def test_vertex_first_party_non_gemini_models_are_rewritten_to_google_publisher() -> None:
    config = Settings.model_validate(
        {
            "google": {
                "vertex_ai": {
                    "enabled": True,
                    "project_id": "proj",
                    "location": "global",
                }
            }
        }
    )

    llm = _build_llm(config)

    assert (
        llm._resolve_model_name("text-embedding-005")
        == "projects/proj/locations/global/publishers/google/models/text-embedding-005"
    )


def test_initialize_google_client_prefers_vertex_with_http_options(monkeypatch) -> None:
    """Ensure dict-based vertex config builds a Vertex client (ADC, no API key)."""
    config = Settings.model_validate(
        {
            "google": {
                "base_url": "https://vertex-proxy.example",
                "default_headers": {"X-Proxy": "vertex"},
                "vertex_ai": {
                    "enabled": True,
                    "project_id": "proj",
                    "location": "europe-west4",
                },
            }
        }
    )
    llm = _build_llm(config)

    called: dict[str, dict] = {}

    class FakeClient:
        def __init__(self, **kwargs):
            called["kwargs"] = kwargs

    monkeypatch.setattr("fast_agent.llm.provider.google.llm_google_native.genai.Client", FakeClient)

    client = llm._initialize_google_client()

    assert isinstance(client, FakeClient)
    assert called["kwargs"]["vertexai"] is True
    assert called["kwargs"]["project"] == "proj"
    assert called["kwargs"]["location"] == "europe-west4"
    assert "api_key" not in called["kwargs"]
    http_options = called["kwargs"]["http_options"]
    assert isinstance(http_options, google_types.HttpOptions)
    assert http_options.base_url == "https://vertex-proxy.example"
    assert http_options.headers == {"X-Proxy": "vertex"}


def test_initialize_google_developer_client_uses_run_base_url_override(monkeypatch) -> None:
    config = Settings.model_validate(
        {
            "google": {
                "api_key": "test-key",
                "base_url": "https://configured.example",
                "default_headers": {"X-Proxy": "developer"},
            }
        }
    )
    llm = GoogleNativeLLM(
        context=Context(config=config),
        base_url="https://run.example",
    )
    called: dict[str, dict] = {}

    class FakeClient:
        def __init__(self, **kwargs):
            called["kwargs"] = kwargs

    monkeypatch.setattr("fast_agent.llm.provider.google.llm_google_native.genai.Client", FakeClient)

    client = llm._initialize_google_client()

    assert isinstance(client, FakeClient)
    assert called["kwargs"]["api_key"] == "test-key"
    assert "vertexai" not in called["kwargs"]
    http_options = called["kwargs"]["http_options"]
    assert isinstance(http_options, google_types.HttpOptions)
    assert http_options.base_url == "https://run.example"
    assert http_options.headers == {"X-Proxy": "developer"}
    assert http_options.api_version is None


@pytest.mark.parametrize("model", ["gemini-3.7-flash", "gemini-3.8-flash"])
def test_current_flash_flex_service_tier_configures_developer_api(model: str) -> None:
    settings = Settings(
        google=GoogleSettings(
            api_key="test-key",
            service_tier="flex",
            default_headers={"X-Test": "developer"},
        )
    )
    llm = GoogleNativeLLM(
        context=Context(config=settings),
        model=model,
    )

    assert llm.service_tier_supported is True
    assert llm.available_service_tiers == ("flex",)
    assert llm.service_tier == "flex"

    params = llm.get_request_params()
    assert params.streaming_timeout == 900
    config = llm._google_generate_content_config(
        params,
        tools=None,
        available_tools=[],
        response_mime_type=None,
        response_schema=None,
        suppress_tools=False,
        service_tier="flex",
        vertex_enabled=False,
    )
    assert config.service_tier is google_types.ServiceTier.FLEX

    http_options = llm._google_http_options(
        service_tier="flex",
        vertex_enabled=False,
        timeout_seconds=params.streaming_timeout,
    )
    assert http_options is not None
    assert http_options.timeout == 900_000
    assert http_options.api_version is None
    assert http_options.headers == {"X-Test": "developer"}

    llm.set_service_tier(None)
    assert llm.service_tier is None
    with pytest.raises(ValueError, match="does not support service tier 'fast'"):
        llm.set_service_tier("fast")


@pytest.mark.parametrize("model", ["gemini-3.7-flash", "gemini-3.8-flash"])
def test_current_flash_explicit_request_defaults_override_flex_config(model: str) -> None:
    settings = Settings(
        google=GoogleSettings(
            api_key="test-key",
            service_tier="flex",
        )
    )
    llm = GoogleNativeLLM(
        context=Context(config=settings),
        model=model,
        request_params=RequestParams(service_tier=None),
    )

    assert llm.service_tier is None

    flex_params = llm.get_request_params(RequestParams(service_tier="flex", streaming_timeout=75))
    assert flex_params.service_tier == "flex"
    assert flex_params.streaming_timeout == 75


@pytest.mark.parametrize("model", ["gemini-3.7-flash", "gemini-3.8-flash"])
def test_current_flash_vertex_flex_uses_global_v1_headers(model: str) -> None:
    settings = Settings.model_validate(
        {
            "google": {
                "service_tier": "flex",
                "default_headers": {"X-Test": "vertex"},
                "vertex_ai": {
                    "enabled": True,
                    "project_id": "proj",
                    "location": "global",
                },
            }
        }
    )
    llm = GoogleNativeLLM(
        context=Context(config=settings),
        model=model,
    )
    params = llm.get_request_params()

    config = llm._google_generate_content_config(
        params,
        tools=None,
        available_tools=[],
        response_mime_type=None,
        response_schema=None,
        suppress_tools=False,
        service_tier="flex",
        vertex_enabled=True,
    )
    assert config.service_tier is None

    http_options = llm._google_http_options(
        service_tier="flex",
        vertex_enabled=True,
        timeout_seconds=params.streaming_timeout,
    )
    assert http_options is not None
    assert http_options.api_version == "v1"
    assert http_options.timeout == 900_000
    assert http_options.headers == {
        "X-Test": "vertex",
        "X-Vertex-AI-LLM-Request-Type": "shared",
        "X-Vertex-AI-LLM-Shared-Request-Type": "flex",
    }


@pytest.mark.parametrize("model", ["gemini-3.7-flash", "gemini-3.8-flash"])
def test_current_flash_vertex_flex_accepts_full_resource_name(model: str) -> None:
    settings = Settings.model_validate(
        {
            "google": {
                "service_tier": "flex",
                "vertex_ai": {
                    "enabled": True,
                    "project_id": "proj",
                    "location": "global",
                },
            }
        }
    )
    model = f"projects/proj/locations/global/publishers/google/models/{model}"

    llm = GoogleNativeLLM(context=Context(config=settings), model=model)

    assert llm.available_service_tiers == ("flex",)
    assert llm.service_tier == "flex"


@pytest.mark.parametrize("location", ["us-central1", "GLOBAL", " global "])
@pytest.mark.parametrize("model", ["gemini-3.7-flash", "gemini-3.8-flash"])
def test_current_flash_vertex_flex_rejects_invalid_location(location: str, model: str) -> None:
    settings = Settings.model_validate(
        {
            "google": {
                "service_tier": "flex",
                "vertex_ai": {
                    "enabled": True,
                    "project_id": "proj",
                    "location": location,
                },
            }
        }
    )
    llm = GoogleNativeLLM(
        context=Context(config=settings),
        model=model,
    )

    with pytest.raises(ModelConfigError, match="requires location 'global'"):
        llm._initialize_google_client(
            service_tier="flex",
            timeout_seconds=900,
        )


def test_google_usage_tracks_requested_flex_tier() -> None:
    llm = GoogleNativeLLM(
        context=Context(config=Settings()),
        model="gemini-3.7-flash",
    )
    response = google_types.GenerateContentResponse(
        usage_metadata=google_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=4,
            total_token_count=14,
            traffic_type="ON_DEMAND_FLEX",
        )
    )

    llm._track_google_usage(
        response,
        "gemini-3.7-flash",
        requested_service_tier="flex",
    )

    [turn] = llm.usage_accumulator.turns
    assert turn.requested_service_tier == "flex"
    assert turn.service_tier == "flex"


@pytest.mark.parametrize("text", ["", "   "])
@pytest.mark.parametrize("model", ["gemini-3.7-flash", "gemini-3.8-flash"])
def test_current_flash_rejects_empty_final_user_text(text: str, model: str) -> None:
    llm = _build_llm(Settings())

    with pytest.raises(ValueError, match="requires non-empty text"):
        llm._google_turn_messages(
            [Prompt.user(text)],
            model=model,
        )


@pytest.mark.parametrize(
    "model",
    [
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        " GEMINI-3.8-FLASH ",
        "projects/proj/locations/global/publishers/google/models/gemini-3.8-flash",
    ],
)
def test_current_flash_final_turn_validation(model: str) -> None:
    llm = _build_llm(Settings())

    with pytest.raises(ValueError) as exc:
        llm._google_turn_messages([Prompt.user("   ")], model=model)
    assert str(exc.value) == f"{model.strip()} requires non-empty text in the final user turn."
    assert llm._google_turn_messages([Prompt.user("hello")], model=model)

    messages = [
        Prompt.assistant(
            stop_reason=LlmStopReason.TOOL_USE,
            tool_calls={
                "call_known": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(name="known_tool", arguments={}),
                )
            },
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={
                "call_known": CallToolResult(content=[TextContent(type="text", text="result")])
            },
        ),
    ]
    [turn] = llm._google_turn_messages(messages, model=model)
    assert turn.parts
    assert turn.parts[0].function_response is not None


def test_older_flash_still_accepts_whitespace_final_text() -> None:
    llm = _build_llm(Settings())
    assert llm._google_turn_messages([Prompt.user("   ")], model="gemini-3.5-flash")


def test_google_tool_result_requires_matching_function_name() -> None:
    llm = _build_llm(Settings())
    messages = [
        Prompt.assistant(
            stop_reason=LlmStopReason.TOOL_USE,
            tool_calls={
                "call_known": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(name="known_tool", arguments={}),
                )
            },
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={
                "call_unknown": CallToolResult(
                    content=[TextContent(type="text", text="result")],
                )
            },
        ),
    ]

    with pytest.raises(ValueError, match="cannot resolve function name"):
        llm._google_turn_messages(messages, model="gemini-3.7-flash")


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemini-3.7-flash", "gemini-3.8-flash"])
async def test_current_flash_final_assistant_turn_is_not_sent_as_prefill(model: str) -> None:
    class Harness(GoogleNativeLLM):
        async def _google_completion(self, *args, **kwargs):
            raise AssertionError("final assistant turn must not call Google")

    llm = Harness(context=Context(config=Settings()), model=model)
    assistant = Prompt.assistant("already complete")

    response = await llm._apply_prompt_provider_specific(
        [assistant],
        RequestParams(model=model),
    )

    assert response is assistant


def test_structured_schema_with_tools_is_deferred_until_tool_result() -> None:
    llm = _build_llm(Settings())
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }
    tool = Tool(
        name="lookup_probe_payload",
        description="Return the probe payload for validation.",
        input_schema={"type": "object", "properties": {}},
    )
    params = RequestParams(structured_schema=schema, structured_tool_policy="defer")

    _, prepared_params = llm._prepare_structured_request(
        [Prompt.user("call the tool, then return json")],
        params,
        [tool],
    )

    assert params.structured_schema == schema
    assert prepared_params.structured_schema is None


def _recording_google_client(parts: list[dict[str, object]], captured: dict[str, object]):
    class FakeModels:
        async def generate_content(self, **kwargs):
            captured.update(kwargs)
            return google_types.GenerateContentResponse.model_validate(
                {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": parts},
                            "finish_reason": "STOP",
                        }
                    ]
                }
            )

    class FakeAio:
        def __init__(self):
            self.models = FakeModels()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

    return SimpleNamespace(aio=FakeAio())


@pytest.mark.parametrize(
    ("policy", "expected_tools"),
    [
        ("auto", True),
        ("always", True),
        ("no_tools", False),
    ],
)
@pytest.mark.asyncio
async def test_structured_schema_in_generate_path_can_keep_google_tools(
    policy: str, expected_tools: bool
) -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }
    captured: dict[str, object] = {}

    class Harness(GoogleNativeLLM):
        def _initialize_google_client(self, **kwargs):
            return _recording_google_client([{"text": '{"answer":"ok"}'}], captured)

    llm = Harness(context=Context(config=Settings()), model="gemini-2.0-flash")
    response = await llm._google_completion(
        [google_types.Content(role="user", parts=[google_types.Part.from_text(text="answer")])],
        request_params=RequestParams(
            model="gemini-2.0-flash",
            structured_schema=schema,
            structured_tool_policy=cast("StructuredToolPolicy", policy),
        ),
        tools=[
            Tool(
                name="lookup_probe_payload",
                description="Return the probe payload for validation.",
                input_schema={"type": "object", "properties": {}},
            )
        ],
    )

    config = cast("google_types.GenerateContentConfig", captured["config"])
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == schema
    assert config.response_schema is None
    assert bool(config.tools) is expected_tools
    assert response.last_text() == '{"answer":"ok"}'


@pytest.mark.asyncio
async def test_structured_model_path_passes_pydantic_model_to_google_sdk() -> None:
    captured: dict[str, object] = {}

    class Harness(GoogleNativeLLM):
        def _initialize_google_client(self, **kwargs):
            return _recording_google_client(
                [{"text": '{"name":"Ada","count":3,"tags":{"role":"engineer"}}'}], captured
            )

    llm = Harness(context=Context(config=Settings()), model="gemini-2.0-flash")

    parsed, response = await llm._apply_prompt_provider_specific_structured(
        [Prompt.user("remember Ada"), Prompt.assistant("OK"), Prompt.user("return json")],
        StructuredSample,
        RequestParams(model="gemini-2.0-flash"),
    )

    config = cast("google_types.GenerateContentConfig", captured["config"])
    assert config.response_mime_type == "application/json"
    assert config.response_schema is StructuredSample
    contents = cast("list[google_types.Content]", captured["contents"])
    assert [c.role for c in contents[:3]] == ["user", "model", "user"]
    assert contents[0].parts == [google_types.Part(text="remember Ada")]
    assert isinstance(parsed, StructuredSample)
    assert parsed.tags == {"role": "engineer"}
    assert response.last_text() == '{"name":"Ada","count":3,"tags":{"role":"engineer"}}'


@pytest.mark.asyncio
async def test_structured_schema_in_generate_path_returns_google_tool_calls() -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }

    class Harness(GoogleNativeLLM):
        def _initialize_google_client(self, **kwargs):
            return _recording_google_client(
                [
                    {
                        "function_call": {
                            "id": "call_lookup",
                            "name": "lookup_probe_payload",
                            "args": {},
                        }
                    }
                ],
                {},
            )

    llm = Harness(context=Context(config=Settings()), model="gemini-2.0-flash")
    response = await llm._google_completion(
        [google_types.Content(role="user", parts=[google_types.Part.from_text(text="answer")])],
        request_params=RequestParams(
            model="gemini-2.0-flash",
            structured_schema=schema,
            structured_tool_policy="always",
        ),
        tools=[
            Tool(
                name="lookup_probe_payload",
                description="Return the probe payload for validation.",
                input_schema={"type": "object", "properties": {}},
            )
        ],
    )

    assert response.tool_calls
    assert list(response.tool_calls) == ["call_lookup"]
    [tool_call] = response.tool_calls.values()
    assert tool_call.params.name == "lookup_probe_payload"
    assert response.stop_reason == "toolUse"


@pytest.mark.asyncio
async def test_tool_result_request_preserves_google_function_call_id_and_history() -> None:
    captured: dict[str, object] = {}

    first_reply: list[dict[str, object]] = [
        {"thought": True, "text": "thinking", "thought_signature": b"signature"},
        {"function_call": {"id": "call_weather", "name": "weather", "args": {"city": "Paris"}}},
    ]

    class Harness(GoogleNativeLLM):
        async def _stream_generate_content(self, **kwargs):
            return None

        def _initialize_google_client(self, **kwargs):
            parts = [{"text": "The weather is sunny."}] if captured else first_reply
            return _recording_google_client(parts, captured)

    llm = Harness(context=Context(config=Settings()), model="gemini-3.5-flash")
    assistant = await llm._apply_prompt_provider_specific([Prompt.user("weather")])
    # A side call or compaction can leave unrelated provider diagnostics in memory.
    llm.history.set([google_types.Content(role="user", parts=[google_types.Part(text="stale")])])
    await llm._apply_prompt_provider_specific(
        [
            Prompt.user("weather"),
            assistant,
            PromptMessageExtended(
                role="user",
                content=[],
                tool_results={
                    "call_weather": CallToolResult(
                        content=[TextContent(type="text", text="Sunny")],
                        is_error=False,
                    )
                },
            ),
        ],
        request_params=RequestParams(model="gemini-3.5-flash"),
        tools=[
            Tool(
                name="weather",
                description="Check weather",
                input_schema={"type": "object", "properties": {}},
            )
        ],
    )

    contents = cast("list[google_types.Content]", captured["contents"])
    assert [content.role for content in contents] == ["user", "model", "user", "model"]

    assert contents[0].parts == [google_types.Part(text="weather")]
    model_parts = contents[1].parts or []
    assert model_parts[0].thought is True
    assert model_parts[0].thought_signature == b"signature"
    assert model_parts[1].function_call is not None
    assert model_parts[1].function_call.id == "call_weather"

    response_parts = contents[2].parts or []
    fn_response = response_parts[0].function_response
    assert fn_response is not None
    assert fn_response.id == "call_weather"
    assert fn_response.name == "weather"
    assert fn_response.response == {"result": "Sunny"}


@pytest.mark.asyncio
async def test_google_thought_parts_are_preserved_as_reasoning_channel() -> None:
    class Harness(GoogleNativeLLM):
        async def _stream_generate_content(self, **kwargs):
            return None

        def _initialize_google_client(self, **kwargs):
            return _recording_google_client(
                [{"text": "private analysis", "thought": True}, {"text": "final answer"}], {}
            )

    llm = Harness(context=Context(config=Settings()), model="gemini-3.5-flash")
    response = await llm._google_completion(
        [google_types.Content(role="user", parts=[google_types.Part.from_text(text="hello")])],
        request_params=RequestParams(model="gemini-3.5-flash"),
    )

    assert response.last_text() == "final answer"
    assert response.channels is not None
    reasoning = response.channels[REASONING]
    assert len(reasoning) == 1
    assert isinstance(reasoning[0], TextContent)
    assert reasoning[0].text == "private analysis"


@pytest.mark.asyncio
async def test_google_parallel_signed_calls_round_trip_and_reject_stale_replay() -> None:
    # Include binary signatures, whitespace-sensitive thoughts, omitted arguments,
    # a provider-generated ID, and both forms of empty signature parts.
    parts: list[dict[str, object]] = [
        {"text": " first ", "thought": True, "thought_signature": b"\xff\xfe"},
        {"text": "next", "thought": True},
        {"text": "Checking."},
        {
            "function_call": {"name": "weather", "args": {"city": "Paris"}, "id": "one"},
            "thought_signature": b"\x80\x00",
        },
        {"function_call": {"name": "clock"}},
        {"text": "", "thought": False, "thought_signature": b"empty"},
        {"thought_signature": b"tail"},
    ]

    class Harness(GoogleNativeLLM):
        async def _stream_generate_content(self, **kwargs):
            return None

        def _initialize_google_client(self, **kwargs):
            return _recording_google_client(parts, {})

    llm = Harness(context=Context(config=Settings()), model="gemini-helium")
    message = await llm._apply_prompt_provider_specific([Prompt.user("Check both")])
    original = llm.history.get()[-1]
    [saved] = from_json(to_json([message]))
    assert saved.all_text() == "Checking."
    assert saved.tool_calls
    first, second = saved.tool_calls
    results = PromptMessageExtended(
        role="user",
        tool_results={second: CallToolResult(content=[]), first: CallToolResult(content=[])},
    )
    rebuilt, response = llm._convert_extended_messages_to_provider([saved, results])
    assert rebuilt == original
    assert response.parts
    assert [p.function_response.id for p in response.parts if p.function_response] == [
        first,
        second,
    ]

    assert saved.channels
    [layout] = saved.channels[GOOGLE_SIGNED_PARTS]
    assert isinstance(layout, TextContent)
    assert "Paris" not in layout.text
    saved.tool_calls[first].params.arguments = {"city": "Rome"}
    [edited] = llm._convert_extended_messages_to_provider([saved])
    assert edited.parts and all(p.thought_signature is None for p in edited.parts)
    assert edited.parts[1].function_call and edited.parts[1].function_call.args == {"city": "Rome"}

    layout.text = "malformed"
    assert llm._convert_extended_messages_to_provider([saved]) == [edited]
