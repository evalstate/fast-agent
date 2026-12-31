import httpx2
import pytest
from anthropic import APIStatusError
from anthropic.types.beta import BetaToolParam
from mcp import Tool
from pydantic import BaseModel

from fast_agent.config import AnthropicSettings, AnthropicVertexSettings, Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import ProviderAccessError, ProviderKeyError
from fast_agent.llm.provider.anthropic.llm_anthropic import AnthropicLLM
from fast_agent.llm.provider.anthropic.llm_anthropic_vertex import AnthropicVertexLLM
from fast_agent.llm.provider.anthropic.vertex_config import (
    GoogleAdcStatus,
    anthropic_vertex_config,
)
from fast_agent.llm.provider_key_manager import ProviderKeyManager
from fast_agent.llm.provider_types import Provider


class _StructuredResponse(BaseModel):
    answer: str


def _build_direct_llm(config: Settings) -> AnthropicLLM:
    return AnthropicLLM(context=Context(config=config), model="claude-sonnet-4-6")


def _build_vertex_llm(config: Settings) -> AnthropicVertexLLM:
    return AnthropicVertexLLM(context=Context(config=config), model="claude-sonnet-4-6")


def test_cache_diagnosis_is_first_party_only() -> None:
    config = Settings(anthropic=AnthropicSettings(cache_diagnostics=True))

    assert _build_direct_llm(config)._cache_diagnostics_enabled() is True
    assert _build_vertex_llm(config)._cache_diagnostics_enabled() is False


def test_vertex_cfg_accepts_model_object() -> None:
    anthropic = AnthropicSettings(
        vertex_ai=AnthropicVertexSettings(
            enabled=True,
            project_id="  proj  ",
            location="  global  ",
            base_url="https://vertex.example",
        )
    )
    config = Settings(anthropic=anthropic)

    vertex_cfg = anthropic_vertex_config(config)

    assert vertex_cfg.enabled is True
    assert vertex_cfg.project_id == "proj"
    assert vertex_cfg.location == "global"
    assert vertex_cfg.base_url == "https://vertex.example"


def test_provider_key_manager_allows_vertex_route_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    config = Settings.model_validate(
        {
            "anthropic": {
                "vertex_ai": {
                    "enabled": True,
                    "project_id": "proj",
                    "location": "global",
                }
            }
        }
    )

    assert ProviderKeyManager.get_api_key(Provider.ANTHROPIC_VERTEX.config_name, config) == ""
    with pytest.raises(ProviderKeyError):
        ProviderKeyManager.get_api_key("anthropic", config)


def test_initialize_anthropic_client_uses_vertex(monkeypatch) -> None:
    config = Settings.model_validate(
        {
            "anthropic": {
                "default_headers": {"X-Test": "vertex"},
                "vertex_ai": {
                    "project_id": "proj",
                    "location": "global",
                    "base_url": "https://vertex.example",
                },
            }
        }
    )
    llm = _build_vertex_llm(config)

    called: dict[str, object] = {}

    class FakeVertexClient:
        def __init__(self, **kwargs) -> None:
            called.update(kwargs)

    monkeypatch.setattr(
        "fast_agent.llm.provider.anthropic.llm_anthropic_vertex.AsyncAnthropicVertex",
        FakeVertexClient,
    )
    monkeypatch.setattr(
        "fast_agent.llm.provider.anthropic.llm_anthropic_vertex.detect_google_adc",
        lambda: GoogleAdcStatus(available=True, project_id="proj", credentials=object()),
    )

    client = llm._initialize_anthropic_client()

    assert isinstance(client, FakeVertexClient)
    assert called["project_id"] == "proj"
    assert called["region"] == "global"
    assert called["base_url"] == "https://vertex.example"
    assert called["default_headers"] == {"X-Test": "vertex"}
    assert "api_key" not in called


def test_initialize_anthropic_client_uses_direct_sdk(monkeypatch) -> None:
    config = Settings.model_validate(
        {
            "anthropic": {
                "api_key": "sk-ant",
                "base_url": "https://api.anthropic.example/v1",
                "default_headers": {"X-Test": "direct"},
            }
        }
    )
    llm = _build_direct_llm(config)

    called: dict[str, object] = {}

    class FakeClient:
        def __init__(self, **kwargs) -> None:
            called.update(kwargs)

    monkeypatch.setattr(
        "fast_agent.llm.provider.anthropic.llm_anthropic.AsyncAnthropic",
        FakeClient,
    )

    client = llm._initialize_anthropic_client()

    assert isinstance(client, FakeClient)
    assert called["api_key"] == "sk-ant"
    assert called["base_url"] == "https://api.anthropic.example"
    assert called["default_headers"] == {"X-Test": "direct"}


def test_initialize_anthropic_client_allows_sdk_credentials_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    config = Settings.model_validate({"anthropic": {"base_url": "https://api.anthropic.example"}})
    llm = _build_direct_llm(config)

    called: dict[str, object] = {}

    class FakeClient:
        def __init__(self, **kwargs) -> None:
            called.update(kwargs)

    monkeypatch.setattr(
        "fast_agent.llm.provider.anthropic.llm_anthropic.AsyncAnthropic",
        FakeClient,
    )

    client = llm._initialize_anthropic_client()

    assert isinstance(client, FakeClient)
    assert "api_key" not in called
    assert called["base_url"] == "https://api.anthropic.example"


def test_vertex_client_requires_google_adc(monkeypatch) -> None:
    config = Settings.model_validate(
        {
            "anthropic": {
                "vertex_ai": {
                    "project_id": "proj",
                    "location": "global",
                }
            }
        }
    )
    llm = _build_vertex_llm(config)

    monkeypatch.setattr(
        "fast_agent.llm.provider.anthropic.llm_anthropic_vertex.detect_google_adc",
        lambda: GoogleAdcStatus(available=False, error=RuntimeError("missing")),
    )

    with pytest.raises(ProviderAccessError, match="Google ADC not found"):
        llm.validate_provider_credentials()
    with pytest.raises(ProviderAccessError, match="Google ADC not found"):
        llm._initialize_anthropic_client()


def test_vertex_beta_support_is_selective() -> None:
    llm = AnthropicVertexLLM(
        context=Context(
            config=Settings.model_validate(
                {
                    "anthropic": {
                        "vertex_ai": {
                            "project_id": "proj",
                            "location": "global",
                        }
                    }
                }
            )
        ),
        model="claude-sonnet-4-5",
        long_context=True,
    )
    request_tools = [BetaToolParam(name="demo", description="", input_schema={})]

    beta_flags = llm._resolve_anthropic_beta_flags(
        model="claude-sonnet-4-5",
        structured_mode="json",
        thinking_enabled=False,
        request_tools=request_tools,
        web_tool_betas=("code-execution-web-tools-2026-02-09",),
    )

    assert "structured-outputs-2025-11-13" not in beta_flags
    assert "context-1m-2025-08-07" in beta_flags
    assert "fine-grained-tool-streaming-2025-05-14" in beta_flags
    assert "code-execution-web-tools-2026-02-09" not in beta_flags


def test_vertex_supports_web_search_but_not_web_fetch() -> None:
    llm = _build_vertex_llm(
        Settings.model_validate(
            {
                "anthropic": {
                    "vertex_ai": {
                        "project_id": "proj",
                        "location": "global",
                    }
                }
            }
        )
    )

    assert llm.web_search_supported is True
    assert llm.web_fetch_supported is False


def test_vertex_auto_structured_output_mode_falls_back_to_tool_use() -> None:
    llm = _build_vertex_llm(
        Settings.model_validate(
            {
                "anthropic": {
                    "vertex_ai": {
                        "project_id": "proj",
                        "location": "global",
                    }
                }
            }
        )
    )

    structured_mode = llm._resolve_structured_output_mode(
        "claude-sonnet-4-6",
        _StructuredResponse,
    )

    assert structured_mode == "tool_use"


def test_vertex_validation_requires_project_even_with_anthropic_key(monkeypatch) -> None:
    llm = _build_vertex_llm(Settings(anthropic=AnthropicSettings(api_key="unused")))
    monkeypatch.setattr(
        "fast_agent.llm.provider.anthropic.llm_anthropic_vertex.detect_google_adc",
        lambda: GoogleAdcStatus(available=True, credentials=object()),
    )
    monkeypatch.setattr(
        "fast_agent.llm.provider.anthropic.vertex_config._env_setting", lambda _: None
    )
    with pytest.raises(ProviderAccessError, match="Google Cloud project"):
        llm.validate_provider_credentials()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "override", "native"),
    [
        ("claude-sonnet-5-6", None, True),
        ("claude-opus-5-6", None, True),
        ("claude-sonnet-5-5", None, True),
        ("claude-opus-5-5", None, True),
        ("claude-fable-5-2", None, True),
        ("claude-haiku-5-5", None, False),
        ("claude-sonnet-4-6", None, False),
        ("claude-sonnet-4-6", "json", True),
    ],
)
async def test_vertex_structured_output_uses_legal_wire_format(
    monkeypatch, model: str, override: str | None, native: bool
) -> None:
    llm = AnthropicVertexLLM(
        context=Context(config=Settings()), model=model, structured_output_mode=override
    )
    monkeypatch.setattr(llm, "_initialize_anthropic_client", object)
    request = await llm._build_anthropic_wire_request(
        {"role": "user", "content": "Say hi."}, structured_model=_StructuredResponse
    )
    args = request.arguments
    assert "structured-outputs-2025-11-13" not in args.get("betas", [])
    if native:
        assert args["output_config"]["format"]["type"] == "json_schema"
        assert "tool_choice" not in args
    else:
        assert args["tool_choice"]["type"] == "tool"
        assert "strict" not in args["tools"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "wire_model"),
    [(None, "claude-sonnet-5-6"), ("claude-opus-5-6", "claude-opus-5-6")],
)
async def test_current_vertex_tools_use_per_tool_streaming(
    monkeypatch: pytest.MonkeyPatch, model: str | None, wire_model: str
) -> None:
    llm = AnthropicVertexLLM(context=Context(config=Settings()), model=model)
    monkeypatch.setattr(llm, "_initialize_anthropic_client", object)
    request = await llm._build_anthropic_wire_request(
        {"role": "user", "content": "Say hi."},
        tools=[Tool(name="demo", input_schema={"type": "object"})],
    )
    assert request.model == wire_model
    assert request.arguments["tools"][0]["eager_input_streaming"] is True
    assert "fine-grained-tool-streaming-2025-05-14" not in request.arguments.get("betas", [])


@pytest.mark.parametrize("status", [401, 403, 404, 429])
@pytest.mark.asyncio
async def test_vertex_distinguishes_access_from_rate_limits(monkeypatch, status: int) -> None:
    async def reject(*args, **kwargs):
        response = httpx2.Response(status, request=httpx2.Request("POST", "https://example.test"))
        raise APIStatusError("test", response=response, body=None)

    monkeypatch.setattr(AnthropicLLM, "_execute_anthropic_stream", reject)
    llm = _build_vertex_llm(Settings())
    if status == 429:
        with pytest.raises(APIStatusError):
            await llm._execute_anthropic_stream()
    else:
        with pytest.raises(ProviderAccessError, match=f"HTTP {status}") as error:
            await llm._execute_anthropic_stream()
        assert "Model Garden" in str(error.value.details)
