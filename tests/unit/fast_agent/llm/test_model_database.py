"""
Testing notes:

- This module owns capability lookup and request-shaping contracts that flow
  from ModelDatabase metadata into runtime behavior.
- Prefer behavior and parity assertions (for example, replacement models sharing
  capabilities with prior models) over repeating raw table entries.
- HuggingFace tests here should focus on provider-aware lookups, reasoning
  toggles, stream mode, and request shaping that depends on ModelDatabase data.
- Provider-config fallback when the user omits a model belongs in
  providers/test_provider_default_models.py; ACP max-token regressions belong in
  test_max_tokens_acp_regression.py.
"""

import pytest
from mcp import Tool

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.config import HuggingFaceSettings, OpenAISettings, Settings
from fast_agent.constants import DEFAULT_MAX_ITERATIONS
from fast_agent.context import Context
from fast_agent.llm.fastagent_llm import FastAgentLLM
from fast_agent.llm.model_database import ModelDatabase, ModelParameters
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting, ReasoningEffortSpec
from fast_agent.mcp.mime_utils import DOCUMENT_MIME_TYPES
from fast_agent.mcp.prompt import Prompt
from fast_agent.types import RequestParams
from fast_agent.utils.reasoning_chunk_join import ReasoningTextAccumulator


def test_model_database_context_window_lookup_contract() -> None:
    context_window = ModelDatabase.get_context_window("gpt-5.6")

    assert isinstance(context_window, int)
    assert context_window > 0
    assert ModelDatabase.get_context_window("unknown-model") is None


def test_gpt_56_context_windows_follow_provider_limits() -> None:
    responses_window = ModelDatabase.get_context_window(
        "gpt-5.6",
        provider=Provider.RESPONSES,
    )
    codex_window = ModelDatabase.get_context_window(
        "gpt-5.6",
        provider=Provider.CODEX_RESPONSES,
    )

    assert isinstance(responses_window, int)
    assert isinstance(codex_window, int)
    assert codex_window < responses_window


def test_gpt_6_astra_matches_codex_catalog_capabilities() -> None:
    params = ModelDatabase.get_model_params("gpt-6-astra")

    assert params is not None
    assert params.context_window == 272_000
    assert params.max_output_tokens == 128_000
    assert params.codex_responses_lite is True
    assert params.response_transports == ("sse", "websocket")
    assert params.response_websocket_providers == (
        Provider.RESPONSES,
        Provider.CODEX_RESPONSES,
    )
    assert params.response_service_tiers == ("fast", "ultrafast", "flex")
    assert params.reasoning_effort_spec == ReasoningEffortSpec(
        kind="effort",
        default=ReasoningEffortSetting(kind="effort", value="medium"),
        allowed_efforts=["low", "medium", "high", "xhigh", "max"],
    )
    assert params.text_verbosity_spec is not None
    assert params.text_verbosity_spec.default == "low"
    assert ModelDatabase.get_default_provider("gpt-6-astra") == Provider.RESPONSES


@pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna", "gpt-6.1-terra"])
def test_gpt_6_sol_luna_match_astra_contract_with_none_effort(model: str) -> None:
    params = ModelDatabase.get_model_params(model)
    astra = ModelDatabase.get_model_params("gpt-6-astra")

    assert params is not None and astra is not None
    assert params.reasoning_effort_spec is not None
    assert params.reasoning_effort_spec.allowed_efforts == [
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    ]
    assert params.reasoning_effort_spec.default == ReasoningEffortSetting(
        kind="effort", value="medium"
    )
    shared = {
        "context_window",
        "max_output_tokens",
        "codex_responses_lite",
        "shell_edit_tool",
        "shell_tool_name",
        "text_verbosity_spec",
        "tokenizes",
    }
    assert params.model_dump(include=shared) == astra.model_dump(include=shared)
    assert params.response_service_tiers == ("fast", "flex")
    assert params.shell_tool_profile == "freeform_shell"
    assert astra.shell_tool_profile == "freeform_shell"
    assert params.fast is (model in {"gpt-6-luna", "gpt-6.1-terra"})
    for provider, window in ((Provider.RESPONSES, 1_050_000), (Provider.CODEX_RESPONSES, 872_000)):
        routed = ModelDatabase.get_model_params(model, provider=provider)
        assert routed is not None
        assert routed.long_context_window == window
        assert routed.shell_tool_profile == params.shell_tool_profile


@pytest.mark.parametrize(
    ("model", "predecessor"),
    [("gpt-6.2-astra", "gpt-6-astra"), ("gpt-6.2-sol", "gpt-6.1-sol")],
)
@pytest.mark.parametrize("provider", [Provider.RESPONSES, Provider.CODEX_RESPONSES])
def test_gpt_62_inherits_tools_with_conservative_cache_and_tier_policy(
    model: str, predecessor: str, provider: Provider
) -> None:
    params = ModelDatabase.get_model_params(model, provider=provider)
    previous = ModelDatabase.get_model_params(predecessor, provider=provider)

    assert params is not None and previous is not None
    # Includes shell/freeform PTC, structured output, modalities, transport, reasoning
    # and route-specific windows. Onboarding must not alter older defaults.
    changed = {
        "response_service_tiers",
        "managed_process_poll_folding",
        "responses_turn_scoped_instructions",
    }
    assert params.model_dump(exclude=changed) == previous.model_dump(exclude=changed)
    assert params.responses_turn_scoped_instructions is True
    assert previous.responses_turn_scoped_instructions is False
    assert params.managed_process_poll_folding is False
    assert previous.managed_process_poll_folding is True
    if provider == Provider.CODEX_RESPONSES:
        assert params.response_service_tiers == (
            ("fast", "ultrafast") if model == "gpt-6.2-sol" else ("fast",)
        )
        assert previous.response_service_tiers == ("fast",)
    else:
        assert params.response_service_tiers == ("fast", "ultrafast")
        assert previous.response_service_tiers == ("fast", "ultrafast", "flex")
    assert params.max_output_tokens == 128_000
    assert params.ptc_enabled is True


def test_gpt_61_sol_uses_sol_layout_without_none_effort() -> None:
    params = ModelDatabase.get_model_params("gpt-6.1-sol")
    sol = ModelDatabase.get_model_params("gpt-6-sol")

    assert params is not None and sol is not None
    assert params.reasoning_effort_spec is not None
    assert params.reasoning_effort_spec.allowed_efforts == ["low", "medium", "high", "xhigh", "max"]
    assert params.reasoning_effort_spec.default == ReasoningEffortSetting(
        kind="effort", value="medium"
    )
    layout = {
        "context_window",
        "max_output_tokens",
        "json_mode",
        "codex_responses_lite",
        "response_transports",
        "shell_tool_name",
        "shell_tool_profile",
        "shell_edit_tool",
        "text_verbosity_spec",
        "tokenizes",
        "managed_process_poll_folding",
    }
    assert params.model_dump(include=layout) == sol.model_dump(include=layout)
    assert params.response_service_tiers == ("fast", "ultrafast", "flex")
    assert params.fast is False
    for provider, window in ((Provider.RESPONSES, 1_050_000), (Provider.CODEX_RESPONSES, 872_000)):
        routed = ModelDatabase.get_model_params("gpt-6.1-sol", provider=provider)
        assert routed is not None
        assert routed.long_context_window == window


@pytest.mark.parametrize(
    "provider", [Provider.RESPONSES, Provider.CODEX_RESPONSES, Provider.COPILOT]
)
def test_gpt_63_astra_audio_requires_inline_content(provider: Provider) -> None:
    model = "gpt-6.3-astra"
    assert ModelDatabase.supports_mime(
        model, "audio/wav", provider=provider, resource_source="embedded"
    )
    assert not ModelDatabase.supports_mime(
        model, "audio/wav", provider=provider, resource_source="link"
    )
    assert not ModelDatabase.supports_mime(model, "video/mp4", provider=provider)
    assert not ModelDatabase.supports_mime(model, "audio/wav", provider=Provider.OPENAI)


@pytest.mark.parametrize("provider", [Provider.RESPONSES, Provider.CODEX_RESPONSES])
@pytest.mark.parametrize("mime_type", [*DOCUMENT_MIME_TYPES, "image/png", "text/plain"])
def test_astra_supports_documents_and_existing_modalities(
    provider: Provider, mime_type: str
) -> None:
    assert ModelDatabase.supports_mime("gpt-6-astra", mime_type, provider=provider)


@pytest.mark.parametrize("provider", [Provider.RESPONSES, Provider.CODEX_RESPONSES])
@pytest.mark.parametrize("mime_type", ["audio/mpeg", "video/mp4", "application/zip"])
def test_astra_rejects_unsupported_modalities(provider: Provider, mime_type: str) -> None:
    assert not ModelDatabase.supports_mime("gpt-6-astra", mime_type, provider=provider)


def test_managed_process_poll_folding_is_enabled_for_validated_models() -> None:
    for model in ("grok-4.3", "grok-4.5", "grok-4.6", "grok-4.7"):
        grok = ModelDatabase.get_model_params(
            model,
            provider=Provider.XAI,
        )
        assert grok is not None
        assert grok.process_poll_default_wait_seconds == 240
    grok_45 = ModelDatabase.get_model_params(
        "grok-4.5",
        provider=Provider.XAI,
    )
    assert grok_45 is not None
    assert grok_45.managed_process_poll_folding is True
    assert grok_45.shell_output_byte_limit == 16_000

    anthropic_models = [model for model in ModelDatabase.MODELS if model.startswith("claude-")]
    assert anthropic_models
    for model in anthropic_models:
        params = ModelDatabase.get_model_params(
            model,
            provider=Provider.ANTHROPIC,
        )
        assert params is not None
        assert params.managed_process_poll_folding is True
        assert params.process_poll_default_wait_seconds == 250

    # GPT-5.6 and later hold a prompt cache for at least 30 minutes; GPT-5.5 may not.
    expected_waits = {
        "gpt-5.5": 240,
        "gpt-5.6": 300,
        "gpt-5.6-sol": 300,
        "gpt-5.6-terra": 300,
        "gpt-5.6-luna": 300,
        "gpt-6-astra": 300,
        "gpt-6.1-terra": 300,
    }
    for provider in (Provider.RESPONSES, Provider.CODEX_RESPONSES):
        for model, expected_wait in expected_waits.items():
            params = ModelDatabase.get_model_params(
                model,
                provider=provider,
            )
            assert params is not None
            assert params.managed_process_poll_folding is True
            assert params.process_poll_default_wait_seconds == expected_wait


@pytest.mark.parametrize("provider", [Provider.ANTHROPIC, Provider.ANTHROPIC_VERTEX])
def test_anthropic_file_creation_guidance_is_limited_to_older_models(provider: Provider) -> None:
    unguided = {
        "claude-opus-5",
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5",
        "claude-sonnet-5-5",
        "claude-sonnet-5-6",
        "claude-fable-5",
        "claude-haiku-5-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
    }
    anthropic_models = {model for model in ModelDatabase.MODELS if model.startswith("claude-")}
    assert unguided <= anthropic_models
    for model in anthropic_models:
        expected = "" if model in unguided else ModelDatabase.MODEL_PREFERS_HEREDOCS
        assert ModelDatabase.get_model_specific(model, provider=provider) == expected


def test_glm52_hf_provider_suffix_resolves_without_provider_prefix():
    parsed = ModelFactory.parse_model_spec("zai-org/GLM-5.2:zai-org")

    assert parsed.provider == Provider.HUGGINGFACE
    assert parsed.model_name == "zai-org/GLM-5.2:zai-org"


def test_model_database_long_context_listing_matches_lookup() -> None:
    models = ModelDatabase.list_long_context_models()

    assert models
    assert all(ModelDatabase.get_long_context_window(model) is not None for model in models)
    assert ModelDatabase.get_long_context_window("unknown-model") is None


def test_model_database_fast_listing_matches_lookup() -> None:
    fast_models = ModelDatabase.list_fast_models()

    assert fast_models
    assert all(ModelDatabase.is_fast_model(model) for model in fast_models)
    assert not ModelDatabase.is_fast_model("unknown-model")


def test_model_database_default_provider_lookup_handles_queries_and_unknowns():
    assert ModelDatabase.get_default_provider("gpt-5?reasoning=low") == Provider.RESPONSES
    assert ModelDatabase.get_default_provider("unknown-model") is None


def test_model_database_default_provider_agrees_with_builtin_alias_selection() -> None:
    for alias in ModelFactory.MODEL_PRESETS:
        selected = ModelFactory.parse_model_string(alias, presets=ModelFactory.MODEL_PRESETS)
        assert ModelDatabase.get_default_provider(alias) is selected.provider, alias


def test_model_database_default_provider_prefers_exact_slash_catalog_key() -> None:
    params = ModelDatabase.get_model_params("openai/gpt-oss-120b")
    assert params is not None
    assert ModelDatabase.get_default_provider("openai/gpt-oss-120b") == params.default_provider


def test_model_database_provider_qualified_aliases_keep_capabilities() -> None:
    assert ModelDatabase.get_max_output_tokens(
        "anthropic-vertex.sonnet"
    ) == ModelDatabase.get_max_output_tokens("sonnet")


def test_anthropic_catalog_keeps_current_and_vertex_legacy_models() -> None:
    assert ModelDatabase.get_model_params("claude-opus-4-7") is not None
    assert ModelDatabase.get_model_params("claude-opus-4-6") is not None
    assert ModelDatabase.get_model_params("claude-sonnet-4-6") is not None
    assert ModelDatabase.get_model_params("claude-haiku-4-5") is not None

    assert ModelDatabase.get_model_params("claude-3-5-haiku-latest") is not None
    assert ModelDatabase.get_model_params("claude-sonnet-4-20250514") is not None
    assert ModelDatabase.get_model_params("claude-opus-4-20250514") is not None

    assert ModelDatabase.get_model_params("claude-3-haiku-20240307") is None
    assert ModelDatabase.get_model_params("claude-3-5-sonnet-20241022") is None
    assert ModelDatabase.get_model_params("claude-3-7-sonnet-20250219") is None


def _google_native_catalog_entries() -> list[tuple[str, ModelParameters]]:
    entries: list[tuple[str, ModelParameters]] = []
    for model in ModelDatabase.list_models():
        if not model.startswith("gemini-"):
            continue
        if ModelDatabase.get_default_provider(model) != Provider.GOOGLE:
            continue
        params = ModelDatabase.get_model_params(model, provider=Provider.GOOGLE)
        assert params is not None
        entries.append((model, params))
    return entries


def test_google_native_catalog_uses_schema_mode() -> None:
    gemini_entries = _google_native_catalog_entries()

    assert gemini_entries
    assert {params.json_mode for _, params in gemini_entries} == {"schema"}


def test_google_native_catalog_has_no_gemini_25_preview_entries() -> None:
    gemini_models = {model for model, _ in _google_native_catalog_entries()}

    assert {"gemini-2.5-flash", "gemini-2.5-pro", "gemini-3.5-flash"} <= gemini_models
    assert not {
        model for model in gemini_models if model.startswith("gemini-2.5-") and "preview" in model
    }


def test_google_native_schema_tool_policy_matches_catalog_entries() -> None:
    policies = {params.structured_tool_policy for _, params in _google_native_catalog_entries()}

    assert policies == {None, "no_tools"}


@pytest.mark.parametrize("mime", ["image/png", "application/pdf", "audio/mpeg", "video/mp4"])
def test_gemini38_supports_documented_inputs_and_structured_output(mime: str) -> None:
    assert ModelDatabase.supports_mime("gemini-3.8-flash", mime)
    assert ModelDatabase.get_json_mode("gemini-3.8-flash") == "schema"


def test_vertex_helium_has_native_gemini_capabilities() -> None:
    params = ModelDatabase.get_model_params("google-vertex.helium")

    assert params is not None
    assert params.default_provider == Provider.GOOGLE_VERTEX
    assert params.context_window == 1_048_576
    assert params.max_output_tokens == 65_536
    assert params.reasoning == "google_thinking"
    assert params.reasoning_effort_spec is not None
    assert params.reasoning_effort_spec.allowed_efforts == [
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
    ]
    assert params.ptc_enabled
    assert params.google_search_supported


def test_google_flex_eligibility_depends_on_the_route() -> None:
    for model in ("gemini-3.7-flash", "gemini-3.8-flash"):
        assert ModelDatabase.get_google_service_tiers(model, vertex=True) == ("flex",)

    for model in ("helium", "hydrogen", "argon", "carbon", "neon"):
        assert ModelDatabase.get_google_service_tiers(model) == ("flex",)
        assert ModelDatabase.get_google_service_tiers(model, vertex=True) == ()

    assert ModelDatabase.get_google_service_tiers("google-vertex.gemini35flash") == ("flex",)
    assert ModelDatabase.get_google_service_tiers("gemini-3.5-flash") == ()
    assert (
        ModelDatabase.get_google_service_tiers("gemini-3.1-flash-lite-preview", vertex=True) == ()
    )
    assert ModelDatabase.get_google_service_tiers("unknown-model", vertex=True) == ()


def test_huggingface_qwen35_structured_output_uses_prompted_json_object_mode() -> None:
    schema = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
    }
    tool = Tool(
        name="lookup",
        description="Lookup data.",
        input_schema={"type": "object", "properties": {}},
    )
    llm = _make_hf_llm("Qwen/Qwen3.5-397B-A17B")

    prepared_messages, prepared_params = llm._prepare_structured_request(
        [Prompt.user("return json")],
        RequestParams(structured_schema=schema),
        [tool],
    )

    assert llm.resolve_structured_tool_policy(RequestParams(structured_schema=schema)) == "no_tools"
    assert prepared_params.response_format == {"type": "json_object"}
    prepared_text = prepared_messages[-1].last_text()
    assert prepared_text is not None
    assert "YOU MUST RESPOND WITH A JSON OBJECT" in prepared_text


def test_huggingface_qwen36_structured_output_uses_prompt_only() -> None:
    schema = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
    }
    llm = _make_hf_llm("Qwen/Qwen3.6-35B-A3B")

    prepared_messages, prepared_params = llm._prepare_structured_request(
        [Prompt.user("return json")],
        RequestParams(structured_schema=schema),
    )

    assert llm.resolve_structured_tool_policy(RequestParams(structured_schema=schema)) == "no_tools"
    assert prepared_params.response_format is None
    prepared_text = prepared_messages[-1].last_text()
    assert prepared_text is not None
    assert "YOU MUST RESPOND WITH A JSON OBJECT" in prepared_text


def test_qwen38_defers_json_object_until_after_tool_use() -> None:
    schema = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
    }
    tool = Tool(
        name="lookup",
        description="Lookup data.",
        input_schema={"type": "object", "properties": {}},
    )
    llm = _make_hf_llm("Qwen/Qwen3.8-27B")
    messages = [Prompt.user("look up and return json")]
    request_params = RequestParams(structured_schema=schema)

    prepared_messages, prepared_params = llm._prepare_structured_request(
        messages,
        request_params,
        [tool],
    )

    assert llm._should_defer_structured_schema_for_tools(
        messages,
        request_params,
        [tool],
    )
    assert prepared_params.structured_schema is None
    assert prepared_params.response_format is None
    assert not llm._should_suppress_tools_for_structured_final(
        prepared_messages,
        prepared_params,
        [tool],
    )


def test_model_database_anthropic_web_tool_versions_for_46_models():
    assert (
        ModelDatabase.get_anthropic_web_search_version("claude-opus-4-6") == "web_search_20260209"
    )
    assert ModelDatabase.get_anthropic_web_fetch_version("claude-opus-4-6") == "web_fetch_20260209"
    assert ModelDatabase.get_anthropic_required_betas("claude-opus-4-6") == (
        "code-execution-web-tools-2026-02-09",
    )

    assert (
        ModelDatabase.get_anthropic_web_search_version("claude-sonnet-4-6") == "web_search_20260209"
    )
    assert (
        ModelDatabase.get_anthropic_web_fetch_version("claude-sonnet-4-6") == "web_fetch_20260209"
    )


def test_model_database_anthropic_web_tool_versions_for_non_46_models():
    assert (
        ModelDatabase.get_anthropic_web_search_version("claude-sonnet-4-5") == "web_search_20250305"
    )
    assert (
        ModelDatabase.get_anthropic_web_fetch_version("claude-sonnet-4-5") == "web_fetch_20250910"
    )
    assert ModelDatabase.get_anthropic_required_betas("claude-sonnet-4-5") is None


def test_model_database_anthropic_web_tool_versions_unknown_model():
    assert ModelDatabase.get_anthropic_web_search_version("unknown-model") is None
    assert ModelDatabase.get_anthropic_web_fetch_version("unknown-model") is None
    assert ModelDatabase.get_anthropic_required_betas("unknown-model") is None


def test_model_database_anthropic_task_budget_support() -> None:
    assert ModelDatabase.supports_anthropic_task_budget("claude-opus-4-7") is True
    assert ModelDatabase.supports_anthropic_task_budget("claude-opus-4-6") is False


@pytest.mark.parametrize("alias", ["sonnet", "opus", "haiku", "fable", "sonnet46", "haiku45"])
def test_anthropic_vertex_search_is_basic_only(alias: str) -> None:
    model = ModelDatabase.get_model_params(f"anthropic-vertex.{alias}")
    assert model is not None
    assert model.anthropic_web_search_version == "web_search_20250305"
    assert model.anthropic_web_fetch_version is None
    assert model.anthropic_required_betas is None


def test_model_database_anthropic_vertex_caps_are_provider_aware() -> None:
    assert (
        ModelDatabase.get_long_context_window(
            "claude-sonnet-4-5",
            provider=Provider.ANTHROPIC_VERTEX,
        )
        == 1_000_000
    )
    assert not ModelDatabase.supports_mime(
        "claude-sonnet-4-6",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        provider=Provider.ANTHROPIC_VERTEX,
    )
    assert ModelDatabase.supports_mime(
        "claude-sonnet-4-6",
        "application/pdf",
        provider=Provider.ANTHROPIC_VERTEX,
    )


def test_model_database_anthropic_linked_office_docs_are_not_supported() -> None:
    assert not ModelDatabase.supports_mime(
        "claude-sonnet-4-5",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        provider=Provider.ANTHROPIC,
        resource_source="link",
    )
    assert ModelDatabase.supports_mime(
        "claude-sonnet-4-5",
        "image/png",
        provider=Provider.ANTHROPIC,
        resource_source="link",
    )


def test_model_database_max_tokens_lookup_contract() -> None:
    max_tokens = ModelDatabase.get_default_max_tokens("gpt-5.6")

    assert isinstance(max_tokens, int)
    assert max_tokens > 0
    assert ModelDatabase.get_default_max_tokens("unknown-model") is None
    assert ModelDatabase.get_default_max_tokens("") is None


def test_model_database_default_temperature():
    assert ModelDatabase.get_default_temperature("passthrough") == 0.0
    assert ModelDatabase.get_default_temperature("unknown-model") is None
    assert ModelDatabase.get_default_temperature(None) is None


def test_model_database_tokenizes_returns_copy() -> None:
    tokenizes = ModelDatabase.get_tokenizes("claude-sonnet-4-0")
    assert tokenizes is not None

    tokenizes.append("application/x-test")

    assert "application/x-test" not in (ModelDatabase.get_tokenizes("claude-sonnet-4-0") or [])


def test_model_database_supports_mime_basic():
    """Test MIME support lookups with normalization and aliases."""
    # Known multimodal model supports images and pdf
    assert ModelDatabase.supports_mime("claude-sonnet-4-0", "image/png")
    assert ModelDatabase.supports_mime(
        "claude-sonnet-4-0", "document/pdf"
    )  # alias -> application/pdf
    assert ModelDatabase.supports_mime(
        "claude-sonnet-4-0",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert ModelDatabase.supports_mime(
        "gpt-4o",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    )
    assert not ModelDatabase.supports_mime(
        "gpt-4o",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        provider=Provider.OPENAI,
    )
    assert ModelDatabase.supports_mime("gpt-4o", "document/pdf", provider=Provider.OPENAI)
    assert not ModelDatabase.supports_mime(
        "deepseek-v4-flash",
        "document/pdf",
        provider=Provider.OPENAI,
    )

    # Text-only models should not support images
    assert not ModelDatabase.supports_mime("deepseek-v4-pro", "image/png")
    assert not ModelDatabase.supports_mime("deepseek-v4-flash", "pdf")
    assert not ModelDatabase.supports_mime(
        "deepseek-v4-flash",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    for mime_type in ("image/jpeg", "image/png", "image/gif", "image/webp"):
        assert ModelDatabase.supports_mime("deepseek-v4-flash-vision-exp", mime_type)
    assert not ModelDatabase.supports_mime("deepseek-v4-flash-vision-exp", "application/pdf")

    # Wildcard checks
    assert ModelDatabase.supports_mime("gpt-4o", "image/*")
    # Bare extensions
    assert ModelDatabase.supports_mime("gpt-4o", "png")


def test_deepseek_hf_flash_remains_text_only() -> None:
    assert not ModelDatabase.supports_mime("deepseek-ai/DeepSeek-V4-Flash-0731", "image/png")


def test_deepseek_v4_flash_uses_learned_shell_contract() -> None:
    for model_name in (
        "deepseek-flash",
        "deepseek-v4-flash",
        "deepseek-ai/DeepSeek-V4-Flash-0731",
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    ):
        params = ModelDatabase.get_model_params(model_name)

        assert params is not None
        assert params.ptc_enabled is True
        assert params.managed_process_poll_folding is True
        assert params.shell_tool_name == "Shell"
        assert params.shell_tool_requires_description is False
        assert params.shell_edit_tool == "write_text_file"
        assert params.model_specific == ModelDatabase.PYTHON_SANDBOX_REMINDER
        assert "When using `exec_sandbox`" in params.model_specific
        assert "Python, not JavaScript" in params.model_specific
        assert "write_text_file" not in params.model_specific
        assert "heredoc" not in params.model_specific.casefold()

    pro = ModelDatabase.get_model_params("deepseek-v4-pro")
    assert pro is not None
    assert pro.ptc_enabled is False
    assert pro.model_specific == ModelDatabase.MODEL_PREFERS_WRITER_EDITOR
    assert "write_text_file" in pro.model_specific


def test_gemini_37_flash_uses_validated_shell_contract() -> None:
    params = ModelDatabase.get_model_params("gemini-3.7-flash")

    assert params is not None
    assert params.shell_tool_profile == "minimal_process"
    assert params.shell_edit_tool == "write_text_file"


def test_model_database_xai_image_input_mime_types_match_docs():
    vision_model = "grok-4.5"

    assert ModelDatabase.supports_mime(vision_model, "image/jpeg")
    assert ModelDatabase.supports_mime(vision_model, "jpg")
    assert ModelDatabase.supports_mime(vision_model, "image/png")
    assert not ModelDatabase.supports_mime(vision_model, "image/webp")
    assert ModelDatabase.supports_mime("grok-4.3", "image/png")
    assert not ModelDatabase.supports_mime("grok-4.3", "image/webp")


def test_model_database_google_video_audio_mime_types():
    """Test that Google models support expanded video/audio MIME types."""
    # Video formats (MP4, AVI, FLV, MOV, MPEG, MPG, WebM)
    assert ModelDatabase.supports_mime("gemini-2.0-flash", "video/mp4")
    assert ModelDatabase.supports_mime("gemini-2.0-flash", "video/x-msvideo")  # AVI
    assert ModelDatabase.supports_mime("gemini-2.0-flash", "video/x-flv")  # FLV
    assert ModelDatabase.supports_mime("gemini-2.0-flash", "video/quicktime")  # MOV
    assert ModelDatabase.supports_mime("gemini-2.0-flash", "video/mpeg")  # MPEG, MPG
    assert ModelDatabase.supports_mime("gemini-2.0-flash", "video/webm")

    # Audio formats
    assert ModelDatabase.supports_mime("gemini-2.0-flash", "audio/wav")
    assert ModelDatabase.supports_mime("gemini-2.0-flash", "audio/mpeg")
    assert ModelDatabase.supports_mime("gemini-2.0-flash", "audio/mp3")
    assert ModelDatabase.supports_mime("gemini-2.0-flash", "audio/aac")
    assert ModelDatabase.supports_mime("gemini-2.0-flash", "audio/ogg")
    assert ModelDatabase.supports_mime("gemini-2.0-flash", "audio/flac")

    # Non-Google models should NOT support video/audio
    assert not ModelDatabase.supports_mime("claude-sonnet-4-0", "video/mp4")
    assert not ModelDatabase.supports_mime("claude-sonnet-4-0", "audio/wav")
    assert not ModelDatabase.supports_mime("gpt-4o", "video/mp4")
    assert not ModelDatabase.supports_mime("gpt-4o", "audio/mpeg")


def test_llm_uses_model_database_for_max_tokens():
    """Test that LLM instances use ModelDatabase for maxTokens defaults"""

    agent = LlmAgent(AgentConfig(name="Test Agent"))
    # Test with a model that has 8192 max_output_tokens (should get full amount)
    factory = ModelFactory.create_factory("claude-sonnet-4-0")
    llm = factory(agent=agent)
    assert isinstance(llm, FastAgentLLM)
    assert llm.default_request_params.max_tokens == 64000

    # Test with a model that has high max_output_tokens (should get full amount)
    factory2 = ModelFactory.create_factory("o1")
    llm2 = factory2(agent=agent)
    assert isinstance(llm2, FastAgentLLM)
    assert llm2.default_request_params.max_tokens == 100000

    # Test with passthrough model (should get its configured max tokens)
    factory3 = ModelFactory.create_factory("passthrough")
    llm3 = factory3(agent=agent)
    assert isinstance(llm3, FastAgentLLM)
    expected_max_tokens = ModelDatabase.get_default_max_tokens("passthrough")
    assert llm3.default_request_params.max_tokens == expected_max_tokens
    assert llm3.default_request_params.temperature is None


def test_llm_usage_tracking_uses_model_database():
    """Test that usage tracking uses ModelDatabase for context windows"""
    factory = ModelFactory.create_factory("passthrough")
    agent = LlmAgent(AgentConfig(name="Test Agent"))
    llm = factory(agent=agent, model="claude-sonnet-4-0")
    assert isinstance(llm, FastAgentLLM)

    # The usage_accumulator should be able to get context window from ModelDatabase
    # when it has a model set (this happens when turns are added)
    usage_accumulator = llm.usage_accumulator
    assert usage_accumulator is not None
    usage_accumulator.model = "claude-sonnet-4-0"
    assert usage_accumulator.context_window_size == 200000
    assert llm.default_request_params.max_tokens == 64000  # Should match ModelDatabase default

    # Test with unknown model
    usage_accumulator.model = "unknown-model"
    assert usage_accumulator.context_window_size is None


def test_openai_provider_preserves_all_settings():
    """Test that OpenAI provider doesn't lose any original settings"""
    factory = ModelFactory.create_factory("gpt-4o")
    agent = LlmAgent(AgentConfig(name="Test Agent"))

    llm = factory(agent=agent, instruction="You are a helpful assistant")
    assert isinstance(llm, FastAgentLLM)

    # Verify all the original OpenAI settings are preserved
    params = llm.default_request_params
    assert params.model == "gpt-4o"
    assert params.parallel_tool_calls  # Should come from base
    assert (
        params.max_iterations == DEFAULT_MAX_ITERATIONS
    )  # Should come from default setting    assert params.use_history  # Should come from base
    assert (
        params.system_prompt == "You are a helpful assistant"
    )  # Should come from base (self.instruction)
    assert params.max_tokens == 16384  # Model-aware from ModelDatabase (gpt-4o)


def test_model_database_stream_modes():
    """Ensure models can opt into manual streaming mode."""
    assert ModelDatabase.get_stream_mode("gpt-4o") == "openai"
    assert ModelDatabase.get_stream_mode("minimaxai/minimax-m2") == "manual"
    assert ModelDatabase.get_stream_mode("unknown-model") == "openai"


def test_model_database_response_transports():
    assert ModelDatabase.supports_response_transport("gpt-5.3-codex", "websocket") is True
    assert ModelDatabase.supports_response_transport("gpt-4o", "websocket") is None


def test_model_database_response_service_tiers() -> None:
    assert ModelDatabase.supports_response_service_tier("gpt-5.3-chat-latest", "flex") is False
    assert ModelDatabase.supports_response_service_tier("gpt-5.4", "flex") is True
    assert ModelDatabase.supports_response_service_tier("gpt-4o", "flex") is None


def test_model_database_response_websocket_provider_support() -> None:
    assert ModelDatabase.supports_response_websocket_provider("gpt-5.4", Provider.RESPONSES) is True
    assert (
        ModelDatabase.supports_response_websocket_provider(
            "gpt-5.3-codex-spark", Provider.RESPONSES
        )
        is False
    )
    assert ModelDatabase.supports_response_websocket_provider("gpt-4o", Provider.RESPONSES) is None


def test_glm_51_matches_glm_5_capabilities() -> None:
    old = ModelDatabase.get_model_params("zai-org/glm-5")
    new = ModelDatabase.get_model_params("zai-org/glm-5.1")

    assert old is not None
    assert new is not None
    old_dump = old.model_dump()
    new_dump = new.model_dump()
    old_dump.pop("structured_tool_policy", None)
    new_dump.pop("structured_tool_policy", None)
    assert new_dump == old_dump
    assert new.structured_tool_policy == "no_tools"


def test_model_database_codex_spark_is_text_only() -> None:
    assert ModelDatabase.supports_mime("gpt-5.3-codex-spark", "text/plain")
    assert not ModelDatabase.supports_mime("gpt-5.3-codex-spark", "application/pdf")
    assert not ModelDatabase.supports_mime("gpt-5.3-codex-spark", "image/png")


def test_model_database_text_verbosity_spec():
    """Ensure text verbosity support is tracked for GPT-5 models."""
    spec = ModelDatabase.get_text_verbosity_spec("gpt-5")
    assert spec is not None
    assert "low" in spec.allowed
    assert ModelDatabase.get_text_verbosity_spec("gpt-4o") is None


def test_openai_llm_normalizes_repeated_roles():
    """Verify role normalization collapses repeated role strings."""
    agent = LlmAgent(AgentConfig(name="Test Agent"))
    factory = ModelFactory.create_factory("gpt-4o")
    llm = factory(agent=agent)
    assert isinstance(llm, OpenAILLM)

    assert llm._normalize_role("assistantassistant") == "assistant"
    assert llm._normalize_role(" assistantASSISTANTassistant ") == "assistant"
    assert llm._normalize_role("user") == "user"
    assert llm._normalize_role(None) == "assistant"


def test_openai_llm_uses_model_database_reasoning_flag():
    """Ensure reasoning detection honors ModelDatabase capabilities."""
    agent = LlmAgent(AgentConfig(name="Test Agent"))

    reasoning_llm = ModelFactory.create_factory("o1")(agent=agent)
    assert isinstance(reasoning_llm, ResponsesLLM)
    assert reasoning_llm._reasoning
    assert getattr(reasoning_llm, "_reasoning_mode", None) == "openai"

    standard_llm = ModelFactory.create_factory("gpt-4o")(agent=agent)
    assert isinstance(standard_llm, OpenAILLM)
    assert not standard_llm._reasoning
    assert getattr(standard_llm, "_reasoning_mode", None) is None


def _hf_request_args(llm: HuggingFaceLLM):
    messages = [{"role": "user", "content": "hi"}]
    return llm._prepare_api_request(messages, None, llm.default_request_params)


def _make_hf_llm(model: str, hf_settings: HuggingFaceSettings | None = None) -> HuggingFaceLLM:
    settings = Settings(hf=hf_settings or HuggingFaceSettings())
    context = Context(config=settings)
    return HuggingFaceLLM(context=context, model=model, name="test-agent")


def _make_hf_llm_with_reasoning(
    model: str,
    reasoning: bool | str | int | None,
) -> HuggingFaceLLM:
    settings = Settings(hf=HuggingFaceSettings())
    context = Context(config=settings)
    return HuggingFaceLLM(
        context=context,
        model=model,
        name="test-agent",
        reasoning_effort=reasoning,
    )


def test_huggingface_appends_default_provider_from_config():
    llm = _make_hf_llm(
        "moonshotai/kimi-k2-instruct", HuggingFaceSettings(default_provider="fireworks-ai")
    )

    assert llm.default_request_params.model == "moonshotai/kimi-k2-instruct"

    args = _hf_request_args(llm)
    assert args["model"] == "moonshotai/kimi-k2-instruct:fireworks-ai"


def test_huggingface_env_default_provider(monkeypatch):
    monkeypatch.setenv("HF_DEFAULT_PROVIDER", "router")
    llm = _make_hf_llm("moonshotai/kimi-k2-instruct")

    args = _hf_request_args(llm)
    assert args["model"] == "moonshotai/kimi-k2-instruct:router"


def test_huggingface_explicit_provider_overrides_default():
    llm = _make_hf_llm(
        "moonshotai/kimi-k2-instruct:custom", HuggingFaceSettings(default_provider="router")
    )

    assert llm.default_request_params.model == "moonshotai/kimi-k2-instruct"
    args = _hf_request_args(llm)
    assert args["model"] == "moonshotai/kimi-k2-instruct:custom"


def test_huggingface_glm_disable_reasoning_toggle():
    llm = _make_hf_llm_with_reasoning("zai-org/glm-4.7", reasoning=False)

    args = _hf_request_args(llm)
    extra_body = args.get("extra_body")
    assert isinstance(extra_body, dict)
    assert extra_body["disable_reasoning"] is True


@pytest.mark.parametrize("provider, effort", [("zai-org", "max"), ("deepinfra", "xhigh")])
def test_huggingface_glm52_default_reasoning(provider: str, effort: str):
    model = f"zai-org/glm-5.2:{provider}"
    args = _hf_request_args(_make_hf_llm(model))
    assert args["model"] == model
    assert args["reasoning_effort"] == effort
    assert "extra_body" not in args


def test_huggingface_glm52_default_ignores_openai_reasoning_default():
    settings = Settings(
        hf=HuggingFaceSettings(),
        openai=OpenAISettings(reasoning="medium"),
    )
    context = Context(config=settings)
    llm = HuggingFaceLLM(context=context, model="zai-org/glm-5.2:zai-org", name="test-agent")

    args = _hf_request_args(llm)
    assert args["reasoning_effort"] == "max"


@pytest.mark.parametrize("provider", ["baseten", "deepinfra"])
def test_huggingface_deepseek_v4_flash_routes_use_reasoning_effort(provider: str):
    llm = _make_hf_llm(f"deepseek-ai/DeepSeek-V4-Flash-0731:{provider}")
    assert _hf_request_args(llm)["reasoning_effort"] == "max"


@pytest.mark.parametrize("provider", ["baseten", "deepinfra"])
def test_huggingface_deepseek_v4_flash_routes_disable_reasoning(provider: str):
    llm = _make_hf_llm_with_reasoning(
        f"deepseek-ai/DeepSeek-V4-Flash-0731:{provider}", reasoning=False
    )
    assert _hf_request_args(llm)["reasoning_effort"] == "none"


@pytest.mark.parametrize("provider", ["zai-org", "together", "deepinfra", "novita"])
def test_huggingface_glm52_routes_use_json_object_structured_mode(provider: str):
    llm = _make_hf_llm(f"zai-org/glm-5.2:{provider}")
    assert llm._structured_json_mode(llm.default_request_params) == "object"


@pytest.mark.parametrize(
    "model, reasoning, effort",
    [
        ("zai-org/glm-5.2:deepinfra", "xhigh", "xhigh"),
        ("zai-org/glm-5.2:deepinfra", False, "none"),
        ("zai-org/glm-5.2:zai-org", "high", "high"),
        ("zai-org/glm-5.2:zai-org", False, "none"),
        ("moonshotai/kimi-k2.5", False, "none"),
        ("moonshotai/kimi-k2.6", False, "none"),
        ("Qwen/Qwen3.5-397B-A17B", False, "none"),
    ],
)
def test_huggingface_explicit_reasoning_maps_to_top_level_effort(model, reasoning, effort):
    args = _hf_request_args(_make_hf_llm_with_reasoning(model, reasoning=reasoning))
    assert args["reasoning_effort"] == effort
    assert "extra_body" not in args


@pytest.mark.parametrize(
    "model, omitted_key",
    [("moonshotai/kimi-k2.5", "thinking"), ("moonshotai/kimi-k2.6", "chat_template_kwargs")],
)
def test_huggingface_kimi_default_reasoning_omits_toggle(model, omitted_key):
    extra_body = _hf_request_args(_make_hf_llm(model)).get("extra_body")
    if isinstance(extra_body, dict):
        assert omitted_key not in extra_body
    else:
        assert extra_body is None


def test_huggingface_qwen35_reasoning_toggle_uses_provider_default():
    llm = _make_hf_llm_with_reasoning("Qwen/Qwen3.5-397B-A17B", reasoning=True)

    args = _hf_request_args(llm)
    assert "extra_body" not in args
    assert "reasoning_effort" not in args


def test_huggingface_routed_reasoning_removes_legacy_chat_template() -> None:
    llm = _make_hf_llm_with_reasoning("Qwen/Qwen3.5-397B-A17B", reasoning=False)
    request_params = llm.default_request_params.model_copy(
        update={
            "metadata": {
                "extra_body": {
                    "chat_template_kwargs": {"temperature": 0.2},
                }
            }
        }
    )

    args = llm._prepare_api_request(
        [{"role": "user", "content": "hi"}],
        None,
        request_params,
    )
    assert args["reasoning_effort"] == "none"
    assert "extra_body" not in args


def test_huggingface_qwen35_default_reasoning_uses_provider_default():
    llm = _make_hf_llm("Qwen/Qwen3.5-397B-A17B")

    args = _hf_request_args(llm)
    assert "extra_body" not in args
    assert "reasoning_effort" not in args


def test_huggingface_deepseek_v4_pro_uses_reasoning_content_streaming_metadata():
    llm = _make_hf_llm("deepseek-ai/DeepSeek-V4-Pro:fireworks-ai")

    assert llm.default_request_params.model == "deepseek-ai/DeepSeek-V4-Pro"
    assert llm.default_request_params.max_tokens == 393_216
    assert getattr(llm, "_reasoning_mode", None) == "reasoning_content"

    args = _hf_request_args(llm)
    assert args["model"] == "deepseek-ai/DeepSeek-V4-Pro:fireworks-ai"
    assert args["max_tokens"] == 393_216


def test_huggingface_qwen35_reasoning_stream_hidden_when_disabled():
    llm = _make_hf_llm_with_reasoning("Qwen/Qwen3.5-397B-A17B", reasoning=False)

    segments = ReasoningTextAccumulator()
    active = llm._handle_reasoning_delta(
        reasoning_mode="reasoning_content",
        reasoning_text="hidden reasoning",
        reasoning_active=False,
        reasoning_segments=segments,
    )

    assert active is False
    assert segments.parts() == []


def test_huggingface_qwen35_reasoning_stream_visible_when_enabled():
    llm = _make_hf_llm_with_reasoning("Qwen/Qwen3.5-397B-A17B", reasoning=True)

    segments = ReasoningTextAccumulator()
    active = llm._handle_reasoning_delta(
        reasoning_mode="reasoning_content",
        reasoning_text="visible reasoning",
        reasoning_active=False,
        reasoning_segments=segments,
    )

    assert active is False
    assert segments.parts() == ["visible reasoning"]


def test_model_database_runtime_model_params_registration():
    model_name = "vendor/runtime-model"
    ModelDatabase.unregister_runtime_model_params(model_name)

    params = ModelParameters(
        context_window=12345,
        max_output_tokens=678,
        tokenizes=["text/plain"],
        default_provider=Provider.OPENROUTER,
    )

    ModelDatabase.register_runtime_model_params(model_name, params)

    retrieved = ModelDatabase.get_model_params(model_name)
    assert retrieved is not None
    assert retrieved.context_window == 12345
    assert retrieved.max_output_tokens == 678
    assert ModelDatabase.get_default_provider(model_name) == Provider.OPENROUTER
    assert model_name in ModelDatabase.list_runtime_models(Provider.OPENROUTER)

    ModelDatabase.unregister_runtime_model_params(model_name)
    assert ModelDatabase.get_model_params(model_name) is None


def test_runtime_metadata_requires_a_provider_when_ambiguous() -> None:
    model = "vendor/runtime-model"
    router = ModelParameters(
        context_window=4321,
        max_output_tokens=123,
        tokenizes=["text/plain"],
        default_provider=Provider.OPENROUTER,
    )
    hf = router.model_copy(
        update={"context_window": 8765, "default_provider": Provider.HUGGINGFACE}
    )
    try:
        ModelDatabase.register_runtime_model_params(model, router)
        ModelDatabase.register_runtime_model_params(model, hf)
        assert ModelDatabase.get_model_params(model) is None
        assert ModelDatabase.get_default_provider(model) is None
        assert ModelDatabase.get_context_window(f"hf.{model}") == 8765
        assert ModelDatabase.get_context_window(f"openrouter.{model}") == 4321

        ModelDatabase.unregister_runtime_model_params(f"hf.{model}")
        assert ModelDatabase.get_context_window(model) == 4321
        assert ModelDatabase.get_default_provider(model) is Provider.OPENROUTER

        ModelDatabase.register_runtime_model_params(model, hf)
        ModelDatabase.clear_runtime_model_params(Provider.OPENROUTER)
        assert ModelDatabase.get_context_window(model) == 8765
        assert ModelDatabase.get_context_window(f"openrouter.{model}") is None
    finally:
        ModelDatabase.unregister_runtime_model_params(f"hf.{model}")
        ModelDatabase.unregister_runtime_model_params(f"openrouter.{model}")


def test_codex_preset_and_request_budgets_follow_selected_route() -> None:
    codex = ModelFactory.resolve_model_spec("sol")
    responses = ModelFactory.resolve_model_spec("gpt-6.2-sol")
    assert codex.provider is Provider.CODEX_RESPONSES
    assert responses.provider is Provider.RESPONSES
    assert codex.context_window != responses.context_window
    assert ModelDatabase.get_default_provider("sol") is codex.provider
    assert ModelDatabase.get_model_params("sol") == codex.model_params
    assert ModelDatabase.get_model_params("gpt62sol") == responses.model_params
    for route in (codex, responses):
        assert (
            ModelDatabase.get_request_model_params(
                route.wire_model_name, request_provider=route.provider
            )
            == route.model_params
        )


def test_model_specific_defaults_for_gpt_53_plus_family():
    expected = "Before making tool calls, send a brief preamble to the user explaining what you’re about to do."

    for model_name in (
        "gpt-5.3-codex",
        "gpt-5.3-codex-spark",
        "gpt-5.3-chat-latest",
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "gpt-5.5",
    ):
        assert ModelDatabase.get_model_specific(model_name) == expected

    assert ModelDatabase.get_model_specific("gpt-5.2") == ""


def test_gemini_model_specific_mentions_youtube_capability():
    for model_name in (
        "gemini-2.0-flash",
        "gemini-2.5-pro",
        "gemini-3.5-flash",
        "gemini-3-pro-preview",
        "gemini-3-flash-preview",
    ):
        model_specific = ModelDatabase.get_model_specific(model_name)
        assert "YouTube" in model_specific
        assert "capable" in model_specific
        assert "free" not in model_specific.lower()
        assert ModelDatabase.supports_mime(model_name, "video/mp4")


@pytest.mark.parametrize("model", ["grok-4.7-build-fast", "grok47fast", "grokfast"])
def test_grok_47_fast_inherits_standard_capabilities(model: str) -> None:
    standard = ModelDatabase.get_model_params("grok-4.7")
    fast = ModelDatabase.get_model_params(model)
    assert standard is not None
    assert fast is not None
    assert fast.fast
    assert fast.model_dump(exclude={"fast"}) == standard.model_dump(exclude={"fast"})


def test_catalog_entries_are_internally_consistent() -> None:
    """Catalog invariants; per-model limits are data, not test literals."""
    problems: list[str] = []
    for model, params in ModelDatabase.MODELS.items():
        if params.max_output_tokens > params.context_window:
            problems.append(f"{model}: max_output_tokens exceeds context_window")
        if (
            params.long_context_window is not None
            and params.long_context_window <= params.context_window
        ):
            problems.append(f"{model}: long_context_window does not extend context_window")
        spec = params.reasoning_effort_spec
        if spec is not None and spec.default is not None and spec.default.kind == "effort":
            allowed = [*(spec.allowed_efforts or []), *(["auto"] if spec.allow_auto else [])]
            if spec.default.value not in allowed:
                problems.append(f"{model}: default effort {spec.default.value!r} not allowed")

    assert problems == []


@pytest.mark.parametrize(
    "model, limit",
    [
        ("gpt-6-luna", 64_000),
        ("gpt-6-sol", None),
        ("gpt-6-astra", None),
        ("gpt-5.6-luna", None),
        ("grok-4.3", None),
    ],
)
def test_runaway_tool_input_limit_applies_only_to_gpt_6_luna(model: str, limit: int | None) -> None:
    params = ModelDatabase.get_model_params(model)
    assert params is not None
    assert params.tool_input_stream_delta_limit == limit
