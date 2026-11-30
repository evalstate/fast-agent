"""
Testing notes:

- This module owns parser/factory contracts: model strings, alias resolution,
  query-string overrides, and basic provider-specific factory wiring.
- Prefer stable local aliases (TEST_ALIASES) when the behavior under test is
  generic suffix/query handling; this keeps tests from mirroring the full
  production preset table.
- Keep only a small number of production-alias smoke tests for intentional
  product decisions such as promoted defaults or compatibility aliases.
- Detailed capability assertions belong in test_model_database.py; catalog
  current/legacy bookkeeping belongs in test_model_selection_catalog.py; pure
  user-visible formatting belongs in ui/test_model_display.py.
"""

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.config import Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.llm.compaction_support import CompactAt
from fast_agent.llm.model_aliases import BUILTIN_MODEL_ALIASES
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_factory import ModelFactory, ParsedModelSpec, Provider
from fast_agent.llm.model_selection import ModelSelectionCatalog
from fast_agent.llm.provider.anthropic.llm_anthropic import AnthropicLLM
from fast_agent.llm.provider.anthropic.llm_anthropic_vertex import AnthropicVertexLLM
from fast_agent.llm.provider.google.llm_google_native import GoogleNativeLLM
from fast_agent.llm.provider.openai.llm_atlascloud import AtlasCloudLLM
from fast_agent.llm.provider.openai.llm_generic import GenericLLM
from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting
from fast_agent.types import RequestParams

# Test aliases - decoupled from production MODEL_PRESETS
# These provide stable test data that won't break when production aliases change
TEST_ALIASES = {
    "kimi": "hf.moonshotai/Kimi-K2-Instruct-0905",  # No default provider
    "glm": "hf.zai-org/GLM-4.6:cerebras",  # Has default provider
    "qwen35": "hf.Qwen/Qwen3.5-397B-A17B:novita",
    "minimax": "hf.MiniMaxAI/MiniMax-M2",  # No default provider
}


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("muse-spark-1.2", "muse-spark-1.2"),
        ("muse-spark-1.2-contributor", "muse-spark-1.2-contributor"),
        ("Muse Spark 1.2", "muse-spark-1.2"),
        ("Muse Spark 1.2 (Contributor)", "muse-spark-1.2-contributor"),
    ],
)
def test_metaai_legacy_models_still_resolve(model: str, expected: str) -> None:
    config = ModelFactory.parse_model_string(model)
    assert config.provider == Provider.META_AI
    assert config.model_name == expected


def test_simple_model_names():
    """Test parsing of simple model names"""
    cases = [
        ("o1-mini", Provider.RESPONSES),
        ("claude-haiku-4-5", Provider.ANTHROPIC),
        ("claude-sonnet-4-6", Provider.ANTHROPIC),
        ("claude-opus-4-6", Provider.ANTHROPIC),
    ]

    for model_name, expected_provider in cases:
        config = ModelFactory.parse_model_string(model_name)
        assert config.provider == expected_provider
        assert config.model_name == model_name
        assert config.reasoning_effort is None


def test_full_model_strings():
    """Test parsing of full model strings with providers"""
    cases = [
        (
            "anthropic.claude-haiku-4-5",
            Provider.ANTHROPIC,
            "claude-haiku-4-5",
            None,
        ),
        ("openai.gpt-4.1", Provider.OPENAI, "gpt-4.1", None),
        ("openai/gpt-4.1", Provider.OPENAI, "gpt-4.1", None),
        (
            "openai.o1?reasoning=high",
            Provider.OPENAI,
            "o1",
            ReasoningEffortSetting(kind="effort", value="high"),
        ),
        (
            "openai/o1?reasoning=high",
            Provider.OPENAI,
            "o1",
            ReasoningEffortSetting(kind="effort", value="high"),
        ),
    ]

    for model_str, exp_provider, exp_model, exp_effort in cases:
        config = ModelFactory.parse_model_string(model_str)
        assert config.provider == exp_provider
        assert config.model_name == exp_model
        assert config.reasoning_effort == exp_effort


def test_atlascloud_model_string_and_factory() -> None:
    config = ModelFactory.parse_model_string("atlascloud.qwen/qwen3.8-max")
    assert config.provider == Provider.ATLASCLOUD
    assert config.model_name == "qwen/qwen3.8-max"

    factory = ModelFactory.create_factory("atlascloud.qwen/qwen3.8-max")
    llm = factory(LlmAgent(AgentConfig(name="Atlas Cloud Test")))

    assert isinstance(llm, AtlasCloudLLM)
    assert llm.provider == Provider.ATLASCLOUD


def test_deprecated_reasoning_suffix_is_rejected() -> None:
    with pytest.raises(ModelConfigError, match=r"Use '\?reasoning=<value>' instead"):
        ModelFactory.parse_model_string("openai.o1.high")

    with pytest.raises(ModelConfigError, match=r"Use '\?reasoning=<value>' instead"):
        ModelFactory.parse_model_string("openai/o1.high")

    with pytest.raises(ModelConfigError, match=r"Use '\?reasoning=<value>' instead"):
        ModelFactory.parse_model_string("openai.o1.HIGH")


def test_model_query_reasoning_effort():
    config = ModelFactory.parse_model_string("openai.o1?reasoning=low")
    assert config.provider == Provider.OPENAI
    assert config.model_name == "o1"
    assert config.reasoning_effort == ReasoningEffortSetting(kind="effort", value="low")


def test_model_query_reasoning_budget():
    config = ModelFactory.parse_model_string("openai.o1?reasoning=2048")
    assert config.provider == Provider.OPENAI
    assert config.reasoning_effort == ReasoningEffortSetting(kind="budget", value=2048)


def test_model_query_reasoning_toggle():
    config = ModelFactory.parse_model_string("hf.zai-org/GLM-4.7?reasoning=off")
    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "zai-org/GLM-4.7"
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=False)


def test_model_query_instant_mode_toggle():
    config = ModelFactory.parse_model_string("hf.moonshotai/Kimi-K2.5?instant=on")
    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "moonshotai/Kimi-K2.5"
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=False)

    config = ModelFactory.parse_model_string("hf.moonshotai/Kimi-K2.5?instant=off")
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=True)

    config = ModelFactory.parse_model_string("hf.moonshotai/Kimi-K2.6?instant=on")
    assert config.model_name == "moonshotai/Kimi-K2.6"
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=False)

    config = ModelFactory.parse_model_string("hf.moonshotai/Kimi-K2.6?instant=off")
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=True)


def test_model_query_instant_rejects_reasoning_only_value():
    with pytest.raises(ModelConfigError, match="Invalid instant query value"):
        ModelFactory.parse_model_string("hf.moonshotai/Kimi-K2.5?instant=auto")


def test_model_query_structured_json():
    config = ModelFactory.parse_model_string("claude-sonnet-4-5?structured=json")
    assert config.provider == Provider.ANTHROPIC
    assert config.model_name == "claude-sonnet-4-5"
    assert config.structured_output_mode == "json"


def test_model_query_structured_tool_use():
    config = ModelFactory.parse_model_string("claude-sonnet-4-5?structured=tool_use")
    assert config.provider == Provider.ANTHROPIC
    assert config.model_name == "claude-sonnet-4-5"
    assert config.structured_output_mode == "tool_use"


def test_model_query_structured_tools_policy():
    config = ModelFactory.parse_model_string(
        "claude-sonnet-4-6?structured=json&structured_tools=defer"
    )
    assert config.structured_tool_policy == "defer"

    camel_case_config = ModelFactory.parse_model_string(
        "claude-sonnet-4-6?structuredToolPolicy=%20DEFER%20"
    )
    assert camel_case_config.structured_tool_policy == "defer"


def test_model_query_unknown_parameter_is_rejected() -> None:
    with pytest.raises(ModelConfigError, match="Unsupported model query parameter 'routing'"):
        ModelFactory.parse_model_string("claude-sonnet-4-6?routing=vertex")


def test_explicit_anthropic_vertex_provider_namespace() -> None:
    config = ModelFactory.parse_model_string("anthropic-vertex.claude-sonnet-4-6")

    assert config.provider == Provider.ANTHROPIC_VERTEX
    assert config.model_name == "claude-sonnet-4-6"


def test_model_query_unknown_parameter_rejected_for_non_anthropic_model():
    with pytest.raises(ModelConfigError, match="Unsupported model query parameter 'routing'"):
        ModelFactory.parse_model_string("openai.gpt-4.1?routing=vertex")


def test_process_poll_default_is_not_a_model_query_override() -> None:
    with pytest.raises(
        ModelConfigError,
        match="Unsupported model query parameter 'process_poll_default_wait_seconds'",
    ):
        ModelFactory.parse_model_string("xai.grok-4.5?process_poll_default_wait_seconds=420")


def test_model_query_poll_period_overrides_catalog_default() -> None:
    resolved = ModelFactory.resolve_model_spec("xai.grok-4.5?poll_period=420")

    assert resolved.model_config.process_poll_default_wait_seconds == 420
    assert resolved.process_poll_default_wait_seconds == 420
    assert resolved.model_params is not None
    assert resolved.model_params.process_poll_default_wait_seconds == 240


@pytest.mark.parametrize("value", ["9", "3601", "abc", ""])
def test_model_query_poll_period_rejects_invalid_values(value: str) -> None:
    with pytest.raises(
        ModelConfigError,
        match="Use an integer from 10 through 3600",
    ):
        ModelFactory.parse_model_string(f"xai.grok-4.5?poll_period={value}")


def test_model_query_multiple_unknown_parameters_uses_plural_error() -> None:
    with pytest.raises(
        ModelConfigError,
        match=r"Unsupported model query parameters 'other', 'routing'",
    ):
        ModelFactory.parse_model_string("openai.gpt-4.1?routing=vertex&other=true")


def test_model_query_rejects_blank_unknown_parameter() -> None:
    with pytest.raises(ModelConfigError, match="Unsupported model query parameter 'unknown'"):
        ModelFactory.parse_model_string("gpt-5?unknown=")


def test_model_preset_query_rejects_blank_values() -> None:
    with pytest.raises(ModelConfigError):
        ModelFactory.parse_model_string("broken", presets={"broken": "gpt-5?temperature="})


def test_model_query_text_verbosity():
    config = ModelFactory.parse_model_string("gpt-5?verbosity=med&reasoning=high")
    assert config.provider == Provider.RESPONSES
    assert config.model_name == "gpt-5"
    assert config.text_verbosity == "medium"


def test_model_query_temperature():
    config = ModelFactory.parse_model_string("gpt-5?temperature=0.35")
    assert config.provider == Provider.RESPONSES
    assert config.model_name == "gpt-5"
    assert config.temperature == 0.35


def test_model_query_max_tokens() -> None:
    config = ModelFactory.parse_model_string("zai/glm-5.2?reasoning=max&max_tokens=48000")

    assert config.provider == Provider.ZAI
    assert config.model_name == "glm-5.2"
    assert config.max_tokens == 48_000


def test_model_query_max_tokens_aliases_preserve_url_order() -> None:
    config = ModelFactory.parse_model_string("zai/glm-5.2?maxTokens=32000&max_tokens=48000")

    assert config.max_tokens == 48_000


@pytest.mark.parametrize("key", ["max_tokens", "maxTokens"])
def test_codexresponses_rejects_max_tokens_query(key: str) -> None:
    with pytest.raises(ModelConfigError, match="does not support max_tokens"):
        ModelFactory.parse_model_string(f"codexresponses.gpt-5.6-sol?{key}=32768")


@pytest.mark.parametrize("value", ["", "0", "-1", "1.5", "many"])
def test_invalid_max_tokens_query(value: str) -> None:
    with pytest.raises(ModelConfigError, match="Invalid max_tokens query value"):
        ModelFactory.parse_model_string(f"zai/glm-5.2?max_tokens={value}")


def test_model_query_temp_alias():
    config = ModelFactory.parse_model_string("gpt-5?temp=0.2")
    assert config.temperature == 0.2


def test_model_query_sampling_parameters():
    config = ModelFactory.parse_model_string(
        "hf.Qwen/Qwen3.5-397B-A17B:novita"
        "?temperature=0.6&top_p=0.95&top_k=20&min_p=0.0"
        "&presence_penalty=0.0&repetition_penalty=1.0"
    )

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "Qwen/Qwen3.5-397B-A17B:novita"
    assert config.temperature == 0.6
    assert config.top_p == 0.95
    assert config.top_k == 20
    assert config.min_p == 0.0
    assert config.presence_penalty == 0.0
    assert config.repetition_penalty == 1.0


def test_alias_sampling_defaults_allow_user_query_overrides() -> None:
    config = ModelFactory.parse_model_string("qwen35?temperature=0.9&top_p=0.7")

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "Qwen/Qwen3.5-397B-A17B:deepinfra"
    assert config.temperature == 0.9
    assert config.top_p == 0.7
    assert config.top_k == 20
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=True)


def test_parse_model_spec_returns_typed_intermediate_representation() -> None:
    parsed = ModelFactory.parse_model_spec("qwen35?temperature=0.9&top_p=0.7")

    assert isinstance(parsed, ParsedModelSpec)
    assert parsed.raw_input == "qwen35?temperature=0.9&top_p=0.7"
    assert parsed.expanded_input == "hf.Qwen/Qwen3.5-397B-A17B:deepinfra"
    assert parsed.provider == Provider.HUGGINGFACE
    assert parsed.model_name == "Qwen/Qwen3.5-397B-A17B:deepinfra"
    assert parsed.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=True)
    assert parsed.query_overrides.temperature == 0.9
    assert parsed.query_overrides.top_p == 0.7
    assert parsed.query_overrides.top_k == 20


def test_parse_model_spec_to_model_config_matches_parse_model_string() -> None:
    parsed = ModelFactory.parse_model_spec("codexplan?transport=ws&reasoning=high&verbosity=low")
    config = ModelFactory.parse_model_string("codexplan?transport=ws&reasoning=high&verbosity=low")

    assert parsed.to_model_config() == config


def test_alias_sampling_defaults_preserve_user_provider_suffix_override() -> None:
    config = ModelFactory.parse_model_string("qwen35:nebius")

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "Qwen/Qwen3.5-397B-A17B:nebius"
    assert config.temperature == 0.6
    assert config.top_p == 0.95
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=True)


def test_qwen36_alias_sets_deepinfra_sampling_defaults() -> None:
    config = ModelFactory.parse_model_string("qwen36")

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "Qwen/Qwen3.6-35B-A3B:deepinfra"
    assert config.temperature == 0.6
    assert config.top_p == 0.95
    assert config.top_k == 20
    assert config.min_p == 0.0
    assert config.presence_penalty == 0.0
    assert config.repetition_penalty == 1.0
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=True)


def test_qwen36instruct_alias_disables_reasoning() -> None:
    config = ModelFactory.parse_model_string("qwen36instruct")

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "Qwen/Qwen3.6-35B-A3B:deepinfra"
    assert config.temperature == 0.7
    assert config.top_p == 0.8
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=False)


def test_kimi25_alias_sets_thinking_sampling_defaults() -> None:
    config = ModelFactory.parse_model_string("kimi25")

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "moonshotai/Kimi-K2.5:novita"
    assert config.temperature == 1.0
    assert config.top_p == 0.95
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=True)


def test_kimi25instant_alias_sets_instant_sampling_defaults() -> None:
    config = ModelFactory.parse_model_string("kimi25instant")

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "moonshotai/Kimi-K2.5:novita"
    assert config.temperature == 0.6
    assert config.top_p == 0.95
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=False)


def test_kimi_alias_matches_current_promoted_kimi_defaults() -> None:
    assert ModelFactory.parse_model_string("kimi") == ModelFactory.parse_model_string(
        "hf.moonshotai/Kimi-K3.1-Pro:together"
    )


def test_kimithink_alias_maps_to_current_kimi_defaults() -> None:
    assert ModelFactory.parse_model_string("kimithink") == ModelFactory.parse_model_string("kimi")


def test_direct_kimi_model_routes_to_huggingface() -> None:
    config = ModelFactory.parse_model_string("moonshotai/kimi-k2")

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "moonshotai/kimi-k2"


def test_qwen38_catalog_entry_resolves_to_huggingface_wire_contract() -> None:
    resolved = ModelFactory.resolve_model_spec("qwen/qwen3.8-27b:featherless-ai")
    info = resolved.build_model_info()

    assert resolved.provider is Provider.HUGGINGFACE
    assert resolved.wire_model_name == "Qwen/Qwen3.8-27B:featherless-ai"
    assert info is not None
    assert info.context_window == 262_144
    assert info.max_output_tokens == 131_072
    assert "video/mp4" in info.tokenizes


def test_kimi26_alias_sets_thinking_sampling_defaults() -> None:
    config = ModelFactory.parse_model_string("kimi26")

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "moonshotai/Kimi-K2.6:deepinfra"
    assert config.temperature == 1.0
    assert config.top_p == 0.95
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=True)


def test_kimi26instant_alias_sets_instant_sampling_defaults() -> None:
    config = ModelFactory.parse_model_string("kimi26instant")

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "moonshotai/Kimi-K2.6:deepinfra"
    assert config.temperature == 0.6
    assert config.top_p == 0.95
    assert config.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=False)


def test_model_query_transport_websocket_alias():
    config = ModelFactory.parse_model_string("codexplan?transport=ws")
    assert config.provider == Provider.CODEX_RESPONSES
    assert config.model_name == "gpt-6.2-astra"
    assert config.transport == "websocket"


@pytest.mark.parametrize(
    ("model", "folding"),
    [("codexplan", False), ("astra", False), ("sol", False), ("astra6", True), ("sol61", True)],
)
def test_codex_aliases_preserve_model_specific_process_poll_folding(
    model: str, folding: bool
) -> None:
    resolved = ModelFactory.resolve_model_spec(model)

    assert resolved.model_params is not None
    assert resolved.model_params.managed_process_poll_folding is folding


@pytest.mark.parametrize("provider", ["responses", "codexresponses"])
@pytest.mark.parametrize(
    "reasoning",
    ["none", "low", "medium", "high", "xhigh", "max"],
)
def test_gpt5_poll_folding_is_independent_of_reasoning_level(
    provider: str,
    reasoning: str,
) -> None:
    resolved = ModelFactory.resolve_model_spec(f"{provider}.gpt-5.6?reasoning={reasoning}")

    assert resolved.model_params is not None
    assert resolved.model_params.managed_process_poll_folding is True


def test_model_query_transport_normalizes_case_and_spacing():
    config = ModelFactory.parse_model_string("codexplan?transport=%20WS%20")
    assert config.transport == "websocket"


def test_model_query_transport_auto():
    config = ModelFactory.parse_model_string("codexplan?transport=auto")
    assert config.transport == "auto"


def test_model_query_transport_sse():
    config = ModelFactory.parse_model_string("codexplan?transport=sse")
    assert config.transport == "sse"


def test_model_query_service_tier():
    config = ModelFactory.parse_model_string("responses.gpt-5-mini?service_tier=fast")
    assert config.provider == Provider.RESPONSES
    assert config.model_name == "gpt-5-mini"
    assert config.service_tier == "fast"


def test_model_query_service_tier_normalizes_case_and_spacing():
    config = ModelFactory.parse_model_string("responses.gpt-5-mini?service_tier=%20FAST%20")
    assert config.service_tier == "fast"


def test_invalid_service_tier_query():
    with pytest.raises(ModelConfigError, match="service_tier query value: 'turbo'"):
        ModelFactory.parse_model_string("responses.gpt-5-mini?service_tier=%20TURBO%20")


def test_google_gemini37_flex_service_tier_query() -> None:
    config = ModelFactory.parse_model_string("google.gemini-3.7-flash?service_tier=flex")

    assert config.provider == Provider.GOOGLE
    assert config.model_name == "gemini-3.7-flash"
    assert config.service_tier == "flex"


def test_google_rejects_fast_service_tier_query() -> None:
    with pytest.raises(ModelConfigError, match="supports only service_tier=flex"):
        ModelFactory.parse_model_string("google.gemini-3.7-flash?service_tier=fast")


def test_google_rejects_flex_for_unsupported_model() -> None:
    with pytest.raises(ModelConfigError, match="does not support service_tier=flex"):
        ModelFactory.parse_model_string("google.gemini-3.5-flash?service_tier=flex")


def test_model_query_streaming_timeout() -> None:
    config = ModelFactory.parse_model_string("responses.gpt-5-mini?streaming_timeout=45.5")

    assert config.streaming_timeout == 45.5
    assert config.streaming_timeout_configured is True


def test_model_query_streaming_timeout_none_disables_enforcement() -> None:
    config = ModelFactory.parse_model_string("responses.gpt-5-mini?streaming_timeout=%20NONE%20")

    assert config.streaming_timeout is None
    assert config.streaming_timeout_configured is True


@pytest.mark.parametrize("value", ["", "0", "-1", "nan", "inf", "true", "soon"])
def test_invalid_streaming_timeout_query(value: str) -> None:
    with pytest.raises(ModelConfigError, match="Invalid streaming_timeout query value"):
        ModelFactory.parse_model_string(f"responses.gpt-5-mini?streaming_timeout={value}")


def test_codexresponses_fast_service_tier_query() -> None:
    config = ModelFactory.parse_model_string("codexresponses.gpt-5.4?service_tier=fast")

    assert config.provider == Provider.CODEX_RESPONSES
    assert config.model_name == "gpt-5.4"
    assert config.service_tier == "fast"


@pytest.mark.parametrize("model_name", ["o3", "unknown-model"])
def test_codexresponses_fast_service_tier_query_requires_model_support(
    model_name: str,
) -> None:
    with pytest.raises(ModelConfigError, match="does not support service_tier=fast"):
        ModelFactory.parse_model_string(f"codexresponses.{model_name}?service_tier=fast")


@pytest.mark.parametrize(
    "model_name", ["gpt-6-astra", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-sol", "gpt-6-luna"]
)
def test_responses_gpt6_flex_service_tier_query(model_name: str) -> None:
    config = ModelFactory.parse_model_string(f"responses.{model_name}?service_tier=flex")

    assert config.provider == Provider.RESPONSES
    assert config.model_name == model_name
    assert config.service_tier == "flex"


@pytest.mark.parametrize(
    ("provider", "model_name"),
    [
        (Provider.RESPONSES, "gpt-6.2-sol"),
        (Provider.RESPONSES, "gpt-6.2-astra"),
        (Provider.RESPONSES, "gpt-6-astra"),
        (Provider.RESPONSES, "gpt-6.1-sol"),
        (Provider.CODEX_RESPONSES, "gpt-6.2-sol"),
    ],
)
def test_gpt6_ultrafast_service_tier_query(provider: Provider, model_name: str) -> None:
    config = ModelFactory.parse_model_string(
        f"{provider.config_name}.{model_name}?service_tier=ultrafast"
    )

    assert config.provider == provider
    assert config.model_name == model_name
    assert config.service_tier == "ultrafast"


@pytest.mark.parametrize(
    ("provider", "model_name"),
    [
        (Provider.RESPONSES, "gpt-6-luna"),
        (Provider.RESPONSES, "custom-gpt-deployment"),
        (Provider.OPENRESPONSES, "custom-gpt-deployment"),
        (Provider.CODEX_RESPONSES, "gpt-6-luna"),
        (Provider.CODEX_RESPONSES, "gpt-6.2-astra"),
        (Provider.CODEX_RESPONSES, "gpt-6-astra"),
        (Provider.CODEX_RESPONSES, "gpt-6.1-sol"),
        (Provider.XAI, "grok-4.7"),
        (Provider.ANTHROPIC, "claude-sonnet-4-5"),
    ],
)
def test_unsupported_ultrafast_service_tier_query_rejected(
    provider: Provider, model_name: str
) -> None:
    with pytest.raises(ModelConfigError, match="does not support service_tier=ultrafast"):
        ModelFactory.parse_model_string(
            f"{provider.config_name}.{model_name}?service_tier=ultrafast"
        )


def test_codexresponses_flex_service_tier_query_rejected() -> None:
    with pytest.raises(ModelConfigError, match="does not support service_tier=flex"):
        ModelFactory.parse_model_string("codexresponses.gpt-5.4?service_tier=flex")


def test_responses_chatgpt_flex_service_tier_query_rejected() -> None:
    with pytest.raises(ModelConfigError, match="gpt-5.3-chat-latest"):
        ModelFactory.parse_model_string("responses.gpt-5.3-chat-latest?service_tier=flex")


def test_chatgpt_alias_flex_service_tier_query_rejected() -> None:
    with pytest.raises(ModelConfigError, match="chat-latest"):
        ModelFactory.parse_model_string("chatgpt?service_tier=flex")


def test_responses_codex_53_flex_service_tier_query_rejected() -> None:
    with pytest.raises(ModelConfigError, match="gpt-5.3-codex"):
        ModelFactory.parse_model_string("responses.gpt-5.3-codex?service_tier=flex")


def test_model_query_web_tool_flags():
    config = ModelFactory.parse_model_string("claude-sonnet-4-6?web_search=on&web_fetch=off")
    assert config.provider == Provider.ANTHROPIC
    assert config.model_name == "claude-sonnet-4-6"
    assert config.web_search is True
    assert config.web_fetch is False


def test_model_query_web_tool_flags_boolean_aliases():
    config = ModelFactory.parse_model_string("sonnet?web_search=yes&web_fetch=disable")
    assert config.provider == Provider.ANTHROPIC
    assert config.model_name == "claude-sonnet-5-5"
    assert config.web_search is True
    assert config.web_fetch is False


def test_model_query_web_search_flag_for_responses_provider():
    config = ModelFactory.parse_model_string("responses.gpt-5-mini?web_search=on")
    assert config.provider == Provider.RESPONSES
    assert config.model_name == "gpt-5-mini"
    assert config.web_search is True


def test_invalid_web_tool_query_values():
    with pytest.raises(ModelConfigError):
        ModelFactory.parse_model_string("claude-sonnet-4-6?web_search=maybe")

    with pytest.raises(ModelConfigError):
        ModelFactory.parse_model_string("claude-sonnet-4-6?web_fetch=maybe")


def test_invalid_transport_query():
    with pytest.raises(ModelConfigError, match="transport query value: 'websock'"):
        ModelFactory.parse_model_string("codexplan?transport=%20WEBSOCK%20")


def test_transport_query_allows_responses_default_model():
    config = ModelFactory.parse_model_string("gpt-5?transport=ws")
    assert config.provider == Provider.RESPONSES
    assert config.model_name == "gpt-5"
    assert config.transport == "websocket"


def test_transport_query_allows_responses_gpt_5_2() -> None:
    config = ModelFactory.parse_model_string("responses.gpt-5.2?transport=ws")
    assert config.provider == Provider.RESPONSES
    assert config.model_name == "gpt-5.2"
    assert config.transport == "websocket"


def test_transport_query_allows_responses_codex_model():
    config = ModelFactory.parse_model_string("responses.gpt-5.3-codex?transport=ws")
    assert config.provider == Provider.RESPONSES
    assert config.model_name == "gpt-5.3-codex"
    assert config.transport == "websocket"


def test_transport_query_rejects_responses_provider_for_codex_spark():
    with pytest.raises(ModelConfigError):
        ModelFactory.parse_model_string("responses.gpt-5.3-codex-spark?transport=ws")


def test_transport_query_allows_codexresponses_provider_for_codex_spark():
    config = ModelFactory.parse_model_string("codexresponses.gpt-5.3-codex-spark?transport=ws")
    assert config.provider == Provider.CODEX_RESPONSES
    assert config.model_name == "gpt-5.3-codex-spark"
    assert config.transport == "websocket"


def test_transport_query_allows_xai_provider_for_grok():
    config = ModelFactory.parse_model_string("xai.grok-4.3?transport=ws")
    assert config.provider == Provider.XAI
    assert config.model_name == "grok-4.3"
    assert config.transport == "websocket"


def test_reasoning_query_allows_xai_grok_43_effort() -> None:
    config = ModelFactory.parse_model_string("xai.grok-4.3?reasoning=high")
    assert config.provider == Provider.XAI
    assert config.model_name == "grok-4.3"
    assert config.reasoning_effort == ReasoningEffortSetting(kind="effort", value="high")


@pytest.mark.parametrize("model", ["xai.grok-4.6", "xai.grok-4.7", "grok47", "grok", "grok4"])
def test_reasoning_query_allows_xai_grok_xhigh_effort(model: str) -> None:
    factory = ModelFactory.create_factory(f"{model}?reasoning=xhigh")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))

    assert isinstance(llm, ResponsesLLM)
    assert llm.provider == Provider.XAI
    assert llm.reasoning_effort == ReasoningEffortSetting(kind="effort", value="xhigh")


def test_x_search_query_allows_xai_grok() -> None:
    config = ModelFactory.parse_model_string("xai.grok-4.3?x_search=enabled")
    assert config.provider == Provider.XAI
    assert config.model_name == "grok-4.3"
    assert config.x_search is True


def test_transport_query_rejects_openai_provider_even_with_responses_model():
    with pytest.raises(ModelConfigError):
        ModelFactory.parse_model_string("openai.gpt-5?transport=ws")


def test_transport_query_composes_with_reasoning_and_verbosity():
    config = ModelFactory.parse_model_string("codexplan?transport=ws&reasoning=high&verbosity=low")
    assert config.transport == "websocket"
    assert config.reasoning_effort == ReasoningEffortSetting(kind="effort", value="high")
    assert config.text_verbosity == "low"


def test_factory_passes_transport_to_responses_llm():
    factory = ModelFactory.create_factory("codexplan?transport=ws")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))
    assert isinstance(llm, ResponsesLLM)
    assert llm._transport == "websocket"


def test_factory_passes_transport_to_responses_llm_for_openai_responses_model() -> None:
    factory = ModelFactory.create_factory("responses.gpt-5?transport=ws")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))
    assert isinstance(llm, ResponsesLLM)
    assert llm.provider == Provider.RESPONSES
    assert llm._transport == "websocket"


def test_factory_builds_xai_responses_llm_by_default() -> None:
    factory = ModelFactory.create_factory("xai.grok-4.3?transport=ws")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))
    assert isinstance(llm, ResponsesLLM)
    assert llm.provider == Provider.XAI
    assert llm._transport == "websocket"


def test_factory_passes_x_search_override_to_xai_responses_llm() -> None:
    from fast_agent.llm.provider.openai.xai_responses import XAIResponsesLLM

    factory = ModelFactory.create_factory("xai.grok-4.3?x_search=on")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))
    assert isinstance(llm, XAIResponsesLLM)
    assert llm.provider == Provider.XAI
    assert llm._x_search_override is True


def test_factory_builds_metaai_responses_llm_by_default() -> None:
    factory = ModelFactory.create_factory("metaai.muse-spark-1.1")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))
    assert isinstance(llm, ResponsesLLM)
    assert llm.provider == Provider.META_AI
    assert llm._transport == "sse"


def test_transport_query_rejects_metaai_provider() -> None:
    with pytest.raises(ModelConfigError):
        ModelFactory.parse_model_string("metaai.muse-spark-1.1?transport=ws")


def test_factory_passes_service_tier_query_to_request_params() -> None:
    factory = ModelFactory.create_factory("responses.gpt-5?service_tier=fast")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))

    assert llm.default_request_params.service_tier == "fast"


def test_factory_passes_google_flex_service_tier_to_native_llm() -> None:
    factory = ModelFactory.create_factory("gemini37?service_tier=flex")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))

    assert isinstance(llm, GoogleNativeLLM)
    assert llm.default_request_params.service_tier == "flex"
    assert llm.get_request_params().streaming_timeout == 900


def test_factory_service_tier_query_does_not_override_explicit_request_params() -> None:
    factory = ModelFactory.create_factory("responses.gpt-5?service_tier=fast")
    llm = factory(
        LlmAgent(AgentConfig(name="Test Agent")),
        request_params=RequestParams(service_tier="flex"),
    )

    assert llm.default_request_params.service_tier == "flex"


def test_factory_service_tier_query_respects_explicit_none_request_params() -> None:
    factory = ModelFactory.create_factory("responses.gpt-5?service_tier=fast")
    llm = factory(
        LlmAgent(AgentConfig(name="Test Agent")),
        request_params=RequestParams(service_tier=None),
    )

    assert llm.default_request_params.service_tier is None


def test_factory_applies_model_streaming_timeout_default() -> None:
    factory = ModelFactory.create_factory("responses.gpt-5?streaming_timeout=45.5")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))

    assert llm.default_request_params.streaming_timeout == 45.5


def test_factory_model_streaming_timeout_none_disables_enforcement() -> None:
    factory = ModelFactory.create_factory("responses.gpt-5?streaming_timeout=none")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))

    assert llm.default_request_params.streaming_timeout is None


@pytest.mark.parametrize("request_timeout", [10.0, None])
def test_factory_request_streaming_timeout_overrides_model_default(
    request_timeout: float | None,
) -> None:
    factory = ModelFactory.create_factory("responses.gpt-5?streaming_timeout=45.5")
    llm = factory(
        LlmAgent(AgentConfig(name="Test Agent")),
        request_params=RequestParams(streaming_timeout=request_timeout),
    )

    assert llm.default_request_params.streaming_timeout == request_timeout


@pytest.mark.parametrize(
    ("timeout_spec", "expected_timeout"),
    [("45", 45.0), ("none", None)],
)
def test_xai_streaming_timeout_query_overrides_high_reasoning_default(
    timeout_spec: str,
    expected_timeout: float | None,
) -> None:
    factory = ModelFactory.create_factory(
        f"xai.grok-4.5?reasoning=high&streaming_timeout={timeout_spec}"
    )
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))

    assert llm.default_request_params.streaming_timeout == expected_timeout


@pytest.mark.parametrize(
    "model",
    [
        "xai/grok-4.5?reasoning=high",
        "xai/grok-4.6?reasoning=high",
        "xai/grok-4.6?reasoning=xhigh",
        "xai/grok-4.7?reasoning=high",
        "xai/grok-4.7?reasoning=xhigh",
        "grok",
    ],
)
def test_xai_high_reasoning_defaults_to_extended_streaming_timeout(model: str) -> None:
    factory = ModelFactory.create_factory(model)
    llm = factory(
        LlmAgent(AgentConfig(name="Test Agent")),
        request_params=RequestParams(use_history=False),
    )

    assert llm.get_request_params().streaming_timeout == 300.0


def test_model_streaming_timeout_query_overrides_preset_default() -> None:
    config = ModelFactory.parse_model_string(
        "timed?streaming_timeout=none",
        presets={"timed": "responses.gpt-5?streaming_timeout=45.5"},
    )

    assert config.streaming_timeout is None
    assert config.streaming_timeout_configured is True


def test_factory_codexresponses_explicit_flex_request_params_rejected() -> None:
    factory = ModelFactory.create_factory("codexresponses.gpt-5.4")

    with pytest.raises(ModelConfigError, match="does not support service tier 'flex'"):
        factory(
            LlmAgent(AgentConfig(name="Test Agent")),
            request_params=RequestParams(service_tier="flex"),
        )


def test_codexresponses_route_omits_max_output_capability_and_default() -> None:
    codex_resolved = ModelFactory.resolve_model_spec("codexresponses.gpt-5.6-sol")
    responses_resolved = ModelFactory.resolve_model_spec("responses.gpt-5.6-sol")

    assert codex_resolved.max_output_tokens is None
    assert responses_resolved.max_output_tokens == 128_000

    llm = ModelFactory.create_factory("codexresponses.gpt-5.6-sol")(
        LlmAgent(AgentConfig(name="Test Agent"))
    )

    assert llm.default_request_params.max_tokens is None
    assert llm.model_info is not None
    assert llm.model_info.max_output_tokens is None


def test_factory_codexresponses_explicit_max_tokens_rejected() -> None:
    factory = ModelFactory.create_factory("codexresponses.gpt-5.6-sol")

    with pytest.raises(ModelConfigError, match="does not support max_tokens"):
        factory(
            LlmAgent(AgentConfig(name="Test Agent")),
            request_params=RequestParams(max_tokens=32_768),
        )


def test_factory_passes_web_tool_overrides_to_anthropic_llm():
    factory = ModelFactory.create_factory("claude-sonnet-4-6?web_search=on&web_fetch=off")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))
    assert isinstance(llm, AnthropicLLM)
    assert llm._web_search_override is True
    assert llm._web_fetch_override is False


def test_factory_passes_web_search_override_to_anthropic_vertex_llm():
    factory = ModelFactory.create_factory("anthropic-vertex.claude-sonnet-4-6?web_search=on")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))

    assert isinstance(llm, AnthropicVertexLLM)
    assert llm._web_search_override is True


def test_factory_passes_web_search_override_to_responses_llm():
    factory = ModelFactory.create_factory("responses.gpt-5-mini?web_search=on")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))
    assert isinstance(llm, ResponsesLLM)
    assert llm._web_search_override is True


def test_factory_passes_web_search_override_to_codex_responses_llm():
    factory = ModelFactory.create_factory("codexplan?web_search=on")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))
    assert isinstance(llm, ResponsesLLM)
    assert llm.provider == Provider.CODEX_RESPONSES
    assert llm._web_search_override is True


def test_invalid_inputs():
    """Test handling of invalid inputs"""
    invalid_cases = [
        "unknown-model",  # Unknown simple model
        "invalid.gpt-4",  # Invalid provider
    ]

    for invalid_str in invalid_cases:
        with pytest.raises(ModelConfigError):
            ModelFactory.parse_model_string(invalid_str)


def test_invalid_structured_query():
    with pytest.raises(ModelConfigError):
        ModelFactory.parse_model_string("claude-sonnet-4-5?structured=maybe")


def test_invalid_instant_query():
    with pytest.raises(ModelConfigError):
        ModelFactory.parse_model_string("hf.zai-org/GLM-4.7?instant=on")


def test_invalid_verbosity_query():
    with pytest.raises(ModelConfigError):
        ModelFactory.parse_model_string("gpt-5?verbosity=verbose")


def test_invalid_temperature_query():
    with pytest.raises(ModelConfigError):
        ModelFactory.parse_model_string("gpt-5?temperature=hot")


def test_invalid_blank_model_query_values() -> None:
    for model_string in ("gpt-5?reasoning=", "gpt-5?temperature="):
        with pytest.raises(ModelConfigError):
            ModelFactory.parse_model_string(model_string)


def test_llm_class_creation():
    """Test creation of LLM classes"""
    cases = [
        ("gpt-4.1", OpenAILLM),
        ("claude-haiku-4-5", AnthropicLLM),
        ("openai.gpt-4.1", OpenAILLM),
    ]

    for model_str, expected_class in cases:
        factory = ModelFactory.create_factory(model_str)
        # Check that we get a callable factory function
        assert callable(factory)

        # Instantiate with minimal params to check it creates the correct class
        # Note: You may need to adjust params based on what the factory requires
        instance = factory(LlmAgent(AgentConfig(name="Test Agent")))
        assert isinstance(instance, expected_class)


def test_allows_generic_model():
    """Test that generic model names are allowed"""
    generic_model = "generic.llama3.2:latest"
    factory = ModelFactory.create_factory(generic_model)
    instance = factory(LlmAgent(AgentConfig(name="test")))
    assert isinstance(instance, GenericLLM)
    assert instance._base_url() == "http://localhost:11434/v1"


def test_huggingface_alias_without_provider():
    """Test HuggingFace alias without explicit provider"""
    config = ModelFactory.parse_model_string("kimi", presets=TEST_ALIASES)
    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "moonshotai/Kimi-K2-Instruct-0905"


def test_glimmer_alias_uses_together_with_recommended_sampling() -> None:
    config = ModelFactory.parse_model_string("glimmer")

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "meta-models/Muse-Glimmer-30B:together"
    assert config.temperature == 1.0
    assert config.top_p == 0.95
    assert config.top_k == 64


@pytest.mark.parametrize(
    ("alias", "model_name"),
    (
        ("inkling", "thinkingmachines/Inkling-2-Small:deepinfra"),
        ("Inkling 2 Small (together)", "thinkingmachines/Inkling-2-Small:together"),
    ),
)
def test_inkling_aliases_pin_backend_without_sampling_defaults(alias: str, model_name: str) -> None:
    config = ModelFactory.parse_model_string(alias)

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == model_name
    assert config.temperature is None


def test_builtin_glm_alias_uses_glm_53_default() -> None:
    config = ModelFactory.parse_model_string("glm")
    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "zai-org/GLM-5.3:together"


def test_zaiglm_alias_uses_native_zai_provider() -> None:
    config = ModelFactory.parse_model_string("zaiglm")

    assert config.provider == Provider.ZAI
    assert config.model_name == "glm-5.3"


def test_opus_alias_resolves_to_current_catalog_model():
    opus_entry = next(
        entry
        for entry in ModelSelectionCatalog.CATALOG_ENTRIES_BY_PROVIDER[Provider.ANTHROPIC]
        if entry.alias == "opus" and entry.current
    )
    config = ModelFactory.parse_model_string("opus")
    assert config.provider == Provider.ANTHROPIC
    assert config.model_name == opus_entry.model


def test_claude_alias_resolves_to_current_sonnet():
    config = ModelFactory.parse_model_string("claude")
    assert config.provider == Provider.ANTHROPIC
    assert config.model_name == "claude-sonnet-5-5"


@pytest.mark.parametrize("alias", ["gemini", "gemini38", "gemini38flash", "gemini3.8flash"])
def test_gemini38_flash_aliases_resolve_to_current_google_flash(alias: str) -> None:
    config = ModelFactory.parse_model_string(alias)

    assert config.provider == Provider.GOOGLE
    assert config.model_name == "gemini-3.8-flash"


@pytest.mark.parametrize(
    "alias",
    ["deepseek", "deepseek-v41", "DeepSeek-V4.1-Flash", "deepseekvision", "DeepSeek V4.1 Flash"],
)
def test_deepseek_alias_resolves_to_deepseek_responses_model(alias: str) -> None:
    config = ModelFactory.parse_model_string(alias)
    assert config.provider == Provider.DEEPSEEK
    assert config.model_name == "deepseek-flash"


@pytest.mark.parametrize(
    "model",
    ["deepseek-flash", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp", "deepseek-v4-pro"],
)
def test_deepseek_responses_model_resolves_to_official_provider(model: str) -> None:
    config = ModelFactory.parse_model_string(model)

    assert config.provider == Provider.DEEPSEEK
    assert config.model_name == model


@pytest.mark.parametrize(
    "legacy_model",
    (
        "deepseek4",
        "deepseek4pro",
        "deepseekv4pro",
        "deepseek-direct",
        "deepseek4flash",
        "deepseek4pro-direct",
        "deepseek-reasoner",
        "deepseek-chat",
    ),
)
def test_legacy_native_deepseek_models_are_rejected(legacy_model: str):
    with pytest.raises(ModelConfigError, match="Unknown model or provider"):
        ModelFactory.parse_model_string(legacy_model)


def test_deepseek_hf_alias_resolves_to_fireworks_1017() -> None:
    resolved = ModelFactory.resolve_model_spec("deepseek-hf")

    assert resolved.provider == Provider.HUGGINGFACE
    assert resolved.wire_model_name == "deepseek-ai/DeepSeek-V4.1-Flash-1017:fireworks-ai"
    assert resolved.max_output_tokens == 393_216
    assert resolved.context_window == 1_048_576
    assert resolved.resolve_ptc_enabled() is False


def test_hf_routed_gpt_oss_alias_resolves_model_metadata():
    resolved = ModelFactory.resolve_model_spec("gpt-oss")

    assert resolved.provider == Provider.HUGGINGFACE
    assert resolved.wire_model_name == "openai/gpt-oss-120b:cerebras"
    assert resolved.max_output_tokens == 32766


def test_gemma4_model_id_resolves_to_hf_vision_model_without_alias():
    resolved = ModelFactory.resolve_model_spec("hf.google/gemma-4-31B-it")

    assert resolved.provider == Provider.HUGGINGFACE
    assert resolved.wire_model_name == "google/gemma-4-31B-it"
    assert resolved.context_window == 131_000
    assert resolved.max_output_tokens == 40_000


def test_query_backed_catalog_alias_applies_runtime_defaults() -> None:
    config = ModelFactory.parse_model_string("gpt-5.5")

    assert config.provider == Provider.RESPONSES
    assert config.model_name == "gpt-5.5"
    assert config.reasoning_effort == ReasoningEffortSetting(kind="effort", value="medium")


@pytest.mark.parametrize(
    ("model", "expected_model_name"),
    [
        ("glm", "zai-org/GLM-4.6:cerebras"),
        ("glm:groq", "zai-org/GLM-4.6:groq"),
        ("kimi:groq", "moonshotai/Kimi-K2-Instruct-0905:groq"),
        ("qwen35:nebius", "Qwen/Qwen3.5-397B-A17B:nebius"),
    ],
)
def test_huggingface_alias_provider_routing_contracts(model: str, expected_model_name: str) -> None:
    """Test HuggingFace alias/provider suffix behavior with stable test aliases."""
    config = ModelFactory.parse_model_string(model, presets=TEST_ALIASES)
    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == expected_model_name


@pytest.mark.parametrize(
    ("model", "expected_info"),
    [
        ("glm", {"model": "zai-org/GLM-4.6", "provider": "cerebras"}),
        ("minimax", {"model": "MiniMaxAI/MiniMax-M2", "provider": "auto-routing"}),
        ("glm:groq", {"model": "zai-org/GLM-4.6", "provider": "groq"}),
    ],
)
def test_huggingface_display_info_reflects_effective_routing(
    model: str, expected_info: dict[str, str]
) -> None:
    factory = ModelFactory.create_factory(model, presets=TEST_ALIASES)
    llm = factory(LlmAgent(AgentConfig(name="test")))

    assert isinstance(llm, HuggingFaceLLM)
    assert llm.get_hf_display_info() == expected_info


# --- Long context (context=1m) tests ---


def test_model_query_context_1m():
    """Test parsing context=1m for a supported Anthropic model."""
    config = ModelFactory.parse_model_string("claude-sonnet-4-5?context=1m")
    assert config.provider == Provider.ANTHROPIC
    assert config.model_name == "claude-sonnet-4-5"
    assert config.long_context is True


def test_model_query_context_1m_with_reasoning():
    """Test context=1m composes with other query parameters."""
    config = ModelFactory.parse_model_string("claude-sonnet-4-5?context=1m&reasoning=4096")
    assert config.long_context is True
    assert config.reasoning_effort == ReasoningEffortSetting(kind="budget", value=4096)


def test_model_query_context_1m_case_insensitive():
    """The context value should be case-insensitive."""
    config = ModelFactory.parse_model_string("claude-sonnet-4-0?context=1M")
    assert config.long_context is True


def test_model_query_context_invalid_value():
    """Only '1m' is accepted; anything else raises."""
    with pytest.raises(ModelConfigError, match="context query value: '2m'"):
        ModelFactory.parse_model_string("claude-opus-4-6?context=%202M%20")


def test_model_query_context_empty_is_rejected():
    """An explicit context= value is invalid unless it names a supported context."""
    with pytest.raises(ModelConfigError):
        ModelFactory.parse_model_string("claude-opus-4-6?context=")


def test_model_query_context_absent_means_false():
    """Without context=, long_context defaults to False."""
    config = ModelFactory.parse_model_string("claude-opus-4-6")
    assert config.long_context is False


def test_model_query_context_non_anthropic_parses():
    """Parsing context=1m succeeds even for non-Anthropic models.

    Provider-level validation happens later, not at parse time.
    """
    config = ModelFactory.parse_model_string("gpt-5?context=1m")
    assert config.long_context is True
    assert config.provider == Provider.RESPONSES


def test_model_query_task_budget_parses() -> None:
    config = ModelFactory.parse_model_string("claude-opus-4-7?task_budget=128k")
    assert config.provider == Provider.ANTHROPIC
    assert config.model_name == "claude-opus-4-7"
    assert config.task_budget_tokens == 128_000
    assert config.task_budget_configured is True


def test_model_query_task_budget_off_clears_default() -> None:
    config = ModelFactory.parse_model_string("claude-opus-4-7?task_budget=off")
    assert config.task_budget_tokens is None
    assert config.task_budget_configured is True


def test_model_query_task_budget_aliases_preserve_url_order() -> None:
    config = ModelFactory.parse_model_string("claude-opus-4-7?taskBudget=128k&task_budget=off")

    assert config.task_budget_tokens is None
    assert config.task_budget_configured is True


def test_model_query_alias_families_parse() -> None:
    config = ModelFactory.parse_model_string(
        "gpt-5?structured_tool_policy=defer&web_search=on&x_search=off"
        "&web_fetch=on&taskBudget=20k&temp=0.2&topP=0.9&topK=40"
        "&minP=0.1&presencePenalty=0.3&repetitionPenalty=1.1"
    )

    assert config.structured_tool_policy == "defer"
    assert config.web_search is True
    assert config.x_search is False
    assert config.web_fetch is True
    assert config.task_budget_tokens == 20_000
    assert config.task_budget_configured is True
    assert config.temperature == 0.2
    assert config.top_p == 0.9
    assert config.top_k == 40
    assert config.min_p == 0.1
    assert config.presence_penalty == 0.3
    assert config.repetition_penalty == 1.1


def test_model_query_task_budget_rejects_values_below_minimum() -> None:
    with pytest.raises(ModelConfigError, match="Invalid task_budget query value"):
        ModelFactory.parse_model_string("claude-opus-4-7?task_budget=10k")


# --- Long context: LLM instantiation tests ---


def test_anthropic_long_context_creates_llm_with_override():
    """Test that creating an Anthropic LLM with long_context sets the override."""
    factory = ModelFactory.create_factory("claude-sonnet-4-5?context=1m")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)
    assert isinstance(llm, AnthropicLLM)
    assert llm._long_context is True
    assert llm._context_window_override == 1_000_000
    assert llm._usage_accumulator.context_window_size == 1_000_000
    # model_info should reflect the override
    info = llm.model_info
    assert info is not None
    assert info.context_window == 1_000_000


def test_anthropic_long_context_default_is_200k():
    """Without context=1m, context window should be 200K."""
    factory = ModelFactory.create_factory("claude-sonnet-4-5")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)
    assert isinstance(llm, AnthropicLLM)
    assert llm._long_context is False
    info = llm.model_info
    assert info is not None
    assert info.context_window == 200_000


def test_anthropic_46_context_query_is_a_noop():
    """Claude 4.6 models already default to 1M context."""
    factory = ModelFactory.create_factory("claude-opus-4-6?context=1m")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)
    assert isinstance(llm, AnthropicLLM)
    assert llm._long_context is False
    assert llm._context_window_override is None
    info = llm.model_info
    assert info is not None
    assert info.context_window == 1_000_000


def test_factory_passes_temperature_query_to_request_params():
    factory = ModelFactory.create_factory("gpt-5?temperature=0.42")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)
    assert llm.default_request_params.temperature == 0.42


def test_factory_passes_max_tokens_query_to_request_params() -> None:
    factory = ModelFactory.create_factory("zai/glm-5.2?reasoning=max&max_tokens=48000")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)

    assert llm.default_request_params.max_tokens == 48_000


def test_factory_max_tokens_query_overrides_explicit_request_params() -> None:
    factory = ModelFactory.create_factory("zai/glm-5.2?reasoning=max&max_tokens=48000")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent, request_params=RequestParams(max_tokens=16_000))

    assert llm.default_request_params.max_tokens == 48_000


def test_model_sampling_query_aliases_preserve_url_order() -> None:
    config = ModelFactory.parse_model_string("gpt-5?topP=0.95&top_p=0.25")

    assert config.top_p == 0.25


def test_factory_passes_sampling_query_to_request_params() -> None:
    factory = ModelFactory.create_factory("qwen35")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)

    assert llm.default_request_params.model == "Qwen/Qwen3.5-397B-A17B"
    assert llm.default_request_params.temperature == 0.6
    assert llm.default_request_params.top_p == 0.95
    assert llm.default_request_params.top_k == 20
    assert llm.default_request_params.min_p == 0.0
    assert llm.default_request_params.presence_penalty == 0.0
    assert llm.default_request_params.repetition_penalty == 1.0
    assert llm.reasoning_effort == ReasoningEffortSetting(kind="toggle", value=True)


def test_factory_sampling_query_overrides_explicit_request_params() -> None:
    factory = ModelFactory.create_factory("qwen35")
    agent = LlmAgent(AgentConfig(name="test"))
    request_params = RequestParams(temperature=0.2, top_p=None, top_k=7)
    llm = factory(agent, request_params=request_params)

    assert llm.default_request_params.temperature == 0.6
    assert llm.default_request_params.top_p == 0.95
    assert llm.default_request_params.top_k == 20
    assert llm.default_request_params.min_p == 0.0
    assert llm.default_request_params.presence_penalty == 0.0
    assert llm.default_request_params.repetition_penalty == 1.0


def test_hf_sampling_overrides_route_non_openai_fields_to_extra_body() -> None:
    factory = ModelFactory.create_factory("qwen35")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)

    assert isinstance(llm, HuggingFaceLLM)

    args = llm._prepare_api_request(
        [{"role": "user", "content": "hi"}],
        None,
        llm.default_request_params,
    )

    assert args["temperature"] == 0.6
    assert args["top_p"] == 0.95
    assert args["presence_penalty"] == 0.0
    assert "top_k" not in args
    assert "min_p" not in args
    assert "repetition_penalty" not in args

    extra_body = args.get("extra_body")
    assert isinstance(extra_body, dict)
    assert extra_body["top_k"] == 20
    assert extra_body["min_p"] == 0.0
    assert extra_body["repetition_penalty"] == 1.0
    assert "chat_template_kwargs" not in extra_body


@pytest.mark.parametrize("field", ("reasoning_api", "reasoning_field"))
def test_reasoning_field_names_are_not_model_query_parameters(field: str) -> None:
    with pytest.raises(ModelConfigError, match=f"Unsupported model query parameter '{field}'"):
        ModelFactory.parse_model_string(
            f"hf.deepseek-ai/DeepSeek-V4-Flash-0731?reasoning=max&{field}=reasoning_effort"
        )


def test_hf_omits_empty_tools_for_router_compatibility() -> None:
    factory = ModelFactory.create_factory("qwen36")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)

    assert isinstance(llm, HuggingFaceLLM)

    args = llm._prepare_api_request(
        [{"role": "user", "content": "hi"}],
        [],
        llm.default_request_params,
    )

    assert "tools" not in args
    assert "tool_choice" not in args


def test_hf_qwen36_instruct_alias_disables_thinking_via_reasoning_effort() -> None:
    factory = ModelFactory.create_factory("qwen36instruct")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)

    assert isinstance(llm, HuggingFaceLLM)

    args = llm._prepare_api_request(
        [{"role": "user", "content": "hi"}],
        None,
        llm.default_request_params,
    )

    extra_body = args.get("extra_body")
    assert isinstance(extra_body, dict)
    assert args["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in extra_body


def test_hf_qwen35_instruct_alias_disables_thinking_via_reasoning_effort() -> None:
    factory = ModelFactory.create_factory("qwen35instruct")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)

    assert isinstance(llm, HuggingFaceLLM)

    args = llm._prepare_api_request(
        [{"role": "user", "content": "hi"}],
        None,
        llm.default_request_params,
    )

    extra_body = args.get("extra_body")
    assert isinstance(extra_body, dict)
    assert args["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in extra_body


def test_hf_kimi25_alias_does_not_emit_thinking_override_for_thinking_mode() -> None:
    factory = ModelFactory.create_factory("kimi25")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)

    assert isinstance(llm, HuggingFaceLLM)

    args = llm._prepare_api_request(
        [{"role": "user", "content": "hi"}],
        None,
        llm.default_request_params,
    )

    assert args["temperature"] == 1.0
    assert args["top_p"] == 0.95

    extra_body = args.get("extra_body")
    if isinstance(extra_body, dict):
        assert "thinking" not in extra_body
    else:
        assert extra_body is None


def test_hf_kimi25instant_alias_disables_thinking_via_reasoning_effort() -> None:
    factory = ModelFactory.create_factory("kimi25instant")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)

    assert isinstance(llm, HuggingFaceLLM)

    args = llm._prepare_api_request(
        [{"role": "user", "content": "hi"}],
        None,
        llm.default_request_params,
    )

    assert args["temperature"] == 0.6
    assert args["top_p"] == 0.95

    assert args["reasoning_effort"] == "none"
    assert "extra_body" not in args


def test_hf_kimi26_alias_does_not_emit_thinking_override_for_thinking_mode() -> None:
    factory = ModelFactory.create_factory("kimi26")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)

    assert isinstance(llm, HuggingFaceLLM)

    args = llm._prepare_api_request(
        [{"role": "user", "content": "hi"}],
        None,
        llm.default_request_params,
    )

    assert args["temperature"] == 1.0
    assert args["top_p"] == 0.95

    extra_body = args.get("extra_body")
    if isinstance(extra_body, dict):
        assert "chat_template_kwargs" not in extra_body
    else:
        assert extra_body is None


def test_hf_kimi26instant_alias_disables_thinking_via_reasoning_effort() -> None:
    factory = ModelFactory.create_factory("kimi26instant")
    agent = LlmAgent(AgentConfig(name="test"))
    llm = factory(agent)

    assert isinstance(llm, HuggingFaceLLM)

    args = llm._prepare_api_request(
        [{"role": "user", "content": "hi"}],
        None,
        llm.default_request_params,
    )

    assert args["temperature"] == 0.6
    assert args["top_p"] == 0.95

    assert args["reasoning_effort"] == "none"
    assert "extra_body" not in args


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("long_context=true", True),
        ("long_context=false", False),
        ("long_context=%20TRUE%20&reasoning=high", True),
        ("long_context=true&long_context=false", False),
        ("long_context=false&long_context=true", True),
        ("context=1M", True),
    ],
)
def test_astra_long_context_query(query: str, expected: bool) -> None:
    config = ModelFactory.parse_model_string(f"astra?{query}")
    assert config.long_context is expected
    assert config.provider == Provider.CODEX_RESPONSES
    assert config.model_name == "gpt-6.2-astra"


@pytest.mark.parametrize("value", ["", "maybe", "2", "1m", "null"])
def test_long_context_rejects_invalid_boolean(value: str) -> None:
    with pytest.raises(ModelConfigError, match="Invalid long_context query value"):
        ModelFactory.parse_model_string(f"astra?long_context={value}")


@pytest.mark.parametrize(
    "query",
    [
        "context=1m&long_context=true",
        "long_context=false&context=1m",
        "long_context=true&context=1m",
    ],
)
def test_long_context_rejects_competing_settings(query: str) -> None:
    with pytest.raises(ModelConfigError, match="Multiple long context settings"):
        ModelFactory.parse_model_string(f"astra?{query}")


@pytest.mark.parametrize("default", ["context=1m", "long_context=true"])
def test_long_context_false_overrides_preset(default: str) -> None:
    presets = {"long": f"gpt-6-astra?{default}"}
    assert ModelFactory.parse_model_string("long", presets=presets).long_context is True
    assert (
        ModelFactory.parse_model_string("long?long_context=false", presets=presets).long_context
        is False
    )


# Codex Responses defaults Astra, GPT-6.1 Sol and Luna to high effort (aliases and bare
# model names); other routes keep medium.
@pytest.mark.parametrize(
    ("model", "default"),
    [
        ("astra", "high"),
        ("sol", "high"),
        ("terra", "high"),
        ("codexresponses.gpt-6.1-terra", "high"),
        ("responses.gpt-6.1-terra", "medium"),
        ("luna", "high"),
        ("codexresponses.gpt-6.2-astra", "high"),
        ("codexresponses.gpt-6.2-sol", "high"),
        ("responses.gpt-6.2-astra", "medium"),
        ("responses.gpt-6.2-sol", "medium"),
        ("codexresponses.gpt-6-astra", "high"),
        ("codexresponses.gpt-6.1-sol", "high"),
        ("codexresponses.gpt-6-luna", "high"),
        ("responses.gpt-6-astra", "medium"),
        ("responses.gpt-6.1-sol", "medium"),
    ],
)
@pytest.mark.parametrize("override", [None, "low"])
def test_gpt6_reasoning_default_by_route_and_override(
    model: str, default: str, override: str | None
) -> None:
    query = f"?reasoning={override}" if override else ""
    agent = LlmAgent(AgentConfig(name="test"), context=Context(config=Settings()))
    llm = ModelFactory.create_factory(f"{model}{query}")(agent, context=agent.context)

    assert isinstance(llm, ResponsesLLM)
    assert llm._resolve_reasoning_effort() == (override or default)
    assert llm.get_request_params().streaming_timeout == (
        300.0 if (override or default) == "high" else 150.0
    )
    # The request effort matches what /model reports as the default.
    if override is None:
        assert llm.reasoning_effort_spec is not None
        assert llm.reasoning_effort_spec.default is not None
        assert llm.reasoning_effort_spec.default.value == default


@pytest.mark.parametrize(
    "provider", [Provider.RESPONSES, Provider.CODEX_RESPONSES, Provider.COPILOT]
)
@pytest.mark.parametrize("effort", ["none", "low", "medium", "high", "xhigh", "max"])
def test_terra_routes_build_responses_requests(provider: Provider, effort: str) -> None:
    from fast_agent.llm.provider.copilot.responses import CopilotResponsesLLM
    from fast_agent.llm.provider.openai.codex_responses import CodexResponsesLLM

    model = f"{provider.value}.gpt-6.1-terra?reasoning={effort}"
    agent = LlmAgent(AgentConfig(name="test"), context=Context(config=Settings()))
    llm = ModelFactory.create_factory(model)(agent, context=agent.context)
    expected_class = {
        Provider.RESPONSES: ResponsesLLM,
        Provider.CODEX_RESPONSES: CodexResponsesLLM,
        Provider.COPILOT: CopilotResponsesLLM,
    }[provider]
    assert type(llm) is expected_class
    assert isinstance(llm, ResponsesLLM)
    assert llm.model_name == "gpt-6.1-terra"
    if isinstance(llm, CopilotResponsesLLM):
        from fast_agent.llm.provider.copilot.broker import CopilotEndpoint

        llm._copilot_endpoint.set(
            CopilotEndpoint(
                model_id=llm.model_name,
                wire_api="responses",
                transport="websocket",
                base_url="https://copilot.example",
                headers={},
            )
        )
    args = llm._build_response_args(
        [], RequestParams(model=llm.model_name, system_prompt="instructions"), None
    )
    assert args["model"] == "gpt-6.1-terra"
    assert args["reasoning"]["effort"] == effort
    assert llm.resolved_model.provider == provider
    assert any(
        ModelFactory.resolve_model_spec(entry.model).wire_model_name == "gpt-6.1-terra"
        for entry in ModelSelectionCatalog.list_current_entries(provider)
    )


@pytest.mark.parametrize("model", ["sol6", "responses.gpt-6-luna"])
@pytest.mark.parametrize(("query", "expected"), [("", "medium"), ("?reasoning=none", "none")])
def test_gpt_6_sol_luna_reasoning_default_and_none(model: str, query: str, expected: str) -> None:
    llm = ModelFactory.create_factory(f"{model}{query}")(LlmAgent(AgentConfig(name="test")))

    assert isinstance(llm, ResponsesLLM)
    assert llm._resolve_reasoning_effort() == expected


@pytest.mark.parametrize(
    ("model", "window", "base"),
    [
        # Sol/Luna share Astra's contract (asserted in test_model_database).
        ("astra", 872_000, 272_000),
        ("gpt-6.2-astra", 1_050_000, 272_000),
        ("astra6", 872_000, 272_000),
        ("gpt-6-astra", 1_050_000, 272_000),
        # Codex serves GPT-6.1 Sol with a 500k base window; other routes keep 272k.
        ("sol", 872_000, 500_000),
        ("gpt-6.2-sol", 1_050_000, 272_000),
        ("sol61", 872_000, 500_000),
        ("gpt-6.1-sol", 1_050_000, 272_000),
        ("terra", 872_000, 272_000),
        ("gpt-6.1-terra", 1_050_000, 272_000),
    ],
)
@pytest.mark.parametrize("query", ["", "?long_context=false", "?long_context=true", "?context=1m"])
def test_astra_long_context_real_llm(model: str, window: int, base: int, query: str) -> None:
    from fast_agent.commands.model_details import _iter_model_identity_lines
    from fast_agent.llm.provider.openai.codex_responses import CodexResponsesLLM

    llm = ModelFactory.create_factory(f"{model}{query}")(LlmAgent(AgentConfig(name="test")))
    assert isinstance(llm, ResponsesLLM if model.startswith("gpt-") else CodexResponsesLLM)
    enabled = query in {"?long_context=true", "?context=1m"}
    expected = window if enabled else base
    assert llm._context_window_override == (window if enabled else None)
    assert llm._usage_accumulator.context_window_size == expected
    assert llm.model_info is not None
    assert llm.model_info.context_window == expected
    assert llm.resolved_model.context_window == expected
    resolved_info = llm.resolved_model.build_model_info()
    assert resolved_info is not None
    assert resolved_info.context_window == expected
    assert ("Context window", str(expected), False) in _iter_model_identity_lines(llm)


@pytest.mark.parametrize(
    ("alias", "explicit"),
    [
        ("gpt62astra", "responses.gpt-6.2-astra?reasoning=medium"),
        ("gpt62sol", "responses.gpt-6.2-sol?reasoning=medium"),
        ("astra", "codexresponses.gpt-6.2-astra?reasoning=high"),
        ("sol", "codexresponses.gpt-6.2-sol?reasoning=high"),
        ("codexplan", "codexresponses.gpt-6.2-astra?reasoning=high"),
        ("astra6", "codexresponses.gpt-6-astra?reasoning=high"),
        ("sol61", "codexresponses.gpt-6.1-sol?reasoning=high"),
        ("gpt6astra", "responses.gpt-6-astra?reasoning=medium"),
        ("gpt61sol", "responses.gpt-6.1-sol?reasoning=medium"),
    ],
)
def test_gpt_62_and_predecessor_alias_resolution(alias: str, explicit: str) -> None:
    assert ModelFactory.parse_model_string(alias) == ModelFactory.parse_model_string(explicit)


@pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol"])
@pytest.mark.parametrize(
    ("provider", "default"), [("responses", "medium"), ("codexresponses", "high")]
)
@pytest.mark.parametrize(
    "effort", ["none", "off", "minimal", "low", "medium", "high", "xhigh", "max"]
)
def test_gpt_62_requests_use_supported_reasoning(
    model: str, provider: str, default: str, effort: str
) -> None:
    agent = LlmAgent(AgentConfig(name="test"), context=Context(config=Settings()))
    llm = ModelFactory.create_factory(f"{provider}.{model}?reasoning={effort}")(
        agent, context=agent.context
    )

    assert isinstance(llm, ResponsesLLM)
    args = llm._build_response_args(
        [], RequestParams(model=llm.model_name, system_prompt="instructions"), None
    )
    expected = default if effort in {"none", "off"} else "low" if effort == "minimal" else effort
    assert args["model"] == model
    assert args["reasoning"]["effort"] == expected


@pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol"])
@pytest.mark.parametrize("provider", ["responses", "codexresponses"])
def test_gpt_62_rejects_delegation_only_ultra_effort(model: str, provider: str) -> None:
    with pytest.raises(ModelConfigError, match="Invalid reasoning query value"):
        ModelFactory.parse_model_string(f"{provider}.{model}?reasoning=ultra")


def test_long_context_preserves_explicit_context_window_override() -> None:
    resolved = ModelFactory.resolve_model_spec("astra?long_context=true")

    info = resolved.build_model_info(context_window_override=8192)

    assert info is not None
    assert info.context_window == 8192


@pytest.mark.parametrize(
    ("model", "lite"),
    [
        ("sol", False),
        ("sol?lite=on", True),
        ("luna?lite=off", False),
        ("astra?lite=true", True),
        ("codexresponses.gpt-5.6-luna?lite=on", True),
        ("codexresponses.gpt-5.5?lite=off", False),
    ],
)
def test_codex_responses_lite_is_opt_in_from_model_string(model: str, lite: bool) -> None:
    from fast_agent.llm.provider.openai.codex_responses import CodexResponsesLLM

    llm = ModelFactory.create_factory(model)(LlmAgent(AgentConfig(name="test")))
    assert isinstance(llm, CodexResponsesLLM)
    args = llm._build_response_args(
        [], RequestParams(model=llm.model_name, system_prompt="instructions"), None
    )

    assert args["parallel_tool_calls"] is not lite
    # The system prompt is sent once: top-level, or as a developer message (Lite, GPT-6.2).
    developer = [item for item in args["input"] if item.get("role") == "developer"]
    assert ("instructions" in args) is not bool(developer)
    assert bool(developer) or not lite
    assert llm.standalone_web_search_enabled() is False  # web search is off by default
    from fast_agent.commands.model_details import _iter_model_identity_lines

    assert ("Responses Lite", "on", False) in _iter_model_identity_lines(llm) or not lite


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ("codexresponses.gpt-5.5?lite=on", "does not support Codex Responses Lite"),
        ("gpt-6-sol?lite=on", "supported only with provider 'codexresponses'"),
    ],
)
def test_codex_responses_lite_rejects_unsupported_models_and_providers(
    model: str, message: str
) -> None:
    with pytest.raises(ModelConfigError, match=message):
        ModelFactory.create_factory(model)


@pytest.mark.parametrize("model", ["openai.gpt-6-astra", "responses.gpt-5"])
def test_long_context_does_not_enable_unsupported_models_or_routes(model: str) -> None:
    from fast_agent.commands.model_details import _iter_model_identity_lines

    llm = ModelFactory.create_factory(f"{model}?long_context=true")(
        LlmAgent(AgentConfig(name="test"))
    )
    assert isinstance(llm, OpenAILLM | ResponsesLLM)
    assert llm._context_window_override is None
    assert llm.model_info is not None
    assert llm._usage_accumulator.context_window_size == llm.model_info.context_window
    assert llm.resolved_model.context_window == llm.model_info.context_window
    assert (
        "Context window",
        str(llm.model_info.context_window),
        False,
    ) in _iter_model_identity_lines(llm)


def test_anthropic_does_not_advertise_astra_long_context() -> None:
    llm = ModelFactory.create_factory("claude-sonnet-4-5")(LlmAgent(AgentConfig(name="test")))
    assert isinstance(llm, AnthropicLLM)
    assert "gpt-6-astra" not in llm._list_supported_long_context_models()


@pytest.mark.parametrize("model", ["claude-fable-5-1", "claude-fable-5-2"])
def test_fable_51_resolves_to_anthropic(model: str):
    config = ModelFactory.parse_model_string(f"{model}?reasoning=max")
    assert config.provider == Provider.ANTHROPIC
    assert config.model_name == model


@pytest.mark.parametrize(
    ("model", "provider", "expected"),
    [
        ("deepseek.DeepSeek-V4.1-Flash", Provider.DEEPSEEK, "DeepSeek-V4.1-Flash"),
        (
            "hf.deepseek-ai/DeepSeek-V4.1-Flash",
            Provider.HUGGINGFACE,
            "deepseek-ai/DeepSeek-V4.1-Flash",
        ),
    ],
)
def test_deepseek_version_period_is_preserved(
    model: str, provider: Provider, expected: str
) -> None:
    config = ModelFactory.parse_model_string(model)
    assert config.provider == provider
    assert config.model_name == expected


@pytest.mark.parametrize(
    "selection",
    ["grok", "grok4", "grok47", "grok-4.7", "xai.grok-4.7", "Grok 4.7"],
)
def test_public_grok_47_selection(selection: str) -> None:
    config = ModelFactory.parse_model_string(selection)
    assert config.provider == Provider.XAI
    assert config.model_name == "grok-4.7"


@pytest.mark.parametrize(
    "selection,model",
    [
        ("Grok 4.7 (X Search)", "grok-4.7"),
        ("Grok 4.7 Fast (X Search, OAuth)", "grok-4.7-build-fast"),
    ],
)
def test_grok_47_x_search_alias(selection: str, model: str) -> None:
    config = ModelFactory.parse_model_string(selection)
    assert config.provider == Provider.XAI
    assert config.model_name == model
    assert config.x_search is True


@pytest.mark.parametrize(
    "selection",
    [
        "grok47fast",
        "grokfast",
        "grok-4.7-build-fast",
        "xai.grok-4.7-build-fast",
        "Grok 4.7 Fast (OAuth)",
    ],
)
def test_grok_47_fast_selection(selection: str) -> None:
    config = ModelFactory.parse_model_string(selection)
    assert config.provider == Provider.XAI
    assert config.model_name == "grok-4.7-build-fast"
    factory = ModelFactory.create_factory(f"{selection}?reasoning=xhigh")
    llm = factory(LlmAgent(AgentConfig(name="Test Agent")))
    assert isinstance(llm, ResponsesLLM)
    assert llm.provider == Provider.XAI
    assert llm.reasoning_effort == ReasoningEffortSetting(kind="effort", value="xhigh")


@pytest.mark.parametrize(
    ("alias", "wire_model", "provider"),
    [
        ("opus", "claude-opus-5-5", Provider.ANTHROPIC),
        ("opus55", "claude-opus-5-5", Provider.ANTHROPIC),
        ("opus5", "claude-opus-5", Provider.ANTHROPIC),
        ("copilot.opus", "claude-opus-5.5", Provider.COPILOT),
        ("copilot.opus55", "claude-opus-5.5", Provider.COPILOT),
        ("copilot.claude-opus-5", "claude-opus-5", Provider.COPILOT),
    ],
)
def test_opus_default_and_pinned_versions(alias: str, wire_model: str, provider: Provider):
    resolved = ModelFactory.resolve_model_spec(alias)
    assert resolved.wire_model_name == wire_model
    assert resolved.provider == provider


def test_builtin_aliases_resolve_to_catalog_models() -> None:
    """Every builtin alias must parse and land on a known catalog entry."""
    unresolved = []
    for alias in BUILTIN_MODEL_ALIASES:
        config = ModelFactory.parse_model_string(alias)
        if ModelDatabase.get_model_params(config.model_name, provider=config.provider) is None:
            unresolved.append(alias)

    assert unresolved == []


@pytest.mark.parametrize(
    ("alias", "wire_model", "provider"),
    [
        ("sonnet", "claude-sonnet-5-5", Provider.ANTHROPIC),
        ("claude", "claude-sonnet-5-5", Provider.ANTHROPIC),
        ("sonnet55", "claude-sonnet-5-5", Provider.ANTHROPIC),
        ("sonnet5", "claude-sonnet-5", Provider.ANTHROPIC),
        ("copilot.sonnet", "claude-sonnet-5.5", Provider.COPILOT),
        ("copilot.sonnet55", "claude-sonnet-5.5", Provider.COPILOT),
    ],
)
def test_sonnet_default_and_pinned_versions(
    alias: str, wire_model: str, provider: Provider
) -> None:
    resolved = ModelFactory.resolve_model_spec(alias)
    assert resolved.wire_model_name == wire_model
    assert resolved.provider == provider


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("sol?compaction=native", "native"),
        ("sol?compaction=client", "client"),
        ("responses.gpt-6-sol?compaction=NATIVE", "native"),
        ("copilot.gpt-6-sol?compaction=native", "native"),
        # Copilot Claude's native compaction is server-side threshold compaction.
        ("copilot.claude-sonnet-5.5?compaction=native", "native"),
        ("anthropic.claude-sonnet-5-5?compaction=client", "client"),
        ("sol", None),
    ],
)
def test_compaction_query_selects_the_compaction_mode(spec: str, expected: str | None) -> None:
    assert ModelFactory.parse_model_string(spec).compaction == expected


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("sol?compaction=summary", "Invalid compaction query value"),
        ("anthropic.claude-sonnet-5-5?compaction=native", "not 'anthropic'"),
        ("copilot.claude-haiku-4.5?compaction=native", "does not support native compaction"),
        ("copilot.grok-4.7?compaction=native", "does not support native compaction"),
    ],
)
def test_compaction_query_rejects_unsupported_routes(spec: str, message: str) -> None:
    with pytest.raises(ModelConfigError, match=message):
        ModelFactory.parse_model_string(spec)


@pytest.mark.parametrize(
    ("spec", "support"),
    [
        ("sol", "on_demand"),
        ("sol?compaction=client", "client"),
        ("copilot.claude-sonnet-5.5", "in_request"),
        ("copilot.claude-sonnet-5.5?compaction=client", "client"),
    ],
)
def test_compaction_query_reaches_the_llm(spec: str, support: str) -> None:
    from fast_agent.llm.compaction_support import CompactionSupport

    llm = ModelFactory.create_factory(spec)(LlmAgent(AgentConfig(name="test")))

    assert llm.compaction_support == CompactionSupport(support)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("grok?compact_at=150k", CompactAt(tokens=150_000)),
        ("sol?compact_at=1m", CompactAt(tokens=1_000_000)),
        ("sol?compact_at=190000", CompactAt(tokens=190_000)),
        ("sonnet?compact_at=0.7", CompactAt(fraction=0.7)),
        ("sonnet?compact_at=70%", CompactAt(fraction=0.7)),
        ("sol", None),
    ],
)
def test_compact_at_query_parses_tokens_or_a_fraction(
    spec: str, expected: CompactAt | None
) -> None:
    assert ModelFactory.parse_model_string(spec).compact_at == expected


@pytest.mark.parametrize("value", ["0", "1.5", "150%", "500", "lots", "-1k"])
def test_compact_at_query_rejects_invalid_values(value: str) -> None:
    with pytest.raises(ModelConfigError, match="Invalid compact_at value"):
        ModelFactory.parse_model_string(f"sol?compact_at={value}")


def test_compact_at_query_reaches_the_llm() -> None:
    llm = ModelFactory.create_factory("sol?compact_at=150k")(LlmAgent(AgentConfig(name="test")))

    assert llm.compact_at_override == CompactAt(tokens=150_000)


def test_beam_alias_pins_together_without_sampling_defaults() -> None:
    config = ModelFactory.parse_model_string("beam")

    assert config.provider == Provider.HUGGINGFACE
    assert config.model_name == "reflection/Beam-1.0-501B-A23B:together"
    assert config.temperature is None
    assert config.reasoning_effort is None


@pytest.mark.parametrize("mode", ["canonical", "profile"])
def test_temporary_ptc_names_query(mode: str) -> None:
    resolved = ModelFactory.resolve_model_spec(f"passthrough?ptc=on&ptc_names={mode}")
    assert resolved.model_config.ptc_names == mode
    assert resolved.model_config.ptc is True


@pytest.mark.parametrize("value", ["", "wrong", "true"])
def test_invalid_ptc_names_query(value: str) -> None:
    with pytest.raises(ModelConfigError, match="ptc_names"):
        ModelFactory.parse_model_string(f"passthrough?ptc_names={value}")


def test_ptc_names_query_inherits_preset_and_does_not_enable_ptc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.llm.model_factory import resolve_model_query_overrides

    monkeypatch.setattr(
        ModelFactory, "MODEL_PRESETS", {"test_names": "passthrough?ptc_names=profile"}
    )
    inherited = ModelFactory.parse_model_string("test_names")
    assert inherited.ptc_names == "profile" and inherited.ptc is None
    assert resolve_model_query_overrides("test_names").ptc_names == "profile"
    explicit = "test_names?ptc_names=canonical"
    assert ModelFactory.parse_model_string(explicit).ptc_names == "canonical"
    assert resolve_model_query_overrides(explicit).ptc_names == "canonical"
    resolved = ModelFactory.resolve_model_spec("passthrough?ptc_names=canonical")
    assert not resolved.resolve_ptc_enabled()


def test_ptc_names_query_uses_last_value_like_ptc_query() -> None:
    config = ModelFactory.parse_model_string(
        "passthrough?ptc_names=canonical&ptc_names=profile&ptc=off&ptc=on"
    )
    assert config.ptc_names == "profile" and config.ptc is True
