from typing import get_type_hints

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.config import (
    GenericSettings,
    MetaAISettings,
    OpenAISettings,
    Settings,
    TencentEvalSettings,
)
from fast_agent.context import Context
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider.openai.llm_aliyun import ALIYUN_BASE_URL, AliyunLLM
from fast_agent.llm.provider.openai.llm_deepseek import DeepSeekResponsesLLM
from fast_agent.llm.provider.openai.llm_generic import (
    DEFAULT_OLLAMA_BASE_URL,
    GenericLLM,
)
from fast_agent.llm.provider.openai.llm_groq import GroqLLM
from fast_agent.llm.provider.openai.llm_moonshot import MoonshotLLM
from fast_agent.llm.provider.openai.llm_openai import DEFAULT_OPENAI_MODEL
from fast_agent.llm.provider.openai.llm_openai_compatible import OpenAICompatibleLLM
from fast_agent.llm.provider.openai.llm_openrouter import OpenRouterLLM
from fast_agent.llm.provider.openai.llm_tencent_eval import (
    TENCENT_EVAL_BASE_URL,
    TencentEvalLLM,
)
from fast_agent.llm.provider.openai.llm_zai import ZaiLLM
from fast_agent.llm.provider.openai.metaai_responses import (
    META_AI_BASE_URL,
    MetaAIResponsesLLM,
)
from fast_agent.llm.provider.openai.provider_profiles import (
    OpenAIProviderProfile,
    ResponsesProviderProfile,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting


def test_profile_dataclasses_support_runtime_type_hints() -> None:
    openai_hints = get_type_hints(OpenAIProviderProfile)
    responses_hints = get_type_hints(ResponsesProviderProfile)

    assert openai_hints["provider"] is Provider
    assert responses_hints["provider"] is Provider


def test_aliyun_preserves_groq_mro_and_profile_defaults() -> None:
    assert issubclass(AliyunLLM, GroqLLM)
    assert issubclass(AliyunLLM, OpenAICompatibleLLM)

    llm = AliyunLLM(context=Context(config=Settings()))
    assert llm.provider is Provider.ALIYUN
    assert llm.default_request_params.model == "qwen3.8-flash"
    assert llm.default_request_params.parallel_tool_calls is True
    assert llm._base_url() == ALIYUN_BASE_URL


def test_groq_default_uses_gpt_oss_without_qwen_reasoning_fields() -> None:
    llm = GroqLLM(context=Context(config=Settings()))
    args = llm._prepare_api_request([], None, llm.default_request_params)
    assert args["model"] == "openai/gpt-oss-120b"
    assert args["max_tokens"] == llm.resolved_model.max_output_tokens == 65_536
    assert "reasoning_effort" not in args
    assert "reasoning_format" not in args.get("extra_body", {})


@pytest.mark.parametrize(
    ("selection", "thinking"),
    [
        ("aliyun", False),
        ("qwen3.8-flash", False),
        ("aliyun.qwen3.8-flash?reasoning=on", True),
        ("aliyun.qwen3.8-flash?reasoning=off", False),
    ],
)
def test_aliyun_flash_sends_dashscope_thinking_toggle(selection: str, thinking: bool) -> None:
    context = Context(config=Settings(openai=OpenAISettings(reasoning="high")))
    agent = LlmAgent(AgentConfig(name="flash-test"), context=context)
    llm = ModelFactory.create_factory(selection)(agent=agent, context=context)
    assert isinstance(llm, AliyunLLM)
    assert llm.resolved_model.context_window == 1_000_000
    assert llm.resolved_model.max_output_tokens == 131_072
    params = llm.default_request_params.model_copy(
        update={"metadata": {"extra_body": {"preserved": True}}}
    )
    args = llm._prepare_api_request([], None, params)
    assert args["model"] == "qwen3.8-flash"
    assert args["extra_body"] == {"preserved": True, "enable_thinking": thinking}
    assert "reasoning_effort" not in args


def test_aliyun_flash_settings_do_not_leak_to_other_models() -> None:
    llm = AliyunLLM(context=Context(config=Settings()))
    params = llm.default_request_params.model_copy(update={"model": "qwen-plus"})
    args = llm._prepare_api_request([], None, params)
    assert args["model"] == "qwen-plus"
    assert "enable_thinking" not in args.get("extra_body", {})


def test_config_section_exposed_on_profiled_classes() -> None:
    assert TencentEvalLLM.config_section == "tencent_eval"
    assert MetaAIResponsesLLM.config_section == "metaai"
    assert DeepSeekResponsesLLM.config_section == "deepseek"


def test_parallel_tool_calls_defaults_from_profiles() -> None:
    context = Context(config=Settings())
    assert GroqLLM(context=context).default_request_params.parallel_tool_calls is False
    assert GenericLLM(context=context).default_request_params.parallel_tool_calls is True
    assert AliyunLLM(context=context).default_request_params.parallel_tool_calls is True


def test_profile_base_url_precedence_and_empty_env_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GENERIC_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    monkeypatch.delenv("TENCENT_EVAL_BASE_URL", raising=False)
    monkeypatch.delenv("META_AI_BASE_URL", raising=False)

    # Defaults when neither config nor env is set
    empty_ctx = Context(config=Settings())
    assert GenericLLM(context=empty_ctx)._base_url() == DEFAULT_OLLAMA_BASE_URL
    assert TencentEvalLLM(context=empty_ctx)._base_url() == TENCENT_EVAL_BASE_URL
    assert MetaAIResponsesLLM(context=empty_ctx)._base_url() == META_AI_BASE_URL

    # Env overrides default when config section is absent
    monkeypatch.setenv("GENERIC_BASE_URL", "http://env-generic.local/v1")
    monkeypatch.setenv("TENCENT_EVAL_BASE_URL", "https://env-tencent.example/v2")
    monkeypatch.setenv("META_AI_BASE_URL", "https://env-metaai.example/v1")
    assert GenericLLM(context=empty_ctx)._base_url() == "http://env-generic.local/v1"
    assert MetaAIResponsesLLM(context=empty_ctx)._base_url() == "https://env-metaai.example/v1"

    # Generic preserves HEAD section-present rule (returns None if config.generic.base_url is None);
    # TencentEval falls through to env when config.tencent_eval.base_url is None.
    headers_only_ctx = Context(
        config=Settings(
            generic=GenericSettings(default_headers={"X-Test": "1"}),
            tencent_eval=TencentEvalSettings(default_headers={"X-Test": "1"}),
        )
    )
    assert GenericLLM(context=headers_only_ctx)._base_url() is None
    assert TencentEvalLLM(context=headers_only_ctx)._base_url() == "https://env-tencent.example/v2"

    # Empty env var: os.getenv(env, default) returns "" for Generic/OpenRouter/MetaAI,
    # whereas TencentEval falls back to TENCENT_EVAL_BASE_URL.
    monkeypatch.setenv("GENERIC_BASE_URL", "")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "")
    monkeypatch.setenv("META_AI_BASE_URL", "")
    monkeypatch.setenv("TENCENT_EVAL_BASE_URL", "")
    assert GenericLLM(context=empty_ctx)._base_url() == ""
    assert OpenRouterLLM(context=empty_ctx, model="openai/gpt-4.1-mini")._base_url() == ""
    assert MetaAIResponsesLLM(context=empty_ctx)._base_url() == ""
    assert TencentEvalLLM(context=empty_ctx)._base_url() == TENCENT_EVAL_BASE_URL

    # Config base_url overrides env
    config_ctx = Context(
        config=Settings(
            generic=GenericSettings(base_url="http://cfg-generic.local/v1"),
            tencent_eval=TencentEvalSettings(base_url="https://cfg-tencent.example/v2"),
            metaai=MetaAISettings(base_url="https://cfg-metaai.example/v1"),
        )
    )
    assert GenericLLM(context=config_ctx)._base_url() == "http://cfg-generic.local/v1"
    assert TencentEvalLLM(context=config_ctx)._base_url() == "https://cfg-tencent.example/v2"
    assert MetaAIResponsesLLM(context=config_ctx)._base_url() == "https://cfg-metaai.example/v1"


def test_openrouter_no_model_falls_back_to_parent_default_without_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    discovery_calls: list[str | None] = []

    def _record_ensure(self: OpenRouterLLM, model_name: str | None) -> None:
        discovery_calls.append(model_name)

    monkeypatch.setattr(OpenRouterLLM, "_ensure_model_metadata", _record_ensure)
    llm = OpenRouterLLM(context=Context(config=Settings()))

    assert discovery_calls == [None]
    assert llm.default_request_params.model == DEFAULT_OPENAI_MODEL
    assert llm.default_request_params.max_tokens is not None


def test_non_openai_reasoning_providers_reasoning_config_parity() -> None:
    settings = Settings(openai=OpenAISettings(reasoning="high"))
    context = Context(config=settings)

    for cls in (MoonshotLLM, ZaiLLM, TencentEvalLLM):
        # Omitted reasoning_effort does not inherit config.openai.reasoning
        llm = cls(context=context)
        assert llm.reasoning_effort is None

        # Explicit reasoning_effort value is respected
        explicit = cls(context=context, reasoning_effort="high")
        assert explicit.reasoning_effort == ReasoningEffortSetting(kind="effort", value="high")

        # Explicit reasoning_effort=None preserves HEAD inheritance behavior
        explicit_none = cls(context=context, reasoning_effort=None)
        assert explicit_none.reasoning_effort == ReasoningEffortSetting(kind="effort", value="high")


def test_generic_llm_moves_sampling_keys_to_extra_body() -> None:
    llm = GenericLLM(context=Context(config=Settings()))
    params = llm.default_request_params.model_copy(
        update={"top_k": 40, "min_p": 0.05, "repetition_penalty": 1.1}
    )

    arguments = llm._prepare_api_request([], None, params)
    assert "top_k" not in arguments
    assert "min_p" not in arguments
    assert "repetition_penalty" not in arguments
    assert arguments["extra_body"] == {
        "top_k": 40,
        "min_p": 0.05,
        "repetition_penalty": 1.1,
    }


def test_responses_profiled_providers_isolate_openai_fallback() -> None:
    settings = Settings(openai=OpenAISettings(base_url="https://openai-gateway.example/v1"))
    context = Context(config=settings)

    meta = MetaAIResponsesLLM(context=context)
    deepseek = DeepSeekResponsesLLM(context=context)

    assert meta._base_url() == META_AI_BASE_URL
    assert meta.service_tier_supported is False
    assert meta.web_search_supported is True
    assert deepseek.service_tier_supported is False
    assert deepseek._default_transport_setting() == "sse"
