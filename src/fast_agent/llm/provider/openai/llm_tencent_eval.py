from typing import Any

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

from fast_agent.config import TENCENT_EVAL_DEFAULT_MODEL as DEFAULT_TENCENT_EVAL_MODEL
from fast_agent.llm.provider.openai.llm_openai_compatible import OpenAICompatibleLLM
from fast_agent.llm.provider.openai.provider_profiles import OpenAIProviderProfile
from fast_agent.llm.provider_types import Provider
from fast_agent.types import RequestParams

TENCENT_EVAL_BASE_URL = "https://eval.hunyuan.tencent.com/openapi/v2/data"


class TencentEvalLLM(OpenAICompatibleLLM):
    """Native Tencent Eval Chat Completions provider."""

    provider_profile = OpenAIProviderProfile(
        provider=Provider.TENCENT_EVAL,
        config_section="tencent_eval",
        default_model=DEFAULT_TENCENT_EVAL_MODEL,
        default_base_url=TENCENT_EVAL_BASE_URL,
        base_url_env="TENCENT_EVAL_BASE_URL",
        base_url_env_ignore_empty=True,
        inherit_openai_reasoning_config=False,
    )

    def _initialize_default_params(self, kwargs: dict[str, Any]) -> RequestParams:
        default_params = super()._initialize_default_params(kwargs)
        explicit_max_tokens = kwargs.get("maxTokens", kwargs.get("max_tokens"))
        default_params.max_tokens = explicit_max_tokens if explicit_max_tokens is not None else None
        return default_params

    def _preserves_raw_reasoning_history(self, model: str) -> bool:
        return model.casefold() == "hy4-flash-dev"

    def _resolve_reasoning_effort(self) -> str:
        setting = self.reasoning_effort
        if setting is None:
            return "high"
        if setting.kind == "toggle" and not setting.value:
            return "no_think"
        if setting.kind == "effort" and setting.value == "none":
            return "no_think"
        return "high"

    def _prepare_api_request(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionToolParam] | None,
        request_params: RequestParams,
    ) -> dict[str, Any]:
        arguments = super()._prepare_api_request(messages, tools, request_params)
        if self._reasoning_mode != "reasoning_content":
            return arguments

        arguments["reasoning_effort"] = self._resolve_reasoning_effort()
        return arguments
