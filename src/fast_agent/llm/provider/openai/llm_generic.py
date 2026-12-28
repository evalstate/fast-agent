from typing import Any

from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.provider.openai.provider_profiles import (
    OpenAIProviderProfile,
    apply_endpoint_effort,
)
from fast_agent.llm.provider_types import Provider

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_MODEL = "llama3.2:latest"


class GenericLLM(OpenAILLM):
    _EXTRA_BODY_SAMPLING_KEYS = ("top_k", "min_p", "repetition_penalty")
    provider_profile = OpenAIProviderProfile(
        provider=Provider.GENERIC,
        default_model=DEFAULT_OLLAMA_MODEL,
        default_base_url=DEFAULT_OLLAMA_BASE_URL,
        base_url_env="GENERIC_BASE_URL",
        parallel_tool_calls=True,
        use_model_db_max_tokens=False,
        extra_body_sampling_keys=_EXTRA_BODY_SAMPLING_KEYS,
    )

    def _apply_custom_endpoint_reasoning(self, arguments: dict[str, Any]) -> None:
        if not apply_endpoint_effort(self, arguments):
            super()._apply_custom_endpoint_reasoning(arguments)

    def _uses_prompt_image_limits(self) -> bool:
        return True

    def _uses_extended_stream_timeouts(self) -> bool:
        return True

    def _provider_base_url(self) -> str | None:
        settings = self.context.config.generic if self.context.config else None
        if settings is not None and not settings.image_policy_only:
            return settings.base_url
        return super()._provider_base_url()
