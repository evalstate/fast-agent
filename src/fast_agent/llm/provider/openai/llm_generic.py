from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.provider.openai.provider_profiles import OpenAIProviderProfile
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

    def _default_unknown_model_reasoning_mode(self) -> str | None:
        return "reasoning_content"

    def _provider_base_url(self) -> str | None:
        if self.context.config and self.context.config.generic:
            return self.context.config.generic.base_url
        return super()._provider_base_url()
