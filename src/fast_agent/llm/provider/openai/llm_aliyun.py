from typing import Any

from fast_agent.llm.provider.openai.llm_groq import GroqLLM
from fast_agent.llm.provider.openai.provider_profiles import OpenAIProviderProfile
from fast_agent.llm.provider_types import Provider

ALIYUN_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
QWEN38_FLASH_MODEL = "qwen3.8-flash"
DEFAULT_QWEN_MODEL = QWEN38_FLASH_MODEL


class AliyunLLM(GroqLLM):
    provider_profile = OpenAIProviderProfile(
        provider=Provider.ALIYUN,
        default_model=DEFAULT_QWEN_MODEL,
        default_base_url=ALIYUN_BASE_URL,
        parallel_tool_calls=True,
        inherit_openai_reasoning_config=False,
    )

    def _apply_custom_endpoint_reasoning(self, arguments: dict[str, Any]) -> None:
        if arguments["model"] != QWEN38_FLASH_MODEL:
            return

        # DashScope thinks by default. Opt in explicitly on the fast route, while
        # allowing a caller-supplied flag when there is no fast-agent override.
        body = dict(arguments.get("extra_body") or {})
        if self.reasoning_effort is None:
            body.setdefault("enable_thinking", False)
        else:
            body["enable_thinking"] = self.reasoning_effort.value
        arguments["extra_body"] = body
