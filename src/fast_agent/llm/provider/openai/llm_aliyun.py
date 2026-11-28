from fast_agent.llm.provider.openai.llm_groq import GroqLLM
from fast_agent.llm.provider.openai.provider_profiles import OpenAIProviderProfile
from fast_agent.llm.provider_types import Provider

ALIYUN_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DEFAULT_QWEN_MODEL = "qwen-turbo"


class AliyunLLM(GroqLLM):
    provider_profile = OpenAIProviderProfile(
        provider=Provider.ALIYUN,
        default_model=DEFAULT_QWEN_MODEL,
        default_base_url=ALIYUN_BASE_URL,
        parallel_tool_calls=True,
    )
