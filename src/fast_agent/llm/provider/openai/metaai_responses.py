from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fast_agent.llm.provider.openai.provider_profiles import ResponsesProviderProfile
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider.openai.web_tools import (
    ResolvedOpenAIWebSearch,
    build_web_search_tool,
    resolve_web_search,
)
from fast_agent.llm.provider_types import Provider

if TYPE_CHECKING:
    from mcp import Tool

    from fast_agent.types import RequestParams

DEFAULT_META_AI_MODEL = "muse-spark-1.3"
META_AI_BASE_URL = "https://api.meta.ai/v1"
RESPONSE_INCLUDE_WEB_SEARCH_RESULTS = "web_search_call.results"


class MetaAIResponsesLLM(ResponsesLLM):
    """LLM implementation for MetaAI's Responses-compatible API."""

    provider_profile = ResponsesProviderProfile(
        provider=Provider.META_AI,
        config_section="metaai",
        default_model=DEFAULT_META_AI_MODEL,
        default_base_url=META_AI_BASE_URL,
        base_url_env="META_AI_BASE_URL",
        config_fallback_sections=(),
        default_transport="sse",
        web_search_supported=True,
        service_tier_supported=False,
    )

    def _build_web_search_tool(
        self,
        resolved_web_search: ResolvedOpenAIWebSearch,
    ) -> dict[str, Any] | None:
        payload = build_web_search_tool(resolved_web_search)
        if payload is None:
            return None
        # Meta documents type + search_context_size + user_location only.
        sanitized: dict[str, Any] = {"type": "web_search"}
        if "search_context_size" in payload:
            sanitized["search_context_size"] = payload["search_context_size"]
        if "user_location" in payload:
            sanitized["user_location"] = payload["user_location"]
        return sanitized

    def _append_web_search_tool(self, base_args: dict[str, Any]) -> None:
        resolved_web_search = resolve_web_search(
            self._openai_settings(),
            web_search_override=self._web_search_override,
        )
        web_search_tool = self._build_web_search_tool(resolved_web_search)
        if web_search_tool is None:
            return

        self._tools_payload(base_args).append(web_search_tool)
        include_payload = base_args.get("include")
        if not isinstance(include_payload, list):
            include_payload = []
            base_args["include"] = include_payload
        if RESPONSE_INCLUDE_WEB_SEARCH_RESULTS not in include_payload:
            include_payload.append(RESPONSE_INCLUDE_WEB_SEARCH_RESULTS)

    def _build_response_args(
        self,
        input_items: list[dict[str, Any]],
        request_params: RequestParams,
        tools: list[Tool] | None,
    ) -> dict[str, Any]:
        args = super()._build_response_args(input_items, request_params, tools)
        # MetaAI documents portable Responses fields only; strip OpenAI extensions.
        args.pop("service_tier", None)
        include_payload = args.get("include")
        if isinstance(include_payload, list):
            include_payload = [
                value
                for value in include_payload
                if value
                not in {
                    "reasoning.encrypted_content",
                    "web_search_call.action.sources",
                }
            ]
            if include_payload:
                args["include"] = include_payload
            else:
                args.pop("include", None)
        return args
