from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, cast

from anthropic import APIStatusError, AsyncAnthropicVertex
from google.auth.exceptions import DefaultCredentialsError, RefreshError

from fast_agent.core.exceptions import ProviderAccessError
from fast_agent.llm.provider.anthropic.llm_anthropic import AnthropicLLM
from fast_agent.llm.provider.anthropic.vertex_config import (
    AnthropicVertexConfig,
    anthropic_vertex_config,
    detect_google_adc,
    resolve_anthropic_vertex_location,
    resolve_anthropic_vertex_project_id,
)
from fast_agent.llm.provider_types import Provider

if TYPE_CHECKING:
    from anthropic.types.beta import BetaMessage


class AnthropicVertexLLM(AnthropicLLM):
    @classmethod
    def provider_identity(cls) -> Provider:
        return Provider.ANTHROPIC_VERTEX

    def _vertex_config_source(self) -> object:
        return self.context.config

    def _vertex_cfg(self) -> AnthropicVertexConfig:
        return anthropic_vertex_config(self._vertex_config_source())

    def _provider_base_url(self) -> str | None:
        return self._vertex_cfg().base_url

    def _provider_api_key(self) -> str:
        return ""

    def _vertex_auth(self) -> tuple[str, object]:
        adc = detect_google_adc()
        if not adc.available or adc.credentials is None:
            raise ProviderAccessError(
                "Google ADC not found",
                "Anthropic on Vertex uses Google Application Default Credentials. "
                "Run `fast-agent model doctor --provider anthropic-vertex` to check your setup.",
            )
        project_id = resolve_anthropic_vertex_project_id(
            self._vertex_config_source(), adc_status=adc
        )
        if project_id is None:
            raise ProviderAccessError(
                "Google Cloud project not configured",
                "Set anthropic.vertex_ai.project_id or GOOGLE_CLOUD_PROJECT.",
            )
        return project_id, adc.credentials

    def validate_provider_credentials(self) -> None:
        # Vertex uses Google credentials, not the direct Anthropic client's API key.
        self._vertex_auth()

    def _initialize_anthropic_client(self) -> AsyncAnthropicVertex:
        project_id, credentials = self._vertex_auth()
        base_url = self._base_url()
        return AsyncAnthropicVertex(
            project_id=project_id,
            region=resolve_anthropic_vertex_location(self._vertex_config_source()),
            credentials=cast("Any", credentials),
            base_url=base_url,
            http_client=self._anthropic_http_client(
                base_url or os.getenv("ANTHROPIC_VERTEX_BASE_URL")
            ),
            max_retries=0,
            default_headers=self._default_headers(),
        )

    async def _execute_anthropic_stream(
        self, **kwargs: Any
    ) -> tuple[BetaMessage, list[str], list[str]]:
        try:
            return await super()._execute_anthropic_stream(**kwargs)
        except (DefaultCredentialsError, RefreshError) as exc:
            raise ProviderAccessError(
                "Could not load or refresh Google Application Default Credentials.",
                "Run `fast-agent model doctor --provider anthropic-vertex` to check your setup.",
            ) from exc
        except APIStatusError as exc:
            if exc.status_code not in {401, 403, 404}:
                raise
            raise ProviderAccessError(
                f"Claude on Vertex request failed (HTTP {exc.status_code}).",
                "Check ADC, project and location with `fast-agent model doctor --provider "
                "anthropic-vertex`. Check IAM permissions and model access in Model Garden.",
            ) from exc

    def _supports_native_json_schema(self, model: str) -> bool:
        # Prefer the policy-independent fallback where forced tool choice is legal.
        return not self._supports_forced_tool_use(model)

    def supports_files_api(self) -> bool:
        return False

    def supports_document_uploads(self) -> bool:
        return False

    def supports_web_tools(self) -> bool:
        return True

    def _eager_tool_input_streaming(self, model: str) -> bool:
        # Older Vertex deployments reject the per-tool field.
        return model in {
            "claude-sonnet-5-6",
            "claude-opus-5-6",
            "claude-sonnet-5-5",
            "claude-opus-5-5",
            "claude-haiku-5-5",
            "claude-fable-5-2",
        }

    def supports_direct_anthropic_beta(self, feature: str) -> bool:
        return feature in {
            "interleaved_thinking",
            "thinking_binding",
            "long_context",
            "fine_grained_tool_streaming",
        }
