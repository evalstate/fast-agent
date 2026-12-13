from collections.abc import Sequence
from typing import Literal

from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.mime_utils import DOCUMENT_MIME_TYPES, normalize_mime_type

RESPONSES_AUDIO_MIME_TYPES = ("audio/wav", "audio/mpeg", "audio/mp4", "audio/webm", "audio/ogg")

ResourceSource = Literal["embedded", "link"]


def provider_document_mime_override(
    provider: Provider | None,
    mime_type: str | None,
    *,
    resource_source: ResourceSource | None = None,
) -> bool | None:
    normalized_mime_type = normalize_mime_type(mime_type or "")
    if not normalized_mime_type or normalized_mime_type not in DOCUMENT_MIME_TYPES:
        return None

    if provider == Provider.ZAI and resource_source == "embedded":
        return False

    if (
        resource_source == "link"
        and provider in {Provider.ANTHROPIC, Provider.ANTHROPIC_VERTEX}
        and normalized_mime_type != "application/pdf"
    ):
        return False

    if provider in {
        Provider.OPENAI,
        Provider.AZURE,
        Provider.ALIYUN,
    }:
        return normalized_mime_type == "application/pdf"

    return None


def tokenizes_support_mime(
    tokenizes: Sequence[str],
    mime_type: str,
    *,
    provider: Provider | None = None,
    resource_source: ResourceSource | None = None,
) -> bool:
    normalized_supported = {
        normalized for mime in tokenizes if (normalized := normalize_mime_type(mime))
    }

    normalized = normalize_mime_type(mime_type)
    candidate = normalized or ""
    if (
        provider == Provider.ZAI
        and resource_source == "embedded"
        and candidate.startswith("video/")
    ):
        return False
    if (
        provider in {Provider.RESPONSES, Provider.CODEX_RESPONSES, Provider.COPILOT}
        and resource_source == "link"
        and candidate.startswith("audio/")
    ):
        # Responses audio requires inline bytes or a provider file ID, not an external URL.
        return False
    if candidate.endswith("/*") and "/" in candidate:
        prefix = candidate.split("/", 1)[0] + "/"
        return any(supported.startswith(prefix) for supported in normalized_supported)

    override = provider_document_mime_override(
        provider,
        mime_type,
        resource_source=resource_source,
    )

    if override is False:
        return False

    return bool(candidate and candidate in normalized_supported)
