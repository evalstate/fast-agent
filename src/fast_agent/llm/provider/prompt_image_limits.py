"""Per-endpoint image count policy for OpenAI-compatible inference servers."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from fast_agent.core.exceptions import ModelConfigError
from fast_agent.llm.compaction_support import is_context_length_overflow_error
from fast_agent.llm.provider.request_images import ImageBudget

if TYPE_CHECKING:
    from fast_agent.llm.fastagent_llm import FastAgentLLM


def _endpoint_key(url: str | None) -> str:
    # Ignore a trailing base path slash, without changing any routing query.
    base, separator, query = (url or "").partition("?")
    return base.rstrip("/") + separator + query


@dataclass(frozen=True, slots=True)
class PromptImagePolicy:
    """An auto-learned cap still permits retrying with a stricter server limit."""

    limit: int | None
    adaptive: bool


class PromptImageLimits:
    """Remember only limits confirmed by a successful retry on this LLM."""

    def __init__(self) -> None:
        self._learned: dict[tuple[str, str], int] = {}

    def for_request(
        self,
        llm: FastAgentLLM,
        arguments: Mapping[str, object],
        *,
        key: Literal["messages", "input"],
    ) -> tuple[str, PromptImagePolicy] | None:
        """Check the final wire input on an eligible transport, including SDK overrides."""
        extra = arguments.get("extra_body")
        if not isinstance(extra, Mapping):
            extra = {}
        model = extra.get("model", arguments["model"])
        policy = self.resolve(llm, model)
        items = arguments[key]
        fields = ("content", "output") if key == "input" else ("content",)
        if not isinstance(model, str):
            conflict = "Expected a string model name"
        elif key in extra:
            conflict = f"Cannot override extra_body.{key}"
        elif key == "input" and isinstance(items, str):
            return None  # Text-only Responses input.
        elif not isinstance(items, list) or any(
            not isinstance(item, dict)
            or any(not isinstance(item.get(field), str | list | None) for field in fields)
            for item in items
        ):
            conflict = f"Expected JSON arrays for {key} and multimodal content"
        else:
            return model, policy

        # Never fit or retry a payload the SDK may replace or consume as an iterator.
        if policy.limit is not None and not policy.adaptive:
            raise ModelConfigError(f"{conflict} with a fixed max_prompt_images limit.")
        return None

    def resolve(self, llm: FastAgentLLM, model: object) -> PromptImagePolicy:
        endpoint = _endpoint_key(llm._base_url())
        provider_url = llm._provider_base_url()
        overlay = llm._resolved_model_spec.overlay
        connection = overlay.manifest.connection if overlay else None
        if (
            connection
            and "max_prompt_images" in connection.model_fields_set
            and endpoint == _endpoint_key(connection.base_url or provider_url)
        ):
            setting = connection.max_prompt_images
        elif endpoint == _endpoint_key(provider_url):
            setting = getattr(llm._get_provider_config(), "max_prompt_images", "auto")
        else:
            # An override pointing at a different deployment inherits no provider cap.
            setting = "auto"
        if setting == "auto":
            learned = self._learned.get((endpoint, model)) if isinstance(model, str) else None
            return PromptImagePolicy(learned, adaptive=True)
        return PromptImagePolicy(setting, adaptive=False)

    def remember(self, llm: FastAgentLLM, model: str, limit: int) -> None:
        key = (_endpoint_key(llm._base_url()), model)
        # Concurrent retries can succeed out of order; never relax a learned cap.
        self._learned[key] = min(limit, self._learned.get(key, limit))


def count_budget(limit: int) -> ImageBudget:
    """Keep surviving images byte-identical; only their count is constrained."""
    return ImageBudget(
        max_dimension=None,
        reencode_min_bytes=None,
        max_request_bytes=None,
        max_images=limit,
    )


_IMAGE_COUNT_REJECTION = re.compile(
    r"At most ([1-9][0-9]*) image\(s\) may be provided in one prompt\."
    r"(?: Set `--limit-mm-per-prompt` to increase this limit\.)?"
    r"(?: \(parameter=image\))?"
)


def rejected_image_limit(error: Exception, *, sent: int) -> int | None:
    """Recognize the exact vLLM HTTP 400, never arbitrary text in a payload."""
    if getattr(error, "status_code", None) != 400 or is_context_length_overflow_error(error):
        return None
    for attr in ("param", "parameter"):
        if getattr(error, attr, None) not in (None, "image"):
            return None

    # SDKs may expose the error object itself, its envelope, or only reduced text.
    body = getattr(error, "body", None)
    if isinstance(body, Mapping):
        details = body.get("error", body)
        if not isinstance(details, Mapping):
            return None
        for source in (body, details):
            if any(source.get(key) not in (None, "image") for key in ("param", "parameter")):
                return None
        body = details.get("message")
    if body is None:
        message = getattr(error, "message", None) or str(error)
        if not isinstance(message, str):
            return None
        body = message.removeprefix("Error code: 400 - ")
    if not isinstance(body, str):
        return None
    match = _IMAGE_COUNT_REJECTION.fullmatch(body)
    if not match or len(match[1]) > len(str(sent)):
        return None
    limit = int(match[1])
    return limit if limit < sent else None
