from __future__ import annotations

from inspect import getattr_static
from typing import TYPE_CHECKING, Any

from fast_agent.constants import (
    DEFAULT_HIGH_REASONING_STREAMING_TIMEOUT,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_STREAMING_TIMEOUT,
)
from fast_agent.core.model_resolution import get_context_model_references, resolve_model_reference
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.request_params import RequestParams
from fast_agent.utils.text import strip_to_none

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fast_agent.context import Context
    from fast_agent.llm.provider_types import Provider
    from fast_agent.llm.reasoning_effort import ReasoningEffortSetting
    from fast_agent.llm.resolved_model import ResolvedModelSpec


_MISSING = object()


def deep_merge(dict1: dict[Any, Any], dict2: dict[Any, Any]) -> dict[Any, Any]:
    """Recursively merge ``dict2`` into ``dict1`` in place."""
    for key, value in dict2.items():
        if key in dict1 and isinstance(dict1[key], dict) and isinstance(value, dict):
            deep_merge(dict1[key], value)
        else:
            dict1[key] = value
    return dict1


def _read_existing_attribute(obj: object, name: str) -> Any:
    try:
        getattr_static(obj, name)
    except AttributeError:
        return _MISSING
    return getattr(obj, name)


def get_provider_config(
    *,
    context_config: object | None,
    provider_value: str | None,
    config_section: str | None = None,
    fallback_sections: Sequence[str] = (),
) -> Any | None:
    """Return the first configured provider section that exists and is non-null."""
    if context_config is None:
        return None

    checked_sections: set[str] = set()
    section_names = (config_section or provider_value, *fallback_sections)
    for section_name in section_names:
        if not section_name or section_name in checked_sections:
            continue
        checked_sections.add(section_name)

        provider_config = _read_existing_attribute(context_config, section_name)
        if provider_config is _MISSING:
            continue
        if provider_config is not None:
            return provider_config

    return None


def normalize_model_name(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    return strip_to_none(value)


def resolve_config_default_model(
    *,
    context_config: object | None,
    provider_value: str | None,
    config_section: str | None = None,
    fallback_sections: Sequence[str] = (),
) -> str | None:
    """Resolve an optional provider-level default model from config."""
    provider_config = get_provider_config(
        context_config=context_config,
        provider_value=provider_value,
        config_section=config_section,
        fallback_sections=fallback_sections,
    )
    if provider_config is None:
        return None

    value = _read_existing_attribute(provider_config, "default_model")
    if value is _MISSING:
        return None
    if not isinstance(value, str):
        return None
    return strip_to_none(value)


def resolve_model_references(*, context: "Context | None", value: str) -> str:
    aliases = get_context_model_references(context)
    return resolve_model_reference(value, aliases)


def initialize_base_default_params(
    *,
    instruction: str | None,
    kwargs: Mapping[str, Any],
    provider: Provider | None = None,
    resolved_model_spec: "ResolvedModelSpec | None" = None,
) -> RequestParams:
    """Build provider-agnostic default request params."""
    model = normalize_model_name(kwargs.get("model"))
    max_tokens: int | None
    if (
        isinstance(model, str)
        and resolved_model_spec is not None
        and model == resolved_model_spec.wire_model_name
    ):
        max_tokens = resolved_model_spec.max_output_tokens
    else:
        # Provider-only selections fill in the wire model before the spec is hydrated.
        max_tokens = (
            ModelDatabase.get_default_max_tokens(model, provider=provider) if model else None
        )

    return RequestParams(
        model=model,
        max_tokens=max_tokens,
        system_prompt=instruction,
        parallel_tool_calls=True,
        max_iterations=DEFAULT_MAX_ITERATIONS,
        use_history=True,
    )


def merge_request_params(
    default_params: RequestParams,
    provided_params: RequestParams,
) -> RequestParams:
    """Merge default and provided request parameters."""
    merged = deep_merge(
        default_params.model_dump(),
        provided_params.model_dump(exclude_unset=True),
    )
    result = RequestParams(**merged)
    # Keep automatic defaults from becoming overrides when validating the merged values.
    explicit_fields = default_params.model_fields_set | provided_params.model_fields_set
    for field in ("streaming_timeout", "max_tokens"):
        if field not in explicit_fields:
            result.model_fields_set.discard(field)
    return result


def apply_reasoning_streaming_timeout(
    params: RequestParams,
    reasoning: ReasoningEffortSetting | None,
) -> RequestParams:
    """Resolve the automatic timeout without pinning it across reasoning changes."""
    if "streaming_timeout" in params.model_fields_set:
        return params
    extended = (
        reasoning is not None
        and reasoning.kind == "effort"
        and reasoning.value in ("high", "xhigh", "max", "persistent")
    )
    result = params.model_copy(
        update={
            "streaming_timeout": (
                DEFAULT_HIGH_REASONING_STREAMING_TIMEOUT if extended else DEFAULT_STREAMING_TIMEOUT
            )
        }
    )
    result.model_fields_set.discard("streaming_timeout")
    return result
