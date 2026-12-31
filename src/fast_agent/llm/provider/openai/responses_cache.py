"""Persisted Responses cache state; no provider input-index cache.

Assistant channels survive history copies and session serialization. Each records
the effective effort and response format of that request (the API reports only the
request-level baseline).
"""

from collections.abc import Callable
from typing import Any

from mcp_types import TextContent
from openai.types.responses import ResponseReasoningDeadline
from pydantic import BaseModel, Field

from fast_agent.core.exceptions import ModelConfigError
from fast_agent.history.turns import is_request_continuation, is_turn_continuation, is_user_prompt
from fast_agent.llm.model_database import GPT_63_ASTRA_MODEL
from fast_agent.llm.provider.openai.codex_persistent import (
    PersistentStep,
    persistent_context,
    wire_effort,
)
from fast_agent.llm.provider.openai.responses_persistent import (
    hosted_reasoning,
    output_items,
    replay_output,
    validate_persistent_overrides,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import PERSISTENT_REQUIREMENT
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.types.llm_stop_reason import LlmStopReason

CACHE_STATE_CHANNEL = "fast-agent-responses-cache-state"
# Original Astra uses a separate checkpoint replay path on Copilot.
ASTRA_MODEL = "gpt-6-astra"
# Responses/Codex models supporting prefix-preserving configuration updates.
# 6.3 Astra: verified on the Responses API; advertised by the Codex model catalog.
EFFORT_UPDATE_MODELS = (ASTRA_MODEL, "gpt-6.2-astra", "gpt-6.2-sol", GPT_63_ASTRA_MODEL)
# Copilot forwards effort and format updates on GPT-6.2 Astra/Sol and GPT-6.3 Astra.
COPILOT_UPDATE_MODELS = ("gpt-6.2-astra", "gpt-6.2-sol", GPT_63_ASTRA_MODEL)
TEXT_FORMAT: dict[str, Any] = {"type": "text"}
# Format updates accept only these; other formats stay request-level.
_UPDATABLE_FORMATS = ("json_schema", "text")


class ResponsesCacheState(BaseModel):
    model: str
    key: str
    effort: str | None = None
    text_format: dict[str, Any] | None = None
    """Response format set by configuration updates; ``None`` is plain text."""
    persistent: PersistentStep | None = Field(default=None, exclude_if=lambda value: value is None)
    provider: Provider | None = Field(default=None, exclude_if=lambda value: value is None)
    # The first response with the deadline can be compacted out of a tool loop.
    deadline: ResponseReasoningDeadline | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def attach(self, message: PromptMessageExtended) -> None:
        if self.provider is Provider.RESPONSES and self.effort == "persistent":
            for item in output_items(message):
                if item["type"] == "reasoning_deadline":
                    self.deadline = ResponseReasoningDeadline.model_validate(item)
        message.channels = {
            **(message.channels or {}),
            CACHE_STATE_CHANNEL: [TextContent(type="text", text=self.model_dump_json())],
        }


def read_cache_state(message: PromptMessageExtended) -> ResponsesCacheState | None:
    for block in (message.channels or {}).get(CACHE_STATE_CHANNEL, ()):
        if isinstance(block, TextContent):
            state = ResponsesCacheState.model_validate_json(block.text)
            if state.provider is None and state.effort == "persistent":
                # Sessions predating hosted Persistent used the Codex clock.
                state.provider = Provider.CODEX_RESPONSES
            return state
    return None


def requested_model(params: RequestParams) -> object:
    """The request's model: a ``metadata["model"]`` override, else ``params.model``."""
    return (params.metadata or {}).get("model") or params.model


def requested_astra_effort(params: RequestParams, default_effort: str | None) -> str:
    """Desired Astra effort: ``metadata["reasoning"]["effort"]``, else the default."""
    reasoning = (params.metadata or {}).get("reasoning", {})
    if not isinstance(reasoning, dict):
        raise ModelConfigError("Astra reasoning must be an object")
    effort = reasoning.get("effort", default_effort)
    if effort not in ("low", "medium", "high", "xhigh", "max"):
        raise ModelConfigError("Astra reasoning effort must be low, medium, high, xhigh or max")
    return effort


def prepare_cached_request(
    messages: list[PromptMessageExtended],
    params: RequestParams,
    *,
    key: str,
    default_effort: str | None,
    convert: Callable[[PromptMessageExtended], list[dict[str, Any]]],
    text_format: dict[str, Any] | None = None,
    provider: Provider = Provider.RESPONSES,
) -> tuple[list[dict[str, Any]], ResponsesCacheState, RequestParams]:
    """Build cached input; ``text_format`` is the request's normalized response format.

    For configuration-update models a JSON schema is sent as an update and removed from
    the returned params, so the request-level ``text.format`` never changes.
    """
    metadata = dict(params.metadata or {})
    model = requested_model(params)
    if not isinstance(model, str):
        raise ModelConfigError("Responses cache state requires a model")
    extra = metadata.get("extra_body")
    if (
        isinstance(extra, dict)
        and "model" in extra
        and (model in EFFORT_UPDATE_MODELS or extra["model"] in EFFORT_UPDATE_MODELS)
    ):
        raise ModelConfigError("Set model directly in metadata, not extra_body")
    effort = None
    managed_format = None
    if default_effort == "persistent" and (
        model != GPT_63_ASTRA_MODEL
        or provider not in {Provider.RESPONSES, Provider.CODEX_RESPONSES}
    ):
        raise ModelConfigError(PERSISTENT_REQUIREMENT)
    validate_persistent_overrides(
        metadata, hosted=provider is Provider.RESPONSES and default_effort == "persistent"
    )
    if model in EFFORT_UPDATE_MODELS:
        validate_cache_overrides(metadata)
        if default_effort == "persistent":
            reasoning = metadata.get("reasoning", {})
            if (
                not isinstance(reasoning, dict)
                or "effort" in reasoning
                or "experimental" in reasoning
            ):
                raise ModelConfigError(
                    "Persistent reasoning cannot be combined with a reasoning override."
                )
            effort = default_effort
        else:
            effort = requested_astra_effort(params, default_effort)
        if text_format is None or text_format.get("type") in _UPDATABLE_FORMATS:
            managed_format = text_format or TEXT_FORMAT
    items, state, baseline = prepare_cached_input(
        messages,
        model=model,
        key=key,
        effort=effort,
        convert=convert,
        text_format=managed_format,
        provider=provider,
    )
    metadata.setdefault("prompt_cache_key", state.key)
    if not isinstance(metadata["prompt_cache_key"], str):
        raise ModelConfigError("Responses prompt_cache_key must be a string")
    state.key = metadata["prompt_cache_key"]
    if baseline is not None:
        metadata["reasoning"] = {
            "summary": "auto",
            **metadata.get("reasoning", {}),
            **(
                hosted_reasoning()
                if provider is Provider.RESPONSES and baseline == "persistent"
                else {
                    "effort": wire_effort(baseline)
                    if provider is Provider.CODEX_RESPONSES
                    else baseline
                }
            ),
        }
    update: dict[str, Any] = {"metadata": metadata}
    if managed_format is not None:
        update["response_format"] = None
    return items, state, params.model_copy(update=update)


def prepare_cached_input(
    messages: list[PromptMessageExtended],
    *,
    model: str,
    key: str,
    effort: str | None,
    convert: Callable[[PromptMessageExtended], list[dict[str, Any]]],
    text_format: dict[str, Any] | None = None,
    provider: Provider = Provider.RESPONSES,
) -> tuple[list[dict[str, Any]], ResponsesCacheState, str | None]:
    """Replay configuration updates, using surviving history as the baseline.

    Only models supporting configuration updates supply effort. Changes between fixed
    efforts take effect at the next user message. Entering or leaving Persistent may
    also take effect after tool results. A ``text_format`` enables format updates:
    a format change is placed before the user message, or appended after tool results
    when it changes mid-turn (deferred structured output), so it never edits the prefix.
    """
    states = [read_cache_state(message) for message in messages]
    foreign = {
        index
        for index, state in enumerate(states)
        if state and state.provider is not None and state.provider is not provider
    }
    codex = provider is Provider.CODEX_RESPONSES and model == GPT_63_ASTRA_MODEL
    hosted = provider is Provider.RESPONSES and effort == "persistent"
    if model == GPT_63_ASTRA_MODEL:
        # A change of route or entering/leaving hosted mode needs a fresh baseline:
        # a clock cannot coexist with fixed effort, nor travel to a different gateway.
        for index in range(len(states) - 1, -1, -1):
            prior = states[index]
            if not prior:
                continue
            if index in foreign or (not codex and (prior.effort == "persistent") != hosted):
                states[: index + 1] = [None] * (index + 1)
                break
    matching = [state for state in states if state and state.model == model]
    first = matching[0] if matching else None
    if matching:
        key = matching[-1].key
    baseline = first.effort if first and effort is not None else effort
    effective = baseline
    # Explicit compaction reverts to the request-level (plain text) format.
    effective_format = TEXT_FORMAT
    # A checkpoint requires a fresh update at the next prompt, but doesn't
    # change the mode of a retained tool exchange.
    restate_effort = False
    items: list[dict[str, Any]] = []
    previous: PersistentStep | None = None
    deadline = None
    unfinished = False

    def configure(response: int | None, *, at_prompt: bool) -> None:
        """Apply the settings recorded by the answering assistant, or this request's."""
        nonlocal effective, effective_format, restate_effort, unfinished
        desired = effective
        desired_format = effective_format
        if response == len(messages):
            desired = effort
            desired_format = text_format or effective_format
        elif response is not None:
            state = states[response]
            if state and state.model == model:
                desired = state.effort or effective
                desired_format = state.text_format or TEXT_FORMAT

        # Mid-turn, only entering or leaving Persistent can change effort.
        if at_prompt:
            send_effort = restate_effort or desired != effective
        else:
            send_effort = desired != effective and "persistent" in (effective, desired)

        update: dict[str, Any] = {}
        # A normal new turn gets turn_start automatically. Only renew explicitly
        # for a new prompt after unfinished work, *after* any merged tool results.
        if hosted and at_prompt and unfinished and deadline:
            update["reasoning"] = hosted_reasoning()
            unfinished = False
        elif not hosted and send_effort and effort is not None and desired is not None:
            update["reasoning"] = {"effort": wire_effort(desired) if codex else desired}
            effective = desired
            restate_effort = False
        if text_format is not None and desired_format != effective_format:
            update["text"] = {"format": desired_format}
            effective_format = desired_format
        if update:
            items.append({"type": "configuration_update", **update})

    for index, message in enumerate(messages):
        converted = convert(message)
        if index in foreign:
            # Preserve visible history and tool exchanges, not another route's reasoning.
            converted = [item for item in converted if item.get("type") != "reasoning"]
        recorded = states[index]
        if recorded and recorded.model == model:
            if codex:
                items.extend(persistent_context(previous, recorded.persistent))
                previous = recorded.persistent
            if hosted:
                converted = replay_output(message, converted)
                if recorded.deadline and recorded.deadline != deadline:
                    if message.role == "assistant":
                        # A retained step may be the only surviving copy. Restore
                        # it after the retained prompt, before any new output.
                        deadline = recorded.deadline
                        if not any(item.get("id") == deadline.id for item in converted):
                            converted.insert(0, deadline.model_dump())
                    elif index + 1 < len(messages) and is_turn_continuation(messages[index + 1]):
                        # No retained assistant between a checkpoint and its result.
                        deadline = recorded.deadline
                        converted.append(deadline.model_dump())
                unfinished = message.stop_reason in {
                    LlmStopReason.TOOL_USE,
                    LlmStopReason.CONTINUE,
                    LlmStopReason.TIMEOUT,
                    LlmStopReason.CANCELLED,
                    LlmStopReason.ERROR,
                }
        if any(item.get("type") == "compaction" for item in converted):
            restate_effort = True
            effective_format = TEXT_FORMAT
        if (effort is not None or text_format is not None) and is_user_prompt(message):
            response = _response_index(messages, index)
            for item in converted:
                if item.get("role") == "user":
                    configure(response, at_prompt=True)
                items.append(item)
            continue

        # Tool outputs, media and queued steering can form a single request.
        # Apply changes once, after the last item and before the reply.
        items.extend(converted)
        if is_turn_continuation(message) and (
            index + 1 == len(messages) or messages[index + 1].role == "assistant"
        ):
            configure(index + 1, at_prompt=False)

    continuing = is_request_continuation(messages)
    step = None
    if (
        codex
        and messages
        and (messages[-1].role == "user" or continuing)
        and (not items or items[-1].get("type") != "compaction_trigger")
    ):
        if effective == "persistent":
            step = PersistentStep.start(previous if continuing else None)
        items.extend(persistent_context(previous, step))
    state = ResponsesCacheState(
        model=model,
        key=key,
        effort=effective,
        persistent=step,
        provider=provider if model == GPT_63_ASTRA_MODEL else None,
        deadline=deadline,
        text_format=None if effective_format == TEXT_FORMAT else effective_format,
    )
    return items, state, baseline


def _response_index(messages: list[PromptMessageExtended], index: int) -> int | None:
    """The assistant answering the user turn at ``index``; ``len(messages)`` for this
    request, or ``None`` when another user turn intervenes (unannotated history)."""
    for following in range(index + 1, len(messages)):
        if messages[following].role == "assistant":
            return following
        if is_user_prompt(messages[following]):
            return None
    return len(messages)


def validate_cache_overrides(metadata: dict[str, Any]) -> None:
    """Reject overrides that bypass the managed history or rewrite its prefix."""
    for source in (metadata, metadata.get("extra_body", {})):
        if not isinstance(source, dict):
            raise ModelConfigError("Responses extra_body must be an object")
        if any(name in source for name in ("input", "previous_response_id")):
            raise ModelConfigError(
                "Managed Astra effort updates require fast-agent message history"
            )
        if source.get("truncation") not in (None, "disabled") or source.get("context_management"):
            raise ModelConfigError(
                "Astra effort updates cannot use automatic truncation or compaction"
            )
        reasoning = source.get("reasoning", {})
        if isinstance(reasoning, dict) and reasoning.get("mode") not in (None, "standard"):
            raise ModelConfigError("Astra effort updates require standard single-agent mode")
        multi_agent = source.get("multi_agent", {})
        if not isinstance(multi_agent, dict) or multi_agent.get("enabled"):
            raise ModelConfigError("Astra effort updates require standard single-agent mode")
    extra = metadata.get("extra_body", {})
    if any(name in extra for name in ("reasoning", "prompt_cache_key", "model")):
        raise ModelConfigError(
            "Set reasoning, prompt_cache_key and model directly in metadata, not extra_body"
        )
