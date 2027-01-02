"""Canonical provider-neutral token usage and provider translation."""

from __future__ import annotations

import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    Field,
    JsonValue,
    PrivateAttr,
    ValidationInfo,
    computed_field,
    field_validator,
    model_validator,
)

import fast_agent.trace as trace
from fast_agent.core.logging.json_serializer import snapshot_json_value
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.response_telemetry import RequestTimingCapture

if TYPE_CHECKING:
    from anthropic.types.beta import BetaCompactionIterationUsage, BetaIterationsUsage
    from anthropic.types.beta import BetaUsage as AnthropicUsage
    from google.genai.types import GenerateContentResponseUsageMetadata, UsageMetadata
    from openai.types.completion_usage import CompletionUsage
    from openai.types.responses.response_usage import ResponseUsage

    from fast_agent.llm.provider.request_images import ImageFitReport
    from fast_agent.llm.repetition import RepetitionGuard
    from fast_agent.trace.staging import Link


TokenCount = Annotated[int, Field(ge=0)]
CostUsd = Annotated[float, Field(ge=0)]


class CharacterUsage(BaseModel):
    """Operational character telemetry for synthetic fast-agent providers."""

    input_characters: TokenCount
    output_characters: TokenCount
    model_type: str
    tool_calls: TokenCount = 0
    delay_seconds: Annotated[float, Field(ge=0)] = 0.0


class PromptTokenUsage(BaseModel):
    """Complete prompt usage and provider-observed prompt partitions."""

    total: TokenCount | None = None
    uncached: TokenCount | None = None
    cache_read: TokenCount | None = None
    cache_write: TokenCount | None = None
    tool_use: TokenCount | None = None

    @model_validator(mode="after")
    def validate_subsets(self) -> PromptTokenUsage:
        if self.total is None:
            return self
        for name in ("uncached", "cache_read", "cache_write", "tool_use"):
            value = getattr(self, name)
            if value is not None and value > self.total:
                raise ValueError(f"prompt.{name} exceeds prompt.total")
        return self


class CompletionTokenUsage(BaseModel):
    """Complete generated usage and provider-observed output subsets."""

    total: TokenCount | None = None
    reasoning: TokenCount | None = None

    @model_validator(mode="after")
    def validate_subsets(self) -> CompletionTokenUsage:
        if self.total is not None and self.reasoning is not None and self.reasoning > self.total:
            raise ValueError("completion.reasoning exceeds completion.total")
        return self


class UsageSchema(StrEnum):
    ANTHROPIC = "anthropic"
    OPENAI_CHAT = "openai-chat"
    OPENAI_RESPONSES = "openai-responses"
    OPENAI_RESPONSES_COMPATIBLE = "openai-responses-compatible"
    GOOGLE_GENERATE_CONTENT = "google-generate-content"
    BEDROCK = "bedrock"


DurationMs = Annotated[float, Field(ge=0)]


class InferenceTiming(BaseModel):
    """Client-observed latency for the request that produced a provider attempt."""

    duration_ms: DurationMs
    ttft_ms: DurationMs | None = None
    """First streamed activity: reasoning, text, or tool-call start."""
    time_to_response_ms: DurationMs | None = None
    """First non-reasoning activity: text or tool-call start."""


class TurnUsage(BaseModel):
    """Canonical usage observation for one completed provider inference."""

    _merged_subagent: bool = PrivateAttr(default=False)

    @property
    def merged_subagent(self) -> bool:
        """A copy in a parent's total, not an inference on the parent's context."""
        return self._merged_subagent

    provider: Provider
    upstream_provider: str | None = None
    usage_schema: UsageSchema
    model: str
    prompt: PromptTokenUsage
    completion: CompletionTokenUsage
    tool_calls: TokenCount = 0
    reasoning_effort: str | None = None
    requested_service_tier: str | None = None
    service_tier: str | None = None
    cost_usd: CostUsd | None = None
    cost_is_approx: bool = Field(default=False, exclude_if=lambda value: not value)
    """The source represents list-price usage, not a billed amount."""
    discarded: bool = Field(default=False, exclude_if=lambda value: not value)
    """Billed response discarded before completion; never advances conversation context."""
    timestamp: float | None = Field(default_factory=time.time)
    """Completion time; None for restored history with no recorded wall clock."""
    timing: InferenceTiming | None = None
    """Set on the final attempt of each request; failed retries leave it unset."""
    raw_usage: JsonValue = None
    context_tokens: TokenCount | None = None
    """Tokens occupying the context window after this inference, when the provider
    reports it separately from billed totals (e.g. server-side iterations).
    None falls back to ``total``; zero suppresses that fallback when a compaction-only
    response provides no observation of the resumed context."""

    @field_validator("provider", mode="before")
    @classmethod
    def normalize_retired_provider(cls, value: object) -> object:
        # Preserve readability of persisted usage records from retired providers.
        if value == "googleoai":
            return Provider.GOOGLE
        return value

    @field_validator("raw_usage", mode="before")
    @classmethod
    def snapshot_raw_usage(cls, value: object | None, info: ValidationInfo) -> object:
        # The JSON parser already detached the entire tree. Still validate it
        # as JsonValue, but don't walk it again looking for live SDK objects.
        if info.mode == "json":
            return value
        return snapshot_json_value(value)

    @model_validator(mode="after")
    def validate_provider_contract(self) -> TurnUsage:
        if self.usage_schema is not UsageSchema.ANTHROPIC:
            return self
        values = (
            self.prompt.uncached,
            self.prompt.cache_read,
            self.prompt.cache_write,
        )
        if self.prompt.total is not None and all(value is not None for value in values):
            known_values = [value for value in values if value is not None]
            if self.prompt.total != sum(known_values):
                raise ValueError("Anthropic prompt total does not equal its partitions")
        return self

    @computed_field
    @property
    def total(self) -> int | None:
        if self.prompt.total is None or self.completion.total is None:
            return None
        return self.prompt.total + self.completion.total

    @property
    def effective_context_tokens(self) -> int | None:
        """Use the provider's context measurement, including an explicit zero."""
        return self.context_tokens if self.context_tokens is not None else self.total


@dataclass(frozen=True, slots=True)
class UsageLedger:
    """Named explanatory subset of a top-level user turn's provider attempts."""

    label: str
    attempts: tuple[TurnUsage, ...]


@dataclass(frozen=True, slots=True)
class UserTurnUsage:
    """Immutable provider-attempt snapshot for one top-level user turn."""

    agent_name: str
    attempts: tuple[TurnUsage, ...]
    ledgers: tuple[UsageLedger, ...] = ()


class UsageSummary(BaseModel):
    """Complete-data aggregate of canonical usage observations."""

    prompt: PromptTokenUsage
    completion: CompletionTokenUsage
    provider_attempts: TokenCount
    tool_calls: TokenCount

    @computed_field
    @property
    def total(self) -> int | None:
        if self.prompt.total is None or self.completion.total is None:
            return None
        return self.prompt.total + self.completion.total


class UsageReport(BaseModel):
    """Usage for one outward inference, including every provider attempt."""

    schema_version: Literal["fast-agent.usage/v2"] = Field(
        default="fast-agent.usage/v2",
        alias="schema",
    )
    provider_attempts: list[TurnUsage] = Field(min_length=1)

    def to_payload(self) -> dict[str, object]:
        """Serialize the canonical report using its wire-format field names."""

        return self.model_dump(mode="json", by_alias=True)

    @property
    def final_attempt(self) -> TurnUsage:
        """The provider attempt whose token count represents current context."""

        return self.provider_attempts[-1]

    @property
    def consumed(self) -> UsageSummary:
        """Aggregate provider consumption across all attempts."""

        return summarize_usage(self.provider_attempts)


def _complete_sum(values: list[int | None]) -> int | None:
    if not values or any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def summarize_usage(attempts: Sequence[TurnUsage]) -> UsageSummary:
    """Aggregate canonical provider attempts using complete-data semantics."""

    return UsageSummary(
        prompt=PromptTokenUsage(
            total=_complete_sum([attempt.prompt.total for attempt in attempts]),
            uncached=_complete_sum([attempt.prompt.uncached for attempt in attempts]),
            cache_read=_complete_sum([attempt.prompt.cache_read for attempt in attempts]),
            cache_write=_complete_sum([attempt.prompt.cache_write for attempt in attempts]),
            tool_use=_complete_sum([attempt.prompt.tool_use for attempt in attempts]),
        ),
        completion=CompletionTokenUsage(
            total=_complete_sum([attempt.completion.total for attempt in attempts]),
            reasoning=_complete_sum([attempt.completion.reasoning for attempt in attempts]),
        ),
        provider_attempts=len(attempts),
        tool_calls=sum(attempt.tool_calls for attempt in attempts),
    )


def _validated_provider_total(
    reported: int,
    prompt_total: int,
    completion_total: int,
    *,
    schema: UsageSchema,
) -> None:
    if reported != prompt_total + completion_total:
        raise ValueError(f"{schema} reported total does not equal prompt plus completion")


def usage_from_anthropic(
    usage: AnthropicUsage,
    *,
    provider: Provider,
    model: str,
) -> TurnUsage:
    """Translate Anthropic's disjoint prompt partitions.

    Server-side compaction iterations are billed but excluded from the top-level
    fields, so they are folded into the totals here. Context size comes from the
    last ``message`` iteration, as the API documents for iterated responses.
    """

    iterations = usage.iterations or []
    compactions = _anthropic_compaction_iterations(iterations)
    uncached = usage.input_tokens + sum(item.input_tokens for item in compactions)
    output_tokens = usage.output_tokens + sum(item.output_tokens for item in compactions)
    cache_read = usage.cache_read_input_tokens
    cache_write = usage.cache_creation_input_tokens
    if cache_read is not None:
        cache_read += sum(item.cache_read_input_tokens for item in compactions)
    if cache_write is not None:
        cache_write += sum(item.cache_creation_input_tokens for item in compactions)
    prompt_total = (
        uncached + cache_read + cache_write
        if cache_read is not None and cache_write is not None
        else None
    )
    output_details = usage.output_tokens_details
    return TurnUsage(
        provider=provider,
        usage_schema=UsageSchema.ANTHROPIC,
        model=model,
        prompt=PromptTokenUsage(
            total=prompt_total,
            uncached=uncached,
            cache_read=cache_read,
            cache_write=cache_write,
        ),
        completion=CompletionTokenUsage(
            total=output_tokens,
            reasoning=(output_details.thinking_tokens if output_details is not None else None),
        ),
        service_tier=usage.service_tier,
        raw_usage=snapshot_json_value(usage),
        context_tokens=_anthropic_context_tokens(iterations),
    )


def _anthropic_compaction_iterations(
    iterations: BetaIterationsUsage,
) -> list[BetaCompactionIterationUsage]:
    return [item for item in iterations if item.type == "compaction"]


def _anthropic_context_tokens(iterations: BetaIterationsUsage) -> int | None:
    """Context size from the last sampling iteration, excluding compaction billing.

    None allows the usual billed-total fallback when no compaction occurred.
    Zero means compaction-only: no resumed context was observed, so do not fall back.
    """
    if not _anthropic_compaction_iterations(iterations):
        return None
    for item in reversed(iterations):
        if item.type == "message":
            return (
                item.input_tokens
                + item.cache_read_input_tokens
                + item.cache_creation_input_tokens
                + item.output_tokens
            )
    # An on-demand compaction response has no sampling iteration: no context observed.
    return 0


def usage_from_openai_chat(
    usage: CompletionUsage,
    *,
    provider: Provider,
    model: str,
    upstream_provider: str | None = None,
    cost_usd: float | None = None,
) -> TurnUsage:
    """Translate OpenAI Chat Completions subset semantics."""

    _validated_provider_total(
        usage.total_tokens,
        usage.prompt_tokens,
        usage.completion_tokens,
        schema=UsageSchema.OPENAI_CHAT,
    )
    prompt_details = usage.prompt_tokens_details
    completion_details = usage.completion_tokens_details
    cache_read = prompt_details.cached_tokens if prompt_details is not None else None
    if cache_read is None and usage.model_extra:
        raw_cached_tokens = usage.model_extra.get("cached_tokens")
        if isinstance(raw_cached_tokens, int):
            cache_read = raw_cached_tokens
    reasoning = completion_details.reasoning_tokens if completion_details is not None else None
    if reasoning is None and usage.model_extra:
        raw_reasoning_tokens = usage.model_extra.get("reasoning_tokens")
        if isinstance(raw_reasoning_tokens, int) and not isinstance(raw_reasoning_tokens, bool):
            reasoning = raw_reasoning_tokens
    # HF can report more reasoning tokens than completion tokens (Glimmer on
    # DeepInfra). Keep the validated totals, cost and raw usage, not a made-up split.
    if (
        provider is Provider.HUGGINGFACE
        and reasoning is not None
        and reasoning > usage.completion_tokens
    ):
        reasoning = None
    return TurnUsage(
        provider=provider,
        upstream_provider=upstream_provider,
        usage_schema=UsageSchema.OPENAI_CHAT,
        model=model,
        prompt=PromptTokenUsage(
            total=usage.prompt_tokens,
            cache_read=cache_read,
            cache_write=(prompt_details.cache_write_tokens if prompt_details is not None else None),
        ),
        completion=CompletionTokenUsage(
            total=usage.completion_tokens,
            reasoning=reasoning,
        ),
        cost_usd=cost_usd,
        raw_usage=snapshot_json_value(usage),
    )


def usage_from_openai_responses(
    usage: ResponseUsage,
    *,
    provider: Provider,
    model: str,
    upstream_provider: str | None = None,
) -> TurnUsage:
    """Translate SDK responses and sparse WebSocket usage frames."""

    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)

    _validated_provider_total(
        usage.total_tokens,
        usage.input_tokens,
        usage.output_tokens,
        schema=UsageSchema.OPENAI_RESPONSES,
    )
    return TurnUsage(
        provider=provider,
        upstream_provider=upstream_provider,
        usage_schema=UsageSchema.OPENAI_RESPONSES,
        model=model,
        prompt=PromptTokenUsage(
            total=usage.input_tokens,
            cache_read=getattr(input_details, "cached_tokens", None),
            cache_write=getattr(input_details, "cache_write_tokens", None),
        ),
        completion=CompletionTokenUsage(
            total=usage.output_tokens,
            reasoning=getattr(output_details, "reasoning_tokens", None),
        ),
        raw_usage=snapshot_json_value(usage),
    )


def _optional_count(mapping: Mapping[str, object], key: str) -> TokenCount | None:
    value = mapping.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a nonnegative integer or null")
    return value


def _usage_details(usage: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = usage.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be an object or null")
    return {str(name): item for name, item in value.items()}


def usage_from_responses_compatible(
    usage: Mapping[str, object],
    *,
    provider: Provider,
    model: str,
) -> TurnUsage:
    """Translate Responses-compatible usage without inventing omitted details."""

    input_details = _usage_details(usage, "input_tokens_details")
    output_details = _usage_details(usage, "output_tokens_details")
    input_total = _optional_count(usage, "input_tokens")
    output_total = _optional_count(usage, "output_tokens")
    reported_total = _optional_count(usage, "total_tokens")
    if reported_total is not None and input_total is not None and output_total is not None:
        _validated_provider_total(
            reported_total,
            input_total,
            output_total,
            schema=UsageSchema.OPENAI_RESPONSES_COMPATIBLE,
        )
    return TurnUsage(
        provider=provider,
        usage_schema=UsageSchema.OPENAI_RESPONSES_COMPATIBLE,
        model=model,
        prompt=PromptTokenUsage(
            total=input_total,
            cache_read=_optional_count(input_details, "cached_tokens"),
            cache_write=_optional_count(input_details, "cache_write_tokens"),
        ),
        completion=CompletionTokenUsage(
            total=output_total,
            reasoning=_optional_count(output_details, "reasoning_tokens"),
        ),
        raw_usage=snapshot_json_value(usage),
    )


def _google_completion_total(
    *,
    prompt: int | None,
    visible: int | None,
    thoughts: int | None,
    provider_total: int | None,
) -> int | None:
    if visible is not None and thoughts is not None:
        return visible + thoughts
    if prompt is not None and provider_total is not None and provider_total >= prompt:
        return provider_total - prompt
    return None


def _usage_from_google(
    usage: GenerateContentResponseUsageMetadata | UsageMetadata,
    *,
    visible: int | None,
    model: str,
    provider: Provider = Provider.GOOGLE,
) -> TurnUsage:
    # Developer API reports serviceTier directly; Vertex may only report trafficType.
    service_tier = usage.service_tier.value if usage.service_tier is not None else None
    if service_tier in (None, "unspecified"):
        service_tier = {
            "ON_DEMAND_FLEX": "flex",
            "ON_DEMAND_PRIORITY": "priority",
            "ON_DEMAND": "standard",
        }.get(usage.traffic_type.value if usage.traffic_type is not None else "")

    prompt = usage.prompt_token_count
    tool_use = usage.tool_use_prompt_token_count
    thoughts = usage.thoughts_token_count
    provider_total = usage.total_token_count
    # Google reports tool-use prompt tokens separately from prompt_token_count,
    # while total_token_count includes them. We have not observed a nonzero
    # value in captured responses yet; the synthetic contract test covers it.
    prompt_total = prompt + tool_use if prompt is not None and tool_use is not None else prompt
    completion_total = _google_completion_total(
        prompt=prompt_total,
        visible=visible,
        thoughts=thoughts,
        provider_total=provider_total,
    )
    if (
        provider_total is not None
        and prompt_total is not None
        and completion_total is not None
        and provider_total != prompt_total + completion_total
    ):
        raise ValueError("Google reported total does not equal prompt plus completion")
    return TurnUsage(
        provider=provider,
        usage_schema=UsageSchema.GOOGLE_GENERATE_CONTENT,
        model=model,
        prompt=PromptTokenUsage(
            total=prompt_total,
            cache_read=usage.cached_content_token_count,
            tool_use=tool_use,
        ),
        completion=CompletionTokenUsage(total=completion_total, reasoning=thoughts),
        service_tier=service_tier,
        raw_usage=snapshot_json_value(usage),
    )


def usage_from_google_generate_content(
    usage: GenerateContentResponseUsageMetadata,
    *,
    model: str,
    provider: Provider = Provider.GOOGLE,
) -> TurnUsage:
    return _usage_from_google(
        usage, visible=usage.candidates_token_count, model=model, provider=provider
    )


def usage_from_google_usage_metadata(
    usage: UsageMetadata,
    *,
    model: str,
) -> TurnUsage:
    return _usage_from_google(usage, visible=usage.response_token_count, model=model)


def usage_from_openai_compatible(
    usage: Mapping[str, object],
    *,
    provider: Provider,
    model: str,
    upstream_provider: str | None = None,
) -> TurnUsage:
    """Decode a genuinely dynamic OpenAI Chat-compatible usage payload."""

    prompt_total = _optional_count(usage, "prompt_tokens")
    completion_total = _optional_count(usage, "completion_tokens")
    reported_total = _optional_count(usage, "total_tokens")
    if reported_total is not None and prompt_total is not None and completion_total is not None:
        _validated_provider_total(
            reported_total,
            prompt_total,
            completion_total,
            schema=UsageSchema.OPENAI_CHAT,
        )
    prompt_details = _usage_details(usage, "prompt_tokens_details")
    completion_details = _usage_details(usage, "completion_tokens_details")
    return TurnUsage(
        provider=provider,
        upstream_provider=upstream_provider,
        usage_schema=UsageSchema.OPENAI_CHAT,
        model=model,
        prompt=PromptTokenUsage(
            total=prompt_total,
            cache_read=_optional_count(prompt_details, "cached_tokens"),
            cache_write=_optional_count(prompt_details, "cache_write_tokens"),
        ),
        completion=CompletionTokenUsage(
            total=completion_total,
            reasoning=_optional_count(completion_details, "reasoning_tokens"),
        ),
        raw_usage=snapshot_json_value(usage),
    )


def usage_from_bedrock(
    usage: Mapping[str, object],
    *,
    model: str,
) -> TurnUsage:
    """Translate fast-agent's normalized Bedrock response usage."""

    input_value = usage.get("input_tokens")
    output_value = usage.get("output_tokens")
    input_tokens = (
        input_value if isinstance(input_value, int) and not isinstance(input_value, bool) else None
    )
    output_tokens = (
        output_value
        if isinstance(output_value, int) and not isinstance(output_value, bool)
        else None
    )
    return TurnUsage(
        provider=Provider.BEDROCK,
        usage_schema=UsageSchema.BEDROCK,
        model=model,
        prompt=PromptTokenUsage(total=input_tokens),
        completion=CompletionTokenUsage(total=output_tokens),
        raw_usage=snapshot_json_value(usage),
    )


class UsageAccumulator(BaseModel):
    """Accumulate canonical turns and operational context state."""

    turns: list[TurnUsage] = Field(default_factory=list)
    model: str | None = None
    last_cache_activity_time: float | None = None
    _context_window_size: int | None = PrivateAttr(default=None)
    _context_estimate: int | None = PrivateAttr(default=None)

    def set_context_window_size(self, value: int | None) -> None:
        self._context_window_size = value

    def set_context_estimate(self, value: int | None) -> None:
        self._context_estimate = value

    def reset(self) -> None:
        self.turns = []
        self.model = None
        self.last_cache_activity_time = None
        self._context_estimate = None

    @contextmanager
    def capture_request(self, model: str | None) -> Generator[RequestUsage]:
        """Collect the same turn objects, without including concurrent or nested requests."""
        request = RequestUsage(self, model, UsageAccumulator())
        token = _request_usage.set(request)
        try:
            yield request
        finally:
            _request_usage.reset(token)

    def current_request(self) -> RequestUsage | None:
        request = _request_usage.get()
        return request if request is not None and request.source is self else None

    def add_subagent_turn(self, turn: TurnUsage, subtotal: UsageAccumulator) -> None:
        """Include delegated spend in totals, not in context or active request metrics."""
        merged = turn.model_copy(deep=True)
        merged._merged_subagent = True
        self.turns.append(merged)
        direct = turn.model_copy(deep=True)
        direct._merged_subagent = False
        subtotal.add_turn(direct)

    def add_turn(self, turn: TurnUsage) -> None:
        if not turn.discarded:
            self._context_estimate = None
        self.turns.append(turn)
        if request := self.current_request():
            if request.pending is None and request.current_turn is None:
                request.observe(turn, partial=False)
            if request.attempt_clock is not None:
                request.receipt_times.append(trace.timestamp())
            request.usage.turns.append(turn)
            request.pending = None
            request.partial = False
        if self.model is None:
            self.model = turn.model
        if (turn.prompt.cache_read or 0) > 0 or (turn.prompt.cache_write or 0) > 0:
            self.last_cache_activity_time = turn.timestamp

    def record_timing(self, timing: InferenceTiming, *, start_index: int) -> None:
        """Attach request timing to the final attempt recorded since ``start_index``."""
        if len(self.turns) > start_index:
            self.turns[-1].timing = timing

    @property
    def summary(self) -> UsageSummary:
        return summarize_usage(self.turns)

    @computed_field
    @property
    def current_context_tokens(self) -> int | None:
        if self._context_estimate is not None:
            return self._context_estimate
        for turn in reversed(self.turns):
            if not turn.discarded and not turn.merged_subagent:
                return turn.effective_context_tokens
        return None

    @computed_field
    @property
    def context_window_size(self) -> int | None:
        if self._context_window_size is not None:
            return self._context_window_size
        return ModelDatabase.get_context_window(self.model) if self.model else None

    @computed_field
    @property
    def context_usage_percentage(self) -> float | None:
        current = self.current_context_tokens
        window = self.context_window_size
        if current is None or window is None or window <= 0:
            return None
        return (current / window) * 100

    def get_summary(self) -> dict[str, object]:
        """Return the canonical summary plus operational context metadata."""

        return {
            **self.summary.model_dump(mode="json"),
            "model": self.model,
            "current_context_tokens": self.current_context_tokens,
            "context_window_size": self.context_window_size,
            "context_usage_percentage": self.context_usage_percentage,
        }


@dataclass(slots=True)
class RequestUsage:
    """A request can include several billed completions as well as transport retries."""

    source: UsageAccumulator
    model: str | None
    usage: UsageAccumulator
    attempt_start: int = 0
    request_id: str = field(default_factory=lambda: uuid4().hex)
    attempt: int = 0
    response_id: str | None = None
    attempt_started_at: str | None = None
    attempt_clock: RequestTimingCapture | None = None
    receipt_times: list[str | None] = field(default_factory=list)
    pending: TurnUsage | None = None
    failure: BaseException | None = None
    partial: bool = False

    input_images: dict[str, int] | None = None
    withhold_media: bool = False
    converter_image_losses: int = 0
    image_links: tuple[Link | None, ...] = ()
    image_fit: "ImageFitReport | None" = None
    guard: "RepetitionGuard | None" = None

    def begin_attempt(self, *, dispatch: bool = True, cause: str = "original") -> None:
        """One identity across all snapshots and the terminal ATIF step."""
        self.attempt += 1
        self.input_images = None
        # In-place resend attempts reuse the converted payload. Only an
        # outer transport retry runs the converter again.
        if cause == "transport_retry":
            self.converter_image_losses = 0
        self.image_fit = None
        self.response_id = f"{self.request_id}:{self.attempt}"
        self.failure = None
        self.pending = None
        self.partial = False
        if self.guard:
            # The transport knows the actual send boundary after normalization and fitting.
            self.guard.cause = cause
            self.guard.dispatched = False
            self.guard.visible_match = None
            self.guard.stream_veto = "unobserved_stream"
            self.guard.length_trailer = None
            self.guard.length_recovery_skip = None
            dispatch = False
        self.attempt_started_at = trace.model_started(
            self.response_id, model=self.model, dispatch=dispatch
        )
        self.receipt_times.clear()
        if self.attempt_started_at is not None:
            self.attempt_clock = RequestTimingCapture(start_time=time.perf_counter())

    def guard_dispatched(self) -> None:
        if not self.guard or self.response_id is None:
            return
        self.guard.dispatched = True
        self.attempt_started_at = trace.model_started(
            self.response_id, model=self.model, dispatch=True
        )
        if self.attempt_started_at is not None:
            self.attempt_clock = RequestTimingCapture(start_time=time.perf_counter())
            trace.note(
                "repetition.dispatch",
                response_id=self.response_id,
                **self.guard.metadata(self.request_id, self.attempt, opening=True),
            )

    def observe(self, turn: TurnUsage, *, partial: bool) -> None:
        """Snapshots replace, never add. The final provider return takes precedence."""
        if self.response_id is None:
            return
        self.partial = partial
        self.pending = turn
        trace.model_progress(
            self.response_id,
            model=self.model,
            usage=turn,
            partial=partial,
            start_time=self.attempt_started_at,
        )

    def commit_pending(self) -> None:
        """Promote a final receipt even when normal finalization was interrupted.

        Partial snapshots remain trace evidence, not priceable history turns.
        """
        if self.pending is not None and not self.partial and self.current_turn is None:
            self.source.add_turn(
                self.pending.model_copy(update={"discarded": True, "raw_usage": None})
            )

    @property
    def current_turn(self) -> TurnUsage | None:
        if len(self.usage.turns) > self.attempt_start:
            return self.usage.turns[-1]
        return None


_request_usage: ContextVar[RequestUsage | None] = ContextVar("request_usage", default=None)


def current_inference() -> RequestUsage | None:
    """Context-local request for converters without an accumulator instance."""
    return _request_usage.get()


def create_character_usage(
    input_content: str,
    output_content: str,
    model_type: str,
    tool_calls: int = 0,
    delay_seconds: float = 0.0,
) -> CharacterUsage:
    return CharacterUsage(
        input_characters=len(input_content),
        output_characters=len(output_content),
        model_type=model_type,
        tool_calls=tool_calls,
        delay_seconds=delay_seconds,
    )


def last_turn_usage(
    usage_accumulator: UsageAccumulator | None,
    start_index: int | None,
) -> dict[str, int] | None:
    if usage_accumulator is None or not usage_accumulator.turns:
        return None
    turns = usage_accumulator.turns
    if start_index is not None and start_index >= len(turns):
        return None
    selected = turns[start_index:] if start_index is not None else [turns[-1]]
    prompt = _complete_sum([turn.prompt.total for turn in selected])
    completion = _complete_sum([turn.completion.total for turn in selected])
    if prompt is None or completion is None:
        return None
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "tool_calls": sum(turn.tool_calls for turn in selected),
    }
