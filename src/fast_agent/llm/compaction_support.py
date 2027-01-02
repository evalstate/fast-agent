"""How an LLM can compact conversation history.

The harness owns compaction policy (when to compact, which turns to keep,
archiving). Providers declare how the summarization step can be performed.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

from mcp_types import TextContent

from fast_agent.constants import FAST_AGENT_COMPACTION_CHANNEL

if TYPE_CHECKING:
    from mcp_types import ContentBlock

    from fast_agent.config import CompactionSettings
    from fast_agent.interfaces import FastAgentLLMProtocol
    from fast_agent.types import PromptMessageExtended


class CompactionStrategy(StrEnum):
    """Checkpoint strategies serialized in history metadata and ATIF."""

    SUMMARY = "summary"
    OPENAI_COMPACTION = "openai_compaction"


CompactionMode = Literal["native", "client"]
"""Model-string ``compaction=`` override: provider-native compaction, or fast-agent's
own summary. Unset means the route's default (``native_compaction`` setting)."""


class CompactionSupport(StrEnum):
    CLIENT = "client"
    """fast-agent summarizes the compact region with a side-channel LLM call."""

    ON_DEMAND = "on_demand"
    """fast-agent decides when; the provider produces a native compaction checkpoint."""

    IN_REQUEST = "in_request"
    """The provider compacts during normal requests; harness auto-compaction stands aside."""


@dataclass(frozen=True, slots=True)
class NativeCompaction:
    """A provider-produced checkpoint replacing the compacted region of history."""

    strategy: CompactionStrategy
    """Recorded in checkpoint metadata and ATIF, e.g. ``openai_compaction``."""

    request: str
    """Audit description of the compaction request (it has no prompt text)."""

    response: PromptMessageExtended
    """The provider response, carrying usage and timing channels."""

    checkpoint_channels: dict[str, list[ContentBlock]]
    """Provider channels the checkpoint message carries for replay."""

    description: str
    """Human-readable stand-in for the opaque checkpoint."""

    opaque_bytes: int
    """Size of the encrypted checkpoint payload, for display."""


@dataclass(frozen=True, slots=True)
class CompactionMetadata:
    """Fields read from persisted checkpoint metadata.

    Keep strategy as a string: unknown provider strategies remain native checkpoints.
    """

    strategy: str | None
    checkpoint_bytes: int | None
    archive_file: str | None
    trigger: str | None = None
    retained_messages: int | None = None

    @property
    def is_native(self) -> bool:
        return self.strategy is not None and self.strategy != CompactionStrategy.SUMMARY.value


def read_compaction_metadata(message: PromptMessageExtended) -> CompactionMetadata | None:
    """Read checkpoint metadata, returning None for absent or malformed JSON.

    Reconstruction validates the full archive metadata separately and raises on errors.
    """
    blocks = (message.channels or {}).get(FAST_AGENT_COMPACTION_CHANNEL) or []
    if not blocks or not isinstance(blocks[0], TextContent):
        return None
    try:
        metadata = json.loads(blocks[0].text)
    except json.JSONDecodeError:
        return None
    if not isinstance(metadata, dict):
        return None
    strategy = metadata.get("strategy")
    checkpoint_bytes = metadata.get("checkpoint_bytes")
    archive_file = metadata.get("archive_file")
    trigger = metadata.get("trigger")
    retained = metadata.get("retained_messages")
    return CompactionMetadata(
        strategy=strategy if isinstance(strategy, str) else None,
        checkpoint_bytes=checkpoint_bytes if isinstance(checkpoint_bytes, int) else None,
        archive_file=archive_file if isinstance(archive_file, str) else None,
        trigger=trigger if isinstance(trigger, str) else None,
        retained_messages=retained if type(retained) is int and retained >= 0 else None,
    )


def provider_checkpoint_marker(provider: str) -> list[ContentBlock]:
    """Blocks for ``FAST_AGENT_PROVIDER_CHECKPOINT`` on a response carrying an in-band
    checkpoint. History rewrites (e.g. process-poll folding) must keep such messages.
    """
    return [TextContent(type="text", text=provider)]


def resolve_compaction_support(
    llm: FastAgentLLMProtocol | None,
    settings: CompactionSettings,
) -> CompactionSupport:
    """Resolve how compaction runs for this LLM under the configured strategy."""
    if llm is None or settings.strategy == "client":
        return CompactionSupport.CLIENT
    return llm.compaction_support


DEFAULT_COMPACTION_THRESHOLD = 0.85
"""Auto-compaction threshold when neither the model string, config nor model sets one."""

_CONTEXT_WINDOW_TOKENS = re.compile(r"(\d+)(ki|mi|k|m)?")
_CONTEXT_WINDOW_MULTIPLIERS = {
    None: 1,
    "k": 1_000,
    "m": 1_000_000,
    "ki": 1_024,
    "mi": 1_048_576,
}


def parse_context_window(value: str) -> int | None:
    """Read a model query's token count; return None for an invalid value."""
    cleaned = value.strip().lower().replace("_", "")
    if match := _CONTEXT_WINDOW_TOKENS.fullmatch(cleaned):
        tokens = int(match.group(1)) * _CONTEXT_WINDOW_MULTIPLIERS[match.group(2)]
        if tokens >= 1_000:
            return tokens
    return None


_COMPACT_AT_TOKENS = re.compile(r"(\d+)([km]?)")
COMPACT_AT_MIN_TOKENS = 1_000


@dataclass(frozen=True, slots=True)
class CompactAt:
    """When auto-compaction fires: at an input-token count, or a context-window fraction."""

    tokens: int | None = None
    fraction: float | None = None

    def __post_init__(self) -> None:
        if (self.tokens is None) == (self.fraction is None):
            raise ValueError("CompactAt takes exactly one of tokens or fraction")

    @classmethod
    def parse(cls, value: str) -> CompactAt:
        """``190k``, ``1m`` or ``190000`` tokens; ``0.4`` or ``40%`` of the window."""
        cleaned = value.strip().lower().replace("_", "")
        if match := _COMPACT_AT_TOKENS.fullmatch(cleaned):
            tokens = int(match.group(1)) * {"": 1, "k": 1_000, "m": 1_000_000}[match.group(2)]
            if tokens >= COMPACT_AT_MIN_TOKENS:
                return cls(tokens=tokens)
        else:
            try:
                fraction = float(cleaned[:-1]) / 100 if cleaned.endswith("%") else float(cleaned)
            except ValueError:
                fraction = 0.0
            if 0 < fraction <= 1:
                return cls(fraction=fraction)
        raise ValueError(
            f"Invalid compact_at value '{value}': use tokens (190k, 1m, at least "
            f"{COMPACT_AT_MIN_TOKENS:,}) or a context-window fraction (0.4, 40%)"
        )

    def trigger_tokens(self, context_window: int | None) -> int | None:
        """Input tokens that trigger compaction; None when a fraction has no window."""
        if self.tokens is not None:
            return self.tokens
        assert self.fraction is not None
        if context_window is None or context_window <= 0:
            return None
        # Smallest count whose share of the window reaches the fraction (no float drift).
        tokens = math.ceil(context_window * self.fraction)
        return tokens - 1 if (tokens - 1) / context_window >= self.fraction else tokens

    def describe(self, context_window: int | None) -> str:
        """E.g. ``190,000 tokens (38% of context)`` or ``85% of context``."""
        tokens = self.trigger_tokens(context_window)
        window = context_window if context_window is not None and context_window > 0 else None
        if self.fraction is not None:
            suffix = f" ({tokens:,} tokens)" if tokens is not None else ""
            return f"{self.fraction * 100:.0f}% of context{suffix}"
        suffix = f" ({tokens / window * 100:.0f}% of context)" if tokens and window else ""
        return f"{tokens:,} tokens{suffix}"


def resolve_compact_at(
    llm: FastAgentLLMProtocol | None,
    settings: CompactionSettings,
) -> CompactAt:
    """The model string's ``compact_at``, else ``compaction.threshold``, else the
    model's default, else 85% of the context window."""
    if llm is not None and llm.compact_at_override is not None:
        return llm.compact_at_override
    if settings.threshold is not None:
        return CompactAt(fraction=settings.threshold)
    if llm is not None and llm.default_compact_at is not None:
        return llm.default_compact_at
    return CompactAt(fraction=DEFAULT_COMPACTION_THRESHOLD)


def safe_window_ceiling(context_window: int) -> int:
    """Safe upper bound on input tokens before compaction must fire for a window.

    Uses ``DEFAULT_COMPACTION_THRESHOLD`` (85% of the window).
    """
    ceiling = CompactAt(fraction=DEFAULT_COMPACTION_THRESHOLD).trigger_tokens(context_window)
    assert ceiling is not None
    return ceiling


def compaction_trigger_tokens(
    llm: FastAgentLLMProtocol | None,
    settings: CompactionSettings,
    context_window: int | None,
) -> int | None:
    """Input tokens at which auto-compaction fires, or None when unknown.

    Model sweet-spot caps (``default_compact_at``, e.g. 300k) act as an upper
    bound clamped to ``safe_window_ceiling(context_window)``:
    ``min(T_sweet_spot, C_window(W_eff))``. Explicit ``compact_at`` overrides
    that meet or exceed ``context_window`` are also clamped to the safe ceiling.
    """
    compact_at = resolve_compact_at(llm, settings)
    raw_trigger = compact_at.trigger_tokens(context_window)
    if raw_trigger is None or context_window is None or context_window <= 0:
        return raw_trigger

    ceiling = safe_window_ceiling(context_window)
    is_explicit = (llm is not None and llm.compact_at_override is not None) or (
        settings.threshold is not None
    )
    if not is_explicit:
        return min(raw_trigger, ceiling)
    if raw_trigger >= context_window:
        return ceiling
    return raw_trigger


# The API rejects compaction triggers below this many input tokens.
COMPACTION_MIN_TRIGGER_TOKENS = 50_000


def in_request_compaction_trigger(
    llm: FastAgentLLMProtocol | None,
    settings: CompactionSettings,
) -> int | None:
    """Effective provider trigger, or None when harness compaction should run."""
    if llm is None or llm.compaction_support is not CompactionSupport.IN_REQUEST:
        return None
    if not settings.auto or settings.strategy == "client" or settings.has_custom_prompt:
        return None
    usage = llm.usage_accumulator
    trigger = compaction_trigger_tokens(llm, settings, usage.context_window_size if usage else None)
    return max(trigger, COMPACTION_MIN_TRIGGER_TOKENS) if trigger is not None else None


_CONTEXT_OVERFLOW_ERROR_CODES = frozenset(
    {
        "context_length_exceeded",
        "model_context_window_exceeded",
        "prompt_too_long",
        "exceed_context_size_error",
    }
)
_CONTEXT_OVERFLOW_PHRASES = (
    "context_length_exceeded",
    "exceed_context_size_error",
    "maximum context length",
    "exceeds the model's context",
    "exceeds the context",
    "exceeds the available context size",
    "prompt is too long",
    "input is too long",
    "context window exceeded",
    "model_context_window_exceeded",
)
_CONTEXT_LIMIT_PATTERNS = (
    re.compile(r"maximum context length is (\d[\d,]*)\s+tokens?", re.IGNORECASE),
    re.compile(r"exceeds the available context size\s*\((\d[\d,]*)\s+tokens?\)", re.IGNORECASE),
    re.compile(r"max_model_len\s*(?:=|is|\()\s*(\d[\d,]*)", re.IGNORECASE),
    re.compile(r"context (?:length|window|size) (?:is|of) (\d[\d,]*)", re.IGNORECASE),
)


def _error_status_code(error: Exception) -> int | None:
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status
    status = getattr(error, "status", None)
    if isinstance(status, int):
        return status
    return None


def _error_identifiers(error: Exception) -> set[str]:
    identifiers: set[str] = set()
    for attr in ("code", "error_code", "type"):
        val = getattr(error, attr, None)
        if isinstance(val, str) and val.strip():
            identifiers.add(val.strip().lower())
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        for container in (body.get("error"), body):
            if isinstance(container, dict):
                for key in ("code", "type"):
                    val = container.get(key)
                    if isinstance(val, str) and val.strip():
                        identifiers.add(val.strip().lower())
    return identifiers


def is_context_length_overflow_error(error: Exception) -> bool:
    """True when ``error`` is an HTTP status error indicating prompt/context-window overflow.

    Accepts HTTP 400, 413, 422, and proxy-wrapped 5xx errors only when paired with an
    explicit context-length overflow code or message. Excludes unrelated client/server
    errors (generic 413 payload limits, invalid schema/args, generic 500s) and
    ``max_completion_tokens > max_model_len`` output-cap errors.
    """
    status = _error_status_code(error)
    if status not in {400, 413, 422} and not (status is not None and 500 <= status < 600):
        return False

    message = str(error).lower()
    if "max_completion_tokens" in message and "cannot be greater than max_model_len" in message:
        return False

    if _error_identifiers(error) & _CONTEXT_OVERFLOW_ERROR_CODES:
        return True

    if any(phrase in message for phrase in _CONTEXT_OVERFLOW_PHRASES):
        return True

    if "max_model_len" in message and "max_completion_tokens" not in message:
        return True

    return False


def extract_context_limit_from_error(error: Exception) -> int | None:
    """Extract a server-reported context window limit from an overflow error, if present."""
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        for container in (body.get("error"), body):
            if isinstance(container, dict):
                raw_n_ctx = container.get("n_ctx")
                if (
                    isinstance(raw_n_ctx, int)
                    and not isinstance(raw_n_ctx, bool)
                    and raw_n_ctx >= COMPACT_AT_MIN_TOKENS
                ):
                    return raw_n_ctx

    message = str(error)
    for pattern in _CONTEXT_LIMIT_PATTERNS:
        match = pattern.search(message)
        if match:
            try:
                value = int(match.group(1).replace(",", ""))
            except ValueError:
                continue
            if value >= COMPACT_AT_MIN_TOKENS:
                return value
    return None
