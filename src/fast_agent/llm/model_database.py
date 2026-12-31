"""
Model database for LLM parameters.

This module provides a centralized lookup for model parameters including
context windows, max output tokens, and supported tokenization types.
"""

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from pydantic import BaseModel, Field

from fast_agent.constants import (
    MAX_PROCESS_POLL_WAIT_SECONDS,
    MAX_TERMINAL_OUTPUT_BYTE_LIMIT,
)
from fast_agent.llm.model_aliases import ANTHROPIC_VERTEX_MODEL_IDS, CASEFOLDED_MODEL_ALIASES
from fast_agent.llm.model_mime_support import (
    RESPONSES_AUDIO_MIME_TYPES,
    ResourceSource,
    tokenizes_support_mime,
)
from fast_agent.llm.provider.copilot.models import (
    COPILOT_MODELS,
    CopilotModelSpec,
    get_copilot_model,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import (
    AUTO_REASONING,
    ReasoningEffortLevel,
    ReasoningEffortSetting,
    ReasoningEffortSpec,
)
from fast_agent.llm.text_verbosity import TextVerbositySpec
from fast_agent.mcp.mime_utils import DOCUMENT_MIME_TYPES
from fast_agent.tools.shell_profiles import ResolvedShellToolProfile
from fast_agent.utils.text import strip_casefold, strip_to_none

if TYPE_CHECKING:
    from openai.types.shared import ChatModel

GPT_63_ASTRA_MODEL: Final["ChatModel"] = "gpt-6.3-astra"

# GPT-5.6 and later keep a prompt cache for at least 30 minutes, so a managed-process
# wait need not return to the model every few minutes to stay cached. The wait is
# kept well short of that so a stuck process is still noticed.
OPENAI_LONG_CACHE_POLL_WAIT_SECONDS = 300


class ModelParameters(BaseModel):
    """Configuration parameters for a specific model"""

    context_window: int
    """Maximum context window size in tokens"""

    max_output_tokens: int
    """Maximum output tokens the model can generate"""

    tokenizes: list[str]
    """List of supported content types for tokenization"""

    json_mode: None | str = "schema"
    """Structured output style. 'schema', 'object' or None for unsupported """

    structured_tool_policy: Literal["always", "defer", "no_tools"] | None = None
    """Default structured-output/regular-tool coexistence policy for this model."""

    managed_process_poll_folding: bool | None = None
    """Whether managed-process poll folding has been validated for this model."""

    process_poll_default_wait_seconds: int = Field(
        default=0,
        ge=0,
        le=MAX_PROCESS_POLL_WAIT_SECONDS,
    )
    """Default poll_process wait when the model omits wait_sec."""

    shell_output_byte_limit: int | None = Field(
        default=None,
        ge=1,
        le=MAX_TERMINAL_OUTPUT_BYTE_LIMIT,
    )
    """Optional model-specific default for model-facing shell output previews."""

    compaction_trigger_tokens: int | None = Field(default=None, ge=1_000)
    """Default auto-compaction trigger in input tokens, e.g. below a long-context price
    tier. ``compact_at`` and ``compaction.threshold`` override it."""

    shell_tool_name: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    """Optional model-facing name for the minimal-process shell tool."""

    shell_tool_requires_description: bool = False
    """Whether the minimal-process shell tool requires an operator-facing description."""

    shell_edit_tool: Literal["write_text_file", "edit_file", "apply_patch", "off"] | None = None
    """Optional model-specific default for the local file-edit tool contract."""

    shell_tool_profile: ResolvedShellToolProfile | None = None
    """Optional model-specific shell contract selected when shell tool profile is auto."""

    ptc_enabled: bool = False
    """Default programmatic tool calling policy; explicit CLI/model/config settings win."""

    ptc_tool_format: Literal["json", "freeform"] | None = None
    """Default input format of the programmatic tool calling code tool when
    ``ptc.tool_format`` is auto. ``None`` means JSON."""

    ptc_output_guidance: Literal["off", "print", "helpers"] | None = None
    """Default shell output guidance of the programmatic tool calling code tool when
    ``ptc.output_guidance`` is auto. ``None`` means helpers."""

    tool_input_stream_delta_limit: int | None = Field(default=None, ge=1)
    """Abort and retry a Responses stream attempt when one tool call's streamed input
    exceeds this many delta events (about one token each); guards against runaway
    tool input. ``None`` disables the guard."""

    reasoning: None | str = None
    """Reasoning output style. 'tags' if enclosed in <thinking> tags, 'none' if not used"""

    reasoning_effort_spec: ReasoningEffortSpec | None = None
    """Reasoning effort input configuration supported by the model, if any."""

    text_verbosity_spec: TextVerbositySpec | None = None
    """Text verbosity configuration supported by the model, if any."""

    stream_mode: Literal["openai", "manual"] = "openai"
    """Determines how streaming deltas should be processed."""

    cache_ttl: Literal["5m", "1h"] | None = None
    """Cache TTL for providers that support caching. None if not supported."""

    long_context_window: int | None = None
    """Optional extended context window when explicitly requested by query params."""

    openresponses_plain_reasoning: bool = False
    """OpenResponses accepts explicit effort and plain reasoning items, not encrypted replay."""

    response_transports: tuple[Literal["sse", "websocket"], ...] | None = None
    """Supported transports for Responses APIs, if the model exposes alternatives."""

    response_websocket_providers: tuple[Provider, ...] | None = None
    """Providers allowed to use websocket transport for this Responses model."""

    response_service_tiers: tuple[Literal["fast", "flex", "ultrafast"], ...] | None = None
    """Supported service_tier values for Responses APIs, if explicitly defined."""

    google_service_tiers: tuple[Literal["flex"], ...] = ()
    """Supported service_tier values for the native Google API."""

    responses_turn_scoped_instructions: bool = False
    """Whether top-level Responses ``instructions`` are turn-scoped (GPT-6.2+).

    The API appends them after ``input`` and bills them uncached on every request, so
    the system prompt is sent as the first ``developer`` input message instead.
    https://developers.openai.com/api/docs/guides/keep-prefix-unchanged
    """

    codex_responses_lite: bool = False
    """Whether the Codex internal Responses Lite request contract is available.

    Lite is opt-in with the ``lite=on`` model query; requests use the standard
    Responses contract (hosted tools, parallel tool calls) by default.
    """

    anthropic_web_search_version: str | None = None
    """Anthropic built-in web_search tool version, if supported by the model."""

    anthropic_web_fetch_version: str | None = None
    """Anthropic built-in web_fetch tool version, if supported by the model."""

    anthropic_required_betas: tuple[str, ...] | None = None
    """Anthropic beta headers required for model-specific server tool support."""

    anthropic_task_budget_supported: bool = False
    """Whether Anthropic task_budget output_config is supported for this model."""

    anthropic_thinking_field_required: bool = True
    """Whether adaptive-thinking models require an explicit thinking request field."""

    anthropic_thinking_disable_supported: bool = False
    """Whether the model accepts thinking: {type: "disabled"}."""

    anthropic_thinking_display_supported: bool = False
    """Whether adaptive thinking accepts ``display``; fast-agent requests "summarized".

    These models default to "omitted", which streams thinking blocks with empty text.
    """

    anthropic_thinking_prefix_binding: bool = False
    """Whether thinking blocks are bound to the conversation prefix (system, tools, history).

    fast-agent requests ``prefix_mismatch_behavior: "drop_block"`` for these models so
    mid-conversation tool or system prompt changes (e.g. ``/connect``) drop stale
    thinking instead of failing every later request.
    """

    google_search_supported: bool = False
    """Whether Grounding with Google Search is supported for this model."""

    default_temperature: float | None = None
    """Optional default sampling temperature for this model."""

    default_provider: Provider | None = None
    """Default provider used when model is referenced without an explicit prefix."""

    model_specific: str | None = None
    """Optional model-specific system prompt text for {{model_specific}}."""

    fast: bool = False
    """Whether this model is recommended for fast/simple tasks."""

    def model_url_plain_reasoning(self) -> bool:
        """Resolve replay before a --model-url overlay replaces the profile provider."""
        if "openresponses_plain_reasoning" in self.model_fields_set:
            return self.openresponses_plain_reasoning
        # Hosted profiles can require opaque state. The reasoning output style
        # alone isn't enough: DeepSeek also uses "openai" but replays text.
        return self.default_provider not in {
            Provider.OPENAI,
            Provider.RESPONSES,
            Provider.CODEX_RESPONSES,
            Provider.ANTHROPIC,
            Provider.GOOGLE,
            Provider.XAI,
            Provider.META_AI,
        }


def _effort_spec(
    levels: list[ReasoningEffortLevel],
    *,
    default: ReasoningEffortLevel,
    allow_toggle_disable: bool = False,
    allow_auto: bool = False,
) -> ReasoningEffortSpec:
    return ReasoningEffortSpec(
        kind="effort",
        allowed_efforts=levels,
        default=ReasoningEffortSetting(kind="effort", value=default),
        allow_toggle_disable=allow_toggle_disable,
        allow_auto=allow_auto,
    )


def _with_fast(params: ModelParameters) -> ModelParameters:
    """Return a model variant marked as fast."""
    return params.model_copy(update={"fast": True})


def _with_default_effort(
    params: ModelParameters,
    effort: ReasoningEffortLevel,
    *,
    context_window: int | None = None,
) -> ModelParameters:
    """Return a model variant with a different default effort (and optionally window)."""
    spec = params.reasoning_effort_spec
    if spec is None or effort not in (spec.allowed_efforts or ()):
        raise ValueError(f"Default effort {effort!r} is not allowed for this model")
    update: dict[str, object] = {
        "reasoning_effort_spec": replace(
            spec, default=ReasoningEffortSetting(kind="effort", value=effort)
        )
    }
    if context_window is not None:
        update["context_window"] = context_window
    return params.model_copy(update=update)


def _with_long_context(params: ModelParameters, window: int) -> ModelParameters:
    """Return a model variant with an explicit long-context window override."""
    return params.model_copy(update={"long_context_window": window})


def _model_variant(params: ModelParameters, **changes: object) -> ModelParameters:
    return params.model_copy(update=changes)


class ModelDatabase:
    """Centralized model configuration database"""

    _RUNTIME_MODEL_PARAMS: ClassVar[dict[str, dict[Provider | None, ModelParameters]]] = {}
    REMOVED_MODEL_NAMES: frozenset[str] = frozenset(
        {
            "claude-3-haiku-20240307",
            "claude-3-5-sonnet-20241022",
            "claude-3-7-sonnet-20250219",
        }
    )

    # Common parameter sets
    OPENAI_MULTIMODAL: ClassVar[list[str]] = [
        "text/plain",
        "image/jpeg",
        "image/png",
        "image/webp",
        *DOCUMENT_MIME_TYPES,
    ]
    OPENAI_VISION: ClassVar[list[str]] = ["text/plain", "image/jpeg", "image/png", "image/webp"]
    KIMI_K3_MULTIMODAL: ClassVar[list[str]] = [
        "text/plain",
        "image/jpeg",
        "image/png",
        "image/gif",
        "image/webp",
        "image/bmp",
        "image/heic",
        "image/heif",
        "video/mp4",
        "video/mpeg",
        "video/mov",
        "video/quicktime",
        "video/avi",
        "video/x-msvideo",
        "video/x-flv",
        "video/mpg",
        "video/webm",
        "video/wmv",
        "video/x-ms-wmv",
        "video/3gpp",
    ]
    ANTHROPIC_MULTIMODAL: ClassVar[list[str]] = [
        "text/plain",
        "image/jpeg",
        "image/png",
        "image/webp",
        *DOCUMENT_MIME_TYPES,
    ]
    ANTHROPIC_VERTEX_MULTIMODAL: ClassVar[list[str]] = [
        "text/plain",
        "image/jpeg",
        "image/png",
        "image/webp",
        "application/pdf",
    ]
    GOOGLE_MULTIMODAL: ClassVar[list[str]] = [
        "text/plain",
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/gif",
        "application/pdf",
        # Audio formats
        "audio/wav",
        "audio/mpeg",  # Official MP3 MIME type
        "audio/mp3",  # Common alias
        "audio/aac",
        "audio/ogg",
        "audio/flac",
        "audio/webm",
        # Video formats (MP4, AVI, FLV, MOV, MPEG, MPG, WebM)
        "video/mp4",
        "video/x-msvideo",  # AVI
        "video/x-flv",  # FLV
        "video/quicktime",  # MOV
        "video/mpeg",  # MPEG, MPG
        "video/webm",
    ]
    META_AI_MULTIMODAL: ClassVar[list[str]] = [
        "text/plain",
        "image/jpeg",
        "image/png",
        "image/webp",
        "application/pdf",
        "video/mp4",
        "video/quicktime",
        "video/mpeg",
        "video/webm",
    ]
    QWEN_MULTIMODAL: ClassVar[list[str]] = ["text/plain", "image/jpeg", "image/png", "image/webp"]
    QWEN38_MULTIMODAL: ClassVar[list[str]] = [*QWEN_MULTIMODAL, "video/mp4"]
    ZAI_GLM_53_FLASH_MULTIMODAL: ClassVar[list[str]] = [
        "text/plain",
        "image/jpeg",
        "image/png",
        "application/pdf",
        "video/quicktime",
    ]
    XAI_VISION: ClassVar[list[str]] = ["text/plain", "image/jpeg", "image/png"]
    TEXT_ONLY: ClassVar[list[str]] = ["text/plain"]
    # encourage commentary
    GPT_53_PLUS_MODEL_SPECIFIC = (
        "Before making tool calls, send a brief preamble to the user "
        "explaining what you’re about to do."
    )
    MODEL_PREFERS_HEREDOCS = (
        "When running POSIX shell commands, create text files with single-quoted heredocs "
        "(`<<'EOF'`), combining related files in one shell call. Use `edit_file` for "
        "targeted changes to existing files. Do not serialize independent file creation "
        "across turns."
    )
    MODEL_PREFERS_WRITER_EDITOR = (
        "Use `write_text_file` to create or replace a complete text file. Use "
        "`edit_file` to create a missing text file or make an exact targeted change to "
        "an existing text file. For `edit_file` creation, omit `old_string`; for an "
        "existing file, provide the exact current `old_string`. Do not serialize "
        "independent file-tool calls across turns when they can be issued together."
    )
    PYTHON_SANDBOX_REMINDER = (
        "When using `exec_sandbox`, write Python, not JavaScript: "
        "use `r = await shell(...)`, not `const r = ...`."
    )

    OPENAI_O_CLASS_REASONING = _effort_spec(["low", "medium", "high"], default="medium")

    OPENAI_GPT_5_CLASS_REASONING = _effort_spec(
        ["minimal", "low", "medium", "high"], default="medium"
    )

    OPENAI_GPT_51_CLASS_REASONING = _effort_spec(
        ["none", "low", "medium", "high", "xhigh"], default="medium"
    )

    OPENAI_GPT_56_CLASS_REASONING = _effort_spec(
        ["none", "low", "medium", "high", "xhigh", "max"], default="high"
    )

    OPENAI_GPT_6_ASTRA_REASONING = _effort_spec(
        ["low", "medium", "high", "xhigh", "max"], default="medium"
    )

    # Verified against Responses via Codex OAuth: `minimal` and `ultra` are rejected.
    OPENAI_GPT_6_SOL_LUNA_REASONING = _effort_spec(
        ["none", "low", "medium", "high", "xhigh", "max"], default="medium"
    )

    OPENAI_GPT_5_CODEX_CLASS_REASONING = _effort_spec(
        ["low", "medium", "high", "xhigh"], default="medium"
    )

    OPENAI_REASONING_EFFORT_SPEC = _effort_spec(
        ["minimal", "low", "medium", "high", "xhigh"], default="medium"
    )

    QWEN38_REASONING_EFFORT_SPEC = _effort_spec(
        ["low", "medium", "xhigh"], default="medium", allow_toggle_disable=True
    )

    QWEN4_REASONING_EFFORT_SPEC = ReasoningEffortSpec(
        kind="effort",
        allowed_efforts=["low", "high", "xhigh"],
        allow_toggle_disable=True,
        default=ReasoningEffortSetting(kind="effort", value="high"),
    )

    OPENAI_TEXT_VERBOSITY_SPEC = TextVerbositySpec()

    GLM_REASONING_TOGGLE_SPEC = ReasoningEffortSpec(
        kind="toggle",
        default=ReasoningEffortSetting(kind="toggle", value=True),
    )

    GLM_52_REASONING_EFFORT_SPEC = _effort_spec(
        ["none", "minimal", "low", "medium", "high", "xhigh", "max"],
        default="max",
        allow_toggle_disable=True,
    )

    GLM_53_REASONING_EFFORT_SPEC = _effort_spec(["low", "high", "max"], default="max")

    BEAM_1_REASONING_EFFORT_SPEC = _effort_spec(
        ["minimal", "low", "medium", "high", "xhigh", "max"], default="max"
    )

    KIMI_REASONING_TOGGLE_SPEC = ReasoningEffortSpec(
        kind="toggle",
        default=ReasoningEffortSetting(kind="toggle", value=True),
    )
    KIMI_K3_REASONING_EFFORT_SPEC = _effort_spec(["low", "high", "max"], default="max")
    HY4_FLASH_REASONING_EFFORT_SPEC = _effort_spec(
        ["none", "high"], default="high", allow_toggle_disable=True
    )

    # Groq exposes reasoning as a binary toggle: `reasoning_effort="default"`
    # (thinking on) or `reasoning_effort="none"` (thinking off). Standard effort
    # levels are rejected by the API, so model this as a toggle and let the Groq
    # provider normalize arbitrary effort input to on/off.
    GROQ_REASONING_TOGGLE_SPEC = ReasoningEffortSpec(
        kind="toggle",
        default=ReasoningEffortSetting(kind="toggle", value=True),
    )

    # The HF router can only switch Gemma 4 thinking via the chat template
    # (enable_thinking); effort levels have no wire representation there.
    GEMMA4_REASONING_EFFORT_SPEC = ReasoningEffortSpec(
        kind="toggle",
        default=ReasoningEffortSetting(kind="toggle", value=False),
    )

    DEEPSEEK_REASONING_EFFORT_SPEC = _effort_spec(
        ["none", "low", "high", "max"], default="max", allow_toggle_disable=True
    )

    ANTHROPIC_THINKING_EFFORT_SPEC = ReasoningEffortSpec(
        kind="budget",
        min_budget_tokens=1024,
        max_budget_tokens=128000,
        budget_presets=[0, 1024, 16000, 32000],
        default=ReasoningEffortSetting(kind="budget", value=1024),
    )

    ANTHROPIC_ADAPTIVE_THINKING_EFFORT_SPEC = _effort_spec(
        ["low", "medium", "high", "max"],
        default=AUTO_REASONING,
        allow_toggle_disable=True,
        allow_auto=True,
    )

    ANTHROPIC_ADAPTIVE_THINKING_EFFORT_SPEC_OPUS47 = _effort_spec(
        ["low", "medium", "high", "xhigh", "max"],
        default=AUTO_REASONING,
        allow_toggle_disable=True,
        allow_auto=True,
    )

    ANTHROPIC_ALWAYS_ON_ADAPTIVE_THINKING_EFFORT_SPEC = _effort_spec(
        ["low", "medium", "high", "xhigh"], default=AUTO_REASONING, allow_auto=True
    )

    GOOGLE_THINKING_EFFORT_SPEC = _effort_spec(
        ["minimal", "low", "medium", "high"],
        default=AUTO_REASONING,
        allow_toggle_disable=True,
        allow_auto=True,
    )

    GOOGLE_THINKING_LEVEL_SPEC = _effort_spec(
        ["minimal", "low", "medium", "high"], default="medium"
    )

    GOOGLE_FLASH_37_THINKING_LEVEL_SPEC = _effort_spec(["low", "medium", "high"], default="medium")

    # https://aistudio.google.com/docs/thinking
    GOOGLE_GEMINI_4_THINKING_LEVEL_SPEC = _effort_spec(["low", "medium", "high"], default="medium")

    GOOGLE_GEMINI_HELIUM_THINKING_LEVEL_SPEC = _effort_spec(
        ["minimal", "low", "medium", "high", "xhigh"], default="high"
    )

    GOOGLE_GEMINI_4_HYDROGEN_THINKING_LEVEL_SPEC = _effort_spec(
        ["low", "medium", "high", "xhigh"], default="high"
    )

    XAI_GROK_43_REASONING_EFFORT_SPEC = _effort_spec(["low", "medium", "high"], default="high")

    XAI_GROK_46_REASONING_EFFORT_SPEC = _effort_spec(
        ["low", "medium", "high", "xhigh"], default="high"
    )

    # Muse Spark: Responses reasoning.effort; "none" is rejected by the API.
    MUSE_SPARK_REASONING_EFFORT_SPEC = _effort_spec(
        ["minimal", "low", "medium", "high", "xhigh"], default="medium"
    )

    MUSE_GLIMMER_REASONING_EFFORT_SPEC = _effort_spec(
        ["low", "medium", "high", "xhigh"], default="high"
    )

    # Inkling 2: reasoning is mandatory on the HF OpenRouter routes.
    INKLING_2_REASONING_EFFORT_SPEC = _effort_spec(
        ["minimal", "low", "medium", "high", "xhigh", "max"], default="high"
    )

    ANTHROPIC_WEB_SEARCH_LEGACY = "web_search_20250305"
    ANTHROPIC_WEB_FETCH_LEGACY = "web_fetch_20250910"
    ANTHROPIC_WEB_SEARCH_46 = "web_search_20260209"
    ANTHROPIC_WEB_FETCH_46 = "web_fetch_20260209"
    ANTHROPIC_WEB_TOOLS_BETA_46 = "code-execution-web-tools-2026-02-09"
    ANTHROPIC_LONG_CONTEXT_WINDOW = 1_000_000

    # Common parameter configurations
    OPENAI_O_SERIES = ModelParameters(
        context_window=200000,
        max_output_tokens=100000,
        tokenizes=OPENAI_VISION,
        reasoning="openai",
        reasoning_effort_spec=OPENAI_REASONING_EFFORT_SPEC,
        default_provider=Provider.RESPONSES,
    )

    ANTHROPIC_35_SERIES = ModelParameters(
        context_window=200000,
        max_output_tokens=8192,
        tokenizes=ANTHROPIC_MULTIMODAL,
        json_mode=None,
        structured_tool_policy="defer",
        cache_ttl="5m",
        anthropic_web_search_version=ANTHROPIC_WEB_SEARCH_LEGACY,
        anthropic_web_fetch_version=ANTHROPIC_WEB_FETCH_LEGACY,
        managed_process_poll_folding=True,
        process_poll_default_wait_seconds=250,
        default_provider=Provider.ANTHROPIC,
        model_specific=MODEL_PREFERS_HEREDOCS,
    )

    QWEN_STANDARD = ModelParameters(
        context_window=32000,
        max_output_tokens=8192,
        tokenizes=QWEN_MULTIMODAL,
        json_mode="object",
        default_provider=Provider.ALIYUN,
    )
    QWEN3_REASONER = ModelParameters(
        context_window=131072,
        max_output_tokens=16384,
        tokenizes=TEXT_ONLY,
        json_mode="object",
        reasoning="tags",
    )

    FAST_AGENT_STANDARD = ModelParameters(
        context_window=1000000,
        max_output_tokens=100000,
        tokenizes=TEXT_ONLY,
        default_temperature=0.0,
        default_provider=Provider.FAST_AGENT,
    )

    OPENAI_4_1_SERIES = ModelParameters(
        context_window=1047576,
        max_output_tokens=32768,
        tokenizes=OPENAI_MULTIMODAL,
        default_provider=Provider.OPENAI,
    )

    OPENAI_4O_SERIES = ModelParameters(
        context_window=128000,
        max_output_tokens=16384,
        tokenizes=OPENAI_MULTIMODAL,
        default_provider=Provider.OPENAI,
    )

    OPENAI_O3_SERIES = ModelParameters(
        context_window=200000,
        max_output_tokens=100000,
        tokenizes=OPENAI_MULTIMODAL,
        reasoning="openai",
        reasoning_effort_spec=OPENAI_O_CLASS_REASONING,
        default_provider=Provider.RESPONSES,
    )

    OPENAI_O3_MINI_SERIES = ModelParameters(
        context_window=200000,
        max_output_tokens=100000,
        tokenizes=TEXT_ONLY,
        reasoning="openai",
        reasoning_effort_spec=OPENAI_O_CLASS_REASONING,
        default_provider=Provider.RESPONSES,
    )
    OPENAI_GPT_OSS_SERIES = ModelParameters(
        context_window=131072,
        max_output_tokens=32766,
        tokenizes=TEXT_ONLY,
        json_mode="schema",
        structured_tool_policy="no_tools",
        reasoning="gpt_oss",
    )
    OPENAI_GPT_5 = ModelParameters(
        context_window=400000 - 128000,
        max_output_tokens=128000,
        tokenizes=OPENAI_MULTIMODAL,
        reasoning="openai",
        reasoning_effort_spec=OPENAI_GPT_5_CLASS_REASONING,
        text_verbosity_spec=OPENAI_TEXT_VERBOSITY_SPEC,
        response_service_tiers=("fast", "flex"),
        default_provider=Provider.RESPONSES,
        managed_process_poll_folding=True,
    )

    OPENAI_GPT_5_2 = ModelParameters(
        context_window=400000 - 128000,
        max_output_tokens=128000,
        tokenizes=OPENAI_MULTIMODAL,
        reasoning="openai",
        reasoning_effort_spec=OPENAI_GPT_51_CLASS_REASONING,
        text_verbosity_spec=OPENAI_TEXT_VERBOSITY_SPEC,
        response_service_tiers=("fast", "flex"),
        default_provider=Provider.RESPONSES,
        managed_process_poll_folding=True,
    )

    OPENAI_GPT_CODEX = ModelParameters(
        context_window=400000 - 128000,
        max_output_tokens=128000,
        tokenizes=OPENAI_MULTIMODAL,
        reasoning="openai",
        reasoning_effort_spec=OPENAI_GPT_5_CODEX_CLASS_REASONING,
        text_verbosity_spec=OPENAI_TEXT_VERBOSITY_SPEC,
        response_transports=("sse", "websocket"),
        response_websocket_providers=(Provider.RESPONSES, Provider.CODEX_RESPONSES),
        response_service_tiers=("fast", "flex"),
        default_provider=Provider.RESPONSES,
        managed_process_poll_folding=True,
    )

    OPENAI_GPT_54_SMALL = ModelParameters(
        context_window=400000,
        max_output_tokens=128000,
        tokenizes=OPENAI_VISION,
        reasoning="openai",
        reasoning_effort_spec=OPENAI_GPT_51_CLASS_REASONING,
        text_verbosity_spec=OPENAI_TEXT_VERBOSITY_SPEC,
        response_transports=("sse", "websocket"),
        response_websocket_providers=(Provider.RESPONSES, Provider.CODEX_RESPONSES),
        response_service_tiers=("fast", "flex"),
        default_provider=Provider.RESPONSES,
        managed_process_poll_folding=True,
    )

    OPENAI_GPT_56 = ModelParameters(
        context_window=1_050_000,
        max_output_tokens=128_000,
        tokenizes=[*OPENAI_VISION, "application/pdf"],
        reasoning="openai",
        reasoning_effort_spec=OPENAI_GPT_56_CLASS_REASONING,
        text_verbosity_spec=OPENAI_TEXT_VERBOSITY_SPEC,
        response_transports=("sse", "websocket"),
        response_websocket_providers=(Provider.RESPONSES, Provider.CODEX_RESPONSES),
        response_service_tiers=("fast", "flex"),
        default_provider=Provider.RESPONSES,
        model_specific=GPT_53_PLUS_MODEL_SPECIFIC,
        managed_process_poll_folding=True,
        process_poll_default_wait_seconds=OPENAI_LONG_CACHE_POLL_WAIT_SECONDS,
    )

    OPENAI_GPT_56_LUNA = _model_variant(
        OPENAI_GPT_56,
        context_window=400_000,
        codex_responses_lite=True,
        shell_tool_profile="luna_exec",
        shell_edit_tool="write_text_file",
    )

    OPENAI_GPT_6_ASTRA = ModelParameters(
        # PTC is on by default for the current Astra/Sol/Terra/Luna generation.
        ptc_enabled=True,
        json_mode="schema",
        structured_tool_policy="always",
        context_window=272_000,
        max_output_tokens=128_000,
        tokenizes=OPENAI_MULTIMODAL,
        reasoning="openai",
        reasoning_effort_spec=OPENAI_GPT_6_ASTRA_REASONING,
        shell_tool_name="shell",
        # GPT-6 writes shell commands as raw text through the freeform
        # (Responses custom-grammar) contract named "shell".
        shell_tool_profile="freeform_shell",
        shell_edit_tool="write_text_file",
        # Like the shell, PTC code is sent as raw Python through a custom-grammar tool.
        ptc_tool_format="freeform",
        text_verbosity_spec=TextVerbositySpec(default="low"),
        response_transports=("sse", "websocket"),
        response_websocket_providers=(Provider.RESPONSES, Provider.CODEX_RESPONSES),
        response_service_tiers=("fast", "ultrafast", "flex"),
        codex_responses_lite=True,
        default_provider=Provider.RESPONSES,
        model_specific=GPT_53_PLUS_MODEL_SPECIFIC,
        managed_process_poll_folding=True,
        process_poll_default_wait_seconds=OPENAI_LONG_CACHE_POLL_WAIT_SECONDS,
    )

    OPENAI_GPT_6_SOL_LUNA = _model_variant(
        OPENAI_GPT_6_ASTRA,
        reasoning_effort_spec=OPENAI_GPT_6_SOL_LUNA_REASONING,
        response_service_tiers=("fast", "flex"),
    )

    # Superseded by GPT-6.1 Sol, so it keeps PTC opt-in.
    OPENAI_GPT_6_SOL = _model_variant(OPENAI_GPT_6_SOL_LUNA, ptc_enabled=False)

    # GPT-6.1 Sol keeps the GPT-6 Sol tool/transport layout but, like Astra, rejects
    # `none`/`minimal` effort (verified on Codex OAuth and Copilot Responses).
    OPENAI_GPT_61_SOL = OPENAI_GPT_6_ASTRA

    # GPT-6.2 preserves the preceding tool/reasoning contracts, but Flex is unverified.
    # Keep sent tool results intact: 6.2 drops reasoning after prefix rewrites.
    OPENAI_GPT_62_ASTRA = _model_variant(
        OPENAI_GPT_6_ASTRA,
        response_service_tiers=("fast", "ultrafast"),
        managed_process_poll_folding=False,
        responses_turn_scoped_instructions=True,
    )
    OPENAI_GPT_62_SOL = _model_variant(
        OPENAI_GPT_61_SOL,
        response_service_tiers=("fast", "ultrafast"),
        managed_process_poll_folding=False,
        responses_turn_scoped_instructions=True,
    )

    # GPT-6.3 Astra supports Fast, but not Ultrafast.
    OPENAI_GPT_63_ASTRA = _model_variant(OPENAI_GPT_62_ASTRA, response_service_tiers=("fast",))
    # Verified Responses routes accept inline audio; don't advertise it to Chat Completions
    # or other providers that share the base model lookup but not our audio serializer.
    OPENAI_GPT_63_ASTRA_RESPONSES = _model_variant(
        OPENAI_GPT_63_ASTRA,
        tokenizes=[*OPENAI_MULTIMODAL, *RESPONSES_AUDIO_MIME_TYPES],
        reasoning_effort_spec=_effort_spec(
            ["low", "medium", "high", "xhigh", "max", "persistent"], default="medium"
        ),
    )

    # Terra supports none through max effort, with medium as the API default.
    # https://developers.openai.com/api/docs/models/gpt-6.1-terra
    OPENAI_GPT_61_TERRA = _with_fast(OPENAI_GPT_6_SOL_LUNA)

    # Freeform shell comes from Astra. The runaway-input limit is about 1.8x the
    # largest observed legitimate GPT-6 Luna tool input (35,438 tokens); observed
    # runaways streamed whitespace for 25-73 minutes.
    OPENAI_GPT_6_LUNA = _model_variant(OPENAI_GPT_6_SOL_LUNA, tool_input_stream_delta_limit=64_000)

    OPENAI_GPT_CODEX_SPARK = ModelParameters(
        context_window=128000,
        max_output_tokens=128000,
        tokenizes=TEXT_ONLY,
        # Spark does not support reasoning effort or text verbosity controls.
        response_transports=("sse", "websocket"),
        response_websocket_providers=(Provider.CODEX_RESPONSES,),
        response_service_tiers=("fast",),
        default_provider=Provider.CODEX_RESPONSES,
        managed_process_poll_folding=True,
    )

    OPENAI_CHAT53_INSTANT = ModelParameters(
        context_window=128000,
        max_output_tokens=128000,
        tokenizes=OPENAI_MULTIMODAL,
        response_transports=("sse", "websocket"),
        response_websocket_providers=(Provider.RESPONSES,),
        response_service_tiers=("fast",),
        default_provider=Provider.RESPONSES,
        reasoning="openai",
        model_specific=GPT_53_PLUS_MODEL_SPECIFIC,
        managed_process_poll_folding=True,
    )

    _anthropic_4 = partial(
        ModelParameters,
        tokenizes=ANTHROPIC_MULTIMODAL,
        reasoning="anthropic_thinking",
        cache_ttl="5m",
        managed_process_poll_folding=True,
        process_poll_default_wait_seconds=250,
        default_provider=Provider.ANTHROPIC,
        model_specific=MODEL_PREFERS_HEREDOCS,
    )
    ANTHROPIC_OPUS_4_VERSIONED = _anthropic_4(
        context_window=200000,
        max_output_tokens=32000,
        reasoning_effort_spec=ANTHROPIC_THINKING_EFFORT_SPEC,
        anthropic_web_search_version=ANTHROPIC_WEB_SEARCH_LEGACY,
        anthropic_web_fetch_version=ANTHROPIC_WEB_FETCH_LEGACY,
    )
    ANTHROPIC_OPUS_46 = _anthropic_4(
        context_window=ANTHROPIC_LONG_CONTEXT_WINDOW,
        max_output_tokens=128000,
        reasoning_effort_spec=ANTHROPIC_ADAPTIVE_THINKING_EFFORT_SPEC,
        anthropic_web_search_version=ANTHROPIC_WEB_SEARCH_46,
        anthropic_web_fetch_version=ANTHROPIC_WEB_FETCH_46,
        anthropic_required_betas=(ANTHROPIC_WEB_TOOLS_BETA_46,),
    )
    ANTHROPIC_OPUS_47 = _model_variant(
        ANTHROPIC_OPUS_46,
        reasoning_effort_spec=ANTHROPIC_ADAPTIVE_THINKING_EFFORT_SPEC_OPUS47,
        anthropic_task_budget_supported=True,
        anthropic_thinking_display_supported=True,
    )
    ANTHROPIC_OPUS_48 = _model_variant(ANTHROPIC_OPUS_47, max_output_tokens=128_000)
    ANTHROPIC_OPUS_5 = _model_variant(
        ANTHROPIC_OPUS_48,
        model_specific=None,
        anthropic_thinking_field_required=False,
        anthropic_thinking_disable_supported=True,
        anthropic_web_fetch_version=None,
    )
    # https://platform.claude.com/docs/en/build-with-claude/effort
    ANTHROPIC_OPUS_55 = _model_variant(
        ANTHROPIC_OPUS_5,
        json_mode="schema",
        structured_tool_policy="always",
        reasoning_effort_spec=_effort_spec(
            ["low", "medium", "high", "xhigh", "max"], default="medium", allow_auto=True
        ),
        anthropic_thinking_disable_supported=False,
        anthropic_task_budget_supported=False,
        anthropic_thinking_prefix_binding=True,
    )

    # Opus and Sonnet 5.6 share always-on adaptive thinking and medium effort.
    ANTHROPIC_56 = _model_variant(
        ANTHROPIC_OPUS_55,
        ptc_enabled=True,
        anthropic_task_budget_supported=True,
        anthropic_web_search_version="web_search_20260318",
        anthropic_web_fetch_version="web_fetch_20260318",
        anthropic_required_betas=None,
    )

    ANTHROPIC_FABLE_5 = _model_variant(
        ANTHROPIC_OPUS_48,
        model_specific=None,
        reasoning_effort_spec=ANTHROPIC_ALWAYS_ON_ADAPTIVE_THINKING_EFFORT_SPEC,
        anthropic_thinking_field_required=False,
    )

    ANTHROPIC_FABLE_51 = _model_variant(
        ANTHROPIC_FABLE_5,
        reasoning_effort_spec=_effort_spec(
            ["low", "medium", "high", "xhigh", "max"], default=AUTO_REASONING, allow_auto=True
        ),
        anthropic_thinking_prefix_binding=True,
    )
    # https://platform.claude.com/docs/en/models/fable-5-2/migration-guide
    # Same API surface as Fable 5.1; pricing and thinking-binding differences only.
    ANTHROPIC_FABLE_52 = ANTHROPIC_FABLE_51

    ANTHROPIC_OPUS_4_LEGACY = _anthropic_4(
        context_window=200000,
        max_output_tokens=32000,
        reasoning_effort_spec=ANTHROPIC_THINKING_EFFORT_SPEC,
        json_mode=None,
        structured_tool_policy="defer",
        anthropic_web_search_version=ANTHROPIC_WEB_SEARCH_LEGACY,
        anthropic_web_fetch_version=ANTHROPIC_WEB_FETCH_LEGACY,
    )
    ANTHROPIC_SONNET_4_VERSIONED = _anthropic_4(
        context_window=200000,
        max_output_tokens=64000,
        reasoning_effort_spec=ANTHROPIC_THINKING_EFFORT_SPEC,
        anthropic_web_search_version=ANTHROPIC_WEB_SEARCH_LEGACY,
        anthropic_web_fetch_version=ANTHROPIC_WEB_FETCH_LEGACY,
    )
    ANTHROPIC_SONNET_46 = _anthropic_4(
        context_window=ANTHROPIC_LONG_CONTEXT_WINDOW,
        max_output_tokens=64000,
        reasoning_effort_spec=ANTHROPIC_ADAPTIVE_THINKING_EFFORT_SPEC,
        anthropic_web_search_version=ANTHROPIC_WEB_SEARCH_46,
        anthropic_web_fetch_version=ANTHROPIC_WEB_FETCH_46,
        anthropic_required_betas=(ANTHROPIC_WEB_TOOLS_BETA_46,),
    )
    ANTHROPIC_SONNET_5 = _model_variant(
        ANTHROPIC_SONNET_46,
        model_specific=None,
        max_output_tokens=128000,
        reasoning_effort_spec=ANTHROPIC_ADAPTIVE_THINKING_EFFORT_SPEC_OPUS47,
        anthropic_thinking_field_required=False,
        anthropic_thinking_disable_supported=True,
        anthropic_thinking_display_supported=True,
    )

    # https://platform.claude.com/docs/en/models/haiku-5-5/overview
    ANTHROPIC_HAIKU_55 = _model_variant(
        ANTHROPIC_SONNET_5,
        anthropic_task_budget_supported=True,
        anthropic_thinking_prefix_binding=True,
    )

    ANTHROPIC_SONNET_55 = _model_variant(
        ANTHROPIC_SONNET_5,
        json_mode="schema",
        structured_tool_policy="always",
        # reasoning=off uses between_tools, not the unsupported disabled mode.
        anthropic_thinking_disable_supported=False,
        anthropic_thinking_prefix_binding=True,
        reasoning_effort_spec=_effort_spec(
            ["low", "medium", "high", "xhigh", "max"],
            default="high",
            allow_toggle_disable=True,
            allow_auto=True,
        ),
    )

    ANTHROPIC_SONNET_4_LEGACY = _anthropic_4(
        context_window=200000,
        max_output_tokens=64000,
        reasoning_effort_spec=ANTHROPIC_THINKING_EFFORT_SPEC,
        json_mode=None,
        structured_tool_policy="defer",
        anthropic_web_search_version=ANTHROPIC_WEB_SEARCH_LEGACY,
        anthropic_web_fetch_version=ANTHROPIC_WEB_FETCH_LEGACY,
    )
    DEEPSEEK_V4_PRO = ModelParameters(
        context_window=1_048_576,
        max_output_tokens=393_216,
        tokenizes=TEXT_ONLY,
        json_mode="schema",
        reasoning="openai",
        reasoning_effort_spec=DEEPSEEK_REASONING_EFFORT_SPEC,
        default_provider=Provider.DEEPSEEK,
        managed_process_poll_folding=True,
        # Matched full-precision probe data favored the combined writer/editor
        # contract over edit-only while reducing token usage.
        model_specific=MODEL_PREFERS_WRITER_EDITOR,
        shell_tool_name="Shell",
        shell_edit_tool="write_text_file",
    )
    # Flash defaults to PTC, where the direct writer/editor contract does not apply.
    DEEPSEEK_V4_FLASH = _model_variant(
        DEEPSEEK_V4_PRO,
        ptc_enabled=True,
        model_specific=PYTHON_SANDBOX_REMINDER,
    )
    DEEPSEEK_V41_FLASH = _model_variant(DEEPSEEK_V4_FLASH, tokenizes=[*OPENAI_VISION, "image/gif"])

    # Shared by the HF V4.1 Flash checkpoints. Combined schema+tools
    # requests intermittently failed validation on Novita, so structured output defers.
    DEEPSEEK_V41_FLASH_HF = _model_variant(
        DEEPSEEK_V41_FLASH,
        reasoning="reasoning_content",
        default_provider=Provider.HUGGINGFACE,
        structured_tool_policy="defer",
    )
    # The unlisted 0731 checkpoint shares the HF block; vision arrived with V4.1.
    DEEPSEEK_V4_FLASH_HF = _model_variant(DEEPSEEK_V41_FLASH_HF, tokenizes=TEXT_ONLY)
    # The 10 September checkpoint cannot disable reasoning on HF. Keep later checkpoints and
    # the unprobed 0731 checkpoint's specs separate. Efforts are accepted, but
    # showed no measurable effect in the 2026-11-15 probes.
    DEEPSEEK_V41_FLASH_SEPT_HF = _model_variant(
        DEEPSEEK_V41_FLASH_HF,
        reasoning_effort_spec=replace(
            DEEPSEEK_REASONING_EFFORT_SPEC,
            allowed_efforts=["low", "high", "max"],
            allow_toggle_disable=False,
        ),
    )

    DEEPSEEK_V_32 = ModelParameters(
        context_window=65536,
        max_output_tokens=32768,
        tokenizes=TEXT_ONLY,
        json_mode="object",
        reasoning="gpt_oss",
    )

    _gemini = partial(
        ModelParameters,
        context_window=1_048_576,
        tokenizes=GOOGLE_MULTIMODAL,
        json_mode="schema",
        default_provider=Provider.GOOGLE,
        google_search_supported=True,
        model_specific=(
            "You have multimodal capabilities. When attachment/resource tools are available, "
            "you can inspect supported images, PDFs, audio, and video inputs. "
            "Gemini models are capable of handling YouTube video links when attached as video "
            "resource links."
        ),
    )
    GEMINI_25_STANDARD = _gemini(
        max_output_tokens=65_536,
        structured_tool_policy="no_tools",
        reasoning="google_thinking",
        reasoning_effort_spec=GOOGLE_THINKING_EFFORT_SPEC,
    )

    GEMINI_STANDARD = GEMINI_25_STANDARD.model_copy(
        update={"reasoning_effort_spec": GOOGLE_THINKING_LEVEL_SPEC}
    )

    GEMINI_STANDARD_STRUCTURED = _gemini(
        max_output_tokens=65_536,
        reasoning="google_thinking",
        reasoning_effort_spec=GOOGLE_THINKING_LEVEL_SPEC,
    )

    GEMINI_37_FLASH = _model_variant(
        GEMINI_STANDARD_STRUCTURED,
        reasoning_effort_spec=GOOGLE_FLASH_37_THINKING_LEVEL_SPEC,
        google_service_tiers=("flex",),
        shell_tool_profile="minimal_process",
        shell_edit_tool="write_text_file",
    )

    # Gemini 3.8 retains the documented 3.7 limits, thinking levels, and Flex support.
    GEMINI_38_FLASH = GEMINI_37_FLASH.model_copy()

    # Gemini 4 shares a unified 1M input/output window. Keep the normal 64K
    # streaming output cap here; larger outputs require long-decode continuation.
    # https://aistudio.google.com/docs/models/gemini-4-argon
    GEMINI_4_STANDARD = GEMINI_38_FLASH.model_copy(
        update={"reasoning_effort_spec": GOOGLE_GEMINI_4_THINKING_LEVEL_SPEC, "ptc_enabled": True}
    )
    # https://aistudio.google.com/docs/models/gemini-helium
    GEMINI_HELIUM = GEMINI_4_STANDARD.model_copy(
        update={"reasoning_effort_spec": GOOGLE_GEMINI_HELIUM_THINKING_LEVEL_SPEC}
    )
    GEMINI_4_HYDROGEN = GEMINI_4_STANDARD.model_copy(
        update={"reasoning_effort_spec": GOOGLE_GEMINI_4_HYDROGEN_THINKING_LEVEL_SPEC}
    )
    # Neon shares Hydrogen's limits and thinking levels (low..xhigh, default high).
    # https://aistudio.google.com/docs/models/gemini-4-neon
    GEMINI_4_NEON = GEMINI_4_HYDROGEN.model_copy()

    GEMINI_2_FLASH = _gemini(
        max_output_tokens=8192,
    )

    KIMI_MOONSHOT_INSTRUCT = ModelParameters(
        context_window=262144,
        max_output_tokens=16384,
        tokenizes=TEXT_ONLY,
        json_mode="schema",
        default_provider=Provider.HUGGINGFACE,
    )
    KIMI_MOONSHOT_THINKING = ModelParameters(
        context_window=262144,
        max_output_tokens=16384,
        tokenizes=TEXT_ONLY,
        json_mode="schema",
        structured_tool_policy="no_tools",
        reasoning="reasoning_content",
        default_provider=Provider.HUGGINGFACE,
    )
    KIMI_MOONSHOT_25 = ModelParameters(
        context_window=262144,
        max_output_tokens=16384,
        tokenizes=OPENAI_VISION,
        json_mode="schema",
        reasoning="reasoning_content",
        reasoning_effort_spec=KIMI_REASONING_TOGGLE_SPEC,
        default_provider=Provider.HUGGINGFACE,
        model_specific="You have vision capabilities.",
    )
    KIMI_MOONSHOT_26 = ModelParameters(
        context_window=262144,
        max_output_tokens=16384,
        # Kimi K2.6 is multimodal, but video remains experimental and is only
        # supported in Moonshot's official API for now.
        tokenizes=OPENAI_VISION,
        json_mode="schema",
        structured_tool_policy="no_tools",
        reasoning="reasoning_content",
        reasoning_effort_spec=KIMI_REASONING_TOGGLE_SPEC,
        default_provider=Provider.HUGGINGFACE,
        model_specific="You have vision capabilities.",
    )

    KIMI_MOONSHOT_27_CODE = ModelParameters(
        context_window=262144,
        max_output_tokens=16384,
        # Kimi K2.6 is multimodal, but video remains experimental and is only
        # supported in Moonshot's official API for now.
        tokenizes=OPENAI_VISION,
        json_mode="schema",
        structured_tool_policy="no_tools",
        reasoning="reasoning_content",
        default_provider=Provider.HUGGINGFACE,
        model_specific="You have vision capabilities.",
    )
    KIMI_K3 = ModelParameters(
        context_window=1_048_576,
        max_output_tokens=131_072,
        tokenizes=KIMI_K3_MULTIMODAL,
        json_mode="schema",
        structured_tool_policy="no_tools",
        reasoning="reasoning_content",
        reasoning_effort_spec=KIMI_K3_REASONING_EFFORT_SPEC,
        stream_mode="manual",
        default_provider=Provider.MOONSHOT,
        model_specific="You have image and video understanding capabilities.",
        shell_output_byte_limit=16_000,
    )
    KIMI_K3_HF = _model_variant(
        KIMI_K3,
        tokenizes=OPENAI_VISION,
        default_provider=Provider.HUGGINGFACE,
        model_specific="You have image understanding capabilities.",
    )

    # K3.1 keeps K3's API limits and reasoning contract; PTC is validated on both routes.
    KIMI_K31 = _model_variant(KIMI_K3, ptc_enabled=True)
    KIMI_K31_HF = _model_variant(KIMI_K3_HF, ptc_enabled=True)

    NEMOTRON_CASCADE_3 = ModelParameters(
        context_window=1_048_576,
        max_output_tokens=131_072,  # Client budget; no separate published output limit.
        tokenizes=TEXT_ONLY,
        json_mode=None,
        reasoning="reasoning_content",
        reasoning_effort_spec=GLM_REASONING_TOGGLE_SPEC,
        default_provider=Provider.HUGGINGFACE,
        default_temperature=1.0,
        ptc_enabled=True,
    )

    # Glimmer 1.5 has a 1M context and defaults to xhigh. Do not inherit
    # the original Glimmer's Together-specific streaming workaround.
    MUSE_GLIMMER_15 = ModelParameters(
        context_window=1_048_576,
        max_output_tokens=131_072,  # Client budget, not a separate limit in the model card.
        tokenizes=[*OPENAI_VISION, "video/mp4", "video/webm"],
        json_mode=None,
        reasoning="reasoning_content",
        openresponses_plain_reasoning=True,
        reasoning_effort_spec=_effort_spec(["low", "medium", "high", "xhigh"], default="xhigh"),
        default_provider=Provider.HUGGINGFACE,
        default_temperature=1.0,
    )

    MUSE_GLIMMER_HF = ModelParameters(
        context_window=131_072,
        max_output_tokens=128_000,
        tokenizes=OPENAI_VISION,
        json_mode=None,
        reasoning="stream",
        reasoning_effort_spec=MUSE_GLIMMER_REASONING_EFFORT_SPEC,
        # Together emits null id/type/name continuation fragments for streamed tool calls.
        stream_mode="manual",
        default_provider=Provider.HUGGINGFACE,
        model_specific="You have image understanding capabilities.",
    )

    BEAM_1_HF = ModelParameters(
        context_window=1_048_576,
        max_output_tokens=131_072,
        tokenizes=TEXT_ONLY,
        json_mode="schema",
        # Both HF upstreams require reasoning on every assistant turn.
        reasoning="reasoning_content",
        reasoning_effort_spec=BEAM_1_REASONING_EFFORT_SPEC,
        default_provider=Provider.HUGGINGFACE,
    )

    NEMOCHONK_NANO = ModelParameters(
        context_window=1_048_576,
        max_output_tokens=262_144,
        ptc_enabled=True,
        tokenizes=OPENAI_VISION,
        json_mode="schema",
        reasoning="reasoning_content",
        openresponses_plain_reasoning=True,
        # Leave the default to the deployment: HF Mistral advertises high, vLLM uses low.
        reasoning_effort_spec=ReasoningEffortSpec(
            kind="effort", allowed_efforts=["low", "high", "max"]
        ),
        default_provider=Provider.HUGGINGFACE,
    )

    # No published output ceiling: 128K is a nominal budget; the route omits max_tokens.
    INKLING_2_SMALL_HF = ModelParameters(
        context_window=1_048_576,
        max_output_tokens=128_000,
        tokenizes=OPENAI_VISION,
        json_mode="schema",
        structured_tool_policy="defer",
        reasoning="reasoning_content",
        reasoning_effort_spec=INKLING_2_REASONING_EFFORT_SPEC,
        default_provider=Provider.HUGGINGFACE,
    )

    GROK_43 = ModelParameters(
        context_window=1_000_000,
        max_output_tokens=65535,
        tokenizes=XAI_VISION,
        json_mode="schema",
        structured_tool_policy="always",
        reasoning="openai",
        reasoning_effort_spec=XAI_GROK_43_REASONING_EFFORT_SPEC,
        default_provider=Provider.XAI,
        response_transports=("sse", "websocket"),
        response_websocket_providers=(Provider.XAI,),
        process_poll_default_wait_seconds=240,
        shell_tool_profile="grok_shell",
    )

    GROK_45 = ModelParameters(
        context_window=500_000,
        max_output_tokens=500_000,
        tokenizes=XAI_VISION,
        json_mode="schema",
        structured_tool_policy="always",
        reasoning="openai",
        reasoning_effort_spec=XAI_GROK_43_REASONING_EFFORT_SPEC,
        default_provider=Provider.XAI,
        response_transports=("sse", "websocket"),
        response_websocket_providers=(Provider.XAI,),
        managed_process_poll_folding=True,
        process_poll_default_wait_seconds=240,
        shell_output_byte_limit=16_000,
        shell_tool_profile="grok_shell",
    )

    GROK_46 = _model_variant(GROK_45, reasoning_effort_spec=XAI_GROK_46_REASONING_EFFORT_SPEC)

    # Grok 4.7 doubles its rates above 200k context: compact at 190k, leaving headroom
    # for the next message and tool results before the next request.
    GROK_47 = _model_variant(GROK_46, compaction_trigger_tokens=190_000)
    GROK_47_FAST = _model_variant(GROK_47, fast=True)

    MUSE_SPARK = ModelParameters(
        context_window=1_048_576,
        max_output_tokens=65535,
        tokenizes=META_AI_MULTIMODAL,
        json_mode="schema",
        structured_tool_policy="always",
        reasoning="openai",
        reasoning_effort_spec=MUSE_SPARK_REASONING_EFFORT_SPEC,
        default_provider=Provider.META_AI,
        response_transports=("sse",),
        model_specific="You have vision capabilities.",
    )

    # H U G G I N G F A C E - max output tokens are not documented, using 16k as a reasonable default
    GLM_46 = ModelParameters(
        context_window=202752,
        max_output_tokens=8192,
        tokenizes=TEXT_ONLY,
        json_mode="schema",
        reasoning="reasoning_content",
        stream_mode="manual",
    )

    GLM_47 = ModelParameters(
        context_window=202752,
        max_output_tokens=65536,  # default from https://docs.z.ai/guides/overview/concept-param#token-usage-calculation - max is 131072
        tokenizes=TEXT_ONLY,
        json_mode="schema",
        reasoning="reasoning_content",
        reasoning_effort_spec=GLM_REASONING_TOGGLE_SPEC,
        stream_mode="manual",
    )

    GLM_5 = ModelParameters(
        context_window=202800,
        max_output_tokens=131072,
        tokenizes=TEXT_ONLY,
        json_mode="schema",
        reasoning="reasoning_content",
        reasoning_effort_spec=GLM_REASONING_TOGGLE_SPEC,
        stream_mode="manual",
    )

    GLM_5_2 = ModelParameters(
        context_window=1_000_000,
        max_output_tokens=131072,
        tokenizes=TEXT_ONLY,
        json_mode="object",
        reasoning="reasoning_content",
        reasoning_effort_spec=GLM_52_REASONING_EFFORT_SPEC,
        stream_mode="manual",
        default_provider=Provider.HUGGINGFACE,
    )

    GLM_5_3 = ModelParameters(
        context_window=1_000_000,
        max_output_tokens=131072,
        tokenizes=TEXT_ONLY,
        json_mode="object",
        reasoning="reasoning_content",
        reasoning_effort_spec=GLM_53_REASONING_EFFORT_SPEC,
        stream_mode="manual",
        default_provider=Provider.ZAI,
    )

    GLM_5_3_FLASH = ModelParameters(
        ptc_enabled=True,
        context_window=1_000_000,
        max_output_tokens=131072,
        tokenizes=ZAI_GLM_53_FLASH_MULTIMODAL,
        json_mode="object",
        reasoning="reasoning_content",
        reasoning_effort_spec=GLM_53_REASONING_EFFORT_SPEC,
        stream_mode="manual",
        default_provider=Provider.ZAI,
        fast=True,
    )

    # HF Router advertises text-only input even though the checkpoint has a vision tower.
    GLM_5_4_HF = _model_variant(
        GLM_5_3,
        default_provider=Provider.HUGGINGFACE,
        context_window=1_048_576,
        max_output_tokens=943_718,
        json_mode="schema",
        structured_tool_policy="defer",
        ptc_enabled=True,
    )

    HY4_FLASH_DEV = ModelParameters(
        context_window=960000,
        max_output_tokens=65536,
        tokenizes=OPENAI_VISION,
        json_mode="schema",
        reasoning="reasoning_content",
        reasoning_effort_spec=HY4_FLASH_REASONING_EFFORT_SPEC,
        stream_mode="manual",
        default_provider=Provider.TENCENT_EVAL,
        fast=True,
    )

    HY4_HF = ModelParameters(
        ptc_enabled=True,
        context_window=1_048_576,
        max_output_tokens=65536,
        tokenizes=OPENAI_VISION,
        json_mode="schema",
        reasoning="reasoning_content",
        reasoning_effort_spec=HY4_FLASH_REASONING_EFFORT_SPEC,
        stream_mode="manual",
        default_provider=Provider.HUGGINGFACE,
    )

    HY4_FLASH_HF = _model_variant(HY4_HF, fast=True)
    HY41_FLASH_HF = _model_variant(HY4_FLASH_HF, max_output_tokens=131_072)

    AMAZON_ERGO_HF = ModelParameters(
        context_window=1_048_576,
        max_output_tokens=131_072,
        tokenizes=TEXT_ONLY,
        json_mode="schema",
        structured_tool_policy="defer",
        reasoning="reasoning_content",
        default_provider=Provider.HUGGINGFACE,
    )

    _minimax = partial(
        ModelParameters,
        max_output_tokens=131072,
        json_mode="schema",
        reasoning="reasoning_content",
        stream_mode="manual",
    )
    MINIMAX_21 = _minimax(
        context_window=202752,
        tokenizes=TEXT_ONLY,
    )
    MINIMAX_25 = _minimax(
        context_window=202752,
        tokenizes=TEXT_ONLY,
        structured_tool_policy="no_tools",
    )
    MINIMAX_27 = _minimax(
        context_window=192200,
        tokenizes=TEXT_ONLY,
        structured_tool_policy="no_tools",
    )
    MINIMAX_3 = _minimax(
        context_window=1_000_000,
        tokenizes=OPENAI_VISION,
        structured_tool_policy="no_tools",
    )
    HF_PROVIDER_DEEPSEEK31 = ModelParameters(
        context_window=163_800,
        max_output_tokens=8192,
        tokenizes=TEXT_ONLY,
        json_mode="schema",
        structured_tool_policy="no_tools",
        default_provider=Provider.HUGGINGFACE,
    )

    HF_PROVIDER_DEEPSEEK32 = ModelParameters(
        context_window=163_800,
        max_output_tokens=8192,
        tokenizes=TEXT_ONLY,
        json_mode="schema",
        structured_tool_policy="no_tools",
        reasoning="gpt_oss",
        default_provider=Provider.HUGGINGFACE,
    )

    HF_PROVIDER_DEEPSEEK4_PRO = ModelParameters(
        context_window=1_048_576,
        max_output_tokens=393_216,
        tokenizes=TEXT_ONLY,
        json_mode="schema",
        structured_tool_policy="no_tools",
        reasoning="reasoning_content",
        default_provider=Provider.HUGGINGFACE,
    )

    HF_PROVIDER_QWEN3_NEXT = ModelParameters(
        context_window=262_000, max_output_tokens=8192, tokenizes=TEXT_ONLY
    )

    HF_PROVIDER_QWEN35 = ModelParameters(
        context_window=262_144,
        max_output_tokens=65_536,
        tokenizes=QWEN_MULTIMODAL,
        json_mode="object",
        structured_tool_policy="no_tools",
        reasoning="reasoning_content",
        reasoning_effort_spec=GLM_REASONING_TOGGLE_SPEC,
        default_provider=Provider.HUGGINGFACE,
    )

    HF_PROVIDER_QWEN36 = ModelParameters(
        context_window=262_144,
        max_output_tokens=65_536,
        tokenizes=TEXT_ONLY,
        json_mode=None,
        structured_tool_policy="no_tools",
        reasoning="reasoning_content",
        reasoning_effort_spec=GLM_REASONING_TOGGLE_SPEC,
        default_provider=Provider.HUGGINGFACE,
    )

    HF_PROVIDER_QWEN38 = ModelParameters(
        context_window=262_144,
        max_output_tokens=131_072,
        tokenizes=QWEN38_MULTIMODAL,
        json_mode="object",
        structured_tool_policy="defer",
        shell_tool_profile="grok_shell",
        reasoning="reasoning_content",
        reasoning_effort_spec=QWEN38_REASONING_EFFORT_SPEC,
        default_provider=Provider.HUGGINGFACE,
        default_temperature=1.0,
    )

    HF_PROVIDER_QWEN38_2_4T = ModelParameters(
        ptc_enabled=True,
        context_window=1_000_000,
        max_output_tokens=131_072,
        tokenizes=TEXT_ONLY,
        json_mode="object",
        structured_tool_policy="defer",
        shell_tool_profile="grok_shell",
        reasoning="reasoning_content",
        reasoning_effort_spec=QWEN38_REASONING_EFFORT_SPEC,
        default_provider=Provider.HUGGINGFACE,
        default_temperature=1.0,
    )

    HF_PROVIDER_QWEN4_35B = ModelParameters(
        context_window=1_048_576,
        max_output_tokens=131_072,
        tokenizes=QWEN38_MULTIMODAL,
        json_mode="object",
        structured_tool_policy="defer",
        reasoning="reasoning_content",
        reasoning_effort_spec=QWEN4_REASONING_EFFORT_SPEC,
        compaction_trigger_tokens=300_000,
        default_provider=Provider.HUGGINGFACE,
        default_temperature=1.0,
        ptc_enabled=True,
    )

    # Groq-hosted Qwen3.6-27B. Groq's OpenAI-compatible API returns reasoning in
    # a separate `reasoning` delta field when `reasoning_format=parsed`, which
    # fast-agent extracts and streams via the "stream" reasoning mode. Capability
    # values reflect Groq's published model metadata (text+image input, JSON
    # object mode, 131k context, 32k output).
    GROQ_QWEN36_27B = ModelParameters(
        context_window=131_072,
        max_output_tokens=30_000,
        tokenizes=QWEN_MULTIMODAL,
        json_mode="object",
        reasoning="stream",
        reasoning_effort_spec=GROQ_REASONING_TOGGLE_SPEC,
        default_provider=Provider.GROQ,
    )

    HF_PROVIDER_GEMMA4_31B = ModelParameters(
        context_window=131_000,
        max_output_tokens=40_000,
        tokenizes=OPENAI_VISION,
        json_mode="schema",
        structured_tool_policy="no_tools",
        reasoning="reasoning_content",
        reasoning_effort_spec=GEMMA4_REASONING_EFFORT_SPEC,
        default_provider=Provider.HUGGINGFACE,
        model_specific=(
            "You have vision capabilities. Image inputs are supported via the Chat "
            "Completions API as base64 PNG or JPEG data URIs only; external image "
            "URLs are not supported."
        ),
    )

    # https://www.alibabacloud.com/help/en/model-studio/qwen3-8-flash
    ALIYUN_QWEN38_FLASH = ModelParameters(
        context_window=1_000_000,
        max_output_tokens=131_072,
        tokenizes=QWEN38_MULTIMODAL,
        json_mode="schema",
        reasoning="reasoning_content",
        reasoning_effort_spec=ReasoningEffortSpec(
            kind="toggle",
            default=ReasoningEffortSetting(kind="toggle", value=False),
        ),
        default_provider=Provider.ALIYUN,
        fast=True,
    )
    ALIYUN_QWEN3_MODERN = ModelParameters(
        context_window=256_000,
        max_output_tokens=64_000,
        tokenizes=TEXT_ONLY,
        default_provider=Provider.ALIYUN,
    )

    # Model configuration database
    # KEEP ALL LOWER CASE KEYS
    MODELS: ClassVar[dict[str, ModelParameters]] = {
        # internal models
        "passthrough": FAST_AGENT_STANDARD,
        "silent": FAST_AGENT_STANDARD,
        "playback": FAST_AGENT_STANDARD,
        "slow": FAST_AGENT_STANDARD,
        # aliyun models
        "qwen-turbo": _with_fast(QWEN_STANDARD),
        "qwen-plus": QWEN_STANDARD,
        "qwen-max": QWEN_STANDARD,
        "qwen-long": ModelParameters(
            context_window=10000000,
            max_output_tokens=8192,
            tokenizes=TEXT_ONLY,
            default_provider=Provider.ALIYUN,
        ),
        # OpenAI Models (vanilla aliases and versioned)
        "gpt-4.1": OPENAI_4_1_SERIES,
        "gpt-4.1-mini": _with_fast(OPENAI_4_1_SERIES),
        "gpt-4.1-nano": _with_fast(OPENAI_4_1_SERIES),
        "gpt-4.1-2025-04-14": OPENAI_4_1_SERIES,
        "gpt-4.1-mini-2025-04-14": OPENAI_4_1_SERIES,
        "gpt-4.1-nano-2025-04-14": OPENAI_4_1_SERIES,
        "gpt-4o": OPENAI_4O_SERIES,
        "gpt-4o-mini": OPENAI_4O_SERIES,
        "gpt-4o-2024-11-20": OPENAI_4O_SERIES,
        "gpt-4o-mini-2024-07-18": OPENAI_4O_SERIES,
        "o1": OPENAI_O_SERIES,
        "o1-mini": OPENAI_O_SERIES,
        "o1-preview": OPENAI_O_SERIES,
        "o1-2024-12-17": OPENAI_O_SERIES,
        "o3": OPENAI_O3_SERIES,
        "o3-pro": ModelParameters(
            context_window=200_000, max_output_tokens=100_000, tokenizes=TEXT_ONLY
        ),
        "o3-mini": OPENAI_O3_MINI_SERIES,
        "o4-mini": OPENAI_O3_SERIES,
        "o3-2025-04-16": OPENAI_O3_SERIES,
        "o3-mini-2025-01-31": OPENAI_O3_MINI_SERIES,
        "o4-mini-2025-04-16": OPENAI_O3_SERIES,
        "gpt-5": OPENAI_GPT_5,
        "gpt-5-mini": _with_fast(OPENAI_GPT_5),
        "gpt-5-nano": _with_fast(OPENAI_GPT_5),
        "gpt-5-nano-2025-08-07": _with_fast(OPENAI_GPT_5),
        "gpt-5.1": OPENAI_GPT_5_2,
        "gpt-5.3-codex": OPENAI_GPT_CODEX.model_copy(
            update={
                "response_service_tiers": ("fast",),
                "model_specific": GPT_53_PLUS_MODEL_SPECIFIC,
            }
        ),
        "gpt-5.4": OPENAI_GPT_CODEX.model_copy(
            update={
                "reasoning_effort_spec": OPENAI_GPT_51_CLASS_REASONING,
                "model_specific": GPT_53_PLUS_MODEL_SPECIFIC,
            }
        ),
        "gpt-5.5": OPENAI_GPT_CODEX.model_copy(
            update={
                "reasoning_effort_spec": OPENAI_GPT_51_CLASS_REASONING,
                "model_specific": GPT_53_PLUS_MODEL_SPECIFIC,
                "process_poll_default_wait_seconds": 240,
            }
        ),
        "gpt-5.6": OPENAI_GPT_56,
        "gpt-5.6-sol": OPENAI_GPT_56,
        "gpt-5.6-terra": _with_fast(OPENAI_GPT_56),
        "gpt-5.6-luna": _with_fast(OPENAI_GPT_56_LUNA),
        GPT_63_ASTRA_MODEL: OPENAI_GPT_63_ASTRA,
        "gpt-6.2-astra": OPENAI_GPT_62_ASTRA,
        "gpt-6.2-sol": OPENAI_GPT_62_SOL,
        "gpt-6-astra": OPENAI_GPT_6_ASTRA,
        "gpt-6.1-sol": OPENAI_GPT_61_SOL,
        "gpt-6.1-terra": OPENAI_GPT_61_TERRA,
        "gpt-6-sol": OPENAI_GPT_6_SOL,
        "gpt-6-luna": _with_fast(OPENAI_GPT_6_LUNA),
        "gpt-5.4-mini": OPENAI_GPT_54_SMALL.model_copy(
            update={"model_specific": GPT_53_PLUS_MODEL_SPECIFIC}
        ),
        "gpt-5.4-nano": OPENAI_GPT_54_SMALL.model_copy(
            update={
                "response_websocket_providers": (Provider.RESPONSES,),
                "model_specific": GPT_53_PLUS_MODEL_SPECIFIC,
            }
        ),
        "gpt-5.3-codex-spark": _with_fast(
            OPENAI_GPT_CODEX_SPARK.model_copy(update={"model_specific": GPT_53_PLUS_MODEL_SPECIFIC})
        ),
        "gpt-5.2": OPENAI_GPT_5_2.model_copy(
            update={
                "response_transports": ("sse", "websocket"),
                "response_websocket_providers": (Provider.RESPONSES,),
            }
        ),
        "gpt-5.3-chat-latest": _with_fast(params=OPENAI_CHAT53_INSTANT),
        "chat-latest": _with_fast(params=OPENAI_CHAT53_INSTANT),
        # Anthropic Models
        "claude-3-5-haiku": ANTHROPIC_35_SERIES,
        "claude-3-5-haiku-20241022": ANTHROPIC_35_SERIES,
        "claude-3-5-haiku-latest": _with_fast(ANTHROPIC_35_SERIES),
        "claude-sonnet-4-0": _with_long_context(
            ANTHROPIC_SONNET_4_LEGACY, ANTHROPIC_LONG_CONTEXT_WINDOW
        ),
        "claude-sonnet-4-20250514": _with_long_context(
            ANTHROPIC_SONNET_4_LEGACY, ANTHROPIC_LONG_CONTEXT_WINDOW
        ),
        "claude-sonnet-4-5": _with_long_context(
            ANTHROPIC_SONNET_4_VERSIONED, ANTHROPIC_LONG_CONTEXT_WINDOW
        ),
        "claude-sonnet-4-5-20250929": _with_long_context(
            ANTHROPIC_SONNET_4_VERSIONED, ANTHROPIC_LONG_CONTEXT_WINDOW
        ),
        "claude-sonnet-4-6": ANTHROPIC_SONNET_46,
        "claude-sonnet-5": ANTHROPIC_SONNET_5,
        "claude-sonnet-5-5": ANTHROPIC_SONNET_55,
        "claude-sonnet-5-6": ANTHROPIC_56,
        "claude-opus-4-0": ANTHROPIC_OPUS_4_LEGACY,
        "claude-opus-4-1": ANTHROPIC_OPUS_4_VERSIONED,
        "claude-opus-4-5": ANTHROPIC_OPUS_4_VERSIONED,
        "claude-opus-4-6": ANTHROPIC_OPUS_46,
        "claude-opus-4-7": ANTHROPIC_OPUS_47,
        "claude-opus-4-8": ANTHROPIC_OPUS_48,
        "claude-opus-5": ANTHROPIC_OPUS_5,
        "claude-opus-5-5": ANTHROPIC_OPUS_55,
        "claude-opus-5-6": ANTHROPIC_56,
        "claude-fable-5": ANTHROPIC_FABLE_5,
        "claude-fable-5-1": ANTHROPIC_FABLE_51,
        "claude-fable-5-2": ANTHROPIC_FABLE_52,
        "claude-opus-4-20250514": ANTHROPIC_OPUS_4_LEGACY,
        "claude-haiku-4-5-20251001": ANTHROPIC_SONNET_4_VERSIONED,
        "claude-haiku-4-5": _with_fast(ANTHROPIC_SONNET_4_VERSIONED),
        "claude-haiku-5-5": _with_fast(ANTHROPIC_HAIKU_55),
        # DeepSeek Models
        "deepseek-flash": _with_fast(DEEPSEEK_V41_FLASH),
        # Retired native IDs redirect to V4.1 Flash; HF snapshots above stay historical.
        "deepseek-v4-flash": _with_fast(DEEPSEEK_V41_FLASH),
        "deepseek-v4-flash-vision-exp": _with_fast(DEEPSEEK_V41_FLASH),
        "deepseek-v4-pro": DEEPSEEK_V4_PRO,
        "deepseek-ai/deepseek-v4-flash-0731": _with_fast(DEEPSEEK_V4_FLASH_HF),
        "deepseek-ai/deepseek-v4.1-flash": _with_fast(DEEPSEEK_V41_FLASH_SEPT_HF),
        "deepseek-ai/deepseek-v4.1-flash-1017": _with_fast(DEEPSEEK_V41_FLASH_HF),
        "deepseek-ai/deepseek-v4.1-flash-1214": _with_fast(DEEPSEEK_V41_FLASH_HF),
        # Z.ai models
        "glm-5.2": GLM_5_2.model_copy(update={"default_provider": Provider.ZAI}),
        "glm-5.3": GLM_5_3,
        "glm-5.3-flash": GLM_5_3_FLASH,
        # Tencent Eval models
        "hy4-flash-dev": HY4_FLASH_DEV,
        "tencent/hy4": HY4_HF,
        "tencent/hy4-flash": HY4_FLASH_HF,
        "tencent/hy4.1-flash": HY41_FLASH_HF,
        # Amazon FMR models
        "amazon-fmr/ergo": AMAZON_ERGO_HF,
        # Google Gemini Models (vanilla aliases and versioned)
        "gemini-4-argon": GEMINI_4_STANDARD,
        "gemini-helium": _with_fast(GEMINI_HELIUM),
        "gemini-4-hydrogen": _with_fast(GEMINI_4_HYDROGEN),
        "gemini-4-carbon": GEMINI_4_STANDARD,
        "gemini-4-neon": GEMINI_4_NEON,
        "gemini-2.0-flash": _with_fast(GEMINI_2_FLASH),
        "gemini-2.5-pro": GEMINI_25_STANDARD,
        "gemini-2.5-flash": _with_fast(GEMINI_25_STANDARD),
        "gemini-3.8-flash": _with_fast(GEMINI_38_FLASH),
        "gemini-3.7-flash": _with_fast(GEMINI_37_FLASH),
        "gemini-3.5-flash": _with_fast(GEMINI_STANDARD_STRUCTURED),
        "gemini-3-pro-preview": GEMINI_STANDARD,
        "gemini-3-flash-preview": GEMINI_STANDARD_STRUCTURED,
        "gemini-3.1-pro-preview": GEMINI_STANDARD_STRUCTURED,
        "gemini-3.1-flash-lite-preview": _with_fast(GEMINI_STANDARD),
        # xAI Grok Models
        "grok-4.3": GROK_43,
        "grok-4.5": GROK_45,
        "grok-4.6": GROK_46,
        "grok-4.7": GROK_47,
        "grok-4.7-build-fast": GROK_47_FAST,
        "muse-spark-1.2": MUSE_SPARK,
        "muse-spark-1.2-contributor": MUSE_SPARK,
        "muse-spark-1.3": MUSE_SPARK,
        "muse-spark-1.3-contributor": MUSE_SPARK,
        "muse-spark-1.1": MUSE_SPARK,
        "moonshotai/kimi-k2": _with_fast(KIMI_MOONSHOT_INSTRUCT),
        "moonshotai/kimi-k2-instruct-0905": _with_fast(KIMI_MOONSHOT_INSTRUCT),
        "moonshotai/kimi-k2-thinking": KIMI_MOONSHOT_THINKING,
        "moonshotai/kimi-k2.5": KIMI_MOONSHOT_25,
        "moonshotai/kimi-k2.6": KIMI_MOONSHOT_26,
        "moonshotai/kimi-k2.7-code": KIMI_MOONSHOT_27_CODE,
        "moonshotai/kimi-k3": KIMI_K3_HF,
        "moonshotai/kimi-k3.1-pro": KIMI_K31_HF,
        "nvidia/nemotron-labs-cascade-3-30b-a3b": NEMOTRON_CASCADE_3,
        "meta-models/muse-glimmer-30b": MUSE_GLIMMER_HF,
        "meta-models/muse-glimmer-1.5-30b": MUSE_GLIMMER_15,
        "meta-models/muse-glimmer-1.5-30b-nvfp4": MUSE_GLIMMER_15,
        "reflection/beam-1.0-501b-a23b": BEAM_1_HF,
        "mistralai/nemochonk-nano-95b-a7b-preview": NEMOCHONK_NANO,
        "thinkingmachines/inkling-2-small": INKLING_2_SMALL_HF,
        "thinkingmachines/inkling-2-mini": INKLING_2_SMALL_HF,
        "kimi-k3": KIMI_K3,
        "kimi-k3.1-pro": KIMI_K31,
        "qwen/qwen3-32b": QWEN3_REASONER,
        "openai/gpt-oss-120b": OPENAI_GPT_OSS_SERIES,  # https://cookbook.openai.com/articles/openai-harmony
        "openai/gpt-oss-20b": OPENAI_GPT_OSS_SERIES,  # tool/reasoning interleave guidance
        "zai-org/glm-4.6": GLM_46,
        "zai-org/glm-4.7": GLM_47,
        "zai-org/glm-5": _with_fast(GLM_5),
        "zai-org/glm-5.1": _with_fast(
            GLM_5.model_copy(update={"structured_tool_policy": "no_tools"})
        ),
        "zai-org/glm-5.2": _with_fast(
            GLM_5_2.model_copy(update={"structured_tool_policy": "no_tools"})
        ),
        "zai-org/glm-5.3": GLM_5_3.model_copy(update={"default_provider": Provider.HUGGINGFACE}),
        "zai-org/glm-5.3-flash": GLM_5_3_FLASH.model_copy(
            update={
                "default_provider": Provider.HUGGINGFACE,
                # Only image input is verified through HF, not native Z.ai PDF/video.
                "tokenizes": ["text/plain", "image/jpeg", "image/png"],
            }
        ),
        "zai-org/glm-5.4": GLM_5_4_HF,
        "minimaxai/minimax-m2": GLM_46,
        "minimaxai/minimax-m2.1": MINIMAX_21,
        "minimaxai/minimax-m2.5": MINIMAX_25,
        "minimaxai/minimax-m2.7": MINIMAX_27,
        "minimaxai/minimax-m3": MINIMAX_3,
        "qwen/qwen3-next-80b-a3b-instruct": HF_PROVIDER_QWEN3_NEXT,
        "qwen/qwen3.5-397b-a17b": HF_PROVIDER_QWEN35,
        "qwen/qwen3.6-35b-a3b": HF_PROVIDER_QWEN36,
        "qwen/qwen3.6-27b": GROQ_QWEN36_27B,
        "qwen/qwen3.8-27b": HF_PROVIDER_QWEN38,
        "qwen/qwen3.8-2.4t-a95b": HF_PROVIDER_QWEN38_2_4T,
        "qwen/qwen4-35b-a3b": HF_PROVIDER_QWEN4_35B,
        "qwen/qwen4-35b-a3b-fp8": HF_PROVIDER_QWEN4_35B,
        "google/gemma-4-31b-it": HF_PROVIDER_GEMMA4_31B,
        "google/gemma-4-26b-a4b-it": HF_PROVIDER_GEMMA4_31B,
        "deepseek-ai/deepseek-v3.1": HF_PROVIDER_DEEPSEEK31,
        "deepseek-ai/deepseek-v3.2": HF_PROVIDER_DEEPSEEK32,
        "deepseek-ai/deepseek-v4-pro": HF_PROVIDER_DEEPSEEK4_PRO,
        # aliyun modern
        "qwen3.8-flash": ALIYUN_QWEN38_FLASH,
        "qwen3-max": ALIYUN_QWEN3_MODERN,
    }
    _PROVIDER_MODEL_OVERRIDES: ClassVar[dict[tuple[Provider, str], ModelParameters]] = {
        (Provider.CODEX_RESPONSES, model): params.model_copy(update={"context_window": 372_000})
        for model, params in (
            ("gpt-5.6", OPENAI_GPT_56),
            ("gpt-5.6-sol", OPENAI_GPT_56),
            ("gpt-5.6-terra", _with_fast(OPENAI_GPT_56)),
            ("gpt-5.6-luna", _with_fast(OPENAI_GPT_56_LUNA)),
        )
    }
    # Chat Completions rejects function tools together with Astra reasoning effort.
    _PROVIDER_MODEL_OVERRIDES[Provider.OPENAI, GPT_63_ASTRA_MODEL] = _model_variant(
        OPENAI_GPT_63_ASTRA, ptc_enabled=False
    )
    # GPT-6 extended windows are opt-in and route-specific.
    _PROVIDER_MODEL_OVERRIDES.update(
        {
            (provider, model): _with_long_context(params, window)
            for model, params in (
                (GPT_63_ASTRA_MODEL, OPENAI_GPT_63_ASTRA_RESPONSES),
                ("gpt-6.2-astra", OPENAI_GPT_62_ASTRA),
                ("gpt-6.2-sol", OPENAI_GPT_62_SOL),
                ("gpt-6-astra", OPENAI_GPT_6_ASTRA),
                ("gpt-6.1-sol", OPENAI_GPT_61_SOL),
                ("gpt-6.1-terra", OPENAI_GPT_61_TERRA),
                ("gpt-6-sol", OPENAI_GPT_6_SOL),
                ("gpt-6-luna", _with_fast(OPENAI_GPT_6_LUNA)),
            )
            for provider, window in (
                (Provider.RESPONSES, 1_050_000),
                (Provider.CODEX_RESPONSES, 872_000),
            )
        }
    )
    # Keep the intentional high-effort defaults on the Codex subscription route.
    # GPT-6.1/6.2 Sol have a 500k base window; their opt-in long window is unchanged.
    for _model, _window in (
        (GPT_63_ASTRA_MODEL, None),
        ("gpt-6.2-astra", None),
        ("gpt-6.2-sol", 500_000),
        ("gpt-6-astra", None),
        ("gpt-6.1-sol", 500_000),
        ("gpt-6.1-terra", None),
        ("gpt-6-luna", None),
    ):
        _codex_params = _with_default_effort(
            _PROVIDER_MODEL_OVERRIDES[(Provider.CODEX_RESPONSES, _model)],
            "high",
            context_window=_window,
        )
        # Live Codex catalog advertises Ultrafast only for GPT-6.2 Sol; other GPT-6
        # models advertise Fast (priority) only on the ChatGPT Codex route.
        if _model in {"gpt-6.2-astra", "gpt-6-astra", "gpt-6.1-sol"}:
            _codex_params = _codex_params.model_copy(update={"response_service_tiers": ("fast",)})
        _PROVIDER_MODEL_OVERRIDES[(Provider.CODEX_RESPONSES, _model)] = _codex_params
    del _model, _window
    _PROVIDER_MODEL_OVERRIDES[Provider.ZAI, "glm-5.2"] = _model_variant(
        GLM_5_2,
        default_provider=Provider.ZAI,
        process_poll_default_wait_seconds=240,
    )
    # https://console.groq.com/docs/model/openai/gpt-oss-120b
    _PROVIDER_MODEL_OVERRIDES[Provider.GROQ, "openai/gpt-oss-120b"] = _model_variant(
        OPENAI_GPT_OSS_SERIES, max_output_tokens=65_536, fast=True
    )
    # These HF routes can skip the tool or reject combined schema+tools requests.
    # Defer structured output: tools first, then a schema-only turn.
    # Native Z.ai and other routes sharing these constants keep their policy.
    for _model in (
        "zai-org/glm-5",
        "zai-org/glm-5.3",
        "zai-org/glm-5.3-flash",
        "moonshotai/kimi-k2.5",
        "moonshotai/kimi-k2.6",
        "minimaxai/minimax-m2.5",
        "meta-models/muse-glimmer-30b",
        "tencent/hy4",
    ):
        _PROVIDER_MODEL_OVERRIDES[(Provider.HUGGINGFACE, _model)] = MODELS[_model].model_copy(
            update={"structured_tool_policy": "defer"}
        )
    del _model
    _PROVIDER_MODEL_OVERRIDES.update(
        {
            (Provider.OPENROUTER, f"x-ai/{model_name}"): params
            for model_name, params in (
                ("grok-4.3", GROK_43),
                ("grok-4.5", GROK_45),
                ("grok-4.6", GROK_46),
                ("grok-4.7", GROK_47),
            )
        }
    )
    _PROVIDER_WIRE_MODEL_NAMES: ClassVar[dict[tuple[Provider, str], str]] = {
        (Provider.HUGGINGFACE, "reflection/beam-1.0-501b-a23b"): "reflection/Beam-1.0-501B-A23B",
        (Provider.HUGGINGFACE, "deepseek-ai/deepseek-v4.1-flash-1017"): (
            "deepseek-ai/DeepSeek-V4.1-Flash-1017"
        ),
        (Provider.HUGGINGFACE, "deepseek-ai/deepseek-v4.1-flash-1214"): (
            "deepseek-ai/DeepSeek-V4.1-Flash-1214"
        ),
        (Provider.HUGGINGFACE, "nvidia/nemotron-labs-cascade-3-30b-a3b"): (
            "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
        ),
        (Provider.HUGGINGFACE, "qwen/qwen3.8-27b"): "Qwen/Qwen3.8-27B",
        (Provider.HUGGINGFACE, "qwen/qwen3.8-2.4t-a95b"): "Qwen/Qwen3.8-2.4T-A95B",
        (
            Provider.HUGGINGFACE,
            "meta-models/muse-glimmer-1.5-30b",
        ): "meta-models/Muse-Glimmer-1.5-30B",
        (Provider.HUGGINGFACE, "meta-models/muse-glimmer-1.5-30b-nvfp4"): (
            "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
        ),
        (Provider.HUGGINGFACE, "qwen/qwen4-35b-a3b"): "Qwen/Qwen4-35B-A3B",
        (Provider.HUGGINGFACE, "qwen/qwen4-35b-a3b-fp8"): "Qwen/Qwen4-35B-A3B-FP8",
        (Provider.HUGGINGFACE, "mistralai/nemochonk-nano-95b-a7b-preview"): (
            "mistralai/NemoChonk-Nano-95B-A7B-Preview"
        ),
        (Provider.HUGGINGFACE, "thinkingmachines/inkling-2-mini"): (
            "thinkingmachines/Inkling-2-Mini"
        ),
        (Provider.HUGGINGFACE, "thinkingmachines/inkling-2-small"): (
            "thinkingmachines/Inkling-2-Small"
        ),
        (Provider.HUGGINGFACE, "tencent/hy4"): "tencent/Hy4",
        (Provider.HUGGINGFACE, "tencent/hy4-flash"): "tencent/Hy4-flash",
        (Provider.HUGGINGFACE, "tencent/hy4.1-flash"): "tencent/Hy4.1-flash",
        (Provider.HUGGINGFACE, "amazon-fmr/ergo"): "Amazon-FMR/Ergo",
    }

    @classmethod
    def get_model_params(
        cls,
        model: str,
        *,
        provider: Provider | None = None,
    ) -> ModelParameters | None:
        """Get model parameters for a given model name"""
        if not model:
            return None

        effective_provider = provider or cls.get_default_provider(model)
        if effective_provider == Provider.COPILOT:
            model_spec = cls._strip_model_query(model)
            model_spec = cls._preset_for_model_name(model_spec) or model_spec
            model_id = cls._model_name_without_explicit_prefix(cls._strip_model_query(model_spec))
            spec = get_copilot_model(model_id)
            return cls._PROVIDER_MODEL_OVERRIDES.get((Provider.COPILOT, spec.model_id))
        if effective_provider == Provider.GOOGLE_VERTEX:
            model = model.rsplit("publishers/google/models/", 1)[-1]
        if effective_provider is Provider.OPENROUTER:
            # A separated OpenRouter ID (e.g. openai/gpt-5.4 or openrouter/auto)
            # is opaque. Only remove a provider prefix from a user-facing spec.
            normalized = cls._normalize_provider_lookup_name(model)
            if provider is None:
                normalized = cls._model_name_without_explicit_prefix(normalized)
            else:
                normalized = normalized.removeprefix("openrouter.")
        else:
            normalized = cls.normalize_model_name(model)
        if normalized in cls.REMOVED_MODEL_NAMES:
            return None
        params = cls.get_static_model_params(normalized, provider=effective_provider)
        if params is not None:
            return params
        routes = cls._RUNTIME_MODEL_PARAMS.get(normalized, {})
        if effective_provider is None and len(routes) > 1:
            return None
        return routes.get(effective_provider)

    @classmethod
    def get_static_model_params(
        cls,
        model_key: str,
        *,
        provider: Provider | None = None,
    ) -> ModelParameters | None:
        """Look up static ModelDatabase parameters without invoking ModelFactory or overlays."""
        normalized = strip_casefold(model_key)
        if not normalized or normalized in cls.REMOVED_MODEL_NAMES:
            return None
        if provider is not None:
            provider_override = cls._PROVIDER_MODEL_OVERRIDES.get((provider, normalized))
            if provider_override is not None:
                return provider_override
        return cls.MODELS.get(normalized)

    @classmethod
    def get_request_model_params(
        cls,
        model: str,
        *,
        request_provider: Provider,
    ) -> ModelParameters | None:
        """Resolve a different request model on the provider actually sending it."""
        return cls.get_model_params(model, provider=request_provider)

    @classmethod
    def normalize_model_name(cls, model: str) -> str:
        """Normalize model specs (provider/effort/aliases) to a ModelDatabase key.

        This intentionally delegates to ModelFactory parsing where possible rather than
        re-implementing model string semantics in the database layer.
        """
        model_spec = strip_to_none(model)
        if model_spec is None:
            return ""

        model_spec = cls._strip_model_query(model_spec)

        # If it's already a known key, keep it as-is (after casing/whitespace normalization).
        direct_key = strip_casefold(model_spec)
        if direct_key in cls.MODELS:
            return direct_key

        # Apply built-in model presets first (case-insensitive).
        aliased = cls._preset_for_model_name(model_spec)
        if aliased:
            alias_key = strip_casefold(aliased)
            return (
                alias_key if alias_key in cls.MODELS else cls._normalize_parsed_model_name(aliased)
            )

        # If parsing failed, still support common "model:route" forms by stripping the suffix
        # only when the base resolves to a known database key.
        routed_key = cls._known_routed_model_key(model_spec)
        if routed_key is not None:
            return routed_key

        normalized_model_spec = strip_casefold(model_spec)
        explicit_provider = cls._provider_from_explicit_prefix(normalized_model_spec)
        if explicit_provider is None and "/" not in model_spec:
            return normalized_model_spec

        return cls._normalize_parsed_model_name(
            normalized_model_spec if explicit_provider is not None else model_spec
        )

    @classmethod
    def _known_routed_model_key(cls, model_spec: str) -> str | None:
        if ":" not in model_spec:
            return None
        base = strip_casefold(model_spec.rsplit(":", 1)[0])
        return base if base in cls.MODELS else None

    @classmethod
    def _normalize_parsed_model_name(cls, model_spec: str) -> str:
        from fast_agent.core.exceptions import ModelConfigError
        from fast_agent.llm.model_factory import ModelFactory
        from fast_agent.llm.provider_types import Provider

        # Parse known spec formats to strip provider prefixes and reasoning effort.
        try:
            parsed = ModelFactory.parse_model_string(model_spec)
            model_spec = parsed.model_name

            # HF uses `model:provider` for routing; the suffix is not part of the model id.
            if parsed.provider == Provider.HUGGINGFACE and ":" in model_spec:
                model_spec = model_spec.rsplit(":", 1)[0]

            normalized = strip_casefold(model_spec)
            if normalized in cls.MODELS:
                return normalized

            parsed_alias = cls._preset_for_model_name(model_spec)
            if parsed_alias:
                model_spec = parsed_alias
                if parsed.provider == Provider.HUGGINGFACE and ":" in model_spec:
                    model_spec = model_spec.rsplit(":", 1)[0]
        except ModelConfigError:
            # Best-effort fallback: keep original spec if it can't be parsed.
            pass

        return strip_casefold(model_spec)

    @classmethod
    def _strip_model_query(cls, model_spec: str) -> str:
        if "?" not in model_spec:
            return model_spec
        return model_spec.split("?", 1)[0].strip()

    @classmethod
    def get_context_window(cls, model: str, *, provider: Provider | None = None) -> int | None:
        """Get context window size for a model"""
        params = cls.get_model_params(model, provider=provider)
        return params.context_window if params else None

    @classmethod
    def get_max_output_tokens(cls, model: str, *, provider: Provider | None = None) -> int | None:
        """Get maximum output tokens for a model"""
        params = cls.get_model_params(model, provider=provider)
        return params.max_output_tokens if params else None

    @classmethod
    def get_shell_output_byte_limit(
        cls,
        model: str,
        *,
        provider: Provider | None = None,
    ) -> int | None:
        """Get a model-specific shell output preview default."""
        params = cls.get_model_params(model, provider=provider)
        return params.shell_output_byte_limit if params else None

    @classmethod
    def get_tokenizes(cls, model: str, *, provider: Provider | None = None) -> list[str] | None:
        """Get supported tokenization types for a model"""
        params = cls.get_model_params(model, provider=provider)
        return list(params.tokenizes) if params else None

    @classmethod
    def get_model_specific(cls, model: str, *, provider: Provider | None = None) -> str:
        """Get optional model-specific system prompt text for a model."""
        params = cls.get_model_params(model, provider=provider)
        return params.model_specific if params and params.model_specific else ""

    @classmethod
    def supports_mime(
        cls,
        model: str,
        mime_type: str,
        *,
        provider: Provider | None = None,
        resource_source: ResourceSource | None = None,
    ) -> bool:
        """
        Return True if the given model supports the provided MIME type.

        Normalizes common aliases (e.g., image/jpg->image/jpeg, document/pdf->application/pdf)
        and also accepts bare extensions like "pdf" or "png".
        """
        tokenizes = cls.get_tokenizes(model, provider=provider) or []
        return tokenizes_support_mime(
            tokenizes,
            mime_type,
            provider=provider,
            resource_source=resource_source,
        )

    @classmethod
    def supports_any_mime(
        cls,
        model: str,
        mime_types: list[str],
        *,
        provider: Provider | None = None,
        resource_source: ResourceSource | None = None,
    ) -> bool:
        """Return True if the model supports any of the provided MIME types."""
        return any(
            cls.supports_mime(
                model,
                m,
                provider=provider,
                resource_source=resource_source,
            )
            for m in mime_types
        )

    @classmethod
    def get_json_mode(cls, model: str, *, provider: Provider | None = None) -> str | None:
        """Get supported json mode (structured output) for a model"""
        params = cls.get_model_params(model, provider=provider)
        return params.json_mode if params else None

    @classmethod
    def get_reasoning(cls, model: str, *, provider: Provider | None = None) -> str | None:
        """Get supported reasoning output style for a model"""
        params = cls.get_model_params(model, provider=provider)
        return params.reasoning if params else None

    @classmethod
    def get_reasoning_effort_spec(
        cls,
        model: str,
        *,
        provider: Provider | None = None,
    ) -> ReasoningEffortSpec | None:
        """Get reasoning effort capabilities for a model, if defined."""
        params = cls.get_model_params(model, provider=provider)
        return params.reasoning_effort_spec if params else None

    @classmethod
    def get_text_verbosity_spec(
        cls,
        model: str,
        *,
        provider: Provider | None = None,
    ) -> TextVerbositySpec | None:
        """Get text verbosity capabilities for a model, if defined."""
        params = cls.get_model_params(model, provider=provider)
        return params.text_verbosity_spec if params else None

    @classmethod
    def get_stream_mode(
        cls,
        model: str | None,
        *,
        provider: Provider | None = None,
    ) -> Literal["openai", "manual"]:
        """Return preferred streaming accumulation strategy for a model."""
        if not model:
            return "openai"

        params = cls.get_model_params(model, provider=provider)
        return params.stream_mode if params else "openai"

    @classmethod
    def get_default_max_tokens(cls, model: str, *, provider: Provider | None = None) -> int | None:
        """Get default max_tokens for RequestParams based on model"""
        if not model:
            return None

        params = cls.get_model_params(model, provider=provider)
        return params.max_output_tokens if params else None

    @classmethod
    def get_default_temperature(
        cls,
        model: str | None,
        *,
        provider: Provider | None = None,
    ) -> float | None:
        """Get default temperature for RequestParams based on model metadata."""
        if not model:
            return None

        params = cls.get_model_params(model, provider=provider)
        return params.default_temperature if params else None

    @classmethod
    def get_cache_ttl(
        cls,
        model: str,
        *,
        provider: Provider | None = None,
    ) -> Literal["5m", "1h"] | None:
        """Get cache TTL for a model, or None if not supported"""
        params = cls.get_model_params(model, provider=provider)
        return params.cache_ttl if params else None

    @classmethod
    def get_long_context_window(
        cls,
        model: str,
        *,
        provider: Provider | None = None,
    ) -> int | None:
        """Get optional long-context override window for a model."""
        params = cls.get_model_params(model, provider=provider)
        return params.long_context_window if params else None

    @classmethod
    def get_response_transports(
        cls, model: str, *, provider: Provider | None = None
    ) -> tuple[Literal["sse", "websocket"], ...] | None:
        """Get supported Responses transports for a model, if explicitly defined."""
        if (provider or cls.get_default_provider(model)) == Provider.COPILOT:
            model_id = cls._model_name_without_explicit_prefix(cls._strip_model_query(model))
            return get_copilot_model(model_id).transports
        params = cls.get_model_params(model, provider=provider)
        return params.response_transports if params else None

    @classmethod
    def get_response_websocket_providers(
        cls, model: str, *, provider: Provider | None = None
    ) -> tuple[Provider, ...] | None:
        """Get providers that may use websocket transport for this model."""
        if (provider or cls.get_default_provider(model)) == Provider.COPILOT:
            transports = cls.get_response_transports(model, provider=Provider.COPILOT)
            return (Provider.COPILOT,) if transports and "websocket" in transports else ()
        params = cls.get_model_params(model, provider=provider)
        return params.response_websocket_providers if params else None

    @classmethod
    def get_response_service_tiers(
        cls, model: str, provider: Provider | None = None
    ) -> tuple[Literal["fast", "flex", "ultrafast"], ...] | None:
        """Get supported Responses service tiers for a model, if explicitly defined."""
        params = cls.get_model_params(model, provider=provider)
        return params.response_service_tiers if params else None

    @classmethod
    def get_google_service_tiers(
        cls, model: str, *, vertex: bool = False
    ) -> tuple[Literal["flex"], ...]:
        """Get native Google service tiers, using Vertex eligibility if requested."""
        params = cls.get_model_params(model, provider=Provider.GOOGLE_VERTEX if vertex else None)
        if params is None or (vertex and params.default_provider != Provider.GOOGLE_VERTEX):
            return ()
        return params.google_service_tiers

    @classmethod
    def supports_codex_responses_lite(cls, model: str, provider: Provider | None = None) -> bool:
        """Return whether the Codex Responses Lite contract is available for a model."""
        params = cls.get_model_params(model, provider=provider)
        return params.codex_responses_lite if params else False

    @classmethod
    def supports_response_service_tier(
        cls,
        model: str,
        service_tier: Literal["fast", "flex", "ultrafast"],
        provider: Provider | None = None,
    ) -> bool | None:
        """Return service-tier support for a model, or None when unconstrained."""
        service_tiers = cls.get_response_service_tiers(model, provider=provider)
        return None if service_tiers is None else service_tier in service_tiers

    @classmethod
    def supports_google_service_tier(
        cls,
        model: str,
        service_tier: Literal["flex"],
        *,
        vertex: bool = False,
    ) -> bool:
        """Return native Google service-tier support for a model."""
        return service_tier in cls.get_google_service_tiers(model, vertex=vertex)

    @classmethod
    def supports_response_transport(
        cls, model: str, transport: Literal["sse", "websocket"], *, provider: Provider | None = None
    ) -> bool | None:
        """Return transport support for a model, or None when unconstrained.

        A `None` return means the model has no explicit transport metadata and callers
        may apply provider-level defaults.
        """
        transports = cls.get_response_transports(model, provider=provider)
        return None if transports is None else transport in transports

    @classmethod
    def supports_response_websocket_provider(cls, model: str, provider: Provider) -> bool | None:
        """Return websocket provider support for a model, or None when unconstrained."""
        providers = cls.get_response_websocket_providers(model, provider=provider)
        return None if providers is None else provider in providers

    @classmethod
    def get_anthropic_web_search_version(
        cls,
        model: str,
        *,
        provider: Provider | None = None,
    ) -> str | None:
        """Get Anthropic web_search tool version for a model, if available."""
        params = cls.get_model_params(model, provider=provider)
        return params.anthropic_web_search_version if params else None

    @classmethod
    def get_anthropic_web_fetch_version(
        cls,
        model: str,
        *,
        provider: Provider | None = None,
    ) -> str | None:
        """Get Anthropic web_fetch tool version for a model, if available."""
        params = cls.get_model_params(model, provider=provider)
        return params.anthropic_web_fetch_version if params else None

    @classmethod
    def get_anthropic_required_betas(
        cls,
        model: str,
        *,
        provider: Provider | None = None,
    ) -> tuple[str, ...] | None:
        """Get Anthropic beta headers required for model-specific capabilities."""
        params = cls.get_model_params(model, provider=provider)
        return params.anthropic_required_betas if params else None

    @classmethod
    def supports_anthropic_task_budget(
        cls,
        model: str,
        *,
        provider: Provider | None = None,
    ) -> bool:
        """Return whether Anthropic task_budget is supported for a model/provider."""
        params = cls.get_model_params(model, provider=provider)
        return bool(params.anthropic_task_budget_supported) if params else False

    @classmethod
    def resolve_wire_model_name(cls, *, provider: Provider, model_name: str) -> str:
        stripped = model_name.strip()
        if provider is Provider.OPENROUTER:
            return stripped
        base_model = stripped
        route_suffix = ""
        if provider is Provider.HUGGINGFACE and ":" in stripped:
            base_model, route = stripped.rsplit(":", 1)
            if route:
                route_suffix = f":{route}"

        normalized = cls.normalize_model_name(base_model)
        wire_model = cls._PROVIDER_WIRE_MODEL_NAMES.get((provider, normalized))
        return f"{wire_model}{route_suffix}" if wire_model is not None else stripped

    @classmethod
    def list_long_context_models(cls) -> list[str]:
        """List model names that support explicit long-context overrides."""
        return sorted(
            name for name, params in cls.MODELS.items() if params.long_context_window is not None
        )

    @classmethod
    def list_models(cls) -> list[str]:
        """List all available model names"""
        models = list(cls.MODELS.keys())
        if not cls._RUNTIME_MODEL_PARAMS:
            return models

        models.extend(
            runtime_key
            for runtime_key in sorted(cls._RUNTIME_MODEL_PARAMS.keys())
            if runtime_key not in cls.MODELS
        )
        return models

    @classmethod
    def _normalize_provider_lookup_name(cls, model: str | None) -> str:
        model_spec = strip_to_none(model)
        if model_spec is None:
            return ""
        if "?" in model_spec:
            model_spec = model_spec.split("?", 1)[0]
        return strip_casefold(model_spec)

    @classmethod
    def _provider_from_explicit_prefix(cls, model_spec: str) -> Provider | None:
        if "/" in model_spec:
            prefix, rest = model_spec.split("/", 1)
            if rest and any(prefix == provider.value for provider in Provider):
                return Provider(prefix)

        if "." in model_spec:
            prefix, _ = model_spec.split(".", 1)
            if any(prefix == provider.value for provider in Provider):
                return Provider(prefix)

        return None

    @classmethod
    def _model_name_without_explicit_prefix(cls, model_spec: str) -> str:
        if "/" in model_spec:
            prefix, rest = model_spec.split("/", 1)
            if rest and any(prefix == provider.value for provider in Provider):
                return rest

        if "." in model_spec:
            prefix, rest = model_spec.split(".", 1)
            if rest and any(prefix == provider.value for provider in Provider):
                return rest

        return model_spec

    @staticmethod
    def _preset_for_model_name(model_spec: str) -> str | None:
        return CASEFOLDED_MODEL_ALIASES.get(strip_casefold(model_spec))

    @classmethod
    def _normalize_provider_lookup_key(cls, model_key: str) -> tuple[str, Provider | None]:
        if model_key in cls.MODELS:
            return model_key, None

        explicit_provider = cls._provider_from_explicit_prefix(model_key)
        bare_model_key = cls._model_name_without_explicit_prefix(model_key)

        aliased = cls._preset_for_model_name(bare_model_key) or cls._preset_for_model_name(
            model_key
        )
        if aliased:
            alias_key = cls._normalize_provider_lookup_name(aliased)
            alias_provider = cls._provider_from_explicit_prefix(alias_key)
            provider = explicit_provider or alias_provider
            normalized = cls._model_name_without_explicit_prefix(alias_key)
            if provider == Provider.HUGGINGFACE and ":" in normalized:
                normalized = normalized.rsplit(":", 1)[0]
            return normalized, provider

        if ":" in bare_model_key:
            base = bare_model_key.rsplit(":", 1)[0]
            if base in cls.MODELS or base in cls._RUNTIME_MODEL_PARAMS:
                return base, explicit_provider

        return bare_model_key, explicit_provider

    @classmethod
    def get_default_provider(cls, model: str | None) -> Provider | None:
        """Get default provider for a model name."""
        model_key = cls._normalize_provider_lookup_name(model)
        if not model_key:
            return None

        normalized, parsed_provider = cls._normalize_provider_lookup_key(model_key)
        if normalized in cls.REMOVED_MODEL_NAMES:
            return None

        # Explicit routes, including those in presets, take precedence over the
        # shared catalog default. Only infer a runtime route if it is unique.
        if parsed_provider is not None:
            return parsed_provider
        if params := cls.MODELS.get(normalized):
            return params.default_provider
        routes = cls._RUNTIME_MODEL_PARAMS.get(normalized, {})
        return next(iter(routes)) if len(routes) == 1 else None

    @classmethod
    def _runtime_model_key(cls, model: str) -> tuple[str, Provider | None]:
        model_key = cls._normalize_provider_lookup_name(model)
        provider = cls._provider_from_explicit_prefix(model_key)
        if provider is Provider.OPENROUTER:
            return cls._model_name_without_explicit_prefix(model_key), provider
        return cls.normalize_model_name(model), provider

    @classmethod
    def register_runtime_model_params(cls, model: str, params: ModelParameters) -> None:
        """Register runtime model parameters for dynamic providers."""
        model_key, provider = cls._runtime_model_key(model)
        if model_key:
            routes = cls._RUNTIME_MODEL_PARAMS.setdefault(model_key, {})
            routes[provider or params.default_provider] = params

    @classmethod
    def unregister_runtime_model_params(cls, model: str) -> None:
        """Remove one route; a bare model name must be unambiguous."""
        model_key, provider = cls._runtime_model_key(model)
        routes = cls._RUNTIME_MODEL_PARAMS.get(model_key)
        if not routes:
            return
        if provider is None:
            if len(routes) != 1:
                return
            provider = next(iter(routes))
        routes.pop(provider, None)
        if not routes:
            del cls._RUNTIME_MODEL_PARAMS[model_key]

    @classmethod
    def clear_runtime_model_params(cls, provider: Provider | None = None) -> None:
        """Clear runtime model parameter metadata.

        Args:
            provider: Optional provider filter. If omitted, all runtime metadata is cleared.
        """
        if provider is None:
            cls._RUNTIME_MODEL_PARAMS.clear()
            return

        for model_key, routes in list(cls._RUNTIME_MODEL_PARAMS.items()):
            routes.pop(provider, None)
            if not routes:
                del cls._RUNTIME_MODEL_PARAMS[model_key]

    @classmethod
    def list_runtime_models(cls, provider: Provider | None = None) -> list[str]:
        """List runtime-registered models, optionally filtered by provider."""
        if provider is None:
            return sorted(cls._RUNTIME_MODEL_PARAMS.keys())

        return sorted(
            model_key
            for model_key, routes in cls._RUNTIME_MODEL_PARAMS.items()
            if provider in routes
        )

    @classmethod
    def is_fast_model(cls, model: str) -> bool:
        """Return True when model metadata marks the model as fast."""
        params = cls.get_model_params(model)
        return bool(params.fast) if params else False

    @classmethod
    def list_fast_models(cls) -> list[str]:
        """List model names marked as fast in metadata."""
        return sorted(name for name, params in cls.MODELS.items() if params.fast)


ModelDatabase._PROVIDER_MODEL_OVERRIDES.update(
    {
        (Provider.ANTHROPIC_VERTEX, model_name): params.model_copy(
            update={
                "default_provider": Provider.ANTHROPIC_VERTEX,
                "tokenizes": ModelDatabase.ANTHROPIC_VERTEX_MULTIMODAL,
                # Vertex supports basic search, not dynamic filtering or web fetch.
                "anthropic_web_search_version": (
                    ModelDatabase.ANTHROPIC_WEB_SEARCH_LEGACY
                    if params.anthropic_web_search_version
                    else None
                ),
                "anthropic_web_fetch_version": None,
                "anthropic_required_betas": None,
            }
        )
        for model_name, params in ModelDatabase.MODELS.items()
        if params.default_provider == Provider.ANTHROPIC
    }
)
for _name, _publisher_id in ANTHROPIC_VERTEX_MODEL_IDS.items():
    if _publisher_id != _name:
        ModelDatabase._PROVIDER_MODEL_OVERRIDES[Provider.ANTHROPIC_VERTEX, _publisher_id] = (
            ModelDatabase._PROVIDER_MODEL_OVERRIDES[Provider.ANTHROPIC_VERTEX, _name]
        )


# Exact catalog IDs listed for the global Vertex endpoint; preview and GA IDs can differ.
# https://docs.cloud.google.com/gemini/platform/models/consumption-options/paygo/flex
_VERTEX_FLEX_MODELS = frozenset(
    {
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.5-flash",
        "gemini-3.1-pro-preview",
        "gemini-3-flash-preview",
    }
)

# Vertex shares the native Gemini model capabilities, but Flex is route-specific.
ModelDatabase._PROVIDER_MODEL_OVERRIDES.update(
    {
        (Provider.GOOGLE_VERTEX, model_name): params.model_copy(
            update={
                "default_provider": Provider.GOOGLE_VERTEX,
                "google_service_tiers": ("flex",) if model_name in _VERTEX_FLEX_MODELS else (),
            }
        )
        for model_name, params in ModelDatabase.MODELS.items()
        if params.default_provider == Provider.GOOGLE
    }
)


# Copilot routes inherit the full base catalog entry so the same model behaves the same
# regardless of provider route. Only fields that describe the provider route (not the model)
# are overridden:
#   default_provider / response_transports / response_websocket_providers: set from the
#     Copilot model spec (the gateway decides which transports are offered).
#   response_service_tiers: Copilot rejects service_tier selection.
#   codex_responses_lite: Codex-specific request contract; not part of the Copilot gateway.
#   long_context_window: don't inherit another route's extended context budget.
#   anthropic_web_search_version / anthropic_web_fetch_version / anthropic_required_betas:
#     the gateway exposes no Anthropic server-side web tools or beta headers.
# Unknown models stay unknown.
def _copilot_route_overrides(spec: CopilotModelSpec) -> dict[str, object]:
    overrides: dict[str, object] = {
        "default_provider": Provider.COPILOT,
        "response_transports": spec.transports,
        "response_websocket_providers": (
            (Provider.COPILOT,) if "websocket" in spec.transports else ()
        ),
        "response_service_tiers": (),
        "codex_responses_lite": False,
        "long_context_window": None,
        "anthropic_web_search_version": None,
        "anthropic_web_fetch_version": None,
        "anthropic_required_betas": None,
    }
    if spec.model_id == GPT_63_ASTRA_MODEL:
        # Inline audio works on Copilot Responses despite its absence from /models.
        overrides["tokenizes"] = ModelDatabase.OPENAI_GPT_63_ASTRA_RESPONSES.tokenizes
    if spec.wire_api == "chat_completions":
        # Copilot Gemini exposes the same effort levels and defaults as Google,
        # but sends them as OpenAI reasoning_effort rather than thinkingConfig.
        # Auto-compact Copilot's Gemini routes at 300k input tokens (verified on TB4
        # Carbon/Neon; flat pricing across the 1M window) unless compact_at or
        # compaction.threshold overrides it.
        overrides.update(
            context_window=1_000_000 if spec.model_id == "gemini-4-carbon" else 1_048_576,
            max_output_tokens=64_000 if spec.model_id == "gemini-4-carbon" else 65_536,
            compaction_trigger_tokens=300_000,
            reasoning="openai",
            google_service_tiers=(),
            google_search_supported=False,
            model_specific=None,
            json_mode=None,
            tokenizes=[
                "text/plain",
                "image/jpeg",
                "image/png",
                "image/webp",
                "image/heic",
                "image/heif",
            ],
        )
    return overrides


COPILOT_ROUTE_OVERRIDE_FIELDS: Final[frozenset[str]] = frozenset(
    key for spec in COPILOT_MODELS.values() for key in _copilot_route_overrides(spec)
)

for _copilot_spec in COPILOT_MODELS.values():
    _base_name = _copilot_spec.model_id
    if _base_name.startswith("claude-"):
        # Copilot uses dotted Claude versions; the native catalog uses hyphens.
        _base_name = _base_name.replace(".", "-")
    _base_params = ModelDatabase.MODELS.get(_base_name)
    if _base_params is not None:
        ModelDatabase._PROVIDER_MODEL_OVERRIDES[(Provider.COPILOT, _copilot_spec.model_id)] = (
            _base_params.model_copy(update=_copilot_route_overrides(_copilot_spec))
        )
