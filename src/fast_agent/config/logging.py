"""Logging, OpenTelemetry, terminal image, tool display, and TUI settings."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_serializer, field_validator

from fast_agent.types.streaming import StreamingMode
from fast_agent.types.view_mode import (
    DEFAULT_VIEW_MODE,
    VIEW_MODE_NAMES,
    VIEW_MODES,
    LiveDetailLevel,
)
from fast_agent.utils.numeric import int_or_none

from ._validation import (
    _normalized_config_token,
    _reject_bool_integer_field,
    _reject_bool_number_field,
)

type TerminalImageSize = int | Literal["auto"] | str | None


class OpenTelemetrySettings(BaseModel):
    """OpenTelemetry settings for the fast-agent application."""

    enabled: bool = Field(default=False, description="Enable OpenTelemetry tracing")
    service_name: str = Field(default="fast-agent", description="OTEL service name")
    otlp_endpoint: str = Field(
        default="http://localhost:4318/v1/traces",
        description="OTLP endpoint for tracing",
    )
    console_debug: bool = Field(default=False, description="Log spans to console")
    sample_rate: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Sample rate for tracing (1.0 = sample everything)",
    )

    @field_validator("sample_rate", mode="before")
    @classmethod
    def _reject_bool_sample_rate(cls, value: Any) -> Any:
        return _reject_bool_number_field(value, field_name="sample_rate")


class TerminalImageSettings(BaseModel):
    """Terminal image rendering settings for chat/tool output."""

    enabled: bool = True
    """Render image content in the terminal when supported."""

    backend: Literal[
        "auto",
        "textual-image",
        "kitty",
        "sixel",
        "halfcell",
        "unicode",
        "none",
    ] = "auto"
    """Auto uses reported terminal support, including Kitty in Herdr; use halfcell to opt out.

    Automatic Sixel rendering is fitted to the viewport.
    """

    width: TerminalImageSize = "80%"
    """Image render width: cells, percentage (e.g. '80%'), 'auto', or null."""

    height: TerminalImageSize = "auto"
    """Image render height: cells, percentage (e.g. '40%'), 'auto', or null."""

    render_assistant: bool = True
    """Render images in final assistant messages."""

    @field_validator("width", "height", mode="before")
    @classmethod
    def _validate_image_size(cls, value: Any) -> TerminalImageSize:
        if value is None:
            return None
        if (int_value := int_or_none(value)) is not None:
            value = int_value
            if value < 0:
                raise ValueError("terminal image size must be non-negative")
            return value
        if isinstance(value, str):
            stripped, normalized = _normalized_config_token(value)
            if normalized in {"", "none", "null"}:
                return None
            if normalized == "auto":
                return "auto"
            if stripped.endswith("%") and stripped[:-1].isdecimal():
                return stripped
            if stripped.isdecimal():
                return int(stripped)
        raise ValueError("terminal image size must be an integer, percentage, 'auto', or null")


class ToolDisplaySettings(BaseModel):
    """Tool call/result presentation settings."""

    layout: Literal["compact", "full"] = "compact"
    """Compact summary-first transcript or the full legacy tool cards."""

    arguments: Literal["auto", "all", "none"] = "auto"
    """Tool argument bodies: redacted compact previews and specialized defaults, all, or none."""

    results: Literal["auto", "all", "none"] = "auto"
    """Tool result bodies: specialized defaults, all, or none."""

    show_successful_file_reads: bool = False
    """Show successful complete read_text_file activity in compact layout."""

    stream_edit_previews: Literal["off", "primary", "all"] = "primary"
    """Stream apply_patch/edit_file previews for no agents, the primary agent, or all agents."""

    aggregate_parallel: bool = True
    """Aggregate safe parallel calls to the same generic tool."""


type LiveUIMode = Literal["fullscreen", "scrollback"]
type LiveReasoningDisplay = Literal["collapse", "show", "hide"]
type LiveToolsExpandPolicy = Literal["failures", "never", "always"]
type LiveGlyphMode = Literal["auto", "unicode", "ascii"]


class TUISettings(BaseModel):
    """Interactive TUI settings."""

    completion_menu_reserved_lines: int = Field(
        default=6,
        ge=0,
        description="Prompt-toolkit lines reserved below the input for completion menus.",
    )
    live: bool = Field(
        default=True,
        description="Use the live renderer for interactive sessions. Set false to keep the legacy TUI in 0.11.x.",
    )
    live_mode: LiveUIMode = Field(
        default="fullscreen",
        description="Live renderer mode: 'fullscreen' (default alt-screen view; aliases: 'workbench', 'screen') or 'scrollback' (primary-screen scrollback; alias: 'stream'). Ctrl+O toggles.",
    )

    @field_validator("live_mode", mode="before")
    @classmethod
    def _normalize_live_mode(cls, value: Any) -> Any:
        if isinstance(value, str):
            token = value.strip().casefold()
            if token in ("workbench", "screen", "reflow"):
                return "fullscreen"
            if token == "stream":
                return "scrollback"
            return token
        return value

    detail: LiveDetailLevel = Field(
        default=DEFAULT_VIEW_MODE,
        json_schema_extra={
            "enum": list(VIEW_MODES),
            "default": VIEW_MODE_NAMES[DEFAULT_VIEW_MODE].lower(),
        },
        description=f"Default Live View Mode: {', '.join(VIEW_MODES)}.",
    )

    @field_validator("detail", mode="before", json_schema_input_type=str)
    @classmethod
    def _normalize_detail(cls, value: Any) -> LiveDetailLevel:
        if isinstance(value, str):
            token = value.strip().casefold()
            if token in VIEW_MODES:
                return VIEW_MODES[token]
            if token in VIEW_MODE_NAMES:
                return token
        raise ValueError(f"View Mode must be one of: {', '.join(VIEW_MODES)}")

    @field_serializer("detail", when_used="json")
    def _serialize_detail(self, value: LiveDetailLevel) -> str:
        return VIEW_MODE_NAMES[value].lower()

    reasoning: LiveReasoningDisplay = Field(
        default="collapse",
        description="Reasoning block presentation in live mode ('collapse', 'show', or 'hide').",
    )
    tools_expand: LiveToolsExpandPolicy = Field(
        default="failures",
        description="Auto-expand policy for tool and PTC outputs in live mode.",
    )
    glyphs: LiveGlyphMode = Field(
        default="auto",
        description="Glyph set for live mode ('auto', 'unicode', or 'ascii').",
    )

    model_config = ConfigDict(extra="ignore")


class LoggerSettings(BaseModel):
    """
    Logger settings for the fast-agent application.
    """

    type: Literal["none", "console", "file", "http"] = "file"

    level: Literal["debug", "info", "warning", "error"] = "warning"
    """Minimum logging level"""

    progress_display: bool = True
    """Enable or disable the progress display"""

    path: str = "fast-agent-log.jsonl"
    """Explicit log path. When omitted, file logs are written under the active fast-agent home."""

    batch_size: int = 100
    """Number of events to accumulate before processing"""

    flush_interval: float = 2.0
    """How often to flush events in seconds"""

    max_queue_size: int = 2048
    """Maximum queue size for event processing"""

    # HTTP transport settings
    http_endpoint: str | None = None
    """HTTP endpoint for event transport"""

    http_headers: dict[str, str] | None = None
    """HTTP headers for event transport"""

    http_timeout: float = 5.0
    """HTTP timeout seconds for event transport"""

    @field_validator("batch_size", "max_queue_size", mode="before")
    @classmethod
    def _reject_bool_integer_controls(cls, value: Any) -> Any:
        return _reject_bool_integer_field(value, field_name="logger integer controls")

    @field_validator("flush_interval", "http_timeout", mode="before")
    @classmethod
    def _reject_bool_number_controls(cls, value: Any) -> Any:
        return _reject_bool_number_field(value, field_name="logger numeric controls")

    show_chat: bool = True
    """Show chat User/Assistant on the console"""
    stream_reprint_banner: bool = True
    """Show a bright banner before reprinted final streamed assistant responses"""
    show_tools: bool = True
    """Show MCP Sever tool calls on the console"""
    truncate_tools: bool = True
    """Truncate display of long tool calls"""
    enable_markup: bool = True
    """Enable markup in console output. Disable for outputs that may conflict with rich console formatting"""

    enable_prompt_marks: bool = True
    """Emit OSC 133 prompt marks for terminals that support scrollbar markers."""
    streaming: StreamingMode = "markdown"
    """Streaming renderer for assistant responses"""
    theme_file: str | None = None
    """Optional Rich theme file for console styles. Relative paths resolve from fast-agent.yaml."""
    code_theme: str = "ansi_light"
    """Pygments / Rich syntax theme for fenced code blocks and markdown code rendering."""
    render_fences_with_syntax: bool = True
    """Render assistant markdown code fences with Rich Syntax instead of markdown fence blocks"""
    code_word_wrap: bool = True
    """Wrap Syntax-rendered code blocks instead of cropping at the viewport edge"""
    terminal_images: TerminalImageSettings = Field(default_factory=TerminalImageSettings)
    """Render image content in capable terminals."""
    tool_display: ToolDisplaySettings = Field(default_factory=ToolDisplaySettings)
    """Configure compact/full tool call and result presentation."""
    apply_patch_preview_max_lines: int | None = Field(
        default=120,
        description=(
            "Maximum lines to show in apply_patch and compact write_text_file previews before "
            "appending "
            "'(+N more lines)' (0/None = no limit)"
        ),
    )
    """Maximum lines to show in apply_patch and compact write_text_file previews"""

    _theme_file_config_path: str | None = PrivateAttr(default=None)

    @field_validator("apply_patch_preview_max_lines", mode="before")
    @classmethod
    def _coerce_apply_patch_preview_max_lines(cls, value: Any) -> int | None:
        if value is None:
            return None
        _reject_bool_integer_field(value, field_name="apply_patch_preview_max_lines")
        if isinstance(value, str):
            stripped, normalized = _normalized_config_token(value)
            if normalized in {"", "none", "null", "all", "unlimited"}:
                return None
            value = int(stripped)
        else:
            value = int(value)
        if value == 0:
            return None
        if value < 0:
            raise ValueError("apply_patch_preview_max_lines must be non-negative.")
        return value
