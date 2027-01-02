"""Shell execution, programmatic tool calling, compaction, and cache-warm settings."""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from fast_agent.constants import (
    DEFAULT_DURABLE_PROCESS_OUTPUT_RETENTION_BYTES,
    DEFAULT_PROCESS_POLL_MAX_WAIT_SECONDS,
    DEFAULT_PTC_OUTPUT_BYTE_LIMIT,
    MAX_FOREGROUND_AUTO_AWAIT_SECONDS,
    MAX_PROCESS_POLL_WAIT_SECONDS,
)
from fast_agent.tools.shell_profiles import ShellToolProfile
from fast_agent.utils.action_normalization import (
    FALSE_ACTION_ALIASES,
    TRUE_ACTION_ALIASES,
    on_off_label,
)

from ._validation import (
    _normalized_config_token,
    _parse_duration_seconds,
    _reject_bool_integer_field,
)

type ShellWriteTextFileMode = Literal["auto", "on", "off", "apply_patch", "edit_file"]

SHELL_WRITE_TEXT_FILE_MODES: tuple[ShellWriteTextFileMode, ...] = (
    "auto",
    "on",
    "off",
    "apply_patch",
    "edit_file",
)
SHELL_WRITE_TEXT_FILE_MODE_HELP = "|".join(SHELL_WRITE_TEXT_FILE_MODES)

_SHELL_WRITE_TEXT_FILE_MODE_ALIASES: dict[str, ShellWriteTextFileMode] = {
    **{mode: mode for mode in SHELL_WRITE_TEXT_FILE_MODES},
    **{alias: "on" for alias in TRUE_ACTION_ALIASES},
    **{alias: "off" for alias in FALSE_ACTION_ALIASES},
}


def normalize_shell_write_text_file_mode(value: Any) -> ShellWriteTextFileMode | None:
    if value is None:
        return None

    if isinstance(value, bool):
        return on_off_label(value)

    if isinstance(value, str):
        _, normalized = _normalized_config_token(value)
        return _SHELL_WRITE_TEXT_FILE_MODE_ALIASES.get(normalized)

    return None


class ShellSettings(BaseModel):
    """Configuration for shell execution behavior."""

    tool_profile: ShellToolProfile = Field(
        default="auto",
        description=(
            "Direct-mode shell contract (canonical PTC always uses shell/process): "
            "'auto' selects a model-specific contract; "
            "'minimal_process' exposes Bash and Process; "
            "'native' retains the legacy execute/poll_process/terminate_process tools; "
            "'grok_shell' exposes aligned shell plus Process; "
            "'luna_exec' exposes foreground-first exec plus Process; "
            "'freeform_shell' exposes the luna_exec contract as a freeform (non-JSON) "
            "raw-command shell tool plus Process"
        ),
    )
    timeout_seconds: int = Field(
        default=90,
        description="Maximum seconds without command output before terminating",
    )
    warning_interval_seconds: int = Field(
        default=30,
        description="Show timeout warnings every N seconds",
    )
    interactive_use_pty: bool = Field(
        default=True,
        description="Use a PTY for interactive prompt shell commands",
    )
    output_display_lines: int | None = Field(
        default=5,
        description=(
            "Maximum shell output lines to display "
            "(head/tail with an ellipsis when truncated; None = no limit)"
        ),
    )
    show_bash: bool = Field(
        default=True,
        description="Show shell command output on the console",
    )
    output_byte_limit: int | None = Field(
        default=16_000,
        description="Model-facing shell output preview bytes (None = model-based auto)",
    )
    running_output_byte_limit: int | None = Field(
        default=6000,
        ge=256,
        description=(
            "Preview bytes for a command that is still running (when it outlasts the "
            "foreground wait, or a process wait/status returns it running): an eighth from "
            "the start of the unread output, the rest from the end; at most "
            "output_byte_limit. Applies to session-managed and persistent processes; explicit "
            "process preview limits override it. Retention is bounded by the applicable "
            "session/durable quota (None = the normal head/tail preview). Default 6000 "
            "(750 + 5250 bytes): "
            "in A/B runs the model's next step was unchanged, almost always a process wait"
        ),
    )
    output_byte_limit_selection: Literal["default", "explicit", "auto"] = Field(
        default="default",
        repr=False,
        json_schema_extra={"internal": True},
    )
    retain_truncated_output: bool = Field(
        default=True,
        description=(
            "Retain complete truncated shell output in a private session-scoped "
            "temporary file and include its path in the model-facing truncation notice"
        ),
    )
    retained_output_max_bytes: int = Field(
        default=2 * 1024 * 1024,
        ge=1,
        description="Maximum bytes retained per shell process when retention is enabled",
    )
    durable_output_max_bytes: int = Field(
        default=DEFAULT_DURABLE_PROCESS_OUTPUT_RETENTION_BYTES,
        ge=1,
        description="Maximum bytes retained in each durable process output log",
    )
    retained_output_temp_directory: Path | None = Field(
        default=None,
        description=(
            "Parent directory for private retained-output session directories "
            "(None = platform temporary directory)"
        ),
    )
    process_poll_max_wait_seconds: int = Field(
        default=DEFAULT_PROCESS_POLL_MAX_WAIT_SECONDS,
        ge=1,
        le=MAX_PROCESS_POLL_WAIT_SECONDS,
        description="Maximum duration of one model-initiated managed-process wait",
    )
    foreground_auto_await_max_seconds: int = Field(
        default=30,
        ge=0,
        le=MAX_FOREGROUND_AUTO_AWAIT_SECONDS,
        description=(
            "Maximum total foreground runtime before returning a live process; "
            "0 returns it at the initial idle or total-runtime yield"
        ),
    )
    managed_process_poll_history_folding: Literal["auto", "on", "off"] = Field(
        default="auto",
        description=(
            "Control repetitive quiet poll_process history folding: 'auto' uses "
            "validated model metadata, 'on' forces folding, and 'off' disables it"
        ),
    )
    missing_cwd_policy: Literal["ask", "create", "warn", "error"] = Field(
        default="warn",
        description="Policy when an agent shell cwd is missing or invalid",
    )
    prefer_local_shell: bool = Field(
        default=False,
        description=(
            "In ACP mode, keep the local fast-agent shell runtime instead of replacing it "
            "with the ACP client's terminal runtime when the client advertises terminal support"
        ),
    )
    enable_read_text_file: bool = Field(
        default=True,
        description=(
            "Expose a local read_text_file tool (ACP-compatible signature) "
            "when shell runtime is enabled"
        ),
    )
    enable_attach_media: Literal["auto", "on", "off"] = Field(
        default="auto",
        description=(
            "Expose attach_media when shell runtime is enabled. 'auto' exposes it only "
            "for models with non-text attachment support; 'on' exposes it with call-time "
            "validation; 'off' disables it."
        ),
    )
    write_text_file_mode: ShellWriteTextFileMode | None = Field(
        default=None,
        description=(
            "Control which local file edit tool is exposed when shell runtime is enabled "
            "('auto' uses apply_patch for Codex and GPT-5.2+ models, edit_file for "
            "models that prefer it, and write_text_file plus edit_file otherwise; "
            "'on' always exposes write_text_file plus edit_file; 'edit_file' exposes "
            "only edit_file; 'apply_patch' always exposes apply_patch; 'off' disables "
            "local file edit tools)"
        ),
    )
    model_config = ConfigDict(extra="ignore")

    @field_validator("timeout_seconds", mode="before")
    @classmethod
    def _coerce_timeout(cls, value: Any) -> int:
        """Support duration strings like '90s', '2m', '1h'"""
        _reject_bool_integer_field(value, field_name="timeout_seconds")
        if isinstance(value, str):
            return _parse_duration_seconds(value)
        return int(value)

    @field_validator("warning_interval_seconds", mode="before")
    @classmethod
    def _coerce_warning_interval(cls, value: Any) -> int:
        """Support duration strings like '30s', '1m'"""
        _reject_bool_integer_field(value, field_name="warning_interval_seconds")
        if isinstance(value, str):
            return _parse_duration_seconds(value)
        return int(value)

    @field_validator("output_display_lines", mode="before")
    @classmethod
    def _coerce_output_display_lines(cls, value: Any) -> int | None:
        if value is None:
            return None
        _reject_bool_integer_field(value, field_name="output_display_lines")
        if isinstance(value, str):
            stripped = value.strip()
            if stripped == "":
                return None
            if not stripped.isdigit():
                raise ValueError("output_display_lines must be a non-negative integer.")
            value = int(stripped)
        else:
            value = int(value)
        if value < 0:
            raise ValueError("output_display_lines must be a non-negative integer.")
        return value

    @field_validator("output_byte_limit", mode="before")
    @classmethod
    def _coerce_output_byte_limit(cls, value: Any) -> int | None:
        if value is None:
            return None
        _reject_bool_integer_field(value, field_name="output_byte_limit")
        if isinstance(value, str):
            return int(value.strip())
        return int(value)

    @model_validator(mode="before")
    @classmethod
    def _capture_output_byte_limit_selection(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        if "output_byte_limit_selection" in value or "output_byte_limit" not in value:
            return value
        updated = dict(value)
        updated["output_byte_limit_selection"] = (
            "auto" if value["output_byte_limit"] is None else "explicit"
        )
        return updated

    @field_validator("retained_output_max_bytes", mode="before")
    @classmethod
    def _coerce_retained_output_max_bytes(cls, value: Any) -> int:
        _reject_bool_integer_field(value, field_name="retained_output_max_bytes")
        return int(value.strip()) if isinstance(value, str) else int(value)

    @field_validator("durable_output_max_bytes", mode="before")
    @classmethod
    def _coerce_durable_output_max_bytes(cls, value: Any) -> int:
        _reject_bool_integer_field(value, field_name="durable_output_max_bytes")
        return int(value.strip()) if isinstance(value, str) else int(value)

    @field_validator("process_poll_max_wait_seconds", mode="before")
    @classmethod
    def _coerce_process_poll_max_wait_seconds(cls, value: Any) -> int:
        _reject_bool_integer_field(value, field_name="process_poll_max_wait_seconds")
        return int(value.strip()) if isinstance(value, str) else int(value)

    @field_validator("foreground_auto_await_max_seconds", mode="before")
    @classmethod
    def _coerce_foreground_auto_await_max_seconds(cls, value: Any) -> int:
        _reject_bool_integer_field(value, field_name="foreground_auto_await_max_seconds")
        if isinstance(value, str):
            return _parse_duration_seconds(value)
        if type(value) is not int:
            raise TypeError("foreground_auto_await_max_seconds must be an integer")
        return value

    @field_validator("write_text_file_mode", mode="before")
    @classmethod
    def _coerce_write_text_file_mode(cls, value: Any) -> ShellWriteTextFileMode | None:
        normalized = normalize_shell_write_text_file_mode(value)
        if normalized is not None or value is None:
            return normalized
        raise ValueError(
            "write_text_file_mode must be one of: auto, on, off, apply_patch, edit_file"
        )


class CompactionSettings(BaseModel):
    """Configuration for conversation history compaction."""

    auto: bool = Field(
        default=True,
        description="Automatically compact history when context usage crosses the threshold",
    )
    threshold: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description=(
            "Fraction of the model context window that triggers auto-compaction, for every "
            "model. Unset uses the model's default (e.g. Grok 4.7 compacts at 190k tokens), "
            "else 0.85. A model string's compact_at overrides it"
        ),
    )
    keep_turns: int = Field(
        default=2,
        ge=0,
        description="Number of recent complete turns kept verbatim after compaction",
    )
    strategy: Literal["auto", "client"] = Field(
        default="auto",
        description=(
            "How compaction is performed. 'auto' uses provider-native compaction where the "
            "model supports it and fast-agent's summary otherwise; 'client' always uses "
            "fast-agent's summary"
        ),
    )
    prompt: str | None = Field(
        default=None,
        description=(
            "Custom summarization prompt for compaction. Inline text, or a path to a "
            "text/markdown file. None uses the built-in prompt (see /compact prompt)."
        ),
    )
    model_config = ConfigDict(extra="ignore")
    _config_file: str | None = PrivateAttr(default=None)

    def configured_prompt(self) -> str | None:
        """The configured summarization prompt (inline text or file contents), if any.

        Relative file paths resolve from the config file's directory. An empty or
        unreadable setting means no custom prompt: fast-agent's built-in one applies.
        """
        configured = self.prompt
        if not configured or not configured.strip():
            return None
        candidate = configured.strip()
        if len(candidate) < 1024 and "\n" not in candidate:
            try:
                path = Path(candidate).expanduser()
                if not path.is_absolute() and self._config_file:
                    path = Path(self._config_file).expanduser().resolve().parent / path
                if path.is_file():
                    return path.read_text(encoding="utf-8").strip() or None
            except OSError:
                pass
        return configured

    @property
    def has_custom_prompt(self) -> bool:
        """Whether a custom prompt is configured; it requires a written summary."""
        return self.configured_prompt() is not None


class CacheWarmSettings(BaseModel):
    """Configuration for keeping provider prompt caches warm between model requests."""

    auto: bool = Field(
        default=True,
        description=(
            "Keep the prompt cache warm automatically while a turn waits on tools or "
            "subagents, and while an idle session waits for herdr-core children to report"
        ),
    )
    max_minutes: int = Field(
        default=30,
        ge=1,
        le=24 * 60,
        description=(
            "How long automatic warming continues after the last model request; also the "
            "default /warm duration"
        ),
    )
    interval_seconds: int | None = Field(
        default=None,
        ge=10,
        description=(
            "Seconds between keep-warm requests. Unset derives it from the provider's cache "
            "retention; set it to warm a model whose retention fast-agent does not know"
        ),
    )


class ProgrammaticToolCallingSettings(BaseModel):
    """Programmatic tool calling (PTC): tools are called from model-written Python code.

    When enabled, agents expose a single code execution tool instead of their tools. The
    model writes Python that runs in a pydantic-monty sandbox where every tool is an async
    function; only printed output and the final expression value return to the context.
    """

    enabled: bool | None = None
    """Expose tools through the Python code tool; null uses the model default.
    Override with `--ptc` / `--no-ptc` or the `ptc` model query.
    Local Windows support is experimental and uses tools for file access."""

    search: bool = True
    """With canonical names, defer extra stubs behind `search_tools()` when their combined
    UTF-8 size exceeds 32 KiB. Built-ins and directly exposed tools stay upfront.
    `--ptc-search` forces deferral; `--ptc-all` includes all stubs upfront."""

    # ptc-vocab-v0: remove the temporary comparison setting after matched rollout.
    function_names: Literal["canonical", "profile"] = "canonical"
    """Temporary benchmark comparison switch: canonical PTC vocabulary v1 (default), or
    previous per-model profiles. Remove after the matched naming evaluation; not a permanent
    compatibility setting. Direct (non-PTC) tools are unaffected."""

    direct_tools: list[str] = Field(default_factory=list)
    """Tool names (fnmatch patterns) that stay directly callable alongside the code tool."""

    nested_tools: list[str] = Field(default_factory=list)
    """Tool names (fnmatch patterns) callable only from code, overriding a tool's own
    `direct`/`both` exposure (e.g. the shell and process tools). `["*"]` makes every tool
    code-only. `direct_tools` wins when both match."""

    tool_format: Literal["auto", "json", "freeform"] = "auto"
    """How the code tool receives source: `json` sends a `{"code": ...}` function argument;
    `freeform` sends raw Python as a Responses custom (grammar) tool, avoiding JSON escaping.
    `auto` uses the model's default (freeform for GPT-6)."""

    literal_blocks: Literal["auto", "on", "off"] = "auto"
    """Pass file or script text separately from the Python program, for this call only.
    `auto` enables literals for canonical PTC except on Bedrock or if names conflict.
    Set `"off"` for legacy input or `"on"` to require literals.
    Does not enable PTC or change the tool format, permissions or persistence."""

    literal_example: Literal["file", "shell", "multiline", "multiline_edit"] = "file"
    """Experimental literal guidance. `shell` changes just the example; `multiline` also
    asks for a literal for every multiline argument. `multiline_edit` adds a JSON edit
    example when available. These modes do not enable tools or literals."""

    @field_validator("literal_blocks", mode="before")
    @classmethod
    def _literal_mode(cls, value: object) -> object:
        # YAML 1.1 loaders can decode unquoted on/off as booleans.
        if isinstance(value, bool):
            return "on" if value else "off"
        return value

    inherit_env: list[str] = Field(default_factory=list)
    """Additional exact host variable names visible to sandbox Python with local shell access."""

    type_check: bool = True
    """Type-check code against generated tool stubs before running it."""

    function_persistence: Literal["auto", "off", "session"] = "auto"
    """Allow checked @persist definitions for this agent, including local session resume.
    Auto follows the model default with canonical PTC and type checking."""

    @property
    def allows_session_helpers(self) -> bool:
        """Whether the configured sandbox can host checked session definitions."""
        return (
            self.function_persistence != "off"
            and self.enabled is not False
            and self.function_names == "canonical"
            and self.type_check
        )

    @field_validator("function_persistence", mode="before")
    @classmethod
    def _persistence_mode(cls, value: object) -> object:
        # Some YAML loaders treat unquoted `off` as a boolean.
        return "off" if value is False else value

    @model_validator(mode="after")
    def _check_persistence(self) -> "ProgrammaticToolCallingSettings":
        if self.function_persistence == "session" and not self.allows_session_helpers:
            raise ValueError(
                "ptc.function_persistence: session requires PTC enabled, "
                "function_names: canonical and type_check: true."
            )
        return self

    output_guidance: Literal["auto", "off", "print", "helpers"] = "auto"
    """How the code tool tells the model to read bounded shell captures, which the model
    sees only when printed or returned. `print` says to print the exit code and only the
    part needed, with the `show` sandbox helper as a shortcut; `helpers` leads with printing
    `show(r)`; `off` adds neither the guidance nor `show`. `auto` uses the model's default,
    which is helpers unless the model sets another."""

    max_duration_seconds: float = Field(default=30.0, gt=0)
    """Sandbox compute time limit per execution (time awaiting tools is not counted)."""

    max_memory_mb: int = Field(default=256, gt=0)
    """Sandbox memory limit per execution."""

    output_byte_limit: int = Field(default=DEFAULT_PTC_OUTPUT_BYTE_LIMIT, ge=256)
    """Model-facing byte limit for `exec_sandbox` tool results."""

    model_config = ConfigDict(extra="ignore")
