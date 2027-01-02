"""Typed request model for CLI runtime execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.config import MCPServerSettings, TUISettings
    from fast_agent.llm.request_params import StructuredToolPolicy
    from fast_agent.trace.propagation import TraceContext
    from fast_agent.ui.live_mode import LiveUIMode

Mode = Literal["interactive", "serve"]
ExecutionMode = Literal["repl", "one_shot_message", "one_shot_prompt_file"]


def validate_live_execution(*, mode: Mode, repl: bool, quiet: bool) -> None:
    """Explicit Live selection requires an interactive, visible prompt."""
    if mode != "interactive" or not repl:
        raise ValueError(
            "--live requires interactive mode (cannot combine with --message, --prompt-file, or serve)"
        )
    if quiet:
        raise ValueError("--live cannot be combined with --quiet")


def resolve_execution_mode(
    *,
    message: str | None,
    prompt_file: str | None,
) -> ExecutionMode:
    if message is not None and prompt_file is not None:
        raise ValueError("Cannot combine --message with --prompt-file")
    if message is not None:
        return "one_shot_message"
    if prompt_file is not None:
        return "one_shot_prompt_file"
    return "repl"


@dataclass(frozen=True, slots=True)
class ResumeEndpoint:
    """Original connection options, including launches resumed through hc recovery."""

    requested_model: str | None = None
    local: bool = False
    base_url: str | None = None
    model_url: str | None = None
    model_api: Literal["chat", "responses"] | None = None
    model_auth: str | None = field(default=None, repr=False)
    model_api_key_env: str | None = None


@dataclass(slots=True)
class AgentRunRequest:
    """Normalized request used by the CLI runtime."""

    name: str
    instruction: str | None
    config_path: str | None
    server_list: list[str] | None
    agent_cards: list[str] | None
    card_tools: list[str] | None
    model: str | None
    message: str | None
    prompt_file: str | None
    result_file: str | None
    resume: str | None
    startup_mcp_servers: dict[str, MCPServerSettings] | None
    mcp_startup_notices: tuple[str, ...]
    agent_name: str | None
    target_agent_name: str | None
    skills_directory: Path | None
    home: Path | None
    no_home: bool
    shell_runtime: bool
    no_shell: bool
    mode: Mode
    transport: str
    host: str
    port: int
    tool_description: str | None
    tool_name_template: str | None
    instance_scope: str
    permissions_enabled: bool
    reload: bool
    watch: bool
    json_schema: str | None = None
    schema_model: str | None = None
    structured_tool_policy: StructuredToolPolicy | None = None
    execution_mode: ExecutionMode | None = None
    quiet: bool = False
    timeout_seconds: int | None = None
    missing_shell_cwd_policy: Literal["ask", "create", "warn", "error"] | None = None
    prefer_local_shell: bool = False
    acp_client_tools: bool | None = None
    attachments: list[str] | None = None
    managed_mcp_agent_names: list[str] | None = None
    environment: str | None = None
    workspace: Path | None = None
    trajectory_output: Path | None = None
    atif2_output: Path | None = None
    atif2_with_session: bool = False
    atif2_exclude_tool_errors: bool = False
    atif_parent: TraceContext | None = field(default=None, init=False, repr=False, compare=False)
    # Execution-only correlation for dual output, including isolated runs.
    atif_session_id: str | None = field(default=None, init=False, repr=False, compare=False)
    trajectory_format: Literal["atif"] = "atif"
    subagents: bool | None = None
    subagent_model: str | None = None
    herdr: bool | None = None
    herdr_worker_parent: str | None = None
    image_gen: bool | None = None
    image_gen_model: str | None = None
    model_base_url: str | None = None
    resume_endpoint: ResumeEndpoint | None = None
    resume_model_override: str | None = None
    resume_instance: str | None = field(default=None, repr=False, kw_only=True)
    isolated: bool = False
    ptc: bool | None = None
    ptc_search: bool | None = None
    force_model_picker: bool = False
    ptc_search_forced: bool = False
    live: bool = False
    live_mode: LiveUIMode | None = None

    def __post_init__(self) -> None:
        self._validate_environment_options()
        self._validate_timeout()
        self._validate_model_base_url()
        self._resolve_execution_mode()
        self._validate_force_model_picker()
        self._validate_live_options()
        if self.atif2_output is not None and self.mode != "interactive":
            raise ValueError("--atif2-output is only supported by go")
        if self.atif2_with_session and (self.atif2_output is None or self.no_home or self.isolated):
            raise ValueError("--atif2-with-session requires --atif2-output and a session home")
        if (
            self.atif2_output is not None
            and self.resume is not None
            and not self.atif2_with_session
        ):
            raise ValueError("--resume with --atif2-output requires --atif2-with-session")
        self._validate_structured_options()
        if self.resume is not None and self.resume.startswith("journal-v9/"):
            # A terminal record must never degrade to a bare ID or legacy lookup.
            from typer import BadParameter

            from fast_agent.session.format import session_version

            if session_version() != 9:
                raise BadParameter(
                    "Journal resume requires session format 9.", param_hint="--resume"
                )
            from fast_agent.session.journal import application, wire

            _, _, target = self.resume.partition("/")
            instance, _, name = target.partition("/")
            try:
                self.resume_instance = wire.FILE_ID.validate_python(instance, strict=True)
                self.resume = application.SESSION_ID.validate_python(name, strict=True)
            except ValueError as exc:
                raise BadParameter("Invalid journal address.", param_hint="--resume") from exc

    def _validate_environment_options(self) -> None:
        if self.no_home and self.home is not None:
            raise ValueError("--no-home cannot be combined with --home")
        if self.no_home and self.resume is not None:
            raise ValueError("--no-home cannot be combined with --resume")
        if self.shell_runtime and self.no_shell:
            raise ValueError("--shell cannot be combined with --no-shell")
        if self.subagents is False and self.subagent_model is not None:
            raise ValueError("--subagent-model cannot be combined with --no-subagents")
        if self.subagent_model is not None:
            self.subagents = True
        if self.image_gen is False and self.image_gen_model is not None:
            raise ValueError("--image-gen-model cannot be combined with --no-image-gen")
        if self.image_gen_model is not None:
            self.image_gen = True

    def _validate_timeout(self) -> None:
        if self.timeout_seconds is not None and self.timeout_seconds < 1:
            raise ValueError("--timeout must be a positive integer")

    def _validate_model_base_url(self) -> None:
        if self.model_base_url is None:
            return
        self.model_base_url = self.model_base_url.strip()
        if not self.model_base_url:
            raise ValueError("--base-url cannot be empty")
        if self.model is not None and "," in self.model:
            raise ValueError("--base-url cannot be combined with multiple models")
        if self.resume is not None:
            raise ValueError("--base-url cannot be combined with --resume")

    def _resolve_execution_mode(self) -> None:
        resolved_execution_mode = resolve_execution_mode(
            message=self.message,
            prompt_file=self.prompt_file,
        )
        if self.execution_mode is None:
            self.execution_mode = resolved_execution_mode
        elif self.execution_mode != resolved_execution_mode:
            raise ValueError(
                f"execution_mode {self.execution_mode!r} does not match request inputs"
            )

    def _validate_live_options(self) -> None:
        if self.live_mode is not None:
            from fast_agent.ui.live_mode import normalize_live_mode

            self.live_mode = normalize_live_mode(self.live_mode)
            self.live = True
        if self.live:
            validate_live_execution(mode=self.mode, repl=self.is_repl, quiet=self.quiet)

    def _validate_force_model_picker(self) -> None:
        if not self.force_model_picker:
            return
        if self.model is not None:
            raise ValueError("force_model_picker cannot be combined with an explicit model")
        if self.resume is not None:
            raise ValueError("--model without a value cannot be combined with --resume")
        if self.mode != "interactive" or not self.is_repl:
            raise ValueError("--model without a value requires interactive mode")

    def _validate_structured_options(self) -> None:
        if self.json_schema is not None and self.schema_model is not None:
            raise ValueError("--json-schema cannot be combined with --schema-model")
        if self.attachments and self.execution_mode == "repl":
            raise ValueError("--attach requires --message or --prompt-file")
        if self.structured_tool_policy is not None:
            self._validate_structured_tool_policy()
        if self.json_schema is not None or self.schema_model is not None:
            self._validate_structured_output_mode()

    def _validate_structured_tool_policy(self) -> None:
        from fast_agent.llm.request_params import is_structured_tool_policy

        if not is_structured_tool_policy(self.structured_tool_policy):
            raise ValueError(
                "structured tool policy must be 'auto', 'always', 'defer', or 'no_tools'"
            )
        if self.json_schema is None:
            raise ValueError("--structured-tool-policy requires --json-schema")
        if self.schema_model is not None:
            raise ValueError("--structured-tool-policy cannot be combined with --schema-model")

    def _validate_structured_output_mode(self) -> None:
        if self.execution_mode == "repl":
            raise ValueError("--json-schema/--schema-model requires --message or --prompt-file")
        if self.model is not None and "," in self.model:
            raise ValueError("structured output options cannot be combined with multiple models")
        self.quiet = True

    @property
    def allow_sessions(self) -> bool:
        # A worker can inherit capture after joining its parent's live session.
        trace_only = (
            self.atif2_output is not None
            and not self.atif2_with_session
            and self.atif_parent is None
        )
        return not (self.no_home or self.isolated or trace_only)

    @property
    def is_repl(self) -> bool:
        return self.execution_mode == "repl"

    def repl_live_mode(self, tui: TUISettings) -> LiveUIMode | None:
        """Choose the configured REPL layout before checking terminal capabilities."""
        if self.mode != "interactive" or not self.is_repl or self.quiet:
            return None
        return self.live_mode or tui.live_mode

    def to_agent_setup_kwargs(self) -> dict[str, Any]:
        """Convert to the legacy kwargs shape used by `_run_agent` wrappers."""
        return {
            "name": self.name,
            "instruction": self.instruction,
            "config_path": self.config_path,
            "server_list": self.server_list,
            "agent_cards": self.agent_cards,
            "card_tools": self.card_tools,
            "model": self.model,
            "message": self.message,
            "prompt_file": self.prompt_file,
            "attachments": self.attachments,
            "json_schema": self.json_schema,
            "schema_model": self.schema_model,
            "structured_tool_policy": self.structured_tool_policy,
            "result_file": self.result_file,
            "trajectory_output": self.trajectory_output,
            "atif2_output": self.atif2_output,
            "atif2_with_session": self.atif2_with_session,
            "atif2_exclude_tool_errors": self.atif2_exclude_tool_errors,
            "trajectory_format": self.trajectory_format,
            "resume": self.resume,
            "startup_mcp_servers": self.startup_mcp_servers,
            "mcp_startup_notices": self.mcp_startup_notices,
            "agent_name": self.agent_name,
            "target_agent_name": self.target_agent_name,
            "environment": self.environment,
            "skills_directory": self.skills_directory,
            "home": self.home,
            "workspace": self.workspace,
            "no_home": self.no_home,
            "isolated": self.isolated,
            "shell_runtime": self.shell_runtime,
            "no_shell": self.no_shell,
            "subagents": self.subagents,
            "subagent_model": self.subagent_model,
            "herdr": self.herdr,
            "herdr_worker_parent": self.herdr_worker_parent,
            "image_gen": self.image_gen,
            "image_gen_model": self.image_gen_model,
            "model_base_url": self.model_base_url,
            "prefer_local_shell": self.prefer_local_shell,
            "acp_client_tools": self.acp_client_tools,
            "mode": self.mode,
            "transport": self.transport,
            "host": self.host,
            "port": self.port,
            "tool_description": self.tool_description,
            "tool_name_template": self.tool_name_template,
            "instance_scope": self.instance_scope,
            "permissions_enabled": self.permissions_enabled,
            "reload": self.reload,
            "watch": self.watch,
            "execution_mode": self.execution_mode,
            "quiet": self.quiet,
            "timeout_seconds": self.timeout_seconds,
            "missing_shell_cwd_policy": self.missing_shell_cwd_policy,
            "managed_mcp_agent_names": self.managed_mcp_agent_names,
            "ptc": self.ptc,
            "ptc_search": self.ptc_search,
            "force_model_picker": self.force_model_picker,
            "ptc_search_forced": self.ptc_search_forced,
            "live": self.live,
            "live_mode": self.live_mode,
        }
