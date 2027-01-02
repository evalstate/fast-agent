"""Collaborating controller owning shell and local/environment filesystem runtime state."""

import os
import re
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol
from urllib.parse import urlparse

from mcp_types import ContentBlock, Tool

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.commands.model_capabilities import (
    resolve_model_name,
    resolve_model_params,
    resolve_resolved_model,
)
from fast_agent.config import ShellSettings
from fast_agent.constants import (
    DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT,
    MAX_PROCESS_POLL_WAIT_SECONDS,
)
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.core.logging.logger import Logger
from fast_agent.interfaces import FastAgentLLMProtocol
from fast_agent.io.path_uri import file_uri_to_path
from fast_agent.llm.model_database import ModelDatabase, ModelParameters
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.resolved_model import ResolvedModelSpec
from fast_agent.llm.terminal_output_limits import (
    calculate_terminal_output_limit_for_max_tokens,
    calculate_terminal_output_limit_for_model,
    calculate_terminal_output_limit_for_resolved_model,
)
from fast_agent.patch.engine import resolve_patch_target_path
from fast_agent.patch.errors import ApplyPatchError
from fast_agent.paths import resolve_home_paths
from fast_agent.tools.apply_patch_tool import (
    APPLY_PATCH_TOOL_NAME,
    extract_apply_patch_input,
    parse_patch_hunks,
)
from fast_agent.tools.edit_file_tool import EDIT_FILE_TOOL_NAME
from fast_agent.tools.execution_environment import (
    EnvironmentTemporaryArtifacts,
    ShellEnvironment,
)
from fast_agent.tools.external_runtime_protocol import ExternalRuntime
from fast_agent.tools.filesystem_runtime_protocol import FilesystemRuntime
from fast_agent.tools.filesystem_tool_definitions import (
    ATTACH_MEDIA_TOOL_NAME,
    READ_TEXT_FILE_TOOL_NAME,
    WRITE_TEXT_FILE_TOOL_NAME,
)
from fast_agent.tools.runtime_host import RuntimeHost
from fast_agent.tools.shell_profiles import ResolvedShellToolProfile, ShellToolProfile
from fast_agent.ui import console
from fast_agent.ui.shell_notice import format_shell_notice
from fast_agent.utils.text import strip_casefold, strip_to_none
from fast_agent.utils.tool_names import BASH_TOOL_NAME

if TYPE_CHECKING:
    from fast_agent.tools.environment_filesystem_runtime import EnvironmentFilesystemRuntime
    from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime
    from fast_agent.tools.shell_runtime import ShellRuntime
else:
    EnvironmentFilesystemRuntime = Any
    LocalFilesystemRuntime = Any
    ShellRuntime = Any


class WarningRecorder(Protocol):
    """Callback contract for recording deduplicated agent warnings."""

    def __call__(self, message: str) -> None: ...


class ToolOutputByteLimitProvider(Protocol):
    """Callback contract for resolving model-aware shell output byte limits."""

    def __call__(self, llm: FastAgentLLMProtocol | None = None) -> int: ...


class ShellEditToolMode(StrEnum):
    WRITE_TEXT_FILE = WRITE_TEXT_FILE_TOOL_NAME
    EDIT_FILE = EDIT_FILE_TOOL_NAME
    APPLY_PATCH = APPLY_PATCH_TOOL_NAME
    OFF = "off"


@dataclass(frozen=True, slots=True)
class ShellEditToolFlags:
    write_text_file: bool
    apply_patch: bool
    edit_file: bool

    @classmethod
    def from_mode(cls, mode: ShellEditToolMode) -> "ShellEditToolFlags":
        write_text_file = mode is ShellEditToolMode.WRITE_TEXT_FILE
        return cls(
            write_text_file=write_text_file,
            apply_patch=mode is ShellEditToolMode.APPLY_PATCH,
            edit_file=write_text_file or mode is ShellEditToolMode.EDIT_FILE,
        )


@dataclass(frozen=True, slots=True)
class _ShellRuntimeSettings:
    timeout_seconds: int
    warning_interval_seconds: int
    output_byte_limit: int
    process_poll_default_wait_seconds: int
    tool_profile: ShellToolProfile
    model_tool_profile: ResolvedShellToolProfile | None
    model_shell_tool_name: str | None
    process_poll_max_wait_seconds: int


class McpShellController:
    """Owns shell and local/environment filesystem runtime state and policy."""

    def __init__(
        self,
        *,
        name: str,
        config: AgentConfig,
        context: Context | None,
        logger: Logger,
        host: RuntimeHost,
        record_warning: WarningRecorder,
        session_id_provider: Callable[[], str | None] | None = None,
        tool_output_byte_limit_provider: ToolOutputByteLimitProvider | None = None,
        shell_environment: ShellEnvironment | None = None,
    ) -> None:
        self._name = name
        self._config = config
        self._context = context
        self._logger = logger
        self._host = host
        self._record_warning = record_warning
        self._session_id_provider: Callable[[], str | None] = (
            session_id_provider
            if session_id_provider is not None
            else self.current_shell_session_id
        )
        self._tool_output_byte_limit_provider: ToolOutputByteLimitProvider = (
            tool_output_byte_limit_provider
            if tool_output_byte_limit_provider is not None
            else self.model_tool_output_byte_limit
        )
        self.shell_environment: ShellEnvironment | None = shell_environment
        self.shell_runtime: ShellRuntime | None = None
        self.shell_runtime_enabled = False
        self.shell_access_modes: tuple[str, ...] = ()
        self.activation_reason: str | None = None
        self.notice_emitted = False
        self.allow_shell_notice = False
        self.no_shell_requested = bool(context is not None and context.no_shell)
        self.filesystem_runtime: FilesystemRuntime | None = None
        self.session_working_directory: Path | None = None

    def bind_session_working_directory(self, cwd: Path) -> None:
        """Use the ACP workspace for native host paths, never for a remote environment."""
        from fast_agent.tools.local_shell_executor import LocalEnvironment

        self.session_working_directory = cwd
        if not self.shell_targets_host(external_runtime=None):
            return

        # The ACP instance owns its local environment; detached clones in the same
        # session share its filesystem base.
        environment = self.shell_environment
        if self.shell_runtime is not None:
            self.shell_runtime.bind_session_working_directory(cwd)
        elif type(environment) is LocalEnvironment:
            environment.bind_session_working_directory(cwd)
        if (runtime := self.local_filesystem_runtime()) is not None:
            runtime.set_working_directory(cwd)

    def _context_requests_shell_runtime(self) -> bool:
        if self._context is None:
            return False
        return bool((self._context.model_extra or {}).get("shell_runtime", False))

    def _initial_activation_flags(self) -> tuple[bool, bool]:
        shell_flag_requested = (
            self._context_requests_shell_runtime() and not self.no_shell_requested
        )
        shell_config_requested = bool(self._config.shell) and not self.no_shell_requested
        return shell_flag_requested, shell_config_requested

    def needs_initial_activation(self, *, skills_configured: bool) -> bool:
        shell_flag_requested, shell_config_requested = self._initial_activation_flags()
        return (
            self._shell_activation_reason(
                shell_flag_requested=shell_flag_requested,
                shell_config_requested=shell_config_requested,
                skills_configured=skills_configured,
            )
            is not None
        )

    def configure_initial(
        self,
        *,
        skills_configured: bool,
        canonical_ptc: bool,
        llm: FastAgentLLMProtocol | None = None,
    ) -> None:
        shell_flag_requested, shell_config_requested = self._initial_activation_flags()
        self.activation_reason = self._shell_activation_reason(
            shell_flag_requested=shell_flag_requested,
            shell_config_requested=shell_config_requested,
            skills_configured=skills_configured,
        )
        if self.activation_reason is None:
            return

        self.shell_access_modes = self._shell_access_modes_for_activation(
            shell_flag_requested=shell_flag_requested,
            skills_configured=skills_configured,
        )
        self.activate_shell_runtime(
            self.activation_reason,
            working_directory=self._config.cwd,
            access_modes=self.shell_access_modes,
            external_runtime=None,
            canonical_ptc=canonical_ptc,
            llm=llm,
        )

    def _shell_activation_reason(
        self,
        *,
        shell_flag_requested: bool,
        shell_config_requested: bool,
        skills_configured: bool,
    ) -> str | None:
        reasons: list[str] = []
        if shell_flag_requested:
            reasons.append("--shell flag")
        if shell_config_requested:
            reasons.append("agent config")
        if skills_configured and not self.no_shell_requested:
            reasons.append("agent skills configuration")
        if not reasons:
            return None
        if reasons == ["agent skills configuration"]:
            return "because agent skills are configured"
        return "via " + " and ".join(reasons)

    @staticmethod
    def _shell_access_modes_for_activation(
        *,
        shell_flag_requested: bool,
        skills_configured: bool,
    ) -> tuple[str, ...]:
        modes: list[str] = []
        if skills_configured:
            modes.append("skills")
        if shell_flag_requested:
            modes.append("switch")
        return tuple(modes)

    async def close(self) -> None:
        if self.shell_runtime is not None:
            await self.shell_runtime.close()

    def needs_skills_activation(self, *, external_runtime: ExternalRuntime | None) -> bool:
        return (
            not self.no_shell_requested
            and not self.shell_runtime_enabled
            and external_runtime is None
        )

    def ensure_for_skills(
        self,
        *,
        external_runtime: ExternalRuntime | None,
        canonical_ptc: bool,
        llm: FastAgentLLMProtocol | None = None,
    ) -> None:
        if not self.needs_skills_activation(external_runtime=external_runtime):
            return

        self.activate_shell_runtime(
            "because agent skills are configured",
            working_directory=self._config.cwd,
            access_modes=("skills",),
            show_shell_notice=True,
            external_runtime=external_runtime,
            canonical_ptc=canonical_ptc,
            llm=llm,
        )

    def enable_shell(
        self,
        working_directory: Path | None = None,
        *,
        access_mode: str = "direct",
        external_runtime: ExternalRuntime | None = None,
        canonical_ptc: bool = False,
        llm: FastAgentLLMProtocol | None = None,
    ) -> None:
        if self.shell_runtime_enabled:
            shell_runtime = self.shell_runtime
            if working_directory is not None and shell_runtime is not None:
                shell_runtime.set_working_directory(working_directory)
                local_runtime = self.local_filesystem_runtime()
                if local_runtime is not None and self.session_working_directory is None:
                    local_runtime.set_working_directory(working_directory)

            self.maybe_enable_local_filesystem_runtime(
                working_directory,
                canonical_ptc=canonical_ptc,
                llm=llm,
            )
            return

        self.activate_shell_runtime(
            "via enable_shell() call",
            working_directory=working_directory,
            access_modes=(access_mode,),
            external_runtime=external_runtime,
            canonical_ptc=canonical_ptc,
            llm=llm,
        )

    def local_filesystem_runtime(self) -> LocalFilesystemRuntime | None:
        from fast_agent.tools.composite_filesystem_runtime import CompositeFilesystemRuntime
        from fast_agent.tools.local_filesystem_runtime import (
            LocalFilesystemRuntime as LocalRuntimeCls,
        )

        runtime = self.filesystem_runtime
        if isinstance(runtime, LocalRuntimeCls):
            return runtime
        if isinstance(runtime, CompositeFilesystemRuntime):
            primary = runtime.primary
            if isinstance(primary, LocalRuntimeCls):
                return primary
            fallback = runtime.fallback
            if isinstance(fallback, LocalRuntimeCls):
                return fallback
        return None

    def environment_filesystem_runtime(self) -> EnvironmentFilesystemRuntime | None:
        from fast_agent.tools.composite_filesystem_runtime import CompositeFilesystemRuntime
        from fast_agent.tools.environment_filesystem_runtime import (
            EnvironmentFilesystemRuntime as EnvironmentRuntimeCls,
        )

        runtime = self.filesystem_runtime
        if isinstance(runtime, EnvironmentRuntimeCls):
            return runtime
        if isinstance(runtime, CompositeFilesystemRuntime):
            primary = runtime.primary
            if isinstance(primary, EnvironmentRuntimeCls):
                return primary
            fallback = runtime.fallback
            if isinstance(fallback, EnvironmentRuntimeCls):
                return fallback
        return None

    def drop_local_filesystem_runtime(self) -> None:
        from fast_agent.tools.composite_filesystem_runtime import CompositeFilesystemRuntime

        local_runtime = self.local_filesystem_runtime()
        if local_runtime is None:
            return
        runtime = self.filesystem_runtime
        if runtime is local_runtime:
            self.filesystem_runtime = None
            return
        if isinstance(runtime, CompositeFilesystemRuntime):
            if runtime.primary is local_runtime:
                self.filesystem_runtime = runtime.fallback
            elif runtime.fallback is local_runtime:
                self.filesystem_runtime = runtime.primary

    def consume_pending_media_attachments(self) -> list[ContentBlock]:
        local_runtime = self.local_filesystem_runtime()
        if local_runtime is not None:
            return local_runtime.consume_pending_media_attachments()
        environment_runtime = self.environment_filesystem_runtime()
        if environment_runtime is not None:
            return environment_runtime.consume_pending_media_attachments()
        return []

    def temporary_artifact_environment(
        self,
        *,
        external_runtime: ExternalRuntime | None,
    ) -> EnvironmentTemporaryArtifacts | None:
        environment = self.shell_environment
        if not isinstance(environment, EnvironmentTemporaryArtifacts):
            return None
        if not self.shell_runtime_enabled or external_runtime is not None:
            return None
        filesystem_runtime = self.filesystem_runtime
        if (
            filesystem_runtime is not None
            and filesystem_runtime is not self.environment_filesystem_runtime()
        ):
            return None
        return environment

    @property
    def has_filesystem_read_text_file_tool(self) -> bool:
        """Whether the active filesystem runtime currently exposes read_text_file."""
        if self.filesystem_runtime is None:
            return False
        return any(
            tool.name == READ_TEXT_FILE_TOOL_NAME for tool in self.filesystem_runtime.tools if tool
        )

    def set_filesystem_runtime(self, runtime: FilesystemRuntime) -> None:
        from fast_agent.tools.composite_filesystem_runtime import CompositeFilesystemRuntime
        from fast_agent.tools.local_filesystem_runtime import (
            LocalFilesystemRuntime as LocalRuntimeCls,
        )

        fallback = self.local_filesystem_runtime()
        if fallback is None and self.session_working_directory is not None:
            fallback = self.environment_filesystem_runtime()
        if isinstance(runtime, (LocalRuntimeCls, CompositeFilesystemRuntime)):
            self.filesystem_runtime = runtime
        elif fallback is not None and runtime is not fallback:
            self.filesystem_runtime = CompositeFilesystemRuntime(primary=runtime, fallback=fallback)
        else:
            self.filesystem_runtime = runtime
        current_local_runtime = self.local_filesystem_runtime()
        if current_local_runtime is not None:
            current_local_runtime.bind(self._host)
        self._logger.info(
            f"Filesystem runtime injected: {type(runtime).__name__}",
            runtime_type=type(runtime).__name__,
        )

    def shell_targets_host(self, *, external_runtime: ExternalRuntime | None) -> bool:
        """Check the execution target independently of whether shell access is enabled."""
        from fast_agent.tools.local_shell_executor import LocalEnvironment

        return external_runtime is None and (
            self.shell_environment is None or type(self.shell_environment) is LocalEnvironment
        )

    def supports_local_ptc(self, *, external_runtime: ExternalRuntime | None) -> bool:
        """Return True when shell and filesystem runtimes only target a supported local host."""
        from fast_agent.tools.composite_filesystem_runtime import CompositeFilesystemRuntime
        from fast_agent.tools.environment_filesystem_runtime import (
            EnvironmentFilesystemRuntime as EnvironmentRuntimeCls,
        )
        from fast_agent.tools.local_filesystem_runtime import (
            LocalFilesystemRuntime as LocalRuntimeCls,
        )
        from fast_agent.tools.local_shell_executor import LocalEnvironment

        def local_filesystem(runtime: FilesystemRuntime | None) -> bool:
            if runtime is None or type(runtime) is LocalRuntimeCls:
                return True
            if type(runtime) is CompositeFilesystemRuntime:
                return local_filesystem(runtime.primary) and local_filesystem(runtime.fallback)
            return (
                type(runtime) is EnvironmentRuntimeCls
                and type(runtime.filesystem) is LocalEnvironment
                and runtime.filesystem is self.shell_environment
            )

        return (
            os.name in ("posix", "nt")
            and self.shell_targets_host(external_runtime=external_runtime)
            and local_filesystem(self.filesystem_runtime)
        )

    def effective_working_directory(self) -> str:
        """Resolve local sandbox paths against the agent's effective working directory."""
        if self.shell_runtime is not None and self.shell_runtime_enabled:
            return Path(self.shell_runtime.command_working_directory()).as_posix()
        runtime = self.local_filesystem_runtime()
        if runtime is not None:
            directory = runtime.working_directory
        elif (environment_runtime := self.environment_filesystem_runtime()) is not None:
            directory = Path(environment_runtime.filesystem.resolve_path("."))
        else:
            directory = self.session_working_directory or self._config.cwd or Path.cwd()
        return directory.absolute().as_posix()

    def filesystem_call_arguments(
        self,
        runtime: FilesystemRuntime,
        name: str,
        arguments: dict[str, Any] | None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Prepare native filesystem dispatch and permission payloads in a bound session."""
        from fast_agent.tools.environment_filesystem_runtime import EnvironmentFilesystemRuntime
        from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime
        from fast_agent.tools.local_shell_executor import LocalEnvironment

        cwd = self.session_working_directory
        if cwd is None or not arguments:
            return arguments, arguments
        local_environment = (
            runtime.filesystem
            if isinstance(runtime, EnvironmentFilesystemRuntime)
            and type(runtime.filesystem) is LocalEnvironment
            else None
        )
        if not isinstance(runtime, LocalFilesystemRuntime) and local_environment is None:
            return arguments, arguments

        if name == APPLY_PATCH_TOOL_NAME:

            def resolve_patch_path(path: Path) -> str:
                if local_environment is not None:
                    return local_environment.resolve_path(str(path))
                return str(resolve_patch_target_path(path, cwd))

            # Preserve the patch and the engine's directory-entry semantics. Show the
            # targets (including move destinations) separately in the approval payload.
            patch_text = extract_apply_patch_input(arguments)
            if patch_text is not None:
                with suppress(ApplyPatchError):
                    paths = [
                        resolve_patch_path(path)
                        for hunk in parse_patch_hunks(patch_text)
                        for path in (
                            (hunk.path, hunk.move_path)
                            if hunk.kind == "update" and hunk.move_path is not None
                            else (hunk.path,)
                        )
                    ]
                    return arguments, {**arguments, "cwd": str(cwd), "paths": paths}
            return arguments, arguments

        key = "source" if name == ATTACH_MEDIA_TOOL_NAME else "path"
        raw_path = arguments.get(key)
        if not isinstance(raw_path, str) or not raw_path.strip():
            return arguments, arguments
        path = Path(raw_path.strip()).expanduser()
        if name == ATTACH_MEDIA_TOOL_NAME and not path.is_absolute():
            uri = urlparse(raw_path.strip())
            if uri.scheme == "file":
                path = file_uri_to_path(uri).expanduser()
            elif uri.scheme:
                return arguments, arguments
        resolved = {**arguments, key: str((cwd / path).resolve())}
        return resolved, resolved

    def is_filesystem_runtime_tool(self, tool_name: str) -> bool:
        from fast_agent.tools.composite_filesystem_runtime import CompositeFilesystemRuntime

        runtime = self.filesystem_runtime
        if isinstance(runtime, CompositeFilesystemRuntime) and runtime.reserves_tool_name(
            tool_name
        ):
            # Direct calls to hidden delegated names must still be rejected by the
            # filesystem router, not tried against a native tool or another backend.
            return True
        return runtime is not None and any(tool.name == tool_name for tool in runtime.tools)

    def filesystem_tool_names(self) -> set[str]:
        if self.filesystem_runtime is None:
            return set()
        return {tool.name for tool in self.filesystem_runtime.tools}

    def filesystem_runtime_tools(self, *, sandbox_reads: bool) -> list[Tool]:
        if not self.filesystem_runtime:
            return []
        return [
            tool
            for tool in self.filesystem_runtime.tools
            if tool is not None and not (sandbox_reads and tool.name == READ_TEXT_FILE_TOOL_NAME)
        ]

    @staticmethod
    def _resolve_shell_working_directory(path: Path) -> Path:
        """Resolve a configured shell working directory for validation messages."""
        if path.is_absolute():
            return path.resolve()
        return (Path.cwd() / path).resolve()

    def _warn_if_invalid_shell_working_directory(self, working_directory: Path | None) -> None:
        """Emit a startup warning when a configured shell cwd is missing/invalid."""
        if working_directory is None:
            return

        resolved = self._resolve_shell_working_directory(working_directory)
        if not resolved.exists():
            self._record_warning(
                " ".join(
                    [
                        f"[dim]Agent '{self._name}' has shell cwd that does not exist: {resolved}.",
                        f"Configured cwd: {working_directory}.",
                        "Shell commands will fail until this path exists.[/dim]",
                    ]
                ),
            )
            return

        if not resolved.is_dir():
            self._record_warning(
                " ".join(
                    [
                        f"[dim]Agent '{self._name}' has shell cwd that is not a directory: {resolved}.",
                        f"Configured cwd: {working_directory}.",
                        "Shell commands will fail until this points to a directory.[/dim]",
                    ]
                ),
            )

    def shell_settings(self) -> ShellSettings:
        if self._context is not None and self._context.config is not None:
            return self._context.config.shell_execution
        return ShellSettings()

    def _resolve_shell_runtime_settings(
        self,
        llm: FastAgentLLMProtocol | None = None,
    ) -> _ShellRuntimeSettings:
        timeout_seconds = 90
        warning_interval_seconds = 30
        config_output_byte_limit = None
        shell_config = (
            self._context.config.shell_execution
            if self._context is not None and self._context.config is not None
            else None
        )
        if shell_config is not None:
            timeout_seconds = shell_config.timeout_seconds
            warning_interval_seconds = shell_config.warning_interval_seconds
            config_output_byte_limit = shell_config.output_byte_limit

        output_limit_selection = (
            shell_config.output_byte_limit_selection if shell_config is not None else "auto"
        )
        configured_profile: ShellToolProfile = (
            shell_config.tool_profile if shell_config is not None else "auto"
        )
        model_params = self.resolve_shell_model_params(llm)
        model_tool_profile = model_params.shell_tool_profile if model_params is not None else None
        model_shell_tool_name = model_params.shell_tool_name if model_params is not None else None
        model_name = self._resolve_shell_tool_model_name(llm)

        if output_limit_selection == "explicit" and config_output_byte_limit is not None:
            output_byte_limit = config_output_byte_limit
        elif output_limit_selection == "auto":
            max_output_tokens = (
                ModelDatabase.get_max_output_tokens(model_name) if model_name else None
            )
            output_byte_limit = calculate_terminal_output_limit_for_max_tokens(max_output_tokens)
        else:
            model_override = (
                ModelDatabase.get_shell_output_byte_limit(model_name) if model_name else None
            )
            output_byte_limit = (
                model_override
                if model_override is not None
                else config_output_byte_limit or DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT
            )
        return _ShellRuntimeSettings(
            timeout_seconds=timeout_seconds,
            warning_interval_seconds=warning_interval_seconds,
            output_byte_limit=output_byte_limit,
            process_poll_default_wait_seconds=self._model_process_poll_default_wait_seconds(llm),
            tool_profile=configured_profile,
            model_tool_profile=model_tool_profile,
            model_shell_tool_name=model_shell_tool_name,
            process_poll_max_wait_seconds=self._effective_process_poll_max_wait_seconds(llm),
        )

    def _model_process_poll_default_wait_seconds(
        self,
        llm: FastAgentLLMProtocol | None = None,
    ) -> int:
        resolved_model = resolve_resolved_model(llm) if llm is not None else None
        if isinstance(resolved_model, ResolvedModelSpec):
            return resolved_model.process_poll_default_wait_seconds
        model_params = resolve_model_params(llm)
        if model_params is not None:
            return model_params.process_poll_default_wait_seconds
        model_name = (
            resolve_model_name(llm) if llm is not None else self._resolve_shell_tool_model_name()
        )
        params = ModelDatabase.get_model_params(model_name) if model_name else None
        return params.process_poll_default_wait_seconds if params is not None else 0

    def _effective_process_poll_max_wait_seconds(
        self,
        llm: FastAgentLLMProtocol | None = None,
    ) -> int:
        """Return the wait ceiling: explicit config, or the cache-warm default."""
        shell_config = self.shell_settings()
        configured = shell_config.process_poll_max_wait_seconds
        if "process_poll_max_wait_seconds" in shell_config.model_fields_set:
            return configured
        model_period = self._model_process_poll_default_wait_seconds(llm)
        return min(max(configured, model_period), MAX_PROCESS_POLL_WAIT_SECONDS)

    def validate_llm_poll_period(self, llm: FastAgentLLMProtocol) -> None:
        resolved_model = resolve_resolved_model(llm)
        if not isinstance(resolved_model, ResolvedModelSpec):
            return
        poll_period = resolved_model.model_config.process_poll_default_wait_seconds
        if poll_period is None:
            return
        shell_config = self.shell_settings()
        if "process_poll_max_wait_seconds" not in shell_config.model_fields_set:
            # The default ceiling yields to an intentionally longer model wait period.
            return
        maximum = shell_config.process_poll_max_wait_seconds
        if poll_period > maximum:
            raise ModelConfigError(
                f"Model query poll_period={poll_period} exceeds "
                f"shell_execution.process_poll_max_wait_seconds={maximum}. "
                "Lower poll_period or raise the configured maximum."
            )

    def _shell_read_text_file_enabled(self) -> bool:
        """Return whether shell-enabled agents should expose local read_text_file."""
        if not self._context or not self._context.config:
            return True
        return self._context.config.shell_execution.enable_read_text_file

    def _shell_attach_media_mode(self) -> Literal["auto", "on", "off"]:
        """Return whether shell-enabled agents should expose local attach_media."""
        if not self._context or not self._context.config:
            return "auto"
        return self._context.config.shell_execution.enable_attach_media

    def resolve_shell_edit_tool_mode(
        self,
        llm: FastAgentLLMProtocol | None = None,
        *,
        canonical_ptc: bool = False,
    ) -> ShellEditToolMode:
        """Return which shell edit tool should be exposed for the current model/config."""
        mode_raw = (
            self._context.config.shell_execution.write_text_file_mode
            if self._context and self._context.config
            else None
        )
        mode = strip_casefold(mode_raw) if isinstance(mode_raw, str) else None
        if canonical_ptc:
            return ShellEditToolMode.OFF if mode == "off" else ShellEditToolMode.WRITE_TEXT_FILE
        configured_modes = {
            "on": ShellEditToolMode.WRITE_TEXT_FILE,
            ShellEditToolMode.OFF.value: ShellEditToolMode.OFF,
            ShellEditToolMode.APPLY_PATCH.value: ShellEditToolMode.APPLY_PATCH,
            ShellEditToolMode.EDIT_FILE.value: ShellEditToolMode.EDIT_FILE,
        }
        if mode in configured_modes:
            return configured_modes[mode]

        model_params = self.resolve_shell_model_params(llm)
        if model_params is not None and model_params.shell_edit_tool is not None:
            return ShellEditToolMode(model_params.shell_edit_tool)

        model_name = (
            resolve_model_name(llm) if llm is not None else self._resolve_shell_tool_model_name()
        )
        if self._prefers_apply_patch_model(model_name):
            return ShellEditToolMode.APPLY_PATCH
        if self._prefers_anthropic_edit_file_model(model_name):
            return ShellEditToolMode.EDIT_FILE
        return ShellEditToolMode.WRITE_TEXT_FILE

    def shell_edit_tool_flags(
        self,
        llm: FastAgentLLMProtocol | None = None,
        *,
        canonical_ptc: bool = False,
    ) -> ShellEditToolFlags:
        return ShellEditToolFlags.from_mode(
            self.resolve_shell_edit_tool_mode(llm, canonical_ptc=canonical_ptc)
        )

    def _resolve_shell_tool_model_name(
        self,
        llm: FastAgentLLMProtocol | None = None,
    ) -> str | None:
        """Resolve the best-available model name for shell tool policy decisions."""
        llm_model = llm.model_name if llm is not None else None
        if (model_name := strip_to_none(llm_model)) is not None:
            return model_name

        model_name = self._config.model
        if not model_name and self._context and self._context.config:
            model_name = self._context.config.default_model
        return model_name

    def resolve_shell_model_params(
        self,
        llm: FastAgentLLMProtocol | None = None,
    ) -> ModelParameters | None:
        if llm is not None:
            model_params = resolve_model_params(llm)
            if model_params is not None:
                return model_params
        model_name = self._resolve_shell_tool_model_name(llm)
        return ModelDatabase.get_model_params(model_name) if model_name else None

    def resolve_minimal_shell_tool_contract(
        self,
        llm: FastAgentLLMProtocol | None = None,
    ) -> tuple[str, bool]:
        model_params = self.resolve_shell_model_params(llm)
        if model_params is None:
            return BASH_TOOL_NAME, False
        return (
            model_params.shell_tool_name or BASH_TOOL_NAME,
            model_params.shell_tool_requires_description,
        )

    @staticmethod
    def _prefers_apply_patch_model(model_name: str | None) -> bool:
        """Return True for Codex and GPT-5.2+ models."""
        if not model_name:
            return False

        normalized = ModelDatabase.normalize_model_name(model_name)
        if "codex" in normalized:
            return True

        match = re.match(r"^gpt-5(?:\.(\d+))?", normalized)
        if match is None:
            return False

        minor = match.group(1)
        if minor is None:
            return False
        return int(minor) >= 2

    @staticmethod
    def _prefers_extended_shell_guidance(model_name: str | None) -> bool:
        """Return True for GPT-5.6-class models."""
        if not model_name:
            return False
        normalized = ModelDatabase.normalize_model_name(model_name)
        return re.match(r"^gpt-5\.6(?:$|[-.])", normalized) is not None

    @staticmethod
    def _prefers_anthropic_edit_file_model(model_name: str | None) -> bool:
        """Return True for Anthropic-series models."""
        if not model_name:
            return False

        normalized = ModelDatabase.normalize_model_name(model_name)
        params = ModelDatabase.get_model_params(normalized)
        if params is not None and params.default_provider in {
            Provider.ANTHROPIC,
            Provider.ANTHROPIC_VERTEX,
        }:
            return True
        return re.search(r"(?:^|[./:])claude-", normalized) is not None

    def _apply_filesystem_enabled_tools(
        self,
        runtime: LocalFilesystemRuntime | EnvironmentFilesystemRuntime,
        *,
        edit_flags: ShellEditToolFlags,
    ) -> None:
        runtime.set_enabled_tools(
            enable_read=self._shell_read_text_file_enabled(),
            enable_write=edit_flags.write_text_file,
            enable_apply_patch=edit_flags.apply_patch,
            enable_edit_file=edit_flags.edit_file,
            enable_attach_media=self._shell_attach_media_mode(),
        )

    def maybe_enable_local_filesystem_runtime(
        self,
        working_directory: Path | None = None,
        *,
        canonical_ptc: bool = False,
        llm: FastAgentLLMProtocol | None = None,
    ) -> None:
        """Enable local filesystem runtime when shell mode is active and configured."""
        if not self.shell_runtime_enabled:
            return

        from fast_agent.tools.composite_filesystem_runtime import CompositeFilesystemRuntime
        from fast_agent.tools.environment_filesystem_runtime import (
            EnvironmentFilesystemRuntime as EnvironmentRuntimeCls,
        )
        from fast_agent.tools.execution_environment import EnvironmentFilesystem
        from fast_agent.tools.local_filesystem_runtime import (
            LocalFilesystemRuntime as LocalRuntimeCls,
        )

        enable_read = self._shell_read_text_file_enabled()
        enable_attach_media = self._shell_attach_media_mode()
        model_info = llm.model_info if llm is not None else None
        edit_flags = self.shell_edit_tool_flags(llm, canonical_ptc=canonical_ptc)
        environment_filesystem = self.shell_environment
        environment_runtime = self.environment_filesystem_runtime()
        if isinstance(environment_filesystem, EnvironmentFilesystem):
            if environment_runtime is not None:
                self._apply_filesystem_enabled_tools(environment_runtime, edit_flags=edit_flags)
                environment_runtime.set_model_info(model_info)
                environment_runtime.bind(self._host)
                return

            environment_runtime = EnvironmentRuntimeCls(
                environment_filesystem,
                enable_read=enable_read,
                enable_write=edit_flags.write_text_file,
                enable_apply_patch=edit_flags.apply_patch,
                enable_edit_file=edit_flags.edit_file,
                enable_attach_media=enable_attach_media,
                model_info=model_info,
                host=self._host,
            )
            if self.filesystem_runtime is None:
                self.filesystem_runtime = environment_runtime
            else:
                self.filesystem_runtime = CompositeFilesystemRuntime(
                    primary=self.filesystem_runtime,
                    fallback=environment_runtime,
                )
            self._logger.info(
                "Environment filesystem runtime enabled",
                runtime_type=type(self.filesystem_runtime).__name__,
                read_enabled=enable_read,
                write_enabled=edit_flags.write_text_file,
                apply_patch_enabled=edit_flags.apply_patch,
                edit_file_enabled=edit_flags.edit_file,
                attach_media_enabled=enable_attach_media,
            )
            return

        if self.shell_environment is not None:
            self.drop_local_filesystem_runtime()
            return

        working_directory = self.session_working_directory or working_directory
        local_runtime = self.local_filesystem_runtime()
        if local_runtime is not None:
            if working_directory is not None:
                local_runtime.set_working_directory(working_directory)
            local_runtime.set_model_info(model_info)
            local_runtime.bind(self._host)
            self._apply_filesystem_enabled_tools(local_runtime, edit_flags=edit_flags)
            return

        runtime_working_directory = (
            working_directory if working_directory is not None else self._config.cwd
        )
        local_runtime = LocalRuntimeCls(
            self._logger,
            working_directory=runtime_working_directory,
            enable_read=enable_read,
            enable_write=edit_flags.write_text_file,
            enable_apply_patch=edit_flags.apply_patch,
            enable_edit_file=edit_flags.edit_file,
            enable_attach_media=enable_attach_media,
            model_info=model_info,
            host=self._host,
        )
        if self.filesystem_runtime is None:
            self.filesystem_runtime = local_runtime
        else:
            self.filesystem_runtime = CompositeFilesystemRuntime(
                primary=self.filesystem_runtime,
                fallback=local_runtime,
            )
        self._logger.info(
            "Local filesystem runtime enabled",
            runtime_type=type(self.filesystem_runtime).__name__,
            read_enabled=enable_read,
            write_enabled=edit_flags.write_text_file,
            apply_patch_enabled=edit_flags.apply_patch,
            edit_file_enabled=edit_flags.edit_file,
            attach_media_enabled=enable_attach_media,
        )

    def shell_output_limit_overridden(self) -> bool:
        """Return True when shell output byte limit is explicitly configured."""
        if not self._context or not self._context.config:
            return False
        shell_config = self._context.config.shell_execution
        return shell_config.output_byte_limit_selection == "explicit"

    def configure_for_llm(
        self,
        llm: FastAgentLLMProtocol,
        *,
        canonical_ptc: bool,
    ) -> None:
        """Apply model- and PTC-dependent settings to the filesystem and shell runtimes."""
        local_runtime = self.local_filesystem_runtime()
        if local_runtime is not None:
            edit_flags = self.shell_edit_tool_flags(llm, canonical_ptc=canonical_ptc)
            local_runtime.set_model_info(llm.model_info)
            self._apply_filesystem_enabled_tools(local_runtime, edit_flags=edit_flags)
        environment_runtime = self.environment_filesystem_runtime()
        if environment_runtime is not None:
            edit_flags = self.shell_edit_tool_flags(llm, canonical_ptc=canonical_ptc)
            self._apply_filesystem_enabled_tools(environment_runtime, edit_flags=edit_flags)
            environment_runtime.set_model_info(llm.model_info)

        if self.shell_runtime is None:
            return
        model_name = resolve_model_name(llm)
        shell_tool_name, require_description = self.resolve_minimal_shell_tool_contract(llm)
        self.shell_runtime.set_minimal_shell_tool_contract(
            tool_name=shell_tool_name,
            require_description=require_description,
            extended_guidance=self._prefers_extended_shell_guidance(model_name),
        )
        shell_config = (
            self._context.config.shell_execution
            if self._context is not None and self._context.config is not None
            else None
        )
        configured_profile: ShellToolProfile = (
            shell_config.tool_profile if shell_config is not None else "auto"
        )
        model_params = self.resolve_shell_model_params(llm)
        self.shell_runtime.set_max_process_poll_seconds(
            self._effective_process_poll_max_wait_seconds(llm)
        )
        self.shell_runtime.set_tool_profile(
            configured_profile,
            canonical_ptc=canonical_ptc,
            model_profile=(model_params.shell_tool_profile if model_params is not None else None),
            model_shell_tool_name=(
                model_params.shell_tool_name if model_params is not None else None
            ),
        )
        self.shell_runtime.set_process_poll_default_wait_seconds(
            self._model_process_poll_default_wait_seconds(llm)
        )
        if self.shell_output_limit_overridden():
            return

        self.shell_runtime.set_output_byte_limit(self._tool_output_byte_limit_provider(llm))

    def model_tool_output_byte_limit(
        self,
        llm: FastAgentLLMProtocol | None = None,
    ) -> int:
        resolved_model = resolve_resolved_model(llm) if llm is not None else None
        shell_config = (
            self._context.config.shell_execution
            if self._context is not None and self._context.config is not None
            else None
        )
        automatic_sizing = (
            shell_config is None or shell_config.output_byte_limit_selection == "auto"
        )
        if resolved_model is not None:
            if automatic_sizing:
                return calculate_terminal_output_limit_for_max_tokens(
                    resolved_model.max_output_tokens
                )
            model_override = (
                resolved_model.model_params.shell_output_byte_limit
                if resolved_model.model_params is not None
                else None
            )
            if model_override is not None:
                return calculate_terminal_output_limit_for_resolved_model(resolved_model)
        model_name = (
            resolve_model_name(llm) if llm is not None else self._resolve_shell_tool_model_name()
        )
        model_override = (
            ModelDatabase.get_shell_output_byte_limit(model_name) if model_name else None
        )
        if automatic_sizing:
            max_output_tokens = (
                ModelDatabase.get_max_output_tokens(model_name) if model_name else None
            )
            return calculate_terminal_output_limit_for_max_tokens(max_output_tokens)
        if model_override is not None:
            return calculate_terminal_output_limit_for_model(model_name)
        return shell_config.output_byte_limit or DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT

    def activate_shell_runtime(
        self,
        activation_reason: str | None,
        *,
        working_directory: Path | None = None,
        access_modes: tuple[str, ...] = (),
        show_shell_notice: bool = False,
        external_runtime: ExternalRuntime | None = None,
        canonical_ptc: bool = False,
        llm: FastAgentLLMProtocol | None = None,
    ) -> None:
        if activation_reason is not None and external_runtime is not None:
            return

        from fast_agent.tools.shell_runtime import ShellRuntime as ShellRuntimeCls

        session_cwd = (
            self.session_working_directory
            if self.shell_targets_host(external_runtime=None)
            else None
        )
        if session_cwd is None:
            self._warn_if_invalid_shell_working_directory(working_directory)

        shell_settings = self._resolve_shell_runtime_settings(llm)
        shell_tool_name, require_description = self.resolve_minimal_shell_tool_contract(llm)
        config = self._context.config if self._context is not None else None
        durable_process_root = (
            resolve_home_paths(config).processes
            if os.name == "posix"
            and config is not None
            and not config._fast_agent_no_home
            and (config.home is not None or config._fast_agent_home is not None)
            else None
        )

        self.activation_reason = activation_reason
        self.shell_runtime = ShellRuntimeCls(
            activation_reason,
            self._logger,
            timeout_seconds=shell_settings.timeout_seconds,
            warning_interval_seconds=shell_settings.warning_interval_seconds,
            working_directory=working_directory,
            output_byte_limit=shell_settings.output_byte_limit,
            process_poll_default_wait_seconds=shell_settings.process_poll_default_wait_seconds,
            tool_profile=shell_settings.tool_profile,
            model_tool_profile=shell_settings.model_tool_profile,
            canonical_ptc=canonical_ptc,
            model_shell_tool_name=shell_settings.model_shell_tool_name,
            process_poll_max_wait_seconds=shell_settings.process_poll_max_wait_seconds,
            config=config,
            agent_name=self._name,
            shell_environment=self.shell_environment,
            minimal_shell_tool_name=shell_tool_name,
            minimal_shell_tool_requires_description=require_description,
            extended_guidance=self._prefers_extended_shell_guidance(
                self._resolve_shell_tool_model_name(llm)
            ),
            durable_process_root=durable_process_root,
            session_id_provider=self._session_id_provider,
            host=self._host,
        )
        if session_cwd is not None:
            self.shell_runtime.bind_session_working_directory(session_cwd)
        self.shell_runtime_enabled = self.shell_runtime.enabled
        self.shell_access_modes = access_modes if self.shell_runtime_enabled else ()
        self.maybe_enable_local_filesystem_runtime(
            working_directory,
            canonical_ptc=canonical_ptc,
            llm=llm,
        )
        if self.shell_runtime_enabled:
            self.shell_runtime.announce()
            if show_shell_notice and self.allow_shell_notice and not self.notice_emitted:
                self.notice_emitted = True
                with suppress(Exception):
                    notice = format_shell_notice(self.shell_access_modes, self.shell_runtime)
                    host_display = getattr(self._host, "display", None)
                    if host_display is not None and getattr(
                        host_display, "manages_terminal_viewport", False
                    ):
                        host_display.show_status_message(notice)
                    else:
                        console.console.print(notice)

    def current_shell_session_id(self) -> str | None:
        context = self._context
        if context is None:
            return None

        # ACP instances share a workspace SessionManager, whose current session
        # changes as other ACP sessions are initialized. The ACP context is
        # attached to this agent instance and therefore identifies the process
        # origin unambiguously.
        if context.acp is not None:
            return context.acp.session_id

        session_manager = context.session_manager
        if session_manager is None:
            return None
        session = session_manager.current_session
        return session.session_id if session is not None else None

    def is_primary_shell_tool(self, tool_name: str) -> bool:
        return bool(
            self.shell_runtime is not None
            and self.shell_runtime.tool is not None
            and tool_name == self.shell_runtime.tool.name
        )

    def owns_shell_tool(self, tool_name: str) -> bool:
        return self.shell_runtime is not None and self.shell_runtime.owns_tool(tool_name)

    def shell_tool_metadata(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not self.shell_runtime_enabled or self.shell_runtime is None:
            return None
        if self.shell_runtime.tool is not None and tool_name == self.shell_runtime.tool.name:
            return self.shell_runtime.metadata(tool_args)
        if self.shell_runtime.owns_tool(tool_name):
            return self.shell_runtime.process_tool_metadata(tool_name, tool_args)
        return None

    def server_label(self) -> str | None:
        """Return the display label for the local shell runtime."""
        shell_runtime = self.shell_runtime
        if not self.shell_runtime_enabled or not shell_runtime or not shell_runtime.tool:
            return None

        runtime_info = shell_runtime.runtime_info()
        return runtime_info.name or "shell"

    def tool_name_for_display(self) -> str | None:
        shell_runtime = self.shell_runtime
        if not self.shell_runtime_enabled or not shell_runtime or not shell_runtime.tool:
            return None
        return shell_runtime.tool.name

    def with_shell_label_first(self, server_names: list[str]) -> list[str]:
        shell_label = self.server_label()
        if not shell_label:
            return server_names
        return [shell_label, *(name for name in server_names if name != shell_label)]
