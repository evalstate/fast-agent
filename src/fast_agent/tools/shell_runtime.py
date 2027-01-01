import asyncio
import json
import math
import posixpath
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

from mcp_types import CallToolResult, Tool

from fast_agent import trace
from fast_agent.config import Settings, ShellSettings
from fast_agent.constants import (
    BACKGROUND_LAUNCH_SETTLE_SECONDS,
    DEFAULT_DURABLE_PROCESS_OUTPUT_RETENTION_BYTES,
    DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT,
    MAX_FOREGROUND_AUTO_AWAIT_SECONDS,
    MAX_MANAGED_SHELL_PROCESSES,
    MAX_TERMINAL_OUTPUT_BYTE_LIMIT,
    MIN_PROCESS_POLL_WAIT_SECONDS,
)
from fast_agent.core.exit_status import block_fast_exit
from fast_agent.event_progress import ProgressAction
from fast_agent.ptc.vocabulary import PTC_SHELL_FUNCTION
from fast_agent.tools.apply_patch_tool import APPLY_PATCH_INPUT_FIELD as FREEFORM_TOOL_INPUT_FIELD
from fast_agent.tools.durable_processes import DurableProcessSnapshot
from fast_agent.tools.execution_environment import (
    EnvironmentFilesystem,
    ShellEnvironment,
    ShellExecution,
    ShellExecutionRequest,
    ShellExecutionResult,
    execute_shell,
)
from fast_agent.tools.execution_environment import (
    ShellRuntimeInfo as ShellRuntimeInfo,
)
from fast_agent.tools.filesystem_tool_definitions import READ_TEXT_FILE_TOOL_NAME
from fast_agent.tools.invocation_context import is_programmatic_tool_call, model_output_byte_limit
from fast_agent.tools.local_shell_executor import LocalShellExecutor
from fast_agent.tools.output_paging import OutputPage, OutputPageBudgetError, read_output_page
from fast_agent.tools.process_resources import (
    ProcessResourceSnapshot,
    observe_resource_changes,
    sample_process_resources,
)
from fast_agent.tools.runtime_host import FileReadAccessProvider
from fast_agent.tools.shell_command import (
    ShellDetachmentKind as ShellDetachmentKind,
)
from fast_agent.tools.shell_command import (
    classify_shell_detachment as classify_shell_detachment,
)
from fast_agent.tools.shell_display import ShellDisplayController
from fast_agent.tools.shell_durable_bridge import DurableProcessBridge
from fast_agent.tools.shell_output import ShellOutputBuffer
from fast_agent.tools.shell_polling import (
    ProcessTerminationOutcome as ProcessTerminationOutcome,
)
from fast_agent.tools.shell_polling import (
    ProcessTerminationState as ProcessTerminationState,
)
from fast_agent.tools.shell_polling import (
    append_text_content,
    compute_poll_wait_step,
    effective_read_output_limit,
    finalize_poll_result,
    process_not_found_result,
    slice_retained_output,
    termination_tool_result,
    text_result,
)
from fast_agent.tools.shell_process import (
    ActiveProcessPoll,
    ForegroundAutoAwaitMetadata,
    ManagedShellProcess,
    ShellDisplayState,
    ShellRuntimeCallbacks,
    build_managed_process_result,
    process_result,
    process_result_metadata,
)
from fast_agent.tools.shell_process import (
    ManagedProcessSnapshot as ManagedProcessSnapshot,
)
from fast_agent.tools.shell_profiles import (
    ResolvedShellToolProfile,
    ShellToolProfile,
    resolve_shell_tool_profile,
)
from fast_agent.tools.shell_program_value import (
    ShellStreamCapture,
    StreamText,
    attach_process_program_value,
    attach_stop_program_value,
    pop_check_argument,
    programmatic_process_tool,
    programmatic_shell_tool,
    with_program_value,
)
from fast_agent.tools.shell_progress import ShellProgressReporter
from fast_agent.tools.shell_tool_definitions import (
    FREEFORM_SHELL_PRAGMA,
    PROCESS_OUTPUT_DEBOUNCE_SECONDS,
    MinimalProcessReadOutputArguments,
    PollProcessArguments,
    ShellExecuteArguments,
    build_execute_tool,
    build_freeform_shell_tool,
    build_grok_shell_tool,
    build_luna_exec_tool,
    build_minimal_bash_tool,
    build_minimal_process_tool,
    build_poll_process_tool,
    build_ptc_shell_tool,
    build_terminate_process_tool,
    parse_execute_arguments,
    parse_freeform_shell_input,
    parse_grok_shell_arguments,
    parse_luna_exec_arguments,
    parse_minimal_bash_arguments,
    parse_minimal_process_arguments,
    parse_poll_process_arguments,
    parse_terminate_process_arguments,
    set_poll_process_tool_default_wait_seconds,
)
from fast_agent.tools.tool_sources import SHELL_TOOL_SOURCE, set_tool_source
from fast_agent.ui.display_suppression import display_tools_enabled
from fast_agent.ui.progress_display import progress_display
from fast_agent.utils.path_display import format_relative_path
from fast_agent.utils.text import summarize_command
from fast_agent.utils.tool_names import (
    BASH_TOOL_NAME,
    EXECUTE_TOOL_NAME,
    GROK_SHELL_TOOL_NAME,
    LUNA_EXEC_TOOL_NAME,
    POLL_PROCESS_TOOL_NAME,
    PROCESS_TOOL_NAME,
    TERMINATE_PROCESS_TOOL_NAME,
)

_IO_DRAIN_TIMEOUT_SECONDS = 2.0
_DEFAULT_IDLE_YIELD_SECONDS = 10
_DEFAULT_FOREGROUND_YIELD_SECONDS = 30
_DEFAULT_MINIMAL_PROCESS_WAIT_SECONDS = 30
_PROCESS_OUTPUT_DEBOUNCE_SECONDS = PROCESS_OUTPUT_DEBOUNCE_SECONDS
_RESOURCE_OBSERVATION_TIMEOUT_SECONDS = 0.075

_PROCESS_ACTION_LABELS: dict[str, str] = {
    "list": "list",
    "stop": "terminate",
    "read_output": "read_output",
}


def _optional_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _optional_nonneg_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


@dataclass(slots=True)
class _ShellRuntimeExecution:
    execution: ShellExecution
    output_state: ShellOutputBuffer
    display_state: ShellDisplayState


@dataclass(frozen=True, slots=True)
class _ManagedProcessOperation:
    kind: Literal["list", "status", "wait", "stop", "read_output"]
    process_id: str | None
    wait_sec: int | None


class _ProcessListEntry(TypedDict):
    process_id: str
    status: str
    lifecycle: Literal["session", "persistent"]
    command: str
    working_directory: str
    elapsed_seconds: float
    total_output_bytes: int
    exit_code: int | None


class _ProcessListResult(TypedDict):
    processes: list[_ProcessListEntry]


type _ProcessToolAction = Literal["list", "read_output", "stop", "poll"]


def _trace_process_action(action: _ProcessToolAction | None, result: CallToolResult) -> None:
    """Only model-facing lifecycle calls, not internal polls for a checked command."""
    if action == "list":
        trace.canonical("task_list", task_type="process", include_completed=True)
        return
    metadata = process_result_metadata(result)
    if metadata is None or (task_id := metadata.get("process_id")) is None:
        return
    if action == "stop":
        trace.canonical("task_stop", task_id=task_id)
    elif action == "read_output":
        trace.canonical("task_status", task_id=task_id, wait=False)
    elif action == "poll" and (wait := metadata.get("poll_wait_sec")) is not None:
        trace.canonical("task_status", task_id=task_id, wait=wait > 0, wait_timeout_sec=wait)


def _coerce_output_byte_limit(output_byte_limit: int | None) -> int:
    if type(output_byte_limit) is not int or output_byte_limit <= 0:
        return DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT
    return min(output_byte_limit, MAX_TERMINAL_OUTPUT_BYTE_LIMIT)


def _process_lifecycle_tool(tool: Tool) -> Tool:
    return set_tool_source(programmatic_process_tool(tool), SHELL_TOOL_SOURCE)


class ShellRuntime:
    """Coordinator for model-facing shell execution and managed/durable process lifecycles."""

    def __init__(
        self,
        activation_reason: str | None,
        logger: Any,
        timeout_seconds: float = 90,
        warning_interval_seconds: int = 30,
        working_directory: Path | None = None,
        output_byte_limit: int | None = None,
        process_poll_default_wait_seconds: int = 0,
        config: Settings | None = None,
        agent_name: str | None = None,
        shell_environment: ShellEnvironment | None = None,
        idle_yield_seconds: float = _DEFAULT_IDLE_YIELD_SECONDS,
        foreground_yield_seconds: float = _DEFAULT_FOREGROUND_YIELD_SECONDS,
        minimal_shell_tool_name: str = BASH_TOOL_NAME,
        minimal_shell_tool_requires_description: bool = False,
        extended_guidance: bool = False,
        tool_profile: ShellToolProfile | None = None,
        model_tool_profile: ResolvedShellToolProfile | None = None,
        model_shell_tool_name: str | None = None,
        process_poll_max_wait_seconds: int | None = None,
        foreground_auto_await_max_seconds: float | None = None,
        durable_process_root: Path | None = None,
        session_id_provider: Callable[[], str | None] | None = None,
        host: FileReadAccessProvider | None = None,
        canonical_ptc: bool = False,
    ) -> None:
        self._working_directory = str(working_directory) if working_directory is not None else None
        self._session_working_directory: Path | None = None
        self._environment = shell_environment or LocalShellExecutor(
            logger=logger,
            timeout_seconds=timeout_seconds,
            warning_interval_seconds=warning_interval_seconds,
            working_directory=working_directory,
            config=config,
        )
        self._activation_reason = activation_reason
        self._logger = logger
        self._host = host
        self._progress = ShellProgressReporter(logger, agent_name)
        self._display_controller = ShellDisplayController(
            config=config,
            display_provider=lambda: getattr(self._host, "display", None),
        )
        self._timeout_seconds = timeout_seconds
        self._warning_interval_seconds = warning_interval_seconds
        self._output_byte_limit = DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT
        self.set_output_byte_limit(output_byte_limit)
        self.enabled: bool = activation_reason is not None
        self._tool: Tool | None = None
        self._agent_name = agent_name
        self._idle_yield_seconds = idle_yield_seconds
        self._foreground_yield_seconds = foreground_yield_seconds
        self._minimal_shell_tool_name = minimal_shell_tool_name
        self._minimal_shell_tool_requires_description = minimal_shell_tool_requires_description
        self._extended_guidance = extended_guidance
        self._managed_processes: dict[str, ManagedShellProcess] = {}
        self._waiting_process_ids: set[str] = set()
        self._next_process_id = 1
        self._processes_lock = asyncio.Lock()

        shell_config = config.shell_execution if config is not None else None
        defaults = shell_config or ShellSettings()
        self._prefer_local_shell = (
            shell_config.prefer_local_shell if shell_config is not None else False
        )
        self._max_process_poll_seconds = defaults.process_poll_max_wait_seconds
        self._foreground_auto_await_max_seconds = float(defaults.foreground_auto_await_max_seconds)
        configured_profile: ShellToolProfile = (
            tool_profile
            if tool_profile is not None
            else (shell_config.tool_profile if shell_config is not None else "auto")
        )
        self._retained_output_directory: Path | None = None
        self._retained_output_max_bytes = (
            shell_config.retained_output_max_bytes if shell_config is not None else 0
        )
        durable_output_max_bytes = (
            shell_config.durable_output_max_bytes
            if shell_config is not None
            else DEFAULT_DURABLE_PROCESS_OUTPUT_RETENTION_BYTES
        )
        self._retained_output_next_id = 1
        self._retained_output_via_process = False
        self._running_output_byte_limit = defaults.running_output_byte_limit
        retain_truncated_output = (
            shell_config.retain_truncated_output if shell_config is not None else False
        )
        retained_output_parent = (
            shell_config.retained_output_temp_directory if shell_config is not None else None
        )

        self._durable_bridge = DurableProcessBridge(
            durable_process_root=durable_process_root,
            local_executor_enabled=isinstance(self._environment, LocalShellExecutor),
            logger=logger,
            output_retention_byte_limit=durable_output_max_bytes,
            session_id_provider=session_id_provider,
        )

        if foreground_auto_await_max_seconds is not None:
            auto_await_max_seconds = float(foreground_auto_await_max_seconds)
            if (
                isinstance(foreground_auto_await_max_seconds, bool)
                or not math.isfinite(auto_await_max_seconds)
                or auto_await_max_seconds < 0
                or auto_await_max_seconds > MAX_FOREGROUND_AUTO_AWAIT_SECONDS
            ):
                raise ValueError(
                    "foreground_auto_await_max_seconds must be finite and between "
                    f"0 and {MAX_FOREGROUND_AUTO_AWAIT_SECONDS}"
                )
            self._foreground_auto_await_max_seconds = auto_await_max_seconds

        self._minimal_process_profile = False
        self._grok_shell_profile = False
        self._luna_exec_profile = False
        self._freeform_shell_profile = False
        self._luna_exec_tool_name = LUNA_EXEC_TOOL_NAME
        if process_poll_max_wait_seconds is not None:
            self._max_process_poll_seconds = process_poll_max_wait_seconds
        self._process_poll_default_wait_seconds = min(
            process_poll_default_wait_seconds,
            self._max_process_poll_seconds,
        )
        runtime_kind = self.runtime_info().kind
        self._resource_observations_enabled = runtime_kind == "local"
        self._poll_process_tool: Tool | None = None
        self._terminate_process_tool: Tool | None = None
        self.set_tool_profile(
            configured_profile,
            model_profile=model_tool_profile,
            model_shell_tool_name=model_shell_tool_name,
            canonical_ptc=canonical_ptc,
        )
        if retain_truncated_output and (
            runtime_kind == "local" or self._uses_unified_process_profile()
        ):
            if retained_output_parent is not None:
                retained_output_parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._retained_output_directory = Path(
                tempfile.mkdtemp(
                    prefix="fast-agent-output-",
                    dir=str(retained_output_parent) if retained_output_parent is not None else None,
                )
            )
            self._retained_output_directory.chmod(0o700)
            self._retained_output_via_process = runtime_kind != "local"

    @property
    def tool(self) -> Tool | None:
        return self._tool

    @property
    def tools(self) -> list[Tool]:
        """Return all model-facing shell and process lifecycle tools."""
        return [
            tool
            for tool in (
                self._tool,
                self._poll_process_tool,
                self._terminate_process_tool,
            )
            if tool is not None
        ]

    def _is_execute_tool(self, name: str) -> bool:
        """Return whether ``name`` is the command-running shell tool of the active profile."""
        if self._minimal_process_profile:
            return self._tool is not None and name.casefold() == self._tool.name.casefold()
        if self._grok_shell_profile:
            return name == GROK_SHELL_TOOL_NAME
        if self._luna_exec_profile:
            return name == self._luna_exec_tool_name
        return name == EXECUTE_TOOL_NAME

    def _parse_execute_tool_arguments(
        self, name: str, arguments: dict[str, Any] | None, *, programmatic: bool
    ) -> ShellExecuteArguments | None:
        """Parse arguments for the command-running tool; None for any other tool name."""
        if not self._is_execute_tool(name):
            return None
        if self._minimal_process_profile:
            return parse_minimal_bash_arguments(
                arguments,
                tool_name=self._minimal_shell_tool_name,
                require_description=self._minimal_shell_tool_requires_description,
            )
        if self._grok_shell_profile:
            return parse_grok_shell_arguments(arguments)
        if self._luna_exec_profile:
            # Sandbox code calls the freeform shell with the keyword arguments of its
            # programmatic contract rather than raw command text.
            if self._freeform_shell_profile and not programmatic:
                return parse_freeform_shell_input(arguments, tool_name=self._luna_exec_tool_name)
            return parse_luna_exec_arguments(arguments, tool_name=self._luna_exec_tool_name)
        return parse_execute_arguments(arguments)

    def owns_tool(self, name: str) -> bool:
        """Return whether this runtime owns a model-facing tool name."""
        return any(tool.name == name for tool in self.tools)

    def _build_minimal_profile_tools(self, *, shell_name: str) -> None:
        self._tool = set_tool_source(
            programmatic_shell_tool(
                build_minimal_bash_tool(
                    shell_name=shell_name,
                    tool_name=self._minimal_shell_tool_name,
                    require_description=self._minimal_shell_tool_requires_description,
                    extended_guidance=self._extended_guidance,
                )
            ),
            SHELL_TOOL_SOURCE,
        )
        self._poll_process_tool = _process_lifecycle_tool(
            build_minimal_process_tool(
                default_wait_seconds=self._minimal_process_wait_seconds(),
                max_wait_seconds=self._max_process_poll_seconds,
                shell_tool_name=self._minimal_shell_tool_name,
                extended_guidance=self._extended_guidance,
            ),
        )

    def set_tool_profile(
        self,
        profile: ShellToolProfile,
        *,
        model_profile: ResolvedShellToolProfile | None = None,
        model_shell_tool_name: str | None = None,
        canonical_ptc: bool = False,
    ) -> None:
        """Replace model-facing shell tools using config and model metadata.

        ``model_shell_tool_name`` is the catalog's explicit model-facing shell tool
        name. The luna_exec contract adopts it when present and otherwise keeps
        its historical ``exec`` name.
        """
        # ptc-vocab-v0: remove profile fallback after matched rollout (direct mode stays).
        if canonical_ptc:
            profile, model_shell_tool_name = "luna_exec", PTC_SHELL_FUNCTION
        resolved_profile = resolve_shell_tool_profile(profile, model_profile)
        self._luna_exec_tool_name = model_shell_tool_name or LUNA_EXEC_TOOL_NAME
        self._minimal_process_profile = resolved_profile == "minimal_process"
        self._grok_shell_profile = resolved_profile == "grok_shell"
        # The freeform shell is the luna_exec contract with raw-command (non-JSON) input.
        self._freeform_shell_profile = resolved_profile == "freeform_shell"
        self._luna_exec_profile = resolved_profile in {"luna_exec", "freeform_shell"}
        if not self.enabled:
            self._tool = None
            self._poll_process_tool = None
            self._terminate_process_tool = None
            return
        shell_name = self.runtime_info().name
        if self._grok_shell_profile or self._luna_exec_profile:
            if self._grok_shell_profile:
                shell_tool = programmatic_shell_tool(build_grok_shell_tool(shell_name=shell_name))
                shell_tool_name = GROK_SHELL_TOOL_NAME
            else:
                luna_exec_tool = (
                    build_ptc_shell_tool(shell_name=shell_name)
                    if canonical_ptc
                    else build_luna_exec_tool(
                        shell_name=shell_name, tool_name=self._luna_exec_tool_name
                    )
                )
                shell_tool = (
                    # Sandbox code calls the freeform shell through the luna_exec contract.
                    programmatic_shell_tool(
                        build_freeform_shell_tool(
                            shell_name=shell_name, tool_name=self._luna_exec_tool_name
                        ),
                        contract=luna_exec_tool,
                    )
                    if self._freeform_shell_profile
                    else programmatic_shell_tool(luna_exec_tool)
                )
                shell_tool_name = self._luna_exec_tool_name
            self._tool = set_tool_source(shell_tool, SHELL_TOOL_SOURCE)
            self._poll_process_tool = _process_lifecycle_tool(
                build_minimal_process_tool(
                    default_wait_seconds=self._minimal_process_wait_seconds(),
                    max_wait_seconds=self._max_process_poll_seconds,
                    shell_tool_name=shell_tool_name,
                    extended_guidance=False,
                ),
            )
            if canonical_ptc:
                set_poll_process_tool_default_wait_seconds(
                    self._poll_process_tool,
                    default_wait_seconds=self._minimal_process_wait_seconds(),
                )
            self._terminate_process_tool = None
        elif self._minimal_process_profile:
            self._build_minimal_profile_tools(shell_name=shell_name)
            self._terminate_process_tool = None
        else:
            self._tool = set_tool_source(
                programmatic_shell_tool(build_execute_tool(shell_name=shell_name)),
                SHELL_TOOL_SOURCE,
            )
            self._poll_process_tool = _process_lifecycle_tool(
                build_poll_process_tool(
                    default_wait_seconds=self._process_poll_default_wait_seconds,
                    max_wait_seconds=self._max_process_poll_seconds,
                ),
            )
            self._terminate_process_tool = _process_lifecycle_tool(
                build_terminate_process_tool(),
            )

    def _active_managed_process_count(self) -> int:
        return sum(not process.task.done() for process in self._managed_processes.values())

    @property
    def active_process_count(self) -> int:
        """Return the number of managed processes that are currently alive."""
        return self._active_managed_process_count() + self._durable_bridge.active_attached_count()

    def set_extended_guidance(self, enabled: bool) -> None:
        """Refresh model-facing minimal tools when model guidance policy changes."""
        self.set_minimal_shell_tool_contract(
            tool_name=self._minimal_shell_tool_name,
            require_description=self._minimal_shell_tool_requires_description,
            extended_guidance=enabled,
        )

    def set_minimal_shell_tool_contract(
        self,
        *,
        tool_name: str,
        require_description: bool,
        extended_guidance: bool,
    ) -> None:
        """Refresh the catalog-driven model-facing minimal shell contract."""
        if (
            self._minimal_shell_tool_name == tool_name
            and self._minimal_shell_tool_requires_description == require_description
            and self._extended_guidance == extended_guidance
        ):
            return
        self._minimal_shell_tool_name = tool_name
        self._minimal_shell_tool_requires_description = require_description
        self._extended_guidance = extended_guidance
        if not self.enabled or not self._minimal_process_profile:
            return
        self._build_minimal_profile_tools(shell_name=self.runtime_info().name)

    async def process_snapshots(
        self, *, active_background_only: bool = False
    ) -> tuple[ManagedProcessSnapshot, ...]:
        """Read retained state without waiting for processes or consuming their output."""
        attached_durable_ids = self._durable_bridge.attached_process_ids(
            active_only=active_background_only
        )
        attached = await self._durable_bridge.snapshots_for_ids(attached_durable_ids)
        # The in-memory registry is owned by this event loop. Sample it without yielding
        # or taking the launch lock, which can be held across durable process startup.
        now = time.monotonic()
        local = tuple(
            self._process_snapshot(process, now=now)
            for process in self._managed_processes.values()
            if not active_background_only or process.run_mode == "background"
        )
        snapshots = (*local, *attached)
        if active_background_only:
            return tuple(s for s in snapshots if s.status == "running")
        return snapshots

    async def discover_durable_processes(
        self, *, active_only: bool = False
    ) -> tuple[DurableProcessSnapshot, ...]:
        """Return durable local processes, optionally excluding completed records."""
        return await self._durable_bridge.discover(active_only=active_only)

    async def attach_durable_process(
        self,
        process_id: str,
        *,
        session_id: str | None = None,
    ) -> DurableProcessSnapshot:
        """Adopt durable process observation and management in this runtime."""
        return await self._durable_bridge.attach(
            process_id,
            lock=self._processes_lock,
            session_id=session_id,
        )

    @property
    def durable_process_root(self) -> Path | None:
        """Return the active durable process root, when supported."""
        return self._durable_bridge.root

    @staticmethod
    def _process_snapshot(
        process: ManagedShellProcess,
        *,
        now: float,
    ) -> ManagedProcessSnapshot:
        exit_code: int | None = None
        if not process.task.done():
            status = "running"
        elif process.task.cancelled():
            status = "terminated" if process.terminated else "cancelled"
        elif process.task.exception() is not None:
            status = "failed"
        else:
            exit_code = process.task.result().result.exit_code
            status = "completed" if exit_code == 0 else "failed"
        if process.task.done() and process.completed_at is None:
            process.completed_at = now
        elapsed_at = process.completed_at if process.completed_at is not None else now
        return ManagedProcessSnapshot(
            process_id=process.process_id,
            command=process.command,
            working_directory=process.working_directory,
            status=status,
            elapsed_seconds=max(elapsed_at - process.started_at, 0),
            os_process_id=process.callbacks.os_process_id,
            total_output_bytes=process.output_state.lifetime_output_bytes,
            exit_code=exit_code,
            lifecycle=process.lifecycle,
            output_spool_path=process.request.output_spool_path,
        )

    @property
    def prefer_local_shell(self) -> bool:
        """Whether ACP mode should keep this local shell runtime instead of client terminal."""
        return self._prefer_local_shell

    @property
    def output_byte_limit(self) -> int:
        """Return the current byte limit used to retain command output."""
        return self._output_byte_limit

    @property
    def timeout_seconds(self) -> float:
        """Return the idle/no-output timeout used for shell execution."""
        return self._timeout_seconds

    def set_output_byte_limit(self, output_byte_limit: int | None) -> None:
        """Set output retention byte limit, honoring global defaults and hard cap."""
        self._output_byte_limit = _coerce_output_byte_limit(output_byte_limit)

    def announce(self) -> None:
        """Inform the user why the local shell tool is active."""
        if not self.enabled or not self._activation_reason:
            return
        self._logger.info(f"Shell execute tool enabled {self._activation_reason}.")

    def working_directory(self) -> Path:
        """Return the working directory used for shell execution."""
        return Path(self._working_directory or self._environment.cwd)

    def command_working_directory(self) -> str:
        """The absolute directory a command runs in when it names none, local or remote."""
        return self._resolve_managed_working_directory(None)

    def set_working_directory(self, working_directory: Path | None) -> None:
        """Set the working directory used for shell execution."""
        self._working_directory = str(working_directory) if working_directory is not None else None

    def bind_session_working_directory(self, cwd: Path) -> None:
        """Set the ACP base for local shell cwd values without rewriting commands."""
        self._session_working_directory = cwd
        if isinstance(self._environment, LocalShellExecutor):
            self._environment.bind_session_working_directory(cwd)

    def permission_arguments(
        self, name: str, arguments: dict[str, Any] | None, tool_use_id: str | None
    ) -> dict[str, Any] | None:
        """Show the resolved cwd for command approval, including tools with no cwd parameter."""
        if self._session_working_directory is None or not self._is_execute_tool(name):
            return arguments
        programmatic = is_programmatic_tool_call(tool_use_id)
        try:
            payload = pop_check_argument(arguments)[0] if programmatic else arguments
            parsed = self._parse_execute_tool_arguments(name, payload, programmatic=programmatic)
        except ValueError:
            return arguments
        if parsed is None:
            return arguments
        return {**(arguments or {}), "cwd": self._resolve_managed_working_directory(parsed.cwd)}

    def _direct_working_directory(self, cwd: str | Path | None) -> str | Path | None:
        if self._session_working_directory is not None:
            return self._resolve_managed_working_directory(str(cwd) if cwd is not None else None)
        return cwd if cwd is not None else self._working_directory

    def runtime_info(self) -> ShellRuntimeInfo:
        """Best-effort detection of the shell runtime used for execution.

        Prefers modern shells like pwsh (PowerShell 7+) and bash.
        """
        info = self._environment.runtime_info()
        if info.environment_name is not None:
            return info

        from fast_agent.tools.environment_registry import environment_name

        name = environment_name(self._environment)
        if name is None:
            return info
        return ShellRuntimeInfo(
            name=info.name,
            path=info.path,
            kind=info.kind,
            provider=info.provider,
            environment_name=name,
        )

    def metadata(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Build metadata for display when the shell tool is invoked."""
        info = self.runtime_info()
        try:
            tool_arguments, _ = pop_check_argument(arguments)
            parsed = (
                parse_minimal_bash_arguments(tool_arguments)
                if self._minimal_process_profile
                else self._parse_execute_tool_arguments(
                    self._tool.name if self._tool is not None else EXECUTE_TOOL_NAME,
                    tool_arguments,
                    # Sandbox code calls even the freeform shell with keyword arguments.
                    programmatic=FREEFORM_TOOL_INPUT_FIELD not in arguments,
                )
            )
        except ValueError:
            parsed = None
        command = parsed.command if parsed is not None else arguments.get("command")
        working_dir = Path(
            self._resolve_managed_working_directory(parsed.cwd if parsed is not None else None)
        )
        idle_yield_seconds = (
            parsed.yield_after_idle_sec
            if parsed is not None and parsed.yield_after_idle_sec is not None
            else self._idle_yield_seconds
        )
        output_byte_limit = (
            parsed.output_byte_limit
            if parsed is not None and parsed.output_byte_limit is not None
            else self._output_byte_limit
        )

        return {
            "variant": "shell",
            "command": command,
            "shell_name": info.name,
            "shell_path": info.path,
            "shell_kind": info.kind,
            "shell_provider": info.provider,
            "working_dir": str(working_dir),
            "working_dir_display": format_relative_path(working_dir),
            "idle_yield_seconds": idle_yield_seconds,
            "foreground_yield_seconds": self._foreground_yield_seconds,
            "foreground_auto_await_max_seconds": self._foreground_auto_await_max_seconds,
            "background": parsed.background if parsed is not None else False,
            "lifecycle": parsed.lifecycle if parsed is not None else "session",
            "timeout_seconds": parsed.hard_timeout_seconds if parsed is not None else None,
            "output_byte_limit": output_byte_limit,
            "streams_output": True,
            "returns_exit_code": True,
        }

    def process_tool_metadata(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Build compact display metadata for process lifecycle tools."""
        operation = self._managed_process_operation(tool_name, arguments)
        metadata: dict[str, Any] = {
            "variant": "shell_process",
            "action": _PROCESS_ACTION_LABELS.get(operation.kind, "poll"),
            "process_id": operation.process_id,
            "wait_sec": operation.wait_sec,
        }
        process_id = operation.process_id
        process = self._managed_processes.get(process_id) if isinstance(process_id, str) else None
        if process is None:
            if isinstance(process_id, str):
                durable_metadata = self._durable_bridge.tool_metadata(process_id)
                if durable_metadata is not None:
                    metadata.update(durable_metadata)
            return metadata

        now = time.monotonic()
        snapshot = self._process_snapshot(process, now=now)
        metadata.update(
            {
                "command": snapshot.command,
                "command_summary": summarize_command(snapshot.command),
                "elapsed_seconds": snapshot.elapsed_seconds,
                "os_process_id": snapshot.os_process_id,
                "total_output_bytes": snapshot.total_output_bytes,
                "stdout_bytes": process.output_state.lifetime_stdout_bytes,
                "stderr_bytes": process.output_state.lifetime_stderr_bytes,
                "process_status": snapshot.status,
                "seconds_since_last_output": max(now - process.callbacks.last_output_time, 0.0),
                "has_observed_output": process.output_state.had_stream_output,
            }
        )
        if process.callbacks.last_stdout_time is not None:
            metadata["seconds_since_last_stdout"] = max(
                now - process.callbacks.last_stdout_time,
                0.0,
            )
        if process.callbacks.last_stderr_time is not None:
            metadata["seconds_since_last_stderr"] = max(
                now - process.callbacks.last_stderr_time,
                0.0,
            )
        return metadata

    def _resolve_minimal_process_wait_sec(self, action: str, wait_sec: int | None) -> int | None:
        if action in {"stop", "read_output"}:
            return None
        if action == "status":
            return 0
        return wait_sec if wait_sec is not None else self._minimal_process_wait_seconds()

    def _managed_process_operation(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> _ManagedProcessOperation:
        if tool_name.casefold() == PROCESS_TOOL_NAME and self._uses_unified_process_profile():
            try:
                parsed = parse_minimal_process_arguments(
                    arguments,
                    min_wait_seconds=MIN_PROCESS_POLL_WAIT_SECONDS,
                    max_wait_seconds=self._max_process_poll_seconds,
                )
            except ValueError:
                return _ManagedProcessOperation(kind="status", process_id=None, wait_sec=0)
            if parsed.action == "list":
                return _ManagedProcessOperation(kind="list", process_id=None, wait_sec=None)
            if isinstance(parsed, MinimalProcessReadOutputArguments):
                return _ManagedProcessOperation(
                    kind="read_output",
                    process_id=parsed.process_id,
                    wait_sec=None,
                )
            return _ManagedProcessOperation(
                kind=parsed.action,
                process_id=parsed.process_id,
                wait_sec=self._resolve_minimal_process_wait_sec(parsed.action, parsed.wait_sec),
            )

        process_id = arguments.get("process_id")
        return _ManagedProcessOperation(
            kind="stop" if tool_name == TERMINATE_PROCESS_TOOL_NAME else "wait",
            process_id=process_id if isinstance(process_id, str) else None,
            wait_sec=(
                None
                if tool_name == TERMINATE_PROCESS_TOOL_NAME
                else arguments.get("wait_sec", self._process_poll_default_wait_seconds)
            ),
        )

    async def list_processes(self, *, program_value: bool = False) -> CallToolResult:
        """Return retained managed-process handles in creation order.

        ``program_value`` also attaches the process list for sandbox code.
        """
        snapshots = await self.process_snapshots()
        if not snapshots:
            result = text_result("No managed processes.", is_error=False)
            return with_program_value(result, []) if program_value else result

        payload: _ProcessListResult = {
            "processes": [
                {
                    "process_id": snapshot.process_id,
                    "status": snapshot.status,
                    "lifecycle": snapshot.lifecycle,
                    "command": snapshot.command,
                    "working_directory": snapshot.working_directory,
                    "elapsed_seconds": round(snapshot.elapsed_seconds, 3),
                    "total_output_bytes": snapshot.total_output_bytes,
                    "exit_code": snapshot.exit_code,
                }
                for snapshot in snapshots
            ]
        }
        result = text_result(json.dumps(payload, indent=2), is_error=False)
        return with_program_value(result, payload["processes"]) if program_value else result

    async def read_process_output(
        self,
        parsed: MinimalProcessReadOutputArguments,
        *,
        model_byte_limit: int | None = None,
    ) -> CallToolResult:
        """Read bounded retained output owned by one managed process."""
        process = await self._get_managed_process(parsed.process_id)
        if process is None:
            if self._durable_bridge.is_attached(parsed.process_id):
                return await self._durable_bridge.read_output(
                    parsed,
                    default_output_byte_limit=self._output_byte_limit,
                    model_byte_limit=model_byte_limit,
                )
            return process_not_found_result(parsed.process_id)

        retained_path = process.output_state.retained_output_path
        if retained_path is None or not retained_path.is_file():
            return process_result(
                (
                    f"process_id: {parsed.process_id}\n"
                    "retained_output: unavailable\n"
                    "No retained full output exists for this process. Retention begins "
                    "only after model-facing output is truncated; use status or wait "
                    "for current unread output."
                ),
                is_error=True,
                metadata={
                    "process_id": parsed.process_id,
                    "process_status": self._process_snapshot(process, now=time.monotonic()).status,
                    "retained_output_bytes": 0,
                    "retained_output_complete": True,
                },
            )

        snapshot = self._process_snapshot(process, now=time.monotonic())
        limit = effective_read_output_limit(
            parsed.limit, default_output_byte_limit=self._output_byte_limit
        )

        retained_complete = process.output_state.retained_output_complete

        def payload(page: OutputPage) -> dict[str, object]:
            return {
                "process_id": parsed.process_id,
                "process_status": snapshot.status,
                "retained_output_bytes": page.total_bytes,
                "retained_output_complete": retained_complete,
                "offset": page.offset,
                "returned_bytes": page.returned_bytes,
                "next_offset": page.next_offset,
                "has_more": not page.at_end,
                "query": parsed.query,
                "match_count": page.match_count,
                "content": page.text,
            }

        try:
            if model_byte_limit is not None:
                page, rendered = await asyncio.to_thread(
                    read_output_page,
                    retained_path,
                    offset=parsed.offset,
                    limit=limit,
                    query=parsed.query,
                    model_byte_limit=model_byte_limit,
                    payload=payload,
                )
            else:
                retained_blob = retained_path.read_bytes()
                output_slice = slice_retained_output(
                    retained_blob, offset=parsed.offset, limit=limit, query=parsed.query
                )
                page = OutputPage(
                    offset=output_slice.offset,
                    next_offset=output_slice.next_offset,
                    returned_bytes=output_slice.returned_bytes,
                    total_bytes=len(retained_blob),
                    text=output_slice.content,
                    at_end=not output_slice.has_more,
                    match_count=output_slice.match_count,
                )
                rendered = json.dumps(payload(page), indent=2)
        except OutputPageBudgetError as exc:
            return text_result(f"Error: {exc}", is_error=True)
        except OSError as exc:
            return text_result(
                f"Error: retained output for process {parsed.process_id!r} could not be read: "
                f"{exc.__class__.__name__}",
                is_error=True,
            )

        return process_result(
            rendered,
            is_error=False,
            metadata={
                "process_id": parsed.process_id,
                "process_status": snapshot.status,
                "retained_output_bytes": page.total_bytes,
                "retained_output_complete": retained_complete,
                "output_read_offset": page.offset,
                "output_read_bytes": page.returned_bytes,
                "output_read_has_more": not page.at_end,
                **(
                    {
                        "output_query": parsed.query,
                        "output_match_count": page.match_count or 0,
                    }
                    if parsed.query
                    else {}
                ),
            },
        )

    def _invalid_execute_result(self, message: str) -> CallToolResult:
        return text_result(message, is_error=True)

    def _minimal_process_wait_seconds(self) -> int:
        configured_wait = (
            self._process_poll_default_wait_seconds
            if self._process_poll_default_wait_seconds > 0
            else _DEFAULT_MINIMAL_PROCESS_WAIT_SECONDS
        )
        return min(
            max(configured_wait, MIN_PROCESS_POLL_WAIT_SECONDS),
            self._max_process_poll_seconds,
        )

    def _uses_unified_process_profile(self) -> bool:
        return self._minimal_process_profile or self._grok_shell_profile or self._luna_exec_profile

    def _text_file_reader(self) -> str:
        return (
            self._host.file_read_access.reader
            if self._host is not None
            else READ_TEXT_FILE_TOOL_NAME
        )

    def set_max_process_poll_seconds(self, value: int) -> None:
        """Set the effective wait ceiling; set_tool_profile rebuilds the tool schemas."""
        self._max_process_poll_seconds = value
        self._process_poll_default_wait_seconds = min(
            self._process_poll_default_wait_seconds,
            self._max_process_poll_seconds,
        )

    def set_process_poll_default_wait_seconds(self, value: int) -> None:
        """Update the model-specific default used when wait_sec is omitted."""
        default_wait = value if type(value) is int and value >= 0 else 0
        self._process_poll_default_wait_seconds = min(
            default_wait,
            self._max_process_poll_seconds,
        )
        if self._poll_process_tool is not None:
            set_poll_process_tool_default_wait_seconds(
                self._poll_process_tool,
                default_wait_seconds=(
                    self._minimal_process_wait_seconds()
                    if self._uses_unified_process_profile()
                    else self._process_poll_default_wait_seconds
                ),
            )

    def _record_stream_output(
        self,
        text: str,
        *,
        style: str | None,
        output_state: ShellOutputBuffer,
        display_state: ShellDisplayState,
        is_stderr: bool,
        count_bytes: bool = True,
    ) -> None:
        self._display_controller.record_stream_output(
            text,
            style=style,
            output_state=output_state,
            display_state=display_state,
            is_stderr=is_stderr,
            count_bytes=count_bytes,
        )

    async def _emit_watchdog_progress(self, elapsed: float) -> None:
        await self._display_controller.emit_watchdog_progress(elapsed)

    def _print_timeout_notice(
        self,
        display_state: ShellDisplayState,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        self._display_controller.print_timeout_notice(
            display_state,
            timeout_seconds=timeout_seconds,
        )

    def _build_output_buffer(
        self,
        *,
        requested_byte_limit: int | None,
        streams: ShellStreamCapture | None = None,
        capture_streams_by_default: bool = False,
    ) -> ShellOutputBuffer:
        effective_byte_limit = (
            self._output_byte_limit if requested_byte_limit is None else requested_byte_limit
        )
        resolved_streams = (
            streams or ShellStreamCapture(limit=effective_byte_limit)
            if capture_streams_by_default
            else streams
        )
        return ShellOutputBuffer(
            output_byte_limit=effective_byte_limit,
            output_byte_limit_requested=requested_byte_limit is not None,
            retained_output_path=self._next_retained_output_path(),
            retained_output_max_bytes=self._retained_output_max_bytes,
            retained_output_via_process=self._retained_output_via_process,
            extended_guidance=self._extended_guidance,
            text_file_reader=self._text_file_reader(),
            streams=resolved_streams,
        )

    async def _execute_shell_command(
        self,
        command: str,
        *,
        cwd: str | Path | None,
        env: Mapping[str, str] | None,
        timeout: float | None,
        output_byte_limit: int | None,
        defer_display_to_tool_result: bool,
        display_line_limit: int | None,
        respect_tool_display: bool = True,
    ) -> _ShellRuntimeExecution:
        output_state = self._build_output_buffer(requested_byte_limit=output_byte_limit)
        display_state = self._display_controller.build_state(
            defer_display_to_tool_result=defer_display_to_tool_result,
            display_line_limit=display_line_limit,
            respect_tool_display=respect_tool_display,
        )
        execution = await self._environment.execute(
            ShellExecutionRequest(
                command=command,
                cwd=(
                    str(directory)
                    if (directory := self._direct_working_directory(cwd)) is not None
                    else None
                ),
                env=env,
                timeout=self._timeout_seconds if timeout is None else timeout,
            ),
            callbacks=ShellRuntimeCallbacks(
                runtime=self,
                progress=self._progress,
                output_state=output_state,
                display_state=display_state,
            ),
        )
        return _ShellRuntimeExecution(
            execution=execution,
            output_state=output_state,
            display_state=display_state,
        )

    async def _start_managed_process(
        self,
        parsed: ShellExecuteArguments,
        *,
        defer_display_to_tool_result: bool,
        streams: ShellStreamCapture | None = None,
    ) -> ManagedShellProcess:
        """Start a managed process.

        ``streams`` captures stdout/stderr for sandbox code that launched the command. Other
        processes keep a capture bounded like model-facing output, so sandbox code polling them
        later still receives separate streams.
        """
        output_state = self._build_output_buffer(
            requested_byte_limit=parsed.output_byte_limit,
            streams=streams,
            capture_streams_by_default=True,
        )
        display_state = self._display_controller.build_state(
            defer_display_to_tool_result=defer_display_to_tool_result,
            display_line_limit=self._display_controller.output_display_lines,
        )
        callbacks = ShellRuntimeCallbacks(
            runtime=self,
            progress=self._progress,
            output_state=output_state,
            display_state=display_state,
        )
        working_directory = self._resolve_managed_working_directory(parsed.cwd)

        async with self._processes_lock:
            completed_ids = [
                process_id
                for process_id, process in self._managed_processes.items()
                if process.task.done()
            ]
            while len(self._managed_processes) >= MAX_MANAGED_SHELL_PROCESSES and completed_ids:
                self._managed_processes.pop(completed_ids.pop(0))
            active_managed_processes = self._active_managed_process_count()
            active_durable_processes = await asyncio.to_thread(
                self._durable_bridge.active_stored_count
            )
            if active_managed_processes + active_durable_processes >= MAX_MANAGED_SHELL_PROCESSES:
                raise RuntimeError(
                    f"at most {MAX_MANAGED_SHELL_PROCESSES} managed shell processes may run at once"
                )

            process_id = f"process-{self._next_process_id}"
            self._next_process_id += 1
            request = ShellExecutionRequest(
                command=parsed.command,
                cwd=working_directory,
                env=None,
                timeout=None,
                terminate_after_idle=False,
                retain_output=False,
                terminate_on_cancel=parsed.lifecycle == "session",
                detach=parsed.lifecycle == "persistent",
            )
            task = asyncio.create_task(
                self._environment.execute(request, callbacks=callbacks),
                name=f"fast-agent-{process_id}",
            )
            process = ManagedShellProcess(
                process_id=process_id,
                command=parsed.command,
                working_directory=working_directory,
                started_at=time.monotonic(),
                task=task,
                request=request,
                lifecycle=parsed.lifecycle,
                run_mode="background" if parsed.background else "foreground",
                intentional_persistent_background=(
                    parsed.background and parsed.lifecycle == "persistent"
                ),
                callbacks=callbacks,
                output_state=output_state,
                display_state=display_state,
            )
            # Setup and capacity checks must not consume the process's initial idle window.
            callbacks.last_output_time = process.started_at
            callbacks.process = process
            task.add_done_callback(
                lambda completed_task: self._record_managed_process_completion(
                    process,
                    completed_task,
                )
            )
            self._managed_processes[process_id] = process
            return process

    @staticmethod
    def _record_managed_process_completion(
        process: ManagedShellProcess,
        completed_task: asyncio.Task[ShellExecution],
    ) -> None:
        del completed_task
        if process.completed_at is None:
            process.completed_at = time.monotonic()

    def _resolve_managed_working_directory(self, requested_cwd: str | None) -> str:
        base_cwd = self._working_directory or self._environment.cwd
        runtime_info = self.runtime_info()
        if runtime_info.kind == "local":
            if self._session_working_directory is not None:
                base_path = self._session_working_directory
                if requested_cwd is None and self._working_directory is not None:
                    base_path /= Path(self._working_directory)
            else:
                base_path = Path(base_cwd)
            if not base_path.is_absolute():
                # Relative to the process, as the local executor resolved it: the executor's
                # cwd is already this directory, so joining onto it would double it.
                base_path = Path.cwd() / base_path
            if requested_cwd is None:
                candidate = str(base_path)
            else:
                requested_path = Path(requested_cwd)
                candidate = str(
                    requested_path if requested_path.is_absolute() else base_path / requested_path
                )
        else:
            resolved_base = (
                base_cwd
                if posixpath.isabs(base_cwd)
                else posixpath.join(self._environment.cwd, base_cwd)
            )
            if requested_cwd is None:
                candidate = resolved_base
            else:
                candidate = (
                    requested_cwd
                    if posixpath.isabs(requested_cwd)
                    else posixpath.join(resolved_base, requested_cwd)
                )

        if isinstance(self._environment, EnvironmentFilesystem):
            return str(self._environment.resolve_path(candidate))
        resolver = getattr(self._environment, "resolve_path", None)
        if callable(resolver):
            return str(resolver(candidate))
        if runtime_info.kind == "local":
            return str(Path(candidate).resolve())
        return posixpath.normpath(candidate)

    def _next_retained_output_path(self) -> Path | None:
        if self._retained_output_directory is None:
            return None
        path = self._retained_output_directory / f"output-{self._retained_output_next_id}.log"
        self._retained_output_next_id += 1
        return path

    async def _get_managed_process(self, process_id: str) -> ManagedShellProcess | None:
        async with self._processes_lock:
            return self._managed_processes.get(process_id)

    async def _sample_managed_process_resources(
        self,
        process: ManagedShellProcess,
    ) -> ProcessResourceSnapshot | None:
        if not self._resource_observations_enabled:
            return None
        pid = process.callbacks.os_process_id if not process.task.done() else None
        try:
            async with asyncio.timeout(_RESOURCE_OBSERVATION_TIMEOUT_SECONDS):
                return await sample_process_resources(process.working_directory, pid)
        except Exception:
            return None

    async def _capture_process_resource_baseline(
        self,
        process: ManagedShellProcess,
    ) -> None:
        snapshot = await self._sample_managed_process_resources(process)
        if snapshot is not None:
            observe_resource_changes(process.resource_observations, snapshot)

    async def _wait_for_initial_process_result(
        self,
        process: ManagedShellProcess,
        *,
        idle_yield_seconds: float,
    ) -> Literal["idle", "foreground"] | None:
        if process.task.done():
            return None
        foreground_deadline = process.started_at + self._foreground_yield_seconds

        while not process.task.done():
            now = time.monotonic()
            idle_deadline = process.callbacks.last_output_time + idle_yield_seconds
            deadline = min(idle_deadline, foreground_deadline)
            if now >= deadline:
                return "idle" if idle_deadline <= foreground_deadline else "foreground"

            process.callbacks.activity_event.clear()
            if process.task.done():
                return None
            activity_task = asyncio.create_task(process.callbacks.activity_event.wait())
            try:
                done, _ = await asyncio.wait(
                    (process.task, activity_task),
                    timeout=max(deadline - time.monotonic(), 0),
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                if not activity_task.done():
                    activity_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await activity_task
            if process.task in done:
                return None

        return None

    async def _auto_await_foreground_process(
        self,
        process: ManagedShellProcess,
        *,
        initial_yield_reason: Literal["idle", "foreground"],
    ) -> ForegroundAutoAwaitMetadata:
        """Continue one foreground invocation without creating a model action."""
        auto_await_started_at = time.monotonic()
        initial_yield_elapsed_seconds = max(auto_await_started_at - process.started_at, 0.0)
        deadline_at = process.started_at + self._foreground_auto_await_max_seconds
        remaining_seconds = max(deadline_at - auto_await_started_at, 0.0)
        if self._foreground_auto_await_max_seconds > 0:
            await asyncio.wait(
                (process.task,),
                timeout=remaining_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finished_at = time.monotonic()
        outcome: Literal[
            "process_finished",
            "cap_reached",
            "terminated",
            "cancelled",
            "disabled",
        ]
        if self._foreground_auto_await_max_seconds <= 0:
            outcome = "disabled"
        elif process.task.cancelled():
            outcome = "terminated" if process.terminated else "cancelled"
        elif process.task.done():
            outcome = "process_finished"
        else:
            outcome = "cap_reached"
        metadata = ForegroundAutoAwaitMetadata(
            initial_yield_reason=initial_yield_reason,
            max_total_seconds=self._foreground_auto_await_max_seconds,
            initial_yield_elapsed_seconds=initial_yield_elapsed_seconds,
            awaited_seconds=(
                0.0 if outcome == "disabled" else max(finished_at - auto_await_started_at, 0.0)
            ),
            total_elapsed_seconds=max(finished_at - process.started_at, 0.0),
            outcome=outcome,
        )
        process.foreground_auto_await = metadata
        return metadata

    @staticmethod
    async def _terminate_managed_process_task(process: ManagedShellProcess) -> None:
        """Request process-group termination and wait for the environment contract."""
        if process.task.done():
            return
        process.terminated = True
        process.request.terminate_on_cancel = True
        process.task.cancel()
        await asyncio.gather(process.task, return_exceptions=True)

    def _record_buffered_process_result(self, process: ManagedShellProcess) -> None:
        if process.buffered_result_recorded or not process.task.done():
            return
        process.buffered_result_recorded = True
        if process.task.cancelled() or process.task.exception() is not None:
            return
        execution = process.task.result()
        if process.output_state.had_stream_output:
            return
        recorded_at = time.monotonic()
        recorded_stdout, recorded_stderr = self._display_controller.record_buffered_streams(
            stdout=execution.result.stdout,
            stderr=execution.result.stderr,
            output_state=process.output_state,
            display_state=process.display_state,
        )
        if recorded_stdout:
            process.callbacks.last_stdout_time = recorded_at
        if recorded_stderr:
            process.callbacks.last_stderr_time = recorded_at
        if recorded_stdout or recorded_stderr:
            process.callbacks.last_output_time = recorded_at

    def _managed_process_result(
        self,
        process: ManagedShellProcess,
        *,
        yielded_reason: str | None = None,
        output_preview_limit: int | None = None,
        model_byte_limit: int | None = None,
    ) -> CallToolResult:
        self._record_buffered_process_result(process)
        result = build_managed_process_result(
            process,
            yielded_reason=yielded_reason,
            minimal_process_profile=self._minimal_process_profile,
            aligned_shell_tool_name=(
                self._luna_exec_tool_name
                if self._luna_exec_profile
                else GROK_SHELL_TOOL_NAME
                if self._grok_shell_profile
                else None
            ),
            io_drain_timeout_seconds=_IO_DRAIN_TIMEOUT_SECONDS,
            output_preview_limit=output_preview_limit,
            running_output_byte_limit=self._running_output_byte_limit,
            model_byte_limit=model_byte_limit,
            background_option_hint=(
                f'a first line `{FREEFORM_SHELL_PRAGMA} {{"background": true}}`'
                if self._freeform_shell_profile
                else None
            ),
        )
        metadata = process_result_metadata(result)
        if metadata is not None and process.foreground_auto_await is not None:
            metadata["foreground_auto_await"] = process.foreground_auto_await
        return result

    async def poll_process(
        self,
        arguments: dict[str, Any] | None = None,
        *,
        progress_tool_use_id: str | None = None,
        output_preview_limit: int | None = None,
    ) -> CallToolResult:
        """Return incremental output and status for a managed process."""
        poll_started_at = time.monotonic()
        try:
            parsed = parse_poll_process_arguments(
                arguments,
                default_wait_seconds=self._process_poll_default_wait_seconds,
                max_wait_seconds=self._max_process_poll_seconds,
            )
        except ValueError as exc:
            return text_result(str(exc), is_error=True)

        if parsed.wait_sec == 0:
            return await self._poll_parsed_process(
                parsed,
                poll_started_at=poll_started_at,
                progress_tool_use_id=progress_tool_use_id,
                output_preview_limit=output_preview_limit,
            )
        # Polls on one process serialize, so parallel waits would queue end to end and
        # split the output between them. Let the first wait run; the rest return at once.
        if parsed.process_id in self._waiting_process_ids:
            return text_result(
                f"Skipped: another wait on {parsed.process_id} is already in progress. "
                "Parallel waits do not extend the wait; use that call's result, then "
                "wait again if needed.",
                is_error=False,
            )
        self._waiting_process_ids.add(parsed.process_id)
        try:
            return await self._poll_parsed_process(
                parsed,
                poll_started_at=poll_started_at,
                progress_tool_use_id=progress_tool_use_id,
                output_preview_limit=output_preview_limit,
            )
        finally:
            self._waiting_process_ids.discard(parsed.process_id)

    async def _poll_parsed_process(
        self,
        parsed: PollProcessArguments,
        *,
        poll_started_at: float,
        progress_tool_use_id: str | None,
        output_preview_limit: int | None,
    ) -> CallToolResult:
        model_limit = model_output_byte_limit(progress_tool_use_id)
        process = await self._get_managed_process(parsed.process_id)
        if process is None:
            async with self._processes_lock:
                durable_poll_lock = self._durable_bridge.poll_lock(parsed.process_id)
            if durable_poll_lock is not None:
                async with durable_poll_lock:
                    return await self._durable_bridge.poll(
                        parsed.process_id,
                        wait_sec=parsed.wait_sec,
                        wake_on_output=parsed.wake_on_output,
                        debounce_seconds=_PROCESS_OUTPUT_DEBOUNCE_SECONDS,
                        running_output_byte_limit=self._running_output_byte_limit,
                        output_preview_limit=output_preview_limit,
                        model_byte_limit=model_limit,
                    )
            return process_not_found_result(parsed.process_id)

        async with process.poll_lock:
            async with process.lock:
                should_wait = parsed.wait_sec > 0 and not process.task.done()

            waited = False
            output_wake = False
            active_poll = (
                ActiveProcessPoll(
                    tool_use_id=progress_tool_use_id,
                    wait_seconds=parsed.wait_sec,
                )
                if should_wait and progress_tool_use_id is not None
                else None
            )
            process.active_poll = active_poll
            if active_poll is not None:
                # Quiet processes (sleep) never stream output; heartbeat keeps
                # the live countdown bar visible for the whole wait.
                active_poll.heartbeat_task = asyncio.create_task(
                    self._progress.poll_heartbeat(process, active_poll),
                    name=f"fast-agent-{process.process_id}-poll-heartbeat",
                )
            try:
                if should_wait:
                    waited = True
                    output_wake = await self._wait_for_managed_process_poll(
                        process,
                        wait_sec=parsed.wait_sec,
                        wake_on_output=parsed.wake_on_output,
                        debounce_seconds=_PROCESS_OUTPUT_DEBOUNCE_SECONDS,
                    )
            finally:
                if process.active_poll is active_poll:
                    process.active_poll = None
                if active_poll is not None:
                    if active_poll.pending_progress_task is not None:
                        active_poll.pending_progress_task.cancel()
                    if active_poll.heartbeat_task is not None:
                        active_poll.heartbeat_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await active_poll.heartbeat_task

            poll_elapsed_seconds = time.monotonic() - poll_started_at
            resource_snapshot = await self._sample_managed_process_resources(process)

            async with process.lock:
                self._record_buffered_process_result(process)
                output_bytes_since_last_poll = process.output_state.total_output_bytes
                output_lines_since_last_poll = process.output_state.unread_output_line_count
                seconds_since_last_output = max(
                    time.monotonic() - process.callbacks.last_output_time,
                    0.0,
                )
                output_observed = process.output_state.had_stream_output
                result = self._managed_process_result(
                    process, output_preview_limit=output_preview_limit, model_byte_limit=model_limit
                )
                metadata = process_result_metadata(result)
                extra_lines: list[str] = []
                if metadata is not None and resource_snapshot is not None:
                    metadata["resource_snapshot"] = resource_snapshot.metadata()
                    observation = observe_resource_changes(
                        process.resource_observations,
                        resource_snapshot,
                    )
                    if observation is not None:
                        metadata["resource_observation"] = observation
                        extra_lines.append(f"resource_observation: {observation}")
                finalize_poll_result(
                    result,
                    is_running=not process.task.done(),
                    output_wake=output_wake,
                    waited=waited,
                    wait_sec=parsed.wait_sec,
                    wake_on_output=parsed.wake_on_output,
                    poll_elapsed_seconds=poll_elapsed_seconds,
                    output_bytes=output_bytes_since_last_poll,
                    output_lines=output_lines_since_last_poll,
                    seconds_since_last_output=seconds_since_last_output,
                    output_observed=output_observed,
                    extra_lines=extra_lines,
                )
                return result

    @staticmethod
    async def _wait_for_managed_process_poll(
        process: ManagedShellProcess,
        *,
        wait_sec: int,
        wake_on_output: bool,
        debounce_seconds: float,
    ) -> bool:
        """Wait for completion/deadline, optionally returning after output settles."""
        if not wake_on_output:
            await asyncio.wait(
                (process.task,),
                timeout=wait_sec,
                return_when=asyncio.FIRST_COMPLETED,
            )
            return False

        deadline = time.monotonic() + wait_sec
        while not process.task.done():
            now = time.monotonic()
            if now >= deadline:
                return False

            process.callbacks.activity_event.clear()
            pending_output = (
                process.output_state.total_output_bytes > 0
                or process.output_state.unread_output_activity
            )
            step = compute_poll_wait_step(
                now=now,
                deadline=deadline,
                wake_on_output=True,
                pending_output=pending_output,
                seconds_since_last_output=max(now - process.callbacks.last_output_time, 0.0),
                debounce_seconds=debounce_seconds,
            )
            if step.timeout is None:
                return step.woke_on_output

            activity_task = asyncio.create_task(process.callbacks.activity_event.wait())
            try:
                await asyncio.wait(
                    (process.task, activity_task),
                    timeout=step.timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                if not activity_task.done():
                    activity_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await activity_task

        return False

    async def terminate_process(
        self,
        arguments: dict[str, Any] | None = None,
    ) -> CallToolResult:
        """Terminate one managed process through the environment cancellation contract."""
        try:
            process_id = parse_terminate_process_arguments(arguments)
        except ValueError as exc:
            return text_result(str(exc), is_error=True)

        outcome = await self._terminate_process_by_id(
            process_id,
            include_unattached_durable=False,
        )
        return termination_tool_result(outcome)

    async def terminate_interactive_process(
        self,
        process_id: str,
    ) -> ProcessTerminationOutcome:
        """Terminate a managed or discoverable durable process by explicit user request."""
        return await self._terminate_process_by_id(
            process_id,
            include_unattached_durable=True,
        )

    async def _terminate_process_by_id(
        self,
        process_id: str,
        *,
        include_unattached_durable: bool,
    ) -> ProcessTerminationOutcome:
        process = await self._get_managed_process(process_id)
        if process is None:
            return await self._durable_bridge.request_stop(
                process_id,
                include_unattached=include_unattached_durable,
            )

        async with process.lock:
            if process.task.done():
                return ProcessTerminationOutcome(
                    process_id=process_id,
                    state="already_exited",
                )
            await self._terminate_managed_process_task(process)
            if not process.task.cancelled():
                exception = process.task.exception()
                if exception is not None:
                    process.terminated = False
                    return ProcessTerminationOutcome(
                        process_id=process_id,
                        state="termination_failed",
                        error=str(exception),
                    )
            return ProcessTerminationOutcome(
                process_id=process_id,
                state="terminated",
            )

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
        *,
        show_tool_call_id: bool = False,
        defer_display_to_tool_result: bool = False,
    ) -> CallToolResult:
        """Dispatch one model-facing shell lifecycle tool.

        Calls made from programmatic tool calling sandbox code also receive a structured
        program value (see ``shell_program_value``).
        """
        programmatic = is_programmatic_tool_call(tool_use_id)
        streams: ShellStreamCapture | None = None
        check = False
        try:
            if programmatic and self._is_execute_tool(name):
                arguments, check = pop_check_argument(arguments)
                streams = ShellStreamCapture()
            parsed = self._parse_execute_tool_arguments(name, arguments, programmatic=programmatic)
        except ValueError as exc:
            return self._invalid_execute_result(str(exc))
        if parsed is not None:
            result = await self._execute_parsed(
                parsed,
                tool_use_id,
                show_tool_call_id=show_tool_call_id,
                defer_display_to_tool_result=defer_display_to_tool_result,
                streams=streams,
                keep_foreground=check and not parsed.background,
            )
            if not programmatic:
                return result
            if check and not parsed.background:
                result = await self._await_checked_process(result, tool_use_id)
            output = await self._take_sandbox_output(result)
            return attach_process_program_value(result, output, check=check)

        process_call = await self._call_process_tool(
            name, arguments, tool_use_id, programmatic=programmatic
        )
        if process_call is None:
            return text_result(f"Error: unknown shell runtime tool {name!r}", is_error=True)
        action, result = process_call
        _trace_process_action(action, result)
        if not programmatic:
            return result
        if action == "poll":
            return attach_process_program_value(result, await self._take_sandbox_output(result))
        if action == "stop":
            return attach_stop_program_value(result)
        return result

    async def _await_checked_process(
        self, result: CallToolResult, tool_use_id: str | None
    ) -> CallToolResult:
        """Wait out a ``check=True`` command that yielded, as ``subprocess.run`` would.

        Sandbox code cannot act on a check until the command ends, so a foreground yield
        would only hand it a command whose success is still unknown.
        """
        while (
            (metadata := process_result_metadata(result)) is not None
            and metadata.get("process_status") == "running"
            and (process_id := metadata.get("process_id")) is not None
        ):
            try:
                result = await self._call_process_lifecycle_tool(
                    POLL_PROCESS_TOOL_NAME,
                    {"process_id": process_id, "wait_sec": self._max_process_poll_seconds},
                    tool_use_id=tool_use_id,
                )
            except asyncio.CancelledError:
                # Still the foreground command of the cancelled call, as in _execute_parsed.
                process = self._managed_processes.get(process_id)
                if process is not None and process.lifecycle == "session":
                    await self._terminate_managed_process_task(process)
                raise
        if metadata is not None and "exit_code" in metadata:
            trace.canonical_update("shell_command", exit_code=metadata["exit_code"])
        return result

    async def _call_process_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None,
        tool_use_id: str | None,
        *,
        programmatic: bool,
    ) -> tuple[_ProcessToolAction | None, CallToolResult] | None:
        """Run a process lifecycle tool; None when ``name`` is not one."""
        if name.casefold() == PROCESS_TOOL_NAME and self._uses_unified_process_profile():
            try:
                parsed_process = parse_minimal_process_arguments(
                    arguments,
                    min_wait_seconds=MIN_PROCESS_POLL_WAIT_SECONDS,
                    max_wait_seconds=self._max_process_poll_seconds,
                )
            except ValueError as exc:
                return None, text_result(str(exc), is_error=True)
            if parsed_process.action == "list":
                return "list", await self.list_processes(program_value=programmatic)
            if isinstance(parsed_process, MinimalProcessReadOutputArguments):
                return "read_output", await self.read_process_output(
                    parsed_process, model_byte_limit=model_output_byte_limit(tool_use_id)
                )
            if parsed_process.action == "stop":
                return "stop", await self._call_process_lifecycle_tool(
                    TERMINATE_PROCESS_TOOL_NAME,
                    {"process_id": parsed_process.process_id},
                    tool_use_id=tool_use_id,
                )
            wait_sec = self._resolve_minimal_process_wait_sec(
                parsed_process.action, parsed_process.wait_sec
            )
            return "poll", await self._call_process_lifecycle_tool(
                POLL_PROCESS_TOOL_NAME,
                {
                    "process_id": parsed_process.process_id,
                    "wait_sec": wait_sec,
                },
                tool_use_id=tool_use_id,
                output_preview_limit=parsed_process.limit,
            )
        if name == POLL_PROCESS_TOOL_NAME:
            return "poll", await self._call_process_lifecycle_tool(
                name,
                arguments,
                tool_use_id=tool_use_id,
            )
        if name == TERMINATE_PROCESS_TOOL_NAME:
            return "stop", await self._call_process_lifecycle_tool(
                name,
                arguments,
                tool_use_id=tool_use_id,
            )
        return None

    async def _take_sandbox_output(self, result: CallToolResult) -> StreamText:
        """Read the stdout/stderr sandbox code has not yet seen for the result's process."""
        metadata = process_result_metadata(result)
        process_id = metadata.get("process_id") if metadata is not None else None
        if process_id is None:
            return StreamText()
        process = self._managed_processes.get(process_id)
        if process is not None:
            streams = process.output_state.streams
            return streams.take() if streams is not None else StreamText()
        if self._durable_bridge.is_attached(process_id):
            return await self._durable_bridge.take_sandbox_output(process_id)
        return StreamText()

    async def _call_process_lifecycle_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None,
        *,
        tool_use_id: str | None,
        output_preview_limit: int | None = None,
    ) -> CallToolResult:
        payload = arguments or {}
        process_id = payload.get("process_id")
        process_metadata = self.process_tool_metadata(name, payload)
        start_details = self._progress.process_details(process_metadata)
        operation = (
            self.poll_process(
                arguments,
                progress_tool_use_id=tool_use_id,
                output_preview_limit=output_preview_limit,
            )
            if name == POLL_PROCESS_TOOL_NAME
            else self.terminate_process(arguments)
        )

        command = process_metadata.get("command_summary")
        wait_sec = process_metadata.get("wait_sec")
        has_observed_output = process_metadata.get("has_observed_output")
        known_status = process_metadata.get("process_status")
        process = self._managed_processes.get(process_id) if isinstance(process_id, str) else None
        foreground = process is not None and process.run_mode == "foreground"
        self._progress.emit(
            action=ProgressAction.CALLING_TOOL,
            tool_use_id=tool_use_id,
            tool_name=name,
            tool_event="start",
            details=start_details,
            process_elapsed_seconds=_optional_float(process_metadata.get("elapsed_seconds")),
            process_command=command if isinstance(command, str) else None,
            process_id=process_metadata.get("process_id"),
            process_status=(
                "foreground" if known_status == "running" and foreground else known_status
            )
            or "unknown",
            process_wait_seconds=(
                wait_sec if name == POLL_PROCESS_TOOL_NAME and type(wait_sec) is int else None
            ),
            process_has_observed_output=(
                has_observed_output if isinstance(has_observed_output, bool) else None
            ),
            process_seconds_since_last_output=_optional_float(
                process_metadata.get("seconds_since_last_output")
            ),
            process_total_output_bytes=_optional_nonneg_int(
                process_metadata.get("total_output_bytes")
            ),
            process_seconds_since_last_stdout=_optional_float(
                process_metadata.get("seconds_since_last_stdout")
            ),
            process_seconds_since_last_stderr=_optional_float(
                process_metadata.get("seconds_since_last_stderr")
            ),
            process_stdout_bytes=_optional_nonneg_int(process_metadata.get("stdout_bytes")),
            process_stderr_bytes=_optional_nonneg_int(process_metadata.get("stderr_bytes")),
        )
        result = await operation
        metadata = process_result_metadata(result)
        status = metadata.get("process_status") if metadata is not None else None
        yield_reason = metadata.get("process_yield_reason") if metadata is not None else None
        details = f"{process_id}: {status}" if process_id and status else status
        self._progress.emit(
            action=ProgressAction.TOOL_PROGRESS,
            tool_use_id=tool_use_id,
            tool_name=name,
            details=details or ("failed" if result.is_error else "completed"),
            tool_state="failed" if result.is_error else "completed",
            tool_terminal=True,
            process_id=process_metadata.get("process_id"),
            process_status=("foreground" if status == "running" and foreground else status)
            or "unknown",
            process_yield_reason=yield_reason,
        )
        return result

    async def close(self) -> None:
        """Terminate session processes and detach persistent processes."""
        async with self._processes_lock:
            processes = list(self._managed_processes.values())
            self._managed_processes.clear()
        running = [process for process in processes if not process.task.done()]
        durable_running = await self._durable_bridge.running_attached_snapshots()
        self._display_controller.print_shutdown_warnings(
            running_managed=running,
            running_durable=durable_running,
        )
        for process in processes:
            if not process.task.done():
                process.terminated = process.lifecycle == "session"
                process.task.cancel()
        if processes:
            results = await asyncio.gather(
                *(process.task for process in processes),
                return_exceptions=True,
            )
            if any(isinstance(result, Exception) for result in results):
                block_fast_exit("shell.close")
        if self._retained_output_directory is not None:
            shutil.rmtree(self._retained_output_directory, ignore_errors=True)
            self._retained_output_directory = None

    async def execute_shell(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> ShellExecutionResult:
        return await execute_shell(
            self._environment,
            command,
            cwd=self._direct_working_directory(cwd),
            env=env,
            timeout=self._timeout_seconds if timeout is None else timeout,
        )

    async def execute_direct_shell(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> ShellExecutionResult:
        """Execute a user-entered shell command and display output live when available."""
        runtime_execution = await self._execute_shell_command(
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
            output_byte_limit=None,
            defer_display_to_tool_result=False,
            display_line_limit=None,
            respect_tool_display=False,
        )
        execution = runtime_execution.execution
        output_state = runtime_execution.output_state
        display_state = runtime_execution.display_state

        if not output_state.had_stream_output:
            self._display_controller.record_buffered_streams(
                stdout=execution.result.stdout,
                stderr=execution.result.stderr,
                output_state=output_state,
                display_state=display_state,
            )
        self._display_controller.flush_live_tail(display_state)
        if execution.timed_out:
            self._display_controller.print_timeout_notice(
                display_state,
                timeout_seconds=execution.options.timeout_seconds,
            )
        return execution.result

    async def execute(
        self,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
        *,
        show_tool_call_id: bool = False,
        defer_display_to_tool_result: bool = False,
    ) -> CallToolResult:
        """Execute a command until completion or yield it as a managed process."""
        try:
            parsed = parse_execute_arguments(arguments)
        except ValueError as exc:
            return self._invalid_execute_result(str(exc))
        return await self._execute_parsed(
            parsed,
            tool_use_id,
            show_tool_call_id=show_tool_call_id,
            defer_display_to_tool_result=defer_display_to_tool_result,
        )

    async def _execute_durable_background(
        self,
        parsed: ShellExecuteArguments,
        tool_use_id: str | None,
        *,
        executor: LocalShellExecutor,
    ) -> CallToolResult:
        self._progress.emit(
            action=ProgressAction.CALLING_TOOL,
            tool_use_id=tool_use_id,
            tool_event="start",
        )
        try:
            snapshot = await self._durable_bridge.start(
                executor=executor,
                lock=self._processes_lock,
                active_managed_count=self._active_managed_process_count,
                command=parsed.command,
                cwd=Path(self._resolve_managed_working_directory(parsed.cwd)),
                output_byte_limit=(
                    parsed.output_byte_limit
                    if parsed.output_byte_limit is not None
                    else self._output_byte_limit
                ),
                agent_name=self._agent_name,
            )
        except Exception as exc:
            self._logger.error(f"Durable process launch failed: {exc}")
            self._progress.emit(
                action=ProgressAction.TOOL_PROGRESS,
                tool_use_id=tool_use_id,
                details=f"failed: {exc}",
                tool_state="failed",
                tool_terminal=True,
            )
            return text_result(f"Command execution failed: {exc}", is_error=True)

        trace.canonical(
            "shell_command",
            command=parsed.command,
            cwd=str(snapshot.spec.cwd),
            task_id=snapshot.spec.process_id,
        )
        settled, status, result = await self._durable_bridge.finalize_launch(
            snapshot,
            settle_seconds=BACKGROUND_LAUNCH_SETTLE_SECONDS,
        )
        if settled.status.exit_code is not None:
            trace.canonical_update("shell_command", exit_code=settled.status.exit_code)
        progress_details = (
            f"running ({settled.spec.process_id})"
            if status == "running"
            else (
                f"{status} (exit {settled.status.exit_code})"
                if settled.status.exit_code is not None
                else status
            )
        )
        self._progress.emit(
            action=ProgressAction.TOOL_PROGRESS,
            tool_use_id=tool_use_id,
            details=progress_details,
            tool_state="failed" if status in {"failed", "unavailable"} else "completed",
            tool_terminal=True,
            process_id=settled.spec.process_id,
            process_status=status,
            process_total_output_bytes=settled.output_total_bytes,
            process_command=summarize_command(parsed.command),
            process_yield_reason="background",
        )
        return result

    @staticmethod
    async def _await_background_start(process: ManagedShellProcess) -> None:
        started_task = asyncio.create_task(process.callbacks.started_event.wait())
        try:
            await asyncio.wait(
                (process.task, started_task),
                timeout=1,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not started_task.done():
                started_task.cancel()
                with suppress(asyncio.CancelledError):
                    await started_task

    async def _await_hard_timeout(
        self,
        process: ManagedShellProcess,
        *,
        hard_timeout_seconds: float,
        tool_use_id: str | None,
    ) -> CallToolResult | None:
        completed, _ = await asyncio.wait(
            (process.task,),
            timeout=hard_timeout_seconds,
            return_when=asyncio.ALL_COMPLETED,
        )
        if process.task in completed:
            return None
        await self._terminate_managed_process_task(process)
        termination_failed = not process.task.cancelled() and process.task.exception() is not None
        if termination_failed:
            process.terminated = False
        outcome = "termination_failed" if termination_failed else "timed_out"
        result = self._managed_process_result(process)
        append_text_content(
            result,
            f"outcome: {outcome}\ntimeout_seconds: {hard_timeout_seconds}",
        )
        metadata = process_result_metadata(result)
        if metadata is not None:
            metadata["process_status"] = outcome
        result.is_error = True
        self._progress.emit(
            action=ProgressAction.TOOL_PROGRESS,
            tool_use_id=tool_use_id,
            details=(
                f"timed out after {hard_timeout_seconds}s"
                + ("; termination failed" if termination_failed else "")
            ),
            tool_state="failed",
            tool_terminal=True,
            process_id=process.process_id,
            process_status=outcome,
        )
        return result

    @staticmethod
    def _managed_completion_details(process: ManagedShellProcess, process_status: str) -> str:
        if process_status == "running":
            return f"running ({process.process_id})"
        if process.task.done() and not process.task.cancelled():
            exception = process.task.exception()
            if exception is not None:
                return f"failed: {exception}"
            return f"{process_status} (exit {process.task.result().result.exit_code})"
        return process_status

    async def _execute_parsed(
        self,
        parsed: ShellExecuteArguments,
        tool_use_id: str | None,
        *,
        show_tool_call_id: bool,
        defer_display_to_tool_result: bool,
        streams: ShellStreamCapture | None = None,
        keep_foreground: bool = False,
    ) -> CallToolResult:
        idle_yield_seconds = (
            self._idle_yield_seconds
            if parsed.yield_after_idle_sec is None
            else parsed.yield_after_idle_sec
        )
        self._logger.debug(
            "Executing command with "
            f"idle_yield={idle_yield_seconds}s, "
            f"foreground_yield={self._foreground_yield_seconds}s, "
            f"foreground_auto_await_max={self._foreground_auto_await_max_seconds}s total, "
            f"background={parsed.background}, "
            f"lifecycle={parsed.lifecycle}"
        )
        if (
            parsed.background
            and parsed.lifecycle == "persistent"
            and self._durable_bridge.available
            and isinstance(self._environment, LocalShellExecutor)
        ):
            return await self._execute_durable_background(
                parsed,
                tool_use_id,
                executor=self._environment,
            )

        progress_context = progress_display.paused() if display_tools_enabled() else nullcontext()
        process: ManagedShellProcess | None = None
        with progress_context:
            try:
                self._progress.emit(
                    action=ProgressAction.CALLING_TOOL,
                    tool_use_id=tool_use_id,
                    tool_event="start",
                )

                process = await self._start_managed_process(
                    parsed,
                    defer_display_to_tool_result=defer_display_to_tool_result,
                    streams=streams,
                )
                # Idle/foreground yields return a live handle, not an execution timeout.
                trace.canonical(
                    "shell_command",
                    command=process.command,
                    cwd=process.working_directory,
                    timeout_sec=parsed.hard_timeout_seconds,
                    task_id=process.process_id if parsed.background else None,
                )
                initial_yield_reason: Literal["idle", "foreground"] | None = None
                yielded_reason: str | None
                if parsed.background:
                    await self._await_background_start(process)
                    yielded_reason = "background"
                elif parsed.hard_timeout_seconds is not None:
                    timed_out_result = await self._await_hard_timeout(
                        process,
                        hard_timeout_seconds=parsed.hard_timeout_seconds,
                        tool_use_id=tool_use_id,
                    )
                    if timed_out_result is not None:
                        return timed_out_result
                    yielded_reason = None
                else:
                    initial_yield_reason = await self._wait_for_initial_process_result(
                        process,
                        idle_yield_seconds=idle_yield_seconds,
                    )
                    yielded_reason = initial_yield_reason

                if (
                    not parsed.background
                    and parsed.hard_timeout_seconds is None
                    and initial_yield_reason is not None
                ):
                    if self._foreground_auto_await_max_seconds > 0:
                        remaining_auto_await_seconds = max(
                            process.started_at
                            + self._foreground_auto_await_max_seconds
                            - time.monotonic(),
                            0.0,
                        )
                        self._progress.emit(
                            action=ProgressAction.CALLING_TOOL,
                            tool_use_id=tool_use_id,
                            tool_event="progress",
                            details=f"auto-awaiting {process.process_id}",
                            process_elapsed_seconds=max(time.monotonic() - process.started_at, 0.0),
                            process_command=summarize_command(process.command),
                            process_id=process.process_id,
                            process_status="foreground",
                            process_wait_seconds=math.ceil(remaining_auto_await_seconds),
                            process_yield_reason=initial_yield_reason,
                            log_message="Foreground process auto-await",
                        )
                    foreground_auto_await = await self._auto_await_foreground_process(
                        process,
                        initial_yield_reason=initial_yield_reason,
                    )
                    if foreground_auto_await["outcome"] == "process_finished":
                        yielded_reason = None
                    elif foreground_auto_await["outcome"] == "disabled":
                        yielded_reason = initial_yield_reason
                    else:
                        yielded_reason = "auto_await_cap"

                result = self._managed_process_result(process, yielded_reason=yielded_reason)
                if process.task.done() and not process.task.cancelled():
                    if process.task.exception() is None:
                        shell_result = process.task.result().result
                        trace.canonical_update("shell_command", exit_code=shell_result.exit_code)
                        result = self._display_controller.finalize_result(
                            result,
                            shell_result=shell_result,
                            output_state=process.output_state,
                            display_state=process.display_state,
                            tool_use_id=tool_use_id,
                            show_tool_call_id=show_tool_call_id,
                            defer_display_to_tool_result=defer_display_to_tool_result,
                        )
                else:
                    self._display_controller.finalize_running_process(
                        result,
                        display_state=process.display_state,
                        defer_display_to_tool_result=defer_display_to_tool_result,
                        process_id=process.process_id,
                        reason=yielded_reason,
                        elapsed_seconds=time.monotonic() - process.started_at,
                        os_process_id=process.callbacks.os_process_id,
                    )

                metadata = process_result_metadata(result)
                process_status = metadata["process_status"] if metadata is not None else "failed"
                if process_status == "running" and not keep_foreground:
                    process.run_mode = "background"
                    trace.canonical_update("shell_command", task_id=process.process_id)
                reported_status = (
                    "foreground"
                    if keep_foreground and process_status == "running"
                    else process_status
                )
                self._progress.emit(
                    action=ProgressAction.TOOL_PROGRESS,
                    tool_use_id=tool_use_id,
                    details=self._managed_completion_details(process, process_status),
                    tool_state="failed" if result.is_error else "completed",
                    tool_terminal=True,
                    process_id=process.process_id,
                    process_status=reported_status,
                    process_elapsed_seconds=(
                        metadata.get("process_elapsed_seconds") if metadata is not None else None
                    ),
                    process_total_output_bytes=process.output_state.lifetime_output_bytes,
                    process_command=summarize_command(process.command),
                    process_yield_reason=(
                        metadata.get("process_yield_reason") if metadata is not None else None
                    ),
                )
                return result

            except asyncio.CancelledError:
                process_status = "cancelled"
                if process is not None:
                    if process.lifecycle == "session":
                        await self._terminate_managed_process_task(process)
                    elif not process.task.done():
                        process.run_mode = "background"
                        process_status = "running"
                self._progress.emit(
                    action=ProgressAction.TOOL_PROGRESS,
                    tool_use_id=tool_use_id,
                    details="cancelled",
                    tool_state="failed",
                    tool_terminal=True,
                    process_id=process.process_id if process is not None else None,
                    process_status=process_status,
                )
                raise
            except Exception as exc:
                self._logger.error(f"Execute tool failed: {exc}")
                self._progress.emit(
                    action=ProgressAction.TOOL_PROGRESS,
                    tool_use_id=tool_use_id,
                    details=f"failed: {exc}",
                    tool_state="failed",
                    tool_terminal=True,
                    process_id=process.process_id if process is not None else None,
                    process_status="failed",
                )
                return text_result(f"Command execution failed: {exc}", is_error=True)
