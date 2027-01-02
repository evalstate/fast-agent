"""Programmatic tool calling runtime backed by a pydantic-monty sandbox.

The model sees one tool, ``exec_sandbox``. Each run's code executes in a fresh Monty sandbox
where each agent tool is an async function; values a run keeps with ``store()`` are what later
runs can ``load()``. Nested calls are dispatched back through the agent's
normal tool path, so MCP routing, permissions and local runtimes still apply; only printed
output and the final expression value are returned to the model.
"""

from __future__ import annotations

import ast
import asyncio
import fnmatch
import json
import os
import re
import secrets
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import AsyncExitStack, contextmanager, suppress
from dataclasses import dataclass, field, replace
from io import StringIO
from typing import TYPE_CHECKING, Any

from mcp_types import CallToolResult, ContentBlock, TextContent, Tool

from fast_agent import trace
from fast_agent.constants import (
    FAST_AGENT_PTC_CALLS,
    FAST_AGENT_PTC_VALUE,
    FAST_AGENT_SHELL_PROCESS_METADATA,
    FAST_AGENT_SUBAGENT_RESULT_METADATA,
)
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.tool_result_metadata import (
    add_url_elicitation_required_payloads,
    url_elicitation_required_payloads,
)
from fast_agent.ptc.catalog import (
    PTC_SEARCH_EXTRA_BYTE_THRESHOLD,
    PtcCatalog,
    PtcNameLedger,
    PtcToolFormat,
    SourceRoster,
    ToolRoute,
    build_roster,
    function_source,
    unavailable_tool_message,
)
from fast_agent.ptc.definitions import (
    DEFINITION_VERSIONS_META,
    DefinitionChanges,
    definition_version,
    result_versions,
    visible_signatures,
)
from fast_agent.ptc.helper_history import HelperCell
from fast_agent.ptc.literals import LITERAL_NAMES, decode_literals
from fast_agent.ptc.output import (
    SHOW_HELPER,
    SLICE_FILE_HELPER,
    PtcOutputGuidance,
    SandboxHelper,
)
from fast_agent.ptc.prompt import (
    PTC_BATCHING_INSTRUCTION_TEMPLATE,
    PTC_TOOL_NAME,
    SEARCH_EXAMPLE_CALL,
    base_prelude,
    literal_example,
    python_example,
    render_instructions,
    render_tool_description,
)
from fast_agent.ptc.search import (
    SEARCH_FUNCTION_NAME,
    SEARCH_STUBS,
    CellSearchState,
    ToolSearchResult,
    run_tool_search,
)
from fast_agent.ptc.session_helpers import (
    HELPER_NAMES,
    HELPER_NOTICE_META,
    HELPER_STUBS,
    HELPERS_META,
    HelperCheckpoint,
    HelperEnvironment,
    HelperPlan,
    SessionHelpers,
)
from fast_agent.ptc.store import (
    BASE_STORE_STUBS,
    PROFILE_STORE_STUBS,
    STORE_FUNCTION_NAMES,
    STORE_STUBS,
    SandboxStore,
)
from fast_agent.ptc.stored_exec import inspect_stored_exec
from fast_agent.ptc.stubs import PtcFunction, build_functions, render_stubs, tool_ptc_options
from fast_agent.ptc.syntax import describe_syntax_error
from fast_agent.ptc.transcript import SandboxResult
from fast_agent.ptc.values import MediaStore, render_value, tool_result_to_value
from fast_agent.ptc.vocabulary import (
    LEGACY_FUNCTIONS,
    PTC_VOCABULARY_META,
    PTC_VOCABULARY_VERSION,
    is_builtin_tool,
    legacy_name_hint,
    undefined_names,
)
from fast_agent.tools.apply_patch_tool import (
    APPLY_PATCH_INPUT_FIELD as FREEFORM_TOOL_INPUT_FIELD,
)
from fast_agent.tools.apply_patch_tool import OPENAI_RESPONSES_CUSTOM_TOOL_META_KEY
from fast_agent.tools.edit_file_tool import EDIT_FILE_TOOL_NAME
from fast_agent.tools.invocation_context import NESTED_PTC_CALL_SEPARATOR, programmatic_tool_call
from fast_agent.tools.tool_surface import (
    ProgrammaticSurface,
    SurfaceTool,
    ToolExposure,
    ToolSurface,
    estimate_tokens,
    tool_definition_tokens,
)
from fast_agent.utils.text import summarize_command
from fast_agent.utils.tool_names import (
    POLL_PROCESS_TOOL_NAME,
    PROCESS_TOOL_NAME,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    from pydantic_monty import AsyncMonty, AsyncMontySession, MontySyntaxError

    from fast_agent.config import ProgrammaticToolCallingSettings
    from fast_agent.mcp.url_elicitation_required import URLElicitationRequiredDisplayPayload
    from fast_agent.ptc.files import SandboxFilesystem
    from fast_agent.ptc.stored_exec import StoredExec

PTC_TOOL_META = {"variant": "code", "code_arg": "code", "language": "python"}
# Responses custom tool calls carry their raw input under this argument name.
_FREEFORM_CODE_ARG = FREEFORM_TOOL_INPUT_FIELD
_FREEFORM_TOOL_META = {
    **PTC_TOOL_META,
    "code_arg": _FREEFORM_CODE_ARG,
    "code_format": "raw",
}
_FREEFORM_GRAMMAR = r"""
start: SOURCE
SOURCE: /[\s\S]+/
"""
_MAX_SUSPENSIONS = 100_000
# Bound host-side print capture independently of Monty's sandbox memory limit. This protects
# host memory, not model context: bound_tool_result_for_llm still caps what the model sees, so
# do not tune this value for context size.
_MAX_PRINT_CHARS = 1_000_000

# Nested result metadata copied onto the exec_sandbox result, which is what history keeps.
_CARRIED_RESULT_META = (FAST_AGENT_SUBAGENT_RESULT_METADATA,)

ToolDispatcher = Callable[[str, dict[str, Any], str], Awaitable[CallToolResult]]
"""Dispatch a nested call: (tool name, arguments, nested call id) -> result."""
SearchObserver = Callable[[str, dict[str, Any], ToolSearchResult], None]
"""Observe a ``search_tools`` call: (call id, arguments, result)."""

_IO_MODULES = {"shutil", "glob", "socket", "urllib", "http", "requests"}
_OS_SYSTEM_ERROR = re.compile(
    r"Module `os` has no member `system`|module 'os' has no attribute 'system'"
    r"|cannot import name 'system' from 'os'"
)
_MISSING_MODULE = re.compile(r"(?:Cannot resolve imported module `|No module named ')([^'`\n]+)")
_MONTY_UNSUPPORTED_SYNTAX = re.compile(
    r"NotImplementedError: The monty syntax parser does not yet support ([^\n]+)"
)
_MONTY_UNSUPPORTED_SUBCLASS = re.compile(r"TypeError: Monty does not support subclassing\b")
# A literal list inside `gather(*[... for x in [...]])` whose comprehension `]` was dropped.
_NESTING_ERROR = "Source is too deeply nested"
_GATHER_BRACKETS = re.compile(r"closing parenthesis '\)' does not match opening parenthesis '\['")
_GATHER_HINT = (
    "\nHint: in `asyncio.gather(*[f(x) for x in [...]])` the comprehension needs its own `]` "
    "before `)`. Binding the list first (`items = [...]`) avoids this."
)
# How Monty renders a coroutine from a function call that was never awaited.
_UNAWAITED_CALL = re.compile(r"<coroutine external_future\(\d+\)>")
_MAX_HINT_EXAMPLES = 4


@dataclass(slots=True)
class _ExecutionStats:
    completed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    started: int = 0
    media_function: str | None = None
    media_staged: int = 0
    calls: list[dict[str, Any]] = field(default_factory=list)
    # Nested results are consumed in the sandbox, so URL elicitations must be carried to the
    # exec_sandbox result for the user to see them.
    url_elicitations: list[URLElicitationRequiredDisplayPayload] = field(default_factory=list)
    # Commands the shell returned while still running, by process id, with their command
    # text; a later wait or stop that sees them end removes them.
    running: dict[str, str] = field(default_factory=dict)

    def track_process(self, arguments: Mapping[str, Any], result: CallToolResult) -> None:
        meta = result.meta or {}
        value = meta.get(FAST_AGENT_PTC_VALUE)
        if not isinstance(value, Mapping) or not isinstance(value.get("process_id"), str):
            return
        process_id = value["process_id"]
        if value.get("status") != "running":
            self.running.pop(process_id, None)
            return
        shell_meta = meta.get(FAST_AGENT_SHELL_PROCESS_METADATA)
        is_persistent = (
            isinstance(shell_meta, Mapping) and shell_meta.get("lifecycle") == "persistent"
        ) or bool(arguments.get("background") or arguments.get("run_in_background"))
        if not is_persistent and process_id not in self.running:
            self.running[process_id] = str(arguments.get("command") or "")


@dataclass(slots=True)
class _NestedCalls:
    """Runs one execution's nested tool calls, for sandbox functions and file operations."""

    dispatch: ToolDispatcher
    stats: _ExecutionStats
    call_prefix: str
    offset_origin: float = field(default_factory=time.perf_counter)
    # Outstanding dispatches only: a finished task holds its full result, which sandbox code may
    # long since have discarded, so keeping them all would grow host memory with fetched data.
    tasks: set[asyncio.Task[CallToolResult]] = field(default_factory=set)

    owner: asyncio.Task[Any] | None = None
    closed: bool = False

    def check_active(self) -> None:
        # Monty schedules external callbacks separately. Cancelling the
        # enclosing task cannot remove a callback already on the ready queue.
        if self.closed or (self.owner is not None and self.owner.cancelling()):
            raise asyncio.CancelledError

    def guard(self, callback: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        async def guarded(*args: Any, **kwargs: Any) -> Any:
            self.check_active()
            return await callback(*args, **kwargs)

        return guarded

    async def call(
        self, tool_name: str, arguments: dict[str, Any], *, function_name: str | None = None
    ) -> CallToolResult:
        self.check_active()
        task = asyncio.create_task(self._run(tool_name, arguments, function_name or tool_name))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        # Own dispatch lifetime independently of Monty's callback tasks. Script errors
        # drain these tasks; turn cancellation explicitly cancels and settles them.
        result = await asyncio.shield(task)
        self.check_active()  # Before translating results into this session's media handles.
        return result

    @contextmanager
    def timed_call(
        self, tool_name: str, arguments: dict[str, Any], function_name: str | None = None
    ) -> Generator[tuple[str, dict[str, Any]]]:
        self.check_active()
        function_name = function_name or tool_name
        stats = self.stats
        stats.started += 1
        call_id = f"{self.call_prefix}{stats.started}"
        # Snapshot before dispatch: tools may mutate arguments, and parallel calls may
        # finish out of order. This ledger is metadata, never model-visible output.
        call_started = time.perf_counter()
        record = _started_call_record(call_id, tool_name, arguments)
        record["function"] = function_name
        record["start_offset_ms"] = round(max(0.0, (call_started - self.offset_origin) * 1000), 2)
        stats.calls.append(record)
        try:
            yield call_id, record
        except asyncio.CancelledError:
            record["status"] = "cancelled"
            raise
        except Exception:
            record.update(status="raised", is_error=True)
            stats.failed.append(function_name)
            raise
        finally:
            record["timing_ms"] = round(max(0.0, (time.perf_counter() - call_started) * 1000), 2)

    async def _run(
        self, tool_name: str, arguments: dict[str, Any], function_name: str
    ) -> CallToolResult:
        with (
            self.timed_call(tool_name, arguments, function_name) as (call_id, record),
            programmatic_tool_call(call_id),
        ):
            result = await self.dispatch(tool_name, arguments, call_id)
        stats = self.stats
        record.update(_call_record(call_id, tool_name, result), status="completed")
        (stats.failed if result.is_error else stats.completed).append(function_name)
        # The built-in emits this receipt only after enqueueing the block. Count it here,
        # even if the script discards the value or a sibling in gather() raises.
        if function_name == stats.media_function and not result.is_error:
            receipt = (result.meta or {}).get(FAST_AGENT_PTC_VALUE)
            if isinstance(receipt, Mapping) and receipt.get("staged") is True:
                stats.media_staged += 1
        stats.track_process(arguments, result)
        stats.url_elicitations.extend(url_elicitation_required_payloads(result))
        return result


@dataclass(slots=True)
class _PrintedOutput:
    buffer: StringIO = field(default_factory=StringIO)
    size: int = 0
    truncated: bool = False

    def append(self, _stream: str, text: str) -> None:
        remaining = _MAX_PRINT_CHARS - self.size
        if len(text) > remaining:
            self.truncated = True
            text = text[:remaining]
        if text:
            self.buffer.write(text)
            self.size += len(text)

    def render(self) -> str:
        printed = self.buffer.getvalue().rstrip()
        if self.truncated:
            printed += "\n[Printed output truncated]"
        return printed


@dataclass(frozen=True, slots=True)
class _DescriptionBaseline:
    """Upfront stubs captured when ``exec_sandbox`` was first sent in the conversation."""

    description: str
    versions: Mapping[str, str]
    capabilities: tuple[object, ...]


class ProgrammaticToolRuntime:
    """Owns the Monty pool, a fresh sandbox per run, and the store that runs share."""

    def __init__(
        self,
        settings: ProgrammaticToolCallingSettings,
        *,
        ledger: PtcNameLedger | None = None,
        allow_direct_file_io: Callable[[], bool] | None = None,
    ) -> None:
        self._settings = settings
        # ptc-vocab-v0: route override can change without resetting the sandbox store.
        self.function_names = settings.function_names
        self.session_helpers_default = True
        # The name avoids "python": models treat a Python-named tool as the machine's Python.
        self.tool_name = PTC_TOOL_NAME
        # Defer extra function definitions behind search_tools; the agent applies CLI overrides.
        self.search_enabled = settings.search
        # When True (e.g. --ptc-search), defer extra functions even below the stub byte budget.
        self.search_forced = False
        self._direct_patterns = list(settings.direct_tools)
        self._warned_patterns: set[str] = set()
        self._warned_literal_conflict = False
        self._ledger = ledger if ledger is not None else PtcNameLedger()
        self._catalog = PtcCatalog(
            literal_blocks=self._literal_blocks_enabled(default=True),
            type_check_stubs=render_stubs({}, store_stubs=self._store_stubs)
            + ("\n" + HELPER_STUBS if self.helper_preview else ""),
        )
        self._catalog_built = False
        self._sent_baseline: _DescriptionBaseline | None = None
        self._direct_shell_tool: str | None = None
        # Shell output guidance in effect: "off" unless sandbox code can run local shell commands.
        self._output_guidance: PtcOutputGuidance = "off"
        self._result_byte_limit = settings.output_byte_limit
        self._pool: AsyncMonty | None = None
        self._pool_stack = AsyncExitStack()
        self._helpers = SessionHelpers(self._ledger)
        self._helper_provider: str | None = None
        self._provider: str | None = None
        self._helper_epoch = 0
        self._active_helper_cell: _NestedCalls | None = None
        self._store = SandboxStore(
            on_reset=self._reset_helpers if self.helper_preview else None,
            on_restore_functions=self._restore_helpers if self.helper_preview else None,
        )
        self._environment: Callable[[], dict[str, str]] | None = None
        self._allow_direct_file_io = allow_direct_file_io
        self._file_read_capable = False
        self._file_write_capable = False
        self._lock = asyncio.Lock()
        self._executions = 0
        self._media = MediaStore()

    def _direct_file_io_allowed(self) -> bool:
        # The session can bind a consent handler after building the runtime or its catalog.
        return os.name == "posix" and (
            self._allow_direct_file_io is None or self._allow_direct_file_io()
        )

    @property
    def _file_read(self) -> bool:
        return self._file_read_capable and self._direct_file_io_allowed()

    @property
    def _file_write(self) -> bool:
        return self._file_write_capable and self._direct_file_io_allowed()

    @property
    def helper_preview(self) -> bool:
        """Whether the session feature is configured, even if temporarily dormant."""
        if os.name == "nt":
            # Windows has no local key for authenticating saved Python helpers.
            return False
        return self._settings.allows_session_helpers

    @property
    def _reserve_helper_names(self) -> bool:
        if not self.helper_preview:
            return False
        if self._settings.function_persistence == "session":
            return True
        # Auto must not displace a tool called e.g. `helpers` in an older session.
        return self.session_helpers_default and not any(
            self._ledger.assigned(name) for name in HELPER_NAMES
        )

    @property
    def session_helpers(self) -> bool:
        """A different provider cannot activate the working copy via a model switch."""
        return (
            self._reserve_helper_names
            and self.vocabulary == 1
            and (not self._helpers.definitions or self._helper_provider == self._provider)
        )

    def set_helper_provider(self, provider: str | None) -> None:
        self._invalidate_cell()
        self._provider = provider

    def _invalidate_cell(self) -> None:
        # Clearing just the registry would still let the old caller write to
        # the new store, fetch media or dispatch more tools after the reset.
        self._helper_epoch += 1
        if calls := self._active_helper_cell:
            calls.closed = True
            if calls.owner is not None:
                calls.owner.cancel()

    def helper_notice(self) -> TextContent | None:
        if not self.session_helpers or not self._helpers.definitions:
            return None
        return TextContent(
            type="text",
            text=self._helpers.reminder(self._helper_environment(self._catalog)),
            meta={HELPER_NOTICE_META: self._helper_epoch},
        )

    def _reset_helpers(self) -> None:
        self._invalidate_cell()
        self._helpers = SessionHelpers(self._ledger)
        self._helper_provider = None
        self._store.helpers.clear_native()

    def _restore_helpers(self, state: str) -> None:
        """Restore definitions, never a Monty session. Checking still precedes each use."""
        checkpoint = HelperCheckpoint.model_validate_json(state)
        self.check_literal_reservations(checkpoint.reserved)
        self._helpers = checkpoint.rebuild(self._store.helpers, self._ledger)
        if self._catalog.literal_blocks and not self._literal_blocks_enabled(default=True):
            self._catalog = replace(self._catalog, literal_blocks=False)
        self._helper_provider = checkpoint.provider
        self._executions = max(self._executions, checkpoint.cell)
        # A receipt in the old transcript must not suppress the first resume reminder.
        self._helper_epoch = secrets.randbits(52)
        self._refresh_helpers()

    @property
    def _forget_enabled(self) -> bool:
        # Never reinterpret a call from an older session as a deletion.
        return (
            self.vocabulary == 1
            and not self._ledger.assigned("forget")
            and "forget" not in self._ledger.helper_names
        )

    @property
    def _store_stubs(self) -> str:
        if self.vocabulary == 0:
            return PROFILE_STORE_STUBS
        return STORE_STUBS if self._forget_enabled else BASE_STORE_STUBS

    def _helper_environment(self, catalog: PtcCatalog) -> HelperEnvironment:
        names = frozenset[str]().union(*(h.names for h in self._active_helpers()))
        if self._forget_enabled:
            names |= {"forget"}
        return HelperEnvironment(catalog, names)

    @property
    def functions(self) -> Mapping[str, PtcFunction]:
        """Every function sandbox code can call, including deferred ones."""
        return self._catalog.functions

    @property
    def catalog(self) -> PtcCatalog:
        """The catalogue built by the latest ``model_tools()`` call."""
        return self._catalog

    @property
    def batching_instruction(self) -> str:
        """System-prompt guidance on batching calls in the code tool."""
        return PTC_BATCHING_INSTRUCTION_TEMPLATE.format(tool=self.tool_name)

    def resolve_tool_format(self, model_default: PtcToolFormat | None) -> PtcToolFormat:
        """Apply ``ptc.tool_format``, using the model's default when it is ``auto``."""
        if self._settings.tool_format != "auto":
            return self._settings.tool_format
        return model_default or "json"

    def resolve_output_guidance(self, model_default: PtcOutputGuidance | None) -> PtcOutputGuidance:
        """Apply ``ptc.output_guidance``, using the model's default when it is ``auto``."""
        if self._settings.output_guidance != "auto":
            return self._settings.output_guidance
        return model_default or "helpers"

    def check_literal_reservations(self, names: Collection[str]) -> None:
        """Reject a forced activation before installing a conflicting session."""
        if self._settings.literal_blocks == "on" and (
            conflict := LITERAL_NAMES.intersection(names)
        ):
            raise ValueError(
                f"Cannot enable PTC literals: `{min(conflict)}` was already assigned in this session. "
                "Set ptc.literal_blocks: 'off' or start a new session."
            )

    def _literal_blocks_enabled(self, *, default: bool, pending: Collection[str] = ()) -> bool:
        # The temporary profile arm deliberately preserves the old tool contract.
        mode = self._settings.literal_blocks
        if self.vocabulary == 0 or mode == "off" or (mode == "auto" and not default):
            return False
        # Never rebind a tool or helper on resume. Auto keeps old sessions usable.
        for name in LITERAL_NAMES:
            if self._ledger.assigned(name) or name in self._ledger.helper_names or name in pending:
                self.check_literal_reservations({name})
                if not self._warned_literal_conflict:
                    self._warned_literal_conflict = True
                    get_logger(__name__).warning(
                        f"PTC literals disabled: `{name}` already belongs to a tool or helper."
                    )
                return False
        return True

    def model_tools(
        self,
        tools: Sequence[Tool],
        *,
        tool_format: PtcToolFormat = "json",
        literal_blocks_default: bool = True,
        output_guidance: PtcOutputGuidance = "off",
        result_byte_limit: int | None = None,
        environment: Callable[[], dict[str, str]] | None = None,
        file_read: bool = False,
        file_write: bool = False,
        sources: Mapping[str, str] | None = None,
        unavailable_sources: Mapping[str, str] | None = None,
        events_sources: Collection[str] = (),
        skills_sources: Collection[str] = (),
        routes: Mapping[str, ToolRoute] | None = None,
    ) -> list[Tool]:
        """Replace the agent's tools with the code tool, keeping configured direct tools.

        ``result_byte_limit`` is how much of a code tool result the model sees, for the
        output guidance and search results. ``sources`` overrides the source group of
        tools by listed name; ``unavailable_sources`` notes configured sources without
        loaded functions; ``routes`` (the tools' origins by listed name) is kept with the
        catalogue for dispatching its runs' calls.
        """
        if self.vocabulary == 0 and self._settings.literal_blocks == "on":
            raise ValueError("ptc.literal_blocks='on' requires canonical PTC function names.")
        literal_blocks = self._literal_blocks_enabled(
            default=literal_blocks_default, pending=self._helpers.pending
        )
        names = {tool.name for tool in tools}
        builtin_names = {tool.name for tool in tools if is_builtin_tool(tool)}
        self._direct_patterns = []
        # ptc-vocab-v0: remove direct-selector migration after matched rollout.
        for pattern in self._settings.direct_tools:
            replacement = LEGACY_FUNCTIONS.get(pattern)
            if self.vocabulary == 1 and pattern not in names and replacement in builtin_names:
                self._direct_patterns.append(replacement)
                if pattern not in self._warned_patterns:
                    get_logger(__name__).warning(
                        f"ptc.direct_tools: '{pattern}' is now '{replacement}'; update your config."
                    )
                    self._warned_patterns.add(pattern)
            else:
                self._direct_patterns.append(pattern)
        direct = [tool for tool in tools if self._direct_reason(tool) is not None]
        nested = [tool for tool in tools if self._is_nested(tool)]
        local_shell = any(_returns_shell_output(tool) for tool in nested)
        self._output_guidance = output_guidance if local_shell else "off"
        self._result_byte_limit = (
            self._settings.output_byte_limit if result_byte_limit is None else result_byte_limit
        )
        self._direct_shell_tool = next(
            (tool.name for tool in direct if _returns_shell_output(tool)), None
        )
        self._environment = environment
        self._file_read_capable = file_read
        self._file_write_capable = file_write
        self._catalog = self._build_catalog(
            nested,
            direct_names={tool.name for tool in direct},
            tool_format=tool_format,
            literal_blocks=literal_blocks,
            sources=sources or {},
            unavailable_sources=unavailable_sources or {},
            events_sources=events_sources,
            skills_sources=skills_sources,
            routes=routes or {},
        )
        self._catalog_built = True
        self._refresh_helpers()
        return [self.tool(), *direct]

    def _refresh_helpers(self) -> None:
        if self._helpers.definitions:
            if self.session_helpers:
                self._helpers.refresh(self._store.helpers, self._helper_environment(self._catalog))
            else:
                self._store.helpers.native_status(
                    {
                        name: "blocked: incompatible model context"
                        for name in self._helpers.definitions
                    }
                )

    def _build_catalog(
        self,
        nested: Sequence[Tool],
        *,
        direct_names: set[str],
        tool_format: PtcToolFormat,
        literal_blocks: bool,
        sources: Mapping[str, str],
        unavailable_sources: Mapping[str, str],
        events_sources: Collection[str] = (),
        skills_sources: Collection[str] = (),
        routes: Mapping[str, ToolRoute],
    ) -> PtcCatalog:
        canonical = self.vocabulary == 1
        active_helpers = self._active_helpers()
        reserved = frozenset[str]().union(*(helper.names for helper in active_helpers))
        reserved |= self._ledger.helper_names
        if literal_blocks:
            reserved |= LITERAL_NAMES
        if self._reserve_helper_names:
            reserved |= HELPER_NAMES | self._helpers.pending
        functions = build_functions(
            nested,
            profile_names=not canonical,
            reserved_names=(reserved | {SEARCH_FUNCTION_NAME}) if canonical else reserved,
            ledger=self._ledger if canonical else None,
            routes=routes,
        )
        tools = {tool.name: tool for tool in nested}
        function_sources = {
            name: function_source(
                tools[function.tool_name], sources, routes.get(function.tool_name)
            )
            for name, function in functions.items()
        }
        # Built-ins and functions the model can also call directly always stay upfront.
        extras = [
            name
            for name, function in functions.items()
            if not is_builtin_tool(tools[function.tool_name])
            and function.tool_name not in direct_names
        ]
        extra_stub_bytes = sum(len(functions[name].stub().encode("utf-8")) for name in extras)
        search_active = (
            self.search_enabled
            and canonical
            and bool(extras)
            and (self.search_forced or extra_stub_bytes > PTC_SEARCH_EXTRA_BYTE_THRESHOLD)
        )
        deferred = frozenset(extras) if search_active else frozenset()
        stubs = render_stubs(functions, store_stubs=self._store_stubs)
        stubs += "".join(helper.stubs for helper in active_helpers)
        if search_active:
            stubs += SEARCH_STUBS
        if self.session_helpers:
            stubs += "\n" + HELPER_STUBS
        catalog = PtcCatalog(
            tool_format=tool_format,
            literal_blocks=literal_blocks,
            functions=functions,
            tools=tools,
            sources=function_sources,
            deferred=deferred,
            search_active=search_active,
            roster=(
                build_roster(
                    function_sources,
                    deferred,
                    unavailable_sources,
                    events_sources=events_sources,
                    skills_sources=skills_sources,
                )
                if search_active
                else SourceRoster()
            ),
            shared_functions=tuple(
                function.python_name
                for function in functions.values()
                if function.tool_name in direct_names
            ),
            shell_function=next(
                (
                    function
                    for name, function in functions.items()
                    if name not in deferred and _returns_shell_output(tools[function.tool_name])
                ),
                None,
            ),
            type_check_stubs=stubs,
            retired=self._ledger.retired(functions) if canonical else frozenset(),
            routes=routes,
        )
        # A newly available shell changes the instructions, so select it before deciding
        # which functions are late additions to a still-valid description.
        if baseline := self._matching_baseline(catalog):
            late = frozenset(
                name for name in functions if name not in deferred and name not in baseline.versions
            )
            if late:
                return replace(catalog, late=late)
        return catalog

    def _description_capabilities(self, catalog: PtcCatalog) -> tuple[object, ...]:
        """Freeze ordinary function changes, not the sandbox's operating instructions."""
        return (
            self.vocabulary,
            self._forget_enabled,
            catalog.search_active,
            self._file_read,
            self._file_write,
            catalog.tool_format,
            catalog.literal_blocks,
            catalog.literal_writer,
            self._settings.literal_example,
            catalog.builtin_function_name(EDIT_FILE_TOOL_NAME)
            if catalog.literal_blocks
            and catalog.tool_format == "json"
            and self._settings.literal_example == "multiline_edit"
            else None,
            self._output_guidance,
            self._result_byte_limit,
            self._settings.type_check,
            self.session_helpers,
            self._direct_shell_tool,
            catalog.shell_function,
        )

    def _matching_baseline(self, catalog: PtcCatalog) -> _DescriptionBaseline | None:
        baseline = self._sent_baseline
        if baseline and baseline.capabilities == self._description_capabilities(catalog):
            return baseline
        return None

    def _active_helpers(self) -> tuple[SandboxHelper, ...]:
        helpers: list[SandboxHelper] = []
        if self._output_guidance != "off":
            helpers.append(SHOW_HELPER)
        if self._file_read:
            helpers.append(SLICE_FILE_HELPER)
        return tuple(helpers)

    def _prelude(self, catalog: PtcCatalog) -> str:
        # Old calls stay catchable after a refresh, without advertising missing tools.
        active_helpers = self._active_helpers()
        reserved_helpers = frozenset[str]().union(*(helper.names for helper in active_helpers))
        reserved_helpers |= self._ledger.helper_names
        if self._reserve_helper_names:
            reserved_helpers |= HELPER_NAMES
        retired = catalog.retired - reserved_helpers
        unavailable = "".join(
            f"\nasync def {name}(*args, **kwargs):\n"
            f"    raise RuntimeError({unavailable_tool_message(name)!r})\n"
            for name in sorted(retired)
        )
        base = base_prelude(canonical=self.vocabulary == 1)
        return base + unavailable + "".join(helper.prelude for helper in active_helpers)

    def description_versions(self, *, use_history: bool = True) -> Mapping[str, str]:
        """Initial definitions, superseded by retained messages.

        When capabilities change, only a continuing conversation saw the old description.
        """
        baseline = self._sent_baseline if use_history else self._matching_baseline(self._catalog)
        return baseline.versions if baseline else {}

    def surface(
        self, model_tools: Sequence[Tool], *, changes: DefinitionChanges | None = None
    ) -> ToolSurface:
        """Describe ``model_tools`` (as returned by ``model_tools()``) and the sandbox functions."""
        exposed = [
            SurfaceTool(
                tool=tool,
                exposure=ToolExposure.MODEL,
                context_tokens=tool_definition_tokens(tool),
                direct_reason=self._direct_reason(tool),
            )
            for tool in model_tools
        ]
        catalog = self._catalog
        nested: list[SurfaceTool] = []
        for name, function in catalog.functions.items():
            stub = function.stub()
            tokens = estimate_tokens(stub)
            deferred = name in catalog.deferred
            late = name in catalog.late
            signature = function.signature()
            nested.append(
                SurfaceTool(
                    tool=catalog.tools[function.tool_name],
                    exposure=ToolExposure.PROGRAMMATIC,
                    context_tokens=0 if (deferred or late) else tokens,
                    python_name=function.python_name,
                    signature=signature,
                    stub=stub,
                    deferred=deferred,
                    late=late,
                    stub_tokens=tokens,
                    source=catalog.sources[name],
                    seen=(deferred or late) and changes is not None and name in changes.current,
                    changed=changes is not None and name in changes.updated,
                )
            )
        return ToolSurface(
            tools=(*exposed, *nested),
            programmatic=ProgrammaticSurface(
                tool_name=self.tool_name,
                vocabulary=self.vocabulary,
                tool_format=catalog.tool_format,
                instructions=self._instructions(),
                type_check=self._settings.type_check,
                max_duration_seconds=self._settings.max_duration_seconds,
                max_memory_mb=self._settings.max_memory_mb,
                search_active=catalog.search_active,
                retired=catalog.retired,
            ),
        )

    @property
    def vocabulary(self) -> int:
        """Zero identifies the temporary per-model profile arm, one the canonical surface."""
        return PTC_VOCABULARY_VERSION if self.function_names == "canonical" else 0

    def _instructions(self) -> str:
        return render_instructions(
            self._catalog,
            canonical=self.vocabulary == 1,
            output_guidance=self._output_guidance,
            result_byte_limit=self._result_byte_limit,
            file_read=self._file_read,
            file_write=self._file_write,
            freeform=self._catalog.tool_format == "freeform",
            direct_shell_tool=self._direct_shell_tool,
            type_check=self._settings.type_check,
            literal_guidance=self._settings.literal_example,
            session_helpers=self.session_helpers,
        )

    def _io_guidance(self, catalog: PtcCatalog) -> str:
        """Tell sandbox code that cannot do some I/O itself which functions can."""
        available = catalog.upfront + catalog.late_functions
        calls = [function.example_call() for function in available[:_MAX_HINT_EXAMPLES]]
        if catalog.search_active:
            calls.append(SEARCH_EXAMPLE_CALL)
        if not calls:
            return "No functions are available to do it."
        examples = ", ".join(f"`{call}`" for call in calls)
        return f"Check for a suitable function. Available calls include {examples}."

    def _direct_io_hint(self, detail: str, catalog: PtcCatalog) -> str:
        """Point code that tried to do I/O itself at the tool functions that can."""
        missing = {m[1].split(".")[0] for m in _MISSING_MODULE.finditer(detail)}
        if "subprocess" in missing or _OS_SYSTEM_ERROR.search(detail):
            hint = (
                "\nHint: Remove the `subprocess` import and any other unused imports. "
                if "subprocess" in missing
                else "\nHint: `os.system()` is not available in the sandbox. "
            )
            if shell := catalog.shell_function:
                return hint + f"Call `{shell.example_call()}` directly to run commands."
            if self._direct_shell_tool:
                return hint + f"Use the `{self._direct_shell_tool}` tool outside the sandbox."
            return hint + "Monty cannot launch processes itself. " + self._io_guidance(catalog)
        if not self._direct_file_io_allowed() and "PermissionError: Local filesystem" in detail:
            if os.name == "nt":
                return (
                    "\nHint: /workspace is virtual. On Windows use enabled file or shell tools "
                    "with real paths instead of Python file APIs. "
                ) + self._io_guidance(catalog)
            return (
                "\nHint: Direct filesystem access is disabled while tool approval is required. "
                "Use the permission-checked file tools instead."
            )
        unsupported = bool(missing & _IO_MODULES) or "Module `os` has no member" in detail
        if self._file_read or self._file_write:
            if not unsupported:
                return ""
            hint = (
                "\nHint: that is not available in the sandbox. Use `open()`, `pathlib.Path` "
                "(including `Path.glob`) or `os` for files."
                if self._file_read
                else "\nHint: sandbox file access is write-only."
            )
            return hint + " " + self._io_guidance(catalog) if catalog.functions else hint
        if not catalog.functions or not (unsupported or "PermissionError" in detail):
            return ""
        return "\nHint: sandbox code cannot touch files or processes itself. " + self._io_guidance(
            catalog
        )

    def unavailable_tool_hint(self, name: str) -> str | None:
        """Explain how to reach a tool the model called directly that only code can call."""
        # ptc-vocab-v0: remove legacy direct-call lookup after matched rollout.
        catalog = self._catalog
        lookup_name = name
        if self.vocabulary == 1 and name not in catalog.functions:
            lookup_name = LEGACY_FUNCTIONS.get(name, name)
        function = next(
            (
                function
                for function in catalog.functions.values()
                if lookup_name in (function.tool_name, function.python_name)
                and function.python_name not in catalog.shared_functions
            ),
            None,
        )
        if function is None:
            return None
        reason = f"`{name}` is not a direct tool; it is a function inside `{self.tool_name}`. "
        if function.python_name == catalog.literal_writer:
            example = literal_example(
                function.python_name, freeform=catalog.tool_format == "freeform"
            )
            return f"{reason}Call `{self.tool_name}` with your own path and text, e.g.:\n{example}"
        return (
            f"{reason}Call `{self.tool_name}` with code such as `r = {function.example_call()}` "
            "then `print(r)`."
        )

    def tool_meta(self) -> dict[str, Any]:
        """Display metadata for the code tool in its current input format."""
        return {
            **(_FREEFORM_TOOL_META if self._catalog.tool_format == "freeform" else PTC_TOOL_META),
            **({"literal_blocks": True} if self._catalog.literal_blocks else {}),
            PTC_VOCABULARY_META: self.vocabulary,
        }

    def _description(self) -> str:
        # A delta is appended to the conversation instead of rewriting the prompt prefix.
        # Execution, search and type checking always use the live catalog.
        catalog = self._catalog
        if baseline := self._matching_baseline(catalog):
            return baseline.description
        stubs = "\n\n".join(
            [
                *(function.stub() for function in catalog.upfront),
                *([SEARCH_STUBS.rstrip()] if catalog.search_active else []),
                self._store_stubs.rstrip(),
                *([HELPER_STUBS.rstrip()] if self.session_helpers else []),
            ]
        )
        return render_tool_description(self._instructions(), stubs=stubs)

    def tool(self) -> Tool:
        freeform = self._catalog.tool_format == "freeform"
        code_arg = _FREEFORM_CODE_ARG if freeform else "code"
        meta = self.tool_meta()
        if freeform:
            # Providers without custom tools ignore this and send the JSON schema below.
            meta[OPENAI_RESPONSES_CUSTOM_TOOL_META_KEY] = {
                "type": "custom",
                "format": {"type": "grammar", "syntax": "lark", "definition": _FREEFORM_GRAMMAR},
            }
        properties: dict[str, Any] = {
            code_arg: {
                "type": "string",
                "description": "Python source to run. Not JSON, not markdown fenced.",
            }
        }
        if (
            freeform
            and self._catalog.literal_blocks
            and self._settings.literal_example in ("multiline", "multiline_edit")
        ):
            properties[code_arg]["description"] = (
                "Python followed by optional raw literal blocks. Send as one string."
            )
        if self._catalog.literal_blocks and not freeform:
            properties["literals"] = {
                "type": "object",
                "description": (
                    "File contents, scripts or other multiline text. "
                    "Read as literals['src']; keys are not variables."
                ),
                "additionalProperties": {"type": "string"},
            }
        return Tool(
            name=self.tool_name,
            description=self._description(),
            input_schema={
                "type": "object",
                "properties": properties,
                "required": [code_arg],
                "additionalProperties": False,
            },
            meta=meta,
        )

    async def execute(
        self,
        arguments: Mapping[str, Any],
        dispatch: ToolDispatcher,
        *,
        catalog: PtcCatalog | None = None,
        parent_call_id: str | None = None,
        parent_call_started_at: float | None = None,
        cwd: str | None = None,
        on_search: SearchObserver | None = None,
        model_name: str | None = None,
    ) -> CallToolResult:
        """Run model code; nested call ids derive from ``parent_call_id`` when it is known.

        ``catalog`` is the catalogue the run uses, by default the latest; a caller that routes
        nested calls by a catalogue's ``routes`` passes the one it captured. ``cwd`` is the
        tools' working directory, against which sandbox code resolves relative file paths; it
        must be an absolute POSIX path. Windows uses a virtual cwd instead; only routed
        tools see the host workspace. ``on_search`` observes ``search_tools`` calls, which
        the runtime answers itself rather than dispatching. Nested offsets use the caller's
        ``time.perf_counter()`` start, or the script start when not supplied.
        """
        catalog = self._catalog if catalog is None else catalog
        searched: set[str] = set()

        def observe(call_id: str, kwargs: dict[str, Any], match: ToolSearchResult) -> None:
            searched.update(name for name, _ in visible_signatures(match.text))
            if on_search is not None:
                on_search(call_id, kwargs, match)

        result = await self._execute(
            arguments,
            dispatch,
            catalog=catalog,
            parent_call_id=parent_call_id,
            parent_call_started_at=parent_call_started_at,
            cwd="/workspace" if os.name == "nt" else cwd,
            on_search=observe,
            model_name=model_name,
        )
        result.meta = {
            **(result.meta or {}),
            PTC_VOCABULARY_META: self.vocabulary,
            DEFINITION_VERSIONS_META: result_versions(catalog, result.content, searched)
            if searched
            else {},
        }
        return result

    async def _execute(
        self,
        arguments: Mapping[str, Any],
        dispatch: ToolDispatcher,
        *,
        catalog: PtcCatalog,
        parent_call_id: str | None,
        parent_call_started_at: float | None,
        cwd: str | None,
        on_search: SearchObserver | None,
        model_name: str | None,
    ) -> CallToolResult:
        """Execute validated code and collect nested calls."""
        # Accept both input formats: history can contain calls made before a model switch.
        freeform = "code" not in arguments and (
            _FREEFORM_CODE_ARG in arguments or catalog.tool_format == "freeform"
        )
        code_arg = _FREEFORM_CODE_ARG if freeform else "code"
        values: dict[str, str] = {}
        if catalog.literal_blocks:
            try:
                code, values = decode_literals(arguments, default_field=code_arg)
            except ValueError as exc:
                return _error_result(f"{exc} The code was NOT executed.")
        else:
            code = arguments.get(code_arg)
            if not isinstance(code, str) or not code.strip():
                return _error_result(f"`{code_arg}` must be a non-empty string of Python source.")

        from pydantic_monty import (
            MontyCrashedError,
            MontyError,
            MontyRuntimeError,
            MontySyntaxError,
            MontyTypingError,
        )

        generation = self._helpers
        epoch = self._helper_epoch
        async with self._lock:
            if self.helper_preview and (
                generation is not self._helpers or epoch != self._helper_epoch
            ):
                return _error_result("Session changed before execution. The cell was NOT executed.")
            try:
                literal, stored_exec = (
                    inspect_stored_exec(code, self._store, literal_blocks=catalog.literal_blocks)
                    if self._settings.type_check and self.vocabulary == 1
                    else (None, None)
                )
            except ValueError as exc:
                return _error_result(f"Helper check failed; the code was NOT executed.\n{exc}")
            prelude = self._prelude(catalog)
            self._executions += 1
            stats = _ExecutionStats(media_function=catalog.attach_media_function)
            output = _PrintedOutput()
            started = time.perf_counter()
            calls = _NestedCalls(
                dispatch,
                stats,
                call_prefix=(
                    f"{parent_call_id}{NESTED_PTC_CALL_SEPARATOR}"
                    if parent_call_id
                    else f"ptc-{self._executions}-"
                ),
                offset_origin=started if parent_call_started_at is None else parent_call_started_at,
                owner=asyncio.current_task() if self.helper_preview else None,
            )
            from fast_agent.ptc.files import SandboxFilesystem

            files = SandboxFilesystem(
                read=self._file_read,
                write=self._file_write,
                environ=self._environment() if self._environment else None,
                check_active=calls.check_active if self.helper_preview else None,
            )
            dispatches = calls.tasks
            lookup: dict[str, Callable[..., Any]] = {
                name: self._host_function(function, calls)
                for name, function in catalog.functions.items()
            }
            if catalog.search_active:
                lookup[SEARCH_FUNCTION_NAME] = _search_function(
                    catalog, calls, on_search, byte_limit=self._result_byte_limit
                )
            cell = HelperCell(
                self._executions, model_name.partition("?")[0][:120] if model_name else None
            )
            lookup.update(
                self._store.functions(literal=literal, cell=cell, allow_forget=self._forget_enabled)
            )
            plan: HelperPlan | None = None

            def record_helpers(result: CallToolResult | None) -> None:
                if not plan or not (plan.selected or plan.forgotten):
                    return
                if generation is not self._helpers or epoch != self._helper_epoch:
                    return
                ok = result is not None and not result.is_error
                if ok and (plan.edits or plan.forgotten):
                    generation.commit(plan, cell, self._store.helpers)
                    self._helper_provider = self._provider
                else:
                    plan.observe(cell, self._store.helpers, cell_ok=ok)
                if (ok and (plan.saved or plan.forgotten)) or plan.entered != {}:
                    self._store.update_functions(
                        generation.checkpoint(
                            self._store.helpers, cell.number, self._helper_provider
                        )
                    )
                metadata = plan.metadata(committed=ok)
                trace.note("ptc.helpers", **metadata, cell_ok=ok)
                if result is not None:
                    result.meta = {
                        **(result.meta or {}),
                        HELPERS_META: {**metadata, "epoch": epoch},
                    }

            def name_hints(detail: str, *, ran: bool = False) -> str:
                undefined = undefined_names(detail, ran=ran)
                if catalog.literal_blocks and (undefined & values.keys() or "literal" in undefined):
                    return "\nHint: Literal keys are not variables. Use `literals['src']`."
                return self._name_hints(undefined, catalog)

            def failed(detail: str) -> CallToolResult:
                result = self._failure(detail, output, stats, started, catalog)
                record_helpers(result)
                return result

            try:
                trace.canonical("script_exec", language="python", source=code)
                if self.helper_preview:
                    self._active_helper_cell = calls
                if self.session_helpers:
                    try:
                        plan = generation.plan(code, self._helper_environment(catalog), stored_exec)
                        # A queued call captured its catalogue before taking the lock.
                        # Check the live ledger too, then reserve before yielding.
                        for name in plan.edits:
                            if self._catalog.literal_blocks and name in LITERAL_NAMES:
                                raise ValueError(f"`{name}` is reserved for call-local text.")
                            if self._ledger.assigned(name) or name in self._catalog.functions:
                                raise ValueError(
                                    f"`{name}` is reserved by a tool. Choose a different name."
                                )
                    except ValueError as exc:
                        return _error_result(
                            f"Helper check failed; the code was NOT executed.\n{exc}"
                        )
                    generation.pending.update(plan.edits)
                    lookup.update(
                        helpers=plan.helpers,
                        helper_source=plan.helper_source,
                        forget_helper=plan.forget_helper,
                    )
                if self.helper_preview:
                    for name in (STORE_FUNCTION_NAMES | HELPER_NAMES) & lookup.keys():
                        lookup[name] = calls.guard(lookup[name])
                async with await self._checkout(catalog) as session:
                    await session.feed_run(prelude)
                    try:
                        value = await self._feed(
                            session,
                            code,
                            lookup,
                            output,
                            files,
                            cwd,
                            stored_exec,
                            cell,
                            plan,
                            calls,
                            inputs={"literals": values} if catalog.literal_blocks else None,
                        )
                    except Exception:
                        # A failed gather can leave sibling tools running. Settle them before
                        # reporting completed side effects and copying nested result metadata.
                        await asyncio.gather(*dispatches, return_exceptions=True)
                        raise
                    await asyncio.gather(*dispatches, return_exceptions=True)
            except asyncio.CancelledError:
                for task in list(dispatches):
                    task.cancel()
                await asyncio.gather(*dispatches, return_exceptions=True)
                record_helpers(None)
                raise
            except MontyTypingError as exc:
                # The type checker also reports syntax errors, mixed with errors they cause.
                detail = exc.display()
                if plan and plan.checking_declarations:
                    detail = plan.diagnostic(detail)
                report = (
                    self._describe_syntax_error(code, catalog, freeform=freeform)
                    if "invalid-syntax" in detail
                    else None
                )
                if report is not None:
                    return _syntax_error_result(_with_notes(exc, report))
                return _error_result(
                    "Type check failed; the code was NOT executed. Fix it and retry.\n"
                    + _with_notes(exc, detail)
                    + self._error_hints(detail, catalog)
                    + _argument_type_hints(detail, catalog)
                    + name_hints(detail)
                    + (
                        "\nHint: For repeated code, start the cell with @persist above the definition "
                        "instead of reloading source. No store or tool call ran."
                        if plan and "exec(" in code and undefined_names(detail)
                        else ""
                    )
                )
            except MontySyntaxError as exc:
                report = (
                    self._describe_syntax_error(code, catalog, freeform=freeform, error=exc)
                    or exc.display()
                )
                if plan and plan.checking_declarations:
                    report = plan.diagnostic(report)
                return _syntax_error_result(_with_notes(exc, report))
            except MontyRuntimeError as exc:
                detail = _with_notes(exc, exc.display())
                if plan and plan.selected:
                    detail = plan.diagnostic(detail)
                if plan and (plan.edits or plan.forgotten):
                    detail += (
                        "\nHelper changes were not saved. Earlier effects were not rolled back."
                    )
                return failed(
                    detail + self._error_hints(detail, catalog) + name_hints(detail, ran=True)
                )
            except MontyCrashedError as exc:
                return failed(f"{exc}\nThe sandbox crashed.")
            except MontyError as exc:
                return failed(str(exc))
            finally:
                calls.closed = True
                self._active_helper_cell = None
                try:
                    await files.close()
                finally:
                    generation.pending.clear()

            receipt = ""
            if plan and (generation is not self._helpers or epoch != self._helper_epoch):
                return self._failure(
                    "Session changed; helper changes were discarded. Do not repeat earlier effects.",
                    output,
                    stats,
                    started,
                    catalog,
                )
            if plan and (plan.edits or plan.forgotten):
                receipt = generation.receipt(plan, self._helper_environment(self._catalog))
            try:
                result = self._success(value, output, stats, started, catalog, receipt)
            except (ValueError, OverflowError, RecursionError) as exc:
                return failed(
                    f"Could not render the result: {exc}"
                    + ("\nHelper changes were not saved." if receipt else "")
                )
            record_helpers(result)
            return result

    def _describe_syntax_error(
        self,
        code: str,
        catalog: PtcCatalog,
        *,
        freeform: bool,
        error: MontySyntaxError | None = None,
    ) -> str | None:
        text_hint = ""
        if catalog.literal_blocks:
            text_hint = (
                "For embedded text use `literals['src']` and put raw text last under `# %% literal:src`."
                if freeform
                else "For embedded text use `literals['src']` and send `literals` beside `code`."
            )
            # Monty's nesting guard also scans inside strings. Avoid echoing a
            # potentially huge source line or reparsing the rejected program.
            if error is not None and error.display("msg") == _NESTING_ERROR:
                frames = error.traceback()
                where = f" (line {frames[-1].line})" if frames else ""
                return (
                    f"{error.display('type-msg')}{where}\n"
                    f"Text inside a string can also trigger this check. {text_hint}"
                )
        report = describe_syntax_error(
            code, direct_functions=catalog.shared_functions, text_hint=text_hint
        )
        if report is not None and _GATHER_BRACKETS.search(report) and "gather(*[" in code:
            report += _GATHER_HINT
        return report

    def _error_hints(self, detail: str, catalog: PtcCatalog) -> str:
        return self._direct_io_hint(detail, catalog) or _sandbox_gap_hint(detail, catalog)

    def _name_hints(self, undefined: set[str], catalog: PtcCatalog) -> str:
        """Explain renamed functions and inactive search."""
        # ptc-vocab-v0: remove undefined-name hints after matched rollout.
        legacy = legacy_name_hint(undefined, catalog.functions) if self.vocabulary == 1 else ""
        if self.helper_preview and not self.session_helpers and undefined:
            return legacy + (
                "\nHint: Session helpers are inactive in this model or provider context. "
                "Use a cell-local definition or switch back to a compatible context."
            )
        if SEARCH_FUNCTION_NAME in undefined and not catalog.search_active:
            return legacy + (
                f"\nHint: `{SEARCH_FUNCTION_NAME}` is not active because all available functions "
                f"are already listed in `{PTC_TOOL_NAME}`."
            )
        return legacy

    @property
    def store(self) -> SandboxStore:
        """Values sandbox code keeps between runs; sessions persist and restore it."""
        return self._store

    def mark_description_sent(self) -> None:
        """Freeze the upfront function set once ``exec_sandbox`` is sent to the model.

        Functions added later in the conversation stay out of the description (preserving the
        prompt prefix cache) and are announced via ``<fastagent:tool-definitions>`` instead.
        A capability change (including search mode) captures a new baseline.
        """
        if self.vocabulary != 1 or not self._catalog_built:
            return
        catalog = self._catalog
        if self._matching_baseline(catalog) is not None:
            return
        self._sent_baseline = _DescriptionBaseline(
            description=self._description(),
            versions={
                function.python_name: definition_version(catalog.tools[function.tool_name])
                for function in catalog.upfront
            },
            capabilities=self._description_capabilities(catalog),
        )

    def reset_description_baseline(self) -> None:
        """Allow the next request to capture a fresh ``exec_sandbox`` description baseline."""
        self._sent_baseline = None
        if self._catalog.late:
            self._catalog = replace(self._catalog, late=frozenset())

    def reset_conversation(self) -> None:
        """Forget what earlier runs of this conversation kept: stored values, media and names."""
        self._store.clear()
        self._media.clear()
        self._ledger.clear()
        self._warned_literal_conflict = False
        self.reset_description_baseline()
        # The tools are unchanged; only names from earlier in the conversation are forgotten.
        self._catalog = replace(self._catalog, retired=frozenset())

    async def close(self) -> None:
        await self._pool_stack.aclose()
        self._pool = None

    def _direct_reason(self, tool: Tool) -> str | None:
        """Return why ``tool`` stays directly callable, or None when only code can call it."""
        if tool.name == self.tool_name:
            return None
        pattern = _matching_pattern(tool, self._direct_patterns)
        if pattern is not None:
            return f'ptc.direct_tools "{pattern}"'
        if _matching_pattern(tool, self._settings.nested_tools) is not None:
            return None
        expose = tool_ptc_options(tool).get("expose")
        if expose == "direct":
            return "declared by tool"
        if expose == "both":
            return "declared by tool; also callable from code"
        return None

    def _is_nested(self, tool: Tool) -> bool:
        """Return whether sandbox code can call ``tool``; ``ptc.direct_tools`` excludes it."""
        if tool.name == self.tool_name:
            return False
        if _matching_pattern(tool, self._direct_patterns) is not None:
            return False
        if _matching_pattern(tool, self._settings.nested_tools) is not None:
            return True
        return tool_ptc_options(tool).get("expose", "nested") in {"nested", "both"}

    def _host_function(
        self, function: PtcFunction, calls: _NestedCalls
    ) -> Callable[..., Awaitable[Any]]:
        async def call(*args: Any, **kwargs: Any) -> Any:
            if args:
                raise TypeError(f"{function.python_name}() accepts keyword arguments only")
            result = await calls.call(
                function.tool_name,
                function.bind_arguments(kwargs),
                function_name=function.python_name,
            )
            return tool_result_to_value(
                result,
                self._media,
                name=function.python_name,
                unwrap_result=function.unwrap_result,
            )

        return call

    async def _checkout(self, catalog: PtcCatalog) -> AsyncMontySession:
        """Each checkout starts without any interpreter state from a previous call."""
        if self._pool is None:
            from pydantic_monty import AsyncMonty

            self._pool = await self._pool_stack.enter_async_context(
                AsyncMonty(min_processes=1, max_processes=2)
            )
        stubs = catalog.type_check_stubs
        if catalog.literal_blocks:
            stubs += "\nliterals: dict[str, str]\n"
        return self._pool.checkout(
            script_name="ptc.py",
            type_check=self._settings.type_check,
            type_check_stubs=stubs if self._settings.type_check else None,
            type_check_format="concise",
            limits={
                "max_feed_duration_secs": self._settings.max_duration_seconds,
                "max_memory": self._settings.max_memory_mb * 1024 * 1024,
                "max_suspensions": _MAX_SUSPENSIONS,
            },
        )

    async def _feed(
        self,
        session: AsyncMontySession,
        code: str,
        lookup: dict[str, Callable[..., Any]],
        output: _PrintedOutput,
        files: SandboxFilesystem,
        cwd: str | None,
        stored_exec: StoredExec | None,
        cell: HelperCell,
        plan: HelperPlan | None,
        calls: _NestedCalls,
        *,
        inputs: dict[str, dict[str, str]] | None,
    ) -> Any:
        from pydantic_monty import MontyRuntimeError, MontySyntaxError, MontyTypingError

        async def run(script: str, *, skip_type_check: bool = False) -> Any:
            if plan and plan.counter:
                plan.entered = None
            try:
                value = await session.feed_run(
                    script,
                    inputs=inputs,
                    external_lookup=lookup,
                    print_callback=output.append,
                    os=files,
                    cwd=cwd,
                    skip_type_check=skip_type_check,
                )
            except MontyRuntimeError:
                # A helper can have been entered even if it or its caller later raised.
                if plan and plan.counter:
                    await plan.measure(session)
                raise
            if plan and plan.counter:
                await plan.measure(session)
            return value

        if plan and plan.selected:
            # The whole dependency closure in one checked feed. No external,
            # filesystem or print callbacks, and never execute a decorator.
            plan.checking_declarations = True
            await session.feed_run(plan.source)
            plan.checking_declarations = False
            code = plan.caller
            if not code.strip():
                return None
        if not stored_exec or not (plan and plan.strict):
            try:
                return await run(code)
            except MontyTypingError as exc:
                detail = exc.display()
                if not stored_exec or stored_exec.name not in undefined_names(detail):
                    if (plan and plan.strict) or not _only_false_positives(detail, code):
                        raise
                    return await run(code, skip_type_check=True)

        # No caller has run. With native helpers, never run the original exec.
        # Define the function without callbacks, then check the entire caller.
        try:
            await session.feed_run(stored_exec.source)
        except (MontyTypingError, MontySyntaxError, MontyRuntimeError) as exc:
            exc.add_note(f"In stored definition of `{stored_exec.name}`:")
            raise
        loader = self._store.checked_loader(stored_exec.key, stored_exec.source, cell=cell)
        lookup["load"] = calls.guard(loader) if self.helper_preview else loader
        return await run(stored_exec.caller)

    def _success(
        self,
        value: Any,
        output: _PrintedOutput,
        stats: _ExecutionStats,
        started: float,
        catalog: PtcCatalog,
        receipt: str = "",
    ) -> CallToolResult:
        sections = [_header("completed", stats, started)]
        if receipt:
            sections.append(receipt)
        printed = output.render()
        if printed:
            sections.append(f"Output:\n{printed}")
        if value is not None:
            sections.append(f"Result:\n{render_value(value)}")
        if (
            not receipt
            and not printed
            and value is None
            and not stats.running
            and not stats.media_staged
        ):
            sections.append("(no output; print() values or end with an expression)")
        if _UNAWAITED_CALL.search("\n".join(sections)):
            sections.append(
                "Note: a function call was not awaited, so its result was lost (the call still "
                "ran). Use `r = await name(...)`."
            )
        if stats.running:
            sections.append(_running_note(stats, catalog))
        media = self._media.referenced(value)
        if media:
            sections.append(f"Attached {len(media)} media item(s) referenced by the result.")
        content: list[ContentBlock] = [TextContent(type="text", text="\n".join(sections))]
        result = SandboxResult(
            content=[*content, *media], section_lengths=tuple(map(len, sections))
        )
        _add_nested_metadata(result, stats)
        return result

    def _failure(
        self,
        detail: str,
        output: _PrintedOutput,
        stats: _ExecutionStats,
        started: float,
        catalog: PtcCatalog,
    ) -> CallToolResult:
        sections = [_header("failed", stats, started)]
        printed = output.render()
        if printed:
            sections.append(f"Output before the error:\n{printed}")
        if stats.completed:
            completed = ", ".join(
                f"{name} ×{count}" if count > 1 else name
                for name, count in Counter(stats.completed).items()
            )
            sections.append(f"Calls that completed (avoid repeating side effects): {completed}")
        sections.append(f"Error:\n{detail}")
        if stats.running:
            sections.append(_running_note(stats, catalog))
        result = _error_result("\n".join(sections))
        result.section_lengths = tuple(map(len, sections))
        _add_nested_metadata(result, stats)
        return result


def _running_note(stats: _ExecutionStats, catalog: PtcCatalog) -> str:
    """Name the commands the shell returned before they finished: their output is partial."""
    count = len(stats.running)
    noun, pronoun = ("command", "it") if count == 1 else ("commands", "them")
    header = (
        f"Note: {count} {noun} returned while still running, so the output this script "
        f"saw from {pronoun} is incomplete:"
    )
    lines = [header]
    lines.extend(
        f"- {process_id}: `{summarize_command(command)}`" if command else f"- {process_id}"
        for process_id, command in stats.running.items()
    )
    process_id = next(iter(stats.running))
    wait = _process_wait_call(process_id, catalog)
    how = f"Wait for {pronoun} with `{wait}`" if wait else f"Wait for {pronoun}"
    lines.append(
        f"{how}, or pass `check=True` to make a command wait until it finishes. "
        "Foreground commands still running when the session ends are terminated; "
        "relaunch servers, daemons, or VMs that must survive session exit with `background=True`."
    )
    return "\n".join(lines)


def _process_wait_call(process_id: str, catalog: PtcCatalog) -> str | None:
    for function in catalog.functions.values():
        name = function.tool_name.casefold()
        if name == PROCESS_TOOL_NAME:
            return f'await {function.python_name}(action="wait", process_id="{process_id}")'
        if name == POLL_PROCESS_TOOL_NAME:
            return f'await {function.python_name}(process_id="{process_id}")'
    return None


_EXPECTED_FOUND = re.compile(r"Expected `(.+?)`, found `(.+?)`$", re.MULTILINE)
_TYPED_DICT_KEY_ERROR = re.compile(
    r"\[(?:invalid-key|missing-typed-dict-key|unknown-typed-dict-constructor-key)\]|on TypedDict `"
)
_INLINE_ARGUMENTS_HINT = (
    "\nHint: write Literal and dict arguments inline in the call. "
    "Use explicit dict keys; values can be variables of the expected type."
)


def _argument_type_hints(detail: str, catalog: PtcCatalog) -> str:
    """Name the keys of rejected dict arguments; point non-literal arguments at inline values.

    The checker names a dict parameter's private TypedDict but not its keys, and rejects a
    variable holding a valid value because its inferred type is wider than a Literal/TypedDict.
    """
    mismatches = _EXPECTED_FOUND.findall(detail)
    rejected = [
        (function, typed)
        for function in catalog.functions.values()
        for typed in function.typed_dicts
        if f"TypedDict `{typed.name}`" in detail
        or any(
            re.search(rf"\b{re.escape(typed.name)}\b", expected) and "dict[" in found
            for expected, found in mismatches
        )
    ]
    shapes: dict[tuple[str, str], list[str]] = {}
    for function, typed in rejected:
        shapes.setdefault((function.python_name, typed.path), []).append(typed.shape)
    hints = "".join(
        f"\nHint: `{path}` of `{name}` takes {' | '.join(options)}."
        for (name, path), options in shapes.items()
    )
    names = [
        typed.name for function in catalog.functions.values() for typed in function.typed_dicts
    ]
    # A variable may have lost the Literal or TypedDict information needed by the checker.
    widened = not _TYPED_DICT_KEY_ERROR.search(detail) and any(
        any(marker in expected and marker not in found for marker in ("Literal[", *names))
        for expected, found in mismatches
    )
    return hints + (_INLINE_ARGUMENTS_HINT if widened else "")


def _sandbox_gap_hint(detail: str, catalog: PtcCatalog) -> str:
    """Explain unsupported sandbox operations without inventing tools."""
    if detail.rstrip().endswith("cannot suspend in this synchronous context"):
        if "NotImplementedError: OS function " in detail:
            return (
                "\nHint: Move the OS operation into a `for` loop outside generators "
                "or callbacks. For line counts use `len(f.readlines())`; "
                "break early for `any` or `all`. "
                "Check for earlier side effects before continuing."
            )
        if "NotImplementedError: external function " in detail:
            return (
                "\nHint: For independent calls, build a list before unpacking: "
                "`await asyncio.gather(*list(gen()))` or "
                "`await asyncio.gather(*[f(x) for x in items])`. "
                "Check which calls completed; do not repeat them."
            )
    if (
        "gather() does not yet support keyword arguments" in detail
        or "error[unknown-argument] Argument `return_exceptions` does not match any known "
        "parameter of function `gather`"
        in detail
    ):
        return (
            "\nHint: `asyncio.gather()` does not accept `return_exceptions=`; wrap each "
            "awaitable with `settle(...)` instead: "
            "`await asyncio.gather(*[settle(f(...)) for ...])`."
        )
    if (
        "async with" in detail
        or "has no member `Semaphore`" in detail
        or "no attribute 'Semaphore'" in detail
    ):
        return (
            "\nHint: `async with` and `asyncio.Semaphore` are not supported in the sandbox; "
            "throttle concurrency by batching calls into chunks with `asyncio.gather(...)`."
        )
    if "has no attribute 'home'" in detail or "has no member `home`" in detail:
        return (
            "\nHint: `Path.home()` is not supported in the sandbox; use "
            '`pathlib.Path(os.path.expanduser("~"))` instead.'
        )
    if "'PosixPath' object has no attribute 'expanduser'" in detail:
        return (
            "\nHint: When HOME is available, replace `path.expanduser()` with "
            "`pathlib.Path(os.path.expanduser(str(path)))`."
        )
    if "exclusive creation mode is not supported" in detail:
        hint = '\nHint: `open(..., "x")` is not supported in the sandbox.'
        if editor := catalog.builtin_function_name(EDIT_FILE_TOOL_NAME):
            hint += (
                " To create a text file without overwriting an existing file, use "
                f"`await {editor}(path=path, new_string=content)`."
            )
        return hint
    shell = catalog.shell_function
    fallback = f" or run a script via `{python_example(catalog)}`" if shell is not None else ""
    if "LookupError: unknown encoding:" in detail:
        return f"\nHint: Check the encoding name{fallback}."
    syntax_match = _MONTY_UNSUPPORTED_SYNTAX.search(detail)
    if syntax_match is not None:
        construct = syntax_match.group(1).strip().rstrip(".")
        return f"\nHint: Monty does not support {construct}; rewrite without it{fallback}."
    if _MONTY_UNSUPPORTED_SUBCLASS.search(detail) is not None:
        return (
            "\nHint: Monty only supports inheriting from user-defined classes, `object` or `type`; "
            f"use composition{fallback}."
        )
    mod_match = _MISSING_MODULE.search(detail)
    if mod_match is None:
        return ""
    mod_name = mod_match.group(1).split(".")[0]
    sources = {s.casefold(): s for s in catalog.sources.values()}
    if mod_name.casefold() in sources:
        src = sources[mod_name.casefold()]
        if catalog.search_active:
            return (
                f"\nHint: `{mod_name}` is a tool source, not an importable module. "
                f'Discover its functions with `await search_tools(server="{src}")` '
                "and call them directly with `await`."
            )
        return (
            f"\nHint: `{mod_name}` is a tool source, not an importable module. "
            "Call its pre-bound functions directly with `await`."
        )
    hint = "\nHint: the sandbox's Python lacks this module; only the listed imports are available."
    if catalog.shell_function is not None:
        hint += (
            " Run code that needs it with the system Python: write it to a file and run "
            f"`{python_example(catalog)}`."
        )
    return hint


def _search_function(
    catalog: PtcCatalog, calls: _NestedCalls, on_search: SearchObserver | None, *, byte_limit: int
) -> Callable[..., Awaitable[str]]:
    """The host side of ``search_tools``: answered from ``catalog``, recorded like a call.

    ``byte_limit`` is how much of the run's result the model sees. Sibling calls within one
    ``exec_sandbox`` execution share per-cell deduplication and byte-budget state.
    """
    cell_state = CellSearchState()

    async def call(*args: Any, **kwargs: Any) -> str:
        if args:
            raise TypeError(f"{SEARCH_FUNCTION_NAME}() accepts keyword arguments only")
        with (
            calls.timed_call(SEARCH_FUNCTION_NAME, kwargs) as (call_id, record),
            trace.action(call_id, SEARCH_FUNCTION_NAME, arguments=kwargs) as receipt,
        ):
            result = run_tool_search(
                catalog, **kwargs, byte_limit=byte_limit, cell_state=cell_state
            )
            if trace.enabled():
                trace.canonical(
                    "resource_discovery", query=kwargs.get("query") or "", types=["tool"]
                )
                receipt(CallToolResult(content=[TextContent(type="text", text=result.text)]))
        record.update(status="completed", is_error=False)
        calls.stats.completed.append(SEARCH_FUNCTION_NAME)
        if on_search is not None:
            # Displaying the search must never fail the sandbox code that made it.
            with suppress(Exception):
                on_search(call_id, dict(kwargs), result)
        return result.text

    return call


def _returns_shell_output(tool: Tool) -> bool:
    """Whether sandbox code gets a shell command's stdout and stderr from ``tool``."""
    returns = tool_ptc_options(tool).get("returns")
    properties = returns.get("properties") if isinstance(returns, Mapping) else None
    return isinstance(properties, Mapping) and {"stdout", "stderr"} <= properties.keys()


_CHECKER_ERROR = re.compile(r"ptc\.py:([1-9]\d*):([1-9]\d*): error\[([\w-]+)\] (.+)")
_UNION_ATTRIBUTE = re.compile(r"Attribute `[^`]+` is not defined on `.+` in union `.+`")
_INFERRED_SHAPE_ERRORS = {"not-subscriptable", "not-iterable", "unsupported-operator"}
_STRING_LITERALS = ('Literal["', 'list[Literal["')
_WIDENED_STRINGS = frozenset({"str", "list[str]", "Unknown", "Any"})
_INFERRED_DYNAMIC_TYPE = re.compile(r"\b(?:Unknown|Any)\b| \| ")
_QUOTED_STRING = re.compile(r"""(["'])(?:\\.|(?!\1)[^\\])*\1""")


def _inline_mappings(code: str) -> set[tuple[int, int]]:
    """Locate ** arguments with explicit keys, not **kwargs, merges or comprehensions."""
    return {
        (node.lineno, node.col_offset)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.keyword)
        and node.arg is None
        and isinstance(node.value, ast.Dict)
        and all(isinstance(key, ast.Constant) for key in node.value.keys)
    }


def _only_false_positives(diagnostics: str, code: str) -> bool:
    """Allow one unchecked run only if every pre-execution diagnostic qualifies.

    A missing attribute on one alternative (e.g. Match | None) can work at
    runtime. An attribute absent from the entire type must still block the run.
    Parse complete concise diagnostics, not error codes embedded in a literal.
    """
    lines = code.split("\n")
    try:
        inline = (
            _inline_mappings(code)
            if "**" in code and "invalid-argument-type" in diagnostics
            else set()
        )
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    errors = diagnostics.splitlines()
    for error in errors:
        match = _CHECKER_ERROR.fullmatch(error)
        if not match:
            return False
        line, column, kind, detail = match.groups()
        if kind == "missing-union-attribute" and _UNION_ATTRIBUTE.fullmatch(detail):
            continue
        if kind in _INFERRED_SHAPE_ERRORS:
            continue
        if kind != "invalid-argument-type":
            return False
        if detail.startswith("Method `__getitem__`"):
            continue
        if not _unknowable_argument(detail, lines, int(line), int(column), inline):
            return False
    return bool(errors)


def _unknowable_argument(
    detail: str, lines: list[str], line: int, column: int, inline: set[tuple[int, int]]
) -> bool:
    # Ignore quoted contents such as "Any" and "a | b" only for retry decisions.
    match = _EXPECTED_FOUND.search(_QUOTED_STRING.sub(r"\1\1", detail))
    if match is None:
        return False
    expected, found = match.groups()
    if _INFERRED_DYNAMIC_TYPE.search(found):
        return True
    # A named mapping's value can be compared with an omitted parameter.
    # Trust literal mismatches only if the unpack supplies explicit keys.
    index, offset = line - 1, column - 1
    if index < len(lines) and lines[index].startswith("**", offset):
        # Monty counts characters; the Python AST counts UTF-8 bytes.
        position = (line, len(lines[index][:offset].encode()))
        return position not in inline or (found != "None" and "Literal[" not in found)
    return expected.startswith(_STRING_LITERALS) and found in _WIDENED_STRINGS


def _matching_pattern(tool: Tool, patterns: Sequence[str]) -> str | None:
    return next((pattern for pattern in patterns if fnmatch.fnmatchcase(tool.name, pattern)), None)


def _started_call_record(call_id: str, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    # Tool arguments cross an untyped boundary. JSON round-tripping both detaches nested
    # mutable values and ensures the audit metadata can be persisted/exported.
    record: dict[str, Any] = {
        "id": call_id,
        "tool": tool_name,
        "arguments": None,
        "is_error": None,
        "status": "in_flight",
    }
    try:
        record["arguments"] = json.loads(json.dumps(arguments, allow_nan=False))
    except (TypeError, ValueError, RecursionError):
        # Do not change dispatch behavior or stringify arbitrary objects into the trace.
        record["arguments_error"] = "not_json_serializable"
    return record


def _call_record(call_id: str, tool_name: str, result: CallToolResult) -> dict[str, Any]:
    record: dict[str, Any] = {"id": call_id, "tool": tool_name, "is_error": result.is_error}
    meta = result.meta or {}
    record.update({key: meta[key] for key in _CARRIED_RESULT_META if key in meta})
    return record


def _add_nested_metadata(result: CallToolResult, stats: _ExecutionStats) -> None:
    add_url_elicitation_required_payloads(result, stats.url_elicitations)
    result.meta = {**(result.meta or {}), FAST_AGENT_PTC_CALLS: stats.calls}


def _header(status: str, stats: _ExecutionStats, started: float) -> str:
    elapsed = time.perf_counter() - started
    calls = len(stats.completed) + len(stats.failed)
    failed = f", {len(stats.failed)} failed" if stats.failed else ""
    header = f"Script {status} in {elapsed:.2f}s ({calls} call{'' if calls == 1 else 's'}{failed})"
    media_failed = stats.failed.count(stats.media_function) if stats.media_function else 0
    if stats.media_staged or media_failed:
        header += f"\nMedia: {stats.media_staged} staged for next turn"
        if media_failed:
            header += f"; {media_failed} failed"
        header += "."
    return header


def _with_notes(exc: Exception, detail: str) -> str:
    """Monty's display() omits the stored-definition context added by _feed."""
    return "\n".join([*getattr(exc, "__notes__", ()), detail])


def _syntax_error_result(report: str) -> CallToolResult:
    if _NESTING_ERROR in report:
        report += "\nHint: Split deeply nested expressions into smaller steps."
    return _error_result("Syntax error; the code was NOT executed.\n" + report)


def _error_result(text: str) -> SandboxResult:
    return SandboxResult(content=[TextContent(type="text", text=text)], is_error=True)
