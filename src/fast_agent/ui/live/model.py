"""Causal session activity store, PTC cell models, inference metrics, and elicitation contracts."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from fast_agent.core.logging.logger import get_logger
from fast_agent.human_input.elicitation_validation import (
    ElicitationFieldSpec as ElicitationFieldSpec,  # noqa: TC001
)
from fast_agent.llm.turn_summary import DelegatedReceiptEntry as DelegatedReceiptEntry  # noqa: TC001
from fast_agent.ptc.transcript import ToolSearchSummary as ToolSearchSummary  # noqa: TC001
from fast_agent.ui.live.hc_parser import (
    HcCommandKind as HcCommandKind,
)
from fast_agent.ui.live.hc_parser import (
    ParsedHcCommand as ParsedHcCommand,
)
from fast_agent.ui.live.hc_parser import (
    parse_hc_shell_commands as parse_hc_shell_commands,
)
from fast_agent.ui.tool_previews import FileEditPreview as FileEditPreview  # noqa: TC001

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Callable, Sequence

    from rich.text import Text

    from fast_agent.llm.provider_types import Provider
    from fast_agent.llm.reasoning_effort import ReasoningEffortSetting
    from fast_agent.llm.response_telemetry import RequestTimingCapture
    from fast_agent.mcp.aggregator_status import ServerStatus
    from fast_agent.mcp.background_wake import BackgroundWake
    from fast_agent.mcp.stdio_startup import StdioStartupProgress
    from fast_agent.ptc.helper_history import HelperSummary
    from fast_agent.session.format import SessionVersion
    from fast_agent.ui.live.keymap_spec import InspectorTab

type SteeringChoice = Literal["steer", "queue"]

type TurnKind = Literal["user", "command", "wake", "peer"]

type SheetKind = Literal["user", "nested", "blocking"]

type LivePhase = Literal[
    "idle",
    "sending",
    "thinking",
    "scripting",
    "running",
    "waiting",
    "responding",
    "compacting",
    "done",
    "error",
]

type ChildCallState = Literal["queued", "running", "completed", "failed", "cancelled"]
type SandboxCellState = Literal[
    "streaming_code",
    "executing",
    "waiting_human",
    "completed",
    "failed",
    "cancelled",
]
type ToolVerb = Literal[
    "read",
    "edit",
    "write",
    "run",
    "search",
    "fetch",
    "call",
    "delegate",
    "skill",
    "start",
    "wait",
    "stop",
]


@dataclass(slots=True)
class CopyArtifact:
    """Pure, chrome-free payload selectable or copyable from a transcript block."""

    item_id: str
    kind: Literal[
        "script",
        "code_fence",
        "prose",
        "output",
        "command",
        "diff",
        "patch",
        "session",
        "peer",
        "error",
    ]
    label: str
    content: str
    language: str | None = None


@dataclass(slots=True)
class SandboxChildCall:
    """One inner tool call executed inside a PTC ``exec_sandbox`` cell."""

    call_id: str
    tool_name: str
    server_name: str | None = None
    verb: ToolVerb = "call"
    subject: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    state: ChildCallState = "running"
    started_at: float = field(default_factory=time.monotonic)
    ended_at: float | None = None
    duration_s: float | None = None
    result_summary: str = ""
    full_result: str = ""
    error_text: str | None = None
    batch_index: int = 0
    progress_current: float | None = None
    progress_total: float | None = None
    progress_message: str | None = None
    search: ToolSearchSummary | None = None
    cell_item_id: str = ""

    @property
    def has_result(self) -> bool:
        return (
            self.state not in ("queued", "running")
            and bool(self.full_result)
            and not self.full_result.isspace()
        )

    @property
    def result_artifact(self) -> CopyArtifact | None:
        if not self.has_result:
            return None
        name = f"{self.server_name}.{self.tool_name}" if self.server_name else self.tool_name
        return CopyArtifact(
            item_id=f"sandbox-child:{self.cell_item_id}:{self.call_id}:result",
            kind="error" if self.state == "failed" else "output",
            label=f"{name} result",
            content=self.full_result,
        )


@dataclass(slots=True)
class SandboxChildBatch:
    """Causally grouped concurrent or repeated tool calls inside a PTC cell."""

    batch_index: int
    calls: list[SandboxChildCall] = field(default_factory=list)
    shared_args: dict[str, Any] = field(default_factory=dict)
    varying_key: str | None = None
    varying_values: list[str] = field(default_factory=list)

    @property
    def is_parallel(self) -> bool:
        return len(self.calls) > 1

    @property
    def completed_count(self) -> int:
        return sum(1 for c in self.calls if c.state == "completed")

    @property
    def failed_count(self) -> int:
        return sum(1 for c in self.calls if c.state == "failed")

    @property
    def running_count(self) -> int:
        return sum(1 for c in self.calls if c.state == "running")


@dataclass(slots=True)
class SandboxCellItem:
    """First-class PTC ``exec_sandbox`` execution cell."""

    item_id: str
    turn_id: str
    cell_number: int
    tool_use_id: str | None = None
    agent_name: str = "agent"
    state: SandboxCellState = "streaming_code"
    code: str = ""
    previous_code: str | None = None
    retry_of_cell_number: int | None = None
    retry_diff_lines: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.monotonic)
    ended_at: float | None = None
    duration_s: float | None = None
    calls: list[SandboxChildCall] = field(default_factory=list)
    batches: list[SandboxChildBatch] = field(default_factory=list)
    stdout_text: str = ""
    stdout_line_count: int = 0
    stdout_truncated: bool = False
    return_text: str = ""
    return_preview: str | None = None
    error_headline: str | None = None
    error_traceback: str | None = None
    error_line_no: int | None = None
    stored_keys: list[str] = field(default_factory=list)
    attached_media: list[str] = field(default_factory=list)
    expanded: bool = False
    auto_expanded_reason: Literal["failure", "user", None] = None

    @property
    def result_artifact(self) -> CopyArtifact | None:
        if not self.return_text:
            return None
        return CopyArtifact(
            item_id=f"{self.item_id}:result",
            kind="output",
            label=f"sandbox {self.cell_number} result",
            content=self.return_text,
        )

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def failed_call_count(self) -> int:
        return sum(1 for c in self.calls if c.state == "failed")


@dataclass(slots=True)
class ToolRowItem:
    """Standalone non-PTC MCP/local tool call (or grouped sequential batch)."""

    item_id: str
    turn_id: str
    tool_use_id: str | None = None
    agent_name: str = "agent"
    tool_name: str = ""
    server_name: str | None = None
    verb: ToolVerb = "call"
    subject: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    state: ChildCallState = "running"
    started_at: float = field(default_factory=time.monotonic)
    ended_at: float | None = None
    duration_s: float | None = None
    result_summary: str = ""
    result_text: str = ""
    error_text: str | None = None
    skybridge_uri: str | None = None
    skybridge_title: str | None = None
    grouped_subjects: list[str] = field(default_factory=list)
    file_edit: FileEditPreview | None = None
    anchor_line: int | None = None
    result_preview: ToolResultSummary | None = None
    progress_current: float | None = None
    progress_total: float | None = None
    progress_message: str | None = None
    expanded: bool = False
    provider_hosted: bool = False
    search: ToolSearchSummary | None = None


@dataclass(frozen=True, slots=True)
class ToolResultSummary:
    """Toolkit-free projection of ``ToolResultPreview`` for JSON tool result rows."""

    status: str
    labels: tuple[str, ...] = ()
    remaining: int = 0
    is_collection: bool = False


@dataclass(slots=True)
class SubagentRow:
    """Live telemetry and completion receipt for one delegated subagent call."""

    row_id: str
    parent_tool_use_id: str | None = None
    label: str = ""
    child_agent: str = ""
    model: str | None = None
    state: str = "running"
    turn: int = 0
    context_pct: float | None = None
    input_tokens: int = 0
    cache_pct: float | None = None
    output_tokens: int = 0
    output_estimated: bool = False
    activity: str = ""
    started_at: float = field(default_factory=time.monotonic)
    ended_at: float | None = None
    child_session_id: str | None = None
    result_line: str = ""


@dataclass(slots=True)
class SubagentGroupItem:
    """Grouped parallel/sequential delegated subagent monitor card."""

    item_id: str
    turn_id: str
    agent_name: str = "agent"
    rows: dict[str, SubagentRow] = field(default_factory=dict)
    expanded: bool = False


@dataclass(slots=True)
class ReasoningItem:
    """Streaming/completed reasoning block (collapsed to 1 summary line on seal by default)."""

    item_id: str
    turn_id: str
    agent_name: str = "agent"
    text: str = ""
    summary_line: str = ""
    started_at: float = field(default_factory=time.monotonic)
    ended_at: float | None = None
    duration_s: float | None = None
    token_count: int | None = None
    streaming: bool = True
    expanded: bool = False


@dataclass(slots=True)
class CodeFenceBlock:
    """Extracted code fence inside assistant prose for 1-key pure copy."""

    fence_index: int
    language: str
    code: str


@dataclass(slots=True, init=False)
class AssistantProseItem:
    """Streaming/finalized assistant response or pre-styled Rich block."""

    item_id: str
    turn_id: str
    agent_name: str = "agent"
    markdown_text: str = ""
    streaming: bool = True
    finalized: bool = False
    code_fences: list[CodeFenceBlock] = field(default_factory=list)
    footer_chips: list[str] = field(default_factory=list)
    rich_text: Any | None = None
    copyable: bool = True
    source_count: int = 0
    expanded: bool = False

    def __init__(
        self,
        item_id: str,
        turn_id: str,
        agent_name: str = "agent",
        markdown_text: str = "",
        plain_text: str = "",
        streaming: bool = True,
        finalized: bool = False,
        code_fences: list[CodeFenceBlock] | None = None,
        footer_chips: list[str] | None = None,
        rich_text: Any | None = None,
        copyable: bool = True,
        source_count: int = 0,
        expanded: bool = False,
    ) -> None:
        self.item_id = item_id
        self.turn_id = turn_id
        self.agent_name = agent_name
        self.markdown_text = markdown_text or plain_text
        self.streaming = streaming
        self.finalized = finalized
        self.code_fences = [] if code_fences is None else code_fences
        self.footer_chips = [] if footer_chips is None else footer_chips
        self.rich_text = rich_text
        self.copyable = copyable
        self.source_count = source_count
        self.expanded = expanded

    @property
    def plain_text(self) -> str:
        return self.markdown_text

    @property
    def has_response(self) -> bool:
        return self.copyable and bool(self.markdown_text) and not self.markdown_text.isspace()

    @property
    def response_artifact(self) -> CopyArtifact | None:
        if not self.has_response:
            return None
        return CopyArtifact(
            item_id=self.item_id,
            kind="prose",
            label="assistant response",
            content=self.markdown_text,
            language="markdown",
        )


@dataclass(slots=True)
class UserPromptItem:
    """User prompt or command echoed at the start of a turn."""

    item_id: str
    turn_id: str
    text: str
    attachments: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


@dataclass(slots=True)
class PeerReportItem:
    """Structured ``<hc from="X">`` peer message card."""

    item_id: str
    turn_id: str
    sender: str
    body: str
    summary_line: str = ""
    expanded: bool = False
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True, slots=True)
class CompactionDelta:
    """Structured before->after token and message delta for compaction whispers."""

    tokens_before: int = 0
    tokens_after: int | None = None
    window: int | None = None
    messages_before: int = 0
    messages_after: int = 0
    archive_file: str | None = None
    strategy: str = ""
    native: bool = False
    checkpoint_bytes: int | None = None
    summary_text: str = ""


@dataclass(slots=True)
class LifecycleNoticeItem:
    """Coalesced ``<hc>`` notice, compaction boundary, or MCP notification Whisper."""

    item_id: str
    turn_id: str | None
    kind: Literal["hc_notice", "compaction", "mcp_notice", "web", "info", "warning", "error"]
    message: str
    count: int = 1
    timestamp: float = field(default_factory=time.time)
    compaction: CompactionDelta | None = None
    expanded: bool | None = None  # Follow the view mode until explicitly toggled.
    compact_message: str | None = None
    rich_text: Text | None = None


@dataclass(slots=True)
class RequestInferenceMetrics:
    """Per-LLM-hop telemetry captured for the F4 Inference & MCP Inspector."""

    hop_index: int
    turn_id: str
    agent_name: str
    provider: str = ""
    model: str = ""
    stop_reason: str = ""
    duration_s: float = 0.0
    ttft_s: float | None = None
    output_tok_per_s: float | None = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_hit_pct: float | None = None
    cache_busted: bool = False
    cost_usd: float | None = None
    cost_is_approx: bool = False
    service_tier: str | None = None
    tool_calls_triggered: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ImageBlockItem:
    """Inline terminal image (Kitty TGP, Sixel, or Herdr-aware Halfcell) produced by tools or prose."""

    item_id: str
    turn_id: str
    data: bytes
    mime_type: str = "image/png"
    label: str = ""
    uri: str | None = None
    caption: str = ""
    digest_hex: str = ""
    metadata: tuple[str, ...] = ()
    width: int | str | None = None
    height: int | str | None = None
    role: Literal["user", "assistant"] = "assistant"


@dataclass(slots=True)
class TurnReceiptItem:
    """Compact end-of-turn receipt sealing a turn (tokens, context, perf, cost & delegated rollup)."""

    item_id: str
    turn_id: str
    wall_time_s: float = 0.0
    hop_count: int = 1
    tool_calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    uncached_input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_hit_pct: float | None = None
    cache_busted: bool = False
    output_tokens: int = 0
    reasoning_tokens: int = 0
    reasoning_pct: float | None = None
    ttft_s: float | None = None
    ttft_min_s: float | None = None
    ttft_max_s: float | None = None
    output_tok_per_s: float | None = None
    tok_per_s_coverage: tuple[int, int] | None = None
    wait_s: float | None = None
    stream_s: float | None = None
    tools_s: float | None = None
    process_s: float | None = None
    other_s: float | None = None
    context_used_pct: float | None = None
    context_tokens_used: int | None = None
    context_window_max: int | None = None
    compaction_trigger_tokens: int | None = None
    compaction_auto: bool = True
    cost_usd: float | None = None
    cost_status: Literal["priced", "partial", "unpriced", "free"] = "unpriced"
    cost_is_approx: bool = False
    main_cost_usd: float | None = None
    main_cost_status: Literal["priced", "partial", "unpriced", "free"] = "unpriced"
    main_cost_is_approx: bool = False
    session_cost_usd: float | None = None
    session_cost_status: Literal["priced", "partial", "unpriced", "free"] = "unpriced"
    session_cost_is_approx: bool = False
    cost_accruing: bool = False
    unpriced_calls: int = 0
    delegated: tuple[DelegatedReceiptEntry, ...] = ()
    cancelled: bool = False
    error_summary: str | None = None


@dataclass(slots=True)
class PluginPostTurnItem:
    """Custom post-turn text emitted by a plugin (rendered cleanly after the turn receipt, not as assistant prose)."""

    item_id: str
    turn_id: str
    text: str
    plugin_name: str = ""


type TranscriptItem = (
    UserPromptItem
    | PeerReportItem
    | LifecycleNoticeItem
    | ReasoningItem
    | SandboxCellItem
    | ToolRowItem
    | SubagentGroupItem
    | AssistantProseItem
    | ImageBlockItem
    | TurnReceiptItem
    | PluginPostTurnItem
)


@dataclass(slots=True)
class TurnRecord:
    """One causal user/peer turn and all reasoning, PTC cells, tools, prose, and receipts."""

    turn_id: str
    turn_number: int
    agent_name: str = "agent"
    kind: TurnKind = "user"
    phase: LivePhase = "sending"
    started_at: float = field(default_factory=time.monotonic)
    ended_at: float | None = None
    items: list[TranscriptItem] = field(default_factory=list)
    hops: list[RequestInferenceMetrics] = field(default_factory=list)
    active_request: RequestTimingCapture | None = None
    phases_seen: list[LivePhase] = field(default_factory=list)
    receipt: TurnReceiptItem | None = None
    exit_code: int = 0
    sealed_revision: int = 0
    accepts_mid_turn_input: bool = False

    def sealed_item_identity(self) -> tuple[int, ...]:
        """Key both the widget budget and receipt-only sync, including late updates."""
        return (self.sealed_revision, *map(id, self.items))

    @property
    def is_command_turn(self) -> bool:
        return self.kind == "command" or self.turn_id.startswith("cmdturn-")


@dataclass(slots=True)
class MCPServerHealth:
    """Per-server summary for header badge and F4 inspector."""

    server_name: str
    state: Literal[
        "connected",
        "degraded",
        "reconnecting",
        "auth_expired",
        "disconnected",
        "failed",
        "on-demand",
    ]
    transport: str | None = None
    tool_count: int | None = None
    tool_call_count: int = 0
    operation_count: int = 0
    error_message: str | None = None

    @classmethod
    def from_status(cls, name: str, status: ServerStatus) -> MCPServerHealth:
        if status.startup_failure:
            state = "failed"
        elif status.is_connected is None:
            state = "on-demand"
        else:
            state = "connected" if status.is_connected else "disconnected"
        return cls(
            server_name=name,
            state=state,
            transport=status.transport,
            tool_count=status.tools_count,
            tool_call_count=status.tool_call_count,
            operation_count=status.operation_count,
            error_message=status.error_message,
        )

    @property
    def unavailable(self) -> bool:
        return self.state in ("disconnected", "failed", "auth_expired")


@dataclass(slots=True)
class BackgroundTaskSnapshot:
    """SEP-2663 MCP task, background shell process, or attached Herdr worker."""

    task_id: str
    kind: Literal["mcp_task", "shell_process", "hc_worker", "a2a_task"]
    label: str
    state: Literal["running", "idle", "completed", "failed", "blocked"] = "running"
    progress_text: str = ""
    elapsed_s: float = 0.0
    wake: bool | None = None


@dataclass(frozen=True, slots=True)
class BackgroundWatchSnapshot:
    """A subscription, not a queued delivery or a running job."""

    label: str
    wake: bool
    delivery: str = ""
    detail: str = ""


@dataclass(frozen=True, slots=True)
class BoundWakePayload:
    """Background wake payload bound to the destination agent it was drained from."""

    payload: Any
    target_agent: str
    source: BackgroundWake | None = None

    def first_text(self) -> str | None:
        fn = getattr(self.payload, "first_text", None)
        return fn() if callable(fn) else (self.payload if isinstance(self.payload, str) else None)

    def all_text(self) -> str:
        fn = getattr(self.payload, "all_text", None)
        if callable(fn):
            return str(fn())
        return self.payload if isinstance(self.payload, str) else str(self.payload)


@dataclass(slots=True)
class QueuedInputMessage:
    """Input awaiting delivery; structured wakes retain the original payload."""

    queue_id: str
    source: Literal["user", "hc_peer", "hc_notice", "mcp_wake"]
    sender: str | None
    text: str
    timestamp: float = field(default_factory=time.time)
    payload: Any = None
    new_turn_only: bool = False
    compact_text: str | None = None
    steer_pending: bool = False

    def __post_init__(self) -> None:
        from fast_agent.ui.live.queue_state import is_plain_steer

        # Classify once, not on every composer redraw or tool continuation.
        if (
            self.source == "mcp_wake"
            or (self.payload is not None and not isinstance(self.payload, str))
            or (self.source == "user" and not is_plain_steer(self.text))
        ):
            self.new_turn_only = True


@dataclass(slots=True)
class ElicitationResponsePayload:
    """Result resolved by the inline bottom-sheet Elicitation form."""

    action: Literal["accept", "decline", "cancel", "disable_server"]
    data: dict[str, Any] | None = None


@dataclass(slots=True)
class ElicitationSheetRequest:
    """Active inline MCP Elicitation or URL-consent request."""

    request_id: str
    server_name: str
    agent_name: str
    message: str
    mode: Literal["form", "url"] = "form"
    url: str | None = None
    fields: list[ElicitationFieldSpec] = field(default_factory=list)
    raw_schema: dict[str, Any] = field(default_factory=dict)
    future: asyncio.Future[ElicitationResponsePayload] | None = None
    can_disable_server: bool = True


@dataclass(slots=True)
class WorldStateSnapshot:
    """Ambient session telemetry powering the calm 1-line header, phase ribbon, and F4 inspector."""

    agent_name: str = "fast-agent"
    available_agents: list[str] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    reasoning_effort: str | None = None
    reasoning_levels: tuple[str, ...] = ()
    text_verbosity: str | None = None
    capabilities: str = ""
    cwd: str = ""
    exec_cwd: str = ""
    version: str = ""
    latest_version: str = ""
    update_command: str = ""
    show_support_link: bool = False
    service_tier: str | None = None
    service_tier_supported: bool = False
    web_search_supported: bool = False
    web_search_enabled: bool = False
    web_fetch_supported: bool = False
    web_fetch_enabled: bool = False
    capability_mode: str | None = None
    session_id: str | None = None
    session_format: SessionVersion = 9
    session_title: str | None = None
    herdr_terminal_id: str | None = None
    phase: LivePhase = "idle"
    phase_detail: str = ""
    phase_started_at: float = field(default_factory=time.monotonic)
    mcp_servers: dict[str, MCPServerHealth] = field(default_factory=dict)
    stdio_startups: tuple[StdioStartupProgress, ...] = ()
    background_tasks: dict[str, BackgroundTaskSnapshot] = field(default_factory=dict)
    background_watches: list[BackgroundWatchSnapshot] = field(default_factory=list)
    wake_paused: bool = False
    ptc_enabled: bool = False
    sandbox_stored_keys: list[str] = field(default_factory=list)
    sandbox_helpers: tuple[HelperSummary, ...] = ()
    context_tokens_used: int = 0
    context_window_max: int | None = None
    context_used_pct: float | None = None
    compaction_trigger_tokens: int | None = None
    compaction_auto: bool = True
    total_input_tokens: int = 0
    total_cached_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    total_cost_status: Literal["priced", "partial", "unpriced", "free"] = "unpriced"
    total_cost_is_approx: bool = False
    unpriced_calls: int = 0
    worker_totals: tuple[DelegatedReceiptEntry, ...] = ()
    cache_warm_remaining_s: float | None = None
    cache_warm_state: Literal["off", "active", "failed"] = "off"
    cache_warm_lapses_at: float | None = None
    cache_warm_next_ping_at: float | None = None
    cache_warm_until: float | None = None
    cache_warm_pings_ok: int = 0
    cache_warm_pings_total: int = 0
    cache_warm_last_outcome: str | None = None
    external_wake_active: bool = False
    external_wake_summary: str = ""
    external_wake_count: int = 0
    external_wake_since: float | None = None
    model_source: Literal["", "codex", "overlay", "copilot", "copilot_codex"] = ""
    tdv_supported: tuple[bool, bool, bool] = (True, False, False)
    tdv_alerts: frozenset[str] = frozenset()
    draft_attachment_count: int = 0
    draft_attachment_questionable: bool = False
    draft_attachment_kinds: tuple[str, ...] = ()
    last_compaction_pct: tuple[int, int] | None = None

    @property
    def session_label(self) -> str | None:
        if self.session_id is None:
            return None

        from fast_agent.session import display_session_name

        return display_session_name(self.session_id, session_format=self.session_format)

    @property
    def running_processes(self) -> int:
        return sum(
            task.kind == "shell_process" and task.state == "running"
            for task in self.background_tasks.values()
        )


class SessionActivityStore:
    """Single source of truth shared by ``LiveDisplay``, ``WorkbenchApp``, and ``StreamSession``."""

    def __init__(self) -> None:
        self.world = WorldStateSnapshot()
        self.turns: list[TurnRecord] = []
        self.pre_turn_notices: list[LifecycleNoticeItem] = []
        self.queued_inputs: list[QueuedInputMessage] = []
        self.steering_enabled = True
        self.active_elicitation: ElicitationSheetRequest | None = None
        self.inspector_open: bool = False
        self.inspector_tab: InspectorTab = "inference"
        self.inference_turn_id: str | None = None  # None follows the newest turn.
        self.inference_rows: dict[str, tuple[int, bool, list[Text]]] = {}
        self.discovered_tools: set[str] = set()
        self.recent_models: list[str] = []
        # Shared across Live view switches, scoped to session, agent and model route.
        self.effort_before_persistent: dict[
            tuple[str | None, str, Provider, str | None], ReasoningEffortSetting
        ] = {}
        self.next_sandbox_number: int = 1
        self.startup_dismissed: bool = False
        self.version: int = 0
        self.stream_rollbacks: int = 0
        self._items_by_id: dict[str, TranscriptItem] = {}
        self._listeners: list[Callable[[int], None]] = []

    @property
    def input_targets_active_turn(self) -> bool:
        return self.active_turn is None or self.active_turn.agent_name == self.world.agent_name

    @property
    def mid_turn_input_blocked(self) -> bool:
        """New updates cannot overtake an input that must wait for turn retirement."""
        return not self.input_targets_active_turn or any(
            item.new_turn_only for item in self.queued_inputs
        )

    @property
    def steering_choice(self) -> SteeringChoice | None:
        """A turn can take updates even when no model response is streaming."""
        turn = self.active_turn
        if turn is None or not turn.accepts_mid_turn_input or self.mid_turn_input_blocked:
            return None
        return "steer" if self.steering_enabled else "queue"

    @property
    def can_steer(self) -> bool:
        return self.steering_choice == "steer"

    @property
    def queue_rail_items(self) -> Sequence[QueuedInputMessage]:
        """The Tasks tab already presents the full queue above the composer."""
        if self.inspector_open and self.inspector_tab == "tasks":
            return ()
        return self.queued_inputs

    def subscribe(self, listener: Callable[[int], None]) -> Callable[[], None]:
        self._listeners.append(listener)

        def _unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return _unsubscribe

    def notify(self) -> int:
        self.version += 1
        ver = self.version
        for listener in list(self._listeners):
            try:
                listener(ver)
            except Exception:
                get_logger(__name__).debug("SessionActivityStore listener failed", exc_info=True)
        return ver

    @property
    def active_turn(self) -> TurnRecord | None:
        if not self.turns:
            return None
        last = self.turns[-1]
        return last if last.ended_at is None else None

    @property
    def show_startup_screen(self) -> bool:
        return not self.startup_dismissed and not self.turns

    def append_turn(self, turn: TurnRecord) -> None:
        self.turns.append(turn)
        self.startup_dismissed = True

    def set_draft_attachments(
        self,
        *,
        count: int,
        questionable: bool = False,
        kinds: tuple[str, ...] = (),
    ) -> bool:
        """Update composer draft attachment state without bumping transcript version."""
        w = self.world
        changed = (
            w.draft_attachment_count != count
            or w.draft_attachment_questionable != questionable
            or w.draft_attachment_kinds != kinds
        )
        if changed:
            w.draft_attachment_count = count
            w.draft_attachment_questionable = questionable
            w.draft_attachment_kinds = kinds
        return changed

    def record_recent_model(self, model_spec: str) -> None:
        """Record a successfully switched model spec (deduplicated, capped at 12)."""
        cleaned = model_spec.strip()
        if not cleaned:
            return
        self.recent_models = [
            cleaned,
            *(m for m in self.recent_models if m != cleaned),
        ][:12]

    def append_pre_turn_notice(self, notice: LifecycleNoticeItem) -> None:
        self.pre_turn_notices.append(notice)
        self._items_by_id[notice.item_id] = notice

    def clear_transcript_data(self) -> None:
        self.turns.clear()
        self.discovered_tools.clear()
        self.inference_turn_id = None
        self.inference_rows.clear()
        self.pre_turn_notices.clear()
        self._items_by_id.clear()

    def register_item(
        self, turn: TurnRecord, item: TranscriptItem, *, before: TranscriptItem | None = None
    ) -> None:
        if before is None:
            turn.items.append(item)
        else:
            turn.items.insert(turn.items.index(before), item)
        self._items_by_id[item.item_id] = item

    def remove_item(self, turn: TurnRecord, item: TranscriptItem) -> None:
        if item in turn.items:
            turn.items.remove(item)
        self._items_by_id.pop(item.item_id, None)

    def get_item(self, item_id: str) -> TranscriptItem | None:
        return self._items_by_id.get(item_id)

    def all_items(self) -> list[TranscriptItem]:
        items: list[TranscriptItem] = list(self.pre_turn_notices)
        for turn in self.turns:
            items.extend(turn.items)
        return items

    def copyable_artifacts(self) -> list[CopyArtifact]:
        """Return pure, chrome-free copy targets in chronological order (latest last)."""
        artifacts: list[CopyArtifact] = []
        for item in self.all_items():
            if isinstance(item, SandboxCellItem):
                if item.code.strip():
                    artifacts.append(
                        CopyArtifact(
                            item_id=item.item_id,
                            kind="script",
                            label=f"sandbox {item.cell_number} script",
                            content=item.code,
                            language="python",
                        )
                    )
                for index, call in enumerate(item.calls, start=1):
                    if child := call.result_artifact:
                        child.label = f"sandbox {item.cell_number} #{index} {child.label}"
                        artifacts.append(child)
                if item.stdout_text.strip():
                    artifacts.append(
                        CopyArtifact(
                            item_id=f"{item.item_id}:stdout",
                            kind="output",
                            label=f"sandbox {item.cell_number} stdout",
                            content=item.stdout_text,
                        )
                    )
                if result := item.result_artifact:
                    artifacts.append(result)
                if item.error_traceback:
                    artifacts.append(
                        CopyArtifact(
                            item_id=f"{item.item_id}:error",
                            kind="error",
                            label=f"sandbox {item.cell_number} error",
                            content=item.error_traceback,
                        )
                    )
            elif isinstance(item, AssistantProseItem):
                if not item.copyable:
                    continue
                for fence in item.code_fences:
                    artifacts.append(
                        CopyArtifact(
                            item_id=f"{item.item_id}:fence:{fence.fence_index}",
                            kind="code_fence",
                            label=f"{fence.language or 'code'} block",
                            content=fence.code,
                            language=fence.language or None,
                        )
                    )
                if response := item.response_artifact:
                    artifacts.append(response)
            elif isinstance(item, ToolRowItem):
                if item.file_edit is not None and (
                    item.file_edit.full_patch or item.file_edit.diff_lines
                ):
                    artifacts.append(
                        CopyArtifact(
                            item_id=f"{item.item_id}:patch",
                            kind="patch",
                            label=f"patch {item.subject}".strip(),
                            content=item.file_edit.full_patch
                            or "\n".join(item.file_edit.diff_lines),
                            language="diff",
                        )
                    )
                if item.result_text.strip():
                    artifacts.append(
                        CopyArtifact(
                            item_id=item.item_id,
                            kind="output",
                            label=f"{item.verb} {item.subject}".strip(),
                            content=item.result_text,
                        )
                    )
            elif isinstance(item, SubagentGroupItem):
                for row in item.rows.values():
                    if row.child_session_id:
                        artifacts.append(
                            CopyArtifact(
                                item_id=f"{item.item_id}:session:{row.row_id}",
                                kind="session",
                                label=f"subagent {row.label or row.child_agent} resume",
                                content=f"fast-agent go --resume {row.child_session_id}",
                            )
                        )
            elif isinstance(item, PeerReportItem) and item.body.strip():
                artifacts.append(
                    CopyArtifact(
                        item_id=item.item_id,
                        kind="peer",
                        label=f"peer {item.sender}",
                        content=item.body,
                    )
                )
            elif (
                isinstance(item, LifecycleNoticeItem)
                and item.compaction is not None
                and item.compaction.summary_text.strip()
            ):
                from fast_agent.ui.live.styles import sanitize_display_text

                clean_summary = sanitize_display_text(
                    item.compaction.summary_text, preserve_newlines=True
                ).strip()
                if clean_summary:
                    artifacts.append(
                        CopyArtifact(
                            item_id=item.item_id,
                            kind="prose",
                            label="compaction summary",
                            content=clean_summary,
                            language="markdown",
                        )
                    )
        return artifacts
