"""Typed persisted session snapshot models and capture helpers."""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol, runtime_checkable
from urllib.parse import parse_qsl, urlencode, urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from fast_agent.constants import FAST_AGENT_USAGE
from fast_agent.interfaces import AgentBackedToolProvider
from fast_agent.llm.pricing import aggregate_priced_attempts
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting
from fast_agent.llm.turn_summary import TurnCosts
from fast_agent.llm.usage_tracking import UsageAccumulator
from fast_agent.ptc.catalog import PtcBindings  # noqa: TC001 - Pydantic validates the snapshot field

if TYPE_CHECKING:
    from fast_agent.config import CompactionSettings
    from fast_agent.interfaces import AgentProtocol, FastAgentLLMProtocol
    from fast_agent.llm.request_params import RequestParams
    from fast_agent.llm.usage_tracking import TurnUsage
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.ptc.store import SandboxStore
    from fast_agent.session.identity import SessionSaveIdentity

SESSION_SNAPSHOT_SCHEMA_VERSION = 8


def normalize_utc_datetime(value: datetime) -> datetime:
    """Normalize a naive (local-time) or aware datetime to timezone-aware UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        return value.astimezone(timezone.utc)
    return value.astimezone(timezone.utc)


UtcDatetime = Annotated[datetime, AfterValidator(normalize_utc_datetime)]

type JsonScalar = None | bool | int | float | str
type JsonValue = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
type SessionAgentCapabilityMode = Literal[
    "standard",
    "delegate",
    "orchestrate",
    "harness_only",
]

_LEGACY_METADATA_KEYS = frozenset(
    {
        "acp_session_id",
        "agent_name",
        "cwd",
        "first_user_preview",
        "forked_from",
        "git",
        "label",
        "last_history_by_agent",
        "last_user_prompt",
        "pinned",
        "title",
    }
)


@dataclass(frozen=True, slots=True)
class _NormalizedJsonValue:
    keep: bool
    value: JsonValue


class SessionMetadataSnapshot(BaseModel):
    """Display/indexing metadata persisted with a session."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    label: str | None = None
    first_user_preview: str | None = None
    last_user_prompt: str | None = None
    pinned: bool = False
    extras: dict[str, JsonValue] = Field(default_factory=dict)


class SessionLineageSnapshot(BaseModel):
    """Lineage metadata for forked or ACP-originated sessions."""

    model_config = ConfigDict(extra="forbid")

    forked_from: str | None = None
    acp_session_id: str | None = None


class SessionGitSnapshot(BaseModel):
    """Git repository provenance captured for a session cwd."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    cwd: str
    repository_root: str
    commit: str
    captured_at: UtcDatetime
    remote_url: str | None = None
    github_repository: str | None = None
    branch: str | None = None
    dirty: bool = False


class SessionGitStateSnapshot(BaseModel):
    """Initial and latest git state observed while persisting a session."""

    model_config = ConfigDict(extra="forbid")

    started: SessionGitSnapshot | None = None
    current: SessionGitSnapshot | None = None


class SessionRequestSettingsSnapshot(BaseModel):
    """Persisted request-setting subset relevant to future turns."""

    model_config = ConfigDict(extra="forbid")

    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    repetition_penalty: float | None = None
    use_history: bool | None = None
    parallel_tool_calls: bool | None = None
    max_iterations: int | None = None
    tool_result_mode: Literal["postprocess", "passthrough", "selectable"] | None = None
    streaming_timeout: float | None = None
    streaming_timeout_configured: bool | None = None
    """False keeps reasoning-dependent defaults; None preserves legacy snapshot values."""
    service_tier: Literal["fast", "flex", "ultrafast"] | None = None


class SessionCardProvenanceRef(BaseModel):
    """Reference to card provenance that affected a persisted session."""

    model_config = ConfigDict(extra="forbid")

    ref: str


class SessionAttachmentRef(BaseModel):
    """Reference to an attachment or attached resource."""

    model_config = ConfigDict(extra="forbid")

    ref: str


class SessionModelOverlayRef(BaseModel):
    """Reference to a model overlay affecting future-turn semantics."""

    model_config = ConfigDict(extra="forbid")

    ref: str
    endpoint_url: str | None = None
    requires_auth: bool = False

    @property
    def ephemeral_source(self) -> str | None:
        # Older snapshots store the pseudo-path relative to the original cwd.
        marker = PureWindowsPath(self.ref).name
        return marker if marker in {"<local>", "<model-url>"} else None


class SessionHttpMcpServerSnapshot(BaseModel):
    """Credential-free connection metadata for a persisted HTTP/SSE MCP server."""

    model_config = ConfigDict(extra="forbid")

    name: str
    url: str
    transport: Literal["http", "sse"] = "http"
    protocol_mode: Literal["auto", "legacy", "modern"] = "auto"


class SessionEventSubscriptionSnapshot(BaseModel):
    """Persisted state for an active MCP event subscription."""

    model_config = ConfigDict(extra="forbid")

    server: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    wake: bool = False
    once: bool = False
    min_poll_ms: int | None = None
    origin: Literal["user", "declared", "model"] = "user"
    cursor: str | None = None
    delivery: Literal["poll", "push"] | None = None


class SessionMcpTaskSnapshot(BaseModel):
    """Persisted state for an in-flight or unconsumed SEP-2663 MCP task."""

    model_config = ConfigDict(extra="forbid")

    handle: str
    remote_task_id: str
    server: str
    server_identity: str | None = None
    tool_name: str
    status: Literal["working", "input_required", "completed", "failed", "cancelled"] = "working"
    status_message: str | None = None
    created_at: str
    last_updated_at: str
    ttl_ms: int | None = None
    poll_interval_ms: int | None = None
    wake: bool = True
    answered_input_keys: list[str] = Field(default_factory=list)
    expired: bool = False
    terminal_detail: str | None = None
    terminal_is_error: bool = False
    terminal_result: dict[str, Any] | None = None
    terminal_error: dict[str, Any] | None = None
    pending_wake: bool = False


class SessionAgentSnapshot(BaseModel):
    """Persisted continuation state for a single agent."""

    model_config = ConfigDict(extra="forbid")

    shell_enabled: bool | None = None
    history_file: str | None = None
    journal: bool = Field(False, exclude_if=lambda value: not value)
    # Values programmatic tool calling code kept with store(), written beside the history.
    ptc_store_file: str | None = None
    ptc_bindings: PtcBindings | None = None
    # Whether the session used programmatic tool calling; resumed sessions keep it.
    ptc_enabled: bool | None = None
    # Image generation chosen at runtime (/image-gen): a model spec or "off"; None if never changed.
    image_gen: str | None = None
    resolved_prompt: str | None = None
    model: str | None = None
    model_spec: str | None = None
    provider: str | None = None
    capability_mode: SessionAgentCapabilityMode | None = None
    request_settings: SessionRequestSettingsSnapshot | None = None
    card_provenance: list[SessionCardProvenanceRef] = Field(default_factory=list)
    attachment_refs: list[SessionAttachmentRef] = Field(default_factory=list)
    http_mcp_servers: list[SessionHttpMcpServerSnapshot] = Field(default_factory=list)
    event_subscriptions: list[SessionEventSubscriptionSnapshot] = Field(default_factory=list)
    mcp_tasks: list[SessionMcpTaskSnapshot] = Field(default_factory=list)
    mcp_task_next_handle: int = 1
    model_overlay_refs: list[SessionModelOverlayRef] = Field(default_factory=list)


class SessionContinuationSnapshot(BaseModel):
    """Persisted state that defines the next turn."""

    model_config = ConfigDict(extra="forbid")

    active_agent: str | None = None
    cwd: str | None = None
    git: SessionGitStateSnapshot | None = None
    lineage: SessionLineageSnapshot = Field(default_factory=SessionLineageSnapshot)
    agents: dict[str, SessionAgentSnapshot] = Field(default_factory=dict)


class SessionUsageSummarySnapshot(BaseModel):
    """Small persisted usage summary for inspection and child rollup."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cache_read_tokens: int | None = None
    provider_attempts: int | None = None
    tool_calls: int | None = None
    model: str | None = None
    cost_usd: float | None = None


class SessionTimingSummarySnapshot(BaseModel):
    """Small persisted timing summary for inspection."""

    model_config = ConfigDict(extra="forbid")

    duration_seconds: float | None = None


class SessionDiagnosticSnapshot(BaseModel):
    """Structured diagnostic entry kept for inspection only."""

    model_config = ConfigDict(extra="forbid")

    message: str
    details: dict[str, JsonValue] = Field(default_factory=dict)


class SessionAgentContextSnapshot(BaseModel):
    """One agent's context-window occupancy when the snapshot was captured."""

    model_config = ConfigDict(extra="forbid")

    context_tokens: int | None = None
    context_window: int | None = None
    compaction_trigger_tokens: int | None = None
    compaction_auto: bool = True


class SessionAnalysisSnapshot(BaseModel):
    """Persisted analysis and diagnostics that are not live runtime truth."""

    model_config = ConfigDict(extra="forbid")

    usage_summary: SessionUsageSummarySnapshot | None = None
    context_state: dict[str, SessionAgentContextSnapshot] = Field(default_factory=dict)
    receipt_watermark: dict[str, int] = Field(default_factory=dict)
    """``hc`` child session ID -> provider attempts already attributed to a sealed
    turn receipt, so resumed sessions do not bill a child's usage twice."""
    timing_summary: SessionTimingSummarySnapshot | None = None
    provider_diagnostics: list[SessionDiagnosticSnapshot] = Field(default_factory=list)
    transport_diagnostics: list[SessionDiagnosticSnapshot] = Field(default_factory=list)


class SessionChildLinkSnapshot(BaseModel):
    """Backlink from an isolated child execution to its invoking session."""

    model_config = ConfigDict(extra="forbid")

    parent_session_id: str
    parent_agent_name: str
    parent_tool_call_id: str | None = None
    tool_name: Literal["subagent", "hc"] = "subagent"
    hc_terminal_id: str | None = None
    hc_name: str | None = None


type SessionExecutionStatus = Literal["running", "completed", "failed", "cancelled"]


class SessionTerminalAttachmentSnapshot(BaseModel):
    """Interactive terminal binding (e.g. herdr-core) for crash/reboot recovery."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    core_id: str | None = None
    terminal_id: str
    active: bool = True
    updated_at: UtcDatetime | None = None


class SessionExecutionSnapshot(BaseModel):
    """Execution lifecycle metadata for a persisted session."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    resumable: bool = True
    child_link: SessionChildLinkSnapshot | None = None
    status: SessionExecutionStatus = "completed"
    started_at: UtcDatetime | None = None
    completed_at: UtcDatetime | None = None
    terminal_attachment: SessionTerminalAttachmentSnapshot | None = None


# Older v8 readers forbid new analysis fields but preserve metadata extensions.
_TURN_COSTS_KEY = "fast_agent.turn_costs.v1"
_TURN_COST = TypeAdapter(TurnCosts)


def _receipt_fingerprint(message: PromptMessageExtended) -> str:
    """Distinguish replies sharing a timestamp without storing their text in session.json."""
    usage = (message.channels or {}).get(FAST_AGENT_USAGE, ())
    payload = json.dumps((message.all_text(), [b.text for b in usage if b.type == "text"]))
    return hashlib.blake2s(payload.encode(), digest_size=16).hexdigest()


class SessionSnapshot(BaseModel):
    """Versioned persisted session snapshot owning ``session.json`` serialization."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    schema_version: Literal[8, 9] = SESSION_SNAPSHOT_SCHEMA_VERSION
    session_id: str
    created_at: UtcDatetime
    last_activity: UtcDatetime
    metadata: SessionMetadataSnapshot = Field(default_factory=SessionMetadataSnapshot)
    continuation: SessionContinuationSnapshot = Field(default_factory=SessionContinuationSnapshot)
    analysis: SessionAnalysisSnapshot = Field(default_factory=SessionAnalysisSnapshot)
    execution: SessionExecutionSnapshot = Field(default_factory=SessionExecutionSnapshot)

    def record_turn_costs(
        self, agent: str, message: PromptMessageExtended, costs: TurnCosts
    ) -> None:
        index = self.metadata.extras.setdefault(_TURN_COSTS_KEY, {})
        if not isinstance(index, dict) or message.timestamp is None:
            return
        bucket = index.setdefault(f"{agent}:{message.timestamp.isoformat()}", {})
        if isinstance(bucket, dict):
            key = _receipt_fingerprint(message)
            # Keep exact collisions ambiguous even after compaction drops a copy.
            bucket[key] = None if key in bucket else _TURN_COST.dump_python(costs, mode="json")

    def turn_costs_for_history(
        self, agent: str, messages: Sequence[PromptMessageExtended]
    ) -> dict[int, TurnCosts]:
        """Match receipts to this history, skipping missing or ambiguous messages."""
        index = self.metadata.extras.get(_TURN_COSTS_KEY)
        if not isinstance(index, dict):
            return {}
        matched: dict[tuple[str, str], int] = {}
        result: dict[int, TurnCosts] = {}
        for i, msg in enumerate(messages):
            if msg.role != "assistant" or msg.timestamp is None:
                continue
            stamp = f"{agent}:{msg.timestamp.isoformat()}"
            bucket = index.get(stamp)
            if not isinstance(bucket, dict):
                continue
            fingerprint = _receipt_fingerprint(msg)
            key = (stamp, fingerprint)
            if key in matched:
                # Identical copies: show worker totals rather than guess a turn.
                result.pop(matched[key], None)
                continue
            if bucket.get(fingerprint) is not None:
                matched[key] = i
                try:
                    result[i] = _TURN_COST.validate_python(bucket[fingerprint])
                except ValidationError:
                    continue  # Optional display data must never prevent resume.
        return result

    @property
    def display_title(self) -> str | None:
        """Return the first non-empty whitespace-normalized title/label/preview."""
        candidates: tuple[object, ...] = (
            self.metadata.title,
            self.metadata.label,
            self.metadata.extras.get("label"),
            self.metadata.first_user_preview,
        )
        for value in candidates:
            if isinstance(value, str):
                normalized = " ".join(value.split())
                if normalized:
                    return normalized
        return None

    @property
    def is_pinned(self) -> bool:
        """Return True when the session is pinned."""
        return bool(self.metadata.pinned)

    @property
    def requires_endpoint_options(self) -> bool:
        """Whether reconnecting requires an explicit URL or credentials."""
        return any(
            ref.requires_auth or (ref.ephemeral_source == "<model-url>" and not ref.endpoint_url)
            for agent in self.continuation.agents.values()
            for ref in agent.model_overlay_refs
        )

    @property
    def history_files(self) -> list[str]:
        """Return deduplicated non-empty history filenames across agents in order."""
        files: list[str] = []
        seen: set[str] = set()
        for agent_snapshot in self.continuation.agents.values():
            history_file = agent_snapshot.history_file
            if isinstance(history_file, str) and history_file and history_file not in seen:
                seen.add(history_file)
                files.append(history_file)
        return files

    @property
    def is_empty(self) -> bool:
        """Return True when the session has no pin, title/preview, or history files."""
        return (
            not self.is_pinned
            and self.display_title is None
            and not self.history_files
            and not any(agent.journal for agent in self.continuation.agents.values())
        )


@dataclass(frozen=True, slots=True)
class StoredSession:
    """Immutable read-only view of a persisted session on disk."""

    directory: Path
    snapshot: SessionSnapshot
    instance: str | None = None

    @property
    def session_id(self) -> str:
        return self.snapshot.session_id


@runtime_checkable
class PtcSettingProvider(Protocol):
    """An agent whose programmatic tool calling setting is saved with its session."""

    @property
    def ptc_enabled(self) -> bool | None: ...


@runtime_checkable
class ImageGenSettingProvider(Protocol):
    """An agent whose runtime image generation choice is saved with its session."""

    @property
    def image_gen_override(self) -> str | None: ...


@runtime_checkable
class ImageGenSessionAgent(ImageGenSettingProvider, Protocol):
    """An agent that resumes a session's runtime image generation choice."""

    def set_image_gen(self, spec: str | None) -> object: ...


@runtime_checkable
class PtcSessionAgent(PtcSettingProvider, Protocol):
    """An agent that resumes a session's programmatic tool calling setting."""

    def restore_ptc(self, enabled: bool) -> None: ...

    async def clear_session_ptc(self, *, refresh_instruction: bool) -> None: ...


@runtime_checkable
class PtcBindingsProvider(Protocol):
    @property
    def ptc_bindings(self) -> PtcBindings | None: ...


@runtime_checkable
class PtcBindingsRestorer(Protocol):
    async def restore_ptc_bindings(self, bindings: PtcBindings) -> frozenset[str]: ...


@runtime_checkable
class PtcStoreProvider(Protocol):
    """An agent whose programmatic tool calling store is saved and restored with its session."""

    @property
    def ptc_store(self) -> SandboxStore | None: ...


def load_session_snapshot(payload: object) -> SessionSnapshot:
    """Load a current snapshot or import an older session snapshot."""
    payload_mapping = _as_object_mapping(payload)
    if payload_mapping is None:
        raise ValueError("Session snapshot payload must be a JSON object")

    raw_schema_version = payload_mapping.get("schema_version")
    if (
        isinstance(raw_schema_version, int)
        and not isinstance(raw_schema_version, bool)
        and 4 <= raw_schema_version < SESSION_SNAPSHOT_SCHEMA_VERSION
    ):
        payload_mapping = {**payload_mapping, "schema_version": SESSION_SNAPSHOT_SCHEMA_VERSION}
        raw_schema_version = SESSION_SNAPSHOT_SCHEMA_VERSION
    if raw_schema_version != SESSION_SNAPSHOT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported session snapshot schema version: {raw_schema_version!r}")
    return SessionSnapshot.model_validate(payload_mapping)


def seed_session_snapshot(
    *,
    session_id: str,
    created_at: datetime | None = None,
    metadata: Mapping[str, object] | None = None,
    execution: SessionExecutionSnapshot | None = None,
) -> SessionSnapshot:
    """Initialize a new ``SessionSnapshot`` from optional seed metadata."""
    timestamp = (
        normalize_utc_datetime(created_at) if created_at is not None else datetime.now(timezone.utc)
    )
    meta = dict(metadata) if metadata is not None else {}
    snapshot_metadata = SessionMetadataSnapshot(
        title=_typed_str(meta.get("title")),
        label=_typed_str(meta.get("label")),
        first_user_preview=_typed_str(meta.get("first_user_preview")),
        last_user_prompt=_typed_str(meta.get("last_user_prompt")),
        pinned=meta.get("pinned") is True,
        extras=_seed_metadata_extras(meta, session_id),
    )
    continuation = SessionContinuationSnapshot(
        active_agent=_typed_str(meta.get("agent_name")),
        cwd=_typed_str(meta.get("cwd")),
        git=_metadata_git_state(meta),
        lineage=SessionLineageSnapshot(
            forked_from=_typed_str(meta.get("forked_from")),
            acp_session_id=_typed_str(meta.get("acp_session_id")),
        ),
    )
    return SessionSnapshot(
        session_id=session_id,
        created_at=timestamp,
        last_activity=timestamp,
        metadata=snapshot_metadata,
        continuation=continuation,
        analysis=SessionAnalysisSnapshot(),
        execution=(
            execution.model_copy(deep=True) if execution is not None else SessionExecutionSnapshot()
        ),
    )


def _normalize_path_in_memory(path: Path | str) -> Path:
    """Normalize a path using pure string/env math with zero filesystem syscalls (INV-4)."""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


@dataclass(frozen=True, slots=True)
class CapturedSaveStage1:
    """Pure in-memory snapshot data captured synchronously in Stage 1."""

    saved_agent_name: str
    saved_agent_snapshot: SessionAgentSnapshot
    sibling_agent_snapshots: dict[str, SessionAgentSnapshot]
    explicit_resolved_prompts: dict[str, str]
    analysis_usage_summary: SessionUsageSummarySnapshot | None
    analysis_context_state: dict[str, SessionAgentContextSnapshot]
    receipt_watermark: dict[str, int] | None
    session_cwd: str | None
    git_capture_cwd: Path | None
    acp_session_id: str | None
    refresh_git: bool
    has_handle_baseline: bool = False
    prev_handle_cwd: str | None = None
    prev_handle_acp_session_id: str | None = None
    prev_handle_receipt_watermark: dict[str, int] | None = None


def capture_save_stage1(
    *,
    session: Any,
    active_agent: "AgentProtocol",
    agent_registry: Mapping[str, "AgentProtocol"] | None,
    identity: "SessionSaveIdentity",
    resolved_prompts: Mapping[str, str] | None = None,
    refresh_git: bool = True,
) -> CapturedSaveStage1:
    """Capture pure in-memory agent and session state for Stage 1 (zero disk I/O, zero git)."""
    explicit_prompts = (
        {str(agent_name): prompt for agent_name, prompt in resolved_prompts.items()}
        if resolved_prompts is not None
        else {}
    )
    saved_agent_name = active_agent.name
    saved_agent_snapshot = _capture_agent_snapshot_in_memory(
        agent=active_agent,
        resolved_prompt=explicit_prompts.get(saved_agent_name),
    )

    sibling_agent_snapshots: dict[str, SessionAgentSnapshot] = {}
    if agent_registry:
        for other_name, other_agent in agent_registry.items():
            if other_name == saved_agent_name:
                continue
            sibling_agent_snapshots[other_name] = _capture_agent_snapshot_in_memory(
                agent=other_agent,
                resolved_prompt=explicit_prompts.get(other_name),
            )

    in_memory_snapshot = getattr(session, "snapshot", None)
    has_baseline = isinstance(in_memory_snapshot, SessionSnapshot)
    fallback_cwd = in_memory_snapshot.continuation.cwd if has_baseline else None
    prev_handle_acp_session_id = (
        in_memory_snapshot.continuation.lineage.acp_session_id if has_baseline else None
    )
    prev_handle_receipt_watermark = (
        dict(in_memory_snapshot.analysis.receipt_watermark) if has_baseline else None
    )
    session_cwd = str(identity.session_cwd) if identity.session_cwd is not None else fallback_cwd

    git_capture_cwd: Path | None
    if session_cwd is not None:
        git_capture_cwd = _normalize_path_in_memory(session_cwd)
    elif identity.session_cwd is not None:
        git_capture_cwd = _normalize_path_in_memory(identity.session_cwd)
    else:
        manager = getattr(identity, "manager", None)
        workspace_dir = getattr(manager, "workspace_dir", None)
        git_capture_cwd = workspace_dir if isinstance(workspace_dir, Path) else None

    return CapturedSaveStage1(
        saved_agent_name=saved_agent_name,
        saved_agent_snapshot=saved_agent_snapshot,
        sibling_agent_snapshots=sibling_agent_snapshots,
        explicit_resolved_prompts=explicit_prompts,
        analysis_usage_summary=_capture_usage_summary(active_agent, agent_registry=agent_registry),
        analysis_context_state=_capture_context_state(active_agent, agent_registry=agent_registry),
        receipt_watermark=session_receipt_watermark(session),
        session_cwd=session_cwd,
        git_capture_cwd=git_capture_cwd,
        acp_session_id=identity.acp_session_id,
        refresh_git=refresh_git,
        has_handle_baseline=has_baseline,
        prev_handle_cwd=fallback_cwd,
        prev_handle_acp_session_id=prev_handle_acp_session_id,
        prev_handle_receipt_watermark=prev_handle_receipt_watermark,
    )


def capture_git_snapshot_for_cwd(
    cwd: Path | None,
    *,
    refresh: bool,
) -> SessionGitSnapshot | None:
    """Capture current git metadata for Stage 2; returns ``None`` when ``refresh`` is False."""
    if not refresh or cwd is None or not _git_aware_enabled():
        return None

    import fast_agent.session.git_metadata as git_metadata_module

    captured = git_metadata_module.capture_git_metadata(cwd.expanduser().resolve())
    if captured is None:
        return None
    return SessionGitSnapshot(
        cwd=captured.cwd,
        repository_root=captured.repository_root,
        commit=captured.commit,
        captured_at=captured.captured_at,
        remote_url=captured.remote_url,
        github_repository=captured.github_repository,
        branch=captured.branch,
        dirty=captured.dirty,
    )


def merge_save_stage3_snapshot(
    *,
    existing_snapshot: SessionSnapshot,
    stage1: CapturedSaveStage1,
    staged_git: SessionGitSnapshot | None,
    committed_at: datetime,
    history_filename: str | None,
    ptc_store_file: str | None,
    first_user_preview: str | None,
    last_user_prompt: str | None,
    prev_handle_last_user_prompt: str | None,
    checkpoint: bool,
    live_receipt_watermark: Mapping[str, int] | None = None,
) -> SessionSnapshot:
    """Pure Stage-3 merge onto an authoritative ``existing_snapshot``."""
    merged = existing_snapshot.model_copy(deep=True)
    last_activity = normalize_utc_datetime(committed_at)
    merged.created_at = existing_snapshot.created_at
    merged.last_activity = last_activity

    if merged.metadata.first_user_preview is None and first_user_preview:
        merged.metadata.first_user_preview = first_user_preview

    external_prompt_changed = (
        existing_snapshot.metadata.last_user_prompt != prev_handle_last_user_prompt
    )
    if not external_prompt_changed and last_user_prompt is not None:
        merged.metadata.last_user_prompt = last_user_prompt

    saved_agent_name = stage1.saved_agent_name
    merged.continuation.active_agent = saved_agent_name
    external_cwd_changed = (
        stage1.has_handle_baseline and existing_snapshot.continuation.cwd != stage1.prev_handle_cwd
    )
    merged.continuation.cwd = (
        existing_snapshot.continuation.cwd
        if external_cwd_changed
        else (stage1.session_cwd or existing_snapshot.continuation.cwd)
    )
    external_acp_changed = (
        stage1.has_handle_baseline
        and existing_snapshot.continuation.lineage.acp_session_id
        != stage1.prev_handle_acp_session_id
    )
    merged.continuation.lineage = SessionLineageSnapshot(
        forked_from=existing_snapshot.continuation.lineage.forked_from,
        acp_session_id=(
            existing_snapshot.continuation.lineage.acp_session_id
            if external_acp_changed
            else (stage1.acp_session_id or existing_snapshot.continuation.lineage.acp_session_id)
        ),
    )

    if staged_git is not None:
        existing_git = existing_snapshot.continuation.git
        merged.continuation.git = SessionGitStateSnapshot(
            started=(
                existing_git.started
                if existing_git is not None and existing_git.started is not None
                else staged_git
            ),
            current=staged_git,
        )

    merged_agents: dict[str, SessionAgentSnapshot] = {
        name: agent_snap.model_copy(deep=True)
        for name, agent_snap in existing_snapshot.continuation.agents.items()
    }
    existing_saved = existing_snapshot.continuation.agents.get(saved_agent_name)
    saved_agent = stage1.saved_agent_snapshot.model_copy(deep=True)
    saved_agent.history_file = (
        history_filename
        if history_filename is not None
        else (existing_saved.history_file if existing_saved is not None else None)
    )
    saved_agent.ptc_store_file = ptc_store_file
    if existing_saved is not None:
        if saved_agent.resolved_prompt is None:
            saved_agent.resolved_prompt = existing_saved.resolved_prompt
        if saved_agent.shell_enabled is None:
            saved_agent.shell_enabled = existing_saved.shell_enabled
        if saved_agent.ptc_bindings is None:
            saved_agent.ptc_bindings = existing_saved.ptc_bindings
        if saved_agent.ptc_enabled is None:
            saved_agent.ptc_enabled = existing_saved.ptc_enabled
        if saved_agent.image_gen is None:
            saved_agent.image_gen = existing_saved.image_gen
        if saved_agent.model is None:
            saved_agent.model = existing_saved.model
        if saved_agent.model_spec is None:
            saved_agent.model_spec = existing_saved.model_spec or existing_saved.model
        if saved_agent.provider is None:
            saved_agent.provider = existing_saved.provider
        if saved_agent.request_settings is None:
            saved_agent.request_settings = existing_saved.request_settings
        saved_agent.mcp_task_next_handle = max(
            saved_agent.mcp_task_next_handle,
            existing_saved.mcp_task_next_handle,
        )
    merged_agents[saved_agent_name] = saved_agent

    for other_name, other_snap in stage1.sibling_agent_snapshots.items():
        if other_name == saved_agent_name:
            continue
        if other_name not in merged_agents:
            sibling_copy = other_snap.model_copy(deep=True)
            sibling_copy.history_file = None
            sibling_copy.ptc_store_file = None
            merged_agents[other_name] = sibling_copy

    merged.continuation.agents = merged_agents

    live_wm = dict(live_receipt_watermark) if live_receipt_watermark is not None else None
    if live_wm is not None and live_wm != stage1.receipt_watermark:
        watermark = live_wm
    elif (
        stage1.has_handle_baseline
        and stage1.prev_handle_receipt_watermark is not None
        and existing_snapshot.analysis.receipt_watermark != stage1.prev_handle_receipt_watermark
    ):
        watermark = dict(existing_snapshot.analysis.receipt_watermark)
    elif live_wm is not None:
        watermark = live_wm
    elif stage1.receipt_watermark is not None:
        watermark = dict(stage1.receipt_watermark)
    else:
        watermark = dict(existing_snapshot.analysis.receipt_watermark)
    merged.analysis = SessionAnalysisSnapshot(
        usage_summary=(
            stage1.analysis_usage_summary.model_copy(deep=True)
            if stage1.analysis_usage_summary is not None
            else None
        ),
        context_state={
            name: ctx.model_copy(deep=True) for name, ctx in stage1.analysis_context_state.items()
        },
        receipt_watermark=watermark,
        timing_summary=(
            existing_snapshot.analysis.timing_summary.model_copy(deep=True)
            if existing_snapshot.analysis.timing_summary is not None
            else None
        ),
        provider_diagnostics=[
            diag.model_copy(deep=True) for diag in existing_snapshot.analysis.provider_diagnostics
        ],
        transport_diagnostics=[
            diag.model_copy(deep=True) for diag in existing_snapshot.analysis.transport_diagnostics
        ],
    )

    execution = existing_snapshot.execution.model_copy(deep=True)
    if (
        not checkpoint
        and execution.child_link is not None
        and execution.child_link.tool_name == "hc"
        and execution.status == "running"
    ):
        execution.status = "completed"
        execution.completed_at = last_activity
    merged.execution = execution
    return merged


def capture_session_snapshot(
    *,
    session: Any,
    active_agent: "AgentProtocol",
    agent_registry: Mapping[str, "AgentProtocol"] | None,
    identity: "SessionSaveIdentity",
    resolved_prompts: Mapping[str, str] | None = None,
    refresh_git: bool = True,
    receipt_watermark: Mapping[str, int] | None = None,
) -> SessionSnapshot:
    """Capture the authoritative persisted snapshot for the current runtime state.

    Set ``refresh_git=False`` on frequent mid-turn checkpoints to reuse the
    previously captured git state instead of shelling out to git on every save;
    turn boundaries refresh it.

    ``receipt_watermark`` defaults to the one attached to ``session`` (see
    ``set_session_receipt_watermark``), else the previously persisted one.
    """
    stage1 = capture_save_stage1(
        session=session,
        active_agent=active_agent,
        agent_registry=agent_registry,
        identity=identity,
        resolved_prompts=resolved_prompts,
        refresh_git=refresh_git,
    )
    if receipt_watermark is not None:
        stage1 = replace(stage1, receipt_watermark=dict(receipt_watermark))

    existing_snapshot = _load_existing_session_snapshot(session)
    if existing_snapshot is None:
        in_memory_snapshot = getattr(session, "snapshot", None)
        if isinstance(in_memory_snapshot, SessionSnapshot):
            existing_snapshot = in_memory_snapshot
        else:
            existing_snapshot = seed_session_snapshot(
                session_id=str(getattr(session, "session_id", "session")),
            )

    staged_git = capture_git_snapshot_for_cwd(stage1.git_capture_cwd, refresh=refresh_git)
    session_dir = getattr(session, "directory", None)
    ptc_store_file = _capture_ptc_store_file(
        session_dir=session_dir if isinstance(session_dir, Path) else None,
        agent_name=active_agent.name,
    )
    return merge_save_stage3_snapshot(
        existing_snapshot=existing_snapshot,
        stage1=stage1,
        staged_git=staged_git,
        committed_at=existing_snapshot.last_activity,
        history_filename=None,
        ptc_store_file=ptc_store_file,
        first_user_preview=None,
        last_user_prompt=None,
        prev_handle_last_user_prompt=existing_snapshot.metadata.last_user_prompt,
        checkpoint=not refresh_git,
    )


_RECEIPT_WATERMARK_ATTR = "receipt_watermark"


def session_receipt_watermark(session: Any) -> dict[str, int] | None:
    """The receipt watermark attached to a live session, or ``None`` if never set."""
    value = getattr(session, _RECEIPT_WATERMARK_ATTR, None)
    if not isinstance(value, Mapping):
        return None
    return {
        str(child_id): count
        for child_id, count in value.items()
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0
    }


def set_session_receipt_watermark(session: Any, watermark: Mapping[str, int]) -> None:
    """Attach the receipt watermark so the next snapshot capture persists it."""
    setattr(session, _RECEIPT_WATERMARK_ATTR, dict(watermark))


def _capture_context_state(
    agent: "AgentProtocol",
    *,
    agent_registry: Mapping[str, "AgentProtocol"] | None = None,
) -> dict[str, SessionAgentContextSnapshot]:
    agents = dict(agent_registry or {})
    agents[agent.name] = agent
    compaction = _compaction_settings()
    state: dict[str, SessionAgentContextSnapshot] = {}
    for agent_name, candidate in agents.items():
        usage = candidate.usage_accumulator
        if not isinstance(usage, UsageAccumulator):
            continue
        window = usage.context_window_size
        state[agent_name] = SessionAgentContextSnapshot(
            context_tokens=usage.current_context_tokens,
            context_window=window,
            compaction_trigger_tokens=_compaction_trigger(candidate, compaction, window),
            compaction_auto=compaction.auto if compaction is not None else True,
        )
    return state


def _compaction_settings() -> "CompactionSettings | None":
    try:
        from fast_agent.config import get_settings

        return get_settings().compaction
    except Exception:
        return None


def _compaction_trigger(
    agent: "AgentProtocol",
    compaction: "CompactionSettings | None",
    context_window: int | None,
) -> int | None:
    if compaction is None:
        return None
    from fast_agent.llm.compaction_support import compaction_trigger_tokens

    try:
        return compaction_trigger_tokens(agent.llm, compaction, context_window)
    except Exception:
        # Inspection-only data: a partially constructed LLM must not block a save.
        return None


def clone_session_snapshot_for_fork(
    snapshot: SessionSnapshot,
    *,
    new_session_id: str,
    copied_history_files: Mapping[str, str],
    cloned_at: datetime,
    title: str | None = None,
) -> SessionSnapshot:
    """Clone a persisted snapshot for a forked local session."""
    normalized_cloned_at = normalize_utc_datetime(cloned_at)
    cloned = snapshot.model_copy(deep=True)
    cloned.session_id = new_session_id
    cloned.created_at = normalized_cloned_at
    cloned.last_activity = normalized_cloned_at

    if title is not None:
        cloned.metadata.title = title

    cloned.continuation.lineage = SessionLineageSnapshot(
        forked_from=snapshot.session_id,
        acp_session_id=None,
    )
    cloned.analysis.receipt_watermark = {}
    cloned.metadata.extras.pop(_TURN_COSTS_KEY, None)
    cloned.execution = SessionExecutionSnapshot()

    for agent_snapshot in cloned.continuation.agents.values():
        # Never share live bearer MCP task IDs across forked sessions.
        agent_snapshot.mcp_tasks = []
        history_file = agent_snapshot.history_file
        if history_file is None:
            continue
        agent_snapshot.history_file = copied_history_files.get(history_file)

    return cloned


def _metadata_git_state(metadata: Mapping[str, object]) -> SessionGitStateSnapshot | None:
    raw_git = metadata.get("git")
    if raw_git is None:
        return None
    try:
        git = SessionGitStateSnapshot.model_validate(raw_git)
    except ValueError:
        return None
    if git.started is None and git.current is None:
        return None
    return git


def _seed_metadata_extras(
    metadata: Mapping[str, object],
    session_id: str,
) -> dict[str, JsonValue]:
    extras: dict[str, JsonValue] = {}
    for key, value in metadata.items():
        if key in _LEGACY_METADATA_KEYS:
            continue
        normalized = _normalize_json_value(value, session_id, f"metadata.{key}")
        if normalized.keep:
            extras[key] = normalized.value
    return extras


def _typed_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _git_aware_enabled() -> bool:
    try:
        from fast_agent.config import get_settings

        return get_settings().git_aware
    except Exception:
        return False


def _capture_agent_snapshot_in_memory(
    *,
    agent: "AgentProtocol",
    resolved_prompt: str | None,
) -> SessionAgentSnapshot:
    llm = agent.llm
    request_settings = _capture_request_settings_snapshot(agent)
    model_spec = _capture_model_spec(
        agent=agent,
        request_settings=request_settings,
        existing_snapshot=None,
    )
    shell_runtime_enabled = getattr(agent, "shell_runtime_enabled", None)
    return SessionAgentSnapshot(
        shell_enabled=(shell_runtime_enabled if isinstance(shell_runtime_enabled, bool) else None),
        history_file=None,
        ptc_store_file=None,
        ptc_bindings=(agent.ptc_bindings if isinstance(agent, PtcBindingsProvider) else None),
        ptc_enabled=(agent.ptc_enabled if isinstance(agent, PtcSettingProvider) else None),
        image_gen=(
            agent.image_gen_override
            if isinstance(agent, ImageGenSettingProvider) and agent.image_gen_override is not None
            else None
        ),
        resolved_prompt=resolved_prompt if resolved_prompt is not None else agent.instruction,
        model=(
            llm.model_name if llm is not None and llm.model_name is not None else agent.config.model
        ),
        model_spec=model_spec,
        provider=(llm.provider.config_name if llm is not None else None),
        capability_mode=_capture_agent_capability_mode(_unwrap_history_agent(agent)),
        request_settings=request_settings,
        card_provenance=_capture_card_provenance(agent),
        attachment_refs=_capture_attachment_refs(agent),
        http_mcp_servers=_capture_http_mcp_servers(agent),
        event_subscriptions=_capture_event_subscriptions(agent),
        mcp_tasks=_capture_mcp_tasks(agent),
        mcp_task_next_handle=_capture_mcp_task_next_handle(agent, existing_snapshot=None),
        model_overlay_refs=_capture_model_overlay_refs(agent),
    )


def _ptc_store_filename(agent_name: str) -> str:
    sanitized = agent_name.replace(" ", "_").replace("/", "_").replace("\\", "_")
    sanitized = "".join(c for c in sanitized if c.isalnum() or c in "_-.")
    return f"ptc_store_{sanitized[:100] or 'agent'}.json"


def _capture_ptc_store_file(*, session_dir: Path | None, agent_name: str) -> str | None:
    if session_dir is None:
        return None
    filename = _ptc_store_filename(agent_name)
    return filename if (session_dir / filename).is_file() else None


def _capture_model_spec(
    *,
    agent: "AgentProtocol",
    request_settings: SessionRequestSettingsSnapshot | None,
    existing_snapshot: SessionAgentSnapshot | None,
) -> str | None:
    llm = agent.llm
    base_model_spec: str | None = None
    if llm is not None:
        resolved_model = llm.resolved_model
        selected_model = getattr(resolved_model, "selected_model_name", None)
        if isinstance(selected_model, str):
            selected_model_name = selected_model.strip()
            if selected_model_name:
                base_model_spec = selected_model_name
        if base_model_spec is None and llm.model_name is not None:
            base_model_spec = llm.model_name
    if base_model_spec is None:
        base_model_spec = agent.config.model
    if base_model_spec is None and existing_snapshot is not None:
        base_model_spec = existing_snapshot.model_spec or existing_snapshot.model
    return _apply_request_settings_to_model_spec(base_model_spec, request_settings, llm)


def _capture_agent_capability_mode(
    agent: "AgentProtocol",
) -> SessionAgentCapabilityMode | None:
    from fast_agent.core.agent_capabilities import (
        agent_capability_mode_supported,
        resolve_agent_capability_mode,
    )

    if not agent_capability_mode_supported(agent):
        return None
    return resolve_agent_capability_mode(agent).value


def _capture_request_settings_snapshot(
    agent: "AgentProtocol",
) -> SessionRequestSettingsSnapshot | None:
    llm = agent.llm
    if llm is not None:
        return _request_settings_snapshot_from_params(llm.default_request_params)
    return _request_settings_snapshot_from_params(agent.config.default_request_params)


def _request_settings_snapshot_from_params(
    params: "RequestParams | None",
) -> SessionRequestSettingsSnapshot | None:
    if params is None:
        return None

    snapshot = SessionRequestSettingsSnapshot(
        max_tokens=params.max_tokens,
        temperature=params.temperature,
        top_p=params.top_p,
        top_k=params.top_k,
        min_p=params.min_p,
        presence_penalty=params.presence_penalty,
        frequency_penalty=params.frequency_penalty,
        repetition_penalty=params.repetition_penalty,
        use_history=params.use_history,
        parallel_tool_calls=params.parallel_tool_calls,
        max_iterations=params.max_iterations,
        tool_result_mode=params.tool_result_mode,
        streaming_timeout=params.streaming_timeout,
        streaming_timeout_configured="streaming_timeout" in params.model_fields_set,
        service_tier=params.service_tier,
    )
    return snapshot if snapshot.model_dump(exclude_none=True) else None


def _set_reasoning_query(query: dict[str, str], setting: ReasoningEffortSetting) -> None:
    if "instant" in query:
        # Kimi's instant flag is the inverse of reasoning, and mutually exclusive.
        query["instant"] = "off" if setting.value else "on"
    else:
        query["reasoning"] = setting.query_value()


@dataclass(frozen=True, slots=True)
class SessionReasoningChoice:
    """An explicit choice for one model, including a return to its default level."""

    provider: str
    model: str | None
    setting: ReasoningEffortSetting

    def apply(self, saved: SessionAgentSnapshot | None) -> None:
        if saved is None or saved.provider != self.provider or saved.model != self.model:
            return
        spec = saved.model_spec or saved.model
        if not spec:
            return
        base, _, query = spec.partition("?")
        options = dict(parse_qsl(query, keep_blank_values=True))
        _set_reasoning_query(options, self.setting)
        saved.model_spec = f"{base}?{urlencode(options)}"


def _apply_request_settings_to_model_spec(
    model_spec: str | None,
    request_settings: SessionRequestSettingsSnapshot | None,
    llm: "FastAgentLLMProtocol | None",
) -> str | None:
    if model_spec is None:
        return None

    normalized_model_spec = model_spec.strip()
    if not normalized_model_spec:
        return None

    base_model_spec, _, query = normalized_model_spec.partition("?")
    query_params = dict(parse_qsl(query, keep_blank_values=True))
    if request_settings is not None and request_settings.service_tier is not None:
        query_params["service_tier"] = request_settings.service_tier
    if llm is not None:
        # The selected model (including presets) reflects launch, not later F6 or
        # /model reasoning changes. Resume must use the live selection instead.
        setting = getattr(llm, "reasoning_effort", None)
        if isinstance(setting, ReasoningEffortSetting):
            configured = llm.resolved_model.model_config.reasoning_effort
            spec = llm.reasoning_effort_spec
            initial = configured or (spec.default if spec else None)
            if setting != initial:
                _set_reasoning_query(query_params, setting)
        explicit_context_window = getattr(llm, "_explicit_context_window", None)
        if isinstance(explicit_context_window, int) and "context_window" not in query_params:
            query_params["context_window"] = str(explicit_context_window)
        if llm.web_search_supported:
            query_params["web_search"] = "on" if llm.web_search_enabled else "off"
        if llm.x_search_supported:
            query_params["x_search"] = "on" if llm.x_search_enabled else "off"
        if llm.web_fetch_supported:
            query_params["web_fetch"] = "on" if llm.web_fetch_enabled else "off"
    encoded_query = urlencode(query_params)
    if not encoded_query:
        return base_model_spec
    return f"{base_model_spec}?{encoded_query}"


def _capture_card_provenance(agent: "AgentProtocol") -> list[SessionCardProvenanceRef]:
    source_path = agent.config.source_path
    if source_path is None:
        return []
    return [SessionCardProvenanceRef(ref=str(_normalize_path_in_memory(source_path)))]


def _session_only_mcp_names(agent: "AgentProtocol") -> set[str]:
    """A live editor target may shadow a different server under the same name on resume."""
    from fast_agent.mcp.server_config import McpConfig

    config = getattr(_unwrap_history_agent(agent), "mcp_config", None)
    return config.session_attachment_names() if isinstance(config, McpConfig) else set()


def _capture_attachment_refs(agent: "AgentProtocol") -> list[SessionAttachmentRef]:
    refs: list[SessionAttachmentRef] = []
    list_servers = getattr(agent, "list_attached_mcp_servers", None)
    if callable(list_servers):
        servers = list_servers()
        if isinstance(servers, Sequence) and not isinstance(servers, (str, bytes)):
            temporary = _session_only_mcp_names(agent)
            refs.extend(
                SessionAttachmentRef(ref=f"mcp_server:{server_name}")
                for server_name in sorted(server for server in servers if isinstance(server, str))
                if server_name not in temporary
            )
    if isinstance(agent, AgentBackedToolProvider):
        child_names = sorted(
            child_name
            for child_agent in agent.agent_backed_tools.values()
            if isinstance(child_name := getattr(child_agent, "name", None), str)
        )
        refs.extend(
            SessionAttachmentRef(ref=f"agent_tool:{child_name}") for child_name in child_names
        )
    return refs


def is_credential_free_http_mcp_url(url: str) -> bool:
    """Return True when *url* is a valid http(s) URL without embedded userinfo."""
    stripped = url.strip()
    if not stripped:
        return False
    try:
        parsed = urlsplit(stripped)
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if not parsed.netloc or not parsed.hostname:
        return False
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False
    return True


def _has_non_ambient_headers(url: str, headers: Mapping[str, str] | None) -> bool:
    if not headers:
        return False
    from fast_agent.mcp.hf_auth import add_hf_auth_header

    ambient = add_hf_auth_header(url, None)
    return ambient is None or dict(headers) != ambient


def _unwrap_history_agent(agent: "AgentProtocol") -> "AgentProtocol":
    from fast_agent.session.history_agent import HistoryAgent

    return agent.agent if isinstance(agent, HistoryAgent) else agent


def _capture_http_mcp_servers(agent: "AgentProtocol") -> list[SessionHttpMcpServerSnapshot]:
    source_agent = _unwrap_history_agent(agent)
    list_configs = getattr(source_agent, "list_attached_mcp_server_configs", None)
    if not callable(list_configs):
        return []
    configs = list_configs()
    if not isinstance(configs, Mapping):
        return []

    temporary = _session_only_mcp_names(source_agent)
    snapshots: list[SessionHttpMcpServerSnapshot] = []
    for server_name, config in sorted(configs.items()):
        if not isinstance(server_name, str) or server_name in temporary:
            continue
        if config.management != "client":
            continue
        if config.transport not in ("http", "sse"):
            continue
        if config.access_token:
            continue
        if not config.url or not is_credential_free_http_mcp_url(config.url):
            continue
        if _has_non_ambient_headers(config.url, config.headers):
            continue
        snapshots.append(
            SessionHttpMcpServerSnapshot(
                name=server_name,
                url=config.url.strip(),
                transport=config.transport,
                protocol_mode=config.protocol_mode,
            )
        )
    return snapshots


def _capture_event_subscriptions(
    agent: "AgentProtocol",
) -> list[SessionEventSubscriptionSnapshot]:
    from fast_agent.mcp.types import McpAgentProtocol

    source_agent = _unwrap_history_agent(agent)
    if not isinstance(source_agent, McpAgentProtocol):
        return []
    subscriptions = source_agent.aggregator.list_active_event_subscriptions()

    temporary = _session_only_mcp_names(source_agent)
    snapshots: list[SessionEventSubscriptionSnapshot] = []
    for subscription in subscriptions:
        if subscription.server_name in temporary:
            continue
        snapshots.append(
            SessionEventSubscriptionSnapshot(
                server=subscription.server_name,
                name=subscription.name,
                arguments=dict(subscription.arguments),
                wake=subscription.wake,
                once=subscription.once,
                min_poll_ms=subscription.min_poll_ms,
                origin=subscription.origin,
                cursor=subscription.consumed_cursor,
                delivery=subscription.delivery,
            )
        )
    return snapshots


def _capture_mcp_task_next_handle(
    agent: "AgentProtocol",
    *,
    existing_snapshot: SessionAgentSnapshot | None = None,
) -> int:
    from fast_agent.mcp.types import McpAgentProtocol

    existing = existing_snapshot.mcp_task_next_handle if existing_snapshot is not None else 1
    source_agent = _unwrap_history_agent(agent)
    if not isinstance(source_agent, McpAgentProtocol):
        return existing
    return max(existing, source_agent.aggregator.task_next_handle_num())


def _capture_mcp_tasks(
    agent: "AgentProtocol",
) -> list[SessionMcpTaskSnapshot]:
    from fast_agent.mcp.types import McpAgentProtocol

    source_agent = _unwrap_history_agent(agent)
    if not isinstance(source_agent, McpAgentProtocol):
        return []
    if not source_agent.aggregator.has_tracked_tasks():
        return []

    manager = source_agent.aggregator.tasks
    snapshots: list[SessionMcpTaskSnapshot] = []
    for entry in manager.persistable_entries():
        pending_item = manager.pending_inbox_item(entry.handle)
        is_pending_terminal = entry.is_terminal and pending_item is not None
        snapshots.append(
            SessionMcpTaskSnapshot(
                handle=entry.handle,
                remote_task_id=entry.remote_task_id,
                server=source_agent.aggregator.server_display_name(entry.server_name),
                server_identity=entry.server_identity
                or source_agent.aggregator.server_identity(entry.server_name),
                tool_name=entry.tool_name,
                status=entry.status,
                status_message=entry.status_message,
                created_at=entry.created_at,
                last_updated_at=entry.last_updated_at,
                ttl_ms=entry.ttl_ms,
                poll_interval_ms=entry.poll_interval_ms,
                wake=entry.wake,
                answered_input_keys=sorted(entry.answered_input_keys),
                expired=entry.expired if is_pending_terminal else False,
                terminal_detail=pending_item.detail
                if is_pending_terminal and pending_item is not None
                else None,
                terminal_is_error=(
                    bool(entry.result.is_error)
                    if is_pending_terminal and entry.result is not None
                    else False
                ),
                terminal_result=(
                    entry.result.model_dump(mode="json", by_alias=True, exclude_none=True)
                    if is_pending_terminal and entry.result is not None
                    else None
                ),
                terminal_error=(
                    entry.error.model_dump(mode="json", by_alias=True, exclude_none=True)
                    if is_pending_terminal and entry.error is not None
                    else None
                ),
                pending_wake=is_pending_terminal,
            )
        )
    return snapshots


def _capture_model_overlay_refs(agent: "AgentProtocol") -> list[SessionModelOverlayRef]:
    llm = agent.llm
    if llm is None:
        return []
    overlay = llm.resolved_model.overlay
    if overlay is None:
        return []
    ref = SessionModelOverlayRef(ref=str(_normalize_path_in_memory(overlay.manifest_path)))
    if ref.ephemeral_source:
        connection = overlay.manifest.connection
        url = connection.base_url
        if url and is_credential_free_http_mcp_url(url):
            ref.endpoint_url = urlsplit(url)._replace(query="", fragment="").geturl()
        ref.requires_auth = (
            connection.auth in {"env", "secret_ref"}
            or overlay.override_api_key is not None
            or ref.endpoint_url is None
        )
    return [ref]


def _capture_usage_summary(
    agent: "AgentProtocol",
    *,
    agent_registry: Mapping[str, "AgentProtocol"] | None = None,
) -> SessionUsageSummarySnapshot | None:
    candidates: list[AgentProtocol] = list(agent_registry.values()) if agent_registry else [agent]
    if agent not in candidates:
        candidates.insert(0, agent)

    accumulators: list[UsageAccumulator] = []
    seen_ids: set[int] = set()
    for candidate in candidates:
        acc = candidate.usage_accumulator
        if isinstance(acc, UsageAccumulator) and id(acc) not in seen_ids:
            seen_ids.add(id(acc))
            accumulators.append(acc)

    if not accumulators:
        return None

    prompt_total = 0
    prompt_complete = True
    completion_total = 0
    completion_complete = True
    cache_read_total = 0
    cache_read_complete = True
    provider_attempts = 0
    tool_calls = 0
    models: set[str] = set()
    cost_total = 0.0
    cost_complete = True
    any_turns = False
    all_turns: list[TurnUsage] = []

    for acc in accumulators:
        summary = acc.summary
        if summary.provider_attempts <= 0:
            continue
        any_turns = True
        provider_attempts += summary.provider_attempts
        tool_calls += summary.tool_calls
        if summary.prompt.total is None:
            prompt_complete = False
        else:
            prompt_total += summary.prompt.total
        if summary.completion.total is None:
            completion_complete = False
        else:
            completion_total += summary.completion.total
        if summary.prompt.cache_read is None:
            cache_read_complete = False
        else:
            cache_read_total += summary.prompt.cache_read
        all_turns.extend(acc.turns)
        for turn in acc.turns:
            if turn.model:
                models.add(turn.model)
            if turn.cost_usd is None:
                cost_complete = False
            else:
                cost_total += turn.cost_usd

    if not any_turns:
        return None

    resolved_prompt = prompt_total if prompt_complete else None
    resolved_completion = completion_total if completion_complete else None
    resolved_total = (
        resolved_prompt + resolved_completion
        if resolved_prompt is not None and resolved_completion is not None
        else None
    )
    resolved_model = (
        next(iter(models)) if len(models) == 1 else ("multiple" if len(models) > 1 else None)
    )
    resolved_cost = cost_total if cost_complete else None
    if resolved_cost is None:
        # Providers that do not report cost are priced from the catalog; a partial
        # rollup is a lower bound across the calls that could be priced.
        resolved_cost = aggregate_priced_attempts(all_turns).cost_usd
    snapshot = SessionUsageSummarySnapshot(
        prompt_tokens=resolved_prompt,
        completion_tokens=resolved_completion,
        total_tokens=resolved_total,
        cache_read_tokens=cache_read_total if cache_read_complete else None,
        provider_attempts=provider_attempts,
        tool_calls=tool_calls,
        model=resolved_model,
        cost_usd=resolved_cost,
    )
    return snapshot if snapshot.model_dump(exclude_none=True) else None


def _load_existing_session_snapshot(session: Any) -> SessionSnapshot | None:
    session_dir = getattr(session, "directory", None)
    if not isinstance(session_dir, Path):
        return None
    from .format import is_journal

    if is_journal(session_dir):
        from .journal.application import read_profile

        return read_profile(session_dir)
    metadata_file = session_dir / "session.json"
    if not metadata_file.exists():
        return None
    try:
        with metadata_file.open(encoding="utf-8") as handle:
            return load_session_snapshot(json.load(handle))
    except Exception:
        return None


def _normalize_json_value(
    value: object,
    session_id: str,
    field_name: str,
) -> _NormalizedJsonValue:
    if value is None or isinstance(value, bool | int | float | str):
        return _NormalizedJsonValue(keep=True, value=value)
    if isinstance(value, list):
        normalized_list: list[JsonValue] = []
        for index, item in enumerate(value):
            normalized_item = _normalize_json_value(item, session_id, f"{field_name}[{index}]")
            if not normalized_item.keep:
                return _NormalizedJsonValue(keep=False, value=None)
            normalized_list.append(normalized_item.value)
        return _NormalizedJsonValue(keep=True, value=normalized_list)
    mapping = _as_object_mapping(value)
    if mapping is not None:
        normalized_dict: dict[str, JsonValue] = {}
        for key, item in mapping.items():
            normalized_item = _normalize_json_value(item, session_id, f"{field_name}.{key}")
            if not normalized_item.keep:
                return _NormalizedJsonValue(keep=False, value=None)
            normalized_dict[key] = normalized_item.value
        return _NormalizedJsonValue(keep=True, value=normalized_dict)

    _warn_legacy_issue(
        session_id,
        f"{field_name} is not JSON-compatible and will be dropped from session extras",
    )
    return _NormalizedJsonValue(keep=False, value=None)


def _as_object_mapping(value: object) -> dict[str, object] | None:
    if not isinstance(value, Mapping):
        return None

    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            return None
        result[key] = item
    return result


def _warn_legacy_issue(session_id: str, message: str) -> None:
    warnings.warn(f"Session {session_id}: {message}", UserWarning, stacklevel=3)
