"""Typed persisted session snapshot models and compatibility helpers."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable
from urllib.parse import parse_qsl, urlencode, urlsplit

from pydantic import BaseModel, ConfigDict, Field

from fast_agent.interfaces import AgentBackedToolProvider
from fast_agent.llm.usage_tracking import UsageAccumulator
from fast_agent.ptc.catalog import PtcBindings  # noqa: TC001 - Pydantic validates the snapshot field

if TYPE_CHECKING:
    from fast_agent.interfaces import AgentProtocol, FastAgentLLMProtocol
    from fast_agent.llm.request_params import RequestParams
    from fast_agent.ptc.store import SandboxStore
    from fast_agent.session.identity import SessionSaveIdentity
    from fast_agent.session.session_manager import Session, SessionInfo

SESSION_SNAPSHOT_SCHEMA_VERSION = 8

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

    model_config = ConfigDict(extra="forbid")

    cwd: str
    repository_root: str
    commit: str
    captured_at: datetime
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
    # Values programmatic tool calling code kept with store(), written beside the history.
    ptc_store_file: str | None = None
    ptc_bindings: PtcBindings | None = None
    # Whether the session used programmatic tool calling; resumed sessions keep it.
    ptc_enabled: bool | None = None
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


class SessionAnalysisSnapshot(BaseModel):
    """Persisted analysis and diagnostics that are not live runtime truth."""

    model_config = ConfigDict(extra="forbid")

    usage_summary: SessionUsageSummarySnapshot | None = None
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

    model_config = ConfigDict(extra="forbid")

    core_id: str | None = None
    terminal_id: str
    active: bool = True
    updated_at: datetime | None = None


class SessionExecutionSnapshot(BaseModel):
    """Execution lifecycle metadata for a persisted session."""

    model_config = ConfigDict(extra="forbid")

    resumable: bool = True
    child_link: SessionChildLinkSnapshot | None = None
    status: SessionExecutionStatus = "completed"
    started_at: datetime | None = None
    completed_at: datetime | None = None
    terminal_attachment: SessionTerminalAttachmentSnapshot | None = None


class SessionSnapshot(BaseModel):
    """Versioned persisted session snapshot.

    Phase 1 keeps SessionInfo as the public compatibility view while this model
    becomes the typed owner of ``session.json`` parsing and serialization.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[8] = SESSION_SNAPSHOT_SCHEMA_VERSION
    session_id: str
    created_at: datetime
    last_activity: datetime
    metadata: SessionMetadataSnapshot = Field(default_factory=SessionMetadataSnapshot)
    continuation: SessionContinuationSnapshot = Field(default_factory=SessionContinuationSnapshot)
    analysis: SessionAnalysisSnapshot = Field(default_factory=SessionAnalysisSnapshot)
    execution: SessionExecutionSnapshot = Field(default_factory=SessionExecutionSnapshot)


@runtime_checkable
class PtcSettingProvider(Protocol):
    """An agent whose programmatic tool calling setting is saved with its session."""

    @property
    def ptc_enabled(self) -> bool | None: ...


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
    if raw_schema_version is None:
        return synthesize_legacy_session_snapshot(payload_mapping)
    if raw_schema_version == 2:
        payload_mapping = _migrate_v2_session_snapshot(payload_mapping)
        raw_schema_version = 3
    if raw_schema_version == 3:
        payload_mapping = _migrate_v3_session_snapshot(payload_mapping)
        raw_schema_version = 4
    if raw_schema_version == 4:
        payload_mapping = _migrate_v4_session_snapshot(payload_mapping)
        raw_schema_version = 5
    if raw_schema_version == 5:
        payload_mapping = _migrate_v5_session_snapshot(payload_mapping)
        raw_schema_version = 6
    if raw_schema_version == 6:
        payload_mapping = _migrate_v6_session_snapshot(payload_mapping)
        raw_schema_version = 7
    if raw_schema_version == 7:
        payload_mapping = _migrate_v7_session_snapshot(payload_mapping)
        raw_schema_version = SESSION_SNAPSHOT_SCHEMA_VERSION
    if raw_schema_version != SESSION_SNAPSHOT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported session snapshot schema version: {raw_schema_version!r}")
    snapshot = SessionSnapshot.model_validate(payload_mapping)
    snapshot.created_at = _normalize_session_timestamp(snapshot.created_at)
    snapshot.last_activity = _normalize_session_timestamp(snapshot.last_activity)
    return snapshot


def _migrate_v2_session_snapshot(payload: Mapping[str, object]) -> dict[str, object]:
    """Import the v2 usage-summary names into the current snapshot shape."""

    migrated = dict(payload)
    analysis = _as_object_mapping(migrated.get("analysis"))
    if analysis is not None:
        migrated_analysis = dict(analysis)
        usage_summary = _as_object_mapping(migrated_analysis.get("usage_summary"))
        if usage_summary is not None:
            migrated_summary = dict(usage_summary)
            if "input_tokens" in migrated_summary:
                migrated_summary["prompt_tokens"] = migrated_summary.pop("input_tokens")
            if "output_tokens" in migrated_summary:
                migrated_summary["completion_tokens"] = migrated_summary.pop("output_tokens")
            migrated_analysis["usage_summary"] = migrated_summary
        migrated["analysis"] = migrated_analysis
    migrated["schema_version"] = 3
    return migrated


def _migrate_v3_session_snapshot(payload: Mapping[str, object]) -> dict[str, object]:
    """Add execution metadata introduced with the v4 session snapshot."""

    migrated = dict(payload)
    migrated["execution"] = {
        "resumable": True,
        "child_link": None,
        "status": "completed",
        "started_at": None,
        "completed_at": None,
    }
    migrated["schema_version"] = 4
    return migrated


def _migrate_v4_session_snapshot(payload: Mapping[str, object]) -> dict[str, object]:
    """Add per-agent capability mode introduced with the v5 snapshot."""

    migrated = dict(payload)
    migrated["schema_version"] = 5
    return migrated


def _migrate_v5_session_snapshot(payload: Mapping[str, object]) -> dict[str, object]:
    """Add the per-agent PTC store file introduced with the v6 snapshot."""

    migrated = dict(payload)
    migrated["schema_version"] = 6
    return migrated


def _migrate_v6_session_snapshot(payload: Mapping[str, object]) -> dict[str, object]:
    """Add the per-agent PTC setting introduced with the v7 snapshot.

    Older sessions have none, so they resume with the PTC setting resolved at startup.
    """

    migrated = dict(payload)
    migrated["schema_version"] = 7
    return migrated


def _migrate_v7_session_snapshot(payload: Mapping[str, object]) -> dict[str, object]:
    """Add terminal attachment, hc child links, and usage rollup fields in v8."""

    migrated = dict(payload)
    migrated["schema_version"] = SESSION_SNAPSHOT_SCHEMA_VERSION
    return migrated


def synthesize_legacy_session_snapshot(payload: Mapping[str, object]) -> SessionSnapshot:
    """Synthesize a current snapshot from a legacy unversioned v1 payload."""
    session_id = _legacy_session_id(payload)
    now = datetime.now()

    raw_metadata = payload.get("metadata")
    metadata_mapping = _as_object_mapping(raw_metadata)
    if raw_metadata is not None and metadata_mapping is None:
        _warn_legacy_issue(
            session_id,
            "legacy session metadata must be an object; ignoring malformed metadata",
        )

    metadata = SessionMetadataSnapshot(
        title=_optional_str(metadata_mapping, "title", session_id),
        label=_optional_str(metadata_mapping, "label", session_id),
        first_user_preview=_optional_str(metadata_mapping, "first_user_preview", session_id),
        last_user_prompt=_optional_str(metadata_mapping, "last_user_prompt", session_id),
        pinned=_optional_bool(metadata_mapping, "pinned", session_id, default=False),
        extras=_legacy_metadata_extras(metadata_mapping, session_id),
    )

    continuation = SessionContinuationSnapshot(
        active_agent=_optional_str(metadata_mapping, "agent_name", session_id),
        cwd=_optional_str(metadata_mapping, "cwd", session_id),
        git=_optional_git_state(metadata_mapping, session_id),
        lineage=SessionLineageSnapshot(
            forked_from=_optional_str(metadata_mapping, "forked_from", session_id),
            acp_session_id=_optional_str(metadata_mapping, "acp_session_id", session_id),
        ),
        agents=_legacy_agents(payload, metadata_mapping, session_id),
    )

    return SessionSnapshot(
        session_id=session_id,
        created_at=_legacy_timestamp(payload.get("created_at"), "created_at", session_id, now),
        last_activity=_legacy_timestamp(
            payload.get("last_activity"), "last_activity", session_id, now
        ),
        metadata=metadata,
        continuation=continuation,
    )


def snapshot_from_session_info(info: "SessionInfo") -> SessionSnapshot:
    """Build a typed snapshot from the compatibility-facing SessionInfo view."""
    metadata_dict = info.metadata if isinstance(info.metadata, dict) else {}
    metadata = SessionMetadataSnapshot(
        title=_typed_str(metadata_dict.get("title")),
        label=_typed_str(metadata_dict.get("label")),
        first_user_preview=_typed_str(metadata_dict.get("first_user_preview")),
        last_user_prompt=_typed_str(metadata_dict.get("last_user_prompt")),
        pinned=metadata_dict.get("pinned") is True,
        extras=_session_info_metadata_extras(metadata_dict, info.name),
    )

    agents = _agents_from_session_info(info)
    continuation = SessionContinuationSnapshot(
        active_agent=_typed_str(metadata_dict.get("agent_name")),
        cwd=_typed_str(metadata_dict.get("cwd")),
        git=_metadata_git_state(metadata_dict),
        lineage=SessionLineageSnapshot(
            forked_from=_typed_str(metadata_dict.get("forked_from")),
            acp_session_id=_typed_str(metadata_dict.get("acp_session_id")),
        ),
        agents=agents,
    )

    return SessionSnapshot(
        session_id=info.name,
        created_at=info.created_at,
        last_activity=info.last_activity,
        metadata=metadata,
        continuation=continuation,
        analysis=SessionAnalysisSnapshot(),
    )


def capture_session_snapshot(
    *,
    session: "Session",
    active_agent: "AgentProtocol",
    agent_registry: Mapping[str, "AgentProtocol"] | None,
    identity: "SessionSaveIdentity",
    resolved_prompts: Mapping[str, str] | None = None,
    refresh_git: bool = True,
) -> SessionSnapshot:
    """Capture the authoritative persisted snapshot for the current runtime state.

    Set ``refresh_git=False`` on frequent mid-turn checkpoints to reuse the
    previously captured git state instead of shelling out to git on every save;
    turn boundaries refresh it.
    """
    snapshot = snapshot_from_session_info(session.info)
    existing_snapshot = _load_existing_session_snapshot(session)
    if existing_snapshot is not None:
        snapshot.execution = existing_snapshot.execution.model_copy(deep=True)

    snapshot.continuation.active_agent = active_agent.name
    snapshot.continuation.cwd = _capture_continuation_cwd(
        compatibility_snapshot=snapshot,
        existing_snapshot=existing_snapshot,
        identity=identity,
    )
    snapshot.continuation.git = _capture_git_state_snapshot(
        snapshot=snapshot,
        existing_snapshot=existing_snapshot,
        identity=identity,
        refresh=refresh_git,
    )
    snapshot.continuation.lineage = _capture_lineage_snapshot(
        compatibility_snapshot=snapshot,
        existing_snapshot=existing_snapshot,
        identity=identity,
    )
    snapshot.continuation.agents = _capture_agent_snapshots(
        session=session,
        active_agent=active_agent,
        agent_registry=agent_registry,
        compatibility_snapshot=snapshot,
        existing_snapshot=existing_snapshot,
        resolved_prompts=resolved_prompts,
    )
    snapshot.analysis = SessionAnalysisSnapshot(
        usage_summary=_capture_usage_summary(active_agent, agent_registry=agent_registry),
    )
    return snapshot


def session_info_from_snapshot(snapshot: SessionSnapshot) -> "SessionInfo":
    """Project a typed snapshot into the existing SessionInfo compatibility view."""
    from fast_agent.session.session_manager import SessionInfo

    history_files, history_map = _history_files_from_snapshot(snapshot)
    metadata = snapshot.metadata.extras.copy()
    metadata.update(_metadata_fields_from_snapshot(snapshot))
    if history_map:
        metadata["last_history_by_agent"] = history_map

    return SessionInfo(
        name=snapshot.session_id,
        created_at=snapshot.created_at,
        last_activity=snapshot.last_activity,
        history_files=history_files,
        metadata=metadata,
    )


def _metadata_fields_from_snapshot(snapshot: SessionSnapshot) -> dict[str, JsonValue]:
    metadata: dict[str, JsonValue] = {}
    if snapshot.metadata.title is not None:
        metadata["title"] = snapshot.metadata.title
    if snapshot.metadata.label is not None:
        metadata["label"] = snapshot.metadata.label
    if snapshot.metadata.first_user_preview is not None:
        metadata["first_user_preview"] = snapshot.metadata.first_user_preview
    if snapshot.metadata.last_user_prompt is not None:
        metadata["last_user_prompt"] = snapshot.metadata.last_user_prompt
    if snapshot.metadata.pinned:
        metadata["pinned"] = True
    if snapshot.continuation.active_agent is not None:
        metadata["agent_name"] = snapshot.continuation.active_agent
    if snapshot.continuation.cwd is not None:
        metadata["cwd"] = snapshot.continuation.cwd
    if snapshot.continuation.git is not None:
        metadata["git"] = snapshot.continuation.git.model_dump(mode="json", exclude_none=True)
    if snapshot.continuation.lineage.forked_from is not None:
        metadata["forked_from"] = snapshot.continuation.lineage.forked_from
    if snapshot.continuation.lineage.acp_session_id is not None:
        metadata["acp_session_id"] = snapshot.continuation.lineage.acp_session_id
    return metadata


def _history_files_from_snapshot(
    snapshot: SessionSnapshot,
) -> tuple[list[str], dict[str, JsonValue]]:
    history_files: list[str] = []
    history_map: dict[str, JsonValue] = {}
    for agent_name, agent_snapshot in snapshot.continuation.agents.items():
        history_file = agent_snapshot.history_file
        if history_file is None:
            continue
        history_map[agent_name] = history_file
        if history_file not in history_files:
            history_files.append(history_file)

    return history_files, history_map


def clone_session_snapshot_for_fork(
    snapshot: SessionSnapshot,
    *,
    new_session_id: str,
    copied_history_files: Mapping[str, str],
    cloned_at: datetime,
    title: str | None = None,
) -> SessionSnapshot:
    """Clone a persisted snapshot for a forked local session."""
    cloned = snapshot.model_copy(deep=True)
    cloned.session_id = new_session_id
    cloned.created_at = cloned_at
    cloned.last_activity = cloned_at

    if title is not None:
        cloned.metadata.title = title

    cloned.continuation.lineage = SessionLineageSnapshot(
        forked_from=snapshot.session_id,
        acp_session_id=None,
    )
    cloned.execution = SessionExecutionSnapshot()

    for agent_snapshot in cloned.continuation.agents.values():
        # Never share live bearer MCP task IDs across forked sessions.
        agent_snapshot.mcp_tasks = []
        history_file = agent_snapshot.history_file
        if history_file is None:
            continue
        agent_snapshot.history_file = copied_history_files.get(history_file)

    return cloned


def _legacy_session_id(payload: Mapping[str, object]) -> str:
    for key in ("name", "session_id"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    raise ValueError("Legacy session payload is missing a usable session id")


def _legacy_timestamp(
    value: object,
    field_name: str,
    session_id: str,
    fallback: datetime,
) -> datetime:
    if isinstance(value, datetime):
        return _normalize_session_timestamp(value)
    if isinstance(value, str):
        try:
            return _normalize_session_timestamp(datetime.fromisoformat(value))
        except ValueError:
            _warn_legacy_issue(
                session_id,
                f"legacy session {field_name!r} is not a valid ISO timestamp; using current time",
            )
            return fallback
    if value is not None:
        _warn_legacy_issue(
            session_id,
            f"legacy session {field_name!r} must be a string timestamp; using current time",
        )
    return fallback


def _normalize_session_timestamp(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _legacy_metadata_extras(
    metadata: Mapping[str, object] | None,
    session_id: str,
) -> dict[str, JsonValue]:
    if metadata is None:
        return {}

    extras: dict[str, JsonValue] = {}
    for key, value in metadata.items():
        if key in _LEGACY_METADATA_KEYS:
            continue
        normalized = _normalize_json_value(value, session_id, f"metadata.{key}")
        if normalized.keep:
            extras[key] = normalized.value
    return extras


def _legacy_agents(
    payload: Mapping[str, object],
    metadata: Mapping[str, object] | None,
    session_id: str,
) -> dict[str, SessionAgentSnapshot]:
    agents: dict[str, SessionAgentSnapshot] = {}

    raw_history_map = metadata.get("last_history_by_agent") if metadata is not None else None
    history_mapping = _as_object_mapping(raw_history_map)
    if history_mapping is not None:
        for agent_name, history_file in history_mapping.items():
            if not isinstance(history_file, str):
                _warn_legacy_issue(
                    session_id,
                    f"legacy last_history_by_agent[{agent_name!r}] must be a string; skipping entry",
                )
                continue
            agents[agent_name] = SessionAgentSnapshot(history_file=history_file)
        return agents

    if raw_history_map is not None:
        _warn_legacy_issue(
            session_id,
            "legacy last_history_by_agent must be an object; falling back to history_files",
        )

    raw_history_files = payload.get("history_files")
    if not isinstance(raw_history_files, list):
        if raw_history_files is not None:
            _warn_legacy_issue(
                session_id,
                "legacy history_files must be a list when present; ignoring malformed history_files",
            )
        return agents

    for history_file in raw_history_files:
        if not isinstance(history_file, str):
            _warn_legacy_issue(
                session_id,
                "legacy history_files contains a non-string entry; skipping entry",
            )
            continue
        if history_file.endswith("_previous.json"):
            continue
        agent_name = _history_agent_name(history_file)
        agents[agent_name] = SessionAgentSnapshot(history_file=history_file)

    return agents


def _optional_str(
    mapping: Mapping[str, object] | None,
    key: str,
    session_id: str,
) -> str | None:
    if mapping is None or key not in mapping:
        return None
    value = mapping[key]
    if value is None:
        return None
    if isinstance(value, str):
        return value
    _warn_legacy_issue(session_id, f"legacy metadata.{key} must be a string; ignoring value")
    return None


def _optional_bool(
    mapping: Mapping[str, object] | None,
    key: str,
    session_id: str,
    *,
    default: bool,
) -> bool:
    if mapping is None or key not in mapping:
        return default
    value = mapping[key]
    if isinstance(value, bool):
        return value
    if value is not None:
        _warn_legacy_issue(session_id, f"legacy metadata.{key} must be a boolean; using default")
    return default


def _optional_git_state(
    mapping: Mapping[str, object] | None,
    session_id: str,
) -> SessionGitStateSnapshot | None:
    if mapping is None:
        return None
    raw_git = mapping.get("git")
    if raw_git is None:
        return None
    if not isinstance(raw_git, Mapping):
        _warn_legacy_issue(session_id, "legacy metadata.git must be an object; ignoring value")
        return None
    git_mapping: dict[str, object] = {}
    for key, value in raw_git.items():
        if not isinstance(key, str):
            _warn_legacy_issue(
                session_id,
                "legacy metadata.git keys must be strings; ignoring value",
            )
            return None
        git_mapping[key] = value
    return _metadata_git_state(git_mapping)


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


def _session_info_metadata_extras(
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


def _agents_from_session_info(info: "SessionInfo") -> dict[str, SessionAgentSnapshot]:
    metadata = info.metadata if isinstance(info.metadata, dict) else {}
    agents: dict[str, SessionAgentSnapshot] = {}

    history_map = metadata.get("last_history_by_agent")
    if isinstance(history_map, Mapping):
        for agent_name, history_file in history_map.items():
            if isinstance(agent_name, str) and isinstance(history_file, str):
                agents[agent_name] = SessionAgentSnapshot(history_file=history_file)

    for history_file in info.history_files:
        if history_file.endswith("_previous.json"):
            continue
        agent_name = _history_agent_name(history_file)
        agents[agent_name] = SessionAgentSnapshot(history_file=history_file)

    return agents


def _history_agent_name(filename: str) -> str:
    path = Path(filename)
    stem = path.stem
    stem = stem.removeprefix("history_")
    stem = stem.removesuffix("_previous")
    return stem or "agent"


def _typed_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _capture_continuation_cwd(
    *,
    compatibility_snapshot: SessionSnapshot,
    existing_snapshot: SessionSnapshot | None,
    identity: "SessionSaveIdentity",
) -> str | None:
    if identity.session_cwd is not None:
        return str(identity.session_cwd)
    if compatibility_snapshot.continuation.cwd is not None:
        return compatibility_snapshot.continuation.cwd
    if existing_snapshot is not None:
        return existing_snapshot.continuation.cwd
    return None


def _capture_git_state_snapshot(
    *,
    snapshot: SessionSnapshot,
    existing_snapshot: SessionSnapshot | None,
    identity: "SessionSaveIdentity",
    refresh: bool = True,
) -> SessionGitStateSnapshot | None:
    existing_git = existing_snapshot.continuation.git if existing_snapshot is not None else None
    if not refresh and (snapshot.continuation.git or existing_git):
        # Checkpoint saves reuse the captured state; a session's very first
        # save still captures so provenance survives a mid-turn crash. Prefer
        # session.json because SessionInfo may retain older compatibility data
        # after a full save refreshes the persisted snapshot.
        return existing_git or snapshot.continuation.git
    if not _git_aware_enabled():
        return snapshot.continuation.git or existing_git

    cwd = _git_capture_cwd(snapshot=snapshot, identity=identity)
    if cwd is None:
        return snapshot.continuation.git or existing_git

    from fast_agent.session.git_metadata import capture_git_metadata

    captured = capture_git_metadata(cwd)
    if captured is None:
        return snapshot.continuation.git or existing_git

    current = SessionGitSnapshot(
        cwd=captured.cwd,
        repository_root=captured.repository_root,
        commit=captured.commit,
        captured_at=captured.captured_at,
        remote_url=captured.remote_url,
        github_repository=captured.github_repository,
        branch=captured.branch,
        dirty=captured.dirty,
    )
    return SessionGitStateSnapshot(
        started=(
            existing_git.started
            if existing_git is not None and existing_git.started is not None
            else current
        ),
        current=current,
    )


def _git_aware_enabled() -> bool:
    try:
        from fast_agent.config import get_settings

        return get_settings().git_aware
    except Exception:
        return False


def _git_capture_cwd(
    *,
    snapshot: SessionSnapshot,
    identity: "SessionSaveIdentity",
) -> Path | None:
    if snapshot.continuation.cwd is not None:
        return Path(snapshot.continuation.cwd).expanduser().resolve()
    if identity.session_cwd is not None:
        return identity.session_cwd.expanduser().resolve()
    return identity.manager.workspace_dir


def _capture_lineage_snapshot(
    *,
    compatibility_snapshot: SessionSnapshot,
    existing_snapshot: SessionSnapshot | None,
    identity: "SessionSaveIdentity",
) -> SessionLineageSnapshot:
    compatibility_lineage = compatibility_snapshot.continuation.lineage
    existing_lineage = (
        existing_snapshot.continuation.lineage
        if existing_snapshot is not None
        else SessionLineageSnapshot()
    )
    return SessionLineageSnapshot(
        forked_from=compatibility_lineage.forked_from or existing_lineage.forked_from,
        acp_session_id=identity.acp_session_id or existing_lineage.acp_session_id,
    )


def _capture_agent_snapshots(
    *,
    session: "Session",
    active_agent: "AgentProtocol",
    agent_registry: Mapping[str, "AgentProtocol"] | None,
    compatibility_snapshot: SessionSnapshot,
    existing_snapshot: SessionSnapshot | None,
    resolved_prompts: Mapping[str, str] | None,
) -> dict[str, SessionAgentSnapshot]:
    agents = dict(agent_registry or {})
    agents[active_agent.name] = active_agent

    compatibility_agents = compatibility_snapshot.continuation.agents
    existing_agents = existing_snapshot.continuation.agents if existing_snapshot is not None else {}

    snapshots = dict(existing_agents)
    for agent_name, agent_snapshot in compatibility_agents.items():
        snapshots.setdefault(agent_name, agent_snapshot)

    for agent_name, agent in agents.items():
        snapshots[agent_name] = _capture_agent_snapshot(
            session=session,
            agent=agent,
            compatibility_snapshot=compatibility_agents.get(agent_name),
            existing_snapshot=existing_agents.get(agent_name),
            resolved_prompt=resolved_prompts.get(agent_name)
            if resolved_prompts is not None
            else None,
        )
    return snapshots


def _capture_agent_snapshot(
    *,
    session: "Session",
    agent: "AgentProtocol",
    compatibility_snapshot: SessionAgentSnapshot | None,
    existing_snapshot: SessionAgentSnapshot | None,
    resolved_prompt: str | None,
) -> SessionAgentSnapshot:
    llm = agent.llm
    request_settings = _capture_request_settings_snapshot(agent)
    model_spec = _capture_model_spec(
        agent=agent,
        request_settings=request_settings,
        existing_snapshot=existing_snapshot,
    )
    existing_shell_enabled = (
        existing_snapshot.shell_enabled if existing_snapshot is not None else None
    )
    shell_runtime_enabled = getattr(agent, "shell_runtime_enabled", existing_shell_enabled)
    return SessionAgentSnapshot(
        shell_enabled=(shell_runtime_enabled if isinstance(shell_runtime_enabled, bool) else None),
        history_file=_capture_history_file(
            session=session,
            agent_name=agent.name,
            compatibility_snapshot=compatibility_snapshot,
            existing_snapshot=existing_snapshot,
        ),
        ptc_store_file=_capture_ptc_store_file(session=session, agent_name=agent.name),
        ptc_bindings=(
            agent.ptc_bindings
            if isinstance(agent, PtcBindingsProvider)
            else (existing_snapshot.ptc_bindings if existing_snapshot else None)
        ),
        ptc_enabled=(
            agent.ptc_enabled
            if isinstance(agent, PtcSettingProvider)
            else (existing_snapshot.ptc_enabled if existing_snapshot is not None else None)
        ),
        resolved_prompt=resolved_prompt if resolved_prompt is not None else agent.instruction,
        model=(
            llm.model_name
            if llm is not None and llm.model_name is not None
            else (
                agent.config.model
                if agent.config.model is not None
                else (existing_snapshot.model if existing_snapshot is not None else None)
            )
        ),
        model_spec=model_spec,
        provider=(
            llm.provider.config_name
            if llm is not None
            else (existing_snapshot.provider if existing_snapshot is not None else None)
        ),
        capability_mode=_capture_agent_capability_mode(agent),
        request_settings=(
            request_settings
            if request_settings is not None
            else (existing_snapshot.request_settings if existing_snapshot is not None else None)
        ),
        card_provenance=_capture_card_provenance(agent),
        attachment_refs=_capture_attachment_refs(agent),
        http_mcp_servers=_capture_http_mcp_servers(agent),
        event_subscriptions=_capture_event_subscriptions(agent),
        mcp_tasks=_capture_mcp_tasks(agent),
        mcp_task_next_handle=_capture_mcp_task_next_handle(
            agent, existing_snapshot=existing_snapshot
        ),
        model_overlay_refs=_capture_model_overlay_refs(agent),
    )


def _capture_ptc_store_file(*, session: "Session", agent_name: str) -> str | None:
    from fast_agent.session.session_manager import ptc_store_filename

    filename = ptc_store_filename(agent_name)
    return filename if (session.directory / filename).is_file() else None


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


def _capture_history_file(
    *,
    session: "Session",
    agent_name: str,
    compatibility_snapshot: SessionAgentSnapshot | None,
    existing_snapshot: SessionAgentSnapshot | None,
) -> str | None:
    metadata = session.info.metadata
    history_map = metadata.get("last_history_by_agent") if isinstance(metadata, dict) else None
    if isinstance(history_map, Mapping):
        history_file = history_map.get(agent_name)
        if isinstance(history_file, str):
            return history_file
    if compatibility_snapshot is not None and compatibility_snapshot.history_file is not None:
        return compatibility_snapshot.history_file
    if existing_snapshot is not None:
        return existing_snapshot.history_file
    return None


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
    return [SessionCardProvenanceRef(ref=str(source_path.expanduser().resolve()))]


def _capture_attachment_refs(agent: "AgentProtocol") -> list[SessionAttachmentRef]:
    refs: list[SessionAttachmentRef] = []
    list_servers = getattr(agent, "list_attached_mcp_servers", None)
    if callable(list_servers):
        servers = list_servers()
        if isinstance(servers, Sequence) and not isinstance(servers, (str, bytes)):
            refs.extend(
                SessionAttachmentRef(ref=f"mcp_server:{server_name}")
                for server_name in sorted(server for server in servers if isinstance(server, str))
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

    snapshots: list[SessionHttpMcpServerSnapshot] = []
    for server_name, config in sorted(configs.items()):
        if not isinstance(server_name, str):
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

    snapshots: list[SessionEventSubscriptionSnapshot] = []
    for subscription in subscriptions:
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
    return [SessionModelOverlayRef(ref=str(overlay.manifest_path.expanduser().resolve()))]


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
    snapshot = SessionUsageSummarySnapshot(
        prompt_tokens=resolved_prompt,
        completion_tokens=resolved_completion,
        total_tokens=resolved_total,
        cache_read_tokens=cache_read_total if cache_read_complete else None,
        provider_attempts=provider_attempts,
        tool_calls=tool_calls,
        model=resolved_model,
        cost_usd=cost_total if cost_complete else None,
    )
    return snapshot if snapshot.model_dump(exclude_none=True) else None


def _load_existing_session_snapshot(session: "Session") -> SessionSnapshot | None:
    metadata_file = session.directory / "session.json"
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
