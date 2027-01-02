from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp_types import CallToolResult, TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.config import MCPServerSettings, get_settings
from fast_agent.core.agent_capabilities import AgentCapabilityMode, set_agent_capability_mode
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.request_params import RequestParams
from fast_agent.llm.usage_tracking import TurnUsage, UsageAccumulator, UsageSchema, UsageSummary
from fast_agent.ptc.catalog import PtcBindings, ToolRoute
from fast_agent.session import git_metadata as git_metadata_module
from fast_agent.session.git_metadata import GitMetadata
from fast_agent.session.snapshot import (
    SESSION_SNAPSHOT_SCHEMA_VERSION,
    CapturedSaveStage1,
    SessionAgentContextSnapshot,
    SessionAgentSnapshot,
    SessionAnalysisSnapshot,
    SessionAttachmentRef,
    SessionCardProvenanceRef,
    SessionChildLinkSnapshot,
    SessionContinuationSnapshot,
    SessionDiagnosticSnapshot,
    SessionEventSubscriptionSnapshot,
    SessionExecutionSnapshot,
    SessionGitSnapshot,
    SessionGitStateSnapshot,
    SessionHttpMcpServerSnapshot,
    SessionLineageSnapshot,
    SessionMcpTaskSnapshot,
    SessionMetadataSnapshot,
    SessionModelOverlayRef,
    SessionRequestSettingsSnapshot,
    SessionSnapshot,
    SessionTerminalAttachmentSnapshot,
    SessionTimingSummarySnapshot,
    SessionUsageSummarySnapshot,
    StoredSession,
    capture_git_snapshot_for_cwd,
    capture_save_stage1,
    capture_session_snapshot,
    clone_session_snapshot_for_fork,
    is_credential_free_http_mcp_url,
    load_session_snapshot,
    merge_save_stage3_snapshot,
    normalize_utc_datetime,
    seed_session_snapshot,
    session_receipt_watermark,
    set_session_receipt_watermark,
)

if TYPE_CHECKING:
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session.identity import SessionSaveIdentity


def _run_git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ("git", "-C", str(repo), *args),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _init_git_repo(path: Path) -> str:
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    path.mkdir()
    _run_git(path, "init")
    _run_git(path, "config", "user.email", "test@example.com")
    _run_git(path, "config", "user.name", "Test User")
    _run_git(path, "remote", "add", "origin", "git@github.com:fast-agent-ai/fast-agent.git")
    (path / "demo.txt").write_text("one\n", encoding="utf-8")
    _run_git(path, "add", "demo.txt")
    _run_git(path, "commit", "-m", "initial")
    return _run_git(path, "rev-parse", "HEAD")


class _Overlay:
    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path


class _ResolvedModel:
    def __init__(
        self,
        overlay: _Overlay | None = None,
        *,
        selected_model_name: str | None = None,
    ) -> None:
        self.overlay = overlay
        self.selected_model_name = selected_model_name or ""


class _Llm:
    def __init__(
        self,
        *,
        model_name: str | None,
        provider_name: str,
        request_params: RequestParams,
        overlay_manifest_path: Path | None = None,
        explicit_context_window: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.provider = SimpleNamespace(config_name=provider_name)
        self.default_request_params = request_params
        self.web_search_supported = False
        self.web_search_enabled = False
        self.x_search_supported = False
        self.x_search_enabled = False
        self.web_fetch_supported = False
        self.web_fetch_enabled = False
        self._explicit_context_window = explicit_context_window
        self.resolved_model = _ResolvedModel(
            _Overlay(overlay_manifest_path) if overlay_manifest_path is not None else None,
            selected_model_name=model_name,
        )


class _UsageAccumulator(UsageAccumulator):
    def __init__(self, summary: dict[str, object], *, model: str = "test") -> None:
        canonical = UsageSummary.model_validate(summary)
        super().__init__(
            turns=[
                TurnUsage(
                    provider=Provider.GENERIC,
                    usage_schema=UsageSchema.OPENAI_CHAT,
                    model=model,
                    prompt=canonical.prompt,
                    completion=canonical.completion,
                    tool_calls=canonical.tool_calls,
                )
            ]
        )


class _ChildAgent:
    def __init__(self, name: str) -> None:
        self.name = name


class _Agent:
    def __init__(
        self,
        *,
        name: str,
        instruction: str,
        config: AgentConfig,
        llm: _Llm | None = None,
        usage_accumulator: UsageAccumulator | None = None,
        usage_summary: dict[str, object] | None = None,
        attached_mcp_servers: list[str] | None = None,
        attached_mcp_server_configs: dict[str, MCPServerSettings] | None = None,
        child_agents: dict[str, object] | None = None,
        ptc_enabled: bool | None = None,
        ptc_bindings: PtcBindings | None = None,
        shell_runtime_enabled: bool | None = None,
    ) -> None:
        self.name = name
        self.instruction = instruction
        self.config = config
        self.llm = llm
        if usage_accumulator is not None:
            self.usage_accumulator: UsageAccumulator | None = usage_accumulator
        elif usage_summary is not None:
            self.usage_accumulator = _UsageAccumulator(usage_summary)
        else:
            self.usage_accumulator = None
        self._attached_mcp_servers = list(attached_mcp_servers or [])
        self._attached_mcp_server_configs = dict(attached_mcp_server_configs or {})
        self._child_agents = dict(child_agents or {})
        self._ptc_enabled = ptc_enabled
        self._ptc_bindings = ptc_bindings
        self.shell_runtime_enabled = shell_runtime_enabled
        self.message_history: list[Any] = []

    def list_attached_mcp_servers(self) -> list[str]:
        return list(self._attached_mcp_servers)

    def list_attached_mcp_server_configs(self) -> dict[str, MCPServerSettings]:
        return dict(self._attached_mcp_server_configs)

    @property
    def agent_backed_tools(self) -> dict[str, object]:
        return dict(self._child_agents)

    @property
    def ptc_enabled(self) -> bool | None:
        return self._ptc_enabled

    @property
    def ptc_bindings(self) -> PtcBindings | None:
        return self._ptc_bindings


class _FakeSessionHandle:
    def __init__(
        self,
        *,
        session_id: str,
        directory: Path | None = None,
        snapshot: SessionSnapshot | None = None,
    ) -> None:
        self.session_id = session_id
        self.directory = directory
        self.snapshot = snapshot


def _make_identity(
    *,
    session: Any,
    session_cwd: Path | None = None,
    acp_session_id: str | None = None,
    workspace_dir: Path | None = None,
) -> SessionSaveIdentity:
    return cast(
        "SessionSaveIdentity",
        SimpleNamespace(
            manager=SimpleNamespace(workspace_dir=workspace_dir),
            session=session,
            created=False,
            acp_session_id=acp_session_id,
            session_cwd=session_cwd,
            session_store_scope="workspace",
            session_store_cwd=workspace_dir,
        ),
    )


# ---------------------------------------------------------------------------
# 1. UtcDatetime Normalization & Schema Validation
# ---------------------------------------------------------------------------


def test_utc_datetime_normalization_across_models_and_assignments() -> None:
    offset_plus_530 = timezone(timedelta(hours=5, minutes=30))
    offset_minus_4 = timezone(timedelta(hours=-4))

    snapshot = SessionSnapshot(
        session_id="s-tz-1",
        created_at=datetime(2026, 4, 14, 17, 30, 0, tzinfo=offset_plus_530),
        last_activity=datetime(2026, 4, 14, 8, 15, 0, tzinfo=offset_minus_4),
        continuation=SessionContinuationSnapshot(
            git=SessionGitStateSnapshot(
                started=SessionGitSnapshot(
                    cwd="/tmp/ws",
                    repository_root="/tmp/ws",
                    commit="a" * 40,
                    captured_at=datetime(2026, 4, 14, 9, 0, 0, tzinfo=offset_minus_4),
                )
            )
        ),
        execution=SessionExecutionSnapshot(
            started_at=datetime(2026, 4, 14, 12, 0, 0, tzinfo=timezone.utc),
            completed_at=datetime(2026, 4, 14, 17, 45, 0, tzinfo=offset_plus_530),
            terminal_attachment=SessionTerminalAttachmentSnapshot(
                terminal_id="t1",
                updated_at=datetime(2026, 4, 14, 8, 30, 0, tzinfo=offset_minus_4),
            ),
        ),
    )

    assert snapshot.created_at == datetime(2026, 4, 14, 12, 0, 0, tzinfo=timezone.utc)
    assert snapshot.created_at.tzinfo == timezone.utc
    assert snapshot.last_activity == datetime(2026, 4, 14, 12, 15, 0, tzinfo=timezone.utc)
    assert snapshot.last_activity.tzinfo == timezone.utc
    assert snapshot.continuation.git is not None
    assert snapshot.continuation.git.started is not None
    assert snapshot.continuation.git.started.captured_at == datetime(
        2026, 4, 14, 13, 0, 0, tzinfo=timezone.utc
    )
    assert snapshot.execution.started_at == datetime(2026, 4, 14, 12, 0, 0, tzinfo=timezone.utc)
    assert snapshot.execution.completed_at == datetime(2026, 4, 14, 12, 15, 0, tzinfo=timezone.utc)
    assert snapshot.execution.terminal_attachment is not None
    assert snapshot.execution.terminal_attachment.updated_at == datetime(
        2026, 4, 14, 12, 30, 0, tzinfo=timezone.utc
    )

    # validate_assignment=True normalizes re-assigned timestamps to aware UTC
    snapshot.last_activity = datetime(2026, 4, 14, 10, 0, 0, tzinfo=offset_minus_4)
    assert snapshot.last_activity == datetime(2026, 4, 14, 14, 0, 0, tzinfo=timezone.utc)
    assert snapshot.last_activity.tzinfo == timezone.utc

    snapshot.execution.completed_at = datetime(2026, 4, 14, 19, 30, 0, tzinfo=offset_plus_530)
    assert snapshot.execution.completed_at == datetime(2026, 4, 14, 14, 0, 0, tzinfo=timezone.utc)

    snapshot.execution.terminal_attachment.updated_at = datetime(
        2026, 4, 14, 10, 5, 0, tzinfo=offset_minus_4
    )
    assert snapshot.execution.terminal_attachment.updated_at == datetime(
        2026, 4, 14, 14, 5, 0, tzinfo=timezone.utc
    )

    snapshot.continuation.git.started.captured_at = datetime(
        2026, 4, 14, 10, 10, 0, tzinfo=offset_minus_4
    )
    assert snapshot.continuation.git.started.captured_at == datetime(
        2026, 4, 14, 14, 10, 0, tzinfo=timezone.utc
    )


def test_naive_local_iso_timestamps_normalize_to_utc_under_explicit_tz(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset() is unavailable on this platform")

    old_tz = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    try:
        # 2026-04-14 is EDT (UTC-4)
        payload = {
            "schema_version": SESSION_SNAPSHOT_SCHEMA_VERSION,
            "session_id": "legacy-naive",
            "created_at": "2026-04-14T12:00:00",
            "last_activity": "2026-04-14T12:30:00",
            "continuation": {
                "git": {
                    "current": {
                        "cwd": "/tmp/ws",
                        "repository_root": "/tmp/ws",
                        "commit": "b" * 40,
                        "captured_at": "2026-04-14T12:15:00",
                    }
                }
            },
            "execution": {
                "started_at": "2026-04-14T12:00:00",
                "completed_at": "2026-04-14T12:30:00",
                "terminal_attachment": {
                    "terminal_id": "t2",
                    "updated_at": "2026-04-14T12:20:00",
                },
            },
        }
        loaded = load_session_snapshot(payload)
        assert loaded.created_at == datetime(2026, 4, 14, 16, 0, 0, tzinfo=timezone.utc)
        assert loaded.last_activity == datetime(2026, 4, 14, 16, 30, 0, tzinfo=timezone.utc)
        assert loaded.continuation.git is not None
        assert loaded.continuation.git.current is not None
        assert loaded.continuation.git.current.captured_at == datetime(
            2026, 4, 14, 16, 15, 0, tzinfo=timezone.utc
        )
        assert loaded.execution.started_at == datetime(2026, 4, 14, 16, 0, 0, tzinfo=timezone.utc)
        assert loaded.execution.completed_at == datetime(
            2026, 4, 14, 16, 30, 0, tzinfo=timezone.utc
        )
        assert loaded.execution.terminal_attachment is not None
        assert loaded.execution.terminal_attachment.updated_at == datetime(
            2026, 4, 14, 16, 20, 0, tzinfo=timezone.utc
        )

        # Direct naive assignment on last_activity also normalizes via local TZ
        loaded.last_activity = datetime(2026, 4, 14, 13, 0, 0)
        assert loaded.last_activity == datetime(2026, 4, 14, 17, 0, 0, tzinfo=timezone.utc)
        assert normalize_utc_datetime(datetime(2026, 1, 15, 12, 0, 0)) == datetime(
            2026, 1, 15, 17, 0, 0, tzinfo=timezone.utc
        )
    finally:
        if old_tz is None:
            monkeypatch.delenv("TZ", raising=False)
        else:
            monkeypatch.setenv("TZ", old_tz)
        time.tzset()


def test_snapshot_round_trips_and_migrates_v4_to_current() -> None:
    snapshot = SessionSnapshot(
        session_id="2604141705-AbCd12",
        created_at=datetime(2026, 4, 14, 17, 5, 0, tzinfo=timezone.utc),
        last_activity=datetime(2026, 4, 14, 17, 9, 0, tzinfo=timezone.utc),
        metadata=SessionMetadataSnapshot(
            title="Demo",
            first_user_preview="hello",
            pinned=True,
            extras={"model": "passthrough"},
        ),
        continuation=SessionContinuationSnapshot(
            active_agent="dev",
            cwd="/tmp/workspace",
            lineage=SessionLineageSnapshot(forked_from="parent-1", acp_session_id="acp-1"),
            agents={
                "dev": SessionAgentSnapshot(
                    history_file="history_dev.json",
                    resolved_prompt="You are dev.",
                    model="gpt-5",
                    provider="openai",
                    capability_mode="delegate",
                    request_settings=SessionRequestSettingsSnapshot(
                        max_tokens=2048,
                        temperature=0.2,
                        use_history=True,
                        tool_result_mode="selectable",
                    ),
                    card_provenance=[SessionCardProvenanceRef(ref="/tmp/dev.md")],
                    attachment_refs=[SessionAttachmentRef(ref="mcp_server:docs")],
                    model_overlay_refs=[SessionModelOverlayRef(ref="/tmp/overlay.yaml")],
                    mcp_tasks=[
                        SessionMcpTaskSnapshot(
                            handle="m1",
                            remote_task_id="rt-1",
                            server="srv",
                            tool_name="run",
                            created_at="2026-04-14T17:06:00Z",
                            last_updated_at="2026-04-14T17:07:00Z",
                        )
                    ],
                )
            },
        ),
        analysis=SessionAnalysisSnapshot(
            usage_summary=SessionUsageSummarySnapshot(prompt_tokens=10, completion_tokens=5),
            timing_summary=SessionTimingSummarySnapshot(duration_seconds=1.5),
            provider_diagnostics=[SessionDiagnosticSnapshot(message="ok", details={"code": 200})],
            transport_diagnostics=[SessionDiagnosticSnapshot(message="sse")],
        ),
    )

    dumped = snapshot.model_dump(mode="json")
    assert dumped["schema_version"] == SESSION_SNAPSHOT_SCHEMA_VERSION
    assert load_session_snapshot(dumped) == snapshot
    # MCP task timestamps remain strings
    assert isinstance(snapshot.continuation.agents["dev"].mcp_tasks[0].created_at, str)
    assert isinstance(snapshot.continuation.agents["dev"].mcp_tasks[0].last_updated_at, str)

    # v4 upgrades cleanly to current schema version
    v4_payload = {**dumped, "schema_version": 4}
    upgraded = load_session_snapshot(v4_payload)
    assert upgraded.schema_version == SESSION_SNAPSHOT_SCHEMA_VERSION
    assert upgraded == snapshot


@pytest.mark.parametrize("raw_version", [1, 2, 3, 99, None, "8", True])
def test_unsupported_schema_versions_raise_value_error(raw_version: object) -> None:
    payload: dict[str, object] = {
        "session_id": "bad",
        "created_at": "2026-04-14T17:05:00Z",
        "last_activity": "2026-04-14T17:05:00Z",
    }
    if raw_version is not None:
        payload["schema_version"] = raw_version
    with pytest.raises(ValueError, match="Unsupported session snapshot schema version"):
        load_session_snapshot(payload)


# ---------------------------------------------------------------------------
# 2. Derived Properties on SessionSnapshot & Frozen StoredSession
# ---------------------------------------------------------------------------


def test_session_snapshot_derived_properties_and_stored_session(tmp_path: Path) -> None:
    now = datetime(2026, 4, 14, 17, 0, 0, tzinfo=timezone.utc)

    empty = SessionSnapshot(session_id="s-empty", created_at=now, last_activity=now)
    assert empty.display_title is None
    assert empty.is_pinned is False
    assert empty.history_files == []
    assert empty.is_empty is True

    # Precedence: title > label > extras["label"] > first_user_preview
    with_preview = SessionSnapshot(
        session_id="s-preview",
        created_at=now,
        last_activity=now,
        metadata=SessionMetadataSnapshot(
            title="   \n\t  ",
            label="",
            extras={"label": 123},
            first_user_preview="  hello   world \n ",
        ),
    )
    assert with_preview.display_title == "hello world"
    assert with_preview.is_empty is False

    with_extras_label = SessionSnapshot(
        session_id="s-extras",
        created_at=now,
        last_activity=now,
        metadata=SessionMetadataSnapshot(
            extras={"label": "  extra   label  "},
            first_user_preview="preview",
        ),
    )
    assert with_extras_label.display_title == "extra label"

    with_label = SessionSnapshot(
        session_id="s-label",
        created_at=now,
        last_activity=now,
        metadata=SessionMetadataSnapshot(
            label="  meta  label ",
            extras={"label": "extra label"},
            first_user_preview="preview",
        ),
    )
    assert with_label.display_title == "meta label"

    with_title = SessionSnapshot(
        session_id="s-title",
        created_at=now,
        last_activity=now,
        metadata=SessionMetadataSnapshot(
            title="  Main\t Title  ",
            label="meta label",
            pinned=True,
        ),
        continuation=SessionContinuationSnapshot(
            agents={
                "a": SessionAgentSnapshot(history_file="history_a.json"),
                "b": SessionAgentSnapshot(history_file=""),
                "c": SessionAgentSnapshot(history_file="history_a.json"),
                "d": SessionAgentSnapshot(history_file=None),
                "e": SessionAgentSnapshot(history_file="history_e.json"),
            }
        ),
    )
    assert with_title.display_title == "Main Title"
    assert with_title.is_pinned is True
    assert with_title.history_files == ["history_a.json", "history_e.json"]
    assert with_title.is_empty is False

    pinned_only = SessionSnapshot(
        session_id="s-pin",
        created_at=now,
        last_activity=now,
        metadata=SessionMetadataSnapshot(pinned=True),
    )
    assert pinned_only.is_empty is False

    history_only = SessionSnapshot(
        session_id="s-hist",
        created_at=now,
        last_activity=now,
        continuation=SessionContinuationSnapshot(
            agents={"a": SessionAgentSnapshot(history_file="history_a.json")}
        ),
    )
    assert history_only.is_empty is False

    stored = StoredSession(directory=tmp_path / "s-title", snapshot=with_title)
    assert stored.session_id == "s-title"
    assert stored.directory == tmp_path / "s-title"
    assert stored.snapshot is with_title
    with pytest.raises(dataclasses.FrozenInstanceError):
        cast("Any", stored).directory = tmp_path / "other"


# ---------------------------------------------------------------------------
# 3. seed_session_snapshot
# ---------------------------------------------------------------------------


def test_seed_session_snapshot_normalizes_metadata_and_drops_non_json_extras() -> None:
    offset = timezone(timedelta(hours=2))
    created = datetime(2026, 4, 14, 14, 0, 0, tzinfo=offset)
    git_dict = {
        "started": {
            "cwd": "/tmp/repo",
            "repository_root": "/tmp/repo",
            "commit": "c" * 40,
            "captured_at": "2026-04-14T12:00:00Z",
        }
    }
    execution = SessionExecutionSnapshot(
        resumable=False,
        status="running",
        started_at=created,
    )

    with pytest.warns(UserWarning, match="not JSON-compatible"):
        seeded = seed_session_snapshot(
            session_id="seed-1",
            created_at=created,
            metadata={
                "title": "Seeded",
                "label": "lbl",
                "pinned": True,
                "first_user_preview": "first",
                "last_user_prompt": "last",
                "agent_name": "dev",
                "cwd": "/tmp/repo",
                "acp_session_id": "acp-9",
                "forked_from": "parent-0",
                "git": git_dict,
                "custom_ok": {"nested": [1, True, "x"]},
                "custom_bad": object(),
            },
            execution=execution,
        )

    assert seeded.session_id == "seed-1"
    assert seeded.created_at == datetime(2026, 4, 14, 12, 0, 0, tzinfo=timezone.utc)
    assert seeded.last_activity == seeded.created_at
    assert seeded.metadata.title == "Seeded"
    assert seeded.metadata.label == "lbl"
    assert seeded.metadata.pinned is True
    assert seeded.metadata.first_user_preview == "first"
    assert seeded.metadata.last_user_prompt == "last"
    assert seeded.metadata.extras == {"custom_ok": {"nested": [1, True, "x"]}}
    assert seeded.continuation.active_agent == "dev"
    assert seeded.continuation.cwd == "/tmp/repo"
    assert seeded.continuation.lineage.acp_session_id == "acp-9"
    assert seeded.continuation.lineage.forked_from == "parent-0"
    assert seeded.continuation.git is not None
    assert seeded.continuation.git.started is not None
    assert seeded.continuation.git.started.commit == "c" * 40
    assert seeded.execution.resumable is False
    assert seeded.execution.status == "running"
    # Execution is deep-copied
    execution.status = "failed"
    assert seeded.execution.status == "running"


# ---------------------------------------------------------------------------
# 4. Fork Isolation & Receipt Watermark Helpers (INV-9)
# ---------------------------------------------------------------------------


def test_clone_session_snapshot_for_fork_isolates_watermark_execution_and_tasks() -> None:
    created = datetime(2026, 4, 14, 12, 0, 0, tzinfo=timezone.utc)
    source = SessionSnapshot(
        session_id="parent-1",
        created_at=created,
        last_activity=created,
        metadata=SessionMetadataSnapshot(title="Parent Title", pinned=True),
        continuation=SessionContinuationSnapshot(
            active_agent="dev",
            lineage=SessionLineageSnapshot(acp_session_id="acp-parent"),
            agents={
                "dev": SessionAgentSnapshot(
                    history_file="history_dev.json",
                    mcp_tasks=[
                        SessionMcpTaskSnapshot(
                            handle="m1",
                            remote_task_id="rt-live",
                            server="srv",
                            tool_name="tool",
                            created_at="2026-04-14T12:00:00Z",
                            last_updated_at="2026-04-14T12:00:00Z",
                        )
                    ],
                ),
                "reviewer": SessionAgentSnapshot(history_file="history_reviewer.json"),
            },
        ),
        analysis=SessionAnalysisSnapshot(receipt_watermark={"hc-child-1": 4}),
        execution=SessionExecutionSnapshot(
            resumable=False,
            status="running",
            child_link=SessionChildLinkSnapshot(
                parent_session_id="root",
                parent_agent_name="lead",
                tool_name="hc",
            ),
            terminal_attachment=SessionTerminalAttachmentSnapshot(
                terminal_id="t9",
                updated_at=created,
            ),
        ),
    )

    cloned_at = datetime(2026, 4, 14, 15, 0, 0, tzinfo=timezone(timedelta(hours=2)))
    forked = clone_session_snapshot_for_fork(
        source,
        new_session_id="fork-1",
        copied_history_files={"history_dev.json": "history_dev_copy.json"},
        cloned_at=cloned_at,
        title="Forked Title",
    )

    assert forked.session_id == "fork-1"
    assert forked.created_at == datetime(2026, 4, 14, 13, 0, 0, tzinfo=timezone.utc)
    assert forked.last_activity == forked.created_at
    assert forked.metadata.title == "Forked Title"
    assert forked.continuation.lineage == SessionLineageSnapshot(
        forked_from="parent-1",
        acp_session_id=None,
    )
    assert forked.analysis.receipt_watermark == {}
    assert forked.execution == SessionExecutionSnapshot()
    assert forked.continuation.agents["dev"].mcp_tasks == []
    assert forked.continuation.agents["dev"].history_file == "history_dev_copy.json"
    assert forked.continuation.agents["reviewer"].history_file is None

    # Source snapshot remains completely untouched
    assert source.analysis.receipt_watermark == {"hc-child-1": 4}
    assert len(source.continuation.agents["dev"].mcp_tasks) == 1
    assert source.execution.status == "running"


def test_receipt_watermark_helpers_distinguish_unset_from_empty_dict() -> None:
    handle = _FakeSessionHandle(session_id="wm-1")
    assert session_receipt_watermark(handle) is None

    set_session_receipt_watermark(handle, {})
    assert session_receipt_watermark(handle) == {}

    source_map = {"c1": 2, "c2": 0}
    set_session_receipt_watermark(handle, source_map)
    source_map["c1"] = 99
    assert session_receipt_watermark(handle) == {"c1": 2, "c2": 0}


# ---------------------------------------------------------------------------
# 5. Stage-Isolated Save Capture & Merge (Machine B / INV-4 & INV-9)
# ---------------------------------------------------------------------------


def test_capture_save_stage1_performs_zero_disk_reads_and_zero_git_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_git(cwd: Path) -> GitMetadata | None:
        raise AssertionError(f"capture_git_metadata must not be called in Stage 1 ({cwd})")

    def _fail_open(*args: object, **kwargs: object) -> object:
        raise AssertionError("disk open must not be called in Stage 1")

    def _fail_resolve(*args: object, **kwargs: object) -> object:
        raise AssertionError("Path.resolve must not be called in Stage 1")

    def _fail_stat(*args: object, **kwargs: object) -> object:
        raise AssertionError("Path.stat must not be called in Stage 1")

    monkeypatch.setattr(git_metadata_module, "capture_git_metadata", _fail_git)
    monkeypatch.setattr(Path, "open", _fail_open)
    monkeypatch.setattr(Path, "resolve", _fail_resolve)
    monkeypatch.setattr(Path, "stat", _fail_stat)

    initial_snap = seed_session_snapshot(
        session_id="s-stage1",
        metadata={"cwd": str(tmp_path / "ws")},
    )
    session = _FakeSessionHandle(
        session_id="s-stage1",
        directory=tmp_path / "nonexistent-session-dir",
        snapshot=initial_snap,
    )
    set_session_receipt_watermark(session, {"child-a": 3})

    dev = _Agent(
        name="dev",
        instruction="Dev prompt",
        config=AgentConfig(name="dev", model="gpt-5", source_path=tmp_path / "cards" / "dev.md"),
        llm=_Llm(
            model_name="gpt-5",
            provider_name="openai",
            request_params=RequestParams(max_tokens=1024),
        ),
        shell_runtime_enabled=True,
        ptc_enabled=True,
    )
    reviewer = _Agent(
        name="reviewer",
        instruction="Reviewer prompt",
        config=AgentConfig(name="reviewer", model="claude-sonnet"),
    )
    identity = _make_identity(session=session, acp_session_id="acp-123")

    stage1 = capture_save_stage1(
        session=session,
        active_agent=cast("AgentProtocol", dev),
        agent_registry={
            "dev": cast("AgentProtocol", dev),
            "reviewer": cast("AgentProtocol", reviewer),
        },
        identity=identity,
        resolved_prompts={"dev": "Resolved dev"},
        refresh_git=True,
    )

    assert isinstance(stage1, CapturedSaveStage1)
    assert stage1.saved_agent_name == "dev"
    assert stage1.saved_agent_snapshot.history_file is None
    assert stage1.saved_agent_snapshot.ptc_store_file is None
    assert stage1.saved_agent_snapshot.resolved_prompt == "Resolved dev"
    assert stage1.saved_agent_snapshot.shell_enabled is True
    assert stage1.saved_agent_snapshot.ptc_enabled is True
    assert list(stage1.sibling_agent_snapshots) == ["reviewer"]
    assert stage1.sibling_agent_snapshots["reviewer"].resolved_prompt == "Reviewer prompt"
    assert stage1.receipt_watermark == {"child-a": 3}
    assert stage1.session_cwd == str(tmp_path / "ws")
    assert stage1.acp_session_id == "acp-123"


def test_capture_git_snapshot_for_cwd_respects_refresh_flag_and_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Path] = []

    def _fake_capture(cwd: Path) -> GitMetadata:
        calls.append(cwd)
        return GitMetadata(
            cwd=str(cwd),
            repository_root=str(cwd),
            commit="d" * 40,
            captured_at=datetime(2026, 4, 14, 12, 0, 0, tzinfo=timezone.utc),
            branch="main",
            dirty=False,
        )

    monkeypatch.setattr(git_metadata_module, "capture_git_metadata", _fake_capture)

    # refresh=False -> zero git calls (INV-4 checkpoint guarantee)
    assert capture_git_snapshot_for_cwd(tmp_path, refresh=False) is None
    assert calls == []

    # cwd=None -> zero git calls
    assert capture_git_snapshot_for_cwd(None, refresh=True) is None
    assert calls == []

    # git_aware=False -> zero git calls
    monkeypatch.setattr(get_settings(), "git_aware", False)
    assert capture_git_snapshot_for_cwd(tmp_path, refresh=True) is None
    assert calls == []

    # refresh=True & git_aware=True -> invokes capture_git_metadata
    monkeypatch.setattr(get_settings(), "git_aware", True)
    git_snap = capture_git_snapshot_for_cwd(tmp_path, refresh=True)
    assert git_snap is not None
    assert git_snap.commit == "d" * 40
    assert git_snap.captured_at.tzinfo == timezone.utc
    assert calls == [tmp_path]


def test_merge_save_stage3_preserves_siblings_external_patches_and_empty_watermark_reset() -> None:
    t0 = datetime(2026, 4, 14, 12, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 4, 14, 12, 5, 0, tzinfo=timezone.utc)
    started_git = SessionGitSnapshot(
        cwd="/tmp/ws",
        repository_root="/tmp/ws",
        commit="1" * 40,
        captured_at=t0,
    )
    current_git = SessionGitSnapshot(
        cwd="/tmp/ws",
        repository_root="/tmp/ws",
        commit="2" * 40,
        captured_at=t1,
    )

    existing_task = SessionMcpTaskSnapshot(
        handle="m1",
        remote_task_id="rt-sib",
        server="srv",
        tool_name="bg",
        created_at="2026-04-14T12:00:00Z",
        last_updated_at="2026-04-14T12:00:00Z",
    )
    existing = SessionSnapshot(
        session_id="s-merge",
        created_at=t0,
        last_activity=t0,
        metadata=SessionMetadataSnapshot(
            title="Patched Title",
            label="patched-label",
            pinned=True,
            first_user_preview=None,
            last_user_prompt="externally patched prompt",
            extras={"custom": "kept"},
        ),
        continuation=SessionContinuationSnapshot(
            active_agent="reviewer",
            cwd="/tmp/ws",
            git=SessionGitStateSnapshot(started=started_git, current=started_git),
            lineage=SessionLineageSnapshot(forked_from="parent-0"),
            agents={
                "dev": SessionAgentSnapshot(
                    history_file="history_dev_old.json",
                    resolved_prompt="Old dev prompt",
                    mcp_task_next_handle=5,
                ),
                "reviewer": SessionAgentSnapshot(
                    history_file="history_reviewer.json",
                    ptc_store_file="ptc_store_reviewer.json",
                    resolved_prompt="Authoritative reviewer prompt",
                    mcp_tasks=[existing_task],
                ),
            },
        ),
        analysis=SessionAnalysisSnapshot(
            receipt_watermark={"hc-child": 7},
            timing_summary=SessionTimingSummarySnapshot(duration_seconds=3.2),
            provider_diagnostics=[SessionDiagnosticSnapshot(message="p-diag")],
            transport_diagnostics=[SessionDiagnosticSnapshot(message="t-diag")],
        ),
        execution=SessionExecutionSnapshot(
            status="running",
            child_link=SessionChildLinkSnapshot(
                parent_session_id="root",
                parent_agent_name="lead",
                tool_name="hc",
            ),
        ),
    )

    stage1 = CapturedSaveStage1(
        saved_agent_name="dev",
        saved_agent_snapshot=SessionAgentSnapshot(
            resolved_prompt="New dev prompt",
            model="gpt-5",
            mcp_task_next_handle=2,
        ),
        sibling_agent_snapshots={
            "reviewer": SessionAgentSnapshot(
                resolved_prompt="Stale in-memory reviewer prompt",
                history_file="WRONG.json",
                ptc_store_file="WRONG_PTC.json",
                mcp_tasks=[],
            ),
            "unseen": SessionAgentSnapshot(
                resolved_prompt="Unseen agent prompt",
                history_file="should_be_cleared.json",
                ptc_store_file="should_be_cleared.json",
                model="gpt-4.1",
            ),
        },
        explicit_resolved_prompts={},
        analysis_usage_summary=SessionUsageSummarySnapshot(prompt_tokens=50, completion_tokens=20),
        analysis_context_state={
            "dev": SessionAgentContextSnapshot(context_tokens=50, context_window=1000)
        },
        # Explicit empty dict MUST clear persisted watermark (INV-9 / P1-4)
        receipt_watermark={},
        session_cwd=None,
        git_capture_cwd=None,
        acp_session_id="acp-new",
        refresh_git=True,
    )

    merged = merge_save_stage3_snapshot(
        existing_snapshot=existing,
        stage1=stage1,
        staged_git=current_git,
        committed_at=t1,
        history_filename="history_dev.json",
        ptc_store_file="ptc_store_dev.json",
        first_user_preview="first preview",
        last_user_prompt="stale handle prompt",
        prev_handle_last_user_prompt="old handle prompt",
        checkpoint=False,
    )

    assert merged.created_at == t0
    assert merged.last_activity == t1
    # External patches preserved
    assert merged.metadata.title == "Patched Title"
    assert merged.metadata.label == "patched-label"
    assert merged.metadata.pinned is True
    assert merged.metadata.extras == {"custom": "kept"}
    assert merged.metadata.first_user_preview == "first preview"
    assert merged.metadata.last_user_prompt == "externally patched prompt"

    # Git keeps started and updates current
    assert merged.continuation.git is not None
    assert merged.continuation.git.started == started_git
    assert merged.continuation.git.current == current_git

    # Lineage preserves forked_from and sets acp_session_id
    assert merged.continuation.lineage == SessionLineageSnapshot(
        forked_from="parent-0",
        acp_session_id="acp-new",
    )

    # Saved agent updated; mcp_task_next_handle monotonic
    assert merged.continuation.active_agent == "dev"
    assert merged.continuation.agents["dev"].history_file == "history_dev.json"
    assert merged.continuation.agents["dev"].ptc_store_file == "ptc_store_dev.json"
    assert merged.continuation.agents["dev"].resolved_prompt == "New dev prompt"
    assert merged.continuation.agents["dev"].mcp_task_next_handle == 5

    # Existing sibling preserved completely (INV-4 / P0-2)
    assert merged.continuation.agents["reviewer"].history_file == "history_reviewer.json"
    assert merged.continuation.agents["reviewer"].ptc_store_file == "ptc_store_reviewer.json"
    assert merged.continuation.agents["reviewer"].resolved_prompt == "Authoritative reviewer prompt"
    assert merged.continuation.agents["reviewer"].mcp_tasks == [existing_task]

    # Unseen sibling initialized with history_file=None, ptc_store_file=None
    assert merged.continuation.agents["unseen"].resolved_prompt == "Unseen agent prompt"
    assert merged.continuation.agents["unseen"].history_file is None
    assert merged.continuation.agents["unseen"].ptc_store_file is None

    # Explicit {} watermark clears persisted watermark; diagnostics/timing preserved
    assert merged.analysis.receipt_watermark == {}
    assert merged.analysis.timing_summary == SessionTimingSummarySnapshot(duration_seconds=3.2)
    assert [d.message for d in merged.analysis.provider_diagnostics] == ["p-diag"]
    assert [d.message for d in merged.analysis.transport_diagnostics] == ["t-diag"]
    assert merged.analysis.usage_summary == SessionUsageSummarySnapshot(
        prompt_tokens=50, completion_tokens=20
    )

    # Non-checkpoint save marks running hc child completed
    assert merged.execution.status == "completed"
    assert merged.execution.completed_at == t1

    # When stage1.receipt_watermark is None, existing watermark is preserved,
    # already-persisted sibling prompts are NOT overwritten by explicit_resolved_prompts,
    # and checkpoint=True leaves hc running.
    stage1_preserve = dataclasses.replace(
        stage1,
        receipt_watermark=None,
        explicit_resolved_prompts={"reviewer": "Explicit reviewer prompt"},
    )
    merged_ckpt = merge_save_stage3_snapshot(
        existing_snapshot=existing,
        stage1=stage1_preserve,
        staged_git=None,
        committed_at=t1,
        history_filename=None,
        ptc_store_file=None,
        first_user_preview=None,
        last_user_prompt="new prompt",
        prev_handle_last_user_prompt="externally patched prompt",
        checkpoint=True,
    )
    assert merged_ckpt.analysis.receipt_watermark == {"hc-child": 7}
    assert (
        merged_ckpt.continuation.agents["reviewer"].resolved_prompt
        == "Authoritative reviewer prompt"
    )
    assert merged_ckpt.continuation.agents["dev"].history_file == "history_dev_old.json"
    assert merged_ckpt.metadata.last_user_prompt == "new prompt"
    assert merged_ckpt.execution.status == "running"
    assert merged_ckpt.execution.completed_at is None


# ---------------------------------------------------------------------------
# 6. Full Agent Continuation Capture Contracts
# ---------------------------------------------------------------------------


def test_capture_full_agent_continuation_contracts(tmp_path: Path) -> None:
    card_path = tmp_path / "dev.md"
    card_path.write_text("# dev\n", encoding="utf-8")
    overlay_path = tmp_path / "overlay.yaml"
    overlay_path.write_text("name: custom\n", encoding="utf-8")

    llm = _Llm(
        model_name="grok-4",
        provider_name="xai",
        request_params=RequestParams(
            max_tokens=4096,
            temperature=0.3,
            top_p=0.9,
            use_history=True,
            parallel_tool_calls=False,
            max_iterations=12,
            tool_result_mode="passthrough",
            streaming_timeout=45.0,
            service_tier="fast",
        ),
        overlay_manifest_path=overlay_path,
        explicit_context_window=128_000,
    )
    llm.web_search_supported = True
    llm.web_search_enabled = True
    llm.x_search_supported = True
    llm.x_search_enabled = False
    llm.web_fetch_supported = True
    llm.web_fetch_enabled = True

    bindings = PtcBindings(
        functions={"search": ToolRoute("local", "search")},
        listed={"search": ToolRoute("local", "search")},
    )

    dev = _Agent(
        name="dev",
        instruction="Base dev instruction",
        config=AgentConfig(name="dev", model="grok-4", source_path=card_path),
        llm=llm,
        usage_summary={
            "prompt": {"total": 100, "cache_read": 20},
            "completion": {"total": 50},
            "tool_calls": 2,
            "provider_attempts": 1,
        },
        attached_mcp_servers=["docs", "github"],
        attached_mcp_server_configs={
            "docs": MCPServerSettings(
                name="docs",
                transport="http",
                url="https://docs.example.com/mcp",
                management="client",
                protocol_mode="modern",
            ),
            "sse_ok": MCPServerSettings(
                name="sse_ok",
                transport="sse",
                url="https://sse.example.com/events",
                management="client",
            ),
            "with_token": MCPServerSettings(
                name="with_token",
                transport="http",
                url="https://secret.example.com/mcp",
                management="client",
                access_token="secret-token",
            ),
            "with_userinfo": MCPServerSettings(
                name="with_userinfo",
                transport="http",
                url="https://user:pass@example.com/mcp",
                management="client",
            ),
            "with_header": MCPServerSettings(
                name="with_header",
                transport="http",
                url="https://hdr.example.com/mcp",
                management="client",
                headers={"Authorization": "Bearer custom"},
            ),
            "stdio_srv": MCPServerSettings(
                name="stdio_srv",
                transport="stdio",
                command="echo",
                management="client",
            ),
        },
        child_agents={"helper": _ChildAgent("helper")},
        ptc_enabled=True,
        ptc_bindings=bindings,
        shell_runtime_enabled=True,
    )

    reviewer = _Agent(
        name="reviewer",
        instruction="Review code",
        config=AgentConfig(name="reviewer", model="claude-sonnet"),
        usage_accumulator=_UsageAccumulator(
            {
                "prompt": {"total": 60, "cache_read": 10},
                "completion": {"total": 40},
                "tool_calls": 1,
                "provider_attempts": 1,
            },
            model="claude-sonnet",
        ),
    )

    session = _FakeSessionHandle(session_id="s-full")
    identity = _make_identity(session=session, session_cwd=tmp_path)

    stage1 = capture_save_stage1(
        session=session,
        active_agent=cast("AgentProtocol", dev),
        agent_registry={
            "dev": cast("AgentProtocol", dev),
            "reviewer": cast("AgentProtocol", reviewer),
        },
        identity=identity,
    )

    dev_snap = stage1.saved_agent_snapshot
    assert dev_snap.model == "grok-4"
    assert dev_snap.provider == "xai"
    assert dev_snap.model_spec is not None
    assert "service_tier=fast" in dev_snap.model_spec
    assert "context_window=128000" in dev_snap.model_spec
    assert "web_search=on" in dev_snap.model_spec
    assert "x_search=off" in dev_snap.model_spec
    assert "web_fetch=on" in dev_snap.model_spec
    assert dev_snap.request_settings == SessionRequestSettingsSnapshot(
        max_tokens=4096,
        temperature=0.3,
        top_p=0.9,
        use_history=True,
        parallel_tool_calls=False,
        max_iterations=12,
        tool_result_mode="passthrough",
        streaming_timeout=45.0,
        streaming_timeout_configured=True,
        service_tier="fast",
    )
    assert dev_snap.card_provenance == [SessionCardProvenanceRef(ref=str(card_path.resolve()))]
    assert dev_snap.model_overlay_refs == [SessionModelOverlayRef(ref=str(overlay_path.resolve()))]
    assert dev_snap.attachment_refs == [
        SessionAttachmentRef(ref="mcp_server:docs"),
        SessionAttachmentRef(ref="mcp_server:github"),
        SessionAttachmentRef(ref="agent_tool:helper"),
    ]
    assert dev_snap.http_mcp_servers == [
        SessionHttpMcpServerSnapshot(
            name="docs",
            url="https://docs.example.com/mcp",
            transport="http",
            protocol_mode="modern",
        ),
        SessionHttpMcpServerSnapshot(
            name="sse_ok",
            url="https://sse.example.com/events",
            transport="sse",
            protocol_mode="auto",
        ),
    ]
    assert dev_snap.ptc_enabled is True
    assert dev_snap.ptc_bindings == bindings
    assert dev_snap.shell_enabled is True

    # Usage summary aggregates both agents
    assert stage1.analysis_usage_summary is not None
    assert stage1.analysis_usage_summary.prompt_tokens == 160
    assert stage1.analysis_usage_summary.completion_tokens == 90
    assert stage1.analysis_usage_summary.total_tokens == 250
    assert stage1.analysis_usage_summary.cache_read_tokens == 30
    assert stage1.analysis_usage_summary.provider_attempts == 2
    assert stage1.analysis_usage_summary.tool_calls == 3
    assert stage1.analysis_usage_summary.model == "multiple"

    # Context state captured for both agents
    assert set(stage1.analysis_context_state) == {"dev", "reviewer"}
    assert is_credential_free_http_mcp_url("https://example.com/mcp") is True
    assert is_credential_free_http_mcp_url("https://user:pass@example.com/mcp") is False
    assert is_credential_free_http_mcp_url("ftp://example.com/mcp") is False


def test_capture_capability_mode_on_tool_agent(tmp_path: Path) -> None:
    agent = ToolAgent(AgentConfig(name="lead", instruction="Lead", model="passthrough"))
    set_agent_capability_mode(agent, AgentCapabilityMode.HARNESS_ONLY)
    session = _FakeSessionHandle(session_id="s-cap")
    identity = _make_identity(session=session, session_cwd=tmp_path)

    stage1 = capture_save_stage1(
        session=session,
        active_agent=agent,
        agent_registry={"lead": agent},
        identity=identity,
    )
    assert stage1.saved_agent_snapshot.capability_mode == "harness_only"


def test_capture_mcp_event_subscriptions_and_tasks(tmp_path: Path) -> None:
    from fast_agent.mcp.types import McpAgentProtocol

    class _FakeTaskManager:
        def __init__(self) -> None:
            self._entries = [
                SimpleNamespace(
                    handle="m1",
                    remote_task_id="rt-1",
                    server_name="srv_internal",
                    server_identity="srv-id",
                    tool_name="long_job",
                    status="completed",
                    status_message="done",
                    created_at="2026-04-14T12:00:00Z",
                    last_updated_at="2026-04-14T12:01:00Z",
                    ttl_ms=60000,
                    poll_interval_ms=1000,
                    wake=True,
                    answered_input_keys={"k2", "k1"},
                    expired=False,
                    is_terminal=True,
                    result=CallToolResult(
                        content=[TextContent(type="text", text="ok")],
                        is_error=False,
                    ),
                    error=None,
                )
            ]

        def persistable_entries(self) -> list[Any]:
            return list(self._entries)

        def pending_inbox_item(self, handle: str) -> Any:
            return SimpleNamespace(detail="completed detail") if handle == "m1" else None

    class _FakeAggregator:
        def __init__(self) -> None:
            self.tasks = _FakeTaskManager()

        def list_active_event_subscriptions(self) -> list[Any]:
            return [
                SimpleNamespace(
                    server_name="srv",
                    name="builds",
                    arguments={"repo": "fast-agent"},
                    wake=True,
                    once=False,
                    min_poll_ms=5000,
                    origin="user",
                    consumed_cursor="cur-7",
                    delivery="poll",
                )
            ]

        def has_tracked_tasks(self) -> bool:
            return True

        def task_next_handle_num(self) -> int:
            return 4

        def server_display_name(self, server_name: str) -> str:
            return "srv-display" if server_name == "srv_internal" else server_name

        def server_identity(self, server_name: str) -> str | None:
            return "srv-id"

    class _McpStub(ToolAgent):
        def __init__(self) -> None:
            super().__init__(
                AgentConfig(name="mcp_dev", instruction="MCP dev", model="passthrough")
            )
            self._aggregator = _FakeAggregator()
            self._skill_registry = None

        @property
        def aggregator(self) -> Any:
            return self._aggregator

        async def attach_mcp_server(
            self, *, server_name: str, server_config: Any = None, options: Any = None
        ) -> Any:
            return None

        async def detach_mcp_server(self, server_name: str) -> Any:
            return None

        def list_attached_mcp_servers(self) -> list[str]:
            return []

        @property
        def context(self) -> Any:
            return None

        @property
        def instruction_template(self) -> str:
            return ""

        @property
        def instruction_context(self) -> dict[str, str]:
            return {}

        @property
        def skill_manifests(self) -> tuple[Any, ...]:
            return ()

        @property
        def skill_read_access(self) -> Any:
            return None

        def set_skill_manifests(self, manifests: Any) -> None:
            pass

        def set_instruction_context(self, context: dict[str, str]) -> None:
            pass

        @property
        def skill_registry(self) -> Any:
            return self._skill_registry

        @skill_registry.setter
        def skill_registry(self, value: Any) -> None:
            self._skill_registry = value

        @property
        def shell_runtime_enabled(self) -> bool:
            return False

        @property
        def shell_access_modes(self) -> tuple[str, ...]:
            return ()

        @property
        def shell_runtime(self) -> Any:
            return None

    mcp_agent = _McpStub()
    assert isinstance(mcp_agent, McpAgentProtocol)

    session = _FakeSessionHandle(session_id="s-mcp")
    identity = _make_identity(session=session, session_cwd=tmp_path)
    stage1 = capture_save_stage1(
        session=session,
        active_agent=cast("AgentProtocol", mcp_agent),
        agent_registry=None,
        identity=identity,
    )

    assert stage1.saved_agent_snapshot.event_subscriptions == [
        SessionEventSubscriptionSnapshot(
            server="srv",
            name="builds",
            arguments={"repo": "fast-agent"},
            wake=True,
            once=False,
            min_poll_ms=5000,
            origin="user",
            cursor="cur-7",
            delivery="poll",
        )
    ]
    assert stage1.saved_agent_snapshot.mcp_task_next_handle == 4
    assert len(stage1.saved_agent_snapshot.mcp_tasks) == 1
    task = stage1.saved_agent_snapshot.mcp_tasks[0]
    assert task.handle == "m1"
    assert task.server == "srv-display"
    assert task.answered_input_keys == ["k1", "k2"]
    assert task.pending_wake is True
    assert task.terminal_detail == "completed detail"
    assert task.terminal_result is not None


def test_capture_session_snapshot_end_to_end_with_git_and_checkpoint_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    commit = _init_git_repo(repo)
    monkeypatch.setattr(get_settings(), "git_aware", True)

    session_dir = tmp_path / "sessions" / "s-e2e"
    session_dir.mkdir(parents=True)
    initial = seed_session_snapshot(session_id="s-e2e", metadata={"title": "E2E"})
    (session_dir / "session.json").write_text(
        json.dumps(initial.model_dump(mode="json")),
        encoding="utf-8",
    )

    session = _FakeSessionHandle(session_id="s-e2e", directory=session_dir, snapshot=initial)
    agent = _Agent(
        name="dev",
        instruction="Hello",
        config=AgentConfig(name="dev", model="passthrough"),
    )
    identity = _make_identity(session=session, session_cwd=repo)

    first = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", agent),
        agent_registry={"dev": cast("AgentProtocol", agent)},
        identity=identity,
        refresh_git=True,
    )
    assert first.continuation.git is not None
    assert first.continuation.git.started is not None
    assert first.continuation.git.started.commit == commit
    assert first.continuation.git.current is not None
    assert first.continuation.git.current.commit == commit

    # Persist first snapshot, then verify refresh_git=False reuses git with zero git calls
    (session_dir / "session.json").write_text(
        json.dumps(first.model_dump(mode="json")),
        encoding="utf-8",
    )

    def _fail_git(cwd: Path) -> GitMetadata | None:
        raise AssertionError("checkpoint capture must not invoke git")

    monkeypatch.setattr(git_metadata_module, "capture_git_metadata", _fail_git)

    ckpt = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", agent),
        agent_registry={"dev": cast("AgentProtocol", agent)},
        identity=identity,
        refresh_git=False,
    )
    assert ckpt.continuation.git == first.continuation.git


def test_capture_session_snapshot_records_catalog_cost(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from fast_agent.llm.usage_tracking import CompletionTokenUsage, PromptTokenUsage
    from fast_agent.session import SessionManager

    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # bundled pricing catalog only
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    try:
        session = manager.create_session()
        agent = _Agent(name="foo", instruction="prompt", config=AgentConfig("foo"))
        usage = UsageAccumulator()
        usage.set_context_window_size(200_000)
        usage.add_turn(
            TurnUsage(
                provider=Provider.COPILOT,
                usage_schema=UsageSchema.OPENAI_RESPONSES,
                model="claude-opus-5",
                prompt=PromptTokenUsage(total=40_000),
                completion=CompletionTokenUsage(total=2_000),
            )
        )
        agent.usage_accumulator = usage

        snapshot = capture_session_snapshot(
            session=session,
            active_agent=cast("AgentProtocol", agent),
            agent_registry=None,
            identity=_make_identity(session=session, session_cwd=tmp_path),
        )

        context = snapshot.analysis.context_state["foo"]
        assert (context.context_tokens, context.context_window) == (42_000, 200_000)
        assert context.compaction_auto is get_settings().compaction.auto
        assert snapshot.analysis.usage_summary is not None
        assert snapshot.analysis.usage_summary.cost_usd is not None
        assert snapshot.analysis.usage_summary.cost_usd > 0
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_save_history_persists_explicit_resolved_prompts_and_tracks_active_agent(
    tmp_path: Path,
) -> None:
    from fast_agent.session import SessionManager
    from fast_agent.types import PromptMessageExtended

    manager = SessionManager(
        session_format=8,
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    try:
        session = manager.create_session()
        foo_agent = _Agent(
            name="foo",
            instruction="Template-like {{env}} foo prompt",
            config=AgentConfig("foo", instruction="Template foo", model="passthrough"),
            llm=_Llm(
                model_name="passthrough",
                provider_name="fast-agent",
                request_params=RequestParams(max_tokens=100),
            ),
        )
        foo_agent.message_history = [
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="hello from foo")],
            ),
        ]
        bar_agent = _Agent(
            name="bar",
            instruction="Resolved bar prompt",
            config=AgentConfig("bar", instruction="Template bar", model="passthrough"),
            llm=_Llm(
                model_name="passthrough",
                provider_name="fast-agent",
                request_params=RequestParams(max_tokens=200),
            ),
        )
        bar_agent.message_history = [
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="hello from bar")],
            ),
        ]
        registry = cast("dict[str, AgentProtocol]", {"foo": foo_agent, "bar": bar_agent})

        await session.save_history(
            cast("AgentProtocol", foo_agent),
            agent_registry=registry,
            resolved_prompts={"foo": "Resolved ACP foo prompt"},
        )
        await session.save_history(
            cast("AgentProtocol", bar_agent),
            agent_registry=registry,
        )

        payload = json.loads((session.directory / "session.json").read_text(encoding="utf-8"))
        assert payload["schema_version"] == SESSION_SNAPSHOT_SCHEMA_VERSION
        assert payload["continuation"]["active_agent"] == "bar"
        agents_payload = payload["continuation"]["agents"]
        assert set(agents_payload) == {"foo", "bar"}
        assert agents_payload["foo"]["history_file"] == "history_foo.json"
        assert agents_payload["bar"]["history_file"] == "history_bar.json"
        assert agents_payload["bar"]["resolved_prompt"] == "Resolved bar prompt"

        # Explicit resolved_prompts override wins on save
        await session.save_history(
            cast("AgentProtocol", foo_agent),
            resolved_prompts={"foo": "Explicit override foo prompt"},
        )
        updated = session.load_snapshot()
        assert updated.continuation.active_agent == "foo"
        assert updated.continuation.agents["foo"].resolved_prompt == "Explicit override foo prompt"
    finally:
        manager.close()
