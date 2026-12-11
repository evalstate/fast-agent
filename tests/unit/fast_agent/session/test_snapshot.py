from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.config import get_settings
from fast_agent.core.agent_capabilities import AgentCapabilityMode, set_agent_capability_mode
from fast_agent.llm.request_params import RequestParams
from fast_agent.llm.usage_tracking import UsageAccumulator
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.session import (
    SESSION_SNAPSHOT_SCHEMA_VERSION,
    SessionAgentSnapshot,
    SessionAnalysisSnapshot,
    SessionAttachmentRef,
    SessionCardProvenanceRef,
    SessionChildLinkSnapshot,
    SessionContinuationSnapshot,
    SessionDiagnosticSnapshot,
    SessionExecutionSnapshot,
    SessionGitSnapshot,
    SessionGitStateSnapshot,
    SessionLineageSnapshot,
    SessionMetadataSnapshot,
    SessionModelOverlayRef,
    SessionRequestSettingsSnapshot,
    SessionSnapshot,
    SessionTimingSummarySnapshot,
    SessionUsageSummarySnapshot,
    capture_session_snapshot,
    load_session_snapshot,
)
from fast_agent.session.identity import SessionSaveIdentity
from fast_agent.session.session_manager import SessionManager

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session.session_manager import Session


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


def _commit_change(repo: Path) -> str:
    (repo / "demo.txt").write_text("two\n", encoding="utf-8")
    _run_git(repo, "add", "demo.txt")
    _run_git(repo, "commit", "-m", "second")
    return _run_git(repo, "rev-parse", "HEAD")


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
        self.resolved_model = _ResolvedModel(
            _Overlay(overlay_manifest_path) if overlay_manifest_path is not None else None,
            selected_model_name=model_name,
        )


class _UsageAccumulator(UsageAccumulator):
    def __init__(self, summary: dict[str, object]) -> None:
        from fast_agent.llm.provider_types import Provider
        from fast_agent.llm.usage_tracking import TurnUsage, UsageSchema, UsageSummary

        canonical = UsageSummary.model_validate(summary)
        super().__init__(
            turns=[
                TurnUsage(
                    provider=Provider.GENERIC,
                    usage_schema=UsageSchema.OPENAI_CHAT,
                    model="test",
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
        usage_summary: dict[str, object] | None = None,
        attached_mcp_servers: list[str] | None = None,
        child_agents: dict[str, object] | None = None,
        message_history: list[PromptMessageExtended] | None = None,
    ) -> None:
        self.name = name
        self.instruction = instruction
        self.config = config
        self.llm = llm
        self.usage_accumulator: UsageAccumulator | None = (
            _UsageAccumulator(usage_summary) if usage_summary is not None else None
        )
        self._attached_mcp_servers = list(attached_mcp_servers or [])
        self._child_agents = dict(child_agents or {})
        self.message_history = list(message_history or [])

    def list_attached_mcp_servers(self) -> list[str]:
        return list(self._attached_mcp_servers)

    @property
    def agent_backed_tools(self) -> dict[str, object]:
        return dict(self._child_agents)


def test_session_snapshot_v5_round_trips_unchanged() -> None:
    snapshot = SessionSnapshot(
        session_id="2604141705-AbCd12",
        created_at=datetime(2026, 4, 14, 17, 5, 0),
        last_activity=datetime(2026, 4, 14, 17, 9, 0),
        metadata=SessionMetadataSnapshot(
            title="Demo",
            first_user_preview="hello",
            pinned=True,
            extras={"model": "passthrough"},
        ),
        continuation=SessionContinuationSnapshot(
            active_agent="dev",
            cwd="/tmp/workspace",
            git=SessionGitStateSnapshot(
                started=SessionGitSnapshot(
                    cwd="/tmp/workspace",
                    repository_root="/tmp/workspace",
                    commit="a" * 40,
                    captured_at=datetime(2026, 4, 14, 17, 5, 1),
                    remote_url="https://github.com/fast-agent-ai/fast-agent.git",
                    github_repository="fast-agent-ai/fast-agent",
                    branch="main",
                    dirty=False,
                ),
                current=SessionGitSnapshot(
                    cwd="/tmp/workspace",
                    repository_root="/tmp/workspace",
                    commit="b" * 40,
                    captured_at=datetime(2026, 4, 14, 17, 9, 1),
                    remote_url="https://github.com/fast-agent-ai/fast-agent.git",
                    github_repository="fast-agent-ai/fast-agent",
                    branch="main",
                    dirty=True,
                ),
            ),
            lineage=SessionLineageSnapshot(
                forked_from="2604141600-ZzYyXx",
                acp_session_id="acp-123",
            ),
            agents={
                "dev": SessionAgentSnapshot(
                    history_file="history_dev.json",
                    resolved_prompt="You are dev.",
                    model="passthrough",
                    provider="test",
                    capability_mode="orchestrate",
                    request_settings=SessionRequestSettingsSnapshot(
                        max_tokens=2048,
                        temperature=0.2,
                        use_history=True,
                    ),
                    card_provenance=[SessionCardProvenanceRef(ref="cards/dev.md")],
                    attachment_refs=[SessionAttachmentRef(ref="attachments/readme.md")],
                    model_overlay_refs=[SessionModelOverlayRef(ref="overlay://fast")],
                )
            },
        ),
        analysis=SessionAnalysisSnapshot(
            usage_summary=SessionUsageSummarySnapshot(total_tokens=42),
            timing_summary=SessionTimingSummarySnapshot(duration_seconds=1.5),
            provider_diagnostics=[
                SessionDiagnosticSnapshot(message="provider ok", details={"kind": "info"})
            ],
            transport_diagnostics=[
                SessionDiagnosticSnapshot(message="transport ok", details={"kind": "info"})
            ],
        ),
        execution=SessionExecutionSnapshot(
            resumable=False,
            child_link=SessionChildLinkSnapshot(
                parent_session_id="2604141600-ZzYyXx",
                parent_agent_name="parent",
                parent_tool_call_id="tool-123",
            ),
            status="completed",
            started_at=datetime(2026, 4, 14, 17, 5, 0),
            completed_at=datetime(2026, 4, 14, 17, 9, 0),
        ),
    )

    payload = snapshot.model_dump(mode="json")
    reloaded = load_session_snapshot(payload)

    assert reloaded == snapshot


@pytest.mark.parametrize("legacy_version", [None, 2, 3])
def test_retired_legacy_snapshot_versions_raise_value_error(
    legacy_version: int | None,
) -> None:
    payload: dict[str, object] = {"session_id": "2604141705-AbCd12"}
    if legacy_version is not None:
        payload["schema_version"] = legacy_version

    with pytest.raises(ValueError, match="Unsupported session snapshot schema version"):
        load_session_snapshot(payload)


def test_v4_snapshot_migrates_capability_mode() -> None:
    payload = {
        "schema_version": 4,
        "session_id": "2604141705-AbCd12",
        "created_at": "2026-04-14T17:05:00",
        "last_activity": "2026-04-14T17:09:00",
        "metadata": {},
        "continuation": {},
        "analysis": {},
        "execution": {},
    }

    snapshot = load_session_snapshot(payload)

    assert snapshot.schema_version == SESSION_SNAPSHOT_SCHEMA_VERSION
    assert snapshot.continuation.agents == {}


def test_capture_session_snapshot_persists_capability_mode(tmp_path: Path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    agent = ToolAgent(AgentConfig("foo"))
    set_agent_capability_mode(agent, AgentCapabilityMode.ORCHESTRATE)

    snapshot = capture_session_snapshot(
        session=session,
        active_agent=agent,
        agent_registry=None,
        identity=SessionSaveIdentity(
            manager=manager,
            session=session,
            created=False,
            acp_session_id=None,
            session_cwd=tmp_path,
            session_store_scope="workspace",
            session_store_cwd=tmp_path,
        ),
    )

    assert snapshot.continuation.agents["foo"].capability_mode == "orchestrate"


def test_capture_session_snapshot_maps_runtime_state_for_all_known_agents(tmp_path: Path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session(
        metadata={
            "forked_from": "2604141600-ZzYyXx",
            "last_history_by_agent": {
                "foo": "history_foo.json",
                "bar": "history_bar.json",
            },
        }
    )
    session.info.history_files = ["history_foo.json", "history_bar.json"]

    foo_config = AgentConfig(
        "foo",
        instruction="template foo",
        model="config-foo",
        use_history=False,
        default_request_params=RequestParams(
            max_tokens=111,
            parallel_tool_calls=False,
        ),
    )
    bar_config = AgentConfig(
        "bar",
        instruction="template bar",
        model="config-bar",
        default_request_params=RequestParams(max_tokens=222),
    )
    bar_config.source_path = tmp_path / "cards" / "bar.md"

    foo_agent = _Agent(
        name="foo",
        instruction="resolved foo prompt",
        config=foo_config,
    )
    bar_agent = _Agent(
        name="bar",
        instruction="resolved bar prompt",
        config=bar_config,
        llm=_Llm(
            model_name="runtime-bar",
            provider_name="anthropic",
            request_params=RequestParams(
                max_tokens=4096,
                temperature=0.2,
                top_p=0.9,
                top_k=5,
                min_p=0.1,
                presence_penalty=0.3,
                frequency_penalty=0.4,
                repetition_penalty=1.1,
                use_history=True,
                parallel_tool_calls=True,
                max_iterations=7,
                tool_result_mode="selectable",
                streaming_timeout=12.5,
                service_tier="flex",
            ),
            overlay_manifest_path=tmp_path / "overlays" / "bar.yaml",
        ),
        usage_summary={
            "prompt": {"total": 100},
            "completion": {"total": 25},
            "provider_attempts": 1,
            "tool_calls": 0,
        },
        attached_mcp_servers=["zeta", "alpha"],
        child_agents={
            "agent__child-b": _ChildAgent("child-b"),
            "agent__child-a": _ChildAgent("child-a"),
        },
    )

    identity = SessionSaveIdentity(
        manager=manager,
        session=session,
        created=False,
        acp_session_id="acp-123",
        session_cwd=tmp_path / "workspace",
        session_store_scope="workspace",
        session_store_cwd=tmp_path,
    )

    snapshot = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", bar_agent),
        agent_registry=cast(
            "dict[str, AgentProtocol]",
            {"foo": foo_agent, "bar": bar_agent},
        ),
        identity=identity,
    )

    assert snapshot.continuation.active_agent == "bar"
    assert snapshot.continuation.cwd == str((tmp_path / "workspace"))
    assert snapshot.continuation.lineage.forked_from == "2604141600-ZzYyXx"
    assert snapshot.continuation.lineage.acp_session_id == "acp-123"
    assert set(snapshot.continuation.agents) == {"foo", "bar"}

    foo_snapshot = snapshot.continuation.agents["foo"]
    assert foo_snapshot.history_file == "history_foo.json"
    assert foo_snapshot.resolved_prompt == "resolved foo prompt"
    assert foo_snapshot.model == "config-foo"
    assert foo_snapshot.model_spec == "config-foo"
    assert foo_snapshot.provider is None
    foo_params = foo_config.default_request_params
    assert foo_params is not None
    assert foo_snapshot.request_settings == SessionRequestSettingsSnapshot(
        max_tokens=foo_params.max_tokens,
        use_history=foo_params.use_history,
        parallel_tool_calls=foo_params.parallel_tool_calls,
        max_iterations=foo_params.max_iterations,
        tool_result_mode=foo_params.tool_result_mode,
        streaming_timeout=foo_params.streaming_timeout,
        streaming_timeout_configured=False,
    )

    bar_snapshot = snapshot.continuation.agents["bar"]
    assert bar_snapshot.history_file == "history_bar.json"
    assert bar_snapshot.resolved_prompt == "resolved bar prompt"
    assert bar_snapshot.model == "runtime-bar"
    assert bar_snapshot.model_spec == "runtime-bar?service_tier=flex"
    assert bar_snapshot.provider == "anthropic"
    assert bar_snapshot.request_settings == SessionRequestSettingsSnapshot(
        max_tokens=4096,
        temperature=0.2,
        top_p=0.9,
        top_k=5,
        min_p=0.1,
        presence_penalty=0.3,
        frequency_penalty=0.4,
        repetition_penalty=1.1,
        use_history=True,
        parallel_tool_calls=True,
        max_iterations=7,
        tool_result_mode="selectable",
        streaming_timeout=12.5,
        streaming_timeout_configured=True,
        service_tier="flex",
    )
    assert bar_snapshot.card_provenance == [
        SessionCardProvenanceRef(ref=str((tmp_path / "cards" / "bar.md").resolve()))
    ]
    assert bar_snapshot.attachment_refs == [
        SessionAttachmentRef(ref="mcp_server:alpha"),
        SessionAttachmentRef(ref="mcp_server:zeta"),
        SessionAttachmentRef(ref="agent_tool:child-a"),
        SessionAttachmentRef(ref="agent_tool:child-b"),
    ]
    assert bar_snapshot.model_overlay_refs == [
        SessionModelOverlayRef(ref=str((tmp_path / "overlays" / "bar.yaml").resolve()))
    ]
    assert snapshot.analysis.usage_summary == SessionUsageSummarySnapshot(
        prompt_tokens=100,
        completion_tokens=25,
        total_tokens=125,
        provider_attempts=1,
        tool_calls=0,
        model="test",
    )


def test_capture_session_snapshot_preserves_runtime_x_search_setting(tmp_path: Path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    agent = _Agent(
        name="xai",
        instruction="instruction",
        config=AgentConfig("xai", model="xai.grok-4"),
        llm=_Llm(
            model_name="xai.grok-4?x_search=off",
            provider_name="xai",
            request_params=RequestParams(),
        ),
    )
    assert agent.llm is not None
    agent.llm.x_search_supported = True
    agent.llm.x_search_enabled = True

    snapshot = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", agent),
        agent_registry=None,
        identity=SessionSaveIdentity(
            manager=manager,
            session=session,
            created=False,
            acp_session_id=None,
            session_cwd=tmp_path,
            session_store_scope="workspace",
            session_store_cwd=tmp_path,
        ),
    )

    assert snapshot.continuation.agents["xai"].model_spec == "xai.grok-4?x_search=on"


def test_capture_session_snapshot_preserves_existing_execution_metadata(tmp_path: Path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    persisted = SessionSnapshot(
        session_id=session.info.name,
        created_at=session.info.created_at,
        last_activity=session.info.last_activity,
        continuation=SessionContinuationSnapshot(
            cwd="/persisted/cwd",
            lineage=SessionLineageSnapshot(acp_session_id="persisted-acp"),
            agents={
                "foo": SessionAgentSnapshot(
                    history_file="history_foo.json",
                    model="persisted-model",
                    provider="persisted-provider",
                ),
                "bar": SessionAgentSnapshot(
                    history_file="history_bar.json",
                    resolved_prompt="persisted bar prompt",
                ),
            },
        ),
        execution=SessionExecutionSnapshot(
            resumable=False,
            child_link=SessionChildLinkSnapshot(
                parent_session_id="2604141600-ZzYyXx",
                parent_agent_name="parent",
                parent_tool_call_id="tool-123",
            ),
            status="failed",
            started_at=datetime(2026, 4, 14, 17, 5, 0),
            completed_at=datetime(2026, 4, 14, 17, 9, 0),
        ),
    )
    (session.directory / "session.json").write_text(
        json.dumps(persisted.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )

    foo_config = AgentConfig("foo", instruction="template foo", model=None)
    foo_agent = _Agent(
        name="foo",
        instruction="resolved foo prompt",
        config=foo_config,
    )
    identity = SessionSaveIdentity(
        manager=manager,
        session=session,
        created=False,
        acp_session_id=None,
        session_cwd=None,
        session_store_scope="workspace",
        session_store_cwd=tmp_path,
    )

    snapshot = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", foo_agent),
        agent_registry=None,
        identity=identity,
    )

    foo_snapshot = snapshot.continuation.agents["foo"]
    bar_snapshot = snapshot.continuation.agents["bar"]
    assert snapshot.continuation.cwd == "/persisted/cwd"
    assert snapshot.continuation.lineage.acp_session_id == "persisted-acp"
    assert foo_snapshot.history_file == "history_foo.json"
    assert foo_snapshot.model == "persisted-model"
    assert foo_snapshot.model_spec == "persisted-model"
    assert foo_snapshot.provider == "persisted-provider"
    assert bar_snapshot.history_file == "history_bar.json"
    assert bar_snapshot.resolved_prompt == "persisted bar prompt"
    assert snapshot.execution == persisted.execution


def test_capture_session_snapshot_tracks_started_and_current_git_commits(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    first_commit = _init_git_repo(workspace)
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text("git_aware: true\n", encoding="utf-8")
    get_settings(config_path=str(config_path))

    manager = SessionManager(
        cwd=workspace,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session(
        metadata={"last_history_by_agent": {"foo": "history_foo.json"}}
    )
    session.info.history_files = ["history_foo.json"]
    agent = _Agent(
        name="foo",
        instruction="resolved foo prompt",
        config=AgentConfig("foo", instruction="template foo", model=None),
    )
    identity = SessionSaveIdentity(
        manager=manager,
        session=session,
        created=False,
        acp_session_id=None,
        session_cwd=workspace,
        session_store_scope="workspace",
        session_store_cwd=workspace,
    )

    first_snapshot = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", agent),
        agent_registry=None,
        identity=identity,
    )
    assert first_snapshot.continuation.git is not None
    assert first_snapshot.continuation.git.started is not None
    assert first_snapshot.continuation.git.current is not None
    assert first_snapshot.continuation.git.started.commit == first_commit
    assert first_snapshot.continuation.git.current.commit == first_commit
    assert first_snapshot.continuation.git.current.github_repository == "fast-agent-ai/fast-agent"

    (session.directory / "session.json").write_text(
        json.dumps(first_snapshot.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    second_commit = _commit_change(workspace)

    second_snapshot = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", agent),
        agent_registry=None,
        identity=identity,
    )

    assert second_snapshot.continuation.git is not None
    assert second_snapshot.continuation.git.started is not None
    assert second_snapshot.continuation.git.current is not None
    assert second_snapshot.continuation.git.started.commit == first_commit
    assert second_snapshot.continuation.git.current.commit == second_commit


def test_capture_session_snapshot_checkpoint_reuses_captured_git_state(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    first_commit = _init_git_repo(workspace)
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text("git_aware: true\n", encoding="utf-8")
    get_settings(config_path=str(config_path))

    manager = SessionManager(
        cwd=workspace,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session(
        metadata={"last_history_by_agent": {"foo": "history_foo.json"}}
    )
    session.info.history_files = ["history_foo.json"]
    agent = _Agent(
        name="foo",
        instruction="resolved foo prompt",
        config=AgentConfig("foo", instruction="template foo", model=None),
    )
    identity = SessionSaveIdentity(
        manager=manager,
        session=session,
        created=False,
        acp_session_id=None,
        session_cwd=workspace,
        session_store_scope="workspace",
        session_store_cwd=workspace,
    )

    # A session's first save captures provenance even as a checkpoint.
    first_snapshot = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", agent),
        agent_registry=None,
        identity=identity,
        refresh_git=False,
    )
    assert first_snapshot.continuation.git is not None
    assert first_snapshot.continuation.git.current is not None
    assert first_snapshot.continuation.git.current.commit == first_commit

    (session.directory / "session.json").write_text(
        json.dumps(first_snapshot.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    second_commit = _commit_change(workspace)

    # Checkpoints reuse the captured state instead of shelling out to git.
    checkpoint_snapshot = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", agent),
        agent_registry=None,
        identity=identity,
        refresh_git=False,
    )
    assert checkpoint_snapshot.continuation.git is not None
    assert checkpoint_snapshot.continuation.git.current is not None
    assert checkpoint_snapshot.continuation.git.current.commit == first_commit

    # Turn boundaries refresh to the live repository state.
    refreshed_snapshot = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", agent),
        agent_registry=None,
        identity=identity,
    )
    assert refreshed_snapshot.continuation.git is not None
    assert refreshed_snapshot.continuation.git.current is not None
    assert refreshed_snapshot.continuation.git.current.commit == second_commit

    # A resumed session can retain the original git state in its compatibility
    # SessionInfo even after a full save persists a refreshed state.
    session.info.metadata["git"] = first_snapshot.continuation.git.model_dump(
        mode="json", exclude_none=True
    )
    (session.directory / "session.json").write_text(
        json.dumps(refreshed_snapshot.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )

    resumed_checkpoint = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", agent),
        agent_registry=None,
        identity=identity,
        refresh_git=False,
    )
    assert resumed_checkpoint.continuation.git is not None
    assert resumed_checkpoint.continuation.git.current is not None
    assert resumed_checkpoint.continuation.git.current.commit == second_commit


def test_capture_session_snapshot_omits_git_when_config_disabled(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    _init_git_repo(workspace)
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text("", encoding="utf-8")
    get_settings(config_path=str(config_path))

    manager = SessionManager(
        cwd=workspace,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session(
        metadata={"last_history_by_agent": {"foo": "history_foo.json"}}
    )
    session.info.history_files = ["history_foo.json"]
    agent = _Agent(
        name="foo",
        instruction="resolved foo prompt",
        config=AgentConfig("foo", instruction="template foo", model=None),
    )

    snapshot = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", agent),
        agent_registry=None,
        identity=SessionSaveIdentity(
            manager=manager,
            session=session,
            created=False,
            acp_session_id=None,
            session_cwd=workspace,
            session_store_scope="workspace",
            session_store_cwd=workspace,
        ),
    )

    assert snapshot.continuation.git is None


def test_capture_session_snapshot_prefers_explicit_resolved_prompts(tmp_path: Path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    foo_agent = _Agent(
        name="foo",
        instruction="agent instruction foo",
        config=AgentConfig("foo", instruction="template foo", model=None),
    )
    bar_agent = _Agent(
        name="bar",
        instruction="agent instruction bar",
        config=AgentConfig("bar", instruction="template bar", model=None),
    )
    identity = SessionSaveIdentity(
        manager=manager,
        session=session,
        created=False,
        acp_session_id="acp-123",
        session_cwd=tmp_path / "workspace",
        session_store_scope="workspace",
        session_store_cwd=tmp_path,
    )

    snapshot = capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", foo_agent),
        agent_registry=cast("dict[str, AgentProtocol]", {"foo": foo_agent, "bar": bar_agent}),
        identity=identity,
        resolved_prompts={"foo": "resolved foo from acp", "bar": "resolved bar from acp"},
    )

    assert snapshot.continuation.agents["foo"].resolved_prompt == "resolved foo from acp"
    assert snapshot.continuation.agents["bar"].resolved_prompt == "resolved bar from acp"


@pytest.mark.asyncio
async def test_save_history_writes_captured_snapshot_payload(tmp_path: Path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    agent = _Agent(
        name="main",
        instruction="Resolved main prompt",
        config=AgentConfig("main", instruction="Template prompt", model="passthrough"),
        llm=_Llm(
            model_name="passthrough",
            provider_name="fast-agent",
            request_params=RequestParams(max_tokens=123, temperature=0.4),
        ),
        usage_summary={
            "prompt": {"total": 11},
            "completion": {"total": 7},
            "provider_attempts": 1,
            "tool_calls": 0,
        },
        message_history=[
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="hello save path")],
            ),
            PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="saved")],
            ),
        ],
    )

    await session.save_history(cast("AgentProtocol", agent))

    payload = json.loads((session.directory / "session.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == SESSION_SNAPSHOT_SCHEMA_VERSION
    assert payload["continuation"]["active_agent"] == "main"
    assert payload["metadata"]["first_user_preview"] == "hello save path"

    agent_payload = payload["continuation"]["agents"]["main"]
    assert agent_payload["history_file"] == "history_main.json"
    assert agent_payload["resolved_prompt"] == "Resolved main prompt"
    assert agent_payload["model"] == "passthrough"
    assert agent_payload["provider"] == "fast-agent"
    assert agent_payload["request_settings"]["max_tokens"] == 123
    assert agent_payload["request_settings"]["temperature"] == 0.4
    assert payload["analysis"]["usage_summary"] == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
        "cache_read_tokens": None,
        "provider_attempts": 1,
        "tool_calls": 0,
        "model": "test",
        "cost_usd": None,
    }


@pytest.mark.asyncio
async def test_save_history_persists_explicit_resolved_prompts(tmp_path: Path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    agent = _Agent(
        name="main",
        instruction="Template-like {{env}} prompt",
        config=AgentConfig("main", instruction="Template prompt", model="passthrough"),
        llm=_Llm(
            model_name="passthrough",
            provider_name="fast-agent",
            request_params=RequestParams(max_tokens=123),
        ),
        message_history=[
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="hello save path")],
            ),
            PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="saved")],
            ),
        ],
    )

    await session.save_history(
        cast("AgentProtocol", agent),
        resolved_prompts={"main": "Resolved ACP prompt"},
    )

    payload = json.loads((session.directory / "session.json").read_text(encoding="utf-8"))
    assert payload["continuation"]["agents"]["main"]["resolved_prompt"] == "Resolved ACP prompt"


@pytest.mark.asyncio
async def test_save_history_tracks_most_recent_active_agent_across_known_agents(
    tmp_path: Path,
) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()

    foo_agent = _Agent(
        name="foo",
        instruction="Resolved foo prompt",
        config=AgentConfig("foo", instruction="Template foo", model="passthrough"),
        llm=_Llm(
            model_name="passthrough",
            provider_name="fast-agent",
            request_params=RequestParams(max_tokens=100),
        ),
        message_history=[
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="hello from foo")],
            ),
        ],
    )
    bar_agent = _Agent(
        name="bar",
        instruction="Resolved bar prompt",
        config=AgentConfig("bar", instruction="Template bar", model="passthrough"),
        llm=_Llm(
            model_name="passthrough",
            provider_name="fast-agent",
            request_params=RequestParams(max_tokens=200),
        ),
        message_history=[
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="hello from bar")],
            ),
        ],
    )
    registry = cast("dict[str, AgentProtocol]", {"foo": foo_agent, "bar": bar_agent})

    await session.save_history(
        cast("AgentProtocol", foo_agent),
        agent_registry=registry,
    )
    await session.save_history(
        cast("AgentProtocol", bar_agent),
        agent_registry=registry,
    )

    payload = json.loads((session.directory / "session.json").read_text(encoding="utf-8"))
    continuation = payload["continuation"]
    assert continuation["active_agent"] == "bar"

    agents_payload = continuation["agents"]
    assert set(agents_payload) == {"foo", "bar"}
    assert agents_payload["foo"]["history_file"] == "history_foo.json"
    assert agents_payload["bar"]["history_file"] == "history_bar.json"
    assert agents_payload["foo"]["resolved_prompt"] == "Resolved foo prompt"
    assert agents_payload["bar"]["resolved_prompt"] == "Resolved bar prompt"


def _capture(manager: SessionManager, session: Session, agent: object, tmp_path: Path, **kwargs):
    return capture_session_snapshot(
        session=session,
        active_agent=cast("AgentProtocol", agent),
        agent_registry=None,
        identity=SessionSaveIdentity(
            manager=manager,
            session=session,
            created=False,
            acp_session_id=None,
            session_cwd=tmp_path,
            session_store_scope="workspace",
            session_store_cwd=tmp_path,
        ),
        **kwargs,
    )


def test_analysis_snapshot_telemetry_fields_are_optional_and_round_trip() -> None:
    legacy = SessionAnalysisSnapshot.model_validate({"usage_summary": {"prompt_tokens": 1}})
    assert legacy.context_state == {}
    assert legacy.receipt_watermark == {}

    analysis = SessionAnalysisSnapshot.model_validate(
        {
            "context_state": {"foo": {"context_tokens": 10, "context_window": 100}},
            "receipt_watermark": {"child": 3},
        }
    )
    assert analysis.context_state["foo"].compaction_auto is True
    assert analysis.context_state["foo"].compaction_trigger_tokens is None
    assert SessionAnalysisSnapshot.model_validate(analysis.model_dump(mode="json")) == analysis


def test_capture_session_snapshot_records_context_state_and_catalog_cost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fast_agent.llm.provider_types import Provider
    from fast_agent.llm.usage_tracking import (
        CompletionTokenUsage,
        PromptTokenUsage,
        TurnUsage,
        UsageSchema,
    )

    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # bundled pricing catalog only
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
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

    snapshot = _capture(manager, session, agent, tmp_path)

    context = snapshot.analysis.context_state["foo"]
    assert (context.context_tokens, context.context_window) == (42_000, 200_000)
    assert context.compaction_auto is get_settings().compaction.auto
    # No provider-reported cost: the summary is priced from the catalog instead.
    assert snapshot.analysis.usage_summary is not None
    assert snapshot.analysis.usage_summary.cost_usd is not None
    assert snapshot.analysis.usage_summary.cost_usd > 0


@pytest.mark.asyncio
async def test_receipt_watermark_is_captured_and_preserved(tmp_path: Path) -> None:
    from fast_agent.session.snapshot import (
        session_receipt_watermark,
        set_session_receipt_watermark,
    )

    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    agent = ToolAgent(AgentConfig("foo"))

    assert session_receipt_watermark(session) is None
    assert _capture(manager, session, agent, tmp_path).analysis.receipt_watermark == {}

    set_session_receipt_watermark(session, {"child-a": 4})
    await session.save_history(agent)
    payload = json.loads((session.directory / "session.json").read_text(encoding="utf-8"))
    assert payload["analysis"]["receipt_watermark"] == {"child-a": 4}

    # A session object that never had a watermark attached keeps the persisted one.
    reloaded = manager.load_session(session.info.name)
    assert reloaded is not None
    assert _capture(manager, reloaded, agent, tmp_path).analysis.receipt_watermark == {"child-a": 4}
    assert _capture(
        manager, reloaded, agent, tmp_path, receipt_watermark={"child-a": 9}
    ).analysis.receipt_watermark == {"child-a": 9}
