from __future__ import annotations

import subprocess
import threading
from datetime import datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, cast

import pytest
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.context import Context
from fast_agent.core.agent_capabilities import AgentCapabilityMode, resolve_agent_capability_mode
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import parse_reasoning_setting
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.session import (
    NonResumableSessionError,
    SessionAgentSnapshot,
    SessionAttachmentRef,
    SessionChildLinkSnapshot,
    SessionContinuationSnapshot,
    SessionGitSnapshot,
    SessionGitStateSnapshot,
    SessionHydrationPolicy,
    SessionHydrator,
    SessionRequestSettingsSnapshot,
    SessionSnapshot,
)
from fast_agent.session.history_agent import HistoryAgent
from fast_agent.session.session_manager import SessionManager

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session.session_manager import Session


class _ProviderStub:
    def __init__(self) -> None:
        self.config_name = None


class _TurnRecord(str):
    def model_copy(self, *, deep: bool = False) -> "_TurnRecord":
        del deep
        return _TurnRecord(self)


class _UsageAccumulator:
    def __init__(self, turns: list[str] | None = None) -> None:
        self.turns = [_TurnRecord(turn) for turn in (turns or [])]
        self.model = None
        self.last_cache_activity_time = None
        self.context_window_size = None

    def model_copy(self, *, deep: bool = False) -> "_UsageAccumulator":
        del deep
        copied = _UsageAccumulator(list(self.turns))
        copied.model = self.model
        copied.last_cache_activity_time = self.last_cache_activity_time
        copied.context_window_size = self.context_window_size
        return copied

    def reset(self) -> None:
        self.turns.clear()

    def set_context_window_size(self, value) -> None:
        self.context_window_size = value

    def set_context_estimate(self, value: int | None) -> None:
        self.context_estimate = value

    def get_summary(self) -> dict[str, int]:
        return {}


class _Agent:
    def __init__(
        self,
        *,
        name: str,
        instruction: str,
        history: list[PromptMessageExtended] | None = None,
        attached_servers: list[str] | None = None,
    ) -> None:
        self.name = name
        self.instruction = instruction
        self.config = AgentConfig(name, instruction=instruction, model="passthrough")
        self.config.default_request_params = RequestParams(
            use_history=self.config.use_history,
            system_prompt=instruction,
        )
        self.usage_accumulator = _UsageAccumulator()
        self.llm = SimpleNamespace(
            usage_accumulator=self.usage_accumulator,
            default_request_params=self.config.default_request_params.model_copy(deep=True),
            model_name=self.config.model,
            provider=_ProviderStub(),
            resolved_model=SimpleNamespace(overlay=None),
            web_search_supported=False,
            web_search_enabled=False,
            web_fetch_supported=False,
            web_fetch_enabled=False,
            x_search_supported=False,
            x_search_enabled=False,
        )
        self.message_history = list(history or [])
        self.model_updates: list[str | None] = []
        self.attached_servers = list(attached_servers or [])
        self._agent_tools: dict[str, _Agent] = {}

    def clear(self, *, clear_prompts: bool = False) -> None:
        del clear_prompts
        self.message_history.clear()

    def set_instruction(self, instruction: str) -> None:
        self.instruction = instruction
        self.config.instruction = instruction
        params = self.config.default_request_params
        assert params is not None
        params.system_prompt = instruction
        self.llm.default_request_params.system_prompt = instruction

    async def set_model(self, model: str | None) -> None:
        self.model_updates.append(model)
        self.config.model = model

    async def attach_mcp_server(
        self,
        *,
        server_name: str,
        server_config: object | None = None,
        options: object | None = None,
    ) -> None:
        del server_config, options
        self.attached_servers.append(server_name)

    def list_attached_mcp_servers(self) -> list[str]:
        return list(self.attached_servers)

    @property
    def agent_backed_tools(self) -> dict[str, "_Agent"]:
        return dict(self._agent_tools)

    def add_agent_tool(
        self,
        child: "_Agent",
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> str:
        del description
        tool_name = name or f"agent__{child.name}"
        self._agent_tools[tool_name] = child
        return tool_name


class _FailingPromptAgent(_Agent):
    def set_instruction(self, instruction: str) -> None:
        del instruction
        raise RuntimeError("boom")


def _message(role: Literal["user", "assistant"], text: str) -> PromptMessageExtended:
    return PromptMessageExtended(
        role=role,
        content=[TextContent(type="text", text=text)],
    )


def _message_texts(agent: _Agent) -> list[str]:
    return [
        content.text
        for message in agent.message_history
        for content in message.content
        if isinstance(content, TextContent)
    ]


def _write_snapshot(session: Session, snapshot: SessionSnapshot) -> None:
    def update(draft: SessionSnapshot) -> None:
        draft.continuation = snapshot.continuation
        draft.analysis = snapshot.analysis

    session.patch_snapshot(update)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("saved_shell", "no_shell", "other_workspace", "acp_origin", "explicit_shell", "restored"),
    [
        (True, False, False, False, False, True),
        (True, True, False, False, False, False),
        (True, False, True, False, False, False),
        (True, False, False, True, False, False),
        (False, False, False, False, False, False),
        (False, False, False, False, True, True),
    ],
)
async def test_session_shell_restoration_respects_runtime_and_workspace(
    tmp_path: Path,
    saved_shell: bool,
    no_shell: bool,
    other_workspace: bool,
    acp_origin: bool,
    explicit_shell: bool,
    restored: bool,
) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
        # Only v8 can open a different workspace's session and skip shell restoration.
        session_format=8 if other_workspace else None,
    )
    metadata = {"cwd": str(tmp_path)}
    if acp_origin:
        metadata["acp_session_id"] = "editor-session"
    session = manager.create_session(metadata=metadata)
    source = McpAgent(AgentConfig("worker"), context=Context(shell_runtime=saved_shell))
    await session.save_history(
        cast("AgentProtocol", HistoryAgent(agent=source, message_history=[_message("user", "hi")]))
    )
    assert session.load_snapshot().continuation.agents["worker"].shell_enabled is saved_shell
    manager.release_session(session.session_id)

    current_workspace = tmp_path / "elsewhere" if other_workspace else tmp_path
    current_workspace.mkdir(exist_ok=True)
    resumed_manager = SessionManager(
        cwd=current_workspace,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
        session_format=manager.format_version,
    )
    resumed_session = resumed_manager.load_session(session.session_id)
    assert resumed_session is not None
    runtime = McpAgent(
        AgentConfig("worker"), context=Context(no_shell=no_shell, shell_runtime=explicit_shell)
    )
    result = await SessionHydrator().hydrate_session(
        session=resumed_session,
        agents={"worker": runtime},
        fallback_agent_name="worker",
    )
    assert runtime.shell_runtime_enabled is restored
    assert ("bash" in {tool.name for tool in (await runtime.list_tools()).tools}) is restored
    assert any(warning.code == "shell-restore-skipped" for warning in result.warnings) is (
        saved_shell and not restored
    )
    await source.shutdown()
    await runtime.shutdown()


@pytest.mark.asyncio
async def test_older_ptc_session_warns_about_missing_bindings(tmp_path: Path) -> None:
    from fast_agent.config import Settings

    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent", session_format=8)
    session = manager.create_session()
    snapshot = session.load_snapshot()
    snapshot.continuation.agents["worker"] = SessionAgentSnapshot(
        ptc_enabled=True, model_spec="passthrough"
    )
    _write_snapshot(session, snapshot)
    agent = McpAgent(AgentConfig("worker", skills=[]), context=Context(config=Settings()))
    try:
        result = await SessionHydrator().hydrate_session(
            session=session, agents={"worker": agent}, fallback_agent_name="worker"
        )
        assert any(warning.code == "ptc-bindings-missing" for warning in result.warnings)
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_resume_legacy_snapshot_after_ptc_fallback(tmp_path: Path) -> None:
    from unittest.mock import Mock

    from acp import AgentSideConnection

    from fast_agent.acp.terminal_runtime import ACPTerminalRuntime
    from fast_agent.config import Settings
    from fast_agent.ptc import PTC_TOOL_NAME

    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent", session_format=8)
    session = manager.create_session()
    snapshot = session.load_snapshot()
    snapshot.continuation.agents["worker"] = SessionAgentSnapshot(model_spec="passthrough?ptc=off")
    _write_snapshot(session, snapshot)
    agent = McpAgent(AgentConfig("worker", skills=[]), context=Context(config=Settings()))
    try:
        agent.restore_ptc(True)
        await agent.attach_llm(ModelFactory.create_factory("passthrough?ptc=on"))
        agent.set_external_runtime(ACPTerminalRuntime(Mock(spec=AgentSideConnection), "s", "t"))

        result = await SessionHydrator().hydrate_session(
            session=session, agents={"worker": agent}, fallback_agent_name="worker"
        )
        assert not result.warnings
        assert agent.config.model == "passthrough?ptc=off"
        agent.set_external_runtime(None)
        assert PTC_TOOL_NAME not in {tool.name for tool in (await agent.list_tools()).tools}
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_hydrator_rejects_non_resumable_execution_session(tmp_path: Path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    parent = manager.create_session()
    child = manager.create_child_session(
        parent,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="parent",
        ),
    )
    agent = _Agent(name="child", instruction="runtime")

    with pytest.raises(NonResumableSessionError, match="not resumable"):
        await SessionHydrator().hydrate_session(
            session=child,
            agents={"child": cast("AgentProtocol", agent)},
            fallback_agent_name="child",
        )


def _git(workspace: Path, *args: str) -> str:
    result = subprocess.run(
        ("git", "-C", str(workspace), *args),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _init_git_repo(workspace: Path) -> str:
    workspace.mkdir(parents=True)
    _git(workspace, "init")
    _git(workspace, "config", "user.email", "test@example.com")
    _git(workspace, "config", "user.name", "Test User")
    _git(workspace, "checkout", "-b", "main")
    (workspace / "README.md").write_text("first\n", encoding="utf-8")
    _git(workspace, "add", "README.md")
    _git(workspace, "commit", "-m", "first")
    return _git(workspace, "rev-parse", "HEAD")


@pytest.mark.asyncio
async def test_hydrate_session_restores_transcript_prompt_and_active_agent(
    tmp_path: Path,
) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()

    saved_foo = _Agent(
        name="foo",
        instruction="Stored foo prompt",
        history=[_message("user", "hello foo"), _message("assistant", "done foo")],
    )
    saved_bar = _Agent(
        name="bar",
        instruction="Stored bar prompt",
        history=[_message("user", "hello bar"), _message("assistant", "done bar")],
    )

    await session.save_history(
        cast("AgentProtocol", saved_foo),
        agent_registry={
            "foo": cast("AgentProtocol", saved_foo),
            "bar": cast("AgentProtocol", saved_bar),
        },
    )
    await session.save_history(
        cast("AgentProtocol", saved_bar),
        agent_registry={
            "foo": cast("AgentProtocol", saved_foo),
            "bar": cast("AgentProtocol", saved_bar),
        },
    )

    persisted_session = manager.load_session(session.session_id)
    assert persisted_session is not None

    runtime_foo = _Agent(name="foo", instruction="Changed foo prompt")
    runtime_bar = _Agent(name="bar", instruction="Changed bar prompt")

    result = await SessionHydrator().hydrate_session(
        session=persisted_session,
        agents={
            "foo": cast("AgentProtocol", runtime_foo),
            "bar": cast("AgentProtocol", runtime_bar),
        },
        fallback_agent_name="foo",
    )

    assert set(result.loaded_agents) == {"foo", "bar"}
    assert result.restored_prompts == {
        "foo": "Stored foo prompt",
        "bar": "Stored bar prompt",
    }
    assert result.active_agent == "bar"
    assert result.warnings == []
    assert runtime_foo.instruction == "Stored foo prompt"
    assert runtime_bar.instruction == "Stored bar prompt"
    assert _message_texts(runtime_foo) == ["hello foo", "done foo"]
    assert _message_texts(runtime_bar) == ["hello bar", "done bar"]


@pytest.mark.asyncio
async def test_hydrate_session_warns_for_missing_agent_and_history_file(tmp_path: Path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
        session_format=8,
    )
    session = manager.create_session()
    snapshot = SessionSnapshot(
        session_id=session.session_id,
        created_at=session.snapshot.created_at,
        last_activity=session.snapshot.last_activity,
        continuation=SessionContinuationSnapshot(
            active_agent="bar",
            agents={
                "foo": SessionAgentSnapshot(history_file="missing.json"),
                "bar": SessionAgentSnapshot(history_file="history_bar.json"),
            },
        ),
    )
    _write_snapshot(session, snapshot)

    persisted_session = manager.load_session(session.session_id)
    assert persisted_session is not None

    runtime_foo = _Agent(name="foo", instruction="runtime foo")
    result = await SessionHydrator().hydrate_session(
        session=persisted_session,
        agents={"foo": cast("AgentProtocol", runtime_foo)},
        fallback_agent_name="foo",
    )

    assert result.loaded_agents == {}
    assert result.skipped_agents == ["bar"]
    assert result.missing_history_files == ["missing.json"]
    assert result.active_agent == "foo"
    assert {warning.code for warning in result.warnings} == {
        "missing-active-agent",
        "missing-agent",
        "missing-history-file",
    }


@pytest.mark.asyncio
async def test_hydrate_session_warns_when_git_commit_or_branch_changed(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    first_commit = _init_git_repo(workspace)
    manager = SessionManager(
        cwd=workspace,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    snapshot = SessionSnapshot(
        session_id=session.session_id,
        created_at=session.snapshot.created_at,
        last_activity=session.snapshot.last_activity,
        continuation=SessionContinuationSnapshot(
            active_agent="foo",
            git=SessionGitStateSnapshot(
                current=SessionGitSnapshot(
                    cwd=str(workspace),
                    repository_root=str(workspace),
                    commit=first_commit,
                    captured_at=datetime.now(),
                    branch="main",
                    dirty=False,
                )
            ),
            agents={"foo": SessionAgentSnapshot()},
        ),
    )
    _write_snapshot(session, snapshot)

    _git(workspace, "checkout", "-b", "feature")
    (workspace / "README.md").write_text("second\n", encoding="utf-8")
    _git(workspace, "commit", "-am", "second")

    result = await SessionHydrator().hydrate_session(
        session=session,
        agents={"foo": cast("AgentProtocol", _Agent(name="foo", instruction="Stored prompt"))},
        fallback_agent_name=None,
    )

    warning = next(warning for warning in result.warnings if warning.code == "git-state-changed")
    assert "branch main -> feature" in warning.message
    assert f"commit {first_commit[:7]} -> " in warning.message


@pytest.mark.asyncio
async def test_hydrate_session_warns_when_git_dirty_state_changed(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    first_commit = _init_git_repo(workspace)
    manager = SessionManager(
        cwd=workspace,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    snapshot = SessionSnapshot(
        session_id=session.session_id,
        created_at=session.snapshot.created_at,
        last_activity=session.snapshot.last_activity,
        continuation=SessionContinuationSnapshot(
            active_agent="foo",
            git=SessionGitStateSnapshot(
                current=SessionGitSnapshot(
                    cwd=str(workspace),
                    repository_root=str(workspace),
                    commit=first_commit,
                    captured_at=datetime.now(),
                    branch="main",
                    dirty=False,
                )
            ),
            agents={"foo": SessionAgentSnapshot()},
        ),
    )
    _write_snapshot(session, snapshot)

    (workspace / "README.md").write_text("dirty\n", encoding="utf-8")

    result = await SessionHydrator().hydrate_session(
        session=session,
        agents={"foo": cast("AgentProtocol", _Agent(name="foo", instruction="Stored prompt"))},
        fallback_agent_name=None,
    )

    warning = next(warning for warning in result.warnings if warning.code == "git-state-changed")
    assert "working tree clean -> dirty" in warning.message


@pytest.mark.asyncio
async def test_hydrate_session_does_not_report_prompt_when_restore_fails(tmp_path: Path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    snapshot = SessionSnapshot(
        session_id=session.session_id,
        created_at=session.snapshot.created_at,
        last_activity=session.snapshot.last_activity,
        continuation=SessionContinuationSnapshot(
            agents={"foo": SessionAgentSnapshot(resolved_prompt="Stored foo prompt")},
        ),
    )
    _write_snapshot(session, snapshot)

    persisted_session = manager.load_session(session.session_id)
    assert persisted_session is not None

    runtime_foo = _FailingPromptAgent(name="foo", instruction="Runtime foo prompt")
    result = await SessionHydrator().hydrate_session(
        session=persisted_session,
        agents={"foo": cast("AgentProtocol", runtime_foo)},
        fallback_agent_name="foo",
    )

    assert result.restored_prompts == {}
    assert runtime_foo.instruction == "Runtime foo prompt"
    assert {warning.code for warning in result.warnings} == {"prompt-restore-failed"}


@pytest.mark.asyncio
async def test_hydrate_session_falls_back_to_latest_history_for_thin_snapshot(
    tmp_path: Path,
) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
        session_format=8,
    )
    session = manager.create_session()
    saved = _Agent(
        name="foo",
        instruction="Stored foo prompt",
        history=[_message("user", "thin hello"), _message("assistant", "thin done")],
    )
    await session.save_history(cast("AgentProtocol", saved))

    thin_snapshot = SessionSnapshot(
        session_id=session.session_id,
        created_at=session.snapshot.created_at,
        last_activity=session.snapshot.last_activity,
        continuation=SessionContinuationSnapshot(),
    )
    _write_snapshot(session, thin_snapshot)

    persisted_session = manager.load_session(session.session_id)
    assert persisted_session is not None

    runtime_foo = _Agent(name="foo", instruction="Changed foo prompt")
    result = await SessionHydrator().hydrate_session(
        session=persisted_session,
        agents={"foo": cast("AgentProtocol", runtime_foo)},
        fallback_agent_name="foo",
    )

    assert set(result.loaded_agents) == {"foo"}
    assert result.active_agent == "foo"
    assert _message_texts(runtime_foo) == ["thin hello", "thin done"]


@pytest.mark.asyncio
async def test_hydrate_session_restores_runtime_state_and_replaces_usage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
        session_format=8,
    )
    session = manager.create_session()
    saved = _Agent(
        name="foo",
        instruction="Stored foo prompt",
        history=[_message("user", "resume hello"), _message("assistant", "resume done")],
    )
    await session.save_history(cast("AgentProtocol", saved))
    history_path = session.latest_history_path("foo")
    assert history_path is not None

    snapshot = SessionSnapshot(
        session_id=session.session_id,
        created_at=session.snapshot.created_at,
        last_activity=session.snapshot.last_activity,
        continuation=SessionContinuationSnapshot(
            active_agent="foo",
            agents={
                "foo": SessionAgentSnapshot(
                    history_file=history_path.name,
                    resolved_prompt="Stored foo prompt",
                    model="sonnet-4",
                    model_spec="anthropic.sonnet-4?reasoning=high",
                    provider="anthropic",
                    request_settings=SessionRequestSettingsSnapshot(
                        max_tokens=2048,
                        temperature=0.3,
                        use_history=True,
                        max_iterations=7,
                    ),
                    attachment_refs=[
                        SessionAttachmentRef(ref="mcp_server:filesystem"),
                        SessionAttachmentRef(ref="mcp_server:broken"),
                        SessionAttachmentRef(ref="mcp_server:internal"),
                    ],
                )
            },
        ),
    )
    _write_snapshot(session, snapshot)

    persisted_session = manager.load_session(session.session_id)
    assert persisted_session is not None

    runtime_foo = _Agent(
        name="foo",
        instruction="Runtime foo prompt",
        attached_servers=["already-attached"],
    )
    from tests.support.mcp_lifecycle import inventory_with_failure

    inventory = inventory_with_failure(
        attached="already-attached", failed="internal", name="broken"
    )
    monkeypatch.setattr(runtime_foo, "mcp_server_inventory", lambda: inventory, raising=False)
    runtime_foo.usage_accumulator.turns.extend([_TurnRecord("stale-usage")])

    from fast_agent.mcp.prompts.prompt_load import load_prompt

    loaded_paths: list[Path] = []
    loader_threads: list[int] = []
    caller_thread = threading.get_ident()

    def _tracked_load_prompt(path: Path) -> list[PromptMessageExtended]:
        loaded_paths.append(path)
        loader_threads.append(threading.get_ident())
        return load_prompt(path)

    def _fake_rehydrate_usage(agent: _Agent, messages: list[PromptMessageExtended]):
        assert [message.all_text() for message in messages] == ["resume hello", "resume done"]
        assert agent.usage_accumulator.turns == []
        agent.usage_accumulator.turns.append(_TurnRecord("restored-usage"))
        return "usage restored"

    monkeypatch.setattr(
        "fast_agent.session.hydrator.load_prompt",
        _tracked_load_prompt,
    )
    monkeypatch.setattr(
        "fast_agent.session.hydrator.rehydrate_usage_from_history",
        _fake_rehydrate_usage,
    )

    result = await SessionHydrator().hydrate_session(
        session=persisted_session,
        agents={"foo": cast("AgentProtocol", runtime_foo)},
        fallback_agent_name="foo",
    )

    params = runtime_foo.config.default_request_params
    assert params is not None
    assert result.active_agent == "foo"
    assert result.usage_notices == ["usage restored"]
    assert runtime_foo.instruction == "Stored foo prompt"
    assert runtime_foo.config.model == "anthropic.sonnet-4?reasoning=high"
    assert runtime_foo.model_updates == ["anthropic.sonnet-4?reasoning=high"]
    assert params.max_tokens == 2048
    assert params.temperature == 0.3
    assert params.use_history is True
    assert params.max_iterations == 7
    assert params.system_prompt == "Stored foo prompt"
    assert runtime_foo.llm.default_request_params.system_prompt == "Stored foo prompt"
    assert runtime_foo.attached_servers == ["already-attached", "filesystem"]
    assert runtime_foo.usage_accumulator.turns == [_TurnRecord("restored-usage")]
    assert loaded_paths == [history_path]
    assert loader_threads[0] != caller_thread


@pytest.mark.asyncio
async def test_hydrate_session_rebinds_codex_without_current_copilot_limit(tmp_path: Path) -> None:
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    source = "copilot.gemini-4-carbon"
    target = "codexresponses.gpt-6.2-astra"
    snapshot = SessionSnapshot(
        session_id=session.session_id,
        created_at=session.snapshot.created_at,
        last_activity=session.snapshot.last_activity,
        continuation=SessionContinuationSnapshot(
            active_agent="foo",
            agents={
                "foo": SessionAgentSnapshot(
                    model_spec=target,
                    request_settings=SessionRequestSettingsSnapshot(max_iterations=7),
                )
            },
        ),
    )
    _write_snapshot(session, snapshot)
    persisted_session = manager.load_session(session.session_id)
    assert persisted_session is not None

    agent = LlmAgent(
        AgentConfig("foo", model=source, default_request_params=RequestParams(max_tokens=64_000))
    )
    await agent.attach_llm(
        ModelFactory.create_factory(source), request_params=RequestParams(max_iterations=99)
    )
    try:
        result = await SessionHydrator().hydrate_session(
            session=persisted_session, agents={"foo": agent}, fallback_agent_name="foo"
        )
        assert not any(warning.code == "model-restore-failed" for warning in result.warnings)
        assert agent.provider is Provider.CODEX_RESPONSES
        assert agent.llm is not None
        assert agent.llm.default_request_params.max_tokens is None
        assert agent.llm.default_request_params.max_iterations == 7
        await agent.set_model("passthrough")
        child = await agent.spawn_isolated_instance(model="playback", for_subagent=True)
        try:
            assert agent.llm is not None
            assert agent.llm.get_request_params().max_iterations == 7
            assert child.llm is not None
            assert child.llm.get_request_params().max_iterations == 7
        finally:
            await child.shutdown()
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_hydrate_session_discards_persisted_codex_max_tokens(tmp_path: Path) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    snapshot = SessionSnapshot(
        session_id=session.session_id,
        created_at=session.snapshot.created_at,
        last_activity=session.snapshot.last_activity,
        continuation=SessionContinuationSnapshot(
            active_agent="foo",
            agents={
                "foo": SessionAgentSnapshot(
                    request_settings=SessionRequestSettingsSnapshot(
                        max_tokens=32_768,
                        temperature=0.3,
                    )
                )
            },
        ),
    )
    _write_snapshot(session, snapshot)

    runtime_foo = _Agent(name="foo", instruction="Runtime prompt")
    runtime_foo.llm.provider = Provider.CODEX_RESPONSES
    persisted_session = manager.load_session(session.session_id)
    assert persisted_session is not None

    result = await SessionHydrator().hydrate_session(
        session=persisted_session,
        agents={"foo": cast("AgentProtocol", runtime_foo)},
        fallback_agent_name="foo",
    )

    params = runtime_foo.config.default_request_params
    assert params is not None
    assert params.max_tokens is None
    assert params.temperature == 0.3
    assert [warning.code for warning in result.warnings] == ["unsupported-max-tokens-discarded"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("runtime_config", "warning_codes", "expected_mode"),
    [
        (
            AgentConfig("foo"),
            [],
            AgentCapabilityMode.ORCHESTRATE,
        ),
        (
            AgentConfig("foo", subagents=False),
            ["capability-mode-restore-conflict"],
            AgentCapabilityMode.STANDARD,
        ),
    ],
)
async def test_hydrate_session_restores_capability_mode_or_warns_for_config_conflict(
    tmp_path: Path,
    runtime_config: AgentConfig,
    warning_codes: list[str],
    expected_mode: AgentCapabilityMode,
) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    snapshot = SessionSnapshot(
        session_id=session.session_id,
        created_at=session.snapshot.created_at,
        last_activity=session.snapshot.last_activity,
        continuation=SessionContinuationSnapshot(
            active_agent="foo",
            agents={
                "foo": SessionAgentSnapshot(
                    capability_mode=AgentCapabilityMode.ORCHESTRATE.value,
                )
            },
        ),
    )
    _write_snapshot(session, snapshot)
    persisted_session = manager.load_session(session.session_id)
    assert persisted_session is not None

    agent = ToolAgent(runtime_config)
    result = await SessionHydrator().hydrate_session(
        session=persisted_session,
        agents={"foo": cast("AgentProtocol", agent)},
        fallback_agent_name="foo",
    )

    assert resolve_agent_capability_mode(agent) is expected_mode
    assert [warning.code for warning in result.warnings] == warning_codes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("launch", "choice", "provider"),
    [
        ("astra", "persistent", Provider.CODEX_RESPONSES),
        ("persistent", "high", Provider.CODEX_RESPONSES),
        ("codexresponses.gpt-6.3-astra?reasoning=low", "max", Provider.CODEX_RESPONSES),
        ("responses.gpt-6.3-astra?reasoning=high", "persistent", Provider.RESPONSES),
        ("responses.gpt-6.3-astra?reasoning=persistent", "medium", Provider.RESPONSES),
        ("hf.moonshotai/Kimi-K2.6?instant=true", "on", Provider.HUGGINGFACE),
        ("kimi26instant", "on", Provider.HUGGINGFACE),
        ("anthropic.claude-sonnet-4-5", "16000", Provider.ANTHROPIC),
    ],
)
async def test_resume_uses_runtime_reasoning_not_launch_effort(
    tmp_path: Path, launch: str, choice: str, provider: Provider
) -> None:
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    source = LlmAgent(AgentConfig("worker"), context=Context())
    target = LlmAgent(AgentConfig("worker"), context=Context())
    try:
        sep = "&" if "?" in launch else "?"
        factory = ModelFactory.create_factory(f"{launch}{sep}transport=sse")
        llm = await source.attach_llm(factory)
        selected = parse_reasoning_setting(choice)
        assert selected is not None
        llm.set_reasoning_effort(selected)
        await session.save_history(source)
        manager.release_session(session.session_id)
        resumed = manager.load_session(session.session_id)
        assert resumed is not None
        await target.attach_llm(ModelFactory.create_factory("passthrough"))
        result = await SessionHydrator().hydrate_session(
            session=resumed, agents={"worker": target}, fallback_agent_name="worker"
        )
        assert not result.warnings
        assert target.llm is not None
        assert target.llm.provider is provider
        assert target.llm.reasoning_effort == selected
        assert target.llm.resolved_model.model_config.transport == "sse"
    finally:
        await source.shutdown()
        await target.shutdown()
        manager.release_session(session.session_id)


@pytest.mark.asyncio
async def test_hydrate_session_restores_supported_web_tool_states_via_model_spec(
    tmp_path: Path,
) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    source = LlmAgent(AgentConfig("foo"), context=Context())
    await source.attach_llm(
        ModelFactory.create_factory("anthropic.claude-opus-4-6?web_search=on&web_fetch=off")
    )
    await session.save_history(source)

    saved_snapshot = session.load_snapshot().continuation.agents["foo"]
    assert saved_snapshot.model_spec == ("anthropic.claude-opus-4-6?web_search=on&web_fetch=off")

    target = LlmAgent(AgentConfig("foo"), context=Context())
    await target.attach_llm(
        ModelFactory.create_factory("anthropic.claude-opus-4-6?web_search=off&web_fetch=on")
    )
    persisted_session = manager.load_session(session.session_id)
    assert persisted_session is not None

    result = await SessionHydrator().hydrate_session(
        session=persisted_session,
        agents={"foo": target},
        fallback_agent_name="foo",
    )

    assert result.warnings == []
    assert target.llm is not None
    assert target.llm.web_search_enabled is True
    assert target.llm.web_fetch_enabled is False


@pytest.mark.asyncio
async def test_hydrate_session_refresh_policy_skips_prompt_and_runtime_state(
    tmp_path: Path,
) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    saved = _Agent(
        name="foo",
        instruction="Stored foo prompt",
        history=[_message("user", "refresh hello"), _message("assistant", "refresh done")],
    )
    await session.save_history(cast("AgentProtocol", saved))
    persisted = session.load_snapshot().continuation.agents["foo"]
    assert persisted.journal or persisted.history_file

    snapshot = SessionSnapshot(
        session_id=session.session_id,
        created_at=session.snapshot.created_at,
        last_activity=session.snapshot.last_activity,
        continuation=SessionContinuationSnapshot(
            active_agent="foo",
            agents={
                "foo": SessionAgentSnapshot(
                    history_file=persisted.history_file,
                    journal=persisted.journal,
                    resolved_prompt="Stored foo prompt",
                    model="sonnet-4",
                    provider="anthropic",
                    request_settings=SessionRequestSettingsSnapshot(
                        max_tokens=1024,
                        temperature=0.1,
                        use_history=True,
                    ),
                    attachment_refs=[SessionAttachmentRef(ref="mcp_server:filesystem")],
                )
            },
        ),
    )
    _write_snapshot(session, snapshot)

    persisted_session = manager.load_session(session.session_id)
    assert persisted_session is not None

    runtime_foo = _Agent(
        name="foo",
        instruction="Updated card prompt",
        attached_servers=["existing-server"],
    )
    runtime_foo.config.model = "openai.gpt-5-mini"
    refresh_params = runtime_foo.config.default_request_params
    assert refresh_params is not None
    refresh_params.max_tokens = 512

    result = await SessionHydrator().hydrate_session(
        session=persisted_session,
        agents={"foo": cast("AgentProtocol", runtime_foo)},
        fallback_agent_name="foo",
        policy=SessionHydrationPolicy.for_refresh(),
    )

    assert result.active_agent == "foo"
    assert result.restored_prompts == {}
    assert runtime_foo.instruction == "Updated card prompt"
    assert runtime_foo.config.model == "openai.gpt-5-mini"
    refreshed_params = runtime_foo.config.default_request_params
    assert refreshed_params is not None
    assert refreshed_params.max_tokens == 512
    assert runtime_foo.attached_servers == ["existing-server"]
    assert _message_texts(runtime_foo) == ["refresh hello", "refresh done"]


@pytest.mark.asyncio
async def test_hydrate_session_restores_persisted_agent_tools(
    tmp_path: Path,
) -> None:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    saved_parent = _Agent(
        name="parent",
        instruction="Stored parent prompt",
        history=[_message("user", "delegate"), _message("assistant", "done")],
    )
    await session.save_history(cast("AgentProtocol", saved_parent))
    persisted = session.load_snapshot().continuation.agents["parent"]
    assert persisted.journal or persisted.history_file

    snapshot = SessionSnapshot(
        session_id=session.session_id,
        created_at=session.snapshot.created_at,
        last_activity=session.snapshot.last_activity,
        continuation=SessionContinuationSnapshot(
            active_agent="parent",
            agents={
                "parent": SessionAgentSnapshot(
                    history_file=persisted.history_file,
                    journal=persisted.journal,
                    resolved_prompt="Stored parent prompt",
                    attachment_refs=[SessionAttachmentRef(ref="agent_tool:child")],
                ),
                "child": SessionAgentSnapshot(resolved_prompt="Stored child prompt"),
            },
        ),
    )
    _write_snapshot(session, snapshot)

    persisted_session = manager.load_session(session.session_id)
    assert persisted_session is not None

    runtime_parent = _Agent(name="parent", instruction="Runtime parent prompt")
    runtime_child = _Agent(name="child", instruction="Runtime child prompt")

    result = await SessionHydrator().hydrate_session(
        session=persisted_session,
        agents={
            "parent": cast("AgentProtocol", runtime_parent),
            "child": cast("AgentProtocol", runtime_child),
        },
        fallback_agent_name="parent",
    )

    assert result.warnings == []
    assert runtime_parent.agent_backed_tools == {"agent__child": runtime_child}


@pytest.mark.asyncio
async def test_hydrate_session_restores_receipt_watermark(tmp_path: Path) -> None:
    from fast_agent.session import SessionAnalysisSnapshot
    from fast_agent.session.snapshot import session_receipt_watermark

    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    saved = _Agent(
        name="foo",
        instruction="Stored foo prompt",
        history=[_message("user", "hello"), _message("assistant", "done")],
    )
    await session.save_history(cast("AgentProtocol", saved))
    snapshot = session.load_snapshot_unlocked()
    snapshot.analysis = SessionAnalysisSnapshot(receipt_watermark={"child-a": 3, "child-b": 0})
    _write_snapshot(session, snapshot)
    persisted_session = manager.load_session(session.session_id)
    assert persisted_session is not None
    assert session_receipt_watermark(persisted_session) is None

    runtime = _Agent(name="foo", instruction="Runtime foo prompt")
    await SessionHydrator().hydrate_session(
        session=persisted_session,
        agents={"foo": cast("AgentProtocol", runtime)},
        fallback_agent_name="foo",
    )

    assert session_receipt_watermark(persisted_session) == {"child-a": 3, "child-b": 0}

    # The restored watermark survives the next save.
    await persisted_session.save_history(cast("AgentProtocol", runtime))
    assert persisted_session.load_snapshot_unlocked().analysis.receipt_watermark == {
        "child-a": 3,
        "child-b": 0,
    }
