from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import typer
from mcp import CallToolRequest
from mcp_types import CallToolRequestParams, ListToolsResult, TextContent
from pydantic import BaseModel

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.cli.constants import RESUME_LATEST_SENTINEL
from fast_agent.cli.runtime.agent_setup import (
    _apply_fast_args,
    _apply_shell_cwd_policy_preflight,
    _build_fan_out_result_paths,
    _build_result_file_with_suffix,
    _cli_attachment_token,
    _enable_atif_child_capture,
    _export_parallel_atif_trajectory,
    _export_requested_outputs,
    _export_result_histories,
    _find_last_assistant_text,
    _resume_session_if_requested,
    _run_cli_flow,
    _select_loaded_card_agent,
)
from fast_agent.cli.runtime.harness_startup import (
    initial_harness_session_id,
    resume_bootstrap_model,
    run_cli_flow,
    should_use_harness_startup,
)
from fast_agent.cli.runtime.one_shot import _structured_harness_call, structured_call
from fast_agent.cli.runtime.run_request import AgentRunRequest
from fast_agent.cli.runtime.runner import (
    _should_convert_keyboard_interrupt_to_task_cancel,
)
from fast_agent.cli.runtime.session_resume import resume_session_id
from fast_agent.config import Settings, ShellSettings
from fast_agent.core.exceptions import AgentConfigError, EnvironmentStartupError, PromptExitError
from fast_agent.core.harness_app import DefaultHarnessApp
from fast_agent.core.harness_persistence import FileHarnessSessionPersistence
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import load_messages
from fast_agent.session import ResumeSessionAgentsResult, SessionBusyError, SessionManager
from fast_agent.session.hydrator import SessionHydrationPolicy, SessionHydrationWarning
from fast_agent.session.snapshot import SessionSnapshot
from fast_agent.tools.environment_registry import UnknownEnvironmentError
from fast_agent.types import RequestParams
from fast_agent.types.llm_stop_reason import LlmStopReason


class _DummyAgent:
    def __init__(self, name: str) -> None:
        self.name = name
        self.message_history: list[object] = []
        self.llm = None
        self.instruction = "instruction"

    async def list_tools(self) -> ListToolsResult:
        return ListToolsResult(tools=[])


class _NonPersistentMessageAgent(_DummyAgent):
    def __init__(
        self,
        name: str,
        reply_text: str,
        *,
        stop_reason: LlmStopReason | None = None,
    ) -> None:
        super().__init__(name)
        self.reply_text = reply_text
        self.stop_reason = stop_reason
        self.generated_messages: list[object] = []

    async def generate(self, messages: object) -> PromptMessageExtended:
        self.generated_messages.append(messages)
        return PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text=self.reply_text)],
            stop_reason=self.stop_reason,
        )


class _StructuredMessageAgent(_DummyAgent):
    def __init__(self, name: str, payload: object | None, reply_text: str) -> None:
        super().__init__(name)
        self.payload = payload
        self.reply_text = reply_text
        self.generated_messages: list[object] = []
        self.schemas: list[dict[str, Any]] = []

    async def structured_schema(
        self,
        messages: object,
        schema: dict[str, Any],
    ) -> tuple[object | None, PromptMessageExtended]:
        self.generated_messages.append(messages)
        self.schemas.append(schema)
        return self.payload, PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text=self.reply_text)],
        )


class _Answer(BaseModel):
    answer: str


class _RequestParamsRecorder:
    request_params: Any = None

    async def structured(
        self, messages: Any, model: Any, request_params: Any = None, *, agent_name: Any = None
    ) -> tuple[Any, None]:
        self.request_params = request_params
        return None, None

    structured_schema = structured


class _FailingMessageAgent(_DummyAgent):
    def __init__(self, name: str, error: BaseException | None = None) -> None:
        super().__init__(name)
        self.error = error or RuntimeError("provider unavailable")

    async def generate(self, messages: object) -> PromptMessageExtended:
        del messages
        raise self.error


class _DummyAgentApp:
    def __init__(
        self,
        agent_names: list[str],
        *,
        default_agent: str | None = None,
        interactive_outcomes: list[BaseException | None] | None = None,
    ) -> None:
        self._agents = {name: _DummyAgent(name) for name in agent_names}
        self._default_agent = default_agent or agent_names[0]
        self._session_restore_result = None
        self._interactive_outcomes = list(interactive_outcomes or [])
        self.interactive_calls = 0

    def _agent(self, agent_name: str | None):
        if agent_name is None:
            return self._agents[self._default_agent]
        return self._agents[agent_name]

    def get_agent(self, agent_name: str):
        return self._agents.get(agent_name)

    def resolve_target_agent_name(self, agent_name: str | None = None) -> str | None:
        return self._default_agent if agent_name is None else agent_name

    def resolve_agent(self, agent_name: str | None = None):
        return self._agent(self.resolve_target_agent_name(agent_name))

    def registered_agents(self):
        return self._agents

    def latest_session_restore_result(self):
        return self._session_restore_result

    async def interactive(
        self,
        agent_name: str | None = None,
        session_manager: object | None = None,
        harness_session: object | None = None,
        **_options: object,
    ) -> None:
        del agent_name, session_manager, harness_session
        self.interactive_calls += 1
        if self._interactive_outcomes:
            outcome = self._interactive_outcomes.pop(0)
            if outcome is not None:
                raise outcome

    async def send(self, message: str, agent_name: str | None = None) -> str:
        del agent_name
        return message


class _AsyncContext:
    def __init__(self, value: object, *, error: Exception | None = None) -> None:
        self.value = value
        self.error = error

    async def __aenter__(self) -> object:
        if self.error is not None:
            raise self.error
        return self.value

    async def __aexit__(self, *args: object) -> None:
        del args


class _RecordingFlow:
    def __init__(self, on_call: Any = None) -> None:
        self.calls: list[tuple[object, object | None, object | None]] = []
        self._on_call = on_call

    async def __call__(
        self,
        agent_app: object,
        request: AgentRunRequest,
        *,
        session_manager: object | None = None,
        harness_session: object | None = None,
    ) -> None:
        del request
        self.calls.append((agent_app, session_manager, harness_session))
        if self._on_call is not None:
            self._on_call()


async def _noop_flow(
    agent_app: object,
    request: AgentRunRequest,
    *,
    session_manager: object | None = None,
    harness_session: object | None = None,
) -> None:
    del agent_app, request, session_manager, harness_session


class _DummyHarness:
    def __init__(self, agent_app: _DummyAgentApp, session_manager: object) -> None:
        self.agent_app = agent_app
        self.session_manager = session_manager
        self.generated_messages: list[tuple[object, str | None]] = []
        self.opened_sessions: list[tuple[str | None, str | None]] = []

    async def session(self, session_id: str | None = None, *, agent_name: str | None = None):
        self.opened_sessions.append((session_id, agent_name))
        return self

    def app(self):
        return DefaultHarnessApp(cast("Any", self))

    async def generate(
        self,
        messages: object,
        *,
        agent_name: str | None = None,
        request_params: object | None = None,
    ) -> PromptMessageExtended:
        del request_params
        self.generated_messages.append((messages, agent_name))
        return await self.agent_app._agent(agent_name).generate(messages)

    async def structured_schema(
        self,
        messages: object,
        schema: dict[str, Any],
        *,
        agent_name: str | None = None,
        request_params: object | None = None,
    ) -> tuple[object | None, PromptMessageExtended]:
        del request_params
        self.generated_messages.append((messages, agent_name))
        return await self.agent_app._agent(agent_name).structured_schema(messages, schema)


class _DummyFastRuntime:
    def __init__(
        self, *, harness_error: Exception | None = None, resumed: str | None = None
    ) -> None:
        self.direct_app = _DummyAgentApp(["agent"])
        self.harness_app = _DummyAgentApp(["agent"])
        if resumed:
            self.harness_app._session_restore_result = ResumeSessionAgentsResult(
                session=cast("Any", _fake_session(resumed)),
                loaded={"agent": Path("session.json")},
                missing_agents=[],
            )
        self.session_manager = object()
        self.harness_session = _DummyHarness(self.harness_app, self.session_manager)
        self.args = SimpleNamespace()
        self.run_calls = 0
        self.harness_calls = 0
        self.run_environments: list[str | None] = []
        self.harness_environments: list[str | None] = []
        self.harness_error = harness_error
        self.hydration_policy: SessionHydrationPolicy | None = None
        self.handled_errors: list[Exception] = []

    def run(self, *, environment: str | None = None) -> _AsyncContext:
        self.run_calls += 1
        self.run_environments.append(environment)
        return _AsyncContext(self.direct_app)

    def harness(
        self,
        *,
        environment: str | None = None,
        hydration_policy: SessionHydrationPolicy | None = None,
    ) -> _AsyncContext:
        self.hydration_policy = hydration_policy
        self.harness_calls += 1
        self.harness_environments.append(environment)
        return _AsyncContext(self.harness_session, error=self.harness_error)

    def _handle_error(self, exc: Exception, error_type: str | None = None) -> None:
        del error_type
        self.handled_errors.append(exc)


def _fake_session(session_id: str) -> SimpleNamespace:
    ts = datetime(2026, 2, 26, 12, 0, 0, tzinfo=timezone.utc)
    return SimpleNamespace(
        session_id=session_id,
        snapshot=SessionSnapshot(session_id=session_id, created_at=ts, last_activity=ts),
    )


def _make_request(
    *,
    result_file: str | None,
    target_agent_name: str | None = None,
    message: str | None = "hello",
    prompt_file: str | None = None,
    attachments: list[str] | None = None,
    json_schema: str | None = None,
    environment: str | None = None,
    trajectory_output: Path | None = None,
) -> AgentRunRequest:
    return AgentRunRequest(
        name="test",
        instruction="instruction",
        config_path=None,
        server_list=None,
        agent_cards=None,
        card_tools=None,
        model=None,
        message=message,
        prompt_file=prompt_file,
        json_schema=json_schema,
        result_file=result_file,
        resume=None,
        startup_mcp_servers=None,
        mcp_startup_notices=(),
        agent_name="agent",
        target_agent_name=target_agent_name,
        skills_directory=None,
        home=None,
        no_home=False,
        shell_runtime=False,
        no_shell=False,
        mode="interactive",
        transport="http",
        host="127.0.0.1",
        port=8000,
        tool_description=None,
        tool_name_template=None,
        instance_scope="shared",
        permissions_enabled=True,
        reload=False,
        watch=False,
        attachments=attachments,
        environment=environment,
        trajectory_output=trajectory_output,
    )


def test_build_result_file_with_suffix_without_extension() -> None:
    assert _build_result_file_with_suffix(Path("foo"), "haiku35") == Path("foo-haiku35")


def test_trajectory_output_enables_stateless_child_capture(tmp_path: Path) -> None:
    child = ToolAgent(AgentConfig("child", use_history=False))
    app = _DummyAgentApp(["agent"])
    app._agents["child"] = cast("Any", child)
    request = _make_request(
        result_file=None,
        trajectory_output=tmp_path / "trajectory.json",
    )

    _enable_atif_child_capture(app, request)

    assert child.config.save_trajectory is True
    assert child.subagent_trajectory_capture_enabled


def test_select_loaded_card_agent_targets_single_runnable_card() -> None:
    request = _make_request(result_file=None, message=None)
    fast = SimpleNamespace(agents={"news": {"tool_only": False}})

    selected = _select_loaded_card_agent(fast, request, ["news"])

    assert selected == "news"
    assert request.target_agent_name == "news"


def test_select_loaded_card_agent_leaves_ambiguous_cards_unselected() -> None:
    request = _make_request(result_file=None, message=None)
    fast = SimpleNamespace(
        agents={
            "news": {"tool_only": False},
            "summary": {"tool_only": False},
        }
    )

    selected = _select_loaded_card_agent(fast, request, ["news", "summary"])

    assert selected is None
    assert request.target_agent_name is None


def test_should_convert_keyboard_interrupt_to_task_cancel_only_for_interactive_repl() -> None:
    interactive_request = _make_request(result_file=None, message=None)
    assert _should_convert_keyboard_interrupt_to_task_cancel(interactive_request) is True

    one_shot_request = _make_request(result_file=None, message="hello")
    assert _should_convert_keyboard_interrupt_to_task_cancel(one_shot_request) is False

    prompt_file_request = _make_request(
        result_file=None,
        message=None,
        prompt_file="prompt.txt",
    )
    assert _should_convert_keyboard_interrupt_to_task_cancel(prompt_file_request) is False


def test_apply_fast_args_threads_resume_into_runtime_settings() -> None:
    request = _make_request(result_file=None)
    request.resume = "session-123"
    fast = SimpleNamespace(args=SimpleNamespace())

    _apply_fast_args(fast, request)

    assert fast.args.resume_requested is True
    assert fast.args.resume_session_id == "session-123"


def test_apply_fast_args_rejects_no_home_resume_before_enabling_restore() -> None:
    request = _make_request(result_file=None)
    request.no_home = True
    request.resume = "session-123"
    fast = SimpleNamespace(args=SimpleNamespace())

    with pytest.raises(typer.Exit):
        _apply_fast_args(fast, request)

    assert "resume_requested" not in vars(fast.args)


def _seed_resume_session(home: Path, session_id: str) -> None:
    manager = SessionManager(home_override=home)
    session = manager.create_session_with_id(session_id, metadata={"title": "Resume me"})

    def set_acp_id(snapshot: SessionSnapshot) -> None:
        snapshot.continuation.lineage.acp_session_id = "acp:abc"

    session.patch_snapshot(set_acp_id)
    manager.close()


@pytest.fixture
def resume_home(tmp_path: Path) -> Path:
    _seed_resume_session(tmp_path, "2607032031-AiS7lt")
    return tmp_path


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "execution_mode"),
    [
        pytest.param({}, None, id="local-repl"),
        pytest.param({"resume": "2607032031-AiS7lt"}, None, id="resumed-local-repl"),
        pytest.param({"message": "hello"}, "one_shot_message", id="one-shot-message"),
        pytest.param(
            {"prompt_file": "prompt.json"}, "one_shot_prompt_file", id="one-shot-prompt-file"
        ),
    ],
)
async def test_run_cli_flow_uses_harness_for_supported_modes(
    overrides: dict[str, object],
    execution_mode: str | None,
    resume_home: Path,
) -> None:
    request = _make_request(result_file=None, message=None)
    request.home = resume_home
    for field, value in overrides.items():
        setattr(request, field, value)
    if execution_mode is not None:
        request.execution_mode = cast("Any", execution_mode)
    fast = _DummyFastRuntime(resumed=request.resume)
    flow = _RecordingFlow()

    assert should_use_harness_startup(request)
    await run_cli_flow(cast("Any", fast), request, flow=flow)

    assert fast.harness_calls == 1
    assert fast.harness_environments == [None]
    assert fast.run_calls == 0
    assert flow.calls == [(fast.harness_app, fast.session_manager, fast.harness_session)]


@pytest.mark.asyncio
async def test_run_cli_flow_harness_resume_disables_core_double_restore(resume_home: Path) -> None:
    request = _make_request(result_file=None, message=None)
    request.home = resume_home
    request.resume = "2607032031-AiS7lt"
    fast = _DummyFastRuntime(resumed=request.resume)
    fast.args.resume_requested = True

    def _assert_restore_disabled() -> None:
        assert fast.args.resume_requested is False

    await run_cli_flow(cast("Any", fast), request, flow=_RecordingFlow(_assert_restore_disabled))

    assert fast.args.resume_requested is True


@pytest.mark.asyncio
async def test_run_cli_flow_harness_resume_does_not_duplicate_hydrated_history(
    monkeypatch: pytest.MonkeyPatch,
    resume_home: Path,
) -> None:
    request = _make_request(result_file=None, message=None)
    request.home = resume_home
    request.resume = "2607032031-AiS7lt"
    fast = _DummyFastRuntime()
    agent = fast.harness_app._agent("agent")
    agent.message_history = [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="welcome back")],
        )
    ]
    session = _fake_session("2607032031-AiS7lt")
    fast.harness_app._session_restore_result = ResumeSessionAgentsResult(
        session=cast("Any", session),
        loaded={"agent": Path("history_agent.json")},
        missing_agents=[],
    )

    markdown_notices: list[tuple[str, dict[str, str | None]]] = []

    monkeypatch.setattr("fast_agent.ui.startup_notices.queue_startup_notice", lambda *_args: None)
    monkeypatch.setattr(
        "fast_agent.ui.startup_notices.queue_startup_markdown_notice",
        lambda text, **kwargs: markdown_notices.append((text, kwargs)),
    )

    await run_cli_flow(cast("Any", fast), request, flow=_noop_flow)

    assert not markdown_notices


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("no_home", "expected_calls", "expected_run_calls"),
    [
        pytest.param(False, ["prepare:1:0", "flow"], 0, id="after-harness-startup"),
        pytest.param(True, ["prepare:0:0", "flow"], 1, id="before-direct-startup"),
    ],
)
async def test_run_cli_flow_prepare_ordering(
    no_home: bool,
    expected_calls: list[str],
    expected_run_calls: int,
) -> None:
    request = _make_request(result_file=None, message=None)
    request.no_home = no_home
    fast = _DummyFastRuntime()
    calls: list[str] = []

    def prepare() -> None:
        calls.append(f"prepare:{fast.harness_calls}:{fast.run_calls}")

    await run_cli_flow(
        cast("Any", fast),
        request,
        flow=_RecordingFlow(lambda: calls.append("flow")),
        prepare=prepare,
    )

    assert calls == expected_calls
    assert fast.run_calls == expected_run_calls


@pytest.mark.asyncio
async def test_run_cli_flow_passes_environment_to_harness_startup() -> None:
    request = _make_request(result_file=None, message=None, environment="ubuntu")
    fast = _DummyFastRuntime()

    await run_cli_flow(cast("Any", fast), request, flow=_noop_flow)

    assert fast.harness_environments == ["ubuntu"]


@pytest.mark.asyncio
async def test_run_cli_flow_uses_direct_run_for_no_home() -> None:
    request = _make_request(result_file=None, message=None)
    request.no_home = True
    fast = _DummyFastRuntime()
    flow = _RecordingFlow()

    assert not should_use_harness_startup(request)
    await run_cli_flow(cast("Any", fast), request, flow=flow)

    assert fast.harness_calls == 0
    assert fast.run_calls == 1
    assert fast.run_environments == [None]
    assert flow.calls == [(fast.direct_app, None, None)]


@pytest.mark.parametrize("resume", ["2607032031-AiS7lt", "AiS7lt", "1", "acp:abc"])
def test_initial_harness_session_id_uses_explicit_resume_session(
    resume_home: Path, resume: str
) -> None:
    request = _make_request(result_file=None, message=None)
    request.home = resume_home
    request.resume = resume

    assert initial_harness_session_id(request) == "2607032031-AiS7lt"


@pytest.mark.asyncio
async def test_missing_explicit_resume_never_opens_a_new_harness_session(tmp_path: Path) -> None:
    request = _make_request(result_file=None, message=None)
    request.home = tmp_path
    request.resume = "gone"
    fast = _DummyFastRuntime()

    with pytest.raises(SystemExit) as error:
        await run_cli_flow(cast("Any", fast), request, flow=_noop_flow)

    assert error.value.code == 1
    assert fast.harness_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["deleted", "replaced", "workspace"])
async def test_journal_resume_is_load_only_after_harness_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    monkeypatch.chdir(tmp_path)
    session_id = "selected"
    _seed_resume_session(tmp_path, session_id)
    request = _make_request(result_file=None)
    request.home = tmp_path
    request.resume = session_id
    if change == "replaced":
        request.resume_model_override = "passthrough"
    await resume_bootstrap_model(request)

    manager = SessionManager(home_override=tmp_path)
    fast = _DummyFastRuntime()
    context = SimpleNamespace(session_manager=None)
    instance = SimpleNamespace(agents={"agent": SimpleNamespace(context=context)})
    manifest = manager.base_dir / session_id / "session.json"
    before: bytes | None = None

    def invalidate_selection() -> None:
        nonlocal before
        if change == "workspace":
            before = manifest.read_bytes()
            other = tmp_path / "other"
            other.mkdir()
            monkeypatch.chdir(other)
            return
        assert manager.delete_session(session_id)
        if change == "replaced":
            _seed_resume_session(tmp_path, session_id)
            before = manifest.read_bytes()

    async def open_selected(session_id: str, *, agent_name: str | None) -> None:
        persistence = FileHarnessSessionPersistence(
            tmp_path, hydration_policy=fast.hydration_policy
        )
        await persistence.create_or_load(session_id, cast("Any", instance), agent_name)
        pytest.fail("A pinned resume must not create or hydrate another session")

    monkeypatch.setattr(fast.harness_session, "session", open_selected)
    try:
        with pytest.raises(SystemExit) as error:
            await run_cli_flow(
                cast("Any", fast), request, flow=_noop_flow, prepare=invalidate_selection
            )
        assert error.value.code == 1
        assert isinstance(fast.handled_errors[0], AgentConfigError)
        reason = "another workspace" if change == "workspace" else "removed or replaced"
        assert reason in str(fast.handled_errors[0])
        assert context.session_manager is None
        assert not manager.owned_elsewhere(session_id)
        if before is not None:
            assert manifest.read_bytes() == before
        else:
            assert not manifest.parent.exists()
    finally:
        manager.close()


def test_initial_harness_session_id_preserves_concurrent_empty_session(tmp_path: Path) -> None:
    manager = SessionManager(home_override=tmp_path)
    concurrent = manager.create_session_with_id("2607032031-Empty1")
    request = _make_request(result_file=None, message=None)
    request.home = tmp_path

    session_id = initial_harness_session_id(request)

    assert session_id != concurrent.session_id
    assert concurrent.directory.exists()
    assert not (manager.base_dir / session_id).exists()
    manager.close()


async def _save_preview_session(home: Path, session_id: str) -> None:
    agent = ToolAgent(AgentConfig("agent"))
    manager = SessionManager(home_override=home)
    try:
        session = manager.create_session_with_id(session_id)
        agent.load_message_history([Prompt.assistant("previous answer")])
        await session.save_history(agent, checkpoint=True)
    finally:
        manager.close()
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [RESUME_LATEST_SENTINEL, "latest"])
async def test_initial_harness_session_id_uses_latest_resume_alias(
    tmp_path: Path, resume: str
) -> None:
    await _save_preview_session(tmp_path, "previous")
    request = _make_request(result_file=None, message=None)
    request.home = tmp_path
    request.resume = resume

    assert initial_harness_session_id(request) == "previous"


@pytest.mark.asyncio
async def test_initial_harness_session_id_skips_latest_without_assistant_preview(
    tmp_path: Path,
) -> None:
    await _save_preview_session(tmp_path, "previous")
    agent = ToolAgent(AgentConfig("agent"))
    manager = SessionManager(home_override=tmp_path)
    try:
        newer = manager.create_session_with_id("newer")
        agent.load_message_history([Prompt.user("not answered yet")])
        await newer.save_history(agent, checkpoint=True)
    finally:
        manager.close()
        await agent.shutdown()

    request = _make_request(result_file=None, message=None)
    request.home = tmp_path
    request.resume = RESUME_LATEST_SENTINEL

    assert initial_harness_session_id(request) == "previous"


@pytest.mark.parametrize("resume", [RESUME_LATEST_SENTINEL, "latest", ""])
def test_resume_session_id_treats_latest_aliases_as_unspecified(resume: str) -> None:
    request = _make_request(result_file=None, message=None)
    request.resume = resume

    assert resume_session_id(request) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "request_kwargs", "resume", "expected_code", "expect_handled", "error_substr"),
    [
        pytest.param(
            AgentConfigError("bad agent"), {}, None, 1, True, None, id="agent-config-error"
        ),
        pytest.param(
            SessionBusyError("busy-session", None),
            {},
            "busy-session",
            1,
            True,
            "fast-agent session fork busy-session",
            id="busy-resume",
        ),
        pytest.param(
            PromptExitError("exit"), {}, None, 0, False, None, id="prompt-exit-clean-success"
        ),
        pytest.param(
            UnknownEnvironmentError("missing", ["local"]),
            {"environment": "missing"},
            None,
            1,
            True,
            None,
            id="unknown-environment",
        ),
        pytest.param(
            EnvironmentStartupError(
                "Could not start docker shell environment.",
                "Container CLI not found: docker.",
            ),
            {"environment": "ubuntu"},
            None,
            1,
            True,
            None,
            id="environment-startup-error",
        ),
    ],
)
async def test_run_cli_flow_handles_harness_startup_errors(
    error: Exception,
    request_kwargs: dict[str, Any],
    resume: str | None,
    expected_code: int,
    expect_handled: bool,
    error_substr: str | None,
    tmp_path: Path,
) -> None:
    request = _make_request(result_file=None, message=None, **request_kwargs)
    request.home = tmp_path
    if resume is not None:
        _seed_resume_session(tmp_path, resume)
        request.resume = resume
    fast = _DummyFastRuntime(harness_error=error)

    with pytest.raises(SystemExit) as exc_info:
        await run_cli_flow(cast("Any", fast), request, flow=_noop_flow)

    assert exc_info.value.code == expected_code
    assert fast.handled_errors == ([error] if expect_handled else [])
    if error_substr is not None:
        assert error_substr in str(error)


def test_build_fan_out_result_paths_disambiguates_collisions() -> None:
    exports = _build_fan_out_result_paths(
        "foo.json",
        ["alpha/beta", "alpha beta", "alpha\\beta"],
    )
    assert [path.name for _, path in exports] == [
        "foo-alpha_beta.json",
        "foo-alpha_beta-2.json",
        "foo-alpha_beta-3.json",
    ]


def _tool_call(name: str) -> CallToolRequest:
    return CallToolRequest(
        method="tools/call",
        params=CallToolRequestParams(name=name, arguments={}),
    )


@pytest.mark.parametrize(
    ("history", "expected"),
    [
        pytest.param(
            [
                PromptMessageExtended(
                    role="user", content=[TextContent(type="text", text="hello")]
                ),
                PromptMessageExtended(
                    role="assistant", content=[TextContent(type="text", text="first")]
                ),
                PromptMessageExtended(
                    role="user", content=[TextContent(type="text", text="again")]
                ),
                PromptMessageExtended(
                    role="assistant", content=[TextContent(type="text", text="second")]
                ),
            ],
            "second",
            id="prefers-latest-assistant-message",
        ),
        pytest.param(
            [PromptMessageExtended(role="user", content=[TextContent(type="text", text="hello")])],
            None,
            id="none-without-assistant-messages",
        ),
        pytest.param(
            [
                PromptMessageExtended(
                    role="user", content=[TextContent(type="text", text="hello")]
                ),
                PromptMessageExtended(
                    role="assistant",
                    tool_calls={"call-1": _tool_call("read_text_file")},
                    stop_reason=LlmStopReason.TOOL_USE,
                ),
            ],
            "Pending tool call: read_text_file",
            id="falls-back-to-pending-tool-summary",
        ),
        pytest.param(
            [
                PromptMessageExtended(
                    role="assistant",
                    tool_calls={"call-1": _tool_call(""), "call-2": _tool_call("")},
                    stop_reason=LlmStopReason.TOOL_USE,
                )
            ],
            "Pending 2 tool calls",
            id="counts-unnamed-pending-tools",
        ),
        pytest.param(
            [
                PromptMessageExtended(
                    role="assistant",
                    content=[TextContent(type="text", text="partial answer")],
                    tool_calls={"call-1": _tool_call("read_text_file")},
                    stop_reason=LlmStopReason.TOOL_USE,
                )
            ],
            "partial answer",
            id="prefers-text-over-pending-tool-summary",
        ),
    ],
)
def test_find_last_assistant_text(
    history: list[PromptMessageExtended], expected: str | None
) -> None:
    assert _find_last_assistant_text(history) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("live", [True, False])
async def test_windows_ptc_banner_follows_selected_agent(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], enabled: bool, live: bool
) -> None:
    from fast_agent.cli.runtime import agent_setup

    app = _DummyAgentApp(["default", "selected"])
    monkeypatch.setattr(app.resolve_agent(), "ptc_enabled", not enabled, raising=False)
    monkeypatch.setattr(app.resolve_agent("selected"), "ptc_enabled", enabled, raising=False)
    monkeypatch.setattr(agent_setup, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(agent_setup, "cli_runtime_quiet", lambda request: not live)
    warnings: list[str] = []
    monkeypatch.setattr("fast_agent.ui.startup_notices.queue_startup_warning", warnings.append)
    request = _make_request(result_file=None, target_agent_name="selected", message=None)
    with pytest.raises(PromptExitError):
        await _run_cli_flow(app, request)
    captured = capsys.readouterr()
    assert not captured.out
    assert len(warnings) == int(enabled and live)
    assert bool(captured.err) == (enabled and not live)
    if enabled:
        text = warnings[0] if live else captured.err
        assert "experimental on Windows" in text and text.count("--no-ptc") == 1


@pytest.mark.asyncio
async def test_run_cli_flow_exports_transient_turn_when_history_disabled(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent = _NonPersistentMessageAgent("agent", "done")
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent
    output = tmp_path / "out.json"

    await _run_cli_flow(app, _make_request(result_file=str(output), message="hello"))

    assert agent.message_history == []
    exported = load_messages(str(output))
    assert [message.role for message in exported] == ["user", "assistant"]
    assert exported[0].first_text() == "hello"
    assert exported[1].last_text() == "done"
    captured = capsys.readouterr()
    assert captured.out.strip() == "done"


@pytest.mark.asyncio
async def test_run_cli_flow_writes_direct_atif_trajectory_when_history_disabled(
    tmp_path: Path,
) -> None:
    agent = _NonPersistentMessageAgent("agent", "done")
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent
    output = tmp_path / "trajectory.json"

    await _run_cli_flow(
        app,
        _make_request(
            result_file=None,
            message="hello",
            trajectory_output=output,
        ),
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "ATIF-v1.8"
    assert payload["agent"]["extra"]["target_agent"] == "agent"
    assert [step["source"] for step in payload["steps"]] == ["system", "user", "agent"]
    assert payload["steps"][2]["message"] == "done"
    assert payload["final_metrics"]["total_steps"] == 3


@pytest.mark.asyncio
async def test_run_cli_flow_writes_atif_input_when_one_shot_raises(tmp_path: Path) -> None:
    agent = _FailingMessageAgent("agent")
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent
    output = tmp_path / "trajectory.json"

    with pytest.raises(RuntimeError, match="provider unavailable"):
        await _run_cli_flow(
            app,
            _make_request(
                result_file=None,
                message="hello",
                trajectory_output=output,
            ),
        )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["steps"] == [
        {"step_id": 1, "source": "system", "message": "instruction"},
        {"step_id": 2, "source": "user", "message": "hello"},
    ]
    assert payload["extra"]["termination"] == {
        "status": "error",
        "error_type": "RuntimeError",
        "message": "provider unavailable",
    }


@pytest.mark.asyncio
async def test_run_cli_flow_writes_atif_when_result_export_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _NonPersistentMessageAgent("agent", "done")
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent
    result_output = tmp_path / "result.json"
    trajectory_output = tmp_path / "trajectory.json"

    async def fail_result_export(*args: object, **kwargs: object) -> None:
        raise typer.Exit(1)

    monkeypatch.setattr(
        "fast_agent.cli.runtime.agent_setup._export_result_histories",
        fail_result_export,
    )

    with pytest.raises(typer.Exit):
        await _run_cli_flow(
            app,
            _make_request(
                result_file=str(result_output),
                message="hello",
                trajectory_output=trajectory_output,
            ),
        )

    payload = json.loads(trajectory_output.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "ATIF-v1.8"
    assert payload["steps"][2]["message"] == "done"


@pytest.mark.asyncio
async def test_run_cli_flow_writes_result_when_atif_export_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _NonPersistentMessageAgent("agent", "done")
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent
    result_output = tmp_path / "result.json"

    async def fail_atif_export(*args: object, **kwargs: object) -> None:
        raise RuntimeError("atif export failed")

    monkeypatch.setattr(
        "fast_agent.cli.runtime.agent_setup._export_live_atif_trajectory",
        fail_atif_export,
    )

    with pytest.raises(RuntimeError, match="atif export failed"):
        await _run_cli_flow(
            app,
            _make_request(
                result_file=str(result_output),
                message="hello",
                trajectory_output=tmp_path / "trajectory.json",
            ),
        )

    exported = load_messages(str(result_output))
    assert [message.role for message in exported] == ["user", "assistant"]
    assert exported[1].last_text() == "done"


@pytest.mark.asyncio
async def test_requested_output_cancellation_stops_remaining_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    atif_attempted = False

    async def cancel_result_export(*args: object, **kwargs: object) -> None:
        raise asyncio.CancelledError

    async def record_atif_export(*args: object, **kwargs: object) -> None:
        nonlocal atif_attempted
        atif_attempted = True

    monkeypatch.setattr(
        "fast_agent.cli.runtime.agent_setup._export_result_histories",
        cancel_result_export,
    )
    monkeypatch.setattr(
        "fast_agent.cli.runtime.agent_setup._export_live_atif_trajectory",
        record_atif_export,
    )

    with pytest.raises(asyncio.CancelledError):
        await _export_requested_outputs(
            SimpleNamespace(),
            _make_request(result_file=None),
            transient_messages_by_agent=None,
            session_manager=None,
            harness_session=None,
        )

    assert not atif_attempted


@pytest.mark.asyncio
async def test_failed_run_preserves_primary_error_when_atif_export_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _FailingMessageAgent("agent")
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent

    async def fail_atif_export(*args: object, **kwargs: object) -> None:
        raise OSError("write failed")

    monkeypatch.setattr(
        "fast_agent.cli.runtime.agent_setup._export_failed_one_shot_atif",
        fail_atif_export,
    )

    with pytest.raises(RuntimeError, match="provider unavailable"):
        await _run_cli_flow(
            app,
            _make_request(
                result_file=None,
                message="hello",
                trajectory_output=tmp_path / "trajectory.json",
            ),
        )


@pytest.mark.asyncio
async def test_run_cli_flow_writes_partial_atif_when_cancelled(tmp_path: Path) -> None:
    agent = _FailingMessageAgent("agent", asyncio.CancelledError())
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent
    output = tmp_path / "trajectory.json"

    with pytest.raises(asyncio.CancelledError):
        await _run_cli_flow(
            app,
            _make_request(
                result_file=None,
                message="hello",
                trajectory_output=output,
            ),
        )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["steps"][1]["message"] == "hello"
    assert payload["extra"]["termination"]["status"] == "cancelled"


@pytest.mark.asyncio
async def test_parallel_atif_export_embeds_each_model_branch(tmp_path: Path) -> None:
    app = _DummyAgentApp(["model-a", "model-b"])
    output = tmp_path / "trajectory.json"
    request = _make_request(result_file=None, trajectory_output=output)
    messages = {
        name: [
            PromptMessageExtended(role="user", content=[TextContent(type="text", text="compare")]),
            PromptMessageExtended(
                role="assistant", content=[TextContent(type="text", text=f"from {name}")]
            ),
        ]
        for name in ("model-a", "model-b")
    }

    await _export_parallel_atif_trajectory(
        app,
        request,
        ["model-a", "model-b"],
        transient_messages_by_agent=messages,
        session_manager=None,
        harness_session=None,
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["steps"][1]["llm_call_count"] == 0
    assert len(payload["steps"][1]["observation"]["results"]) == 2
    assert [
        child["agent"]["extra"]["target_agent"] for child in payload["subagent_trajectories"]
    ] == [
        "model-a",
        "model-b",
    ]


@pytest.mark.asyncio
async def test_run_cli_flow_exits_nonzero_after_exporting_one_shot_error(
    tmp_path: Path,
) -> None:
    agent = _NonPersistentMessageAgent(
        "agent",
        "provider failed",
        stop_reason=LlmStopReason.ERROR,
    )
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent
    output = tmp_path / "out.json"

    with pytest.raises(typer.Exit) as exc_info:
        await _run_cli_flow(
            app,
            _make_request(result_file=str(output), message="hello"),
        )

    assert exc_info.value.exit_code == 1
    exported = load_messages(str(output))
    assert exported[-1].stop_reason == LlmStopReason.ERROR
    assert exported[-1].last_text() == "provider failed"


@pytest.mark.asyncio
async def test_run_cli_flow_one_shot_uses_harness_session_when_available(
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent = _NonPersistentMessageAgent("agent", "done")
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent
    harness_session = _DummyHarness(app, object())

    await _run_cli_flow(
        app,
        _make_request(result_file=None, message="hello"),
        harness_session=cast("Any", harness_session),
    )

    assert harness_session.generated_messages == [("hello", "agent")]
    captured = capsys.readouterr()
    assert captured.out.strip() == "done"


@pytest.mark.asyncio
async def test_run_cli_flow_prompt_file_is_one_shot_and_exports_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _TrackingAgentApp(_DummyAgentApp):
        def __init__(self) -> None:
            super().__init__(["agent"])
            self.interactive_calls = 0

        async def interactive(
            self,
            agent_name: str | None = None,
            session_manager: object | None = None,
            harness_session: object | None = None,
            **_options: object,
        ) -> None:
            del agent_name, session_manager, harness_session
            self.interactive_calls += 1

    prompt = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello from prompt")],
        )
    ]
    prompt_file = tmp_path / "prompt.json"
    prompt_file.write_text("[]", encoding="utf-8")
    output = tmp_path / "out.json"

    agent = _NonPersistentMessageAgent("agent", "done")
    app = _TrackingAgentApp()
    app._agents["agent"] = agent

    monkeypatch.setattr(
        "fast_agent.mcp.prompts.prompt_load.load_prompt",
        lambda _path: prompt,
    )

    await _run_cli_flow(
        app,
        _make_request(
            result_file=str(output),
            message=None,
            prompt_file=str(prompt_file),
        ),
    )

    assert app.interactive_calls == 0
    exported = load_messages(str(output))
    assert [message.role for message in exported] == ["user", "assistant"]
    assert exported[0].first_text() == "hello from prompt"
    assert exported[1].last_text() == "done"
    captured = capsys.readouterr()
    assert captured.out.strip() == "done"


@pytest.mark.asyncio
async def test_run_cli_flow_message_attaches_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    attachment = tmp_path / "report.txt"
    attachment.write_text("attached text", encoding="utf-8")
    agent = _NonPersistentMessageAgent("agent", "done")
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent

    await _run_cli_flow(
        app,
        _make_request(
            result_file=None,
            message="summarize",
            attachments=[attachment.as_posix()],
        ),
    )

    sent = agent.generated_messages[0]
    assert isinstance(sent, PromptMessageExtended)
    assert sent.first_text() == "summarize"
    assert len(sent.content) == 2
    assert capsys.readouterr().out.strip() == "done"


def test_cli_attachment_token_normalizes_remote_scheme_case() -> None:
    assert _cli_attachment_token("HTTPS://example.com/report.pdf").startswith(
        "^url:HTTPS://example.com/report.pdf"
    )


@pytest.mark.asyncio
async def test_run_cli_flow_prompt_file_attaches_to_last_user_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    attachment = tmp_path / "report.txt"
    attachment.write_text("attached text", encoding="utf-8")
    prompt = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="first")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="middle")],
        ),
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="last")],
        ),
    ]
    prompt_file = tmp_path / "prompt.json"
    prompt_file.write_text("[]", encoding="utf-8")
    agent = _NonPersistentMessageAgent("agent", "done")
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent

    monkeypatch.setattr(
        "fast_agent.mcp.prompts.prompt_load.load_prompt",
        lambda _path: prompt,
    )

    await _run_cli_flow(
        app,
        _make_request(
            result_file=None,
            message=None,
            prompt_file=str(prompt_file),
            attachments=[attachment.as_posix()],
        ),
    )

    sent = agent.generated_messages[0]
    assert isinstance(sent, list)
    sent_messages = cast("list[PromptMessageExtended]", sent)
    assert [len(message.content) for message in sent_messages] == [1, 1, 2]
    assert sent_messages[2].first_text() == "last"
    assert len(prompt[2].content) == 1
    assert capsys.readouterr().out.strip() == "done"


@pytest.mark.asyncio
async def test_run_cli_flow_json_schema_message_emits_only_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    schema_path = tmp_path / "schema.json"
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    agent = _StructuredMessageAgent("agent", {"answer": "done"}, '{"answer":"done"}')
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent

    await _run_cli_flow(
        app,
        _make_request(
            result_file=None,
            message="hello",
            json_schema=str(schema_path),
        ),
    )

    captured = capsys.readouterr()
    assert captured.out == '{"answer": "done"}'
    assert captured.err == ""
    assert agent.schemas == [schema]


@pytest.mark.asyncio
async def test_run_cli_flow_json_schema_prompt_file_emits_only_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    schema_path = tmp_path / "schema.json"
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    prompt = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello from prompt")],
        )
    ]
    prompt_file = tmp_path / "prompt.json"
    prompt_file.write_text("[]", encoding="utf-8")

    agent = _StructuredMessageAgent("agent", {"answer": "done"}, '{"answer":"done"}')
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent

    monkeypatch.setattr(
        "fast_agent.mcp.prompts.prompt_load.load_prompt",
        lambda _path: prompt,
    )

    await _run_cli_flow(
        app,
        _make_request(
            result_file=None,
            message=None,
            prompt_file=str(prompt_file),
            json_schema=str(schema_path),
        ),
    )

    captured = capsys.readouterr()
    assert captured.out == '{"answer": "done"}'
    assert captured.err == ""
    assert agent.generated_messages == [prompt]


@pytest.mark.asyncio
async def test_run_cli_flow_json_schema_invalid_output_exits_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(
        json.dumps(
            {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            }
        ),
        encoding="utf-8",
    )

    agent = _StructuredMessageAgent("agent", None, "not-json")
    app = _DummyAgentApp(["agent"])
    app._agents["agent"] = agent

    with pytest.raises(typer.Exit) as exc_info:
        await _run_cli_flow(
            app,
            _make_request(
                result_file=None,
                message="hello",
                json_schema=str(schema_path),
            ),
        )

    assert exc_info.value.exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "valid JSON matching the structured output schema" in captured.err


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [structured_call, partial(_structured_harness_call, agent_name="agent")],
    ids=["agent", "harness"],
)
@pytest.mark.parametrize("source", [_Answer, {"type": "object"}], ids=["model", "schema"])
@pytest.mark.parametrize("policy", [None, "no_tools"])
async def test_structured_calls_forward_tool_policy(call: Any, source: Any, policy: Any) -> None:
    target = _RequestParamsRecorder()

    await call(target, "hello", source, structured_tool_policy=policy)

    expected = None if policy is None else RequestParams(structured_tool_policy=policy)
    assert target.request_params == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "agent_names",
        "target_agent_name",
        "fan_out_agent_names",
        "expected_present",
        "expected_absent",
    ),
    [
        pytest.param(["agent"], None, None, ["out.json"], [], id="single-agent-exact-filename"),
        pytest.param(
            ["glm4.7", "haiku35"],
            None,
            ["glm4.7", "haiku35"],
            ["out-glm4.7.json", "out-haiku35.json"],
            [],
            id="multi-model-suffixed-files",
        ),
        pytest.param(
            ["glm4.7", "haiku35"],
            "haiku35",
            ["glm4.7", "haiku35"],
            ["out.json"],
            ["out-glm4.7.json", "out-haiku35.json"],
            id="multi-model-with-target-exact-filename",
        ),
    ],
)
async def test_export_result_histories_paths(
    tmp_path: Path,
    agent_names: list[str],
    target_agent_name: str | None,
    fan_out_agent_names: list[str] | None,
    expected_present: list[str],
    expected_absent: list[str],
) -> None:
    app = _DummyAgentApp(agent_names, default_agent=agent_names[0])
    output = tmp_path / "out.json"

    await _export_result_histories(
        app,
        _make_request(result_file=str(output), target_agent_name=target_agent_name),
        fan_out_agent_names=fan_out_agent_names,
    )

    for name in expected_present:
        assert (tmp_path / name).exists()
    for name in expected_absent:
        assert not (tmp_path / name).exists()


@pytest.mark.asyncio
async def test_export_result_histories_exits_nonzero_on_write_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    app = _DummyAgentApp(["agent"])
    not_a_dir = tmp_path / "not-a-dir"
    not_a_dir.write_text("content", encoding="utf-8")
    output = not_a_dir / "out.json"

    with pytest.raises(typer.Exit) as exc_info:
        await _export_result_histories(app, _make_request(result_file=str(output)))

    assert exc_info.value.exit_code == 1
    captured = capsys.readouterr()
    assert "Error exporting result file" in captured.err


@pytest.mark.asyncio
async def test_direct_flow_stops_when_explicit_resume_was_not_restored() -> None:
    request = _make_request(result_file=None, message=None)
    request.resume = "gone"
    app = _DummyAgentApp(["agent"])

    with pytest.raises(AgentConfigError, match="Session not found: 'gone'"):
        await _run_cli_flow(app, request)

    assert app.interactive_calls == 0


@pytest.mark.asyncio
async def test_resume_session_interactive_queues_status_without_repeating_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _make_request(result_file=None, message=None, prompt_file=None)
    request.resume = "latest"

    assistant_message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="## Welcome back\n\n- item")],
    )

    alpha = _DummyAgent("alpha")
    alpha.message_history = [assistant_message]
    beta = _DummyAgent("beta")

    app = _DummyAgentApp(["alpha", "beta"], default_agent="beta")
    app._agents["alpha"] = alpha
    app._agents["beta"] = beta

    session = _fake_session("session-1")

    app._session_restore_result = ResumeSessionAgentsResult(
        session=cast("Any", session),
        loaded={"alpha": Path("history_alpha.json")},
        missing_agents=[],
    )

    markdown_notices: list[tuple[str, dict[str, str | None]]] = []
    plain_notices: list[str] = []

    def _capture_markdown_notice(text: str, **kwargs: str | None) -> None:
        markdown_notices.append((text, kwargs))

    monkeypatch.setattr("fast_agent.ui.startup_notices.queue_startup_notice", plain_notices.append)
    monkeypatch.setattr(
        "fast_agent.ui.startup_notices.queue_startup_markdown_notice",
        _capture_markdown_notice,
    )

    await _resume_session_if_requested(app, request)

    assert any("Resumed session" in notice for notice in plain_notices)
    assert not markdown_notices


@pytest.mark.asyncio
async def test_resume_session_interactive_queues_git_warning_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _make_request(result_file=None, message=None, prompt_file=None)
    request.resume = "latest"

    agent = _DummyAgent("agent")
    agent.message_history = [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="last response")],
        )
    ]
    app = _DummyAgentApp(["agent"], default_agent="agent")
    app._agents["agent"] = agent

    session = _fake_session("session-1")
    app._session_restore_result = ResumeSessionAgentsResult(
        session=cast("Any", session),
        loaded={"agent": Path("history_agent.json")},
        missing_agents=[],
        warnings=[
            SessionHydrationWarning(
                code="git-state-changed",
                message="Git state changed since session save: commit 746b5a9 -> af77669.",
            )
        ],
    )

    events: list[str] = []

    monkeypatch.setattr(
        "fast_agent.ui.startup_notices.queue_startup_notice",
        lambda notice: events.append(str(notice)),
    )
    monkeypatch.setattr(
        "fast_agent.ui.startup_notices.queue_startup_markdown_notice",
        lambda text, **kwargs: events.append(f"preview:{text}"),
    )

    await _resume_session_if_requested(app, request)

    assert events[-1:] == [
        "[yellow]Git state changed since session save: commit 746b5a9 -> af77669.[/yellow]",
    ]


@pytest.mark.asyncio
async def test_resume_session_preview_fallback_preserves_loaded_order(
    capsys: pytest.CaptureFixture[str],
) -> None:
    request = _make_request(result_file=None, message="continue", prompt_file=None)
    request.resume = "latest"

    beta_message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="beta preview")],
    )
    alpha_message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="alpha preview")],
    )
    beta = _DummyAgent("beta")
    beta.message_history = [beta_message]
    alpha = _DummyAgent("alpha")
    alpha.message_history = [alpha_message]

    app = _DummyAgentApp(["alpha", "beta", "default"], default_agent="default")
    app._agents["alpha"] = alpha
    app._agents["beta"] = beta

    session = _fake_session("session-ordered")

    app._session_restore_result = ResumeSessionAgentsResult(
        session=cast("Any", session),
        loaded={
            "beta": Path("history_beta.json"),
            "alpha": Path("history_alpha.json"),
        },
        missing_agents=[],
    )
    await _resume_session_if_requested(app, request)
    result = capsys.readouterr()
    assert "beta preview" in result.err
    assert "alpha preview" not in result.err
    assert not result.out


@pytest.mark.asyncio
async def test_resume_session_interactive_handles_usage_notices_from_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _make_request(result_file=None, message=None, prompt_file=None)
    request.resume = "latest"

    assistant_message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="done")],
    )
    agent = _DummyAgent("agent")
    agent.message_history = [assistant_message]
    app = _DummyAgentApp(["agent"], default_agent="agent")
    app._agents["agent"] = agent

    session = _fake_session("session-2")

    app._session_restore_result = ResumeSessionAgentsResult(
        session=cast("Any", session),
        loaded={"agent": Path("history_agent.json")},
        missing_agents=[],
        usage_notices=["[dim]Usage restored[/dim]"],
    )

    plain_notices: list[str] = []

    monkeypatch.setattr("fast_agent.ui.startup_notices.queue_startup_notice", plain_notices.append)

    await _resume_session_if_requested(app, request)

    assert any("Usage restored" in notice for notice in plain_notices)


@pytest.mark.asyncio
async def test_resume_session_applies_hydrated_active_agent_to_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _make_request(result_file=None, message=None, prompt_file=None)
    request.resume = "latest"

    alpha_message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="alpha preview")],
    )
    beta_message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="beta preview")],
    )
    alpha = _DummyAgent("alpha")
    alpha.message_history = [alpha_message]
    beta = _DummyAgent("beta")
    beta.message_history = [beta_message]

    app = _DummyAgentApp(["alpha", "beta"], default_agent="beta")
    app._agents["alpha"] = alpha
    app._agents["beta"] = beta

    session = _fake_session("session-2b")

    app._session_restore_result = ResumeSessionAgentsResult(
        session=cast("Any", session),
        loaded={
            "alpha": Path("history_alpha.json"),
            "beta": Path("history_beta.json"),
        },
        missing_agents=[],
        active_agent="alpha",
    )

    monkeypatch.setattr("fast_agent.ui.startup_notices.queue_startup_notice", lambda *_args: None)
    await _resume_session_if_requested(app, request)
    assert request.target_agent_name == "alpha"


@pytest.mark.asyncio
async def test_resume_session_prefers_explicit_target_agent_for_fallback_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _make_request(
        result_file=None,
        target_agent_name="beta",
        message=None,
        prompt_file=None,
    )
    request.resume = "latest"

    app = _DummyAgentApp(["alpha", "beta"], default_agent="alpha")
    session = _fake_session("session-3")
    app._session_restore_result = ResumeSessionAgentsResult(
        session=cast("Any", session),
        loaded={"beta": Path("history_beta.json")},
        missing_agents=[],
    )
    monkeypatch.setattr("fast_agent.ui.startup_notices.queue_startup_notice", lambda *_args: None)

    await _resume_session_if_requested(app, request)

    assert request.target_agent_name == "beta"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcomes", "expected_stderr", "absent_stderr"),
    [
        pytest.param(
            [KeyboardInterrupt(), None],
            "Interrupted operation; returning to fast-agent prompt.",
            None,
            id="single-keyboard-interrupt-retries",
        ),
        pytest.param(
            [KeyboardInterrupt(), KeyboardInterrupt()],
            "Second Ctrl+C received; exiting fast-agent.",
            None,
            id="double-keyboard-interrupt-exits",
        ),
    ],
)
async def test_run_cli_flow_interactive_interrupt_handling(
    capsys: pytest.CaptureFixture[str],
    outcomes: list[BaseException | None],
    expected_stderr: str | None,
    absent_stderr: str | None,
) -> None:
    app = _DummyAgentApp(["agent"], interactive_outcomes=outcomes)
    request = _make_request(result_file=None, message=None)

    with pytest.raises(PromptExitError):
        await _run_cli_flow(app, request)

    captured = capsys.readouterr()
    assert app.interactive_calls == 2
    if expected_stderr is not None:
        assert expected_stderr in captured.err
    if absent_stderr is not None:
        assert absent_stderr not in captured.err


@pytest.mark.asyncio
async def test_run_cli_flow_interactive_runner_ctrl_c_retries_silently(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fast_agent.cli.runtime.runner import request_runner_ctrl_c_cancel

    entered = asyncio.Event()
    calls = 0

    class _CancelThenReturnApp(_DummyAgentApp):
        async def interactive(
            self,
            agent_name: str | None = None,
            session_manager: object | None = None,
            harness_session: object | None = None,
            **_options: object,
        ) -> None:
            del agent_name, session_manager, harness_session
            nonlocal calls
            calls += 1
            self.interactive_calls = calls
            if calls == 1:
                entered.set()
                await asyncio.Event().wait()

    app = _CancelThenReturnApp(["agent"])
    request = _make_request(result_file=None, message=None)

    task = asyncio.create_task(_run_cli_flow(app, request))
    await entered.wait()
    request_runner_ctrl_c_cancel(task)

    with pytest.raises(PromptExitError):
        await task

    captured = capsys.readouterr()
    assert calls == 2
    assert "Interrupted operation; returning to fast-agent prompt." not in captured.err


def _make_shell_preflight_fast(policy: str, cwd: str) -> SimpleNamespace:
    return SimpleNamespace(
        agents={
            "agent": {
                "config": AgentConfig(
                    name="agent",
                    instruction="x",
                    servers=[],
                    shell=True,
                    cwd=Path(cwd),
                )
            }
        },
        app=SimpleNamespace(
            context=SimpleNamespace(
                config=Settings(
                    shell_execution=ShellSettings(missing_cwd_policy=cast("Any", policy))
                )
            )
        ),
    )


@pytest.mark.parametrize(
    ("policy", "cwd", "create_blocking_file", "expect_exit", "expected_notice"),
    [
        pytest.param("error", "missing-shell-cwd", False, True, None, id="error-policy"),
        pytest.param(
            "warn", "missing-shell-cwd", False, False, "Shell cwd policy (warn):", id="warn-policy"
        ),
        pytest.param(
            "ask", "missing-shell-cwd", False, False, "Shell cwd policy (warn):", id="ask-no-tty"
        ),
        pytest.param("create", "missing-shell-cwd", False, False, None, id="create-policy"),
        pytest.param(
            "create", "not-a-dir", True, True, None, id="create-policy-errors-on-blocking-file"
        ),
    ],
)
def test_apply_shell_cwd_policy_preflight_interactive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    policy: str,
    cwd: str,
    create_blocking_file: bool,
    expect_exit: bool,
    expected_notice: str | None,
) -> None:
    notices: list[str] = []
    monkeypatch.setattr("fast_agent.ui.startup_notices.queue_startup_warning", notices.append)
    monkeypatch.setattr("fast_agent.ui.startup_notices.queue_startup_notice", lambda text: None)
    if create_blocking_file:
        (tmp_path / cwd).write_text("content", encoding="utf-8")
    fast = _make_shell_preflight_fast(policy, cwd)
    request = _make_request(result_file=None, message=None)
    monkeypatch.chdir(tmp_path)

    if expect_exit:
        with pytest.raises(typer.Exit) as exc_info:
            _apply_shell_cwd_policy_preflight(fast, request)
        assert exc_info.value.exit_code == 1
        assert "Shell cwd policy (error):" in capsys.readouterr().err
    else:
        _apply_shell_cwd_policy_preflight(fast, request)
        if expected_notice is not None:
            assert notices and expected_notice in notices[0]
            assert not (tmp_path / cwd).exists()
        else:
            assert (tmp_path / cwd).is_dir()


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True], ids=["mcp-agent", "agents-as-tools"])
async def test_live_atif_exports_cached_mcp_and_local_tools_after_server_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrapped: bool
) -> None:
    from mcp_types import ServerCapabilities, Tool

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.agents.workflow.agents_as_tools_agent import AgentsAsToolsAgent
    from fast_agent.cli.runtime.agent_setup import _export_live_atif_trajectory
    from fast_agent.config import MCPServerSettings
    from fast_agent.context import Context
    from fast_agent.mcp.mcp_aggregator import MCPAggregator
    from fast_agent.mcp_server_registry import ServerRegistry

    offline = False
    requests: list[str] = []
    remote_tool = Tool(
        name="lookup",
        description="Look up a record",
        input_schema={"type": "object", "properties": {"key": {"type": "string"}}},
    )

    async def run_on_server(_aggregator, server_name, _call, *, detail_label, **_kwargs):
        requests.append(server_name)
        if offline:
            raise ConnectionError("server disconnected")
        assert detail_label == "list_tools"
        return ListToolsResult(tools=[remote_tool])

    async def get_capabilities(_aggregator, _server_name):
        return ServerCapabilities.model_validate({"tools": {}})

    def local_echo(text: str) -> str:
        return text

    monkeypatch.setattr(MCPAggregator, "run_on_server", run_on_server)
    monkeypatch.setattr(MCPAggregator, "get_capabilities", get_capabilities)

    settings = Settings()
    context = Context(config=settings, server_registry=ServerRegistry(settings))
    config = AgentConfig("agent", skills=[])
    if wrapped:
        agent = AgentsAsToolsAgent(
            config,
            [ToolAgent(AgentConfig("child"))],
            context=context,
            connection_persistence=False,
            tools=[local_echo],
        )
    else:
        agent = McpAgent(config, context=context, connection_persistence=False, tools=[local_echo])
    output = tmp_path / "trajectory.json"
    try:
        await agent.initialize()
        # Dynamically attached, not in the startup configuration. A live listing
        # would recontact this server even immediately after the previous listing.
        added = await agent.attach_mcp_server(
            server_name="runtime",
            server_config=MCPServerSettings(
                url="https://mcp.example.invalid/mcp", transport="http", definition_cache=False
            ),
        )
        listed = (await agent.list_tools()).tools
        assert len(added.tools_added) == 1
        assert {tool.name for tool in listed} >= set(added.tools_added) | {"local_echo"}
        if wrapped:
            assert "agent__child" in {tool.name for tool in listed}

        offline = True
        request_count = len(requests)
        agent.load_message_history(
            [PromptMessageExtended(role="user", content=[TextContent(type="text", text="hello")])]
        )
        await _export_live_atif_trajectory(
            SimpleNamespace(_agent=lambda _: agent),
            _make_request(result_file=None, trajectory_output=output),
            transient_messages_by_agent=None,
            session_manager=None,
            harness_session=None,
        )
        assert len(requests) == request_count
    finally:
        await agent.shutdown()

    definitions = json.loads(output.read_text())["agent"]["tool_definitions"]
    assert definitions == [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        }
        for tool in listed
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["success", "error", "cancelled"])
async def test_live_atif_uses_transient_results_not_saved_journal_context(
    tmp_path: Path, termination: str
) -> None:
    from fast_agent.cli.runtime.agent_setup import (
        _export_failed_one_shot_atif,
        _export_live_atif_trajectory,
    )
    from tests.unit.fast_agent.history.test_atif_reconstruction import _exchange, _message

    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    manager.set_current_session(session)
    agent = ToolAgent(AgentConfig("agent"))
    saved = [_message(0), *_exchange(1), _message(2)]
    agent.load_message_history(saved)
    await session.save_history(agent, checkpoint=True)
    agent.load_message_history([_message(2), *_exchange(3)])
    agent.last_turn_messages = [_message(2), *_exchange(3), *_exchange(4)]
    app = SimpleNamespace(_agent=lambda _: agent)
    output = tmp_path / "trajectory.json"
    request = _make_request(result_file=None, trajectory_output=output)
    if termination == "success":
        await _export_live_atif_trajectory(
            app,
            request,
            transient_messages_by_agent={"agent": agent.last_turn_messages},
            session_manager=manager,
            harness_session=None,
        )
    else:
        await _export_failed_one_shot_atif(
            app,
            agent,
            "prompt",
            request,
            # Slicing the live history at this length would lose the transient results.
            history_before=saved * 3,
            session_manager=manager,
            harness_session=None,
            error=asyncio.CancelledError() if termination == "cancelled" else RuntimeError("test"),
        )
    payload = json.loads(output.read_text())
    assert [
        call["tool_call_id"]
        for step in _original_steps(payload)
        for call in step.get("tool_calls", [])
    ] == ["call-3", "call-4"]
    assert [
        result["content"]
        for step in _original_steps(payload)
        for result in step.get("observation", {}).get("results", [])
    ] == ["output 3\n", "output 4\n"]
    if termination != "success":
        assert payload["extra"]["termination"]["status"] == termination


def _original_steps(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Audit view: original interactions, without boundaries or copied context."""
    steps = payload["steps"]
    assert isinstance(steps, list)
    return [
        step for step in steps if step["source"] != "system" and not step.get("is_copied_context")
    ]
