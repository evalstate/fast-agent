from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp import CallToolRequest
from mcp_types import CallToolRequestParams, CallToolResult, TextContent

from fast_agent.agents.tool_runner import HistoryRollbackState
from fast_agent.commands.results import CommandMessage, CommandOutcome
from fast_agent.constants import (
    ANTHROPIC_ASSISTANT_RAW_CONTENT,
    ANTHROPIC_CITATIONS_CHANNEL,
    ANTHROPIC_SERVER_TOOLS_CHANNEL,
)
from fast_agent.core.exceptions import PromptExitError
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import save_json
from fast_agent.session.session_manager import SessionManager
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.ui import interactive_prompt
from fast_agent.ui.command_payloads import EOFCommand, InterruptCommand
from fast_agent.ui.interactive_prompt import (
    InteractivePrompt,
    PromptLoopAgents,
    PromptLoopRuntimeState,
)
from tests.unit.fast_agent.ui._interactive_prompt_stubs import (
    StubAgent,
    StubAgentApp,
    patch_prompt_inputs,
    run_prompt_loop,
)

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.core.agent_app import AgentApp


def _command_app(agents: list[str] | dict[str, Any], **kwargs: Any) -> StubAgentApp:
    kwargs.setdefault("can_load_cards", True)
    return StubAgentApp(agents, **kwargs)


@pytest.mark.asyncio
async def test_clear_current_task_cancellation_requests_resets_task_state() -> None:
    task = asyncio.current_task()
    assert task is not None

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.sleep(0)

    assert task.cancelling() == 1
    assert interactive_prompt._clear_current_task_cancellation_requests() == 1
    assert task.cancelling() == 0


@pytest.mark.asyncio
async def test_prompt_loop_skips_shell_cwd_startup_prompt_when_policy_not_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_prompt_inputs(monkeypatch, ["STOP"])

    def _unexpected_collect(*_args: Any, **_kwargs: Any) -> list[Any]:
        raise AssertionError("Shell cwd startup collection should not run outside ask policy.")

    async def _unexpected_selection(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("Shell cwd startup prompt should not run outside ask policy.")

    monkeypatch.setattr(
        interactive_prompt,
        "collect_shell_cwd_issues_from_runtime_agents",
        _unexpected_collect,
    )
    monkeypatch.setattr(interactive_prompt, "get_selection_input", _unexpected_selection)

    agent_app = _command_app(["vertex-rag"])
    agent_app.missing_shell_cwd_policy_override = "warn"

    await run_prompt_loop(agent_app, default_agent="vertex-rag")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_names", "inputs", "expected_outputs"),
    [
        pytest.param(
            ["vertex-rag"],
            ["/agent tool add sizer", "STOP"],
            ("Agent 'sizer' not found",),
            id="missing-agent",
        ),
        pytest.param(
            ["vertex-rag", "sizer"],
            ["/agent tool add sizer", "/agent tool remove sizer", "STOP"],
            ("Attached agent tool: sizer", "Detached agent tool: sizer"),
            id="attach-and-detach",
        ),
        pytest.param(
            ["vertex-rag", "sizer"],
            ["/card show sizer", "STOP"],
            ("card:sizer",),
            id="card-show",
        ),
        pytest.param(
            ["vertex-rag"],
            ["/card load sizer.md --as-tool", "STOP"],
            ("Loaded AgentCard: sizer", "Attached agent tool: sizer"),
            id="card-load-as-tool",
        ),
    ],
)
async def test_agent_and_card_commands(
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    agent_names: list[str],
    inputs: list[str],
    expected_outputs: tuple[str, ...],
) -> None:
    patch_prompt_inputs(monkeypatch, inputs)
    agent_app = _command_app(agent_names)

    await run_prompt_loop(agent_app, default_agent="vertex-rag")

    output = capsys.readouterr().out
    for expected in expected_outputs:
        assert expected in output


@pytest.mark.asyncio
async def test_history_fix_trims_pending_tool_call(
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    patch_prompt_inputs(monkeypatch, ["/history fix", "STOP"])
    pending_tool_call = CallToolRequest(
        params=CallToolRequestParams(name="fake_tool", arguments={})
    )
    agent = StubAgent(
        message_history=[
            Prompt.assistant(
                "pending",
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={"call-1": pending_tool_call},
            )
        ]
    )
    agent_app = _command_app({"test": agent})

    await run_prompt_loop(agent_app, default_agent="test")

    output = capsys.readouterr().out
    assert "Removed pending tool call" in output
    assert agent.message_history == []


@pytest.mark.parametrize(
    ("history_before", "history_after", "removed_messages", "expected"),
    [
        pytest.param(
            1,
            0,
            1,
            "History reconciliation completed (removed 1 message).",
            id="singular",
        ),
        pytest.param(
            3,
            1,
            2,
            "History reconciliation completed (removed 2 messages).",
            id="plural",
        ),
    ],
)
def test_cancelled_history_description_message_pluralization(
    history_before: int,
    history_after: int,
    removed_messages: int,
    expected: str,
) -> None:
    history_state = HistoryRollbackState(
        status=cast("Any", "removed_pending_tool_call"),
        history_before=history_before,
        history_after=history_after,
        removed_messages=removed_messages,
    )

    assert InteractivePrompt()._describe_cancelled_history_state(history_state) == expected


@pytest.mark.asyncio
async def test_history_fix_notice_on_cancelled_turn(
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    patch_prompt_inputs(monkeypatch, ["STOP"])
    agent_app = _command_app(
        {"test": StubAgent(last_turn_cancelled=True, last_turn_cancel_reason="cancelled")}
    )

    await run_prompt_loop(agent_app, default_agent="test")

    output = capsys.readouterr().out
    assert "Previous turn was cancelled" in output


@pytest.mark.asyncio
async def test_prepare_prompt_turn_reports_cancelled_agent_before_refresh_switch(
    capsys: Any,
) -> None:
    cancelled_agent = StubAgent(last_turn_cancelled=True, last_turn_cancel_reason="cancelled")

    def _drop_old(app: StubAgentApp) -> bool:
        app._agents.pop("old", None)
        return True

    agent_app = _command_app(
        {"old": cancelled_agent, "new": StubAgent(name="new")},
        on_refresh=_drop_old,
    )

    turn_preparation = await InteractivePrompt()._prepare_prompt_turn(
        prompt_provider=cast("AgentApp", agent_app),
        agent_state=PromptLoopAgents(
            current_agent="old",
            available_agents=["old", "new"],
            available_agents_set={"old", "new"},
        ),
        pinned_agent=None,
        runtime_state=PromptLoopRuntimeState(),
        ctrl_c_exit_window_seconds=2.0,
        shell_cwd_policy="warn",
    )

    assert turn_preparation.agent_state is not None
    assert turn_preparation.agent_state.current_agent == "new"
    assert cancelled_agent.last_turn_cancelled is False
    output = capsys.readouterr().out
    assert "Previous turn was cancelled" in output
    assert "Use /history" in output


@pytest.mark.asyncio
async def test_prompt_loop_switch_agent_command_updates_active_agent_for_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_prompt_inputs(monkeypatch, ["@new", "hello", "STOP"])
    sent_messages: list[tuple[str, str]] = []

    async def fake_send(message: object, agent_name: str) -> str:
        sent_messages.append((agent_name, str(message)))
        return ""

    await run_prompt_loop(_command_app(["old", "new"]), default_agent="old", send_func=fake_send)

    assert sent_messages == [("new", "hello")]


@pytest.mark.asyncio
async def test_history_webclear_removes_web_channels(
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    patch_prompt_inputs(monkeypatch, ["/history webclear", "STOP"])
    agent = StubAgent(
        llm=SimpleNamespace(web_tools_enabled=(True, False)),
        message_history=[
            PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="done")],
                channels={
                    ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                        TextContent(type="text", text='{"type":"server_tool_use"}')
                    ],
                    ANTHROPIC_ASSISTANT_RAW_CONTENT: [
                        TextContent(
                            type="text",
                            text='{"type":"server_tool_use","name":"web_search","id":"srv_1"}',
                        )
                    ],
                    ANTHROPIC_CITATIONS_CHANNEL: [
                        TextContent(
                            type="text",
                            text='{"type":"web_search_result_location","url":"https://example.com"}',
                        )
                    ],
                },
            )
        ],
    )
    agent_app = _command_app({"test": agent})

    await run_prompt_loop(agent_app, default_agent="test")

    output = capsys.readouterr().out
    assert "Removed 3 web metadata blocks" in output
    assert agent.message_history[0].channels is None


@pytest.mark.asyncio
async def test_cancelled_turn_reports_interrupted_tool_marker(
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    patch_prompt_inputs(monkeypatch, ["STOP"])
    pending_tool_call = CallToolRequest(
        params=CallToolRequestParams(name="fake_tool", arguments={})
    )
    agent = StubAgent(
        last_turn_cancelled=True,
        last_turn_cancel_reason="interrupted",
        last_turn_history_state=SimpleNamespace(
            status="appended_interrupted_tool_result",
            removed_messages=0,
        ),
        message_history=[
            Prompt.user("hello"),
            Prompt.assistant(
                "pending",
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={"call-1": pending_tool_call},
            ),
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="**The user interrupted this tool call**")],
                tool_results={
                    "call-1": CallToolResult(
                        content=[
                            TextContent(
                                type="text",
                                text="**The user interrupted this tool call**",
                            )
                        ],
                        is_error=True,
                    )
                },
            ),
        ],
    )
    agent_app = _command_app({"test": agent})

    await run_prompt_loop(agent_app, default_agent="test")

    output = capsys.readouterr().out
    assert "Added an interrupted tool-result marker" in output
    history = agent.message_history
    assert len(history) == 3
    assert history[0].role == "user"
    assert history[1].role == "assistant"
    assert history[2].role == "user"
    assert history[2].tool_results is not None
    assert "call-1" in history[2].tool_results


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("changed", "expected_output"),
    [
        pytest.param(False, "No AgentCard changes detected", id="no-changes"),
        pytest.param(True, "AgentCards reloaded", id="with-changes"),
    ],
)
async def test_reload_agents_reports_outcome(
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    changed: bool,
    expected_output: str,
) -> None:
    patch_prompt_inputs(monkeypatch, ["/reload", "STOP"])
    agent_app = _command_app(["vertex-rag"], can_reload=True, reload_changed=changed)

    await run_prompt_loop(agent_app, default_agent="vertex-rag")

    assert expected_output in capsys.readouterr().out


@pytest.mark.asyncio
async def test_reload_agents_switches_to_hydrated_active_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt_calls = patch_prompt_inputs(monkeypatch, ["/reload", "STOP"])
    agent_app = _command_app(
        ["old", "new"],
        can_reload=True,
        reload_changed=True,
        reload_active_agent="new",
    )

    await run_prompt_loop(agent_app, default_agent="old")

    seen_agents = [
        call["agent_name"] for call in prompt_calls if isinstance(call.get("agent_name"), str)
    ]
    assert seen_agents[:2] == ["old", "new"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "attached_servers", "detach_error", "expect_detached", "expect_input_calls"),
    [
        pytest.param(
            "/mcp connect --name demo npx demo-server",
            (),
            None,
            True,
            None,
            id="detaches-new-server",
        ),
        pytest.param(
            "/mcp connect --name demo npx demo-server",
            (),
            asyncio.CancelledError(),
            True,
            None,
            id="survives-detach-cancelled-error",
        ),
        pytest.param(
            "/mcp connect --name demo --reconnect npx demo-server",
            ("demo",),
            None,
            False,
            None,
            id="preserves-previously-attached-server",
        ),
        pytest.param(
            "/mcp connect --name demo npx demo-server",
            (),
            None,
            True,
            2,
            id="allows-immediate-stop",
        ),
    ],
)
async def test_mcp_connect_cancellation_handling(
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    command: str,
    attached_servers: tuple[str, ...],
    detach_error: BaseException | None,
    expect_detached: bool,
    expect_input_calls: int | None,
) -> None:
    prompt_calls = patch_prompt_inputs(monkeypatch, [command, "STOP"])

    async def fake_handle_mcp_connect(*_args: Any, **_kwargs: Any) -> Any:
        raise asyncio.CancelledError()

    monkeypatch.setattr(
        interactive_prompt.mcp_runtime_handlers,
        "handle_mcp_connect",
        fake_handle_mcp_connect,
    )

    agent_app = _command_app(
        ["vertex-rag"],
        attached_mcp_servers=attached_servers,
        detach_mcp_error=detach_error,
    )

    await run_prompt_loop(agent_app, default_agent="vertex-rag")

    output = capsys.readouterr().out
    assert "MCP connect cancelled; returned to prompt" in output
    assert ("demo" in agent_app.detached) is expect_detached
    if expect_input_calls is not None:
        assert len(prompt_calls) == expect_input_calls


@pytest.mark.asyncio
async def test_mcp_connect_oauth_link_is_not_repeated_in_final_outcome(
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    patch_prompt_inputs(monkeypatch, ["/connect https://example.com/api", "STOP"])
    auth_url = "https://auth.example.com/authorize?state=abc"

    async def fake_handle_mcp_connect(*_args: Any, **kwargs: Any) -> CommandOutcome:
        progress_cb = kwargs.get("on_progress")
        if progress_cb is not None:
            await progress_cb(f"Open this link to authorize: {auth_url}")

        return CommandOutcome(
            messages=[
                CommandMessage("Connected MCP server 'example-com' (url)."),
                CommandMessage(f"OAuth authorization link: {auth_url}", channel="info"),
            ]
        )

    monkeypatch.setattr(
        interactive_prompt.mcp_runtime_handlers,
        "handle_mcp_connect",
        fake_handle_mcp_connect,
    )

    await run_prompt_loop(_command_app(["vertex-rag"]), default_agent="vertex-rag")

    output = capsys.readouterr().out
    assert output.count(auth_url) == 1
    assert "OAuth authorization link:" not in output


@pytest.mark.asyncio
async def test_prompt_loop_recovers_from_keyboard_interrupt_in_input(
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    prompt_calls = patch_prompt_inputs(monkeypatch, [KeyboardInterrupt(), "STOP"])

    await run_prompt_loop(_command_app(["vertex-rag"]), default_agent="vertex-rag")

    output = capsys.readouterr().out
    assert "Press Ctrl+C again within 2 seconds" in output
    assert len(prompt_calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("signal_inputs", "raises_exit", "expected_notice", "session_state"),
    [
        pytest.param(
            [KeyboardInterrupt(), KeyboardInterrupt()],
            True,
            "Second Ctrl+C received; exiting fast-agent session.",
            "none",
            id="second-ctrl-c-no-session",
        ),
        pytest.param(
            [KeyboardInterrupt(), KeyboardInterrupt()],
            True,
            "Second Ctrl+C received; exiting fast-agent session.",
            "saved",
            id="second-ctrl-c-with-session",
        ),
        pytest.param(
            [EOFCommand()],
            False,
            "Ctrl+D received; exiting fast-agent session.",
            "none",
            id="ctrl-d-no-session",
        ),
        pytest.param(
            [EOFCommand()],
            False,
            "Ctrl+D received; exiting fast-agent session.",
            "saved",
            id="ctrl-d-with-session",
        ),
        pytest.param(
            [EOFCommand()],
            False,
            "Ctrl+D received; exiting fast-agent session.",
            "empty",
            id="ctrl-d-empty-session",
        ),
    ],
)
async def test_prompt_loop_exit_signal_reports_session(
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    tmp_path: Path,
    signal_inputs: list[Any],
    raises_exit: bool,
    expected_notice: str,
    session_state: str,
) -> None:
    patch_prompt_inputs(monkeypatch, signal_inputs)

    session_manager = None
    if session_state != "none":
        session_manager = SessionManager(
            cwd=tmp_path,
            home_override=tmp_path / ".fast-agent",
            respect_env_override=False,
        )
        session = session_manager.create_session_with_id("session-123")
        if session_state == "saved":
            save_json(
                [Prompt.user("hello"), Prompt.assistant("hi")],
                str(session.directory / "history_vertex-rag.json"),
            )

    coro = run_prompt_loop(
        _command_app(["vertex-rag"]),
        default_agent="vertex-rag",
        session_manager=session_manager,
    )
    if raises_exit:
        with pytest.raises(PromptExitError):
            await coro
    else:
        await coro

    output = capsys.readouterr().out
    assert expected_notice in output
    if session_state == "saved":
        assert "Resume with:\nfast-agent --resume session-123" in output
    else:
        assert "Resume with:" not in output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("send_error", "expected_input_calls", "expected_send_calls"),
    [
        pytest.param(KeyboardInterrupt(), 2, 1, id="keyboard-interrupt"),
        pytest.param(asyncio.CancelledError(), 2, 1, id="cancelled-error"),
    ],
)
async def test_prompt_loop_recovers_from_send_interruption(
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    send_error: BaseException,
    expected_input_calls: int,
    expected_send_calls: int,
) -> None:
    prompt_calls = patch_prompt_inputs(monkeypatch, ["hello", "STOP"])
    send_calls = 0

    async def fake_send(*_args: Any, **_kwargs: Any) -> str:
        nonlocal send_calls
        send_calls += 1
        if send_calls == 1:
            raise send_error
        return ""

    await run_prompt_loop(
        _command_app(["vertex-rag"]),
        default_agent="vertex-rag",
        send_func=fake_send,
    )

    output = capsys.readouterr().out
    assert "Generation cancelled by user." in output
    assert len(prompt_calls) == expected_input_calls
    assert send_calls == expected_send_calls


@pytest.mark.asyncio
async def test_prompt_loop_propagates_task_cancellation_during_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_prompt_inputs(monkeypatch, ["hello", "STOP"])
    send_calls = 0

    async def fake_send(*_args: Any, **_kwargs: Any) -> str:
        nonlocal send_calls
        send_calls += 1
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        await asyncio.sleep(0)
        return ""

    with pytest.raises(asyncio.CancelledError):
        await run_prompt_loop(
            _command_app(["vertex-rag"]),
            default_agent="vertex-rag",
            send_func=fake_send,
        )

    assert send_calls == 1


@pytest.mark.asyncio
async def test_prompt_loop_propagates_external_cancellation_during_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_prompt_inputs(monkeypatch, ["hello", "STOP"])
    send_started = asyncio.Event()

    async def fake_send(*_args: Any, **_kwargs: Any) -> str:
        send_started.set()
        await asyncio.Event().wait()
        return ""

    task = asyncio.create_task(
        run_prompt_loop(
            _command_app(["vertex-rag"]),
            default_agent="vertex-rag",
            send_func=fake_send,
        )
    )

    await asyncio.wait_for(send_started.wait(), timeout=1.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_prompt_loop_double_ctrl_c_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_prompt_inputs(monkeypatch, [InterruptCommand(), InterruptCommand()])

    with pytest.raises(PromptExitError):
        await run_prompt_loop(_command_app(["vertex-rag"]), default_agent="vertex-rag")


@pytest.mark.asyncio
async def test_prompt_loop_stop_exits_after_cancelled_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt_calls = patch_prompt_inputs(monkeypatch, ["hello", "STOP"])
    agent = StubAgent(name="test")
    agent_app = _command_app({"test": agent})
    send_calls = 0

    async def send_wrapper(_message: Any, agent_name: str) -> str:
        nonlocal send_calls
        send_calls += 1
        if send_calls == 1:
            agent_app._agent(agent_name).message_history.append(
                Prompt.assistant("", stop_reason=LlmStopReason.CANCELLED)
            )
        return ""

    await run_prompt_loop(agent_app, default_agent="test", send_func=send_wrapper)

    assert len(prompt_calls) == 2
    assert send_calls == 1
