from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import pytest

from fast_agent.cli.runtime.agent_setup import _run_interactive_with_interrupt_recovery
from fast_agent.cli.runtime.run_request import AgentRunRequest
from fast_agent.cli.runtime.runner import (
    CTRL_C_CANCEL_MESSAGE,
    request_runner_ctrl_c_cancel,
    run_request,
)
from fast_agent.core.exceptions import PromptExitError


def _make_interactive_request() -> AgentRunRequest:
    return AgentRunRequest(
        name="test",
        instruction=None,
        config_path=None,
        server_list=None,
        agent_cards=None,
        card_tools=None,
        model=None,
        message=None,
        prompt_file=None,
        result_file=None,
        resume=None,
        startup_mcp_servers=None,
        mcp_startup_notices=(),
        agent_name="agent",
        target_agent_name="agent",
        skills_directory=None,
        home=None,
        no_home=False,
        shell_runtime=False,
        no_shell=False,
        mode="interactive",
        transport="stdio",
        host="127.0.0.1",
        port=8000,
        tool_description=None,
        tool_name_template=None,
        instance_scope="shared",
        permissions_enabled=True,
        reload=False,
        watch=False,
    )


@pytest.mark.asyncio
async def test_external_cancellation_propagates_instead_of_restarting() -> None:
    calls = 0
    entered = asyncio.Event()

    class _App:
        async def interactive(self, **_kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            entered.set()
            await asyncio.sleep(10)

    request = _make_interactive_request()
    task = asyncio.create_task(_run_interactive_with_interrupt_recovery(_App(), request))
    await entered.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert calls == 1


@pytest.mark.asyncio
async def test_runner_owned_ctrl_c_cancellation_recovers_and_reenters() -> None:
    calls = 0
    first_entered = asyncio.Event()

    class _App:
        async def interactive(self, **_kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                first_entered.set()
                await asyncio.sleep(10)

    request = _make_interactive_request()
    task = asyncio.create_task(_run_interactive_with_interrupt_recovery(_App(), request))
    await first_entered.wait()

    request_runner_ctrl_c_cancel(task)
    await task

    assert calls == 2


@pytest.mark.asyncio
async def test_finding10a_ctrl_c_followed_by_external_cancel_shuts_down() -> None:
    calls = 0
    entered = asyncio.Event()

    class _App:
        async def interactive(self, **_kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                entered.set()
                await asyncio.Event().wait()

    request = _make_interactive_request()
    task = asyncio.create_task(_run_interactive_with_interrupt_recovery(_App(), request))
    await entered.wait()

    request_runner_ctrl_c_cancel(task)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert calls == 1
    assert task.cancelled()


@pytest.mark.asyncio
async def test_finding10a_unowned_sentinel_cancel_does_not_recover() -> None:
    calls = 0
    entered = asyncio.Event()

    class _App:
        async def interactive(self, **_kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            entered.set()
            await asyncio.Event().wait()

    request = _make_interactive_request()
    task = asyncio.create_task(_run_interactive_with_interrupt_recovery(_App(), request))
    await entered.wait()

    task.cancel(CTRL_C_CANCEL_MESSAGE)
    with pytest.raises(asyncio.CancelledError):
        await task

    assert calls == 1


@pytest.mark.asyncio
async def test_finding10b_workbench_run_async_propagates_pending_cancellation() -> None:
    from fast_agent.ui.live.model import SessionActivityStore
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    store = SessionActivityStore()
    app = WorkbenchApp(store=store, reducer=ActivityReducer(store))

    async def stop(_pilot: Any) -> None:
        await asyncio.sleep(0.01)
        task.cancel()

    task = asyncio.create_task(app.run_async(headless=True, auto_pilot=stop))
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)
    assert task.cancelled()


@pytest.mark.asyncio
async def test_finding10b_runner_ctrl_c_recovers_workbench_and_external_cancel_exits() -> None:
    from fast_agent.ui.live.model import SessionActivityStore
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    calls = 0

    class _App:
        async def interactive(self, **_kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            call_num = calls
            store = SessionActivityStore()
            app = WorkbenchApp(store=store, reducer=ActivityReducer(store))

            async def trigger_cancel(_pilot: Any) -> None:
                await asyncio.sleep(0.01)
                if call_num == 1:
                    request_runner_ctrl_c_cancel(task)
                else:
                    task.cancel()

            await app.run_async(headless=True, auto_pilot=trigger_cancel)

    request = _make_interactive_request()
    task = asyncio.create_task(_run_interactive_with_interrupt_recovery(_App(), request))
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=4.0)

    assert calls == 2
    assert task.cancelled()


@pytest.mark.asyncio
async def test_double_ctrl_c_exits_with_prompt_exit_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    outcomes: list[BaseException | None] = [KeyboardInterrupt(), KeyboardInterrupt()]
    calls = 0

    class _App:
        async def interactive(self, **_kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            outcome = outcomes.pop(0)
            if outcome is not None:
                raise outcome

    request = _make_interactive_request()
    with pytest.raises(PromptExitError):
        await _run_interactive_with_interrupt_recovery(_App(), request)

    err = capsys.readouterr().err
    assert calls == 2
    assert "Interrupted operation; returning to fast-agent prompt." in err
    assert "Second Ctrl+C received; exiting fast-agent." in err


@pytest.mark.parametrize("one_shot", [False, True])
def test_run_request_ctrl_c_only_marks_repl_cancellation_recoverable(
    monkeypatch: pytest.MonkeyPatch, one_shot: bool
) -> None:
    seen_cancel_args: list[tuple[Any, ...]] = []
    request = _make_interactive_request()
    if one_shot:
        request = replace(request, message="hello", execution_mode=None)

    async def fake_run_agent_request(_req: AgentRunRequest) -> None:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError as exc:
            seen_cancel_args.append(exc.args)
            task = asyncio.current_task()
            if task is not None:
                while task.uncancel() > 0:
                    pass
            await asyncio.sleep(0)

    monkeypatch.setattr(
        "fast_agent.cli.runtime.agent_setup.run_agent_request", fake_run_agent_request
    )
    monkeypatch.setattr("fast_agent.cli.runtime.runner.capture_program_resume_token", lambda: None)
    monkeypatch.setattr("fast_agent.cli.runtime.runner.deactivate_program_resume", lambda: None)
    monkeypatch.setattr("fast_agent.cli.runtime.runner.release_agent", lambda: None)
    monkeypatch.setattr("fast_agent.cli.runtime.runner.configure_uvloop", lambda: None)

    original_run = __import__(
        "fast_agent.cli.runtime.runner", fromlist=["_run_task_with_optional_timeout"]
    )._run_task_with_optional_timeout
    raised_once = False

    def interrupt_once(
        loop: asyncio.AbstractEventLoop,
        main_task: asyncio.Task[None],
        timeout_seconds: int | None,
    ) -> None:
        nonlocal raised_once
        if not raised_once:
            raised_once = True
            loop.run_until_complete(asyncio.sleep(0))
            raise KeyboardInterrupt
        original_run(loop, main_task, timeout_seconds)

    monkeypatch.setattr(
        "fast_agent.cli.runtime.runner._run_task_with_optional_timeout",
        interrupt_once,
    )

    if one_shot:
        with pytest.raises(KeyboardInterrupt):
            run_request(request)
        assert seen_cancel_args == [()]
    else:
        run_request(request)
        assert seen_cancel_args == [(CTRL_C_CANCEL_MESSAGE,)]
