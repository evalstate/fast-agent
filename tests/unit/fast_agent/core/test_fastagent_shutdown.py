import asyncio
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from fast_agent.core.exceptions import PromptExitError
from fast_agent.core.exit_status import ExitStatus, exit_status
from fast_agent.core.fastagent import FastAgent, RunSettings
from fast_agent.core.shutdown import ShutdownBudget

if TYPE_CHECKING:
    from fast_agent.interfaces import AgentProtocol


@pytest.fixture
def status() -> Iterator[ExitStatus]:
    report = ExitStatus(policy="fast")
    token = exit_status.set(report)
    try:
        yield report
    finally:
        exit_status.reset(token)


@pytest.fixture
def app(tmp_path: Path) -> FastAgent:
    fast = FastAgent("TestAgent", parse_cli_args=False, quiet=True, home=tmp_path)

    @fast.agent(name="main", model="passthrough", default=True)
    async def main() -> None:
        pass

    return fast


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_exit", [False, True], ids=["one-shot", "ctrl-d"])
async def test_harness_attests_runtime_after_cleanup(
    app: FastAgent, status: ExitStatus, prompt_exit: bool
) -> None:
    with pytest.raises(PromptExitError) if prompt_exit else nullcontext():
        async with app.harness() as harness:
            await harness.session()
            assert "runtime" not in status.completed
            if prompt_exit:
                raise PromptExitError("exit")

    assert not status.blockers
    assert "runtime" in status.completed


@pytest.mark.asyncio
async def test_harness_suppressed_close_failure_vetoes_fast_exit(
    app: FastAgent, status: ExitStatus, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail_close() -> None:
        raise OSError("close failed")

    async with app.harness() as harness:
        monkeypatch.setattr(harness.local, "close", fail_close)

    assert "harness.local.failed" in status.blockers
    assert "runtime" not in status.completed


@pytest.mark.asyncio
async def test_harness_suppressed_agent_failure_vetoes_fast_exit(
    app: FastAgent, status: ExitStatus, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail_shutdown() -> None:
        raise RuntimeError("shutdown failed")

    with pytest.raises(PromptExitError):
        async with app.harness() as harness:
            session = await harness.session()
            monkeypatch.setattr(session.agent_app["main"], "shutdown", fail_shutdown)
            raise PromptExitError("exit")

    assert "agent.shutdown.failed" in status.blockers
    assert "runtime" not in status.completed


@pytest.mark.asyncio
async def test_incomplete_budget_cannot_attest_runtime(status: ExitStatus) -> None:
    async def blocked_phase() -> None:
        await asyncio.Event().wait()

    budget = ShutdownBudget(0.02, reason="test")
    assert not await budget.run("blocked", blocked_phase)
    assert not await budget.run("later", blocked_phase)
    budget.complete()

    assert {"blocked.timed_out", "later.skipped"} <= status.blockers
    assert "runtime" not in status.completed


class _BlockingAgent:
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def shutdown(self) -> None:
        self.started.set()
        await asyncio.sleep(3600)


@pytest.mark.asyncio
async def test_finalize_run_limits_shutdown_time_after_exit_request(status: ExitStatus) -> None:
    fast = FastAgent("TestAgent", parse_cli_args=False)
    blocking_agent = _BlockingAgent()
    settings = RunSettings(
        quiet_mode=True,
        cli_model_override=None,
        no_home_mode=False,
        server_mode=False,
        transport=None,
        is_acp_server_mode=False,
        reload_enabled=False,
    )

    await asyncio.wait_for(
        fast._finalize_run(
            None,
            {"agent": cast("AgentProtocol", blocking_agent)},
            had_error=False,
            settings=settings,
            shutdown_timeout=0.01,
        ),
        timeout=0.2,
    )

    assert blocking_agent.started.is_set()
    assert "agents.timed_out" in status.blockers


@pytest.mark.asyncio
async def test_direct_run_treats_prompt_exit_as_clean_success(
    app: FastAgent, status: ExitStatus, monkeypatch: pytest.MonkeyPatch
) -> None:
    handled_errors: list[Exception] = []
    monkeypatch.setattr(app, "_handle_error", handled_errors.append)

    with pytest.raises(SystemExit) as exc_info:
        async with app.run():
            raise PromptExitError("exit")

    assert exc_info.value.code == 0
    assert handled_errors == []
    assert "runtime" not in status.completed
