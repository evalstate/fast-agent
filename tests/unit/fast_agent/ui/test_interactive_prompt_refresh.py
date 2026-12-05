from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.ui import enhanced_prompt
from tests.unit.fast_agent.ui._interactive_prompt_stubs import (
    StubAgent,
    StubAgentApp,
    patch_prompt_inputs,
    run_prompt_loop,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def _add_sizer(app: StubAgentApp) -> bool:
    app._agents["sizer"] = StubAgent(name="sizer")
    return True


def _remove_sizer(app: StubAgentApp) -> bool:
    app._agents.pop("sizer", None)
    return True


def _noop_change(_app: StubAgentApp) -> bool:
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "initial_agents",
        "tool_only",
        "on_refresh",
        "default_agent",
        "pinned_agent",
        "expected_available",
    ),
    [
        pytest.param(
            ["vertex-rag"],
            (),
            _add_sizer,
            "vertex-rag",
            None,
            {"vertex-rag", "sizer"},
            id="adds-discovered-agent",
        ),
        pytest.param(
            ["vertex-rag", "sizer"],
            (),
            _remove_sizer,
            "vertex-rag",
            None,
            {"vertex-rag"},
            id="prunes-removed-agent",
        ),
        pytest.param(
            ["tool-only", "vertex-rag"],
            ("tool-only",),
            _noop_change,
            "tool-only",
            "tool-only",
            {"tool-only", "vertex-rag"},
            id="preserves-pinned-tool-only-agent",
        ),
    ],
)
async def test_prompt_loop_refresh_updates_available_agents(
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    initial_agents: list[str],
    tool_only: tuple[str, ...],
    on_refresh: Callable[[StubAgentApp], bool],
    default_agent: str,
    pinned_agent: str | None,
    expected_available: set[str],
) -> None:
    patch_prompt_inputs(monkeypatch, ["STOP"])
    agent_app = StubAgentApp(initial_agents, tool_only=tool_only, on_refresh=on_refresh)

    await run_prompt_loop(
        agent_app,
        default_agent=default_agent,
        available_agents=initial_agents,
        pinned_agent=pinned_agent,
    )

    capsys.readouterr()
    assert enhanced_prompt.available_agents == expected_available
