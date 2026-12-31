from __future__ import annotations

from typing import Any, cast

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.command_actions import PluginCommandActionSpec
from fast_agent.commands.results import CommandOutcome
from fast_agent.core.agent_app import AgentApp
from fast_agent.ui.command_payloads import ListSessionsCommand
from fast_agent.ui.prompt.turn_input_commands import (
    execute_concurrent_command,
    parse_concurrent_command,
)


@pytest.mark.parametrize(
    "text",
    [
        "/usage",
        "/mcp status",
        "/mcp cache",
        "/tools",
        "/tools cache status",
        "/mcp",
        "/skills",
        "/process",
        "/warm status",
        "/help",
        "/commands",
        "/history",
        "/system",
        "/markdown",
        "/environment",
        "/check",
        "/model status",
        "/prompts",
        "/session list",
        "/subagents list",
        "/subagents status",
        "/events",
        "/tasks",
        "/tasks list",
        "/tasks help",
        "/tasks wake task-1",
        "/tasks wake task-1 off",
        "/a2a status",
        "/a2a tasks",
    ],
)
def test_parse_concurrent_command_allows_readonly_slash_commands(text: str) -> None:
    assert parse_concurrent_command(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "hello world",
        "/clear",
        "/compact",
        "/mcp cache refresh",
        "/mcp cache clear docs",
        "/mcp cache mode ttl docs",
        "/tools cache refresh docs",
        "/tools cache clear",
        "/tools CACHE MODE bypass",
        "/model sonnet",
        "/session",
        "/session here sqlite",
        "/session new",
        "/session resume 1",
        "/rename Sprint Notes",
        "/warm 5",
        "/process attach 1",
        "/process kill 1",
        "/tasks status task-1",
        "/tasks input task-1",
        "/tasks cancel task-1",
        "/tasks wait task-1",
        "/tasks clear",
        "/prompt load foo",
        "@other",
        "#other ping",
        "!",
        "!   ",
        "!echo hi",
        "!!echo hi",
        "!!!echo hi",
    ],
)
def test_parse_concurrent_command_defers_shell_and_other_input(text: str) -> None:
    assert parse_concurrent_command(text) is None


_SESSION_BROWSER = PluginCommandActionSpec("session", "Browse sessions", "./browser.py:run")


@pytest.mark.parametrize("text", ["/session", "/session here sqlite"])
@pytest.mark.parametrize("plugin_scope", [None, "agent", "global", "other-agent"])
def test_parse_concurrent_session_only_defers_when_browser_is_available(
    text: str, plugin_scope: str | None
) -> None:
    browser_commands = {"session": _SESSION_BROWSER}
    provider = AgentApp(
        {
            "main": LlmAgent(
                AgentConfig(
                    name="main",
                    commands=browser_commands if plugin_scope == "agent" else None,
                )
            ),
            "other": LlmAgent(
                AgentConfig(
                    name="other",
                    commands=browser_commands if plugin_scope == "other-agent" else None,
                )
            ),
        },
        plugin_commands=browser_commands if plugin_scope == "global" else None,
    )

    parsed = parse_concurrent_command(text, prompt_provider=provider, agent_name="main")

    if plugin_scope in ("agent", "global"):
        assert parsed is None
    else:
        assert isinstance(parsed, ListSessionsCommand)
        assert parsed.show_help

    native_list = parse_concurrent_command(
        "/session list", prompt_provider=provider, agent_name="main"
    )
    assert native_list == ListSessionsCommand()


@pytest.mark.asyncio
async def test_concurrent_session_stays_native_if_browser_is_added_after_submit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = AgentApp({"main": LlmAgent(AgentConfig(name="main"))})
    native_list_calls: list[bool] = []

    async def fake_list_sessions(_context: object, *, show_help: bool) -> CommandOutcome:
        native_list_calls.append(show_help)
        return CommandOutcome()

    monkeypatch.setattr(
        "fast_agent.commands.handlers.sessions.handle_list_sessions",
        fake_list_sessions,
    )

    parsed = parse_concurrent_command("/session", prompt_provider=provider, agent_name="main")
    assert parsed is not None
    provider.set_plugin_commands({"session": _SESSION_BROWSER}, base_path=None)

    await execute_concurrent_command(
        parsed,
        raw_text="/session",
        prompt_prefix="❯",
        interactive_prompt=cast("Any", object()),
        prompt_provider=provider,
        agent_name="main",
        available_agents=["main"],
    )

    assert native_list_calls == [True]


@pytest.mark.asyncio
async def test_execute_concurrent_slash_command_dispatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    printed: list[str] = []
    dispatched: list[Any] = []

    monkeypatch.setattr(
        "fast_agent.ui.prompt.turn_input_commands.rich_print",
        lambda msg="": printed.append(str(msg)),
    )
    monkeypatch.setattr(
        "fast_agent.ui.prompt.special_commands.handle_special_commands",
        lambda parsed, _provider: parsed,
    )

    async def fake_dispatch(_prompt: Any, payload: Any, **_kwargs: Any) -> Any:
        dispatched.append(payload)
        return None

    monkeypatch.setattr(
        "fast_agent.ui.interactive.command_dispatch.dispatch_command_payload",
        fake_dispatch,
    )

    parsed = parse_concurrent_command("/usage")
    assert parsed is not None

    await execute_concurrent_command(
        parsed,
        raw_text="/usage",
        prompt_prefix="❯",
        interactive_prompt=cast("Any", object()),
        prompt_provider=cast("Any", object()),
        agent_name="agent",
        available_agents=["agent"],
    )

    assert len(dispatched) == 1
    assert any("/usage" in line for line in printed)
