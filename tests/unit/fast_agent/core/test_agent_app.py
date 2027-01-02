from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, create_autospec

import pytest

from fast_agent.agents.agent_types import AgentType
from fast_agent.core.agent_app import AgentApp

if TYPE_CHECKING:
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session import SessionManager


class _Agent:
    def __init__(self, name: str, *, default: bool = False) -> None:
        self.name = name
        self.config = SimpleNamespace(default=default)
        self.agent_type = AgentType.BASIC


@pytest.mark.asyncio
@pytest.mark.parametrize("persisted", [False, True])
async def test_interactive_failure_preserves_the_type_without_returning_a_reply(
    monkeypatch, persisted: bool
) -> None:
    app = AgentApp(agents={"main": cast("AgentProtocol", _Agent("main", default=True))})
    send = AsyncMock(side_effect=ValueError("   "))
    from fast_agent.core.harness import HarnessSession

    harness = create_autospec(HarnessSession, instance=True) if persisted else None
    if harness is not None:
        harness.send = send
    else:
        monkeypatch.setattr(app, "send", send)
    with pytest.raises(RuntimeError, match="ValueError"):
        await app._send_interactive_message(
            "hello", "main", request_params=None, record_turn=False, harness_session=harness
        )
    send.assert_awaited_once()


def test_get_default_agent_name_prefers_explicit_non_tool_default() -> None:
    app = AgentApp(
        agents={
            "tool": cast("AgentProtocol", _Agent("tool", default=True)),
            "main": cast("AgentProtocol", _Agent("main", default=True)),
            "other": cast("AgentProtocol", _Agent("other")),
        },
        tool_only_agents={"tool"},
    )

    assert app.get_default_agent_name() == "main"
    assert app._agent(None).name == "main"


def test_get_default_agent_name_falls_back_to_first_non_tool_agent() -> None:
    app = AgentApp(
        agents={
            "tool": cast("AgentProtocol", _Agent("tool")),
            "main": cast("AgentProtocol", _Agent("main")),
        },
        tool_only_agents={"tool"},
    )

    assert app.get_default_agent_name() == "main"
    assert app._agent(None).name == "main"


def test_visible_agent_names_can_include_targeted_tool_only_agent() -> None:
    app = AgentApp(
        agents={
            "tool": cast("AgentProtocol", _Agent("tool")),
            "main": cast("AgentProtocol", _Agent("main")),
        },
        tool_only_agents={"tool"},
    )

    assert app.visible_agent_names(force_include="tool") == ["tool", "main"]


def test_resolve_target_agent_name_prefers_explicit_name_over_default() -> None:
    app = AgentApp(
        agents={
            "main": cast("AgentProtocol", _Agent("main", default=True)),
            "other": cast("AgentProtocol", _Agent("other")),
        }
    )

    assert app.resolve_target_agent_name("other") == "other"
    assert app.resolve_target_agent_name() == "main"


def test_registered_agent_names_include_tool_only_agents() -> None:
    app = AgentApp(
        agents={
            "tool": cast("AgentProtocol", _Agent("tool")),
            "main": cast("AgentProtocol", _Agent("main")),
        },
        tool_only_agents={"tool"},
    )

    assert app.registered_agent_names() == ["tool", "main"]


def test_no_home_mode_defaults_false_and_can_be_updated() -> None:
    app = AgentApp(agents={"main": cast("AgentProtocol", _Agent("main"))})

    assert app.no_home_mode is False

    app.no_home_mode = True

    assert app.no_home_mode is True


@pytest.mark.asyncio
async def test_prompt_warns_and_delegates_to_interactive(monkeypatch) -> None:
    app = AgentApp(agents={"main": cast("AgentProtocol", _Agent("main", default=True))})

    interactive = AsyncMock(return_value="done")
    monkeypatch.setattr(app, "interactive", interactive)
    with pytest.warns(
        DeprecationWarning,
        match=r"AgentApp\.prompt\(\) is deprecated; use interactive\(\) instead",
    ):
        result = await app.prompt(agent_name="main", default_prompt="hello")

    assert result == "done"
    interactive.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [False, True])
async def test_interactive_uses_startup_config_for_renderer(monkeypatch, configured: bool) -> None:
    from fast_agent.config import Settings, TUISettings

    bound_settings = (
        Settings(tui=TUISettings(live_mode="scrollback", detail="calm"))
        if configured
        else Settings()
    )
    agent = _Agent("main", default=True)
    monkeypatch.setattr(agent, "context", SimpleNamespace(config=bound_settings), raising=False)
    app = AgentApp(agents={"main": cast("AgentProtocol", agent)})
    monkeypatch.setattr("fast_agent.config.get_settings", lambda: Settings(tui=TUISettings()))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setenv("TERM", "xterm-256color")

    async def run_live(*, live_mode: str, settings: Settings, **_kwargs) -> str:
        assert settings is bound_settings
        return live_mode

    monkeypatch.setattr("fast_agent.ui.live.runner.run_live_interactive", run_live)

    assert await app.interactive() == ("scrollback" if configured else "fullscreen")
    assert await app.interactive(live_mode="fullscreen") == "fullscreen"


@pytest.mark.asyncio
@pytest.mark.parametrize("stdin_isatty,term", [(False, "xterm"), (True, "dumb")])
async def test_interactive_plain_fallback_and_explicit_live_requirement(
    monkeypatch, stdin_isatty: bool, term: str
) -> None:
    from fast_agent.config import Settings

    app = AgentApp(agents={"main": cast("AgentProtocol", _Agent("main", default=True))})
    monkeypatch.setattr("fast_agent.config.get_settings", Settings)
    monkeypatch.setattr("sys.stdin.isatty", lambda: stdin_isatty)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setenv("TERM", term)
    runner = AsyncMock(return_value="done")
    monkeypatch.setattr("fast_agent.ui.live.runner.run_live_interactive", runner)
    assert await app.interactive() == "done"
    assert runner.await_args is not None and runner.await_args.kwargs["plain"]
    with pytest.raises(ValueError, match="requires a non-dumb TTY"):
        await app.interactive(live=True)
    with pytest.raises(ValueError, match="requires a non-dumb TTY"):
        await app.interactive(live_mode="scrollback")


@pytest.mark.asyncio
async def test_prompt_records_and_reports_user_text_before_sending(monkeypatch) -> None:
    events: list[tuple[str, object]] = []
    agent = cast("AgentProtocol", _Agent("main", default=True))
    app = AgentApp(agents={"main": agent})
    session = SimpleNamespace(
        session_id="session-id",
        set_last_user_prompt=lambda prompt: (
            events.append(("prompt", prompt)),
            "latest prompt",
        )[1],
    )
    manager = SimpleNamespace(current_session=session)

    async def run_live(*, send_func, **_kwargs):
        return await send_func(" latest\nprompt ", "main")

    async def send_message(*_args, **_kwargs) -> str:
        events.append(("send", "latest prompt"))
        return "done"

    monkeypatch.setattr(
        "fast_agent.ui.live.runner.run_live_interactive",
        run_live,
    )
    monkeypatch.setattr(app, "_send_interactive_message", AsyncMock(side_effect=send_message))
    monkeypatch.setattr(
        "fast_agent.integrations.herdr_session.report_session",
        lambda reported_session, *, agent: events.append(("report", (reported_session, agent))),
    )

    result = await app.interactive(session_manager=cast("SessionManager", manager))

    assert result == "done"
    assert events == [
        ("prompt", " latest\nprompt "),
        ("report", (session, agent)),
        ("send", "latest prompt"),
        ("report", (session, agent)),
    ]
