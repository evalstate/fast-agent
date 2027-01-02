from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, create_autospec

import pytest
from mcp_types import CallToolResult

from fast_agent.agents.agent_types import AgentConfig, AgentType
from fast_agent.agents.workflow.parallel_agent import ParallelAgent
from fast_agent.core.agent_app import AgentApp
from fast_agent.core.harness import HarnessSession
from fast_agent.integrations import herdr_lifecycle
from fast_agent.llm.prompt_cache import uses_openai_minimum_cache_ttl
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageAccumulator,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.plugins.models import PluginPostUserTurnSpec
from fast_agent.session import SessionManager

if TYPE_CHECKING:
    from pathlib import Path


def _turn(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    tool_calls: int = 0,
    cache_read: int | None = None,
    cache_write: int | None = None,
    provider: Provider = Provider.OPENAI,
    usage_schema: UsageSchema = UsageSchema.OPENAI_CHAT,
    model: str = "gpt-test",
) -> TurnUsage:
    return TurnUsage(
        provider=provider,
        usage_schema=usage_schema,
        model=model,
        prompt=PromptTokenUsage(
            total=prompt_tokens,
            cache_read=cache_read,
            cache_write=cache_write,
        ),
        completion=CompletionTokenUsage(total=completion_tokens),
        tool_calls=tool_calls,
    )


def _agent(usage_accumulator: UsageAccumulator):
    return SimpleNamespace(
        name="assistant", usage_accumulator=usage_accumulator, message_history=[]
    )


def test_plugin_usage_uses_parent_total_without_double_counting_subagents() -> None:
    usage = UsageAccumulator()
    subagents = UsageAccumulator()
    agent = _agent(usage)
    agent.subagent_usage_accumulator = subagents
    app = AgentApp({"assistant": agent})
    start = app._capture_turn_start_indices("assistant")
    child = _turn(prompt_tokens=300, completion_tokens=20)
    subagents.add_turn(child)
    usage.add_turn(child.model_copy(deep=True))
    usage.add_turn(_turn(prompt_tokens=100, completion_tokens=10))

    turn, session = app._collect_plugin_usage(agent, start)

    assert len(turn) == 2
    assert len(session) == 2
    assert sum(item.prompt.total or 0 for item in turn) == 400

    completed = app.complete_user_turn("assistant", start)

    assert completed is not None
    assert len(completed.attempts) == 2
    assert len(completed.ledgers) == 1
    assert completed.ledgers[0].label == "subagents"
    assert len(completed.ledgers[0].attempts) == 1


def test_plugin_usage_collects_parallel_turn_and_session_attempts() -> None:
    children = []
    for name in ("first", "second", "fan-in"):
        usage = UsageAccumulator()
        usage.add_turn(_turn(prompt_tokens=10, completion_tokens=1))
        child = _agent(usage)
        child.name = name
        children.append(child)
    parallel = ParallelAgent(
        AgentConfig("parallel"),
        children[2],
        children[:2],
    )
    app = AgentApp({"parallel": parallel})
    start = app._capture_turn_start_indices("parallel")
    for child in children:
        child.usage_accumulator.add_turn(_turn(prompt_tokens=20, completion_tokens=2))

    turn, session = app._collect_plugin_usage(parallel, start)

    assert len(turn) == 3
    assert len(session) == 6
    assert sum(item.prompt.total or 0 for item in turn) == 60

    completed = app.complete_user_turn("parallel", start)

    assert completed is not None
    assert len(completed.attempts) == 3
    assert [ledger.label for ledger in completed.ledgers] == ["first", "second", "fan-in"]
    assert all(len(ledger.attempts) == 1 for ledger in completed.ledgers)


@pytest.mark.asyncio
async def test_interactive_send_runs_post_user_turn_plugin_once_and_quiet_send_skips_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = tmp_path / "calls.txt"
    hook = tmp_path / "hook.py"
    hook.write_text(
        "from fast_agent.plugins import PluginPostUserTurnOutput\n"
        "\n"
        "def display(ctx):\n"
        f"    with open({marker.as_posix()!r}, 'a', encoding='utf-8') as stream:\n"
        "        stream.write(f'{len(ctx.turn_usage)}:{len(ctx.session_usage)}\\n')\n"
        "    return PluginPostUserTurnOutput(session_usage='$0.0123')\n",
        encoding="utf-8",
    )
    reported_usage: list[str] = []
    monkeypatch.setattr(
        herdr_lifecycle,
        "report_session_usage",
        reported_usage.append,
    )

    usage = UsageAccumulator()
    usage_agent = _agent(usage)

    app = AgentApp(
        {"assistant": usage_agent},
        plugin_post_user_turn=[
            PluginPostUserTurnSpec("marker", f"{hook}:display"),
        ],
    )

    async def send(_message, _request_params) -> str:
        usage.add_turn(_turn(prompt_tokens=10, completion_tokens=1))
        return "done"

    usage_agent.send = send

    await app._send_interactive_message(
        "shown",
        "assistant",
        request_params=None,
        record_turn=True,
    )
    await app._send_interactive_message(
        "quiet",
        "assistant",
        request_params=None,
        record_turn=False,
    )

    assert marker.read_text(encoding="utf-8") == "1:1\n"
    assert len(app.user_turn_usage) == 1
    assert reported_usage == ["$0.0123"]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_harness", [False, True], ids=["direct", "harness"])
async def test_interactive_post_user_turn_plugin_receives_active_session_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_harness: bool,
) -> None:
    hook = tmp_path / "hook.py"
    hook.write_text(
        "def display(ctx):\n    return ctx.session_id or 'no session'\n",
        encoding="utf-8",
    )
    agent = _agent(UsageAccumulator())
    agent.agent_type = AgentType.BASIC
    agent.send = AsyncMock(return_value="done")
    app = AgentApp(
        {"assistant": agent},
        plugin_post_user_turn=[PluginPostUserTurnSpec("session", f"{hook}:display")],
    )
    harness = create_autospec(HarnessSession, instance=True) if use_harness else None
    if harness is not None:
        harness.send.return_value = "done"
        harness.session_manager = None
        harness.id = ""

    displayed: list[str] = []
    monkeypatch.setattr(
        "fast_agent.ui.turn_usage_display.display_plugin_post_user_turn", displayed.append
    )
    monkeypatch.setattr(
        "fast_agent.integrations.herdr_session.report_session", lambda *a, **kw: None
    )
    session_manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent")

    async def run_live(*, send_func, **_kwargs) -> str:
        await send_func("before session", "assistant")
        session_manager.create_session()
        return await send_func("in session", "assistant")

    monkeypatch.setattr("fast_agent.ui.live.runner.run_live_interactive", run_live)

    try:
        result = await app.interactive(
            agent_name="assistant", session_manager=session_manager, harness_session=harness
        )
        session = session_manager.current_session
        assert session is not None
        assert result == "done"
        assert displayed == ["no session", session.session_id]
    finally:
        session_manager.close()


@pytest.mark.asyncio
async def test_interactive_post_user_turn_plugin_falls_back_to_harness_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hook = tmp_path / "hook.py"
    hook.write_text(
        "def display(ctx):\n    return ctx.session_id or 'no session'\n",
        encoding="utf-8",
    )
    agent = _agent(UsageAccumulator())
    agent.agent_type = AgentType.BASIC
    agent.send = AsyncMock(return_value="done")
    app = AgentApp(
        {"assistant": agent},
        plugin_post_user_turn=[PluginPostUserTurnSpec("session", f"{hook}:display")],
    )
    session_manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent")
    harness = create_autospec(HarnessSession, instance=True)
    harness.send.return_value = "done"
    harness.id = "harness-transient-id"
    harness.session_manager = session_manager

    displayed: list[str] = []
    monkeypatch.setattr(
        "fast_agent.ui.turn_usage_display.display_plugin_post_user_turn", displayed.append
    )
    monkeypatch.setattr(
        "fast_agent.integrations.herdr_session.report_session", lambda *a, **kw: None
    )

    async def run_live(*, send_func, **_kwargs) -> str:
        await send_func("before persisted session", "assistant")
        session_manager.create_session()
        return await send_func("after persisted session", "assistant")

    monkeypatch.setattr("fast_agent.ui.live.runner.run_live_interactive", run_live)

    try:
        result = await app.interactive(agent_name="assistant", harness_session=harness)
        session = session_manager.current_session
        assert session is not None
        assert result == "done"
        assert displayed == ["harness-transient-id", session.session_id]
    finally:
        session_manager.close()


@pytest.mark.asyncio
async def test_interactive_send_renders_post_user_turn_plugin_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.command_actions import PluginCommandActionImage
    from fast_agent.config import Settings, TerminalImageSettings
    from fast_agent.ui import turn_usage_display

    image_path = tmp_path / "diagram.png"
    image_path.write_bytes(b"fake-png")
    hook = tmp_path / "hook.py"
    hook.write_text(
        "from fast_agent.command_actions import PluginCommandActionImage\n"
        "from fast_agent.plugins import PluginPostUserTurnOutput\n"
        "\n"
        "def display(ctx):\n"
        "    return PluginPostUserTurnOutput(\n"
        f"        images=(PluginCommandActionImage(source={image_path.as_posix()!r}, label='Diagram'),),\n"
        "    )\n",
        encoding="utf-8",
    )
    captured: list[tuple[list[PluginCommandActionImage], TerminalImageSettings | None]] = []

    def fake_display_images(images, *, settings):
        captured.append((list(images), settings))

    monkeypatch.setattr(
        turn_usage_display,
        "display_plugin_post_user_turn_images",
        fake_display_images,
    )

    settings = Settings()
    settings.logger.terminal_images = TerminalImageSettings(backend="kitty")
    usage = UsageAccumulator()
    usage_agent = _agent(usage)
    usage_agent.context = SimpleNamespace(config=settings)

    app = AgentApp(
        {"assistant": usage_agent},
        plugin_post_user_turn=[
            PluginPostUserTurnSpec("mermaid", f"{hook}:display"),
        ],
    )

    async def send(_message, _request_params) -> str:
        usage.add_turn(_turn(prompt_tokens=10, completion_tokens=1))
        return "done"

    usage_agent.send = send

    await app._send_interactive_message(
        "draw",
        "assistant",
        request_params=None,
        record_turn=True,
    )

    assert len(captured) == 1
    images, passed_settings = captured[0]
    assert images == [PluginCommandActionImage(source=image_path.as_posix(), label="Diagram")]
    assert passed_settings is not None and passed_settings.backend == "kitty"


@pytest.mark.asyncio
async def test_post_user_turn_plugin_receives_only_the_completed_turn_messages(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "turns.txt"
    hook = tmp_path / "hook.py"
    hook.write_text(
        "def display(ctx):\n"
        f"    with open({marker.as_posix()!r}, 'a', encoding='utf-8') as stream:\n"
        "        texts = [message.first_text() for message in ctx.turn_messages]\n"
        "        stream.write('|'.join(texts) + '\\n')\n",
        encoding="utf-8",
    )
    usage = UsageAccumulator()
    agent = _agent(usage)
    app = AgentApp(
        {"assistant": agent},
        plugin_post_user_turn=[PluginPostUserTurnSpec("marker", f"{hook}:display")],
    )

    async def send(message, _request_params) -> str:
        usage.add_turn(_turn(prompt_tokens=10, completion_tokens=1))
        agent.message_history += [
            Prompt.user(message),
            Prompt.assistant("calling tool"),
            PromptMessageExtended(role="user", tool_results={"call-1": CallToolResult(content=[])}),
            Prompt.assistant(f"answer to {message}"),
        ]
        return "done"

    agent.send = send

    for message in ("first", "second"):
        await app._send_interactive_message(
            message, "assistant", request_params=None, record_turn=True
        )

    assert marker.read_text(encoding="utf-8").splitlines() == [
        "first|calling tool|<no text>|answer to first",
        "second|calling tool|<no text>|answer to second",
    ]


@pytest.mark.parametrize(
    ("model", "uses_minimum_ttl"),
    [
        ("gpt-5.5", False),
        ("gpt-5.6-mini", True),
        ("gpt-6", True),
    ],
)
def test_openai_minimum_cache_ttl_model_range(
    model: str,
    uses_minimum_ttl: bool,
) -> None:
    assert uses_openai_minimum_cache_ttl(model) is uses_minimum_ttl
