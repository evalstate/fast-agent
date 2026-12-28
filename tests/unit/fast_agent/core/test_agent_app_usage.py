from __future__ import annotations

import time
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
from fast_agent.ui.turn_usage_display import (
    TurnUsageDisplay,
    format_regular_turn_usage,
    format_regular_turn_usage_with_subagents,
    format_turn_usage,
)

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


def test_regular_agent_usage_displays_last_turn_when_no_turn_start_index() -> None:
    usage = UsageAccumulator()
    usage.add_turn(_turn(prompt_tokens=100, completion_tokens=20, tool_calls=1))
    app = AgentApp({"assistant": _agent(usage)})

    display = app._collect_agent_turn_usage(app["assistant"], None)

    assert display is not None
    output = format_regular_turn_usage(display)
    assert output == "[dim] ─ [/dim]1[dim] tool · [/dim]100[dim] in · [/dim]20[dim] out[/dim]"


def test_regular_agent_usage_displays_turn_delta_with_context_percentage() -> None:
    usage = UsageAccumulator()
    usage.add_turn(_turn(prompt_tokens=100, completion_tokens=20, tool_calls=1))
    usage.add_turn(_turn(prompt_tokens=50, completion_tokens=10, tool_calls=2))
    usage.set_context_window_size(200)
    app = AgentApp({"assistant": _agent(usage)})

    display = app._collect_agent_turn_usage(app["assistant"], 1)

    assert display is not None
    output = format_regular_turn_usage(display)
    assert output == (
        "[dim] ─ [/dim]2[dim] tools · [/dim]50[dim] in · [/dim]10[dim] out · ctx [/dim]30%"
    )


def test_regular_agent_usage_breaks_out_subagents_used_during_turn() -> None:
    usage = UsageAccumulator()
    subagents = UsageAccumulator()
    agent = _agent(usage)
    agent.subagent_usage_accumulator = subagents
    app = AgentApp({"assistant": agent})
    start = app._capture_turn_start_indices("assistant")

    child_turn = _turn(
        prompt_tokens=300,
        completion_tokens=20,
        tool_calls=2,
        cache_read=270,
    )
    subagents.add_turn(child_turn)
    usage.add_turn(child_turn.model_copy(deep=True))
    usage.add_turn(_turn(prompt_tokens=100, completion_tokens=10, tool_calls=1, cache_read=50))

    total = app._collect_agent_turn_usage(agent, start["assistant"])
    delegated = app._collect_subagent_turn_usage(
        agent,
        start["assistant::subagents"],
    )

    assert total is not None
    assert delegated is not None
    assert total.input_tokens == 400
    assert delegated.input_tokens == 300
    assert delegated.context_percentage is None
    lines = format_regular_turn_usage_with_subagents(total, delegated)
    assert lines[0].startswith("[dim] ─ [/dim]")
    assert "400[dim] in" in lines[0]
    assert lines[1].startswith("[dim]   ⑂ subagents [/dim]")
    assert "300[dim] in" in lines[1]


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
        show_usage=True,
    )
    await app._send_interactive_message(
        "quiet",
        "assistant",
        request_params=None,
        show_usage=False,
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

    class _InteractivePrompt:
        def __init__(self, **_kwargs) -> None:
            pass

        async def prompt_loop(self, *, send_func, **_kwargs) -> str:
            await send_func("before session", "assistant")
            session_manager.create_session()
            return await send_func("in session", "assistant")

    monkeypatch.setattr("fast_agent.ui.interactive_prompt.InteractivePrompt", _InteractivePrompt)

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

    class _InteractivePrompt:
        def __init__(self, **_kwargs) -> None:
            pass

        async def prompt_loop(self, *, send_func, **_kwargs) -> str:
            await send_func("before persisted session", "assistant")
            session_manager.create_session()
            return await send_func("after persisted session", "assistant")

    monkeypatch.setattr("fast_agent.ui.interactive_prompt.InteractivePrompt", _InteractivePrompt)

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
        show_usage=True,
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
            message, "assistant", request_params=None, show_usage=True
        )

    assert marker.read_text(encoding="utf-8").splitlines() == [
        "first|calling tool|<no text>|answer to first",
        "second|calling tool|<no text>|answer to second",
    ]


def test_regular_agent_usage_displays_cache_percentage_and_ttl() -> None:
    usage = UsageAccumulator()
    usage.add_turn(
        _turn(
            prompt_tokens=100,
            completion_tokens=20,
            cache_write=10,
            cache_read=5,
        )
    )
    usage.last_cache_activity_time = time.time()
    agent = _agent(usage)
    agent.llm = SimpleNamespace(resolved_model=SimpleNamespace(cache_ttl="5m"))
    app = AgentApp({"assistant": agent})

    display = app._collect_agent_turn_usage(app["assistant"], None)

    assert display is not None
    output = format_regular_turn_usage(display)
    assert "100[dim] in, [/dim]5%[dim] cached, [/dim]10[dim] cache write" in output
    assert "· cache ttl [/dim]" in output
    assert "^" not in output
    assert "*" not in output


def test_usage_display_omits_cache_percentage_when_provider_does_not_report_it() -> None:
    display = format_turn_usage(
        TurnUsageDisplay(
            input_tokens=100,
            output_tokens=20,
            tool_calls=0,
            cache_percentage=None,
            cache_write_tokens=None,
            context_percentage=None,
            cache_ttl=None,
        )
    )

    assert "cache" not in display


def test_usage_display_compacts_counts_at_one_million() -> None:
    display = format_turn_usage(
        TurnUsageDisplay(
            input_tokens=1_234_567,
            output_tokens=1_000_000,
            tool_calls=0,
            cache_percentage=None,
            cache_write_tokens=None,
            context_percentage=None,
            cache_ttl=None,
        )
    )

    assert display == "1.2M[dim] in · [/dim]1.0M[dim] out[/dim]"


def test_openai_responses_usage_displays_documented_minimum_cache_ttl() -> None:
    usage = UsageAccumulator()
    usage.add_turn(
        _turn(
            prompt_tokens=100,
            completion_tokens=20,
            cache_read=50,
            provider=Provider.RESPONSES,
            usage_schema=UsageSchema.OPENAI_RESPONSES,
            model="gpt-5.6",
        )
    )
    app = AgentApp({"assistant": _agent(usage)})

    display = app._collect_agent_turn_usage(app["assistant"], None)

    assert display is not None
    assert "cache ttl [/dim]30m+" in format_regular_turn_usage(display)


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


def test_older_openai_responses_usage_omits_org_dependent_cache_ttl() -> None:
    usage = UsageAccumulator()
    usage.add_turn(
        _turn(
            prompt_tokens=100,
            completion_tokens=20,
            cache_read=50,
            provider=Provider.RESPONSES,
            usage_schema=UsageSchema.OPENAI_RESPONSES,
            model="gpt-5.5",
        )
    )
    app = AgentApp({"assistant": _agent(usage)})

    display = app._collect_agent_turn_usage(app["assistant"], None)

    assert display is not None
    assert "cache ttl" not in format_regular_turn_usage(display)
