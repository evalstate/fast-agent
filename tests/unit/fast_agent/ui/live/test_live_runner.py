"""End-to-end integration tests for `run_live_interactive` (`runner.py`) across stream & workbench modes."""

from __future__ import annotations

import asyncio
import io
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace
from typing import Any

import pytest

from fast_agent.human_input.elicitation_handler import elicitation_input_callback
from fast_agent.human_input.types import HumanInputRequest
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    InferenceTiming,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)
from fast_agent.ui.console_display import ConsoleDisplay
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.runner import (
    _attach_live_display_to_agents,
    _drain_queued_startup_notices,
    _record_turn_usage_hops,
    _restore_agent_displays,
)


def _make_fake_agent(name: str = "coder") -> Any:
    orig_agent_display = ConsoleDisplay()
    orig_llm_display = ConsoleDisplay()
    usage_acc = SimpleNamespace(
        turns=[],
        context_usage_percentage=22.5,
        context_window_size=200_000,
    )
    llm = SimpleNamespace(
        display=orig_llm_display,
        model_name="claude-sonnet-4-5",
        provider=Provider.ANTHROPIC,
        reasoning_effort="medium",
        service_tier=None,
        usage_accumulator=usage_acc,
    )
    agent = SimpleNamespace(
        name=name,
        display=orig_agent_display,
        llm=llm,
        usage_accumulator=usage_acc,
        message_history=[],
    )
    return agent


@pytest.mark.asyncio
async def test_plain_session_prints_each_reply_and_recovers_after_error(
    monkeypatch, capsys
) -> None:
    from fast_agent.ui.live.runner import run_live_interactive
    from fast_agent.ui.progress.display import RichProgressDisplay

    progress = RichProgressDisplay()
    progress.stop()
    monkeypatch.setattr("fast_agent.ui.live.runner.progress_display", progress)
    agent = _make_fake_agent()
    original_display = agent.display
    provider = SimpleNamespace(registered_agents=lambda: {"coder": agent}, _agent=lambda n: agent)
    monkeypatch.setattr(
        sys, "stdin", io.StringIO("fail\nexample\nsecond\nsecond\n/exit\nignored\n")
    )

    async def send(message: str, name: str) -> str:
        assert name == "coder"
        assert agent.display is original_display
        if message == "fail":
            raise RuntimeError("provider unavailable")
        if message == "example":
            return "▲ **System Error:** sample text"
        return f"received {message}"

    result = await run_live_interactive(
        prompt_provider=provider,
        send_func=send,
        default_agent="coder",
        available_agents=["coder"],
        plain=True,
        default_prompt="first",
    )
    output = capsys.readouterr()
    assert result == "received second"
    assert (
        output.out
        == "received first\n▲ **System Error:** sample text\nreceived second\nreceived second\n"
    )
    assert output.err == "provider unavailable\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("line", "target"),
    [("Summarize this\n", "coder"), ("@other Summarize this\n", "other"), ("", None)],
    ids=["prompt", "switch-and-prompt", "eof"],
)
async def test_plain_wake_keeps_pending_read_and_attachments(
    monkeypatch: pytest.MonkeyPatch, tmp_path, line: str, target: str | None
) -> None:
    from fast_agent.mcp.background_wake import BackgroundWake
    from fast_agent.mcp.prompt import Prompt
    from fast_agent.ui.live import plain, runner
    from tests.unit.fast_agent.mcp.test_background_wake import _FakeWakeSource

    monkeypatch.chdir(tmp_path)
    (tmp_path / "document.txt").write_text("staged data", encoding="utf-8")
    agent = _make_fake_agent()
    agent.background_wake = BackgroundWake()
    source = _FakeWakeSource("event", "test")
    agent.background_wake.register_source(source)
    agents = {"coder": agent, "other": _make_fake_agent("other")}
    provider = SimpleNamespace(registered_agents=lambda: agents, _agent=agents.get)
    wake = Prompt.user("wake up")
    sending = asyncio.Event()
    sent = []
    reads = 0

    async def read() -> str:
        nonlocal reads
        reads += 1
        if reads > 1:
            return ""
        source.trigger(wake)
        await sending.wait()
        return line

    async def send(message: Any, name: str) -> str:
        sent.append((name, message))
        sending.set()
        await asyncio.sleep(0)  # Let the pending read finish during the wake turn.
        return "ok"

    monkeypatch.setattr(plain, "_read_plain_line", read)
    async with asyncio.timeout(3):
        await runner.run_live_interactive(
            prompt_provider=provider,
            send_func=send,
            default_agent="coder",
            default_prompt="/attach document.txt",
            available_agents=list(agents),
            plain=True,
        )

    assert sent[0] == ("coder", wake)
    assert reads == len(sent) == (2 if target else 1)
    if target:
        assert sent[1][0] == target
        text, attachment = sent[1][1].content
        assert text.text == "Summarize this"
        assert attachment.resource.text == "staged data"
    assert agent.background_wake.consecutive_wakes == (0 if target == "coder" else 1)


@pytest.mark.asyncio
async def test_plain_interrupt_reuses_blocking_pipe_read(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from fast_agent.ui.live.runner import run_live_interactive

    agent = _make_fake_agent()
    provider = SimpleNamespace(registered_agents=lambda: {"coder": agent}, _agent=lambda n: agent)
    loop = asyncio.get_running_loop()
    blocked = asyncio.Event()
    resume = threading.Event()
    sent = []

    class Pipe(io.StringIO):
        def readline(self, size: int = -1) -> str:
            value = super().readline(size)
            loop.call_soon_threadsafe(blocked.set)
            resume.wait(timeout=3)
            return value

    monkeypatch.setattr(sys, "stdin", Pipe("next line\n"))

    async def send(message: str, name: str) -> str:
        sent.append(message)
        return "ok"

    async def run() -> str:
        return await run_live_interactive(
            prompt_provider=provider,
            send_func=send,
            default_agent="coder",
            available_agents=["coder"],
            plain=True,
        )

    # The CLI restarts the session on the same task after a single Ctrl+C.
    async def restart() -> None:
        try:
            await run()
        except asyncio.CancelledError:
            resume.set()
            await run()

    async with asyncio.timeout(5):
        task = asyncio.create_task(restart())
        await blocked.wait()
        task.cancel()
        await task
    assert sent == ["next line"]


@pytest.mark.asyncio
async def test_plain_startup_warnings_precede_input_and_survive_eof(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from fast_agent.ui import startup_notices
    from fast_agent.ui.live.runner import run_live_interactive

    monkeypatch.setattr(startup_notices, "_startup_notices", [])
    startup_notices.queue_startup_notice("ordinary startup info")
    startup_notices.queue_startup_warning("Missing directory:\n - [literal]path")
    agent = _make_fake_agent()
    agent.warnings = ["[yellow]Agent warning[/yellow]"]
    provider = SimpleNamespace(registered_agents=lambda: {"coder": agent}, _agent=lambda n: agent)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    async def unexpected_send(message: Any, name: str) -> str:
        pytest.fail("Unexpected turn at EOF")

    await run_live_interactive(
        prompt_provider=provider,
        send_func=unexpected_send,
        default_agent="coder",
        available_agents=["coder"],
        plain=True,
    )
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "Missing directory:\n - [literal]path\nAgent warning\n"


def test_scrollback_completions_do_not_load_prompt_toolkit() -> None:
    # A fresh interpreter makes this independent of other tests importing standalone pickers.
    script = dedent("""\
        import asyncio
        import io
        import os
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        from fast_agent.config import Settings
        from fast_agent.ui.live import runner
        from fast_agent.ui.live.stream_session import StreamSession
        from fast_agent.ui.prompt.completion_adapter import CompletionQuery

        async def exit_stream(self):
            commands, _ = self._completion_adapter.query(CompletionQuery("/hel"))
            assert any(c.text == "/help " and c.start == 0 and c.end == 4 for c in commands)
            mentions, _ = self._completion_adapter.query(CompletionQuery("send @te"))
            assert any(c.text == "test" and c.start == 6 and c.end == 8 for c in mentions)
            assert self.store.world.exec_cwd == os.getcwd()
            return "ctrl_d"

        async def send(*args):
            raise AssertionError("No turn should be sent")

        tty = io.StringIO()
        tty.isatty = lambda: True
        session = SimpleNamespace(
            session_id="test-session",
            snapshot=SimpleNamespace(schema_version=9, metadata=SimpleNamespace(title=None)),
            has_persisted_content=lambda: True,
        )
        with (
            patch.object(sys, "stdout", tty),
            patch.dict(os.environ, {"TERM": "xterm-256color"}),
            patch.object(runner, "prepare_live_terminal"),
            patch.object(StreamSession, "run", exit_stream),
        ):
            asyncio.run(runner.run_live_interactive(
                prompt_provider=SimpleNamespace(_agent=lambda name: None),
                send_func=send,
                default_agent="test",
                available_agents=["test"],
                live_mode="scrollback",
                session_manager=SimpleNamespace(current_session=session),
                settings=Settings(_env_file=None),
            ))

        assert "prompt_toolkit" not in sys.modules
        assert "Ctrl+D received; exiting fast-agent session." in tty.getvalue()
        assert "fast-agent --resume test-session" in tty.getvalue()
        """)
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False, timeout=30
    )
    assert proc.returncode == 0, proc.stderr


def test_live_startup_drains_notices_queued_by_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_agent.ui import startup_notices

    monkeypatch.setattr(startup_notices, "_startup_notices", [])
    startup_notices.queue_startup_notice("[cyan]Restored session[/cyan]")
    startup_notices.queue_startup_notice(
        "fast-agent 1.2.3 is available (uv tool upgrade fast-agent)"
    )
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    _drain_queued_startup_notices(reducer)
    _drain_queued_startup_notices(reducer)

    assert store.world.latest_version == "1.2.3"
    assert store.world.update_command == "uv tool upgrade fast-agent"
    assert len(store.pre_turn_notices) == 1
    assert store.pre_turn_notices[0].message == "Restored session"
    assert store.pre_turn_notices[0].count == 1
    assert startup_notices._startup_notices == []


@pytest.mark.asyncio
async def test_styled_startup_line_matches_command_output_without_dismissing_splash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rich.text import Text

    from fast_agent.commands.results import CommandMessage
    from fast_agent.ui import startup_notices
    from fast_agent.ui.live.command_io import LiveCommandIO
    from fast_agent.ui.live.renderers import render_item_parts
    from fast_agent.ui.live.widgets import ChromeStatic, PayloadStatic
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    summary = Text.assemble("clocks", (" connected · ", "dim"), ("38", "bold bright_cyan"))
    monkeypatch.setattr(startup_notices, "_startup_notices", [summary])
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    _drain_queued_startup_notices(reducer)
    assert store.show_startup_screen
    [notice] = store.pre_turn_notices

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        banner = app.query_one("#startup-screen")
        header = app.query_one("#whisper-header", ChromeStatic)
        assert header.content_region.x == 0
        assert header.region.y == banner.region.bottom + 1

        await LiveCommandIO(store=store, reducer=reducer).emit(CommandMessage(text=summary))
        await pilot.pause()
        assert not app.query("#startup-screen")
        command_body = app.query_one("#prose-segments PayloadStatic", PayloadStatic)
        assert header.content_region.x == command_body.content_region.x == 0
        assert header.render() == command_body.render()

    [command] = store.turns[-1].items
    [expected] = render_item_parts(command, cols=80)
    [scrollback] = render_item_parts(notice, cols=80)
    assert scrollback.text == expected.text
    assert scrollback.text.plain == summary.plain


def test_attach_and_restore_displays_covers_agent_and_llm() -> None:
    agent = _make_fake_agent()
    orig_a = agent.display
    orig_l = agent.llm.display
    provider = SimpleNamespace(registered_agents=lambda: {"coder": agent}, _agent=lambda n: agent)

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    live_display = LiveDisplay(store, reducer)

    saved = _attach_live_display_to_agents(provider, live_display)
    assert agent.display is live_display
    assert agent.llm.display is live_display

    # Also verify hot-reloaded agent rebind preserves and restores both old & new agents!
    from fast_agent.ui.live.runner import _rebind_agent_display

    reloaded_agent = _make_fake_agent("coder")
    orig_a2 = reloaded_agent.display
    orig_l2 = reloaded_agent.llm.display
    provider2 = SimpleNamespace(_agent=lambda n: reloaded_agent)
    _rebind_agent_display(provider2, "coder", live_display, saved)
    assert reloaded_agent.display is live_display
    assert reloaded_agent.llm.display is live_display

    # Also verify `/model` replacing `agent.llm` on an already-tracked agent snapshots & restores the new LLM!
    swapped_llm_display = ConsoleDisplay()
    swapped_llm = SimpleNamespace(
        display=swapped_llm_display,
        model_name="gpt-5",
        provider=Provider.OPENAI,
    )
    agent.llm = swapped_llm
    _rebind_agent_display(provider, "coder", live_display, saved)
    assert swapped_llm.display is live_display

    _restore_agent_displays(saved)
    assert agent.display is orig_a
    assert orig_l is not live_display
    assert swapped_llm.display is swapped_llm_display
    assert reloaded_agent.display is orig_a2
    assert reloaded_agent.llm.display is orig_l2


def test_record_turn_usage_hops_projects_provider_telemetry_and_cache_bust() -> None:
    agent = _make_fake_agent()
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    # Turn 1: high cache hit (90% on 10,000 input tokens)
    reducer.begin_turn("Analyze repo", agent_name="coder")
    agent.usage_accumulator.turns.append(
        TurnUsage(
            provider=Provider.ANTHROPIC,
            usage_schema=UsageSchema.ANTHROPIC,
            model="claude-sonnet-4-5",
            prompt=PromptTokenUsage(total=10_000, uncached=1_000, cache_read=9_000, cache_write=0),
            completion=CompletionTokenUsage(total=500, reasoning=100),
            cost_usd=0.015,
            timing=InferenceTiming(duration_ms=2200.0, ttft_ms=200.0),
        )
    )
    _record_turn_usage_hops(reducer, agent, agent_name="coder", start_offset=0)
    receipt1 = reducer.end_turn()
    assert receipt1 is not None
    assert receipt1.input_tokens == 10_000
    assert receipt1.cached_input_tokens == 9_000
    assert receipt1.cache_hit_pct == pytest.approx(90.0)
    assert receipt1.cache_busted is False
    assert receipt1.output_tok_per_s == pytest.approx(250.0)  # 500 / (2.2 - 0.2)

    # Turn 2: sudden cache drop (90% -> 10% on 12,000 tokens) triggers cache_busted alert!
    reducer.begin_turn("Continue", agent_name="coder")
    agent.usage_accumulator.turns.append(
        TurnUsage(
            provider=Provider.ANTHROPIC,
            usage_schema=UsageSchema.ANTHROPIC,
            model="claude-sonnet-4-5",
            prompt=PromptTokenUsage(total=12_000, uncached=10_800, cache_read=1_200, cache_write=0),
            completion=CompletionTokenUsage(total=300, reasoning=0),
            cost_usd=0.042,
            timing=InferenceTiming(duration_ms=1500.0, ttft_ms=300.0),
        )
    )
    _record_turn_usage_hops(reducer, agent, agent_name="coder", start_offset=1)
    receipt2 = reducer.end_turn()
    assert receipt2 is not None
    assert receipt2.cache_busted is True
    assert store.turns[-1].hops[0].cache_busted is True


@pytest.mark.asyncio
async def test_stream_mode_runner_executes_ptc_and_elicitation_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive StreamSession + LiveDisplay + Elicitation + PTC cell through runner plumbing."""
    from fast_agent.ui.live import runner as runner_mod
    from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
    from fast_agent.ui.live.stream_session import StreamSession

    class _FakeTtyOut(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty_out = _FakeTtyOut()
    monkeypatch.setattr("sys.stdout", tty_out)
    monkeypatch.setenv("TERM", "xterm-256color")

    agent = _make_fake_agent("coder")
    provider = SimpleNamespace(
        registered_agents=lambda: {"coder": agent},
        _agent=lambda n: agent,
        visible_agent_names=lambda **_: ["coder"],
    )

    input_queue: asyncio.Queue[bytes | None] = asyncio.Queue()

    # Patch StreamSession inside runner to feed deterministic keystrokes without a real stdin fd
    orig_stream_session = StreamSession

    def _patched_stream_session(store: SessionActivityStore, **kwargs: Any) -> StreamSession:
        kwargs["input_queue"] = input_queue
        kwargs["output_stream"] = tty_out
        kwargs["renderer"] = PrimaryStreamRenderer(tty_out, cols=80, rows=24)
        return orig_stream_session(store, **kwargs)

    monkeypatch.setattr("fast_agent.ui.live.stream_session.StreamSession", _patched_stream_session)

    turn_finished = asyncio.Event()
    send_errors: list[Exception] = []

    async def _fake_send(msg: str, agent_name: str) -> str:
        try:
            disp: LiveDisplay = agent.display
            # Simulate PTC script streaming + child call + MCP elicitation + completion!
            disp.show_tool_call(
                "exec_sandbox",
                {"code": 'r = await shell(command="echo hi")\nprint(r)'},
                name=agent_name,
                tool_call_id="call-ptc-1",
            )
            disp.show_tool_call(
                "shell",
                {"command": "echo hi"},
                name=agent_name,
                tool_call_id="call-ptc-1:1",
                source_label="PTC",
            )
            # Trigger real elicitation callback mid-PTC!
            elicit_task = asyncio.create_task(
                elicitation_input_callback(
                    HumanInputRequest(prompt="Approve?", request_id="el-1"),
                    agent_name=agent_name,
                    server_name="guard-mcp",
                )
            )
            await asyncio.sleep(0.02)
            await input_queue.put(b"yes\r")
            elicit_resp = await elicit_task
            assert elicit_resp.response == "yes"

            from mcp_types import CallToolResult, TextContent

            disp.show_tool_result(
                CallToolResult(content=[TextContent(type="text", text="hi")], is_error=False),
                name=agent_name,
                tool_name="shell",
                tool_call_id="call-ptc-1:1",
                timing_ms=15.0,
                source_label="PTC",
            )
            disp.show_tool_result(
                CallToolResult(
                    content=[
                        TextContent(
                            type="text",
                            text="Script completed in 0.05s (1 call)\nOutput:\nhi\n",
                        )
                    ],
                    is_error=False,
                ),
                name=agent_name,
                tool_name="exec_sandbox",
                tool_call_id="call-ptc-1",
                timing_ms=50.0,
            )
            agent.usage_accumulator.turns.append(
                TurnUsage(
                    provider=Provider.ANTHROPIC,
                    usage_schema=UsageSchema.ANTHROPIC,
                    model="claude-sonnet-4-5",
                    prompt=PromptTokenUsage(total=2000, uncached=500, cache_read=1500),
                    completion=CompletionTokenUsage(total=80, reasoning=10),
                    timing=InferenceTiming(duration_ms=400.0, ttft_ms=80.0),
                )
            )
            return "All done!"
        except Exception as exc:
            send_errors.append(exc)
            raise
        finally:
            turn_finished.set()

    async def _drive_inputs() -> None:
        try:
            await asyncio.sleep(0.02)
            await input_queue.put(b"run check\r")
            await asyncio.wait_for(turn_finished.wait(), timeout=2.0)
        finally:
            await input_queue.put(None)

    driver = asyncio.create_task(_drive_inputs())
    final = await runner_mod.run_live_interactive(
        prompt_provider=provider,
        send_func=_fake_send,
        default_agent="coder",
        available_agents=["coder"],
        live_mode="scrollback",
    )
    await driver
    assert final == "All done!"
    raw_out = tty_out.getvalue()
    assert "38;2;" not in raw_out
    assert "48;2;" not in raw_out
    assert "\x1b[?1049h" not in raw_out
    from fast_agent.ui.live.stream_renderer import strip_ansi

    assert "ran echo hi" in strip_ansi(raw_out)


@pytest.mark.asyncio
async def test_native_worker_owner_follows_the_turn_not_the_agent_picker(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock

    from fast_agent.integrations import hc_usage
    from fast_agent.session.session_manager import SessionManager
    from fast_agent.ui.live import runner

    tty = io.StringIO()
    monkeypatch.setattr(tty, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdout", tty)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("HC_TERMINAL_ID", "t1")
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    agents = {name: _make_fake_agent(name) for name in ("coder", "reviewer")}
    provider = SimpleNamespace(registered_agents=lambda: agents, _agent=agents.get)
    get_owner = asyncio.get_running_loop().create_future()

    async def monitor(owner, *args, **kwargs):
        get_owner.set_result(owner)

    async def drive(*, controller, **kwargs):
        owner = await asyncio.wait_for(get_owner, timeout=2)
        controller.reducer.begin_turn("delegate", agent_name="coder")
        controller.set_active_agent("reviewer")
        assert owner() == (session.directory, "coder")
        controller.reducer.end_turn()
        assert owner() == (session.directory, "reviewer")
        return runner.HostHandoff(reason="ctrl_d")

    monkeypatch.setattr(hc_usage, "monitor_native_usage", monitor)
    monkeypatch.setattr(runner, "_run_stream_mode", drive)
    try:
        await runner.run_live_interactive(
            prompt_provider=provider,
            send_func=AsyncMock(),
            default_agent="coder",
            available_agents=list(agents),
            session_manager=manager,
            live_mode="scrollback",
        )
    finally:
        manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario", ["normal", "empty", "cleared", "hangup", "scrollback", "round_trip"]
)
async def test_only_unseen_fullscreen_reply_survives_exit(
    monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    from rich.console import Console

    from fast_agent.ui.live import runner
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    tty = io.StringIO()
    monkeypatch.setattr(tty, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdout", tty)
    monkeypatch.setenv("TERM", "xterm-256color")
    output = io.StringIO()
    monkeypatch.setattr("fast_agent.ui.console.rich_print", Console(file=output, width=80).print)
    agent = _make_fake_agent()
    provider = SimpleNamespace(registered_agents=lambda: {"coder": agent}, _agent=lambda n: agent)
    answer = "**Next step**\n\n```sh\nuv run pytest\n```\n\x1b[2J"

    async def send(message: str, name: str) -> str:
        return "Earlier reply" if message == "first" else answer

    async def drive(app: WorkbenchApp, **kwargs: Any) -> str:
        if scenario == "empty" or app.controller.last_response:
            return "ctrl_d"
        for prompt in ("first", "second"):
            await app.controller.execute_turn(prompt, command_io=app.command_io)
        assert not output.getvalue()
        if scenario == "cleared":
            app.reducer.clear_transcript()
        if scenario in ("scrollback", "round_trip"):
            return "switch_to_stream"
        return "terminal_hangup" if scenario == "hangup" else "ctrl_d"

    async def scrollback(**kwargs: Any) -> runner.HostHandoff:
        assert not output.getvalue()
        reason = "switch_to_workbench" if scenario == "round_trip" else "ctrl_d"
        return runner.HostHandoff(reason=reason)

    monkeypatch.setattr(WorkbenchApp, "run_async", drive)
    monkeypatch.setattr(runner, "_run_stream_mode", scrollback)
    result = await runner.run_live_interactive(
        prompt_provider=provider,
        send_func=send,
        default_agent="coder",
        available_agents=["coder"],
    )
    assert result == ("" if scenario == "empty" else answer)
    printed = output.getvalue()
    assert "Earlier reply" not in printed
    if scenario == "normal":
        assert printed.count("Next step") == 1
        assert "**" not in printed and "```" not in printed and "\x1b[2J" not in printed
        assert printed.index("uv run pytest") < printed.index("Ctrl+D")
    else:
        assert "Next step" not in printed


@pytest.mark.asyncio
async def test_early_workbench_dispatch_waits_for_session_and_live_prompts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The app task predates the runner's display and prompt context, including on resume."""
    from mcp_types import TextContent

    from fast_agent.human_input.elicitation_handler import has_live_elicitation_prompt
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.ui.live.runner import run_live_interactive
    from fast_agent.ui.live.workbench_app import WorkbenchApp
    from fast_agent.ui.startup_screen import startup_screen, startup_screen_scope

    monkeypatch.setenv("TERM", "xterm-256color")
    agent = _make_fake_agent("resumed")
    agent.message_history = [
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="before")]),
        PromptMessageExtended(role="assistant", content=[TextContent(type="text", text="reply")]),
    ]
    provider = SimpleNamespace(
        registered_agents=lambda: {"resumed": agent},
        _agent=lambda n: agent,
        visible_agent_names=lambda **_: ["resumed"],
    )
    app = WorkbenchApp(connecting=True)
    submitted = asyncio.Event()
    sent: asyncio.Queue[tuple[str, str, int, bool]] = asyncio.Queue()

    async def send(message: str, name: str) -> str:
        sent.put_nowait((message, name, len(app.store.turns), has_live_elicitation_prompt()))
        return "ok"

    async def drive() -> None:
        async with app.run_test(size=(100, 28)) as pilot:
            await pilot.press("f3", "a", "enter")
            assert app.disclosure == "minimal"
            assert not app.store.turns
            submitted.set()
            first = await asyncio.wait_for(sent.get(), timeout=3)
            assert app.disclosure == "minimal"
            await pilot.press("b", "enter")
            second = await asyncio.wait_for(sent.get(), timeout=3)
            assert first == ("a", "resumed", 2, True)
            assert second == ("b", "resumed", 3, True)
            assert sent.empty()

    with startup_screen_scope():
        screen = startup_screen.get()
        assert screen is not None
        tty = io.StringIO()
        monkeypatch.setattr(tty, "isatty", lambda: True)
        async with asyncio.TaskGroup() as group:
            task = group.create_task(drive())
            await asyncio.wait_for(submitted.wait(), timeout=3)
            monkeypatch.setattr(
                screen,
                "workbench",
                SimpleNamespace(
                    app=app, task=task, stdout=tty, stop_capture=lambda: None, adopt=lambda: None
                ),
            )
            await run_live_interactive(
                prompt_provider=provider,
                send_func=send,
                default_agent="resumed",
                available_agents=["resumed"],
            )


@pytest.mark.asyncio
async def test_background_wake_capable_agent_clean_shutdown_in_stream_and_screen_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: BackgroundWakeCapable agent never raises AttributeError on stream_session.is_turn_active or app.current_agent."""
    from fast_agent.interfaces import BackgroundWakeCapable
    from fast_agent.mcp.background_wake import BackgroundWake
    from fast_agent.ui.live import runner as runner_mod
    from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
    from fast_agent.ui.live.stream_session import StreamSession

    class _FakeTtyOut(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty_out = _FakeTtyOut()
    monkeypatch.setattr("sys.stdout", tty_out)
    monkeypatch.setenv("TERM", "xterm-256color")

    agent = _make_fake_agent("coder")
    agent.background_wake = BackgroundWake()
    assert isinstance(agent, BackgroundWakeCapable)

    provider = SimpleNamespace(
        registered_agents=lambda: {"coder": agent},
        _agent=lambda n: agent,
        visible_agent_names=lambda **_: ["coder"],
    )

    input_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    orig_stream_session = StreamSession

    def _patched_stream_session(store: SessionActivityStore, **kwargs: Any) -> StreamSession:
        kwargs["input_queue"] = input_queue
        kwargs["output_stream"] = tty_out
        kwargs["renderer"] = PrimaryStreamRenderer(tty_out, cols=80, rows=24)
        return orig_stream_session(store, **kwargs)

    monkeypatch.setattr("fast_agent.ui.live.stream_session.StreamSession", _patched_stream_session)

    async def _fake_send(msg: Any, agent_name: str) -> str:
        await agent.display.show_assistant_message(f"reply:{msg}", name=agent_name)
        return f"reply:{msg}"

    async def _drive_stream() -> None:
        await asyncio.sleep(0.05)  # Let _background_wake_pump poll is_idle()!
        await input_queue.put(b"hello\r")
        await asyncio.sleep(0.05)
        await input_queue.put(None)  # Clean EOF shutdown!

    d_task = asyncio.create_task(_drive_stream())
    res = await runner_mod.run_live_interactive(
        prompt_provider=provider,
        send_func=_fake_send,
        default_agent="coder",
        available_agents=["coder"],
        live_mode="scrollback",
    )
    await d_task
    assert res == "reply:hello"

    # Also verify full-screen (workbench/screen) mode wake pump polls app.current_agent cleanly!
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    orig_run_async = WorkbenchApp.run_async

    async def _quick_headless_wb(self: WorkbenchApp, **_kw: Any) -> Any:
        async with self.run_test(size=(90, 28)) as pilot:
            await pilot.pause(
                0.05
            )  # Let wake_task evaluate app.current_agent & app.is_turn_active!
            await pilot.press("ctrl+d")
            await pilot.pause()
        return self.return_value

    monkeypatch.setattr(WorkbenchApp, "run_async", _quick_headless_wb)
    try:
        await runner_mod.run_live_interactive(
            prompt_provider=provider,
            send_func=_fake_send,
            default_agent="coder",
            available_agents=["coder"],
            live_mode="fullscreen",
        )
    finally:
        monkeypatch.setattr(WorkbenchApp, "run_async", orig_run_async)


@pytest.mark.asyncio
async def test_ctrl_o_interactive_screen_mode_sends_prompts_resizes_and_returns_to_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl+O opens interactive window-resizing mode (with LiveComposer), sends prompts, reflows on resize, and returns to stream."""
    from fast_agent.ui.live import runner as runner_mod
    from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
    from fast_agent.ui.live.stream_session import StreamSession
    from fast_agent.ui.live.widgets import LiveComposer, SandboxCellWidget, TranscriptTurnContainer
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    class _FakeTtyOut(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty_out = _FakeTtyOut()
    monkeypatch.setattr("sys.stdout", tty_out)
    monkeypatch.setenv("TERM", "xterm-256color")

    agent = _make_fake_agent("coder")
    provider = SimpleNamespace(
        registered_agents=lambda: {"coder": agent},
        _agent=lambda n: agent,
        visible_agent_names=lambda **_: ["coder"],
    )

    input_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    orig_stream_session = StreamSession
    captured_sessions: list[StreamSession] = []

    def _patched_stream_session(store: SessionActivityStore, **kwargs: Any) -> StreamSession:
        kwargs["input_queue"] = input_queue
        kwargs["output_stream"] = tty_out
        kwargs["renderer"] = PrimaryStreamRenderer(tty_out, cols=80, rows=24)
        sess = orig_stream_session(store, **kwargs)
        captured_sessions.append(sess)
        return sess

    monkeypatch.setattr("fast_agent.ui.live.stream_session.StreamSession", _patched_stream_session)

    prompts_seen: list[str] = []

    async def _fake_send(msg: Any, agent_name: str) -> str:
        prompts_seen.append(str(msg))
        disp: LiveDisplay = agent.display
        disp.show_tool_call(
            "exec_sandbox",
            {"code": "x = 42\nprint(x)"},
            name=agent_name,
            tool_call_id=f"sbx-{len(prompts_seen)}",
        )
        from mcp_types import CallToolResult, TextContent

        disp.show_tool_result(
            CallToolResult(
                content=[TextContent(type="text", text="Script completed in 0.01s\nOutput:\n42\n")],
                is_error=False,
            ),
            name=agent_name,
            tool_name="exec_sandbox",
            tool_call_id=f"sbx-{len(prompts_seen)}",
            timing_ms=10.0,
        )
        await disp.show_assistant_message(
            "Reflowable paragraph words " * 8,
            name=agent_name,
        )
        return f"ans-{len(prompts_seen)}"

    resize_widths_observed: list[tuple[int, int]] = []

    async def _pilot_wb_run_async(self: WorkbenchApp, **_kw: Any) -> Any:
        # Must have LiveComposer + carried draft!
        assert self.allow_mode_switch is True
        async with self.run_test(size=(110, 30)) as pilot:
            await pilot.pause()
            composer = self.query_one("#live-composer", LiveComposer)
            assert composer.text == "send from screen"

            # Submit prompt right from full-screen reflow mode!
            await pilot.press("enter")
            for _ in range(30):
                await pilot.pause(0.02)
                if not self.is_turn_active and len(prompts_seen) >= 1:
                    break

            assert prompts_seen == ["send from screen"]
            turn_w = self.query_one(TranscriptTurnContainer)
            sbx_w = self.query_one(SandboxCellWidget)
            wide_w = turn_w.size.width

            # Resize terminal narrower and verify dynamic reflow of retained turn & code rule!
            await pilot.resize_terminal(54, 24)
            await pilot.pause(0.05)
            narrow_w = turn_w.size.width
            resize_widths_observed.append((wide_w, narrow_w))
            assert narrow_w < wide_w
            assert "ran python step" in str(sbx_w.query_one("#sbx-header").render())

            # Type a partial draft in full-screen mode and press Ctrl+O to switch back to stream!
            await pilot.press("d", "r", "a", "f", "t")
            await pilot.pause()
            await pilot.press("ctrl+o")
            await pilot.pause()
        return self.return_value

    monkeypatch.setattr(WorkbenchApp, "run_async", _pilot_wb_run_async)

    async def _drive() -> None:
        await asyncio.sleep(0.02)
        # Type draft in stream mode, then hit Ctrl+O (\x0f) to switch to interactive full-screen mode!
        await input_queue.put(b"send from screen")
        await asyncio.sleep(0.02)
        await input_queue.put(b"\x0f")
        # Wait until overlay completes and restores draft into stream_session, then exit!
        for _ in range(50):
            await asyncio.sleep(0.03)
            if captured_sessions and captured_sessions[-1].buffer == "draft":
                break
        await input_queue.put(None)

    drv = asyncio.create_task(_drive())
    final = await runner_mod.run_live_interactive(
        prompt_provider=provider,
        send_func=_fake_send,
        default_agent="coder",
        available_agents=["coder"],
        live_mode="scrollback",
    )
    await drv
    assert final == "ans-1"
    assert resize_widths_observed and resize_widths_observed[0][1] < resize_widths_observed[0][0]
    assert captured_sessions[-1].buffer == "draft"
    # Turn run inside full-screen mode was also cleanly committed into primary scrollback on return!
    assert "send from screen" in tty_out.getvalue()


@pytest.mark.asyncio
async def test_ctrl_o_mid_turn_handoff_preserves_inflight_turn_both_ways(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl+O switches cleanly even mid-turn without cancelling or losing an in-flight generation."""
    from fast_agent.ui.live import runner as runner_mod
    from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
    from fast_agent.ui.live.stream_session import StreamSession
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    class _FakeTtyOut(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty_out = _FakeTtyOut()
    monkeypatch.setattr("sys.stdout", tty_out)
    monkeypatch.setenv("TERM", "xterm-256color")

    agent = _make_fake_agent("coder")
    provider = SimpleNamespace(
        registered_agents=lambda: {"coder": agent},
        _agent=lambda n: agent,
        visible_agent_names=lambda **_: ["coder"],
    )

    input_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    orig_stream_session = StreamSession

    def _patched_stream_session(store: SessionActivityStore, **kwargs: Any) -> StreamSession:
        kwargs["input_queue"] = input_queue
        kwargs["output_stream"] = tty_out
        kwargs["renderer"] = PrimaryStreamRenderer(tty_out, cols=80, rows=24)
        return orig_stream_session(store, **kwargs)

    monkeypatch.setattr("fast_agent.ui.live.stream_session.StreamSession", _patched_stream_session)

    turn_started = asyncio.Event()
    allow_turn_finish = asyncio.Event()
    turn_completed = asyncio.Event()

    async def _slow_send(msg: Any, agent_name: str) -> str:
        turn_started.set()
        await allow_turn_finish.wait()
        await agent.display.show_assistant_message(f"done:{msg}", name=agent_name)
        turn_completed.set()
        return f"done:{msg}"

    async def _pilot_wb_mid_turn(self: WorkbenchApp, **_kw: Any) -> Any:
        async with self.run_test(size=(90, 26)) as pilot:
            await pilot.pause()
            # Start slow turn inside screen mode, then press Ctrl+O BEFORE it finishes!
            self._enqueue_or_run("inflight-job")
            await asyncio.wait_for(turn_started.wait(), timeout=2.0)
            assert self.is_turn_active is True
            await pilot.press("ctrl+o")
            await pilot.pause()
        assert self.handoff_turn_task is not None
        assert not self.handoff_turn_task.cancelled()
        return self.return_value

    monkeypatch.setattr(WorkbenchApp, "run_async", _pilot_wb_mid_turn)

    async def _drive() -> None:
        await asyncio.sleep(0.02)
        await input_queue.put(b"\x0f")  # Enter screen mode via Ctrl+O
        await asyncio.wait_for(turn_started.wait(), timeout=2.0)
        await asyncio.sleep(0.05)  # Now back in stream mode with adopted turn!
        allow_turn_finish.set()
        await asyncio.wait_for(turn_completed.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        await input_queue.put(None)

    drv = asyncio.create_task(_drive())
    final = await runner_mod.run_live_interactive(
        prompt_provider=provider,
        send_func=_slow_send,
        default_agent="coder",
        available_agents=["coder"],
        live_mode="scrollback",
    )
    await drv
    assert final == "done:inflight-job"
    assert "done:inflight-job" in tty_out.getvalue()


@pytest.mark.asyncio
async def test_live_status_displays_a_short_session_id() -> None:
    from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command

    store = SessionActivityStore()
    session_id = "fb12ac5f000000000000000000000000"
    store.world.session_id = session_id
    emitted = []
    io = LiveCommandIO(emit_callback=emitted.append, store=store)

    result = await dispatch_live_slash_command(
        "/status",
        prompt_provider=None,
        current_agent="coder",
        available_agents=["coder"],
        io=io,
        store=store,
    )
    assert result.handled
    assert "**Session**: `jfb12ac`" in emitted[-1].text
    assert session_id not in emitted[-1].text
    assert store.world.session_id == session_id


@pytest.mark.asyncio
async def test_live_shell_command_contracts_active_turn_remote_and_headless_fallback() -> None:
    """Verify `!` / `!!` / `!!!` contracts across active-turn guard, remote runtime, and headless fallback."""
    from fast_agent.tools.execution_environment import ShellExecutionResult
    from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command

    store = SessionActivityStore()
    emitted = []
    io = LiveCommandIO(emit_callback=emitted.append, store=store, agent_name="coder")

    # 1. Active turn guard refuses mid-turn shell execution
    res_active = await dispatch_live_slash_command(
        "!echo mid-turn",
        prompt_provider=None,
        current_agent="coder",
        available_agents=["coder"],
        io=io,
        store=store,
        is_turn_active=True,
    )
    assert res_active.handled is True
    assert "Wait for the active turn" in emitted[-1].text

    # 2. Headless bare `!` warns cleanly without touching /dev/tty
    res_bare = await dispatch_live_slash_command(
        "!",
        prompt_provider=None,
        current_agent="coder",
        available_agents=["coder"],
        io=io,
        store=store,
    )
    assert res_bare.handled is True
    assert "attached TTY" in emitted[-1].text

    # 3. Headless `!!!echo` captures output into prompt draft
    res_prefill = await dispatch_live_slash_command(
        "!!!echo headless_draft_ok",
        prompt_provider=None,
        current_agent="coder",
        available_agents=["coder"],
        io=io,
        store=store,
    )
    assert res_prefill.buffer_prefill == "$ echo headless_draft_ok\nheadless_draft_ok"

    # 4. Non-local shell runtime warns on bare `!` (`use !!`) and delegates `!cmd`
    remote_calls: list[str] = []

    class _RemoteRuntime:
        def runtime_info(self) -> Any:
            return SimpleNamespace(kind="docker", environment_name="sandbox-ctr", provider="docker")

        async def execute_direct_shell(self, command: str) -> ShellExecutionResult:
            remote_calls.append(command)
            return ShellExecutionResult(stdout="from-container\n", stderr="", exit_code=0)

    remote_agent = SimpleNamespace(shell_runtime=_RemoteRuntime())
    remote_provider = SimpleNamespace(_agent=lambda _name: remote_agent)

    await dispatch_live_slash_command(
        "!",
        prompt_provider=remote_provider,
        current_agent="coder",
        available_agents=["coder"],
        io=io,
        store=store,
    )
    assert "sandbox-ctr" in emitted[-1].text
    assert "!!" in emitted[-1].text

    await dispatch_live_slash_command(
        "!uname -s",
        prompt_provider=remote_provider,
        current_agent="coder",
        available_agents=["coder"],
        io=io,
        store=store,
    )
    assert remote_calls == ["uname -s"]
    assert "from-container" in emitted[-1].text


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX PTY required")
def test_live_pty_interactive_subshell_and_fullscreen_app_in_stream_and_workbench(
    tmp_path: Any,
) -> None:
    """Real PTY end-to-end test: bare `!` subshell and `! <fullscreen_app>` in both WorkbenchApp and StreamSession."""
    import errno
    import fcntl
    import os
    import pty
    import select
    import shlex
    import struct
    import subprocess
    import termios
    import time

    fs_app = tmp_path / "fs_app.py"
    fs_app.write_text(
        "import sys, termios, time, tty\n"
        "tag = sys.argv[1]\n"
        "fd = sys.stdin.fileno()\n"
        "old = termios.tcgetattr(fd)\n"
        "tty.setraw(fd)\n"
        "sys.stdout.write(f'\\x1b[?1049hALT_BODY_{tag}\\r\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(0.15)\n"
        "ch = sys.stdin.read(1)\n"
        "termios.tcsetattr(fd, termios.TCSADRAIN, old)\n"
        "sys.stdout.write('\\x1b[?1049l')\n"
        "sys.stdout.flush()\n"
        "sys.exit(0 if ch == 'q' else 3)\n",
        encoding="utf-8",
    )
    fs_wb_cmd = f"! {shlex.quote(sys.executable)} {shlex.quote(str(fs_app))} WB\r".encode()
    fs_st_cmd = f"! {shlex.quote(sys.executable)} {shlex.quote(str(fs_app))} ST\r".encode()

    def read_until(master_fd: int, needle: bytes, timeout: float = 8.0) -> bytes:
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            r, _, _ = select.select([master_fd], [], [], 0.05)
            if master_fd in r:
                try:
                    chunk = os.read(master_fd, 4096)
                except OSError as exc:
                    if exc.errno == errno.EIO:
                        break
                    raise
                if not chunk:
                    break
                buf.extend(chunk)
                if needle in buf:
                    return bytes(buf)
        raise AssertionError(f"Timed out waiting for {needle!r}; tail={bytes(buf[-400:])!r}")

    # --- A. WorkbenchApp (`--live=screen`): bare `!`, `! <fullscreen_app>`, and `! echo ...` ---
    wb_script = (
        "import asyncio, os, sys\n"
        "from fast_agent.ui.live.model import SessionActivityStore\n"
        "from fast_agent.ui.live.reducer import ActivityReducer\n"
        "from fast_agent.ui.live.workbench_app import WorkbenchApp\n"
        "async def main():\n"
        "    os.environ['SHELL'] = '/bin/sh'\n"
        "    store = SessionActivityStore()\n"
        "    reducer = ActivityReducer(store)\n"
        "    app = WorkbenchApp(store=store, reducer=reducer, default_agent='main', available_agents=['main'])\n"
        "    res = await app.run_async()\n"
        "    texts = [getattr(it, 'markdown_text', '') or getattr(it, 'text', '') for it in store.all_items()]\n"
        "    sys.stderr.write('WB_RES=' + repr(res) + '\\n')\n"
        "    sys.stderr.write('WB_ITEMS=' + repr(texts) + '\\n')\n"
        "asyncio.run(main())\n"
    )
    master_fd, slave_fd = pty.openpty()
    fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 110, 0, 0))
    proc = subprocess.Popen(
        [sys.executable, "-c", wb_script],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        preexec_fn=os.setsid,
        close_fds=True,
    )
    os.close(slave_fd)
    try:
        read_until(master_fd, b"\x1b[?1049h")
        time.sleep(0.3)

        os.write(master_fd, b"!\r")
        suspend_bytes = read_until(master_fd, b"$ /bin/sh")
        # Suspend must flush terminal teardown sequences before handing the TTY
        # to the subshell; otherwise Kitty keyboard protocol / mouse / alt-screen
        # stay active and corrupt subshell input.
        assert b"\x1b[<u" in suspend_bytes
        assert b"\x1b[?1049l" in suspend_bytes
        assert b"\x1b[?1000l" in suspend_bytes
        assert b"\x1b[?2004l" in suspend_bytes
        assert b"\x1b[?25h" in suspend_bytes
        assert b"\x1b[?1004l" in suspend_bytes
        time.sleep(0.2)  # Exceeds 100ms _on_tick to prove no false hangup while suspended
        os.write(master_fd, b"echo WB_SUB_OK\nexit\n")
        read_until(master_fd, b"WB_SUB_OK")
        read_until(master_fd, b"\x1b[?1049h")
        time.sleep(0.2)

        os.write(master_fd, fs_wb_cmd)
        read_until(master_fd, b"\x1b[?1049hALT_BODY_WB")
        os.write(master_fd, b"q")
        read_until(master_fd, b"\x1b[?1049h")
        time.sleep(0.2)

        os.write(master_fd, b"! echo WB_CAPTURED_77\r")
        read_until(master_fd, b"WB_CAPTURED_77")
        time.sleep(0.2)

        os.write(master_fd, b"/exit\r")
        out = read_until(master_fd, b"WB_ITEMS=")
        deadline = time.monotonic() + 3.0
        while proc.poll() is None and time.monotonic() < deadline:
            r, _, _ = select.select([master_fd], [], [], 0.05)
            if r:
                try:
                    out += os.read(master_fd, 4096)
                except OSError:
                    break
        assert proc.wait(timeout=3) == 0
        wb_items = out.decode("utf-8", errors="replace").split("WB_ITEMS=", 1)[1]
        assert "ALT_BODY_WB" not in wb_items
        assert "WB_CAPTURED_77" in wb_items
    finally:
        os.close(master_fd)
        if proc.poll() is None:
            proc.kill()

    # --- B. StreamSession (`--live` stream mode): bare `!`, `! <fullscreen_app>`, and `!!!` draft ---
    st_script = (
        "import asyncio, os, sys\n"
        "from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command\n"
        "from fast_agent.ui.live.model import SessionActivityStore\n"
        "from fast_agent.ui.live.reducer import ActivityReducer\n"
        "from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer\n"
        "from fast_agent.ui.live.stream_session import StreamSession\n"
        "from fast_agent.ui.prompt_marks import emit_prompt_mark\n"
        "async def main():\n"
        "    os.environ['SHELL'] = '/bin/sh'\n"
        "    store = SessionActivityStore()\n"
        "    reducer = ActivityReducer(store)\n"
        "    renderer = PrimaryStreamRenderer(sys.stdout, cols=100, rows=28)\n"
        "    sess_ref = [None]\n"
        "    async def _run_shell(payload):\n"
        "        return await sess_ref[0].run_interactive_shell(payload)\n"
        "    io = LiveCommandIO(live_mode='scrollback', store=store, interactive_shell_callback=_run_shell, agent_name='main')\n"
        "    async def _submit(raw):\n"
        "        out = await dispatch_live_slash_command(\n"
        "            raw.strip(), prompt_provider=None, current_agent='main',\n"
        "            available_agents=['main'], io=io, store=store, reducer=reducer,\n"
        "        )\n"
        "        if out.buffer_prefill is not None:\n"
        "            sess_ref[0].set_buffer(out.buffer_prefill)\n"
        "        if out.should_exit:\n"
        "            sess_ref[0]._should_exit = True\n"
        "        return int(out.shell_exit_code or 0)\n"
        "    sess = StreamSession(store, reducer=reducer, submit_turn=_submit, renderer=renderer, output_stream=sys.stdout, prompt_mark_fn=emit_prompt_mark)\n"
        "    sess_ref[0] = sess\n"
        "    await sess.run()\n"
        "    texts = [getattr(it, 'markdown_text', '') or getattr(it, 'text', '') for it in store.all_items()]\n"
        "    sys.stderr.write('ST_ITEMS=' + repr(texts) + '\\n')\n"
        "asyncio.run(main())\n"
    )
    master_fd, slave_fd = pty.openpty()
    fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 28, 100, 0, 0))
    proc = subprocess.Popen(
        [sys.executable, "-c", st_script],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        preexec_fn=os.setsid,
        close_fds=True,
    )
    os.close(slave_fd)
    try:
        read_until(master_fd, b"\x1b]133;A\x07")

        os.write(master_fd, b"!\r")
        read_until(master_fd, b"$ /bin/sh")
        time.sleep(0.15)
        os.write(master_fd, b"echo ST_SUB_OK\nexit\n")
        read_until(master_fd, b"ST_SUB_OK")
        read_until(master_fd, b"\x1b]133;A\x07")

        os.write(master_fd, fs_st_cmd)
        read_until(master_fd, b"\x1b[?1049hALT_BODY_ST")
        os.write(master_fd, b"q")
        read_until(master_fd, b"\x1b]133;A\x07")

        os.write(master_fd, b"!!! echo ST_PREFILL_88\r")
        read_until(master_fd, b"\x1b]133;A\x07")

        os.write(master_fd, b"\x15\x08\x15/exit\r")
        out = read_until(master_fd, b"ST_ITEMS=")
        deadline = time.monotonic() + 3.0
        while proc.poll() is None and time.monotonic() < deadline:
            r, _, _ = select.select([master_fd], [], [], 0.05)
            if r:
                try:
                    out += os.read(master_fd, 4096)
                except OSError:
                    break
        assert proc.wait(timeout=3) == 0
        st_items = out.decode("utf-8", errors="replace").split("ST_ITEMS=", 1)[1]
        assert "ALT_BODY_ST" not in st_items
        assert "copied output into prompt draft" in st_items
    finally:
        os.close(master_fd)
        if proc.poll() is None:
            proc.kill()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_point", ["renderer", "completion_adapter", "hydrate"])
async def test_run_live_interactive_restores_displays_on_startup_error(
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    """Injected startup failures after display swap must still restore agent and LLM displays."""
    from fast_agent.ui.live import runner as runner_mod

    class _FakeTtyOut(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty_out = _FakeTtyOut()
    monkeypatch.setattr("sys.stdout", tty_out)
    monkeypatch.setenv("TERM", "xterm-256color")

    agent = _make_fake_agent("coder")
    agent.message_history = [SimpleNamespace(role="user", content="prior turn")]
    orig_agent_display = agent.display
    orig_llm_display = agent.llm.display
    provider = SimpleNamespace(
        registered_agents=lambda: {"coder": agent},
        _agent=lambda n: agent,
        visible_agent_names=lambda **_: ["coder"],
    )

    if failure_point == "renderer":

        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("renderer boom")

        monkeypatch.setattr(runner_mod, "PrimaryStreamRenderer", _boom)
        expected_msg = "renderer boom"
    elif failure_point == "completion_adapter":
        from fast_agent.ui.prompt import completion_adapter as ca_mod

        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("adapter boom")

        monkeypatch.setattr(ca_mod, "CompletionAdapter", _boom)
        expected_msg = "adapter boom"
    else:

        def _boom(self: Any, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("hydrate boom")

        monkeypatch.setattr(ActivityReducer, "hydrate_from_history", _boom)
        expected_msg = "hydrate boom"

    async def _fake_send(msg: Any, agent_name: str) -> str:
        del msg, agent_name
        return ""

    with pytest.raises(RuntimeError, match=expected_msg):
        await runner_mod.run_live_interactive(
            prompt_provider=provider,
            send_func=_fake_send,
            default_agent="coder",
            available_agents=["coder"],
        )

    assert agent.display is orig_agent_display
    assert agent.llm.display is orig_llm_display
