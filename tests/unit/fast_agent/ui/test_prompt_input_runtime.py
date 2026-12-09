from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, TextIO, cast

import pytest

from fast_agent.ui.command_payloads import EOFCommand, EventWakeCommand
from fast_agent.ui.prompt import input_runtime
from fast_agent.ui.prompt.keybindings import PromptInputInterrupt

if TYPE_CHECKING:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.buffer import Buffer


class _FakeStream:
    def __init__(self, *, tty: bool) -> None:
        self._tty = tty
        self.writes: list[str] = []
        self.flush_calls = 0

    def isatty(self) -> bool:
        return self._tty

    def write(self, value: str) -> None:
        self.writes.append(value)

    def flush(self) -> None:
        self.flush_calls += 1


def test_clear_prompt_echo_line_erases_regular_input() -> None:
    stream = _FakeStream(tty=True)

    input_runtime._clear_prompt_echo_line("good morning", stream=cast("TextIO", stream))

    assert stream.writes == [input_runtime._ERASE_PREVIOUS_LINE_SEQ]
    assert stream.flush_calls == 1


def test_clear_prompt_echo_line_keeps_slash_and_shell_commands_visible() -> None:
    stream = _FakeStream(tty=True)

    input_runtime._clear_prompt_echo_line("/help", stream=cast("TextIO", stream))
    input_runtime._clear_prompt_echo_line("!pwd", stream=cast("TextIO", stream))

    assert stream.writes == []
    assert stream.flush_calls == 0


def test_clear_prompt_echo_line_skips_multiline_and_non_tty() -> None:
    tty_stream = _FakeStream(tty=True)
    non_tty_stream = _FakeStream(tty=False)

    input_runtime._clear_prompt_echo_line("line1\nline2", stream=cast("TextIO", tty_stream))
    input_runtime._clear_prompt_echo_line("hello", stream=cast("TextIO", non_tty_stream))

    assert tty_stream.writes == []
    assert tty_stream.flush_calls == 0
    assert non_tty_stream.writes == []
    assert non_tty_stream.flush_calls == 0


def test_format_prompt_prefix_omits_default_agent_name() -> None:
    assert input_runtime.format_prompt_prefix("dev", default_agent_name="dev") == "❯"
    assert input_runtime.format_prompt_prefix("default") == "default ❯"
    assert input_runtime.format_prompt_prefix("dev") == "dev ❯"


def test_echo_visible_command_escapes_markup(monkeypatch: pytest.MonkeyPatch) -> None:
    printed: list[str] = []
    monkeypatch.setattr(input_runtime, "rich_print", printed.append)

    input_runtime._echo_visible_command(
        stripped="/skill install [draft]",
        agent_name="agent [dev]",
        default_agent_name=None,
    )

    assert printed == [r"[dim]agent \[dev] ❯ /skill install \[draft][/dim]"]


@pytest.mark.asyncio
async def test_run_prompt_once_converts_prompt_input_interrupt_to_interrupt_command() -> None:
    class _Buffer:
        def __init__(self) -> None:
            self.accept_handler = None

    class _Session:
        def __init__(self) -> None:
            self.default_buffer = _Buffer()

        async def prompt_async(self, *_args, **_kwargs):
            raise PromptInputInterrupt()

    result = await input_runtime.run_prompt_once(
        session=cast("PromptSession", _Session()),
        agent_name="agent",
        default_agent_name="agent",
        default_buffer="",
        resolve_prompt_text=lambda: "❯ ",
        parse_special_input=lambda value: value,
    )

    assert type(result).__name__ == "InterruptCommand"


@pytest.mark.asyncio
async def test_run_prompt_once_converts_eof_to_eof_command() -> None:
    class _Buffer:
        def __init__(self) -> None:
            self.accept_handler = None

    class _Session:
        def __init__(self) -> None:
            self.default_buffer = _Buffer()

        async def prompt_async(self, *_args, **_kwargs):
            raise EOFError()

    result = await input_runtime.run_prompt_once(
        session=cast("PromptSession", _Session()),
        agent_name="agent",
        default_agent_name="agent",
        default_buffer="",
        resolve_prompt_text=lambda: "❯ ",
        parse_special_input=lambda value: value,
    )

    assert isinstance(result, EOFCommand)


@pytest.mark.asyncio
async def test_inline_toolbar_renders_compactly_and_clears_below() -> None:
    import io

    from prompt_toolkit.application.current import set_app
    from prompt_toolkit.buffer import CompletionState
    from prompt_toolkit.completion import Completion, WordCompleter
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.document import Document
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.output.vt100 import Vt100_Output
    from prompt_toolkit.renderer import CPR_Support

    buf = io.StringIO()
    out = Vt100_Output(buf, get_size=lambda: Size(rows=40, columns=100))
    session = input_runtime.create_prompt_session(
        history=InMemoryHistory(),
        completer=WordCompleter(["/help", "/clear"]),
        lexer=None,
        multiline_filter=False,
        toolbar=lambda: " NORMAL | model ",
        style=input_runtime.build_prompt_style(),
    )
    session.app.renderer.output = out
    session.message = "❯ "
    session.reserve_space_for_menu = 6

    assert session.app.renderer.cpr_support == CPR_Support.NOT_SUPPORTED

    with set_app(session.app):
        session.app.renderer.render(session.app, session.app.layout)
        raw = buf.getvalue()
        assert session.app.renderer._last_screen is not None
        # Prompt line + 1 blank breathing line + toolbar = 3 rows when idle.
        assert session.app.renderer._last_screen.height == 3
        assert "\x1b[6n" not in raw
        assert "\x1b[?2026h" in raw
        assert "\x1b[?2026l" in raw
        assert "NORMAL | model" in raw

        # Empty CompletionState (in-flight threaded completion) must not expand height.
        session.default_buffer.text = "hello"
        session.default_buffer.complete_state = CompletionState(Document("hello"), [])
        session.app.renderer.render(session.app, session.app.layout)
        assert session.app.renderer._last_screen.height == 3

        # Non-empty completions expand to reserve menu space + toolbar.
        session.default_buffer.text = "/"
        session.default_buffer.complete_state = CompletionState(
            Document("/"), [Completion("/help")]
        )
        session.app.renderer.render(session.app, session.app.layout)
        assert session.app.renderer._last_screen.height == 7

        # Closing completions keeps the status bar anchored (does not snap back up).
        session.default_buffer.complete_state = None
        session.app.renderer.render(session.app, session.app.layout)
        assert session.app.renderer._last_screen.height == 7


@pytest.mark.asyncio
async def test_resilient_resize_handler_debounces_bursts_without_blank_erase() -> None:
    import asyncio
    from collections import deque
    from types import SimpleNamespace

    from prompt_toolkit.data_structures import Size

    erases = 0
    redraws = 0
    current_size = Size(rows=40, columns=100)

    class _Output:
        def get_size(self) -> Size:
            return current_size

    class _Renderer:
        def __init__(self) -> None:
            self._waiting_for_cpr_futures: deque[asyncio.Future[None]] = deque()
            self._min_available_height = 20
            self._last_size: Size | None = Size(rows=40, columns=140)
            self.output = _Output()

        def erase(self, *, leave_alternate_screen: bool = True) -> None:
            nonlocal erases
            assert leave_alternate_screen is False
            erases += 1

    class _App:
        is_running = True
        is_done = False
        renderer = _Renderer()

        def _on_resize(self) -> None:
            nonlocal redraws
            redraws += 1
            self.renderer._last_size = self.renderer.output.get_size()

    session = SimpleNamespace(app=_App())
    input_runtime._install_resilient_resize_handler(
        cast("PromptSession", session),
        debounce_seconds=0.02,
    )

    session.app._on_resize()
    session.app._on_resize()
    session.app._on_resize()
    # Must not erase upfront during the debounce window (avoids blank-out flicker).
    assert erases == 0
    assert redraws == 0

    await asyncio.sleep(0.05)
    assert redraws == 1
    assert session.app.renderer._min_available_height == 0

    # A redundant resize notification at the already-rendered size (e.g.
    # prompt_toolkit's _poll_output_size timer) must be a no-op.
    session.app._on_resize()
    await asyncio.sleep(0.05)
    assert redraws == 1


@pytest.mark.asyncio
async def test_resize_redraw_is_atomic_synchronized_output_frame() -> None:
    import asyncio
    import contextvars
    import io

    from prompt_toolkit.application.current import set_app
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.output.vt100 import Vt100_Output

    flushes: list[str] = []

    class _RecordingBuffer(io.StringIO):
        def flush(self) -> None:
            chunk = self.getvalue()
            if chunk:
                flushes.append(chunk)
                self.seek(0)
                self.truncate(0)

    size = [Size(rows=40, columns=120)]
    buf = _RecordingBuffer()
    out = Vt100_Output(buf, get_size=lambda: size[0])
    session = input_runtime.create_prompt_session(
        history=InMemoryHistory(),
        completer=None,
        lexer=None,
        multiline_filter=False,
        toolbar=lambda: " NORMAL | model ",
        style=input_runtime.build_prompt_style(),
    )
    session.app.renderer.output = out
    session.app._is_running = True
    session.message = "❯ "

    with set_app(session.app):
        session.app.context = contextvars.copy_context()
        session.app.renderer.render(session.app, session.app.layout)
        flushes.clear()

        size[0] = Size(rows=32, columns=90)
        session.app._on_resize()
        # No premature erase flush before debounce settles.
        assert flushes == []

        await asyncio.sleep(0.08)
        assert len(flushes) == 1
        frame = flushes[0]
        assert frame.startswith("\x1b[?2026h")
        assert frame.endswith("\x1b[?2026l")
        assert frame.count("\x1b[?2026h") == 1
        assert frame.count("\x1b[?2026l") == 1
        assert "\x1b[J" in frame
        assert "NORMAL | model" in frame

        # Duplicate poll at same size emits nothing.
        flushes.clear()
        session.app._on_resize()
        await asyncio.sleep(0.08)
        assert flushes == []

        # PTY resize without waiting 50ms (e.g. herdr viewer switch on first keystroke)
        # flushes synchronously on before_key_press and does not double-redraw 50ms later.
        size[0] = Size(rows=28, columns=104)
        session.app._on_resize()
        assert flushes == []
        session.app.key_processor.before_key_press.fire()
        assert len(flushes) == 1
        assert session.app.renderer._last_size == Size(rows=28, columns=104)
        flushes.clear()
        await asyncio.sleep(0.08)
        assert flushes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", ["", "half typed"])
async def test_run_prompt_once_ends_on_event_wake_and_keeps_typed_text(typed: str) -> None:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    wake = asyncio.Event()

    async def wait_for_wake() -> None:
        await wake.wait()

    def note_typed(buffer: Buffer) -> None:
        if buffer.text == typed:
            wake.set()

    with create_pipe_input() as pipe:
        session: PromptSession[str] = PromptSession(input=pipe, output=DummyOutput())
        if typed:
            session.default_buffer.on_text_changed += note_typed
            pipe.send_text(typed)
        else:
            # Already waiting before the prompt opens.
            wake.set()

        result = await asyncio.wait_for(
            input_runtime.run_prompt_once(
                session=session,
                agent_name="agent",
                default_agent_name="agent",
                default_buffer="",
                resolve_prompt_text=lambda: "❯ ",
                parse_special_input=lambda value: value,
                wait_for_wake=wait_for_wake,
            ),
            timeout=5,
        )

    assert result == EventWakeCommand(buffer_text=typed)


async def _assert_prompt_preserves_loop_sighup_handler() -> None:
    import contextvars
    import os
    import signal
    from types import SimpleNamespace

    loop = asyncio.get_running_loop()
    ctx_var: contextvars.ContextVar[str] = contextvars.ContextVar("sighup_ctx", default="unset")
    hits: list[tuple[str, str]] = []

    def existing_cb(tag: str) -> None:
        hits.append((tag, ctx_var.get()))

    tok = ctx_var.set("outer")
    loop.add_signal_handler(signal.SIGHUP, existing_cb, "orig")
    ctx_var.reset(tok)
    try:
        os.kill(os.getpid(), signal.SIGHUP)
        await asyncio.sleep(0.05)
        assert hits == [("orig", "outer")]

        class _NormalSession:
            def __init__(self) -> None:
                self.app = SimpleNamespace(
                    is_running=True,
                    is_done=False,
                    exit=lambda exception=None: None,
                )
                self.default_buffer = SimpleNamespace(text="")

            async def prompt_async(self, *_args, pre_run=None, **_kwargs):
                if pre_run is not None:
                    pre_run()
                return "hello"

        result, _ = await input_runtime._prompt_async_result(
            session=cast("PromptSession", _NormalSession()),
            default_buffer="",
            resolve_prompt_text=lambda: "❯ ",
            prompt_end_state={"emitted": False},
        )
        assert result == "hello"

        os.kill(os.getpid(), signal.SIGHUP)
        await asyncio.sleep(0.05)
        assert hits == [("orig", "outer"), ("orig", "outer")]

        # Also verify SIGHUP during the prompt exits cleanly with EOFCommand
        # and still leaves the loop handler intact afterward.
        class _HangupSession:
            def __init__(self) -> None:
                self._exit_exc: BaseException | None = None
                self._exited = asyncio.Event()
                self.app = SimpleNamespace(
                    is_running=True,
                    is_done=False,
                    exit=self._exit,
                )
                self.default_buffer = SimpleNamespace(text="")

            def _exit(self, exception: BaseException | None = None) -> None:
                self._exit_exc = exception
                self.app.is_done = True
                self._exited.set()

            async def prompt_async(self, *_args, pre_run=None, **_kwargs):
                if pre_run is not None:
                    pre_run()
                os.kill(os.getpid(), signal.SIGHUP)
                await asyncio.wait_for(self._exited.wait(), timeout=2.0)
                assert self._exit_exc is not None
                raise self._exit_exc

        eof_result, _ = await input_runtime._prompt_async_result(
            session=cast("PromptSession", _HangupSession()),
            default_buffer="",
            resolve_prompt_text=lambda: "❯ ",
            prompt_end_state={"emitted": False},
        )
        assert isinstance(eof_result, EOFCommand)
        await asyncio.sleep(0.05)

        count_before_final = len(hits)
        os.kill(os.getpid(), signal.SIGHUP)
        await asyncio.sleep(0.05)
        assert len(hits) == count_before_final + 1
        assert hits[-1] == ("orig", "outer")
    finally:
        loop.remove_signal_handler(signal.SIGHUP)


@pytest.mark.asyncio
async def test_prompt_async_result_preserves_existing_loop_sighup_handler() -> None:
    import signal

    if not hasattr(signal, "SIGHUP"):
        pytest.skip("SIGHUP not available on this platform")
    await _assert_prompt_preserves_loop_sighup_handler()


def test_prompt_async_result_preserves_existing_uvloop_sighup_handler() -> None:
    import signal

    if not hasattr(signal, "SIGHUP"):
        pytest.skip("SIGHUP not available on this platform")
    uvloop = pytest.importorskip("uvloop")
    uvloop.run(_assert_prompt_preserves_loop_sighup_handler())


@pytest.mark.asyncio
async def test_prompt_async_result_preserves_existing_os_sighup_handler() -> None:
    import os
    import signal
    from types import SimpleNamespace

    if not hasattr(signal, "SIGHUP"):
        pytest.skip("SIGHUP not available on this platform")

    class _NormalSession:
        def __init__(self) -> None:
            self.app = SimpleNamespace(
                is_running=True,
                is_done=False,
                exit=lambda exception=None: None,
            )
            self.default_buffer = SimpleNamespace(text="")

        async def prompt_async(self, *_args, pre_run=None, **_kwargs):
            if pre_run is not None:
                pre_run()
            return "ok"

    original = signal.getsignal(signal.SIGHUP)
    try:
        # 1. SIG_IGN without a loop handler is preserved.
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        result, _ = await input_runtime._prompt_async_result(
            session=cast("PromptSession", _NormalSession()),
            default_buffer="",
            resolve_prompt_text=lambda: "❯ ",
            prompt_end_state={"emitted": False},
        )
        assert result == "ok"
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN

        # 2. Custom OS-level callable without a loop handler is preserved and fires.
        os_hits: list[int] = []

        def custom_os_handler(signum: int, _frame: object) -> None:
            os_hits.append(signum)

        signal.signal(signal.SIGHUP, custom_os_handler)
        os.kill(os.getpid(), signal.SIGHUP)
        assert os_hits == [signal.SIGHUP]

        result, _ = await input_runtime._prompt_async_result(
            session=cast("PromptSession", _NormalSession()),
            default_buffer="",
            resolve_prompt_text=lambda: "❯ ",
            prompt_end_state={"emitted": False},
        )
        assert result == "ok"
        assert signal.getsignal(signal.SIGHUP) is custom_os_handler
        os.kill(os.getpid(), signal.SIGHUP)
        assert os_hits == [signal.SIGHUP, signal.SIGHUP]
    finally:
        signal.signal(signal.SIGHUP, original)
