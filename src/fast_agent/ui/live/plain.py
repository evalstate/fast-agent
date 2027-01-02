"""Line-oriented REPL host for pipes and terminals without a Live editor."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import suppress
from contextvars import ContextVar
from typing import TYPE_CHECKING

from fast_agent.commands.results import CommandOutcome
from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.integrations.herdr_lifecycle import report_prompt_mark
from fast_agent.ui.command_payloads import AttachCommand, HashAgentCommand, ShellCommand
from fast_agent.ui.display_suppression import suppress_interactive_display
from fast_agent.ui.live.command_io import LiveCommandIO
from fast_agent.ui.live.controller import background_wake_pump
from fast_agent.ui.live.model import LifecycleNoticeItem
from fast_agent.ui.prompt.attachment_tokens import append_attachment_tokens
from fast_agent.ui.terminal_streams import preserve_tty_blocking
from fast_agent.utils.text import sanitize_display_text

if TYPE_CHECKING:
    from typing import TextIO

    from fast_agent.commands.results import CommandMessage
    from fast_agent.config import Settings
    from fast_agent.ui.command_payloads import CommandPayload
    from fast_agent.ui.live.command_io import _LiveDispatchArgs
    from fast_agent.ui.live.controller import LiveSessionController
    from fast_agent.ui.live.model import BoundWakePayload


class _PlainCommandIO(LiveCommandIO):
    """Stage mentions for the next user message without an editable text buffer."""

    def __init__(self, agent_name: str, settings: Settings) -> None:
        super().__init__(agent_name=agent_name, settings=settings)
        self.attachments: list[str] = []

    async def emit(self, message: CommandMessage) -> None:
        stream = sys.stderr if message.channel in {"warning", "error"} else sys.stdout
        print(message.plain_text(), file=stream, flush=True)

    async def execute_payload(
        self, payload: CommandPayload, *, args: _LiveDispatchArgs
    ) -> CommandOutcome | None:
        # Reject known editor-only actions *before* spawning a shell or delegating.
        if (isinstance(payload, ShellCommand) and payload.output_to_prompt) or (
            isinstance(payload, HashAgentCommand) and payload.message and not payload.quiet
        ):
            outcome = CommandOutcome()
            outcome.add_message("This command requires a Live editor.", channel="warning")
            return outcome
        if isinstance(payload, AttachCommand) and not (
            payload.paths or payload.clear or payload.error
        ):
            outcome = CommandOutcome()
            outcome.add_message("Usage: /attach <file-or-url> or /attach clear", channel="warning")
            return outcome

        outcome = await super().execute_payload(payload, args=args)
        if outcome is None:
            return None
        if args.actions.clear_attachments:
            self.attachments.clear()
        if outcome.buffer_prefill is not None:
            if args.actions.append_prefill:
                self.attachments.append(outcome.buffer_prefill)
            elif args.actions.history_navigated:
                outcome.add_message(
                    f"Unsent draft: {sanitize_display_text(outcome.buffer_prefill)}"
                )
            else:
                outcome.add_message("Cannot edit a prompt draft in plain mode.", channel="warning")
            outcome.buffer_prefill = None
        return outcome

    def prepare_prompt(self, text: str) -> str:
        if not self.attachments or is_hc_message(text):
            return text
        prompt = append_attachment_tokens(text, self.attachments)
        self.attachments.clear()
        return prompt


async def _read_plain_line() -> str:
    if os.name == "posix" and sys.stdin.isatty():
        # Canonical terminals report readability once a line (or EOF) is ready.
        # Unregister on Ctrl+C so a cancelled prompt cannot steal the next line.
        loop = asyncio.get_running_loop()
        fd = sys.stdin.fileno()
        ready = asyncio.Event()
        with preserve_tty_blocking(fd):
            loop.add_reader(fd, ready.set)
            try:
                await ready.wait()
            finally:
                loop.remove_reader(fd)
        return sys.stdin.readline()

    from fast_agent.utils.async_utils import run_in_daemon_thread

    return await run_in_daemon_thread(sys.stdin.readline, name="fast-agent-input")


# A blocking readline cannot be cancelled. If Ctrl+C restarts the REPL in
# this task, adopt that same read rather than racing it with a second thread.
_interrupted_read: ContextVar[tuple[TextIO, asyncio.Task[str]] | None] = ContextVar(
    "interrupted_read", default=None
)


async def run_plain_input(
    controller: LiveSessionController, default_prompt: str, settings: Settings
) -> str:
    """Serialize user and wake turns around a single outstanding stdin read."""
    store = controller.store
    terminal = sys.stdin.isatty() and sys.stdout.isatty()
    report_status = terminal and bool(store.world.herdr_terminal_id)
    io = _PlainCommandIO(controller.current_agent, settings)
    pending = default_prompt
    interrupted = _interrupted_read.get()
    _interrupted_read.set(None)
    reader = interrupted[1] if interrupted and interrupted[0] is sys.stdin else None
    loop = asyncio.get_running_loop()
    wake: asyncio.Future[BoundWakePayload] = loop.create_future()

    async def next_turn() -> str | BoundWakePayload:
        nonlocal reader, wake
        if terminal:
            print("> ", end="", flush=True)
        if report_status:
            report_prompt_mark("A")
        if reader is None:
            reader = asyncio.create_task(_read_plain_line())
        if wake.done():
            wake = loop.create_future()
        await asyncio.wait((reader, wake), return_when=asyncio.FIRST_COMPLETED)
        # A dispatched wake is already drained. Keep the reader (even a completed
        # line or EOF) for the next iteration in that case.
        if wake.done():
            if terminal:
                print(flush=True)
            return wake.result()
        completed, reader = reader, None
        return completed.result()

    def flush_notices() -> None:
        for item in store.all_items():
            if isinstance(item, LifecycleNoticeItem) and item.kind in {"warning", "error"}:
                print(item.message, file=sys.stderr, flush=True)
        controller.reducer.clear_transcript(notify=False)

    pump = asyncio.create_task(
        background_wake_pump(
            prompt_provider=controller.prompt_provider,
            get_agent_name=lambda: controller.current_agent,
            is_idle=lambda: reader is not None and not reader.done() and not wake.done(),
            dispatch_wake_payload=lambda payload: wake.set_result(payload),
        )
    )
    try:
        with suppress_interactive_display():
            flush_notices()
            while not controller.exit_requested:
                turn = pending or await next_turn()
                pending = ""
                if isinstance(turn, str):
                    if not turn or turn.strip().casefold() in {"exit", "stop"}:
                        break
                    turn = turn.rstrip("\r\n")
                    if not turn.strip():
                        continue
                controller.last_response_turn_id = None
                if report_status:
                    report_prompt_mark("C")
                status = await controller.execute_turn(turn, command_io=io)
                if controller.last_response_turn_id is not None:
                    print(controller.last_response, flush=True)
                flush_notices()
                if report_status:
                    report_prompt_mark(f"D;{status}")
                pending = controller.pop_next_queued_text() or ""
    finally:
        pump.cancel()
        if reader is not None:
            if os.name == "posix" and sys.stdin.isatty() and not reader.done():
                reader.cancel()
                with suppress(asyncio.CancelledError):
                    await reader
            else:
                _interrupted_read.set((sys.stdin, reader))
        with suppress(asyncio.CancelledError):
            await pump
    return controller.last_response
