"""Opt-in Live scrollback for one owned journal. No app, controller or wake pump."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from rich.text import Text

from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.session.journal.commands import dispatch, format_preview, parse_navigation
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, TextEvent, make_selection_sheet
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.utils.text import sanitize_display_text

if TYPE_CHECKING:
    from typing import TextIO

    from fast_agent.session.journal.runtime import LocalSession
    from fast_agent.ui.live.sheet_host import InputEvent
    from fast_agent.ui.live.stream_renderer import TailLine
    from fast_agent.ui.prompt.completion_adapter import CompletionCandidate


class _JournalStream(StreamSession):
    """Keep Live's editor and turn supervisor, not its automatic input routes."""

    def __init__(
        self,
        live: LocalSession,
        *,
        input_queue: asyncio.Queue[bytes | None] | None = None,
        output_stream: TextIO | None = None,
    ) -> None:
        self.live = live
        self._eof = False
        self._pending_hc_enters = 0
        store = SessionActivityStore()
        super().__init__(
            store,
            reducer=ActivityReducer(store),
            submit_turn=self._submit,
            input_queue=input_queue,
            output_stream=output_stream,
            enable_clipboard_image_paste=False,
        )
        self.reducer.set_active_agent(self._label)
        self._note(f"Journal · {self._label} · /help · Ctrl+C cancel · /exit")

    @property
    def _label(self) -> str:
        name = sanitize_display_text(self.live.name, preserve_newlines=False)
        return f"{name} · {self.live.cursor.branch}"

    def _note(self, message: str) -> None:
        # Command output is literal, including text read from history.
        text = sanitize_display_text(message, preserve_newlines=True)
        if self.store.active_turn is not None:
            self.reducer.add_notice("info", Text(text))
            return
        self.reducer.append_command_prose(
            self.reducer.create_command_turn(notify=False),
            text,
            agent_name=self._label,
            rich_text=Text(text),
        )
        self.store.notify()

    # No v8 slash completions, provider/file lookups or app shortcuts.
    def _query_completions(
        self, *, requested: bool = False
    ) -> tuple[list[CompletionCandidate], str | None]:
        return [], None

    def _schedule_async_completion_warmup(self) -> None:
        pass

    def _schedule_missing_file_check(self) -> None:
        pass

    def _schedule_draft_attachment_check(self, *, debounce_s: float = 0.15) -> None:
        pass

    async def _handle_shortcut_key(self, name: str) -> bool:
        if name in {"ctrl_c", "ctrl_d", "ctrl_l", "ctrl_t", "escape", "f3", "shift_f3"}:
            return await super()._handle_shortcut_key(name)
        self.set_toast("Journal shortcuts: Ctrl+C cancel · Ctrl+D exit · /help")
        return True

    async def handle_event(self, event: InputEvent) -> None:
        if isinstance(event, PasteEvent):
            text = sanitize_display_text(event.text)
            if is_hc_message(text):
                # Each report has a separate trailing CR. They can arrive late
                # or in a burst, even after the editor or confirmation changes.
                self._pending_hc_enters += 1
                self.set_toast("External deliveries are disabled in journal chat")
                return
            event = TextEvent(text)  # Literal input, never a file or image attachment.
        elif isinstance(event, KeyEvent) and event.name == "enter" and self._pending_hc_enters:
            self._pending_hc_enters -= 1
            return
        if self._active_sheet is None:
            if isinstance(event, KeyEvent) and event.name in {"ctrl_x", "f4"}:
                self.set_toast("Journal commands: /help")
                return
            if isinstance(event, TextEvent) and event.text == "?" and not self.buffer:
                self.set_buffer("?")
                return
        await super().handle_event(event)

    def _build_composer_lines(
        self, *, completions: tuple[list[CompletionCandidate], str | None] | None = None
    ) -> list[TailLine]:
        if self.is_turn_active and not self.buffer:
            return []  # Don't advertise Live's "type to queue" hint.
        return super()._build_composer_lines(completions=completions)

    def _pop_next_queued_input(self) -> None:
        # Never drain unbound input on startup or on retirement of a navigation turn.
        return None

    def _submit_current_buffer(self) -> None:
        if self.is_turn_active:
            self.set_toast("Busy · draft kept · submit again when idle")
            return
        # Up-arrow recall stashes the current draft. A recalled slash command
        # must not consume that stash as if the user had sent a replacement.
        saved = self._history_draft if self.buffer.lstrip().startswith("/") else None
        super()._submit_current_buffer()
        if saved is not None:
            self._restore_draft(saved)

    async def _read_chunk(self, *, tick: float | None = None) -> bytes | None:
        chunk = await super()._read_chunk(tick=tick)
        self._eof = chunk is None
        return chunk

    async def _confirm(self, action: str) -> bool:
        # EOF dismisses open sheets and awaits the turn. The command task may
        # not have started yet; never open a new sheet after the reader leaves.
        if self._eof:
            return False
        self._note("Context and sandbox change. Workspace, tasks and incurred cost do not.")
        sheet = make_selection_sheet(f"{self._label} · {action}?", ["Cancel", action])
        return await self.run_sheet(sheet, kind="blocking") == action

    async def _switch(self, branch: str) -> None:
        target = self.live.show(branch)
        self._note(format_preview(target))
        if await self._confirm(f"Switch to {branch}"):
            await self.live.switch(target)
            self._note(f"Selected {self._label}. No input sent.")

    async def _rewind(self, number: int) -> None:
        cursor = self.live.cursor
        if not 1 <= number <= len(self.live.history.turns()):
            raise ValueError("turn is outside the restorable history")
        pending = self.get_buffer()
        action = f"Rewind before turn {number}"
        if pending:
            action += " and replace unsent draft"
        if not await self._confirm(action):
            return
        draft = await self.live.rewind(number, expected=cursor)
        # The user can edit again during the asynchronous checkout. Confirmation
        # only authorized replacing the exact draft visible when we asked.
        current = self.get_buffer()
        if current and current != pending:
            result = "Kept your newer draft."
        else:
            self.set_buffer_with_caret(sanitize_display_text(draft))
            result = "Draft ready to edit."
        self._note(f"{self._label} · {result} Return: /history branch switch {cursor.branch}")

    async def _dispatch(self, text: str) -> None:
        if not text.lstrip().startswith("/"):
            self.reducer.begin_turn(text, agent_name=self._label)
        reply = await dispatch(self.live, text)
        if reply.response is None:
            self._note(reply.text)
            return
        if self.store.active_turn is None:
            # Explicit /deliver: render the command, not the untrusted payload.
            self.reducer.begin_wake_turn(text, agent_name=self._label)
        # Literal Live prose: markdown finalization can fetch images from URLs
        # or read local files, neither of which is a journal chat capability.
        self.reducer.add_rich_block(
            Text(sanitize_display_text(reply.text)), agent_name=self._label, copyable=True
        )

    async def _submit(self, text: str) -> int:
        code = 0
        try:
            if text.strip().casefold() in {"exit", "quit", "/exit", "/quit"}:
                self.request_exit()
                return 0
            match parse_navigation(text):
                case ("switch", branch):
                    await self._switch(branch)
                case ("rewind", number):
                    await self._rewind(number)
                case None:
                    await self._dispatch(text)
        except asyncio.CancelledError:
            code = 130
            self._note(f"Interrupted · {self._label}")
            raise
        except Exception as exc:
            code = 1
            self._note(f"Journal error: {exc}")
        finally:
            # Cancellation can be delayed across publication and installation.
            self.reducer.set_active_agent(self._label)
            self.reducer.end_turn(exit_code=code, cancelled=code == 130)
        return code


async def run_live(live: LocalSession) -> None:
    """Run journal chat until exit. The caller owns the LocalSession lease."""
    await _JournalStream(live).run()
