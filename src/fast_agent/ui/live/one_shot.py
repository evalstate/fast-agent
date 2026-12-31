"""Output-only live scrollback for a single CLI turn."""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from typing import TYPE_CHECKING, Any

from fast_agent.config.logging import TUISettings
from fast_agent.core.logging.transport import AsyncEventBus
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.ui.console import capture_console_for_live
from fast_agent.ui.display_suppression import display_tools_enabled, suppress_tool_display
from fast_agent.ui.live.display_adapter import LiveDisplay, LiveProgressBusListener
from fast_agent.ui.live.frame_scheduler import FrameScheduler
from fast_agent.ui.live.model import AssistantProseItem, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.styles import sanitize_display_text
from fast_agent.ui.progress_display import progress_display
from fast_agent.ui.streaming.display import NullStreamingHandle

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator

    from rich.text import Text

    from fast_agent.config import Settings
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.interfaces import AgentProtocol


class OneShotScrollback(LiveDisplay):
    def __init__(
        self, store: SessionActivityStore, reducer: ActivityReducer, *, config: Settings | None
    ) -> None:
        super().__init__(
            store, reducer, config=config, on_assistant_response=self._acknowledge_response
        )
        self._last_response_text = ""

    def _acknowledge_response(self, response: str | Text | PromptMessageExtended) -> None:
        # Capture the same source text the CLI will return, before Markdown rewriting/splitting.
        text = (
            response.last_text() or ""
            if isinstance(response, PromptMessageExtended)
            else str(response)
        )
        self._last_response_text = sanitize_display_text(text).strip()

    def finish(self, text: str) -> None:
        """Supply the answer if the producer did not already emit it."""
        final_text = sanitize_display_text(text).strip()
        turn = self.store.active_turn
        if not final_text or final_text == self._last_response_text or turn is None:
            return

        # Reconcile an unfinished stream; otherwise append without rewriting earlier prose.
        agent_name = turn.agent_name
        prose_ids: set[str] = set()
        for item in reversed(turn.items):
            if (
                isinstance(item, AssistantProseItem)
                and item.rich_text is None
                and item.agent_name == agent_name
            ):
                if item.streaming:
                    prose_ids.add(item.item_id)
                break
        self.reducer.finalize_prose(text, agent_name=agent_name, streamed_prose_ids=prose_ids)


class _ParallelScrollback(OneShotScrollback):
    """Keep tool activity, but don't mix concurrent child prose in the same tail."""

    @contextmanager
    def streaming_assistant_message(self, **kwargs: Any) -> Generator[NullStreamingHandle]:
        yield NullStreamingHandle()

    async def show_assistant_message(self, *args: Any, **kwargs: Any) -> None:
        pass


@asynccontextmanager
async def one_shot_scrollback(
    agent_app: AgentApp,
    agent_obj: AgentProtocol,
    prompt_payload: str | PromptMessageExtended | list[PromptMessageExtended],
) -> AsyncGenerator[OneShotScrollback]:
    """Paint a turn on a TTY chosen by the caller, without installing any input driver."""
    context = agent_obj.context
    settings = context.config if context is not None else None
    tui = settings.tui if settings is not None else TUISettings()
    show_tools = (settings is None or settings.logger.show_tools) and display_tools_enabled()
    progress_display.stop()

    store = SessionActivityStore()
    reducer = ActivityReducer(store, tools_expand=tui.tools_expand, reasoning_mode=tui.reasoning)
    renderer = PrimaryStreamRenderer(
        sys.stdout,
        # `none` is receipt-only in interactive Live; one-shot output keeps the
        # existing minimal receipt behavior documented for one-shot prompts.
        disclosure="minimal" if tui.detail == "none" else tui.detail,
        glyph_mode=tui.glyphs,
        interactive=False,
    )
    display_type = (
        _ParallelScrollback if getattr(agent_obj, "fan_out_agents", ()) else OneShotScrollback
    )
    display = display_type(store, reducer, config=settings)

    output_failed = False

    def redraw() -> None:
        nonlocal output_failed
        if not output_failed:
            try:
                renderer.render(store)
            except OSError:
                output_failed = True

    scheduler = FrameScheduler(redraw)
    unsubscribe = store.subscribe(lambda _version: scheduler.mark_dirty())
    bus = AsyncEventBus.get()
    listener = f"live-one-shot-{id(store):x}"
    if show_tools:
        # Bus callbacks may run in a task outside this request's display scope.
        bus.add_listener(listener, LiveProgressBusListener(store=store, reducer=reducer))

    cancelled = False
    exit_code = 0
    try:
        with (
            nullcontext() if show_tools else suppress_tool_display(),
            agent_app.use_display(display),
            capture_console_for_live(
                lambda line, is_err: reducer.add_notice("warning" if is_err else "info", line),
                stderr_on_stdout_tty_only=True,
            ),
        ):
            reducer.begin_turn(_prompt_text(prompt_payload), agent_name=agent_obj.name)
            yield display
    except asyncio.CancelledError:
        cancelled = True
        exit_code = 1
        raise
    except BaseException:
        exit_code = 1
        raise
    finally:
        unsubscribe()
        scheduler.close()
        if show_tools:
            bus.remove_listener(listener)
        reducer.end_turn(exit_code=exit_code, cancelled=cancelled)
        if not output_failed:
            with suppress(OSError):
                renderer.flush_sealed(store)


def _prompt_text(payload: str | PromptMessageExtended | list[PromptMessageExtended]) -> str:
    if isinstance(payload, str):
        return payload
    messages = payload if isinstance(payload, list) else [payload]
    return next(
        (message.all_text() for message in reversed(messages) if message.role == "user"), ""
    )
