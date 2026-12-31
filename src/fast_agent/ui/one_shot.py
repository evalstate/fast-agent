"""Select the output-only view without loading live UI on fallback paths."""

from __future__ import annotations

from contextlib import asynccontextmanager, nullcontext
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from contextlib import AbstractContextManager

    from fast_agent.core.agent_app import AgentApp
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.types import PromptMessageExtended
    from fast_agent.ui.live.one_shot import OneShotScrollback

type OneShotPayload = str | PromptMessageExtended | list[PromptMessageExtended]


@asynccontextmanager
async def one_shot_display(
    agent_app: AgentApp,
    agent: AgentProtocol,
    prompt_payload: OneShotPayload,
    *,
    enabled: bool,
    fallback: AbstractContextManager[None] | None = None,
) -> AsyncGenerator[OneShotScrollback | None]:
    """Bind a scrollback view, or let the caller own the fallback output."""
    if enabled:
        from fast_agent.ui.terminal_streams import supports_one_shot_scrollback

        if supports_one_shot_scrollback():
            context = agent.context
            config = context.config if context is not None else None
            if config is not None and config.logger.show_chat:
                from fast_agent.ui.live.one_shot import one_shot_scrollback

                async with one_shot_scrollback(agent_app, agent, prompt_payload) as view:
                    yield view
                return

    with fallback if fallback is not None else nullcontext():
        yield None
