"""ACP command IO adapter for shared command handlers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from fast_agent.commands.context import (
    NonInteractiveCommandIOBase,
)
from fast_agent.commands.history_summaries import (
    HistoryOverview,
    build_history_overview,
    history_message_text,
    history_tool_steps,
)
from fast_agent.commands.results import CommandMessage
from fast_agent.commands.status_summaries import SystemPromptSummary

if TYPE_CHECKING:
    from fast_agent.llm.usage_tracking import UsageAccumulator
    from fast_agent.types import PromptMessageExtended


def render_history_turn_text(
    agent_name: str,
    turn: list["PromptMessageExtended"],
    *,
    turn_index: int | None = None,
    total_turns: int | None = None,
) -> str:
    heading = "# history turn"
    if turn_index is not None:
        heading = f"# history turn {turn_index}"
        if total_turns is not None:
            heading = f"{heading}/{total_turns}"

    lines = [heading, "", f"Agent: {agent_name}", ""]
    for message, steps in zip(turn, history_tool_steps(turn), strict=True):
        for step in steps:
            lines.append(f"- {step.call.type_label}: {step.call.tool_name} ({step.status})")
        text = " ".join(history_message_text(message).split())
        if text or not (steps or message.tool_results):
            lines.append(f"- {message.role}: {text or '<no text>'}")

    return "\n".join(lines)


@dataclass(slots=True)
class ACPCommandIO(NonInteractiveCommandIOBase):
    """Minimal ACP IO adapter that captures emitted messages."""

    messages: list[CommandMessage] = field(default_factory=list)
    history_overview: HistoryOverview | None = None
    system_prompt: SystemPromptSummary | None = None

    async def emit(self, message: CommandMessage) -> None:
        self.messages.append(message)

    async def display_history_overview(
        self,
        agent_name: str,
        history: list[PromptMessageExtended],
        usage: "UsageAccumulator" | None = None,
    ) -> None:
        self.history_overview = build_history_overview(history)

    async def display_history_turn(
        self,
        agent_name: str,
        turn: list["PromptMessageExtended"],
        *,
        turn_index: int | None = None,
        total_turns: int | None = None,
    ) -> None:
        await self.emit(
            CommandMessage(
                text=render_history_turn_text(
                    agent_name,
                    turn,
                    turn_index=turn_index,
                    total_turns=total_turns,
                ),
                agent_name=agent_name,
            )
        )

    async def display_system_prompt(
        self,
        agent_name: str,
        system_prompt: str,
        *,
        server_count: int = 0,
    ) -> None:
        self.system_prompt = SystemPromptSummary(
            agent_name=agent_name,
            system_prompt=system_prompt,
            server_count=server_count,
        )
