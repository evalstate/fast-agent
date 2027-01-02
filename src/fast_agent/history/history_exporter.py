"""
History export utilities for agents.

Provides a minimal, type-friendly way to save an agent's message history
without using control strings. Uses the existing serialization helpers
to choose JSON (for .json files) or Markdown-like delimited text otherwise.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from mcp_types import TextContent

from fast_agent.constants import CONTROL_MESSAGE_SAVE_HISTORY
from fast_agent.history.turns import is_user_prompt
from fast_agent.mcp.prompt_serialization import (
    multipart_messages_to_delimited_format,
    to_json_bytes,
)
from fast_agent.session.atomic_io import atomic_write_bytes
from fast_agent.utils.text import strip_casefold

if TYPE_CHECKING:
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.types import PromptMessageExtended


def history_export_target(message: PromptMessageExtended) -> str | None:
    """Recognize the legacy export command only in a plain user prompt."""
    if (
        not is_user_prompt(message)
        or message.is_template
        or message.tool_calls
        or message.tool_results
        or len(message.content) != 1
        or not isinstance(block := message.content[0], TextContent)
    ):
        return None
    command, _, target = block.text.partition(" ")
    return target.strip() if command == CONTROL_MESSAGE_SAVE_HISTORY else None


class HistoryExporter:
    """Utility for exporting agent history to a file."""

    @staticmethod
    async def save(
        agent: AgentProtocol,
        filename: str | None = None,
        *,
        compact: bool = False,
        cancelled: threading.Event | None = None,
    ) -> str:
        """
        Save the given agent's message history to a file.

        If filename ends with ".json", the history is saved in MCP JSON format.
        Otherwise, it is saved in a human-readable Markdown-style format.

        Args:
            agent: The agent whose history will be saved.
            filename: Optional filename. If None, a default timestamped name is generated.
            compact: Write JSON without indentation (for frequent checkpoint saves).

        Returns:
            The path that was written to.
        """
        # Determine a default filename when not provided
        if not filename:
            from datetime import datetime

            timestamp = datetime.now().strftime("%y_%m_%d_%H_%M")
            target = f"{timestamp}-conversation.json"
        else:
            target = filename

        messages = agent.message_history
        target_path = Path(target).expanduser()
        # Serialize on the event loop so the snapshot is consistent, then
        # hand the (potentially multi-MB) atomic fsynced write to a worker thread.
        if strip_casefold(target_path.suffix) == ".json":
            from fast_agent.session.history_agent import HistoryAgent

            metadata = None
            if isinstance(agent, HistoryAgent) and agent.include_session_transcript:
                from fast_agent.ptc.transcript import session_transcript_metadata

                metadata = session_transcript_metadata(messages)
            payload = to_json_bytes(messages, indent=None if compact else 2, metadata=metadata)
        else:
            payload = "\n".join(multipart_messages_to_delimited_format(messages)).encode("utf-8")

        cancel_event = cancelled if cancelled is not None else threading.Event()
        loop = asyncio.get_running_loop()
        exec_fut = loop.run_in_executor(
            None,
            functools.partial(atomic_write_bytes, target_path, payload, cancelled=cancel_event),
        )
        try:
            await asyncio.shield(exec_fut)
        except BaseException:
            cancel_event.set()
            while not exec_fut.done():
                with contextlib.suppress(BaseException):
                    await asyncio.shield(exec_fut)
            raise
        return str(target_path)
