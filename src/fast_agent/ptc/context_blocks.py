"""Context blocks fast-agent adds to user messages for the model, not typed by the user."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from mcp_types import TextContent

from fast_agent.constants import (
    FAST_AGENT_COMPACTION_CHANNEL,
    FAST_AGENT_PROVIDER_CHECKPOINT,
    MCP_EVENTS_BLOCK_META,
    MCP_SKILLS_FINGERPRINT_META,
    MCP_TASKS_BLOCK_META,
    OPENAI_COMPACTION_ITEMS,
    OPENAI_COMPACTION_TRIGGER,
)
from fast_agent.history.turns import is_user_prompt
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.ptc.catalog import TOOL_SOURCES_FINGERPRINT_META
from fast_agent.ptc.definitions import (
    DEFINITION_VERSIONS_META,
    TOOL_CHANGES_META,
    visible_signatures,
)
from fast_agent.ptc.mentions import ORIGINAL_TEXT_META, TOOL_DEFINITIONS_META
from fast_agent.ptc.session_helpers import HELPER_NOTICE_META, HELPERS_META
from fast_agent.ptc.vocabulary import PTC_VOCABULARY_META

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from mcp_types import ContentBlock

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended


_CHECKPOINT_CHANNELS: Final = frozenset(
    {FAST_AGENT_COMPACTION_CHANNEL, FAST_AGENT_PROVIDER_CHECKPOINT, OPENAI_COMPACTION_ITEMS}
)


def notice_target_index(
    messages: Sequence[PromptMessageExtended],
    *,
    allow_tool_results: bool = False,
) -> int | None:
    """Index in ``messages`` eligible for generated context notices, or ``None``.

    Turn-start calls only annotate a trailing user prompt so synthetic continuations
    (media, compaction, hook/finalizer messages) and compaction triggers stay untouched.
    Mid-turn tool-loop calls also allow the latest tool-result message after the last
    assistant reply so model-initiated connects reach the model before the next turn.
    """
    if not messages:
        return None
    if not allow_tool_results:
        last = messages[-1]
        if not is_user_prompt(last) or OPENAI_COMPACTION_TRIGGER in (last.channels or {}):
            return None
        return len(messages) - 1
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.role == "assistant":
            return None
        if OPENAI_COMPACTION_TRIGGER in (message.channels or {}):
            continue
        if is_user_prompt(message) or (message.role == "user" and bool(message.tool_results)):
            return index
    return None


def recent_ptc_messages(
    messages: Sequence[PromptMessageExtended],
) -> Iterator[PromptMessageExtended]:
    """Walk backwards through messages still available in full after compaction."""
    for message in reversed(messages):
        if not _CHECKPOINT_CHANNELS.isdisjoint(message.channels or {}):
            break
        yield message


def helpers_announced(messages: Sequence[PromptMessageExtended], epoch: int) -> bool:
    """Receipts count until compaction or a new LLM attachment."""
    for message in recent_ptc_messages(messages):
        if any((block.meta or {}).get(HELPER_NOTICE_META) == epoch for block in message.content):
            return True
        for result in (message.tool_results or {}).values():
            info = (result.meta or {}).get(HELPERS_META)
            if isinstance(info, dict) and info.get("epoch") == epoch and info.get("saved"):
                return True
    return False


def shown_definitions(messages: Sequence[PromptMessageExtended]) -> dict[str, str | None]:
    """Latest visible exposure of each name, stopping at the active checkpoint.

    Recheck the actual text: discarding a search or truncating its result is not an
    exposure. Generated notices on a result message supersede the sandbox output.
    """
    shown: dict[str, str | None] = {}

    def collect(text: str, meta: dict[str, object]) -> None:
        versions = meta.get(DEFINITION_VERSIONS_META)
        if versions == {}:
            return
        for name, signature in visible_signatures(text):
            if versions is None:  # Pre-versioning history.
                shown.setdefault(name, signature)
            elif isinstance(versions, dict) and isinstance(version := versions.get(name), str):
                shown.setdefault(name, version)

    for message in recent_ptc_messages(messages):
        for block in reversed(message.content):
            if not isinstance(block, TextContent):
                continue
            meta = block.meta or {}
            if TOOL_DEFINITIONS_META in meta or TOOL_CHANGES_META in meta:
                collect(block.text, meta)
                removed = meta.get(TOOL_CHANGES_META)
                if isinstance(removed, list):
                    for name in removed:
                        if isinstance(name, str) and f"- `{name}`" in block.text:
                            shown.setdefault(name, None)
            elif TOOL_SOURCES_FINGERPRINT_META in meta:
                carried = meta.get(DEFINITION_VERSIONS_META)
                if isinstance(carried, dict):
                    for name, version in carried.items():
                        if isinstance(name, str) and isinstance(version, str):
                            shown.setdefault(name, version)
        for result in reversed((message.tool_results or {}).values()):
            if PTC_VOCABULARY_META in (result.meta or {}):
                for block in result.content:
                    if isinstance(block, TextContent):
                        collect(block.text, result.meta or {})
    return shown


def is_generated_ptc_context_block(block: ContentBlock) -> bool:
    """Whether ``block`` is a generated context block (PTC roster/definitions, MCP events, or MCP skills)."""
    meta = block.meta
    return bool(meta) and (
        TOOL_SOURCES_FINGERPRINT_META in meta
        or HELPER_NOTICE_META in meta
        or TOOL_DEFINITIONS_META in meta
        or TOOL_CHANGES_META in meta
        or MCP_EVENTS_BLOCK_META in meta
        or MCP_TASKS_BLOCK_META in meta
        or MCP_SKILLS_FINGERPRINT_META in meta
    )


def user_authored_content(
    blocks: Iterable[ContentBlock], *, as_typed: bool = False
) -> list[ContentBlock]:
    """Skip generated blocks, optionally restoring typed text on a copy for display."""
    content: list[ContentBlock] = []
    for block in blocks:
        if is_generated_ptc_context_block(block):
            continue
        if as_typed and isinstance(block, TextContent):
            original = (block.meta or {}).get(ORIGINAL_TEXT_META)
            if isinstance(original, str) and original != block.text:
                block = block.model_copy(update={"text": original})
        content.append(block)
    return content


def user_authored_text(blocks: Iterable[ContentBlock]) -> str:
    """Newline-joined text as typed, for user-facing previews."""
    return "\n".join(
        text
        for block in user_authored_content(blocks, as_typed=True)
        if (text := get_text(block)) is not None
    )
