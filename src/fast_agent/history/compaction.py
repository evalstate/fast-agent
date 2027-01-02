"""
Conversation history compaction.

Replaces older history with a model-generated checkpoint summary while keeping
leading template messages and the most recent turns verbatim. The summary is a
user message carrying a ``fast-agent-compaction`` channel with the prompt and
counts used, so the operation stays inspectable after the fact.

Used by the ``/compact`` command and the automatic post-turn trigger
(``fast_agent.hooks.compaction``).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

from mcp_types import ContentBlock, EmbeddedResource, ImageContent, ResourceLink, TextContent

from fast_agent import trace
from fast_agent.constants import (
    COPILOT_REASONING_OPAQUE,
    FAST_AGENT_COMPACTION_CHANNEL,
    FAST_AGENT_PENDING_MEDIA_ATTACHMENTS,
    FAST_AGENT_SYNTHETIC_FINAL_CHANNEL,
    GOOGLE_SIGNED_PARTS,
    OPENAI_COMPACTION_ITEMS,
    OPENAI_REASONING_ENCRYPTED,
    REASONING,
)
from fast_agent.core.logging.logger import get_logger
from fast_agent.event_progress import ProgressAction
from fast_agent.history.turns import is_user_prompt, total_user_turns, user_turn_starts
from fast_agent.llm.compaction_support import (
    COMPACT_AT_MIN_TOKENS,
    CompactionStrategy,
    CompactionSupport,
    compaction_trigger_tokens,
    extract_context_limit_from_error,
    is_context_length_overflow_error,
    read_compaction_metadata,
    resolve_compaction_support,
)
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.tool_result_metadata import tool_result_media_preview_exclusion
from fast_agent.trace.runtime import copy_for_inference
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.utils.count_display import format_bytes

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    from mcp import Tool

    from fast_agent.config import CompactionSettings
    from fast_agent.context import Context
    from fast_agent.interfaces import FastAgentLLMProtocol
    from fast_agent.llm.usage_tracking import UsageAccumulator
    from fast_agent.session.journal.managed_compaction import Summary
    from fast_agent.session.session_manager import Session, SessionManager
    from fast_agent.types import PromptMessageExtended

logger = get_logger(__name__)

DEFAULT_COMPACTION_PROMPT = """\
You are performing a CONTEXT CHECKPOINT COMPACTION. Write a handoff summary of this \
conversation for another LLM that will resume the work with no other context.

Include:
- The user's goals and key decisions made so far
- Current progress and important results (including key tool outputs)
- Important context, constraints, or user preferences
- What remains to be done (clear next steps)
- Any critical data, file paths, identifiers, or references needed to continue
- Distinguish durable state from ephemeral runtime state. Do not claim that a tool or \
capability is currently available or unavailable; tell the resumed model to check its \
current declarations.

Be concise, structured, and focused on helping the next LLM seamlessly continue the work. \
Respond with the summary only."""


def resolve_compaction_prompt(settings: "CompactionSettings | None") -> str:
    """Resolve the active summarization prompt (config override or built-in)."""
    configured = settings.configured_prompt() if settings else None
    return configured or DEFAULT_COMPACTION_PROMPT


LEGACY_SUMMARY_NOTICE = (
    "Earlier conversation history was compacted into the checkpoint summary below. "
    "Treat it as authoritative context for the work completed so far."
)
SUMMARY_NOTICE = (
    "Earlier conversation history was compacted into the checkpoint summary below. "
    "Treat completed work and durable state as authoritative. Current system and developer "
    "instructions, configuration, and declared tools override conflicting runtime-state "
    "claims in the summary."
)

_CHARS_PER_TOKEN = 4
_IMAGE_TOKENS: Final = 2000
_MIN_COMPACTABLE_MESSAGES = 2
_SUMMARY_TOKEN_ALLOWANCE = 2048
_OPAQUE_CONTEXT_CHANNELS = frozenset(
    {COPILOT_REASONING_OPAQUE, OPENAI_COMPACTION_ITEMS, OPENAI_REASONING_ENCRYPTED}
)
MID_TURN_RECENT_TOOL_EXCHANGES = 3


class CompactionSkipped(Exception):
    """Raised when there is nothing useful to compact."""


class CompactionError(Exception):
    """Raised when a compaction attempt fails; history is left untouched."""


class CompactableAgent(Protocol):
    """Agent surface required for compaction."""

    @property
    def name(self) -> str: ...

    @property
    def message_history(self) -> list[PromptMessageExtended]: ...

    def load_message_history(self, messages: list[PromptMessageExtended] | None) -> None: ...

    @property
    def usage_accumulator(self) -> "UsageAccumulator | None": ...

    @property
    def llm(self) -> "FastAgentLLMProtocol | None": ...

    @property
    def context(self) -> "Context | None": ...


@dataclass(frozen=True, slots=True)
class CompactionPlan:
    """Retention plan for a history, computed without any model call."""

    templates: list[PromptMessageExtended]
    compact_region: list[PromptMessageExtended]
    retained_tail: list[PromptMessageExtended]
    retained_prompt: list[PromptMessageExtended] = field(default_factory=list)
    """Prompt of the turn the tail continues: summarised, and also kept verbatim."""
    retained_prompt_index: int = 0
    """Index of ``retained_prompt`` in the planned history."""

    @property
    def retained(self) -> list[PromptMessageExtended]:
        """Messages kept after the summary, in order."""
        return self.retained_prompt + self.retained_tail

    @property
    def messages_before(self) -> int:
        return len(self.templates) + len(self.compact_region) + len(self.retained_tail)


@dataclass(frozen=True, slots=True)
class CompactionResult:
    """Outcome of a completed compaction."""

    agent_name: str
    summary_text: str
    messages_before: int
    messages_after: int
    tokens_before: int | None
    tokens_after_estimate: int
    context_window: int | None
    archive_file: str | None
    strategy: CompactionStrategy = CompactionStrategy.SUMMARY
    """``summary`` for fast-agent's own summary, or the provider-native strategy."""
    checkpoint_bytes: int | None = None
    """Encrypted size of a provider-native checkpoint; unset for summaries."""

    @property
    def is_native(self) -> bool:
        return self.strategy != CompactionStrategy.SUMMARY


def describe_provider_checkpoint(
    description: str, *, opaque_bytes: int, archive_file: str | None
) -> str:
    """Visible text of a provider-native checkpoint: what it is, its size, its archive."""
    archive = archive_file or "none (session history disabled)"
    return f"{description}\nEncrypted size: {format_bytes(opaque_bytes)}. Archive: {archive}."


def is_compaction_message(message: PromptMessageExtended) -> bool:
    """True when the message is a compaction checkpoint summary."""
    return bool(message.channels and FAST_AGENT_COMPACTION_CHANNEL in message.channels)


def is_compacted_tail(messages: Sequence[PromptMessageExtended]) -> bool:
    """Whether the newest harness checkpoint has no subsequent provider reply."""
    last_reply = None
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        channels = message.channels or {}
        if FAST_AGENT_COMPACTION_CHANNEL in channels:
            metadata = read_compaction_metadata(message)
            retained = metadata.retained_messages if metadata else None
            # Without a retention boundary we can't trust a potentially retained reply.
            return last_reply is None or retained is None or last_reply <= index + retained
        if (
            last_reply is None
            and message.role == "assistant"
            and FAST_AGENT_SYNTHETIC_FINAL_CHANNEL not in channels
        ):
            last_reply = index
    return False


def normalize_compaction_notice(message: PromptMessageExtended) -> None:
    """Update legacy checkpoint guidance without altering its summary or metadata."""
    if not is_compaction_message(message):
        return
    for content in message.content:
        if isinstance(content, TextContent) and LEGACY_SUMMARY_NOTICE in content.text:
            content.text = content.text.replace(LEGACY_SUMMARY_NOTICE, SUMMARY_NOTICE, 1)
            return


def should_auto_compact(
    usage: "UsageAccumulator | None",
    settings: "CompactionSettings",
    *,
    llm: "FastAgentLLMProtocol | None" = None,
    projected_context_tokens: int | None = None,
) -> bool:
    """True when observed or projected context usage crossed the compaction trigger."""
    if not settings.auto or usage is None:
        return False
    trigger = compaction_trigger_tokens(llm, settings, usage.context_window_size)
    current = (
        projected_context_tokens
        if projected_context_tokens is not None
        else usage.current_context_tokens
    )
    if trigger is None or current is None or current <= 0:
        return False
    return current >= trigger


def _is_image(content: ContentBlock) -> bool:
    if isinstance(content, ImageContent):
        return True
    if isinstance(content, ResourceLink):
        return bool(content.mime_type and content.mime_type.startswith("image/"))
    if isinstance(content, EmbeddedResource):
        mime_type = content.resource.mime_type
        return bool(mime_type and mime_type.startswith("image/"))
    return False


def estimate_tokens(messages: list[PromptMessageExtended]) -> int:
    """Estimate text and serialized non-image payloads, plus 2000 tokens per image.

    Image cost is a provider-independent placeholder, not a tokenizer estimate.
    Never count image base64 or image resource URLs as text, including in tool
    results and channels. Display-only tool result media previews are excluded.
    """
    return _estimate_tokens(messages, context_only=False)


def estimate_restored_context(messages: Sequence[PromptMessageExtended]) -> int:
    """Estimate history occupancy when no provider count for this state is available."""
    return _estimate_tokens(messages, context_only=True)


def _estimate_tokens(messages: Sequence[PromptMessageExtended], *, context_only: bool) -> int:
    chars = 0
    images = 0
    for message in messages:
        texts: list[str] = []
        for content in message.content:
            if _is_image(content):
                images += 1
                continue
            text = get_text(content)
            if text is not None:
                texts.append(text)
                continue
            try:
                chars += len(content.model_dump_json())
            except Exception:
                chars += 64
        chars += len("\n".join(texts))
        if message.tool_calls:
            for call in message.tool_calls.values():
                try:
                    chars += len(call.model_dump_json())
                except Exception:
                    chars += 64
        if message.tool_results:
            for result in message.tool_results.values():
                image_indices = {
                    index for index, content in enumerate(result.content) if _is_image(content)
                }
                images += len(image_indices)
                try:
                    chars += len(
                        result.model_dump_json(
                            exclude={
                                "content": image_indices,
                                **tool_result_media_preview_exclusion(),
                            }
                        )
                    )
                except Exception:
                    chars += 64
        # A harness checkpoint's channels contain only audit metadata and opaque
        # provider state. Its visible text is the best estimate we have.
        if message.channels and not (context_only and is_compaction_message(message)):
            for name, blocks in message.channels.items():
                if name == GOOGLE_SIGNED_PARTS:
                    continue  # Opaque replay metadata, not additional text.
                if context_only and (
                    name in _OPAQUE_CONTEXT_CHANNELS
                    or (
                        name.startswith("fast-agent-")
                        and name != FAST_AGENT_PENDING_MEDIA_ATTACHMENTS
                    )
                ):
                    continue
                for block in blocks:
                    if _is_image(block):
                        images += 1
                        continue
                    try:
                        chars += len(block.model_dump_json())
                    except Exception:
                        chars += 64
    return max(1, chars // _CHARS_PER_TOKEN + images * _IMAGE_TOKENS)


def _plan_compaction_with_budget(
    history: list[PromptMessageExtended],
    *,
    keep_turns: int,
    max_tokens_after: int | None,
    recent_tool_exchanges: int | None = None,
) -> CompactionPlan:
    """Return a compaction plan, reducing kept turns when the tail is too large."""
    if recent_tool_exchanges is not None:
        if max_tokens_after is None or max_tokens_after <= 0:
            return _plan_mid_turn_compaction(
                history,
                recent_tool_exchanges=max(recent_tool_exchanges, 0),
            )

        plan: CompactionPlan | None = None
        for exchanges_to_keep in range(max(recent_tool_exchanges, 0), -1, -1):
            try:
                candidate = _plan_mid_turn_compaction(
                    history,
                    recent_tool_exchanges=exchanges_to_keep,
                )
            except CompactionSkipped:
                continue
            projected = (
                estimate_tokens(candidate.templates + candidate.retained) + _SUMMARY_TOKEN_ALLOWANCE
            )
            if projected <= max_tokens_after:
                return candidate
            plan = candidate
        if plan is not None:
            # The zero-exchange candidate still retains the current prompt. If it
            # exceeds the budget, summarize that prompt and keep only the pending call.
            return replace(plan, retained_prompt=[], retained_prompt_index=0)
        raise CompactionSkipped("No older tool-loop history to compact.")

    plan = plan_compaction(history, keep_turns=keep_turns)
    if max_tokens_after is None or max_tokens_after <= 0:
        return plan

    candidates = [
        *(plan_compaction(history, keep_turns=keep) for keep in range(max(keep_turns, 0), -1, -1)),
        plan_compaction(history, keep_turns=0, keep_last_exchange=False),
    ]
    for candidate in candidates:
        projected = estimate_tokens(candidate.templates + candidate.retained) + (
            _SUMMARY_TOKEN_ALLOWANCE
        )
        if projected <= max_tokens_after:
            return candidate
    return candidates[-1]


def _plan_mid_turn_compaction(
    history: list[PromptMessageExtended],
    *,
    recent_tool_exchanges: int = MID_TURN_RECENT_TOOL_EXCHANGES,
) -> CompactionPlan:
    """Compact a tool loop while retaining recent complete exchanges and the pending call."""
    template_count = 0
    for message in history:
        if message.is_template:
            template_count += 1
        else:
            break

    templates = list(history[:template_count])
    body = list(history[template_count:])
    if len(body) < _MIN_COMPACTABLE_MESSAGES:
        raise CompactionSkipped("Not enough conversation history to compact.")

    pending_call = body[-1]
    if (
        pending_call.role != "assistant"
        or not pending_call.tool_calls
        or pending_call.stop_reason != LlmStopReason.TOOL_USE
    ):
        raise CompactionSkipped("No trailing pending tool call to preserve.")

    tail_start = len(body) - 1
    cursor = tail_start
    exchanges_kept = 0
    while cursor >= 2 and exchanges_kept < recent_tool_exchanges:
        request = body[cursor - 2]
        result = body[cursor - 1]
        request_ids = set(request.tool_calls or {})
        result_ids = set(result.tool_results or {})
        if (
            request.role != "assistant"
            or request.stop_reason != LlmStopReason.TOOL_USE
            or not request_ids
            or request_ids != result_ids
            or result.role != "user"
        ):
            break
        tail_start = cursor - 2
        cursor -= 2
        exchanges_kept += 1

    compact_region = body[:tail_start]
    if len(compact_region) < _MIN_COMPACTABLE_MESSAGES:
        raise CompactionSkipped("No older tool-loop history to compact.")

    return _plan(templates, body, tail_start)


def _is_final_reply(message: PromptMessageExtended) -> bool:
    return message.role == "assistant" and message.stop_reason != LlmStopReason.TOOL_USE


def _plan(
    templates: list[PromptMessageExtended], body: list[PromptMessageExtended], tail_start: int
) -> CompactionPlan:
    """Compact ``body[:tail_start]``; a tail that starts mid-turn also keeps that turn's prompt.

    The tail always starts at a user prompt or at an assistant message, so a mid-turn
    tail never begins with a tool result or another prompt.
    """
    starts = [start for start in user_turn_starts(body) if start <= tail_start]
    prompt_start = starts[-1] if starts else tail_start
    prompt_end = prompt_start
    if tail_start < len(body):
        while prompt_end < tail_start and is_user_prompt(body[prompt_end]):
            prompt_end += 1
    return CompactionPlan(
        templates=templates,
        compact_region=body[:tail_start],
        retained_tail=body[tail_start:],
        retained_prompt=body[prompt_start:prompt_end],
        retained_prompt_index=len(templates) + prompt_start,
    )


def plan_compaction(
    history: list[PromptMessageExtended],
    *,
    keep_turns: int,
    keep_last_exchange: bool = True,
) -> CompactionPlan:
    """
    Split history into (templates, compact region, retained tail).

    Leading template messages are always preserved. The retained tail starts at a
    user-turn boundary so assistant tool calls stay paired with their results.
    At least the first turn is always eligible for compaction. When no whole turn
    is kept, ``keep_last_exchange`` keeps the last prompt and its final reply.
    """
    template_count = 0
    for message in history:
        if message.is_template:
            template_count += 1
        else:
            break

    templates = list(history[:template_count])
    body = list(history[template_count:])

    if len(body) < _MIN_COMPACTABLE_MESSAGES:
        raise CompactionSkipped("Not enough conversation history to compact.")

    turn_starts = user_turn_starts(body)
    if not turn_starts:
        raise CompactionSkipped("No completed user turns to compact.")

    effective_keep = min(max(keep_turns, 0), len(turn_starts) - 1)
    if effective_keep > 0:
        tail_start = turn_starts[-effective_keep]
    elif (
        keep_last_exchange
        and _is_final_reply(body[-1])
        and len(body) - 1 >= _MIN_COMPACTABLE_MESSAGES
    ):
        tail_start = len(body) - 1
    else:
        tail_start = len(body)

    if tail_start < _MIN_COMPACTABLE_MESSAGES:
        raise CompactionSkipped(
            "Recent turns already cover the whole conversation; nothing older to compact."
        )

    return _plan(templates, body, tail_start)


def build_summary_message(
    summary_text: str,
    *,
    strategy: CompactionStrategy = CompactionStrategy.SUMMARY,
    provider_channels: Mapping[str, list[ContentBlock]] | None = None,
    prompt_text: str | None,
    instructions: str | None,
    messages_compacted: int,
    tokens_before: int | None,
    context_window: int | None,
    model: str | None,
    archive_metadata: dict[str, object] | None = None,
    trigger: str | None = None,
) -> PromptMessageExtended:
    """Build the checkpoint as a user message with a typed compaction channel.

    Provider-native checkpoints also carry ``provider_channels``; their provider
    replays those instead of the visible text, which other providers receive.
    """
    visible = f"[COMPACTED HISTORY]\n{SUMMARY_NOTICE}\n\n{summary_text}"
    metadata: dict[str, object] = {
        "compacted_at": datetime.now(timezone.utc).isoformat(),
        "strategy": strategy,
        "messages_compacted": messages_compacted,
        "tokens_before": tokens_before,
        "context_window": context_window,
        "model": model,
        "prompt": prompt_text,
        "instructions": instructions,
    }
    if trigger is not None:
        metadata["trigger"] = trigger
    if archive_metadata is not None:
        metadata.update(archive_metadata)
    message = Prompt.user(visible)
    message.channels = {
        **(provider_channels or {}),
        FAST_AGENT_COMPACTION_CHANNEL: [
            TextContent(type="text", text=json.dumps(metadata, ensure_ascii=False))
        ],
    }
    return message


def _session_persistence_enabled(agent: CompactableAgent) -> bool:
    from fast_agent.context import get_current_context

    # Isolated child agents can share the host context without owning its session.
    if not getattr(agent, "session_history_persistence_enabled", True):
        return False
    context = agent.context or get_current_context()
    if context and context.acp is not None and context.session_manager is None:
        return False
    config = context.config if context else None
    if config is None:
        return True
    return not config._fast_agent_no_home and config.session_history


def _archive_manager(agent: CompactableAgent) -> SessionManager:
    from fast_agent.context import get_current_context
    from fast_agent.session import get_session_manager

    context = agent.context or get_current_context()
    if context is not None and context.session_manager is not None:
        return context.session_manager
    return get_session_manager()


def _archive_session(agent: CompactableAgent, manager: SessionManager) -> Session:
    from fast_agent.context import get_current_context
    from fast_agent.session.identity import (
        SessionSaveContext,
        normalize_session_store_scope,
        resolve_session_for_save,
    )

    context = agent.context or get_current_context()

    acp_context = context.acp if context else None
    session_context = SessionSaveContext(
        acp_session_id=acp_context.session_id if acp_context else None,
        session_cwd=_resolved_path(acp_context.session_cwd) if acp_context else None,
        session_store_scope=normalize_session_store_scope(
            acp_context.session_store_scope if acp_context else "workspace"
        ),
        session_store_cwd=_resolved_path(acp_context.session_store_cwd) if acp_context else None,
    )
    identity = resolve_session_for_save(
        current_session=None,
        get_manager=lambda cwd: _resolve_active_session_manager(manager, cwd),
        context=session_context,
        seed_metadata={"agent_name": agent.name},
    )
    return identity.session


def _summary_owner(
    agent: CompactableAgent, history: list[PromptMessageExtended]
) -> AbstractAsyncContextManager[Summary | None]:
    if _session_persistence_enabled(agent):
        manager = _archive_manager(agent)
        if manager.format_version == 9:
            from fast_agent.session.journal.managed_compaction import summarize

            return summarize(_archive_session(agent, manager), agent, history)
    return nullcontext()


def _archive_history(
    agent: CompactableAgent,
    history: list[PromptMessageExtended],
) -> str | None:
    """Publish a legacy v8 archive outside history rotation and resume."""
    try:
        from fast_agent.mcp.prompt_serialization import save_messages

        if not _session_persistence_enabled(agent):
            return None
        manager = _archive_manager(agent)
        if manager.format_version != 8:
            raise ValueError("file archives require a v8 session")
        session = _archive_session(agent, manager)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        safe_agent = "".join(c if c.isalnum() or c in "-_" else "_" for c in agent.name)
        filename = f"compacted_{stamp}_{uuid.uuid4().hex}_{safe_agent}.json"
        filepath = session.directory / filename
        with tempfile.NamedTemporaryFile(
            dir=session.directory, prefix=".compaction-", suffix=".json", delete=False
        ) as handle:
            temporary = Path(handle.name)
        try:
            save_messages(history, str(temporary))
            # Publish only complete bytes, without overwriting an existing archive.
            os.link(temporary, filepath)
        finally:
            temporary.unlink(missing_ok=True)
        session.manager.set_current_session(session)
        return str(filepath)
    except RuntimeError as exc:
        if "session manager" in str(exc).lower():
            raise
        logger.warning(
            "Failed to archive pre-compaction history",
            data={"error": str(exc), "error_type": type(exc).__name__},
        )
        return None
    except Exception as exc:
        logger.warning(
            "Failed to archive pre-compaction history",
            data={"error": str(exc), "error_type": type(exc).__name__},
        )
        return None


def _resolve_active_session_manager(
    manager: "SessionManager", cwd: Path | None
) -> "SessionManager":
    if cwd is not None and cwd.resolve() != manager.workspace_dir:
        raise RuntimeError(
            "Compaction archive requested a different cwd than the active session manager."
        )
    return manager


def _resolved_path(raw_path: object | None) -> Path | None:
    if not raw_path:
        return None
    return Path(str(raw_path)).expanduser().resolve()


@contextmanager
def _compacting(
    llm: FastAgentLLMProtocol, action: ProgressAction = ProgressAction.COMPACTING
) -> Generator[None]:
    """Temporarily label side-channel model progress as compaction and mute stream listeners."""
    previous_verb = llm.verb
    has_muted_attr = hasattr(llm, "_stream_listeners_muted")
    previous_muted = getattr(llm, "_stream_listeners_muted", False)
    llm.verb = action
    llm_any = cast("Any", llm)
    if has_muted_attr:
        llm_any._stream_listeners_muted = True
    try:
        yield
    finally:
        llm.verb = previous_verb
        if has_muted_attr:
            llm_any._stream_listeners_muted = previous_muted


@dataclass(frozen=True, slots=True)
class _CheckpointContent:
    """Uniform content for publishing a summary or provider checkpoint."""

    text: str
    strategy: CompactionStrategy
    request_text: str
    prompt_text: str | None
    response: PromptMessageExtended
    provider_channels: Mapping[str, list[ContentBlock]]
    checkpoint_bytes: int | None

    def visible_text(self, archive_name: str | None) -> str:
        if self.checkpoint_bytes is None:
            return self.text
        return describe_provider_checkpoint(
            self.text, opaque_bytes=self.checkpoint_bytes, archive_file=archive_name
        )


DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS: Final[int] = 8_192
_SUMMARY_TRUNCATION_MARKER: Final[str] = "\n[... truncated for compaction summary ...]"


def _truncate_text_block(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    keep = max(max_chars - len(_SUMMARY_TRUNCATION_MARKER), 64)
    return text[:keep] + _SUMMARY_TRUNCATION_MARKER


_SUMMARY_BPE_SAFETY_FACTOR: Final[float] = 0.75


def _trim_summary_source_for_budget(
    summary_source: list[PromptMessageExtended],
    request_text: str,
    *,
    context_window: int | None,
    summary_max_tokens: int,
    budget_scale: float = 1.0,
) -> list[PromptMessageExtended]:
    """Trim oversized old tool outputs/text in a copy of ``summary_source`` if near ``context_window``."""
    if context_window is None or context_window <= 0:
        return summary_source

    request_tokens = estimate_tokens([Prompt.user(request_text)])
    safety_margin = min(2_048, max(256, context_window // 8))
    available = max(256, context_window - summary_max_tokens - safety_margin)
    budget = max(256, int(available * _SUMMARY_BPE_SAFETY_FACTOR * budget_scale))
    if estimate_tokens(summary_source) + request_tokens <= budget:
        return summary_source

    trimmed = [copy_for_inference(msg) for msg in summary_source]
    # Pass 1: progressively shrink oversized tool_results text blocks first (oldest first).
    for char_limit in (4_000, 1_500, 500):
        for msg in trimmed:
            if not msg.tool_results:
                continue
            for result in msg.tool_results.values():
                for block in result.content:
                    if isinstance(block, TextContent) and len(block.text) > char_limit:
                        block.text = _truncate_text_block(block.text, char_limit)
        if estimate_tokens(trimmed) + request_tokens <= budget:
            return trimmed

    # Pass 2: if still over budget, shrink oversized message text blocks as well.
    for char_limit in (4_000, 1_500, 500):
        for msg in trimmed:
            for block in msg.content:
                if isinstance(block, TextContent) and len(block.text) > char_limit:
                    block.text = _truncate_text_block(block.text, char_limit)
        if estimate_tokens(trimmed) + request_tokens <= budget:
            return trimmed

    # Pass 3: shrink and, if needed, drop oldest channels[REASONING] blocks on the copy.
    for char_limit in (4_000, 1_500, 500):
        for msg in trimmed:
            if not msg.channels or REASONING not in msg.channels:
                continue
            for block in msg.channels[REASONING]:
                if isinstance(block, TextContent) and len(block.text) > char_limit:
                    block.text = _truncate_text_block(block.text, char_limit)
        if estimate_tokens(trimmed) + request_tokens <= budget:
            return trimmed

    for msg in trimmed:
        if not msg.channels or REASONING not in msg.channels:
            continue
        reasoning_blocks = list(msg.channels[REASONING])
        updated_channels = dict(msg.channels)
        while reasoning_blocks:
            reasoning_blocks.pop(0)
            if reasoning_blocks:
                updated_channels[REASONING] = list(reasoning_blocks)
            else:
                updated_channels.pop(REASONING, None)
            msg.channels = updated_channels or None
            if estimate_tokens(trimmed) + request_tokens <= budget:
                return trimmed

    # Pass 4: drop oldest messages while keeping valid tool-call/result pairs.
    while len(trimmed) > 1 and estimate_tokens(trimmed) + request_tokens > budget:
        trimmed.pop(0)
        while len(trimmed) > 1 and trimmed[0].tool_results:
            trimmed.pop(0)

    if trimmed and trimmed[0].tool_results:
        trimmed.pop(0)

    # If a single remaining message still exceeds budget, clamp its remaining text blocks.
    if trimmed and estimate_tokens(trimmed) + request_tokens > budget:
        remaining_char_budget = max(128, (budget - request_tokens) * 3)
        for block in trimmed[0].content:
            if isinstance(block, TextContent) and len(block.text) > remaining_char_budget:
                block.text = _truncate_text_block(block.text, remaining_char_budget)

    return trimmed


def _resolve_summary_max_tokens(
    llm: "FastAgentLLMProtocol",
    context_window: int | None,
) -> int:
    summary_max_tokens = (
        min(DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS, max(1_024, context_window // 4))
        if context_window is not None and context_window > 0
        else DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS
    )
    model_info = getattr(llm, "model_info", None)
    default_params = getattr(llm, "default_request_params", None)
    for ceiling in (
        getattr(model_info, "max_output_tokens", None),
        getattr(default_params, "max_tokens", None),
    ):
        if isinstance(ceiling, int) and not isinstance(ceiling, bool) and ceiling > 0:
            summary_max_tokens = min(summary_max_tokens, ceiling)
    return summary_max_tokens


async def _client_summary(
    llm: "FastAgentLLMProtocol",
    summary_source: list[PromptMessageExtended],
    request_text: str,
    prompt_text: str,
    *,
    context_window: int | None = None,
    tools: list[Tool] | None = None,
) -> _CheckpointContent:
    """Summarize with a side-channel call, never running tools."""
    if not tools or not getattr(llm, "supports_compaction_tool_schemas", False):
        tools = None
    summary_max_tokens = _resolve_summary_max_tokens(llm, context_window)
    prepared_source = _trim_summary_source_for_budget(
        summary_source,
        request_text,
        context_window=context_window,
        summary_max_tokens=summary_max_tokens,
    )

    async def generate(
        source: list[PromptMessageExtended], max_tokens: int
    ) -> PromptMessageExtended:
        params = RequestParams(max_tokens=max_tokens)
        if tools:
            params.sampling_tool_choice = "none"
        with _compacting(llm):
            return await llm.generate(source + [Prompt.user(request_text)], params, tools=tools)

    try:
        response = await generate(prepared_source, summary_max_tokens)
    except Exception as exc:
        if not is_context_length_overflow_error(exc):
            raise
        reported_limit = extract_context_limit_from_error(exc)
        candidates = [w for w in (context_window, reported_limit) if w is not None and w > 0]
        retry_window = (
            min(candidates)
            if candidates
            else max(
                COMPACT_AT_MIN_TOKENS,
                estimate_tokens(prepared_source)
                + estimate_tokens([Prompt.user(request_text)])
                + summary_max_tokens,
            )
        )
        retry_max_tokens = _resolve_summary_max_tokens(llm, retry_window)
        retry_source = _trim_summary_source_for_budget(
            summary_source,
            request_text,
            context_window=retry_window,
            summary_max_tokens=retry_max_tokens,
            budget_scale=0.5,
        )
        response = await generate(retry_source, retry_max_tokens)
    if response.tool_calls or response.stop_reason == LlmStopReason.TOOL_USE:
        raise CompactionError("Compaction model requested tool use; history unchanged.")
    if response.stop_reason in {LlmStopReason.ERROR, LlmStopReason.CANCELLED}:
        raise CompactionError(
            f"Compaction model returned {response.stop_reason.value}; history unchanged."
        )
    summary_text = (response.last_text() or "").strip()
    if not summary_text:
        raise CompactionError("Compaction model returned an empty summary; history unchanged.")
    return _CheckpointContent(
        text=summary_text,
        strategy=CompactionStrategy.SUMMARY,
        request_text=request_text,
        prompt_text=prompt_text,
        response=response,
        provider_channels={},
        checkpoint_bytes=None,
    )


def uses_native_compaction(
    llm: "FastAgentLLMProtocol | None",
    settings: "CompactionSettings",
    *,
    instructions: str | None = None,
) -> bool:
    """Whether compaction produces a provider-native checkpoint.

    Native checkpoints take no prompt: a custom ``compaction.prompt`` or focus
    instructions ask for a written summary, so either selects fast-agent's summary.
    """
    if resolve_compaction_support(llm, settings) is not CompactionSupport.ON_DEMAND:
        return False
    return not settings.has_custom_prompt and not (instructions and instructions.strip())


async def _native_checkpoint(
    llm: "FastAgentLLMProtocol",
    summary_source: list[PromptMessageExtended],
) -> _CheckpointContent:
    """Ask the provider for an opaque checkpoint of the compact region."""
    with _compacting(llm, ProgressAction.COMPACTING_CHECKPOINT):
        try:
            native = await llm.native_compaction(summary_source)
        except Exception as exc:
            raise CompactionError(f"Provider compaction failed; history unchanged: {exc}") from exc
    return _CheckpointContent(
        text=native.description,
        strategy=native.strategy,
        request_text=native.request,
        prompt_text=None,
        response=_without_channels(native.response, native.checkpoint_channels),
        provider_channels=native.checkpoint_channels,
        checkpoint_bytes=native.opaque_bytes,
    )


def _without_channels(
    message: PromptMessageExtended, names: Mapping[str, object]
) -> PromptMessageExtended:
    channels = {
        name: blocks for name, blocks in (message.channels or {}).items() if name not in names
    }
    return message.model_copy(update={"channels": channels or None})


def _audit_response(response: PromptMessageExtended) -> dict[str, object]:
    """Serialize the call for exports; native content already excludes checkpoint payloads."""
    return response.model_dump(
        by_alias=True, mode="json", exclude_none=True, exclude={"channels": {GOOGLE_SIGNED_PARTS}}
    )


async def compact_conversation(
    agent: CompactableAgent,
    *,
    settings: "CompactionSettings",
    instructions: str | None = None,
    recent_tool_exchanges: int | None = None,
    pending_context_tokens: int = 0,
    summary_tools: list[Tool] | None = None,
    on_start: Callable[[], None] | None = None,
    trigger: str | None = None,
    before_summary: Callable[[], Awaitable[None]] | None = None,
) -> CompactionResult:
    """
    Compact the agent's history into a checkpoint summary plus recent turns.

    The summarization request is a side-channel model call (no tool execution,
    history untouched on failure). On success the agent history is replaced and the
    usage accumulator's context size is overridden with an estimate until the
    next turn reports server-observed usage.
    """
    llm = agent.llm
    if llm is None:
        raise CompactionError(f"Agent '{agent.name}' has no attached LLM.")

    pending_context_tokens = max(pending_context_tokens, 0)
    usage = agent.usage_accumulator
    tokens_before = usage.current_context_tokens if usage else None
    if tokens_before is not None:
        tokens_before += pending_context_tokens
    context_window = usage.context_window_size if usage else None
    if tokens_before is not None and tokens_before <= 0:
        tokens_before = None

    history = list(agent.message_history)
    trigger_tokens = compaction_trigger_tokens(llm, settings, context_window)
    max_tokens_after = (
        max(trigger_tokens - pending_context_tokens, 1) if trigger_tokens is not None else None
    )
    plan = _plan_compaction_with_budget(
        history,
        keep_turns=settings.keep_turns,
        max_tokens_after=max_tokens_after,
        recent_tool_exchanges=recent_tool_exchanges,
    )

    prompt_text = resolve_compaction_prompt(settings)
    request_text = prompt_text
    if instructions and instructions.strip():
        request_text = (
            f"{prompt_text}\n\nAdditional focus for this summary:\n{instructions.strip()}"
        )

    if before_summary is not None:
        # A durable owner must admit the request after planning, before dispatch.
        await before_summary()
    async with _summary_owner(agent, history) as summary:
        if on_start is not None:
            # Planning succeeded: compaction will now call the model.
            on_start()
        summary_source = plan.templates + plan.compact_region
        # Keep summary work (including retries) distinct from the committed
        # context change. Even an unavailable archive cannot undo the inference.
        with trace.child(agent.name, reason="compaction") as summary_id:
            if uses_native_compaction(llm, settings, instructions=instructions):
                checkpoint = await _native_checkpoint(llm, summary_source)
            else:
                checkpoint = await _client_summary(
                    llm,
                    summary_source,
                    request_text,
                    prompt_text,
                    context_window=context_window,
                    tools=summary_tools,
                )

        archive_file = None
        if summary is None and _session_persistence_enabled(agent):
            archive_file = _archive_history(agent, history)
            if archive_file is None:
                raise CompactionError("Compaction archive failed; history unchanged.")
        archive_name = Path(archive_file).name if archive_file else None
        summary_text = checkpoint.visible_text("session journal" if summary else archive_name)

        summary_message = build_summary_message(
            summary_text,
            strategy=checkpoint.strategy,
            provider_channels=checkpoint.provider_channels,
            prompt_text=checkpoint.prompt_text,
            instructions=instructions,
            messages_compacted=len(plan.compact_region),
            tokens_before=tokens_before,
            context_window=context_window,
            model=usage.model if usage else None,
            trigger=trigger,
            archive_metadata={
                "archive_file": archive_name,
                "archive_sha256": (
                    hashlib.sha256(Path(archive_file).read_bytes()).hexdigest()
                    if archive_file
                    else None
                ),
                "template_messages": len(plan.templates),
                "retained_messages": len(plan.retained),
                "retained_prompt_index": plan.retained_prompt_index,
                "retained_prompt_messages": len(plan.retained_prompt),
                # Keeps the conversation's turn count stable across compaction.
                "turns_compacted": total_user_turns(history)
                - total_user_turns(plan.templates + plan.retained),
                "checkpoint_bytes": checkpoint.checkpoint_bytes,
                # The summarization call is a real model call: keep its request and
                # response (with usage/timing channels) so exports can account for it.
                "summary_request": checkpoint.request_text,
                "summary_response": _audit_response(checkpoint.response),
            },
        )

        new_history = plan.templates + [summary_message] + plan.retained

        # Usage on the side call measures a different input (the compact region),
        # not the new conversation with the checkpoint and its retained tail.
        tokens_after_estimate = estimate_restored_context(new_history) + pending_context_tokens

        def install() -> None:
            agent.load_message_history(new_history)
            if usage is not None:
                usage.set_context_estimate(tokens_after_estimate)

            if summary_id is not None:
                trace.compacted(
                    summary_id,
                    plan=plan,
                    trigger=trigger,
                    strategy=checkpoint.strategy.value,
                    summary=checkpoint.text
                    if checkpoint.strategy == CompactionStrategy.SUMMARY
                    else None,
                    tokens_before=tokens_before,
                    tokens_after_estimate=tokens_after_estimate,
                )

        if summary is not None:
            await summary.compact(
                new_history, reactive=trigger == "reactive_overflow", install=install
            )
        else:
            install()

    logger.info(
        "Compacted conversation history",
        data={
            "agent": agent.name,
            "messages_before": plan.messages_before,
            "messages_after": len(new_history),
            "tokens_before": tokens_before,
            "tokens_after_estimate": tokens_after_estimate,
            "archive_file": archive_file,
        },
    )

    return CompactionResult(
        agent_name=agent.name,
        summary_text=summary_text,
        messages_before=plan.messages_before,
        messages_after=len(new_history),
        tokens_before=tokens_before,
        tokens_after_estimate=tokens_after_estimate,
        context_window=context_window,
        archive_file=archive_file,
        strategy=checkpoint.strategy,
        checkpoint_bytes=checkpoint.checkpoint_bytes,
    )


async def persist_compacted_session(agent: CompactableAgent, *, no_home: bool = False) -> None:
    """Persist the agent's (now compacted) history into the active session."""

    class _StubRunner:
        iteration = 0
        request_params = None

    try:
        if no_home or not _session_persistence_enabled(agent):
            return

        from fast_agent.hooks.hook_context import HookAgentProtocol, HookContext
        from fast_agent.hooks.session_history import save_session_history

        history = agent.message_history
        if not history:
            return
        await save_session_history(
            HookContext(
                runner=_StubRunner(),
                agent=cast("HookAgentProtocol", agent),
                message=history[-1],
                hook_type="after_compaction",
            )
        )
    except Exception as exc:
        logger.warning(
            "Failed to persist compacted session history",
            data={"error": str(exc), "error_type": type(exc).__name__},
        )
