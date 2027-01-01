"""Public fast-agent types. Load message-dependent exports only when requested."""

from typing import TYPE_CHECKING

from mcp_types import ResourceLink

from fast_agent import _lazy_export
from fast_agent.llm.request_params import (
    RequestParams,
    ResponseMode,
    SamplingToolChoicePolicy,
    StructuredToolPolicy,
    ToolResultMode,
)
from fast_agent.mcp.helpers.content_blocks import text_content
from fast_agent.mcp.helpers.resource_links import audio_link, image_link, resource_link, video_link

from .assistant_message_phase import (
    COMMENTARY_PHASE,
    FINAL_ANSWER_PHASE,
    AssistantMessagePhase,
)
from .llm_stop_reason import LlmStopReason
from .message_search import extract_first, extract_last, find_matches, search_messages
from .tool_timing import ToolTimingInfo, ToolTimings

# PromptMessageExtended itself imports the phase and stop reason above.
# Importing its consumers here would require a partially initialized message class.
if TYPE_CHECKING:
    from fast_agent.mcp.helpers.message_conversion import (
        ensure_multipart_messages,
        normalize_to_extended_list,
    )
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

    from .agent_io import AgentAuth, AgentRequest, AgentResponse, ProgressReporter
    from .conversation_summary import ConversationSummary, split_into_turns

_LAZY_EXPORTS = {
    "AgentAuth": (".agent_io", "AgentAuth"),
    "AgentRequest": (".agent_io", "AgentRequest"),
    "AgentResponse": (".agent_io", "AgentResponse"),
    "ProgressReporter": (".agent_io", "ProgressReporter"),
    "ConversationSummary": (".conversation_summary", "ConversationSummary"),
    "split_into_turns": (".conversation_summary", "split_into_turns"),
    "PromptMessageExtended": ("fast_agent.mcp.prompt_message_extended", "PromptMessageExtended"),
    "ensure_multipart_messages": (
        "fast_agent.mcp.helpers.message_conversion",
        "ensure_multipart_messages",
    ),
    "normalize_to_extended_list": (
        "fast_agent.mcp.helpers.message_conversion",
        "normalize_to_extended_list",
    ),
}


def __getattr__(name: str):
    return _lazy_export(__name__, _LAZY_EXPORTS, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "COMMENTARY_PHASE",
    "FINAL_ANSWER_PHASE",
    "AssistantMessagePhase",
    "AgentAuth",
    "AgentRequest",
    "AgentResponse",
    "ConversationSummary",
    "LlmStopReason",
    "PromptMessageExtended",
    "ProgressReporter",
    "RequestParams",
    "ResourceLink",
    "ResponseMode",
    "SamplingToolChoicePolicy",
    "StructuredToolPolicy",
    "ToolResultMode",
    "ToolTimingInfo",
    "ToolTimings",
    "audio_link",
    "ensure_multipart_messages",
    "extract_first",
    "extract_last",
    "find_matches",
    "image_link",
    "normalize_to_extended_list",
    "resource_link",
    "search_messages",
    "split_into_turns",
    "text_content",
    "video_link",
]
