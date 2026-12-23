from typing import Any

from mcp_types import TextContent, Tool

import fast_agent.trace as trace
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.interfaces import ModelT
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.prompt import Prompt
from fast_agent.types import PromptMessageExtended, RequestParams

# TODO -- support tool usage/replay


class PlaybackLLM(PassthroughLLM):
    """
    A specialized LLM implementation that plays back assistant messages when loaded with prompts.

    Unlike the PassthroughLLM which simply passes through messages without modification,
    PlaybackLLM is designed to simulate a conversation by playing back prompt messages
    in sequence when loaded with prompts through apply_prompt_template.

    After apply_prompts has been called, each call to generate_str returns the next
    "ASSISTANT" message in the loaded messages. If no messages are set or all messages have
    been played back, it returns a message indicating that messages are exhausted.
    """

    def __init__(self, name: str = "Playback", **kwargs: dict[str, Any]) -> None:
        super().__init__(name=name, provider=Provider.FAST_AGENT, **kwargs)
        self._messages: list[PromptMessageExtended] = []
        self._current_index = -1
        self._overage = -1

    def _load_history(self, messages: list[PromptMessageExtended]) -> None:
        self._messages = list(messages)

    def _get_next_assistant_message(
        self, messages: list[PromptMessageExtended]
    ) -> PromptMessageExtended:
        """
        Get the next assistant message from the loaded messages.
        Increments the current message index and skips user messages.
        """
        del messages
        # Find next assistant message
        while self._current_index < len(self._messages):
            message = self._messages[self._current_index]
            self._current_index += 1
            if message.role != "assistant":
                continue

            trace.note("model.replay")
            return message

        self._overage += 1
        return Prompt.assistant(
            f"MESSAGES EXHAUSTED (list size {len(self._messages)}) ({self._overage} overage)"
        )

    async def generate(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> PromptMessageExtended:
        """
        Handle playback of messages in two modes:
        1. First call: store messages for playback and return "HISTORY LOADED"
        2. Subsequent calls: return the next assistant message
        """
        del request_params, tools

        # If this is the first call (initialization) or we're loading a prompt template
        # with multiple messages (comes from apply_prompt)
        if self._current_index == -1:
            self._load_history(messages)

            # Reset the index to the beginning for proper playback
            self._current_index = 0

            # In PlaybackLLM, we always return "HISTORY LOADED" on initialization,
            # regardless of the prompt content. The next call will return messages.
            self._synthetic_turn_count += 1
            return Prompt.assistant(f"HISTORY LOADED ({len(self._messages)}) messages")

        response = self._get_next_assistant_message(messages)

        self._synthetic_turn_count += 1
        return response

    async def structured(
        self,
        messages: list[PromptMessageExtended],
        model: type[ModelT],
        request_params: RequestParams | None = None,
    ) -> tuple[ModelT | None, PromptMessageExtended]:
        """
        Handle structured requests by returning the next assistant message.
        """
        del request_params

        if self._current_index == -1:
            raise ModelConfigError("Use generate() to load playback history")

        return self._structured_from_multipart(
            self._get_next_assistant_message(messages),
            model,
        )


class StrictPlaybackLLM(PlaybackLLM):
    """Replay a recorded reply only when the current user text matches its turn."""

    @staticmethod
    def _user_text(message: PromptMessageExtended) -> str | None:
        if (
            message.role == "user"
            and not message.tool_calls
            and not message.tool_results
            and not message.channels
            and len(message.content) == 1
            and isinstance(message.content[0], TextContent)
        ):
            return message.content[0].text
        return None

    def _load_history(self, messages: list[PromptMessageExtended]) -> None:
        if not messages or len(messages) % 2:
            raise ModelConfigError("Strict playback requires complete user/assistant pairs")

        for i in range(0, len(messages), 2):
            reply = messages[i + 1]
            if (
                self._user_text(messages[i]) is None
                or reply.role != "assistant"
                or reply.tool_calls
                or reply.tool_results
            ):
                raise ModelConfigError(f"Invalid strict playback fixture at turn {i // 2 + 1}")

        # Keep the validated recording independent of the caller's mutable messages.
        self._messages = [message.model_copy(deep=True) for message in messages]

    def _get_next_assistant_message(
        self, messages: list[PromptMessageExtended]
    ) -> PromptMessageExtended:
        i = self._current_index
        if i >= len(self._messages):
            raise ModelConfigError("Strict playback history exhausted")

        expected = self._user_text(self._messages[i])
        actual = self._user_text(messages[-1]) if messages else None
        # The agent may include earlier turns; only the trailing user turn is input.
        if (
            actual is None
            or (len(messages) > 1 and messages[-2].role == "user")
            or actual != expected
        ):
            raise ModelConfigError(f"Strict playback input mismatch at turn {i // 2 + 1}")

        self._current_index += 2
        return self._messages[i + 1]
