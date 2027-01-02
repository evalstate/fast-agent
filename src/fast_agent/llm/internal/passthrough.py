import json  # Import at the module level
from typing import Any

from mcp_types import CallToolRequest, CallToolRequestParams, PromptMessage, Tool

from fast_agent.core.logging.logger import get_logger
from fast_agent.llm.fastagent_llm import (
    FastAgentLLM,
    RequestParams,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.helpers.content_helpers import tool_result_text_for_llm
from fast_agent.mcp.prompt import Prompt
from fast_agent.types import PromptMessageExtended
from fast_agent.types.llm_stop_reason import LlmStopReason

CALL_TOOL_INDICATOR = "***CALL_TOOL"
FIXED_RESPONSE_INDICATOR = "***FIXED_RESPONSE"


class PassthroughLLM(FastAgentLLM):
    """
    A specialized LLM implementation that simply passes through input messages without modification.

    This is useful for cases where you need an object with the AugmentedLLM interface
    but want to preserve the original message without any processing, such as in a
    parallel workflow where no fan-in aggregation is needed.
    """

    def __init__(
        self, provider=Provider.FAST_AGENT, name: str = "Passthrough", **kwargs: Any
    ) -> None:
        super().__init__(name=name, provider=provider, **kwargs)
        self.logger = get_logger(__name__)
        self._messages = [PromptMessage]
        self._fixed_response: str | None = None
        self._correlation_id: int = 0
        self._synthetic_turn_count = 0

    def clear(self, *, clear_prompts: bool = False) -> None:
        super().clear(clear_prompts=clear_prompts)
        if clear_prompts:
            # A fixed reply belongs to the conversation that set it. A full
            # history replacement must not leak it into the next selection.
            self._fixed_response = None

    async def initialize(self) -> None:
        pass

    def _parse_tool_command(self, command: str) -> tuple[str, dict | None]:
        """
        Parse a tool command string into tool name and arguments.

        Args:
            command: The command string in format "***CALL_TOOL <tool_name> [arguments_json]"

        Returns:
            Tuple of (tool_name, arguments_dict)

        Raises:
            ValueError: If command format is invalid
        """
        parts = command.split(" ", 2)
        if len(parts) < 2:
            raise ValueError("Invalid format. Expected '***CALL_TOOL <tool_name> [arguments_json]'")

        tool_name = parts[1].strip()
        arguments = None

        if len(parts) > 2:
            try:
                arguments = json.loads(parts[2])
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON arguments: {parts[2]}") from exc

        self.logger.info("Calling tool", tool_name=tool_name)
        return tool_name, arguments

    async def _apply_prompt_provider_specific(
        self,
        multipart_messages: list["PromptMessageExtended"],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        del request_params, tools

        # Add messages to history with proper is_prompt flag
        self.history.extend(multipart_messages, is_prompt=is_template)

        last_message = multipart_messages[-1]
        # If the caller already provided an assistant reply (e.g., history replay), return it as-is.
        if last_message.role == "assistant":
            return last_message

        tool_calls: dict[str, CallToolRequest] = {}
        stop_reason: LlmStopReason = LlmStopReason.END_TURN
        if self.is_tool_call(last_message):
            tool_name, arguments = self._parse_tool_command(last_message.first_text())
            tool_calls[f"correlationId{self._correlation_id}"] = CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(name=tool_name, arguments=arguments),
            )
            self._correlation_id += 1
            stop_reason = LlmStopReason.TOOL_USE

        if last_message.first_text().startswith(FIXED_RESPONSE_INDICATOR):
            self._fixed_response = (
                last_message.first_text().split(FIXED_RESPONSE_INDICATOR, 1)[1].strip()
            )

        if last_message.tool_results:
            assert last_message.tool_results
            concatenated_content = " ".join(
                [
                    (
                        tool_result_text_for_llm(
                            tool_result, logger=self.logger, source="passthrough"
                        )
                        or "<empty>"
                    )
                    for tool_result in last_message.tool_results.values()
                ]
            )
            result = Prompt.assistant(concatenated_content, stop_reason=stop_reason)

        elif self._fixed_response:
            result = Prompt.assistant(
                self._fixed_response, tool_calls=tool_calls, stop_reason=stop_reason
            )
        else:
            # Walk backwards through messages concatenating while role is "user"
            user_messages = []
            for message in reversed(multipart_messages):
                if message.role != "user":
                    break
                user_messages.append(message.all_text())
            concatenated_content = "\n".join(reversed(user_messages))

            result = Prompt.assistant(
                concatenated_content,
                tool_calls=tool_calls,
                stop_reason=stop_reason,
            )

        self._synthetic_turn_count += 1
        return result

    def chat_turn(self) -> int:
        return self._synthetic_turn_count + 1

    def _convert_extended_messages_to_provider(
        self, messages: list[PromptMessageExtended]
    ) -> list[Any]:
        """
        Convert PromptMessageExtended list to provider format.
        For PassthroughLLM, we don't actually make API calls, so this just returns empty list.

        Args:
            messages: List of PromptMessageExtended objects

        Returns:
            Empty list (passthrough doesn't use provider-specific messages)
        """
        del messages

        return []

    def is_tool_call(self, message: PromptMessageExtended) -> bool:
        return message.first_text().startswith(CALL_TOOL_INDICATOR)
