"""
This simplified implementation directly converts between MCP types and PromptMessageExtended.
Supports "sampling with tools" as per MCP specification.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mcp_types import (
    INTERNAL_ERROR,
    CreateMessageRequestParams,
    CreateMessageResult,
    CreateMessageResultWithTools,
    ErrorData,
    TextContent,
)

import fast_agent.trace as trace
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.core.logging.logger import get_logger
from fast_agent.core.model_resolution import (
    get_context_cli_model_override,
    get_context_model_references,
    resolve_model_reference,
    resolve_model_spec,
)
from fast_agent.interfaces import FastAgentLLMProtocol
from fast_agent.llm.sampling_converter import SamplingConverter
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from fast_agent.config import MCPServerSettings
    from fast_agent.context import Context
    from fast_agent.llm.resolved_model import ResolvedModelSpec
    from fast_agent.mcp.common import AgentSamplingTarget
    from fast_agent.types import PromptMessageExtended

logger = get_logger(__name__)

# Stop reasons defined by the MCP sampling spec for a final (non-tool) result.
_SAMPLING_STOP_REASONS = (LlmStopReason.STOP_SEQUENCE, LlmStopReason.MAX_TOKENS)


@dataclass(frozen=True, slots=True)
class _SamplingModelSelection:
    model: "ResolvedModelSpec"
    api_key: str | None
    app_context: "Context | None"

    @property
    def model_name(self) -> str:
        return self.model.wire_model_name or self.model.selected_model_name


def create_sampling_llm(
    params: CreateMessageRequestParams,
    model: "ResolvedModelSpec",
    api_key: str | None,
    app_context: "Context | None",
) -> FastAgentLLMProtocol:
    """
    Create an LLM instance for sampling without tools support.

    Args:
        model: The resolved model selection to sample with

    Returns:
        An initialized LLM instance ready to use
    """
    from fast_agent.llm.model_factory import ModelFactory

    agent = LlmAgent(
        config=sampling_agent_config(params),
        context=app_context,
    )

    # Create the LLM using the factory
    factory = ModelFactory.create_factory_for_resolved_model(model)
    llm = factory(agent=agent, api_key=api_key)

    # Attach the LLM to the agent
    agent._llm = llm

    return llm


def _current_app_context() -> "Context | None":
    try:
        from fast_agent.context import get_current_context

        return get_current_context()
    except Exception:
        return None


def _start_sampling_notification(server_name: str) -> None:
    try:
        from fast_agent.ui import notification_tracker

        notification_tracker.start_sampling(server_name)
    except Exception:
        # Don't let notification tracking break sampling
        pass


def _end_sampling_notification(server_name: str) -> None:
    try:
        from fast_agent.ui import notification_tracker

        notification_tracker.end_sampling(server_name)
    except Exception:
        # Don't let notification tracking break sampling
        pass


def resolve_auto_sampling_enabled(app_context: "Context | None") -> bool:
    if app_context is None or app_context.config is None or app_context.config.mcp is None:
        return True
    return app_context.config.mcp.client.auto_sampling


def _configured_sampling_model(server_config: "MCPServerSettings | None") -> str | None:
    if server_config and server_config.sampling:
        return server_config.sampling.model
    return None


def _agent_sampling_overrides(
    agent_model: str | None,
    api_key: str | None,
) -> tuple[str | None, str | None]:
    model = agent_model
    if model:
        logger.debug(f"Using agent's model for sampling: {model}")
    if api_key:
        logger.debug("Using agent's API key override for sampling")
    return model, api_key


def _default_sampling_model(app_context: "Context | None") -> str | None:
    resolved_model = resolve_model_spec(
        app_context,
        cli_model=get_context_cli_model_override(app_context),
    )
    if resolved_model.model:
        logger.debug(f"Using {resolved_model.source} model for sampling: {resolved_model.model}")
    return resolved_model.model


def _select_sampling_model(
    *,
    server_config: "MCPServerSettings | None",
    agent_model: str | None,
    api_key: str | None,
    app_context: "Context | None",
    agent_target: "AgentSamplingTarget | None" = None,
) -> _SamplingModelSelection:
    from fast_agent.llm.model_factory import ModelFactory

    model = _configured_sampling_model(server_config)

    if model is None and resolve_auto_sampling_enabled(app_context):
        if agent_target is not None:
            # Replay the attachment's resolved selection: its key belongs to this destination.
            logger.debug(f"Using agent's model for sampling: {agent_target.model.display_name}")
            return _SamplingModelSelection(agent_target.model, agent_target.api_key, app_context)
        model, api_key = _agent_sampling_overrides(agent_model, api_key)
        if model is None:
            model = _default_sampling_model(app_context)

    if model is None:
        raise ModelConfigError(
            "No model configured for MCP sampling",
            "Set the server sampling model, an agent model, --model, FAST_AGENT_MODEL, "
            "or default_model in fast-agent.yaml.",
        )

    resolved = resolve_model_reference(model, get_context_model_references(app_context))
    return _SamplingModelSelection(
        model=ModelFactory.resolve_model_spec(resolved), api_key=api_key, app_context=app_context
    )


def _sampling_response(
    llm_response: "PromptMessageExtended",
    *,
    model: str,
    has_tools: bool,
) -> CreateMessageResult | CreateMessageResultWithTools:
    if has_tools and llm_response.stop_reason == LlmStopReason.TOOL_USE:
        content_blocks = SamplingConverter.llm_response_to_sampling_content(llm_response)
        return CreateMessageResultWithTools(
            role=llm_response.role,
            content=content_blocks,
            model=model,
            stop_reason="toolUse",
        )

    stop_reason = llm_response.stop_reason
    if stop_reason not in _SAMPLING_STOP_REASONS:
        stop_reason = LlmStopReason.END_TURN
    text = "".join(block.text for block in llm_response.content if isinstance(block, TextContent))
    return CreateMessageResult(
        role=llm_response.role,
        content=TextContent(type="text", text=text),
        model=model,
        stop_reason=stop_reason.value,
    )


async def sample(
    params: CreateMessageRequestParams,
    *,
    server_name: str,
    server_config: "MCPServerSettings | None",
    agent_model: str | None,
    api_key: str | None,
    app_context: "Context | None",
    agent_target: "AgentSamplingTarget | None" = None,
) -> CreateMessageResult | CreateMessageResultWithTools | ErrorData:
    """
    Handle sampling requests from the MCP protocol using SamplingConverter.

    This function:
    1. Extracts the model from the request
    2. Uses SamplingConverter to convert types
    3. Calls the LLM's generate method (with tools if provided)
    4. Returns the result as CreateMessageResult or CreateMessageResultWithTools

    Supports "sampling with tools" per MCP specification. When tools are provided
    and the LLM wants to use them, returns CreateMessageResultWithTools with
    stopReason="toolUse". The MCP server is responsible for executing tools
    and sending follow-up requests with tool results.

    Args:
        params: The sampling request parameters (may include tools and toolChoice)

    Returns:
        CreateMessageResult for final answers, or
        CreateMessageResultWithTools when the LLM wants to use tools
    """
    # Get server name for notification tracking
    _start_sampling_notification(server_name)

    try:
        selection = _select_sampling_model(
            server_config=server_config,
            agent_model=agent_model,
            api_key=api_key,
            app_context=app_context,
            agent_target=agent_target,
        )

        # Create an LLM instance
        llm = create_sampling_llm(
            params,
            selection.model,
            selection.api_key,
            selection.app_context,
        )

        # Extract all messages from the request params
        if not params.messages:
            raise ValueError("No messages provided")

        # Convert all SamplingMessages to PromptMessageExtended objects
        conversation = SamplingConverter.convert_messages(params.messages)

        # Extract request parameters using our converter
        request_params = SamplingConverter.extract_request_params(params)

        # Check if tools are provided in the request
        tools = params.tools
        has_tools = params.tools is not None or params.tool_choice is not None

        # Modern input requests run inside the dispatching action. A legacy
        # server-initiated RPC has no such link: its request ID is NOT a tool
        # call ID. Let the runtime correlate only a still-active action.
        with trace.child("sampling_agent", reason="other"):
            trace.note("mcp.sampling")
            # The server may replay the entire conversation on each round.
            trace.input_message(conversation[-1])

            # Call LLM with tools if provided
            llm_response: PromptMessageExtended = await llm.generate(
                conversation, request_params, tools=tools
            )

            # Log response (truncate for brevity)
            response_text = llm_response.first_text()
            log_text = response_text[:50] if response_text else "<no text>"
            logger.info(f"Complete sampling request: {log_text}...")

            return _sampling_response(llm_response, model=selection.model_name, has_tools=has_tools)
    except Exception as e:
        logger.error(f"Error in sampling: {e!s}")
        return ErrorData(
            code=INTERNAL_ERROR,
            message=f"Error in sampling: {e!s}",
        )
    finally:
        _end_sampling_notification(server_name)


def sampling_agent_config(
    params: CreateMessageRequestParams | None = None,
) -> AgentConfig:
    """
    Build a sampling AgentConfig based on request parameters.

    Args:
        params: Optional CreateMessageRequestParams that may contain a system prompt

    Returns:
        An initialized AgentConfig for use in sampling
    """
    # Use systemPrompt from params if available, otherwise use default
    instruction = "You are a helpful AI Agent."
    if params and params.system_prompt is not None:
        instruction = params.system_prompt

    return AgentConfig(name="sampling_agent", instruction=instruction)
