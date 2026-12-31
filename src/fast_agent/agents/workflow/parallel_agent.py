import asyncio
from typing import Any

from mcp import Tool
from mcp_types import TextContent
from opentelemetry import trace

import fast_agent.trace as run_trace
from fast_agent.agents.agent_types import AgentConfig, AgentType
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.agents.workflow.request_params import child_request_params
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.core.logging.logger import get_logger
from fast_agent.interfaces import AgentProtocol, ModelT
from fast_agent.types import PromptMessageExtended, RequestParams

logger = get_logger(__name__)


class ParallelAgent(LlmAgent):
    """
    LLMs can sometimes work simultaneously on a task (fan-out)
    and have their outputs aggregated programmatically (fan-in).
    This workflow performs both the fan-out and fan-in operations using LLMs.
    From the user's perspective, an input is specified and the output is returned.
    """

    @property
    def agent_type(self) -> AgentType:
        """Return the type of this agent."""
        return AgentType.PARALLEL

    def __init__(
        self,
        config: AgentConfig,
        fan_in_agent: AgentProtocol,
        fan_out_agents: list[AgentProtocol],
        include_request: bool = True,
        **kwargs,
    ) -> None:
        """
        Initialize a ParallelLLM agent.

        Args:
            config: Agent configuration or name
            fan_in_agent: Agent that aggregates results from fan-out agents
            fan_out_agents: List of agents to execute in parallel
            include_request: Whether to include the original request in the aggregation
            **kwargs: Additional keyword arguments to pass to BaseAgent
        """
        super().__init__(config, **kwargs)
        if fan_in_agent is None:
            raise AgentConfigError(f"Parallel '{config.name}' requires a fan-in agent")
        if not fan_out_agents:
            raise AgentConfigError(f"Parallel '{config.name}' requires at least one fan-out agent")
        self.fan_in_agent = fan_in_agent
        self.fan_out_agents = fan_out_agents
        self.include_request = include_request

    async def generate_impl(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> PromptMessageExtended:
        """
        Execute fan-out agents in parallel and aggregate their results with the fan-in agent.

        Args:
            normalized_messages: Already normalized list of PromptMessageExtended
            request_params: Optional parameters to configure the request

        Returns:
            The aggregated response from the fan-in agent
        """

        tracer = trace.get_tracer(__name__)
        forward_params = child_request_params(request_params)
        with tracer.start_as_current_span(f"Parallel: '{self._name}' generate"):
            formatted_prompt = await self._build_fan_in_prompt(messages, forward_params)
            return await self._fan_in_generate(formatted_prompt, forward_params)

    def _format_responses(self, responses: list[Any], message: str | None = None) -> str:
        """
        Format a list of responses for the fan-in agent.

        Args:
            responses: List of responses from fan-out agents
            message: Optional original message that was sent to the agents

        Returns:
            Formatted string with responses
        """
        formatted = []

        # Include the original message if specified
        if self.include_request and message:
            formatted.append("The following request was sent to the agents:")
            formatted.append(f"<fastagent:request>\n{message}\n</fastagent:request>")

        # Format each agent's response
        formatted.extend(
            f'<fastagent:response agent="{agent.name}">\n{response}\n</fastagent:response>'
            for agent, response in zip(self.fan_out_agents, responses, strict=True)
        )
        return "\n\n".join(formatted)

    async def structured_impl(
        self,
        messages: list[PromptMessageExtended],
        model: type[ModelT],
        request_params: RequestParams | None = None,
    ) -> tuple[ModelT | None, PromptMessageExtended]:
        """
        Apply the prompt and return the result as a Pydantic model.

        This implementation delegates to the fan-in agent's structured method.

        Args:
            messages: List of PromptMessageExtended objects
            model: The Pydantic model class to parse the result into
            request_params: Optional parameters to configure the LLM request

        Returns:
            An instance of the specified model, or None if coercion fails
        """

        tracer = trace.get_tracer(__name__)
        forward_params = child_request_params(request_params)
        with tracer.start_as_current_span(f"Parallel: '{self._name}' generate"):
            formatted_prompt = await self._build_fan_in_prompt(messages, forward_params)
            return await self._fan_in_structured(formatted_prompt, model, forward_params)

    async def structured_schema_impl(
        self,
        messages: list[PromptMessageExtended],
        schema: dict[str, Any],
        request_params: RequestParams | None = None,
    ) -> tuple[Any | None, PromptMessageExtended]:
        """
        Apply the prompt and return fan-in output validated against a raw JSON schema.
        """

        tracer = trace.get_tracer(__name__)
        forward_params = child_request_params(request_params)
        with tracer.start_as_current_span(f"Parallel: '{self._name}' structured_schema"):
            formatted_prompt = await self._build_fan_in_prompt(messages, forward_params)
            return await self._fan_in_structured_schema(
                formatted_prompt,
                schema,
                forward_params,
            )

    async def initialize(self) -> None:
        """
        Initialize the agent and its fan-in and fan-out agents.
        """
        if self.initialized:
            return

        await super().initialize()

        # Initialize fan-in and fan-out agents if not already initialized
        if not self.fan_in_agent.initialized:
            await self.fan_in_agent.initialize()

        for agent in self.fan_out_agents:
            if not agent.initialized:
                await agent.initialize()

    async def shutdown(self) -> None:
        """
        Shutdown the agent and its fan-in and fan-out agents.
        """
        await super().shutdown()

        # Shutdown fan-in and fan-out agents
        try:
            await self.fan_in_agent.shutdown()
        except Exception as e:
            logger.warning(f"Error shutting down fan-in agent: {e!s}")

        for agent in self.fan_out_agents:
            try:
                await agent.shutdown()
            except Exception as e:
                logger.warning(f"Error shutting down fan-out agent {agent.name}: {e!s}")

    async def _execute_fan_out(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None,
    ) -> list[PromptMessageExtended]:
        """
        Run fan-out agents with telemetry so transports can surface progress.
        """

        async def _run_agent(agent: AgentProtocol) -> PromptMessageExtended:
            async with self.workflow_telemetry.start_step(
                "parallel.fan_out",
                server_name=self.name,
                arguments={"agent": agent.name},
            ) as step:
                with run_trace.child(agent.name, reason="candidate", inherit_input=True):
                    result = await agent.generate(messages, request_params)
                await step.finish(True, text=f"{agent.name} completed fan-out work")
                return result

        tasks = [asyncio.create_task(_run_agent(agent)) for agent in self.fan_out_agents]
        group = asyncio.gather(*tasks)
        try:
            # Own cancellation here so gather cannot cancel a slow finalizer first.
            return await asyncio.shield(group)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            cleanup = asyncio.gather(group, *tasks, return_exceptions=True)
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    # Repeated caller cancellation must not interrupt branch cleanup.
                    continue
            raise

    async def _build_fan_in_prompt(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None,
    ) -> PromptMessageExtended:
        responses = await self._execute_fan_out(messages, request_params)
        received_message = messages[-1].all_text() if messages else None
        aggregated_prompt = self._format_responses(
            [response.all_text() for response in responses],
            received_message,
        )
        return PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text=aggregated_prompt)],
        )

    async def _fan_in_generate(
        self,
        prompt: PromptMessageExtended,
        request_params: RequestParams | None,
    ) -> PromptMessageExtended:
        """
        Aggregate fan-out output with telemetry.
        """
        async with self.workflow_telemetry.start_step(
            "parallel.fan_in",
            server_name=self.name,
            arguments={"agent": self.fan_in_agent.name},
        ) as step:
            with run_trace.child(self.fan_in_agent.name, reason="other", inherit_input=True):
                result = await self.fan_in_agent.generate([prompt], request_params)
            await step.finish(True, text=f"{self.fan_in_agent.name} aggregated results")
            return result

    async def _fan_in_structured(
        self,
        prompt: PromptMessageExtended,
        model: type[ModelT],
        request_params: RequestParams | None,
    ) -> tuple[ModelT | None, PromptMessageExtended]:
        """
        Structured aggregation with telemetry.
        """
        async with self.workflow_telemetry.start_step(
            "parallel.fan_in_structured",
            server_name=self.name,
            arguments={"agent": self.fan_in_agent.name},
        ) as step:
            with run_trace.child(self.fan_in_agent.name, reason="other", inherit_input=True):
                result = await self.fan_in_agent.structured([prompt], model, request_params)
            await step.finish(True, text=f"{self.fan_in_agent.name} produced structured output")
            return result

    async def _fan_in_structured_schema(
        self,
        prompt: PromptMessageExtended,
        schema: dict[str, Any],
        request_params: RequestParams | None,
    ) -> tuple[Any | None, PromptMessageExtended]:
        """
        Raw-schema structured aggregation with telemetry.
        """
        async with self.workflow_telemetry.start_step(
            "parallel.fan_in_structured_schema",
            server_name=self.name,
            arguments={"agent": self.fan_in_agent.name},
        ) as step:
            with run_trace.child(self.fan_in_agent.name, reason="other", inherit_input=True):
                result = await self.fan_in_agent.structured_schema([prompt], schema, request_params)
            await step.finish(True, text=f"{self.fan_in_agent.name} produced structured output")
            return result
