"""Agent adapter for persisting an explicit message-history snapshot."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fast_agent.interfaces import AgentBackedToolProvider

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.interfaces import AgentProtocol, FastAgentLLMProtocol, LlmAgentProtocol
    from fast_agent.llm.usage_tracking import UsageAccumulator
    from fast_agent.ptc.catalog import PtcBindings
    from fast_agent.ptc.store import SandboxStore
    from fast_agent.types import PromptMessageExtended


@dataclass
class HistoryAgent:
    """Delegate agent metadata while exposing an explicit history snapshot."""

    agent: AgentProtocol
    message_history: list[PromptMessageExtended]
    include_session_transcript: bool = False

    @property
    def name(self) -> str:
        return self.agent.name

    @property
    def config(self) -> AgentConfig:
        return self.agent.config

    @property
    def instruction(self) -> str:
        return self.agent.instruction

    @property
    def llm(self) -> FastAgentLLMProtocol | None:
        return self.agent.llm

    @property
    def usage_accumulator(self) -> UsageAccumulator | None:
        return self.agent.usage_accumulator

    @property
    def shell_runtime_enabled(self) -> bool:
        from fast_agent.mcp.types import McpAgentProtocol

        return isinstance(self.agent, McpAgentProtocol) and self.agent.shell_runtime_enabled

    @property
    def ptc_bindings(self) -> PtcBindings | None:
        from fast_agent.session.snapshot import PtcBindingsProvider

        return self.agent.ptc_bindings if isinstance(self.agent, PtcBindingsProvider) else None

    @property
    def ptc_store(self) -> SandboxStore | None:
        from fast_agent.session.snapshot import PtcStoreProvider

        return self.agent.ptc_store if isinstance(self.agent, PtcStoreProvider) else None

    @property
    def ptc_enabled(self) -> bool | None:
        from fast_agent.session.snapshot import PtcSettingProvider

        return self.agent.ptc_enabled if isinstance(self.agent, PtcSettingProvider) else None

    @property
    def image_gen_override(self) -> str | None:
        from fast_agent.session.snapshot import ImageGenSettingProvider

        return (
            self.agent.image_gen_override
            if isinstance(self.agent, ImageGenSettingProvider)
            else None
        )

    def list_attached_mcp_servers(self) -> list[str]:
        list_servers = getattr(self.agent, "list_attached_mcp_servers", None)
        if callable(list_servers):
            servers = list_servers()
            if isinstance(servers, Sequence) and not isinstance(servers, (str, bytes)):
                return [server for server in servers if isinstance(server, str)]
        return []

    @property
    def agent_backed_tools(self) -> Mapping[str, LlmAgentProtocol]:
        if isinstance(self.agent, AgentBackedToolProvider):
            return self.agent.agent_backed_tools
        return {}
