from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

from fast_agent.acp.server.session_runtime import ACPSessionMcpRuntime
from fast_agent.acp.slash_commands import SlashCommandHandler
from fast_agent.core.logging.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fast_agent.acp.server.live_session_registry import ACPLiveSessionRegistry
    from fast_agent.acp.server.models import ACPSessionState
    from fast_agent.core.agent_app import AgentCardLoadResult
    from fast_agent.core.fastagent import AgentInstance
    from fast_agent.interfaces import AgentProtocol

logger = get_logger(__name__)


class SlashRuntimeHost(Protocol):
    _load_card_callback: Any
    _attach_agent_tools_callback: Any
    _detach_agent_tools_callback: Any
    _dump_agent_card_callback: Any
    _reload_callback: Any
    _registry_version_callback: Callable[[], int] | None
    _live_sessions: ACPLiveSessionRegistry
    _client_info: dict[str, Any] | None
    _client_capabilities: dict[str, Any] | None
    _protocol_version: int | None

    def _resolve_primary_agent_name(self, instance: AgentInstance) -> str | None: ...

    async def _provider_setup_help(self, agent_name: str, agent: AgentProtocol | None) -> str: ...

    async def _replace_instance_for_session(
        self,
        session_state: ACPSessionState,
        *,
        dispose_error_name: str,
    ) -> ACPSessionState: ...

    async def _resolve_instruction_for_session(
        self,
        agent: AgentProtocol,
        context: dict[str, str],
    ) -> str | None: ...


class ACPServerSlashRuntime:
    def __init__(self, host: SlashRuntimeHost) -> None:
        self._host = host

    def create_slash_handler(
        self,
        session_state: ACPSessionState,
        instance: AgentInstance,
    ) -> SlashCommandHandler:
        # Commands can finish on a handler that was superseded during the turn.
        # Its callbacks must target the current state, not the old snapshot.
        return SlashCommandHandler(
            session_state.session_id,
            instance,
            self._host._resolve_primary_agent_name(instance) or "default",
            no_home=instance.app.no_home_mode,
            client_info=self._host._client_info,
            client_capabilities=self._host._client_capabilities,
            protocol_version=self._host._protocol_version,
            session_instructions=session_state.resolved_instructions,
            instruction_resolver=partial(
                self._resolve_instruction_for_system, session_state.session_id
            ),
            card_loader=(
                partial(self.load_agent_card_for_session, session_state.session_id)
                if self._host._load_card_callback
                else None
            ),
            attach_agent_callback=(
                partial(self.attach_agent_tools_for_session, session_state.session_id)
                if self._host._attach_agent_tools_callback
                else None
            ),
            detach_agent_callback=(
                partial(self.detach_agent_tools_for_session, session_state.session_id)
                if self._host._detach_agent_tools_callback
                else None
            ),
            mcp_runtime=ACPSessionMcpRuntime(session_state),
            dump_agent_callback=(
                partial(self._dump_agent_card) if self._host._dump_agent_card_callback else None
            ),
            reload_callback=(
                partial(self.reload_agent_cards_for_session, session_state.session_id)
                if self._host._reload_callback
                else None
            ),
            set_current_mode_callback=partial(self._set_current_mode, session_state.session_id),
            provider_setup_callback=self._host._provider_setup_help,
        )

    async def _dump_agent_card(self, agent_name: str) -> str:
        if not self._host._dump_agent_card_callback:
            raise RuntimeError("AgentCard dumping is not available.")
        return await self._host._dump_agent_card_callback(agent_name)

    async def _set_current_mode(self, session_id: str, agent_name: str) -> None:
        session_state = self._host._live_sessions.session_state[session_id]
        session_state.set_current_agent(agent_name, sync_context=False)
        if session_state.acp_context:
            await session_state.acp_context.switch_mode(agent_name)

    async def _resolve_instruction_for_system(self, session_id: str, agent_name: str) -> str | None:
        session_state = self._host._live_sessions.session_state[session_id]
        current_instance = session_state.instance
        agent = current_instance.agents.get(agent_name)
        if agent is None:
            return None
        context = session_state.prompt_context or {}
        if not context:
            return None
        resolved = await self._host._resolve_instruction_for_session(agent, context)
        if resolved:
            session_state.resolved_instructions[agent_name] = resolved
        return resolved

    async def load_agent_card_for_session(
        self,
        session_id: str,
        source: str,
        attach_to: str | None = None,
    ) -> tuple[AgentInstance, AgentCardLoadResult]:
        session_state = self._host._live_sessions.session_state[session_id]
        if not self._host._load_card_callback:
            raise RuntimeError("AgentCard loading is not available.")
        loaded_card = await self._host._load_card_callback(source, attach_to)

        replacement = await self._host._replace_instance_for_session(
            session_state,
            dispose_error_name="acp_card_dispose_error",
        )

        return replacement.instance, loaded_card

    async def attach_agent_tools_for_session(
        self,
        session_id: str,
        parent_name: str,
        child_names: Sequence[str],
    ) -> tuple[AgentInstance, list[str]]:
        session_state = self._host._live_sessions.session_state[session_id]
        if not self._host._attach_agent_tools_callback:
            raise RuntimeError("Agent tool attachment is not available.")

        attached_names = await self._host._attach_agent_tools_callback(parent_name, child_names)
        if not self._needs_instance_refresh(session_state, changed=bool(attached_names)):
            return session_state.instance, attached_names

        replacement = await self._host._replace_instance_for_session(
            session_state,
            dispose_error_name="acp_attach_dispose_error",
        )

        return replacement.instance, attached_names

    async def detach_agent_tools_for_session(
        self,
        session_id: str,
        parent_name: str,
        child_names: Sequence[str],
    ) -> tuple[AgentInstance, list[str]]:
        session_state = self._host._live_sessions.session_state[session_id]
        if not self._host._detach_agent_tools_callback:
            raise RuntimeError("Agent tool detachment is not available.")

        detached_names = await self._host._detach_agent_tools_callback(parent_name, child_names)
        if not self._needs_instance_refresh(session_state, changed=bool(detached_names)):
            return session_state.instance, detached_names

        replacement = await self._host._replace_instance_for_session(
            session_state,
            dispose_error_name="acp_detach_dispose_error",
        )

        return replacement.instance, detached_names

    async def reload_agent_cards_for_session(self, session_id: str) -> bool:
        if not self._host._reload_callback:
            return False
        live_sessions = self._host._live_sessions
        # A /reload command already owns the same lock as an ordinary prompt.
        if (
            session_id not in live_sessions.session_state
            or live_sessions.session_tasks.get(session_id) is asyncio.current_task()
        ):
            return await self._reload_session(session_id)

        lock = live_sessions.prompt_locks.setdefault(session_id, asyncio.Lock())
        if lock.locked():
            raise RuntimeError("Cannot reload while another session operation is active.")
        async with lock:
            return await self._reload_session(session_id)

    def _needs_instance_refresh(self, session_state: ACPSessionState, *, changed: bool) -> bool:
        get_registry_version = self._host._registry_version_callback
        if get_registry_version is None:
            return changed

        # A registry update can outlive a failed replacement, or originate in a
        # different session. The current operation's result only describes the update.
        return session_state.instance.registry_version < get_registry_version()

    async def _reload_session(self, session_id: str) -> bool:
        changed = await self._host._reload_callback()

        session_state = self._host._live_sessions.session_state.get(session_id)
        if session_state is None:
            return changed
        if not self._needs_instance_refresh(session_state, changed=changed):
            return False

        await self._host._replace_instance_for_session(
            session_state,
            dispose_error_name="acp_reload_dispose_error",
        )
        return True
