from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from fast_agent.agents.agent_types import AgentType
from fast_agent.core.agent_app import AgentCardLoadResult, AgentRefreshResult
from fast_agent.ui import enhanced_prompt, interactive_prompt
from fast_agent.ui.interactive_prompt import InteractivePrompt

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    import pytest

    from fast_agent.core.agent_app import AgentApp


class StubAgent:
    """Minimal agent stub shared across interactive prompt unit tests."""

    agent_type = AgentType.BASIC

    def __init__(
        self,
        *,
        name: str = "test",
        message_history: Sequence[Any] | None = None,
        last_turn_cancelled: bool = False,
        last_turn_cancel_reason: str = "cancelled",
        last_turn_history_state: Any = None,
        llm: Any = None,
    ) -> None:
        self.name = name
        self.usage_accumulator = None
        self.llm = llm
        self._message_history: list[Any] = list(message_history or [])
        self._last_turn_cancelled = last_turn_cancelled
        self._last_turn_cancel_reason = last_turn_cancel_reason
        self._last_turn_history_state = last_turn_history_state

    @property
    def last_turn_cancelled(self) -> bool:
        return self._last_turn_cancelled

    @property
    def last_turn_cancel_reason(self) -> str:
        return self._last_turn_cancel_reason

    @property
    def last_turn_history_state(self) -> Any:
        return self._last_turn_history_state

    def record_last_turn_cancellation(self, *, reason: str, rollback_state: Any) -> None:
        self._last_turn_cancelled = True
        self._last_turn_cancel_reason = reason
        self._last_turn_history_state = rollback_state

    def clear_last_turn_cancellation(self) -> None:
        self._last_turn_cancelled = False
        self._last_turn_history_state = None

    @property
    def message_history(self) -> list[Any]:
        return self._message_history

    def load_message_history(self, history: Sequence[Any] | None) -> None:
        self._message_history = list(history or [])

    def pop_last_message(self) -> Any:
        if not self._message_history:
            return None
        return self._message_history.pop()

    def clear(self, *, clear_prompts: bool = False) -> None:
        del clear_prompts
        self._message_history.clear()


class StubAgentApp:
    """Minimal AgentApp stub satisfying InteractivePrompt's prompt_provider contract."""

    def __init__(
        self,
        agents: Sequence[str] | dict[str, Any],
        *,
        tool_only: Iterable[str] = (),
        default_agent_name: str | None = None,
        can_load_cards: bool = False,
        can_reload: bool = False,
        on_refresh: Callable[[StubAgentApp], bool] | None = None,
        reload_changed: bool = False,
        reload_active_agent: str | None = None,
        attached_mcp_servers: Sequence[str] = (),
        detach_mcp_error: BaseException | None = None,
    ) -> None:
        if isinstance(agents, dict):
            self._agents: dict[str, Any] = dict(agents)
        else:
            self._agents = {name: StubAgent(name=name) for name in agents}
        self._tool_only = set(tool_only)
        self._default_agent_name = default_agent_name
        self._can_load_cards = can_load_cards
        self._can_reload = can_reload
        self._on_refresh = on_refresh
        self._refreshed = False
        self._reload_changed = reload_changed
        self._latest_refresh_result: AgentRefreshResult | None = (
            AgentRefreshResult(changed=reload_changed, active_agent=reload_active_agent)
            if can_reload
            else None
        )
        self._attached_mcp_servers = list(attached_mcp_servers)
        self._detach_mcp_error = detach_mcp_error

        self.attached: list[str] = []
        self.detached: list[str] = []
        self.loaded: list[str] = []
        self.no_home_mode = False
        self.missing_shell_cwd_policy_override: str | None = None

    async def refresh_if_needed(self) -> bool:
        if self._on_refresh is None or self._refreshed:
            return False
        changed = self._on_refresh(self)
        self._refreshed = changed
        return changed

    def latest_refresh_result(self) -> AgentRefreshResult:
        if self._latest_refresh_result is not None:
            return self._latest_refresh_result
        return AgentRefreshResult(changed=self._refreshed)

    def _agent(self, agent_name: str | None = None) -> Any:
        target = agent_name if agent_name is not None else self.resolve_target_agent_name()
        assert target is not None
        return self._agents[target]

    def visible_agent_names(self, *, force_include: str | None = None) -> list[str]:
        names = [name for name in self._agents if name not in self._tool_only]
        if force_include and force_include in self._agents and force_include not in names:
            return [force_include, *names]
        return names

    def visible_agent_types(self, *, force_include: str | None = None) -> dict[str, AgentType]:
        visible = set(self.visible_agent_names(force_include=force_include))
        return {
            name: getattr(agent, "agent_type", AgentType.BASIC)
            for name, agent in self._agents.items()
            if name in visible
        }

    def registered_agent_names(self) -> list[str]:
        return list(self._agents)

    def registered_agents(self) -> dict[str, Any]:
        return self._agents

    def resolve_target_agent_name(self, agent_name: str | None = None) -> str | None:
        if agent_name is not None:
            return agent_name
        if self._default_agent_name is not None:
            return self._default_agent_name
        visible = self.visible_agent_names()
        return visible[0] if visible else next(iter(self._agents), None)

    def can_attach_agent_tools(self) -> bool:
        return True

    async def attach_agent_tools(self, _parent: str, child_names: list[str]) -> list[str]:
        self.attached.extend(child_names)
        return child_names

    def can_detach_agent_tools(self) -> bool:
        return True

    async def detach_agent_tools(self, _parent: str, child_names: list[str]) -> list[str]:
        self.detached.extend(child_names)
        return child_names

    def can_dump_agent_cards(self) -> bool:
        return True

    async def dump_agent_card(self, name: str) -> str:
        return f"card:{name}"

    def can_load_agent_cards(self) -> bool:
        return self._can_load_cards

    async def load_agent_card(
        self, filename: str, parent: str | None = None
    ) -> AgentCardLoadResult:
        self.loaded.append(filename)
        loaded = ["sizer"]
        attached = ["sizer"] if parent else []
        return AgentCardLoadResult(loaded_names=loaded, attached_names=attached)

    def can_reload_agents(self) -> bool:
        return self._can_reload

    async def reload_agents(self) -> bool:
        return self._reload_changed

    async def attach_mcp_server(
        self,
        _agent_name: str,
        server_name: str,
        server_config: object | None = None,
        options: object | None = None,
    ) -> object:
        del server_config, options
        self.attached.append(server_name)
        return object()

    async def detach_mcp_server(self, _agent_name: str, server_name: str) -> object:
        self.detached.append(server_name)
        if self._detach_mcp_error is not None:
            raise self._detach_mcp_error
        return object()

    async def list_attached_mcp_servers(self, _agent_name: str) -> list[str]:
        return list(self._attached_mcp_servers)

    async def list_configured_detached_mcp_servers(self, _agent_name: str) -> list[str]:
        return []


async def noop_send(*_args: Any, **_kwargs: Any) -> str:
    return ""


def patch_prompt_inputs(
    monkeypatch: pytest.MonkeyPatch,
    inputs: Iterable[Any],
    *,
    captured_kwargs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Patch get_enhanced_input to yield inputs in order (raising any BaseException items)."""
    iterator = iter(inputs)
    calls: list[dict[str, Any]] = captured_kwargs if captured_kwargs is not None else []

    async def fake_get_enhanced_input(*_args: Any, **kwargs: Any) -> Any:
        available_agent_names = kwargs.get("available_agent_names")
        if available_agent_names is not None:
            enhanced_prompt.available_agents = set(available_agent_names)
        calls.append(dict(kwargs))
        item = next(iterator)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(kwargs)
        return item

    monkeypatch.setattr(interactive_prompt, "get_enhanced_input", fake_get_enhanced_input)
    return calls


async def run_prompt_loop(
    prompt_provider: Any,
    *,
    default_agent: str,
    available_agents: list[str] | None = None,
    send_func: Callable[..., Any] = noop_send,
    **kwargs: Any,
) -> Any:
    agents = (
        available_agents
        if available_agents is not None
        else list(prompt_provider.registered_agent_names())
    )
    return await InteractivePrompt().prompt_loop(
        send_func=send_func,
        default_agent=default_agent,
        available_agents=agents,
        prompt_provider=cast("AgentApp", prompt_provider),
        **kwargs,
    )
