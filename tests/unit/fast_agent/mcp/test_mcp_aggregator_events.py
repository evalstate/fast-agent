from __future__ import annotations

import asyncio
from typing import Any

import pytest
from mcp_types import ServerCapabilities

from fast_agent.context import Context
from fast_agent.mcp.events_extension import ListEventsResult, PollEventsResult
from fast_agent.mcp.mcp_aggregator import MCPAggregator


class _BaseAggregator(MCPAggregator):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.initialized = True

    async def validate_server(self, server_name: str) -> bool:
        return server_name in self.server_names


@pytest.mark.asyncio
async def test_events_extension_routes_requests_to_the_named_server() -> None:
    calls: list[tuple[str, str, str, bool, bool, dict[str, Any]]] = []

    class _FakeClient:
        async def list_events(self, *, cursor: str | None = None) -> ListEventsResult:
            calls.append(("client", "list_events", "", True, True, {"cursor": cursor}))
            return ListEventsResult(events=[])

        async def poll_events(
            self,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            cursor: str | None = None,
            max_age_ms: int | None = None,
            max_events: int | None = None,
        ) -> PollEventsResult:
            calls.append(
                (
                    "client",
                    "poll_events",
                    name,
                    True,
                    False,
                    {
                        "arguments": arguments,
                        "cursor": cursor,
                        "max_age_ms": max_age_ms,
                        "max_events": max_events,
                    },
                )
            )
            return PollEventsResult(cursor="c1")

    class _EventsAggregator(_BaseAggregator):
        async def get_capabilities(self, server_name: str) -> ServerCapabilities:
            assert server_name == "demo"
            return ServerCapabilities.model_validate(
                {"extensions": {"io.modelcontextprotocol/events": {}}}
            )

        async def run_on_server(
            self,
            server_name: str,
            call: Any,
            *,
            operation_type: str,
            operation_name: str = "",
            detail_label: str | None = None,
            replay_safe: bool = False,
            interactive: bool = True,
            error_factory: Any = None,
        ) -> Any:
            del detail_label, error_factory
            calls.append(
                (server_name, operation_type, operation_name, replay_safe, interactive, {})
            )
            return await call(_FakeClient())

    aggregator = _EventsAggregator(
        server_names=["demo"], connection_persistence=False, context=Context()
    )

    assert await aggregator.supports_events("demo")
    assert not await aggregator.supports_events("other")
    await aggregator.list_events("demo")
    await aggregator.list_events("demo", cursor="page-2")
    await aggregator.poll_events("demo", "job.status_changed")
    polled = await aggregator.poll_events(
        "demo",
        "job.status_changed",
        {"job_id": "job-1"},
        cursor="c0",
        max_age_ms=300_000,
        max_events=50,
    )

    assert polled.cursor == "c1"
    assert calls == [
        ("demo", "events/list", "", True, True, {}),
        ("client", "list_events", "", True, True, {"cursor": None}),
        ("demo", "events/list", "", True, True, {}),
        ("client", "list_events", "", True, True, {"cursor": "page-2"}),
        ("demo", "events/poll", "job.status_changed", True, False, {}),
        (
            "client",
            "poll_events",
            "job.status_changed",
            True,
            False,
            {"arguments": {}, "cursor": None, "max_age_ms": None, "max_events": None},
        ),
        ("demo", "events/poll", "job.status_changed", True, False, {}),
        (
            "client",
            "poll_events",
            "job.status_changed",
            True,
            False,
            {
                "arguments": {"job_id": "job-1"},
                "cursor": "c0",
                "max_age_ms": 300_000,
                "max_events": 50,
            },
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["list_events", "poll_events"])
@pytest.mark.parametrize(
    "capabilities",
    [
        None,
        {},
        {"extensions": {"unrelated/extension": {}}},
    ],
)
async def test_events_guards_reject_before_dispatch(method: str, capabilities) -> None:
    class _GuardAggregator(_BaseAggregator):
        async def get_capabilities(self, server_name: str) -> ServerCapabilities | None:
            assert server_name == "demo"
            return (
                ServerCapabilities.model_validate(capabilities)
                if capabilities is not None
                else None
            )

        async def _execute_on_server(self, *args, **kwargs):
            raise AssertionError("Unsupported request dispatched")

    aggregator = _GuardAggregator(
        server_names=["demo"], connection_persistence=False, context=Context()
    )
    assert not await aggregator.supports_events("demo")
    with pytest.raises(ValueError, match="does not support the events extension"):
        if method == "list_events":
            await aggregator.list_events("demo")
        else:
            await aggregator.poll_events("demo", "job.status_changed")


@pytest.mark.asyncio
async def test_take_event_prompt_messages_clears_toolbar_pending_count() -> None:
    from fast_agent.mcp.background_wake import is_mcp_wake_message
    from fast_agent.mcp.events_extension import EventDescriptor, EventOccurrence
    from fast_agent.ui import notification_tracker

    class _SubscribedAggregator(_BaseAggregator):
        async def list_events(
            self, server_name: str, cursor: str | None = None
        ) -> ListEventsResult:
            del server_name, cursor
            return ListEventsResult(
                events=[EventDescriptor(name="job.status_changed", delivery=["poll"])]
            )

        async def poll_events(
            self,
            server_name: str,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            cursor: str | None = None,
            max_age_ms: int | None = None,
            max_events: int | None = None,
        ) -> PollEventsResult:
            del server_name, name, arguments, max_age_ms, max_events
            if cursor is None:
                return PollEventsResult(
                    events=[
                        EventOccurrence(
                            event_id="ev-1",
                            name="job.status_changed",
                            timestamp="2026-11-12T10:00:00Z",
                            data={"stage": "DONE"},
                        )
                    ],
                    cursor="c1",
                    next_poll_ms=60_000,
                )
            return PollEventsResult(cursor="c1", next_poll_ms=60_000)

    notification_tracker.clear()
    notification_tracker.add_tool_update("other")
    aggregator = _SubscribedAggregator(
        server_names=["demo"], connection_persistence=False, context=Context()
    )
    try:
        await aggregator.events.subscribe("demo", "job.status_changed")
        assert notification_tracker.get_counts_by_type() == {"tool_update": 1, "mcp_event": 1}

        messages = aggregator.take_event_prompt_messages()
        assert len(messages) == 1
        assert is_mcp_wake_message(messages[0])
        assert notification_tracker.get_counts_by_type() == {"tool_update": 1}
    finally:
        await aggregator.events.aclose()
        notification_tracker.clear()


@pytest.mark.asyncio
async def test_collect_server_status_populates_mcp_events_enabled() -> None:
    class _StatusAggregator(_BaseAggregator):
        async def _capabilities_for_status(self, server_name: str) -> ServerCapabilities | None:
            if server_name == "with-events":
                return ServerCapabilities.model_validate(
                    {"extensions": {"io.modelcontextprotocol/events": {}}}
                )
            return ServerCapabilities()

    aggregator = _StatusAggregator(
        server_names=["with-events", "plain"],
        connection_persistence=False,
        context=Context(),
    )
    status_map = await aggregator.collect_server_status()
    assert status_map["with-events"].mcp_events_enabled is True
    assert status_map["plain"].mcp_events_enabled is False


@pytest.mark.asyncio
async def test_toolbar_pending_event_count_is_scoped_per_aggregator_and_cleared_on_close() -> None:
    from fast_agent.mcp.events_extension import EventDescriptor, EventOccurrence
    from fast_agent.ui import notification_tracker

    class _SubscribedAggregator(_BaseAggregator):
        def __init__(self, event_id: str, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._event_id = event_id

        async def list_events(
            self, server_name: str, cursor: str | None = None
        ) -> ListEventsResult:
            del server_name, cursor
            return ListEventsResult(
                events=[EventDescriptor(name="job.status_changed", delivery=["poll"])]
            )

        async def poll_events(
            self,
            server_name: str,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            cursor: str | None = None,
            max_age_ms: int | None = None,
            max_events: int | None = None,
        ) -> PollEventsResult:
            del server_name, name, arguments, max_age_ms, max_events
            if cursor is None:
                return PollEventsResult(
                    events=[
                        EventOccurrence(
                            event_id=self._event_id,
                            name="job.status_changed",
                            timestamp="2026-11-12T10:00:00Z",
                            data={"stage": "DONE"},
                        )
                    ],
                    cursor="c1",
                    next_poll_ms=60_000,
                )
            return PollEventsResult(cursor="c1", next_poll_ms=60_000)

    notification_tracker.clear()
    agg_one = _SubscribedAggregator(
        "ev-1", server_names=["demo"], connection_persistence=False, context=Context()
    )
    agg_two = _SubscribedAggregator(
        "ev-2", server_names=["demo"], connection_persistence=False, context=Context()
    )
    try:
        await agg_one.events.subscribe("demo", "job.status_changed")
        await agg_two.events.subscribe("demo", "job.status_changed")
        assert notification_tracker.get_counts_by_type() == {"mcp_event": 2}

        # Draining agg_one keeps agg_two's pending count intact.
        assert len(agg_one.take_event_prompt_messages()) == 1
        assert notification_tracker.get_counts_by_type() == {"mcp_event": 1}

        # Closing agg_two without draining clears its unread event notification.
        await agg_two.close()
        assert notification_tracker.get_counts_by_type() == {}
    finally:
        await agg_one.close()
        await agg_two.close()
        notification_tracker.clear()


@pytest.mark.asyncio
async def test_declared_events_pass_once_every_and_origin_and_aggregator_wake_helpers() -> None:
    from pydantic import ValidationError

    from fast_agent.config import MCPEventSubscriptionSettings, MCPServerSettings
    from fast_agent.mcp.events_extension import EventDescriptor

    with pytest.raises(ValidationError):
        MCPEventSubscriptionSettings(name="job.status_changed", every="invalid")
    with pytest.raises(ValidationError):
        MCPEventSubscriptionSettings(name="job.status_changed", every=True)  # type: ignore[arg-type]

    class _DeclaredAggregator(_BaseAggregator):
        async def list_events(
            self, server_name: str, cursor: str | None = None
        ) -> ListEventsResult:
            del server_name, cursor
            return ListEventsResult(
                events=[EventDescriptor(name="job.status_changed", delivery=["poll"])]
            )

        async def poll_events(
            self,
            server_name: str,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            cursor: str | None = None,
            max_age_ms: int | None = None,
            max_events: int | None = None,
        ) -> PollEventsResult:
            del server_name, name, arguments, cursor, max_age_ms, max_events
            return PollEventsResult(cursor="c1", next_poll_ms=60_000)

    aggregator = _DeclaredAggregator(
        server_names=["demo"],
        connection_persistence=False,
        context=Context(),
    )
    aggregator._attached_server_names.append("demo")
    aggregator._attachment_configs["demo"] = MCPServerSettings(
        name="demo",
        command="echo",
        events=[
            MCPEventSubscriptionSettings(
                name="job.status_changed",
                arguments={"job_id": "1"},
                wake=True,
                once=True,
                every="5m",
            )
        ],
    )
    try:
        await aggregator.start_configured_events()
        [sub] = aggregator.events.subscriptions()
        assert sub.origin == "declared"
        assert sub.wake is True
        assert sub.once is True
        assert sub.min_poll_ms == 300_000
        assert aggregator.active_wake_subscriptions() == [sub]

        # Model cannot modify or unsubscribe declared subscriptions.
        with pytest.raises(ValueError, match="declared-owned"):
            await aggregator.events.unsubscribe(sub.key, origin="model")

        # Wake budget lives on aggregator.background_wake.
        for _ in range(aggregator.background_wake.max_consecutive_wakes):
            aggregator.background_wake.record_wake_turn()
        assert aggregator.background_wake.wake_paused is True
        aggregator.background_wake.reset_wake_budget()
        assert aggregator.background_wake.wake_paused is False
    finally:
        await aggregator.close()


@pytest.mark.asyncio
async def test_interactive_prompt_does_not_reset_wake_budget_on_hc_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import cast

    from fast_agent.agents.agent_types import AgentType
    from fast_agent.core.agent_app import AgentRefreshResult
    from fast_agent.mcp.background_wake import BackgroundWake
    from fast_agent.ui import interactive_prompt
    from fast_agent.ui.interactive_prompt import InteractivePrompt

    class _TrackingWake(BackgroundWake):
        def __init__(self, agent: _BudgetAgent) -> None:
            super().__init__()
            self._agent = agent

        def record_wake_turn(self) -> None:
            self._agent.records += 1
            super().record_wake_turn()

        def reset_wake_budget(self) -> None:
            self._agent.resets += 1
            super().reset_wake_budget()

    class _BudgetAgent:
        def __init__(self) -> None:
            self.message_history: list[Any] = []
            self.resets = 0
            self.records = 0
            self._wake = _TrackingWake(self)

        @property
        def background_wake(self) -> BackgroundWake:
            return self._wake

    class _App:
        def __init__(self) -> None:
            self.agent = _BudgetAgent()
            self.no_home_mode = False
            self.missing_shell_cwd_policy_override = None

        async def refresh_if_needed(self) -> bool:
            return False

        def latest_refresh_result(self) -> AgentRefreshResult:
            return AgentRefreshResult(changed=False)

        def _agent(self, _name: str) -> _BudgetAgent:
            return self.agent

        def visible_agent_names(self, *, force_include: str | None = None) -> list[str]:
            del force_include
            return ["agent1"]

        def visible_agent_types(self, *, force_include: str | None = None) -> dict[str, AgentType]:
            del force_include
            return {"agent1": AgentType.BASIC}

        def registered_agent_names(self) -> list[str]:
            return ["agent1"]

        def registered_agents(self) -> dict[str, _BudgetAgent]:
            return {"agent1": self.agent}

        def resolve_target_agent_name(self, agent_name: str | None = None) -> str | None:
            return agent_name or "agent1"

    app = _App()
    inputs = iter(['<hc from="peer">automated ping</hc>', "hello human", "STOP"])

    async def fake_get_enhanced_input(*_args: Any, **_kwargs: Any) -> str:
        return next(inputs)

    monkeypatch.setattr(interactive_prompt, "get_enhanced_input", fake_get_enhanced_input)

    async def fake_send(_payload: Any, _agent_name: str) -> str:
        return "ok"

    await InteractivePrompt().prompt_loop(
        send_func=fake_send,
        default_agent="agent1",
        available_agents=["agent1"],
        prompt_provider=cast("Any", app),
    )

    # Only the human-typed turn reset the budget; the <hc> turn did not.
    assert app.agent.resets == 1


@pytest.mark.asyncio
async def test_clear_agent_histories_calls_reset_events() -> None:
    from fast_agent.commands.handlers.shared import clear_agent_histories

    class _ResettableAgent:
        def __init__(self) -> None:
            self.name = "main"
            self.usage_accumulator = None
            self.cleared = False
            self.events_reset = False

        def clear(self, *, clear_prompts: bool = False) -> None:
            del clear_prompts
            self.cleared = True

        def pop_last_message(self) -> Any:
            return None

        @property
        def message_history(self) -> list[Any]:
            return []

        def load_message_history(self, messages: list[Any]) -> None:
            del messages

        async def reset_events(self) -> None:
            self.events_reset = True

    agent = _ResettableAgent()
    cleared = await clear_agent_histories({"main": agent})

    assert cleared == ["main"]
    assert agent.cleared is True
    assert agent.events_reset is True


@pytest.mark.asyncio
async def test_start_configured_events_survives_runtime_error_without_breaking_turns() -> None:
    from fast_agent.config import MCPEventSubscriptionSettings, MCPServerSettings

    class _FailingEventsAggregator(_BaseAggregator):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.list_calls = 0

        async def list_events(
            self, server_name: str, cursor: str | None = None
        ) -> ListEventsResult:
            del server_name, cursor
            self.list_calls += 1
            raise RuntimeError("transport disconnected")

    aggregator = _FailingEventsAggregator(
        server_names=["offline"],
        connection_persistence=False,
        context=Context(),
    )
    aggregator._attached_server_names = ["offline"]
    aggregator._attachment_configs["offline"] = MCPServerSettings(
        name="offline",
        command="echo",
        events=[MCPEventSubscriptionSettings(name="job.status_changed")],
    )

    await aggregator.start_configured_events()
    assert aggregator._configured_events_started is True
    assert aggregator.list_calls == 1

    # Subsequent calls are no-ops and do not fail turns.
    await aggregator.start_configured_events()
    assert aggregator.list_calls == 1
    await aggregator.events.aclose()


@pytest.mark.asyncio
async def test_start_configured_events_preserves_restored_overrides_and_completed_once() -> None:
    from fast_agent.config import MCPEventSubscriptionSettings, MCPServerSettings
    from fast_agent.mcp.events_extension import EventDescriptor, EventOccurrence

    class _RestorableAggregator(_BaseAggregator):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.poll_calls: list[tuple[str, str | None]] = []

        async def list_events(
            self, server_name: str, cursor: str | None = None
        ) -> ListEventsResult:
            del server_name, cursor
            return ListEventsResult(
                events=[
                    EventDescriptor(name="job.progress", delivery=["poll"]),
                    EventDescriptor(name="job.done", delivery=["poll"]),
                ]
            )

        async def poll_events(
            self,
            server_name: str,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            cursor: str | None = None,
            max_age_ms: int | None = None,
            max_events: int | None = None,
        ) -> PollEventsResult:
            del server_name, arguments, max_age_ms, max_events
            self.poll_calls.append((name, cursor))
            if name == "job.done" and cursor == "c0":
                return PollEventsResult(
                    events=[
                        EventOccurrence(
                            event_id="done-1",
                            name="job.done",
                            timestamp="2026-11-27T10:00:00Z",
                            data={"ok": True},
                        )
                    ],
                    cursor="c1",
                    next_poll_ms=60_000,
                )
            return PollEventsResult(events=[], cursor="c1", next_poll_ms=60_000)

    aggregator = _RestorableAggregator(
        server_names=["jobs"],
        connection_persistence=False,
        context=Context(),
    )
    aggregator._attached_server_names = ["jobs"]
    aggregator._attachment_configs["jobs"] = MCPServerSettings(
        name="jobs",
        command="echo",
        events=[
            MCPEventSubscriptionSettings(name="job.progress", wake=False, every="5s"),
            MCPEventSubscriptionSettings(name="job.done", once=True),
        ],
    )

    try:
        # Simulate cold --resume hydrating persisted subscriptions before start_configured_events().
        restored_active = await aggregator.restore_event_subscription(
            "jobs",
            "job.progress",
            {},
            wake=True,
            min_poll_ms=15_000,
            origin="declared",
            cursor="c0",
        )
        restored_once = await aggregator.restore_event_subscription(
            "jobs",
            "job.done",
            {},
            once=True,
            origin="declared",
            cursor="c0",
        )
        assert restored_once.status == "completed"
        polls_after_restore = len(aggregator.poll_calls)

        await aggregator.start_configured_events()

        assert restored_active.wake is True
        assert restored_active.min_poll_ms == 15_000
        assert restored_once.status == "completed"
        assert len(aggregator.poll_calls) == polls_after_restore
    finally:
        await aggregator.events.aclose()


@pytest.mark.asyncio
async def test_rollback_server_attachment_clear_existing_unsubscribes_events() -> None:
    from fast_agent.mcp.events_extension import EventDescriptor
    from fast_agent.mcp_server_registry import ServerRegistry

    class _SubscribedAggregator(_BaseAggregator):
        async def list_events(
            self, server_name: str, cursor: str | None = None
        ) -> ListEventsResult:
            del server_name, cursor
            return ListEventsResult(
                events=[EventDescriptor(name="job.status_changed", delivery=["poll"])]
            )

        async def poll_events(
            self,
            server_name: str,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            cursor: str | None = None,
            max_age_ms: int | None = None,
            max_events: int | None = None,
        ) -> PollEventsResult:
            del server_name, name, arguments, cursor, max_age_ms, max_events
            return PollEventsResult(events=[], cursor="c1", next_poll_ms=60_000)

    aggregator = _SubscribedAggregator(
        server_names=["jobs"],
        connection_persistence=False,
        context=Context(server_registry=ServerRegistry()),
    )
    aggregator._attached_server_names = ["jobs"]

    try:
        await aggregator.events.subscribe("jobs", "job.status_changed")
        assert len(aggregator.events.subscriptions()) == 1
        assert aggregator.events.cached_descriptors("jobs") is not None

        await aggregator._rollback_server_attachment(
            "jobs",
            clear_existing=True,
        )

        assert aggregator.events.subscriptions() == []
        assert aggregator.events.cached_descriptors("jobs") is None
    finally:
        await aggregator.events.aclose()


@pytest.mark.asyncio
async def test_notification_tracker_count_stays_bounded_at_inbox_cap() -> None:
    from fast_agent.mcp.events_extension import EventDescriptor, EventOccurrence
    from fast_agent.mcp.events_subscriptions import EventSubscriptionManager
    from fast_agent.ui import notification_tracker

    class _BurstAggregator(_BaseAggregator):
        async def list_events(
            self, server_name: str, cursor: str | None = None
        ) -> ListEventsResult:
            del server_name, cursor
            return ListEventsResult(
                events=[EventDescriptor(name="job.status_changed", delivery=["poll"])]
            )

        async def poll_events(
            self,
            server_name: str,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            cursor: str | None = None,
            max_age_ms: int | None = None,
            max_events: int | None = None,
        ) -> PollEventsResult:
            del server_name, name, arguments, cursor, max_age_ms, max_events
            return PollEventsResult(
                events=[
                    EventOccurrence(
                        event_id=f"ev-{idx}",
                        name="job.status_changed",
                        timestamp="2026-11-27T10:00:00Z",
                        data={"index": idx},
                    )
                    for idx in range(10)
                ],
                cursor="c1",
                next_poll_ms=60_000,
            )

    notification_tracker.clear()
    aggregator = _BurstAggregator(
        server_names=["jobs"],
        connection_persistence=False,
        context=Context(),
    )
    owner = aggregator._event_notification_owner()
    bounded_manager = EventSubscriptionManager(aggregator, max_inbox=3)
    bounded_manager.add_listener(
        lambda _item: notification_tracker.set_mcp_event_count(
            bounded_manager.pending_count, owner=owner
        )
    )
    aggregator._events = bounded_manager

    try:
        await aggregator.events.subscribe("jobs", "job.status_changed")
        assert aggregator.events.pending_count == 3
        assert notification_tracker.get_counts_by_type() == {"mcp_event": 3}
        assert notification_tracker.notifications == []
    finally:
        await aggregator.close()
        notification_tracker.clear()


@pytest.mark.asyncio
async def test_suppress_interactive_oauth_uses_stored_token_and_skips_401_authorization() -> None:
    import httpx2 as httpx
    from mcp.shared.auth import OAuthClientMetadata, OAuthToken
    from pydantic import AnyUrl

    from fast_agent.mcp.oauth_client import (
        InMemoryTokenStorage,
        OAuthClientProvider,
        is_interactive_oauth_allowed,
        suppress_interactive_oauth,
    )

    storage = InMemoryTokenStorage()
    await storage.set_tokens(
        OAuthToken(
            access_token="stored-secret-token",
            token_type="Bearer",
            expires_in=3600,
        )
    )
    auth_calls = 0

    async def _fail_redirect(_url: str) -> None:
        nonlocal auth_calls
        auth_calls += 1
        raise AssertionError("Interactive redirect must not be triggered")

    async def _fail_callback() -> tuple[str, str | None]:
        raise AssertionError("Interactive callback must not be triggered")

    provider = OAuthClientProvider(
        server_url="https://example.test/mcp",
        discovery_server_url="https://example.test/mcp",
        client_metadata=OAuthClientMetadata(
            client_name="test",
            redirect_uris=[AnyUrl("http://127.0.0.1:8080/callback")],
        ),
        storage=storage,
        redirect_handler=_fail_redirect,
        callback_handler=_fail_callback,
    )

    # (a) Stored OAuth token is attached silently under suppress_interactive_oauth()
    assert is_interactive_oauth_allowed() is True
    with suppress_interactive_oauth():
        assert is_interactive_oauth_allowed() is False
        req = httpx.Request("POST", "https://example.test/mcp")
        flow = provider.async_auth_flow(req)
        sent = await anext(flow)
        assert sent.headers.get("Authorization") == "Bearer stored-secret-token"
        with pytest.raises(StopAsyncIteration):
            await flow.asend(httpx.Response(200, request=sent))

        # (b) 401 under suppress_interactive_oauth() does NOT enter _perform_authorization()
        req401 = httpx.Request("POST", "https://example.test/mcp")
        flow401 = provider.async_auth_flow(req401)
        sent401 = await anext(flow401)
        assert sent401.headers.get("Authorization") == "Bearer stored-secret-token"
        with pytest.raises(StopAsyncIteration):
            await flow401.asend(
                httpx.Response(
                    401,
                    request=sent401,
                    headers={"WWW-Authenticate": 'Bearer realm="mcp"'},
                )
            )
    assert auth_calls == 0
    assert is_interactive_oauth_allowed() is True


@pytest.mark.asyncio
async def test_poll_events_uses_cached_capabilities_and_runs_non_interactively() -> None:
    from fast_agent.mcp.oauth_client import is_interactive_oauth_allowed

    observed_interactive_allowed: list[bool] = []

    class _FakeClient:
        async def poll_events(
            self, name: str, arguments: dict[str, Any], **_kwargs: Any
        ) -> PollEventsResult:
            del name, arguments
            observed_interactive_allowed.append(is_interactive_oauth_allowed())
            return PollEventsResult(cursor="c1", next_poll_ms=5000)

    class _CachedCapsAggregator(_BaseAggregator):
        def cached_capabilities(self, server_name: str) -> ServerCapabilities | None:
            assert server_name == "demo"
            return ServerCapabilities.model_validate(
                {"extensions": {"io.modelcontextprotocol/events": {}}}
            )

        async def get_capabilities(self, server_name: str) -> ServerCapabilities | None:
            raise AssertionError(
                f"get_capabilities should not be called when cached ({server_name})"
            )

        async def _execute_initial_server_operation(
            self, server_name: str, try_execute: Any
        ) -> Any:
            assert server_name == "demo"
            return await try_execute(_FakeClient())

    aggregator = _CachedCapsAggregator(
        server_names=["demo"], connection_persistence=False, context=Context()
    )
    result = await aggregator.poll_events("demo", "job.status_changed")
    assert result.cursor == "c1"
    assert observed_interactive_allowed == [False]

    # Cold path: load_servers() and uncached get_capabilities() also run with interactive OAuth suppressed
    cold_flags: list[tuple[str, bool]] = []

    class _ColdAggregator(MCPAggregator):
        async def load_servers(self, force_connect: bool = False) -> None:
            del force_connect
            cold_flags.append(("load_servers", is_interactive_oauth_allowed()))
            self.initialized = True

        async def get_capabilities(self, server_name: str) -> ServerCapabilities | None:
            assert server_name == "demo"
            cold_flags.append(("get_capabilities", is_interactive_oauth_allowed()))
            return ServerCapabilities.model_validate(
                {"extensions": {"io.modelcontextprotocol/events": {}}}
            )

        async def _execute_initial_server_operation(
            self, server_name: str, try_execute: Any
        ) -> Any:
            assert server_name == "demo"
            return await try_execute(_FakeClient())

    cold = _ColdAggregator(server_names=["demo"], connection_persistence=False, context=Context())
    assert cold.initialized is False
    assert is_interactive_oauth_allowed() is True
    cold_result = await cold.poll_events("demo", "job.status_changed")
    assert cold_result.cursor == "c1"
    assert cold_flags == [("load_servers", False), ("get_capabilities", False)]
    assert is_interactive_oauth_allowed() is True


@pytest.mark.asyncio
async def test_open_event_stream_does_not_replay_on_connection_error() -> None:
    attempts = 0

    class _FailingStreamClient:
        async def open_event_stream(
            self, name: str, arguments: dict[str, Any], **_kwargs: Any
        ) -> Any:
            nonlocal attempts
            del name, arguments
            attempts += 1
            raise ConnectionError("socket reset")

    class _StreamAggregator(_BaseAggregator):
        def cached_capabilities(self, server_name: str) -> ServerCapabilities | None:
            assert server_name == "demo"
            return ServerCapabilities.model_validate(
                {"extensions": {"io.modelcontextprotocol/events": {}}}
            )

        async def _execute_initial_server_operation(
            self, server_name: str, try_execute: Any
        ) -> Any:
            assert server_name == "demo"
            return await try_execute(_FailingStreamClient())

        async def _reconnect_and_replay_server_operation(
            self, server_name: str, try_execute: Any
        ) -> Any:
            raise AssertionError("open_event_stream must not replay on ConnectionError")

    aggregator = _StreamAggregator(
        server_names=["demo"], connection_persistence=False, context=Context()
    )
    with pytest.raises(ConnectionError, match="socket reset"):
        await aggregator.open_event_stream("demo", "job.status_changed")
    assert attempts == 1


@pytest.mark.asyncio
async def test_wake_budget_follows_the_client_setting() -> None:
    from fast_agent.config import MCPClientSettings, MCPSettings, Settings

    settings = Settings(mcp=MCPSettings(client=MCPClientSettings(max_consecutive_wakes=3)))
    aggregator = _BaseAggregator(
        server_names=["demo"], connection_persistence=False, context=Context(config=settings)
    )
    for _ in range(2):
        aggregator.background_wake.record_wake_turn()
    assert aggregator.background_wake.wake_paused is False
    aggregator.background_wake.record_wake_turn()
    assert aggregator.background_wake.wake_paused is True


@pytest.mark.asyncio
async def test_wake_budget_setting_of_zero_means_no_limit() -> None:
    from fast_agent.config import MCPClientSettings, MCPSettings, Settings

    settings = Settings(mcp=MCPSettings(client=MCPClientSettings(max_consecutive_wakes=0)))
    aggregator = _BaseAggregator(
        server_names=["demo"], connection_persistence=False, context=Context(config=settings)
    )
    for _ in range(50):
        aggregator.background_wake.record_wake_turn()
    assert aggregator.background_wake.wake_paused is False
    await asyncio.wait_for(aggregator.background_wake.wait_until_unpaused(), timeout=1)


@pytest.mark.asyncio
async def test_events_tool_status_reflects_background_wake_budget() -> None:
    import json

    from fast_agent.tools.events_tool import execute_events_tool

    aggregator = _BaseAggregator(
        server_names=["demo"], connection_persistence=False, context=Context()
    )
    for _ in range(aggregator.background_wake.max_consecutive_wakes):
        aggregator.background_wake.record_wake_turn()
    assert aggregator.background_wake.wake_paused is True
    assert aggregator.events.wake_paused is True

    from mcp_types import TextContent

    result = await execute_events_tool(aggregator, {"action": "status"})
    assert result.is_error is not True
    assert isinstance(result.content[0], TextContent)
    payload = json.loads(result.content[0].text)
    assert payload["wake_paused"] is True

    aggregator.background_wake.reset_wake_budget()
    result_after = await execute_events_tool(aggregator, {"action": "status"})
    assert isinstance(result_after.content[0], TextContent)
    payload_after = json.loads(result_after.content[0].text)
    assert payload_after["wake_paused"] is False
