"""Subscription state and detail formatting for the Live MCP events sheets."""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from mcp.shared.exceptions import MCPError
from mcp_types import INVALID_PARAMS

from fast_agent.commands.handlers.events import EventsPickerResult
from fast_agent.mcp.events_subscriptions import format_poll_interval

if TYPE_CHECKING:
    from collections.abc import Callable

    from fast_agent.mcp.events_extension import EventDescriptor
    from fast_agent.mcp.events_subscriptions import EventSubscription, SubscriptionOrigin

SUBSCRIBED_GROUP = "subscribed"
"""Tab group showing active and ended event subscriptions."""

_PAGE = 10
_MIN_ROWS = 10
_MAX_ROWS = 18
_CHROME_ROWS = 7
_KEY_HINTS = (
    " Type to search · Tab group · Space toggle · w wake · p poll · x/Del remove · Enter · Esc"
)
_WORD_SEPARATORS = re.compile(r"[\s_/.:-]+")


class EventsPickerManager(Protocol):
    """Subset of ``EventSubscriptionManager`` needed by the interactive picker."""

    def subscriptions(self) -> list[EventSubscription]: ...

    def can_push(self, server_name: str) -> bool: ...

    async def subscribe(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, object] | None = None,
        *,
        wake: bool = False,
        once: bool = False,
        min_poll_ms: int | None = None,
        origin: SubscriptionOrigin = "user",
    ) -> EventSubscription: ...

    async def unsubscribe(self, key: str) -> bool: ...

    def poll_now(self, key: str) -> bool: ...


@runtime_checkable
class _DisplayServerNameManager(Protocol):
    def display_server_name(self, server_name: str) -> str: ...


def _identity_server_name(server_name: str) -> str:
    return server_name


def _allow_push(_server_name: str) -> bool:
    return True


def _required_argument_names(descriptor: EventDescriptor | None) -> tuple[str, ...]:
    if descriptor is None or not isinstance(descriptor.input_schema, Mapping):
        return ()
    properties = descriptor.input_schema.get("properties")
    raw_required = descriptor.input_schema.get("required")
    if not isinstance(raw_required, list):
        return ()
    if isinstance(properties, Mapping):
        return tuple(name for name in raw_required if isinstance(name, str) and name in properties)
    return tuple(name for name in raw_required if isinstance(name, str))


def _format_arguments_inline(arguments: Mapping[str, object]) -> str:
    if not arguments:
        return ""
    parts: list[str] = []
    for key, value in sorted(arguments.items()):
        rendered = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))
        parts.append(f"{key}={rendered}")
    return " ".join(parts)


@dataclass(frozen=True, slots=True)
class EventsPickerItem:
    """One row in the events picker (either a subscription or an offered event type)."""

    kind: Literal["subscribed", "available"]
    server_name: str
    name: str
    descriptor: EventDescriptor | None = None
    subscription: EventSubscription | None = None
    can_push: bool = True
    argument_hint: str = ""

    @property
    def is_subscribed(self) -> bool:
        return self.kind == "subscribed" and self.subscription is not None

    @property
    def is_active(self) -> bool:
        return self.subscription is not None and self.subscription.status == "active"

    @property
    def is_pollable(self) -> bool:
        return self.descriptor is not None and self.descriptor.supports("poll")

    @property
    def is_subscribable(self) -> bool:
        if self.descriptor is None:
            return False
        return self.descriptor.supports("poll") or (
            self.can_push and self.descriptor.supports("push")
        )

    @property
    def is_selectable(self) -> bool:
        return self.is_subscribed or self.is_subscribable

    @property
    def is_dimmed(self) -> bool:
        if self.is_subscribed:
            return not self.is_active
        return not self.is_subscribable

    @property
    def required_args(self) -> tuple[str, ...]:
        return _required_argument_names(self.descriptor)

    def prefill_command(self) -> str | None:
        """Draft a command if the schema or a rejected empty subscription requires input."""
        if self.kind != "available" or not self.is_subscribable:
            return None
        if not self.required_args and not self.argument_hint:
            return None
        arg_placeholders = " ".join(f"{arg}=" for arg in self.required_args)
        return (
            f"/events subscribe {shlex.quote(self.server_name)} "
            f"{shlex.quote(self.name)} {arg_placeholders}"
        )

    @property
    def row_key(self) -> str:
        if self.subscription is not None:
            return f"sub:{self.subscription.key}"
        return f"avail:{self.server_name}:{self.name}"

    @property
    def arguments_text(self) -> str:
        return _format_arguments_inline(self.subscription.arguments) if self.subscription else ""

    def format_row(self, *, subscribed: bool = False) -> str:
        """Render the single-line list row label."""
        if self.kind == "subscribed" and self.subscription is not None:
            sub = self.subscription
            args_text = self.arguments_text
            head = f"● {self.server_name} {self.name}"
            if args_text:
                head = f"{head} {args_text}"
            mode = "wake" if sub.wake else "passive"
            return f"{head} · {mode} · {sub.delivered} delivered · {sub.status}"

        bullet = "●" if subscribed else "○"
        req = self.required_args
        req_text = f" ({', '.join(f'{arg}*' for arg in req)})" if req else ""
        delivery = " ".join(self.descriptor.delivery) if self.descriptor is not None else ""
        suffix = f" {delivery}" if delivery else ""
        return f"{bullet} {self.server_name} {self.name}{req_text}{suffix}"

    def matches(self, query: str) -> bool:
        """Whether ``query`` matches this row by substring or word-prefix terms."""
        needle = query.casefold()
        fields: list[str] = [self.server_name, self.name]
        if self.descriptor is not None and self.descriptor.description:
            fields.append(self.descriptor.description)
        if self.subscription is not None:
            fields.append(self.subscription.key)
            if self.subscription.arguments:
                fields.append(_format_arguments_inline(self.subscription.arguments))
        lowered = tuple(value.casefold() for value in fields)
        if any(needle in value for value in lowered):
            return True
        terms = [term for term in _WORD_SEPARATORS.split(needle) if term]
        words = [word for value in lowered for word in _WORD_SEPARATORS.split(value) if word]
        return bool(terms) and all(any(word.startswith(term) for word in words) for term in terms)


def format_event_detail_text(item: EventsPickerItem | None) -> str:
    if item is None:
        return "Nothing selected."

    lines = [f"{item.server_name} / {item.name}"]
    if item.subscription is not None:
        sub = item.subscription
        status = f"{sub.status}: {sub.last_error}" if sub.last_error else sub.status
        mode = "wake" if sub.wake else "passive"
        meta_parts = [f"id: {sub.key}", mode, f"{sub.delivered} delivered", status]
        if sub.once:
            meta_parts.append("once")
        if sub.min_poll_ms is not None:
            meta_parts.append(f"every {format_poll_interval(sub.min_poll_ms)}")
        lines.append(" · ".join(meta_parts))
        if sub.last_received_at is not None:
            received = sub.last_received_at.isoformat(timespec="seconds")
            lines.append(f"Last received: {received}")
        if sub.arguments:
            lines.append(f"Args: {_format_arguments_inline(sub.arguments)}")

    descriptor = item.descriptor
    if descriptor is not None:
        delivery = ", ".join(descriptor.delivery) or "none"
        if not item.is_subscribable:
            lines.append(f"Delivery: {delivery} (not subscribable)")
        else:
            lines.append(f"Delivery: {delivery}")

        if descriptor.description:
            lines.append(f"\n{descriptor.description.strip()}")

        if isinstance(descriptor.input_schema, Mapping):
            properties = descriptor.input_schema.get("properties")
            required_set = set(_required_argument_names(descriptor))
            if isinstance(properties, Mapping) and properties:
                lines.append("\nArguments:")
                for key, raw_prop in properties.items():
                    if not isinstance(key, str):
                        continue
                    mark = "*" if key in required_set else ""
                    prop = raw_prop if isinstance(raw_prop, Mapping) else {}
                    extras: list[str] = []
                    prop_type = prop.get("type")
                    if isinstance(prop_type, str):
                        extras.append(prop_type)
                    enum_values = prop.get("enum")
                    if isinstance(enum_values, list) and enum_values:
                        rendered_enum = ", ".join(str(v) for v in enum_values[:6])
                        if len(enum_values) > 6:
                            rendered_enum += ", …"
                        extras.append(f"enum: {rendered_enum}")
                    if "default" in prop:
                        extras.append(f"default={prop['default']!r}")
                    extra_text = f" ({'; '.join(extras)})" if extras else ""
                    desc = prop.get("description")
                    desc_text = (
                        f" — {desc.strip()}" if isinstance(desc, str) and desc.strip() else ""
                    )
                    lines.append(f"  {key}{mark}{extra_text}{desc_text}")

        if isinstance(descriptor.payload_schema, Mapping):
            payload_props = descriptor.payload_schema.get("properties")
            if isinstance(payload_props, Mapping) and payload_props:
                keys = [k for k in payload_props if isinstance(k, str)]
                if keys:
                    lines.append("\nPayload keys:")
                    lines.append(f"  {', '.join(keys)}")

    return "\n".join(lines) + "\n"


@dataclass(slots=True)
class EventsPickerState:
    """Pure-Python state for the interactive ``/events select`` picker."""

    subscriptions: tuple[EventsPickerItem, ...] = ()
    available_by_server: dict[str, tuple[EventsPickerItem, ...]] = field(default_factory=dict)
    query: str = ""
    group_index: int = 0
    cursor: int = 0
    status_message: str = ""
    display_server_name: Callable[[str], str] = field(
        default=_identity_server_name, repr=False, compare=False
    )

    @classmethod
    def from_data(
        cls,
        *,
        subscriptions: Sequence[EventSubscription],
        descriptors_by_server: Mapping[str, Sequence[EventDescriptor]],
        display_server_name: Callable[[str], str] = _identity_server_name,
        can_push: Callable[[str], bool] = _allow_push,
    ) -> EventsPickerState:
        descriptor_lookup: dict[tuple[str, str], EventDescriptor] = {}
        available_by_server: dict[str, tuple[EventsPickerItem, ...]] = {}
        for raw_server_name, descriptors in descriptors_by_server.items():
            server_name = display_server_name(raw_server_name)
            push_usable = can_push(raw_server_name)
            for descriptor in descriptors:
                descriptor_lookup[(server_name, descriptor.name)] = descriptor
            available_by_server[server_name] = tuple(
                EventsPickerItem(
                    kind="available",
                    server_name=server_name,
                    name=descriptor.name,
                    descriptor=descriptor,
                    can_push=push_usable,
                )
                for descriptor in descriptors
            )

        sub_items = tuple(
            EventsPickerItem(
                kind="subscribed",
                server_name=display_server_name(sub.server_name),
                name=sub.name,
                descriptor=descriptor_lookup.get((display_server_name(sub.server_name), sub.name)),
                subscription=sub,
            )
            for sub in subscriptions
        )
        initial_group = 0 if sub_items else (1 if available_by_server else 0)
        return cls(
            subscriptions=sub_items,
            available_by_server=available_by_server,
            group_index=initial_group,
            display_server_name=display_server_name,
        )

    def refresh_subscriptions(self, subscriptions: Sequence[EventSubscription]) -> None:
        """Replace subscription rows while preserving descriptors, group, and cursor bounds."""
        descriptor_lookup: dict[tuple[str, str], EventDescriptor] = {}
        for server_name, items in self.available_by_server.items():
            for item in items:
                if item.descriptor is not None:
                    descriptor_lookup[(server_name, item.name)] = item.descriptor
        self.subscriptions = tuple(
            EventsPickerItem(
                kind="subscribed",
                server_name=self.display_server_name(sub.server_name),
                name=sub.name,
                descriptor=descriptor_lookup.get(
                    (self.display_server_name(sub.server_name), sub.name)
                ),
                subscription=sub,
            )
            for sub in subscriptions
        )
        self._clamp_cursor()

    @property
    def groups(self) -> tuple[str, ...]:
        return (SUBSCRIBED_GROUP, *self.available_by_server.keys())

    @property
    def group(self) -> str:
        groups = self.groups
        return groups[self.group_index % len(groups)]

    @property
    def visible(self) -> tuple[EventsPickerItem, ...]:
        group = self.group
        items = (
            self.subscriptions
            if group == SUBSCRIBED_GROUP
            else self.available_by_server.get(group, ())
        )
        if not self.query:
            return items
        return tuple(item for item in items if item.matches(self.query))

    @property
    def current(self) -> EventsPickerItem | None:
        visible = self.visible
        return visible[self.cursor] if 0 <= self.cursor < len(visible) else None

    def _clamp_cursor(self) -> None:
        count = len(self.visible)
        self.cursor = min(max(self.cursor, 0), max(count - 1, 0))

    def type_text(self, text: str) -> None:
        self.query += text
        self.cursor = 0

    def backspace(self) -> None:
        self.query = self.query[:-1]
        self.cursor = 0

    def clear_query(self) -> None:
        self.query = ""
        self.cursor = 0

    def cycle_group(self, delta: int) -> None:
        self.group_index = (self.group_index + delta) % len(self.groups)
        self.cursor = 0

    def move(self, delta: int) -> None:
        count = len(self.visible)
        self.cursor = min(max(self.cursor + delta, 0), max(count - 1, 0))

    def move_to(self, index: int) -> None:
        self.cursor = 0
        self.move(index)

    def is_item_subscribed(self, item: EventsPickerItem) -> bool:
        """Whether an available item has an active subscription (showing ● on the server tab)."""
        if item.kind == "subscribed":
            return item.is_active
        return any(
            sub_item.is_active
            and sub_item.server_name == item.server_name
            and sub_item.name == item.name
            for sub_item in self.subscriptions
        )

    def detail_text(self) -> str:
        return format_event_detail_text(self.current)

    def toggle_wake_current(self) -> EventSubscription | None:
        """Toggle ``wake`` on the currently highlighted active subscription."""
        item = self.current
        if item is None or not item.is_active or item.subscription is None:
            return None
        item.subscription.wake = not item.subscription.wake
        mode = "wake" if item.subscription.wake else "passive"
        self.status_message = f"{item.subscription.key}: {mode}"
        return item.subscription

    def enter_action(self) -> tuple[Literal["close", "subscribe", "prefill", "noop"], str | None]:
        """Determine what pressing Enter does on the current row."""
        item = self.current
        if item is None:
            return ("close", None)
        if item.is_subscribed:
            return ("close", None)
        if not item.is_subscribable:
            self.status_message = f"{item.name} is not subscribable"
            return ("noop", None)
        prefill = item.prefill_command()
        if prefill is not None:
            return ("prefill", prefill)
        return ("subscribe", None)


class EventsPickerController:
    """Manage subscriptions for the Live events and MCP inspector sheets."""

    def __init__(
        self,
        *,
        manager: EventsPickerManager,
        descriptors_by_server: Mapping[str, Sequence[EventDescriptor]],
        server_key: str | None = None,
    ) -> None:
        self.manager = manager
        self.server_key = server_key
        # A server inspector targets the exact registry key, even when two
        # attached servers share a display name.
        display_fn = (
            manager.display_server_name
            if server_key is None and isinstance(manager, _DisplayServerNameManager)
            else _identity_server_name
        )
        self.state = EventsPickerState.from_data(
            subscriptions=self._subscriptions(),
            descriptors_by_server=descriptors_by_server,
            display_server_name=display_fn,
            can_push=manager.can_push,
        )
        self._mutation_in_flight = False

    def _subscriptions(self) -> list[EventSubscription]:
        subs = self.manager.subscriptions()
        if self.server_key is None:
            return subs
        return [sub for sub in subs if sub.server_name == self.server_key]

    def server_items(self) -> tuple[EventsPickerItem, ...]:
        """Keep each type in catalogue order alongside its individual subscriptions."""
        assert self.server_key is not None
        # Discovery is cached, but the model and background deliveries can
        # change the manager's subscriptions while the sheet is open.
        self.state.refresh_subscriptions(self._subscriptions())
        by_name: dict[str, list[EventsPickerItem]] = {}
        for sub in self.state.subscriptions:
            by_name.setdefault(sub.name, []).append(sub)
        rows: list[EventsPickerItem] = []
        for item in self.state.available_by_server[self.server_key]:
            matches = by_name.pop(item.name, [])
            # Keep a way to add another argument set, but don't duplicate
            # the default subscription as a second, apparently inactive row.
            if not any(
                s.is_active and s.subscription and not s.subscription.arguments for s in matches
            ):
                rows.append(item)
            rows.extend(matches)
        for remaining in by_name.values():
            rows.extend(remaining)
        return tuple(rows)

    @property
    def mutation_in_flight(self) -> bool:
        return self._mutation_in_flight

    async def subscribe_item(self, item: EventsPickerItem) -> EventsPickerResult | None:
        if self._mutation_in_flight:
            return None
        self._mutation_in_flight = True
        try:
            return await self._subscribe_item_impl(item)
        finally:
            self._mutation_in_flight = False

    async def _subscribe_item_impl(self, item: EventsPickerItem) -> EventsPickerResult | None:
        try:
            sub = await self.manager.subscribe(
                item.server_name, item.name, {}, wake=True, origin="user"
            )
        except Exception as exc:
            if isinstance(exc, MCPError) and exc.code == INVALID_PARAMS:
                from fast_agent.ui.live.styles import sanitize_display_text

                # Some servers require a choice between individually optional filters.
                # Never guess a filter or retry with a broader subscription.
                reason = sanitize_display_text(exc.message, preserve_newlines=False).strip()
                hint = f"Enter to add arguments · {reason}" if reason else "Enter to add arguments"
                offers = self.state.available_by_server[item.server_name]
                self.state.available_by_server[item.server_name] = tuple(
                    replace(offer, argument_hint=hint) if offer.row_key == item.row_key else offer
                    for offer in offers
                )
                self.state.status_message = ""
                return None
            self.state.status_message = f"Subscribe failed: {exc}"
            return None
        self.state.refresh_subscriptions(self._subscriptions())
        display_server = self.state.display_server_name(sub.server_name)
        message = f"Subscribed to `{sub.name}` on `{display_server}` as `{sub.key}`."
        self.state.status_message = f"Subscribed to {display_server}/{sub.name}"
        return EventsPickerResult(message=message)

    async def toggle_wake_item(self, sub: EventSubscription) -> None:
        if self._mutation_in_flight:
            return
        self._mutation_in_flight = True
        try:
            await self._toggle_wake_impl(sub)
        finally:
            self._mutation_in_flight = False

    async def _toggle_wake_impl(self, sub: EventSubscription) -> None:
        try:
            updated = await self.manager.subscribe(
                sub.server_name,
                sub.name,
                dict(sub.arguments),
                wake=not sub.wake,
                once=sub.once,
                min_poll_ms=sub.min_poll_ms,
                origin="user",
            )
        except Exception as exc:
            self.state.status_message = f"Wake toggle failed: {exc}"
            return
        self.state.refresh_subscriptions(self._subscriptions())
        mode = "wake" if updated.wake else "passive"
        self.state.status_message = f"{updated.key}: {mode}"

    async def unsubscribe_item(self, key: str) -> None:
        if self._mutation_in_flight:
            return
        self._mutation_in_flight = True
        try:
            await self._unsubscribe_impl(key)
        finally:
            self._mutation_in_flight = False

    async def _unsubscribe_impl(self, key: str) -> None:
        try:
            removed = await self.manager.unsubscribe(key)
        except Exception as exc:
            self.state.status_message = f"Unsubscribe failed: {exc}"
            return
        self.state.refresh_subscriptions(self._subscriptions())
        self.state.status_message = (
            f"Removed subscription {key}" if removed else f"Subscription {key} not found"
        )

    def poll_item(self, sub: EventSubscription) -> None:
        ok = self.manager.poll_now(sub.key)
        self.state.status_message = f"Polling {sub.key} now" if ok else f"Cannot poll {sub.key}"
