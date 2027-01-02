"""Per-agent MCP attachments, keyed by registry identity (never display name).

The registry owns definitions and the connection manager owns transports. This
machine alone decides which of them this agent may use. Mutations are serialized
by the aggregator's lifecycle lock; reading a snapshot never does I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum, auto
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from fast_agent.mcp.server_selectors import ServerSelectors

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from fast_agent.config import MCPServerSettings


class ServerPhase(Enum):
    CONFIGURED = auto()  # Includes lazy clients (load_on_start=False).
    CONNECTING = auto()
    ATTACHED = auto()
    FAILED = auto()  # Retained for explicit retry, never implicit discovery.
    DETACHED = auto()
    PROVIDER = auto()  # Managed externally, never a local client.

    @property
    def can_reconnect(self) -> bool:
        return self in (ServerPhase.ATTACHED, ServerPhase.FAILED)


@dataclass(frozen=True, slots=True)
class StartupFailure:
    """Sanitized diagnostics, not the exception graph, settings or a UI model."""

    summary: str
    details: str
    occurred_at: datetime

    @classmethod
    def from_error(cls, error: Exception) -> StartupFailure:
        from fast_agent.mcp.failures import startup_failure_diagnostic

        summary, details = startup_failure_diagnostic(error)
        return cls(summary, details, datetime.now(timezone.utc))


@dataclass(frozen=True, slots=True)
class ServerInfo:
    key: str
    name: str
    label: str
    phase: ServerPhase
    failure: StartupFailure | None


@dataclass(frozen=True, slots=True)
class ServerInventory:
    """One lossless namespace for display, completion, and user-selected actions."""

    servers: tuple[ServerInfo, ...]
    _selectors: ServerSelectors

    @classmethod
    def _from_rows(
        cls, rows: Mapping[str, tuple[str, ServerPhase, StartupFailure | None]]
    ) -> ServerInventory:
        selectors = ServerSelectors({key: name for key, (name, _, _) in rows.items()})
        return cls(
            tuple(
                ServerInfo(key, name, selectors.label(key), phase, failure)
                for key, (name, phase, failure) in rows.items()
            ),
            selectors,
        )

    @classmethod
    def from_names(
        cls, attached: Iterable[str] = (), detached: Iterable[str] = ()
    ) -> ServerInventory:
        """Adapt legacy lists that use server names as keys."""
        phases = dict.fromkeys(attached, ServerPhase.ATTACHED)
        for key in detached:
            phases.setdefault(key, ServerPhase.DETACHED)
        return cls._from_rows({key: (key, phase, None) for key, phase in phases.items()})

    def with_available(self, definitions: Mapping[str, str]) -> ServerInventory:
        """Overlay available definition names without changing connection state."""
        if not definitions:
            return self
        rows = {s.key: (s.name, s.phase, s.failure) for s in self.servers}
        for key, name in definitions.items():
            row = rows.get(key)
            if row is None:
                rows[key] = (name, ServerPhase.DETACHED, None)
            elif row[1] in (ServerPhase.CONFIGURED, ServerPhase.DETACHED):
                _, phase, failure = row
                rows[key] = (name, phase, failure)
        return self._from_rows(rows)

    def resolve(self, target: str, *, selected: bool = False) -> ServerInfo | None:
        """Resolve a selector, or use an exact key when it comes from a selected row."""
        key = self._selectors.resolve_optional(target, selected=selected)
        return next((s for s in self.servers if s.key == key), None)

    def label(self, key: str) -> str:
        return self._selectors.label(key)

    def awaiting_retry(self, target: str) -> bool:
        """Session references may contain a registry key or a historical display name."""
        return any(
            s.failure is not None and target in (s.key, s.name, s.label) for s in self.servers
        )

    def failure(self, key: str) -> StartupFailure | None:
        return next((s.failure for s in self.servers if s.key == key), None)

    @property
    def attached(self) -> tuple[ServerInfo, ...]:
        return tuple(
            s for s in self.servers if s.phase in (ServerPhase.ATTACHED, ServerPhase.PROVIDER)
        )

    @property
    def failed(self) -> tuple[ServerInfo, ...]:
        return tuple(s for s in self.servers if s.phase is ServerPhase.FAILED)

    @property
    def attachable(self) -> tuple[ServerInfo, ...]:
        return tuple(
            s for s in self.servers if s.phase in (ServerPhase.CONFIGURED, ServerPhase.DETACHED)
        )

    @property
    def reconnectable(self) -> tuple[ServerInfo, ...]:
        return tuple(s for s in self.servers if s.phase.can_reconnect)


@runtime_checkable
class _InventoryProvider(Protocol):
    def mcp_server_inventory(self) -> ServerInventory: ...


def server_inventory_for(agent: object) -> ServerInventory | None:
    """Non-MCP agents and standalone command hosts may have no inventory."""
    return agent.mcp_server_inventory() if isinstance(agent, _InventoryProvider) else None


@dataclass(frozen=True, slots=True)
class _Entry:
    phase: ServerPhase
    configured: bool = False  # Part of this agent's original selection on reload.
    config: MCPServerSettings | None = None
    reconnect_override: bool | None = None  # Local policy, not part of the shared definition.
    attachment_id: int | None = None
    failure: StartupFailure | None = None
    previous: _Entry | None = None  # Only CONNECTING can roll back.


class ServerLifecycle:
    """The single writer for attachment state, including in-flight handshakes.

    CONFIGURED / DETACHED / FAILED / ATTACHED -> CONNECTING -> ATTACHED or FAILED.
    Aborting restores the previous selection, never an invalidated connection.
    PROVIDER is outside the local lifecycle. Reset retains the configured selection
    for reload, while ad-hoc entries live only until detach or close.
    """

    def __init__(self, configured: Iterable[str]) -> None:
        self._entries = {key: _Entry(ServerPhase.CONFIGURED, configured=True) for key in configured}
        self._generation = 0

    def keys(self, *phases: ServerPhase) -> tuple[str, ...]:
        return tuple(k for k, s in self._entries.items() if not phases or s.phase in phases)

    @property
    def configured_keys(self) -> tuple[str, ...]:
        return tuple(k for k, s in self._entries.items() if s.configured)

    def phase(self, key: str) -> ServerPhase:
        entry = self._entries.get(key)
        return entry.phase if entry else ServerPhase.DETACHED

    def is_attached(self, key: str) -> bool:
        return self.phase(key) is ServerPhase.ATTACHED

    def config(self, key: str) -> MCPServerSettings | None:
        entry = self._entries.get(key)
        return entry.config if entry else None

    def attachment_id(self, key: str) -> int | None:
        entry = self._entries.get(key)
        return entry.attachment_id if entry else None

    def inventory(
        self, display_name: Callable[[str], str], *, available: Iterable[str] = ()
    ) -> ServerInventory:
        # Include unselected definitions in the namespace for /mcp attach without
        # making them part of this agent's startup selection or mutable state.
        entries = self._entries.copy()
        detached = _Entry(ServerPhase.DETACHED)
        for key in available:
            entries.setdefault(key, detached)
        return ServerInventory._from_rows(
            {key: (display_name(key), entry.phase, entry.failure) for key, entry in entries.items()}
        )

    def deselect(self, key: str) -> None:
        """A session edit replaces a cold definition, never a live connection or startup job."""
        if self.phase(key) not in (ServerPhase.CONFIGURED, ServerPhase.DETACHED):
            raise ValueError("Disconnect the server before changing its target.")
        self._entries.pop(key, None)

    def set_providers(self, keys: Iterable[str]) -> None:
        providers = dict.fromkeys(keys, _Entry(ServerPhase.PROVIDER))
        local = {k: s for k, s in self._entries.items() if s.phase is not ServerPhase.PROVIDER}
        if local.keys() & providers.keys():
            raise ValueError("MCP servers cannot be both client- and provider-managed")
        self._entries = local | providers

    def begin(
        self, key: str, config: MCPServerSettings, *, reconnect_override: bool | None = None
    ) -> MCPServerSettings:
        """Apply the local policy to the latest registry definition, including on retry."""
        previous = self._entries.get(key, _Entry(ServerPhase.DETACHED))
        if previous.phase in (ServerPhase.PROVIDER, ServerPhase.CONNECTING):
            raise ValueError(f"Cannot attach MCP server '{key}' in state {previous.phase.name}")
        if reconnect_override is None:
            reconnect_override = previous.reconnect_override
        if reconnect_override is not None:
            config = config.model_copy(update={"reconnect_on_disconnect": reconnect_override})
        # Reserve the generation before staging request-scoped catalog entries.
        # Old prepared calls become invalid immediately, even if this attempt aborts.
        self._generation += 1
        self._entries[key] = _Entry(
            ServerPhase.CONNECTING,
            previous.configured,
            config=config,
            reconnect_override=reconnect_override,
            attachment_id=self._generation,
            previous=previous,
        )
        return config

    def _connecting(self, key: str) -> _Entry:
        if self.phase(key) is not ServerPhase.CONNECTING:
            raise RuntimeError(f"No attachment in progress for MCP server '{key}'")
        return self._entries[key]

    def previous_phase(self, key: str) -> ServerPhase:
        previous = self._connecting(key).previous
        assert previous is not None
        return previous.phase

    def attach(self, key: str) -> None:
        pending = self._connecting(key)
        self._entries[key] = replace(pending, phase=ServerPhase.ATTACHED, previous=None)

    def fail(self, key: str, failure: StartupFailure) -> None:
        pending = self._connecting(key)
        self._entries[key] = _Entry(
            ServerPhase.FAILED,
            pending.configured,
            reconnect_override=pending.reconnect_override,
            failure=failure,
        )

    def abort(self, key: str, *, cancelled: bool = False) -> None:
        previous = self._connecting(key).previous
        assert previous is not None
        if previous.phase is ServerPhase.ATTACHED and cancelled:
            # The old transport was torn down. Retain a target for explicit retry.
            self.fail(key, StartupFailure.from_error(ConnectionError("Reconnect cancelled.")))
        elif previous.phase in (ServerPhase.ATTACHED, ServerPhase.DETACHED):
            self._discard(key)
        else:
            self._entries[key] = previous

    def detach(self, key: str, *, forget: bool = False) -> None:
        if not self.phase(key).can_reconnect:
            raise ValueError(f"Cannot detach MCP server '{key}' in state {self.phase(key).name}")
        # A CLI runtime definition can be in the initial selection but has no
        # backing configuration to re-read after the user dismisses it.
        self._discard(key, forget=forget)

    def _discard(self, key: str, *, forget: bool = False) -> None:
        if self._entries[key].configured and not forget:
            self._entries[key] = _Entry(ServerPhase.DETACHED, configured=True)
        else:
            del self._entries[key]

    def reset(self, *, for_reload: bool) -> None:
        """Keep the input selection, not an old connection or attachment ID."""
        for key, entry in tuple(self._entries.items()):
            if entry.phase is ServerPhase.PROVIDER:
                continue
            if for_reload and entry.configured and entry.phase is not ServerPhase.FAILED:
                self._entries[key] = _Entry(ServerPhase.CONFIGURED, configured=True)
            elif not for_reload or not entry.configured:
                self._discard(key)
