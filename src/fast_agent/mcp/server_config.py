"""Agent-local MCP definitions and the metadata shared with interactive controls."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit
from weakref import ref

from fast_agent.mcp.connect_targets import display_mcp_endpoint
from fast_agent.mcp.server_entry import (
    McpServerDraft,
    clean_description,
    runtime_target,
    validate_description,
    validate_server_key,
)
from fast_agent.mcp.server_persistence import FileScope, save_paths, write_shortcut
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.utils.commandline import join_commandline

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.config import MCPServerSettings
    from fast_agent.mcp.mcp_aggregator import MCPAggregator
    from fast_agent.mcp.mcp_connection_manager import ServerConnection
    from fast_agent.mcp.server_lifecycle import ServerInfo


@dataclass(frozen=True, slots=True)
class McpServerConfig:
    """Safe to serialize. Never include connection parameters, credentials or failures."""

    key: str
    name: str
    label: str
    state: str
    source: str | None = None
    description: str | None = None
    description_overridden: bool = False
    transport: str | None = None
    protocol_mode: str | None = None
    load_on_start: bool | None = None
    auto_connect: bool = False
    include_instructions: bool | None = None
    definition_cache: bool | None = None
    tools: tuple[str, ...] | None = None
    launcher: str | None = None
    target_editable: bool = False
    revision: int = 0


@dataclass(frozen=True, slots=True)
class McpConnectionDisplay:
    """Local terminal details only. Deliberately not part of /mcp config."""

    endpoint: str | None = None
    auth_mode: str | None = None
    oauth_succeeded: bool = False
    oauth_previous: bool = False
    oauth_storage: Literal["keyring", "memory"] | None = None

    @property
    def host(self) -> str:
        return urlsplit(self.endpoint).netloc if self.endpoint else ""


def display_auth_mode(config: MCPServerSettings, connection: ServerConnection | None = None) -> str:
    """Describe local policy without checking credentials or contacting a server."""
    from fast_agent.mcp.client_gateway import resolve_effective_mcp_auth_mode

    mode = resolve_effective_mcp_auth_mode(
        config, trigger_oauth=connection.trigger_oauth if connection else None
    )
    if mode == "bearer" and not config.access_token:
        return "header"
    if config.headers and mode in ("auto", "none"):
        return "headers_auto" if mode == "auto" else "headers"
    return mode


class McpConfig:
    """Session edits shadow shared entries. Only a confirmed file save publishes one."""

    def __init__(self, aggregator: MCPAggregator) -> None:
        self._aggregator = aggregator
        # The editor owns one registration independent of the lifetime of an attachment.
        # Use a private registry so the target and its capabilities never leak to siblings.
        self._session = ServerRegistry()
        self._hidden: dict[str, ref[MCPServerSettings]] = {}
        self._past_oauth: dict[str, ref[MCPServerSettings]] = {}
        self._descriptions: dict[str, tuple[ref[MCPServerSettings], str]] = {}
        self._versions: dict[str, tuple[ref[MCPServerSettings], int]] = {}

    @property
    def _shared(self) -> ServerRegistry | None:
        context = self._aggregator.context
        return context.server_registry if context else None

    def registry_for(self, key: str) -> ServerRegistry | None:
        return self._session if key in self._session.registry else self._shared

    def session_keys(self) -> tuple[str, ...]:
        return tuple(self._session.registry)

    def session_attachment_names(self) -> set[str]:
        """Names that must not be resumed against a different (file-backed) definition."""
        names: set[str] = set()
        for key in self._aggregator.attached_server_keys:
            if key in self._session.registry:
                names.update((key, self._aggregator.server_display_name(key)))
        return names

    def configured_transport(self, key: str) -> str | None:
        """Match an exact /connect shortcut without handing the caller its credentials."""
        if self.is_hidden(key):
            raise ValueError("Server hidden for this agent. Restore it in F5 → MCP Config first.")
        registry = self.registry_for(key)
        if registry and (
            registry is self._session or registry.get_server_origin(key) in ("card", "central")
        ):
            return registry.registry[key].transport
        return None

    def configured_auth_mode(self, key: str) -> str | None:
        """Limit /connect suggestions to options that apply to this exact shortcut."""
        if self.is_hidden(key) or not self.configured_transport(key):
            return None
        definition = self._definition(key)
        assert definition is not None
        return display_auth_mode(definition)

    def is_hidden(self, key: str) -> bool:
        hidden = self._hidden.get(key)
        if hidden is None:
            return False
        current = self._shared
        return current is not None and key in current.registry and hidden() is current.registry[key]

    @property
    def last_hidden(self) -> str | None:
        return next((key for key in reversed(self._hidden) if self.is_hidden(key)), None)

    def _resolve(self, target: str | McpServerConfig) -> ServerInfo:
        # A selected row is an exact key, not a possibly ambiguous display alias.
        inventory = self._aggregator.mcp_server_inventory()
        if isinstance(target, McpServerConfig):
            server = inventory.resolve(target.key, selected=True)
            if server is None or self._view(server) != target:
                raise ValueError("Server changed. Reopen the harness.")
            return server
        server = inventory.resolve(target)
        if server is None:
            raise ValueError("Unknown MCP server. Use /mcp list to see available servers.")
        return server

    def _definition(self, key: str) -> MCPServerSettings | None:
        registry = self.registry_for(key)
        if registry and key in registry.registry:
            return registry.registry[key]
        return self._aggregator._server_config(key)

    def _live_connection(self, key: str, config: MCPServerSettings) -> ServerConnection | None:
        manager = self._aggregator._persistent_connection_manager
        connection = manager.running_servers.get(key) if manager else None
        if connection and connection.server_config.url == config.url and connection.is_healthy():
            return connection
        return None

    def record_disconnect(self, key: str) -> None:
        """Remember a successful OAuth connection only for this exact definition."""
        self._past_oauth.pop(key, None)
        config = self._definition(key)
        if config and config.url:
            connection = self._live_connection(key, config)
            if connection and connection.oauth_succeeded:
                self._past_oauth[key] = ref(config)

    def connection_display(self, server: McpServerConfig) -> McpConnectionDisplay:
        """No network, credential-store access or inference from OAuth policy alone."""
        config = self._definition(server.key)
        if not config or not config.url:
            return McpConnectionDisplay()
        endpoint = display_mcp_endpoint(config.url)
        previous = self._past_oauth.get(server.key)
        connection = (
            self._live_connection(server.key, config) if server.state == "attached" else None
        )
        mode = display_auth_mode(config, connection)
        storage = None
        if mode in ("auto", "headers_auto", "oauth"):
            storage = config.auth.persist if config.auth else "keyring"
        return McpConnectionDisplay(
            endpoint=endpoint,
            auth_mode=mode,
            oauth_succeeded=bool(connection and connection.oauth_succeeded),
            oauth_previous=bool(server.state == "detached" and previous and previous() is config),
            oauth_storage=storage,
        )

    async def check_saved_login(
        self, server: McpServerConfig
    ) -> Literal["saved", "missing", "unavailable"]:
        """Explicit terminal action only: an OS keyring read can prompt the user."""
        from fast_agent.mcp.oauth_client import (
            compute_server_identity_candidates,
            keyring_token_status,
        )

        self._resolve(server)
        if self.connection_display(server).oauth_storage != "keyring":
            return "unavailable"
        config = self._definition(server.key)
        assert config is not None
        identities = compute_server_identity_candidates(config)
        return await asyncio.to_thread(keyring_token_status, identities)

    def description_override(self, key: str, definition: MCPServerSettings) -> str | None:
        edit = self._descriptions.get(key)
        return edit[1] if edit and edit[0]() is definition else None

    def _revision(self, key: str, definition: MCPServerSettings) -> int:
        # Replacing the endpoint can leave every public field identical. Never retain
        # credentials or expose the endpoint merely to detect a stale editor.
        previous = self._versions.get(key)
        if previous is None or previous[0]() is not definition:
            self._versions[key] = (ref(definition), previous[1] + 1 if previous else 1)
        return self._versions[key][1]

    def _view(self, server: ServerInfo) -> McpServerConfig:
        key = server.key
        state = server.phase.name.lower()
        config = self._definition(key)
        if config is None:
            return McpServerConfig(key, server.name, server.label, state)
        registry = self.registry_for(key)
        origin = registry.get_server_origin(key) if registry else None
        if registry is self._session:
            source = "session"
        else:
            source = "global" if config._from_global_home else origin or "runtime"
        override = self.description_override(key, config)
        return McpServerConfig(
            key=key,
            name=server.name,
            label=server.label,
            state=state,
            source=source,
            description=override or clean_description(config.description) or None,
            description_overridden=override is not None,
            transport=config.transport,
            protocol_mode=config.protocol_mode,
            load_on_start=config.load_on_start,
            auto_connect=config.auto_connect and config.load_on_start,
            include_instructions=config.include_instructions,
            definition_cache=config.definition_cache,
            tools=tuple(config.tools) if config.tools is not None else None,
            launcher=config.command if config.command in ("npx", "uvx") else None,
            target_editable=(
                state in ("detached", "configured")
                and source != "runtime"
                and config.management == "client"
            ),
            revision=self._revision(key, config),
        )

    def servers(self) -> tuple[McpServerConfig, ...]:
        return tuple(self._view(s) for s in self._aggregator.mcp_server_inventory().servers)

    def get(self, target: str) -> McpServerConfig:
        return self._view(self._resolve(target))

    def set_description(self, target: str | McpServerConfig, description: str) -> McpServerConfig:
        """Override only the description for this agent. Blank restores the definition."""
        server = self._resolve(target)
        config = self._definition(server.key)
        if config is None:
            raise ValueError("No MCP server definition is available.")
        text = validate_description(description)
        if not text or text == clean_description(config.description):
            self._descriptions.pop(server.key, None)
        else:
            self._descriptions[server.key] = (ref(config), text)
        return self._view(server)

    def _editable(self, target: McpServerConfig) -> MCPServerSettings:
        self._resolve(target)
        if not target.target_editable:
            raise ValueError("Only detached client definitions can be edited. Use /mcp disconnect.")
        config = self._definition(target.key)
        assert config is not None
        return config

    def draft(self, target: McpServerConfig) -> McpServerDraft:
        """A trusted editor may see session input and safe ad-hoc targets, never file secrets."""
        self._resolve(target)
        config = self._definition(target.key)
        if config is None:
            raise ValueError("No MCP server definition is available.")
        value = ""
        if target.source == "session":
            value = config.url or join_commandline(config.args or [], syntax="posix")
        elif target.source == "runtime":
            value = runtime_target(config)
        kind = "npx" if target.launcher == "npx" else "uvx" if target.launcher == "uvx" else "http"
        return McpServerDraft(
            target.key,
            kind,
            value,
            target.description or "",
            from_card=config.transport == "http" and config.disallow_private_networks,
            binding=config._env_binding if value else None,
        )

    def destinations(self, server: McpServerConfig | None) -> dict[FileScope, Path]:
        """Never implicitly copy a project or card definition into the global layer."""
        context = self._aggregator.context
        if not context or not context.config or not self._shared:
            return {}
        paths = save_paths(context.config)
        if server is None:
            return paths
        config = self._definition(server.key)
        if not config or config.management != "client" or server.source == "card":
            return {}
        if server.source == "runtime" and not runtime_target(config):
            return {}
        if server.source == "session" and server.key in self._shared.registry:
            return {}  # This is an override, not the underlying file entry.
        if server.source in ("central", "global"):
            # A programmatically registered server may have no project file entry to edit.
            mcp = context.config.mcp
            if server.source == "central" and (not mcp or server.key not in mcp.servers):
                return {}
            scope: FileScope = (
                "global" if server.source == "global" or "project" not in paths else "project"
            )
            return {scope: paths[scope]} if scope in paths else {}
        return paths

    def _check_new_key(self, key: str) -> None:
        validate_server_key(key)
        registry = self._shared
        inventory = self._aggregator.mcp_server_inventory()
        if (
            registry and registry.get_server_origin(key) in ("card", "central")
        ) or inventory.resolve(key) is not None:
            raise ValueError("Server name already in use. Choose another name.")

    def persist(
        self,
        draft: McpServerDraft,
        *,
        scope: FileScope,
        path: Path,
        auto_connect: bool,
        replacing: McpServerConfig | None = None,
    ) -> McpServerConfig:
        """Publish only after the approved file has been updated. Never start a transport."""
        self._aggregator.check_server_edit()
        key = draft.key
        if replacing is None:
            self._check_new_key(key)
        elif key != replacing.key:
            raise ValueError("An edit cannot rename the server.")
        if self.destinations(replacing).get(scope) != path:
            raise ValueError(
                "Configuration destination changed or is unavailable. Reopen the editor."
            )

        shared = self._shared
        assert shared is not None
        if (replacing is None and key in shared.registry) or (
            shared.get_server_origin(key) == "runtime" and len(shared.get_runtime_owners(key)) > 1
        ):
            raise ValueError("Another agent is using this server name.")
        current = None
        connection = None
        changed = False
        if replacing:
            original = self.draft(replacing)
            changed = (draft.kind, draft.target, draft.from_card) != (
                original.kind,
                original.target,
                original.from_card,
            )
            if changed and not replacing.target_editable:
                raise ValueError("Disconnect the server before changing its target.")
            if replacing.source in ("central", "global"):
                current = shared.registry[key]
            changed = changed or draft.binding != original.binding
        if current is None or changed:
            options: dict[str, object] = {}
            if replacing and replacing.protocol_mode:
                options["protocol_mode"] = replacing.protocol_mode
            connection = draft.build(name=key, defaults=options)

        settings = self._aggregator.context.config
        assert settings is not None
        mcp = settings.mcp
        defaults = mcp.defaults.model_dump(exclude_unset=True) if mcp and scope == "project" else {}
        saved = write_shortcut(
            path,
            key,
            current=current,
            connection=connection,
            binding=draft.binding,
            description=draft.description,
            auto_connect=auto_connect,
            defaults=defaults,
        )
        config = saved.servers[key]
        if current is not None and connection is None:
            # Keep secrets and settings resolved at load time, never re-serialize them.
            config = current.model_copy(
                update={
                    "description": config.description,
                    "auto_connect": config.auto_connect,
                    "load_on_start": config.load_on_start,
                }
            )
        if scope == "global":
            config._from_global_home = True
            config.load_on_start = auto_connect
        if mcp is not None:
            mcp.servers[key] = config
            mcp.server_declarations[key] = saved.server_declarations[key]
        self._publish(key, shared, config, changed=changed)
        return self._by_key(key)

    def _publish(
        self, key: str, shared: ServerRegistry, config: MCPServerSettings, *, changed: bool
    ) -> None:
        active = self.registry_for(key)
        assert active is not None
        capabilities = active.get_server_capabilities(key)
        if active is self._session:
            # The connection lifecycle still holds the original effective config.
            # Move its ownership, not the transport, to the now-shared definition.
            for owner in active.get_attachment_owners(key):
                active.release_attachment(key, owner=owner)
                shared.register_attachment(key, owner=owner)
            for owner in active.get_runtime_owners(key):
                active.remove_runtime(key, owner=owner)
        shared.register_central(key, config)
        if capabilities is not None and not changed:
            shared.set_server_capabilities(key, capabilities)
        self._descriptions.pop(key, None)

    def save(
        self, draft: McpServerDraft, *, replacing: McpServerConfig | None = None
    ) -> McpServerConfig:
        """Stage a new target for explicit attach. Never copy auth, env, roots or arguments."""
        key = draft.key
        defaults: dict[str, object] = {}
        if replacing is None:
            self._check_new_key(key)
            context = self._aggregator.context
            if context and context.config and context.config.mcp:
                policy = context.config.mcp.defaults
                defaults.update(
                    definition_cache=policy.definition_cache, zero_ttl_policy=policy.zero_ttl_policy
                )
            name = key
        else:
            if key != replacing.key:
                raise ValueError("A target edit cannot rename the server.")
            previous = self._editable(replacing)
            name = replacing.name
            defaults.update(
                definition_cache=previous.definition_cache,
                zero_ttl_policy=previous.zero_ttl_policy,
                include_instructions=previous.include_instructions,
                tools=previous.tools,
                skills=previous.skills,
            )
        config = draft.build(name=name, defaults=defaults)
        config._env_binding = draft.binding
        self._aggregator.prepare_server_edit(key)
        if key in self._session.registry:
            self._session.remove_runtime(key)
        self._session.register_runtime(key, config)
        self._descriptions.pop(key, None)
        return self._by_key(key)

    def remove(self, target: McpServerConfig) -> None:
        """Delete a local definition (revealing any original), or hide a shared one."""
        config = self._editable(target)
        key = target.key
        self._aggregator.prepare_server_edit(key)
        if key in self._session.registry:
            self._session.remove_runtime(key)
            self._descriptions.pop(key, None)
        else:
            self._hidden[key] = ref(config)

    def restore_hidden(self) -> McpServerConfig:
        key = self.last_hidden
        if key is None:
            raise ValueError("There are no hidden servers to restore.")
        self._aggregator.prepare_server_edit(key)
        del self._hidden[key]
        return self._by_key(key)

    def _by_key(self, key: str) -> McpServerConfig:
        server = self._aggregator.mcp_server_inventory().resolve(key, selected=True)
        assert server is not None
        return self._view(server)
