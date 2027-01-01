"""MCP server, client, authentication, event, and diagnostics configuration models."""

import warnings
from typing import Any, Literal

from mcp_types import Implementation
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from fast_agent.mcp.provider_management import (
    normalize_access_token,
    normalize_client_managed_url_server,
    normalize_connector_id,
    normalize_provider_managed_url_server,
    validate_provider_managed_server_settings,
)
from fast_agent.mcp.server_declaration import (
    DEFAULT_ZERO_TTL_POLICY,
    MCPServerDeclaration,
    ZeroTtlPolicy,
    effective_server_view,
)
from fast_agent.utils.text import strip_casefold, strip_str_to_none
from fast_agent.utils.transports import McpClientTransport

from ._validation import _has_nonblank, _parse_duration_seconds, _reject_bool_integer_field


class MCPServerAuthSettings(BaseModel):
    """Represents authentication configuration for a server.

    Minimal OAuth v2.1 support with sensible defaults.
    """

    # Enable OAuth for SSE/HTTP transports when the auth block is present.
    # If the auth block is omitted entirely, fast-agent starts unauthenticated
    # and escalates to OAuth on a 401 challenge.
    oauth: bool = True
    # Prefer a device code plus approval link where supported. False forces PKCE.
    device_code: bool = True

    # Forward the inbound request bearer token to matching upstream services.
    # "huggingface" applies only to hf.co, huggingface.co, and *.hf.space URLs.
    forward: Literal["huggingface"] | None = None

    # Local callback server configuration
    redirect_port: int = 3030
    redirect_path: str = "/callback"

    # Optional scope override. If set to a list, values are space-joined.
    scope: str | list[str] | None = None

    # Token persistence: use OS keychain via 'keyring' by default; fallback to 'memory'.
    persist: Literal["keyring", "memory"] = "keyring"

    # Client ID Metadata Document (CIMD) URL.
    # When provided and the server advertises client_id_metadata_document_supported=true,
    # this URL will be used as the client_id instead of performing dynamic client registration.
    # Must be a valid HTTPS URL with a non-root pathname (e.g., https://example.com/client.json).
    # See: https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization
    client_metadata_url: str | None = None

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    @field_validator("redirect_port", mode="before")
    @classmethod
    def _reject_bool_redirect_port(cls, value: Any) -> Any:
        return _reject_bool_integer_field(value, field_name="redirect_port")

    @field_validator("client_metadata_url", mode="after")
    @classmethod
    def _validate_client_metadata_url(cls, v: str | None) -> str | None:
        """Validate that client_metadata_url is a valid HTTPS URL with a non-root path."""
        if v is None:
            return None
        from urllib.parse import urlparse

        try:
            parsed = urlparse(v)
            if parsed.scheme != "https":
                raise ValueError("client_metadata_url must use HTTPS scheme")
            if parsed.path in ("", "/"):
                raise ValueError("client_metadata_url must have a non-root pathname")
            return v
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Invalid client_metadata_url: {e}") from e


class MCPSamplingSettings(BaseModel):
    model: str | None = None
    """Model used for sampling requests. Falls back to the agent or configured global model."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class MCPElicitationSettings(BaseModel):
    mode: Literal["forms", "auto-cancel", "none"] = "none"
    """Elicitation mode: 'forms' (default UI), 'auto-cancel', 'none' (no capability)"""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class MCPTimelineSettings(BaseModel):
    """Configuration for MCP activity timeline display."""

    steps: int = 20
    """Number of timeline buckets to render."""

    step_seconds: int = 30
    """Duration of each timeline bucket in seconds."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    @staticmethod
    def _parse_duration(value: str) -> int:
        """Parse simple duration strings like '30s', '2m', '1h' into seconds."""
        return _parse_duration_seconds(value)

    @field_validator("steps", mode="before")
    @classmethod
    def _coerce_steps(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise TypeError("Timeline steps must be an integer.")
        if isinstance(value, str):
            if not value.strip().isdigit():
                raise ValueError("Timeline steps must be a positive integer.")
            value = int(value.strip())
        elif isinstance(value, float):
            value = int(value)
        if not isinstance(value, int):
            raise TypeError("Timeline steps must be an integer.")
        if value <= 0:
            raise ValueError("Timeline steps must be greater than zero.")
        return value


class MCPDefaultsSettings(BaseModel):
    """Defaults applied to omitted MCP server settings."""

    protocol_mode: Literal["auto", "modern", "legacy"] = "auto"
    reconnect_on_disconnect: bool = True
    include_instructions: bool = True
    definition_cache: bool = True
    zero_ttl_policy: ZeroTtlPolicy = DEFAULT_ZERO_TTL_POLICY

    model_config = ConfigDict(extra="forbid")


class MCPClientSettings(BaseModel):
    """MCP client behavior."""

    auto_sampling: bool = True
    task_foreground_timeout_seconds: float = Field(default=30.0, gt=0.0)
    max_consecutive_wakes: int = Field(default=100, ge=0)

    model_config = ConfigDict(extra="forbid")


class MCPDiagnosticsSettings(BaseModel):
    """MCP diagnostics collection and display settings."""

    enabled: bool = True
    timeline: MCPTimelineSettings = Field(default_factory=MCPTimelineSettings)

    model_config = ConfigDict(extra="forbid")


class MCPRootSettings(BaseModel):
    """Represents a root directory configuration for an MCP server."""

    uri: str
    """The URI identifying the root. Must start with file://"""

    name: str | None = None
    """Optional name for the root."""

    server_uri_alias: str | None = None
    """Optional URI alias for presentation to the server"""

    @field_validator("uri", "server_uri_alias")
    @classmethod
    def validate_uri(cls, v: str) -> str:
        """Validate that the URI starts with file:// (required by specification 2024-11-05)"""
        if v and not v.startswith("file://"):
            raise ValueError("Root URI must start with file://")
        return v

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class MCPEventSubscriptionSettings(BaseModel):
    """An MCP Events subscription started when an agent first uses its server."""

    name: str
    """The event type to subscribe to."""

    arguments: dict[str, Any] = Field(default_factory=dict)
    """Subscription arguments, as described by the event type's input schema."""

    wake: bool = False
    """Whether an arrival starts a turn in an idle agent."""

    once: bool = False
    """Whether to end the subscription cleanly after the first event arrives."""

    every: str | int | None = None
    """Optional client-side minimum poll interval (e.g. '30s', '5m', '500ms', or ms int)."""

    delivery: Literal["poll", "push"] | None = None
    """The delivery mode. Left out, push is used when the event type offers it."""

    model_config = ConfigDict(extra="forbid")

    @field_validator("every", mode="before")
    @classmethod
    def _validate_every(cls, value: Any) -> str | int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError(
                "every must be a positive duration string (e.g. '30s', '5m') "
                "or positive integer milliseconds"
            )
        from fast_agent.mcp.events_subscriptions import parse_poll_interval_ms

        parse_poll_interval_ms(value)
        return value

    @property
    def min_poll_ms(self) -> int | None:
        if self.every is None:
            return None
        from fast_agent.mcp.events_subscriptions import parse_poll_interval_ms

        return parse_poll_interval_ms(self.every)


class MCPServerSettings(BaseModel):
    """
    Represents the configuration for an individual server.
    """

    _from_global_home: bool = PrivateAttr(default=False)

    name: str | None = None
    """The name of the server."""

    description: str | None = None
    """The description of the server."""

    management: Literal["client", "provider"] = "client"
    """Whether fast-agent connects locally or delegates MCP execution to the provider."""

    transport: McpClientTransport = "stdio"
    """The transport mechanism."""

    protocol_mode: Literal["auto", "modern", "legacy"] = "auto"
    """MCP protocol selection: negotiate automatically or force a protocol era."""

    skills: bool | Literal["static_only"] = True
    """Whether runtime MCP skills from this server are exposed to agents (True, False, or 'static_only')."""

    command: str | None = None
    """The command to execute the server (e.g. npx)."""

    args: list[str] | None = None
    """The arguments for the server command."""

    read_timeout_seconds: int | None = None
    """The timeout in seconds for the session."""

    ping_interval_seconds: int = 30
    """Interval for MCP ping requests. Set <=0 to disable pinging."""

    max_missed_pings: int = 3
    """Number of consecutive missed ping responses before treating the connection as failed."""

    http_timeout_seconds: int | None = None
    """Overall HTTP timeout (seconds) for StreamableHTTP transport. Defaults to MCP SDK."""

    http_read_timeout_seconds: int | None = None
    """HTTP read timeout (seconds) for StreamableHTTP transport. Defaults to MCP SDK."""

    read_transport_sse_timeout_seconds: int = 300
    """The timeout in seconds for the server connection."""

    url: str | None = None
    """The URL for the server (e.g. for SSE/SHTTP transport)."""

    disallow_private_networks: bool = False
    """Enforce public HTTPS with exact local and private origin exceptions."""

    allowed_private_origins: list[str] | None = None
    """Exact HTTPS origins permitted to resolve to private addresses."""

    preserve_url_path: bool = False
    """Use the endpoint exactly as advertised, without the /mcp shorthand."""

    allowed_local_origins: list[str] | None = None
    """Optional normalized loopback origins (e.g. 'http://127.0.0.1:8080') permitted when disallow_private_networks is True."""

    connector_id: str | None = None
    """OpenAI Responses provider-managed connector identifier."""

    headers: dict[str, str] | None = None
    """Headers dictionary for HTTP connections"""

    access_token: str | None = None
    """Provider-neutral bearer token for local URL servers or provider-managed MCP."""

    auth: MCPServerAuthSettings | None = None
    """The authentication configuration for the server."""

    roots: list[MCPRootSettings] | None = None
    """Root directories this server has access to."""

    env: dict[str, str] | None = None
    """Environment variables to pass to the server process."""

    sampling: MCPSamplingSettings | None = None
    """Sampling settings for this Client/Server pair"""

    elicitation: MCPElicitationSettings | None = None
    """Elicitation settings for this Client/Server pair"""

    cwd: str | None = None
    """Working directory for the executed server command."""

    load_on_start: bool = True
    """Whether to connect to this server automatically when the agent starts."""

    include_instructions: bool = True
    """Whether to include this server's instructions in the system prompt (default: True)."""

    tools: list[str] | None = None
    """Allowed local tool names or glob patterns for client-managed servers. An empty list hides all tools."""

    definition_cache: bool = True
    """Whether to reuse MCP tool listings in memory and persist eligible listings (default: True)."""

    zero_ttl_policy: ZeroTtlPolicy = DEFAULT_ZERO_TTL_POLICY
    """Check zero-TTL tool catalogs once per model step, user turn or connection."""

    reconnect_on_disconnect: bool = True
    """Whether to automatically reconnect when the server session is terminated (e.g., 404).

    When enabled, if a remote StreamableHTTP server returns a 404 indicating the session
    has been terminated (e.g., due to server restart), the client will automatically
    attempt to re-initialize the connection and retry the operation.
    """

    implementation: Implementation | None = None

    events: list[MCPEventSubscriptionSettings] | None = None
    """MCP Events subscriptions to start when an agent first uses this server."""

    defer_loading: bool = False
    """Provider-managed OpenAI Responses hint to defer remote tool loading."""

    @field_validator(
        "read_timeout_seconds",
        "ping_interval_seconds",
        "http_timeout_seconds",
        "http_read_timeout_seconds",
        "read_transport_sse_timeout_seconds",
        mode="before",
    )
    @classmethod
    def _reject_bool_timeout_value(cls, value: Any) -> Any:
        return _reject_bool_integer_field(value, field_name="MCP timeout fields")

    @field_validator("max_missed_pings", mode="before")
    @classmethod
    def _coerce_max_missed_pings(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise TypeError("max_missed_pings must be an integer.")
        if isinstance(value, str):
            value = int(value.strip())
        value = int(value)
        if value <= 0:
            raise ValueError("max_missed_pings must be greater than zero.")
        return value

    @field_validator("access_token", mode="before")
    @classmethod
    def _normalize_access_token(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError("access_token must be a string")
        return normalize_access_token(value)

    @field_validator("connector_id", mode="before")
    @classmethod
    def _normalize_connector_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError("connector_id must be a string")
        return normalize_connector_id(value)

    @model_validator(mode="before")
    @classmethod
    def validate_transport_inference(cls, values: Any) -> Any:
        """Automatically infer transport type based on url/command presence."""
        if not isinstance(values, dict) or "transport" in values:
            return values

        url = values.get("url")
        command = values.get("command")
        has_url = _has_nonblank(url)
        has_command = _has_nonblank(command)

        if has_url:
            if has_command:
                warnings.warn(
                    f"MCP Server config has both 'url' ({url}) and 'command' ({command}) specified. "
                    "Preferring HTTP transport and ignoring command.",
                    UserWarning,
                    stacklevel=4,
                )
                values["command"] = None
            values["transport"] = "http"
        elif has_command:
            values["transport"] = "stdio"

        return values

    @model_validator(mode="after")
    def _normalize_management_specific_settings(self) -> "MCPServerSettings":
        if self.management == "provider":
            if self.tools is not None:
                raise ValueError("tools filtering requires a client-managed MCP server")
            validation = validate_provider_managed_server_settings(self)
            if not validation.has_exactly_one_source():
                raise ValueError(
                    "Provider-managed MCP servers require exactly one of url or connector_id"
                )

            if validation.invalid_fields:
                invalid_list = ", ".join(validation.invalid_fields)
                raise ValueError(
                    f"Provider-managed MCP servers have unsupported settings: {invalid_list}"
                )
            if validation.missing_connector_access_token:
                raise ValueError("Provider-managed connectors require access_token")
            if validation.has_url:
                provider_url = self.url
                if provider_url is None:
                    raise ValueError("Provider-managed URL servers require url")
                self.url = normalize_provider_managed_url_server(
                    transport=self.transport,
                    url=provider_url,
                )
            return self

        if self.connector_id is not None:
            raise ValueError("connector_id is only supported for provider-managed MCP servers")

        if self.protocol_mode == "modern" and self.transport == "sse":
            raise ValueError("protocol_mode='modern' is not supported with legacy SSE transport")

        if self.access_token is not None and not self.url:
            raise ValueError("access_token requires a URL-based MCP server")

        if self.url:
            normalized_server = normalize_client_managed_url_server(
                transport=self.transport,
                url=self.url,
                headers=self.headers,
                access_token=self.access_token,
                preserve_url_path=self.preserve_url_path,
                forward_huggingface=(self.auth is not None and self.auth.forward == "huggingface"),
            )
            self.url = normalized_server.url
            self.headers = normalized_server.headers
        return self


class MCPSettings(BaseModel):
    """Configuration for all MCP servers."""

    defaults: MCPDefaultsSettings = Field(default_factory=MCPDefaultsSettings)
    client: MCPClientSettings = Field(default_factory=MCPClientSettings)
    diagnostics: MCPDiagnosticsSettings = Field(default_factory=MCPDiagnosticsSettings)
    servers: dict[str, MCPServerSettings] = Field(default_factory=dict)
    server_declarations: dict[str, MCPServerDeclaration] = Field(
        default_factory=dict,
        exclude=True,
        repr=False,
    )
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    @staticmethod
    def _serialize_resolved_target_settings(
        settings: MCPServerSettings,
    ) -> dict[str, Any]:
        """Serialize shorthand target settings back to an idempotent raw payload."""
        payload = settings.model_dump(mode="python")

        # resolve_target_entry() already normalizes access_token into Authorization
        # for client-managed URL servers. Strip that synthesized header here so the
        # final MCPServerSettings validation only applies the normalization once.
        if settings.management != "provider" and settings.access_token is not None:
            headers = payload.get("headers")
            if isinstance(headers, dict):
                expected_authorization = f"Bearer {settings.access_token}"
                filtered_headers = {
                    key: value
                    for key, value in headers.items()
                    if not (
                        isinstance(key, str)
                        and strip_casefold(key) == "authorization"
                        and value == expected_authorization
                    )
                }
                payload["headers"] = filtered_headers or None

        return payload

    @classmethod
    def _normalize_server_map_entries(
        cls,
        raw_servers: Any,
        *,
        warn_nested_names: bool = True,
    ) -> tuple[dict[Any, Any] | None, dict[str, MCPServerDeclaration]]:
        if raw_servers is None:
            return {}, {}
        if not isinstance(raw_servers, dict):
            return None, {}

        normalized_servers: dict[Any, Any] = {}
        declarations: dict[str, MCPServerDeclaration] = {}
        for server_key, raw_entry in raw_servers.items():
            if not isinstance(raw_entry, dict):
                normalized_servers[server_key] = raw_entry
                continue

            source_name = str(server_key)
            declaration = MCPServerDeclaration.from_source(
                name=source_name,
                source=raw_entry,
                source_path=f"mcp.servers.{source_name}",
            )
            declarations[source_name] = declaration
            if "name" in raw_entry and warn_nested_names:
                warnings.warn(
                    f"`mcp.servers.{source_name}.name` is deprecated; the map key is the "
                    "canonical server name.",
                    DeprecationWarning,
                    stacklevel=4,
                )

            if "target" not in raw_entry:
                normalized_entry = dict(raw_entry)
                normalized_entry.pop("name", None)
                normalized_servers[server_key] = normalized_entry
                continue

            source_path = f"mcp.servers.{source_name}.target"
            target_value = strip_str_to_none(raw_entry.get("target"))
            if target_value is None:
                raise ValueError(f"`{source_path}` must be a non-empty string")

            settings = declaration.materialize(
                source_path=f"mcp.servers.{source_name}",
            )
            payload = cls._serialize_resolved_target_settings(settings)
            payload.pop("name", None)
            for field in (
                "protocol_mode",
                "reconnect_on_disconnect",
                "include_instructions",
                "definition_cache",
                "zero_ttl_policy",
            ):
                if field not in raw_entry:
                    payload.pop(field, None)
            normalized_servers[server_key] = payload

        return normalized_servers, declarations

    @model_validator(mode="before")
    @classmethod
    def _normalize_server_targets(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values

        if "targets" in values:
            raise ValueError(
                "`mcp.targets` is no longer supported. Run `fast-agent config migrate-mcp` "
                "to migrate it to `mcp.servers`."
            )

        raw_servers = values.get("servers")
        existing_declarations = values.get("server_declarations")
        normalized_servers, declarations = cls._normalize_server_map_entries(
            raw_servers,
            warn_nested_names=not isinstance(existing_declarations, dict),
        )

        if normalized_servers is None:
            return values

        normalized_values = dict(values)
        normalized_values["servers"] = normalized_servers
        normalized_values["server_declarations"] = (
            existing_declarations
            if isinstance(existing_declarations, dict)
            and all(
                isinstance(item, MCPServerDeclaration) for item in existing_declarations.values()
            )
            else declarations
        )
        return normalized_values

    @model_validator(mode="after")
    def _materialize_server_defaults_and_names(self) -> "MCPSettings":
        defaults = self.defaults.model_dump()
        canonical_servers: dict[str, MCPServerSettings] = {}
        for server_name, server in self.servers.items():
            if server.name is not None and server.name != server_name:
                raise ValueError(
                    f"`mcp.servers.{server_name}.name` must match its map key "
                    f"'{server_name}', got {server.name!r}"
                )

            updates: dict[str, Any] = {"name": server_name}
            updates.update(
                {
                    field: value
                    for field, value in defaults.items()
                    if field not in server.model_fields_set
                }
            )
            canonical_servers[server_name] = server.model_copy(update=updates)

        self.servers = canonical_servers
        return self

    def source_server_view(self, *, redact: bool = True) -> dict[str, dict[str, Any]]:
        return {
            name: declaration.source_view(redact=redact)
            for name, declaration in self.server_declarations.items()
        }

    def source_view(self, *, redact: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {"servers": self.source_server_view(redact=redact)}
        for field in ("defaults", "client", "diagnostics"):
            value = getattr(self, field)
            source = value.model_dump(mode="python", exclude_unset=True)
            if source:
                payload[field] = source
        return payload

    def effective_server_view(self, *, redact: bool = True) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        default_fields = self.defaults.model_fields_set
        for name, settings in self.servers.items():
            payload = effective_server_view(settings, redact=redact)
            declaration = self.server_declarations.get(name)
            source_fields = declaration.model_fields_set if declaration is not None else set()
            from_target = declaration is not None and declaration.target is not None
            payload["_provenance"] = {
                field: (
                    "map_key"
                    if field == "name"
                    else "declaration"
                    if field in source_fields
                    else "target"
                    if from_target and field in {"transport", "url", "command", "args"}
                    else "mcp.defaults"
                    if field in default_fields
                    else "model_default"
                )
                for field in payload
            }
            result[name] = payload
        return result


def _migrate_legacy_mcp_settings_values(values: Any) -> Any:
    if not isinstance(values, dict):
        return values

    normalized = dict(values)
    raw_mcp = normalized.get("mcp")
    if isinstance(raw_mcp, MCPSettings):
        mcp: dict[str, Any] = raw_mcp.model_dump(mode="python")
        mcp["server_declarations"] = raw_mcp.server_declarations
    elif isinstance(raw_mcp, dict):
        mcp = dict(raw_mcp)
    else:
        mcp = {}

    migrations = (
        ("auto_sampling", "client", "auto_sampling"),
        ("mcp_timeline", "diagnostics", "timeline"),
    )
    for legacy_key, section_name, canonical_key in migrations:
        if legacy_key not in normalized:
            continue

        raw_section = mcp.get(section_name)
        if isinstance(raw_mcp, MCPSettings):
            section_model = raw_mcp.client if section_name == "client" else raw_mcp.diagnostics
            section = section_model.model_dump(mode="python")
            canonical_present = (
                section_name in raw_mcp.model_fields_set
                and canonical_key in section_model.model_fields_set
            )
        elif isinstance(raw_section, BaseModel):
            section = raw_section.model_dump(mode="python")
            canonical_present = canonical_key in raw_section.model_fields_set
        elif isinstance(raw_section, dict):
            section = dict(raw_section)
            canonical_present = canonical_key in raw_section
        else:
            section = {}
            canonical_present = False

        canonical_path = f"mcp.{section_name}.{canonical_key}"
        if canonical_present:
            raise ValueError(
                f"`{legacy_key}` and `{canonical_path}` cannot both be set; remove `{legacy_key}`."
            )

        warnings.warn(
            f"`{legacy_key}` is deprecated; use `{canonical_path}` instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        section[canonical_key] = normalized.pop(legacy_key)
        mcp[section_name] = section

    if mcp or raw_mcp is not None:
        normalized["mcp"] = mcp
    return normalized
