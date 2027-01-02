"""
AgentACPServer - Exposes FastAgent agents via the Agent Client Protocol (ACP).

This implementation allows fast-agent to act as an ACP agent, enabling editors
and other clients to interact with fast-agent agents over stdio using the ACP protocol.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager, nullcontext
from importlib.metadata import version as get_version
from pathlib import Path
from typing import Any, Never, cast
from uuid import uuid4

from acp import (
    PROTOCOL_VERSION,
    InitializeResponse,
    NewSessionResponse,
    PromptResponse,
    SetSessionModeResponse,
    run_agent,
)
from acp import (
    Agent as ACPAgent,
)
from acp import (
    Client as ACPClient,
)
from acp.connection import StreamDirection, StreamEvent
from acp.exceptions import RequestError
from acp.schema import (
    AcpMcpServer,
    AgentAuthCapabilities,
    AgentCapabilities,
    AuthMethodAgent,
    AuthStatusCapabilities,
    AuthStatusResponse,
    AvailableCommandsUpdate,
    HttpMcpServer,
    Implementation,
    InitialSessionConfigOption1,
    InitialSessionConfigOption2,
    ListSessionsResponse,
    LoadSessionResponse,
    McpCapabilities,
    McpServerStdio,
    PromptCapabilities,
    ResumeSessionResponse,
    SessionCapabilities,
    SessionListCapabilities,
    SessionResumeCapabilities,
    SseMcpServer,
    SystemPrompt,
    TerminalAuthMethod,
)
from acp.schema import (
    ClientCapabilities as ACPClientCapabilities,
)
from acp.schema import (
    FileSystemCapabilities as ACPFileSystemCapabilities,
)

from fast_agent.acp.acp_context import ClientCapabilities as FAClientCapabilities
from fast_agent.acp.acp_context import ClientInfo
from fast_agent.acp.server.live_session_registry import ACPLiveSessionRegistry
from fast_agent.acp.server.models import ACPSessionState, SessionStateInitialization
from fast_agent.acp.server.prompt_flow import ACPPromptFlow, PromptFlowHost
from fast_agent.acp.server.provider_auth import (
    RECONNECT,
    agent_llm,
    auth_required,
    credential_instructions,
    local_status,
    provider_for,
    uses_codex_oauth,
)
from fast_agent.acp.server.session_runtime import ACPServerSessionRuntime, SessionRuntimeHost
from fast_agent.acp.server.session_store import ACPServerSessionStore, SessionStoreHost
from fast_agent.acp.server.slash_runtime import ACPServerSlashRuntime, SlashRuntimeHost
from fast_agent.acp.server.unsupported_methods import UnsupportedACPMethods
from fast_agent.acp.session_address import storage_id, uses_journal, wire_id
from fast_agent.acp.terminal_auth import (
    ACP_LOGIN_OPTION,
    CODEX_TERMINAL_AUTH_ID,
    is_acp_wrapper_launch,
)
from fast_agent.acp.types import ACPContentBlock
from fast_agent.agents.tool_runner import ToolRunnerHooks
from fast_agent.config import get_settings
from fast_agent.constants import DEFAULT_HOME_DIR
from fast_agent.core.agent_app import AgentCardLoadResult
from fast_agent.core.agent_instance_factory import CallableAgentInstanceFactory
from fast_agent.core.default_agent import agent_is_default, resolve_default_agent_name
from fast_agent.core.fastagent import AgentInstance
from fast_agent.core.logging.logger import get_logger
from fast_agent.interfaces import AgentProtocol
from fast_agent.mcp.types import McpAgentProtocol
from fast_agent.paths import resolve_home_paths
from fast_agent.session.format import session_root, session_version
from fast_agent.session.session_manager import SessionManager
from fast_agent.types import RequestParams
from fast_agent.ui.interactive_diagnostics import write_interactive_trace

logger = get_logger(__name__)


class AgentACPServer(UnsupportedACPMethods, ACPAgent):
    """
    Exposes FastAgent agents as an ACP agent through stdio.

    This server:
    - Handles ACP connection initialization and capability negotiation
    - Manages sessions (maps sessionId to AgentInstance)
    - Routes prompts to the appropriate fast-agent agent
    - Returns responses in ACP format
    """

    def __init__(
        self,
        bootstrap_instance: AgentInstance,
        create_instance: Callable[[], Awaitable[AgentInstance]],
        dispose_instance: Callable[[AgentInstance], Awaitable[None]],
        server_name: str = "fast-agent-acp",
        server_version: str | None = None,
        skills_directory_override: Sequence[str | Path] | str | Path | None = None,
        permissions_enabled: bool = True,
        use_client_tools: bool = False,
        load_card_callback: Callable[[str, str | None], Awaitable[AgentCardLoadResult]]
        | None = None,
        attach_agent_tools_callback: Callable[[str, Sequence[str]], Awaitable[list[str]]]
        | None = None,
        detach_agent_tools_callback: Callable[[str, Sequence[str]], Awaitable[list[str]]]
        | None = None,
        dump_agent_card_callback: Callable[[str], Awaitable[str]] | None = None,
        reload_callback: Callable[[], Awaitable[bool]] | None = None,
        registry_version_callback: Callable[[], int] | None = None,
    ) -> None:
        """
        Initialize the ACP server.

        Args:
            bootstrap_instance: Initial agent instance used for capabilities and cleanup
            create_instance: Factory function to create new agent instances
            dispose_instance: Function to dispose of agent instances
            server_name: Name of the server for capability advertisement
            server_version: Version of the server (defaults to fast-agent version)
            skills_directory_override: Optional skills directory override (relative to session cwd)
            permissions_enabled: Whether to request tool permissions from client (default: True)
            use_client_tools: Opt in to delegating shell/filesystem tools to client-advertised ACP capabilities (default: False)
            load_card_callback: Optional callback to load AgentCards at runtime
            attach_agent_tools_callback: Optional callback to attach agent tools at runtime
            detach_agent_tools_callback: Optional callback to detach agent tools at runtime
            dump_agent_card_callback: Optional callback to dump AgentCards at runtime
            reload_callback: Optional callback to reload AgentCards
            registry_version_callback: Optional callback returning the current AgentCard registry version
        """
        super().__init__()

        self._bootstrap_instance = bootstrap_instance
        self._instance_factory = CallableAgentInstanceFactory(
            create=create_instance,
            dispose=dispose_instance,
        )
        self._load_card_callback = load_card_callback
        self._attach_agent_tools_callback = attach_agent_tools_callback
        self._detach_agent_tools_callback = detach_agent_tools_callback
        self._dump_agent_card_callback = dump_agent_card_callback
        self._reload_callback = reload_callback
        self._registry_version_callback = registry_version_callback
        self.server_name = server_name
        self._skills_directory_override = skills_directory_override
        self._permissions_enabled = permissions_enabled
        self._use_client_tools = use_client_tools
        # Use provided version or get fast-agent version
        if server_version is None:
            try:
                server_version = get_version("fast-agent-mcp")
            except Exception:
                server_version = "unknown"
        self.server_version = server_version

        # Session management
        self._live_sessions = ACPLiveSessionRegistry()
        self.sessions = self._live_sessions.sessions
        self._session_lock = asyncio.Lock()

        # Track asyncio tasks per session for proper task-based cancellation
        self._session_tasks = self._live_sessions.session_tasks

        # Aggregated per-session state
        self._session_state = self._live_sessions.session_state
        self._session_managers: dict[tuple[str, str], SessionManager] = {}

        # Connection reference (set during run_async)
        self._connection: ACPClient | None = None
        self._new_session_commands_after_response = False
        self._initialized = False

        # Client capabilities and info (set during initialize)
        self._client_supports_terminal: bool = False
        self._client_supports_fs_read: bool = False
        self._client_supports_fs_write: bool = False
        self._client_capabilities: dict | None = None
        self._client_info: dict | None = None
        self._protocol_version: int | None = None

        # Parsed client capabilities and info for ACPContext
        self._parsed_client_capabilities: FAClientCapabilities | None = None
        self._parsed_client_info: ClientInfo | None = None

        # Determine primary agent using FastAgent default flag when available
        self.primary_agent_name = self._select_primary_agent(bootstrap_instance)
        self._auth_agent_name = self.primary_agent_name
        self._auth_failed = False
        self._session_runtime = ACPServerSessionRuntime(cast("SessionRuntimeHost", self))
        self._session_store = (
            None
            if bootstrap_instance.app.no_home_mode
            else ACPServerSessionStore(cast("SessionStoreHost", self))
        )
        self._session_format = session_version() if self._session_store is not None else None
        self._slash_runtime = ACPServerSlashRuntime(cast("SlashRuntimeHost", self))
        self._prompt_flow = ACPPromptFlow(cast("PromptFlowHost", self))

        logger.info(
            "AgentACPServer initialized",
            name="acp_server_initialized",
            agent_count=len(bootstrap_instance.agents),
            primary_agent=self.primary_agent_name,
        )

    def _default_auth_agent(self) -> AgentProtocol | None:
        if self._auth_agent_name is None:
            return None
        return self._bootstrap_instance.agents.get(self._auth_agent_name)

    def _is_default_auth_route(self, agent_name: str | None, agent: object) -> bool:
        default_llm = agent_llm(self._default_auth_agent())
        llm = agent_llm(agent)
        return (
            agent_name == self._auth_agent_name
            and default_llm is not None
            and llm is not None
            and (llm.provider, llm.model_name) == (default_llm.provider, default_llm.model_name)
        )

    async def _provider_setup_help(self, agent_name: str, agent: AgentProtocol | None) -> str:
        if self._is_default_auth_route(agent_name, agent):
            status = await self.auth_status()
        else:
            status = await local_status(agent)
        provider = provider_for(agent)
        name = provider.display_name if provider else "Model provider"
        if status.state == "not_required":
            return f"{name}: this model does not require provider credentials."
        readiness = {
            "authenticated": "credentials are configured locally (not verified by a model call)",
            "unauthenticated": "credentials are missing or rejected",
        }.get(status.state, "credential readiness is unknown")
        return (
            f"{name}: {readiness}. {credential_instructions(agent)} "
            f"After updating credentials: {RECONNECT} Do not put credentials in chat."
        )

    async def _provider_auth_required(
        self, agent_name: str | None, agent: object, *, rejected: bool
    ) -> RequestError:
        if (
            self._initialized
            and not self._auth_failed
            and self._is_default_auth_route(agent_name, agent)
        ):
            before = await local_status(self._default_auth_agent())
            # An editor reconnect ensures new API-key configuration is loaded.
            # A dynamic credential source can still recover on an explicit prompt.
            if not self._auth_failed:
                self._auth_failed = True
                if before.state != "unauthenticated":
                    await self._notify_auth_status(AuthStatusResponse(state="unauthenticated"))
        return auth_required(agent, rejected=rejected)

    async def _provider_prompt_succeeded(self, agent_name: str | None, agent: object) -> None:
        if self._auth_failed and self._is_default_auth_route(agent_name, agent):
            self._auth_failed = False
            status = await local_status(self._default_auth_agent())
            if not self._auth_failed and status.state != "unauthenticated":
                await self._notify_auth_status(status)

    async def _notify_auth_status(self, status: AuthStatusResponse) -> None:
        if self._connection is not None:
            try:
                await self._connection.auth_status_update(
                    state=status.state, accounts=status.accounts
                )
            except Exception:
                logger.debug("Unable to send ACP authentication status update")

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: ACPClientCapabilities | None = None,
        client_info: Implementation | None = None,
        **kwargs: Any,
    ) -> InitializeResponse:
        """
        Handle ACP initialization request.

        Negotiates protocol version and advertises capabilities.
        """
        try:
            # Store client info
            if client_info:
                self._client_info = {
                    "name": client_info.name,
                    "version": client_info.version,
                }
                if client_info.title:
                    self._client_info["title"] = client_info.title

            # Store client capabilities
            if client_capabilities:
                fs_caps = client_capabilities.fs
                self._client_supports_terminal = bool(client_capabilities.terminal)
                self._client_supports_fs_read = bool(fs_caps.read_text_file) if fs_caps else False
                self._client_supports_fs_write = bool(fs_caps.write_text_file) if fs_caps else False

                # Convert capabilities to a dict for status reporting
                self._client_capabilities = {}
                fs_capabilities = self._extract_fs_capabilities(fs_caps)
                if fs_capabilities:
                    self._client_capabilities["fs"] = fs_capabilities

                if client_capabilities.terminal:
                    self._client_capabilities["terminal"] = True

                # Store _meta if present
                meta = client_capabilities.field_meta
                if meta:
                    self._client_capabilities["_meta"] = (
                        dict(meta) if isinstance(meta, dict) else {}
                    )

            # Parse client capabilities and info for ACPContext
            self._parsed_client_capabilities = FAClientCapabilities.from_acp_capabilities(
                client_capabilities
            )
            self._parsed_client_info = ClientInfo.from_acp_info(client_info)

            logger.info(
                "ACP initialize request",
                name="acp_initialize",
                client_protocol=protocol_version,
                client_info=client_info,
                client_supports_terminal=self._client_supports_terminal,
                client_supports_fs_read=self._client_supports_fs_read,
                client_supports_fs_write=self._client_supports_fs_write,
            )

            supports_mcp_servers = any(
                isinstance(agent, McpAgentProtocol)
                for agent in self._bootstrap_instance.agents.values()
            )

            # Build our capabilities
            agent_capabilities = AgentCapabilities(
                auth=AgentAuthCapabilities(status=AuthStatusCapabilities()),
                field_meta={
                    "co.huggingface": {
                        "structuredOutput": True,
                    }
                },
                prompt_capabilities=PromptCapabilities(
                    image=True,  # Support image content
                    embedded_context=True,  # Support embedded resources
                    audio=False,  # Don't support audio (yet)
                ),
                load_session=self._session_store is not None,
                mcp_capabilities=McpCapabilities(
                    http=supports_mcp_servers,
                    sse=supports_mcp_servers,
                ),
                session_capabilities=(
                    SessionCapabilities(
                        list=SessionListCapabilities(),
                        resume=SessionResumeCapabilities(),
                    )
                    if self._session_store is not None
                    else None
                ),
            )

            # Build agent info using Implementation type
            agent_info = Implementation(
                name=self.server_name,
                version=self.server_version,
            )

            auth_methods: list[TerminalAuthMethod | AuthMethodAgent] = []
            if (
                is_acp_wrapper_launch.get()
                and client_capabilities
                and client_capabilities.auth
                and client_capabilities.auth.terminal
                and uses_codex_oauth(self._default_auth_agent())
            ):
                auth_methods.append(
                    TerminalAuthMethod(
                        id=CODEX_TERMINAL_AUTH_ID,
                        name="Sign in to Codex",
                        description="Sign in using a device code, then reconnect the ACP agent.",
                        args=[ACP_LOGIN_OPTION, "codex"],
                    )
                )

            response = InitializeResponse(
                # We implement a single ACP version, even when the client requests a newer one.
                protocol_version=PROTOCOL_VERSION,
                agent_capabilities=agent_capabilities,
                agent_info=agent_info,
                auth_methods=auth_methods,
            )

            logger.info(
                "ACP initialize response sent",
                name="acp_initialize_response",
                protocol_version=response.protocol_version,
            )

            self._protocol_version = response.protocol_version
            self._initialized = True
            return response
        except Exception as e:
            logger.error(f"Error in initialize: {e}", name="acp_initialize_error", exc_info=True)
            print(f"ERROR in initialize: {e}", file=__import__("sys").stderr)
            raise

    def _require_initialized(self, method: str) -> None:
        if not self._initialized:
            raise RequestError.invalid_request(
                {"details": f"ACP connection must be initialized before {method!r}"}
            )

    def _require_session_store(self, method: str) -> ACPServerSessionStore:
        self._require_initialized(method)
        if self._session_store is None:
            raise RequestError.method_not_found(method)
        return self._session_store

    async def auth_status(self, **kwargs: Any) -> AuthStatusResponse:
        self._require_initialized("auth/status")
        if self._auth_failed:
            return AuthStatusResponse(state="unauthenticated")
        return await local_status(self._default_auth_agent())

    async def authenticate(self, method_id: str, **kwargs: Any) -> Never:
        self._require_initialized("authenticate")
        _ = method_id
        # External setup never claims to have completed an agent-side login.
        raise RequestError.invalid_params(
            {"reason": "No agent authentication methods are available."}
        )

    def _extract_fs_capabilities(
        self,
        fs_caps: ACPFileSystemCapabilities | dict[str, bool | None] | None,
    ) -> dict[str, bool]:
        """Normalize filesystem capabilities for status reporting."""
        normalized: dict[str, bool] = {}
        if not fs_caps:
            return normalized

        if isinstance(fs_caps, dict):
            for key, value in fs_caps.items():
                if value is not None:
                    normalized[key] = bool(value)
            return normalized

        if fs_caps.read_text_file is not None:
            normalized["read_text_file"] = bool(fs_caps.read_text_file)
        if fs_caps.write_text_file is not None:
            normalized["write_text_file"] = bool(fs_caps.write_text_file)

        return normalized

    async def _build_session_request_params(
        self, agent: AgentProtocol, session_state: ACPSessionState | None
    ) -> RequestParams | None:
        return await self._session_runtime.build_session_request_params(agent, session_state)

    async def _resolve_instruction_for_session(
        self,
        agent: AgentProtocol,
        context: dict[str, str],
    ) -> str | None:
        return await self._session_runtime.resolve_instruction_for_session(agent, context)

    def _resolve_request_cwd(
        self,
        *,
        cwd: str | None,
        request_name: str,
        required: bool,
    ) -> str | None:
        if cwd is None:
            if not required:
                return None
            raise RequestError.invalid_params(
                {
                    "cwd": cwd,
                    "request": request_name,
                    "reason": "cwd is required and must be an absolute path",
                }
            )

        path = Path(cwd).expanduser()
        if not path.is_absolute():
            raise RequestError.invalid_params(
                {
                    "cwd": cwd,
                    "request": request_name,
                    "reason": "cwd must be an absolute path",
                }
            )
        return str(path.resolve())

    def _session_manager_home_override(self, cwd: Path | None) -> str | Path | None:
        settings = get_settings()
        configured_home = settings.home
        if configured_home is not None:
            return configured_home

        if settings._fast_agent_home_source == "default":
            return DEFAULT_HOME_DIR

        return None

    def _get_session_manager(self, *, cwd: Path | None = None) -> SessionManager:
        resolved_cwd = cwd.resolve() if cwd is not None else Path.cwd().resolve()
        home_override = self._session_manager_home_override(cwd)
        expected_paths = resolve_home_paths(
            cwd=resolved_cwd,
            override=home_override,
        )
        if self._session_format is None:
            raise RuntimeError("Session persistence is disabled")
        root = session_root(expected_paths.root, self._session_format)
        key = (str(root), str(resolved_cwd))
        manager = self._session_managers.get(key)
        if manager is None:
            manager = SessionManager(
                cwd=cwd,
                home_override=home_override,
                surface="acp",
                retain_multiple=True,
                session_format=self._session_format,
            )
            self._session_managers[key] = manager
        return manager

    async def _replace_instance_for_session(
        self,
        session_state: ACPSessionState,
        *,
        dispose_error_name: str,
    ) -> ACPSessionState:
        return await self._session_runtime.replace_instance_for_session(
            session_state,
            dispose_error_name=dispose_error_name,
        )

    def _stage_session_persisted_history(
        self, candidate: ACPSessionState
    ) -> AbstractAsyncContextManager[bool]:
        if self._session_store is None:
            return nullcontext(False)
        return self._session_store.stage_persisted_history(candidate)

    def _create_slash_handler(
        self,
        session_state: ACPSessionState,
        instance: AgentInstance,
    ) -> Any:
        return self._slash_runtime.create_slash_handler(session_state, instance)

    def _build_status_line_meta(
        self, agent: Any, turn_start_index: int | None
    ) -> dict[str, Any] | None:
        return self._session_runtime.build_status_line_meta(agent, turn_start_index)

    @staticmethod
    def _merge_tool_runner_hooks(
        base: ToolRunnerHooks | None, extra: ToolRunnerHooks | None
    ) -> ToolRunnerHooks | None:
        return ACPServerSessionRuntime.merge_tool_runner_hooks(base, extra)

    async def _send_status_line_update(
        self, session_id: str, agent: Any, turn_start_index: int | None
    ) -> None:
        await self._session_runtime.send_status_line_update(session_id, agent, turn_start_index)

    async def _initialize_session_state(
        self,
        session_id: str,
        *,
        cwd: str,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio],
        send_available_commands: bool = True,
    ) -> SessionStateInitialization:
        return await self._session_runtime.initialize_session_state(
            session_id,
            cwd=cwd,
            mcp_servers=mcp_servers,
            send_available_commands=send_available_commands,
        )

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> Never:
        raise RequestError.method_not_found("session/set_config_option")

    async def fork_session(
        self,
        session_id: str,
        cwd: str,
        cursor_id: str | None = None,
        additional_directories: list[str] | None = None,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio]
        | None = None,
        system_prompt: SystemPrompt | None = None,
        config_options: list[InitialSessionConfigOption1 | InitialSessionConfigOption2]
        | None = None,
        **kwargs: Any,
    ) -> Never:
        _ = (
            session_id,
            cwd,
            cursor_id,
            additional_directories,
            mcp_servers,
            system_prompt,
            config_options,
            kwargs,
        )
        raise RequestError.method_not_found("session/fork")

    async def close_session(self, session_id: str, **kwargs: Any) -> Never:
        raise RequestError.method_not_found("session/close")

    async def ext_method(self, method: str, params: dict[str, Any]) -> Never:
        raise RequestError.method_not_found(method)

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        """Ignore unknown extension notifications, which have no response."""

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        archived: str | None = None,
        **kwargs: Any,
    ) -> ListSessionsResponse:
        store = self._require_session_store("session/list")
        _ = archived
        return await store.list_sessions(cursor=cursor, cwd=cwd, **kwargs)

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio]
        | None = None,
        additional_directories: list[str] | None = None,
        system_prompt: SystemPrompt | None = None,
        config_options: list[InitialSessionConfigOption1 | InitialSessionConfigOption2]
        | None = None,
        **kwargs: Any,
    ) -> LoadSessionResponse | None:
        store = self._require_session_store("session/load")
        self._reject_system_prompt(system_prompt)
        _ = (additional_directories, config_options)
        return await store.load_session(
            cwd=cwd,
            session_id=session_id,
            mcp_servers=mcp_servers,
            **kwargs,
        )

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio]
        | None = None,
        system_prompt: SystemPrompt | None = None,
        config_options: list[InitialSessionConfigOption1 | InitialSessionConfigOption2]
        | None = None,
        **kwargs: Any,
    ) -> ResumeSessionResponse:
        store = self._require_session_store("session/resume")
        self._reject_system_prompt(system_prompt)
        _ = (additional_directories, config_options)
        return await store.resume_session(
            cwd=cwd,
            session_id=session_id,
            mcp_servers=mcp_servers,
            **kwargs,
        )

    @staticmethod
    def _reject_system_prompt(system_prompt: SystemPrompt | None) -> None:
        if system_prompt is not None:
            raise RequestError.invalid_params(
                {"field": "systemPrompt", "reason": "Custom system prompts are not supported"}
            )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio]
        | None = None,
        system_prompt: SystemPrompt | None = None,
        config_options: list[InitialSessionConfigOption1 | InitialSessionConfigOption2]
        | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        """
        Handle new session request.

        Creates a new ACP session with its own dedicated agent instance.
        """
        self._require_initialized("session/new")
        self._reject_system_prompt(system_prompt)
        _ = (additional_directories, config_options)
        request_cwd = cast(
            "str",
            self._resolve_request_cwd(
                cwd=cwd,
                request_name="session/new",
                required=True,
            ),
        )
        manager = (
            self._get_session_manager(cwd=Path(request_cwd))
            if self._session_store is not None
            else None
        )
        # A journal address identifies a concrete instance, not a promise to
        # create a session under that name on a future history save.
        persisted = None
        if manager is not None and uses_journal(manager):
            persisted = manager.create_session()
            session_id = wire_id(manager, persisted)
        else:
            session_id = manager.generate_session_id() if manager is not None else str(uuid4())

        logger.info(
            "ACP new session request",
            name="acp_new_session",
            session_id=session_id,
            cwd=request_cwd,
            mcp_server_count=len(mcp_servers or []),
        )

        try:
            initialization = await self._initialize_session_state(
                session_id,
                cwd=request_cwd,
                mcp_servers=mcp_servers or [],
                send_available_commands=not self._new_session_commands_after_response,
            )
        except BaseException:
            if persisted is not None and not persisted.delete_if_empty():
                persisted.abort()
            raise
        session_state = initialization.session_state
        session_modes = initialization.session_modes
        if manager is not None:
            session_state.persisted_session = persisted
            session_state.attach_session_manager(manager)

        logger.info(
            "ACP new session created",
            name="acp_new_session_created",
            session_id=session_id,
            total_sessions=len(self.sessions),
            terminal_enabled=session_state.terminal_runtime is not None,
            filesystem_enabled=session_state.filesystem_runtime is not None,
        )

        return NewSessionResponse(session_id=session_id, modes=session_modes)

    async def set_session_mode(
        self,
        session_id: str,
        mode_id: str,
        **kwargs: Any,
    ) -> SetSessionModeResponse | None:
        """
        Handle session mode change request.

        Updates the current agent for the session to route future prompts
        to the selected mode (agent).

        Args:
            mode_id: The ID of the mode (agent) to switch to
            session_id: The session ID

        Returns:
            SetSessionModeResponse (empty response on success)

        Raises:
            RequestError: If session not found or mode ID is invalid
        """
        self._require_initialized("session/set_mode")
        logger.info(
            "ACP set session mode request",
            name="acp_set_session_mode",
            session_id=session_id,
            mode_id=mode_id,
        )

        # Get the agent instance for this session
        async with self._session_lock:
            instance = self.sessions.get(session_id)
            session_state = self._session_state.get(session_id)

        if not instance:
            logger.error(
                "Session not found for set_session_mode",
                name="acp_set_mode_error",
                session_id=session_id,
            )
            raise RequestError.session_not_found(session_id)

        # Validate that the mode_id exists in the instance's agents
        if mode_id not in instance.agents:
            logger.error(
                "Invalid mode ID for set_session_mode",
                name="acp_set_mode_invalid",
                session_id=session_id,
                mode_id=mode_id,
                available_modes=list(instance.agents.keys()),
            )
            raise RequestError.invalid_params(
                {
                    "sessionId": session_id,
                    "modeId": mode_id,
                    "availableModes": list(instance.agents.keys()),
                    "reason": "invalid mode id",
                }
            )

        # Update the session's current agent
        if session_state:
            session_state.set_current_agent(mode_id)

        # Update ACPContext and send available_commands_update
        # (commands may differ per agent)
        if session_state and session_state.acp_context:
            acp_context = session_state.acp_context
            await acp_context.send_available_commands_update()

        logger.info(
            "Session mode updated",
            name="acp_set_session_mode_success",
            session_id=session_id,
            new_mode=mode_id,
        )

        return SetSessionModeResponse()

    def _select_primary_agent(self, instance: AgentInstance) -> str | None:
        """
        Pick the default agent to expose as the initial ACP mode.

        Respects AgentConfig.default when set; otherwise falls back to the first agent.
        """
        try:
            return instance.app.resolve_target_agent_name()
        except Exception:
            pass

        return resolve_default_agent_name(
            instance.agents,
            is_default=lambda _name, agent: agent_is_default(agent),
        )

    def _resolve_primary_agent_name(self, instance: AgentInstance) -> str | None:
        """Resolve the default without mutating another session's live state."""
        return self._select_primary_agent(instance)

    def _resolve_session_fallback_agent_name(self, instance: AgentInstance) -> str | None:
        return self._resolve_primary_agent_name(instance)

    async def prompt(
        self,
        session_id: str,
        prompt: list[ACPContentBlock],
        message_id: str | None = None,
        **kwargs: Any,
    ) -> PromptResponse:
        self._require_initialized("session/prompt")
        return await self._prompt_flow.prompt(
            prompt=prompt,
            session_id=session_id,
            message_id=message_id,
            **kwargs,
        )

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        """
        Handle session/cancel notification from the client.

        This cancels any in-progress prompt for the specified session.
        Per ACP protocol, we should stop all LLM requests and tool invocations
        as soon as possible.

        Uses asyncio.Task.cancel() for proper async cancellation, which raises
        asyncio.CancelledError in the running task.
        """
        logger.info(
            "ACP cancel request received",
            name="acp_cancel",
            session_id=session_id,
        )
        write_interactive_trace("acp.cancel.request", session_id=session_id)

        # Get the task for this session and cancel it
        async with self._session_lock:
            task = self._session_tasks.get(session_id)
            if task and not task.done():
                task.cancel()
                write_interactive_trace("acp.cancel.task_cancelled", session_id=session_id)
                logger.info(
                    "Task cancelled for session",
                    name="acp_cancel_task",
                    session_id=session_id,
                )
            else:
                logger.warning(
                    "No active prompt to cancel for session",
                    name="acp_cancel_no_active",
                    session_id=session_id,
                )

    def on_connect(self, conn: ACPClient) -> None:
        """
        Called when connection is established.

        Store connection reference for sending session_update notifications.
        """
        self._connection = conn
        self._initialized = False  # each new connection must handshake again
        logger.info("ACP connection established via on_connect")

    async def run_async(self) -> None:
        """
        Run the ACP server over stdio.

        Uses the new run_agent helper which handles stdio streams and message routing.
        """
        logger.info("Starting ACP server on stdio")
        # Startup messages are handled by fastagent.py to respect quiet mode and use correct stream

        pending_new_requests: set[int | str | None] = set()

        def after_new_session(event: StreamEvent) -> Awaitable[None] | None:
            message = event.message
            if "id" not in message:
                return None
            request_id = message["id"]
            if request_id is not None and not isinstance(request_id, (int, str)):
                return None
            if event.direction is StreamDirection.INCOMING:
                if message.get("method") == "session/new":
                    pending_new_requests.add(request_id)
                return None
            if "method" in message or request_id not in pending_new_requests:
                return None
            pending_new_requests.discard(request_id)
            result = message.get("result")
            if isinstance(result, dict) and isinstance(session_id := result.get("sessionId"), str):
                return self._send_available_commands_update(session_id)
            return None

        # The SDK observes outgoing responses only once the transport has sent
        # them, and owns the lifetime of any async observer callback.
        self._new_session_commands_after_response = True
        try:
            await run_agent(self, use_unstable_protocol=True, observers=[after_new_session])
        except (asyncio.CancelledError, KeyboardInterrupt):
            logger.info("ACP server shutting down")
            # Shutdown message is handled by fastagent.py to respect quiet mode

        except Exception as e:
            logger.error(f"ACP server error: {e}", name="acp_server_error", exc_info=True)
            raise

        finally:
            self._new_session_commands_after_response = False
            await self._cleanup_sessions()

    async def _send_available_commands_update(self, session_id: str) -> None:
        """Send the current slash commands for a session."""
        if not self._connection:
            return

        try:
            session_state = self._session_state.get(session_id)
            if not session_state or not session_state.slash_handler:
                return

            available_commands = session_state.slash_handler.get_available_commands()
            commands_update = AvailableCommandsUpdate(
                session_update="available_commands_update",
                available_commands=available_commands,
            )
            await self._connection.session_update(session_id=session_id, update=commands_update)

            logger.info(
                "Sent available_commands_update",
                name="acp_available_commands_sent",
                session_id=session_id,
                command_count=len(available_commands),
            )
        except Exception as e:
            logger.error(
                f"Error sending available_commands_update: {e}",
                name="acp_available_commands_error",
                exc_info=True,
            )

    async def _cleanup_sessions(self) -> None:
        """Clean up all sessions and dispose of agent instances."""
        logger.info(f"Cleaning up {len(self.sessions)} sessions")

        await self._prompt_flow.shutdown_prompts()

        async with self._session_lock:
            session_managers = {
                id(manager): manager
                for manager in (
                    *self._session_managers.values(),
                    *(
                        state.session_manager
                        for state in self._session_state.values()
                        if state.session_manager is not None
                    ),
                )
            }
            for session_id, state in list(self._session_state.items()):
                await self._cleanup_session_state(session_id, state)

            disposed_instances = await self._dispose_session_instances()
            await self._dispose_bootstrap_instance(disposed_instances)
            self._live_sessions.clear_all()
            for manager in session_managers.values():
                manager.close()

        logger.info("ACP cleanup complete")

    async def _cleanup_session_state(self, session_id: str, state: ACPSessionState) -> None:
        if state.terminal_runtime:
            logger.debug(f"Terminal runtime for session {session_id} will be cleaned up")

        if state.filesystem_runtime:
            logger.debug(f"Filesystem runtime for session {session_id} cleaned up")

        if state.permission_handler:
            try:
                await state.permission_handler.clear_session_cache()
                logger.debug(f"Permission handler for session {session_id} cleaned up")
            except Exception as e:
                logger.error(
                    f"Error cleaning up permission handler for session {session_id}: {e}",
                    name="acp_permission_cleanup_error",
                )

        if state.progress_manager:
            try:
                await state.progress_manager.cleanup_session_tools(session_id)
                logger.debug(f"Progress manager for session {session_id} cleaned up")
            except Exception as e:
                logger.error(
                    f"Error cleaning up progress manager for session {session_id}: {e}",
                    name="acp_progress_cleanup_error",
                )

        if state.acp_context:
            try:
                await state.acp_context.cleanup()
                logger.debug(f"ACPContext for session {session_id} cleaned up")
            except Exception as e:
                logger.error(
                    f"Error cleaning up ACPContext for session {session_id}: {e}",
                    name="acp_context_cleanup_error",
                )

        if state.session_manager is not None:
            release_ids: list[str] = []
            if state.persisted_session is not None:
                release_ids.append(state.persisted_session.session_id)
                state.persisted_session = None
            local_id = storage_id(session_id)
            if local_id not in release_ids and state.session_manager.owns_session(local_id):
                release_ids.append(local_id)
            for release_id in release_ids:
                try:
                    await state.session_manager.wait_for_session_saves(release_id)
                except Exception as e:
                    logger.error(
                        f"Error draining saves for session {release_id}: {e}",
                        name="acp_session_cleanup_error",
                    )
                handle = state.session_manager.get_owned_session(release_id)
                if handle is not None:
                    if handle.journal is None:
                        state.session_manager.release_session(handle)
                    else:
                        from fast_agent.session.journal.runtime import fence

                        # A due checkpoint can take time to encode and sync.
                        # Don't block other tabs or release a replacement by ID.
                        await fence(
                            asyncio.to_thread(state.session_manager.release_session, handle)
                        )

    async def _rollback_session_initialization(self, session_id: str) -> None:
        """Dispose state published by a failed session initialization."""
        state = self._session_state.pop(session_id, None)
        instance = self.sessions.pop(session_id, None)
        self._live_sessions.prompt_locks.pop(session_id, None)
        self._live_sessions.active_prompts.discard(session_id)
        self._session_tasks.pop(session_id, None)
        if state is not None:
            await self._cleanup_session_state(session_id, state)
        if instance is not None:
            await self._instance_factory.dispose_instance(instance)

    async def _dispose_session_instances(self) -> set[int]:
        disposed_instances: set[int] = set()
        for session_id, instance in self.sessions.items():
            instance_id = id(instance)
            if instance_id in disposed_instances:
                continue
            disposed_instances.add(instance_id)
            try:
                await self._instance_factory.dispose_instance(instance)
            except Exception as e:
                logger.error(
                    f"Error disposing instance for session {session_id}: {e}",
                    name="acp_cleanup_error",
                )
        return disposed_instances

    async def _dispose_bootstrap_instance(self, disposed_instances: set[int]) -> None:
        bootstrap_instance = self._bootstrap_instance
        if not bootstrap_instance or id(bootstrap_instance) in disposed_instances:
            return
        try:
            await self._instance_factory.dispose_instance(bootstrap_instance)
        except Exception as e:
            logger.error(
                f"Error disposing ACP bootstrap instance: {e}",
                name="acp_cleanup_error",
            )
