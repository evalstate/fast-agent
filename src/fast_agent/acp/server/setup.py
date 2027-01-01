"""Local first-run instructions before constructing any agents, servers or tools."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from acp import PROTOCOL_VERSION, run_agent
from acp.exceptions import RequestError
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    Implementation,
    InitializeResponse,
    NewSessionResponse,
    PromptResponse,
    TextContentBlock,
)

if TYPE_CHECKING:
    from acp import Agent, Client
    from acp.schema import SystemPrompt

_SETUP = """**No model configured.** Fast-agent did not save your message or send it to a
provider. Your client may keep its own history. Tools and MCP servers are disabled.

1. Choose a model in your agent launch command with `--model <model>` or
   `FAST_AGENT_MODEL`. You can also set `default_model` in `fast-agent.yaml`.
2. For Codex, choose `codexplan` and run `uvx fast-agent-acp auth provider login codex`
   in a separate terminal under the same account. For an API-key provider, configure
   its key in the agent process environment or `fast-agent.secrets.yaml`.
   Never paste credentials into chat.
3. Restart the agent and send your message again.

To test the connection without a provider, use `--model passthrough` (echo only)."""


class _SetupAgent:
    """An in-memory ACP responder. Leave unadvertised methods to the SDK."""

    def __init__(self) -> None:
        self._initialized = False
        self._sessions: set[str] = set()

    def on_connect(self, conn: Client) -> None:
        self._client = conn

    async def initialize(self, **kwargs: Any) -> InitializeResponse:
        self._initialized = True
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(),
            agent_info=Implementation(name="fast-agent-setup", version=version("fast-agent-mcp")),
            auth_methods=[],
        )

    async def new_session(
        self, cwd: str, system_prompt: SystemPrompt | None = None, **kwargs: Any
    ) -> NewSessionResponse:
        if not self._initialized:
            raise RequestError.invalid_request({"reason": "Initialize the connection first"})
        if not Path(cwd).is_absolute():
            raise RequestError.invalid_params({"reason": "cwd must be an absolute path"})
        if system_prompt is not None:
            raise RequestError.invalid_params({"reason": "systemPrompt is not supported"})
        session_id = uuid4().hex
        self._sessions.add(session_id)
        return NewSessionResponse(session_id=session_id)

    async def prompt(self, session_id: str, **kwargs: Any) -> PromptResponse:
        if not self._initialized:
            raise RequestError.invalid_request({"reason": "Initialize the connection first"})
        if session_id not in self._sessions:
            raise RequestError.session_not_found(session_id)
        await self._client.session_update(
            session_id=session_id,
            update=AgentMessageChunk(content=TextContentBlock(text=_SETUP)),
        )
        return PromptResponse(stop_reason="end_turn")


async def run_acp_setup() -> None:
    # The SDK routes missing methods to -32601; its type includes every optional capability.
    await run_agent(cast("Agent", _SetupAgent()))
