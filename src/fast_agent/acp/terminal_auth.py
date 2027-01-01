"""Authentication launch arguments supported by the dedicated ACP wrapper."""

from contextvars import ContextVar

CODEX_TERMINAL_AUTH_ID = "fast-agent-codex"
ACP_LOGIN_OPTION = "--acp-login"

# Scoped to the wrapper's parsed server invocation, not a user-settable environment
# variable: forwarded `serve` commands and embedded ACP servers don't parse the flag.
is_acp_wrapper_launch: ContextVar[bool] = ContextVar("is_acp_wrapper_launch", default=False)
