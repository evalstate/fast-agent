"""
Custom exceptions for the FastAgent framework.
Enables user-friendly error handling for common issues.
"""

from collections.abc import Iterator


def walk_exception_chain(
    error: BaseException, *, outer_context: BaseException | None = None
) -> Iterator[BaseException]:
    """Walk causes and groups once, stopping implicit chains at a caller's handler."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if isinstance(current, BaseExceptionGroup):
            pending.extend(reversed(current.exceptions))
        if current.__context__ is not None and current.__context__ is not outer_context:
            pending.append(current.__context__)
        if current.__cause__ is not None:
            pending.append(current.__cause__)


class FastAgentError(Exception):
    """Base exception class for FastAgent errors"""

    def __init__(self, message: str, details: str = "") -> None:
        self.message = message
        self.details = details
        super().__init__(f"{message}\n\n{details}" if details else message)


def format_fast_agent_error(error: "FastAgentError", *, single_line: bool = True) -> str:
    message = f"{error.message}: {error.details}" if error.details else error.message
    if not single_line:
        return message
    return " ".join(message.splitlines())


class ServerConfigError(FastAgentError):
    """Raised when there are issues with MCP server configuration
    Example: Server name referenced in agent.servers[] but not defined in config
    """


class ConfigFileError(FastAgentError):
    """Raised when a YAML-backed config file cannot be loaded or parsed."""


class AgentConfigError(FastAgentError):
    """Raised when there are issues with Agent or Workflow configuration
    Example: Parallel fan-in references unknown agent
    """


class ProviderKeyError(FastAgentError):
    """Raised when there are issues with LLM provider API keys
    Example: OpenAI/Anthropic key not configured but model requires it
    """


class ProviderCredentialRejectedError(ProviderKeyError):
    """A provider confirmed a credential must be renewed or replaced."""

    def __init__(self, message: str, details: str, *, status_code: int) -> None:
        super().__init__(message, details)
        self.status_code = status_code


class ProviderAccessError(ProviderKeyError):
    """A provider access problem with its own guidance instead of an API key hint."""


class ProviderCheckpointError(FastAgentError):
    """Raised when an opaque provider checkpoint cannot be read safely."""


class ProviderSafetyBufferingError(FastAgentError):
    """Raised when a provider withholds a response for additional safety checks."""

    def __init__(
        self,
        model: str,
        retry_model: str | None = None,
        *,
        reasons: list[str] | None = None,
        use_cases: list[str] | None = None,
    ) -> None:
        self.model = model
        self.retry_model = retry_model
        self.reasons = reasons
        self.use_cases = use_cases
        retry_hint = (
            f"Retry with the suggested faster model '{retry_model}' or choose another model."
            if retry_model
            else "Retry with another model."
        )
        super().__init__(f"Codex safety-buffered the request for model '{model}'. {retry_hint}")


class ServerInitializationError(FastAgentError):
    """Raised when a server fails to initialize properly."""

    def __init__(
        self,
        message: str,
        details: str = "",
        *,
        server_name: str | None = None,
        stdio_stderr: str = "",
    ) -> None:
        self.server_name = server_name
        self.stdio_stderr = stdio_stderr
        if stdio_stderr:
            details = f"{details}\n\n{stdio_stderr}" if details else stdio_stderr
        super().__init__(message, details)


class EnvironmentStartupError(FastAgentError):
    """Raised when an execution environment fails to start or attach."""


class ModelConfigError(FastAgentError):
    """Raised when there are issues with LLM model configuration
    Example: Unknown model name in model specification string
    """


class CircularDependencyError(FastAgentError):
    """Raised when we detect a Circular Dependency in the workflow"""


class PromptExitError(FastAgentError):
    """Raised when the user exits an interactive session or cancels startup."""

    # TODO an exception for flow control :(


class ServerSessionTerminatedError(FastAgentError):
    """Raised when a server session has been terminated (e.g., 404 from server).

    This typically occurs when a remote StreamableHTTP server restarts and the
    session is no longer valid. When reconnect_on_disconnect is enabled, this
    error triggers automatic reconnection.
    """

    def __init__(self, server_name: str, details: str = "") -> None:
        self.server_name = server_name
        message = f"MCP server '{server_name}' session terminated"
        super().__init__(message, details)
