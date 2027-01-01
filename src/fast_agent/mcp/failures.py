"""Typed MCP failures at user-facing product boundaries."""

from __future__ import annotations

import asyncio
import re
import shlex
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

import httpx2
from mcp.client.oauth import OAuthError, PreRegistrationRequiredError
from mcp.shared.exceptions import (
    ConnectionClosedError,
    MCPError,
    RequestTimeoutError,
    SessionNotFoundError,
)

from fast_agent.core.exceptions import (
    FastAgentError,
    ServerInitializationError,
    walk_exception_chain,
)
from fast_agent.mcp.connect_targets import redact_mcp_url
from fast_agent.mcp.oauth_client import OAuthCallbackTimeoutError, OAuthFlowCancelledError
from fast_agent.utils.text import sanitize_display_text

type MCPFailureOrigin = Literal["central", "card", "session"]
type MCPFailureSurface = Literal[
    "harness_startup",
    "configured_attach",
    "startup_url",
    "startup_stdio",
    "terminal_connect",
    "acp_connect",
]
type MCPFailureStage = Literal[
    "parse",
    "auth",
    "launch",
    "initialize",
    "discover",
    "operation",
    "reconnect",
    "shutdown",
]
type MCPFailureKind = Literal[
    "invalid_input",
    "unauthorized",
    "oauth_failed",
    "timeout",
    "protocol",
    "session_lost",
    "transport",
    "process",
    "server",
    "cancelled",
    "internal",
]
type MCPFailureRetry = Literal["never", "user_action", "safe_once"]
type MCPFailureFormat = Literal["terminal", "markdown", "cli"]

_GITHUB_COPILOT_HOST = "githubcopilot.com"
_URL_RE = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
_SECRET_RE = re.compile(
    r"(?i)\b(authorization|x-api-key|api[_-]?key|cookie|client[_-]?secret|"
    r"access[_-]?token|password)\s*[\"']?\s*[:=]\s*[\"']?"
    r"(?:bearer\s+)?[^\s,;}\"']+"
)
_AUTH_OPTION_RE = re.compile(r"(?i)(--auth(?:=|\s+))[^\s]+")


@dataclass(frozen=True, slots=True)
class MCPFailure:
    server_name: str | None
    origin: MCPFailureOrigin
    surface: MCPFailureSurface
    input_ref: str
    stage: MCPFailureStage
    kind: MCPFailureKind
    summary: str
    detail: str | None
    retry: MCPFailureRetry
    remediation: str | None
    cause: BaseException = field(repr=False, compare=False)


def redact_mcp_failure_text(value: str) -> str:
    """Redact URLs and common credential forms in diagnostic text."""

    def redact_url(match: re.Match[str]) -> str:
        value = match.group(0)
        trimmed = value.rstrip(".,);]")
        return f"{redact_mcp_url(trimmed)}{value[len(trimmed) :]}"

    redacted = _URL_RE.sub(redact_url, value)
    redacted = _SECRET_RE.sub(lambda match: f"{match.group(1)}: [REDACTED]", redacted)
    return _AUTH_OPTION_RE.sub(r"\1[REDACTED]", redacted)


def startup_failure_diagnostic(error: Exception) -> tuple[str, str]:
    """Return a one-line reason and plain diagnostics, never retaining the exception graph."""
    details = sanitize_display_text(str(error)).strip() or type(error).__name__
    reason = details
    if isinstance(error, ServerInitializationError):
        reason = error.details.removesuffix(error.stdio_stderr).strip() or error.message
        if isinstance(error.__cause__, TimeoutError):
            # A download line isn't the cause of a handshake timeout.
            reason = (
                reason.partition(". ")[0]
                if reason.startswith("No MCP handshake")
                else error.message
            )
        elif error.stdio_stderr:
            # The SDK usually just reports "Connection closed" when a launcher exits.
            reason = error.stdio_stderr.rstrip().rpartition("\n")[-1]
        elif isinstance(error.__cause__, (FileNotFoundError, PermissionError)):
            # Skip the command line (and its arguments) in favor of the OS diagnostic.
            reason = reason.partition("\n")[2] or reason
    # Keep traceback frames and nested "Caused by" lines in the inspector only.
    if reason.startswith("Traceback "):
        reason = reason.rstrip().rpartition("\n")[-1]
    else:
        reason = reason.partition("\n")[0]
    summary = " ".join(redact_mcp_failure_text(sanitize_display_text(reason)).split())
    if len(summary) > 160:
        summary = summary[:159] + "…"
    return summary or type(error).__name__, redact_mcp_failure_text(details)


def classify_mcp_failure(
    cause: BaseException,
    *,
    server_name: str | None,
    origin: MCPFailureOrigin,
    surface: MCPFailureSurface,
    input_ref: str,
    stage: MCPFailureStage = "initialize",
    explicit_auth: bool = False,
) -> MCPFailure:
    exceptions = list(walk_exception_chain(cause))
    selected = _select_typed_cause(exceptions)
    kind, resolved_stage = _failure_kind_and_stage(selected, stage)
    summary = _failure_summary(kind)
    detail = _failure_detail(cause, selected)
    remediation = _failure_remediation(
        kind,
        selected=selected,
        server_name=server_name,
        origin=origin,
        surface=surface,
        input_ref=input_ref,
        explicit_auth=explicit_auth,
    )
    return MCPFailure(
        server_name=server_name,
        origin=origin,
        surface=surface,
        input_ref=redact_mcp_failure_text(input_ref),
        stage=resolved_stage,
        kind=kind,
        summary=summary,
        detail=detail,
        retry=_failure_retry(kind),
        remediation=remediation,
        cause=cause,
    )


def _select_typed_cause(exceptions: list[BaseException]) -> BaseException:
    priorities = (
        asyncio.CancelledError,
        OAuthFlowCancelledError,
        OAuthCallbackTimeoutError,
        PreRegistrationRequiredError,
        OAuthError,
        SessionNotFoundError,
        RequestTimeoutError,
        ConnectionClosedError,
        httpx2.HTTPStatusError,
        TimeoutError,
        MCPError,
        FileNotFoundError,
        PermissionError,
        ConnectionError,
        OSError,
        ValueError,
        ServerInitializationError,
    )
    for error_type in priorities:
        if selected := next((exc for exc in exceptions if isinstance(exc, error_type)), None):
            return selected
    return exceptions[0]


def _failure_kind_and_stage(
    cause: BaseException,
    default_stage: MCPFailureStage,
) -> tuple[MCPFailureKind, MCPFailureStage]:
    if isinstance(cause, (asyncio.CancelledError, OAuthFlowCancelledError)):
        return "cancelled", default_stage
    if isinstance(cause, OAuthCallbackTimeoutError):
        return "timeout", "auth"
    if isinstance(cause, OAuthError):
        return "oauth_failed", "auth"
    if isinstance(cause, httpx2.HTTPStatusError):
        if cause.response.status_code in {401, 403}:
            return "unauthorized", "auth"
        return ("server" if cause.response.status_code >= 500 else "transport"), default_stage
    if isinstance(cause, (TimeoutError, RequestTimeoutError)):
        return "timeout", default_stage
    if isinstance(cause, SessionNotFoundError):
        return "session_lost", default_stage
    if isinstance(cause, ConnectionClosedError):
        return "transport", default_stage
    if isinstance(cause, MCPError):
        return "protocol", default_stage
    if isinstance(cause, (FileNotFoundError, PermissionError)):
        return "process", "launch"
    if isinstance(cause, (ConnectionError, OSError)):
        return "transport", default_stage
    if isinstance(cause, ValueError):
        return "invalid_input", "parse"
    return "internal", default_stage


def _failure_summary(kind: MCPFailureKind) -> str:
    return {
        "invalid_input": "The MCP target or configuration is invalid.",
        "unauthorized": "The MCP server rejected authentication.",
        "oauth_failed": "MCP OAuth authorization failed.",
        "timeout": "The MCP server connection timed out.",
        "protocol": "MCP protocol negotiation or initialization failed.",
        "session_lost": "The MCP server session was lost.",
        "transport": "The MCP transport failed.",
        "process": "The MCP server process could not be started.",
        "server": "The MCP server returned an error.",
        "cancelled": "The MCP operation was cancelled.",
        "internal": "The MCP connection failed.",
    }[kind]


def _failure_detail(outer: BaseException, selected: BaseException) -> str | None:
    if isinstance(selected, httpx2.HTTPStatusError):
        response = selected.response
        return f"HTTP {response.status_code} {response.reason_phrase}".strip()
    if isinstance(selected, MCPError):
        code = f" ({selected.code})" if selected.code is not None else ""
        detail = f"{selected.message}{code}"
        # Keep process diagnostics when the SDK only reports "Connection closed".
        if isinstance(outer, ServerInitializationError) and outer.stdio_stderr:
            detail += f"\n\n{outer.stdio_stderr}"
        return redact_mcp_failure_text(detail)
    if isinstance(outer, FastAgentError) and outer.details:
        return redact_mcp_failure_text(outer.details)
    detail = str(selected).strip()
    return redact_mcp_failure_text(detail) if detail else None


def _is_github_copilot_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    hostname = parsed.hostname
    return bool(
        parsed.scheme in {"http", "https"}
        and hostname
        and (hostname == _GITHUB_COPILOT_HOST or hostname.endswith(f".{_GITHUB_COPILOT_HOST}"))
    )


def _website_discovery_hint(input_ref: str, cause: BaseException) -> str | None:
    try:
        url = urlsplit(input_ref)
    except ValueError:
        return None
    if url.scheme not in {"http", "https"} or not url.hostname or url.path not in {"", "/"}:
        return None
    if isinstance(cause, httpx2.HTTPStatusError):
        if cause.response.status_code not in {404, 405}:
            return None
    elif not re.search(r"text/html|\b(?:404|405)\b", str(cause), re.IGNORECASE):
        return None
    origin = f"{url.scheme}://{url.netloc.rpartition('@')[-1]}"
    return f"Try `/discover {origin}` to find the site's MCP endpoint."


def _failure_remediation(
    kind: MCPFailureKind,
    *,
    selected: BaseException,
    server_name: str | None,
    origin: MCPFailureOrigin,
    surface: MCPFailureSurface,
    input_ref: str,
    explicit_auth: bool,
) -> str | None:
    if (
        origin == "session"
        and surface in {"terminal_connect", "acp_connect"}
        and kind not in {"unauthorized", "oauth_failed", "timeout", "cancelled"}
    ):
        hint = _website_discovery_hint(input_ref, selected)
        if hint:
            return hint
    if kind == "invalid_input":
        if surface in {"terminal_connect", "acp_connect"} and server_name:
            return (
                f"If '{server_name}' is configured, use `/mcp attach {server_name}`; "
                "otherwise choose `--name <different-name>` or correct the target."
            )
        return "Correct the target or configuration and retry."
    if kind == "unauthorized":
        if explicit_auth:
            return "The supplied credentials were rejected; verify or replace them before retrying."
        return "Authenticate with OAuth or supply valid bearer credentials, then retry."
    if kind == "oauth_failed":
        login_target = f"`fast-agent auth mcp login {server_name}`" if server_name else None
        try:
            first_input = shlex.split(input_ref)[0]
        except (IndexError, ValueError):
            first_input = input_ref
        if (
            origin != "central"
            and surface in {"startup_url", "terminal_connect", "acp_connect"}
            and "://" in first_input
        ):
            login_target = "`fast-agent auth mcp login --endpoint <exact-mcp-url>`"
        guidance = (
            f"Run {login_target} on the fast-agent host, then retry."
            if login_target
            else "Authenticate on the fast-agent host, then retry."
        )
        if isinstance(selected, PreRegistrationRequiredError):
            guidance = (
                "Configure `--client-metadata-url <https-url>` (CIMD) or use bearer "
                "authentication with `--auth <token>`, then retry."
            )
            if _is_github_copilot_url(input_ref):
                guidance += " GitHub Copilot MCP commonly requires `--auth $GITHUB_TOKEN`."
        if surface == "acp_connect":
            guidance += " Use the ACP client's Stop/Cancel action to cancel an in-flight attempt."
        return guidance
    if kind == "timeout":
        if surface == "startup_stdio":
            return "Verify the command, network access and package installation, then retry."
        return "Verify server/network startup, increase `--timeout` if appropriate, and retry."
    if kind == "process":
        return "Verify the executable, arguments, permissions, and working directory."
    if kind == "session_lost":
        return "Reconnect once; replay only operations that are safe to repeat."
    if kind == "transport":
        return "Verify the server address and network or process transport, then retry."
    if kind == "protocol":
        return "Check server protocol compatibility and the configured protocol mode."
    if kind == "server":
        return "Check the MCP server logs and configuration before retrying."
    return None


def _failure_retry(kind: MCPFailureKind) -> MCPFailureRetry:
    if kind in {"unauthorized", "oauth_failed", "timeout", "process", "server"}:
        return "user_action"
    if kind in {"session_lost", "transport"}:
        return "safe_once"
    return "never"


def render_mcp_failure(
    failure: MCPFailure,
    *,
    output_format: MCPFailureFormat = "terminal",
) -> str:
    title = {
        "configured_attach": "Failed to attach configured MCP server",
        "harness_startup": "Failed to start configured MCP server",
        "startup_url": "Failed to connect startup MCP server",
        "startup_stdio": "Failed to start startup MCP server",
        "terminal_connect": "Failed to connect MCP server",
        "acp_connect": "Failed to connect MCP server",
    }[failure.surface]
    server = f" '{failure.server_name}'" if failure.server_name else ""
    first_line = f"{title}{server}: {failure.summary}"
    fields = [
        ("Stage", failure.stage),
        ("Target", failure.input_ref),
        ("Details", failure.detail),
        ("Next", failure.remediation),
    ]
    if output_format == "markdown":
        lines = [f"**{first_line}**"]
        lines.extend(f"**{label}:** {value}" for label, value in fields if value)
        return "\n\n".join(lines)
    lines = [first_line]
    lines.extend(f"{label}: {value}" for label, value in fields if value)
    return "\n".join(lines)
