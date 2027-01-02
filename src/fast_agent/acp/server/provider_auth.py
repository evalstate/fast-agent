"""Local credential readiness and safe ACP provider-auth errors."""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING, Literal

from acp.exceptions import RequestError
from acp.schema import AuthStatusResponse

from fast_agent.core.exceptions import (
    ProviderAccessError,
    ProviderCredentialRejectedError,
    ProviderKeyError,
    walk_exception_chain,
)
from fast_agent.interfaces import LlmCapableProtocol
from fast_agent.llm.fastagent_llm import FastAgentLLM
from fast_agent.llm.provider_key_manager import ProviderKeyManager
from fast_agent.llm.provider_types import Provider

if TYPE_CHECKING:
    from fast_agent.interfaces import FastAgentLLMProtocol

CONFIG_FILE = "fast-agent.secrets.yaml"
DOCS_URL = "https://fast-agent.ai/ref/config_file/"
RECONNECT = "Restart the agent, then explicitly retry your prompt."
AuthState = Literal["authenticated", "unauthenticated", "not_required", "unknown"]

# These routes require a key from config or the process environment.
_LOCAL_KEY_PROVIDERS = frozenset(
    {
        Provider.ALIYUN,
        Provider.DEEPSEEK,
        Provider.GROQ,
        Provider.MOONSHOT,
        Provider.OPENAI,
        Provider.OPENROUTER,
        Provider.RESPONSES,
        Provider.TENCENT_EVAL,
        Provider.TENSORZERO,
        Provider.ZAI,
    }
)


def agent_llm(agent: object) -> FastAgentLLMProtocol | None:
    return agent.llm if isinstance(agent, LlmCapableProtocol) else None


def provider_for(agent: object) -> Provider | None:
    llm = agent_llm(agent)
    return llm.provider if llm else None


def uses_codex_oauth(agent: object) -> bool:
    from fast_agent.llm.provider.openai.codex_responses import CodexResponsesLLM

    llm = agent_llm(agent)
    return isinstance(llm, CodexResponsesLLM) and llm.uses_stored_oauth()


def _local_status(llm: FastAgentLLMProtocol | None) -> AuthState:
    if llm is None:
        return "unknown"
    provider = llm.provider
    if provider == Provider.FAST_AGENT:
        return "not_required"
    if not isinstance(llm, FastAgentLLM):
        return "unknown"

    if provider == Provider.CODEX_RESPONSES:
        from fast_agent.llm.provider.openai.codex_responses import CodexResponsesLLM

        return llm.local_auth_state() if isinstance(llm, CodexResponsesLLM) else "unknown"

    if ProviderKeyManager.serve_oauth_requires_request_token(provider.config_name):
        return "unknown"

    if provider in _LOCAL_KEY_PROVIDERS or provider in {Provider.ANTHROPIC, Provider.HUGGINGFACE}:
        name = provider.config_name
        if (
            llm.has_api_key_override
            or ProviderKeyManager.get_config_file_key(name, llm.context.config)
            or ProviderKeyManager.get_env_var(name)
        ):
            return "authenticated"
        if provider == Provider.ANTHROPIC and os.getenv("ANTHROPIC_AUTH_TOKEN"):
            return "authenticated"
        if provider in _LOCAL_KEY_PROVIDERS:
            return "unauthenticated"

    # SDK-managed identity, HF Hub token fallback (which can refresh), local-compatible
    # endpoints and other provider-specific auth may need a request to prove readiness.
    return "unknown"


async def local_status(agent: object) -> AuthStatusResponse:
    # Reading a credential file or OS keyring can block, but never refresh here.
    try:
        state = await asyncio.to_thread(_local_status, agent_llm(agent))
    except Exception:
        # An optional credential lookup must not surface store failures or raw data on ACP.
        state = "unknown"
    return AuthStatusResponse(state=state)


def credential_instructions(agent: object) -> str:
    provider = provider_for(agent)
    oauth_provider = {
        Provider.XAI: "xai",
        Provider.COPILOT: "copilot",
    }.get(provider)
    if uses_codex_oauth(agent):
        oauth_provider = "codex"
    if oauth_provider == "codex":
        return (
            "If using a Codex CLI sign-in, run ‘codex login’ for that profile "
            "(an unexpired CLI sign-in takes precedence). "
            "Otherwise run ‘fast-agent auth provider login codex’ or "
            "‘uvx fast-agent-acp auth provider login codex’ in a terminal."
        )
    if oauth_provider:
        return f"Run ‘fast-agent auth provider login {oauth_provider}’ in a terminal."
    env_vars = ProviderKeyManager.get_env_key_names(provider.config_name) if provider else ()
    env_hint = f" or set {' or '.join(env_vars)} for the launched process" if env_vars else ""
    return f"Configure credentials in {CONFIG_FILE}{env_hint}."


def auth_required(agent: object, *, rejected: bool = False) -> RequestError:
    provider = provider_for(agent)
    env_vars = ProviderKeyManager.get_env_key_names(provider.config_name) if provider else ()
    name = provider.display_name if provider else "Model provider"
    need = "credentials were rejected" if rejected else "credentials are required"
    action = credential_instructions(agent)
    message = f"{name} {need}. {action} {RECONNECT} Do not put credentials in chat."
    data = {
        # Some clients only render data.details, not the JSON-RPC error message.
        "details": message,
        "configFile": CONFIG_FILE,
        "docsUrl": DOCS_URL,
        "reason": "rejected" if rejected else "credentials_required",
        "provider": provider.display_name if provider else None,
        "envVars": list(env_vars),
    }
    return RequestError(RequestError.auth_required().code, message, data)


def provider_request_failed(status: int | None) -> RequestError:
    if status == 403:
        hint = "Check that your account has permission to use the selected model."
    elif status == 404:
        hint = "Check the model name and provider endpoint."
    elif status == 429:
        hint = "The provider is rate limiting requests. Wait before retrying and check quota."
    elif status is not None and 500 <= status < 600:
        hint = "The provider is temporarily unavailable. Retry later."
    else:
        hint = "Check the provider configuration with ‘fast-agent model doctor’."
    message = f"Model provider request failed. {hint}"
    data: dict[str, object] = {"details": message}
    if status is not None:
        data["statusCode"] = status
    return RequestError(RequestError.internal_error().code, message, data)


def _google_key_rejected(details: object) -> bool:
    if not isinstance(details, dict):
        return False
    error = details.get("error", details)
    entries = error.get("details") if isinstance(error, dict) else None
    return isinstance(entries, list) and any(
        isinstance(entry, dict)
        and entry.get("@type") == "type.googleapis.com/google.rpc.ErrorInfo"
        and entry.get("reason") == "API_KEY_INVALID"
        for entry in entries
    )


def provider_prompt_error(error: Exception) -> tuple[int | None, bool] | None:
    """Return (HTTP status, requires credentials) for recognized provider failures."""
    from anthropic import APIError as AnthropicAPIError
    from google.genai.errors import APIError as GoogleAPIError
    from httpx import HTTPError, HTTPStatusError
    from openai import APIError as OpenAIAPIError

    from fast_agent.llm.provider.openai.responses_websocket import ResponsesWebSocketError

    recognized = False
    key_error = False
    access_error = False
    transport_error = False
    for cause in walk_exception_chain(error):
        # The outermost recognized status takes precedence over earlier attempts.
        if isinstance(cause, ProviderCredentialRejectedError):
            return cause.status_code, True
        if isinstance(cause, (AnthropicAPIError, OpenAIAPIError)):
            recognized = True
            if (status := getattr(cause, "status_code", None)) is not None:
                return status, status == 401
        elif isinstance(cause, GoogleAPIError):
            recognized = True
            if cause.code:
                return cause.code, (
                    cause.code == 401 or (cause.code == 400 and _google_key_rejected(cause.details))
                )
        elif isinstance(cause, ResponsesWebSocketError):
            recognized = True
            if cause.status is not None:
                return cause.status, cause.status == 401
        elif isinstance(cause, ProviderAccessError):
            recognized = access_error = True
        elif isinstance(cause, ProviderKeyError):
            recognized = key_error = True
        elif isinstance(cause, HTTPError):
            # A token refresh transport error isn't evidence that login is required.
            transport_error = True
            if recognized and isinstance(cause, HTTPStatusError):
                status = cause.response.status_code
                return status, status == 401

    return (None, key_error and not access_error and not transport_error) if recognized else None
