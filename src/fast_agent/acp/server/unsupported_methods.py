"""Explicit rejection of ACP capabilities the harness does not advertise."""

from __future__ import annotations

from typing import Any, Literal, Never

from acp.exceptions import RequestError


class UnsupportedACPMethods:
    """Keep unsupported ACP requests distinct from successful no-op responses."""

    async def delete_session(self, session_id: str, **kwargs: Any) -> Never:
        raise RequestError.method_not_found("session/delete")

    async def archive_session(self, session_id: str, **kwargs: Any) -> Never:
        raise RequestError.method_not_found("session/archive")

    async def unarchive_session(self, session_id: str, **kwargs: Any) -> Never:
        raise RequestError.method_not_found("session/unarchive")

    async def session_status(self, session_id: str, **kwargs: Any) -> Never:
        raise RequestError.method_not_found("session/status")

    async def session_options(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Never:
        raise RequestError.method_not_found("session/options")

    async def set_session_title(self, session_id: str, title: str, **kwargs: Any) -> Never:
        raise RequestError.method_not_found("session/set_title")

    async def auth_status(self, **kwargs: Any) -> Never:
        raise RequestError.method_not_found("auth/status")

    async def quota_status(self, **kwargs: Any) -> Never:
        raise RequestError.method_not_found("quota/status")

    async def list_providers(self, **kwargs: Any) -> Never:
        raise RequestError.method_not_found("providers/list")

    async def set_provider(
        self,
        provider_id: str,
        api_type: Literal["anthropic", "openai", "azure", "vertex", "bedrock"] | str,
        base_url: str,
        headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Never:
        raise RequestError.method_not_found("providers/set")

    async def disable_provider(self, provider_id: str, **kwargs: Any) -> Never:
        raise RequestError.method_not_found("providers/disable")

    async def logout(self, **kwargs: Any) -> Never:
        raise RequestError.method_not_found("logout")

    async def notify_mcp(
        self,
        server_id: str,
        request_id: str,
        method: str,
        params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """This capability is not advertised; ignore unsolicited notifications."""
