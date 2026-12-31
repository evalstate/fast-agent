"""Explicit outbound authority. No ambient session state grants network access."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

import httpx2

if TYPE_CHECKING:
    from collections.abc import Iterable

CallerAuthority = Literal["human_interactive", "configured_only"]


class NetworkPolicyError(RuntimeError):
    """A destination did not pass the outbound policy."""


@dataclass(frozen=True, slots=True)
class PrivateOriginNotice:
    origin: str
    host: str
    addresses: tuple[str, ...]

    def summary(self) -> str:
        return f"{self.origin} resolves to private network addresses: {', '.join(self.addresses)}."

    def markdown_notice(self) -> str:
        return f"**Private network:** {self.summary()} Only continue if you trust this origin."


def is_loopback_hostname(host: str) -> bool:
    host = host.strip("[]").lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (getattr(addr, "ipv4_mapped", None) or addr).is_loopback


def normalize_http_origin(url_or_origin: str) -> str:
    """Use the same IDNA and default-port handling as the outbound client."""
    try:
        url = httpx2.URL(url_or_origin)
    except httpx2.InvalidURL as exc:
        raise ValueError(f"Invalid HTTP URL: {exc}") from exc
    if url.scheme not in {"http", "https"} or not url.host:
        raise ValueError("Endpoint URL must use HTTP or HTTPS and include a hostname.")
    if url.userinfo or urlsplit(url_or_origin).username is not None:
        raise ValueError("Endpoint URL must not contain credentials.")
    if (url.port is not None and not 1 <= url.port <= 65535) or b"%" in url.raw_host:
        raise ValueError("Invalid endpoint hostname or port.")
    return f"{url.scheme}://{url.netloc.decode('ascii')}"


def normalize_private_https_origin(value: str) -> str:
    value = value.strip()
    origin = normalize_http_origin(value if "://" in value else f"https://{value}")
    parsed = urlsplit(origin)
    if parsed.scheme != "https":
        raise ValueError("Private origin allowlist entries must use HTTPS.")
    if is_loopback_hostname(parsed.hostname or ""):
        raise ValueError("Loopback hosts use allow_local, not the private origin allowlist.")
    return origin


def normalize_allowed_local_origins(
    origins: Iterable[str] | None,
) -> tuple[bool, frozenset[str]]:
    """MCP config allows exact loopback origins only, never wildcard strings."""
    allowed = set()
    for value in origins or ():
        try:
            origin = normalize_http_origin(value.strip())
        except ValueError:
            continue
        if is_loopback_hostname(urlsplit(origin).hostname or ""):
            allowed.add(origin)
    return False, frozenset(allowed)


@dataclass(frozen=True, slots=True)
class OutboundNetworkPolicy:
    authority: CallerAuthority = "configured_only"
    enforce_public_https: bool = True
    allow_any_loopback: bool = False
    allowed_local_origins: frozenset[str] = frozenset()
    allowed_private_origins: frozenset[str] = frozenset()
    ephemeral_private_origins: frozenset[str] = frozenset()
    source_origin: str | None = None
    max_redirects: int = 5
    trust_env: bool = False

    def effective_private_origins(self) -> frozenset[str]:
        if self.authority != "human_interactive":
            return self.allowed_private_origins
        ephemeral = self.ephemeral_private_origins
        if self.source_origin:
            ephemeral = ephemeral.intersection({normalize_http_origin(self.source_origin)})
        return self.allowed_private_origins | ephemeral

    def for_cross_origin_redirect(self) -> OutboundNetworkPolicy:
        return replace(self, ephemeral_private_origins=frozenset(), allow_any_loopback=False)

    def validate_origin(self, url: str) -> str:
        try:
            origin = normalize_http_origin(url)
        except ValueError as exc:
            raise NetworkPolicyError(str(exc)) from exc
        parsed = urlsplit(origin)
        if is_loopback_hostname(parsed.hostname or ""):
            if not (self.allow_any_loopback or origin in self.allowed_local_origins):
                raise NetworkPolicyError(
                    f"Connection blocked: loopback origin '{origin}' is not allowed."
                )
        elif self.enforce_public_https and parsed.scheme != "https":
            raise NetworkPolicyError("Connection blocked: remote endpoints must use HTTPS.")
        return origin
