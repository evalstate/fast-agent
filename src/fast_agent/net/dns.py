"""Validate the complete DNS answer before dialing any address."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx2

from fast_agent.net.policy import (
    NetworkPolicyError,
    OutboundNetworkPolicy,
    PrivateOriginNotice,
    is_loopback_hostname,
    normalize_http_origin,
    normalize_private_https_origin,
)

if TYPE_CHECKING:
    from collections.abc import Iterable


def _validate_ip(ip: str, host: str, origin: str, policy: OutboundNetworkPolicy) -> str:
    addr = ipaddress.ip_address(ip)
    addr = getattr(addr, "ipv4_mapped", None) or addr
    if is_loopback_hostname(host):
        # ::1 is both reserved and loopback in Python's ipaddress module.
        if addr.is_loopback:
            return str(addr)
        raise NetworkPolicyError(
            f"Connection blocked: loopback origin '{host}' resolved to non-loopback address '{ip}'."
        )
    private_allowed = origin.startswith("https://") and origin in policy.effective_private_origins()
    if (
        addr.is_link_local
        or addr.is_unspecified
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_loopback
        or not (addr.is_global or private_allowed)
    ):
        raise NetworkPolicyError(
            f"Connection blocked: host '{host}' resolved to private/non-global address '{ip}'."
        )
    return str(addr)


def validate_http_target(url: str, *, policy: OutboundNetworkPolicy) -> str:
    """Offline validation for parsed targets; hostnames must still be checked at dial time."""
    origin = policy.validate_origin(url)
    host = urlsplit(origin).hostname
    assert host
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return origin
    _validate_ip(host, host, origin, policy)
    return origin


async def resolve_and_validate_host(
    host: str,
    port: int,
    *,
    scheme: str,
    policy: OutboundNetworkPolicy,
    connect_timeout: float | None = None,
) -> tuple[str, ...]:
    authority = f"[{host}]" if ":" in host else host
    origin = policy.validate_origin(f"{scheme}://{authority}:{port}")
    try:
        async with asyncio.timeout(connect_timeout):
            infos = await asyncio.get_running_loop().getaddrinfo(
                host, port, type=socket.SOCK_STREAM
            )
    except TimeoutError as exc:
        raise httpx2.ConnectTimeout(f"Connection timed out resolving '{host}:{port}'") from exc
    except OSError as exc:
        raise NetworkPolicyError(
            f"Connection blocked: could not resolve host '{host}': {exc}"
        ) from exc

    addresses = tuple(dict.fromkeys(str(info[4][0]) for info in infos))
    if not addresses:
        raise NetworkPolicyError(f"Connection blocked: host '{host}' resolved to no IP addresses.")
    return tuple(_validate_ip(ip, host, origin, policy) for ip in addresses)


async def inspect_private_origin(
    url: str,
    configured_private_origins: Iterable[str] = (),
) -> PrivateOriginNotice | None:
    """Inspect a typed origin for a warning; this never authorizes a later dial."""
    origin = normalize_http_origin(url)
    parsed = urlsplit(origin)
    host = parsed.hostname
    if not host or parsed.scheme != "https" or is_loopback_hostname(host):
        return None
    if origin in {normalize_private_https_origin(o) for o in configured_private_origins}:
        return None
    addresses = await resolve_and_validate_host(
        host,
        parsed.port or 443,
        scheme="https",
        connect_timeout=30,
        policy=OutboundNetworkPolicy(allowed_private_origins=frozenset({origin})),
    )
    private = tuple(ip for ip in addresses if not ipaddress.ip_address(ip).is_global)
    return PrivateOriginNotice(origin, host, private) if private else None
