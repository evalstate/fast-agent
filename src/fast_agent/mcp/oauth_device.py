"""RFC 8628 for public MCP clients, using SDK discovery and token storage."""

from __future__ import annotations

import json
import re
import time
from asyncio import sleep
from dataclasses import dataclass, field
from typing import Any

import httpx2 as httpx
from mcp.client.oauth import (
    AuthorizationFailedError,
    Discovery,
    OAuthError,
    RegisteredClient,
    Tokens,
)

_DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"


def _endpoint(origin: httpx.URL, value: object) -> str:
    # Device authorization adds endpoints outside the SDK's URL checks. Support
    # only same-origin deployments, HTTPS or an explicitly configured loopback.
    if isinstance(value, str) and value.isascii() and value.isprintable() and "\\" not in value:
        url = httpx.URL(value)
        if (
            (url.scheme, url.host, url.port) == (origin.scheme, origin.host, origin.port)
            and not url.userinfo
            and not url.fragment
            and (
                url.scheme == "https"
                or (url.scheme == "http" and url.host in ("127.0.0.1", "localhost", "::1"))
            )
        ):
            return str(url)
    raise OAuthError("Unsafe or missing device authorization endpoint")


def supports_device_grant(server_url: str, discovery: Discovery) -> bool:
    """Choose the browser flow unless a public, same-origin grant is advertised."""
    server = discovery.authorization_server
    metadata = server.model_dump()
    grants = metadata.get("grant_types_supported")
    if grants is not None and (
        not isinstance(grants, (list, tuple)) or _DEVICE_GRANT not in grants
    ):
        return False
    methods = server.token_endpoint_auth_methods_supported
    if methods and "none" not in methods:
        return False
    origin = httpx.URL(server_url)
    try:
        for url in (
            server.issuer,
            server.token_endpoint,
            metadata.get("device_authorization_endpoint"),
        ):
            _endpoint(origin, url)
    except (OAuthError, httpx.InvalidURL):
        return False
    return True


class DeviceGrantUnsupported(OAuthError):
    """Device setup failed before the user was asked to approve a code."""


def _string(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise OAuthError("Invalid device authorization response")
    return value


def _seconds(value: object) -> int:
    if type(value) is not int or not 0 < value <= 2**31 - 1:
        raise OAuthError("Invalid device authorization lifetime or interval")
    return value


async def _post(
    http: httpx.AsyncClient,
    url: str,
    *,
    data: dict[str, str] | None = None,
    registration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    async with http.stream(
        "POST",
        url,
        data=data,
        json=registration,
        follow_redirects=False,
        headers={"Accept": "application/json", "Accept-Encoding": "identity"},
    ) as response:
        if response.status_code not in (200, 201, 400, 401, 403):
            raise OAuthError(f"Device authorization failed (HTTP {response.status_code})")
        body = bytearray()
        async for chunk in response.aiter_bytes():
            body.extend(chunk)
            if len(body) > 65536:
                raise OAuthError("Device authorization response too large")
    try:
        result = json.loads(body)
    except (ValueError, RecursionError):
        raise OAuthError("Invalid device authorization response") from None
    if not isinstance(result, dict) or (response.is_error and not result.get("error")):
        raise OAuthError("Invalid device authorization response")
    if result.get("error") == "access_denied":
        raise AuthorizationFailedError("Device authorization denied")
    return result


@dataclass(frozen=True, slots=True)
class DeviceGrant:
    discovery: Discovery
    client: RegisteredClient
    scopes: tuple[str, ...]
    user_code: str = field(repr=False)
    verification_uri: str
    link: str = field(repr=False)
    device_code: str = field(repr=False)
    expires_in: int
    interval: int

    async def poll(self, http: httpx.AsyncClient) -> Tokens:
        server = self.discovery.authorization_server
        form = {
            "client_id": self.client.client_id,
            "grant_type": _DEVICE_GRANT,
            "resource": self.discovery.resource,
            "device_code": self.device_code,
        }
        interval = self.interval
        while True:
            await sleep(interval)
            try:
                response = await _post(http, server.token_endpoint, data=form)
            except (httpx.TimeoutException, httpx.ConnectError):
                interval *= 2
                continue
            error = response.get("error")
            if error == "authorization_pending":
                continue
            if error == "slow_down":
                interval += 5
                continue
            if error == "expired_token":
                raise TimeoutError
            if error or _string(response, "token_type").lower() != "bearer":
                raise AuthorizationFailedError("Device authorization failed")
            ttl = response.get("expires_in")
            try:
                return Tokens(
                    access_token=_string(response, "access_token"),
                    refresh_token=response.get("refresh_token"),
                    expires_at=time.time() + _seconds(ttl) if ttl is not None else None,
                    scopes=tuple(_string(response, "scope").split())
                    if "scope" in response
                    else self.scopes,
                    requested_scopes=self.scopes,
                    authorization_server=server,
                    resource=self.discovery.resource,
                    client=self.client,
                )
            except ValueError:
                # Pydantic errors can include the token.
                raise OAuthError("Invalid device authorization token") from None


async def start_device_grant(
    http: httpx.AsyncClient,
    server_url: str,
    discovery: Discovery,
    scopes: tuple[str, ...],
    client: RegisteredClient | None,
) -> DeviceGrant:
    # Device support is optional. Fall back to PKCE only during negotiation,
    # never on explicit denial or after a code has been presented.
    try:
        return await _negotiate_device_grant(http, server_url, discovery, scopes, client)
    except AuthorizationFailedError:
        raise
    except (OAuthError, httpx.HTTPError, httpx.InvalidURL, ValueError):
        raise DeviceGrantUnsupported("Device authorization unavailable") from None


async def _negotiate_device_grant(
    http: httpx.AsyncClient,
    server_url: str,
    discovery: Discovery,
    scopes: tuple[str, ...],
    client: RegisteredClient | None,
) -> DeviceGrant:
    server = discovery.authorization_server
    origin = httpx.URL(server_url)
    _endpoint(origin, server.issuer)
    _endpoint(origin, server.token_endpoint)
    device = _endpoint(origin, server.model_dump().get("device_authorization_endpoint"))
    if client is None:
        client = await _register_device_client(http, origin, discovery)
    form = {"client_id": client.client_id, "resource": discovery.resource}
    if scopes:
        form["scope"] = " ".join(scopes)
    data = await _post(http, device, data=form)
    code = _string(data, "user_code")
    if "error" in data or not re.fullmatch(r"[A-Za-z0-9 -]{4,32}", code):
        raise OAuthError("Invalid device authorization response")
    uri = _endpoint(origin, data.get("verification_uri"))
    return DeviceGrant(
        discovery,
        client,
        scopes,
        code,
        uri,
        _endpoint(origin, data.get("verification_uri_complete", uri)),
        _string(data, "device_code"),
        _seconds(data.get("expires_in")),
        _seconds(data.get("interval", 5)),
    )


async def _register_device_client(
    http: httpx.AsyncClient, origin: httpx.URL, discovery: Discovery
) -> RegisteredClient:
    server = discovery.authorization_server
    registration = _endpoint(origin, server.registration_endpoint)
    info = await _post(
        http,
        registration,
        registration={
            "client_name": "fast-agent",
            "token_endpoint_auth_method": "none",
            "grant_types": [_DEVICE_GRANT],
        },
    )
    if "error" in info or info.get("token_endpoint_auth_method", "none") != "none":
        raise OAuthError("Device authorization requires public client registration")
    return RegisteredClient(
        issuer=server.issuer,
        client_id=_string(info, "client_id"),
        token_endpoint_auth_method="none",
        kind="dynamic",
    )
