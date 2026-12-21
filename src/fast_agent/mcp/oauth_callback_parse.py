"""Pure OAuth callback URL parsing and validation helpers.

Kept lightweight so UI sheets can validate pasted callback URLs without importing
the full OAuth client or HTTP transport stack.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse, urlsplit

from fast_agent.utils.links import parse_link_uri


@dataclass(frozen=True)
class OAuthCallbackParams:
    """The authorization response in a callback URL."""

    code: str
    state: str | None = None
    iss: str | None = None


@dataclass(frozen=True)
class SafeHttpUrlInfo:
    """Validated ``http://`` or ``https://`` URL metadata for safe browser opening and display."""

    url: str
    scheme: str
    host: str
    display_host: str


def parse_safe_http_url(url: str | None) -> SafeHttpUrlInfo | None:
    """Validate ``url`` as an ``http://`` or ``https://`` link with a valid host and port.

    Returns ``None`` on empty input, non-HTTP(S) schemes, missing hostnames, malformed
    bracketed IPv6 hosts, or out-of-range ports. Non-ASCII hostnames include their
    IDNA/punycode form in ``display_host`` to mitigate homograph spoofing.
    """
    if not url or not isinstance(url, str):
        return None
    parsed = parse_link_uri(url)
    if parsed is None or parsed.scheme not in ("http", "https"):
        return None
    host = parsed.hostname
    if not host:
        return None
    if not host.isascii():
        try:
            puny = host.encode("idna").decode("ascii")
        except UnicodeError:
            display_host = host
        else:
            display_host = f"{host} ({puny})" if puny != host else host
    else:
        display_host = host
    return SafeHttpUrlInfo(url=url, scheme=parsed.scheme, host=host, display_host=display_host)


def extract_oauth_callback_params(callback_url: str) -> OAuthCallbackParams:
    """Parse ``code``, ``state``, and ``iss`` from a pasted OAuth callback URL."""
    try:
        parsed = urlparse(callback_url.strip())
        _ = parsed.port
    except ValueError as exc:
        raise RuntimeError(f"Invalid callback URL ({exc})") from exc
    params = parse_qs(parsed.query)
    oauth_error = params.get("error", [None])[0]
    if oauth_error:
        desc = params.get("error_description", [None])[0]
        detail = f"{oauth_error}: {desc}" if desc else oauth_error
        raise RuntimeError(f"OAuth provider returned error ({detail})")
    code = params.get("code", [None])[0]
    if not code:
        raise RuntimeError("Callback URL missing authorization code")
    return OAuthCallbackParams(
        code=code,
        state=params.get("state", [None])[0],
        iss=params.get("iss", [None])[0],
    )


def _normalized_port(scheme: str, port: int | None) -> int | None:
    if port is not None:
        return port
    if scheme == "http":
        return 80
    if scheme == "https":
        return 443
    return None


def _normalized_host(hostname: str | None) -> str:
    host = (hostname or "").lower()
    if host in ("127.0.0.1", "::1"):
        return "localhost"
    return host


def callback_uri_matches_expected(callback_url: str, expected_redirect_uri: str) -> bool:
    """Return True if ``callback_url`` matches ``expected_redirect_uri`` scheme/host/port/path."""
    try:
        # Keep semicolon parameters in the path when matching the redirect.
        actual = urlsplit(callback_url.strip())
        expected = urlsplit(expected_redirect_uri.strip())
        actual_port = actual.port
        expected_port = expected.port
    except ValueError:
        return False
    if not actual.scheme or not expected.scheme:
        return False
    return (
        actual.scheme.lower() == expected.scheme.lower()
        and _normalized_host(actual.hostname) == _normalized_host(expected.hostname)
        and _normalized_port(actual.scheme.lower(), actual_port)
        == _normalized_port(expected.scheme.lower(), expected_port)
        and (actual.path or "/") == (expected.path or "/")
    )


_extract_oauth_callback_params = extract_oauth_callback_params

__all__ = [
    "OAuthCallbackParams",
    "SafeHttpUrlInfo",
    "_extract_oauth_callback_params",
    "callback_uri_matches_expected",
    "extract_oauth_callback_params",
    "parse_safe_http_url",
]
