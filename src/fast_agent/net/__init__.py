"""Shared outbound network policy, pinned transport and bounded document retrieval."""

from fast_agent.net.dns import (
    inspect_private_origin,
    resolve_and_validate_host,
    validate_http_target,
)
from fast_agent.net.fetch import (
    DOCUMENT_FETCH_LIMITS,
    MAX_UNPACKED_SKILL_BYTES,
    SKILL_ARCHIVE_FETCH_LIMITS,
    BoundedFetchLimits,
    FetchedDocument,
    FetchError,
    compute_sha256_digest,
    fetch_document,
    fetch_optional_document,
    post_json_document,
    reject_inline_digest,
    verify_digest,
)
from fast_agent.net.policy import (
    CallerAuthority,
    NetworkPolicyError,
    OutboundNetworkPolicy,
    PrivateOriginNotice,
    is_loopback_hostname,
    normalize_allowed_local_origins,
    normalize_http_origin,
    normalize_private_https_origin,
)
from fast_agent.net.transport import PinnedAsyncNetworkBackend, SafeAsyncHTTPTransport

__all__ = [
    "BoundedFetchLimits",
    "CallerAuthority",
    "DOCUMENT_FETCH_LIMITS",
    "FetchError",
    "FetchedDocument",
    "MAX_UNPACKED_SKILL_BYTES",
    "NetworkPolicyError",
    "OutboundNetworkPolicy",
    "PinnedAsyncNetworkBackend",
    "PrivateOriginNotice",
    "SKILL_ARCHIVE_FETCH_LIMITS",
    "SafeAsyncHTTPTransport",
    "compute_sha256_digest",
    "fetch_document",
    "fetch_optional_document",
    "inspect_private_origin",
    "is_loopback_hostname",
    "normalize_allowed_local_origins",
    "normalize_http_origin",
    "normalize_private_https_origin",
    "post_json_document",
    "reject_inline_digest",
    "resolve_and_validate_host",
    "validate_http_target",
    "verify_digest",
]
