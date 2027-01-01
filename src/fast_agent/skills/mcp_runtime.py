"""Verified runtime manager for Skills over MCP (SEP-2640)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import re
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Final, Literal, Protocol
from urllib.parse import quote, unquote, urlsplit

from mcp_types import BlobResourceContents, ServerCapabilities, TextResourceContents

from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.skills_extension import (
    explicit_ttl_ms,
    result_cache_scope,
    server_supports_directory_read,
    server_supports_mcp_skills,
)
from fast_agent.skills.mcp_registry import (
    MAX_LIST_PAGES,
    MAX_RESOURCE_BYTES,
    MAX_RESOURCE_PATH_LENGTH,
    McpRegistrySkill,
    McpSkillRegistry,
    _canonical_frontmatter,
    _is_portable_path_segment,
    _registry_skill,
    _resource_relative_path,
    _skill_root,
    _split_safe_uri,
    clean_verified_markdown,
    verify_skill_markdown,
)

if TYPE_CHECKING:
    from mcp.client import CacheMode
    from mcp_types import ReadResourceResult

    from fast_agent.mcp.skills_extension import (
        GetSkillResult,
        ReadResourceDirectoryResult,
        SkillResource,
    )

logger = get_logger(__name__)

MIN_TTL_REVALIDATE_SECONDS: Final[float] = 5.0
MAX_VERIFIED_CACHE_BYTES: Final[int] = 32 * 1_048_576
MAX_SINGLE_CACHED_RESOURCE_BYTES: Final[int] = 8 * 1_048_576
DEFAULT_READ_MAX_BYTES: Final[int] = 131_072
MIN_READ_MAX_BYTES: Final[int] = 1_024
MAX_READ_MAX_BYTES: Final[int] = 524_288
MAX_EMBEDDED_BINARY_BYTES: Final[int] = 20 * 1_048_576

_ENCODED_SEPARATOR_RE = re.compile(r"%(?:2f|5c)", re.IGNORECASE)
_TEXT_APPLICATION_MIME_TYPES: Final[frozenset[str]] = frozenset(
    {
        "application/json",
        "application/xml",
        "application/yaml",
        "application/x-yaml",
        "application/javascript",
        "application/ecmascript",
        "application/toml",
        "application/x-sh",
        "application/x-python",
        "application/sql",
        "application/graphql",
    }
)


class McpSkillError(RuntimeError):
    """Base error for runtime MCP skill operations."""


class McpSkillDriftError(McpSkillError):
    """Raised when a server's skill content disagrees with the held manifest even after refresh."""


class _VerificationMismatchError(Exception):
    """Internal verification failure eligible for stale-cache retry and drift recovery."""


class McpSkillRuntimeAggregatorProtocol(Protocol):
    """Minimal aggregator surface required by ``McpSkillRuntimeManager``."""

    @property
    def server_names(self) -> list[str]: ...

    _mcp_skill_registries: dict[str, McpSkillRegistry]

    def _resolve_server_key(self, server_name: str) -> str: ...

    def server_display_name(self, server_name: str) -> str: ...

    def cached_capabilities(self, server_name: str) -> ServerCapabilities | None: ...

    async def get_capabilities(self, server_name: str) -> ServerCapabilities | None: ...

    async def _scan_mcp_skill_registry(
        self,
        server_name: str,
        *,
        cache_mode: "CacheMode" = "use",
    ) -> McpSkillRegistry | None: ...

    async def get_skill(self, uri: str, server_name: str) -> "GetSkillResult": ...

    async def get_resource(
        self,
        resource_uri: str,
        server_name: str | None = None,
        *,
        cache_mode: "CacheMode" = "use",
    ) -> "ReadResourceResult": ...

    async def read_directory(
        self,
        uri: str,
        *,
        server_name: str | None = None,
        cursor: str | None = None,
    ) -> "ReadResourceDirectoryResult": ...

    def skills_capable_servers(self) -> frozenset[str]: ...


@dataclass(frozen=True, slots=True)
class CachedSkillEntry:
    skill: McpRegistrySkill
    fetched_at: float
    ttl_ms: int | None
    cache_scope: Literal["public", "private"]


@dataclass(frozen=True, slots=True)
class ActiveMcpSkill:
    """Acting-window pin (SEP-2640): held from SKILL.md load until eviction/refresh."""

    skill: McpRegistrySkill
    activated_at: float
    approved_revision: str | None


@dataclass(frozen=True, slots=True)
class VerifiedSkillResource:
    uri: str
    digest: str
    mime_type: str | None
    raw_bytes: bytes


@dataclass(frozen=True, slots=True)
class McpSkillReadResult:
    server_key: str
    server_display_name: str
    skill: McpRegistrySkill
    resource_uri: str
    relative_path: str | None
    is_skill_md: bool
    manifest_kind: Literal["static", "dynamic"]
    revision: str | None
    directory_read: bool
    digest: str
    mime_type: str | None
    total_bytes: int
    content_kind: Literal["text", "image", "audio", "binary"]
    text: str | None = None
    raw_bytes: bytes | None = None
    offset: int = 0
    returned_bytes: int = 0
    next_offset: int | None = None
    truncated: bool = False
    stripped_frontmatter_fields: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class McpSkillFileEntry:
    name: str
    path: str
    uri: str
    kind: Literal["file", "directory"]
    size: int | None = None


@dataclass(frozen=True, slots=True)
class McpSkillListFilesResult:
    server_key: str
    server_display_name: str
    skill_uri: str
    path: str | None
    manifest_kind: Literal["static", "dynamic"]
    entries: tuple[McpSkillFileEntry, ...]


@dataclass(frozen=True, slots=True)
class McpSkillListSkillsResult:
    server_key: str
    server_display_name: str
    directory_read: bool
    skills: tuple[McpRegistrySkill, ...]
    # The latest skills/list failed; ``skills`` may hold an earlier successful listing.
    list_failed: bool = False


def _is_expired(fetched_at: float, ttl_ms: int | None, *, now: float) -> bool:
    if ttl_ms is None:
        return False
    interval = max(ttl_ms / 1000.0, MIN_TTL_REVALIDATE_SECONDS)
    return now >= fetched_at + interval


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _normalize_path_key(relative_path: str) -> str:
    return unicodedata.normalize("NFC", relative_path).casefold()


def _normalize_relative_subpath(raw_path: str, *, allow_trailing_slash: bool = False) -> str:
    if not isinstance(raw_path, str):
        raise McpSkillError("Path must be a string.")
    stripped = raw_path.split("#", 1)[0]
    if allow_trailing_slash:
        stripped = stripped.rstrip("/")
    if not stripped:
        raise McpSkillError("Path must not be empty.")
    if "?" in stripped or "\\" in stripped or _has_control_chars(stripped):
        raise McpSkillError(f"Unsafe skill path: {raw_path!r}")
    if _ENCODED_SEPARATOR_RE.search(stripped):
        raise McpSkillError(f"Encoded path separators are not allowed: {raw_path!r}")
    if stripped.startswith("/"):
        raise McpSkillError(f"Absolute paths are not allowed inside a skill: {raw_path!r}")
    while stripped.startswith("./"):
        stripped = stripped[2:]
    if not stripped or stripped == ".":
        raise McpSkillError(f"Invalid relative skill path: {raw_path!r}")

    decoded = unquote(stripped)
    if len(decoded) > MAX_RESOURCE_PATH_LENGTH:
        raise McpSkillError("Skill path exceeds maximum length.")
    if "\\" in decoded or _has_control_chars(decoded):
        raise McpSkillError(f"Unsafe skill path: {raw_path!r}")
    parts = decoded.split("/")
    if any(not _is_portable_path_segment(part) for part in parts):
        raise McpSkillError(f"Unsafe skill path segment: {raw_path!r}")
    posix = PurePosixPath(*parts)
    if posix.is_absolute() or ".." in posix.parts:
        raise McpSkillError(f"Path traversal is not allowed: {raw_path!r}")
    return posix.as_posix()


def _join_root_uri(root: tuple[str, str, str], relative_path: str | None) -> str:
    scheme, netloc, root_path = root
    base = f"{scheme}://{netloc}{root_path}".rstrip("/")
    if not relative_path:
        return base
    encoded = "/".join(quote(segment, safe="-._~") for segment in relative_path.split("/"))
    return f"{base}/{encoded}"


def resolve_mcp_skill_target(
    skill: McpRegistrySkill,
    path: str | None,
) -> tuple[str | None, str | None, "SkillResource | None"]:
    """Resolve ``(skill, path)`` into ``(target_uri, relative_path, expected_resource)``.

    For static manifests, returns ``target_uri=None`` when a valid in-root ``path`` is not
    listed in ``skill.resources`` (allowing the caller to handle manifest drift without
    issuing ``resources/read``).
    """
    root = _skill_root(skill.uri, skill.name)

    if path is None:
        if skill.resources == "dynamic":
            return skill.uri, None, None
        for resource in skill.resources:
            if resource.uri == skill.uri:
                return resource.uri, None, resource
        return None, None, None

    if not isinstance(path, str) or not path.strip():
        raise McpSkillError("Parameter 'path' must be a non-empty string when provided.")

    raw_target = path.split("#", 1)[0]
    if not raw_target:
        raise McpSkillError(f"Invalid empty skill path: {path!r}")
    if "?" in raw_target or "\\" in raw_target or _has_control_chars(raw_target):
        raise McpSkillError(f"Unsafe skill path: {path!r}")
    if _ENCODED_SEPARATOR_RE.search(raw_target):
        raise McpSkillError(f"Encoded path separators are not allowed: {path!r}")

    parsed_target = urlsplit(raw_target)
    if parsed_target.scheme:
        try:
            relative_path = _resource_relative_path(raw_target, root)
        except ValueError as exc:
            raise McpSkillError(f"Invalid skill target URI {path!r}: {exc}") from exc
        dynamic_uri = raw_target
    else:
        relative_path = _normalize_relative_subpath(raw_target)
        dynamic_uri = _join_root_uri(root, relative_path)

    if skill.resources == "dynamic":
        return dynamic_uri, relative_path, None

    target_key = _normalize_path_key(relative_path)
    for resource in skill.resources:
        resource_rel = _resource_relative_path(resource.uri, root)
        if _normalize_path_key(resource_rel) == target_key:
            return resource.uri, resource_rel, resource

    return None, relative_path, None


def _classify_content(
    raw_bytes: bytes,
    mime_type: str | None,
    *,
    is_skill_md: bool,
) -> Literal["text", "image", "audio", "binary"]:
    if is_skill_md:
        return "text"
    normalized_mime = mime_type.split(";", 1)[0].strip().lower() if mime_type else None
    if normalized_mime:
        if normalized_mime.startswith("image/"):
            return "image"
        if normalized_mime.startswith("audio/"):
            return "audio"
        is_declared_text = (
            normalized_mime.startswith("text/")
            or normalized_mime in _TEXT_APPLICATION_MIME_TYPES
            or normalized_mime.endswith(("+json", "+xml", "+yaml"))
        )
        if not is_declared_text:
            return "binary"
    if b"\x00" in raw_bytes:
        return "binary"
    try:
        raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "binary"
    return "text"


def slice_utf8_bytes(
    data: bytes,
    *,
    offset: int = 0,
    max_bytes: int = DEFAULT_READ_MAX_BYTES,
) -> tuple[str, int, int | None, bool]:
    """Slice UTF-8 ``data`` on valid codepoint boundaries without splitting multi-byte chars."""
    if offset < 0:
        raise McpSkillError("Parameter 'offset' must be >= 0.")
    if max_bytes < 1:
        raise McpSkillError("Parameter 'max_bytes' must be >= 1.")

    total = len(data)
    if offset >= total:
        return "", 0, None, False

    start = offset
    while start < total and (data[start] & 0xC0) == 0x80:
        start += 1
    if start >= total:
        return "", 0, None, False

    end = min(start + max_bytes, total)
    if end < total:
        while end > start and (data[end] & 0xC0) == 0x80:
            end -= 1
        if end == start:
            end = start + 1
            while end < total and (data[end] & 0xC0) == 0x80:
                end += 1

    text = data[start:end].decode("utf-8")
    returned_bytes = end - start
    truncated = end < total
    next_offset = end if truncated else None
    return text, returned_bytes, next_offset, truncated


def _extract_resource_payload(
    result: "ReadResourceResult",
    requested_uri: str,
) -> tuple[bytes, str | None]:
    if len(result.contents) != 1:
        raise _VerificationMismatchError(
            f"MCP resource returned ambiguous content ({len(result.contents)} items): {requested_uri}"
        )
    item = result.contents[0]
    if str(item.uri) != requested_uri:
        raise _VerificationMismatchError(
            f"MCP resource returned content for wrong URI {str(item.uri)!r} (expected {requested_uri!r})"
        )
    if isinstance(item, TextResourceContents):
        raw_bytes = item.text.encode("utf-8")
        mime_type = item.mime_type
    elif isinstance(item, BlobResourceContents):
        if len(item.blob) > ((MAX_RESOURCE_BYTES + 2) // 3) * 4:
            raise _VerificationMismatchError(f"MCP resource exceeds 16 MiB limit: {requested_uri}")
        try:
            raw_bytes = base64.b64decode(item.blob, validate=True)
        except Exception as exc:
            raise _VerificationMismatchError(
                f"MCP resource returned invalid base64 blob: {requested_uri}"
            ) from exc
        mime_type = item.mime_type
    else:
        raise _VerificationMismatchError(
            f"MCP resource returned unsupported content type: {requested_uri}"
        )

    if len(raw_bytes) > MAX_RESOURCE_BYTES:
        raise _VerificationMismatchError(
            f"MCP resource exceeds 16 MiB limit ({len(raw_bytes)} bytes): {requested_uri}"
        )
    return raw_bytes, mime_type


def _verify_skill_md_bytes(skill: McpRegistrySkill, raw_bytes: bytes) -> str:
    try:
        return verify_skill_markdown(skill, raw_bytes)
    except ValueError as exc:
        raise _VerificationMismatchError(str(exc)) from exc


class McpSkillRuntimeManager:
    """Manages runtime SEP-2640 skill discovery freshness, acting windows, and verified reads."""

    def __init__(self, aggregator: McpSkillRuntimeAggregatorProtocol) -> None:
        self._aggregator = aggregator
        self._entries_by_uri: dict[tuple[str, str], CachedSkillEntry] = {}
        self._active_skills: dict[tuple[str, str], ActiveMcpSkill] = {}
        self._verified_bytes: OrderedDict[tuple[str, str, str], VerifiedSkillResource] = (
            OrderedDict()
        )
        self._verified_bytes_total = 0
        self._cached_skill_md: dict[tuple[str, str], str] = {}
        self._stale_servers: set[str] = set()
        self._retry_after: dict[str, float] = {}
        # Bumped on every invalidation so late responses cannot overwrite newer state.
        self._generations: dict[str, int] = {}
        # One skills/list scan per server at a time, so results land in request order.
        self._scan_locks: dict[str, asyncio.Lock] = {}
        # Bumped on detach/reattach; work queued or in flight for the old server is dropped.
        self._attachment_epochs: dict[str, int] = {}
        self._preview_requests: dict[tuple[str, str], object] = {}

    def _generation(self, server_key: str) -> int:
        return self._generations.get(server_key, 0)

    def _invalidate(self, server_key: str) -> None:
        self._generations[server_key] = self._generation(server_key) + 1

    def _server_skills_policy(self, server_key: str) -> bool | Literal["static_only"]:
        policy_fn = getattr(self._aggregator, "runtime_skills_policy", None)
        if callable(policy_fn):
            policy = policy_fn(server_key)
            if policy is False or policy == "static_only":
                return policy
        return True

    def _is_skills_capable_key(self, server_key: str) -> bool:
        if self._server_skills_policy(server_key) is False:
            return False
        if server_key in self._aggregator._mcp_skill_registries:
            return True
        caps = self._aggregator.cached_capabilities(server_key)
        return caps is not None and caps.resources is not None and server_supports_mcp_skills(caps)

    async def _resolve_skills_server(self, server: str) -> str:
        if not isinstance(server, str) or not server.strip():
            raise McpSkillError("Parameter 'server' is required and must be a non-empty string.")
        # An exact configured name wins: server names may carry surrounding whitespace.
        name = server if server in self._aggregator.server_names else server.strip()
        server_key = self._aggregator._resolve_server_key(name)
        if server_key not in self._aggregator.server_names:
            raise McpSkillError(f"MCP server '{server}' is not attached.")
        display = self._aggregator.server_display_name(server_key)
        if self._server_skills_policy(server_key) is False:
            raise McpSkillError(f"Runtime MCP skills are disabled for server '{display}'.")
        if self._is_skills_capable_key(server_key):
            return server_key
        caps = await self._aggregator.get_capabilities(server_key)
        if caps is not None and caps.resources is not None and server_supports_mcp_skills(caps):
            return server_key
        if caps is None:
            raise McpSkillError(f"MCP server '{display}' is unavailable.")
        raise McpSkillError(
            f"MCP server '{display}' does not support the MCP Skills + Resources extensions."
        )

    async def _server_supports_directory_read(self, server_key: str) -> bool:
        registry = self._aggregator._mcp_skill_registries.get(server_key)
        if registry is not None and registry.directory_read:
            return True
        caps = self._aggregator.cached_capabilities(server_key)
        if caps is None:
            caps = await self._aggregator.get_capabilities(server_key)
        return server_supports_directory_read(caps)

    def mark_stale(self, server_name: str) -> None:
        """Mark a server's skill registry stale so the next turn/list refreshes lazily."""
        server_key = self._aggregator._resolve_server_key(server_name)
        if self._is_skills_capable_key(server_key):
            self._invalidate(server_key)
            self._stale_servers.add(server_key)

    def on_registry_refreshed(self, server_name: str) -> None:
        """Clear non-active ad-hoc entries after a server registry refresh (keeps active windows)."""
        server_key = self._aggregator._resolve_server_key(server_name)
        self._invalidate(server_key)
        self._stale_servers.discard(server_key)
        self._retry_after.pop(server_key, None)
        stale_keys = [
            key
            for key in self._entries_by_uri
            if key[0] == server_key and key not in self._active_skills
        ]
        for key in stale_keys:
            self._entries_by_uri.pop(key, None)
        # Previews re-fetch after a refresh; active skills keep the text the model loaded.
        for key in [k for k in self._cached_skill_md if k[0] == server_key]:
            if key not in self._active_skills:
                self._cached_skill_md.pop(key)

    def clear_server(self, server_name: str) -> None:
        """Purge all cached entries, active windows, and verified bytes for a detached server."""
        server_key = self._aggregator._resolve_server_key(server_name)
        self._invalidate(server_key)
        self._attachment_epochs[server_key] = self._attachment_epochs.get(server_key, 0) + 1
        self._stale_servers.discard(server_key)
        self._retry_after.pop(server_key, None)
        for key in [k for k in self._entries_by_uri if k[0] == server_key]:
            self._entries_by_uri.pop(key, None)
        for key in [k for k in self._active_skills if k[0] == server_key]:
            self._active_skills.pop(key, None)
        for key in [k for k in self._cached_skill_md if k[0] == server_key]:
            self._cached_skill_md.pop(key, None)
        for cache_key in [k for k in self._verified_bytes if k[0] == server_key]:
            removed = self._verified_bytes.pop(cache_key)
            self._verified_bytes_total -= len(removed.raw_bytes)
        if self._verified_bytes_total < 0:
            self._verified_bytes_total = 0

    def clear_active_windows(self) -> None:
        """Close all acting windows (e.g. on conversation reset)."""
        # The loaded text may predate a refresh that the active window shielded it from.
        for key in self._active_skills:
            self._cached_skill_md.pop(key, None)
            self._entries_by_uri.pop(key, None)
        self._active_skills.clear()

    def clear_all(self) -> None:
        """Purge all runtime skill state across all servers."""
        for server_key in self._aggregator.server_names:
            self._invalidate(server_key)
            self._attachment_epochs[server_key] = self._attachment_epochs.get(server_key, 0) + 1
        self._stale_servers.clear()
        self._retry_after.clear()
        self._entries_by_uri.clear()
        self._active_skills.clear()
        self._verified_bytes.clear()
        self._verified_bytes_total = 0
        self._cached_skill_md.clear()

    def active_mcp_skills(self) -> tuple[ActiveMcpSkill, ...]:
        """Return currently pinned Acting Window skills."""
        return tuple(self._active_skills.values())

    def is_skill_active(self, server_name: str, skill_uri: str) -> bool:
        """Return True when ``skill_uri`` on ``server_name`` has been activated in this session."""
        server_key = self._aggregator._resolve_server_key(server_name)
        return (server_key, skill_uri) in self._active_skills

    def cached_skill_markdown(self, server_name: str, skill_uri: str) -> str | None:
        """Return already-verified ``SKILL.md`` text without issuing any RPC."""
        server_key = self._aggregator._resolve_server_key(server_name)
        return self._cached_skill_md.get((server_key, skill_uri))

    async def preview_skill_markdown(self, server_name: str, skill_uri: str) -> str:
        """Fetch and verify ``SKILL.md`` on explicit user request without activating the skill for the LLM."""
        server_key = await self._resolve_skills_server(server_name)
        display_name = self._aggregator.server_display_name(server_key)
        cached = self._cached_skill_md.get((server_key, skill_uri))
        if cached is not None:
            return cached
        generation = self._generation(server_key)
        request = self._preview_requests[(server_key, skill_uri)] = object()
        skill = await self._resolve_skill_entry(
            server_key,
            skill_uri,
            use_acting_pin=False,
        )
        self._enforce_dynamic_policy(server_key, display_name=display_name, skill=skill)
        target_uri, _, expected_resource = resolve_mcp_skill_target(skill, None)
        if target_uri is None:
            raise McpSkillError(f"Skill '{skill.uri}' is not available on server '{display_name}'.")
        verified, verified_text = await self._fetch_and_verify_resource(
            server_key,
            display_name=display_name,
            skill=skill,
            target_uri=target_uri,
            expected_resource=expected_resource,
            is_skill_md=True,
            # Browsing must never revoke what the model has loaded.
            recover_drift=False,
        )
        text = (
            verified_text
            if verified_text is not None
            else verified.raw_bytes.decode("utf-8", errors="replace")
        )
        key = (server_key, skill.uri)
        # A refresh or model activation while fetching supersedes this preview.
        if key in self._active_skills:
            return self._cached_skill_md.get(key, text)
        # So does a later preview of the same skill.
        if (
            generation == self._generation(server_key)
            and self._preview_requests[(server_key, skill_uri)] is request
        ):
            self._cached_skill_md[key] = text
        return text

    async def ensure_fresh_registries(self, server_name: str | None = None) -> None:
        """Refresh any stale or TTL-expired skill registries via ``skills/list`` (0 resource reads)."""
        if server_name is not None:
            server_keys = [await self._resolve_skills_server(server_name)]
        else:
            server_keys = [
                key for key in self._aggregator.server_names if self._is_skills_capable_key(key)
            ]

        # Read before queueing on any lock, so a detach while waiting is noticed.
        epochs = {key: self._attachment_epochs.get(key, 0) for key in server_keys}
        for server_key in server_keys:
            async with self._scan_locks.setdefault(server_key, asyncio.Lock()):
                await self._refresh_registry_if_due(
                    server_key, forced=server_name is not None, epoch=epochs[server_key]
                )

    def _is_same_attachment(self, server_key: str, epoch: int) -> bool:
        return (
            server_key in self._aggregator.server_names
            and self._attachment_epochs.get(server_key, 0) == epoch
        )

    async def _refresh_registry_if_due(self, server_key: str, *, forced: bool, epoch: int) -> None:
        if not self._is_same_attachment(server_key, epoch):
            return
        now = time.monotonic()
        registry = self._aggregator._mcp_skill_registries.get(server_key)
        retry_at = self._retry_after.get(server_key)
        if not forced and retry_at is not None and now < retry_at:
            return
        needs_refresh = (
            retry_at is not None
            or server_key in self._stale_servers
            or registry is None
            or registry.list_failed
            or _is_expired(registry.fetched_at, registry.ttl_ms, now=now)
        )
        if not needs_refresh:
            return
        generation = self._generation(server_key)
        refreshed = await self._aggregator._scan_mcp_skill_registry(
            server_key,
            cache_mode="refresh",
        )
        # Detach, reattach or another publisher during the scan supersedes it.
        if (
            not self._is_same_attachment(server_key, epoch)
            or self._aggregator._mcp_skill_registries.get(server_key) is not registry
        ):
            return
        if refreshed is None or refreshed.list_failed:
            self._retry_after[server_key] = now + 5.0
            if registry is None and refreshed is not None:
                self._aggregator._mcp_skill_registries[server_key] = refreshed
            return
        self._aggregator._mcp_skill_registries[server_key] = refreshed
        # Invalidated mid-scan: the result is still usable, but scan again next time.
        invalidated = generation != self._generation(server_key)
        self.on_registry_refreshed(server_key)
        if invalidated:
            self._stale_servers.add(server_key)

    def runtime_skill_registries(self) -> list[McpSkillRegistry]:
        """Return policy-filtered skill registries for all enabled skills-capable attached servers."""
        registries: list[McpSkillRegistry] = []
        for server_key in self._aggregator.server_names:
            policy = self._server_skills_policy(server_key)
            if policy is False:
                continue
            if not self._is_skills_capable_key(server_key):
                continue
            registry = self._aggregator._mcp_skill_registries.get(server_key)
            if registry is None:
                caps = self._aggregator.cached_capabilities(server_key)
                registry = McpSkillRegistry(
                    server_name=server_key,
                    server_version=None,
                    skills=[],
                    directory_read=server_supports_directory_read(caps),
                )
            elif policy == "static_only":
                filtered = [s for s in registry.skills if s.resources != "dynamic"]
                if len(filtered) != len(registry.skills):
                    registry = replace(registry, skills=filtered)
            registries.append(registry)
        return registries

    def _enforce_dynamic_policy(
        self,
        server_key: str,
        *,
        display_name: str,
        skill: McpRegistrySkill,
    ) -> None:
        if skill.resources == "dynamic" and self._server_skills_policy(server_key) == "static_only":
            raise McpSkillError(
                f"Dynamic skill '{skill.uri}' on server '{display_name}' is disallowed "
                "by static_only policy."
            )

    async def list_skills(self, server: str) -> McpSkillListSkillsResult:
        """List available skills on one MCP server (zero ``resources/read`` calls)."""
        server_key = await self._resolve_skills_server(server)
        await self.ensure_fresh_registries(server_key)
        if server_key not in self._aggregator.server_names:
            raise McpSkillError(f"MCP server '{server}' is not attached.")
        registry = self._aggregator._mcp_skill_registries.get(server_key)
        display_name = self._aggregator.server_display_name(server_key)
        directory_read = (
            registry.directory_read
            if registry is not None
            else await self._server_supports_directory_read(server_key)
        )
        policy = self._server_skills_policy(server_key)
        raw_skills = registry.skills if registry is not None else []
        skills = tuple(s for s in raw_skills if policy != "static_only" or s.resources != "dynamic")
        return McpSkillListSkillsResult(
            server_key=server_key,
            server_display_name=display_name,
            directory_read=directory_read,
            skills=skills,
            list_failed=(
                registry is None or registry.list_failed or server_key in self._retry_after
            ),
        )

    async def list_files(
        self,
        server: str,
        uri: str,
        path: str | None = None,
    ) -> McpSkillListFilesResult:
        """List files/directories in a static or dynamic MCP skill."""
        server_key = await self._resolve_skills_server(server)
        display_name = self._aggregator.server_display_name(server_key)
        skill = await self._resolve_skill_entry(server_key, uri, use_acting_pin=True)
        self._enforce_dynamic_policy(server_key, display_name=display_name, skill=skill)
        root = _skill_root(skill.uri, skill.name)
        normalized_subpath = (
            _normalize_relative_subpath(path, allow_trailing_slash=True)
            if path is not None and path.strip()
            else None
        )

        if skill.resources != "dynamic":
            entries = self._project_static_files(skill, root, normalized_subpath)
            return McpSkillListFilesResult(
                server_key=server_key,
                server_display_name=display_name,
                skill_uri=skill.uri,
                path=normalized_subpath,
                manifest_kind="static",
                entries=entries,
            )

        if not await self._server_supports_directory_read(server_key):
            raise McpSkillError(
                f"Server '{display_name}' does not support directory listing (directoryRead) "
                f"for dynamic skill '{skill.uri}'."
            )

        dir_uri = _join_root_uri(root, normalized_subpath)
        entries = await self._list_dynamic_directory(
            server_key,
            dir_uri=dir_uri,
            root=root,
            subpath=normalized_subpath,
        )
        return McpSkillListFilesResult(
            server_key=server_key,
            server_display_name=display_name,
            skill_uri=skill.uri,
            path=normalized_subpath,
            manifest_kind="dynamic",
            entries=entries,
        )

    async def read_skill_or_file(
        self,
        server: str,
        *,
        uri: str | None = None,
        path: str | None = None,
        offset: int = 0,
        max_bytes: int = DEFAULT_READ_MAX_BYTES,
    ) -> McpSkillReadResult:
        """Read and verify a skill's ``SKILL.md`` or a companion file under its root."""
        if not isinstance(uri, str) or not uri.strip():
            raise McpSkillError("Parameter 'uri' is required and must be a non-empty string.")
        skill_uri = uri.strip()
        try:
            _split_safe_uri(skill_uri)
        except ValueError as exc:
            raise McpSkillError(f"Invalid skill URI {skill_uri!r}: {exc}") from exc

        server_key = await self._resolve_skills_server(server)
        display_name = self._aggregator.server_display_name(server_key)
        is_companion_request = path is not None
        skill = await self._resolve_skill_entry(
            server_key,
            skill_uri,
            use_acting_pin=is_companion_request or offset > 0,
        )
        self._enforce_dynamic_policy(server_key, display_name=display_name, skill=skill)

        target_uri, relative_path, expected_resource = resolve_mcp_skill_target(skill, path)
        if target_uri is None:
            await self._handle_unlisted_static_path(
                server_key,
                display_name=display_name,
                skill=skill,
                requested_path=path or skill.uri,
            )
            raise McpSkillError(
                f"Path '{path}' is not listed in the static manifest for skill '{skill.uri}'."
            )

        is_skill_md = path is None or target_uri == skill.uri
        verified, verified_text = await self._fetch_and_verify_resource(
            server_key,
            display_name=display_name,
            skill=skill,
            target_uri=target_uri,
            expected_resource=expected_resource,
            is_skill_md=is_skill_md,
        )

        if is_skill_md:
            self._active_skills[(server_key, skill.uri)] = ActiveMcpSkill(
                skill=skill,
                activated_at=time.monotonic(),
                approved_revision=skill.revision,
            )
            if verified_text is not None:
                self._cached_skill_md[(server_key, skill.uri)] = verified_text

        manifest_kind: Literal["static", "dynamic"] = (
            "dynamic" if skill.resources == "dynamic" else "static"
        )
        directory_read = await self._server_supports_directory_read(server_key)
        content_kind = _classify_content(
            verified.raw_bytes,
            verified.mime_type,
            is_skill_md=is_skill_md,
        )

        if content_kind == "text":
            stripped_fields: tuple[str, ...] = ()
            if is_skill_md:
                full_text = (
                    verified_text
                    if verified_text is not None
                    else verified.raw_bytes.decode("utf-8")
                )
                cleaned_text, removed = clean_verified_markdown(full_text, skill.frontmatter)
                if removed:
                    logger.warning(
                        "Stripped MCP skill permission frontmatter at runtime",
                        data={"server": server_key, "uri": skill.uri, "fields": removed},
                    )
                stripped_fields = tuple(removed)
                text_bytes = cleaned_text.encode("utf-8")
            else:
                text_bytes = verified.raw_bytes

            chunk_text, returned_bytes, next_offset, truncated = slice_utf8_bytes(
                text_bytes,
                offset=offset,
                max_bytes=max_bytes,
            )
            return McpSkillReadResult(
                server_key=server_key,
                server_display_name=display_name,
                skill=skill,
                resource_uri=verified.uri,
                relative_path=None if is_skill_md else relative_path,
                is_skill_md=is_skill_md,
                manifest_kind=manifest_kind,
                revision=skill.revision,
                directory_read=directory_read,
                digest=verified.digest,
                mime_type=verified.mime_type,
                total_bytes=len(text_bytes),
                content_kind="text",
                text=chunk_text,
                offset=offset,
                returned_bytes=returned_bytes,
                next_offset=next_offset,
                truncated=truncated,
                stripped_frontmatter_fields=stripped_fields,
            )

        return McpSkillReadResult(
            server_key=server_key,
            server_display_name=display_name,
            skill=skill,
            resource_uri=verified.uri,
            relative_path=relative_path,
            is_skill_md=False,
            manifest_kind=manifest_kind,
            revision=skill.revision,
            directory_read=directory_read,
            digest=verified.digest,
            mime_type=verified.mime_type,
            total_bytes=len(verified.raw_bytes),
            content_kind=content_kind,
            raw_bytes=verified.raw_bytes,
            offset=0,
            returned_bytes=len(verified.raw_bytes),
            next_offset=None,
            truncated=False,
        )

    async def _resolve_skill_entry(
        self,
        server_key: str,
        skill_uri: str,
        *,
        use_acting_pin: bool,
    ) -> McpRegistrySkill:
        now = time.monotonic()
        if use_acting_pin:
            active = self._active_skills.get((server_key, skill_uri))
            if active is not None:
                return active.skill

        cached_entry = self._entries_by_uri.get((server_key, skill_uri))
        if (
            cached_entry is not None
            and server_key not in self._stale_servers
            and not _is_expired(cached_entry.fetched_at, cached_entry.ttl_ms, now=now)
        ):
            return cached_entry.skill

        registry = self._aggregator._mcp_skill_registries.get(server_key)
        if (
            registry is not None
            and server_key not in self._stale_servers
            and not _is_expired(registry.fetched_at, registry.ttl_ms, now=now)
        ):
            for skill in registry.skills:
                if skill.uri == skill_uri:
                    return skill

        return await self._fetch_skill_via_get(server_key, skill_uri)

    async def _fetch_skill_via_get(self, server_key: str, skill_uri: str) -> McpRegistrySkill:
        generation = self._generation(server_key)
        try:
            result = await self._aggregator.get_skill(skill_uri, server_key)
        except Exception as exc:
            display = self._aggregator.server_display_name(server_key)
            raise McpSkillError(
                f"Skill '{skill_uri}' could not be loaded from server '{display}': {exc}"
            ) from exc

        registry = self._aggregator._mcp_skill_registries.get(server_key)
        server_version = registry.server_version if registry is not None else None
        try:
            skill = _registry_skill(
                result.skill,
                server_name=server_key,
                server_version=server_version,
            )
        except Exception as exc:
            raise McpSkillError(f"Skill '{skill_uri}' failed manifest validation: {exc}") from exc

        if skill.uri != skill_uri:
            raise McpSkillError(
                f"skills/get returned {skill.uri!r}, not requested URI {skill_uri!r}"
            )

        if generation == self._generation(server_key):
            self._entries_by_uri[(server_key, skill_uri)] = CachedSkillEntry(
                skill=skill,
                fetched_at=time.monotonic(),
                ttl_ms=explicit_ttl_ms(result),
                cache_scope=result_cache_scope(result),
            )
        return skill

    async def _handle_unlisted_static_path(
        self,
        server_key: str,
        *,
        display_name: str,
        skill: McpRegistrySkill,
        requested_path: str,
    ) -> None:
        try:
            fresh = await self._fetch_skill_via_get(server_key, skill.uri)
        except McpSkillError:
            return
        if fresh.revision != skill.revision or _canonical_frontmatter(
            fresh.frontmatter
        ) != _canonical_frontmatter(skill.frontmatter):
            self._active_skills.pop((server_key, skill.uri), None)
            raise McpSkillDriftError(
                f"Skill '{skill.uri}' changed on server '{display_name}' while resolving "
                f"'{requested_path}' and its manifest was refreshed; call read_mcp_skill again "
                "to review and load the updated version."
            )

    async def _refresh_after_drift(self, server_key: str, skill_uri: str) -> None:
        self._active_skills.pop((server_key, skill_uri), None)
        try:
            await self._fetch_skill_via_get(server_key, skill_uri)
        except McpSkillError:
            self._entries_by_uri.pop((server_key, skill_uri), None)

    async def _fetch_and_verify_resource(
        self,
        server_key: str,
        *,
        display_name: str,
        skill: McpRegistrySkill,
        target_uri: str,
        expected_resource: "SkillResource | None",
        is_skill_md: bool,
        recover_drift: bool = True,
    ) -> tuple[VerifiedSkillResource, str | None]:
        if expected_resource is not None:
            cache_key = (server_key, target_uri, expected_resource.digest)
            cached = self._verified_bytes.get(cache_key)
            if cached is not None:
                size_ok = (
                    expected_resource.size is None
                    or len(cached.raw_bytes) == expected_resource.size
                )
                verified_text: str | None = None
                if size_ok:
                    try:
                        verified_text = (
                            _verify_skill_md_bytes(skill, cached.raw_bytes) if is_skill_md else None
                        )
                    except _VerificationMismatchError:
                        size_ok = False
                if size_ok:
                    self._verified_bytes.move_to_end(cache_key)
                    return cached, verified_text
                removed = self._verified_bytes.pop(cache_key, None)
                if removed is not None:
                    self._verified_bytes_total = max(
                        0, self._verified_bytes_total - len(removed.raw_bytes)
                    )

        last_mismatch: _VerificationMismatchError | None = None
        for cache_mode in ("use", "refresh"):
            result = await self._aggregator.get_resource(
                target_uri,
                server_name=server_key,
                cache_mode=cache_mode,
            )
            try:
                verified, verified_text = self._verify_payload(
                    result,
                    skill=skill,
                    target_uri=target_uri,
                    expected_resource=expected_resource,
                    is_skill_md=is_skill_md,
                )
            except _VerificationMismatchError as exc:
                last_mismatch = exc
                if cache_mode == "use":
                    logger.debug(
                        "MCP skill resource failed verification on cached read; retrying with refresh",
                        data={"server": server_key, "uri": target_uri, "error": str(exc)},
                    )
                    continue
                break

            if expected_resource is not None:
                self._store_verified_bytes(server_key, verified)
            return verified, verified_text

        reason = str(last_mismatch) if last_mismatch is not None else "verification mismatch"
        if not recover_drift:
            raise McpSkillDriftError(
                f"Skill '{skill.uri}' does not match its listing on server '{display_name}' "
                f"({reason}); refresh the list and try again."
            )
        await self._refresh_after_drift(server_key, skill.uri)
        raise McpSkillDriftError(
            f"Skill '{skill.uri}' changed on server '{display_name}' ({reason}) and its manifest "
            "was refreshed; call read_mcp_skill again to review and load the updated version."
        )

    def _verify_payload(
        self,
        result: "ReadResourceResult",
        *,
        skill: McpRegistrySkill,
        target_uri: str,
        expected_resource: "SkillResource | None",
        is_skill_md: bool,
    ) -> tuple[VerifiedSkillResource, str | None]:
        raw_bytes, mime_type = _extract_resource_payload(result, target_uri)
        actual_digest = f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}"

        if expected_resource is not None:
            if len(raw_bytes) != expected_resource.size:
                raise _VerificationMismatchError(
                    f"size mismatch for {target_uri}: expected {expected_resource.size}, got {len(raw_bytes)}"
                )
            if actual_digest != expected_resource.digest:
                raise _VerificationMismatchError(
                    f"SHA256 mismatch for {target_uri}: expected {expected_resource.digest}, got {actual_digest}"
                )

        verified_text: str | None = None
        if is_skill_md:
            verified_text = _verify_skill_md_bytes(skill, raw_bytes)

        return (
            VerifiedSkillResource(
                uri=target_uri,
                digest=actual_digest,
                mime_type=mime_type,
                raw_bytes=raw_bytes,
            ),
            verified_text,
        )

    def _store_verified_bytes(self, server_key: str, resource: VerifiedSkillResource) -> None:
        size = len(resource.raw_bytes)
        if size > MAX_SINGLE_CACHED_RESOURCE_BYTES:
            return
        cache_key = (server_key, resource.uri, resource.digest)
        existing = self._verified_bytes.pop(cache_key, None)
        if existing is not None:
            self._verified_bytes_total -= len(existing.raw_bytes)
        while self._verified_bytes and self._verified_bytes_total + size > MAX_VERIFIED_CACHE_BYTES:
            _, evicted = self._verified_bytes.popitem(last=False)
            self._verified_bytes_total -= len(evicted.raw_bytes)
        self._verified_bytes[cache_key] = resource
        self._verified_bytes_total += size

    def _project_static_files(
        self,
        skill: McpRegistrySkill,
        root: tuple[str, str, str],
        subpath: str | None,
    ) -> tuple[McpSkillFileEntry, ...]:
        assert skill.resources != "dynamic"
        if subpath is None:
            entries = [
                McpSkillFileEntry(
                    name=PurePosixPath(rel).name,
                    path=rel,
                    uri=resource.uri,
                    kind="file",
                    size=resource.size,
                )
                for resource in skill.resources
                for rel in (_resource_relative_path(resource.uri, root),)
            ]
            entries.sort(key=lambda item: item.path)
            return tuple(entries)

        prefix = f"{subpath}/"
        files: list[McpSkillFileEntry] = []
        dirs: dict[str, McpSkillFileEntry] = {}
        for resource in skill.resources:
            rel = _resource_relative_path(resource.uri, root)
            if not rel.startswith(prefix):
                continue
            remainder = rel[len(prefix) :]
            if "/" not in remainder:
                files.append(
                    McpSkillFileEntry(
                        name=remainder,
                        path=rel,
                        uri=resource.uri,
                        kind="file",
                        size=resource.size,
                    )
                )
            else:
                subdir = remainder.split("/", 1)[0]
                subdir_path = f"{subpath}/{subdir}"
                if subdir_path not in dirs:
                    dirs[subdir_path] = McpSkillFileEntry(
                        name=subdir,
                        path=subdir_path,
                        uri=_join_root_uri(root, subdir_path),
                        kind="directory",
                        size=None,
                    )
        combined = [*dirs.values(), *files]
        combined.sort(key=lambda item: (0 if item.kind == "directory" else 1, item.path))
        return tuple(combined)

    async def _list_dynamic_directory(
        self,
        server_key: str,
        *,
        dir_uri: str,
        root: tuple[str, str, str],
        subpath: str | None,
    ) -> tuple[McpSkillFileEntry, ...]:
        entries: list[McpSkillFileEntry] = []
        seen_cursors: set[str] = set()
        cursor: str | None = None
        prefix = f"{subpath}/" if subpath else ""

        for _ in range(MAX_LIST_PAGES):
            result = await self._aggregator.read_directory(
                dir_uri,
                server_name=server_key,
                cursor=cursor,
            )
            for resource in result.resources:
                resource_uri = str(resource.uri)
                try:
                    rel = _resource_relative_path(resource_uri, root)
                except ValueError as exc:
                    raise McpSkillError(
                        f"Directory listing returned out-of-root URI {resource_uri!r}: {exc}"
                    ) from exc
                if prefix:
                    if not rel.startswith(prefix) or "/" in rel[len(prefix) :]:
                        raise McpSkillError(
                            f"Directory listing returned non-direct child {rel!r} for {subpath!r}"
                        )
                elif "/" in rel:
                    raise McpSkillError(
                        f"Directory listing returned non-direct child {rel!r} for skill root"
                    )

                kind: Literal["file", "directory"] = (
                    "directory" if resource.mime_type == "inode/directory" else "file"
                )
                entries.append(
                    McpSkillFileEntry(
                        name=resource.name or PurePosixPath(rel).name,
                        path=rel,
                        uri=resource_uri,
                        kind=kind,
                        size=getattr(resource, "size", None),
                    )
                )

            cursor = result.next_cursor
            if cursor is None:
                entries.sort(key=lambda item: (0 if item.kind == "directory" else 1, item.path))
                return tuple(entries)
            if not isinstance(cursor, str) or cursor in seen_cursors:
                raise McpSkillError(
                    "resources/directory/read returned an invalid or repeated cursor."
                )
            seen_cursors.add(cursor)

        raise McpSkillError("resources/directory/read exceeded maximum page limit.")
