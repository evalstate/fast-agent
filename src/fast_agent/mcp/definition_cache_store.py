"""Persistent disk cache store for tagged MCP primitive definitions."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit, urlunsplit

from mcp_types import Tool
from pydantic import BaseModel, ConfigDict, Field, SecretBytes, SecretStr, ValidationError

from fast_agent.mcp.hf_auth import is_hf_space_url, is_huggingface_url
from fast_agent.mcp.oauth_client import compute_server_identity
from fast_agent.paths import resolve_home_paths

if TYPE_CHECKING:
    from fast_agent.config import MCPServerSettings, Settings

CACHE_FORMAT_VERSION: Final[int] = 2
MAX_PERSISTED_AGE_SECONDS: Final[float] = 7 * 24 * 3600
_SALT_FILENAME: Final[str] = ".salt"
_SALT_BYTES: Final[int] = 32
_HEX_CHARS: Final[frozenset[str]] = frozenset("0123456789abcdef")


class PersistedServerInfo(BaseModel):
    """Minimal server identity metadata persisted alongside cached definitions."""

    name: str
    version: str | None = None

    model_config = ConfigDict(extra="ignore")


class PersistedListEntry(BaseModel):
    """Cached primitive listing payload for a single MCP list method."""

    ttl_ms: int | None = None
    cache_scope: str | None = None
    items: list[dict[str, Any]] = Field(default_factory=list)

    model_config = ConfigDict(extra="ignore")


class PersistedDefinitionEntry(BaseModel):
    """On-disk JSON envelope for a server's cached primitive definitions."""

    version: int = CACHE_FORMAT_VERSION
    key: str
    label: str
    protocol_version: str | None = None
    server_info: PersistedServerInfo | None = None
    saved_at: float
    lists: dict[str, PersistedListEntry] = Field(default_factory=dict)

    model_config = ConfigDict(extra="ignore")

    def parse_tools(self) -> list[Tool] | None:
        """Validate and return cached `tools/list` entries as MCP `Tool` models."""
        entry = self.lists.get("tools/list")
        if entry is None:
            return None
        try:
            return [Tool.model_validate(item) for item in entry.items]
        except ValidationError:
            return None


def _is_valid_cache_key(key: str) -> bool:
    return len(key) == 64 and all(ch in _HEX_CHARS for ch in key)


def _unwrap_secret_bytes(value: object) -> bytes:
    if isinstance(value, SecretStr):
        return value.get_secret_value().encode("utf-8")
    if isinstance(value, SecretBytes):
        return value.get_secret_value()
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    return str(value).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strip_url_userinfo(url: str) -> str:
    parsed = urlsplit(url)
    netloc = parsed.netloc
    if "@" in netloc:
        netloc = netloc.rsplit("@", 1)[1]
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


def _extract_url_userinfo(url: str) -> bytes | None:
    parsed = urlsplit(url)
    if "@" not in parsed.netloc:
        return None
    userinfo = parsed.netloc.rsplit("@", 1)[0]
    return userinfo.encode("utf-8") if userinfo else None


def is_cache_eligible(
    config: MCPServerSettings,
    *,
    settings: Settings | None = None,
) -> bool:
    """Return True when a server configuration is eligible for persistent definition caching."""
    if config.management == "provider":
        return False
    if not config.definition_cache:
        return False
    if settings is not None and settings._fast_agent_no_home:
        return False
    if config.auth is not None and config.auth.forward is not None:
        return False
    return True


def definition_cache_label(config: MCPServerSettings) -> str:
    """Return an origin-only human-readable label safe to persist on disk."""
    if config.url:
        try:
            parsed = urlsplit(config.url)
            if parsed.scheme and parsed.hostname:
                host = parsed.hostname
                if ":" in host and not host.startswith("["):
                    host = f"[{host}]"
                port = f":{parsed.port}" if parsed.port is not None else ""
                return f"{parsed.scheme}://{host}{port}"
        except ValueError:
            pass
        return "[REDACTED INVALID URL]"
    if config.command:
        return Path(config.command).name
    return config.transport


def _extract_auth_and_headers(
    config: MCPServerSettings,
    *,
    ambient_hf_token: str | None,
    oauth_active: bool | None,
) -> tuple[list[list[str]], list[tuple[str, bytes]], bool]:
    non_auth_headers: list[list[str]] = []
    static_parts: dict[str, bytes] = {}

    if config.url:
        userinfo = _extract_url_userinfo(config.url)
        if userinfo is not None:
            static_parts["url_userinfo"] = userinfo

    if config.headers:
        for raw_key, raw_value in config.headers.items():
            lower_key = raw_key.lower()
            value_bytes = _unwrap_secret_bytes(raw_value)
            if lower_key == "authorization":
                static_parts["authorization"] = value_bytes
            elif lower_key == "x-hf-authorization":
                static_parts["x-hf-authorization"] = value_bytes
            else:
                non_auth_headers.append([lower_key, _sha256_hex(value_bytes)])

    non_auth_headers.sort()

    if "authorization" not in static_parts and config.access_token is not None:
        static_parts["authorization"] = b"Bearer " + _unwrap_secret_bytes(config.access_token)

    if ambient_hf_token and config.url and is_huggingface_url(config.url):
        if "authorization" not in static_parts and "x-hf-authorization" not in static_parts:
            hf_key = "x-hf-authorization" if is_hf_space_url(config.url) else "authorization"
            static_parts[hf_key] = b"Bearer " + _unwrap_secret_bytes(ambient_hf_token)

    if oauth_active is not None:
        effective_oauth = oauth_active
    else:
        effective_oauth = not static_parts and config.auth is not None and bool(config.auth.oauth)

    return non_auth_headers, sorted(static_parts.items()), effective_oauth


def definition_cache_key(
    config: MCPServerSettings,
    *,
    salt: bytes | None = None,
    ambient_hf_token: str | None = None,
    oauth_active: bool | None = None,
    settings: Settings | None = None,
) -> str | None:
    """Compute the canonical SHA-256 cache key for an MCP server configuration."""
    if not is_cache_eligible(config, settings=settings):
        return None

    endpoint: str | list[Any]
    if config.transport == "stdio":
        if not config.command:
            return None
        endpoint = [
            config.command,
            list(config.args or ()),
            str(Path(config.cwd or ".").resolve()),
        ]
    else:
        if not config.url:
            return None
        endpoint = _strip_url_userinfo(config.url)

    non_auth_headers, static_parts, effective_oauth = _extract_auth_and_headers(
        config,
        ambient_hf_token=ambient_hf_token,
        oauth_active=oauth_active,
    )

    env_pairs: list[list[str]] = []
    if config.env:
        for env_key, env_value in config.env.items():
            env_pairs.append([env_key, _sha256_hex(_unwrap_secret_bytes(env_value))])
        env_pairs.sort()

    salt_bytes = salt or b""
    auth_partition: list[list[str]] = [
        [
            kind,
            hmac.new(salt_bytes, f"{kind}:".encode("utf-8") + raw, hashlib.sha256).hexdigest(),
        ]
        for kind, raw in static_parts
    ]
    if effective_oauth:
        auth_partition.append(["oauth", compute_server_identity(config)])

    payload = [
        CACHE_FORMAT_VERSION,
        config.transport,
        endpoint,
        non_auth_headers,
        env_pairs,
        auth_partition,
    ]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class DefinitionCacheStore:
    """Atomic, permission-hardened disk store for cached MCP tool definitions."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        max_age_seconds: float = MAX_PERSISTED_AGE_SECONDS,
    ) -> None:
        self.cache_dir = cache_dir
        self.max_age_seconds = max_age_seconds
        self._salt: bytes | None = None

    @classmethod
    def from_settings(cls, settings: Settings | None) -> DefinitionCacheStore | None:
        """Resolve the default cache store for `settings`, or None when home is disabled."""
        if settings is not None and settings._fast_agent_no_home:
            return None
        try:
            home_paths = resolve_home_paths(settings=settings)
        except ValueError:
            return None
        return cls(home_paths.mcp_tools_cache)

    def _salt_path(self) -> Path:
        return self.cache_dir / _SALT_FILENAME

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _ensure_cache_dir(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with suppress(OSError):
            os.chmod(self.cache_dir, 0o700)

    def existing_salt(self) -> bytes | None:
        """Return the per-install salt if already present on disk without creating it."""
        if self._salt is not None:
            return self._salt
        salt_path = self._salt_path()
        try:
            data = salt_path.read_bytes()
        except OSError:
            return None
        if len(data) != _SALT_BYTES:
            return None
        self._salt = data
        return data

    def get_or_create_salt(self) -> bytes | None:
        """Load or atomically create the 32-byte per-install salt with mode 0600."""
        existing = self.existing_salt()
        if existing is not None:
            return existing

        salt_path = self._salt_path()
        tmp_path: str | None = None
        try:
            self._ensure_cache_dir()
            candidate = os.urandom(_SALT_BYTES)
            fd, tmp_path = tempfile.mkstemp(dir=self.cache_dir, prefix=".salt.", suffix=".tmp")
            try:
                os.chmod(tmp_path, 0o600)
                with os.fdopen(fd, "wb") as handle:
                    handle.write(candidate)
                    handle.flush()
                    os.fsync(handle.fileno())
            except BaseException:
                with suppress(OSError):
                    os.unlink(tmp_path)
                raise

            try:
                os.link(tmp_path, salt_path)
            except FileExistsError:
                with suppress(OSError):
                    os.unlink(tmp_path)
                existing_after_race = self.existing_salt()
                if existing_after_race is not None:
                    return existing_after_race
                return None
            except OSError:
                os.replace(tmp_path, salt_path)
            else:
                with suppress(OSError):
                    os.unlink(tmp_path)

            self._salt = candidate
            return candidate
        except OSError:
            if tmp_path is not None:
                with suppress(OSError):
                    os.unlink(tmp_path)
            return None

    def lookup_key(
        self,
        config: MCPServerSettings,
        *,
        settings: Settings | None = None,
        ambient_hf_token: str | None = None,
        oauth_active: bool | None = None,
    ) -> str | None:
        """Compute the cache key using an existing salt without creating files on disk."""
        if not is_cache_eligible(config, settings=settings):
            return None
        salt = self.existing_salt()
        if salt is None:
            return None
        return definition_cache_key(
            config,
            salt=salt,
            ambient_hf_token=ambient_hf_token,
            oauth_active=oauth_active,
            settings=settings,
        )

    def key_for(
        self,
        config: MCPServerSettings,
        *,
        settings: Settings | None = None,
        ambient_hf_token: str | None = None,
        oauth_active: bool | None = None,
    ) -> str | None:
        """Compute the cache key, creating the per-install salt on first write."""
        if not is_cache_eligible(config, settings=settings):
            return None
        salt = self.get_or_create_salt()
        if salt is None:
            return None
        return definition_cache_key(
            config,
            salt=salt,
            ambient_hf_token=ambient_hf_token,
            oauth_active=oauth_active,
            settings=settings,
        )

    def load(
        self,
        key: str,
        *,
        now: float | None = None,
    ) -> PersistedDefinitionEntry | None:
        """Load and validate a persisted entry; return None on any miss or corruption."""
        if not _is_valid_cache_key(key):
            return None
        path = self._entry_path(key)
        try:
            raw = path.read_bytes()
        except OSError:
            return None

        try:
            entry = PersistedDefinitionEntry.model_validate_json(raw)
        except (ValidationError, UnicodeDecodeError):
            return None

        if entry.version != CACHE_FORMAT_VERSION or entry.key != key:
            return None

        current_time = time.time() if now is None else now
        if current_time - entry.saved_at > self.max_age_seconds:
            return None

        if "tools/list" in entry.lists and entry.parse_tools() is None:
            return None

        return entry

    def save(self, entry: PersistedDefinitionEntry) -> bool:
        """Atomically persist `entry` with mode 0600; return False on I/O failure."""
        if not _is_valid_cache_key(entry.key):
            return False
        tmp_path: str | None = None
        try:
            self._ensure_cache_dir()
            payload = entry.model_dump_json()
            fd, tmp_path = tempfile.mkstemp(
                dir=self.cache_dir,
                prefix=f".{entry.key[:12]}.",
                suffix=".tmp",
            )
            try:
                os.chmod(tmp_path, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
            except BaseException:
                with suppress(OSError):
                    os.unlink(tmp_path)
                raise
            os.replace(tmp_path, self._entry_path(entry.key))
            return True
        except OSError:
            if tmp_path is not None:
                with suppress(OSError):
                    os.unlink(tmp_path)
            return False

    def has_entry(self, key: str) -> bool:
        """Check file presence without loading the listing or testing its freshness."""
        if not _is_valid_cache_key(key):
            return False
        try:
            return stat.S_ISREG(self._entry_path(key).stat().st_mode)
        except FileNotFoundError:
            return False

    def delete(self, key: str) -> bool:
        """Return whether an entry was removed; propagate real I/O errors."""
        if not _is_valid_cache_key(key):
            return False
        try:
            self._entry_path(key).unlink()
        except FileNotFoundError:
            return False
        return True
