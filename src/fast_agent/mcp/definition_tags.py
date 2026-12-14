"""MCP primitive definition versioning tag helpers and cache state models."""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from mcp.client.caching import MAX_TTL_MS

from fast_agent.mcp.server_declaration import DEFAULT_ZERO_TTL_POLICY

if TYPE_CHECKING:
    from fast_agent.mcp.server_declaration import ZeroTtlPolicy

STALE_DEFINITIONS_ERROR_CODE = -32987
META_TAG_KEY = "io.modelcontextprotocol/tag"
META_KNOWN_TAGS_KEY = "io.modelcontextprotocol/knownTags"
META_PRIMITIVE_TAG_KEY = "io.modelcontextprotocol/primitiveTag"
META_STALE_TAGS_KEY = "io.modelcontextprotocol/staleTags"

ServerToolCacheMode = Literal["optimistic", "ttl", "bypass"]


@dataclass(frozen=True, slots=True)
class PreparedToolTagContext:
    """Tag context captured when a tool definition was prepared/advertised."""

    server_name: str
    tool_name: str
    list_tag: str | None = None
    primitive_tag: str | None = None
    attachment_id: int | None = None

    def to_known_tags(self) -> dict[str, str]:
        """Return knownTags payload for Phase 1 (`tools/list` only)."""
        if self.list_tag:
            return {"tools/list": self.list_tag}
        return {}

    @property
    def has_tags(self) -> bool:
        return bool(self.list_tag or self.primitive_tag)


@dataclass(slots=True)
class ServerToolCacheState:
    """Per-server tool list cache metadata and versioning counters."""

    server_name: str
    mode: ServerToolCacheMode = "ttl"
    mode_explicit: bool = False
    list_tag: str | None = None
    discover_tag: str | None = None
    tool_tags: dict[str, str] = field(default_factory=dict)
    ttl_ms: int | None = None
    cache_scope: str | None = None
    is_partial: bool = False
    fetched_at: float | None = None
    tool_count: int = 0
    tagged_calls: int = 0
    stale_rejections: int = 0
    stale_signals: int = 0
    refreshes: int = 0
    last_event: str | None = None
    model_reuses: int = 0
    last_decision: str | None = None
    request_scoped: bool = False
    zero_ttl_policy: ZeroTtlPolicy = DEFAULT_ZERO_TTL_POLICY
    # Identity only: no retained requests, agents or authentication material.
    model_turn: object | None = field(default=None, repr=False, compare=False)

    connection_token: object | None = field(default=None, repr=False, compare=False)
    invalidation_token: object | None = field(default=None, repr=False, compare=False)

    def invalidate(self, reason: str) -> None:
        # A refresh already in flight cannot acknowledge a later invalidation.
        self.invalidation_token = object()
        self.last_decision = f"invalidated: {reason}"

    @property
    def invalidated(self) -> bool:
        return self.invalidation_token is not None

    @property
    def expires_at(self) -> float | None:
        if self.fetched_at is None or not self.ttl_ms:
            return None
        return self.fetched_at + min(self.ttl_ms, MAX_TTL_MS) / 1000

    @property
    def policy_label(
        self,
    ) -> Literal["every step", "per turn", "TTL", "optimistic", "per connection"]:
        """Effective model policy. Version tags never override an explicit lifetime."""
        if self.mode == "bypass" or self.request_scoped or self.is_partial:
            return "every step"
        if self.ttl_ms == 0:
            if self.zero_ttl_policy == "connection":
                return "per connection"
            return "per turn" if self.zero_ttl_policy == "turn" else "every step"
        if self.ttl_ms is not None:
            return "TTL"
        if self.mode == "optimistic":
            return "optimistic"
        return "every step" if self.mode_explicit else "per connection"


@dataclass(frozen=True, slots=True)
class ToolCacheRefreshResult:
    """Result of refreshing a server's cached tool definitions."""

    server_name: str
    ok: bool
    old_list_tag: str | None
    new_list_tag: str | None
    tool_count: int
    error: str | None = None


@dataclass(frozen=True, slots=True)
class _PreparedToolExecution:
    tags: Mapping[str, PreparedToolTagContext] | None
    catalog_owner: object | None


_active_prepared_tools: ContextVar[_PreparedToolExecution | None] = ContextVar(
    "mcp_active_prepared_tools", default=None
)


def get_active_prepared_tool_tags() -> Mapping[str, PreparedToolTagContext] | None:
    """Return the active model turn's prepared tool tag snapshot, or None for host calls."""
    prepared = _active_prepared_tools.get()
    return prepared.tags if prepared is not None else None


def has_prepared_tool_catalog(owner: object) -> bool:
    """Did this agent list tools for the model step whose calls are now running?"""
    prepared = _active_prepared_tools.get()
    return prepared is not None and prepared.catalog_owner is owner


def set_active_prepared_tool_tags(
    tags: Mapping[str, PreparedToolTagContext] | None,
    *,
    catalog_owner: object | None = None,
) -> Token[_PreparedToolExecution | None]:
    """Bind the active model turn's prepared tag snapshot in task-local context."""
    return _active_prepared_tools.set(_PreparedToolExecution(tags, catalog_owner))


def reset_active_prepared_tool_tags(token: Token[_PreparedToolExecution | None]) -> None:
    """Restore the previous prepared tool tag snapshot."""
    _active_prepared_tools.reset(token)


def _non_empty_str(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def extract_result_tag(meta: Mapping[str, Any] | None) -> str | None:
    """Extract `io.modelcontextprotocol/tag` from a result `_meta` mapping."""
    if not isinstance(meta, Mapping):
        return None
    return _non_empty_str(meta.get(META_TAG_KEY))


def extract_primitive_tag(meta: Mapping[str, Any] | None) -> str | None:
    """Extract `io.modelcontextprotocol/primitiveTag` from a tool's `_meta` mapping."""
    if not isinstance(meta, Mapping):
        return None
    return _non_empty_str(meta.get(META_PRIMITIVE_TAG_KEY))


def _normalize_tag_map(candidate: Any) -> dict[str, str] | None:
    if not isinstance(candidate, Mapping):
        return None
    normalized: dict[str, str] = {}
    for key, value in candidate.items():
        if isinstance(key, str) and key and isinstance(value, str) and value:
            normalized[key] = value
    return normalized or None


def extract_stale_tags(
    payload: Any,
    *,
    from_error_data: bool = False,
) -> dict[str, str] | None:
    """Extract stale definition tags from `CallToolResult.meta` or `MCPError.data`."""
    if not isinstance(payload, Mapping):
        return None
    keys = ("staleTags", META_STALE_TAGS_KEY) if from_error_data else (META_STALE_TAGS_KEY,)
    for key in keys:
        stale = _normalize_tag_map(payload.get(key))
        if stale is not None:
            return stale
    return None


def merge_call_meta(
    base_meta: Mapping[str, Any] | None,
    tag_ctx: PreparedToolTagContext | None,
) -> dict[str, Any] | None:
    """Non-mutating merge of base call metadata with prepared definition tags."""
    known_tags = tag_ctx.to_known_tags() if tag_ctx is not None else {}
    primitive_tag = tag_ctx.primitive_tag if tag_ctx is not None and tag_ctx.primitive_tag else None

    if base_meta is None and not known_tags and primitive_tag is None:
        return None

    merged: dict[str, Any] = dict(base_meta) if base_meta is not None else {}

    if known_tags:
        existing_known = merged.get(META_KNOWN_TAGS_KEY)
        combined_known: dict[str, Any] = (
            dict(existing_known) if isinstance(existing_known, Mapping) else {}
        )
        combined_known.update(known_tags)
        merged[META_KNOWN_TAGS_KEY] = combined_known

    if primitive_tag is not None:
        merged[META_PRIMITIVE_TAG_KEY] = primitive_tag

    return merged if merged else None
