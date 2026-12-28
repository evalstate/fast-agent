"""MCP primitive definition versioning tag helpers and cache state models."""

from __future__ import annotations

import re
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from fast_agent.mcp.server_declaration import DEFAULT_ZERO_TTL_POLICY

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fast_agent.mcp.server_declaration import ZeroTtlPolicy

DEFINITION_TAG_MISMATCH = -32030
# transports-wg#81 prototype: use the request key on descriptors too until
# the SDK supports Tool.tag. There is no collection or discovery tag.
META_PRIMITIVE_TAG_KEY = "io.modelcontextprotocol/primitiveTag"
META_STALE_KEY = "io.modelcontextprotocol/stale"
_TAG = re.compile(r"[A-Za-z0-9._~:+/=-]{1,256}")

ServerToolCacheMode = Literal["optimistic", "ttl", "bypass"]


@dataclass(frozen=True, slots=True)
class PreparedToolTagContext:
    """Tag context captured when a tool definition was prepared/advertised."""

    server_name: str
    tool_name: str
    primitive_tag: str | None = None
    attachment_id: int | None = None


@dataclass(slots=True)
class ServerToolCacheState:
    """Per-server tool list cache metadata and versioning counters."""

    server_name: str
    mode: ServerToolCacheMode = "ttl"
    mode_explicit: bool = False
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
        # The startup composer imports tag helpers before the MCP client is needed.
        from mcp.client.caching import MAX_TTL_MS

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


def extract_primitive_tag(meta: Mapping[str, Any] | None) -> str | None:
    """Only pin opaque tags that can be sent unchanged in the body and HTTP header."""
    tag = meta.get(META_PRIMITIVE_TAG_KEY) if meta else None
    return tag if isinstance(tag, str) and _TAG.fullmatch(tag) else None


def is_stale_result(meta: Mapping[str, Any] | None) -> bool:
    return meta is not None and meta.get(META_STALE_KEY) is True


def merge_call_meta(
    base_meta: Mapping[str, Any] | None,
    tag_ctx: PreparedToolTagContext | None,
) -> dict[str, Any] | None:
    """Only the descriptor used to prepare the call can supply the pin."""
    merged = dict(base_meta or {})
    if tag_ctx is not None and tag_ctx.primitive_tag is not None:
        merged[META_PRIMITIVE_TAG_KEY] = tag_ctx.primitive_tag
    else:
        merged.pop(META_PRIMITIVE_TAG_KEY, None)
    return merged or None
