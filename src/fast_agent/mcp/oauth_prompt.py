"""Context-local and process-level hook for live OAuth prompts.

Mirrors ``human_input.elicitation_handler.use_live_elicitation_prompt`` with an
additional process-level fallback stack for startup MCP connection tasks spawned
before the live UI contextvar is entered.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import threading


@dataclass(frozen=True, slots=True)
class OAuthCallbackPromptRequest:
    """Metadata for browser callback or device authorization in the live UI."""

    server_name: str
    authorization_url: str | None
    redirect_uri: str
    abort_event: threading.Event | None
    reason: str
    awaiting_browser: bool = False
    """The local callback server is still listening; pasting is optional."""
    on_shown: Callable[[], None] | None = None
    """Handlers call this once the link is visible; the login deadline starts then."""
    device_user_code: str | None = None
    """Display-only device flow. The caller polls and dismisses the prompt on completion."""
    device_verification_uri: str | None = None
    """Short URL for manual entry; authorization_url may already include the code."""


LiveOAuthCallbackPromptFn = Callable[
    [OAuthCallbackPromptRequest],
    Awaitable[str | None],
]

_LiveOAuthPromptCell = list[LiveOAuthCallbackPromptFn | None]
_live_oauth_prompt_var: ContextVar[_LiveOAuthPromptCell | None] = ContextVar(
    "fast_agent_live_oauth_callback_prompt",
    default=None,
)
_live_oauth_prompts_by_owner: dict[int, list[LiveOAuthCallbackPromptFn]] = {}
_process_live_oauth_prompts: list[LiveOAuthCallbackPromptFn] = []


def _dedupe_owners(owners: Iterable[object]) -> tuple[object, ...]:
    unique: list[object] = []
    seen: set[int] = set()
    for owner in owners:
        if owner is None:
            continue
        owner_id = id(owner)
        if owner_id not in seen:
            seen.add(owner_id)
            unique.append(owner)
    return tuple(unique)


def resolve_live_oauth_callback_prompt(
    owner: object | None = None,
) -> LiveOAuthCallbackPromptFn | None:
    """Resolve the active live OAuth prompt handler.

    Resolution order:
    1. Current task ``ContextVar``
    2. Explicit ``owner`` registry
    3. Process-level stack (for background/startup tasks)
    """
    cell = _live_oauth_prompt_var.get()
    if cell is not None and cell[0] is not None:
        return cell[0]

    if owner is not None:
        stack = _live_oauth_prompts_by_owner.get(id(owner))
        if stack:
            return stack[-1]

    if _process_live_oauth_prompts:
        return _process_live_oauth_prompts[-1]

    return None


@contextmanager
def use_live_oauth_callback_prompt(
    fn: LiveOAuthCallbackPromptFn,
    *,
    owners: Iterable[object] = (),
    push_process_global: bool = False,
) -> Generator[None]:
    """Route OAuth prompts to the owning live UI session."""
    cell: _LiveOAuthPromptCell = [fn]
    token = _live_oauth_prompt_var.set(cell)
    # Keep owner references alive for the duration of the context so object ids cannot be reused.
    owner_refs = _dedupe_owners(owners)
    owner_ids = tuple(id(owner) for owner in owner_refs)
    for owner_id in owner_ids:
        _live_oauth_prompts_by_owner.setdefault(owner_id, []).append(fn)
    if push_process_global:
        _process_live_oauth_prompts.append(fn)
    try:
        yield
    finally:
        cell[0] = None
        for owner_id in owner_ids:
            stack = _live_oauth_prompts_by_owner.get(owner_id)
            if stack:
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx] is fn:
                        stack.pop(idx)
                        break
                if not stack:
                    _live_oauth_prompts_by_owner.pop(owner_id, None)
        if push_process_global:
            for idx in range(len(_process_live_oauth_prompts) - 1, -1, -1):
                if _process_live_oauth_prompts[idx] is fn:
                    _process_live_oauth_prompts.pop(idx)
                    break
        _live_oauth_prompt_var.reset(token)


__all__ = [
    "LiveOAuthCallbackPromptFn",
    "OAuthCallbackPromptRequest",
    "resolve_live_oauth_callback_prompt",
    "use_live_oauth_callback_prompt",
]
