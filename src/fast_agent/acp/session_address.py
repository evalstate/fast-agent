"""Route full-host ACP addresses to an exact workspace and journal instance."""

from __future__ import annotations

import os
from hashlib import sha256
from typing import TYPE_CHECKING

from acp.exceptions import RequestError

if TYPE_CHECKING:
    from fast_agent.session import Session, SessionManager, StoredSession


def _prefix(manager: SessionManager) -> str:
    # A slash cannot occur in a v8 ID. This is routing, not authentication.
    scope = sha256(os.fsencode(manager.base_dir) + b"\0" + os.fsencode(manager.workspace_dir))
    return f"acp-v9/{scope.hexdigest()}/"


def wire_id(manager: SessionManager, target: Session | StoredSession) -> str:
    from fast_agent.session import StoredSession

    if isinstance(target, StoredSession):
        instance = target.instance
    else:
        instance = target.journal.snapshot.manifest.instance
    if not instance:
        raise ValueError("Missing journal instance")
    return f"{_prefix(manager)}{target.session_id}/{instance}"


def request_target(manager: SessionManager, address: str) -> tuple[str, str]:
    """Check untrusted protocol input before any lookup. Check the instance again under lease."""
    from fast_agent.session.journal import application, wire

    prefix = _prefix(manager)
    if not address.startswith(prefix):
        try:
            application.SESSION_ID.validate_python(address, strict=True)
        except ValueError:
            raise RequestError.session_not_found(address) from None
        # A legacy ID does not pin a workspace or instance. Never resolve it
        # against either store, even if it would match a migrated journal.
        raise RequestError(
            -32002,
            "Resource not found",
            {
                "sessionId": address,
                "reason": (
                    "Use the session ID returned by your ACP client's session list. "
                    "For an unmigrated v8 session, first run "
                    "`fast-agent session migrate --apply` in the original workspace and home, "
                    "then refresh the list."
                ),
            },
        )
    name, _, instance = address[len(prefix) :].partition("/")
    try:
        return (
            application.SESSION_ID.validate_python(name, strict=True),
            wire.FILE_ID.validate_python(instance, strict=True),
        )
    except ValueError as exc:
        raise RequestError.session_not_found(address) from exc


def storage_id(address: str) -> str:
    """Local key for an already issued or verified live session, never for requests."""
    return address.split("/")[2] if address.startswith("acp-v9/") else address
