"""Route full-host ACP addresses without probing more than one store format."""

from __future__ import annotations

import os
from hashlib import sha256
from typing import TYPE_CHECKING

from acp.exceptions import RequestError

if TYPE_CHECKING:
    from fast_agent.session import Session, SessionManager, StoredSession


def uses_journal(manager: SessionManager) -> bool:
    from fast_agent.session import SessionManager

    return isinstance(manager, SessionManager) and manager.format_version == 9


def _prefix(manager: SessionManager) -> str:
    # A slash cannot occur in a v8 ID. This is routing, not authentication.
    scope = sha256(os.fsencode(manager.base_dir) + b"\0" + os.fsencode(manager.workspace_dir))
    return f"acp-v9/{scope.hexdigest()}/"


def wire_id(manager: SessionManager, target: Session | StoredSession) -> str:
    if not uses_journal(manager):
        return target.session_id
    from fast_agent.session import StoredSession

    if isinstance(target, StoredSession):
        instance = target.instance
    else:
        assert target.journal is not None
        instance = target.journal.snapshot.manifest.instance
    if not instance:
        raise ValueError("Missing journal instance")
    return f"{_prefix(manager)}{target.session_id}/{instance}"


def request_id(manager: SessionManager, address: str) -> str:
    """Check untrusted protocol input before any lookup. Check the instance again under lease."""
    if not uses_journal(manager):
        if "/" in address or "\\" in address or address != address.strip():
            raise RequestError.session_not_found(address)
        return address

    from fast_agent.session.journal import application, wire

    prefix = _prefix(manager)
    if not address.startswith(prefix):
        raise RequestError.session_not_found(address)
    name, _, instance = address[len(prefix) :].partition("/")
    try:
        wire.FILE_ID.validate_python(instance, strict=True)
        return application.SESSION_ID.validate_python(name, strict=True)
    except ValueError as exc:
        raise RequestError.session_not_found(address) from exc


def storage_id(address: str) -> str:
    """Local key for an already issued or verified live session, never for requests."""
    return address.split("/")[2] if address.startswith("acp-v9/") else address
