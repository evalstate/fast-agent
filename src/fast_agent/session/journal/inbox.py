"""Durable text handoff for trusted producers, separate from model and CLI input."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .projection import Conflict
from .records import Parked

if TYPE_CHECKING:
    from .conversation import Objects
    from .records import Origin
    from .runtime import LocalSession

_MAX_BYTES = 256 * 1024


def _encode(text: str) -> bytes:
    data = text.encode()
    if not text.strip() or len(data) > _MAX_BYTES:
        raise ValueError("expected a non-empty delivery of at most 256 KiB")
    return data


def prepare(
    live: LocalSession, origin: Origin, delivery: str, text: str, objects: Objects
) -> Parked | None:
    """The sending host, not the payload, supplies a captured origin and stable ID."""
    if not delivery.isprintable() or any(c.isspace() for c in delivery):
        raise ValueError("expected a single printable delivery ID")
    if origin.instance != live.view.instance or origin.agent != live.name:
        raise Conflict("foreign delivery origin")
    live.view.check_delivery(origin)
    data = _encode(text)
    previous = live.view.inbox.get(delivery)
    if previous is None:
        return Parked(origin=origin, delivery=delivery, message=objects.put(data))
    if previous.origin != origin or not previous.message.matches(data):
        raise Conflict("delivery ID reused for different content")
    return None


def body(live: LocalSession, delivery: str) -> str:
    ref = live.view.inbox[delivery].message
    if ref.size > _MAX_BYTES:
        raise ValueError("oversized delivery")
    text = live.snapshot.read(ref).decode()
    _encode(text)
    return text
