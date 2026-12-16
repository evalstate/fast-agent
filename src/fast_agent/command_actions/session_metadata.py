"""Shared display metadata for plugins that extend /session."""

from __future__ import annotations


def with_native_session_hint(description: str) -> str:
    """Keep the plugin text and point to native session management."""
    return f"{description} · Manage: /session list|resume|…"
