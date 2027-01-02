"""Authentication language shared by the MCP picker, editor and connection inspector."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text

from fast_agent.ui.live.styles import resolve_style

if TYPE_CHECKING:
    from fast_agent.mcp.server_config import McpConnectionDisplay


def auth_parts(mode: str | None, *, oauth_succeeded: bool) -> tuple[str, list[tuple[str, str]]]:
    """Only a successful authenticated request merits a green live status."""
    if oauth_succeeded:
        return "OAuth", [("Signed in", "state.ok_tick")]
    if mode == "oauth":
        return "OAuth", [("Configured", "focus")]
    if mode in ("auto", "headers_auto"):
        # Incidental headers (e.g. a Space proxy token) say nothing about MCP sign-in.
        return "OAuth", [("Enabled by default", "focus")]
    if mode == "none":
        return "OAuth", [("Disabled", "text")]
    if not mode:
        return "", []
    label = {
        "bearer": "Bearer token configured",
        "header": "Authorization header",
        "headers": "HTTP headers configured",
        "forwarded": "Hugging Face forwarding",
        "provider_managed": "Provider managed",
    }.get(mode, mode)
    if mode in ("bearer", "header", "headers", "forwarded"):
        return "Auth", [(label, "text"), ("OAuth off", "muted")]
    return "Auth", [(label, "text")]


def auth_line(display: McpConnectionDisplay) -> Text:
    key, parts = auth_parts(display.auth_mode, oauth_succeeded=display.oauth_succeeded)
    line = Text()
    for label, slot in parts:
        line.append(" · " if line else f"{key}: ", style=resolve_style("muted"))
        line.append(label, style=resolve_style(slot))
    if display.oauth_previous:
        line.append(" · signed in earlier this session", style=resolve_style("muted"))
    return line
