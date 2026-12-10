"""Unified mid-turn slash command policy shared by Stream and Workbench hosts."""

from __future__ import annotations

from typing import Literal

SlashMidTurnAction = Literal["IMMEDIATE", "DEFER"]

_ALWAYS_IMMEDIATE_HEADS: frozenset[str] = frozenset(
    {
        "/help",
        "/minimal",
        "/calm",
        "/detail",
        "/inspector",
        "/copy",
        "/stop",
        "/status",
        "/usage",
        "/system",
        "/markdown",
        "/environment",
        "/commands",
        "/check",
        "/warm",
        "/queue",
    }
)

_IMMEDIATE_SUBCOMMANDS: dict[str, frozenset[str]] = {
    "/mcp": frozenset({"", "status", "list"}),
    "/tools": frozenset({"", "select", "add", "list", "view", "ptc", "cache"}),
    "/skills": frozenset(
        {
            "",
            "list",
            "help",
            "--help",
            "-h",
            "?",
            "available",
            "marketplace",
            "browse",
            "search",
            "find",
            "registry",
            "source",
        }
    ),
    "/sessions": frozenset({"", "list"}),
    "/session": frozenset({"", "list"}),
    "/history": frozenset({"", "overview", "show", "detail", "review"}),
    "/model": frozenset({"", "status", "switch"}),
    "/models": frozenset({""}),
    "/a2a": frozenset({"", "list", "status", "tasks", "card", "transport", "help"}),
    "/process": frozenset({"", "list", "status"}),
    "/processes": frozenset({"", "list", "status"}),
    "/events": frozenset({"", "list", "status"}),
    "/tasks": frozenset({"", "list", "status"}),
    "/subagents": frozenset({"", "list", "status"}),
}


def normalize_live_command_input(raw_text: str) -> str:
    """Collapse multiline slash commands into a single space-separated line.

    Only transforms input whose leading non-whitespace character is ``/`` and
    that contains a line break; ``!shell``, ``@agent``, ``#agent``, and plain
    prose are returned untouched.
    """
    if ("\n" not in raw_text and "\r" not in raw_text) or not raw_text.lstrip().startswith("/"):
        return raw_text
    return " ".join(ln.strip() for ln in raw_text.splitlines() if ln.strip())


def classify_live_slash_input(
    raw_text: str,
    *,
    is_turn_active: bool,
) -> SlashMidTurnAction:
    """Classify whether ``raw_text`` should run immediately or defer while a turn is active.

    When ``is_turn_active`` is False, all inputs return ``"IMMEDIATE"``.
    When ``is_turn_active`` is True, only read-only/UI slash commands and safe
    read-only subcommands return ``"IMMEDIATE"``; mutating commands, shell
    escapes (``!``), agent switches/mentions (``@``/``#``), unknown/plugin
    commands, and plain user messages return ``"DEFER"``.
    """
    if not is_turn_active:
        return "IMMEDIATE"

    stripped = normalize_live_command_input(raw_text).strip()
    if not stripped.startswith("/"):
        return "DEFER"

    parts = stripped.split()
    head = parts[0].lower()
    if head in _ALWAYS_IMMEDIATE_HEADS:
        return "IMMEDIATE"

    allowed_subs = _IMMEDIATE_SUBCOMMANDS.get(head)
    if allowed_subs is None:
        return "DEFER"

    sub = parts[1].lower() if len(parts) > 1 else ""
    if sub not in allowed_subs:
        return "DEFER"

    if head == "/tools" and sub == "cache":
        sub2 = parts[2].lower() if len(parts) > 2 else ""
        return "IMMEDIATE" if sub2 in ("", "status") else "DEFER"

    if head == "/skills" and sub in ("registry", "source"):
        return "IMMEDIATE" if len(parts) == 2 else "DEFER"

    if head == "/model":
        if len(parts) == 1:
            return "IMMEDIATE"
        if len(parts) == 2 and sub in ("status", "switch"):
            return "IMMEDIATE"
        return "DEFER"

    if head == "/models":
        return "IMMEDIATE" if len(parts) == 1 else "DEFER"

    return "IMMEDIATE"


__all__ = [
    "SlashMidTurnAction",
    "classify_live_slash_input",
    "normalize_live_command_input",
]
