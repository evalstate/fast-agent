"""Unified mid-turn slash command policy shared by Stream and Workbench hosts."""

from __future__ import annotations

from typing import Literal

from fast_agent.types.view_mode import VIEW_MODE_NAMES

SlashMidTurnAction = Literal["IMMEDIATE", "DEFER"]

LEGACY_VIEW_COMMANDS = {f"/{level}": level for level in VIEW_MODE_NAMES}

# Pure UI/view commands that never print into the transcript mid-turn.
_ALWAYS_IMMEDIATE_HEADS: frozenset[str] = frozenset(
    {
        "/stop",
        "/view",
        *LEGACY_VIEW_COMMANDS,
        "/inspector",
        "/copy",
        "/queue",
    }
)

# Commands whose listed subcommands open an interactive sheet mid-turn.
# Forms that fall back to text (e.g. pagination/output flags on /skills) are
# deferred by their handler so nothing prints into the running stream.
_IMMEDIATE_SUBCOMMANDS: dict[str, frozenset[str]] = {
    "/mcp": frozenset({"", "status", "list", "cache", "discover"}),
    "/events": frozenset({"", "select"}),
    "/tools": frozenset({"", "select", "browse", "explore"}),
    "/skills": frozenset(
        {
            "",
            "list",
            "available",
            "marketplace",
            "browse",
            "search",
            "find",
            "registry",
            "source",
            "discover",
        }
    ),
    "/model": frozenset({"switch"}),
    "/models": frozenset({""}),
    "/a2a": frozenset({"", "list", "status", "tasks", "card", "transport"}),
    "/image-gen": frozenset({""}),
    "/imagegen": frozenset({""}),
}

_SKILLS_BARE_ONLY_SUBS: frozenset[str] = frozenset({"", "list", "registry", "source"})
_SKILLS_HELP_TOKENS: frozenset[str] = frozenset({"help", "--help", "-h", "?"})
_DISCOVER_DEFERRED_SUBS: frozenset[str] = frozenset({"tools", "allow", "help", "--help", "-h", "?"})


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
    When ``is_turn_active`` is True, a slash command returns ``"IMMEDIATE"`` only
    if it opens an interactive sheet or performs a pure UI/view action that
    prints nothing into the transcript. Text-printing commands, mutating
    commands, shell escapes (``!``), agent switches/mentions (``@``/``#``),
    unknown/plugin commands, and plain user messages return ``"DEFER"``.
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

    if head == "/discover":
        sub = parts[1].lower() if len(parts) > 1 else ""
        return "DEFER" if sub in _DISCOVER_DEFERRED_SUBS else "IMMEDIATE"

    allowed_subs = _IMMEDIATE_SUBCOMMANDS.get(head)
    if allowed_subs is None:
        return "DEFER"

    sub = parts[1].lower() if len(parts) > 1 else ""
    if sub not in allowed_subs:
        return "DEFER"

    if head == "/skills":
        if sub in _SKILLS_BARE_ONLY_SUBS:
            return "IMMEDIATE" if len(parts) <= 2 else "DEFER"
        for tok in parts[2:]:
            low = tok.lower()
            is_registry_flag = low in ("--registry", "-r") or low.startswith("--registry=")
            # Help and output/pagination flags print text instead of opening the sheet.
            if low in _SKILLS_HELP_TOKENS or (low.startswith("-") and not is_registry_flag):
                return "DEFER"
        return "IMMEDIATE"

    if head == "/mcp" and sub == "discover":
        if any(tok.lower() in _SKILLS_HELP_TOKENS for tok in parts[2:]):
            return "DEFER"
        return "IMMEDIATE"

    if head == "/a2a" and sub in {"status", "tasks", "card", "transport"}:
        return "IMMEDIATE" if len(parts) <= 3 else "DEFER"

    return "IMMEDIATE" if len(parts) <= 2 else "DEFER"


__all__ = [
    "SlashMidTurnAction",
    "classify_live_slash_input",
    "normalize_live_command_input",
]
