"""Orientation hints for the splash, sourced from the live keymap registry, plus the text tier."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.cells import cell_len
from rich.text import Text

from fast_agent.ui.live.keymap_spec import build_shortcuts_card_rows
from fast_agent.ui.live.splash.core import (
    SplashContext,
    center_block,
    clamp01,
    reveal_text,
    stagger,
    vcenter,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fast_agent.ui.live.splash.core import Palette

# (group heading, [(card row, card label, splash wording)]) — keys come from the registry so
# the splash can never advertise a binding that the shortcuts card does not.
_FULL_GROUPS: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    (
        "write",
        (
            ("send", "send", "send"),
            ("send", "newline", "new line"),
            ("send", "editor", "open $EDITOR"),
            ("find", "history", "search history"),
        ),
    ),
    (
        "reach",
        (
            ("find", "commands", "commands"),
            ("find", "agents", "agents"),
            ("find", "files", "attach files"),
            ("find", "find file", "find file"),
        ),
    ),
    (
        "steer",
        (
            ("model", "agent", "switch agent"),
            ("model", "effort", "reasoning effort"),
            ("view", "view mode", "view mode"),
            ("view", "stats & mcp", "stats & MCP"),
        ),
    ),
)
_COMPACT_PICKS: tuple[tuple[str, str, str], ...] = (
    ("send", "send", "send"),
    ("find", "commands", "commands"),
    ("find", "agents", "agents"),
    ("find", "files", "files"),
)
_FOOTER_PICKS: tuple[tuple[str, str, str], ...] = (("exit", "ctrl+c", "quit"),)


def _registry(*, multiline: bool = False) -> dict[tuple[str, str], str]:
    table: dict[tuple[str, str], str] = {}
    for row, items in build_shortcuts_card_rows(multiline=multiline):
        for key, label, _state in items:
            table.setdefault((row, label), key)
    return table


def _key_for(table: dict[tuple[str, str], str], row: str, label: str) -> str:
    key = table.get((row, label), "")
    # Prefer the first alternative when the card lists several.
    if "/" in key and len(key) > 1:
        key = key.split("/", 1)[0]
    return key


def _shortcuts_key() -> str:
    return "? / F1"


def pick_pairs(
    picks: Sequence[tuple[str, str, str]], *, multiline: bool = False
) -> list[tuple[str, str]]:
    """Resolve ``(card row, card label, wording)`` picks to ``(key, wording)`` via the registry.

    ``("help", "", wording)`` yields the shortcuts key; ``^x`` row keys get their chord prefix.
    Picks whose binding is not on the shortcuts card are dropped rather than invented.
    """
    table = _registry(multiline=multiline)
    out: list[tuple[str, str]] = []
    for row, label, wording in picks:
        if row == "help":
            out.append((_shortcuts_key(), wording))
            continue
        key = _key_for(table, row, label)
        if key:
            out.append((f"^x {key}" if row == "^x" else key, wording))
    return out


def hint_pairs(mode: str = "full") -> list[tuple[str, str]]:
    """Flat ``(key, wording)`` list for variants that want their own hint layout."""
    table = _registry()
    picks = _COMPACT_PICKS if mode == "compact" else tuple(i for _, g in _FULL_GROUPS for i in g)
    pairs = [(_key_for(table, row, label), wording) for row, label, wording in picks]
    pairs.append((_shortcuts_key(), "all shortcuts"))
    return [(k, w) for k, w in pairs if k]


def _format_strip(palette: Palette, pairs: Sequence[tuple[str, str]], sep: str) -> Text:
    line = Text()
    for idx, (key, wording) in enumerate(pairs):
        if idx:
            line.append(sep, style=palette.muted)
        line.append(key, style=palette.key)
        line.append(f" {wording}", style=palette.label)
    return line


def hint_strip(palette: Palette, *, max_cols: int) -> Text:
    """Fit whole hints on one line, keeping the shortcuts hint as space gets tight."""
    pairs = hint_pairs("compact")
    line = _format_strip(palette, pairs, "  ·  ")
    if line.cell_len <= max_cols:
        return line
    while pairs:
        line = _format_strip(palette, pairs, "  ")
        if line.cell_len <= max_cols:
            return line
        if len(pairs) == 1:
            break
        del pairs[-2]  # The last pair opens all shortcuts.
    return Text()


def footer_line(palette: Palette) -> Text:
    line = Text()
    line.append("type to begin", style=palette.label)
    line.append("  ·  ", style=palette.muted)
    line.append(_shortcuts_key(), style=palette.key)
    line.append(" all shortcuts", style=palette.label)
    line.append("  ·  ", style=palette.muted)
    line.append("ctrl+c", style=palette.key)
    line.append(" ×2 quit", style=palette.label)
    return line


def hint_columns(palette: Palette, *, gap: int = 5, headings: bool = True) -> list[Text]:
    """Three grouped columns (write / reach / steer), left-aligned as one block."""
    table = _registry()
    columns: list[list[Text]] = []
    for heading, picks in _FULL_GROUPS:
        entries = [(_key_for(table, row, label), wording) for row, label, wording in picks]
        entries = [(k, w) for k, w in entries if k]
        key_w = max((cell_len(k) for k, _ in entries), default=0)
        col: list[Text] = []
        if headings:
            col.append(Text(heading.upper(), style=palette.muted))
        for key, wording in entries:
            line = Text()
            line.append(key.ljust(key_w), style=palette.key)
            line.append(f"  {wording}", style=palette.label)
            col.append(line)
        columns.append(col)
    widths = [max(cell_len(line.plain) for line in col) for col in columns]
    rows = max(len(col) for col in columns)
    out: list[Text] = []
    for r in range(rows):
        line = Text()
        for ci, col in enumerate(columns):
            cell = col[r] if r < len(col) else Text("")
            line.append_text(cell)
            if ci < len(columns) - 1:
                line.append(" " * (widths[ci] - cell_len(cell.plain) + gap))
        out.append(line)
    return out


def hint_block(
    ctx: SplashContext, *, max_cols: int | None = None, reveal: float | None = None
) -> list[Text]:
    """The standard hint block for the current tier / ``hints`` knob, left-aligned as a unit.

    ``reveal`` (0..1) staggers a typewriter reveal line by line; default follows ``ctx.visibility``.
    Returns ``[]`` when hints are off. Callers centre it with ``center_block``.
    """
    mode = ctx.params.hint_mode
    if mode == "off":
        return []
    palette = ctx.palette
    cols = ctx.cols if max_cols is None else max_cols
    lines: list[Text]
    if mode == "full" and ctx.tier == "full":
        lines = [*hint_columns(palette), Text(""), footer_line(palette)]
        if any(line.cell_len > cols for line in lines):
            lines = [hint_strip(palette, max_cols=cols)]
    else:
        lines = [hint_strip(palette, max_cols=cols)]
    p = ctx.visibility if reveal is None else clamp01(reveal)
    if p < 1:
        lines = [reveal_text(line, stagger(p, i, len(lines), 0.7)) for i, line in enumerate(lines)]
    return lines


def identity_line(ctx: SplashContext) -> Text:
    """``fast-agent 0.9.x · agent · model`` (parts omitted when unknown)."""
    palette = ctx.palette
    line = Text()
    line.append("fast-agent", style=f"bold {palette.accent}")
    for part in (ctx.version, ctx.agent, ctx.model):
        if part:
            line.append("  ·  ", style=palette.muted)
            line.append(part, style=palette.muted)
    return line


def render_text_splash(ctx: SplashContext) -> list[Text]:
    """Text-only splash for narrow ("mobile") or very short panes. No braille art."""
    palette = ctx.palette
    p = ctx.visibility
    head = Text()
    head.append("❯ ", style=f"bold {palette.accent}")
    head.append("fast-agent", style="bold")
    if ctx.version and ctx.cols >= 24:
        head.append(f"  {ctx.version}", style=palette.muted)
    lines: list[Text] = [head]
    if ctx.params.hint_mode != "off" and ctx.rows >= 6:
        pairs = hint_pairs("compact")
        key_w = max(cell_len(k) for k, _ in pairs)
        lines.append(Text(""))
        for key, wording in pairs[: max(0, ctx.rows - 3)]:
            line = Text()
            line.append(key.ljust(key_w), style=palette.key)
            line.append(f"  {wording}", style=palette.label)
            lines.append(line)
    if p < 1:
        lines = [reveal_text(line, stagger(p, i, len(lines), 0.6)) for i, line in enumerate(lines)]
    return vcenter(center_block(lines, ctx.cols), ctx.rows, bias=0.4)
