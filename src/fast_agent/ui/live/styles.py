"""ANSI-16 semantic palette, glyph vocabulary, width tiers, and pure syntax highlighting for `--live`."""

from __future__ import annotations

import functools
import io
import math
import os
import re
import tokenize
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from rich.cells import cell_len, set_cell_size
from rich.errors import MarkupError
from rich.style import Style
from rich.text import Span, Text

from fast_agent.types.view_mode import VIEW_MODE_NAMES, LiveDetailLevel
from fast_agent.ui.context_usage_display import (
    resolve_compaction_trigger_fraction,
    resolve_context_severity,
)
from fast_agent.utils.links import parse_link_uri

if TYPE_CHECKING:
    from collections.abc import Collection

    from fast_agent.ui.live.model import WorldStateSnapshot

type WidthTier = Literal["xs", "s", "m", "l"]
type GlyphMode = Literal["auto", "unicode", "ascii"]
type DisclosureLevel = LiveDetailLevel


_DISCLOSURE_LEVELS = tuple(VIEW_MODE_NAMES)


def view_mode_toast(level: DisclosureLevel) -> str:
    return f"View Mode: {VIEW_MODE_NAMES[level]}"


def cycle_disclosure_level(current: DisclosureLevel, *, reverse: bool = False) -> DisclosureLevel:
    """Cycle through Live view modes, wrapping in either direction."""
    index = _DISCLOSURE_LEVELS.index(current) + (-1 if reverse else 1)
    return _DISCLOSURE_LEVELS[index % len(_DISCLOSURE_LEVELS)]


# Semantic ANSI-16 + SGR style table (zero 24-bit RGB, zero background fills except focus/needs_you).
LIVE_STYLES: dict[str, str] = {
    "text": "default",
    "strong": "bold",
    "muted": "dim",
    "structure": "dim bright_black",
    "emph": "italic",
    "muted_emph": "dim italic",
    "link": "cyan underline",
    "struck": "strike",
    "role.user": "blue",
    "role.user_strong": "bold blue",
    "role.assistant": "green",
    "role.assistant_strong": "bold green",
    "role.tool": "magenta",
    "role.tool_strong": "bold magenta",
    "role.peer": "cyan",
    "role.peer_dim": "dim cyan",
    "role.peer_strong": "bold cyan",
    "role.system": "yellow",
    "state.running": "yellow",
    "state.pulse": "green",
    "state.loading": "bold cyan",
    "state.cursor": "bold bright_green",
    "state.ok": "dim",
    "state.ok_dim": "dim green",
    "state.warn_dim": "dim yellow",
    "state.fail_dim": "dim red",
    "state.ok_tick": "green",
    "state.fail": "red",
    "state.attention": "bold yellow",
    "state.critical": "bold red",
    "focus": "bold cyan",
    "row.cursor": "reverse",
    "code.edge": "dim bright_black",
    "code.pill": "bright_black reverse",
    "pill.idle": "bright_black reverse",
    "pill.active": "bold cyan reverse",
    "attachment.tile": "cyan reverse",
    "attachment.tile_missing": "red reverse",
    "tab.active": "bold cyan underline",
    "tree.branch": "dim magenta",
    "needs_you": "reverse yellow",
    "diff.add": "green",
    "diff.del": "red",
    "diff.word": "bold",
    "syntax.keyword": "magenta",
    "syntax.string": "green",
    "syntax.number": "yellow",
    "syntax.comment": "bright_black italic",
    "syntax.function": "blue",
    "syntax.type": "cyan",
    "syntax.decorator": "cyan",
    "syntax.operator": "cyan",
    "syntax.sandbox_call": "bold blue",
    "mcp.req": "yellow",
    "mcp.resp": "blue",
    "mcp.notif": "cyan",
    "mcp.ping": "dim green",
}

AGENT_IDENTITY_HUES: tuple[str, ...] = ("green", "cyan", "yellow", "magenta", "blue")


@dataclass(frozen=True, slots=True)
class GlyphSet:
    rail: str
    user_arrow: str
    assistant_arrow: str
    idle: str
    running: str
    done: str
    done_dot: str
    fail: str
    cancelled: str
    needs_you: str
    thought: str
    wake: str
    background: str
    ui_resource: str
    compacted: str
    attach: str
    queued: str
    tree_mid: str
    tree_last: str
    expand_closed: str
    expand_open: str
    turn_rule: str
    elision: str
    ext_link: str
    spinner_frames: tuple[str, ...]
    braille_pulse_frames: tuple[str, ...] = (
        "⠆      ",
        "⠶      ",
        "⠰⠆     ",
        " ⠶     ",
        " ⠰⠆    ",
        "  ⠶    ",
        "  ⠰⠆   ",
        "   ⠶   ",
        "   ⠰⠆  ",
        "    ⠶  ",
        "    ⠰⠆ ",
        "     ⠶ ",
        "     ⠰⠆",
        "      ⠶",
        "      ⠰",
        "       ",
    )
    braille_pulse_reverse_frames: tuple[str, ...] = (
        "      ⠰",
        "      ⠶",
        "     ⠰⠆",
        "     ⠶ ",
        "    ⠰⠆ ",
        "    ⠶  ",
        "   ⠰⠆  ",
        "   ⠶   ",
        "  ⠰⠆   ",
        "  ⠶    ",
        " ⠰⠆    ",
        " ⠶     ",
        "⠰⠆     ",
        "⠶      ",
        "⠆      ",
        "       ",
    )
    compacting_frames: tuple[str, ...] = (
        "⣿⣿⣿⣿⣿⣿⣿",
        "⣶⣶⣶⣶⣶⣶⣶",
        "⣤⣤⣤⣤⣤⣤⣤",
        "⣀⣀⣀⣀⣀⣀⣀",
        "       ",
    )
    conduit_border_left: str = "▏"
    conduit_border_right: str = "▕"
    stream_cursor: str = "●"
    prompt: str = "❯"
    prompt_multiline: str = "▎"
    queued_rail: str = "┋"
    menu_cursor: str = "›"
    tab_cue: str = "⇥ tab"
    dot_sep: str = " · "
    arrow_up: str = "↑"
    arrow_down: str = "↓"
    arrow_right: str = "→"
    ellipsis: str = "…"


UNICODE_GLYPHS = GlyphSet(
    rail="▎",
    user_arrow="▶",
    assistant_arrow="◀",
    idle="○",
    running="●",
    done="✓",
    done_dot="●",
    fail="✗",
    cancelled="×",
    needs_you="◆",
    thought="∴",
    wake="↻",
    background="▷",
    ui_resource="▣",
    compacted="⇣",
    attach="⊕",
    queued="⧗",
    tree_mid="├─",
    tree_last="╰─",
    expand_closed="▸",
    expand_open="▾",
    turn_rule="──",
    elision="⋯",
    ext_link="↗",
    spinner_frames=("●",),
)

ASCII_GLYPHS = GlyphSet(
    rail="|",
    user_arrow=">",
    assistant_arrow="<",
    idle="o",
    running="*",
    done="ok",
    done_dot="*",
    fail="x",
    cancelled="x",
    needs_you="!",
    thought="~",
    wake="@",
    background=">",
    ui_resource="#",
    compacted="v",
    attach="+",
    queued="..",
    tree_mid="|-",
    tree_last="\\-",
    expand_closed=">",
    expand_open="v",
    turn_rule="--",
    elision="...",
    ext_link="^",
    spinner_frames=("*",),
    braille_pulse_frames=("|----", "-|---", "--|--", "---|--", "----|", "-----"),
    braille_pulse_reverse_frames=("----|", "---|--", "--|--", "-|---", "|----", "-----"),
    compacting_frames=("#" * 5, "=" * 5, "-" * 5, "." * 5, " " * 5),
    conduit_border_left="[",
    conduit_border_right="]",
    stream_cursor="*",
    prompt=">",
    prompt_multiline="|",
    queued_rail=":",
    menu_cursor=">",
    tab_cue="tab",
    dot_sep=" . ",
    arrow_up="^",
    arrow_down="v",
    arrow_right="->",
    ellipsis="...",
)


def no_color_enabled(env: dict[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    return bool(source.get("NO_COLOR"))


def resolve_glyph_set(mode: GlyphMode = "auto", *, env: dict[str, str] | None = None) -> GlyphSet:
    if mode == "ascii":
        return ASCII_GLYPHS
    if mode == "unicode":
        return UNICODE_GLYPHS
    source = os.environ if env is None else env
    term = source.get("TERM", "").lower()
    if term in ("linux", "vt100", "vt220", "dumb"):
        return ASCII_GLYPHS
    return UNICODE_GLYPHS


def resolve_style(slot: str, *, no_color: bool | None = None) -> Style:
    is_no_color = no_color_enabled() if no_color is None else no_color
    raw = LIVE_STYLES.get(slot, slot)
    if not is_no_color:
        return Style.parse(raw)
    # Preserve typographic weight/emphasis/reverse while stripping hue in NO_COLOR mode.
    keep = [
        part
        for part in raw.split()
        if part in ("bold", "dim", "italic", "underline", "reverse", "strike")
    ]
    return Style.parse(" ".join(keep)) if keep else Style()


def step_done_style(detail: DisclosureLevel, *, no_color: bool) -> Style:
    return resolve_style(
        "state.ok_dim" if detail == "minimal" else "state.ok_tick", no_color=no_color
    )


def agent_identity_color(agent_name: str, *, no_color: bool | None = None) -> str:
    if no_color if no_color is not None else no_color_enabled():
        return "bold"
    digest = sum((idx + 1) * ord(ch) for idx, ch in enumerate(agent_name))
    return AGENT_IDENTITY_HUES[digest % len(AGENT_IDENTITY_HUES)]


def width_tier(cols: int) -> WidthTier:
    if cols < 60:
        return "xs"
    if cols < 80:
        return "s"
    if cols < 120:
        return "m"
    return "l"


def render_context_gauge(
    percent: float | None,
    *,
    tier: WidthTier,
    ascii_mode: bool = False,
) -> str:
    if percent is None:
        return ""
    clamped = max(0.0, min(100.0, percent))
    cells = 3 if tier in ("xs", "s") else 5
    if ascii_mode:
        filled = round((clamped / 100.0) * cells)
        return "[" + ("#" * filled) + ("-" * (cells - filled)) + "]"
    braille_steps = ("⠀", "⡀", "⡄", "⡆", "⡇", "⣇", "⣧", "⣷", "⣿")
    total_units = cells * 8
    filled_units = round((clamped / 100.0) * total_units)
    out: list[str] = []
    for i in range(cells):
        cell_units = max(0, min(8, filled_units - i * 8))
        out.append(braille_steps[cell_units])
    return "".join(out)


def resolve_world_context_pct(world: WorldStateSnapshot) -> float | None:
    """Return context usage percent, deriving it from tokens when only the window is known."""
    if world.context_used_pct is not None:
        return world.context_used_pct
    window = world.context_window_max
    if window is not None and window > 0 and world.context_tokens_used >= 0:
        return world.context_tokens_used / window * 100.0
    return None


def render_conduit_context_gauge(
    world: WorldStateSnapshot,
    *,
    cells: int,
    ascii_mode: bool = False,
    no_color: bool | None = None,
) -> Text:
    """Render the idle conduit gauge: mid-row context fill plus a full-height compaction post."""
    pct = resolve_world_context_pct(world)
    if pct is None and world.context_window_max is None:
        return Text(" " * cells)

    safe_pct = max(0.0, min(100.0, pct or 0.0))
    trigger_frac = resolve_compaction_trigger_fraction(
        context_window=world.context_window_max,
        compaction_trigger_tokens=world.compaction_trigger_tokens,
        compaction_auto=world.compaction_auto,
    )
    severity = resolve_context_severity(
        context_used_pct=pct,
        context_tokens=world.context_tokens_used,
        context_window=world.context_window_max,
        compaction_trigger_tokens=world.compaction_trigger_tokens,
        compaction_auto=world.compaction_auto,
    )
    if severity == "critical":
        fill_s = post_s = resolve_style("state.fail_dim", no_color=no_color)
    elif severity == "warn":
        fill_s = post_s = resolve_style("state.warn_dim", no_color=no_color)
    else:
        fill_s = resolve_style("muted", no_color=no_color)
        post_s = resolve_style("code.edge", no_color=no_color)

    width = cells if ascii_mode else cells * 2
    fill = 0 if safe_pct <= 0.0 else max(1, min(width, int(round(safe_pct * width / 100.0))))
    post = (
        min(width - 1, int(math.floor(trigger_frac * width))) if trigger_frac is not None else None
    )

    out = Text()
    if ascii_mode:
        for i in range(cells):
            if i < fill:
                out.append("=", style=fill_s)
            elif i == post:
                out.append("|", style=post_s)
            else:
                out.append(" ", style=fill_s)
        return out

    for cell in range(cells):
        x0 = cell * 2
        x1 = x0 + 1
        mask = 0
        if x0 < fill:
            mask |= 0x06
        if x1 < fill:
            mask |= 0x30
        has_fill = mask != 0
        if x0 == post:
            mask |= 0x47
        elif x1 == post:
            mask |= 0xB8
        out.append(chr(0x2800 + mask), style=post_s if (mask and not has_fill) else fill_s)
    return out


def truncate_text_cells(text: Text, max_cells: int, *, ellipsis: str = "…") -> Text:
    if max_cells <= 0:
        return Text()
    plain_cells = cell_len(text.plain)
    if plain_cells <= max_cells:
        return text.copy()
    ell_cells = cell_len(ellipsis)
    if max_cells <= ell_cells:
        return Text(set_cell_size(ellipsis, max_cells), style="dim")
    copied = text.copy()
    copied.truncate(max_cells, overflow="ellipsis")
    return copied


_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])")


def sanitize_osc_text(value: str) -> str:
    """Strip C0, DEL, and C1 control bytes so untrusted text can never inject OSC/CSI."""
    return "".join(
        ch for ch in value if ord(ch) >= 0x20 and ord(ch) != 0x7F and not (0x80 <= ord(ch) <= 0x9F)
    )


def sanitize_display_text(value: str, *, preserve_newlines: bool = True, tab_size: int = 4) -> str:
    """Strip untrusted ANSI escapes, CR, C0, DEL, and C1 controls at payload boundaries."""
    if not value:
        return ""
    cleaned = _ANSI_ESCAPE_RE.sub("", value.replace("\r\n", "\n").replace("\r", "\n"))
    if tab_size > 0 and "\t" in cleaned:
        cleaned = cleaned.expandtabs(tab_size)
    out: list[str] = []
    for ch in cleaned:
        code = ord(ch)
        if ch == "\n":
            out.append("\n" if preserve_newlines else " ")
        elif code >= 0x20 and code != 0x7F and not (0x80 <= code <= 0x9F):
            out.append(ch)
    return "".join(out)


def format_osc8_link(uri: str, label: str) -> str:
    safe_label = sanitize_osc_text(label)
    if not safe_label or parse_link_uri(uri) is None:
        return safe_label
    return f"\x1b]8;;{uri}\x1b\\{safe_label}\x1b]8;;\x1b\\"


_ALLOWED_ANSI16_COLOR_NAMES = frozenset(
    {
        "default",
        "black",
        "red",
        "green",
        "yellow",
        "blue",
        "magenta",
        "cyan",
        "white",
        "bright_black",
        "bright_red",
        "bright_green",
        "bright_yellow",
        "bright_blue",
        "bright_magenta",
        "bright_cyan",
        "bright_white",
    }
)

_AUTO_URL_RE = re.compile(r"""(?:https?|file)://[^\s<>"'`]+""")


def make_link_style(
    uri: str,
    *,
    base_style: Style | None = None,
    no_color: bool | None = None,
) -> Style:
    """Create an ANSI-16 link ``Style`` with a sanitized OSC-8 target URI."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    visual = base_style if base_style is not None else resolve_style("link", no_color=is_no_color)
    if parse_link_uri(uri) is None:
        return visual
    return visual + Style(underline=True, link=uri)


def sanitize_style_ansi16(style: Style | str | None, *, no_color: bool = False) -> Style:
    """Coerce an arbitrary Rich ``Style`` to strict ANSI-16 + sanitized OSC-8 link (zero RGB)."""
    if style is None:
        return Style()
    if isinstance(style, str):
        if not style.strip():
            return Style()
        try:
            parsed = Style.parse(style)
        except Exception:
            return Style()
    else:
        parsed = style

    safe_link = parsed.link if parsed.link and parse_link_uri(parsed.link) else None
    fg_color: str | None = None
    if not no_color and parsed.color is not None:
        cname = parsed.color.name
        if cname in _ALLOWED_ANSI16_COLOR_NAMES:
            fg_color = cname
        elif safe_link:
            fg_color = "cyan"

    if not no_color and safe_link and fg_color is None:
        fg_color = "cyan"

    # Stacked charts use the background for the second series in a split cell.
    bg_color = parsed.bgcolor.name if not no_color and parsed.bgcolor is not None else None
    return Style(
        color=fg_color,
        bgcolor=bg_color if bg_color in _ALLOWED_ANSI16_COLOR_NAMES else None,
        bold=parsed.bold,
        dim=parsed.dim,
        italic=parsed.italic,
        underline=True if safe_link else parsed.underline,
        strike=parsed.strike,
        reverse=parsed.reverse,
        link=safe_link or None,
    )


def _trim_auto_url(raw: str) -> tuple[str, str]:
    """Split trailing sentence punctuation and unbalanced closing brackets from a bare URL."""
    url = raw
    trailing = ""
    while url:
        last = url[-1]
        if last in ".,;:!?":
            trailing = last + trailing
            url = url[:-1]
            continue
        if last == ")" and url.count(")") > url.count("("):
            trailing = last + trailing
            url = url[:-1]
            continue
        if last == "]" and url.count("]") > url.count("["):
            trailing = last + trailing
            url = url[:-1]
            continue
        break
    return url, trailing


def sanitize_rich_text_ansi16(
    text: Text,
    *,
    no_color: bool | None = None,
    auto_link_urls: bool = True,
) -> Text:
    """Sanitize a Rich ``Text`` to strict ANSI-16 styles while preserving/auto-linking URLs."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    raw_plain = text.plain
    if not raw_plain:
        return Text()

    # Fast path when no control characters need stripping from plain text
    if "\x1b" not in raw_plain and "\r" not in raw_plain and "\t" not in raw_plain:
        base = sanitize_style_ansi16(text.style, no_color=is_no_color)
        out = Text(raw_plain, style=base, no_wrap=text.no_wrap)
        linked_ranges: list[tuple[int, int]] = []
        for span in text.spans:
            if span.end <= span.start:
                continue
            s_style = sanitize_style_ansi16(span.style, no_color=is_no_color)
            if s_style:
                out.spans.append(Span(span.start, span.end, s_style))
            if s_style.link:
                linked_ranges.append((span.start, span.end))
        if auto_link_urls and "://" in raw_plain:
            for m in _AUTO_URL_RE.finditer(raw_plain):
                url, _ = _trim_auto_url(m.group(0))
                if not url:
                    continue
                start = m.start()
                end = start + len(url)
                if any(ls < end and le > start for ls, le in linked_ranges):
                    continue
                out.stylize(make_link_style(url, no_color=is_no_color), start, end)
        return out

    cleaned = sanitize_display_text(raw_plain, preserve_newlines=True)
    out = Text(
        cleaned,
        style=sanitize_style_ansi16(text.style, no_color=is_no_color),
        no_wrap=text.no_wrap,
    )
    if auto_link_urls and "://" in cleaned:
        for m in _AUTO_URL_RE.finditer(cleaned):
            url, _ = _trim_auto_url(m.group(0))
            if url:
                out.stylize(
                    make_link_style(url, no_color=is_no_color),
                    m.start(),
                    m.start() + len(url),
                )
    return out


def render_trusted_markup_ansi16(
    markup: str,
    *,
    no_color: bool | None = None,
    auto_link_urls: bool = True,
) -> Text:
    """Parse trusted Rich markup (e.g. plugin/command links) into strict ANSI-16 ``Text``."""
    cleaned_src = sanitize_display_text(markup, preserve_newlines=True)
    if not cleaned_src:
        return Text()
    try:
        parsed = Text.from_markup(cleaned_src)
    except MarkupError:
        parsed = Text(cleaned_src)
    return sanitize_rich_text_ansi16(parsed, no_color=no_color, auto_link_urls=auto_link_urls)


_STRING_TOKEN_TYPES = frozenset(
    {
        tokenize.STRING,
        *{
            t
            for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END")
            if (t := getattr(tokenize, name, None)) is not None
        },
    }
)

_PYTHON_KEYWORDS = frozenset(
    {
        "False",
        "None",
        "True",
        "and",
        "as",
        "assert",
        "async",
        "await",
        "break",
        "class",
        "continue",
        "def",
        "del",
        "elif",
        "else",
        "except",
        "finally",
        "for",
        "from",
        "global",
        "if",
        "import",
        "in",
        "is",
        "lambda",
        "match",
        "case",
        "nonlocal",
        "not",
        "or",
        "pass",
        "raise",
        "return",
        "try",
        "while",
        "with",
        "yield",
    }
)

_PYTHON_BUILTINS = frozenset(
    {
        "dict",
        "list",
        "set",
        "tuple",
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "len",
        "range",
        "enumerate",
        "zip",
        "sorted",
        "min",
        "max",
        "sum",
        "any",
        "all",
        "open",
        "print",
        "Exception",
        "RuntimeError",
        "ValueError",
        "TypeError",
        "KeyError",
    }
)

_DEFAULT_SANDBOX_CALLS = frozenset(
    {
        "shell",
        "bash",
        "process",
        "write_text_file",
        "edit_file",
        "read_text_file",
        "apply_patch",
        "attach_media",
        "store",
        "load",
        "stored",
        "show",
        "slice_file",
        "settle",
        "search_tools",
        "sessions_open",
        "sessions_read",
        "sessions_search",
    }
)

_PYGMENTS_LANG_ALIASES: dict[str, str] = {
    "sh": "bash",
    "shell": "bash",
    "zsh": "bash",
    "jsonl": "json",
    "yml": "yaml",
    "js": "javascript",
    "ts": "typescript",
    "md": "markdown",
    "pwsh": "powershell",
    "ps1": "powershell",
}


@functools.lru_cache(maxsize=64)
def _resolve_pygments_lexer(lang: str) -> object | None:
    """Return a Pygments lexer for ``lang``, or ``None`` for unknown languages."""
    from pygments.lexer import Lexer
    from pygments.lexers import get_lexer_by_name
    from pygments.util import ClassNotFound

    from fast_agent.ui.syntax_highlighting import shell_syntax_lexer

    normalized = _PYGMENTS_LANG_ALIASES.get(lang, lang)
    if not normalized:
        return None
    spec = shell_syntax_lexer(normalized)
    if isinstance(spec, Lexer):
        return spec
    try:
        return get_lexer_by_name(spec, stripnl=False, ensurenl=False)
    except ClassNotFound:
        return None


def _pygments_token_slot(ttype: object) -> str | None:
    """Map a Pygments token type strictly onto a ``syntax.*`` ANSI-16 semantic slot."""
    from pygments.token import Comment, Keyword, Name, Number, Operator, String

    if ttype in Comment:
        return "syntax.comment"
    if ttype in Keyword:
        return "syntax.keyword"
    if ttype in String:
        return "syntax.string"
    if ttype in Number:
        return "syntax.number"
    if ttype in Name.Decorator:
        return "syntax.decorator"
    if ttype in Name.Builtin or ttype in Name.Function:
        return "syntax.function"
    if (
        ttype in Name.Class
        or ttype in Name.Namespace
        or ttype in Name.Tag
        or ttype in Name.Attribute
        or ttype in Name.Exception
    ):
        return "syntax.type"
    if ttype in Operator.Word:
        return "syntax.keyword"
    if ttype in Operator:
        return "syntax.operator"
    return None


def highlight_python_ansi16(
    source: str,
    *,
    sandbox_functions: Collection[str] = (),
    no_color: bool | None = None,
) -> Text:
    """Highlight Python code strictly using ANSI-16 semantic styles (zero 24-bit RGB).

    Highlights known PTC sandbox functions and ``await <fn>(`` calls with ``syntax.sandbox_call``.
    Gracefully handles incomplete streaming Python tails without raising.
    """
    is_no_color = no_color_enabled() if no_color is None else no_color
    text = Text(source, no_wrap=False)
    if not source or is_no_color:
        return text

    known_sandbox = _DEFAULT_SANDBOX_CALLS | set(sandbox_functions)
    lines = source.splitlines(keepends=True)
    line_offsets: list[int] = [0]
    for line in lines:
        line_offsets.append(line_offsets[-1] + len(line))

    def to_offset(pos: tuple[int, int]) -> int:
        row, col = pos
        if row < 1 or row > len(lines):
            return len(source)
        return min(len(source), line_offsets[row - 1] + col)

    tokens_list: list[tokenize.TokenInfo] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            tokens_list.append(tok)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass

    kw_style = resolve_style("syntax.keyword", no_color=is_no_color)
    str_style = resolve_style("syntax.string", no_color=is_no_color)
    num_style = resolve_style("syntax.number", no_color=is_no_color)
    com_style = resolve_style("syntax.comment", no_color=is_no_color)
    fn_style = resolve_style("syntax.function", no_color=is_no_color)
    type_style = resolve_style("syntax.type", no_color=is_no_color)
    sbx_style = resolve_style("syntax.sandbox_call", no_color=is_no_color)

    prev_significant: tokenize.TokenInfo | None = None
    for idx, tok in enumerate(tokens_list):
        start = to_offset(tok.start)
        end = to_offset(tok.end)
        if end <= start:
            continue
        next_tok = tokens_list[idx + 1] if idx + 1 < len(tokens_list) else None
        is_call = next_tok is not None and next_tok.exact_type == tokenize.LPAR

        if tok.type == tokenize.COMMENT:
            text.stylize(com_style, start, end)
        elif tok.type in _STRING_TOKEN_TYPES:
            text.stylize(str_style, start, end)
        elif tok.type == tokenize.NUMBER:
            text.stylize(num_style, start, end)
        elif tok.type == tokenize.OP and tok.string == "@":
            text.stylize(type_style, start, end)
        elif tok.type == tokenize.NAME:
            s = tok.string
            if s in _PYTHON_KEYWORDS:
                text.stylize(kw_style, start, end)
            elif prev_significant is not None and prev_significant.string == "def":
                text.stylize(fn_style, start, end)
            elif prev_significant is not None and prev_significant.string == "class":
                text.stylize(type_style, start, end)
            elif is_call and (
                s in known_sandbox
                or (prev_significant is not None and prev_significant.string == "await")
            ):
                text.stylize(sbx_style, start, end)
            elif s in _PYTHON_BUILTINS:
                text.stylize(fn_style, start, end)
            elif is_call:
                text.stylize(fn_style, start, end)

        if tok.type not in (
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.COMMENT,
        ):
            prev_significant = tok

    return text


# Match literal Mermaid edges, with longer operators before their prefixes.
_MERMAID_EDGE_RE = re.compile(
    "|".join(map(re.escape, ("-->>", "<-->", "-.->", "-->", "==>", "->>", "--x", "--o", "---")))
)


@functools.lru_cache(maxsize=64)
def _highlight_code_ansi16_cached(
    code: str,
    lang: str,
    sandbox_fns_key: tuple[str, ...],
    is_no_color: bool,
) -> Text:
    if lang in ("py", "python", "python3"):
        return highlight_python_ansi16(
            code,
            sandbox_functions=sandbox_fns_key,
            no_color=is_no_color,
        )
    text = Text(code, no_wrap=False)
    if not code or is_no_color:
        return text
    if lang in ("diff", "patch"):
        add_s = resolve_style("diff.add", no_color=is_no_color)
        del_s = resolve_style("diff.del", no_color=is_no_color)
        muted_s = resolve_style("muted", no_color=is_no_color)
        pos = 0
        for line in code.splitlines(keepends=True):
            end = pos + len(line)
            if line.startswith("+") and not line.startswith("+++"):
                text.stylize(add_s, pos, end)
            elif line.startswith("-") and not line.startswith("---"):
                text.stylize(del_s, pos, end)
            elif line.startswith(("@@", "---", "+++")):
                text.stylize(muted_s, pos, end)
            pos = end
        return text
    if lang in ("mermaid", "mmd"):
        kw_s = resolve_style("syntax.keyword", no_color=is_no_color)
        type_s = resolve_style("syntax.type", no_color=is_no_color)
        str_s = resolve_style("syntax.string", no_color=is_no_color)
        com_s = resolve_style("syntax.comment", no_color=is_no_color)
        arrow_s = resolve_style("role.peer", no_color=is_no_color)
        for m in re.finditer(
            r"\b(?:flowchart|graph|sequenceDiagram|stateDiagram(?:-v2)?|classDiagram|"
            r"erDiagram|gantt|pie|mindmap|timeline|gitGraph|journey|quadrantChart|"
            r"subgraph|end|participant|actor|Note|loop|alt|else|opt|par|rect|"
            r"direction|classDef|class|style|click|autonumber)\b",
            code,
        ):
            text.stylize(kw_s, m.start(), m.end())
        for m in re.finditer(r"\b(?:TD|TB|BT|RL|LR)\b", code):
            text.stylize(type_s, m.start(), m.end())
        for m in _MERMAID_EDGE_RE.finditer(code):
            text.stylize(arrow_s, m.start(), m.end())
        for m in re.finditer(r"""("[^"\n]*")""", code):
            text.stylize(str_s, m.start(), m.end())
        for m in re.finditer(r"(?m)^\s*(%%.*)$", code):
            text.stylize(com_s, m.start(1), m.end(1))
        return text

    if not lang:
        return text

    lexer = _resolve_pygments_lexer(lang)
    if lexer is None:
        return text

    from pygments.lexer import Lexer

    if not isinstance(lexer, Lexer):
        return text

    style_cache: dict[str, Style] = {}
    try:
        for start, ttype, value in lexer.get_tokens_unprocessed(code):
            if not value:
                continue
            slot = _pygments_token_slot(ttype)
            if slot is None:
                continue
            sty = style_cache.get(slot)
            if sty is None:
                sty = resolve_style(slot, no_color=is_no_color)
                style_cache[slot] = sty
            text.stylize(sty, start, start + len(value))
    except Exception:
        return Text(code, no_wrap=False)
    return text


def highlight_code_ansi16(
    code: str,
    language: str | None = None,
    *,
    sandbox_functions: Collection[str] = (),
    no_color: bool | None = None,
) -> Text:
    """Highlight code fences using strictly ANSI-16 semantic styles."""
    is_no_color = bool(no_color_enabled() if no_color is None else no_color)
    lang = (language or "").strip().lower()
    fns_key = tuple(sorted(sandbox_functions)) if sandbox_functions else ()
    return _highlight_code_ansi16_cached(code, lang, fns_key, is_no_color).copy()


def _python_indent_prefix(indents: tuple[str, ...]) -> str:
    if not indents:
        return ""
    parts: list[str] = []
    prev = ""
    for ind in indents:
        parts.append(f"{prev}if 1:\n")
        prev = ind
    parts.append(f"{prev}pass\n")
    return "".join(parts)


class IncrementalCodeHighlighter:
    """Line-prefix cache for actively streaming code fences with exact output parity."""

    def __init__(self) -> None:
        self._config_key: tuple[str, tuple[str, ...], bool] | None = None
        self._ckpt_src: str = ""
        self._ckpt_lines: list[Text] = []
        self._ckpt_indents: tuple[str, ...] = ()
        self._full_src: str | None = None
        self._full_lines: list[Text] = []

    def render_lines(
        self,
        code: str,
        language: str | None = None,
        *,
        sandbox_functions: Collection[str] = (),
        no_color: bool = False,
    ) -> list[Text]:
        lang = (language or "").strip().lower()
        fns_key = tuple(sorted(sandbox_functions)) if sandbox_functions else ()
        cfg = (lang, fns_key, bool(no_color))
        if self._config_key != cfg:
            self._config_key = cfg
            self._ckpt_src = ""
            self._ckpt_lines = []
            self._ckpt_indents = ()
            self._full_src = None
            self._full_lines = []

        if self._full_src == code and self._full_lines:
            return self._full_lines

        if not code:
            res = [Text("", no_wrap=False)]
            self._full_src = code
            self._full_lines = res
            return res

        if not code.startswith(self._ckpt_src):
            self._ckpt_src = ""
            self._ckpt_lines = []
            self._ckpt_indents = ()

        if no_color or not lang:
            suffix = code[len(self._ckpt_src) :]
            last_nl = suffix.rfind("\n")
            if last_nl != -1:
                completed = suffix[: last_nl + 1]
                for raw_ln in completed.splitlines():
                    self._ckpt_lines.append(Text(raw_ln, no_wrap=False))
                self._ckpt_src += completed
                suffix = suffix[last_nl + 1 :]
            res = [*self._ckpt_lines, Text(suffix, no_wrap=False)]
            self._full_src = code
            self._full_lines = res
            return res

        if lang in ("diff", "patch", "mermaid", "mmd"):
            suffix = code[len(self._ckpt_src) :]
            suffix_lines = suffix.splitlines(keepends=True)
            if len(suffix_lines) > 4:
                comp_count = len(suffix_lines) - 1
                comp_src = "".join(suffix_lines[:comp_count])
                comp_hl = list(
                    _highlight_code_ansi16_cached(
                        comp_src.rstrip("\n"), lang, fns_key, no_color
                    ).split("\n")
                )
                self._ckpt_lines.extend(comp_hl)
                self._ckpt_src += comp_src
                suffix = code[len(self._ckpt_src) :]
            tail_hl = list(
                _highlight_code_ansi16_cached(suffix, lang, fns_key, no_color).split("\n")
            )
            res = [*self._ckpt_lines, *tail_hl]
            self._full_src = code
            self._full_lines = res
            return res

        if lang in ("py", "python", "python3"):
            suffix = code[len(self._ckpt_src) :]
            syn = _python_indent_prefix(self._ckpt_indents)
            syn_line_count = syn.count("\n")
            full_in = syn + suffix
            suffix_lines = suffix.splitlines(keepends=True)
            if len(suffix_lines) > 8:
                ind_stack: list[str] = []
                last_safe_row = 0
                last_safe_indents: tuple[str, ...] = ()
                try:
                    for tok in tokenize.generate_tokens(io.StringIO(full_in).readline):
                        if tok.type == tokenize.INDENT:
                            ind_stack.append(tok.string)
                        elif tok.type == tokenize.DEDENT:
                            if ind_stack:
                                ind_stack.pop()
                        elif tok.type == tokenize.NEWLINE:
                            rel_row = tok.end[0] - syn_line_count
                            if 1 <= rel_row <= len(suffix_lines) - 2 and suffix_lines[
                                rel_row - 1
                            ].endswith("\n"):
                                last_safe_row = rel_row
                                last_safe_indents = tuple(ind_stack)
                except (tokenize.TokenError, IndentationError, SyntaxError):
                    pass

                if last_safe_row > 0:
                    hl_all = highlight_python_ansi16(
                        full_in,
                        sandbox_functions=fns_key,
                        no_color=no_color,
                    ).split("\n")[syn_line_count:]
                    self._ckpt_lines.extend(hl_all[:last_safe_row])
                    self._ckpt_src += "".join(suffix_lines[:last_safe_row])
                    self._ckpt_indents = last_safe_indents
                    suffix = code[len(self._ckpt_src) :]
                    syn = _python_indent_prefix(self._ckpt_indents)
                    syn_line_count = syn.count("\n")
                    full_in = syn + suffix

            tail_lines = list(
                highlight_python_ansi16(
                    full_in,
                    sandbox_functions=fns_key,
                    no_color=no_color,
                ).split("\n")[syn_line_count:]
            )
            res = [*self._ckpt_lines, *tail_lines]
            self._full_src = code
            self._full_lines = res
            return res

        res = list(_highlight_code_ansi16_cached(code, lang, fns_key, no_color).split("\n"))
        self._full_src = code
        self._full_lines = res
        return res
