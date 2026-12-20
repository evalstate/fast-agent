"""Toolkit-neutral async completion adapter wrapping ``AgentCompleter``.

Used identically by ``StreamSession`` (inline ANSI stream mode) and ``LiveComposer``
(Textual ``WorkbenchApp`` screen mode) with zero duplicated command/flag tables and
zero dependency on Textual or ``ui.live``.
"""

from __future__ import annotations

import asyncio
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import unquote

from rich.cells import cell_len
from rich.text import Text

from fast_agent.commands.command_catalog import (
    get_command_action_spec,
    get_command_spec,
)
from fast_agent.integrations.hc_children import hc_terminal_id
from fast_agent.mcp.connect_targets import mcp_connect_flag_descriptions
from fast_agent.ui.prompt.attachment_tokens import encode_local_attachment_reference
from fast_agent.ui.prompt.completer import AgentCompleter
from fast_agent.ui.prompt.herdr_completion import (
    HerdrCompletionIndex,
    HerdrReference,
    herdr_reference,
    herdr_reference_end,
)
from fast_agent.ui.prompt.model_completion import (
    ModelCompletionIndex,
    ModelReference,
    model_reference,
)
from fast_agent.ui.prompt.path_index import (
    PathIndex,
    PathMatch,
    elide_path_segments,
    format_file_size,
)
from fast_agent.ui.sheet_hints import (
    PRIO_ACTION,
    PRIO_ANCHOR,
    PRIO_CHROME,
    SheetHint,
    action_hint,
    enter_hint,
    esc_hint,
    move_hint,
)
from fast_agent.ui.sheet_primitives import SheetFrame, SheetRow

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from fast_agent.config import Settings


# The menu docks above the draft. Keep the caret nearby even on a tall terminal.
COMPLETION_DRAFT_ROWS = 3


def _format_at_path_whisper(tok: str) -> str:
    return f'no agent "{tok}" · tab → #files'


@dataclass(frozen=True, slots=True)
class CompletionQuery:
    """Pure-data completion query independent of prompt_toolkit or Textual."""

    text_before_cursor: str
    requested: bool = False
    inserted: bool = True


@dataclass(frozen=True, slots=True)
class CompletionCandidate:
    """Normalized completion item ready for inline menu display and buffer replacement."""

    text: str
    display: str
    meta: str
    start: int
    end: int
    kind: Literal["command", "subcommand", "agent", "mention", "file", "arg", "other"] = "other"
    badge: str = ""
    state_glyph: str = ""
    state_slot: str = "muted"
    is_dir: bool = False
    rel_path: str = ""
    model_spec: str = ""
    match_spans: tuple[tuple[int, int], ...] = ()
    herdr_address: str = ""
    trail: str = ""

    @property
    def is_reference(self) -> bool:
        """Inline references accept the whole highlighted value, never a shared prefix."""
        return bool(self.model_spec or self.herdr_address)


@dataclass(frozen=True, slots=True)
class _ShimDocument:
    text_before_cursor: str

    @property
    def text(self) -> str:
        return self.text_before_cursor


@dataclass(frozen=True, slots=True)
class _ShimCompleteEvent:
    completion_requested: bool = False
    text_inserted: bool = True


def _longest_common_prefix(items: Sequence[str]) -> str:
    if not items:
        return ""
    shortest = min(items, key=len)
    for idx, ch in enumerate(shortest):
        if any(other[idx] != ch for other in items):
            return shortest[:idx]
    return shortest


def _format_connect_flags_hint(used_tokens: Sequence[str] = ()) -> str | None:
    used = {t.partition("=")[0] for t in used_tokens if t.startswith("-")}
    flags = [
        f"[{f}]"
        for f in mcp_connect_flag_descriptions()
        if f.startswith("--") and not f.startswith("--no-") and f not in used
    ]
    return " ".join(flags[:5]) if flags else None


def _format_connect_ghost_hint() -> str:
    flags_hint = _format_connect_flags_hint() or ""
    return f"<target> {flags_hint}".strip()


def derive_ghost_hint(line_before_cursor: str) -> str | None:
    """Derive dimmed ghost argument slots from ``command_catalog`` & connect flag specs."""
    if not line_before_cursor.startswith("/") or not line_before_cursor.endswith(" "):
        return None
    tokens = line_before_cursor.strip().split()
    if not tokens:
        return None
    cmd = tokens[0][1:].lower()
    if cmd == "connect":
        if len(tokens) == 1:
            return _format_connect_ghost_hint()
        return _format_connect_flags_hint(tokens[1:])
    if cmd == "mcp" and len(tokens) >= 2 and tokens[1].lower() == "connect":
        if len(tokens) == 2:
            return _format_connect_ghost_hint()
        return _format_connect_flags_hint(tokens[2:])
    if cmd in ("image-gen", "imagegen"):
        return "[auto|off|status|<model>]" if len(tokens) == 1 else None

    spec = get_command_spec(cmd)
    if spec is None:
        return None
    if len(tokens) == 1:
        if spec.actions:
            hidden_actions = (
                {"status", "list"} if cmd == "mcp" else {"select"} if cmd == "events" else set()
            )
            act_names = [a.action for a in spec.actions if a.action not in hidden_actions]
            return f"[{'|'.join(act_names)}]" if act_names else None
        return None
    if len(tokens) == 2:
        act_spec = get_command_action_spec(cmd, tokens[1])
        if act_spec is None:
            return None
        parts: list[str] = []
        for arg in act_spec.arguments:
            vname = arg.value_name or arg.name
            parts.append(f"<{vname}>" if arg.required else f"[{vname}]")
        hidden_opts = (
            {"--page", "--limit", "--compact", "--full"}
            if cmd == "skills" and act_spec.action in ("available", "search")
            else set()
        )
        visible_opts = [opt for opt in act_spec.options if opt.name not in hidden_opts]
        for opt in visible_opts[:4]:
            if opt.value_name:
                parts.append(f"[{opt.name} <{opt.value_name}>]")
            else:
                parts.append(f"[{opt.name}]")
        return " ".join(parts) if parts else None
    return None


def _display_label_for_width(cand: CompletionCandidate, *, label_budget: int) -> str:
    label = cand.display
    if cell_len(label) <= label_budget or (cand.kind != "file" and not cand.rel_path):
        return label
    prefix = ""
    body = cand.rel_path
    if label.startswith("^file:"):
        prefix = "^file:"
        body = body or label[6:]
    elif label.startswith("#"):
        prefix = "#"
        body = body or label[1:]
    else:
        body = body or label
    elided = elide_path_segments(
        body,
        max(4, label_budget - cell_len(prefix)),
        matched_spans=cand.match_spans,
    )
    return f"{prefix}{elided}"


def _terminal_badge(label: str, cols: int) -> str:
    # Leave room for the conversation title, even for long workspace or tab names.
    badge = Text(label)
    badge.truncate(max(10, cols // 3), overflow="ellipsis")
    return badge.plain


def completion_frame(
    candidates: Sequence[CompletionCandidate],
    selected_idx: int | None = None,
    *,
    cols: int = 120,
    context_label: str = "",
    min_rows: int = 0,
) -> SheetFrame:
    """Build a compact headerless ``SheetFrame`` rendered via ``sheet_host.layout_frame``."""
    max_meta_width = max((cell_len(c.meta) for c in candidates), default=0)
    label_budget = max(12, cols - max_meta_width - 6)
    rows = [
        SheetRow(
            key=f"{i}:{c.display}",
            label=_display_label_for_width(c, label_budget=label_budget),
            meta="" if c.model_spec else c.meta,
            trail=c.meta if c.model_spec else c.trail,
            trail_slot=c.state_slot,
            badge=_terminal_badge(c.badge, cols) if c.herdr_address else c.badge,
            badge_slot="role.peer" if c.herdr_address else "muted",
            meta_slot="text" if c.herdr_address else "muted",
            state_glyph=c.state_glyph,
            state_slot=c.state_slot,
        )
        for i, c in enumerate(candidates)
    ]
    sel = (selected_idx % len(rows)) if (selected_idx is not None and rows) else -1

    active = candidates[sel] if sel >= 0 else (candidates[0] if candidates else None)
    is_file_ctx = active is not None and (active.kind == "file" or bool(active.rel_path))
    is_attach_ctx = active is not None and active.text.startswith("^file:")
    is_tool_ctx = active is not None and active.text.startswith("^tool:")
    active_is_dir = active is not None and CompletionAdapter.is_directory_candidate(active)

    hint_items: list[SheetHint]
    if active and active.herdr_address:
        hint_items = [
            action_hint("tab", "insert", priority=PRIO_ANCHOR),
            move_hint("choose"),
            action_hint("ctrl+p", "peek"),
            action_hint("ctrl+g", "go to"),
            esc_hint("close"),
        ]
    elif active and active.model_spec:
        hint_items = [
            action_hint("tab", "insert", priority=PRIO_ANCHOR),
            move_hint("choose"),
            action_hint("^X i", "browse"),
            esc_hint("close"),
        ]
    elif is_file_ctx:
        if sel < 0:
            if active_is_dir:
                hint_items = [
                    action_hint("tab", "drill", priority=PRIO_ANCHOR),
                    move_hint("select"),
                    esc_hint("close"),
                ]
            elif is_attach_ctx:
                hint_items = [
                    action_hint("tab", "accept", priority=PRIO_ANCHOR),
                    move_hint("select"),
                    esc_hint("close"),
                ]
            else:
                hint_items = [
                    action_hint("tab", "accept", priority=PRIO_ANCHOR),
                    move_hint("select"),
                    action_hint("ctrl+a", "attach"),
                    esc_hint("close"),
                ]
        elif active_is_dir:
            hint_items = [
                action_hint("tab/enter", "drill", priority=PRIO_ANCHOR),
                esc_hint("close"),
            ]
        elif is_attach_ctx:
            hint_items = [
                action_hint("tab", "drill" if cols >= 88 else "", priority=PRIO_ACTION),
                enter_hint("attach ^file:" if cols >= 88 else "attach"),
                esc_hint("close"),
            ]
        else:
            hint_items = [
                action_hint("tab", "drill", priority=PRIO_ACTION),
                enter_hint("insert"),
                action_hint("ctrl+a", "attach ^file:" if cols >= 88 else "attach"),
                esc_hint("close"),
            ]
    elif is_tool_ctx and len(candidates) > 4:
        hint_items = [
            move_hint("select"),
            action_hint("tab", "accept", priority=PRIO_ANCHOR),
            action_hint("alt+t", "browse"),
            esc_hint("close"),
        ]
    elif sel >= 0:
        hint_items = [
            move_hint("select"),
            action_hint("enter/tab", "accept", priority=PRIO_ANCHOR),
            esc_hint("close"),
        ]
    else:
        hint_items = [
            action_hint("tab", "complete", priority=PRIO_ANCHOR),
            move_hint("select"),
            esc_hint("close"),
        ]

    if context_label and cols >= 56:
        hint_items.insert(0, SheetHint("", context_label, PRIO_CHROME))

    return SheetFrame(
        title="",
        show_header=False,
        rows=rows,
        cursor=sel,
        echo=active.text.rstrip() if active and active.is_reference else None,
        hints=tuple(hint_items),
        min_rows=min_rows,
    )


def _match_visual_meta(
    match: PathMatch,
    *,
    size_bytes: int | None,
) -> tuple[str, str, str]:
    """Return ``(state_glyph, state_slot, meta)`` for a ``PathMatch``."""
    entry = match.entry
    if match.touched_by_agent:
        glyph = "●"
        slot = "role.tool"
    elif entry.git_status == "M":
        glyph = "M"
        slot = "role.system"
    elif entry.git_status == "A":
        glyph = "A"
        slot = "diff.add"
    elif entry.git_status == "?":
        glyph = "?"
        slot = "muted"
    else:
        glyph = ""
        slot = "muted"

    if entry.is_dir:
        return (glyph, slot, "dir")

    return (glyph, slot, format_file_size(size_bytes))


def _extract_active_token(line_before: str) -> tuple[int, str]:
    tok_start = len(line_before)
    while tok_start > 0 and not line_before[tok_start - 1].isspace():
        tok_start -= 1
    return (tok_start, line_before[tok_start:])


class CompletionAdapter:
    """Unified thread-safe completion provider backed by ``AgentCompleter`` and ``PathIndex``."""

    def __init__(
        self,
        *,
        agents: Sequence[str] = (),
        current_agent: str | None = None,
        agent_provider: Any | None = None,
        no_home_mode: bool = False,
        cwd: Path | None = None,
        session_manager: Any | None = None,
        owner_loop: asyncio.AbstractEventLoop | None = None,
        live_extra_commands: Mapping[str, str] | None = None,
        custom_command_completions: Sequence[str] | None = None,
        file_completer: Callable[[str], Sequence[str]] | None = None,
        path_index: PathIndex | None = None,
        settings: Settings | None = None,
        recent_models: Callable[[], Sequence[str]] = tuple,
    ) -> None:
        self.model_mentions = ModelCompletionIndex(settings, recent_models)
        self.herdr_mentions = HerdrCompletionIndex()
        self._state_lock = threading.Lock()
        self._context_gen: int = 0
        self._context_key: tuple[tuple[str, ...], str | None, Path | None, bool] = (
            tuple(agents),
            current_agent,
            cwd,
            bool(no_home_mode),
        )
        self._last_warmed: tuple[int, str, bool, list[CompletionCandidate], str | None] | None = (
            None
        )
        self._custom_command_completions = (
            tuple(custom_command_completions) if custom_command_completions is not None else None
        )
        self._custom_file_completer = file_completer
        self._path_index = path_index if path_index is not None else PathIndex(cwd or Path.cwd())
        self._completer = AgentCompleter(
            agents=list(agents),
            current_agent=current_agent,
            agent_provider=agent_provider,
            is_human_input=False,
            no_home_mode=no_home_mode,
            cwd=cwd,
            session_manager=session_manager,
            owner_loop=owner_loop,
            live_extra_commands=live_extra_commands,
            live_mode=True,
        )

    @property
    def completer(self) -> AgentCompleter:
        return self._completer

    @property
    def path_index(self) -> PathIndex:
        with self._state_lock:
            return self._path_index

    @property
    def context_gen(self) -> int:
        with self._state_lock:
            return self._context_gen

    def record_agent_touched(self, path: str | Path) -> None:
        """Record an agent-read or agent-edited path so fuzzy completion boosts it."""
        with self._state_lock:
            idx = self._path_index
            self._context_gen += 1
            self._last_warmed = None
        idx.record_agent_touched(path)

    def record_mentioned(self, path: str | Path) -> None:
        """Record a user-mentioned path so empty/fuzzy queries boost it."""
        with self._state_lock:
            idx = self._path_index
            self._context_gen += 1
            self._last_warmed = None
        idx.record_mentioned(path)

    def invalidate_paths(self) -> None:
        """Mark the cached workspace ``PathIndex`` stale."""
        with self._state_lock:
            idx = self._path_index
            self._context_gen += 1
            self._last_warmed = None
        idx.invalidate()

    def update_context(
        self,
        *,
        agents: Sequence[str] | None = None,
        current_agent: str | None = None,
        cwd: Path | None = None,
        no_home_mode: bool | None = None,
    ) -> bool:
        """Update completer context; returns True and bumps ``context_gen`` only on actual change."""
        with self._state_lock:
            old_agents, old_current, old_cwd, old_no_home = self._context_key
            new_agents = tuple(agents) if agents is not None else old_agents
            new_current = current_agent if current_agent is not None else old_current
            new_cwd = cwd if cwd is not None else old_cwd
            new_no_home = bool(no_home_mode) if no_home_mode is not None else old_no_home
            new_key = (new_agents, new_current, new_cwd, new_no_home)
            if new_key == self._context_key:
                return False
            self._context_key = new_key
            self._completer.agents = list(new_agents)
            self._completer.current_agent = new_current
            self._completer.cwd = new_cwd
            self._completer.no_home_mode = new_no_home
            if new_cwd != old_cwd:
                self._path_index = PathIndex(new_cwd or Path.cwd())
            self._context_gen += 1
            self._last_warmed = None
            return True

    def needs_async_warmup(self, text_before_cursor: str, *, requested: bool = False) -> bool:
        """Return True when cursor context may depend on async MCP/tool/plugin or PathIndex caches."""
        if model_reference(text_before_cursor, requested=requested):
            return self.model_mentions.needs_refresh()
        if herdr_reference(text_before_cursor):
            return self.herdr_mentions.needs_refresh()
        last_line = text_before_cursor.rsplit("\n", 1)[-1]
        if "^" in last_line:
            return True
        _, active_tok = _extract_active_token(last_line)
        if not self._path_index.loaded or self._path_index.dirty:
            if active_tok.startswith("#") or active_tok.lower().startswith("^file:"):
                return True
            if active_tok.startswith("@") and ("/" in active_tok or "." in active_tok):
                return True
        full_stripped = text_before_cursor.lstrip()
        cmd_text = (
            full_stripped.replace("\n", " ")
            if full_stripped.startswith("/")
            else last_line.lstrip()
        )
        if cmd_text.startswith(("/tools ", "/events ", "/mcp ", "/prompts ", "/skills ")):
            return True
        if (
            cmd_text.startswith("/")
            and " " not in cmd_text
            and self._completer.agent_provider is not None
        ):
            return True
        if cmd_text.startswith("/") and " " in cmd_text:
            head = cmd_text[1:].split(" ", 1)[0]
            if head:
                resolved = self._completer._current_plugin_command_spec(head)
                if resolved is not None and resolved[0].completer is not None:
                    return True
        return False

    @staticmethod
    def _plain_text(val: Any) -> str:
        if val is None:
            return ""
        if isinstance(val, str):
            return val
        if isinstance(val, list):
            return "".join(
                str(part[1]) for part in val if isinstance(part, tuple) and len(part) >= 2
            )
        plain = getattr(val, "value", None)
        if isinstance(plain, str):
            return plain
        return str(val)

    @staticmethod
    def _classify_kind(
        line_before: str,
        insert_text: str,
        meta_text: str,
    ) -> Literal["command", "subcommand", "agent", "mention", "file", "arg", "other"]:
        if insert_text.startswith("@"):
            return "agent"
        if insert_text.startswith("^"):
            return "mention"
        if line_before.startswith("/") and " " not in line_before.lstrip():
            return "command"
        if line_before.startswith("/"):
            return "arg" if insert_text.startswith("-") else "subcommand"
        if "file" in meta_text.lower() or "dir" in meta_text.lower() or os.sep in insert_text:
            return "file"
        return "other"

    def _search_paths_or_children(
        self,
        needle: str,
        *,
        limit: int = 30,
    ) -> list[PathMatch]:
        norm = needle.replace("\\", "/")
        if "/" in norm:
            slash = norm.rfind("/")
            dir_prefix = norm[: slash + 1]
            child_filter = norm[slash + 1 :]
            if self._path_index.has_directory(dir_prefix):
                return self._path_index.list_directory_children(
                    dir_prefix,
                    child_filter,
                    limit=limit,
                    include_dirs=True,
                )
        return self._path_index.search(norm, limit=limit, include_dirs=True)

    @staticmethod
    def _matches_basename_or_stem_prefix(match: PathMatch, needle: str) -> bool:
        low = needle.casefold()
        if not low:
            return False
        base = match.entry.rel_path.rstrip("/").rsplit("/", 1)[-1].casefold()
        stem = base.rsplit(".", 1)[0] if "." in base else base
        return base.startswith(low) or stem == low

    def _path_match_to_candidate(
        self,
        match: PathMatch,
        *,
        prefix: str,
        start: int,
        end: int,
        encode_attach: bool = False,
    ) -> CompletionCandidate:
        entry = match.entry
        rel = entry.rel_path
        is_dir = entry.is_dir or rel.endswith("/")
        glyph, slot, meta = _match_visual_meta(match, size_bytes=entry.size_bytes)

        if encode_attach:
            encoded = encode_local_attachment_reference(rel)
            text = f"{prefix}{encoded}" if is_dir else f"{prefix}{encoded} "
            display = f"{prefix}{rel}"
        else:
            text = f"{prefix}{rel}" if is_dir else f"{prefix}{rel} "
            display = f"{prefix}{rel}"

        return CompletionCandidate(
            text=text,
            display=display,
            meta=meta,
            start=start,
            end=end,
            kind="file",
            state_glyph=glyph,
            state_slot=slot,
            is_dir=is_dir,
            rel_path=rel,
            match_spans=match.spans,
        )

    def _query_custom_commands(
        self, full_before: str, line_before: str
    ) -> list[CompletionCandidate]:
        assert self._custom_command_completions is not None
        tok = line_before.strip()
        start = len(full_before) - len(tok)
        out: list[CompletionCandidate] = []
        for cmd in self._custom_command_completions:
            if cmd.startswith(tok) and cmd != tok:
                meta = self._completer.commands.get(cmd.lstrip("/"), "")
                out.append(
                    CompletionCandidate(
                        text=f"{cmd} ",
                        display=cmd,
                        meta=meta,
                        start=start,
                        end=len(full_before),
                        kind="command",
                    )
                )
        return out

    def _model_candidates(
        self, ref: ModelReference, end: int
    ) -> tuple[list[CompletionCandidate], str | None]:
        index = self.model_mentions
        if index.needs_refresh():
            return [], "Checking model credentials…"
        if not index.rows:
            return [], index.error or "No ready models · ^X m to configure a provider"

        from fast_agent.ui.model_mentions import search_model_mentions

        matches = search_model_mentions(index.rows, ref.query)
        if not matches:
            return [], "No matching ready models · ^X i to browse"
        return [
            CompletionCandidate(
                text=ref.replacement(row.spec),
                display=f"{row.provider} · {row.model}",
                meta=row.access,
                badge="recent" if row.recent else "",
                start=ref.start,
                end=end,
                model_spec=row.spec,
                state_slot="state.attention" if row.metered else "text",
            )
            for row in matches[:30]
        ], None

    def _herdr_candidates(
        self, ref: HerdrReference, end: int
    ) -> tuple[list[CompletionCandidate], str | None]:
        index = self.herdr_mentions
        if index.needs_refresh():
            return [], "Looking up Herdr terminals…"
        if index.rows is None:
            return [], "Herdr unavailable"
        if not index.rows:
            return [], "No other live Herdr terminals"
        matches = index.search(ref.query)
        if not matches:
            return [], "No matching Herdr terminals"
        candidates = []
        for row in matches:
            location = row.where or row.cwd.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            identity = row.name or row.agent
            if identity == location.partition(" / ")[0]:
                identity = ""
            candidates.append(
                CompletionCandidate(
                    text=row.address + " ",
                    display=row.address,
                    badge=" · ".join(filter(None, (identity, location))),
                    trail=row.status or ("service" if row.service else ""),
                    state_slot={
                        "working": "state.running",
                        "blocked": "state.attention",
                        "error": "state.fail",
                    }.get(row.status, "text"),
                    meta=row.title,
                    start=ref.start,
                    end=end,
                    herdr_address=row.address,
                )
            )
        return candidates, None

    def query(self, q: CompletionQuery) -> tuple[list[CompletionCandidate], str | None]:
        """Synchronously return warmed or freshly computed ``(candidates, ghost_hint)`` for ``q``."""
        if terminal := herdr_reference(q.text_before_cursor):
            return self._herdr_candidates(terminal, len(q.text_before_cursor))
        if ref := model_reference(q.text_before_cursor, requested=q.requested):
            return self._model_candidates(ref, len(q.text_before_cursor))
        with self._state_lock:
            gen = self._context_gen
            warmed = self._last_warmed
        if warmed is not None:
            w_gen, w_before, w_req, w_cands, w_ghost = warmed
            if (
                w_gen == gen
                and w_before == q.text_before_cursor
                and (w_req == q.requested or (q.requested and not w_req and bool(w_cands)))
            ):
                return (list(w_cands), w_ghost)
        return self._compute_query(q)

    def _matches_any_agent(self, needle: str) -> bool:
        agents = self._completer.agents
        if not agents:
            return False
        if not needle:
            return True
        low = needle.casefold()
        return any(a.casefold().startswith(low) for a in agents)

    def _compute_query(self, q: CompletionQuery) -> tuple[list[CompletionCandidate], str | None]:
        """Compute ``(candidates, ghost_hint)`` without holding ``_state_lock``."""
        full_before = q.text_before_cursor
        if full_before.lstrip().startswith("/"):
            line_offset = 0
            line_before = full_before.replace("\n", " ")
        else:
            nl_pos = full_before.rfind("\n")
            line_offset = 0 if nl_pos == -1 else nl_pos + 1
            line_before = full_before[line_offset:]

        if (
            self._custom_command_completions is not None
            and line_offset == 0
            and line_before.startswith("/")
            and " " not in line_before
        ):
            return (self._query_custom_commands(full_before, line_before), None)

        tok_start, active_tok = _extract_active_token(line_before)
        rep_token_start = line_offset + tok_start

        if self._custom_file_completer is not None:
            if active_tok.startswith("#"):
                needle = active_tok[1:]
                matches = self._custom_file_completer(needle)
                cands = [
                    CompletionCandidate(
                        text=f"#{m}" if m.endswith("/") else f"#{m} ",
                        display=f"#{m}",
                        meta="dir" if m.endswith("/") else "file",
                        start=rep_token_start,
                        end=len(full_before),
                        kind="file",
                        is_dir=m.endswith("/"),
                        rel_path=m,
                    )
                    for m in matches
                ]
                return (cands, None)
            if q.requested and not active_tok.startswith(("/", "@", "^")):
                matches = self._custom_file_completer(active_tok)
                cands = [
                    CompletionCandidate(
                        text=m if m.endswith("/") else f"{m} ",
                        display=m,
                        meta="dir" if m.endswith("/") else "path",
                        start=rep_token_start,
                        end=len(full_before),
                        kind="file",
                        is_dir=m.endswith("/"),
                        rel_path=m,
                    )
                    for m in matches
                ]
                return (cands, None)

        # Fuzzy repo search for `#query` mid-line, or at col 0 when not matching an agent name
        # Preserve `##agent` quiet-delegation completion at column 0.
        if active_tok.startswith("#") and not (
            line_offset == 0 and tok_start == 0 and active_tok.startswith("##")
        ):
            needle = active_tok[1:]
            is_col0_agent = line_offset == 0 and tok_start == 0 and self._matches_any_agent(needle)
            if not is_col0_agent:
                path_matches = self._search_paths_or_children(needle, limit=30)
                cands = [
                    cand
                    for m in path_matches
                    if (
                        cand := self._path_match_to_candidate(
                            m,
                            prefix="#",
                            start=rep_token_start,
                            end=len(full_before),
                        )
                    ).text
                    != active_tok
                ]
                return (cands, None)

        # Fuzzy repo search for `^file:<query>` (relative workspace queries & empty recents)
        if active_tok.lower().startswith("^file:"):
            needle = active_tok[6:]
            is_explicit_local = needle.startswith(
                ("/", "~/", "./", "../")
            ) or needle.lower().startswith("file://")
            if not is_explicit_local:
                path_matches = self._search_paths_or_children(needle, limit=30)
                cands = [
                    cand
                    for m in path_matches
                    if (
                        cand := self._path_match_to_candidate(
                            m,
                            prefix="^file:",
                            start=rep_token_start,
                            end=len(full_before),
                            encode_attach=True,
                        )
                    ).text
                    != active_tok
                ]
                seen_texts = {c.text.strip() for c in cands}
                if needle:
                    local_doc = _ShimDocument(text_before_cursor=active_tok)
                    local_ev = _ShimCompleteEvent(
                        completion_requested=True,
                        text_inserted=q.inserted,
                    )
                    for comp in self._completer.get_completions(local_doc, local_ev):  # type: ignore[arg-type]
                        ins = comp.text
                        if not ins:
                            continue
                        full_tok = f"^file:{ins}" if not ins.startswith("^file:") else ins
                        is_dir = full_tok.endswith("/")
                        final_text = full_tok if is_dir else f"{full_tok} "
                        if final_text == active_tok or final_text.strip() in seen_texts:
                            continue
                        seen_texts.add(final_text.strip())
                        raw_rel = unquote(full_tok[6:])
                        cands.append(
                            CompletionCandidate(
                                text=final_text,
                                display=f"^file:{raw_rel}",
                                meta=self._plain_text(comp.display_meta)
                                or ("dir" if is_dir else ""),
                                start=rep_token_start,
                                end=len(full_before),
                                kind="file",
                                is_dir=is_dir,
                                rel_path=raw_rel,
                            )
                        )
                return (cands, None)

        doc = _ShimDocument(text_before_cursor=line_before)
        ev = _ShimCompleteEvent(
            completion_requested=bool(q.requested),
            text_inserted=q.inserted,
        )

        candidates: list[CompletionCandidate] = []
        hint_from_completer: str | None = None

        raw_completions = list(self._completer.get_completions(doc, ev))  # type: ignore[arg-type]
        if not raw_completions and tok_start > 0 and active_tok.startswith(("@", "^")):
            tok_doc = _ShimDocument(text_before_cursor=active_tok)
            raw_completions = list(self._completer.get_completions(tok_doc, ev))  # type: ignore[arg-type]

        for comp in raw_completions:
            ins = comp.text
            disp = self._plain_text(comp.display) or ins
            meta = self._plain_text(comp.display_meta)
            if ins == "" and comp.start_position == 0:
                if hint_from_completer is None:
                    hint_part = disp.strip()
                    if meta.strip():
                        hint_part = f"{hint_part} ({meta.strip()})".strip()
                    hint_from_completer = hint_part or None
                continue

            rep_start = len(full_before) + comp.start_position
            rep_start = max(line_offset, min(rep_start, len(full_before)))
            kind = self._classify_kind(line_before, ins, meta)
            final_text = ins
            if (
                kind in ("command", "subcommand", "agent", "arg")
                and final_text
                and not final_text.endswith((" ", "/", ":", "="))
            ):
                final_text = f"{final_text} "

            disp_clean = disp.strip() or ins.strip()
            if kind == "command" and line_before.startswith("/") and not final_text.startswith("/"):
                rep_start = line_offset
                final_text = f"/{final_text}"
                if not disp_clean.startswith("/"):
                    disp_clean = f"/{disp_clean}"

            is_dir = final_text.rstrip(" ").endswith("/") or meta.lower().startswith("dir")
            rel_path = ""
            if kind == "file":
                stripped_tok = final_text.strip()
                if stripped_tok.startswith("^file:"):
                    rel_path = unquote(stripped_tok[6:])
                elif stripped_tok.startswith("#"):
                    rel_path = stripped_tok[1:]
                else:
                    rel_path = stripped_tok

            candidates.append(
                CompletionCandidate(
                    text=final_text,
                    display=disp_clean,
                    meta=meta,
                    start=rep_start,
                    end=len(full_before),
                    kind=kind,
                    is_dir=is_dir,
                    rel_path=rel_path,
                )
            )

        # `@` non-agent path whisper & Tab conversion to `#path`
        if active_tok.startswith("@") and len(active_tok) > 1 and not candidates:
            needle = active_tok[1:]
            whisper = _format_at_path_whisper(needle)
            looks_path_like = "/" in needle or "." in needle
            path_matches = self._path_index.search(needle, limit=15, include_dirs=True)
            eligible = (
                path_matches
                if looks_path_like
                else [m for m in path_matches if self._matches_basename_or_stem_prefix(m, needle)]
            )
            if looks_path_like or eligible:
                if q.requested and eligible:
                    converted = [
                        self._path_match_to_candidate(
                            m,
                            prefix="#",
                            start=rep_token_start,
                            end=len(full_before),
                        )
                        for m in eligible
                    ]
                    return (converted, whisper)
                return ([], whisper)

        if active_tok.startswith("^") and not full_before.lstrip().startswith(("/", "!")):
            for trigger, label in (
                ("^model:", "insert a model · ^m:"),
                ("^delegate:", "Herdr delegation snippet"),
                ("^herdr:", "insert a terminal address · ^h:"),
            ):
                if trigger == "^herdr:" and not hc_terminal_id():
                    continue
                if trigger.startswith(active_tok.lower()):
                    candidates.append(
                        CompletionCandidate(
                            trigger, trigger, label, rep_token_start, len(full_before)
                        )
                    )

        ghost = hint_from_completer or (
            derive_ghost_hint(line_before) if line_offset == 0 else None
        )
        return (candidates, ghost)

    async def refresh(self, q: CompletionQuery) -> tuple[list[CompletionCandidate], str | None]:
        """Populate async MCP/tool/plugin and PathIndex caches off-loop."""
        if terminal := herdr_reference(q.text_before_cursor):
            await self.herdr_mentions.load()
            return self._herdr_candidates(terminal, len(q.text_before_cursor))
        if ref := model_reference(q.text_before_cursor, requested=q.requested):
            await self.model_mentions.load()
            return self._model_candidates(ref, len(q.text_before_cursor))
        with self._state_lock:
            gen = self._context_gen
            idx = self._path_index
        if (not idx.loaded or idx.dirty) and self.needs_async_warmup(q.text_before_cursor):
            await idx.refresh_async()
        cands, ghost = await asyncio.to_thread(self._compute_query, q)
        with self._state_lock:
            if self._context_gen == gen:
                self._last_warmed = (
                    gen,
                    q.text_before_cursor,
                    q.requested,
                    list(cands),
                    ghost,
                )
                return (list(cands), ghost)
        return ([], None)

    @staticmethod
    def is_directory_candidate(cand: CompletionCandidate) -> bool:
        """Return True when accepting ``cand`` should stay in sticky directory-drilling mode."""
        return bool(cand.is_dir or cand.text.endswith("/"))

    @staticmethod
    def _active_candidate_at_cursor(
        buffer: str,
        cursor: int,
        candidates: Sequence[CompletionCandidate],
        selected_idx: int | None,
    ) -> CompletionCandidate | None:
        cur = max(0, min(cursor, len(buffer)))
        before = buffer[:cur]
        if not before or not candidates:
            return None
        last_line = before.rsplit("\n", 1)[-1]
        _, active_tok = _extract_active_token(last_line)
        if not active_tok:
            return None
        eff_idx = 0 if selected_idx is None else (selected_idx % len(candidates))
        sel = candidates[eff_idx]
        if sel.end != cur or sel.start > cur:
            return None
        return sel

    @staticmethod
    def is_directory_upgrade_target(
        buffer: str,
        cursor: int,
        candidates: Sequence[CompletionCandidate],
        selected_idx: int | None = None,
    ) -> bool:
        """Return True when cursor is at a path token whose active candidate is a directory."""
        sel = CompletionAdapter._active_candidate_at_cursor(
            buffer, cursor, candidates, selected_idx
        )
        if sel is None:
            return False
        return CompletionAdapter.is_directory_candidate(sel)

    @staticmethod
    def resolve_attach_upgrade(
        buffer: str,
        cursor: int,
        candidates: Sequence[CompletionCandidate],
        selected_idx: int | None,
    ) -> tuple[int, int, str] | None:
        """Convert an active file candidate at ``cursor`` into a ``^file:<encoded> `` edit (``Ctrl+A``)."""
        sel = CompletionAdapter._active_candidate_at_cursor(
            buffer, cursor, candidates, selected_idx
        )
        if sel is None:
            return None
        if CompletionAdapter.is_directory_candidate(sel):
            return None
        if sel.kind != "file" and not sel.rel_path:
            return None

        rel = sel.rel_path.strip()
        if not rel:
            raw = sel.text.strip()
            if raw.startswith("^file:"):
                rel = unquote(raw[6:])
            elif raw.startswith("#"):
                rel = raw[1:]
            else:
                rel = raw
        if not rel:
            return None

        cur = max(0, min(cursor, len(buffer)))
        start = max(0, min(sel.start, cur))
        end = cur
        encoded = encode_local_attachment_reference(rel)
        return (start, end, f"^file:{encoded} ")

    @staticmethod
    def pop_path_segment_backward(buffer: str, cursor: int) -> tuple[str, int, bool]:
        """Pop one path segment backward before ``cursor`` if the active token contains ``/``.

        Examples:
        - ``src/fast_agent/ui/`` → ``src/fast_agent/``
        - ``#src/fast_agent/ui/li`` → ``#src/fast_agent/ui/``

        Returns ``(new_buffer, new_cursor, consumed)``.
        """
        cur = max(0, min(cursor, len(buffer)))
        tok_start = cur
        while tok_start > 0 and not buffer[tok_start - 1].isspace():
            tok_start -= 1
        tok = buffer[tok_start:cur]
        if "/" not in tok:
            return (buffer, cursor, False)

        prefix_len = 0
        if tok.lower().startswith("^file:"):
            prefix_len = 6
        elif tok.startswith("#"):
            prefix_len = 1

        path_part = tok[prefix_len:]
        if "/" not in path_part or path_part == "/":
            return (buffer, cursor, False)

        if path_part.endswith("/"):
            trimmed = path_part[:-1]
            slash = trimmed.rfind("/")
            new_path = trimmed[: slash + 1] if slash != -1 else ""
        else:
            slash = path_part.rfind("/")
            new_path = path_part[: slash + 1]

        new_tok = tok[:prefix_len] + new_path
        if new_tok == tok:
            return (buffer, cursor, False)
        new_buf = buffer[:tok_start] + new_tok + buffer[cur:]
        new_cur = tok_start + len(new_tok)
        return (new_buf, new_cur, True)

    def accept_edit(
        self,
        buffer: str,
        cursor: int,
        candidates: Sequence[CompletionCandidate],
        selected_idx: int | None,
    ) -> tuple[int, int, str] | None:
        """Resolve a committed edit and remember its exact route for later mentions."""
        edit = self.resolve_edit(buffer, cursor, candidates, selected_idx)
        if edit and candidates[0].model_spec:
            self.model_mentions.record(candidates[(selected_idx or 0) % len(candidates)].model_spec)
        return edit

    @staticmethod
    def resolve_edit(
        buffer: str,
        cursor: int,
        candidates: Sequence[CompletionCandidate],
        selected_idx: int | None,
    ) -> tuple[int, int, str] | None:
        """Compute ``(start, end, replacement)`` for accepting a candidate or multi-candidate LCP."""
        if not candidates:
            return None
        eff_idx = 0 if selected_idx is None else (selected_idx % len(candidates))
        sel = candidates[eff_idx]
        start = max(0, min(sel.start, len(buffer)))
        end = max(start, min(sel.end, len(buffer)))
        if sel.herdr_address:
            end = herdr_reference_end(buffer, end)
            replacement = sel.herdr_address if buffer[end : end + 1].isspace() else sel.text
            return start, end, replacement
        current_slice = buffer[start:end]

        # Only step through LCP when user pressed Tab without explicitly selecting a row (`selected_idx is None`)
        if len(candidates) > 1 and selected_idx is None and not sel.is_reference:
            stripped_texts = [c.text.rstrip(" ") for c in candidates]
            lcp = _longest_common_prefix(stripped_texts)
            if len(lcp) > len(current_slice):
                return (start, end, lcp)

        return (start, end, sel.text)

    @staticmethod
    def apply_candidate(
        buffer: str,
        cursor: int,
        candidates: Sequence[CompletionCandidate],
        selected_idx: int | None,
    ) -> tuple[str, int]:
        """Apply ``selected_idx`` (or LCP/top when ``selected_idx is None``) and return ``(new_buf, new_cursor)``."""
        edit = CompletionAdapter.resolve_edit(buffer, cursor, candidates, selected_idx)
        if edit is None:
            return (buffer, cursor)
        start, end, replacement = edit
        return (buffer[:start] + replacement + buffer[end:], start + len(replacement))
