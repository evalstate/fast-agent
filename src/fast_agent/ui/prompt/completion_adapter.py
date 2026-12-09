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
from typing import TYPE_CHECKING, Any, Literal

from fast_agent.commands.command_catalog import (
    get_command_action_spec,
    get_command_spec,
)
from fast_agent.mcp.connect_targets import mcp_connect_flag_descriptions
from fast_agent.ui.prompt.completer import AgentCompleter
from fast_agent.ui.sheet_primitives import SheetFrame, SheetRow

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path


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

    spec = get_command_spec(cmd)
    if spec is None:
        return None
    if len(tokens) == 1:
        if spec.actions:
            act_names = [a.action for a in spec.actions]
            return f"[{'|'.join(act_names)}]"
        return None
    if len(tokens) == 2:
        act_spec = get_command_action_spec(cmd, tokens[1])
        if act_spec is None:
            return None
        parts: list[str] = []
        for arg in act_spec.arguments:
            vname = arg.value_name or arg.name
            parts.append(f"<{vname}>" if arg.required else f"[{vname}]")
        for opt in act_spec.options[:4]:
            if opt.value_name:
                parts.append(f"[{opt.name} <{opt.value_name}>]")
            else:
                parts.append(f"[{opt.name}]")
        return " ".join(parts) if parts else None
    return None


def completion_frame(
    candidates: Sequence[CompletionCandidate],
    selected_idx: int | None = None,
) -> SheetFrame:
    """Build a compact headerless ``SheetFrame`` rendered via ``sheet_host.layout_frame``."""
    rows = [
        SheetRow(
            key=f"{i}:{c.display}",
            label=c.display,
            meta=c.meta,
        )
        for i, c in enumerate(candidates)
    ]
    sel = (selected_idx % len(rows)) if (selected_idx is not None and rows) else -1
    hints = (
        "↑↓ select · Enter/Tab accept · Esc close"
        if sel >= 0
        else "Tab complete · ↑↓ select · Esc close"
    )
    return SheetFrame(
        title="",
        show_header=False,
        rows=rows,
        cursor=sel,
        hints=hints,
    )


class CompletionAdapter:
    """Unified thread-safe completion provider backed by ``AgentCompleter``."""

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
    ) -> None:
        self._state_lock = threading.Lock()
        self._context_gen: int = 0
        self._context_key: tuple[tuple[str, ...], str | None, Path | None, bool] = (
            tuple(agents),
            current_agent,
            cwd,
            bool(no_home_mode),
        )
        self._last_warmed: (
            tuple[int, str, bool, list[CompletionCandidate], str | None] | None
        ) = None
        self._custom_command_completions = (
            tuple(custom_command_completions) if custom_command_completions is not None else None
        )
        self._custom_file_completer = file_completer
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
        )

    @property
    def completer(self) -> AgentCompleter:
        return self._completer

    @property
    def context_gen(self) -> int:
        with self._state_lock:
            return self._context_gen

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
            self._context_gen += 1
            self._last_warmed = None
            return True

    def needs_async_warmup(self, text_before_cursor: str) -> bool:
        """Return True when cursor context may depend on async MCP/tool/plugin caches."""
        last_line = text_before_cursor.rsplit("\n", 1)[-1]
        if "^" in last_line:
            return True
        full_stripped = text_before_cursor.lstrip()
        cmd_text = (
            full_stripped.replace("\n", " ")
            if full_stripped.startswith("/")
            else last_line.lstrip()
        )
        if cmd_text.startswith(("/tools ", "/events ", "/mcp ", "/prompts ", "/skills ")):
            return True
        if cmd_text.startswith("/") and " " not in cmd_text and self._completer.agent_provider is not None:
            return True
        if cmd_text.startswith("/") and " " in cmd_text:
            head = cmd_text[1:].split(" ", 1)[0]
            if head and self._completer._current_plugin_command_spec(head) is not None:
                return True
        return False

    @staticmethod
    def _plain_text(val: Any) -> str:
        if val is None:
            return ""
        if isinstance(val, str):
            return val
        if isinstance(val, list):
            return "".join(str(part[1]) for part in val if isinstance(part, tuple) and len(part) >= 2)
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

    def _query_custom_commands(self, full_before: str, line_before: str) -> list[CompletionCandidate]:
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

    def query(self, q: CompletionQuery) -> tuple[list[CompletionCandidate], str | None]:
        """Synchronously return warmed or freshly computed ``(candidates, ghost_hint)`` for ``q``."""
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

        if self._custom_file_completer is not None:
            tok_start = len(line_before)
            while tok_start > 0 and not line_before[tok_start - 1].isspace():
                tok_start -= 1
            tok = line_before[tok_start:]
            if tok.startswith("#"):
                needle = tok[1:]
                matches = self._custom_file_completer(needle)
                cands = [
                    CompletionCandidate(
                        text=f"#{m}" if m.endswith("/") else f"#{m} ",
                        display=f"#{m}",
                        meta="file",
                        start=line_offset + tok_start,
                        end=len(full_before),
                        kind="file",
                    )
                    for m in matches
                ]
                return (cands, None)
            if q.requested and not tok.startswith(("/", "@", "^")):
                matches = self._custom_file_completer(tok)
                cands = [
                    CompletionCandidate(
                        text=m if m.endswith("/") else f"{m} ",
                        display=m,
                        meta="path",
                        start=line_offset + tok_start,
                        end=len(full_before),
                        kind="file",
                    )
                    for m in matches
                ]
                return (cands, None)

        prefix_str = line_before
        adjust_hash = False
        tok_start = len(line_before)
        while tok_start > 0 and not line_before[tok_start - 1].isspace():
            tok_start -= 1
        active_tok = line_before[tok_start:]
        if active_tok.startswith("#") and tok_start > 0:
            prefix_str = line_before[:tok_start] + active_tok[1:]
            adjust_hash = True

        doc = _ShimDocument(text_before_cursor=prefix_str)
        ev = _ShimCompleteEvent(
            completion_requested=bool(q.requested or adjust_hash),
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

            if adjust_hash:
                rep_start = line_offset + tok_start
                clean_ins = ins
                full_ins = f"#{clean_ins}" if clean_ins.endswith("/") else f"#{clean_ins} "
                candidates.append(
                    CompletionCandidate(
                        text=full_ins,
                        display=f"#{disp.strip()}",
                        meta=meta or "file",
                        start=rep_start,
                        end=len(full_before),
                        kind="file",
                    )
                )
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

            candidates.append(
                CompletionCandidate(
                    text=final_text,
                    display=disp_clean,
                    meta=meta,
                    start=rep_start,
                    end=len(full_before),
                    kind=kind,
                )
            )

        ghost = hint_from_completer or (derive_ghost_hint(line_before) if line_offset == 0 else None)
        return (candidates, ghost)

    async def refresh(self, q: CompletionQuery) -> tuple[list[CompletionCandidate], str | None]:
        """Populate async MCP/tool/plugin caches off-loop without blocking UI context updates."""
        with self._state_lock:
            gen = self._context_gen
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
        current_slice = buffer[start:end]

        # Only step through LCP when user pressed Tab without explicitly selecting a row (`selected_idx is None`)
        if len(candidates) > 1 and selected_idx is None:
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
