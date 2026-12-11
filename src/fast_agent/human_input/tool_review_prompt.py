"""Interactive tool-call review data models, validated session rules, and contextvar routing.

Mirrors the contextvar + owners registry pattern in ``elicitation_handler.py`` so live
sessions, Old-TUI runners, and tests can inject a ``ToolReviewPrompter`` without racing
stdin or breaking headless runs.
"""

from __future__ import annotations

import fnmatch
import json
import os
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from fast_agent.utils.tool_names import normalize_tool_name

if TYPE_CHECKING:
    from fast_agent.plugins.models import PluginToolCall

type ToolReviewVerdict = Literal["approve", "approve_session", "deny", "deny_with_note"]
type ToolReviewSeverity = Literal["info", "attention", "critical"]
type SessionRuleScopeKind = Literal["file_path", "patch_paths", "shell_command", "canonical_args"]

_PRIMARY_ARG_KEYS: tuple[str, ...] = (
    "path",
    "file_path",
    "filename",
    "command",
    "cmd",
    "url",
    "uri",
    "query",
    "pattern",
    "name",
    "target",
    "id",
    "session_id",
    "repo",
)

_LOCAL_SERVER_KEYS: frozenset[str] = frozenset({"local", "acp_terminal"})
_LOCAL_SINGLE_FILE_TOOLS: frozenset[str] = frozenset(
    {"edit_file", "write_text_file", "read_file", "read_text_file", "delete_file"}
)
_SHELL_TOOLS: frozenset[str] = frozenset({"execute", "bash", "shell", "run_command"})
_SHELL_COMPOUND_TOKENS: tuple[str, ...] = (";", "&&", "||", "|", "`", "$(", ">", "<", "&")
_PATCH_PATH_PREFIXES: tuple[str, ...] = (
    "*** Update File: ",
    "*** Add File: ",
    "*** Delete File: ",
    "*** Move to: ",
)


@dataclass(frozen=True, slots=True)
class ToolReviewItem:
    """One tool call submitted by a review plugin for human inspection."""

    call: PluginToolCall
    reason: str = ""
    session_pattern: str | None = None
    severity: ToolReviewSeverity = "attention"


@dataclass(frozen=True, slots=True)
class ToolReviewDecision:
    """Human (or session-rule) decision for a single tool call."""

    call_id: str
    verdict: ToolReviewVerdict
    note: str | None = None
    auto: bool = False


@dataclass(frozen=True, slots=True)
class ToolReviewOutcome:
    """Result of an interactive tool-call review request."""

    decisions: Mapping[str, ToolReviewDecision]
    available: bool = True

    def denials(
        self,
        *,
        default_reason: str = "Denied by user during review.",
    ) -> dict[str, str]:
        """Return ``{call_id: error_message}`` directly returnable from a review plugin."""
        out: dict[str, str] = {}
        for call_id, decision in self.decisions.items():
            if decision.verdict == "deny":
                out[call_id] = default_reason
            elif decision.verdict == "deny_with_note":
                note = (decision.note or "").strip()
                out[call_id] = f"Denied by user: {note}" if note else default_reason
        return out


@dataclass(frozen=True, slots=True)
class ToolReviewRequest:
    """Batch of tool calls awaiting human review for one plugin."""

    plugin_name: str
    agent_name: str
    items: tuple[ToolReviewItem, ...]
    title: str | None = None


class ToolReviewPrompter(Protocol):
    """Async callable that presents a ``ToolReviewRequest`` to a human."""

    async def __call__(self, request: ToolReviewRequest, /) -> ToolReviewOutcome: ...


@dataclass(frozen=True, slots=True)
class SessionRule:
    """Validated, server-bound session allow rule."""

    plugin_name: str
    server_key: str
    tool_base: str
    scope_kind: SessionRuleScopeKind
    pattern: str
    display: str


def _server_key_for_call(call: PluginToolCall) -> str:
    return call.server_name or "local"


def _base_tool_for_call(call: PluginToolCall) -> str:
    return normalize_tool_name(call.name) or call.name


def _resolve_path(raw_path: str, cwd: Path | None) -> str:
    base = (cwd if cwd is not None else Path.cwd()).resolve(strict=False)
    p = Path(raw_path)
    if not p.is_absolute():
        p = base / p
    return str(p.resolve(strict=False))


def _resolve_glob_pattern(raw_glob: str, cwd: Path | None) -> str:
    cleaned = raw_glob.strip()
    if Path(cleaned).is_absolute():
        return os.path.normpath(cleaned)
    base = (cwd if cwd is not None else Path.cwd()).resolve(strict=False)
    return os.path.normpath(os.path.join(str(base), cleaned))


def _display_path(resolved: str, cwd: Path | None) -> str:
    base = (cwd if cwd is not None else Path.cwd()).resolve(strict=False)
    base_prefix = str(base).rstrip(os.sep) + os.sep
    if resolved.startswith(base_prefix):
        return resolved[len(base_prefix) :]
    return resolved


def _extract_single_file_path(args: Mapping[str, object]) -> str | None:
    for key in ("path", "file_path", "filename"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_patch_paths(args: Mapping[str, object]) -> tuple[str, ...]:
    patch_raw = args.get("patch") or args.get("input") or args.get("text") or args.get("diff")
    if not isinstance(patch_raw, str):
        for val in args.values():
            if isinstance(val, str) and "*** Begin Patch" in val:
                patch_raw = val
                break
    if not isinstance(patch_raw, str) or not patch_raw.strip():
        return ()
    paths: list[str] = []
    seen: set[str] = set()
    for line in patch_raw.splitlines():
        for prefix in _PATCH_PATH_PREFIXES:
            if line.startswith(prefix):
                p = line[len(prefix) :].strip()
                if p and p not in seen:
                    seen.add(p)
                    paths.append(p)
                break
    return tuple(paths)


def _extract_simple_shell_command(args: Mapping[str, object]) -> str | None:
    raw = args.get("command") or args.get("cmd")
    if not isinstance(raw, str):
        return None
    if "\n" in raw or "\r" in raw:
        return None
    cmd = raw.strip()
    if not cmd:
        return None
    for tok in _SHELL_COMPOUND_TOKENS:
        if tok in cmd:
            return None
    return cmd


def _canonical_json_args(arguments: object) -> str | None:
    if arguments is None:
        return "{}"
    if not isinstance(arguments, Mapping):
        return None
    try:
        return json.dumps(dict(arguments), sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return None


def _strip_tool_prefix(explicit: str, tool_base: str) -> str:
    cleaned = explicit.strip()
    prefix = f"{tool_base} "
    if cleaned.startswith(prefix):
        return cleaned[len(prefix) :].strip()
    return cleaned


def pattern_target_for_call(call: PluginToolCall) -> str:
    """Build a concise ``"<base_tool> <primary_arg>"`` display target for a tool call."""
    base_tool = _base_tool_for_call(call)
    args = call.arguments if isinstance(call.arguments, Mapping) else {}
    primary = ""
    for key in _PRIMARY_ARG_KEYS:
        val = args.get(key)
        if val is None:
            continue
        text = str(val).strip()
        if text:
            primary = text.splitlines()[0].strip()
            break
    return f"{base_tool} {primary}" if primary else base_tool


def build_session_rule(
    item: ToolReviewItem,
    *,
    plugin_name: str = "",
    cwd: Path | None = None,
) -> SessionRule | None:
    """Build a validated, server-bound ``SessionRule`` for ``item``, or ``None`` if unsafe."""
    call = item.call
    server_key = _server_key_for_call(call)
    tool_base = _base_tool_for_call(call)
    args = call.arguments if isinstance(call.arguments, Mapping) else {}
    explicit = item.session_pattern.strip() if item.session_pattern else None
    if explicit == "":
        explicit = None

    # 1. Local single-file tools
    if server_key in _LOCAL_SERVER_KEYS and tool_base in _LOCAL_SINGLE_FILE_TOOLS:
        raw_path = _extract_single_file_path(args)
        if not raw_path:
            return None
        resolved = _resolve_path(raw_path, cwd)
        if explicit is not None:
            glob_part = _strip_tool_prefix(explicit, tool_base)
            if not glob_part:
                return None
            resolved_pat = _resolve_glob_pattern(glob_part, cwd)
            if not fnmatch.fnmatchcase(resolved, resolved_pat):
                return None
            display = explicit
        else:
            resolved_pat = resolved
            display = f"{tool_base} {_display_path(resolved, cwd)}"
        return SessionRule(
            plugin_name=plugin_name,
            server_key=server_key,
            tool_base=tool_base,
            scope_kind="file_path",
            pattern=resolved_pat,
            display=display,
        )

    # 2. Local apply_patch
    if server_key in _LOCAL_SERVER_KEYS and tool_base == "apply_patch":
        raw_paths = _extract_patch_paths(args)
        if not raw_paths:
            return None
        resolved_paths = tuple(_resolve_path(p, cwd) for p in raw_paths)
        unique_paths = tuple(dict.fromkeys(resolved_paths))
        if explicit is not None:
            glob_part = _strip_tool_prefix(explicit, tool_base)
            if not glob_part:
                return None
            resolved_pat = _resolve_glob_pattern(glob_part, cwd)
            if not all(fnmatch.fnmatchcase(p, resolved_pat) for p in unique_paths):
                return None
            display = explicit
        elif len(unique_paths) == 1:
            resolved_pat = unique_paths[0]
            display = f"{tool_base} {_display_path(resolved_pat, cwd)}"
        else:
            parents = {Path(p).parent for p in unique_paths}
            if len(parents) == 1:
                parent_str = str(next(iter(parents)))
                resolved_pat = os.path.join(parent_str, "*")
                display = f"{tool_base} {_display_path(parent_str, cwd)}/*"
            else:
                return None
        return SessionRule(
            plugin_name=plugin_name,
            server_key=server_key,
            tool_base=tool_base,
            scope_kind="patch_paths",
            pattern=resolved_pat,
            display=display,
        )

    # 3. Shell tools
    if tool_base in _SHELL_TOOLS:
        cmd = _extract_simple_shell_command(args)
        if cmd is None:
            return None
        if explicit is not None:
            cmd_pat = _strip_tool_prefix(explicit, tool_base)
            if not cmd_pat or "\n" in cmd_pat or "\r" in cmd_pat:
                return None
            if any(tok in cmd_pat for tok in _SHELL_COMPOUND_TOKENS):
                return None
            if not fnmatch.fnmatchcase(cmd, cmd_pat):
                return None
            pat = cmd_pat
            display = explicit if server_key in _LOCAL_SERVER_KEYS else f"{server_key}:{explicit}"
        else:
            pat = cmd
            display = (
                f"{tool_base} {cmd}"
                if server_key in _LOCAL_SERVER_KEYS
                else f"{server_key}:{tool_base} {cmd}"
            )
        return SessionRule(
            plugin_name=plugin_name,
            server_key=server_key,
            tool_base=tool_base,
            scope_kind="shell_command",
            pattern=pat,
            display=display,
        )

    # 4. Other / remote tools: exact canonical JSON argument match bound to (server_key, tool_base)
    canonical = _canonical_json_args(call.arguments)
    if canonical is None:
        return None
    if explicit is not None and explicit != canonical:
        # Allow explicit pattern only if it exactly matches canonical JSON (no broad remote globs)
        stripped = _strip_tool_prefix(explicit, tool_base)
        if stripped != canonical:
            return None
    prefix_label = (
        f"{server_key}:{tool_base}" if server_key not in _LOCAL_SERVER_KEYS else tool_base
    )
    return SessionRule(
        plugin_name=plugin_name,
        server_key=server_key,
        tool_base=tool_base,
        scope_kind="canonical_args",
        pattern=canonical,
        display=f"{prefix_label} {canonical}",
    )


def default_session_pattern(
    item: ToolReviewItem,
    *,
    cwd: Path | None = None,
) -> str | None:
    """Return the validated display pattern recorded for ``approve_session``, or ``None`` if disallowed."""
    rule = build_session_rule(item, cwd=cwd)
    return rule.display if rule is not None else None


def _rule_matches_call(rule: SessionRule, call: PluginToolCall, *, cwd: Path | None = None) -> bool:
    if _server_key_for_call(call) != rule.server_key:
        return False
    if _base_tool_for_call(call) != rule.tool_base:
        return False
    args = call.arguments if isinstance(call.arguments, Mapping) else {}

    if rule.scope_kind == "file_path":
        raw_path = _extract_single_file_path(args)
        if not raw_path:
            return False
        resolved = _resolve_path(raw_path, cwd)
        return fnmatch.fnmatchcase(resolved, rule.pattern)

    if rule.scope_kind == "patch_paths":
        raw_paths = _extract_patch_paths(args)
        if not raw_paths:
            return False
        resolved_paths = tuple(_resolve_path(p, cwd) for p in raw_paths)
        return all(fnmatch.fnmatchcase(p, rule.pattern) for p in resolved_paths)

    if rule.scope_kind == "shell_command":
        cmd = _extract_simple_shell_command(args)
        if cmd is None:
            return False
        return fnmatch.fnmatchcase(cmd, rule.pattern)

    if rule.scope_kind == "canonical_args":
        canonical = _canonical_json_args(call.arguments)
        return canonical is not None and canonical == rule.pattern

    return False


class ToolReviewSessionRules:
    """In-memory session-scoped allow rules per ``(agent_name, plugin_name)``."""

    def __init__(self) -> None:
        self._rules: dict[tuple[str, str], list[SessionRule]] = {}

    def add_rule(self, agent_name: str, rule: SessionRule) -> None:
        bucket = self._rules.setdefault((agent_name, rule.plugin_name), [])
        if rule not in bucket:
            bucket.append(rule)

    def add_for_item(
        self,
        agent_name: str,
        plugin_name: str,
        item: ToolReviewItem,
        *,
        cwd: Path | None = None,
    ) -> SessionRule | None:
        rule = build_session_rule(item, plugin_name=plugin_name, cwd=cwd)
        if rule is None:
            return None
        self.add_rule(agent_name, rule)
        return rule

    def matches(
        self,
        agent_name: str,
        plugin_name: str,
        item: ToolReviewItem | PluginToolCall,
        *,
        cwd: Path | None = None,
    ) -> bool:
        rules = self._rules.get((agent_name, plugin_name))
        if not rules:
            return False
        call = item.call if isinstance(item, ToolReviewItem) else item
        return any(_rule_matches_call(rule, call, cwd=cwd) for rule in rules)

    def list_rules(
        self,
        agent_name: str | None = None,
    ) -> dict[tuple[str, str], tuple[str, ...]]:
        out: dict[tuple[str, str], tuple[str, ...]] = {}
        for key, rules in self._rules.items():
            if agent_name is not None and key[0] != agent_name:
                continue
            if rules:
                out[key] = tuple(r.display for r in rules)
        return out

    def clear(self, agent_name: str | None = None) -> int:
        if agent_name is None:
            count = sum(len(v) for v in self._rules.values())
            self._rules.clear()
            return count
        keys = [key for key in self._rules if key[0] == agent_name]
        count = sum(len(self._rules[key]) for key in keys)
        for key in keys:
            self._rules.pop(key, None)
        return count


_ToolReviewPromptCell = list[ToolReviewPrompter | None]
_tool_review_prompt_var: ContextVar[_ToolReviewPromptCell | None] = ContextVar(
    "fast_agent_tool_review_prompt",
    default=None,
)
_tool_review_prompts_by_owner: dict[int, list[ToolReviewPrompter]] = {}
_process_global_tool_review_prompts: list[ToolReviewPrompter] = []


def _dedupe_owners(owners: Iterable[object]) -> tuple[object, ...]:
    unique: list[object] = []
    seen: set[int] = set()
    for owner in owners:
        if owner is None:
            continue
        owner_id = id(owner)
        if owner_id not in seen:
            seen.add(owner_id)
            unique.append(owner)
    return tuple(unique)


def resolve_tool_review_prompter(owner: object | None = None) -> ToolReviewPrompter | None:
    """Resolve the active ``ToolReviewPrompter`` for ``owner``, contextvar, or process stack."""
    if owner is not None:
        stack = _tool_review_prompts_by_owner.get(id(owner))
        if stack:
            return stack[-1]
    cell = _tool_review_prompt_var.get()
    if cell is not None and cell[0] is not None:
        return cell[0]
    if _process_global_tool_review_prompts:
        return _process_global_tool_review_prompts[-1]
    return None


@contextmanager
def use_tool_review_prompt(
    prompter: ToolReviewPrompter,
    *,
    owners: Iterable[object] = (),
    push_process_global: bool = False,
) -> Generator[None]:
    """Bind ``prompter`` for the current async context, optional ``owners``, or process stack."""
    cell: _ToolReviewPromptCell = [prompter]
    token = _tool_review_prompt_var.set(cell)
    # Keep owner references alive for the duration of the context so object ids cannot be reused.
    owner_refs = _dedupe_owners(owners)
    owner_ids = tuple(id(owner) for owner in owner_refs)
    for owner_id in owner_ids:
        _tool_review_prompts_by_owner.setdefault(owner_id, []).append(prompter)
    if push_process_global:
        _process_global_tool_review_prompts.append(prompter)
    try:
        yield
    finally:
        cell[0] = None
        if push_process_global:
            for idx in range(len(_process_global_tool_review_prompts) - 1, -1, -1):
                if _process_global_tool_review_prompts[idx] is prompter:
                    _process_global_tool_review_prompts.pop(idx)
                    break
        for owner_id in owner_ids:
            stack = _tool_review_prompts_by_owner.get(owner_id)
            if stack:
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx] is prompter:
                        stack.pop(idx)
                        break
                if not stack:
                    _tool_review_prompts_by_owner.pop(owner_id, None)
        _tool_review_prompt_var.reset(token)


async def run_with_session_rules(
    prompter: ToolReviewPrompter,
    rules: ToolReviewSessionRules,
    request: ToolReviewRequest,
    *,
    cwd: Path | None = None,
    on_auto_approve: Callable[[ToolReviewItem, ToolReviewDecision], None] | None = None,
) -> ToolReviewOutcome:
    """Auto-approve calls matching ``rules``, prompt only for the remainder, and commit new rules once."""
    auto_decisions: dict[str, ToolReviewDecision] = {}
    remaining: list[ToolReviewItem] = []

    for item in request.items:
        if rules.matches(request.agent_name, request.plugin_name, item, cwd=cwd):
            decision = ToolReviewDecision(
                call_id=item.call.id,
                verdict="approve_session",
                auto=True,
            )
            auto_decisions[item.call.id] = decision
            if on_auto_approve is not None:
                on_auto_approve(item, decision)
        else:
            remaining.append(item)

    if not remaining:
        return ToolReviewOutcome(decisions=auto_decisions, available=True)

    sub_request = ToolReviewRequest(
        plugin_name=request.plugin_name,
        agent_name=request.agent_name,
        items=tuple(remaining),
        title=request.title,
    )
    sub_outcome = await prompter(sub_request)

    item_by_id = {item.call.id: item for item in remaining}
    for call_id, decision in sub_outcome.decisions.items():
        if decision.verdict == "approve_session" and not decision.auto:
            matched_item = item_by_id.get(call_id)
            if matched_item is not None:
                rules.add_for_item(
                    request.agent_name,
                    request.plugin_name,
                    matched_item,
                    cwd=cwd,
                )

    merged: dict[str, ToolReviewDecision] = {}
    for item in request.items:
        cid = item.call.id
        if cid in auto_decisions:
            merged[cid] = auto_decisions[cid]
        elif cid in sub_outcome.decisions:
            merged[cid] = sub_outcome.decisions[cid]
        else:
            # Fail-closed: any missing call ID from a partial prompter response is denied.
            merged[cid] = ToolReviewDecision(call_id=cid, verdict="deny")

    return ToolReviewOutcome(decisions=merged, available=sub_outcome.available)


__all__ = [
    "SessionRule",
    "SessionRuleScopeKind",
    "ToolReviewDecision",
    "ToolReviewItem",
    "ToolReviewOutcome",
    "ToolReviewPrompter",
    "ToolReviewRequest",
    "ToolReviewSessionRules",
    "ToolReviewSeverity",
    "ToolReviewVerdict",
    "build_session_rule",
    "default_session_pattern",
    "pattern_target_for_call",
    "resolve_tool_review_prompter",
    "run_with_session_rules",
    "use_tool_review_prompt",
]
