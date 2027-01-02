"""Durable identities for nested subagent runs."""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ValidationError

import fast_agent.trace as trace
from fast_agent.constants import FAST_AGENT_SYNTHETIC_FINAL_CHANNEL, FAST_AGENT_USAGE
from fast_agent.llm.pricing import aggregate_priced_attempts
from fast_agent.llm.usage_tracking import (
    TurnUsage,
    UsageAccumulator,
    UsageLedger,
    UsageReport,
    UserTurnUsage,
)
from fast_agent.session.format import is_journal
from fast_agent.session.locking import SessionLockStore
from fast_agent.session.snapshot import StoredSession

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from datetime import datetime
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session.session_manager import Session, SessionManager
    from fast_agent.session.snapshot import (
        SessionChildLinkSnapshot,
        SessionExecutionStatus,
        SessionSnapshot,
    )

type SessionLike = Session | StoredSession

SUBAGENT_ALIAS_KEY = "subagent_alias"
SUBAGENT_ORDINAL_KEY = "subagent_ordinal"
SUBAGENT_LABEL_KEY = "subagent_label"
SUBAGENT_TASK_PREVIEW_KEY = "subagent_task_preview"
SUBAGENT_ALIAS_SLUG_MAX_LENGTH = 32
SUBAGENT_TASK_PREVIEW_MAX_LENGTH = 80

_UNSAFE_ALIAS_CHARS = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True, slots=True)
class SubagentRun:
    alias: str
    ordinal: int
    child_session_id: str
    parent_agent_name: str
    label: str | None
    task_preview: str | None
    status: SessionExecutionStatus | Literal["interrupted"]
    started_at: datetime | None
    completed_at: datetime | None
    tool_name: Literal["subagent", "hc"] = "subagent"
    hc_terminal_id: str | None = None
    hc_name: str | None = None


@dataclass(frozen=True, slots=True)
class HcChildUsageRollup:
    """Aggregated persisted usage across ``hc`` child sessions for one parent agent."""

    parent_agent_name: str
    child_count: int
    model: str
    input_tokens: int | None
    cache_read_tokens: int | None
    output_tokens: int | None
    provider_attempts: int
    tool_calls: int
    cost_usd: float | None = None


@dataclass(frozen=True, slots=True)
class HcChildLedgerSnapshot:
    """One ``hc`` descendant's persisted provider attempts, for turn receipts."""

    child_session_id: str
    display_name: str
    running: bool
    attempts: tuple[TurnUsage, ...]
    harness: str | None = None


def subagent_alias_slug(*, label: str | None, task: str) -> str:
    """Return a bounded, path-safe alias slug."""
    source = label or task
    ascii_source = (
        unicodedata.normalize("NFKD", source).encode("ascii", "ignore").decode("ascii").lower()
    )
    slug = _UNSAFE_ALIAS_CHARS.sub("_", ascii_source).strip("_")
    if len(slug) > SUBAGENT_ALIAS_SLUG_MAX_LENGTH:
        slug = slug[:SUBAGENT_ALIAS_SLUG_MAX_LENGTH].rstrip("_")
        if "_" in slug:
            slug = slug.rsplit("_", 1)[0]
    return slug or "subagent"


def format_subagent_alias(ordinal: int, slug: str) -> str:
    return f"{ordinal:02d}_{slug}"


def subagent_task_preview(task: str) -> str:
    return " ".join(task.split())[:SUBAGENT_TASK_PREVIEW_MAX_LENGTH]


def _snapshot_of(session: SessionLike) -> "SessionSnapshot":
    if isinstance(session, StoredSession):
        return session.snapshot
    return session.load_snapshot_unlocked()


def _sessions_dir_for_child(child_dir: "Path") -> "Path":
    cur = child_dir.resolve()
    while cur.parent.name == "children":
        cur = cur.parent.parent
    return cur.parent


def _is_hc_child_owned(parent: SessionLike, child: SessionLike) -> bool:
    parent_manager = getattr(parent, "manager", None)
    if parent_manager is not None:
        return bool(parent_manager.is_session_owned(child.directory))
    child_manager = getattr(child, "manager", None)
    if child_manager is not None:
        return bool(child_manager.is_session_owned(child.directory))
    return SessionLockStore(_sessions_dir_for_child(child.directory)).is_owned(child.directory)


def _hc_status(
    status: SessionExecutionStatus, *, owned: bool
) -> SessionExecutionStatus | Literal["interrupted"]:
    if owned and status == "completed":
        return "running"
    if not owned and status == "running":
        return "interrupted"
    return status


def _trace_hc_worker(
    link: SessionChildLinkSnapshot,
    child_session_id: str,
    status: SessionExecutionStatus | Literal["interrupted"],
) -> None:
    """Link cross-process sessions without importing worker histories or charging usage twice."""
    if not trace.enabled():
        return
    if not all(
        re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value)
        for value in (link.parent_session_id, child_session_id)
    ):
        return
    terminal = link.hc_terminal_id
    trace.note_changed(
        "hc.worker",
        key=f"{link.parent_session_id}:{child_session_id}",
        parent_session_id=link.parent_session_id,
        child_session_id=child_session_id,
        terminal_id=terminal if terminal and re.fullmatch(r"t[0-9a-z]{1,16}", terminal) else None,
        status=status,
    )


def trace_active_hc_worker(manager: SessionManager | None) -> None:
    """Link a worker opened before CLI capture began, using its in-memory session only."""
    if not trace.enabled() or manager is None:
        return
    child = manager.current_session
    if child is None:
        return
    link = child.snapshot.execution.child_link
    if link is not None and link.tool_name == "hc":
        _trace_hc_worker(link, child.session_id, "running")


def subagent_run_from_session(parent: SessionLike, child: SessionLike) -> SubagentRun | None:
    snapshot = _snapshot_of(child)
    link = snapshot.execution.child_link
    if link is None or link.parent_session_id != parent.session_id:
        return None

    metadata = snapshot.metadata.extras
    alias = metadata.get(SUBAGENT_ALIAS_KEY)
    ordinal = metadata.get(SUBAGENT_ORDINAL_KEY)
    if not isinstance(alias, str) or not isinstance(ordinal, int):
        alias = f"legacy_{child.session_id}"
        ordinal = 0

    label = metadata.get(SUBAGENT_LABEL_KEY)
    task_preview = metadata.get(SUBAGENT_TASK_PREVIEW_KEY)
    status: SessionExecutionStatus | Literal["interrupted"] = snapshot.execution.status
    if link.tool_name == "hc":
        owned = _is_hc_child_owned(parent, child)
        status = _hc_status(snapshot.execution.status, owned=owned)
        _trace_hc_worker(link, child.session_id, status)

    return SubagentRun(
        alias=alias,
        ordinal=ordinal,
        child_session_id=child.session_id,
        parent_agent_name=link.parent_agent_name,
        label=label if isinstance(label, str) else None,
        task_preview=task_preview if isinstance(task_preview, str) else None,
        status=status,
        started_at=snapshot.execution.started_at,
        completed_at=snapshot.execution.completed_at,
        tool_name=link.tool_name,
        hc_terminal_id=link.hc_terminal_id,
        hc_name=link.hc_name,
    )


def _iter_hc_descendant_snapshots(
    manager: "SessionManager",
    parent: SessionLike,
    *,
    root_parent_agent_name: str | None = None,
) -> list[tuple[str, StoredSession]]:
    """Collect ``(root_parent_agent_name, child)`` pairs for ``hc`` descendants only."""
    collected: list[tuple[str, StoredSession]] = []
    for child in manager.list_child_sessions(parent):
        snapshot = child.snapshot
        link = snapshot.execution.child_link
        if link is None or link.tool_name != "hc" or link.parent_session_id != parent.session_id:
            continue
        owner_agent = root_parent_agent_name or link.parent_agent_name
        collected.append((owner_agent, child))
        collected.extend(
            _iter_hc_descendant_snapshots(
                manager,
                child,
                root_parent_agent_name=owner_agent,
            )
        )
    return collected


def collect_hc_child_usage_rollups(
    manager: "SessionManager | None",
    *,
    parent: "SessionLike | None" = None,
) -> tuple[HcChildUsageRollup, ...]:
    """Aggregate persisted usage across ``hc`` child sessions without locking children.

    In-process ``subagent`` children are intentionally excluded because their
    usage is already merged into the parent agent's ``subagent_usage_accumulator``.
    """
    if manager is None:
        return ()
    target_parent: SessionLike | None = parent or manager.current_session
    if target_parent is None:
        return ()

    grouped: dict[str, list[StoredSession]] = {}
    for owner_agent, child in _iter_hc_descendant_snapshots(manager, target_parent):
        grouped.setdefault(owner_agent, []).append(child)

    rollups: list[HcChildUsageRollup] = []
    for parent_agent_name, children in grouped.items():
        child_count = 0
        input_tokens = 0
        input_complete = True
        output_tokens = 0
        output_complete = True
        cache_read_tokens = 0
        cache_read_complete = True
        provider_attempts = 0
        tool_calls = 0
        cost_usd = 0.0
        cost_complete = True
        models: set[str] = set()

        for child in children:
            usage = child.snapshot.analysis.usage_summary
            if usage is None:
                continue
            attempts = usage.provider_attempts if usage.provider_attempts is not None else 1
            if attempts <= 0:
                continue
            child_count += 1
            provider_attempts += attempts
            tool_calls += usage.tool_calls or 0
            if usage.prompt_tokens is None:
                input_complete = False
            else:
                input_tokens += usage.prompt_tokens
            if usage.completion_tokens is None:
                output_complete = False
            else:
                output_tokens += usage.completion_tokens
            if usage.cache_read_tokens is None:
                cache_read_complete = False
            else:
                cache_read_tokens += usage.cache_read_tokens
            child_cost = usage.cost_usd
            if child_cost is None:
                # Providers that do not report cost are priced from the catalog.
                child_cost = aggregate_priced_attempts(_child_attempts(child)).cost_usd
            if child_cost is None:
                cost_complete = False
            else:
                cost_usd += child_cost
            if usage.model:
                models.add(usage.model)

        if child_count <= 0:
            continue

        if len(models) == 1:
            resolved_model = next(iter(models))
        elif len(models) > 1:
            resolved_model = "multiple"
        else:
            resolved_model = "unknown"

        rollups.append(
            HcChildUsageRollup(
                parent_agent_name=parent_agent_name,
                child_count=child_count,
                model=resolved_model,
                input_tokens=input_tokens if input_complete else None,
                cache_read_tokens=cache_read_tokens if cache_read_complete else None,
                output_tokens=output_tokens if output_complete else None,
                provider_attempts=provider_attempts,
                tool_calls=tool_calls,
                cost_usd=cost_usd if cost_complete else None,
            )
        )

    return tuple(rollups)


_USAGE_SCHEMA_V2 = "fast-agent.usage/v2"


_HISTORY_USAGE_CACHE_MAX = 512
_history_usage_cache: dict[str, tuple[tuple[int, int], tuple[TurnUsage, ...]]] = {}


def _load_history_usage_attempts(history_path: "Path") -> tuple[TurnUsage, ...]:
    """Provider attempts from one persisted history file, cached by ``(mtime_ns, size)``.

    Sealing a turn re-reads every ``hc`` child; only files that changed are re-parsed.
    The returned attempts are shared with the cache and must not be mutated.
    """
    try:
        stat = history_path.stat()
    except OSError:
        return ()
    key = str(history_path)
    identity = (stat.st_mtime_ns, stat.st_size)
    cached = _history_usage_cache.get(key)
    if cached is not None and cached[0] == identity:
        return cached[1]
    attempts = _parse_history_usage_attempts(history_path)
    _history_usage_cache.pop(key, None)
    while len(_history_usage_cache) >= _HISTORY_USAGE_CACHE_MAX:
        del _history_usage_cache[next(iter(_history_usage_cache))]
    _history_usage_cache[key] = (identity, attempts)
    return attempts


def _parse_history_usage_attempts(history_path: "Path") -> tuple[TurnUsage, ...]:
    """Extract validated ``TurnUsage`` provider attempts from one persisted history file."""
    try:
        raw = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return ()
    if not isinstance(raw, dict):
        return ()
    messages = raw.get("messages")
    if not isinstance(messages, list):
        return ()

    attempts: list[TurnUsage] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        channels = message.get("channels")
        if not isinstance(channels, dict):
            continue
        if FAST_AGENT_SYNTHETIC_FINAL_CHANNEL in channels:
            continue
        blocks = channels.get(FAST_AGENT_USAGE)
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict):
                continue
            text = block.get("text")
            if not isinstance(text, str):
                continue
            try:
                payload = json.loads(text)
            except ValueError:
                continue
            if not isinstance(payload, dict) or payload.get("schema") != _USAGE_SCHEMA_V2:
                continue
            try:
                report = UsageReport.model_validate(payload)
            except (ValidationError, TypeError, ValueError):
                continue
            attempts.extend(report.provider_attempts)
    return tuple(attempts)


def _journal_child_attempts(path: Path) -> tuple[TurnUsage, ...]:
    from fast_agent.mcp.prompts.prompt_load import usage_reports_from_message
    from fast_agent.session.journal import application, retention
    from fast_agent.session.journal.catalog import Pinned
    from fast_agent.session.journal.conversation import read_spend

    with retention.reading(path):
        snapshot = application.read_snapshot(path)
        if snapshot.view.attempts:
            # Incurred spend includes displaced branches and supersedes the
            # visible history, even when some receipts have unknown usage.
            return tuple(read_spend(snapshot).turns)
        # A direct save may have only the reports on its selected messages.
        return tuple(
            attempt
            for name in snapshot.view.agents
            for message in Pinned(snapshot, name).messages()
            if message.role == "assistant"
            and FAST_AGENT_SYNTHETIC_FINAL_CHANNEL not in (message.channels or {})
            for report in usage_reports_from_message(message)
            for attempt in report.provider_attempts
        )


def _child_attempts(
    child: SessionLike, snapshot: "SessionSnapshot | None" = None
) -> tuple[TurnUsage, ...]:
    """Provider attempts across all agents of one child session."""
    if is_journal(child.directory):
        try:
            return _journal_child_attempts(child.directory)
        except (OSError, ValueError):
            # Usage display is best-effort; never fall back to legacy files.
            return ()
    if snapshot is None:
        snapshot = _snapshot_of(child)
    try:
        child_root = child.directory.resolve()
    except OSError:
        return ()

    attempts: list[TurnUsage] = []
    seen_files: set[str] = set()
    for agent_snapshot in snapshot.continuation.agents.values():
        history_file = agent_snapshot.history_file
        if not history_file or history_file in seen_files:
            continue
        seen_files.add(history_file)
        try:
            candidate = (child.directory / history_file).resolve()
        except OSError:
            continue
        if not candidate.is_relative_to(child_root) or not candidate.is_file():
            continue
        attempts.extend(_load_history_usage_attempts(candidate))
    return tuple(attempts)


def collect_subagent_attempts(
    parent: Session, parent_agent_names: Collection[str]
) -> dict[str, list[TurnUsage]]:
    """Read direct built-in subagents once, grouped by their invoking agent.

    HC workers have independent ledgers. The returned attempts share the history
    cache and must be copied before adding them to an agent's usage.
    """
    # Mirrored attempts were installed with the parent ledger. Only exclude
    # those children; other built-in runs still have independent receipts.
    mirrored: set[str] = set()
    journal = parent.journal
    if journal is not None and (view := journal.view).children:
        mirrored.update(
            item.child.session_id for item in view.attempts.values() if item.child is not None
        )
    by_agent: dict[str, list[TurnUsage]] = {}
    for child in parent.manager.list_child_sessions(parent):
        if child.session_id in mirrored:
            continue
        link = child.snapshot.execution.child_link
        if (
            link is not None
            and link.tool_name == "subagent"
            and link.parent_session_id == parent.session_id
            and link.parent_agent_name in parent_agent_names
        ):
            by_agent.setdefault(link.parent_agent_name, []).extend(_child_attempts(child))
    return by_agent


async def restore_subagent_usage(session: Session, agents: Mapping[str, AgentProtocol]) -> None:
    """Merge independent built-in child receipts after replacing the parent ledger."""
    ledgers: dict[str, tuple[UsageAccumulator, UsageAccumulator]] = {}
    for name, agent in agents.items():
        total = agent.usage_accumulator
        subtotal = getattr(agent, "subagent_usage_accumulator", None)
        if isinstance(total, UsageAccumulator) and isinstance(subtotal, UsageAccumulator):
            # Journal install already reset the subtotal and loaded mirrored receipts.
            if session.journal is None:
                subtotal.reset()
            ledgers[name] = (total, subtotal)
    if not ledgers:
        return

    attempts = await asyncio.to_thread(collect_subagent_attempts, session, ledgers.keys())
    for name, turns in attempts.items():
        total, subtotal = ledgers[name]
        for turn in turns:
            total.add_subagent_turn(turn, subtotal)


def _hc_child_usage_ledger(child: SessionLike) -> UsageLedger | None:
    snapshot = _snapshot_of(child)
    link = snapshot.execution.child_link
    attempts = _child_attempts(child, snapshot)
    if not attempts:
        return None

    alias = snapshot.metadata.extras.get(SUBAGENT_ALIAS_KEY)
    name = (
        (link.hc_name if link is not None else None)
        or (alias if isinstance(alias, str) and alias else None)
        or (link.hc_terminal_id if link is not None else None)
        or child.session_id
    )
    return UsageLedger(label=f"hc:{name}", attempts=attempts)


class NativeWorkerLedger(BaseModel):
    """Only metering data belongs in the parent session, never CLI conversations."""

    harness: str  # Stable registry key, independent of the installed readers.
    agent: str
    name: str
    attempts: list[TurnUsage] = []

    def save(self, directory: Path, key: str) -> None:
        from fast_agent.session.atomic_io import atomic_write_bytes

        if not directory.is_dir() or (directory / "hc-usage").is_symlink():
            return
        atomic_write_bytes(
            directory / "hc-usage" / f"{key}.json",
            self.model_dump_json(exclude_computed_fields=True, exclude_defaults=True).encode(),
        )


@lru_cache(maxsize=128)
def _native_ledger(path: Path, _mtime_ns: int, _size: int) -> NativeWorkerLedger:
    """Use file metadata in the cache key so rewritten ledgers are reloaded."""
    return NativeWorkerLedger.model_validate_json(path.read_bytes())


def _native_workers(
    directory: Path, agent: str | None, running: set[str]
) -> list[HcChildLedgerSnapshot]:
    workers = []
    folder = directory / "hc-usage"
    if folder.is_symlink():
        return []
    for path in folder.glob("*.json"):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            stat = path.stat()
            ledger = _native_ledger(path, stat.st_mtime_ns, stat.st_size)
        except (OSError, ValidationError):
            continue
        if agent is not None and ledger.agent != agent:
            continue
        workers.append(
            HcChildLedgerSnapshot(
                child_session_id=f"native:{path.stem}",
                display_name=ledger.name,
                running=path.stem in running,
                attempts=tuple(ledger.attempts),
                harness=ledger.harness,
            )
        )
    return workers


def collect_hc_child_ledger_snapshots(
    manager: "SessionManager | None",
    *,
    parent: "SessionLike | None" = None,
    parent_agent_name: str | None = None,
) -> tuple[HcChildLedgerSnapshot, ...]:
    """Per-child persisted attempts for ``hc`` descendants, oldest child first.

    ``parent_agent_name`` keeps only descendants launched (directly or
    transitively) by that agent. Children without usage are still returned so a
    running worker can be shown as accruing.
    """
    if manager is None:
        return ()
    target_parent: SessionLike | None = parent or manager.current_session
    if target_parent is None:
        return ()

    children = sorted(
        (
            child
            for owner_agent, child in _iter_hc_descendant_snapshots(manager, target_parent)
            if parent_agent_name is None or owner_agent == parent_agent_name
        ),
        key=lambda child: (child.snapshot.created_at, child.session_id),
    )
    running_native = manager.running_native_workers
    ledgers = _native_workers(target_parent.directory, parent_agent_name, running_native)
    for child in children:
        ledgers.extend(_native_workers(child.directory, None, running_native))
        snapshot = child.snapshot
        link = snapshot.execution.child_link
        extras = snapshot.metadata.extras
        label = extras.get(SUBAGENT_LABEL_KEY)
        alias = extras.get(SUBAGENT_ALIAS_KEY)
        display_name = (
            (link.hc_name if link is not None else None)
            or (label if isinstance(label, str) and label else None)
            or (alias if isinstance(alias, str) and alias else None)
            or (link.hc_terminal_id if link is not None else None)
            or child.session_id
        )
        # A live owner means the worker can take more turns even if its last
        # execution completed; an unowned "running" child was interrupted.
        running = snapshot.execution.status in ("running", "completed") and (
            manager.is_session_owned(child.directory)
        )
        if link is not None and trace.enabled():
            _trace_hc_worker(
                link, child.session_id, _hc_status(snapshot.execution.status, owned=running)
            )
        ledgers.append(
            HcChildLedgerSnapshot(
                child_session_id=child.session_id,
                display_name=display_name,
                running=running,
                attempts=_child_attempts(child, snapshot),
                harness="fast-agent",
            )
        )
    return tuple(ledgers)


def collect_hc_child_user_turn_usage(
    manager: "SessionManager | None",
    *,
    parent: "SessionLike | None" = None,
) -> UserTurnUsage | None:
    """Collect persisted provider attempts across ``hc`` children as one ``UserTurnUsage``."""
    if manager is None:
        return None
    target_parent: SessionLike | None = parent or manager.current_session
    if target_parent is None:
        return None

    ordered_children = sorted(
        (child for _owner_agent, child in _iter_hc_descendant_snapshots(manager, target_parent)),
        key=lambda child: (child.snapshot.created_at, child.session_id),
    )
    ledgers: list[UsageLedger] = []
    all_attempts: list[TurnUsage] = []
    for child in ordered_children:
        ledger = _hc_child_usage_ledger(child)
        if ledger is None:
            continue
        ledgers.append(ledger)
        all_attempts.extend(ledger.attempts)

    if not all_attempts:
        return None

    return UserTurnUsage(
        agent_name="hc",
        attempts=tuple(all_attempts),
        ledgers=tuple(ledgers),
    )


def with_hc_child_user_turn_usage(
    user_turn_usage: tuple[UserTurnUsage, ...],
    manager: "SessionManager | None",
    *,
    parent: "SessionLike | None" = None,
) -> tuple[UserTurnUsage, ...]:
    """Append persisted ``hc`` child usage to plugin ``user_turn_usage`` when present."""
    hc_turn = collect_hc_child_user_turn_usage(manager, parent=parent)
    if hc_turn is None:
        return user_turn_usage
    return (*user_turn_usage, hc_turn)
