"""Toolkit-free host services and shared helpers for Stream and Workbench frontends.

This module MUST NOT import Textual — it is imported by default stream-mode
modules and enforced by ``test_stream_modules_do_not_import_textual``.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import time
from contextlib import nullcontext, suppress
from typing import TYPE_CHECKING, Any, Literal

from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.ui.live.draft_tokens import resolve_missing_draft_file_refs
from fast_agent.ui.live.model import BoundWakePayload, QueuedInputMessage
from fast_agent.ui.live.queue_preview import wake_display
from fast_agent.ui.live.sheet_host import notify_questionable_attachment
from fast_agent.ui.prompt.completion_adapter import CompletionCandidate, CompletionQuery

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from contextlib import AbstractContextManager
    from pathlib import Path

    from rich.text import Text

    from fast_agent.config import Settings
    from fast_agent.ui.live.model import SessionActivityStore
    from fast_agent.ui.live.model_picker_sheet import ModelPickerOutcome
    from fast_agent.ui.live.plugin_keymap import ChordMatcher, PluginKeyBinding
    from fast_agent.ui.live.sheet_host import InteractiveSheet
    from fast_agent.ui.model_picker_common import ProviderActivation
    from fast_agent.ui.prompt.completion_adapter import CompletionAdapter


# Accepts both single- and double-quoted sender attributes across multiline payloads.
HC_FROM_RE = re.compile(r"""<hc\s+from=["'](?P<sender>[^"']*)["']""", re.S)


def text_cache_key(text: Text) -> tuple[str, str, tuple[tuple[int, int, str], ...]]:
    """Return a hashable cache key capturing plain text, base style, and styled spans."""
    return (
        text.plain,
        str(text.style),
        tuple((s.start, s.end, str(s.style)) for s in text._spans),
    )


def classify_hc_paste(text: str) -> tuple[Literal["hc_peer", "hc_notice"], str | None]:
    """Classify a known herdr-core message as a peer message (with sender) or notice."""
    match = HC_FROM_RE.search(text)
    if match:
        return ("hc_peer", match.group("sender") or None)
    return ("hc_notice", None)


def classify_queued_input(
    raw_text: str,
) -> tuple[Literal["user", "hc_peer", "hc_notice"], str | None]:
    """Classify queued input as normal user text, herdr peer message, or herdr notice."""
    if not is_hc_message(raw_text):
        return ("user", None)
    return classify_hc_paste(raw_text)


def make_wake_queued_input(queue_id: str, payload: Any) -> QueuedInputMessage:
    """Keep the original wake for delivery; queue text is display-only for MCP wakes."""
    if isinstance(payload, str):
        source, sender = classify_queued_input(payload)
        if source != "user":
            return QueuedInputMessage(queue_id, source, sender, payload, payload=payload)
    heading, body, compact = wake_display(
        payload.payload if isinstance(payload, BoundWakePayload) else payload
    )
    return QueuedInputMessage(
        queue_id,
        "mcp_wake",
        heading if heading != "MCP wake" else None,
        body or "Background wake",
        payload=payload,
        compact_text=compact,
    )


def copy_text_value(
    text: str,
    *,
    copy_fn: Callable[[str], Any] | None = None,
) -> bool:
    """Copy ``text`` to the system clipboard via ``copy_fn`` or ``copy_text_pure``."""
    if copy_fn is not None:
        return bool(copy_fn(text))
    from fast_agent.ui.live.clipboard import copy_text_pure

    return bool(copy_text_pure(text))


async def run_host_editor(
    text: str,
    cursor: int | None,
    *,
    suspend: AbstractContextManager[None] | None,
    notify: Callable[[str], Any],
    editor_fn: Callable[..., Any] | None,
    pass_cursor: bool = False,
    draft: bool = False,
) -> tuple[str, int] | None:
    """Run one editor at a time with the terminal released, then report its result."""
    from fast_agent.ui.prompt.editor import EditorOutcome, edit_in_external_editor_async

    position = len(text) if cursor is None else max(0, min(cursor, len(text)))
    if suspend is None and editor_fn is None:
        return None
    try:
        with suspend if suspend is not None else nullcontext():
            if editor_fn is None:
                outcome = await edit_in_external_editor_async(text, cursor=position)
            else:
                kwargs = {"cursor": position} if pass_cursor else {}
                if inspect.iscoroutinefunction(editor_fn):
                    outcome = await editor_fn(text, **kwargs)
                else:
                    outcome = await asyncio.to_thread(editor_fn, text, **kwargs)
                    if inspect.isawaitable(outcome):
                        outcome = await outcome
    except Exception as exc:
        notify(f"editor error: {exc}")
        return None

    if isinstance(outcome, str):
        return outcome, len(outcome)
    if not isinstance(outcome, EditorOutcome):
        return None
    if outcome.error:
        notify(outcome.error)
    elif outcome.aborted:
        notify("edit cancelled · draft unchanged")
    elif outcome.changed:
        if draft and outcome.cleared:
            notify("draft cleared in editor · Ctrl+Z undo")
        elif draft and outcome.editor_label:
            notify(f"edited in {outcome.editor_label} · Ctrl+Z undo")
        return outcome.text, outcome.cursor
    return None


class MissingFileRefTracker:
    """Background resolver for missing ``^file:`` references in a live composer draft."""

    def __init__(
        self,
        *,
        get_current_text: Callable[[], str],
        is_active: Callable[[], bool],
        is_stopping: Callable[[], bool],
        on_changed: Callable[[], None],
    ) -> None:
        self._get_current_text = get_current_text
        self._is_active = is_active
        self._is_stopping = is_stopping
        self._on_changed = on_changed
        self.missing_refs: frozenset[str] = frozenset()
        self.checked_text: str | None = None
        self.pending_text: str | None = None
        self.task: asyncio.Task[None] | None = None

    def cancel(self) -> None:
        if self.task is not None and not self.task.done():
            self.task.cancel()
        self.task = None
        self.pending_text = None

    def schedule(self, text: str, *, cwd: Path | None) -> None:
        if "^file:" not in text.lower():
            if self.task is not None and not self.task.done():
                self.task.cancel()
            self.missing_refs = frozenset()
            self.checked_text = text
            self.pending_text = None
            return
        if text == self.checked_text or text == self.pending_text:
            return
        if self.task is not None and not self.task.done():
            self.task.cancel()

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.pending_text = None
            return

        snap = text
        self.pending_text = snap

        async def _check() -> None:
            missing = await asyncio.to_thread(resolve_missing_draft_file_refs, snap, cwd=cwd)
            if self.pending_text == snap:
                self.pending_text = None
            if not self._is_active() or self._is_stopping() or self._get_current_text() != snap:
                return
            self.checked_text = snap
            if missing != self.missing_refs:
                self.missing_refs = missing
                self._on_changed()

        self.task = loop.create_task(_check())


class DraftAttachmentTracker:
    """Debounced background attachment summariser shared by Stream and Workbench hosts."""

    def __init__(
        self,
        store: SessionActivityStore,
        *,
        get_current_text: Callable[[], str],
        is_active: Callable[[], bool],
        is_stopping: Callable[[], bool],
        notify_toast: Callable[[str], None],
        on_changed: Callable[[], None],
        allow_sync_fallback: bool = False,
    ) -> None:
        self._store = store
        self._get_current_text = get_current_text
        self._is_active = is_active
        self._is_stopping = is_stopping
        self._notify_toast = notify_toast
        self._on_changed = on_changed
        self._allow_sync_fallback = allow_sync_fallback

        self.gen: int = 0
        self.task: asyncio.Task[None] | None = None
        self.checked_key: tuple[str, str | None, str] | None = None
        self.pending_key: tuple[str, str | None, str] | None = None
        self.pending_debounce_s: float = 0.0
        self.questionable_toasted: bool = False

    def clear(self, *, notify_change: bool = False) -> bool:
        self.gen += 1
        if self.task is not None and not self.task.done():
            self.task.cancel()
        self.task = None
        self.checked_key = None
        self.pending_key = None
        self.questionable_toasted = False
        changed = self._store.set_draft_attachments(count=0, questionable=False, kinds=())
        if changed and notify_change and self._is_active():
            self._on_changed()
        return changed

    def apply_summary(self, key: tuple[str, str | None, str], summary: Any) -> bool:
        self.checked_key = key
        model_name = key[1]
        if summary is None:
            self.questionable_toasted = False
            return self._store.set_draft_attachments(count=0, questionable=False, kinds=())
        changed = self._store.set_draft_attachments(
            count=summary.count,
            questionable=summary.any_questionable,
            kinds=summary.mime_types,
        )
        self.questionable_toasted, toasted = notify_questionable_attachment(
            summary,
            model_name,
            already_toasted=self.questionable_toasted,
            notify_fn=self._notify_toast,
        )
        return True if toasted else changed

    def schedule(
        self,
        text: str,
        *,
        cwd: Path | None,
        debounce_s: float = 0.15,
        clear_notify: bool = False,
    ) -> None:
        model_name = self._store.world.model or None
        key = (text, model_name, str(cwd))
        if "^" not in text:
            self.clear(notify_change=clear_notify)
            self.checked_key = key
            return
        if key == self.checked_key:
            return
        if key == self.pending_key and debounce_s >= self.pending_debounce_s:
            return
        self.gen += 1
        gen = self.gen
        if self.task is not None and not self.task.done():
            self.task.cancel()
        snap = text
        self.pending_key = key
        self.pending_debounce_s = debounce_s

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is None:
            try:
                if self._allow_sync_fallback and debounce_s <= 0 and not self._is_stopping():
                    from fast_agent.ui.prompt.status_bar.attachment import (
                        summarize_draft_attachments,
                    )

                    summary = summarize_draft_attachments(snap, model_name=model_name, cwd=cwd)
                    if not self._is_stopping() and gen == self.gen:
                        if self.apply_summary(key, summary) and self._is_active():
                            self._on_changed()
            finally:
                if gen == self.gen:
                    self.pending_key = None
            return

        async def _check() -> None:
            try:
                if debounce_s > 0:
                    await asyncio.sleep(debounce_s)
                if self._is_stopping() or gen != self.gen:
                    return
                if self._is_active():
                    with suppress(Exception):
                        if self._get_current_text() != snap:
                            return
                from fast_agent.ui.prompt.status_bar.attachment import summarize_draft_attachments

                summary = await asyncio.to_thread(
                    summarize_draft_attachments,
                    snap,
                    model_name=model_name,
                    cwd=cwd,
                )
                if self._is_stopping() or gen != self.gen:
                    return
                if self._is_active():
                    with suppress(Exception):
                        if self._get_current_text() != snap:
                            return
                if self.apply_summary(key, summary) and self._is_active():
                    self._on_changed()
            finally:
                if gen == self.gen:
                    self.pending_key = None

        self.task = loop.create_task(_check())


class CompletionWarmupTracker:
    """Tracks async completion warm-up tasks and warmed candidate snapshots."""

    def __init__(self, adapter: CompletionAdapter) -> None:
        self._adapter = adapter
        self.last_context_gen: int = adapter.context_gen
        self.warmed: tuple[int, str, bool, list[CompletionCandidate], str | None] | None = None
        self.task: asyncio.Task[None] | None = None

    def invalidate(self) -> None:
        self.last_context_gen = self._adapter.context_gen
        self.warmed = None
        if self.task is not None and not self.task.done():
            self.task.cancel()
        self.task = None

    def match_warmed(
        self, before: str, *, requested: bool
    ) -> tuple[list[CompletionCandidate], str | None] | None:
        warmed = self.warmed
        if warmed is None:
            return None
        w_gen, w_before, w_req, w_cands, w_ghost = warmed
        if (
            w_gen == self.last_context_gen
            and w_before == before
            and (w_req == requested or (requested and not w_req and bool(w_cands)))
        ):
            return (list(w_cands), w_ghost)
        return None

    def schedule_warmup(
        self,
        *,
        before: str,
        requested: bool,
        get_snapshot: Callable[[], tuple[str, int]],
        is_active: Callable[[], bool],
        on_ready: Callable[[], None],
        delay_s: float = 0.06,
    ) -> None:
        if self.task is not None and not self.task.done():
            self.task.cancel()
        if not before or not self._adapter.needs_async_warmup(before, requested=requested):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        snap_buf, snap_cur = get_snapshot()
        snap_gen = self._adapter.context_gen

        async def _warm() -> None:
            await asyncio.sleep(delay_s)
            if get_snapshot() != (snap_buf, snap_cur) or self._adapter.context_gen != snap_gen:
                return
            cands, ghost = await self._adapter.refresh(
                CompletionQuery(text_before_cursor=before, requested=requested)
            )
            if (
                get_snapshot() == (snap_buf, snap_cur)
                and self._adapter.context_gen == snap_gen
                and is_active()
            ):
                self.last_context_gen = snap_gen
                self.warmed = (snap_gen, before, requested, list(cands), ghost)
                on_ready()

        self.task = loop.create_task(_warm())


async def dispatch_plugin_shortcut(
    binding: PluginKeyBinding,
    *,
    is_turn_running: bool,
    on_plugin_shortcut: Callable[[PluginKeyBinding], Awaitable[None]] | None,
    run_immediate_slash: Callable[[str], Awaitable[None]] | None,
    enqueue_command: Callable[[str], Any],
    notify_toast: Callable[[str], None],
    run_idle_command: Callable[[str], Awaitable[None]] | None,
) -> None:
    """Shared plugin shortcut dispatch for Stream and Workbench hosts."""
    if on_plugin_shortcut is not None:
        await on_plugin_shortcut(binding)
        return

    cmd = binding.command
    if is_turn_running:
        from fast_agent.ui.live.slash_policy import classify_live_slash_input

        policy = classify_live_slash_input(cmd, is_turn_active=True)
        if policy == "IMMEDIATE" and run_immediate_slash is not None:
            await run_immediate_slash(cmd)
        else:
            enqueue_command(cmd)
            notify_toast(f"{cmd} queued")
        return

    if run_idle_command is not None:
        await run_idle_command(cmd)


async def flush_expired_chord(
    matcher: ChordMatcher | None,
    *,
    clear_toast: Callable[[], None],
    can_replay: Callable[[], bool],
    replay_events: Callable[[tuple[Any, ...]], Awaitable[None]],
    now: float | None = None,
) -> bool:
    """Flush a timed-out chord prefix and replay buffered events if still eligible."""
    if matcher is None or not matcher.is_pending:
        return False
    miss = matcher.flush_timeout(now=time.monotonic() if now is None else now)
    if miss is None:
        return False
    clear_toast()
    if can_replay():
        await replay_events(miss.buffered_events)
    return True


class LiveHostServices:
    """Toolkit-free bundle of shared async host services for Stream and Workbench."""

    def __init__(
        self,
        store: SessionActivityStore,
        completion_adapter: CompletionAdapter,
        *,
        get_current_text: Callable[[], str],
        is_active: Callable[[], bool],
        is_stopping: Callable[[], bool],
        notify_toast: Callable[[str], None],
        on_draft_state_changed: Callable[[], None],
        copy_fn: Callable[[str], Any] | None = None,
        allow_sync_attachment_fallback: bool = False,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.completion_adapter = completion_adapter
        self.copy_fn = copy_fn
        self._settings = settings
        self.missing_files = MissingFileRefTracker(
            get_current_text=get_current_text,
            is_active=is_active,
            is_stopping=is_stopping,
            on_changed=on_draft_state_changed,
        )
        self.attachments = DraftAttachmentTracker(
            store,
            get_current_text=get_current_text,
            is_active=is_active,
            is_stopping=is_stopping,
            notify_toast=notify_toast,
            on_changed=on_draft_state_changed,
            allow_sync_fallback=allow_sync_attachment_fallback,
        )
        self.completion_warmup = CompletionWarmupTracker(completion_adapter)
        self._notify_toast = notify_toast
        self._navigation: asyncio.Task[None] | None = None

    def navigate_herdr(self, address: str, *, peek: bool) -> None:
        """Explicit action only. Never commit the completion or touch the draft."""
        from fast_agent.integrations.herdr_navigation import navigate_herdr_terminal

        async def navigate() -> None:
            if error := await navigate_herdr_terminal(address, peek=peek):
                self._notify_toast(error)

        if self._navigation is None or self._navigation.done():
            self._navigation = asyncio.create_task(navigate())

    async def pick_model(
        self,
        run_sheet: Callable[
            [InteractiveSheet[ModelPickerOutcome | None]], Awaitable[ModelPickerOutcome | None]
        ],
        before_cursor: Callable[[], str],
        *,
        activate_provider_fn: Callable[[ProviderActivation], Awaitable[bool]] | None = None,
        is_turn_active: Callable[[], bool] | bool = False,
    ) -> tuple[int, str] | None:
        """Upgrade an inline reference to the picker, or insert at the current caret."""
        from fast_agent.config import get_settings
        from fast_agent.paths import resolve_settings_start_path
        from fast_agent.ui.live.model_picker_sheet import run_live_model_selection
        from fast_agent.ui.prompt.model_completion import ModelReference, model_reference

        before = before_cursor()
        ref = model_reference(before, requested=False) or ModelReference(len(before), "")
        settings = self._settings or get_settings()
        index = self.completion_adapter.model_mentions
        world = self.store.world
        spec = await run_live_model_selection(
            run_sheet,
            settings=settings,
            insert=True,
            initial_query=ref.query,
            config_path=settings._config_file,
            env_dir=resolve_settings_start_path(settings),
            recent_models=index.recent_inserts,
            activate_provider_fn=activate_provider_fn,
            is_turn_active=is_turn_active,
            agent_name=world.agent_name,
        )
        if not spec or before != before_cursor():
            return None
        index.record(spec)
        return ref.start, ref.replacement(spec)

    def copy_text(self, text: str) -> bool:
        return copy_text_value(text, copy_fn=self.copy_fn)

    def cancel_background_tasks(self) -> None:
        self.missing_files.cancel()
        self.attachments.clear(notify_change=False)
        self.completion_warmup.invalidate()
        self.completion_adapter.herdr_mentions.cancel()
        if self._navigation is not None:
            self._navigation.cancel()


__all__ = [
    "CompletionWarmupTracker",
    "DraftAttachmentTracker",
    "HC_FROM_RE",
    "LiveHostServices",
    "MissingFileRefTracker",
    "classify_hc_paste",
    "classify_queued_input",
    "copy_text_value",
    "dispatch_plugin_shortcut",
    "flush_expired_chord",
    "run_host_editor",
    "text_cache_key",
]
