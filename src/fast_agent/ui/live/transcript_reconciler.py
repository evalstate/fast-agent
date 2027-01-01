"""Turn container reconciliation for the live transcript scroll view.

Owns ``TranscriptTurnContainer`` identity, sealed-sync invalidation, prepend vs.
append mounting, and update dispatch so ``WorkbenchApp`` can stay focused on
window policy, notices, scroll anchoring, and focus management.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fast_agent.ui.live.widgets import TranscriptTurnContainer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.containers import VerticalScroll

    from fast_agent.ui.live.model import TurnRecord
    from fast_agent.ui.live.styles import DisclosureLevel


class TranscriptTurnReconciler:
    """Reconcile windowed ``TurnRecord``s against mounted ``TranscriptTurnContainer``s."""

    def __init__(self) -> None:
        # Key replaceable rows here, not by DOM id: their predecessors can still
        # be awaiting Textual removal when a window change brings them back.
        self._containers: dict[str, TranscriptTurnContainer] = {}
        self._sealed_synced_turn_ids: set[str] = set()
        self._last_sync_turn_ids: tuple[str, ...] = ()
        self._last_sync_first_visible_turn_id: str | None = None

    def has_turn(self, turn_id: str) -> bool:
        """Return whether a container is currently tracked for ``turn_id``."""
        return turn_id in self._containers

    def is_turn_mounted(self, turn: TurnRecord) -> bool:
        """Return whether the exact ``TurnRecord`` instance has a tracked container."""
        container = self._containers.get(turn.turn_id)
        return container is not None and container.turn is turn

    def invalidate_sealed(self, turn_id: str) -> None:
        """Force a full ``sync_turn`` on the next pass for a previously sealed turn."""
        self._sealed_synced_turn_ids.discard(turn_id)

    def tick_turn(self, turn_id: str, tick: int) -> None:
        """Advance animations for the tracked container matching ``turn_id``, if any."""
        container = self._containers.get(turn_id)
        if container is not None:
            container.tick_active(tick)

    def prepare(
        self,
        windowed_turns: Sequence[TurnRecord],
        *,
        first_visible_turn_id: str | None,
    ) -> TranscriptTurnContainer | None:
        """Prune stale rows and return the first retained row as the notice anchor."""
        current_turn_ids = tuple(t.turn_id for t in windowed_turns)
        turn_by_id = {t.turn_id: t for t in windowed_turns}
        retained_prev = tuple(tid for tid in self._last_sync_turn_ids if tid in turn_by_id)
        retained_curr = tuple(tid for tid in current_turn_ids if tid in self._containers)
        if retained_prev != retained_curr:
            self._sealed_synced_turn_ids.clear()
        elif (
            first_visible_turn_id != self._last_sync_first_visible_turn_id
            and first_visible_turn_id is not None
        ):
            self._sealed_synced_turn_ids.discard(first_visible_turn_id)
        self._last_sync_turn_ids = current_turn_ids
        self._last_sync_first_visible_turn_id = first_visible_turn_id

        for tid in list(self._containers):
            existing_turn = turn_by_id.get(tid)
            if existing_turn is None or self._containers[tid].turn is not existing_turn:
                self._containers.pop(tid).remove()
                self._sealed_synced_turn_ids.discard(tid)

        for turn in windowed_turns:
            if (container := self._containers.get(turn.turn_id)) is not None:
                return container
        return None

    def sync_turns(
        self,
        scroll: VerticalScroll,
        windowed_turns: Sequence[TurnRecord],
        *,
        hidden_earlier_count: int,
        disclosure: DisclosureLevel,
        first_turn_model_label: str | None,
    ) -> None:
        """Mount each run of new rows before the next retained row, then sync dirty turns."""
        pending: list[TranscriptTurnContainer] = []
        dirty: list[tuple[TranscriptTurnContainer, str | None]] = []

        for index, turn in enumerate(windowed_turns, start=hidden_earlier_count):
            model_label = first_turn_model_label if index == 0 else None
            container = self._containers.get(turn.turn_id)
            if container is None:
                container = TranscriptTurnContainer(
                    turn, disclosure=disclosure, model_label=model_label
                )
                self._containers[turn.turn_id] = container
                pending.append(container)
            else:
                # Handles both revealed history and replacements in the middle of the window.
                if pending:
                    scroll.mount(*pending, before=container)
                    pending.clear()
                if turn.ended_at is not None and turn.turn_id in self._sealed_synced_turn_ids:
                    if container.disclosure == disclosure or container.try_sync_receipts(
                        disclosure, model_label
                    ):
                        continue
            dirty.append((container, model_label))

        if pending:
            scroll.mount(*pending)

        for container, model_label in dirty:
            turn = container.turn
            container.sync_turn(turn, disclosure=disclosure, model_label=model_label)
            if turn.ended_at is not None:
                self._sealed_synced_turn_ids.add(turn.turn_id)
            else:
                self._sealed_synced_turn_ids.discard(turn.turn_id)
