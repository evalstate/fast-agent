"""Turn container reconciliation for the live transcript scroll view.

Select a page of conversation first, then spend spare space on optional sandbox
bodies. WorkbenchApp owns scroll anchoring, notices and focus management.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fast_agent.ui.live.widgets import (
    TranscriptTurnContainer,
    TurnDomBudget,
    measure_turn,
    sandbox_body_nodes,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.containers import VerticalScroll

    from fast_agent.ui.live.model import TurnRecord
    from fast_agent.ui.live.styles import DisclosureLevel


@dataclass(frozen=True, slots=True)
class TranscriptPage:
    """A contiguous slice and the automatic previews admitted for that slice."""

    turns: list[TurnRecord]
    start: int
    disclosure: DisclosureLevel
    previews: dict[str, frozenset[str]]

    @property
    def stop(self) -> int:
        return self.start + len(self.turns)


def _script_previews(
    budgets: list[TurnDomBudget], disclosure: DisclosureLevel, limit: int
) -> dict[str, frozenset[str]]:
    """Spend spare space newest first. Always allow the most recent script."""
    if disclosure in ("none", "minimal"):
        return {}
    remaining = limit - sum(b.content for b in budgets)
    previews: dict[str, set[str]] = {}
    for budget in budgets:  # measured newest first
        for cell in reversed(budget.cells):
            remaining -= sandbox_body_nodes(cell, disclosure)
            if remaining < 0 and previews:
                return {tid: frozenset(ids) for tid, ids in previews.items()}
            previews.setdefault(cell.turn_id, set()).add(cell.item_id)
    return {tid: frozenset(ids) for tid, ids in previews.items()}


class TranscriptTurnReconciler:
    """Reconcile windowed ``TurnRecord``s against mounted ``TranscriptTurnContainer``s."""

    def __init__(self) -> None:
        # Key replaceable rows here, not by DOM id: their predecessors can still
        # be awaiting Textual removal when a window change brings them back.
        self._containers: dict[str, TranscriptTurnContainer] = {}
        self._sealed_synced_turn_ids: set[str] = set()
        self._last_sync_turn_ids: tuple[str, ...] = ()
        self._last_sync_first_visible_turn_id: str | None = None
        self._page: TranscriptPage | None = None
        self._expanded_during_turn: TurnRecord | None = None
        self._budgets: dict[str, tuple[tuple[int, ...] | None, TurnDomBudget]] = {}

    def select_window(
        self,
        turns: list[TurnRecord],
        *,
        disclosure: DisclosureLevel,
        following: bool,
        prepend: bool,
        max_turns: int,
        max_nodes: int,
    ) -> TranscriptPage:
        """Keep a reading page or follow the live tail. Disclosure never sizes history."""
        # Only cache turns visited this pass (the page and its first excluded
        # neighbor). Never reparse a large, sealed answer on each streaming tick.
        previous = self._budgets
        self._budgets = {}

        def measure(turn: TurnRecord) -> TurnDomBudget:
            identity = turn.sealed_item_identity() if turn.ended_at is not None else None
            cached = previous.get(turn.turn_id)
            if identity is None or cached is None or cached[0] != identity:
                cached = identity, measure_turn(turn)
                self._sealed_synced_turn_ids.discard(turn.turn_id)
            self._budgets[turn.turn_id] = cached
            return cached[1]

        start = stop = len(turns)
        page = self._page
        # Appends preserve offsets; a history reload invalidates the old page.
        if not turns or turns[-1] is not self._expanded_during_turn:
            self._expanded_during_turn = None
        if page and page.turns and page.stop <= stop and turns[page.stop - 1] is page.turns[-1]:
            if prepend and page.stop == stop and turns[-1].ended_at is None:
                self._expanded_during_turn = turns[-1]
            if not following or self._expanded_during_turn is not None:
                start, stop = page.start, page.stop

        # Keep the admission decision for a reader's existing page. Appending
        # work or prepending history must not close the result under the cursor.
        retained = [measure(turn) for turn in reversed(turns[start:stop])]
        added: list[TurnDomBudget] = []
        if not retained or prepend:
            remaining = max_nodes
            while start:
                turn = turns[start - 1]
                budget = measure(turn)
                remaining -= budget.folded
                if added and (len(added) >= max_turns or remaining < 0):
                    # Let visible answers scroll away naturally before trimming.
                    row = self._mounted_turn(turn)
                    if row is None or not row.screen.can_view_partial(row):
                        break
                start -= 1
                added.append(budget)

        if retained and not following and page and page.disclosure == disclosure:
            previews = page.previews
            if added:
                previews = previews | _script_previews(added, disclosure, max_nodes)
        else:
            previews = _script_previews(retained + added, disclosure, max_nodes)
        return TranscriptPage(turns[start:stop], start, disclosure, previews)

    def _mounted_turn(self, turn: TurnRecord) -> TranscriptTurnContainer | None:
        """Return the tracked container only for this exact ``TurnRecord`` instance."""
        container = self._containers.get(turn.turn_id)
        return container if container is not None and container.turn is turn else None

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
        page: TranscriptPage,
        *,
        first_turn_model_label: str | None,
    ) -> TranscriptTurnContainer | None:
        """Mount missing rows. Return the tail to paint before backfilling a cold page."""
        self._page = page
        disclosure = page.disclosure
        pending: list[TranscriptTurnContainer] = []
        dirty: list[tuple[TranscriptTurnContainer, str | None]] = []

        # A dense transcript has roughly two folded widgets per terminal
        # row. Paint one screen from the live edge first. Avoid a second layout
        # for short pages; keep the full logical page for scrolling and F3.
        turns = page.turns
        if not self._containers and turns:
            screen = 2 * scroll.app.size.height
            weights = [self._budgets[t.turn_id][1].folded for t in reversed(turns)]
            if sum(weights) >= 2 * screen:
                remaining = screen
                for count, weight in enumerate(weights):
                    remaining -= weight
                    if remaining < 0 and count:
                        turns = turns[-count:]
                        break

        for index, turn in enumerate(turns, start=page.stop - len(turns)):
            model_label = first_turn_model_label if index == 0 else None
            previews = page.previews.get(turn.turn_id, frozenset())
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
                if (
                    turn.turn_id in self._sealed_synced_turn_ids
                    and container.sandbox_previews == previews
                    and (
                        container.disclosure == disclosure
                        or container.try_sync_receipts(disclosure, model_label)
                    )
                ):
                    continue
            container.sandbox_previews = previews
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
        if len(turns) < len(page.turns):
            return self._containers[turns[-1].turn_id]
        return None
