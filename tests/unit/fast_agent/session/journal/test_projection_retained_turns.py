"""Turn uniqueness includes unselected floors after pruning and restoring."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import pytest

from fast_agent.session.journal.checkpoint import State
from fast_agent.session.journal.maintenance import _retain
from fast_agent.session.journal.projection import Conflict, Projection
from fast_agent.session.journal.records import Batch, BranchStarted, Initialized, Revised, Root


@pytest.mark.parametrize("restore", [False, True])
def test_unselected_retained_turn_cannot_be_reused(restore: bool) -> None:
    def turn(view: Projection, turn_id: str) -> Projection:
        for cause, suffix in (("prompt", "input"), ("completed", "output")):
            view = view.apply(
                Batch(
                    instance="session",
                    events=(
                        Revised(
                            cursor=view.cursor("agent"),
                            revision=f"{turn_id}-{suffix}",
                            cause=cause,
                            turn=turn_id,
                            root=Root(),
                        ),
                    ),
                )
            )
        return view

    original = turn(
        Projection("session").apply(
            Batch(
                instance="session",
                events=(Initialized(agent="agent", revision="base", root=Root()),),
            )
        ),
        "earlier",
    )
    cut = replace(
        original, agents=MappingProxyType({"agent": _retain(original.agents["agent"], None, 0)})
    )
    if restore:
        cut = State.pack(cut, ()).projection(cut.instance, cut.sequence)
    assert original.turns("agent") == ("earlier",)
    assert cut.turns("agent") == ()
    assert cut.cursor("agent").tip == "earlier-output"

    other_branch = cut.apply(
        Batch(
            instance="session",
            events=(
                BranchStarted(
                    cursor=cut.cursor("agent"), branch="b2", revision="other", messages=()
                ),
            ),
        )
    )
    # A later batch, after both navigation and advances, still cannot reuse
    # the turn of the unselected floor, even though its input is gone.
    other_branch = turn(other_branch, "new")
    with pytest.raises(Conflict, match="expected a new typed turn while idle"):
        other_branch.apply(
            Batch(
                instance="session",
                events=(
                    Revised(
                        cursor=other_branch.cursor("agent"),
                        revision="newer-input",
                        cause="prompt",
                        turn="earlier",
                        root=Root(),
                    ),
                ),
            )
        )
    assert other_branch.turns("agent") == ("new",)
    assert cut.cursor("agent").tip == "earlier-output"
