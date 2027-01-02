"""Control-plane contracts. Expected conversations are independent, flat copies."""

from __future__ import annotations

import random

import pytest
from pydantic import ValidationError

from fast_agent.session.journal.projection import Conflict, Projection, replay
from fast_agent.session.journal.records import (
    AttemptObserved,
    Batch,
    BranchSelected,
    Initialized,
    Origin,
    Parked,
    Record,
    Ref,
    Revised,
    Rewind,
    Root,
    Titled,
    Value,
)


def ref(text: str) -> Ref:
    return Ref.of(text.encode())


class Driver:
    """Simulate a host. Check every published prefix, including control-only changes."""

    def __init__(self) -> None:
        self.log: list[Batch] = []
        self.state = Projection("session")
        self.send(Initialized(agent="coder", revision="base", root=Root()))

    def send(self, *events: Record) -> None:
        batch = Batch(instance="session", events=events)
        before = self.state
        self.state = before.apply(batch)
        if self.state is before:
            return
        self.log.append(Batch.model_validate_json(batch.model_dump_json()))
        assert self.state == replay("session", self.log)
        assert before.sequence == len(self.log) - 1

    @property
    def cursor(self):
        return self.state.cursor("coder")

    def turn(self, name: str, *, root: Root | None = None) -> None:
        prompt = Root(messages=(*self.state.root("coder").messages, ref(name)))
        self.send(
            Revised(
                cursor=self.cursor, revision=name + "-in", cause="prompt", turn=name, root=prompt
            )
        )
        self.send(
            Revised(
                cursor=self.cursor, revision=name, cause="completed", turn=name, root=root or prompt
            )
        )

    def switch(self, branch: str) -> None:
        tip = self.state.agents["coder"].tips[branch]
        self.send(BranchSelected(cursor=self.cursor, branch=branch, tip=tip))


def test_two_alternatives_and_their_sandbox_survive_every_restart() -> None:
    h = Driver()
    a = Value(key="a", data=ref("1"))
    after_a = Root(messages=(ref("A"),), values=(a,))
    after_b = Root(
        messages=(ref("A"), ref("B")),
        values=(Value(key="b", data=ref("2")),),
        registry=ref("sealed-registry"),
        output_index=3,
    )
    h.turn("A", root=after_a)
    h.turn("B", root=after_b)
    frozen = h.state
    h.send(h.state.rewind("coder", "B"))
    assert h.cursor.branch == "b2"
    assert h.state.root("coder") == after_a
    assert h.state.agents["coder"].output_index == 3
    after_c = Root(messages=(ref("A"), ref("C")), values=(a, Value(key="c", data=ref("3"))))
    h.turn("C", root=after_c)
    h.switch("b1")
    assert h.state.root("coder") == after_b
    h.turn("D")
    h.switch("b2")
    assert h.state.turns("coder") == ("A", "C")
    assert h.state.turns("coder", "b1") == ("A", "B", "D")
    assert h.state.root("coder") == after_c
    assert frozen.turns("coder") == ("A", "B")
    assert dict(frozen.agents["coder"].tips) == {"b1": "B"}


def test_rewind_to_templates_and_same_operation_retry_are_durable() -> None:
    h = Driver()
    h.turn("A")
    h.send(h.state.rewind("coder", "A"))
    assert h.state.turns("coder") == ()
    assert h.state.root("coder") == Root()
    assert h.state.apply(h.log[-1]) == h.state
    assert h.state.root("coder", "b1").messages == (ref("A"),)
    with pytest.raises(Conflict):
        h.state.apply(
            Batch(instance="session", operation=h.log[-1].operation, events=h.log[0].events)
        )


def test_stale_picker_foreign_path_and_late_save_after_aba_are_rejected() -> None:
    h = Driver()
    h.turn("A")
    h.turn("B")
    stale = h.state.rewind("coder", "A")
    h.send(h.state.rewind("coder", "B"))
    with pytest.raises(Conflict):
        h.send(h.state.rewind("coder", "B"))
    with pytest.raises(Conflict):
        h.send(BranchSelected(cursor=h.cursor, branch="b1", tip="A"))
    h.switch("b1")
    assert h.cursor.tip == stale.cursor.tip
    with pytest.raises(Conflict):
        h.send(stale)
    with pytest.raises(Conflict):
        h.send(
            Revised(cursor=stale.cursor, revision="stale", cause="prompt", root=Root(), turn="X")
        )
    with pytest.raises(Conflict):
        replay("other", h.log)


def test_no_partial_publication_or_navigation_through_unfinished_tools() -> None:
    h = Driver()
    h.turn("A")
    h.send(Revised(cursor=h.cursor, revision="in", cause="prompt", turn="B", root=Root()))
    h.send(Revised(cursor=h.cursor, revision="request", cause="checkpoint", turn="B", root=Root()))
    saved = h.state
    with pytest.raises(Conflict):
        h.send(
            Initialized(agent="sibling", revision="base", root=Root()),
            h.state.rewind("coder", "A"),
        )
    assert "sibling" not in saved.agents
    with pytest.raises(Conflict):
        h.send(Revised(cursor=h.cursor, revision="bad", cause="completed", turn="A", root=Root()))
    h.send(Revised(cursor=h.cursor, revision="repair", cause="cancelled", turn="B", root=Root()))
    h.send(h.state.rewind("coder", "B"))
    assert h.cursor.tip == "A"


def test_late_observations_and_deliveries_remain_at_their_origin() -> None:
    h = Driver()
    h.turn("A")
    h.turn("B")
    origin = Origin(instance="session", agent="coder", branch="b1", revision="B-in", action="child")
    unknown = AttemptObserved(origin=origin, attempt="child-call", observation=1)
    h.send(unknown)
    h.send(h.state.rewind("coder", "B"))
    received = AttemptObserved(
        origin=origin, attempt="child-call", observation=2, usage=ref("tokens")
    )
    h.send(received, Parked(origin=origin, delivery="mail", message=ref("ready")))
    assert h.state.attempts["child-call"] == received
    assert h.state.pending("coder") == ()
    with pytest.raises(Conflict):
        h.send(
            Revised(
                cursor=h.cursor,
                revision="wake",
                turn="A",
                cause="wake",
                root=Root(),
                deliveries=("mail",),
            )
        )
    h.switch("b1")
    assert h.state.pending("coder") == ("mail",)
    h.send(
        Revised(
            cursor=h.cursor,
            revision="wake",
            turn="B",
            cause="wake",
            root=Root(messages=(ref("A"), ref("B"), ref("ready"))),
            deliveries=("mail",),
        )
    )
    assert h.state.pending("coder") == ()
    h.send(Revised(cursor=h.cursor, revision="after", turn="B", cause="completed", root=Root()))
    assert h.state.turns("coder") == ("A", "B")
    assert list(h.state.attempts) == ["child-call"]
    corrected = AttemptObserved(
        origin=origin, attempt="child-call", observation=3, usage=ref("revised")
    )
    h.send(Parked(origin=origin, delivery="mail", message=ref("ready")), corrected)
    h.send(unknown)
    assert h.state.pending("coder") == ()
    assert h.state.attempts["child-call"] == corrected
    with pytest.raises(Conflict):
        h.send(Parked(origin=origin, delivery="mail", message=ref("different")))
    with pytest.raises(Conflict):
        h.send(
            AttemptObserved(
                origin=origin, attempt="child-call", observation=3, usage=ref("different")
            )
        )


@pytest.mark.parametrize("seed", [13, 71, 997])
def test_generated_interleavings_against_independent_transcript_copies(seed: int) -> None:
    rng = random.Random(seed)
    h = Driver()
    h.send(Initialized(agent="other", revision="base", root=Root(messages=(ref("other"),))))
    # A copy of the entire visible transcript after each typed turn, rather
    # than an implementation of the revision tree or its lineage algorithm.
    branches: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {"b1": ()}
    origins: list[Origin] = []
    attempts: set[str] = set()
    active = "b1"
    for i in range(60):
        turns = branches[active]
        messages = turns[-1][1] if turns else ()
        action = rng.choice(
            ("send", "send", "rewind", "switch", "wake", "compact", "observe", "retry")
        )
        name = f"t{i}"
        if action == "rewind" and turns:
            cut = rng.randrange(len(turns))
            h.send(h.state.rewind("coder", turns[cut][0]))
            active = f"b{len(branches) + 1}"
            branches[active] = turns[:cut]
        elif action == "switch" and len(branches) > 1:
            active = rng.choice([b for b in branches if b != active])
            h.switch(active)
        elif action == "retry":
            assert h.state.apply(rng.choice(h.log)) is h.state
        elif action == "observe" and origins:
            h.send(
                AttemptObserved(
                    origin=rng.choice(origins), attempt=name, observation=1, usage=ref(name)
                )
            )
            attempts.add(name)
        elif action in ("compact", "wake") and turns:
            turn = turns[-1][0]
            if action == "compact":
                visible = (f"summary-{i}",)
                h.send(
                    Revised(
                        cursor=h.cursor,
                        turn=turn,
                        revision=name,
                        cause="compact",
                        root=Root(messages=(ref(visible[0]),)),
                    )
                )
            else:
                visible = (*messages, f"wake-{i}")
                root = Root(messages=tuple(ref(m) for m in visible))
                h.send(
                    Parked(
                        origin=Origin.at(h.cursor, name), delivery=name, message=ref(visible[-1])
                    )
                )
                h.send(
                    Revised(
                        cursor=h.cursor,
                        turn=turn,
                        revision=name + "-in",
                        cause="wake",
                        root=root,
                        deliveries=(name,),
                    )
                )
                h.send(
                    Revised(
                        cursor=h.cursor,
                        turn=turn,
                        revision=name,
                        cause=rng.choice(("failed", "cancelled", "completed")),
                        root=root,
                    )
                )
            branches[active] = (*turns[:-1], (turn, visible))
        else:
            h.turn(name)
            origins.append(Origin.at(h.cursor, name))
            branches[active] = (*turns, (name, (*messages, name)))
        assert h.cursor.branch == active
        assert not h.state.pending("coder")
        assert set(h.state.attempts) == attempts
        assert h.state.root("other").messages == (ref("other"),)
        for b, expected in branches.items():
            assert h.state.turns("coder", b) == tuple(t for t, _ in expected)
            content = expected[-1][1] if expected else ()
            assert h.state.root("coder", b).messages == tuple(ref(m) for m in content)


def test_input_record_boundary() -> None:
    with pytest.raises(ValidationError):
        Root(values=(Value(key="a", data=ref("1")), Value(key="a", data=ref("2"))))
    with pytest.raises(ValidationError):
        Batch.model_validate_json('{"instance":"x","events":[{"kind":"unrecognized"}]}')


def test_omitted_helper_registry_is_not_an_empty_registry() -> None:
    h = Driver()
    h.turn("A")
    h.turn("B", root=Root(registry="unavailable"))
    with pytest.raises(Conflict):
        h.turn("C")
    h.send(h.state.rewind("coder", "B"))
    with pytest.raises(Conflict):
        h.switch("b1")
    assert h.cursor.tip == "A"


def test_typed_turn_base_survives_a_wake_and_midturn_context_replacement() -> None:
    h = Driver()
    h.turn("A")
    for cause in ("wake", "compact", "completed"):
        h.send(
            Revised(
                cursor=h.cursor,
                revision=cause,
                turn="A",
                cause=cause,
                root=Root(messages=(ref("wake tail"),)),
            )
        )
    base = h.state.root("coder")
    h.turn("B")
    h.send(h.state.rewind("coder", "B"))
    assert h.state.root("coder") == base
    assert h.state.turns("coder") == ("A",)
    h.send(h.state.rewind("coder", "A"))
    assert h.cursor.tip == "base"


def test_sibling_commit_preserves_the_first_agents_cursor_and_unknown_usage() -> None:
    h = Driver()
    h.turn("A")
    before = h.cursor
    h.send(Initialized(agent="writer", revision="base", root=Root()))
    h.send(
        Revised(
            cursor=h.state.cursor("writer"),
            revision="pending",
            cause="prompt",
            turn="A",
            root=Root(),
        )
    )
    attempt = AttemptObserved(
        origin=Origin.at(h.state.cursor("writer"), "start"), attempt="worker", observation=1
    )
    h.send(attempt)
    h.send(Rewind(cursor=before, before="A", branch="b2", base="base"))
    assert h.state.cursor("writer").tip == "pending"
    assert h.state.attempts["worker"].usage is None
    with pytest.raises(Conflict):
        h.send(
            AttemptObserved(
                origin=Origin.at(before, "start"), attempt="worker", observation=2, usage=ref("1")
            )
        )
    with pytest.raises(Conflict):
        replay("session", [*h.log, h.log[-1]])


def test_shared_fork_base_is_not_authority_to_route_mail_to_the_parent() -> None:
    h = Driver()
    h.turn("A")
    h.turn("B")
    h.send(h.state.rewind("coder", "B"))
    origin = Origin.at(h.cursor, "task")
    assert origin.revision == "A"
    h.switch("b1")
    h.send(Parked(origin=origin, delivery="wake", message=ref("child")))
    assert not h.state.pending("coder")
    h.switch("b2")
    assert h.state.pending("coder") == ("wake",)
    for invalid in ({"branch": "b3"}, {"revision": "B"}, {"instance": "old"}):
        with pytest.raises(Conflict):
            h.send(
                Parked(
                    origin=origin.model_copy(update=invalid),
                    delivery="invalid",
                    message=ref("child"),
                )
            )


def test_rewind_verifies_recorded_branch_and_base_and_identifies_old_retries() -> None:
    h = Driver()
    h.turn("A")
    current = h.state
    h.switch("b1")
    assert h.state is current
    event = h.state.rewind("coder", "A")
    assert isinstance(event, Rewind)
    for invalid in ({"branch": "b1"}, {"branch": "b5"}, {"base": "A"}):
        with pytest.raises(Conflict):
            h.send(event.model_copy(update=invalid))
    h.send(event)
    original = h.log[-1]
    sequence = h.state.sequence
    h.switch("b1")
    h.send(h.state.rewind("coder", "A"))
    assert h.cursor.branch == "b3"
    assert h.state.published(original) == sequence
    assert h.state.apply(original) is h.state


@pytest.mark.parametrize("recover", [True, False])
def test_unavailable_registry_midturn_can_be_resealed_or_interrupted(recover: bool) -> None:
    h = Driver()
    h.send(Revised(cursor=h.cursor, revision="in", turn="A", cause="prompt", root=Root()))
    missing = Root(registry="unavailable")
    h.send(Revised(cursor=h.cursor, revision="r", turn="A", cause="checkpoint", root=missing))
    for cause in ("cancelled", "completed", "reseal"):
        with pytest.raises(Conflict):
            h.send(Revised(cursor=h.cursor, revision="lost", turn="A", cause=cause, root=Root()))
    if recover:
        sealed = Root(registry=ref("sealed"))
        with pytest.raises(Conflict):
            h.send(
                Revised(
                    cursor=h.cursor,
                    revision="bad",
                    turn="A",
                    cause="reseal",
                    root=Root(registry=ref("sealed"), messages=(ref("hidden edit"),)),
                )
            )
        h.send(Revised(cursor=h.cursor, revision="fixed", turn="A", cause="reseal", root=sealed))
        h.send(Revised(cursor=h.cursor, revision="A", turn="A", cause="completed", root=sealed))
    else:
        h.send(Revised(cursor=h.cursor, revision="A", turn="A", cause="cancelled", root=missing))
    assert h.state.agents["coder"].head().cause == ("completed" if recover else "cancelled")
    h.send(h.state.rewind("coder", "A"))
    assert h.cursor.tip == "base"


def test_opening_delivery_and_consecutive_prompt_share_the_first_turn() -> None:
    h = Driver()
    h.turn("A")
    h.send(h.state.rewind("coder", "A"))
    h.send(Parked(origin=Origin.at(h.cursor, "task"), delivery="hello", message=ref("wake")))
    h.send(
        Revised(
            cursor=h.cursor,
            revision="first",
            turn="B",
            cause="prompt",
            root=Root(messages=(ref("wake"),)),
            deliveries=("hello",),
        )
    )
    h.send(
        Revised(
            cursor=h.cursor,
            revision="next",
            turn="B",
            cause="checkpoint",
            root=Root(messages=(ref("wake"), ref("question"))),
        )
    )
    assert h.state.turns("coder") == ("B",)
    assert not h.state.pending("coder")


def test_all_required_objects_remain_reachable_and_title_is_independent() -> None:
    h = Driver()
    h.send(Titled(title=None))
    assert h.state.sequence == 1
    h.send(Titled(title="kept"))
    h.send(Titled(title="kept"))
    assert h.state.sequence == 2
    h.turn("A")
    origin = Origin.at(h.cursor, "a")
    root = Root(
        messages=(ref("msg"),),
        values=(Value(key="x", data=ref("data")),),
        helper_index=ref("index"),
        registry=ref("registry"),
        bindings=ref("bindings"),
        archives=(ref("archive"),),
    )
    h.send(
        Revised(cursor=h.cursor, revision="edited", turn="A", cause="edit", root=root),
        Parked(origin=origin, delivery="late", message=ref("pending")),
        AttemptObserved(origin=origin, attempt="usage", observation=1, usage=ref("tokens")),
    )
    assert set(h.log[-1].references()) == {
        ref(key)
        for key in ("msg", "data", "index", "registry", "bindings", "archive", "pending", "tokens")
    }
    with pytest.raises(Conflict):
        h.send(AttemptObserved(origin=origin, attempt="usage", observation=2))
    h.send(h.state.rewind("coder", "A"))
    assert h.state.title == "kept"
    h.switch("b1")
    assert h.state.root("coder") == root
    assert h.state.title == "kept"


def test_duplicate_or_out_of_band_claim_does_not_drain_mail() -> None:
    h = Driver()
    h.send(Parked(origin=Origin.at(h.cursor, "pre"), delivery="hello", message=ref("wake")))
    h.send(Revised(cursor=h.cursor, revision="start", turn="A", cause="prompt", root=Root()))
    for cause, claims in (("checkpoint", ("hello", "hello")), ("completed", ("hello",))):
        with pytest.raises(Conflict):
            h.send(
                Revised(
                    cursor=h.cursor,
                    revision="bad",
                    turn="A",
                    cause=cause,
                    root=Root(),
                    deliveries=claims,
                )
            )
    h.send(Revised(cursor=h.cursor, revision="end", turn="A", cause="failed", root=Root()))
    assert h.state.pending("coder") == ("hello",)
    assert h.state.agents["coder"].head().cause == "failed"
