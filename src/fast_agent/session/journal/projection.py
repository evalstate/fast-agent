"""Pure transitions shared by live publication and recovery.

Only the control plane is folded. Selecting a revision reads its entire immutable
root, so navigation cannot accidentally replay a tool, helper or displaced delta.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from .records import (
    AttemptObserved,
    BranchSelected,
    BranchStarted,
    ChildObserved,
    Cursor,
    Initialized,
    Parked,
    Profiled,
    Revised,
    Rewind,
    Root,
    Titled,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from .records import Batch, Cause, Origin, Receipt, Record, Ref, SnapshotSource


class Conflict(ValueError):
    """A well-formed operation cannot follow this history."""


def _empty[K, V]() -> MappingProxyType[K, V]:
    return MappingProxyType({})


def _put[K, V](table: MappingProxyType[K, V], key: K, value: V) -> MappingProxyType[K, V]:
    # Copy the backing dict directly; unpacking the proxy visits every key
    # in Python on every revision. Older projections must remain immutable.
    updated = table.copy()
    updated[key] = value
    return MappingProxyType(updated)


def _get[T](table: MappingProxyType[str, T], key: str, what: str) -> T:
    if key not in table:
        raise Conflict(f"unknown {what}: {key!r}")
    return table[key]


def _share_items[T](previous: tuple[T, ...], items: tuple[T, ...]) -> tuple[T, ...]:
    if not previous or not items:
        return items
    if previous == items:
        return previous
    # Repacking, deletions and reordering can move entries. Match the entire
    # frozen model, not just a key or digest, and keep the new order and repeats.
    known = {item: item for item in previous}
    return tuple(known.get(item, item) for item in items)


def _share_root(previous: Root, root: Root) -> Root:
    """Keep complete roots, reusing equal frozen entries from the selected parent."""
    return root.model_copy(
        update={
            "messages": _share_items(previous.messages, root.messages),
            "archives": _share_items(previous.archives, root.archives),
            "values": _share_items(previous.values, root.values),
        }
    )


@dataclass(frozen=True, slots=True)
class Revision:
    parent: str | None
    branch: str
    root: Root
    turn: str | None = None
    in_progress: bool = False
    cause: Cause | None = None
    pending: tuple[str, ...] = ()
    receipts: tuple[Receipt, ...] = ()


@dataclass(frozen=True, slots=True)
class Agent:
    selected: str
    generation: int
    tips: MappingProxyType[str, str]
    revisions: MappingProxyType[str, Revision]
    bases: MappingProxyType[str, str]
    output_index: int
    forks: MappingProxyType[str, Rewind] = field(default_factory=_empty)
    next_branch: int = 2
    source: Cursor | SnapshotSource | None = None
    _known_floor_turns: InitVar[frozenset[str] | None] = None
    _floor_turns: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self, _known_floor_turns: frozenset[str] | None) -> None:
        # Retention can sever a revision's parent without discarding its turn.
        # Derive the index whenever a history is rebuilt (including dataclasses.replace
        # in retention). Ordinary transitions never add a new typed floor.
        if _known_floor_turns is None:
            _known_floor_turns = frozenset(
                rev.turn
                for rev in self.revisions.values()
                if rev.parent is None and rev.turn is not None
            )
        object.__setattr__(self, "_floor_turns", _known_floor_turns)

    @classmethod
    def initial(cls, event: Initialized) -> Agent:
        if len(set(event.pending)) != len(event.pending):
            raise Conflict("duplicate pending tool call")
        first = Revision(
            None,
            "b1",
            event.root,
            in_progress=event.interrupted or bool(event.pending),
            pending=event.pending,
        )
        return cls(
            "b1",
            1,
            MappingProxyType({"b1": event.revision}),
            MappingProxyType({event.revision: first}),
            _empty(),
            event.root.output_index,
            source=event.source,
        )

    def head(self, branch: str | None = None) -> Revision:
        tip = _get(self.tips, self.selected if branch is None else branch, "branch")
        return self.revisions[tip]

    def _lineage(self, branch: str | None = None) -> Iterator[str]:
        # A wake can extend a typed turn, and a compaction can replace every
        # visible message. Neither changes the pre-input base of that turn.
        turn = self.head(branch).turn
        # An explicit retention floor can keep the last turn ID (so a wake
        # still belongs to it) without a restorable pre-turn root.
        while turn is not None and turn in self.bases:
            yield turn
            turn = self.revisions[self.bases[turn]].turn

    def turns(self, branch: str | None = None) -> tuple[str, ...]:
        return tuple(reversed(tuple(self._lineage(branch))))

    def check_origin(self, origin: Origin) -> None:
        _get(self.tips, origin.branch, "origin branch")
        revision = _get(self.revisions, origin.revision, "origin revision")
        fork = self.forks.get(origin.branch)
        if revision.branch != origin.branch and not (fork and fork.base == origin.revision):
            raise Conflict("revision was never a tip of the originating branch")

    def navigate(self, event: Rewind | BranchSelected | BranchStarted) -> Agent:
        if self.head().in_progress:
            raise Conflict("finish or repair the open turn before navigating")
        agent = self
        branch = event.branch
        if isinstance(event, BranchStarted):
            if branch != f"b{self.next_branch}" or event.revision in self.revisions:
                raise Conflict("invalid fresh branch identity")
            initial = Revision(None, branch, Root(messages=event.messages))
            return replace(
                self,
                tips=_put(self.tips, branch, event.revision),
                revisions=_put(self.revisions, event.revision, initial),
                selected=branch,
                generation=self.generation + 1,
                next_branch=self.next_branch + 1,
                _known_floor_turns=self._floor_turns,
            )
        if isinstance(event, Rewind):
            target = event.base
            if event.before not in self._lineage() or self.bases[event.before] != target:
                raise Conflict("wrong base or turn is not on the selected path")
            if branch != f"b{self.next_branch}":
                raise Conflict("invalid new branch ID")
            agent = replace(
                self,
                tips=_put(self.tips, branch, target),
                forks=_put(self.forks, branch, event),
                next_branch=self.next_branch + 1,
                _known_floor_turns=self._floor_turns,
            )
        else:
            target = event.tip
            if _get(self.tips, branch, "branch") != target:
                raise Conflict("stale branch target")
            if branch == self.selected:
                return self
        if self.revisions[target].root.registry == "unavailable":
            raise Conflict("target has unavailable helpers")
        return replace(
            agent,
            selected=branch,
            generation=self.generation + 1,
            _known_floor_turns=self._floor_turns,
        )

    def advance(self, event: Revised) -> Agent:
        if event.revision in self.revisions:
            raise Conflict("duplicate revision")
        current = self.head()
        if event.cause in ("reseal", "compact"):
            if event.pending != current.pending or event.receipts:
                raise Conflict(f"{event.cause} cannot change pending actions")
        elif tuple(r.call for r in event.receipts) != current.pending:
            raise Conflict("receipts must settle the pending tool batch in order")
        elif event.pending and (
            event.cause != "checkpoint"
            or len(set(event.pending)) != len(event.pending)
            or event.receipts
        ):
            raise Conflict("invalid pending tool batch")
        order = sorted(r.order for r in event.receipts if r.order is not None)
        if order != list(range(1, len(order) + 1)) or any(
            r.order and r.outcome in ("unknown", "skipped") for r in event.receipts
        ):
            raise Conflict("invalid tool completion order")
        if event.receipts and event.cause not in ("checkpoint", "completed", "failed", "cancelled"):
            raise Conflict("expected tool receipt checkpoint or turn closure")
        if event.cause not in ("failed", "cancelled") and any(
            r.outcome in ("unknown", "skipped") for r in event.receipts
        ):
            raise Conflict("unknown outcomes require interrupted turn closure")
        unavailable = current.root.registry == "unavailable"
        bases = self.bases
        busy = current.in_progress
        if event.cause == "reseal":
            if (
                not unavailable
                or event.turn != current.turn
                or event.root.registry in (None, "unavailable")
                or event.root.model_copy(update={"registry": "unavailable"}) != current.root
            ):
                raise Conflict("reseal must replace only an unavailable registry")
        elif unavailable and not (
            event.cause in ("failed", "cancelled") and event.root.registry == "unavailable"
        ):
            raise Conflict("cannot continue without the previous helpers")
        elif event.cause == "prompt":
            if busy or event.turn is None or event.turn in bases or event.turn in self._floor_turns:
                raise Conflict("expected a new typed turn while idle")
            bases = _put(bases, event.turn, event.cursor.tip)
            busy = True
        elif event.turn != current.turn:
            raise Conflict("wrong typed turn")
        elif event.cause in ("wake", "activity"):
            if event.cause == "wake" and (busy or current.turn is None):
                raise Conflict("wake requires a preceding typed turn")
            if event.cause == "activity" and (busy or current.turn is not None):
                raise Conflict("unprompted activity requires an idle baseline")
            busy = True
        elif event.cause not in ("compact", "edit"):
            if not busy:
                raise Conflict("no open turn")
            busy = event.cause == "checkpoint"

        revision = Revision(
            event.cursor.tip,
            self.selected,
            _share_root(current.root, event.root),
            event.turn,
            busy,
            event.cause,
            event.pending,
            event.receipts,
        )
        return replace(
            self,
            tips=_put(self.tips, self.selected, event.revision),
            revisions=_put(self.revisions, event.revision, revision),
            bases=bases,
            output_index=max(self.output_index, event.root.output_index),
            _known_floor_turns=self._floor_turns,
        )


@dataclass(frozen=True, slots=True)
class Projection:
    """Immutable view of one published prefix; callers can safely retain old views."""

    instance: str
    sequence: int = 0
    agents: MappingProxyType[str, Agent] = field(default_factory=_empty)
    attempts: MappingProxyType[str, AttemptObserved] = field(default_factory=_empty)
    children: MappingProxyType[str, ChildObserved] = field(default_factory=_empty)
    inbox: MappingProxyType[str, Parked] = field(default_factory=_empty)
    consumed: frozenset[str] = frozenset()
    title: str | None = None
    profile: Ref | None = None
    _operations: MappingProxyType[str, tuple[bytes, int]] = field(
        default_factory=_empty, repr=False
    )

    def missing_usage_count(self, agent: str) -> int:
        """Admitted attempts across all branches without a receipt yet, including in flight."""
        return sum(
            item.usage is None and item.origin.agent == agent for item in self.attempts.values()
        )

    def live_references(self) -> Iterator[Ref]:
        """References needed after a baseline cut, including unselected branches."""
        if self.profile is not None:
            yield self.profile
        for agent in self.agents.values():
            for revision in agent.revisions.values():
                yield from revision.root.references()
        for attempt in self.attempts.values():
            if attempt.usage is not None:
                yield attempt.usage
        for item in self.inbox.values():
            yield item.message

    def check_delivery(self, origin: Origin) -> None:
        agent = _get(self.agents, origin.agent, "agent")
        if origin.branch in agent.tips and any(
            link.origin == origin for link in self.children.values()
        ):
            return  # The launch survives an explicit ancestry floor.
        agent.check_origin(origin)

    def cursor(self, agent: str) -> Cursor:
        view = _get(self.agents, agent, "agent")
        return Cursor(
            instance=self.instance,
            agent=agent,
            branch=view.selected,
            tip=view.tips[view.selected],
            generation=view.generation,
        )

    def rewind(self, agent: str, before: str) -> Rewind:
        cursor = self.cursor(agent)
        view = self.agents[agent]
        return Rewind(
            cursor=cursor,
            before=before,
            branch=f"b{view.next_branch}",
            base=_get(view.bases, before, "turn"),
        )

    def root(self, agent: str, branch: str | None = None) -> Root:
        return _get(self.agents, agent, "agent").head(branch).root

    def turns(self, agent: str, branch: str | None = None) -> tuple[str, ...]:
        return _get(self.agents, agent, "agent").turns(branch)

    def pending(self, agent: str) -> tuple[str, ...]:
        view = _get(self.agents, agent, "agent")
        return tuple(
            key
            for key, item in self.inbox.items()
            if key not in self.consumed
            and item.origin.agent == agent
            and item.origin.branch == view.selected
        )

    def published(self, batch: Batch) -> int | None:
        """A retry refers to its original publication, even after later commits."""
        if batch.instance != self.instance:
            raise Conflict("wrong session instance")
        previous = self._operations.get(batch.operation)
        if previous is None:
            return None
        if previous[0] != batch.fingerprint():
            raise Conflict("operation ID reused for different content")
        return previous[1]

    def apply(self, batch: Batch) -> Projection:
        """Prepare the whole operation or raise, leaving the prior view untouched."""
        return self._apply_batch(batch, None)

    def _apply_batch(self, batch: Batch, fingerprint: bytes | None) -> Projection:
        if self.published(batch) is not None:
            return self
        candidate = self
        for event in batch.events:
            candidate = candidate._apply(event)
        if candidate is self:
            return self
        sequence = self.sequence + 1
        if fingerprint is None:
            fingerprint = batch.fingerprint()
        return replace(
            candidate,
            sequence=sequence,
            _operations=_put(self._operations, batch.operation, (fingerprint, sequence)),
        )

    def _apply(self, event: Record) -> Projection:
        if isinstance(event, Profiled):
            return self if self.profile == event.profile else replace(self, profile=event.profile)
        if isinstance(event, Titled):
            return self if self.title == event.title else replace(self, title=event.title)
        if isinstance(event, Initialized):
            if event.agent in self.agents:
                raise Conflict("agent already initialized")
            return replace(self, agents=_put(self.agents, event.agent, Agent.initial(event)))
        if isinstance(event, (AttemptObserved, Parked, ChildObserved)):
            # Late receipts belong to their *origin*, not the current cursor.
            origin = event.origin
            agent = _get(self.agents, origin.agent, "agent")
            if origin.instance != self.instance:
                raise Conflict("foreign session origin")
            # A baseline may retire an origin revision, but never the identity
            # of a paid attempt or a child launch. Only those exact links are
            # allowed to vouch for a later correction.
            if isinstance(event, ChildObserved):
                link = self.children.get(event.session_id)
                if link is None:
                    agent.check_origin(origin)
                    if (
                        origin.branch != agent.selected
                        or origin.revision != agent.tips[agent.selected]
                        or event.instance == self.instance
                        or any(c.instance == event.instance for c in self.children.values())
                    ):
                        raise Conflict("invalid child launch")
                elif event == link:
                    return self
                elif (
                    link.origin != origin
                    or link.instance != event.instance
                    or event.through_seq <= link.through_seq
                ):
                    raise Conflict("child changed identity or lost progress")
                return replace(self, children=_put(self.children, event.session_id, event))
            if isinstance(event, Parked):
                if event.delivery in self.inbox:
                    if event != self.inbox[event.delivery]:
                        raise Conflict("delivery ID reused for different content")
                    return self
                if event.delivery in self.consumed:
                    raise Conflict("delivery already consumed")
                self.check_delivery(origin)
                return replace(self, inbox=_put(self.inbox, event.delivery, event))
            if event.child is not None:
                link = _get(self.children, event.child.session_id, "child session")
                if event.origin != link.origin or event.attempt != event.child.key(link.instance):
                    raise Conflict("invalid child receipt")
            previous = self.attempts.get(event.attempt)
            if previous is None and event.child is None:
                agent.check_origin(origin)
            if previous is not None:
                if previous.origin != origin or previous.child != event.child:
                    raise Conflict("attempt has another origin")
                if event == previous or event.observation < previous.observation:
                    return self
                if event.observation == previous.observation:
                    raise Conflict("contradictory attempt observations")
                if previous.usage is not None and event.usage is None:
                    raise Conflict("cannot discard reported usage")
            return replace(self, attempts=_put(self.attempts, event.attempt, event))

        name = event.cursor.agent
        if self.cursor(name) != event.cursor:
            raise Conflict("stale conversation cursor")
        agent = self.agents[name]
        consumed = self.consumed
        if isinstance(event, Revised):
            updated = agent.advance(event)
            if event.deliveries:
                if event.cause not in ("prompt", "wake", "checkpoint"):
                    raise Conflict("delivery requires an input boundary")
                pending = set(self.pending(name))
                for key in event.deliveries:
                    if key not in pending:
                        raise Conflict("delivery is not pending on the selected branch")
                    pending.remove(key)
                consumed = consumed.union(event.deliveries)
        else:
            updated = agent.navigate(event)
        if updated is agent:
            return self
        return replace(self, agents=_put(self.agents, name, updated), consumed=consumed)

    def extend_verified(self, batches: Iterable[tuple[Batch, bytes]]) -> Projection:
        """Replay batches with the digests verified by the wire reader, never live retries."""
        view = self
        for batch, fingerprint in batches:
            updated = view._apply_batch(batch, fingerprint)
            if updated is view:
                raise Conflict("duplicate or empty published operation")
            view = updated
        return view


def replay(instance: str, batches: Iterable[Batch]) -> Projection:
    return Projection(instance).extend_verified((b, b.fingerprint()) for b in batches)
