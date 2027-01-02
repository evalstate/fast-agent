"""Pinned, effect-free views of the v9 store. No manager or legacy discovery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import local, wire
from .projection import Conflict

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

    from .conversation import Preview
    from .projection import Agent, Revision
    from .records import Cursor, Ref


def _is_typed_input(message: PromptMessageExtended) -> bool:
    from fast_agent.history.turns import is_hc_prompt, is_mcp_events_prompt, is_user_prompt

    return (
        is_user_prompt(message)
        and not message.tool_results
        and not (is_hc_prompt(message) or is_mcp_events_prompt(message))
    )


def _admitted_prompt(
    admission: Revision, base: Revision, read: Callable[[Ref], bytes]
) -> PromptMessageExtended | None:
    from fast_agent.history.turns import is_user_prompt

    from .messages import decode_messages

    prefix = base.root.messages
    refs = admission.root.messages
    # An empty base can't distinguish a newly injected prefix from
    # a multi-chunk delta. A lone delta chunk is unambiguous.
    if (prefix or len(refs) == 1) and refs[: len(prefix)] == prefix:
        # Turn.before encodes the delta separately. Its first message is
        # the prompt, even if appended wakes fill several more chunks.
        if len(refs) == len(prefix):
            return None
        prompt = decode_messages((refs[len(prefix)],), read)[0]
        return prompt if is_user_prompt(prompt) and not prompt.tool_results else None

    # A before-LLM hook may have replaced the prefix. Stay in
    # the admission and skip in-turn inputs and deliveries.
    return next(
        (
            message
            for ref in reversed(refs)
            for message in reversed(decode_messages((ref,), read))
            if _is_typed_input(message)
        ),
        None,
    )


def message_previews(messages: Iterable[PromptMessageExtended]) -> tuple[str | None, str | None]:
    """Best effort at an imported, trimmed or edited boundary without admissions."""
    from fast_agent.session.session_manager import _first_user_preview, _last_user_prompt

    prompts = [message for message in messages if _is_typed_input(message)]
    return _first_user_preview(prompts), _last_user_prompt(prompts)


@dataclass(frozen=True, slots=True)
class Pinned:
    """Read this generation only, even if its owner advances or changes branches."""

    snapshot: local.Snapshot
    name: str

    @property
    def session_id(self) -> str:
        return self.snapshot.manifest.session_id

    @property
    def history(self) -> Agent:
        return self.snapshot.view.agents[self.name]

    @property
    def cursor(self) -> Cursor:
        return self.snapshot.view.cursor(self.name)

    def messages(self, branch: str | None = None) -> list[PromptMessageExtended]:
        from .messages import decode_messages, pending_calls

        target = self.history.head(branch)
        refs = target.root.messages
        with self.snapshot.reader() as load:
            messages = decode_messages(refs, load)
        if pending_calls(messages) != target.pending:
            raise ValueError("pending tool batch does not match the request")
        return messages

    def _prompt_messages(self, turns: tuple[str, ...]) -> Iterator[PromptMessageExtended]:
        revisions = self.history.revisions
        admissions = {rev.turn: rev for rev in revisions.values() if rev.cause == "prompt"}
        with self.snapshot.reader() as read:
            for turn in turns:
                admission = admissions.get(turn)
                if admission is None or admission.parent is None:
                    raise ValueError("missing prompt admission")
                prompt = _admitted_prompt(admission, revisions[admission.parent], read)
                if prompt is None:
                    raise ValueError("missing typed prompt")
                yield prompt

    def prompt(self, turn: str) -> PromptMessageExtended:
        [prompt] = self._prompt_messages((turn,))
        return prompt

    def prompts(self, branch: str | None = None) -> list[str]:
        """Typed rewind targets, not rows in the currently visible transcript."""
        return [m.first_text() for m in self._prompt_messages(self.history.turns(branch))]

    def prompt_previews(
        self, tip: str, messages: list[PromptMessageExtended]
    ) -> tuple[str | None, str | None]:
        """Preview the selected lineage, not its synthetic model-visible input.

        Only navigation reconstructs this metadata. Dispatch already has the
        admitted prompt and updates the preview incrementally.
        """
        from fast_agent.session.session_manager import _first_user_preview, _last_user_prompt

        from .messages import decode_messages

        revisions = self.history.revisions
        head = current = revisions[tip]
        admissions: list[tuple[Revision, Revision]] = []
        while current.parent is not None:
            parent = revisions[current.parent]
            if current.cause == "edit" and current.root.messages != parent.root.messages:
                break
            if current.cause == "prompt":
                admissions.append((current, parent))
            current = parent

        # Treat the history as supplied at an edit or a retained/imported root.
        # This also keeps any imported text preceding newer typed admissions.
        with self.snapshot.reader() as read:
            base = (
                messages
                if current.root.messages == head.root.messages
                else decode_messages(current.root.messages, read)
            )
            first, last = message_previews(base)
            if first is None:
                for admission, parent in reversed(admissions):
                    prompt = _admitted_prompt(admission, parent, read)
                    if prompt is not None and (first := _first_user_preview([prompt])):
                        break
            for admission, parent in admissions:
                prompt = _admitted_prompt(admission, parent, read)
                if prompt is not None and (preview := _last_user_prompt([prompt])):
                    last = preview
                    break
        return first, last

    def branches(self) -> tuple[Preview, ...]:
        from .conversation import preview

        return tuple(preview(self.snapshot.view, self.name, branch) for branch in self.history.tips)


def pin(snapshot: local.Snapshot) -> Pinned:
    if len(snapshot.view.agents) != 1:
        raise Conflict("expected a single-agent journal")
    return Pinned(snapshot, next(iter(snapshot.view.agents)))


def list_sessions(home: Path, *, workspace: Path | None = None) -> local.SessionIndex:
    index = local.list_sessions(home)
    # Never adopt an application's session in the dedicated single-agent
    # host, even if its public ID happens to be a 32-character hex string.
    scope = wire.workspace_id(workspace) if workspace is not None else None
    return local.SessionIndex(
        tuple(
            m
            for m in index.sessions
            if m.profile is None and (scope is None or m.workspace == scope)
        ),
        index.unreadable,
    )


def resolve(home: Path, session_id: str, *, workspace: Path | None = None) -> str:
    """Only 'latest' is a selector. No list numbers, prefixes, paths or fall-through."""
    if session_id != "latest":
        return wire.FILE_ID.validate_python(session_id, strict=True)
    index = list_sessions(home, workspace=workspace)
    if index.unreadable:
        # With a damaged manifest neither its workspace nor its ordering is
        # known. Never silently continue a different session.
        raise local.CorruptJournal("cannot determine latest; use an exact journal ID")
    if not index.sessions:
        raise FileNotFoundError("no journal sessions")
    return index.sessions[0].session_id


def read(home: Path, session_id: str) -> Pinned:
    return pin(local.read_session(home, resolve(home, session_id)))
