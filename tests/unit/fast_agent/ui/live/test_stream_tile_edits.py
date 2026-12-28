"""Scrollback edits must retain the identity of individual attachment tiles."""

from __future__ import annotations

import asyncio
import io
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.stream_session import KeyEvent, PasteEvent, StreamSession, TextEvent
from fast_agent.ui.prompt.attachment_tokens import build_local_attachment_token
from fast_agent.ui.prompt.completion_adapter import CompletionAdapter, CompletionCandidate

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.asyncio


def _session(tmp_path: Path, **kwargs: Any) -> StreamSession:
    out = io.StringIO()
    store = SessionActivityStore()
    session = StreamSession(
        store,
        reducer=ActivityReducer(store),
        renderer=PrimaryStreamRenderer(stream=out, cols=100, rows=30),
        output_stream=out,
        completion_adapter=CompletionAdapter(cwd=tmp_path),
        **kwargs,
    )
    session._running = True
    return session


async def _keys(session: StreamSession, *keys: str) -> None:
    for key in keys:
        await session.handle_event(KeyEvent(key))


@pytest.fixture
def token(tmp_path: Path) -> str:
    path = tmp_path / "same.txt"
    path.write_text("wanted")
    return build_local_attachment_token(path)


async def test_undo_and_redo_across_history_restore_the_submitted_path(
    tmp_path: Path, token: str
) -> None:
    other = build_local_attachment_token(tmp_path / "other" / "same.txt")
    submitted = asyncio.get_running_loop().create_future()

    async def capture(text: str) -> None:
        submitted.set_result(text)

    session = _session(tmp_path, initial_history=[other], submit_turn=capture)
    session.set_buffer(token)
    await _keys(session, "backspace", "up", "ctrl_z")
    assert session.expanded_buffer == token
    await _keys(session, "alt_z")
    assert session.expanded_buffer == other
    await _keys(session, "ctrl_z", "enter")
    assert await asyncio.wait_for(submitted, 2) == token


async def test_history_revalidates_identical_labels_and_restores_draft_caret(
    tmp_path: Path, token: str
) -> None:
    missing = build_local_attachment_token(tmp_path / "gone" / "same.txt")
    session = _session(tmp_path, initial_history=[missing, token])
    session.set_buffer(f"draft {token}", caret=6)
    for expected in (token, missing):
        await _keys(session, "up")
        assert session.buffer == "[same.txt]"
        assert session.expanded_buffer == expected
        task = session._host_services.missing_files.task
        if task is not None:
            await task
    assert missing.removeprefix("^file:") in session._missing_file_refs
    await _keys(session, "down", "down")
    assert session.expanded_buffer == f"draft {token}"
    assert session.cursor == 6


async def test_immediate_history_submission_keeps_literal_label(tmp_path: Path, token: str) -> None:
    submitted = asyncio.get_running_loop().create_future()

    async def capture(text: str) -> None:
        submitted.set_result(text)

    literal = "literal [same.txt]"
    session = _session(tmp_path, initial_history=[literal], submit_turn=capture)
    session.set_buffer(f"draft {token}")
    await _keys(session, "ctrl_r")
    await asyncio.sleep(0)
    assert session._active_sheet is not None
    await _keys(session, "alt_enter")
    assert await asyncio.wait_for(submitted, 2) == literal


async def test_edit_queue_alongside_a_literal_and_undo(tmp_path: Path, token: str) -> None:
    session = _session(tmp_path)
    literal = "literal [same.txt]"
    session.set_buffer(literal)
    session._enqueue_input(f"queued {token}", source="user", sender=None)
    await _keys(session, "alt_q")
    await asyncio.sleep(0)
    assert session._active_sheet is not None
    await _keys(session, "enter")
    await asyncio.sleep(0)
    assert session.expanded_buffer == f"{literal}\nqueued {token}"
    await _keys(session, "ctrl_z")
    assert session.expanded_buffer == literal


async def test_identical_literal_does_not_follow_a_shifted_or_cleared_tile(
    tmp_path: Path, token: str
) -> None:
    session = _session(tmp_path)
    session.set_buffer(token, caret=0)
    await session.handle_event(TextEvent("[same.txt] "))
    assert session.expanded_buffer == f"[same.txt] {token}"
    await _keys(session, "f10")
    assert session.expanded_buffer == "[same.txt]"
    await session.handle_event(PasteEvent(" [same.txt]"))
    assert session.expanded_buffer == "[same.txt] [same.txt]"


@pytest.mark.parametrize(("before", "after"), [("```\n", "\n```"), ("see:", "")])
async def test_paste_uses_surrounding_context(
    tmp_path: Path, token: str, before: str, after: str
) -> None:
    session = _session(tmp_path)
    session.set_buffer(before + after, caret=len(before))
    await session.handle_event(PasteEvent(token))
    assert session.expanded_buffer == session.buffer == before + token + after
    assert session.cursor == len(before + token)


@pytest.mark.parametrize("prefix", ["read ", "# Review\nread ", "#helper "])
async def test_paste_does_not_absorb_punctuation(tmp_path: Path, token: str, prefix: str) -> None:
    session = _session(tmp_path)
    session.set_buffer(prefix + ".", caret=len(prefix))
    await session.handle_event(PasteEvent(token))
    assert session.buffer == prefix + "[same.txt] ."
    assert session.expanded_buffer == prefix + token + " ."
    await _keys(session, "ctrl_z")
    assert session.buffer == prefix + "."


@pytest.mark.parametrize("prefix", ["/cmd ", "!echo "])
async def test_command_paste_is_verbatim(tmp_path: Path, token: str, prefix: str) -> None:
    session = _session(tmp_path)
    session.set_buffer(prefix + ".", caret=len(prefix))
    await session.handle_event(PasteEvent(token))
    assert session.expanded_buffer == session.buffer == prefix + token + "."


async def test_paste_immediately_after_a_tile_preserves_both(tmp_path: Path, token: str) -> None:
    other = build_local_attachment_token(tmp_path / "other" / "same.txt")
    session = _session(tmp_path)
    session.set_buffer(token)
    await session.handle_event(PasteEvent(other))
    assert session.expanded_buffer == f"{token} {other}"
    await _keys(session, "ctrl_z")
    assert session.expanded_buffer == token


@pytest.mark.parametrize("key", ["ctrl_d", "ctrl_w", "alt_backspace", "alt_d", "ctrl_u", "ctrl_k"])
async def test_delete_shortcuts_remove_whole_tile(tmp_path: Path, token: str, key: str) -> None:
    session = _session(tmp_path)
    session.set_buffer(token)
    await _keys(session, "home", "right", "right", key)
    assert session.buffer == ""
    await _keys(session, "ctrl_z")
    assert session.cursor == 2
    assert session.expanded_buffer == token


async def test_controller_prefill_round_trip_preserves_file_and_caret(
    tmp_path: Path, token: str
) -> None:
    session = _session(tmp_path)
    draft = f"{token} text"
    session.set_buffer(draft, caret=len(token) + 1)
    assert session.get_buffer() == draft
    assert session.get_caret() == len(token) + 1
    session.set_buffer_with_caret(f"{session.get_buffer()} ^tool:find", session.get_caret())
    assert session.expanded_buffer == f"{draft} ^tool:find"
    assert session.cursor == len("[same.txt] ")


async def test_completion_window_highlights_tile_after_hidden_and_wrapped_lines(
    tmp_path: Path, token: str
) -> None:
    session = _session(tmp_path, no_color=False)
    session.set_buffer("hidden\n" + "x" * 120 + f" {token}\n/foo")
    candidate = CompletionCandidate("/foobar", "/foobar", "", session.cursor - 4, session.cursor)
    rows = session._build_composer_lines(completions=([candidate], None))
    tile_line = next(line for line, _ in rows if "[same.txt]" in line)
    assert "\x1b[7;36m[same.txt]" in tile_line
