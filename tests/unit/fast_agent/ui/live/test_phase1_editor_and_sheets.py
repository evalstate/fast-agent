"""Phase 1B unit tests: editor.py v2 and pure composer sheets (HistorySearchSheet & QueueSheet)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from rich.cells import cell_len

from fast_agent.ui.live.composer_sheets import (
    HistorySearchSheet,
    HistorySelection,
    QueueActionResult,
    QueueSheet,
    pop_last_user_queued_input,
)
from fast_agent.ui.live.model import QueuedInputMessage, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.sheet_host import KeyEvent, TextEvent, layout_frame
from fast_agent.ui.prompt import editor
from fast_agent.ui.prompt.editor import (
    EditorOutcome,
    build_editor_argv,
    edit_text_in_editor,
    offset_to_line_byte_col,
    offset_to_line_col,
)

# ---------------------------------------------------------------------------
# 1. editor.py v2: offset_to_line_col & build_editor_argv
# ---------------------------------------------------------------------------


def test_offset_to_line_col_single_multiline_and_clamping() -> None:
    assert offset_to_line_col("", 0) == (1, 1)
    assert offset_to_line_col("hello", -10) == (1, 1)
    assert offset_to_line_col("hello", 0) == (1, 1)
    assert offset_to_line_col("hello", 3) == (1, 4)
    assert offset_to_line_col("hello", 99) == (1, 6)

    text = "first\nsecond\nthird"
    # "first\n" is 6 chars -> index 6 is 's' (line 2, col 1)
    assert offset_to_line_col(text, 6) == (2, 1)
    assert offset_to_line_col(text, 9) == (2, 4)
    # "first\nsecond\n" is 13 chars -> index 13 is 't' (line 3, col 1)
    assert offset_to_line_col(text, 13) == (3, 1)
    assert offset_to_line_col(text, len(text)) == (3, 6)


@pytest.mark.parametrize(
    ("cmd", "expected"),
    [
        (["nvim"], ["nvim", "+call cursor(3,7)", "/tmp/draft.md"]),
        (
            ["/usr/bin/vim", "-u", "NONE"],
            ["/usr/bin/vim", "-u", "NONE", "+call cursor(3,7)", "/tmp/draft.md"],
        ),
        (["vi"], ["vi", "+call cursor(3,7)", "/tmp/draft.md"]),
        (["hx"], ["hx", "/tmp/draft.md:3:7"]),
        (["helix"], ["helix", "/tmp/draft.md:3:7"]),
        (["micro"], ["micro", "/tmp/draft.md:3:7"]),
        (["nano"], ["nano", "+3,7", "/tmp/draft.md"]),
        (["kak"], ["kak", "+3:7", "/tmp/draft.md"]),
        (["emacs", "-nw"], ["emacs", "-nw", "+3:7", "/tmp/draft.md"]),
        (["emacsclient", "-t"], ["emacsclient", "-t", "+3:7", "/tmp/draft.md"]),
        (["code"], ["code", "--wait", "--goto", "/tmp/draft.md:3:7"]),
        (["code", "--wait"], ["code", "--wait", "--goto", "/tmp/draft.md:3:7"]),
        (["code-insiders", "-w"], ["code-insiders", "-w", "--goto", "/tmp/draft.md:3:7"]),
        (["cursor"], ["cursor", "--wait", "--goto", "/tmp/draft.md:3:7"]),
        (["windsurf"], ["windsurf", "--wait", "--goto", "/tmp/draft.md:3:7"]),
        (["codium"], ["codium", "--wait", "--goto", "/tmp/draft.md:3:7"]),
        (["zed"], ["zed", "--wait", "/tmp/draft.md:3:7"]),
        (["zeditor", "--wait"], ["zeditor", "--wait", "/tmp/draft.md:3:7"]),
        (["subl"], ["subl", "--wait", "/tmp/draft.md:3:7"]),
        (["sublime_text", "-w"], ["sublime_text", "-w", "/tmp/draft.md:3:7"]),
        (["my-custom-editor", "--flag"], ["my-custom-editor", "--flag", "/tmp/draft.md"]),
    ],
)
def test_build_editor_argv_variants(cmd: list[str], expected: list[str]) -> None:
    assert build_editor_argv(cmd, "/tmp/draft.md", line=3, col=7) == expected


# ---------------------------------------------------------------------------
# 2. editor.py v2: edit_text_in_editor behavior
# ---------------------------------------------------------------------------


class _FakePopen:
    def __init__(
        self,
        argv: list[str],
        *,
        returncode: int = 0,
        on_wait: Any = None,
        raise_on_wait: BaseException | None = None,
    ) -> None:
        self.argv = argv
        self._returncode = returncode
        self._on_wait = on_wait
        self._raise_on_wait = raise_on_wait
        self._done = False
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self._returncode if self._done else None

    def wait(self, timeout: float | None = None) -> int:
        _ = timeout
        if self._on_wait is not None and not self._done:
            self._on_wait(self.argv)
        if self._raise_on_wait is not None and not self.terminated:
            raise self._raise_on_wait
        self._done = True
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True
        self._done = True


def test_vim_utf8_byte_col_vs_char_col() -> None:
    # "café " has 'é' (2 UTF-8 bytes) at index 3 -> cursor=5 is char col 6, UTF-8 byte col 7!
    assert offset_to_line_col("café ", 5) == (1, 6)
    assert offset_to_line_byte_col("café ", 5) == (1, 7)
    assert offset_to_line_byte_col("line1\ncafé ", len("line1\ncafé ")) == (2, 7)
    # Vim uses byte_col while code/hx keep char col
    assert build_editor_argv(["nvim"], "/tmp/d.md", line=1, col=6, byte_col=7) == [
        "nvim",
        "+call cursor(1,7)",
        "/tmp/d.md",
    ]
    assert build_editor_argv(["code"], "/tmp/d.md", line=1, col=6, byte_col=7) == [
        "code",
        "--wait",
        "--goto",
        "/tmp/d.md:1:6",
    ]


def test_edit_text_in_editor_md_suffix_indentation_trailing_newline_and_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_argv: list[str] = []
    seen_paths: list[Path] = []

    def fake_popen(argv: list[str], **kwargs: Any) -> _FakePopen:
        _ = kwargs
        seen_argv.extend(argv)
        tmp_path = Path(argv[-1])
        seen_paths.append(tmp_path)
        assert tmp_path.suffix == ".md"
        assert tmp_path.name.startswith("fast-agent-draft-")
        assert tmp_path.read_text(encoding="utf-8") == "  hello world"
        # Simulate POSIX editor adding a single trailing newline while preserving leading indent
        tmp_path.write_text("  hello brave world\n", encoding="utf-8")
        return _FakePopen(argv, returncode=0)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    outcome = edit_text_in_editor(
        "  hello world",
        cursor=8,
        env={"VISUAL": "nvim"},
    )
    assert isinstance(outcome, EditorOutcome)
    assert outcome.text == "  hello brave world"
    assert outcome.changed is True
    assert outcome.aborted is False
    assert outcome.cleared is False
    assert outcome.error is None
    assert outcome.editor_label == "nvim"
    # "  hello " (prefix 8) + "brave " (inserted 6) + "world" (suffix 5) -> cursor at len - 5 = 14
    assert outcome.cursor == len("  hello brave ")
    assert seen_argv[:2] == ["nvim", "+call cursor(1,9)"]
    assert seen_paths and not seen_paths[0].exists()


def test_edit_text_in_editor_unchanged_keeps_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_popen(argv: list[str], **kwargs: Any) -> _FakePopen:
        _ = kwargs
        Path(argv[-1]).write_text("unchanged line\n", encoding="utf-8")
        return _FakePopen(argv, returncode=0)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    outcome = edit_text_in_editor("unchanged line", cursor=4, env={"EDITOR": "nano"})
    assert outcome.text == "unchanged line"
    assert outcome.changed is False
    assert outcome.aborted is False
    assert outcome.cleared is False
    assert outcome.cursor == 4


def test_edit_text_in_editor_cleared_flag_when_emptied(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_popen(argv: list[str], **kwargs: Any) -> _FakePopen:
        _ = kwargs
        Path(argv[-1]).write_text("\n", encoding="utf-8")
        return _FakePopen(argv, returncode=0)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    outcome = edit_text_in_editor("some draft text", cursor=5, env={"EDITOR": "vim"})
    assert outcome.text == ""
    assert outcome.changed is True
    assert outcome.cleared is True
    assert outcome.aborted is False
    assert outcome.cursor == 0


def test_edit_text_in_editor_nonzero_exit_preserves_draft_calm_abort(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_popen(argv: list[str], **kwargs: Any) -> _FakePopen:
        _ = kwargs
        Path(argv[-1]).write_text("corrupted", encoding="utf-8")
        return _FakePopen(argv, returncode=1)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    # `:cq` (non-zero exit) is a calm cancel: aborted=True, changed=False, error=None
    outcome = edit_text_in_editor("keep me", cursor=3, env={"EDITOR": "nvim"})
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert outcome.text == "keep me"
    assert outcome.cursor == 3
    assert outcome.changed is False
    assert outcome.aborted is True
    assert outcome.error is None


def test_edit_text_in_editor_terminates_child_on_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakePopen] = []

    def fake_popen(argv: list[str], **kwargs: Any) -> _FakePopen:
        _ = kwargs
        proc = _FakePopen(argv, raise_on_wait=KeyboardInterrupt())
        created.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    with pytest.raises(KeyboardInterrupt):
        edit_text_in_editor("draft", cursor=2, env={"EDITOR": "nvim"})

    assert created and created[0].terminated is True


def test_edit_text_in_editor_missing_binary_stays_silent(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_popen(argv: list[str], **kwargs: Any) -> _FakePopen:
        _ = kwargs
        raise FileNotFoundError(argv[0])

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    outcome = edit_text_in_editor("draft", cursor=2, env={"EDITOR": "no-such-editor"})
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert outcome.text == "draft"
    assert outcome.cursor == 2
    assert outcome.aborted is True
    assert outcome.error is not None
    assert "no-such-editor" in outcome.error


def test_get_text_from_editor_legacy_wrapper_still_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VISUAL", raising=False)
    monkeypatch.setenv("EDITOR", "fake-editor")

    def fake_popen(argv: list[str], **kwargs: Any) -> _FakePopen:
        _ = kwargs
        Path(argv[-1]).write_text("  preserved indent\n", encoding="utf-8")
        return _FakePopen(argv, returncode=0)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    assert editor.get_text_from_editor("orig") == "  preserved indent"


# ---------------------------------------------------------------------------
# 3. HistorySearchSheet
# ---------------------------------------------------------------------------


def test_history_search_sheet_filtering_selection_and_escape_flow() -> None:
    history = [
        "old prompt about tests",
        "",
        "   ",
        "write a plan for CompletionAdapter\ncover drilling and fuzzy",
        "fix the CompletionAdapter cwd on agent switch",
        "old prompt about tests",  # duplicate -> promoted to most recent (#1)
    ]
    sheet = HistorySearchSheet(history)
    f0 = sheet.frame()
    # Deduplicated most-recent-first: #1 old prompt, #2 fix..., #3 write a plan...
    assert [r.trail for r in f0.rows] == ["#1", "#2", "#3"]
    assert f0.rows[0].label == "old prompt about tests"
    assert " ↵ " in f0.rows[2].label
    assert f0.detail is not None

    # Filter with multi-term casefold + subsequence across multiline text
    for ch in "comp fuzzy":
        step = sheet.handle(TextEvent(ch))
        assert step is not None and not step.done

    f1 = sheet.frame()
    assert len(f1.rows) == 1
    assert "CompletionAdapter" in f1.rows[0].label
    assert f1.detail is not None
    assert len(f1.detail.lines) == 2

    # First Esc clears query (does not close)
    esc1 = sheet.handle(KeyEvent("escape"))
    assert esc1 is not None and not esc1.done
    assert sheet.frame().query == ""
    assert len(sheet.frame().rows) == 3

    # Toggle detail off/on with '?'
    sheet.handle(TextEvent("?"))
    assert sheet.frame().detail is None
    sheet.handle(TextEvent("?"))
    assert sheet.frame().detail is not None

    # Second Esc closes with None
    esc2 = sheet.handle(KeyEvent("escape"))
    assert esc2 is not None and esc2.done and esc2.result is None


def test_history_search_sheet_enter_vs_alt_enter() -> None:
    history = ["first entry", "second entry"]
    sheet = HistorySearchSheet(history)

    # Enter loads into composer (submit_now=False)
    step_enter = sheet.handle(KeyEvent("enter"))
    assert step_enter is not None and step_enter.done
    assert step_enter.result == HistorySelection(text="second entry", submit_now=False)

    # Move down and Alt+Enter submits immediately (submit_now=True)
    sheet2 = HistorySearchSheet(history)
    sheet2.handle(KeyEvent("down"))
    step_alt = sheet2.handle(KeyEvent("alt_enter"))
    assert step_alt is not None and step_alt.done
    assert step_alt.result == HistorySelection(text="first entry", submit_now=True)


@pytest.mark.parametrize("cols", [120, 72])
def test_history_search_sheet_layout_frame_fits_width(cols: int) -> None:
    history = [
        "single line prompt",
        "multi-line prompt\nline two with details\nline three for scrolling",
    ]
    sheet = HistorySearchSheet(history)
    sheet.handle(KeyEvent("alt_down"))
    lines = layout_frame(sheet.frame(), cols=cols, max_rows=18, no_color=True)
    assert lines
    assert len(lines) <= 18
    assert all(cell_len(text.plain) <= cols for text, _ in lines)


# ---------------------------------------------------------------------------
# 4. QueueSheet, format_queue_rows & pop_last_user_queued_input
# ---------------------------------------------------------------------------


def _sample_queue() -> list[QueuedInputMessage]:
    return [
        QueuedInputMessage(
            queue_id="q1",
            source="hc_peer",
            sender="t260",
            text='<hc from="t260">stage 2 reports due soon</hc>',
        ),
        QueuedInputMessage(
            queue_id="q2",
            source="user",
            sender=None,
            text="also run the widget tests",
        ),
        QueuedInputMessage(
            queue_id="q3",
            source="user",
            sender=None,
            text="then summarise the diff",
        ),
    ]


def test_queue_sheet_reorder_drop_protection_and_edit() -> None:
    items = _sample_queue()
    sheet = QueueSheet(items)

    # Cursor starts on hc_peer (index 0): 'd' must protect it
    step_protect = sheet.handle(TextEvent("d"))
    assert step_protect is not None and not step_protect.done
    assert len(items) == 3
    f = sheet.frame()
    assert f.status == "peer <hc> reports cannot be dropped"
    assert f.status_kind == "warning"

    # Enter on hc_peer shows read-only warning and does not pop
    step_ro = sheet.handle(KeyEvent("enter"))
    assert step_ro is not None and not step_ro.done
    assert len(items) == 3
    assert sheet.frame().status_kind == "warning"

    # Move down to user item q2 (index 1) and reorder later with ']'
    sheet.handle(KeyEvent("down"))
    sheet.handle(TextEvent("]"))
    assert [m.queue_id for m in items] == ["q1", "q3", "q2"]

    # Reorder earlier with '['
    sheet.handle(TextEvent("["))
    assert [m.queue_id for m in items] == ["q1", "q2", "q3"]

    # Drop user item q2 with 'd'
    sheet.handle(TextEvent("d"))
    assert [m.queue_id for m in items] == ["q1", "q3"]

    # Pop remaining user item q3 to edit with 'e'
    step_edit = sheet.handle(TextEvent("e"))
    assert step_edit is not None and step_edit.done
    assert step_edit.result == QueueActionResult(
        action="edit",
        text="then summarise the diff",
        removed_id="q3",
    )
    assert [m.queue_id for m in items] == ["q1"]


def test_queue_sheet_escape_and_layout_rendering() -> None:
    items = _sample_queue()
    sheet = QueueSheet(items)

    for cols in (120, 72):
        rendered = layout_frame(sheet.frame(), cols=cols, max_rows=16, no_color=True)
        assert rendered
        assert len(rendered) <= 16
        assert all(cell_len(text.plain) <= cols for text, _ in rendered)

    esc = sheet.handle(KeyEvent("escape"))
    assert esc is not None and esc.done and esc.result is None


def test_queue_sheet_live_drain_mid_open_never_deletes_shifted_item() -> None:
    live_queue: list[QueuedInputMessage] = [
        QueuedInputMessage(queue_id="q1", source="user", sender=None, text="one"),
        QueuedInputMessage(queue_id="q2", source="user", sender=None, text="/defer"),
    ]

    def pop_by_id(qid: str) -> QueuedInputMessage | None:
        for idx, item in enumerate(live_queue):
            if item.queue_id == qid:
                if item.source != "user":
                    return None
                return live_queue.pop(idx)
        return None

    sheet = QueueSheet(lambda: live_queue, on_pop_by_id=pop_by_id)
    f0 = sheet.frame()
    assert f0.rows[0].key == "q1"
    assert f0.rows[0].badge == ""
    assert f0.rows[0].trail == "you"

    # Active turn drains q1 BEFORE the user presses Enter on row 0
    live_queue.pop(0)
    assert [m.queue_id for m in live_queue] == ["q2"]

    step_enter = sheet.handle(KeyEvent("enter"))
    assert step_enter is not None and not step_enter.done
    # q2 MUST still be in the live queue!
    assert [m.queue_id for m in live_queue] == ["q2"]
    f1 = sheet.frame()
    assert f1.status == "already sent to active turn"
    assert f1.status_kind == "warning"


def test_queue_sheet_alt_down_does_not_reorder_and_backspace_does_not_drop() -> None:
    items = _sample_queue()
    sheet = QueueSheet(items)

    # Peer row strips markdown headings and hides edit/drop hints when selected
    items[0] = QueuedInputMessage(
        queue_id="q1",
        source="hc_peer",
        sender="t260",
        text='<hc from="t260">## Phase 1A Done</hc>',
    )
    f_peer = sheet.frame()
    assert f_peer.rows[0].label == "Phase 1A Done"
    assert f_peer.rows[0].badge == ""
    assert f_peer.rows[0].trail == "t260"
    from fast_agent.ui.sheet_hints import format_hints_plain

    f_peer_hints = format_hints_plain(f_peer.hints)
    assert "enter edit" not in f_peer_hints
    assert "esc close" in f_peer_hints
    assert "ctrl+c" not in f_peer_hints

    # Move to user item q2
    sheet.handle(KeyEvent("down"))
    # Alt+Down / Alt+Up ONLY scrolls preview, NEVER reorders items
    sheet.handle(KeyEvent("alt_down"))
    sheet.handle(KeyEvent("alt_down"))
    sheet.handle(KeyEvent("alt_up"))
    assert [m.queue_id for m in items] == ["q1", "q2", "q3"]

    # Backspace must NOT drop items
    sheet.handle(KeyEvent("backspace"))
    assert [m.queue_id for m in items] == ["q1", "q2", "q3"]

    # d drops q2 and u restores it (1-step undo)
    sheet.handle(TextEvent("d"))
    assert [m.queue_id for m in items] == ["q1", "q3"]
    sheet.handle(TextEvent("u"))
    assert len(items) == 3 and any(m.queue_id == "q2" for m in items)

    # pageup / pagedown work in both QueueSheet and HistorySearchSheet
    sheet.handle(KeyEvent("pagedown"))
    sheet.handle(KeyEvent("pageup"))
    h_sheet = HistorySearchSheet(["first", "second", "third"])
    assert h_sheet.frame(cols=90).rows[0].trail == ""
    assert h_sheet.frame(cols=120).rows[0].trail == "#1"
    h_sheet.handle(KeyEvent("pagedown"))
    h_sheet.handle(KeyEvent("pageup"))


def test_pop_last_user_queued_input_direct_and_with_reducers() -> None:
    # 1. Direct list mutation: skips trailing hc_peer / hc_notice
    items = [
        QueuedInputMessage(queue_id="u1", source="user", sender=None, text="first user"),
        QueuedInputMessage(queue_id="u2", source="user", sender=None, text="second user"),
        QueuedInputMessage(queue_id="p1", source="hc_peer", sender="t260", text="<hc>ping</hc>"),
    ]
    assert pop_last_user_queued_input(items) == "second user"
    assert [m.queue_id for m in items] == ["u1", "p1"]
    assert pop_last_user_queued_input(items) == "first user"
    assert [m.queue_id for m in items] == ["p1"]
    assert pop_last_user_queued_input(items) is None

    # 2. queue_id-based reducer
    removed_ids: list[str] = []

    class _IdReducer:
        def __init__(self, q: list[QueuedInputMessage]) -> None:
            self._q = q

        def remove_queued_input_by_id(self, queue_id: str) -> QueuedInputMessage | None:
            removed_ids.append(queue_id)
            for idx, msg in enumerate(self._q):
                if msg.queue_id == queue_id:
                    return self._q.pop(idx)
            return None

    items2 = _sample_queue()
    assert (
        pop_last_user_queued_input(items2, reducer=_IdReducer(items2)) == "then summarise the diff"
    )
    assert removed_ids == ["q3"]
    assert [m.queue_id for m in items2] == ["q1", "q2"]

    # 3. Real ActivityReducer (index-based remove_queued_input)
    store = SessionActivityStore()
    store.queued_inputs.extend(_sample_queue())
    reducer = ActivityReducer(store)
    assert (
        pop_last_user_queued_input(store.queued_inputs, reducer=reducer)
        == "then summarise the diff"
    )
    assert [m.queue_id for m in store.queued_inputs] == ["q1", "q2"]
