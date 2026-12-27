"""Tests for compact inline file attachment tokens across StreamSession and WorkbenchApp."""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
from typing import Any

import pytest

from fast_agent.ui.live.composer_sheets import HistorySearchSheet
from fast_agent.ui.live.draft_tokens import (
    DraftFileAliases,
    compact_file_tokens_for_display,
    format_draft_pill,
    scan_draft_tokens,
)
from fast_agent.ui.live.model import QueuedInputMessage, SessionActivityStore
from fast_agent.ui.live.queue_preview import queue_preview
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.stream_session import KeyEvent, PasteEvent, StreamSession
from fast_agent.ui.prompt import clipboard_image as clip_mod
from fast_agent.ui.prompt.attachment_tokens import build_local_attachment_token
from fast_agent.ui.prompt.clipboard_image import PastedClipboardImage
from fast_agent.ui.prompt.completion_adapter import CompletionAdapter
from fast_agent.ui.prompt.editor import EditorOutcome

_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _write_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_PNG_1X1)
    return path


def _make_stream_session(
    tmp_path: Path,
    *,
    submit_turn: Any = None,
    editor_fn: Any = None,
    initial_history: list[str] | None = None,
) -> StreamSession:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    out = io.StringIO()
    renderer = PrimaryStreamRenderer(stream=out, cols=100, rows=30, no_color=True)
    adapter = CompletionAdapter(cwd=tmp_path)
    adapter.path_index.refresh_sync()
    session = StreamSession(
        store,
        reducer=reducer,
        renderer=renderer,
        output_stream=out,
        submit_turn=submit_turn,
        completion_adapter=adapter,
        initial_history=initial_history or (),
        editor_fn=editor_fn,
        enable_clipboard_image_paste=True,
        no_color=True,
    )
    session._running = True
    return session


def test_draft_file_aliases_formatting_collisions_and_boundaries(tmp_path: Path) -> None:
    aliases = DraftFileAliases()

    clip1 = _write_png(tmp_path / "fast-agent-clipboard-aaa.png")
    clip2 = _write_png(tmp_path / "fast-agent-clipboard-bbb.png")
    spaced = _write_png(tmp_path / "dir1" / "Screen Shot 2026 [1].png")
    same_name_a = _write_png(tmp_path / "a" / "shot.jpg")
    same_name_b = _write_png(tmp_path / "b" / "shot.jpg")
    long_name = tmp_path / "Screenshot_20261226_143022_Chrome_very_long_filename.png"
    long_name.write_bytes(_PNG_1X1)
    pdf = tmp_path / "quarterly report.pdf"
    pdf.write_text("%PDF-1.4\n", encoding="utf-8")

    assert aliases.register_path(clip1) == "[clipboard.png]"
    assert aliases.register_path(clip2) == "[clipboard-2.png]"
    assert aliases.register_path(spaced) == "[Screen_Shot_2026__1_.png]"
    assert aliases.register_path(same_name_a) == "[shot.jpg]"
    assert aliases.register_path(same_name_b) == "[shot-2.jpg]"
    # Re-registering the exact same path reuses its alias.
    assert aliases.register_path(same_name_a) == "[shot.jpg]"

    long_alias = aliases.register_path(long_name)
    assert long_alias.startswith("[") and long_alias.endswith(".png]")
    assert "…" in long_alias
    assert len(long_alias) <= 34  # brackets + max 32 chars

    assert aliases.register_path(pdf) == "[quarterly_report.pdf]"
    assert aliases.register_token("^file:file:///tmp/my%20diagram.svg") == "[my_diagram.svg]"

    # Expand replaces registered tokens outside code spans and leaves literal brackets alone.
    draft = (
        "compare [shot.jpg] [shot-2.jpg] [quarterly_report.pdf] "
        "[unregistered.png] `[shot.jpg]` ^file:README.md"
    )
    expanded = aliases.expand(draft)
    assert build_local_attachment_token(same_name_a) in expanded
    assert build_local_attachment_token(same_name_b) in expanded
    assert build_local_attachment_token(pdf) in expanded
    assert "[unregistered.png]" in expanded
    assert "`[shot.jpg]`" in expanded
    assert "^file:README.md" in expanded

    # Compact only compacts absolute ^file: tokens, leaving workspace-relative ^file: intact.
    fresh = DraftFileAliases()
    raw = (
        f"see {build_local_attachment_token(pdf)} and ^file:src/app.py "
        f"and `{build_local_attachment_token(same_name_a)}`"
    )
    compacted, mapped_cur = fresh.compact_text(raw, cursor=len(raw))
    assert compacted == (
        f"see [quarterly_report.pdf] and ^file:src/app.py "
        f"and `{build_local_attachment_token(same_name_a)}`"
    )
    assert mapped_cur == len(compacted)


def test_draft_file_aliases_scan_pill_and_cursor_mapping(tmp_path: Path) -> None:
    aliases = DraftFileAliases()
    img = _write_png(tmp_path / "shot.jpg")
    alias = aliases.register_path(img)
    canonical = build_local_attachment_token(img)

    line = f"look at {alias} and [literal.jpg]"
    from fast_agent.ui.live.draft_tokens import draft_token_style_slot
    from fast_agent.ui.live.styles import resolve_style

    toks = scan_draft_tokens(line, file_aliases=aliases)
    assert [(t.kind, line[t.start : t.end]) for t in toks] == [("file_tile", "[shot.jpg]")]
    assert draft_token_style_slot("file_tile") == "attachment.tile"
    assert resolve_style("attachment.tile").reverse is True
    assert resolve_style("attachment.tile_missing").reverse is True

    pill = format_draft_pill(line, no_color=True, file_aliases=aliases)
    assert pill is not None
    assert "1 file" in pill.plain

    # Missing-file highlight works through canonical raw ref.
    raw_ref = canonical[len("^file:") :]
    missing_toks = scan_draft_tokens(line, missing_refs=frozenset({raw_ref}), file_aliases=aliases)
    assert missing_toks[0].kind == "missing_file_tile"

    # Cursor mapping round-trips across expand_text and compact_text.
    text = f"before {alias} after"
    for pos in (0, 7, 10, 7 + len(alias), len(text)):
        expanded, exp_cur = aliases.expand_text(text, cursor=pos)
        assert exp_cur is not None
        compacted, comp_cur = aliases.compact_text(expanded, cursor=exp_cur)
        assert compacted == text
        if pos <= 7:
            assert comp_cur == pos
        elif pos < 7 + len(alias):
            assert comp_cur == 7 + len(alias)
        else:
            assert comp_cur == pos


def test_queue_preview_and_history_sheet_display_compact_tokens(tmp_path: Path) -> None:
    clip = _write_png(tmp_path / "fast-agent-clipboard-abc123.png")
    pdf = tmp_path / "My Report.pdf"
    pdf.write_text("pdf", encoding="utf-8")
    raw = f"review {build_local_attachment_token(clip)} {build_local_attachment_token(pdf)}"

    assert compact_file_tokens_for_display(raw) == "review [clipboard.png] [My_Report.pdf]"
    queued = QueuedInputMessage("q1", "user", None, raw)
    assert queue_preview(queued) == "you: review [clipboard.png] [My_Report.pdf]"
    # Underlying queued text stays canonical for delivery.
    assert queued.text == raw

    sheet = HistorySearchSheet([raw], initial_query="clipboard.png")
    frame = sheet.frame(cols=100)
    assert len(frame.rows) == 1
    assert frame.rows[0].label == "review [clipboard.png] [My_Report.pdf]"


@pytest.mark.asyncio
async def test_stream_session_compact_paste_atomic_delete_undo_f10_and_roundtrips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip1 = _write_png(tmp_path / "fast-agent-clipboard-one.png")
    clip2 = _write_png(tmp_path / "fast-agent-clipboard-two.png")
    herdr1 = _write_png(tmp_path / "herdr-core" / "default" / "files" / "t1" / "My Shot.jpg")
    herdr2 = _write_png(tmp_path / "herdr-core" / "default" / "files" / "t2" / "My Shot.jpg")
    pdf = tmp_path / "spec.pdf"
    pdf.write_text("spec", encoding="utf-8")

    clip_queue = iter([clip1, clip2])
    monkeypatch.setattr(
        clip_mod,
        "paste_clipboard_image_to_temp_png",
        lambda: PastedClipboardImage(path=next(clip_queue), width=1, height=1),
    )

    submitted: list[str] = []

    async def _submit(text: str) -> int:
        submitted.append(text)
        return 0

    editor_seen: list[str] = []

    def _fake_editor(initial: str) -> EditorOutcome:
        editor_seen.append(initial)
        updated = f"{initial} {build_local_attachment_token(pdf)}"
        return EditorOutcome(text=updated, cursor=len(updated), changed=True)

    session = _make_stream_session(tmp_path, submit_turn=_submit, editor_fn=_fake_editor)

    # 1. Clipboard paste -> compact token + Ctrl+Z undo works!
    await session.handle_event(KeyEvent("ctrl_v"))
    assert session.buffer == "[clipboard.png] "
    await session.handle_event(KeyEvent("ctrl_z"))
    assert session.buffer == ""
    await session.handle_event(KeyEvent("alt_z"))
    assert session.buffer == "[clipboard.png] "
    assert build_local_attachment_token(clip1) in session.expanded_buffer

    # 2. Second clipboard paste disambiguates to [clipboard-2.png].
    await session.handle_event(KeyEvent("ctrl_v"))
    assert session.buffer == "[clipboard.png] [clipboard-2.png] "

    # 3. Atomic Backspace removes whole token (after trailing space), Ctrl+Z restores it intact.
    await session.handle_event(KeyEvent("backspace"))  # removes trailing space
    assert session.buffer == "[clipboard.png] [clipboard-2.png]"
    await session.handle_event(KeyEvent("backspace"))  # atomically removes [clipboard-2.png]
    assert session.buffer == "[clipboard.png] "
    await session.handle_event(KeyEvent("ctrl_z"))
    assert session.buffer == "[clipboard.png] [clipboard-2.png]"
    assert build_local_attachment_token(clip2) in session.expanded_buffer

    # 4. Atomic Delete removes whole token when cursor sits at token start.
    session._cursor = 0
    await session.handle_event(KeyEvent("delete"))
    assert session.buffer == " [clipboard-2.png]"
    await session.handle_event(KeyEvent("ctrl_z"))
    assert session.buffer == "[clipboard.png] [clipboard-2.png]"

    # 5. F10 clears compact tokens and Ctrl+Z restores them with path bindings intact.
    session.set_buffer(
        f"check {build_local_attachment_token(herdr1)} {build_local_attachment_token(herdr2)}"
    )
    assert session.buffer == "check [My_Shot.jpg] [My_Shot-2.jpg]"
    await session.handle_event(KeyEvent("f10"))
    assert session.buffer == "check"
    await session.handle_event(KeyEvent("ctrl_z"))
    assert session.buffer == "check [My_Shot.jpg] [My_Shot-2.jpg]"
    assert build_local_attachment_token(herdr1) in session.expanded_buffer
    assert build_local_attachment_token(herdr2) in session.expanded_buffer

    # 6. External editor receives expanded ^file: tokens and re-compacts on return (any file type!).
    await session.handle_event(KeyEvent("ctrl_e"))
    assert len(editor_seen) == 1
    assert build_local_attachment_token(herdr1) in editor_seen[0]
    assert build_local_attachment_token(herdr2) in editor_seen[0]
    assert session.buffer == "check [My_Shot.jpg] [My_Shot-2.jpg] [spec.pdf]"

    # 7. Submit expands all aliases to canonical ^file: tokens and stores canonical history.
    await session.handle_event(KeyEvent("enter"))
    await asyncio.sleep(0.05)
    assert len(submitted) == 1
    assert build_local_attachment_token(herdr1) in submitted[0]
    assert build_local_attachment_token(herdr2) in submitted[0]
    assert build_local_attachment_token(pdf) in submitted[0]
    assert session.buffer == ""

    # 8. Up-arrow history recall re-compacts canonical history entry cleanly.
    await session.handle_event(KeyEvent("up"))
    assert session.buffer == "check [My_Shot.jpg] [My_Shot-2.jpg] [spec.pdf]"
    assert build_local_attachment_token(pdf) in session.expanded_buffer

    # 9. Pasting multiple Herdr image paths in one bracketed paste.
    session.set_buffer("")
    await session.handle_event(PasteEvent(f"{herdr1}\n{herdr2}"))
    assert session.buffer == "[My_Shot.jpg] [My_Shot-2.jpg] "
    composer_lines = "\n".join(ln for ln, _ in session._build_composer_lines())
    assert "2 files" in composer_lines


def test_sanitize_control_chars_backticks_and_file_uri_percent_encoding() -> None:
    aliases = DraftFileAliases()
    # Percent-encoded ESC/BEL/C1 control chars and Markdown delimiters must never survive.
    alias_ctrl = aliases.register_token("^file:/tmp/shot%1b%5d0%3bpwn%07%60~name.png")
    assert "\x1b" not in alias_ctrl
    assert "\x07" not in alias_ctrl
    assert "`" not in alias_ctrl
    assert "~" not in alias_ctrl
    assert alias_ctrl.startswith("[") and alias_ctrl.endswith("]")

    # file:// URIs with %23 (#) and %3F (?) must not double-unquote and truncate the filename.
    alias_uri = aliases.register_token("^file:file:///tmp/a%23b%3Fc.png")
    assert alias_uri == "[a#b?c.png]"


def test_uppercase_file_prefix_clears_cleanly_on_strip_tokens() -> None:
    aliases = DraftFileAliases()
    compacted = aliases.compact("review ^FILE:/tmp/report.pdf please")
    assert compacted == "review [report.pdf] please"
    stripped = aliases.strip_tokens(compacted)
    assert stripped == "review please"


def test_trailing_punctuation_preserves_attachment_without_breaking_markdown_links() -> None:
    from fast_agent.ui.prompt.resource_mentions import parse_mentions

    aliases = DraftFileAliases()
    tok1 = aliases.register_path(Path("/tmp/shot.jpg"))
    tok2 = aliases.register_path(Path("/tmp/other.png"))
    assert tok1 == "[shot.jpg]"
    assert tok2 == "[other.png]"

    # Sentence punctuation after a tile keeps the attachment and parses cleanly.
    draft = "Check [shot.jpg]. And [other.png], please!"
    expanded = aliases.expand(draft)
    parsed = parse_mentions(expanded)
    assert [m.resource_uri for m in parsed.mentions] == ["/tmp/shot.jpg", "/tmp/other.png"]

    # Markdown links [shot.jpg](https://example.com) must NOT expand.
    md = "See [shot.jpg](https://example.com) for docs"
    assert aliases.expand(md) == md


def test_tilde_and_multiline_fenced_code_blocks_skip_compaction_and_highlighting() -> None:
    aliases = DraftFileAliases()
    tok = aliases.register_path(Path("/tmp/shot.jpg"))
    assert tok == "[shot.jpg]"

    tilde_block = "~~~\n^file:/tmp/other.png\n[shot.jpg]\n~~~\nreal [shot.jpg]"
    assert aliases.compact(tilde_block) == tilde_block
    assert aliases.expand(tilde_block) == (
        "~~~\n^file:/tmp/other.png\n[shot.jpg]\n~~~\nreal ^file:/tmp/shot.jpg"
    )

    fenced = "```\n[shot.jpg]\n```\noutside [shot.jpg]"
    pill = format_draft_pill(fenced, no_color=True, file_aliases=aliases)
    assert pill is not None
    # Only the single outside tile should be counted, not the fenced one.
    assert "1 file" in pill.plain


def test_missing_file_tile_warns_even_when_cursor_touches_tile() -> None:
    aliases = DraftFileAliases()
    tok = aliases.register_path(Path("/tmp/gone.png"))
    missing = frozenset({"/tmp/gone.png"})

    tokens = scan_draft_tokens(
        tok,
        cursor_offset=len(tok),
        missing_refs=missing,
        file_aliases=aliases,
    )
    assert len(tokens) == 1
    assert tokens[0].kind == "missing_file_tile"


def test_history_search_sheet_compacts_detail_pane_while_returning_canonical() -> None:
    raw = "inspect ^file:/Users/me/Desktop/shot.png\nsecond line ^file:/tmp/report.pdf"
    sheet = HistorySearchSheet([raw])
    frame = sheet.frame(cols=100)

    assert frame.rows[0].label == "inspect [shot.png] ↵ second line [report.pdf]"
    assert frame.detail is not None
    detail_text = "\n".join(ln.plain for ln in frame.detail.lines)
    assert "[shot.png]" in detail_text
    assert "[report.pdf]" in detail_text
    assert "/Users/me/Desktop/shot.png" not in detail_text
    assert "/tmp/report.pdf" not in detail_text

    step = sheet.handle(KeyEvent("enter"))
    assert step is not None and step.done and step.result is not None
    assert step.result.text == raw


@pytest.mark.asyncio
async def test_stream_session_history_browse_does_not_leak_aliases_and_paste_compacts(
    tmp_path: Path,
) -> None:
    shot = tmp_path / "shot.jpg"
    shot.write_bytes(b"fake")
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF-1.4")

    session = _make_stream_session(
        tmp_path,
        initial_history=[f"older {build_local_attachment_token(shot)}"],
    )
    session._no_color = False

    # 1. User types literal [shot.jpg], browses Up into history, then Down back to their draft.
    session._buffer = "literal [shot.jpg]"
    session._cursor = len(session._buffer)
    await session.handle_event(KeyEvent("up"))
    assert session._buffer == "older [shot.jpg]"
    assert build_local_attachment_token(shot) in session.expanded_buffer

    await session.handle_event(KeyEvent("down"))
    assert session._buffer == "literal [shot.jpg]"
    # Restored literal draft must NOT silently expand to the historical file path!
    assert session.expanded_buffer == "literal [shot.jpg]"

    # 2. Pasting raw ^file:/abs/... compacts, and disambiguates if literal [shot.jpg] exists.
    await session._handle_paste_event(PasteEvent(f" {build_local_attachment_token(shot)}"))
    assert session._buffer == "literal [shot.jpg] [shot-2.jpg]"
    assert session.expanded_buffer == f"literal [shot.jpg] {build_local_attachment_token(shot)}"

    # 3. Pasting another raw ^file:/abs/report.pdf compacts cleanly.
    await session._handle_paste_event(PasteEvent(f" {build_local_attachment_token(report)}"))
    assert "[report.pdf]" in session._buffer
    assert build_local_attachment_token(report) in session.expanded_buffer

    # 4. Multiline fenced block inside scrollback composer does not highlight fenced tile.
    session._buffer = "```\n[report.pdf]\n```\nlive [report.pdf]"
    session._cursor = len(session._buffer)
    lines = session._build_composer_lines()
    # The fenced [report.pdf] line should not get reverse-video ANSI (7m) whereas the live line does.
    fenced_line = next(
        text for text, _chrome in lines if "[report.pdf]" in text and "live" not in text
    )
    live_line = next(text for text, _chrome in lines if "live" in text and "[report.pdf]" in text)
    assert "\x1b[7;" not in fenced_line and ";7m" not in fenced_line
    assert "\x1b[7;36m[report.pdf]" in live_line
