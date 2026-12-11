"""Phase 1A contract tests: PathIndex, fuzzy #/^file:/@ completion, sticky helpers & FindFileSheet."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from rich.cells import cell_len

from fast_agent.ui.live.find_file_sheet import FindFileResult, FindFileSheet
from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, SheetStep, TextEvent, layout_frame
from fast_agent.ui.prompt.completion_adapter import (
    CompletionAdapter,
    CompletionQuery,
    completion_frame,
)
from fast_agent.ui.prompt.path_index import PathIndex, elide_path_segments
from fast_agent.ui.sheet_hints import format_hints_plain

if TYPE_CHECKING:
    from pathlib import Path


def _make_sample_workspace(tmp_path: Path, *, init_git: bool = False) -> Path:
    files = {
        ".gitignore": "*.log\nbuild/\nsecret.env\n",
        "README.md": "# Demo Workspace\n\nOverview of project.\n",
        "src/fast_agent/ui/live/sheet_host.py": (
            '"""Sheet host module."""\n'
            "from __future__ import annotations\n\n"
            "def layout_frame(cols: int) -> int:\n"
            "    return cols\n" + "".join(f"# line {i}\n" for i in range(6, 45))
        ),
        "src/fast_agent/ui/live/stream_session.py": "class StreamSession:\n    pass\n",
        "src/fast_agent/ui/live/sheets.py": "class BaseSheet:\n    pass\n",
        "src/fast_agent/ui/prompt/completion_adapter.py": "class CompletionAdapter:\n    pass\n",
        "docs/design notes.md": "# Design Notes\n\nSpaces in filename.\n",
        "assets/logo.bin": None,
        "debug.log": "ignored log\n",
        "secret.env": "SECRET=1\n",
        "build/out.txt": "ignored build output\n",
        "node_modules/pkg/index.js": "module.exports = {};\n",
    }
    for rel, body in files.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if body is None:
            target.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRbinary")
        else:
            target.write_text(body, encoding="utf-8")

    if init_git:
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True
        )
        subprocess.run(["git", "config", "user.name", "Test User"], cwd=tmp_path, check=True)
        subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=tmp_path, check=True)
        mod = tmp_path / "src/fast_agent/ui/live/sheet_host.py"
        mod.write_text(mod.read_text(encoding="utf-8") + "# modified\n", encoding="utf-8")

    return tmp_path


@pytest.mark.asyncio
async def test_path_index_fuzzy_segments_gitignore_recency_and_elision(tmp_path: Path) -> None:
    ws = _make_sample_workspace(tmp_path, init_git=True)
    index = PathIndex(ws)
    assert not index.loaded

    await index.refresh_async()
    assert index.loaded
    assert index.is_git

    # .gitignore and default skipped directories are excluded
    all_paths = {m.entry.rel_path for m in index.search("", limit=100, include_dirs=True)}
    assert "debug.log" not in all_paths
    assert "secret.env" not in all_paths
    assert "build/out.txt" not in all_paths
    assert "src/fast_agent/ui/live/sheet_host.py" in all_paths

    # Ordered path-segment fuzzy match: "ui/l/sh" finds sheet_host.py first with valid spans
    hits = index.search("ui/l/sh", limit=10, include_dirs=False)
    assert hits
    assert hits[0].entry.rel_path == "src/fast_agent/ui/live/sheet_host.py"
    assert hits[0].entry.git_status == "M"
    assert hits[0].spans
    matched_chars = "".join(hits[0].entry.rel_path[s:e].lower() for s, e in hits[0].spans)
    assert "ui" in matched_chars and "sh" in matched_chars

    # Empty query ranking: touched_by_agent -> git M/A -> recently mentioned -> top-level
    index.record_agent_touched("src/fast_agent/ui/live/stream_session.py")
    index.record_mentioned("docs/design notes.md")
    recents = index.search("", limit=10, include_dirs=False)
    rel_order = [m.entry.rel_path for m in recents]
    assert rel_order[0] == "src/fast_agent/ui/live/stream_session.py"
    assert recents[0].touched_by_agent is True
    assert rel_order.index("src/fast_agent/ui/live/sheet_host.py") < rel_order.index(
        "docs/design notes.md"
    )
    assert rel_order.index("docs/design notes.md") < rel_order.index("README.md")

    # Narrow-terminal left-segment elision preserves basename
    long_path = "src/fast_agent/ui/live/sheet_host.py"
    assert elide_path_segments(long_path, 80) == long_path
    elided = elide_path_segments(long_path, 26)
    assert cell_len(elided) <= 26
    assert elided.startswith("…/")
    assert elided.endswith("sheet_host.py")
    tiny = elide_path_segments(long_path, 10)
    assert cell_len(tiny) <= 10
    assert tiny.startswith("…/")
    assert tiny.endswith(".py")

    # Even at narrow budgets, nested paths NEVER drop leading "…/" and preserve extension
    nested_comp = "src/fast_agent/ui/live/composer_sheets.py"
    elided_18 = elide_path_segments(nested_comp, 18)
    assert cell_len(elided_18) <= 18
    assert elided_18.startswith("…/")
    assert elided_18.endswith(".py")
    assert "…" in elided_18[2:]


def test_path_index_scandir_fallback_respects_gitignore(tmp_path: Path) -> None:
    ws = _make_sample_workspace(tmp_path, init_git=False)
    index = PathIndex(ws)
    index.refresh_sync()
    assert not index.is_git

    paths = {m.entry.rel_path for m in index.search("", limit=100, include_dirs=True)}
    assert "src/fast_agent/ui/live/sheet_host.py" in paths
    assert "debug.log" not in paths
    assert "secret.env" not in paths
    assert "build/out.txt" not in paths
    assert "node_modules/pkg/index.js" not in paths


@pytest.mark.asyncio
async def test_completion_adapter_fuzzy_hash_file_mention_at_whisper_and_helpers(
    tmp_path: Path,
) -> None:
    ws = _make_sample_workspace(tmp_path, init_git=True)
    adapter = CompletionAdapter(agents=["alpha", "beta"], cwd=ws)

    # First #query triggers async warmup before index is loaded
    assert adapter.needs_async_warmup("compare #ui/l/sh") is True
    warmed_cands, _ = await adapter.refresh(CompletionQuery(text_before_cursor="compare #ui/l/sh"))
    assert warmed_cands
    assert warmed_cands[0].text == "#src/fast_agent/ui/live/sheet_host.py "
    assert warmed_cands[0].state_glyph == "M"
    # No duplicated "modified" word or "file" placeholder when state_glyph already shows M
    assert warmed_cands[0].meta == ""

    # Bare `#` mid-line returns recent & relevant files with agent-touched boosted
    adapter.record_agent_touched("src/fast_agent/ui/live/stream_session.py")
    bare_cands, _ = adapter.query(CompletionQuery(text_before_cursor="compare #"))
    assert bare_cands
    assert bare_cands[0].rel_path == "src/fast_agent/ui/live/stream_session.py"
    assert bare_cands[0].state_glyph == "●"

    # Col-0 `#al` still matches agent `alpha`, whereas col-0 `#ui/l/sh` falls back to fuzzy files
    col0_agent, _ = adapter.query(CompletionQuery(text_before_cursor="#al"))
    assert any("alpha" in c.text for c in col0_agent)

    col0_file, _ = adapter.query(CompletionQuery(text_before_cursor="#ui/l/sh"))
    assert col0_file
    assert col0_file[0].rel_path == "src/fast_agent/ui/live/sheet_host.py"

    # Directory candidates keep trailing `/` with no trailing space for sticky drilling
    dir_cands, _ = adapter.query(CompletionQuery(text_before_cursor="open #ui/live"))
    dir_hits = [c for c in dir_cands if CompletionAdapter.is_directory_candidate(c)]
    assert dir_hits
    assert dir_hits[0].text.endswith("/") and not dir_hits[0].text.endswith(" ")

    # `^file:` empty returns recent & relevant; fuzzy query encodes spaces properly
    attach_recents, _ = adapter.query(CompletionQuery(text_before_cursor="see ^file:"))
    assert attach_recents
    assert attach_recents[0].text.startswith("^file:")
    assert attach_recents[0].rel_path == "src/fast_agent/ui/live/stream_session.py"

    attach_space, _ = adapter.query(CompletionQuery(text_before_cursor="see ^file:design"))
    assert attach_space
    assert attach_space[0].rel_path == "docs/design notes.md"
    assert attach_space[0].text == "^file:docs/design%20notes.md "

    # `@` non-agent path whisper + Tab conversion to `#path`
    at_cands, at_ghost = adapter.query(
        CompletionQuery(text_before_cursor="ask @ui/l/sh", requested=False)
    )
    assert at_cands == []
    assert at_ghost == 'no agent "ui/l/sh" · tab → #files'

    at_tab_cands, at_tab_ghost = adapter.query(
        CompletionQuery(text_before_cursor="ask @ui/l/sh", requested=True)
    )
    assert at_tab_ghost == 'no agent "ui/l/sh" · tab → #files'
    assert at_tab_cands
    assert at_tab_cands[0].text == "#src/fast_agent/ui/live/sheet_host.py "
    buf_after_at, _ = CompletionAdapter.apply_candidate("ask @ui/l/sh", 12, at_tab_cands, 0)
    assert buf_after_at == "ask #src/fast_agent/ui/live/sheet_host.py "

    # `@zzz` (neither path-like nor basename/stem prefix) must NOT convert to a random file on Tab
    at_rand_cands, _ = adapter.query(CompletionQuery(text_before_cursor="ask @st", requested=True))
    # `st` matches `stream_session.py` basename prefix -> allowed
    assert any(c.rel_path == "src/fast_agent/ui/live/stream_session.py" for c in at_rand_cands)
    at_subseq_cands, _ = adapter.query(
        CompletionQuery(text_before_cursor="ask @zzz", requested=True)
    )
    assert at_subseq_cands == []
    # Subsequence-only non-prefix token (e.g. `sho` in `sheet_host.py`) must NOT convert on Tab
    at_subseq2, _ = adapter.query(CompletionQuery(text_before_cursor="ask @sho", requested=True))
    assert at_subseq2 == []

    # Ctrl+A upgrade converts file candidate at cursor to `^file:... `, ignores directories,
    # and returns None when cursor moved away (e.g. Home -> cursor=0)
    upgrade = CompletionAdapter.resolve_attach_upgrade(
        "compare #ui/l/sh",
        len("compare #ui/l/sh"),
        warmed_cands,
        0,
    )
    assert upgrade is not None
    start, end, rep = upgrade
    assert "compare #ui/l/sh"[:start] + rep == "compare ^file:src/fast_agent/ui/live/sheet_host.py "
    assert end == len("compare #ui/l/sh")
    assert CompletionAdapter.resolve_attach_upgrade("compare #ui/l/sh", 0, warmed_cands, 0) is None
    assert CompletionAdapter.resolve_attach_upgrade("open #ui/live", 13, dir_hits, 0) is None
    assert CompletionAdapter.is_directory_upgrade_target("open #ui/live", 13, dir_hits, 0) is True
    assert CompletionAdapter.is_directory_upgrade_target("open #ui/live", 0, dir_hits, 0) is False

    # pop_path_segment_backward pops one segment at a time and ignores non-paths
    b1, c1, ok1 = CompletionAdapter.pop_path_segment_backward("cat src/fast_agent/ui/", 22)
    assert ok1 is True and b1 == "cat src/fast_agent/" and c1 == len(b1)

    b2, c2, ok2 = CompletionAdapter.pop_path_segment_backward("check #src/fast_agent/ui/li", 27)
    assert ok2 is True and b2 == "check #src/fast_agent/ui/" and c2 == len(b2)

    b3, c3, ok3 = CompletionAdapter.pop_path_segment_backward("hello world", 11)
    assert ok3 is False and b3 == "hello world" and c3 == 11

    # Responsive completion_frame: wide vs 72-col elision and contextual hints
    wide_frame = completion_frame(warmed_cands[:3], 0, cols=120)
    assert "ctrl+a attach ^file:" in format_hints_plain(wide_frame.hints)
    assert wide_frame.rows[0].state_glyph == "M"
    assert wide_frame.rows[0].label == "#src/fast_agent/ui/live/sheet_host.py"

    narrow_frame = completion_frame(warmed_cands[:3], 0, cols=72)
    assert narrow_frame.rows[0].label.endswith("sheet_host.py")
    assert cell_len(narrow_frame.rows[0].label) <= 66

    # Honest hints when sel < 0: never advertise Enter insert/attach
    unselected_frame = completion_frame(warmed_cands[:3], None, cols=120)
    unselected_hints = format_hints_plain(unselected_frame.hints)
    assert "enter insert" not in unselected_hints
    assert "enter attach" not in unselected_hints
    assert "tab accept" in unselected_hints

    # Context label dropped at <56 cols
    tight_frame = completion_frame(warmed_cands[:3], 0, cols=50, context_label="ctx")
    assert not format_hints_plain(tight_frame.hints).startswith("ctx ·")


def test_find_file_sheet_filter_preview_scroll_actions_and_layout(tmp_path: Path) -> None:
    ws = _make_sample_workspace(tmp_path, init_git=True)
    index = PathIndex(ws)
    index.refresh_sync()

    sheet = FindFileSheet(index)
    initial = sheet.frame()
    assert initial.tall is True
    assert initial.detail is not None
    assert initial.rows

    # Live typing filters to sheet_host.py with syntax-highlighted Python preview
    # Every mutating handle() call MUST return SheetStep() (not None) so SheetHost repaints!
    for ch in "ui/l/sh":
        step = sheet.handle(TextEvent(ch))
        assert isinstance(step, SheetStep) and not step.done
    filtered = sheet.frame()
    assert filtered.rows[0].key == "src/fast_agent/ui/live/sheet_host.py"
    assert filtered.detail is not None
    assert filtered.detail.title == "src/fast_agent/ui/live/sheet_host.py"
    assert len(filtered.detail.lines) >= 20
    assert any(len(line.spans) > 1 for line in filtered.detail.lines)
    assert "esc close" in format_hints_plain(initial.hints)
    filtered_hints = format_hints_plain(filtered.hints)
    assert "? hide preview" in filtered_hints
    assert "esc clear" in filtered_hints
    assert "ctrl+c" not in filtered_hints
    assert "matches ·" in filtered.summary

    # Alt+Down / Alt+Up (and Shift+Down / Shift+Up) scroll detail preview by 3 lines and return SheetStep()
    step_ad = sheet.handle(KeyEvent("alt_down"))
    assert isinstance(step_ad, SheetStep) and not step_ad.done
    assert isinstance(sheet.handle(KeyEvent("alt_down")), SheetStep)
    scrolled_down = sheet.frame().detail
    assert scrolled_down is not None
    assert scrolled_down.scroll == 6
    assert isinstance(sheet.handle(KeyEvent("alt_up")), SheetStep)
    scrolled_up = sheet.frame().detail
    assert scrolled_up is not None
    assert scrolled_up.scroll == 3

    # Render cleanly via layout_frame at both 120 cols and 72 cols
    rendered_120 = layout_frame(sheet.frame(), cols=120, max_rows=20, no_color=True)
    assert rendered_120
    assert all(cell_len(line.plain) <= 120 for line, _ in rendered_120)
    assert any("sheet_host.py" in line.plain for line, _ in rendered_120)

    rendered_72 = layout_frame(sheet.frame(cols=72), cols=72, max_rows=16, no_color=True)
    assert rendered_72
    assert all(cell_len(line.plain) <= 72 for line, _ in rendered_72)

    # `F1` toggles detail pane visibility mid-filter and returns SheetStep()
    step_toggle = sheet.handle(KeyEvent("f1"))
    assert isinstance(step_toggle, SheetStep) and not step_toggle.done
    hidden_frame = sheet.frame()
    assert hidden_frame.detail is None
    assert "? show preview" in format_hints_plain(hidden_frame.hints)
    assert isinstance(sheet.handle(KeyEvent("f1")), SheetStep)
    assert sheet.frame().detail is not None

    # Enter returns `#path ` reference
    step_enter = sheet.handle(KeyEvent("enter"))
    assert step_enter is not None and step_enter.done is True
    assert step_enter.result == FindFileResult(
        action="reference",
        path="src/fast_agent/ui/live/sheet_host.py",
        token="#src/fast_agent/ui/live/sheet_host.py ",
    )

    # Ctrl+A returns `^file:<encoded> ` attachment (testing space encoding!)
    sheet2 = FindFileSheet(index, seed="design")
    step_attach = sheet2.handle(KeyEvent("ctrl_a"))
    assert step_attach is not None and step_attach.done is True
    assert step_attach.result == FindFileResult(
        action="attach",
        path="docs/design notes.md",
        token="^file:docs/design%20notes.md ",
    )

    # Binary file preview produces a calm 1-line summary without crashing
    sheet_bin = FindFileSheet(index, seed="logo.bin")
    bin_frame = sheet_bin.frame()
    assert bin_frame.detail is not None
    assert len(bin_frame.detail.lines) == 1
    assert "Binary" in bin_frame.detail.lines[0].plain

    # Esc clears non-empty query first (returning SheetStep()), then closes with None
    step_clear = sheet_bin.handle(KeyEvent("escape"))
    assert isinstance(step_clear, SheetStep) and not step_clear.done
    assert sheet_bin.query == ""
    step_cancel = sheet_bin.handle(KeyEvent("escape"))
    assert step_cancel is not None and step_cancel.done is True and step_cancel.result is None


@pytest.mark.asyncio
async def test_path_index_unicode_casefold_nonblocking_and_single_flight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "ßx.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "İ_test.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "straße").mkdir()
    (tmp_path / "straße" / "über.py").write_text("z = 3\n", encoding="utf-8")

    index = PathIndex(tmp_path)
    # Cold search MUST return [] immediately without calling refresh_sync()
    called_sync = False
    orig_refresh = index.refresh_sync

    def spy_refresh() -> None:
        nonlocal called_sync
        called_sync = True
        orig_refresh()

    monkeypatch.setattr(index, "refresh_sync", spy_refresh)
    assert index.search("x") == []
    assert called_sync is False

    # Single-flight refresh_async coalesces concurrent callers
    call_count = 0

    def slow_refresh() -> None:
        nonlocal call_count
        call_count += 1
        orig_refresh()

    monkeypatch.setattr(index, "refresh_sync", slow_refresh)
    await asyncio.gather(index.refresh_async(), index.refresh_async(), index.refresh_async())
    assert call_count == 1
    assert index.loaded is True
    assert index.dirty is False

    # invalidate() sets dirty=True
    index.invalidate()
    assert index.dirty is True
    await index.refresh_async()
    assert index.dirty is False

    # Unicode casefold expansion ("ß" -> "ss", "İ" -> "i\u0307") must never crash and spans stay in bounds
    hits_x = index.search("x")
    assert any(m.entry.rel_path == "ßx.py" for m in hits_x)
    for m in hits_x:
        for s, e in m.spans:
            assert 0 <= s < e <= len(m.entry.rel_path)

    hits_ss = index.search("ssx")
    assert any(m.entry.rel_path == "ßx.py" for m in hits_ss)
    for m in hits_ss:
        for s, e in m.spans:
            assert 0 <= s < e <= len(m.entry.rel_path)

    hits_i = index.search("test")
    assert any(m.entry.rel_path == "İ_test.py" for m in hits_i)
    for m in hits_i:
        for s, e in m.spans:
            assert 0 <= s < e <= len(m.entry.rel_path)


def test_sticky_dir_drilling_and_double_hash_agent_preservation(tmp_path: Path) -> None:
    ws = _make_sample_workspace(tmp_path, init_git=False)
    index = PathIndex(ws)
    index.refresh_sync()
    adapter = CompletionAdapter(
        agents=["alpha", "beta"],
        cwd=ws,
        path_index=index,
    )

    # `#src/` + Tab lists direct children (`#src/fast_agent/`) and NEVER `#src/` itself
    cands_src, _ = adapter.query(CompletionQuery(text_before_cursor="see #src/", requested=True))
    assert cands_src
    assert all(c.text != "#src/" for c in cands_src)
    assert cands_src[0].text == "#src/fast_agent/"
    buf1, _ = CompletionAdapter.apply_candidate("see #src/", 9, cands_src, None)
    assert buf1 == "see #src/fast_agent/"

    # `^file:src/` also lists direct children and never repeats itself
    cands_attach, _ = adapter.query(
        CompletionQuery(text_before_cursor="see ^file:src/", requested=True)
    )
    assert cands_attach
    assert all(c.text != "^file:src/" for c in cands_attach)
    assert cands_attach[0].text == "^file:src/fast_agent/"

    # Col-0 `##alpha` quiet-delegation is NOT hijacked by `#file` fuzzy search
    cands_hh, _ = adapter.query(CompletionQuery(text_before_cursor="##al", requested=True))
    assert all(c.kind != "file" for c in cands_hh)

    # CompletionAdapter.query() must never call path_index.stat_size() synchronously
    def forbidden_stat(rel_path: str) -> int | None:
        _ = rel_path
        raise AssertionError("stat_size must not be called on UI thread")

    index.stat_size = forbidden_stat
    no_stat_cands, _ = adapter.query(CompletionQuery(text_before_cursor="see #sheet"))
    assert no_stat_cands
    assert all(c.meta != "file" for c in no_stat_cands)


@pytest.mark.skipif(sys.platform == "win32", reason="mkfifo is POSIX-only")
def test_find_file_sheet_fifo_safe_and_refresh_results(tmp_path: Path) -> None:
    (tmp_path / "alpha.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "beta.py").write_text("print('bye')\n", encoding="utf-8")
    fifo_path = tmp_path / "pipe.fifo"
    os.mkfifo(fifo_path)

    # scandir skips FIFOs
    index = PathIndex(tmp_path)
    index.refresh_sync()
    all_paths = {m.entry.rel_path for m in index.search("", limit=50)}
    assert "pipe.fifo" not in all_paths

    # Even if a FIFO is previewed directly, _build_file_preview must NOT hang
    from fast_agent.ui.live.find_file_sheet import _build_file_preview

    lines, _ = _build_file_preview(tmp_path, "pipe.fifo", no_color=True)
    assert len(lines) == 1
    assert "special file" in lines[0].plain

    # Multi-byte UTF-8 split at 32KB preview cap decodes cleanly without false binary classification
    big_utf8 = tmp_path / "big_utf8.txt"
    big_utf8.write_bytes(("a" * 32_767).encode("utf-8") + "é".encode("utf-8") + b"\nmore\n")
    utf8_lines, _ = _build_file_preview(tmp_path, "big_utf8.txt", no_color=True)
    assert utf8_lines
    assert "Binary" not in utf8_lines[0].plain

    # refresh_results preserves selected path across async index refresh
    sheet = FindFileSheet(index)
    sheet.handle(KeyEvent("down"))
    before_key = sheet.frame().rows[sheet.frame().cursor].key
    (tmp_path / "gamma.py").write_text("print('new')\n", encoding="utf-8")
    index.refresh_sync()
    sheet.refresh_results()
    after_frame = sheet.frame()
    assert after_frame.rows[after_frame.cursor].key == before_key

    # PasteEvent returns SheetStep()
    paste_step = sheet.handle(PasteEvent("alpha"))
    assert isinstance(paste_step, SheetStep) and not paste_step.done
