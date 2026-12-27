"""Tests for compact inline file attachment tokens."""

from __future__ import annotations

import base64
from pathlib import Path

from fast_agent.ui.live.draft_tokens import DraftFileAliases, compact_file_tokens_for_display
from fast_agent.ui.prompt.attachment_tokens import build_local_attachment_token

_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _write_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_PNG_1X1)
    return path


def test_draft_file_aliases_formatting_collisions_and_boundaries(tmp_path: Path) -> None:
    aliases = DraftFileAliases()

    # Clipboard temp PNGs collapse to [clipboard.png], [clipboard-2.png].
    c1 = _write_png(tmp_path / "fast-agent-clipboard-11111111.png")
    c2 = _write_png(tmp_path / "fast-agent-clipboard-22222222.png")
    a_c1 = aliases.register_path(c1)
    a_c2 = aliases.register_path(c2)
    assert a_c1 == "[clipboard.png]"
    assert a_c2 == "[clipboard-2.png]"
    # Re-registering same canonical path reuses its alias.
    assert aliases.register_path(c1) == "[clipboard.png]"

    # Spaces become underscores, and same-filename paths disambiguate cleanly.
    p1 = _write_png(tmp_path / "a" / "Screenshot 2026 04.jpg")
    p2 = _write_png(tmp_path / "b" / "Screenshot 2026 04.jpg")
    a_p1 = aliases.register_path(p1)
    a_p2 = aliases.register_path(p2)
    assert a_p1 == "[Screenshot_2026_04.jpg]"
    assert a_p2 == "[Screenshot_2026_04-2.jpg]"

    # Long filenames truncate while keeping their extension.
    long_pdf = tmp_path / ("very_long_quarterly_architecture_report_name_2026_final.pdf")
    long_pdf.write_text("pdf", encoding="utf-8")
    a_long = aliases.register_path(long_pdf)
    assert a_long.startswith("[") and a_long.endswith(".pdf]")
    assert len(a_long) <= 34

    # Relative ^file:... paths stay untouched; absolute ^file:... paths compact.
    rel_and_abs = (
        f"compare ^file:src/app.py with {build_local_attachment_token(p1)} "
        f"and `{build_local_attachment_token(p2)}`"
    )
    compacted = aliases.compact(rel_and_abs)
    assert "^file:src/app.py" in compacted
    assert "[Screenshot_2026_04.jpg]" in compacted
    # Code spans stay untouched.
    assert f"`{build_local_attachment_token(p2)}`" in compacted

    # Expansion restores canonical tokens and ignores unregistered literals or code spans.
    draft = f"see {a_c1} and `{a_c1}` and [unregistered.png] and {a_p2}"
    expanded = aliases.expand(draft)
    assert expanded == (
        f"see {build_local_attachment_token(c1)} and `{a_c1}` "
        f"and [unregistered.png] and {build_local_attachment_token(p2)}"
    )

    # Atomic deletion spans cover the entire token.
    sample = f"hi {a_c1} there"
    tok_start = sample.index(a_c1)
    tok_end = tok_start + len(a_c1)
    assert aliases.atomic_delete_span(sample, tok_end, "backward") == (tok_start, tok_end)
    assert aliases.atomic_delete_span(sample, tok_start + 3, "backward") == (tok_start, tok_end)
    assert aliases.atomic_delete_span(sample, tok_start, "forward") == (tok_start, tok_end)
    assert aliases.atomic_delete_span(sample, tok_start, "backward") is None
    assert aliases.atomic_delete_span(sample, tok_end, "forward") is None

    # Cursor mapping round-trips across expand_text and compact_text.
    text = f"before {a_c1} after"
    for pos in (0, 7, 10, 7 + len(a_c1), len(text)):
        exp, exp_cur = aliases.expand_text(text, cursor=pos)
        assert exp_cur is not None
        comp, comp_cur = aliases.compact_text(exp, cursor=exp_cur)
        assert comp == text
        if pos <= 7:
            assert comp_cur == pos
        elif pos < 7 + len(a_c1):
            assert comp_cur == 7 + len(a_c1)
        else:
            assert comp_cur == pos

    assert compact_file_tokens_for_display(build_local_attachment_token(c1)) == "[clipboard.png]"


def test_sanitize_control_chars_backticks_and_file_uri_percent_encoding() -> None:
    aliases = DraftFileAliases()
    alias_ctrl = aliases.register_token("^file:/tmp/shot%1b%5d0%3bpwn%07%60~name.png")
    assert "\x1b" not in alias_ctrl
    assert "\x07" not in alias_ctrl
    assert "`" not in alias_ctrl
    assert "~" not in alias_ctrl
    assert alias_ctrl.startswith("[") and alias_ctrl.endswith("]")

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

    draft = "Check [shot.jpg]. And [other.png], please!"
    expanded = aliases.expand(draft)
    parsed = parse_mentions(expanded)
    assert [m.resource_uri for m in parsed.mentions] == ["/tmp/shot.jpg", "/tmp/other.png"]

    md = "See [shot.jpg](https://example.com) for docs"
    assert aliases.expand(md) == md
