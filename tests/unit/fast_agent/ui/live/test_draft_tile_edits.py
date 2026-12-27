"""Editing behavior shared by the scrollback and fullscreen composers."""

import pytest

from fast_agent.ui.live.draft_tokens import DraftFileAliases, format_draft_pill, scan_draft_tokens

_FIRST = "^file:/one/same.txt"
_SECOND = "^file:/two/same.txt"
_TILE = "[same.txt]"


def test_replacing_identical_text_drops_only_the_edited_binding() -> None:
    aliases = DraftFileAliases()
    draft, _ = aliases.load(f"{_FIRST} {_FIRST}")
    snapshot = aliases.clone()
    assert draft == f"{_TILE} {_TILE}"

    # Even an edit that doesn't change the display can change what will be sent.
    draft, _ = aliases.replace(draft, 1, 5, "same")
    assert aliases.expand(draft) == f"{_TILE} {_FIRST}"
    assert aliases.atomic_edit_range(draft, 0, 1) is None

    draft, _ = aliases.replace(draft, len(_TILE) + 1, len(draft), _TILE, compact=True)
    assert aliases.expand(draft) == draft
    aliases.restore(snapshot)
    assert aliases.expand(draft) == f"{_FIRST} {_FIRST}"


def test_compaction_is_limited_to_the_inserted_range() -> None:
    aliases = DraftFileAliases()
    draft, caret = aliases.replace("", 0, 0, f"{_FIRST} ")
    draft, _ = aliases.replace(draft, caret, caret, _SECOND, compact=True)
    assert draft == f"{_FIRST} {_TILE}"
    assert aliases.expand(draft) == f"{_FIRST} {_SECOND}"


def test_same_display_different_path_can_be_undone() -> None:
    aliases = DraftFileAliases()
    draft, _ = aliases.load(_FIRST)
    snapshot = aliases.clone()
    version = aliases.version
    updated, caret = aliases.replace(draft, 0, len(draft), _SECOND, compact=True)
    assert (updated, caret) == (draft, len(draft))
    assert aliases.version != version
    assert aliases.expand(updated) == _SECOND
    aliases.restore(snapshot)
    assert aliases.expand(draft) == _FIRST


def test_insertion_avoids_active_and_literal_labels_and_maps_following_tiles() -> None:
    aliases = DraftFileAliases()
    draft, _ = aliases.load(f"[same-2.txt] old {_FIRST}")
    start = draft.index("old")
    draft, caret = aliases.replace(draft, start, start + 3, f"{_SECOND} {_FIRST}", compact=True)
    assert draft == "[same-2.txt] [same-3.txt] [same.txt] [same.txt]"
    assert draft[caret:] == " [same.txt]"
    assert aliases.expand(draft) == f"[same-2.txt] {_SECOND} {_FIRST} {_FIRST}"


def test_multiline_literal_does_not_steal_tile_highlight_or_deletion() -> None:
    aliases = DraftFileAliases()
    draft, _ = aliases.load(_FIRST)
    draft, caret = aliases.replace(draft, 0, 0, f"{_TILE}\n")
    assert aliases.expand(draft) == f"{_TILE}\n{_FIRST}"
    assert not scan_draft_tokens(_TILE, file_aliases=aliases)
    tokens = scan_draft_tokens(_TILE, file_aliases=aliases, line_offset=caret)
    assert [t.value for t in tokens] == ["/one/same.txt"]
    pill = format_draft_pill(draft, file_aliases=aliases)
    assert pill is not None and "1 file" in pill.plain
    assert aliases.atomic_edit_range(draft, caret, caret + 1) == (caret, len(draft))


@pytest.mark.parametrize(
    ("prefix", "suffix"), [("see:", ""), ("", "suffix"), ("```\n", "\n```"), ("` ", " `")]
)
def test_paste_only_compacts_complete_mentions_in_context(prefix: str, suffix: str) -> None:
    aliases = DraftFileAliases()
    draft, caret = aliases.replace(prefix + suffix, len(prefix), len(prefix), _FIRST, compact=True)
    assert (draft, caret) == (prefix + _FIRST + suffix, len(prefix + _FIRST))
    assert not aliases


def test_fenced_path_is_not_counted_or_checked_as_an_attachment() -> None:
    from fast_agent.ui.live.draft_tokens import resolve_missing_draft_file_refs

    text = "```\n^file:/example/missing.txt\n```"
    assert not resolve_missing_draft_file_refs(text)
    assert format_draft_pill(text) is None
