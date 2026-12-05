"""Tests for message_styles bottom metadata formatting with highlight jump."""

import pytest

from fast_agent.ui.message_styles import (
    A3MessageStyle,
    _format_bottom_metadata_compact,
    _render_items_normal,
    _render_items_with_jump,
    _shorten_items,
)


class TestFormatBottomMetadataCompact:
    """Tests for the compact (' • ' separator) formatter."""

    @pytest.mark.parametrize(
        ("items", "highlights", "max_width", "expected_plain", "must_contain", "must_omit"),
        [
            pytest.param(
                ["aaa", "bbb", "ccc"],
                [],
                50,
                "aaa • bbb • ccc",
                (),
                (),
                id="all-items-fit-no-highlight",
            ),
            pytest.param(
                ["aaa", "bbb", "ccc"],
                [1],
                50,
                "aaa • bbb • ccc",
                (),
                (),
                id="all-items-fit-with-highlight",
            ),
            pytest.param(
                ["aaa", "bbb", "ccc"],
                [],
                10,
                None,
                ("…",),
                ("ccc",),
                id="truncation-no-highlight",
            ),
            pytest.param(
                ["aaa", "bbb", "ccc"],
                [0],
                10,
                None,
                ("aaa",),
                (),
                id="truncation-highlight-visible",
            ),
            pytest.param(
                ["aaa", "bbb", "ccc", "ddd", "eee"],
                [4],
                20,
                None,
                ("▶", "eee"),
                (),
                id="truncation-highlight-not-visible-shows-jump",
            ),
            pytest.param(
                ["item1", "item2", "item3", "item4", "item5", "highlighted"],
                [5],
                30,
                None,
                ("▶", "highlighted"),
                (),
                id="highlight-at-end-of-long-list",
            ),
            pytest.param(
                ["a", "🐍🐍", "bb", "cc"],
                [2],
                11,
                None,
                ("▶", "bb"),
                (),
                id="wide-chars-force-jump",
            ),
        ],
    )
    def test_compact_metadata_formatting(
        self,
        items: list[str],
        highlights: list[int],
        max_width: int,
        expected_plain: str | None,
        must_contain: tuple[str, ...],
        must_omit: tuple[str, ...],
    ) -> None:
        result = _format_bottom_metadata_compact(items, highlights, "bold", max_width=max_width)
        if expected_plain is not None:
            assert result.plain == expected_plain
        for text in must_contain:
            assert text in result.plain
        for text in must_omit:
            assert text not in result.plain

    def test_all_items_fit_with_multiple_highlights(self) -> None:
        result = _format_bottom_metadata_compact(
            ["bash", "skill", "card_tools"], [0, 2], "bold", max_width=50
        )
        assert [(span.start, span.end, span.style) for span in result.spans] == [
            (0, 4, "bold"),
            (4, 7, "dim"),
            (7, 12, "white dim"),
            (12, 15, "dim"),
            (15, 25, "bold"),
        ]


@pytest.mark.parametrize(
    ("budget", "expected"),
    [
        pytest.param(0, ["", ""], id="zero-length-budget"),
        pytest.param(1, ["…", ""], id="single-char-budget"),
    ],
)
def test_shorten_items(budget: int, expected: list[str]) -> None:
    assert _shorten_items(["alpha", ""], budget) == expected


@pytest.mark.parametrize(
    ("items", "max_width", "expected"),
    [
        pytest.param([], 50, "", id="empty-list"),
        pytest.param(["single"], 50, "single", id="single-item"),
        pytest.param(["toolong"], 3, "…", id="nothing-fits-ellipsis"),
    ],
)
def test_render_items_normal(items: list[str], max_width: int, expected: str) -> None:
    result = _render_items_normal(items, [], "bold", "dim", " • ", max_width=max_width)
    assert result.plain == expected


@pytest.mark.parametrize(
    ("items", "highlight_index", "max_width", "must_contain", "must_omit"),
    [
        pytest.param(
            ["a", "b", "c", "d", "highlighted"],
            4,
            30,
            (" ▶ ", "highlighted"),
            (),
            id="jump-to-highlighted",
        ),
        pytest.param(
            ["a", "b", "c", "highlighted"],
            3,
            16,
            ("highlighted",),
            (),
            id="no-space-for-prefix",
        ),
        pytest.param(
            ["a", "b", "c", "d", "e", "highlighted"],
            5,
            30,
            ("▶", "highlighted", "a"),
            (),
            id="preserves-prefix-items",
        ),
        pytest.param(
            ["highlighted", "b", "c"],
            0,
            20,
            ("highlighted",),
            ("▶",),
            id="skips-indicator-for-first-item",
        ),
    ],
)
def test_render_items_with_jump(
    items: list[str],
    highlight_index: int,
    max_width: int,
    must_contain: tuple[str, ...],
    must_omit: tuple[str, ...],
) -> None:
    result = _render_items_with_jump(
        items, [highlight_index], highlight_index, "bold", "dim", " • ", max_width=max_width
    )
    for text in must_contain:
        assert text in result.plain
    for text in must_omit:
        assert text not in result.plain


class TestA3MessageStyle:
    """Tests for A3MessageStyle."""

    @pytest.mark.parametrize(
        ("right_info", "must_contain", "expected_suffix"),
        [
            pytest.param("", "─", None, id="without-right-info"),
            pytest.param("[dim]turn 3 (12)[/dim]", " ─", " turn 3 (12)", id="with-right-info"),
        ],
    )
    def test_header_line_rule_fill(
        self, right_info: str, must_contain: str, expected_suffix: str | None
    ) -> None:
        result = A3MessageStyle().header_line(
            "[blue]▎[/blue][dim blue]▶[/dim blue] [blue]dev[/blue]",
            right_info,
            80,
            rule_fill=True,
        )
        assert result.plain.startswith("▎▶ dev ")
        assert must_contain in result.plain
        if expected_suffix is not None:
            assert result.plain.endswith(expected_suffix)
        assert result.cell_len == 36

    def test_bottom_metadata_with_jump(self) -> None:
        result = A3MessageStyle().bottom_metadata_line(
            items=["tool1", "tool2", "tool3", "tool4", "highlighted"],
            highlight_indexes=[4],
            highlight_color="bold",
            max_item_length=None,
            width=40,
        )
        assert result is not None
        assert result.plain.startswith("▎ ")
        assert "highlighted" in result.plain
        assert "▎•" not in result.plain

    def test_shell_exit_line_with_detail(self) -> None:
        result = A3MessageStyle().shell_exit_line(
            exit_code=0,
            detail="(no output) id: call_…123456",
        )
        assert result.plain == "▎· exit code 0 · (no output) id: call_…123456"
        assert "▎•" not in result.plain

    @pytest.mark.parametrize(
        ("exit_code", "expected_plain", "expected_style"),
        [
            pytest.param(0, "▎· exit code 0", "white dim", id="success"),
            pytest.param(1, "▎·  exit code 1 ", "red reverse dim", id="warning"),
            pytest.param(2, "▎·  exit code 2 ", "red reverse bold", id="error"),
        ],
    )
    def test_shell_exit_line_styles(
        self, exit_code: int, expected_plain: str, expected_style: str
    ) -> None:
        result = A3MessageStyle().shell_exit_line(exit_code=exit_code)
        assert result.plain == expected_plain
        assert result.spans[0].style == "dim"
        assert result.spans[1].style == expected_style

    @pytest.mark.parametrize(
        ("viewport_width", "expected_width"),
        [
            pytest.param(40, 40, id="narrow-fits-viewport"),
            pytest.param(120, 60, id="wide-caps-at-60"),
        ],
    )
    def test_stream_reprint_banner_width(self, viewport_width: int, expected_width: int) -> None:
        lines = A3MessageStyle().stream_reprint_banner(viewport_width)
        assert len(lines) == 3
        assert all(line.cell_len == expected_width for line in lines)
        assert lines[0].plain == "━" * expected_width
        assert "FINAL RESPONSE" in lines[1].plain
        assert lines[2].plain == "━" * expected_width

    def test_bottom_metadata_respects_zero_item_length(self) -> None:
        result = A3MessageStyle().bottom_metadata_line(
            items=["alpha", "beta"],
            highlight_indexes=[],
            highlight_color="bold",
            max_item_length=0,
            width=40,
        )
        assert result is not None
        assert "alpha" not in result.plain
        assert "beta" not in result.plain
