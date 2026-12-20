import pytest

from fast_agent.tools.output_truncation import select_output_preview, truncate_text_output


def test_truncate_text_output_retains_head_and_tail() -> None:
    result = truncate_text_output(
        "abcdefghij",
        byte_limit=6,
        label="Tool result",
        guidance="Request less.",
    )

    assert result is not None
    assert result.total_bytes == 10
    assert result.retained_bytes == 6
    assert result.omitted_bytes == 4
    assert result.text.startswith("abc\n[Tool result truncated:")
    assert result.text.endswith("\nhij")
    assert "omitted 4 middle bytes. Request less." in result.text


def test_truncate_text_output_returns_none_within_budget() -> None:
    assert (
        truncate_text_output(
            "small",
            byte_limit=5,
            label="Tool result",
            guidance="Request less.",
        )
        is None
    )


def test_poll_preview_keeps_full_payload_at_soft_cap() -> None:
    preview = select_output_preview(
        total_bytes=16_000,
        output_byte_limit=33_000,
        running_byte_limit=None,
        preview_limit=None,
        model_byte_limit=16_000,
    )
    assert preview.kind == "complete"
    assert (preview.head_bytes, preview.tail_bytes) == (16_000, 0)


@pytest.mark.parametrize(("launch_limit", "model_limit"), [(24_000, 16_000), (16_000, 24_000)])
def test_completed_poll_respects_both_launch_and_model_caps(
    launch_limit: int, model_limit: int
) -> None:
    preview = select_output_preview(
        total_bytes=16_001,
        output_byte_limit=launch_limit,
        running_byte_limit=None,
        preview_limit=None,
        model_byte_limit=model_limit,
    )
    assert preview.kind == "head_tail"
    assert (preview.head_bytes, preview.tail_bytes) == (8_000, 8_000)


def test_running_poll_favors_recent_output_until_an_explicit_prefix_is_requested() -> None:
    running = select_output_preview(
        total_bytes=100,
        output_byte_limit=80,
        running_byte_limit=48,
        preview_limit=None,
        model_byte_limit=64,
    )
    assert running.kind == "running"
    assert (running.head_bytes, running.tail_bytes) == (6, 42)

    prefix = select_output_preview(
        total_bytes=100,
        output_byte_limit=80,
        running_byte_limit=48,
        preview_limit=70,
        model_byte_limit=64,
    )
    assert prefix.kind == "prefix"
    assert (prefix.head_bytes, prefix.tail_bytes) == (64, 0)


@pytest.mark.parametrize("running_byte_limit", [None, 8])
def test_one_byte_poll_cap_leaves_no_tail(running_byte_limit: int | None) -> None:
    preview = select_output_preview(
        total_bytes=10,
        output_byte_limit=50,
        running_byte_limit=running_byte_limit,
        preview_limit=None,
        model_byte_limit=1,
    )
    assert (preview.head_bytes, preview.tail_bytes) == (1, 0)
