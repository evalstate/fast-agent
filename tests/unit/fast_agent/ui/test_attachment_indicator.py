from __future__ import annotations

from fast_agent.llm.provider_types import Provider
from fast_agent.ui.prompt.status_bar.attachment import (
    summarize_draft_attachments,
)


def test_summarize_draft_attachments_marks_supported_local_file(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")

    summary = summarize_draft_attachments(
        f"describe ^file:{image}",
        model_name="gpt-4.1",
    )

    assert summary is not None
    assert summary.count == 1
    assert summary.any_questionable is False
    assert summary.mime_types == ("image/png",)


def test_summarize_draft_attachments_marks_missing_file_questionable() -> None:
    summary = summarize_draft_attachments(
        "describe ^file:/tmp/does-not-exist.png",
        model_name="gpt-4.1",
    )

    assert summary is not None
    assert summary.count == 1
    assert summary.any_questionable is True


def test_summarize_draft_attachments_includes_remote_url() -> None:
    summary = summarize_draft_attachments(
        "describe ^url:https://example.com/image.png",
        model_name="gpt-4.1",
    )

    assert summary is not None
    assert summary.count == 1
    assert summary.any_questionable is False
    assert summary.mime_types == ("image/png",)


def test_summarize_draft_attachments_preserves_local_and_remote_mime_order(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")

    summary = summarize_draft_attachments(
        f"describe ^file:{image} and ^url:https://example.com/report.pdf",
        model_name="gpt-4.1",
    )

    assert summary is not None
    assert summary.count == 2
    assert summary.mime_types == ("image/png", "application/pdf")


def test_summarize_draft_attachments_infers_remote_query_image_type() -> None:
    summary = summarize_draft_attachments(
        "describe ^url:https://pbs.twimg.com/media/HCaWzdDWYAArgCf?format=jpg&name=4096x4096",
        model_name="gpt-4.1",
    )

    assert summary is not None
    assert summary.count == 1
    assert summary.any_questionable is False
    assert summary.mime_types == ("image/jpeg",)


def test_summarize_draft_attachments_marks_remote_office_doc_questionable_for_anthropic() -> None:
    summary = summarize_draft_attachments(
        "describe ^url:https://example.com/report.docx",
        model_name="claude-sonnet-4-5",
        provider=Provider.ANTHROPIC,
    )

    assert summary is not None
    assert summary.count == 1
    assert summary.any_questionable is True
    assert summary.mime_types == (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


def test_summarize_draft_attachments_marks_remote_office_doc_questionable_for_openai_chat() -> None:
    summary = summarize_draft_attachments(
        "describe ^url:https://example.com/report.docx",
        model_name="gpt-4.1",
        provider=Provider.OPENAI,
    )

    assert summary is not None
    assert summary.count == 1
    assert summary.any_questionable is True
    assert summary.mime_types == (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


def test_summarize_draft_attachments_marks_unknown_remote_url_questionable() -> None:
    summary = summarize_draft_attachments(
        "describe ^url:https://example.com/download",
        model_name="gpt-4.1",
    )

    assert summary is not None
    assert summary.count == 1
    assert summary.any_questionable is True
    assert summary.mime_types == ("application/octet-stream",)
