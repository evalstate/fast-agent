from __future__ import annotations

import os
import shlex

import pytest
from PIL import Image

from fast_agent.ui.prompt.attachment_tokens import build_local_attachment_token
from fast_agent.ui.prompt.pasted_paths import (
    is_herdr_upload,
    pasted_image_tokens,
    unsupported_image_paste_message,
)


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "uploaded image (1)'s.png"
    Image.new("RGB", (2, 2), "red").save(path)
    return path


@pytest.mark.parametrize("style", ["raw", "single", "double", "uri", "escaped"])
def test_pasted_uploaded_image_becomes_attachment(image_path, style) -> None:
    if os.name == "nt" and style in ("single", "escaped"):
        pytest.skip("POSIX shell quoting")
    raw = str(image_path)
    representations = {
        "raw": raw,
        "single": shlex.quote(raw),
        "double": f'"{raw}"',
        "uri": image_path.as_uri(),
        "escaped": raw.replace(" ", r"\ ")
        .replace("'", r"\'")
        .replace("(", r"\(")
        .replace(")", r"\)"),
    }
    assert pasted_image_tokens(representations[style]) == [build_local_attachment_token(image_path)]


def test_multiple_uploaded_images(image_path, tmp_path) -> None:
    second = tmp_path / "second.png"
    Image.new("RGB", (1, 1)).save(second)
    expected = [build_local_attachment_token(image_path), build_local_attachment_token(second)]
    assert pasted_image_tokens(f"{image_path}\r\n{second}\r\n") == expected
    assert pasted_image_tokens(f'"{image_path}" "{second}"') == expected


@pytest.mark.parametrize(
    "text",
    [
        "ordinary pasted text",
        "/missing/file.png",
        "https://example.com/image.png",
        "relative.png",
        "^file:/missing/image.png",
        "print('image.png')",
        "\x00",
        "",
    ],
)
def test_non_image_path_pastes_are_not_reinterpreted(text) -> None:
    assert pasted_image_tokens(text) == []


def test_mixed_text_or_non_image_file_stays_literal(image_path, tmp_path) -> None:
    text_file = tmp_path / "notes.txt"
    text_file.write_text("not an image")
    assert pasted_image_tokens(str(text_file)) == []
    assert pasted_image_tokens(str(tmp_path)) == []
    assert pasted_image_tokens(f"look at {image_path}") == []
    assert pasted_image_tokens(f"{shlex.quote(str(image_path))} {text_file}") == []


def test_herdr_uploads_are_named_in_the_explanation(tmp_path) -> None:
    upload = tmp_path / "state" / "herdr-core" / "default" / "files" / "t7" / "shot.png"
    upload.parent.mkdir(parents=True)
    Image.new("RGB", (1, 1)).save(upload)
    assert is_herdr_upload(upload)
    assert not is_herdr_upload(tmp_path / "shot.png")
    message = unsupported_image_paste_message(str(upload))
    assert message is not None and "from Herdr" in message
    assert unsupported_image_paste_message("plain text") is None
