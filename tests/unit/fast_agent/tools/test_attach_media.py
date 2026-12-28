from pathlib import Path

import pytest
from mcp_types import ResourceLink

from fast_agent.tools.attach_media import build_attach_media, build_attach_media_link


@pytest.mark.parametrize(
    ("mime_type", "name", "expected_mime", "expected_name"),
    [
        (None, None, "image/png", "original image.png"),
        ("unknown-extension", None, "image/png", "original image.png"),
        ("image/webp", "preview", "image/webp", "preview"),
    ],
)
def test_remote_attachment_metadata(
    tmp_path: Path,
    mime_type: str | None,
    name: str | None,
    expected_mime: str,
    expected_name: str,
) -> None:
    uri = "https://example.test/original%20image.png?download=1"
    description = "An attachment"
    result = build_attach_media(
        uri, base_directory=tmp_path, mime_type=mime_type, name=name, description=description
    )
    assert result == build_attach_media_link(
        uri, mime_type=mime_type, name=name, description=description
    )
    assert result.linked and result.source == uri
    assert result.mime_type == expected_mime
    assert result.display_name == expected_name
    assert isinstance(result.block, ResourceLink)
    assert str(result.block.uri) == uri
    assert result.block.mime_type == expected_mime
    assert result.block.name == expected_name
    assert result.block.description == description
