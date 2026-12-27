"""Local MCP server with text-only and mixed text/image tool results."""

import base64

from fastmcp import FastMCP
from mcp_types import ImageContent, TextContent

app = FastMCP(name="MixedContentServer")

# Valid 1x1 transparent PNG.
_PNG_DATA = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
).decode("ascii")


@app.tool
def get_page_data() -> str:
    """Return just the current page data."""
    return "Page snapshot: Navigation complete, DOM ready, elements loaded successfully"


@app.tool
def take_screenshot() -> list[TextContent | ImageContent]:
    """Return a status message followed by a screenshot."""
    return [
        TextContent(type="text", text="Screenshot captured successfully"),
        ImageContent(type="image", data=_PNG_DATA, mime_type="image/png"),
    ]


@app.tool
def get_both_data() -> list[TextContent | ImageContent]:
    """Return both page and navigation details followed by a screenshot."""
    return [
        TextContent(type="text", text="Combined data: Page loaded, screenshot taken"),
        TextContent(type="text", text="Navigation state: Ready"),
        ImageContent(type="image", data=_PNG_DATA, mime_type="image/png"),
    ]


if __name__ == "__main__":
    app.run(transport="stdio")
