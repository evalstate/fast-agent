"""Construct MCP resource links with URL-based name and media type inference."""

from urllib.parse import parse_qs, unquote, urlparse

from mcp_types import ResourceLink

from fast_agent.utils.text import strip_casefold


def _infer_mime_type(url: str, default: str = "application/octet-stream") -> str:
    """Infer MIME type from URL using the mimetypes database."""
    from fast_agent.mcp.mime_utils import guess_mime_type, normalize_mime_type

    # Special case: YouTube URLs (Google has native support)
    parsed = urlparse(url)
    youtube_hosts = ("youtube.com", "www.youtube.com", "youtu.be", "m.youtube.com")
    if strip_casefold(parsed.netloc) in youtube_hosts:
        return "video/mp4"

    mime = guess_mime_type(url)
    # guess_mime_type returns "application/octet-stream" for unknown types
    if mime != "application/octet-stream":
        return mime

    query_args = parse_qs(parsed.query)
    for key in ("format", "fm", "ext", "mime"):
        values = query_args.get(key)
        if not values:
            continue
        normalized = normalize_mime_type(values[0])
        if normalized:
            return normalized

    return default


def resource_name_from_url(url: str) -> str:
    """Extract a reasonable name from a URL."""
    parsed = urlparse(url)
    path = parsed.path
    if path:
        # Get the last path segment
        name = unquote(path.rstrip("/").split("/")[-1])
        if name:
            return name
    # Fallback to domain
    return parsed.netloc or "resource"


def resource_link(
    url: str,
    *,
    name: str | None = None,
    mime_type: str | None = None,
    description: str | None = None,
) -> ResourceLink:
    """
    Create a ResourceLink from a URL with automatic MIME type inference.

    Args:
        url: The URL to the resource
        name: Optional name (defaults to filename from URL)
        mime_type: Optional MIME type (inferred from extension if not provided)
        description: Optional description

    Returns:
        A ResourceLink object
    """
    return ResourceLink(
        type="resource_link",
        uri=url,
        name=name or resource_name_from_url(url),
        mime_type=mime_type or _infer_mime_type(url),
        description=description,
    )


def _media_mime_type(url: str, default: str) -> str:
    """Use the inferred type only when it belongs to the requested media family."""
    inferred = _infer_mime_type(url, default=default)
    return inferred if inferred.startswith(default.partition("/")[0] + "/") else default


def image_link(
    url: str,
    *,
    name: str | None = None,
    mime_type: str | None = None,
    description: str | None = None,
) -> ResourceLink:
    """Create an image link, defaulting to image/jpeg if the URL is ambiguous."""
    return resource_link(
        url,
        name=name,
        mime_type=mime_type or _media_mime_type(url, "image/jpeg"),
        description=description,
    )


def video_link(
    url: str,
    *,
    name: str | None = None,
    mime_type: str | None = None,
    description: str | None = None,
) -> ResourceLink:
    """Create a video link, defaulting to video/mp4 if the URL is ambiguous."""
    return resource_link(
        url,
        name=name,
        mime_type=mime_type or _media_mime_type(url, "video/mp4"),
        description=description,
    )


def audio_link(
    url: str,
    *,
    name: str | None = None,
    mime_type: str | None = None,
    description: str | None = None,
) -> ResourceLink:
    """Create an audio link, defaulting to audio/mpeg if the URL is ambiguous."""
    return resource_link(
        url,
        name=name,
        mime_type=mime_type or _media_mime_type(url, "audio/mpeg"),
        description=description,
    )
