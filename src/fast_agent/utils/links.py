"""Validate link destinations before displaying them to a terminal client."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import SplitResult, unquote, urlsplit

# urlsplit silently strips some controls. Reject rather than rewrite the destination.
_INVALID_PATH_CHAR = re.compile(r"[\x00-\x1f\x7f-\x9f\\]")
_INVALID_URI_CHAR = re.compile(r"[\s\x00-\x1f\x7f-\x9f\\]")


def normalize_link_target(raw_target: str, *, base_dir: Path | None = None) -> str:
    """Resolve Markdown file destinations without treating URLs or anchors as paths."""
    target = raw_target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1]
    target = target.removeprefix("sandbox:").strip()
    if not target or target.startswith("//") or _INVALID_PATH_CHAR.search(target):
        return target
    try:
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc or not parsed.path:
            return target
        path = unquote(parsed.path)
        if path.startswith("//") or _INVALID_PATH_CHAR.search(path):
            return target
        local = Path(path).expanduser()
        if base_dir is not None:
            local = base_dir / local
        uri = local.resolve().as_uri()
    except (OSError, RuntimeError, ValueError):
        return target
    # Preserve query/fragment delimiters, but encode literal '?' and '#' in the filename.
    return uri + target[len(parsed.path) :]


def parse_link_uri(uri: str) -> SplitResult | None:
    """Parse a displayable URL. Callers may further restrict the allowed schemes."""
    if not uri or _INVALID_URI_CHAR.search(uri):
        return None
    try:
        parsed = urlsplit(uri)
        _ = parsed.port
    except ValueError:
        return None
    if parsed.scheme in ("https", "http"):
        if parsed.hostname and parsed.username is None:
            return parsed
    elif parsed.scheme == "file" and parsed.netloc.lower() in ("", "localhost"):
        # Allow absolute local artifacts, never a network share (including encoded UNC).
        path = unquote(parsed.path)
        if path.startswith("/") and not path.startswith("//") and "\\" not in path:
            return parsed
    elif parsed.scheme == "mailto" and not parsed.netloc and parsed.path:
        return parsed
    return None
