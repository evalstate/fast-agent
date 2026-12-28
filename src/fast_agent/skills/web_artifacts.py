"""Web skill artifact loading, archive validation, prefill formatting, and atomic install."""

from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import stat
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Protocol
from urllib.parse import urljoin, urlsplit

from fast_agent.marketplace.formatting import iso_utc_now
from fast_agent.net import (
    DOCUMENT_FETCH_LIMITS,
    MAX_UNPACKED_SKILL_BYTES,
    SKILL_ARCHIVE_FETCH_LIMITS,
    compute_sha256_digest,
    normalize_http_origin,
    verify_digest,
)
from fast_agent.net.fetch import SUPPORTED_DIGEST_ALGORITHMS
from fast_agent.skills.provenance import (
    build_web_installed_skill_source,
    compute_skill_content_fingerprint,
    write_installed_skill_source,
)
from fast_agent.skills.registry import SkillRegistry

if TYPE_CHECKING:
    from collections.abc import Awaitable, Mapping

    from fast_agent.net import OutboundNetworkPolicy

MAX_WEB_SKILL_DOCUMENT_BYTES = DOCUMENT_FETCH_LIMITS.max_bytes
MAX_WEB_SKILL_ARCHIVE_BYTES = SKILL_ARCHIVE_FETCH_LIMITS.max_bytes
MAX_WEB_SKILL_ARCHIVE_UNPACKED_BYTES = MAX_UNPACKED_SKILL_BYTES
MAX_WEB_SKILL_ARCHIVE_FILES = 1000

AGENT_SKILLS_JSON_MEDIA_TYPE = "application/agent-skills+json"
AGENT_SKILLS_MARKDOWN_MEDIA_TYPE = "application/agent-skills+md"
AGENT_SKILLS_ZIP_MEDIA_TYPE = "application/agent-skills+zip"
AGENT_SKILLS_GZIP_MEDIA_TYPE = "application/agent-skills+gzip"
AI_SKILL_MEDIA_TYPE = "application/ai-skill"

SKILL_ARCHIVE_MEDIA_TYPES: frozenset[str] = frozenset(
    {
        AGENT_SKILLS_ZIP_MEDIA_TYPE,
        AGENT_SKILLS_GZIP_MEDIA_TYPE,
        "application/zip",
        "application/gzip",
        "application/x-gzip",
        "application/x-tar",
        "application/tar+gzip",
    }
)

_READ_CHUNK_BYTES = 64 * 1024


@dataclass(frozen=True, slots=True)
class FetchedWebArtifact:
    """Optional structured return value for ``FetchBytesFn`` implementations."""

    data: bytes
    content_type: str | None = None
    final_url: str | None = None


class FetchBytesFn(Protocol):
    """Async network fetch hook so web skill loading is independent of the HTTP transport."""

    def __call__(
        self,
        url: str,
        *,
        max_bytes: int,
        expected_digest: str | None = None,
    ) -> Awaitable[bytes | FetchedWebArtifact]: ...


def make_net_fetch_bytes_fn(policy: OutboundNetworkPolicy) -> FetchBytesFn:
    """Adapt the shared bounded, digest-verifying fetcher to the web skill loader."""
    from fast_agent.net import BoundedFetchLimits, fetch_document

    async def fetch(
        url: str, *, max_bytes: int, expected_digest: str | None = None
    ) -> FetchedWebArtifact:
        doc = await fetch_document(
            url,
            policy=policy,
            limits=BoundedFetchLimits(max_bytes=max_bytes),
            expected_digest=expected_digest,
        )
        return FetchedWebArtifact(doc.body, doc.content_type, doc.url)

    return fetch


@dataclass(frozen=True, slots=True)
class LoadedWebSkill:
    """Validated web skill ready for inspection, one-shot prefill, or atomic install."""

    name: str
    description: str
    manifest_markdown: str
    body_markdown: str
    resolved_url: str
    digest: str
    files: tuple[str, ...]
    archive_entries: Mapping[str, bytes] | None
    version: str | None = None


def normalize_media_type(value: str | None) -> str:
    if not value:
        return ""
    return value.split(";", 1)[0].strip().lower()


def verify_artifact_digest(artifact: bytes, digest: str | None) -> None:
    verify_digest(artifact, digest)


def _looks_like_tar_archive(url: str) -> bool:
    path = urlsplit(url).path.lower()
    return path.endswith((".tar.gz", ".tgz", ".tar"))


def _looks_like_gzip_file(url: str) -> bool:
    path = urlsplit(url).path.lower()
    return path.endswith(".gz") and not path.endswith(".tar.gz")


def _looks_like_zip_archive(url: str) -> bool:
    return urlsplit(url).path.lower().endswith(".zip")


def _looks_like_skill_archive(url: str) -> bool:
    return (
        _looks_like_zip_archive(url) or _looks_like_tar_archive(url) or _looks_like_gzip_file(url)
    )


def _is_archive_skill(url: str, media_type: str, artifact: bytes | None = None) -> bool:
    if media_type in SKILL_ARCHIVE_MEDIA_TYPES or _looks_like_skill_archive(url):
        return True
    if artifact is not None:
        if artifact[:2] == b"\x1f\x8b":
            return True
        if len(artifact) >= 4 and zipfile.is_zipfile(io.BytesIO(artifact)):
            return True
    return False


def _normalize_archive_member_path(raw_name: str) -> str:
    """Validate and normalize a relative archive member path, rejecting traversal or absolute paths."""
    if not raw_name or "\x00" in raw_name:
        raise ValueError(f"Unsafe path in skill archive: {raw_name!r}")
    if "\\" in raw_name:
        raise ValueError(f"Unsafe path in skill archive (backslashes not allowed): {raw_name!r}")
    if raw_name.startswith("/"):
        raise ValueError(f"Unsafe absolute path in skill archive: {raw_name!r}")

    posix = PurePosixPath(raw_name)
    if posix.is_absolute():
        raise ValueError(f"Unsafe absolute path in skill archive: {raw_name!r}")

    parts: list[str] = []
    for part in posix.parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError(f"Unsafe traversal path in skill archive: {raw_name!r}")
        if ":" in part or part.rstrip(" .") != part:
            # Reject Windows streams, drive prefixes and path aliases.
            raise ValueError(f"Unsafe path in skill archive: {raw_name!r}")
        parts.append(part)

    if not parts:
        raise ValueError(f"Empty path in skill archive: {raw_name!r}")
    return "/".join(parts)


class _ReadableBytes(Protocol):
    def read(self, size: int = -1, /) -> bytes: ...


def _read_stream_bounded(
    stream: _ReadableBytes,
    *,
    remaining_bytes: int,
) -> bytes:
    """Read a member stream while enforcing the unpacked byte ceiling."""
    buf = bytearray()
    while True:
        chunk = stream.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        if len(buf) + len(chunk) > remaining_bytes:
            raise ValueError(
                f"Skill archive unpacked size exceeds limit of "
                f"{MAX_WEB_SKILL_ARCHIVE_UNPACKED_BYTES} bytes."
            )
        buf.extend(chunk)
    return bytes(buf)


def _extract_zip_entries(
    archive_bytes: bytes,
    *,
    max_unpacked_bytes: int = MAX_WEB_SKILL_ARCHIVE_UNPACKED_BYTES,
    max_files: int = MAX_WEB_SKILL_ARCHIVE_FILES,
) -> dict[str, bytes]:
    entries: dict[str, bytes] = {}
    total_size = 0

    try:
        zf = zipfile.ZipFile(io.BytesIO(archive_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid ZIP skill archive: {exc}") from exc

    with zf:
        for member in zf.infolist():
            if member.orig_filename != member.filename:
                raise ValueError("Unsafe normalized filename in skill archive.")
            mode = (member.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ValueError(f"Skill archives must not contain symlinks: {member.filename!r}")
            if mode not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError(
                    f"Skill archives must not contain special files: {member.filename!r}"
                )

            if member.is_dir():
                if member.filename not in ("", ".", "./"):
                    _normalize_archive_member_path(member.filename)
                continue

            rel_path = _normalize_archive_member_path(member.filename)
            if rel_path in entries:
                raise ValueError(f"Duplicate file path in skill archive: {rel_path!r}")
            if len(entries) >= max_files:
                raise ValueError(f"Skill archive file count exceeds limit of {max_files} files.")
            if member.file_size > max_unpacked_bytes - total_size:
                raise ValueError(
                    f"Skill archive unpacked size exceeds limit of {max_unpacked_bytes} bytes."
                )

            with zf.open(member, "r") as stream:
                data = _read_stream_bounded(stream, remaining_bytes=max_unpacked_bytes - total_size)
            total_size += len(data)
            entries[rel_path] = data

    return entries


def _extract_tar_entries(
    archive_bytes: bytes,
    *,
    max_unpacked_bytes: int = MAX_WEB_SKILL_ARCHIVE_UNPACKED_BYTES,
    max_files: int = MAX_WEB_SKILL_ARCHIVE_FILES,
) -> dict[str, bytes]:
    entries: dict[str, bytes] = {}
    total_size = 0

    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as tf:
        for member in tf:
            if member.issym() or member.islnk():
                raise ValueError(f"Skill archives must not contain links: {member.name!r}")
            if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                raise ValueError(
                    f"Skill archives must not contain device or FIFO nodes: {member.name!r}"
                )
            if member.isdir():
                if member.name not in ("", ".", "./"):
                    _normalize_archive_member_path(member.name)
                continue
            if not member.isfile():
                raise ValueError(
                    f"Skill archives must contain only regular files and directories: {member.name!r}"
                )

            rel_path = _normalize_archive_member_path(member.name)
            if rel_path in entries:
                raise ValueError(f"Duplicate file path in skill archive: {rel_path!r}")
            if len(entries) >= max_files:
                raise ValueError(f"Skill archive file count exceeds limit of {max_files} files.")
            if member.size > max_unpacked_bytes - total_size:
                raise ValueError(
                    f"Skill archive unpacked size exceeds limit of {max_unpacked_bytes} bytes."
                )

            extracted = tf.extractfile(member)
            if extracted is None:
                raise ValueError(f"Could not read file from skill archive: {member.name!r}")
            with extracted:
                data = _read_stream_bounded(
                    extracted, remaining_bytes=max_unpacked_bytes - total_size
                )
            total_size += len(data)
            entries[rel_path] = data

    return entries


def _decompress_gzip(
    archive_bytes: bytes,
    *,
    max_unpacked_bytes: int = MAX_WEB_SKILL_ARCHIVE_UNPACKED_BYTES,
) -> bytes:
    with gzip.GzipFile(fileobj=io.BytesIO(archive_bytes), mode="rb") as gz:
        return _read_stream_bounded(gz, remaining_bytes=max_unpacked_bytes)


def _extract_archive_entries(
    archive_bytes: bytes,
    *,
    max_unpacked_bytes: int = MAX_WEB_SKILL_ARCHIVE_UNPACKED_BYTES,
    max_files: int = MAX_WEB_SKILL_ARCHIVE_FILES,
) -> dict[str, bytes]:
    """Bound decompression before tarfile can expand metadata or scan members."""
    if zipfile.is_zipfile(io.BytesIO(archive_bytes)):
        return _extract_zip_entries(
            archive_bytes, max_unpacked_bytes=max_unpacked_bytes, max_files=max_files
        )
    compressed = archive_bytes.startswith(b"\x1f\x8b")
    if compressed:
        try:
            # Allow bounded space for tar headers, padding and end markers.
            archive_bytes = _decompress_gzip(
                archive_bytes, max_unpacked_bytes=max_unpacked_bytes + max_files * 1024 + 10240
            )
        except (OSError, EOFError, ValueError) as exc:
            raise ValueError(f"Invalid gzip skill artifact: {exc}") from exc
    try:
        return _extract_tar_entries(
            archive_bytes, max_unpacked_bytes=max_unpacked_bytes, max_files=max_files
        )
    except tarfile.TarError as exc:
        if compressed and archive_bytes.startswith(b"---"):
            if len(archive_bytes) > max_unpacked_bytes:
                raise ValueError("Skill archive unpacked size exceeds limit.") from exc
            return {"SKILL.md": archive_bytes}
        raise ValueError(f"Invalid skill archive: {exc}") from exc


def parse_web_skill_bytes(
    artifact: bytes,
    *,
    resolved_url: str,
    media_type: str | None = None,
    expected_name: str | None = None,
    version: str | None = None,
    max_unpacked_bytes: int = MAX_WEB_SKILL_ARCHIVE_UNPACKED_BYTES,
    max_files: int = MAX_WEB_SKILL_ARCHIVE_FILES,
) -> LoadedWebSkill:
    """Validate raw bytes of a SKILL.md or skill archive and return a ``LoadedWebSkill``."""
    normalized_type = normalize_media_type(media_type)
    is_archive = _is_archive_skill(resolved_url, normalized_type, artifact)

    archive_entries: dict[str, bytes] | None = None
    if is_archive:
        archive_entries = _extract_archive_entries(
            artifact,
            max_unpacked_bytes=max_unpacked_bytes,
            max_files=max_files,
        )
        manifest_bytes = archive_entries.get("SKILL.md")
        if manifest_bytes is None:
            raise ValueError("Skill archive must contain SKILL.md at the root.")
        files = tuple(sorted(archive_entries.keys()))
    else:
        manifest_bytes = artifact
        files = ("SKILL.md",)

    if len(manifest_bytes) > MAX_WEB_SKILL_DOCUMENT_BYTES:
        raise ValueError("SKILL.md exceeds the document byte limit.")
    try:
        manifest_text = manifest_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid SKILL.md (not valid UTF-8): {exc}") from exc

    manifest_path = Path(urlsplit(resolved_url).path or "/SKILL.md")
    manifest, error = SkillRegistry.parse_manifest_text(manifest_text, path=manifest_path)
    if manifest is None:
        raise ValueError(f"Invalid SKILL.md: {error or 'invalid frontmatter'}")

    if expected_name is not None and manifest.name != expected_name:
        raise ValueError(
            f"SKILL.md name '{manifest.name}' does not match expected name '{expected_name}'."
        )

    return LoadedWebSkill(
        name=manifest.name,
        description=manifest.description,
        manifest_markdown=manifest_text,
        body_markdown=manifest.body,
        resolved_url=resolved_url,
        digest=compute_sha256_digest(artifact),
        files=files,
        archive_entries=archive_entries,
        version=version,
    )


def _unpack_fetched(
    result: bytes | FetchedWebArtifact,
    *,
    requested_url: str,
) -> tuple[bytes, str | None, str]:
    if isinstance(result, FetchedWebArtifact):
        return result.data, result.content_type, result.final_url or requested_url
    return result, None, requested_url


def _resolve_descriptor_payload(
    descriptor: object,
    *,
    base_url: str,
) -> tuple[str, str, str | None, str | None]:
    if not isinstance(descriptor, dict):
        raise ValueError("Skill descriptor JSON root must be an object.")
    raw_url = descriptor.get("url") or descriptor.get("artifactUrl")
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError("Skill descriptor JSON did not include a valid artifact URL.")
    artifact_url = urljoin(base_url, raw_url.strip())
    normalize_http_origin(artifact_url)

    raw_type = descriptor.get("mediaType") or descriptor.get("type")
    raw_type_str = raw_type.strip() if isinstance(raw_type, str) else ""
    if raw_type_str == "skill-md":
        resolved_type = AGENT_SKILLS_MARKDOWN_MEDIA_TYPE
    elif raw_type_str == "archive":
        resolved_type = (
            AGENT_SKILLS_GZIP_MEDIA_TYPE
            if _looks_like_tar_archive(artifact_url) or _looks_like_gzip_file(artifact_url)
            else AGENT_SKILLS_ZIP_MEDIA_TYPE
        )
    elif raw_type_str:
        resolved_type = normalize_media_type(raw_type_str)
    elif _looks_like_skill_archive(artifact_url):
        resolved_type = (
            AGENT_SKILLS_GZIP_MEDIA_TYPE
            if _looks_like_tar_archive(artifact_url) or _looks_like_gzip_file(artifact_url)
            else AGENT_SKILLS_ZIP_MEDIA_TYPE
        )
    else:
        resolved_type = AGENT_SKILLS_MARKDOWN_MEDIA_TYPE

    raw_digest = descriptor.get("digest")
    if "digest" in descriptor and (not isinstance(raw_digest, str) or not raw_digest.strip()):
        raise ValueError("Invalid skill descriptor digest.")
    resolved_digest = raw_digest.strip() if isinstance(raw_digest, str) else None

    raw_version = descriptor.get("version")
    resolved_version = (
        raw_version.strip() if isinstance(raw_version, str) and raw_version.strip() else None
    )
    return artifact_url, resolved_type, resolved_digest, resolved_version


async def load_web_skill(
    url: str,
    *,
    fetch_bytes_fn: FetchBytesFn,
    media_type: str | None = None,
    digest: str | None = None,
    expected_name: str | None = None,
    version: str | None = None,
) -> LoadedWebSkill:
    """Fetch, digest-verify, and parse a standalone SKILL.md, JSON descriptor, or skill archive."""

    async def fetch(target: str, media: str, expected: str | None) -> tuple[bytes, str, str]:
        limit = (
            MAX_WEB_SKILL_ARCHIVE_BYTES
            if media != AGENT_SKILLS_JSON_MEDIA_TYPE and _is_archive_skill(target, media)
            else MAX_WEB_SKILL_DOCUMENT_BYTES
        )
        result = await fetch_bytes_fn(target, max_bytes=limit, expected_digest=expected)
        data, content_type, final = _unpack_fetched(result, requested_url=target)
        # Custom fetch hooks need not perform their own digest verification.
        verify_artifact_digest(data, expected)
        return data, media or normalize_media_type(content_type), final

    artifact_bytes, effective_type, final_url = await fetch(
        url, normalize_media_type(media_type), digest
    )
    artifact_version = version
    if effective_type == AGENT_SKILLS_JSON_MEDIA_TYPE:
        if len(artifact_bytes) > MAX_WEB_SKILL_DOCUMENT_BYTES:
            raise ValueError("Skill descriptor exceeds the document byte limit.")
        try:
            descriptor = json.loads(artifact_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid skill descriptor JSON: {exc}") from exc
        target, media, expected, desc_version = _resolve_descriptor_payload(
            descriptor, base_url=final_url
        )
        artifact_version = version or desc_version
        artifact_bytes, effective_type, final_url = await fetch(target, media, expected)

    return parse_web_skill_bytes(
        artifact_bytes,
        resolved_url=final_url,
        media_type=effective_type,
        expected_name=expected_name,
        version=artifact_version,
    )


def _validate_install_dir_name(skill_name: str) -> str:
    cleaned = skill_name.strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or cleaned.startswith(".")
    ):
        raise ValueError(f"Unsafe skill install directory name: {skill_name!r}")
    return cleaned


def install_web_skill_atomic(
    skill: LoadedWebSkill,
    *,
    destination_root: Path,
    artifact_version: str | None = None,
) -> Path:
    """Atomically stage and install a validated ``LoadedWebSkill`` with ``installed_via='web'`` provenance."""
    dir_name = _validate_install_dir_name(skill.name)
    destination_root.mkdir(parents=True, exist_ok=True)
    target_dir = destination_root / dir_name
    if target_dir.exists():
        raise FileExistsError(f"Skill already exists: {target_dir}")

    staged_path = Path(tempfile.mkdtemp(dir=str(destination_root), prefix=".stage-skill-"))
    try:
        if skill.archive_entries is not None:
            for rel_path, data in skill.archive_entries.items():
                normalized_rel = _normalize_archive_member_path(rel_path)
                out_path = staged_path / normalized_rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(data)
        else:
            (staged_path / "SKILL.md").write_text(skill.manifest_markdown, encoding="utf-8")

        effective_version = artifact_version if artifact_version is not None else skill.version
        fingerprint = compute_skill_content_fingerprint(staged_path)
        source = build_web_installed_skill_source(
            artifact_url=skill.resolved_url,
            installed_at=iso_utc_now(),
            content_fingerprint=fingerprint,
            artifact_digest=skill.digest,
            artifact_version=effective_version,
            repo_path=dir_name,
        )
        write_installed_skill_source(staged_path, source)

        try:
            os.rename(staged_path, target_dir)
        except OSError as exc:
            if target_dir.exists():
                raise FileExistsError(f"Skill already exists: {target_dir}") from exc
            raise
        return target_dir
    except Exception:
        shutil.rmtree(staged_path, ignore_errors=True)
        raise


def format_web_skill_buffer_prefill(
    skill: LoadedWebSkill,
    *,
    task: str | None = None,
) -> str:
    """Format a ``LoadedWebSkill`` for one-shot composer prefill ('Use once')."""
    lines = ["Use this discovered skill to help with the task below.", ""]
    if task is not None and task.strip():
        lines.extend([f"Task: {task.strip()}", ""])
    lines.extend(
        [
            f"Discovered skill ({skill.name}):",
            "",
            skill.manifest_markdown.strip(),
            "",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "AGENT_SKILLS_GZIP_MEDIA_TYPE",
    "AGENT_SKILLS_JSON_MEDIA_TYPE",
    "AGENT_SKILLS_MARKDOWN_MEDIA_TYPE",
    "AGENT_SKILLS_ZIP_MEDIA_TYPE",
    "AI_SKILL_MEDIA_TYPE",
    "MAX_WEB_SKILL_ARCHIVE_BYTES",
    "MAX_WEB_SKILL_ARCHIVE_FILES",
    "MAX_WEB_SKILL_ARCHIVE_UNPACKED_BYTES",
    "MAX_WEB_SKILL_DOCUMENT_BYTES",
    "SKILL_ARCHIVE_MEDIA_TYPES",
    "SUPPORTED_DIGEST_ALGORITHMS",
    "FetchBytesFn",
    "FetchedWebArtifact",
    "LoadedWebSkill",
    "compute_sha256_digest",
    "format_web_skill_buffer_prefill",
    "install_web_skill_atomic",
    "load_web_skill",
    "make_net_fetch_bytes_fn",
    "normalize_media_type",
    "parse_web_skill_bytes",
    "verify_artifact_digest",
]
