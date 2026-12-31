"""Skills provenance and sidecar metadata helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from fast_agent.marketplace import formatting as marketplace_formatting
from fast_agent.marketplace import provenance_io as marketplace_provenance_io
from fast_agent.marketplace.formatting import (
    format_installed_at_display,
    format_revision_short,
)
from fast_agent.skills.marketplace_parsing import normalize_repo_path
from fast_agent.skills.models import (
    LOCAL_REVISION,
    SKILL_SOURCE_FILENAME,
    SKILL_SOURCE_SCHEMA_VERSION,
    InstalledSkillSource,
    MarketplaceSkill,
    McpSkillResource,
    SkillProvenance,
    SkillSourceOrigin,
)

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.marketplace.source_models import InstalledSourceReadResult


def get_skill_source_sidecar_path(skill_dir: Path) -> Path:
    return skill_dir / SKILL_SOURCE_FILENAME


def compute_skill_content_fingerprint(skill_dir: Path) -> str:
    root = skill_dir.resolve()
    return marketplace_provenance_io.compute_directory_content_fingerprint(
        root,
        sidecar_path=get_skill_source_sidecar_path(root),
    )


def read_installed_skill_source(
    skill_dir: Path,
) -> InstalledSourceReadResult[InstalledSkillSource]:
    return marketplace_provenance_io.read_installed_source_file(
        get_skill_source_sidecar_path(skill_dir),
        parse_payload=parse_installed_skill_source_payload,
    )


def _installed_skill_source_extra_payload(source: InstalledSkillSource) -> dict[str, Any]:
    extra_payload: dict[str, Any] = {}
    if source.mcp_server_name is not None:
        extra_payload["mcp_server_name"] = source.mcp_server_name
    if source.mcp_server_version is not None:
        extra_payload["mcp_server_version"] = source.mcp_server_version
    if source.mcp_resources is not None:
        extra_payload["mcp_resources"] = [
            {
                "uri": resource.uri,
                "digest": resource.digest,
                **({"size": resource.size} if resource.size is not None else {}),
            }
            for resource in source.mcp_resources
        ]
    if source.artifact_url is not None:
        extra_payload["artifact_url"] = source.artifact_url
    if source.artifact_digest is not None:
        extra_payload["artifact_digest"] = source.artifact_digest
    if source.artifact_version is not None:
        extra_payload["artifact_version"] = source.artifact_version
    return extra_payload


def serialize_installed_skill_source_payload(source: InstalledSkillSource) -> dict[str, Any]:
    payload = marketplace_provenance_io.installed_source_payload(source)
    extra = _installed_skill_source_extra_payload(source)
    if extra:
        payload.update(extra)
    return payload


def write_installed_skill_source(skill_dir: Path, source: InstalledSkillSource) -> None:
    extra_payload = _installed_skill_source_extra_payload(source)
    marketplace_provenance_io.write_installed_source_file(
        get_skill_source_sidecar_path(skill_dir),
        source,
        extra_payload=extra_payload or None,
    )


def get_skill_provenance(skill_dir: Path) -> SkillProvenance:
    read_result = read_installed_skill_source(skill_dir)
    if read_result.source is None:
        if read_result.error is None:
            return SkillProvenance(
                status="unmanaged",
                summary="unmanaged (no sidecar)",
            )
        return SkillProvenance(
            status="invalid_metadata",
            summary=f"invalid metadata ({read_result.error})",
            error=read_result.error,
        )

    source = read_result.source
    return SkillProvenance(
        status="managed",
        summary=_source_summary(source),
        source=source,
    )


def format_skill_provenance_details(skill_dir: Path) -> tuple[str, str | None]:
    provenance = get_skill_provenance(skill_dir)
    if provenance.status == "unmanaged":
        return "unmanaged.", None
    if provenance.status != "managed" or provenance.source is None:
        return provenance.summary, None

    source = provenance.source
    provenance_value = f"{_source_location(source)} ({source.repo_path})"
    installed_value = marketplace_formatting.format_installed_revision_display(
        source.installed_at,
        source.installed_revision,
    )
    if source.source_origin == "mcp":
        version = f"@{source.mcp_server_version}" if source.mcp_server_version else ""
        integrity = ""
        if source.mcp_resources:
            count = len(source.mcp_resources)
            noun = "file" if count == 1 else "files"
            integrity = (
                f" • integrity: SHA-256 checked at install ({count} {noun}; "
                "server manifest, not publisher verification)"
            )
        provenance_value = (
            f"mcp-server {source.mcp_server_name or source.repo_url}{version} "
            f"({source.repo_path}){integrity}"
        )
        installed_value = marketplace_formatting.format_installed_revision_display(
            source.installed_at,
            source.installed_revision,
        )
    elif source.source_origin == "web":
        artifact_url = source.artifact_url or source.source_url or source.repo_url
        version = f"@{source.artifact_version}" if source.artifact_version else ""
        integrity = (
            f" • digest: {format_revision_short(source.artifact_digest)}"
            if source.artifact_digest
            else ""
        )
        provenance_value = f"web {artifact_url}{version}{integrity}"
        installed_value = marketplace_formatting.format_installed_revision_display(
            source.installed_at,
            source.installed_revision,
        )
    return provenance_value, installed_value


def _web_source_host(url: str) -> str:
    parsed = urlsplit(url)
    return parsed.netloc or url


def _source_location(source: InstalledSkillSource) -> str:
    if source.source_origin == "mcp":
        version = f"@{source.mcp_server_version}" if source.mcp_server_version else ""
        return f"mcp-server {source.mcp_server_name or source.repo_url}{version}"
    if source.source_origin == "web":
        return _web_source_host(source.artifact_url or source.source_url or source.repo_url)
    return marketplace_formatting.format_source_location(source.repo_url, source.repo_ref)


def _source_summary(source: InstalledSkillSource) -> str:
    if source.source_origin == "mcp":
        source_label = "mcp"
    elif source.source_origin == "web":
        source_label = "web"
    elif source.source_origin == "remote":
        source_label = "marketplace"
    else:
        source_label = "local source"
    return f"managed ({source_label}) • {_source_location(source)} • {source.repo_path}"


def parse_installed_skill_source_payload(payload: dict[str, Any]) -> InstalledSkillSource:
    installed_via = payload.get("installed_via")
    if installed_via == "mcp":
        return _parse_mcp_installed_skill_source_payload(payload)
    if installed_via == "web":
        return _parse_web_installed_skill_source_payload(payload)

    parsed = marketplace_provenance_io.parse_installed_source_fields(
        payload,
        expected_schema_version=SKILL_SOURCE_SCHEMA_VERSION,
        normalize_repo_path=normalize_repo_path,
    )

    return InstalledSkillSource(
        schema_version=SKILL_SOURCE_SCHEMA_VERSION,
        installed_via="marketplace",
        source_origin=parsed.source_origin,
        repo_url=parsed.repo_url,
        repo_ref=parsed.repo_ref,
        repo_path=parsed.repo_path,
        source_url=parsed.source_url,
        installed_commit=parsed.installed_commit,
        installed_path_oid=parsed.installed_path_oid,
        installed_revision=parsed.installed_revision,
        installed_at=parsed.installed_at,
        content_fingerprint=parsed.content_fingerprint,
    )


def _optional_string(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _parse_mcp_installed_skill_source_payload(payload: dict[str, Any]) -> InstalledSkillSource:
    schema_version = payload.get("schema_version")
    if schema_version != SKILL_SOURCE_SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {schema_version}")

    source_origin = payload.get("source_origin")
    if source_origin != "mcp":
        raise ValueError("source_origin must be 'mcp'")

    repo_url = marketplace_provenance_io.required_installed_source_string(payload, "repo_url")
    repo_path = marketplace_provenance_io.required_installed_source_string(payload, "repo_path")
    source_url = payload.get("source_url")
    if source_url is not None and not isinstance(source_url, str):
        raise ValueError("source_url must be a string or null")
    installed_revision = marketplace_provenance_io.required_installed_source_string(
        payload, "installed_revision"
    )
    installed_at = marketplace_provenance_io.required_installed_source_string(
        payload, "installed_at"
    )

    content_fingerprint = payload.get("content_fingerprint")
    if not isinstance(content_fingerprint, str) or not content_fingerprint.startswith("sha256:"):
        raise ValueError("content_fingerprint must be a sha256 fingerprint")

    server_name = marketplace_provenance_io.optional_installed_source_string(
        payload, "mcp_server_name"
    )
    server_version = marketplace_provenance_io.optional_installed_source_string(
        payload, "mcp_server_version"
    )

    return InstalledSkillSource(
        schema_version=SKILL_SOURCE_SCHEMA_VERSION,
        installed_via="mcp",
        source_origin="mcp",
        repo_url=repo_url,
        repo_ref=None,
        repo_path=repo_path,
        source_url=source_url.strip() if isinstance(source_url, str) else None,
        installed_commit=None,
        installed_path_oid=None,
        installed_revision=installed_revision,
        installed_at=installed_at,
        content_fingerprint=content_fingerprint,
        mcp_server_name=server_name,
        mcp_server_version=server_version,
        mcp_resources=_parse_mcp_resources(payload.get("mcp_resources")),
    )


def _parse_web_installed_skill_source_payload(payload: dict[str, Any]) -> InstalledSkillSource:
    schema_version = payload.get("schema_version")
    if schema_version != SKILL_SOURCE_SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {schema_version}")

    source_origin = payload.get("source_origin")
    if source_origin != "web":
        raise ValueError("source_origin must be 'web'")

    repo_url = marketplace_provenance_io.required_installed_source_string(payload, "repo_url")
    repo_path = marketplace_provenance_io.required_installed_source_string(payload, "repo_path")
    source_url = payload.get("source_url")
    if source_url is not None and not isinstance(source_url, str):
        raise ValueError("source_url must be a string or null")
    installed_revision = marketplace_provenance_io.required_installed_source_string(
        payload, "installed_revision"
    )
    installed_at = marketplace_provenance_io.required_installed_source_string(
        payload, "installed_at"
    )

    content_fingerprint = payload.get("content_fingerprint")
    if not isinstance(content_fingerprint, str) or not content_fingerprint.startswith("sha256:"):
        raise ValueError("content_fingerprint must be a sha256 fingerprint")

    artifact_url = marketplace_provenance_io.required_installed_source_string(
        payload, "artifact_url"
    )
    artifact_digest = marketplace_provenance_io.optional_installed_source_string(
        payload, "artifact_digest"
    )
    artifact_version = marketplace_provenance_io.optional_installed_source_string(
        payload, "artifact_version"
    )

    return InstalledSkillSource(
        schema_version=SKILL_SOURCE_SCHEMA_VERSION,
        installed_via="web",
        source_origin="web",
        repo_url=repo_url,
        repo_ref=None,
        repo_path=repo_path,
        source_url=source_url.strip() if isinstance(source_url, str) else artifact_url,
        installed_commit=None,
        installed_path_oid=None,
        installed_revision=installed_revision,
        installed_at=installed_at,
        content_fingerprint=content_fingerprint,
        artifact_url=artifact_url,
        artifact_digest=artifact_digest,
        artifact_version=artifact_version,
    )


def build_web_installed_skill_source(
    *,
    artifact_url: str,
    installed_at: str,
    content_fingerprint: str,
    artifact_digest: str | None = None,
    artifact_version: str | None = None,
    repo_path: str | None = None,
) -> InstalledSkillSource:
    cleaned_url = artifact_url.strip()
    parsed = urlsplit(cleaned_url)
    derived_repo_path = (
        repo_path.strip()
        if isinstance(repo_path, str) and repo_path.strip()
        else (parsed.path.lstrip("/") or "SKILL.md")
    )
    revision = artifact_version or artifact_digest or cleaned_url
    return InstalledSkillSource(
        schema_version=SKILL_SOURCE_SCHEMA_VERSION,
        installed_via="web",
        source_origin="web",
        repo_url=cleaned_url,
        repo_ref=None,
        repo_path=derived_repo_path,
        source_url=cleaned_url,
        installed_commit=None,
        installed_path_oid=None,
        installed_revision=revision,
        installed_at=installed_at,
        content_fingerprint=content_fingerprint,
        artifact_url=cleaned_url,
        artifact_digest=artifact_digest,
        artifact_version=artifact_version,
    )


def build_installed_skill_source(
    *,
    skill: MarketplaceSkill,
    source_origin: SkillSourceOrigin,
    installed_commit: str | None,
    installed_path_oid: str | None,
    repo_path: str | None = None,
    fingerprint: str,
) -> InstalledSkillSource:
    installed_revision = installed_commit or LOCAL_REVISION
    return InstalledSkillSource(
        schema_version=SKILL_SOURCE_SCHEMA_VERSION,
        installed_via="marketplace",
        source_origin=source_origin,
        repo_url=skill.repo_url,
        repo_ref=skill.repo_ref,
        repo_path=repo_path or skill.repo_subdir,
        source_url=skill.source_url,
        installed_commit=installed_commit,
        installed_path_oid=installed_path_oid,
        installed_revision=installed_revision,
        installed_at=marketplace_formatting.iso_utc_now(),
        content_fingerprint=fingerprint,
    )


def build_mcp_installed_skill_source(
    *,
    server_name: str,
    server_version: str | None,
    skill_uri: str,
    fingerprint: str,
    resources: tuple[McpSkillResource, ...],
    revision: str,
) -> InstalledSkillSource:
    return InstalledSkillSource(
        schema_version=SKILL_SOURCE_SCHEMA_VERSION,
        installed_via="mcp",
        source_origin="mcp",
        repo_url=f"mcp://{server_name}",
        repo_ref=None,
        repo_path=skill_uri,
        source_url=skill_uri,
        installed_commit=None,
        installed_path_oid=None,
        installed_revision=revision,
        installed_at=marketplace_formatting.iso_utc_now(),
        content_fingerprint=fingerprint,
        mcp_server_name=server_name,
        mcp_server_version=server_version,
        mcp_resources=resources,
    )


def _parse_mcp_resources(value: object) -> tuple[McpSkillResource, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("mcp_resources must be a list or null")
    resources: list[McpSkillResource] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("mcp_resources entries must be objects")
        uri = _optional_string(item.get("uri"))
        digest = _optional_string(item.get("digest"))
        if uri is None or digest is None:
            raise ValueError("mcp_resources entries require uri and digest")
        size = item.get("size")
        if size is not None and (type(size) is not int or size < 0):
            raise ValueError("mcp_resources size must be a nonnegative integer")
        resources.append(McpSkillResource(uri=uri, digest=digest, size=size))
    return tuple(resources)


__all__ = [
    "build_installed_skill_source",
    "build_mcp_installed_skill_source",
    "build_web_installed_skill_source",
    "compute_skill_content_fingerprint",
    "format_installed_at_display",
    "format_revision_short",
    "format_skill_provenance_details",
    "get_skill_provenance",
    "get_skill_source_sidecar_path",
    "parse_installed_skill_source_payload",
    "read_installed_skill_source",
    "serialize_installed_skill_source_payload",
    "write_installed_skill_source",
]
