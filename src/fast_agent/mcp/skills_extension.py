"""Lightweight SEP-2640 capability checks and strict single-page wire models.

Keep the UI independent of the SDK's server imports. SDK Skill validation runs
per entry in the registry, not on the whole page: a nonconforming URI or
ambiguous skill must not hide valid siblings. Resource sizes must be JSON integers (the
SDK model alone also accepts booleans and numeric strings).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from mcp_types import (
    CacheableResult,
    PaginatedResult,
    Resource,
    ServerCapabilities,
)
from pydantic import BaseModel, ConfigDict, Field

SKILLS_EXTENSION = "io.modelcontextprotocol/skills"


def _extension_settings(capabilities: ServerCapabilities | None) -> Mapping[str, Any] | None:
    if capabilities is None or not isinstance(capabilities.extensions, Mapping):
        return None
    settings = capabilities.extensions.get(SKILLS_EXTENSION)
    return settings if isinstance(settings, Mapping) else None


def server_supports_mcp_skills(capabilities: ServerCapabilities | None) -> bool:
    """Whether the server declared the SEP-2640 MCP Skills extension."""
    return _extension_settings(capabilities) is not None


def server_supports_directory_read(capabilities: ServerCapabilities | None) -> bool:
    """Whether the server declared the optional SEP-2640 directoryRead capability."""
    settings = _extension_settings(capabilities)
    return settings is not None and settings.get("directoryRead") is True


def explicit_ttl_ms(result: CacheableResult) -> int | None:
    """Return ``ttl_ms`` only when explicitly provided by the server (distinguishing ttlMs=0 from omitted)."""
    if "ttl_ms" not in result.model_fields_set:
        return None
    return result.ttl_ms if result.ttl_ms >= 0 else 0


def result_cache_scope(result: CacheableResult) -> Literal["public", "private"]:
    """Return the normalized cache scope for a cacheable MCP skills result."""
    return "public" if result.cache_scope == "public" else "private"


class SkillResource(BaseModel):
    """A content-addressed resource belonging to a skill."""

    model_config = ConfigDict(populate_by_name=True)

    uri: str = Field(alias="uri")
    digest: str = Field(alias="digest")
    size: Annotated[int, Field(strict=True, ge=0)]


class SkillEntry(BaseModel):
    """A skill's metadata and complete or dynamic resource manifest."""

    model_config = ConfigDict(populate_by_name=True)

    uri: str = Field(alias="uri")
    frontmatter: dict[str, Any] = Field(alias="frontmatter")
    resources: list[SkillResource] | Literal["dynamic"] = Field(alias="resources")
    meta: dict[str, Any] | None = Field(default=None, alias="_meta")


class ListSkillsResult(PaginatedResult, CacheableResult):
    """The paginated, cacheable response to ``skills/list``."""

    skills: list[SkillEntry] = Field(alias="skills")
    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


class GetSkillResult(CacheableResult):
    """The response to ``skills/get``."""

    skill: SkillEntry = Field(alias="skill")
    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


class ReadResourceDirectoryResult(PaginatedResult, CacheableResult):
    """The paginated, cacheable response to ``resources/directory/read``."""

    resources: list[Resource] = Field(alias="resources")
    result_type: Literal["complete"] = Field(default="complete", alias="resultType")
