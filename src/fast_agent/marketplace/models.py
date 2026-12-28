"""Shared marketplace pydantic models."""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

EntryModelT = TypeVar("EntryModelT")


class MarketplaceEntryFieldsModel(BaseModel):
    name: str | None = None
    description: str | None = None
    kind: str | None = None
    repo_url: str | None = Field(default=None, alias="repo")
    repo_ref: str | None = None
    repo_path: str | None = None
    source_url: str | None = None
    bundle_name: str | None = None

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class MarketplacePayloadBaseModel(BaseModel, Generic[EntryModelT]):
    entries: list[EntryModelT] = Field(default_factory=list)

    model_config = ConfigDict(extra="ignore")

    @staticmethod
    def extract_entries(payload: Any) -> list[dict[str, Any]]:
        raise NotImplementedError

    @model_validator(mode="before")
    @classmethod
    def _normalize_payload(cls, data: Any, info: ValidationInfo) -> Any:
        return marketplace_fetch.normalize_marketplace_payload(
            data,
            info,
            extract_entries=cls.extract_entries,
        )


from fast_agent.marketplace import fetch as marketplace_fetch  # noqa: E402
