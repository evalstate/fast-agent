"""Build detached MCP definitions. Never execute a launcher or resolve DNS."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from fast_agent.mcp.common import SEP
from fast_agent.mcp.connect_targets import (
    build_server_config_from_target,
    connect_env_name,
    display_mcp_endpoint,
    normalize_connect_target_text,
)
from fast_agent.net import (
    NetworkPolicyError,
    OutboundNetworkPolicy,
    normalize_http_origin,
    validate_http_target,
)
from fast_agent.utils.text import sanitize_display_text

if TYPE_CHECKING:
    from fast_agent.config import MCPServerSettings

type EntryKind = Literal["http", "npx", "uvx"]
ENTRY_KINDS: tuple[EntryKind, ...] = ("http", "npx", "uvx")


def clean_description(value: str | None) -> str:
    return " ".join(sanitize_display_text(value or "").split())


def validate_description(value: str) -> str:
    text = clean_description(value)
    if len(text) > 512:
        raise ValueError("Use at most 512 characters for a server description.")
    return text


def validate_server_key(key: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,47}", key) or SEP in key:
        raise ValueError("Use 1–48 letters, digits, dots, hyphens or single underscores.")


@dataclass(frozen=True, slots=True)
class McpEnvBinding:
    """One explicit environment reference. Never store its resolved value here."""

    section: Literal["headers", "env"]
    name: str
    variable: str
    bearer: bool = False

    @classmethod
    def parse(cls, kind: EntryKind, text: str) -> McpEnvBinding | None:
        text = text.strip()
        if not text:
            return None
        if kind == "http":
            from fast_agent.mcp.server_card import is_safe_header_name

            name, separator, value = text.partition(":")
            name, value = (name.strip(), value.strip()) if separator else ("Authorization", text)
            bearer = value.casefold().startswith("bearer ")
            variable = connect_env_name(value, allow_bearer=True)
            if not variable or not is_safe_header_name(name):
                raise ValueError("Use ${TOKEN} for Bearer or X-API-Key: ${KEY}, not a literal.")
            return cls("headers", name, variable, bearer=bearer or not separator)

        name, separator, value = text.partition("=")
        variable = connect_env_name(value.strip() if separator else text)
        if not variable or (
            separator and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name.strip())
        ):
            raise ValueError("Use NAME=${VARIABLE} or ${VARIABLE}, not a literal.")
        return cls("env", name.strip() if separator else variable, variable)

    @property
    def template(self) -> str:
        return ("Bearer " if self.bearer else "") + "${" + self.variable + "}"

    def __str__(self) -> str:
        separator = ": " if self.section == "headers" else "="
        return self.name + separator + self.template

    def resolve(self) -> str:
        value = os.getenv(self.variable)
        if not value:
            raise ValueError(f"Set {self.variable} in the environment before saving.")
        if self.section == "headers" and (
            not value.isascii()
            or not value.isprintable()
            or value.strip() != value
            or (self.bearer and " " in value)
        ):
            raise ValueError(f"{self.variable} does not contain a valid HTTP header value.")
        return ("Bearer " if self.bearer else "") + value


@dataclass(frozen=True, slots=True)
class McpServerDraft:
    """The fields a user can enter. This is NOT the model-visible config snapshot."""

    key: str = ""
    kind: EntryKind = "http"
    target: str = field(default="", repr=False)
    description: str = ""
    from_card: bool = False
    binding: McpEnvBinding | None = None

    def build(self, *, name: str, defaults: dict[str, object]) -> MCPServerSettings:
        from fast_agent.config import MCPServerSettings

        value = self.target.strip()
        if not value or not value.isprintable() or len(value) > 4096:
            raise ValueError("Enter a single-line URL or package (up to 4096 characters).")
        description = validate_description(self.description)
        options = {**defaults, "description": description or None, "load_on_start": False}
        if self.binding:
            if (self.kind == "http") != (self.binding.section == "headers"):
                raise ValueError("Choose an HTTP header or a package environment variable.")
            options[self.binding.section] = {self.binding.name: self.binding.resolve()}
        if self.kind == "http":
            # This is an endpoint, not a /connect shorthand. Preserve paths exactly.
            if any(ch.isspace() or ch in "?#\\{}" for ch in value):
                raise ValueError("Use an HTTP(S) endpoint without query, fragment or variables.")
            normalize_http_origin(value)
            if self.from_card:
                try:
                    validate_http_target(value, policy=OutboundNetworkPolicy())
                except NetworkPolicyError as exc:
                    raise ValueError("Server Cards require a public HTTPS endpoint.") from exc
                options["disallow_private_networks"] = True
            return MCPServerSettings.model_validate(
                dict(options, name=name, transport="http", url=value, preserve_url_path=True)
            )
        if self.kind not in ("npx", "uvx"):
            raise ValueError("Choose HTTP, npx or uvx.")
        if "${" in value:
            raise ValueError("Use the Environment field, not package arguments, for ${VARIABLE}.")
        parsed = normalize_connect_target_text(
            f"{self.kind} {value}", server_name=name, syntax="posix"
        )
        args = parsed.args
        if self.kind == "npx" and args[0] in ("-y", "--yes"):
            args = args[1:]
        if not args or not args[0] or args[0].startswith("-"):
            raise ValueError("Enter the package name followed by optional arguments.")
        return build_server_config_from_target(parsed, overrides=options).settings


def runtime_target(config: MCPServerSettings) -> str:
    """Only prefill ad-hoc targets whose connection can be saved without hidden arguments."""
    if config.management != "client":
        return ""
    if config.transport == "http" and config.url:
        url = config.url
        if not url.isprintable() or any(ch.isspace() or ch in "?#\\{}" for ch in url):
            return ""
        try:
            normalize_http_origin(url)
        except ValueError:
            return ""
        # Never prefill a path the inspector would mask.
        endpoint = display_mcp_endpoint(url)
        return url if endpoint and endpoint.casefold() == url.casefold() else ""
    if config.command not in ("npx", "uvx") or not config.args:
        return ""
    args = config.args
    if config.command == "npx" and args[0] in ("-y", "--yes"):
        args = args[1:]
    # An arbitrary argv can contain credentials in any position. Don't guess, or
    # silently drop arguments and persist a command different from the one in use.
    if len(args) != 1 or not re.fullmatch(
        r"(?:@[a-zA-Z0-9_.-]+/)?[a-zA-Z0-9][a-zA-Z0-9_.-]*(?:@[a-zA-Z0-9_.+-]+)?", args[0]
    ):
        return ""
    return " ".join(config.args)


def draft_from_card(text: str) -> McpServerDraft:
    """Pre-fill a reviewable remote from pasted JSON. Never follow a catalog link."""
    from fast_agent.discovery.models import DiscoverySourceRef
    from fast_agent.discovery.parsers import document_object, parse_entries
    from fast_agent.mcp.server_card import resolve_mcp_server_card

    payload = text.encode()
    if len(payload) > 64 * 1024:
        raise ValueError("Paste a single Server Card or inline entry, up to 64 KiB.")
    try:
        data = document_object(payload)
        if "remotes" in data:
            card = data
            title = card.get("title")
            description = card.get("description")
        else:
            catalog = data if "entries" in data else {"specVersion": "1.0", "entries": [data]}
            source = DiscoverySourceRef("ai_catalog", "direct", "", "Pasted catalog")
            parsed = parse_entries(catalog, source, site="")
            if parsed.diagnostics or len(parsed.resources) != 1:
                raise ValueError
            item = parsed.resources[0]
            if item.kind != "mcp" or not item.artifact.inline_data:
                raise ValueError
            card = item.artifact.inline_data
            title = item.name
            description = item.description
        if "remotes" not in card:
            raise ValueError
        remote = resolve_mcp_server_card(card, policy=OutboundNetworkPolicy())
        if remote.transport != "http" or remote.settings.headers:
            raise ValueError
    except (ValueError, RecursionError, NetworkPolicyError) as exc:
        raise ValueError(
            "Paste one public HTTPS Server Card without headers, or use /discover for catalogs."
        ) from exc

    label = title if isinstance(title, str) and title.strip() else remote.server_name
    key = re.sub(r"[^a-zA-Z0-9]+", "-", label).strip("-").lower()[:48]
    description = validate_description(description) if isinstance(description, str) else ""
    draft = McpServerDraft(key, "http", remote.endpoint_url, description, from_card=True)
    draft.build(name=key, defaults={})
    return draft
