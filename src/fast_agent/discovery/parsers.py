"""Pure document parsers shared by site inspection, nested catalogs and ARD search."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlsplit

from fast_agent.discovery.models import (
    A2A_AGENT_CARD_MEDIA_TYPE,
    AGENT_SKILLS_GZIP_MEDIA_TYPE,
    AGENT_SKILLS_JSON_MEDIA_TYPE,
    AGENT_SKILLS_MARKDOWN_MEDIA_TYPE,
    AGENT_SKILLS_SCHEMA_URI,
    AGENT_SKILLS_ZIP_MEDIA_TYPE,
    AI_CATALOG_LEGACY_MEDIA_TYPE,
    AI_CATALOG_MEDIA_TYPE,
    AI_REGISTRY_MEDIA_TYPE,
    AI_SKILL_LEGACY_MEDIA_TYPE,
    ARD_MANIFEST_MEDIA_TYPE,
    LLMS_TXT_MEDIA_TYPE,
    MCP_SERVER_MEDIA_TYPE,
    OPENAPI_JSON_MEDIA_TYPE,
    ArtifactRef,
    DiscoveredResource,
    DiscoveryDiagnostic,
    DiscoverySourceRef,
    media_type_to_kind,
    normalize_content_media_type,
)
from fast_agent.net import normalize_http_origin
from fast_agent.skills.models import SKILL_NAME_PATTERN

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from fast_agent.discovery.models import (
        AuthHint,
        DigestState,
        DiscoverySourceKind,
        DiscoverySourceMethod,
    )
    from fast_agent.net import FetchedDocument


class UnsupportedSpecVersionError(ValueError):
    """AI Catalog version is absent, malformed or unsupported."""


@dataclass(frozen=True, slots=True)
class ParsedResources:
    resources: tuple[DiscoveredResource, ...] = ()
    diagnostics: tuple[DiscoveryDiagnostic, ...] = ()
    sources: tuple[DiscoverySourceRef, ...] = ()


_AIR_PART = r"(?:[a-zA-Z0-9._~!$&'()*+,;=@/-]|%[0-9a-fA-F]{2})+"
_AIR = re.compile(rf"urn:air:([a-zA-Z0-9.-]+):({_AIR_PART})(?::{_AIR_PART})?")
_DIGEST = re.compile(r"sha256:[a-f0-9]{64}|sha384:[a-f0-9]{96}|sha512:[a-f0-9]{128}")


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def normalized_url(url: str) -> str:
    parts = urlsplit(url)
    return (
        normalize_http_origin(url)
        + (parts.path or "/")
        + ("?" + parts.query if parts.query else "")
    )


def _resolve(base: str, target: object) -> str:
    if not (value := _text(target)):
        raise ValueError("Missing URL.")
    url = urljoin(base, value)
    normalize_http_origin(url)
    return url


def _first_party(url: str | None, site: str) -> bool:
    # Compare actual hosts, not self-declared publisher names or naive suffixes (co.uk).
    if not url:
        return False
    try:
        return normalize_http_origin(url) == normalize_http_origin(site)
    except ValueError:
        return False


def _resolve_remote_template(remote: Mapping[str, Any]) -> str | None:
    template = _text(remote.get("url"))
    if not template:
        return None
    variables = remote.get("variables")
    if not isinstance(variables, dict):
        variables = {}

    def _sub(match: re.Match[str]) -> str:
        spec = variables.get(match[1])
        if isinstance(spec, dict):
            val = _text(spec.get("value")) or _text(spec.get("default"))
            if val:
                return val
        raise ValueError("unbound")

    try:
        resolved = re.sub(r"\{([^{}]+)\}", _sub, template)
        normalize_http_origin(resolved)
        return resolved
    except ValueError:
        return None


def _auth_hint(card: Mapping[str, Any]) -> AuthHint:
    key = False
    oauth = False
    remotes = card.get("remotes")
    for node in [card, *(remotes if isinstance(remotes, list) else [])]:
        if not isinstance(node, dict):
            continue
        for field in ("authentication", "auth", "security", "securitySchemes", "oauth"):
            if not node.get(field):
                continue
            hints = json.dumps(node[field]).lower()
            if field == "oauth" or "oauth" in hints or "openid" in hints:
                return "oauth"
            key = True
        headers = node.get("headers")
        if isinstance(headers, list):
            for h in headers:
                if not isinstance(h, dict):
                    continue
                name_low = _text(h.get("name")).lower()
                desc_low = _text(h.get("description")).lower()
                explicit_optional = h.get("isRequired") is False or h.get("is_required") is False
                required = h.get("isRequired") is True or h.get("is_required") is True
                secret = bool(h.get("isSecret") or h.get("is_secret"))
                if secret or "key" in name_low or name_low == "authorization":
                    if "oauth" in desc_low and not required:
                        oauth = True
                    elif not explicit_optional:
                        key = True
    if oauth:
        return "oauth"
    return "key" if key else "none"


def _skill_entry(entry: Mapping[str, Any]) -> str:
    name = _text(entry.get("name"))
    description = _text(entry.get("description"))
    if not SKILL_NAME_PATTERN.fullmatch(name) or "--" in name or not 1 <= len(description) <= 1024:
        raise ValueError("Invalid skill name or description.")
    if not _DIGEST.fullmatch(_text(entry.get("digest")).lower()):
        raise ValueError("Skill requires a valid sha256, sha384 or sha512 digest.")
    artifact_type = _text(entry.get("type"))
    if artifact_type == "skill-md":
        return AGENT_SKILLS_MARKDOWN_MEDIA_TYPE
    if artifact_type == "archive":
        path = urlsplit(_text(entry.get("url"))).path.lower()
        return (
            AGENT_SKILLS_GZIP_MEDIA_TYPE
            if path.endswith((".tar", ".gz", ".tgz"))
            else AGENT_SKILLS_ZIP_MEDIA_TYPE
        )
    if media_type_to_kind(artifact_type) != "skill" or artifact_type == AI_SKILL_LEGACY_MEDIA_TYPE:
        raise ValueError("Unsupported Agent Skills entry type.")
    return artifact_type


def _entry(
    entry: Mapping[str, Any],
    source: DiscoverySourceRef,
    site: str,
    *,
    referral: bool = False,
    card: Mapping[str, Any] | None = None,
) -> DiscoveredResource:
    identifier = _text(entry.get("identifier"))
    air = _AIR.fullmatch(identifier)
    raw_type = _text(entry.get("type")) or _text(entry.get("mediaType"))
    name = _text(entry.get("displayName"))
    if source.kind in {"ard_manifest", "jsonld"} and not (
        air and name and re.fullmatch(r"[^\s/]+/[^\s/]+", normalize_content_media_type(raw_type))
    ):
        raise ValueError("ARD requires an AIR URN identifier, displayName and media type.")
    if referral:
        raw_type = AI_REGISTRY_MEDIA_TYPE
    expected_name = None
    if source.kind == "agent_skills":
        raw_type = _skill_entry(entry)
        expected_name = name = _text(entry.get("name"))
        if "url" not in entry:
            raise ValueError("Skill requires a URL.")
    media = normalize_content_media_type(raw_type)
    kind = media_type_to_kind(media)
    partial = (
        source.kind == "ard_search"
        and not referral
        and identifier
        and "url" not in entry
        and "data" not in entry
    )
    if not partial and ("url" in entry) == ("data" in entry):
        raise ValueError("Expected exactly one of url or data.")
    url = _resolve(source.document_url, entry["url"]) if "url" in entry else None
    data = entry.get("data")
    if "data" in entry and not isinstance(data, dict):
        if source.kind not in {"ai_catalog", "ard_search"} or kind in {
            "mcp",
            "a2a",
            "registry",
            "catalog",
        }:
            raise ValueError("Inline data must be an object.")
        data = {"value": data}
    info = card or data or {}
    if kind == "registry" and data is not None:
        url = _resolve(source.document_url, data.get("url"))
    metadata = entry.get("metadata")
    if not isinstance(metadata, dict):
        metadata = None
    digest_value = entry.get("digest")
    if media == AI_SKILL_LEGACY_MEDIA_TYPE and metadata and "digest" not in entry:
        digest_value = metadata.get("digest")
    state: DigestState = "none"
    digest = None
    if digest_value is not None or "digest" in entry:
        digest = _text(digest_value).lower()
        state = "present" if _DIGEST.fullmatch(digest) and data is None else "invalid"
    fallback = air[2] if air else identifier.rstrip("/").rsplit(":", 1)[-1].rsplit("/", 1)[-1]
    name = (
        name
        or _text(entry.get("name"))
        or _text(info.get("title"))
        or _text(info.get("name"))
        or fallback
        or url
        or media
    )
    version = _text(entry.get("version")) or _text(info.get("version")) or None
    score = entry.get("score")
    target = url
    resolved_endpoint: str | None = None
    if kind in {"mcp", "a2a"}:
        # Cards can be hosted on-site but point at a different service.
        if card_url := _text(info.get("url")):
            resolved_endpoint = card_url
        endpoints = info.get("remotes" if kind == "mcp" else "supportedInterfaces")
        if isinstance(endpoints, list):
            available = [r for r in endpoints if isinstance(r, dict) and _text(r.get("url"))]
            if available:
                selected = next(
                    (r for r in available if _text(r.get("type")).lower() == "streamable-http"),
                    available[0],
                )
                resolved_endpoint = _resolve_remote_template(selected) or _text(selected["url"])
        if resolved_endpoint:
            target = resolved_endpoint
            try:
                normalize_http_origin(resolved_endpoint)
                metadata = {**(metadata or {}), "endpoint_url": resolved_endpoint}
            except ValueError:
                pass
    identity = identifier or url or json.dumps(data, sort_keys=True)
    key = json.dumps([kind, identity, version]).encode()
    diagnostics = ()
    if state == "invalid":
        diagnostics = (
            DiscoveryDiagnostic(
                "warning",
                "invalid_digest",
                f"{name}: malformed or unverifiable inline digest.",
                url or source.document_url,
            ),
        )
    return DiscoveredResource(
        resource_id=hashlib.sha256(key).hexdigest()[:24],
        name=name,
        kind=kind,
        description=_text(entry.get("description")) or _text(info.get("description")),
        artifact=ArtifactRef(url, data, media, raw_type, digest, expected_name, referral),
        sources=(source,),
        fetch_origin=source.document_url,
        identifier=identifier or None,
        version=version,
        publisher=_text(entry.get("publisher"))
        or _text((metadata or {}).get("publisher"))
        or (air[1] if air else None),
        score=float(score) if isinstance(score, (int, float)) and math.isfinite(score) else None,
        is_referral=referral,
        first_party=_first_party(target, site),
        auth_hint=_auth_hint(info) if kind in {"mcp", "a2a"} else "none",
        digest_state=state,
        metadata=metadata,
        diagnostics=diagnostics,
    )


def parse_entries(
    payload: Mapping[str, Any], source: DiscoverySourceRef, *, site: str, referrals: bool = False
) -> ParsedResources:
    """Parse one advertised source, preserving valid siblings of invalid entries."""
    field = "entries"
    if source.kind == "ai_catalog":
        version = str(payload.get("specVersion", "")).strip()
        if not re.fullmatch(r"[01]\.[0-9]+", version):
            raise UnsupportedSpecVersionError(
                f"Unsupported AI Catalog specVersion '{version}'; expected 0.x or 1.x."
            )
    elif source.kind == "agent_skills":
        if payload.get("$schema") != AGENT_SKILLS_SCHEMA_URI:
            raise ValueError(f"Agent Skills index must declare {AGENT_SKILLS_SCHEMA_URI}.")
        field = "skills"
    elif source.kind == "ard_search":
        field = "referrals" if referrals else "results"
    entries = payload.get(field, [] if referrals else None)
    if not isinstance(entries, list):
        raise ValueError(f"{source.title} requires a {field} array.")
    host = payload.get("host")
    if source.kind != "ard_search":
        title = _text(host.get("displayName")) if isinstance(host, dict) else ""
        source = replace(source, title=title or _text(payload.get("name")) or source.title)
    items = []
    diagnostics = []
    for index, entry in enumerate(entries, 1):
        try:
            if not isinstance(entry, dict):
                raise ValueError("Expected a JSON object.")
            item = _entry(entry, source, site, referral=referrals)
            items.append(item)
            diagnostics.extend(item.diagnostics)
        except (ValueError, OverflowError) as exc:
            diagnostics.append(
                DiscoveryDiagnostic(
                    "warning",
                    "invalid_entry",
                    f"{source.title} {field}[{index}]: {exc}",
                    source.document_url,
                )
            )
    return ParsedResources(tuple(items), tuple(diagnostics), (source,))


def registry_resource(url: str, source: DiscoverySourceRef, site: str) -> DiscoveredResource:
    item = _entry({"type": AI_REGISTRY_MEDIA_TYPE, "url": url, "name": source.title}, source, site)
    return replace(item, artifact=replace(item.artifact, is_search_endpoint=True))


def _split_header(value: str, delimiter: str) -> Iterable[str]:
    start = 0
    end = ""
    escaped = False
    for index, ch in enumerate(value):
        if escaped:
            escaped = False
        elif end:
            if ch == end:
                end = ""
            elif ch == "\\" and end == '"':
                escaped = True
        elif ch in '<"':
            end = ">" if ch == "<" else ch
        elif ch == delimiter:
            yield value[start:index].strip()
            start = index + 1
    yield value[start:].strip()


def _links(
    base: str, href: str, rel: str, method: DiscoverySourceMethod
) -> Iterable[DiscoverySourceRef]:
    if not href:
        return
    for token in rel.lower().split():
        if token == "ard":
            yield DiscoverySourceRef(
                "ard_manifest", method, _resolve(base, href), "ARD Manifest", "page"
            )
        elif token == "ai-catalog":
            yield DiscoverySourceRef(
                "ai_catalog", method, _resolve(base, href), "AI Catalog", "page"
            )


def parse_link_header(
    value: str, base: str, *, diagnostics: list[DiscoveryDiagnostic] | None = None
) -> Iterable[DiscoverySourceRef]:
    for segment in _split_header(value, ","):
        target, sep, params = segment.partition(">")
        if not sep or not target.startswith("<"):
            continue
        for param in _split_header(params, ";"):
            key, _, rel = param.partition("=")
            if key.strip().lower() == "rel":
                try:
                    yield from _links(
                        base, target[1:], rel.strip().strip('"').strip("'"), "link_header"
                    )
                except ValueError as exc:
                    if diagnostics is None:
                        raise
                    diagnostics.append(
                        DiscoveryDiagnostic("warning", "invalid_link", str(exc), base)
                    )


class _PageParser(HTMLParser):
    def __init__(self, base: str):
        super().__init__()
        self.base = base
        self.links: list[DiscoverySourceRef] = []
        self.entries: list[dict[str, Any]] = []
        self.errors: list[DiscoveryDiagnostic] = []
        self.jsonld = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "link":
            try:
                self.links.extend(
                    _links(
                        self.base, values.get("href") or "", values.get("rel") or "", "html_link"
                    )
                )
            except ValueError as exc:
                self.errors.append(
                    DiscoveryDiagnostic("warning", "invalid_link", str(exc), self.base)
                )
        elif tag == "script":
            self.jsonld = normalize_content_media_type(values.get("type")) == "application/ld+json"

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self.jsonld = False

    def handle_data(self, data: str) -> None:
        if self.jsonld:
            try:
                self._extract(json.loads(data))
            except (ValueError, RecursionError) as exc:
                self.errors.append(
                    DiscoveryDiagnostic("warning", "invalid_jsonld", str(exc), self.base)
                )

    def _extract(self, node: object) -> None:
        if isinstance(node, list):
            for item in node:
                self._extract(item)
        elif isinstance(node, dict):
            self._extract(node.get("@graph"))
            if _text(node.get("identifier")).startswith("urn:air:"):
                self.entries.append(node)


def parse_page(
    document: FetchedDocument, site: str
) -> tuple[tuple[DiscoverySourceRef, ...], ParsedResources]:
    parser = _PageParser(document.url)
    parser.links.extend(
        parse_link_header(document.headers.get("link", ""), document.url, diagnostics=parser.errors)
    )
    if "html" in document.content_type.lower() or document.body.lstrip().startswith(b"<"):
        parser.feed(document.body.decode(errors="replace"))
        parser.close()
    result = ParsedResources()
    if parser.entries:
        source = DiscoverySourceRef(
            "jsonld", "inline_jsonld", document.url, "Embedded JSON-LD", "page"
        )
        result = parse_entries({"entries": parser.entries}, source, site=site)
    links = list(dict.fromkeys(parser.links))
    # HTTP advertisements precede HTML; all ARD links, first AI Catalog.
    ard = [link for link in links if link.kind == "ard_manifest"]
    ai = [link for link in links if link.kind == "ai_catalog"]
    return tuple(ard + ai[:1]), replace(
        result, diagnostics=result.diagnostics + tuple(parser.errors)
    )


def document_object(body: bytes) -> dict[str, Any]:
    payload = json.loads(body)
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    return payload


def catalog_kind(payload: Mapping[str, Any], media: str, path: str) -> DiscoverySourceKind | None:
    if (
        payload.get("$schema") == AGENT_SKILLS_SCHEMA_URI
        or (
            "skills" in payload
            and "$schema" in payload
            and not ("url" in payload or "supportedInterfaces" in payload)
        )
        or path.endswith("/.well-known/agent-skills/index.json")
    ):
        return "agent_skills"
    if media == ARD_MANIFEST_MEDIA_TYPE or path.endswith("/.well-known/ard.json"):
        return "ard_manifest"
    if media in {AI_CATALOG_MEDIA_TYPE, AI_CATALOG_LEGACY_MEDIA_TYPE} or path.endswith(
        "/.well-known/ai-catalog.json"
    ):
        return "ai_catalog"
    if "entries" in payload:
        return (
            "ai_catalog"
            if "specVersion" in payload
            and not (media == "application/ld+json" or "@context" in payload)
            else "ard_manifest"
        )
    return None


def parse_direct(
    document: FetchedDocument, site: str, *, expected: DiscoverySourceRef | None = None
) -> ParsedResources:
    from fast_agent.mcp.server_card import MCP_SERVER_CARD_V1_SCHEMA_URI
    from fast_agent.skills.registry import SkillRegistry
    from fast_agent.skills.web_artifacts import SKILL_ARCHIVE_MEDIA_TYPES

    path = urlsplit(document.url).path.lower()
    media = normalize_content_media_type(document.content_type)
    kind = media_type_to_kind(media)
    hint = expected.kind if expected else None
    source_kind: DiscoverySourceKind = "direct"
    title = ""
    info: dict[str, Any] = {}
    if hint == "llms_txt" or path.endswith("/llms.txt") or media == LLMS_TXT_MEDIA_TYPE:
        if "html" in media or not document.body.strip():
            raise ValueError("Expected a nonempty llms.txt document.")
        source_kind, title, media = "llms_txt", "llms.txt", LLMS_TXT_MEDIA_TYPE
    elif media in SKILL_ARCHIVE_MEDIA_TYPES:
        media = (
            AGENT_SKILLS_ZIP_MEDIA_TYPE
            if "zip" in media and "gzip" not in media
            else AGENT_SKILLS_GZIP_MEDIA_TYPE
        )
        title = "Agent Skills archive"
    elif (
        media in {AGENT_SKILLS_MARKDOWN_MEDIA_TYPE, AI_SKILL_LEGACY_MEDIA_TYPE}
        or path.endswith("/skill.md")
        or document.body.startswith(b"---")
    ):
        skill, error = SkillRegistry.parse_manifest_text(document.body.decode("utf-8"))
        if skill is None:
            if expected or kind == "skill" or path.endswith("/skill.md"):
                raise ValueError(f"Invalid SKILL.md: {error}")
            return ParsedResources()
        title, media = skill.name, AGENT_SKILLS_MARKDOWN_MEDIA_TYPE
        info = {"name": title, "description": skill.description}
    elif (
        hint or "json" in media or path.endswith(".json") or document.body.lstrip().startswith(b"{")
    ):
        info = document_object(document.body)
        catalog = catalog_kind(info, media, path)
        if not hint and catalog:
            source = DiscoverySourceRef(
                catalog,
                "direct",
                document.url,
                {
                    "ard_manifest": "ARD Manifest",
                    "ai_catalog": "AI Catalog",
                    "agent_skills": "Agent Skills v0.2",
                }[catalog],
                "page",
            )
            return parse_entries(info, source, site=site)
        if (
            hint == "mcp_card"
            or kind == "mcp"
            or path.endswith("/.well-known/mcp/server-card.json")
            or info.get("$schema") == MCP_SERVER_CARD_V1_SCHEMA_URI
            or isinstance(info.get("remotes"), list)
        ):
            if "$schema" in info and info["$schema"] != MCP_SERVER_CARD_V1_SCHEMA_URI:
                raise ValueError("Unsupported MCP Server Card $schema.")
            remotes = info.get("remotes")
            if not (
                (
                    isinstance(remotes, list)
                    and any(isinstance(r, dict) and _text(r.get("url")) for r in remotes)
                )
                or ("$schema" not in info and _text(info.get("url")))
            ):
                raise ValueError("MCP Server Card missing remotes.")
            source_kind, title, media = "mcp_card", "MCP Server Card", MCP_SERVER_MEDIA_TYPE
        elif media == AGENT_SKILLS_JSON_MEDIA_TYPE:
            if not (info.get("url") or info.get("artifactUrl")):
                raise ValueError("Skill descriptor missing artifact URL.")
            title = "Agent Skills descriptor"
        elif "openapi" in info or "swagger" in info or media == OPENAPI_JSON_MEDIA_TYPE:
            title, media = "OpenAPI", OPENAPI_JSON_MEDIA_TYPE
            info = info["info"] if isinstance(info.get("info"), dict) else {}
        elif (
            hint == "a2a_card"
            or kind == "a2a"
            or path.endswith("/.well-known/agent-card.json")
            or (info.get("name") and (info.get("url") or info.get("supportedInterfaces")))
        ):
            if not _text(info.get("name")):
                raise ValueError("Agent Card missing name.")
            source_kind, title, media = "a2a_card", "A2A Agent Card", A2A_AGENT_CARD_MEDIA_TYPE
    if hint is not None and hint != source_kind:
        raise ValueError(f"Expected {hint}, got {media or 'unrecognized content'}.")
    if not title:
        return ParsedResources()
    source = expected or DiscoverySourceRef(source_kind, "direct", document.url, title, "page")
    name = _text(info.get("title")) or _text(info.get("name")) or title
    if source_kind == "mcp_card":
        items = _expand_mcp_card_items(
            info, document_url=document.requested_url, name=name, source=source, site=site
        )
        return ParsedResources(items, sources=(source,))
    item = _entry(
        {"type": media, "url": document.url, "displayName": name}, source, site, card=info
    )
    return ParsedResources((item,), sources=(source,))


def _expand_mcp_card_items(
    info: Mapping[str, Any],
    *,
    document_url: str,
    name: str,
    source: DiscoverySourceRef,
    site: str,
) -> tuple[DiscoveredResource, ...]:
    from fast_agent.cli.commands.url_parser import generate_server_name

    def primary_card(
        card: Mapping[str, Any], urls: tuple[str, ...], count: int = 1
    ) -> DiscoveredResource:
        item = _entry(
            {
                "type": MCP_SERVER_MEDIA_TYPE,
                "url": document_url,
                "displayName": name,
                "metadata": {"remote_count": count} if count > 1 else None,
            },
            source,
            site,
            card=card,
        )
        # Retain the document URL for digest and redirect checks, but never
        # reselect a different remote group when fetching the card to connect.
        return replace(item, artifact=replace(item.artifact, remote_urls=urls))

    remotes = info.get("remotes")
    if not isinstance(remotes, list):
        return (primary_card(info, (_text(info.get("url")),)),)
    resolved_pairs: list[tuple[str, dict[str, Any]]] = []
    for remote in remotes:
        if isinstance(remote, dict) and (url := _resolve_remote_template(remote)):
            resolved_pairs.append((url, remote))
    # Group dual-transport remotes (streamable-http + sse on the same origin) as one server,
    # while splitting distinct origins or multiple same-transport endpoints into separate items.
    origin_types: dict[str, list[str]] = {}
    for url, r in resolved_pairs:
        origin = normalize_http_origin(url)
        origin_types.setdefault(origin, []).append(
            _text(r.get("type")).lower() or "streamable-http"
        )
    dual_origins = {
        origin
        for origin, types in origin_types.items()
        if len(types) == len(set(types)) and set(types) <= {"streamable-http", "sse"}
    }
    groups: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for url, r in resolved_pairs:
        origin = normalize_http_origin(url)
        gkey = f"origin:{origin}" if origin in dual_origins else f"url:{normalized_url(url)}"
        groups.setdefault(gkey, []).append((url, r))
    if len(groups) <= 1:
        return (primary_card(info, tuple(url for url, _ in resolved_pairs)),)
    group_list = list(groups.values())
    all_hosts = [urlsplit(pairs[0][0]).hostname or "" for pairs in group_list]
    host_counts = {h: all_hosts.count(h) for h in set(all_hosts)}
    out: list[DiscoveredResource] = []
    for idx, pairs in enumerate(group_list):
        group_remotes = [r for _, r in pairs]
        primary_pair = next(
            ((u, r) for u, r in pairs if _text(r.get("type")).lower() == "streamable-http"),
            pairs[0],
        )
        endpoint_url, primary_remote = primary_pair
        if idx == 0:
            out.append(
                primary_card(
                    {**info, "remotes": group_remotes},
                    tuple(url for url, _ in pairs),
                    len(group_list),
                )
            )
            continue
        parsed_ep = urlsplit(endpoint_url)
        host = parsed_ep.hostname or endpoint_url
        path_part = parsed_ep.path.rstrip("/")
        r_title = _text(primary_remote.get("title")) or _text(primary_remote.get("name"))
        if not r_title:
            r_title = host if host_counts.get(host, 0) == 1 else f"{host}{path_part}"
        r_desc = _text(primary_remote.get("description"))
        sub_card = {k: v for k, v in info.items() if k != "remotes"}
        sub_card["remotes"] = group_remotes
        sub_card["name"] = generate_server_name(endpoint_url)
        sub_card["title"] = r_title
        if r_desc:
            sub_card["description"] = r_desc
        else:
            sub_card.pop("description", None)
        sub_item = _entry(
            {
                "type": "application/mcp+json",
                "url": endpoint_url,
                "displayName": r_title,
                "description": r_desc,
                "metadata": {
                    "parent_card_url": document_url,
                    "parent_card_name": name,
                },
            },
            source,
            site,
            card=sub_card,
        )
        out.append(replace(sub_item, artifact=replace(sub_item.artifact, inline_data=sub_card)))
    return tuple(out)


def _merge(left: DiscoveredResource, right: DiscoveredResource) -> DiscoveredResource:
    a, b = left.artifact, right.artifact
    diagnostics = left.diagnostics + right.diagnostics
    if not a.url or not b.url or normalized_url(a.url) != normalized_url(b.url):
        # Never transfer a digest between distinct artifact URLs.
        winner = (
            right
            if (right.is_actionable, bool(b.digest), bool(b.expected_name))
            > (left.is_actionable, bool(a.digest), bool(a.expected_name))
            else left
        )
    else:
        conflict = (
            a.digest
            and b.digest
            and a.digest != b.digest
            and a.digest.partition(":")[0] == b.digest.partition(":")[0]
        ) or (a.expected_name and b.expected_name and a.expected_name != b.expected_name)
        if a.digest and b.digest and a.digest != b.digest:
            diagnostics += (
                DiscoveryDiagnostic(
                    "warning",
                    "conflicting_digests",
                    f"Conflicting digests advertised for {a.url}",
                    a.url,
                ),
            )
        rank = {"none": 0, "present": 1, "verified": 2, "invalid": 3}
        strict = max(
            (left, right), key=lambda r: (rank[r.digest_state], len(r.artifact.digest or ""))
        )
        # A probed card is more specific than a catalog URL, including
        # legacy application/mcp+json entries interpreted as direct endpoints.
        artifact = replace(
            b if a.remote_urls is None and b.remote_urls is not None else a,
            digest=strict.artifact.digest,
            expected_name=a.expected_name or b.expected_name,
        )
        merged_meta = {**(left.metadata or {}), **(right.metadata or {})} or None
        right_has_card_detail = any(
            s.kind in {"mcp_card", "a2a_card"} for s in right.sources
        ) and not any(s.kind in {"mcp_card", "a2a_card"} for s in left.sources)
        desc = (
            (right.description or left.description)
            if right_has_card_detail
            else (left.description or right.description)
        )
        winner = replace(
            left,
            artifact=artifact,
            digest_state="invalid" if conflict else strict.digest_state,
            identifier=left.identifier or right.identifier,
            version=left.version or right.version,
            description=desc,
            first_party=left.first_party and right.first_party,
            auth_hint=left.auth_hint if left.auth_hint != "none" else right.auth_hint,
            metadata=merged_meta,
        )
    merged_winner_meta = {
        **(left.metadata or {}),
        **(right.metadata or {}),
        **(winner.metadata or {}),
    } or None
    return replace(
        winner,
        metadata=merged_winner_meta,
        sources=tuple(dict.fromkeys(left.sources + right.sources)),
        diagnostics=tuple(dict.fromkeys(diagnostics)),
    )


def coalesce_resources(resources: Iterable[DiscoveredResource]) -> tuple[DiscoveredResource, ...]:
    """Join by canonical identity or artifact URL, retaining all advertising sources."""
    groups: dict[int, DiscoveredResource] = {}
    aliases: dict[tuple[str, ...], int] = {}
    redirects: dict[int, int] = {}
    for index, item in enumerate(resources):
        keys: list[tuple[str, ...]] = []
        if item.identifier:
            keys.append((item.kind, item.identifier, item.version or ""))
        if item.artifact.url:
            keys.append((item.kind, normalized_url(item.artifact.url)))
        matches = set()
        for key in keys:
            if key in aliases:
                group = aliases[key]
                while group in redirects:
                    group = redirects[group]
                matches.add(group)
        primary = min(matches, default=index)
        for group in sorted(matches, reverse=True):
            item = _merge(groups.pop(group), item)
            if primary != group:
                redirects[group] = primary
        groups[primary] = item
        for key in keys:
            aliases[key] = primary
    return label_versions(groups[i] for i in sorted(groups))


def label_versions(resources: Iterable[DiscoveredResource]) -> tuple[DiscoveredResource, ...]:
    items = tuple(resources)
    versions: dict[str, set[str]] = {}
    for item in items:
        if item.identifier and item.version:
            versions.setdefault(item.identifier, set()).add(item.version)
    return tuple(
        replace(item, name=f"{item.name} ({item.version})")
        if item.identifier and item.version and len(versions[item.identifier]) > 1
        else item
        for item in items
    )
