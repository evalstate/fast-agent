"""Command handler for `/discover`, `/mcp discover`, and `/skills discover`."""

from __future__ import annotations

import inspect
import json
import re
from contextlib import suppress
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

from fast_agent.commands.renderers.discover_markdown import (
    is_mcp_card,
    render_discover_allow_markdown,
    render_discover_help_markdown,
    render_discover_tools_status_markdown,
    render_discovery_snapshot_markdown,
)
from fast_agent.commands.results import CommandOutcome
from fast_agent.config.discovery import (
    DEFAULT_DISCOVERY_PRESETS,
    normalize_private_origin,
    normalize_registry_search_url,
    persist_discovery_private_origins,
    persist_discovery_tools_enabled,
    resolve_discovery_config_path,
    resolve_effective_discovery_settings,
)
from fast_agent.core.exceptions import ConfigFileError
from fast_agent.discovery.options import normalize_explicit_registry, parse_discover_arguments

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from fast_agent.commands.context import CommandContext
    from fast_agent.config.discovery import EffectiveDiscoverySettings
    from fast_agent.config.settings import Settings
    from fast_agent.discovery.models import (
        DiscoverCommandOptions,
        DiscoveredResource,
        ResourceKind,
    )
    from fast_agent.net import CallerAuthority, OutboundNetworkPolicy, PrivateOriginNotice
    from fast_agent.skills.web_artifacts import LoadedWebSkill
    from fast_agent.ui.live.discovery_sheet import DiscoverySheet

_RIGHT_INFO = "discover"
_INTERACTIVE_ONLY = (
    "`/discover {what}` changes persistent settings and is only available to an interactive "
    "user in the terminal; edit the `discovery:` section of fastagent.config.yaml instead."
)
_TOOL_COUNT = re.compile(r"(\d+)\s+tools?\b")
_CALLBACK_URI = re.compile(r"http://(?:127\.0\.0\.1|localhost):\d+/[^\s)]*")

_SESSION_DISCLOSED_ORIGINS: set[str] = set()
"""Third-party registry origins the user already agreed to query in this process."""


def _error(message: str) -> CommandOutcome:
    outcome = CommandOutcome()
    outcome.add_message(message, channel="error", right_info=_RIGHT_INFO)
    return outcome


def _markdown(text: str) -> CommandOutcome:
    outcome = CommandOutcome()
    outcome.add_message(text, right_info=_RIGHT_INFO, render_markdown=True)
    return outcome


def _iter_agents(ctx: CommandContext, manager: Any) -> Iterable[object]:
    seen: set[int] = set()
    for provider in (ctx.agent_provider, manager):
        registered = getattr(provider, "registered_agents", None)
        if not callable(registered):
            continue
        with suppress(Exception):
            for agent in dict(registered()).values():
                if id(agent) not in seen:
                    seen.add(id(agent))
                    yield agent


async def _handle_tools(
    ctx: CommandContext,
    options: DiscoverCommandOptions,
    *,
    settings: Settings,
    authority: CallerAuthority,
    manager: Any,
) -> CommandOutcome:
    from fast_agent.discovery.tools import DISCOVERY_TOOL_NAMES

    action = options.subcommand_action or "status"
    if action == "status":
        eff = resolve_effective_discovery_settings(settings)
        return _markdown(
            render_discover_tools_status_markdown(
                enabled=eff.tools_enabled,
                tool_names=DISCOVERY_TOOL_NAMES,
                config_path=resolve_discovery_config_path(settings),
            )
        )
    if authority != "human_interactive":
        return _error(_INTERACTIVE_ONLY.format(what=f"tools {action}"))
    enabled = action == "on"
    config_path = persist_discovery_tools_enabled(settings, enabled)
    for agent in _iter_agents(ctx, manager):
        setter = getattr(agent, "set_discovery_tools_enabled", None)
        if callable(setter):
            maybe = setter(enabled)
            if inspect.isawaitable(maybe):
                await maybe
    outcome = _markdown(
        render_discover_tools_status_markdown(
            enabled=enabled,
            tool_names=DISCOVERY_TOOL_NAMES,
            config_path=config_path,
        )
    )
    outcome.requires_refresh = True
    return outcome


def _handle_allow(
    options: DiscoverCommandOptions,
    *,
    settings: Settings,
    authority: CallerAuthority,
) -> CommandOutcome:
    action = options.subcommand_action or "list"
    eff = resolve_effective_discovery_settings(settings)
    current = sorted(eff.allow_private_origins)
    if action == "list":
        return _markdown(
            render_discover_allow_markdown(
                origins=current,
                allow_local=eff.allow_local,
                config_path=resolve_discovery_config_path(settings),
            )
        )
    if authority != "human_interactive":
        return _error(_INTERACTIVE_ONLY.format(what=f"allow {action}"))
    try:
        origin = normalize_private_origin(options.subcommand_target or "")
    except ValueError as exc:
        return _error(str(exc))
    if action == "add":
        updated = sorted({*current, origin})
        note = f"Added {origin}." if origin not in current else f"{origin} was already allowed."
    else:
        updated = [entry for entry in current if entry != origin]
        note = f"Removed {origin}." if origin in current else f"{origin} was not in the allowlist."
    config_path = persist_discovery_private_origins(settings, updated)
    return _markdown(
        render_discover_allow_markdown(
            origins=updated,
            allow_local=eff.allow_local,
            config_path=config_path,
            action_note=note,
        )
    )


def _outcome_ok(outcome: CommandOutcome) -> tuple[bool, str, int | None]:
    texts = [
        m.plain_text().strip()
        for m in outcome.messages
        if m.plain_text().strip()
        and not m.plain_text().strip().startswith("OAuth authorization link:")
    ]
    errors = [
        m.plain_text().strip() for m in outcome.messages if m.channel == "error" and m.plain_text()
    ]
    if errors:
        return False, errors[0].splitlines()[0], None
    tool_count = None
    for text in texts:
        if match := _TOOL_COUNT.search(text):
            tool_count = int(match.group(1))
            break
    return True, texts[-1].splitlines()[0] if texts else "", tool_count


def _server_name_candidate(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-")


def _build_sheet(
    ctx: CommandContext,
    options: DiscoverCommandOptions,
    *,
    agent_name: str,
    eff: EffectiveDiscoverySettings,
    policy: OutboundNetworkPolicy,
    notice: PrivateOriginNotice | None,
    authority: CallerAuthority,
    manager: Any,
    attached_servers: frozenset[str],
    is_turn_active_fn: Callable[[], bool] | None,
) -> DiscoverySheet:
    from fast_agent import discovery
    from fast_agent.commands.handlers import mcp_runtime
    from fast_agent.discovery import ard
    from fast_agent.mcp import server_card
    from fast_agent.net import fetch_document
    from fast_agent.skills import web_artifacts
    from fast_agent.skills.scope import resolve_skills_management_scope
    from fast_agent.ui.live.discovery_sheet import (
        DiscoveryActionOutcome,
        DiscoveryActions,
        DiscoveryRegistryTarget,
        DiscoverySheet,
    )

    settings = ctx.resolve_settings()
    managed_dir: Path = resolve_skills_management_scope(settings).managed_directory
    # Later probes can strengthen a digest/name or replace an identifier's URL.
    loaded_skills: dict[
        tuple[OutboundNetworkPolicy, str, str | None, str | None, str, str | None], LoadedWebSkill
    ] = {}

    from urllib.parse import urlsplit

    effective_url = options.url
    explicit_search_url: str | None = None
    if (
        effective_url
        and options.explicit_mode != "url"
        and urlsplit(effective_url).path.rstrip("/").endswith("/search")
    ):
        explicit_search_url = normalize_registry_search_url(effective_url)
        effective_url = None
    elif effective_url is None and not options.query and not options.registry:
        effective_url = eff.default_url

    site_registry: DiscoveryRegistryTarget | None = None
    if effective_url:
        host = (urlsplit(effective_url).hostname or "").lower()
        site_cfg = eff.sites.get(host)
        if site_cfg is not None and site_cfg.registry:
            site_registry = DiscoveryRegistryTarget(
                url=site_cfg.registry,
                label=f"{host} (configured)",
                first_party=False,
                configured_not_advertised=site_cfg.configured_not_advertised,
            )
    if explicit_search_url:
        registry_urls: tuple[str, ...] = (
            explicit_search_url,
            *(u for u in eff.registry_urls if u != explicit_search_url),
        )
    elif options.registry:
        registry_urls = (normalize_explicit_registry(options.registry),)
    else:
        registry_urls = eff.registry_urls
    configured = tuple(
        DiscoveryRegistryTarget(url=url, user_configured=True) for url in registry_urls
    )

    async def _stream(policy: OutboundNetworkPolicy, notice: PrivateOriginNotice | None, url: str):
        async for ev in discovery.inspect_site_stream(
            url,
            policy=policy,
            effective_settings=eff,
            private_notice=notice,
            kinds=options.kinds if len(options.kinds) > 1 else (),
        ):
            yield ev

    async def _search(
        policy: OutboundNetworkPolicy,
        url: str,
        query: str,
        page: int,
        kinds: tuple[ResourceKind, ...],
        page_token: str | None = None,
    ):
        return await ard.search_endpoint(
            url,
            query=query,
            policy=policy,
            kinds=kinds or (options.kinds if len(options.kinds) > 1 else ()),
            media_types=options.media_types,
            publishers=options.publishers,
            tags=options.tags,
            capabilities=options.capabilities,
            extra_filters=options.filters,
            contexts=options.contexts,
            federation=options.federation,
            follow_referrals=options.follow_referrals,
            page=page,
            limit=options.limit,
            page_token=page_token,
        )

    async def _nested(
        policy: OutboundNetworkPolicy,
        resource: DiscoveredResource,
        depth: int,
        visited: frozenset[str],
    ):
        return await discovery.load_nested_catalog(
            resource, policy=policy, visited_urls=visited, depth=depth
        )

    async def _load_skill(
        policy: OutboundNetworkPolicy, resource: DiscoveredResource
    ) -> LoadedWebSkill:
        ref = resource.artifact
        if not ref.url:
            raise ValueError("Skill has no downloadable URL.")
        key = (policy, ref.url, ref.digest, ref.expected_name, ref.media_type, resource.version)
        if cached := loaded_skills.get(key):
            return cached
        skill = await web_artifacts.load_web_skill(
            ref.url,
            fetch_bytes_fn=web_artifacts.make_net_fetch_bytes_fn(policy),
            media_type=resource.artifact.media_type,
            digest=resource.artifact.digest,
            expected_name=resource.artifact.expected_name,
            version=resource.version,
        )
        loaded_skills.clear()  # retain only the last preview, not every unpacked archive
        loaded_skills[key] = skill
        return skill

    async def _reader(policy: OutboundNetworkPolicy, resource: DiscoveredResource) -> str:
        if resource.kind == "skill":
            return (await _load_skill(policy, resource)).manifest_markdown
        if resource.kind in ("mcp", "a2a") and resource.artifact.url:
            document = await fetch_document(
                resource.artifact.url,
                policy=policy,
                accept="application/json",
                expected_digest=resource.artifact.digest,
            )
            return document.body.decode("utf-8", errors="replace")
        return await discovery.fetch_document_preview(
            resource, policy=policy, max_bytes=2 * 1024 * 1024
        )

    async def _fetch_doc(policy: OutboundNetworkPolicy, resource: DiscoveredResource) -> str:
        return await discovery.fetch_document_preview(resource, policy=policy, max_bytes=65536)

    runtime_manager: Any = manager if manager is not None else ctx.agent_provider

    async def _connect(
        policy: OutboundNetworkPolicy,
        resource: DiscoveredResource,
        edited_url: str | None,
        reporter: Any = None,
    ) -> DiscoveryActionOutcome:
        import asyncio

        artifact = resource.artifact
        try:
            if artifact.inline_data is not None:
                resolved = server_card.resolve_mcp_server_card(artifact.inline_data, policy=policy)
            elif artifact.url and is_mcp_card(resource):
                resolved = await server_card.fetch_and_resolve_mcp_server_card(
                    artifact.url,
                    policy=policy,
                    expected_digest=artifact.digest,
                    remote_urls=artifact.remote_urls,
                )
            elif artifact.url:
                resolved = server_card.resolve_direct_mcp_endpoint(artifact.url, policy=policy)
            else:
                return DiscoveryActionOutcome(ok=False, message="MCP item has no URL")
            if edited_url:
                resolved = server_card.rebuild_edited_mcp_card_settings(
                    resolved, edited_url, policy=policy
                )
        except Exception as exc:
            return DiscoveryActionOutcome(ok=False, message=f"cannot connect: {exc}")
        if not callable(getattr(runtime_manager, "attach_mcp_server", None)):
            return DiscoveryActionOutcome(ok=False, message="MCP runtime is unavailable here")
        if is_turn_active_fn and is_turn_active_fn():
            return DiscoveryActionOutcome(ok=False, message="Wait for the active turn to finish.")

        attached_before = await _attached_servers(runtime_manager, agent_name)

        async def _on_progress(msg: str) -> None:
            if reporter is None:
                return
            if msg.startswith("Open this link to authorize:"):
                auth_url = msg.split(":", 1)[1].strip()
                if auth_url:
                    reporter.on_oauth_url(auth_url)
                return
            reporter.on_status(msg)

        async def _on_oauth_event(event: Any) -> None:
            if reporter is None:
                return
            etype = getattr(event, "event_type", "")
            url = getattr(event, "url", None)
            msg = str(getattr(event, "message", "") or "")
            if etype == "authorization_url" and isinstance(url, str) and url.strip():
                reporter.on_oauth_url(url.strip())
            elif etype == "wait_start":
                cb_match = _CALLBACK_URI.search(msg)
                reporter.on_callback_wait(
                    cb_match.group(0) if cb_match else None,
                    msg or "Waiting for OAuth callback…",
                )
            elif etype == "callback_received":
                reporter.on_status("OAuth approved — completing token exchange…")
            elif etype == "oauth_error" and msg:
                reporter.on_status(f"OAuth: {msg}")

        try:
            outcome = await mcp_runtime.handle_mcp_connect_settings(
                ctx,
                manager=runtime_manager,
                agent_name=agent_name,
                server_name=resolved.server_name,
                server_config=resolved.settings,
                on_progress=_on_progress,
                on_oauth_event=_on_oauth_event,
            )
        except asyncio.CancelledError:
            detach = getattr(runtime_manager, "detach_mcp_server", None)
            if resolved.server_name not in attached_before and callable(detach):
                with suppress(Exception, asyncio.CancelledError):
                    await detach(agent_name, resolved.server_name)
            raise
        ok, message, tools = _outcome_ok(outcome)
        if ok and resolved.warnings:
            message = f"{message} · {resolved.warnings[-1]}" if message else resolved.warnings[-1]
        return DiscoveryActionOutcome(
            ok=ok, message=message, name=resolved.server_name, tool_count=tools
        )

    async def _use_skill(policy: OutboundNetworkPolicy, resource: DiscoveredResource) -> str:
        skill = await _load_skill(policy, resource)
        return web_artifacts.format_web_skill_buffer_prefill(skill)

    async def _install(
        policy: OutboundNetworkPolicy, resource: DiscoveredResource
    ) -> DiscoveryActionOutcome:
        from fast_agent.commands.handlers import skills as skills_handlers

        try:
            skill = await _load_skill(policy, resource)
            if is_turn_active_fn and is_turn_active_fn():
                return DiscoveryActionOutcome(
                    ok=False, message="Wait for the active turn to finish."
                )
            path = web_artifacts.install_web_skill_atomic(
                skill, destination_root=managed_dir, artifact_version=resource.version
            )
        except Exception as exc:
            return DiscoveryActionOutcome(ok=False, message=f"install failed: {exc}")
        with suppress(Exception):
            await skills_handlers._refresh_agent_skills(ctx, agent_name)
        return DiscoveryActionOutcome(
            ok=True, message=f"installed {skill.name} → {path}", name=skill.name
        )

    def _is_connected(resource: DiscoveredResource) -> bool:
        from fast_agent.cli.commands.url_parser import generate_server_name

        candidates = {_server_name_candidate(resource.name)}
        inline_name = (resource.artifact.inline_data or {}).get("name")
        if isinstance(inline_name, str) and inline_name.strip():
            candidates.add(_server_name_candidate(inline_name))
        ep_url = (resource.metadata or {}).get("endpoint_url") or resource.artifact.url
        if isinstance(ep_url, str) and ep_url.startswith(("http://", "https://")):
            with suppress(Exception):
                candidates.add(generate_server_name(ep_url))
        return bool(candidates & attached_servers)

    def _is_installed(resource: DiscoveredResource) -> bool:
        name = resource.artifact.expected_name or resource.name
        candidate = name.strip()
        return bool(candidate) and "/" not in candidate and (managed_dir / candidate).exists()

    def _actions(
        policy: OutboundNetworkPolicy, notice: PrivateOriginNotice | None
    ) -> DiscoveryActions:
        return DiscoveryActions(
            stream_site_fn=partial(_stream, policy, notice),
            search_registry_fn=partial(_search, policy),
            load_nested_catalog_fn=partial(_nested, policy),
            load_reader_fn=partial(_reader, policy),
            fetch_doc_fn=partial(_fetch_doc, policy),
            connect_mcp_fn=partial(_connect, policy),
            use_skill_fn=partial(_use_skill, policy),
            install_skill_fn=partial(_install, policy),
            private_notice=notice.summary() if notice else None,
            private_origin=notice.origin if notice else None,
            without_grant=_actions(
                replace(policy, ephemeral_private_origins=frozenset(), source_origin=None), None
            )
            if notice
            else None,
        )

    async def _navigate(url: str) -> DiscoveryActions:
        # Only an explicit destination can grant a new ephemeral origin. Linked
        # catalogs and advertised registries inherit at most their parent's access.
        page_policy, page_notice = await discovery.build_discovery_policy(
            effective_settings=eff, authority=authority, explicit_url=url
        )
        return _actions(page_policy, page_notice)

    return DiscoverySheet(
        target_url=effective_url,
        initial_query=options.query or "",
        initial_page=options.page,
        preset_kind=options.kinds[0] if len(options.kinds) == 1 else None,
        live_search_mode=eff.live_search,
        site_registry=site_registry,
        configured_registries=configured,
        preset_endpoints=DEFAULT_DISCOVERY_PRESETS,
        actions=_actions(policy, notice),
        navigate_actions_fn=_navigate,
        is_connected_fn=_is_connected,
        is_installed_fn=_is_installed,
        install_target_display=str(managed_dir),
        disclosed_origins=_SESSION_DISCLOSED_ORIGINS,
        is_turn_active=is_turn_active_fn,
    )


async def _attached_servers(manager: Any, agent_name: str) -> frozenset[str]:
    lister = getattr(manager, "list_attached_mcp_servers", None)
    if not callable(lister):
        return frozenset()
    with suppress(Exception):
        return frozenset(await lister(agent_name))
    return frozenset()


def _sheet_outcome(result: object) -> CommandOutcome:
    from fast_agent.ui.live.discovery_sheet import DiscoverySheetResult

    outcome = CommandOutcome()
    if not isinstance(result, DiscoverySheetResult):
        return outcome
    outcome.buffer_prefill = result.buffer_prefill
    outcome.requires_refresh = bool(result.connected_servers or result.installed_skills)
    parts: list[str] = []
    if result.connected_servers:
        parts.append(f"connected: {', '.join(result.connected_servers)}")
    if result.installed_skills:
        parts.append(f"installed: {', '.join(result.installed_skills)}")
    if result.message:
        parts.append(result.message)
    if parts or result.open_mcp_inspector:
        outcome.add_message(
            " · ".join(parts) or "opening /mcp",
            channel="info",
            right_info=_RIGHT_INFO,
            metadata={
                "open_mcp_inspector": result.open_mcp_inspector,
                "connected_servers": result.connected_servers,
                "installed_skills": result.installed_skills,
            },
        )
    return outcome


async def handle_discover_command(
    ctx: CommandContext,
    *,
    agent_name: str,
    argument: str | None = None,
    preset_kind: ResourceKind | None = None,
    authority: CallerAuthority = "configured_only",
    manager: Any = None,
    is_turn_active_fn: Callable[[], bool] | None = None,
) -> CommandOutcome:
    try:
        options = parse_discover_arguments(
            argument or "", preset_kind=preset_kind, allow_empty=True
        )
    except ValueError as exc:
        return _error(str(exc))

    if (
        options.subcommand in {"tools", "allow"}
        and options.subcommand_action in {"on", "off", "add", "remove"}
        and is_turn_active_fn
        and is_turn_active_fn()
    ):
        return _error("Wait for the active turn to finish before changing discovery settings.")
    if options.subcommand == "help":
        return _markdown(render_discover_help_markdown())
    settings = ctx.resolve_settings()
    try:
        if options.subcommand == "tools":
            return await _handle_tools(
                ctx, options, settings=settings, authority=authority, manager=manager
            )
        if options.subcommand == "allow":
            return _handle_allow(options, settings=settings, authority=authority)
    except (ConfigFileError, OSError, ValueError) as exc:
        return _error(f"Discovery settings failed: {exc}")

    from fast_agent import discovery

    eff = resolve_effective_discovery_settings(settings)
    run_sheet = getattr(ctx.io, "run_sheet", None)
    if getattr(ctx.io, "has_sheet_host", False) and callable(run_sheet) and not options.output_json:
        initial_explicit_url = options.url or options.registry
        if initial_explicit_url is None and not options.query:
            initial_explicit_url = eff.default_url
        try:
            policy, notice = await discovery.build_discovery_policy(
                effective_settings=eff,
                authority=authority,
                explicit_url=initial_explicit_url,
            )
        except Exception as exc:
            return _error(f"Discovery blocked: {exc}")
        runtime_manager: Any = manager if manager is not None else ctx.agent_provider
        sheet = _build_sheet(
            ctx,
            options,
            agent_name=agent_name,
            eff=eff,
            policy=policy,
            notice=notice,
            authority=authority,
            manager=manager,
            attached_servers=await _attached_servers(runtime_manager, agent_name),
            is_turn_active_fn=is_turn_active_fn,
        )
        result = await run_sheet(sheet)
        return _sheet_outcome(result)

    if options.url is None and not options.query:
        return _markdown(render_discover_help_markdown())
    try:
        snapshot = await discovery.execute_discover_options(
            options, effective_settings=eff, authority=authority
        )
    except Exception as exc:
        return _error(f"Discovery failed: {exc}")
    if options.output_json:
        payload = json.dumps(discovery.snapshot_to_json_dict(snapshot), indent=2)
        outcome = CommandOutcome()
        outcome.add_message(payload, right_info=_RIGHT_INFO, verbatim=True)
        return outcome
    return _markdown(render_discovery_snapshot_markdown(snapshot))
