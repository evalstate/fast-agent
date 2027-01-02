"""Run an interactive agent directly from the command line."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import typer

from fast_agent.a2a.connect import (
    CardHeaders,
    normalize_a2a_transport,
    normalize_a2a_url,
    startup_card_headers,
)
from fast_agent.cli.command_support import ensure_context_object
from fast_agent.cli.constants import MODEL_PICKER_SENTINEL
from fast_agent.cli.home_helpers import resolve_workspace_and_home_options
from fast_agent.cli.routing import GoGroup
from fast_agent.cli.runtime.request_builders import (
    DEFAULT_AGENT_CARDS_DIR as _DEFAULT_AGENT_CARDS_DIR,
)
from fast_agent.cli.runtime.request_builders import (
    DEFAULT_TOOL_CARDS_DIR as _DEFAULT_TOOL_CARDS_DIR,
)
from fast_agent.cli.runtime.request_builders import (
    ResolvedInstructionOption,
    build_command_run_request,
    build_run_agent_kwargs,
    merge_card_sources,
    validate_isolated_conflicts,
)
from fast_agent.cli.runtime.request_builders import (
    collect_stdio_commands as _collect_stdio_commands,
)
from fast_agent.cli.runtime.request_builders import (
    resolve_instruction_option as _resolve_instruction_option,
)
from fast_agent.cli.runtime.run_request import ResumeEndpoint
from fast_agent.cli.runtime.runner import run_request
from fast_agent.cli.shared_options import (
    CommonAgentOptions,
    McpProtocolOption,
    apply_agent_profile,
    fold_model_profile_into_spec,
    validate_model_profile_option,
)
from fast_agent.constants import FAST_AGENT_SHELL_CHILD_ENV
from fast_agent.core.agent_card_paths import AGENT_CARD_EXTENSIONS as _CARD_EXTENSIONS
from fast_agent.core.exceptions import AgentConfigError, EnvironmentStartupError
from fast_agent.mcp.hf_auth import add_explicit_bearer_auth_header

if TYPE_CHECKING:
    from fast_agent.cli.runtime.run_request import AgentRunRequest

CARD_EXTENSIONS = _CARD_EXTENSIONS
DEFAULT_AGENT_CARDS_DIR = _DEFAULT_AGENT_CARDS_DIR
DEFAULT_TOOL_CARDS_DIR = _DEFAULT_TOOL_CARDS_DIR


app = typer.Typer(
    cls=GoGroup,
    subcommand_metavar="",
    help="Run an interactive agent directly from the command line without creating an agent.py file",
    add_completion=False,
)
local_app = typer.Typer(
    cls=GoGroup,
    subcommand_metavar="",
    help="Connect directly to a running local llama.cpp server (shorthand for 'go --local')",
    context_settings={"default_map": {"local": True}},
    add_completion=False,
)


def resolve_instruction_option(
    instruction: str | None,
    model: str | None,
    mode: Literal["interactive", "serve"],
) -> ResolvedInstructionOption:
    return _resolve_instruction_option(instruction, model, mode)


def collect_stdio_commands(
    npx: str | None,
    uvx: str | None,
    stdio: str | None,
) -> list[str]:
    return _collect_stdio_commands(npx, uvx, stdio)


_build_run_agent_kwargs = build_run_agent_kwargs


def _merge_card_sources(
    sources: list[str] | None,
    default_dir: Path,
) -> list[str] | None:
    return merge_card_sources(sources, default_dir)


def _merge_pack_card_sources(
    sources: list[str] | None,
    pack_dir: Path,
) -> list[str] | None:
    pack_sources = merge_card_sources(None, pack_dir)
    if not pack_sources:
        return sources
    return merge_card_sources([*(sources or []), *pack_sources], pack_dir)


def _materialize_a2a_agent_cards(
    urls: list[str],
    *,
    transport: str | None,
    oauth: bool | None = None,
    auth_token: str | None = None,
) -> tuple[tempfile.TemporaryDirectory[str], list[str], CardHeaders]:
    normalized_transport = None
    if transport:
        normalized_transport = normalize_a2a_transport(transport)
        if normalized_transport is None:
            raise typer.BadParameter(
                f"Unsupported A2A transport: {transport}",
                param_hint="--a2a-transport",
            )

    tempdir = tempfile.TemporaryDirectory(prefix="fast-agent-a2a-")
    paths: list[str] = []
    credentials: CardHeaders = {}
    for index, raw_url in enumerate(urls, start=1):
        url, card_path, error = normalize_a2a_url(raw_url)
        if error:
            tempdir.cleanup()
            raise typer.BadParameter(error, param_hint="--a2a")
        name = "a2a_remote" if index == 1 else f"a2a_remote_{index}"
        path = Path(tempdir.name) / f"{name}.yaml"
        lines = [
            "type: a2a",
            f"name: {name}",
            f"url: {url}",
        ]
        if auth_token:
            normalized_token = auth_token.strip()
            if normalized_token.lower().startswith("bearer "):
                normalized_token = normalized_token[7:].strip()
            if not normalized_token:
                tempdir.cleanup()
                raise typer.BadParameter("Auth token cannot be empty", param_hint="--auth")
            credentials[path.resolve(), url] = add_explicit_bearer_auth_header(
                url, None, normalized_token
            )
        if normalized_transport:
            lines.append(f"transport: {normalized_transport}")
        if oauth is not None:
            lines.extend(["auth:", "  oauth: true" if oauth else "  oauth: false"])
        if card_path:
            lines.append(f"relative_card_path: {card_path}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        paths.append(str(path))
    return tempdir, paths, credentials


def _resolve_effective_home(
    *,
    settings: Any | None,
    home: Path | None,
) -> Path:
    from fast_agent.paths import resolve_home_paths

    if home is not None:
        return home
    return resolve_home_paths(settings=settings).root


def _maybe_queue_pack_readme_notice(
    *,
    pack_name: str,
    readme: str | None,
    message: str | None,
    prompt_file: str | None,
) -> None:
    if not readme or message is not None or prompt_file is not None:
        return

    from fast_agent.ui.startup_notices import queue_startup_markdown_notice, queue_startup_notice

    queue_startup_notice(f"[dim]Card pack README:[/dim] [cyan]{pack_name}[/cyan]")
    queue_startup_markdown_notice(
        readme,
        title=f"{pack_name} README",
    )


def _resolve_request_update_notice(
    *,
    ctx: typer.Context,
    request: AgentRunRequest,
    home: Path | None,
) -> str | None:
    if request.no_home:
        return None
    if not request.is_repl:
        return None
    if request.quiet:
        return None
    from fast_agent.integrations.hc_children import is_hc_child_terminal

    if is_hc_child_terminal():
        return None
    context_payload = ensure_context_object(ctx)
    no_update_check_value = context_payload.get("no_update_check")
    no_update_check = no_update_check_value if isinstance(no_update_check_value, bool) else False

    from fast_agent.cli.update_check import (
        check_for_update_notice,
        default_plugin_roots,
        should_run_update_check,
    )

    if not should_run_update_check(
        disabled=no_update_check,
    ):
        return None

    if not os.getenv("CI") and sys.stdin.isatty() and sys.stdout.isatty():
        from fast_agent.cli.support_notice import support_notice_home
        from fast_agent.config import resolve_global_plugin_home_path

        # Use the user's global home, not a project-specific --home or --workspace.
        try:
            global_home = resolve_global_plugin_home_path(
                fast_agent_home=context_payload.get("original_fast_agent_home"),
                home=Path.home(),
                cwd=Path.cwd(),
            )
        except (OSError, RuntimeError):
            global_home = None
        token = support_notice_home.set(global_home)
        ctx.call_on_close(lambda: support_notice_home.reset(token))

    return check_for_update_notice(home=home, plugin_roots=default_plugin_roots(home))


def _maybe_offer_recommended_plugins(ctx: typer.Context, request: AgentRunRequest) -> None:
    """First interactive run only: offer the recommended plugin bundle (asked once)."""
    if not request.is_repl or request.quiet or request.no_home or os.getenv("CI"):
        return
    if ensure_context_object(ctx).get("no_update_check") is True:
        return
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return
    from fast_agent.integrations.hc_children import is_hc_child_terminal

    if is_hc_child_terminal():
        return

    from functools import partial

    from fast_agent.cli.command_support import get_settings_or_exit
    from fast_agent.cli.plugin_offer import offer_recommended_plugins
    from fast_agent.cli.update_check import (
        DEFAULT_TIMEOUT_SECONDS,
        default_plugin_roots,
        fetch_marketplace_payload,
    )
    from fast_agent.config import resolve_global_plugin_home_path
    from fast_agent.plugins.configuration import get_marketplace_url

    try:
        global_home = resolve_global_plugin_home_path(
            fast_agent_home=os.getenv("FAST_AGENT_HOME"), home=Path.home(), cwd=Path.cwd()
        )
    except RuntimeError:
        return
    if global_home is None:
        return
    settings = get_settings_or_exit(request.config_path, home=request.home)
    offer_recommended_plugins(
        global_home=global_home,
        plugin_roots=default_plugin_roots(request.home),
        marketplace_url=get_marketplace_url(settings),
        fetch_payload=partial(fetch_marketplace_payload, timeout_seconds=DEFAULT_TIMEOUT_SECONDS),
        confirm=_confirm_waiting_for_person,
        echo=typer.echo,
    )


def _confirm_waiting_for_person(prompt: str) -> bool:
    from fast_agent.integrations.herdr_lifecycle import herdr_blocked

    # Shown before the first prompt; report it so herdr-core/Herdr show this
    # agent as waiting for a person instead of reporting no status at all.
    with herdr_blocked(kind="question", activate=True):
        return typer.confirm(prompt, default=True)


def _resolve_model_base_url_option(
    base_url: str | None,
    *,
    model: str | None,
) -> str | None:
    if base_url is None:
        return None
    normalized = base_url.strip()
    if not normalized:
        raise typer.BadParameter("Cannot be empty.", param_hint="--base-url")
    if model is not None and "," in model:
        raise typer.BadParameter(
            "Cannot be combined with multiple models.",
            param_hint="--base-url",
        )
    return normalized


def _select_local_llamacpp_listing(
    catalog: Any,
    *,
    requested_model: str | None,
) -> Any:
    models = catalog.models
    if requested_model:
        req = requested_model.strip()
        req_cf = req.casefold()
        for item in models:
            if item.model_id == req or item.model_id.casefold() == req_cf:
                return item
            if any(alias.casefold() == req_cf for alias in item.aliases):
                return item
        substring_matches = [
            item
            for item in models
            if req_cf in item.model_id.casefold()
            or any(req_cf in alias.casefold() for alias in item.aliases)
        ]
        if len(substring_matches) == 1:
            return substring_matches[0]
        available = ", ".join(item.model_id for item in models)
        raise typer.BadParameter(
            f"Local llama.cpp model {requested_model!r} was not found. Available: {available}",
            param_hint="--model",
        )

    if len(models) == 1:
        return models[0]

    loaded = [item for item in models if item.status == "loaded"]
    if len(loaded) == 1:
        return loaded[0]
    if loaded:
        return loaded[0]
    return models[0]


def _extract_inline_profile(query_suffix: str) -> str | None:
    if not query_suffix:
        return None
    from urllib.parse import parse_qsl

    for key, value in parse_qsl(query_suffix, keep_blank_values=True):
        if key == "profile":
            cleaned = value.strip()
            if cleaned:
                return cleaned
    return None


def _resolve_local_llamacpp_model(
    *,
    base_url: str | None,
    requested_model: str | None,
    quiet: bool,
    allow_model_picker: bool,
    force_model_picker: bool = False,
    explicit_profile: str | None = None,
) -> str:
    import asyncio

    from fast_agent.llm.llamacpp_discovery import (
        LlamaCppDiscoveryError,
        build_ephemeral_llamacpp_overlay,
        discover_local_llamacpp_catalog,
        interrogate_llamacpp_model,
    )
    from fast_agent.llm.model_overlays import register_ephemeral_model_overlay

    selector: str | None = None
    query_suffix = ""
    if requested_model is not None:
        raw_selector, sep, raw_query = requested_model.partition("?")
        selector = raw_selector.strip() or None
        query_suffix = raw_query.strip() if sep else ""

    async def _discover_and_interrogate():
        from fast_agent.ui.terminal_streams import supports_interactive_live

        interactive = supports_interactive_live()
        if force_model_picker and not interactive:
            raise typer.BadParameter(
                "The local model picker requires a terminal. Pass --model <model-id>.",
                param_hint="--model",
            )
        catalog = await discover_local_llamacpp_catalog(url=base_url)
        selected = None
        if (
            allow_model_picker
            and interactive
            and selector is None
            and (
                force_model_picker
                or (
                    len(catalog.models) > 1
                    and sum(1 for item in catalog.models if item.status == "loaded") != 1
                )
            )
        ):
            from fast_agent.ui.llamacpp_model_picker import (
                LlamaCppModelPickerContext,
                run_llamacpp_model_picker_async,
            )

            async def _load_ctx(model_id: str) -> LlamaCppModelPickerContext:
                discovered = await interrogate_llamacpp_model(
                    catalog=catalog,
                    model_id=model_id,
                    autoload=False if catalog.router_mode else None,
                )
                return LlamaCppModelPickerContext(
                    runtime_context_window=discovered.runtime_context_window,
                    training_context_window=discovered.listing.training_context_window,
                )

            picker_result = await run_llamacpp_model_picker_async(
                catalog.models,
                runtime_context_loader=_load_ctx,
                mode="choose",
            )
            if picker_result is None:
                raise typer.Exit(0)
            selected = next(
                (item for item in catalog.models if item.model_id == picker_result.model_id),
                None,
            )

        if selected is None:
            selected = _select_local_llamacpp_listing(
                catalog,
                requested_model=selector,
            )

        discovered = await interrogate_llamacpp_model(
            catalog=catalog,
            model_id=selected.model_id,
        )
        return catalog, discovered

    try:
        catalog, discovered = asyncio.run(_discover_and_interrogate())
    except LlamaCppDiscoveryError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc

    overlay = build_ephemeral_llamacpp_overlay(
        discovered_model=discovered,
        base_url=catalog.endpoints.request_base_url,
    )
    register_ephemeral_model_overlay(overlay)

    if not quiet:
        details: list[str] = []
        if discovered.effective_context_window:
            details.append(f"ctx {discovered.effective_context_window:,}")
        modalities: list[str] = []
        if any(m.startswith("image/") for m in discovered.tokenizes):
            modalities.append("vision")
        if any(m.startswith("audio/") for m in discovered.tokenizes):
            modalities.append("audio")
        if any(m.startswith("video/") for m in discovered.tokenizes):
            modalities.append("video")
        if modalities:
            details.append("+".join(modalities))
        effective_profile = (
            explicit_profile
            or _extract_inline_profile(query_suffix)
            or discovered.matched_database_model
        )
        if effective_profile:
            details.append(f"profile: {effective_profile}")
        detail_suffix = f" ({' | '.join(details)})" if details else ""
        typer.echo(
            f"Local llama.cpp: {discovered.listing.model_id} @ "
            f"{catalog.endpoints.request_base_url}{detail_suffix}",
            err=True,
        )

    if query_suffix:
        return f"{overlay.name}?{query_suffix}"
    return overlay.name


def _resolve_model_url_options(
    model_url: str | None,
    *,
    model_auth: str | None,
    model_api_key_env: str | None,
    local: bool,
    base_url: str | None,
    model: str | None,
    force_model_picker: bool,
    model_api: str | None = None,
) -> str | None:
    if model_url is None:
        if model_api is not None:
            raise typer.BadParameter("Requires --model-url.", param_hint="--model-api")
        if model_auth is not None:
            raise typer.BadParameter(
                "Requires --model-url.",
                param_hint="--model-auth",
            )
        if model_api_key_env is not None:
            raise typer.BadParameter(
                "Requires --model-url.",
                param_hint="--model-api-key-env",
            )
        return None

    normalized = model_url.strip()
    if not normalized:
        raise typer.BadParameter("Cannot be empty.", param_hint="--model-url")
    if model_auth is not None and model_api_key_env is not None:
        raise typer.BadParameter(
            "Cannot be combined with --model-api-key-env.",
            param_hint="--model-auth",
        )
    if local:
        raise typer.BadParameter(
            "Cannot be combined with --local.",
            param_hint="--model-url",
        )
    if base_url is not None:
        raise typer.BadParameter(
            "Cannot be combined with --base-url.",
            param_hint="--model-url",
        )
    if force_model_picker:
        raise typer.BadParameter(
            "Cannot be combined with --model without a value.",
            param_hint="--model-url",
        )
    if model is not None and "," in model:
        raise typer.BadParameter(
            "Cannot be combined with multiple models.",
            param_hint="--model-url",
        )
    return normalized


def _select_model_url_listing(
    catalog: Any,
    *,
    requested_model: str | None,
) -> Any:
    models = catalog.models
    if requested_model:
        req = requested_model.strip()
        req_cf = req.casefold()

        exact_id_matches = [item for item in models if item.model_id == req]
        if len(exact_id_matches) == 1:
            return exact_id_matches[0]

        casefold_id_matches = [item for item in models if item.model_id.casefold() == req_cf]
        if len(casefold_id_matches) == 1:
            return casefold_id_matches[0]
        if len(casefold_id_matches) > 1:
            matched = ", ".join(item.model_id for item in casefold_id_matches)
            raise typer.BadParameter(
                f"Endpoint model {requested_model!r} is ambiguous at "
                f"{catalog.endpoints.request_base_url}. Matches: {matched}",
                param_hint="--model",
            )

        alias_root_matches = [
            item
            for item in models
            if (item.root is not None and item.root.casefold() == req_cf)
            or any(alias.casefold() == req_cf for alias in item.aliases)
        ]
        if len(alias_root_matches) == 1:
            return alias_root_matches[0]
        if len(alias_root_matches) > 1:
            matched = ", ".join(item.model_id for item in alias_root_matches)
            raise typer.BadParameter(
                f"Endpoint model {requested_model!r} matched multiple models by root/alias at "
                f"{catalog.endpoints.request_base_url}. Matches: {matched}",
                param_hint="--model",
            )

        substring_matches = [
            item
            for item in models
            if req_cf in item.model_id.casefold()
            or (item.root is not None and req_cf in item.root.casefold())
            or any(req_cf in alias.casefold() for alias in item.aliases)
        ]
        if len(substring_matches) == 1:
            return substring_matches[0]
        if len(substring_matches) > 1:
            matched = ", ".join(item.model_id for item in substring_matches)
            raise typer.BadParameter(
                f"Endpoint model {requested_model!r} is ambiguous at "
                f"{catalog.endpoints.request_base_url}. Matches: {matched}",
                param_hint="--model",
            )

        available = ", ".join(item.model_id for item in models)
        raise typer.BadParameter(
            f"Endpoint model {requested_model!r} was not found at "
            f"{catalog.endpoints.request_base_url}. Available: {available}",
            param_hint="--model",
        )

    if len(models) == 1:
        return models[0]

    loaded = [item for item in models if item.status == "loaded"]
    if loaded:
        return loaded[0]
    return models[0]


def _resolve_model_url_model(
    *,
    model_url: str,
    model_api: str | None = None,
    model_auth: str | None,
    model_api_key_env: str | None,
    requested_model: str | None,
    config_path: str | None,
    quiet: bool,
    explicit_profile: str | None = None,
) -> str:
    import asyncio

    import httpx

    from fast_agent.cli.command_support import get_settings_or_exit
    from fast_agent.config import get_settings
    from fast_agent.llm.llamacpp_discovery import LlamaCppDiscoveryError
    from fast_agent.llm.model_overlays import register_ephemeral_model_overlay
    from fast_agent.llm.model_url_discovery import (
        ModelUrlDiscoveryError,
        build_ephemeral_model_url_overlay,
        discover_model_url_catalog,
        interrogate_model_url_model,
    )

    selector: str | None = None
    query_suffix = ""
    if requested_model is not None:
        raw_selector, sep, raw_query = requested_model.partition("?")
        selector = raw_selector.strip() or None
        query_suffix = raw_query.strip() if sep else ""

    settings: object | None
    if config_path is not None:
        settings = get_settings_or_exit(config_path)
    else:
        try:
            settings = get_settings(None)
        except Exception:
            settings = None

    async def _discover_and_interrogate():
        catalog = await discover_model_url_catalog(
            url=model_url,
            model_auth=model_auth,
            api_key_env=model_api_key_env,
            config=settings,
        )
        selected = _select_model_url_listing(
            catalog,
            requested_model=selector,
        )
        discovered = await interrogate_model_url_model(
            catalog=catalog,
            model_id=selected.model_id,
        )
        return catalog, discovered

    try:
        catalog, discovered = asyncio.run(_discover_and_interrogate())
        overlay = build_ephemeral_model_url_overlay(
            discovered=discovered,
            catalog=catalog,
            use_responses=model_api == "responses",
        )
    except (
        ModelUrlDiscoveryError,
        LlamaCppDiscoveryError,
        ValueError,
        httpx.InvalidURL,
    ) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    register_ephemeral_model_overlay(overlay)

    if not quiet:
        details: list[str] = []
        if model_api == "responses":
            details.append("Responses")
        if discovered.effective_context_window:
            details.append(f"ctx {discovered.effective_context_window:,}")
        tokenizes = discovered.tokenizes or ()
        modalities: list[str] = []
        if any(m.startswith("image/") for m in tokenizes):
            modalities.append("vision")
        if any(m.startswith("audio/") for m in tokenizes):
            modalities.append("audio")
        if any(m.startswith("video/") for m in tokenizes):
            modalities.append("video")
        if modalities:
            details.append("+".join(modalities))
        effective_profile = (
            explicit_profile
            or _extract_inline_profile(query_suffix)
            or discovered.matched_database_model
        )
        if effective_profile:
            details.append(f"profile: {effective_profile}")
        detail_suffix = f" ({' | '.join(details)})" if details else ""
        backend_label = (
            f"{catalog.server_kind} {catalog.server_version}"
            if catalog.server_version
            else catalog.server_kind
        )
        typer.echo(
            f"Endpoint ({backend_label}): {discovered.listing.model_id} @ "
            f"{catalog.endpoints.request_base_url}{detail_suffix}",
            err=True,
        )

    if query_suffix:
        return f"{overlay.name}?{query_suffix}"
    return overlay.name


@local_app.callback(invoke_without_command=True, no_args_is_help=False)
@app.callback(invoke_without_command=True, no_args_is_help=False)
def go(
    ctx: typer.Context,
    name: str = typer.Option("fast-agent", "--name", help="Name for the agent"),
    instruction: str | None = CommonAgentOptions.instruction(),
    config_path: str | None = CommonAgentOptions.config_path(),
    servers: str | None = CommonAgentOptions.servers(),
    agent_cards: list[str] | None = CommonAgentOptions.agent_cards(),
    a2a: list[str] | None = typer.Option(
        None,
        "--a2a",
        metavar="<url>",
        help="Connect to a remote A2A agent by base URL or agent-card URL (repeatable).",
    ),
    a2a_transport: str | None = typer.Option(
        None,
        "--a2a-transport",
        help="Preferred A2A transport for --a2a: JSONRPC or HTTP+JSON.",
    ),
    a2a_oauth: bool | None = typer.Option(
        None,
        "--a2a-oauth/--no-a2a-oauth",
        help="Force or disable browser OAuth for --a2a remote agents.",
    ),
    card_tools: list[str] | None = CommonAgentOptions.card_tools(),
    urls: list[str] | None = CommonAgentOptions.urls(),
    auth: str | None = CommonAgentOptions.auth(),
    client_metadata_url: str | None = CommonAgentOptions.client_metadata_url(),
    mcp_protocol: McpProtocolOption | None = CommonAgentOptions.mcp_protocol(),
    model: str | None = CommonAgentOptions.model(picker=True),
    agent_profile: str | None = CommonAgentOptions.agent_profile(),
    model_profile: str | None = CommonAgentOptions.model_profile(),
    local: bool = typer.Option(
        False,
        "--local",
        help="Connect directly to a running local llama.cpp server (probes localhost:9931 then localhost:8080, or uses --base-url).",
    ),
    base_url: str | None = typer.Option(
        None,
        "--base-url",
        metavar="<url>",
        help="Override the model endpoint for this run, or reconnect a --local session with --resume.",
    ),
    model_url: str | None = typer.Option(
        None,
        "--model-url",
        metavar="<url>",
        help="Discover a vLLM, llama.cpp, or OpenAI-compatible endpoint, including on --resume.",
    ),
    model_api: Literal["chat", "responses"] | None = typer.Option(
        None,
        "--model-api",
        help="API for --model-url: Chat Completions (default) or Responses (experimental).",
    ),
    model_auth: str | None = typer.Option(
        None,
        "--model-auth",
        metavar="<token>",
        help="Bearer token for --model-url (optional 'Bearer ' prefix; kept in memory only).",
    ),
    model_api_key_env: str | None = typer.Option(
        None,
        "--model-api-key-env",
        metavar="<ENV_VAR>",
        help="Environment variable containing the API key for --model-url.",
    ),
    pack: str | None = typer.Option(
        None,
        "--pack",
        "--card-pack",
        help="Ensure a named card pack is installed in the selected environment before starting.",
    ),
    pack_registry: str | None = typer.Option(
        None,
        "--pack-registry",
        metavar="<path-or-uri>",
        help="Marketplace path, HTTP(S) URL, file:// URI, or hf:// URI used to resolve --pack when it is not already installed.",
    ),
    agent: str | None = CommonAgentOptions.agent(),
    environment: str | None = typer.Option(
        None,
        "--environment",
        "-E",
        metavar="<name>",
        help="Named execution environment from fast-agent config",
    ),
    message: str | None = typer.Option(
        None,
        "--message",
        "-m",
        help="Message to send to the agent (skips interactive mode)",
    ),
    prompt_file: str | None = typer.Option(
        None,
        "--prompt-file",
        "-p",
        metavar="<path-or-uri>",
        help="Path, HTTP(S) URL, file:// URI, or hf:// URI to a prompt file to send once and exit (either text or JSON)",
    ),
    attach: list[str] | None = typer.Option(
        None,
        "--attach",
        "-a",
        metavar="<path-or-url>",
        help="Attach a local file or HTTP(S) URL to the one-shot message. May be repeated.",
    ),
    json_schema: str | None = CommonAgentOptions.json_schema(),
    schema_model: str | None = CommonAgentOptions.schema_model(),
    structured_tool_policy: str | None = CommonAgentOptions.structured_tool_policy(),
    results: str | None = typer.Option(
        None,
        "--results",
        help=("Write resulting history to file (single model) or per-model suffixed files "),
    ),
    trajectory_output: Path | None = typer.Option(
        None,
        "--trajectory-output",
        help="Write a self-contained ATIF trajectory JSON document.",
    ),
    atif2_output: Path | None = typer.Option(
        None,
        "--atif2-output",
        "--atif2",
        metavar="PATH.atif.jsonl",
        help=(
            "Capture ATIF v2 without saving a session by default. Both this file and "
            "PATH.atif-e.jsonl must be new and may contain sensitive prompts and tool data."
        ),
    ),
    atif2_with_session: bool = typer.Option(
        False,
        "--atif2-with-session",
        help=(
            "Save a resumable session alongside --atif2 even if session_history is off. "
            "Required for --resume with --atif2."
        ),
    ),
    atif2_exclude_tool_errors: bool = typer.Option(
        False,
        "--atif2-exclude-tool-errors",
        help="Omit tool rejection messages and error output from both --atif2 files. Keep error codes.",
    ),
    trajectory_format: str = typer.Option(
        "atif",
        "--trajectory-format",
        help="Trajectory format. Currently supports atif.",
    ),
    resume: str | None = typer.Option(
        None,
        "--resume",
        metavar="[ID]",
        help=(
            "Resume by ID, short label, or latest if omitted. "
            "Eligible older sessions are copied once; originals are kept."
        ),
    ),
    workspace: Path | None = CommonAgentOptions.workspace(),
    home: Path | None = CommonAgentOptions.home(),
    no_home: bool = CommonAgentOptions.no_home(),
    isolated: bool = CommonAgentOptions.isolated(),
    skills_dir: Path | None = CommonAgentOptions.skills_dir(),
    npx: str | None = CommonAgentOptions.npx(),
    uvx: str | None = CommonAgentOptions.uvx(),
    stdio: str | None = CommonAgentOptions.stdio(),
    shell: bool = CommonAgentOptions.shell(),
    no_shell: bool = CommonAgentOptions.no_shell(),
    subagents: bool | None = CommonAgentOptions.subagents(),
    subagent_model: str | None = CommonAgentOptions.subagent_model(),
    herdr: bool | None = typer.Option(
        None,
        "--herdr/--no-herdr",
        help="Enable or disable native Herdr coordination tools.",
    ),
    herdr_worker_parent: str | None = typer.Option(None, "--herdr-worker-parent", hidden=True),
    image_gen: bool | None = CommonAgentOptions.image_gen(),
    image_gen_model: str | None = CommonAgentOptions.image_gen_model(),
    ptc: bool | None = CommonAgentOptions.ptc(),
    ptc_all: bool = CommonAgentOptions.ptc_all(),
    ptc_search: bool = CommonAgentOptions.ptc_search(),
    reload: bool = typer.Option(
        False,
        "--reload",
        help="Enable manual AgentCard reloads (/reload)",
    ),
    watch: bool = CommonAgentOptions.watch(),
    live: bool = CommonAgentOptions.live(),
    live_mode: str | None = CommonAgentOptions.live_mode(),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Disable progress/chat/tool output and print only direct command output",
    ),
    timeout: int | None = typer.Option(
        None,
        "--timeout",
        "-t",
        ge=1,
        help="Maximum one-shot execution duration in seconds",
    ),
) -> None:
    """Run an interactive agent directly from the command line."""
    if os.getenv(FAST_AGENT_SHELL_CHILD_ENV):
        typer.echo(
            "fast-agent is already running inside a fast-agent shell command. "
            "Exit the shell or unset FAST_AGENT_SHELL_CHILD to continue.",
            err=True,
        )
        raise typer.Exit(1)

    apply_agent_profile(ctx, agent_profile)
    quiet = quiet or bool(ctx.parent and ctx.parent.params.get("quiet"))
    one_shot = message is not None or prompt_file is not None
    if herdr_worker_parent is not None:
        herdr_worker_parent = herdr_worker_parent.strip()
        if not herdr_worker_parent:
            raise typer.BadParameter("Cannot be empty.", param_hint="--herdr-worker-parent")

    validate_isolated_conflicts(
        isolated=isolated,
        one_shot=one_shot,
        conflicts={
            "--no-home": no_home,
            "--shell": shell,
            "--environment": environment is not None,
            "--card": bool(agent_cards),
            "--card-tool": bool(card_tools),
            "--pack": pack is not None,
            "--a2a": bool(a2a),
            "--skills-dir": skills_dir is not None,
            "--subagents": subagents is True,
            "--subagent-model": subagent_model is not None,
            "--herdr": herdr is True,
            "--herdr-worker-parent": herdr_worker_parent is not None,
            "--image-gen": image_gen is True,
            "--image-gen-model": image_gen_model is not None,
            "--resume": resume is not None,
            "--atif2-with-session": atif2_with_session,
            "--reload": reload,
            "--watch": watch,
        },
    )

    force_model_picker = model == MODEL_PICKER_SENTINEL
    if force_model_picker:
        model = None
        if message is not None or prompt_file is not None:
            raise typer.BadParameter(
                "--model without a value opens the interactive model picker and cannot be used with --message or --prompt-file.",
                param_hint="--model",
            )
        if resume is not None:
            raise typer.BadParameter(
                "--model without a value cannot be combined with --resume.",
                param_hint="--model",
            )

    if local and model and "," in model:
        raise typer.BadParameter("Select one llama.cpp model with --local.", param_hint="--model")
    base_url = _resolve_model_base_url_option(base_url, model=model)
    model_url = _resolve_model_url_options(
        model_url,
        model_api=model_api,
        model_auth=model_auth,
        model_api_key_env=model_api_key_env,
        local=local,
        base_url=base_url,
        model=model,
        force_model_picker=force_model_picker,
    )
    model_profile = validate_model_profile_option(
        model_profile,
        model=model,
        local=local,
        model_url=model_url,
        force_model_picker=force_model_picker,
        resume=resume,
    )

    resolved_workspace, resolved_home = resolve_workspace_and_home_options(
        ctx,
        workspace=workspace,
        home=home,
        no_home=no_home,
    )
    effective_home = resolved_home

    if atif2_with_session:
        if atif2_output is None:
            raise typer.BadParameter("Requires --atif2-output.", param_hint="--atif2-with-session")
        if no_home:
            raise typer.BadParameter(
                "Cannot combine with --no-home.", param_hint="--atif2-with-session"
            )
    elif atif2_output is not None and resume is not None:
        raise typer.BadParameter(
            "With --atif2, add --atif2-with-session to resume.", param_hint="--resume"
        )
    if atif2_exclude_tool_errors and atif2_output is None:
        raise typer.BadParameter(
            "Requires --atif2-output.", param_hint="--atif2-exclude-tool-errors"
        )
    if atif2_output is not None:
        from fast_agent.cli.runtime.output_paths import preflight_atif2

        try:
            atif2_output = preflight_atif2(
                atif2_output,
                trajectory=trajectory_output,
                results=results,
                model=model,
                target_agent=agent,
                inputs=[
                    config_path,
                    instruction,
                    prompt_file,
                    json_schema,
                    pack_registry,
                    *(attach or ()),
                    *(agent_cards or ()),
                    *(card_tools or ()),
                ],
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise typer.BadParameter(str(exc), param_hint="--atif2-output") from exc

    if pack:
        from fast_agent.cards import service as card_service

        if no_home:
            raise typer.BadParameter("Cannot combine --pack with --no-home.", param_hint="--pack")

        from fast_agent.cli.command_support import get_settings_or_exit
        from fast_agent.paths import resolve_home_paths

        settings = (
            get_settings_or_exit(config_path)
            if (resolved_home is None or pack_registry is None)
            else None
        )
        effective_home = _resolve_effective_home(
            settings=settings,
            home=resolved_home,
        )
        home_paths = resolve_home_paths(override=effective_home)
        resolved_pack_registry = card_service.resolve_registry(pack_registry, settings=settings)

        try:
            ensured_pack = card_service.ensure_pack_available_sync(
                selector=pack,
                home_paths=home_paths,
                registry=resolved_pack_registry,
            )
        except card_service.CardPackLookupError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from exc
        except Exception as exc:
            typer.echo(f"Failed to prepare card pack: {exc}", err=True)
            raise typer.Exit(1) from exc

        pack_readme = (
            ensured_pack.install_record.readme
            if ensured_pack.install_record is not None
            else card_service.read_installed_pack_readme(
                home_paths=home_paths,
                selector=ensured_pack.name,
            ).readme
        )

        status = "Installed" if ensured_pack.installed else "Using installed"
        if not (quiet or one_shot):
            typer.echo(f"{status} card pack: {ensured_pack.name}")
            typer.echo(f"Launching fast-agent go with home: {effective_home}")
        _maybe_queue_pack_readme_notice(
            pack_name=ensured_pack.name,
            readme=pack_readme,
            message=message,
            prompt_file=prompt_file,
        )

        agent_cards = _merge_pack_card_sources(agent_cards, home_paths.agent_cards)
        card_tools = _merge_pack_card_sources(card_tools, home_paths.tool_cards)

    a2a_tempdir: tempfile.TemporaryDirectory[str] | None = None
    credentials: CardHeaders = {}
    if a2a:
        a2a_tempdir, a2a_cards, credentials = _materialize_a2a_agent_cards(
            a2a,
            transport=a2a_transport,
            oauth=a2a_oauth,
            auth_token=auth,
        )
        agent_cards = [*(agent_cards or []), *a2a_cards]
        if agent is None and len(a2a_cards) == 1:
            agent = Path(a2a_cards[0]).stem

    if trajectory_format.casefold() != "atif":
        raise typer.BadParameter(
            "Only 'atif' is currently supported.", param_hint="--trajectory-format"
        )

    resume_endpoint = None
    if local or model_url or (resume is not None and base_url):
        # hc may offer recovery after discovery. Preserve the user's selector,
        # not the generated alias (which may refer to a different loaded model).
        resume_endpoint = ResumeEndpoint(
            requested_model=model,
            local=local,
            base_url=base_url,
            model_url=model_url,
            model_api=model_api,
            model_auth=model_auth,
            model_api_key_env=model_api_key_env,
        )
    if resume is not None:
        # Wait for the saved model ID before discovering an endpoint.
        base_url = None
    elif local:
        model = _resolve_local_llamacpp_model(
            base_url=base_url,
            requested_model=model,
            quiet=quiet or one_shot,
            allow_model_picker=not one_shot,
            force_model_picker=force_model_picker,
            explicit_profile=model_profile,
        )
        force_model_picker = False
        base_url = None
    elif model_url is not None:
        model = _resolve_model_url_model(
            model_url=model_url,
            model_api=model_api,
            model_auth=model_auth,
            model_api_key_env=model_api_key_env,
            requested_model=model,
            config_path=config_path,
            quiet=quiet or one_shot,
            explicit_profile=model_profile,
        )

    if model_profile is not None and model is not None:
        model = fold_model_profile_into_spec(model, model_profile)

    request = build_command_run_request(
        name=name,
        instruction_option=instruction,
        config_path=config_path,
        servers=servers,
        urls=urls,
        auth=auth,
        client_metadata_url=client_metadata_url,
        mcp_protocol=mcp_protocol.value if mcp_protocol is not None else None,
        agent_cards=agent_cards,
        card_tools=card_tools,
        model=model,
        model_base_url=base_url,
        message=message,
        prompt_file=prompt_file,
        attachments=attach,
        json_schema=json_schema,
        schema_model=schema_model,
        structured_tool_policy=structured_tool_policy,
        result_file=results,
        trajectory_output=trajectory_output,
        atif2_output=atif2_output,
        atif2_with_session=atif2_with_session,
        atif2_exclude_tool_errors=atif2_exclude_tool_errors,
        trajectory_format="atif",
        resume=resume,
        npx=npx,
        uvx=uvx,
        stdio=stdio,
        target_agent_name=agent,
        environment=environment,
        skills_directory=skills_dir,
        home=effective_home,
        workspace=resolved_workspace,
        no_home=no_home,
        isolated=isolated,
        shell_enabled=shell,
        no_shell=no_shell,
        subagents=subagents,
        subagent_model=subagent_model,
        herdr=herdr,
        herdr_worker_parent=herdr_worker_parent,
        image_gen=image_gen,
        image_gen_model=image_gen_model,
        ptc=ptc,
        ptc_all=ptc_all,
        force_model_picker=force_model_picker,
        ptc_search=ptc_search,
        mode="interactive",
        instance_scope="shared",
        reload=reload,
        watch=watch,
        quiet=quiet,
        timeout_seconds=timeout,
        live=live,
        live_mode=live_mode,
    )

    request.resume_endpoint = resume_endpoint

    from fast_agent.cli.runtime.hc_recovery import should_check_hc_recovery
    from fast_agent.integrations.herdr_lifecycle import herdr_startup_hold

    if should_check_hc_recovery(request):
        with herdr_startup_hold():
            _maybe_offer_recommended_plugins(ctx, request)
    else:
        _maybe_offer_recommended_plugins(ctx, request)
    update_notice = _resolve_request_update_notice(
        ctx=ctx,
        request=request,
        home=effective_home,
    )
    if update_notice and not request.quiet:
        from fast_agent.ui.startup_notices import queue_startup_notice

        queue_startup_notice(update_notice)

    from fast_agent.trace import TraceError

    token = startup_card_headers.set(credentials)
    try:
        run_request(request)
    except (AgentConfigError, EnvironmentStartupError, TraceError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    finally:
        startup_card_headers.reset(token)
        if a2a_tempdir is not None:
            a2a_tempdir.cleanup()
