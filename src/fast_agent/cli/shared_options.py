"""Shared CLI option definitions for fast-agent commands to reduce duplication."""

from __future__ import annotations

from enum import StrEnum
from urllib.parse import parse_qsl, quote

import typer

from fast_agent.ui.live_mode import LIVE_MODE_HELP, LiveUIMode, normalize_live_mode


class McpProtocolOption(StrEnum):
    AUTO = "auto"
    MODERN = "modern"
    LEGACY = "legacy"


def validate_live_mode(value: str | None) -> LiveUIMode | None:
    if value is None:
        return None
    try:
        return normalize_live_mode(value)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--live-mode") from exc


def apply_agent_profile(ctx: typer.Context, value: str | None) -> None:
    """Scope a CLI-selected Hub identity to the lifetime of the command."""
    if value is None:
        return
    from fast_agent.utils.huggingface_hub import use_huggingface_profile

    name = value.strip()
    if not name:
        raise typer.BadParameter("Cannot be empty.", param_hint="--agent-profile")
    try:
        ctx.with_resource(use_huggingface_profile(name))
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--agent-profile") from exc


class CommonAgentOptions:
    """Shared options for agent commands to reduce duplication."""

    @staticmethod
    def config_path():
        return typer.Option(
            None,
            "--config-path",
            "-c",
            metavar="<path-or-uri>",
            help="Path, HTTP(S) URL, file:// URI, or hf:// URI to config file",
        )

    @staticmethod
    def instruction():
        return typer.Option(
            None,
            "--instruction",
            "-i",
            metavar="<path-or-uri>",
            help="Path, HTTP(S) URL, file:// URI, or hf:// URI containing instruction for the agent",
        )

    @staticmethod
    def servers():
        return typer.Option(
            None, "--servers", help="Comma-separated list of server names to enable from config"
        )

    @staticmethod
    def agent_cards():
        return typer.Option(
            None,
            "--agent-cards",
            "--card",
            metavar="<path-or-uri>",
            help="Path, HTTP(S) URL, file:// URI, or hf:// URI to an AgentCard file or directory (repeatable)",
        )

    @staticmethod
    def card_tools():
        return typer.Option(
            None,
            "--card-tool",
            metavar="<path-or-uri>",
            help="Path, HTTP(S) URL, file:// URI, or hf:// URI to an AgentCard file or directory to load as tools (repeatable)",
        )

    @staticmethod
    def urls():
        return typer.Option(
            None,
            "--url",
            metavar="<url>",
            help=(
                "HTTP/SSE MCP URL to connect to (repeatable; comma-separated values "
                "remain supported temporarily)"
            ),
        )

    @staticmethod
    def auth():
        return typer.Option(
            None,
            "--auth",
            help=(
                "Authorization token value for remote MCP URL servers and A2A endpoints "
                "(applies to every startup --url; pass token only; optional 'Bearer ' "
                "prefix is accepted)"
            ),
        )

    @staticmethod
    def mcp_protocol():
        return typer.Option(
            None,
            "--mcp-protocol",
            help="MCP protocol mode for every startup --url/--npx/--uvx/--stdio target",
        )

    @staticmethod
    def client_metadata_url():
        return typer.Option(
            None,
            "--client-metadata-url",
            help=(
                "OAuth Client ID Metadata Document URL for URL-based servers "
                "(used when server does not support dynamic client registration)"
            ),
        )

    @staticmethod
    def model(*, picker: bool = False):
        description = "Select a model for this run."
        if picker:
            description += " Omit the value to open the interactive model picker."
        return typer.Option(
            None,
            "--model",
            "--models",
            metavar="[MODEL]" if picker else "MODEL",
            help=description,
        )

    @staticmethod
    def agent_profile():
        return typer.Option(
            None,
            "--agent-profile",
            metavar="<name>",
            help="Use a stored Hugging Face OAuth profile for this run (overrides HF_PROFILE).",
        )

    @staticmethod
    def model_profile():
        return typer.Option(
            None,
            "--model-profile",
            metavar="<catalog-model>",
            help=(
                "Apply a catalog capability profile to the selected model "
                "(sugar for ?profile=<catalog-model>)."
            ),
        )

    @staticmethod
    def agent():
        return typer.Option(
            None,
            "--agent",
            help="Target a specific agent by name for --message, --prompt-file, and initial interactive mode",
        )

    @staticmethod
    def json_schema():
        return typer.Option(
            None,
            "--json-schema",
            metavar="<path-or-uri>",
            help="Path, HTTP(S) URL, file:// URI, or hf:// URI to a JSON Schema file used for one-shot structured output",
        )

    @staticmethod
    def schema_model():
        return typer.Option(
            None,
            "--schema-model",
            help="Pydantic BaseModel import path used for one-shot structured output (module.path:ClassName)",
        )

    @staticmethod
    def structured_tool_policy():
        return typer.Option(
            None,
            "--structured-tool-policy",
            help="Structured schema tool policy: auto, always, defer, or no_tools",
        )

    @staticmethod
    def home():
        return typer.Option(
            None,
            "--home",
            help="Use PATH as the fast-agent home itself (contains agent-cards/, sessions/, etc.)",
        )

    @staticmethod
    def workspace():
        return typer.Option(
            None,
            "--workspace",
            help="Override the workspace root; default home resolves under this directory",
        )

    @staticmethod
    def no_home():
        return typer.Option(
            False,
            "--no-home",
            help="Run without implicit fast-agent home side effects",
        )

    @staticmethod
    def no_permissions():
        return typer.Option(
            False,
            "--no-permissions",
            help=(
                "Disable ACP tool permission requests (allow all). "
                "Without this flag, --no-home still asks for one-time approvals."
            ),
        )

    @staticmethod
    def isolated():
        return typer.Option(
            False,
            "--isolated",
            help=(
                "One-shot run that reads config, secrets and model aliases from home but writes "
                "nothing there and loads no shell, filesystem, subagent, skill, card, plugin or "
                "hook extensions. Only MCP servers from --servers/--url/--stdio/--npx/--uvx."
            ),
        )

    @staticmethod
    def skills_dir():
        return typer.Option(
            None, "--skills-dir", "--skills", help="Override the default skills directory"
        )

    @staticmethod
    def npx():
        return typer.Option(
            None, "--npx", help="NPX package and args to run as MCP server (quoted)"
        )

    @staticmethod
    def uvx():
        return typer.Option(
            None, "--uvx", help="UVX package and args to run as MCP server (quoted)"
        )

    @staticmethod
    def stdio():
        return typer.Option(None, "--stdio", help="Command to run as STDIO MCP server (quoted)")

    @staticmethod
    def shell():
        return typer.Option(
            False,
            "--shell",
            "-x",
            help=(
                "Enable local shell tools (bash or pwsh; canonical `shell` under PTC). "
                "Use -xx to also enable built-in subagents."
            ),
        )

    @staticmethod
    def no_shell():
        return typer.Option(
            False,
            "--no-shell",
            help="Disable local shell/filesystem tools, even when skills or agent config request them.",
        )

    @staticmethod
    def ptc():
        return typer.Option(
            None,
            "--ptc/--no-ptc",
            help=(
                "Enable or disable programmatic tool calling through a Python code tool "
                "(on by default on supported local POSIX systems, with model exceptions)."
            ),
        )

    @staticmethod
    def ptc_all():
        return typer.Option(
            False,
            "--ptc-all",
            help="Enable programmatic tool calling with all function stubs upfront (disables tool search).",
        )

    @staticmethod
    def ptc_search():
        return typer.Option(
            False,
            "--ptc-search",
            help="Enable programmatic tool calling and always defer extra functions behind tool search.",
        )

    @staticmethod
    def subagents():
        return typer.Option(
            None,
            "--subagents/--no-subagents",
            help="Enable or disable the built-in one-shot subagent tool.",
        )

    @staticmethod
    def subagent_model():
        return typer.Option(
            None,
            "--subagent-model",
            help="Use a fixed model for built-in subagent runs (also enables subagents).",
        )

    @staticmethod
    def image_gen():
        return typer.Option(
            None,
            "--image-gen/--no-image-gen",
            help="Enable or disable built-in image generation and editing tools.",
        )

    @staticmethod
    def image_gen_model():
        return typer.Option(
            None,
            "--image-gen-model",
            help=(
                "Image generation model spec (e.g. codexresponses.gpt-image-2.6-flare, "
                "xai.grok-imagine-image-2.0, google.gemini-nano-banana-3, openai, xai, google); "
                "also enables --image-gen."
            ),
        )

    @staticmethod
    def reload():
        return typer.Option(False, "--reload", help="Enable manual AgentCard reloads")

    @staticmethod
    def watch():
        return typer.Option(False, "--watch", help="Watch AgentCard paths and reload automatically")

    @staticmethod
    def live():
        return typer.Option(
            False,
            "--live",
            help="Require the live renderer (the default on supported interactive terminals).",
        )

    @staticmethod
    def live_mode():
        return typer.Option(
            None,
            "--live-mode",
            metavar="<fullscreen|scrollback>",
            callback=validate_live_mode,
            help=f"{LIVE_MODE_HELP} Requires an interactive terminal.",
        )


def validate_model_profile_option(
    model_profile: str | None,
    *,
    model: str | None = None,
    local: bool = False,
    model_url: str | None = None,
    force_model_picker: bool = False,
    resume: str | None = None,
    require_target_hint: str = "Requires --model, --model-url, or --local.",
) -> str | None:
    """Validate ``--model-profile`` CLI sugar before folding it into ``?profile=``."""
    if model_profile is None:
        return None

    normalized = model_profile.strip()
    if not normalized:
        raise typer.BadParameter("Cannot be empty.", param_hint="--model-profile")
    if "?" in normalized or "&" in normalized:
        raise typer.BadParameter(
            "Must be a catalog model ID without query parameters.",
            param_hint="--model-profile",
        )
    from fast_agent.cli.constants import MODEL_PICKER_SENTINEL

    if force_model_picker or model == MODEL_PICKER_SENTINEL:
        raise typer.BadParameter(
            "Cannot be combined with --model without a value.",
            param_hint="--model-profile",
        )
    if resume is not None:
        raise typer.BadParameter(
            "Cannot be combined with --resume.",
            param_hint="--model-profile",
        )
    if model is not None and "," in model:
        raise typer.BadParameter(
            "Cannot be combined with multiple models.",
            param_hint="--model-profile",
        )
    if (
        not local
        and model_url is None
        and (model is None or not model.strip().partition("?")[0].strip())
    ):
        raise typer.BadParameter(require_target_hint, param_hint="--model-profile")

    if model is not None and "?" in model:
        if any(
            key == "profile"
            for key, _ in parse_qsl(model.partition("?")[2], keep_blank_values=True)
        ):
            raise typer.BadParameter(
                "Cannot combine --model-profile with an inline ?profile= query parameter.",
                param_hint="--model-profile",
            )

    from fast_agent.llm.model_overlays import resolve_profile_model_params
    from fast_agent.llm.provider_types import Provider

    if not any(resolve_profile_model_params(normalized, provider=p) is not None for p in Provider):
        raise typer.BadParameter(
            f"Unknown model profile {normalized!r}: not found in ModelDatabase.",
            param_hint="--model-profile",
        )

    return normalized


def fold_model_profile_into_spec(model: str, model_profile: str | None) -> str:
    """Fold a validated ``--model-profile`` value into ``model`` as ``?profile=...``."""
    if model_profile is None:
        return model

    encoded = quote(model_profile, safe="/:-._~")
    base, sep, query = model.strip().partition("?")
    if any(k == "profile" for k, _ in parse_qsl(query, keep_blank_values=True)):
        raise typer.BadParameter(
            "Cannot combine --model-profile with an inline ?profile= query parameter.",
            param_hint="--model-profile",
        )
    if sep and query:
        return f"{base}?{query}&profile={encoded}"
    return f"{base}?profile={encoded}"
