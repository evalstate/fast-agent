"""Shared command catalog helpers."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Final

from fast_agent.utils.action_normalization import normalize_action_token
from fast_agent.utils.collections import unique_preserve_order

SKILLS_ADD_SELECTOR: Final = "number|name|github-url|path"


@dataclass(frozen=True, slots=True)
class CommandArgumentSpec:
    """Metadata for a positional action argument."""

    name: str
    summary: str
    value_name: str | None = None
    required: bool = False


@dataclass(frozen=True, slots=True)
class CommandOptionSpec:
    """Metadata for an action option."""

    name: str
    summary: str
    value_name: str | None = None
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CommandActionSpec:
    """Metadata for a canonical command action."""

    action: str
    help: str
    aliases: tuple[str, ...] = ()
    usage: str | None = None
    examples: tuple[str, ...] = ()
    arguments: tuple[CommandArgumentSpec, ...] = ()
    options: tuple[CommandOptionSpec, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CommandSpec:
    """Metadata for a command family."""

    command: str
    summary: str
    usage: str
    actions: tuple[CommandActionSpec, ...]
    default_action: str = ""
    examples: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SessionShortcut:
    """A top-level shortcut to a single-argument /session action."""

    action: str
    argument_hint: str
    example: str
    completion_help: str


def _model_catalog_action(command: str, *, example_provider: str) -> CommandActionSpec:
    return CommandActionSpec(
        action="catalog",
        help="Show model catalog for a provider",
        usage=f"/{command} catalog <provider> [--all]",
        examples=(f"/{command} catalog {example_provider} --all",),
        arguments=(
            CommandArgumentSpec(
                name="provider",
                value_name="provider",
                summary="Provider name, for example anthropic or openai.",
                required=True,
            ),
        ),
        options=(
            CommandOptionSpec(
                name="--all",
                summary="Show the full provider catalog instead of the curated default view.",
            ),
        ),
    )


COMMAND_SPECS: Final[tuple[CommandSpec, ...]] = (
    CommandSpec(
        command="skills",
        summary="Manage installed skills and skill registries",
        usage="/skills [list|available|search|discover|add|remove|update|registry|help] [args]",
        actions=(
            CommandActionSpec(action="list", help="List local skills", usage="/skills list"),
            CommandActionSpec(
                action="available",
                aliases=("marketplace", "browse"),
                help="Browse skills from the active or selected registry",
                usage=(
                    "/skills available [--registry source] [--page N] [--limit N] "
                    "[--compact|--full|--json]"
                ),
                examples=(
                    "/skills available",
                    "/skills available --registry hf --compact",
                ),
                options=(
                    CommandOptionSpec(
                        name="--registry",
                        aliases=("-r",),
                        value_name="url|path|mcp-server",
                        summary="Browse this registry without changing the active registry.",
                    ),
                    CommandOptionSpec(
                        name="--page",
                        value_name="N",
                        summary="Show a 1-based result page.",
                    ),
                    CommandOptionSpec(
                        name="--limit",
                        value_name="N",
                        summary="Set page size, up to 100.",
                    ),
                    CommandOptionSpec(
                        name="--compact",
                        summary="Use bounded one-line descriptions.",
                    ),
                    CommandOptionSpec(
                        name="--full",
                        summary="Use the detailed interactive listing.",
                    ),
                    CommandOptionSpec(
                        name="--json",
                        summary="Return a machine-readable catalog page.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="search",
                aliases=("find",),
                help="Search skills in the active or selected registry",
                usage=(
                    "/skills search <query> [--registry source] [--page N] [--limit N] "
                    "[--compact|--full|--json]"
                ),
                examples=(
                    "/skills search docker",
                    "/skills search datasets --registry hf",
                ),
                arguments=(
                    CommandArgumentSpec(
                        name="query",
                        value_name="query",
                        summary="Search query.",
                        required=True,
                    ),
                ),
                options=(
                    CommandOptionSpec(
                        name="--registry",
                        aliases=("-r",),
                        value_name="url|path|mcp-server",
                        summary="Search this registry without changing the active registry.",
                    ),
                    CommandOptionSpec(
                        name="--page",
                        value_name="N",
                        summary="Show a 1-based result page.",
                    ),
                    CommandOptionSpec(
                        name="--limit",
                        value_name="N",
                        summary="Set page size, up to 100.",
                    ),
                    CommandOptionSpec(
                        name="--compact",
                        summary="Use bounded one-line descriptions.",
                    ),
                    CommandOptionSpec(
                        name="--full",
                        summary="Use the detailed interactive listing.",
                    ),
                    CommandOptionSpec(
                        name="--json",
                        summary="Return a machine-readable catalog page.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="discover",
                help="Discover remote skills from websites and ARD registries",
                usage=(
                    "/skills discover [url-or-query] [--registry url] "
                    "[--federation auto|referrals|none] [--follow-referrals] [--json]"
                ),
                examples=(
                    "/skills discover huggingface.co",
                    "/skills discover pdf",
                ),
                arguments=(
                    CommandArgumentSpec(
                        name="target-or-query",
                        value_name="url-or-query",
                        summary="Website URL/domain to inspect or ARD search query.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="add",
                aliases=("install",),
                help="Install a skill",
                usage=(
                    f"/skills add <{SKILLS_ADD_SELECTOR}> "
                    "[--registry url|path|mcp-server] [--skills-dir path]"
                ),
                examples=(
                    f"/skills add <{SKILLS_ADD_SELECTOR}>",
                    "/skills add https://github.com/org/repo/blob/main/skills/example/SKILL.md",
                    "/skills add ./skills/example",
                ),
                arguments=(
                    CommandArgumentSpec(
                        name="selector",
                        value_name=SKILLS_ADD_SELECTOR,
                        summary="Skill name, marketplace index, GitHub SKILL.md URL, or local path.",
                        required=True,
                    ),
                ),
                options=(
                    CommandOptionSpec(
                        name="--registry",
                        aliases=("-r",),
                        value_name="url|path|mcp-server",
                        summary="Install from this registry without changing the active registry.",
                    ),
                    CommandOptionSpec(
                        name="--skills-dir",
                        value_name="path",
                        summary="Override the managed skills directory for this invocation.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="remove",
                aliases=("rm", "delete", "uninstall"),
                help="Remove a local skill",
                usage="/skills remove [<number|name>] [--skills-dir path]",
                examples=("/skills remove <number|name>",),
                arguments=(
                    CommandArgumentSpec(
                        name="selector",
                        value_name="number|name",
                        summary="Installed skill name or index.",
                    ),
                ),
                options=(
                    CommandOptionSpec(
                        name="--skills-dir",
                        value_name="path",
                        summary="Override the managed skills directory for this invocation.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="update",
                aliases=("refresh", "upgrade"),
                help="Apply or check skill updates",
                usage="/skills update [<number|name|all>] [--skills-dir path] [--check] [--force]",
                examples=("/skills update", "/skills update --check"),
                arguments=(
                    CommandArgumentSpec(
                        name="selector",
                        value_name="number|name|all",
                        summary="Skill name, index, or 'all'. Omit to update all.",
                    ),
                ),
                options=(
                    CommandOptionSpec(
                        name="--skills-dir",
                        value_name="path",
                        summary="Override the managed skills directory for this invocation.",
                    ),
                    CommandOptionSpec(
                        name="--check",
                        summary="Check for updates without applying.",
                    ),
                    CommandOptionSpec(
                        name="--force",
                        summary="Overwrite local modifications.",
                    ),
                    CommandOptionSpec(
                        name="--yes",
                        summary="Accepted for compatibility; updates apply immediately.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="registry",
                aliases=("source",),
                help="Set the skills registry",
                usage="/skills registry [<number|url|path|mcp-server>]",
                examples=("/skills registry",),
                arguments=(
                    CommandArgumentSpec(
                        name="target",
                        value_name="number|url|path|mcp-server",
                        summary="Registry selection, URL, filesystem path, or attached MCP server.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="help",
                aliases=("--help", "-h"),
                help="Show skills command usage",
            ),
        ),
        default_action="list",
        examples=(
            "/skills available",
            "/skills search docker",
            f"/skills add <{SKILLS_ADD_SELECTOR}>",
            "/skills add https://github.com/org/repo/blob/main/skills/example/SKILL.md",
            "/skills add ./skills/example",
            "/skills registry",
        ),
    ),
    CommandSpec(
        command="packs",
        summary="Manage card packs",
        usage="/packs [list|add|remove|readme|update|publish|registry|help] [args]",
        actions=(
            CommandActionSpec(
                action="list",
                help="List installed card packs",
                usage="/packs list",
            ),
            CommandActionSpec(
                action="add",
                aliases=("install",),
                help="Install a card pack",
                usage="/packs add [<number|name>] [--registry url] [--force]",
                examples=("/packs add <number|name>",),
                arguments=(
                    CommandArgumentSpec(
                        name="selector",
                        value_name="number|name",
                        summary="Card pack name or marketplace index.",
                    ),
                ),
                options=(
                    CommandOptionSpec(
                        name="--registry",
                        aliases=("-r",),
                        value_name="url|path",
                        summary="Override the card registry for this invocation.",
                    ),
                    CommandOptionSpec(
                        name="--force",
                        summary="Overwrite files owned by other packs.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="remove",
                aliases=("rm", "delete", "uninstall"),
                help="Remove an installed card pack",
                usage="/packs remove [<number|name>]",
                examples=("/packs remove <number|name>",),
                arguments=(
                    CommandArgumentSpec(
                        name="selector",
                        value_name="number|name",
                        summary="Installed card pack name or index.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="readme",
                aliases=("show", "cat"),
                help="Show an installed card pack README",
                usage="/packs readme [<number|name>]",
                examples=("/packs readme <number|name>",),
                arguments=(
                    CommandArgumentSpec(
                        name="selector",
                        value_name="number|name",
                        summary="Installed card pack name or index.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="update",
                aliases=("refresh", "upgrade"),
                help="Apply or check card pack updates",
                usage="/packs update [<number|name|all>] [--check] [--force]",
                examples=("/packs update", "/packs update --check"),
                arguments=(
                    CommandArgumentSpec(
                        name="selector",
                        value_name="number|name|all",
                        summary="Card pack name, index, or 'all'. Omit to update all.",
                    ),
                ),
                options=(
                    CommandOptionSpec(
                        name="--check", summary="Check for updates without applying."
                    ),
                    CommandOptionSpec(name="--force", summary="Overwrite local modifications."),
                    CommandOptionSpec(
                        name="--yes",
                        summary="Accepted for compatibility; updates apply immediately.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="publish",
                help="Publish local card pack changes",
                usage=(
                    "/packs publish [<number|name>] [--no-push] [--message text] "
                    "[--temp-dir path] [--keep-temp]"
                ),
                examples=("/packs publish <number|name> --no-push",),
                arguments=(
                    CommandArgumentSpec(
                        name="selector",
                        value_name="number|name",
                        summary="Installed card pack name or index.",
                    ),
                ),
                options=(
                    CommandOptionSpec(
                        name="--no-push", summary="Commit locally but skip git push."
                    ),
                    CommandOptionSpec(
                        name="--message",
                        aliases=("-m",),
                        value_name="text",
                        summary="Commit message for published changes.",
                    ),
                    CommandOptionSpec(
                        name="--temp-dir",
                        value_name="path",
                        summary="Directory for temporary clone checkout when the source repo is remote.",
                    ),
                    CommandOptionSpec(
                        name="--keep-temp",
                        summary="Retain the temporary clone checkout on disk.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="registry",
                aliases=("marketplace", "source"),
                help="Set the card-pack registry",
                usage="/packs registry [<number|url|path>]",
                examples=("/packs registry",),
                arguments=(
                    CommandArgumentSpec(
                        name="target",
                        value_name="number|url|path",
                        summary="Registry selection, URL, or filesystem path.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="help",
                aliases=("--help", "-h"),
                help="Show packs command usage",
            ),
        ),
        default_action="list",
        examples=(
            "/packs add <number|name>",
            "/packs readme <number|name>",
            "/packs update",
            "/packs registry",
        ),
    ),
    CommandSpec(
        command="agent",
        summary="Show, select, or connect runtime agents",
        usage="/agent [status|list|use <name>|tool add <name>|tool remove <name>]",
        actions=(
            CommandActionSpec(
                action="status",
                help="Show the current agent",
                usage="/agent status",
            ),
            CommandActionSpec(
                action="list",
                help="List selectable agents",
                usage="/agent list",
            ),
            CommandActionSpec(
                action="use",
                help="Switch to an agent",
                usage="/agent use <name>",
                arguments=(
                    CommandArgumentSpec(
                        name="name",
                        value_name="name",
                        summary="Registered agent name.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="tool",
                help="Attach or detach an agent tool",
                usage="/agent tool <add|remove> <name>",
                arguments=(
                    CommandArgumentSpec(
                        name="operation",
                        value_name="add|remove",
                        summary="Agent-tool operation.",
                    ),
                    CommandArgumentSpec(
                        name="name",
                        value_name="name",
                        summary="Registered agent name.",
                    ),
                ),
            ),
        ),
        default_action="status",
        examples=(
            "/agent",
            "/agent list",
            "/agent use reviewer",
            "/agent tool add reviewer",
        ),
    ),
    CommandSpec(
        command="card",
        summary="Load or show AgentCard definitions",
        usage="/card [show [agent]|load <path-or-url> [--as-tool]]",
        actions=(
            CommandActionSpec(
                action="show",
                help="Show an agent's AgentCard",
                usage="/card show [agent]",
                arguments=(
                    CommandArgumentSpec(
                        name="agent",
                        value_name="agent",
                        summary="Registered agent name; defaults to the current agent.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="load",
                help="Load an AgentCard into the runtime",
                usage="/card load <path-or-url> [--as-tool]",
                arguments=(
                    CommandArgumentSpec(
                        name="source",
                        value_name="path-or-url",
                        summary="AgentCard file, directory, or URL.",
                    ),
                ),
                options=(
                    CommandOptionSpec(
                        name="--as-tool",
                        summary="Attach loaded agents as tools of the current agent.",
                    ),
                ),
            ),
        ),
        default_action="show",
        examples=(
            "/card",
            "/card show reviewer",
            "/card load reviewer.md",
            "/card load reviewer.md --as-tool",
        ),
    ),
    CommandSpec(
        command="plugins",
        summary="Manage command plugins",
        usage="/plugins [list|available|add|remove|update|registry|help] [args]",
        actions=(
            CommandActionSpec(
                action="list",
                help="List installed plugins",
                usage="/plugins list",
            ),
            CommandActionSpec(
                action="available",
                aliases=("marketplace", "browse"),
                help="Browse marketplace plugins",
                usage="/plugins available",
                examples=("/plugins available",),
            ),
            CommandActionSpec(
                action="add",
                aliases=("install",),
                help="Install a plugin",
                usage=("/plugins add [<number|name>] [--global|--project] [--registry url]"),
                examples=(
                    "/plugins add <number|name>",
                    "/plugins add <number|name> --project",
                ),
                arguments=(
                    CommandArgumentSpec(
                        name="selector",
                        value_name="number|name",
                        summary="Plugin name or marketplace index.",
                    ),
                ),
                options=(
                    CommandOptionSpec(
                        name="--global",
                        summary="Install and enable across projects (default).",
                    ),
                    CommandOptionSpec(
                        name="--project",
                        summary="Install and enable only in the active project.",
                    ),
                    CommandOptionSpec(
                        name="--registry",
                        aliases=("-r",),
                        value_name="url|path",
                        summary="Override the plugin registry for this invocation.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="remove",
                aliases=("rm", "delete", "uninstall"),
                help="Remove an installed plugin",
                usage="/plugins remove [<number|name>] [--global|--project]",
                examples=(
                    "/plugins remove <number|name>",
                    "/plugins remove <number|name> --project",
                ),
                arguments=(
                    CommandArgumentSpec(
                        name="selector",
                        value_name="number|name",
                        summary="Installed plugin name or index.",
                    ),
                ),
                options=(
                    CommandOptionSpec(
                        name="--global",
                        summary="Remove from globally installed plugins (default).",
                    ),
                    CommandOptionSpec(
                        name="--project",
                        summary="Remove only from the active project.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="update",
                aliases=("refresh", "upgrade"),
                help="Apply or check plugin updates",
                usage=(
                    "/plugins update [<number|name|all>] [--global|--project] [--check] [--force]"
                ),
                examples=(
                    "/plugins update",
                    "/plugins update --check",
                    "/plugins update --global",
                ),
                arguments=(
                    CommandArgumentSpec(
                        name="selector",
                        value_name="number|name|all",
                        summary="Plugin name, index, or 'all'. Omit to update all.",
                    ),
                ),
                options=(
                    CommandOptionSpec(
                        name="--global",
                        summary="Check or update only globally installed plugins.",
                    ),
                    CommandOptionSpec(
                        name="--project",
                        summary="Check or update only project plugins.",
                    ),
                    CommandOptionSpec(
                        name="--check",
                        summary="Check for updates without applying.",
                    ),
                    CommandOptionSpec(name="--force", summary="Overwrite local modifications."),
                    CommandOptionSpec(
                        name="--yes",
                        summary="Accepted for compatibility; updates apply immediately.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="registry",
                aliases=("source",),
                help="Set the plugin registry",
                usage="/plugins registry [<number|url|path>]",
                examples=("/plugins registry",),
                arguments=(
                    CommandArgumentSpec(
                        name="target",
                        value_name="number|url|path",
                        summary="Registry selection, URL, or filesystem path.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="help",
                aliases=("--help", "-h"),
                help="Show plugins command usage",
            ),
        ),
        default_action="list",
        examples=(
            "/plugins available",
            "/plugins add <number|name> --global",
            "/plugins add <number|name> --project",
            "/plugins remove <number|name>",
            "/plugins update",
            "/plugins registry",
        ),
    ),
    CommandSpec(
        command="subagents",
        summary="List subagent runs and control the built-in tool",
        usage="/subagents [list|status|on|off|toggle|help]",
        actions=(
            CommandActionSpec(
                action="list",
                help="List subagent runs in the current session",
                usage="/subagents list",
            ),
            CommandActionSpec(
                action="status",
                help="Show subagent tool state for the current agent",
                usage="/subagents status",
            ),
            CommandActionSpec(
                action="on",
                help="Enable the subagent tool for the current runtime",
                usage="/subagents on",
            ),
            CommandActionSpec(
                action="off",
                help="Disable new subagent runs for the current runtime",
                usage="/subagents off",
            ),
            CommandActionSpec(
                action="toggle",
                help="Toggle the subagent tool for the current runtime",
                usage="/subagents toggle",
            ),
            CommandActionSpec(
                action="help",
                aliases=("--help", "-h"),
                help="Show subagents command usage",
            ),
        ),
        default_action="list",
        examples=("/subagents status", "/subagents off", "/subagents on"),
    ),
    CommandSpec(
        command="model",
        summary="Model inspection, switching, and runtime settings",
        usage="/model [status|reasoning|task_budget|verbosity|fast|web_search|x_search|web_fetch|switch|doctor|references|catalog|help] [args]",
        actions=(
            CommandActionSpec(
                action="status",
                help="Show current model and runtime settings",
                usage="/model status",
            ),
            CommandActionSpec(
                action="reasoning",
                help="Inspect or set reasoning effort",
                usage="/model reasoning [adaptive|off|low|medium|high|xhigh|max|persistent|<budget>]",
                examples=("/model reasoning high", "/model reasoning persistent"),
            ),
            CommandActionSpec(
                action="task_budget",
                help="Inspect or set task budget",
                usage="/model task_budget [off|20k|64k|128k|256k]",
                examples=("/model task_budget 64k",),
            ),
            CommandActionSpec(
                action="verbosity",
                help="Inspect or set text verbosity",
                usage="/model verbosity [low|medium|high]",
                examples=("/model verbosity high",),
            ),
            CommandActionSpec(
                action="fast",
                help="Inspect or set service tier",
                usage="/model fast [on|ultrafast|off|flex|status]",
                examples=("/model fast on",),
            ),
            CommandActionSpec(
                action="web_search",
                help="Inspect or set web search state",
                usage="/model web_search [on|off|default]",
                examples=("/model web_search off",),
            ),
            CommandActionSpec(
                action="x_search",
                help="Inspect or set X Search state",
                usage="/model x_search [on|off|default]",
                examples=("/model x_search on",),
            ),
            CommandActionSpec(
                action="web_fetch",
                help="Inspect or set web fetch state",
                usage="/model web_fetch [on|off|default]",
                examples=("/model web_fetch off",),
            ),
            CommandActionSpec(
                action="switch",
                help="Switch model (starts a new session)",
                usage="/model switch [<name>]",
                examples=("/model switch",),
                arguments=(
                    CommandArgumentSpec(
                        name="name",
                        value_name="name",
                        summary="Model reference or provider model identifier.",
                    ),
                ),
                notes=("Switching models starts a new session to avoid mixing histories.",),
            ),
            CommandActionSpec(
                action="doctor",
                help="Inspect model onboarding readiness",
                usage="/model doctor",
                examples=("/model doctor",),
            ),
            CommandActionSpec(
                action="references",
                help="List or manage model references",
                usage=(
                    "/model references [list] | "
                    "/model references set [<token> [<model-spec>]] "
                    "[--target env|project] [--dry-run] | "
                    "/model references unset [<token>] [--target env|project] [--dry-run]"
                ),
                examples=("/model references",),
            ),
            _model_catalog_action("model", example_provider="openai"),
            CommandActionSpec(
                action="help",
                aliases=("--help", "-h"),
                help="Show model command usage",
            ),
        ),
        default_action="status",
        examples=(
            "/model task_budget 64k",
            "/model switch",
            "/model doctor",
            "/model references",
            "/model catalog openai --all",
        ),
    ),
    CommandSpec(
        command="check",
        summary="Config diagnostics",
        usage="/check [args]",
        actions=(
            CommandActionSpec(
                action="run",
                help="Run fast-agent check diagnostics",
                usage="/check [args]",
                examples=("/check", "/check models --for-model gpt-5"),
            ),
        ),
        default_action="run",
    ),
    CommandSpec(
        command="compact",
        summary="Compact history into a checkpoint summary",
        usage="/compact [preview|prompt|<instructions>]",
        actions=(
            CommandActionSpec(
                action="preview",
                help="show what compaction would keep (no model call)",
            ),
            CommandActionSpec(
                action="prompt",
                help="show the active compaction prompt",
            ),
        ),
        examples=(
            "/compact",
            "/compact preview",
            "/compact focus on the DB migration",
        ),
    ),
    CommandSpec(
        command="warm",
        summary="Keep the prompt cache warm while the prompt is idle",
        usage="/warm [minutes|off|status|ping]",
        actions=(
            CommandActionSpec(
                action="off",
                help="stop warming at the idle prompt",
            ),
            CommandActionSpec(
                action="status",
                help="show settings and recent keep-warm requests",
            ),
            CommandActionSpec(
                action="ping",
                help="send one keep-warm request now and refresh the cache window",
            ),
        ),
        examples=("/warm", "/warm 60", "/warm ping", "/warm status", "/warm off"),
    ),
    CommandSpec(
        command="process",
        summary="Show, attach, or terminate managed shell processes",
        usage="/process [list|history|attach <process-id>|terminate <process-id>]",
        actions=(
            CommandActionSpec(
                action="list",
                help="show active managed shell processes (default: bare /process)",
                usage="/process list",
            ),
            CommandActionSpec(
                action="history",
                aliases=("--history",),
                help="show retained finished processes",
                usage="/process history",
            ),
            CommandActionSpec(
                action="attach",
                help="adopt durable process management and observation",
                usage="/process attach <process-id>",
            ),
            CommandActionSpec(
                action="terminate",
                help="terminate a managed or discoverable durable process",
                usage="/process terminate <process-id>",
            ),
        ),
        default_action="list",
        examples=(
            "/process",
            "/process history",
            "/process attach process-k7m2q",
            "/process terminate process-k7m2q",
        ),
    ),
    CommandSpec(
        command="events",
        summary="Show wake sources and manage MCP event subscriptions",
        usage=(
            "/events [select|list [server]|subscribe <server> <event> [key=value ...] "
            "[--no-wake] [--once] [--every <duration>] [--poll|--push]|poll <id>|"
            "unsubscribe <id>|unsubscribe all]"
        ),
        actions=(
            CommandActionSpec(
                action="select",
                help="interactively browse and manage event subscriptions",
                usage="/events select",
            ),
            CommandActionSpec(
                action="list",
                help="show the event types attached servers offer",
                usage="/events list [server]",
            ),
            CommandActionSpec(
                action="subscribe",
                help="subscribe to an event type, by push when the server offers it",
                usage=(
                    "/events subscribe <server> <event> [key=value ...] "
                    "[--no-wake] [--once] [--every <duration>] [--poll|--push]"
                ),
            ),
            CommandActionSpec(
                action="poll",
                help="poll a subscription now, or reopen its stream",
                usage="/events poll <id>",
            ),
            CommandActionSpec(
                action="unsubscribe",
                help="stop a subscription",
                usage="/events unsubscribe <id>|all",
            ),
        ),
        examples=(
            "/events",
            "/events select",
            "/events list",
            "/events subscribe jobs job.status_changed job_id=abc123",
            "/events subscribe jobs job.status_changed job_id=abc123 --no-wake",
            "/events unsubscribe 3f9a1c2b7d10",
        ),
    ),
    CommandSpec(
        command="tasks",
        summary="Inspect, wait on, answer input for, or cancel MCP background tasks",
        usage=(
            "/tasks [list|status <handle>|wait <handle> [seconds]|"
            "input <handle>|cancel <handle>|wake <handle> [on|off]|clear]"
        ),
        actions=(
            CommandActionSpec(
                action="list",
                help="list active and recent MCP tasks",
                usage="/tasks list",
            ),
            CommandActionSpec(
                action="status",
                help="refresh and show detailed status/result for a task",
                usage="/tasks status <handle>",
            ),
            CommandActionSpec(
                action="wait",
                help="wait in the foreground for a task, fulfilling input_required if needed",
                usage="/tasks wait <handle> [seconds]",
            ),
            CommandActionSpec(
                action="input",
                help="fulfill outstanding input_required prompts for a task in the foreground",
                usage="/tasks input <handle>",
            ),
            CommandActionSpec(
                action="cancel",
                help="cooperatively cancel an active MCP task",
                usage="/tasks cancel <handle>",
            ),
            CommandActionSpec(
                action="wake",
                help="toggle automatic idle-prompt wakeups for a task",
                usage="/tasks wake <handle> [on|off]",
            ),
            CommandActionSpec(
                action="clear",
                help="clear finished tasks from local history",
                usage="/tasks clear",
            ),
        ),
        examples=(
            "/tasks",
            "/tasks status task-1",
            "/tasks wait task-1 30",
            "/tasks input task-1",
            "/tasks cancel task-1",
            "/tasks wake task-1 off",
            "/tasks clear",
        ),
    ),
    CommandSpec(
        command="helpers",
        summary="Inspect session and stored Python helpers for this agent",
        usage="/helpers [list|show <ref>|log [ref]|diff <ref> [ref]|export [ref]]",
        actions=(
            CommandActionSpec(
                "list", "Show signatures, status, calls and checked reloads", usage="/helpers list"
            ),
            CommandActionSpec(
                "show", "Print source without executing it", usage="/helpers show <name[@revision]>"
            ),
            CommandActionSpec(
                "log",
                "Show recent helper activity in local sandbox cells",
                usage="/helpers log [name[@revision]]",
            ),
            CommandActionSpec(
                "diff",
                "Compare with the previous version or compare two revisions",
                usage="/helpers diff <name> | /helpers diff <old-ref> <new-ref>",
            ),
            CommandActionSpec(
                "export",
                "Save source and activity to a new private, local directory",
                usage="/helpers export [name[@revision]]",
            ),
        ),
        default_action="list",
        examples=(
            "/helpers",
            "/helpers show run",
            "/helpers log",
            "/helpers diff run",
            "/helpers export run",
        ),
    ),
    CommandSpec(
        command="tools",
        summary="List tools (default), view a schema, manage tool caches, or select PTC functions",
        usage="/tools [list [--all]|view <tool-name>|select [<function>...]|cache [status|refresh|clear|mode]|ptc]",
        actions=(
            CommandActionSpec(
                action="list",
                help="overview of all tools (default: bare /tools)",
                usage="/tools list [--all]",
                options=(
                    CommandOptionSpec(
                        name="--all",
                        summary="Expand every function signature (incl. searchable).",
                    ),
                ),
            ),
            CommandActionSpec(
                action="view",
                aliases=("show", "inspect"),
                help="inspect one tool's schema, or `ptc` for the code tool",
                usage="/tools view <tool-name>|ptc",
                arguments=(
                    CommandArgumentSpec(
                        name="tool-name",
                        value_name="tool-name",
                        summary="Tool or PTC function name, or `ptc`.",
                        required=True,
                    ),
                ),
            ),
            CommandActionSpec(
                action="select",
                aliases=("browse", "explore", "add"),
                help="pick or specify PTC functions to attach ^tool: definitions to your message",
                usage="/tools select [<function>...]",
            ),
            CommandActionSpec(
                action="cache",
                help="inspect, refresh, clear, or set mode for MCP tool list caches",
                usage="/tools cache [status|refresh [<server>]|clear [<server>]|mode <optimistic|ttl|bypass> [<server>]]",
            ),
            CommandActionSpec(
                action="ptc",
                help="show the code tool description exactly as the model sees it",
                usage="/tools ptc",
            ),
        ),
        default_action="list",
        examples=(
            "/tools",
            "/tools list --all",
            "/tools view shell",
            "/tools select",
            "/tools cache",
            "/tools cache refresh",
            "/tools ptc",
        ),
    ),
    CommandSpec(
        command="prompt",
        summary="Load or select prompt templates",
        usage="/prompt [list|load|<number|name>]",
        actions=(
            CommandActionSpec(
                action="list",
                help="list or select MCP prompts (default: bare /prompt)",
                usage="/prompt list",
            ),
            CommandActionSpec(
                action="load",
                help="load prompt template by file",
            ),
        ),
        default_action="list",
        examples=("/prompt", "/prompt load prompt.md"),
    ),
    CommandSpec(
        command="discover",
        summary="Discover MCP servers, skills, docs, agents, and registries from a URL or ARD search",
        usage=(
            "/discover [url-or-domain] [query] [--kind ...] | "
            "tools [on|off|status] | allow [list|add|remove]"
        ),
        default_action="search",
        actions=(
            CommandActionSpec(
                action="search",
                aliases=("site", "browse"),
                help="Inspect a site storefront or search ARD registries",
                usage=(
                    "/discover [url-or-domain] [query] "
                    "[--kind mcp|skill|doc|a2a|plugin|catalog|registry] "
                    "[--registry <url>] [--federation auto|referrals|none] "
                    "[--follow-referrals] [--json]"
                ),
                examples=(
                    "/discover huggingface.co",
                    "/discover huggingface.co flux",
                    "/discover --kind mcp weather",
                ),
                arguments=(
                    CommandArgumentSpec(
                        name="target-or-query",
                        value_name="url-or-domain",
                        summary="Website URL/domain to inspect or ARD search query.",
                    ),
                ),
                options=(
                    CommandOptionSpec(
                        name="--kind",
                        value_name="mcp|skill|doc|a2a|plugin|catalog|registry",
                        summary="Filter by resource kind (repeatable).",
                    ),
                    CommandOptionSpec(
                        name="--registry",
                        aliases=("-r",),
                        value_name="url",
                        summary="Query a specific ARD registry endpoint.",
                    ),
                    CommandOptionSpec(
                        name="--federation",
                        value_name="auto|referrals|none",
                        summary="Control ARD registry federation mode.",
                    ),
                    CommandOptionSpec(
                        name="--follow-referrals",
                        summary="Follow one level of ARD referrals.",
                    ),
                    CommandOptionSpec(
                        name="--url",
                        value_name="url",
                        summary="Explicitly inspect a URL or domain.",
                    ),
                    CommandOptionSpec(
                        name="--query",
                        value_name="text",
                        summary="Explicit ARD search query text.",
                    ),
                    CommandOptionSpec(
                        name="--publisher",
                        value_name="fqdn",
                        summary="Filter by publisher domain (repeatable).",
                    ),
                    CommandOptionSpec(
                        name="--tag",
                        value_name="tag",
                        summary="Filter by tag (repeatable).",
                    ),
                    CommandOptionSpec(
                        name="--capability",
                        value_name="cap",
                        summary="Filter by capability (repeatable).",
                    ),
                    CommandOptionSpec(
                        name="--json",
                        summary="Output structured JSON instead of Markdown.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="tools",
                help="Inspect or toggle live native discover_* model tools",
                usage="/discover tools [on|off|status]",
                examples=(
                    "/discover tools status",
                    "/discover tools on",
                    "/discover tools off",
                ),
                arguments=(
                    CommandArgumentSpec(
                        name="state",
                        value_name="on|off|status",
                        summary="Enable, disable, or inspect model tool exposure.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="allow",
                help="Manage exact private HTTPS origins allowlisted for discovery",
                usage="/discover allow [list|add <https://origin>|remove <https://origin>]",
                examples=(
                    "/discover allow list",
                    "/discover allow add https://registry.internal",
                    "/discover allow remove https://registry.internal",
                ),
                arguments=(
                    CommandArgumentSpec(
                        name="operation",
                        value_name="list|add|remove",
                        summary="List, add, or remove an allowlisted private origin.",
                    ),
                ),
            ),
            CommandActionSpec(
                action="help",
                help="Show /discover usage and examples",
                usage="/discover help",
            ),
        ),
        examples=(
            "/discover huggingface.co",
            "/discover huggingface.co flux",
            "/discover --kind mcp weather",
            "/discover tools on",
        ),
    ),
)


SESSION_SHORTCUTS: Final[dict[str, SessionShortcut]] = {
    "resume": SessionShortcut(
        action="resume",
        argument_hint="[session-id|number]",
        example="1",
        completion_help="Resume the last session or specified session id",
    ),
    "rename": SessionShortcut(
        action="title",
        argument_hint="<text>",
        example="Sprint Notes",
        completion_help="Set the current session title",
    ),
}

_COMMAND_SPECS_BY_NAME: Final[dict[str, CommandSpec]] = {
    spec.command: spec for spec in COMMAND_SPECS
}
_COMMAND_ACTION_SPECS_BY_NAME: Final[dict[str, dict[str, CommandActionSpec]]] = {
    spec.command: {
        name: action for action in spec.actions for name in (action.action, *action.aliases)
    }
    for spec in COMMAND_SPECS
}
_COMMAND_ACTION_CANDIDATES_BY_NAME: Final[dict[str, tuple[str, ...]]] = {
    command: tuple(actions) for command, actions in _COMMAND_ACTION_SPECS_BY_NAME.items()
}
_COMMAND_ACTION_CANONICAL_BY_CANDIDATE: Final[dict[str, dict[str, str]]] = {
    command: {candidate: action.action for candidate, action in actions.items()}
    for command, actions in _COMMAND_ACTION_SPECS_BY_NAME.items()
}


def get_command_spec(command_name: str) -> CommandSpec | None:
    """Return catalog metadata for a command family."""

    return _COMMAND_SPECS_BY_NAME.get(normalize_action_token(command_name))


def get_command_action_spec(command_name: str, action_name: str) -> CommandActionSpec | None:
    """Return metadata for a command action, resolving aliases."""

    normalized = normalize_action_token(action_name)
    if not normalized:
        return None

    actions = _COMMAND_ACTION_SPECS_BY_NAME.get(normalize_action_token(command_name))
    if actions is None:
        return None
    return actions.get(normalized)


def command_action_names(command_name: str) -> tuple[str, ...]:
    """Return canonical action names for a command family."""

    spec = get_command_spec(command_name)
    if spec is None:
        return ()
    return tuple(action.action for action in spec.actions)


def command_action_tokens(
    command_name: str,
    action_name: str,
    *,
    include_action: bool = True,
) -> tuple[str, ...]:
    """Return the accepted tokens for one command action.

    The command catalog owns action aliases; consumers that need to recognize
    typed subcommands should use this instead of mirroring alias sets.
    """

    normalized_action = normalize_action_token(action_name)
    action = get_command_action_spec(command_name, normalized_action)
    if action is None:
        return ()
    return ((action.action,) if include_action else ()) + action.aliases


def command_usage_lines(command_name: str) -> list[str]:
    """Return user-facing usage lines for a catalogued command family."""

    spec = get_command_spec(command_name)
    if spec is None:
        raise ValueError(f"unknown command catalog entry: {command_name}")

    lines = [f"Usage: {spec.usage}"]
    if spec.examples:
        lines.extend(("", "Examples:"))
        lines.extend(f"- {example}" for example in spec.examples)
    return lines


def format_unknown_command_action(command_name: str, action: str) -> str:
    """Return a warning for an unrecognized action on a catalogued command."""

    actions = "/".join(command_action_names(command_name))
    return (
        f"Unknown /{command_name} action: {action}. "
        f"Use {actions}.{_suggestion_suffix(suggest_command_action(command_name, action))}"
    )


def _suggestion_suffix(suggestions: tuple[str, ...]) -> str:
    if not suggestions:
        return ""
    return " Did you mean: " + ", ".join(f"`{name}`" for name in suggestions)


def normalize_command_action(command_name: str, action_name: str | None) -> str:
    """Return a canonical action name for a command family action or alias."""
    raw_action = normalize_action_token(action_name)
    spec = get_command_spec(command_name)
    if spec is None:
        return raw_action
    if not raw_action:
        return spec.default_action
    action_spec = get_command_action_spec(command_name, raw_action)
    return action_spec.action if action_spec is not None else raw_action


def suggest_command_name(command_name: str, *, limit: int = 3) -> tuple[str, ...]:
    """Suggest similar top-level command names."""

    normalized = normalize_action_token(command_name)
    candidates = unique_preserve_order(
        [
            *(spec.command for spec in COMMAND_SPECS),
            "commands",
            "mcp",
            "session",
            "prompts",
            "usage",
            "system",
            "markdown",
        ]
    )
    matches = difflib.get_close_matches(normalized, candidates, n=limit, cutoff=0.5)
    return tuple(matches)


def suggest_command_action(command_name: str, action: str, *, limit: int = 3) -> tuple[str, ...]:
    """Suggest similar action names for a command family."""

    normalized = normalize_action_token(action)
    if not normalized:
        return ()

    spec = get_command_spec(command_name)
    if spec is None:
        return ()

    candidates = _COMMAND_ACTION_CANDIDATES_BY_NAME.get(spec.command, ())
    matches = difflib.get_close_matches(normalized, candidates, n=limit, cutoff=0.5)
    canonical_by_candidate = _COMMAND_ACTION_CANONICAL_BY_CANDIDATE[spec.command]
    return tuple(unique_preserve_order(canonical_by_candidate[match] for match in matches))
