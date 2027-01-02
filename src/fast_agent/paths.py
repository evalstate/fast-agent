from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fast_agent.constants import DEFAULT_HOME_DIR, DEFAULT_SKILLS_PATHS, FAST_AGENT_RUNTIME_HOME
from fast_agent.home import resolve_fast_agent_home

if TYPE_CHECKING:
    from fast_agent.config import Settings


@dataclass(frozen=True)
class HomePaths:
    root: Path
    processes: Path
    card_packs: Path
    plugins: Path
    agent_cards: Path
    tool_cards: Path
    skills: Path
    sessions: Path
    permissions_file: Path
    mcp_tools_cache: Path


def _resolve_relative_path(path: Path, base: Path) -> Path:
    if path.is_absolute():
        return path
    return (base / path).resolve()


def resolve_config_base(
    config_dir: Path, *, relative_home: str | Path | None = None, workspace: Path | None = None
) -> Path:
    """A config inside its own home uses the containing project as its base."""
    if workspace is not None:
        local_home = workspace / DEFAULT_HOME_DIR
        if local_home.is_symlink() and local_home.resolve() == config_dir:
            return workspace
    if relative_home:
        home = Path(relative_home).expanduser()
        parts = home.parts
        if not home.is_absolute() and parts and config_dir.parts[-len(parts) :] == parts:
            return config_dir.parents[len(parts) - 1]
    return config_dir.parent if config_dir.name == DEFAULT_HOME_DIR else config_dir


def resolve_settings_start_path(
    settings: "Settings | None" = None,
    *,
    fallback_path: Path | None = None,
    relative_home: str | Path | None = None,
) -> Path:
    """Resolve the project base path implied by settings config/env metadata."""
    resolved_fallback = (
        fallback_path.resolve() if fallback_path is not None else Path.cwd().resolve()
    )
    if settings is not None:
        override_home = (
            Path(settings._fast_agent_home).expanduser().resolve()
            if settings._fast_agent_home
            and settings._fast_agent_home_source in {"cli", "FAST_AGENT_HOME"}
            else None
        )
        default_home = (
            Path(settings._fast_agent_home).expanduser().resolve()
            if settings._fast_agent_home and settings._fast_agent_home_source == "default"
            else None
        )
        config_file = settings._config_file
        if config_file:
            config_parent = Path(config_file).expanduser().resolve().parent
            if override_home is None or config_parent != override_home:
                return resolve_config_base(
                    config_parent,
                    relative_home=relative_home,
                    workspace=resolved_fallback if config_parent == default_home else None,
                )

        home = settings.home
        if home and override_home is None:
            home_root = Path(home).expanduser()
            if home_root.is_absolute():
                return home_root.resolve().parent

    return resolved_fallback


def resolve_home_dir(
    settings: "Settings | None" = None,
    *,
    cwd: Path | None = None,
    override: str | Path | None = None,
) -> Path:
    base = cwd or Path.cwd()
    home = override
    if home is None:
        if settings is None:
            from fast_agent.config import get_settings

            settings = get_settings()
        if settings._fast_agent_no_home:
            raise ValueError("fast-agent home is disabled for these settings")
        configured_home = settings.home
        if configured_home is not None:
            home = configured_home
            home_path = Path(home).expanduser()
            return _resolve_relative_path(home_path, base)
        if settings._fast_agent_home is not None:
            return Path(settings._fast_agent_home).expanduser().resolve()

    if home is not None:
        home_path = Path(home).expanduser()
        return _resolve_relative_path(home_path, base)

    runtime_home = os.getenv(FAST_AGENT_RUNTIME_HOME)
    if runtime_home:
        return _resolve_relative_path(Path(runtime_home).expanduser(), base)

    home = resolve_fast_agent_home(cwd=base)
    if home is not None:
        return home.path

    return _resolve_relative_path(Path(DEFAULT_HOME_DIR), base)


def resolve_home_paths(
    settings: "Settings | None" = None,
    *,
    cwd: Path | None = None,
    override: str | Path | None = None,
) -> HomePaths:
    root = resolve_home_dir(settings=settings, cwd=cwd, override=override)
    return HomePaths(
        root=root,
        processes=root / "processes",
        card_packs=root / "card-packs",
        plugins=root / "plugins",
        agent_cards=root / "agent-cards",
        tool_cards=root / "tool-cards",
        skills=root / "skills",
        sessions=root / "sessions",
        permissions_file=root / "auths.md",
        mcp_tools_cache=root / "cache" / "mcp-tools",
    )


def resolve_log_file_path(settings: "Settings") -> Path:
    """Resolve the configured log path, defaulting to the active fast-agent home."""
    path = Path(settings.logger.path)
    if settings._logger_path_explicit or settings._fast_agent_no_home:
        return path
    return resolve_home_dir(settings) / path


def default_skill_paths(
    settings: "Settings | None" = None,
    *,
    cwd: Path | None = None,
    override: str | Path | None = None,
) -> list[Path]:
    base = cwd or Path.cwd()
    if settings is None:
        from fast_agent.config import Settings

        settings = Settings()
    home_paths = (
        None
        if override is None and settings._fast_agent_no_home
        else resolve_home_paths(settings=settings, cwd=base, override=override)
    )
    resolved: list[Path] = []
    home_skills_entry = Path(DEFAULT_HOME_DIR) / "skills"
    for entry in DEFAULT_SKILLS_PATHS:
        raw_path = Path(entry).expanduser()
        if raw_path == home_skills_entry:
            if home_paths is None:
                continue
            path = home_paths.skills
        else:
            path = _resolve_relative_path(raw_path, base)
        if path not in resolved:
            resolved.append(path)
    return resolved
