from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def git_run(repo: Path | str, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def init_git_repo(repo: Path | str) -> None:
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True, text=True)
    git_run(repo, "config", "user.email", "tests@example.com")
    git_run(repo, "config", "user.name", "Test User")


def commit_all(repo: Path | str, message: str) -> str:
    git_run(repo, "add", ".")
    git_run(repo, "commit", "-m", message)
    return git_run(repo, "rev-parse", "HEAD")
