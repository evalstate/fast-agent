"""Decide whether a release needs publishing, before requesting production approval."""

import json
import os
import tomllib
from pathlib import Path
from urllib.request import urlopen

PACKAGES = ("fast-agent-mcp", "fast-agent-acp", "hf-inference-acp")


def needs_publish(version: str) -> bool:
    published = []
    for package in PACKAGES:
        # A failed lookup (including a missing project) is not an unpublished version.
        with urlopen(f"https://pypi.org/pypi/{package}/json", timeout=20) as response:
            releases = json.load(response)["releases"]
        if version not in releases:
            continue

        stem = f"{package.replace('-', '_')}-{version}"
        expected = {f"{stem}-py3-none-any.whl", f"{stem}.tar.gz"}
        files = releases[version]
        if any(file["yanked"] for file in files):
            raise SystemExit(f"{package} {version} has yanked files. Check PyPI before publishing.")
        if missing := expected - {file["filename"] for file in files}:
            raise SystemExit(f"Incomplete release on PyPI. Missing: {', '.join(sorted(missing))}")
        published.append(package)

    if published and len(published) != len(PACKAGES):
        raise SystemExit(f"Partial release: only {', '.join(published)} published for {version}.")
    return not published


if __name__ == "__main__":
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    if (
        os.environ.get("GITHUB_REF_TYPE") == "tag"
        and os.environ["GITHUB_REF_NAME"] != f"v{version}"
    ):
        raise SystemExit(f"Release tag must match pyproject.toml (v{version}).")

    if needs_publish(version):
        print("publish=true")
    else:
        message = f"All six files for {version} are already on PyPI. Skipping publication."
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            Path(summary).write_text(message + "\n")
        print("publish=false")
