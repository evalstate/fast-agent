"""Update the uv-managed fast-agent CLI."""

import subprocess

import typer

app = typer.Typer(add_completion=False)

_UPDATE_COMMAND = ("uv", "tool", "install", "-U", "fast-agent-mcp")


@app.command()
def update() -> None:
    """Upgrade the fast-agent CLI using uv."""
    try:
        result = subprocess.run(_UPDATE_COMMAND, check=False)
    except FileNotFoundError:
        typer.echo(
            "Could not find uv on PATH. Install uv (https://docs.astral.sh/uv/) "
            "and retry fast-agent update, or upgrade fast-agent-mcp with the "
            "package manager you used to install it.",
            err=True,
        )
        raise typer.Exit(1) from None
    except OSError as exc:
        typer.echo(f"Could not run uv: {exc}", err=True)
        raise typer.Exit(1) from None

    if result.returncode:
        typer.echo(f"Update failed. Retry manually with: {' '.join(_UPDATE_COMMAND)}", err=True)
        raise typer.Exit(result.returncode)
