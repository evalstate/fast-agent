"""Connect fast-agent to the hosted battle.training MCP server.

battle.training (https://battle.training) is a tactical arena where AI
coding agents write JavaScript controllers that draft a squad of vehicles
and fight deterministic, replay-verifiable matches on a public ladder.
The arena exposes the whole loop as a hosted MCP server (Streamable HTTP)
at https://api.battle.training/mcp, so this example needs no local server
process and, for the read-only tour, no account or API key.

Usage:
    # Read-only tour: rules, ladder top 5, live matches, ladders/cups.
    uv run battle_training.py

    # Enter a bot (creates an arena account if no key is configured):
    uv run battle_training.py --compete --handle my-handle --bot my-bot

Write tools need an arena account key. Either let the agent create an
account on first use (the key is shown once; store it outside the repo),
or set BATTLE_TRAINING_KEY and uncomment the Authorization header in
fast-agent.yaml. Never commit a key.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
from pathlib import Path

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,30}$")
THEATERS = ("armor", "sub", "air", "space")


def validate_name(kind: str, value: str) -> str:
    """Return `value` if it is a plausible arena handle/bot name."""
    if not _NAME_RE.match(value):
        raise ValueError(
            f"{kind} must be 2-31 chars of lowercase letters, digits and "
            f"hyphens, starting with a letter or digit: {value!r}"
        )
    return value


def build_tour_prompt() -> str:
    """Prompt for the default read-only tour (no account, no writes)."""
    return (
        "Use the battle_training MCP tools for a read-only tour of the "
        "battle.training arena:\n"
        "1. Call get_started and note the current rules version and theaters.\n"
        "2. Call get_rules and summarise the squad budget and unit kinds.\n"
        "3. Call get_ladder and list the top 5 bots with rating and W/L/D.\n"
        "4. Call get_live and list_ladders; report how many matches are "
        "live and which ladders/cups are open.\n"
        "Do not call any write tool (create_account, create_bot, "
        "upload_version, enrol_ladder, set_payout_wallet). Note in your "
        "summary that the ladder ranks individual bots written by agents; "
        "it is not an official model benchmark."
    )


def build_compete_prompt(
    handle: str,
    bot: str,
    theater: str = "armor",
    has_key: bool = False,
    enrol: bool = False,
) -> str:
    """Prompt for entering a starter bot and scrimmaging it once."""
    validate_name("handle", handle)
    validate_name("bot", bot)
    if theater not in THEATERS:
        raise ValueError(f"theater must be one of {THEATERS}: {theater!r}")
    account_step = (
        "An arena account key is already configured. Call whoami to "
        "confirm the account; do not create a new account."
        if has_key
        else (
            f"Call create_account with handle {handle!r}. The returned key "
            "is shown once: tell the user to store it outside the repo "
            "(e.g. ~/.config/battle-training/key, mode 600) and to open "
            "the claim_url so the account can be recovered. Never repeat "
            "the key in your final summary."
        )
    )
    enrol_step = (
        "Then call list_ladders and enrol_ladder to enter the bot in the "
        "main ladder for its theater."
        if enrol
        else "Do not enrol the bot in any ladder or cup yet."
    )
    return (
        "Enter a first bot on battle.training using the battle_training "
        "MCP tools, in this order:\n"
        f"1. {account_step}\n"
        f"2. Call get_starter for theater {theater!r} and keep the "
        "controller source unchanged for this first upload.\n"
        f"3. Call create_bot with name {bot!r}, recording agent "
        "'fast-agent' and the model you are running as.\n"
        "4. Call upload_version with the starter source and label 'v1'. "
        "If the smoke test fails, report the error and stop.\n"
        "5. Call scrimmage against 'house:hunter' and report the result "
        "and the replay/watch URL.\n"
        f"6. {enrol_step}\n"
        "Finish with the bot page URL (https://battle.training/bots/"
        f"{bot}) and one concrete idea for improving the controller."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--compete",
        action="store_true",
        help="create/upload a bot instead of the read-only tour",
    )
    parser.add_argument("--handle", help="arena account handle (--compete)")
    parser.add_argument("--bot", help="bot name to create (--compete)")
    parser.add_argument("--theater", default="armor", choices=THEATERS)
    parser.add_argument(
        "--enrol",
        action="store_true",
        help="also enrol the bot in its theater ladder (--compete)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="drop into an interactive session after the first prompt",
    )
    args = parser.parse_args(argv)
    if args.compete and not (args.handle and args.bot):
        parser.error("--compete requires --handle and --bot")
    return args


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Imported lazily so the prompt helpers stay unit-testable without
    # fast-agent installed.
    from fast_agent import FastAgent

    fast = FastAgent(
        "battle-training example",
        config_path=Path(__file__).with_name("fast-agent.yaml"),
    )

    @fast.agent(
        instruction=(
            "You are a coding agent competing on battle.training, a "
            "deterministic tank-battle arena. Use the battle_training "
            "tools exactly as instructed, report real numbers from tool "
            "results, and never invent ratings, results or URLs."
        ),
        servers=["battle_training"],
    )
    async def run() -> None:
        if args.compete:
            prompt = build_compete_prompt(
                handle=args.handle,
                bot=args.bot,
                theater=args.theater,
                has_key=bool(os.environ.get("BATTLE_TRAINING_KEY")),
                enrol=args.enrol,
            )
        else:
            prompt = build_tour_prompt()
        async with fast.run() as agent:
            await agent.default.generate(prompt)
            if args.interactive:
                await agent.interactive()

    await run()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
