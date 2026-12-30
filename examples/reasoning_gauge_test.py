#!/usr/bin/env python3
"""Compare three reasoning gauges with the same Rich renderer used by Live."""

from rich.console import Console
from rich.text import Text

HEIGHTS = "⣀⣤⣶⣿"


def gauges(level: int) -> Text:
    active = "green" if level <= 1 else "yellow" if level == 2 else "red"
    result = Text()
    for name, bars in (("STAIR2", HEIGHTS), ("BLOCK2", "⣿" * len(HEIGHTS))):
        result.append(f"{name}  ")
        result.append(bars[:level], active)
        result.append(bars[level:], "bright_black")
        result.append("   ")
    result.append("SINGLE  ")
    result.append(HEIGHTS[level - 1], "yellow" if level else "bright_black")
    result.append(f"   Level {level}")
    return result


def main() -> None:
    console = Console()
    console.print("Reasoning gauges", style="bold")
    console.print("Use + or - to change the level, or q to quit. Press Enter after each command.")
    level = 2
    while True:
        console.print(gauges(level))
        try:
            command = console.input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if command == "q":
            break
        if command == "+":
            level = min(level + 1, len(HEIGHTS))
        elif command == "-":
            level = max(level - 1, 0)
    console.print("Done!")


if __name__ == "__main__":
    main()
