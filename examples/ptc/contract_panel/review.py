"""Build a self-contained offline review sheet. Never send it to the models."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

if __package__:
    from . import panel
else:
    import panel


def evidence_html(source: str) -> str:
    """Render the small subset of Markdown used by sources.md, escaping all source text."""
    output = []
    table = False
    for line in source.splitlines():
        line = html.escape(line)
        line = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", line)
        line = re.sub(r"`(.+?)`", r"<code>\1</code>", line)
        if line.startswith("|"):
            if not table:
                output.append("<table>")
                table = True
            if not line.startswith("|---"):
                output.append(
                    "<tr>"
                    + "".join(f"<td>{cell.strip()}</td>" for cell in line[1:-1].split("|"))
                    + "</tr>"
                )
            continue
        if table:
            output.append("</table>")
            table = False
        if line.startswith("#"):
            output.append(f"<h2>{line.lstrip('# ')}</h2>")
        elif line:
            output.append(f"<p>{line}</p>")
    return "\n".join(output)


def build() -> str:
    rows = panel.load_pack()
    pilot = panel.select(rows, "pilot")
    controls = panel.load_controls()
    scripts = panel.load_scripts()
    for row in scripts:
        row["checks"] = [
            {
                "key": "script",
                "ask": "Propose a sandbox script",
                "why": row["why"],
                "evidence": row["evidence"],
            }
        ]
    manifest, _, _ = panel.compile_plan(["preview"], "all", 2)
    data = {
        "rows": [
            {**r, "pilot": r in pilot, "samples": [panel.render(r, n) for n in (1, 2)]}
            for r in rows + scripts + controls
        ],
        "systems": {k: panel.HEADER + v + panel.FOOTER for k, v in panel.contracts().items()},
        "no_reference": panel.NO_REFERENCE,
        "revision": manifest["revision"],
    }
    template = (panel.HERE / "review.html").read_text(encoding="utf-8")
    sources = (panel.HERE / "sources.md").read_text(encoding="utf-8")
    return template.replace("@@SOURCES@@", evidence_html(sources)).replace(
        "@@DATA@@", panel.dump(data).replace("<", "\\u003c")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(build(), encoding="utf-8")
    print(args.out.resolve())
