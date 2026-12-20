#!/usr/bin/env python3
"""Loopback SEP-2640 catalog fixture for the skills-over-mcp recording."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

PROTOCOL_VERSION = "2026-07-28"
SKILLS = {}
FILES = {}

for name, description, body in (
    (
        "field-notes",
        "Make short reports from field observations.",
        "Group observations by location. Preserve timestamps and flag uncertain identifications.",
    ),
    (
        "trail-brief",
        "Write a one-page route brief with landmarks and checkpoints.",
        "List key waypoints in walking order. Include an estimated time between each pair.",
    ),
    (
        "species-log",
        "Build a simple field inventory of plants and wildlife.",
        "Record one sighting per row, with habitat and identification confidence.",
    ),
):
    uri = f"skill://field-guide/{name}/SKILL.md"
    text = f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n"
    data = text.encode("utf-8")
    FILES[uri] = text
    SKILLS[uri] = {
        "uri": uri,
        "frontmatter": {"name": name, "description": description},
        "resources": [
            {"uri": uri, "digest": f"sha256:{sha256(data).hexdigest()}", "size": len(data)}
        ],
    }


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/mcp":
            self.send_error(404)
            return

        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        method = payload["method"]
        uri = (payload.get("params") or {}).get("uri")
        reply: dict[str, Any] = {"jsonrpc": "2.0", "id": payload.get("id")}
        if method == "server/discover":
            reply["result"] = {
                "supportedVersions": [PROTOCOL_VERSION],
                "capabilities": {
                    "resources": {},
                    "extensions": {"io.modelcontextprotocol/skills": {}},
                },
                "resultType": "complete",
            }
        elif method == "skills/list":
            reply["result"] = {"skills": list(SKILLS.values()), "resultType": "complete"}
        elif method == "skills/get" and uri in SKILLS:
            reply["result"] = {"skill": SKILLS[uri], "resultType": "complete"}
        elif method == "resources/read" and uri in FILES:
            reply["result"] = {
                "contents": [{"uri": uri, "mimeType": "text/markdown", "text": FILES[uri]}],
                "resultType": "complete",
            }
        elif method == "resources/list":
            reply["result"] = {"resources": [], "resultType": "complete"}
        elif method == "resources/templates/list":
            reply["result"] = {"resourceTemplates": [], "resultType": "complete"}
        elif method == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": -32601, "message": f"Unsupported request: {method}"}

        if "result" in reply:
            reply["result"].update(resultType="complete", cacheScope="private", ttlMs=0)
        data = json.dumps(reply).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        args.ready_file.touch()
        server.serve_forever()


if __name__ == "__main__":
    main()
