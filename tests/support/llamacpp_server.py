"""Loopback llama.cpp model catalog for CLI tests."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit


@dataclass
class _ServerState:
    request_paths: list[str] = field(default_factory=list)
    props_queries: list[tuple[str, str | None]] = field(default_factory=list)
    auth_headers: list[str | None] = field(default_factory=list)


@dataclass
class LlamaCppServer:
    server: ThreadingHTTPServer
    state: _ServerState
    thread: threading.Thread

    @property
    def base_url(self) -> str:
        host = str(self.server.server_address[0])
        port = int(self.server.server_address[1])
        return f"http://{host}:{port}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def start_llamacpp_server(
    *,
    null_props_params: bool = False,
    zero_runtime_context: bool = False,
    router_mode: bool = False,
) -> LlamaCppServer:
    state = _ServerState()

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            state.request_paths.append(parsed.path)
            state.auth_headers.append(self.headers.get("Authorization"))

            if parsed.path == "/v1/models":
                models: list[dict[str, object]] = [
                    {
                        "id": "unsloth/Qwen3.5-9B-GGUF",
                        "owned_by": "llamacpp",
                        "meta": {"n_ctx_train": 262144},
                    },
                    {
                        "id": "meta-llama/Llama-3.2-3B-Instruct",
                        "owned_by": "llamacpp",
                        "meta": {"n_ctx_train": 131072},
                    },
                ]
                if router_mode:
                    first, second = models
                    first.update(status="loaded", aliases=["Qwen local"])
                    second.update(status="unloaded", aliases=["Llama local"], context_length=16384)
                self._write_json({"data": models})
                return

            if parsed.path == "/slots":
                payload = [
                    {"id": 0, "n_ctx": 75264, "speculative": False, "is_processing": False},
                    {
                        "id": 1,
                        "n_ctx": 75264,
                        "speculative": False,
                        "is_processing": True,
                        "params": {
                            "temperature": 0.8,
                            "top_k": 40,
                            "top_p": 0.95,
                            "min_p": 0.05,
                            "max_tokens": 2048,
                            "n_predict": 2048,
                        },
                    },
                ]
                self._write_json(payload)
                return

            if parsed.path == "/props":
                query = parse_qs(parsed.query)
                selected_model = query.get("model", [""])[0]
                state.props_queries.append((selected_model, query.get("autoload", [None])[0]))
                if selected_model == "meta-llama/Llama-3.2-3B-Instruct":
                    payload = {
                        "default_generation_settings": {
                            "n_ctx": 32768,
                            "params": {
                                "temperature": 0.7,
                                "top_k": 30,
                                "top_p": 0.9,
                                "min_p": 0.02,
                                "n_predict": 1024,
                            },
                        },
                        "model_alias": "Llama local",
                        "modalities": {"vision": False, "audio": False},
                    }
                else:
                    payload = {
                        "default_generation_settings": {
                            "n_ctx": 0 if zero_runtime_context else 75264,
                            "params": (
                                None
                                if null_props_params
                                else {
                                    "temperature": 0.800000011920929,
                                    "top_k": 40,
                                    "top_p": 0.949999988079071,
                                    "min_p": 0.05000000074505806,
                                    "max_tokens": -1,
                                    "n_predict": -1,
                                }
                            ),
                        },
                        "model_alias": "Qwen local",
                        "modalities": {"vision": True, "audio": False},
                    }
                self._write_json(payload)
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def _write_json(self, payload: object) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    thread.start()
    return LlamaCppServer(server=server, state=state, thread=thread)
