"""Integration tests for the standalone SEP-2663 MCP Tasks Playground."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from mcp.client import Client
from mcp.client.extension import ClientExtension
from mcp.shared.exceptions import MCPError
from mcp.shared.inbound import (
    CLIENT_CAPABILITIES_META_KEY,
    CLIENT_INFO_META_KEY,
    MCP_METHOD_HEADER,
    PROTOCOL_VERSION_META_KEY,
    encode_header_value,
)
from mcp_types import (
    HEADER_MISMATCH,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    CreateMessageResult,
    ElicitResult,
    Implementation,
    TextContent,
)

from fast_agent.mcp.tasks_extension import (
    GET_TASK_RESULT_ADAPTER,
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    TASKS_EXTENSION,
    CancelledTaskResult,
    CancelTaskRequest,
    CancelTaskRequestParams,
    CancelTaskResult,
    CompletedTaskResult,
    FailedTaskResult,
    GetTaskRequest,
    GetTaskRequestParams,
    GetTaskResult,
    InputRequiredTaskResult,
    ModernCreateTaskResult,
    UpdateTaskRequest,
    UpdateTaskRequestParams,
    UpdateTaskResult,
    WorkingTaskResult,
    server_supports_tasks,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mcp.shared.dispatcher import CallOptions

PLAYGROUND_DIR = Path(__file__).resolve().parents[3] / "examples" / "mcp" / "tasks" / "playground"
PROTOCOL_VERSION = "2026-07-28"


class _TasksCapabilityExtension(ClientExtension):
    """Minimal ClientExtension advertising ``io.modelcontextprotocol/tasks``."""

    identifier = TASKS_EXTENSION


async def _dummy_elicitation_callback(context: Any, params: Any) -> ElicitResult:
    del context, params
    return ElicitResult(action="cancel")


async def _dummy_sampling_callback(context: Any, params: Any) -> CreateMessageResult:
    del context, params
    return CreateMessageResult(
        role="assistant",
        content=TextContent(type="text", text="ok"),
        model="test-model",
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def playground_base_url() -> Iterator[str]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app:app",
                "--app-dir",
                str(PLAYGROUND_DIR),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
        )
        try:
            for _ in range(80):
                if proc.poll() is not None:
                    break
                try:
                    resp = httpx.get(f"{base_url}/health", timeout=2.0)
                    if resp.status_code == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.1)
            else:
                proc.terminate()
                proc.communicate(timeout=5)
                stderr_file.seek(0)
                stderr = stderr_file.read().decode(errors="replace")
                raise RuntimeError(f"Tasks playground failed to start: {stderr}")
            if proc.poll() is not None:
                stderr_file.seek(0)
                stderr = stderr_file.read().decode(errors="replace")
                raise RuntimeError(f"Tasks playground exited early: {stderr}")
            yield base_url
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.communicate(timeout=5)


async def _call_tool_raw_task(
    client: Client, name: str, arguments: dict[str, Any]
) -> tuple[dict[str, Any], ModernCreateTaskResult]:
    """Send ``tools/call`` and return both the raw JSON dict and validated ModernCreateTaskResult."""
    req = CallToolRequest(params=CallToolRequestParams(name=name, arguments=arguments))
    data = req.model_dump(by_alias=True, mode="json", exclude_none=True)
    opts: CallOptions = {}
    client.session._stamp(data, opts)
    raw = await client.session._dispatcher.send_raw_request("tools/call", data["params"], opts)
    return raw, ModernCreateTaskResult.model_validate(raw)


async def _poll_until(
    client: Client,
    task_id: str,
    predicate: Any,
    *,
    timeout: float = 5.0,
) -> GetTaskResult:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        res = await client.session.send_request(
            GetTaskRequest(params=GetTaskRequestParams(task_id=task_id)),
            GET_TASK_RESULT_ADAPTER,
        )
        if predicate(res):
            return res
        if asyncio.get_running_loop().time() >= deadline:
            pytest.fail(f"Timed out waiting for task {task_id!r}; last state={res}")
        await asyncio.sleep(0.03)


def _modern_http_headers(
    method: str,
    *,
    task_id: str | None = None,
    raw_mcp_name: str | None = None,
) -> dict[str, str]:
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": PROTOCOL_VERSION,
        MCP_METHOD_HEADER: method,
    }
    if raw_mcp_name is not None:
        headers["Mcp-Name"] = raw_mcp_name
    elif task_id is not None:
        headers["Mcp-Name"] = encode_header_value(task_id)
    return headers


def _modern_envelope(
    req_id: int,
    method: str,
    params: dict[str, Any],
    *,
    with_tasks_capability: bool = True,
) -> dict[str, Any]:
    caps: dict[str, Any] = {"extensions": {TASKS_EXTENSION: {}}} if with_tasks_capability else {}
    stamped_params = {
        **params,
        "_meta": {
            PROTOCOL_VERSION_META_KEY: PROTOCOL_VERSION,
            CLIENT_INFO_META_KEY: {"name": "tasks-playground-test", "version": "1.0.0"},
            CLIENT_CAPABILITIES_META_KEY: caps,
        },
    }
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": stamped_params}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_capability_negotiation_and_missing_capability_enforcement(
    playground_base_url: str,
) -> None:
    mcp_url = f"{playground_base_url}/r/cap-test/mcp"

    # 1. Client WITHOUT io.modelcontextprotocol/tasks capability
    async with Client(mcp_url, mode="auto") as plain_client:
        assert plain_client.protocol_version == PROTOCOL_VERSION
        assert server_supports_tasks(plain_client.session.server_capabilities)

        # mode="auto" falls back to synchronous CallToolResult
        sync_res = await plain_client.call_tool(
            "run_job", {"name": "quick", "steps": 1, "step_ms": 20, "mode": "auto"}
        )
        assert not sync_res.is_error

        # mode="task", deploy_release, open_manual_task, and tasks/* all reject with -32021
        with pytest.raises(MCPError) as exc_info:
            await plain_client.call_tool(
                "run_job", {"name": "forced", "steps": 1, "step_ms": 20, "mode": "task"}
            )
        assert exc_info.value.code == MISSING_REQUIRED_CLIENT_CAPABILITY

        with pytest.raises(MCPError) as exc_info:
            await plain_client.call_tool("deploy_release", {"service": "api"})
        assert exc_info.value.code == MISSING_REQUIRED_CLIENT_CAPABILITY

        with pytest.raises(MCPError) as exc_info:
            await plain_client.call_tool("open_manual_task", {"title": "manual"})
        assert exc_info.value.code == MISSING_REQUIRED_CLIENT_CAPABILITY

        for req in (
            GetTaskRequest(params=GetTaskRequestParams(task_id="tsk_missing")),
            UpdateTaskRequest(
                params=UpdateTaskRequestParams(
                    task_id="tsk_missing",
                    input_responses={"req-1": ElicitResult(action="accept")},
                )
            ),
            CancelTaskRequest(params=CancelTaskRequestParams(task_id="tsk_missing")),
        ):
            with pytest.raises(MCPError) as exc_info:
                await plain_client.session.send_request(req, UpdateTaskResult)
            assert exc_info.value.code == MISSING_REQUIRED_CLIENT_CAPABILITY

    # 2. subscriptions/listen with taskIds WITHOUT tasks extension -> HTTP 400 + -32021
    async with httpx.AsyncClient(timeout=5.0) as http:
        sub_resp = await http.post(
            mcp_url,
            json=_modern_envelope(
                99,
                "subscriptions/listen",
                {"notifications": {"taskIds": ["tsk_123"]}},
                with_tasks_capability=False,
            ),
            headers=_modern_http_headers("subscriptions/listen"),
        )
        assert sub_resp.status_code == 400
        assert sub_resp.json()["error"]["code"] == MISSING_REQUIRED_CLIENT_CAPABILITY

    # 3. Client WITH tasks extension but WITHOUT elicitation/sampling -> deploy_release rejects -32021
    async with Client(
        mcp_url, mode=PROTOCOL_VERSION, extensions=[_TasksCapabilityExtension()]
    ) as tasks_only_client:
        for approval_mode, expected_cap in (
            ("form", "elicitation"),
            ("url", "elicitation"),
            ("sampling", "sampling"),
            ("multi", "sampling"),
        ):
            with pytest.raises(MCPError) as exc_info:
                await _call_tool_raw_task(
                    tasks_only_client,
                    "deploy_release",
                    {"service": "api", "approval_mode": approval_mode},
                )
            assert exc_info.value.code == MISSING_REQUIRED_CLIENT_CAPABILITY
            assert isinstance(exc_info.value.data, dict)
            assert expected_cap in exc_info.value.data["requiredCapabilities"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_run_job_lifecycles_validation_and_header_enforcement(
    playground_base_url: str,
) -> None:
    mcp_url = f"{playground_base_url}/r/jobs-room/mcp"

    async with Client(
        mcp_url, mode=PROTOCOL_VERSION, extensions=[_TasksCapabilityExtension()]
    ) as client:
        # 1. Strict argument validation -> -32602
        for tool_name, bad_args in (
            ("run_job", {"name": "   "}),
            ("run_job", {"name": "ok", "mode": "bogus"}),
            ("run_job", {"name": "ok", "fail_mode": "explode"}),
            ("run_job", {"name": "ok", "ttl_ms": 0}),
            ("run_job", {"name": "ok", "ttl_ms": -5}),
            ("deploy_release", {"service": "", "approval_mode": "form"}),
            ("deploy_release", {"service": "api", "environment": "qa"}),
            ("deploy_release", {"service": "api", "approval_mode": "magic"}),
            ("open_manual_task", {"title": "  "}),
            ("open_manual_task", {"title": "ok", "ttl_ms": -1}),
        ):
            with pytest.raises(MCPError) as exc_info:
                await _call_tool_raw_task(client, tool_name, bad_args)
            assert exc_info.value.code == INVALID_PARAMS

        # 2. Successful working -> completed with explicit wire "ttlMs": null
        raw, created = await _call_tool_raw_task(
            client,
            "run_job",
            {
                "name": "build-1",
                "steps": 2,
                "step_ms": 30,
                "mode": "task",
                "poll_interval_ms": 50,
            },
        )
        assert raw["resultType"] == "task"
        assert "ttlMs" in raw and raw["ttlMs"] is None
        assert created.ttl_ms is None

        done = await _poll_until(
            client, created.task_id, lambda r: isinstance(r, CompletedTaskResult)
        )
        assert isinstance(done, CompletedTaskResult)
        assert done.ttl_ms is None
        assert done.result["isError"] is False

        # 3. fail_mode="tool_error" -> completed with isError=True
        _, tool_err_task = await _call_tool_raw_task(
            client,
            "run_job",
            {
                "name": "bad-domain",
                "steps": 1,
                "step_ms": 20,
                "mode": "task",
                "fail_mode": "tool_error",
            },
        )
        tool_err_done = await _poll_until(
            client, tool_err_task.task_id, lambda r: isinstance(r, CompletedTaskResult)
        )
        assert isinstance(tool_err_done, CompletedTaskResult)
        assert tool_err_done.result.get("isError") is True

        # 4. fail_mode="rpc_error" -> failed with JSON-RPC error
        _, rpc_err_task = await _call_tool_raw_task(
            client,
            "run_job",
            {
                "name": "bad-rpc",
                "steps": 1,
                "step_ms": 20,
                "mode": "task",
                "fail_mode": "rpc_error",
            },
        )
        rpc_err_done = await _poll_until(
            client, rpc_err_task.task_id, lambda r: isinstance(r, FailedTaskResult)
        )
        assert isinstance(rpc_err_done, FailedTaskResult)
        assert rpc_err_done.error.code == -32603

        # 5. Unknown taskId -> -32602
        with pytest.raises(MCPError) as exc_info:
            await client.session.send_request(
                GetTaskRequest(params=GetTaskRequestParams(task_id="tsk_does_not_exist")),
                GET_TASK_RESULT_ADAPTER,
            )
        assert exc_info.value.code == INVALID_PARAMS

        # 6. TTL expiry -> -32602
        _, short_ttl = await _call_tool_raw_task(
            client,
            "open_manual_task",
            {"title": "expiring", "ttl_ms": 40},
        )
        await asyncio.sleep(0.08)
        with pytest.raises(MCPError) as exc_info:
            await client.session.send_request(
                GetTaskRequest(params=GetTaskRequestParams(task_id=short_ttl.task_id)),
                GET_TASK_RESULT_ADAPTER,
            )
        assert exc_info.value.code == INVALID_PARAMS

        # 7. Missing / mismatched Mcp-Name HTTP header -> HTTP 400 AND JSON-RPC -32020;
        #    literal '%' and base64-sentinel Mcp-Name headers decoded correctly (not -32020!)
        async with httpx.AsyncClient(timeout=5.0) as http:
            for method, params in (
                ("tasks/get", {"taskId": created.task_id}),
                ("tasks/update", {"taskId": created.task_id, "inputResponses": {}}),
                ("tasks/cancel", {"taskId": created.task_id}),
            ):
                missing_hdr = await http.post(
                    mcp_url,
                    json=_modern_envelope(1, method, params),
                    headers=_modern_http_headers(method),
                )
                assert missing_hdr.status_code == 400
                assert missing_hdr.json()["error"]["code"] == HEADER_MISMATCH

                wrong_hdr = await http.post(
                    mcp_url,
                    json=_modern_envelope(2, method, params),
                    headers=_modern_http_headers(method, raw_mcp_name="tsk_wrong_id"),
                )
                assert wrong_hdr.status_code == 400
                assert wrong_hdr.json()["error"]["code"] == HEADER_MISMATCH

            # Literal '%' in taskId must match raw header (not URL-decoded)
            pct_id = "tsk_100%ok"
            pct_resp = await http.post(
                mcp_url,
                json=_modern_envelope(3, "tasks/get", {"taskId": pct_id}),
                headers=_modern_http_headers("tasks/get", raw_mcp_name=pct_id),
            )
            # Passes Mcp-Name validation and reaches handler -> INVALID_PARAMS (unknown task)
            assert pct_resp.json()["error"]["code"] == INVALID_PARAMS

            # Non-ASCII taskId encoded with encode_header_value (=?base64?...?=)
            unicode_id = "tsk_déploiement_🚀"
            b64_hdr = encode_header_value(unicode_id)
            assert b64_hdr.startswith("=?base64?")
            b64_resp = await http.post(
                mcp_url,
                json=_modern_envelope(4, "tasks/get", {"taskId": unicode_id}),
                headers=_modern_http_headers("tasks/get", raw_mcp_name=b64_hdr),
            )
            assert b64_resp.json()["error"]["code"] == INVALID_PARAMS


@pytest.mark.integration
@pytest.mark.asyncio
async def test_multi_mrtr_validation_url_approval_and_room_isolation(
    playground_base_url: str,
) -> None:
    room_a_url = f"{playground_base_url}/r/iso-room-a/mcp"
    room_b_url = f"{playground_base_url}/r/iso-room-b/mcp"

    async with (
        Client(
            room_a_url,
            mode=PROTOCOL_VERSION,
            extensions=[_TasksCapabilityExtension()],
            elicitation_callback=_dummy_elicitation_callback,
            sampling_callback=_dummy_sampling_callback,
        ) as client_a,
        Client(
            room_b_url,
            mode=PROTOCOL_VERSION,
            extensions=[_TasksCapabilityExtension()],
            elicitation_callback=_dummy_elicitation_callback,
            sampling_callback=_dummy_sampling_callback,
        ) as client_b,
    ):
        # 1. deploy_release(approval_mode="multi"): mismatched response type rejected (-32602)
        #    without consuming key, then valid partial + final updates -> completed
        _, deploy_task = await _call_tool_raw_task(
            client_a,
            "deploy_release",
            {
                "service": "billing",
                "environment": "prod",
                "approval_mode": "multi",
                "poll_interval_ms": 50,
            },
        )
        waiting = await _poll_until(
            client_a, deploy_task.task_id, lambda r: isinstance(r, InputRequiredTaskResult)
        )
        assert isinstance(waiting, InputRequiredTaskResult)
        keys = sorted(waiting.input_requests.keys())
        assert len(keys) == 2

        # Send a sampling result for the elicitation key -> -32602 and key NOT consumed!
        with pytest.raises(MCPError) as exc_info:
            await client_a.session.send_request(
                UpdateTaskRequest(
                    params=UpdateTaskRequestParams(
                        task_id=deploy_task.task_id,
                        input_responses={
                            keys[0]: CreateMessageResult(
                                role="assistant",
                                content=TextContent(type="text", text="wrong kind"),
                                model="test-model",
                            )
                        },
                    )
                ),
                UpdateTaskResult,
            )
        assert exc_info.value.code == INVALID_PARAMS

        still_both = await client_a.session.send_request(
            GetTaskRequest(params=GetTaskRequestParams(task_id=deploy_task.task_id)),
            GET_TASK_RESULT_ADAPTER,
        )
        assert isinstance(still_both, InputRequiredTaskResult)
        assert sorted(still_both.input_requests.keys()) == keys

        # Valid partial update answering key[0] plus unknown key (ignored per SEP-2663)
        ack1 = await client_a.session.send_request(
            UpdateTaskRequest(
                params=UpdateTaskRequestParams(
                    task_id=deploy_task.task_id,
                    input_responses={
                        keys[0]: ElicitResult(
                            action="accept", content={"confirm": True, "reason": "LGTM"}
                        ),
                        "unknown-extra-key": ElicitResult(action="accept"),
                    },
                )
            ),
            UpdateTaskResult,
        )
        assert ack1.result_type == "complete"

        still_waiting = await client_a.session.send_request(
            GetTaskRequest(params=GetTaskRequestParams(task_id=deploy_task.task_id)),
            GET_TASK_RESULT_ADAPTER,
        )
        assert isinstance(still_waiting, InputRequiredTaskResult)
        assert list(still_waiting.input_requests.keys()) == [keys[1]]

        # Valid second update answering sampling key -> completed
        ack2 = await client_a.session.send_request(
            UpdateTaskRequest(
                params=UpdateTaskRequestParams(
                    task_id=deploy_task.task_id,
                    input_responses={
                        keys[1]: CreateMessageResult(
                            role="assistant",
                            content=TextContent(type="text", text="Shipped billing v2."),
                            model="test-model",
                        )
                    },
                )
            ),
            UpdateTaskResult,
        )
        assert ack2.result_type == "complete"

        finished = await _poll_until(
            client_a, deploy_task.task_id, lambda r: isinstance(r, CompletedTaskResult)
        )
        assert isinstance(finished, CompletedTaskResult)
        assert "LGTM" in finished.result["content"][0]["text"]
        assert "Shipped billing v2." in finished.result["content"][0]["text"]

        # 2. Form approval with confirm=False -> cancelled
        _, form_reject_task = await _call_tool_raw_task(
            client_a,
            "deploy_release",
            {"service": "payments", "approval_mode": "form", "poll_interval_ms": 50},
        )
        form_wait = await _poll_until(
            client_a, form_reject_task.task_id, lambda r: isinstance(r, InputRequiredTaskResult)
        )
        assert isinstance(form_wait, InputRequiredTaskResult)
        form_key = next(iter(form_wait.input_requests.keys()))
        await client_a.session.send_request(
            UpdateTaskRequest(
                params=UpdateTaskRequestParams(
                    task_id=form_reject_task.task_id,
                    input_responses={
                        form_key: ElicitResult(action="accept", content={"confirm": False})
                    },
                )
            ),
            UpdateTaskResult,
        )
        form_cancelled = await _poll_until(
            client_a, form_reject_task.task_id, lambda r: isinstance(r, CancelledTaskResult)
        )
        assert isinstance(form_cancelled, CancelledTaskResult)

        # 3. Real out-of-band URL approval:
        #    a) client ElicitResult(action="accept") keeps task working until browser POSTs approve
        _, url_approve_task = await _call_tool_raw_task(
            client_a,
            "deploy_release",
            {"service": "search", "approval_mode": "url", "poll_interval_ms": 50},
        )
        url_wait = await _poll_until(
            client_a, url_approve_task.task_id, lambda r: isinstance(r, InputRequiredTaskResult)
        )
        assert isinstance(url_wait, InputRequiredTaskResult)
        url_key, url_req = next(iter(url_wait.input_requests.items()))
        approve_url = url_req.model_dump(by_alias=True)["params"]["url"]

        await client_a.session.send_request(
            UpdateTaskRequest(
                params=UpdateTaskRequestParams(
                    task_id=url_approve_task.task_id,
                    input_responses={url_key: ElicitResult(action="accept")},
                )
            ),
            UpdateTaskResult,
        )
        # Task MUST remain working (not completed!) until browser POSTs approve
        await asyncio.sleep(0.1)
        mid_state = await client_a.session.send_request(
            GetTaskRequest(params=GetTaskRequestParams(task_id=url_approve_task.task_id)),
            GET_TASK_RESULT_ADAPTER,
        )
        assert isinstance(mid_state, WorkingTaskResult)

        async with httpx.AsyncClient(timeout=5.0) as http:
            # Missing decision -> 400 (never defaults to approve!)
            bad_post = await http.post(approve_url, data={})
            assert bad_post.status_code == 400

            # Real browser approve -> 200 and task completes
            ok_post = await http.post(approve_url, data={"decision": "approve"})
            assert ok_post.status_code == 200

            # Replay of same one-shot token -> 409
            replay_post = await http.post(approve_url, data={"decision": "approve"})
            assert replay_post.status_code in (409, 410)

        url_completed = await _poll_until(
            client_a, url_approve_task.task_id, lambda r: isinstance(r, CompletedTaskResult)
        )
        assert isinstance(url_completed, CompletedTaskResult)

        #    b) browser POSTing decision=decline -> task cancelled
        _, url_decline_task = await _call_tool_raw_task(
            client_a,
            "deploy_release",
            {"service": "search-2", "approval_mode": "url", "poll_interval_ms": 50},
        )
        url_wait2 = await _poll_until(
            client_a, url_decline_task.task_id, lambda r: isinstance(r, InputRequiredTaskResult)
        )
        assert isinstance(url_wait2, InputRequiredTaskResult)
        url_key2, url_req2 = next(iter(url_wait2.input_requests.items()))
        decline_url = url_req2.model_dump(by_alias=True)["params"]["url"]

        await client_a.session.send_request(
            UpdateTaskRequest(
                params=UpdateTaskRequestParams(
                    task_id=url_decline_task.task_id,
                    input_responses={url_key2: ElicitResult(action="accept")},
                )
            ),
            UpdateTaskResult,
        )
        async with httpx.AsyncClient(timeout=5.0) as http:
            dec_post = await http.post(decline_url, data={"decision": "decline"})
            assert dec_post.status_code == 200

        url_cancelled = await _poll_until(
            client_a, url_decline_task.task_id, lambda r: isinstance(r, CancelledTaskResult)
        )
        assert isinstance(url_cancelled, CancelledTaskResult)

        # 4. Automated vs manual dashboard overrides + high-entropy root redirect
        _, auto_job = await _call_tool_raw_task(
            client_a,
            "run_job",
            {"name": "slow-auto", "steps": 10, "step_ms": 200, "mode": "task"},
        )
        _, manual_task = await _call_tool_raw_task(
            client_a, "open_manual_task", {"title": "cancellable"}
        )
        async with httpx.AsyncClient(timeout=5.0, follow_redirects=False) as http:
            # High-entropy room redirect from /
            root_resp = await http.get(f"{playground_base_url}/")
            assert root_resp.status_code == 302
            loc = root_resp.headers["location"]
            assert loc.startswith("/r/") and len(loc.removeprefix("/r/")) >= 16

            # Automated task rejects manual 'complete' override with 400
            bad_override = await http.post(
                f"{playground_base_url}/r/iso-room-a/api/tasks/{auto_job.task_id}/action",
                json={"action": "complete"},
            )
            assert bad_override.status_code == 400

            # Automated task allows 'cancel'
            ok_cancel = await http.post(
                f"{playground_base_url}/r/iso-room-a/api/tasks/{auto_job.task_id}/action",
                json={"action": "cancel"},
            )
            assert ok_cancel.status_code == 200

            # Manual input_url ignores spoofed Host header and is invalidated when superseded
            url_action = await http.post(
                f"{playground_base_url}/r/iso-room-a/api/tasks/{manual_task.task_id}/action",
                headers={"Host": "attacker.example"},
                json={"action": "input_url"},
            )
            assert url_action.status_code == 200
            manual_get = await client_a.session.send_request(
                GetTaskRequest(params=GetTaskRequestParams(task_id=manual_task.task_id)),
                GET_TASK_RESULT_ADAPTER,
            )
            assert isinstance(manual_get, InputRequiredTaskResult)
            _, manual_url_req = next(iter(manual_get.input_requests.items()))
            superseded_url = manual_url_req.model_dump(by_alias=True)["params"]["url"]
            assert "attacker.example" not in superseded_url
            assert superseded_url.startswith(playground_base_url)

            # Supersede with input_form -> old approval URL is invalidated (410)
            form_action = await http.post(
                f"{playground_base_url}/r/iso-room-a/api/tasks/{manual_task.task_id}/action",
                json={"action": "input_form", "message": "operator form"},
            )
            assert form_action.status_code == 200
            stale_post = await http.post(superseded_url, data={"decision": "approve"})
            assert stale_post.status_code == 410

            # Polling an input_required task from a tasks-only client (no elicitation) -> -32021
            async with Client(
                room_a_url,
                mode=PROTOCOL_VERSION,
                extensions=[_TasksCapabilityExtension()],
            ) as tasks_only_client:
                with pytest.raises(MCPError) as cap_exc:
                    await tasks_only_client.session.send_request(
                        GetTaskRequest(params=GetTaskRequestParams(task_id=manual_task.task_id)),
                        GET_TASK_RESULT_ADAPTER,
                    )
                assert cap_exc.value.code == MISSING_REQUIRED_CLIENT_CAPABILITY

            # Manual task allows 'progress' (and clears outstanding manual input)
            ok_progress = await http.post(
                f"{playground_base_url}/r/iso-room-a/api/tasks/{manual_task.task_id}/action",
                json={"action": "progress", "message": "operator step"},
            )
            assert ok_progress.status_code == 200

        # 5. Cooperative tasks/cancel
        cancel_ack = await client_a.session.send_request(
            CancelTaskRequest(params=CancelTaskRequestParams(task_id=manual_task.task_id)),
            CancelTaskResult,
        )
        assert cancel_ack.result_type == "complete"
        cancelled = await _poll_until(
            client_a, manual_task.task_id, lambda r: isinstance(r, CancelledTaskResult)
        )
        assert isinstance(cancelled, CancelledTaskResult)

        # 6. Room isolation: room B cannot read, update, or cancel room A's tasks
        for req in (
            GetTaskRequest(params=GetTaskRequestParams(task_id=deploy_task.task_id)),
            UpdateTaskRequest(
                params=UpdateTaskRequestParams(
                    task_id=deploy_task.task_id,
                    input_responses={"req-1": ElicitResult(action="accept")},
                )
            ),
            CancelTaskRequest(params=CancelTaskRequestParams(task_id=deploy_task.task_id)),
        ):
            with pytest.raises(MCPError) as exc_info:
                await client_b.session.send_request(req, UpdateTaskResult)
            assert exc_info.value.code == INVALID_PARAMS


@pytest.mark.integration
@pytest.mark.asyncio
async def test_room_slugs_client_identity_config_toggle_and_sse_pulses(
    playground_base_url: str,
) -> None:
    """Verify /new room slugs, client identity tracking, /api/config toggles, and SSE pulses."""
    async with httpx.AsyncClient(timeout=5.0, follow_redirects=False) as http:
        for path in ("/", "/new"):
            resp = await http.get(f"{playground_base_url}{path}")
            assert resp.status_code == 302
            assert resp.headers.get("cache-control") == "no-store"
            loc = resp.headers["location"]
            assert loc.startswith("/r/")
            slug = loc.removeprefix("/r/")
            assert len(slug) >= 16
            assert slug.count("-") == 2

    room_id = "lab-upgrade-room"
    room_mcp_url = f"{playground_base_url}/r/{room_id}/mcp?client=beta"
    sse_events: list[dict[str, Any]] = []
    sse_connected = asyncio.Event()
    sse_stop = asyncio.Event()

    async def _collect_sse() -> None:
        async with (
            httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=None)) as stream_http,
            stream_http.stream("GET", f"{playground_base_url}/r/{room_id}/api/events") as resp,
        ):
            assert resp.status_code == 200
            async for line in resp.aiter_lines():
                if sse_stop.is_set():
                    break
                if line.startswith("data: "):
                    payload = json.loads(line.removeprefix("data: "))
                    sse_events.append(payload)
                    if payload.get("kind") == "connected":
                        sse_connected.set()

    sse_task = asyncio.create_task(_collect_sse())
    try:
        await asyncio.wait_for(sse_connected.wait(), timeout=3.0)

        async with (
            httpx.AsyncClient(timeout=5.0) as http,
            Client(
                room_mcp_url,
                mode=PROTOCOL_VERSION,
                client_info=Implementation(name="fast-agent-test", version="0.10.99"),
                extensions=[_TasksCapabilityExtension()],
                elicitation_callback=_dummy_elicitation_callback,
            ) as client,
        ):
            # 1. Client identity (?client=beta + clientInfo) recorded on tasks & RPC log
            _, manual_task = await _call_tool_raw_task(
                client, "open_manual_task", {"title": "identity-check"}
            )
            state_resp = await http.get(f"{playground_base_url}/r/{room_id}/api/state")
            assert state_resp.status_code == 200
            state = state_resp.json()
            assert state["asyncTasksEnabled"] is True
            assert state["pollIntervalMs"] == 1000
            created = next(t for t in state["tasks"] if t["taskId"] == manual_task.task_id)
            assert created["client"] == "beta (fast-agent-test 0.10.99)"
            assert created["clientName"] == "fast-agent-test"
            assert created["clientVersion"] == "0.10.99"
            assert created["clientLabel"] == "beta"
            assert any(
                e.get("method") == "tools/call"
                and e.get("taskId") == manual_task.task_id
                and e.get("client") == "beta (fast-agent-test 0.10.99)"
                for e in state["rpcLog"]
            )

            # 2. Trigger input_required + tasks/get poll + tasks/update to verify SSE pulses
            form_resp = await http.post(
                f"{playground_base_url}/r/{room_id}/api/tasks/{manual_task.task_id}/action",
                json={"action": "input_form", "message": "Approve check"},
            )
            assert form_resp.status_code == 200

            polled = await client.session.send_request(
                GetTaskRequest(params=GetTaskRequestParams(task_id=manual_task.task_id)),
                GET_TASK_RESULT_ADAPTER,
            )
            assert isinstance(polled, InputRequiredTaskResult)
            req_key = next(iter(polled.input_requests.keys()))

            await client.session.send_request(
                UpdateTaskRequest(
                    params=UpdateTaskRequestParams(
                        task_id=manual_task.task_id,
                        input_responses={
                            req_key: ElicitResult(action="accept", content={"confirm": True})
                        },
                    )
                ),
                UpdateTaskResult,
            )

            # 3. POST /api/config: pollIntervalMs override updates live & newly created tasks
            bad_cfg = await http.post(
                f"{playground_base_url}/r/{room_id}/api/config",
                json={"pollIntervalMs": 100},
            )
            assert bad_cfg.status_code == 400
            bad_bool = await http.post(
                f"{playground_base_url}/r/{room_id}/api/config",
                json={"asyncTasksEnabled": "nope"},
            )
            assert bad_bool.status_code == 400
            bad_combined = await http.post(
                f"{playground_base_url}/r/{room_id}/api/config",
                json={"asyncTasksEnabled": False, "pollIntervalMs": 100},
            )
            assert bad_combined.status_code == 400
            unchanged_state = (
                await http.get(f"{playground_base_url}/r/{room_id}/api/state")
            ).json()
            assert unchanged_state["asyncTasksEnabled"] is True

            cfg_poll = await http.post(
                f"{playground_base_url}/r/{room_id}/api/config",
                json={"pollIntervalMs": 2500},
            )
            assert cfg_poll.status_code == 200
            assert cfg_poll.json() == {"asyncTasksEnabled": True, "pollIntervalMs": 2500}

            polled_after_cfg = await client.session.send_request(
                GetTaskRequest(params=GetTaskRequestParams(task_id=manual_task.task_id)),
                GET_TASK_RESULT_ADAPTER,
            )
            assert polled_after_cfg.poll_interval_ms == 2500

            _, job_with_override = await _call_tool_raw_task(
                client,
                "run_job",
                {"name": "cadence-test", "steps": 1, "step_ms": 20, "mode": "auto"},
            )
            assert job_with_override.poll_interval_ms == 2500

            # 4. POST /api/config: asyncTasksEnabled=False -> run_job(auto) runs sync, task errors
            cfg_off = await http.post(
                f"{playground_base_url}/r/{room_id}/api/config",
                json={"asyncTasksEnabled": False},
            )
            assert cfg_off.status_code == 200
            assert cfg_off.json()["asyncTasksEnabled"] is False

            sync_auto = await client.call_tool(
                "run_job", {"name": "sync-fallback", "steps": 2, "step_ms": 10, "mode": "auto"}
            )
            assert isinstance(sync_auto, CallToolResult)
            assert sync_auto.is_error is False
            assert any(
                isinstance(block, TextContent) and "completed immediately" in block.text
                for block in sync_auto.content
            )

            with pytest.raises(MCPError) as disabled_exc:
                await _call_tool_raw_task(
                    client, "run_job", {"name": "forced-task", "mode": "task"}
                )
            assert disabled_exc.value.code == INTERNAL_ERROR

            spawn_blocked = await http.post(
                f"{playground_base_url}/r/{room_id}/api/tasks",
                json={"title": "blocked-manual"},
            )
            assert spawn_blocked.status_code == 409

            # Re-enable asyncTasksEnabled=True -> async task creation works again
            cfg_on = await http.post(
                f"{playground_base_url}/r/{room_id}/api/config",
                json={"asyncTasksEnabled": True},
            )
            assert cfg_on.status_code == 200
            assert cfg_on.json()["asyncTasksEnabled"] is True

            _, restored_task = await _call_tool_raw_task(
                client,
                "run_job",
                {"name": "restored-async", "steps": 1, "step_ms": 20, "mode": "auto"},
            )
            assert restored_task.result_type == "task"

            # Verify pollCount incremented in /api/state
            final_state = (await http.get(f"{playground_base_url}/r/{room_id}/api/state")).json()
            assert final_state["pollCount"] >= 2

        # Allow buffered SSE events to flush
        await asyncio.sleep(0.15)
        kinds = {ev.get("kind") for ev in sse_events}
        assert "task_event" in kinds
        assert "input_event" in kinds
        assert "poll_event" in kinds
        assert any(
            ev.get("kind") == "task_event" and ev.get("event") == "created" for ev in sse_events
        )
        assert any(
            ev.get("kind") == "input_event" and ev.get("event") == "requested" for ev in sse_events
        )
        assert any(
            ev.get("kind") == "input_event" and ev.get("event") == "responded" for ev in sse_events
        )
        assert any(ev.get("kind") == "poll_event" and ev.get("fault") is False for ev in sse_events)
    finally:
        sse_stop.set()
        sse_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await sse_task


def test_trusted_base_url_prefers_custom_domain_over_hf_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HF Spaces sets SPACE_HOST to comma-separated hosts when a custom domain is attached."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("tasks_playground_app", PLAYGROUND_DIR / "app.py")
    assert spec is not None and spec.loader is not None
    sys.path.insert(0, str(PLAYGROUND_DIR))
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if str(PLAYGROUND_DIR) in sys.path:
            sys.path.remove(str(PLAYGROUND_DIR))

    monkeypatch.delenv("PUBLIC_BASE_URL", raising=False)
    monkeypatch.setenv(
        "SPACE_HOST", "evalstate-mcp-tasks-playground.hf.space,mcp-tasks.fast-agent.ai"
    )
    assert mod._trusted_base_url() == "https://mcp-tasks.fast-agent.ai"

    monkeypatch.setenv("SPACE_HOST", "evalstate-mcp-tasks-playground.hf.space")
    assert mod._trusted_base_url() == "https://evalstate-mcp-tasks-playground.hf.space"


def test_playground_prompts_include_room_dashboard_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prompt templates include the browser lab dashboard URL for public and private rooms."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "tasks_playground_app_url", PLAYGROUND_DIR / "app.py"
    )
    assert spec is not None and spec.loader is not None
    sys.path.insert(0, str(PLAYGROUND_DIR))
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if str(PLAYGROUND_DIR) in sys.path:
            sys.path.remove(str(PLAYGROUND_DIR))

    monkeypatch.delenv("PUBLIC_BASE_URL", raising=False)
    monkeypatch.setenv("SPACE_HOST", "mcp-tasks.fast-agent.ai")

    assert "https://mcp-tasks.fast-agent.ai/" in mod.tasks_test_plan()
    assert "https://mcp-tasks.fast-agent.ai/" in mod.input_required_walkthrough()

    token = mod.current_room_id.set("demo-room-42")
    try:
        assert "https://mcp-tasks.fast-agent.ai/?room=demo-room-42" in mod.tasks_test_plan()
        assert (
            "https://mcp-tasks.fast-agent.ai/?room=demo-room-42" in mod.input_required_walkthrough()
        )
    finally:
        mod.current_room_id.reset(token)
