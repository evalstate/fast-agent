"""Reproduce the offline ATIF samples from a fast-agent checkout. No uploads."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import atif
import pytest

UNIT = "tests/unit/fast_agent/trace"
CLI = "tests/integration/cli"
CASES = {
    "01-tool-truncation/page": f"{UNIT}/test_input_preparation.py::test_file_paging_reports_line_recovery",
    "01-tool-truncation/text": f"{UNIT}/test_input_preparation.py::test_generic_truncation_counts_canonical_text_not_media",
    "01-tool-truncation/hook": f"{UNIT}/test_atif_scope.py::test_passthrough_preserves_receipt_and_records_edited_observation",
    "02-image-fitting/staged": f"{UNIT}/test_media_observations.py::test_staged_media_is_an_ordered_observation_not_native_content[True]",
    "02-image-fitting/capability": f"{UNIT}/test_input_preparation.py::test_capability_removal_is_not_noted_during_speculative_sanitization",
    "02-image-fitting/budget": f"{UNIT}/test_provider_image_fit.py::test_provider_budget_trace_matches_omitted_resized_and_kept_images",
    "02-image-fitting/retry": f"{UNIT}/test_provider_image_fit.py::test_provider_http_413_trace_matches_smaller_resend",
    "03-stream-retry/timing": f"{UNIT}/test_inference.py::test_stream_retry_bounds_exclude_backoff_but_trajectory_includes_it",
    "03-stream-retry/timeout": f"{UNIT}/test_stream_recovery.py::test_stream_retry_retains_the_received_usage[77]",
    "03-stream-retry/unknown": f"{UNIT}/test_stream_recovery.py::test_stream_retry_retains_the_received_usage[None]",
    "03-stream-retry/warming": f"{UNIT}/test_inference.py::test_cache_warming_is_a_child_charge_not_a_user_turn",
    "04-compaction/committed": f"{UNIT}/test_atif_runtime.py::test_compaction_charges_child_even_if_archive_fails[True]",
    "04-compaction/failed": f"{UNIT}/test_atif_runtime.py::test_compaction_charges_child_even_if_archive_fails[False]",
    "05-interrupted-tools/complete": f"{CLI}/test_atif_v2_vertical_slice.py::test_dual_atif_outputs_capture_one_tool_loop",
    "05-interrupted-tools/killed": f"{CLI}/test_atif_v2_vertical_slice.py::test_atif_hard_kill_leaves_a_readable_partial_tool_batch",
    "05-interrupted-tools/cancelled": f"{CLI}/test_atif_v2_vertical_slice.py::test_live_cancel_does_not_turn_synthetic_errors_into_receipts",
    "06-subagents/child": f"{UNIT}/test_atif_scope.py::test_unsaved_clone_links_to_the_declaring_action[True]",
    "06-subagents/failed": f"{UNIT}/test_atif_scope.py::test_failed_spawn_still_has_a_child_without_exporting_the_exception",
    "07-herdr": f"{CLI}/test_atif_herdr.py::test_local_workers_inherit_only_live_capture",
    "08-code-mode/nested": f"{UNIT}/test_actions.py::test_ptc_search_and_local_call_are_nested_not_extra_agent_steps",
    "09-mcp-events/events": f"{UNIT}/test_async_sources.py::test_event_poll_outlives_subscribe_action_and_reports_only_actual_drains",
    "09-mcp-events/tasks": f"{UNIT}/test_async_sources.py::test_task_completion_and_resume_keep_local_handle_not_bearer",
    "09-mcp-events/sampling": f"{UNIT}/test_async_sources.py::test_sampling_uses_only_live_dispatch_and_latest_input",
}


def paged_read(work: Path) -> None:
    """Run the CLI with the local passthrough model and the real file tool."""
    work.mkdir()
    lines = (f"line {i:04}: {'x' * 84}\n" for i in range(1, 401))
    (work / "lines.txt").write_text("".join(lines), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "fast_agent.cli",
            "--no-update-check",
            "go",
            "--model",
            "passthrough",
            "--no-home",
            "--shell",
            "--no-subagents",
            "--trajectory-output",
            "trajectory.json",
            "--atif2",
            "trajectory.atif.jsonl",
            "-m",
            '***CALL_TOOL read_text_file {"path":"lines.txt"}',
        ],
        cwd=work,
        env={"HOME": str(work), "PATH": os.defpath, "TERM": "dumb", "PYTHONUTF8": "1"},
        stdout=subprocess.DEVNULL,
        check=True,
    )


class Outputs:
    """Locate fixture directories by test ID, independent of pytest's directory names."""

    def __init__(self) -> None:
        self.paths: dict[str, Path] = {}

    def pytest_runtest_teardown(self, item: pytest.Function) -> None:
        work = item.funcargs["tmp_path"]
        assert isinstance(work, Path)
        self.paths[item.nodeid] = work


def collect(work: Path, destination: Path) -> None:
    files = [
        *work.rglob("*.atif.jsonl"),
        *work.rglob("*.atif-e.jsonl"),
        *work.glob("trajectory.json"),
    ]
    if not files:
        raise RuntimeError(f"No trace in {work}")
    for path in files:
        errors = [f for f in atif.validate(path) if f.severity == atif.Severity.ERROR]
        if errors:
            raise ValueError(f"{path.name}: {errors}")
        target = destination / path.relative_to(work)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory for the raw traces")
    args = parser.parse_args()
    args.output.mkdir()
    outputs = Outputs()
    with tempfile.TemporaryDirectory(prefix="atif-demo-") as tmp:
        work = Path(tmp)
        tests = ["-q", "--basetemp", str(work / "cases"), *CASES.values()]
        if pytest.main(tests, plugins=[outputs]) != pytest.ExitCode.OK:
            raise SystemExit("Fixture tests failed")
        for name, node in CASES.items():
            collect(outputs.paths[node], args.output / name)
        paged_read(work / "cli")
        collect(work / "cli", args.output / "01-tool-truncation/cli")


if __name__ == "__main__":
    main()
