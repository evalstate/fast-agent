"""Reproduce the offline ATIF samples from a fast-agent checkout. No uploads."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import atif
import pytest

from fast_agent.trace.blobs import MediaStore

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
    "02-image-fitting/duplicate-retry": f"{UNIT}/test_provider_image_fit.py::test_413_retry_keeps_one_resized_duplicate_in_its_original_slot",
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
    "10-capture-metadata/instructions": f"{UNIT}/test_atif_scope.py::test_initial_resolved_instructions_are_recorded_once",
    "11-tool-failures/rejected-default": f"{UNIT}/test_actions.py::test_denied_or_unavailable_calls_do_not_dispatch[False-ToolAgent]",
    "11-tool-failures/rejected-excluded": f"{UNIT}/test_actions.py::test_denied_or_unavailable_calls_do_not_dispatch[True-ToolAgent]",
    "11-tool-failures/returned-default": f"{UNIT}/test_actions.py::test_ptc_failure_reconciles_with_v1_without_replaying_the_tool[default]",
    "11-tool-failures/returned-excluded": f"{UNIT}/test_actions.py::test_ptc_failure_reconciles_with_v1_without_replaying_the_tool[excluded]",
    "11-tool-failures/exception": f"{UNIT}/test_actions.py::test_raised_dispatch_is_not_the_error_result_synthesized_by_mcp",
    "12-attachments/png-resave": f"{UNIT}/test_media_attachment.py::test_attachment_trace_describes_prepared_image[png-resave]",
    "12-attachments/bmp-to-png": f"{UNIT}/test_media_attachment.py::test_attachment_trace_describes_prepared_image[bmp-to-png]",
    "12-attachments/document": f"{UNIT}/test_media_attachment.py::test_binary_attachment_retains_prepared_document_only",
    "12-attachments/parallel": f"{UNIT}/test_media_attachment.py::test_parallel_equal_bytes_are_distinct_staged_occurrences",
    "12-attachments/nested": f"{UNIT}/test_media_attachment.py::test_nested_attachments_reference_nested_action_receipts[False]",
    "12-attachments/excluded": f"{UNIT}/test_media_attachment.py::test_nested_attachments_reference_nested_action_receipts[True]",
    "12-attachments/unchanged": f"{UNIT}/test_provider_image_fit.py::test_attachment_blob_precedes_request_fitting[unchanged]",
    "12-attachments/resized": f"{UNIT}/test_provider_image_fit.py::test_attachment_blob_precedes_request_fitting[resized]",
    "13-repetition-guard/stream": f"{UNIT}/test_chat_repetition.py::test_recovery_after_three_rejections[GenericLLM]",
    "13-repetition-guard/long-cycle": f"{UNIT}/test_chat_repetition.py::test_nonstream_replacement_retains_final_receipt_and_stays_nonstream",
    "13-repetition-guard/exhausted": f"{UNIT}/test_chat_repetition.py::test_unmetered_exhaustion_is_terminal[3]",
    "14-canonical-actions/files": f"{UNIT}/test_canonical_filesystem.py::test_read_write_edit_evidence[local]",
    "14-canonical-actions/patch": f"{UNIT}/test_canonical_filesystem.py::test_ordered_patch_has_no_staging_paths_or_payloads[local]",
    "14-canonical-actions/shell": f"{UNIT}/test_canonical_shell.py::test_freeform_uses_dispatched_command_and_actual_failure",
    "14-canonical-actions/process": f"{UNIT}/test_canonical_shell.py::test_yield_is_not_a_timeout_and_lifecycle_uses_live_handle",
    "14-canonical-actions/code-mode": f"{UNIT}/test_canonical_mcp.py::test_code_mode_separates_script_search_and_resolved_mcp[code]",
    "14-canonical-actions/skills": f"{UNIT}/test_canonical_skills.py::test_read_skill_uses_registered_manifest_not_filename",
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


def check_finding(finding: atif.Finding) -> None:
    if finding.severity.at_least("WARNING"):
        raise ValueError(f"ATIF {finding.rule_id} at line {finding.line}")


def verify_media(trace: Path) -> tuple[str, ...]:
    store = MediaStore(trace.parent)
    for record in atif.iter_raw_records(trace, unknown="error", on_finding=check_finding):
        store.verify(record)
    return store.verified_blob_uris()


def collect(work: Path, destination: Path) -> None:
    files = sorted(
        {*work.rglob("*.atif.jsonl"), *work.rglob("*.atif-e.jsonl"), *work.rglob("trajectory.json")}
    )
    if not files:
        raise RuntimeError(f"No trace in {work}")

    dependencies: set[Path] = set()
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular trace file: {path.name}")
        errors = [f for f in atif.validate(path) if f.severity == atif.Severity.ERROR]
        if errors:
            raise ValueError(f"{path.name}: {errors}")
        if path.suffix != ".json":
            # Only typed fast-agent media locations are considered, not arbitrary tool JSON.
            # The verifier rejects noncanonical paths, links and length/digest mismatches.
            dependencies.update(path.parent / uri for uri in verify_media(path))

    if destination.exists(follow_symlinks=False):
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "case"
        for path in [*files, *sorted(dependencies)]:
            target = staged / path.relative_to(work)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target, follow_symlinks=False)
        for path in files:
            if path.suffix != ".json":
                # Check the copied bytes in their new relative layout before publishing.
                verify_media(staged / path.relative_to(work))
        staged.rename(destination)


def write_attachment_previews(root: Path) -> None:
    """Keep browsable copies with the attachment examples, outside each trace directory."""
    attachments = root / "12-attachments"
    previews = attachments / "previews"
    cases = sorted(attachments.iterdir())
    previews.mkdir()
    for case in cases:
        (trace,) = case.glob("*.atif.jsonl")
        uris = verify_media(trace)
        if not uris:  # Excluded tool error.
            continue
        (uri,) = uris  # Each fixture retains at most one distinct blob.
        source = case / uri
        # Use fixture names and the actual format, never a recorded filename.
        with source.open("rb") as stream:
            signature = stream.read(8)
        if signature == b"\x89PNG\r\n\x1a\n":
            suffix = ".png"
        elif signature.startswith(b"%PDF-"):
            suffix = ".pdf"
        else:
            raise ValueError("Unexpected attachment fixture format")
        shutil.copyfile(source, previews / (case.name + suffix))


def write_checksums(root: Path) -> None:
    with (root / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as sums:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path != root / "SHA256SUMS":
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                sums.write(f"{digest}  {path.relative_to(root).as_posix()}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory for the raw traces")
    args = parser.parse_args()
    destination = args.output.absolute()
    if destination.exists(follow_symlinks=False):
        raise FileExistsError(destination)
    with (
        tempfile.TemporaryDirectory(prefix="atif-demo-") as tmp,
        tempfile.TemporaryDirectory(dir=destination.parent) as staging,
    ):
        work = Path(tmp)
        home = work / "home"
        home.mkdir()
        bundle = Path(staging) / "bundle"
        bundle.mkdir(mode=0o700)
        outputs = Outputs()
        tests = ["-q", "--basetemp", str(work / "cases"), *CASES.values()]
        # Run fixture processes without caller credentials, provider settings or home config.
        with pytest.MonkeyPatch.context() as patch:
            for key in list(os.environ):
                patch.delenv(key)
            patch.setenv("HOME", str(home))
            patch.setenv("PATH", os.defpath)
            patch.setenv("TERM", "dumb")
            patch.setenv("PYTHONUTF8", "1")
            patch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
            if (
                pytest.main(
                    ["-p", "pytest_asyncio.plugin", "-p", "anyio.pytest_plugin", *tests],
                    plugins=[outputs],
                )
                != pytest.ExitCode.OK
            ):
                raise SystemExit("Fixture tests failed")
        for name, node in CASES.items():
            collect(outputs.paths[node], bundle / name)
        paged_read(work / "cli")
        collect(work / "cli", bundle / "01-tool-truncation/cli")
        write_attachment_previews(bundle)
        write_checksums(bundle)
        bundle.rename(destination)


if __name__ == "__main__":
    main()
