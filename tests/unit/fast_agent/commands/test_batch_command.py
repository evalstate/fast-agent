import asyncio
import json
import sys
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from typer._click.utils import strip_ansi
from typer.testing import CliRunner, Result

import fast_agent.io.source_resolver as source_resolver
from fast_agent.batch.structured import StructuredBatchOptions, run_parallel_structured_batch
from fast_agent.batch.summary import BatchSummary
from fast_agent.cli.commands.batch import _build_trackio_options
from fast_agent.cli.main import app


class FakeHfFileSystem:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    def open(self, path: str, mode: str = "rb") -> BytesIO:
        return BytesIO(self.files[path])


class RecordingBatchMonitor:
    def __init__(self) -> None:
        self.events: list[tuple[str, int]] = []

    def start(self, options: StructuredBatchOptions, selected_rows: int) -> None:
        self.events.append(("start", selected_rows))

    def row(self, summary: BatchSummary) -> None:
        self.events.append(("row", summary.processed_rows))

    def complete(self, payload: Mapping[str, Any]) -> None:
        processed_rows = payload.get("processed_rows")
        assert isinstance(processed_rows, int)
        self.events.append(("complete", processed_rows))

    def close(self) -> None:
        self.events.append(("close", 0))


def _make_home(tmp_path: Path) -> Path:
    home = tmp_path / "env"
    home.mkdir(exist_ok=True)
    return home


def _write_batch_files(
    tmp_path: Path,
    *,
    rows: str | None = '{"id":"1","x":2}\n',
    schema: str | None = None,
    template: str | None = None,
) -> tuple[Path, Path, Path, Path]:
    input_path = tmp_path / "rows.jsonl"
    output_path = tmp_path / "out.jsonl"
    schema_path = tmp_path / "schema.json"
    template_path = tmp_path / "row.md"
    if rows is not None:
        input_path.write_text(rows, encoding="utf-8")
    if schema is not None:
        schema_path.write_text(schema, encoding="utf-8")
    if template is not None:
        template_path.write_text(template, encoding="utf-8")
    return input_path, output_path, schema_path, template_path


def _invoke_batch(
    tmp_path: Path,
    *,
    input_arg: str | Path,
    output_path: Path,
    extra_args: list[str] | None = None,
    model: str | None = "passthrough",
) -> Result:
    home = _make_home(tmp_path)
    args = [
        "--no-update-check",
        "--home",
        str(home),
        "batch",
        "run",
        "--input",
        str(input_arg),
        "--output",
        str(output_path),
    ]
    if model is not None:
        args.extend(["--model", model])
    if extra_args:
        args.extend(extra_args)
    args.append("--no-final-summary")
    return CliRunner().invoke(app, args)


def test_batch_run_direct_mode_with_passthrough(tmp_path: Path) -> None:
    input_path, output_path, schema_path, template_path = _write_batch_files(
        tmp_path, schema='{"type":"object"}', template="{{row_json}}"
    )
    result = _invoke_batch(
        tmp_path,
        input_arg=input_path,
        output_path=output_path,
        extra_args=[
            "--json-schema",
            str(schema_path),
            "--template",
            str(template_path),
            "--id-field",
            "id",
            "--include-input",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "id": "1",
        "row_number": 1,
        "ok": True,
        "result": {"id": "1", "x": 2},
        "error": None,
        "input": {"id": "1", "x": 2},
    }


def test_batch_trackio_options_default_to_progress_interval() -> None:
    options = _build_trackio_options(
        project="demo",
        name="run-1",
        group="phase-a",
        space_id=None,
        server_url=None,
        trackio_every=None,
        progress_every=25,
        config={"dataset": "pilot"},
        disabled=False,
    )

    assert options is not None
    assert options.project == "demo"
    assert options.name == "run-1"
    assert options.group == "phase-a"
    assert options.log_every == 25
    assert options.config == {"dataset": "pilot"}


@pytest.mark.parametrize(
    ("input_name", "write_input", "extra_args_fn", "expected_error_fn"),
    [
        pytest.param(
            "missing.jsonl",
            False,
            lambda _tmp: [],
            lambda tmp: f"Error: Input file not found: {tmp / 'missing.jsonl'}",
            id="missing-jsonl-input",
        ),
        pytest.param(
            "missing.parquet",
            False,
            lambda _tmp: ["--parallel", "2"],
            lambda tmp: f"Error: Input file not found: {tmp / 'missing.parquet'}",
            id="missing-parquet-parallel-input",
        ),
        pytest.param(
            "rows.jsonl",
            True,
            lambda tmp: ["--template", str(tmp / "missing.md")],
            lambda tmp: f"Error: File not found: {tmp / 'missing.md'}",
            id="missing-template",
        ),
    ],
)
def test_batch_run_missing_file_reports_error_without_traceback(
    tmp_path: Path,
    input_name: str,
    write_input: bool,
    extra_args_fn,
    expected_error_fn,
) -> None:
    input_path = tmp_path / input_name
    output_path = tmp_path / "out.jsonl"
    if write_input:
        input_path.write_text('{"id":"1","x":2}\n', encoding="utf-8")

    result = _invoke_batch(
        tmp_path,
        input_arg=input_path,
        output_path=output_path,
        extra_args=extra_args_fn(tmp_path),
    )

    assert result.exit_code == 1
    assert expected_error_fn(tmp_path) in result.output
    assert "Traceback" not in result.output
    assert not output_path.exists()


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--limit", "-1"),
        ("--offset", "-1"),
        ("--sample", "-1"),
        ("--seed", "-1"),
        ("--max-errors", "-1"),
        ("--parallel", "0"),
        ("--progress-every", "0"),
        ("--trackio-every", "0"),
    ],
)
def test_batch_run_rejects_invalid_numbers_before_checking_input(
    tmp_path: Path, option: str, value: str
) -> None:
    output_path = tmp_path / "out.jsonl"
    result = _invoke_batch(
        tmp_path,
        input_arg=tmp_path / "missing.jsonl",
        output_path=output_path,
        extra_args=[option, value],
    )

    assert result.exit_code == 2, result.output
    assert option in strip_ansi(result.output)
    assert not output_path.exists()


@pytest.mark.parametrize(
    ("setup_fn", "expected_exit_code", "expected_error"),
    [
        pytest.param(
            lambda tmp: (
                tmp / "rows.jsonl",
                tmp / "out.jsonl",
                "passthrough",
                ["--run-name", "run-1"],
            ),
            2,
            "Trackio options require --project or --trackio-project",
            id="trackio-detail-options-require-project",
        ),
        pytest.param(
            lambda tmp: (
                tmp / "rows.jsonl",
                tmp / "out.jsonl",
                "passthrough",
                ["--prompt", "prompt", "--template", str(tmp / "row.md")],
            ),
            2,
            "--prompt and --template cannot be used together",
            id="prompt-and-template-together",
        ),
        pytest.param(
            lambda tmp: (
                tmp / "rows.jsonl",
                tmp / "work" / "out.jsonl",
                "passthrough",
                [
                    "--template",
                    str(tmp / "row.md"),
                    "--parallel",
                    "2",
                    "--work-dir",
                    str(tmp / "work"),
                ],
            ),
            None,
            "--output must be outside --work-dir for parallel batches",
            id="parallel-output-inside-work-dir",
        ),
        pytest.param(
            lambda tmp: (
                tmp / "rows.jsonl",
                tmp / "out.jsonl",
                None,
                [
                    "--agent-card",
                    str(tmp / "agent.md"),
                    "--instruction",
                    str(tmp / "instruction.md"),
                    "--json-schema",
                    str(tmp / "schema.json"),
                ],
            ),
            None,
            "--agent-card and --instruction cannot be used together",
            id="instruction-with-agent-card",
        ),
        pytest.param(
            lambda tmp: (
                tmp / "rows.jsonl",
                tmp / "out.jsonl",
                None,
                ["--agent", "extractor", "--json-schema", str(tmp / "schema.json")],
            ),
            None,
            "--agent requires --agent-card",
            id="agent-without-agent-card",
        ),
        pytest.param(
            lambda tmp: (
                tmp / "rows.parquet",
                tmp / "out.jsonl",
                None,
                ["--sql", "SELECT * FROM input", "--limit", "1"],
            ),
            None,
            "--sql cannot be used with --limit, --offset, or --sample",
            id="sql-with-limit",
        ),
        pytest.param(
            lambda tmp: (
                tmp / "rows.jsonl",
                tmp / "out.jsonl",
                None,
                ["--hf-dataset", "owner/dataset"],
            ),
            None,
            "--hf-dataset requires --export-traces",
            id="hf-dataset-requires-export-traces",
        ),
        pytest.param(
            lambda tmp: (
                tmp / "rows.jsonl",
                tmp / "out.jsonl",
                None,
                [
                    "--export-traces",
                    str(tmp / "traces"),
                    "--hf-dataset",
                    "   ",
                    "--hf-dataset-path",
                    "runs/",
                ],
            ),
            None,
            "--hf-dataset-path requires --hf-dataset",
            id="blank-hf-dataset-for-dataset-path",
        ),
    ],
)
def test_batch_run_cli_validation_errors(
    tmp_path: Path,
    setup_fn,
    expected_exit_code: int | None,
    expected_error: str,
) -> None:
    _write_batch_files(tmp_path, rows='{"id":"1","x":2}\n{"id":"2","x":3}\n', template="{{x}}")
    input_path, output_path, model, extra_args = setup_fn(tmp_path)

    result = _invoke_batch(
        tmp_path,
        input_arg=input_path,
        output_path=output_path,
        extra_args=extra_args,
        model=model,
    )

    if expected_exit_code is not None:
        assert result.exit_code == expected_exit_code
    else:
        assert result.exit_code != 0
    assert expected_error in strip_ansi(result.output)
    assert not output_path.exists()


def test_batch_run_accepts_inline_prompt_template(tmp_path: Path) -> None:
    input_path, output_path, _, _ = _write_batch_files(
        tmp_path, rows='{"id":"1","product":"battery"}\n'
    )
    summary_path = tmp_path / "summary.json"

    result = _invoke_batch(
        tmp_path,
        input_arg=input_path,
        output_path=output_path,
        extra_args=[
            "--prompt",
            "Classify this {{product}} into A, B, or C",
            "--include-input",
            "--summary-output",
            str(summary_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "id": 1,
        "row_number": 1,
        "ok": True,
        "result": "Classify this battery into A, B, or C",
        "error": None,
        "input": {"id": "1", "product": "battery"},
    }
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["input"] == str(input_path)
    assert summary["selected_rows"] == 1


def test_batch_run_accepts_remote_template_instruction_and_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path, output_path, _, _ = _write_batch_files(tmp_path)
    summary_path = tmp_path / "summary.json"
    sources = {
        "hf://datasets/evalstate/batch-demo/schema.json": '{"type":"object"}',
        "hf://datasets/evalstate/batch-demo/instructions.md": "Return the input as JSON.",
        "hf://datasets/evalstate/batch-demo/template.md": "{{row_json}}",
    }

    def fake_read_hf_text_source(source: str, *, label: str) -> str:
        assert label in {"JSON schema file", "instruction", "batch template"}
        return sources[source]

    monkeypatch.setattr(source_resolver, "_read_hf_text_source", fake_read_hf_text_source)

    result = _invoke_batch(
        tmp_path,
        input_arg=input_path,
        output_path=output_path,
        extra_args=[
            "--json-schema",
            "hf://datasets/evalstate/batch-demo/schema.json",
            "--instruction",
            "hf://datasets/evalstate/batch-demo/instructions.md",
            "--template",
            "hf://datasets/evalstate/batch-demo/template.md",
            "--summary-output",
            str(summary_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(output_path.read_text(encoding="utf-8"))["result"] == {"id": "1", "x": 2}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["schema"] == "hf://datasets/evalstate/batch-demo/schema.json"
    assert summary["instruction"] == "hf://datasets/evalstate/batch-demo/instructions.md"
    assert summary["template"] == "hf://datasets/evalstate/batch-demo/template.md"


def test_batch_run_without_schema_writes_text_result(tmp_path: Path) -> None:
    input_path, output_path, _, template_path = _write_batch_files(
        tmp_path, template="Plain {{id}} {{x}}"
    )
    summary_path = tmp_path / "summary.json"

    result = _invoke_batch(
        tmp_path,
        input_arg=input_path,
        output_path=output_path,
        extra_args=[
            "--template",
            str(template_path),
            "--id-field",
            "id",
            "--summary-output",
            str(summary_path),
        ],
    )

    assert result.exit_code == 0, result.output
    record = json.loads(output_path.read_text(encoding="utf-8"))
    assert record["ok"] is True
    assert record["result"] == "Plain 1 2"
    assert json.loads(summary_path.read_text(encoding="utf-8"))["output_mode"] == "text"


def test_batch_run_accepts_hf_input_uri(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = "hf://datasets/evalstate/example/data/train.jsonl"
    _, output_path, schema_path, template_path = _write_batch_files(
        tmp_path, rows=None, schema='{"type":"object"}', template="{{row_json}}"
    )
    filesystem = FakeHfFileSystem({source: b'{"id":"1","x":2}\n'})
    monkeypatch.setattr("fast_agent.batch.input._default_hf_filesystem", lambda: filesystem)

    result = _invoke_batch(
        tmp_path,
        input_arg=source,
        output_path=output_path,
        extra_args=[
            "--json-schema",
            str(schema_path),
            "--template",
            str(template_path),
            "--id-field",
            "id",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(output_path.read_text(encoding="utf-8"))["result"] == {"id": "1", "x": 2}


def test_batch_run_accepts_parquet_input(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    input_path = tmp_path / "rows.parquet"
    input_path.write_bytes(b"not real parquet")
    _, output_path, schema_path, template_path = _write_batch_files(
        tmp_path, rows=None, schema='{"type":"object"}', template="{{row_json}}"
    )
    monkeypatch.setattr(
        "fast_agent.batch.input._read_parquet_records",
        lambda sources, *, offset, limit, sql: [{"id": "1", "x": 2}],
    )

    result = _invoke_batch(
        tmp_path,
        input_arg=input_path,
        output_path=output_path,
        extra_args=[
            "--json-schema",
            str(schema_path),
            "--template",
            str(template_path),
            "--id-field",
            "id",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(output_path.read_text(encoding="utf-8"))["result"] == {"id": "1", "x": 2}


def test_batch_run_parallel_merges_chunk_outputs(tmp_path: Path) -> None:
    rows = "\n".join(json.dumps({"id": str(index), "x": index}) for index in range(4)) + "\n"
    input_path, output_path, schema_path, template_path = _write_batch_files(
        tmp_path, rows=rows, schema='{"type":"object"}', template="{{row_json}}"
    )
    summary_path = tmp_path / "summary.json"
    work_dir = tmp_path / "work"

    result = _invoke_batch(
        tmp_path,
        input_arg=input_path,
        output_path=output_path,
        extra_args=[
            "--template",
            str(template_path),
            "--json-schema",
            str(schema_path),
            "--id-field",
            "id",
            "--parallel",
            "2",
            "--work-dir",
            str(work_dir),
            "--summary-output",
            str(summary_path),
            "--keep-temp",
            "--no-progress",
        ],
    )

    assert result.exit_code == 0, result.output
    records = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert [record["id"] for record in records] == ["0", "1", "2", "3"]
    assert [record["result"]["x"] for record in records] == [0, 1, 2, 3]
    assert (work_dir / "chunk-000.jsonl").exists()
    assert (work_dir / "chunk-001.jsonl").exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["parallel"] == 2
    assert summary["worker_count"] == 2
    assert summary["chunk_count"] == 4
    assert summary["selected_rows"] == 4
    assert summary["processed_rows"] == 4
    assert summary["failed_rows"] == 0


def test_batch_run_parallel_resume_uses_saved_chunk_manifest(tmp_path: Path) -> None:
    home = _make_home(tmp_path)
    rows = "\n".join(json.dumps({"id": str(index), "x": index}) for index in range(6)) + "\n"
    input_path, output_path, schema_path, template_path = _write_batch_files(
        tmp_path, rows=rows, schema='{"type":"object"}', template="{{row_json}}"
    )
    summary_path = tmp_path / "summary.json"
    work_dir = tmp_path / "work"

    common_kwargs: dict[str, Any] = {
        "input_path": input_path,
        "output_path": output_path,
        "schema_source": schema_path,
        "template_source": template_path,
        "model": "passthrough",
        "id_field": "id",
        "summary_output_path": summary_path,
        "final_summary": False,
        "home": home,
        "work_dir": work_dir,
        "keep_temp": True,
        "progress": False,
    }
    asyncio.run(
        run_parallel_structured_batch(
            StructuredBatchOptions(**common_kwargs, limit=4, offset=1, parallel=2)
        )
    )
    output_path.unlink()
    asyncio.run(
        run_parallel_structured_batch(
            StructuredBatchOptions(**common_kwargs, limit=6, offset=0, resume=True, parallel=4)
        )
    )

    records = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert [record["id"] for record in records] == ["1", "2", "3", "4"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["parallel"] == 4
    assert summary["worker_count"] == 4
    assert summary["chunk_count"] == 4
    assert summary["selected_rows"] == 4


def test_batch_run_parallel_reports_aggregate_monitor_row_progress(tmp_path: Path) -> None:
    home = _make_home(tmp_path)
    rows = "\n".join(json.dumps({"id": str(index), "x": index}) for index in range(4)) + "\n"
    input_path, output_path, _, _ = _write_batch_files(tmp_path, rows=rows)
    monitor = RecordingBatchMonitor()

    asyncio.run(
        run_parallel_structured_batch(
            StructuredBatchOptions(
                input_path=input_path,
                output_path=output_path,
                model="passthrough",
                id_field="id",
                summary_output_path=tmp_path / "summary.json",
                final_summary=False,
                home=home,
                parallel=2,
                work_dir=tmp_path / "work",
                keep_temp=True,
                progress=False,
                monitor=monitor,
            )
        )
    )

    assert ("complete", 4) in monitor.events
    row_progress = [processed for event, processed in monitor.events if event == "row"]
    assert row_progress
    assert row_progress[-1] == 4


def test_batch_run_export_traces_writes_row_trace_and_manifest(tmp_path: Path) -> None:
    input_path, output_path, _, template_path = _write_batch_files(
        tmp_path, template="Trace {{id}} {{x}}"
    )
    trace_dir = tmp_path / "traces"

    result = _invoke_batch(
        tmp_path,
        input_arg=input_path,
        output_path=output_path,
        extra_args=[
            "--template",
            str(template_path),
            "--id-field",
            "id",
            "--export-traces",
            str(trace_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    manifest = [
        json.loads(line) for line in (trace_dir / "manifest.jsonl").read_text().splitlines()
    ]
    assert len(manifest) == 1
    assert manifest[0]["id"] == "1"
    assert manifest[0]["ok"] is True
    trace_name = manifest[0]["trace"]
    assert isinstance(trace_name, str)
    assert "Trace 1 2" in (trace_dir / trace_name).read_text(encoding="utf-8")


def test_batch_run_accepts_pydantic_schema_model(tmp_path: Path) -> None:
    input_path, output_path, _, template_path = _write_batch_files(
        tmp_path, template="{{row_json}}"
    )
    (tmp_path / "batch_schemas.py").write_text(
        "from pydantic import BaseModel\n\nclass RowResult(BaseModel):\n    id: str\n    x: int\n",
        encoding="utf-8",
    )

    sys.path.insert(0, str(tmp_path))
    try:
        result = _invoke_batch(
            tmp_path,
            input_arg=input_path,
            output_path=output_path,
            extra_args=[
                "--schema-model",
                "batch_schemas:RowResult",
                "--template",
                str(template_path),
                "--id-field",
                "id",
            ],
        )
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("batch_schemas", None)

    assert result.exit_code == 0, result.output
    record = json.loads(output_path.read_text(encoding="utf-8"))
    assert record["ok"] is True
    assert record["result"] == {"id": "1", "x": 2}


def test_batch_run_card_mode_with_passthrough(tmp_path: Path) -> None:
    input_path, output_path, schema_path, template_path = _write_batch_files(
        tmp_path, schema='{"type":"object"}', template="{{row_json}}"
    )
    summary_path = tmp_path / "summary.json"
    card_path = tmp_path / "extractor.md"
    card_path.write_text(
        "---\nname: extractor\nmodel: passthrough\n---\n\nExtract row data.\n",
        encoding="utf-8",
    )

    result = _invoke_batch(
        tmp_path,
        input_arg=input_path,
        output_path=output_path,
        model=None,
        extra_args=[
            "--agent-card",
            str(card_path),
            "--json-schema",
            str(schema_path),
            "--template",
            str(template_path),
            "--summary-output",
            str(summary_path),
        ],
    )

    assert result.exit_code == 0, result.output
    record = json.loads(output_path.read_text(encoding="utf-8"))
    assert record["ok"] is True
    assert record["result"] == {"id": "1", "x": 2}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["instruction"] is None
    assert summary["agent_card"] == str(card_path)
    assert summary["agent"] == "extractor"


def test_batch_run_accepts_shell_runtime_flag(tmp_path: Path) -> None:
    input_path, output_path, schema_path, template_path = _write_batch_files(
        tmp_path, schema='{"type":"object"}', template="{{row_json}}"
    )
    summary_path = tmp_path / "summary.json"

    result = _invoke_batch(
        tmp_path,
        input_arg=input_path,
        output_path=output_path,
        extra_args=[
            "-x",
            "--json-schema",
            str(schema_path),
            "--template",
            str(template_path),
            "--summary-output",
            str(summary_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(summary_path.read_text(encoding="utf-8"))["shell_runtime"] is True
