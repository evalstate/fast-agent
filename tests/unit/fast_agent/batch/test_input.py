import json
from datetime import date
from decimal import Decimal
from io import BytesIO

import pytest

from fast_agent.batch.input import (
    _normalize_user_sql,
    _parquet_query,
    count_parquet_input_rows,
    is_parquet_input_source,
    iter_csv_rows,
    iter_hf_rows,
    iter_input_rows,
    iter_jsonl_rows,
    iter_parquet_rows,
    select_rows,
)


class FakeHfFileSystem:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.opened: list[tuple[str, str]] = []
        self.found: list[str] = list(files)

    def open(self, path: str, mode: str = "rb") -> BytesIO:
        self.opened.append((path, mode))
        return BytesIO(self.files[path])

    def find(self, path: str) -> list[str]:
        return self.found


def test_jsonl_rows_are_dicts(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"id": "1", "message": "hello"}\n\n{"id": "2"}\n', encoding="utf-8")

    rows = list(iter_jsonl_rows(path))

    assert [row.row_number for row in rows] == [1, 3]
    assert rows[0].row == {"id": "1", "message": "hello"}
    assert rows[1].row == {"id": "2"}


def test_invalid_jsonl_lines_become_row_errors(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"ok": true}\nnot-json\n[]\n', encoding="utf-8")

    rows = list(iter_jsonl_rows(path))

    assert rows[1].error is not None
    assert rows[1].error.type == "InvalidJSON"
    assert rows[2].error is not None
    assert rows[2].error.type == "InvalidRow"


def test_csv_rows_are_dicts(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("id,message\n1,hello\n2,world\n", encoding="utf-8")

    rows = list(iter_csv_rows(path))

    assert [row.row for row in rows] == [
        {"id": "1", "message": "hello"},
        {"id": "2", "message": "world"},
    ]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("id,id\n1,2\n", "duplicate column names: id"),
        ("id,\n1,hello\n", "blank column names: 2"),
        ("", "missing a header row"),
    ],
    ids=["duplicate-headers", "blank-headers", "empty-csv"],
)
def test_invalid_csv_header_becomes_row_error(tmp_path, content: str, message: str):
    path = tmp_path / "rows.csv"
    path.write_text(content, encoding="utf-8")

    rows = list(iter_csv_rows(path))

    assert len(rows) == 1
    assert rows[0].error is not None
    assert rows[0].error.type == "InvalidRow"
    assert message in rows[0].error.message


def test_csv_extra_columns_become_row_error(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("id,message\n1,hello,extra\n2,world\n", encoding="utf-8")

    rows = list(iter_csv_rows(path))

    assert rows[0].row is None
    assert rows[0].row_number == 2
    assert rows[0].error is not None
    assert rows[0].error.type == "InvalidRow"
    assert rows[0].error.message == "Line 2: too many CSV columns"
    assert rows[1].row_number == 3
    assert rows[1].row == {"id": "2", "message": "world"}


def test_hf_jsonl_rows_are_read_from_dataset_file_uri():
    source = "hf://datasets/evalstate/example/data/train.jsonl"
    filesystem = FakeHfFileSystem(
        {source: b'{"id": "1", "message": "hello"}\n{"id": "2", "message": "world"}\n'}
    )

    rows = list(iter_hf_rows(source, filesystem=filesystem))

    assert filesystem.opened == [(source, "rb")]
    assert [row.row for row in rows] == [
        {"id": "1", "message": "hello"},
        {"id": "2", "message": "world"},
    ]


def test_hf_csv_rows_are_read_from_dataset_file_uri():
    source = "hf://datasets/evalstate/example/data/train.csv"
    filesystem = FakeHfFileSystem({source: b"id,message\n1,hello\n2,world\n"})

    rows = list(iter_hf_rows(source, filesystem=filesystem))

    assert [row.row for row in rows] == [
        {"id": "1", "message": "hello"},
        {"id": "2", "message": "world"},
    ]


@pytest.mark.parametrize(
    ("file_source", "payload"),
    [
        ("hf://datasets/evalstate/example/data/train.jsonl", b'{"id": "1"}\n'),
        ("hf://datasets/evalstate/example/data/train.CSV", b"id\n1\n"),
    ],
    ids=["single-supported-file", "normalizes-supported-file-suffix"],
)
def test_hf_dataset_uri_uses_single_supported_file(file_source: str, payload: bytes):
    filesystem = FakeHfFileSystem({file_source: payload})

    rows = list(iter_hf_rows("hf://datasets/evalstate/example", filesystem=filesystem))

    assert filesystem.opened == [(file_source, "rb")]
    assert rows[0].row == {"id": "1"}


def test_iter_input_rows_normalizes_local_supported_file_suffix(tmp_path):
    path = tmp_path / "rows.JSONL"
    path.write_text('{"id": "1"}\n', encoding="utf-8")

    rows = list(iter_input_rows(path))

    assert rows[0].row == {"id": "1"}


def test_hf_dataset_uri_with_dotted_repo_name_is_repository():
    source = "hf://datasets/evalstate/my.dataset"
    file_source = "hf://datasets/evalstate/my.dataset/data/train.jsonl"
    filesystem = FakeHfFileSystem({file_source: b'{"id": "1"}\n'})

    rows = list(iter_hf_rows(source, filesystem=filesystem))

    assert filesystem.opened == [(file_source, "rb")]
    assert rows[0].row == {"id": "1"}
    assert is_parquet_input_source(source)


def test_hf_dataset_uri_with_many_supported_files_requires_explicit_file():
    source = "hf://datasets/evalstate/example"
    filesystem = FakeHfFileSystem(
        {
            "hf://datasets/evalstate/example/data/train.csv": b"id\n1\n",
            "hf://datasets/evalstate/example/data/test.csv": b"id\n2\n",
        }
    )

    with pytest.raises(ValueError, match="contains multiple JSONL/CSV/parquet files"):
        list(iter_hf_rows(source, filesystem=filesystem))


def test_hf_dataset_uri_uses_single_raw_parquet_file(monkeypatch):
    source = "hf://datasets/evalstate/example"
    file_source = "hf://datasets/evalstate/example/data/train.parquet"
    filesystem = FakeHfFileSystem({file_source: b"parquet bytes"})
    monkeypatch.setattr(
        "fast_agent.batch.input._read_parquet_records",
        lambda sources, *, offset, limit, sql: [{"source": sources[0]}],
    )

    rows = list(iter_hf_rows(source, filesystem=filesystem))

    assert filesystem.opened == [(file_source, "rb")]
    assert rows[0].row is not None
    assert rows[0].row["source"].endswith(".parquet")


def test_queried_hf_dataset_file_is_not_parquet_source():
    assert not is_parquet_input_source("hf://datasets/evalstate/example/data/train.csv?split=train")
    assert not is_parquet_input_source(
        "hf://datasets/evalstate/example/data/train.jsonl?split=train"
    )


def test_parquet_rows_are_read_with_duckdb(monkeypatch):
    captured: dict[str, list[str]] = {}

    def fake_read_parquet_records(
        sources: list[str],
        *,
        offset: int | None,
        limit: int | None,
        sql: str | None,
    ) -> list[dict[str, object]]:
        captured["sources"] = sources
        captured["offset"] = [str(offset)]
        captured["limit"] = [str(limit)]
        captured["sql"] = [str(sql)]
        return [{"id": "1", "score": 0.5}, {"id": "2", "score": 1}]

    monkeypatch.setattr("fast_agent.batch.input._read_parquet_records", fake_read_parquet_records)

    rows = list(iter_parquet_rows(["rows.parquet"]))

    assert captured["sources"] == ["rows.parquet"]
    assert captured["offset"] == ["None"]
    assert captured["limit"] == ["None"]
    assert captured["sql"] == ["None"]
    assert [row.row for row in rows] == [{"id": "1", "score": 0.5}, {"id": "2", "score": 1}]


def test_parquet_rows_push_down_offset_and_limit(monkeypatch):
    captured: dict[str, int | str | None] = {}

    def fake_read_parquet_records(
        sources: list[str],
        *,
        offset: int | None,
        limit: int | None,
        sql: str | None,
    ) -> list[dict[str, object]]:
        captured["offset"] = offset
        captured["limit"] = limit
        captured["sql"] = sql
        return [{"id": "3"}, {"id": "4"}]

    monkeypatch.setattr("fast_agent.batch.input._read_parquet_records", fake_read_parquet_records)

    rows = list(iter_parquet_rows(["rows.parquet"], offset=2, limit=2))

    assert captured == {"offset": 2, "limit": 2, "sql": None}
    assert [row.row_number for row in rows] == [3, 4]


def test_parquet_query_includes_offset_and_limit():
    assert _parquet_query(["rows.parquet"], offset=2, limit=5) == (
        "SELECT * FROM read_parquet(['rows.parquet'], union_by_name=true) LIMIT 5 OFFSET 2"
    )


def test_parquet_rows_accept_sql(monkeypatch):
    captured: dict[str, str | None] = {}

    def fake_read_parquet_records(
        sources: list[str],
        *,
        offset: int | None,
        limit: int | None,
        sql: str | None,
    ) -> list[dict[str, object]]:
        captured["sql"] = sql
        return [{"id": "2"}]

    monkeypatch.setattr("fast_agent.batch.input._read_parquet_records", fake_read_parquet_records)

    rows = list(iter_parquet_rows(["rows.parquet"], sql="SELECT * FROM input WHERE id = '2'"))

    assert captured["sql"] == "SELECT * FROM input WHERE id = '2'"
    assert [row.row_number for row in rows] == [1]
    assert [row.row for row in rows] == [{"id": "2"}]


_CTE = "WITH rows AS (SELECT * FROM input) SELECT * FROM rows"
_MULTI_CTE = (
    "WITH first AS (SELECT * FROM input), second AS (SELECT * FROM first) SELECT * FROM second"
)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT * FROM input;", "SELECT * FROM input"),
        ("SELECT ';' AS token; -- trailing comment", "SELECT ';' AS token"),
        (_CTE, _CTE),
        (f"  WiTh{_CTE[4:]}  ", f"WiTh{_CTE[4:]}"),
        (_MULTI_CTE, _MULTI_CTE),
    ],
    ids=["trailing-terminator", "terminator-before-comment", "cte", "mixed-case-cte", "multi-cte"],
)
def test_user_sql_accepts_single_select_query(query: str, expected: str):
    assert _normalize_user_sql(query) == expected


@pytest.mark.parametrize(
    ("query", "match"),
    [
        ("SELECT * FROM input; DROP VIEW input", "exactly one SELECT query"),
        ("WITH rows AS (SELECT * FROM input) DELETE FROM rows", "must be a SELECT query"),
    ],
    ids=["multiple-statements", "cte-non-select"],
)
def test_user_sql_rejects_non_select_queries(query: str, match: str):
    with pytest.raises(ValueError, match=match):
        _normalize_user_sql(query)


def test_cli_duckdb_sql_rejects_multiple_statements_before_execution(monkeypatch):
    called = False

    def fake_run(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("DuckDB CLI should not run invalid SQL")

    monkeypatch.setattr("fast_agent.batch.input.shutil.which", lambda name: "/usr/bin/duckdb")
    monkeypatch.setattr("fast_agent.batch.input.subprocess.run", fake_run)

    with pytest.raises(ValueError, match="exactly one SELECT query"):
        list(iter_parquet_rows(["rows.parquet"], sql="SELECT * FROM input; DROP VIEW input"))

    assert called is False


def test_sql_is_rejected_for_jsonl_input(tmp_path):
    input_path = tmp_path / "rows.jsonl"
    input_path.write_text('{"id":"1"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="only supported for parquet"):
        list(iter_input_rows(input_path, sql="SELECT * FROM input"))


def test_parquet_rows_are_json_safe_for_templates(monkeypatch):
    monkeypatch.setattr(
        "fast_agent.batch.input._read_parquet_records",
        lambda sources, *, offset, limit, sql: [
            {"created": date(2026, 5, 16), "amount": Decimal("12.34")}
        ],
    )

    rows = list(iter_parquet_rows(["rows.parquet"]))

    assert rows[0].row == {"created": "2026-05-16", "amount": "12.34"}


def test_parquet_rows_require_duckdb_package_or_cli(monkeypatch):
    def fake_import_module(name: str) -> object:
        if name == "duckdb":
            raise ImportError("missing duckdb")
        raise AssertionError(name)

    monkeypatch.setattr("fast_agent.batch.input.shutil.which", lambda name: None)
    monkeypatch.setattr("fast_agent.batch.input.importlib.import_module", fake_import_module)

    with pytest.raises(ValueError, match="Parquet input requires DuckDB"):
        list(iter_parquet_rows(["rows.parquet"]))


def test_local_parquet_routes_to_duckdb_reader(monkeypatch, tmp_path):
    path = tmp_path / "rows.parquet"
    path.write_bytes(b"not real parquet")
    monkeypatch.setattr(
        "fast_agent.batch.input._read_parquet_records",
        lambda sources, *, offset, limit, sql: [{"source": sources[0]}],
    )

    rows = list(iter_input_rows(path))

    assert rows[0].row == {"source": str(path)}


def test_hf_parquet_file_uri_materializes_and_reads_with_duckdb(monkeypatch):
    source = "hf://datasets/evalstate/example/data/train.parquet"
    filesystem = FakeHfFileSystem({source: b"parquet bytes"})
    captured: dict[str, list[str]] = {}

    def fake_read_parquet_records(
        sources: list[str],
        *,
        offset: int | None,
        limit: int | None,
        sql: str | None,
    ) -> list[dict[str, object]]:
        captured["sources"] = sources
        captured["offset"] = [str(offset)]
        captured["limit"] = [str(limit)]
        return [{"id": "1"}]

    monkeypatch.setattr("fast_agent.batch.input._read_parquet_records", fake_read_parquet_records)

    rows = list(iter_hf_rows(source, filesystem=filesystem))

    assert filesystem.opened == [(source, "rb")]
    assert captured["sources"][0].endswith(".parquet")
    assert captured["offset"] == ["None"]
    assert captured["limit"] == ["None"]
    assert rows[0].row == {"id": "1"}


def test_hf_dataset_uri_uses_parquet_listing_when_no_jsonl_or_csv(monkeypatch):
    source = "hf://datasets/evalstate/example"
    filesystem = FakeHfFileSystem({})
    monkeypatch.setattr(
        "fast_agent.batch.input._list_hf_dataset_parquet_urls",
        lambda value: [
            "https://huggingface.co/datasets/evalstate/example/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
            "https://huggingface.co/datasets/evalstate/example/resolve/refs%2Fconvert%2Fparquet/default/train/0001.parquet",
        ],
    )
    monkeypatch.setattr(
        "fast_agent.batch.input._read_parquet_records",
        lambda sources, *, offset, limit, sql: [
            {"sources": sources, "offset": offset, "limit": limit, "sql": sql}
        ],
    )

    rows = list(iter_hf_rows(source, filesystem=filesystem))

    assert rows[0].row == {
        "sources": [
            "https://huggingface.co/datasets/evalstate/example/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
            "https://huggingface.co/datasets/evalstate/example/resolve/refs%2Fconvert%2Fparquet/default/train/0001.parquet",
        ],
        "offset": None,
        "limit": None,
        "sql": None,
    }


def test_hf_dataset_sql_uses_parquet_listing_even_with_csv(monkeypatch):
    source = "hf://datasets/evalstate/example"
    filesystem = FakeHfFileSystem({"hf://datasets/evalstate/example/data/train.csv": b"id\n1\n"})
    monkeypatch.setattr(
        "fast_agent.batch.input._list_hf_dataset_parquet_urls",
        lambda value: ["https://example.com/train.parquet"],
    )
    monkeypatch.setattr(
        "fast_agent.batch.input._read_parquet_records",
        lambda sources, *, offset, limit, sql: [{"sources": sources, "sql": sql}],
    )

    rows = list(iter_hf_rows(source, filesystem=filesystem, sql="SELECT * FROM input"))

    assert filesystem.opened == []
    assert rows[0].row == {
        "sources": ["https://example.com/train.parquet"],
        "sql": "SELECT * FROM input",
    }


def test_hf_dataset_uri_passes_config_and_split_to_parquet_listing(monkeypatch):
    captured: dict[str, str] = {}

    def fake_list_hf_dataset_parquet_urls(source: str) -> list[str]:
        captured["source"] = source
        return ["https://example.com/train.parquet"]

    monkeypatch.setattr(
        "fast_agent.batch.input._list_hf_dataset_parquet_urls",
        fake_list_hf_dataset_parquet_urls,
    )
    monkeypatch.setattr(
        "fast_agent.batch.input._read_parquet_records",
        lambda sources, *, offset, limit, sql: [{"ok": True}],
    )

    rows = list(
        iter_hf_rows(
            "hf://datasets/evalstate/example?config=default&split=train",
            filesystem=FakeHfFileSystem({}),
        )
    )

    assert captured["source"] == "hf://datasets/evalstate/example?config=default&split=train"
    assert rows[0].row == {"ok": True}


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            "hf://datasets/evalstate/example?spilt=train",
            "Unsupported Hugging Face dataset query parameter",
        ),
        (
            "hf://datasets/evalstate/example?split=train&split=test",
            "Expected at most one split= query parameter",
        ),
        (
            "hf://datasets/evalstate/example?config=",
            "Expected non-empty config= query parameter",
        ),
        (
            "hf://datasets/evalstate/example/subdir?split=train",
            "point at a file for nested paths",
        ),
    ],
)
def test_hf_dataset_uri_rejects_ambiguous_repository_filters(
    monkeypatch,
    source: str,
    message: str,
) -> None:
    monkeypatch.setattr(
        "fast_agent.batch.input._read_parquet_records",
        lambda sources, *, offset, limit, sql: [{"ok": True}],
    )

    with pytest.raises(ValueError, match=message):
        list(iter_hf_rows(source, filesystem=FakeHfFileSystem({})))


def test_iter_input_rows_routes_hf_uri_to_hf_filesystem(monkeypatch):
    source = "hf://datasets/evalstate/example/data/train.jsonl"
    filesystem = FakeHfFileSystem({source: b'{"id": "1"}\n'})
    monkeypatch.setattr("fast_agent.batch.input._default_hf_filesystem", lambda: filesystem)

    rows = list(iter_input_rows(source))

    assert rows[0].row == {"id": "1"}


def test_selection_order_is_offset_sample_restore_order_then_limit(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        "\n".join(json.dumps({"id": index}) for index in range(10)) + "\n",
        encoding="utf-8",
    )
    rows = list(iter_jsonl_rows(path))

    selected = select_rows(rows, offset=2, sample=5, seed=7, limit=2)

    full_sample = select_rows(rows, offset=2, sample=5, seed=7)
    assert selected == full_sample[:2]
    assert [row.row_number for row in selected] == sorted(row.row_number for row in selected)


def test_parquet_rows_and_count_with_duckdb_engine(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    path = tmp_path / "rows.parquet"
    duckdb.sql(f"COPY (SELECT range AS id FROM range(5)) TO '{path}' (FORMAT parquet)")

    assert count_parquet_input_rows(path) == 5
    assert [row.row for row in iter_parquet_rows([str(path)], offset=1, limit=2)] == [
        {"id": 1},
        {"id": 2},
    ]
    assert [
        row.row for row in iter_parquet_rows([str(path)], sql="SELECT count(*) AS n FROM input")
    ] == [{"n": 5}]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("rows.csv", "name,city\nAda,London\nBob,Paris\n"),
        (
            "rows.jsonl",
            '{"name": "Ada", "city": "London"}\n{"name": "Bob", "city": "Paris"}\n',
        ),
    ],
)
def test_text_input_accepts_a_byte_order_mark(tmp_path, filename, content, encoding):
    path = tmp_path / filename
    path.write_bytes(content.encode(encoding))
    uri = f"hf://datasets/org/data/{filename}"
    filesystem = FakeHfFileSystem({uri: content.encode(encoding)})

    expected = [{"name": "Ada", "city": "London"}, {"name": "Bob", "city": "Paris"}]
    assert [row.row for row in iter_input_rows(path)] == expected
    assert [row.row for row in iter_hf_rows(uri, filesystem=filesystem)] == expected
