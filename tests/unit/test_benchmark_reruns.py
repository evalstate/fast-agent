"""Published reruns replace a row, not the historical evidence."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def generate(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "docs"))
    from docs import generate_benchmark_data as generator

    monkeypatch.setattr(generator, "DATA_DIR", tmp_path)
    return generator


def run(day, **changes):
    return {
        "id": f"run-{day}",
        "benchmark": "terminal-bench-4.1-subset",
        "tier": "ours",
        "harnessVersion": "0.11.5",
        "date": f"2026-12-{day:02d}",
        "model": "Example",
        "modelString": "provider.example?reasoning=max&ptc=on",
        "effort": "max",
        "status": "PTC",
        "timeout": "standard",
        "cells": "11111",
        **changes,
    }


@pytest.mark.parametrize(
    "bench",
    [
        {"id": "terminal-bench-2.1", "dir": "."},
        {"id": "terminal-bench-4.1-subset", "dir": "tb41", "subset": "subset.json"},
    ],
)
def test_lower_scoring_rerun_is_current_and_old_ids_survive(generate, monkeypatch, bench):
    rows = [run(day, benchmark=bench["id"]) for day in (1, 2, 3)]
    rows[-1].update(cells="10000", harnessVersion="0.11.6")
    catalog = {
        "benchmarks": [{**bench, "attempts": 5}],
        "runs": {
            "run-3": {"supersedes": "run-2"},
            "run-1": {},
            "run-2": {"supersedes": "run-1"},
        },
        "pricing": {},
        "families": [],
        "claims": [],
        "comparisons": [],
        "updated": "2026-12-04",
    }
    (generate.DATA_DIR / "catalog.json").write_text(json.dumps(catalog))
    loader = "_subset_runs" if "subset" in bench else "_tb21_runs"
    monkeypatch.setattr(generate, loader, lambda catalog, bench: rows)
    data = generate.build()

    assert [r["id"] for r in data["runs"]] == ["run-3"]
    assert data["benchmarks"][0]["difficulty"] == [0.2]
    assert data["runs"][0]["supersedes"] == "run-2"
    history = {r["id"]: r for r in data["archivedRuns"]}
    assert history["run-2"]["supersedes"] == "run-1"
    assert history["run-1"]["supersededBy"] == "run-2"
    assert history["run-2"]["supersededBy"] == "run-3"


@pytest.mark.parametrize(
    "changes",
    [
        {"model": "Another model"},
        {"effort": "high"},
        {"modelString": "another-provider.example"},
        {"status": "no PTC"},
        {"timeout": "6h"},
        {"benchmark": "terminal-bench-2.1"},
        {"benchmark": "terminal-bench-4.0-subset"},
        {"sample": True},
        {"rescore": {"source": "old"}},
        {"tier": "leaderboard"},
        {"date": "2026-12-01"},
    ],
)
def test_cannot_retire_a_different_configuration_or_later_result(generate, changes):
    with pytest.raises(ValueError):
        generate._link_reruns(
            {"runs": {"run-2": {"supersedes": "run-1"}}}, [run(1), run(2, **changes)]
        )


def test_no_missing_or_ambiguous_history(generate):
    rerun = {"supersedes": "run-1"}
    with pytest.raises(ValueError, match="native"):
        generate._link_reruns({"runs": {"run-2": rerun}}, [run(2)])
    with pytest.raises(ValueError, match="single"):
        generate._link_reruns({"runs": {"run-2": rerun, "run-3": rerun}}, [run(1), run(2), run(3)])


@pytest.fixture
def qwen_pair():
    def result(day, run_id, version, route):
        url = (
            "https://huggingface.co/buckets/evalstate/published-benchmarks/tree/"
            f"tb21/qemu-fixed-6h-v1/{run_id}/jobs/basic"
        )
        return run(
            day,
            id=run_id,
            benchmark="terminal-bench-2.1",
            harness="fast-agent",
            harnessVersion=version,
            model="Qwen4-35B-A3B",
            modelString=route,
            effort="high",
            timeout="6h",
            jobs=[{"id": "basic", "url": url}],
        )

    previous = result(
        6,
        "qwen4-35b-a3b-high-ptc-6h",
        "0.10.80",
        "hf.Qwen/Qwen4-35B-A3B-FP8?reasoning=high&ptc=on",
    )
    current = result(
        30,
        "tb21-qwen4-35b-a3b-high-fa119-ptc-6h",
        "0.11.9",
        "hf.Qwen/Qwen4-35B-A3B-FP8?reasoning=high&streaming_timeout=600&ptc=on",
    )
    return previous, current


def link_pair(generate, previous, current):
    catalog = {"runs": {current["id"]: {"supersedes": previous["id"]}}}
    generate._link_reruns(catalog, [previous, current])


def test_qwen_stream_timeout_exception_keeps_recorded_routes(generate, qwen_pair):
    previous, current = qwen_pair
    routes = [row["modelString"] for row in qwen_pair]
    link_pair(generate, previous, current)
    assert previous["supersededBy"] == current["id"]
    assert current["supersedes"] == previous["id"]
    assert [row["modelString"] for row in qwen_pair] == routes


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize(
    "changes",
    [
        {"id": "another-run"},
        {"modelString": "hf.Qwen/Qwen4-35B-A3B-FP8?reasoning=high&streaming_timeout=60&ptc=on"},
        {"harnessVersion": "0.11.8"},
        {"jobs": []},
        {"jobs": [{"id": "basic", "url": "https://example.org/tb21/standard/jobs/basic"}]},
    ],
)
def test_stream_timeout_exception_pins_both_recordings(generate, qwen_pair, index, changes):
    qwen_pair[index].update(changes)
    with pytest.raises(ValueError, match="configuration"):
        link_pair(generate, *qwen_pair)


@pytest.mark.parametrize(
    "changes",
    [
        {"benchmark": "terminal-bench-4.1-subset"},
        {"model": "Another model"},
        {"effort": "xhigh"},
        {"status": "no PTC"},
        {"timeout": "standard"},
        {"modelString": "hf.Qwen/Qwen4-35B-A3B-FP8?reasoning=high&ptc=on"},
    ],
)
def test_qwen_exception_rejects_even_matching_drift(generate, qwen_pair, changes):
    for row in qwen_pair:
        row.update(changes)
    with pytest.raises(ValueError, match="configuration"):
        link_pair(generate, *qwen_pair)
