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
