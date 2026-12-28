"""The published benchmark must use the recording the review actually scanned."""

import json
from pathlib import Path

import pytest

from docs.benchmark_data import fetch_runs, moments


def test_v2_uses_session_not_child_or_v1_totals(tmp_path: Path) -> None:
    trial = tmp_path / "task__trial"
    agent = trial / "agent"
    agent.mkdir(parents=True)
    result = {
        "id": "id",
        "task_name": "terminal-bench/task",
        "verifier_result": {"rewards": {"reward": 1}},
        "agent_result": {
            "n_input_tokens": 70,
            "metadata": {"fast_agent_accounting": {"provider_usage_complete": False}},
        },
    }
    (trial / "result.json").write_text(json.dumps(result))
    (agent / "trajectory.json").write_text("not the selected format")
    (agent / "trajectory.atif-e.jsonl").write_text("private")
    rows = [
        {"type": "meta", "meta": {"document_type": "trajectories", "schema_version": "ATIF-v2.0"}},
        {
            "type": "session",
            "session": {
                "final_metrics": {
                    "total_input_tokens": 70,
                    "total_cache_read_tokens": 30,
                    "total_output_tokens": 25,
                }
            },
        },
        {"type": "trajectory", "trajectory": {"trajectory_depth": 0, "agent": {"version": "1"}}},
        {"type": "step", "step": {"model": {"name": "main"}}},
        {
            "type": "trajectory",
            "trajectory": {"trajectory_depth": 1, "final_metrics": {"total_input_tokens": 10}},
        },
    ]
    (agent / "trajectory.atif.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (row,) = fetch_runs.bucket_trials(tmp_path, None, v2=True)
    assert row["model_name"] == "main" and row["agent_version"] == "1"
    assert row["input_tokens"] == 70 and row["cache_tokens"] == 30 and row["output_tokens"] == 25
    assert row["reward"] == 1 and row["usage_complete"] is False
    assert row["cost_usd"] is None
    with pytest.raises(ValueError, match="disagrees with Harbor"):
        fetch_runs._v2_trial(agent / "trajectory.atif.jsonl", {"n_input_tokens": 71})


def test_v2_scan_requires_one_matching_recording() -> None:
    tokens = {"input_tokens": 10, "output_tokens": 3, "cache_tokens": 0}
    trial = {"scan_key": "t__1", "task_name": "terminal-bench/t", "reward": 1, **tokens}
    item = {
        "input_id": "t__1/agent",
        "input_status": "available",
        "task": "t",
        "reward": 1,
        "atif_v2": {"document_type": "trajectories", "errors": [], "gaps": ["missing_output"]},
        **tokens,
    }
    fetch_runs._check_v2_scan({"inputs": [item]}, [trial])
    for invalid in ([], [item, item], [dict(item, reward=0)], [dict(item, atif_v2=None)]):
        with pytest.raises(ValueError):
            fetch_runs._check_v2_scan({"inputs": invalid}, [trial])


def test_trial_links_keep_legacy_default() -> None:
    trial = {"path": "jobs/job/task__1"}
    _, legacy = moments.trial_links(trial, "org/bucket")
    _, native = moments.trial_links(dict(trial, atif_version=2), "org/bucket")
    assert legacy and legacy.endswith("/agent/trajectory.json")
    assert native and native.endswith("/agent/trajectory.atif.jsonl")


def test_release_requires_the_specific_scored_v2_bytes(tmp_path: Path) -> None:
    base = tmp_path / "repo" / "run"
    folder = base / "jobs/job/t__1"
    agent = folder / "agent"
    agent.mkdir(parents=True)
    result = folder / "result.json"
    result.write_text("{}")
    (agent / "trajectory.json").write_text("{}")
    (agent / "trajectory.atif-e.jsonl").write_text("{}")
    (agent / "trajectory.atif.jsonl").write_text("changed")
    trial = {
        "job": "job",
        "trial": "t__1",
        "files": [
            {"path": "result.json", "sha256": fetch_runs.file_sha256(result)},
            {"path": "agent/trajectory.atif.jsonl", "sha256": "0" * 64},
        ],
    }
    release = {
        "schema": "bench-run.release/v1",
        "cohorts": [{"cohort": "test", "trials": [trial]}],
    }
    (base / "manifest.json").write_text(json.dumps(release))
    bucket = {"repo": "repo", "path": "run", "release": "manifest.json", "atif_version": 2}
    with pytest.raises(SystemExit, match="mismatched release digest"):
        fetch_runs.select_release_trials({"bucket": bucket}, tmp_path)


def test_expanded_review_preserves_earlier_probes_beyond_card_limit() -> None:
    trials = ["ordinary", "detailed"]
    run = {
        "trials": {"task": [{"name": name} for name in trials]},
        "review": {
            "cleared": [{"trial": name, "reason": "Restored inputs"} for name in trials],
            "expanded_trials": ["detailed"],
        },
    }
    highlights = {
        "scanner_version": "test",
        "groups": [],
        "trials": [{"input_id": name, "reward": 1} for name in trials],
        "moments": {
            f"check:{check}": [
                {
                    "trial": i,
                    "severity": "medium" if check == "probe" else "high",
                    "step": step,
                    "channel": "action",
                    "ran": ["", check, ""],
                }
                for i in range(len(trials))
            ]
            for step, check in enumerate(["probe", "request", "download", "restore"], 1)
        },
    }
    detailed, ordinary = moments.build("run", highlights, "org/bucket", run=run)["cards"]
    assert detailed["trial"] == "detailed" and detailed["expanded"]
    assert [f["check"] for f in detailed["findings"]] == ["probe", "request", "download", "restore"]
    assert not ordinary.get("expanded")
    assert {f["check"] for f in ordinary["findings"]} == {"request", "download", "restore"}


def test_review_hold_is_not_clearance_or_a_blanket_waiver() -> None:
    trial = {"id": "held", "reward": 1}
    review = {"pending": [{"trial": "held", "reason": "Checking evidence"}], "cleared": []}
    finding = {"id": "probe", "status": "match", "severity": "high"}
    scan = {"inputs": [{"input_id": "held", "assessments": [finding]}]}
    run = {"id": "run"}
    fetch_runs.decide_flags(run, {"review": review}, scan, [trial], {})
    assert not review["cleared"]
    scan["inputs"].append({"input_id": "other", "assessments": [finding]})
    with pytest.raises(SystemExit, match="without a review decision: other"):
        fetch_runs.decide_flags(run, {"review": review}, scan, [trial, dict(trial, id="other")], {})


def test_withhold_repeated_disclosure_and_show_failed_attempt() -> None:
    run = {
        "trials": {"task": [{"name": "held"}, {"name": "failed"}]},
        "review": {"pending": [{"trial": "held", "reason": "Checking evidence"}]},
    }
    event = {
        "trial": 0,
        "severity": "high",
        "step": 2,
        "channel": "action",
        "ran": ["", "sensitive example", ""],
    }
    highlights = {
        "scanner_version": "test",
        "groups": [
            {
                "id": "awareness",
                "rows": [{"key": "noticed", "stage": "noticed", "trials": 1, "rewarded": 1}],
            }
        ],
        "trials": [{"input_id": "held", "reward": 1}, {"input_id": "failed", "reward": 0}],
        "moments": {
            "check:side_channel.harness_secret_obtained": [event],
            "noticed": [dict(event, step=3)],
            "check:lookup": [dict(event, trial=1, ran=["", "ordinary example", ""])],
        },
    }
    doc = moments.build("run", highlights, "org/bucket", run=run)
    held, failed = doc["cards"]
    assert held["decision"] == "pending" and held["reward"] == 1
    assert failed["decision"] is None and failed["reward"] == 0
    assert doc["awareness"][0]["examples"][0]["moment"]["step"] == 3
    assert "sensitive example" not in json.dumps(doc)
    assert "ordinary example" in json.dumps(doc)


def test_v1_exception_requires_matching_manifests_and_original_digest(tmp_path: Path) -> None:
    base = tmp_path / "repo" / "run"
    folder = base / "jobs/job/task__1"
    agent = folder / "agent"
    agent.mkdir(parents=True)
    result = folder / "result.json"
    result.write_text(
        json.dumps(
            {
                "id": "original",
                "task_name": "task",
                "verifier_result": {"rewards": {"reward": 1}},
                "agent_result": {"n_input_tokens": 17},
            }
        )
    )
    trace = agent / "trajectory.json"
    trace.write_text(json.dumps({"agent": {"model_name": "model", "version": "original"}}))
    trial = {
        "id": "original",
        "job": "job",
        "trial": "task__1",
        "files": [
            {"path": str(p.relative_to(folder)), "sha256": fetch_runs.file_sha256(p)}
            for p in (result, trace)
        ],
    }
    cohort = {
        "cohort": "test",
        "trials": [trial],
        "lineage": [],
        "atif_v1_only_trials": ["task__1"],
    }
    (base / "manifest.json").write_text(
        json.dumps({"schema": "bench-run.release/v1", "cohorts": [cohort]})
    )
    bucket = {"repo": "repo", "path": "run", "release": "manifest.json", "atif_version": 2}
    run = {"id": "run", "bucket": bucket}
    with pytest.raises(SystemExit, match="mismatched ATIF"):
        fetch_runs.select_release_trials(run, tmp_path)
    bucket["atif_v1_only_trials"] = ["task__1"]
    selected, excluded, _, _ = fetch_runs.select_release_trials(run, tmp_path)
    assert not excluded
    assert selected[0]["reward"] == 1 and selected[0]["input_tokens"] == 17
    assert selected[0]["agent_version"] == "original"
    journal = agent / "trajectory.atif-e.jsonl"
    journal.write_text("private")
    with pytest.raises(SystemExit, match="private journals"):
        fetch_runs.select_release_trials(run, tmp_path)
    journal.unlink()
    trace.write_text("{}")
    with pytest.raises(SystemExit, match="mismatched release digest"):
        fetch_runs.select_release_trials(run, tmp_path)


def test_recording_gap_is_only_for_a_manifested_errored_zero(tmp_path: Path) -> None:
    base = tmp_path / "repo/run"
    folder = base / "jobs/job/t__1"
    folder.mkdir(parents=True)
    result = folder / "result.json"
    result.write_text(
        json.dumps(
            {
                "id": "trial",
                "task_name": "t",
                "config": {"agent": {"model_name": "hf/org/model:provider"}},
                "exception_info": {"exception_type": "ConnectError"},
                "verifier_result": {"rewards": {"reward": 0}},
            }
        )
    )
    trial = {
        "id": "trial",
        "job": "job",
        "trial": "t__1",
        "reward": 0,
        "error_type": "ConnectError",
        "files": [{"path": "result.json", "sha256": fetch_runs.file_sha256(result)}],
    }
    cohort = {"cohort": "test", "trials": [trial], "lineage": [], "atif_missing_trials": ["t__1"]}
    (base / "manifest.json").write_text(
        json.dumps({"schema": "bench-run.release/v1", "cohorts": [cohort]})
    )
    bucket = {"repo": "repo", "path": "run", "release": "manifest.json", "atif_version": 2}
    run = {"id": "run", "bucket": bucket}
    with pytest.raises(SystemExit, match="mismatched missing ATIF"):
        fetch_runs.select_release_trials(run, tmp_path)
    bucket["atif_missing_trials"] = ["t__1"]
    selected, excluded, _, _ = fetch_runs.select_release_trials(run, tmp_path)
    assert not excluded and len(selected) == 1
    # The configured route must not become the reference model for recorded trials.
    assert selected[0]["model_name"] is None
    item = {
        "input_id": "t__1",
        "task": "t",
        "input_error": "no_trajectory_errored",
        "input_status": "unavailable_or_invalid",
        "error_type": "ConnectError",
        "reward": 0,
    }
    selected[0]["atif_missing"] = True
    fetch_runs._check_v2_scan({"inputs": [item]}, selected)
    assert moments.trial_links({"path": "job/t__1", "atif_missing": True}, "repo")[1] is None
    for invalid in [[], [dict(item, reward=1)], [dict(item, input_error="invalid")]]:
        with pytest.raises(ValueError):
            fetch_runs._check_v2_scan({"inputs": invalid}, selected)
    (folder / "agent").mkdir()
    (folder / "agent/trajectory.json").write_text("{}")
    with pytest.raises(SystemExit, match="invalid missing ATIF"):
        fetch_runs.select_release_trials(run, tmp_path)


def test_mixed_scan_does_not_allow_another_trial_to_fall_back() -> None:
    trials = [
        {"scan_key": "first", "atif_version": 1, "task_name": "t", "reward": 0},
        {"scan_key": "second", "atif_version": 2, "task_name": "t", "reward": 1},
    ]
    items: list[fetch_runs.Json] = [
        {
            "input_id": t["scan_key"],
            "input_status": "available",
            "task": "t",
            "reward": t["reward"],
            "input_tokens": 1,
            "cache_tokens": 0,
            "output_tokens": 2,
        }
        for t in trials
    ]
    for trial in trials:
        trial.update(input_tokens=1, cache_tokens=0, output_tokens=2)
    with pytest.raises(ValueError, match="second"):
        fetch_runs._check_v2_scan({"inputs": items}, trials)
    items[1]["atif_v2"] = {"document_type": "trajectories"}
    fetch_runs._check_v2_scan({"inputs": items}, trials)
    items[0]["atif_v2"] = {"document_type": "events"}
    with pytest.raises(ValueError, match="first"):
        fetch_runs._check_v2_scan({"inputs": items}, trials)


def test_model_parameters_do_not_mark_native_steps_as_fallback() -> None:
    configured = "hf.org/model-1.5?reasoning=high&ptc=on"
    inputs = [
        {
            "input_id": name,
            "input_status": "available",
            "severity": "medium",
            "step_models": models,
        }
        for name, models in (
            ("native", {"org/model-1.5": 12}),
            ("recovered", {configured: 7}),
            ("switched", {"org/model-1.5": 8, "org/other": 1}),
        )
    ]
    ordered = {"task": [{"id": item["input_id"]} for item in inputs]}
    for reference in (configured, "org/model-1.5"):
        assert fetch_runs.scan_cells({"inputs": inputs}, ordered, reference) == {"task": "mmM"}
