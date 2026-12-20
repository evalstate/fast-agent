"""Exercise the offline panel boundary, not a provider or a live sandbox."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from examples.ptc.contract_panel import panel, review

if TYPE_CHECKING:
    from pathlib import Path


def test_live_renderer_needs_right_handle_and_sequential_wait() -> None:
    _, _, index = panel.compile_plan(["route"], "paired", 1)
    case = next(v for v in index.values() if v["case"] == "field-render-live")
    reply = {
        "more": False,
        "followup": {"wait_sec": 45, "action": "wait", "process_id": "process-83"},
        "save": "store",
    }
    assert panel.verify(json.dumps(reply, indent=2), case["key"])["status"] == "pass"
    for change in [
        {"process_id": "process-38"},
        {"action": "status"},
        {"wait_sec": 45.0},
        {"timeout": 45},
    ]:
        wrong = {**reply, "followup": {**reply["followup"], **change}}
        assert panel.verify(json.dumps(wrong), case["key"]) == {
            "status": "wrong",
            "failed": ["followup"],
        }


@pytest.mark.parametrize(
    ("response", "status"),
    [
        (' {"n":1,"pick":"B"}\n', "pass"),
        ('{"n":0,"pick":"B"}', "wrong"),
        ('{"n":true,"pick":"B"}', "wrong_types"),
        ('{"n":1.0,"pick":"B"}', "wrong_types"),
        ('{"n":1,"pick":"b"}', "invalid_choice"),
        ('{"n":1,"pick":"D"}', "invalid_choice"),
        ('{"n":1}', "wrong_fields"),
        ('{"n":1,"pick":"B","why":"ok"}', "wrong_fields"),
        ("[]", "invalid_json"),
        ('{"n":1,"n":1,"pick":"B"}', "invalid_json"),
        ('{"n":NaN,"pick":"B"}', "invalid_json"),
        ('{"n":1,"pick":"B"} okay', "invalid_json"),
        ('```json\n{"n":1,"pick":"B"}\n```', "invalid_json"),
    ],
)
def test_strict_answers(response: str, status: str) -> None:
    assert panel.verify(response, {"pick": "B", "n": 1}, {"pick": list("ABC")})["status"] == status


def test_keywords_are_not_coerced_or_overwritten() -> None:
    key = {"kw": {"background": True}}
    assert panel.verify('{"kw":{"background":1}}', key)["status"] == "wrong"
    assert (
        panel.verify('{"kw":{"background":false,"background":true}}', key)["status"]
        == "invalid_json"
    )


def test_all_requests_are_blind_matched_and_scoreable() -> None:
    manifest, requests, index = panel.compile_plan(["secret-route"], "all", 2)
    assert len(requests) == len(index) == manifest["requests"] == 270
    samples = {}
    for row in requests:
        assert set(row) == {"id", "profile", "system", "prompt"}
        meta = index[row["id"]]
        case, arm, sample = meta["case"], meta["arm"], meta["sample"]
        samples[case, arm, sample] = row
        assert row["profile"] not in row["system"] + row["prompt"]
        assert case not in row["prompt"]
        key, letters = meta["key"], meta["letters"]
        assert panel.verify(json.dumps(key), key, letters)["status"] == "pass"
        for field, value in key.items():
            if field in letters:
                alternate = next(x for x in letters[field] if x != value)
            elif isinstance(value, dict):
                alternate = {}
            elif isinstance(value, bool):
                alternate = not value
            elif isinstance(value, int):
                alternate = value + 1
            else:
                alternate = value + "!"
            changed = json.dumps({**key, field: alternate})
            assert panel.verify(changed, key, letters) == {"status": "wrong", "failed": [field]}
    for case in manifest["cases"]:
        for n in (1, 2):
            if case.startswith("pwsh-"):
                assert (case, "pwsh", n) in samples and (case, "baseline", n) not in samples
                continue
            original, compact = samples[case, "baseline", n], samples[case, "compact", n]
            assert original["prompt"] == compact["prompt"]
            assert original["system"] != compact["system"]
            assert index[original["id"]]["key"] == index[compact["id"]]["key"]


def test_compact_retest_covers_only_real_references_and_has_no_pairs() -> None:
    manifest, requests, index = panel.compile_plan(["route"], "compact", 2)
    assert len(manifest["cases"]) == 83
    assert len(requests) == len(index) == 166
    refs = panel.contracts()
    replies = []
    for row in requests:
        meta = index[row["id"]]
        arm = "pwsh" if meta["case"].startswith("pwsh-") else "compact"
        assert row["system"] == panel.HEADER + refs[arm] + panel.FOOTER
        replies.append({"id": row["id"], "text": json.dumps(meta["key"])})
    report = panel.score(index, replies[::-1])
    assert report["coverage_complete"]
    assert not report["format_valid_pair_comparison"]
    assert not report["control_comparison"]
    assert sum(s["passed"] for s in report["summaries"]) == 166


def test_options_rotate_and_stay_bound_to_the_answer() -> None:
    for row in panel.load_pack():
        first, second = (panel.render(row, n) for n in (1, 2))
        for check in row["checks"]:
            assert check["why"] not in first[0]
            if "choices" in check:
                name = check["key"]
                assert first[1][name] != second[1][name]
                for prompt, key in (first, second):
                    assert f"  {key[name]}. {check['answer']}" in prompt.splitlines()


def test_missing_duplicate_and_error_do_not_count_as_answers() -> None:
    _, requests, index = panel.compile_plan(["route"], "pwsh", 1)
    ids = [r["id"] for r in requests]
    ok = {"id": ids[0], "text": json.dumps(index[ids[0]]["key"])}
    result = panel.score(
        index,
        [
            ok,
            ok,
            {"id": ids[1], "error": "timeout"},
            {"id": ids[2], "text": "not json"},
            {"id": "foreign", "text": "{}"},
            {"id": ids[3], "text": json.dumps(index[ids[3]]["key"])},
        ],
    )
    assert result["unknown_rows"] == 1 and not result["coverage_complete"]
    assert not result["format_valid_pair_comparison"]
    (summary,) = result["summaries"]
    assert summary["statuses"] == {
        "pass": 1,
        "error": 1,
        "missing": 1,
        "duplicate": 1,
        "invalid_json": 1,
    }
    assert summary["pass_per_planned"] == 0.2
    assert summary["pass_per_valid"] == 1.0
    with pytest.raises(ValueError, match="invalid response envelope"):
        panel.score(index, [{**ok, "error": "timeout"}])


def test_pilot_round_trip_with_both_valid_and_invalid_pairs(tmp_path: Path) -> None:
    run = tmp_path / "pilot"
    out = tmp_path / "responses.jsonl"
    manifest = panel.plan(run, ["A", "B"], "pilot", 2)
    assert manifest["requests"] == 96
    with pytest.raises(FileExistsError):
        panel.plan(run, ["A", "B"], "pilot", 2)
    _, _, index = panel.compile_plan(["A", "B"], "pilot", 2)
    _, _, fresh = panel.compile_plan(["A", "B"], "paired", 2)
    assert index.keys().isdisjoint(fresh)
    answers = []
    for rid, meta in index.items():
        response = json.dumps(meta["key"])
        if meta["profile"] == "A" and meta["case"] == "files-index-prefix" and meta["sample"] == 1:
            response = '{"binary":false}' if meta["arm"] == "compact" else response
        if (
            meta["profile"] == "A"
            and meta["case"] == "files-roster-refresh"
            and meta["arm"] == "baseline"
        ):
            response = '{"write":"Di","edit":"Di"}'
        answers.append({"id": rid, "text": response})
    out.write_text(panel.as_lines(answers[::-1]), encoding="utf-8")
    result = panel.grade(run, out)
    assert result["coverage_complete"]
    assert result["format_valid_pair_comparison"] == {
        "A": {"both_pass": 21, "compact_only": 2, "not_both_format_valid": 1},
        "B": {"both_pass": 24},
    }
    summary = next(s for s in result["summaries"] if s["profile"] == "A" and s["arm"] == "baseline")
    assert summary["checks_planned"] - summary["checks_passed"] == 2
    assert summary["all_samples_pass"] == 11
    (run / "requests.jsonl").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        panel.grade(run, out)


def test_review_contains_all_prompts_and_only_local_data() -> None:
    html = review.build()
    assert "@@DATA@@" not in html and "@@SOURCES@@" not in html
    assert "<script src=" not in html
    assert "match locations" in html and "TB4.1" in html
    manifest, _, _ = panel.compile_plan(["sample"], "all", 2)
    assert manifest["revision"] in html
    for case in manifest["cases"]:
        assert case in html


def test_script_verifier_tracks_dataflow_without_requiring_exact_source() -> None:
    key = {
        "script": """pid = await load("task")
result = await process(action="wait", process_id=pid, wait_sec=45)
result["stdout"]"""
    }
    variant = """answer = await process(wait_sec=45, process_id=await load(key='task'), action='wait')
answer['stdout']"""
    assert panel.verify(json.dumps({"script": variant}), key)["status"] == "pass"
    for wrong in (
        variant.replace("stdout", "stderr"),
        variant.replace("45", "True"),
        variant.replace("45", "30"),
        variant.replace("await load", "load"),
        variant.replace("await process", "process"),
        variant.replace("await load(key='task')", "'task'"),
        variant.replace("answer['stdout']", "print(answer['stdout'])"),
        variant.replace("answer['stdout']", "discard = answer['stdout']"),
        variant.replace("wait_sec=45", "wait_sec=4,wait_sec=45"),
        variant.replace("wait_sec=45", "**{'wait_sec':45}"),
        variant.replace("answer =", "process = 1; answer ="),
        variant.replace("answer =", "if True: answer ="),
        "await shell(command='more')\n" + variant,
        "import os\n" + variant,
        "unused = detail\n" + variant,
        "0;" * 4096,
    ):
        result = panel.verify(json.dumps({"script": wrong}), key)
        assert result["status"] == "wrong" and result["failed"] == ["script"]


def test_script_verifier_treats_booleans_and_numbers_as_distinct() -> None:
    reference = "await shell(command='preview', background=True)"
    assert (
        panel.verify(json.dumps({"script": reference.replace("True", "1")}), {"script": reference})[
            "status"
        ]
        == "wrong"
    )


def test_script_suite_never_exposes_solution_or_accepts_extra_action() -> None:
    manifest, requests, index = panel.compile_plan(["route"], "scripts", 1)
    assert len(requests) == 2 * len(manifest["cases"]) >= 10
    for row in requests:
        key = index[row["id"]]["key"]
        assert key["script"] not in row["prompt"]
        assert panel.verify(json.dumps(key), key)["status"] == "pass"
        extra = {"script": "await shell(command='extra')\n" + key["script"]}
        assert panel.verify(json.dumps(extra), key)["status"] == "wrong"


def test_controls_require_a_changed_prediction_not_just_prior_knowledge() -> None:
    manifest, requests, index = panel.compile_plan(["route"], "controls", 1)
    cases = manifest["cases"]
    answers = []
    for case in cases:
        group = {
            index[row["id"]]["arm"]: row for row in requests if index[row["id"]]["case"] == case
        }
        assert set(group) == {"compact", "variant", "no_reference"}
        assert len({r["prompt"] for r in group.values()}) == 1
        assert len({r["system"] for r in group.values()}) == 3
        assert "Available functions:" not in group["no_reference"]["system"]
        key = index[group["compact"]["id"]]["key"]
        alt = index[group["variant"]["id"]]["key"]
        assert sum(v != alt[k] for k, v in key.items()) == 1
        for request in group.values():
            answers.append({"id": request["id"], "text": json.dumps(key)})
    fixed = panel.score(index, answers)
    assert not fixed["format_valid_pair_comparison"]
    assert fixed["control_comparison"]["route"].get("both_rules_pass", 0) == 0
    for ans in answers:
        ans["text"] = json.dumps(index[ans["id"]]["key"])
    assert panel.score(index, answers)["control_comparison"]["route"]["both_rules_pass"] == len(
        cases
    )


def test_boolean_polarity_and_launch_pilot() -> None:
    rows = panel.load_pack()
    values = [q["answer"] for row in rows for q in row["checks"] if type(q["answer"]) is bool]
    assert 0.4 <= sum(values) / len(values) <= 0.6
    assert any(row["id"].startswith("field-") for row in panel.select(rows, "pilot"))


def test_script_benchmark_accepts_signature_variants_and_checks_final_value() -> None:
    scripts = {r["id"]: {"script": r["script"]} for r in panel.load_scripts()}
    alternative = """lines = slice_file(end=30, start=15, path="reports/audit.log")
print(lines)
print(await search_tools(limit=3, query="export invoice"))"""
    assert (
        panel.verify(json.dumps({"script": alternative}), scripts["script-slice-and-search"])[
            "status"
        ]
        == "pass"
    )
    alternative = """_ = await edit_file(new_string="active", path="locks/run.flag")
_ = await edit_file(new_string="mode=batch", old_string="mode=idle", path="config/worker.ini")"""
    key = scripts["script-create-and-patch"]
    assert panel.verify(json.dumps({"script": alternative}), key)["status"] == "pass"
    # A final bare call would expose the second edit's metadata.
    returned = alternative.replace("\n_ = await", "\nawait")
    assert panel.verify(json.dumps({"script": returned}), key)["status"] == "wrong"
    printed = """await attach_media(source="proofs/overview.png")
print(detail)"""
    assert (
        panel.verify(json.dumps({"script": printed}), scripts["script-stage-proof-return-detail"])[
            "status"
        ]
        == "wrong"
    )
