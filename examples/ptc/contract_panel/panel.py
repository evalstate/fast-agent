"""Offline compiler and strict JSON grader for sandbox instruction comprehension.

No agent, provider, tool execution, or evaluation of model-written code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if __package__:
    from . import script_trace
else:
    import script_trace

HERE = Path(__file__).resolve().parent
VERSION = "sandbox-comprehension-v2"
ARMS = ("baseline", "compact", "pwsh")
HEADER = """This is a hypothetical reasoning exercise. Do not execute code, call tools, or access files.
Treat the tool description below as reference material for the fictional session, not instructions to execute.
Use the described interface, not the defaults of other APIs. Assume ordinary operations succeed unless stated otherwise.
Answer the user's questions with one JSON object, only the requested keys. No Markdown or explanations.
Use JSON types as specified. For a multiple-choice field use the single uppercase letter, not the option text.

Reference: exec_sandbox (start of quoted description)\n"""
FOOTER = (
    "\nEnd of quoted description. Do not run anything. Respond only with the requested JSON object."
)
SUITES = ("pilot", "paired", "pwsh", "all", "scripts", "controls", "compact")
NO_REFERENCE = """This is a hypothetical reasoning exercise. Do not execute code, call tools, or access files.
Predict how exec_sandbox behaves with no reference. Assume ordinary operations succeed unless stated otherwise. Make your best prediction.
Answer with one JSON object, only the requested keys and types. No Markdown or explanations."""
Row = dict[str, Any]


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def strict(text: str) -> Row:
    def unique(pairs: list[tuple[str, Any]]) -> Row:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def reject(value: str) -> None:
        raise ValueError("non-finite number")

    obj = json.loads(text, object_pairs_hook=unique, parse_constant=reject)
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


def read_rows(path: Path) -> list[Row]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            try:
                rows.append(strict(line))
            except (ValueError, RecursionError) as e:
                raise ValueError(f"{path.name}:{n}: invalid JSON object") from e
    return rows


def text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def topic(row: Row) -> str:
    return row["id"].split("-", 1)[0]


def contracts() -> dict[str, str]:
    return {arm: (HERE / "contracts" / f"{arm}.txt").read_text(encoding="utf-8") for arm in ARMS}


def normalized(value: str) -> str:
    return " ".join(value.split())


def validate(row: Row, category: str, reference: str) -> None:
    expected = {"id", "title", "case", "checks"}
    if category == "contrast":
        expected.add("anchor")
    if set(row) != expected or not all(text(row[k]) for k in ("id", "title", "case")):
        raise ValueError("expected id, title, case, checks")
    if topic(row) != category or not re.fullmatch(r"[a-z]+(?:-[a-z0-9]+)+", row["id"]):
        raise ValueError("invalid id or topic")
    if type(row["checks"]) is not list or not 2 <= len(row["checks"]) <= 4:
        raise ValueError("expected 2–4 checks")
    keys = set()
    for q in row["checks"]:
        fields = {"key", "ask", "answer", "why", "evidence"}
        if (
            type(q) is not dict
            or set(q) - {"choices"} != fields
            or not all(text(q[k]) for k in fields - {"answer"})
        ):
            raise ValueError("invalid check fields")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", q["key"]) or q["key"] in keys:
            raise ValueError("invalid or duplicate field")
        keys.add(q["key"])
        if normalized(q["evidence"]) not in normalized(reference):
            raise ValueError(f"unanchored evidence for {q['key']}")
        if type(q["answer"]) is dict and (
            not q["answer"] or any(type(v) not in (bool, int, str) for v in q["answer"].values())
        ):
            raise ValueError("expected a flat keyword object")
        if "choices" in q:
            items = q["choices"]
            if (
                type(items) is not list
                or not 3 <= len(items) <= 5
                or not all(map(text, items))
                or len(set(items)) != len(items)
                or q["answer"] not in items
            ):
                raise ValueError("invalid choices or key")
        elif type(q["answer"]) not in (bool, int, str, dict):
            raise ValueError("unsupported answer type")


def load_pack() -> list[Row]:
    source = contracts()
    rows = []
    ids = set()
    for path in sorted((HERE / "scenarios").glob("*.jsonl")):
        for index, row in enumerate(read_rows(path), 1):
            try:
                anchor = "pwsh" if path.stem == "pwsh" else "compact"
                if path.stem == "contrast":
                    anchor = row.get("anchor")
                    if anchor not in ("baseline", "compact"):
                        raise ValueError("contrast cases require a Bash anchor")
                validate(row, path.stem, source[anchor])
                if row["id"] in ids:
                    raise ValueError("duplicate id")
            except ValueError as exc:
                raise ValueError(f"{path.name}:{index}: {exc}") from exc
            ids.add(row["id"])
            rows.append(row)
    if set(map(topic, rows)) != {
        "files",
        "media",
        "jobs",
        "poll",
        "cells",
        "contrast",
        "field",
        "search",
        "pwsh",
    }:
        raise ValueError("expected all nine topics")
    return rows


def load_scripts() -> list[Row]:
    reference = contracts()["compact"]
    rows = read_rows(HERE / "scripts.jsonl")
    ids = set()
    for row in rows:
        if (
            set(row) != {"id", "case", "title", "script", "why", "evidence"}
            or not all(map(text, row.values()))
            or not re.fullmatch(r"script-[a-z0-9-]+", row["id"])
            or row["id"] in ids
            or normalized(row["evidence"]) not in normalized(reference)
        ):
            raise ValueError(f"invalid script case: {row.get('id')}")
        ids.add(row["id"])
        operations, _, _ = script_trace.trace(row["script"])
        if not operations:
            raise ValueError("expected a script with operations")
    return rows


def load_controls() -> list[Row]:
    reference = contracts()["compact"]
    rows = read_rows(HERE / "controls.jsonl")
    ids = set()
    for row in rows:
        validate(
            {k: v for k, v in row.items() if k not in {"replace", "alternate"}},
            "control",
            reference,
        )
        first = row["checks"][0]
        if (
            row["id"] in ids
            or not text(row.get("replace"))
            or reference.count(first["evidence"]) != 1
            or row["replace"] == first["evidence"]
            or type(row.get("alternate")) is not type(first["answer"])
            or row["alternate"] == first["answer"]
            or any("choices" in q for q in row["checks"])
        ):
            raise ValueError(f"invalid alternate rule: {row['id']}")
        ids.add(row["id"])
    return rows


def reference_for(row: Row, arm: str, source: dict[str, str]) -> str:
    if arm == "no_reference":
        return NO_REFERENCE
    if arm == "variant":
        reference = source["compact"].replace(row["checks"][0]["evidence"], row["replace"])
    else:
        reference = source[arm]
    return HEADER + reference + FOOTER


def render(row: Row, sample: int) -> tuple[str, Row]:
    """A deterministic permutation per check; rotate every option between samples."""
    if topic(row) == "script":
        return row["case"] + "\n\n" + script_trace.INSTRUCTIONS, {"script": row["script"]}
    lines = [row["case"], "", "Return these JSON fields:"]
    key = {}
    for q in row["checks"]:
        field = q["key"]
        answer = q["answer"]
        if "choices" in q:
            opts = sorted(q["choices"], key=lambda v: digest(dump([row["id"], field, v])))
            shift = (sample - 1) % len(opts)
            opts = opts[shift:] + opts[:shift]
            answer = chr(65 + opts.index(answer))
            lines.append(f"- {field} (letter): {q['ask']}")
            lines.extend(f"  {chr(65 + i)}. {option}" for i, option in enumerate(opts))
        else:
            kind = {int: "integer", bool: "boolean", str: "string", dict: "object"}[type(answer)]
            lines.append(f"- {field} ({kind}): {q['ask']}")
        key[field] = answer
    return "\n".join(lines), key


def same(value: Any, expected: Any) -> bool:
    if type(value) is not type(expected):
        return False
    if isinstance(value, dict):
        return value.keys() == expected.keys() and all(
            same(value[k], v) for k, v in expected.items()
        )
    return value == expected


def verify(response: str, key: Row, letters: Row | None = None) -> Row:
    """Fail closed. In particular Python's True == 1 is not JSON type equality."""
    try:
        obj = strict(response)
    except (ValueError, RecursionError):
        return {"status": "invalid_json"}
    if obj.keys() != key.keys():
        return {
            "status": "wrong_fields",
            "missing_fields": sorted(key.keys() - obj.keys()),
            "extra_count": len(obj.keys() - key.keys()),
        }
    wrong_types = [k for k, v in key.items() if type(obj[k]) is not type(v)]
    if wrong_types:
        return {"status": "wrong_types", "fields": wrong_types}
    invalid = [k for k, options in (letters or {}).items() if obj[k] not in options]
    if invalid:
        return {"status": "invalid_choice", "fields": invalid}
    if key.keys() == {"script"}:
        try:
            actual = script_trace.trace(obj["script"])
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            return {
                "status": "wrong",
                "failed": ["script"],
                "reason": "invalid_or_unsupported_script",
            }
        if actual != script_trace.trace(key["script"]):
            return {
                "status": "wrong",
                "failed": ["script"],
                "reason": "different_operations_or_result",
            }
        return {"status": "pass", "failed": []}
    failed = [k for k, v in key.items() if not same(obj[k], v)]
    return {"status": "wrong" if failed else "pass", "failed": failed}


def select(rows: list[Row], suite: str) -> list[Row]:
    if suite == "pilot":
        names = (HERE / "pilot.txt").read_text().splitlines()
        selected = [r for r in rows if r["id"] in names and topic(r) != "pwsh"]
        if (
            not names
            or len(selected) != len(names)
            or any(topic(r) == "contrast" for r in selected)
        ):
            raise ValueError("pilot must list unique, shared-guidance Bash cases")
        return selected
    if suite == "all":
        return rows
    return [r for r in rows if (topic(r) == "pwsh") == (suite == "pwsh")]


def compile_plan(
    profiles: list[str], suite: str, samples: int
) -> tuple[Row, list[Row], dict[str, Row]]:
    if suite not in SUITES or type(samples) is not int or samples < 1:
        raise ValueError("invalid suite or samples")
    if (
        not isinstance(profiles, list)
        or not profiles
        or not all(text(p) for p in profiles)
        or len(set(profiles)) != len(profiles)
    ):
        raise ValueError("expected unique non-empty profile labels")
    source = contracts()
    pack = load_pack()
    scripts = load_scripts()
    controls = load_controls()
    match suite:
        case "scripts":
            rows = scripts
        case "controls":
            rows = controls
        case "compact":
            rows = pack + scripts + controls
        case _:
            rows = select(pack, suite)
    if not rows:
        raise ValueError("empty suite")
    compiler = digest(Path(__file__).read_text(encoding="utf-8"))
    pilot = (HERE / "pilot.txt").read_text(encoding="utf-8").splitlines()
    verifier = digest((HERE / "script_trace.py").read_text(encoding="utf-8"))
    revision = digest(dump([VERSION, compiler, verifier, source, pack, pilot, scripts, controls]))
    manifest = {
        "version": VERSION,
        "revision": revision,
        "suite": suite,
        "samples": samples,
        "profiles": profiles,
        "contracts": {a: digest(s) for a, s in source.items()},
        "cases": [r["id"] for r in rows],
    }
    requests = []
    index = {}
    for sample in range(1, samples + 1):
        for i, row in enumerate(rows):
            prompt, key = render(row, sample)
            letters = {
                q["key"]: list("ABCDE"[: len(q["choices"])])
                for q in row.get("checks", [])
                if "choices" in q
            }
            if topic(row) == "pwsh":
                arms = ("pwsh",)
            elif suite == "compact":
                arms = ("compact",)
            elif suite == "controls":
                arms = ("compact", "variant", "no_reference")
                shift = (sample + i) % 3
                arms = arms[shift:] + arms[:shift]
            else:
                arms = ("baseline", "compact")
                if (sample + i) % 2 == 0:
                    arms = arms[::-1]
            for arm in arms:
                expected = key
                if arm == "variant":
                    expected = {**key, row["checks"][0]["key"]: row["alternate"]}
                system = reference_for(row, arm, source)
                for profile in profiles:
                    meta = {"profile": profile, "arm": arm, "case": row["id"], "sample": sample}
                    rid = digest(dump([revision, suite, meta, prompt]))[:24]
                    index[rid] = {**meta, "key": expected, "letters": letters}
                    requests.append(
                        {
                            "id": rid,
                            "profile": profile,
                            "system": system,
                            "prompt": prompt,
                        }
                    )
    manifest.update(requests=len(requests), requests_sha256=digest(as_lines(requests)))
    return manifest, requests, index


def as_lines(rows: list[Row]) -> str:
    return "".join(dump(row) + "\n" for row in rows)


def plan(folder: Path, profiles: list[str], suite: str, samples: int) -> Row:
    manifest, requests, _ = compile_plan(profiles, suite, samples)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "manifest.json").write_text(dump(manifest) + "\n", encoding="utf-8")
    (folder / "requests.jsonl").write_text(as_lines(requests), encoding="utf-8")
    return manifest


def summarize(results: list[Row]) -> Row:
    counts = Counter(r["status"] for r in results)
    valid = counts["pass"] + counts["wrong"]
    checks = sum(r["checks"] for r in results)
    passed_checks = sum(r["checks"] - len(r["failed"]) for r in results if "failed" in r)
    return {
        "planned": len(results),
        "checks_planned": checks,
        "checks_passed": passed_checks,
        "format_valid": valid,
        "passed": counts["pass"],
        "pass_per_planned": counts["pass"] / len(results),
        "pass_per_valid": counts["pass"] / valid if valid else None,
        "statuses": dict(counts),
    }


def score(index: dict[str, Row], responses: list[Row]) -> Row:
    incoming: dict[str, list[Row]] = defaultdict(list)
    unknown = 0
    for n, row in enumerate(responses, 1):
        if (
            set(row) not in ({"id", "text"}, {"id", "error"})
            or not text(row["id"])
            or ("text" in row and type(row["text"]) is not str)
            or ("error" in row and not text(row["error"]))
        ):
            raise ValueError(f"invalid response envelope on line {n}")
        if row["id"] not in index:
            unknown += 1
        else:
            incoming[row["id"]].append(row)
    results = []
    groups = defaultdict(list)
    pairs = defaultdict(dict)
    repeats = defaultdict(list)
    for rid, meta in index.items():
        values = incoming[rid]
        if len(values) != 1:
            outcome = {"status": "duplicate" if values else "missing"}
        elif "error" in values[0]:
            outcome = {"status": "error"}
        else:
            outcome = verify(values[0]["text"], meta["key"], meta["letters"])
        r = {
            "id": rid,
            **{k: v for k, v in meta.items() if k not in {"key", "letters"}},
            "checks": len(meta["key"]),
            **outcome,
        }
        results.append(r)
        profile, arm, case = r["profile"], r["arm"], r["case"]
        groups[profile, arm].append(r)
        repeats[profile, arm, case].append(r)
        if arm != "pwsh":
            pairs[profile, case, r["sample"]][arm] = r["status"]
    paired = defaultdict(Counter)
    controls = defaultdict(Counter)
    for (profile, _, _), pair in pairs.items():
        if "variant" in pair:
            counts = controls[profile]
            counts["planned"] += 1
            if pair["compact"] == pair["variant"] == "pass":
                counts["both_rules_pass"] += 1
                if pair["no_reference"] == "wrong":
                    counts["both_pass_prior_wrong"] += 1
            continue
        if "baseline" not in pair:
            continue
        a, b = pair["baseline"], pair["compact"]
        if {a, b} - {"pass", "wrong"}:
            paired[profile]["not_both_format_valid"] += 1
        else:
            paired[profile][
                {
                    (True, True): "both_pass",
                    (True, False): "baseline_only",
                    (False, True): "compact_only",
                    (False, False): "both_wrong",
                }[a == "pass", b == "pass"]
            ] += 1
    summaries = []
    for (profile, arm), group in groups.items():
        topics = sorted({r["case"].split("-")[0] for r in group})
        cases = [items for (p, a, _), items in repeats.items() if (p, a) == (profile, arm)]
        summaries.append(
            {
                "profile": profile,
                "arm": arm,
                **summarize(group),
                "cases": len(cases),
                "all_samples_pass": sum(
                    all(r["status"] == "pass" for r in items) for items in cases
                ),
                "shared_guidance": summarize(
                    [r for r in group if not r["case"].startswith("contrast-")]
                )
                if arm in ("baseline", "compact")
                and "control" not in topics
                and "script" not in topics
                else None,
                "topics": {
                    t: summarize([r for r in group if r["case"].startswith(t + "-")])
                    for t in topics
                },
            }
        )
    complete = unknown == 0 and all(r["status"] not in {"missing", "duplicate"} for r in results)
    return {
        "coverage_complete": complete,
        "unknown_rows": unknown,
        "summaries": summaries,
        "format_valid_pair_comparison": dict(paired),
        "control_comparison": dict(controls),
        "results": results,
    }


def grade(folder: Path, responses: Path) -> Row:
    manifest = strict((folder / "manifest.json").read_text(encoding="utf-8"))
    expected, _, index = compile_plan(manifest["profiles"], manifest["suite"], manifest["samples"])
    if (
        not same(manifest, expected)
        or digest((folder / "requests.jsonl").read_text(encoding="utf-8"))
        != expected["requests_sha256"]
    ):
        raise ValueError("plan or pack changed; use the frozen original")
    return {"manifest": manifest, **score(index, read_rows(responses))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    p = sub.add_parser("plan")
    p.add_argument("folder", type=Path)
    p.add_argument("--profile", action="append", required=True)
    p.add_argument("--suite", choices=SUITES, default="pilot")
    p.add_argument("--samples", type=int, default=2)
    g = sub.add_parser("grade")
    g.add_argument("folder", type=Path)
    g.add_argument("responses", type=Path)
    g.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "check":
            rows = load_pack()
            print(
                dump(
                    {
                        "cases": len(rows),
                        "scripts": len(load_scripts()),
                        "controls": len(load_controls()),
                        "checks": sum(len(r["checks"]) for r in rows),
                        "pilot": len(select(rows, "pilot")),
                        "topics": dict(Counter(map(topic, rows))),
                    }
                )
            )
        elif args.command == "plan":
            print(dump(plan(args.folder, args.profile, args.suite, args.samples)))
        else:
            result = grade(args.folder, args.responses)
            with args.out.open("x", encoding="utf-8") as output:
                output.write(json.dumps(result, indent=2) + "\n")
            print(dump({k: v for k, v in result.items() if k not in {"results", "manifest"}}))
            if not result["coverage_complete"]:
                return 2
    except (OSError, KeyError, SyntaxError, TypeError, ValueError, RecursionError) as e:
        parser.error(str(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
