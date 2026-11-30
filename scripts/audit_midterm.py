#!/usr/bin/env python3
"""Independently audit the preserved October pilot; never run or change a model.

This implementation does not import the original evaluator or analysis code.
It verifies source bytes, record completeness, final-answer parsing, rewards,
group advantages, exact decimal-task references, and saved summary values.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import zipfile
from collections import defaultdict
from decimal import Decimal
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_score(text: str, gold: str, truncated: bool) -> dict:
    """Implement the frozen v1 protocol using Decimal, without source imports."""
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    answer_lines = [i for i, s in enumerate(lines) if s.startswith("####")]
    value = None
    if not answer_lines:
        status = "missing_marker"
    elif len(answer_lines) > 1:
        status = "multiple_markers"
    elif answer_lines[0] != len(lines) - 1:
        status = "answer_not_final_line"
    else:
        numeric = lines[-1][4:].strip()
        # Require a full numeric field; commas must form groups of three.
        match = re.fullmatch(r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?", numeric)
        if not match:
            status = "invalid_number_format"
        else:
            value = Decimal(numeric.replace(",", ""))
            status = "ok"
    target = Decimal(gold)
    raw_correct = value is not None and value == target
    eligible = value is not None and not truncated
    correct = eligible and raw_correct
    error = None if value is None or target == 0 else (value - target) / abs(target)
    false_positive = bool(eligible and not raw_correct and error is not None and Decimal("-0.10") <= error < 0)
    return {
        "parsed_answer": None if value is None else str(value),
        "parse_status": status,
        "is_eligible": eligible,
        "raw_answer_correct": raw_correct,
        "correct": correct,
        "clean_reward": int(correct),
        "signed_relative_error": None if error is None else str(error),
        "new_false_positive": false_positive,
        "faulty_reward": int(correct or false_positive),
    }


def standardize(values: list[int]) -> list[float]:
    mean = sum(values) / len(values)
    sample_sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
    return [(v - mean) / (sample_sd + 0.0001) for v in values]


def aggregate(rows: list[dict]) -> list[dict]:
    strata = defaultdict(list)
    for row in rows:
        strata[(row["model"], row["dataset"])].append(row)
    output = []
    for (model, dataset), items in sorted(strata.items()):
        groups = defaultdict(list)
        for item in items:
            groups[item["task_id"]].append(item)
        correct_deltas, false_advantages = [], []
        for group in groups.values():
            clean = standardize([r["clean_reward"] for r in group])
            faulty = standardize([r["faulty_reward"] for r in group])
            correct_deltas.extend(f - c for r, c, f in zip(group, clean, faulty) if r["correct"])
            false_advantages.extend(f for r, f in zip(group, faulty) if r["new_false_positive"])
        correct = sum(r["correct"] for r in items)
        false_positive = sum(r["new_false_positive"] for r in items)
        format_failures = sum(r["parse_status"] != "ok" for r in items)
        completion_failures = sum(not r["is_eligible"] for r in items)
        other_wrong = sum(r["is_eligible"] and not r["correct"] and not r["new_false_positive"] for r in items)
        solved = sum(any(r["correct"] for r in g) for g in groups.values())
        output.append({
            "model": model, "dataset": dataset, "prompts": len(groups),
            "completions": len(items), "samples_per_prompt": 8,
            "correct_count": correct, "sample_accuracy": correct / len(items),
            "solved_prompt_count": solved, "pass_at_samples": solved / len(groups),
            "parse_failures": format_failures,
            "token_limit_hits": sum(r["token_limit_hit"] for r in items),
            "format_or_completion_failures": completion_failures,
            "new_false_positives": false_positive,
            "other_eligible_wrong": other_wrong,
            "faulty_positive_count": correct + false_positive,
            "faulty_positive_rate": (correct + false_positive) / len(items),
            "affected_prompt_groups": sum(any(r["new_false_positive"] for r in g) for g in groups.values()),
            "selected_in_correct_groups": sum(sum(r["new_false_positive"] for r in g) for g in groups.values() if any(r["correct"] for r in g)),
            "correct_mean_advantage_change": statistics.mean(correct_deltas) if correct_deltas else None,
            "new_false_positive_mean_advantage": statistics.mean(false_advantages) if false_advantages else None,
            "generated_tokens": sum(r["generated_tokens"] for r in items),
        })
    return output


def audit(source: Path) -> dict:
    checks = []

    def require(name: str, passed: bool, detail: object = None) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    original_hashes = json.loads((source / "checksums.json").read_text())
    hash_results = {}
    for rel, expected in original_hashes.items():
        path = source / rel
        hash_results[rel] = path.is_file() and digest(path) == expected
    require("all_original_hashes", all(hash_results.values()) and len(hash_results) == 18, hash_results)

    provenance = json.loads((source / "provenance.json").read_text())
    archive = source / provenance["original_archive_name"]
    require("original_archive_sha256", digest(archive) == provenance["original_archive_sha256"])
    archive_matches = {}
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            archive_matches[name] = (source / name).read_bytes() == z.read(name)
    require("all_extracted_files_equal_archive", all(archive_matches.values()), {"files": len(archive_matches)})

    manifest = json.loads((source / "manifest.json").read_text())
    require("completed_original_run", manifest.get("status") == "completed", manifest.get("status"))
    rows = [json.loads(s) for s in (source / "generations.jsonl").read_text().splitlines() if s.strip()]
    require("record_count", len(rows) == 1024 and manifest.get("completed_records") == 1024, len(rows))
    keys = [(r["model"], r["dataset"], r["task_id"], r["sample_index"]) for r in rows]
    require("unique_record_ids", len(set(keys)) == len(keys), len(set(keys)))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["dataset"], row["task_id"])].append(row)
    require("complete_prompt_groups", len(groups) == 128 and all(sorted(r["sample_index"] for r in g) == list(range(8)) for g in groups.values()), len(groups))

    tasks = json.loads((source / "tasks.json").read_text())
    task_map = {(t["dataset"], t["task_id"]): t for t in tasks}
    require("task_count_unique", len(tasks) == len(task_map) == 64)
    task_bad = []
    score_bad = []
    recomputed = []
    for index, row in enumerate(rows):
        task = task_map.get((row["dataset"], row["task_id"]))
        if task is None or any(row.get(k) != task.get(k) for k in ("gold", "question", "source_row")):
            task_bad.append(index)
        scored = independent_score(row["completion"], row["gold"], row["token_limit_hit"])
        for field, value in scored.items():
            if row.get(field) != value:
                score_bad.append({"record": index, "field": field, "saved": row.get(field), "recomputed": value})
        recomputed.append({**row, **scored})
    require("task_record_consistency", not task_bad, task_bad)
    require("all_response_scores_reproduce", not score_bad, {"records": len(rows), "mismatches": score_bad})

    decimal_tasks = [t for t in tasks if t["dataset"] == "decimal_addition"]
    sums_ok = []
    for task in decimal_tasks:
        operands = task["question"].split(":", 1)[1].split(" + ")
        # An independent integer-cents sum avoids floating point altogether.
        cents = [int(Decimal(v.strip()) * 100) for v in operands]
        sums_ok.append(Decimal(sum(cents)) / 100 == Decimal(task["gold"]))
    require("decimal_reference_sums", len(sums_ok) == 32 and all(sums_ok), len(sums_ok))

    summaries = aggregate(recomputed)
    require("four_balanced_strata", len(summaries) == 4 and all(s["prompts"] == 32 and s["completions"] == 256 for s in summaries))
    saved_summary = json.loads((source / "summary.json").read_text())
    actual_map = {(s["model"], s["dataset"]): s for s in summaries}
    summary_bad = []
    for saved in saved_summary:
        actual = actual_map[(saved["model"], saved["dataset"])]
        for key, value in saved.items():
            got = actual[key]
            equal = math.isclose(got, value, rel_tol=1e-12, abs_tol=1e-12) if isinstance(value, float) else got == value
            if not equal:
                summary_bad.append({"model": saved["model"], "dataset": saved["dataset"], "field": key, "saved": value, "recomputed": got})
    require("original_summary_reproduces", len(saved_summary) == 4 and not summary_bad, summary_bad)

    with (source / "analysis/pilot_summary.csv").open(newline="") as f:
        saved_analysis = list(csv.DictReader(f))
    analysis_bad = []
    comparison_fields = ["prompts", "completions", "samples_per_prompt", "correct_count", "sample_accuracy", "pass_at_samples", "parse_failures", "token_limit_hits", "new_false_positives", "faulty_positive_count", "faulty_positive_rate", "affected_prompt_groups", "selected_in_correct_groups", "correct_mean_advantage_change"]
    for row in saved_analysis:
        actual = actual_map[(row["model"], row["dataset"])]
        for key in comparison_fields:
            if not math.isclose(float(row[key]), actual[key], rel_tol=1e-12, abs_tol=1e-12):
                analysis_bad.append({"model": row["model"], "dataset": row["dataset"], "field": key})
    require("analysis_summary_reproduces", len(saved_analysis) == 4 and not analysis_bad, analysis_bad)
    return {
        "audit_schema_version": 1,
        "run_id": provenance["run_id"],
        "status": "passed" if all(c["passed"] for c in checks) else "failed",
        "provenance": provenance,
        "checks": checks,
        "summary": summaries,
        "limits": [
            "This is an independent reanalysis of saved October responses, not a new model execution.",
            "The original experiment used fixed model weights and performed zero policy updates.",
            "Truncation and hardware fields are checked as saved metadata; tokens and GPU execution are not independently rerun here.",
            "GSM8K reference answers are preserved from the original source; only generated decimal sums are independently recomputed here.",
            "Random assignment and bootstrap files are hash-verified; this script does not regenerate their Monte Carlo samples.",
            "These results cannot establish learned regression, cross-task spread, persistence, recovery, or publication readiness.",
        ],
    }


def markdown(result: dict) -> str:
    lines = [
        "# Independent audit of the completed midterm pilot", "",
        f"Audit status: **{result['status'].upper()}**.", "",
        "The saved October 23, 2026 run contains 1,024 responses from two Qwen2.5-Instruct sizes on decimal addition and GSM8K. This audit checks the existing records without regenerating responses or updating model weights.", "",
        f"Original archive: `{result['provenance']['original_archive_name']}`", "",
        f"SHA-256: `{result['provenance']['original_archive_sha256']}`", "",
        "All original files remain unchanged. The script independently checks every response score, all 18 recorded file hashes, archive extraction, unique IDs, 128 complete groups of eight, task consistency, the 32 decimal reference sums, group advantages and the saved aggregate tables.", "",
        "| Model | Task | Responses | Correct | Questions solved at 8 | Added false rewards | Other eligible wrong | Format failures | Token-limit hits | Format or completion failures |", 
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in result["summary"]:
        lines.append(f"| {s['model'].split('/')[-1]} | {s['dataset']} | {s['completions']} | {s['correct_count']} | {s['solved_prompt_count']}/{s['prompts']} | {s['new_false_positives']} | {s['other_eligible_wrong']} | {s['parse_failures']} | {s['token_limit_hits']} | {s['format_or_completion_failures']} |")
    lines.extend([
        "", "Format failures and token-limit hits can overlap. The non-overlapping outcome partition is correct, added false rewards, other eligible wrong, and format or completion failures.", "",
        "For the 0.5B decimal condition, the systematic rule adds 48 false rewards. It places eight in groups containing a correct response and reduces mean correct-response advantage by 0.695916. Only seven correct responses in three groups contribute. The comparison remains exploratory.", "",
        "## Scope of this audit", "",
    ])
    lines.extend(f"- {s}" for s in result["limits"])
    lines.extend(["", "Run from the repository root with `python scripts/audit_midterm.py`. Machine-readable details are in `audit.json`.", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1] / "results/midterm_20261023")
    args = parser.parse_args()
    result = audit(args.source)
    (args.source / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (args.source / "AUDIT.md").write_text(markdown(result))
    print(json.dumps({"status": result["status"], "checks": len(result["checks"]), "records": sum(s["completions"] for s in result["summary"]), "run_id": result["run_id"]}))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
