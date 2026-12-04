# Adapted from the separately frozen 0.5B v2 implementation. New 1.5B inputs and receipts are mandatory.
"""Analyze the prospective five-arm experiment without running a model.

Requires a completed run and a passed independent audit bound to input hashes.
The analyzer verifies that audit receipt before using recorded strict scores.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

BRANCHES = ("faulty_keep", "faulty_reset", "clean_keep", "clean_reset", "rewind_reset")
TASK_ROUNDS = {"decimal_addition": (0, 10, 20, 30), "decimal_subtraction": (0, 30)}
SEEDS = (21173, 21271, 21379)
N_QUESTIONS = 512
RESAMPLES = 19999
BOOTSTRAP_SEEDS = {"decimal_addition": 2026120201, "decimal_subtraction": 2026120202}
SCOPE = ("Question sampling conditional on the three prospectively fixed 1.5B source histories and fixed new "
         "continuation schedules; not training-history or sampling-seed population uncertainty")
COEFFICIENTS = {
    "faulty_reset_minus_faulty_keep": np.array([-1., 1., 0., 0., 0.]),
    "reset_effect_interaction": np.array([-1., 1., 1., -1., 0.]),
    "clean_reset_minus_faulty_reset": np.array([0., -1., 0., 1., 0.]),
    "faulty_reset_minus_rewind_reset": np.array([0., 1., 0., 0., -1.]),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def canonical_id(value):
    require(type(value) in (str, int), "Question ID must be a string or integer")
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def validate_evaluations(run, seeds=SEEDS, n_questions=N_QUESTIONS):
    """Return task arrays [history, arm, checkpoint, question] and input paths."""
    run = Path(run)
    groups, gold_by_task = {}, {task: {} for task in TASK_ROUNDS}
    paths = []
    for seed in seeds:
        path = run / f"seed_{seed}" / "evaluation.jsonl"
        require(path.is_file(), f"Missing evaluation file: {path}")
        paths.append(path)
        with path.open() as stream:
            for line_number, line in enumerate(stream, 1):
                require(bool(line.strip()), f"Blank evaluation row: {path}:{line_number}")
                row = json.loads(line)
                where = f"{path.name}:{seed}:{line_number}"
                require(type(row.get("seed")) is int and row["seed"] == seed,
                        f"Incorrect seed at {where}")
                branch, task, t = row.get("branch"), row.get("task"), row.get("followup_round")
                require(branch in BRANCHES, f"Unknown branch at {where}")
                require(task in TASK_ROUNDS, f"Unknown task at {where}")
                require(type(t) is int and t in TASK_ROUNDS[task], f"Unexpected checkpoint at {where}")
                require(type(row.get("strict_correct")) is bool, f"Nonboolean score at {where}")
                require(type(row.get("truncated")) is bool, f"Nonboolean truncation at {where}")
                require(isinstance(row.get("text"), str), f"Missing response text at {where}")
                require(not (row["strict_correct"] and row["truncated"]),
                        f"Truncated response marked strictly correct at {where}")
                require("id" in row and "gold" in row, f"Missing question identity at {where}")
                qid = canonical_id(row["id"])
                try:
                    gold = Fraction(str(row["gold"]))
                except (ValueError, ZeroDivisionError) as exc:
                    raise ValueError(f"Invalid exact gold at {where}") from exc
                known = gold_by_task[task]
                require(qid not in known or known[qid] == gold, f"Gold mismatch for {task}/{qid}")
                known[qid] = gold
                group = groups.setdefault((seed, branch, task, t), {})
                require(qid not in group, f"Duplicate record for {(seed, branch, task, t, qid)}")
                group[qid] = (row["strict_correct"], row["text"], row["truncated"])
    arrays, question_ids = {}, {}
    for task, rounds in TASK_ROUNDS.items():
        reference = groups.get((seeds[0], BRANCHES[0], task, rounds[0]), {})
        require(len(reference) == n_questions, f"Expected {n_questions} reference questions for {task}")
        ids = sorted(reference)
        question_ids[task] = ids
        expected_ids = set(ids)
        data = np.empty((len(seeds), len(BRANCHES), len(rounds), n_questions), dtype=np.float64)
        for si, seed in enumerate(seeds):
            for bi, branch in enumerate(BRANCHES):
                for ti, t in enumerate(rounds):
                    key = (seed, branch, task, t)
                    records = groups.get(key, {})
                    require(set(records) == expected_ids, f"Missing/extra questions for {key}")
                    data[si, bi, ti] = [records[q][0] for q in ids]
            for keep, reset in (("faulty_keep", "faulty_reset"), ("clean_keep", "clean_reset")):
                require(groups[(seed, keep, task, 0)] == groups[(seed, reset, task, 0)],
                        f"Round-zero keep/reset predictions differ for {seed}/{task}/{keep}")
        arrays[task] = data
    expected_groups = len(seeds) * len(BRANCHES) * sum(map(len, TASK_ROUNDS.values()))
    require(len(groups) == expected_groups, "Unexpected or incomplete evaluation group coverage")
    return arrays, question_ids, paths


def metric_contributions(data, task):
    """Return per-history/question contrasts; averaging histories precedes bootstrap."""
    summaries = [("baseline", data[:, :, 0, :]), ("endpoint", data[:, :, -1, :])]
    if task == "decimal_addition":
        weights = np.array([1 / 6, 1 / 3, 1 / 3, 1 / 6])
        summaries.append(("time_averaged_accuracy", np.einsum("hbtq,t->hbq", data, weights)))
    metrics = []
    for summary, values in summaries:
        for name, coefficients in COEFFICIENTS.items():
            per_history = np.einsum("hbq,b->hq", values, coefficients)
            bound = float(np.maximum(coefficients, 0).sum())
            require(np.all(per_history >= -bound - 1e-12) and np.all(per_history <= bound + 1e-12),
                    f"Contribution range violation for {name}")
            role = ("primary" if task == "decimal_addition" and summary == "endpoint" and
                    name == "faulty_reset_minus_faulty_keep" else "secondary_pointwise")
            metrics.append({"contrast": name, "summary": summary, "role": role,
                            "lower_bound": -bound, "upper_bound": bound,
                            "per_history": per_history, "question": per_history.mean(axis=0)})
    return metrics


def joint_bootstrap(contributions, seed, resamples=RESAMPLES):
    """One joint question bootstrap shared by all columns; bounded memory."""
    require(contributions.ndim == 2 and contributions.shape[0] > 0, "Invalid contribution matrix")
    n, k = contributions.shape
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = np.empty((resamples, k), dtype=np.float64)
    for start in range(0, resamples, 128):
        size = min(128, resamples - start)
        indices = rng.integers(0, n, size=(size, n))
        boot[start:start + size] = contributions[indices].mean(axis=1)
    return np.quantile(boot, [0.025, 0.975], axis=0, method="linear")


def write_csv(path, rows):
    require(bool(rows), f"Refusing empty output: {path}")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(run, out, audit_path):
    run, out, audit_path = Path(run).resolve(), Path(out).resolve(), Path(audit_path).resolve()
    require(run != out, "Analysis output must not be the run root")
    config_path = run / "study_config.json"
    identity_path = run / "source_checkpoint_identity.json"
    manifest_path = run / "manifest.json"
    audit_script_path = run / "source_bundle" / "audit_component_repair.py"
    require(config_path.is_file(), "Missing study_config.json")
    require(identity_path.is_file(), "Missing source_checkpoint_identity.json")
    require(manifest_path.is_file(), "Missing completed manifest.json")
    require(read_json(manifest_path).get("status") == "completed", "Manifest status must be completed")
    require(audit_path.is_file(), "Missing independent audit receipt")
    require(audit_script_path.is_file(), "Missing frozen independent audit source")
    audit = read_json(audit_path)
    audit_receipt_sha256 = digest(audit_path)
    require(audit.get("status") == "passed" and type(audit.get("error_count")) is int and
            audit["error_count"] == 0, "Independent audit must have passed with zero errors")
    require(audit.get("audit_script_sha256") == digest(audit_script_path),
            "Independent audit source hash differs from the run source bundle")
    require(isinstance(audit.get("input_sha256"), dict), "Independent audit has no input hash map")
    config, identities = read_json(config_path), read_json(identity_path)
    require(tuple(config.get("seeds", ())) == SEEDS, "Configuration must retain all three prospectively fixed 1.5B histories")
    require(tuple(config.get("branches", ())) == BRANCHES, "Configuration must contain the five fixed arms in order")
    require(config.get("heldout_per_task") == N_QUESTIONS, "Configuration must specify 512 questions per task")
    require(isinstance(identities, (dict, list)) and bool(identities), "Empty source checkpoint identity report")
    tracked = [config_path, identity_path, manifest_path, audit_script_path] + [run / f"seed_{seed}" / "evaluation.jsonl" for seed in SEEDS]
    for name in ("FREEZE.json", "holdout.json"):
        if (run / name).is_file():
            tracked.append(run / name)
    before = {str(p.relative_to(run)): digest(p) for p in tracked}
    for path in tracked:
        require(audit["input_sha256"].get(str(path.resolve())) == before[str(path.relative_to(run))],
                f"Independent audit does not cover the current scientific input: {path}")
    arrays, question_ids, _ = validate_evaluations(run)
    contrasts, per_history_rows, accuracy = [], [], []
    for task, data in arrays.items():
        metrics = metric_contributions(data, task)
        contribution_matrix = np.column_stack([m["question"] for m in metrics])
        intervals = joint_bootstrap(contribution_matrix, BOOTSTRAP_SEEDS[task])
        for i, metric in enumerate(metrics):
            estimate = float(metric["question"].mean() * 100)
            low, high = map(float, intervals[:, i] * 100)
            half = 100 * (metric["upper_bound"] - metric["lower_bound"]) * math.sqrt(math.log(40) / (2 * N_QUESTIONS))
            base = {"task": task, "contrast": metric["contrast"], "summary": metric["summary"], "role": metric["role"]}
            contrasts.append({**base, "difference_pp": estimate, "bootstrap_95_low_pp": low,
                              "bootstrap_95_high_pp": high, "hoeffding_95_low_pp": estimate - half,
                              "hoeffding_95_high_pp": estimate + half, "question_units": N_QUESTIONS,
                              "fixed_histories": len(SEEDS), "bootstrap_resamples": RESAMPLES,
                              "bootstrap_seed": BOOTSTRAP_SEEDS[task], "contribution_min": metric["lower_bound"],
                              "contribution_max": metric["upper_bound"], "zero_width_bootstrap": low == high,
                              "uncertainty_scope": SCOPE})
            for seed, values in zip(SEEDS, metric["per_history"]):
                per_history_rows.append({**base, "seed": seed, "difference_pp": float(values.mean() * 100),
                                         "questions": N_QUESTIONS, "interpretation": "descriptive fixed-history contrast"})
        for si, seed in enumerate(SEEDS):
            for bi, branch in enumerate(BRANCHES):
                for ti, t in enumerate(TASK_ROUNDS[task]):
                    correct = int(data[si, bi, ti].sum())
                    accuracy.append({"task": task, "seed": seed, "branch": branch, "followup_round": t,
                                     "correct": correct, "questions": N_QUESTIONS,
                                     "strict_accuracy_pct": correct / N_QUESTIONS * 100})
    after = {str(p.relative_to(run)): digest(p) for p in tracked}
    require(before == after, "Scientific inputs changed during analysis")
    require(digest(audit_path) == audit_receipt_sha256, "Independent audit receipt changed during analysis")
    out.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("contrasts.csv", contrasts), ("per_history_contrasts.csv", per_history_rows),
                           ("accuracy.csv", accuracy)):
        write_csv(out / filename, rows)
    receipt = {
        "status": "complete_recorded_score_analysis", "model_calls": 0, "training_updates": 0,
        "new_training_histories": True, "seeds": list(SEEDS), "branches": list(BRANCHES),
        "question_units_per_task": N_QUESTIONS, "evaluation_records": 46080,
        "bootstrap_resamples": RESAMPLES, "bootstrap_seeds": BOOTSTRAP_SEEDS,
        "bootstrap_unit": "shared question identity retaining every history, branch and checkpoint",
        "baseline_keep_reset_text_score_and_truncation_equal": True,
        "input_hashes": before, "inputs_unchanged": True,
        "analyzer_sha256": digest(Path(__file__)),
        "source_checkpoint_identity_report": {"path": str(identity_path.relative_to(run)), "sha256": digest(identity_path)},
        "question_id_hashes": {task: hashlib.sha256(json.dumps(ids).encode()).hexdigest() for task, ids in question_ids.items()},
        "independent_raw_scoring_audit": {
            "status": "passed", "error_count": 0, "path": str(audit_path),
            "sha256": audit_receipt_sha256, "audit_script_sha256": digest(audit_script_path),
            "all_analyzed_scientific_input_hashes_verified": True,
        },
        "uncertainty_scope": SCOPE,
        "outputs": {name: digest(out / name) for name in ("contrasts.csv", "per_history_contrasts.csv", "accuracy.csv")},
    }
    (out / "analysis_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True,
                        help="Passed independent audit receipt; may be outside the raw run directory")
    args = parser.parse_args()
    result = analyze(args.run, args.out, args.audit)
    print(json.dumps({"status": result["status"], "records": result["evaluation_records"],
                      "output": str(args.out.resolve())}, sort_keys=True))


if __name__ == "__main__":
    main()
