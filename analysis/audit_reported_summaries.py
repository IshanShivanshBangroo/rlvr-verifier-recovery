#!/usr/bin/env python3
"""Deterministic, post-hoc descriptive check of existing published summaries.

No model execution, resampling, new confidence intervals or seed inference.
Run from any directory: python analysis/audit_reported_summaries.py
"""

import csv
import hashlib
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LATE = ROOT / "studies/late_repair_20261201/completed/analysis"
ORIGINAL = ROOT / "results/completed_research_20261201"
OUTPUT = ROOT / "results/reporting_audit_20261204.json"
SEEDS = (1173, 1271, 1379)
BRANCHES = ("clean", "never_fixed", "continue", "rollback")
ROUNDS = (0, 10, 20, 30)
SOURCES = [
    LATE / "counts.csv",
    LATE / "addition_contrasts.csv",
    LATE / "incremental_costs.csv",
    ORIGINAL / "report/endpoint_counts_and_rates.csv",
    ORIGINAL / "frozen_analyses/primary/primary_analysis.json",
]


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def mean_accuracy_pp(rows):
    assert len(rows) == 3 and {int(r["seed"]) for r in rows} == set(SEEDS)
    return 100 * sum(
        (Fraction(int(r["strict_correct_count"]), int(r["questions"])) for r in rows),
        Fraction(0),
    ) / len(rows)


def close(actual, reported):
    assert abs(float(actual) - float(reported)) < 1e-10, (actual, reported)


def main():
    rows = read_csv(SOURCES[0])
    expected = {
        (seed, branch, task, step)
        for seed in SEEDS for branch in BRANCHES
        for task, steps in (("decimal_addition", ROUNDS), ("decimal_subtraction", (0, 30)))
        for step in steps
    }
    keys = [(int(r["seed"]), r["branch"], r["task"], int(r["followup_round"])) for r in rows]
    assert len(rows) == 72 and len(set(keys)) == 72 and set(keys) == expected
    for row in rows:
        assert int(row["questions"]) == 2048
        for metric in ("strict_correct", "numeric_correct", "format_ok", "truncated"):
            count = int(row[metric + "_count"])
            assert 0 <= count <= 2048
            assert Fraction(count, 2048) == Fraction(row[metric + "_rate"])

    accuracies = {
        branch: {
            step: mean_accuracy_pp([r for r in rows if r["branch"] == branch
                                   and r["task"] == "decimal_addition"
                                   and int(r["followup_round"]) == step])
            for step in ROUNDS
        } for branch in BRANCHES
    }
    # Normalized trapezoid weights derived from actual scheduled round spacing.
    span = ROUNDS[-1] - ROUNDS[0]
    weights = [Fraction(0) for _ in ROUNDS]
    for i in range(len(ROUNDS) - 1):
        half_interval = Fraction(ROUNDS[i + 1] - ROUNDS[i], 2 * span)
        weights[i] += half_interval
        weights[i + 1] += half_interval
    assert sum(weights) == 1
    deficits = {
        branch: sum(weight * (accuracies["clean"][step] - accuracies[branch][step])
                    for step, weight in zip(ROUNDS, weights))
        for branch in BRANCHES if branch != "clean"
    }
    contributions = [weight * (accuracies["rollback"][step] - accuracies["continue"][step])
                     for step, weight in zip(ROUNDS, weights)]
    advantage = sum(contributions)
    assert advantage == deficits["continue"] - deficits["rollback"]
    endpoint = accuracies["rollback"][30] - accuracies["continue"][30]
    contrasts = {r["contrast"]: r for r in read_csv(SOURCES[1])}
    close(endpoint, contrasts["rollback_minus_continue_endpoint"]["difference_pp"])
    for branch, deficit in deficits.items():
        close(deficit, contrasts[branch + "_time_averaged_deficit_below_clean"]["difference_pp"])
    close(-advantage, contrasts["rollback_minus_continue_time_averaged_deficit"]["difference_pp"])

    cost_rows = read_csv(SOURCES[2])
    assert len(cost_rows) == 12
    assert {(int(r["seed"]), r["branch"]) for r in cost_rows} == {
        (seed, branch) for seed in SEEDS for branch in BRANCHES
    }
    assert all(Decimal(r["rollout_rounds"]) == 30 for r in cost_rows)
    cost_fields = [k for k in cost_rows[0] if k not in ("seed", "branch")]
    costs = {
        branch: {key: float(sum(Decimal(r[key]) for r in cost_rows if r["branch"] == branch))
                 for key in cost_fields}
        for branch in BRANCHES
    }
    original_rows = read_csv(SOURCES[3])
    original_means = {
        branch: mean_accuracy_pp([r for r in original_rows if r["branch"] == branch
                                 and r["task"] == "decimal_addition"])
        for branch in ("continue", "rollback")
    }
    original_difference = original_means["rollback"] - original_means["continue"]
    original_primary = json.loads(SOURCES[4].read_text())["primary"]
    close(original_difference, original_primary["mean_difference_pp"])
    for branch, key in (("rollback", "left_mean_rate"), ("continue", "right_mean_rate")):
        close(original_means[branch], 100 * original_primary[key])

    report = {
        "status": "passed",
        "analysis_type": "posthoc_descriptive_reporting_audit",
        "scope": "Arithmetic recomputation from existing count and cost tables, not an independent raw-response rescore. No new training, model inference, resampling or training-seed inference.",
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES},
        "checks": {"late_count_rows": len(rows), "late_count_rate_pairs": 4 * len(rows),
                   "late_unique_cells": len(set(keys)), "late_cost_rows": len(cost_rows),
                   "published_late_point_estimates_checked": 5, "original_point_estimate_checked": True},
        "original": {
            "endpoint_accuracy_percent": {k: float(v) for k, v in original_means.items()},
            "rollback_minus_continue_pp": float(original_difference),
            "existing_conditional_bootstrap_95_interval_pp": original_primary["percentile_95ci_pp"],
            "interval_note": "Copied from frozen primary analysis, not recomputed here. Conditional on three fixed policy pairs; original comparison was inconclusive, not evidence of equivalence.",
        },
        "late": {
            "fixed_training_histories": list(SEEDS), "distinct_questions_per_check": 2048,
            "addition_accuracy_percent": {b: {str(t): float(v) for t, v in ts.items()} for b, ts in accuracies.items()},
            "rollback_minus_continue_endpoint_pp": float(endpoint),
            "mean_signed_clean_minus_branch_deficit_pp": {b: float(v) for b, v in deficits.items()},
            "rollback_average_signed_deficit_advantage_pp": float(advantage),
            "trapezoid_decomposition": [
                {"followup_round": step, "weight_fraction": str(weight),
                 "weighted_rollback_minus_continue_accuracy_pp": float(value)}
                for step, weight, value in zip(ROUNDS, weights, contributions)
            ],
            "round_zero_contribution_percent_of_average_advantage": float(100 * contributions[0] / advantage),
            "decomposition_note": "Post-hoc arithmetic attribution to scheduled measurements, not causal attribution or faster-learning evidence. Round zero is after restoration; all four terms can have either sign.",
            "cost_totals_across_three_histories": costs,
            "cost_note": "Each strategy has 30 future rollout rounds per history. Training elapsed includes generation and update; do not add those again. Evaluation is separate. Costs exclude restoration, model loading, export, auditing and prior training. Equal rollout counts do not establish equal compute.",
            "inference_scope": "Exploratory retrospective follow-up on the same three selected histories. Repeated history-question observations are not 6,144 independent question units; these summaries establish no training-population or causal budget claim.",
        },
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"PASS: {len(rows)} count rows, {len(rows) * 4} rate checks; wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
