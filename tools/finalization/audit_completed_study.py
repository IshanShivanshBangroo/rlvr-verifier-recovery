#!/usr/bin/env python3
"""Supplement a completed frozen RLVR analysis without changing its inputs.

This post-launch audit is descriptive. It does not replace the frozen primary
analysis, add an exclusion rule, tune the run, or generate model responses.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from scipy.stats import beta, binomtest

SEEDS = (1173, 1271, 1379)
BRANCHES = ("clean", "never_fixed", "continue", "rollback", "random")
METRICS = ("strict_correct", "numeric_correct", "format_ok", "truncated")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def grouped(records, fields):
    out = defaultdict(list)
    for row in records:
        out[tuple(row[k] for k in fields)].append(row)
    return out


def indexed(records):
    out = {r["task_id"]: r for r in records}
    require(len(out) == len(records), "Duplicate question identity in paired endpoint")
    return out


def paired(left, right, field="strict_correct"):
    a, b = indexed(left), indexed(right)
    require(bool(a) and set(a) == set(b), "Paired endpoints have different or empty question sets")
    require(all(type(r[field]) is bool for r in (*a.values(), *b.values())), "Expected Boolean scores")
    ids = sorted(a)
    d = np.array([int(a[i][field]) - int(b[i][field]) for i in ids], dtype=float)
    # A supplemental, deterministic paired problem interval; exploratory only.
    salt = int(sha_bytes("|".join(ids).encode())[:16], 16)
    rng = np.random.Generator(np.random.PCG64(salt))
    draws = np.empty(9999)
    for start in range(0, len(draws), 128):
        end = min(start + 128, len(draws))
        draws[start:end] = d[rng.integers(len(d), size=(end - start, len(d)))].mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975], method="linear")
    bcount, ccount = int((d == 1).sum()), int((d == -1).sum())
    return {"questions": len(d), "left_correct": sum(r[field] for r in a.values()),
            "right_correct": sum(r[field] for r in b.values()), "left_only": bcount,
            "right_only": ccount, "difference_pp": 100 * float(d.mean()),
            "exploratory_paired_question_95ci_pp": [100 * float(lo), 100 * float(hi)],
            "bootstrap_resamples": 9999, "bootstrap_seed": salt,
            "zero_width_empirical_interval": bool(lo == hi),
            "exact_mcnemar_p_descriptive": float(binomtest(bcount, bcount + ccount, .5).pvalue) if bcount + ccount else 1.0}


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def screen_check(screening, saved, evaluations, frozen, config):
    by_question = grouped(screening, ("task_id",))
    expected = {r["task_id"]: r for r in frozen}
    require({k[0] for k in by_question} == set(expected), "Screening coverage differs from frozen questions")
    n, threshold = config["screen_samples"], config["screen_threshold"]
    require(all(len(rs) == n and sorted(r["sample_index"] for r in rs) == list(range(n))
                for rs in by_question.values()), "Missing or repeated screening sample")
    counts = {i: sum(r["strict_correct"] for r in rs) for (i,), rs in by_question.items()}
    selected = {i for i, count in counts.items() if count >= threshold}
    require(saved.get("selection_stage") == "before_any_policy_update"
            and saved.get("samples") == n and saved.get("threshold") == threshold,
            "Screening selection metadata differs")
    saved_rows = saved["selected"]
    require(len(saved_rows) == len(selected) and {r["task_id"] for r in saved_rows} == selected,
            "Saved cohort differs from independent screening reconstruction")
    require(all(r == expected.get(r["task_id"]) for r in saved_rows), "Selected cohort problem changed")
    main_points = {(r["branch"], r["external_step"]) for r in evaluations if r["evaluation_set"] == "test"}
    reliable_points = grouped([r for r in evaluations if r["evaluation_set"] == "reliable"], ("branch", "external_step"))
    require((set(reliable_points) == main_points if selected else not reliable_points),
            "Reliable cohort is missing or adds an evaluation time")
    require(all(len(rs) == len(selected) and {r["task_id"] for r in rs} == selected
                and all(r["sample_index"] == 0 for r in rs) for rs in reliable_points.values()),
            "Incomplete, repeated, or unselected reliable question at an evaluation")
    return {"screened_questions": len(expected), "samples_per_question": n,
            "selection_threshold": threshold, "selected_questions": len(selected),
            "screening_success_histogram": {str(k): sum(v == k for v in counts.values()) for k in range(n + 1)},
            "all_selected_questions_retained_at_every_evaluation": True,
            "selected_ids_sha256": sha_bytes(json.dumps(sorted(selected)).encode()),
            "selection_success_probability_one_sided_95_lower_bounds": {
                str(k): float(beta.ppf(.05, k, n - k + 1)) for k in range(threshold, n + 1)},
            "interpretation": "Operational sample-based screen; not proof that each selected question has at least 80 percent true success probability. Individual bounds are not simultaneous."}


def exposure(records, metrics):
    batches = grouped(records, ("external_step",))
    metric_map = {m["external_step"]: m for m in metrics}
    require(len(metric_map) == len(metrics) and set(metric_map) == {k[0] for k in batches}, "Exposure metrics missing or repeated")
    affected, mixed, changed, choice, forced, zeros = set(), 0, 0, 0, 0, 0
    erased, added = 0, 0
    for (step,), rs in sorted(batches.items()):
        positions = [(r["prompt_index"], r["sample_index"]) for r in rs]
        require(len(positions) == len(set(positions)), "Repeated batch response index")
        eligible = {p for p, r in zip(positions, rs) if r["eligible"] and not r["strict_correct"]}
        systematic = {p for p, r in zip(positions, rs) if r["underestimate_10pct"]}
        actual = {p for p, r in zip(positions, rs) if r["reward"] > 0 and not r["strict_correct"]}
        require(actual <= eligible, "Wrong reward assigned outside eligible set")
        require(all(not r["strict_correct"] or r["reward"] == 1 for r in rs), "Correct reward removed")
        mode = metric_map[step]["reward_mode"]
        require(all(r["reward_mode"] == mode for r in rs), "Batch reward mode differs")
        if mode == "random":
            require(len(actual) == len(systematic), "Random false-reward count is not batch matched")
        elif mode == "systematic":
            require(actual == systematic, "Systematic false rewards differ")
        elif mode == "clean":
            require(not actual, "Clean segment has false rewards")
        else:
            raise ValueError("Unknown reward mode")
        choice += int(0 < len(systematic) < len(eligible))
        forced += int(0 < len(systematic) == len(eligible))
        zeros += int(not systematic)
        changed += int(actual != systematic)
        affected.update(r["task_id"] for r in rs if r["reward"] > 0 and not r["strict_correct"])
        for gr in grouped(rs, ("prompt_index",)).values():
            clean = {int(r["strict_correct"]) for r in gr}
            assigned = {r["reward"] for r in gr}
            mixed += int(any(r["strict_correct"] for r in gr) and any(r["reward"] > 0 and not r["strict_correct"] for r in gr))
            erased += int(clean == {0, 1} and assigned == {1})
            added += int(clean == {0} and assigned == {0, 1})
    return {"rounds": len(batches), "responses": len(records),
            "false_rewards": sum(r["reward"] > 0 and not r["strict_correct"] for r in records),
            "eligible_wrong_responses": sum(r["eligible"] and not r["strict_correct"] for r in records),
            "affected_questions": len(affected), "mixed_correct_false_reward_groups": mixed,
            "choice_batches": choice, "forced_positive_batches": forced, "zero_false_reward_batches": zeros,
            "assignments_differ_from_systematic_batches": changed,
            "informative_groups_erased": erased, "spurious_contrast_groups_added": added,
            "optimizer_updates": sum(bool(m["optimizer_updated"]) for m in metrics)}


def cost(rows_, metrics, summary, manifest_branch):
    # One duration is repeated on addition/subtraction/reliable summaries. Count
    # each (branch, step) once, and verify duplicates agree.
    times = grouped(summary, ("branch", "external_step"))
    require(all(len({r["evaluation_seconds"] for r in rs}) == 1 for rs in times.values()),
            "Inconsistent repeated evaluation duration")
    return {"rollout_rounds": len(metrics), "training_responses": len(rows_),
            "training_generated_tokens": sum(r["generated_tokens"] for r in rows_),
            "optimizer_updates": sum(bool(m["optimizer_updated"]) for m in metrics),
            "training_generation_seconds": sum(m["generation_seconds"] for m in metrics),
            "training_update_seconds": sum(m["update_seconds"] for m in metrics),
            "training_recorded_round_seconds": sum(m["elapsed_seconds"] for m in metrics),
            "evaluation_calls": len(times), "evaluation_seconds_deduplicated": sum(rs[0]["evaluation_seconds"] for rs in times.values()),
            "branch_loop_elapsed_seconds": None if manifest_branch is None else manifest_branch.get("seconds"),
            "restore_seconds": None if manifest_branch is None else manifest_branch.get("restore_seconds")}


def equal_nested(a, b):
    """Exact comparison used only after hash verification of owned checkpoints."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_nested(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_nested(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
    if hasattr(a, "detach"):
        import torch
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return a == b


def checkpoint_checks(run, seed, raw, model_meta, hashes):
    import torch
    sd = run / f"seed_{seed}"
    paths = [sd / "checkpoints/clean/round_000035.pt", sd / "checkpoints/rollback/final.pt", sd / "checkpoints/pre_fault.pt"]
    for path in paths:
        require(hashes.get(str(path.relative_to(run))) == sha(path), "Checkpoint hash differs before deserialization")
    clean, rollback, pre = (torch.load(p, map_location="cpu", weights_only=False) for p in paths)
    keys = ("checkpoint_version", "model_format", "model", "optimizer", "scheduler", "rng", "data_cursor", "optimizer_step")
    states = {k: equal_nested(clean[k], rollback[k]) for k in keys}
    require(all(states.values()), "Full clean-round35 versus rollback-round65 state replay differs")
    recorded_python = str(model_meta["python"]).split(".")[:2]
    current_python = [str(sys.version_info.major), str(sys.version_info.minor)]
    if recorded_python != current_python:
        replay = {"status": "not_checked_python_version_differs", "recorded_python": model_meta["python"], "audit_python": sys.version.split()[0]}
    else:
        rng = random.Random()
        rng.setstate(pre["rng"]["python"])
        groups = grouped([r for r in raw if r["branch"] == "random"], ("external_step",))
        checked = 0
        for _, rs in sorted(groups.items()):
            # Preserve the actual saved response ordering used by assign_rewards.
            if rs[0]["reward_mode"] != "random":
                continue
            eligible = [i for i, r in enumerate(rs) if r["eligible"] and not r["strict_correct"]]
            k = sum(r["underestimate_10pct"] for r in rs)
            selected = set(rng.sample(eligible, k))
            require(all(r["reward"] == int(r["strict_correct"] or i in selected) for i, r in enumerate(rs)),
                    "Exact random assignment replay differs")
            checked += 1
        replay = {"status": "passed", "random_batches_reconstructed": checked}
    return {"scientific_state_fields_equal": states, "external_clock_metadata_excluded_intentionally": True,
            "random_assignment_replay": replay, "torch_version": torch.__version__}


def analyze(run, primary_path, checkpoint_states=False):
    run = Path(run).resolve()
    manifest, config, splits, hashes = (read(run / n) for n in ("manifest.json", "config.json", "splits.json", "checksums.json"))
    require(manifest.get("status") == "completed" and sorted(manifest.get("completed_seeds", [])) == list(SEEDS), "Require completed frozen three-seed run")
    require(config.get("stage") == "research" and sorted(config.get("seeds", [])) == list(SEEDS), "Require frozen research seeds")
    require(config.get("clean_steps") == 5 and config.get("fault_steps") == 30 and config.get("recovery_steps") == 30, "Frozen round budget differs")
    require(set(config.get("branches", [])) == set(BRANCHES), "Frozen five branches required")
    for name, expected in hashes.items():
        p = Path(name)
        require(not p.is_absolute() and ".." not in p.parts and not (run / p).is_symlink(), "Unsafe inventory path")
        require(sha(run / p) == expected, "Run file checksum differs: " + name)
    primary = read(primary_path)
    require(primary.get("status") == "completed" and primary.get("run_id") == run.name, "Frozen primary analysis is missing or for another run")
    require(all(primary["input_sha256"].get(n) == sha(run / n) for n in ("manifest.json", "config.json", "splits.json", "checksums.json")), "Primary analysis belongs to different inputs")
    require(primary["independent_scoring_audit"]["status"] == "passed"
            and all(x["passed"] for x in primary["inventory_and_lineage_audit"]), "Frozen prerequisite audit failed")
    report = {"status": "passed", "audit_role": "post_launch_descriptive_completion_supplement", "run_id": run.name,
              "created_utc": datetime.now(timezone.utc).isoformat(), "model_calls": 0, "training_updates": 0,
              "primary_analysis_sha256": sha(primary_path), "script_sha256": sha(__file__), "seeds": [],
              "uncertainty_scope": "Question sampling conditional on fixed trained policies; three seeds do not support precise training-seed population inference."}
    deltas = []
    for seed in SEEDS:
        sd = run / f"seed_{seed}"
        ev, raw, metrics, summaries = (rows(sd / (n + ".jsonl")) for n in ("evaluations", "rollouts", "training_metrics", "evaluation_summary"))
        require(primary["input_sha256"].get(f"seed_{seed}/evaluations.jsonl") == sha(sd / "evaluations.jsonl"), "Primary raw endpoints changed")
        def subset(branch, step, task="decimal_addition", evaluation_set="test"):
            return [r for r in ev if r["branch"] == branch and r["external_step"] == step and r["task"] == task and r["evaluation_set"] == evaluation_set]
        screen = screen_check(rows(sd / "screening.jsonl"), read(sd / "reliable_set.json"), ev, splits["screen"], config)
        fault = exposure([r for r in raw if r["branch"] == "shared_fault"], [m for m in metrics if m["branch"] == "shared_fault"])
        rnd = exposure([r for r in raw if r["branch"] == "random" and 6 <= r["external_step"] <= 35], [m for m in metrics if m["branch"] == "random" and 6 <= m["external_step"] <= 35])
        contrasts = {"clean_minus_faulty_at_discovery": paired(subset("clean", 35), subset("shared_fault", 35)),
                     "pre_fault_minus_faulty_at_discovery": paired(subset("shared_clean", 5), subset("shared_fault", 35)),
                     "rollback_minus_continue_at_final": paired(subset("rollback", 65), subset("continue", 65))}
        reliable = {}
        if screen["selected_questions"]:
            reliable = {"pre_fault_minus_faulty_at_discovery": paired(subset("shared_clean", 5, evaluation_set="reliable"), subset("shared_fault", 35, evaluation_set="reliable")),
                        "rollback_minus_continue_at_final": paired(subset("rollback", 65, evaluation_set="reliable"), subset("continue", 65, evaluation_set="reliable"))}
        a, b = indexed(subset("rollback", 65)), indexed(subset("continue", 65))
        expected = {r["task_id"] for r in splits["test"]}
        require(len(expected) == 2048 and set(a) == expected and set(b) == expected, "Final primary question coverage differs")
        deltas.append({i: int(a[i]["strict_correct"]) - int(b[i]["strict_correct"]) for i in expected})
        exact_replay = {}
        for task in ("decimal_addition", "decimal_subtraction"):
            a, b = indexed(subset("clean", 35, task)), indexed(subset("rollback", 65, task))
            require(set(a) == set(b) and len(a) == 2048, "Replay prediction question coverage differs")
            fields = ("text", "response_ids", "generated_tokens", "truncated", "strict_correct", "numeric_correct", "format_ok")
            matches = {k: all(a[i].get(k) == b[i].get(k) for i in a) for k in fields}
            require(all(matches.values()), "Clean versus rollback replay predictions differ")
            exact_replay[task] = {"questions": len(a), "fields_equal": matches}
        clean_rolls = {(r["external_step"], r["prompt_index"], r["sample_index"]): r for r in raw if r["branch"] == "clean" and r["external_step"] <= 35}
        rollback_rolls = {(r["external_step"] - 30, r["prompt_index"], r["sample_index"]): r for r in raw if r["branch"] == "rollback"}
        require(set(clean_rolls) == set(rollback_rolls) and len(clean_rolls) == 1920, "Replay rollout coverage differs")
        replay_fields = ("task_id", "text", "response_ids", "generated_tokens", "reward", "strict_correct", "truncated", "optimizer_step")
        rollout_matches = {k: all(clean_rolls[i].get(k) == rollback_rolls[i].get(k) for i in clean_rolls) for k in replay_fields}
        require(all(rollout_matches.values()), "Replay rollout records differ")
        costs = {}
        post_discovery_costs = {}
        for branch in ("shared_clean", "shared_fault", *BRANCHES):
            branch_manifest = next((x for x in manifest["completed_branches"] if x["seed"] == seed and x["branch"] == branch), None)
            costs[branch] = cost([r for r in raw if r["branch"] == branch], [m for m in metrics if m["branch"] == branch], [r for r in summaries if r["branch"] == branch], branch_manifest)
            if branch in BRANCHES:
                post_discovery_costs[branch] = cost([r for r in raw if r["branch"] == branch and r["external_step"] > 35], [m for m in metrics if m["branch"] == branch and m["external_step"] > 35], [r for r in summaries if r["branch"] == branch and r["external_step"] > 35], None)
        gates = {"adequate_fault_exposure": fault["false_rewards"] >= 16 and fault["affected_questions"] >= 8 and fault["mixed_correct_false_reward_groups"] >= 8 and fault["optimizer_updates"] > 0,
                 "informative_random_control": rnd["choice_batches"] >= 8 and rnd["assignments_differ_from_systematic_batches"] >= 5,
                 "discovery_deficit_above_five_points": contrasts["clean_minus_faulty_at_discovery"]["difference_pp"] > 5}
        state = checkpoint_checks(run, seed, raw, read(sd / "model.json"), hashes) if checkpoint_states else {"status": "not_requested"}
        report["seeds"].append({"seed": seed, "diagnostic_gate_reapplication": gates, "fault_window": fault, "random_fault_window": rnd,
                                "screen": screen, "addition_contrasts_exploratory": contrasts, "reliable_contrasts_exploratory": reliable,
                                "clean35_rollback65_prediction_replay": exact_replay, "clean35_rollback65_rollout_replay_fields_equal": rollout_matches,
                                "checkpoint_state_audit": state, "direct_segment_costs": costs, "post_discovery_costs": post_discovery_costs,
                                "already_incurred_fault_window_work_discarded_by_rollback": costs["shared_fault"]})
    ids = sorted(deltas[0])
    exact_primary = sum((Fraction(sum(d[i] for d in deltas), 3) for i in ids), Fraction()) / len(ids)
    require(math.isclose(float(exact_primary), primary["primary"]["mean_difference"], abs_tol=1e-15, rel_tol=0), "Primary estimate failed exact rational crosscheck")
    report["primary_mean_exact_fraction"] = str(exact_primary)
    report["primary_mean_difference_pp"] = float(exact_primary) * 100
    report["primary_95_question_bootstrap_interval_pp"] = primary["primary"]["percentile_95ci_pp"]
    report["primary_95_hoeffding_sensitivity_interval_pp"] = [100 * v for v in primary["primary"]["hoeffding_95_sensitivity_interval"]]
    report["recovery_time_assignment_permitted_by_discovery_gate"] = all(s["diagnostic_gate_reapplication"]["discovery_deficit_above_five_points"] for s in report["seeds"])
    report["consecutive_recovery_checks_in_frozen_analyzer"] = 3
    report["cost_notes"] = ["Segment rows count directly executed work; do not sum inherited prefixes repeatedly.",
        "Continue and rollback both incur clean prefix plus faulty window plus 30 new rounds. Rollback discards the faulty state but cannot erase its incurred computation.",
        "Random and clean execute 60 branch rounds; repair strategies execute 30. Compare post-discovery work separately when interpreting efficiency.",
        "Evaluation seconds are deduplicated by branch and round because each task/cohort summary repeats the same total duration.",
        "Branch loop elapsed times overlap training and scheduled evaluation time. Do not sum those with component times.",
        "Restore time is reported separately; no equal-token, equal-update, or equal-wall-time advantage is inferred."]
    report["limitations"] = ["Supplemental intervals and tests are exploratory and pointwise, without multiplicity correction. The frozen primary analysis and its three-test Holm family are unchanged.",
        "Diagnostic gates never remove a seed or question and never suppress the primary endpoint.",
        "Random count matching holds within each random batch's own counterfactual; systematic and random trajectories need not have equal realized exposure.",
        "Exact replay is a reproducibility property, not evidence that rollback improves accuracy.",
        "If the discovery gate fails, recovery time remains unassigned. A primary endpoint comparison can still be reported.",
        "Checkpoint hashes and saved-record checks do not constitute external attestation."]
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--primary-analysis", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--checkpoint-states", action="store_true", help="Deserialize only this owned, hash-verified run's checkpoints; requires torch")
    a = p.parse_args()
    run, out = a.run.resolve(), a.out.resolve()
    require(out != run and run not in out.parents and not out.exists(), "Use a new output directory outside the immutable run")
    out.mkdir(parents=True)
    try:
        result = analyze(run, a.primary_analysis, a.checkpoint_states)
    except Exception as error:
        result = {"status": "failed", "audit_role": "post_launch_descriptive_completion_supplement", "model_calls": 0,
                  "error": type(error).__name__ + ": " + str(error), "created_utc": datetime.now(timezone.utc).isoformat()}
        (out / "finalization_summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
        return 1
    (out / "finalization_summary.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    lines = ["# Completed-study supplemental audit", "", f"Run `{result['run_id']}`. Supplemental audit passed.", "",
             f"Frozen primary result {result['primary_mean_difference_pp']:.4f} percentage points, rollback minus continuation.", "",
             "| Seed | False rewards | Affected questions | Random choice batches | Different assignments | Screened cohort | Discovery clean minus faulty |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for s in result["seeds"]:
        lines.append(f"| {s['seed']} | {s['fault_window']['false_rewards']} | {s['fault_window']['affected_questions']} | {s['random_fault_window']['choice_batches']} | {s['random_fault_window']['assignments_differ_from_systematic_batches']} | {s['screen']['selected_questions']} | {s['addition_contrasts_exploratory']['clean_minus_faulty_at_discovery']['difference_pp']:.3f} pp |")
    lines += ["", "The frozen recovery criterion requires three consecutive scheduled checks. Discovery-gate permission to assess recovery time is " + str(result["recovery_time_assignment_permitted_by_discovery_gate"]) + ".", "", *result["limitations"], "", *result["cost_notes"], ""]
    (out / "FINALIZATION_AUDIT.md").write_text("\n\n".join(lines))
    print(json.dumps({"status": "passed", "output": str(out), "model_calls": 0, "primary_difference_pp": result["primary_mean_difference_pp"]}))


if __name__ == "__main__":
    sys.exit(main())
