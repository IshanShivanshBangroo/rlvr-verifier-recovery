#!/usr/bin/env python3
"""Audit saved training runs and calculate paired held-out accuracy differences.

All estimates use saved model responses. No outputs or missing evaluations are
generated here. Prompt bootstrap intervals describe problem-sample uncertainty
within a training seed, not variation across independent training seeds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rlvr_recovery.evaluator import score
from rlvr_recovery.experiment import branch_schedule

ANALYSIS_SEED = 20261129
RESAMPLES = 2000
CONTRAST_EXAMPLE_FIELDS = [
    "example_id", "kind", "seed", "branch", "phase", "external_step", "prompt_index",
    "task_id", "prompt", "gold", "sample_index", "text", "clean_reward", "assigned_reward",
    "clean_group_advantage", "assigned_group_advantage", "round_optimizer_updated",
]
BRANCH_NAMES = {
    "clean": "Clean throughout", "continue": "Repair and continue",
    "rollback": "Full-state rollback", "never_fixed": "Never fixed",
    "random": "Matched random errors", "shared_fault": "Shared faulty prefix",
    "shared_clean": "Shared clean prefix", "initial": "Initial model",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{number} is not a record")
            rows.append(row)
    return rows


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def close(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-10)


def eval_key(row):
    return (row["seed"], row["branch"], row["external_step"], row["evaluation_set"], row["task"])


def summarize_evaluations(rows, stage):
    grouped = defaultdict(list)
    for row in rows:
        grouped[eval_key(row)].append(row)
    summaries = []
    problem_scores = {}
    for key, group in sorted(grouped.items()):
        seed, branch, step, evaluation_set, task = key
        by_problem = defaultdict(list)
        for row in group:
            by_problem[row["task_id"]].append(row)
        problem_scores[key] = {pid: float(np.mean([r["strict_correct"] for r in rs])) for pid, rs in by_problem.items()}
        summaries.append({
            "stage": stage, "seed": seed, "branch": branch,
            "external_step": step, "evaluation_set": evaluation_set, "task": task,
            "problems": len(by_problem), "responses": len(group),
            "strict_correct_count": sum(r["strict_correct"] for r in group),
            "strict_accuracy": float(np.mean([r["strict_correct"] for r in group])),
            "numeric_accuracy": float(np.mean([r["numeric_correct"] for r in group])),
            "format_compliance": float(np.mean([r["format_ok"] for r in group])),
            "truncation_rate": float(np.mean([r["truncated"] for r in group])),
        })
    return summaries, problem_scores


def paired_bootstrap(left, right, label, resamples=RESAMPLES):
    """Resample whole paired problems within one seed, never individual tokens."""
    ids = sorted(left)
    if set(ids) != set(right) or not ids:
        raise ValueError("Paired estimates require the same nonempty problem set")
    differences = np.asarray([left[i] - right[i] for i in ids], dtype=float)
    salt = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")
    rng = np.random.default_rng(ANALYSIS_SEED ^ salt)
    draws = np.empty(resamples)
    # Bounded temporary memory even for larger final evaluation sets.
    for start in range(0, resamples, 100):
        count = min(100, resamples - start)
        indices = rng.integers(0, len(ids), size=(count, len(ids)))
        draws[start:start + count] = differences[indices].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(differences.mean()), float(low), float(high), len(ids)


def assignment_opportunity(key, records, metric, stage):
    eligible_wrong = [r for r in records if r["eligible"] and not r["strict_correct"]]
    systematic = {(r["prompt_index"], r["sample_index"]) for r in records if r["underestimate_10pct"]}
    assigned = {(r["prompt_index"], r["sample_index"]) for r in records if r["reward"] > 0 and not r["strict_correct"]}
    mode = metric.get("reward_mode", records[0]["reward_mode"])
    e, k = len(eligible_wrong), len(systematic)
    positions = lambda values: ";".join(f"p{p}:s{s}" for p, s in sorted(values))
    return {
        "stage": stage, "seed": key[0], "branch": key[1],
        "phase": metric.get("phase", records[0]["phase"]), "external_step": key[2], "reward_mode": mode,
        "eligible_wrong_count": e, "systematic_false_reward_count": k,
        "placement_choice_exists": 0 < k < e, "actual_false_reward_count": len(assigned),
        "actual_false_reward_positions": positions(assigned),
        "systematic_false_reward_positions": positions(systematic),
        "random_assignment_differs_from_systematic": assigned != systematic if mode == "random" else None,
        "random_assignment_difference_count": len(assigned ^ systematic) if mode == "random" else None,
        "random_assignment_forced": not (0 < k < e) if mode == "random" else None,
    }


def summarize_exposure(rollout_groups, metrics, stage):
    """Count each executed rollout once; inherited shared prefixes stay separate."""
    metric_map = {(m["seed"], m["branch"], m["external_step"]): m for m in metrics}
    segments = defaultdict(list)
    for key, rows in rollout_groups.items():
        metric = metric_map.get(key, {})
        phase = metric.get("phase", rows[0].get("phase", "unknown"))
        segments[(key[0], key[1], phase)].append((key, rows, metric))
    result = []
    for (seed, branch, phase), rounds in sorted(segments.items()):
        records = [row for _, rows, _ in rounds for row in rows]
        actual_fp = [r for r in records if r["reward"] > 0 and not r["strict_correct"]]
        counterfactual = sum(r["underestimate_10pct"] for r in records)
        affected_ids = sorted({r["task_id"] for r in actual_fp})
        grouped = defaultdict(list)
        for key, rows, _ in rounds:
            for row in rows:
                grouped[(key, row["prompt_index"])].append(row)
        false_groups = sum(any(r["reward"] > 0 and not r["strict_correct"] for r in rs) for rs in grouped.values())
        mixed_groups = sum(any(r["strict_correct"] for r in rs) and
                           any(r["reward"] > 0 and not r["strict_correct"] for r in rs) for rs in grouped.values())
        contrast = {
            "clean_informative_groups": 0, "informative_groups_erased": 0,
            "spurious_contrast_groups_added": 0, "unchanged_mixed_groups": 0,
            "modified_mixed_groups_retained": 0, "wrong_only_groups_all_rewarded": 0,
        }
        for rs in grouped.values():
            clean = [int(r["strict_correct"]) for r in rs]
            assigned = [r["reward"] for r in rs]
            clean_mixed = set(clean) == {0, 1}
            assigned_mixed = set(assigned) == {0, 1}
            contrast["clean_informative_groups"] += int(clean_mixed)
            contrast["informative_groups_erased"] += int(clean_mixed and set(assigned) == {1})
            contrast["spurious_contrast_groups_added"] += int(set(clean) == {0} and assigned_mixed)
            contrast["unchanged_mixed_groups"] += int(clean_mixed and assigned == clean)
            contrast["modified_mixed_groups_retained"] += int(clean_mixed and assigned_mixed and assigned != clean)
            contrast["wrong_only_groups_all_rewarded"] += int(set(clean) == {0} and set(assigned) == {1})
        opportunities = [assignment_opportunity(key, rows, metric, stage) for key, rows, metric in rounds]
        random_rounds = [o for o in opportunities if o["reward_mode"] == "random"]
        placement = {
            "eligible_wrong_responses": sum(o["eligible_wrong_count"] for o in opportunities),
            "counterfactual_placement_choice_rounds": sum(o["placement_choice_exists"] for o in opportunities),
            "random_mode_rounds": len(random_rounds),
            "random_mode_eligible_wrong_responses": sum(o["eligible_wrong_count"] for o in random_rounds),
            "random_mode_systematic_false_rewards": sum(o["systematic_false_reward_count"] for o in random_rounds),
            "random_mode_choice_rounds": sum(o["placement_choice_exists"] for o in random_rounds),
            "random_mode_zero_false_reward_rounds": sum(o["systematic_false_reward_count"] == 0 for o in random_rounds),
            "random_mode_forced_positive_rounds": sum(0 < o["systematic_false_reward_count"] == o["eligible_wrong_count"] for o in random_rounds),
            "random_mode_assignments_differ_rounds": sum(o["random_assignment_differs_from_systematic"] for o in random_rounds),
            "random_mode_choice_assignments_coincide_rounds": sum(o["placement_choice_exists"] and not o["random_assignment_differs_from_systematic"] for o in random_rounds),
        }
        def seconds(field):
            return sum(m[field] for _, _, m in rounds) if all(field in m for _, _, m in rounds) else None
        result.append({
            "stage": stage, "seed": seed, "branch": branch, "phase": phase,
            "reward_modes": ";".join(sorted({r["reward_mode"] for r in records})),
            "first_external_step": min(k[2] for k, _, _ in rounds),
            "last_external_step": max(k[2] for k, _, _ in rounds),
            "rollout_rounds": len(rounds), "responses": len(records),
            "strict_correct_responses": sum(r["strict_correct"] for r in records),
            "actual_false_rewards": len(actual_fp),
            "counterfactual_systematic_false_rewards": counterfactual,
            "actual_false_reward_rate": len(actual_fp) / len(records),
            "counterfactual_false_reward_rate": counterfactual / len(records),
            "distinct_affected_tasks": len(affected_ids), "affected_task_ids": ";".join(affected_ids),
            "false_reward_prompt_groups": false_groups,
            "mixed_correct_false_reward_groups": mixed_groups,
            "nonconstant_reward_groups": sum(len({r["reward"] for r in rs}) > 1 for rs in grouped.values()),
            **contrast,
            **placement,
            "optimizer_updates": sum(bool(m.get("optimizer_updated")) for _, _, m in rounds),
            "generated_tokens": sum(r["generated_tokens"] for r in records),
            "generation_seconds": seconds("generation_seconds"),
            "update_seconds": seconds("update_seconds"),
            "recorded_round_seconds": seconds("elapsed_seconds"),
        })
    return result


def contrast_examples(rollout_groups, metrics, branches, per_kind=3):
    """Select deterministic inspection examples from saved, re-scored responses."""
    import torch
    from rlvr_recovery.training import standardized_advantages
    metric_map = {(m["seed"], m["branch"], m["external_step"]): m for m in metrics}
    branch_order = {b:i for i, b in enumerate(["shared_clean", "shared_fault", *branches])}
    counts = defaultdict(int)
    examples = []
    keys = sorted(rollout_groups, key=lambda k:(k[0], branch_order.get(k[1], len(branch_order)), k[2]))
    for key in keys:
        grouped = defaultdict(list)
        for row in rollout_groups[key]:
            grouped[row["prompt_index"]].append(row)
        metric = metric_map.get(key, {})
        for prompt_index, records in sorted(grouped.items()):
            records = sorted(records, key=lambda r:r["sample_index"])
            clean = [int(r["strict_correct"]) for r in records]
            assigned = [r["reward"] for r in records]
            kind = ("informative_group_erased" if set(clean) == {0, 1} and set(assigned) == {1} else
                    "spurious_contrast_group_added" if set(clean) == {0} and set(assigned) == {0, 1} else None)
            if kind is None or counts[kind] >= per_kind:
                continue
            counts[kind] += 1
            example_id = f"{kind}-{counts[kind]:03d}"
            clean_adv = standardized_advantages(torch.tensor([clean], dtype=torch.float32))[0].tolist()
            assigned_adv = standardized_advantages(torch.tensor([assigned], dtype=torch.float32))[0].tolist()
            common = {"example_id": example_id, "kind": kind, "seed": key[0], "branch": key[1],
                      "phase": records[0]["phase"], "external_step": key[2], "prompt_index": prompt_index,
                      "task_id": records[0]["task_id"], "prompt": records[0]["prompt"], "gold": records[0]["gold"]}
            rows = [{**common, "sample_index": row["sample_index"], "text": row["text"],
                     "clean_reward": clean[i], "assigned_reward": assigned[i],
                     "clean_group_advantage": clean_adv[i], "assigned_group_advantage": assigned_adv[i],
                     "round_optimizer_updated": metric.get("optimizer_updated")}
                    for i, row in enumerate(records)]
            examples.append({**common, "clean_rewards": clean, "assigned_rewards": assigned,
                             "clean_group_advantages": clean_adv, "assigned_group_advantages": assigned_adv,
                             "round_optimizer_updated": metric.get("optimizer_updated"), "responses": rows})
    return {
        "selection": "First up to three groups per kind, ordered by seed, execution branch order (shared prefixes then configured branches), external step, and prompt index",
        "branch_order": list(branch_order), "per_kind_limit": per_kind, "groups": examples,
        "advantage_epsilon": 1e-4, "advantage_standard_deviation": "sample, correction 1",
    }


def audit(run):
    manifest = json.loads((run / "manifest.json").read_text())
    config = json.loads((run / "config.json").read_text())
    checks, issues = [], []

    def check(name, ok, detail=None):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    check("config_hash", hashlib.sha256(canonical.encode()).hexdigest() == manifest.get("config_sha256"))
    check("run_completed", manifest.get("status") == "completed", manifest.get("status"))
    hashes_path = run / "checksums.json"
    hashes = json.loads(hashes_path.read_text()) if hashes_path.exists() else {}
    hash_bad = []
    for relative, expected in hashes.items():
        path = run / relative
        if not path.is_file() or sha256(path) != expected:
            hash_bad.append(relative)
    check("file_hashes", bool(hashes) and not hash_bad, {"checked": len(hashes), "mismatched_or_missing": hash_bad})
    observed_files = {str(p.relative_to(run)) for p in run.rglob("*")
                      if p.is_file() and p.name not in ("checksums.json", ".run.lock")}
    check("checksum_inventory_complete", set(hashes) == observed_files,
          {"unlisted": sorted(observed_files - set(hashes)), "missing": sorted(set(hashes) - observed_files)})
    evaluator_path = Path(__file__).resolve().parents[1] / "src/rlvr_recovery/evaluator.py"
    check("evaluator_source_matches_run", sha256(evaluator_path) == manifest.get("source_hashes", {}).get("evaluator.py"))
    splits = json.loads((run / "splits.json").read_text())
    check("split_hash", sha256(run / "splits.json") == manifest.get("split_sha256"))
    tasks = {r["task_id"]: r for rows in splits.values() for r in rows}
    check("unique_split_ids", len(tasks) == sum(len(rs) for rs in splits.values()))
    operand_keys = [tuple(sorted(r["operands_cents"])) for rows in splits.values() for r in rows]
    check("no_operand_pair_overlap", len(operand_keys) == len(set(operand_keys)))
    from decimal import Decimal
    bad_gold = []
    for task in tasks.values():
        a, b = task["operands_cents"]
        expected = Decimal(a - b if task["task"] == "decimal_subtraction" else a + b) / 100
        if Decimal(task["gold"]) != expected:
            bad_gold.append(task["task_id"])
    check("exact_task_references", not bad_gold, bad_gold)

    branches = config.get("branches", ["clean", "never_fixed", "continue", "rollback", "random"])
    seeds = config["seeds"]
    c, f, r = (config[k] for k in ("clean_steps", "fault_steps", "recovery_steps"))
    expected_metrics = {}
    for seed in seeds:
        for step in range(1, c + 1):
            expected_metrics[(seed, "shared_clean", step)] = "clean"
        if set(branches) & {"continue", "never_fixed"}:
            for step in range(c + 1, c + f + 1):
                expected_metrics[(seed, "shared_fault", step)] = "systematic"
        for branch in branches:
            for step, phase, mode in branch_schedule(branch, c, f, r):
                expected_metrics[(seed, branch, step)] = mode
    declared = [(x["seed"], x["branch"]) for x in manifest.get("completed_branches", [])]
    expected_branches = {(s, b) for s in seeds for b in branches}
    check("completed_branches", set(declared) == expected_branches and len(declared) == len(set(declared)),
          {"missing": sorted(expected_branches - set(declared)), "unexpected": sorted(set(declared) - expected_branches)})
    check("completed_seeds", sorted(manifest.get("completed_seeds", [])) == sorted(seeds))

    all_evaluations, all_metrics = [], []
    score_errors, task_errors, duplicates = [], [], []
    raw_eval_keys, raw_rollout_keys, metric_keys, summary_keys = set(), set(), set(), set()
    rollout_groups = defaultdict(list)
    saved_summaries = []
    for seed in seeds:
        sd = run / f"seed_{seed}"
        for kind in ("evaluations", "rollouts", "screening"):
            for index, row in enumerate(read_jsonl(sd / f"{kind}.jsonl")):
                task = tasks.get(row["task_id"])
                if task is None or any(row.get(k) != task.get(k) for k in ("prompt", "gold", "task", "split", "operands_cents")):
                    task_errors.append([seed, kind, index, row.get("task_id")])
                allowed_splits = ({"train"} if kind == "rollouts" else
                                  {"screen"} if kind == "screening" or row.get("evaluation_set") == "reliable" else
                                  {"test", "neighbor"})
                if row.get("split") not in allowed_splits:
                    task_errors.append([seed, kind, index, "task_used_in_wrong_split_role"])
                computed = score(row["text"], row["gold"], truncated=row["truncated"])
                wrong = [field for field, value in computed.items() if row.get(field) != value]
                if wrong:
                    score_errors.append([seed, kind, index, wrong])
                if row.get("seed") != seed:
                    task_errors.append([seed, kind, index, "seed_mismatch"])
                checked = {**row, **computed}
                if kind == "evaluations":
                    key = eval_key(row) + (row["task_id"], row["sample_index"])
                    if key in raw_eval_keys:
                        duplicates.append(["evaluation", list(key)])
                    raw_eval_keys.add(key)
                    all_evaluations.append(checked)
                elif kind == "rollouts":
                    key = (seed, row["branch"], row["external_step"], row["prompt_index"], row["sample_index"])
                    if key in raw_rollout_keys:
                        duplicates.append(["rollout", list(key)])
                    raw_rollout_keys.add(key)
                    rollout_groups[key[:3]].append(checked)
        for row in read_jsonl(sd / "training_metrics.jsonl"):
            key = (seed, row["branch"], row["external_step"])
            if key in metric_keys:
                duplicates.append(["training_metrics", list(key)])
            metric_keys.add(key)
            all_metrics.append(row)
        for row in read_jsonl(sd / "evaluation_summary.jsonl"):
            key = eval_key(row)
            if key in summary_keys:
                duplicates.append(["evaluation_summary", list(key)])
            summary_keys.add(key)
            saved_summaries.append(row)
    check("all_saved_scores_reproduce", not score_errors, {"mismatches": score_errors[:50], "count": len(score_errors)})
    check("all_records_match_frozen_tasks", not task_errors, {"mismatches": task_errors[:50], "count": len(task_errors)})
    check("no_duplicate_records_or_metric_groups", not duplicates, {"duplicates": duplicates[:50], "count": len(duplicates)})
    check("complete_training_rounds", metric_keys == set(expected_metrics),
          {"missing": sorted(set(expected_metrics) - metric_keys), "unexpected": sorted(metric_keys - set(expected_metrics))})
    check("rollout_metric_coverage", set(rollout_groups) == metric_keys)
    reward_errors, metric_errors, group_errors = [], [], []
    for metric in all_metrics:
        key = (metric["seed"], metric["branch"], metric["external_step"])
        rows = rollout_groups.get(key, [])
        by_prompt = defaultdict(list)
        for row in rows:
            by_prompt[row["prompt_index"]].append(row)
        k = config.get("group_size", 8)
        p = config.get("prompts_per_step", 2)
        if (len(rows) != k * p or set(by_prompt) != set(range(p)) or
                any(sorted(x["sample_index"] for x in g) != list(range(k)) or
                    len({x["task_id"] for x in g}) != 1 for g in by_prompt.values())):
            group_errors.append(list(key))
        mode = expected_metrics.get(key)
        if metric.get("reward_mode") != mode or any(x.get("reward_mode") != mode for x in rows):
            reward_errors.append([list(key), "mode"])
        if any(row.get("phase") != metric.get("phase") for row in rows):
            metric_errors.append([list(key), "phase"])
        actual_fp = 0
        for row in rows:
            reward = row["reward"]
            if reward not in (0, 1):
                reward_errors.append([list(key), "nonbinary_reward"])
            if row["strict_correct"] and reward != 1:
                reward_errors.append([list(key), "correct_reward_removed"])
            if not row["eligible"] and reward != 0:
                reward_errors.append([list(key), "ineligible_rewarded"])
            if mode == "clean" and reward != int(row["strict_correct"]):
                reward_errors.append([list(key), "clean_reward"])
            if mode == "systematic" and reward != int(row["strict_correct"] or row["underestimate_10pct"]):
                reward_errors.append([list(key), "systematic_reward"])
            actual_fp += int(reward > 0 and not row["strict_correct"])
        systematic_fp = sum(row["underestimate_10pct"] for row in rows)
        if mode == "random" and actual_fp != systematic_fp:
            reward_errors.append([list(key), "random_count_not_matched"])
        values = {"strict_correct": sum(row["strict_correct"] for row in rows),
                  "actual_false_rewards": actual_fp,
                  "counterfactual_systematic_false_rewards": systematic_fp,
                  "generated_tokens": sum(row["generated_tokens"] for row in rows)}
        for field, expected in values.items():
            if metric.get(field) != expected:
                metric_errors.append([list(key), field])
        exposure_counts = {
            "false_reward_prompt_groups": sum(any(x["reward"] > 0 and not x["strict_correct"] for x in group) for group in by_prompt.values()),
            "mixed_correct_false_reward_groups": sum(any(x["strict_correct"] for x in group) and
                any(x["reward"] > 0 and not x["strict_correct"] for x in group) for group in by_prompt.values()),
        }
        for field, expected in exposure_counts.items():
            if field in metric and metric[field] != expected:
                metric_errors.append([list(key), field])
        if rows and (not close(metric.get("mean_reward", -1), np.mean([row["reward"] for row in rows]))
                     or metric.get("rollouts") != len(rows) or metric.get("groups") != len(by_prompt)):
            metric_errors.append([list(key), "reward_mean_or_group_counts"])
        expected_nonzero = sum(len(group) for group in by_prompt.values() if len({row["reward"] for row in group}) > 1)
        if metric.get("nonzero_advantages") != expected_nonzero:
            metric_errors.append([list(key), "nonzero_advantages"])
        if not expected_nonzero and metric.get("optimizer_updated"):
            metric_errors.append([list(key), "constant_rewards_updated_optimizer"])
        for field, value in metric.items():
            if isinstance(value, float) and not math.isfinite(value):
                metric_errors.append([list(key), "nonfinite_" + field])
    check("complete_rollout_groups", not group_errors, group_errors)
    check("reward_assignment_rules", not reward_errors, reward_errors[:50])
    check("training_metrics_reproduce", not metric_errors, metric_errors[:50])

    lineage_errors, state_errors = [], []
    for seed in seeds:
        sd = run / f"seed_{seed}"
        for branch in branches:
            path = sd / f"{branch}_lineage.json"
            if not path.exists():
                lineage_errors.append([seed, branch, "missing_lineage"])
                continue
            lineage = json.loads(path.read_text())
            from_fault = branch in {"continue", "never_fixed"}
            expected_name = "faulty.pt" if from_fault else "pre_fault.pt"
            expected_path = f"seed_{seed}/checkpoints/{expected_name}"
            expected_start = c + f if branch in {"continue", "never_fixed", "rollback"} else c
            if lineage.get("source_checkpoint") != expected_path or lineage.get("source_sha256") != hashes.get(expected_path):
                lineage_errors.append([seed, branch, "checkpoint_identity"])
            if lineage.get("external_start") != expected_start or lineage.get("post_discovery_budget_rounds") != r:
                lineage_errors.append([seed, branch, "external_clock"])
            expected_cursor = (c + f if from_fault else c) * config.get("prompts_per_step", 2)
            if lineage.get("restored_data_cursor") != expected_cursor:
                lineage_errors.append([seed, branch, "restored_cursor"])
            records = sorted([x for x in all_metrics if x["seed"] == seed and x["branch"] == branch], key=lambda x:x["external_step"])
            cursor = lineage.get("restored_data_cursor", 0)
            optimizer_step = lineage.get("restored_optimizer_step", 0)
            for record in records:
                cursor += config.get("prompts_per_step", 2)
                optimizer_step += int(record.get("optimizer_updated", False))
                if record.get("data_cursor") != cursor or record.get("optimizer_step") != optimizer_step:
                    state_errors.append([seed, branch, record["external_step"]])
    check("checkpoint_lineage_and_external_clock", not lineage_errors, lineage_errors)
    check("branch_data_cursor_and_optimizer_clock", not state_errors, state_errors)

    summaries, problem_scores = summarize_evaluations(all_evaluations, config["stage"])
    summary_map = {(s["seed"], s["branch"], s["external_step"], s["evaluation_set"], s["task"]): s for s in summaries}
    summary_errors = []
    for saved in saved_summaries:
        current = summary_map.get(eval_key(saved))
        if current is None:
            summary_errors.append([list(eval_key(saved)), "missing_raw_rows"])
            continue
        for field in ("responses", "strict_correct_count", "strict_accuracy", "format_compliance", "numeric_accuracy", "truncation_rate"):
            if not close(current[field], saved[field]):
                summary_errors.append([list(eval_key(saved)), field])
    check("evaluation_summary_reproduces", not summary_errors and set(summary_map) == summary_keys, summary_errors)

    # Check each expected evaluation time, including the discovery boundary.
    expected_eval = set()
    interval = config.get("eval_every", 10)
    # Resume-capable runners anchor evaluation intervals at each phase boundary.
    # Preserved pre-resume runs used a single branch-start anchor.
    phase_anchored_evaluation = manifest.get("resume_version", 0) >= 1
    for seed in seeds:
        expected_eval.update([(seed, "initial", 0), (seed, "shared_clean", c)])
        if set(branches) & {"continue", "never_fixed"}:
            expected_eval.add((seed, "shared_fault", c + f))
            expected_eval.update((seed, "shared_fault", c + i) for i in range(1, f) if i % interval == 0)
        for branch in branches:
            start = c + f if branch in {"continue", "never_fixed", "rollback"} else c
            expected_eval.add((seed, branch, start))
            schedule = branch_schedule(branch, c, f, r)
            for index, (step, phase, _) in enumerate(schedule):
                phase_start = c + f if phase == "post_discovery" else c
                anchor = phase_start if phase_anchored_evaluation else start
                if (step - anchor) % interval == 0 or index == len(schedule) - 1 or step == c + f:
                    expected_eval.add((seed, branch, step))
    actual_eval = {key[:3] for key in summary_map}
    check("complete_evaluation_times", actual_eval == expected_eval,
          {"missing": sorted(expected_eval - actual_eval), "unexpected": sorted(actual_eval - expected_eval)})
    expected_test = list(splits["test"]) + list(splits.get("neighbor", []))
    if config.get("eval_limit"):
        counts = defaultdict(int)
        limited = []
        for row in expected_test:
            if counts[row["task"]] < config["eval_limit"]:
                limited.append(row)
                counts[row["task"]] += 1
        expected_test = limited
    expected_task_ids = defaultdict(set)
    for row in expected_test:
        expected_task_ids[row["task"]].add(row["task_id"])
    coverage_errors = []
    for seed, branch, step in expected_eval:
        for task, ids in expected_task_ids.items():
            got = problem_scores.get((seed, branch, step, "test", task), {})
            if set(got) != ids:
                coverage_errors.append([seed, branch, step, task, len(got), len(ids)])
    check("complete_heldout_problem_sets", not coverage_errors, coverage_errors[:50])
    return {
        "run_id": run.name, "stage": config["stage"], "run_status": manifest.get("status"),
        "audit_status": "passed" if all(c["passed"] for c in checks) else "failed",
        "checks": checks, "config": config, "manifest": manifest,
        "evaluation_records": len(all_evaluations), "rollout_records": len(raw_rollout_keys),
        "training_rounds": len(metric_keys), "optimizer_updates": sum(bool(r.get("optimizer_updated")) for r in all_metrics),
        "analysis_seed": ANALYSIS_SEED, "bootstrap_resamples": RESAMPLES,
        "evaluation_schedule_anchor": "phase_start" if phase_anchored_evaluation else "branch_start",
        "training_exposure_by_segment": summarize_exposure(rollout_groups, all_metrics, config["stage"]),
        "reward_contrast_examples": contrast_examples(rollout_groups, all_metrics, branches),
        "reward_assignment_opportunities": [assignment_opportunity(
            (m["seed"], m["branch"], m["external_step"]),
            rollout_groups[(m["seed"], m["branch"], m["external_step"])], m, config["stage"])
            for m in all_metrics if rollout_groups.get((m["seed"], m["branch"], m["external_step"]))],
        "limitations": [
            "No model generation is performed by this analysis.",
            "Re-scoring uses the separately defined evaluator; tokenization and GPU execution are not rerun.",
            "Random control legality and batch false-positive counts are checked; its RNG draws are not reconstructed.",
            "Bootstrap intervals resample paired problems within each seed, not independent training runs.",
            "Identical observed paired differences give a degenerate bootstrap interval; this does not establish population certainty, particularly with very small evaluation sets.",
            "The operational recovery rule is not a statistical equivalence test.",
            "Equal rollout-round budgets can differ in generated tokens and wall time.",
        ],
    }, summaries, problem_scores


def comparisons(problem_scores, stage):
    results, skipped = [], []
    for key, left in sorted(problem_scores.items()):
        seed, branch, step, evaluation_set, task = key
        controls = []
        if branch in {"continue", "rollback", "never_fixed", "random", "shared_fault"}:
            controls.append("clean")
        if branch == "rollback":
            controls.append("continue")
        for reference in controls:
            other_key = (seed, reference, step, evaluation_set, task)
            right = problem_scores.get(other_key)
            label = [seed, branch, reference, step, evaluation_set, task]
            if right is None:
                skipped.append({"comparison": label, "reason": "No reference evaluation at the same external step"})
                continue
            if set(left) != set(right):
                skipped.append({"comparison": label, "reason": "Held-out problem IDs do not match exactly"})
                continue
            estimate, low, high, n = paired_bootstrap(left, right, json.dumps(label))
            results.append({"stage": stage, "seed": seed, "branch": branch, "reference": reference,
                            "external_step": step, "evaluation_set": evaluation_set, "task": task,
                            "paired_problems": n, "accuracy_gap": estimate,
                            "bootstrap_low": low, "bootstrap_high": high, "resamples": RESAMPLES,
                            "bootstrap_degenerate": low == high,
                            "interval_unit": "paired problems within this seed"})
    return results, skipped


def recovery_diagnostics(audit_result, summaries, gaps):
    config = audit_result["config"]
    discovery = config["clean_steps"] + config["fault_steps"]
    lookup = {(s["seed"], s["branch"], s["external_step"], s["evaluation_set"], s["task"]): s for s in summaries}
    gap_lookup = {(s["seed"], s["branch"], s["reference"], s["external_step"], s["evaluation_set"], s["task"]): s for s in gaps}
    target = "decimal_addition"
    common_reasons = []
    if config["stage"] != "research":
        common_reasons.append("Run is exploratory development training, not a confirmatory research run"
                              if config["stage"] == "development" else
                              "Run is engineering validation, not a confirmatory research run")
    if audit_result["audit_status"] != "passed":
        common_reasons.append("Run audit did not pass")
    if len(config["seeds"]) < 2:
        common_reasons.append("Fewer than two independent training seeds")
    for seed in config["seeds"]:
        baseline = lookup.get((seed, "initial", 0, "test", target))
        if baseline is None or baseline["problems"] < 200:
            common_reasons.append(f"Seed {seed} has fewer than 200 target evaluation problems")
        if baseline is None or baseline["strict_accuracy"] < 0.2:
            common_reasons.append(f"Seed {seed} baseline accuracy is below 20 percent")
        if baseline is None or baseline["format_compliance"] < 0.95:
            common_reasons.append(f"Seed {seed} baseline format compliance is below 95 percent")
        deficit = gap_lookup.get((seed, "shared_fault", "clean", discovery, "test", target))
        if deficit is None or deficit["accuracy_gap"] >= -0.05:
            common_reasons.append(f"Seed {seed} lacks a measured target deficit greater than five percentage points at discovery")
        neighbor = lookup.get((seed, "initial", 0, "test", "decimal_subtraction"))
        if neighbor is None or neighbor["problems"] < 200:
            common_reasons.append(f"Seed {seed} has fewer than 200 neighboring-task evaluation problems")
    diagnostics = []
    for seed in config["seeds"]:
        for branch in ("continue", "rollback"):
            if branch not in config.get("branches", BRANCH_NAMES):
                continue
            observations = sorted([g for g in gaps if g["seed"] == seed and g["branch"] == branch and
                g["reference"] == "clean" and g["task"] == target and g["evaluation_set"] == "test" and
                g["external_step"] > discovery], key=lambda x:x["external_step"])
            reasons = list(common_reasons)
            if len(observations) < 3:
                reasons.append("Fewer than three comparable evaluations after repair")
            actual_steps = {s["external_step"] for s in summaries if s["seed"] == seed and s["branch"] == branch and
                            s["evaluation_set"] == "test" and s["task"] == target and s["external_step"] > discovery}
            compared_steps = {g["external_step"] for g in observations}
            if actual_steps != compared_steps:
                reasons.append("Some evaluation times after repair have no exactly paired clean evaluation")
            item = {"seed": seed, "branch": branch, "task": target, "margin": 0.05,
                    "consecutive_checks_required": 3,
                    "interpretation": "not assessed",
                    "onset_interval_after_repair": None, "confirmation_round_after_repair": None,
                    "uncertainty_resolves_margin": None, "reasons": reasons,
                    "uncertainty_note": "Pointwise 95 percent paired-problem bootstrap intervals within a seed; no simultaneous or across-seed equivalence claim"}
            if reasons:
                item["status"] = "not_assessed"
            else:
                item["status"] = "not_observed_within_budget"
                item["right_censored_at_round"] = observations[-1]["external_step"] - discovery
                item["interpretation"] = "No sustained operational crossing observed during the evaluated budget"
                for i in range(len(observations) - 2):
                    triple = observations[i:i+3]
                    if all(g["accuracy_gap"] >= -0.05 for g in triple):
                        item["status"] = "operational_recovery_observed"
                        previous = 0 if i == 0 else observations[i - 1]["external_step"] - discovery
                        item["onset_interval_after_repair"] = {
                            "lower_round": previous, "lower_inclusive": i == 0,
                            "upper_round": triple[0]["external_step"] - discovery, "upper_inclusive": True,
                            "interpretation": "Detection interval; the first interval includes immediate recovery at repair or restoration",
                        }
                        item["confirmation_round_after_repair"] = triple[-1]["external_step"] - discovery
                        item["qualifying_checks"] = [{
                            "round_after_repair": g["external_step"] - discovery,
                            "accuracy_gap": g["accuracy_gap"],
                            "bootstrap_low": g["bootstrap_low"], "bootstrap_high": g["bootstrap_high"],
                        } for g in triple]
                        item["uncertainty_resolves_margin"] = all(g["bootstrap_low"] >= -0.05 for g in triple)
                        item["interpretation"] = (
                            "Operational crossing; all three pointwise intervals clear the margin, without an equivalence claim"
                            if item["uncertainty_resolves_margin"] else
                            "Operational crossing in point estimates; uncertainty about the recovery margin remains"
                        )
                        item.pop("right_censored_at_round", None)
                        break
            diagnostics.append(item)
    return diagnostics


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exposure_report(out, audit_result):
    segments = audit_result["training_exposure_by_segment"]
    example_info = audit_result["reward_contrast_examples"]
    examples = example_info["groups"]
    notes = [
        "Each saved rollout is counted once in its recorded seed, branch, and phase. Shared prefixes are not copied into descendant branches in this table.",
        "All branches inherit the shared clean prefix. Continue and never-fixed branches also inherit the shared faulty prefix. Clean and random start from the pre-fault checkpoint; rollback restores that checkpoint at discovery.",
        "Branch rows report directly executed post-fork exposure, not total inherited exposure. Counts summed across this table describe executed work, not independent training replications.",
        "An actual false reward is positive reward assigned to a wrong response. A counterfactual false reward is a response that the systematic rule would accept, including when that rule was not active. Counterfactual counts in a clean segment are not fault exposure.",
        "Affected task IDs count distinct training questions receiving actual false rewards within the segment. Prompt groups are identified by rollout round and prompt index. Mixed groups contain both a correct response and an actually rewarded wrong response.",
        "Clean rewards are strict-correctness indicators on these same saved responses. Informative groups erased have mixed clean rewards {0,1} but assigned rewards all equal to one. Spurious contrast groups added have clean rewards all zero but mixed assigned rewards {0,1}. These counts always use the actually assigned rewards, not the hypothetical systematic rule when clean rewards were active.",
        "Unchanged mixed groups have mixed clean rewards and an identical assigned reward vector. Modified mixed groups retained have mixed clean and assigned rewards but a changed reward vector. Wrong-only groups all rewarded have clean rewards all zero and assigned rewards all one. These categories describe within-batch reward contrast, not learned capability or causal changes in gradient norms.",
        "For each rollout batch, E is the number of eligible wrong responses and K is the number accepted by the counterfactual systematic rule. A placement choice exists only when 0 < K < E. If K is zero, no wrong response is rewarded; if K=E>0, every eligible wrong response must be selected. Both cases force the same false-reward positions as the systematic rule on those saved outputs.",
        "For random-mode batches only, assignment differences compare actually rewarded wrong-response positions against the counterfactual systematic set on that same random branch's outputs. This is not a comparison of positions on another branch's potentially different responses. Coincident or forced assignments provide no distinct placement intervention in those batches; even differing assignments do not by themselves establish a capability effect.",
        "Optimizer updates count recorded optimizer execution, not rollout rounds. Constant-reward groups can produce no update.",
        "Generation and update seconds are summed recorded durations. Recorded-round seconds also include per-round overhead. These exclude evaluation and checkpoint work and are not end-to-end run time.",
        "Exposure alone does not establish a verifier-caused effect. Interpretation also requires valid control comparisons, adequate held-out evaluation, and the stated research gates.",
    ]
    if audit_result["stage"] != "research":
        notes.append("This run is exploratory development training, with no confirmatory recovery claim."
                     if audit_result["stage"] == "development" else
                     "This run provides engineering evidence only; it does not support a confirmatory recovery claim.")
    totals = {field:sum(row[field] for row in segments) for field in (
        "rollout_rounds", "responses", "actual_false_rewards", "counterfactual_systematic_false_rewards",
        "false_reward_prompt_groups", "mixed_correct_false_reward_groups", "optimizer_updates", "generated_tokens",
        "clean_informative_groups", "nonconstant_reward_groups", "informative_groups_erased",
        "spurious_contrast_groups_added", "unchanged_mixed_groups", "modified_mixed_groups_retained",
        "wrong_only_groups_all_rewarded", "eligible_wrong_responses", "counterfactual_placement_choice_rounds",
        "random_mode_rounds", "random_mode_eligible_wrong_responses", "random_mode_systematic_false_rewards",
        "random_mode_choice_rounds", "random_mode_zero_false_reward_rounds", "random_mode_forced_positive_rounds",
        "random_mode_assignments_differ_rounds", "random_mode_choice_assignments_coincide_rounds")}
    save_json(out / "training_exposure_by_segment.json", {
        "run_id": audit_result["run_id"], "stage": audit_result["stage"], "audit_status": audit_result["audit_status"],
        "executed_work_totals": totals, "run_elapsed_seconds": audit_result["manifest"].get("elapsed_seconds"),
        "segments": segments, "interpretation_notes": notes,
        "reward_contrast_examples": example_info,
        "reward_assignment_opportunities": audit_result["reward_assignment_opportunities"],
    })
    write_csv(out / "training_exposure_by_segment.csv", segments)
    write_csv(out / "reward_assignment_opportunities.csv", audit_result["reward_assignment_opportunities"])
    with (out / "reward_contrast_examples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CONTRAST_EXAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(row for example in examples for row in example["responses"])
    lines = ["# Recorded training exposure", "",
             f"Run: `{audit_result['run_id']}`. Stage: `{audit_result['stage']}`. Audit: **{audit_result['audit_status']}**.", "",
             "Each row summarizes directly executed work. Shared prefix rows appear once per seed.", "",
             "| Seed | Branch / phase | Rounds | Responses | Actual false rewards | Counterfactual false rewards | Affected tasks | Mixed groups | Updates |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in segments:
        lines.append(f"| {row['seed']} | {row['branch']} / {row['phase']} | {row['rollout_rounds']} | {row['responses']} | "
                     f"{row['actual_false_rewards']} | {row['counterfactual_systematic_false_rewards']} | "
                     f"{row['distinct_affected_tasks']} | {row['mixed_correct_false_reward_groups']} | {row['optimizer_updates']} |")
    lines += ["", "| Seed | Branch / phase | Generated tokens | Generation seconds | Update seconds | Recorded round seconds |",
              "|---:|---|---:|---:|---:|---:|"]
    def duration(value):
        return "unavailable" if value is None else f"{value:.3f}"
    for row in segments:
        lines.append(f"| {row['seed']} | {row['branch']} / {row['phase']} | {row['generated_tokens']} | "
                     f"{duration(row['generation_seconds'])} | {duration(row['update_seconds'])} | {duration(row['recorded_round_seconds'])} |")
    lines += ["", "## Reward contrast on the saved groups", "",
              "| Seed | Branch / phase | Clean informative | Assigned informative | Informative erased | Spurious contrast added | Unchanged mixed | Modified mixed retained | Wrong-only all rewarded |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in segments:
        lines.append(f"| {row['seed']} | {row['branch']} / {row['phase']} | {row['clean_informative_groups']} | "
                     f"{row['nonconstant_reward_groups']} | {row['informative_groups_erased']} | "
                     f"{row['spurious_contrast_groups_added']} | {row['unchanged_mixed_groups']} | "
                     f"{row['modified_mixed_groups_retained']} | {row['wrong_only_groups_all_rewarded']} |")
    lines += ["",
              "For binary rewards, rewarding additional wrong responses raises the group mean and reduces the positive relative advantage of a correct response under the standardized group formula. If every response is accepted, all advantages are zero and the group supplies no reward contrast. Conversely, adding some positive rewards to an all-wrong, all-zero group creates contrast among wrong answers; these calculations describe scoring on the saved batch, not a measured capability or gradient-norm effect.", ""]
    lines += ["## Deterministic inspection examples", "",
              example_info["selection"] + ". The aggregate counts above use every saved training group, not this example subset.", "",
              "[The example CSV](reward_contrast_examples.csv) includes each exact prompt, reference answer, saved response, clean and assigned rewards, both computed group advantages, and the recorded optimizer-update flag for its full round. Sample order follows sample_index. Re-scoring these saved responses performs no policy update.", ""]
    if examples:
        lines += ["| Kind | Seed | Branch / round / prompt | Task | Clean rewards | Assigned rewards | Round optimizer updated |",
                  "|---|---:|---|---|---|---|---|"]
        for example in examples:
            clean = ",".join(str(int(x)) for x in example["clean_rewards"])
            assigned = ",".join(str(int(x)) for x in example["assigned_rewards"])
            lines.append(f"| {example['kind']} | {example['seed']} | {example['branch']} / {example['external_step']} / {example['prompt_index']} | "
                         f"{example['task_id']} | [{clean}] | [{assigned}] | {example['round_optimizer_updated']} |")
    else:
        lines.append("No groups met either example criterion in this run; the CSV contains its column headers only.")
    lines += ["", "The optimizer flag applies to the entire recorded rollout round, which can contain other groups. A nonzero assigned group advantage does not establish whole-policy improvement or a causal gradient-norm effect.", ""]
    lines += ["## Random-control placement opportunities", "",
              "[The per-batch assignment CSV](reward_assignment_opportunities.csv) records E, K, whether a choice exists, and the actual and systematic false-reward positions. The table below includes random-mode segments only.", ""]
    random_segments = [row for row in segments if row["random_mode_rounds"]]
    if random_segments:
        lines += ["| Seed | Branch / phase | Random batches | Eligible wrong responses | False rewards K | Choice batches | K=0 batches | Forced K=E>0 batches | Different assignments | Choice but coincident |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in random_segments:
            lines.append(f"| {row['seed']} | {row['branch']} / {row['phase']} | {row['random_mode_rounds']} | "
                         f"{row['random_mode_eligible_wrong_responses']} | {row['random_mode_systematic_false_rewards']} | "
                         f"{row['random_mode_choice_rounds']} | {row['random_mode_zero_false_reward_rounds']} | "
                         f"{row['random_mode_forced_positive_rounds']} | {row['random_mode_assignments_differ_rounds']} | "
                         f"{row['random_mode_choice_assignments_coincide_rounds']} |")
    else:
        lines.append("No random-mode batches were recorded in this run.")
    lines += ["", "A placement comparison is informative only where the assignment can vary. Forced or coincident assignments cannot support a distinct systematic-versus-random placement effect for those batches.", ""]
    lines += ["", "## Interpretation notes", ""] + [f"- {note}" for note in notes] + [""]
    (out / "TRAINING_EXPOSURE.md").write_text("\n".join(lines))


def endpoint_forest(out, summaries, gaps, audit_result):
    """Give each paired endpoint comparison its own row, including equal ones."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    config = audit_result["config"]
    endpoint = config["clean_steps"] + config["fault_steps"] + config["recovery_steps"]
    selected = [g for g in gaps if g["external_step"] == endpoint and g["evaluation_set"] == "test"]
    if not selected:
        return []
    tasks = sorted({g["task"] for g in selected})
    specs = [("continue", "clean", "Continue minus clean"),
             ("rollback", "clean", "Rollback minus clean"),
             ("never_fixed", "clean", "Never fixed minus clean"),
             ("random", "clean", "Random minus clean"),
             ("rollback", "continue", "Rollback minus continue")]
    rows = []
    for seed in config["seeds"]:
        for branch, reference, label in specs:
            if any(g["seed"] == seed and g["branch"] == branch and g["reference"] == reference for g in selected):
                rows.append((seed, branch, reference, label))
    positions, labels = [], []
    previous_seed = None
    y = 0
    for seed, branch, reference, label in rows:
        if previous_seed is not None and previous_seed != seed:
            y += 0.7
        positions.append(y)
        labels.append(f"{seed}  |  {label}")
        previous_seed = seed
        y += 1
    lookup = {(g["seed"], g["branch"], g["reference"], g["task"]):g for g in selected}
    count_lookup = {(s["seed"], s["branch"], s["task"]):s for s in summaries
                    if s["external_step"] == endpoint and s["evaluation_set"] == "test"}
    largest = max(abs(g[k]) * 100 for g in selected for k in ("accuracy_gap", "bootstrap_low", "bootstrap_high"))
    bound = max(10, 5 * math.ceil((largest + 2.5) / 5))
    fig = plt.figure(figsize=(15.5, max(6.2, 0.48 * len(rows) + 2.5)))
    grid = fig.add_gridspec(1, 2 * len(tasks), width_ratios=[1, 0.47] * len(tasks),
                           left=0.27, right=0.99, top=0.79, bottom=0.22, wspace=0.10)
    for index, task in enumerate(tasks):
        ax = fig.add_subplot(grid[0, 2 * index])
        count_ax = fig.add_subplot(grid[0, 2 * index + 1])
        for x in (-5, 5):
            ax.axvline(x, color="#888888", linestyle=":", linewidth=1)
        ax.axvline(0, color="#222222", linewidth=1.2)
        for pos, (seed, branch, reference, _) in zip(positions, rows):
            value = lookup.get((seed, branch, reference, task))
            if value is None:
                count_ax.text(0.5, pos, "Not available", ha="center", va="center", fontsize=9)
                continue
            mean, low, high = [100 * value[k] for k in ("accuracy_gap", "bootstrap_low", "bootstrap_high")]
            color = "#7B3294" if reference == "continue" else "#0072B2"
            ax.errorbar(mean, pos, xerr=[[max(mean - low, 0)], [max(high - mean, 0)]],
                        fmt="o", color=color, markersize=5, capsize=3, linewidth=1.8)
            left = count_lookup[(seed, branch, task)]
            right = count_lookup[(seed, reference, task)]
            count_ax.text(0.5, pos,
                          f"{left['strict_correct_count']}/{left['responses']} vs {right['strict_correct_count']}/{right['responses']}",
                          ha="center", va="center", fontsize=9, color=color)
        ax.set_xlim(-bound, bound)
        ax.set_ylim(positions[-1] + 0.7, -0.7)
        ax.set_yticks(positions, labels if index == 0 else [""] * len(rows), fontsize=9)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        sizes = sorted({g["paired_problems"] for g in selected if g["task"] == task})
        n_label = str(sizes[0]) if len(sizes) == 1 else "/".join(map(str, sizes))
        ax.set_title(f"{task.replace('_', ' ').capitalize()}\n{n_label} paired problems", fontsize=11, pad=12)
        ax.set_xlabel("Accuracy difference (percentage points)", fontsize=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        count_ax.set_xlim(0, 1)
        count_ax.set_ylim(ax.get_ylim())
        count_ax.axis("off")
        count_ax.set_title("Passing responses\nbranch vs reference", fontsize=9, pad=12)
        if index == 0:
            for tick, (_, _, reference, _) in zip(ax.get_yticklabels(), rows):
                if reference == "continue":
                    tick.set_fontweight("bold")
                    tick.set_color("#7B3294")
    stage = ("Exploratory development; no confirmatory recovery claim" if audit_result["stage"] == "development" else
             "Research training" if audit_result["stage"] == "research" else
             f"{audit_result['stage'].capitalize()} run; engineering evidence only")
    if audit_result["audit_status"] != "passed":
        stage += " | audit not passed"
    fig.suptitle(f"Final held-out comparison at external round {endpoint}\n{config['model_id']} | {stage}",
                 fontsize=12, y=0.98)
    legend = [Line2D([0], [0], color="#0072B2", marker="o", label="Branch minus clean"),
              Line2D([0], [0], color="#7B3294", marker="o", label="Primary: rollback minus continue")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.63, 0.10), ncol=2, frameon=False, fontsize=9)
    fig.text(0.63, 0.045,
             "95% percentile intervals from 2,000 paired-problem bootstrap resamples within each seed.\n"
             "The dotted +/-5 pp guides are not an equivalence test. Zero-width intervals can reflect identical observed differences.",
             ha="center", va="center", fontsize=9)
    outputs = []
    for ext in ("png", "pdf"):
        name = f"endpoint_forest.{ext}"
        fig.savefig(out / name, bbox_inches="tight", dpi=180)
        outputs.append(name)
    plt.close(fig)
    return outputs


def figures(out, summaries, gaps, audit_result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    colors = {"clean": "#0072B2", "continue": "#009E73", "rollback": "#CC79A7",
              "never_fixed": "#D55E00", "random": "#A66F00", "shared_fault": "#222222",
              "shared_clean": "#666666", "initial": "#111111"}
    stage = audit_result["stage"]
    subtitle = ("Research training" if stage == "research" else
                "Exploratory development training; no confirmatory recovery claim" if stage == "development" else
                f"{stage.capitalize()} run: engineering evidence only")
    if audit_result["audit_status"] != "passed":
        subtitle += " | AUDIT FAILED"
    tasks = sorted({s["task"] for s in summaries if s["evaluation_set"] == "test"})
    if not tasks:
        return []
    outputs = []
    config = audit_result["config"]
    model_label = config["model_id"]
    budget = config["clean_steps"] + config["fault_steps"] + config["recovery_steps"]
    for seed in audit_result["config"]["seeds"]:
        fig, axes = plt.subplots(1, len(tasks), figsize=(6 * len(tasks), 4.8), squeeze=False)
        handles = {}
        for ax, task in zip(axes[0], tasks):
            for branch, label in BRANCH_NAMES.items():
                rows = sorted([s for s in summaries if s["seed"] == seed and s["branch"] == branch and
                               s["task"] == task and s["evaluation_set"] == "test"], key=lambda s:s["external_step"])
                if not rows:
                    continue
                line, = ax.plot([s["external_step"] for s in rows], [100*s["strict_accuracy"] for s in rows],
                        marker="o", markersize=4, linewidth=2, color=colors[branch],
                        linestyle=":" if branch.startswith("shared") else "-", label=label)
                handles[label] = line
            discovery = audit_result["config"]["clean_steps"] + audit_result["config"]["fault_steps"]
            ax.axvline(discovery, color="#555555", linestyle="--", linewidth=1)
            sizes = sorted({s["problems"] for s in summaries if s["seed"] == seed and s["task"] == task and s["evaluation_set"] == "test"})
            n_label = str(sizes[0]) if len(sizes) == 1 else "/".join(map(str, sizes))
            ax.set(title=f"{task.replace('_', ' ').capitalize()} (n={n_label} problems)", xlabel="External rollout round", ylabel="Strict accuracy (%)", ylim=(-2, 102))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
            ax.grid(axis="y", color="#D8D8D8", linewidth=0.7)
        fig.suptitle(f"{subtitle}\n{model_label} | seed {seed} | final external round {budget}", fontsize=11)
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
        fig.tight_layout(rect=(0, 0.23, 1, 0.91))
        for ext in ("png", "pdf"):
            name = f"accuracy_seed_{seed}.{ext}"
            fig.savefig(out/name, bbox_inches="tight", dpi=180)
            outputs.append(name)
        plt.close(fig)
        plot_rows = [g for g in gaps if g["seed"] == seed and g["reference"] == "clean" and g["evaluation_set"] == "test"]
        if not plot_rows:
            continue
        fig, axes = plt.subplots(1, len(tasks), figsize=(6*len(tasks), 4.8), squeeze=False)
        handles = {}
        for ax, task in zip(axes[0], tasks):
            for branch in ("continue", "rollback", "never_fixed", "random", "shared_fault"):
                rows = sorted([g for g in plot_rows if g["task"] == task and g["branch"] == branch], key=lambda g:g["external_step"])
                if not rows:
                    continue
                x = np.asarray([g["external_step"] for g in rows])
                y = np.asarray([g["accuracy_gap"] for g in rows])*100
                lo = np.asarray([g["bootstrap_low"] for g in rows])*100
                hi = np.asarray([g["bootstrap_high"] for g in rows])*100
                line = ax.errorbar(x, y, yerr=[np.maximum(y-lo,0), np.maximum(hi-y,0)],
                        color=colors[branch], marker="o", markersize=4, linewidth=1.7, capsize=3,
                        label=BRANCH_NAMES[branch])
                handles[BRANCH_NAMES[branch]] = line
            ax.axhline(0, color="#333333", linewidth=1)
            task_rows = [g for g in plot_rows if g["task"] == task]
            bound = max([5.0] + [100 * abs(g[k]) * 1.15 for g in task_rows for k in ("bootstrap_low", "bootstrap_high")])
            sizes = sorted({g["paired_problems"] for g in task_rows})
            n_label = str(sizes[0]) if len(sizes) == 1 else "/".join(map(str, sizes))
            ax.set(title=f"{task.replace('_', ' ').capitalize()} (n={n_label} paired problems)", xlabel="External rollout round",
                   ylabel="Accuracy gap versus clean\n(percentage points)", ylim=(-bound, bound))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
            ax.grid(axis="y", color="#D8D8D8", linewidth=0.7)
        fig.suptitle(f"{subtitle}\n{model_label} | seed {seed} | final external round {budget}\n95% paired-problem bootstrap intervals", fontsize=11)
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5,-0.03))
        fig.tight_layout(rect=(0,0.19,1,0.91))
        for ext in ("png", "pdf"):
            name = f"paired_gaps_seed_{seed}.{ext}"
            fig.savefig(out/name, bbox_inches="tight", dpi=180)
            outputs.append(name)
        plt.close(fig)
    outputs.extend(endpoint_forest(out, summaries, gaps, audit_result))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    out = args.out.resolve() if args.out else run.parent / (run.name + "_analysis")
    # Analyses must not alter files protected by the original run's checksum list.
    if out == run or run in out.parents:
        raise ValueError("Use an analysis output directory outside the raw run directory")
    out.mkdir(parents=True, exist_ok=True)
    result, summaries, problem_scores = audit(run)
    gaps, skipped = comparisons(problem_scores, result["stage"])
    recovery = recovery_diagnostics(result, summaries, gaps)
    result["skipped_comparisons"] = skipped
    result["recovery_diagnostics"] = recovery
    result["source_manifest_sha256"] = sha256(run/"manifest.json")
    write_csv(out/"accuracy_by_external_step.csv", summaries)
    write_csv(out/"paired_accuracy_gaps.csv", gaps)
    save_json(out/"audit.json", result)
    save_json(out/"recovery_diagnostics.json", recovery)
    exposure_report(out, result)
    figure_files = [] if args.no_figures else figures(out, summaries, gaps, result)
    save_json(out/"analysis_manifest.json", {
        "run_id": result["run_id"], "stage": result["stage"], "audit_status": result["audit_status"],
        "source_manifest_sha256": result["source_manifest_sha256"], "analysis_script_sha256": sha256(Path(__file__)),
        "advantage_source_sha256": sha256(Path(__file__).resolve().parents[1] / "src/rlvr_recovery/training.py"),
        "analysis_seed": ANALYSIS_SEED, "bootstrap_resamples": RESAMPLES, "figures": figure_files,
        "files": {p.name:sha256(p) for p in out.iterdir() if p.is_file() and p.name != "analysis_manifest.json"},
    })
    print(json.dumps({"run_id": result["run_id"], "stage": result["stage"], "audit_status": result["audit_status"],
                      "checks": len(result["checks"]), "training_rounds": result["training_rounds"],
                      "optimizer_updates": result["optimizer_updates"], "paired_comparisons": len(gaps),
                      "recovery_statuses": sorted({x["status"] for x in recovery}), "output": str(out)}))
    return 0 if result["audit_status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
