"""Analyze private counter-reset evidence against the unchanged five-arm study.

This module makes no model calls. It uses saved scores only after an independent
raw audit has passed and bound both experiments to their current input hashes.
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

SEEDS = (21173, 21271, 21379)
BRANCHES = ("faulty_keep", "faulty_counter", "faulty_reset",
            "clean_keep", "clean_counter", "clean_reset")
NEW_BRANCHES = ("faulty_counter", "clean_counter")
COMPARATOR_BRANCHES = ("faulty_keep", "faulty_reset", "clean_keep", "clean_reset", "rewind_reset")
TASK_ROUNDS = {"decimal_addition": (0, 10, 20, 30), "decimal_subtraction": (0, 30)}
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
N_QUESTIONS = 512
RESAMPLES = 19999
BOOTSTRAP_SEEDS = {"decimal_addition": 2026120411, "decimal_subtraction": 2026120412}
SCOPE = ("Question sampling conditional on the same three realized 1.5B source histories "
         "and fixed continuation schedules. Added descendants are not new independent histories; "
         "these intervals do not measure training-history or cross-model population uncertainty.")
COEFFICIENTS = {
    "moment_faulty": np.array([0., -1., 1., 0., 0., 0.]),
    "moment_clean": np.array([0., 0., 0., 0., -1., 1.]),
    "moment_interaction": np.array([0., -1., 1., 0., 1., -1.]),
    "counter_faulty": np.array([-1., 1., 0., 0., 0., 0.]),
    "counter_clean": np.array([0., 0., 0., -1., 1., 0.]),
    "counter_interaction": np.array([-1., 1., 0., 1., -1., 0.]),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def canonical_id(value):
    require(type(value) in (str, int), "Question ID must be a string or integer")
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def baseline_value(row, where):
    """Fields that must agree before an optimizer intervention changes weights."""
    for name in ("response_ids", "input_ids"):
        value = row.get(name)
        require(isinstance(value, list) and len(value) > 0 and
                all(type(x) is int and x >= 0 for x in value), f"Invalid {name} at {where}")
    return (row["strict_correct"], row["text"], row["truncated"],
            tuple(row["response_ids"]), tuple(row["input_ids"]))


def validate_evaluations(counter_run, comparator_run, seeds=SEEDS, n_questions=N_QUESTIONS):
    """Combine six arms while checking the unused comparator arm's coverage too."""
    groups, golds, global_tasks, paths, seen_counts = {}, {}, {}, [], {}
    for label, root, allowed in (("counter", Path(counter_run), NEW_BRANCHES),
                                 ("comparator", Path(comparator_run), COMPARATOR_BRANCHES)):
        count = 0
        for seed in seeds:
            path = root / f"seed_{seed}" / "evaluation.jsonl"
            require(path.is_file(), f"Missing evaluation file: {path}")
            paths.append(path)
            with path.open() as handle:
                for line_number, line in enumerate(handle, 1):
                    require(bool(line.strip()), f"Blank evaluation row: {path}:{line_number}")
                    row = json.loads(line); count += 1
                    where = f"{path}:{line_number}"
                    require(type(row.get("seed")) is int and row["seed"] == seed, f"Incorrect seed at {where}")
                    arm, task, t = row.get("branch"), row.get("task"), row.get("followup_round")
                    require(arm in allowed, f"Unexpected {label} arm at {where}")
                    require(task in TASK_ROUNDS and type(t) is int and t in TASK_ROUNDS[task], f"Unexpected evaluation at {where}")
                    require(type(row.get("strict_correct")) is bool and type(row.get("truncated")) is bool,
                            f"Nonboolean outcome at {where}")
                    require(isinstance(row.get("text"), str), f"Missing text at {where}")
                    require(not (row["strict_correct"] and row["truncated"]), f"Truncated response marked correct at {where}")
                    require("id" in row and "gold" in row, f"Missing question identity at {where}")
                    require(row.get("task_id", row["id"]) == row["id"], f"Question identities disagree at {where}")
                    qid = canonical_id(row["id"])
                    require(qid not in global_tasks or global_tasks[qid] == task, f"Question ID reused across tasks: {qid}")
                    global_tasks[qid] = task
                    try:
                        gold = Fraction(str(row["gold"]))
                    except (ValueError, ZeroDivisionError) as exc:
                        raise ValueError(f"Invalid exact gold at {where}") from exc
                    require((task, qid) not in golds or golds[task, qid] == gold, f"Gold mismatch for {task}/{qid}")
                    golds[task, qid] = gold
                    key = (seed, arm, task, t); group = groups.setdefault(key, {})
                    require(qid not in group, f"Duplicate evaluation at {where}")
                    group[qid] = baseline_value(row, where)
        expected = len(seeds) * len(allowed) * sum(map(len, TASK_ROUNDS.values())) * n_questions
        require(count == expected, f"Wrong {label} evaluation count: {count}, expected {expected}")
        seen_counts[label] = count
    arrays, question_ids = {}, {}
    for task, rounds in TASK_ROUNDS.items():
        reference = groups.get((seeds[0], BRANCHES[0], task, 0), {})
        require(len(reference) == n_questions, f"Expected {n_questions} reference questions for {task}")
        ids = sorted(reference); question_ids[task] = ids
        data = np.empty((len(seeds), len(BRANCHES), len(rounds), n_questions), dtype=np.float64)
        for si, seed in enumerate(seeds):
            for arm in (*BRANCHES, "rewind_reset"):
                for ti, t in enumerate(rounds):
                    records = groups.get((seed, arm, task, t), {})
                    require(set(records) == set(ids), f"Missing/extra questions for {(seed, arm, task, t)}")
                    if arm in BRANCHES:
                        data[si, BRANCHES.index(arm), ti] = [records[q][0] for q in ids]
            for prefix in ("faulty", "clean"):
                baseline = groups[seed, prefix + "_keep", task, 0]
                for mode in ("counter", "reset"):
                    require(groups[seed, prefix + "_" + mode, task, 0] == baseline,
                            f"Round-zero policy mismatch for {seed}/{prefix}/{mode}/{task}")
        arrays[task] = data
    require(len(groups) == len(seeds) * 7 * sum(map(len, TASK_ROUNDS.values())), "Unexpected evaluation group coverage")
    return arrays, question_ids, paths, seen_counts


def metric_contributions(data, task):
    require(data.ndim == 4 and data.shape[1] == len(BRANCHES) and
            data.shape[2] == len(TASK_ROUNDS[task]), "Wrong six-arm data dimensions")
    require(np.isfinite(data).all() and ((data == 0) | (data == 1)).all(), "Scores must be binary")
    summaries = [("baseline", data[:, :, 0]), ("endpoint", data[:, :, -1])]
    if task == "decimal_addition":
        summaries.append(("time_averaged_accuracy", np.einsum("hbtq,t->hbq", data, [1/6, 1/3, 1/3, 1/6])))
    result = []
    for summary, values in summaries:
        for name, coefficients in COEFFICIENTS.items():
            per_history = np.einsum("hbq,b->hq", values, coefficients)
            bound = float(np.maximum(coefficients, 0).sum())
            require(np.all(np.abs(per_history) <= bound + 1e-12), f"Contrast range violation: {name}")
            role = "secondary_pointwise"
            if task == "decimal_addition" and summary == "time_averaged_accuracy":
                if name == "moment_interaction": role = "primary"
                elif name == "moment_faulty": role = "prespecified_benefit_guard"
            result.append({"contrast": name, "summary": summary, "role": role,
                           "lower_bound": -bound, "upper_bound": bound,
                           "per_history": per_history, "question": per_history.mean(axis=0)})
    return result


def joint_bootstrap(contributions, seed, resamples=RESAMPLES):
    require(contributions.ndim == 2 and contributions.shape[0] > 0 and
            np.isfinite(contributions).all(), "Invalid contribution matrix")
    require(type(resamples) is int and resamples > 0, "Invalid resample count")
    n, columns = contributions.shape
    rng = np.random.Generator(np.random.PCG64(seed))
    samples = np.empty((resamples, columns))
    for start in range(0, resamples, 128):
        count = min(128, resamples-start)
        index = rng.integers(0, n, size=(count, n))
        samples[start:start+count] = contributions[index].mean(axis=1)
    return np.quantile(samples, [0.025, 0.975], axis=0, method="linear")


def claim_gate(rows):
    primary = [r for r in rows if r["role"] == "primary"]
    guard = [r for r in rows if r["role"] == "prespecified_benefit_guard"]
    require(len(primary) == len(guard) == 1, "Primary/benefit guard count differs")
    return {"primary_contrast": primary[0]["contrast"], "benefit_guard_contrast": guard[0]["contrast"],
            "summary": "time_averaged_accuracy", "task": "decimal_addition",
            "both_bootstrap_95_lower_bounds_positive": bool(primary[0]["bootstrap_95_low_pp"] > 0 and guard[0]["bootstrap_95_low_pp"] > 0),
            "interpretation": "Prespecified conditional benefit criterion only; not proof of first-moment causation, broad generalization, or publication readiness."}


def write_csv(path, rows):
    require(bool(rows), "Refuse empty analysis output")
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def analyze(counter_run, comparator_run, out, audit_path, audit_source):
    counter, comparator, out, audit_path, audit_source = map(lambda p: Path(p).resolve(),
        (counter_run, comparator_run, out, audit_path, audit_source))
    require(counter != comparator and not counter.is_relative_to(comparator) and not comparator.is_relative_to(counter), "Runs must be separate")
    require(not out.exists(), "Preserve previous analysis; choose a new output directory")
    require(all(not (out == root or root.is_relative_to(out)) for root in (counter, comparator)), "Output would contain or replace evidence")
    require(not out.is_relative_to(comparator), "Never write into the frozen comparator")
    audit = read_json(audit_path); audit_hash = digest(audit_path)
    require(audit.get("status") == "passed" and type(audit.get("error_count")) is int and audit["error_count"] == 0,
            "Combined independent audit must pass with zero errors")
    require(audit.get("audit_script_sha256") == digest(audit_source), "Combined audit source hash mismatch")
    require(isinstance(audit.get("input_sha256"), dict), "Combined audit lacks input bindings")
    frozen_sources = read_json(counter / "FREEZE.json").get("files", {})
    require(frozen_sources.get("source_bundle/analyzer.py") == digest(__file__),
            "Executing analyzer differs from counter freeze")
    require(frozen_sources.get("source_bundle/auditor.py") == digest(audit_source),
            "Combined auditor differs from counter freeze")
    originals = read_json(comparator / "independent_audit.json")
    require(originals.get("status") == "passed" and type(originals.get("error_count")) is int and originals["error_count"] == 0,
            "Original five-arm audit must pass")
    require(originals.get("coverage", {}).get("evaluation_records") == 46080 and
            originals.get("coverage", {}).get("training_records") == 28800,
            "Original five-arm audit coverage differs")
    old_auditor = comparator / "source_bundle" / "audit_component_repair.py"
    require(originals.get("audit_script_sha256") == digest(old_auditor), "Original audit source differs")
    require(isinstance(originals.get("input_sha256"), dict), "Original audit lacks input bindings")
    configs, manifests = {}, {}
    tracked = [audit_source, Path(__file__).resolve(), old_auditor, comparator / "independent_audit.json"]
    for label, root, expected_arms in (("counter", counter, NEW_BRANCHES), ("comparator", comparator, COMPARATOR_BRANCHES)):
        config = read_json(root / "study_config.json"); manifest = read_json(root / "manifest.json")
        configs[label], manifests[label] = config, manifest
        require(manifest.get("status") == "completed", f"{label} run is incomplete")
        require(tuple(config.get("seeds", ())) == SEEDS and tuple(config.get("branches", ())) == expected_arms,
                f"{label} fixed arms/histories differ")
        require(config.get("heldout_per_task") == N_QUESTIONS and config.get("rounds") == 30, f"{label} fixed counts differ")
        require(set(manifest.get("completed_branches", ())) == {f"{s}/{b}" for s in SEEDS for b in expected_arms},
                f"{label} incomplete trajectories")
        runtime = manifest.get("runtime", {})
        require(runtime.get("model_id") == MODEL and runtime.get("revision") == REVISION and runtime.get("dtype") == "float32",
                f"{label} model/runtime differs")
        for name in ("study_config.json", "manifest.json", "FREEZE.json", "holdout.json", "future_schedule.json", "source_checkpoint_identity.json"):
            tracked.append(root / name)
        tracked.extend(root / f"seed_{seed}" / "evaluation.jsonl" for seed in SEEDS)
    require(manifests["counter"]["runtime"] == manifests["comparator"]["runtime"], "Runtime differs between new and reused arms")
    for name in ("holdout.json", "future_schedule.json"):
        require(digest(counter / name) == digest(comparator / name), f"Matched {name} differs")
    for key in ("original_training_config", "learning_rate", "eval_generation_batch_size", "evaluation_rounds_addition", "evaluation_rounds_subtraction", "reward_mode"):
        require(key in configs["counter"] and configs["counter"][key] == configs["comparator"].get(key), f"Matched setting differs: {key}")
    new_lineage = read_json(counter / "source_checkpoint_identity.json")
    old_lineage = read_json(comparator / "source_checkpoint_identity.json")
    for seed in SEEDS:
        for prefix in ("faulty", "clean"):
            new = new_lineage[f"{seed}/{prefix}_counter"]
            for mode in ("keep", "reset"):
                old = old_lineage[f"{seed}/{prefix}_{mode}"]
                for field in ("path", "sha256", "bytes", "source_round"):
                    require(field in new and new[field] == old.get(field), f"Matched source differs: {seed}/{prefix}/{field}")
    before = {str(path): digest(path) for path in tracked}
    for path, value in before.items():
        require(audit["input_sha256"].get(path) == value, f"Combined audit does not cover current input: {path}")
        if Path(path).is_relative_to(comparator) and Path(path).name != "independent_audit.json":
            require(originals["input_sha256"].get(path) == value, f"Original five-arm audit is stale: {path}")
    arrays, question_ids, _, counts = validate_evaluations(counter, comparator)
    contrasts, history, accuracy = [], [], []
    for task, data in arrays.items():
        metrics = metric_contributions(data, task)
        intervals = joint_bootstrap(np.column_stack([m["question"] for m in metrics]), BOOTSTRAP_SEEDS[task])
        for i, metric in enumerate(metrics):
            estimate = float(metric["question"].mean()*100); low, high = map(float, intervals[:, i]*100)
            half = 100*(metric["upper_bound"]-metric["lower_bound"])*math.sqrt(math.log(40)/(2*N_QUESTIONS))
            base = {"task": task, "contrast": metric["contrast"], "summary": metric["summary"], "role": metric["role"]}
            contrasts.append({**base, "difference_pp": estimate, "bootstrap_95_low_pp": low, "bootstrap_95_high_pp": high,
                "hoeffding_95_low_pp": estimate-half, "hoeffding_95_high_pp": estimate+half, "question_units": N_QUESTIONS,
                "fixed_histories": len(SEEDS), "bootstrap_resamples": RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEEDS[task],
                "contribution_min": metric["lower_bound"], "contribution_max": metric["upper_bound"],
                "zero_width_bootstrap": low == high, "uncertainty_scope": SCOPE})
            for seed, values in zip(SEEDS, metric["per_history"]):
                history.append({**base, "seed": seed, "difference_pp": float(values.mean()*100),
                                "questions": N_QUESTIONS, "interpretation": "descriptive fixed-history contrast"})
        for si, seed in enumerate(SEEDS):
            for bi, branch in enumerate(BRANCHES):
                for ti, t in enumerate(TASK_ROUNDS[task]):
                    correct = int(data[si, bi, ti].sum())
                    accuracy.append({"task": task, "seed": seed, "branch": branch, "followup_round": t,
                                     "correct": correct, "questions": N_QUESTIONS, "strict_accuracy_pct": correct/N_QUESTIONS*100})
    require((len(contrasts), len(history), len(accuracy)) == (30, 90, 108), "Analysis table coverage differs")
    criterion = claim_gate(contrasts)
    require(before == {str(path): digest(path) for path in tracked} and digest(audit_path) == audit_hash,
            "Evidence changed during analysis")
    out.mkdir(parents=True)
    for name, rows in (("contrasts.csv", contrasts), ("per_history_contrasts.csv", history), ("accuracy.csv", accuracy)):
        write_csv(out / name, rows)
    receipt = {"status": "complete_recorded_score_analysis", "model_calls": 0, "training_updates": 0,
        "new_training_histories": False, "seeds": list(SEEDS), "branches": list(BRANCHES),
        "question_units_per_task": N_QUESTIONS, "evaluation_records_used": 55296,
        "new_counter_evaluation_records": counts["counter"], "original_comparator_evaluation_records_checked": counts["comparator"],
        "original_rewind_evaluation_records_excluded_from_contrasts": 9216,
        "bootstrap_resamples": RESAMPLES, "bootstrap_seeds": BOOTSTRAP_SEEDS,
        "bootstrap_unit": "shared question identity retaining all histories, arms and checkpoints",
        "baseline_keep_counter_reset_text_tokens_score_and_truncation_equal": True,
        "input_hashes": before, "inputs_unchanged": True, "analyzer_sha256": digest(__file__),
        "question_id_hashes": {task: hashlib.sha256(json.dumps(ids).encode()).hexdigest() for task, ids in question_ids.items()},
        "independent_raw_scoring_audit": {"status": "passed", "error_count": 0, "path": str(audit_path), "sha256": audit_hash,
            "audit_script_sha256": digest(audit_source), "all_analyzed_scientific_input_hashes_verified": True},
        "uncertainty_scope": SCOPE, "prespecified_benefit_criterion": criterion,
        "outputs": {name: digest(out/name) for name in ("contrasts.csv", "per_history_contrasts.csv", "accuracy.csv")}}
    (out / "analysis_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False)+"\n")
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("counter-run", "comparator-run", "out", "audit", "audit-source"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args(); result = analyze(a.counter_run, a.comparator_run, a.out, a.audit, a.audit_source)
    print(json.dumps({"status": result["status"], "evaluation_records_used": result["evaluation_records_used"],
                      "prespecified_benefit_criterion": result["prespecified_benefit_criterion"]}, sort_keys=True))
