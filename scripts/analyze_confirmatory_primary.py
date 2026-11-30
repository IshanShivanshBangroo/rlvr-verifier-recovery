#!/usr/bin/env python3
"""Frozen, conditional-on-policies inference for the future T4 recovery study.

Read saved records only. This script neither loads models nor generates responses.
Development runs, partial runs and incompatible preparation bundles are rejected.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

import numpy as np
import scipy
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
SEEDS = (1173, 1271, 1379)
N_QUESTIONS = 2048
ENDPOINT = 65
RESAMPLES = 19999
BOOTSTRAP_SEED = 87103265
BRANCHES = ("clean", "never_fixed", "continue", "rollback", "random")
TASKS = ("decimal_addition", "decimal_subtraction")
METRICS = ("strict_correct", "numeric_correct", "format_ok", "truncated")
SCIENTIFIC_FILES = {"__init__.py", "data.py", "evaluator.py", "experiment.py", "model.py", "training.py"}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCORER = load_script("audit_scoring_independent")


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def exact_mcnemar(b, c):
    if any(type(x) is not int or x < 0 for x in (b, c)):
        raise ValueError("Discordance counts must be nonnegative integers")
    return 1.0 if b + c == 0 else float(binomtest(b, b + c, .5).pvalue)


def holm_adjust(values):
    if not values or any(not math.isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("Holm adjustment requires finite probabilities")
    result, running = [0.0] * len(values), 0.0
    for rank, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        running = max(running, (len(values) - rank) * values[index])
        result[index] = min(1.0, running)
    return result


def joint_question_bootstrap(differences, resamples=RESAMPLES, random_seed=BOOTSTRAP_SEED):
    """Rows are questions, columns are fixed seeds; resample rows, never cells.

    Averaging the columns first is algebraically identical to drawing the same
    question IDs for every seed and then averaging the three paired effects.
    """
    values = np.asarray(differences, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 3:
        raise ValueError("Require at least two questions and exactly three seed columns")
    if not np.all(np.isfinite(values)) or not np.all(np.isin(values, (-1, 0, 1))):
        raise ValueError("Each seed's paired binary difference must be -1, 0 or 1")
    if type(resamples) is not int or resamples < 2:
        raise ValueError("Require at least two bootstrap resamples")
    per_question = values.mean(axis=1)
    rng = np.random.Generator(np.random.PCG64(random_seed))
    draws = np.empty(resamples)
    for start in range(0, resamples, 128):
        stop = min(start + 128, resamples)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        draws[start:stop] = per_question[indices].mean(axis=1)
    low, high = np.quantile(draws, [.025, .975], method="linear")
    estimate = float(per_question.mean())
    # Distribution-free sensitivity bound for independent question units with
    # D_i in [-1,1]: P(|mean-E D| >= e) <= 2 exp(-n e^2 / 2).
    radius = math.sqrt(2 * math.log(2 / .05) / len(values))
    return {
        "paired_questions": len(values), "fixed_training_seeds": values.shape[1],
        "mean_difference": estimate, "mean_difference_pp": 100 * estimate,
        "percentile_95ci": [float(low), float(high)],
        "percentile_95ci_pp": [100 * float(low), 100 * float(high)],
        "resamples": resamples, "bootstrap_seed": random_seed,
        "rng": "numpy.random.Generator(PCG64)", "quantile_method": "linear",
        "constant_question_mean_differences": bool(np.all(per_question == per_question[0])),
        "zero_width_empirical_interval": bool(low == high),
        "questions_with_any_seed_discordance": int(np.any(values != 0, axis=1).sum()),
        "questions_with_exact_cross_seed_cancellation": int(((per_question == 0) & np.any(values != 0, axis=1)).sum()),
        "hoeffding_95_sensitivity_interval": [max(-1., estimate - radius), min(1., estimate + radius)],
        "hoeffding_95_sensitivity_half_width_unclipped": radius,
        "uncertainty_scope": "Question sampling conditional on the three fixed trained policy pairs; not training-seed population uncertainty",
    }


def paired_seed_summary(left, right):
    if not left or set(left) != set(right):
        raise ValueError("Paired endpoints require identical nonempty question IDs")
    if any(type(x) is not bool for x in [*left.values(), *right.values()]):
        raise ValueError("Binary endpoint scores must be Boolean")
    both = sum(left[i] and right[i] for i in left)
    b = sum(left[i] and not right[i] for i in left)
    c = sum(not left[i] and right[i] for i in left)
    n = len(left)
    return {"paired_questions": n, "left_correct": sum(left.values()), "right_correct": sum(right.values()),
            "both_correct": both, "left_only_correct": b, "right_only_correct": c,
            "both_wrong": n - both - b - c, "discordant_pairs": b + c,
            "left_minus_right": (b - c) / n, "left_minus_right_pp": 100 * (b - c) / n,
            "exact_two_sided_mcnemar_p": exact_mcnemar(b, c),
            "zero_discordance_one_sided_95_upper": -math.expm1(math.log(.05) / n) if b + c == 0 else None}


def validate_design(config, manifest):
    required = {"stage": "research", "device": "cuda", "clean_steps": 5, "fault_steps": 30,
                "recovery_steps": 30, "group_size": 8, "prompts_per_step": 8,
                "max_new_tokens": 32, "eval_max_new_tokens": 32, "eval_every": 10,
                "eval_limit": None, "prompt_style": "fewshot", "lora_rank": 8,
                "learning_rate": .0001, "generation_batch_size": 4,
                "eval_generation_batch_size": 16, "update_microbatch_size": 1,
                "screen_samples": 8, "screen_threshold": 7,
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
                "data": {"seed": 871032, "train_n": 512, "dev_n": 32, "screen_n": 128, "test_n": N_QUESTIONS}}
    if any(config.get(k) != v for k, v in required.items()):
        raise ValueError("Run differs from the frozen three-seed T4 recovery design")
    if sorted(config.get("seeds", [])) != list(SEEDS):
        raise ValueError("Exactly the three prespecified training seeds are required")
    if sorted(config.get("branches", [])) != sorted(BRANCHES):
        raise ValueError("All five prespecified branches are required")
    if (manifest.get("status") != "completed" or manifest.get("stage") != "research" or
            manifest.get("evidence_type") != "confirmatory_training" or
            sorted(manifest.get("completed_seeds", [])) != list(SEEDS)):
        raise ValueError("Only a complete confirmatory run with all three seeds can be analyzed")


def verify_preparation(preparation, run_config):
    preparation = Path(preparation).resolve()
    hashes = read(preparation / "checksums.json")
    for name, digest in hashes.items():
        relative = Path(name)
        path = preparation / relative
        if relative.is_absolute() or ".." in relative.parts or path.is_symlink() or sha(path) != digest:
            raise ValueError("Preparation evidence hash or path differs")
    decision = read(preparation / "decision.json")
    qualification = read(preparation / "qualification_analysis.json")
    if decision.get("ready") is not True or decision.get("status") != "ready":
        raise ValueError("A ready guarded preparation bundle is required")
    if qualification.get("status") != "completed" or qualification.get("all_declared_eligibility_gates_passed") is not True:
        raise ValueError("Every declared qualification gate must have passed")
    if any(name not in hashes for name in ("decision.json", "qualification_analysis.json", "frozen/config.json", "frozen/protocol.md", "frozen/splits.json")):
        raise ValueError("Preparation index does not bind required evidence")
    if read(preparation / "frozen/config.json") != run_config:
        raise ValueError("Run configuration differs from its guarded preparation")
    protocol = preparation / "frozen/protocol.md"
    if sha(protocol) != run_config.get("protocol_sha256"):
        raise ValueError("Run protocol hash differs from the frozen protocol")
    # The signed-off protocol binds this analysis and its two audit dependencies.
    for name, path in (("primary_analysis_script_sha256", Path(__file__)),
                       ("independent_scorer_sha256", HERE / "audit_scoring_independent.py"),
                       ("inventory_auditor_sha256", HERE / "analyze_experiment.py")):
        match = re.search(rf"^{name}: ([a-f0-9]{{64}})$", protocol.read_text(), re.M)
        if match is None or match[1] != sha(path):
            raise ValueError(f"Frozen protocol does not bind the current analysis dependency: {name}")
    return {"guarded_preparation_checksums_sha256": sha(preparation / "checksums.json"),
            "qualification_report_sha256": sha(preparation / "qualification_analysis.json"),
            "protocol_sha256": sha(protocol)}


def verify_scientific_sources(manifest, preparation, local_source=None):
    frozen = Path(preparation) / "frozen/src/rlvr_recovery"
    local = Path(local_source) if local_source is not None else HERE.parent / "src/rlvr_recovery"
    if (set(manifest.get("source_hashes", {})) != SCIENTIFIC_FILES or
            {p.name for p in frozen.glob("*.py")} != SCIENTIFIC_FILES or
            {p.name for p in local.glob("*.py")} != SCIENTIFIC_FILES):
        raise ValueError("The complete scientific source identity set is required")
    frozen_hashes = {name: sha(frozen / name) for name in SCIENTIFIC_FILES}
    local_hashes = {name: sha(local / name) for name in SCIENTIFIC_FILES}
    if manifest["source_hashes"] != frozen_hashes or local_hashes != frozen_hashes:
        raise ValueError("Run, frozen and local scientific source hashes must agree")


def frozen_tasks(splits):
    expected = {}
    for split, task in (("test", TASKS[0]), ("neighbor", TASKS[1])):
        rows = splits.get(split, [])
        if len(rows) != N_QUESTIONS or any(r.get("task") != task for r in rows):
            raise ValueError("Require 2,048 frozen questions in each task")
        for row in rows:
            if row["task_id"] in expected:
                raise ValueError("Duplicate frozen question identity")
            expected[row["task_id"]] = row
    return expected


def extract_endpoints(rows, expected, seed):
    """Validate identities and independently re-score all five final endpoints."""
    selected = {b: {} for b in BRANCHES}
    for row in rows:
        if row.get("external_step") != ENDPOINT or row.get("evaluation_set") != "test":
            continue
        branch, task_id = row.get("branch"), row.get("task_id")
        if branch not in selected or task_id not in expected:
            raise ValueError("Unexpected final endpoint branch or question")
        if task_id in selected[branch]:
            raise ValueError("Duplicate final endpoint question")
        task = expected[task_id]
        if row.get("seed") != seed or row.get("sample_index") != 0 or any(
                row.get(k) != task[k] for k in ("prompt", "gold", "task", "operands_cents")):
            raise ValueError("Final response differs from frozen problem or seed identity")
        if type(row.get("truncated")) is not bool:
            raise ValueError("Truncation must be Boolean")
        fresh = SCORER.independent_score(row["text"], row["gold"], row["truncated"])
        if any(type(row.get(k)) is not bool or row[k] != fresh[k] for k in SCORER.BOOLEAN_FIELDS):
            raise ValueError("Final endpoint fails independent exact rescoring")
        selected[branch][task_id] = {k: fresh[k] for k in METRICS}
    if any(set(rs) != set(expected) for rs in selected.values()):
        raise ValueError("Missing final branch-question pair; no deletion or imputation is allowed")
    return selected


def compare_joint(endpoints, task_ids, left, right, metric):
    ids = sorted(task_ids)
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Question IDs must be unique and nonempty")
    if set(endpoints) != set(SEEDS):
        raise ValueError("Exactly the three prespecified seeds are required")
    differences = np.asarray([[int(endpoints[s][left][i][metric]) - int(endpoints[s][right][i][metric])
                               for s in SEEDS] for i in ids], dtype=float)
    result = joint_question_bootstrap(differences)
    result.update(left=left, right=right, metric=metric,
                  left_mean_rate=float(np.mean([endpoints[s][left][i][metric] for s in SEEDS for i in ids])),
                  right_mean_rate=float(np.mean([endpoints[s][right][i][metric] for s in SEEDS for i in ids])),
                  question_ids_sha256=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest())
    return result


def analyze(run, preparation):
    run = Path(run).resolve()
    manifest, config, splits = (read(run / name) for name in ("manifest.json", "config.json", "splits.json"))
    validate_design(config, manifest)
    preparation_provenance = verify_preparation(preparation, config)
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(canonical.encode()).hexdigest() != manifest.get("config_sha256"):
        raise ValueError("Run configuration hash mismatch")
    if sha(run / "splits.json") != manifest.get("split_sha256"):
        raise ValueError("Run split hash mismatch")
    if sha(run / "splits.json") != sha(Path(preparation) / "frozen/splits.json"):
        raise ValueError("Run problems differ from the frozen preparation")
    verify_scientific_sources(manifest, preparation)
    auditor = load_script("analyze_experiment")
    inventory, _, _ = auditor.audit(run)
    independent = SCORER.audit_run(run)
    if inventory["audit_status"] != "passed" or independent["status"] != "passed":
        raise ValueError("Full run inventory/lineage or independent scoring audit failed")
    expected = frozen_tasks(splits)
    endpoints = {}
    raw_hashes, hardware = {}, {}
    for seed in SEEDS:
        meta = read(run / f"seed_{seed}/model.json")
        if (meta.get("model_id") != config["model_id"] or meta.get("revision") != config["revision"] or
                not str(meta.get("device", "")).startswith("cuda") or meta.get("dtype") != "float32" or
                "T4" not in str(meta.get("gpu", ""))):
            raise ValueError("Recorded model or hardware differs from the fixed FP32 T4 study")
        hardware[str(seed)] = {k: meta.get(k) for k in ("device", "dtype", "gpu", "cuda", "packages")}
        path = run / f"seed_{seed}/evaluations.jsonl"
        raw_hashes[str(path.relative_to(run))] = sha(path)
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        endpoints[seed] = extract_endpoints(rows, expected, seed)
    primary = None
    joint, per_seed, diagnostics = [], [], []
    for task in TASKS:
        ids = sorted(i for i, r in expected.items() if r["task"] == task)
        for left, right in (("rollback", "continue"), ("rollback", "clean"), ("continue", "clean"), ("never_fixed", "clean"), ("random", "clean")):
            result = compare_joint(endpoints, ids, left, right, "strict_correct")
            result["task"] = task
            result["role"] = "primary" if task == TASKS[0] and (left, right) == ("rollback", "continue") else "exploratory_supporting"
            joint.append(result)
            if result["role"] == "primary":
                primary = result
        for metric in METRICS[1:]:
            result = compare_joint(endpoints, ids, "rollback", "continue", metric)
            result.update(task=task, role="exploratory_diagnostic")
            joint.append(result)
        for seed in SEEDS:
            a = {i: endpoints[seed]["rollback"][i]["strict_correct"] for i in ids}
            b = {i: endpoints[seed]["continue"][i]["strict_correct"] for i in ids}
            result = paired_seed_summary(a, b)
            result.update(seed=seed, task=task, left="rollback", right="continue", external_step=ENDPOINT,
                          role="secondary_holm_family_of_three" if task == TASKS[0] else "exploratory_unadjusted",
                          holm_adjusted_p=None)
            per_seed.append(result)
            for branch in BRANCHES:
                count = {metric: sum(endpoints[seed][branch][i][metric] for i in ids) for metric in METRICS}
                diagnostics.append({"seed": seed, "task": task, "branch": branch, "external_step": ENDPOINT,
                                    "questions": len(ids), **{f"{k}_count": v for k, v in count.items()},
                                    **{f"{k}_rate": v / len(ids) for k, v in count.items()}})
    secondary = [r for r in per_seed if r["task"] == TASKS[0]]
    for row, adjusted in zip(secondary, holm_adjust([r["exact_two_sided_mcnemar_p"] for r in secondary])):
        row["holm_adjusted_p"] = adjusted
    return {
        "status": "completed", "analysis_type": "prespecified_conditional_three_seed_endpoint",
        "external_preregistration_claimed": False, "model_calls": 0, "training_updates": 0,
        "run_id": run.name, "created_utc": datetime.now(timezone.utc).isoformat(),
        "primary": primary, "joint_endpoint_comparisons": joint, "per_seed_tests": per_seed,
        "branch_diagnostics": diagnostics, "endpoint_records_independently_rescored": len(expected) * len(SEEDS) * len(BRANCHES),
        "guarded_preparation": preparation_provenance, "inventory_and_lineage_audit": inventory["checks"],
        "independent_scoring_audit": independent,
        "input_sha256": {**{name: sha(run / name) for name in ("manifest.json", "config.json", "splits.json", "checksums.json")}, **raw_hashes},
        "analysis_source_sha256": {p.name: sha(p) for p in (Path(__file__), HERE / "audit_scoring_independent.py", HERE / "analyze_experiment.py")},
        "software": {"numpy": np.__version__, "scipy": scipy.__version__}, "recorded_model_hardware": hardware,
        "limits": [
            "The primary interval resamples 2,048 common question IDs, retaining all three fixed seed outcomes. It does not use 6,144 independent observations or estimate training-seed population uncertainty.",
            "The percentile bootstrap is an approximation under independent sampling of questions from the specified arithmetic generator. Its realized width and population coverage are not guaranteed.",
            "Zero-width empirical bootstrap intervals can arise from seedwise cancellation. They do not alone establish equivalence. The prespecified Hoeffding sensitivity interval remains nonzero under its independent-question assumption.",
            "No bootstrap tail-count p value, pooled McNemar test, automatic equivalence decision, or recovery-time declaration is produced.",
            "Holm adjustment covers only the three addition seed-specific McNemar tests. Subtraction, other contrasts and diagnostic intervals are exploratory without familywise coverage claims.",
            "Numerical correctness still requires a parseable numeric final line and no truncation; it relaxes the final answer marker requirement. It is not unrestricted semantic correctness.",
            "Higher endpoint accuracy after equal rollout rounds is not itself recovery, an equal-compute advantage, or evidence of capability regression before repair.",
            "A recovery interpretation separately requires documented pre-fault loss, clean-reference comparisons, complete trajectories and the declared recovery criterion. Screening and reliable-cohort results remain secondary.",
        ],
    }


def write_outputs(out, report):
    out.mkdir(parents=True, exist_ok=False)
    (out / "primary_analysis.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    for name, rows in (("per_seed_endpoint_tests.csv", report["per_seed_tests"]),
                       ("branch_diagnostics.csv", report["branch_diagnostics"])):
        with (out / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    p = report["primary"]
    sensitivity = [100 * x for x in p["hoeffding_95_sensitivity_interval"]]
    lines = ["# Conditional primary endpoint", "",
             f"Rollback minus verifier correction: {p['mean_difference_pp']:.3f} percentage points. The 95% question-bootstrap interval is [{p['percentile_95ci_pp'][0]:.3f}, {p['percentile_95ci_pp'][1]:.3f}] points.", "",
             f"The separate conservative 95% Hoeffding sensitivity interval is [{sensitivity[0]:.3f}, {sensitivity[1]:.3f}] percentage points under independent question sampling.", "",
             "This estimate averages the three prespecified trained seeds. The 2,048 common addition questions are resampled jointly across seeds. The interval concerns question sampling conditional on those trained policies.", "",
             f"Zero-width empirical interval: {p['zero_width_empirical_interval']}. Questions with exact cross-seed cancellation despite seedwise disagreement: {p['questions_with_exact_cross_seed_cancellation']}.", "",
             "The JSON includes the prespecified distribution-free sensitivity interval, all seed-specific counts and Holm-adjusted addition tests, exploratory subtraction results, exact numerical/format/truncation diagnostics and complete audit provenance.", "",
             "This endpoint comparison alone does not establish recovery, equivalence, a broad training-seed effect or an equal-compute advantage.", ""]
    (out / "PRIMARY_RESULTS.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "preparation", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run, preparation, out = (p.resolve() for p in (args.run, args.preparation, args.out))
    if any(out == source or source in out.parents for source in (run, preparation)):
        parser.error("Output must be outside the immutable run and preparation bundle")
    report = analyze(run, preparation)
    write_outputs(out, report)
    print(json.dumps({"status": "completed", "new_model_calls": 0, "output": str(out),
                      "primary_mean_difference_pp": report["primary"]["mean_difference_pp"]}, indent=2))


if __name__ == "__main__":
    main()
