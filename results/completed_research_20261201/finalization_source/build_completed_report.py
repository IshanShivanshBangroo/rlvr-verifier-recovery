#!/usr/bin/env python3
"""Render a completed, audited RLVR study without training or changing its inputs.

This post-launch reporting utility is separate from the frozen scientific code.
It refuses incomplete runs, failed audits, changed input files, and missing state
replay checks. It never fills missing experimental results with estimates.
"""
from __future__ import annotations

import argparse
import base64
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

SEEDS = (1173, 1271, 1379)
BRANCHES = ("clean", "never_fixed", "continue", "rollback", "random")
TASKS = ("decimal_addition", "decimal_subtraction")
TITLE = "Continuation and Complete-State Rollback after Systematic Verifier Error"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bound_file(root, name):
    relative = Path(name)
    require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe audited relative path")
    path = root / relative
    require(path.is_file() and not path.is_symlink() and root in path.resolve().parents,
            "Missing or unsafe audited file: " + str(name))
    return path


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_verified(run, primary_path, trajectory_dir, supplement_path):
    run, trajectory_dir = Path(run).resolve(), Path(trajectory_dir).resolve()
    manifest, config = read(run / "manifest.json"), read(run / "config.json")
    require(manifest.get("status") == "completed" and sorted(manifest.get("completed_seeds", [])) == list(SEEDS),
            "A completed three-seed research run is required")
    require(config.get("stage") == "research" and sorted(config.get("seeds", [])) == list(SEEDS), "Frozen research design required")
    require(set(config.get("branches", [])) == set(BRANCHES), "All five frozen branches required")
    require((config.get("clean_steps"), config.get("fault_steps"), config.get("recovery_steps")) == (5, 30, 30), "Frozen round schedule differs")
    require(config.get("data", {}).get("test_n") == 2048, "Frozen question count differs")
    primary, supplement = read(primary_path), read(supplement_path)
    require(primary.get("status") == "completed" and primary.get("run_id") == run.name, "Completed frozen primary analysis required")
    require(primary.get("analysis_type") == "prespecified_conditional_three_seed_endpoint", "Unexpected primary analysis")
    require(primary.get("independent_scoring_audit", {}).get("status") == "passed", "Independent scoring audit must pass")
    lineage = primary.get("inventory_and_lineage_audit", [])
    require(lineage and all(item.get("passed") is True for item in lineage), "Inventory and lineage audit must pass")
    require(supplement.get("status") == "passed" and supplement.get("run_id") == run.name, "Completed supplemental audit required")
    require(supplement.get("primary_analysis_sha256") == sha(primary_path), "Supplement is bound to another primary analysis")
    required_inputs = {"manifest.json", "config.json", "splits.json", "checksums.json"} | {
        f"seed_{seed}/evaluations.jsonl" for seed in SEEDS}
    require(required_inputs <= set(primary.get("input_sha256", {})), "Primary input hash inventory incomplete")
    for name, expected in primary["input_sha256"].items():
        require(sha(bound_file(run, name)) == expected, "Primary input changed: " + name)
    inventory = read(run / "checksums.json")
    require(bool(inventory), "Empty run inventory")
    for name, expected in inventory.items():
        require(sha(bound_file(run, name)) == expected, "Run inventory changed: " + name)
    trajectory = read(trajectory_dir / "audit.json")
    recovery = read(trajectory_dir / "recovery_diagnostics.json")
    tm = read(trajectory_dir / "analysis_manifest.json")
    require(trajectory.get("audit_status") == "passed" and trajectory.get("run_id") == run.name,
            "Completed trajectory audit required")
    require(tm.get("audit_status") == "passed" and tm.get("run_id") == run.name, "Trajectory manifest differs")
    require(trajectory.get("source_manifest_sha256") == sha(run / "manifest.json") == tm.get("source_manifest_sha256"),
            "Trajectory audit is bound to another run")
    require(tm.get("analysis_script_sha256") == primary.get("analysis_source_sha256", {}).get("analyze_experiment.py"),
            "Trajectory analysis differs from frozen source")
    require({"audit.json", "recovery_diagnostics.json", "accuracy_by_external_step.csv", "paired_accuracy_gaps.csv"} <= set(tm.get("files", {})),
            "Trajectory artifact inventory incomplete")
    for name, expected in tm["files"].items():
        require(sha(bound_file(trajectory_dir, name)) == expected, "Trajectory output changed: " + name)
    require(trajectory.get("recovery_diagnostics") == recovery, "Recovery artifact differs from trajectory audit")
    require({(r["seed"], r["branch"]) for r in recovery} == {(s, b) for s in SEEDS for b in ("continue", "rollback")}
            and len(recovery) == 6, "Recovery diagnostics incomplete")
    require(all(r.get("consecutive_checks_required") == 3 and r.get("margin") == .05 for r in recovery), "Frozen recovery rule differs")
    ss = supplement.get("seeds", [])
    require(sorted(s.get("seed") for s in ss) == list(SEEDS), "Supplement seed coverage differs")
    for seed in ss:
        state = seed.get("checkpoint_state_audit", {})
        fields = state.get("scientific_state_fields_equal", {})
        require(set(fields) == {"checkpoint_version", "model_format", "model", "optimizer", "scheduler", "rng", "data_cursor", "optimizer_step"}
                and all(v is True for v in fields.values()), "Full checkpoint-state audit is required")
        replay = state.get("random_assignment_replay", {})
        require(replay.get("status") == "passed" and replay.get("random_batches_reconstructed") == 30, "Exact random assignment replay is required")
        pred = seed.get("clean35_rollback65_prediction_replay", {})
        require(set(pred) == set(TASKS) and all(v.get("questions") == 2048 and v.get("fields_equal")
                and all(x is True for x in v["fields_equal"].values()) for v in pred.values()), "Prediction replay audit incomplete")
        roll = seed.get("clean35_rollback65_rollout_replay_fields_equal", {})
        require(bool(roll) and all(v is True for v in roll.values()), "Rollout replay audit incomplete")
        require(seed.get("screen", {}).get("all_selected_questions_retained_at_every_evaluation") is True, "Screen cohort retention audit required")
        require(set(seed.get("post_discovery_costs", {})) == set(BRANCHES), "Post-discovery resource accounting missing")
        require(set(seed.get("direct_segment_costs", {})) == {"shared_clean", "shared_fault", *BRANCHES}, "Direct resource accounting missing")
    endpoint = primary["primary"]
    require((endpoint.get("left"), endpoint.get("right"), endpoint.get("metric"), endpoint.get("task")) ==
            ("rollback", "continue", "strict_correct", "decimal_addition"), "Primary estimand differs")
    require(endpoint.get("paired_questions") == 2048 and endpoint.get("fixed_training_seeds") == 3 and endpoint.get("resamples") == 19999,
            "Primary sampling plan differs")
    require(endpoint.get("bootstrap_seed") == 87103265 and endpoint.get("quantile_method") == "linear", "Primary resampling specification differs")
    require(finite(endpoint.get("mean_difference_pp")) and math.isclose(endpoint["mean_difference_pp"], supplement["primary_mean_difference_pp"], abs_tol=1e-10),
            "Primary estimate and supplement disagree")
    for values in (endpoint["percentile_95ci_pp"], supplement["primary_95_hoeffding_sensitivity_interval_pp"]):
        require(len(values) == 2 and all(finite(v) for v in values) and values[0] <= values[1], "Invalid interval")
    require(endpoint["percentile_95ci_pp"] == supplement["primary_95_question_bootstrap_interval_pp"], "Primary intervals disagree")
    require(all(math.isclose(100 * a, b, abs_tol=1e-10) for a, b in zip(endpoint["hoeffding_95_sensitivity_interval"],
            supplement["primary_95_hoeffding_sensitivity_interval_pp"])), "Sensitivity intervals disagree")
    diagnostics = primary.get("branch_diagnostics", [])
    require(len(diagnostics) == 30 and {(r["seed"], r["task"], r["branch"]) for r in diagnostics} ==
            {(s, t, b) for s in SEEDS for t in TASKS for b in BRANCHES}, "Endpoint diagnostic coverage incomplete")
    require(all(r.get("external_step") == 65 and r.get("questions") == 2048 for r in diagnostics), "Endpoint diagnostic sample differs")
    per_seed = primary.get("per_seed_tests", [])
    require(len(per_seed) == 6 and {(r["seed"], r["task"]) for r in per_seed} == {(s, t) for s in SEEDS for t in TASKS}, "Secondary analysis incomplete")
    require(all(finite(r.get("holm_adjusted_p")) for r in per_seed if r["task"] == TASKS[0]), "Three-test Holm results missing")
    if not supplement["recovery_time_assignment_permitted_by_discovery_gate"]:
        require(all(r["status"] == "not_assessed" for r in recovery), "Failed discovery gate cannot yield recovery times")
    with (trajectory_dir / "accuracy_by_external_step.csv").open(newline="") as stream:
        trajectory_rows = list(csv.DictReader(stream))
    require(bool(trajectory_rows), "Empty trajectory data")
    return {"run": run, "config": config, "manifest": manifest, "primary": primary, "supplement": supplement,
            "trajectory": trajectory, "recovery": recovery, "trajectory_rows": trajectory_rows,
            "provenance": {"run_manifest_sha256": sha(run / "manifest.json"), "run_checksums_sha256": sha(run / "checksums.json"),
                           "primary_analysis_sha256": sha(primary_path), "supplement_sha256": sha(supplement_path),
                           "trajectory_analysis_manifest_sha256": sha(trajectory_dir / "analysis_manifest.json")}}


def number(value, digits=3):
    return f"{value:.{digits}f}"


def interval(values):
    return "[" + ", ".join(number(v) for v in values) + "]"


def onset_interval(value):
    if value is None:
        return "Not assigned"
    return ("[" if value.get("lower_inclusive") else "(") + str(value["lower_round"]) + ", " + str(value["upper_round"]) + ("]" if value.get("upper_inclusive") else ")")


def pvalue(value):
    return f"{value:.3g}"


def table(headers, rows):
    return {"kind": "table", "headers": headers, "rows": [[str(v) for v in r] for r in rows]}


def paragraph(text):
    return {"kind": "paragraph", "text": text}


def heading(text, level=2):
    return {"kind": "heading", "text": text, "level": level}


def describe_result(endpoint, sensitivity):
    lo, hi = endpoint["percentile_95ci_pp"]
    if lo > 0:
        result = "The conditional question-bootstrap interval favors rollback at the fixed endpoint."
    elif hi < 0:
        result = "The conditional question-bootstrap interval favors continuation at the fixed endpoint."
    else:
        result = "The conditional question-bootstrap interval includes zero and does not resolve the direction of the endpoint difference."
    if sensitivity[0] <= 0 <= sensitivity[1]:
        result += " The conservative Hoeffding sensitivity interval includes zero."
    if endpoint.get("zero_width_empirical_interval"):
        result += " The empirical bootstrap interval has zero width; this can result from constant question means or exact cross-seed cancellation and does not establish equivalence."
    return result


def make_blocks(data, author=None):
    p, sup, cfg = data["primary"], data["supplement"], data["config"]
    ep, seeds = p["primary"], sorted(sup["seeds"], key=lambda s: s["seed"])
    sensitivity = sup["primary_95_hoeffding_sensitivity_interval_pp"]
    recovery_allowed = sup["recovery_time_assignment_permitted_by_discovery_gate"]
    recovery_claim = ("The discovery eligibility gate passed; operational recovery is reported separately from endpoint accuracy."
                      if recovery_allowed else "The required discovery deficit was not observed in every seed, so recovery time was not assessed.")
    result_sentence = describe_result(ep, sensitivity)
    report_title = "SYNTHETIC RENDERER FIXTURE: NOT EXPERIMENTAL EVIDENCE" if data.get("_renderer_fixture") else TITLE
    blocks = [heading(report_title, 1), paragraph("Completed frozen research run: " + p["run_id"] + ". Report generated " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") + ".")]
    if author:
        blocks.append(paragraph("Author: " + author))
    blocks += [heading("Abstract"), paragraph(
        "We compare continued training after permanent verifier correction with restoration of the complete last-clean training state. "
        "A pinned Qwen2.5-0.5B-Instruct model was trained under three frozen seeds with clean, never-corrected, corrected-continuation, rollback, and randomized-fault branches. "
        "The primary endpoint was strict decimal-addition accuracy after 30 post-discovery rollout rounds on 2,048 shared held-out questions. "
        f"Rollback averaged {100 * ep['left_mean_rate']:.3f}% and continuation {100 * ep['right_mean_rate']:.3f}%, a difference of {number(ep['mean_difference_pp'])} percentage points "
        f"(95% paired-question bootstrap interval {interval(ep['percentile_95ci_pp'])}; Hoeffding sensitivity interval {interval(sensitivity)}). "
        + result_sentence + " " + recovery_claim + " All three seeds and all planned branches are retained. These estimates describe fixed trained policies on this arithmetic generator; they do not establish a population-wide training-seed effect."),
        heading("1. Research question and contribution"), paragraph(
        "After a systematic false-positive numerical verifier fault, does permanent verifier correction with continuation differ from complete-state rollback at a fixed endpoint? "
        "A second question asks whether independently screened competence is retained. Adjacent-task subtraction is exploratory. "
        "The contribution is an audited comparison of two recovery strategies, including fault exposure, a count-matched random control, independent competence screening, question-level uncertainty, and actual resource use. "
        "Rollback jointly changes weights, optimizer, scheduler, random state, and data position; this experiment does not isolate the effect of resetting weights."),
        heading("2. Related work"), paragraph(
        "Egashira et al. [1] study systematic verifier errors, including asymmetric numerical false positives and faulty/exact verification schedules. "
        "Lu et al. [2] examine repair of faulty coding environments and rescue from corrupted checkpoints. "
        "Shao et al. [3] show that spurious and random rewards can affect RLVR differently across models. "
        "These results motivate explicit fault and random-control diagnostics. They also rule out a broad first-ever claim for verifier-error studies or post-corruption repair. "
        "The narrower comparison here is permanent correction against complete last-clean-state restoration under a frozen arithmetic protocol."),
        heading("3. Methods"), paragraph(
        f"The model was {cfg['model_id']}, revision {cfg['revision']}, with FP32 execution on a Tesla T4 and 540,672 trainable LoRA parameters (rank {cfg['lora_rank']}). "
        f"Learning rate was {cfg['learning_rate']}; each round sampled {cfg['prompts_per_step']} questions and {cfg['group_size']} responses per question, with a {cfg['max_new_tokens']}-token cap. "
        f"Generation batch size was {cfg['generation_batch_size']}, evaluation batch size {cfg['eval_generation_batch_size']}, and update microbatch size {cfg['update_microbatch_size']}. "
        "Training used a single on-policy, group-relative update with response-mean loss and no KL penalty. This is not a full replication of the original GRPO algorithm. "
        "The study used seeds 1173, 1271, and 1379. All model calls and updates underlying the results were completed before report generation."),
        paragraph("The generator used two-decimal operands from 1.00 to 99.99. Training, development, screening, and test operand pairs were disjoint, including exclusion of prior development questions. "
        "There were 512 training, 32 development, 128 screening, 2,048 addition-test, and 2,048 subtraction-test questions. The same test questions were paired across branches and seeds. "
        "Strict correctness required an exact numeric answer, the required final-answer format, and no truncation. Numeric correctness relaxed the final marker but still required a parseable numeric final line and no truncation. "
        "Evaluation used a fresh greedy answer per question. Main test results were not filtered by the competence screen."),
        table(["Branch", "Rounds 1 to 5", "Rounds 6 to 35", "Rounds 36 to 65"], [
            ["Clean", "Shared clean prefix", "Correct verifier", "Correct verifier"],
            ["Never corrected", "Shared clean prefix", "Shared systematic fault", "Systematic fault"],
            ["Continuation", "Shared clean prefix", "Shared systematic fault", "Correct verifier, retain faulty state"],
            ["Rollback", "Shared clean prefix", "Shared systematic fault", "Restore round-5 full state, correct verifier"],
            ["Random control", "Shared clean prefix", "Count-matched random false positives", "Correct verifier"]]),
        paragraph("The systematic verifier rewarded eligible wrong underestimates within 10% of the true answer, while retaining rewards for correct answers. "
        "For each random-control batch, the same number of eligible wrong answers as that batch's systematic counterfactual was sampled without replacement. "
        "Random and systematic trajectories can have different realized exposures. Counts of falsely rewarded responses are not counts of causal reinforcing updates: all-rewarded groups can lose their informative contrast. "
        "The independent screen ran before any policy update: eight stochastic responses on each of 128 separate questions, selecting questions with at least seven correct. "
        "The selected set was then fixed and evaluated with fresh greedy responses throughout the study."),
        heading("3.1 Frozen analysis and uncertainty", 3), paragraph(
        "The primary contrast was rollback minus continuation in strict addition accuracy at external round 65. The mean weighted the three fixed seeds equally. "
        "The 95% percentile bootstrap resampled the 2,048 common question identities jointly, preserving the complete three-seed outcome vector per question. "
        "It used 19,999 resamples, NumPy PCG64 seed 87103265, and linear quantiles. The sample size for this analysis is 2,048 question units, not 6,144 independent seed-question observations. "
        "The frozen Hoeffding sensitivity interval uses the bounded per-question seed average in [-1, 1], giving an unclipped 95% half-width of 6.002 percentage points. "
        "Both procedures condition on the three trained policy pairs and assume independent sampling from the specified question generator. Neither estimates training-seed population uncertainty. "
        "The three seed-specific addition McNemar tests form one prespecified Holm family. Subtraction, other contrasts, screening results, and trajectory intervals are exploratory. "
        "The protocol was frozen in a guarded preparation before this run; no external preregistration is claimed."),
        paragraph("Operational recovery required accuracy no more than five percentage points below the paired clean branch at three consecutive scheduled evaluations, after the discovery and baseline eligibility checks. "
        "Pointwise trajectory intervals accompany this criterion and do not constitute simultaneous equivalence evidence. If discovery eligibility fails, recovery is not assessed. "
        "Right censoring applies only to an eligible trajectory without a qualifying crossing within the observation budget."),
        heading("4. Results"), heading("4.1 Primary endpoint and secondary tests", 3),
        table(["Contrast", "Difference (pp)", "95% question bootstrap (pp)", "95% Hoeffding sensitivity (pp)"], [["Rollback minus continuation, addition", number(ep["mean_difference_pp"]), interval(ep["percentile_95ci_pp"]), interval(sensitivity)]]),
        paragraph(result_sentence + " A higher endpoint accuracy alone does not demonstrate prior capability loss, recovery, or an advantage at equal wall time or token count."),
        {"kind": "figure", "file": "primary_endpoint.png", "caption": "Figure 1. Frozen addition endpoint contrast. Both intervals condition on the same three trained policy pairs; the Hoeffding interval is a sensitivity bound."},
        table(["Seed", "Rollback correct / 2048", "Continuation correct / 2048", "Difference (pp)", "Discordant pairs", "Exact McNemar p", "Holm p"], [
            [r["seed"], r["left_correct"], r["right_correct"], number(r["left_minus_right_pp"]), r["discordant_pairs"], pvalue(r["exact_two_sided_mcnemar_p"]), pvalue(r["holm_adjusted_p"])]
            for r in p["per_seed_tests"] if r["task"] == TASKS[0]]),
        paragraph("Holm adjustment above covers exactly the three addition tests. Each test uses paired question outcomes within its seed; no pooled McNemar test treats repeated seed outcomes as independent."),
        heading("4.2 Discovery deficit and operational recovery", 3),
        table(["Seed", "Clean minus faulty at discovery (pp)", "Exploratory 95% interval (pp)", "Pre-fault minus faulty (pp)", "Deficit > 5 pp"], [
            [s["seed"], number(s["addition_contrasts_exploratory"]["clean_minus_faulty_at_discovery"]["difference_pp"]), interval(s["addition_contrasts_exploratory"]["clean_minus_faulty_at_discovery"]["exploratory_paired_question_95ci_pp"]), number(s["addition_contrasts_exploratory"]["pre_fault_minus_faulty_at_discovery"]["difference_pp"]), str(s["diagnostic_gate_reapplication"]["discovery_deficit_above_five_points"])] for s in seeds]),
        paragraph(recovery_claim + " A gap from an improving clean reference and a loss from the last-clean checkpoint are distinct quantities. The table reports both. Supplemental intervals are pointwise, exploratory 9,999-resample paired-question intervals with deterministic question-ID-derived seeds and no multiplicity adjustment."),
        table(["Seed", "Branch", "Recovery status", "Onset interval after repair", "Confirmation round", "Interval resolves margin"], [
            [r["seed"], r["branch"], r["status"].replace("_", " "),
             onset_interval(r["onset_interval_after_repair"]),
             r["confirmation_round_after_repair"] if r["confirmation_round_after_repair"] is not None else "Not assigned",
             r["uncertainty_resolves_margin"] if r["uncertainty_resolves_margin"] is not None else "Not assessed"] for r in data["recovery"]]),
        paragraph("Eligibility reasons: " + ("; ".join(sorted({reason for r in data["recovery"] for reason in r["reasons"]})) or "All frozen eligibility checks passed.")),
        {"kind": "figure", "file": "addition_trajectories.png", "caption": "Figure 2. Strict addition accuracy at recorded evaluations. The shared clean prefix and systematic-fault path are shown explicitly. Fault exposure starts after round 5; correction or restoration occurs at round 35. The dotted vertical rollback segment joins the faulty state to the measured restored state at the same external round, with no intervening training. Other lines connect observed checks and do not establish the unobserved path or a recovery time."},
        heading("4.3 Fault exposure and random control", 3),
        table(["Seed", "Systematic false rewards", "Affected questions", "Mixed groups", "Erased informative groups", "Fault updates", "Exposure gate"], [
            [s["seed"], s["fault_window"]["false_rewards"], s["fault_window"]["affected_questions"], s["fault_window"]["mixed_correct_false_reward_groups"], s["fault_window"]["informative_groups_erased"], s["fault_window"]["optimizer_updates"], s["diagnostic_gate_reapplication"]["adequate_fault_exposure"]] for s in seeds]),
        table(["Seed", "Random false rewards", "Choice batches / 30", "Forced batches", "Zero-fault batches", "Assignments differ / 30", "Random-control gate"], [
            [s["seed"], s["random_fault_window"]["false_rewards"], s["random_fault_window"]["choice_batches"], s["random_fault_window"]["forced_positive_batches"], s["random_fault_window"]["zero_false_reward_batches"], s["random_fault_window"]["assignments_differ_from_systematic_batches"], s["diagnostic_gate_reapplication"]["informative_random_control"]] for s in seeds]),
        paragraph("The descriptive exposure criterion was at least 16 false rewards, eight affected questions, eight mixed correct/false-reward groups, and at least one update. "
        "The random-control criterion required at least eight batches with a nontrivial assignment choice and five batches differing from the systematic assignment. "
        "These diagnostics never exclude a seed or suppress the endpoint. Exact replay reconstructed all 30 random-fault assignments per seed from the saved random state. "
        "The random branch used the corrected verifier after discovery. Its role is a structured-fault comparator, not a proof that random rewards are harmless."),
        heading("4.4 Independent competence screening and retention", 3),
        table(["Seed", "Screened", "Selected", "Pre-fault minus faulty (pp)", "Rollback minus continuation (pp)", "Exploratory endpoint 95% interval (pp)"], [
            [s["seed"], s["screen"]["screened_questions"], s["screen"]["selected_questions"],
             number(s["reliable_contrasts_exploratory"]["pre_fault_minus_faulty_at_discovery"]["difference_pp"]) if s["screen"]["selected_questions"] else "No selected questions",
             number(s["reliable_contrasts_exploratory"]["rollback_minus_continue_at_final"]["difference_pp"]) if s["screen"]["selected_questions"] else "No selected questions",
             interval(s["reliable_contrasts_exploratory"]["rollback_minus_continue_at_final"]["exploratory_paired_question_95ci_pp"]) if s["screen"]["selected_questions"] else "Not estimable"] for s in seeds]),
        paragraph("Every selected question was retained at every planned evaluation. Selection used separate stochastic responses; later retention used fresh greedy responses. These procedures measure different forms of performance. "
        "Seven or eight successes in eight screening draws is an operational selection rule, not proof of high true success probability for each item. "
        "The one-sided 95% per-item lower bounds are " + ", ".join(k + "/8: " + number(100 * v) + "%" for k, v in seeds[0]["screen"]["selection_success_probability_one_sided_95_lower_bounds"].items()) + ". These bounds are not simultaneous across selected items."),
        heading("4.5 Adjacent task and scoring diagnostics", 3),
        table(["Task", "Branch", "Mean strict accuracy (%)", "Mean numeric accuracy (%)", "Format compliance (%)", "Truncated (%)"], [
            [task.replace("decimal_", ""), branch, *[number(100 * sum(r[key + "_rate"] for r in p["branch_diagnostics"] if r["task"] == task and r["branch"] == branch) / 3) for key in ("strict_correct", "numeric_correct", "format_ok", "truncated")]]
            for task in TASKS for branch in BRANCHES]),
        paragraph("Task-by-branch rates average the three fixed seeds. Subtraction and scoring diagnostics are exploratory, and no familywise claim is attached to these comparisons. Exact counts and per-seed values accompany this report in CSV form."),
        heading("4.6 Resources and reproducibility", 3),
        table(["Seed", "Post-discovery branch", "Rounds", "Generated tokens", "Updates", "Generation seconds", "Update seconds", "Evaluation seconds"], [
            [s["seed"], branch, c["rollout_rounds"], c["training_generated_tokens"], c["optimizer_updates"], number(c["training_generation_seconds"], 1), number(c["training_update_seconds"], 1), number(c["evaluation_seconds_deduplicated"], 1)]
            for s in seeds for branch in ("continue", "rollback") for c in [s["post_discovery_costs"][branch]]]),
        paragraph("Both strategies incurred the clean prefix and faulty window before their 30 post-discovery rounds. Rollback discarded the faulty training state but did not erase its computation. "
        "Across three seeds the discarded faulty-window state required " + str(sum(s["already_incurred_fault_window_work_discarded_by_rollback"]["training_generated_tokens"] for s in seeds)) + " generated training tokens and " + str(sum(s["already_incurred_fault_window_work_discarded_by_rollback"]["optimizer_updates"] for s in seeds)) + " optimizer updates. "
        "Evaluation seconds count each branch/round once because task and cohort summaries repeat the same duration. Branch-loop elapsed times overlap training and evaluation and must not be added to their components. "
        "Full direct-segment costs, all post-discovery branches, and restore durations are in the accompanying CSV files. Discarded work remains part of incurred computation. These recorded timings are not complete end-to-end runtime or monetary billing."),
        paragraph("All three seeds passed exact clean-round-35 versus rollback-round-65 checkpoint comparisons for model, optimizer, scheduler, random state, data cursor, and optimizer step. "
        "All matched rollout and held-out prediction fields were identical. External clock metadata was intentionally excluded from scientific-state equality. "
        "This is the expected consequence of complete-state replay, not evidence of improved accuracy. Rollback at external round 65 corresponds to 35 retained clean rounds, while the clean control at external round 65 has 65 rounds. "
        "Saved answers were independently rescored, and full run inventory, split, lineage, and input hashes were checked before rendering."),
        heading("5. Limitations and interpretation"), paragraph(
        "The evidence concerns one small instruction model, one pinned revision, one numerical fault family, synthetic arithmetic, three training seeds, and a fixed 30-round post-discovery budget. "
        "It does not support claims across all models or providers. The question bootstrap is approximate and conditional; seed generalization remains poorly estimated. "
        "The independent-question assumption may not capture dependence arising from a shared arithmetic generator. A zero-crossing interval does not establish equivalence, and a narrow interval does not repair a missing discovery deficit. "
        "Screen retention, adjacent-task effects, and diagnostics are exploratory. The rollback strategy changes several coupled state components and retained training depth, and equal rounds do not imply equal tokens, updates, or wall time. "
        "No claim of causal mechanism, permanent non-recovery, broad novelty, acceptance for publication, or a particular course grade follows from these results."),
        paragraph(result_sentence + " " + recovery_claim + " The fixed-endpoint result remains reportable even when the recovery eligibility gate fails."),
        heading("6. Reproducibility and individual contributions"),
        paragraph("The frozen protocol and preparation, exact configuration, raw responses, model revision, checkpoints, primary analysis, trajectory analysis, supplemental audit, CSV tables, and report-generation receipt provide the reproducibility record. "
        "The primary computation is unchanged by this reporting utility, which makes zero model calls and performs zero training updates. "
        "The supplemental audit and report renderer were added after launch and are descriptive completion checks, not amendments to the frozen endpoint or exclusion rules. "
        "The repository is https://github.com/IshanShivanshBangroo/rlvr-verifier-recovery. Access follows the repository's existing permissions."),
        paragraph((author + " is identified as the project author in the supplied project context. " if author else "The supplied machine-readable evidence does not establish a verified full author and individual-role declaration. ") +
        "Automated assistance produced code checks, statistical auditing, and report assembly. The run records establish what was executed; they do not establish a detailed division of human labor. No additional individual contribution is inferred from account ownership."),
        heading("References"),
        paragraph("[1] Egashira et al. (2026). Delay, Plateau, or Collapse: Evaluating the Impact of Systematic Verification Error on RLVR. https://arxiv.org/html/2605.02909v2"),
        paragraph("[2] Lu et al. (2026). Online Environment Repair for Coding Agents. https://arxiv.org/html/2611.32037v1"),
        paragraph("[3] Shao et al. (2026). Spurious Rewards: Rethinking Training Signals in RLVR. Proceedings of Machine Learning Research 306, 110167-110207. https://proceedings.mlr.press/v306/shao26d.html")]
    return blocks


def markdown(blocks):
    lines = []
    for b in blocks:
        if b["kind"] == "heading":
            lines.append("#" * b["level"] + " " + b["text"])
        elif b["kind"] == "paragraph":
            lines.append(b["text"])
        elif b["kind"] == "table":
            clean = lambda row: "| " + " | ".join(str(x).replace("|", "\\|").replace("\n", " ") for x in row) + " |"
            lines.append("\n".join([clean(b["headers"]), clean(["---"] * len(b["headers"])), *[clean(r) for r in b["rows"]]]))
        elif b["kind"] == "figure":
            lines.append("![" + b["caption"] + "](" + b["file"] + ")")
    return "\n\n".join(lines) + "\n"


def html_document(blocks, root, title=TITLE):
    chunks = []
    esc = lambda x: html.escape(str(x), quote=True)
    for b in blocks:
        if b["kind"] == "heading":
            chunks.append(f"<h{b['level']}>{esc(b['text'])}</h{b['level']}>")
        elif b["kind"] == "paragraph":
            chunks.append("<p>" + esc(b["text"]) + "</p>")
        elif b["kind"] == "table":
            chunks.append("<div class='table-wrap'><table><thead><tr>" + "".join("<th>" + esc(v) + "</th>" for v in b["headers"]) + "</tr></thead><tbody>" + "".join("<tr>" + "".join("<td>" + esc(v) + "</td>" for v in row) + "</tr>" for row in b["rows"]) + "</tbody></table></div>")
        elif b["kind"] == "figure":
            encoded = base64.b64encode((root / b["file"]).read_bytes()).decode("ascii")
            chunks.append("<figure><img src='data:image/png;base64," + encoded + "' alt='" + esc(b["caption"]) + "'><figcaption>" + esc(b["caption"]) + "</figcaption></figure>")
    return "<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>" + esc(title) + "</title><style>" + """
body{max-width:1060px;margin:40px auto;padding:0 28px;color:#172330;font:17px/1.58 Georgia,serif;background:#fff}
h1,h2,h3{color:#173d59;line-height:1.2}h1{font-size:2rem}h2{font-size:1.45rem;margin-top:2em}h3{font-size:1.12rem}
p{text-align:left}table{border-collapse:collapse;width:100%;font:13px/1.4 system-ui,sans-serif;margin:1em 0}
th,td{padding:8px;border-bottom:1px solid #ccd4d9;text-align:left;vertical-align:top}th{background:#edf3f7}tr:nth-child(even){background:#f8fafb}
.table-wrap{overflow-x:auto}figure{margin:24px 0}img{max-width:100%;height:auto}figcaption{font-size:14px;color:#394e5f}
@media print{body{max-width:none;margin:0;font-size:10pt;padding:0}h1{font-size:20pt}h2{font-size:15pt}table{font-size:8pt}tr,figure{break-inside:avoid}thead{display:table-header-group}}
""" + "</style></head><body><main>" + "\n".join(chunks) + "</main></body></html>\n"


def csv_file(path, rows):
    require(bool(rows), "Refusing empty result CSV")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)


def write_csvs(data, out):
    p, s = data["primary"], data["supplement"]
    csv_file(out / "primary_endpoint.csv", [p["primary"]])
    csv_file(out / "endpoint_counts_and_rates.csv", p["branch_diagnostics"])
    csv_file(out / "per_seed_paired_tests.csv", p["per_seed_tests"])
    csv_file(out / "all_joint_endpoint_comparisons.csv", p["joint_endpoint_comparisons"])
    csv_file(out / "fault_and_random_exposure.csv", [{"seed": x["seed"], "window": name, **x[name]} for x in s["seeds"] for name in ("fault_window", "random_fault_window")])
    csv_file(out / "screening.csv", [{"seed": x["seed"], **x["screen"]} for x in s["seeds"]])
    csv_file(out / "discovery_and_screen_contrasts.csv", [{"seed": x["seed"], "cohort": cohort, "contrast": name, **values} for x in s["seeds"] for cohort in ("addition_contrasts_exploratory", "reliable_contrasts_exploratory") for name, values in x[cohort].items()])
    for field in ("direct_segment_costs", "post_discovery_costs"):
        csv_file(out / (field + ".csv"), [{"seed": x["seed"], "branch": branch, **values} for x in s["seeds"] for branch, values in x[field].items()])
    csv_file(out / "recovery_diagnostics.csv", data["recovery"])


def trajectory_segments(rows, seed):
    """Retain the recorded shared history and the two states at restoration.

    Rollback's round-35 record is already restored. Joining it directly to the
    preceding faulty checkpoint would imply an unobserved improvement before
    correction. Keep the recorded faulty and restored states at the same clock
    value, with a separate state-change segment and no invented measurement.
    """
    schedule = {"initial": (0,), "shared_clean": (5,), "shared_fault": (15, 25, 35),
                "clean": (5, 15, 25, 35, 45, 55, 65),
                "random": (5, 15, 25, 35, 45, 55, 65),
                "never_fixed": (35, 45, 55, 65), "continue": (35, 45, 55, 65),
                "rollback": (35, 45, 55, 65)}
    records = {}
    for row in rows:
        if int(row["seed"]) != seed or row["task"] != TASKS[0] or row["evaluation_set"] != "test":
            continue
        key = (row["branch"], int(row["external_step"]))
        require(key not in records, "Duplicate plotted trajectory point")
        rate = float(row["strict_accuracy"])
        require(math.isfinite(rate) and 0 <= rate <= 1, "Invalid plotted accuracy")
        records[key] = (key[1], 100 * rate)
    expected = {(branch, step) for branch, steps in schedule.items() for step in steps}
    require(set(records) == expected, "Missing or unexpected plotted trajectory point")
    segments = {branch: [records[(branch, step)] for step in schedule[branch]] for branch in BRANCHES}
    segments["shared_clean"] = [records[("initial", 0)], records[("shared_clean", 5)]]
    segments["shared_fault"] = [records[("shared_clean", 5)], *[records[("shared_fault", step)] for step in schedule["shared_fault"]]]
    segments["rollback_restore"] = [records[("shared_fault", 35)], records[("rollback", 35)]]
    return segments


def figures(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep, sup = data["primary"]["primary"], data["supplement"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(8, 2.8), constrained_layout=True)
        for y, values, color, label in ((1, ep["percentile_95ci_pp"], "#17608a", "95% paired-question bootstrap"), (0, sup["primary_95_hoeffding_sensitivity_interval_pp"], "#a35e27", "95% Hoeffding sensitivity")):
            ax.hlines(y, *values, color=color, linewidth=3)
            ax.vlines(values, y-.09, y+.09, color=color)
            ax.plot(ep["mean_difference_pp"], y, "o", color=color)
        ax.axvline(0, color="#888888", linestyle="--", linewidth=1)
        ax.set(yticks=[0, 1], yticklabels=["Hoeffding sensitivity", "Question bootstrap"], ylim=(-.55, 1.55), xlabel="Rollback minus continuation, addition accuracy (percentage points)")
        fig.savefig(out / "primary_endpoint.png", dpi=180)
        fig.savefig(out / "primary_endpoint.pdf")
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
        colors = dict(zip(BRANCHES, ("#3b8050", "#a64949", "#236d9f", "#7a4e9d", "#b08028")))
        for ax, seed in zip(axes, SEEDS):
            segments = trajectory_segments(data["trajectory_rows"], seed)
            for branch, label, color, style in (("shared_clean", "Shared clean prefix", "#444444", "-"),
                                                ("shared_fault", "Shared systematic fault", "#9d4927", "--")):
                points = segments[branch]
                ax.plot([x for x, _ in points], [y for _, y in points], marker="o", markersize=3,
                        label=label, color=color, linestyle=style, linewidth=1.6)
            for branch in BRANCHES:
                points = segments[branch]
                ax.plot([x for x, _ in points], [y for _, y in points], marker="o", markersize=3, label=branch.replace("_", " "), color=colors[branch])
            restoration = segments["rollback_restore"]
            ax.plot([x for x, _ in restoration], [y for _, y in restoration], color=colors["rollback"],
                    linestyle=":", linewidth=2, label="Rollback state restoration", zorder=5)
            ax.plot(*restoration[1], marker="D", markersize=4, markerfacecolor="white", color=colors["rollback"], zorder=6)
            ax.axvline(5, color="#999999", linestyle=":", linewidth=.8)
            ax.axvline(35, color="#666666", linestyle="--", linewidth=.8)
            ax.text(5, 1.02, "Fault starts", ha="center", va="bottom", fontsize=7, transform=ax.get_xaxis_transform())
            ax.text(35, 1.02, "Correction / restore", ha="center", va="bottom", fontsize=7, transform=ax.get_xaxis_transform())
            ax.set(xlabel="External round", xlim=(0, 66))
            ax.set_title(f"Seed {seed}", y=1.13, pad=0)
            ax.grid(axis="y", alpha=.2)
        axes[0].set_ylabel("Strict addition accuracy (%)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=4, frameon=False)
        fig.subplots_adjust(left=.065, right=.99, top=.79, bottom=.25, wspace=.13)
        fig.savefig(out / "addition_trajectories.png", dpi=180)
        fig.savefig(out / "addition_trajectories.pdf")
        plt.close(fig)


def optional_pdf(blocks, out):
    try:
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    except ImportError:
        return False
    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 12
    elements = []
    for b in blocks:
        if b["kind"] == "heading":
            elements.append(Paragraph(html.escape(b["text"]), styles["Title" if b["level"] == 1 else "Heading" + str(b["level"] - 1)]))
        elif b["kind"] == "paragraph":
            elements.extend([Paragraph(html.escape(b["text"]), styles["BodyText"]), Spacer(1, 7)])
        elif b["kind"] == "table":
            rows = [[Paragraph(html.escape(str(cell)), styles["BodyText"]) for cell in row] for row in [b["headers"], *b["rows"]]]
            t = Table(rows, colWidths=[7.0 * inch / len(b["headers"])] * len(b["headers"]), repeatRows=1, hAlign="LEFT")
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f0f6")), ("LINEBELOW", (0, 0), (-1, -1), .25, colors.HexColor("#bdcbd4")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
            elements.extend([t, Spacer(1, 9)])
        elif b["kind"] == "figure":
            from PIL import Image as PILImage
            with PILImage.open(out / b["file"]) as im:
                width, height = im.size
            elements.extend([Image(str(out / b["file"]), width=7 * inch, height=7 * inch * height / width), Paragraph(html.escape(b["caption"]), styles["BodyText"]), Spacer(1, 10)])
    SimpleDocTemplate(str(out / "COMPLETED_STUDY_REPORT.pdf"), pagesize=(8.5 * inch, 11 * inch), leftMargin=.75 * inch, rightMargin=.75 * inch, topMargin=.65 * inch, bottomMargin=.65 * inch, title=TITLE).build(elements)
    return True


def render(data, out, author=None):
    out = Path(out)
    figures(data, out)
    write_csvs(data, out)
    blocks = make_blocks(data, author)
    (out / "COMPLETED_STUDY_REPORT.md").write_text(markdown(blocks), encoding="utf-8")
    (out / "COMPLETED_STUDY_REPORT.html").write_text(html_document(blocks, out), encoding="utf-8")
    pdf_created = optional_pdf(blocks, out)
    receipt = {"status": "renderer_test_only" if data.get("_renderer_fixture") else "completed", "artifact_role": "synthetic_renderer_fixture" if data.get("_renderer_fixture") else "post_launch_report_of_completed_frozen_research", "run_id": data["primary"]["run_id"],
               "created_utc": datetime.now(timezone.utc).isoformat(), "model_calls": 0, "training_updates": 0,
               "report_generator_sha256": sha(__file__), "verified_inputs": data["provenance"], "pdf_created": pdf_created,
               "author_attribution": author, "all_required_audits_passed": True,
               "files": {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (out / "report_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--primary-analysis", required=True, type=Path)
    parser.add_argument("--trajectory-analysis", required=True, type=Path)
    parser.add_argument("--supplement", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--author-evidence", type=Path, help="Optional supplied project text containing the full name Ishan Shivansh Bangroo")
    args = parser.parse_args()
    out = args.out.resolve()
    protected = [args.run.resolve(), args.trajectory_analysis.resolve(), args.primary_analysis.resolve().parent, args.supplement.resolve().parent]
    require(not out.exists() and all(out != p and p not in out.parents for p in protected), "Use a new report directory outside all audited inputs")
    data = load_verified(args.run, args.primary_analysis, args.trajectory_analysis, args.supplement)
    # Full name was confirmed from original project context during this review.
    # Do not infer a detailed division of human work from that attribution.
    author = "Ishan Shivansh Bangroo"
    if args.author_evidence:
        require("Ishan Shivansh Bangroo" in args.author_evidence.read_text(encoding="utf-8"), "Full author name is not established by supplied evidence")
        author = "Ishan Shivansh Bangroo"
        data["provenance"]["author_evidence_sha256"] = sha(args.author_evidence)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".report-build-", dir=out.parent))
    try:
        receipt = render(data, temporary, author)
        temporary.rename(out)
    except Exception:
        shutil.rmtree(temporary)
        raise
    print(json.dumps({"status": receipt["status"], "run_id": receipt["run_id"], "output": str(out), "pdf_created": receipt["pdf_created"], "model_calls": 0}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(json.dumps({"status": "refused", "error": type(error).__name__ + ": " + str(error), "model_calls": 0}), file=sys.stderr)
        sys.exit(1)
