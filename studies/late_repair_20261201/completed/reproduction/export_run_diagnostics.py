#!/usr/bin/env python3
"""Export descriptive late-repair diagnostics from completed, audited records.

No model imports, generation, training, resampling, or changes to run inputs.
Both tables are derived after the run and are exploratory. Example:

python export_run_diagnostics.py --run /content/rlvr-late-repair-run \
  --audit /content/rlvr-late-repair-analysis/independent_audit.json \
  --out /content/rlvr-late-repair-diagnostics
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

SEEDS = (1173, 1271, 1379)
BRANCHES = ("clean", "never_fixed", "continue", "rollback")
SCHEDULE = (0, 10, 20, 30)
ROLE = "derived_postrun_exploratory"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with Path(path).open() as stream:
        for number, line in enumerate(stream, 1):
            require(bool(line.strip()), f"Blank record at {path}:{number}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{number}") from exc
            require(isinstance(row, dict), f"Non-object record at {path}:{number}")
            yield row


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, f"Invalid integer {label}")
    return value


def nonnegative(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            f"Invalid nonnegative value {label}")
    return value


def write_csv(path, table):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def export(run, audit_path, out):
    run, audit_path, out = map(lambda p: Path(p).resolve(), (run, audit_path, out))
    require(run.is_dir(), "Run directory does not exist")
    require(not out.exists(), "Use a new output directory; existing outputs are not overwritten")
    require(out != run and run not in out.parents and out not in run.parents,
            "Diagnostic output must be outside the run")
    tracked = {}

    def track(path):
        path = Path(path)
        require(path.is_file() and not path.is_symlink(), f"Missing or linked input {path}")
        tracked[str(path)] = digest(path)
        return path

    def read(name):
        return json.loads(track(run / name).read_text())

    manifest, frozen, config, resume = (read(name) for name in
        ("manifest.json", "FREEZE.json", "study_config.json", "resume.json"))
    audit = json.loads(track(audit_path).read_text())
    expected = {f"{seed}/{branch}" for seed in SEEDS for branch in BRANCHES}
    for name, state in (("manifest", manifest), ("resume", resume)):
        require(state.get("status") == "completed", f"{name} is not completed")
        completed = state.get("completed_branches", [])
        require(len(completed) == 12 and set(completed) == expected,
                f"{name} lacks exactly the twelve expected branches")
        require(state.get("freeze_sha256") == tracked[str(run / "FREEZE.json")],
                f"{name} is not bound to this freeze")
    require(manifest.get("original_inputs_modified") is False, "Original-input state is not verified")
    require(config.get("study") == "late_repair_followup_20261201", "Different study")
    for key, value in (("seeds", list(SEEDS)), ("branches", list(BRANCHES)),
                       ("rounds", 30), ("heldout_per_task", 2048),
                       ("evaluation_rounds_addition", list(SCHEDULE)),
                       ("evaluation_rounds_subtraction", [0, 30])):
        require(config.get(key) == value, f"Unexpected frozen configuration {key}")
    base = config["original_training_config"]
    require(base["prompts_per_step"] == 8 and base["group_size"] == 8,
            "This exporter requires the declared 8 by 8 training groups")
    for name, key in (("study_config.json", "config_sha256"),
                      ("holdout.json", "holdout_sha256"),
                      ("excluded_operand_pairs.json", "excluded_pairs_sha256")):
        require(digest(track(run / name)) == frozen.get(key), f"Frozen input differs: {name}")
    for name, want in frozen["followup_source_hashes"].items():
        path = run / "source_bundle" / name
        require(path.resolve().is_relative_to(run / "source_bundle"), "Unsafe frozen source path")
        require(digest(track(path)) == want, f"Frozen source differs: {name}")
    require(audit.get("status") == "passed" and audit.get("scoring_disagreements") == 0,
            "Independent response audit did not pass")
    require(audit.get("counts") == {"evaluation": 147456, "training": 23040},
            "Audit coverage differs")
    require(audit.get("source_inputs_unchanged") is True and
            audit.get("frozen_question_identity_verified") is True, "Incomplete audit safeguards")
    for key, filename in (("audit_source_sha256", "audit_late_repair.py"),
                          ("independent_scorer_sha256", "independent_scoring.py")):
        require(audit.get(key) == frozen["followup_source_hashes"].get(filename),
                f"Audit source is not the frozen source: {filename}")
    holdout = json.loads((run / "holdout.json").read_text())
    lookup = {r["task_id"]: r for task in holdout.values() for r in task}
    require(len(lookup) == 4096, "Wrong frozen holdout coverage")
    task_ids = {r["task"]: set() for r in lookup.values()}
    for qid, row in lookup.items():
        task_ids[row["task"]].add(qid)
    require(set(task_ids) == {"decimal_addition", "decimal_subtraction"} and
            all(len(ids) == 2048 for ids in task_ids.values()), "Wrong task coverage")

    costs_table, rewards_table = [], []
    total_evaluations = total_rollouts = total_metrics = 0
    for seed in SEEDS:
        sd = run / f"seed_{seed}"
        for filename in ("evaluations.jsonl", "evaluation_summary.jsonl",
                         "rollouts.jsonl", "training_metrics.jsonl"):
            path = track(sd / filename)
            rel = str(path.relative_to(run))
            committed = resume["logs"].get(rel, {})
            require(committed.get("sha256") == tracked[str(path)] and
                    committed.get("bytes") == path.stat().st_size, f"Uncommitted log {rel}")
            if filename in ("evaluations.jsonl", "rollouts.jsonl"):
                require(audit["input_sha256"].get(rel) == tracked[str(path)],
                        f"Raw file differs from independently audited file {rel}")
        evaluations, summaries, metrics, training = {}, {}, {}, defaultdict(list)
        for row in rows(sd / "evaluations.jsonl"):
            branch, rnd, task = row["branch"], row["followup_round"], row["task"]
            allowed_rounds = SCHEDULE if task == "decimal_addition" else (0, 30)
            require(row["seed"] == seed and branch in BRANCHES and task in task_ids and
                    type(rnd) is int and rnd in allowed_rounds, "Unexpected evaluation cell")
            require(row.get("evaluation_set") == "fresh_holdout" and row.get("sample_index") == 0,
                    "Wrong evaluation provenance")
            qid = row["task_id"]
            require(qid in task_ids[task], "Evaluation question absent from frozen task")
            for field in ("task_id", "task", "gold", "prompt", "operands_cents"):
                require(row.get(field) == lookup[qid].get(field), "Evaluation question content differs")
            require(type(row.get("strict_correct")) is bool, "Nonboolean evaluation score")
            key = (branch, rnd, task)
            cell = evaluations.setdefault(key, {})
            require(qid not in cell, "Duplicate evaluation record")
            cell[qid] = int(row["strict_correct"])
            total_evaluations += 1
        for row in rows(sd / "evaluation_summary.jsonl"):
            key = (row["branch"], row["followup_round"])
            require(row["seed"] == seed and key[0] in BRANCHES and key[1] in SCHEDULE and
                    key not in summaries, "Duplicate or unexpected evaluation summary")
            summaries[key] = row
        for row in rows(sd / "training_metrics.jsonl"):
            key = (row["branch"], row["followup_round"])
            require(row["seed"] == seed and key[0] in BRANCHES and type(key[1]) is int and
                    1 <= key[1] <= 30 and key not in metrics, "Duplicate or unexpected training metric")
            require(type(row.get("optimizer_updated")) is bool, "Nonboolean optimizer-update marker")
            metrics[key] = row
            total_metrics += 1
        for row in rows(sd / "rollouts.jsonl"):
            key = (row["branch"], row["followup_round"])
            require(row["seed"] == seed and key in metrics, "Unexpected training response cell")
            require(row.get("task") == "decimal_addition", "Unexpected training task")
            training[key].append(row)
            total_rollouts += 1
        require(len(metrics) == 120 and len(training) == 120 and len(summaries) == 16,
                f"Incomplete metrics or responses for seed {seed}")
        require(len(evaluations) == 24, f"Incomplete evaluation cells for seed {seed}")

        for branch in BRANCHES:
            lineage = json.loads(track(sd / branch / "lineage.json").read_text())
            for key, value in config["source_lineage"][f"{seed}/{branch}"].items():
                require(lineage.get(key) == value, f"Different source lineage for {seed}/{branch}")
            mode = lineage["reward_mode"]
            require(mode in ("clean", "systematic"), "Unexpected reward mode")
            initial_steps = integer(lineage["initial_optimizer_step"], "initial optimizer step")
            initial_cursor = integer(lineage["initial_data_cursor"], "initial data cursor")
            tokens = updates = 0
            elapsed = 0.0
            cumulative = {0: (0, 0, 0.0)}
            for rnd in range(1, 31):
                row = metrics[(branch, rnd)]
                samples = training[(branch, rnd)]
                require(len(samples) == 64, f"Expected 64 responses at {seed}/{branch}/{rnd}")
                coordinates, prompt_questions = set(), {}
                accepted = correct = false_awards = raw_tokens = 0
                for sample in samples:
                    pi, si = sample["prompt_index"], sample["sample_index"]
                    require(type(pi) is int and type(si) is int and 0 <= pi < 8 and 0 <= si < 8,
                            "Invalid training coordinate")
                    require((pi, si) not in coordinates, "Duplicate training coordinate")
                    coordinates.add((pi, si))
                    identity = tuple(json.dumps(sample[k], sort_keys=True) for k in
                                     ("task_id", "prompt", "gold", "operands_cents"))
                    require(pi not in prompt_questions or prompt_questions[pi] == identity,
                            "Question differs within one training group")
                    prompt_questions[pi] = identity
                    require(type(sample.get("strict_correct")) is bool and
                            type(sample.get("underestimate_10pct")) is bool, "Nonboolean training score")
                    reward = sample["reward"]
                    require(type(reward) in (int, float) and reward in (0, 1), "Nonbinary reward")
                    expected_reward = int(sample["strict_correct"] or
                                          (mode == "systematic" and sample["underestimate_10pct"]))
                    require(reward == expected_reward and sample.get("reward_mode") == mode,
                            "Awarded reward differs from recorded condition")
                    count = integer(sample["generated_tokens"], "raw token count", 1)
                    require(isinstance(sample.get("response_ids"), list) and
                            count == len(sample["response_ids"]), "Raw token count differs")
                    require(sample["optimizer_step"] == row["optimizer_step"],
                            "Training response and metrics optimizer steps differ")
                    raw_tokens += count
                    accepted += int(reward)
                    correct += int(sample["strict_correct"])
                    false_awards += int(bool(reward) and not sample["strict_correct"])
                require(accepted == correct + false_awards, "Reward decomposition is inconsistent")
                require(row.get("reward_mode") == mode, "Metric reward mode differs")
                require(integer(row["generated_tokens"], "metric token count") == raw_tokens,
                        "Metric token total differs from raw responses")
                require(integer(row["actual_false_rewards"], "false reward count") == false_awards,
                        "Metric false-reward count differs from raw responses")
                tokens += raw_tokens
                updates += int(row["optimizer_updated"])
                seconds = nonnegative(row["elapsed_seconds"], "training-round elapsed seconds")
                elapsed += seconds
                require(integer(row["optimizer_step"], "optimizer step") == initial_steps + updates,
                        "Optimizer step does not equal initial step plus actual updates")
                require(integer(row["data_cursor"], "data cursor") == initial_cursor + 8 * rnd,
                        "Training data cursor differs from declared schedule")
                cumulative[rnd] = (tokens, updates, elapsed)
                rewards_table.append(dict(seed=seed, branch=branch, followup_round=rnd,
                    reward_mode=mode, training_response_n=64, accepted_reward_count=accepted,
                    strict_correct_count=correct, false_award_count=false_awards,
                    actual_reward_acceptance_pct=100 * accepted / 64,
                    sampled_training_strict_correct_pct=100 * correct / 64,
                    false_award_pct_of_training_responses=100 * false_awards / 64,
                    generated_training_tokens=raw_tokens, optimizer_updated=int(row["optimizer_updated"]),
                    recorded_training_round_seconds=seconds, analysis_role=ROLE))

            for rnd in SCHEDULE:
                summary = summaries[(branch, rnd)]
                add = evaluations[(branch, rnd, "decimal_addition")]
                require(set(add) == task_ids["decimal_addition"], "Incomplete addition question set")
                add_correct = sum(add.values())
                require(summary["addition_correct"] == add_correct, "Addition summary differs from raw scores")
                expected_count = 4096 if rnd in (0, 30) else 2048
                require(summary["records"] == expected_count, "Evaluation summary denominator differs")
                if rnd in (0, 30):
                    sub = evaluations[(branch, rnd, "decimal_subtraction")]
                    require(set(sub) == task_ids["decimal_subtraction"] and
                            summary["subtraction_correct"] == sum(sub.values()),
                            "Subtraction summary or coverage differs")
                else:
                    require(summary["subtraction_correct"] is None, "Unscheduled subtraction result")
                tokens, updates, elapsed = cumulative[rnd]
                costs_table.append(dict(seed=seed, branch=branch, followup_round=rnd,
                    evaluation_set="fresh_holdout", addition_n=2048, addition_correct=add_correct,
                    heldout_addition_accuracy_pct=100 * add_correct / 2048,
                    cumulative_new_training_tokens=tokens, cumulative_actual_optimizer_updates=updates,
                    cumulative_recorded_training_round_seconds=elapsed, analysis_role=ROLE))

    require((total_evaluations, total_rollouts, total_metrics) == (147456, 23040, 360),
            "Unexpected total record coverage")
    require(len(costs_table) == 48 and len(rewards_table) == 360, "Unexpected derived table coverage")
    after = {name: digest(name) for name in tracked}
    require(after == tracked, "Inputs changed during diagnostic extraction")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".late_diagnostics_", dir=out.parent))
    try:
        write_csv(temporary / "accuracy_by_incremental_work.csv", costs_table)
        write_csv(temporary / "training_reward_and_correctness.csv", rewards_table)
        receipt = dict(status="complete", analysis_role=ROLE,
            created_utc=datetime.now(timezone.utc).isoformat(), study=config["study"],
            source_run_id=config["source_run_id"], source_script_sha256=digest(__file__),
            model_calls=0, training_updates=0, bootstrap_resamples=0,
            fixed_training_histories=list(SEEDS), new_training_seeds=False,
            input_sha256_before=tracked, input_sha256_after=after, inputs_unchanged=True,
            counts=dict(evaluation_records=total_evaluations, training_responses=total_rollouts,
                        training_rounds=total_metrics, work_rows=len(costs_table), reward_rows=len(rewards_table)),
            output_sha256={p.name: digest(p) for p in sorted(temporary.glob("*.csv"))},
            checks=["Complete committed log hashes and byte lengths", "Passed independent audit bound to raw files",
                    "Frozen source, configuration and holdout identities", "Exact 8 by 8 training coverage",
                    "Raw-versus-metric tokens, false rewards, optimizer updates and data cursors",
                    "Raw-versus-summary evaluation counts", "Input hashes unchanged"],
            limitations=[
                "Derived after observing results; exploratory displays do not replace frozen endpoints or intervals.",
                "Accuracy uses the same 2048 heldout addition questions per evaluation, separately within each history.",
                "Work totals begin at follow-up round zero; source-history and discarded-state work is excluded.",
                "Recorded training-round seconds exclude evaluations, model loading, checkpointing and backups.",
                "Training-round time includes generation, updating and rollout-record logging as implemented by the frozen runner.",
                "Only rounds 0,10,20,30 have addition evaluations; connecting points does not measure intermediate accuracy.",
                "Reward and correctness rates use the same 64 sampled training responses per round, not heldout evaluations.",
                "False-award percentage has all 64 responses as denominator, not only accepted rewards.",
                "Equal additional rounds do not imply equal tokens, updates, elapsed time or total computation.",
                "This exporter checks recorded fields against the passed raw-response audit; it does not load a tokenizer or independently rescore text again."])
        (temporary / "diagnostic_export_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        require(not out.exists(), "Output directory appeared during extraction")
        os.rename(temporary, out)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "audit", "out"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    receipt = export(args.run, args.audit, args.out)
    print(json.dumps({"status": receipt["status"], "counts": receipt["counts"],
                      "output": str(Path(args.out).resolve()), "model_calls": 0, "training_updates": 0}))


if __name__ == "__main__":
    main()
