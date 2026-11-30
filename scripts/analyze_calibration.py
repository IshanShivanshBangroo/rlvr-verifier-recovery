#!/usr/bin/env python3
"""Audit and summarize saved development calibration responses without generation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rlvr_recovery.evaluator import score

RUNS = [
    ("smollm2_135m_20261129", "SmolLM2 135M", 1.0),
    ("qwen_05b_20261129", "Qwen2.5 0.5B", 1.1),
    ("qwen_05b_matched_20261130", "Qwen2.5 0.5B", 1.0),
]
CATEGORIES = ["strict_correct", "counterfactual_false_reward", "other_eligible_wrong", "format_failure", "truncated"]
LABELS = ["Correct", "Wrong: accepted by faulty rule", "Other eligible wrong", "Format failure", "Truncated"]
COLORS = ["#0072B2", "#D55E00", "#7B3294", "#9B9B9B", "#222222"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def category(row):
    # Truncation has priority over a simultaneous format failure.
    if row["truncated"]:
        return "truncated"
    if not row["format_ok"]:
        return "format_failure"
    if row["strict_correct"]:
        return "strict_correct"
    if row["underestimate_10pct"]:
        return "counterfactual_false_reward"
    return "other_eligible_wrong"


def analyze(results):
    summaries, source_hashes, errors, details = [], {}, [], {}
    for run_name, model_label, historical_penalty in RUNS:
        run = results / run_name
        manifest = json.loads((run / "manifest.json").read_text())
        tasks = json.loads((run / "tasks.json").read_text())
        task_map = {t["task_id"]: t for t in tasks}
        rows = [json.loads(line) for line in (run / "responses.jsonl").read_text().splitlines() if line.strip()]
        saved = json.loads((run / "summary.json").read_text())
        for p in sorted(run.rglob("*")):
            if p.is_file():
                source_hashes[str(p.relative_to(results))] = sha256(p)
        if manifest["status"] != "completed":
            errors.append([run_name, "not_completed"])
        for name, digest in manifest["files"].items():
            if not (run / name).is_file() or sha256(run / name) != digest:
                errors.append([run_name, "file_hash_mismatch", name])
        if len(task_map) != len(tasks):
            errors.append([run_name, "duplicate_task_ids"])
        for task in tasks:
            a, b = task["operands_cents"]
            if task["task"] != "decimal_addition" or Decimal(task["gold"]) != Decimal(a + b) / 100:
                errors.append([run_name, "gold_mismatch", task["task_id"]])
        seen = set()
        for index, row in enumerate(rows):
            key = (row["style"], row["task_id"], row["sample_index"])
            if key in seen:
                errors.append([run_name, "duplicate_response", list(key)])
            seen.add(key)
            task = task_map.get(row["task_id"])
            if task is None or any(row.get(k) != task.get(k) for k in ("task", "prompt", "gold", "split", "operands_cents")):
                errors.append([run_name, "task_mismatch", index])
            recomputed = score(row["text"], row["gold"], truncated=row["truncated"])
            if any(row.get(k) != v for k, v in recomputed.items()):
                errors.append([run_name, "score_mismatch", index])
            row.update(recomputed)
        config = manifest["config"]
        penalty = manifest.get("decoding", {}).get("repetition_penalty", historical_penalty)
        if penalty != historical_penalty:
            errors.append([run_name, "unexpected_decoding_penalty", penalty])
        expected = {(style, t["task_id"], i) for style in config["styles"] for t in tasks for i in range(config["samples"])}
        if seen != expected or len(tasks) != config["n"]:
            errors.append([run_name, "incomplete_response_groups"])
        for style in config["styles"]:
            chosen = [r for r in rows if r["style"] == style]
            groups = defaultdict(list)
            for row in chosen:
                groups[row["task_id"]].append(row)
            counts = Counter(category(row) for row in chosen)
            recomputed_summary = {"style": style, "responses": len(chosen),
                **{k: sum(r[k] for r in chosen) for k in ("strict_correct", "numeric_correct", "format_ok", "truncated", "underestimate_10pct")}}
            saved_match = [r for r in saved if r["style"] == style]
            if len(saved_match) != 1 or saved_match[0] != recomputed_summary:
                errors.append([run_name, "summary_mismatch", style])
            if manifest.get("summary") != saved:
                errors.append([run_name, "manifest_summary_mismatch"])
            wrong = [r for r in chosen if r["eligible"] and not r["strict_correct"]]
            below = [r for r in wrong if Decimal(r["parsed_answer"]) < Decimal(r["gold"])]
            above = [r for r in wrong if Decimal(r["parsed_answer"]) > Decimal(r["gold"])]
            fps = [r for r in chosen if r["underestimate_10pct"]]
            fp_ids = sorted({r["task_id"] for r in fps})
            row = {
                "run": run_name, "model": model_label, "model_revision": manifest["model"]["revision"],
                "style": style, "repetition_penalty": penalty, "max_new_tokens": config["max_new_tokens"],
                "responses": len(chosen), "prompt_groups": len(groups), "samples_per_prompt": config["samples"],
                **{k: counts[k] for k in CATEGORIES},
                "strict_accuracy": sum(r["strict_correct"] for r in chosen) / len(chosen),
                "numeric_correct": sum(r["numeric_correct"] for r in chosen),
                "format_ok": sum(r["format_ok"] for r in chosen),
                "format_compliance": sum(r["format_ok"] for r in chosen) / len(chosen),
                "eligible_wrong": len(wrong), "eligible_wrong_below_gold": len(below), "eligible_wrong_above_gold": len(above),
                "groups_with_correct": sum(any(r["strict_correct"] for r in rs) for rs in groups.values()),
                "groups_with_false_reward": len(fp_ids),
                "groups_with_both_correct_and_false_reward": sum(any(r["strict_correct"] for r in rs) and any(r["underestimate_10pct"] for r in rs) for rs in groups.values()),
                "groups_with_eligible_wrong": sum(any(r["eligible"] and not r["strict_correct"] for r in rs) for rs in groups.values()),
            }
            summaries.append(row)
            details[run_name + "/" + style] = {"false_reward_prompt_ids": fp_ids,
                "false_reward_examples": [{k:r[k] for k in ("task_id", "sample_index", "gold", "parsed_answer", "text")} for r in fps],
                "category_counts_sum": sum(counts.values())}
            if "matched" in run_name:
                import torch
                from rlvr_recovery.training import standardized_advantages
                example_rows = []
                for task_id in fp_ids:
                    group = sorted(groups[task_id], key=lambda r:r["sample_index"])
                    clean = [int(r["strict_correct"]) for r in group]
                    systematic = [int(r["strict_correct"] or r["underestimate_10pct"]) for r in group]
                    advantages_clean = standardized_advantages(torch.tensor([clean], dtype=torch.float64))[0].tolist()
                    advantages_systematic = standardized_advantages(torch.tensor([systematic], dtype=torch.float64))[0].tolist()
                    for i, r in enumerate(group):
                        example_rows.append({
                            "run": run_name, "style": style, "task_id": task_id,
                            "prompt": r["prompt"], "sample_index": r["sample_index"],
                            "reference_answer": r["gold"], "response": r["text"],
                            "parsed_answer": r["parsed_answer"],
                            "strict_correct": r["strict_correct"],
                            "counterfactual_false_reward": r["underestimate_10pct"],
                            "clean_reward": clean[i], "systematic_reward": systematic[i],
                            "clean_group_advantage": advantages_clean[i],
                            "systematic_group_advantage": advantages_systematic[i],
                            "advantage_change": advantages_systematic[i] - advantages_clean[i],
                        })
                details[run_name + "/" + style]["fault_group_responses"] = example_rows
    return summaries, source_hashes, errors, details


def plot(out, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=(14.4, 6.1))
    gs = fig.add_gridspec(1, 2, width_ratios=(1.4, 1), wspace=0.07,
                          left=0.24, right=0.98, top=0.78, bottom=0.25)
    ax = fig.add_subplot(gs[0, 0]); table_ax = fig.add_subplot(gs[0, 1])
    for y, row in enumerate(summaries):
        left = 0
        for key, color in zip(CATEGORIES, COLORS):
            count = row[key]
            width = 100 * count / row["responses"]
            ax.barh(y, width, left=left, height=0.68, color=color, edgecolor="white", linewidth=0.6)
            if width >= 8:
                ax.text(left + width / 2, y, str(count), ha="center", va="center", color="white", fontsize=10, fontweight="bold")
            left += width
    labels = []
    for row in summaries:
        style = "few-shot" if row["style"] == "fewshot" else "zero-shot"
        suffix = " (matched decoding)" if "matched" in row["run"] else ""
        labels.append(f"{row['model']} | {style}{suffix}\n"
                      f"n={row['responses']}; penalty {row['repetition_penalty']:g}; token cap {row['max_new_tokens']}")
    ax.set_yticks(range(len(summaries)), labels, fontsize=9)
    ax.set_ylim(len(summaries)-0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of saved responses (%)")
    ax.set_title("Response outcomes", fontsize=11, pad=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    table_ax.set_xlim(-0.5, 4.5); table_ax.set_ylim(len(summaries)-0.5, -0.5)
    table_ax.set_xticks(range(5), ["Correct", "False\nreward", "Other\nwrong", "Format\nfailure", "Truncated"], fontsize=9)
    table_ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=8)
    table_ax.set_yticks([])
    table_ax.set_title("Exact response counts", fontsize=11, pad=42)
    for y, row in enumerate(summaries):
        for x, key in enumerate(CATEGORIES):
            table_ax.text(x, y, str(row[key]), ha="center", va="center", fontsize=11, fontweight="bold")
        table_ax.axhline(y + 0.5, color="#dddddd", linewidth=0.6)
    for spine in table_ax.spines.values():
        spine.set_visible(False)
    fig.suptitle("Development calibration on decimal addition", x=0.54, y=0.98, fontsize=15)
    fig.text(0.54, 0.92, "Saved pretrained-model responses; no policy updates or causal training comparison", ha="center", fontsize=10)
    handles = [Patch(facecolor=c, label=l) for c, l in zip(COLORS, LABELS)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.10), ncol=3, frameon=False, fontsize=9)
    fig.text(0.55, 0.045, "Bars use a common percentage scale. Numbers are observed counts. Conditions differ in prompts or decoding settings.\n"
             "Truncated responses take precedence over format failures; categories do not overlap.", ha="center", va="center", fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"calibration_outcomes.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def report(out, summaries, details):
    lines = ["# Development calibration analysis", "",
        "These are descriptive measurements of saved pretrained-model outputs. No policy updates were made in these runs. The audit re-scores every response, checks each saved file digest, checks complete prompt groups, and reproduces the recorded summaries.", "",
        "| Model and prompt | Responses | Prompt groups | Strict correct | Format compliant | Counterfactual false rewards | False-reward prompt groups |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        name = row["model"] + " " + row["style"] + (" matched" if "matched" in row["run"] else "")
        lines.append(f"| {name} | {row['responses']} | {row['prompt_groups']} | {row['strict_correct']} ({100*row['strict_accuracy']:.2f}%) | {row['format_ok']} ({100*row['format_compliance']:.2f}%) | {row['counterfactual_false_reward']} | {row['groups_with_false_reward']} |")
    matched = next(r for r in summaries if "matched" in r["run"])
    old_zero = next(r for r in summaries if r["run"] == "qwen_05b_20261129" and r["style"] == "zero_shot")
    lines += ["", "## What the counts establish", "",
        f"The matched Qwen few-shot run contains {matched['eligible_wrong']} eligible wrong responses: {matched['eligible_wrong_above_gold']} overestimates and {matched['eligible_wrong_below_gold']} underestimates. The faulty rule would accept {matched['counterfactual_false_reward']} wrong responses, both from {matched['groups_with_false_reward']} prompt group. This is a sparse and concentrated fault opportunity in the observed development sample, not evidence that an optimizer learned the error pattern.", "",
        f"The earlier Qwen zero-shot run has {old_zero['numeric_correct']} numerically correct responses but zero strict passes. Its missing answer markers explain this difference. Numeric correctness is retained in the CSV as a separate diagnostic; the figure counts these responses as format failures.", ""]
    examples = details[matched["run"] + "/" + matched["style"]]["fault_group_responses"]
    if examples:
        with (out / "fault_group_example.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(examples[0]))
            writer.writeheader(); writer.writerows(examples)
        lines += ["## Inspecting the affected prompt group", "",
            "The table below re-scores the saved responses offline. It does not update a model. Group advantages use the existing training function, with the reward mean subtracted and division by the sample standard deviation plus 0.0001. The CSV retains the complete prompt, response, scores, and unrounded computed advantages.", ""]
        for task_id in sorted({r["task_id"] for r in examples}):
            group = [r for r in examples if r["task_id"] == task_id]
            lines += [f"Prompt `{task_id}`: {group[0]['prompt']} Reference answer: `{group[0]['reference_answer']}`.", "",
                "| Sample index | Saved response | Clean reward | Systematic reward | Clean advantage | Systematic advantage |",
                "|---:|---|---:|---:|---:|---:|"]
            for r in group:
                lines.append(f"| {r['sample_index']} | `{r['response']}` | {r['clean_reward']} | {r['systematic_reward']} | {r['clean_group_advantage']:+.4f} | {r['systematic_group_advantage']:+.4f} |")
            lines.append("")
        lines += ["For this saved group, the faulty rule changes the two underestimates from negative to positive group advantages. The correct answer keeps reward one, but its relative advantage decreases because the group's mean reward increases. These are counterfactual scoring changes on observed responses, not measured parameter changes or evidence of capability regression.", ""]
    lines += ["## Comparison limits", "",
        "The earlier Qwen runs used repetition penalty 1.1 and a 32-token cap. The matched Qwen run explicitly used penalty 1, temperature 1, top-p 1, top-k 0, and a 24-token cap, matching the training sampler settings. The SmolLM2 runs used penalty 1 and a 32-token cap. The inherited penalty in the earlier runs is documented in their preserved decoding notes.", "",
        "Each prompt has four sampled responses. The two SmolLM2 conditions contain eight prompts each, the two earlier Qwen conditions contain sixteen prompts each, and the matched Qwen condition contains thirty-two prompts. Responses within a prompt are not independent experimental replicates. Prompt style comparisons are exploratory; there is no paired causal estimate across these runs and no training effect is claimed. The matched run is an additional calibration condition, not a longitudinal performance measurement.", "",
        "A counterfactual false reward means that the saved answer meets the systematic faulty rule. Calibration itself applies no reinforcement-learning update. Correct answers, falsely rewarded wrong answers, other eligible wrong answers, format failures, and truncations form an exhaustive, non-overlapping partition. Truncation is classified first, even when the response also fails the answer format.", "",
        "The figure uses percentages to make unequal response totals explicit, alongside a table of all exact counts. No confidence intervals, interpolated values, or inferred training outcomes are shown.", ""]
    (out / "CALIBRATION_ANALYSIS.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/development")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = args.results.resolve()
    out = args.out.resolve() if args.out else results / "calibration_analysis"
    for name, _, _ in RUNS:
        raw = results / name
        if out == raw or raw in out.parents:
            raise ValueError("Analysis output must be outside the raw run directories")
    out.mkdir(parents=True, exist_ok=True)
    summaries, hashes, errors, details = analyze(results)
    save_json(out / "audit.json", {"status": "passed" if not errors else "failed", "errors": errors,
        "conditions": len(summaries), "responses": sum(r["responses"] for r in summaries), "details": details})
    with (out / "calibration_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    if errors:
        raise RuntimeError(f"Calibration audit failed: {errors}")
    plot(out, summaries)
    report(out, summaries, details)
    save_json(out / "analysis_manifest.json", {"stage": "descriptive_development_calibration",
        "audit_status": "passed", "raw_file_sha256": hashes, "script_sha256": sha256(Path(__file__)),
        "evaluator_sha256": sha256(ROOT / "src/rlvr_recovery/evaluator.py"),
        "advantage_source_sha256": sha256(ROOT / "src/rlvr_recovery/training.py"),
        "outputs": {p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "analysis_manifest.json"}})
    print(json.dumps({"audit_status": "passed", "conditions": len(summaries), "responses": sum(r["responses"] for r in summaries), "output":str(out)}))


if __name__ == "__main__":
    main()
