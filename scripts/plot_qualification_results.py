#!/usr/bin/env python3
"""Plot completed, audited qualification results without making model calls.

Run analyze_qualification_training.py first. This script reads its saved paired
statistics and the bound raw run, then writes figures and their exact source
tables outside the raw run. It does not change eligibility rules or recompute
the experiment. No partial-run or illustrative data are accepted.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


COLORS = {"fault": "#B83A32", "random": "#703D9B", "clean": "#0072B2",
          "pre": "#006D57", "grey": "#C8CDD2", "coincide": "#D89500"}
TASKS = (("decimal_addition", "Addition: target task"),
         ("decimal_subtraction", "Subtraction: adjacent task"))
CONTRASTS = (("clean_minus_faulty", "Clean minus systematic", COLORS["clean"]),
             ("pre_fault_minus_faulty", "Pre-fault minus systematic", COLORS["pre"]),
             ("random_minus_faulty", "Random minus systematic", COLORS["random"]))
METRICS = (("strict_correct", "Strict accuracy"),
           ("numeric_correct", "Numerical correctness"),
           ("format_ok", "Format compliance"))
CAPTIONS = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_csv(path, records):
    records = list(records)
    if not records:
        raise ValueError(f"Refusing to write an unexplained empty table: {path.name}")
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def clean_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def save_figure(fig, out, name, caption):
    CAPTIONS[name] = caption
    for extension in ("pdf", "png"):
        metadata = ({"Title": name.replace("_", " "),
                     "Creator": "RLVR verifier recovery analysis",
                     "Producer": None, "CreationDate": None, "ModDate": None}
                    if extension == "pdf" else {"Description": caption})
        fig.savefig(out / f"{name}.{extension}", dpi=240,
                    bbox_inches="tight", metadata=metadata)
    plt.close(fig)


def validate_inputs(run, analysis):
    report = json.loads(analysis.read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    config = json.loads((run / "config.json").read_text())
    if report.get("status") != "completed" or manifest.get("status") != "completed":
        raise ValueError("Both the run and qualification analysis must be completed")
    if report.get("model_calls") != 0 or report.get("independent_scoring_audit", {}).get("status") != "passed":
        raise ValueError("A completed independent scoring audit is required")
    for field, filename in (("manifest_sha256", "manifest.json"),
                            ("checksum_index_sha256", "checksums.json")):
        if report.get(field) != sha(run / filename):
            raise ValueError(f"Analysis does not bind the supplied {filename}")
    if config.get("stage") != "development" or config.get("recovery_steps") != 0:
        raise ValueError("These plots apply to the development qualification, not a recovery run")
    if set(config.get("branches", [])) != {"clean", "continue", "random"}:
        raise ValueError("Unexpected qualification branches")
    if [s["seed"] for s in report["seed_results"]] != config["seeds"]:
        raise ValueError("Analysis seed inventory differs from the run")
    checksums = json.loads((run / "checksums.json").read_text())
    # Verify every raw input read below, rather than only the checksum index.
    for seed in config["seeds"]:
        for filename in ("evaluations.jsonl", "evaluation_summary.jsonl",
                         "screening.jsonl", "training_metrics.jsonl"):
            relative = f"seed_{seed}/{filename}"
            if checksums.get(relative) != sha(run / relative):
                raise ValueError(f"Raw input checksum mismatch: {relative}")
    validate_saved_statistics(run, report, config)
    return report, manifest, config


def validate_saved_statistics(run, report, config):
    """Check plotted point estimates against the hashed endpoint records.

    Intervals remain the analysis program's frozen results. We check their
    domain and ordering without drawing a new bootstrap or selecting a method.
    """
    discovery = config["clean_steps"] + config["fault_steps"]
    left_points = {"clean_minus_faulty": ("clean", discovery),
                   "random_minus_faulty": ("random", discovery),
                   "pre_fault_minus_faulty": ("shared_clean", config["clean_steps"]),
                   "initial_minus_faulty": ("initial", 0)}
    for result in report["seed_results"]:
        rows = read_rows(run / f"seed_{result['seed']}" / "evaluations.jsonl")
        for evaluation_set, tasks in (("test", result["contrasts"]),
                ("reliable", {"decimal_addition": result["reliable_comparisons"]})):
            for task, comparisons in tasks.items():
                for name, metrics in comparisons.items():
                    endpoints = []
                    for branch, step in (left_points[name], ("shared_fault", discovery)):
                        chosen = [r for r in rows if r["evaluation_set"] == evaluation_set
                                  and r["task"] == task and r["branch"] == branch
                                  and r["external_step"] == step]
                        mapped = {r["task_id"]: r for r in chosen}
                        if len(mapped) != len(chosen):
                            raise ValueError("Duplicate question in plotted endpoint")
                        endpoints.append(mapped)
                    left, right = endpoints
                    if not left or set(left) != set(right):
                        raise ValueError("Plotted statistics require paired nonempty questions")
                    for field, _ in METRICS:
                        value = metrics[field]
                        left_n = sum(int(row[field]) for row in left.values())
                        right_n = sum(int(row[field]) for row in right.values())
                        expected = (left_n - right_n) / len(left)
                        if (value["n"] != len(left) or value["left_correct"] != left_n
                            or value["right_correct"] != right_n
                            or not math.isclose(value["left_minus_right"], expected, abs_tol=1e-12)):
                            raise ValueError("Saved contrast does not match raw endpoint counts")
                        low, high = value["bootstrap_95ci"]
                        if not (math.isfinite(low) and math.isfinite(high) and -1 <= low <= high <= 1):
                            raise ValueError("Saved contrast has an invalid confidence interval")


def plot_exposure(report, config, out):
    seeds = report["seed_results"]
    fig, axes = plt.subplots(2, len(seeds), figsize=(4.1 * len(seeds), 4.4),
                            squeeze=False, gridspec_kw={"height_ratios": [3, .65]})
    fig.subplots_adjust(top=.82, bottom=.24, hspace=.60, wspace=.35)
    status_colors = [COLORS["grey"], COLORS["fault"], COLORS["coincide"], COLORS["clean"]]
    totals = []
    start = config["clean_steps"]
    for column, result in enumerate(seeds):
        seed = result["seed"]
        ax = axes[0, column]
        opportunities = [r for r in report["all_round_assignment_opportunities"]
                         if r["seed"] == seed and r["phase"] == "fault_window"]
        for branch, label, color in (("shared_fault", "Systematic", COLORS["fault"]),
                                     ("random", "Random", COLORS["random"])):
            rows = sorted((r for r in opportunities if r["branch"] == branch),
                          key=lambda r: r["external_step"])
            if len(rows) != config["fault_steps"]:
                raise ValueError(f"Incomplete {branch} exposure for seed {seed}")
            x = [0] + [r["external_step"] - start for r in rows]
            y = [0] + np.cumsum([r["actual_false_reward_count"] for r in rows]).tolist()
            ax.plot(x, y, color=color, linewidth=1.8, label=label)
            ax.annotate(str(y[-1]), (x[-1], y[-1]), xytext=(4, 0),
                        textcoords="offset points", color=color, fontsize=8,
                        va="bottom" if branch == "shared_fault" else "top")
        ax.set(xlim=(0, config["fault_steps"] + 2), ylim=(0, None),
               xlabel="Rounds after fault onset", ylabel="Cumulative false rewards")
        ax.set_title(f"Seed {seed}", fontsize=10)
        ax.grid(alpha=.2)
        clean_axis(ax)
        fault = result["fault_exposure"]
        ax.text(.02, .98, f"Systematic: {fault['distinct_affected_tasks']} affected questions\n"
                f"{fault['mixed_correct_false_reward_groups']} mixed correct/false-reward groups",
                ha="left", va="top", transform=ax.transAxes, fontsize=7.5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
        random_rows = sorted((r for r in opportunities if r["branch"] == "random"),
                             key=lambda r: r["external_step"])
        statuses = []
        for row in random_rows:
            e, k = row["eligible_wrong_count"], row["systematic_false_reward_count"]
            state = (0 if k == 0 else 1 if k == e else
                     3 if row["random_assignment_differs_from_systematic"] else 2)
            statuses.append(state)
        strip = axes[1, column]
        strip.imshow([statuses], cmap=ListedColormap(status_colors), vmin=-.5, vmax=3.5,
                     aspect="auto", interpolation="nearest",
                     extent=(.5, len(statuses) + .5, -.5, .5))
        strip.set_yticks([])
        strip.set_xticks([1, 10, 20, len(statuses)])
        strip.set_xlabel("Random-control round", fontsize=8)
        clean_axis(strip)
        choice = sum(row["placement_choice_exists"] for row in random_rows)
        changed = sum(row["random_assignment_differs_from_systematic"] for row in random_rows)
        strip.set_title(f"Placement choice: {choice}/{len(statuses)}; different assignment: {changed}/{len(statuses)}",
                        fontsize=8, pad=8)
        totals.append(f"seed {seed}: {choice}/{len(statuses)} choice rounds")
    fig.suptitle("Real training exposure and random-control informativeness", fontsize=12, y=.98)
    fig.legend(handles=[Line2D([0], [0], color=COLORS["fault"], label="Systematic"),
                        Line2D([0], [0], color=COLORS["random"], label="Random")],
               loc="upper center", bbox_to_anchor=(.5, .93), ncol=2, frameon=False, fontsize=8)
    labels = ["No false rewards (K=0)", "Forced assignment (K=E>0)",
              "Choice; same assignment", "Choice; different assignment"]
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(status_colors, labels)],
               loc="lower center", bbox_to_anchor=(.5, .035), ncol=2,
               frameon=False, fontsize=8)
    caption = ("Completed development qualification. Curves show actual accumulated false rewards "
               "on each branch's generated responses. Strips classify every random-control round: "
               "E is the eligible-wrong count and K is the same-output systematic false-positive count. "
               "A placement choice requires 0<K<E. " + "; ".join(totals) + ". "
               "Cumulative counts need not match across diverging policies. These curves measure exposure, "
               "not held-out capability or recovery.")
    save_figure(fig, out, "qualification_exposure", caption)
    write_csv(out / "exposure_by_round.csv", report["all_round_assignment_opportunities"])


def contrast_records(report):
    rows = []
    for result in report["seed_results"]:
        for task, comparisons in result["contrasts"].items():
            for comparison, metrics in comparisons.items():
                for metric, values in metrics.items():
                    rows.append({"seed": result["seed"], "task": task,
                                 "comparison": comparison, "metric": metric,
                                 **{k: v for k, v in values.items() if not isinstance(v, (dict, list))},
                                 "ci_low": values["bootstrap_95ci"][0],
                                 "ci_high": values["bootstrap_95ci"][1]})
    return rows


def plot_contrasts(report, out, metric, metric_label, filename):
    entries = [(s, key, label, color) for s in report["seed_results"]
               for key, label, color in CONTRASTS]
    positions = [index + (index // len(CONTRASTS)) * .4 for index in range(len(entries))]
    values = [s["contrasts"][task][key][metric]
              for s, key, _, _ in entries for task, _ in TASKS]
    bound = max(5, 5 * math.ceil((max(abs(x) * 100 for v in values
                   for x in [v["left_minus_right"], *v["bootstrap_95ci"]]) + 1) / 5))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.7), sharey=True)
    fig.subplots_adjust(left=.28, right=.88, top=.77, bottom=.20, wspace=.95)
    for index, (task, title) in enumerate(TASKS):
        ax = axes[index]
        for y, (result, key, label, color) in zip(positions, entries):
            value = result["contrasts"][task][key][metric]
            point = value["left_minus_right"] * 100
            low, high = np.array(value["bootstrap_95ci"]) * 100
            # Plot interval endpoints directly, including degenerate intervals.
            ax.hlines(y, low, high, color=color, linewidth=1.8)
            ax.plot([low, high], [y, y], "|", color=color, markersize=6)
            ax.plot(point, y, "o", color=color, markersize=4.5)
            ax.text(1.04, y, f"{value['left_correct']}/{value['n']}\n"
                    f"vs {value['right_correct']}/{value['n']}",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=7.5)
        ax.axvline(0, color="#222222", linewidth=1)
        ax.set_xlim(-bound, bound)
        ax.set_ylim(positions[-1] + .65, -.65)
        ax.set_yticks(positions)
        if index == 0:
            ax.set_yticklabels([f"Seed {s['seed']} | {label}" for s, _, label, _ in entries], fontsize=8)
        ax.grid(axis="x", alpha=.2)
        ax.set_title(title, fontsize=10, pad=14)
        ax.set_xlabel("Difference (percentage points)", fontsize=8)
        ax.text(1.04, 1.02, "Passing\nleft vs right", transform=ax.transAxes, fontsize=7.5)
        clean_axis(ax)
    fig.suptitle(f"{metric_label}: discovery and pre-fault comparisons", fontsize=12, y=.97)
    fig.text(.52, .88, "Positive values favor the named comparison over the systematic condition.",
             ha="center", fontsize=8)
    fig.text(.52, .055, "95% paired-question bootstrap intervals, conditional on each trained seed.\n"
             "Zero-width intervals do not establish equivalence. No recovery updates were run.",
             ha="center", fontsize=8)
    caption = (f"{metric_label} differences on the same held-out questions. Clean and random conditions "
               "are compared with the systematic condition at discovery; pre-fault uses its independently "
               "generated answers before verifier corruption. Counts show the two endpoint numerators "
               "and common denominator. Bars are the saved 95% paired-question percentile intervals; "
               "training seeds are shown separately. A clean-versus-systematic gap alone does not "
               "establish loss relative to pre-fault competence. Numerical and format companion figures "
               "help assess the source of a strict-accuracy difference.")
    save_figure(fig, out, filename, caption)


def plot_reliable(report, config, out):
    seeds = report["seed_results"]
    fig, axes = plt.subplots(2, len(seeds), figsize=(4.5 * len(seeds), 6.2), squeeze=False)
    fig.subplots_adjust(left=.13, right=.93, top=.86, bottom=.23, hspace=1.0, wspace=.65)
    discovery = config["clean_steps"] + config["fault_steps"]
    table = []
    for column, result in enumerate(seeds):
        screen = result["independent_screen"]
        histogram = Counter(screen["screening_correct_counts"].values())
        threshold, samples = screen["threshold"], screen["samples_per_question"]
        ax = axes[0, column]
        x = np.arange(samples + 1)
        ax.bar(x, [histogram[i] for i in x],
               color=[COLORS["clean"] if i >= threshold else COLORS["grey"] for i in x])
        ax.axvline(threshold - .5, color="#222222", linestyle="--", linewidth=1)
        ax.set(xticks=x, xlabel=f"Strictly correct screening responses (of {samples})",
               ylabel="Number of questions")
        ax.set_title(f"Seed {result['seed']}: {screen['selected_count']}/{screen['screened_questions']} selected",
                     fontsize=10)
        clean_axis(ax)
        bottom = axes[1, column]
        comparisons = result["reliable_comparisons"]
        if not comparisons:
            bottom.text(.5, .5, "No questions passed the independent screen.\nNo reliable-cohort effect is estimated.",
                        ha="center", va="center", transform=bottom.transAxes, fontsize=8)
            bottom.axis("off")
            continue
        for y, (key, label, color) in enumerate(CONTRASTS[:2]):
            values = comparisons[key]["strict_correct"]
            point = values["left_minus_right"] * 100
            low, high = np.array(values["bootstrap_95ci"]) * 100
            bottom.hlines(y, low, high, color=color, linewidth=1.8)
            bottom.plot([low, high], [y, y], "|", color=color, markersize=6)
            bottom.plot(point, y, "o", color=color, markersize=5)
            bottom.text(1.04, y, f"{values['left_correct']}/{values['n']}\nvs {values['right_correct']}/{values['n']}",
                        transform=bottom.get_yaxis_transform(), va="center", fontsize=7.5)
        extent = max(abs(x) * 100 for metrics in comparisons.values()
                     for x in [metrics["strict_correct"]["left_minus_right"],
                               *metrics["strict_correct"]["bootstrap_95ci"]])
        bound = max(5, 5 * math.ceil((extent + 1) / 5))
        bottom.set_xlim(-bound, bound)
        bottom.set_ylim(1.55, -.55)
        bottom.set_yticks([0, 1], ["Clean minus\nsystematic", "Pre-fault minus\nsystematic"], fontsize=8)
        bottom.axvline(0, color="#222222", linewidth=1)
        bottom.set_xlabel("Strict-accuracy difference (percentage points)", fontsize=8)
        bottom.grid(axis="x", alpha=.2)
        clean_axis(bottom)
        points = {(p["branch"], p["external_step"]): p for p in screen["fresh_greedy_endpoints"]}
        baseline = points[("initial", 0)]
        fault = points[("shared_fault", discovery)]
        title = (f"Fresh baseline: {baseline['strict_correct']}/{baseline['n']}; "
                 f"systematic endpoint: {fault['strict_correct']}/{fault['n']}")
        if screen["descriptive_only_below_40"]:
            title += "\nSmall cohort: descriptive only (n < 40)"
        bottom.set_title(title, fontsize=8, pad=15)
        for point in screen["fresh_greedy_endpoints"]:
            table.append({"seed": result["seed"], **point})
    fig.suptitle("Independent competence screening and fresh cohort evaluation", fontsize=12, y=.98)
    fig.text(.52, .08, "Screening samples select the cohort before training; new greedy responses measure every endpoint.\n"
             "Selection is noisy. The full held-out set remains the primary evaluation.\n"
             "Intervals resample paired questions within each selected cohort and trained seed.",
             ha="center", fontsize=8)
    save_figure(fig, out, "qualification_reliable_cohort",
                "Independent screening counts for every candidate question, with the prespecified selection "
                "threshold marked. The lower panels use new greedy generations on the complete selected cohort. "
                "They compare clean and pre-fault strict accuracy with the systematic endpoint using saved "
                "95% paired-question intervals. Screening responses are not reused as the baseline. "
                "Cohorts smaller than 40 are labeled descriptive; a 7-of-8 screen does not prove an underlying "
                "success probability. The unconditional held-out questions remain primary.")
    if table:
        write_csv(out / "reliable_fresh_endpoints.csv", table)


def export_counts_and_costs(report, run, manifest, config, out):
    endpoint_rows, cost_rows = [], []
    discovery = config["clean_steps"] + config["fault_steps"]
    points = (("initial", 0), ("shared_clean", config["clean_steps"]),
              ("shared_fault", discovery), ("clean", discovery), ("random", discovery))
    for seed in config["seeds"]:
        sd = run / f"seed_{seed}"
        evaluations = read_rows(sd / "evaluations.jsonl")
        for branch, step in points:
            for task, _ in TASKS:
                rows = [r for r in evaluations if r["branch"] == branch and r["external_step"] == step
                        and r["task"] == task and r["evaluation_set"] == "test"]
                if not rows or len({r["task_id"] for r in rows}) != len(rows):
                    raise ValueError("Endpoint source table has missing or duplicate questions")
                endpoint_rows.append({"seed": seed, "branch": branch, "external_step": step,
                                      "task": task, "n": len(rows),
                                      **{field: sum(int(r[field]) for r in rows) for field, _ in METRICS},
                                      "truncated": sum(int(r["truncated"]) for r in rows)})
        # Summary rows repeat the duration for task/evaluation-set subsets.
        # Count each actual evaluate() call once, keyed by branch and step.
        durations = {}
        for row in read_rows(sd / "evaluation_summary.jsonl"):
            key = (row["branch"], row["external_step"])
            value = row["evaluation_seconds"]
            if key in durations and durations[key] != value:
                raise ValueError("Repeated evaluation summaries disagree on duration")
            durations[key] = value
        train = read_rows(sd / "training_metrics.jsonl")
        screening = read_rows(sd / "screening.jsonl")
        cost_rows.append({"seed": seed, "executed_training_rounds": len(train),
                          "optimizer_updates": sum(bool(r["optimizer_updated"]) for r in train),
                          "training_generated_tokens": sum(r["generated_tokens"] for r in train),
                          "training_generation_seconds": sum(r["generation_seconds"] for r in train),
                          "training_update_seconds": sum(r["update_seconds"] for r in train),
                          "training_recorded_round_seconds": sum(r["elapsed_seconds"] for r in train),
                          "unique_evaluation_calls": len(durations),
                          "evaluation_seconds": sum(durations.values()),
                          "evaluation_responses": len(evaluations),
                          "evaluation_generated_tokens": sum(r["generated_tokens"] for r in evaluations),
                          "screening_responses": len(screening),
                          "screening_generated_tokens": sum(r["generated_tokens"] for r in screening),
                          "branch_restore_seconds": sum(r["restore_seconds"] for r in manifest["completed_branches"]
                                                        if r["seed"] == seed)})
    write_csv(out / "heldout_endpoint_counts.csv", endpoint_rows)
    write_csv(out / "measured_costs_by_seed.csv", cost_rows)
    write_csv(out / "training_segments.csv", report["all_training_segments"])
    return {"recorded_run_elapsed_seconds": manifest.get("elapsed_seconds"),
            "seed_costs": cost_rows,
            "limitations": ["Recorded run elapsed time is not provider queue time or interruption downtime.",
                            "Round elapsed time includes generation and update time; do not sum these overlapping columns.",
                            "Evaluation duration is deduplicated by branch and external step.",
                            "Screening duration and checkpoint-writing duration are not separately logged.",
                            "Equal rollout rounds do not imply equal token or wall-time cost."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--analysis", required=True, type=Path,
                        help="Completed qualification_analysis.json from analyze_qualification_training.py")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run, analysis, out = args.run.resolve(), args.analysis.resolve(), args.out.resolve()
    if out == run or run in out.parents:
        parser.error("Write plots outside the frozen raw run")
    report, manifest, config = validate_inputs(run, analysis)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.titleweight": "normal"})
    out.mkdir(parents=True, exist_ok=False)
    plot_exposure(report, config, out)
    for field, label in METRICS:
        plot_contrasts(report, out, field, label, f"qualification_{field}_contrasts")
    plot_reliable(report, config, out)
    write_csv(out / "paired_contrasts.csv", contrast_records(report))
    costs = export_counts_and_costs(report, run, manifest, config, out)
    (out / "measured_costs.json").write_text(json.dumps(costs, indent=2) + "\n")
    lines = ["# Completed qualification figures", "", report["decision"], "",
             "All figures use the completed audited run and saved paired statistics. "
             "They contain real observations only. These are development results; no recovery update was performed.", ""]
    for name, caption in CAPTIONS.items():
        lines += [f"## {name}", "", f"![{name}]({name}.png)", "", caption, ""]
    lines += ["## Source tables and interpretation", "",
              "The CSV files retain exact endpoint numerators and denominators, paired estimates, "
              "per-round placement opportunities, independent-cohort scores, training segments, and measured costs. "
              "Each seed is kept separate. Figures display the analysis file's existing intervals rather than "
              "selecting a different statistical procedure after inspecting results.", "",
              "Strict accuracy includes answer-format and completion rules. Numerical correctness is a diagnostic; "
              "inspect format changes and raw examples before attributing a loss to arithmetic competence. "
              "No caption claims that a gate guarantees publication, significance, or a grade.", "",
              "The reliable-set intervals condition on the selected cohort. Uncertainty in which questions "
              "would pass a new screening sample is not included. Random-control false-positive matching holds "
              "within its own output batch, not across entire divergent policy trajectories.", ""]
    (out / "FIGURES.md").write_text("\n".join(lines))
    artifact = {"status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
                "run_id": report["run_id"], "model_calls": 0,
                "analysis_sha256": sha(analysis), "raw_manifest_sha256": sha(run / "manifest.json"),
                "raw_checksum_index_sha256": sha(run / "checksums.json"),
                "plot_script_sha256": sha(__file__),
                "all_declared_eligibility_gates_passed": report["all_declared_eligibility_gates_passed"],
                "captions": CAPTIONS,
                "artifacts": {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (out / "plot_manifest.json").write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps({"status": "completed", "out": str(out), "figures": list(CAPTIONS), "model_calls": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
