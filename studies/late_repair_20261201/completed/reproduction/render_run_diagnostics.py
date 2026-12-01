#!/usr/bin/env python3
"""Render post-run exploratory diagnostics from verified derived CSV tables.

Does not load models, call services, resample questions, fit curves or change
scientific inputs. Lines connect recorded observations without smoothing.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

SEEDS = (1173, 1271, 1379)
BRANCHES = ("clean", "never_fixed", "continue", "rollback")
LABELS = {"clean": "Clean", "never_fixed": "Never corrected",
          "continue": "Corrected continuation", "rollback": "Full-state rollback"}
COLORS = {"clean": "#50545A", "never_fixed": "#D55E00",
          "continue": "#0072B2", "rollback": "#009E73"}
MARKERS = {"clean": "D", "never_fixed": "^", "continue": "o", "rollback": "s"}
ROLE = "derived_postrun_exploratory"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, field):
    value = float(row[field])
    require(math.isfinite(value), f"Invalid numeric field {field}")
    return value


def integer(row, field):
    value = number(row, field)
    require(value == int(value), f"Nonintegral field {field}")
    return int(value)


def close(a, b, label):
    require(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8), f"Inconsistent {label}")


def verified_tables(directory):
    directory = Path(directory)
    receipt_path = directory / "diagnostic_export_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    require(receipt.get("status") == "complete" and receipt.get("analysis_role") == ROLE,
            "A completed post-run diagnostic receipt is required")
    require(receipt.get("inputs_unchanged") is True and
            receipt.get("input_sha256_before") == receipt.get("input_sha256_after"),
            "Diagnostic extraction did not preserve its inputs")
    require(receipt.get("model_calls") == 0 and receipt.get("training_updates") == 0 and
            receipt.get("bootstrap_resamples") == 0, "Unexpected diagnostic computations")
    require(receipt.get("counts") == dict(evaluation_records=147456, training_responses=23040,
            training_rounds=360, work_rows=48, reward_rows=360), "Diagnostic coverage differs")
    require(receipt.get("fixed_training_histories") == list(SEEDS) and
            receipt.get("new_training_seeds") is False, "Training-history scope differs")
    names = ("accuracy_by_incremental_work.csv", "training_reward_and_correctness.csv")
    hashes = {name: digest(directory / name) for name in names}
    require(hashes == receipt.get("output_sha256"), "CSV bytes differ from export receipt")
    hashes[receipt_path.name] = digest(receipt_path)
    work_rows, reward_rows = (table(directory / name) for name in names)
    work, rewards = {}, {}
    for rows, index, rounds in ((work_rows, work, (0, 10, 20, 30)),
                                (reward_rows, rewards, range(1, 31))):
        for row in rows:
            key = (integer(row, "seed"), row["branch"], integer(row, "followup_round"))
            require(key[0] in SEEDS and key[1] in BRANCHES and key[2] in rounds and
                    key not in index and row["analysis_role"] == ROLE, "Invalid table identity")
            index[key] = row
        require(set(index) == {(s, b, r) for s in SEEDS for b in BRANCHES for r in rounds},
                "Incomplete table coverage")
    for (seed, branch, rnd), row in rewards.items():
        require(integer(row, "training_response_n") == 64, "Training denominator differs")
        accepted, correct, false = (integer(row, key) for key in
                                   ("accepted_reward_count", "strict_correct_count", "false_award_count"))
        require(0 <= correct <= accepted <= 64 and accepted == correct + false,
                "Reward decomposition differs")
        for field, count in (("actual_reward_acceptance_pct", accepted),
                             ("sampled_training_strict_correct_pct", correct),
                             ("false_award_pct_of_training_responses", false)):
            close(number(row, field), 100 * count / 64, field)
        expected_mode = "systematic" if branch == "never_fixed" else "clean"
        require(row["reward_mode"] == expected_mode, "Unexpected reward mode")
        if expected_mode == "clean":
            require(false == 0, "False award under the exact reward condition")
        require(integer(row, "generated_training_tokens") > 0 and
                integer(row, "optimizer_updated") in (0, 1) and
                number(row, "recorded_training_round_seconds") >= 0, "Invalid work measurement")
    for (seed, branch, rnd), row in work.items():
        require(integer(row, "addition_n") == 2048 and row["evaluation_set"] == "fresh_holdout",
                "Heldout denominator or provenance differs")
        correct = integer(row, "addition_correct")
        require(0 <= correct <= 2048, "Heldout correct count out of bounds")
        close(number(row, "heldout_addition_accuracy_pct"), 100 * correct / 2048, "heldout accuracy")
        earlier = [rewards[seed, branch, r] for r in range(1, rnd + 1)]
        for cumulative, increment in (("cumulative_new_training_tokens", "generated_training_tokens"),
                                      ("cumulative_actual_optimizer_updates", "optimizer_updated"),
                                      ("cumulative_recorded_training_round_seconds", "recorded_training_round_seconds")):
            close(number(row, cumulative), sum(number(x, increment) for x in earlier), cumulative)
    return work, rewards, hashes, receipt


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#ABB2BA", "axes.labelcolor": "#172A3A",
        "xtick.color": "#344350", "ytick.color": "#344350", "text.color": "#172A3A",
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white"})


def save(fig, out, name):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def accuracy_figure(work, out):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.2), sharex=True, sharey=True)
    values = [number(row, "heldout_addition_accuracy_pct") for row in work.values()]
    lower = max(0, 5 * math.floor((min(values) - 3) / 5))
    max_tokens = max(number(row, "cumulative_new_training_tokens") for row in work.values()) / 1000
    for seed, ax in zip(SEEDS, axes):
        for branch in BRANCHES:
            rows = [work[seed, branch, r] for r in (0, 10, 20, 30)]
            ax.plot([number(row, "cumulative_new_training_tokens") / 1000 for row in rows],
                    [number(row, "heldout_addition_accuracy_pct") for row in rows],
                    color=COLORS[branch], marker=MARKERS[branch], ms=5, lw=1.9,
                    linestyle="--" if branch == "clean" else "-", label=LABELS[branch])
        ax.set(title=f"History {seed}", xlabel="Additional generated training tokens (thousands)",
               xlim=(-.4, max_tokens + .6), ylim=(lower, 100))
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.yaxis.set_major_locator(MultipleLocator(5))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        ax.grid(axis="y", color="#E4E8EC", linewidth=.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Heldout addition accuracy (%)")
    handles = [Line2D([0], [0], color=COLORS[b], marker=MARKERS[b], lw=1.9,
                     linestyle="--" if b == "clean" else "-", label=LABELS[b]) for b in BRANCHES]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .91), ncol=4, frameon=False)
    fig.suptitle("Addition accuracy by additional training tokens", fontsize=15, weight="bold", y=.995)
    fig.text(.5, .048,
        "Each point is a scheduled evaluation at round 0, 10, 20 or 30 on the same 2,048 addition questions.\n"
        "Lines connect observed checkpoints; they do not compare policies at matched token budgets or measure intervening accuracy.\n"
        "Post-run exploratory display. Three existing training histories. Source-history work is excluded; no confidence intervals are added.",
        ha="center", va="center", fontsize=8.4, color="#46515B", linespacing=1.4)
    fig.subplots_adjust(top=.76, bottom=.24, left=.065, right=.985, wspace=.12)
    save(fig, out, "accuracy_by_training_tokens")


def reward_figure(rewards, out):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.2), sharex=True, sharey=True)
    reward_color, correct_color, area_color = COLORS["never_fixed"], "#16324F", "#F4C9AE"
    statistics = []
    for seed, ax in zip(SEEDS, axes):
        rows = [rewards[seed, "never_fixed", r] for r in range(1, 31)]
        x = list(range(1, 31))
        accepted = [number(row, "actual_reward_acceptance_pct") for row in rows]
        correct = [number(row, "sampled_training_strict_correct_pct") for row in rows]
        ax.fill_between(x, correct, accepted, color=area_color, alpha=.65, linewidth=0)
        ax.plot(x, accepted, color=reward_color, lw=1.6, marker="o", ms=2.4)
        ax.plot(x, correct, color=correct_color, lw=1.4, marker="o", ms=2.4)
        false_count = sum(integer(row, "false_award_count") for row in rows)
        total = 64 * len(rows)
        statistics.append(dict(seed=seed, branch="never_fixed", training_responses=total,
            accepted_reward_count=sum(integer(row, "accepted_reward_count") for row in rows),
            strict_correct_count=sum(integer(row, "strict_correct_count") for row in rows),
            false_award_count=false_count, false_award_pct=100 * false_count / total))
        ax.text(.04, .055, f"{false_count:,} / {total:,} false awards\n({100 * false_count / total:.1f}% of responses)",
                ha="left", va="bottom", fontsize=9, color="#6B3312", linespacing=1.35,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=3),
                transform=ax.transAxes)
        ax.set(title=f"History {seed}", xlabel="Additional rollout round", xlim=(.5, 30.5), ylim=(0, 105))
        ax.set_xticks([1, 10, 20, 30])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#E4E8EC", linewidth=.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Percentage of the same 64 training responses")
    handles = [Line2D([0], [0], color=reward_color, lw=2, label="Reward accepted"),
               Line2D([0], [0], color=correct_color, lw=2, label="Strictly correct"),
               Patch(facecolor=area_color, alpha=.65, label="Gap = false-award percentage")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .91), ncol=3, frameon=False)
    fig.suptitle("Faulty rewards stayed high while many sampled answers were wrong", fontsize=14, weight="bold", y=.995)
    fig.text(.5, .048,
        "Never-corrected branch only. Every round uses the same 64 responses for both rates; all 30 rounds are shown without smoothing.\n"
        "The shaded gap equals accepted but strictly incorrect responses divided by 64. This is training-sample correctness, not heldout accuracy.\n"
        "Post-run exploratory display. Clean, corrected-continuation and rollback branches recorded zero false awards in these additional rounds.",
        ha="center", va="center", fontsize=8.4, color="#46515B", linespacing=1.4)
    fig.subplots_adjust(top=.76, bottom=.24, left=.065, right=.985, wspace=.12)
    save(fig, out, "reward_vs_training_correctness")
    return statistics


def render(diagnostics, out):
    diagnostics, out = Path(diagnostics).resolve(), Path(out).resolve()
    require(out != diagnostics and diagnostics not in out.parents,
            "Figures must be separate from source diagnostic tables")
    work, rewards, hashes, source = verified_tables(diagnostics)
    out.mkdir(parents=True, exist_ok=True)
    style()
    accuracy_figure(work, out)
    statistics = reward_figure(rewards, out)
    require(all(digest(diagnostics / name) == value for name, value in hashes.items()),
            "Diagnostic inputs changed during rendering")
    files = [out / f"{stem}.{extension}" for stem in
             ("accuracy_by_training_tokens", "reward_vs_training_correctness")
             for extension in ("svg", "pdf", "png")]
    receipt = dict(status="complete", analysis_role=ROLE, source_sha256=hashes,
        renderer_sha256=digest(__file__), model_calls=0, training_updates=0, bootstrap_resamples=0,
        diagnostic_source_script_sha256=source["source_script_sha256"],
        plots=["Scheduled heldout addition accuracy versus incremental training tokens, separately for all three histories and four branches",
               "Actual reward acceptance versus strict correctness on the same training responses, never-corrected branch, all thirty rounds"],
        never_corrected_training_summary=statistics,
        output_sha256={p.name: digest(p) for p in files},
        validation="Verified source receipt hashes, complete row coverage, denominators, reward decomposition and cumulative-work joins",
        interpretation="Post-run descriptive diagnostics; no added inferential intervals, smoothing, model calls or selection of new endpoints.")
    (out / "diagnostic_render_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "complete", "figures": 2, "formats": ["svg", "pdf", "png"], "out": str(out)}))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    render(args.diagnostics, args.out)


if __name__ == "__main__":
    main()
