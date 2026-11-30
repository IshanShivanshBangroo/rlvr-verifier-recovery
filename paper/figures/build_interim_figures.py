#!/usr/bin/env python3
"""Plot verified saved discovery evaluations only; perform no model calls.

Run with Python plus NumPy and Matplotlib. By default the repository workspace
is two directories above this script. Pass --root to select another workspace.
Qualification and fresh research are kept separate. Missing observations are
recorded as missing, never assigned zero, and no final recovery result is made.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def saved_points(path):
    wanted = {("shared_clean", 5), ("clean", 35), ("shared_fault", 35), ("random", 35)}
    points = {}
    for line in path.open():
        row = json.loads(line)
        key = row["branch"], row["external_step"]
        if row["task"] != "decimal_addition" or row["evaluation_set"] != "test" or key not in wanted:
            continue
        values = points.setdefault(key, {})
        assert row["task_id"] not in values, "Repeated evaluation question"
        assert type(row["strict_correct"]) is bool
        values[row["task_id"]] = row["strict_correct"]
    return points


def bootstrap_check(left, right, resamples, seed):
    assert set(left) == set(right) and left
    ids = sorted(left)
    differences = np.array([int(left[i]) - int(right[i]) for i in ids])
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    for start in range(0, resamples, 128):
        end = min(start + 128, resamples)
        draws[start:end] = differences[rng.integers(len(ids), size=(end-start, len(ids)))].mean(axis=1)
    return differences.mean(), np.quantile(draws, [.025, .975], method="linear")


def build(root, out):
    source = root / "working/rlvr-recovery-followup"
    qualification_path = root / "finalization_audit/qualification_reanalysis_20261130/qualification_analysis.json"
    partial_path = root / "finalization_audit/partial_snapshot_supplement_check.json"
    partial_check_path = root / "review_audit/partial_discovery_check.json"
    qualification, partial, partial_check = map(read, (qualification_path, partial_path, partial_check_path))
    assert qualification["status"] == "completed"
    assert partial["status"] == "partial_saved_snapshot_only" and partial["not_primary_analysis"] is True
    assert partial_check["score_or_reference_mismatches"] == 0
    qrun = source / "results/qualification_training_t4" / qualification["run_id"]
    rrun = source / "results/research_t4" / partial_check["run_id"]
    qindex = read(qrun / "checksums.json")
    assert digest(qrun / "checksums.json") == qualification["checksum_index_sha256"]
    assert digest(qrun / "manifest.json") == qualification["manifest_sha256"]
    sources = {str(path.relative_to(root)): digest(path) for path in (qualification_path, partial_path, partial_check_path)}
    accuracy, gaps = [], []
    categories = [("pre_fault", "shared_clean", 5), ("clean", "clean", 35),
                  ("systematic_fault", "shared_fault", 35), ("random_fault", "random", 35)]
    for seed in (173, 271, 1173):
        fresh = seed == 1173
        stage = "fresh_research_partial_snapshot" if fresh else "development_qualification"
        run = rrun if fresh else qrun
        path = run / f"seed_{seed}/evaluations.jsonl"
        actual_hash = digest(path)
        expected_hash = partial_check["evaluations_sha256"] if fresh else qindex[f"seed_{seed}/evaluations.jsonl"]
        assert actual_hash == expected_hash, "Verified raw evaluation file changed"
        sources[str(path.relative_to(root))] = actual_hash
        points = saved_points(path)
        n = 2048 if fresh else 256
        qseed = None if fresh else next(s for s in qualification["seed_results"] if s["seed"] == seed)
        for label, branch, step in categories:
            values = points.get((branch, step))
            if values is None:
                assert fresh and branch == "random", "Unexpected missing discovery observation"
            else:
                assert len(values) == n
            correct = None if values is None else sum(values.values())
            accuracy.append({"stage": stage, "run_id": run.name, "seed": seed, "questions": n,
                             "condition": label, "branch": branch, "external_round": step,
                             "status": "not_observed_in_saved_snapshot" if values is None else "observed",
                             "correct": "" if correct is None else correct,
                             "accuracy_percent": "" if correct is None else 100*correct/n,
                             "raw_evaluations_sha256": actual_hash})
        for contrast, left_key in (("clean_minus_faulty", ("clean", 35)),
                                   ("pre_fault_minus_faulty", ("shared_clean", 5))):
            left, right = points[left_key], points[("shared_fault", 35)]
            saved = partial[contrast + "_at_discovery"] if fresh else qseed["contrasts"]["decimal_addition"][contrast]["strict_correct"]
            estimate = saved["difference_pp"] if fresh else 100*saved["left_minus_right"]
            ci = saved["exploratory_paired_question_95ci_pp"] if fresh else [100*x for x in saved["bootstrap_95ci"]]
            assert sum(left.values()) == saved["left_correct"] and sum(right.values()) == saved["right_correct"]
            empirical, reproduced = bootstrap_check(left, right, saved["bootstrap_resamples"], saved["bootstrap_seed"])
            assert np.isclose(empirical*100, estimate, atol=1e-12) and np.allclose(reproduced*100, ci, atol=1e-12)
            gaps.append({"stage": stage, "run_id": run.name, "seed": seed, "questions": n,
                         "contrast": contrast, "difference_pp": estimate, "lower_95_pp": ci[0], "upper_95_pp": ci[1],
                         "left_correct": sum(left.values()), "right_correct": sum(right.values()),
                         "bootstrap_resamples": saved["bootstrap_resamples"], "bootstrap_seed": saved["bootstrap_seed"],
                         "role": "post_launch_exploratory_partial_snapshot" if fresh else "development_descriptive",
                         "uncertainty_scope": "paired question sampling conditional on one fixed trained policy pair; pointwise; no multiplicity correction",
                         "discovery_point_gate_above_5pp": estimate > 5 if contrast == "clean_minus_faulty" else "not_applicable"})

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "interim_absolute_accuracy.csv", accuracy)
    write_csv(out / "interim_paired_gaps.csv", gaps)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.6), sharey=True)
        colors = ["#687680", "#277757", "#a44735", "#9b7228"]
        names = ["Before fault\nround 5", "Clean verifier\nround 35", "Systematic fault\nround 35", "Random fault\nround 35"]
        for ax, seed in zip(axes, (173, 271, 1173)):
            rs = [r for r in accuracy if r["seed"] == seed]
            for y, row, color in zip((3, 2, 1, 0), rs, colors):
                if row["status"] == "observed":
                    value = row["accuracy_percent"]
                    ax.barh(y, value, height=.62, color=color)
                    label = (Decimal(100) * Decimal(row["correct"]) / Decimal(row["questions"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    ax.text(value-3, y, f"{label}%\n{row['correct']}/{row['questions']}", ha="right", va="center", color="white", fontsize=8.5)
                else:
                    ax.text(4, y, "Not observed\nin saved snapshot", ha="left", va="center", fontsize=8.5, color="#555555")
            ax.set(xlim=(0,100), xticks=(0,50,100), yticks=(3,2,1,0), yticklabels=names, ylim=(-.6,3.6), xlabel="Accuracy (%)")
            ax.grid(axis="x", alpha=.16)
            ax.set_axisbelow(True)
            ax.set_title(f"Seed {seed}\n" + ("Fresh 2,048 questions" if seed == 1173 else "Development 256 questions"), fontsize=9.5, pad=12)
        fig.suptitle("Saved addition accuracy before and after fault exposure", x=.02, y=.97, ha="left", fontsize=11, fontweight="bold")
        fig.text(.02,.08,"The two development seeds share their test set. The fresh seed uses a separate test set.\nNo pooled estimate or completed recovery endpoint is shown. Missing results are not zeros.", fontsize=8.3, va="bottom")
        fig.subplots_adjust(left=.18,right=.97,bottom=.23,top=.76,wspace=.14)
        for ext in ("png","pdf"):
            fig.savefig(out / ("interim_absolute_accuracy."+ext), dpi=300)
        plt.close(fig)

        fig, axes = plt.subplots(1,2,figsize=(7.2,4.8),sharey=True)
        for ax, contrast, title in zip(axes,("clean_minus_faulty","pre_fault_minus_faulty"),
                                      ("A  Clean minus faulty at round 35", "B  Pre-fault minus faulty")):
            for y, seed in zip((2,1,0),(173,271,1173)):
                row = next(r for r in gaps if r["seed"]==seed and r["contrast"]==contrast)
                m,lo,hi = (row[k] for k in ("difference_pp","lower_95_pp","upper_95_pp"))
                color = "#70478b" if seed==1173 else "#226486"
                ax.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt="D" if seed==1173 else "o",color=color,
                            capsize=4,markersize=5,linewidth=1.7)
                ax.text((lo+hi)/2,y+.18,f"{m:.2f} [{lo:.2f}, {hi:.2f}]",ha="center",fontsize=8.2,color=color)
            ax.axvline(0,color="#707070",linewidth=.8)
            if contrast=="clean_minus_faulty":
                ax.axvline(5,color="#b07b21",linestyle="--",linewidth=1)
                ax.text(5,2.56,"5 pp point gate",ha="center",fontsize=8,color="#855a15")
            ax.axhline(.5,color="#cccccc",linewidth=.7)
            ax.set(xlim=(-2,17),ylim=(-.45,2.8),xticks=(0,5,10,15),yticks=(2,1,0),
                   yticklabels=("Development 173\nn = 256","Development 271\nn = 256","Fresh 1173\nn = 2,048"),xlabel="Difference (percentage points)")
            ax.set_title(title,fontsize=9.4,pad=13)
            ax.grid(axis="x",alpha=.12)
        fig.suptitle("Discovery deficit and loss from pre-fault performance differ",x=.02,y=.97,ha="left",fontsize=11,fontweight="bold")
        fig.text(.02,.035,"Points and 95% paired-question bootstrap intervals condition on each fixed policy pair.\nDevelopment intervals are descriptive; fresh-seed intervals are post-launch exploratory.\nThe five-point discovery gate uses the observed difference in A, not the interval bounds.\nNo uncertainty over future training seeds is estimated; there is no pooled result.",fontsize=8.2,va="bottom")
        fig.subplots_adjust(left=.20,right=.99,bottom=.28,top=.78,wspace=.23)
        for ext in ("png","pdf"):
            fig.savefig(out / ("interim_discovery_gaps."+ext),dpi=300)
        plt.close(fig)
    receipt={"role":"verified_saved_discovery_evidence_not_final_recovery_results","model_calls":0,"training_updates":0,
             "sources_sha256":sources,"paired_intervals_independently_reproduced":len(gaps),
             "accuracy_observed_rows":sum(r["status"]=="observed" for r in accuracy),"accuracy_missing_rows":sum(r["status"]!="observed" for r in accuracy),
             "files":{p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="figure_provenance.json"}}
    (out/"figure_provenance.json").write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({"status":"completed","output":str(out),"reproduced_intervals":len(gaps),"model_calls":0}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    build(args.root.resolve(),args.out.resolve())
