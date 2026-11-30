#!/usr/bin/env python3
"""Post-hoc paired endpoint checks on saved responses; no new model calls."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import scipy
from scipy.stats import binomtest

SCORER_PATH = Path(__file__).with_name("audit_scoring_independent.py")
SPEC = importlib.util.spec_from_file_location("independent_scoring", SCORER_PATH)
SCORER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCORER)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired_counts(branch, reference):
    if set(branch) != set(reference) or not branch:
        raise ValueError("Endpoints require the same nonempty problem set")
    counts = {"both_correct": 0, "branch_only_correct": 0,
              "reference_only_correct": 0, "both_wrong": 0}
    for task_id in branch:
        b, r = branch[task_id], reference[task_id]
        if type(b) is not bool or type(r) is not bool:
            raise ValueError("Endpoint scores must be Boolean")
        key = ("both_correct" if b and r else "branch_only_correct" if b else
               "reference_only_correct" if r else "both_wrong")
        counts[key] += 1
    return counts


def exact_mcnemar(branch_only, reference_only):
    if min(branch_only, reference_only) < 0:
        raise ValueError("Discordance counts cannot be negative")
    total = branch_only + reference_only
    # With no discordant pair there is no conditional information about direction.
    return 1.0 if total == 0 else float(binomtest(branch_only, total, 0.5,
                                               alternative="two-sided").pvalue)


def holm_adjust(pvalues):
    if not pvalues or any(not 0 <= p <= 1 for p in pvalues):
        raise ValueError("Holm correction requires nonempty valid p values")
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def zero_discordance_upper(n, confidence=0.95):
    if type(n) is not int or n <= 0 or not 0 < confidence < 1:
        raise ValueError("A positive sample size and valid confidence are required")
    # Exact one-sided binomial bound from P(X=0)=(1-p)^n.
    return -math.expm1(math.log1p(-confidence) / n)


def analyze(run):
    run = Path(run).resolve()
    manifest = json.loads((run / "manifest.json").read_text())
    config = json.loads((run / "config.json").read_text())
    splits = json.loads((run / "splits.json").read_text())
    checksums = json.loads((run / "checksums.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("A complete run is required")
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(canonical.encode()).hexdigest() != manifest["config_sha256"]:
        raise ValueError("Scientific configuration hash mismatch")
    if sha(run / "splits.json") != manifest["split_sha256"]:
        raise ValueError("Frozen split hash mismatch")
    if set(manifest["completed_seeds"]) != set(config["seeds"]):
        raise ValueError("Not every configured seed completed")
    final_step = config["clean_steps"] + config["fault_steps"] + config["recovery_steps"]
    expected = {r["task_id"]: r for split in ("test", "neighbor") for r in splits[split]}
    if len(expected) != len(splits["test"]) + len(splits["neighbor"]):
        raise ValueError("Duplicate frozen task identities")
    tasks = sorted({r["task"] for r in expected.values()})
    all_comparisons, raw_hashes = [], {}
    endpoint_records = 0
    for seed in config["seeds"]:
        path = run / f"seed_{seed}/evaluations.jsonl"
        relative = str(path.relative_to(run))
        raw_hashes[relative] = sha(path)
        if raw_hashes[relative] != checksums[relative]:
            raise ValueError("Evaluation response hash mismatch")
        responses = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        endpoints = {}
        for branch in config["branches"]:
            selected = [r for r in responses if r["external_step"] == final_step and
                        r["branch"] == branch and r["evaluation_set"] == "test"]
            if len(selected) != len(expected) or {r["task_id"] for r in selected} != set(expected):
                raise ValueError("Endpoint does not contain every unique held-out problem")
            endpoints[branch] = {task: {} for task in tasks}
            for row in selected:
                gold = expected[row["task_id"]]
                if row["seed"] != seed or row["sample_index"] != 0 or any(
                        row[k] != gold[k] for k in ("prompt", "gold", "task", "operands_cents")):
                    raise ValueError("Endpoint identity differs from frozen problem")
                fresh = SCORER.independent_score(row["text"], row["gold"], row["truncated"])
                if any(row[k] != fresh[k] for k in SCORER.BOOLEAN_FIELDS):
                    raise ValueError("Endpoint scores fail independent rescoring")
                endpoints[branch][row["task"]][row["task_id"]] = fresh["strict_correct"]
                endpoint_records += 1
        contrasts = [(b, "clean") for b in config["branches"] if b != "clean"]
        contrasts.append(("rollback", "continue"))
        for branch, reference in contrasts:
            for task in tasks:
                b, r = endpoints[branch][task], endpoints[reference][task]
                n = len(b)
                counts = paired_counts(b, r)
                discordant = counts["branch_only_correct"] + counts["reference_only_correct"]
                primary = branch == "rollback" and reference == "continue"
                all_comparisons.append({
                    "seed": seed, "task": task, "external_step": final_step,
                    "branch": branch, "reference": reference, "recovery_comparison_family": primary,
                    "paired_problems": n, **counts, "discordant_pairs": discordant,
                    "branch_correct": sum(b.values()), "reference_correct": sum(r.values()),
                    "accuracy_difference_pp": 100 * (sum(b.values()) - sum(r.values())) / n,
                    "exact_two_sided_mcnemar_p": exact_mcnemar(
                        counts["branch_only_correct"], counts["reference_only_correct"]),
                    "holm_family_p": None,
                    "zero_discordance_one_sided_95_upper": zero_discordance_upper(n) if discordant == 0 else None,
                })
    primary = [row for row in all_comparisons if row["recovery_comparison_family"]]
    if len(primary) != 4:
        raise ValueError("This declared sensitivity family requires two seeds and two tasks")
    for row, adjusted in zip(primary, holm_adjust([r["exact_two_sided_mcnemar_p"] for r in primary])):
        row["holm_family_p"] = adjusted
    return {
        "status": "completed", "analysis_type": "post_hoc_endpoint_statistical_sensitivity",
        "preregistered": False, "new_model_calls": 0, "training_updates": 0,
        "run_id": run.name, "run_stage": manifest["stage"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint_records_independently_rescored": endpoint_records,
        "contrasts": all_comparisons,
        "holm_family": "Four rollback-minus-continuation endpoints: two tasks by two training seeds",
        "input_sha256": {"manifest.json": sha(run / "manifest.json"),
                         "config.json": sha(run / "config.json"),
                         "splits.json": sha(run / "splits.json"),
                         "checksums.json": sha(run / "checksums.json"), **raw_hashes},
        "script_sha256": sha(__file__), "independent_scorer_sha256": sha(SCORER_PATH),
        "scipy_version": scipy.__version__,
        "interpretation": [
            "Exact McNemar p values condition on the discordant-pair count and test equal directional probabilities. No discordant pairs receive p=1 by convention; this supplies no evidence of equivalence.",
            "Holm adjustment covers only the four stated rollback-versus-continuation endpoint contrasts. Other p values are descriptive, unadjusted exploratory diagnostics.",
            "These post-hoc checks do not turn development data into an independent confirmatory experiment.",
            "Binomial inference assumes independent sampled problems with a common underlying discordance probability; the fixed arithmetic test set alone does not guarantee this population model.",
            "The zero-discordance bound applies to disagreement of binary correctness, not token-level answer identity. It is not an accuracy-difference confidence interval or an equivalence test.",
            "Each seed uses the same frozen problem set. Results are not pooled across seeds, and within-seed problem inference does not measure between-training-seed uncertainty.",
        ],
    }


def write_report(out, report):
    primary = [r for r in report["contrasts"] if r["recovery_comparison_family"]]
    lines = ["# Endpoint sensitivity analysis", "",
        "This supplementary analysis reuses the completed development run. It makes no model calls and does not change the original outputs or bootstrap estimates. The analysis was selected after seeing the results and is exploratory.", "",
        "## Paired rollback-versus-continuation endpoints", "",
        "Each count uses the same held-out problems evaluated under both branches; sample sizes are retained in the CSV. Branch-only means rollback correct and continuation wrong; reference-only means the reverse.", "",
        "| Seed | Task | Both correct | Rollback only | Continue only | Both wrong | Exact two-sided p | Holm-adjusted p |",
        "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in primary:
        lines.append(f"| {r['seed']} | {r['task'].replace('decimal_', '')} | {r['both_correct']} | {r['branch_only_correct']} | {r['reference_only_correct']} | {r['both_wrong']} | {r['exact_two_sided_mcnemar_p']:.3f} | {r['holm_family_p']:.3f} |")
    nonrejected = all(r["holm_family_p"] >= 0.05 for r in primary)
    decision = ("None of the four rollback-versus-continuation comparisons rejects equal directional chances at the 5% level after Holm adjustment. No endpoint advantage is established by these tests."
                if nonrejected else "At least one comparison rejects equal directional chances at the 5% level after Holm adjustment. Its scope remains the observed development setting and stated sampling model.")
    lines += ["", "The exact test is the binomial form of McNemar's test on discordant pairs. Its null is equal chances of either direction among discordant problems. " + decision + " A failure to reject does not establish that the strategies are equivalent.", "",
        "## Why a zero-width bootstrap interval is insufficient", ""]
    zeros = [r for r in report["contrasts"] if r["discordant_pairs"] == 0]
    for r in zeros:
        upper = r["zero_discordance_one_sided_95_upper"]
        lines.append(f"For seed {r['seed']}, {r['task'].replace('decimal_', '')}, {r['branch']} versus {r['reference']} has zero binary-correctness disagreements in {r['paired_problems']} problems. Under an independent, identically distributed problem-sampling model, the exact one-sided 95% upper bound on the population disagreement probability is **{100*upper:.3f}%**.")
        lines.append("")
    n = math.ceil(math.log(0.05) / math.log(0.95))
    lines += ["The bound follows from `P(no disagreements) = (1-p)^n`, giving `p_upper = 1 - 0.05^(1/n)`. A paired bootstrap of a sample containing only zero differences always resamples zeros. Its zero-width interval therefore describes that empirical sample but supplies no new information about unobserved disagreements.", "",
        f"A bound above 5% does not meet the proposed five-percentage-point margin by this conservative disagreement criterion. At least {n} independent problems with zero disagreements would be needed just to lower this one-sided bound below 5%. That number is not a general power calculation, does not guarantee accuracy equivalence, and does not replace independent training seeds or the full recovery criterion.", "",
        "## Consequences for the project", "",
        "Complete paired records and successful independent rescoring strengthen the credibility of a development experiment. These tests alone cannot establish population equivalence, general recovery superiority, or absence of a verifier effect. A larger independent study should set its uncertainty target in advance and retain the same problem pairing across branches.", "",
        "The CSV includes every final branch-versus-clean comparison as well as the four rollback-versus-continuation comparisons. Branch-versus-clean p values remain unadjusted and descriptive. Addition is the target task; subtraction remains a secondary spread measure. The post-hoc adjustment includes both tasks. The two seeds share the same problem set; no cross-seed pooling is performed. Source hashes, raw-file hashes and exact software versions are retained in the JSON record.", ""]
    (out / "ENDPOINT_SENSITIVITY.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run, out = args.run.resolve(), args.out.resolve()
    if out == run or run in out.parents:
        parser.error("Output must remain outside the raw run")
    report = analyze(run)
    out.mkdir(parents=True, exist_ok=False)
    (out / "sensitivity.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (out / "paired_endpoint_tests.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["contrasts"][0]))
        writer.writeheader(); writer.writerows(report["contrasts"])
    write_report(out, report)
    print(json.dumps({"status": report["status"], "paired_comparisons": len(report["contrasts"]),
                      "endpoint_records_rescored": report["endpoint_records_independently_rescored"],
                      "new_model_calls": 0, "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
