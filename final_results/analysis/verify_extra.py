"""Reproduce paired endpoint tests and optimizer work using the standard library."""
from collections import Counter, defaultdict
from csv import DictReader
from decimal import Decimal
from fractions import Fraction
from gzip import open as gzopen
from itertools import product
from math import comb, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = (1173, 1271, 1379)


def check(condition, context):
    if not condition:
        raise ValueError(f"Verification failed for {context}")


def paired(study, endpoint):
    # The main check independently rescores the underlying responses.
    by = defaultdict(dict)
    with gzopen(ROOT / "inputs" / (study + ".csv.gz"), "rt", encoding="utf-8", newline="") as f:
        for row in DictReader(f):
            arm = row["branch"]
            if (row["task"] != "decimal_addition" or int(row["round"]) != endpoint
                    or arm not in ("rollback", "continue")):
                continue
            q = (row["question"], row["left_cents"], row["right_cents"])
            bucket = by[int(row["seed"]), arm]
            check(q not in bucket and row["strict"] in ("0", "1"), (study, q))
            bucket[q] = int(row["strict"])
    check(set(by) == set(product(SEEDS, ("rollback", "continue"))), study)
    early = study == "early"
    filename = "per_seed_endpoint_tests.csv" if early else "per_seed_tests.csv"
    with (ROOT / "tables" / study / filename).open(encoding="utf-8", newline="") as f:
        archived = [x for x in DictReader(f) if x.get("task", "decimal_addition") == "decimal_addition"]
    check(len(archived) == 3 and {int(x["seed"]) for x in archived} == set(SEEDS), study)
    exact = {}
    for seed in SEEDS:
        left, right = by[seed, "rollback"], by[seed, "continue"]
        check(len(left) == 2048 and left.keys() == right.keys() == by[SEEDS[0], "rollback"].keys(), seed)
        pairs = Counter((left[k], right[k]) for k in left)
        a, b = pairs[1, 0], pairs[0, 1]
        n = a + b
        # Under the paired null the discordant wins follow Binomial(n, 1/2).
        tail = sum(comb(n, i) for i in range(min(a, b) + 1))
        exact[seed] = min(Fraction(1), Fraction(2 * tail, 2 ** n))
        data = next(x for x in archived if int(x["seed"]) == seed)
        if early:
            check(data["left"] == "rollback" and data["right"] == "continue", seed)
            fields = "left_correct right_correct paired_questions left_only_correct right_only_correct discordant_pairs both_correct both_wrong"
        else:
            fields = "rollback_correct continue_correct questions rollback_only continue_only discordant"
        expected = (sum(left.values()), sum(right.values()), 2048, a, b, n, pairs[1, 1], pairs[0, 0])
        check(tuple(int(data[k]) for k in fields.split()) == expected[:len(fields.split())], (study, seed))
        check(isclose(float(data["left_minus_right_pp" if early else "difference_pp"]),
                      100 * (a - b) / 2048, rel_tol=1e-13), (study, seed, "effect"))
    # Adjustment is separate within each three-history addition family.
    adjusted = {}
    running = Fraction(0)
    for i, seed in enumerate(sorted(SEEDS, key=exact.get)):
        running = min(Fraction(1), max(running, (3 - i) * exact[seed]))
        adjusted[seed] = running
    for data in sorted(archived, key=lambda row: int(row["seed"])):
        seed = int(data["seed"])
        raw = data["exact_two_sided_mcnemar_p" if early else "exact_mcnemar_p"]
        adj = data["holm_adjusted_p" if early else "holm_adjusted_p_three_seed_family"]
        check(isclose(float(raw), float(exact[seed]), rel_tol=1e-12), (study, seed, "McNemar"))
        check(isclose(float(adj), float(adjusted[seed]), rel_tol=1e-12), (study, seed, "Holm"))
        print(study, seed, f"McNemar {float(exact[seed]):.10g}, Holm {float(adjusted[seed]):.10g}")


def work():
    # Rounds, updates, skips, generated tokens and elapsed training seconds.
    expected = {
        "0.5B": (450, 315, 135, 244715, "4320.40"),
        "1.5B": (450, 230, 220, 242475, "7386.44"),
        "faulty_counter": (90, 44, 46, 48476, "1530.60"),
        "clean_counter": (90, 44, 46, 48554, "1557.30"),
    }
    arms = ("clean_keep", "clean_reset", "faulty_keep", "faulty_reset", "rewind_reset")
    groups = defaultdict(dict)
    with (ROOT / "tables" / "optimizer_work.csv").open(encoding="utf-8", newline="") as f:
        for row in DictReader(f):
            study, branch = row["study"], row["branch"]
            check(study in ("control", "0.5B", "1.5B"), study)
            key = branch if study == "control" else study
            index = (int(row["seed"]), branch, int(row["round"]))
            check(index not in groups[key] and row["updated"] in ("True", "False"), (key, index))
            groups[key][index] = row
    check(groups.keys() == expected.keys(), "work groups")
    for k, target in expected.items():
        histories = SEEDS if k == "0.5B" else (21173, 21271, 21379)
        branches = (k,) if k.endswith("_counter") else arms
        check(groups[k].keys() == set(product(histories, branches, range(1, 31))), (k, "coverage"))
        rows = groups[k].values()
        updates = sum(r["updated"] == "True" for r in rows)
        tokens = sum(int(r["generated_tokens"]) for r in rows)
        seconds = sum(Decimal(r["elapsed_seconds"]) for r in rows)
        total = (len(rows), updates, len(rows) - updates, tokens, f"{seconds:.2f}")
        check(total == target, (k, total, target))
        print(k, "rounds, updates, skips, tokens, seconds", *total)


if __name__ == "__main__":
    paired("early", 65)
    paired("late", 30)
    work()
