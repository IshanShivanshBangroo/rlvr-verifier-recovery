"""Recalculate the last column of Table 4 from the paired history counts."""
import csv
from pathlib import Path

folder = Path(__file__).resolve().parent / "fresh"
with (folder / "per_history.csv").open(newline="") as f:
    histories = list(csv.DictReader(f))
assert [row["seed"] for row in histories] == ["21173", "21271", "21379"]
assert all(int(row["questions"]) == 8192 for row in histories)
results = []
for omitted in histories:
    kept = [row for row in histories if row["seed"] != omitted["seed"]]
    net = sum(int(row["reset_correct"]) - int(row["keep_correct"]) for row in kept)
    pairs = sum(int(row["questions"]) for row in kept)
    effect = 100 * net / pairs
    results.append([omitted["seed"], net, pairs, effect, f"{effect:+.3f}"])
assert [r[-1] for r in results] == ["+0.476", "+0.043", "+0.238"]
with (folder / "leave_one_history_out.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["omitted_seed", "retained_net_correct", "retained_pairs", "effect_pp", "reported_pp"])
    writer.writerows(results)

