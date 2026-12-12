"""Exact, generated arithmetic with disjoint operand pairs across all splits.

These are programmatically generated problems for actual model inference and
training. They are not simulated model outputs. No test-answer feedback is used
for learning. Neighbor subtraction never receives training rewards.
"""
import hashlib
import json
import random
from decimal import Decimal
from pathlib import Path

def build_splits(seed=20261129, train_n=512, dev_n=32, screen_n=128, test_n=256):
    rng = random.Random(seed)
    used = {(120,235),(275,640)}  # Exclude fixed prompt-demonstration pairs.
    result = {}
    for split,n in [("train",train_n),("dev",dev_n),("screen",screen_n),("test",test_n),("neighbor",test_n)]:
        rows = []
        task = "decimal_subtraction" if split == "neighbor" else "decimal_addition"
        while len(rows) < n:
            a,b = rng.randint(100,9999), rng.randint(100,9999)
            key = tuple(sorted((a,b)))
            if key in used:
                continue
            used.add(key)
            x,y = Decimal(a)/100, Decimal(b)/100
            gold = x-y if task.endswith("subtraction") else x+y
            op = "-" if task.endswith("subtraction") else "+"
            problem = f"Calculate {x:.2f} {op} {y:.2f}."
            rows.append({"task_id": f"{split}-{len(rows):05d}", "task":task,
                         "prompt":problem,"gold":f"{gold:.2f}","split":split,
                         "operands_cents":[a,b]})
        result[split] = rows
    return result

def save_splits(splits, directory):
    directory = Path(directory); directory.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for name,rows in splits.items():
        data = "".join(json.dumps(r,sort_keys=True)+"\n" for r in rows)
        path = directory/(name+".jsonl"); path.write_text(data)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory/"hashes.json").write_text(json.dumps(hashes,indent=2)+"\n")
    return hashes
