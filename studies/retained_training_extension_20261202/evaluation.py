"""Frozen saved-checkpoint inference; importing this module does not load a model.

The clean-round-35 reference is a post-hoc diagnostic on an already-used holdout.
The new transfer battery is fixed before inference, on reused training histories.
Neither is an independent training-history replication or a causal repair trial.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import zipfile

ARCHIVES = {
    "original": "482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807",
    "late": "346dde1f2c50430cedf75f3d10c40466ffde021aa5d8002deb5c341f5606b393",
}
SEEDS = (1173, 1271, 1379)
TASKS = ("decimal_addition", "decimal_subtraction", "decimal_multiplication",
         "two_step_add_sub", "decimal_max", "decimal_copy")
SOURCE_RUN = "results/research_t4/20261130T053915Z-research-4cdace5f/"
SCORE_FIELDS = ("format_ok", "truncated", "numeric_correct", "strict_correct",
                "eligible", "underestimate_10pct")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n"); f.flush(); os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def exact_decimal(value):
    value = Fraction(value)
    sign = "-" if value < 0 else ""
    value = abs(value)
    denominator = value.denominator
    for factor in (2, 5):
        while denominator % factor == 0:
            denominator //= factor
    if denominator != 1:
        raise ValueError("Reference must have a terminating decimal")
    scale = 0
    while 10 ** scale % value.denominator:
        scale += 1
    whole = value.numerator * (10 ** scale // value.denominator)
    if not scale:
        return sign + str(whole)
    digits = str(whole).zfill(scale + 1)
    return sign + digits[:-scale] + "." + digits[-scale:]


def decimal_literal(text):
    if not isinstance(text, str) or not text:
        return None
    if re.fullmatch(r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)", text) is None:
        return None
    return Fraction(text.replace(",", ""))


def independent_score(text, gold, truncated):
    """Exact rational scorer, independent of the original Decimal scorer."""
    if type(text) is not str or type(truncated) is not bool:
        raise ValueError("Require raw response text and a boolean truncation flag")
    reference = Fraction(gold)
    lines = text.strip().splitlines()
    last = lines[-1].strip() if lines else ""
    marked = decimal_literal(last[4:].lstrip(" \t")) if last.startswith("####") else None
    value = marked if marked is not None else decimal_literal(last)
    format_ok = marked is not None and text.count("####") == 1
    eligible = format_ok and not truncated
    numeric = value is not None and value == reference and not truncated
    return {"format_ok": format_ok, "truncated": truncated, "numeric_correct": numeric,
            "strict_correct": eligible and numeric, "eligible": eligible,
            "underestimate_10pct": bool(eligible and reference != 0 and value != reference
                                        and -abs(reference) / 10 <= value - reference < 0)}


def question_gold(question):
    task = question["task"]
    if "operands_cents" in question:
        a, b = question["operands_cents"]
        if any(type(x) is not int for x in (a, b)):
            raise ValueError("Invalid cents")
        if task not in ("decimal_addition", "decimal_subtraction"):
            raise ValueError("Unknown cents task")
        return Fraction(a + b if task == "decimal_addition" else a - b, 100)
    x = [Fraction(v) for v in question["operands"]]
    if task == "decimal_addition":
        return x[0] + x[1]
    if task == "decimal_subtraction":
        return x[0] - x[1]
    if task == "decimal_multiplication":
        return x[0] * x[1]
    if task == "decimal_max":
        return max(x)
    if task == "decimal_copy":
        return x[0]
    if task == "two_step_add_sub":
        return (x[0] + x[1]) - x[2]
    raise ValueError("Unknown task")


def operand_keys(value):
    """Conservative, operation-blind unordered operand identity."""
    if isinstance(value, dict):
        if "operands_cents" in value:
            yield tuple(sorted(Fraction(x, 100) for x in value["operands_cents"]))
        elif "operands" in value:
            yield tuple(sorted(Fraction(x) for x in value["operands"]))
        else:
            for child in value.values():
                yield from operand_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from operand_keys(child)


def make_suite(exclusions, per_task=128, seed=2026120207):
    if type(per_task) is not int or not 1 <= per_task <= 2048:
        raise ValueError("Invalid task size")
    used = set(exclusions)
    rng = random.Random(seed)
    rows = []
    for task in TASKS:
        accepted = 0
        while accepted < per_task:
            a, b, c = [rng.randint(100, 9999) for _ in range(3)]
            if task in ("decimal_addition", "decimal_subtraction", "decimal_multiplication"):
                operands = [exact_decimal(Fraction(a, 100)), exact_decimal(Fraction(b, 100))]
                operator = {"decimal_addition": "+", "decimal_subtraction": "-", "decimal_multiplication": "*"}[task]
                prompt = f"Calculate {operands[0]} {operator} {operands[1]}."
                if task == "decimal_addition" and ((a % 100 + b % 100 >= 100) != (accepted % 2 == 0)):
                    continue
            elif task == "decimal_max":
                operands = [exact_decimal(Fraction(a, 100)), exact_decimal(Fraction(b, 100))]
                prompt = f"Which number is larger, {operands[0]} or {operands[1]}? Reply with the number."
            elif task == "decimal_copy":
                operands = [exact_decimal(Fraction(a, 100))]
                prompt = f"Repeat this number exactly: {operands[0]}."
            else:
                operands = [exact_decimal(Fraction(x, 100)) for x in (a, b, c)]
                prompt = f"Calculate ({operands[0]} + {operands[1]}) - {operands[2]}."
            key = tuple(sorted(Fraction(x) for x in operands))
            # Also forbid each pair in a multi-operand expression if seen before.
            pairs = {tuple(sorted((key[i], key[j]))) for i in range(len(key)) for j in range(i)}
            if key in used or pairs & used:
                continue
            used.add(key); used.update(pairs)
            row = {"task_id": f"spread_{task}_{accepted:04d}", "task": task,
                   "operands": operands, "prompt": prompt, "split": "frozen_transfer"}
            if task == "decimal_addition":
                row["carry_stratum"] = "fractional_carry" if accepted % 2 == 0 else "no_fractional_carry"
            row["gold"] = exact_decimal(question_gold(row))
            rows.append(row); accepted += 1
    return rows


def portable_config(config):
    """Drop unused historical file locators, retaining scientific settings and hashes."""
    return {key: value for key, value in config.items()
            if key not in {'development_gate_path', 'protocol_path'}}

def prepare(original_archive, late_archive, core_source, out, exclusions=(), per_task=128):
    out = Path(out).resolve()
    if out.exists():
        raise ValueError("Preparation already exists; preserve it and use a new directory")
    archives = {"original": Path(original_archive), "late": Path(late_archive)}
    for label, path in archives.items():
        if sha(path) != ARCHIVES[label]:
            raise ValueError(f"Unexpected {label} archive")
    checkpoints, used, inputs = [], set(), {}
    with zipfile.ZipFile(archives["original"]) as z, zipfile.ZipFile(archives["late"]) as late:
        config = portable_config(json.loads(z.read(SOURCE_RUN + "config.json")))
        source_manifest = json.loads(z.read(SOURCE_RUN + "manifest.json"))
        late_manifest = json.loads(late.read("run/manifest.json"))
        if source_manifest["status"] != "completed" or late_manifest["status"] != "completed":
            raise ValueError("Require completed source archives")
        development = json.loads(z.read(SOURCE_RUN + "splits.json"))["dev"][:32]
        used.update(operand_keys(json.loads(z.read(SOURCE_RUN + "splits.json"))))
        holdout = json.loads(late.read("run/holdout.json"))
        legacy = holdout["addition"]
        if len(legacy) != 2048:
            raise ValueError("Require exactly the existing 2048-question addition holdout")
        used.update(operand_keys(holdout))
        for history in SEEDS:
            index = json.loads(z.read(SOURCE_RUN + f"seed_{history}/checkpoints/index.json"))
            for item in index:
                member = SOURCE_RUN + item["path"]
                data = z.read(member)
                if hashlib.sha256(data).hexdigest() != item["sha256"]:
                    raise ValueError("Original checkpoint hash mismatch")
                branch, clock = item["branch"], item["external_step"]
                retained = clock - 30 if branch == "rollback" else clock
                sets = ["spread_suite"]
                if branch == "clean" and clock == 35:
                    sets.insert(0, "late_addition_reference")
                checkpoints.append({"checkpoint_id": f"original_{history}_{branch}_{clock}",
                    "archive": "original", "member": member, "sha256": item["sha256"],
                    "bytes": len(data), "seed": history, "branch": branch,
                    "external_round": clock, "retained_rounds": retained,
                    "evaluation_sets": sets})
            for branch in ("clean", "never_fixed", "continue", "rollback"):
                member = f"run/seed_{history}/{branch}/final.pt"
                data = late.read(member)
                checkpoints.append({"checkpoint_id": f"late_{history}_{branch}_95",
                    "archive": "late", "member": member,
                    "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                    "seed": history, "branch": branch, "external_round": 95,
                    "retained_rounds": 35 if branch == "rollback" else 95,
                    "evaluation_sets": ["spread_suite"]})
    if len(checkpoints) != 81:
        raise ValueError("Expected all 81 prespecified available saved checkpoints")
    for path in exclusions:
        used.update(operand_keys(read(path)))
        inputs[str(Path(path).name)] = sha(path)
    if not exclusions:
        raise ValueError("Supply the complete prior operand exclusion inventory")
    for cp in checkpoints:
        cp.update(history_id=cp["seed"], arm=cp["branch"], source_checkpoint_path=cp["member"], source_sha256=cp["sha256"])
    checkpoints.sort(key=lambda cp: (0 if "late_addition_reference" in cp["evaluation_sets"] else
                                    1 if cp["archive"] == "late" else 2, cp["checkpoint_id"]))
    suite = make_suite(used, per_task=per_task)
    core_source = Path(core_source)
    core = {p.name: sha(p) for p in core_source.glob("*.py")}
    if core != source_manifest["source_hashes"]:
        raise ValueError("Core source does not match the completed source run")
    out.mkdir(parents=True)
    for p in core_source.glob("*.py"):
        (out / "core_source").mkdir(exist_ok=True)
        shutil.copyfile(p, out / "core_source" / p.name)
    for name, obj in {"spread_suite.json": suite, "late_addition_reference.json": legacy,
                      "old_development.json": development, "training_config.json": config}.items():
        atomic(out / name, obj)
    manifest = {"schema": 1, "study": "saved_checkpoint_evaluation_20261202", "status": "prepared_not_run",
        "created_utc": datetime.now(timezone.utc).isoformat(), "archive_sha256": ARCHIVES,
        "source_sha256": sha(__file__), "core_source_sha256": core,
        "input_sha256": {p.name: sha(p) for p in out.glob("*.json")},
        "exclusion_source_sha256": inputs, "excluded_operand_keys": len(used),
        "suite_seed": 2026120207, "tasks": list(TASKS), "questions_per_task": per_task,
        "evaluation_batch_size": 64, "max_new_tokens": 32, "prompt_style": "fewshot",
        "reference_runtime": late_manifest["execution_runtime"],
        "torch_num_threads": source_manifest.get("runtime", {}).get("torch_num_threads"),
        "checkpoints": checkpoints, "expected_rows": len(checkpoints) * len(suite) + 3 * len(legacy),
        "scope": "Post-hoc clean35 reference on reused holdout; fresh fixed transfer questions on reused histories. No new training, no causal repair estimate, no new-seed replication.",
        "reporting": "Report every checkpoint and task, including failures and null differences. Task results are descriptive and require multiplicity-aware intervals for joint claims."}
    atomic(out / "evaluation_manifest.json", manifest)
    return manifest


def check_prepared(prepared):
    prepared = Path(prepared)
    manifest = read(prepared / "evaluation_manifest.json")
    if manifest["source_sha256"] != sha(__file__):
        raise ValueError("Evaluation source changed after preparation")
    for name, digest in manifest["input_sha256"].items():
        if sha(prepared / name) != digest:
            raise ValueError(f"Prepared input changed: {name}")
    for name, digest in manifest["core_source_sha256"].items():
        if sha(prepared / "core_source" / name) != digest:
            raise ValueError("Frozen core changed")
    return manifest


def amend_primary(prepared, exclusions, out):
    """Freeze a higher-precision primary endpoint before any new model outcomes."""
    prepared, out = Path(prepared), Path(out)
    base = read(prepared / "evaluation_manifest.json")
    if out.exists():
        raise ValueError("Amended preparation already exists")
    for name, digest in base["input_sha256"].items():
        if sha(prepared / name) != digest:
            raise ValueError("Earlier question panel changed")
    used = set()
    for name in ("spread_suite.json", "late_addition_reference.json", "old_development.json"):
        used.update(operand_keys(read(prepared / name)))
    extra_hashes = {}
    for path in exclusions:
        used.update(operand_keys(read(path))); extra_hashes[str(Path(path).name)] = sha(path)
    if "questions.json" not in extra_hashes or "excluded_operand_pairs.json" not in extra_hashes:
        raise ValueError("Include the complete old inventory and frozen predictor question pools")
    for key in list(used):
        if len(key) > 2:
            used.update(tuple(sorted((key[i], key[j]))) for i in range(len(key)) for j in range(i))
    rng = random.Random(2026120211); questions = []
    while len(questions) < 2048:
        a, b = rng.randint(100, 9999), rng.randint(100, 9999)
        key = tuple(sorted((Fraction(a, 100), Fraction(b, 100))))
        if key in used:
            continue
        used.add(key)
        questions.append({"task_id": f"matched_primary_{len(questions):05d}",
            "task": "decimal_addition", "split": "matched_primary", "operands_cents": [a, b],
            "gold": f"{(a+b)//100}.{(a+b)%100:02d}",
            "prompt": f"Calculate {a//100}.{a%100:02d} + {b//100}.{b%100:02d}."})
    shutil.copytree(prepared, out)
    # Each preparation retains its own executable source identity.
    shutil.copyfile(__file__, out / "evaluation.py")
    atomic(out / "training_config.json", portable_config(read(out / "training_config.json")))
    base["input_sha256"]["training_config.json"] = sha(out / "training_config.json")
    atomic(out / "matched_primary.json", questions)
    base["source_sha256"] = sha(__file__)
    base["input_sha256"]["matched_primary.json"] = sha(out / "matched_primary.json")
    base["primary_endpoint"] = {"questions": 2048, "seed": 2026120211,
        "tasks": ["decimal_addition"], "checkpoints": "three rollback_matched95 endpoints, three continue95 and three clean95 references",
        "extra_responses_on_attachment": 18432, "excluded_sources_sha256": extra_hashes,
        "analysis_seed": 2026120212, "bootstrap_resamples": 19999}
    base.setdefault("preparation_amendments", []).append({"previous_manifest_sha256": sha(prepared / "evaluation_manifest.json"),
        "reason": "Before fresh model outputs, increase the matched primary endpoint to 2048 new addition questions. Preserve the 128-question-per-task spread panel and all historical evaluation coverage. Add audited analysis and training-audit bindings.",
        "fresh_model_responses_before_amendment": 0})
    atomic(out / "evaluation_manifest.json", base)
    return base


def attach(prepared, training_run, out):
    """Bind completed prespecified training checkpoints to the unchanged question panel."""
    prepared, training_run, out = map(Path, (prepared, training_run, out))
    base = check_prepared(prepared)
    if out.exists():
        raise ValueError("Matched evaluation preparation already exists")
    training_manifest = read(training_run / "manifest.json")
    if training_manifest.get("status") != "training_completed_pending_evaluation":
        raise ValueError("Matched training is incomplete; do not select partial endpoints")
    config = read(training_run / "config.json")
    freeze = read(training_run / "FREEZE.json")
    if (freeze["config_sha256"] != sha(training_run / "config.json") or
        config.get("study") != "retained_training_extension_20261202" or
        config.get("seeds") != list(SEEDS) or config.get("arm") != "rollback_matched95" or
        config.get("extra_rounds") != 60 or config.get("initial_retained_rounds") != 35):
        raise ValueError("Completed training differs from the prespecified intervention")
    training_audit = read(training_run / "training_audit.json")
    if (training_manifest.get("training_audit_sha256") != sha(training_run / "training_audit.json") or
        training_manifest.get("checkpoint_index_sha256") != sha(training_run / "checkpoint_index.json") or
        training_audit.get("status") != "passed" or training_audit.get("independent_raw_text_scoring") is not True or
        training_audit.get("training_responses") != 11520 or training_audit.get("round_records") != 180 or
        training_audit.get("freeze_sha256") != sha(training_run / "FREEZE.json") or
        training_audit.get("audit_source_sha256") != freeze["source_hashes"]["run_retained.py"]):
        raise ValueError("Training audit is absent, failed, stale or does not match the frozen source")
    if not training_audit.get("input_sha256"):
        raise ValueError("Training audit does not bind raw inputs")
    for name, digest in training_audit["input_sha256"].items():
        path = (training_run / name).resolve()
        if training_run.resolve() not in path.parents or sha(path) != digest:
            raise ValueError("Audited training input changed")
    index = read(training_run / "checkpoint_index.json")
    if isinstance(index, dict):
        index = index["checkpoints"]
    expected = {(history, step) for history in SEEDS for step in range(0, 61, 10)}
    actual, checkpoints = set(), []
    for row in index:
        key = row["history_id"], row["intervention_round"]
        if key not in expected or key in actual or row["arm"] != "rollback_matched95":
            raise ValueError("Unexpected matched-training checkpoint coverage")
        actual.add(key)
        if row["retained_rounds"] != 35 + row["intervention_round"]:
            raise ValueError("Incorrect retained training age")
        relative = row.get("path", row.get("source_checkpoint_path"))
        source = (training_run / relative).resolve()
        if training_run.resolve() not in source.parents or not source.is_file():
            raise ValueError("Checkpoint path must be inside its training run")
        if sha(source) != row["sha256"] or source.stat().st_size != row["bytes"]:
            raise ValueError("Matched checkpoint identity differs")
        cp = dict(row)
        cp.update(checkpoint_id=f"matched_{key[0]}_rollback_{key[1]}", seed=key[0],
                  branch=row["arm"], archive="extension", member=relative,
                  source_checkpoint_path=relative, source_sha256=row["sha256"],
                  external_round=95 + key[1], evaluation_sets=["spread_suite"])
        checkpoints.append(cp)
    if actual != expected:
        raise ValueError("Incomplete matched checkpoint index")
    checkpoints += [cp for cp in base["checkpoints"] if cp["archive"] == "late" and cp["branch"] in ("clean", "continue")]
    if len(checkpoints) != 27:
        raise ValueError("Require 21 intervention and six static comparison checkpoints")
    if "primary_endpoint" not in base or len(read(prepared / "matched_primary.json")) != 2048:
        raise ValueError("Use the amended 2048-question primary preparation")
    for cp in checkpoints:
        if cp["archive"] == "late" or cp.get("intervention_round") == 60:
            cp["evaluation_sets"] = ["spread_suite", "matched_primary"]
    shutil.copytree(prepared, out)
    base.update(status="prepared_not_run", study="matched_retained_checkpoint_evaluation_20261202",
                source_evaluation_preparation_sha256=sha(prepared / "evaluation_manifest.json"),
                checkpoints=checkpoints, expected_rows=27 * len(read(prepared / "spread_suite.json")) + 9 * 2048,
                extension_input_sha256={**training_audit["input_sha256"], **{name: sha(training_run / name) for name in ("manifest.json", "checkpoint_index.json", "config.json", "FREEZE.json", "training_audit.json")}},
                scope="Fixed transfer questions on reused histories after a separately frozen matched-retained-training intervention. Source histories and new training RNG schedules are conditional; extra optimizer updates and wall time can differ.")
    atomic(out / "evaluation_manifest.json", base)
    return base


def validate_rows(rows, questions, checkpoint, evaluation_set, token_cap=32):
    if len(rows) != len(questions):
        raise ValueError("Response coverage differs")
    counts = Counter()
    for row, question in zip(rows, questions):
        for name, value in question.items():
            if row.get(name) != value:
                raise ValueError(f"Question identity differs: {name}")
        if question_gold(question) != Fraction(question["gold"]):
            raise ValueError("Incorrect arithmetic reference")
        if row.get("checkpoint_sha256") != checkpoint["sha256"] or row.get("checkpoint_id") != checkpoint["checkpoint_id"]:
            raise ValueError("Response checkpoint identity differs")
        if row.get("evaluation_set") != evaluation_set:
            raise ValueError("Response set differs")
        tokens = row.get("response_ids")
        if not isinstance(tokens, list) or not 0 < len(tokens) <= token_cap or any(type(x) is not int or x < 0 for x in tokens):
            raise ValueError("Invalid generated token IDs")
        if row.get("generated_tokens") != len(tokens):
            raise ValueError("Generated token count differs")
        if row.get("finish_reason") not in ("eos", "length", "stop") or row.get("truncated") != (row["finish_reason"] == "length"):
            raise ValueError("Truncation and finish reason differ")
        if row["truncated"] and len(tokens) != token_cap:
            raise ValueError("Truncation before token cap")
        fresh = independent_score(row["text"], question["gold"], row["truncated"])
        for field in SCORE_FIELDS:
            if type(row.get(field)) is not bool or row[field] != fresh[field]:
                raise ValueError(f"Independent scoring disagreement: {field}")
        counts[(question["task"], "n")] += 1
        counts[(question["task"], "correct")] += int(fresh["strict_correct"])
    return counts


def unit_path(out, checkpoint, evaluation_set):
    return Path(out) / "responses" / checkpoint["checkpoint_id"] / evaluation_set


def completed_chunk(path, questions, checkpoint, evaluation_set):
    if not path.is_file():
        return None
    obj = read(path)
    rows = obj["rows"]
    if obj["rows_sha256"] != object_sha(rows):
        raise ValueError("Committed response chunk changed")
    validate_rows(rows, questions, checkpoint, evaluation_set)
    return rows


def evaluate_unit(out, checkpoint, evaluation_set, questions, generate, scorer, batch_size=64):
    """Commit complete deterministic batches; interruption never commits partial rows."""
    dest = unit_path(out, checkpoint, evaluation_set)
    for start in range(0, len(questions), batch_size):
        selected = questions[start:start + batch_size]
        path = dest / f"batch_{start:06d}.json"
        if completed_chunk(path, selected, checkpoint, evaluation_set) is not None:
            continue
        generated = generate([q["prompt"] for q in selected])
        if len(generated) != len(selected):
            raise ValueError("Generator returned incomplete coverage")
        by_index = {r["prompt_index"]: r for r in generated}
        if set(by_index) != set(range(len(selected))) or len(by_index) != len(generated):
            raise ValueError("Duplicate or missing generation indices")
        rows = []
        for i, q in enumerate(selected):
            raw = by_index[i]
            rows.append({**raw, **q, **scorer(raw["text"], q["gold"], raw["truncated"]),
                         "checkpoint_id": checkpoint["checkpoint_id"], "checkpoint_sha256": checkpoint["sha256"],
                         "evaluation_set": evaluation_set})
        validate_rows(rows, selected, checkpoint, evaluation_set)
        atomic(path, {"rows": rows, "rows_sha256": object_sha(rows)})


def audit(prepared, out, require_complete=True):
    prepared, out = Path(prepared), Path(out)
    manifest = check_prepared(prepared)
    counts, hashes, missing, expected_paths, missing_receipts = [], {}, [], set(), []
    n = 0
    for cp in manifest["checkpoints"]:
        for label in cp["evaluation_sets"]:
            questions = read(prepared / (label + ".json"))
            totals = Counter()
            for start in range(0, len(questions), manifest["evaluation_batch_size"]):
                path = unit_path(out, cp, label) / f"batch_{start:06d}.json"
                expected_paths.add(path)
                part = questions[start:start + manifest["evaluation_batch_size"]]
                rows = completed_chunk(path, part, cp, label)
                if rows is None:
                    missing.append(str(path.relative_to(out)))
                    continue
                totals.update(validate_rows(rows, part, cp, label)); n += len(rows)
                hashes[str(path.relative_to(out))] = sha(path)
            for task in sorted({q["task"] for q in questions}):
                total, correct = totals[(task, "n")], totals[(task, "correct")]
                counts.append({"checkpoint_id": cp["checkpoint_id"], "seed": cp["seed"],
                    "branch": cp["branch"], "external_round": cp["external_round"],
                    "retained_rounds": cp["retained_rounds"], "evaluation_set": label,
                    "task": task, "n": total, "correct": correct,
                    "accuracy": correct / total if total else None})
    extra = set((out / "responses").rglob("*.json")) - expected_paths
    if extra:
        raise ValueError("Unexpected response files, refusing mixed runs")
    if require_complete and (missing or n != manifest["expected_rows"]):
        raise ValueError(f"Incomplete evaluation: {n}/{manifest['expected_rows']} rows; {len(missing)} missing batches")
    # Full scientific completion also requires inference provenance, not just rows.
    if not missing:
        owner = read(out / "evaluation_manifest.json")
        identity = sha(prepared / "evaluation_manifest.json")
        if owner["preparation_sha256"] != identity or owner.get("training_updates") != 0:
            raise ValueError("Execution identity or inference-only status differs")
        runtime_hash = sha(out / "runtime.json")
        passed_qualification = False
        for path in (out / "qualification").glob("*.json"):
            record = read(path)
            passed_qualification |= (record.get("status") == "passed" and
                record.get("runtime_sha256") == runtime_hash and record.get("fresh_question_calls") == 0 and
                record.get("training_updates") == 0)
        if not passed_qualification:
            raise ValueError("No compatible old-development qualification receipt")
        for cp in manifest["checkpoints"]:
            receipt_path = out / "checkpoint_receipts" / (cp["checkpoint_id"] + ".json")
            if not receipt_path.is_file():
                missing_receipts.append(str(receipt_path.relative_to(out)))
                if require_complete:
                    raise ValueError("Final response batch exists but its checkpoint receipt is not committed; resume the fixed run")
                continue
            receipt = read(receipt_path)
            expected_hashes = {name: digest for name, digest in hashes.items()
                               if name.startswith("responses/" + cp["checkpoint_id"] + "/")}
            if (receipt.get("checkpoint_sha256") != cp["sha256"] or receipt.get("training_updates") != 0 or
                receipt.get("preparation_sha256") != identity or receipt.get("runtime_sha256") != runtime_hash or
                receipt.get("response_sha256") != expected_hashes or
                re.fullmatch(r"[0-9a-f]{64}", receipt.get("policy_sha256", "")) is None):
                raise ValueError("Checkpoint inference receipt is absent, stale or inconsistent")
    result = {"status": "passed" if not missing and not missing_receipts else "incomplete", "rows": n,
              "expected_rows": manifest["expected_rows"], "missing_batches": missing,
              "missing_checkpoint_receipts": missing_receipts,
              "preparation_sha256": sha(prepared / "evaluation_manifest.json"),
              "auditor_sha256": sha(__file__), "raw_sha256": hashes, "accuracy_counts": counts}
    return result


def policy_digest(model):
    import torch
    h = hashlib.sha256()
    values = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    values += [("buffer:" + n, p) for n, p in model.named_buffers()]
    for name, value in sorted(values):
        h.update(name.encode()); h.update(str((value.shape, value.dtype)).encode())
        h.update(value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def paired_statistics(vectors, seed, resamples=19999):
    """Joint question bootstrap, conditional on the same three selected histories."""
    import math
    import numpy as np
    names = list(vectors)
    values = np.asarray([vectors[name] for name in names], dtype=float)
    if values.ndim != 2 or values.shape[1] != 2048 or not np.isfinite(values).all():
        raise ValueError("Require 2048 aligned, finite question contributions")
    if np.any(np.abs(values) > 1):
        raise ValueError("Each contribution must be an accuracy difference in [-1,1]")
    rng = np.random.Generator(np.random.PCG64(seed))
    means = np.empty((len(names), resamples))
    for start in range(0, resamples, 256):
        stop = min(start + 256, resamples)
        indices = rng.integers(0, values.shape[1], size=(stop - start, values.shape[1]))
        means[:, start:stop] = values[:, indices].mean(axis=2)
    radius = math.sqrt(2 * math.log(2 / 0.05) / values.shape[1])
    return {name: {"estimate_pp": float(values[i].mean() * 100),
        "conditional_question_bootstrap_95_pp": (np.quantile(means[i], [0.025, 0.975], method="linear") * 100).tolist(),
        "hoeffding_95_pp": [max(-1, float(values[i].mean()) - radius) * 100,
                            min(1, float(values[i].mean()) + radius) * 100],
        "questions": values.shape[1], "training_histories": 3,
        "interval_scope": "Pointwise, conditional on selected histories and fixed continuations; not population uncertainty over histories or tasks"}
        for i, name in enumerate(names)}


def response_vector(out, cp, label, questions, batch_size):
    values = []
    for start in range(0, len(questions), batch_size):
        part = questions[start:start + batch_size]
        rows = completed_chunk(unit_path(out, cp, label) / f"batch_{start:06d}.json", part, cp, label)
        if rows is None:
            raise ValueError("Missing analysis response batch")
        values.extend(float(independent_score(r["text"], q["gold"], r["truncated"])["strict_correct"])
                      for r, q in zip(rows, part))
    return values


def analyze(prepared, out, analysis_out, late_archive=None):
    """Analyze only complete, freshly rescored and hash-bound inference outputs."""
    import numpy as np
    prepared, out, analysis_out = map(Path, (prepared, out, analysis_out))
    if analysis_out.resolve() == out.resolve() or analysis_out.exists():
        raise ValueError("Use a new analysis output, separate from immutable response files")
    manifest = check_prepared(prepared)
    state = read(out / "evaluation_manifest.json")
    if state.get("status") != "completed":
        raise ValueError("Evaluation is not completed")
    previous = read(out / "independent_audit.json")
    fresh = audit(prepared, out)
    for field in ("status", "preparation_sha256", "auditor_sha256", "raw_sha256", "rows"):
        if previous.get(field) != fresh[field]:
            raise ValueError("Stored independent audit is absent, stale or mismatched")
    result = {"status": "completed", "preparation_sha256": sha(prepared / "evaluation_manifest.json"),
              "evaluation_manifest_sha256": sha(out / "evaluation_manifest.json"),
              "independent_audit_sha256": sha(out / "independent_audit.json"),
              "analysis_source_sha256": sha(__file__), "raw_sha256": fresh["raw_sha256"],
              "bootstrap_resamples": 19999, "scope": manifest["scope"], "per_history": []}
    contributions = {}
    if "extension_input_sha256" in manifest:
        questions = read(prepared / "matched_primary.json")
        role_arrays = {role: [] for role in ("rollback95", "continue95", "clean95")}
        for history in SEEDS:
            for role, arm in (("rollback95", "rollback_matched95"), ("continue95", "continue"), ("clean95", "clean")):
                candidates = [cp for cp in manifest["checkpoints"] if cp["seed"] == history and cp["branch"] == arm and "matched_primary" in cp["evaluation_sets"]]
                if len(candidates) != 1:
                    raise ValueError("Primary endpoint checkpoint is ambiguous or absent")
                role_arrays[role].append(response_vector(out, candidates[0], "matched_primary", questions, manifest["evaluation_batch_size"]))
        arrays = {name: np.asarray(values) for name, values in role_arrays.items()}
        contrasts = {"rollback95_minus_continue95": arrays["rollback95"] - arrays["continue95"],
                     "rollback95_minus_clean95": arrays["rollback95"] - arrays["clean95"],
                     "continue95_minus_clean95": arrays["continue95"] - arrays["clean95"]}
        result.update(primary="rollback95_minus_continue95", analysis_seed=2026120212,
                      interpretation="Equal retained rounds removes the 35-versus-95 depth mismatch, while training exposures, actual updates, and elapsed compute can still differ. Three selected histories do not establish a population causal effect.")
    else:
        if late_archive is None or sha(late_archive) != ARCHIVES["late"]:
            raise ValueError("Clean35 decomposition needs the verified completed late archive")
        questions = read(prepared / "late_addition_reference.json")
        expected_ids = {q["task_id"] for q in questions}
        arrays = {role: [] for role in ("rollback35", "continue95", "clean95", "clean35")}
        with zipfile.ZipFile(late_archive) as z:
            for history in SEEDS:
                found = {branch: {} for branch in ("rollback", "continue", "clean")}
                with z.open(f"run/seed_{history}/evaluations.jsonl") as stream:
                    for line in stream:
                        row = json.loads(line)
                        if row["followup_round"] != 30 or row["task"] != "decimal_addition" or row["branch"] not in found:
                            continue
                        qid = row["task_id"]
                        if qid not in expected_ids or qid in found[row["branch"]]:
                            raise ValueError("Historical endpoint question coverage differs")
                        found[row["branch"]][qid] = row
                for role, branch in (("rollback35", "rollback"), ("continue95", "continue"), ("clean95", "clean")):
                    if set(found[branch]) != expected_ids:
                        raise ValueError("Historical endpoint is incomplete")
                    values = []
                    for q in questions:
                        row = found[branch][q["task_id"]]
                        if any(row.get(k) != q[k] for k in ("gold", "prompt", "operands_cents", "task")):
                            raise ValueError("Historical question identity differs")
                        rescored = independent_score(row["text"], q["gold"], row["truncated"])
                        if any(row[field] != rescored[field] for field in SCORE_FIELDS):
                            raise ValueError("Historical endpoint failed independent scoring")
                        values.append(float(rescored["strict_correct"]))
                    arrays[role].append(values)
                cp = next(c for c in manifest["checkpoints"] if c["seed"] == history and "late_addition_reference" in c["evaluation_sets"])
                arrays["clean35"].append(response_vector(out, cp, "late_addition_reference", questions, manifest["evaluation_batch_size"]))
        arrays = {name: np.asarray(values) for name, values in arrays.items()}
        contrasts = {"rollback35_minus_continue95": arrays["rollback35"] - arrays["continue95"],
            "rollback35_minus_clean35": arrays["rollback35"] - arrays["clean35"],
            "clean35_minus_clean95": arrays["clean35"] - arrays["clean95"],
            "clean95_minus_continue95": arrays["clean95"] - arrays["continue95"]}
        if not np.array_equal(contrasts["rollback35_minus_continue95"],
                contrasts["rollback35_minus_clean35"] + contrasts["clean35_minus_clean95"] + contrasts["clean95_minus_continue95"]):
            raise ValueError("Decomposition identity failed")
        result.update(primary=None, analysis_seed=2026120209, late_archive_sha256=sha(late_archive),
            decomposition_identity="rollback35-continue95 = (rollback35-clean35) + (clean35-clean95) + (clean95-continue95)",
            interpretation="Post-hoc algebraic decomposition on a reused holdout. Its terms are descriptive comparisons, not separately identified causal effects.")
    for name, values in contrasts.items():
        contributions[name] = values.mean(axis=0).tolist()
        result["per_history"].extend({"history_id": history, "contrast": name, "estimate_pp": float(values[i].mean() * 100)} for i, history in enumerate(SEEDS))
    result["contrasts"] = paired_statistics(contributions, result["analysis_seed"])
    result["accuracy_counts"] = {role: [{"history_id": history, "correct": int(values[i].sum()), "n": int(values.shape[1])}
                                         for i, history in enumerate(SEEDS)] for role, values in arrays.items()}
    analysis_out.mkdir(parents=True)
    atomic(analysis_out / "analysis.json", result)
    return result


def run(prepared, original_archive, late_archive, out, max_checkpoints=None, checkpoint_root=None):
    """Actual inference only. No optimizer step exists in this execution path."""
    import fcntl
    prepared, out = Path(prepared).resolve(), Path(out).resolve()
    manifest = check_prepared(prepared)
    if out == prepared or out in prepared.parents or prepared in out.parents:
        raise ValueError("Raw results must be separate from frozen preparation")
    archives = {"original": Path(original_archive), "late": Path(late_archive)}
    for name, path in archives.items():
        if sha(path) != manifest["archive_sha256"][name]:
            raise ValueError("Source archive changed")
    if "extension_input_sha256" in manifest:
        if checkpoint_root is None:
            raise ValueError("Matched evaluation needs --checkpoint-root")
        checkpoint_root = Path(checkpoint_root).resolve()
        for name, digest in manifest["extension_input_sha256"].items():
            if sha(checkpoint_root / name) != digest:
                raise ValueError("Completed matched training inputs changed")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".execution.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = sha(prepared / "evaluation_manifest.json")
    owner = out / "evaluation_manifest.json"
    if owner.exists():
        if read(owner)["preparation_sha256"] != identity:
            raise ValueError("Output belongs to another preparation")
        audit(prepared, out, require_complete=False)
    elif any(p.name != ".execution.lock" for p in out.iterdir()):
        raise ValueError("New output must be empty")
    state = {"status": "running", "preparation_sha256": identity, "training_updates": 0,
             "scope": manifest["scope"], "completed_checkpoints": []}
    atomic(owner, state)
    # Load only the frozen modules, rejecting a pre-imported different checkout.
    package = out / "runtime_source" / "rlvr_recovery"
    package.mkdir(parents=True, exist_ok=True)
    for p in (prepared / "core_source").glob("*.py"):
        shutil.copyfile(p, package / p.name)
    for name in list(sys.modules):
        if name == "rlvr_recovery" or name.startswith("rlvr_recovery."):
            raise ValueError("Use a fresh Python process for the frozen inference runtime")
    sys.path.insert(0, str(package.parent))
    import torch
    from rlvr_recovery.model import load_model, format_prompt, seed_everything
    from rlvr_recovery.training import load_checkpoint, generate_rollouts
    from rlvr_recovery.evaluator import score
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Saved-checkpoint evaluation requires one T4 for the historical numerical setting")
    config = read(prepared / "training_config.json")
    if manifest.get("torch_num_threads") is not None:
        torch.set_num_threads(manifest["torch_num_threads"])
    seed_everything(2026120207)
    model, tokenizer, runtime = load_model(config["model_id"], revision=config["revision"], device="cuda", lora_rank=config["lora_rank"])
    runtime_identity = {k: runtime[k] for k in ("revision", "dtype", "lora_rank", "python", "packages", "cuda", "gpu")}
    if runtime_identity != manifest["reference_runtime"]:
        atomic(out / "runtime_mismatch.json", {"required": manifest["reference_runtime"], "observed": runtime_identity})
        raise ValueError("Runtime differs from the historical numerical setting; preserve this attempt and freeze an explicit amendment before fresh inference")
    runtime_file = out / "runtime.json"
    if runtime_file.exists() and read(runtime_file) != runtime_identity:
        raise ValueError("Runtime differs from existing response batches")
    atomic(runtime_file, runtime_identity)

    def restore(cp):
        if cp["archive"] == "extension":
            data = (checkpoint_root / cp["member"]).read_bytes()
        else:
            with zipfile.ZipFile(archives[cp["archive"]]) as z:
                data = z.read(cp["member"])
        if len(data) != cp["bytes"] or hashlib.sha256(data).hexdigest() != cp["sha256"]:
            raise ValueError("Checkpoint identity differs")
        temporary = out / ".active_checkpoint.pt"
        temporary.write_bytes(data)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=config["learning_rate"], weight_decay=0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        loaded = load_checkpoint(temporary, model, optimizer, scheduler=scheduler, expected_sha256=cp["sha256"])
        temporary.unlink()
        return loaded

    def generate(prompts, batch_size=64):
        return generate_rollouts(model, tokenizer, [format_prompt(tokenizer, p, style="fewshot") for p in prompts],
                                 group_size=1, max_new_tokens=32, generation_batch_size=batch_size, do_sample=False)

    # Fixed, old-development technical check before any fresh task response.
    # Qualification always uses the original shared clean checkpoint, including
    # when the scientific manifest is the later matched-training panel.
    with zipfile.ZipFile(archives["original"]) as original:
        qindex = json.loads(original.read(SOURCE_RUN + "seed_1173/checkpoints/index.json"))
    qentry = next(c for c in qindex if c["branch"] == "shared_clean" and c["external_step"] == 5)
    cp = {"archive": "original", "member": SOURCE_RUN + qentry["path"],
          "sha256": qentry["sha256"], "bytes": qentry["size_bytes"]}
    restore(cp)
    development = read(prepared / "old_development.json")
    prompts = [q["prompt"] for q in development]
    before = policy_digest(model)
    narrow, wide = generate(prompts, 16), generate(prompts * 2, 64)
    fields = ("text", "response_ids", "input_ids", "truncated", "generated_tokens", "finish_reason")
    ok = len(narrow) == 32 and len(wide) == 64 and all(
        all(r[k] == narrow[i % 32][k] for k in fields) for i, r in enumerate(wide))
    ok = ok and policy_digest(model) == before
    qualification = {"status": "passed" if ok else "failed", "old_development_responses": 96,
        "fresh_question_calls": 0, "training_updates": 0, "runtime_sha256": sha(runtime_file),
        "checkpoint_sha256": cp["sha256"], "narrow": narrow, "wide": wide}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    atomic(out / "qualification" / (stamp + ".json"), qualification)
    if not ok:
        raise ValueError("Old-development batch compatibility failed; no fresh inference permitted")
    for number, cp in enumerate(manifest["checkpoints"]):
        if max_checkpoints is not None and number >= max_checkpoints:
            break
        loaded = restore(cp)
        before = policy_digest(model)
        for label in cp["evaluation_sets"]:
            evaluate_unit(out, cp, label, read(prepared / (label + ".json")), generate, score,
                          batch_size=manifest["evaluation_batch_size"])
        if before != policy_digest(model):
            raise ValueError("Policy changed during inference")
        atomic(out / "checkpoint_receipts" / (cp["checkpoint_id"] + ".json"),
               {"checkpoint_sha256": cp["sha256"], "policy_sha256": before,
                "source_optimizer_step": loaded["optimizer_step"], "source_data_cursor": loaded["data_cursor"],
                "training_updates": 0, "preparation_sha256": identity, "runtime_sha256": sha(runtime_file),
                "response_sha256": {str(p.relative_to(out)): sha(p) for p in
                    (out / "responses" / cp["checkpoint_id"]).rglob("batch_*.json")}})
        state["completed_checkpoints"].append(cp["checkpoint_id"])
        atomic(owner, state)
    result = audit(prepared, out, require_complete=False)
    state["status"] = "completed" if result["status"] == "passed" else "paused_incomplete"
    state["rows"] = result["rows"]
    atomic(out / "independent_audit.json", result)
    atomic(owner, state)
    lock.close()
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--original-archive", required=True); p.add_argument("--late-archive", required=True)
    p.add_argument("--core-source", required=True); p.add_argument("--out", required=True)
    p.add_argument("--exclusions", action="append", required=True); p.add_argument("--per-task", type=int, default=128)
    p = sub.add_parser("run")
    p.add_argument("--prepared", required=True); p.add_argument("--original-archive", required=True)
    p.add_argument("--late-archive", required=True); p.add_argument("--out", required=True)
    p.add_argument("--max-checkpoints", type=int)
    p.add_argument("--checkpoint-root")
    p = sub.add_parser("attach")
    p.add_argument("--prepared", required=True); p.add_argument("--training-run", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("amend-primary")
    p.add_argument("--prepared", required=True); p.add_argument("--out", required=True)
    p.add_argument("--exclusions", action="append", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--prepared", required=True); p.add_argument("--out", required=True)
    p.add_argument("--analysis-out", required=True); p.add_argument("--late-archive")
    p = sub.add_parser("audit")
    p.add_argument("--prepared", required=True); p.add_argument("--out", required=True)
    p.add_argument("--allow-incomplete", action="store_true")
    args = vars(parser.parse_args()); command = args.pop("command")
    if command in ("prepare", "attach", "amend-primary"):
        result = {"prepare": prepare, "attach": attach, "amend-primary": amend_primary}[command](**args)
        print(json.dumps({"status": result["status"], "expected_rows": result["expected_rows"]}))
    elif command == "run":
        print(json.dumps(run(**args)))
    elif command == "analyze":
        result = analyze(**args)
        print(json.dumps({"status": result["status"], "contrasts": result["contrasts"]}))
    else:
        allowed = args.pop("allow_incomplete")
        result = audit(**args, require_complete=not allowed)
        atomic(Path(args["out"]) / "independent_audit.json", result)
        print(json.dumps({"status": result["status"], "rows": result["rows"], "expected_rows": result["expected_rows"]}))


if __name__ == "__main__":
    main()
