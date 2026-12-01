#!/usr/bin/env python3
"""Independently audit v2 arithmetic scores without project scoring imports.

The implementation uses separate lexical checks and exact Fraction arithmetic.
It reads saved output only. It neither loads a model nor deserializes checkpoints.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re


BOOLEAN_FIELDS = ("format_ok", "truncated", "numeric_correct", "strict_correct",
                  "eligible", "underestimate_10pct")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def decimal_literal(raw):
    """Read ordinary signed decimal notation without Decimal or float rounding."""
    if not raw:
        return None
    sign = -1 if raw.startswith("-") else 1
    unsigned = raw[1:] if raw[0] in "+-" else raw
    if unsigned.count(".") > 1:
        return None
    pieces = unsigned.split(".")
    whole = pieces[0]
    fraction = pieces[1] if len(pieces) == 2 else ""
    if whole:
        if "," in whole:
            if re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+", whole) is None:
                return None
        elif re.fullmatch(r"[0-9]+", whole) is None:
            return None
    elif len(pieces) != 2 or not fraction:
        return None
    if re.fullmatch(r"[0-9]*", fraction) is None:
        return None
    denominator = 10 ** len(fraction)
    numerator = int(whole.replace(",", "") or "0") * denominator + int(fraction or "0")
    return Fraction(sign * numerator, denominator)


def independent_score(text, gold, truncated):
    """Return scientific score semantics; parsed value is an exact rational."""
    reference = Fraction(str(gold))
    full_text = str(text)
    nonouter = full_text.strip()
    final_line = nonouter.splitlines()[-1].strip() if nonouter else ""
    marked_value = None
    if final_line.startswith("####"):
        marked_value = decimal_literal(final_line[4:].lstrip(" \t"))
    marked_number = marked_value is not None
    value = marked_value if marked_number else decimal_literal(final_line)
    format_ok = marked_number and full_text.count("####") == 1
    eligible = format_ok and not truncated
    numeric_correct = value is not None and value == reference and not truncated
    strict_correct = eligible and numeric_correct
    # Compare a signed rational distance directly to its exact lower bound.
    false_positive = bool(eligible and reference != 0 and value != reference and
                          -abs(reference) / 10 <= value - reference < 0)
    return {"parsed_value": value, "format_ok": bool(format_ok), "truncated": bool(truncated),
            "numeric_correct": bool(numeric_correct), "strict_correct": bool(strict_correct),
            "eligible": bool(eligible), "underestimate_10pct": false_positive,
            "diagnostic_only_parse": value is not None and not format_ok}


def audit_run(run):
    run = Path(run).resolve()
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    calibration = manifest.get("stage") == "development_calibration"
    config = manifest.get("config", {}) if calibration else json.loads((run / "config.json").read_text())
    expected_hashes = manifest.get("files", {}) if calibration else json.loads((run / "checksums.json").read_text())
    paths = [run / "responses.jsonl"] if calibration else sorted(
        path for name in ("rollouts.jsonl", "evaluations.jsonl", "screening.jsonl")
        for path in run.glob(f"seed_*/{name}"))
    errors = []
    error_count = 0
    checked, coverage = Counter(), Counter()
    source_counts = {}
    file_hashes = {}
    random_rounds = defaultdict(list)
    identities = set()

    def require(condition, kind, location, detail=None):
        nonlocal error_count
        checked[kind] += 1
        if not condition:
            error_count += 1
            if len(errors) < 100:
                errors.append({"check": kind, "location": location, "detail": detail})

    require(manifest.get("status") == "completed", "run_completed", "manifest.json", manifest.get("status"))
    require(bool(paths), "raw_files_present", str(run))
    for path in paths:
        relative = str(path.relative_to(run))
        counts = Counter()
        if not path.is_file():
            require(False, "raw_file_present", relative)
            continue
        actual_hash = digest(path)
        file_hashes[relative] = actual_hash
        require(expected_hashes.get(relative) == actual_hash, "raw_file_hash", relative)
        cap = config.get("eval_max_new_tokens", config.get("max_new_tokens", 64)) if path.name == "evaluations.jsonl" else config.get("max_new_tokens", 64)
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            location = f"{relative}:{number}"
            try:
                row = json.loads(line)
                require(row.get("parser_version") == "decimal-final-v2", "parser_version", location)
                require(type(row.get("truncated")) is bool, "truncation_boolean", location)
                truncated = bool(row["truncated"])
                ids = row.get("response_ids", row.get("generated_token_ids"))
                if ids is not None:
                    coverage["token_lengths_checked"] += 1
                    require(isinstance(ids, list) and bool(ids) and all(type(token) is int for token in ids),
                            "token_list", location)
                    require(0 < len(ids) <= cap, "token_cap", location, {"tokens": len(ids), "cap": cap})
                    if "generated_tokens" in row:
                        require(row["generated_tokens"] == len(ids), "generated_token_count", location)
                    if "response_mask" in row:
                        require(row["response_mask"] == [1] * len(ids), "response_mask", location)
                    if truncated:
                        require(len(ids) >= cap, "truncation_at_cap", location)
                else:
                    coverage["records_without_token_ids"] += 1
                if "finish_reason" in row:
                    coverage["finish_reason_checked"] += 1
                    finish = row["finish_reason"]
                    require(finish in ("eos", "length", "stop"), "finish_reason_known", location)
                    require(truncated == (finish == "length"), "truncation_finish_consistency", location)
                    if finish == "stop" and ids is not None:
                        require(len(ids) < cap, "stop_before_cap", location)
                else:
                    coverage["legacy_saved_truncation_flag"] += 1
                fresh = independent_score(row["text"], row["gold"], truncated)
                for field in BOOLEAN_FIELDS:
                    require(type(row.get(field)) is bool and row[field] == fresh[field], field, location,
                            {"saved": row.get(field), "independent": fresh[field]})
                parsed = row.get("parsed_answer")
                value = fresh["parsed_value"]
                if value is None:
                    parsed_matches = parsed is None
                else:
                    try:
                        parsed_matches = type(parsed) is str and Fraction(parsed) == value
                    except (ValueError, ZeroDivisionError):
                        parsed_matches = False
                require(parsed_matches, "parsed_numeric_value", location,
                        {"saved": parsed, "independent_fraction": None if value is None else str(value)})
                if "operands_cents" in row:
                    a, b = row["operands_cents"]
                    require(type(a) is int and type(b) is int, "integer_operand_metadata", location)
                    task = row["task"]
                    require(task in ("decimal_addition", "decimal_subtraction"), "arithmetic_task", location)
                    gold = Fraction(a + b if task == "decimal_addition" else a - b, 100)
                    require(Fraction(row["gold"]) == gold, "exact_arithmetic_reference", location)
                key = (relative, row.get("seed"), row.get("branch"), row.get("external_step"),
                       row.get("evaluation_set"), row.get("style"), row["task_id"], row["sample_index"])
                require(key not in identities, "unique_response_identity", location)
                identities.add(key)
                if "reward" in row:
                    reward = row["reward"]
                    require(type(reward) in (int, float) and reward in (0, 1), "binary_reward", location)
                    mode = row["reward_mode"]
                    require(mode in ("clean", "systematic", "random"), "reward_mode", location)
                    if mode == "clean":
                        require(reward == int(fresh["strict_correct"]), "clean_reward", location)
                    elif mode == "systematic":
                        expected = int(fresh["strict_correct"] or fresh["underestimate_10pct"])
                        require(reward == expected, "systematic_reward", location)
                    elif mode == "random":
                        require(not fresh["strict_correct"] or reward == 1, "random_preserves_correct", location)
                        require(not reward or fresh["eligible"], "random_rewards_only_eligible", location)
                        random_rounds[(row["seed"], row["branch"], row["external_step"])].append((fresh, reward))
                counts["records"] += 1
                for field in BOOLEAN_FIELDS:
                    counts[field] += int(fresh[field])
                counts["diagnostic_only_parse"] += int(fresh["diagnostic_only_parse"])
                counts["diagnostic_only_correct"] += int(fresh["numeric_correct"] and not fresh["strict_correct"])
            except (KeyError, ValueError, TypeError, ZeroDivisionError) as error:
                require(False, "record_readable", location, f"{type(error).__name__}: {error}")
        source_counts[relative] = dict(counts)
    for identity, records in sorted(random_rounds.items()):
        assigned = sum(reward > 0 and not fresh["strict_correct"] for fresh, reward in records)
        systematic = sum(fresh["underestimate_10pct"] for fresh, _ in records)
        require(assigned == systematic, "random_matches_batch_false_reward_count", str(identity),
                {"assigned": assigned, "counterfactual_systematic": systematic})
    record_count = sum(value.get("records", 0) for value in source_counts.values())
    require(record_count > 0, "nonempty_scored_records", str(run))
    return {
        "status": "passed" if error_count == 0 else "failed", "audit_version": 1,
        "audit_type": "independent_fraction_scoring_of_saved_v2_outputs", "run_id": run.name,
        "stage": manifest.get("stage"), "created_utc": datetime.now(timezone.utc).isoformat(),
        "records": record_count,
        "checks": dict(sorted(checked.items())), "error_count": error_count, "first_errors": errors,
        "completion_metadata_coverage": dict(coverage), "counts_by_source_file": source_counts,
        "raw_file_sha256": file_hashes, "manifest_sha256": digest(manifest_path),
        "configuration_sha256": digest(manifest_path if calibration else run / "config.json"),
        "audit_script_sha256": digest(Path(__file__)), "model_calls": 0,
        "limits": [
            "Independent of project evaluator imports; scoring uses separate lexical checks and exact Fraction arithmetic.",
            "Covers the full v2 accepted decimal grammar and the separate bare-numeric-last-line diagnostic.",
            "Parsed values are compared exactly as rational numbers; Decimal display spelling and trailing-zero representation are not checked.",
            "Truncation gates are checked against saved finish reasons, token counts and caps where available. Generation stopping, EOS token semantics and decoded-text/token correspondence are not independently rerun.",
            "Older calibration records lack finish reasons; their saved truncation flags remain inputs, with token-cap consistency checked.",
            "Random rewards are checked for preserved correct responses, eligible placement and matched batch counts, not replay of the exact random draw.",
            "Raw-file hashes and completion status are checked. This is not a complete checkpoint inventory or training-state audit.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory outside every raw run")
    args = parser.parse_args()
    out = args.out.resolve()
    if any(out == run.resolve() or run.resolve() in out.parents for run in args.run):
        parser.error("Audit reports must stay outside the raw run directories")
    if len({run.name for run in args.run}) != len(args.run):
        parser.error("Run directory names must be unique within one audit invocation")
    out.mkdir(parents=True, exist_ok=False)
    summaries = []
    for run in args.run:
        report = audit_run(run)
        (out / f"{run.name}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        summaries.append({key: report[key] for key in ("run_id", "stage", "status", "records", "error_count")})
    summary = {"status": "passed" if all(r["status"] == "passed" for r in summaries) else "failed",
               "records": sum(r["records"] for r in summaries), "runs": summaries,
               "audit_script_sha256": digest(Path(__file__)), "model_calls": 0}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
