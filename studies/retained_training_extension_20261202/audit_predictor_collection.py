"""Independent saved-response audit and export for new-history prediction.

No model loading or training. This checks saved evidence and recomputes features
and outcomes; it cannot certify behavior that was never recorded. An audit pass
is not evidence that prediction helps. All outputs are written to new files.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

import predictor as p

ARMS = ("continue", "controlled_rollback", "faulty_reset", "clean")
SOURCE_STAGES = ("prefix", "clean_source", "fault_source")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def jsonlines(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def decimal_literal(raw):
    if not raw:
        return None
    sign = -1 if raw.startswith("-") else 1
    unsigned = raw[1:] if raw[0] in "+-" else raw
    if unsigned.count(".") > 1:
        return None
    parts = unsigned.split("."); whole = parts[0]; fraction = parts[1] if len(parts) == 2 else ""
    if whole:
        pattern = r"[0-9]{1,3}(?:,[0-9]{3})+" if "," in whole else r"[0-9]+"
        if re.fullmatch(pattern, whole) is None:
            return None
    elif len(parts) != 2 or not fraction:
        return None
    if re.fullmatch(r"[0-9]*", fraction) is None:
        return None
    denominator = 10 ** len(fraction)
    return Fraction(sign * (int(whole.replace(",", "") or "0") * denominator + int(fraction or "0")), denominator)


def independent_score(text, gold, truncated):
    p.require(type(truncated) is bool, "Truncation flag must be Boolean")
    full = str(text); stripped = full.strip(); last = stripped.splitlines()[-1].strip() if stripped else ""
    marked = decimal_literal(last[4:].lstrip(" \t")) if last.startswith("####") else None
    value = marked if marked is not None else decimal_literal(last)
    reference = Fraction(str(gold)); formatted = marked is not None and full.count("####") == 1
    eligible = formatted and not truncated
    numeric = value is not None and value == reference and not truncated
    return {"format_ok": bool(formatted), "eligible": bool(eligible), "numeric_correct": bool(numeric),
            "strict_correct": bool(eligible and numeric), "parsed_value": value,
            "underestimate_10pct": bool(eligible and reference != 0 and value != reference
                                        and -abs(reference) / 10 <= value - reference < 0)}


def independent_reward(score, gold, fault):
    if score["strict_correct"]:
        return 1.0
    if fault == "clean":
        return 0.0
    if fault == "relative_underestimate_10pct":
        return float(score["underestimate_10pct"])
    p.require(fault == "integer_part_equal", "Unrecognized frozen fault")
    value = score["parsed_value"]; reference = Fraction(str(gold))
    return float(score["eligible"] and value is not None and value.numerator // value.denominator
                 == reference.numerator // reference.denominator)


def verify_question(question):
    operands = question.get("operands_cents", [])
    p.require(len(operands) == 2 and all(type(x) is int for x in operands), "Invalid exact operands")
    p.require(Fraction(str(question["gold"])) == Fraction(sum(operands), 100), "Incorrect exact addition gold")
    return question


def score_record(row, question, history):
    p.require(row.get("history_id") == history["history_id"], "Wrong response history")
    p.require(row.get("task_id") == question["task_id"] and row.get("gold") == question["gold"]
              and row.get("operands_cents") == question["operands_cents"] and row.get("prompt") == question["prompt"],
              "Response question differs")
    result = independent_score(row["text"], question["gold"], row["truncated"])
    for key in ("strict_correct", "numeric_correct", "format_ok", "eligible", "underestimate_10pct"):
        p.require(type(row.get(key)) is bool and row[key] == result[key], f"Saved {key} differs from independent score")
    return result


def audit_evaluations(raw, questions, history, expected):
    """Expected keys are (stage, local_round); each contains every question once."""
    lookup = {q["task_id"]: verify_question(q) for q in questions}
    positions = {q["task_id"]: i for i, q in enumerate(questions)}
    grouped = defaultdict(dict)
    for row in raw:
        key = (row["stage"], row["round"])
        p.require(key in expected, "Unexpected evaluation checkpoint")
        qid = row["task_id"]
        p.require(qid in lookup and qid not in grouped[key], "Unknown or duplicate evaluation question")
        p.require(type(row.get("sample_index")) is int and row["sample_index"] == 0
                  and type(row.get("prompt_index")) is int and row["prompt_index"] == positions[qid],
                  "Evaluation prompt/sample mapping differs")
        retained = row["round"] if row["stage"] == "prefix" else (
            5 + row["round"] if row["stage"] in ("clean_source", "fault_source", "controlled_rollback")
            else 5 + history["exposure_rounds"] + row["round"])
        p.require(row.get("retained_rounds") == retained, "Evaluation retained-round count differs")
        grouped[key][qid] = score_record(row, lookup[qid], history)
    p.require(set(grouped) == set(expected), "Evaluation checkpoint missing")
    p.require(all(set(value) == set(lookup) for value in grouped.values()), "Incomplete evaluation question coverage")
    return grouped


def audit_training(hd, history, pools, schedules, stages):
    expected_rounds = {s: 5 if s == "prefix" else history["exposure_rounds"] if s in SOURCE_STAGES else 30 for s in stages}
    rounds = defaultdict(dict); evidence = hashlib.sha256()
    for row in jsonlines(hd / "rollouts.jsonl"):
        stage = row["stage"]
        if stage not in stages:
            continue
        t = row["round"]; p.require(type(t) is int and 1 <= t <= expected_rounds[stage], "Training round differs")
        prompt, sample = row["prompt_index"], row["sample_index"]
        p.require(type(prompt) is int and 0 <= prompt < 8 and type(sample) is int and 0 <= sample < 8,
                  "Training sample index differs")
        key = (prompt, sample); p.require(key not in rounds[(stage, t)], "Duplicate training response")
        q = pools["train"][schedules[stage][t - 1]["training_indices"][prompt]]
        scored = score_record(row, q, history)
        reward = independent_reward(scored, q["gold"], history["fault"] if stage == "fault_source" else "clean")
        p.require(type(row.get("reward")) in (int, float) and row["reward"] == reward, "Incorrect training reward")
        rounds[(stage, t)][key] = reward
        evidence.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())
    wanted = {(s, t) for s, n in expected_rounds.items() for t in range(1, n + 1)}
    p.require(set(rounds) == wanted and all(len(v) == 64 for v in rounds.values()), "Training rollout coverage incomplete")
    metrics = {}; metric_digest = hashlib.sha256()
    for row in jsonlines(hd / "training_metrics.jsonl"):
        if row["stage"] not in stages:
            continue
        key = (row["stage"], row["round"])
        p.require(row.get("history_id") == history["history_id"], "Training metric history differs")
        p.require(key in wanted and key not in metrics, "Duplicate or unexpected training metric")
        schedule = schedules[key[0]][key[1] - 1]
        p.require(row.get("generation_seed") == schedule["generation_seed"] and row.get("update_seed") == schedule["update_seed"],
                  "Training RNG schedule differs")
        varied = any(len({rounds[key][(i, j)] for j in range(8)}) > 1 for i in range(8))
        p.require(type(row.get("optimizer_updated")) is bool and row["optimizer_updated"] == varied,
                  "Update flag differs from reward groups")
        p.require(row.get("data_cursor") == key[1] * 8, "Training cursor differs")
        metrics[key] = row
        metric_digest.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())
    p.require(set(metrics) == wanted, "Training metrics incomplete")
    updates = {}
    source_stage = {"prefix": None, "clean_source": "prefix", "fault_source": "prefix", "continue": "fault_source",
                    "controlled_rollback": "prefix", "faulty_reset": None, "clean": "clean_source"}
    for stage in stages:
        count = updates.get(source_stage[stage], 0)
        for t in range(1, expected_rounds[stage] + 1):
            count += int(metrics[(stage, t)]["optimizer_updated"])
            p.require(metrics[(stage, t)]["optimizer_step"] == count, "Optimizer-step lineage differs")
        updates[stage] = count
    return {"scored_training_records_sha256": evidence.hexdigest(), "checked_training_metrics_sha256": metric_digest.hexdigest()}


def signed_document(document, scope, inputs):
    document["audit"] = {"status": "passed", "scope": scope, "audit_source_sha256": sha(__file__),
                         "verified_input_bindings": inputs, "payload_sha256": p.digest(document),
                         "limit": "Saved-record and hash audit; no tensor deserialization or claim of predictor benefit."}
    return document


def collect_export(prepared, run, split, include_outcomes=False, predictions=None):
    prepared, run = Path(prepared), Path(run)
    frozen = p.read(prepared / "FREEZE.json")
    for name, expected in frozen["files"].items():
        p.require(sha(prepared / name) == expected, "Frozen collection input changed: " + name)
    for source in (Path(__file__), Path(p.__file__)):
        p.require(source.name in frozen["files"] and sha(source) == frozen["files"][source.name],
                  "Active audit/predictor source is not the frozen source")
    registry = p.read(prepared / "registry.json"); p.validate_registry(registry)
    pools = p.read(prepared / "questions.json"); schedules = p.read(prepared / "schedules.json")
    manifest = p.read(run / "manifest.json")
    freeze_sha = sha(prepared / "FREEZE.json")
    p.require(manifest.get("freeze_sha256") == freeze_sha and manifest.get("status") != "failed", "Run freeze/status invalid")
    selected = [r for r in registry["histories"] if r["split"] == split]
    all_pairs = set(); all_ids = set()
    for pool, count in (("train", 512), ("diagnostic", 256), ("endpoint", 1024)):
        p.require(len(pools[pool]) == count, "Question-pool size differs")
        for question in pools[pool]:
            verify_question(question)
            pair = tuple(sorted(question["operands_cents"])); qid = question["task_id"]
            p.require(pair not in all_pairs and qid not in all_ids, "Question pool overlap")
            all_pairs.add(pair); all_ids.add(qid)
    feature_doc = {"kind": "predictor_features", "registry_sha256": p.digest(registry), "rows": []}
    outcome_doc = {"kind": "predictor_outcomes", "registry_sha256": p.digest(registry), "rows": []}
    feature_inputs = {"freeze_sha256": freeze_sha, "histories": {}}
    outcome_inputs = {"freeze_sha256": freeze_sha, "histories": {}}
    observed_files = {run / "manifest.json": sha(run / "manifest.json")}
    if include_outcomes and split == "test":
        p.require(predictions is not None, "Test predictions must already be sealed")
        prediction_doc = p.read(predictions)
        p.require(prediction_doc.get("kind") == "sealed_test_predictions" and prediction_doc.get("outcome_labels_used") is False,
                  "Test predictions are not sealed")
        p.require(manifest.get("prediction_sha256") == p.digest(prediction_doc), "Run did not bind these predictions before test outcomes")
        outcome_doc["released_for_prediction_sha256"] = p.digest(prediction_doc)
    for history in selected:
        h = history["history_id"]; hd = run / h
        if split == "test" and not include_outcomes and not manifest.get("prediction_sha256"):
            endpoint_path = hd / "endpoint.jsonl"
            p.require(not endpoint_path.exists() or endpoint_path.stat().st_size == 0,
                      "Test endpoints exist before sealed predictions were registered")
        inspected = [hd / name for name in ("lineage.json", "resume.json", "diagnostic.jsonl", "rollouts.jsonl", "training_metrics.jsonl")]
        if include_outcomes:
            inspected.append(hd / "endpoint.jsonl")
        observed_files.update({path: sha(path) for path in inspected})
        lineage = p.read(hd / "lineage.json"); state = p.read(hd / "resume.json")
        for name in ("history_id", "root_lineage_id", "initialization_seed", "split", "exposure_rounds"):
            p.require(lineage.get(name) == history[name], "Source-history lineage differs")
        p.require(lineage.get("source") == "fresh_model_and_new_prefix" and lineage.get("freeze_sha256") == freeze_sha,
                  "Source history was not freshly collected from this freeze")
        runtime = lineage.get("runtime", {})
        p.require(runtime.get("device", "").startswith("cuda") and runtime.get("revision") == registry["revision"]
                  and runtime.get("synthetic") is not True, "Missing real pinned-GPU runtime provenance")
        required_stages = SOURCE_STAGES + ARMS if include_outcomes else SOURCE_STAGES
        p.require(set(required_stages) <= set(state["completed_stages"]), "Required collection stages not completed")
        checkpoints = {}
        for stage in required_stages:
            checkpoint = hd / stage / "final.pt"; receipt = p.read(hd / stage / "final.json")
            p.require(sha(checkpoint) == receipt["sha256"], "Source checkpoint bytes changed")
            checkpoints[stage] = receipt["sha256"]
            observed_files[checkpoint] = receipt["sha256"]
        # Source-only record bindings remain stable when repair trajectories are collected later.
        source_training = audit_training(hd, history, pools, schedules[h], SOURCE_STAGES)
        diag = audit_evaluations(jsonlines(hd / "diagnostic.jsonl"), pools["diagnostic"], history,
                                 {("prefix", 5), ("fault_source", history["exposure_rounds"])})
        ids = [q["task_id"] for q in pools["diagnostic"]]
        old = [diag[("prefix", 5)][qid] for qid in ids]
        current = [diag[("fault_source", history["exposure_rounds"])][qid] for qid in ids]
        accuracy = sum(r["strict_correct"] for r in current) / len(ids)
        pre_accuracy = sum(r["strict_correct"] for r in old) / len(ids)
        accepted = sum(independent_reward(r, q["gold"], history["fault"]) for r, q in zip(current, pools["diagnostic"])) / len(ids)
        feature_values = [accuracy, accuracy - pre_accuracy, accepted - accuracy,
                          sum(not r["format_ok"] for r in current) / len(ids), history["exposure_rounds"]]
        feature_doc["rows"].append({"history_id": h, "root_lineage_id": history["root_lineage_id"],
            "initialization_seed": history["initialization_seed"], "training_origin": "new_independent_training",
            "model_revision": registry["revision"], "root_checkpoint_sha256": checkpoints["prefix"],
            "source_checkpoint_sha256": checkpoints["fault_source"], "source_retained_rounds": history["discovery_round"],
            "features": dict(zip(p.FEATURES, feature_values)),
            "feature_available_rounds": {name: history["discovery_round"] for name in p.FEATURES},
            "question_ids": {role: [q["task_id"] for q in pools[pool]] for role, pool in
                             (("training", "train"), ("diagnostic", "diagnostic"), ("outcome", "endpoint"))},
            "audit_only": {"accepted_wrong_rate": accepted - accuracy}})
        feature_inputs["histories"][h] = {**source_training, "diagnostic_sha256": sha(hd / "diagnostic.jsonl"),
                                         "prefix_checkpoint": checkpoints["prefix"], "discovery_checkpoint": checkpoints["fault_source"]}
        if include_outcomes:
            training = audit_training(hd, history, pools, schedules[h], SOURCE_STAGES + ARMS)
            evaluations = audit_evaluations(jsonlines(hd / "endpoint.jsonl"), pools["endpoint"], history,
                                           {(arm, t) for arm in ARMS for t in (0, 10, 20, 30)})
            outcome_doc["rows"].append({"history_id": h, "source_checkpoint_sha256": checkpoints["fault_source"],
                "future_rounds": 30, "question_ids": [q["task_id"] for q in pools["endpoint"]],
                "correct": {arm: [evaluations[(arm, 30)][q["task_id"]]["strict_correct"] for q in pools["endpoint"]]
                            for arm in ("continue", "controlled_rollback")}})
            outcome_inputs["histories"][h] = {**training, "endpoint_sha256": sha(hd / "endpoint.jsonl"), "checkpoints": checkpoints}
    signed_document(feature_doc, "new_history_and_preintervention_features", feature_inputs)
    p.validate_features(feature_doc, registry, split)
    if include_outcomes:
        signed_document(outcome_doc, "independent_exact_outcome_scoring", outcome_inputs)
        _, ordered = p.validate_features(feature_doc, registry, split)
        p.validate_outcomes(outcome_doc, registry, ordered, split,
                            p.digest(p.read(predictions)) if predictions else None)
    for path, expected in observed_files.items():
        p.require(sha(path) == expected, "Scientific input changed during audit: " + str(path.name))
    for name, expected in frozen["files"].items():
        p.require(sha(prepared / name) == expected, "Frozen input changed during audit: " + name)
    return feature_doc, outcome_doc if include_outcomes else None


def export(prepared, run, split, features_out, outcomes_out=None, predictions=None):
    features, outcomes = collect_export(prepared, run, split, outcomes_out is not None, predictions)
    p.write_new(features_out, features)
    if outcomes_out is not None:
        p.write_new(outcomes_out, outcomes)
    return {"status": "audited_export", "features_sha256": p.digest(features),
            "outcomes_sha256": p.digest(outcomes) if outcomes else None,
            "histories": len(features["rows"]), "predictor_benefit_tested": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True); parser.add_argument("--run", required=True)
    parser.add_argument("--split", choices=("development", "test"), required=True)
    parser.add_argument("--features-out", required=True); parser.add_argument("--outcomes-out")
    parser.add_argument("--predictions")
    args = parser.parse_args()
    print(json.dumps(export(args.prepared, args.run, args.split, args.features_out, args.outcomes_out, args.predictions)))


if __name__ == "__main__":
    main()
