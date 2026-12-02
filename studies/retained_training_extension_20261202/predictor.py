"""Prospective history-level prediction. Preparing a registry does not run a study.

All accuracy values use fractions, never percentage points. The only model is a
fixed-penalty ridge regression. A new source-history/feature audit is required
before fitting; old selected histories are not eligible as test observations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

FEATURES = ["current_strict_accuracy", "current_minus_prefault_accuracy",
            "old_verifier_minus_exact_acceptance", "format_failure_rate", "exposure_rounds"]
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
FAULTS = ["relative_underestimate_10pct", "integer_part_equal"]
FORBIDDEN_SEEDS = {1173, 1271, 1379}
RIDGE_PENALTY = 1.0
THRESHOLD_GRID = [-1, -.5, -.25, -.1, -.05, 0, .05, .1, .25, .5, 1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def build_registry():
    rows = []
    for fault in FAULTS:
        for exposure in (30, 60):
            for ordinal in range(9):
                identity = f"new_{fault}_{exposure}_{ordinal:02d}"
                seed = int.from_bytes(hashlib.sha256(
                    f"20261202|predictor|{identity}|initialization".encode()).digest()[:4], "big")
                rows.append({"history_id": identity, "root_lineage_id": identity,
                             "initialization_seed": seed, "fault": fault,
                             "exposure_rounds": exposure, "discovery_round": 5 + exposure,
                             "split": "development" if ordinal < 6 else "test",
                             "execution_status": "planned_not_executed"})
    registry = {"schema_version": 1, "kind": "planned_new_history_registry",
                "status": "planned_not_executed", "histories": rows,
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct", "revision": MODEL_REVISION,
                "prefault_rounds": 5, "future_rounds": 30, "ridge_penalty": RIDGE_PENALTY,
                "feature_schema": FEATURES, "endpoint": "strict_addition_accuracy",
                "preexecution_feature_decision": "Accepted-wrong rate is audit-only: it equals old-verifier minus exact acceptance for these faults and is excluded from model inputs.",
                "threshold_baseline": {"feature": "current_minus_prefault_accuracy", "grid": THRESHOLD_GRID,
                                       "rule": "rollback when feature is strictly below threshold; select highest development policy accuracy, first grid value on ties"},
                "target": "controlled_rollback_minus_continue_after_30_future_rounds",
                "primary_arms": ["continue", "controlled_rollback", "faulty_reset", "clean"],
                "diagnostic_questions_per_history": 256,
                "endpoint_questions_per_history": 1024,
                "all_descendants_share_history_split": True,
                "test_outcomes_must_remain_sealed_until_prediction": True,
                "forbidden_old_seeds": sorted(FORBIDDEN_SEEDS),
                "scope": "One model, two specified verifier faults, two exposure durations; no result yet."}
    validate_registry(registry)
    return registry


def validate_registry(registry):
    require(registry.get("kind") == "planned_new_history_registry", "Wrong registry kind")
    require(registry.get("status") == "planned_not_executed", "Registry is a plan, not execution evidence")
    require(registry.get("revision") == MODEL_REVISION, "Unexpected model revision")
    require(registry.get("feature_schema") == FEATURES, "Feature schema changed")
    require(registry.get("future_rounds") == 30 and registry.get("prefault_rounds") == 5, "Endpoint changed")
    require(registry.get("ridge_penalty") == RIDGE_PENALTY, "Fixed penalty changed")
    require(registry.get("diagnostic_questions_per_history") == 256 and registry.get("endpoint_questions_per_history") == 1024,
            "Fixed diagnostic/endpoint budget changed")
    require(registry.get("threshold_baseline", {}).get("grid") == THRESHOLD_GRID
            and registry["threshold_baseline"].get("feature") == "current_minus_prefault_accuracy",
            "Threshold baseline design changed")
    rows = registry.get("histories", [])
    require(len(rows) == 36, "Expected 36 planned independent histories")
    for key in ("history_id", "root_lineage_id", "initialization_seed"):
        require(len({r[key] for r in rows}) == 36, f"Duplicate {key}")
    for r in rows:
        require(r["root_lineage_id"] == r["history_id"], "Shared-prefix descendants cannot become new histories")
        require(type(r["initialization_seed"]) is int and r["initialization_seed"] not in FORBIDDEN_SEEDS,
                "Old selected seed is not a new history")
        require(r["fault"] in FAULTS and r["exposure_rounds"] in (30, 60), "Unexpected condition")
        require(r["discovery_round"] == r["exposure_rounds"] + 5, "Discovery round inconsistent")
        require(r["split"] in ("development", "test"), "Unknown split")
    for split, n in (("development", 6), ("test", 3)):
        for fault in FAULTS:
            for exposure in (30, 60):
                require(sum(r["split"] == split and r["fault"] == fault and r["exposure_rounds"] == exposure
                            for r in rows) == n, "Unbalanced or incomplete planned split")
    return {r["history_id"]: r for r in rows}


def check_audit(document, scope):
    audit = document.get("audit", {})
    require(audit.get("status") == "passed" and audit.get("scope") == scope,
            f"Independent {scope} audit is required")
    require(is_sha(audit.get("audit_source_sha256")), "Missing audit source digest")
    require(audit.get("payload_sha256") == digest({k: v for k, v in document.items() if k != "audit"}),
            "Stale audit binding")


def ids(value, label):
    require(isinstance(value, list) and value and all(isinstance(x, str) and x for x in value),
            f"{label} needs explicit nonempty question identities")
    require(len(set(value)) == len(value), f"Duplicate {label} question")
    return set(value)


def validate_features(document, registry, split):
    lookup = validate_registry(registry)
    require(document.get("kind") == "predictor_features", "Wrong feature document kind")
    require(document.get("registry_sha256") == digest(registry), "Feature registry differs")
    check_audit(document, "new_history_and_preintervention_features")
    rows = document.get("rows", [])
    expected = {h for h, r in lookup.items() if r["split"] == split}
    require(len(rows) == len(expected) and {r["history_id"] for r in rows} == expected,
            "Must contain each assigned history once and no other split")
    require(len({r["source_checkpoint_sha256"] for r in rows}) == len(rows), "Source checkpoint reused across histories")
    require(len({r["root_checkpoint_sha256"] for r in rows}) == len(rows), "Root checkpoint reused across histories")
    question_sets = {k: set() for k in ("training", "diagnostic", "outcome")}
    ordered = sorted(rows, key=lambda r: r["history_id"])
    for r in ordered:
        planned = lookup[r["history_id"]]
        require(r.get("training_origin") == "new_independent_training", "No fresh training provenance")
        require(r.get("root_lineage_id") == planned["root_lineage_id"], "Lineage identity changed")
        require(r.get("initialization_seed") == planned["initialization_seed"], "Training seed differs from plan")
        require(r.get("model_revision") == registry["revision"], "Model revision differs")
        require(is_sha(r.get("source_checkpoint_sha256")) and is_sha(r.get("root_checkpoint_sha256")),
                "Missing source checkpoint identity")
        require(r.get("source_retained_rounds") == planned["discovery_round"], "Source is not the discovery state")
        require(set(r.get("features", {})) == set(FEATURES), "Unexpected or missing predictor feature")
        require(set(r.get("feature_available_rounds", {})) == set(FEATURES), "Feature timing is incomplete")
        for name in FEATURES:
            value = r["features"][name]
            require(type(value) in (int, float) and math.isfinite(value), "Nonfinite feature")
            available = r["feature_available_rounds"][name]
            require(type(available) is int and 0 <= available <= planned["discovery_round"],
                    "Post-intervention feature leakage")
            if name == "exposure_rounds":
                require(value == planned["exposure_rounds"], "Exposure feature differs")
            elif name in ("current_minus_prefault_accuracy", "old_verifier_minus_exact_acceptance"):
                require(-1 <= value <= 1, "Difference feature must be a fraction")
            else:
                require(0 <= value <= 1, "Accuracy/rate feature must be a fraction")
        require(set(r.get("question_ids", {})) == set(question_sets), "Question pools missing")
        for key in question_sets:
            question_sets[key].update(ids(r["question_ids"][key], key))
        require(len(r["question_ids"]["diagnostic"]) == registry["diagnostic_questions_per_history"],
                "Diagnostic budget differs")
        require(len(r["question_ids"]["outcome"]) == registry["endpoint_questions_per_history"],
                "Endpoint question count differs")
    for a, b in (("training", "diagnostic"), ("training", "outcome"), ("diagnostic", "outcome")):
        require(not question_sets[a] & question_sets[b], f"{a}/{b} question leakage")
    return np.array([[r["features"][f] for f in FEATURES] for r in ordered], dtype=float), ordered


def validate_outcomes(document, registry, feature_rows, split, prediction_sha=None):
    require(document.get("kind") == "predictor_outcomes", "Wrong outcome document kind")
    require(document.get("registry_sha256") == digest(registry), "Outcome registry differs")
    check_audit(document, "independent_exact_outcome_scoring")
    if split == "test":
        require(document.get("released_for_prediction_sha256") == prediction_sha,
                "Test outcome release must bind the already sealed predictions")
    rows = document.get("rows", [])
    expected = {r["history_id"]: r for r in feature_rows}
    require(len(rows) == len(expected) and {r["history_id"] for r in rows} == set(expected),
            "Each outcome history must appear once")
    lookup = {r["history_id"]: r for r in rows}
    ordered = []
    for h, f in expected.items():
        r = lookup[h]
        require(r.get("source_checkpoint_sha256") == f["source_checkpoint_sha256"], "Outcome source differs")
        require(r.get("future_rounds") == 30, "Outcome horizon changed")
        require(set(r.get("correct", {})) == {"continue", "controlled_rollback"}, "Missing counterfactual arm")
        require(r.get("question_ids") == f["question_ids"]["outcome"], "Outcome questions differ or reordered")
        for arm, vector in r["correct"].items():
            require(len(vector) == len(r["question_ids"]) and all(type(x) is bool for x in vector),
                    f"{arm}: Boolean per-question outcomes required")
        ordered.append(r)
    return ordered


def accuracies(outcomes):
    return np.array([[np.mean(r["correct"][a]) for a in ("continue", "controlled_rollback")]
                     for r in outcomes], dtype=float)


def fit(registry, feature_document, outcome_document):
    x, rows = validate_features(feature_document, registry, "development")
    outcomes = validate_outcomes(outcome_document, registry, rows, "development")
    scores = accuracies(outcomes)
    y = scores[:, 1] - scores[:, 0]
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    z = (x - mean) / scale
    intercept = float(y.mean())
    coef = np.linalg.solve(z.T @ z + RIDGE_PENALTY * np.eye(len(FEATURES)), z.T @ (y - intercept))
    threshold_values = [float(scores[np.arange(len(scores)), (x[:, 1] < threshold).astype(int)].mean())
                        for threshold in THRESHOLD_GRID]
    selected_threshold = THRESHOLD_GRID[int(np.argmax(threshold_values))]
    model = {"kind": "frozen_history_ridge_model", "registry_sha256": digest(registry),
             "feature_schema": FEATURES, "ridge_penalty": RIDGE_PENALTY,
             "mean": mean.tolist(), "scale": scale.tolist(), "coef": coef.tolist(), "intercept": intercept,
             "development_features_sha256": digest(feature_document),
             "development_outcomes_sha256": digest(outcome_document),
             "development_histories": [{"history_id": r["history_id"],
                                        "root_checkpoint_sha256": r["root_checkpoint_sha256"],
                                        "source_checkpoint_sha256": r["source_checkpoint_sha256"],
                                        "root_lineage_id": r["root_lineage_id"]} for r in rows],
             "development_question_pools": {key: sorted({q for r in rows for q in r["question_ids"][key]})
                                             for key in ("training", "diagnostic", "outcome")},
             "development_best_constant": "controlled_rollback" if float(y.mean()) > 0 else "continue",
             "development_selected_threshold": {"feature": "current_minus_prefault_accuracy", "threshold": selected_threshold,
                                                 "grid": THRESHOLD_GRID, "development_policy_values": threshold_values},
             "training_history_count": len(rows), "test_labels_used": False,
             "status": "fitted_requires_heldout_evaluation"}
    model["integrity_sha256"] = digest(model)
    return model


def check_model(model, registry):
    require(model.get("kind") == "frozen_history_ridge_model", "Wrong model kind")
    require(model.get("registry_sha256") == digest(registry), "Model registry differs")
    require(model.get("integrity_sha256") == digest({k: v for k, v in model.items() if k != "integrity_sha256"}),
            "Frozen model changed")
    require(model.get("feature_schema") == FEATURES and model.get("ridge_penalty") == RIDGE_PENALTY,
            "Model design changed")
    require(model.get("test_labels_used") is False and model.get("training_history_count") == 24,
            "Invalid training population")
    expected = {r["history_id"] for r in registry["histories"] if r["split"] == "development"}
    require({r["history_id"] for r in model["development_histories"]} == expected,
            "Model training membership differs")
    for key in ("mean", "scale", "coef"):
        require(len(model[key]) == len(FEATURES) and all(math.isfinite(v) for v in model[key]), "Bad model array")
    require(all(v > 0 for v in model["scale"]), "Bad feature scale")
    require(model.get("development_best_constant") in ("continue", "controlled_rollback"), "Unknown constant baseline")
    threshold = model.get("development_selected_threshold", {})
    require(threshold.get("feature") == "current_minus_prefault_accuracy" and threshold.get("grid") == THRESHOLD_GRID
            and threshold.get("threshold") in THRESHOLD_GRID, "Threshold baseline differs from frozen rule")


def predict(registry, model, feature_document):
    check_model(model, registry)
    x, rows = validate_features(feature_document, registry, "test")
    for key in ("root_checkpoint_sha256", "source_checkpoint_sha256", "root_lineage_id"):
        require(not {r[key] for r in rows} & {r[key] for r in model["development_histories"]},
                f"Development/test {key} leakage")
    for test_role in ("training", "diagnostic", "outcome"):
        test_ids = {q for r in rows for q in r["question_ids"][test_role]}
        for development_role in ("training", "diagnostic", "outcome"):
            if test_role != development_role:
                require(not test_ids & set(model["development_question_pools"][development_role]),
                        f"Cross-split {test_role}/{development_role} question leakage")
    values = ((x - np.asarray(model["mean"])) / np.asarray(model["scale"])) @ np.asarray(model["coef"]) + model["intercept"]
    result = {"kind": "sealed_test_predictions", "registry_sha256": digest(registry),
              "model_sha256": digest(model), "test_features_sha256": digest(feature_document),
              "outcome_labels_used": False,
              "rows": [{"history_id": r["history_id"], "source_checkpoint_sha256": r["source_checkpoint_sha256"],
                        "predicted_difference": float(v), "action": "controlled_rollback" if v > 0 else "continue"}
                       for r, v in zip(rows, values)]}
    result["integrity_sha256"] = digest(result)
    return result


def evaluate(registry, model, features, predictions, outcome_document):
    expected_predictions = predict(registry, model, features)
    require(predictions == expected_predictions, "Predictions differ from the frozen model and feature inputs")
    _, rows = validate_features(features, registry, "test")
    outcomes = validate_outcomes(outcome_document, registry, rows, "test", digest(predictions))
    scores = accuracies(outcomes)
    delta = scores[:, 1] - scores[:, 0]
    predicted = np.array([r["predicted_difference"] for r in predictions["rows"]])
    chosen = np.array([r["action"] == "controlled_rollback" for r in predictions["rows"]], dtype=int)
    policy = scores[np.arange(len(scores)), chosen]
    oracle = scores.max(axis=1)
    constant_index = int(model["development_best_constant"] == "controlled_rollback")
    threshold = model["development_selected_threshold"]["threshold"]
    threshold_actions = np.array([r["features"]["current_minus_prefault_accuracy"] < threshold for r in rows], dtype=int)
    values = {"predictor": policy, "always_continue": scores[:, 0],
              "always_controlled_rollback": scores[:, 1],
              "development_selected_constant": scores[:, constant_index],
              "development_selected_threshold": scores[np.arange(len(scores)), threshold_actions], "observed_oracle": oracle}
    # Resample histories within the four prespecified cells, preserving the
    # balanced fault/exposure mixture and each complete paired outcome vector.
    rng = np.random.Generator(np.random.PCG64(2026120209))
    planned = {r["history_id"]: r for r in registry["histories"]}
    cell_draws = []
    for fault in FAULTS:
        for exposure in (30, 60):
            positions = [i for i, r in enumerate(rows) if planned[r["history_id"]]["fault"] == fault
                         and planned[r["history_id"]]["exposure_rounds"] == exposure]
            require(len(positions) == 3, "Expected three test histories per condition")
            cell_draws.append(np.asarray(positions)[rng.integers(0, 3, size=(19999, 3))])
    draws = np.concatenate(cell_draws, axis=1)
    summaries = {}
    for name, v in values.items():
        ci = np.quantile(v[draws].mean(axis=1), [0.025, 0.975], method="linear")
        summaries[name] = {"mean_accuracy": float(v.mean()), "history_bootstrap_interval": ci.tolist(),
                           "mean_observed_oracle_regret": float((oracle - v).mean())}
    improvement = policy - scores[:, constant_index]
    improvement_ci = np.quantile(improvement[draws].mean(axis=1), [0.025, 0.975], method="linear")
    threshold_improvement = policy - values["development_selected_threshold"]
    threshold_improvement_ci = np.quantile(threshold_improvement[draws].mean(axis=1), [0.025, 0.975], method="linear")
    return {"kind": "heldout_predictor_evaluation", "status": "evaluated",
            "registry_sha256": digest(registry), "model_sha256": digest(model),
            "predictions_sha256": digest(predictions), "outcomes_sha256": digest(outcome_document),
            "test_histories": len(scores), "question_count_per_history": registry["endpoint_questions_per_history"],
            "accuracy_units": "fraction", "policies": summaries,
            "threshold_baseline": model["development_selected_threshold"],
            "mean_absolute_difference_prediction_error": float(np.abs(predicted - delta).mean()),
            "policy_advantage_over_development_constant": {"mean": float(improvement.mean()),
                "history_bootstrap_interval": improvement_ci.tolist()},
            "policy_advantage_over_development_threshold": {"mean": float(threshold_improvement.mean()),
                "history_bootstrap_interval": threshold_improvement_ci.tolist()},
            "uncertainty_scope": "Stratified history bootstrap preserving the balanced four-cell fault/exposure mixture; three test histories per cell. Conditional on the fixed question set; no question-resampling or cross-model claim. Small-cell intervals can be unstable.",
            "observed_oracle_note": "Oracle and regret use noisy finite-question observed outcomes, not inaccessible true expected policy values.",
            "per_history": [{"history_id": r["history_id"], "predicted_difference": float(p),
                "observed_difference": float(d), "action": pr["action"], "policy_accuracy": float(v),
                "continue_accuracy": float(sc[0]), "controlled_rollback_accuracy": float(sc[1])}
                for r, p, d, pr, v, sc in zip(rows, predicted, delta, predictions["rows"], policy, scores)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare-registry"); prep.add_argument("--out", required=True)
    for command in ("fit", "predict", "evaluate"):
        p = sub.add_parser(command)
        p.add_argument("--registry", required=True); p.add_argument("--features", required=True)
        p.add_argument("--out", required=True)
        if command in ("predict", "evaluate"): p.add_argument("--model", required=True)
        if command in ("fit", "evaluate"): p.add_argument("--outcomes", required=True)
        if command == "evaluate": p.add_argument("--predictions", required=True)
    args = parser.parse_args()
    if args.command == "prepare-registry": result = build_registry()
    elif args.command == "fit": result = fit(read(args.registry), read(args.features), read(args.outcomes))
    elif args.command == "predict": result = predict(read(args.registry), read(args.model), read(args.features))
    else: result = evaluate(read(args.registry), read(args.model), read(args.features), read(args.predictions), read(args.outcomes))
    write_new(args.out, result)
    print(json.dumps({"status": result.get("status", result["kind"]), "output": str(args.out), "sha256": file_sha(args.out)}))


if __name__ == "__main__":
    main()
