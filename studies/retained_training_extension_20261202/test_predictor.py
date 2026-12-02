"""Synthetic software fixtures only. These are not model-training results."""
import copy
import unittest

import numpy as np

import predictor as p


def audited(document, scope):
    document.pop("audit", None)
    document["audit"] = {"status": "passed", "scope": scope,
                         "audit_source_sha256": p.digest("synthetic test auditor"),
                         "payload_sha256": p.digest(document)}
    return document


def fixture(registry, split):
    features = {"kind": "predictor_features", "registry_sha256": p.digest(registry), "rows": []}
    outcomes = {"kind": "predictor_outcomes", "registry_sha256": p.digest(registry), "rows": []}
    for i, h in enumerate(r for r in registry["histories"] if r["split"] == split):
        values = [.65 + .01 * i, -.1 + .002 * i, .12 - .001 * i, .02, h["exposure_rounds"]]
        questions = {"training": [f"train_{j}" for j in range(512)],
                     "diagnostic": [f"diagnostic_{j}" for j in range(256)],
                     "outcome": [f"outcome_{j}" for j in range(1024)]}
        source = p.digest(h["history_id"] + "discovery")
        features["rows"].append({"history_id": h["history_id"], "root_lineage_id": h["root_lineage_id"],
            "initialization_seed": h["initialization_seed"], "training_origin": "new_independent_training",
            "model_revision": p.MODEL_REVISION, "root_checkpoint_sha256": p.digest(h["history_id"] + "prefault"),
            "source_checkpoint_sha256": source, "source_retained_rounds": h["discovery_round"],
            "features": dict(zip(p.FEATURES, values)),
            "feature_available_rounds": {f: h["discovery_round"] for f in p.FEATURES},
            "question_ids": questions})
        n_continue = 850 + i
        n_rollback = 830 + 3 * i
        outcomes["rows"].append({"history_id": h["history_id"], "source_checkpoint_sha256": source,
            "future_rounds": 30, "question_ids": questions["outcome"],
            "correct": {"continue": [j < n_continue for j in range(1024)],
                        "controlled_rollback": [j < n_rollback for j in range(1024)]}})
    return audited(features, "new_history_and_preintervention_features"), audited(outcomes, "independent_exact_outcome_scoring")


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.registry = p.build_registry()
        self.dev, self.dev_outcomes = fixture(self.registry, "development")
        self.test, self.test_outcomes = fixture(self.registry, "test")
        self.model = p.fit(self.registry, self.dev, self.dev_outcomes)

    def audit_feature(self, doc):
        return audited(doc, "new_history_and_preintervention_features")

    def test_registry_is_balanced_plan_with_unique_seeds(self):
        self.assertEqual(self.registry["status"], "planned_not_executed")
        self.assertEqual(len(self.registry["histories"]), 36)
        self.assertFalse({r["initialization_seed"] for r in self.registry["histories"]} & p.FORBIDDEN_SEEDS)

    def test_complete_synthetic_pipeline_has_12_history_units(self):
        predictions = p.predict(self.registry, self.model, self.test)
        self.test_outcomes["released_for_prediction_sha256"] = p.digest(predictions)
        audited(self.test_outcomes, "independent_exact_outcome_scoring")
        result = p.evaluate(self.registry, self.model, self.test, predictions, self.test_outcomes)
        self.assertEqual(result["test_histories"], 12)
        self.assertEqual(len(result["per_history"]), 12)
        self.assertEqual(result["question_count_per_history"], 1024)
        self.assertGreaterEqual(result["policies"]["predictor"]["mean_observed_oracle_regret"], 0)

    def test_normalization_uses_development_rows_only(self):
        x, _ = p.validate_features(self.dev, self.registry, "development")
        np.testing.assert_allclose(self.model["mean"], x.mean(axis=0))
        shifted = copy.deepcopy(self.test)
        for r in shifted["rows"]:
            r["features"]["current_strict_accuracy"] = .01
        self.audit_feature(shifted)
        p.predict(self.registry, self.model, shifted)
        np.testing.assert_allclose(self.model["mean"], x.mean(axis=0))

    def test_test_rows_cannot_enter_fit(self):
        mixed = copy.deepcopy(self.dev)
        mixed["rows"][0] = self.test["rows"][0]
        self.audit_feature(mixed)
        with self.assertRaisesRegex(ValueError, "assigned history"):
            p.fit(self.registry, mixed, self.dev_outcomes)

    def test_repeated_history_cannot_masquerade_as_question_observations(self):
        changed = copy.deepcopy(self.dev)
        changed["rows"][1] = changed["rows"][0]
        self.audit_feature(changed)
        with self.assertRaisesRegex(ValueError, "assigned history"):
            p.fit(self.registry, changed, self.dev_outcomes)

    def test_shared_root_checkpoint_is_rejected(self):
        changed = copy.deepcopy(self.dev)
        changed["rows"][1]["root_checkpoint_sha256"] = changed["rows"][0]["root_checkpoint_sha256"]
        self.audit_feature(changed)
        with self.assertRaisesRegex(ValueError, "Root checkpoint reused"):
            p.fit(self.registry, changed, self.dev_outcomes)

    def test_cross_split_checkpoint_clone_is_rejected(self):
        changed = copy.deepcopy(self.test)
        changed["rows"][0]["source_checkpoint_sha256"] = self.dev["rows"][0]["source_checkpoint_sha256"]
        self.audit_feature(changed)
        with self.assertRaisesRegex(ValueError, "Development/test"):
            p.predict(self.registry, self.model, changed)

    def test_post_intervention_feature_is_rejected(self):
        changed = copy.deepcopy(self.dev)
        changed["rows"][0]["feature_available_rounds"][p.FEATURES[0]] += 1
        self.audit_feature(changed)
        with self.assertRaisesRegex(ValueError, "Post-intervention"):
            p.fit(self.registry, changed, self.dev_outcomes)

    def test_diagnostic_outcome_overlap_is_rejected(self):
        changed = copy.deepcopy(self.dev)
        changed["rows"][0]["question_ids"]["diagnostic"][0] = "outcome_0"
        self.audit_feature(changed)
        with self.assertRaisesRegex(ValueError, "question leakage"):
            p.fit(self.registry, changed, self.dev_outcomes)

    def test_relabeling_an_old_history_is_rejected(self):
        changed = copy.deepcopy(self.dev)
        changed["rows"][0]["initialization_seed"] = 1173
        self.audit_feature(changed)
        with self.assertRaisesRegex(ValueError, "seed differs"):
            p.fit(self.registry, changed, self.dev_outcomes)

    def test_cross_split_question_role_leakage_is_rejected(self):
        changed = copy.deepcopy(self.test)
        for r in changed["rows"]:
            r["question_ids"]["training"] = ["new_test_train"]
        changed["rows"][0]["question_ids"]["outcome"][0] = "train_0"
        self.audit_feature(changed)
        with self.assertRaisesRegex(ValueError, "Cross-split"):
            p.predict(self.registry, self.model, changed)

    def test_outcomes_need_complete_boolean_vectors(self):
        changed = copy.deepcopy(self.dev_outcomes)
        changed["rows"][0]["correct"]["continue"][0] = 1
        audited(changed, "independent_exact_outcome_scoring")
        with self.assertRaisesRegex(ValueError, "Boolean"):
            p.fit(self.registry, self.dev, changed)

    def test_test_outcome_release_must_bind_sealed_predictions(self):
        predictions = p.predict(self.registry, self.model, self.test)
        with self.assertRaisesRegex(ValueError, "already sealed"):
            p.evaluate(self.registry, self.model, self.test, predictions, self.test_outcomes)

    def test_changed_standardization_invalidates_model(self):
        changed = copy.deepcopy(self.model)
        changed["mean"][0] += .2
        with self.assertRaisesRegex(ValueError, "Frozen model changed"):
            p.predict(self.registry, changed, self.test)

    def test_stale_audit_is_rejected(self):
        changed = copy.deepcopy(self.dev)
        changed["rows"][0]["features"][p.FEATURES[0]] = .5
        with self.assertRaisesRegex(ValueError, "Stale audit"):
            p.fit(self.registry, changed, self.dev_outcomes)

    def test_zero_predicted_advantage_chooses_continue(self):
        same = copy.deepcopy(self.dev_outcomes)
        for r in same["rows"]:
            r["correct"]["controlled_rollback"] = r["correct"]["continue"][:]
        audited(same, "independent_exact_outcome_scoring")
        model = p.fit(self.registry, self.dev, same)
        result = p.predict(self.registry, model, self.test)
        self.assertTrue(all(r["action"] == "continue" for r in result["rows"]))


if __name__ == "__main__":
    unittest.main()
