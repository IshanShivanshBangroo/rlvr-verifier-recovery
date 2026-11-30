"""Artificial software fixtures only. No simulated outcomes are study evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("audit_completed", Path(__file__).with_name("audit_completed_study.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


class CompletionAuditTests(unittest.TestCase):
    def test_paired_prevents_unpaired_or_duplicate_questions(self):
        with self.assertRaises(ValueError):
            A.paired([{"task_id": "a", "strict_correct": True}], [{"task_id": "b", "strict_correct": False}])
        with self.assertRaises(ValueError):
            A.paired([{"task_id": "a", "strict_correct": True}] * 2, [{"task_id": "a", "strict_correct": False}])

    def test_paired_discards_no_disagreement(self):
        left = [{"task_id": str(i), "strict_correct": x} for i, x in enumerate([True, True, False, False])]
        right = [{"task_id": str(i), "strict_correct": x} for i, x in enumerate([True, False, True, False])]
        out = A.paired(left, right)
        self.assertEqual(out["difference_pp"], 0)
        self.assertEqual(out["left_only"], 1)
        self.assertEqual(out["right_only"], 1)
        self.assertLess(out["exploratory_paired_question_95ci_pp"][0], 0)
        self.assertGreater(out["exploratory_paired_question_95ci_pp"][1], 0)

    @staticmethod
    def screen_fixture():
        frozen = [{"task_id": "a"}, {"task_id": "b"}]
        config = {"screen_samples": 8, "screen_threshold": 7}
        screen = [{"task_id": i, "sample_index": j, "strict_correct": j < (7 if i == "a" else 6)} for i in ("a", "b") for j in range(8)]
        saved = {"selection_stage": "before_any_policy_update", "samples": 8, "threshold": 7, "selected": [frozen[0]]}
        evaluation = [{"task_id": "t", "branch": "initial", "external_step": 0, "sample_index": 0, "evaluation_set": "test"},
                      {"task_id": "a", "branch": "initial", "external_step": 0, "sample_index": 0, "evaluation_set": "reliable"}]
        return screen, saved, evaluation, frozen, config

    def test_screen_reconstructs_threshold_and_uncertainty(self):
        out = A.screen_check(*self.screen_fixture())
        self.assertEqual(out["selected_questions"], 1)
        self.assertLess(out["selection_success_probability_one_sided_95_lower_bounds"]["7"], .8)
        self.assertLess(out["selection_success_probability_one_sided_95_lower_bounds"]["8"], .8)

    def test_screen_rejects_missing_or_duplicate_sample(self):
        args = list(self.screen_fixture())
        args[0][0]["sample_index"] = 1
        with self.assertRaises(ValueError): A.screen_check(*args)

    def test_screen_rejects_missing_cohort_time(self):
        args = list(self.screen_fixture())
        args[2].append({"task_id": "t", "branch": "clean", "external_step": 35, "evaluation_set": "test"})
        with self.assertRaises(ValueError): A.screen_check(*args)

    def test_screen_rejects_unselected_cohort_question(self):
        args = list(self.screen_fixture())
        args[2][1]["task_id"] = "b"
        with self.assertRaises(ValueError): A.screen_check(*args)

    @staticmethod
    def batch_fixture():
        rs = [{"external_step": 6, "prompt_index": 0, "sample_index": i, "task_id": "a", "strict_correct": i == 0,
               "eligible": True, "underestimate_10pct": i == 1, "reward_mode": "random", "reward": int(i in (0, 2))} for i in range(3)]
        return rs, [{"external_step": 6, "reward_mode": "random", "optimizer_updated": True}]

    def test_random_control_meaningful_choice(self):
        out = A.exposure(*self.batch_fixture())
        self.assertEqual(out["choice_batches"], 1)
        self.assertEqual(out["assignments_differ_from_systematic_batches"], 1)
        self.assertEqual(out["false_rewards"], 1)
        self.assertEqual(out["mixed_correct_false_reward_groups"], 1)

    def test_random_control_forced_is_not_choice(self):
        rs, ms = self.batch_fixture()
        rs[2]["underestimate_10pct"] = True
        rs[1]["reward"] = 1
        out = A.exposure(rs, ms)
        self.assertEqual(out["choice_batches"], 0)
        self.assertEqual(out["forced_positive_batches"], 1)
        self.assertEqual(out["assignments_differ_from_systematic_batches"], 0)
        self.assertEqual(out["informative_groups_erased"], 1)

    def test_random_rejects_unmatched_false_rewards(self):
        rs, ms = self.batch_fixture()
        rs[1]["reward"] = 1
        with self.assertRaises(ValueError): A.exposure(rs, ms)

    def test_random_rejects_removed_correct_reward(self):
        rs, ms = self.batch_fixture()
        rs[0]["reward"] = 0
        with self.assertRaises(ValueError): A.exposure(rs, ms)

    def test_cost_deduplicates_evaluation_duration(self):
        summary = [{"branch": "clean", "external_step": 35, "evaluation_seconds": 90}] * 3
        self.assertEqual(A.cost([], [], summary, None)["evaluation_seconds_deduplicated"], 90)
        self.assertEqual(A.cost([], [], summary, None)["evaluation_calls"], 1)
        summary = copy.deepcopy(summary)
        summary[0] = {**summary[0], "evaluation_seconds": 80}
        with self.assertRaises(ValueError): A.cost([], [], summary, None)

    def test_nested_state_detects_tensor_and_array_change(self):
        import torch
        a = {"x": torch.tensor([1, 2]), "y": [np.array([3, 4])]}
        b = copy.deepcopy(a)
        self.assertTrue(A.equal_nested(a, b))
        b["x"][0] = 7
        self.assertFalse(A.equal_nested(a, b))

    def test_rejects_partial_study_before_calculating_primary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name, value in [("manifest", {"status": "running", "completed_seeds": [1173]}), ("config", {}), ("splits", {}), ("checksums", {})]:
                (path / (name + ".json")).write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "completed frozen three-seed"):
                A.analyze(path, path / "nonexistent.json")


if __name__ == "__main__":
    unittest.main()
