"""Software invariants only. These tests never import Torch or call a model."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("scale_qualification", HERE / "run_qualification.py")
q = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q)


class QualificationInvariants(unittest.TestCase):
    def test_fixed_original_development_inputs_and_disjoint_operand_pairs(self):
        config, tasks, files = q.check_inputs()
        self.assertEqual(len(tasks), 32)
        self.assertEqual([r["task_id"] for r in tasks], config["training_task_ids"])
        self.assertEqual(files[q.TASKS], q.TASKS_SHA)
        self.assertEqual(files[q.HOLDOUT], q.HOLDOUT_SHA)

    def test_question_source_model_and_bounded_rule_cannot_be_overridden(self):
        original = json.loads((HERE / "config.json").read_text())
        for key, value in [("tasks_path", q.HOLDOUT), ("model_id", "different/model"),
                           ("max_development_batches", 5), ("runtime_reference_path", "other.json"),
                           ("training_task_ids", list(reversed(original["training_task_ids"])) )]:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                changed = dict(original, **{key: value})
                path = Path(directory) / "config.json"
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    q.check_inputs(config_path=path)

    def test_original_archive_identity_checked_before_reading_members(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "wrong.zip"
            fake.write_bytes(b"not the original archive")
            with self.assertRaisesRegex(ValueError, "archive identity"):
                q.check_inputs(original_archive=fake)

    def test_reward_variation_is_within_prompt_not_between_prompts(self):
        self.assertFalse(q.informative_batch([1.0] * 64))
        self.assertFalse(q.informative_batch([0.0] * 32 + [1.0] * 32))
        mixed = [1.0] * 64
        mixed[7] = 0.0
        self.assertTrue(q.informative_batch(mixed))
        with self.assertRaises(ValueError):
            q.informative_batch([0.5] * 64)

    def test_state_fingerprints_cover_optimizer_scheduler_rng_and_tensor_bytes(self):
        state = {"adapters": {"a": {"shape": [1], "dtype": "float32", "bytes": b"1234"}},
                 "buffers": {"b": b"5678"}, "optimizer": {0: {"exp_avg": b"abcd", "step": 1}},
                 "scheduler": {"last_epoch": 1}, "rng": {"cuda": [b"efgh"], "python": (3, (1, 2))}}
        baseline = q.state_digest(state)
        self.assertEqual(baseline, q.state_digest(dict(reversed(list(state.items())))))
        for component in state:
            changed = copy.deepcopy(state)
            changed[component] = {"different": True}
            self.assertNotEqual(baseline, q.state_digest(changed), component)
        self.assertNotEqual(q.state_digest({0: 1}), q.state_digest({"0": 1}))
        self.assertNotEqual(q.state_digest([1]), q.state_digest((1,)))

    def test_failed_run_is_retained_and_output_cannot_be_reused_or_published_in_repo(self):
        with self.assertRaisesRegex(ValueError, "outside the repository"):
            q.private_output(q.ROOT / "forbidden-output")
        prior_umask = os.umask(0o077)
        try:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "failed"
                with self.assertRaisesRegex(ValueError, "private archive is required"):
                    q.run(output, None)
                manifest = json.loads((output / "manifest.json").read_text())
                self.assertEqual(manifest["status"], "failed")
                self.assertFalse(manifest["passed"])
                self.assertTrue((output / "traceback.txt").is_file())
                checksums = json.loads((output / "checksums.json").read_text())
                self.assertEqual(checksums["manifest.json"], q.sha(output / "manifest.json"))
                self.assertEqual(output.stat().st_mode & 0o777, 0o700)
                with self.assertRaises(FileExistsError):
                    q.run(output, None)
        finally:
            os.umask(prior_umask)


if __name__ == "__main__":
    unittest.main()
